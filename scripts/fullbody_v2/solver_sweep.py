#!/usr/bin/env python
"""Solver sweep of ``myofullbody_v2`` on raw MuJoCo Warp, with CPU confirmation (Job 1).

Each sweep point is a solver configuration (integrator, timestep, solver, iteration
budget) plus the coupling-equality time constant and a damping scale on the
coupled ``elv_angle``/``shoulder1_r2`` joints. It runs three scenarios side by side
in one batch of worlds for ``--duration`` simulated seconds:

* ``drop``: passive (``ctrl = 0``) drop of the default pose from 2-30 cm (lowest geom
  above the floor) with a random tilt up to 0.2 rad;
* ``excite``: the default pose 5 cm above the floor, ``ctrl ~ U(0, 1)`` resampled
  every 50 ms;
* ``adversarial``: independent joints uniform in their ranges, random root yaw and
  tilt (up to 0.3 rad), velocities ``N(0, 2 rad/s)`` (root ``N(0, 0.5 m/s)``), the
  lowest geom 2 cm above the floor, and the ``excite`` excitation.

Per world it records survival (finite, ``|qvel| < 1e3`` and every limited joint
within its range + 0.5 rad / 2 cm for the whole run; the
model's soft limits are routinely exceeded by 0.1-0.25 rad, which is reported as
``limit_viol``, not counted as failure), equality residuals of the
joint couplings (computed from ``qpos`` and the polynomials, every step),
penetration depth, energy gain, solver iterations, buffer peaks and overflow bits;
then env-steps/s and GPU memory at ``--num-envs`` with
:func:`myosuite.biomechanics.fullbody_parity.warp_throughput`. Results are appended to
``<out>/<stage>.jsonl`` (one line per point, resumable) and tabulated in
``<out>/<stage>.csv``.

Examples::

    python scripts/fullbody_v2/solver_sweep.py --stage pilot --out $SCRATCH/sweeps/job1
    python scripts/fullbody_v2/solver_sweep.py --stage main --out ... --budget-min 60
    python scripts/fullbody_v2/solver_sweep.py --stage cpu --out ... --procs 6
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

SCENARIOS = ("drop", "excite", "adversarial")
SHOULDER_JOINTS = ("elv_angle_r", "shoulder1_r2_r", "elv_angle_l", "shoulder1_r2_l")
HOLD_S = 0.05
QVEL_LIMIT = 1e3
HINGE_MARGIN = 0.5
SLIDE_MARGIN = 0.02
LOG_BINS = np.linspace(-10.0, 1.0, 221)
_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)


@dataclasses.dataclass(frozen=True)
class SweepPoint:
    """One solver configuration of the sweep.

    Attributes:
        integrator: ``euler``, ``implicitfast`` or ``discrete``.
        dt: Timestep [s].
        solver: ``newton`` or ``cg``.
        iterations: Solver iterations.
        ls_iterations: Line-search iterations.
        coupling_timeconst: Coupling-equality ``solref`` time constant [s];
            ``None`` keeps myo_sim's 0.02 s (``fix_couplings=False``).
        shoulder_damping_scale: Factor on the damping of :data:`SHOULDER_JOINTS`.
        explicit_damping: Euler with ``mjDSBL_EULERDAMP`` (the legacy solver).
        cone: ``elliptic`` (the contacts pass as built) or ``pyramidal`` (the
            same contact parameters with the cone switched back).
        block: Sweep block the point belongs to.
        passive: Build with the ``passive_params`` pass
            (``segment_passive_params``).
        limit_solref: ``solref`` written onto the limits of the limited hinge
            joints that no joint equality drives (exploration; ``None`` keeps
            the built model's).
        limit_solimp: Same for ``solimp`` (first three entries).
    """

    integrator: str
    dt: float
    solver: str = "newton"
    iterations: int = 8
    ls_iterations: int = 12
    coupling_timeconst: float | None = None
    shoulder_damping_scale: float = 1.0
    explicit_damping: bool = False
    cone: str = "elliptic"
    block: str = ""
    passive: bool = True
    limit_solref: tuple[float, float] | None = None
    limit_solimp: tuple[float, float, float] | None = None

    @property
    def key(self) -> str:
        """Unique, readable id of the point."""
        tc = (
            "myosim"
            if self.coupling_timeconst is None
            else f"{self.coupling_timeconst:g}"
        )
        integ = "euler-explicit" if self.explicit_damping else self.integrator
        return (
            f"{integ}/dt{self.dt * 1e3:g}ms/{self.solver}/it{self.iterations}-"
            f"{self.ls_iterations}/tc{tc}/sd{self.shoulder_damping_scale:g}/{self.cone}"
            f"{'' if self.passive else '/pp0'}"
            f"{'' if self.limit_solref is None else f'/lr{self.limit_solref}'}"
            f"{'' if self.limit_solimp is None else f'/li{self.limit_solimp}'}"
        )


def spec_config(p: SweepPoint) -> FullbodyV2SpecConfig:
    """Builder config of *p* (the default build with *p*'s solver and couplings)."""
    tc = (
        {}
        if p.coupling_timeconst is None
        else {"coupling_timeconst": p.coupling_timeconst}
    )
    return FullbodyV2SpecConfig(
        integrator=p.integrator,
        sim_dt=p.dt,
        iterations=p.iterations,
        ls_iterations=p.ls_iterations,
        disable_eulerdamp=p.explicit_damping,
        fix_couplings=p.coupling_timeconst is not None,
        segment_passive_params=p.passive,
        **tc,
    )


def build_model(p: SweepPoint, *, energy: bool = False) -> mujoco.MjModel:
    """Compiled ``myofullbody_v2`` of *p*."""
    model = build_fullbody_v2_spec(spec_config(p)).compile()
    model.opt.solver = int(getattr(mujoco.mjtSolver, f"mjSOL_{p.solver.upper()}"))
    model.opt.cone = int(getattr(mujoco.mjtCone, f"mjCONE_{p.cone.upper()}"))
    if p.shoulder_damping_scale != 1.0:
        for name in SHOULDER_JOINTS:
            model.dof_damping[model.joint(name).dofadr[0]] *= p.shoulder_damping_scale
    if p.limit_solref is not None or p.limit_solimp is not None:
        dep = {int(model.eq_obj1id[e]) for e in range(model.neq)}
        for j in range(model.njnt):
            if not model.jnt_limited[j] or int(model.jnt_type[j]) != _HINGE or j in dep:
                continue
            if p.limit_solref is not None:
                model.jnt_solref[j] = p.limit_solref
            if p.limit_solimp is not None:
                model.jnt_solimp[j, :3] = p.limit_solimp
    if energy:
        model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    return model


def pre_job1_spec() -> mujoco.MjSpec:
    """The v2 default build before Job 1 (discrete, 2 ms, 8/12, myo_sim couplings and contacts)."""
    return build_fullbody_v2_spec(
        FullbodyV2SpecConfig(
            integrator="discrete",
            sim_dt=0.002,
            iterations=8,
            ls_iterations=12,
            fix_couplings=False,
            enable_elliptic_contacts=False,
        )
    )


# --- initial states -------------------------------------------------------------


def _quat_tilt(
    rng: np.random.Generator, base: np.ndarray, max_tilt: float, yaw: bool
) -> np.ndarray:
    """*base* rotated by a random tilt up to *max_tilt* about a horizontal axis (then yaw)."""
    phi = rng.uniform(0, 2 * np.pi)
    ang = rng.uniform(0, max_tilt)
    tilt = np.array(
        [
            np.cos(ang / 2),
            np.sin(ang / 2) * np.cos(phi),
            np.sin(ang / 2) * np.sin(phi),
            0.0,
        ]
    )
    if yaw:
        psi = rng.uniform(-np.pi, np.pi)
        z = np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])
        mujoco.mju_mulQuat(tilt, z, tilt.copy())
    out = np.empty(4)
    mujoco.mju_mulQuat(out, tilt, base)
    return out


def _lowest_point(
    model: mujoco.MjModel, data: mujoco.MjData, geoms: np.ndarray
) -> float:
    """Lowest world z of the bounding boxes of *geoms* (after kinematics)."""
    R = data.geom_xmat[geoms].reshape(-1, 3, 3)
    center = data.geom_xpos[geoms] + np.einsum(
        "gij,gj->gi", R, model.geom_aabb[geoms, :3]
    )
    reach = np.einsum("gj,gj->g", np.abs(R[:, 2, :]), model.geom_aabb[geoms, 3:])
    return float((center[:, 2] - reach).min())


def initial_states(
    model: mujoco.MjModel, scenario: str, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(qpos, qvel)`` of *n* worlds of *scenario* (coupling-consistent)."""
    rng = np.random.default_rng(seed)
    c = JointCouplings.from_model(model)
    free = [j for j in range(model.njnt) if int(model.jnt_type[j]) == _FREE]
    root = int(model.jnt_qposadr[free[0]])
    root_dof = int(model.jnt_dofadr[free[0]])
    collide = np.flatnonzero(
        ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        & (model.geom_type != _PLANE)
    )
    indep = fp.independent_joints(model, c)
    data = mujoco.MjData(model)
    Q = np.tile(model.qpos0, (n, 1))
    V = np.zeros((n, model.nv))
    for w in range(n):
        q, v = Q[w], V[w]
        if scenario == "drop":
            q[root + 3 : root + 7] = _quat_tilt(
                rng, q[root + 3 : root + 7], 0.2, yaw=False
            )
            lift = rng.uniform(0.02, 0.3)
        elif scenario == "excite":
            lift = 0.05
        else:
            for j in indep:
                lo, hi = fp.joint_sweep_range(model, j)
                q[model.jnt_qposadr[j]] = rng.uniform(lo, hi)
                v[model.jnt_dofadr[j]] = rng.normal(0.0, 2.0)
            q[root + 3 : root + 7] = _quat_tilt(
                rng, q[root + 3 : root + 7], 0.3, yaw=True
            )
            v[root_dof : root_dof + 3] = rng.normal(0.0, 0.5, 3)
            v[root_dof + 3 : root_dof + 6] = rng.normal(0.0, 1.0, 3)
            lift = 0.02
        project_joint_couplings(c, q, v)
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        q[root + 2] += lift - _lowest_point(model, data, collide)
    return Q, V


# --- GPU stability run ------------------------------------------------------------------


def _percentile_from_hist(counts: np.ndarray, q: float) -> float | None:
    total = counts.sum()
    if total == 0:
        return None
    idx = int(np.searchsorted(np.cumsum(counts), q * total))
    return float(10 ** LOG_BINS[min(idx + 1, len(LOG_BINS) - 1)])


def _quantiles(x: np.ndarray) -> dict[str, float | None]:
    if x.size == 0:
        return {"max": None, "p99": None, "p50": None}
    return {
        "max": float(x.max()),
        "p99": float(np.quantile(x, 0.99)),
        "p50": float(np.quantile(x, 0.5)),
    }


def gpu_stability(
    p: SweepPoint,
    *,
    worlds: int,
    duration: float,
    seed: int = 0,
    nconmax: int = 256,
    njmax: int = 1024,
    device: str = "cuda:0",
    limit_fail: bool = True,
) -> dict[str, Any]:
    """Run the three scenarios of *p* side by side on the GPU; per-scenario metrics.

    With ``limit_fail=False`` only non-finite or fast (``|qvel| >= 1e3``) worlds
    fail; limit excursions are still measured.
    """
    import mujoco_warp as mjwarp  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    t_build = time.perf_counter()
    model = build_model(p, energy=True)
    states = [
        initial_states(model, s, worlds, seed + i) for i, s in enumerate(SCENARIOS)
    ]
    Q = np.concatenate([s[0] for s in states])
    V = np.concatenate([s[1] for s in states])
    N = Q.shape[0]
    scen = np.repeat(np.arange(len(SCENARIOS)), worlds)
    t_build = time.perf_counter() - t_build

    with wp.ScopedDevice(device):
        tdev = torch.device(device)
        wm = mjwarp.put_model(model)
        # Overflows are counted below; the per-world printf would flood the log.
        wm.opt.warn_overflow = 0
        iter_bit = int(mjwarp.OverflowType.ITERATIONS)
        d0 = mujoco.MjData(model)
        mujoco.mj_forward(model, d0)
        wd = mjwarp.put_data(model, d0, nworld=N, nconmax=nconmax, njmax=njmax)
        wd.qpos.assign(Q.astype(np.float32))
        wd.qvel.assign(V.astype(np.float32))
        wd.ctrl.zero_()
        t_capture = time.perf_counter()
        mjwarp.step(wm, wd)
        with wp.ScopedCapture() as capture:
            mjwarp.step(wm, wd)
        wp.synchronize()
        t_capture = time.perf_counter() - t_capture
        # Undo the warm-up step.
        wd.qpos.assign(Q.astype(np.float32))
        wd.qvel.assign(V.astype(np.float32))
        wd.qacc_warmstart.zero_()
        if model.na:
            wd.act.zero_()
        mjwarp.forward(wm, wd)

        T = {
            k: wp.to_torch(getattr(wd, k))
            for k in (
                "qpos",
                "qvel",
                "ctrl",
                "qacc_warmstart",
                "energy",
                "solver_niter",
                "nefc",
                "overflow",
                "nacon",
            )
        }
        T["act"] = wp.to_torch(wd.act) if model.na else None
        dist = wp.to_torch(wd.contact.dist)
        cworld = wp.to_torch(wd.contact.worldid)
        cgeom = wp.to_torch(wd.contact.geom)
        q0 = torch.as_tensor(Q, dtype=torch.float32, device=tdev)
        c = JointCouplings.from_model(model).as_torch(device=tdev, dtype=torch.float32)
        dep_slide = torch.as_tensor(
            [
                int(model.jnt_type[j]) == _SLIDE
                for j in _joint_of_qpos(model, c.dep_qpos.cpu().numpy())
            ],
            device=tdev,
        )
        lock_slide = torch.as_tensor(
            [
                int(model.jnt_type[j]) == _SLIDE
                for j in _joint_of_qpos(model, c.locked_qpos.cpu().numpy())
            ],
            device=tdev,
            dtype=torch.bool,
        )
        lim = [
            j
            for j in range(model.njnt)
            if model.jnt_limited[j] and int(model.jnt_type[j]) in (_HINGE, _SLIDE)
        ]
        lim_adr = torch.as_tensor(model.jnt_qposadr[lim], device=tdev)
        lim_lo = torch.as_tensor(
            model.jnt_range[lim, 0], dtype=torch.float32, device=tdev
        )
        lim_hi = torch.as_tensor(
            model.jnt_range[lim, 1], dtype=torch.float32, device=tdev
        )
        lim_margin = torch.as_tensor(
            [
                SLIDE_MARGIN if int(model.jnt_type[j]) == _SLIDE else HINGE_MARGIN
                for j in lim
            ],
            device=tdev,
        )
        fail_margin = (
            lim_margin if limit_fail else torch.full_like(lim_margin, float("inf"))
        )
        lim_exceed = torch.zeros(N, dtype=torch.bool, device=tdev)
        lim_over01 = torch.zeros(N, len(lim), dtype=torch.bool, device=tdev)
        lim_joint_max = torch.zeros(N, len(lim), device=tdev)
        pen_geom = torch.zeros(len(SCENARIOS), model.ngeom, device=tdev)
        exceed_joint = torch.full((N,), -1, dtype=torch.int64, device=tdev)
        floor = int(np.flatnonzero(model.geom_type == _PLANE)[0])
        excited = torch.as_tensor(scen != 0, device=tdev)
        gen = torch.Generator(device=tdev).manual_seed(seed)
        lo_c = torch.as_tensor(
            model.actuator_ctrlrange[:, 0], dtype=torch.float32, device=tdev
        )
        hi_c = torch.as_tensor(
            model.actuator_ctrlrange[:, 1], dtype=torch.float32, device=tdev
        )
        crow = torch.arange(wd.naconmax, device=tdev)

        alive = torch.ones(N, dtype=torch.bool, device=tdev)
        fail_step = torch.full((N,), -1, dtype=torch.int64, device=tdev)
        fail_kind = torch.zeros(N, dtype=torch.int64, device=tdev)
        fail_joint = torch.full((N,), -1, dtype=torch.int64, device=tdev)
        res_m = torch.zeros(N, device=tdev)
        res_rad = torch.zeros(N, device=tdev)
        pen_all = torch.zeros(N, device=tdev)
        pen_floor = torch.zeros(N, device=tdev)
        lim_viol = torch.zeros(N, device=tdev)
        qvel_peak = torch.zeros(N, device=tdev)
        e_gain = torch.zeros(N, device=tdev)
        niter_sum = torch.zeros(N, device=tdev)
        niter_max = torch.zeros(N, dtype=torch.int32, device=tdev)
        at_cap = torch.zeros(N, device=tdev)
        pcg_unconv = torch.zeros(N, device=tdev)
        nefc_max = torch.zeros(N, dtype=torch.int32, device=tdev)
        ncon_max = torch.zeros(N, device=tdev)
        overflow = torch.zeros(N, dtype=torch.int32, device=tdev)
        hist_m = torch.zeros(len(SCENARIOS), len(LOG_BINS) - 1, device=tdev)
        hist_rad = torch.zeros(len(SCENARIOS), len(LOG_BINS) - 1, device=tdev)
        e0 = T["energy"].sum(1).clone()
        scen_t = torch.as_tensor(scen, device=tdev)
        n_steps = int(round(duration / model.opt.timestep))
        hold = max(1, int(round(HOLD_S / model.opt.timestep)))
        lb = torch.as_tensor(LOG_BINS, dtype=torch.float32, device=tdev)

        def hist(acc: torch.Tensor, r: torch.Tensor, ok: torch.Tensor) -> None:
            x = torch.log10(r.clamp_min(1e-12))
            b = torch.bucketize(x, lb).clamp(1, len(LOG_BINS) - 1) - 1
            idx = (scen_t[:, None] * (len(LOG_BINS) - 1) + b)[ok]
            acc.view(-1).index_add_(
                0, idx.reshape(-1), torch.ones(idx.numel(), device=tdev)
            )

        wp.synchronize()
        tic = time.perf_counter()
        for k in range(n_steps):
            if k % hold == 0:
                u = lo_c + (hi_c - lo_c) * torch.rand(
                    (N, model.nu), generator=gen, device=tdev
                )
                T["ctrl"].copy_(
                    torch.where(
                        excited[:, None],
                        u.clamp(0, 1).clamp(lo_c, hi_c),
                        torch.zeros_like(u),
                    )
                )
            wp.capture_launch(capture.graph)
            qp, qv = T["qpos"], T["qvel"]
            finite = torch.isfinite(qp).all(1) & torch.isfinite(qv).all(1)
            fast = qv.abs().amax(1) >= QVEL_LIMIT
            ql = qp[:, lim_adr]
            viol = torch.maximum(lim_lo - ql, ql - lim_hi).clamp_min(0)
            new_ex = alive & ~lim_exceed & (viol > lim_margin).any(1)
            exceed_joint[new_ex] = (viol - lim_margin).argmax(1)[new_ex]
            lim_exceed |= new_ex
            over = (viol > fail_margin).any(1)
            bad = ~finite | fast | over
            new = alive & bad
            fail_step[new] = k
            fail_kind[new] = torch.where(~finite[new], 1, torch.where(fast[new], 2, 3))
            fail_joint[new] = (viol - lim_margin).argmax(1)[new]
            alive &= ~bad
            reset = new | ~finite | fast
            if bool(reset.any()):
                # Put a failed world back at its start so it cannot flood shared buffers.
                qp[reset] = q0[reset]
                qv[reset] = 0.0
                T["qacc_warmstart"][reset] = 0.0
                if T["act"] is not None:
                    T["act"][reset] = 0.0
            ok = alive
            okf = ok.float()
            lim_viol = torch.maximum(lim_viol, viol.amax(1) * okf)
            lim_over01 |= (viol > 0.1) & ok[:, None]
            lim_joint_max = torch.maximum(lim_joint_max, viol * okf[:, None])
            qvel_peak = torch.maximum(qvel_peak, qv.abs().amax(1) * okf)
            x = qp[:, c.master_qpos] - c.master_ref
            val, _ = _poly(c.coef, x)
            r_dep = (qp[:, c.dep_qpos] - c.dep_ref - val).abs()
            r_lock = (qp[:, c.locked_qpos] - c.locked_value).abs()
            rm = torch.cat([r_dep[:, dep_slide], r_lock[:, lock_slide]], 1).amax(1)
            rr = torch.cat([r_dep[:, ~dep_slide], r_lock[:, ~lock_slide]], 1).amax(1)
            res_m = torch.maximum(res_m, rm * okf)
            res_rad = torch.maximum(res_rad, rr * okf)
            hist(hist_m, rm[:, None], ok[:, None])
            hist(hist_rad, rr[:, None], ok[:, None])
            valid = crow < T["nacon"][0]
            pen = torch.where(valid, (-dist).clamp_min(0), torch.zeros_like(dist))
            wid = cworld.long().clamp(0, N - 1)
            pen_all.scatter_reduce_(0, wid, pen * ok[wid].float(), reduce="amax")
            on_floor = (cgeom == floor).any(1)
            other = torch.where(cgeom[:, 0] == floor, cgeom[:, 1], cgeom[:, 0]).long()
            pen_geom.view(-1).scatter_reduce_(
                0,
                scen_t[wid] * model.ngeom + other.clamp(0, model.ngeom - 1),
                torch.where(on_floor, pen, 0.0) * ok[wid].float(),
                reduce="amax",
            )
            pen_floor.scatter_reduce_(
                0, wid, torch.where(on_floor, pen, 0.0) * ok[wid].float(), reduce="amax"
            )
            ncon_now = torch.zeros(N, device=tdev).index_add_(0, wid, valid.float())
            ncon_max = torch.maximum(ncon_max, ncon_now * okf)
            e_gain = torch.maximum(e_gain, (T["energy"].sum(1) - e0) * okf)
            ni = T["solver_niter"]
            niter_sum += ni.float() * okf
            niter_max = torch.maximum(niter_max, ni * ok.int())
            at_cap += (ni >= p.iterations).float() * okf
            nefc_max = torch.maximum(nefc_max, T["nefc"] * ok.int())
            # ITERATIONS without the constraint solver at its cap: the discrete
            # integrator's smooth solve (eff_solve PCG) stopped unconverged.
            ovf = T["overflow"]
            hit = (ovf & iter_bit) != 0
            pcg_unconv += (hit & (ni < p.iterations)).float() * okf
            overflow |= ovf * ok.int()
            ovf.zero_()
        torch.cuda.synchronize(tdev)
        wall = time.perf_counter() - tic

    out: dict[str, Any] = {
        "n_steps": n_steps,
        "worlds_per_scenario": worlds,
        "wall_s": wall,
        "instrumented_env_steps_per_s": N * n_steps / wall,
        "build_s": t_build,
        "capture_s": t_capture,
    }
    A = {
        k: v.cpu().numpy()
        for k, v in {
            "alive": alive,
            "fail_step": fail_step,
            "fail_kind": fail_kind,
            "fail_joint": fail_joint,
            "res_m": res_m,
            "res_rad": res_rad,
            "pen_all": pen_all,
            "pen_floor": pen_floor,
            "lim_viol": lim_viol,
            "qvel_peak": qvel_peak,
            "lim_exceed": lim_exceed,
            "exceed_joint": exceed_joint,
            "e_gain": e_gain,
            "niter_sum": niter_sum,
            "niter_max": niter_max,
            "at_cap": at_cap,
            "pcg_unconv": pcg_unconv,
            "nefc_max": nefc_max,
            "ncon_max": ncon_max,
            "overflow": overflow,
            "lim_over01": lim_over01,
            "lim_joint_max": lim_joint_max,
        }.items()
    }
    pg = pen_geom.cpu().numpy()
    hm, hr = hist_m.cpu().numpy(), hist_rad.cpu().numpy()
    for i, s in enumerate(SCENARIOS):
        sel = scen == i
        ok = sel & A["alive"]
        fails = A["fail_step"][sel & ~A["alive"]]
        kinds = A["fail_kind"][sel & ~A["alive"]]
        r: dict[str, Any] = {
            "survival": float(ok.sum() / sel.sum()),
            "survival_within_limits": float((ok & ~A["lim_exceed"]).sum() / sel.sum()),
            "limit_exceed_joints": dict(
                Counter(
                    model.joint(lim[j]).name
                    for j in A["exceed_joint"][sel & A["lim_exceed"]]
                ).most_common(5)
            ),
            "n_fail_nonfinite": int((kinds == 1).sum()),
            "n_fail_qvel": int((kinds == 2).sum()),
            "n_fail_limits": int((kinds == 3).sum()),
            "limit_fail_joints": dict(
                Counter(
                    model.joint(lim[j]).name
                    for j in A["fail_joint"][sel & ~A["alive"]][kinds == 3]
                ).most_common(5)
            ),
            "first_fail_s": float(fails.min() * model.opt.timestep)
            if fails.size
            else None,
            "median_fail_s": float(np.median(fails) * model.opt.timestep)
            if fails.size
            else None,
            "eq_resid_m_step_p99": _percentile_from_hist(hm[i], 0.99),
            "eq_resid_m_step_p50": _percentile_from_hist(hm[i], 0.5),
            "eq_resid_rad_step_p99": _percentile_from_hist(hr[i], 0.99),
            "eq_resid_rad_step_p50": _percentile_from_hist(hr[i], 0.5),
            "solver_niter_mean": float(
                A["niter_sum"][ok].sum() / max(1, ok.sum() * n_steps)
            ),
            "solver_niter_max": int(A["niter_max"][ok].max()) if ok.any() else None,
            "solver_at_cap_frac": float(
                A["at_cap"][ok].sum() / max(1, ok.sum() * n_steps)
            ),
            "pcg_unconverged_frac": float(
                A["pcg_unconv"][ok].sum() / max(1, ok.sum() * n_steps)
            ),
            "nefc_max": int(A["nefc_max"][ok].max()) if ok.any() else None,
            "ncon_max": int(A["ncon_max"][ok].max()) if ok.any() else None,
            "overflow": fp._overflow_names(
                int(np.bitwise_or.reduce(A["overflow"][sel]))
            ),
            "limit_over_0.1rad_frac": _top(
                model, lim, A["lim_over01"][ok].mean(0) if ok.any() else None
            ),
            "limit_viol_joint_max": _top(
                model, lim, A["lim_joint_max"][ok].max(0) if ok.any() else None
            ),
            "limit_viol_joint_p99": _top(
                model,
                lim,
                np.quantile(A["lim_joint_max"][ok], 0.99, axis=0) if ok.any() else None,
            ),
            "pen_floor_geom_max": {
                model.geom(int(g)).name or f"geom{int(g)}": float(pg[i, g])
                for g in np.argsort(-pg[i])[:5]
                if pg[i, g] > 0
            },
        }
        for name, key in (
            ("eq_resid_m", "res_m"),
            ("eq_resid_rad", "res_rad"),
            ("pen_all_m", "pen_all"),
            ("pen_floor_m", "pen_floor"),
            ("limit_viol", "lim_viol"),
            ("qvel_peak", "qvel_peak"),
            ("energy_gain_j", "e_gain"),
        ):
            for qk, qv in _quantiles(A[key][ok]).items():
                r[f"{name}_{qk}"] = qv
        out[s] = r
    out["survival_min"] = min(out[s]["survival"] for s in SCENARIOS)
    return out


def _top(
    model: mujoco.MjModel, lim: Sequence[int], x: np.ndarray | None, k: int = 6
) -> dict[str, float]:
    """The *k* limited joints with the largest *x* (``{name: value}``, nonzero only)."""
    if x is None:
        return {}
    return {
        model.joint(lim[int(i)]).name: float(x[i])
        for i in np.argsort(-x)[:k]
        if x[i] > 0
    }


def _joint_of_qpos(model: mujoco.MjModel, qadr: Iterable[int]) -> list[int]:
    lookup = {int(a): j for j, a in enumerate(model.jnt_qposadr)}
    return [lookup[int(a)] for a in qadr]


def _poly(coef: Any, x: Any) -> tuple[Any, Any]:
    value, slope = coef[:, 4], 4 * coef[:, 4]
    for i in (3, 2, 1):
        value = value * x + coef[:, i]
        slope = slope * x + i * coef[:, i]
    return value * x + coef[:, 0], slope


def gpu_throughput(
    p: SweepPoint,
    num_envs: Sequence[int],
    nconmax: int,
    njmax: int,
    warmup_steps: int = 250,
) -> dict[str, Any]:
    """Env-steps/s and GPU memory of *p* (graph-captured steps after *warmup_steps*)."""
    model = build_model(p)
    res = fp.warp_throughput(
        {"v2": model},
        num_envs=num_envs,
        steps=50,
        nconmax={"v2": nconmax},
        njmax={"v2": njmax},
        warmup_steps=warmup_steps,
    )
    out: dict[str, Any] = {"nconmax": nconmax, "njmax": njmax}
    for row in res.details["points"]:
        n = row["num_envs"]
        if "error" in row:
            out[f"n{n}_error"] = row["error"]
            continue
        out[f"n{n}_env_steps_per_s"] = row["env_steps_per_s"]
        out[f"n{n}_sim_s_per_s"] = row["env_steps_per_s"] * p.dt
        out[f"n{n}_device_used_gb"] = row["device_used_gb"]
        out[f"n{n}_alloc_delta_gb"] = row["alloc_delta_gb"]
        out[f"n{n}_overflow"] = row["overflow"]
        out[f"n{n}_solver_niter_max"] = row.get("solver_niter_max")
    return out


# --- sweep plans ----------------------------------------------------------------------------


def plan(stage: str) -> list[SweepPoint]:
    """Sweep points of *stage*, most important first."""
    P = SweepPoint
    integs = ("discrete", "implicitfast", "euler")
    if stage == "pilot":
        return [
            P("discrete", 0.002, block="pilot"),
            P("implicitfast", 0.002, block="pilot"),
            P("euler", 0.002, block="pilot"),
            P("discrete", 0.002, coupling_timeconst=0.002, block="pilot"),
            P("discrete", 0.002, solver="cg", coupling_timeconst=0.002, block="pilot"),
        ]
    if stage == "main":
        pts: list[SweepPoint] = []
        # A: the solver grid at the candidate coupling (tc = 2 ms) and myo_sim's.
        for dt in (0.002, 0.001):
            for integ in integs:
                pts.append(
                    P(integ, dt, coupling_timeconst=None, block="A_myosim_couplings")
                )
                for it, ls in ((4, 8), (8, 12), (2, 4), (20, 20)):
                    pts.append(
                        P(
                            integ,
                            dt,
                            iterations=it,
                            ls_iterations=ls,
                            coupling_timeconst=0.002,
                            block="A",
                        )
                    )
        # C: larger steps.
        for dt in (0.0025, 0.004):
            for integ in integs:
                for it, ls in ((4, 8), (8, 12)):
                    pts.append(
                        P(
                            integ,
                            dt,
                            iterations=it,
                            ls_iterations=ls,
                            coupling_timeconst=0.002,
                            block="C",
                        )
                    )
        # B: CG.
        for integ in integs:
            for it, ls in ((4, 8), (8, 12), (20, 20)):
                pts.append(
                    P(
                        integ,
                        0.002,
                        solver="cg",
                        iterations=it,
                        ls_iterations=ls,
                        coupling_timeconst=0.002,
                        block="B",
                    )
                )
        # D: coupling time constant.
        for tc in (0.01, 0.004, 0.001, 0.0005):
            pts.append(P("discrete", 0.002, coupling_timeconst=tc, block="D"))
        for tc in (0.001, 0.0005):
            pts.append(P("discrete", 0.001, coupling_timeconst=tc, block="D"))
        for tc in (0.004,):
            pts.append(P("implicitfast", 0.001, coupling_timeconst=tc, block="D"))
            pts.append(P("euler", 0.001, coupling_timeconst=tc, block="D"))
        for dt in (0.0025, 0.004):
            pts.append(P("discrete", dt, coupling_timeconst=None, block="D"))
        return pts
    if stage == "v2c":
        # With the P1.8 contacts pass (elliptic cone) on, as built by default.
        tc = 0.002
        pts = []
        for dt in (0.002, 0.001):
            for it, ls in ((4, 8), (8, 12), (16, 16), (30, 30)):
                pts.append(
                    P(
                        "discrete",
                        dt,
                        iterations=it,
                        ls_iterations=ls,
                        coupling_timeconst=tc,
                        block="P",
                    )
                )
            for integ in ("implicitfast", "euler"):
                for it, ls in ((4, 8), (8, 12)):
                    pts.append(
                        P(
                            integ,
                            dt,
                            iterations=it,
                            ls_iterations=ls,
                            coupling_timeconst=tc,
                            block="P",
                        )
                    )
        for dt in (0.0025, 0.004, 0.005):
            for it, ls in ((8, 12), (16, 16)):
                pts.append(
                    P(
                        "discrete",
                        dt,
                        iterations=it,
                        ls_iterations=ls,
                        coupling_timeconst=tc,
                        block="L",
                    )
                )
        for dt in (0.0025, 0.004):
            for integ in ("implicitfast", "euler"):
                pts.append(P(integ, dt, coupling_timeconst=tc, block="L"))
        for kw in (
            {"integrator": "discrete", "dt": 0.002},
            {
                "integrator": "discrete",
                "dt": 0.002,
                "iterations": 16,
                "ls_iterations": 16,
            },
            {"integrator": "discrete", "dt": 0.0025},
            {"integrator": "discrete", "dt": 0.004},
            {"integrator": "implicitfast", "dt": 0.002},
            {"integrator": "euler", "dt": 0.002},
        ):
            pts.append(P(**kw, coupling_timeconst=tc, cone="pyramidal", block="K"))
        for t in (None, 0.01, 0.004, 0.001, 0.0005):
            pts.append(P("discrete", 0.002, coupling_timeconst=t, block="T"))
        pts.append(P("discrete", 0.001, coupling_timeconst=0.001, block="T"))
        pts.append(P("euler", 0.001, coupling_timeconst=0.004, block="T"))
        pts.append(P("implicitfast", 0.001, coupling_timeconst=0.004, block="T"))
        # V: the chosen default and the large-step alternative at tc = 0.5 ms.
        for dt, it, ls in (
            (0.002, 8, 12),
            (0.002, 4, 8),
            (0.005, 8, 12),
            (0.005, 4, 8),
        ):
            pts.append(
                P(
                    "discrete",
                    dt,
                    iterations=it,
                    ls_iterations=ls,
                    coupling_timeconst=0.0005,
                    block="V",
                )
            )
        pts.append(
            P("discrete", 0.005, coupling_timeconst=0.0005, cone="pyramidal", block="V")
        )
        return pts
    if stage == "final":
        return [
            P("discrete", 0.002, coupling_timeconst=0.002, block="G"),
            P(
                "discrete",
                0.002,
                iterations=4,
                ls_iterations=8,
                coupling_timeconst=0.002,
                block="G",
            ),
            P("discrete", 0.004, coupling_timeconst=0.002, block="G"),
            P("discrete", 0.0025, coupling_timeconst=0.002, block="G"),
            P("discrete", 0.002, block="G"),
            P("implicitfast", 0.002, coupling_timeconst=0.002, block="G"),
            P("euler", 0.002, coupling_timeconst=0.002, block="G"),
            P("euler", 0.001, coupling_timeconst=0.002, block="G"),
        ]
    if stage == "shoulder":
        pts = []
        for scale in (1.0, 0.1, 0.01, 0.0):
            for dt in (0.00025, 0.0005, 0.001, 0.002, 0.004):
                pts.append(
                    P(
                        "euler",
                        dt,
                        explicit_damping=True,
                        shoulder_damping_scale=scale,
                        coupling_timeconst=0.002,
                        block="E",
                    )
                )
                for integ in integs:
                    if dt >= 0.001:
                        pts.append(
                            P(
                                integ,
                                dt,
                                shoulder_damping_scale=scale,
                                coupling_timeconst=0.002,
                                block="E",
                            )
                        )
        return pts
    if stage == "gate3pilot":
        return [
            P("discrete", 0.002, coupling_timeconst=0.0005, block="G3P"),
            P("discrete", 0.002, coupling_timeconst=0.0005, passive=False, block="G3P"),
        ]
    if stage == "gate3limits":
        pts = []
        for ref, imp in (
            (None, None),
            ((0.02, 1.0), (0.95, 0.99, 0.001)),
            ((0.01, 1.0), (0.95, 0.99, 0.001)),
            ((0.02, 1.0), (0.99, 0.995, 0.001)),
        ):
            pts.append(
                P(
                    "discrete",
                    0.002,
                    coupling_timeconst=0.0005,
                    limit_solref=ref,
                    limit_solimp=imp,
                    block="G3L",
                )
            )
        for integ in ("euler", "implicitfast"):
            pts.append(
                P(
                    integ,
                    0.002,
                    coupling_timeconst=0.0005,
                    limit_solref=(0.01, 1.0),
                    limit_solimp=(0.95, 0.99, 0.001),
                    block="G3L",
                )
            )
        return pts
    if stage == "gate3":
        # The passive_params pass on: integrator x dt x coupling time constant,
        # then the pass-off references at 2 ms.
        pts = [
            P(integ, dt, coupling_timeconst=tc, block="G3")
            for integ in ("discrete", "implicitfast", "euler")
            for dt in (0.002, 0.004, 0.005)
            for tc in (0.0005, 0.001, 0.002)
        ]
        pts += [
            P(integ, 0.002, coupling_timeconst=0.0005, passive=False, block="G3off")
            for integ in ("discrete", "implicitfast", "euler")
        ]
        return pts
    raise ValueError(f"unknown GPU stage {stage!r}")


def cpu_plan() -> list[SweepPoint]:
    """Configurations re-run on CPU to confirm the GPU stability verdicts."""
    P = SweepPoint
    return [
        P("discrete", 0.002, coupling_timeconst=0.0005, block="F"),
        P("discrete", 0.005, coupling_timeconst=0.0005, block="F"),
        P("discrete", 0.002, coupling_timeconst=0.002, block="F"),
        P("discrete", 0.002, block="F"),
        P("implicitfast", 0.002, coupling_timeconst=0.002, block="F"),
        P("euler", 0.002, coupling_timeconst=0.002, block="F"),
        P("discrete", 0.004, coupling_timeconst=0.002, block="F"),
        P("implicitfast", 0.004, coupling_timeconst=0.002, block="F"),
        P("euler", 0.002, explicit_damping=True, coupling_timeconst=0.002, block="F"),
        P(
            "discrete",
            0.002,
            iterations=4,
            ls_iterations=8,
            coupling_timeconst=0.002,
            block="F",
        ),
    ]


def _cpu_job(args: tuple[SweepPoint, str, int, float]) -> dict[str, Any]:
    p, scenario, seed, duration = args
    model = build_model(p, energy=True)
    Q, V = initial_states(model, scenario, 1, 1000 + seed)
    stats = fp.rollout_stats(
        model,
        duration=duration,
        excitation="none" if scenario == "drop" else "random",
        seed=seed,
        qpos_init=Q[0],
        qvel_init=V[0],
    )
    lim = [
        j
        for j in range(model.njnt)
        if model.jnt_limited[j] and int(model.jnt_type[j]) in (_HINGE, _SLIDE)
    ]
    return {
        "key": p.key,
        "scenario": scenario,
        "seed": seed,
        **stats,
        "n_limited": len(lim),
    }


def run_cpu(out: Path, procs: int, seeds: int, duration: float) -> None:
    """CPU (float64) rollouts of :func:`cpu_plan` for *seeds* seeds per scenario."""
    jobs = [
        (p, s, k, duration) for p in cpu_plan() for s in SCENARIOS for k in range(seeds)
    ]
    rows = []
    with mp.get_context("spawn").Pool(procs) as pool:
        for row in pool.imap_unordered(_cpu_job, jobs):
            rows.append(row)
            print(
                f"[cpu] {row['key']} {row['scenario']} seed{row['seed']} stable={row['stable']} "
                f"eq_m={row['eq_resid_max_m']:.2e} eq_rad={row['eq_resid_max_rad']:.2e}",
                flush=True,
            )
    summary = {}
    for p in cpu_plan():
        for s in SCENARIOS:
            sel = [r for r in rows if r["key"] == p.key and r["scenario"] == s]
            summary[f"{p.key}/{s}"] = {
                "survival": sum(r["stable"] for r in sel) / len(sel),
                "eq_resid_max_m": max(r["eq_resid_max_m"] for r in sel),
                "eq_resid_max_rad": max(r["eq_resid_max_rad"] for r in sel),
                "energy_max_gain_j": max(r["energy_max_gain_j"] for r in sel),
                "cpu_steps_per_s": float(
                    np.median([r["cpu_steps_per_s"] or 0 for r in sel])
                ),
                "t_fail_s": [r["t_fail_s"] for r in sel if r["t_fail_s"] is not None],
            }
    (out / "cpu.json").write_text(
        json.dumps({"runs": rows, "summary": summary}, indent=1, default=str)
    )
    for k, v in summary.items():
        print(f"[cpu-summary] {k}: {v}", flush=True)


# --- driver -----------------------------------------------------------------------------


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def write_csv(jsonl: Path) -> Path:
    """Tabulate *jsonl* into a CSV next to it."""
    rows = [
        _flatten(json.loads(line))
        for line in jsonl.read_text().splitlines()
        if line.strip()
    ]
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = jsonl.with_suffix(".csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def run_gpu(
    stage: str,
    out: Path,
    *,
    worlds: int,
    duration: float,
    num_envs: Sequence[int],
    budget_min: float,
    nconmax: int,
    njmax: int,
    blocks: Sequence[str] = (),
    limit_fail: bool = True,
) -> None:
    """Run the GPU points of *stage* (in *blocks*) not yet in its ``.jsonl``.

    The file is ``<out>/<stage>.jsonl``, or ``<out>/<stage>_<blocks>.jsonl`` when
    *blocks* (block-name prefixes) selects a subset, so jobs can split a stage.
    """
    name = "_".join([stage, "-".join(blocks)] if blocks else [stage])
    path = out / f"{name}{'' if limit_fail else '_nolimfail'}.jsonl"
    done = (
        {json.loads(x)["key"] for x in path.read_text().splitlines() if x.strip()}
        if path.exists()
        else set()
    )
    start = time.perf_counter()
    for p in plan(stage):
        if p.key in done or (blocks and not p.block.startswith(tuple(blocks))):
            continue
        if (time.perf_counter() - start) / 60 > budget_min:
            print(
                f"[sweep] budget of {budget_min} min reached; stopping before {p.key}",
                flush=True,
            )
            break
        tic = time.perf_counter()
        row: dict[str, Any] = {"key": p.key, **dataclasses.asdict(p)}
        try:
            row["stability"] = gpu_stability(
                p,
                worlds=worlds,
                duration=duration,
                nconmax=nconmax,
                njmax=njmax,
                limit_fail=limit_fail,
            )
            peaks = [row["stability"][s].get("nefc_max") or 0 for s in SCENARIOS]
            cons = [row["stability"][s].get("ncon_max") or 0 for s in SCENARIOS]
            if num_envs and max(row["stability"][s]["survival"] for s in SCENARIOS) > 0:
                row["throughput"] = gpu_throughput(
                    p,
                    num_envs,
                    nconmax=max(64, 2 * max(cons)),
                    njmax=max(256, 2 * max(peaks)),
                )
        except Exception as err:  # noqa: BLE001 - recorded in the results
            row["error"] = f"{type(err).__name__}: {err}"
        row["point_wall_s"] = time.perf_counter() - tic
        with path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        _print_row(row)
    print(f"[sweep] table {write_csv(path)}", flush=True)


def _print_row(row: dict[str, Any]) -> None:
    if "error" in row:
        print(
            f"[sweep] {row['key']}: ERROR {row['error']} ({row['point_wall_s']:.0f}s)",
            flush=True,
        )
        return
    s = row["stability"]
    parts = [
        f"{sc[:3]} surv={s[sc]['survival']:.3f} m={_g(s[sc]['eq_resid_m_max'])} "
        f"rad={_g(s[sc]['eq_resid_rad_max'])} pen={_g(s[sc]['pen_floor_m_p99'])} it={s[sc]['solver_niter_mean']:.1f}"
        for sc in SCENARIOS
    ]
    tp = row.get("throughput", {})
    sps = " ".join(
        f"{k.split('_')[0]}={v:.0f}"
        for k, v in tp.items()
        if k.endswith("env_steps_per_s")
    )
    print(
        f"[sweep] {row['key']}: {' | '.join(parts)} | {sps} ({row['point_wall_s']:.0f}s)",
        flush=True,
    )


def _g(x: float | None) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2e}"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--stage",
        required=True,
        choices=(
            "pilot",
            "main",
            "v2c",
            "final",
            "shoulder",
            "gate3pilot",
            "gate3limits",
            "gate3",
            "cpu",
            "table",
        ),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worlds", type=int, default=1024, help="worlds per scenario")
    ap.add_argument(
        "--duration", type=float, default=5.0, help="simulated seconds per run"
    )
    ap.add_argument(
        "--num-envs", default="1024,4096", help="throughput world counts ('' to skip)"
    )
    ap.add_argument(
        "--budget-min", type=float, default=1e9, help="stop starting points after this"
    )
    ap.add_argument(
        "--nconmax",
        type=int,
        default=256,
        help="contacts per world in the stability run",
    )
    ap.add_argument(
        "--njmax",
        type=int,
        default=1024,
        help="constraint rows per world in the stability run",
    )
    ap.add_argument(
        "--blocks", default="", help="comma list of block prefixes (default all)"
    )
    ap.add_argument(
        "--no-limit-fail",
        action="store_true",
        help="count only non-finite / |qvel| >= 1e3 worlds as failed",
    )
    ap.add_argument("--procs", type=int, default=6, help="CPU stage processes")
    ap.add_argument("--seeds", type=int, default=8, help="CPU stage seeds per scenario")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "cpu":
        run_cpu(args.out, args.procs, args.seeds, args.duration)
        return 0
    if args.stage == "table":
        for path in sorted(args.out.glob("*.jsonl")):
            print(write_csv(path))
        return 0
    envs = tuple(int(x) for x in args.num_envs.split(",") if x)
    run_gpu(
        args.stage,
        args.out,
        worlds=args.worlds,
        duration=args.duration,
        num_envs=envs,
        budget_min=args.budget_min,
        nconmax=args.nconmax,
        njmax=args.njmax,
        blocks=tuple(b for b in args.blocks.split(",") if b),
        limit_fail=not args.no_limit_fail,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
