#!/usr/bin/env python
"""Validation of the lumped thoracic joint (``spine_thoracic``) of ``myofullbody_v2``.

Stages (``--stage``), each writing ``<out>/<stage>.json``:

* ``static`` (CPU): neutral-pose invariance (poses, mass, COM, whole-body
  inertia, tendon lengths), moment arms about ``T7_T8_*`` against Bruno et al.
  2015 at 0, path-length continuity over each thoracic range, the
  single-joint vs distributed-motion endpoint error, the pure-moment
  lumbar/thoracic split and the ranges;
* ``digest`` (CPU): ``model_digest`` of the default and flexible-spine builds
  for the ``myosuite`` on ``PYTHONPATH`` (run once on this branch and once on
  the base commit, then compare);
* ``dynamics`` (CPU): unloaded posture (pelvis fixed, ctrl 0, with and without
  gravity), passive standing and a passive drop of 5 s;
* ``warp`` (GPU): 1024-world passive standing and drop of 5 s, overflow, and
  CPU-vs-Warp lumbar/thoracic difference after 0.5 s of random excitation;
* ``throughput`` (GPU): env-steps/s at 4096 worlds, off vs on, three repeats;
* ``env`` (CPU): ``myoMimicFullbodyV2-v0`` with the joint on, on a synthetic
  clip whose thoracic columns are held at neutral.

Example::

    python scripts/fullbody_v2/thoracic_validation.py --stage static --out $OUT
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_spine as asp
from myosuite.core.fullbody_v2.data.spine_params import AXES, LEVELS, load_spine_params
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path

BRUNO = Path("opensim_models/derived/bruno2015_thoracolumbar/moment_arms.csv")
# the flexible spine replaces the default's coupled lumbar and thoracic spine
LUMPED = FullbodyV2SpecConfig(
    fix_lumbar_range=False,
    enable_thoracic_spine=False,
    fix_thoracic_erector_paths=False,
    fix_trunk_mass=False,
    fix_trunk_com=False,
    enable_thoracic_extensors=False,
    fix_spine_passive=False,
)
SPINE = dataclasses.replace(LUMPED, enable_flexible_spine=True)
THORACIC = dataclasses.replace(SPINE, spine_thoracic=True)
CONFIGS = {
    "default": LUMPED,
    "spine": SPINE,
    "spine_coupled": dataclasses.replace(SPINE, spine_compliant_axes=()),
}


def _model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    return build_fullbody_v2_spec(cfg).compile()


def _lengths(m: mujoco.MjModel, d: mujoco.MjData, q: np.ndarray) -> np.ndarray:
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    mujoco.mj_transmission(m, d)
    return d.actuator_length.copy()


def moment_arms(m: mujoco.MjModel, h: float = 1e-5) -> dict[str, np.ndarray]:
    """``-dL/dq`` [m] of every actuator about each thoracic hinge at ``qpos0``."""
    d = mujoco.MjData(m)
    adr = asp.thoracic_qpos_addresses(m)
    out = {}
    for axis, a in adr.items():
        qp, qm = m.qpos0.copy(), m.qpos0.copy()
        qp[a] += h
        qm[a] -= h
        out[axis] = -(_lengths(m, d, qp) - _lengths(m, d, qm)) / (2 * h)
    return out


def bruno_moment_arms() -> dict[tuple[str, str], float]:
    """``{(muscle, axis): r}`` of Bruno's ``T7_T8_*`` at 0 (OpenSim moment arm)."""
    out = {}
    with biomech_refs_path(BRUNO).open() as f:
        for r in csv.DictReader(f):
            c = r["coordinate"]
            if c.startswith("T7_T8_") and abs(float(r["angle_rad"])) < 1e-9:
                out[(r["muscle"], c[-2:])] = float(r["moment_arm_m"])
    return out


def compare_bruno(m: mujoco.MjModel) -> dict[str, Any]:
    ours = moment_arms(m)
    ref = bruno_moment_arms()
    rows = []
    for a in range(m.nu):
        name = m.actuator(a).name
        key = name.replace(".", "_")
        for axis in AXES:
            if (key, axis) in ref:
                rows.append(
                    {
                        "muscle": name,
                        "axis": axis,
                        "ours_m": float(ours[axis][a]),
                        "bruno_m": ref[(key, axis)],
                    }
                )
    summary = {}
    for axis in AXES:
        r = [x for x in rows if x["axis"] == axis]
        err = np.array([x["ours_m"] - x["bruno_m"] for x in r])
        both = [x for x in r if abs(x["bruno_m"]) > 2e-3 or abs(x["ours_m"]) > 2e-3]
        same_sign = [np.sign(x["ours_m"]) == np.sign(x["bruno_m"]) for x in both]
        summary[axis] = {
            "n": len(r),
            "median_abs_err_m": float(np.median(np.abs(err))) if len(r) else None,
            "p90_abs_err_m": float(np.quantile(np.abs(err), 0.9)) if len(r) else None,
            "sign_agree_fraction": float(np.mean(same_sign)) if both else None,
            "corr": float(
                np.corrcoef([x["ours_m"] for x in r], [x["bruno_m"] for x in r])[0, 1]
            )
            if len(r) > 2
            else None,
        }
    # muscles that cross T7/T8 in Bruno but not here (attached below on both ends)
    lost = sorted(
        {
            x["muscle"]
            for x in rows
            if abs(x["bruno_m"]) > 5e-3 and abs(x["ours_m"]) < 1e-6
        }
    )
    return {"summary": summary, "lost_in_ours": lost, "rows": rows}


def continuity(m: mujoco.MjModel, n: int = 401) -> dict[str, Any]:
    """Largest path-length step [m] of each actuator over each thoracic range."""
    d = mujoco.MjData(m)
    adr = asp.thoracic_qpos_addresses(m)
    out = {}
    for axis, a in adr.items():
        lo, hi = m.jnt_range[m.joint(asp.THORACIC_JOINTS[axis]).id]
        grid = np.linspace(lo, hi, n)
        L = []
        for v in grid:
            q = m.qpos0.copy()
            q[a] = v
            L.append(_lengths(m, d, q))
        L = np.array(L)
        step = np.abs(np.diff(L, axis=0))
        second = np.abs(np.diff(L, 2, axis=0))
        i = int(np.argmax(step.max(axis=0)))
        out[axis] = {
            "dq_rad": float(grid[1] - grid[0]),
            "max_step_m": float(step.max()),
            "worst": m.actuator(i).name,
            "max_second_diff_m": float(second.max()),
            "worst_second": m.actuator(int(np.argmax(second.max(axis=0)))).name,
        }
    return out


def invariance(off: mujoco.MjModel, on: mujoco.MjModel) -> dict[str, float]:
    da, db = mujoco.MjData(off), mujoco.MjData(on)
    mujoco.mj_forward(off, da)
    mujoco.mj_forward(on, db)
    out = {"site_pos": 0.0, "site_mat": 0.0, "geom_pos": 0.0, "geom_mat": 0.0}
    for kind in ("site", "geom"):
        for i in range(getattr(off, "n" + kind)):
            name = getattr(off, kind)(i).name
            if not name:
                continue
            j = getattr(on, kind)(name).id
            for f, key in (("xpos", "pos"), ("xmat", "mat")):
                diff = np.abs(
                    getattr(da, f"{kind}_{f}")[i] - getattr(db, f"{kind}_{f}")[j]
                ).max()
                out[f"{kind}_{key}"] = max(out[f"{kind}_{key}"], float(diff))
    ma, mb = np.zeros((off.nv, off.nv)), np.zeros((on.nv, on.nv))
    mujoco.mj_fullM(off, da, ma)
    mujoco.mj_fullM(on, db, mb)
    out["total_mass"] = float(abs(off.body_subtreemass[1] - on.body_subtreemass[1]))
    out["com"] = float(np.abs(da.subtree_com[1] - db.subtree_com[1]).max())
    out["root_inertia_6x6"] = float(np.abs(ma[:6, :6] - mb[:6, :6]).max())
    out["actuator_length"] = float(
        np.abs(da.actuator_length - db.actuator_length).max()
    )
    out["ten_length"] = float(np.abs(da.ten_length - db.ten_length).max())
    return out


def pure_moment_split(m: mujoco.MjModel, moment: float = 5.0) -> dict[str, Any]:
    """Lumbar (sum of levels) and thoracic angles [deg] under a pure moment on the
    upper thorax, sacrum fixed, no gravity or muscles (springs only)."""
    from scipy.optimize import fsolve

    joints = [asp.level_joint(lv, a) for a in AXES for lv in LEVELS] + list(
        asp.THORACIC_JOINTS.values()
    )
    qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in joints])
    dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])
    b = m.body(asp.UPPER_BODY).id
    out = {}
    for axis, col in (("FE", 2), ("LB", 0), ("AR", 1)):
        for sign in (-1.0, 1.0):
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            rot = d.xmat[b].reshape(3, 3)
            tau = sign * moment * rot[:, col]
            jr = np.zeros((3, m.nv))

            def resid(x: np.ndarray) -> np.ndarray:
                d.qpos[:] = m.qpos0
                d.qpos[qadr] = x
                mujoco.mj_forward(m, d)
                mujoco.mj_jacBody(m, d, None, jr, b)
                return (d.qfrc_spring + jr.T @ tau)[dadr]

            x = fsolve(resid, np.zeros(len(joints)), xtol=1e-12)
            lum = sum(x[joints.index(asp.level_joint(lv, axis))] for lv in LEVELS)
            tho = x[joints.index(asp.THORACIC_JOINTS[axis])]
            out[f"{axis}{'+' if sign > 0 else '-'}"] = {
                "lumbar_deg": float(np.degrees(lum)),
                "thoracic_deg": float(np.degrees(tho)),
                "thoracic_share": float(tho / (lum + tho)),
                "residual": float(np.abs(resid(x)).max()),
            }
    return out


def endpoint_error(m: mujoco.MjModel) -> dict[str, Any]:
    """Single hinge at T7/T8 vs the same rotation spread evenly over the 11 T1-T12
    discs (centroid midpoints of consecutive torso meshes + the lumbar offset):
    position error [mm] of T1, the shoulder roots and the head COM."""
    p = load_spine_params().thoracic
    centers = []
    for k in range(1, 12):
        a = m.geom_pos[m.geom(f"torso_geom_{k}").id]
        b = m.geom_pos[m.geom(f"torso_geom_{k + 1}").id]
        mid = 0.5 * (a + b)
        centers.append(mid + np.array([p.center()[0] - (-0.0566331009), 0.0, 0.0]))
    points = {
        "T1": m.geom_pos[m.geom("torso_geom_12").id],
        "arm_root": np.array([0.0283, 0.3769, 0.0255]),
        "head_com": np.array([0.002, 0.559, 0.0]),
    }
    axes = {
        "FE": np.array([0, 0, 1.0]),
        "LB": np.array([1.0, 0, 0]),
        "AR": np.array([0, 1.0, 0]),
    }
    out = {}
    for axis, u in axes.items():
        lo, hi = p.range_of(axis)
        for ang in (lo, hi):
            for name, x in points.items():
                single = _rot(u, ang) @ (x - np.array(p.center())) + np.array(
                    p.center()
                )
                dist = x.copy()
                # cranial discs first: their rotations act before the lower discs move them
                for c in centers[::-1]:
                    if c[1] < x[1]:
                        dist = _rot(u, ang / len(centers)) @ (dist - c) + c
                out[f"{axis}{ang:+.3f}_{name}_mm"] = float(
                    1e3 * np.linalg.norm(single - dist)
                )
    return out


def _rot(u: np.ndarray, a: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, u, a)
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def stage_static(out: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for name, cfg in (("spine", SPINE), ("spine_coupled", CONFIGS["spine_coupled"])):
        off = _model(cfg)
        on = _model(dataclasses.replace(cfg, spine_thoracic=True))
        res[name] = {"invariance": invariance(off, on), "nv": [off.nv, on.nv]}
    on = _model(THORACIC)
    res["bruno"] = compare_bruno(on)
    res["continuity"] = continuity(on)
    res["pure_moment_5Nm"] = pure_moment_split(on, 5.0)
    res["pure_moment_2Nm"] = pure_moment_split(on, 2.0)
    res["endpoint_error"] = endpoint_error(on)
    p = load_spine_params()
    res["ranges_deg"] = {
        a: {
            "lumbar": [float(np.degrees(v)) for v in p.range_of(a)],
            "thoracic": [float(np.degrees(v)) for v in p.thoracic.range_of(a)],
            "thoracic_share_of_total_range": float(
                np.ptp(p.thoracic.range_of(a))
                / (np.ptp(p.thoracic.range_of(a)) + np.ptp(p.range_of(a)))
            ),
        }
        for a in AXES
    }
    lr = []
    d = mujoco.MjData(on)
    adr = asp.thoracic_qpos_addresses(on)
    for axis, a in adr.items():
        for v in on.jnt_range[on.joint(asp.THORACIC_JOINTS[axis]).id]:
            q = on.qpos0.copy()
            q[a] = v
            L = _lengths(on, d, q)
            bad = np.flatnonzero(
                (L < on.actuator_lengthrange[:, 0] - 1e-9)
                | (L > on.actuator_lengthrange[:, 1] + 1e-9)
            )
            lr.extend(on.actuator(int(i)).name for i in bad)
    res["outside_lengthrange_at_thoracic_limits"] = sorted(set(lr))
    return res


def stage_digest(out: Path) -> dict[str, Any]:
    from myo_sim.scaling import model_digest

    import myosuite

    return {
        "myosuite_path": myosuite.__file__,
        "digests": {k: model_digest(_model(c)) for k, c in CONFIGS.items()},
    }


def _fixed_pelvis(cfg: FullbodyV2SpecConfig, gravity: bool) -> mujoco.MjModel:
    spec = build_fullbody_v2_spec(cfg)
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
    m = spec.compile()
    if not gravity:
        m.opt.gravity[:] = 0.0
    return m


def unloaded_posture(
    cfg: FullbodyV2SpecConfig, gravity: bool, seconds: float = 4.0
) -> dict[str, Any]:
    m = _fixed_pelvis(cfg, gravity)
    d = mujoco.MjData(m)
    from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

    q = m.qpos0.copy()
    project_joint_couplings(JointCouplings.from_model(m), q)
    d.qpos[:] = q
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    res = {
        "lumbar_total_deg": {
            a: float(np.degrees(asp.total_angle(m, d.qpos, a))) for a in AXES
        },
        "max_qvel_end": float(np.abs(d.qvel).max()),
        "finite": bool(np.isfinite(d.qpos).all()),
    }
    names = {m.joint(j).name for j in range(m.njnt)}
    if asp.THORACIC_JOINTS["FE"] in names:
        res["thoracic_deg"] = {
            a: float(np.degrees(d.qpos[i]))
            for a, i in asp.thoracic_qpos_addresses(m).items()
        }
    return res


def stage_dynamics(out: Path) -> dict[str, Any]:
    from myosuite.biomechanics.fullbody_parity import rollout_stats

    res: dict[str, Any] = {}
    for name, cfg in (("spine", SPINE), ("thoracic", THORACIC),
                      ("thoracic_coupled", dataclasses.replace(CONFIGS["spine_coupled"], spine_thoracic=True))):  # fmt: skip
        res[f"unloaded_{name}_nogravity"] = unloaded_posture(cfg, gravity=False)
        res[f"unloaded_{name}_gravity"] = unloaded_posture(cfg, gravity=True)
        m = _model(cfg)
        for key, h in (("standing", 0.0), ("drop", 0.05)):
            s = rollout_stats(m, duration=5.0, excitation="none", drop_height=h)
            res[f"{key}_{name}"] = {
                k: v for k, v in s.items() if not isinstance(v, (list, dict))
            }
    return res


def _warp_run(
    m: mujoco.MjModel,
    nworld: int,
    steps: int,
    drop: float,
    ctrl: np.ndarray | None,
    seed: int = 0,
):
    import mujoco_warp as mjwarp
    import warp as wp
    from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings

    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    project_joint_couplings(JointCouplings.from_model(m), q)
    q[2] += drop
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    with wp.ScopedDevice("cuda:0"):
        wm = mjwarp.put_model(m)
        wm.opt.warn_overflow = 0
        wd = mjwarp.put_data(m, d, nworld=nworld, nconmax=m.nconmax, njmax=m.njmax)
        if ctrl is not None:
            wd.ctrl.assign(np.tile(ctrl, (nworld, 1)).astype(np.float32))
        overflow, max_nacon, max_nefc = 0, 0, 0
        for k in range(steps):
            mjwarp.step(wm, wd)
            if k % 25 == 0 or k == steps - 1:
                overflow |= int(np.bitwise_or.reduce(wd.overflow.numpy().ravel()))
                max_nacon = max(max_nacon, int(wd.nacon.numpy().max()))
                max_nefc = max(max_nefc, int(wd.nefc.numpy().max()))
        wp.synchronize()
        qpos = wd.qpos.numpy()
        qvel = wd.qvel.numpy()
        nacon = int(wd.nacon.numpy().max())
        nefc = int(wd.nefc.numpy().max())
    return d, qpos, qvel, overflow, nacon, nefc, max_nacon, max_nefc


def stage_warp(out: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for name, cfg in (("spine", SPINE), ("thoracic", THORACIC)):
        m = _model(cfg)
        for key, drop in (("standing", 0.0), ("drop", 0.05)):
            t = time.perf_counter()
            _, qpos, qvel, ovf, nacon, nefc, peak_con, peak_efc = _warp_run(
                m, 1024, int(5.0 / m.opt.timestep), drop, None
            )
            finite = np.isfinite(qpos).all(axis=1) & np.isfinite(qvel).all(axis=1)
            res[f"{key}_{name}"] = {
                "worlds": 1024,
                "finite_worlds": int(finite.sum()),
                "max_abs_qvel_end": float(np.nanmax(np.abs(qvel))),
                "overflow_bits": ovf,
                "nacon_end": nacon,
                "nacon_peak_sampled": peak_con,
                "nconmax_per_world": int(m.nconmax),
                "nefc_end_max": nefc,
                "nefc_peak_sampled": peak_efc,
                "njmax": int(m.njmax),
                "root_z_end_mean": float(np.nanmean(qpos[:, 2])),
                "wall_s": time.perf_counter() - t,
            }
            if name == "thoracic":
                adr = asp.thoracic_qpos_addresses(m)
                res[f"{key}_{name}"]["thoracic_end_deg_mean"] = {
                    a: float(np.degrees(np.nanmean(qpos[:, i]))) for a, i in adr.items()
                }
        # CPU vs Warp, the existing spine Warp test's protocol (0.5 s, random ctrl)
        rng = np.random.default_rng(0)
        ctrl = rng.uniform(0.0, 1.0, m.nu)
        d, *_ = _warp_run(m, 1, 0, 0.0, None)
        d.ctrl[:] = ctrl
        for _ in range(250):
            mujoco.mj_step(m, d)
        _, qpos, _, ovf, _, _, _, _ = _warp_run(m, 64, 250, 0.0, ctrl)
        idx = list(asp.lumbar_qpos_addresses(m).values())
        if name == "thoracic":
            idx += list(asp.thoracic_qpos_addresses(m).values())
        res[f"cpu_vs_warp_{name}"] = {
            "max_abs_diff_rad": float(np.abs(qpos[0, idx] - d.qpos[idx]).max()),
            "tolerance_rad": 0.02,
            "overflow_bits": ovf,
            "finite": bool(np.isfinite(qpos).all()),
        }
    return res


def stage_throughput(out: Path) -> dict[str, Any]:
    from myosuite.biomechanics.fullbody_parity import warp_throughput

    models = {"spine": _model(SPINE), "thoracic": _model(THORACIC)}
    res: dict[str, Any] = {"repeats": []}
    for r in range(3):
        cr = warp_throughput(
            models,
            num_envs=(4096,),
            steps=200,
            warmup_steps=50,
            nconmax={k: int(v.nconmax) for k, v in models.items()},
            njmax={k: int(v.njmax) for k, v in models.items()},
            seed=r,
        )
        res["repeats"].append(
            dataclasses.asdict(cr) if dataclasses.is_dataclass(cr) else str(cr)
        )
    return res


def stage_env(out: Path) -> dict[str, Any]:
    from myosuite import make_env
    from myosuite.core.config import EnvConfig
    from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    name = resolve_model("myofullbody_v2", THORACIC)
    m = compiled_body(name)
    clip = out / "thoracic_synthetic_clip.npz"
    write_synthetic_clip(clip, m, 1.5, 1.0, 0.3, 0, model_name=name)
    data = dict(np.load(clip, allow_pickle=False))
    for i in asp.thoracic_qpos_addresses(m).values():
        data["qpos"][:, i] = m.qpos0[i]
    np.savez(clip, **data)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": THORACIC}
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    u = env.unwrapped
    obs, _ = env.reset(seed=0)
    rewards = []
    for _ in range(20):
        obs, r, term, trunc, _ = env.step(np.full(u.action_space.shape, 0.1))
        rewards.append(float(r))
    adr = asp.thoracic_qpos_addresses(u.model)
    res = {
        "model": name,
        "obs_shape": list(obs.shape),
        "obs_finite": bool(np.isfinite(obs).all()),
        "rewards": rewards,
        "thoracic_deg_after_20_steps": {
            a: float(np.degrees(u.data.qpos[i])) for a, i in adr.items()
        },
        "indep_joints_include_thoracic": all(
            j in u.info.indep_names for j in asp.THORACIC_JOINTS.values()
        ),
    }
    # what the existing v2 clips do: their fingerprint differs
    from myosuite.envs.myo.tasks.mimic.tracking.models import kinematic_fingerprint

    res["fingerprint_differs_from_v2"] = kinematic_fingerprint(
        name
    ) != kinematic_fingerprint(resolve_model("myofullbody_v2", SPINE))
    env.close()
    return res


STAGES = {
    "static": stage_static,
    "digest": stage_digest,
    "dynamics": stage_dynamics,
    "warp": stage_warp,
    "throughput": stage_throughput,
    "env": stage_env,
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stage", choices=sorted(STAGES), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    res = STAGES[args.stage](args.out)
    res["wall_s"] = time.perf_counter() - t
    path = args.out / f"{args.stage}{args.tag}.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    print(path)


if __name__ == "__main__":
    main()
