"""Why do CPU and mjlab zero-excitation rollouts of the v2 body diverge?

Rolls the ``myoMimicFullbodyV2-v0`` task out with zero excitation from the clip start
(the eval script's setup) and measures when trajectories part (an independent joint
> 0.1 rad or the root > 5 cm apart, the eval script's rule).

``--mode cpu``: CPU only, a rollout against the same rollout with the independent
joints perturbed by ``--eps`` rad, per body config (the dynamics' own sensitivity,
without Warp); also contacts, solver iterations at their limit, and the first
non-foot ground contact. ``--mode gpu``: CPU vs mjlab and mjlab vs mjlab (a second
rollout of the same env) per config, Warp solver-limit flags, and mjlab throughput.
Writes one JSON line per config to ``--out``. The clips are read from the external
reference data (``$MYOSUITE_BIOMECH_REFS``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import eval_fullbody_v2_biomech as ev  # noqa: E402

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, solver  # noqa: E402
from myosuite.core.fullbody_v2.config import pass_toggles  # noqa: E402
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: E402
from myosuite.physics.joint_coupling import project_joint_couplings  # noqa: E402

CLIP_NAME = "AB06_treadmill_speed125.npz"
TOLERANCE = os.environ.get("G6_TOLERANCE")
if TOLERANCE is not None:
    _apply = solver.apply

    def _apply_tol(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
        spec = _apply(spec, cfg)
        spec.option.tolerance = float(TOLERANCE)
        return spec

    solver.apply = _apply_tol

DEFAULT_ON = [t for t in pass_toggles() if getattr(FullbodyV2SpecConfig(), t)]


def configs(names: list[str]) -> dict[str, FullbodyV2SpecConfig]:
    """Named configs: ``v2``, ``native``, ``v2-<toggle>``, ``native+<toggle>``,
    ``v2@it<I>ls<L>``."""
    out = {}
    for n in names:
        if n == "v2":
            out[n] = FullbodyV2SpecConfig()
        elif n == "native":
            out[n] = FullbodyV2SpecConfig.all_passes_off()
        elif n.startswith("v2-"):
            off = dict.fromkeys(n[3:].split("-"), False)
            out[n] = dataclasses.replace(FullbodyV2SpecConfig(), **off)
        elif n.startswith("native+"):
            on = dict.fromkeys(n[7:].split("+"), True)
            out[n] = FullbodyV2SpecConfig.all_passes_off(**on)
        elif n.startswith("v2@it"):
            it, ls = n[5:].split("ls")
            out[n] = FullbodyV2SpecConfig(iterations=int(it), ls_iterations=int(ls))
        else:
            raise ValueError(n)
    return out


def kwargs(cfg: FullbodyV2SpecConfig) -> dict:
    native = cfg == FullbodyV2SpecConfig.all_passes_off()
    folder = "myofullbody_v2_native" if native else "myofullbody_v2"
    clip = str(biomech_refs_path("clips", "camargo2021", folder, CLIP_NAME))
    return ev.task_kwargs(clip, "myofullbody_v2", cfg, terminate=False)


def start_state(env) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Joint name -> (qpos, qvel) of the task env at the clip start."""
    u = env.unwrapped
    env.reset(seed=0, options={"clip": 0})
    m, d = u.model, u.data
    out = {}
    for j in range(m.njnt):
        nq = {0: 7, 1: 4}.get(int(m.jnt_type[j]), 1)
        nv = {0: 6, 1: 3}.get(int(m.jnt_type[j]), 1)
        qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
        out[m.joint(j).name] = (
            d.qpos[qa : qa + nq].copy(),
            d.qvel[da : da + nv].copy(),
        )
    return out


def scene_rollout(
    cfg: FullbodyV2SpecConfig, start: dict, steps: int, eps: float = 0.0
) -> dict:
    """Zero-excitation rollout of the task's CPU scene of *cfg* (no clip needed), from
    *start* by joint name with the couplings projected, every physics substep."""
    from myosuite.envs.myo.tasks.mimic.tracking import models  # noqa: PLC0415

    m = models.compiled_scene(models.fullbody_v2_model(cfg))
    d = mujoco.MjData(m)
    info = models.ModelInfo(m)
    for j in range(m.njnt):
        name = m.joint(j).name
        if name in start:
            qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
            q, v = start[name]
            d.qpos[qa : qa + len(q)], d.qvel[da : da + len(v)] = q, v
    if eps:
        sign = np.random.default_rng(0).choice([-1.0, 1.0], len(info.indep_qadr))
        d.qpos[info.indep_qadr] += eps * sign
    q = d.qpos.copy()
    v = d.qvel.copy()
    project_joint_couplings(info.couplings, q, v)
    d.qpos[:], d.qvel[:] = q, v
    mujoco.mj_forward(m, d)
    decim = 5
    floor = m.geom("terrain").id
    feet = {m.body(b).id for b in ("calcn_r", "toes_r", "calcn_l", "toes_l")}
    qs, ncon, at_limit, first_body = [], [], 0, None
    for k in range(steps):
        for _ in range(decim):
            mujoco.mj_step(m, d)
            at_limit += int(d.solver_niter[0] >= m.opt.iterations)
        qs.append(d.qpos.copy())
        ncon.append(int(d.ncon))
        if first_body is None:
            for i in range(d.ncon):
                c = d.contact[i]
                other = c.geom2 if c.geom1 == floor else c.geom1
                if floor in (c.geom1, c.geom2) and m.geom_bodyid[other] not in feet:
                    first_body = (
                        (k + 1) * decim * m.opt.timestep,
                        m.body(m.geom_bodyid[other]).name,
                    )
                    break
    return {
        "q": np.array(qs),
        "info": info,
        "dt": decim * m.opt.timestep,
        "ncon": ncon,
        "solver_at_limit_frac": at_limit / (steps * decim),
        "first_nonfoot_ground_contact": first_body,
    }


def cpu_rollout(env, steps: int, eps: float = 0.0) -> dict:
    """Zero-excitation CPU rollout, the independent joints offset by *eps* after reset."""
    u = env.unwrapped
    env.reset(seed=0, options={"clip": 0})
    m, d, info = u.model, u.data, u.info
    if eps:
        sign = np.random.default_rng(0).choice([-1.0, 1.0], len(info.indep_qadr))
        d.qpos[info.indep_qadr] += eps * sign
        q = d.qpos.copy()
        project_joint_couplings(info.couplings, q)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
    floor = m.geom("terrain").id
    feet = {m.body(b).id for b in ("calcn_r", "toes_r", "calcn_l", "toes_l")}
    q, ncon, at_limit, first_body = [], [], 0, None
    zero = np.zeros(m.nu)
    for k in range(steps):
        env.step(zero)
        q.append(d.qpos.copy())
        ncon.append(int(d.ncon))
        at_limit += int(d.solver_niter[0] >= m.opt.iterations)
        if first_body is None:
            for i in range(d.ncon):
                c = d.contact[i]
                other = c.geom2 if c.geom1 == floor else c.geom1
                if floor in (c.geom1, c.geom2) and m.geom_bodyid[other] not in feet:
                    first_body = (k + 1, m.body(m.geom_bodyid[other]).name)
                    break
    return {
        "q": np.array(q),
        "ncon": ncon,
        "solver_at_limit_frac": at_limit / steps,
        "first_nonfoot_ground_contact": None
        if first_body is None
        else {"t_s": first_body[0] * u._ctrl_dt, "body": first_body[1]},
        "dt": u._ctrl_dt,
    }


def mjlab_rollout(env, steps: int) -> dict:
    import mujoco_warp as mjwarp  # noqa: PLC0415
    import torch  # noqa: PLC0415

    u = env.unwrapped
    env.reset()
    sd, wd = u.sim.data, u.sim.wp_data
    zero = torch.zeros((1, u.action_manager.total_action_dim), device=u.device)
    q, niter, flags, nacon = [], [], 0, []
    for _ in range(steps):
        env.step(zero)
        q.append(sd.qpos[0].double().cpu().numpy())
        niter.append(int(wd.solver_niter.numpy()[0]))
        flags |= int(np.bitwise_or.reduce(wd.overflow.numpy()))
        nacon.append(int(wd.nacon.numpy()[0]))
    names = [
        f.name
        for f in mjwarp.OverflowType
        if f.value and f.name != "ALL" and flags & f.value
    ]
    return {"q": np.array(q), "niter": niter, "flags": names, "nacon": nacon}


def divergence(qa: np.ndarray, qb: np.ndarray, info, dt: float) -> dict:
    n = min(len(qa), len(qb))
    dq = np.abs(qa[:n, info.indep_qadr] - qb[:n, info.indep_qadr]).max(1)
    a = info.root_qadr
    dr = np.linalg.norm(qa[:n, a : a + 3] - qb[:n, a : a + 3], axis=1)
    div = np.flatnonzero((dq > 0.1) | (dr > 0.05))
    marks = {}
    for t in (0.02, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        k = int(round(t / dt)) - 1
        if k < n:
            marks[f"{t:g}s"] = float(dq[: k + 1].max())
    return {
        "divergence_time_s": float((div[0] + 1) * dt) if len(div) else None,
        "max_joint_diff_rad_first10": float(dq[:10].max()),
        "max_joint_diff_rad_by_time": marks,
    }


def throughput(cfg: FullbodyV2SpecConfig, device: str, n: int, steps: int) -> float:
    import torch  # noqa: PLC0415
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415

    env = make_env(
        EnvConfig(ev.ENV_ID, backend="mjlab", num_envs=n, task_kwargs=kwargs(cfg)),
        device=device,
    )
    u = env.unwrapped
    u.sim.wp_model.opt.warn_overflow = 0
    u.sim.create_graph()
    env.reset()
    zero = torch.zeros((n, u.action_manager.total_action_dim), device=u.device)
    for _ in range(20):
        env.step(zero)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(zero)
    torch.cuda.synchronize()
    sps = n * steps / (time.perf_counter() - t0)
    env.close()
    return sps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    p.add_argument("--configs", required=True, help="comma list (see configs())")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--throughput-envs", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = None
    if args.mode == "cpu":
        ref_env = ev.make_cpu_env(kwargs(FullbodyV2SpecConfig()))
        start = start_state(ref_env)
        steps = int(round(args.seconds / ref_env.unwrapped._ctrl_dt))
        env_q = cpu_rollout(ref_env, steps)["q"]
        ref_env.close()
    for name, cfg in configs(args.configs.split(",")).items():
        rec: dict = {"config": name, "tolerance": TOLERANCE}
        t0 = time.perf_counter()
        try:
            if args.mode == "cpu":
                base = scene_rollout(cfg, start, steps)
                if name == "v2":
                    rec["scene_vs_task_env_max"] = float(
                        np.abs(base["q"] - env_q).max()
                    )
                again = scene_rollout(cfg, start, steps)
                pert = scene_rollout(cfg, start, steps, args.eps)
                info = base["info"]
                rec.update(
                    eps_rad=args.eps,
                    cpu_vs_cpu_repeat_max=float(np.abs(base["q"] - again["q"]).max()),
                    cpu_vs_perturbed=divergence(base["q"], pert["q"], info, base["dt"]),
                    ncon_max=max(base["ncon"]),
                    solver_at_limit_frac_cpu=base["solver_at_limit_frac"],
                    first_nonfoot_ground_contact=base["first_nonfoot_ground_contact"],
                    root_height_end=float(base["q"][-1, info.root_qadr + 2]),
                )
            else:
                mj_env = ev.make_mjlab_env(kwargs(cfg), args.device)
                cpu = ev.make_cpu_env(kwargs(cfg))
                info = cpu.unwrapped.info
                steps = int(round(args.seconds / cpu.unwrapped._ctrl_dt))
                base = cpu_rollout(cpu, steps)
                again = cpu_rollout(cpu, steps)
                rec.update(
                    ncon_max=max(base["ncon"]),
                    solver_at_limit_frac_cpu=base["solver_at_limit_frac"],
                    first_nonfoot_ground_contact=base["first_nonfoot_ground_contact"],
                    root_height_end=float(base["q"][-1, info.root_qadr + 2]),
                    cpu_vs_cpu_repeat_max=float(np.abs(base["q"] - again["q"]).max()),
                )
                r1, r2 = mjlab_rollout(mj_env, steps), mjlab_rollout(mj_env, steps)
                rec["cpu_vs_mjlab"] = divergence(base["q"], r1["q"], info, base["dt"])
                rec["cpu_vs_mjlab_run2"] = divergence(
                    base["q"], r2["q"], info, base["dt"]
                )
                rec["mjlab_vs_mjlab"] = divergence(r1["q"], r2["q"], info, base["dt"])
                rec["mjlab_vs_mjlab_max_first10"] = float(
                    np.abs(r1["q"][:10] - r2["q"][:10]).max()
                )
                rec["warp_flags"] = r1["flags"]
                rec["warp_niter_mean"] = float(np.mean(r1["niter"]))
                rec["warp_niter_at_limit_frac"] = float(
                    np.mean(np.array(r1["niter"]) >= cfg.iterations)
                )
                rec["warp_nacon_max"] = max(r1["nacon"])
                mj_env.close()
                if args.throughput_envs:
                    rec["mjlab_env_steps_per_s"] = throughput(
                        cfg, args.device, args.throughput_envs, 100
                    )
                cpu.close()
        except Exception as err:  # noqa: BLE001 - recorded per config
            rec["error"] = f"{type(err).__name__}: {err}"
        rec["wall_s"] = round(time.perf_counter() - t0, 1)
        print(json.dumps(rec), flush=True)
        with args.out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
