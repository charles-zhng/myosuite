"""Cost and effect of the v2 Newton iteration budget on MuJoCo Warp.

For each ``iterations/ls_iterations`` budget, on the ``myoMimicFullbodyV2-v0`` scene
(default body, ``discrete``, 2 ms):

* ``raw``: ``mujoco_warp.step`` of the compiled scene, every world from the CPU task's
  clip-start state (the synthetic clip of the tests, 10 s), ``ctrl ~ U(0, 1)`` per world resampled every 50 ms. Throughput is
  a CUDA graph of one step launched ``--steps`` times (median of ``--reps``);
  diagnostics then read, every step for ``--diag-steps`` steps, the fraction of worlds
  whose solver stopped at ``iterations`` unconverged (``OverflowType.ITERATIONS``), at
  the line-search limit (``LS_ITERATIONS``), at ``solver_niter == iterations``, and the
  mean ``solver_niter``.
* ``task``: the mjlab twin from ``make_env(..., backend="mjlab")`` on a synthetic clip,
  actions ``U(-1, 1)``; the same quantities per physics substep, and env-steps/s.

Budgets are run in order and then the first again, to expose drift. One JSON line per
(mode, budget, num_envs) to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID


def write_clip(path: Path) -> str:
    """A 10 s synthetic walking clip fitted to the default v2 body (the tests' clip)."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    name = resolve_model(V2_MODEL)
    write_synthetic_clip(path, compiled_body(name), 10.0, 1.0, 0.3, 0, model_name=name)
    return str(path)


def task_kwargs(cfg: FullbodyV2SpecConfig, clip: str) -> dict[str, Any]:
    """Task kwargs of the default v2 body with *cfg*'s solver budget."""
    return {"overrides": {"motion.clips": clip}, "body": cfg}


def solver_stats(
    overflow: np.ndarray, niter: np.ndarray, iterations: int
) -> dict[str, float]:
    """Per-world fractions and mean iterations of one step's buffers."""
    import mujoco_warp as mjwarp  # noqa: PLC0415

    it = int(mjwarp.OverflowType.ITERATIONS)
    ls = int(mjwarp.OverflowType.LS_ITERATIONS)
    return {
        "iter_flag": float(np.mean(overflow & it != 0)),
        "ls_flag": float(np.mean(overflow & ls != 0)),
        "niter_at_limit": float(np.mean(niter >= iterations)),
        "niter_mean": float(np.mean(niter)),
    }


def mean_stats(rows: list[dict[str, float]]) -> dict[str, float]:
    """Average of :func:`solver_stats` rows."""
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def raw(cfg: FullbodyV2SpecConfig, n: int, args: argparse.Namespace) -> dict[str, Any]:
    """Throughput and solver statistics of bare ``mujoco_warp.step``."""
    import mujoco_warp as mjwarp  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=task_kwargs(cfg, args.clip)))
    env.reset(seed=0)
    u = env.unwrapped
    model, data = u.model, u.data
    assert (model.opt.iterations, model.opt.ls_iterations) == (
        cfg.iterations,
        cfg.ls_iterations,
    )
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(0)
    with wp.ScopedDevice(args.device):
        wm = mjwarp.put_model(model)
        wm.opt.warn_overflow = 0
        wd = mjwarp.put_data(
            model, data, nworld=n, nconmax=cfg.nconmax, njmax=cfg.njmax
        )
        wd.ctrl.assign(rng.uniform(0.0, 1.0, (n, model.nu)).astype(np.float32))
        mjwarp.step(wm, wd)
        with wp.ScopedCapture() as capture:
            mjwarp.step(wm, wd)
        rows = []
        resample = round(0.05 / model.opt.timestep)
        for k in range(args.diag_steps):
            if k % resample == 0:
                wd.ctrl.assign(rng.uniform(0.0, 1.0, (n, model.nu)).astype(np.float32))
            wd.overflow.zero_()
            wp.capture_launch(capture.graph)
            rows.append(
                solver_stats(
                    wd.overflow.numpy(), wd.solver_niter.numpy(), cfg.iterations
                )
            )
        finite = bool(np.isfinite(wd.qpos.numpy()).all())
        sps = []
        for _ in range(args.reps):
            wp.synchronize()
            tic = time.perf_counter()
            for _ in range(args.steps):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            sps.append(n * args.steps / (time.perf_counter() - tic))
    env.close()
    return {
        "steps_per_s": statistics.median(sps),
        "steps_per_s_reps": sps,
        "finite": finite,
        **mean_stats(rows),
    }


def task(cfg: FullbodyV2SpecConfig, n: int, args: argparse.Namespace) -> dict[str, Any]:
    """Throughput and per-substep solver statistics of the mjlab twin."""
    import torch  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    env = make_env(
        EnvConfig(
            MIMIC_V2_ENV_ID,
            backend="mjlab",
            num_envs=n,
            task_kwargs=task_kwargs(cfg, args.clip),
        ),
        device=args.device,
    )
    u = env.unwrapped
    mj = u.cfg.sim.mujoco
    assert (mj.iterations, mj.ls_iterations) == (cfg.iterations, cfg.ls_iterations)
    sim = u.sim
    sim.wp_model.opt.warn_overflow = 0
    sim.create_graph()
    env.reset()
    nu = u.action_manager.total_action_dim
    gen = torch.Generator(device=args.device).manual_seed(0)

    def act() -> torch.Tensor:
        return torch.rand((n, nu), device=args.device, generator=gen) * 2 - 1

    for _ in range(10):
        env.step(act())
    sps = []
    for _ in range(args.reps):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for _ in range(args.task_steps):
            env.step(act())
        torch.cuda.synchronize()
        sps.append(n * args.task_steps / (time.perf_counter() - tic))

    wd = sim.wp_data
    overflow = wp.to_torch(wd.overflow)
    niter = wp.to_torch(wd.solver_niter)
    rows: list[dict[str, float]] = []
    step = sim.step

    def monitored(*a: Any, **kw: Any) -> Any:
        overflow.zero_()
        torch.cuda.synchronize()
        out = step(*a, **kw)
        wp.synchronize()
        rows.append(
            solver_stats(overflow.cpu().numpy(), niter.cpu().numpy(), cfg.iterations)
        )
        return out

    sim.step = monitored
    for _ in range(args.task_diag_steps):
        env.step(act())
    sim.step = step
    env.close()
    return {
        "steps_per_s": statistics.median(sps),
        "steps_per_s_reps": sps,
        "substeps": len(rows),
        **mean_stats(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--budgets", default="8/12,16/20,30/30")
    p.add_argument("--worlds", default="1024,4096")
    p.add_argument("--modes", default="raw,task")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--diag-steps", type=int, default=500)
    p.add_argument("--task-steps", type=int, default=100)
    p.add_argument("--task-diag-steps", type=int, default=100)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.clip = write_clip(args.out.with_suffix(".clip.npz"))
    budgets = args.budgets.split(",")
    budgets.append(budgets[0])
    for mode in args.modes.split(","):
        for n in (int(w) for w in args.worlds.split(",")):
            for b in budgets:
                it, ls = (int(x) for x in b.split("/"))
                cfg = FullbodyV2SpecConfig(iterations=it, ls_iterations=ls)
                rec: dict[str, Any] = {"mode": mode, "budget": b, "num_envs": n}
                t0 = time.perf_counter()
                try:
                    rec.update((raw if mode == "raw" else task)(cfg, n, args))
                except Exception as err:  # noqa: BLE001 - recorded per point
                    rec["error"] = f"{type(err).__name__}: {err}"
                rec["wall_s"] = round(time.perf_counter() - t0, 1)
                print(json.dumps(rec), flush=True)
                with args.out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
