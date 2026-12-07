"""Pilot PPO run of a ``myofullbody_v2`` task: throughput, memory, stability.

A measurement, not a training recipe: the task's default PPO config and the
``fullbody_v2`` preset (identical effort and co-contraction penalties for every body), on
one GPU, for a fixed wall-clock budget. ``myoMimicFullbodyV2-v0`` (the default) tracks one
clip; ``myoFullBodyDirectionalV2-v0`` takes none::

    python scripts/slurm/fullbody_v2/pilot_train.py --model myofullbody_v2 \
        --clip AB06_treadmill_speed125.npz --num-envs 4096 --minutes 30 --out DIR
    python scripts/slurm/fullbody_v2/pilot_train.py --env-id myoFullBodyDirectionalV2-v0 \
        --model myofullbody_v2 --num-envs 4096 --minutes 30 --out DIR

Writes to ``DIR``: ``run_info.json`` (git commit, package versions, hyperparameters,
GPU), ``throughput.json`` (random-action env-steps/s and GPU memory per ``num_envs``),
``pilot.jsonl`` (one line per chunk of PPO iterations: wall time, env steps, rewards,
tracking deviations, effort metrics, MuJoCo Warp overflow flags and buffer peaks,
non-finite counts, GPU memory) and the RSL-RL TensorBoard logs and checkpoints.
Overflow flags and buffer peaks are OR-ed / max-ed on the GPU after every physics step,
before mjlab's resets clear them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

PACKAGES = (
    "mujoco",
    "mujoco-warp",
    "warp-lang",
    "torch",
    "mjlab",
    "myo-sim",
    "rsl-rl-lib",
)
OVERFLOWS = ("NEFC", "NJMAX_NNZ", "BROADPHASE", "NARROWPHASE", "CCD", "CONTACT_MATCH",
             "ITERATIONS", "LS_ITERATIONS", "BADQACC")  # fmt: skip


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    return out.stdout.strip()


def run_info(args: argparse.Namespace, env_cfg: Any, agent_cfg: Any) -> dict[str, Any]:
    """Commit, versions, hardware and the full configs, logged at run start."""
    import mjlab  # noqa: PLC0415

    import myosuite  # noqa: PLC0415

    repo = Path(myosuite.__file__).resolve().parents[1]
    mjlab_repo = Path(mjlab.__file__).resolve().parents[2]
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "args": vars(args),
        "myosuite_path": str(repo),
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain", "--untracked-files=no")),
        "mjlab_commit": _git(mjlab_repo, "rev-parse", "HEAD"),
        "versions": versions,
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "env_cfg": _jsonable(asdict(env_cfg)),
        "agent_cfg": _jsonable(asdict(agent_cfg)),
    }


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def build_env_cfg(
    env_id: str, model: str, clip: str | None, num_envs: int, seed: int
) -> Any:
    from myosuite.envs.myo.backends.mjlab.tasks.registration import (  # noqa: PLC0415
        rebuild_twin_cfg,
    )

    task_kwargs: dict[str, Any] = {"model": model}
    if clip is not None:
        task_kwargs["overrides"] = {"motion.clips": clip}
    cfg = rebuild_twin_cfg(env_id, task_kwargs=task_kwargs)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    return cfg


class WarpMonitor:
    """Per-world OR of the overflow flags and peaks of nefc / contacts, kept on the GPU.

    Wraps ``env.sim.step`` so every physics substep is seen before a reset clears the
    flags; :meth:`read` (the only host sync) returns and clears them.
    """

    def __init__(self, sim: Any) -> None:
        import warp as wp  # noqa: PLC0415

        self._sim = sim
        d = sim.wp_data
        self._overflow = wp.to_torch(d.overflow)
        self._nefc = wp.to_torch(d.nefc)
        self._nacon = wp.to_torch(d.nacon)
        self.flags = torch.zeros_like(self._overflow)
        self.nefc_max = torch.zeros_like(self._nefc)
        self.nacon_max = torch.zeros_like(self._nacon)
        step = sim.step

        def monitored_step(*a: Any, **kw: Any) -> Any:
            out = step(*a, **kw)
            self.flags |= self._overflow
            torch.maximum(self.nefc_max, self._nefc, out=self.nefc_max)
            torch.maximum(self.nacon_max, self._nacon, out=self.nacon_max)
            return out

        sim.step = monitored_step

    def read(self, njmax: int, naconmax: int) -> dict[str, Any]:
        import mujoco_warp as mjwarp  # noqa: PLC0415

        bits = int(np.bitwise_or.reduce(self.flags.cpu().numpy()))
        out = {
            "overflow_flags": [
                n for n in OVERFLOWS if bits & int(mjwarp.OverflowType[n])
            ],
            "overflow_worlds": int((self.flags != 0).sum().item()),
            "nefc_max": int(self.nefc_max.max().item()),
            "njmax": njmax,
            "nacon_total_max": int(self.nacon_max.max().item()),
            "naconmax": naconmax,
        }
        for acc in (self.flags, self.nefc_max, self.nacon_max):
            acc.zero_()
        return out


def gpu_memory() -> dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "gpu_used_gb": (total - free) / 1e9,
        "gpu_total_gb": total / 1e9,
        "torch_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def make_env(cfg: Any, device: str) -> Any:
    from mjlab.envs import ManagerBasedRlEnv  # noqa: PLC0415

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env.sim.wp_model.opt.warn_overflow = 0  # counted by WarpMonitor instead
    env.sim.create_graph()
    return env


def throughput(
    env_id: str,
    model: str,
    clip: str | None,
    sizes: list[int],
    steps: int,
    device: str,
) -> list[dict]:
    """Random-action env-steps/s and GPU memory of the bare env per ``num_envs``."""
    out = []
    for n in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        env = make_env(build_env_cfg(env_id, model, clip, n, 0), device)
        build_s = time.perf_counter() - t0
        mon = WarpMonitor(env.sim)
        env.reset()
        nu = env.action_manager.total_action_dim
        gen = torch.Generator(device=device).manual_seed(0)
        for _ in range(5):
            env.step(torch.rand((n, nu), device=device, generator=gen))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nonfinite = torch.zeros((), device=device)
        for _ in range(steps):
            obs, rew, *_ = env.step(torch.rand((n, nu), device=device, generator=gen))
            nonfinite += (~torch.isfinite(rew)).sum()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        cfg = env.cfg.sim
        row = {
            "num_envs": n,
            "env_steps_per_s": n * steps / dt,
            "physics_steps_per_s": n * steps * env.cfg.decimation / dt,
            "build_s": build_s,
            "nonfinite_rewards": int(nonfinite.item()),
            **gpu_memory(),
            **mon.read(cfg.njmax, cfg.nconmax * n),
        }
        print(json.dumps(row), flush=True)
        out.append(row)
        env.close()
        del env
    return out


def train(args: argparse.Namespace, out: Path, device: str) -> None:
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: PLC0415
    from mjlab.tasks.registry import load_rl_cfg  # noqa: PLC0415

    env_cfg = build_env_cfg(
        args.env_id, args.model, args.clip, args.num_envs, args.seed
    )
    agent_cfg = load_rl_cfg(args.env_id)
    agent_cfg.seed = args.seed
    agent_cfg.logger = "tensorboard"
    agent_cfg.max_iterations = 10**6
    agent_cfg.save_interval = args.save_interval
    agent_cfg.experiment_name = f"pilot_{args.model}"
    info = run_info(args, env_cfg, agent_cfg)
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(f"[pilot] commit {info['git_commit']} dirty={info['git_dirty']}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    env = make_env(env_cfg, device)
    mon = WarpMonitor(env.sim)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(venv, asdict(agent_cfg), str(out / "rsl_rl"), device)
    logger = runner.logger
    log = logger.log
    steps_per_iter = args.num_envs * agent_cfg.num_steps_per_env
    budget = args.minutes * 60.0
    rows = (out / "pilot.jsonl").open("w")
    state = {"t": time.perf_counter(), "start": time.perf_counter(), "extras": []}

    def log_and_measure(*a: Any, **kw: Any) -> Any:
        state["extras"].extend(logger.ep_extras)
        it = kw["it"]
        out_ = log(*a, **kw)
        if (it + 1) % args.chunk == 0:
            torch.cuda.synchronize()
            now = time.perf_counter()
            d = env.sim.data
            row = {
                "iteration": it + 1,
                "wall_s": now - state["start"],
                "env_steps": (it + 1) * steps_per_iter,
                "env_steps_per_s_end_to_end": args.chunk
                * steps_per_iter
                / (now - state["t"]),
                "nonfinite_qpos_envs": int(
                    (~torch.isfinite(d.qpos)).any(-1).sum().item()
                ),
                "action_std": float(kw["action_std"].mean().item()),
                **{f"loss_{k}": float(v) for k, v in kw["loss_dict"].items()},
                **gpu_memory(),
                **mon.read(env.cfg.sim.njmax, env.cfg.sim.nconmax * args.num_envs),
                **_mean_extras(state["extras"]),
            }
            state["extras"], state["t"] = [], time.perf_counter()
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(json.dumps({k: row[k] for k in list(row)[:8]}), flush=True)
            if now - state["start"] > budget:
                raise BudgetSpent
        return out_

    logger.log = log_and_measure
    try:
        runner.learn(num_learning_iterations=10**6, init_at_random_ep_len=True)
    except BudgetSpent:
        runner.save(
            str(out / "rsl_rl" / f"model_{runner.current_learning_iteration}.pt")
        )
    rows.close()
    env.close()


class BudgetSpent(Exception):
    """The pilot's wall-clock budget is used up (raised inside ``runner.learn``)."""


def _mean_extras(extras: list[dict[str, Any]]) -> dict[str, float]:
    """Means of the episode extras (``Episode_Reward/*``, ``Metrics/*``) of a chunk."""
    sums: dict[str, list[float]] = {}
    for ex in extras:
        for k, v in ex.items():
            if torch.is_tensor(v):
                v = v.float().mean().item()
            elif isinstance(v, (int, float)):
                v = float(v)
            else:
                continue
            sums.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in sums.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default="myoMimicFullbodyV2-v0")
    p.add_argument("--model", default="myofullbody_v2")
    p.add_argument("--clip", default=None, help="reference clip (tracking tasks)")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--chunk", type=int, default=10, help="PPO iterations per log line")
    p.add_argument("--save-interval", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--throughput-sizes", default="1024,2048,4096")
    p.add_argument("--throughput-steps", type=int, default=100)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    import myosuite.envs.myo.backends.mjlab  # noqa: F401, PLC0415  (registers the twins)

    sizes = [int(s) for s in args.throughput_sizes.split(",") if s]
    if sizes:
        rows = throughput(
            args.env_id, args.model, args.clip, sizes, args.throughput_steps, device
        )
        (out / "throughput.json").write_text(json.dumps(rows, indent=1))
    if args.minutes > 0:
        train(args, out, device)


if __name__ == "__main__":
    main()
