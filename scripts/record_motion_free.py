# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Record CPU episodes of a ``myoFullBodyDirectionalV2-v0`` policy for ``score_motion_free.py``.

Plays the deterministic policy of a ``training/td3`` checkpoint (``training/td3`` on
``PYTHONPATH``) on the CPU env it was trained on, without motor noise, once per reset seed,
and writes each episode in the ``--save-rollout`` layout of
``scripts/eval_fullbody_v2_biomech.py``::

    python scripts/record_motion_free.py --policy RUN/latest.pt --episodes 10 --out DIR/ep
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_fullbody_v2_biomech as ev  # noqa: E402

NO_NOISE = {
    "motor_noise.signal_dependent_std": 0.0,
    "motor_noise.constant_std": 0.0,
}


def build_env(meta: dict[str, Any]) -> Any:
    """The CPU env of a checkpoint's env record, without motor noise."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    kw = json.loads(meta["task_kwargs"])
    kw["overrides"] = {**kw.get("overrides", {}), **NO_NOISE}
    if "body" in kw:
        kw["body"] = FullbodyV2SpecConfig(**kw["body"])
    return make_env(EnvConfig(meta["env_id"], task_kwargs=kw, ctrl_dt=meta["step_dt"]))


def play(env: Any, policy: Any, seed: int) -> ev.Rollout:
    """One episode from ``reset(seed)`` to its end."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    rec: dict[str, list] = {k: [] for k in ("qpos", "qvel", "act", "ctrl")}
    rewards, seen, terminated, truncated = [], [obs], False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        for k, v in rec.items():
            v.append(np.array(getattr(u.data, k)))
        rewards.append(reward)
        seen.append(obs)
    states = {k: np.array(v) for k, v in rec.items()}
    return ev.Rollout("cpu", u._ctrl_dt, **states, frame=np.zeros(len(rewards), int),
                      reward=np.array(rewards), obs=np.array(seen),
                      terminated=bool(terminated))  # fmt: skip


def record(env: Any, policy: Any, label: str, seeds: range, out: Path) -> list[Path]:
    """Play *seeds* and write ``<out><seed>_cpu.npz``; returns the paths."""
    u = env.unwrapped
    meta = {
        "env_id": u.spec.id if u.spec else ev.ENV_ID, "env_model": u.model_name,
        "clip": "", "policy": label,
        "body_json": json.dumps(ev._jsonable(dataclasses.asdict(u._model_cfg.body_cfg))),
        "provenance_json": json.dumps(ev.provenance()),
    }  # fmt: skip
    paths = []
    for seed in seeds:
        ro = play(env, policy, seed)
        reps = {"cpu": ev.replay(env, ro, record=True)}
        path = out.parent / f"{out.name}{seed}"
        paths += ev.save_rollouts(path, {"cpu": ro}, reps, env, meta)
        print(f"seed {seed}: {len(ro.reward) * ro.dt:.2f} s, terminated {ro.terminated}, "
              f"mean reward {ro.reward.mean():.4f}: {paths[-1]}", flush=True)  # fmt: skip
    return paths


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policy", required=True, type=Path)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--out", required=True, type=Path, help="path prefix of the files")
    args = p.parse_args(argv)
    from myosuite_td3.deploy import load_policy  # noqa: PLC0415

    policy, meta = load_policy(args.policy)
    env = build_env(meta)
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    record(env, policy, str(args.policy), seeds, args.out)
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
