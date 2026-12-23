# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Train TD3 on a registered MyoSuite task (mjlab).

    python -m myosuite_td3.train ENV_ID --out DIR --num-envs 4096 \
        --td3.v-min -5 --td3.v-max 15 [--ctrl-dt 0.02] [--task-kwargs JSON]

A run directory holding ``latest.pt`` is resumed, so the same command restarts a
preempted job. SIGTERM and SIGUSR1 write a checkpoint and end the process with code 3.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tyro

from .config import TD3Config

STOPPED = 3
"""Exit code of a run that was told to stop before its budget was spent."""


@dataclass
class Args:
    """Command line of the trainer."""

    env_id: tyro.conf.Positional[str]
    out: Path
    num_envs: int = 4096
    ctrl_dt: float | None = None
    task_kwargs: str = "{}"
    """``EnvConfig.task_kwargs`` as JSON; a ``body`` entry holds ``FullbodyV2SpecConfig`` fields."""
    device: str = "cuda:0"
    td3: TD3Config = field(default_factory=TD3Config)


def _task_kwargs(text: str) -> dict[str, Any]:
    kw = json.loads(text)
    if "body" in kw:
        from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

        kw["body"] = FullbodyV2SpecConfig(**kw["body"])
    return kw


def _run_info(args: Args) -> dict[str, Any]:
    from importlib import metadata  # noqa: PLC0415

    import torch  # noqa: PLC0415

    import myosuite  # noqa: PLC0415

    repo = Path(myosuite.__file__).resolve().parents[1]

    def git(*a: str) -> str:
        cmd = ["git", "-C", str(repo), *a]
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False
        ).stdout.strip()

    versions = {}
    for p in ("mujoco", "mujoco-warp", "warp-lang", "mjlab", "torch", "myo-sim"):
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    cuda = args.device.startswith("cuda")
    return {
        "args": json.loads(json.dumps(dataclasses.asdict(args), default=str)),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "versions": versions,
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }


def main() -> None:
    """Entry point."""
    args = tyro.cli(Args)
    from .env import MjlabEnv  # noqa: PLC0415
    from .runner import Runner  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run_info.jsonl").open("a") as f:
        f.write(json.dumps(_run_info(args)) + "\n")
    env = MjlabEnv(
        args.env_id,
        args.num_envs,
        args.device,
        _task_kwargs(args.task_kwargs),
        args.ctrl_dt,
        seed=args.td3.seed,
    )
    env.meta["task_kwargs"] = args.task_kwargs
    result = Runner(env, args.td3, args.out).train()
    env.close()
    sys.exit(0 if result == "done" else STOPPED)


if __name__ == "__main__":
    main()
