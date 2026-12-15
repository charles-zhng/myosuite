# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Training: the task through ``make_env`` with the recipe's options, and the SuperMimic runner.

The run layout is mjlab's ``train`` command's: ``<log_root>/<experiment_name>/<date>_<run name>/`` with
``params/{env,agent}.yaml`` and ``model_<iteration>.pt`` checkpoints, and ``agent.resume`` / ``load_run`` /
``load_checkpoint`` continue a run.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from supermimic.config import SuperMimicRunnerCfg, fast_runner_cfg
from supermimic.env import TaskEnvCfg


@dataclass
class TrainArgs:
    """A training run."""

    env: TaskEnvCfg = field(default_factory=TaskEnvCfg)
    agent: SuperMimicRunnerCfg = field(default_factory=fast_runner_cfg)
    log_root: str = "logs/rsl_rl"
    device: str | None = None
    """Torch device (default: ``cuda:0``; training on the CPU needs ``cpu``)."""


def require_cuda(device: str) -> None:
    """Check that torch and warp can both use the CUDA device *device*.

    On a node with a broken GPU, warp can find no device and run the simulation on the CPU.

    Args:
        device: A ``cuda`` or ``cuda:<index>`` torch device.

    Raises:
        RuntimeError: torch or warp has no CUDA device of that index.
    """
    import torch  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    index = torch.device(device).index or 0
    counts = {
        "torch": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "warp": wp.get_cuda_device_count(),
    }
    if missing := [name for name, n in counts.items() if n <= index]:
        raise RuntimeError(
            f"no CUDA device {device} for {' and '.join(missing)} (CUDA devices: torch "
            f"{counts['torch']}, warp {counts['warp']}); pass --device cpu to train on the CPU"
        )


def warm_triton_driver(attempts: int = 3) -> None:
    """Build Triton's CUDA driver stub, retrying when removing its temporary build folder fails.

    Triton builds the stub in a ``tempfile.TemporaryDirectory`` under ``TMPDIR`` and caches it before removing
    that folder; on a network filesystem the removal sometimes fails (``OSError`` 39, directory not empty).
    Another attempt then loads the stub from ``TRITON_CACHE_DIR``.

    Args:
        attempts: Attempts before giving up.

    Raises:
        RuntimeError: Every attempt failed with an ``OSError``.
    """
    from triton.runtime.driver import driver  # noqa: PLC0415

    for attempt in range(1, attempts + 1):
        try:
            _ = driver.active
            return
        except OSError as e:
            print(
                f"[WARN] Triton driver build attempt {attempt}/{attempts} failed: {e!r}",
                flush=True,
            )
            err = e
    raise RuntimeError(
        f"Triton's CUDA driver stub failed to build {attempts} times (TMPDIR, TRITON_CACHE_DIR)"
    ) from err


def train(args: TrainArgs) -> Path:
    """Train a SuperMimic policy.

    Args:
        args: The run.

    Returns:
        The run directory.
    """
    from mjlab.utils.os import dump_yaml, get_checkpoint_path  # noqa: PLC0415
    from mjlab.utils.torch import configure_torch_backends  # noqa: PLC0415

    from supermimic.env import make_task_env  # noqa: PLC0415
    from supermimic.runner import SuperMimicRunner  # noqa: PLC0415

    if not args.env.motion_file:
        raise ValueError(
            "--env.motion-file is empty: a clip, a directory or a .txt clip list"
        )
    device = args.device or "cuda:0"
    configure_torch_backends()
    if device.startswith("cuda"):
        require_cuda(device)
        warm_triton_driver()
    root = (Path(args.log_root) / args.agent.experiment_name).resolve()
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (
        f"_{args.agent.run_name}" if args.agent.run_name else ""
    )
    log_dir = root / name
    resume = (
        get_checkpoint_path(root, args.agent.load_run, args.agent.load_checkpoint)
        if args.agent.resume
        else None
    )
    t0 = time.time()
    env = make_task_env(args.env, device, seed=args.agent.seed)
    agent = asdict(args.agent)
    dump_yaml(
        log_dir / "params" / "env.yaml",
        {"task": asdict(args.env), "env": asdict(env.unwrapped.cfg)},
    )
    dump_yaml(log_dir / "params" / "agent.yaml", agent)
    runner = SuperMimicRunner(env, agent, str(log_dir), device)
    if resume is not None:
        print(f"[INFO] resuming from {resume}")
        runner.load(str(resume))
    print(
        f"[INFO] env and runner built in {time.time() - t0:.1f} s (body {args.env.body})",
        flush=True,
    )
    runner.learn(
        num_learning_iterations=args.agent.max_iterations, init_at_random_ep_len=True
    )
    env.close()
    return log_dir
