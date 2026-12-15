# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``train`` stops before building the env when a CUDA device is wanted and torch or warp has none, rather
than training on the CPU; an explicit CPU request still trains."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

ROOT = Path(__file__).resolve().parents[1]
ENV_BUILT = 3
"""Exit code of the stand-in env build: ``train`` got as far as building the env."""

SCRIPT = f"""
import sys
import supermimic.env
from supermimic.train import TrainArgs, train
from supermimic.env import TaskEnvCfg

def built(cfg, device, seed):
    print("env built on", device)
    sys.exit({ENV_BUILT})

supermimic.env.make_task_env = built
device = None if sys.argv[1] == "default" else sys.argv[1]
train(TrainArgs(env=TaskEnvCfg(motion_file="clips.txt"), log_root=sys.argv[2], device=device))
"""


def _train_without_gpu(device: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path]),
    }
    return subprocess.run(
        [sys.executable, "-c", SCRIPT, device, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
        check=False,
    )


@pytest.mark.parametrize("device", ["default", "cuda:0"])
def test_cuda_without_gpu_stops_at_start(device: str, tmp_path: Path) -> None:
    run = _train_without_gpu(device, tmp_path)
    assert run.returncode not in (0, ENV_BUILT), run.stdout
    assert "no CUDA device" in run.stderr, run.stderr


def test_explicit_cpu_builds_env(tmp_path: Path) -> None:
    run = _train_without_gpu("cpu", tmp_path)
    assert run.returncode == ENV_BUILT, run.stderr
    assert "env built on cpu" in run.stdout


class _EnvBuilt(Exception):
    pass


@pytest.mark.parametrize("device", [None, "cuda:0"])
def test_cuda_seen_by_torch_but_not_warp_stops_at_start(
    device: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The broken-GPU node: torch reports a CUDA device, warp finds none and would run on the CPU."""
    import torch
    import warp as wp

    import supermimic.env
    import supermimic.train
    from supermimic.env import TaskEnvCfg

    def built(cfg: TaskEnvCfg, device: str, seed: int | None) -> None:
        raise _EnvBuilt(device)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(wp, "get_cuda_device_count", lambda: 0)
    monkeypatch.setattr(supermimic.train, "warm_triton_driver", lambda: None)
    monkeypatch.setattr(supermimic.env, "make_task_env", built)
    args = supermimic.train.TrainArgs(
        env=TaskEnvCfg(motion_file="clips.txt"), log_root=str(tmp_path), device=device
    )
    with pytest.raises(RuntimeError, match="no CUDA device"):
        supermimic.train.train(args)
