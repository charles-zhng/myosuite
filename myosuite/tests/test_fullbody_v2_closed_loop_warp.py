# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``scripts/eval_fullbody_v2_biomech.py`` with a checkpoint on CPU and mjlab.

An untrained RSL-RL checkpoint of the task's runner is evaluated on a body with
elastic muscles: the mjlab twin must be built before the CPU env (whose elastic
muscles install process-global callbacks) and serve the policy and the rollout.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mjlab")
torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.tier2, pytest.mark.slow]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_fullbody_v2_biomech.py"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("eval_fullbody_v2_biomech", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    name = resolve_model("myofullbody_v2")
    path = tmp_path_factory.mktemp("clips") / "synthetic.npz"
    write_synthetic_clip(path, compiled_body(name), 0.6, 1.0, 0.2, 0, model_name=name)
    return path


def _untrained_checkpoint(ev, clip: Path, path: Path) -> Path:
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: PLC0415
    from mjlab.tasks.registry import load_rl_cfg  # noqa: PLC0415

    env = ev.make_mjlab_env(
        ev.task_kwargs(str(clip), "myofullbody_v2", None, terminate=False), DEVICE
    )
    agent = dataclasses.asdict(load_rl_cfg(ev.ENV_ID))
    runner = MjlabOnPolicyRunner(RslRlVecEnvWrapper(env.unwrapped), agent, None, DEVICE)
    runner.save(str(path))
    env.close()
    return path


def test_checkpoint_on_both_backends_with_elastic_muscles(
    ev, clip: Path, tmp_path: Path
) -> None:
    import mujoco  # noqa: PLC0415

    ckpt = _untrained_checkpoint(ev, clip, tmp_path / "model_0.pt")
    before = mujoco.get_mjcb_act_gain()
    out = tmp_path / "report.json"
    ev.main(["--policy", str(ckpt), "--clip", str(clip), "--backend", "both",
             "--seconds", "0.1", "--no-termination", "--device", DEVICE,
             "--body-json", '{"enable_elastic_muscles": true}', "--out", str(out)])  # fmt: skip
    # The CPU env is closed, so its elastic-muscle callbacks no longer leak.
    assert mujoco.get_mjcb_act_gain() is before
    rep = json.loads(out.read_text())
    assert rep["policy"]["trained"] and rep["config"]["body"]["enable_elastic_muscles"]
    assert set(rep["backends"]) == {"cpu", "mjlab"}
    for b in ("cpu", "mjlab"):
        assert rep["backends"][b]["tracking"]["steps"] == 10
    # Measured 5.2e-3 rad here (synthetic clip, random policy); on the Camargo
    # AB06 clip the same checkpoint agrees to 1.1e-5 (elastic) / 2.4e-5 (default).
    assert rep["agreement"]["max_joint_diff_rad_first10"] < 0.05
