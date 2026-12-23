# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The default ``myofullbody_v2`` body on the training and evaluation path: its midfoot joint, heel pad, hip extensors'
passive curve and trunk slices' centres of mass are in every model the path builds and, with the walking subjects'
records under ``$MYOSUITE_BIOMECH_REFS/subjects``, in the envs and the evaluation on the subject bodies. No preset is
named: the task's own applies."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

BODY = "myofullbody_v2"
PRESET = "fullbody_v2_activation_limit"
SUBJECTS = ("p4", "p7")
REPO = Path(__file__).resolve().parents[3]


def _script(name: str, folder: Path = REPO / "scripts") -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _model(subject: str = "", body: str = BODY) -> str:
    from supermimic.env import body_task

    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model

    return resolve_model(*body_task(body, subject)[1:])


def missing_parts(m: Any, name: str, prefix: str = "") -> list[str]:
    """The default body's parts of 2026-12-22 that compiled model *m* (its names after *prefix*) lacks; the trunk's
    centres of mass are those of the body *name* compiled alone."""
    from myosuite.core.fullbody_v2 import (
        anatomy_midfoot_neck,
        contacts,
        heel_pad,
        trunk_mass,
    )
    from myosuite.core.fullbody_v2 import hip_extensor_passive as hep
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.physics.elastic_muscle import GAINPRM_LAYOUT

    joints = {m.joint(j).name for j in range(m.njnt)}
    heel = [m.geom(prefix + n).id for n in contacts.side_names(contacts.SOLE_CAPSULES)]
    hip = [m.actuator(f"{prefix}{n}_{s}").id for n in hep.MUSCLES for s in hep.SIDES]
    strain = m.actuator_gainprm[hip, GAINPRM_LAYOUT.index("passive_fiber_strain")]
    body = compiled_body(name)
    com = [
        np.allclose(m.body(prefix + b).ipos, body.body(b).ipos, atol=1e-7)
        for b in trunk_mass.LEVELS
    ]
    found = {
        "midfoot": {prefix + anatomy_midfoot_neck.midfoot_joint(s) for s in "rl"}
        <= joints,
        "heel_pad": np.allclose(m.geom_solimp[heel], heel_pad.SOLIMP, atol=1e-7)
        and np.allclose(m.geom_margin[heel], heel_pad.MARGIN, atol=1e-7),
        "hip_extensors": np.allclose(strain, hep.PASSIVE_STRAIN),
        "trunk_com": all(com),
    }
    return [k for k, ok in found.items() if not ok]


def test_only_the_v2_bodies_take_the_limit_cost_by_default() -> None:
    from supermimic.env import BODIES, TaskEnvCfg, task_preset

    assert task_preset(TaskEnvCfg()) == "supermimic"
    v2 = {task_preset(TaskEnvCfg(body=b)) for b in BODIES if b != "myofullbody"}
    assert v2 == {PRESET}
    assert task_preset(TaskEnvCfg(body=BODY, preset="supermimic")) == "supermimic"


def test_default_body_has_the_parts() -> None:
    """The probe finds every part on the default body and none on the body without them."""
    from supermimic.env import biomech_eval_args

    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        fullbody_v2_model,
    )

    assert not missing_parts(compiled_body(_model()), _model())
    fields = ("enable_midfoot", "enable_heel_pad", "fix_hip_extensor_passive", "fix_trunk_com")  # fmt: skip
    before = fullbody_v2_model(FullbodyV2SpecConfig(**dict.fromkeys(fields, False)))
    assert missing_parts(compiled_body(before), _model()) == [
        "midfoot",
        "heel_pad",
        "hip_extensors",
        "trunk_com",
    ]
    assert biomech_eval_args(BODY) == ["--model", BODY]


@pytest.fixture(scope="module", params=SUBJECTS)
def subject(request: Any) -> tuple[str, Path, Path]:
    """``(code, record, refs root)`` of a walking subject's record under ``$MYOSUITE_BIOMECH_REFS``."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

    root = biomech_refs_root()
    rec = root / "subjects" / f"{request.param}_myofullbody_v2.json"
    if not rec.exists() or not (root / "clips").is_dir():
        pytest.skip(f"no {rec.name} and clips under $MYOSUITE_BIOMECH_REFS")
    return request.param, rec, root


def test_subject_clips_fit_the_default_body(subject: tuple[str, Path, Path]) -> None:
    from supermimic.env import fitted_clips

    code, rec, root = subject
    for folder in ("clips", "heldout"):
        found = fitted_clips(BODY, root / folder, str(rec))
        assert found and all(Path(p).name.startswith(f"{code}_") for p in found)


def test_cpu_env_steps_on_the_subject_body(subject: tuple[str, Path, Path]) -> None:
    from supermimic.env import body_task, fitted_clips

    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    _, rec, root = subject
    clip = fitted_clips(BODY, root / "clips", str(rec))[0]
    env_id, model, cfg = body_task(BODY, str(rec))
    task = {"overrides": {"motion.clips": clip}, "body": cfg}
    env = make_env(EnvConfig(env_id, model=model, task_kwargs=task))
    u = env.unwrapped
    assert u.obs_dims["touch"] == 6 and u.task.effort.limit_torque > 0
    assert not missing_parts(u.model, _model(str(rec)))
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        obs, rew, _, _, info = env.step(
            np.full(env.action_space.shape, 0.1, np.float32)
        )
    assert np.isfinite(obs).all() and np.isfinite(rew)
    assert info["effort_limit_torque"] >= 0
    env.close()


def _wp_heel_margin(sim: Any) -> np.ndarray:
    """Heel-capsule margin of world 0 of the Warp model."""
    from myosuite.core.fullbody_v2 import contacts

    m = sim.mj_model
    ids = [m.geom("robot/" + n).id for n in contacts.side_names(contacts.SOLE_CAPSULES)]
    return sim.wp_model.geom_margin.numpy().reshape(-1, m.ngeom)[0][ids]


def test_training_env_steps_on_the_subject_body(
    subject: tuple[str, Path, Path],
) -> None:
    """The training task (mjlab on the CPU device, motor noise) on the subject's body: the parts reach the MuJoCo model,
    the pad the Warp model, and the limit cost is a reward term."""
    from supermimic.env import TaskEnvCfg, fitted_clips, make_task_env

    from myosuite.core.fullbody_v2 import heel_pad

    _, rec, root = subject
    clip = fitted_clips(BODY, root / "clips", str(rec))[0]
    cfg = TaskEnvCfg(body=BODY, subject=str(rec), motor_noise=1.0, motion_file=clip, num_envs=2)  # fmt: skip
    env = make_task_env(cfg, "cpu", seed=0)
    try:
        u = env.unwrapped
        assert not missing_parts(u.sim.mj_model, _model(str(rec)), "robot/")
        np.testing.assert_allclose(_wp_heel_margin(u.sim), heel_pad.MARGIN, atol=1e-7)
        assert "effort_limit_torque" in u.reward_manager.active_terms
        assert "effort_wasted_torque" not in u.reward_manager.active_terms
        u.reset()
        nu = u.action_manager.total_action_dim
        for _ in range(3):
            obs, rew, _, _ = env.step(torch.full((2, nu), 0.1))
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()


def test_evaluation_simulates_the_subject_body(
    subject: tuple[str, Path, Path], tmp_path: Path, monkeypatch: Any
) -> None:
    """The job's evaluation path on a freshly initialised checkpoint: ``body_clips.py``'s ``biomech_args``,
    ``biomech_policy``, the biomechanics evaluation and the rollout's rebuilt body in ``score_joint_kinetics``."""
    from dataclasses import asdict

    from supermimic.config import fast_runner_cfg
    from supermimic.deploy import biomech_policy
    from supermimic.env import TaskEnvCfg, make_task_env
    from supermimic.runner import SuperMimicRunner

    from myosuite.biomechanics.rollout_record import load_rollout
    from tests.test_runner import TINY

    _, rec, root = subject
    bc = _script("body_clips", REPO / "training" / "supermimic" / "scripts")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        bc.main(
            bc.Args(
                body=BODY,
                root=str(root / "clips"),
                out=str(tmp_path / "clips.txt"),
                subject=str(rec),
            )
        )
    bargs = json.loads(out.getvalue())["biomech_args"]
    clip = (tmp_path / "clips.txt").read_text().split()[0]

    torch.manual_seed(0)
    task = TaskEnvCfg(body=BODY, subject=str(rec), motor_noise=1.0, motion_file=clip, num_envs=2)  # fmt: skip
    env = make_task_env(task, "cpu", seed=0)
    runner = SuperMimicRunner(env, asdict(fast_runner_cfg(**TINY)), device="cpu")
    ck = tmp_path / "model_000000.pt"
    runner.save(str(ck))
    env.close()
    loaded = biomech_policy(str(ck))
    name = _model(str(rec))
    assert (loaded["body"], loaded["model"], loaded["preset"]) == (BODY, name, PRESET)

    ev = _script("eval_fullbody_v2_biomech")
    built = []
    make_cpu_env = ev.make_cpu_env

    def spy(*a: Any, **k: Any) -> Any:
        env = make_cpu_env(*a, **k)
        built.append(missing_parts(env.unwrapped.model, name))
        return env

    monkeypatch.setattr(ev, "make_cpu_env", spy)
    ev.main(["--policy", str(ck), "--policy-loader", "supermimic.deploy:biomech_policy", *bargs, "--clip", clip,
             "--backend", "cpu", "--seconds", "0.2", "--device", "cpu", "--out", str(tmp_path / "biomech.json"),
             "--save-rollout", str(tmp_path / "rollout.npz")])  # fmt: skip
    assert built == [[]]
    report = json.loads((tmp_path / "biomech.json").read_text())
    assert report["config"]["env_model"] == report["config"]["trained_model"] == name
    r = load_rollout(tmp_path / "rollout_cpu.npz")
    m, _ = _script("score_joint_kinetics").model_for(r)
    assert not missing_parts(m, name)
