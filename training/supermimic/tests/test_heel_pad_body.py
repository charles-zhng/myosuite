# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The midfoot body with the heel pad (``myofullbody_v2_midfoot_heel_pad``): its config, the heel capsules' contact
values in every model the training and evaluation path builds, and, with the midfoot subject records under
``$MYOSUITE_BIOMECH_REFS/subjects``, the midfoot clips, envs and the evaluation on the subject bodies."""

from __future__ import annotations

import contextlib
import dataclasses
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

HEEL = "myofullbody_v2_midfoot_heel_pad"
MIDFOOT = "myofullbody_v2_midfoot"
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


def heel_contacts(m: Any, prefix: str = "") -> tuple[np.ndarray, np.ndarray]:
    """``solimp`` ``(4, 5)`` and margin ``(4,)`` of the calcaneal sole capsules of a compiled model."""
    from myosuite.core.fullbody_v2 import contacts

    ids = [m.geom(prefix + n).id for n in contacts.side_names(contacts.SOLE_CAPSULES)]
    return np.asarray(m.geom_solimp[ids]), np.asarray(m.geom_margin[ids])


def has_heel_pad(solimp: np.ndarray, margin: np.ndarray) -> bool:
    from myosuite.core.fullbody_v2 import heel_pad

    return bool(
        np.allclose(solimp, heel_pad.SOLIMP, rtol=0, atol=1e-7)
        and np.allclose(margin, heel_pad.MARGIN, rtol=0, atol=1e-7)
    )


def _model(body: str, subject: str = "") -> str:
    from supermimic.env import body_task

    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model

    return resolve_model(*body_task(body, subject)[1:])


def test_body_is_the_midfoot_body_with_the_heel_pad() -> None:
    from supermimic.env import BODIES, body_task

    env_id, model, cfg = body_task(HEEL)
    assert HEEL in BODIES
    assert cfg.enable_midfoot and cfg.enable_heel_pad
    assert (env_id, model) == body_task(MIDFOOT)[:2]
    assert dataclasses.replace(cfg, enable_heel_pad=False) == body_task(MIDFOOT)[2]


def test_heel_capsules_carry_the_heel_pad_only_on_the_heel_pad_body() -> None:
    from supermimic.env import body_of_model

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    assert has_heel_pad(*heel_contacts(compiled_body(_model(HEEL))))
    assert not has_heel_pad(*heel_contacts(compiled_body(_model(MIDFOOT))))
    assert body_of_model(_model(HEEL)) == HEEL


def test_biomech_args_carry_the_heel_pad() -> None:
    from supermimic.env import biomech_eval_args

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    args = biomech_eval_args(HEEL)
    fields = json.loads(args[args.index("--body-json") + 1])
    assert fields == {"enable_midfoot": True, "enable_heel_pad": True}
    model, body = _script("eval_fullbody_v2_biomech").body_config(
        args[args.index("--model") + 1], fields
    )
    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model

    assert resolve_model(model, body) == _model(HEEL)
    assert has_heel_pad(*heel_contacts(compiled_body(resolve_model(model, body))))


@pytest.fixture(scope="module", params=SUBJECTS)
def subject(request: Any) -> tuple[str, Path, Path]:
    """``(code, record, refs root)`` of a midfoot subject record under ``$MYOSUITE_BIOMECH_REFS``."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

    root = biomech_refs_root()
    rec = root / "subjects" / f"{request.param}_myofullbody_v2_midfoot.json"
    if not rec.exists() or not (root / "clips").is_dir():
        pytest.skip(f"no {rec.name} and clips under $MYOSUITE_BIOMECH_REFS")
    return request.param, rec, root


def test_midfoot_clips_fit_the_heel_pad_body(subject: tuple[str, Path, Path]) -> None:
    from supermimic.env import fitted_clips

    from myosuite.envs.myo.tasks.mimic.tracking.models import kinematic_fingerprint

    code, rec, root = subject
    for folder in ("clips", "heldout"):
        heel = fitted_clips(HEEL, root / folder, str(rec))
        assert heel and heel == fitted_clips(MIDFOOT, root / folder, str(rec))
        assert all(Path(p).name.startswith(f"{code}_") for p in heel)
    assert kinematic_fingerprint(_model(HEEL, str(rec))) == kinematic_fingerprint(
        _model(MIDFOOT, str(rec))
    )


def test_cpu_env_steps_on_the_subject_heel_pad_body(
    subject: tuple[str, Path, Path],
) -> None:
    """The CPU env of the walking preset on the subject's heel-pad body: the midfoot body's observation and action
    sizes, the heel-pad contact values in its model, finite steps on the subject's clip."""
    from supermimic.env import body_task, fitted_clips

    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    _, rec, root = subject
    clip = fitted_clips(HEEL, root / "clips", str(rec))[0]
    envs = {}
    for body in (HEEL, MIDFOOT):
        env_id, model, cfg = body_task(body, str(rec))
        task = {
            "preset": "fullbody_v2_activation",
            "overrides": {"motion.clips": clip},
            "body": cfg,
        }
        envs[body] = make_env(EnvConfig(env_id, model=model, task_kwargs=task))
    heel, mid = envs[HEEL], envs[MIDFOOT]
    assert heel.observation_space.shape == mid.observation_space.shape
    assert heel.action_space.shape == mid.action_space.shape
    assert heel.unwrapped.obs_dims == mid.unwrapped.obs_dims
    assert has_heel_pad(*heel_contacts(heel.unwrapped.model))
    assert not has_heel_pad(*heel_contacts(mid.unwrapped.model))
    obs, _ = heel.reset(seed=0)
    for _ in range(5):
        obs, rew, *_ = heel.step(np.full(heel.action_space.shape, 0.1, np.float32))
    assert np.isfinite(obs).all() and np.isfinite(rew)
    for env in envs.values():
        env.close()


def _wp_heel_contacts(sim: Any) -> tuple[np.ndarray, np.ndarray]:
    """Heel-capsule ``solimp`` and margin of world 0 of the Warp model."""
    from myosuite.core.fullbody_v2 import contacts

    m = sim.mj_model
    ids = [m.geom("robot/" + n).id for n in contacts.side_names(contacts.SOLE_CAPSULES)]
    solimp = sim.wp_model.geom_solimp.numpy().reshape(-1, m.ngeom, 5)[0]
    margin = sim.wp_model.geom_margin.numpy().reshape(-1, m.ngeom)[0]
    return solimp[ids], margin[ids]


def test_training_env_steps_on_the_subject_heel_pad_body(
    subject: tuple[str, Path, Path],
) -> None:
    """The training task (mjlab on the CPU device, walking preset with motor noise) on the subject's heel-pad body:
    the heel-pad values reach the MuJoCo and the Warp model, the sizes are the midfoot body's, steps are finite."""
    from supermimic.env import TaskEnvCfg, fitted_clips, make_task_env

    _, rec, root = subject
    clip = fitted_clips(HEEL, root / "clips", str(rec))[0]
    dims = {}
    for body in (HEEL, MIDFOOT):
        cfg = TaskEnvCfg(body=body, subject=str(rec), preset="fullbody_v2_activation", motor_noise=1.0,
                         motion_file=clip, num_envs=2)  # fmt: skip
        env = make_task_env(cfg, "cpu", seed=0)
        u = env.unwrapped
        om = u.observation_manager
        dims[body] = (om.group_obs_dim, u.action_manager.total_action_dim)
        pad = body == HEEL
        assert has_heel_pad(*heel_contacts(u.sim.mj_model, "robot/")) == pad
        assert has_heel_pad(*_wp_heel_contacts(u.sim)) == pad
        if pad:
            u.reset()
            for _ in range(3):
                obs, rew, _, _ = env.step(torch.full((2, dims[body][1]), 0.1))
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
        env.close()
    assert dims[HEEL] == dims[MIDFOOT]


def test_evaluation_simulates_the_heel_pad_body(
    subject: tuple[str, Path, Path], tmp_path: Path, monkeypatch: Any
) -> None:
    """The job's evaluation path on a freshly initialised checkpoint: ``body_clips.py``'s ``biomech_args``,
    ``biomech_policy``, the biomechanics evaluation (its CPU env has the heel pad) and the rollout's rebuilt body in
    ``score_joint_kinetics``."""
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
                body=HEEL,
                root=str(root / "clips"),
                out=str(tmp_path / "clips.txt"),
                subject=str(rec),
            )
        )
    bargs = json.loads(out.getvalue())["biomech_args"]
    assert json.loads(bargs[bargs.index("--body-json") + 1])["enable_heel_pad"] is True
    clip = (tmp_path / "clips.txt").read_text().split()[0]

    torch.manual_seed(0)
    task = TaskEnvCfg(body=HEEL, subject=str(rec), preset="fullbody_v2_activation", motor_noise=1.0,
                      motion_file=clip, num_envs=2)  # fmt: skip
    env = make_task_env(task, "cpu", seed=0)
    runner = SuperMimicRunner(env, asdict(fast_runner_cfg(**TINY)), device="cpu")
    ck = tmp_path / "model_000000.pt"
    runner.save(str(ck))
    env.close()
    loaded = biomech_policy(str(ck))
    assert loaded["body"] == HEEL and loaded["model"] == _model(HEEL, str(rec))

    ev = _script("eval_fullbody_v2_biomech")
    built = []
    make_cpu_env = ev.make_cpu_env

    def spy(*a: Any, **k: Any) -> Any:
        env = make_cpu_env(*a, **k)
        built.append(heel_contacts(env.unwrapped.model))
        return env

    monkeypatch.setattr(ev, "make_cpu_env", spy)
    ev.main(["--policy", str(ck), "--policy-loader", "supermimic.deploy:biomech_policy", *bargs, "--clip", clip,
             "--backend", "cpu", "--seconds", "0.2", "--device", "cpu", "--out", str(tmp_path / "biomech.json"),
             "--save-rollout", str(tmp_path / "rollout.npz")])  # fmt: skip
    assert len(built) == 1 and has_heel_pad(*built[0])
    report = json.loads((tmp_path / "biomech.json").read_text())
    assert (
        report["config"]["env_model"]
        == report["config"]["trained_model"]
        == loaded["model"]
    )
    r = load_rollout(tmp_path / "rollout_cpu.npz")
    m, _ = _script("score_joint_kinetics").model_for(r)
    assert has_heel_pad(*heel_contacts(m))
