# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Training on a subject-scaled body (CPU): the walking recipe (``fullbody_v2_activation`` with motor noise) builds
its env on the subject body, finds the clips fitted to that body by their kinematic fingerprint, trains a few
iterations and evaluates the checkpoint, which records the subject."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from tests.test_runner import TINY

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

BODIES = {"myofullbody_v2": 6, "myofullbody_v2_rigid": 4}
"""Each body and its touch values: heel, forefoot and toes per foot, or heel and toes of a rigid foot."""


@pytest.fixture(scope="module", params=list(BODIES))
def subject(request: Any, tmp_path_factory: Any) -> tuple[str, Path, Path]:
    """A body, a synthetic subject record on it (legs 10 % longer, trunk 5 % shorter, 80 kg) and a folder holding
    two clips fitted to that subject's body and one fitted to the unscaled body."""
    from supermimic.env import body_task

    from myosuite.core.fullbody_v2.subject_bodies import (
        REFERENCE_MASS_KG,
        SubjectBody,
        geometry_fields,
        write_record,
    )
    from myosuite.core.segment_lengths import SEGMENTS
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        model_cfg,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    body = request.param
    d = tmp_path_factory.mktemp("subject")
    factors = dict.fromkeys(SEGMENTS, 1.0) | {"thigh": 1.1, "shank": 1.1, "trunk": 0.95}
    base = geometry_fields(model_cfg(resolve_model(body)).body_cfg)
    rec = write_record(
        SubjectBody(subject="X01", dataset="synthetic", tier="segment_lengths", segment_factors=factors,
                    total_mass=80.0, strength_scale=80.0 / REFERENCE_MASS_KG, base=base),
        d / f"X01_{body}.json",
    )  # fmt: skip
    clips = d / "clips"
    clips.mkdir()
    for path, record in (("X01_a.npz", rec), ("X01_b.npz", rec), ("default.npz", "")):
        model = resolve_model(*body_task(body, str(record))[1:])
        write_synthetic_clip(
            clips / path, compiled_body(model), 6.0, 1.0, 0.05, 0, model_name=model
        )
    return body, rec, clips


def test_subject_clips_are_found_by_the_subject_fingerprint(
    subject: tuple[str, Path, Path],
) -> None:
    from supermimic.env import body_of_model, body_task, fitted_clips, subject_of_model

    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        kinematic_fingerprint,
        resolve_model,
    )

    body, rec, clips = subject
    found = fitted_clips(body, clips, str(rec))
    assert [Path(p).name for p in found] == ["X01_a.npz", "X01_b.npz"]
    assert [Path(p).name for p in fitted_clips(body, clips)] == ["default.npz"]
    model = resolve_model(*body_task(body, str(rec))[1:])
    assert kinematic_fingerprint(model) != kinematic_fingerprint(
        resolve_model(*body_task(body)[1:])
    )
    assert body_of_model(model) == body and subject_of_model(model) == str(rec)


def test_walking_recipe_trains_and_evaluates_on_a_subject_body(
    subject: tuple[str, Path, Path], tmp_path: Path
) -> None:
    from supermimic.config import fast_runner_cfg
    from supermimic.env import TaskEnvCfg, body_task, fitted_clips, make_task_env
    from supermimic.evaluate import build, checkpoint_settings, evaluate
    from supermimic.train import TrainArgs, train

    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        MODELS,
        compiled_body,
        kinematic_fingerprint,
        resolve_model,
    )

    body, rec, clips = subject
    listed = tmp_path / "clips.txt"
    listed.write_text("\n".join(fitted_clips(body, clips, str(rec))) + "\n")
    env_cfg = TaskEnvCfg(body=body, subject=str(rec), preset="fullbody_v2_activation", motor_noise=1.0,
                         motion_file=str(listed), num_envs=2)  # fmt: skip
    model = resolve_model(*body_task(body, str(rec))[1:])
    env = make_task_env(env_cfg, "cpu", seed=0)
    u = env.unwrapped
    m = compiled_body(model)
    sim = u.sim.mj_model
    assert (sim.nq, sim.nu) == (m.nq, m.nu)
    assert float(sim.body_mass.sum()) == pytest.approx(
        float(m.body_mass.sum()), rel=1e-9
    )
    assert float(m.body_mass.sum()) == pytest.approx(80.0, rel=1e-6)
    om = u.observation_manager
    dims = dict(
        zip(
            om._group_obs_term_names["policy"],
            om._group_obs_term_dim["policy"],
            strict=True,
        )
    )
    assert dims["touch"] == (len(MODELS[model].foot_bodies),) == (BODIES[body],)
    assert (
        kinematic_fingerprint(model)
        == json_meta(clips / "X01_a.npz")["model_fingerprint"]
    )
    u.reset()
    for _ in range(3):
        obs, rew, _, _ = env.step(
            torch.full((2, u.action_manager.total_action_dim), 0.1)
        )
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()

    agent = fast_runner_cfg(**{**TINY, "max_iterations": 2, "save_interval": 2, "wm_only_iters": 1},
                            run_name="subject")  # fmt: skip
    run = train(
        TrainArgs(env=env_cfg, agent=agent, log_root=str(tmp_path), device="cpu")
    )
    last = run / "model_000002.pt"
    settings = checkpoint_settings(str(last))
    assert settings["subject"] == str(rec) and settings["body"] == body
    ev_env, runner = build(str(listed), "cpu", settings=settings)
    runner.load(str(last), load_cfg={"actor": True})
    res = evaluate(ev_env, runner)
    assert len(res["per_clip"]) == 2 and math.isfinite(res["norm_return"])


def test_cpu_env_steps_on_a_subject_body(subject: tuple[str, Path, Path]) -> None:
    """The CPU env of the walking preset runs the subject body on its own clip; the touch observation has one
    normal force per foot body."""
    from supermimic.env import body_task

    from myosuite import make_env
    from myosuite.core.config import EnvConfig
    from myosuite.envs.myo.tasks.mimic.tracking.models import MODELS, resolve_model

    body, rec, clips = subject
    env_id, model, cfg = body_task(body, str(rec))
    task = {
        "preset": "fullbody_v2_activation",
        "overrides": {"motion.clips": str(clips / "X01_a.npz")},
        "body": cfg,
    }
    env = make_env(EnvConfig(env_id, model=model, task_kwargs=task))
    u = env.unwrapped
    assert (
        u.obs_dims["touch"]
        == len(MODELS[resolve_model(model, cfg)].foot_bodies)
        == BODIES[body]
    )
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        obs, rew, *_ = env.step(np.full(env.action_space.shape, 0.1, np.float32))
    assert (
        obs.shape == env.observation_space.shape
        and np.isfinite(obs).all()
        and np.isfinite(rew)
    )
    env.close()


def json_meta(path: Path) -> dict[str, Any]:
    """A clip's refit metadata."""
    from myosuite.biomechanics.retarget import read_refit_meta

    return read_refit_meta(path)
