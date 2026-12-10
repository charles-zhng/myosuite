# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The comparison bodies against the bodies they modify (the strength-calibrated bodies and the compliant-tendon
elastic body): strength or tendons, observation and action sizes on CPU and mjlab, and the task contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.conftest import body_model

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

BASES = {
    "myofullbody_v2_calibrated_elastic": "myofullbody_v2_elastic",
    "myofullbody_v2_native_calibrated": "myofullbody_v2_native",
    "myofullbody_v2_elastic_compliant": "myofullbody_v2_elastic",
    "myofullbody_v2_wide": "myofullbody_v2",
    "myofullbody_v2_wide_elastic": "myofullbody_v2_elastic",
    "myofullbody_v2_calf": "myofullbody_v2",
    "myofullbody_v2_calf_elastic": "myofullbody_v2_elastic",
}
"""Each comparison body and the body it modifies (same skeleton and actuators)."""
CALIBRATED = (
    "myofullbody_v2_calibrated_elastic",
    "myofullbody_v2_native_calibrated",
    "myofullbody_v2_wide",
    "myofullbody_v2_wide_elastic",
    "myofullbody_v2_calf",
    "myofullbody_v2_calf_elastic",
)
MECHANICS = (
    "myofullbody_v2_wide",
    "myofullbody_v2_wide_elastic",
    "myofullbody_v2_calf",
    "myofullbody_v2_calf_elastic",
)
CALF = {
    "myofullbody_v2_calf": "myofullbody_v2_wide",
    "myofullbody_v2_calf_elastic": "myofullbody_v2_wide_elastic",
}
"""Each calf body and the body whose calf it refits."""
MUSCLES = ("soleus_r", "gasmed_l", "vaslat_r", "glmax1_r", "DELT1", "IL_L1_r")


def _peak_forces(model: Any) -> np.ndarray:
    """Every actuator's peak isometric force (an elastic muscle keeps it in gainprm[0])."""
    from myosuite.physics.elastic_muscle import elastic_actuator_mask

    elastic = elastic_actuator_mask(model)
    return np.where(elastic, model.actuator_gainprm[:, 0], model.actuator_gainprm[:, 2])


@pytest.mark.parametrize("body", CALIBRATED)
def test_calibrated_peak_forces_are_the_base_times_the_variant(body: str) -> None:
    from supermimic.env import CALIBRATIONS

    from myosuite.core.fullbody_v2.strength_variants import (
        group_multipliers,
        load_strength_variants,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    record = load_strength_variants()["variants"][CALIBRATIONS[body]]
    ours, base = compiled_body(body_model(body)), compiled_body(body_model(BASES[body]))
    assert ours.nu == base.nu and ours.na == base.na
    f, f0 = _peak_forces(ours), _peak_forces(base)
    for name in MUSCLES:
        i = ours.actuator(name).id
        k = group_multipliers(record, [name])[0][0]
        assert f[i] == pytest.approx(f0[i] * k, rel=1e-6), name


def test_compliant_body_changes_only_the_triceps_surae_tendons() -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.physics.elastic_muscle import (
        ElasticMuscleParams,
        elastic_actuator_ids,
    )

    ours = compiled_body(body_model("myofullbody_v2_elastic_compliant"))
    base = compiled_body(body_model("myofullbody_v2_elastic"))
    p, p0 = ElasticMuscleParams.from_model(ours), ElasticMuscleParams.from_model(base)
    names = [ours.actuator(i).name for i in elastic_actuator_ids(ours)]
    hit = np.array([n[:-2] in ("gasmed", "gaslat", "soleus") for n in names])
    assert hit.sum() == 6
    np.testing.assert_array_equal(p.tendon_strain[hit], 0.10)
    np.testing.assert_array_equal(p.tendon_strain[~hit], p0.tendon_strain[~hit])
    np.testing.assert_array_equal(_peak_forces(ours), _peak_forces(base))


@pytest.mark.parametrize("body", MECHANICS)
def test_wide_bodies_carry_the_variant_mechanics(body: str) -> None:
    """Tendon slack, shortening speed and passive curve of the wide and calf bodies are the base's adjusted by
    the record."""
    from supermimic.env import CALIBRATIONS

    from myosuite.core.fullbody_v2.strength_variants import (
        load_strength_variants,
        mechanics_value,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.physics.elastic_muscle import elastic_actuator_mask

    record = load_strength_variants()["variants"][CALIBRATIONS[body]]
    ours, base = compiled_body(body_model(body)), compiled_body(body_model(BASES[body]))
    elastic = elastic_actuator_mask(ours)
    shifted = 0
    for name in MUSCLES:
        i = ours.actuator(name).id
        s = mechanics_value(record, "slack_shifts", name, 0.0)
        k = mechanics_value(record, "velocity_factors", name, 1.0)
        g, g0 = ours.actuator_gainprm[i], base.actuator_gainprm[i]
        if elastic[i]:
            d = mechanics_value(record, "passive_strain_shifts", name, 0.0)
            assert g[2] == pytest.approx(g0[2] + s * g0[1], rel=1e-9), name
            assert g[4] == pytest.approx(g0[4] * k, rel=1e-9), name
            assert g[9] == pytest.approx(g0[9] + d, abs=1e-12), name
            b, b0 = ours.actuator_biasprm[i], base.actuator_biasprm[i]
            assert b[0] == pytest.approx(b0[0] + d, abs=1e-12), name
        else:
            lr, lr0 = ours.actuator_lengthrange[i], base.actuator_lengthrange[i]
            l0 = (lr0[1] - lr0[0]) / (g0[1] - g0[0])
            np.testing.assert_allclose(lr, lr0 + s * l0, rtol=1e-9, err_msg=name)
            assert g[6] == pytest.approx(g0[6] * k, rel=1e-9), name
            b, b0 = ours.actuator_biasprm[i], base.actuator_biasprm[i]
            assert b[6] == pytest.approx(b0[6] * k, rel=1e-9), name
        shifted += s != 0.0
    assert shifted >= 3


@pytest.mark.parametrize("body", list(CALF))
def test_calf_bodies_change_only_the_soleus_and_gastrocnemius(body: str) -> None:
    """A calf body is its wide body with other soleus and gastrocnemius strength and tendon slack."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    ours, wide = compiled_body(body_model(body)), compiled_body(body_model(CALF[body]))
    assert ours.nu == wide.nu
    calf = np.array(
        [
            ours.actuator(i).name[:-2] in ("soleus", "gasmed", "gaslat")
            for i in range(ours.nu)
        ]
    )
    assert calf.sum() == 6
    for field in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_lengthrange",
        "actuator_dynprm",
    ):
        a, b = getattr(ours, field), getattr(wide, field)
        np.testing.assert_array_equal(a[~calf], b[~calf], err_msg=field)
    assert np.all(_peak_forces(ours)[calf] != _peak_forces(wide)[calf])
    np.testing.assert_array_equal(ours.qpos0, wide.qpos0)


@pytest.mark.parametrize("body", list(BASES))
def test_cpu_env_has_its_base_spaces(body: str, body_clips: Any) -> None:
    from supermimic.env import body_task

    from myosuite import make_env
    from myosuite.core.config import EnvConfig

    spaces = []
    for b in (body, BASES[body]):
        env_id, model, cfg = body_task(b)
        task: dict[str, Any] = {
            "overrides": {"motion.clips": str(body_clips(b) / "clip0.npz")}
        }
        if cfg is not None:
            task["body"] = cfg
        env = make_env(EnvConfig(env_id, model=model, task_kwargs=task))
        obs, _ = env.reset(seed=0)
        for _ in range(3):
            obs, *_ = env.step(np.full(env.action_space.shape, 0.2, np.float32))
        assert np.isfinite(obs).all()
        spaces.append((env.observation_space.shape, env.action_space.shape))
        env.close()
    assert spaces[0] == spaces[1]


def _mjlab(body: str, clip: Path) -> tuple[Any, Any]:
    from tests.test_runner import _make

    return _make(str(clip), body=body)


@pytest.mark.parametrize("body", list(BASES))
def test_mjlab_task_has_its_base_sizes_and_contract(
    body: str, body_clips: Any, tmp_path: Path
) -> None:
    """Same observation terms and widths and actuators as the base on mjlab; the checkpoint's task contract names the
    body, is accepted by a runner of the same body and refused by one of the base."""
    env, runner = _mjlab(body, body_clips(body) / "clip0.npz")
    base_env, base_runner = _mjlab(BASES[body], body_clips(BASES[body]) / "clip0.npz")
    ours, theirs = runner.task_contract(), base_runner.task_contract()
    assert ours["body"] == body and theirs["body"] == BASES[body]
    assert ours["obs"] == theirs["obs"] and ours["actuators"] == theirs["actuators"]
    assert ours.get("fibers") == theirs.get("fibers")
    assert ours["kinematic_fingerprint"] == theirs["kinematic_fingerprint"]
    um, ub = env.unwrapped, base_env.unwrapped
    assert um.action_manager.total_action_dim == ub.action_manager.total_action_dim
    runner.log_dir = str(tmp_path)
    runner.save(str(tmp_path / "model.pt"))
    runner.load(str(tmp_path / "model.pt"))
    with pytest.raises(ValueError, match="body"):
        base_runner.load(str(tmp_path / "model.pt"))
