# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``--measure-sensors`` of ``scripts/eval_fullbody_v2_biomech.py``: the joint-load and
plantar sensors leave the CPU tracking env unchanged, and the trained-body check sets
only the sensor fields aside."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_fullbody_v2_biomech.py"
STEPS = 50
"""Control steps (1 s) of each rollout, long enough for the feet to land and slide."""


@pytest.fixture(scope="module")
def ev() -> Any:
    spec = importlib.util.spec_from_file_location("eval_fullbody_v2_biomech", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rollout(ev: Any, model: str, fields: dict, clip: Path) -> dict[str, np.ndarray]:
    """Seeded random excitations on the CPU env, failure rule off."""
    env = ev.make_cpu_env(
        ev.task_kwargs(str(clip), *ev.body_config(model, fields), False)
    )
    u = env.unwrapped
    obs, _ = env.reset(seed=0, options={"clip": 0})
    rng = np.random.default_rng(0)
    rec: dict[str, list] = {
        "obs": [obs],
        "qpos": [],
        "qvel": [],
        "act": [],
        "reward": [],
    }
    for i in range(STEPS):
        if i % 5 == 0:
            a = rng.uniform(0.0, 0.6, env.action_space.shape)
        obs, r, *_ = env.step(a)
        rec["obs"].append(obs)
        rec["reward"].append(r)
        for k in ("qpos", "qvel", "act"):
            rec[k].append(getattr(u.data, k).copy())
    out = {k: np.array(v) for k, v in rec.items()}
    out["spaces"] = np.array([env.observation_space.shape, env.action_space.shape])
    env.close()
    return out


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model", "fields"),
    [
        ("myofullbody_v2", {}),
        ("myofullbody_v2_native", {}),
        ("myofullbody_v2", {"enable_elastic_muscles": True}),
    ],
    ids=["v2", "native", "elastic"],
)
def test_sensors_change_no_dynamics(
    ev: Any, model: str, fields: dict, tmp_path: Path
) -> None:
    """Same excitations, bitwise-equal observations, states and rewards.

    The sensor pass adds only massless non-colliding sites, sensors and a MuJoCo Warp
    numeric, so the CPU step runs the same floating-point operations: any difference,
    however small, means the sensors reach the dynamics or the observation.
    """
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    name = resolve_model(*ev.body_config(model, fields or None))
    clip = tmp_path / "synthetic.npz"
    write_synthetic_clip(clip, compiled_body(name), 1.2, 1.0, 0.2, 0, model_name=name)
    off = _rollout(ev, model, fields or None, clip)
    on = _rollout(ev, model, {**fields, "enable_jrf_sensors": True}, clip)
    for k in off:
        np.testing.assert_array_equal(on[k], off[k], err_msg=k)


def _names(ev: Any, body: Any, measure: bool = True) -> tuple[str, set[str]]:
    """The env's model name of *body* and the training bodies its check accepts."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        resolve_model,
    )

    env = resolve_model(V2_MODEL, body)
    return env, ev.trained_body_models(env, body, measure)


def test_trained_body_check_sets_only_the_sensors_aside(ev: Any) -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        V2_NATIVE_MODEL,
        native_v2_config,
        resolve_model,
    )

    sensed = {"enable_jrf_sensors": True}
    elastic = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    for trained in (FullbodyV2SpecConfig(), native_v2_config(), elastic):
        env, ok = _names(ev, dataclasses.replace(trained, **sensed))
        assert resolve_model(V2_MODEL, trained) in ok and env in ok
    assert V2_NATIVE_MODEL in _names(ev, native_v2_config(**sensed))[1]
    groups = dataclasses.replace(
        FullbodyV2SpecConfig(**sensed), jrf_sensor_groups=("plantar",)
    )
    assert V2_MODEL in _names(ev, groups)[1]

    _, v2_ok = _names(ev, FullbodyV2SpecConfig(**sensed))
    assert V2_NATIVE_MODEL not in v2_ok
    assert resolve_model(V2_MODEL, elastic) not in v2_ok
    assert V2_MODEL not in _names(ev, dataclasses.replace(elastic, **sensed))[1]
    rigid = FullbodyV2SpecConfig.rigid()
    assert resolve_model(V2_MODEL, rigid) not in v2_ok
    assert V2_MODEL not in _names(ev, dataclasses.replace(rigid, **sensed))[1]
    stronger = FullbodyV2SpecConfig(strength_factors=(0.5,) * 4, **sensed)
    assert V2_MODEL not in _names(ev, stronger)[1]
    assert V2_MODEL not in _names(ev, FullbodyV2SpecConfig(**sensed), measure=False)[1]


ROCKING_FOOT = """
<mujoco>
  <worldbody>
    <body name="foot">
      <freejoint/>
      <geom type="box" size="0.12 0.04 0.02" pos="0.1 0 0.03" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
"""A foot whose centre of mass is 0.1 m ahead of and 0.03 m above its frame origin."""


def test_slip_of_a_foot_rocking_about_its_origin_is_zero(ev: Any) -> None:
    """The slip inputs are the origin and the velocity at that origin.

    The foot pitches at 3 rad/s about its (still) frame origin, as a heel rocks; the
    material point at the origin does not move, so its slip must be 0. A velocity
    taken at the centre of mass would read 3 rad/s x 0.03 m = 9 cm/s.
    """
    import mujoco  # noqa: PLC0415

    from myosuite.biomechanics import plantar as pl  # noqa: PLC0415

    m = mujoco.MjModel.from_xml_string(ROCKING_FOOT)
    d = mujoco.MjData(m)
    d.qvel[3:6] = [0.0, 3.0, 0.0]  # free joint: origin velocity 0, body-frame spin
    mujoco.mj_forward(m, d)
    body = m.body("foot").id
    pos, vel = ev.body_origin_state(m, d, body)
    slip = pl.slip_speed(pos, pos, vel[3:], vel[:3], np.array(1))
    assert np.allclose(pos, d.xpos[body])
    assert slip == pytest.approx(0.0, abs=1e-9)
    ahead = pos + np.array([0.2, 0.0, -0.02])
    assert pl.slip_speed(ahead, pos, vel[3:], vel[:3], np.array(1)) == pytest.approx(
        3.0 * 0.02
    )
