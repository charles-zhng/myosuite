# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured slow-twitch fractions of the energy model (``EnergyModelCfg.slow_twitch``).

Each value is the sample-weighted mean of published type I percentages (cited in
``metabolics.MEASURED_SLOW_TWITCH_FRACTION``); only muscles with two or more agreeing
independent measurements, or one large-sample norm, carry one.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import metabolic_speed as ms
from myosuite.biomechanics import metabolics as mb
from myosuite.terms.metabolic_effort import MetabolicIndex

pytestmark = pytest.mark.tier1

MEASURED = mb.EnergyModelCfg(slow_twitch="measured")
# (published mean type I %, n) per study.
PUBLISHED = {
    # Johnson 1973 (Moore 2017 Table 1); Edgerton 1975; Soendenbroe 2026 Table 1.
    "soleus": [(89.0, 6), (70.0, 32), (82.0, 9)],
    # Johnson 1973 (Moore 2017 Table 1).
    "tibant": [(73.0, 6)],
    # Staron 2000; Lexell 1983; Soendenbroe 2026; Edgerton 1975.
    "vaslat": [(41.0, 150), (52.0, 5), (59.0, 9), (32.0, 32)],
    # Van de Casteele 2024; Edgerton 1975.
    "gasmed": [(64.7, 40), (50.0, 32)],
}


@pytest.mark.parametrize("muscle", sorted(PUBLISHED))
def test_measured_fraction_is_sample_weighted_published_mean(muscle: str) -> None:
    pct, n = np.array(PUBLISHED[muscle]).T
    want = float(np.sum(pct * n) / np.sum(n)) / 100.0
    assert mb.MEASURED_SLOW_TWITCH_FRACTION[muscle] == pytest.approx(want, abs=0.005)


def test_default_is_uniform() -> None:
    names = ["soleus_r", "tibant_l", "recfem_r"]
    np.testing.assert_array_equal(mb.slow_twitch_fractions(names), [0.5, 0.5, 0.5])
    assert mb.EnergyModelCfg().slow_twitch == "uniform"


def test_measured_fractions_by_name() -> None:
    names = ["robot/soleus_r", "tibant_l", "vaslat_r", "gasmed_l", "gaslat_r", "IL_L4"]
    got = mb.slow_twitch_fractions(names, MEASURED, default=0.5)
    np.testing.assert_allclose(got, [0.75, 0.73, 0.41, 0.58, 0.5, 0.5])


def test_unknown_source_raises() -> None:
    with pytest.raises(ValueError, match="slow_twitch"):
        mb.EnergyModelCfg(slow_twitch="johnson")


def _rollout(names: list[str]) -> dict:
    T, M = 50, len(names)
    rng = np.random.default_rng(0)
    act = rng.uniform(0.05, 0.6, (T, M))
    return {
        "muscle_names": np.array(names), "body_mass_kg": 70.0,
        "excitation": act + 0.05, "activation": act,
        "fiber_length": np.full((T, M), 0.1), "fiber_velocity": rng.normal(0, 0.2, (T, M)),
        "active_fiber_force": act * 800.0, "passive_fiber_force": np.full((T, M), 5.0),
        "active_force_length": np.full((T, M), 0.9),
        "max_isometric_force": np.full(M, 1000.0), "optimal_fiber_length": np.full(M, 0.1),
        "max_contraction_velocity": np.full(M, 10.0),
    }  # fmt: skip


def test_scorer_changes_only_the_measured_muscles() -> None:
    r = _rollout(["soleus_r", "recfem_r"])
    s0, p0 = ms.muscle_inputs(r, energy=mb.EnergyModelCfg())
    s1, p1 = ms.muscle_inputs(r, energy=MEASURED)
    np.testing.assert_allclose(p1.slow_twitch_fraction, [0.75, 0.5])
    np.testing.assert_array_equal(p1.mass, p0.mass)
    e0 = mb.umberger2010(s0, p0).total_w.sum(0)
    e1 = mb.umberger2010(s1, p1).total_w.sum(0)
    assert e1[0] < e0[0]  # more slow fibres, less heat
    assert e1[1] == e0[1]


_XML = """
<mujoco>
  <worldbody>
    <body><joint type="slide" axis="1 0 0"/><geom size=".05" mass="1"/><site name="s1"/></body>
    <site name="s0" pos="-0.5 0 0"/>
  </worldbody>
  <tendon><spatial name="t"><site site="s0"/><site site="s1"/></spatial></tendon>
  <actuator>
    <muscle name="soleus_r" tendon="t" force="200" lengthrange="0.3 0.7" range="0.5 1.5"/>
    <muscle name="recfem_r" tendon="t" force="200" lengthrange="0.3 0.7" range="0.5 1.5"/>
  </actuator>
</mujoco>
"""


def test_reward_index_and_scoring_inputs_agree() -> None:
    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    _, params = mb.mujoco_muscle_inputs(model, data, energy=MEASURED)
    index = MetabolicIndex.from_model(model, energy=MEASURED)
    np.testing.assert_allclose(params.slow_twitch_fraction, [0.75, 0.5])
    np.testing.assert_allclose(index.params.slow_twitch_fraction, [0.75, 0.5])
    _, base = mb.mujoco_muscle_inputs(model, data, energy=mb.EnergyModelCfg())
    np.testing.assert_allclose(base.slow_twitch_fraction, [0.5, 0.5])


def test_task_fingerprints_unchanged_with_the_option_off() -> None:
    """Fingerprints of the presets with measured-volume masses, before the option existed."""
    from myosuite.envs.myo.tasks.mimic.tracking import config as c  # noqa: PLC0415

    want = {
        "FULLBODY_V2": "16b48534e31e7e28",
        "FULLBODY_V2_ACTIVATION": "0a8cea7689dab1e9",
        "FULLBODY_V2_CONTACT": "c44b013a57bb5067",
        "FULLBODY_V2_METABOLIC": "55643f81ee67840a",
        "SUPERMIMIC": "5967ea1a179b3fb4",
    }
    vol = mb.EnergyModelCfg(muscle_mass="measured_volume")
    for name, fp in want.items():
        cfg = getattr(c, name)
        effort = dataclasses.replace(cfg.effort, metabolic_model=vol)
        assert dataclasses.replace(cfg, effort=effort).fingerprint() == fp, name
        on = dataclasses.replace(
            cfg.effort,
            metabolic_model=dataclasses.replace(vol, slow_twitch="measured"),
        )
        assert dataclasses.replace(cfg, effort=on).fingerprint() != fp, name
