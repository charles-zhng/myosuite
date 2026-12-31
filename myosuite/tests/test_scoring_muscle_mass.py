# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle mass the energy scorers use by default, against whole-body MRI.

Janssen et al. 2000 (J Appl Physiol 89:81; MRI, 268 men): skeletal muscle 33.0 +/- 5.3 kg,
38.4 +/- 5.1 % of body mass; 18.1 +/- 3.1 kg below and 14.1 +/- 2.6 kg above L4-L5. The
kilograms are carried to the model by body mass (33.0 / 0.384 = 85.9 kg, the model has
84.3 kg). The sample is not the source of any muscle's mass. The upper half has no lower
bound: the model has no trapezius, serratus anterior, rhomboids or hand muscles.
"""

from __future__ import annotations

import inspect

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics import metabolic_speed as ms
from myosuite.biomechanics.metabolics import (
    MUSCLE_DENSITY_KG_M3,
    SCORING_ENERGY,
    mujoco_muscle_inputs,
)
from myosuite.biomechanics.standing_energetics import standing_muscle_power
from myosuite.core.fullbody_v2.muscle_pcsa import measured_pcsa
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    V2_NATIVE_MODEL,
    compiled_body,
    resolve_model,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.biomech_refs(str(ca.HANDSFIELD_DOCX)),
]

JANSSEN_MEN_MASS_KG = 33.0 / 0.384
RANGES = {
    "all": (0.384 - 2 * 0.051, 0.384 + 2 * 0.051),
    "lower": ((18.1 - 2 * 3.1) / JANSSEN_MEN_MASS_KG, (18.1 + 2 * 3.1) / JANSSEN_MEN_MASS_KG),
    "upper": (0.0, (14.1 + 2 * 2.6) / JANSSEN_MEN_MASS_KG),
}  # fmt: skip
"""Muscle mass over body mass, mean +/- 2 SD."""


@pytest.fixture(scope="module", params=[V2_MODEL, V2_NATIVE_MODEL])
def scored(request: pytest.FixtureRequest) -> tuple[list[str], np.ndarray, list[str]]:
    """Muscle names, default scoring mass over body mass, and region of each muscle."""
    m = compiled_body(resolve_model(request.param))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    _, params = mujoco_muscle_inputs(m, d)
    names = [m.actuator(i).name for i in range(m.nu)]
    region = measured_pcsa(
        names, params.max_isometric_force, params.optimal_fiber_length
    )[1]
    return names, np.asarray(params.mass) / mujoco.mj_getTotalmass(m), region


@pytest.mark.parametrize("part", list(RANGES))
def test_default_muscle_mass_within_mri(scored: tuple, part: str) -> None:
    """Whole-body, lower and upper muscle mass of the scorer's default within 2 SD."""
    _, share, region = scored
    leg = np.array([r == "leg" for r in region])
    got = share[{"all": np.ones_like(leg), "lower": leg, "upper": ~leg}[part]].sum()
    lo, hi = RANGES[part]
    assert lo <= got <= hi, (
        f"{part}: {got:.1%} of body mass, measured {lo:.1%}-{hi:.1%}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="the lumbar fascicles Ps_* get the psoas cross-section on top of the measured "
    "volume the leg's psoas carries: 1.77 x the MRI volume, 3.24 x on the native body",
)
def test_psoas_mass_within_mri(scored: tuple) -> None:
    """All model parts of psoas major together weigh the MRI volume (Handsfield 2014,
    24 young adults; the same share of the leg in Riem 2026), +/- 2 SD (16 % each)."""
    names, share, _ = scored
    reg = ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))
    b1, b2 = reg["psoas major"]
    want = 2 * (b1 * 84.3 * 1.70 + b2) * 1e-6 * MUSCLE_DENSITY_KG_M3 / 84.3
    psoas = np.array([n.startswith(("psoas", "Ps_")) for n in names])
    assert share[psoas].sum() / want == pytest.approx(1.0, abs=0.32)


def test_scorers_refuse_a_muscle_without_a_measurement() -> None:
    """No scorer takes the force estimate silently: an unmeasured muscle is named."""
    r = {k: np.ones((2, 2)) for k in ("excitation", "activation", "fiber_length",
         "fiber_velocity", "active_fiber_force", "passive_fiber_force",
         "active_force_length")}  # fmt: skip
    r |= {k: np.ones(2) for k in ("max_isometric_force", "optimal_fiber_length",
          "max_contraction_velocity")}  # fmt: skip
    r |= {"muscle_names": np.array(["soleus_r", "FDS5"]), "body_mass_kg": 84.3}
    with pytest.raises(ValueError, match="FDS5"):
        ms.muscle_inputs(r)


def test_every_scorer_defaults_to_measured_masses() -> None:
    """One default energy model for the state, rollout and standing scorers."""
    assert SCORING_ENERGY.muscle_mass == "measured_volume"
    for f in (mujoco_muscle_inputs, ms.muscle_inputs, ms.window_metabolics,
              ms.rollout_energetics, standing_muscle_power):  # fmt: skip
        assert inspect.signature(f).parameters["energy"].default is SCORING_ENERGY, f
