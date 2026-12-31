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

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics.metabolics import mujoco_muscle_inputs
from myosuite.core.fullbody_v2.muscle_pcsa import measured_pcsa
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
