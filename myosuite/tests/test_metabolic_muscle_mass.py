# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Leg muscle mass of the metabolic model against MRI muscle volumes.

The Umberger model's heat rates are per kg of muscle, so the muscle masses set the
absolute cost and the relative price of muscles. The reference is Handsfield et al.
2014 (J Biomech 47:631; MRI, 24 young adults): its per-muscle regressions of volume on
height x mass (supplement, read at run time from ``$MYOSUITE_BIOMECH_REFS``), at the
model's mass and the reference stature, times fresh-muscle density. The band is +/- 2
relative SD of the summed volume of the supplement's five groups (iliopsoas, gluteals,
quadriceps, hamstrings, triceps surae: SDs added, i.e. fully correlated), 22 %. One
source (informational grade under the project rules); the test exists because the
energy model's masses must come from a measurement rather than from calibrated forces.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics.metabolics import MUSCLE_DENSITY_KG_M3
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    compiled_body,
    resolve_model,
)
from myosuite.terms.metabolic_effort import MetabolicIndex

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.biomech_refs(str(ca.HANDSFIELD_DOCX)),
]

STATURE_M = 1.70  # reference person of the strength calibration (joint_moment_refs)
GROUP_REL_SD = 1125.4 / 5114.8  # Handsfield supplement, five muscle groups, SD / mean


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return compiled_body(resolve_model(V2_MODEL))


def _measured_leg_mass_kg(body_mass: float) -> float:
    reg = ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))
    vol = sum(b1 * body_mass * STATURE_M + b2 for b1, b2 in reg.values())
    return vol * 1e-6 * MUSCLE_DENSITY_KG_M3


def _leg_mass_kg(model: mujoco.MjModel, index: MetabolicIndex) -> float:
    names = [model.actuator(int(a)).name for a in index.actuator_ids]
    leg = {f"{m}_r" for ms in ca.LEG_MUSCLES.values() for m in ms}
    mass = np.asarray(index.params.mass)
    return float(sum(mass[i] for i, n in enumerate(names) if n in leg))


def test_leg_muscle_mass_within_measured_range(model: mujoco.MjModel) -> None:
    """Summed right-leg muscle mass of the reward's index within the MRI band."""
    index = MetabolicIndex.from_model(model)
    measured = _measured_leg_mass_kg(mujoco.mj_getTotalmass(model))
    ratio = _leg_mass_kg(model, index) / measured
    assert abs(ratio - 1) <= 2 * GROUP_REL_SD, (
        f"leg muscle mass {ratio:.2f} x the Handsfield 2014 regression "
        f"({measured:.2f} kg per leg)"
    )
