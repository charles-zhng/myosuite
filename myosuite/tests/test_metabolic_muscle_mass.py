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
from myosuite.biomechanics import metabolic_speed as ms
from myosuite.biomechanics.metabolics import MUSCLE_DENSITY_KG_M3, EnergyModelCfg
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


MEASURED = EnergyModelCfg(muscle_mass="measured_volume", stature_m=STATURE_M)


@pytest.mark.parametrize(
    "energy",
    [
        # ref_male_pcsa leg tension 28.4 N/cm2: F_max / 25 N/cm2 gives 1.19 x
        pytest.param(None, id="force_over_tension"),
        pytest.param(MEASURED, id="measured_volume"),
    ],
)
def test_leg_muscle_mass_within_measured_range(
    model: mujoco.MjModel, energy: EnergyModelCfg | None
) -> None:
    """Summed right-leg muscle mass of the reward's index within the MRI band."""
    index = MetabolicIndex.from_model(model, energy=energy)
    measured = _measured_leg_mass_kg(mujoco.mj_getTotalmass(model))
    ratio = _leg_mass_kg(model, index) / measured
    assert abs(ratio - 1) <= 2 * GROUP_REL_SD, (
        f"leg muscle mass {ratio:.2f} x the Handsfield 2014 regression "
        f"({measured:.2f} kg per leg)"
    )


def test_unmeasured_volumes_are_cross_section_times_fibre_length(
    model: mujoco.MjModel,
) -> None:
    """A muscle without a measured volume whose peak force comes from a measured
    cross-section (trunk, deep hip rotators, foot intrinsics) weighs PCSA x l_opt x
    density, the PCSA carried to the body mass as peak force is; on the default body
    (``ref_male_pcsa``) the arms' measured volumes are that volume too."""
    from myosuite.biomechanics.muscle_volumes import measured_volumes_cm3
    from myosuite.core.fullbody_v2.muscle_pcsa import REFERENCE_MASS_KG, measured_pcsa

    index = MetabolicIndex.from_model(model, energy=MEASURED)
    names = [model.actuator(int(a)).name for a in index.actuator_ids]
    f0 = np.asarray(index.params.max_isometric_force)
    l0 = np.asarray(index.params.optimal_fiber_length)
    body_mass = mujoco.mj_getTotalmass(model)
    pcsa, region = measured_pcsa(names, f0, l0)
    region = np.array(region)
    want = pcsa * body_mass / REFERENCE_MASS_KG * l0 * 1e-4 * MUSCLE_DENSITY_KG_M3
    no_volume = np.isnan(measured_volumes_cm3(names, f0, l0, body_mass, STATURE_M))
    pcsa_only = no_volume & (region != "")
    assert set(region[pcsa_only]) == {"leg", "trunk"}
    assert (region[pcsa_only] == "trunk").sum() == (region == "trunk").sum()
    mass = np.asarray(index.params.mass)
    np.testing.assert_allclose(mass[pcsa_only], want[pcsa_only], rtol=1e-12)
    arm = region == "arm"
    np.testing.assert_allclose(mass[arm], want[arm], rtol=1e-9)


def test_masses_ignore_the_entity_prefix(model: mujoco.MjModel) -> None:
    """The mjlab scene names actuators ``<entity>/<name>``; the masses are found by the
    muscle's own name, as on the CPU model."""
    from myosuite.biomechanics.metabolics import muscle_masses

    index = MetabolicIndex.from_model(model)
    names = [model.actuator(int(a)).name for a in index.actuator_ids]
    args = (index.params.max_isometric_force, index.params.optimal_fiber_length,
            mujoco.mj_getTotalmass(model), MEASURED)  # fmt: skip
    np.testing.assert_array_equal(
        muscle_masses([f"robot/{n}" for n in names], *args), muscle_masses(names, *args)
    )


def test_reward_and_scorer_use_the_same_masses(model: mujoco.MjModel) -> None:
    """The reward's index and the rollout scorer give the same masses; the option moves
    leg, arm and trunk muscles."""
    index = MetabolicIndex.from_model(model, energy=MEASURED)
    base = MetabolicIndex.from_model(model)
    p = index.params
    names = [model.actuator(int(a)).name for a in index.actuator_ids]
    n = len(names)
    r = {
        "muscle_names": np.array(names),
        "body_mass_kg": mujoco.mj_getTotalmass(model),
        "max_isometric_force": np.asarray(p.max_isometric_force),
        "optimal_fiber_length": np.asarray(p.optimal_fiber_length),
        "max_contraction_velocity": np.asarray(p.max_contraction_velocity),
        **{k: np.zeros((1, n)) for k in ("excitation", "activation", "fiber_length",
           "fiber_velocity", "active_fiber_force", "passive_fiber_force",
           "active_force_length")},
    }  # fmt: skip
    _, scored = ms.muscle_inputs(r, energy=MEASURED)
    np.testing.assert_allclose(scored.mass, p.mass, rtol=1e-12)
    moved = ~np.isclose(np.asarray(p.mass), np.asarray(base.params.mass))
    leg = {f"{m}_{s}" for ms_ in ca.LEG_MUSCLES.values() for m in ms_ for s in "rl"}
    for i, name in enumerate(names):
        arm = name.removesuffix("_l") in {"DELT1", "TRIlong", "BIClong"}
        trunk = name.startswith(
            ("EO", "IO", "IL_", "LTp", "MF_", "Ps_", "QL_", "rect_abd")
        )
        if name in leg or arm or trunk:
            assert moved[i], name
