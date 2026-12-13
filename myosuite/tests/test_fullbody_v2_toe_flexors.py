# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Long toe flexors (``fhl``, ``fdl``) of the calf body: size against anatomy, strength against dynamometry.

* Size. Physiological cross-section over the triceps surae's (soleus and both
  gastrocnemii): MRI in 24 young adults fhl 0.086, fdl 0.038 (Handsfield et al. 2014,
  J Biomech 47:631, Table S1) and cadavers 0.080 / 0.050 (the cadaver values of that
  table). At a common specific tension peak force scales with cross-section, so each
  toe flexor's peak force over the triceps' must lie between the two.
* Strength. Maximal isometric toe-flexion moment about the MTP of 20 young men: lowest
  6.3 +- 2.6 N m (ankle 35 deg plantarflexed, MTP 0 deg), highest 14.2 +- 5.8 N m
  (ankle 0-10 deg dorsiflexed, MTP 45 deg dorsiflexed) (Goldmann & Brueggemann 2012,
  J Anat 221:187, abstract and search excerpts; full text not read); 15 men before
  training 0.21-0.24 N m/kg (Goldmann et al. 2013, J Sports Sci 31:424, abstract).
  The plantar intrinsic muscles, which the model lacks, give about a third of
  electrically evoked toe-flexion torque (35 %, 9 adults; J Exp Biol 2025,
  228:jeb249816) and have about the volume of the extrinsic toe flexors (92.6 vs
  88.6 cm^3, 17 young men; Kusagawa et al. 2022, J Foot Ankle Res 15:22).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import joint_moment_curves as jc
from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

CALF = "ref_male_calf_elastic"
TOE_BODY_FIELDS = {"fix_toe_range": True, "fix_windlass_pulley": True}
TRICEPS = ("soleus", "gasmed", "gaslat")
PCSA_RATIO_BOUNDS = {"fhl": (0.080, 0.086), "fdl": (0.038, 0.050)}
"""Measured cross-section over the triceps surae's: (lower, upper) of the cadaver and
MRI values."""
LOWEST_MOMENT_NM = 6.3 - 2.6
"""One SD below the lowest group-mean toe-flexion moment of the dynamometer grid
(ankle 35 deg plantarflexed, MTP 0 deg); every grid cell's mean is at least 6.3 N m."""
ANKLE_GRID_DEG = (10.0, 0.0, -10.0, -20.0, -35.0)
"""Ankle angles (dorsiflexion positive) of the dynamometer grid, tested at MTP 0 deg,
where passive toe moments vanish."""
def _cfg(**fields: bool) -> Any:
    return dataclasses.replace(sv.strength_variant(CALF), **TOE_BODY_FIELDS, **fields)


@functools.cache
def _model(**fields: bool) -> mujoco.MjModel:
    return em.compile_spec(build_fullbody_v2_spec(_cfg(**fields)))


def peak_forces(model: mujoco.MjModel) -> np.ndarray:
    """Peak isometric force [N] of every actuator (elastic ``gainprm[0]``, native ``gainprm[2]``)."""
    elastic = em.elastic_actuator_mask(model)
    return np.where(elastic, model.actuator_gainprm[:, 0], model.actuator_gainprm[:, 2])


def toe_flexion_moment(
    model: mujoco.MjModel, ankle_deg: float, mtp_dorsiflexion_deg: float
) -> float:
    """Isometric toe-flexion moment [N m] about the right MTP: every muscle with a toe
    plantarflexion arm at full activation, passive forces included, knee at 60 deg."""
    sample = cc.TorqueSample(
        joint="mtp_angle_r",
        angle=-math.radians(mtp_dorsiflexion_deg),
        direction=1,
        posture={
            "ankle_angle_r": math.radians(ankle_deg),
            "knee_angle_r": math.radians(60.0),
        },
    )
    proto = cc.Protocol(samples=(sample,), include_joint_passive=True)
    return float(jc.static_torque(cc.probe_protocol(model, proto))[0])


FIELDS = [pytest.param({}, id="calf_toe_body")]


@pytest.mark.parametrize("fields", FIELDS)
@pytest.mark.parametrize("side", ["r", "l"])
def test_toe_flexors_have_their_measured_size_relative_to_the_triceps(
    fields: dict, side: str
) -> None:
    model = _model(**fields)
    force = peak_forces(model)
    triceps = sum(force[model.actuator(f"{t}_{side}").id] for t in TRICEPS)
    for muscle, (lo, hi) in PCSA_RATIO_BOUNDS.items():
        ratio = force[model.actuator(f"{muscle}_{side}").id] / triceps
        print(f"{muscle}_{side}: {ratio:.4f} of the triceps (measured {lo}-{hi})")
        assert lo <= ratio <= hi, muscle


@pytest.mark.parametrize("fields", FIELDS)
def test_toe_flexion_strength_matches_dynamometry(fields: dict) -> None:
    moments = [toe_flexion_moment(_model(**fields), a, 0.0) for a in ANKLE_GRID_DEG]
    print(dict(zip(ANKLE_GRID_DEG, np.round(moments, 2))))
    assert min(moments) >= LOWEST_MOMENT_NM
