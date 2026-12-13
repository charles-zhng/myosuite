# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive hip flexion-extension moment of the calf elastic toe body against two measured sources.

* Silder, Whittington, Heiderscheit & Thelen 2007 (J Biomech 40:2628): 20 young adults, relaxed
  limbs moved by a therapist, EMG-checked; mean curves as digitised by Uhlrich et al. 2022 (refs
  folder), scaled to the reference person (``MomentPoint.scaled``).
* Riener & Edrich 1999 (J Biomech 32:539): 10 healthy subjects; their double-exponential fit with
  the coefficients printed in Prasad et al. 2025 (Wearable Technologies 6:e39, Eq. 2), angles in
  degrees, hip and knee flexion positive and the moment positive in flexion (the reading that
  matches Silder's sign at both range ends). Not scaled.

At knee 15 deg (Silder's hip slice) both give a steep flexion moment in extension (19.0 and
34.4 N m at 15 deg) and agree within 1 N m at 45-60 deg of flexion, so both ends gate. Each
check takes the range of the two sources +/- :data:`TOL_NM`.
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache

import mujoco
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SILDER = "passive/silder2007_digitized_passive_moments_uhlrich2022.csv"
TOL_NM = 1.5
"""As the knee check (``test_fullbody_v2_knee_passive.TOL_NM``)."""
KNEE_DEG = 15.0
EXTENSION_DEG = (-15.0, -10.0)
FLEXION_DEG = (45.0, 60.0)


def riener1999_hip(hip: float, knee: float) -> float:
    """Riener & Edrich 1999 passive hip moment [N m, flexion +] at hip and knee flexion [deg]."""
    e = math.exp
    return (
        e(1.4655 - 0.0034 * knee - 0.0750 * hip)
        - e(1.3403 - 0.0226 * knee + 0.0305 * hip)
        + 8.072
    )


def _config():  # noqa: ANN202
    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    return dataclasses.replace(
        strength_variant("ref_male_calf_elastic"),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )


@cache
def _model() -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
    from myosuite.physics import elastic_muscle as em

    return em.compile_spec(build_fullbody_v2_spec(_config()))


def _check(hips: tuple[float, ...]) -> None:
    from myosuite.biomechanics import joint_moment_curves as jc
    from myosuite.biomechanics import joint_moment_refs as jr

    posture = {"knee_angle": KNEE_DEG, "ankle_angle": 0.0}
    silder = {
        p.angle_deg: p.scaled()
        for p in jr.silder2007_points()
        if p.joint == "hip_flexion" and p.posture_deg == posture
    }
    cond = jc.Condition.make("passive", "hip_flexion", posture)
    for hip, m in zip(hips, jc.condition_torque(_model(), cond, hips), strict=True):
        s, r = silder[hip], riener1999_hip(hip, KNEE_DEG)
        print(f"hip {hip:g}: model {m:.2f}, Silder {s:.2f}, Riener {r:.2f} N m")
        assert min(s, r) - TOL_NM <= m <= max(s, r) + TOL_NM, (hip, m, s, r)


@pytest.mark.biomech_refs(SILDER)
def test_passive_hip_moment_in_extension() -> None:
    """Hip 10-15 deg extension, knee 15 deg: inside both sources' range."""
    _check(EXTENSION_DEG)


@pytest.mark.biomech_refs(SILDER)
def test_passive_hip_moment_in_flexion() -> None:
    """Hip 45-60 deg flexion, knee 15 deg: inside both sources' range."""
    _check(FLEXION_DEG)
