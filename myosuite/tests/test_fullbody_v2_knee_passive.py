# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive knee moment near full extension of the calf elastic toe body against two measured sources.

* Silder, Whittington, Heiderscheit & Thelen 2007 (J Biomech 40:2628): 20 young adults, relaxed
  limbs moved by a therapist, EMG-checked; mean curves as digitised by Uhlrich et al. 2022 (refs
  folder), scaled to the reference person (``MomentPoint.scaled``).
* Riener & Edrich 1999 (J Biomech 32:539): 10 healthy subjects; their double-exponential fit with
  the coefficients printed in Prasad et al. 2025 (Wearable Technologies 6:e39, Eq. 2), angles in
  degrees. The secondary sources do not state the sign conventions; only the reading with the
  ankle angle and moment plantarflexion-positive gives the sign and size of Silder's ankle curves
  and a knee moment that grows with dorsiflexion (gastrocnemius stretch), so that reading is used.
  Not scaled: the subjects' anthropometry was not read.

At the hip-neutral postures both sources cover (hip 0 deg, ankle 15 deg plantarflexion or 20 deg
dorsiflexion) both rise steeply over the last 10 deg of extension. Each check takes the range of
the two sources +/- :data:`TOL_NM`.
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
"""Silder 2007 Table 3: RMS error of their knee fit, 1.4 +/- 0.3 N m (identification trials), rounded up."""
NEAR_EXTENSION_DEG = (0.0, 5.0, 10.0)
GASTROC_SLACK = {"hip_flexion": 0.0, "ankle_angle": -15.0}
DORSIFLEXED = {"hip_flexion": 0.0, "ankle_angle": 20.0}

DORSIFLEXED_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="g66: with the ankle at 20 deg dorsiflexion the passive knee moment at full extension "
    "is 6.9 N m against 25.3 (Silder, scaled) and 19.6 (Riener); "
    "the gastrocnemius share is short (medial head knee arm 10.3 mm at extension, below 12-42 mm)",
)


def riener1999_knee(hip: float, knee: float, ankle: float) -> float:
    """Riener & Edrich 1999 passive knee moment [N m, flexion +] at hip flexion, knee flexion and ankle
    dorsiflexion angles [deg]."""
    a = -ankle
    e = math.exp
    return (
        e(1.800 - 0.0460 * a - 0.0352 * knee + 0.0217 * hip)
        - e(-3.971 - 0.0004 * a + 0.0495 * knee - 0.0128 * hip)
        - 4.820
        + e(2.220 - 0.150 * knee)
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


def _silder(posture: dict[str, float]) -> dict[float, float]:
    from myosuite.biomechanics import joint_moment_refs as jr

    return {
        p.angle_deg: p.scaled()
        for p in jr.silder2007_points()
        if p.joint == "knee_angle" and p.posture_deg == posture
    }


def _check(posture: dict[str, float]) -> None:
    from myosuite.biomechanics import joint_moment_curves as jc

    silder = _silder(posture)
    cond = jc.Condition.make("passive", "knee_angle", posture)
    model = jc.condition_torque(_model(), cond, NEAR_EXTENSION_DEG)
    for knee, m in zip(NEAR_EXTENSION_DEG, model, strict=True):
        s = silder[knee]
        r = riener1999_knee(posture["hip_flexion"], knee, posture["ankle_angle"])
        lo, hi = min(s, r) - TOL_NM, max(s, r) + TOL_NM
        print(
            f"{posture} knee {knee:g}: model {m:.2f}, Silder {s:.2f}, Riener {r:.2f} N m"
        )
        assert lo <= m <= hi, (posture, knee, m, s, r)


@pytest.mark.biomech_refs(SILDER)
def test_passive_knee_moment_near_extension_gastrocnemius_slack() -> None:
    """Knee 0-10 deg, hip 0, ankle 15 deg plantarflexion: inside both sources' range."""
    _check(GASTROC_SLACK)


@DORSIFLEXED_DEFECT
@pytest.mark.biomech_refs(SILDER)
def test_passive_knee_moment_near_extension_dorsiflexed() -> None:
    """Knee 0-10 deg, hip 0, ankle 20 deg dorsiflexion: inside both sources' range."""
    _check(DORSIFLEXED)
