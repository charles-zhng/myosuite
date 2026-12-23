# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive hip flexion-extension moment of the default body (the calf elastic toe body) against two measured sources.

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

In flexion with the knee straight the hamstrings dominate. Marshall & Siegler 2014 (BMC Musculoskelet
Disord 15:223) measured the gravity-corrected torque of the passive straight leg raise in 45 men of
84.2 kg (the reference person's mass; pelvis and lumbar spine fixed, ankle 90 deg): slope over 20-50
deg 0.47 (SD 0.15) N m/deg, peak 43.6 (23.6) N m at 79.4 (17.8) deg.
``fix_hip_extensor_passive`` is fitted to Silder's hip moments only.
"""

from __future__ import annotations

import math
from functools import cache

import mujoco
import numpy as np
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


def _config(body: str = "default", capsule: bool = True):  # noqa: ANN202
    """The default body, :meth:`rigid` or the default without ``fix_hip_extensor_passive``
    (``source_curve``), with or without the capsule."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig

    make = FullbodyV2SpecConfig.rigid if body == "rigid" else FullbodyV2SpecConfig
    options = {"fix_hip_extensor_passive": False} if body == "source_curve" else {}
    return make(enable_hip_capsule=capsule, **options)


@cache
def _model(body: str = "default", capsule: bool = True) -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
    from myosuite.physics import elastic_muscle as em

    return em.compile_spec(build_fullbody_v2_spec(_config(body, capsule)))


@pytest.mark.parametrize("body", ["default", "rigid"])
def test_hip_capsule_reproduces_van_arkel(body: str) -> None:
    """The capsule adds 5 N m at 12 deg extension, 0.8 N m/deg beyond, nothing above engagement,
    and is on by default and off in rigid()."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
    from myosuite.core.fullbody_v2 import ligaments as lg

    assert FullbodyV2SpecConfig().enable_hip_capsule
    assert not FullbodyV2SpecConfig.rigid().enable_hip_capsule
    on, off = _model(body, True), _model(body, False)
    assert off.ntendon == on.ntendon - 2
    hips = np.radians([-20.0, -15.0, -12.0, -6.0, 0.0, 30.0, 90.0])
    for side in ("r", "l"):
        added = []
        for q in hips:
            pose = {f"hip_flexion_{side}": float(q)}
            m_on = lg.passive_moment(on, mujoco.MjData(on), f"hip_flexion_{side}", pose)
            m_off = lg.passive_moment(
                off, mujoco.MjData(off), f"hip_flexion_{side}", pose
            )
            added.append(m_on["ligament"] - m_off["ligament"])
        np.testing.assert_allclose(added, lg.hip_capsule_moment(hips), atol=1e-6)
        assert added[2] == pytest.approx(5.0, abs=1e-6)
        assert added[0] - added[1] == pytest.approx(4.0, abs=1e-6)
        assert added[-3:] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def _check(hips: tuple[float, ...], body: str = "default") -> None:
    from myosuite.biomechanics import joint_moment_curves as jc
    from myosuite.biomechanics import joint_moment_refs as jr

    posture = {"knee_angle": KNEE_DEG, "ankle_angle": 0.0}
    silder = {
        p.angle_deg: p.scaled()
        for p in jr.silder2007_points()
        if p.joint == "hip_flexion" and p.posture_deg == posture
    }
    cond = jc.Condition.make("passive", "hip_flexion", posture)
    for hip, m in zip(hips, jc.condition_torque(_model(body), cond, hips), strict=True):
        s, r = silder[hip], riener1999_hip(hip, KNEE_DEG)
        print(f"hip {hip:g}: model {m:.2f}, Silder {s:.2f}, Riener {r:.2f} N m")
        assert min(s, r) - TOL_NM <= m <= max(s, r) + TOL_NM, (hip, m, s, r)


@pytest.mark.xfail(
    strict=True,
    reason="g146: with the hip capsule the passive hip moment at knee 15 deg is 10.4 N m at 15 deg "
    "extension (3.0 without) against 19.0 (Riener) to 34.4 (Silder, scaled); the muscles give 0.9 "
    "N m at hip 0 against 8.8 and 9.5",
)
@pytest.mark.biomech_refs(SILDER)
def test_passive_hip_moment_in_extension() -> None:
    """Hip 10-15 deg extension, knee 15 deg: inside both sources' range."""
    _check(EXTENSION_DEG)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "source_curve",
            marks=pytest.mark.xfail(
                strict=True,
                reason="g146: passive hip moment at knee 15 deg is -27.1 N m at 45 deg flexion "
                "against -3.4 (Silder, scaled) and -2.5 (Riener), and -54.4 at 60 deg against -9.1 "
                "and -8.8; the hamstrings and the gluteus maximus give over 90 % of it",
            ),
        ),
        pytest.param(
            "default",
            marks=pytest.mark.xfail(
                strict=True,
                reason="g146: with fix_hip_extensor_passive -13.3 N m at 45 deg against -3.4 and "
                "-2.5, and -20.4 at 60 deg against -9.1 and -8.8",
            ),
        ),
    ],
)
@pytest.mark.biomech_refs(SILDER)
def test_passive_hip_moment_in_flexion(body: str) -> None:
    """Hip 45-60 deg flexion, knee 15 deg: inside both sources' range."""
    _check(FLEXION_DEG, body)


SLR_SLOPE = (0.47, 0.15)
"""Marshall & Siegler 2014, men: slope over 20-50 deg of hip flexion [N m/deg], mean and SD."""
SLR_PEAK = (43.6, 23.6)
SLR_PEAK_DEG = 79.4
"""Their peak torque [N m], mean and SD, and the mean angle where it was reached."""


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "source_curve",
            marks=pytest.mark.xfail(
                strict=True,
                reason="g146: straight leg raise 1.49 N m/deg over 20-50 deg and 104 N m at 79 deg "
                "against 0.47 +- 0.15 and 43.6 +- 23.6 (Marshall & Siegler 2014, 45 men); fixed by "
                "fix_hip_extensor_passive",
            ),
        ),
        "default",
    ],
)
def test_straight_leg_raise(body: str) -> None:
    """Knee straight: slope over 20-50 deg and moment at the mean end of range within 2 SD.

    The data were not used to fit ``fix_hip_extensor_passive``.
    """
    from myosuite.biomechanics import joint_moment_curves as jc

    cond = jc.Condition.make("passive", "hip_flexion", {"knee_angle": 0.0})
    hips = np.arange(20.0, 51.0, 5.0)
    slope = -np.polyfit(hips, jc.condition_torque(_model(body), cond, hips), 1)[0]
    peak = -jc.condition_torque(_model(body), cond, [SLR_PEAK_DEG])[0]
    print(f"{body}: {slope:.2f} N m/deg, {peak:.1f} N m at {SLR_PEAK_DEG} deg")
    assert abs(slope - SLR_SLOPE[0]) <= 2 * SLR_SLOPE[1]
    assert abs(peak - SLR_PEAK[0]) <= 2 * SLR_PEAK[1]


def test_extensor_option_changes_only_the_passive_strain() -> None:
    """On by default, off in rigid(); only the passive strain of the six hip extensors per side
    moves."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
    from myosuite.core.fullbody_v2 import hip_extensor_passive as hep
    from myosuite.physics import elastic_muscle as em

    assert FullbodyV2SpecConfig().fix_hip_extensor_passive
    assert not FullbodyV2SpecConfig.rigid().fix_hip_extensor_passive
    with pytest.raises(ValueError, match="fix_hip_extensor_passive"):
        FullbodyV2SpecConfig.rigid(fix_hip_extensor_passive=True)
    off, on = _model("source_curve"), _model()
    ids = [on.actuator(f"{m}_{s}").id for m in hep.MUSCLES for s in hep.SIDES]
    slot = em.GAINPRM_LAYOUT.index("passive_fiber_strain")
    np.testing.assert_allclose(on.actuator_gainprm[ids, slot], hep.PASSIVE_STRAIN)
    gain = on.actuator_gainprm.copy()
    gain[ids, slot] = off.actuator_gainprm[ids, slot]
    np.testing.assert_array_equal(gain, off.actuator_gainprm)
    for f in ("actuator_biasprm", "actuator_dynprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(off, f), getattr(on, f), f)
