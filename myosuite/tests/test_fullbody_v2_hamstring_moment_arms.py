"""Hamstring hip and knee moment arms of the v2 bodies against published measurements.

Moment arms follow :mod:`myosuite.biomechanics.moment_arm_refs` (``r = -dL/dtheta``, positive in
the DoF's positive direction: hip flexion, adduction and internal rotation, knee flexion), with
every other joint at zero. The geometry is shared by the rigid, calibrated and elastic bodies, so
each check runs on the default body and on the calf elastic body.

Sources (values in mm):

* Dostal, Soderberg & Andrews 1986, Phys Ther 66:351 (doi:10.1093/ptj/66.3.351): straight-line
  model from the attachment coordinates of one male cadaver, anatomical position. Read second
  hand, from Neumann 2010 (J Orthop Sports Phys Ther 40:82, Table 1) and Kellis & Blazevich 2022
  (BMC Sports Sci Med Rehabil 14:166, Table 1). It is the only published hamstring hip-adduction
  and hip-rotation moment arm we found; Chen & Franklin's systematic compilation (2025, Ann Biomed
  Eng 53:1757) lists no measured hamstring frontal- or transverse-plane hip moment arm.
* Duda, Brand & Claes 1996, J Biomech 29:1185 (doi:10.1016/0021-9290(96)00025-5): attachments of
  six cadavers; hip extension at 0 deg, via Kellis & Blazevich 2022, Table 1.
* Arnold, Salinas, Asakawa & Delp 2000, Comput Aided Surg 5:108: cadaver tendon excursion;
  hip extension at 30 deg flexion and knee flexion, via Kellis & Blazevich 2022, Table 1.
* Buford et al. 1997, IEEE Trans Rehabil Eng 5:367 (doi:10.1109/86.650292): tendon excursion,
  15 cadaver knees; knee flexion near the arm's peak, via Kellis & Blazevich 2022, Table 1.

A single specimen (Dostal) has no spread, so its values get a tolerance of
:data:`SINGLE_SPECIMEN_TOL_MM`: half the largest spread between Dostal's and Duda's hip-extension
arms of one hamstring at the same posture (biceps femoris long head, 43 against 54-58 mm), rounded
up. Multi-source checks use the range of the sources +/- :data:`SOURCE_TOL_MM`.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

HIP_FLEX = "Hip extension(-)/flexion(+)"
HIP_ADD = "Hip abduction(-)/adduction(+)"
HIP_ROT = "Hip external(-)/internal(+) rotation"
KNEE = "Knee extension(-)/flexion(+)"

SINGLE_SPECIMEN_TOL_MM = 8.0
"""Tolerance around a one-specimen value [mm] (see the module docstring)."""
SOURCE_TOL_MM = 5.0
"""Tolerance beyond the range of several sources [mm]."""

DOSTAL1986_ADDUCTION_MM = {"semiten": 9.0, "semimem": 4.0, "bflh": 19.0}
"""Dostal et al. 1986: hip adduction moment arm at the anatomical position [mm]."""
DOSTAL1986_ROTATION_MM = {"semiten": 5.0, "semimem": 3.0, "bflh": -6.0}
"""Dostal et al. 1986: hip internal-rotation moment arm at the anatomical position [mm]."""
HIP_EXTENSION_0DEG_MM = {
    "semiten": (44.0, 57.0),
    "semimem": (38.0, 46.0),
    "bflh": (43.0, 58.0),
}
"""Hip extension moment arm at 0 deg [mm], range of Duda et al. 1996 and Dostal et al. 1986."""
ARNOLD2000_EXTENSION_30DEG_MM = {"semiten": 66.7, "semimem": 55.5}
"""Arnold et al. 2000: hip extension moment arm at 30 deg hip flexion [mm]."""
KNEE_FLEXION_PEAK_MM = {
    "semiten": (55.0, (55.3, 55.4)),
    "semimem": (50.0, (46.3, 46.4)),
    "bflh": (55.0, (30.0, 30.0)),
}
"""Knee flexion moment arm near its peak: (knee angle [deg], (min, max) [mm]) of Buford et al. 1997
(ST 55.4 at 57 deg, SM 46.3 at 53 deg, BFLH 30 at 55 deg) and Arnold et al. 2000 (ST 55.3 at 60 deg,
SM 46.4 at 50 deg; its BFLH entry is not used, Arnold measured only the medial hamstrings)."""

BODIES = ("v2", "calf_elastic")

ADDUCTION_TOO_LONG = pytest.mark.xfail(
    strict=True,
    reason="g51: hip adduction arm about 3x Dostal 1986's single-specimen value "
    "(ST 25.7 vs 9 mm, SM 15.4 vs 4 mm at the anatomical position)",
)
BFLH_KNEE_TOO_LONG = pytest.mark.xfail(
    strict=True,
    reason="g51: biceps femoris long head knee flexion arm 36.6 mm at 55 deg against "
    "30 mm (Buford 1997, 15 cadavers); inherited from Rajagopal 2016",
)


@cache
def _probe(body: str):  # noqa: ANN202
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    cfg = {
        "v2": FullbodyV2SpecConfig,
        "calf_elastic": lambda: strength_variant("ref_male_calf_elastic"),
    }[body]()
    return mar.MomentArmProbe(build_fullbody_v2_spec(cfg).compile())


def _arm(body: str, muscle: str, dof: str, deg: float) -> float:
    return float(_probe(body).moment_arms((muscle,), dof, np.array([deg]))[0, 0])


def _cases(muscles: tuple[str, ...], xfail: dict[str, pytest.MarkDecorator]) -> list:
    return [
        pytest.param(b, m, marks=xfail.get(m, ()), id=f"{b}-{m}")
        for b in BODIES
        for m in muscles
    ]


@pytest.mark.parametrize(
    ("body", "muscle"),
    _cases(
        ("semiten", "semimem", "bflh"),
        {"semiten": ADDUCTION_TOO_LONG, "semimem": ADDUCTION_TOO_LONG},
    ),
)
def test_hip_adduction_arm_matches_dostal1986(body: str, muscle: str) -> None:
    r = _arm(body, muscle, HIP_ADD, 0.0)
    ref = DOSTAL1986_ADDUCTION_MM[muscle]
    assert abs(r - ref) <= SINGLE_SPECIMEN_TOL_MM, (body, muscle, round(r, 1), ref)


@pytest.mark.parametrize(("body", "muscle"), _cases(("semiten", "semimem", "bflh"), {}))
def test_hip_rotation_arm_matches_dostal1986(body: str, muscle: str) -> None:
    r = _arm(body, muscle, HIP_ROT, 0.0)
    ref = DOSTAL1986_ROTATION_MM[muscle]
    assert abs(r - ref) <= SINGLE_SPECIMEN_TOL_MM, (body, muscle, round(r, 1), ref)


@pytest.mark.parametrize(("body", "muscle"), _cases(("semiten", "semimem", "bflh"), {}))
def test_hip_extension_arm_at_neutral_within_cadaver_range(
    body: str, muscle: str
) -> None:
    r = -_arm(body, muscle, HIP_FLEX, 0.0)
    lo, hi = HIP_EXTENSION_0DEG_MM[muscle]
    assert lo - SOURCE_TOL_MM <= r <= hi + SOURCE_TOL_MM, (body, muscle, round(r, 1))


@pytest.mark.parametrize(("body", "muscle"), _cases(("semiten", "semimem"), {}))
def test_hip_extension_arm_at_30deg_matches_arnold2000(body: str, muscle: str) -> None:
    r = -_arm(body, muscle, HIP_FLEX, 30.0)
    ref = ARNOLD2000_EXTENSION_30DEG_MM[muscle]
    assert abs(r - ref) <= SOURCE_TOL_MM, (body, muscle, round(r, 1), ref)


@pytest.mark.parametrize(
    ("body", "muscle"),
    _cases(("semiten", "semimem", "bflh"), {"bflh": BFLH_KNEE_TOO_LONG}),
)
def test_knee_flexion_arm_near_peak_matches_tendon_excursion(
    body: str, muscle: str
) -> None:
    deg, (lo, hi) = KNEE_FLEXION_PEAK_MM[muscle]
    r = _arm(body, muscle, KNEE, deg)
    assert lo - SOURCE_TOL_MM <= r <= hi + SOURCE_TOL_MM, (body, muscle, round(r, 1))


@pytest.mark.parametrize("body", BODIES)
def test_semitendinosus_adducts_more_than_semimembranosus(body: str) -> None:
    """Dostal et al. 1986 orders the adduction arms BFLH > ST > SM, the model's order is ST > BFLH > SM;
    the ST-SM order, which the wasted-torque cost acts on, agrees."""
    st, sm = (_arm(body, m, HIP_ADD, 0.0) for m in ("semiten", "semimem"))
    assert st > sm
