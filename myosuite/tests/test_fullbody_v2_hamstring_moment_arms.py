"""Hamstring hip and knee moment arms of the v2 bodies against published measurements.

Moment arms follow :mod:`myosuite.biomechanics.moment_arm_refs` (``r = -dL/dtheta``, positive in
the DoF's positive direction: hip flexion, adduction and internal rotation, knee flexion), with
every other joint at zero. The geometry is shared by the rigid, calibrated and elastic bodies, so
each check runs on the uncalibrated elastic body and on the default body.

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
  hip extension at 30 deg flexion, via Kellis & Blazevich 2022, Table 1.

Knee flexion moment arm peaks are those of the tendon-excursion (TE) cadaver curves in Chen &
Franklin's compilation (2025, data doi:10.6084/m9.figshare.26018563, CC BY 4.0), read at test time
(:data:`KNEE_TE_STUDIES`); the spread is the range of the studies' peaks:

* semimembranosus 37.7-40.8 mm: Buford et al. 1997 (IEEE Trans Rehabil Eng 5:367; 15 cadaver
  specimens, 56.7 +/- 8.5 years; not read, values as digitised by Chen & Franklin) 37.7 mm at 30 deg; Arnold et al. 2000 (3 specimens, hip at 0 deg;
  Fig. 6, read: per-specimen peaks about 37, 39 and 41 mm) mean curve 38.2 mm at 70 deg; Spoor &
  van Leeuwen 1992 (J Biomech 25:201; one leg, 89 years) 39.8 mm at 62 deg; Sobczak et al. 2013
  (5 cadavers, 84 +/- 9 years) 40.8 mm at 45 deg;
* semitendinosus 44.0-62.1 mm: Snoeck et al. 2021 (7 cadavers) 44.0 mm at 65 deg; Buford 48.2 mm
  at 80 deg; Arnold 48.5 mm at 60 deg (per specimen about 47, 49 and 51 mm); Spoor & van Leeuwen
  52.9 mm at 62 deg; Sobczak 62.1 mm at 75 deg;
* biceps femoris long head 10.6-30.5 mm: Visser et al. 1990 (J Biomech 23:1129; 5 cadavers) a
  constant 10.6 mm; Spoor & van Leeuwen 21.7 mm at 62 deg; Buford 30.5 mm at 60 deg (Arnold
  measured only the medial hamstrings).

Kellis & Blazevich 2022's Table 1 lists "Buford ST 55.4 / SM 46.3" and "Arnold ST 55.3 / SM 46.4";
neither matches the measured curves (Arnold 2000 Fig. 6 above; Arnold states its peaks lie within
4 mm of Buford's), and the values are those of Rajagopal 2016's paths, so they are not used.

A single specimen (Dostal) has no spread, so its values get a tolerance of
:data:`SINGLE_SPECIMEN_TOL_MM`: half the largest spread between Dostal's and Duda's hip-extension
arms of one hamstring at the same posture (biceps femoris long head, 43 against 54-58 mm), rounded
up. The hip checks use the range of the sources +/- :data:`SOURCE_TOL_MM`.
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
KNEE_TE_STUDIES = {
    "semimem": ("Semimembranosus", 4),
    "semiten": ("Semitendinosus", 5),
    "bflh": ("Biceps femoris (long)", 3),
}
"""Model muscle -> (compilation's muscle, number of tendon-excursion cadaver studies)."""
KNEE_GRID_DEG = np.arange(0.0, 120.1, 5.0)
"""Knee angles over which the model's peak arm is taken [deg]."""

BODIES = ("elastic", "default")

ADDUCTION_TOO_LONG = pytest.mark.xfail(
    strict=True,
    reason="g51: hip adduction arm about 3x Dostal 1986's single-specimen value "
    "(ST 25.7 vs 9 mm, SM 15.4 vs 4 mm at the anatomical position)",
)
SM_KNEE_TOO_LONG = pytest.mark.xfail(
    strict=True,
    reason="g89: semimembranosus peak knee flexion arm 46.2 mm (50 deg) against the four "
    "tendon-excursion studies' peaks 37.7-40.8 mm (Buford, Arnold 2000, Spoor & van Leeuwen, "
    "Sobczak); Rajagopal 2016's tibial SM_at_condyles cylinder, not fixed",
)
BFLH_KNEE_TOO_LONG = pytest.mark.xfail(
    strict=True,
    reason="g89: biceps femoris long head peak knee flexion arm 36.8 mm (60 deg) against the "
    "tendon-excursion studies' peaks 10.6-30.5 mm (Visser, Spoor & van Leeuwen, Buford 1997); "
    "inherited from Rajagopal 2016, not fixed",
)


@cache
def _probe(body: str):  # noqa: ANN202
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    cfg = {
        "elastic": FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True),
        "default": FullbodyV2SpecConfig(),
    }[body]
    return mar.MomentArmProbe(build_fullbody_v2_spec(cfg).compile())


@cache
def _te_peaks(muscle: str) -> dict[str, float]:
    """Peak knee flexion arm [mm] of each tendon-excursion cadaver curve of *muscle*, by study."""
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    name = KNEE_TE_STUDIES[muscle][0]
    out: dict[str, float] = {}
    for c in mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV):
        if (
            c.muscle == name
            and c.primary_dof == KNEE
            and c.method.startswith("TE")
            and c.subject_type.endswith("C")
        ):
            out[c.reference] = max(out.get(c.reference, 0.0), float(c.value_mm.max()))
    return out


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


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize(
    ("body", "muscle"),
    _cases(
        ("semiten", "semimem", "bflh"),
        {"semimem": SM_KNEE_TOO_LONG, "bflh": BFLH_KNEE_TOO_LONG},
    ),
)
def test_knee_flexion_arm_peak_within_tendon_excursion_studies(
    body: str, muscle: str
) -> None:
    """The model's peak knee flexion arm lies within the range of the measured studies' peaks."""
    peaks = _te_peaks(muscle)
    assert len(peaks) == KNEE_TE_STUDIES[muscle][1], sorted(peaks)
    r = _probe(body).moment_arms((muscle,), KNEE, KNEE_GRID_DEG)[:, 0]
    lo, hi = min(peaks.values()), max(peaks.values())
    peak = float(r.max())
    assert lo <= peak <= hi, (
        body,
        muscle,
        round(peak, 1),
        float(KNEE_GRID_DEG[r.argmax()]),
        {k: round(v, 1) for k, v in peaks.items()},
    )


@pytest.mark.parametrize("body", BODIES)
def test_semitendinosus_adducts_more_than_semimembranosus(body: str) -> None:
    """Dostal et al. 1986 orders the adduction arms BFLH > ST > SM, the model's order is ST > BFLH > SM;
    the ST-SM order, which the wasted-torque cost acts on, agrees."""
    st, sm = (_arm(body, m, HIP_ADD, 0.0) for m in ("semiten", "semimem"))
    assert st > sm
