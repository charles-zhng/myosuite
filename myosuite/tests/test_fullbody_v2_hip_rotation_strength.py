"""Hip internal and external rotation strength against measurements in young men.

Torques are the maximal isometric *active* rotation torque of the body (every muscle with a
moment arm in the tested direction at full activation, minus the passive torque) about the
model's hip rotation coordinate, knee at 90 deg. Each check runs on the uncalibrated elastic
body (anatomy, with the deep hip rotators) and on the default body.

Sources (dominant leg, isometric, rotation 0 unless stated):

* Hoglund, Wong & Rickards 2014, Int J Sports Phys Ther 9:58 (PMC3924609, Table 5): 40
  young men (76.5 kg, 1.75 m), BTE PrimusRS, make test, axis in line with the femur, pad
  just above the malleolus, knee about 90 deg, hip rotation neutral; seated at 90 deg and
  prone at 0 deg hip flexion. External rotation 56.8 (15.4) / 50.7 (12.7) N m, internal
  rotation 51.2 (16.9) / 40.6 (15.1) N m at 90 / 0 deg.
* Uritani & Fukumoto 2012, J Phys Ther Sci 24:863 (Table 2): 20 students (6 men, 60.3 kg,
  1.65 m), Biodex, knee 90 deg, backrest 10 / 55 / 85 deg; mean of both legs internal
  rotation 25.2 / 35.5 / 39.4 and external rotation 36.5 / 42.0 / 43.4 N m.
* Johnson & Hoffman 2010, J Sport Rehabil 19:12 (paywalled): 15 men (81.3 kg, 1.789 m),
  knee 90 deg, hip flexion 10 / 40 / 90 deg; read from Chen & Franklin's digitisation
  (2025, J Biomech 183:112621; data doi:10.6084/m9.figshare.26018563, CC BY 4.0) at test
  time.
* Rotation-angle dependence, from the same compilation: Cahalan et al. 1989 (four groups of
  16-21 men or women, hip 60 deg, rotation 0 and 10 deg toward the antagonist) and
  Bazett-Jones & Squier 2020 (5 men, hip 90 deg, -30 to 30 deg). Both papers are paywalled.

Checks: the ratio of torque at 90 (85) deg over 0 (10) deg hip flexion against each study
(dimensionless, independent of specific tension); absolute torque against the men's norms
carried to the reference person (84.3 kg, 1.70 m) by mass x height, within ``exp(+-0.4)``
of a study mean (the between-study band of ``test_fullbody_v2_pcsa_strength``); and the
sign of the rotation-angle dependence (more torque with the agonists stretched).
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

CHEN_CSV = "joint_strength/chen2025_moments/chen2025_joint_moments_long.csv"
BODIES = ("elastic", "default")
ACTIONS = ("hip_internal_rotation", "hip_external_rotation")
KNEE_DEG = 90.0
REFERENCE_MASS_HEIGHT = 84.3 * 1.70
"""Mass x stature of the reference person [kg m]."""
LOG_BAND = 0.4
"""Half-width of the accepted ``log(model / norm)`` band."""
RATIO_TOL = 0.05
"""Tolerance beyond the range of the studies' rotation-angle ratios."""

HOGLUND2014 = {
    ("hip_external_rotation", 90.0): (56.8, 15.4),
    ("hip_external_rotation", 0.0): (50.7, 12.7),
    ("hip_internal_rotation", 90.0): (51.2, 16.9),
    ("hip_internal_rotation", 0.0): (40.6, 15.1),
}
"""Hoglund 2014 Table 5, men, dominant leg: (action, hip flexion [deg]) -> mean, SD [N m]."""
HOGLUND2014_MASS_HEIGHT = 76.5 * 1.75

URITANI2012 = {
    "hip_internal_rotation": {10.0: 25.2, 55.0: 35.5, 85.0: 39.4},
    "hip_external_rotation": {10.0: 36.5, 55.0: 42.0, 85.0: 43.4},
}
"""Uritani 2012 Table 2, mean of both legs [N m] by backrest angle [deg]."""

JOHNSON2010 = {"hip_internal_rotation": 58, "hip_external_rotation": 59}
"""Compilation dataset numbers of Johnson & Hoffman 2010's men."""
JOHNSON2010_MASS_HEIGHT = 81.3 * 1.789

CAHALAN1989 = {"hip_internal_rotation": (101, 107, 113, 119), "hip_external_rotation": (102, 108, 114, 120)}  # fmt: skip
"""Compilation dataset numbers of Cahalan 1989's four groups (hip 60 deg)."""
BAZETT_JONES2020 = {"hip_internal_rotation": 229, "hip_external_rotation": 230}
"""Compilation dataset numbers of Bazett-Jones & Squier 2020 (hip 90 deg)."""

FLEXION_PAIRS = {"hoglund2014": (0.0, 90.0), "uritani2012": (10.0, 85.0), "johnson2010": (10.0, 90.0)}  # fmt: skip
"""Hip flexion angles [deg] of each study's ratio (low, high)."""

_FLEXION_RATIO = (
    "g115: torque at the high over the low hip flexion (Hoglund 90/0, Uritani 85/10, "
    "Johnson 90/10 deg) is {model} against {ref} measured. The gluteus medius, minimus and "
    "maximus and piriformis rotation arms swing from external to internal rotation with "
    "flexion as in Delp 1999's cadavers (model at or below Delp's means at 90 deg), so "
    "the model's internal rotators gain and its external rotators lose most of their "
    "leverage; no measured path, wrap or fibre-length error explains the gap"
)
_TOO_STRONG = (
    "g115: {model} N m against men's norms {ref} N m (scaled to 84.3 kg x 1.70 m); "
    "gluteal muscles with Delp-like rotation arms at full activation ({who})"
)
_TOO_WEAK = (
    "g115: {model} N m against men's norms {ref} N m (scaled); at 90 deg flexion only the "
    "adductor magnus, obturators and small muscles keep external-rotation arms "
    "(quadratus femoris not modelled)"
)
_ANGLE = (
    "g115: torque with the hip rotated {rot} deg toward the antagonist over torque at 0, "
    "hip {flex} deg: {model} against {ref} measured. The agonists (gluteus medius and "
    "minimus, piriformis, gluteus maximus) lose rotation arm and sit on the descending "
    "limb (fibre length 1.2-1.5 L0) when stretched"
)
XFAIL: dict[tuple[str, ...], str] = {
    ("ratio", "elastic", "hip_internal_rotation"): _FLEXION_RATIO.format(
        model="4.72 / 3.22 / 3.27", ref="1.26 / 1.56 / 1.52"
    ),
    ("ratio", "elastic", "hip_external_rotation"): _FLEXION_RATIO.format(
        model="0.26 / 0.31 / 0.31", ref="1.12 / 1.19 / 0.96"
    ),
    ("ratio", "default", "hip_internal_rotation"): _FLEXION_RATIO.format(
        model="4.71 / 3.21 / 3.26", ref="1.26 / 1.56 / 1.52"
    ),
    ("ratio", "default", "hip_external_rotation"): _FLEXION_RATIO.format(
        model="0.26 / 0.31 / 0.31", ref="1.12 / 1.19 / 0.96"
    ),
    ("norm", "elastic", "hip_internal_rotation", "90"): _TOO_STRONG.format(
        model="164.8 at 90 deg",
        ref="54.8 (Hoglund) / 46.9 (Johnson)",
        who="gluteus medius 1 54.5, gluteus minimus 48.9, gluteus medius 2 21.0 N m",
    ),
    ("norm", "elastic", "hip_external_rotation", "0"): _TOO_STRONG.format(
        model="153.0 at 0 deg / 127.5 at 10 deg",
        ref="54.3 (Hoglund) / 41.7 (Johnson)",
        who="gluteus maximus 63.5, gluteus medius 3 28.2, piriformis 21.9 N m",
    ),
    ("norm", "default", "hip_internal_rotation", "90"): _TOO_STRONG.format(
        model="87.7 at 90 deg",
        ref="54.8 (Hoglund) / 46.9 (Johnson)",
        who="gluteus medius 1 29.0, gluteus minimus 26.0 N m",
    ),
    ("norm", "default", "hip_external_rotation", "0"): _TOO_STRONG.format(
        model="81.3 at 0 deg / 67.8 at 10 deg",
        ref="54.3 (Hoglund) / 41.7 (Johnson)",
        who="gluteus maximus 33.8, gluteus medius 3 15.0, piriformis 11.5 N m",
    ),
    ("norm", "default", "hip_external_rotation", "90"): _TOO_WEAK.format(
        model="20.9 at 90 deg", ref="60.8 (Hoglund) / 40.1 (Johnson)"
    ),
    ("angle", "elastic", "hip_internal_rotation", "cahalan1989"): _ANGLE.format(
        rot=10, flex=60, model="0.873", ref="1.21-1.32 (4 groups)"
    ),
    ("angle", "default", "hip_internal_rotation", "cahalan1989"): _ANGLE.format(
        rot=10, flex=60, model="0.874", ref="1.21-1.32 (4 groups)"
    ),
    ("angle", "elastic", "hip_internal_rotation", "bazett_jones2020"): _ANGLE.format(
        rot=15, flex=90, model="0.728", ref="1.17"
    ),
    ("angle", "default", "hip_internal_rotation", "bazett_jones2020"): _ANGLE.format(
        rot=15, flex=90, model="0.728", ref="1.17"
    ),
    ("angle", "elastic", "hip_external_rotation", "bazett_jones2020"): _ANGLE.format(
        rot=15, flex=90, model="0.892", ref="1.02"
    ),
    ("angle", "default", "hip_external_rotation", "bazett_jones2020"): _ANGLE.format(
        rot=15, flex=90, model="0.891", ref="1.02"
    ),
}
"""Known gaps (test id -> reason with the measured numbers)."""


def _xfail(key: tuple[str, ...]) -> tuple:
    return (pytest.mark.xfail(strict=True, reason=XFAIL[key]),) if key in XFAIL else ()


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = {
        "elastic": FullbodyV2SpecConfig.rigid(
            enable_elastic_muscles=True, enable_deep_hip_rotators=True
        ),
        "default": FullbodyV2SpecConfig(),
    }[body]
    return em.compile_spec(build_fullbody_v2_spec(cfg))


@cache
def _torque(body: str, action: str, flexion: float, rotation: float = 0.0) -> float:
    """Active isometric rotation torque [N m] at hip *flexion* and *rotation* [deg]
    (internal positive), knee 90 deg."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration as cc  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: PLC0415

    model = _model(body)
    target = refs.StrengthTarget(
        action, rotation, 1.0, {"hip_flexion": flexion, "knee_angle": KNEE_DEG}
    )
    protocol, ratios = refs.normative_protocol(model, [target])
    total = ca.torque_contributions(cc.probe_protocol(model, protocol)).sum(1)[0]
    return float(protocol.samples[0].direction * total / ratios[0])


@cache
def _chen_curve(dataset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hip flexion [deg], rotation [deg, internal +], |torque| [N m]) of one dataset."""
    from myosuite.biomechanics import joint_moment_refs as jmr  # noqa: PLC0415

    pts = [
        p
        for p in jmr.chen2025_points()
        if p.dataset == f"chen2025:isometric_passive:{dataset}"
    ]
    assert pts, dataset
    flex = np.array([p.posture_deg["hip_flexion"] for p in pts])
    rot = np.array([p.angle_deg for p in pts])
    return flex, rot, np.abs([p.torque_nm for p in pts])


def _johnson(action: str) -> dict[float, float]:
    flex, rot, t = _chen_curve(JOHNSON2010[action])
    assert np.all(rot == 0.0)
    return dict(zip(flex.tolist(), t.tolist(), strict=True))


def _measured_flexion_ratios(action: str) -> dict[str, float]:
    j = _johnson(action)
    u = URITANI2012[action]
    return {
        "hoglund2014": HOGLUND2014[(action, 90.0)][0] / HOGLUND2014[(action, 0.0)][0],
        "uritani2012": u[85.0] / u[10.0],
        "johnson2010": j[90.0] / j[10.0],
    }


def _men_norms(action: str) -> list[tuple[str, float, float]]:
    """(study, hip flexion [deg], mean torque scaled to the reference person [N m])."""
    k_h = REFERENCE_MASS_HEIGHT / HOGLUND2014_MASS_HEIGHT
    k_j = REFERENCE_MASS_HEIGHT / JOHNSON2010_MASS_HEIGHT
    out = [("hoglund2014", f, HOGLUND2014[(action, f)][0] * k_h) for f in (0.0, 90.0)]
    out += [("johnson2010", f, t * k_j) for f, t in _johnson(action).items()]
    return out


def _angle_ratio(dataset: int, action: str) -> tuple[float, float, float]:
    """(hip flexion, rotation [deg] toward the antagonist, torque there / at 0)."""
    flex, rot, t = _chen_curve(dataset)
    sign = -1.0 if action == "hip_internal_rotation" else 1.0
    stretched = rot[np.sign(rot) == sign]
    a = float(stretched[np.argmin(np.abs(stretched))])
    ratio = float(t[rot == a][0] / t[rot == 0.0][0])
    return float(flex[0]), a, ratio


def _measured_angle_ratios(action: str) -> dict[str, tuple[float, float, float]]:
    out = {f"cahalan1989:{d}": _angle_ratio(d, action) for d in CAHALAN1989[action]}
    out["bazett_jones2020"] = _angle_ratio(BAZETT_JONES2020[action], action)
    return out


# ---------------------------------------------------------------- references agree


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize("action", ACTIONS)
def test_flexion_ratio_references_agree(action: str) -> None:
    """The three studies' 90 / 0 deg ratios lie within ``exp(+-0.4)`` of their mean."""
    r = np.array(list(_measured_flexion_ratios(action).values()))
    centre = float(np.exp(np.log(r).mean()))
    assert np.all(np.abs(np.log(r / centre)) <= LOG_BAND), r


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize("action", ACTIONS)
def test_men_norms_agree(action: str) -> None:
    """Johnson 2010's means lie within 2 SD of Hoglund 2014's at 0 (10) and 90 deg."""
    norms = {(s, f): t for s, f, t in _men_norms(action)}
    k = REFERENCE_MASS_HEIGHT / HOGLUND2014_MASS_HEIGHT
    for lo, hi in ((0.0, 10.0), (90.0, 90.0)):
        mean, sd = (k * x for x in HOGLUND2014[(action, lo)])
        assert abs(norms[("johnson2010", hi)] - mean) <= 2 * sd, (lo, hi, mean, sd)


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize("action", ACTIONS)
def test_angle_references_agree(action: str) -> None:
    """Every group is at least as strong with the agonists stretched by rotation."""
    ratios = _measured_angle_ratios(action)
    assert min(r for _, _, r in ratios.values()) >= 1.0, ratios


# ---------------------------------------------------------------- model checks


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize(
    ("body", "action"),
    [
        pytest.param(b, a, marks=_xfail(("ratio", b, a)), id=f"{b}-{a}")
        for b in BODIES
        for a in ACTIONS
    ],
)
def test_flexion_ratio_within_measured(body: str, action: str) -> None:
    """Torque at the high over the low hip flexion of each study within ``exp(+-0.4)``
    of that study's ratio, for at least one study."""
    measured = _measured_flexion_ratios(action)
    model = {
        s: _torque(body, action, hi) / _torque(body, action, lo)
        for s, (lo, hi) in FLEXION_PAIRS.items()
    }
    ok = [abs(math.log(model[s] / measured[s])) <= LOG_BAND for s in measured]
    assert any(ok), {s: (round(model[s], 2), round(measured[s], 2)) for s in measured}


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize(
    ("body", "action", "flexion"),
    [
        pytest.param(
            b, a, f, marks=_xfail(("norm", b, a, f"{f:g}")), id=f"{b}-{a}@{f:g}"
        )
        for b in BODIES
        for a in ACTIONS
        for f in (0.0, 90.0)
    ],
)
def test_strength_within_men_norms(body: str, action: str, flexion: float) -> None:
    """Torque at the study's own angle near *flexion* (0 / 10 or 90 deg) within
    ``exp(+-0.4)`` of a men's norm (Hoglund 2014 or Johnson 2010)."""
    near = [(s, f, t) for s, f, t in _men_norms(action) if abs(f - flexion) <= 10.0]
    rows = {
        f"{s}@{f:g}": (round(_torque(body, action, f), 1), round(t, 1))
        for s, f, t in near
    }
    assert any(abs(math.log(m / t)) <= LOG_BAND for m, t in rows.values()), rows


@pytest.mark.biomech_refs(CHEN_CSV)
@pytest.mark.parametrize(
    ("body", "action", "study"),
    [
        pytest.param(b, a, s, marks=_xfail(("angle", b, a, s)), id=f"{b}-{a}-{s}")
        for b in BODIES
        for a in ACTIONS
        for s in ("cahalan1989", "bazett_jones2020")
    ],
)
def test_rotation_angle_dependence(body: str, action: str, study: str) -> None:
    """Torque with the hip rotated toward the antagonist over torque at 0, at the study's
    hip flexion and rotation angle: within the range of the study's groups +-0.05."""
    ratios = [
        v for k, v in _measured_angle_ratios(action).items() if k.startswith(study)
    ]
    flex, rot, _ = ratios[0]
    lo = min(r for _, _, r in ratios) - RATIO_TOL
    hi = max(r for _, _, r in ratios) + RATIO_TOL
    model = _torque(body, action, flex, rot) / _torque(body, action, flex, 0.0)
    assert lo <= model <= hi, (round(model, 3), round(lo, 3), round(hi, 3), flex, rot)
