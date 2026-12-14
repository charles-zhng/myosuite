"""Hip abductor strength, its angle dependence and the TFL moment arm against measurements.

Torques are the maximal isometric *active* abduction torque of the body (every muscle with an
abduction moment arm at full activation, minus the passive torque), at the side-lying
dynamometer posture of Welsh et al. 2020 (hip flexion 0, rotation 0, knee 0). Each check runs on
the uncalibrated elastic body (anatomy) and on the default body (what the strength calibration
does to it).

Sources:

* Welsh, Howitt & Howarth 2020, Int J Sports Phys Ther 15:22 (PMC7015023, Tables 2 and 3): 12
  young men (83.0 kg, 1.786 m), side-lying, straight leg; abduction torque 151 (22), 130 (21)
  and 111 (25) N m at the measured peak-effort angles 4.2, 13.2 and 20.0 deg abduction.
* Goncalves et al. 2021, PeerJ 9:e11521 (Table 2, Biodex, session 1): 20 adults (50 % women,
  69.9 kg, 1.70 m), side-lying, 15 deg abduction, 117 (22) N m.
* Isometric abduction torque against hip angle in Chen & Franklin's compilation (2025, J Biomech
  183:112621; data doi:10.6084/m9.figshare.26018563, CC BY 4.0), read at test time
  (:data:`ANGLE_CURVES`): Neumann et al. 1988 (40 young adults), Kindel & Challis 2017 (21 adults,
  knee 0 and 90 deg), Cahalan et al. 1989 (four groups of 16-21 men or women), Bazett-Jones &
  Squier 2020 (5 men). All of them measure more abduction torque in adduction than at 0 deg
  (ratio 1.10-1.26 at 10 deg adduction) and less in abduction (0.70-0.87 at 20 deg abduction;
  Welsh 2020: 0.735 from 4.2 to 20 deg). Anderson & Pandy 1999 (5 men, knee 90 deg) is the one
  data set with the opposite trend (0.90 at 10 deg adduction, interpolated); it is reported here
  and not used as a bound.
* TFL abduction moment arm: Eng et al. 2015 (J Biomech 48:3341; tendon excursion, 5 cadavers;
  anterior and posterior strings, -20 to 0 deg abduction at hip flexion 0), from the same
  compilation; Nemeth & Ohlsen 1989 (Clin Biomech 4:133; CT, 20 living subjects) report about
  46 mm (via Martelli 2017, Comput Math Methods Med 2873789, Table 3), inside Eng's range.

Torques are carried to the reference person (84.3 kg, 1.70 m) by mass x height. Angle ratios are
dimensionless and do not depend on the specific tension.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("elastic", "default")
WELSH_POSTURE = {"hip_flexion": 0.0, "hip_rotation": 0.0, "knee_angle": 0.0}
"""Dynamometer posture of Welsh 2020 [deg] (model joint stems)."""
REFERENCE_MASS_HEIGHT = 84.3 * 1.70
"""Mass x stature of the reference person [kg m]."""

WELSH2020 = ((4.2, 151.0, 22.0), (13.2, 130.0, 21.0), (20.0, 111.0, 25.0))
"""Welsh 2020: (measured abduction angle [deg], torque [N m], SD [N m]), men."""
WELSH2020_MASS_HEIGHT = 83.0 * 1.786
GONCALVES2021 = (15.0, 117.0, 22.0)
"""Goncalves 2021 Biodex: (abduction angle [deg], torque [N m], SD [N m]), pooled sexes."""
GONCALVES2021_MASS_HEIGHT = 69.9 * 1.70

ANGLE_CURVES = {
    "Neumann et al. (1988)": ("chen2025:isometric_passive:27:1:0",),
    "Kindel & Challis (2017)": (
        "chen2025:isometric_passive:47:1:0",
        "chen2025:isometric_passive:47:2:0",
    ),
    "Cahalan et al. (1989)": (
        "chen2025:isometric_passive:100:1:0",
        "chen2025:isometric_passive:106:1:0",
        "chen2025:isometric_passive:112:1:0",
        "chen2025:isometric_passive:118:1:0",
    ),
    "Bazett-Jones & Squier (2020)": ("chen2025:isometric_passive:228:1:0",),
}
"""Isometric abduction torque-angle curves of the compilation that bound the angle ratios."""
WELSH2020_ABDUCTION_RATIO = 111.0 / 151.0
"""Welsh 2020: torque at 20.0 over 4.2 deg abduction."""
RATIO_TOL = 0.05
"""Tolerance beyond the range of the studies' ratios."""
ARM_TOL_MM = 5.0
"""Tolerance beyond the range of the cadaver strings [mm]."""

ELASTIC_TOO_STRONG = pytest.mark.xfail(
    strict=True,
    reason="g91: uncalibrated elastic body 265-268 N m against Welsh 146 (+/- 2 SD 43) N m at "
    "4.2-13.2 deg and Goncalves 141 (+/- 2 SD 53) N m at 15 deg (scaled to 84.3 kg x 1.70 m): "
    "the source's 60 N/cm2 specific tension, left to the planned recalibration",
)
NO_RISE_INTO_ADDUCTION = pytest.mark.xfail(
    strict=True,
    reason="g91: torque at 10 deg adduction / at 0 deg is 0.85 (elastic) and 0.89 (default) "
    "against 1.10-1.26 in Neumann 1988, Kindel 2017, Cahalan 1989 and Bazett-Jones 2020; "
    "the abductor moment arms shorten in adduction while the fibres stay on the plateau; "
    "no measured angle-resolved abductor moment arm or sarcomere length to fix it from",
)
NO_FALL_INTO_ABDUCTION = pytest.mark.xfail(
    strict=True,
    reason="g91: torque at 20 deg abduction / at 0 deg is 1.00 (elastic) and 0.93 (default) "
    "against 0.70-0.87 in Neumann 1988, Kindel 2017 and Bazett-Jones 2020 (Welsh 2020: 0.735 "
    "from 4.2 to 20 deg); not fixed (see the adduction case)",
)


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = {
        "elastic": FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True),
        "default": FullbodyV2SpecConfig(),
    }[body]
    return em.compile_spec(build_fullbody_v2_spec(cfg))


@cache
def _abduction_torque(body: str, angles: tuple[float, ...]) -> np.ndarray:
    """Active isometric abduction torque [N m] at abduction *angles* [deg], Welsh posture."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration as cc  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: PLC0415

    model = _model(body)
    targets = [
        refs.StrengthTarget("hip_abduction", a, 1.0, posture_deg=WELSH_POSTURE)
        for a in angles
    ]
    protocol, _ = refs.normative_protocol(model, targets)
    geom = cc.probe_protocol(model, protocol)
    sign = np.array([s.direction for s in protocol.samples])
    return ca.torque_contributions(geom).sum(1) * sign


def _ratio(body: str, num_abd_deg: float, den_abd_deg: float) -> float:
    t = _abduction_torque(body, (num_abd_deg, den_abd_deg))
    return float(t[0] / t[1])


@cache
def _measured_ratios(adduction_deg: float) -> dict[str, float]:
    """Torque at *adduction_deg* (model convention, + adduction) over 0 deg, per curve."""
    from myosuite.biomechanics import joint_moment_refs as jmr  # noqa: PLC0415

    pts: dict[str, list[tuple[float, float]]] = {}
    for p in jmr.chen2025_points():
        if p.action == "hip_abduction" and p.kind == "isometric":
            pts.setdefault(p.curve, []).append((float(p.angle_deg), abs(p.torque_nm)))
    out = {}
    for curves in ANGLE_CURVES.values():
        for c in curves:
            a, t = np.array(sorted(pts[c])).T
            if a.min() <= min(adduction_deg, 0.0) and a.max() >= max(
                adduction_deg, 0.0
            ):
                out[c] = float(np.interp(adduction_deg, a, t) / np.interp(0.0, a, t))
    return out


def _cases(xfail: dict[str, pytest.MarkDecorator]) -> list:
    return [pytest.param(b, marks=xfail.get(b, ()), id=b) for b in BODIES]


@pytest.mark.parametrize("body", _cases({"elastic": ELASTIC_TOO_STRONG}))
def test_abduction_strength_within_dynamometry_norms(body: str) -> None:
    angles = (*(a for a, _, _ in WELSH2020), GONCALVES2021[0])
    model_nm = _abduction_torque(body, angles)
    refs = [
        (
            t * REFERENCE_MASS_HEIGHT / WELSH2020_MASS_HEIGHT,
            sd * REFERENCE_MASS_HEIGHT / WELSH2020_MASS_HEIGHT,
        )
        for _, t, sd in WELSH2020
    ]
    k = REFERENCE_MASS_HEIGHT / GONCALVES2021_MASS_HEIGHT
    refs.append((GONCALVES2021[1] * k, GONCALVES2021[2] * k))
    for a, m, (t, sd) in zip(angles, model_nm, refs, strict=True):
        assert abs(m - t) <= 2 * sd, (
            body,
            a,
            round(float(m), 1),
            round(t, 1),
            round(sd, 1),
        )


@pytest.mark.biomech_refs(
    "joint_strength/chen2025_moments/chen2025_joint_moments_long.csv"
)
def test_angle_curves_agree() -> None:
    """The bounding curves exist and agree on the trend (every ratio > 1 in adduction)."""
    up = _measured_ratios(10.0)
    down = _measured_ratios(-20.0)
    assert len({c.split(":")[2] for c in up}) >= 3, up
    assert min(up.values()) > 1.0, up
    assert max(down.values()) < 1.0, down


@pytest.mark.biomech_refs(
    "joint_strength/chen2025_moments/chen2025_joint_moments_long.csv"
)
@pytest.mark.parametrize("body", _cases(dict.fromkeys(BODIES, NO_RISE_INTO_ADDUCTION)))
def test_abduction_torque_rises_into_adduction(body: str) -> None:
    ref = _measured_ratios(10.0)
    r = _ratio(body, -10.0, 0.0)
    lo, hi = min(ref.values()), max(ref.values())
    assert lo - RATIO_TOL <= r <= hi + RATIO_TOL, (
        body,
        round(r, 3),
        round(lo, 3),
        round(hi, 3),
    )


@pytest.mark.biomech_refs(
    "joint_strength/chen2025_moments/chen2025_joint_moments_long.csv"
)
@pytest.mark.parametrize("body", _cases(dict.fromkeys(BODIES, NO_FALL_INTO_ABDUCTION)))
def test_abduction_torque_falls_into_abduction(body: str) -> None:
    ref = list(_measured_ratios(-20.0).values())
    lo, hi = min(ref), max(ref)
    r = _ratio(body, 20.0, 0.0)
    rw = _ratio(body, 20.0, 4.2)
    assert lo - RATIO_TOL <= r <= hi + RATIO_TOL, (
        body,
        round(r, 3),
        round(lo, 3),
        round(hi, 3),
    )
    assert abs(rw - WELSH2020_ABDUCTION_RATIO) <= RATIO_TOL, (body, round(rw, 3))


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize("body", BODIES)
def test_tfl_abduction_arm_within_cadaver_range(body: str) -> None:
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    curves = [
        c
        for c in mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV)
        if c.reference.startswith("Eng")
        and c.muscle == "Tensor fasciae latae"
        and c.primary_dof == "Hip abduction(-)/adduction(+)"
    ]
    assert len(curves) == 2, [(c.dataset, c.curve) for c in curves]
    grid = curves[0].primary_deg
    lo = np.min([np.interp(grid, c.primary_deg, c.value_mm) for c in curves], 0)
    hi = np.max([np.interp(grid, c.primary_deg, c.value_mm) for c in curves], 0)
    probe = mar.MomentArmProbe(_model(body))
    r = probe.moment_arms(("tfl",), "Hip abduction(-)/adduction(+)", grid)[:, 0]
    ok = (r >= lo - ARM_TOL_MM) & (r <= hi + ARM_TOL_MM)
    assert ok.all(), (
        body,
        grid.tolist(),
        r.round(1).tolist(),
        lo.tolist(),
        hi.tolist(),
    )
