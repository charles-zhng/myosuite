"""Knee extension strength by true knee angle and patellar flexion against measurements.

Sources:

* Isometric maximal voluntary knee extension of seated men at the knee angle measured during the
  effort (0 deg = straight), net torque over body mass, by study [N m at deg]. "Fig" values are
  read off the figure (reading error 1 N m):

  - Lanza et al. 2017 (Exp Physiol 102:962, Fig 2; 16 men, 73 (5) kg, hip 65 deg, video): 124 (33),
    251 (31), 269 (34), 215 (38) at 25, 50, 80, 106.
  - Lanza et al. 2019 (Eur J Appl Physiol 119:1849, Fig 2a; 28 men, 74 (7) kg, hip 65 deg, video):
    161 (31), 240 (43), 282 (48), 239 (43), 208 (39) at 33, 50, 62, 78, 91 (angles measured in the
    same chair, Lanza et al. 2019, doi 10.1007/s00421-019-04229-z).
  - Kooistra et al. 2007 (doi 10.1007/s00421-007-0425-8, Table 1; 7 men, 69-83 kg, hip 70 deg,
    goniometer on the contracting leg): 186 (37), 278 (45), 190 (20) at 30, 60, 90.
  - Bakenecker et al. 2020 (doi 10.1007/s00421-020-04488-1, Table 1; 11 men, 80.8 (8.5) kg, hip
    100 deg, inertial sensors): 291 (69), 268 (73) at 39.8, 69.3.
  - Tsaopoulos et al. 2011 (J Appl Physiol 111:68, Fig 6; 6 men, 72.3 (4.7) kg, X-ray video):
    132 (32), 177 (14) at 8.2, 73.6.

  Interpolated within each study and pooled by size, the limits are the mean +- 2 SD of people
  (within and between studies; the SD of a ratio takes a torque-mass correlation of 0.5). At least
  two laboratories agree at 30-90 deg, which gate; 10 and 100 deg rest on one study and are
  reported.
* Patellar flexion relative to the femur grows linearly with knee flexion at 0.66 x the knee angle
  in vivo (Hamai et al. 2013, Int Orthop 37:1477, lateral radiographs of 9 men in a weight-bearing
  lunge, R^2 = 0.992) and 0.7 x in 8 cadaver knees flexed against quadriceps tension (Amis,
  Senavongse & Bull 2006, J Orthop Res 24:2201; abstract). Two independent measurements agree, so
  the slope gates within :data:`PATELLAR_FLEXION_RATIO`.

The model torque is the active torque of every knee extensor at full activation (passive force
removed, as the studies zeroed the resting torque), with the protocol of the strength fits
(``cmaes_calibration_refs.normative_protocol``), pelvis and trunk neutral. People reached some 80 %
activation near extension and 95 % at 80 deg (Lanza 2017), so a fully active model may exceed the
voluntary means; the means over the measured activation are reported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

KNEE_EXTENSION_LIMITS = {
    30: (1.18, 3.16),
    40: (1.54, 4.17),
    50: (2.27, 4.42),
    60: (2.46, 4.75),
    70: (2.00, 4.80),
    80: (2.09, 4.50),
    90: (1.73, 4.21),
}
"""True knee flexion [deg] -> mean +- 2 SD of men [N m/kg]."""
STUDY_MEANS = {
    30: (2.05, 2.45),
    40: (2.62, 3.60),
    50: (3.25, 3.50),
    60: (3.40, 3.72),
    70: (2.45, 3.60),
    80: (2.88, 3.68),
    90: (2.49, 3.40),
}
"""Lowest and highest mean of a study [N m/kg]; reported, never judged."""
FULL_ACTIVATION_MEANS = {
    30: 2.53,
    40: 3.25,
    50: 3.96,
    60: 4.00,
    70: 3.79,
    80: 3.59,
    90: 3.27,
}
"""Mean torque over measured voluntary activation [N m/kg] (Lanza 2017 and Kooistra 2007, 23 men)."""
ONE_STUDY_LIMITS = {10: (1.02, 2.61), 100: (2.25, 3.99)}
"""Angles only one study covers: mean +- 2 SD [N m/kg]."""
PEAK_LIMITS = (2.65, 4.81)
"""Peak torque at any angle, 103 men of four laboratories, mean +- 2 SD [N m/kg]."""
PEAK_GRID_DEG = np.arange(0.0, 121.0, 5.0)
HIP_FLEXION_DEG = 65.0
"""Setting of 44 of the 62 men behind the seven angles."""
HIP_SENSITIVITY_DEG = 100.0
"""Setting of Bakenecker 2020; reported."""
PATELLAR_FLEXION_RATIO = (0.61, 0.75)
"""Hamai 2013 (0.66) and Amis 2006 (0.7), each +/- 0.05."""
PATELLAR_FIT_DEG = (0.0, 100.0)
"""Knee range of the slope fit: Amis report the ratio up to 100 deg."""

DEFECTS: dict[tuple[str, int], str] = {
    (
        "default",
        60,
    ): "g160: 2.11 N m/kg against 2.46-4.75; quadriceps force 5.1 kN at 60 deg",
    (
        "default",
        70,
    ): "g160: 1.73 N m/kg against 2.00-4.80; from 60 to 90 deg the mean quadriceps arm falls 40 %, the force 14 %",
    (
        "default",
        80,
    ): "g160: 1.35 N m/kg against 2.09-4.50; from 60 to 90 deg the mean quadriceps arm falls 40 %, the force 14 %",
    (
        "default",
        90,
    ): "g160: 1.08 N m/kg against 1.73-4.21; from 60 to 90 deg the mean quadriceps arm falls 40 %, the force 14 %",
    ("strain", 60): "g160: 2.18 N m/kg against 2.46-4.75",
    ("strain", 70): "g160: 1.90 N m/kg against 2.00-4.80",
    ("strain", 80): "g160: 1.54 N m/kg against 2.09-4.50",
    ("strain", 90): "g160: 1.26 N m/kg against 1.73-4.21",
    ("path", 60): "g160: 2.11 N m/kg against 2.46-4.75",
    ("path", 70): "g160: 1.73 N m/kg against 2.00-4.80",
    ("path", 80): "g160: 1.43 N m/kg against 2.09-4.50",
    ("path", 90): "g160: 1.24 N m/kg against 1.73-4.21",
    ("both", 60): "g160: 2.18 N m/kg against 2.46-4.75",
    ("both", 70): "g160: 1.90 N m/kg against 2.00-4.80",
    ("both", 80): "g160: 1.65 N m/kg against 2.09-4.50",
    ("both", 90): "g160: 1.47 N m/kg against 1.73-4.21",
}
"""(body, knee angle) outside the limit -> measured and reference number."""

BODIES: dict[str, dict[str, bool]] = {
    "default": {},
    "strain": {"fix_vasti_tendon_strain": True},
    "path": {"fix_quadriceps_tendon_path": True},
    "both": {"fix_vasti_tendon_strain": True, "fix_quadriceps_tendon_path": True},
}
"""The default body and it with the opt-in quadriceps tendon options."""


@cache
def _model(body: str = "default"):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = FullbodyV2SpecConfig(**BODIES[body])
    return em.compile_spec(build_fullbody_v2_spec(cfg))


def knee_extension_torque(
    model,  # noqa: ANN001
    angles_deg: np.ndarray,
    hip_deg: float = HIP_FLEXION_DEG,
) -> np.ndarray:
    """Active knee extension torque [N m] at full quadriceps activation."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration as cc  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: PLC0415

    targets = [
        refs.StrengthTarget("knee_extension", float(a), 1.0, {"hip_flexion": hip_deg})
        for a in angles_deg
    ]
    protocol, ratios = refs.normative_protocol(model, targets)
    contrib = ca.torque_contributions(cc.probe_protocol(model, protocol))
    return np.array(
        [
            s.direction * c.sum() / r
            for s, c, r in zip(protocol.samples, contrib, ratios, strict=True)
        ]
    )


def _per_kg(
    body: str, angles_deg: Sequence[float], hip_deg: float = HIP_FLEXION_DEG
) -> np.ndarray:
    model = _model(body)
    torque = knee_extension_torque(model, np.asarray(angles_deg, float), hip_deg)
    return torque / model.body_mass.sum()


def _cases(bodies: Sequence[str]) -> list:
    return [
        pytest.param(
            body,
            angle,
            id=f"{body}-{angle}",
            marks=pytest.mark.xfail(strict=True, reason=DEFECTS[(body, angle)])
            if (body, angle) in DEFECTS
            else (),
        )
        for body in bodies
        for angle in KNEE_EXTENSION_LIMITS
    ]


def _check(body: str, angle: int) -> None:
    lo, hi = KNEE_EXTENSION_LIMITS[angle]
    per_kg = float(_per_kg(body, [angle])[0])
    assert lo <= per_kg <= hi, (body, angle, round(per_kg, 2), (lo, hi))


@pytest.mark.parametrize(("body", "angle"), _cases(["default"]))
def test_knee_extension_strength_at_the_measured_angle(body: str, angle: int) -> None:
    _check(body, angle)


@pytest.mark.parametrize(("body", "angle"), _cases(["strain", "path", "both"]))
def test_knee_extension_strength_with_the_tendon_options(body: str, angle: int) -> None:
    """The same limits with the opt-in quadriceps tendon options on."""
    _check(body, angle)


@pytest.mark.parametrize("angle", list(KNEE_EXTENSION_LIMITS))
def test_knee_extension_against_the_study_means_is_reported(
    angle: int, record_property: pytest.RecordProperty
) -> None:
    """Position in the range of the study means, the means at full activation and the
    torque at the other hip angle. Judges nothing."""
    per_kg = float(_per_kg("default", [angle])[0])
    lo, hi = STUDY_MEANS[angle]
    record_property("n_m_per_kg", per_kg)
    record_property("lowest_study_mean", lo)
    record_property("highest_study_mean", hi)
    record_property("mean_at_full_activation", FULL_ACTIVATION_MEANS[angle])
    record_property(
        "n_m_per_kg_hip_100", float(_per_kg("default", [angle], HIP_SENSITIVITY_DEG)[0])
    )
    assert per_kg > 0


@pytest.mark.parametrize("case", ["10", "100", "peak"])
def test_knee_extension_outside_the_gating_angles_is_reported(
    case: str, record_property: pytest.RecordProperty
) -> None:
    """Angles of one study and the peak at any angle. Judges nothing."""
    grid = PEAK_GRID_DEG if case == "peak" else [int(case)]
    lo, hi = PEAK_LIMITS if case == "peak" else ONE_STUDY_LIMITS[int(case)]
    per_kg = float(_per_kg("default", grid).max())
    record_property("n_m_per_kg", per_kg)
    record_property("lower_limit", lo)
    record_property("upper_limit", hi)
    assert per_kg > 0


def test_angles_of_the_effort_follow_the_measurements() -> None:
    """X-ray (Tsaopoulos 2011, Table 1, mean +- SD): 73.6 +- 7.5 deg with the dynamometer
    at 90 deg and 8.2 +- 3.5 deg at 20 deg; seated pelvic tilt between the two studies."""
    from myosuite.biomechanics import dynamometer_posture as dp  # noqa: PLC0415

    assert abs(dp.knee_angle_in_effort(90.0) - 73.6) <= 7.5
    assert abs(dp.knee_angle_in_effort(20.0) - 8.2) <= 3.5
    assert dp.knee_angle_in_effort(5.0) == 0.0
    assert 90.0 - 18.3 <= dp.seated_hip_flexion(90.0) <= 90.0 - 16.6


@pytest.mark.xfail(
    strict=True,
    reason="g114: patellar flexion grows 0.886 deg per deg of knee flexion over 0-100 deg "
    "(Rajagopal 2016's patellofemoral splines; 0.47 at 30 deg, 0.80 at 90 deg) against 0.66 in vivo "
    "(Hamai 2013) and 0.7 in cadavers (Amis 2006); not fixed: with the measured slope, a constant "
    "patellar tendon and the patella on the femur the quadriceps arm at 80-90 deg stays at 17-21 mm",
)
def test_patellar_flexion_follows_the_measured_ratio() -> None:
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    model = _model()
    probe = fp.KinematicProbe(model)
    knee = model.jnt_qposadr[model.joint("knee_angle_r").id]
    patella = model.jnt_qposadr[model.joint("knee_angle_beta_rotation1_r").id]
    deg = np.arange(PATELLAR_FIT_DEG[0], PATELLAR_FIT_DEG[1] + 1e-9, 5.0)
    flex = []
    for a in deg:
        q = probe.default_qpos()
        q[knee] = math.radians(a)
        probe.set(q)
        flex.append(-math.degrees(probe.data.qpos[patella]))
    slope = float(np.polyfit(deg, flex, 1)[0])
    lo, hi = PATELLAR_FLEXION_RATIO
    assert lo <= slope <= hi, round(slope, 3)
