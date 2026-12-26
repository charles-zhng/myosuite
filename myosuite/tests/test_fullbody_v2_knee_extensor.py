"""Knee extension strength by angle band and patellar flexion of the default body against measurements.

Sources:

* Šarabon, Kozinc & Perman 2021 (Front Physiol 12:767941, CC BY), Table 1: random-effects pooled
  isometric knee extension torque of adult (18-65 years) non-athlete men, normalised to body mass,
  in three knee-flexion bands: extended 10-45 deg, 1.79 N m/kg (95 % CI 1.34-2.23; 10 studies,
  286 participants), mid-range 50-70 deg, 3.19 (2.92-3.45; 15 studies, 937), flexed 80-110 deg,
  2.78 (2.50-3.06; 27 studies, 3718). 93.6 % of the pooled studies sat the subject at 90 deg hip
  flexion, so the test posture is hip 90 deg; the review does not state gravity correction. A
  large-sample norm, so it gates: the model's mean active torque over the band's angles, over its
  mass, must lie in the pooled mean's 95 % CI.
* Patellar flexion relative to the femur grows linearly with knee flexion at 0.66 x the knee angle
  in vivo (Hamai et al. 2013, Int Orthop 37:1477, lateral radiographs of 9 men in a weight-bearing
  lunge, R^2 = 0.992) and 0.7 x in 8 cadaver knees flexed against quadriceps tension (Amis,
  Senavongse & Bull 2006, J Orthop Res 24:2201; abstract). Two independent measurements agree, so
  the slope gates within :data:`PATELLAR_FLEXION_RATIO`.

The model torque is the active torque of every knee extensor at full activation (passive force
removed), with the protocol of the strength fits (``cmaes_calibration_refs.normative_protocol``).
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SARABON_MEN_EXTENSION = {
    "extended": ((10.0, 45.0), 1.79, (1.34, 2.23)),
    "mid_range": ((50.0, 70.0), 3.19, (2.92, 3.45)),
    "flexed": ((80.0, 110.0), 2.78, (2.50, 3.06)),
}
"""Band -> knee-flexion range [deg], pooled mean and 95 % CI [N m/kg] (Šarabon 2021, Table 1)."""
HIP_FLEXION_DEG = 90.0
BAND_STEP_DEG = 5.0
PATELLAR_FLEXION_RATIO = (0.61, 0.75)
"""Hamai 2013 (0.66) and Amis 2006 (0.7), each +/- 0.05."""
PATELLAR_FIT_DEG = (0.0, 100.0)
"""Knee range of the slope fit: Amis report the ratio up to 100 deg."""

BAND_DEFECTS = {
    "extended": "g114: 2.29 N m/kg against 1.79 (1.34-2.23): too strong near extension; the vasti "
    "work at fl 0.80-1.02 with 39-45 mm arms at hip 90 deg",
    "mid_range": "g114: 1.90 N m/kg against 3.19 (2.92-3.45): the quadriceps excursion arm falls "
    "from 36-43 mm at 50 deg to 28-35 mm at 70 deg and the vasti pass onto the descending limb "
    "(fl 1.08-1.21 at full activation)",
    "flexed": "g114: 1.00 N m/kg against 2.78 (2.50-3.06): the quadriceps excursion arm is 18.5-23.3 "
    "mm at 90 deg (Rajagopal 2016's patella mechanism; whole-tendon excursion studies 26.3-27.8 mm), "
    "the vasti sit at fl 1.25-1.30 and rectus femoris at fl 0.58 at full activation",
}

BODIES: dict[str, dict[str, bool]] = {
    "default": {},
    "strain": {"fix_vasti_tendon_strain": True},
    "both": {"fix_vasti_tendon_strain": True, "fix_quadriceps_tendon_path": True},
}
"""The default body and it with the opt-in quadriceps tendon options. The path option acts
from 75 deg of knee flexion only, so alone it leaves the extended band at the default's value."""
OPTION_DEFECTS = {
    ("strain", "mid_range"): "g156: 1.95 N m/kg against 3.19 (2.92-3.45); default 1.90",
    ("strain", "flexed"): "g156: 1.18 N m/kg against 2.78 (2.50-3.06); default 1.00",
    ("both", "mid_range"): "g156: 1.95 N m/kg against 3.19 (2.92-3.45); default 1.90",
    ("both", "flexed"): "g156: 1.37 N m/kg against 2.78 (2.50-3.06); default 1.00",
}
"""Bands that still fail with an option on."""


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


@pytest.mark.parametrize(
    "band",
    [
        pytest.param(b, marks=pytest.mark.xfail(strict=True, reason=BAND_DEFECTS[b]))
        if b in BAND_DEFECTS
        else b
        for b in SARABON_MEN_EXTENSION
    ],
)
def test_knee_extension_strength_within_the_pooled_norm(band: str) -> None:
    model = _model()
    (lo_deg, hi_deg), _, (lo, hi) = SARABON_MEN_EXTENSION[band]
    angles = np.arange(lo_deg, hi_deg + 1e-9, BAND_STEP_DEG)
    per_kg = float(knee_extension_torque(model, angles).mean() / model.body_mass.sum())
    assert lo <= per_kg <= hi, (band, round(per_kg, 2), (lo, hi))


@pytest.mark.parametrize(
    ("body", "band"),
    [
        pytest.param(
            body,
            band,
            id=f"{body}-{band}",
            marks=pytest.mark.xfail(strict=True, reason=OPTION_DEFECTS[(body, band)])
            if (body, band) in OPTION_DEFECTS
            else (),
        )
        for body in BODIES
        if body != "default"
        for band in SARABON_MEN_EXTENSION
    ],
)
def test_knee_extension_strength_with_the_tendon_options(body: str, band: str) -> None:
    """The same norm and limits with the opt-in quadriceps tendon options on."""
    model = _model(body)
    (lo_deg, hi_deg), _, (lo, hi) = SARABON_MEN_EXTENSION[band]
    angles = np.arange(lo_deg, hi_deg + 1e-9, BAND_STEP_DEG)
    per_kg = float(knee_extension_torque(model, angles).mean() / model.body_mass.sum())
    print(f"{body} {band}: {per_kg:.2f} N m/kg, 95 % CI {(lo, hi)}")
    assert lo <= per_kg <= hi, (body, band, round(per_kg, 2), (lo, hi))


@pytest.mark.parametrize("band", list(SARABON_MEN_EXTENSION))
def test_strength_at_the_angles_of_the_effort_is_reported(
    band: str, record_property: pytest.RecordProperty
) -> None:
    """The same bands at the knee and hip angles people reach in the test
    (:mod:`~myosuite.biomechanics.dynamometer_posture`). Reported next to the norm; the
    comparison passes nothing."""
    from myosuite.biomechanics import dynamometer_posture as dp  # noqa: PLC0415

    model = _model()
    (lo_deg, hi_deg), mean, _ = SARABON_MEN_EXTENSION[band]
    angles = [
        dp.knee_angle_in_effort(a)
        for a in np.arange(lo_deg, hi_deg + 1e-9, BAND_STEP_DEG)
    ]
    torque = knee_extension_torque(
        model, np.array(angles), dp.seated_hip_flexion(HIP_FLEXION_DEG)
    )
    per_kg = float(torque.mean() / model.body_mass.sum())
    record_property("n_m_per_kg", per_kg)
    print(f"{band}: {per_kg:.2f} N m/kg at the angles of the effort, norm {mean}")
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
