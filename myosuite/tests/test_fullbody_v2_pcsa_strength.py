"""Measured-PCSA strength variant ``ref_male_pcsa``: peak force = specific tension x PCSA.

The variant (:mod:`myosuite.core.fullbody_v2.muscle_pcsa`,
:func:`~myosuite.core.fullbody_v2.strength_variants.pcsa_strength_factors`) has one
fitted specific tension per region and no group multipliers or shifts. Joint strength
is an outcome: each isometric norm the strength fits use is checked on the default body
(the fitted geometry, ``calibration_audit.new_geometry_config``, with the later fixes) within ``exp(+-0.4)`` of the norm
(2 x the 0.2 log-SD between-study spread of mean strength the audit assumes); the
directions outside it are strict xfails with the model value, the norm and the
most likely measured cause. Harbo 2012's norms, whose test angles the source does not
state, are reported and pass nothing (:data:`REPORTED_ONLY`).
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

VARIANT = "ref_male_pcsa"
RATIO_BAND = (math.exp(-0.4), math.exp(0.4))


@cache
def _model(cal: str | None):  # noqa: ANN202
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(ca.new_geometry_config(cal)))


def _peak_forces(model) -> tuple[list[str], np.ndarray, np.ndarray]:  # noqa: ANN001
    """Names, peak forces [N] and optimal fibre lengths [m] of every muscle."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    elastic = em.elastic_actuator_mask(model)
    names, f0, l0 = [], [], []
    for a in fp.muscle_actuators(model):
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            f, lo = float(p.f_max[0]), float(p.l_opt[0])
        else:
            r0, r1 = model.actuator_lengthrange[a]
            g = model.actuator_gainprm[a]
            f, lo = fp.peak_isometric_force(model, a), float((r1 - r0) / (g[1] - g[0]))
        names.append(model.actuator(a).name)
        f0.append(f)
        l0.append(lo)
    return names, np.array(f0), np.array(l0)


def _sigma() -> dict[str, float]:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    return sv.load_strength_variants()["variants"][VARIANT]["pcsa_specific_tension"]


def test_record_is_built_on_the_new_geometry() -> None:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"][VARIANT]
    assert sv.is_pcsa_record(rec)
    toggles = ca.new_geometry_toggles()
    fitted = rec["base_config"]["toggles"]
    later = {t: on for t, on in toggles.items() if t not in fitted}
    assert not any(later.values()), later  # options added after the fit are off
    assert fitted == {t: on for t, on in toggles.items() if t in fitted}
    assert set(rec["pcsa_specific_tension"]) == {"leg", "arm", "trunk"}
    for key in ("group_multipliers", "slack_shifts", "passive_strain_shifts"):
        assert key not in rec
    cfg = sv.strength_variant(VARIANT)
    assert dataclasses.replace(cfg, strength_factors=None) == ca.new_geometry_config(
        None
    )


def test_every_muscle_has_a_measured_cross_section() -> None:
    """All 390 muscles of the new geometry are covered; 10 (gluteus minimus 1-3, TFL,
    piriformis, both sides) take the source model's fibre length."""
    from myosuite.core.fullbody_v2.muscle_pcsa import FLAGGED, measured_pcsa  # noqa: PLC0415

    names, f0, l0 = _peak_forces(_model(None))
    pcsa, region = measured_pcsa(names, f0, l0)
    assert len(names) == 390
    assert all(region) and np.all(pcsa > 0)
    flagged = [n for n in names if n.removesuffix("_r").removesuffix("_l") in FLAGGED]
    assert len(flagged) == 10


def test_peak_force_is_sigma_times_pcsa_on_both_sides() -> None:
    from myosuite.core.fullbody_v2.muscle_pcsa import measured_pcsa  # noqa: PLC0415

    names, f0, _ = _peak_forces(_model(VARIANT))
    _, f_none, l_none = _peak_forces(_model(None))
    pcsa, region = measured_pcsa(names, f_none, l_none)
    sigma = _sigma()
    want = np.array([sigma[r] * p for r, p in zip(region, pcsa, strict=True)])
    np.testing.assert_allclose(f0, want, rtol=1e-6)
    for i, n in enumerate(names):
        if n.endswith("_r"):
            assert f0[i] == pytest.approx(f0[names.index(n[:-2] + "_l")], rel=1e-9), n


def test_unmeasured_muscles_keep_their_force_on_other_options() -> None:
    """On a rigid-tendon body with the neck, the neck muscles (no PCSA table) keep their
    force and the measured ones follow the table."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415
    from myosuite.core.fullbody_v2.muscle_pcsa import measured_pcsa  # noqa: PLC0415

    base = FullbodyV2SpecConfig.rigid(enable_neck=True)
    names, f_base, l_base = _peak_forces(build_fullbody_v2_spec(base).compile())
    cal = dataclasses.replace(base, strength_calibration=VARIANT)
    names_cal, f_cal, _ = _peak_forces(build_fullbody_v2_spec(cal).compile())
    assert names == names_cal
    pcsa, region = measured_pcsa(names, f_base, l_base)
    neck = [i for i, n in enumerate(names) if sv.strength_group(n)[0] == "neck"]
    assert neck and not any(region[i] for i in neck)
    np.testing.assert_allclose(f_cal[neck], f_base[neck], rtol=1e-9)
    sigma = _sigma()
    for n in ("soleus_r", "glmax2_l", "DELT1", "rect_abd_r"):
        i = names.index(n)
        assert f_cal[i] == pytest.approx(sigma[region[i]] * pcsa[i], rel=1e-6), n


def test_subject_strength_scale_multiplies_the_cross_sections() -> None:
    """A subject body's ``strength_scale`` (mass over 84.3 kg: PCSA follows mass) applies
    after the variant."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = dataclasses.replace(
        ca.new_geometry_config(VARIANT), total_mass=70.0, strength_scale=70.0 / 84.3
    )
    names, f0, _ = _peak_forces(em.compile_spec(build_fullbody_v2_spec(cfg)))
    ref_names, ref, _ = _peak_forces(_model(VARIANT))
    assert names == ref_names
    np.testing.assert_allclose(f0, ref * 70.0 / 84.3, rtol=1e-6)


# ------------------------------------------------------------------ joint outcome

_G = "g128 (default body, ref_male_pcsa refitted 2026-12-16; median model / norm, band 0.67-1.49): "
OUTSIDE_NORM = {
    "ankle_plantarflexion|fit": _G
    + "1.85 over 9 Anderson 2007 targets (133 Nm at 21 deg, "
    "hip 80 / knee 50 deg; model 173 Nm: soleus 82 Nm at fl 0.74, gastrocnemii 78 Nm). "
    "Most likely cause: one leg specific tension (28.4 N/cm2) where in-vivo plantarflexor "
    "values are lower (Persad 2024: plantarflexors median 10.4, upper leg 29.0 N/cm2)",
    "ankle_inversion|fit": _G + "1.76 against Alfuth 2016 (22.8 Nm; model 40.1 Nm: "
    "tibialis posterior 13.3, soleus 8.7 on a 3.7 mm arm, FHL 5.7 Nm). Most likely cause: lower-leg "
    "specific tension, as plantarflexion (Persad 2024 lower leg 11.2 N/cm2)",
    "elbow_extension|fit": _G + "0.653 against Holzbaur 2007 (59.8 Nm at 90 deg; model "
    "39.0 Nm). Moment arm and operating length: triceps arm 16.2 mm, long head at fl 0.58 "
    "(g73 audit)",
    "elbow_flexion|heldout": _G + "3.30 over 4 Chen 2026 targets. Norms "
    "disagree: the fit norm (Holzbaur 2007, 78.5 Nm at 90 deg) gives "
    "1.43; the arm specific tension (69.75 N/cm2) is raised by the weak shoulder and triceps",
    "hip_adduction|heldout": _G
    + "1.79 against Goncalves 2021 (108.5 Nm; model 194.5 Nm) "
    "while the fit norm (Welsh 2020) gives 0.79 on the same muscles: the norms conflict "
    "by 2.3x",
    "hip_external_rotation|fit": _G
    + "0.35 against Goncalves 2021 (60.3 Nm at 90 deg hip "
    "flexion; model 20.9 Nm). Missing muscle and operating length: quadratus femoris is "
    "not modelled (deep_hip_rotators), gluteus maximus III sits at fl 0.40 with a 7.7 mm "
    "rotation arm, obturator externus gives 4.0 Nm, adductor magnus 6.1 Nm",
    "wrist_extension|heldout": _G + "1.56 over 13 Delp 1996 targets while the fit norm "
    "(Holzbaur 2007, 13.8 Nm) gives 0.81: the norms conflict",
    "wrist_flexion|heldout": _G + "1.87 over 13 Delp 1996 targets while the "
    "fit norm (Holzbaur 2007) gives 0.85: the norms conflict",
    "wrist_radial_deviation|fit": _G + "1.75 over 3 Delp 1996 targets (median norm "
    "7.5 Nm, model 13.2 Nm; g95: ECRL 8.6 Nm on a 23.6 mm arm). The shared arm specific "
    "tension (69.75 N/cm2) "
    "is set by the shoulder and elbow targets; no measured wrist-only value read",
}
"""Joint directions (``action|role``) whose median model / norm is outside the band."""

REPORTED_SOURCE = "harbo2012"
REPORTED_ONLY = {
    "ankle_dorsiflexion": "ankle 0, knee 30, hip 90 deg",
    "elbow_flexion": "elbow 90 deg, forearm neutral",
    "hip_flexion": "hip and knee 90 deg",
    "knee_extension": "knee and hip 90 deg",
    "shoulder_abduction": "shoulder 0, elbow 90 deg",
    "wrist_flexion": "wrist 0, elbow 90 deg",
}
"""Actions Harbo 2012 tested at "neutral joint positions" without an angle -> the posture
we assume. Reported without a pass mark and left out of every norm above and below; Sarabon
2021, whose angles are stated, judges knee extension (``test_fullbody_v2_knee_extensor``)."""

INSIDE_NORM: tuple[str, ...] = (
    "ankle_dorsiflexion|fit",
    "ankle_eversion|fit",
    "elbow_flexion|fit",
    "hip_abduction|fit",
    "hip_abduction|heldout",
    "hip_adduction|fit",
    "hip_extension|fit",
    "hip_flexion|fit",
    "hip_internal_rotation|fit",
    "knee_extension|fit",
    "knee_flexion|fit",
    "shoulder_abduction|fit",
    "shoulder_adduction|fit",
    "shoulder_flexion|fit",
    "trunk_axial_rotation|fit",
    "trunk_extension|fit",
    "trunk_extension|heldout",
    "trunk_flexion|fit",
    "trunk_flexion|heldout",
    "trunk_lateral_bending|fit",
    "trunk_lateral_bending|heldout",
    "wrist_extension|fit",
    "wrist_flexion|fit",
    "wrist_ulnar_deviation|fit",
)


@cache
def _joint_rows() -> list[dict]:
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    scripts = Path(__file__).resolve().parents[2] / "scripts" / "fullbody_v2"
    sys.path.insert(0, str(scripts))
    import calibration_audit as cas  # noqa: PLC0415
    import make_strength_variants as msv  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    items = [
        i
        for i in msv.items_for(msv.PERSONS["ref_male"])
        if i.target.velocity_deg_s == 0
    ]
    model = em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    rows, *_ = cas.per_target_ratios(model, items)
    return rows


def _median_ratio(action: str, role: str, *, reported: bool = False) -> float:
    ratios = [
        r["ratio"]
        for r in _joint_rows()
        if r["action"] == action
        and r["role"] == role
        and r["target_nm"] > 0
        and (r["source"] == REPORTED_SOURCE) == reported
    ]
    assert ratios
    return float(np.median(ratios))


def _directions() -> list[str]:
    return sorted(OUTSIDE_NORM) + sorted(INSIDE_NORM)


@pytest.mark.biomech_refs("joint_strength", "manifest.json")
@pytest.mark.parametrize(
    "direction",
    [
        pytest.param(
            d,
            marks=pytest.mark.xfail(strict=True, reason=OUTSIDE_NORM[d])
            if d in OUTSIDE_NORM
            else (),
            id=d,
        )
        for d in _directions()
    ],
)
def test_joint_strength_within_norm(direction: str) -> None:
    med = _median_ratio(*direction.split("|"))
    assert RATIO_BAND[0] <= med <= RATIO_BAND[1], (direction, round(med, 2))


@pytest.mark.biomech_refs("joint_strength", "manifest.json")
@pytest.mark.parametrize("action", sorted(REPORTED_ONLY))
def test_norms_without_a_stated_angle_are_reported(
    action: str, record_property: pytest.RecordProperty
) -> None:
    """Records model / norm; the ratio itself is not judged."""
    ratio = _median_ratio(action, "heldout", reported=True)
    record_property("model_over_norm", ratio)
    print(f"{action}: model / norm {ratio:.2f}, assumed {REPORTED_ONLY[action]}")
    assert ratio > 0
