"""Strength-calibrated v2 bodies against measured muscle anatomy (gating references only).

Every shipped strength variant is checked, with the uncalibrated bodies it was fitted on
as controls (``ref_male_calf_elastic`` through ``default``, the default body: the same muscles with
the toe fixes). ``new_*`` are the new geometry
(:func:`~myosuite.biomechanics.calibration_audit.new_geometry_config`) without strength
calibration, with ``ref_male_calf_elastic`` and with the measured-PCSA ``ref_male_pcsa``. References, samples and grading are in
:mod:`myosuite.biomechanics.calibration_audit`, :mod:`~myosuite.biomechanics.upper_limb_refs`
and :mod:`~myosuite.biomechanics.trunk_neck_refs`; ``scripts/fullbody_v2/calibration_audit.py``
reports the informational comparisons (implied leg specific tension, fibre operating length
at Ward's cadaver posture, tendon strain) and the joint-level traces.

* Volume share: a muscle's share of its region's summed ``F0 L0`` (volume at one specific
  tension) within 2 SD of either MRI study. Leg: Riem 2026 and Handsfield 2014 (as reprinted
  by Riem), 29 mapped muscles; arm: Holzbaur 2007b and Riem 2026, 20 groups.
* Trunk specific tension: summed ``F0`` over each published PCSA within 15-100 N/cm2 (the
  calibration's own band) for at least one source, where two cadaver or CT sources agree
  (rectus abdominis, lumbar psoas, erector spinae).

Known failures are strict xfails carrying the measured numbers.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = (
    "v2_rigid",
    "v2_elastic",
    "native_rigid",
    "ref_male_rigid",
    "ref_male_elastic",
    "AB06_rigid",
    "AB06_elastic",
    "AB07_rigid",
    "AB07_elastic",
    "ref_male_native_rigid",
    "ref_male_wide_rigid",
    "ref_male_wide_elastic",
    "default",
    "new_none",
    "new_calf",
    "new_pcsa",
)
TRUNK_GROUPS = ("rectus_abdominis", "psoas", "erector_spinae")

LEG_VOLUME_FAILS = {
    "v2_rigid": "7 of 29 outside both MRI studies (% of leg F0 L0): adductor magnus 6.26, vastus lateralis 17.39, vastus medialis 4.44, vastus intermedius 5.77, rectus femoris 7.15, semimembranosus 5.14, soleus 4.44",
    "native_rigid": "7 of 29 outside both MRI studies (% of leg F0 L0): adductor magnus 6.26, vastus lateralis 17.39, vastus medialis 4.44, vastus intermedius 5.77, rectus femoris 7.15, semimembranosus 5.14, soleus 4.44",
    "ref_male_rigid": "20 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 7.54, adductor magnus 13.19, gluteus medius 3.09, adductor longus 3.81, gluteus minimus 0.98, adductor brevis 2.49, gracilis 2.55, piriformis 1.18, vastus lateralis 18.45, vastus medialis 4.72, vastus intermedius 6.12, rectus femoris 7.59, semitendinosus 1.58, soleus 2.50, gastrocnemius: medial head 1.78, gastrocnemius: lateral head 0.99, fibulari 0.78, tibialis posterior 0.58, flexor hallucis longus 0.42, flexor digitorum longus 0.16",
    "ref_male_elastic": "10 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 5.80, adductor magnus 16.18, adductor longus 4.66, gluteus minimus 0.72, adductor brevis 3.03, gracilis 3.01, piriformis 2.36, soleus 3.99, gastrocnemius: medial head 2.33, fibulari 1.18",
    "AB06_rigid": "20 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 8.39, adductor magnus 13.03, gluteus medius 3.12, adductor longus 3.76, gluteus minimus 0.97, adductor brevis 2.46, gracilis 2.52, piriformis 1.17, vastus lateralis 18.22, vastus medialis 4.66, vastus intermedius 6.04, rectus femoris 7.50, semitendinosus 1.57, soleus 2.54, gastrocnemius: medial head 1.81, gastrocnemius: lateral head 1.00, fibulari 0.79, tibialis posterior 0.59, flexor hallucis longus 0.43, flexor digitorum longus 0.16",
    "AB06_elastic": "11 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 6.47, adductor magnus 16.03, adductor longus 4.62, gluteus minimus 0.80, adductor brevis 3.00, gracilis 2.98, piriformis 2.34, soleus 3.95, gastrocnemius: medial head 2.30, fibulari 1.17, flexor hallucis longus 0.69",
    "AB07_rigid": "18 of 29 outside both MRI studies (% of leg F0 L0): adductor magnus 12.26, gluteus medius 3.16, adductor longus 3.54, gluteus minimus 0.91, adductor brevis 2.31, gracilis 2.37, piriformis 1.11, vastus lateralis 17.16, vastus medialis 4.39, vastus intermedius 5.69, rectus femoris 7.06, semitendinosus 1.55, soleus 3.23, gastrocnemius: medial head 2.30, gastrocnemius: lateral head 1.27, fibulari 1.01, tibialis posterior 0.75, flexor hallucis longus 0.54",
    "AB07_elastic": "8 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 8.35, adductor magnus 15.30, adductor longus 4.41, gluteus minimus 1.03, adductor brevis 2.87, gracilis 2.85, piriformis 2.24, soleus 4.35",
    "ref_male_native_rigid": "22 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 7.37, adductor magnus 13.33, gluteus medius 2.96, adductor longus 3.85, gluteus minimus 0.92, adductor brevis 2.51, gracilis 2.58, piriformis 1.18, vastus lateralis 19.46, vastus medialis 4.97, vastus intermedius 6.45, rectus femoris 8.01, biceps femoris: long head 1.92, semitendinosus 1.33, biceps femoris: short head 0.77, soleus 2.47, gastrocnemius: medial head 1.76, gastrocnemius: lateral head 0.97, fibulari 0.77, tibialis posterior 0.57, flexor hallucis longus 0.42, flexor digitorum longus 0.16",
    "ref_male_wide_rigid": "21 of 29 outside both MRI studies (% of leg F0 L0): adductor magnus 5.01, psoas major 5.68, iliacus 3.66, sartorius 3.47, adductor longus 1.45, gluteus minimus 0.53, adductor brevis 0.95, gracilis 0.97, vastus lateralis 22.16, vastus intermedius 7.35, rectus femoris 9.11, biceps femoris: long head 1.70, semitendinosus 1.18, biceps femoris: short head 0.68, soleus 2.62, gastrocnemius: medial head 1.87, gastrocnemius: lateral head 1.03, fibulari 0.82, tibialis posterior 0.61, flexor hallucis longus 0.44, flexor digitorum longus 0.17",
    "ref_male_wide_elastic": "10 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 17.10, psoas major 5.39, iliacus 3.52, sartorius 3.25, gluteus minimus 0.62, semimembranosus 2.14, biceps femoris: long head 1.81, semitendinosus 1.61, soleus 4.02, gastrocnemius: medial head 2.35",
    "default": "11 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 16.71, adductor magnus 6.31, psoas major 5.27, iliacus 3.44, sartorius 3.17, gluteus minimus 0.61, semimembranosus 2.09, biceps femoris: long head 1.76, semitendinosus 1.57, fibulari 1.16, flexor hallucis longus 0.69",
    "new_calf": "g95: ref_male_calf_elastic on the new geometry, 11 of 29 outside both MRI studies (% of leg F0 L0): gluteus maximus 16.71, adductor magnus 6.31, psoas major 5.27, iliacus 3.44, sartorius 3.17, gluteus minimus 0.61, semimembranosus 2.09, biceps femoris: long head 1.76, semitendinosus 1.57, fibulari 1.16, flexor hallucis longus 0.69",
}
"""Bodies whose leg F0 L0 shares leave both MRI studies. The rigid controls fail through
myo_sim's refitted rigid optimal fibre lengths (g22); the elastic control passes all 29."""

_CALIBRATED_ARM = "9 of 20 outside both MRI studies (% of arm F0 L0): DELT 25.16, SUPRA 3.38, INFRA+TMIN 4.64, TRI 22.12, BIC 3.46, BRA 3.41, BRD 1.61, ECU 0.15, FCR+PL 1.23"
_SUBJECT_ARM = "10 of 20 outside both MRI studies (% of arm F0 L0): DELT 25.1, SUPRA 3.38, INFRA+TMIN 4.65-4.68, TRI 22.12, BIC 3.46, BRA 3.40, BRD 1.60, ECR 1.82, ECU 0.15, FCR+PL 1.23"
ARM_VOLUME_FAILS = {
    "native_rigid": "11 of 20 outside both MRI studies (% of arm F0 L0): DELT 9.25, INFRA+TMIN 16.35, TMAJ 2.13, CORACO 3.00, TRI 10.97, BRA 3.75, BRD 1.55, PT 2.37, PQ 0.80, FCR+PL 3.64, FCU 3.50",
    "ref_male_rigid": _CALIBRATED_ARM,
    "ref_male_elastic": _CALIBRATED_ARM,
    "AB06_rigid": _SUBJECT_ARM,
    "AB06_elastic": _SUBJECT_ARM,
    "AB07_rigid": _SUBJECT_ARM,
    "AB07_elastic": _SUBJECT_ARM,
    "ref_male_native_rigid": "10 of 20 outside both MRI studies (% of arm F0 L0): DELT 14.00, SUBSCAP 10.21, CORACO 2.48, BIC 3.24, BRA 2.15, BRD 0.89, PT 2.12, PQ 0.71, ECR 3.42, FCR+PL 10.40",
    "ref_male_wide_rigid": _CALIBRATED_ARM,
    "ref_male_wide_elastic": _CALIBRATED_ARM,
    "default": _CALIBRATED_ARM,
    "new_calf": _CALIBRATED_ARM,
}
"""Bodies whose arm F0 L0 shares leave both MRI studies (the uncalibrated v2 passes all 20;
``native_rigid`` is myo_sim's unmodified arm)."""

_RA = "rectus_abdominis 532 N = 205 / 161 N/cm2 on Delp 2001 / Brown 2011"
_ES = "erector_spinae 2410 N = 208 / 152 N/cm2 on Delp 2001 / McGill 1988"
TRUNK_SIGMA_FAILS = {
    **{
        (b, g): r
        for b in (
            "ref_male_rigid",
            "ref_male_elastic",
            "ref_male_wide_rigid",
            "ref_male_wide_elastic",
            "default",
            "new_calf",
        )
        for g, r in (("rectus_abdominis", _RA), ("erector_spinae", _ES))
    },
    ("AB06_rigid", "rectus_abdominis"): "rectus_abdominis 472 N = 182 / 143 N/cm2",
    ("AB06_rigid", "erector_spinae"): "erector_spinae 2140 N = 184 / 135 N/cm2",
    ("AB06_elastic", "rectus_abdominis"): "rectus_abdominis 472 N = 182 / 143 N/cm2",
    ("AB06_elastic", "erector_spinae"): "erector_spinae 2140 N = 184 / 135 N/cm2",
    ("AB07_rigid", "rectus_abdominis"): "rectus_abdominis 350 N = 135 / 106 N/cm2",
    ("AB07_elastic", "rectus_abdominis"): "rectus_abdominis 350 N = 135 / 106 N/cm2",
    (
        "ref_male_native_rigid",
        "rectus_abdominis",
    ): "rectus_abdominis 693 N = 267 / 210 N/cm2",
    (
        "ref_male_native_rigid",
        "erector_spinae",
    ): "erector_spinae 2442 N = 211 / 154 N/cm2",
}
"""Trunk groups whose summed peak force implies more than 100 N/cm2 on every source
(the Trunk-Flexor and Trunk-Extensor multipliers, 2.02 and 1.93 for ``ref_male``)."""


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant_names,
    )

    bodies = {b.name: b for b in ca.audited_bodies(strength_variant_names())}
    return ca.compile_body(bodies[body])


@cache
def _params(body: str) -> dict:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    return ca.muscle_parameters(_model(body))


def _cases(fails: dict) -> list:
    return [
        pytest.param(
            b,
            marks=pytest.mark.xfail(strict=True, reason=f"g73: {fails[b]}")
            if b in fails
            else (),
            id=b,
        )
        for b in BODIES
    ]


def test_leg_volume_references_agree() -> None:
    """Riem 2026 and Handsfield 2014 agree for all 29 mapped leg muscles (gating)."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ca.leg_volume_refs()
    assert len(refs) == 29
    assert all(ul.agree(r) for r in refs.values())


@pytest.mark.parametrize("body", _cases(LEG_VOLUME_FAILS))
def test_leg_volume_share_within_mri(body: str) -> None:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    check = ca.leg_volume_check(ca.leg_volume_fractions(_params(body)))
    bad = {k: round(v["model_pct"], 2) for k, v in check.items() if not v["pass"]}
    assert not bad, (body, bad)


@pytest.mark.parametrize("body", _cases(ARM_VOLUME_FAILS))
def test_arm_volume_share_within_mri(body: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    frac = ul.model_volume_fractions(
        ul.muscle_architecture(_model(body), ul.VOLUME_GROUPS_FLAT)
    )
    refs = ul.volume_fraction_refs()
    bad = {g: round(v, 2) for g, v in frac.items() if not ul.within_any(v, refs[g])}
    assert not bad, (body, bad)


def test_trunk_pcsa_references_agree() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    for g in TRUNK_GROUPS:
        refs = [
            ul.Measurement(r.mean, r.sd or float("nan"), r.source, r.sample)
            for r in tn.PCSA_CM2[g]
        ]
        assert ul.agree(refs), g


@pytest.mark.parametrize(
    ("body", "group"),
    [
        pytest.param(
            b,
            g,
            marks=pytest.mark.xfail(
                strict=True, reason=f"g73: {TRUNK_SIGMA_FAILS[(b, g)]}"
            )
            if (b, g) in TRUNK_SIGMA_FAILS
            else (),
            id=f"{b}-{g}",
        )
        for b in BODIES
        for g in TRUNK_GROUPS
    ],
)
def test_trunk_specific_tension_in_band(body: str, group: str) -> None:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    force = tn.muscle_groups(_model(body))[group]["force_n"]
    sigma = [force / r.mean for r in tn.PCSA_CM2[group]]
    lo, hi = ca.SPECIFIC_TENSION_BAND
    assert any(lo <= s <= hi for s in sigma), (body, group, [round(s) for s in sigma])


@pytest.mark.biomech_refs("muscle_architecture/handsfield2014/mmc1.docx")
def test_handsfield_regressions_reproduce_the_source_leg() -> None:
    """The elastic v2 leg is Rajagopal's 60 N/cm2 x (Handsfield volume at 75 kg x 1.70 m) /
    Ward fibre length; at the 84.3 kg reference person that is 60 x 75 / 84.3 = 53 N/cm2."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_path,
    )

    regs = ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))
    assert set(regs) == set(ca.LEG_MUSCLES)
    sig = ca.leg_specific_tension(_params("v2_elastic"), 84.3, 1.70, regs)
    vals = [v["in_vivo"] for v in sig.values() if "in_vivo" in v]
    assert len(vals) == 26
    assert all(45.0 <= v <= 62.0 for v in vals), [round(v, 1) for v in vals]
