"""Trunk and neck of the calf-elastic-toe body against published human measurements.

Only gating references are checked (two agreeing independent measurements, or one
large-sample norm); sources, samples and spreads are in
:mod:`myosuite.biomechanics.trunk_neck_refs`. Strength references are scaled to the
reference person by mass times stature, as in the strength calibration. McNeill 1980
(flexion, extension, lateral bending) and Perez 2002 (axial rotation) are calibration
targets, so those comparisons are not independent.

Tolerances: one SD where the source reports one, 25 % of the mean otherwise; optimal
fibre length within two SDs (as the calf checks); specific tension implied by the
measured PCSA within the band the strength calibration accepts for the legs; mass
fractions within the span of the anthropometric tables.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("default", "flexible")

RA_SPECIFIC_TENSION = pytest.mark.xfail(
    strict=True,
    reason="g67: rectus abdominis 532 N implies 205 N/cm2 on Delp 2001's 2.6 +/- 0.9 cm2 and "
    "161 N/cm2 on Brown 2011's 3.3 cm2, above the 15-100 N/cm2 band (Trunk-Flexor x2.02)",
)
FLEXIBLE_BENDING = pytest.mark.xfail(
    strict=True,
    reason="g67: flexible spine lateral bending 199.4 N m against McNeill 1980's 157.6 N m "
    "(scaled, +26 %, tolerance 25 %); the coupled spine has 180.0 N m",
)
LUMBAR_ROM = pytest.mark.xfail(
    strict=True,
    reason="g67: default lumbar range (joint limits through the couplings) flexion 108.0, "
    "extension 48.8, lateral bending 46.5, axial rotation 51.1 deg against Troke 2005's "
    "73, 29, 28 and 7 deg (n=405, youngest decade)",
)
L5S1_ROM = pytest.mark.xfail(
    strict=True,
    reason="g67: default L5-S1 flexion-extension range 83.6 deg (57.6 flexion, 26.0 "
    "extension) against Pearcy 1984's about 14 and Guan 2007's 12.0 +/- 4.5 deg",
)
LEVEL_ROM_DEFAULT = pytest.mark.xfail(
    strict=True,
    reason="g70: default flexion-extension range L1-L2 21.3, L2-L3 19.3, L3-L4 17.1 and "
    "L5-S1 83.6 deg against Pearcy 1984's 13, 13, 13, 14 and Staub 2015's 12.4, 12.4, "
    "13.0, 12.7 deg (tolerance 25 %)",
)
NEUTRAL_LB_DEFAULT = pytest.mark.xfail(
    strict=True,
    reason="g70: default passive lateral-bending stiffness 0.56 N m/deg at +/-1 N m "
    "against Watt 2022's pooled in vivo 0.32 (95 % CI 0.17-0.47); muscle passive force",
)
TRUNK_MASS = pytest.mark.xfail(
    strict=True,
    reason="g67: trunk 51.9 % of body mass against 41.6 % (Pearsall 1996), 43.5 % (de Leva "
    "1996) and 49.7 % (Winter 2009); enable_leg_inertia gives 44.1 %",
)

TRUNK_ACTIONS = {
    "flexion": "trunk_flexion",
    "extension": "trunk_extension",
    "lateral_bending": "trunk_lateral_bending",
    "axial_rotation": "trunk_axial_rotation",
}


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    toggles = {
        "default": {"enable_jrf_sensors": True},
        "neck": {"enable_neck": True},
        "flexible": {"enable_flexible_spine": True, "enable_jrf_sensors": True},
        "leg_inertia": {"enable_leg_inertia": True},
    }[body]
    return strength_variant(
        "ref_male_calf_elastic",
        FullbodyV2SpecConfig(
            enable_elastic_muscles=True,
            fix_toe_range=True,
            fix_windlass_pulley=True,
            **toggles,
        ),
    )


@cache
def _spec(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str):  # noqa: ANN202
    return _spec(body).copy().compile()


@cache
def _trunk_model(body: str):  # noqa: ANN202
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    return tn.trunk_spec(_spec(body), tn.is_trunk_body).compile()


@cache
def _trunk_moments(body: str) -> dict[str, float]:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    m = tn.coupled_trunk_moments(_model(body), tuple(TRUNK_ACTIONS.values()))
    return {k: m[a] for k, a in TRUNK_ACTIONS.items()}


@cache
def _load(body: str, case: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = {
        "standing": tn.LoadCase("standing"),
        # about 40 deg trunk inclination: 26 deg lumbar flexion, 14 deg pelvic tilt
        "flexed": tn.LoadCase("flexed", 26.0, 14.0),
    }
    return tn.lumbar_load(_trunk_model(body), cases[case])["compression_n"]


def _refs(table, key: str) -> list:  # noqa: ANN001
    return [r for r in table[key] if r.grade == "gating"]


def test_rectus_abdominis_fibre_length_within_two_sd() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cm = 100.0 * tn.muscle_groups(_model("default"))["rectus_abdominis"]["fibre_m"]
    for ref in _refs(tn.FIBRE_CM, "rectus_abdominis"):
        assert tn.within(cm, ref, k=2.0), (ref.source, round(cm, 2))


@pytest.mark.parametrize(
    "group", [pytest.param("rectus_abdominis", marks=RA_SPECIFIC_TENSION), "psoas"]
)
def test_implied_specific_tension_within_band(group: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    force = tn.muscle_groups(_model("default"))[group]["force_n"]
    lo, hi = tn.SPECIFIC_TENSION_BAND
    for ref in _refs(tn.PCSA_CM2, group):
        sigma = force / ref.mean
        assert lo <= sigma <= hi, (ref.source, round(sigma, 1))


def _trunk_cases() -> list:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = []
    for body in BODIES:
        for action in TRUNK_ACTIONS:
            for i, (ref, _) in enumerate(tn.TRUNK_MOMENT_NM[action]):
                if ref.grade != "gating":
                    continue
                marks = (
                    FLEXIBLE_BENDING
                    if (body, action, ref.source)
                    == ("flexible", "lateral_bending", tn.MCNEILL1980)
                    else ()
                )
                cases.append(
                    pytest.param(
                        body, action, i, marks=marks, id=f"{body}-{action}-{i}"
                    )
                )
    return cases


@pytest.mark.parametrize(("body", "action", "index"), _trunk_cases())
def test_upright_trunk_moment_within_measured(
    body: str, action: str, index: int
) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ref, person = tn.TRUNK_MOMENT_NM[action][index]
    model = _trunk_moments(body)[action]
    scale = tn.scaled(ref, person) / ref.mean
    assert tn.within(model, ref, scale), (
        ref.source,
        round(model, 1),
        round(ref.mean * scale, 1),
    )


@cache
def _neck_strength(direction: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    return tn.neck_strength(_model("neck"), direction)["moment_nm"]


@pytest.mark.parametrize("direction", ["extension", "flexion"])
def test_neck_moment_at_c7_t1_within_measured(direction: str) -> None:
    """Whole-neck strength against the subjects' head load; the C7-T1 hinge alone
    (``joint_moments``) ignores that every level the load turns must be held."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    model = _neck_strength(direction)
    for ref, person in tn.NECK_MOMENT_NM[direction]:
        scale = tn.scaled(ref, person) / ref.mean
        assert tn.within(model, ref, scale), (ref.source, round(model, 1))


def test_neck_flexion_over_extension_within_measured() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _neck_strength("flexion") / _neck_strength("extension")
    ref = tn.NECK_FLEXION_OVER_EXTENSION
    assert tn.within(ratio, ref), round(ratio, 3)


@LUMBAR_ROM
@pytest.mark.parametrize(
    ("direction", "axis", "sign"),
    [
        ("flexion", "FE", -1),
        ("extension", "FE", 1),
        ("lateral_bending", "LB", 1),
        ("axial_rotation", "AR", 1),
    ],
)
def test_default_lumbar_range_within_troke2005(
    direction: str, axis: str, sign: int
) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    deg = abs(tn.kinematic_range(_model("default"), axis, sign)["total_deg"])
    ref = tn.LUMBAR_ROM_DEG[direction]
    assert tn.within(deg, ref), (direction, round(deg, 1), ref.mean)


@L5S1_ROM
def test_default_l5_s1_flexion_extension_range() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    model = _model("default")
    deg = sum(abs(tn.kinematic_range(model, "FE", s)["master_deg"]) for s in (1, -1))
    for ref in tn.L5S1_FLEX_EXT_DEG:
        assert tn.within(deg, ref), (ref.source, round(deg, 1))


@pytest.mark.parametrize(
    "level",
    [
        pytest.param("L1_L2", marks=LEVEL_ROM_DEFAULT),
        pytest.param("L2_L3", marks=LEVEL_ROM_DEFAULT),
        pytest.param("L3_L4", marks=LEVEL_ROM_DEFAULT),
        "L4_L5",
        pytest.param("L5_S1", marks=LEVEL_ROM_DEFAULT),
    ],
)
def test_default_level_flex_ext_range_within_radiography(level: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    deg = tn.level_ranges(_model("default"), "FE")[level]
    for ref in tn.LEVEL_FLEX_EXT_DEG[level]:
        assert tn.within(deg, ref), (level, ref.source, round(deg, 1))


def test_passive_lateral_bending_grows_with_moment() -> None:
    """A passive spine under a larger pure moment bends further (the monotonic
    load-displacement curves of Yamamoto 1989 and Panjabi 1994)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    model = _trunk_model("default")
    deg = [
        tn.pure_moment_rotation(model, "LB", m)["total"] for m in (2.0, 4.0, 6.0, 10.0)
    ]
    assert all(b > a for a, b in zip(deg, deg[1:])), [round(d, 2) for d in deg]


@pytest.mark.parametrize(
    "axis", ["FE", pytest.param("LB", marks=NEUTRAL_LB_DEFAULT), "AR"]
)
def test_default_neutral_passive_stiffness_within_pooled_in_vivo(axis: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    k = tn.neutral_stiffness(_trunk_model("default"), axis)
    _, lo, hi = tn.IN_VIVO_NEUTRAL_STIFFNESS_NM_PER_DEG[axis]
    assert lo <= k <= hi, (axis, round(k, 3), (lo, hi))


@pytest.mark.parametrize("body", BODIES)
def test_standing_l4_l5_compression_within_measured(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize("body", BODIES)
def test_flexed_over_standing_l4_l5_load(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, "flexed") / _load(body, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("default", marks=TRUNK_MASS),
        pytest.param("neck", marks=TRUNK_MASS),
        "leg_inertia",
    ],
)
def test_trunk_mass_fraction_within_tables(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    frac = tn.segment_mass(_model(body))["trunk_fraction"]
    refs = [r.mean for r in tn.TRUNK_FRACTION]
    assert min(refs) <= frac <= max(refs), (body, round(frac, 4))


@pytest.mark.parametrize("body", ("default", "neck"))
def test_head_neck_mass_fraction_within_tables(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    frac = tn.segment_mass(_model(body))["head_neck_fraction"]
    refs = [r.mean for r in tn.HEAD_NECK_FRACTION]
    assert min(refs) <= frac <= max(refs), (body, round(frac, 4))


def test_body_segments_keep_head_neck_mass_with_the_neck() -> None:
    """The neck pass carves the skull and vertebrae out of myo_sim's head and neck
    without changing the body mass, so every segment's mass is unchanged."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    def masses(model) -> dict[str, float]:  # noqa: ANN001
        return {
            seg: sum(float(model.body(n).mass[0]) for n in bodies)
            for seg, bodies in fp.body_segments(model).items()
        }

    with_neck, without = masses(_model("neck")), masses(_model("default"))
    assert with_neck.keys() == without.keys()
    for seg, kg in without.items():
        assert with_neck[seg] == pytest.approx(kg, abs=1e-9), seg
