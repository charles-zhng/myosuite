"""Trunk and neck of the pre-2026-12-14 default body (``pre1214``) and of the default against published human measurements.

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

BODIES = ("pre1214", "flexible", "fixed")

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
LEVEL_ROM_FIXED = pytest.mark.xfail(
    strict=True,
    reason="g70: fix_lumbar_range flexion-extension range L1-L2 25.6, L2-L3 23.2, L3-L4 "
    "20.5, L4-L5 18.6 deg against Pearcy 1984's 13, 13, 13, 15 and Staub 2015's 12.4, "
    "12.4, 13.0, 14.5 deg: Troke's skin-surface total (101 deg) exceeds the radiographic "
    "level sums (65-69 deg)",
)
NEUTRAL_FIXED = pytest.mark.xfail(
    strict=True,
    reason="g70: fix_lumbar_range passive stiffness at +/-1 N m FE 0.89, LB 1.21, AR 1.11 "
    "N m/deg against Watt 2022's pooled in vivo 0.34 (CI 0-0.68), 0.32 (0.17-0.47), "
    "0.21 (0.10-0.32): muscle passive force (FE, LB) and no thoracic compliance in "
    "series (AR)",
)
FIXED_FLEXION = pytest.mark.xfail(
    strict=True,
    reason="g70: fix_lumbar_range trunk flexion 159.0 N m against Sheikhzadeh 2008's "
    "120 +/- 37 (+1.05 SD; McNeill and Perez pass); pre1214 has 152.7: the rhythm "
    "reweights the flexor moment arms of the levels (same without the springs)",
)
FIXED_FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g70: fix_lumbar_range flexed/standing L4-L5 load 1309/662 N = 1.98 against "
    ">= 2 (Wilke, Rohlmann, Nachemson); 2.33 without the springs: a joint torque spring "
    "carries the flexion moment without the compression a posterior ligament adds",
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

TRUNK_BODIES = ("trunk", "flexible_trunk", "fixed_trunk")
"""The three bodies with ``fix_trunk_muscle_paths``."""

STALE_CALIBRATION = pytest.mark.xfail(
    strict=True,
    reason="g88: with fix_trunk_muscle_paths the calibrated multipliers, fitted on "
    "Christophy's short arms (L4-L5 rectus 5.7, erectors 4.5 cm), overshoot: flexion "
    "185.9 / 181.3 / 191.1 N m (pre1214 / flexible / fixed) against Sheikhzadeh 2008's "
    "120 +/- 37, extension 303.6 / 353.4 against McNeill 1980's 238.4 +/- 25 % (Perez "
    "2002 223.5 +/- 110.5: 353.4 also fails), flexible lateral bending 197.7 against "
    "McNeill's 157.6 +/- 25 %, axial rotation 72.9 / 73.7 / 73.7 against Sheikhzadeh's "
    "53.7 +/- 19; the uncalibrated elastic body has 134.9, 160.4, 141.3 and 61.9 N m",
)
TRUNK_FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g88: with fix_trunk_muscle_paths flexed/standing L4-L5 load 1208/748 = 1.62 "
    "(flexible) and 1111/747 = 1.49 (fixed) against >= 2 (Wilke, Rohlmann, Nachemson): "
    "the measured erector arm (5.98 against 4.45 cm at L4-L5) needs 25 % less erector "
    "force for the flexion moment, and the passive spine carries its share through joint "
    "springs without compression (FIXED_FLEXED_RATIO)",
)

ANATOMY_FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g94: the default (thoracic spine, trunk and thoracic erector paths, "
    "ref_male_pcsa) has flexed/standing L4-L5 load 1524/1586 = 0.96 against >= 2 "
    "(Wilke, Rohlmann, Nachemson); 1130/817 = 1.38 with ref_male_calf_elastic on the "
    "same geometry, 2.66 on the old default",
)
ANATOMY_STANDING_LOAD = pytest.mark.xfail(
    strict=True,
    reason="g94: the default (ref_male_pcsa) has standing L4-L5 compression 1585.5 N "
    "against 445-1000 N (Wilke's converted 594 N - 25 % to Sato's 800 N + 25 %); the "
    "same geometry has 816.5 N with ref_male_calf_elastic and 1257.9 N uncalibrated",
)
ANATOMY_AXIAL_ROTATION = pytest.mark.xfail(
    strict=True,
    reason="g94: the default (ref_male_pcsa) has upright trunk axial rotation 87.2 N m "
    "against Sheikhzadeh 2008's 53.7 +/- 19 N m; test_fullbody_v2_pcsa_strength "
    "passes trunk_axial_rotation|fit on its own norm and 0.67-1.49 band",
)

TRUNK_ACTIONS = {
    "flexion": "trunk_flexion",
    "extension": "trunk_extension",
    "lateral_bending": "trunk_lateral_bending",
    "axial_rotation": "trunk_axial_rotation",
}


def _config(body: str):  # noqa: ANN202
    """Every body but ``default`` is the default before 2026-12-14 (anatomy fixes off,
    ``ref_male_calf_elastic``: ``"pre1214"``,
    :func:`~myosuite.tests.support.fullbody_v2_fixes.without_fixes`) plus its own
    option; ``default`` is the current default."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.tests.support.fullbody_v2_fixes import without_fixes  # noqa: PLC0415

    if body == "default":
        return FullbodyV2SpecConfig(enable_jrf_sensors=True)
    toggles = {
        "pre1214": {"enable_jrf_sensors": True},
        "neck": {"enable_neck": True},
        "flexible": {"enable_flexible_spine": True, "enable_jrf_sensors": True},
        "fixed": {"fix_lumbar_range": True, "enable_jrf_sensors": True},
        "leg_inertia": {"enable_leg_inertia": True},
        "trunk": {"fix_trunk_muscle_paths": True, "enable_jrf_sensors": True},
        "flexible_trunk": {
            "enable_flexible_spine": True,
            "fix_trunk_muscle_paths": True,
            "enable_jrf_sensors": True,
        },
        "fixed_trunk": {
            "fix_lumbar_range": True,
            "fix_trunk_muscle_paths": True,
            "enable_jrf_sensors": True,
        },
    }[body]
    return without_fixes(**toggles)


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

    cm = 100.0 * tn.muscle_groups(_model("pre1214"))["rectus_abdominis"]["fibre_m"]
    for ref in _refs(tn.FIBRE_CM, "rectus_abdominis"):
        assert tn.within(cm, ref, k=2.0), (ref.source, round(cm, 2))


@pytest.mark.parametrize(
    "group", [pytest.param("rectus_abdominis", marks=RA_SPECIFIC_TENSION), "psoas"]
)
def test_implied_specific_tension_within_band(group: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    force = tn.muscle_groups(_model("pre1214"))[group]["force_n"]
    lo, hi = tn.SPECIFIC_TENSION_BAND
    for ref in _refs(tn.PCSA_CM2, group):
        sigma = force / ref.mean
        assert lo <= sigma <= hi, (ref.source, round(sigma, 1))


def _trunk_cases() -> list:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    stale = {(b, "flexion", tn.SHEIKHZADEH2008) for b in TRUNK_BODIES} | {
        (b, "axial_rotation", tn.SHEIKHZADEH2008) for b in TRUNK_BODIES
    }
    stale |= {
        ("trunk", "extension", tn.MCNEILL1980),
        ("flexible_trunk", "extension", tn.MCNEILL1980),
        ("flexible_trunk", "extension", tn.PEREZ2002),
        ("flexible_trunk", "lateral_bending", tn.MCNEILL1980),
    }
    cases = []
    for body in (*BODIES, *TRUNK_BODIES, "default"):
        for action in TRUNK_ACTIONS:
            for i, (ref, _) in enumerate(tn.TRUNK_MOMENT_NM[action]):
                if ref.grade != "gating":
                    continue
                marks = {
                    ("flexible", "lateral_bending", tn.MCNEILL1980): FLEXIBLE_BENDING,
                    ("fixed", "flexion", tn.SHEIKHZADEH2008): FIXED_FLEXION,
                    (
                        "default",
                        "axial_rotation",
                        tn.SHEIKHZADEH2008,
                    ): ANATOMY_AXIAL_ROTATION,
                }.get((body, action, ref.source), ())
                if (body, action, ref.source) in stale:
                    marks = STALE_CALIBRATION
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


LUMBAR_BODIES = ("pre1214", "fixed")
"""The coupled spines: myo_sim's, and the same joints with ``fix_lumbar_range``."""


def _marked(body: str, mark: pytest.MarkDecorator | None) -> object:
    return pytest.param(body, marks=mark) if mark is not None else body


@pytest.mark.parametrize(
    "body", [_marked("pre1214", LUMBAR_ROM), _marked("fixed", None)]
)
@pytest.mark.parametrize(
    ("direction", "axis", "sign"),
    [
        ("flexion", "FE", -1),
        ("extension", "FE", 1),
        ("lateral_bending", "LB", 1),
        ("axial_rotation", "AR", 1),
    ],
)
def test_lumbar_range_within_troke2005(
    body: str, direction: str, axis: str, sign: int
) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    deg = abs(tn.kinematic_range(_model(body), axis, sign)["total_deg"])
    ref = tn.LUMBAR_ROM_DEG[direction]
    assert tn.within(deg, ref), (direction, round(deg, 1), ref.mean)


@pytest.mark.parametrize("body", [_marked("pre1214", L5S1_ROM), _marked("fixed", None)])
def test_l5_s1_flexion_extension_range(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    model = _model(body)
    deg = sum(abs(tn.kinematic_range(model, "FE", s)["master_deg"]) for s in (1, -1))
    for ref in tn.L5S1_FLEX_EXT_DEG:
        assert tn.within(deg, ref), (ref.source, round(deg, 1))


def _level_cases() -> list:
    failing = {
        "pre1214": (LEVEL_ROM_DEFAULT, ("L1_L2", "L2_L3", "L3_L4", "L5_S1")),
        "fixed": (LEVEL_ROM_FIXED, ("L1_L2", "L2_L3", "L3_L4", "L4_L5")),
    }
    cases = []
    for body, (mark, levels) in failing.items():
        for level in ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1"):
            marks = mark if level in levels else ()
            cases.append(pytest.param(body, level, marks=marks, id=f"{body}-{level}"))
    return cases


@pytest.mark.parametrize(("body", "level"), _level_cases())
def test_level_flex_ext_range_within_radiography(body: str, level: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    deg = tn.level_ranges(_model(body), "FE")[level]
    for ref in tn.LEVEL_FLEX_EXT_DEG[level]:
        assert tn.within(deg, ref), (level, ref.source, round(deg, 1))


@pytest.mark.parametrize("body", LUMBAR_BODIES)
def test_passive_lateral_bending_grows_with_moment(body: str) -> None:
    """A passive spine under a larger pure moment bends further (the monotonic
    load-displacement curves of Yamamoto 1989 and Panjabi 1994)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    model = _trunk_model(body)
    deg = [
        tn.pure_moment_rotation(model, "LB", m)["total"] for m in (2.0, 4.0, 6.0, 10.0)
    ]
    assert all(b > a for a, b in zip(deg, deg[1:])), [round(d, 2) for d in deg]


def _stiffness_cases() -> list:
    cases = []
    for body in LUMBAR_BODIES:
        for axis in ("FE", "LB", "AR"):
            mark = {
                ("pre1214", "LB"): NEUTRAL_LB_DEFAULT,
                ("fixed", "FE"): NEUTRAL_FIXED,
                ("fixed", "LB"): NEUTRAL_FIXED,
                ("fixed", "AR"): NEUTRAL_FIXED,
            }.get((body, axis), ())
            cases.append(pytest.param(body, axis, marks=mark, id=f"{body}-{axis}"))
    return cases


@pytest.mark.parametrize(("body", "axis"), _stiffness_cases())
def test_neutral_passive_stiffness_within_pooled_in_vivo(body: str, axis: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    k = tn.neutral_stiffness(_trunk_model(body), axis)
    _, lo, hi = tn.IN_VIVO_NEUTRAL_STIFFNESS_NM_PER_DEG[axis]
    assert lo <= k <= hi, (axis, round(k, 3), (lo, hi))


@pytest.mark.parametrize(
    "body", (*BODIES, *TRUNK_BODIES, _marked("default", ANATOMY_STANDING_LOAD))
)
def test_standing_l4_l5_compression_within_measured(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize(
    "body",
    [_marked(b, FIXED_FLEXED_RATIO if b == "fixed" else None) for b in BODIES]
    + ["trunk"]
    + [_marked(b, TRUNK_FLEXED_RATIO) for b in ("flexible_trunk", "fixed_trunk")]
    + [_marked("default", ANATOMY_FLEXED_RATIO)],
)
def test_flexed_over_standing_l4_l5_load(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, "flexed") / _load(body, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("pre1214", marks=TRUNK_MASS),
        pytest.param("neck", marks=TRUNK_MASS),
        "leg_inertia",
        "default",
    ],
)
def test_trunk_mass_fraction_within_tables(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    frac = tn.segment_mass(_model(body))["trunk_fraction"]
    refs = [r.mean for r in tn.TRUNK_FRACTION]
    assert min(refs) <= frac <= max(refs), (body, round(frac, 4))


@pytest.mark.parametrize("body", ("pre1214", "neck"))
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

    with_neck, without = masses(_model("neck")), masses(_model("pre1214"))
    assert with_neck.keys() == without.keys()
    for seg, kg in without.items():
        assert with_neck[seg] == pytest.approx(kg, abs=1e-9), seg


def test_trunk_spec_drops_the_capsules_of_welded_joints() -> None:
    """The trunk probes weld every non-trunk joint; the knee and hip capsules are fixed
    tendons on those joints, so they go with them and the trunk model compiles."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.core.fullbody_v2 import ligaments as lg  # noqa: PLC0415

    cfg = FullbodyV2SpecConfig.rigid(enable_knee_capsule=True, enable_hip_capsule=True)
    model = tn.trunk_spec(build_fullbody_v2_spec(cfg), tn.is_trunk_body).compile()
    names = [model.tendon(t).name for t in range(model.ntendon)]
    prefixes = (lg.KNEE_CAPSULE_PREFIX, lg.HIP_CAPSULE_PREFIX)
    assert not [n for n in names if n.startswith(prefixes)]
    assert model.nu > 0
