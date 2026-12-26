"""Shoulder, arm and hand of the v2 bodies against measured human data (gating references only).

The references, their samples and the grading are in
:mod:`myosuite.biomechanics.upper_limb_refs`; ``scripts/fullbody_v2/upper_limb_validation.py``
reports every check, informational ones included. A reference gates a test when at least two
independent measurements agree (their ±2 SD intervals overlap) or it is one large-sample norm;
isometric strength follows ``STRENGTH_GATES``, where one study may decide alone.
Known failures are strict xfails carrying the measured and reference numbers.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("rigid", "default")

CALF_VOLUME_FAILS = {
    "DELT": "deltoid 25.8 % of arm volume against 16.9 +/- 2.5 (Holzbaur 2007b) and 16.0 (Riem 2026)",
    "INFRA+TMIN": "infraspinatus + teres minor 4.8 % against 6.6 (Holzbaur 2007b) and 6.5 (Riem 2026)",
    "TRI": "triceps 22.7 % against 16.1 (Holzbaur 2007b) and 15.6 (Riem 2026)",
    "BIC": "biceps 3.6 % against 6.2 (Holzbaur 2007b) and 6.2 (Riem 2026)",
    "BRA": "brachialis 3.5 % against 6.3 (Holzbaur 2007b) and 5.1 (Riem 2026)",
    "BRD": "brachioradialis 1.6 % against 2.8 (Holzbaur 2007b) and 2.5 (Riem 2026)",
    "ECU": "extensor carpi ulnaris 0.15 % against 0.78 (Holzbaur 2007b) and 0.75 (Riem 2026)",
    "FCR+PL": "FCR + palmaris longus 1.3 % against 1.9 (Holzbaur 2007b) and 2.0 (Riem 2026)",
}
"""Groups whose F0 l_opt share the strength calibration moved outside both MRI studies (g68; shares
measured on the default geometry of 2026-12-16)."""


def _config(body: str):  # noqa: ANN202
    """:meth:`rigid`, the default body or the default with ``ref_male_calf_elastic``
    (``calf``), without the arm fixes unless ``+arm`` (the default's
    ``fix_wrist_wraps`` goes with them: ``fix_wrist_range`` runs the wraps)."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    base, _, fixed = body.partition("+")
    if base == "rigid":
        arm = {"fix_wrist_range": True, "enable_arm_inertia": True} if fixed else {}
        return FullbodyV2SpecConfig.rigid(**arm)
    cal = {"strength_calibration": "ref_male_calf_elastic"} if base == "calf" else {}
    if fixed:
        return FullbodyV2SpecConfig(**cal)
    return FullbodyV2SpecConfig(
        fix_wrist_range=False, enable_arm_inertia=False, fix_wrist_wraps=False, **cal
    )


FIXED = tuple(f"{b}+arm" for b in BODIES)
"""The bodies with ``fix_wrist_range`` and ``enable_arm_inertia`` (g72)."""


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body)).compile()


@cache
def _volume_fractions(body: str) -> dict[str, float]:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    return ul.model_volume_fractions(
        ul.muscle_architecture(_model(body), ul.VOLUME_GROUPS_FLAT)
    )


def _volume_cases() -> list:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    cases = []
    for body in (*BODIES, "calf"):
        for g in ul.VOLUME_GROUPS:
            why = CALF_VOLUME_FAILS.get(g) if body == "calf" else None
            marks = pytest.mark.xfail(strict=True, reason=f"g68: {why}") if why else ()
            cases.append(pytest.param(body, g, marks=marks, id=f"{body}-{g}"))
    return cases


def test_volume_references_agree() -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.volume_fraction_refs()
    assert all(ul.agree(r) for r in refs.values())


@pytest.mark.parametrize(("body", "group"), _volume_cases())
def test_arm_volume_fraction_within_mri(body: str, group: str) -> None:
    """Share of the 20 groups' F0 l_opt within 2 SD of Holzbaur 2007b or Riem 2026."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    v = _volume_fractions(body)[group]
    assert ul.within_any(v, ul.volume_fraction_refs()[group]), (
        body,
        group,
        round(v, 2),
    )


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize(
    "muscle", ("BIClong", "BICshort", "BRA", "BRD", "ECRL", "PT", "TRIlong", "TRIlat")
)
def test_elbow_fibre_length_within_murray2000(body: str, muscle: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    mean, sd = ul.MURRAY2000_FIBRE_CM[muscle]
    cm = 100 * ul.muscle_architecture(_model(body), (muscle,))[muscle]["l_opt_m"]
    assert abs(cm - mean) <= 2 * sd, (body, muscle, round(cm, 2))


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize(
    ("muscle", "axis"),
    [
        *((m, a) for m in ("ECRL", "ECRB", "ECU") for a in ("flex", "ulnar")),
        ("FCU", "flex"),
    ],
)
def test_wrist_arm_at_neutral_within_cadaver(body: str, muscle: str, axis: str) -> None:
    """Brand & Hollister and Loren et al. (as plotted by Gonzalez 1997), ± 3 mm."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    joint = "flexion_r" if axis == "flex" else "deviation_r"
    r = ul.moment_arms(
        _model(body),
        [muscle],
        joint,
        [0.0],
        {"pro_sup_r": 0.0, "elbow_flexion_r": 90.0},
    )[0, 0]
    r = r if axis == "flex" else -r
    refs = [v[axis] for v in ul.WRIST_ARM_NEUTRAL_MM[muscle].values()]
    tol = ul.WRIST_ARM_TOLERANCE_MM
    assert max(refs) - min(refs) <= 2 * tol
    assert min(refs) - tol <= r <= max(refs) + tol, (
        body,
        muscle,
        axis,
        round(float(r), 1),
    )


def _strength(body: str, key: str):  # noqa: ANN202
    """Model moment [N m] and the measurement of the isometric check *key*."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    c = next(c for c in ul.STRENGTH_CHECKS if c.key == key)
    xs = (
        np.arange(c.peak_over_deg[0], c.peak_over_deg[1] + 0.1, 5.0)
        if c.peak_over_deg
        else [c.angle_deg]
    )
    model = _model(body)
    moment = max(ul.isometric_moment(model, c.action, x, c.posture_deg) for x in xs)
    return moment, ul.strength_measurement(c)


DEFAULT_STRENGTH_FAILS = {
    "shoulder_abduction": "shoulder abduction 49.1 N m against 73.5 +/- 10.7 (Holzbaur 2007, "
    "60 deg); passed until 2026-12-26 on Harbo 2012 alone",
    "elbow_flexion": "elbow flexion 111.4 N m against 78.5 +/- 8.0 (Holzbaur 2007, 90 deg)",
}


def _strength_cases() -> list:
    cases = []
    for body in ("calf", "calf+arm", "default+arm"):
        for action in (
            "shoulder_abduction",
            "elbow_flexion",
            "wrist_flexion",
            "wrist_extension",
        ):
            why = DEFAULT_STRENGTH_FAILS.get(action) if body == "default+arm" else None
            marks = pytest.mark.xfail(strict=True, reason=f"g157: {why}") if why else ()
            cases.append(pytest.param(body, action, marks=marks, id=f"{body}-{action}"))
    return cases


@pytest.mark.biomech_refs(
    "joint_strength/holzbaur2007_upper_limb", "joint_strength/delp1996_wrist"
)
@pytest.mark.parametrize(("body", "action"), _strength_cases())
def test_isometric_strength_within_measured(body: str, action: str) -> None:
    """Within 2 SD of a study with a stated posture; where there are two, they agree.

    Muscle and joint passive forces count. ``test_fullbody_v2_pcsa_strength.py`` checks
    the default's active moments against the calibration's norms."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    vals, refs = zip(
        *(_strength(body, k) for k in ul.STRENGTH_GATES[action]), strict=True
    )
    assert len(refs) == 1 or ul.agree(refs)
    assert any(ul.within_any(v, [r]) for v, r in zip(vals, refs, strict=True)), (
        action,
        [round(v, 1) for v in vals],
        [(round(r.mean, 1), round(r.sd, 1)) for r in refs],
    )


@pytest.mark.biomech_refs("joint_strength/harbo2012")
@pytest.mark.parametrize(
    "key", ("shoulder_abduction/harbo", "elbow_flexion/harbo", "wrist_flexion/harbo")
)
@pytest.mark.parametrize("body", ("calf", "calf+arm", "default+arm"))
def test_strength_without_a_stated_angle_is_reported(
    key: str, body: str, record_property: pytest.RecordProperty
) -> None:
    """Records model / measured; the ratio itself is not judged."""
    moment, ref = _strength(body, key)
    record_property("model_over_norm", moment / ref.mean)
    assert moment > 0


WRIST_ULNAR_ROM = pytest.mark.xfail(
    strict=True,
    reason="g68: wrist ulnar-deviation limit 10 deg; every subject of Delp 1996 (10 men, mean 35 deg) and "
    "Peleg 2025 (40 adults, 40 deg) went further. The deviation coordinate is radial-positive but kept "
    "MoBL-ARMS's ulnar-positive range [-10, 25] deg, so ulnar and radial limits are swapped (inference)",
)


@pytest.mark.parametrize(
    "body", [*(pytest.param(b, marks=WRIST_ULNAR_ROM) for b in BODIES), *FIXED]
)
def test_wrist_ulnar_deviation_range_reaches_measured(body: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.ROM_REFS["wrist_ulnar_deviation"]
    assert (
        ul.joint_limit_deg(_model(body), "wrist_ulnar_deviation")
        >= min(r.mean for r in refs) - 2.0
    )


@pytest.mark.parametrize("side", ("r", "l"))
def test_wrist_deviation_is_radial_positive(side: str) -> None:
    """Ulnar deviators (ECU, FCU) move ``deviation`` negative, radial ones (ECRL, ECRB)
    positive, and a positive angle turns the third metacarpal toward the radius."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    model = _model("rigid")
    sfx = "" if side == "r" else "_l"
    names = [f"{m}{sfx}" for m in ("ECU", "FCU", "ECRL", "ECRB")]
    pose = {f"pro_sup_{side}": 0.0, f"elbow_flexion_{side}": 90.0}
    r = ul.moment_arms(model, names, f"deviation_{side}", [0.0], pose)[0]
    assert (r[:2] < 0).all() and (r[2:] > 0).all(), r
    assert ul.hand_radial_angle_deg(model, 20.0, side) > 15.0


def _wrist_rom_cases() -> list:
    fails = {
        "wrist_ulnar_deviation": "ulnar-deviation limit 10 deg against 36.0 +/- 3.8 (Boone & Azen 1979) "
        "and 34.0 +/- 3.7 (Kim 2014)",
        "wrist_flexion": "flexion limit 45 deg against 76.4 +/- 6.3 (Boone & Azen 1979) and "
        "74.2 +/- 5.1 (Kim 2014)",
        "wrist_extension": "extension limit 45 deg against 74.9 +/- 6.4 (Boone & Azen 1979) and "
        "71.1 +/- 4.9 (Kim 2014)",
    }
    cases = []
    for body in (*BODIES, *FIXED):
        for action in (*fails, "wrist_radial_deviation"):
            why = None if body in FIXED else fails.get(action)
            marks = pytest.mark.xfail(strict=True, reason=f"g72: {why}") if why else ()
            cases.append(pytest.param(body, action, marks=marks, id=f"{body}-{action}"))
    return cases


@pytest.mark.parametrize(("body", "action"), _wrist_rom_cases())
@pytest.mark.parametrize("side", ("r", "l"))
def test_wrist_limit_within_goniometric_norms(
    body: str, action: str, side: str
) -> None:
    """Each wrist limit within 2 SD of both goniometric norms (which agree)."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.WRIST_ROM_NORMS[action]
    lim = ul.joint_limit_deg(_model(body), action, side)
    assert ul.agree(refs)
    assert all(ul.within_any(lim, [r]) for r in refs), (
        body,
        action,
        side,
        round(lim, 1),
    )


UPPER_ARM_COM = pytest.mark.xfail(
    strict=True,
    reason="g68: upper-arm centre of mass at 48.5 % of shoulder-elbow length against de Leva 1996's "
    "57.7 % (100 men); allowance 5 % of the length",
)
HAND_COM = pytest.mark.xfail(
    strict=True,
    reason="g72: hand centre of mass at 37.6 % of the wrist-MCP3 length against de Leva 1996's "
    "79.0 % (to MET3); the lunate carries 37 % of the hand mass at the wrist",
)
GYRATION_FAILS = {
    (
        "upper_arm",
        2,
    ): "upper-arm longitudinal radius of gyration 12.6 % of length against 15.8 %",
    ("forearm", 1): "forearm transverse radius of gyration 30.6 % against 26.5 %",
    ("forearm", 2): "forearm longitudinal radius of gyration 15.3 % against 12.1 %",
    (
        "hand",
        0,
    ): "hand sagittal radius of gyration 95.7 % of wrist-MCP3 length against 62.8 %",
    ("hand", 1): "hand transverse radius of gyration 97.2 % against 51.3 %",
    ("hand", 2): "hand longitudinal radius of gyration 89.7 % against 40.1 %",
}


def _gyration_cases() -> list:
    cases = []
    for body in (*BODIES, *FIXED):
        for seg in ("upper_arm", "forearm", "hand"):
            for k, axis in enumerate(("sagittal", "transverse", "longitudinal")):
                why = None if body in FIXED else GYRATION_FAILS.get((seg, k))
                marks = (
                    pytest.mark.xfail(
                        strict=True, reason=f"g72: {why} (de Leva 1996, allowance 15 %)"
                    )
                    if why
                    else ()
                )
                cases.append(
                    pytest.param(body, seg, k, marks=marks, id=f"{body}-{seg}-{axis}")
                )
    return cases


@pytest.mark.parametrize(("body", "segment", "axis"), _gyration_cases())
def test_segment_gyration_matches_de_leva(body: str, segment: str, axis: int) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    v = ul.segment_inertia(_model(body))[segment]["gyration_pct"][axis]
    ref = ul.DE_LEVA_GYRATION_PCT[segment][axis]
    assert abs(v / ref - 1) <= ul.SEGMENT_GYRATION_TOLERANCE, (
        body,
        segment,
        axis,
        round(v, 1),
    )


@pytest.mark.parametrize("body", (*BODIES, *FIXED))
@pytest.mark.parametrize("segment", ("upper_arm", "forearm", "hand"))
def test_segment_mass_matches_de_leva(body: str, segment: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    v = ul.segment_inertia(_model(body))[segment]["mass_pct"]
    pct = ul.DE_LEVA_MASS_PCT[segment]
    assert abs(v / pct - 1) <= ul.SEGMENT_MASS_TOLERANCE, (body, segment, round(v, 2))


def _com_cases() -> list:
    marks = {"upper_arm": UPPER_ARM_COM, "hand": HAND_COM}
    return [
        pytest.param(
            body,
            seg,
            marks=marks.get(seg, ()) if body in BODIES else (),
            id=f"{seg}-{body}",
        )
        for body in (*BODIES, *FIXED)
        for seg in ("upper_arm", "forearm", "hand")
    ]


@pytest.mark.parametrize(("body", "segment"), _com_cases())
def test_segment_centre_of_mass_matches_de_leva(body: str, segment: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    v = ul.segment_inertia(_model(body))[segment]["com_pct"]
    assert abs(v - ul.DE_LEVA_COM_PCT[segment]) <= ul.SEGMENT_COM_TOLERANCE_PCT, (
        body,
        segment,
        round(v, 1),
    )


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("bone", ("humerus", "radius", "ulna"))
def test_bone_length_within_cadaver(body: str, bone: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.BONE_LENGTH_CM[bone]
    cm = 100 * ul.bone_length(_model(body), bone)
    assert ul.agree(refs)
    assert ul.within_any(cm, refs), (bone, round(cm, 1))


@cache
def _hand_strength() -> dict:
    from myosuite.biomechanics import hand_strength as hs  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return hs.strength_report(FullbodyV2SpecConfig(enable_fingers=True))


@pytest.mark.xfail(
    strict=True,
    reason="g68: grip 182 N (the default, calf_elastic_toe, with fingers) against Mathiowetz 1985's 538 +/- 92 N "
    "(right hands, men 20-24, n = 29; Jamar norm), -3.9 SD",
)
def test_grip_within_mathiowetz_norm() -> None:
    from myosuite.biomechanics import hand_strength as hs  # noqa: PLC0415

    grip = _hand_strength()["grip_n"]
    assert abs(grip - hs.GRIP_NORM_N) <= 2 * hs.GRIP_NORM_SD_N, round(grip)


@pytest.mark.xfail(
    strict=True,
    reason="g68: key pinch 0 N against Mathiowetz 1985's 116 +/- 16 N (men 20-24); the thumb curls into the palm "
    "(no adductor pollicis or FPB, see test_fullbody_v2_p2_fingers)",
)
def test_key_pinch_within_mathiowetz_norm() -> None:
    from myosuite.biomechanics import hand_strength as hs  # noqa: PLC0415

    pinch = _hand_strength()["key_pinch_n"]
    assert abs(pinch - hs.KEY_PINCH_NORM_N) <= 2 * hs.KEY_PINCH_NORM_SD_N, round(pinch)


def _muscle_l0_lt(model) -> np.ndarray:  # noqa: ANN001
    lr, prm = model.actuator_lengthrange, model.actuator_gainprm
    l0 = (lr[:, 1] - lr[:, 0]) / (prm[:, 1] - prm[:, 0])
    return np.stack([l0, lr[:, 0] - prm[:, 0] * l0], 1)


@cache
def _option_model(**changes: bool):  # noqa: ANN202
    import dataclasses  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(
        dataclasses.replace(_config("rigid"), **changes)
    ).compile()


def test_options_on_by_default_and_off_in_rigid() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    on, off = FullbodyV2SpecConfig(), FullbodyV2SpecConfig.rigid()
    assert on.fix_wrist_range and on.enable_arm_inertia
    assert not off.fix_wrist_range and not off.enable_arm_inertia


def test_wrist_range_keeps_muscle_mechanics() -> None:
    """Only the wrist ranges change (and the proximal-row joints of ``fix_wrist_wraps``
    are added); optimal fibre and tendon lengths are kept and the widened length ranges
    bracket a fresh sweep of the paths."""
    from myosuite.core.fullbody_v2 import muscle_params, wrist_range  # noqa: PLC0415

    a, b = _model("rigid"), _option_model(fix_wrist_range=True)
    muscle = a.actuator_gaintype == 2
    np.testing.assert_allclose(
        _muscle_l0_lt(b)[muscle], _muscle_l0_lt(a)[muscle], rtol=1e-9, atol=1e-12
    )
    np.testing.assert_array_equal(a.actuator_gainprm[:, 2:], b.actuator_gainprm[:, 2:])
    wrist = ("deviation_r", "deviation_l", "flexion_r", "flexion_l")
    for j in range(a.njnt):
        if a.joint(j).name not in wrist:
            np.testing.assert_array_equal(
                a.jnt_range[j], b.jnt_range[b.joint(a.joint(j).name).id]
            )
    ranges = [np.degrees(b.jnt_range[b.joint(n).id]) for n in wrist]
    np.testing.assert_allclose(
        ranges,
        [wrist_range.DEVIATION_RANGE_DEG] * 2 + [wrist_range.FLEXION_RANGE_DEG] * 2,
        atol=1e-9,
    )
    acts = wrist_range.wrist_muscles(b)
    lo, hi = muscle_params.path_length_ranges(b, acts, n_random=500, seed=1)
    lr = b.actuator_lengthrange[acts]
    assert (lr[:, 0] <= lo).all() and (hi <= lr[:, 1]).all()


def test_arm_inertia_keeps_masses_and_kinematics() -> None:
    a, b = _model("rigid"), _option_model(enable_arm_inertia=True)
    np.testing.assert_allclose(b.body_mass, a.body_mass, rtol=1e-12)
    for f in ("jnt_pos", "jnt_axis", "jnt_range", "body_pos", "body_quat",
              "actuator_lengthrange", "actuator_gainprm"):  # fmt: skip
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)


@pytest.mark.parametrize(
    ("module", "field"),
    [("wrist_range", "fix_wrist_range"), ("arm_inertia", "enable_arm_inertia")],
)
def test_arm_passes_are_idempotent(module: str, field: str) -> None:
    import dataclasses  # noqa: PLC0415
    import importlib  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    cfg = dataclasses.replace(_config("rigid"), **{field: True})
    fn = importlib.import_module(f"myosuite.core.fullbody_v2.{module}").apply
    twice = fn(build_fullbody_v2_spec(cfg), cfg).compile()
    once = _option_model(**{field: True})
    for f in ("body_mass", "body_inertia", "body_ipos", "jnt_range",
              "actuator_lengthrange", "actuator_gainprm"):  # fmt: skip
        np.testing.assert_allclose(
            getattr(twice, f), getattr(once, f), rtol=1e-9, atol=1e-12, err_msg=f
        )


def test_arm_inertia_with_fingers() -> None:
    """Articulated fingers keep their centres of mass; the hand still meets de Leva."""
    import dataclasses  # noqa: PLC0415

    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    cfg = dataclasses.replace(_config("rigid"), enable_fingers=True)
    a = build_fullbody_v2_spec(cfg).compile()
    b = build_fullbody_v2_spec(
        dataclasses.replace(cfg, enable_arm_inertia=True)
    ).compile()
    finger = a.body("distph3_r").id
    np.testing.assert_allclose(b.body_ipos[finger], a.body_ipos[finger], atol=1e-12)
    hand = ul.segment_inertia(b)["hand"]
    assert abs(hand["com_pct"] - ul.DE_LEVA_COM_PCT["hand"]) <= 0.1
    for v, ref in zip(
        hand["gyration_pct"], ul.DE_LEVA_GYRATION_PCT["hand"], strict=True
    ):
        assert abs(v / ref - 1) <= 0.03, (round(v, 2), ref)


@pytest.mark.parametrize("body", FIXED)
def test_fixed_body_passive_rollout_is_finite(body: str) -> None:
    import mujoco  # noqa: PLC0415

    m = _model(body)
    d = mujoco.MjData(m)
    for _ in range(250):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()


def test_arm_inertia_leaves_the_neck_alone() -> None:
    """With ``enable_neck`` every body keeps its mass, the vertebrae included."""
    import dataclasses  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    cfg = dataclasses.replace(_config("rigid"), enable_neck=True)
    a = build_fullbody_v2_spec(cfg).compile()
    b = build_fullbody_v2_spec(
        dataclasses.replace(cfg, enable_arm_inertia=True)
    ).compile()
    np.testing.assert_allclose(b.body_mass, a.body_mass, rtol=1e-12)
    neck = [i for i in range(a.nbody) if a.body(i).name.startswith("cerv")]
    np.testing.assert_array_equal(b.body_inertia[neck], a.body_inertia[neck])
