"""Erector spinae moment arms about the thoracic levels against CT and MRI.

Gating references are in :mod:`myosuite.biomechanics.trunk_muscle_refs`
(``_thoracic_es_refs``): the erector centroid distance behind the thoracic
vertebral bodies of Anderson et al. 2012 (QCT, 100 adults). The model arm of the
group is the peak-force-weighted extension arm of its fascicles (``IL_*``,
``LTp*``) that cross the level, at ``qpos0``. Every body is built from explicit
options: the uncalibrated elastic body and ``pre1214``, the default before 2026-12-14
(calibrated, other anatomy fixes off; :func:`~myosuite.tests.support.fullbody_v2_fixes.without_fixes`).
"""

from __future__ import annotations

import dataclasses
from functools import cache

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("elastic", "pre1214")
GATED = ("T7_T8", "T8_T9", "T9_T10", "T10_T11")
ERECTOR = r"^(IL_|LTp).*_r$"

SOURCE_ARMS = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="g88: with enable_thoracic_spine the erector extension arm about T7/T8, "
    "T8/T9, T9/T10 and T10/T11 is 2.40, 2.54, 2.62 and 2.64 cm (2.41, 2.57, 2.70, "
    "2.96 with fix_trunk_muscle_paths) against Anderson 2012's 4.69 +/- 0.35, 4.89 +/- "
    "0.35, 5.09 +/- 0.37 and 5.23 +/- 0.44 cm: Christophy's paths are chords across "
    "the kyphosis",
)
STANDING_LOAD = pytest.mark.xfail(
    strict=True,
    reason="g88: with fix_thoracic_erector_paths standing L4-L5 compression 1225 N "
    "(elastic; 1407 N with fix_trunk_muscle_paths) against 445-1000 N (1999 N without "
    "the option): T1/T2-T3/T4 have no measured erector distance and keep arms of "
    "2.9-3.6 cm against a gravity moment of 6-9 N m, so LTpT_T1-T3 saturate; their "
    "lumbar extension moment is cancelled by the obliques (EO6, IO1 at 0.78-0.85)",
)
FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g88: with fix_thoracic_erector_paths flexed/standing L4-L5 load "
    "1142/1225 = 0.93 (elastic) and 1151/854 = 1.35 (pre1214) against >= 2 (Wilke, "
    "Rohlmann, Nachemson): the standing load still carries the upper thoracic "
    "extension through the long erectors and the obliques (STANDING_LOAD)",
)


def _config(body: str, erector: bool, trunk: bool = False, **extra: object):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    opts = {
        "fix_lumbar_range": True,
        "enable_thoracic_spine": True,
        "enable_jrf_sensors": True,
        "fix_trunk_muscle_paths": trunk,
        **extra,
    }
    if erector:
        opts["fix_thoracic_erector_paths"] = True
    if body == "elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True, **opts)
    if body == "pre1214":
        from myosuite.tests.support.fullbody_v2_fixes import without_fixes  # noqa: PLC0415

        return without_fixes(**opts)
    if body == "rigid":
        return FullbodyV2SpecConfig.rigid(**opts)
    raise ValueError(body)


@cache
def _spec(body: str, erector: bool, trunk: bool = False) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body, erector, trunk))


@cache
def _model(body: str, erector: bool, trunk: bool = False) -> mujoco.MjModel:
    return _spec(body, erector, trunk).copy().compile()


def _group_cm(body: str, erector: bool, trunk: bool, level: str) -> float:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    m = _model(body, erector, trunk)
    a = tr.thoracic_level_moment_arms(m)[level]
    return 100.0 * tr.group_arm(m, a["FE"], ERECTOR, tr.crossing_mask(a))


def _changed() -> list[str]:
    from myosuite.core.fullbody_v2 import thoracic_erectors as te  # noqa: PLC0415

    return sorted(te.load_table()["paths"])


# ------------------------------------------------------------------ moment arms


def _cases() -> list:
    out = []
    for erector in (False, True):
        for trunk in (False, True):
            for level in GATED:
                out.append(
                    pytest.param(
                        erector,
                        trunk,
                        level,
                        marks=() if erector else SOURCE_ARMS,
                        id=f"{'on' if erector else 'off'}-{trunk}-{level}",
                    )
                )
    return out


@pytest.mark.parametrize(("erector", "trunk", "level"), _cases())
def test_erector_arm_at_thoracic_level_within_ct(
    erector: bool, trunk: bool, level: str
) -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = _group_cm("elastic", erector, trunk, level)
    for ref in tr.gating(tr.THORACIC_ES_FE_CM[level]):
        assert abs(cm - ref.mean) <= ref.sd, (level, round(cm, 2), round(ref.mean, 2))


@pytest.mark.parametrize("trunk", [False, True])
def test_routed_levels_at_their_measured_distance(trunk: bool) -> None:
    """Every routed level, gated or not (T4/T5-T6/T7 from Pai 2021 and McGill 1993
    at T4-T5, T11/T12 from Anderson's T11 and extrapolated T12), to 0.5 mm."""
    from myosuite.core.fullbody_v2 import thoracic_erectors as te  # noqa: PLC0415

    for level in te.ROUTED_LEVELS:
        cm = _group_cm("elastic", True, trunk, level)
        assert cm == pytest.approx(100.0 * te.level_target_m(level), abs=0.05), level


def test_default_body_has_the_same_arms() -> None:
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    for level in ts.LEVELS:
        assert _group_cm("pre1214", True, False, level) == pytest.approx(
            _group_cm("elastic", True, False, level), abs=1e-6
        ), level


def test_lumbar_arms_below_l1_unchanged() -> None:
    """Only thoracic sites move: the erector arms about L2/L3-L5/S1 are kept."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    off, on = _model("elastic", False), _model("elastic", True)
    a_off, a_on = tr.level_moment_arms(off), tr.level_moment_arms(on)
    for level in ("L2_L3", "L3_L4", "L4_L5", "L5_S1"):
        np.testing.assert_allclose(
            a_on[level]["FE"], a_off[level]["FE"], atol=1e-9, err_msg=level
        )


# ------------------------------------------------------------------ contract


def test_needs_enable_thoracic_spine() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    with pytest.raises(ValueError, match="enable_thoracic_spine"):
        FullbodyV2SpecConfig(enable_thoracic_spine=False)


@pytest.mark.parametrize("trunk", [False, True])
@pytest.mark.parametrize("body", BODIES)
def test_symmetry(body: str, trunk: bool) -> None:
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415

    violations, _, func = symmetry.symmetry_violations(_model(body, True, trunk))
    assert violations == []
    if trunk:
        # the bounds of the symmetric myo_sim build (test_fullbody_v2_p0_symmetry)
        assert func.metrics["max_abs_dma_m"] < 2e-6
        assert func.metrics["max_abs_dF_n"] < 2e-4
    else:
        # Christophy's own paths differ by 3.75 um of arm without the trunk pass
        _, _, ref = symmetry.symmetry_violations(_model(body, False, trunk))
        for key in ("max_abs_dma_m", "max_abs_dF_n"):
            assert func.metrics[key] <= ref.metrics[key] + 1e-9, key


def test_left_sites_mirror_the_right_ones_exactly() -> None:
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_erectors as te  # noqa: PLC0415

    table = te.load_table()
    names = [
        n for n in (*table["moved_sites"], *table["new_sites"]) if n.endswith("_r")
    ]
    for body in BODIES:
        m = _model(body, True)
        for name in names:
            r, left = m.site(name).id, m.site(name[:-2] + "_l").id
            assert m.site_bodyid[r] == m.site_bodyid[left], name
            np.testing.assert_array_equal(
                m.site_pos[left], symmetry.MIRROR @ m.site_pos[r], err_msg=name
            )


@pytest.mark.parametrize("trunk", [False, True])
@pytest.mark.parametrize("body", BODIES)
def test_fibre_length_at_neutral_kept(body: str, trunk: bool) -> None:
    """The tendon takes the change of path length: optimal fibre length and the
    normalized fibre length at ``qpos0`` are those without the option."""
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    off, on = _model(body, False, trunk), _model(body, True, trunk)
    l_off, l_on = tm.normalized_fibre_length(off), tm.normalized_fibre_length(on)
    for name in _changed():
        a, b = off.actuator(name).id, on.actuator(name).id
        assert l_on[b] == pytest.approx(l_off[a], abs=1e-9), name
        w_off = np.diff(off.actuator_lengthrange[a])[0]
        w_on = np.diff(on.actuator_lengthrange[b])[0]
        assert w_on == pytest.approx(w_off, abs=1e-12), name


def _flexed_pose(m: mujoco.MjModel, direction: int) -> np.ndarray:
    """Lumbar and thoracic masters at their limit in *direction* (couplings projected)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    q = m.qpos0.copy()
    for master, joints in (
        (asp.MASTER_JOINTS["FE"], None),
        (ts.master_joint("FE"), ts.level_joints("FE")),
    ):
        r = tn.kinematic_range(m, "FE", direction, master=master, joints=joints)
        q[m.jnt_qposadr[m.joint(master).id]] = np.radians(r["master_deg"])
    project_joint_couplings(JointCouplings.from_model(m), q)
    return q


@pytest.mark.parametrize("direction", [-1, 1], ids=["flexion", "extension"])
def test_fibre_length_within_operating_range_at_spine_limits(direction: int) -> None:
    """Over full trunk flexion and extension the changed fascicles stay inside the
    normalized range MuJoCo's force-length curve is defined on (``lmin``-``lmax``),
    on the rigid-tendon build where that range is the gain parameters'."""
    m = _model("rigid", True)
    d = mujoco.MjData(m)
    d.qpos[:] = _flexed_pose(m, direction)
    mujoco.mj_fwdPosition(m, d)
    lr = m.actuator_lengthrange
    for name in _changed():
        a = m.actuator(name).id
        r0, r1, _, _, lmin, lmax = m.actuator_gainprm[a, 0:6]
        l_opt = (lr[a, 1] - lr[a, 0]) / (r1 - r0)
        lnorm = (d.actuator_length[a] - (lr[a, 0] - r0 * l_opt)) / l_opt
        assert lmin <= lnorm <= lmax, (name, round(float(lnorm), 3), (lmin, lmax))


def test_peak_forces_unchanged() -> None:
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )

    for body in BODIES:
        off, on = _model(body, False), _model(body, True)
        for a in range(on.nu):
            assert peak_isometric_force(on, a) == pytest.approx(
                peak_isometric_force(off, a), rel=1e-9
            ), on.actuator(a).name


def test_actuators_unchanged() -> None:
    off, on = _model("pre1214", False), _model("pre1214", True)
    assert [on.actuator(a).name for a in range(on.nu)] == [
        off.actuator(a).name for a in range(off.nu)
    ]


def test_paths_stay_continuous() -> None:
    """No length or moment-arm jump in the single-joint sweeps of every tendon."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    result = fp.wrap_continuity(_model("elastic", True, True))
    assert result.metrics["n_c0_jumps"] == 0, result.details
    assert result.metrics["n_ma_sign_flips"] == 0, result.details
    assert result.metrics["n_ma_jumps"] == 0, result.details


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_erectors as te  # noqa: PLC0415

    spec = build_fullbody_v2_spec(_config("elastic", True))
    once = spec.copy().compile()
    twice = te.apply_table(spec, te.load_table()).copy().compile()
    np.testing.assert_array_equal(once.site_pos, twice.site_pos)
    np.testing.assert_array_equal(once.wrap_objid, twice.wrap_objid)
    np.testing.assert_array_equal(once.actuator_lengthrange, twice.actuator_lengthrange)


OPTION_SETS = {
    "neck_midfoot": {"enable_neck": True, "enable_midfoot": True},
    "fingers": {"enable_fingers": True, "fix_hands": True},
    "inertia": {"enable_leg_inertia": True, "enable_arm_inertia": True},
    "capsules": {"enable_knee_capsule": True, "enable_hip_capsule": True},
    "geometry": {
        "fix_trunk_muscle_paths": True,
        "fix_wrist_range": True,
        "enable_deep_hip_rotators": True,
        "enable_foot_intrinsics": True,
    },
}


@pytest.mark.parametrize("options", list(OPTION_SETS))
def test_builds_with_other_options(options: str) -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    cfg = dataclasses.replace(_config("elastic", True), **OPTION_SETS[options])
    m = build_fullbody_v2_spec(cfg).copy().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(20):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()
    assert m.site("LTpT_T1_T4_T5_via_r").id >= 0


def test_survives_subject_scaling() -> None:
    """A 0.9x isotropic subject: the thoracic arms scale with the body."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        stature_scales,
    )

    base = _config("elastic", True)
    m = (
        build_fullbody_v2_spec(
            dataclasses.replace(base, scales=stature_scales(base, 0.9))
        )
        .copy()
        .compile()
    )
    for level in GATED:
        a = tr.thoracic_level_moment_arms(m)[level]
        cm = 100.0 * tr.group_arm(m, a["FE"], ERECTOR, tr.crossing_mask(a))
        assert cm == pytest.approx(
            0.9 * _group_cm("elastic", True, False, level), rel=0.03
        )


@pytest.mark.parametrize("body", BODIES)
def test_passive_drop_is_stable(body: str) -> None:
    """5 s passive drop from 5 cm: stable, couplings held, no velocity spike."""
    from myosuite.biomechanics.fullbody_parity import rollout_stats  # noqa: PLC0415

    s = rollout_stats(_model(body, True, True), duration=5.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


# ------------------------------------------------------------- in vivo data


@pytest.mark.parametrize("body", BODIES)
def test_trunk_strength_unchanged(body: str) -> None:
    """The lumbar arms below L1 are kept, so the trunk moments move by under 1 %."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    acts = (
        "trunk_flexion",
        "trunk_extension",
        "trunk_lateral_bending",
        "trunk_axial_rotation",
    )
    on = tn.coupled_trunk_moments(_model(body, True), acts)
    off = tn.coupled_trunk_moments(_model(body, False), acts)
    for a in acts:
        assert on[a] == pytest.approx(off[a], rel=0.01), a


@pytest.mark.parametrize(
    ("body", "axis"), [(b, a) for b in BODIES for a in ("FE", "LB", "AR")]
)
def test_neutral_stiffness_thorax_to_pelvis_within_pooled_in_vivo(
    body: str, axis: str
) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    m = tn.trunk_spec(_spec(body, True), tn.is_trunk_body).compile()
    k = tn.neutral_stiffness(m, axis)
    _, lo, hi = tn.IN_VIVO_NEUTRAL_STIFFNESS_NM_PER_DEG[axis]
    assert lo <= k <= hi, (axis, round(k, 3), (lo, hi))


@cache
def _load(body: str, trunk: bool, case: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = {
        "standing": tn.LoadCase("standing"),
        # about 40 deg trunk inclination: 26 deg lumbar flexion, 14 deg pelvic tilt
        "flexed": tn.LoadCase("flexed", 26.0, 14.0),
    }
    m = tn.trunk_spec(_spec(body, True, trunk), tn.is_trunk_body).compile()
    return tn.lumbar_load(m, cases[case])["compression_n"]


@pytest.mark.parametrize(
    ("body", "trunk"),
    [
        pytest.param("elastic", False, marks=STANDING_LOAD, id="elastic"),
        pytest.param("elastic", True, marks=STANDING_LOAD, id="elastic-trunk"),
        pytest.param("pre1214", False, id="pre1214"),
        pytest.param("pre1214", True, id="pre1214-trunk"),
    ],
)
def test_standing_l4_l5_compression_within_measured(body: str, trunk: bool) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, trunk, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize(
    ("body", "trunk"),
    [
        pytest.param(b, t, marks=FLEXED_RATIO, id=f"{b}{'-trunk' if t else ''}")
        for b in BODIES
        for t in (False, True)
    ],
)
def test_flexed_over_standing_l4_l5_load(body: str, trunk: bool) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, trunk, "flexed") / _load(body, trunk, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))
