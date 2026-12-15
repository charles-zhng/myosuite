"""Trunk muscle paths against imaged moment arms (``fix_trunk_muscle_paths``).

Gating references (two agreeing independent measurements) are in
:mod:`myosuite.biomechanics.trunk_muscle_refs`. Moment arms are checked within
one SD on the uncalibrated elastic body; the calibrated body has the same paths.
The model arm of a group is the peak-force-weighted mean over its fascicles that
cross the level, at ``qpos0``.
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

RA_ARM_DEFECT = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="g77: rectus abdominis flexion arm at L4-L5 5.73 cm (straight pubis-rib "
    "line) against McGill 1988's 10.28 +/- 2.07 and Kumar 1988's 10.6 +/- 2.8 cm",
)
ES_ARM_DEFECT = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="g77: erector spinae plus multifidus flexion arm at L4-L5 4.45 cm against "
    "McGill 1988's 5.90 +/- 0.52 and Jorgensen 2003's 5.90 +/- 0.44 cm",
)
RA_SIDE_DEFECT = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="g77: rect_abd_r attaches left of the midline and rect_abd_l right of it",
)

ERECTOR = r"^(IL_|LTp|MF_).*_r$"
RA = r"^rect_abd_r$"


def _config(body: str, fix: bool):  # noqa: ANN202
    """The uncalibrated elastic body and the default body with a group calibration
    (``ref_male_calf_elastic``: one multiplier per group keeps the peak-force weights
    of a group's arm; ``ref_male_pcsa`` sets each fascicle's own)."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    option = {"fix_trunk_muscle_paths": fix}
    if body == "elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True, **option)
    if body == "default":
        return FullbodyV2SpecConfig(
            strength_calibration="ref_male_calf_elastic", **option
        )
    raise ValueError(body)


@cache
def _model(body: str, fix: bool):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body, fix)).copy().compile()


@cache
def _arms(body: str, fix: bool) -> dict:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    return tr.level_moment_arms(_model(body, fix))


def _group_cm(body: str, fix: bool, pattern: str, level: str) -> float:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    a = _arms(body, fix)[level]
    return 100.0 * tr.group_arm(
        _model(body, fix), a["FE"], pattern, tr.crossing_mask(a)
    )


def _fixed(fix: bool, mark):  # noqa: ANN001, ANN202
    return pytest.param(fix, marks=() if fix else mark, id="on" if fix else "off")


@pytest.mark.parametrize("fix", [_fixed(False, RA_ARM_DEFECT), _fixed(True, None)])
def test_rectus_abdominis_arm_at_l4_l5_within_ct(fix: bool) -> None:
    """Flexion: the rectus is anterior, so its arm is negative in ``-dL/dq``."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = -_group_cm("elastic", fix, RA, "L4_L5")
    for ref in tr.gating(tr.RA_FE_L4L5_CM):
        assert abs(cm - ref.mean) <= ref.sd, (ref.source, round(cm, 2))


@pytest.mark.parametrize("fix", [_fixed(False, ES_ARM_DEFECT), _fixed(True, None)])
def test_erector_arm_at_l4_l5_within_imaging(fix: bool) -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = _group_cm("elastic", fix, ERECTOR, "L4_L5")
    for ref in tr.gating(tr.ES_FE_CM["L4_L5"]):
        assert abs(cm - ref.mean) <= ref.sd, (ref.source, round(cm, 2))


@pytest.mark.parametrize("fix", [_fixed(False, RA_SIDE_DEFECT), _fixed(True, None)])
def test_rectus_abdominis_on_its_own_side(fix: bool) -> None:
    """Every path point of ``rect_abd_<s>`` lies on side *s* of the pelvis (+z right)."""
    import mujoco  # noqa: PLC0415

    m = _model("elastic", fix)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pel = m.body("pelvis").id
    rot, origin = d.xmat[pel].reshape(3, 3), d.xpos[pel]
    for side, sign in (("r", 1.0), ("l", -1.0)):
        t = m.actuator_trnid[m.actuator(f"rect_abd_{side}").id, 0]
        adr, num = d.ten_wrapadr[t], d.ten_wrapnum[t]
        pts = (d.wrap_xpos.reshape(-1, 3)[adr : adr + num] - origin) @ rot
        assert np.all(sign * pts[:, 2] > 0.0), (side, pts[:, 2].round(3).tolist())


def test_calibrated_body_has_the_same_arms() -> None:
    for level in ("L1_L2", "L4_L5", "L5_S1"):
        for pat in (RA, ERECTOR):
            assert _group_cm("default", True, pat, level) == pytest.approx(
                _group_cm("elastic", True, pat, level), abs=1e-6
            )


def test_thoracic_wraps_kept() -> None:
    """The chest wrap of the upper longissimus slips lies above every lumbar via
    site, so the pass keeps it (the vias replace only the lumbar wraps)."""
    import mujoco  # noqa: PLC0415

    m = _model("elastic", True)
    for t in range(1, 6):
        for side in ("r", "l"):
            tendon = m.actuator_trnid[m.actuator(f"LTpT_T{t}_{side}").id, 0]
            adr, num = m.tendon_adr[tendon], m.tendon_num[tendon]
            geoms = [
                m.geom(m.wrap_objid[w]).name
                for w in range(adr, adr + num)
                if m.wrap_type[w] != mujoco.mjtWrap.mjWRAP_SITE
            ]
            assert f"Chest_ellipsoid_{side}" in geoms, (t, side, geoms)


def test_paths_stay_continuous() -> None:
    """No length or moment-arm jump in the single-joint sweeps of every tendon."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    result = fp.wrap_continuity(_model("elastic", True))
    assert result.metrics["n_c0_jumps"] == 0, result.details
    assert result.metrics["n_ma_sign_flips"] == 0, result.details
    assert result.metrics["n_ma_jumps"] == 0, result.details


def test_symmetry_guard_passes() -> None:
    """The builder's left/right guard (site positions, length ranges, gains)."""
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        build_fullbody_v2_spec,
        symmetry,
    )

    cfg = dataclasses.replace(_config("elastic", True), fix_symmetry=True)
    violations, _, func = symmetry.symmetry_violations(
        build_fullbody_v2_spec(cfg).compile()
    )
    assert violations == []
    # the bounds of the symmetric myo_sim build (test_fullbody_v2_p0_symmetry)
    assert func.metrics["max_abs_dma_m"] < 2e-6
    assert func.metrics["max_abs_dF_n"] < 2e-4


def test_needs_fix_symmetry() -> None:
    with pytest.raises(ValueError, match="fix_symmetry"):
        dataclasses.replace(_config("elastic", True), fix_symmetry=False)


def test_left_sites_mirror_the_right_ones_exactly() -> None:
    """Every site the pass places on a midline body (local ``z`` normal to the
    sagittal plane) is the exact mirror of its right partner, on every body."""
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    table = tm.load_table()
    names = [*table["moved_sites"], *table["new_sites"]]
    for body in ("elastic", "default"):
        m = _model(body, True)
        for name in names:
            if not name.endswith("_r"):
                continue
            r, left = m.site(name).id, m.site(name[:-2] + "_l").id
            assert m.site_bodyid[r] == m.site_bodyid[left], name
            np.testing.assert_array_equal(
                m.site_pos[left], symmetry.MIRROR @ m.site_pos[r], err_msg=name
            )


def test_left_and_right_arms_mirror() -> None:
    """Flexion arms equal and lateral-bending arms opposite for every changed pair
    (to 5 um: the source paths already differ by 1.3 um, IL_R10 at L5-S1)."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    m = _model("elastic", True)
    arms = _arms("elastic", True)
    act = {m.actuator(a).name: a for a in range(m.nu)}
    for name in tm.load_table()["muscles"]:
        if not name.endswith("_r"):
            continue
        r, lft = act[name], act[name[:-2] + "_l"]
        for lv in tr.LEVELS:
            assert arms[lv]["FE"][r] == pytest.approx(arms[lv]["FE"][lft], abs=5e-6)
            assert arms[lv]["LB"][r] == pytest.approx(-arms[lv]["LB"][lft], abs=5e-6)


def test_fibre_parameters_follow_the_table() -> None:
    """Obliques take Brown 2011's fibre length unless the path is too short, and
    every changed muscle sits at its stated normalized fibre length at ``qpos0``."""
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    m = _model("elastic", True)
    lnorm = tm.normalized_fibre_length(m)
    for name, p in tm.load_table()["muscles"].items():
        a = m.actuator(name).id
        lo, hi = m.actuator_lengthrange[a]
        r0, r1 = m.actuator_gainprm[a, 0:2]
        assert (hi - lo) / (r1 - r0) == pytest.approx(p["l_opt"], rel=1e-9), name
        assert lnorm[a] == pytest.approx(p["lnorm0"], abs=1e-6), name
        fam = tm.muscle_family(name)
        if fam in tm.OBLIQUE_FIBRE_M:
            assert p["l_opt"] <= tm.OBLIQUE_FIBRE_M[fam] + 1e-12
            if p["rule"] == "path_fibre":
                assert p["l_tendon"] == pytest.approx(0.0, abs=1e-9)
        if p["rule"] in ("measured_lnorm0", "measured_fibre"):
            assert p["lnorm0"] == pytest.approx(tm.NEUTRAL_LNORM[fam], abs=1e-9)
        elif p["rule"] in ("path_short", "path_fibre"):
            assert p["l_tendon"] == 0.0
            assert p["lnorm0"] <= tm.NEUTRAL_LNORM[fam] + 1e-9


def test_peak_forces_unchanged() -> None:
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )

    for body in ("elastic", "default"):
        off, on = _model(body, False), _model(body, True)
        for a in range(on.nu):
            assert peak_isometric_force(on, a) == pytest.approx(
                peak_isometric_force(off, a), rel=1e-9
            ), on.actuator(a).name


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    spec = build_fullbody_v2_spec(_config("elastic", True))
    once = spec.copy().compile()
    twice = tm.apply_table(spec, tm.load_table()).copy().compile()
    np.testing.assert_array_equal(once.site_pos, twice.site_pos)
    np.testing.assert_array_equal(once.wrap_objid, twice.wrap_objid)
    np.testing.assert_array_equal(once.actuator_gainprm, twice.actuator_gainprm)


OPTION_SETS = {
    "rigid_native": {"enable_v4_wraps": False, "enable_muscle_params": False},
    "neck_midfoot": {"enable_neck": True, "enable_midfoot": True},
    "flexible": {"enable_flexible_spine": True},
    "thoracic": {"enable_flexible_spine": True, "spine_thoracic": True},
    "fingers": {"enable_fingers": True, "fix_hands": True},
    "inertia": {"enable_leg_inertia": True, "enable_arm_inertia": True},
    "capsules": {
        "enable_ligaments": True,
        "enable_knee_capsule": True,
        "enable_hip_capsule": True,
    },
    "foot": {
        "fix_toe_range": True,
        "fix_windlass_pulley": True,
        "fix_forefoot_contacts": True,
    },
}


@pytest.mark.parametrize("options", list(OPTION_SETS))
def test_builds_with_other_options(options: str) -> None:
    import mujoco  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    cfg = dataclasses.replace(_config("elastic", True), **OPTION_SETS[options])
    m = build_fullbody_v2_spec(cfg).copy().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.isfinite(d.actuator_length).all()
    assert m.site("rect_abd_L4_L5_via_r").id >= 0


def test_survives_subject_scaling() -> None:
    """A 0.9x isotropic subject: the arms scale with the body."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        stature_scales,
    )

    base = _config("elastic", True)
    cfg = dataclasses.replace(base, scales=stature_scales(base, 0.9))
    m = build_fullbody_v2_spec(cfg).copy().compile()
    cm = -tr.group_arm_cm(m, RA, "L4_L5")
    ref = -_group_cm("elastic", True, RA, "L4_L5")
    assert cm == pytest.approx(0.9 * ref, rel=0.03)
