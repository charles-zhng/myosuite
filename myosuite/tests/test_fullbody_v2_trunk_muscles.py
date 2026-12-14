"""Trunk muscle paths against imaged moment arms (``fix_trunk_muscle_paths``).

Gating references (two agreeing independent measurements) are in
:mod:`myosuite.biomechanics.trunk_muscle_refs`. Moment arms are checked within
one SD on the uncalibrated elastic body; the calibrated body has the same paths.
The model arm of a group is the peak-force-weighted mean over its fascicles that
cross the level, at ``qpos0``.
"""

from __future__ import annotations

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
    """The two evaluation bodies, built from explicit options."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    option = {"fix_trunk_muscle_paths": True} if fix else {}
    if body == "elastic":
        return FullbodyV2SpecConfig(enable_elastic_muscles=True, **option)
    return strength_variant(
        "ref_male_calf_elastic",
        FullbodyV2SpecConfig(
            enable_elastic_muscles=True,
            fix_toe_range=True,
            fix_windlass_pulley=True,
            **option,
        ),
    )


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


@pytest.mark.parametrize("fix", [_fixed(False, RA_ARM_DEFECT)])
def test_rectus_abdominis_arm_at_l4_l5_within_ct(fix: bool) -> None:
    """Flexion: the rectus is anterior, so its arm is negative in ``-dL/dq``."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = -_group_cm("elastic", fix, RA, "L4_L5")
    for ref in tr.gating(tr.RA_FE_L4L5_CM):
        assert abs(cm - ref.mean) <= ref.sd, (ref.source, round(cm, 2))


@pytest.mark.parametrize("fix", [_fixed(False, ES_ARM_DEFECT)])
def test_erector_arm_at_l4_l5_within_imaging(fix: bool) -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = _group_cm("elastic", fix, ERECTOR, "L4_L5")
    for ref in tr.gating(tr.ES_FE_CM["L4_L5"]):
        assert abs(cm - ref.mean) <= ref.sd, (ref.source, round(cm, 2))


@pytest.mark.parametrize("fix", [_fixed(False, RA_SIDE_DEFECT)])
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
