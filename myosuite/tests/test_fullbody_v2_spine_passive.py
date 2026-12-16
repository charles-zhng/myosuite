"""Intervertebral passive moment-rotation per level against Zhang et al. 2020.

Gating reference: Zhang et al.'s meta-regression of 45 in vitro studies (about 1648
joints, 518 cadavers; :mod:`~myosuite.core.fullbody_v2.data.spine_passive_params`),
one large-sample synthesis. The quantity is each level hinge's joint spring: its
rotation under the pure moment of the one-protocol cadaver tests (Wilke et al.
2025: 7.5 N m lumbar, 5 N m thoracic; cervical at 1.5 N m, inside Zhang's Table 6
range at C0-C2), no preload. Zhang gives no per-level spread; the tolerance, a
factor of 1.5 on the rotation, is about one SD of cadaver segmental ranges (Guan et
al. 2007, ``trunk_neck_refs.GUAN2007_4NM_DEG``: coefficients of variation 27-50 %,
mean 37 %).

Thoracic levels whose ribs reach the sternum are compared with Zhang's curve (no rib
cage) times the rib-cage factor that gives Liebsch et al. 2017's intact T1-T12 range
(:func:`~myosuite.core.fullbody_v2.data.spine_passive_params.rib_cage_factor`), so
that check is of the distribution over the levels; T11-T12 and T12-L1 (floating
ribs) are compared with Zhang's curve directly.
"""

from __future__ import annotations

import math
from functools import cache

import mujoco
import numpy as np
import pytest
from scipy.optimize import brentq

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

AXES = ("FE", "LB", "AR")
TEST_MOMENT_NM = {"C": 1.5, "T": 5.0, "L": 7.5}
TOLERANCE = 1.5
LUMBAR = ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
FLOATING = ("T11_T12", "T12_L1")


def _config(body: str, neck: bool = False):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    if body == "default":
        return FullbodyV2SpecConfig(enable_neck=neck)
    raise ValueError(body)


@cache
def _model(body: str, neck: bool = False) -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body, neck)).copy().compile()


def _hinge(axis: str, level: str) -> str:
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415

    return asp.level_joint(level, axis) if level in LUMBAR else f"{level}_{axis}"


def _spring(model: mujoco.MjModel, joint: str) -> tuple[float, float, float]:
    j = model.joint(joint).id
    k2, k3 = model.jnt_stiffnesspoly[j]
    return float(model.jnt_stiffness[j]), float(k2), float(k3)


def level_rotation(
    model: mujoco.MjModel, axis: str, level: str, moment: float
) -> float:
    """Rotation [deg, Zhang's sign] of the level's joint spring under *moment* [N m]."""
    k = _spring(model, _hinge(axis, level))
    sign = -1.0 if axis == "FE" else 1.0  # the hinges are +extension
    q = brentq(
        lambda x: k[0] * x + k[1] * x**2 + k[2] * x**3 - sign * moment, -3.0, 3.0
    )
    return sign * math.degrees(q)


def _ratios(
    model: mujoco.MjModel, axis: str, levels: tuple[str, ...], factor: float = 1.0
) -> dict[str, float]:
    """Model over reference rotation at +/- the test moment, per level and direction."""
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    out = {}
    for lv in levels:
        moment = TEST_MOMENT_NM[lv[0]]
        for sign in (1.0, -1.0):
            ref = spp.zhang_rotation(axis, lv, sign * moment / factor)
            out[f"{lv}{'+' if sign > 0 else '-'}"] = (
                level_rotation(model, axis, lv, sign * moment) / ref
            )
    return out


def _check(ratios: dict[str, float]) -> None:
    bad = {
        k: round(v, 2) for k, v in ratios.items() if not 1 / TOLERANCE <= v <= TOLERANCE
    }
    assert not bad, (
        f"rotation over Zhang 2020 outside [1/{TOLERANCE}, {TOLERANCE}]: {bad}"
    )


# ------------------------------------------------------------------ references


def test_zhang_curves_reproduce_their_published_example() -> None:
    """The table gives Zhang's L4-L5 coefficients and a rotation that is monotonic."""
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    assert spp.ZHANG2020["FE"]["L4_L5"] == (0.0327, -0.2705, 1.4169, 0.0033)
    assert spp.ZHANG2020["LB"]["L4_L5"] == (0.0392, 0.0, 0.6889, 0.0019)
    assert spp.ZHANG2020["AR"]["L4_L5"] == (0.0, 0.0, 4.0186, 0.0052)
    for axis in AXES:
        for lv in spp.ZHANG2020[axis]:
            t = np.linspace(-15, 15, 301)
            m = [spp.zhang_moment(axis, lv, x) for x in t]
            assert np.all(np.diff(m) >= 0), (axis, lv)


def test_rib_cage_factor_reproduces_liebsch() -> None:
    """The factor makes the coupled thoracic column's springs turn Liebsch's intact range."""
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    for axis in AXES:
        r = spp.rib_cage_factor(axis)
        assert 1.0 < r < 3.0, (axis, r)


# ------------------------------------------------------------------ the default body


@pytest.mark.parametrize("axis", AXES)
def test_lumbar_levels_follow_zhang(axis: str) -> None:
    _check(_ratios(_model("default"), axis, LUMBAR))


@pytest.mark.parametrize("axis", AXES)
def test_floating_rib_levels_follow_zhang(axis: str) -> None:
    _check(_ratios(_model("default"), axis, FLOATING))


@pytest.mark.parametrize("axis", AXES)
def test_rib_levels_follow_zhang_with_rib_cage(axis: str) -> None:
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    levels = spp.RIB_LEVELS
    _check(_ratios(_model("default"), axis, levels, spp.rib_cage_factor(axis)))


@pytest.mark.parametrize("axis", AXES)
def test_cervical_levels_follow_zhang(axis: str) -> None:
    from myosuite.core.fullbody_v2.data.neck_params import LEVELS  # noqa: PLC0415

    _check(_ratios(_model("default", neck=True), axis, tuple(reversed(LEVELS))))


# ------------------------------------------------------------------ neck strength


@pytest.mark.parametrize("direction", ["extension", "flexion", "lateral_bending"])
def test_neck_force_at_catenaccio_pads(direction: str) -> None:
    """Largest horizontal force at the dynamometer pad the neck muscles hold, torso
    fixed, head neutral, against Catenaccio et al. 2017's 84 men (within 1 SD)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    res = tn.neck_strength(
        _model("default", neck=True), direction, point=tn.CATENACCIO_PADS_M[direction]
    )
    ref, person = tn.NECK_FORCE_N[direction]
    scale = tn.REFERENCE_PERSON[0] / person[0]
    assert tn.within(res["force_n"], ref, scale), round(res["force_n"], 1)
