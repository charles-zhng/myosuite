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
    if body == "without":
        return FullbodyV2SpecConfig(enable_neck=neck, fix_spine_passive=False)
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
    """With the factor, the coupled thoracic column's springs turn Liebsch's intact
    T1-T12 range at +/- 2 N m; the factor stiffens (Zhang's specimens had no ribs)."""
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data.thoracic_params import (  # noqa: PLC0415
        load_thoracic_params,
    )

    for axis in AXES:
        r = spp.rib_cage_factor(axis)
        shares = load_thoracic_params().shares(axis)

        def column(
            t: float, r: float = r, shares: dict = shares, axis: str = axis
        ) -> float:
            return sum(
                s
                * spp.spring_moment(
                    spp.level_polynomial(
                        axis, lv, factor=r if lv in spp.RIB_LEVELS else 1.0
                    ),
                    s * t,
                )
                for lv, s in shares.items()
            )

        hi = brentq(lambda t: column(t) - 2.0, 0.0, 3.0)
        lo = brentq(lambda t: column(t) + 2.0, -3.0, 0.0)
        span = math.degrees(hi - lo)
        assert span == pytest.approx(spp.LIEBSCH2017_INTACT_DEG[axis], abs=1e-6)
        assert 1.0 < r < 3.0, (axis, r)


# ------------------------------------------------------------------ per level

BODIES = ("without", "default")


def _xfail(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, reason=reason)


WITHOUT_FAILS = {
    ("lumbar", "FE"): _xfail(
        "g117: L4-L5 extension 4.51 deg at 7.5 N m against Zhang's 2.98 (x1.51): "
        "Yamamoto 1989's 10 N m point gives the softer extension"
    ),
    ("floating", "FE"): _xfail(
        "g117: T11-T12 flexion-extension 1.30 deg at 5 N m against Zhang's 2.40 "
        "(x0.54): the lumped rib-cage stiffness K / share also stiffens the "
        "floating-rib levels"
    ),
    ("floating", "AR"): _xfail(
        "g117: T11-T12 axial rotation 1.55 deg at 5 N m against Zhang's 2.34 (x0.66)"
    ),
    ("rib", "FE"): _xfail(
        "g117: K / share puts the stiffness where the in vivo share is small: "
        "rotation over Zhang x rib factor 0.25-0.53 at T1-T4 and T5-T6, 1.52-1.88 "
        "at T9-T11 (5 N m)"
    ),
    ("rib", "LB"): _xfail(
        "g117: rotation over Zhang x rib factor 0.50 (T1-T2), 0.61 (T5-T6), "
        "1.66-1.75 (T3-T4, T7-T8, T10-T11) at 5 N m"
    ),
    ("rib", "AR"): _xfail(
        "g117: rotation over Zhang x rib factor 0.41 (T1-T2), 0.60 (T3-T4), "
        "2.0 (T10-T11) at 5 N m"
    ),
    ("cervical", "FE"): _xfail(
        "g117: the neck source's linear bushings (7.8-27.5 N m/rad): rotation over "
        "Zhang at 1.5 N m 1.65-2.42 at C0-C3, 0.38-0.59 at C3-C4 and C5-C6"
    ),
    ("cervical", "LB"): _xfail(
        "g117: rotation over Zhang at 1.5 N m 2.05-2.63 at C0-C2 and C7-T1, 0.59 "
        "at C3-C4"
    ),
    ("cervical", "AR"): _xfail(
        "g117: rotation over Zhang at 1.5 N m 1.75-8.9 at every level except "
        "C1-C2 (0.62)"
    ),
}
"""Strict expected failures of the body without ``fix_spine_passive`` (the default
before 2026-12-16; measured, job 2981149)."""


def _cases(region: str) -> list[object]:
    out = []
    for axis in AXES:
        mark = WITHOUT_FAILS.get((region, axis))
        out.append(pytest.param("without", axis, marks=mark or ()))
        out.append(pytest.param("default", axis))
    return out


@pytest.mark.parametrize(("body", "axis"), _cases("lumbar"))
def test_lumbar_levels_follow_zhang(body: str, axis: str) -> None:
    _check(_ratios(_model(body), axis, LUMBAR))


@pytest.mark.parametrize(("body", "axis"), _cases("floating"))
def test_floating_rib_levels_follow_zhang(body: str, axis: str) -> None:
    _check(_ratios(_model(body), axis, FLOATING))


@pytest.mark.parametrize(("body", "axis"), _cases("rib"))
def test_rib_levels_follow_zhang_with_rib_cage(body: str, axis: str) -> None:
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    levels = spp.RIB_LEVELS
    _check(_ratios(_model(body), axis, levels, spp.rib_cage_factor(axis)))


@pytest.mark.parametrize(("body", "axis"), _cases("cervical"))
def test_cervical_levels_follow_zhang(body: str, axis: str) -> None:
    from myosuite.core.fullbody_v2.data.neck_params import LEVELS  # noqa: PLC0415

    _check(_ratios(_model(body, neck=True), axis, tuple(reversed(LEVELS))))


# ------------------------------------------------------------------ the option


def test_option_needs_an_articulated_lumbar_spine() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    with pytest.raises(ValueError, match="fix_spine_passive"):
        FullbodyV2SpecConfig.rigid(fix_spine_passive=True)
    with pytest.raises(ValueError, match="spine_passive_preload"):
        FullbodyV2SpecConfig(fix_spine_passive=True, spine_passive_preload=-1.0)


def test_option_changes_only_the_level_springs() -> None:
    """Same joints, ranges, couplings, masses and actuators; only level springs differ."""
    from myosuite.core.fullbody_v2 import spine_passive as sp  # noqa: PLC0415

    a, b = _model("without"), _model("default")
    levels = {a.joint(n).id for n in sp.level_hinges(a).values()}
    for field in (
        "jnt_range",
        "jnt_qposadr",
        "dof_damping",
        "body_mass",
        "eq_data",
        "actuator_gainprm",
    ):
        np.testing.assert_array_equal(
            getattr(a, field), getattr(b, field), err_msg=field
        )
    other = np.array([j not in levels for j in range(a.njnt)])
    np.testing.assert_array_equal(a.jnt_stiffness[other], b.jnt_stiffness[other])
    assert len(levels) == 3 * (5 + 12)
    assert not np.allclose(
        a.jnt_stiffness[sorted(levels)], b.jnt_stiffness[sorted(levels)]
    )


def test_preload_adds_zhang_compression_term() -> None:
    """``spine_passive_preload`` adds ``Cf F`` with ``F`` the weight above the level."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import spine_passive as sp  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data import spine_passive_params as spp  # noqa: PLC0415

    cfg = FullbodyV2SpecConfig(fix_spine_passive=True, spine_passive_preload=1.0)
    m = build_fullbody_v2_spec(cfg).copy().compile()
    weight = sp.weight_above(m, "L4_L5_FE")
    assert 300.0 < weight < 0.7 * m.body_mass.sum() * 9.81
    k1 = spp.level_polynomial("FE", "L4_L5", weight)[0]
    assert m.jnt_stiffness[m.joint("L4_L5_FE").id] == pytest.approx(k1)
    assert k1 > _model("default").jnt_stiffness[_model("default").joint("L4_L5_FE").id]


# ------------------------------------------------------------------ neck strength

CATENACCIO_FAILS = {
    "extension": _xfail(
        "g117: 330 N at the occipital pad (55.7 N m at C7-T1, lever 0.169 m) against "
        "Catenaccio's 224 +/- 69 N (84 men), 240 +/- 74 scaled by mass: +1.2 SD; the "
        "same body meets Vasavada 2001's 54.7 +/- 11.6 N m, which Catenaccio's men "
        "do not reach (about 38 N m)"
    ),
    "lateral_bending": _xfail(
        "g117: 255 N above the ear (50.6 N m) against 136 +/- 56 N, 146 +/- 60 scaled: "
        "+1.8 SD (Vasavada's lateral bending is also exceeded, +1.4 SD)"
    ),
}


@pytest.mark.parametrize(
    "direction",
    [
        pytest.param(d, marks=CATENACCIO_FAILS[d]) if d in CATENACCIO_FAILS else d
        for d in ("extension", "flexion", "lateral_bending")
    ],
)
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
