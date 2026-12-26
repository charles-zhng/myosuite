"""Holding the trunk bent forward: L4-L5 load and back-muscle effort of the default body.

Least-effort static optimisation in the measured posture (pelvis, lumbar and thoracic
flexion, arms hanging) against disc pressure and EMG. Sources, samples, grades and limits
are in :mod:`myosuite.biomechanics.forward_bend_refs`. The load limits come from disc
pressures, the model value is the net joint force.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

CAUSE = (
    "the long erectors that run on to the sacrum also hold the thorax, whose own "
    "extensors have under half the measured cross-section; an ideal 15 N m extensor "
    "confined to the thorax brought the four values inside their limits (computed before "
    "the paths of the two lowest transversospinalis fascicles were corrected)"
)


def _xfail(what: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, reason=f"g152: {what}: {CAUSE}")


@cache
def _held(t1_deg: float) -> dict[str, float]:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    spec = build_fullbody_v2_spec(FullbodyV2SpecConfig(enable_jrf_sensors=True))
    out = fb.held_bend(spec, t1_deg)
    assert out["status"] == "solved"
    return out


def _full_flexion() -> float:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    return fb.FULL_FLEXION["t1"].mean


def test_split_reaches_the_measured_full_flexion() -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    split = fb.measured_split(_full_flexion())
    for part, deg in zip(("lumbar", "thoracic", "pelvis"), split, strict=True):
        assert deg == pytest.approx(fb.FULL_FLEXION[part].mean, abs=0.2), part


@pytest.mark.parametrize(
    "t1_deg",
    [
        pytest.param(
            30.0, marks=_xfail("L4-L5 load 962/838 N = 1.15 at 30 deg, 1.6-3.6")
        ),
        pytest.param(
            40.0, marks=_xfail("L4-L5 load 1143/838 N = 1.36 at 40 deg, at least 2")
        ),
    ],
)
def test_l4_l5_load_over_standing(t1_deg: float) -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    ratio = _held(t1_deg)["compression_n"] / _held(0.0)["compression_n"]
    lo, hi = fb.PRESSURE_RATIO_LIMITS[t1_deg]
    assert lo <= ratio <= hi, round(ratio, 2)


@pytest.mark.parametrize(
    ("posture", "t1_deg"),
    [
        pytest.param(
            "standing", 0.0, marks=_xfail("erectors at 8.04 % standing, at most 8 %")
        ),
        pytest.param(
            "40 deg", 40.0, marks=_xfail("erectors at 28.9 % at 40 deg, 2.3-23.1 %")
        ),
        ("full flexion", None),
    ],
)
def test_lumbar_erector_activation(posture: str, t1_deg: float | None) -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    held = _held(_full_flexion() if t1_deg is None else t1_deg)
    lo, hi = fb.ERECTOR_SHARE_LIMITS[posture]
    assert lo <= held["erector_activation"] <= hi, round(held["erector_activation"], 4)


def test_erectors_are_active_before_the_measured_onset_of_silence() -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    t1_deg = 73.0
    lumbar = fb.measured_split(t1_deg)[0]
    assert lumbar == pytest.approx(fb.SILENCE_LUMBAR_LIMITS_DEG[0], abs=0.5)
    _, silent = fb.ERECTOR_SHARE_LIMITS["full flexion"]
    assert _held(t1_deg)["erector_activation"] > silent
