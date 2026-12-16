"""Thoracic transversospinalis and the quiet-standing L4-L5 load of the current default.

Gating references (sources, samples and spreads in
:mod:`myosuite.biomechanics.thoracic_extensor_refs` and
:mod:`myosuite.biomechanics.trunk_neck_refs`):

* transversospinalis (TS) area per side at T7-T11 (Anderson 2012, QCT, 100 adults;
  Pai 2021 agrees at T8 and T9) and its centroid distance behind the vertebral
  body, averaged over the two vertebrae of a disc for the moment arm;
* erector spinae with TS at T8 and T9 in young adults (Marras 2001 and Pai 2021);
* standing L4-L5 compression (445-1000 N) and the flexed/standing ratio (>= 2).

The model area of a slice through a vertebra is the mean, over its two discs, of the
summed PCSA (peak force over the record's trunk specific tension) of the right
fascicles crossing the disc.
``default`` is the current default body (with joint-load sensors).
"""

from __future__ import annotations

import re
from functools import cache

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("default",)

STANDING_LOAD = pytest.mark.xfail(
    strict=True,
    reason="g126: the default (ref_male_pcsa) has standing L4-L5 compression 1585.5 N "
    "against 445-1000 N (Wilke's converted 594 N - 25 % to Sato's 800 N + 25 %): gravity "
    "needs 5.7-12.2 N m of extension at T1/T2-T11/T12, the only muscles crossing T1-T5 "
    "are the longissimus slips LTpT_T1-T5 (peak 0.8-11.4 N m per level), whose paths "
    "run on into the lumbar spine, where the psoas and obliques cancel their extension",
)
FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g126: the default has flexed/standing L4-L5 load 1524/1586 = 0.96 against "
    ">= 2 (Wilke, Rohlmann, Nachemson): the standing load is inflated (STANDING_LOAD)",
)
NO_TS = pytest.mark.xfail(
    strict=True,
    reason="g126: the default has no thoracic transversospinalis (Christophy's "
    "multifidus starts at L1): 0 cm2 per side at T7-T11 against Anderson 2012's "
    "2.4-2.9 cm2 (SEE 0.5-0.6; Pai 2021 2.3 and 2.6 at T8, T9)",
)
PARASPINAL = pytest.mark.xfail(
    strict=True,
    reason="g126: the default's erector fascicles through T8 and T9 have 2.69 and 3.58 "
    "cm2 per side (peak force / 99.03 N/cm2) against 12.96 +/- 2.1 and 13.91 +/- 2.5 cm2 "
    "of erector spinae with transversospinalis in young men (Marras 2001; Pai 2021 13.3, "
    "14.7): the longissimus slips are small at their thoracic bellies and iliocostalis "
    "thoracis and spinalis are absent",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return {
        "default": FullbodyV2SpecConfig(enable_jrf_sensors=True),
    }[body]


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    return _spec(body).copy().compile()


@cache
def _trunk_model(body: str) -> mujoco.MjModel:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    return tn.trunk_spec(_spec(body), tn.is_trunk_body).compile()


@cache
def _load(body: str, case: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = {
        "standing": tn.LoadCase("standing"),
        # about 40 deg trunk inclination: 26 deg lumbar flexion, 14 deg pelvic tilt
        "flexed": tn.LoadCase("flexed", 26.0, 14.0),
    }
    return tn.lumbar_load(_trunk_model(body), cases[case])["compression_n"]


def _sigma() -> float:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"]["ref_male_pcsa"]
    return float(rec["pcsa_specific_tension"]["trunk"])


def _disc_cm2(body: str, level: str, pattern: str) -> float:
    """Summed PCSA [cm2] of the right actuators matching *pattern* that cross *level*."""
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        thoracic_level_moment_arms,
    )

    m = _model(body)
    arms = thoracic_level_moment_arms(m)[level]["FE"]
    rx = re.compile(pattern)
    f = [
        peak_isometric_force(m, a)
        for a in range(m.nu)
        if abs(arms[a]) > 1e-6 and rx.match(m.actuator(a).name)
    ]
    return float(np.sum(f)) / _sigma()


def _slice_cm2(body: str, k: int, pattern: str) -> float:
    """Area of the slice through thoracic vertebra *k* (2-11): the mean of the summed
    PCSA crossing its upper and its lower disc (a fascicle ending on the vertebra
    counts by half)."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    up, down = ts.LEVELS[k - 2], ts.LEVELS[k - 1]
    return 0.5 * (_disc_cm2(body, up, pattern) + _disc_cm2(body, down, pattern))


def _marked(body: str, mark: pytest.MarkDecorator | None) -> object:
    return pytest.param(body, marks=mark or (), id=body)


# ------------------------------------------------------------- in vivo data


@pytest.mark.parametrize("body", [_marked("default", STANDING_LOAD)])
def test_standing_l4_l5_compression_within_measured(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize("body", [_marked("default", FLEXED_RATIO)])
def test_flexed_over_standing_l4_l5_load(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, "flexed") / _load(body, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))


TS_GATED = (7, 8, 9, 10, 11)
"""Vertebrae with a gating TS area (Anderson 2012's measured thoracic levels)."""


@pytest.mark.parametrize("k", TS_GATED)
@pytest.mark.parametrize("body", [_marked("default", NO_TS)])
def test_transversospinalis_area_within_measured(body: str, k: int) -> None:
    from myosuite.biomechanics.thoracic_extensor_refs import TS_REFS  # noqa: PLC0415

    cm2 = _slice_cm2(body, k, r"^TS_.*_r$")
    for ref in TS_REFS["csa"][k]:
        if ref.grade == "gating":
            assert abs(cm2 - ref.mean) <= ref.sd, (k, round(cm2, 2), round(ref.mean, 2))


@pytest.mark.parametrize("k", (8, 9))
@pytest.mark.parametrize("body", [_marked("default", PARASPINAL)])
def test_paraspinal_area_within_young_adults(body: str, k: int) -> None:
    from myosuite.biomechanics.thoracic_extensor_refs import (  # noqa: PLC0415
        PARASPINAL_CSA_CM2,
    )

    cm2 = _slice_cm2(body, k, r"^(IL_|LTp|TS_).*_r$")
    for ref in PARASPINAL_CSA_CM2[k]:
        assert abs(cm2 - ref.mean) <= ref.sd, (k, round(cm2, 2), round(ref.mean, 2))
