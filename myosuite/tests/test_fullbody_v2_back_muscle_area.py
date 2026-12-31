"""Size of the back muscles of ``myofullbody_v2`` against MRI of young adults.

Areas per vertebra: :mod:`myosuite.biomechanics.back_muscle_refs`. ``default`` is the
default body.
"""

from __future__ import annotations

from functools import cache

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import back_muscle_refs as br

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

TOO_SMALL = pytest.mark.xfail(
    strict=True,
    reason="g159: the default body's back muscles are 3.6 / 4.8 / 6.9 / 8.4 / 7.7 / 5.3 / "
    "6.7 / 9.1 / 9.6 / 13.6 cm2 per side at T8-L5 against 13.3 / 15.4 / 16.5 / 18.6 / 20.9 "
    "/ 25.7 / 28.2 / 28.2 / 22.0 / 7.6 cm2 in young adults (Marras 2001, McGill 1993, "
    "Pai 2021)",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return FullbodyV2SpecConfig(enable_jrf_sensors=True)


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    return compile_spec(_spec(body))


def _force_per_area(body: str) -> float:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"]["ref_male_pcsa"]
    return float(rec["pcsa_specific_tension"]["trunk"])


@cache
def _areas(body: str) -> tuple[list[str], np.ndarray]:
    return br.area_per_vertebra(_model(body), _force_per_area(body))


@pytest.mark.parametrize("vertebra", br.MEASURED)
@pytest.mark.parametrize("body", [pytest.param("default", marks=TOO_SMALL)])
def test_area_within_young_adults(body: str, vertebra: str) -> None:
    cm2 = _areas(body)[1].sum(1)[br.VERTEBRAE.index(vertebra)]
    lo, hi = br.band_cm2(vertebra)
    assert lo - 0.05 <= cm2 <= hi + 0.05, (round(cm2, 1), round(lo, 1), round(hi, 1))
