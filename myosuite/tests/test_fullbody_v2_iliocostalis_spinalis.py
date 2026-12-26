"""Iliocostalis thoracis and spinalis thoracis of ``myofullbody_v2``.

Christophy 2012's torso has neither. Bayoglu et al. 2017 dissected both in one small
old man (79 yr, 154 cm, 51 kg); the reference man (25 yr, 170 cm, 84.3 kg) should
have at least that man's cross-section at every thoracic disc.
"""

from __future__ import annotations

import re
from functools import cache

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import thoracic_extensor_refs as refs

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

PATTERNS = {
    "iliocostalis_thoracis": r"^ICT_.*_r$",
    "spinalis_thoracis": r"^SPT_.*_r$",
}
ABSENT = pytest.mark.xfail(
    strict=True,
    reason="g155: the default body has no iliocostalis or spinalis thoracis: 0 cm2 per "
    "side at every thoracic disc against up to 0.57 and 0.71 cm2 in a 51 kg man of "
    "79 yr (Bayoglu 2017)",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return {"default": FullbodyV2SpecConfig(enable_jrf_sensors=True)}[body]


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    return _spec(body).copy().compile()


def _sigma() -> float:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"]["ref_male_pcsa"]
    return float(rec["pcsa_specific_tension"]["trunk"])


def _disc_cm2(body: str, pattern: str) -> np.ndarray:
    """Summed PCSA [cm2] of the right actuators matching *pattern* at each thoracic disc."""
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        thoracic_level_moment_arms,
    )
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    m = _model(body)
    arms = thoracic_level_moment_arms(m)
    rx = re.compile(pattern)
    ids = [a for a in range(m.nu) if rx.match(m.actuator(a).name)]
    return np.array(
        [
            sum(
                peak_isometric_force(m, a) for a in ids if abs(arms[lv]["FE"][a]) > 1e-6
            )
            for lv in ts.LEVELS
        ]
    ) / float(_sigma())


@pytest.mark.parametrize("muscle", PATTERNS)
@pytest.mark.parametrize("body", [pytest.param("default", marks=ABSENT)])
def test_area_at_least_the_dissected_mans(body: str, muscle: str) -> None:
    model = _disc_cm2(body, PATTERNS[muscle])
    cadaver = np.array(refs.dissected_disc_cm2(muscle))
    assert (model >= cadaver).all(), dict(model=model.round(2), cadaver=cadaver)
