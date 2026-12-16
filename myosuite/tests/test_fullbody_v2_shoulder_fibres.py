"""Shoulder optimal fibre lengths against measured architecture (gating references only).

The references are :data:`~myosuite.biomechanics.upper_limb_refs.SHOULDER_FIBRE_REFS`:
a muscle gates when two independent means agree (their mean +/- 2 SE intervals
overlap); the model, a mean person, passes when its ``L0`` lies within 2 SE of the
mean of at least one of them.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("default",)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return FullbodyV2SpecConfig()


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(_config(body)))


def _l0_mm(model, name: str) -> float:  # noqa: ANN001
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    return 1e3 * ul.muscle_architecture(model, (name,))[name]["l_opt_m"]


def test_gating_muscles_are_the_agreeing_ones() -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    assert ul.gating_shoulder_fibres() == ("SUBSC", "SUPSP", "INFSP")


@pytest.mark.parametrize("side", ("", "_l"))
@pytest.mark.parametrize("muscle", ("SUBSC", "SUPSP", "INFSP"))
@pytest.mark.parametrize("body", BODIES)
def test_optimal_fibre_length_within_measured_mean(
    body: str, muscle: str, side: str
) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.SHOULDER_FIBRE_REFS[muscle]
    l0 = _l0_mm(_model(body), muscle + side)
    bands = [r.mean_band() for r in refs]
    assert any(lo <= l0 <= hi for lo, hi in bands), (
        body,
        muscle + side,
        round(l0, 1),
        [tuple(round(x, 1) for x in b) for b in bands],
    )
