"""Reproduction: the rigid-tendon v2 bodies give semimembranosus a fibre twice the measured length.

Ward et al. 2009 (Clin Orthop Relat Res 467:1074, Table 3; 19 cadavers, fibre length
normalised to 2.7 um sarcomeres) measured the hamstrings' optimal fibre length. Rajagopal
et al. 2016, and with it the elastic v2 legs, use these values. The rigid v2 legs keep
myo_sim's refitted ``L0`` (``myosuite/core/fullbody_v2/leg_architecture.py``), which for
semimembranosus is about 121 mm against the measured 69 +/- 18 mm.

A model value counts as measured when it lies within two standard deviations of Ward's mean.
The semimembranosus checks on the rigid bodies are strict expected failures; bringing the
fibre back into range turns them into unexpected passes. The other hamstrings, the elastic
body and the opt-in OpenSim leg architecture are controls that pass.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

WARD2009_FIBRE_CM = {
    "semiten_r": (19.30, 4.12),
    "semimem_r": (6.90, 1.83),
    "bflh_r": (9.76, 2.62),
    "bfsh_r": (11.03, 2.06),
}
"""Ward et al. 2009, Table 3: optimal fibre length, mean and SD [cm]."""

RIGID = ("rigid", "native", "calibrated")
BODIES = (*RIGID, "calibrated_elastic", "default", "rigid_opensim_leg_architecture")


@cache
def _fibre_lengths_m(body: str) -> dict[str, float]:
    """Optimal fibre length [m] of the right hamstrings of one body."""
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        native_v2_config,
    )
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = {
        "rigid": FullbodyV2SpecConfig.rigid,
        "default": FullbodyV2SpecConfig,
        "native": native_v2_config,
        "calibrated": lambda: strength_variant("ref_male_rigid"),
        "calibrated_elastic": lambda: strength_variant("ref_male_elastic"),
        "rigid_opensim_leg_architecture": lambda: FullbodyV2SpecConfig.rigid(
            enable_opensim_leg_architecture=True
        ),
    }[body]()
    model = build_fullbody_v2_spec(cfg).compile()
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for name in WARD2009_FIBRE_CM:
        a = model.actuator(name).id
        if elastic[a]:
            out[name] = float(em.ElasticMuscleParams.from_model(model, [a]).l_opt[0])
        else:
            lo, hi = model.actuator_lengthrange[a]
            r0, r1 = model.actuator_gainprm[a, 0:2]
            out[name] = float((hi - lo) / (r1 - r0))
    return out


def _cases() -> list:
    cases = []
    for body in BODIES:
        for muscle in WARD2009_FIBRE_CM:
            marks = ()
            if muscle == "semimem_r" and body in RIGID:
                marks = pytest.mark.xfail(
                    strict=True,
                    reason="g49: rigid-body semimembranosus fibre is ~1.75x Ward 2009",
                )
            cases.append(pytest.param(body, muscle, marks=marks, id=f"{body}-{muscle}"))
    return cases


@pytest.mark.parametrize(("body", "muscle"), _cases())
def test_hamstring_optimal_fibre_length_within_ward2009(body: str, muscle: str) -> None:
    mean, sd = WARD2009_FIBRE_CM[muscle]
    cm = 100.0 * _fibre_lengths_m(body)[muscle]
    assert abs(cm - mean) <= 2.0 * sd, (body, muscle, round(cm, 2), mean, sd)
