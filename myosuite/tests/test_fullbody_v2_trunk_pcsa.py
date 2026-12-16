"""Trunk muscle cross-sections against in-vivo MRI of young men.

References: :mod:`myosuite.biomechanics.trunk_pcsa_refs` (Marras et al. 2001 and Riem
et al. 2026, carried to the reference person). Only the gating group (the rectus
abdominis, whose two estimates agree) is checked. The model's cross-section of a group
is its summed peak force over the trunk specific tension of its strength calibration
(``ref_male_pcsa``), i.e. the cross-section that calibration gave it. Tolerance: one SD
of each reference.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = {"default": {}}


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig(**BODIES[body])))


def _trunk_sigma() -> float:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"][
        FullbodyV2SpecConfig().strength_calibration
    ]
    return float(rec["pcsa_specific_tension"]["trunk"])


def test_only_the_rectus_abdominis_is_gating() -> None:
    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415

    assert tp.gating_groups() == ("rectus_abdominis",)
    marras, riem = tp.INVIVO_PCSA_CM2["rectus_abdominis"]
    assert marras.mean == pytest.approx(9.56, abs=0.01)
    assert riem.mean == pytest.approx(10.50, abs=0.01)
    for g in ("external_oblique", "erector_spinae", "psoas"):
        assert {r.grade for r in tp.INVIVO_PCSA_CM2[g]} == {"informational"}, g


@pytest.mark.parametrize("body", list(BODIES))
def test_rectus_abdominis_cross_section_within_in_vivo(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415

    force = tn.muscle_groups(_model(body))["rectus_abdominis"]["force_n"]
    cm2 = force / _trunk_sigma()
    for ref in tp.INVIVO_PCSA_CM2["rectus_abdominis"]:
        assert tn.within(cm2, ref), (ref.source, round(cm2, 2), round(ref.mean, 2))
