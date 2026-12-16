"""Trunk muscle cross-sections against in-vivo MRI of young men.

References: :mod:`myosuite.biomechanics.trunk_pcsa_refs` (Marras et al. 2001 and Riem
et al. 2026, carried to the reference person). Only the gating group (the rectus
abdominis, whose two estimates agree) is checked. The model's cross-section of a group
is its summed peak force over the trunk specific tension of its strength calibration
(``ref_male_pcsa``), i.e. the cross-section that calibration gave it. Tolerance: one SD
of each reference. ``fix_trunk_pcsa`` (opt-in) gives the rectus the mean of the two.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = {"default": {}, "trunk_pcsa": {"fix_trunk_pcsa": True}}

DEFAULT_CADAVER = pytest.mark.xfail(
    strict=True,
    reason="g112: the default (ref_male_pcsa) rectus abdominis has 2.95 cm2 (mean of "
    "Delp 2001's 2.6 and Brown 2011's 3.3 cm2, cadavers) against the in-vivo 9.56 +/- "
    "2.43 (Marras 2001, 10 young men) and 10.50 +/- 2.59 cm2 (Riem 2026, 49 men); "
    "fix_trunk_pcsa gives 10.03 cm2",
)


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


@pytest.mark.parametrize(
    "body",
    [pytest.param("default", marks=DEFAULT_CADAVER), "trunk_pcsa"],
)
def test_rectus_abdominis_cross_section_within_in_vivo(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415

    force = tn.muscle_groups(_model(body))["rectus_abdominis"]["force_n"]
    cm2 = force / _trunk_sigma()
    for ref in tp.INVIVO_PCSA_CM2["rectus_abdominis"]:
        assert tn.within(cm2, ref), (ref.source, round(cm2, 2), round(ref.mean, 2))


def _forces(model) -> dict[str, float]:  # noqa: ANN001
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    return {
        model.actuator(a).name: fp.peak_isometric_force(model, a)
        for a in fp.muscle_actuators(model)
    }


def test_option_is_off_by_default() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    assert FullbodyV2SpecConfig().fix_trunk_pcsa is False


def test_option_scales_only_the_gating_group() -> None:
    """Only the rectus abdominis changes, on both sides, to sigma x its in-vivo
    cross-section."""
    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415

    base, opt = _forces(_model("default")), _forces(_model("trunk_pcsa"))
    assert base.keys() == opt.keys()
    want = _trunk_sigma() * tp.invivo_pcsa_cm2("rectus_abdominis")
    for n, f in opt.items():
        if n in ("rect_abd_r", "rect_abd_l"):
            assert f == pytest.approx(want, rel=1e-9), n
        else:
            assert f == pytest.approx(base[n], rel=1e-12), n


def test_option_keeps_subject_strength_scale_and_the_variant_route() -> None:
    """A subject ``strength_scale`` multiplies the in-vivo force, and
    ``strength_variant`` on a body with the option gives what the calibration does."""
    import dataclasses  # noqa: PLC0415

    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    want = _trunk_sigma() * tp.invivo_pcsa_cm2("rectus_abdominis")
    scaled = FullbodyV2SpecConfig(fix_trunk_pcsa=True, strength_scale=0.8)
    f = _forces(em.compile_spec(build_fullbody_v2_spec(scaled)))
    assert f["rect_abd_r"] == pytest.approx(0.8 * want, rel=1e-9)
    plain = dataclasses.replace(
        FullbodyV2SpecConfig(fix_trunk_pcsa=True), strength_calibration=None
    )
    cfg = sv.strength_variant("ref_male_pcsa", plain)
    f = _forces(em.compile_spec(build_fullbody_v2_spec(cfg)))
    assert f["rect_abd_l"] == pytest.approx(want, rel=1e-9)
    assert f["soleus_r"] == pytest.approx(_forces(_model("default"))["soleus_r"])
