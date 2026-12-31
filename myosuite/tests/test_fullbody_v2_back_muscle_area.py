"""Size of the back muscles of ``myofullbody_v2`` against MRI of young adults.

Areas per vertebra: :mod:`myosuite.biomechanics.back_muscle_refs`. ``default`` is the
default body, ``option`` has ``fix_back_muscle_area``.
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

    return FullbodyV2SpecConfig(
        enable_jrf_sensors=True, fix_back_muscle_area=body == "option"
    )


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    return compile_spec(_spec(body))


def _force_per_area(body: str) -> float:
    from myosuite.core.fullbody_v2 import back_muscle_area as bm  # noqa: PLC0415

    return bm.force_per_area() if body == "option" else bm.trunk_force_per_area()


@cache
def _areas(body: str) -> tuple[list[str], np.ndarray]:
    return br.area_per_vertebra(_model(body), _force_per_area(body))


@pytest.mark.parametrize("vertebra", br.MEASURED)
@pytest.mark.parametrize("body", [pytest.param("default", marks=TOO_SMALL), "option"])
def test_area_within_young_adults(body: str, vertebra: str) -> None:
    cm2 = _areas(body)[1].sum(1)[br.VERTEBRAE.index(vertebra)]
    lo, hi = br.band_cm2(vertebra)
    assert lo - 0.05 <= cm2 <= hi + 0.05, (round(cm2, 1), round(lo, 1), round(hi, 1))


def test_option_is_off_by_default_and_checks_its_needs() -> None:
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    assert not FullbodyV2SpecConfig().fix_back_muscle_area
    with pytest.raises(ValueError, match="enable_thoracic_spine"):
        FullbodyV2SpecConfig.rigid(fix_back_muscle_area=True)
    with pytest.raises(ValueError, match="ref_male_pcsa"):
        build_fullbody_v2_spec(
            FullbodyV2SpecConfig(fix_back_muscle_area=True, strength_calibration=None)
        )


def test_table_is_what_the_scans_give() -> None:
    from myosuite.core.fullbody_v2 import back_muscle_area as bm  # noqa: PLC0415

    table, new = bm.load_table(), bm.derive_table()
    assert new["force_per_area_n_cm2"] == pytest.approx(
        table["force_per_area_n_cm2"], rel=1e-3
    )
    for key in ("groups", "fascicles"):
        assert new[key] == pytest.approx(table[key], rel=1e-2, abs=1e-3), key


def test_only_back_muscle_forces_change() -> None:
    import re  # noqa: PLC0415

    off, on = _model("default"), _model("option")
    assert on.nu == off.nu
    np.testing.assert_array_equal(on.site_pos, off.site_pos)
    np.testing.assert_array_equal(on.actuator_lengthrange, off.actuator_lengthrange)
    for a in range(on.nu):
        same = np.array_equal(on.actuator_gainprm[a], off.actuator_gainprm[a])
        back = bool(re.match(br.BACK_PATTERN, on.actuator(a).name))
        assert same != back, on.actuator(a).name


def test_force_per_area_like_human_muscle() -> None:
    """Human muscle in vivo: 20-60 N/cm2."""
    assert 20.0 <= _force_per_area("option") <= 60.0


def _sizes(body: str) -> dict[str, float]:
    """The model's values of :data:`~myosuite.biomechanics.back_muscle_refs.HELD_OUT`."""
    names, area = _areas(body)
    erector = np.array([n.startswith(("IL_", "LTp", "ICT_", "SPT_")) for n in names])
    multifidus = np.array([n.startswith("MF_") for n in names])
    volume = area * 100.0 * br.vertebra_heights(_model(body))[:, None]
    l1, l3 = br.VERTEBRAE.index("L1"), br.VERTEBRAE.index("L3")
    upper_l4 = area[l3 : l3 + 2].mean(0)
    return {
        "lumbar_volume": 2.0 * volume[l1:].sum(),
        "erector_spinae_l4": upper_l4[erector].sum(),
        "multifidus_l4": upper_l4[multifidus].sum(),
        "erector_spinae_volume": volume[:, erector].sum(),
    }


@pytest.mark.parametrize(
    "quantity",
    [
        "lumbar_volume",
        "erector_spinae_l4",
        pytest.param(
            "multifidus_l4",
            marks=pytest.mark.xfail(
                strict=True,
                reason="g159: multifidus 4.1 cm2 at the upper edge of L4 against 7.5 +/- "
                "1.4 cm2 (Northern Finland Birth Cohort, 156 men): the default multifidus "
                "alone puts 11.3 cm2 at L5, where the scans show 3.5-13.2 in all, so the "
                "fit shrinks it",
            ),
        ),
        "erector_spinae_volume",
    ],
)
def test_held_out_size_within_two_sd(quantity: str) -> None:
    ref = br.HELD_OUT[quantity]
    value = _sizes("option")[quantity]
    assert abs(value - ref.mean) <= 2.0 * ref.sd, (round(value, 1), round(ref.mean, 1))


def test_trunk_strength() -> None:
    """Extension strength is kept; every direction stays within 2 SD of Perez 2002."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    actions = tuple(f"trunk_{a}" for a in tn.TRUNK_MOMENT_NM)
    off = tn.coupled_trunk_moments(_model("default"), actions)
    on = tn.coupled_trunk_moments(_model("option"), actions)
    assert on["trunk_extension"] == pytest.approx(off["trunk_extension"], rel=1e-3)
    assert on["trunk_flexion"] == pytest.approx(off["trunk_flexion"], rel=1e-3)
    mass, height = tn.REFERENCE_PERSON
    for action, refs in tn.TRUNK_MOMENT_NM.items():
        ref, person = next(r for r in refs if r[0].source == tn.PEREZ2002)
        scale = mass * height / (person[0] * person[1])
        gap = abs(on[f"trunk_{action}"] - scale * ref.mean)
        assert gap <= 2.0 * scale * ref.sd, (action, on[f"trunk_{action}"])


@pytest.mark.parametrize("level", ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1"))
def test_lumbar_extension_arm_within_imaging(level: str) -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = tr.group_arm_cm(_model("option"), r"^(IL_|LTp|MF_).*_r$", level)
    for ref in tr.ES_FE_CM[level]:
        assert abs(cm - ref.mean) <= ref.sd, (level, round(cm, 2), ref.mean)


@cache
def _held(t1_deg: float) -> dict[str, float]:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    out = fb.held_bend(_spec("option"), t1_deg)
    assert out["status"] == "solved"
    return out


@pytest.mark.parametrize(("posture", "t1_deg"), [("standing", 0.0), ("40 deg", 40.0)])
def test_lumbar_erector_activation(posture: str, t1_deg: float) -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    lo, hi = fb.ERECTOR_SHARE_LIMITS[posture]
    assert lo <= _held(t1_deg)["erector_activation"] <= hi


@pytest.mark.xfail(
    strict=True,
    reason="g159: L4-L5 load 1611/1076 N = 1.50 at 40 deg of trunk lean with the option "
    "(1.36 without) against at least 2",
)
def test_l4_l5_load_over_standing() -> None:
    from myosuite.biomechanics import forward_bend_refs as fb  # noqa: PLC0415

    ratio = _held(40.0)["compression_n"] / _held(0.0)["compression_n"]
    assert ratio >= fb.PRESSURE_RATIO_LIMITS[40.0][0], round(ratio, 2)


@pytest.mark.xfail(
    strict=True,
    reason="g159: standing L4-L5 load 1060 N with the option (829 without) against "
    "445-1000 N",
)
def test_standing_l4_l5_compression_within_measured() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    trunk = tn.trunk_spec(_spec("option"), tn.is_trunk_body).compile()
    load = tn.lumbar_load(trunk, tn.LoadCase("standing"))["compression_n"]
    lo, hi = tn.STANDING_LOAD_BAND_N
    assert lo <= load <= hi, round(load, 1)
