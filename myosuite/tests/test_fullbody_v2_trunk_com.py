"""Fore-aft centres of mass of the trunk slices of myofullbody_v2 against imaging.

Gating reference: at T4-L4 two independent measurements of the slice's centre of mass
relative to its vertebral body centre agree within 13 mm (Pearsall et al. 1996, CT, 4
adults; Fasser et al. 2021, biplanar radiographs, 145 adults;
:mod:`myosuite.biomechanics.trunk_com_refs`). A level passes when the model lies
between the two, widened by :data:`READING_MM`.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import trunk_com_refs as refs
from myosuite.biomechanics import trunk_neck_refs as tn
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.trunk_mass import LEVELS

myo_sim = pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

READING_MM = 2.0
"""Reading error of the published figure, twice the 1 mm of one pixel."""


DEFAULT = FullbodyV2SpecConfig()
WITHOUT = FullbodyV2SpecConfig(fix_trunk_com=False)


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {
        "default": build_fullbody_v2_spec(DEFAULT).compile(),
        "without": build_fullbody_v2_spec(WITHOUT).compile(),
    }


def _outside(model: mujoco.MjModel) -> dict[str, tuple[float, float, float]]:
    """Gating level -> (model, CT, biplanar) [mm] where the model is off."""
    offsets = dict(
        zip(refs.VERTEBRAE, refs.slice_com_offsets_mm(model).tolist(), strict=True)
    )
    out = {}
    for v in refs.GATING_VERTEBRAE:
        ct, xray = (r.mean for r in refs.SLICE_COM_ANTERIOR_MM[v])
        lo, hi = min(ct, xray) - READING_MM, max(ct, xray) + READING_MM
        if not lo <= offsets[v] <= hi:
            out[v] = (round(offsets[v], 1), ct, xray)
    return out


def test_gating_levels() -> None:
    assert refs.GATING_VERTEBRAE == refs.VERTEBRAE[3:16]


@pytest.mark.xfail(
    strict=True,
    reason="g150: T4-T10 lie 47.6-54.6 mm in front of their vertebra against 27.5-45.1 "
    "mm by CT and 14.5-37.4 mm by biplanar radiographs, L1 46.2 against 34.4 and 29.3; "
    "fixed by fix_trunk_com",
)
def test_slice_centres_of_mass_without_the_fix(models) -> None:
    _check(models["without"])


def test_default_slice_centres_of_mass(models) -> None:
    _check(models["default"])


def _check(model: mujoco.MjModel) -> None:
    outside = _outside(model)
    assert not outside, f"(model, CT, biplanar) mm anterior of the vertebra: {outside}"


def test_probe_reads_a_known_shift(models) -> None:
    model = models["default"]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    moved = model.__copy__()
    i = model.body("thoracic7").id
    forward = refs.anterior_axis(model, data)
    moved.body_ipos[i] += data.xmat[i].reshape(3, 3).T @ (0.01 * forward)
    change = refs.slice_com_offsets_mm(moved) - refs.slice_com_offsets_mm(model)
    expected = np.zeros(len(refs.VERTEBRAE))
    expected[refs.VERTEBRAE.index("T7")] = 10.0
    np.testing.assert_allclose(change, expected, atol=1e-6)


def test_fix_moves_only_the_slice_centres_of_mass(models) -> None:
    a, b = models["without"], models["default"]
    for f in ("body_mass", "body_inertia", "body_pos", "body_quat", "jnt_pos",
              "jnt_stiffness", "jnt_range", "site_pos", "eq_data",
              "actuator_gainprm", "actuator_lengthrange", "tendon_length0"):  # fmt: skip
        np.testing.assert_allclose(
            getattr(b, f), getattr(a, f), rtol=1e-12, atol=1e-15, err_msg=f
        )
    moved = np.flatnonzero(np.abs(a.body_ipos - b.body_ipos).max(1) > 1e-9)
    assert {b.body(i).name for i in moved} == set(LEVELS)
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    mujoco.mj_forward(a, da)
    mujoco.mj_forward(b, db)
    shift = (db.xipos - da.xipos)[moved]
    forward = refs.anterior_axis(a, da)
    np.testing.assert_allclose(shift, np.outer(shift @ forward, forward), atol=1e-12)


def test_fix_is_idempotent(models) -> None:
    from myosuite.core.fullbody_v2 import trunk_com  # noqa: PLC0415

    twice = trunk_com.apply(build_fullbody_v2_spec(DEFAULT), DEFAULT).compile()
    np.testing.assert_allclose(twice.body_ipos, models["default"].body_ipos, atol=1e-12)
    np.testing.assert_allclose(twice.body_mass, models["default"].body_mass, rtol=1e-12)


def test_fix_needs_thoracic_spine() -> None:
    with pytest.raises(ValueError, match="fix_trunk_com"):
        FullbodyV2SpecConfig.rigid(fix_trunk_com=True)
    assert DEFAULT.fix_trunk_com and not FullbodyV2SpecConfig.rigid().fix_trunk_com


def test_standing_l4_l5_load_in_vivo() -> None:
    spec = build_fullbody_v2_spec(FullbodyV2SpecConfig(enable_jrf_sensors=True))
    model = tn.trunk_spec(spec, tn.is_trunk_body).compile()
    load = tn.lumbar_load(model, tn.LoadCase("standing"))["compression_n"]
    lo, hi = tn.STANDING_LOAD_BAND_N
    assert lo <= load <= hi, f"standing L4-L5 compression {load:.0f} N"
