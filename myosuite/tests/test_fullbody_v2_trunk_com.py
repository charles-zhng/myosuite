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
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

myo_sim = pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

READING_MM = 2.0
"""Reading error of the published figure, twice the 1 mm of one pixel."""


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {"default": build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()}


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


def test_default_slice_centres_of_mass(models) -> None:
    outside = _outside(models["default"])
    assert not outside, f"(model, CT, biplanar) mm anterior of the vertebra: {outside}"


def test_slices_keep_their_vertebra_in_front(models) -> None:
    """The probe itself: a vertebral body centre moved with its slice reads the shift."""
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
