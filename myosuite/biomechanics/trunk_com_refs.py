# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured fore-aft position of the trunk slices' centres of mass, per vertebral level.

Two imaging studies give the centre of mass of the transverse slice of the trunk at
each vertebra relative to that vertebra's body centre:

* Pearsall, Reid & Livingston 1996, Ann Biomed Eng 24:198: supine CT with
  density, 2 men and 2 women;
* Fasser, Jokeit, Kalthoff, Gomez Romero, Trache, Snedeker, Farshad & Widmer 2021,
  Front Bioeng Biotechnol 9:721042: standing biplanar radiographs, 145 adults
  without frontal deformity, elliptic slices of uniform density.

Both are read off Figure 3B of Fasser et al. 2021 (CC BY 4.0), which plots the two
sets on one spine; the reading error is about 1 mm. The figure gives means and the
full range, no standard deviation.

A level is ``"gating"`` where the two means differ by at most
:data:`AGREEMENT_MM`; elsewhere (T1-T3, L5) both are ``"informational"``.
"""

from __future__ import annotations

from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.biomechanics.trunk_neck_refs import Reference
from myosuite.core.fullbody_v2 import anatomy_spine as asp
from myosuite.core.fullbody_v2 import thoracic_spine as ts
from myosuite.core.fullbody_v2.trunk_mass import LEVELS

PEARSALL1996 = (
    "Pearsall, Reid & Livingston 1996, Ann Biomed Eng 24:198 (read off Fasser et al. "
    "2021, Figure 3B)"
)
FASSER2021 = (
    "Fasser, Jokeit, Kalthoff et al. 2021, Front Bioeng Biotechnol 9:721042, Figure 3B"
)

VERTEBRAE: tuple[str, ...] = (
    *(f"T{k}" for k in range(1, 13)),
    *(f"L{k}" for k in range(1, 6)),
)

PEARSALL1996_MM: tuple[float, ...] = (
    7.8, 12.4, 20.2, 27.5, 33.2, 38.2, 42.2, 44.8, 44.7, 45.1, 42.6, 40.2,
    34.4, 26.6, 17.7, 10.9, 5.5,
)  # fmt: skip
"""Slice centre of mass anterior of the vertebral body centre [mm], T1 ... L5."""

FASSER2021_MM: tuple[float, ...] = (
    -14.0, -6.1, 5.2, 14.5, 22.3, 28.5, 33.4, 35.5, 36.4, 37.4, 36.1, 32.8,
    29.3, 22.5, 22.8, 22.6, 27.3,
)  # fmt: skip
"""Slice centre of mass anterior of the vertebral body centre [mm], T1 ... L5."""

AGREEMENT_MM = 13.0
"""Largest difference of the two means at a gating level [mm]."""


def _references() -> dict[str, tuple[Reference, ...]]:
    out = {}
    for v, ct, xray in zip(VERTEBRAE, PEARSALL1996_MM, FASSER2021_MM, strict=True):
        grade = "gating" if abs(ct - xray) <= AGREEMENT_MM else "informational"
        out[v] = (
            Reference(PEARSALL1996, "4 adults, supine CT", ct, None, "mm", grade),
            Reference(
                FASSER2021, "145 adults, standing biplanar", xray, None, "mm", grade
            ),
        )
    return out


SLICE_COM_ANTERIOR_MM: Mapping[str, tuple[Reference, ...]] = _references()
"""Vertebra -> the two measurements [mm, anterior positive]."""

GATING_VERTEBRAE: tuple[str, ...] = tuple(
    v for v, refs in SLICE_COM_ANTERIOR_MM.items() if refs[0].grade == "gating"
)


def slice_com_mm(vertebra: str) -> float:
    """Mean of the two measured offsets of *vertebra* [mm]."""
    refs = SLICE_COM_ANTERIOR_MM[vertebra]
    return sum(r.mean for r in refs) / len(refs)


def anterior_axis(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Horizontal anterior unit vector: the torso's x axis (standing, z up)."""
    x = data.xmat[model.body(ts.TORSO).id].reshape(3, 3)[:, 0] * [1.0, 1.0, 0.0]
    return x / np.linalg.norm(x)


def vertebral_centres(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """World positions ``(17, 3)`` of the T1 ... L5 vertebral body centres.

    The midpoint of the discs above and below; T1 lies half a level above T1/T2.
    """
    joints = (*ts.level_joints("FE"), *asp.level_joints("FE"))
    disc = np.array([data.xanchor[model.joint(j).id] for j in joints])
    disc = disc[np.argsort(-disc[:, 2])]
    return np.vstack([1.5 * disc[0] - 0.5 * disc[1], 0.5 * (disc[:-1] + disc[1:])])


def slice_com_offsets_mm(model: mujoco.MjModel) -> np.ndarray:
    """Centre of mass of the T1 ... L5 bodies anterior of their vertebral body centre
    [mm] at ``qpos0``."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [model.body(n).id for n in LEVELS]
    rel = data.xipos[ids] - vertebral_centres(model, data)
    return 1e3 * rel @ anterior_axis(model, data)


__all__ = [
    "AGREEMENT_MM",
    "FASSER2021",
    "FASSER2021_MM",
    "GATING_VERTEBRAE",
    "PEARSALL1996",
    "PEARSALL1996_MM",
    "SLICE_COM_ANTERIOR_MM",
    "VERTEBRAE",
    "anterior_axis",
    "slice_com_mm",
    "slice_com_offsets_mm",
    "vertebral_centres",
]
