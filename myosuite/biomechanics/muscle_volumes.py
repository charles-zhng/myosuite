# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured muscle volumes of the full-body model's muscles, for muscle masses.

- Legs: Handsfield et al. 2014 (J Biomech 47:631; MRI, 24 young adults) regressions of
  volume on height x mass, ``V = b1 m h + b2``, read at run time from the supplement
  (:func:`~myosuite.biomechanics.calibration_audit.handsfield_regressions`; restricted
  licence, never copied).
- Arms: Holzbaur et al. 2007 (J Biomech 40:742; MRI, 10 young adults) mean volumes
  (:data:`~myosuite.biomechanics.upper_limb_refs.HOLZBAUR2007B_VOLUME_CM3`), scaled from
  the sample's mean mass and stature to the body's by ``m h`` (the form of Handsfield's
  regressions; Holzbaur gives no regression).
- Trunk: no measured volume source is used; those muscles get NaN from
  :func:`measured_volumes_cm3`. :func:`cross_section_volumes_cm3` gives every muscle
  with a measured cross-section (trunk included) that cross-section times its optimal
  fibre length.

A measured muscle with several model heads (e.g. ``glmax1-3``) is split among the heads
in proportion to ``F_max l_opt`` (volume at one specific tension). Both sides get the
same volume.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_SIDE = re.compile(r"_(r|l)$")


@functools.lru_cache(maxsize=1)
def _leg_regressions() -> dict[str, tuple[float, float]]:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_path,
    )

    return ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))


def measured_volume_groups(
    body_mass_kg: float, stature_m: float
) -> list[tuple[tuple[str, ...], float]]:
    """``(model muscles without side, volume [cm3])`` of every measured muscle (one side)."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    mh = body_mass_kg * stature_m
    out = [
        (tuple(ca.LEG_MUSCLES[k]), b1 * mh + b2)
        for k, (b1, b2) in _leg_regressions().items()
    ]
    arm_scale = mh / (ul.HOLZBAUR2007B_MASS_KG * ul.HOLZBAUR2007B_HEIGHT_M)
    out += [
        (tuple(ul.VOLUME_GROUPS[g]), v * arm_scale)
        for g, v in ul.holzbaur_group_volumes_cm3().items()
    ]
    return out


def measured_volumes_cm3(
    names: Sequence[str],
    f_max: Any,
    l_opt: Any,
    body_mass_kg: float,
    stature_m: float,
) -> np.ndarray:
    """Measured volume [cm3] of each named muscle; NaN without a measurement.

    Args:
        names: Muscle actuator names (``_r`` / ``_l`` side suffixes; the right arm
            unsuffixed).
        f_max: Peak isometric forces [N], ``(M,)``, to split a measured muscle among
            its model heads.
        l_opt: Optimal fibre lengths [m], ``(M,)``.
        body_mass_kg: Body mass for the regressions.
        stature_m: Stature for the regressions.

    Returns:
        ``(M,)`` volumes.
    """
    names = [str(n) for n in names]
    w = np.asarray(f_max, float) * np.asarray(l_opt, float)
    out = np.full(len(names), np.nan)
    by_side: dict[tuple[str, str], int] = {}
    for i, n in enumerate(names):
        m = _SIDE.search(n)
        by_side[(_SIDE.sub("", n), m.group(1) if m else "")] = i
    sides = {s for _, s in by_side}
    for heads, vol in measured_volume_groups(body_mass_kg, stature_m):
        for side in sides:
            idx = [by_side[(h, side)] for h in heads if (h, side) in by_side]
            if len(idx) != len(heads):
                continue
            out[idx] = vol * w[idx] / w[idx].sum()
    return out


def cross_section_volumes_cm3(
    names: Sequence[str], f_max: Any, l_opt: Any, body_mass_kg: float
) -> np.ndarray:
    """Measured cross-section times optimal fibre length [cm3] of each named muscle.

    The cross-sections are those the ``ref_male_pcsa`` strength sets peak force from
    (:func:`~myosuite.core.fullbody_v2.muscle_pcsa.measured_pcsa`, reference person),
    carried to *body_mass_kg* in proportion to mass, as peak force is
    (``strength_scale``); the fibre length is the body's own.

    Args:
        names: Muscle actuator names.
        f_max: Peak isometric forces [N], ``(M,)``, to split a measured muscle among
            its model heads.
        l_opt: Optimal fibre lengths [m], ``(M,)``.
        body_mass_kg: Body mass.

    Returns:
        ``(M,)`` volumes, NaN without a measured cross-section.
    """
    from myosuite.core.fullbody_v2.muscle_pcsa import (  # noqa: PLC0415
        REFERENCE_MASS_KG,
        measured_pcsa,
    )

    lo = np.asarray(l_opt, float)
    pcsa, _ = measured_pcsa([str(n) for n in names], f_max, lo)
    return pcsa * (body_mass_kg / REFERENCE_MASS_KG) * lo * 100.0


__all__ = [
    "cross_section_volumes_cm3",
    "measured_volume_groups",
    "measured_volumes_cm3",
]
