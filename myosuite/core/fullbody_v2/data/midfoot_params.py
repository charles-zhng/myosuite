# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Midfoot (Chopart) joint parameters of the ``anatomy_midfoot_neck`` pass.

``midfoot_params.json`` holds the right-foot values in the ``calcn_r`` frame (x
anterior, y up, z right; the left foot mirrors ``z``), each a
:class:`~myosuite.core.fullbody_v2.data.ligament_params.Cited` record (same
``status`` vocabulary).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from myosuite.core.fullbody_v2.data.ligament_params import Cited

MIDFOOT_PARAMS_FILE = Path(__file__).resolve().parent / "midfoot_params.json"


@dataclass(frozen=True)
class MidfootParams:
    """Parsed ``midfoot_params.json``.

    Attributes:
        joint_pos: Chopart joint centre in ``calcn_r`` [m].
        axis: Hinge axis in ``calcn_r`` (unit); positive rotation turns the
            forefoot into plantarflexion, adduction and inversion.
        range: ``(low, high)`` [rad].
        rise_stiffness: Coefficients ``(a, b, c)`` [N m/rad, N m/rad^2, N m/rad^3]
            of the moment ``a x + b x^2 + c x^3`` resisting arch rise, ``x`` the
            midfoot angle past :attr:`rise_engage`; the hinge has no spring of its
            own.
        rise_engage: Midfoot angle [rad] at which the arch-rise element becomes
            taut.
        damping: [N m s/rad].
        medial_split_x: ``calcn_r`` x [m] beyond which a point with ``z < 0``
            belongs to the forefoot (talonavicular line).
        lateral_split_x: The same for ``z >= 0`` (calcaneocuboid line).
        plantar_stiffness: Spring [N m/rad] resisting arch flattening (negative
            midfoot angle): the plantar ligaments, which are slack while the arch
            rises.
        meta: The ``meta`` block.
    """

    joint_pos: tuple[Cited, Cited, Cited]
    axis: tuple[Cited, Cited, Cited]
    range: tuple[Cited, Cited]
    rise_stiffness: tuple[Cited, Cited, Cited]
    rise_engage: Cited
    damping: Cited
    medial_split_x: Cited
    lateral_split_x: Cited
    plantar_stiffness: Cited
    meta: Mapping

    def values(self, key: str) -> tuple[float, ...]:
        """Plain values of a vector field."""
        return tuple(float(c.value) for c in getattr(self, key))


@cache
def load_midfoot_params() -> MidfootParams:
    """Parse ``midfoot_params.json`` (cached)."""
    raw = json.loads(MIDFOOT_PARAMS_FILE.read_text())

    def vec3(key: str) -> tuple[Cited, Cited, Cited]:
        x, y, z = (Cited(**c) for c in raw[key])
        return x, y, z

    lo, hi = (Cited(**c) for c in raw["range"])
    return MidfootParams(
        joint_pos=vec3("joint_pos"),
        axis=vec3("axis"),
        range=(lo, hi),
        rise_stiffness=vec3("rise_stiffness"),
        rise_engage=Cited(**raw["rise_engage"]),
        damping=Cited(**raw["damping"]),
        medial_split_x=Cited(**raw["medial_split_x"]),
        lateral_split_x=Cited(**raw["lateral_split_x"]),
        plantar_stiffness=Cited(**raw["plantar_stiffness"]),
        meta=raw.get("meta", {}),
    )
