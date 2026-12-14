# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Thoracic spine parameters for the ``thoracic_spine`` pass, with citations.

``thoracic_params.json`` holds, per thoracic level (``T1_T2`` ... ``T12_L1``) and
axis (``FE``, ``LB``, ``AR``):

- ``segmental_deg`` (LB, AR) and ``fe_share``: the measured segmental ranges or
  shares from which each level's share of the total thoracic rotation follows;
- ``total_range``, ``stiffness``, ``damping``: the total thoracic (T1 to L1) range
  [rad], the rib-cage-intact stiffness [N m/rad] and damping [N m s/rad] on the
  total angle;
- ``slice_mass``: trunk-slice masses that share the torso's mass among the levels;
- the rules that put the torso's sites on their vertebra or rib
  (``site_levels``, ``tendon_insertions``, ``rib_surface``).

Every number is a :class:`~myosuite.core.fullbody_v2.data.ligament_params.Cited`
record.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from myosuite.core.fullbody_v2.data.ligament_params import Cited
from myosuite.core.fullbody_v2.data.spine_params import AXES

THORACIC_PARAMS_FILE = Path(__file__).resolve().parent / "thoracic_params.json"

LEVELS: tuple[str, ...] = (
    "T1_T2",
    "T2_T3",
    "T3_T4",
    "T4_T5",
    "T5_T6",
    "T6_T7",
    "T7_T8",
    "T8_T9",
    "T9_T10",
    "T10_T11",
    "T11_T12",
    "T12_L1",
)
"""Thoracic motion segments, cranial to caudal; level ``i`` turns vertebra ``i + 1``."""


@dataclass(frozen=True)
class ThoracicSpineParams:
    """Parsed ``thoracic_params.json``.

    Attributes:
        segmental: ``{axis: {level: Cited}}`` measured segmental ranges [deg]
            (``LB``, ``AR``) or shares (``FE``).
        master_level: Index into :data:`LEVELS` of the level that carries each
            axis's coordinate.
        total_range: ``{axis: (low, high)}`` total thoracic range [rad].
        stiffness: ``{axis: K}`` [N m/rad] on the total thoracic angle.
        damping: ``{axis: D}`` [N m s/rad] on the total thoracic angle.
        slice_mass: ``{"T1".."T12": kg}`` trunk-slice masses (used as shares).
        site_levels: ``{site regex: vertebra number}``.
        tendon_insertions: ``{tendon regex with one group n: Cited}``: the
            tendon's last torso site goes to vertebra/rib ``n``.
        rib_surface: ``{site regex: Cited}``: sites placed on the nearest rib.
        meta: The ``meta`` block.
    """

    segmental: Mapping[str, Mapping[str, Cited]]
    master_level: Cited
    total_range: Mapping[str, tuple[Cited, Cited]]
    stiffness: Mapping[str, Cited]
    damping: Mapping[str, Cited]
    slice_mass: Mapping[str, Cited]
    site_levels: Mapping[str, Cited]
    tendon_insertions: Mapping[str, Cited]
    rib_surface: Mapping[str, Cited]
    meta: Mapping

    def shares(self, axis: str) -> dict[str, float]:
        """Share of the total thoracic rotation each level takes about *axis* (sums to 1)."""
        raw = {lv: float(self.segmental[axis][lv].value) for lv in LEVELS}
        total = sum(raw.values())
        return {lv: v / total for lv, v in raw.items()}

    def master(self) -> str:
        """The level whose hinges are the independent coordinates."""
        return LEVELS[int(self.master_level.value)]

    def range_of(self, axis: str) -> tuple[float, float]:
        """Total thoracic range [rad] about *axis*."""
        lo, hi = self.total_range[axis]
        return float(lo.value), float(hi.value)

    def mass_shares(self) -> dict[int, float]:
        """Vertebra number -> share of the torso mass."""
        m = {int(k[1:]): float(v.value) for k, v in self.slice_mass.items()}
        total = sum(m.values())
        return {k: v / total for k, v in m.items()}


def _pair(d: Mapping) -> tuple[Cited, Cited]:
    return Cited(**d["low"]), Cited(**d["high"])


@cache
def load_thoracic_params() -> ThoracicSpineParams:
    """Parse ``thoracic_params.json`` (cached)."""
    raw = json.loads(THORACIC_PARAMS_FILE.read_text())
    segmental = {
        a: {lv: Cited(**raw["segmental_deg"][a][lv]) for lv in LEVELS}
        for a in ("LB", "AR")
    }
    segmental["FE"] = {lv: Cited(**raw["fe_share"][lv]) for lv in LEVELS}
    return ThoracicSpineParams(
        segmental=segmental,
        master_level=Cited(**raw["master_level"]),
        total_range={a: _pair(raw["total_range"][a]) for a in AXES},
        stiffness={a: Cited(**raw["stiffness"][a]) for a in AXES},
        damping={a: Cited(**raw["damping"][a]) for a in AXES},
        slice_mass={k: Cited(**v) for k, v in raw["slice_mass"].items()},
        site_levels={k: Cited(**v) for k, v in raw["site_levels"].items()},
        tendon_insertions={k: Cited(**v) for k, v in raw["tendon_insertions"].items()},
        rib_surface={k: Cited(**v) for k, v in raw["rib_surface"].items()},
        meta=raw.get("meta", {}),
    )
