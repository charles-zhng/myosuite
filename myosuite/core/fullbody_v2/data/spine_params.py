# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Lumbar spine parameters for the ``anatomy_spine`` pass, with citations.

``spine_params.json`` holds, per lumbar level (``L1_L2`` ... ``L5_S1``) and axis
(``FE`` flexion/extension, ``LB`` lateral bending, ``AR`` axial rotation):

- ``rhythm``: the share of the total lumbar rotation each level takes
  (Christophy et al. 2012, ``Lumbar_C_210.osim``); each axis sums to 1;
- ``total_range``: the physiological total lumbar range [rad];
- ``stiffness`` / ``damping``: the rotational stiffness [N m/rad] and damping
  [N m s/rad] of the compliant intervertebral joints;
- the wrap-body (``LB_wrap``) and abdomen couplings of the source model;
- ``thoracic``: the lumped T1-T12 joint at T7/T8 (``spine_thoracic``).

Every number is a :class:`~myosuite.core.fullbody_v2.data.ligament_params.Cited`
record (same ``status`` vocabulary).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from myosuite.core.fullbody_v2.data.ligament_params import Cited

SPINE_PARAMS_FILE = Path(__file__).resolve().parent / "spine_params.json"

LEVELS: tuple[str, ...] = ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
"""Lumbar motion segments, cranial to caudal."""

AXES: tuple[str, ...] = ("FE", "LB", "AR")
"""Rotation axes: flexion/extension, lateral bending, axial rotation."""


@dataclass(frozen=True)
class ThoracicParams:
    """The ``thoracic`` block: one lumped T1-T12 joint at T7/T8.

    Attributes:
        joint_center: Joint centre in the ``torso`` frame [m]; its ``y`` is the
            split height.
        lower_mass_fraction: Share of the torso mass that goes to
            ``thorax_lower`` (T8-T12).
        upper_patterns: ``{regex: Cited}`` of site/geom names kept on the upper
            body whatever their height.
        stiffness: ``{axis: k}`` [N m/rad] of the lumped joint.
        damping: ``{axis: b}`` [N m s/rad].
        range: ``{axis: (low, high)}`` [rad].
    """

    joint_center: tuple[Cited, Cited, Cited]
    lower_mass_fraction: Cited
    upper_patterns: Mapping[str, Cited]
    stiffness: Mapping[str, Cited]
    damping: Mapping[str, Cited]
    range: Mapping[str, tuple[Cited, Cited]]

    def center(self) -> tuple[float, float, float]:
        """Joint centre [m] in the ``torso`` frame."""
        x, y, z = (float(c.value) for c in self.joint_center)
        return x, y, z

    def range_of(self, axis: str) -> tuple[float, float]:
        """Joint range [rad] about *axis*."""
        lo, hi = self.range[axis]
        return float(lo.value), float(hi.value)


def _thoracic(raw: Mapping) -> ThoracicParams:
    return ThoracicParams(
        joint_center=tuple(Cited(**c) for c in raw["joint_center"]),
        lower_mass_fraction=Cited(**raw["lower_mass_fraction"]),
        upper_patterns={k: Cited(**v) for k, v in raw["upper_patterns"].items()},
        stiffness={a: Cited(**raw["stiffness"][a]) for a in AXES},
        damping={a: Cited(**raw["damping"][a]) for a in AXES},
        range={a: _pair(raw["range"][a]) for a in AXES},
    )


@dataclass(frozen=True)
class SpineParams:
    """Parsed ``spine_params.json``.

    Attributes:
        rhythm: ``{axis: {level: share}}``; each axis sums to 1.
        source_coordinate_scale: ``{axis: s}``: the source model's coordinate is
            ``total / s`` (``AR``: its per-level slopes sum to 0.166).
        total_range: ``{axis: (low, high)}`` total lumbar range [rad].
        segment_range_margin: Factor on the rhythm share of the total range that
            sets each coupled level's limits.
        compliant_range: ``{axis: {level: (low, high)}}`` limits of the compliant
            levels [rad].
        stiffness: ``{axis: {level: (k1, k2, k3)}}``: spring moment
            ``-(k1 q + k2 q^2 + k3 q^3)`` [N m] at level angle ``q`` [rad]
            (MuJoCo's polynomial joint stiffness).
        damping: ``{axis: {level: b}}`` [N m s/rad].
        abdomen_ratio: ``Abs_r3`` rotation per unit total lumbar flexion.
        wrap_body: ``{"r3": rad/rad, "t1": m/rad, "t2": m/rad}`` of ``LB_wrap``
            per unit total lumbar flexion.
        wrap_cylinder_pos: Position of the ``LB_wrap`` cylinder in the
            ``LB_wrap`` (= ``lumbar5`` at neutral) frame [m].
        ligaments: ``{strand: slack length [m]}`` of the lumbar strands of
            ``ligaments.json`` that the spine pass adds (they stay disabled in
            the ligament pass), with the slack length that applies on the
            reconciled spine.
        thoracic: The lumped thoracic joint (:class:`ThoracicParams`).
        meta: The ``meta`` block.
    """

    rhythm: Mapping[str, Mapping[str, Cited]]
    source_coordinate_scale: Mapping[str, Cited]
    total_range: Mapping[str, tuple[Cited, Cited]]
    segment_range_margin: Cited
    compliant_range: Mapping[str, Mapping[str, tuple[Cited, Cited]]]
    stiffness: Mapping[str, Mapping[str, tuple[Cited, Cited, Cited]]]
    damping: Mapping[str, Mapping[str, Cited]]
    abdomen_ratio: Cited
    wrap_body: Mapping[str, Cited]
    wrap_cylinder_pos: tuple[Cited, Cited, Cited]
    ligaments: Mapping[str, Cited]
    thoracic: ThoracicParams
    meta: Mapping

    def share(self, axis: str, level: str) -> float:
        """Rhythm share of *level* about *axis*."""
        return float(self.rhythm[axis][level].value)

    def range_of(self, axis: str) -> tuple[float, float]:
        """Total lumbar range [rad] about *axis*."""
        lo, hi = self.total_range[axis]
        return float(lo.value), float(hi.value)


def _per_level(d: Mapping) -> dict[str, dict[str, Cited]]:
    return {a: {lv: Cited(**d[a][lv]) for lv in LEVELS} for a in AXES}


def _pair(d: Mapping) -> tuple[Cited, Cited]:
    return Cited(**d["low"]), Cited(**d["high"])


def _triple(items: Sequence[Mapping]) -> tuple[Cited, Cited, Cited]:
    a, b, c = (Cited(**d) for d in items)
    return a, b, c


@cache
def load_spine_params() -> SpineParams:
    """Parse ``spine_params.json`` (cached)."""
    raw = json.loads(SPINE_PARAMS_FILE.read_text())
    return SpineParams(
        rhythm=_per_level(raw["rhythm"]),
        source_coordinate_scale={
            a: Cited(**raw["source_coordinate_scale"][a]) for a in AXES
        },
        total_range={a: _pair(raw["total_range"][a]) for a in AXES},
        segment_range_margin=Cited(**raw["segment_range_margin"]),
        compliant_range={
            a: {lv: _pair(raw["compliant_range"][a][lv]) for lv in LEVELS} for a in AXES
        },
        stiffness={
            a: {
                lv: _triple([raw["stiffness"][a][lv][k] for k in ("k1", "k2", "k3")])
                for lv in LEVELS
            }
            for a in AXES
        },
        damping=_per_level(raw["damping"]),
        abdomen_ratio=Cited(**raw["abdomen_ratio"]),
        wrap_body={k: Cited(**v) for k, v in raw["wrap_body"].items()},
        wrap_cylinder_pos=_triple(raw["wrap_cylinder_pos"]),
        ligaments={k: Cited(**v) for k, v in raw["ligaments"]["slack_length"].items()},
        thoracic=_thoracic(raw["thoracic"]),
        meta=raw.get("meta", {}),
    )
