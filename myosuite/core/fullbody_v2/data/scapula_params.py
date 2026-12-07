# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Scapulothoracic parameters of the ``scapula_glide`` pass (P3.14).

``scapula_params.json`` holds right-side values in the ``scapula_r`` and
``torso`` frames (x anterior, y up, z right; the left side mirrors ``z``), each
a :class:`~myosuite.core.fullbody_v2.data.ligament_params.Cited` record (same
``status`` vocabulary).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from myosuite.core.fullbody_v2.data.ligament_params import Cited

SCAPULA_PARAMS_FILE = Path(__file__).resolve().parent / "scapula_params.json"


@dataclass(frozen=True)
class ScapulaParams:
    """Parsed ``scapula_params.json``.

    Attributes:
        landmarks: ISB landmarks ``AI``, ``TS``, ``AA`` in ``scapula_r`` [m].
        ellipsoid_center: Thorax ellipsoid centre in ``torso`` (right side) [m].
        ellipsoid_radii: Its semi-axes along torso x, y, z [m].
        contact_landmarks: Landmarks that glide on the ellipsoid.
        free_range_margin: Widening [rad] of the freed joints' ranges.
        rhythm_stiffness: Spring-mode stiffness [N m/rad].
        reference: Published scapular kinematics (``rhythm_reference``), if any.
        meta: The ``meta`` block.
    """

    landmarks: Mapping[str, Cited]
    ellipsoid_center: Cited
    ellipsoid_radii: Cited
    contact_landmarks: tuple[str, ...]
    free_range_margin: Cited
    rhythm_stiffness: Cited
    reference: Mapping
    meta: Mapping

    def landmark(self, name: str, side: str = "r") -> np.ndarray:
        """Landmark *name* in ``scapula_<side>`` [m]."""
        p = np.array(self.landmarks[name].value, dtype=float)
        return p * (1.0, 1.0, -1.0) if side == "l" else p

    def ellipsoid(self, side: str = "r") -> tuple[np.ndarray, np.ndarray]:
        """``(centre, radii)`` of *side*'s thorax ellipsoid in ``torso`` [m]."""
        c = np.array(self.ellipsoid_center.value, dtype=float)
        if side == "l":
            c = c * (1.0, 1.0, -1.0)
        return c, np.array(self.ellipsoid_radii.value, dtype=float)


@cache
def load_scapula_params() -> ScapulaParams:
    """Parse ``scapula_params.json`` (cached)."""
    raw = json.loads(SCAPULA_PARAMS_FILE.read_text())
    ell = raw["thorax_ellipsoid"]
    return ScapulaParams(
        landmarks={k: Cited(**v) for k, v in raw["landmarks"].items()},
        ellipsoid_center=Cited(**ell["center"]),
        ellipsoid_radii=Cited(**ell["radii"]),
        contact_landmarks=tuple(raw["contact_landmarks"]),
        free_range_margin=Cited(**raw["free_range_margin"]),
        rhythm_stiffness=Cited(**raw["rhythm_stiffness"]),
        reference=raw.get("rhythm_reference", {}),
        meta=raw.get("meta", {}),
    )
