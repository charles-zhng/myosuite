# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Quadriceps tendon over the trochlear cartilage (``fix_quadriceps_tendon_path``, opt-in).

In deep knee flexion the four quadriceps tendons wrap the cylinder ``KnExt_at_fem_wrap``. Its
25 mm radius follows the trochlear bone of the femur mesh, so the tendon's centre line lies on
the bone. Between them lie the cartilage, 2.60 mm in the intercondylar zone (Ouedraogo et al.
2026, BMC Rheumatol 10:94, ultrasound, 506 adults), and half the tendon, 5.77 mm thick (Jang et
al. 2023, Jt Dis Relat Surg 34:565, MRI, 30 healthy adults).

The pass adds both to the radius (:data:`WRAP_RADIUS`, 30.5 mm) and moves the wrap's side sites
out by the same distance, which keeps them outside the cylinder. Paths change only where a tendon
touches the cylinder, from about 75 deg of knee flexion. There the quadriceps moment arm grows
towards the measured one, and the vasti get longer, which also raises the passive knee extension
moment. That moment is already above the measurements, so this option is separate from
``fix_vasti_tendon_strain``, which lowers it.

Runs before scaling, so the offset scales with the femur.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

QUADRICEPS = ("vasmed", "vaslat", "vasint", "recfem")
SIDES = ("r", "l")

BONE_RADIUS = 0.025
"""Radius [m] of myo_sim's (Rajagopal 2016's) cylinder."""

TROCHLEAR_CARTILAGE = 0.00260
"""Cartilage thickness of the intercondylar zone [m] (Ouedraogo et al. 2026)."""

TENDON_THICKNESS = 0.00577
"""Quadriceps tendon thickness [m] (Jang et al. 2023, healthy group)."""

WRAP_RADIUS = BONE_RADIUS + TROCHLEAR_CARTILAGE + TENDON_THICKNESS / 2
"""Radius [m] of the tendon's centre line over the trochlea."""

SIDE_SITE_RADIUS = WRAP_RADIUS + 0.005
"""Distance [m] of the side sites from the cylinder's axis (myo_sim: radius + 5 mm)."""


def geom_name(side: str) -> str:
    """The wrap cylinder of one side."""
    return f"KnExt_at_fem_wrap_{side}"


def side_site_name(muscle: str, side: str) -> str:
    """The side site of one muscle's wrap."""
    return f"KnExt_at_fem_site_{muscle}_{side}"


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Raise the wrap radius to :data:`WRAP_RADIUS` on both sides. Idempotent.

    Args:
        spec: Uncompiled, unscaled spec.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.

    Raises:
        ValueError: If a cylinder or side site is missing.
    """
    del cfg
    for side in SIDES:
        geom = spec.geom(geom_name(side))
        if geom is None:
            raise ValueError(f"fix_quadriceps_tendon_path: no {geom_name(side)}")
        geom.size[0] = WRAP_RADIUS
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(geom.quat, dtype=float))
        axis = rot.reshape(3, 3)[:, 2]
        for muscle in QUADRICEPS:
            site = spec.site(side_site_name(muscle, side))
            if site is None:
                raise ValueError(
                    f"fix_quadriceps_tendon_path: no {side_site_name(muscle, side)}"
                )
            rel = np.asarray(site.pos, dtype=float) - np.asarray(geom.pos, dtype=float)
            along = (rel @ axis) * axis
            radial = rel - along
            site.pos = (
                np.asarray(geom.pos, dtype=float)
                + along
                + radial * SIDE_SITE_RADIUS / np.linalg.norm(radial)
            )
    return spec


__all__ = [
    "BONE_RADIUS",
    "QUADRICEPS",
    "SIDES",
    "SIDE_SITE_RADIUS",
    "TENDON_THICKNESS",
    "TROCHLEAR_CARTILAGE",
    "WRAP_RADIUS",
    "apply",
    "geom_name",
    "side_site_name",
]
