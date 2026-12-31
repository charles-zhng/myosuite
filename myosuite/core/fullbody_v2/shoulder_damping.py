# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured damping of the real shoulder rotation (``fix_shoulder_damping``, opt-in).

The shoulder is the sequence ``elv_angle`` (plane of elevation, about y), ``shoulder_elv``
and ``shoulder1_r2`` (= -``elv_angle``) with ``shoulder_rot`` about the humerus. A damping
``b`` on ``elv_angle`` resists a swing across the plane of elevation with
``b / sin(elevation)^2``, and ``shoulder_rot``'s adds ``b_rot tan(elevation / 2)^2``:
myo_sim's unsourced 1.05 N m s/rad is 35 N m s/rad at 10 deg of elevation. No constant on
these joints gives the same resistance in every posture.

This pass takes the damping off the three joints and damps the humerus' rotation itself.
Nine spatial tendons per arm run from three far points on orthogonal axes of
``scapphant`` (the frame before ``elv_angle``, centred on the joint, which keeps the
thorax's orientation) to three points of the humerus ``p_j`` close to the joint. Such a
tendon keeps its direction and resists the velocity of ``p_j`` along it, so the torque is
``-(tr(M) I - M) w`` with ``M = sum_j c_j p_j p_j^T``. Points on the long axis and across
it make that :data:`SWING_DAMPING` about every axis across the humerus and
:data:`AXIAL_DAMPING` about it, whatever the posture. The tendons carry damping only.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import Cited
from myosuite.core.fullbody_v2.passive_params import CITED_DAMPING

SIDES = ("r", "l")

JOINTS = ("elv_angle", "shoulder_elv", "shoulder_rot")
"""Joints (no side suffix) whose damping the tendons replace."""

SWING_DAMPING = CITED_DAMPING["shoulder_elv"]
"""Damping [N m s/rad] of the relaxed arm's swing, any direction.

Measured in the sagittal plane with the arm hanging. With the arm abducted 90 deg the
relaxed shoulder has 0.61 +- 0.22 in ab/adduction and 0.46 +- 0.16 in horizontal
flexion/extension (95 % CI, :data:`AXIAL_DAMPING`'s source), so one value serves both.
"""

AXIAL_DAMPING = Cited(
    0.33,
    "Lipps DB, Baillargeon EM, Ludvig D, Perreault EJ (2020) Ann Biomed Eng "
    "48:2354, doi:10.1007/s10439-020-02509-w, Table 2",
    "verified",
    "0 % MVC, 0.06 rad perturbations, arm abducted 90 deg, elbow 90 deg, 11 healthy "
    "adults (0.33 +- 0.10 N m s/rad, 95 % CI)",
)
"""Damping [N m s/rad] of the relaxed arm's axial rotation."""

FAR = 0.5
"""Distance [m] of the thorax points (forward, down, medial) from the joint centre.

The damping varies with posture by about ``ARM / FAR`` (1 %). Inside the body's bounding
box, so that ``stat.extent``, which scales the renderer's clipping planes, is unchanged."""

ARM = 0.005
"""Distance [m] of the humerus points from the joint centre; cancels out of the damping."""


def tendon_names(side: str) -> list[str]:
    """Names of the nine damping tendons of one arm."""
    return [f"shoulder_damper_{i}{j}_{side}" for i in range(3) for j in range(3)]


def _humerus_axes(shaft: np.ndarray, mirror: np.ndarray) -> np.ndarray:
    """Rows: the unit long axis (upward) and two unit axes across it.

    *mirror* (diagonal, +-1) maps the right arm's frame to this one.
    """
    shaft = mirror * shaft / np.linalg.norm(shaft)
    shaft *= np.sign(shaft[1])
    across = np.cross(shaft, [1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)
    return np.stack([shaft, across, np.cross(shaft, across)]) * mirror


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Move the shoulders' damping from the joints to the humerus' real rotation.

    Idempotent: a side that already has its tendons is left as it is.

    Args:
        spec: Uncompiled spec after the ``passive_params`` pass.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    del cfg
    across = AXIAL_DAMPING.value / 2
    damping = np.array([SWING_DAMPING.value - across, across, across]) / ARM**2
    hidden = {"group": 5, "rgba": [0.0, 0.0, 0.0, 0.0]}
    for side in SIDES:
        names = tendon_names(side)
        if spec.tendon(names[0]) is not None:
            continue
        thorax, humerus = spec.body(f"scapphant_{side}"), spec.body(f"humerus_{side}")
        shaft = np.asarray(spec.joint(f"shoulder_rot_{side}").axis)
        mirror = np.array([1.0, 1.0, 1.0 if side == "r" else -1.0])
        for i, axis in enumerate(np.diag([1.0, -1.0, -1.0]) * mirror):
            thorax.add_site(
                name=f"shoulder_damper_far{i}_{side}", pos=FAR * axis, **hidden
            )
        for j, axis in enumerate(_humerus_axes(shaft, mirror)):
            humerus.add_site(
                name=f"shoulder_damper_arm{j}_{side}", pos=ARM * axis, **hidden
            )
        for k, name in enumerate(names):
            i, j = divmod(k, 3)
            tendon = spec.add_tendon(name=name, **hidden)
            tendon.wrap_site(f"shoulder_damper_far{i}_{side}")
            tendon.wrap_site(f"shoulder_damper_arm{j}_{side}")
            tendon.damping = np.r_[damping[j], np.zeros(len(tendon.damping) - 1)]
        for joint in JOINTS:
            spec.joint(f"{joint}_{side}").damping = np.zeros(3)
    return spec


__all__ = [
    "ARM",
    "AXIAL_DAMPING",
    "FAR",
    "JOINTS",
    "SWING_DAMPING",
    "apply",
    "tendon_names",
]
