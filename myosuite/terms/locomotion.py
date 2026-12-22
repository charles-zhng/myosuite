# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Backend-agnostic measures of commanded walking without a reference motion.

Pure functions of NumPy or torch arrays with leading batch axes, shared by the CPU env
and the mjlab twin of ``myoFullBodyDirectionalV2-v0``.
"""

from __future__ import annotations

from typing import Any

from myosuite.physics.quat import quat_yaw


def com_velocity(xp: Any, body_mass: Any, body_com_vel: Any) -> Any:
    """Whole-body centre-of-mass velocity ``(..., 3)`` in m/s.

    Args:
        xp: Array module (``numpy`` or ``torch``).
        body_mass: ``(B,)`` kg.
        body_com_vel: ``(..., B, 3)`` linear velocity of each body's centre of mass.
    """
    return xp.sum(body_mass[:, None] * body_com_vel, -2) / xp.sum(body_mass)


def banded_tracking(xp: Any, velocity: Any, command: Any, tolerance: float) -> Any:
    """``exp(-max(|v - v_cmd| - tolerance, 0)^2)``: 1 within *tolerance* of the command.

    Args:
        xp: Array module.
        velocity: ``(..., 2)`` planar velocity in m/s.
        command: ``(..., 2)`` commanded velocity in m/s.
        tolerance: Half-width of the flat region in m/s.
    """
    error = xp.sqrt(xp.sum((velocity - command) ** 2, -1))
    excess = xp.clip(error - tolerance, 0.0, None)
    return xp.exp(-excess * excess)


def joint_limit_torque(
    xp: Any,
    efc_type: Any,
    efc_id: Any,
    efc_force: Any,
    active: Any,
    limit_type: int,
    share: Any,
) -> Any:
    """Summed magnitude of the joint-limit torques in N m, ``(...)``.

    The Jacobian row of a hinge limit is +-1 at its own dof, so the row's constraint
    force is the torque on that coordinate. Where a coordinate moves several joints of one
    anatomical angle (the coupled levels of the spine), *share* turns it into the moment
    on that angle.

    Args:
        xp: Array module.
        efc_type: ``(..., R)`` constraint types.
        efc_id: ``(..., R)`` constrained object (a joint id for a joint limit).
        efc_force: ``(..., R)`` constraint forces.
        active: ``(..., R)`` whether the row is in use (Warp keeps stale rows).
        limit_type: Value of ``mjCNSTR_LIMIT_JOINT``.
        share: ``(njnt,)`` change of the joint's own angle per unit of the anatomical
            angle it belongs to: 1 for a hinge of its own, 0 for joints that do not count.
    """
    row = active & (efc_type == limit_type)
    joint = xp.where(row, efc_id, xp.zeros_like(efc_id))
    torque = xp.abs(efc_force) * share[joint]
    return xp.sum(xp.where(row, torque, xp.zeros_like(torque)), -1)


def facing(xp: Any, root_quat: Any, rest_yaw: float, heading: Any) -> Any:
    """Cosine of the angle between the body's facing direction and *heading*.

    Args:
        xp: Array module.
        root_quat: ``(..., 4)`` root orientation, ``wxyz``.
        rest_yaw: Yaw of the root in rad when the body faces ``+x``.
        heading: ``(...)`` commanded world heading in rad.
    """
    return xp.cos(quat_yaw(xp, root_quat) - rest_yaw - heading)
