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


def facing(xp: Any, root_quat: Any, rest_yaw: float, heading: Any) -> Any:
    """Cosine of the angle between the body's facing direction and *heading*.

    Args:
        xp: Array module.
        root_quat: ``(..., 4)`` root orientation, ``wxyz``.
        rest_yaw: Yaw of the root in rad when the body faces ``+x``.
        heading: ``(...)`` commanded world heading in rad.
    """
    return xp.cos(quat_yaw(xp, root_quat) - rest_yaw - heading)
