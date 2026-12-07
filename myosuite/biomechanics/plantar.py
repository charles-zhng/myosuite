# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ground reaction, centre of pressure, free moment and slip from contact sensors.

Inputs are the outputs of MuJoCo ``contact`` sensors with ``reduce="netforce"``
and data ``found force torque pos`` (the ``myofullbody_v2`` plantar sensors of
:mod:`myosuite.core.fullbody_v2.sensors`), split by :func:`split_contact_data`:

- ``found``: number of matched contacts;
- ``force``: net force on the foot (from the floor), world frame [N];
- ``torque``: net moment on the foot about ``pos``, world frame [N m];
- ``pos``: contact centroid weighted by contact-force magnitude, world [m].

A region's or foot's wrench about the world origin is ``(force, torque + pos x
force)``; wrenches add. The centre of pressure (CoP) is the point of the floor
plane ``z = h`` about which the horizontal moment vanishes, and the free moment
``T_z`` is the remaining vertical moment about the CoP (Winter 2009, Ch. 5).
These are the force-plate quantities of a flat floor with world z up.

Functions take NumPy arrays or torch tensors with any leading batch shape and
return the input's backend.
"""

from __future__ import annotations

from typing import Any

from myosuite.biomechanics.joint_loads import array_module, cross, quat_rotate_inverse

MIN_VERTICAL_FORCE = 10.0
"""Vertical force [N] below which a foot's CoP is undefined (NaN), as force
plates threshold it (about 1% of body weight)."""


def split_contact_data(data: Any) -> tuple[Any, Any, Any, Any]:
    """``(found, force, torque, pos)`` of ``(..., 10)`` contact-sensor rows."""
    return data[..., 0], data[..., 1:4], data[..., 4:7], data[..., 7:10]


def wrench_about_origin(force: Any, torque: Any, pos: Any) -> tuple[Any, Any]:
    """Net force and moment about the world origin of contact-sensor rows.

    Args:
        force: ``(..., R, 3)`` forces of *R* regions, world frame [N].
        torque: ``(..., R, 3)`` moments about *pos* [N m].
        pos: ``(..., R, 3)`` reference points [m].

    Returns:
        ``(force, moment)``, each ``(..., 3)``, summed over the regions.
    """
    return force.sum(-2), (torque + cross(pos, force)).sum(-2)


def center_of_pressure(
    force: Any,
    moment: Any,
    plane_height: float = 0.0,
    min_vertical_force: float = MIN_VERTICAL_FORCE,
) -> Any:
    """CoP on the floor plane ``z = plane_height`` from a wrench about the origin.

    ``x = (h F_x - M_y) / F_z``, ``y = (h F_y + M_x) / F_z``, ``z = h``.

    Args:
        force: ``(..., 3)`` ground reaction force, world frame [N].
        moment: ``(..., 3)`` moment about the world origin [N m].
        plane_height: Floor height [m].
        min_vertical_force: ``F_z`` below which the CoP is NaN [N].

    Returns:
        ``(..., 3)`` CoP, world frame [m]; NaN where ``F_z < min_vertical_force``.
    """
    xp = array_module(force)
    fz = force[..., 2]
    loaded = fz >= min_vertical_force
    safe = xp.where(loaded, fz, xp.ones_like(fz))
    x = (plane_height * force[..., 0] - moment[..., 1]) / safe
    y = (plane_height * force[..., 1] + moment[..., 0]) / safe
    nan = xp.full_like(fz, float("nan"))
    h = xp.full_like(fz, plane_height)
    return xp.stack(
        (xp.where(loaded, x, nan), xp.where(loaded, y, nan), xp.where(loaded, h, nan)),
        -1,
    )


def free_moment(force: Any, moment: Any, cop: Any) -> Any:
    """Vertical moment about the CoP, ``T_z = M_z - (c_x F_y - c_y F_x)`` [N m].

    Args:
        force: ``(..., 3)`` ground reaction force, world frame [N].
        moment: ``(..., 3)`` moment about the world origin [N m].
        cop: ``(..., 3)`` centre of pressure from :func:`center_of_pressure`.

    Returns:
        ``(...)`` free moment; NaN where the CoP is.
    """
    return moment[..., 2] - (cop[..., 0] * force[..., 1] - cop[..., 1] * force[..., 0])


def to_body_frame(point: Any, body_pos: Any, body_quat: Any) -> Any:
    """World points ``(..., 3)`` in a body frame (e.g. the CoP in the calcaneus frame)."""
    return quat_rotate_inverse(body_quat, point - body_pos)


def point_velocity(point: Any, ref_pos: Any, ref_linvel: Any, angvel: Any) -> Any:
    """Velocity of a point fixed to a body, ``v_ref + omega x (p - p_ref)``, world frame."""
    return ref_linvel + cross(angvel, point - ref_pos)


def slip_speed(
    point: Any,
    ref_pos: Any,
    ref_linvel: Any,
    angvel: Any,
    found: Any,
) -> Any:
    """Horizontal speed of a contact point on the foot while it is in contact.

    Args:
        point: ``(..., 3)`` contact point (e.g. a region's ``pos``), world [m].
        ref_pos: ``(..., 3)`` reference point of the foot body, world [m].
        ref_linvel: ``(..., 3)`` linear velocity of *ref_pos*, world [m/s].
        angvel: ``(..., 3)`` angular velocity of the foot body, world [rad/s].
        found: ``(...)`` matched-contact count of the sensor.

    Returns:
        ``(...)`` slip speed [m/s]; NaN where ``found == 0``.
    """
    xp = array_module(point)
    v = point_velocity(point, ref_pos, ref_linvel, angvel)
    speed = xp.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    return xp.where(found > 0, speed, xp.full_like(speed, float("nan")))
