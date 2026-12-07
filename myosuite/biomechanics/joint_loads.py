# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint contact (bone-on-bone) forces from MuJoCo force/torque sensors.

What the sensors read. A ``force``/``torque`` sensor on a site of body ``b``
reports ``cfrc_int[b]``, the wrench the parent applies to the subtree of ``b``
through the joint, moved to the site and expressed in the site frame. Since
MuJoCo 3.15 (and in MuJoCo Warp 4.1) ``mj_rnePostConstraint`` puts every
spatial-tendon force (actuator, spring, damper, limit, friction loss, equality,
armature) into ``cfrc_ext`` at the bodies along the tendon path, next to
contacts, ``xfrc_applied`` and connect/weld equalities. ``cfrc_int`` therefore
holds the joint's own transmission: the constraint reaction plus every
joint-space force (joint limits, joint springs/damping/armature/friction loss,
joint-coupling equalities, joint-transmission actuators). When every muscle
and ligament is a spatial tendon, as in ``myofullbody_v2``, that is the joint
contact force of OpenSim's JointReaction analysis: the net intersegmental
force minus the muscle and ligament forces crossing the joint. No tendon
geometry is needed. Not collected (attributed to the joint): actuators with
site, slider-crank or body transmissions, gravity compensation, fluid forces
and ``mjcb_passive`` forces.

Conventions. Force and moment are those the parent body applies *to* the child
(for the knee: femur on tibia; compression points distally). The
``myofullbody_v2`` sensors (:mod:`myosuite.core.fullbody_v2.sensors`) sit at
the joint centre in the child body's frame: x anterior, y superior, z to the
subject's right on both sides (OpenSim/ISB body axes). Units are N and N m.

Functions take NumPy arrays or torch tensors with any leading batch shape and
return the input's backend. Quaternions are ``(w, x, y, z)``.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

STANDARD_GRAVITY = 9.81
"""Gravity [m/s^2] for body-weight normalisation (Bergmann 2014's factor)."""

CONDYLE_DISTANCE = 0.04
"""Default medial-lateral distance [m] between the two tibiofemoral contact
points of :func:`knee_compartment_forces` (about 40 mm in TKA patients:
Kutzner et al. 2013; Winby et al. 2009 used subject-specific values)."""


def array_module(x: Any) -> Any:
    """``torch`` for tensors, else ``numpy`` (never imports torch)."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(x):
        return torch
    return np


def _like(x: Any, ref: Any) -> Any:
    xp = array_module(ref)
    if xp is np:
        return np.asarray(x, dtype=np.result_type(np.asarray(ref).dtype, np.float32))
    return xp.as_tensor(x, dtype=ref.dtype, device=ref.device)


def cross(a: Any, b: Any) -> Any:
    """Cross product over the last axis (NumPy or torch)."""
    xp = array_module(a)
    b = _like(b, a)
    return xp.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        -1,
    )


def quat_rotate(quat: Any, vec: Any) -> Any:
    """Rotate *vec* ``(..., 3)`` by unit quaternions *quat* ``(..., 4)`` (wxyz)."""
    quat = _like(quat, vec)
    w, u = quat[..., :1], quat[..., 1:]
    t = 2.0 * cross(u, vec)
    return vec + w * t + cross(u, t)


def quat_rotate_inverse(quat: Any, vec: Any) -> Any:
    """Rotate *vec* by the inverse of *quat*: world to body coordinates."""
    xp = array_module(vec)
    quat = _like(quat, vec)
    conj = xp.concatenate((quat[..., :1], -quat[..., 1:]), -1)
    return quat_rotate(conj, vec)


def express_in(vec: Any, from_quat: Any, to_quat: Any) -> Any:
    """Re-express *vec* from the frame with orientation *from_quat* in *to_quat*.

    Both orientations are world-frame quaternions (``site_xquat``, ``xquat``).
    """
    return quat_rotate_inverse(to_quat, quat_rotate(from_quat, vec))


def shift_moment(moment: Any, force: Any, offset: Any) -> Any:
    """Moment about a point displaced by *offset* from the current reference.

    ``M_p = M_s + (s - p) x F = M_s - offset x F`` with ``offset = p - s``, all
    in one frame.
    """
    return moment - cross(offset, force)


def joint_wrench_from_cfrc(
    cfrc_int: Any, subtree_com: Any, site_pos: Any, site_quat: Any
) -> tuple[Any, Any]:
    """What a force/torque sensor pair reads, from ``cfrc_int`` directly.

    Use after ``mj_rnePostConstraint`` (CPU) or ``mujoco_warp.rne_postconstraint``
    when the model has no force/torque sensors.

    Args:
        cfrc_int: ``(..., 6)`` ``cfrc_int`` row of the child body: moment about
            *subtree_com* then force, world orientation.
        subtree_com: ``(..., 3)`` ``subtree_com`` of the child's root body.
        site_pos: ``(..., 3)`` site position, world frame.
        site_quat: ``(..., 4)`` site orientation, world frame.

    Returns:
        ``(force, moment)`` the parent applies to the child, at the site, in the
        site frame [N, N m].
    """
    torque, force = cfrc_int[..., :3], cfrc_int[..., 3:]
    moment = shift_moment(torque, force, _like(site_pos, force) - subtree_com)
    return quat_rotate_inverse(site_quat, force), quat_rotate_inverse(site_quat, moment)


def in_body_weights(
    load: Any, body_mass: float, gravity: float = STANDARD_GRAVITY
) -> Any:
    """*load* [N] divided by the body weight ``body_mass * gravity``."""
    return load / (body_mass * gravity)


def body_to_implant_frame(
    vec: Any, side: str, slope: float = 0.0, moment: bool = False
) -> Any:
    """Body-frame vectors in OrthoLoad's right-side implant axes.

    Body axes are x anterior, y superior, z right; OrthoLoad's knee (Bergmann
    et al. 2014) and hip (Bergmann et al. 2016) frames are x lateral,
    y anterior, z superior for a right joint, and left joints are mirrored to
    the right. A left vector is first reflected through the sagittal plane
    (a force ``(x, y, -z)``, a moment ``(-x, -y, z)``), then
    ``(x, y, z)_implant = (z, x, y)_body``. The knee implant is tilted
    posteriorly by the tibial slope; *slope* [rad] rotates the result about the
    implant x axis (the implant z axis tilts towards anterior y).

    Args:
        vec: ``(..., 3)`` body-frame forces or moments.
        side: ``"r"`` or ``"l"``.
        slope: Posterior tibial slope of the implant [rad]; 0 for the hip.
        moment: *vec* is a moment (axial vector).

    Returns:
        ``(..., 3)`` implant-frame vectors.
    """
    if side not in ("r", "l"):
        raise ValueError(f"side must be 'r' or 'l', got {side!r}")
    xp = array_module(vec)
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    if side == "l":
        x, y, z = (-x, -y, z) if moment else (x, y, -z)
    c, s = float(np.cos(slope)), float(np.sin(slope))
    return xp.stack((z, c * x - s * y, s * x + c * y), -1)


def knee_compartment_forces(
    force: Any,
    moment: Any,
    side: str,
    condyle_distance: float = CONDYLE_DISTANCE,
) -> tuple[Any, Any]:
    """Medial and lateral tibiofemoral contact forces by the two-point model.

    The femur is assumed to touch the tibia at two points on the medial-lateral
    axis, ``condyle_distance / 2`` either side of the moment's reference point,
    each carrying only a force along the tibial long axis (Schipplein &
    Andriacchi 1991; Winby et al. 2009; Kutzner et al. 2013). Static balance of
    the axial force and the frontal-plane (anterior-axis) moment then gives
    ``F_med = (C + s M_x / (d/2)) / 2`` and ``F_lat = (C - s M_x / (d/2)) / 2``
    with compression ``C = -F_y`` and ``s = -1`` on the right, ``+1`` on the
    left. This is a post-processing estimate, not a model output:
    ``myofullbody_v2``'s knee is one coupled joint whose frontal moment is a
    constraint moment (the collateral ligaments are spatial tendons and are
    not in it), and the split is sensitive to *condyle_distance* and to the
    reference point. A negative value means that compartment would lift off.

    Args:
        force: ``(..., 3)`` knee contact force on the tibia, tibia frame
            (x anterior, y superior, z right).
        moment: ``(..., 3)`` contact moment on the tibia, tibia frame, about the
            point midway between the compartments (e.g. the knee sensor site,
            or shifted with :func:`shift_moment`).
        side: ``"r"`` or ``"l"``.
        condyle_distance: Distance between the two contact points [m].

    Returns:
        ``(medial, lateral)`` compressive forces [N], shape ``(...)``.
    """
    if side not in ("r", "l"):
        raise ValueError(f"side must be 'r' or 'l', got {side!r}")
    sign = -1.0 if side == "r" else 1.0
    compression = -force[..., 1]
    frontal = sign * moment[..., 0] / (0.5 * condyle_distance)
    return 0.5 * (compression + frontal), 0.5 * (compression - frontal)


def resultant(vec: Any) -> Any:
    """Euclidean norm over the last axis."""
    xp = array_module(vec)
    return xp.sqrt((vec * vec).sum(-1))
