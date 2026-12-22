# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Cost of the torque that joint limits carry, on NumPy or torch arrays.

A limit supports a joint without muscle activity, so an effort cost alone makes hanging on
it free. :func:`joint_limit_torque` sums the limit torques of a state as moments on
anatomical angles (:func:`angle_shares`). :func:`activation_prices` gives the weight of
each joint at which that support costs no less activation than the muscles would need.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings

_MIN_MOMENT = 1e-3
"""Muscle moment in N m below which a coordinate has no muscle in the tested pose."""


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
            Multiplied by a weight per joint it gives the weighted sum.
    """
    row = active & (efc_type == limit_type)
    joint = xp.where(row, efc_id, xp.zeros_like(efc_id))
    torque = xp.abs(efc_force) * share[joint]
    return xp.sum(xp.where(row, torque, xp.zeros_like(torque)), -1)


def limit_torque_from_data(data: mujoco.MjData, share: np.ndarray) -> float:
    """:func:`joint_limit_torque` of a CPU state (after ``mj_forward``)."""
    return float(
        joint_limit_torque(
            np,
            data.efc_type,
            data.efc_id,
            data.efc_force,
            np.ones(data.nefc, dtype=bool),
            int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
            share,
        )
    )


def angle_shares(model: mujoco.MjModel, name_prefix: str = "") -> np.ndarray:
    """Change of each joint's angle per unit of the anatomical angle it belongs to.

    One coordinate drives the coupled levels of the lumbar spine and one those of the
    thoracic spine, about each axis; the anatomical angle is the region's total rotation,
    the sum over its levels. A torque ``tau`` on level ``j`` is then a moment
    ``share_j * tau`` on the total angle (virtual work). Every other hinge is an
    anatomical angle of its own (share 1); slides and the free joint do not count (0).

    Args:
        model: Compiled model.
        name_prefix: Prefix of the joint names (mjlab entity, e.g. ``"robot/"``).

    Returns:
        ``(njnt,)`` shares.
    """
    from myosuite.core.fullbody_v2 import anatomy_spine, thoracic_spine  # noqa: PLC0415
    from myosuite.core.fullbody_v2.passive_params import (  # noqa: PLC0415
        coupling_jacobian,
    )

    share = (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE).astype(float)
    driver = _drivers(model)
    ids = {model.joint(j).name: j for j in range(model.njnt)}
    for region in (anatomy_spine, thoracic_spine):
        for axis in ("FE", "LB", "AR"):
            names = [name_prefix + n for n in region.level_joints(axis)]
            levels = np.array([ids[n] for n in names if n in ids], dtype=int)
            for d in np.unique(driver[levels]):
                members = levels[driver[levels] == d]
                slope = coupling_jacobian(model, int(d))[model.jnt_dofadr[members]]
                share[members] = slope / slope.sum()
    share[driver < 0] = 0.0
    return share


def activation_prices(model: mujoco.MjModel, name_prefix: str = "") -> np.ndarray:
    """Mean squared activation that 1 N m of each joint's limit torque is worth.

    The least activation for a moment ``M`` on an anatomical angle is ``a_m = M k_m /
    sum(k^2)``, with ``k_m`` the moment muscle ``m`` gives at full isometric activation.
    Mean squared activation over ``N`` muscles then rises by ``2 / (N max k)`` per N m
    where the strongest muscle becomes fully active. At that price muscles never gain by
    leaving a part of any smaller moment to the limit. It counts the muscles of the
    scored angle alone, so it is a lower bound where they also cross other joints.

    ``k`` is taken with the joint at the limit and the other joints neutral, or at
    mid-range where the neutral pose leaves the angle without any muscle moment (the
    shoulder's elevation plane with the arm hanging). Of its two limits a joint takes the
    dearer.

    Args:
        model: Compiled model; its muscles are the activation cost's.
        name_prefix: Prefix of the joint names (mjlab entity, e.g. ``"robot/"``).

    Returns:
        ``(njnt,)`` prices per N m of the torque in the joint's own limit row (the
        :func:`angle_shares` are included): the *share* of :func:`joint_limit_torque`.

    Raises:
        ValueError: If no muscle can supply the moment of a limit.
    """
    from myosuite.core.fullbody_v2.data.ligament_params import (  # noqa: PLC0415
        coupled_qpos,
    )
    from myosuite.core.fullbody_v2.passive_params import (  # noqa: PLC0415
        coupling_jacobian,
    )

    share, driver = angle_shares(model, name_prefix), _drivers(model)
    data = mujoco.MjData(model)
    scored = [
        j
        for j in range(model.njnt)
        if share[j] and driver[j] == j and model.jnt_limited[j]
    ]
    middle = {model.joint(j).name: float(model.jnt_range[j].mean()) for j in scored}
    arm = np.zeros((model.nu, model.nv))

    def strongest(joint: int, side: int, pose: dict[str, float]) -> float:
        pose = {**pose, model.joint(joint).name: float(model.jnt_range[joint, side])}
        force = _active_force(model, data, coupled_qpos(model, pose))
        mujoco.mju_sparse2dense(
            arm,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        torque = arm @ coupling_jacobian(model, joint, pose) * force
        return share[joint] * float((torque if side == 0 else -torque).max())

    price = np.zeros(model.njnt)
    for j in scored:
        k = min(strongest(j, side, {}) for side in (0, 1))
        if k < _MIN_MOMENT:
            k = min(strongest(j, side, middle) for side in (0, 1))
        if k < _MIN_MOMENT:
            raise ValueError(
                f"no muscle can supply the limit moment of {model.joint(j).name!r}"
            )
        price[j] = 2.0 / (model.nu * k)
    return share * np.where(driver >= 0, price[driver], 0.0)


def _drivers(model: mujoco.MjModel) -> np.ndarray:
    """``(njnt,)`` the independent joint that moves each joint (itself, or -1 if locked)."""
    c = JointCouplings.from_model(model)
    dof = np.arange(model.nv)
    dof[c.locked_dof] = -1
    for dep, master in zip(c.dep_dof, c.master_dof, strict=True):
        dof[dep] = dof[master]
    top = dof[model.jnt_dofadr]
    return np.where(top >= 0, model.dof_jntid[top], -1)


def _active_force(
    model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray
) -> np.ndarray:
    """``(nu,)`` isometric actuator force added by full activation at *qpos* in N
    (muscles pull with negative values); *data* is left at *qpos*."""
    ids = em.elastic_actuator_ids(model)
    params = em.ElasticMuscleParams.from_model(model) if len(ids) else None
    act = model.actuator_actadr + model.actuator_actnum - 1
    force = []
    for a in (0.0, 1.0):
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.act[act] = qpos, a
        mujoco.mj_forward(model, data)
        f = data.actuator_force.copy()
        if params is not None:
            f[ids] = -em.isometric_state(params, data.actuator_length[ids], a).tension
        force.append(f)
    return force[1] - force[0]


__all__ = [
    "activation_prices",
    "angle_shares",
    "joint_limit_torque",
    "limit_torque_from_data",
]
