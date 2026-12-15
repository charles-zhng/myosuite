# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A trunk orientation target is split between the lumbar and thoracic spine by compliance.

The KIT (SMPL+H ``Spine3``) and van der Zee (acromion markers) fits constrain only the
whole trunk's orientation on the pelvis, while the default body turns it on a lumbar
and a thoracic master per axis. The landmark IK splits such a bend as the passive
chain would: the minimum-elastic-energy pose, in which each part takes a share of the
total angle inversely proportional to its stiffness on its total angle (the joint
springs of its coupled levels, ``sum_i k_i s_i^2``). From the model's stiffnesses the
lumbar share is about 49 % in flexion-extension, 43 % in lateral bending and 17 % in
axial rotation (Fujii et al. 2007: the lumbar spine carries 17 % of whole-trunk
rotation, as ``spine_params.json`` cites).
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.retarget import (
    Landmark,
    LandmarkIK,
    LandmarkMap,
    OrientationTarget,
)
from myosuite.core.fullbody_v2 import anatomy_spine as asp
from myosuite.core.fullbody_v2 import thoracic_spine as ts
from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body, resolve_model
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

pytestmark = pytest.mark.tier2

BEND_DEG = {"FE": -10.0, "LB": 8.0, "AR": 6.0}
DOCUMENTED_LUMBAR_SHARE = {"FE": 0.49, "LB": 0.43, "AR": 0.17}
AXIS = {"FE": 2, "LB": 0, "AR": 1}
"""Torso-frame axis of each trunk rotation (the lumbar hinges' axes at ``qpos0``)."""


@functools.cache
def _model() -> mujoco.MjModel:
    return compiled_body(resolve_model("myofullbody_v2"))


def _total_and_stiffness(m: mujoco.MjModel, master: str, total) -> tuple[float, float]:
    """Total angle per unit master angle and spring stiffness on the total angle."""
    q = m.qpos0.copy()[None]
    q[0, m.jnt_qposadr[m.joint(master).id]] += 1e-3
    project_joint_couplings(JointCouplings.from_model(m), q)
    dq = q[0] - m.qpos0
    hinges = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    energy2 = sum(m.jnt_stiffness[j] * dq[m.jnt_qposadr[j]] ** 2 for j in hinges)
    tot = total(m, q[0])
    return tot / 1e-3, energy2 / tot**2


def _lumbar_share(m: mujoco.MjModel, axis: str) -> float:
    _, kl = _total_and_stiffness(
        m, asp.MASTER_JOINTS[axis], lambda mm, q: asp.total_angle(mm, q, axis)
    )
    _, kt = _total_and_stiffness(
        m, ts.master_joint(axis), lambda mm, q: ts.total_angle(mm, q, axis)
    )
    return kt / (kl + kt)


@pytest.mark.parametrize("axis", ["FE", "LB", "AR"])
def test_trunk_bend_is_split_by_compliance(axis: str) -> None:
    m = _model()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pel, tor = m.body("pelvis").id, m.body("torso").id
    rot = np.zeros(3)
    rot[AXIS[axis]] = np.radians(BEND_DEG[axis])
    dquat = np.empty(4)
    mujoco.mju_axisAngle2Quat(dquat, rot / np.linalg.norm(rot), np.linalg.norm(rot))
    target = np.empty(4)
    mujoco.mju_mulQuat(target, d.xquat[tor], dquat)  # torso-frame rotation
    lmap = LandmarkMap(
        name="trunk-bend",
        version="1",
        landmarks=(Landmark("P", "pelvis", weight=10.0),),
        orientations=(
            OrientationTarget("pelvis", "pelvis", 10.0),
            OrientationTarget("torso", "torso", 1.0),
        ),
    )
    ik = LandmarkIK(m, lmap)
    pos = d.xpos[pel][None].copy()
    quat = np.stack([d.xquat[pel], target])
    q, _ = ik.solve(m.qpos0.copy(), pos, quat)

    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    err = np.empty(4)
    neg = np.empty(4)
    mujoco.mju_negQuat(neg, target)
    mujoco.mju_mulQuat(err, d.xquat[tor], neg)
    vel = np.empty(3)
    mujoco.mju_quat2Vel(vel, err, 1.0)
    assert np.linalg.norm(vel) < 1e-4, np.degrees(np.linalg.norm(vel))

    lum = asp.total_angle(m, q, axis)
    tho = ts.total_angle(m, q, axis)
    share = lum / (lum + tho)
    expected = _lumbar_share(m, axis)
    print(axis, np.degrees([lum, tho]), share, expected)
    assert expected == pytest.approx(DOCUMENTED_LUMBAR_SHARE[axis], abs=0.01)
    assert share == pytest.approx(expected, abs=0.01)
