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
springs of its coupled levels, ``sum_i k_i s_i^2``, with the springs' neutral
tangent ``k_i``: :func:`~myosuite.core.fullbody_v2.thoracic_spine.compliance_split`
reads ``jnt_stiffness``, not the cubic terms of ``fix_spine_passive``). With Zhang et
al. 2020's curves and Liebsch et al. 2017's rib-cage factor the lumbar share is about
56 % in flexion-extension, 60 % in lateral bending and 18 % in axial rotation.

In vivo, from the regional ranges of maximal voluntary bends measured in the same
people (lumbar share = lumbar / (lumbar + T1-T12)):

* flexion-extension 0.64-0.74: Narimani & Arjmand 2018 (J Biomech 69:169, abstract;
  inertial sensors, 22 men, standing): flexion lumbar 55.4 +- 12.4, thoracic 19.9 +-
  6.4 deg (0.74), extension 23.4 +- 10.1 and 11.7 +- 3.4 deg (0.67); Hajibozorgi &
  Arjmand 2016 (J Biomech 49:913, abstract; inertial sensors, standing): flexion
  50.2 +- 7.0 and 20.5 +- 6.5 deg (0.71); in forward bending Wilk et al. 2006 (Spine
  31:309; 25 controls, marker triads) 63 and 25 deg (0.72) and Seerden et al. 2021
  (Musculoskelet Sci Pract 53:102368; 23 controls, markers; upper and lower lumbar,
  three thoracic segments summed) 46.6 and 25.8 deg (0.64), both as printed in Fayad
  et al. 2022 (BMC Musculoskelet Disord 23:1080, Table 7);
* lateral bending 0.40-0.48: Narimani & Arjmand 2018 left 16.4 +- 7.2 and 24.5 +- 7.4,
  right 18.3 +- 5.7 and 26.5 +- 6.1 deg (0.40, 0.41); Wilk et al. 2006 52 and 56 deg
  (0.48); Seerden et al. 2021 20.4 and 23.2 deg (0.47), the last two from Fayad et al.
  2022, Table 7;
* axial rotation 0.17-0.20: Narimani & Arjmand 2018 left 7.5 +- 4.5 and 33.5 +- 10.0,
  right 9.2 +- 7.3 and 37.1 +- 11.7 deg (0.18, 0.20); Fujii et al. 2007 (Eur Spine J
  16:1867): the lumbar spine carries 17 % of whole-trunk rotation.

The model's flexion-extension share lies below and its lateral-bending share above
these ranges (strict expected failures with the numbers); the in vivo walking studies
(skin markers) span 0.32-0.58 in the sagittal and 0.31-0.60 in the frontal plane
between marker sets and segment definitions, too wide to test.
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
DOCUMENTED_LUMBAR_SHARE = {"FE": 0.56, "LB": 0.60, "AR": 0.18}
IN_VIVO_LUMBAR_SHARE = {"FE": (0.64, 0.74), "LB": (0.40, 0.48), "AR": (0.17, 0.20)}
"""Lowest and highest study-mean lumbar share of maximal voluntary bends (module doc)."""
IN_VIVO_XFAIL = {
    "FE": "DEFECT: lumbar share of a flexion-extension bend 0.558 (neutral-tangent "
    "stiffness: lumbar 17.2, thoracic 21.7 N m/rad), below the in vivo 0.64-0.74 "
    "(Narimani 2018, Hajibozorgi 2016, Wilk 2006, Seerden 2021)",
    "LB": "DEFECT: lumbar share of a lateral bend 0.604 (neutral-tangent stiffness: "
    "lumbar 9.9, thoracic 15.1 N m/rad), above the in vivo 0.40-0.48 (Narimani "
    "2018, Wilk 2006, Seerden 2021)",
}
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


@pytest.mark.parametrize(
    "axis",
    [
        pytest.param(a, marks=pytest.mark.xfail(strict=True, reason=IN_VIVO_XFAIL[a]))
        if a in IN_VIVO_XFAIL
        else a
        for a in ("FE", "LB", "AR")
    ],
)
def test_trunk_split_within_in_vivo_regional_shares(axis: str) -> None:
    """The fitter's split lies within the in vivo lumbar shares of trunk bends."""
    m = _model()
    lum, tho, ratio = ts.compliance_split(m)[axis]
    tl, _ = _total_and_stiffness(
        m, m.joint(lum).name, lambda mm, q: asp.total_angle(mm, q, axis)
    )
    tt, _ = _total_and_stiffness(
        m, m.joint(tho).name, lambda mm, q: ts.total_angle(mm, q, axis)
    )
    share = tl / (tl + ratio * tt)
    lo, hi = IN_VIVO_LUMBAR_SHARE[axis]
    print(axis, share, (lo, hi))
    assert lo <= share <= hi
