# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Trunk and arm fills of unmeasured joints on small bodies with known answers."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import unmeasured_joints as uj

pytestmark = pytest.mark.tier1


def _trunk() -> mujoco.MjModel:
    """Free pelvis, a lumbar body with the three lumbar hinges, and a thorax above it."""
    xml = """<mujoco><compiler angle="radian"/><worldbody>
      <body name="pelvis" pos="0 0 1"><freejoint/>
        <geom type="sphere" size="0.1" mass="10"/>
        <body name="lumbar5" pos="0 0 0.1">
          <joint name="flex_extension" axis="0 1 0" range="-1 1" limited="true"/>
          <joint name="lat_bending" axis="1 0 0" range="-1 1" limited="true"/>
          <joint name="axial_rotation" axis="0 0 1" range="-1 1" limited="true"/>
          <body name="torso" pos="0 0 0.1" quat="0.7071 0.7071 0 0">
            <geom type="box" size="0.15 0.25 0.1" pos="0 0.2 0" mass="30"/>
          </body>
        </body>
      </body></worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _pelvis_motion(m: mujoco.MjModel, n: int = 300) -> np.ndarray:
    """Walk along +x for 3 cycles; the pelvis tilts, lists and rotates by a few degrees."""
    t = np.linspace(0.0, 3.0, n, endpoint=False)
    q = np.tile(m.qpos0, (n, 1))
    q[:, 0] = 1.2 * t
    for k, (p, r, y) in enumerate(
        zip(
            np.radians(5) * np.sin(2 * np.pi * t),
            np.radians(3) * np.sin(2 * np.pi * t + 1),
            np.radians(4) * np.cos(2 * np.pi * t),
        )
    ):
        quat = np.zeros(4)
        mat = (_rot([0, 0, 1], y) @ _rot([0, 1, 0], p) @ _rot([1, 0, 0], r)).ravel()
        mujoco.mju_mat2Quat(quat, mat)
        q[k, 3:7] = quat
    return q


def _rot(axis: list[float], a: float) -> np.ndarray:
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, float), a)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


@pytest.mark.parametrize(
    "axes", [("pitch",), ("list",), ("rotation",), ("pitch", "list", "rotation")]
)
def test_thorax_keeps_its_mean_orientation_about_the_held_axes(axes) -> None:
    m = _trunk()
    q0 = _pelvis_motion(m)
    q, info = uj.hold_thorax_orientation(m, q0, axes)
    for a in axes:
        assert info[a]["thorax_sd_deg_before"] > 1.0
        assert info[a]["thorax_sd_deg_after"] < 1e-3
        assert info[a]["frames_at_limit"] == 0
    held = {uj.LUMBAR_JOINTS[a] for a in axes}
    for name in uj.LUMBAR_JOINTS.values():
        adr = m.jnt_qposadr[m.joint(name).id]
        changed = np.abs(q[:, adr] - q0[:, adr]).max() > 1e-3
        assert changed == (name in held)
    root = m.jnt_qposadr[0]
    np.testing.assert_array_equal(q[:, root : root + 7], q0[:, root : root + 7])


def test_pitch_hold_leaves_list_and_rotation_of_the_thorax() -> None:
    m = _trunk()
    q0 = _pelvis_motion(m)
    _, all3 = uj.hold_thorax_orientation(m, q0, ("list", "rotation"))
    q, _ = uj.hold_thorax_orientation(m, q0, ("pitch",))
    _, after = uj.hold_thorax_orientation(m, q, ("list", "rotation"))
    for a in ("list", "rotation"):
        assert after[a]["thorax_sd_deg_before"] == pytest.approx(
            all3[a]["thorax_sd_deg_before"], rel=0.05
        )


def test_unknown_axis_raises() -> None:
    with pytest.raises(ValueError, match="subset"):
        uj.hold_thorax_orientation(_trunk(), _pelvis_motion(_trunk()), ("yaw",))


def test_hejrati_model_at_its_published_inputs() -> None:
    """Eqs. 5-9 of Hejrati et al. (2016) evaluated by hand for h 1.80 m, m 78 kg, 1.2 m/s, level, male."""
    s = uj.hejrati2016_arm_swing(1.2, 1.80, 78.0)
    h, m, v = 1.80, 78.0, 1.2
    assert s.shoulder_amplitude == pytest.approx(
        -359 * h
        + 74.07 * v
        + 107 * h**2
        + 0.289 * m * v
        - 0.267 * m
        - 50.1 * h * v
        + 323
    )
    assert s.shoulder_phase == pytest.approx(-40.2 * 1.2 + 8.26 + 41.2)
    assert s.elbow_offset == pytest.approx(26.4 * 1.2 - 6.69 + 2.155)
    assert 5.0 < s.shoulder_amplitude < 25.0


def test_cycle_phase_extrapolates() -> None:
    ph = uj.cycle_phase(np.array([-0.5, 0.0, 0.5, 1.5, 2.5]), [0.0, 1.0, 2.0])
    np.testing.assert_allclose(ph, [-0.5, 0.0, 0.5, 1.5, 2.5])
    np.testing.assert_allclose(
        uj.cycle_phase(np.array([0.0, 1.6]), [0.4], 1.2), [-1 / 3, 1.0]
    )
    with pytest.raises(ValueError, match="period"):
        uj.cycle_phase(np.array([0.0]), [0.4])


def _arms() -> mujoco.MjModel:
    arm = """<body name="hum_{s}" pos="0 {y} 1.4">
          <joint name="elv_angle_{s}" axis="0 0 1" range="-95 130" limited="true"/>
          <joint name="shoulder_elv_{s}" axis="0 1 0" range="0 180" limited="true"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.04" mass="2"/>
          <body name="ulna_{s}" pos="0 0 -0.3">
            <joint name="elbow_flexion_{s}" axis="0 1 0" range="0 130" limited="true"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="1.5"/>
          </body></body>"""
    xml = (
        '<mujoco><compiler angle="degree"/><worldbody><body name="pelvis"><freejoint/>'
        '<geom type="sphere" size="0.1" mass="40"/>'
        + arm.format(s="r", y=-0.2)
        + arm.format(s="l", y=0.2)
        + "</body></worldbody></mujoco>"
    )
    return mujoco.MjModel.from_xml_string(xml)


def test_arm_swing_timing_amplitude_and_forward_shift() -> None:
    m = _arms()
    t = np.arange(0.0, 3.5, 0.01)
    q0 = np.tile(m.qpos0, (len(t), 1))
    swing = uj.ArmSwing(10.0, 2.0, 0.0, 5.0, 30.0, 36.0, "test")
    hs = {"r": [0.0, 1.0, 2.0, 3.0], "l": [0.5, 1.5, 2.5, 3.5]}
    q, info = uj.apply_arm_swing(m, q0, t, hs, swing)
    sh = np.degrees(q[:, m.jnt_qposadr[m.joint("shoulder_elv_r").id]])
    el = np.degrees(q[:, m.jnt_qposadr[m.joint("elbow_flexion_r").id]])
    sel = (t >= 1.0) & (t < 2.0)
    assert t[sel][np.argmax(sh[sel])] == pytest.approx(1.5, abs=0.011)
    assert t[sel][np.argmax(el[sel])] == pytest.approx(1.6, abs=0.011)
    assert info["r"]["shoulder_shift_deg"] == pytest.approx(8.0)
    assert sh.min() == pytest.approx(0.0, abs=1e-9)
    assert sh.max() == pytest.approx(20.0, abs=1e-6)
    assert np.degrees(q[0, m.jnt_qposadr[m.joint("elv_angle_r").id]]) == pytest.approx(
        90.0
    )
    lsh = np.degrees(q[:, m.jnt_qposadr[m.joint("shoulder_elv_l").id]])
    assert t[sel][np.argmax(lsh[sel])] == pytest.approx(1.0, abs=0.011)
