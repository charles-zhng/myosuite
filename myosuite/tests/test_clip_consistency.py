# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Implied ground wrench, centre of pressure and single-support moments on bodies with known answers."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import clip_consistency as cc

pytestmark = pytest.mark.tier1

G = 9.81


def _box(mass: float = 3.0) -> mujoco.MjModel:
    """One free box (no contacts) under standard gravity."""
    xml = f"""<mujoco><option gravity="0 0 -{G}"/><worldbody>
      <body name="b" pos="0 0 1"><freejoint/>
        <geom type="box" size="0.1 0.2 0.3" mass="{mass}" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _leg(m_trunk: float = 50.0, m_foot: float = 2.0, d: float = 0.12) -> mujoco.MjModel:
    """A free trunk with its COM *d* ahead of a hinge (about +y) to a foot below it."""
    xml = f"""<mujoco><option gravity="0 0 -{G}"/><worldbody>
      <body name="trunk" pos="0 0 1"><freejoint/>
        <geom type="sphere" size="0.05" pos="{d} 0 0" mass="{m_trunk}" contype="0" conaffinity="0"/>
        <body name="calcn_r" pos="0 0 0">
          <joint name="ankle_angle_r" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.03" pos="0 0 -0.9" mass="{m_foot}" contype="0" conaffinity="0"/>
        </body>
      </body></worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def _translate(m: mujoco.MjModel, xyz: np.ndarray) -> np.ndarray:
    q = np.tile(m.qpos0, (len(xyz), 1))
    q[:, :3] = xyz
    return q


def test_static_body_needs_its_weight_under_its_centre_of_mass() -> None:
    m = _box()
    q = _translate(m, np.tile([0.3, -0.2, 1.0], (50, 1)))
    w = cc.implied_ground_wrench(m, q, cc.finite_difference_velocity(m, q, 0.01), 0.01)
    np.testing.assert_allclose(w.force, np.tile([0, 0, 3.0 * G], (50, 1)), atol=1e-9)
    np.testing.assert_allclose(
        cc.centre_of_pressure(w.force, w.moment)[:, :2],
        np.tile([0.3, -0.2], (50, 1)),
        atol=1e-9,
    )
    np.testing.assert_allclose(w.moment_about_com(), 0.0, atol=1e-9)


def test_accelerating_body_shifts_the_centre_of_pressure_back_by_z_a_over_g() -> None:
    m, a, z, dt = _box(), 2.0, 1.0, 0.01
    t = np.arange(200) * dt
    x = 0.5 * a * t**2
    q = _translate(m, np.stack([x, np.zeros_like(t), np.full_like(t, z)], 1))
    w = cc.implied_ground_wrench(
        m, q, cc.finite_difference_velocity(m, q, dt), dt, lowpass_hz=None
    )
    core = slice(5, -5)
    np.testing.assert_allclose(w.force[core, 0], 3.0 * a, rtol=1e-6)
    cop = cc.centre_of_pressure(w.force, w.moment)
    np.testing.assert_allclose(cop[core, 0], x[core] - z * a / G, atol=1e-6)


def test_centre_of_pressure_on_a_raised_floor() -> None:
    f = np.array([[10.0, 0.0, 100.0]])
    p = np.array([[0.2, 0.1, 0.5]])
    m = np.cross(p, f)
    np.testing.assert_allclose(
        cc.centre_of_pressure(f, m, height=0.5), [[0.2, 0.1, 0.5]], atol=1e-12
    )
    assert np.isnan(cc.centre_of_pressure(np.zeros((1, 3)), m)[:, :2]).all()


def test_single_support_moment_holds_the_trunk_over_the_foot() -> None:
    m_trunk, d = 50.0, 0.12
    m = _leg(m_trunk=m_trunk, d=d)
    q = np.tile(m.qpos0, (40, 1))
    v = cc.finite_difference_velocity(m, q, 0.01)
    tau, wrench = cc.single_support_moments(m, q, v, 0.01, "calcn_r")
    ankle = m.jnt_dofadr[m.joint("ankle_angle_r").id]
    np.testing.assert_allclose(tau[:, ankle], m_trunk * G * d, rtol=1e-9)
    np.testing.assert_allclose(tau[:, :6], 0.0, atol=1e-8)
    np.testing.assert_allclose(wrench[:, 2], (m_trunk + 2.0) * G, rtol=1e-9)


def test_window_helpers() -> None:
    c = np.tile(np.linspace(0.0, 1.0, 101), (2, 1))
    c[1, 45:] = np.nan
    np.testing.assert_allclose(cc.window_mean(c, 35, 50), [0.425, 0.395])
    np.testing.assert_allclose(cc.window_travel(c, 35, 50), [0.15, 0.09])
    np.testing.assert_allclose(
        cc.gait_cycles([0, 1, 2, 3, 4, 5]), [[1, 2], [2, 3], [3, 4]]
    )


def test_clip_consistency_of_a_static_single_support() -> None:
    m_trunk, d = 50.0, 0.12
    m = _leg(m_trunk=m_trunk, d=d)
    n, dt = 301, 0.01
    q = np.tile(m.qpos0, (n, 1))
    q[:, 0] = np.linspace(0.0, 0.3, n)
    stance = np.zeros((n, 2), bool)
    stance[:, 1] = True
    out = cc.clip_consistency(
        m, q, dt, stance, np.array([[0.0, 1.0], [1.0, 2.0]]),
        coordinates=("ankle_angle",),
    )  # fmt: skip
    mass = m_trunk + 2.0
    assert out["ankle_angle_moment_nm_kg"] == pytest.approx(m_trunk * G * d / mass)
    assert out["fz_bw"] == pytest.approx(1.0)
    assert out["ffwd_bw"] == pytest.approx(0.0, abs=1e-6)
    assert out["cop_ahead_m"] == pytest.approx(m_trunk * d / mass)
    assert out["cop_travel_m"] == pytest.approx(0.0, abs=1e-6)
    assert out["n_cycles"] == 2


def test_implied_cop_from_ankle_of_a_static_single_support() -> None:
    m_trunk, d = 50.0, 0.12
    m = _leg(m_trunk=m_trunk, d=d)
    n = 101
    q = np.tile(m.qpos0, (n, 1))
    q[:, 0] = np.linspace(0.0, 0.3, n)
    cop, ankle = cc.implied_cop_from_ankle(m, q, 0.01)
    mass = m_trunk + 2.0
    np.testing.assert_allclose(cop[5:-5], m_trunk * d / mass, atol=1e-6)
    np.testing.assert_allclose(ankle[5:-5], m_trunk * G * d / mass, rtol=1e-6)


def _plate(offset: float = 0.0) -> cc.PlateStance:
    """Two 0.6 s stances at 1 kHz; CoP ahead rising 0 -> 0.12 m, double support in the first and last 10 %."""
    t = np.arange(0, 2.0, 0.001)
    cop = np.full(len(t), np.nan)
    single = np.zeros(len(t), bool)
    st = np.array([[0.2, 0.8], [1.2, 1.8]])
    for a, b in st:
        on = (t >= a) & (t <= b)
        cop[on] = 0.12 * (t[on] - a) / (b - a) + offset
        single |= (t >= a + 0.06) & (t <= b - 0.06)
    return cc.PlateStance(t, cop, single, st, np.where(np.isfinite(cop), -0.5, np.nan))


def test_midstance_plate_check_averages_single_support_of_each_stance() -> None:
    plate = _plate()
    clip = _plate(offset=0.05)
    t = np.arange(0.1, 1.95, 0.01)
    out = cc.midstance_plate_check(
        plate,
        t,
        np.interp(t, clip.time, np.nan_to_num(clip.cop_ahead_m)),
        np.full(len(t), -0.2),
    )
    assert out["n_stances"] == 2
    assert out["plate_cop_ahead_m"] == pytest.approx(0.12 * 0.425, abs=1e-3)
    assert out["cop_offset_m"] == pytest.approx(0.05, abs=1e-3)
    assert out["ankle_offset_nm_kg"] == pytest.approx(0.3)
    assert np.isnan(out["curves"]["plate_cop"][5])
    short = cc.midstance_plate_check(plate, t[t < 1.5], t[t < 1.5] * 0, t[t < 1.5] * 0)
    assert short["n_stances"] == 1
