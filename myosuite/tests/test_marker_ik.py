# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Skin-marker IK (:mod:`myosuite.biomechanics.marker_ik`) on synthetic data."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import marker_ik as mik
from myosuite.biomechanics.retarget import Landmark, RefitConfig

pytestmark = pytest.mark.tier1

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="trunk" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.15 0.2" mass="10"/>
      <body name="thigh" pos="0 -0.1 -0.2">
        <joint name="hip" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="5"/>
        <body name="shank" pos="0 0 -0.4">
          <joint name="knee" type="hinge" axis="0 1 0" range="-2 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.04" mass="3"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

OFFSETS = {
    "T1": ("trunk", (0.1, 0.1, 0.1)), "T2": ("trunk", (-0.1, 0.1, 0.0)),
    "T3": ("trunk", (0.1, -0.1, -0.1)), "T4": ("trunk", (0.0, 0.15, 0.2)),
    "H1": ("thigh", (0.05, 0.0, -0.1)), "H2": ("thigh", (0.0, -0.05, -0.3)),
    "S1": ("shank", (0.04, 0.0, -0.1)), "S2": ("shank", (0.0, -0.04, -0.35)),
}  # fmt: skip


def _markers(m: mujoco.MjModel, q: np.ndarray) -> dict[str, np.ndarray]:
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    out = {}
    for n, (b, off) in OFFSETS.items():
        i = m.body(b).id
        out[n] = d.xpos[i] + d.xmat[i].reshape(3, 3) @ np.array(off)
    return out


def test_harrington_hip_centres_of_a_level_pelvis() -> None:
    lasi, rasi = np.array([0.0, 0.12, 1.0]), np.array([0.0, -0.12, 1.0])
    sacr = np.array([-0.16, 0.0, 1.0])
    left, right = mik.harrington_hip_centres(lasi, rasi, sacr)
    pw, pd = 240.0, 160.0
    np.testing.assert_allclose(left[1], 1e-3 * (0.33 * pw + 7.3))
    np.testing.assert_allclose(right[1], -1e-3 * (0.33 * pw + 7.3))
    np.testing.assert_allclose(left[0], 1e-3 * (-0.24 * pd - 9.9))
    np.testing.assert_allclose(left[2], 1.0 + 1e-3 * (-0.30 * pw - 10.9))


def test_fill_gaps_fills_short_runs_only() -> None:
    x = np.arange(20.0)[:, None].repeat(3, 1)
    x[3:5] = np.nan
    x[10:16] = np.nan
    out, missing = mik.fill_gaps(x, 3)
    np.testing.assert_allclose(out[3:5, 0], [3.0, 4.0])
    assert missing[10:16].all() and not missing[:10].any()


def test_calibration_and_fit_recover_the_pose() -> None:
    m = mujoco.MjModel.from_xml_string(XML)
    static_q = m.qpos0.copy()
    static = _markers(m, static_q)
    markers = [Landmark(n, b) for n, (b, _) in OFFSETS.items()]
    anatomical = {
        n: np.array(off) for n, (_, off) in OFFSETS.items() if n.startswith("T")
    }
    anatomical |= {"H1": np.array(OFFSETS["H1"][1]), "S2": np.array(OFFSETS["S2"][1])}
    cal = mik.calibrate_markers(m, static, markers, anatomical)
    assert max(cal.static_error_m.values()) < 1e-6
    placed = {lm.source: np.array(lm.pos) for lm in cal.lmap.landmarks}
    for n, (_, off) in OFFSETS.items():
        np.testing.assert_allclose(placed[n], off, atol=1e-6)
    t = np.linspace(0.0, 1.0, 30)
    q = np.repeat(static_q[None], len(t), 0)
    q[:, 0] += 0.5 * t
    q[:, 7] = 0.6 * np.sin(2 * np.pi * t)
    q[:, 8] = -0.8 * (1 - np.cos(2 * np.pi * t)) / 2
    tracks = {n: np.stack([_markers(m, qq)[n] for qq in q]) for n in OFFSETS}
    fit = mik.fit_markers(m, cal.lmap, tracks, static_q, RefitConfig(smooth_weight=0.0))
    assert fit.summary()["max_mm"] < 1e-3
    np.testing.assert_allclose(fit.qpos[:, 7:], q[:, 7:], atol=1e-5)
