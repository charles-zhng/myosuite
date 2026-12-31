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


def test_fill_gaps_fills_a_marker_selection() -> None:
    """Markers picked out of a ``(T, M, 3)`` array (not C-contiguous) are filled too."""
    x = np.arange(20.0)[:, None, None].repeat(4, 1).repeat(3, 2)
    x[3:5, 2] = np.nan
    sel = x[:, [0, 2]]
    assert not sel.flags.c_contiguous
    out, missing = mik.fill_gaps(sel, 3)
    np.testing.assert_allclose(out[3:5, 1, 0], [3.0, 4.0])
    assert not missing.any()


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


def test_functional_joint_centre_recovers_a_known_centre() -> None:
    """SCoRE finds the centre a rotating pair shares; the axis left undetermined keeps the prior."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    n = 600
    centre = np.array([0.02, 0.09, -0.08])
    ref_p = rng.normal(size=(3, 3)) * 0.1
    ref_d = rng.normal(size=(5, 3)) * 0.1 + np.array([0.0, 0.09, -0.3])
    ph = np.linspace(0.0, 12 * np.pi, n)
    rp = Rotation.from_euler(
        "xyz", np.c_[0.05 * np.sin(ph), 0.03 * np.cos(ph), 0.04 * np.sin(ph)]
    ).as_matrix()
    tp = np.c_[0.01 * ph, 0 * ph, 0.02 * np.sin(2 * ph)]
    rel = Rotation.from_euler(
        "yxz", np.c_[0.4 * np.sin(ph), 0.08 * np.sin(ph + 1), 0.1 * np.cos(ph)]
    ).as_matrix()
    rd = rp @ rel
    td = np.einsum("tij,j->ti", rp, centre) + tp - np.einsum("tij,j->ti", rd, centre)
    xp = ref_p @ rp.transpose(0, 2, 1) + tp[:, None] + 1e-3 * rng.normal(size=(n, 3, 3))
    xd = ref_d @ rd.transpose(0, 2, 1) + td[:, None] + 1e-3 * rng.normal(size=(n, 5, 3))
    fit = mik.functional_joint_centre(
        mik.cluster_poses(ref_p, xp)[:2],
        mik.cluster_poses(ref_d, xd)[:2],
        centre + [0.0, 0.03, 0.0],
    )
    err = fit.proximal - centre
    w = fit.weak_axis
    assert abs(w[1]) > 0.95
    assert np.linalg.norm(err - (err @ w) * w) < 2e-3
    assert abs(err @ w - 0.03 * w[1]) < 5e-3
    assert fit.rms_m < 5e-3


def test_circle_joint_centre_recovers_a_known_centre() -> None:
    """The knee's path gives the hip centre in the plane; the axis component keeps the prior."""
    from scipy.spatial.transform import Rotation

    centre = np.array([0.02, 0.09, -0.08])
    ph = np.linspace(0.0, 12 * np.pi, 600)
    rp = Rotation.from_euler("z", 0.3 * np.sin(ph)[:, None]).as_matrix()
    tp = np.c_[0.01 * ph, 0 * ph, 0.02 * np.sin(2 * ph)]
    rel = Rotation.from_euler("y", 0.4 * np.sin(ph)[:, None]).as_matrix()
    knee = np.einsum("tij,tj->ti", rp, centre + rel @ [0.0, 0.0, -0.4]) + tp
    prior = centre + [0.01, 0.03, -0.02]
    got = mik.circle_joint_centre((rp, tp), knee, prior, np.array([0.0, 2.0, 0.0]))
    np.testing.assert_allclose(got, [centre[0], prior[1], centre[2]], atol=1e-9)
