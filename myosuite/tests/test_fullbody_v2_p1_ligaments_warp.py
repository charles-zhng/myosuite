"""P1.5 ligament pass on MuJoCo Warp: tendon lengths and passive forces match CPU."""

from __future__ import annotations


import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import ligaments as lg
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

LIGS = FullbodyV2SpecConfig(
    enable_v4_wraps=True, enable_ligaments=True, segment_passive_params=True
)

POSES = [
    {},
    {"knee_angle_r": 0.0, "knee_angle_l": 1.9, "hip_rotation_r": -0.69},
    {"hip_adduction_l": 0.5, "hip_flexion_r": -0.5, "mtp_angle_r": -0.5},
    {"ankle_angle_r": -0.69, "ankle_angle_l": 0.52, "subtalar_angle_r": -0.34},
    {"shoulder_rot_r": -1.5, "shoulder_elv_l": 1.6, "shoulder_rot_l": -1.5},
    {"shoulder_elv_r": 3.0, "hip_rotation_l": 0.69, "hip_adduction_r": -0.85},
]
"""Poses with each enabled group taut somewhere; others at ``qpos0``."""

LENGTH_ATOL = 1e-5
"""Ligament tendon length [m]: float32 rounding of world positions of order 1 m."""

FORCE_RTOL, FORCE_ATOL = 1e-3, 0.05
"""Passive generalized force: stiffness up to 2e5 N/m times the length tolerance."""

WARP_NJMAX = 512
"""Constraint rows per world. mujoco-warp 4.1 fails to launch the Newton
``qfrc_constraint`` block kernel on this model with ``njmax = 2048`` (the
config default): "too many resources requested for launch"."""


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return build_fullbody_v2_spec(LIGS).compile()


def _forward(model: mujoco.MjModel, pose: dict[str, float]):
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, pose)
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice("cuda:0"):
        wm = mjwarp.put_model(model)
        wd = mjwarp.put_data(model, data, nworld=1, nconmax=128, njmax=WARP_NJMAX)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    return data, wd


@pytest.mark.parametrize("pose", POSES, ids=[str(i) for i in range(len(POSES))])
def test_ligament_lengths_and_forces_match_cpu(model, pose) -> None:
    data, wd = _forward(model, pose)
    ids = lg._ligament_tendon_ids(model)
    np.testing.assert_allclose(
        wd.ten_length.numpy()[0][ids], data.ten_length[ids], rtol=0, atol=LENGTH_ATOL
    )
    np.testing.assert_allclose(
        wd.qfrc_spring.numpy()[0], data.qfrc_spring, rtol=FORCE_RTOL, atol=FORCE_ATOL
    )
    np.testing.assert_allclose(
        wd.qfrc_passive.numpy()[0], data.qfrc_passive, rtol=FORCE_RTOL, atol=FORCE_ATOL
    )


def test_poses_load_every_group(model) -> None:
    ids = lg._ligament_tendon_ids(model)
    taut: set[str] = set()
    for pose in POSES:
        data = mujoco.MjData(model)
        data.qpos[:] = coupled_qpos(model, pose)
        mujoco.mj_forward(model, data)
        taut |= {
            model.tendon(t).name
            for t in ids
            if data.ten_length[t] > model.tendon_lengthspring[t, 1]
        }
    groups = {s.group for s in lg.enabled_strands() if lg.tendon_name(s) in taut}
    assert groups == {s.group for s in lg.enabled_strands()}


def test_zero_force_when_slack_on_warp(model) -> None:
    data, wd = _forward(model, {"knee_angle_r": 2.09, "knee_angle_l": 2.09})
    ids = lg._ligament_tendon_ids(model)
    assert np.all(data.ten_length[ids] <= model.tendon_lengthspring[ids, 1])
    np.testing.assert_array_equal(wd.qfrc_spring.numpy()[0], 0.0)
