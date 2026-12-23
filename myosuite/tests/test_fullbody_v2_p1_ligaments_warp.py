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

CPU_SLACK_ATOL, CPU_FORCE_ATOL = 1e-14, 1e-9
"""Float64 rounding of a tendon length [m] at its slack length, and the generalized
force that a 2e5 N/m spring makes of it."""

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
    ids = lg.ligament_tendon_ids(model)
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
    ids = lg.ligament_tendon_ids(model)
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


def _tendon_spring_force(
    model: mujoco.MjModel, data: mujoco.MjData, length: np.ndarray
) -> np.ndarray:
    """Generalized force of the tendon springs at tendon lengths *length* (float32
    spring lengths, as on Warp), through the CPU tendon Jacobian."""
    jac = np.zeros((model.ntendon, model.nv))
    mujoco.mju_sparse2dense(
        jac, data.ten_J, model.ten_J_rownnz, model.ten_J_rowadr, model.ten_J_colind
    )
    lo, hi = model.tendon_lengthspring.astype(np.float32).astype(float).T
    stretch = np.maximum(length - hi, 0.0) + np.minimum(length - lo, 0.0)
    return -jac.T @ (model.tendon_stiffness * stretch)


def test_zero_force_when_slack_on_warp(model) -> None:
    """With both knees at 120 deg every ligament is slack and the CPU spring force is
    zero up to float64 rounding. The plantar fascia sits on its slack length at
    neutral toe and midfoot angles by design (taut from neutral), so rounding can put
    it taut: Warp's overshoot stays within the float32 length tolerance, and Warp's
    force is the spring law on its own lengths."""
    data, wd = _forward(model, {"knee_angle_r": 2.09, "knee_angle_l": 2.09})
    ids = lg.ligament_tendon_ids(model)
    hi = model.tendon_lengthspring[ids, 1]
    assert np.all(data.ten_length[ids] - hi <= CPU_SLACK_ATOL)
    np.testing.assert_allclose(data.qfrc_spring, 0.0, atol=CPU_FORCE_ATOL)
    length = wd.ten_length.numpy()[0].astype(float)
    assert np.all(length[ids] - hi.astype(np.float32) <= LENGTH_ATOL)
    np.testing.assert_allclose(
        wd.qfrc_spring.numpy()[0],
        _tendon_spring_force(model, data, length),
        rtol=FORCE_RTOL,
        atol=0.0,
    )
