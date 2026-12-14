"""P2.10 midfoot and neck passes on MuJoCo Warp: tendon lengths and stepping match CPU."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn
from myosuite.core.fullbody_v2 import wrist_wraps as ww

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

CFGS = {
    "midfoot": FullbodyV2SpecConfig(enable_midfoot=True),
    "neck": FullbodyV2SpecConfig(enable_neck=True),
    "wrist_wraps": FullbodyV2SpecConfig(fix_wrist_wraps=True),
    "foot_intrinsics": FullbodyV2SpecConfig(
        enable_midfoot=True, enable_foot_intrinsics=True
    ),
}

LENGTH_ATOL = 1e-5
"""Tendon length [m]: float32 rounding of world positions of order 1 m."""


@pytest.fixture(scope="module", params=list(CFGS))
def model(request) -> mujoco.MjModel:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return build_fullbody_v2_spec(CFGS[request.param]).compile()


def _pose(model: mujoco.MjModel) -> np.ndarray:
    q = model.qpos0.copy()
    names = {model.joint(j).name for j in range(model.njnt)}
    if amn.midfoot_joint("r") in names:
        for s, v in (("r", -0.1), ("l", 0.08)):
            q[model.jnt_qposadr[model.joint(amn.midfoot_joint(s)).id]] = v
            q[model.jnt_qposadr[model.joint(f"mtp_angle_{s}").id]] = -0.3
    elif ww.row_joint("r") in names:
        for s, v in (("r", 1.2), ("l", -1.2)):
            q[model.jnt_qposadr[model.joint(f"flexion_{s}").id]] = v
            q[model.jnt_qposadr[model.joint(ww.row_joint(s)).id]] = (
                ww.ROW_SHARE - 1
            ) * v
    else:
        for j, v in amn.neck_pose({"pitch2": 0.4, "roll2": -0.3, "yaw1": 0.4}).items():
            q[model.jnt_qposadr[model.joint(j).id]] = v
    return q


def _put(model: mujoco.MjModel, data: mujoco.MjData, nworld: int = 1):
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(
        model, data, nworld=nworld, nconmax=model.nconmax, njmax=model.njmax
    )
    return wm, wd


def test_tendon_lengths_match_cpu(model) -> None:
    data = mujoco.MjData(model)
    data.qpos[:] = _pose(model)
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(model, data)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    np.testing.assert_allclose(
        wd.ten_length.numpy()[0], data.ten_length, rtol=0, atol=LENGTH_ATOL
    )


def test_steps_stay_finite_and_close(model) -> None:
    """64 worlds, 250 steps (0.5 s) of random excitation: finite, and world 0
    tracks CPU float64 on the new joints."""
    rng = np.random.default_rng(0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    new = [
        model.jnt_qposadr[j]
        for j in range(model.njnt)
        if model.joint(j).name.startswith(
            ("midfoot_angle", "C7_T1", "C1_C2", "proximal_row_flexion")
        )
    ]
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(model, data, nworld=64)
        ctrl = rng.uniform(0.0, 1.0, model.nu)
        data.ctrl[:] = ctrl
        wd.ctrl.assign(np.tile(ctrl, (64, 1)).astype(np.float32))
        for _ in range(250):
            mujoco.mj_step(model, data)
            mjwarp.step(wm, wd)
        wp.synchronize()
    q = wd.qpos.numpy()
    assert np.isfinite(q).all()
    assert np.abs(q[0, new] - data.qpos[new]).max() < 0.02
