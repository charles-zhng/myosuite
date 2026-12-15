"""P2.10 midfoot and neck passes and the opt-in geometry parts on MuJoCo Warp: tendon
lengths and stepping match CPU."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn
from myosuite.core.fullbody_v2 import clavicle_length as cl
from myosuite.core.fullbody_v2 import thoracic_spine as ts
from myosuite.core.fullbody_v2 import wrist_wraps as ww
from myosuite.tests.support.fullbody_v2_fixes import without_fixes

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

CFGS = {
    "default": FullbodyV2SpecConfig(),
    "midfoot": without_fixes(enable_midfoot=True),
    "neck": without_fixes(enable_neck=True),
    "wrist_wraps": without_fixes(fix_wrist_wraps=True),
    "foot_intrinsics": without_fixes(enable_midfoot=True, enable_foot_intrinsics=True),
    "deep_hip_rotators": without_fixes(enable_deep_hip_rotators=True),
    "thoracic_spine": without_fixes(fix_lumbar_range=True, enable_thoracic_spine=True),
    "clavicle_length": without_fixes(fix_clavicle_length=True),
    "geometry_all+clavicle_length": without_fixes(
        fix_clavicle_length=True,
        fix_wrist_range=True,
        enable_deep_hip_rotators=True,
        enable_foot_intrinsics=True,
        fix_lumbar_range=True,
        enable_thoracic_spine=True,
    ),
    "geometry_all": without_fixes(
        fix_wrist_range=True,
        enable_deep_hip_rotators=True,
        enable_foot_intrinsics=True,
        fix_lumbar_range=True,
        enable_thoracic_spine=True,
    ),
    "geometry_all_knee": without_fixes(
        fix_wrist_range=True,
        enable_deep_hip_rotators=True,
        enable_foot_intrinsics=True,
        fix_lumbar_range=True,
        enable_thoracic_spine=True,
        fix_gastrocnemius_condyles=True,
    ),
}

LENGTH_ATOL = 1e-5
"""Tendon length [m]: float32 rounding of world positions of order 1 m."""


@pytest.fixture(scope="module", params=list(CFGS))
def model(request) -> mujoco.MjModel:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return build_fullbody_v2_spec(CFGS[request.param]).compile()


def _has_rotators(model: mujoco.MjModel) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "obtint_r") >= 0


def _has_long_clavicles(model: mujoco.MjModel) -> bool:
    from myosuite.biomechanics.shoulder_girdle_refs import (  # noqa: PLC0415
        clavicle_length,
    )

    return abs(clavicle_length(model) - cl.TARGET_LENGTH_M) < 1e-4


def _pose(model: mujoco.MjModel) -> np.ndarray:
    """A pose that moves each part the model has."""
    q = model.qpos0.copy()
    names = {model.joint(j).name for j in range(model.njnt)}
    if ts.has_thoracic_spine(model):
        q = ts.rhythm_qpos(model, "FE", 0.3, q)
        q = ts.rhythm_qpos(model, "AR", -0.2, q)
    if amn.midfoot_joint("r") in names:
        for s, v in (("r", -0.1), ("l", 0.08)):
            q[model.jnt_qposadr[model.joint(amn.midfoot_joint(s)).id]] = v
            q[model.jnt_qposadr[model.joint(f"mtp_angle_{s}").id]] = -0.3
    if ww.row_joint("r") in names:
        for s, v in (("r", 1.2), ("l", -1.2)):
            q[model.jnt_qposadr[model.joint(f"flexion_{s}").id]] = v
            q[model.jnt_qposadr[model.joint(ww.row_joint(s)).id]] = (
                ww.ROW_SHARE - 1
            ) * v
    if _has_rotators(model):
        for s, v in (("r", 0.4), ("l", -0.3)):
            q[model.jnt_qposadr[model.joint(f"hip_flexion_{s}").id]] = 0.8
            q[model.jnt_qposadr[model.joint(f"hip_rotation_{s}").id]] = v
    neck = amn.neck_pose({"pitch2": 0.4, "roll2": -0.3, "yaw1": 0.4})
    if set(neck) <= names:
        for j, v in neck.items():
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
        or model.joint(j).name in {ts.master_joint(a) for a in ("FE", "LB", "AR")}
        and ts.has_thoracic_spine(model)
        or model.joint(j).name.startswith("hip_rotation")
        and _has_rotators(model)
        or model.joint(j).name.startswith(("elv_angle", "shoulder_elv", "shoulder_rot"))
        and _has_long_clavicles(model)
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
