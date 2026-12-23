"""P2.11 spine pass on MuJoCo Warp: torso tendon lengths, springs and stepping match CPU."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_spine as asp

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

SPINE = FullbodyV2SpecConfig(
    enable_flexible_spine=True,
    spine_wrap_body=True,
    fix_lumbar_range=False,
    enable_thoracic_spine=False,
    fix_trunk_muscle_paths=False,
    fix_thoracic_erector_paths=False,
    fix_trunk_mass=False,
    fix_trunk_com=False,
    enable_thoracic_extensors=False,
)
COUPLED = dataclasses.replace(
    SPINE, spine_compliant_axes=(), spine_wrap_body=False, spine_ligaments=True
)
THORACIC = dataclasses.replace(SPINE, spine_thoracic=True)
SEGMENTAL = FullbodyV2SpecConfig(
    fix_trunk_muscle_paths=False, fix_thoracic_erector_paths=False
)
"""The coupled lumbar spine with the twelve thoracic levels (``thoracic_spine``)."""
TRUNK_MUSCLES = dataclasses.replace(SPINE, fix_trunk_muscle_paths=True)
ERECTORS = dataclasses.replace(
    SEGMENTAL, fix_trunk_muscle_paths=True, fix_thoracic_erector_paths=True
)
"""The segmental spine with the lumbar and thoracic erector paths."""

TORSO = ("IL_", "LTpT", "LTpL", "MF_", "QL_", "Ps_", "EO", "IO", "rect_abd", "lig_")

POSES = [("FE", -0.9), ("FE", 0.4), ("LB", 0.4), ("AR", 0.1)]
"""(axis, total lumbar rotation [rad]) on the rhythm."""

LENGTH_ATOL = 1e-5
"""Tendon length [m]: float32 rounding of world positions of order 1 m."""

FORCE_RTOL, FORCE_ATOL = 1e-3, 0.05
"""Spring generalized force [N m]."""


@pytest.fixture(
    scope="module",
    params=[SPINE, COUPLED, THORACIC, SEGMENTAL, TRUNK_MUSCLES, ERECTORS],
    ids=["compliant", "coupled", "thoracic", "segmental", "trunk_muscles", "erectors"],
)
def model(request) -> mujoco.MjModel:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return build_fullbody_v2_spec(request.param).compile()


def _put(model: mujoco.MjModel, data: mujoco.MjData, nworld: int = 1):
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(
        model, data, nworld=nworld, nconmax=model.nconmax, njmax=model.njmax
    )
    return wm, wd


@pytest.mark.parametrize("pose", POSES, ids=[f"{a}{t:+}" for a, t in POSES])
def test_torso_lengths_and_springs_match_cpu(model, pose) -> None:
    axis, total = pose
    data = mujoco.MjData(model)
    data.qpos[:] = asp.rhythm_qpos(model, axis, total)
    mujoco.mj_forward(model, data)
    ids = [i for i in range(model.ntendon) if model.tendon(i).name.startswith(TORSO)]
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(model, data)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    np.testing.assert_allclose(
        wd.ten_length.numpy()[0][ids], data.ten_length[ids], rtol=0, atol=LENGTH_ATOL
    )
    np.testing.assert_allclose(
        wd.qfrc_spring.numpy()[0], data.qfrc_spring, rtol=FORCE_RTOL, atol=FORCE_ATOL
    )


def test_steps_stay_finite_and_close(model) -> None:
    """64 worlds, 250 steps (0.5 s) of random excitation: finite, and world 0
    tracks CPU float64 on the lumbar (and thoracic) joints."""
    rng = np.random.default_rng(0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lumbar = np.array(
        list(asp.lumbar_qpos_addresses(model).values())
        + list(asp.thoracic_qpos_addresses(model).values())
    )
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
    assert np.abs(q[0, lumbar] - data.qpos[lumbar]).max() < 0.02


@pytest.mark.parametrize("axis", ["FE", "LB", "AR"])
def test_thoracic_pose_lengths_match_cpu(axis: str) -> None:
    """Torso tendon lengths and springs at 80% of each thoracic limit."""
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    m = build_fullbody_v2_spec(THORACIC).compile()
    data = mujoco.MjData(m)
    j = m.joint(asp.THORACIC_JOINTS[axis]).id
    data.qpos[m.jnt_qposadr[j]] = 0.8 * m.jnt_range[j, 1]
    mujoco.mj_forward(m, data)
    ids = [i for i in range(m.ntendon) if m.tendon(i).name.startswith(TORSO)]
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(m, data)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    np.testing.assert_allclose(
        wd.ten_length.numpy()[0][ids], data.ten_length[ids], rtol=0, atol=LENGTH_ATOL
    )
    np.testing.assert_allclose(
        wd.qfrc_spring.numpy()[0], data.qfrc_spring, rtol=FORCE_RTOL, atol=FORCE_ATOL
    )


@pytest.mark.parametrize("cfg", [THORACIC, SEGMENTAL], ids=["lumped", "segmental"])
def test_thoracic_drop_1024_worlds(cfg: FullbodyV2SpecConfig) -> None:
    """1024 worlds, 1 s passive drop from 5 cm: finite, no buffer overflow (the
    solver iteration caps are hit with or without the joint)."""
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    m = build_fullbody_v2_spec(cfg).compile()
    data = mujoco.MjData(m)
    data.qpos[2] += 0.05
    mujoco.mj_forward(m, data)
    overflow = 0
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(m, data, nworld=1024)
        for k in range(int(1.0 / m.opt.timestep)):
            mjwarp.step(wm, wd)
            if k % 25 == 0:
                overflow |= int(np.bitwise_or.reduce(wd.overflow.numpy().ravel()))
        wp.synchronize()
    solver = int(mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS)
    assert overflow & ~solver == 0, mjwarp.OverflowType(overflow)
    assert np.isfinite(wd.qpos.numpy()).all() and np.isfinite(wd.qvel.numpy()).all()


@pytest.mark.parametrize("axis", ["FE", "LB", "AR"])
def test_segmental_thoracic_pose_lengths_match_cpu(axis: str) -> None:
    """Torso tendon lengths and springs with the twelve thoracic levels at 80 % of
    the thoracic range on their rhythm."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    m = build_fullbody_v2_spec(SEGMENTAL).compile()
    data = mujoco.MjData(m)
    total = 0.8 * ts.load_thoracic_params().range_of(axis)[1]
    data.qpos[:] = ts.rhythm_qpos(m, axis, total)
    mujoco.mj_forward(m, data)
    ids = [i for i in range(m.ntendon) if m.tendon(i).name.startswith(TORSO)]
    with wp.ScopedDevice("cuda:0"):
        wm, wd = _put(m, data)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    np.testing.assert_allclose(
        wd.ten_length.numpy()[0][ids], data.ten_length[ids], rtol=0, atol=LENGTH_ATOL
    )
    np.testing.assert_allclose(
        wd.qfrc_spring.numpy()[0], data.qfrc_spring, rtol=FORCE_RTOL, atol=FORCE_ATOL
    )
