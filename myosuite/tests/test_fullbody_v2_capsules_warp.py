"""Knee and hip capsules (``enable_knee_capsule``, ``enable_hip_capsule``) on MuJoCo Warp.

The capsule tendons' passive moment about their joint, and the whole passive spring
force, match CPU MuJoCo on the default body and on ``rigid()``.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import ligaments as lg
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

BODIES = ("default", "rigid")
KNEE_DEG = (0.0, 2.0, 5.0, 10.0, 20.0, 29.0, 31.0, 60.0)
HIP_DEG = (-20.0, -15.0, -12.0, -6.0, 0.0, 30.0)
"""Joint angles [deg] across each capsule's engagement angle (knee 30, hip -5.75)."""

MOMENT_RTOL, MOMENT_ATOL = 1e-3, 0.02
"""Capsule moment [N m]: float32 difference of two spring forces that include the
ligaments (as ``test_fullbody_v2_p1_ligaments_warp``'s force tolerance, tightened)."""
FORCE_RTOL, FORCE_ATOL = 1e-3, 0.05
"""Whole passive spring force: ``test_fullbody_v2_p1_ligaments_warp``'s tolerance."""
WARP_NJMAX = 512
"""As ``test_fullbody_v2_p1_ligaments_warp``."""


@pytest.fixture(autouse=True)
def _gpu() -> None:
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")


@functools.cache
def _model(body: str, capsules: bool) -> mujoco.MjModel:
    make = FullbodyV2SpecConfig.rigid if body == "rigid" else FullbodyV2SpecConfig
    cfg = make(enable_knee_capsule=capsules, enable_hip_capsule=capsules)
    return compile_spec(build_fullbody_v2_spec(cfg))


@functools.cache
def _warp_model(body: str, capsules: bool):  # noqa: ANN202
    with wp.ScopedDevice("cuda:0"):
        return mjwarp.put_model(_model(body, capsules))


def _spring(
    body: str, capsules: bool, pose: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """``qfrc_spring`` at the coupled *pose* on CPU and on Warp."""
    model = _model(body, capsules)
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, pose)
    mujoco.mj_forward(model, data)
    wm = _warp_model(body, capsules)
    with wp.ScopedDevice("cuda:0"):
        wd = mjwarp.put_data(model, data, nworld=1, nconmax=128, njmax=WARP_NJMAX)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    return data.qfrc_spring.copy(), wd.qfrc_spring.numpy()[0].astype(float)


def _cases() -> list:
    return [
        pytest.param(body, f"{joint}_{side}", deg, id=f"{body}-{joint}_{side}-{deg:g}")
        for body in BODIES
        for joint, angles in (("knee_angle", KNEE_DEG), ("hip_flexion", HIP_DEG))
        for side in ("r", "l")
        for deg in angles
    ]


@pytest.mark.parametrize(("body", "joint", "deg"), _cases())
def test_capsule_moment_matches_cpu(body: str, joint: str, deg: float) -> None:
    on, off = _model(body, True), _model(body, False)
    pose = {joint: float(np.radians(deg))}
    cpu_on, warp_on = _spring(body, True, pose)
    cpu_off, warp_off = _spring(body, False, pose)
    dof = int(on.jnt_dofadr[on.joint(joint).id])
    assert int(off.jnt_dofadr[off.joint(joint).id]) == dof
    cpu, warp = cpu_on[dof] - cpu_off[dof], warp_on[dof] - warp_off[dof]
    q = np.radians(deg)
    if joint.startswith("hip"):
        want = float(lg.hip_capsule_moment(q))
    else:
        want = (
            float(lg.knee_capsule_moment(q))
            if deg < lg.KNEE_CAPSULE_ENGAGE_DEG
            else 0.0
        )
    print(f"{joint} {deg:g} deg: CPU {cpu:.4f}, Warp {warp:.4f}, target {want:.4f} N m")
    assert warp == pytest.approx(cpu, rel=MOMENT_RTOL, abs=MOMENT_ATOL)
    assert cpu == pytest.approx(want, abs=0.2)
    np.testing.assert_allclose(warp_on, cpu_on, rtol=FORCE_RTOL, atol=FORCE_ATOL)


@pytest.mark.parametrize("body", BODIES)
def test_capsule_tendons_slack_beyond_engagement_on_warp(body: str) -> None:
    """Knees at 60 deg and hips at 30 deg flexion: the capsules add nothing on Warp."""
    pose = {
        "knee_angle_r": np.radians(60.0),
        "knee_angle_l": np.radians(60.0),
        "hip_flexion_r": np.radians(30.0),
        "hip_flexion_l": np.radians(30.0),
    }
    _, warp_on = _spring(body, True, pose)
    _, warp_off = _spring(body, False, pose)
    np.testing.assert_allclose(warp_on, warp_off, rtol=0, atol=1e-4)
