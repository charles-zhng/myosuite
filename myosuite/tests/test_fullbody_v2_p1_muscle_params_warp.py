"""Native muscle force parameters (``muscle_params`` pass) on MuJoCo Warp 4.1."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import muscle_params as mp

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

ON = FullbodyV2SpecConfig(
    enable_v4_wraps=True, enable_muscle_params=True, enable_fingers=False
)

NWORLD = 1024
SECONDS = 5.0

FORCE_TOL = 3e-3
"""CPU/Warp actuator force over ``F``. Warp's float32 tendon lengths differ by up to
1e-5 m (``test_fullbody_v2_p1_wrapping_warp``); the steepest curve slope is the
torso's linear passive limb, ``fpmax / ((1 + passive_lmax) / 2 - 1)`` = 2.53 / 0.7
= 3.6 ``F`` per optimal length, and the shortest owned ``L0`` is 12 mm, so
3.6 * 1e-5 / 0.012 = 3e-3 ``F`` bounds it."""


def _model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return build_fullbody_v2_spec(cfg).compile()


def test_actuator_forces_match_cpu() -> None:
    """Random poses and activations: Warp's muscle forces equal CPU float64's."""
    m = _model(ON)
    probe = fp.KinematicProbe(m)
    joints = fp.independent_joints(m, probe.couplings)
    rng = np.random.default_rng(0)
    n = 64
    qpos = np.empty((n, m.nq))
    act = rng.uniform(0.0, 1.0, (n, m.na))
    for k in range(n):
        q = probe.default_qpos()
        for j in joints:
            q[m.jnt_qposadr[j]] = rng.uniform(*fp.joint_sweep_range(m, j))
        probe.set(q)
        qpos[k] = probe.data.qpos
    d = mujoco.MjData(m)
    cpu = np.empty((n, m.nu))
    for k in range(n):
        d.qpos[:] = qpos[k]
        d.act[:] = act[k]
        mujoco.mj_forward(m, d)
        cpu[k] = d.actuator_force
    with wp.ScopedDevice("cuda:0"):
        wm = mjwarp.put_model(m)
        wm.opt.warn_overflow = 0
        wd = mjwarp.put_data(m, d, nworld=n, nconmax=m.nconmax, njmax=m.njmax)
        wd.qpos.assign(qpos.astype(np.float32))
        wd.act.assign(act.astype(np.float32))
        mjwarp.forward(wm, wd)
        wp.synchronize()
        gpu = wd.actuator_force.numpy()
    names = [m.actuator(a).name for a in range(m.nu)]
    ids = [names.index(x) for x in mp.owned_muscles(names)]
    err = np.abs(gpu[:, ids] - cpu[:, ids]) / m.actuator_gainprm[ids, 2]
    print("max |dF|/F", err.max(), "median", np.median(err))
    assert err.max() < FORCE_TOL


@pytest.mark.parametrize("integrator", ["discrete", "euler", "implicitfast"])
def test_batched_five_second_rollouts_are_stable(integrator: str) -> None:
    """1024 worlds dropped 5 cm: half passive, half random excitation (resampled
    every 50 ms), 5 s; every world stays finite with ``|qvel| < 1e3``."""
    m = _model(dataclasses.replace(ON, integrator=integrator))
    probe = fp.KinematicProbe(m)
    q0 = probe.default_qpos()
    q0[2] += 0.05
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    hold = int(round(0.05 / m.opt.timestep))
    steps = int(round(SECONDS / m.opt.timestep))
    excite = np.arange(NWORLD) >= NWORLD // 2
    with wp.ScopedDevice("cuda:0"):
        wm = mjwarp.put_model(m)
        wm.opt.warn_overflow = 0
        wd = mjwarp.put_data(m, d, nworld=NWORLD, nconmax=m.nconmax, njmax=m.njmax)
        mjwarp.step(wm, wd)
        with wp.ScopedCapture() as capture:
            for _ in range(hold):
                mjwarp.step(wm, wd)
        qvel_max = 0.0
        for _ in range(steps // hold):
            ctrl = rng.uniform(0.0, 1.0, (NWORLD, m.nu)) * excite[:, None]
            wd.ctrl.assign(ctrl.astype(np.float32))
            wp.capture_launch(capture.graph)
            qvel_max = max(qvel_max, float(np.nanmax(np.abs(wd.qvel.numpy()))))
        wp.synchronize()
        q = wd.qpos.numpy()
    print(integrator, "max |qvel|", qvel_max)
    assert np.isfinite(q).all()
    assert qvel_max < 1e3
