"""P3.14 scapula_glide on MuJoCo Warp: buffers, CPU parity, batched stability.

The 1024-world, 5 s, three-integrator runs and the throughput table are in the
W5 report (Slurm scorecard); this module keeps a small regression version.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import build_fullbody_v2_spec, contacts
from myosuite.core.fullbody_v2 import scapula_glide as sg
from myosuite.tests import test_fullbody_v2_p3_scapula as cpu

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")
coupling = pytest.importorskip("myo_sim.physics.joint_coupling")

if not wp.is_cuda_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

NWORLD = 256
STEPS = 500


def _model(mode: str, kind: str) -> mujoco.MjModel:
    return build_fullbody_v2_spec(cpu.variant(mode, kind)).compile()


def _data(model: mujoco.MjModel, nworld: int, seed: int = 0) -> object:
    rng = np.random.default_rng(seed)
    q = np.tile(model.qpos0, (nworld, 1))
    q[:, 2] += 0.05
    for side in sg.SIDES:
        a = model.joint(f"shoulder_elv_{side}").qposadr[0]
        q[:, a] = rng.uniform(0.0, 2.0, nworld)
    c = coupling.JointCouplings.from_model(model)
    coupling.project_joint_couplings(c, q)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    wd = mjwarp.put_data(
        model, d, nworld=nworld, nconmax=model.nconmax, njmax=model.njmax
    )
    wd.qpos.assign(q.astype(np.float32))
    return wd


@pytest.mark.parametrize(
    "mode,kind", [("coupled", "contact"), ("spring", "contact"), ("free", "tendon")]
)
def test_batched_random_excitation_is_stable(mode: str, kind: str) -> None:
    m = _model(mode, kind)
    wm = mjwarp.put_model(m)
    wm.opt.warn_overflow = 0
    wd = _data(m, NWORLD)
    rng = np.random.default_rng(1)
    g = [m.joint(f"{a}_{s}").qposadr[0] for a, _ in sg.GIRDLE for s in sg.SIDES]
    u = [m.joint(f"{b}_{s}").qposadr[0] for _, b in sg.GIRDLE for s in sg.SIDES]
    loop = 0.0
    for k in range(STEPS):
        if k % 25 == 0:
            wd.ctrl.assign(rng.uniform(0, 1, (NWORLD, m.nu)).astype(np.float32))
        mjwarp.step(wm, wd)
        if k % 50 == 49:
            q = wd.qpos.numpy()
            loop = max(loop, float(np.abs(q[:, g] + q[:, u]).max()))
    q, v = wd.qpos.numpy(), wd.qvel.numpy()
    assert np.isfinite(q).all() and np.abs(v).max() < 1e3
    assert contacts.warp_buffer_usage(wd).ok
    assert loop < 1e-3


@pytest.mark.parametrize("mode,kind", [("spring", "contact"), ("free", "tendon")])
def test_first_steps_match_cpu(mode: str, kind: str) -> None:
    m = _model(mode, kind)
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    q[m.joint("shoulder_elv_r").qposadr[0]] = 1.2
    coupling.project_joint_couplings(coupling.JointCouplings.from_model(m), q)
    spec0 = build_fullbody_v2_spec(cpu.DEFAULT)
    coef = {s: sg.rhythm_coefficients(spec0, s) for s in sg.SIDES}
    # start on the rhythm: an off-rhythm start (girdle at 0, elevation 1.2 rad)
    # throws the light girdle against the springs and diverges by 7.5e-4 rad in
    # 16 float32 steps (Slurm 66879265)
    d.qpos[:] = cpu.girdle_rhythm_pose(m, q, coef)
    mujoco.mj_forward(m, d)
    wm = mjwarp.put_model(m)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(m, d, nworld=1, nconmax=m.nconmax, njmax=m.njmax)
    for _ in range(16):
        mujoco.mj_step(m, d)
        mjwarp.step(wm, wd)
    np.testing.assert_allclose(wd.qpos.numpy()[0], d.qpos, atol=1e-4)
    np.testing.assert_allclose(wd.ten_length.numpy()[0], d.ten_length, atol=1e-4)
