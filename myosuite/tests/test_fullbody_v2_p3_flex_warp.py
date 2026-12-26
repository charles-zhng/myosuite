"""P3.13 flex pads on MuJoCo Warp 4.1: support limits, CPU agreement, stability, cost."""

from __future__ import annotations

import dataclasses
import time

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import build_fullbody_v2_spec, contacts
from myosuite.core.fullbody_v2 import flex_pads as fp
from myosuite.tests import test_fullbody_v2_p3_flex as cpu

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

if not wp.is_cuda_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

P = cpu.P


def _put(model: mujoco.MjModel, nworld: int, nconmax: int = 64, njmax: int = 256):
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return wm, mjwarp.put_data(model, data, nworld=nworld, nconmax=nconmax, njmax=njmax)


def _rig_compression(model: mujoco.MjModel, wd) -> np.ndarray:
    a, n = model.flex_vertadr[0], model.flex_vertnum[0]
    bodies = model.flex_vertbodyid[a : a + n]
    face = (bodies != model.body(fp.RIG_BODY).id) & (model.body_pos[bodies, 2] < 1e-9)
    z = wd.flexvert_xpos.numpy()[:, a : a + n][:, face, 2].mean(axis=1)
    return z - wd.qpos.numpy()[:, model.joint("rig_z").qposadr[0]]


def test_heightfield_is_unsupported_with_flex() -> None:
    """Observed: put_model refuses flex + height field (the pass guards earlier)."""
    spec = fp.rig_spec(P.heel, P.contact, cpu.HEEL_SIZE, (2, 2, 2))
    spec.add_hfield(
        name="t", size=[1, 1, 0.1, 0.01], nrow=4, ncol=4, userdata=[0.0] * 16
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="t", pos=[3, 0, 0]
    )
    model = spec.compile()
    with pytest.raises(NotImplementedError, match="HField"):
        mjwarp.put_model(model)
    with pytest.raises(ValueError, match="height-field"):
        fp.check_terrain(model)


def test_snh_needs_discrete_on_warp() -> None:
    model = fp.rig_spec(P.heel, P.contact, cpu.HEEL_SIZE, (2, 2, 2)).compile()
    model.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    with pytest.raises(ValueError, match="discrete"):
        mjwarp.put_model(model)


@pytest.mark.parametrize("region", ["heel", "fingertip"])
def test_force_deflection_matches_cpu(region: str) -> None:
    """One world per load; float32 Warp vs float64 CPU after a 0.6 s settle."""
    if region == "heel":
        block, size, counts, stop, mass = (
            P.heel,
            cpu.HEEL_SIZE,
            (3, 3, 2),
            P.heel.value("protrusion"),
            1.0,
        )
        loads = np.geomspace(5.0, 300.0, 16)
    else:
        block, size, counts, stop, mass = (
            P.fingertip,
            cpu.FINGER_SIZE,
            (2, 2, 2),
            None,
            0.01,
        )
        loads = np.geomspace(0.05, 3.0, 16)
    model = fp.rig_spec(
        block, P.contact, size, counts, stop=stop, load_mass=mass
    ).compile()
    comp_cpu, _ = fp.force_deflection(model, loads)
    dof = model.joint("rig_z").dofadr[0]
    model.dof_damping[dof] = 50.0
    wm, wd = _put(model, len(loads))
    q = np.zeros((len(loads), model.nv), np.float32)
    q[:, dof] = -loads
    wd.qfrc_applied.assign(q)
    for _ in range(int(round(0.6 / model.opt.timestep))):
        mjwarp.step(wm, wd)
    comp_gpu = _rig_compression(model, wd)
    err = np.abs(comp_gpu - comp_cpu)
    print(f"{region}: max |CPU - Warp| compression {1e3 * err.max():.2e} mm")
    np.testing.assert_allclose(comp_gpu, comp_cpu, rtol=1e-4, atol=1e-7)


def test_full_body_matches_cpu_and_fits_buffers() -> None:
    """100 passive steps from standing, one world: qpos close to CPU.

    Two things separate the backends. The first is an unconverged Newton solve:
    pad contact needs up to 16 iterations on CPU and 22 on Warp. At 16
    iterations Warp stops early in some runs and the difference reaches 1.7e-3.
    :data:`fp.CONVERGED_ITERATIONS` removes this.

    The second is contact timing, which more iterations do not remove. Entering
    step 21 a heel vertex is 0.6 um below the floor on CPU, and Warp differs by
    7 um, not the same in every run. Where Warp puts the vertex above the floor,
    its contact starts one step later and the pad joint differs by 6.4e-4.
    Otherwise the maximum is 1.4e-5, or 3.5e-4 from the same effect at steps 93
    and 94. 6.4e-4 is the largest measured value, 1.6x below the bound.

    Other contact timings can exceed the bound with a converged solver. On CPU
    alone, moving the start (knees excepted) by up to 1e-5 gives more than 1e-3
    in 1 of 2000 runs, and by up to 3e-5 in 1095 of 2000.
    """
    cfg = dataclasses.replace(cpu.FLEX, iterations=fp.CONVERGED_ITERATIONS)
    model = build_fullbody_v2_spec(cfg).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    data.qpos[2] += 0.005 - data.flexvert_xpos[:, 2].min()
    q0 = data.qpos.copy()
    cpu_traj = []
    for _ in range(100):
        mujoco.mj_step(model, data)
        cpu_traj.append(data.qpos.copy())
    wm, wd = _put(model, 1, cpu.FLEX.nconmax, cpu.FLEX.njmax)
    wd.qpos.assign(q0[None].astype(np.float32))
    for step in range(100):
        mjwarp.step(wm, wd)
        err = np.abs(wd.qpos.numpy()[0] - cpu_traj[step]).max()
        assert err < 1e-3, f"step {step}: {err}"
    assert contacts.warp_buffer_usage(wd).ok


@pytest.mark.slow
def test_throughput_and_memory() -> None:
    """Env-steps/s at 1024 and 4096 worlds, standing with random excitation (reported)."""
    for name, cfg in (("v2", cpu.FullbodyV2SpecConfig()), ("v2_flex", cpu.FLEX)):
        model = build_fullbody_v2_spec(cfg).compile()
        for n in (1024, 4096):
            wm, wd = _put(model, n, cfg.nconmax, cfg.njmax)
            wd.ctrl.assign(
                np.random.default_rng(0).uniform(0, 1, (n, model.nu)).astype(np.float32)
            )
            for _ in range(50):
                mjwarp.step(wm, wd)
            with wp.ScopedCapture() as capture:
                mjwarp.step(wm, wd)
            wp.synchronize()
            tic = time.perf_counter()
            for _ in range(200):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            rate = n * 200 / (time.perf_counter() - tic)
            usage = contacts.warp_buffer_usage(wd)
            print(f"{name} n={n}: {rate:,.0f} env-steps/s {usage}")
            assert usage.ok
            del wd, capture
