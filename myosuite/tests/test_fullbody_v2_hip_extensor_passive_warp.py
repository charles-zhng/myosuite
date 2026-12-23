# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``fix_hip_extensor_passive`` on MuJoCo Warp: fibre equilibrium, hip and knee moments and a
short simulation match CPU MuJoCo, alone and with the midfoot joint, the heel pad and the trunk
slices' measured centres of mass."""

from __future__ import annotations

import functools
from typing import Any

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

from myosuite.core.fullbody_v2 import (  # noqa: E402
    FullbodyV2SpecConfig,
    build_fullbody_v2_spec,
)
from myosuite.core.fullbody_v2 import hip_extensor_passive as hep  # noqa: E402
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos  # noqa: E402
from myosuite.envs.myo.backends.mjlab import elastic_muscle_warp as emw  # noqa: E402
from myosuite.physics import elastic_muscle as em  # noqa: E402

pytestmark = pytest.mark.tier2

OTHERS = ("enable_midfoot", "enable_heel_pad", "fix_trunk_com")
BODIES = {"alone": False, "together": True}
"""Body name -> whether :data:`OTHERS` are on."""

HIPS, KNEES = (-15.0, 0.0, 30.0, 60.0, 90.0), (0.0, 15.0, 60.0, 90.0)
"""Hip and knee flexion [deg]."""
ACTIVATIONS = (0.0, 0.3, 1.0)
JOINTS = ("hip_flexion", "knee_angle")

FORCE_RTOL = 1e-5
"""Muscle force [peak forces]: ``test_fullbody_v2_p1_elastic_warp``'s tolerance."""
EQUILIBRIUM_ATOL = {True: 1e-5, False: 1e-4}
"""Fibre length [optimal lengths], active and relaxed: ``test_elastic_muscle_warp``'s tolerances.
Only muscles that carry force are compared: with a slack tendon and no force at the short end of
the active curve (rectus femoris and TFL at hip 90 deg) no balance sets the fibre length, and the
backends stop 1.8e-4 apart, with or without the option."""
MOMENT_RTOL, MOMENT_ATOL = 1e-3, 0.05
"""Moment [N m]: ``test_fullbody_v2_p1_ligaments_warp``'s force tolerance."""
STEP_QPOS_ATOL, STEP_ACT_ATOL, STEP_FORCE_RTOL = 1e-6, 1e-5, 1e-5
"""One step: ``test_fullbody_v2_p1_elastic_warp``'s tolerances (force in units of peak force)."""
ROLLOUT_STEPS, ROLLOUT_ATOL = 250, 0.02
"""0.5 s; joint angle [rad]: ``test_fullbody_v2_p2_midfoot_neck_warp``'s tolerance."""


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> str:
    wp.init()
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return request.param


@pytest.fixture(scope="module", params=list(BODIES))
def body(request: pytest.FixtureRequest) -> str:
    return request.param


@functools.cache
def _model(body: str) -> mujoco.MjModel:
    cfg = FullbodyV2SpecConfig(
        fix_hip_extensor_passive=True, **dict.fromkeys(OTHERS, BODIES[body])
    )
    return em.compile_spec(build_fullbody_v2_spec(cfg))


def _qpos(model: mujoco.MjModel, hip: float, knee: float) -> np.ndarray:
    pose = {f"hip_flexion_{s}": hip for s in "rl"}
    pose |= {f"knee_angle_{s}": knee for s in "rl"}
    return coupled_qpos(model, pose)


def _slopes(model: mujoco.MjModel, hip: float, knee: float) -> dict[str, np.ndarray]:
    """Velocity of every dof per unit hip or knee velocity (both sides), couplings held."""
    h = 1e-4
    out = {}
    for joint, dh, dk in ((JOINTS[0], h, 0.0), (JOINTS[1], 0.0, h)):
        v = np.zeros(model.nv)
        mujoco.mj_differentiatePos(
            model,
            v,
            2 * h,
            _qpos(model, hip - dh, knee - dk),
            _qpos(model, hip + dh, knee + dk),
        )
        out[joint] = v
    return out


def _data(model: mujoco.MjModel, qpos: np.ndarray, act: float) -> mujoco.MjData:
    """CPU state at *qpos* with every muscle at activation *act* and in fibre equilibrium."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.act[em.activation_state_indices(model)] = act
    data.ctrl[:] = act
    mujoco.mj_forward(model, data)
    em.initialize_fiber_lengths(model, data)
    mujoco.mj_forward(model, data)
    return data


def _warp(model: mujoco.MjModel, data: mujoco.MjData, nworld: int) -> tuple[Any, Any]:
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(
        model, data, nworld=nworld, nconmax=model.nconmax, njmax=model.njmax
    )
    cb = emw.make_callbacks(wm, em.elastic_actuator_ids(model))
    wm.callback.act_dyn, wm.callback.act_gain = cb.act_dyn, cb.act_gain
    return wm, wd


def test_equilibrium_and_moments_match_cpu(body: str, device: str) -> None:
    """Hip and knee posture grid at three activations: fibre lengths, muscle and passive moments."""
    model = _model(body)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    f_max = em.ElasticMuscleParams.from_model(model).f_max
    cases = [(h, k, a) for h in HIPS for k in KNEES for a in ACTIVATIONS]
    with em.install_cpu_callbacks(), wp.ScopedDevice(device):
        cpu = [_data(model, _qpos(model, *np.radians([h, k])), a) for h, k, a in cases]
        wm, wd = _warp(model, cpu[0], len(cases))
        start = np.stack([d.act for d in cpu])
        start[:, adr] = 1.0
        wd.qpos.assign(np.stack([d.qpos for d in cpu]).astype(np.float32))
        wd.ctrl.assign(np.stack([d.ctrl for d in cpu]).astype(np.float32))
        wd.act.assign(start.astype(np.float32))
        mjwarp.forward(wm, wd)
        emw.initialize_fiber_lengths(wm, wd, ids)
        mjwarp.forward(wm, wd)
        wp.synchronize()
    act_w, force_w = wd.act.numpy(), wd.actuator_force.numpy()
    # each muscle of the option is stretched passively somewhere on the grid
    fitted = [model.actuator(f"{m}_{s}").id for m in hep.MUSCLES for s in hep.SIDES]
    relaxed = [d.actuator_force[fitted] for d, c in zip(cpu, cases, strict=True) if not c[2]]  # fmt: skip
    assert np.min(relaxed, axis=0).max() < -5.0
    muscle_w, passive_w = wd.qfrc_actuator.numpy(), wd.qfrc_passive.numpy()
    worst: dict[str, float] = {}
    errors = []
    for w, ((hip, knee, act), d) in enumerate(zip(cases, cpu, strict=True)):
        df = np.abs(force_w[w, ids] - d.actuator_force[ids]) / f_max
        worst["force"] = max(worst.get("force", 0.0), float(df.max()))
        if df.max() > FORCE_RTOL:
            name = model.actuator(int(ids[df.argmax()])).name
            errors.append((hip, knee, act, name, "force", float(df.max())))
        loaded = -d.actuator_force[ids] > FORCE_RTOL * f_max
        lm = np.where(loaded, np.abs(act_w[w, adr] - d.act[adr]), 0.0)
        key = "fibre active" if act else "fibre relaxed"
        worst[key] = max(worst.get(key, 0.0), float(lm.max()))
        if lm.max() > EQUILIBRIUM_ATOL[act > 0]:
            name = model.actuator(int(ids[lm.argmax()])).name
            errors.append((hip, knee, act, name, float(lm.max())))
        for joint, v in _slopes(model, *np.radians([hip, knee])).items():
            for kind, got, want in (
                ("muscle", muscle_w[w], d.qfrc_actuator),
                ("passive", passive_w[w], d.qfrc_passive),
            ):
                a, b = float(v @ got), float(v @ want)
                key = f"{joint} {kind} [N m]"
                worst[key] = max(worst.get(key, 0.0), abs(a - b))
                if abs(a - b) > MOMENT_ATOL + MOMENT_RTOL * abs(b):
                    errors.append((hip, knee, act, joint, kind, a, b))
    print(f"\n{body} on {device}, {len(cases)} states, largest differences: {worst}")
    assert not errors


def test_first_step_matches_cpu(body: str, device: str) -> None:
    """One step from the standing pose with the toes 10 deg up.

    With the midfoot joint, toes and arch at 0 put the plantar fascia exactly where it goes
    taut; rounding then decides on each backend whether the step counts its stiffness, and
    the arch differs by 4e-5 rad after the step (5e-6 rad after 100 steps).
    """
    model = _model(body)
    ids = em.elastic_actuator_ids(model)
    toes_up = {f"mtp_angle_{s}": np.radians(-10.0) for s in "rl"}
    with em.install_cpu_callbacks(), wp.ScopedDevice(device):
        data = _data(model, coupled_qpos(model, toes_up), 0.0)
        data.ctrl[:] = np.random.default_rng(0).uniform(0.0, 1.0, model.nu)
        wm, wd = _warp(model, data, 2)
        mujoco.mj_step(model, data)
        mjwarp.step(wm, wd)
        wp.synchronize()
    f_max = em.ElasticMuscleParams.from_model(model).f_max
    force = np.abs(wd.actuator_force.numpy()[:, ids] - data.actuator_force[ids]) / f_max
    dact = np.abs(wd.act.numpy() - data.act).max()
    dq = np.abs(wd.qpos.numpy() - data.qpos).max()
    print(
        f"\n{body} on {device}: force {force.max():.1e}, act {dact:.1e}, qpos {dq:.1e}"
    )
    assert force.max() < STEP_FORCE_RTOL
    assert dact < STEP_ACT_ATOL
    assert dq < STEP_QPOS_ATOL


def test_short_simulation_matches_cpu(body: str, device: str) -> None:
    """0.5 s from hip 60, knee 15 deg at a constant random excitation: hip and knee angles."""
    model = _model(body)
    adr = [model.jnt_qposadr[model.joint(f"{j}_{s}").id] for j in JOINTS for s in "rl"]
    with em.install_cpu_callbacks(), wp.ScopedDevice(device):
        data = _data(model, _qpos(model, *np.radians([60.0, 15.0])), 0.0)
        data.ctrl[:] = np.random.default_rng(1).uniform(0.0, 0.3, model.nu)
        wm, wd = _warp(model, data, 2)
        worst = 0.0
        for _ in range(ROLLOUT_STEPS):
            mujoco.mj_step(model, data)
            mjwarp.step(wm, wd)
            wp.synchronize()
            diff = np.abs(wd.qpos.numpy()[:, adr] - data.qpos[adr])
            worst = max(worst, float(diff.max()))
    print(f"\n{body} on {device}: largest hip or knee difference {worst:.1e} rad")
    assert np.isfinite(wd.qpos.numpy()).all()
    assert worst < ROLLOUT_ATOL
