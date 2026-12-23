# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Presets ``fullbody_v2_motion_free*`` of ``myoFullBodyDirectionalV2-v0``: the reward
terms, the start poses and the match of the mjlab twin, on the default body and on the body
with the midfoot joint and the heel pad."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import (
    FullbodyV2SpecConfig,
    anatomy_spine,
    thoracic_spine,
)
from myosuite.core.fullbody_v2.anatomy_spine import MASTER_JOINTS
from myosuite.envs.myo.tasks.challenge.challenge_common import joint_limit_forces
from myosuite.envs.myo.tasks.mimic.directional import DIRECTIONAL_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.directional.config import (
    PRESETS,
    RewardCfg,
    resolve_task,
)
from myosuite.envs.myo.tasks.mimic.directional.env import start_poses
from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS as TRACK_PRESETS
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    GROUND_BODY,
    V2_MODEL,
    ModelInfo,
    compiled_scene,
    resolve_model,
)
from myosuite.physics.joint_coupling import project_joint_couplings
from myosuite.terms.joint_limits import angle_shares
from myosuite.terms.locomotion import banded_tracking
from myosuite.tests.test_fullbody_v2_directional import (
    parity_device,
    parity_violations,
    twin_parity,
)

pytestmark = pytest.mark.tier2

ID = DIRECTIONAL_V2_ENV_ID
PRESET = "fullbody_v2_motion_free"
BODIES = {
    "default": None,
    "midfoot_heel_pad": FullbodyV2SpecConfig(enable_midfoot=True, enable_heel_pad=True),
}
FIXED = {
    "reset.yaw_noise": 0.0,
    "reset.pose_noise": 0.0,
    "reset.initial_speed": (0.8, 0.8),
    "motor_noise.signal_dependent_std": 0.0,
}
"""One start state and no motor noise, so that both backends can be compared."""


@pytest.fixture(scope="module", params=list(BODIES))
def env(request):
    kw = {"preset": PRESET, "body": BODIES[request.param]}
    kw = {k: v for k, v in kw.items() if v is not None}
    e = make_env(EnvConfig(ID, task_kwargs=kw, ctrl_dt=0.02))
    yield e
    e.close()


def test_presets_use_the_tracking_effort_and_no_posture_term() -> None:
    a, m = PRESETS[PRESET], PRESETS[PRESET + "_metabolic"]
    assert a.effort == TRACK_PRESETS["fullbody_v2_activation"].effort
    assert m.effort == TRACK_PRESETS["fullbody_v2_metabolic"].effort
    assert a.effort.wasted_torque == m.effort.wasted_torque == 0.0
    assert dataclasses.replace(m, effort=a.effort) == a
    assert a.reward.upright == 0.0 and a.command.heading_range == (0.0, 0.0)
    assert a.command.speed_range == (1.25, 1.25)
    assert a.reward.step_weights(0.02) == pytest.approx(
        {"velocity": 0.2, "upright": 0.0, "alive": 0.02, "limit_torque": 6e-4}
    )
    for bad in ({"speed_of": "head"}, {"limit_torque": -1.0}, {"alive": math.inf}):
        with pytest.raises(ValueError):
            RewardCfg(**bad)


def test_speed_band_is_flat_then_falls() -> None:
    cmd = np.array([1.25, 0.0])
    v = np.array([[1.25, 0.0], [1.39, 0.0], [1.11, 0.0], [1.25, 0.14], [0.0, 0.0]])
    r = banded_tracking(np, v, cmd, 0.15)
    np.testing.assert_allclose(r[:4], 1.0)
    assert r[4] == pytest.approx(math.exp(-(1.10**2)))


def test_the_limit_torque_is_charged_once() -> None:
    """The cost in N m and the cost priced as activation exclude each other, however the
    second one is switched on; either one alone is accepted."""
    priced = {"effort.limit_torque": 0.1}
    both = dataclasses.replace(
        PRESETS[PRESET], effort=TRACK_PRESETS["fullbody_v2_activation_limit"].effort
    )
    for args in (
        (PRESET, priced),
        (both,),
        ("fullbody_v2", {**priced, "reward.limit_torque": 1e-4}),
    ):
        with pytest.raises(ValueError, match="same torque"):
            resolve_task(*args)
    with pytest.raises(ValueError, match="same torque"):
        make_env(EnvConfig(ID, task_kwargs={"preset": PRESET, "overrides": priced}))
    task = resolve_task(PRESET, {**priced, "reward.limit_torque": 0.0})
    assert (task.reward.limit_torque, task.effort.limit_torque) == (0.0, 0.1)
    assert resolve_task(PRESET).effort.limit_torque == 0.0


@pytest.mark.parametrize("body", list(BODIES))
def test_spine_shares_are_the_kinematics(body: str) -> None:
    """A driving coordinate's share is its change per change of the region's total angle on
    the couplings; the shares of a region add up to 1 and every leg hinge has share 1."""
    m = compiled_scene(resolve_model(V2_MODEL, BODIES[body]))
    couplings = ModelInfo(m).couplings
    share = {m.joint(j).name: s for j, s in enumerate(angle_shares(m))}
    drivers = {anatomy_spine: MASTER_JOINTS, thoracic_spine: {}}
    for region, masters in drivers.items():
        for axis in ("FE", "LB", "AR"):
            driver = masters.get(axis) or thoracic_spine.master_joint(axis)
            q = m.qpos0.copy()
            project_joint_couplings(couplings, q)
            before = region.total_angle(m, q, axis)
            q[m.joint(driver).qposadr[0]] += 0.01
            project_joint_couplings(couplings, q)
            total = region.total_angle(m, q, axis) - before
            assert share[driver] == pytest.approx(0.01 / total, rel=1e-6), driver
            assert share[driver] < 0.5
            levels = region.level_joints(axis)
            assert sum(share[n] for n in levels) == pytest.approx(1.0)
    for name in ("hip_flexion_r", "knee_angle_l", "ankle_angle_r", "mtp_angle_l"):
        assert share[name] == 1.0
    assert share["knee_angle_translation1_r"] == 0.0


def test_start_poses_are_noisy_stands_on_the_ground() -> None:
    """Feet on the ground, joints within range, spread as configured, the same every time."""
    name = resolve_model(V2_MODEL, BODIES["midfoot_heel_pad"])
    m = compiled_scene(name)
    info, d = ModelInfo(m), mujoco.MjData(m)
    q = start_poses(name, 0.03, 32)
    assert q.shape == (32, m.nq)
    start_poses.cache_clear()
    np.testing.assert_array_equal(start_poses(name, 0.03, 32), q)
    joints = q[:, info.indep_qadr]
    assert (joints >= info.q_lo - 1e-12).all() and (joints <= info.q_hi + 1e-12).all()
    hip = info.indep_names.index("hip_flexion_r")
    assert joints[:, hip].std() == pytest.approx(0.03, rel=0.4)
    knee = info.indep_names.index("knee_angle_r")
    assert (joints[:, knee] >= 0).all()  # the standing knee lies on its limit
    bend = [thoracic_spine.total_angle(m, pose, "LB") for pose in q]
    assert np.std(bend) == pytest.approx(0.03, rel=0.4)  # the region's, not a level's
    ground = m.geom(GROUND_BODY).id
    for pose in q[:4]:
        d.qpos[:] = pose
        mujoco.mj_forward(m, d)
        depth = [c.dist for c in d.contact[: d.ncon] if ground in c.geom]
        assert min(depth) == pytest.approx(0.0, abs=1e-5)


def test_reward_and_velocity_on_the_cpu(env) -> None:
    """The reward is the sum of its reported terms; the velocity is the whole body's."""
    u = env.unwrapped
    assert u._ctrl_dt == pytest.approx(0.02)
    env.reset(seed=1)
    np.testing.assert_allclose(u.command, [1.25, 0.0])
    w = u.task.reward.step_weights(0.02)
    e = u.task.effort.step_weights(0.02, u.task.reward.ref_dt)
    for _ in range(5):
        _, reward, *_, info = env.step(np.full(u.model.nu, 0.2))
    want = (
        w["velocity"] * info["r_velocity"]
        + w["alive"]
        - w["limit_torque"] * info["limit_torque"]
        - e["activation"] * info["effort_activation"]
    )
    assert reward == pytest.approx(want) and "effort_wasted_torque" not in info
    mujoco.mj_subtreeVel(u.model, u.data)
    com = u.data.subtree_linvel[u.info.root_id, :2]
    np.testing.assert_allclose(u.planar_velocity(), com, atol=1e-9)


def test_limit_torque_matches_mujoco(env) -> None:
    """A knee 5 deg past straight is charged MuJoCo's limit torque; a spine region past its
    flexion stop the smaller moment on its total angle."""
    u = env.unwrapped
    m, d = u.model, u.data
    spine = {anatomy_spine: "flex_extension", thoracic_spine: "T7_T8_FE"}
    for region, name in ((None, "knee_angle_r"), *spine.items()):
        env.reset(seed=0)
        d.qpos[:], d.qvel[:] = u.stand_qpos, 0.0
        j = m.joint(name).id
        stops = m.jnt_range[j]
        past = math.radians(5) if region is None else 0.3 * np.ptp(stops)
        d.qpos[m.jnt_qposadr[j]] = stops[0] - past
        project_joint_couplings(u.info.couplings, d.qpos)
        mujoco.mj_forward(m, d)
        frc = np.abs(joint_limit_forces(m, d))
        share = np.array([u._share[k] for k in m.dof_jntid])
        raw = frc[m.jnt_dofadr[j]]
        assert raw > 1.0, name
        assert u.limit_torque() == pytest.approx((share * frc).sum(), rel=1e-6)
        assert u._share[j] == 1.0 if region is None else u._share[j] < 0.5


def test_turning_away_ends_the_episode(env) -> None:
    u = env.unwrapped
    stand = u.stand_qpos[3:7].copy()
    for deg, done in ((0, False), (50, False), (70, True), (180, True)):
        env.reset(seed=0)
        h = math.radians(deg) / 2
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([math.cos(h), 0.0, 0.0, math.sin(h)]), stand)
        u.data.qpos[3:7] = q
        mujoco.mj_forward(u.model, u.data)
        assert u.get_reward_dict({})["done"] == done, deg


def test_cpu_reset_draws_are_seeded(env) -> None:
    """The seed fixes pose, start speed and motor noise; other seeds differ."""
    u = env.unwrapped
    act = np.full(u.model.nu, 0.3)

    def roll(seed: int) -> tuple[np.ndarray, np.ndarray]:
        obs, _ = env.reset(seed=seed)
        assert 0.0 <= u.data.qvel[0] <= 1.25 and u.data.qvel[1] == 0.0
        return obs, env.step(act)[0]

    a, b, c = roll(3), roll(3), roll(4)
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


@pytest.mark.mjlab
@pytest.mark.parametrize("body", list(BODIES))
def test_twin_parity(body: str) -> None:
    """The twin observes, scores and terminates like the CPU env at 50 Hz control, within
    the bounds of the directional and tracking twins.

    One bound differs on the midfoot body: the foot forces of the reset pose. Standing on
    three parts per foot, the load can be shared in nearly equivalent ways, and
    single-precision Warp shares it up to 3 N differently from the converged CPU solver, with
    the same total (measured 2026-12-22). There it is 1 % of body weight per part.
    """
    pytest.importorskip("mjlab")
    kw = {"body": BODIES[body], "preset": PRESET, "fixed": FIXED, "ctrl_dt": 0.02}
    m = twin_parity(V2_MODEL, parity_device(), **kw)
    allowed = set()
    if body == "midfoot_heel_pad" and m["obs0_touch"] < 0.01 * 84.3 * 9.81:
        allowed = {"obs0_touch"}
    assert not parity_violations(m) - allowed, m


@pytest.mark.mjlab
def test_parity_catches_a_changed_term() -> None:
    """Halving the flat band or raising the alive bonus by 1 % on the twin breaks a bound."""
    pytest.importorskip("mjlab")
    kw = {"preset": PRESET, "fixed": FIXED, "ctrl_dt": 0.02}
    for change in ({"reward.speed_tolerance": 0.075}, {"reward.alive": 0.0101}):
        m = twin_parity(V2_MODEL, parity_device(), mj_overrides=change, **kw)
        assert "reward0_rel" in parity_violations(m), (change, m)


@pytest.mark.mjlab
def test_twin_resets() -> None:
    """The twin draws poses from the shared bank, with start speeds between rest and the
    command."""
    pytest.importorskip("mjlab")
    tk = {"preset": PRESET}
    cpu = make_env(EnvConfig(ID, task_kwargs=tk, ctrl_dt=0.02)).unwrapped
    mj = make_env(
        EnvConfig(ID, backend="mjlab", num_envs=16, task_kwargs=tk, ctrl_dt=0.02),
        device=parity_device(),
    )
    try:
        mj.reset()
        cmd = mj.unwrapped.command_manager.get_term("velocity")
        v = cmd.robot.data.root_link_lin_vel_w
        assert (v[:, 0] >= -1e-6).all() and (v[:, 0] <= 1.25 + 1e-6).all()
        assert v[:, 0].std() > 0.1 and v[:, 1:].abs().max() < 1e-6
        hip = cmd.robot.data.joint_pos.cpu().numpy()
        bank = cpu._poses[:, cpu.info.joint_qadr]
        near = np.abs(hip[:, None] - bank[None]).max(-1).min(1)
        assert near.max() < 1e-5 and len(np.unique(hip.round(6), axis=0)) > 8
    finally:
        mj.close()
        cpu.close()


@pytest.mark.mjlab
def test_twin_limit_torque() -> None:
    """The twin's limit torque equals the CPU's past the knee, lumbar and thoracic stops.

    Both backends reset to the same start, because the fibre lengths a reset sets shape
    the muscle forces that act on the stop.
    """
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    from myosuite.envs.myo.backends.mjlab.tasks.mdp import write_cpu_state

    device = parity_device()
    tk = {"preset": PRESET, "overrides": FIXED}
    cpu = make_env(EnvConfig(ID, task_kwargs=tk, ctrl_dt=0.02)).unwrapped
    mj = make_env(
        EnvConfig(ID, backend="mjlab", num_envs=2, task_kwargs=tk, ctrl_dt=0.02),
        device=device,
    )
    try:
        u = mj.unwrapped
        cmd = u.command_manager.get_term("velocity")
        m, ids = cpu.model, torch.arange(2, device=device)
        for name in ("knee_angle_r", "flex_extension", "T7_T8_FE"):
            j = m.joint(name).id
            q = cpu.stand_qpos.copy()
            past = 0.05 if name == "knee_angle_r" else 0.3 * np.ptp(m.jnt_range[j])
            q[m.jnt_qposadr[j]] = m.jnt_range[j, 0] - past
            project_joint_couplings(cpu.info.couplings, q)
            cpu.reset(seed=0)
            cpu.data.qpos[:], cpu.data.qvel[:] = q, 0.0
            mujoco.mj_forward(m, cpu.data)
            qt = torch.tensor(q, dtype=torch.float32, device=device).repeat(2, 1)
            still = torch.zeros(2, m.nv, device=device)
            mj.reset()
            write_cpu_state(u, "robot", ids, qt, still)
            u.sim.forward()
            want, got = cpu.limit_torque(), cmd.limit_torque().cpu().numpy()
            print(f"\n[limit torque {name}] cpu {want:.4g} twin {got[0]:.4g} N m")
            assert want > 0.1
            np.testing.assert_allclose(got, want, rtol=0.02, err_msg=name)
    finally:
        mj.close()
        cpu.close()
