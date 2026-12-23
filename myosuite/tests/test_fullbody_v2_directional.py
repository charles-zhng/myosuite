# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myoFullBodyDirectionalV2-v0``: registration, CPU contract and the mjlab twin.

Walk at a commanded planar velocity on the ``myofullbody_v2`` bodies (v2 core and the
unmodified body). The twin parity uses ``test_fullbody_v2_task.py``'s tolerances (those
of ``test_mimic_track.py::test_mjlab_twin_parity``), each shown to catch a mutated twin.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.directional import DIRECTIONAL_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.directional.config import (
    PRESETS,
    resolve_task,
)
from myosuite.envs.myo.tasks.mimic.directional.env import standing_qpos
from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS as TRACK_PRESETS
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    GROUND_BODY,
    V2_MODEL,
    V2_NATIVE_MODEL,
    compiled_scene,
    model_cfg,
    resolve_model,
)
from myosuite.physics.quat import quat_yaw

pytestmark = pytest.mark.tier2

ID = DIRECTIONAL_V2_ENV_ID
POLICY_DIM = {
    V2_MODEL: 1227,
    V2_NATIVE_MODEL: 1079,
}  # myoMimicFullbodyV2-v0's policy group
COMMAND_DIM = 2
NU = {V2_MODEL: 390, V2_NATIVE_MODEL: 354}
"""The default (anatomy fixes: deep hip rotators, foot intrinsics, thoracic spine and
transversospinalis, carpal rows) and the native body."""
POLICY_DIM_RIGID, NU_RIGID = 1079, 354
MODELS = (V2_MODEL, V2_NATIVE_MODEL)
# one fixed command and pose: the CPU env and the twin start in the same state
FIXED = {
    "command.heading_range": (0.7, 0.7),
    "command.speed_range": (1.1, 1.1),
    "reset.yaw_noise": 0.0,
}


_OPEN: list = []


@pytest.fixture(autouse=True)
def _close_cpu_envs():
    """Closes the test's CPU envs, which releases the elastic-muscle callbacks."""
    yield
    while _OPEN:
        _OPEN.pop().close()


def _cpu(model: str, **overrides):
    tk = {"overrides": overrides} if overrides else {}
    env = make_env(EnvConfig(ID, task_kwargs=tk), model=model)
    _OPEN.append(env)
    return env


# --------------------------------------------------------------------------- registry


def test_registry_round_trip() -> None:
    """One id, a CPU entry point and an mjlab twin rebuilt from it, on both bodies."""
    import gymnasium as gym

    spec = gym.spec(ID)
    assert spec.entry_point.endswith("directional.env:DirectionalEnv")
    assert spec.kwargs["model"] == V2_MODEL and spec.kwargs["frame_skip"] == 5
    assert PRESETS["fullbody_v2"].effort == TRACK_PRESETS["fullbody_v2"].effort
    task = resolve_task("fullbody_v2", {"command.speed_range": [1.0, 1.0]})
    assert task.command.speed_range == (1.0, 1.0)
    assert task.fingerprint() != PRESETS["fullbody_v2"].fingerprint()
    with pytest.raises(KeyError):
        resolve_task("fullbody_v2", {"command.nope": 1})
    for model in MODELS:
        u = _cpu(model).unwrapped
        assert u.model_name == resolve_model(model)
        assert u.task == PRESETS["fullbody_v2"]


def test_twin_registered() -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import (  # noqa: PLC0415
        list_mjlab_tasks,
        rebuild_twin_cfg,
    )

    import myosuite.envs.myo.backends.mjlab  # noqa: F401, PLC0415

    assert ID in list_mjlab_tasks()
    for model in MODELS:
        cfg = rebuild_twin_cfg(ID, task_kwargs={"model": model})
        assert cfg.commands["velocity"].model == resolve_model(model)


# --------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("model", MODELS)
def test_standing_pose(model: str) -> None:
    """The reset pose stands on the ground (lowest colliding geom touching it)."""
    name = resolve_model(model)
    m = compiled_scene(name)
    q = standing_qpos(name)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    ground = m.geom(GROUND_BODY).id
    root = m.body_rootid[m.geom_bodyid]
    ct, ca = m.geom_contype, m.geom_conaffinity
    gaps = [
        mujoco.mj_geomDistance(m, d, ground, g, 1.0, None)
        for g in range(m.ngeom)
        if root[g] != root[ground] and ((ct[g] & ca[ground]) or (ct[ground] & ca[g]))
    ]
    assert min(gaps) == pytest.approx(0.0, abs=1e-6)
    assert q[2] > 0.7  # the root is at the pelvis


@pytest.mark.parametrize("model", MODELS)
def test_cpu_env_contract(model: str) -> None:
    env = _cpu(model)
    u = env.unwrapped
    assert u.observation_space.shape == (POLICY_DIM[model] + COMMAND_DIM,)
    assert u.action_space.shape == (NU[model],) and u._ctrl_dt == pytest.approx(0.01)
    obs, _ = env.reset(seed=3)
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    np.testing.assert_allclose(obs[-COMMAND_DIM:], u.command, rtol=1e-6)
    lo, hi = u.task.command.speed_range
    assert lo <= np.linalg.norm(u.command) <= hi
    out = env.step(np.full(NU[model], 0.1))
    assert len(out) == 5
    info = out[4]
    w = u.task.reward.step_weights(0.01)
    e = u.task.effort.step_weights(0.01, u.task.reward.ref_dt)
    expected = (
        w["velocity"] * info["r_velocity"]
        + w["upright"] * info["r_upright"]
        - e["activation"] * info["effort_activation"]
        - e["wasted_torque"] * info["effort_wasted_torque"]
    )
    assert out[1] == pytest.approx(expected)
    assert 0 < info["r_velocity"] <= 1 and 0 < info["r_upright"] <= 1
    assert not out[2] and not out[3]


@pytest.mark.parametrize("model", MODELS)
def test_reset_faces_the_command(model: str) -> None:
    """The body faces the commanded heading at reset: heel-to-toe along it."""
    u = _cpu(model, **{"reset.yaw_noise": 0.0}).unwrapped
    for seed in range(3):
        u.reset(seed=seed)
        toe, heel = (
            u.data.xpos[u.model.body("toes_r").id],
            u.data.xpos[u.model.body("calcn_r").id],
        )
        fwd = (toe - heel)[:2] / np.linalg.norm((toe - heel)[:2])
        assert fwd @ (u.command / u.speed) > 0.9, (seed, fwd, u.heading)
        stand_yaw = quat_yaw(np, u.stand_qpos[3:7])
        dyaw = quat_yaw(np, u.data.qpos[3:7]) - stand_yaw - u.heading
        assert abs(math.remainder(dyaw, 2 * math.pi)) < 1e-6


@pytest.mark.parametrize("model", MODELS)
def test_cpu_reset_reproducibility(model: str) -> None:
    """``reset(seed=...)`` fixes the episode: command, pose and an open-loop rollout."""
    a, b = _cpu(model), _cpu(model)
    rng = np.random.default_rng(0)
    actions = rng.uniform(0, 1, (5, NU[model]))
    oa, _ = a.reset(seed=7)
    a.step(actions[0])  # leave state behind: the next reset must clear it
    oa, _ = a.reset(seed=11)
    ob, _ = b.reset(seed=11)
    np.testing.assert_array_equal(oa, ob)
    for act in actions:
        ra, rb = a.step(act), b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1] == rb[1]
    oc, _ = b.reset(seed=12)
    assert not np.array_equal(oc[-COMMAND_DIM:], oa[-COMMAND_DIM:])


def test_cpu_command_resampling() -> None:
    """Commands change at reset and every ``resample_s``, nowhere else."""
    u = _cpu(V2_MODEL, **{"command.resample_s": 0.05}).unwrapped
    u.reset(seed=0)
    cmds = [u.command.copy()]
    for _ in range(12):
        u.step(np.zeros(NU[V2_MODEL]))
        cmds.append(u.command.copy())
    changed = [i for i in range(1, 13) if not np.array_equal(cmds[i], cmds[i - 1])]
    assert changed == [5, 10]
    first = u.command.copy()
    u.reset(seed=1)
    assert not np.array_equal(u.command, first)
    held = _cpu(V2_MODEL).unwrapped
    held.reset(seed=0)
    c0 = held.command.copy()
    for _ in range(12):
        held.step(np.zeros(NU[V2_MODEL]))
    np.testing.assert_array_equal(held.command, c0)


def test_cpu_termination() -> None:
    """A fall ends the episode: root below the fall height, or tilted past 60 deg."""
    u = _cpu(V2_MODEL).unwrapped
    u.reset(seed=0)
    assert not u.get_reward_dict({})["done"]
    u.data.qpos[2] = 0.9 * u.fall_height
    mujoco.mj_forward(u.model, u.data)
    assert u.get_reward_dict({})["done"]
    u.reset(seed=0)
    tilt = 0.6 * math.pi / 2  # 54 deg: still upright enough
    for angle, done in ((tilt, False), (1.2 * math.pi / 3, True)):
        u.data.qpos[3:7] = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
        mujoco.mj_forward(u.model, u.data)
        assert u.get_reward_dict({})["done"] == done, angle
    # a fall height above the standing root ends the first step
    high = _cpu(V2_MODEL, **{"failure.height_ratio": 1.5}).unwrapped
    high.reset(seed=0)
    _, _, terminated, truncated, _ = high.step(np.zeros(NU[V2_MODEL]))
    assert terminated and not truncated


def test_cpu_time_limit() -> None:
    u = _cpu(V2_MODEL, **{"episode_length_s": 0.05}).unwrapped
    u.reset(seed=0)
    ends = [u.step(np.full(NU[V2_MODEL], 0.05))[3] for _ in range(5)]
    assert ends == [False] * 4 + [True]


def test_elastic_variant_cpu() -> None:
    body = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    env = make_env(EnvConfig(ID, task_kwargs={"body": body}))
    u = env.unwrapped
    assert u.model.na > NU_RIGID and len(u.info.act_adr) == NU_RIGID
    obs, _ = env.reset(seed=0)
    obs, *_ = env.step(np.full(NU_RIGID, 0.2))
    assert obs.shape == (POLICY_DIM_RIGID + COMMAND_DIM,) and np.isfinite(obs).all()
    env.close()  # releases the process-global CPU callbacks (mjlab compiles fail under them)


# --------------------------------------------------------------------------- mjlab twin


@pytest.mark.parametrize("model", MODELS)
def test_mjlab_cfg_from_body(model: str) -> None:
    """Solver options from the compiled body, Warp buffers from its config, the CPU
    reward weights and the tracking task's effort penalties."""
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    cfg = rebuild_twin_cfg(ID, task_kwargs={"model": model})
    body = model_cfg(resolve_model(model)).body_cfg
    assert (cfg.sim.njmax, cfg.sim.nconmax) == (body.njmax, body.nconmax)
    mj = cfg.sim.mujoco
    assert (mj.integrator, mj.iterations, mj.ls_iterations) == ("discrete", 8, 12)
    assert mj.cone == ("elliptic" if model == V2_MODEL else "pyramidal")
    assert cfg.decimation == 5 and mj.timestep == pytest.approx(0.002)
    assert cfg.episode_length_s == pytest.approx(10.0)
    task = PRESETS["fullbody_v2"]
    rc, effort = task.reward, task.effort
    weights = {k: v.weight for k, v in cfg.rewards.items()}
    assert weights == pytest.approx(
        {
            "velocity": rc.velocity / rc.ref_dt,
            "upright": rc.upright / rc.ref_dt,
            "effort_activation": -effort.activation / rc.ref_dt,
            "effort_wasted_torque": -effort.wasted_torque / rc.ref_dt,
        }
    )
    assert list(cfg.observations) == ["policy", "command"]
    assert tuple(cfg.observations["policy"].terms) == task.policy
    assert list(cfg.terminations)[0] == "sync_forward"
    assert ("elastic_muscles" in cfg.events) == (model == V2_MODEL)
    rigid = FullbodyV2SpecConfig.rigid()
    cfg = rebuild_twin_cfg(ID, task_kwargs={"model": V2_MODEL, "body": rigid})
    assert "elastic_muscles" not in cfg.events


def _mj_env(model: str, num_envs: int, device: str, **overrides):
    tk = {"overrides": overrides} if overrides else {}
    return make_env(
        EnvConfig(ID, backend="mjlab", num_envs=num_envs, task_kwargs=tk),
        model=model,
        device=device,
    )


def parity_device() -> str:
    torch = pytest.importorskip("torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


def twin_parity(
    model: str,
    device: str,
    body=None,
    mj_overrides: dict | None = None,
    mj_action: float = 0.1,
    preset: str = "fullbody_v2",
    fixed: dict | None = None,
    ctrl_dt: float | None = None,
) -> dict[str, float]:
    """Reset obs, reset-state reward and 5 open-loop control steps, CPU vs twin, from the
    start state *fixed*; *mj_overrides* / *mj_action* mutate the twin only."""
    torch = pytest.importorskip("torch")
    fixed = FIXED if fixed is None else fixed
    tk = {
        "preset": preset,
        "overrides": dict(fixed),
        **({"body": body} if body else {}),
    }
    mtk = {**tk, "overrides": {**fixed, **(mj_overrides or {})}}
    mj = make_env(
        EnvConfig(ID, backend="mjlab", num_envs=1, task_kwargs=mtk, ctrl_dt=ctrl_dt),
        model=model,
        device=device,
    )
    cpu = make_env(
        EnvConfig(ID, task_kwargs=tk, ctrl_dt=ctrl_dt), model=model
    ).unwrapped
    try:
        obs_mj, _ = mj.reset()
        obs_cpu, _ = cpu.reset(seed=0)
        o_mj = torch.cat((obs_mj["policy"][0], obs_mj["command"][0])).cpu().numpy()
        keys = np.concatenate([[k] * n for k, n in cpu.obs_dims.items()])
        # The reset pose stands on the ground: touch is a contact-solver output there
        # (float32 Warp vs float64 CPU), so it gets the open-loop touch bound.
        err0 = np.abs(o_mj - obs_cpu)
        measured = {
            "obs0": float(err0[keys != "touch"].max()),
            "obs0_touch": float(err0[keys == "touch"].max()),
        }
        mj.unwrapped.termination_manager.compute()
        r0_mj = float(mj.unwrapped.reward_manager.compute(dt=mj.unwrapped.step_dt)[0])
        r0_cpu = cpu.get_reward_dict({})["dense"]
        measured["reward0_rel"] = abs(r0_mj - r0_cpu) / abs(r0_cpu)
        a = np.full(cpu.model.nu, 0.1, np.float32)
        a_mj = torch.full((1, cpu.model.nu), mj_action, device=device)
        for _ in range(5):
            obs_cpu, r_cpu, term_cpu, _, _ = cpu.step(a)
            obs_mj, r_mj, term_mj, _, _ = mj.step(a_mj)
            o_mj = torch.cat((obs_mj["policy"][0], obs_mj["command"][0])).cpu().numpy()
            rel = abs(float(r_mj[0]) - r_cpu) / abs(r_cpu)
            measured["reward_rel"] = max(measured.get("reward_rel", 0.0), rel)
            measured["terminated_differs"] = max(
                measured.get("terminated_differs", 0.0),
                float(bool(term_mj[0]) != term_cpu),
            )
            for k in cpu.obs_dims:
                d = float(np.abs(o_mj - obs_cpu)[keys == k].max())
                measured[k] = max(measured.get(k, 0.0), d)
    finally:
        mj.close()
        cpu.close()
    print(
        f"\n[directional parity {model} {device} {mj_overrides} a={mj_action}] "
        + " ".join(f"{k}={v:.3g}" for k, v in measured.items())
    )
    return measured


TOL = {"touch": 0.5, "joint_vel": 0.1, "root_vel": 0.1, "site_rvel": 0.1}
"""``test_fullbody_v2_task.py``'s open-loop bounds (others 2e-3)."""
_SCALAR = ("obs0", "obs0_touch", "reward0_rel", "reward_rel", "terminated_differs")


def parity_violations(m: dict[str, float]) -> set[str]:
    out = {k for k in ("obs0", "reward0_rel") if m[k] > 1e-5}
    out |= {"obs0_touch"} if m["obs0_touch"] > TOL["touch"] else set()
    out |= {"reward_rel"} if m["reward_rel"] > 3e-3 else set()
    out |= {"terminated_differs"} if m["terminated_differs"] else set()
    return out | {k for k, v in m.items() if k not in _SCALAR and v > TOL.get(k, 2e-3)}


@pytest.mark.mjlab
@pytest.mark.parametrize("model", MODELS)
def test_mjlab_twin_parity(model: str) -> None:
    """From the same command and pose the twin observes, scores and terminates like the
    CPU env: reset obs and reward to 1e-5, then 5 open-loop control steps within the
    myoMimicFullbodyV2-v0 bounds."""
    pytest.importorskip("mjlab")
    m = twin_parity(model, parity_device())
    assert not parity_violations(m), m


@pytest.mark.mjlab
def test_mjlab_twin_builds_while_an_elastic_cpu_env_is_open() -> None:
    """An open elastic CPU env holds the process-global activation callbacks; the twin
    still compiles its user-actuator model."""
    pytest.importorskip("mjlab")
    cpu = _cpu(V2_MODEL)
    assert cpu.unwrapped.model.na > NU[V2_MODEL]
    cpu.reset(seed=0)  # installs the callbacks
    try:
        _mj_env(V2_MODEL, 1, parity_device()).close()
    finally:
        cpu.close()


@pytest.mark.mjlab
def test_parity_tolerances_catch_mutations() -> None:
    """Every tolerance fails on a known-bad twin: a 1 mm/s speed error breaks the reset
    bounds; full excitation (CPU 0.1) the reward bound, each term-specific bound and the
    default 2e-3 bound."""
    pytest.importorskip("mjlab")
    device = parity_device()
    m = twin_parity(
        V2_MODEL, device, mj_overrides={"command.speed_range": (1.101, 1.101)}
    )
    assert {"obs0", "reward0_rel"} <= parity_violations(m), m
    m = twin_parity(V2_MODEL, device, mj_action=1.0)
    bad = parity_violations(m)
    assert {"reward_rel", *TOL} <= bad, ({"reward_rel", *TOL} - bad, m)
    assert bad - {"reward_rel", *TOL}, m  # at least one term on the 2e-3 bound


@pytest.mark.mjlab
@pytest.mark.slow
def test_mjlab_twin_parity_elastic() -> None:
    """The elastic variant of the rigid body (reported; float32 Warp callbacks drift as in
    tracking)."""
    pytest.importorskip("mjlab")
    body = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    m = twin_parity(V2_MODEL, parity_device(), body=body)
    assert m["obs0"] <= 1e-5 and m["reward0_rel"] <= 1e-5
    assert m["reward_rel"] <= 3e-3


@pytest.mark.mjlab
def test_mjlab_command_resampling_and_reset() -> None:
    """The twin draws commands at reset and every ``resample_s`` (5 steps), stands each
    env up facing its command, and its draws cover the configured ranges."""
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    device = parity_device()
    over = {"command.resample_s": 0.05, "reset.yaw_noise": 0.0}
    mj = _mj_env(V2_MODEL, 8, device, **over)
    try:
        u = mj.unwrapped
        mj.reset()
        cmd = u.command_manager.get_term("velocity")
        robot = u.scene["robot"]
        stand = torch.tensor(standing_qpos(resolve_model(V2_MODEL))[3:7])
        yaw = quat_yaw(torch, robot.data.root_link_quat_w.cpu()) - quat_yaw(
            torch, stand
        )
        diff = torch.remainder(yaw - cmd.heading.cpu() + math.pi, 2 * math.pi) - math.pi
        assert diff.abs().max() < 1e-4
        speed = cmd.command.norm(dim=-1)
        assert ((speed >= 0.8 - 1e-6) & (speed <= 1.4 + 1e-6)).all()
        assert cmd.heading.unique().numel() == 8
        prev = cmd.command.clone()
        changed = []
        for i in range(1, 13):
            mj.step(torch.zeros(8, NU[V2_MODEL], device=device))
            now = cmd.command.clone()
            live = u.episode_length_buf == i  # envs not reset by a fall
            if live.any():
                diff = (now != prev).any(-1)[live]
                assert diff.all() or not diff.any(), i
                if diff.all():
                    changed.append(i)
            prev = now
        assert changed == [5, 10]
    finally:
        mj.close()


@pytest.mark.mjlab
def test_mjlab_termination() -> None:
    """The twin ends an episode at a fall (root low or tilted), not before."""
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    from myosuite.envs.myo.backends.mjlab.tasks.mdp import write_cpu_state

    device = parity_device()
    mj = _mj_env(V2_MODEL, 3, device, **FIXED)
    try:
        u = mj.unwrapped
        mj.reset()
        fall = u.cfg.terminations["fallen"].params["fall_height"]
        q = torch.tensor(standing_qpos(resolve_model(V2_MODEL)), device=device)
        q = q.repeat(3, 1).float()
        q[1, 2] = 0.9 * fall
        angle = 1.2 * math.pi / 3
        q[2, 3:7] = torch.tensor(
            [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0], device=device
        )
        ids = torch.arange(3, device=device)
        nv = u.sim.mj_model.nv
        write_cpu_state(u, "robot", ids, q, torch.zeros(3, nv, device=device))
        u.termination_manager.compute()
        fallen = u.termination_manager.get_term("fallen").cpu().tolist()
        assert fallen == [False, True, True]
    finally:
        mj.close()
