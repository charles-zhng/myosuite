# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myoMimicFullbodyV2-v0``: registration, CPU contract and the mjlab twin.

The task is ``myoMimic-v0``'s on a ``myofullbody_v2`` body picked by a
``FullbodyV2SpecConfig``. Runs on a synthetic clip fitted to each body
(:func:`write_synthetic_clip`, 1.5 s at 100 Hz). The twin parity follows
``test_mimic_track.py::test_mjlab_twin_parity`` with its tolerances.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_ENV_ID, MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.config import (
    PRESETS,
    EffortCfg,
    RewardTermCfg,
)
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    V2_NATIVE_MODEL,
    V2_RIGID_MODEL,
    changed_fields,
    compiled_body,
    compiled_scene,
    kinematic_fingerprint,
    model_cfg,
    native_v2_config,
    resolve_model,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

pytestmark = pytest.mark.tier2

MODELS = (V2_MODEL, V2_NATIVE_MODEL)
POLICY_DIM = {V2_MODEL: 1233, V2_NATIVE_MODEL: 1079}
GOAL_DIM = 277
NU = {V2_MODEL: 390, V2_NATIVE_MODEL: 354}
NV = {V2_MODEL: 128, V2_NATIVE_MODEL: 88}
"""The default (anatomy fixes: deep hip rotators, foot intrinsics, thoracic spine and
transversospinalis, carpal rows, midfoot joints) and the native body."""
POLICY_DIM_RIGID, NU_RIGID = 1079, 354
DEFAULT_PRESET = "fullbody_v2_activation_limit"
"""The task's registered preset (since 2026-12-22)."""


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    out = {}
    for model in (*MODELS, V2_RIGID_MODEL):
        name = resolve_model(model)
        path = tmp_path_factory.mktemp("clips") / f"{model}.npz"
        write_synthetic_clip(
            path, compiled_body(name), 1.5, 1.0, 0.3, 0, model_name=name
        )
        out[model] = str(path)
    return out


_OPEN: list = []


@pytest.fixture(autouse=True)
def _close_cpu_envs():
    """Closes the test's CPU envs, which releases the elastic-muscle callbacks."""
    yield
    while _OPEN:
        _OPEN.pop().close()


def _cpu(*args, **kwargs):
    env = make_env(*args, **kwargs)
    _OPEN.append(env)
    return env


def _task_kwargs(clip: str, **overrides) -> dict:
    return {"overrides": {"motion.clips": clip, **overrides}}


# --------------------------------------------------------------------------- registry


def test_body_configs_name_models() -> None:
    """Default config = v2 core, every pass off = native, ``rigid()`` = the old default,
    others are hashed variants of the same clip family; the kinematics decide which
    clips fit."""
    assert resolve_model(V2_MODEL) == V2_MODEL
    assert resolve_model(V2_MODEL, native_v2_config()) == V2_NATIVE_MODEL
    assert resolve_model(V2_MODEL, FullbodyV2SpecConfig.rigid()) == V2_RIGID_MODEL
    assert model_cfg(V2_RIGID_MODEL).body_cfg == FullbodyV2SpecConfig.rigid()
    elastic = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    name = resolve_model(V2_MODEL, elastic)
    assert name.startswith(f"{V2_MODEL}@") and name == resolve_model(V2_MODEL, elastic)
    for n in (V2_MODEL, V2_NATIVE_MODEL, V2_RIGID_MODEL, name):
        assert model_cfg(n).clip_family == V2_MODEL
    assert model_cfg(name).body_cfg == elastic
    with pytest.raises(ValueError, match="body config"):
        resolve_model("myofullbody", elastic)
    # the knee-centre fix moves the shank: v2 core needs its own clips
    assert kinematic_fingerprint(V2_MODEL) != kinematic_fingerprint(V2_NATIVE_MODEL)
    # the toe range moves the mtp limits: the default and the rigid body need their own clips
    assert kinematic_fingerprint(V2_MODEL) != kinematic_fingerprint(V2_RIGID_MODEL)


def _names(cls: type) -> dict[str, str]:
    bodies = {
        "default": cls(),
        "native": cls.all_passes_off(),
        "rigid": cls.rigid(),
        "elastic": cls.rigid(enable_elastic_muscles=True),
        "strength": cls(strength_factors=(0.5, 2.0)),
        "native_strength": cls.all_passes_off(strength_factors=(0.5,)),
        "spine": cls(
            enable_flexible_spine=True,
            spine_thoracic=True,
            fix_lumbar_range=False,
            enable_thoracic_spine=False,
            fix_thoracic_erector_paths=False,
            fix_trunk_mass=False,
            fix_trunk_com=False,
            enable_thoracic_extensors=False,
        ),
    }
    return {k: resolve_model(V2_MODEL, b) for k, b in bodies.items()}


def test_body_names_hash_changed_fields_only() -> None:
    """A body is named from the fields that differ from the defaults: a new field with
    a default value, at the top level or nested, renames no body."""
    names = _names(FullbodyV2SpecConfig)
    assert names["default"] == V2_MODEL and names["native"] == V2_NATIVE_MODEL
    assert names["rigid"] == V2_RIGID_MODEL
    # pinned: these hashes must not move when a default-valued field is added
    assert names["elastic"] == f"{V2_MODEL}@4e96dd24c509"
    extended = dataclasses.make_dataclass(
        "Extended",
        [("new_option", bool, dataclasses.field(default=False))],
        bases=(FullbodyV2SpecConfig,),
        frozen=True,
    )
    assert _names(extended) == names
    assert resolve_model(V2_MODEL, extended(new_option=True)) not in names.values()

    inner = dataclasses.make_dataclass("Inner", [("a", int, 0)], frozen=True)
    inner2 = dataclasses.make_dataclass(
        "Inner", [("a", int, 0), ("b", int, 0)], frozen=True
    )
    outer = dataclasses.make_dataclass(
        "Outer", [("x", int, 0), ("inner", object, None)], frozen=True
    )
    for value in (outer(x=1), outer(inner=inner(a=2)), outer(inner=inner())):
        new = dataclasses.replace(
            value, inner=None if value.inner is None else inner2(a=value.inner.a)
        )
        assert changed_fields(new) == changed_fields(value)
    assert changed_fields(outer(inner=inner())) == {"inner": {}}
    assert changed_fields(outer(inner=inner2(b=1))) == {"inner": {"b": 1}}


def test_registered_presets() -> None:
    """The v2 task charges activation and joint-limit torque; ``myoMimic-v0`` and the
    directional v2 task keep their presets."""
    import gymnasium as gym

    from myosuite.envs.myo.tasks.mimic.directional import DIRECTIONAL_V2_ENV_ID

    assert gym.spec(MIMIC_V2_ENV_ID).kwargs["preset"] == DEFAULT_PRESET
    assert gym.spec(MIMIC_ENV_ID).kwargs["preset"] == "supermimic"
    assert gym.spec(DIRECTIONAL_V2_ENV_ID).kwargs["preset"] == "fullbody_v2"


def test_effort_preset_leaves_mimic_v0_alone() -> None:
    v2, sm = PRESETS["fullbody_v2"], PRESETS["supermimic"]
    assert dataclasses.replace(v2, effort=sm.effort) == sm
    assert v2.effort.activation > 0 and v2.effort.wasted_torque > 0
    # fingerprint of the SuperMimic preset before EffortCfg existed (6eb94b71)
    assert sm.fingerprint() == "99f34245c0ea5cab"
    assert v2.fingerprint() != sm.fingerprint()


def test_activation_preset_is_fullbody_v2_without_wasted_torque() -> None:
    """``fullbody_v2_activation``: ``fullbody_v2`` with the wasted-torque weight at 0;
    ``fullbody_v2`` keeps both weights."""
    v2, act, sm = (
        PRESETS[p] for p in ("fullbody_v2", "fullbody_v2_activation", "supermimic")
    )
    assert v2 == dataclasses.replace(
        sm, effort=EffortCfg(activation=0.1, wasted_torque=0.005)
    )
    assert act == dataclasses.replace(
        v2, effort=dataclasses.replace(v2.effort, wasted_torque=0.0)
    )
    assert act.effort.step_weights(0.01, act.reward.ref_dt).keys() == {"activation"}
    assert len({act.fingerprint(), v2.fingerprint(), sm.fingerprint()}) == 3


def test_activation_preset_cpu_and_twin_match_fullbody_v2(
    clips: dict[str, str],
) -> None:
    """Same observations, actions and failure rule as ``fullbody_v2`` on both
    backends; the reward differs by the wasted-torque penalty alone."""
    presets = ("fullbody_v2", "fullbody_v2_activation")
    out = {}
    for p in presets:
        tk = {**_task_kwargs(clips[V2_MODEL]), "preset": p}
        env = _cpu(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk), model=V2_MODEL)
        u = env.unwrapped
        assert u.task.effort == PRESETS[p].effort
        obs, _ = env.reset(seed=3)
        steps = [env.step(np.full(NU[V2_MODEL], a)) for a in (0.1, 0.6, 0.3)]
        out[p] = (u, obs, steps)
    (u2, obs2, steps2), (ua, obsa, stepsa) = out[presets[0]], out[presets[1]]
    assert u2.observation_space == ua.observation_space
    assert u2.action_space == ua.action_space
    np.testing.assert_array_equal(obs2, obsa)
    w = u2.task.effort.step_weights(u2._ctrl_dt, u2.task.reward.ref_dt)
    for s2, sa in zip(steps2, stepsa, strict=True):
        (o2, r2, t2, tr2, i2), (oa, ra, ta, tra, ia) = s2, sa
        np.testing.assert_array_equal(o2, oa)
        assert (t2, tr2) == (ta, tra)
        assert "effort_wasted_torque" not in ia and i2["effort_wasted_torque"] > 0
        assert ia["effort_activation"] == i2["effort_activation"]
        assert ra == pytest.approx(
            r2 + w["wasted_torque"] * i2["effort_wasted_torque"], abs=1e-9
        )
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    tk = {**_task_kwargs(clips[V2_MODEL]), "model": V2_MODEL}
    twin = {
        p: rebuild_twin_cfg(MIMIC_V2_ENV_ID, task_kwargs={**tk, "preset": p})
        for p in presets
    }
    a, b = twin[presets[0]], twin[presets[1]]
    assert a.observations == b.observations
    assert a.actions == b.actions
    assert a.terminations == b.terminations
    assert (a.decimation, a.episode_length_s) == (b.decimation, b.episode_length_s)
    assert set(a.rewards) - set(b.rewards) == {"effort_wasted_torque"}
    assert all(b.rewards[n] == a.rewards[n] for n in b.rewards)


def test_contact_preset_is_fullbody_v2_with_the_contact_term() -> None:
    """``fullbody_v2_contact``: ``fullbody_v2`` plus the ``contact`` reward component;
    the other presets are unchanged."""
    v2, contact = PRESETS["fullbody_v2"], PRESETS["fullbody_v2_contact"]
    terms = contact.reward.terms
    assert terms[:-1] == v2.reward.terms and terms[-1] == RewardTermCfg(
        "contact", 0.3, 2.0
    )
    assert contact == dataclasses.replace(
        v2, reward=dataclasses.replace(v2.reward, terms=terms)
    )
    assert contact.fingerprint() != v2.fingerprint()
    assert all(t.name != "contact" for p in PRESETS.values() if p is not contact
               for t in p.reward.terms)  # fmt: skip


def _with_gait_events(src: str, dst: Path) -> str:
    """*src* with gait events in its metadata: right stance 0-0.7 s, left 0.5-1.2 s."""
    import json

    from myosuite.biomechanics.retarget import REFIT_META_KEY

    data = dict(np.load(src))
    meta = json.loads(str(data[REFIT_META_KEY]))
    meta["gait_events_s"] = {
        "right_heel_strike": [0.0], "right_toe_off": [0.7],
        "left_heel_strike": [0.5], "left_toe_off": [0.1, 1.2],
    }  # fmt: skip
    data[REFIT_META_KEY] = np.array(json.dumps(meta))
    np.savez(dst, **data)
    return str(dst)


def test_contact_preset_cpu_and_twin_match_fullbody_v2(
    clips: dict[str, str], tmp_path: Path
) -> None:
    """Same observations, actions and failure rule as ``fullbody_v2`` on both backends;
    the reward differs by the weighted ``contact`` component alone."""
    clip = _with_gait_events(clips[V2_MODEL], tmp_path / "events.npz")
    presets = ("fullbody_v2", "fullbody_v2_contact")
    out = {}
    for p in presets:
        tk = {**_task_kwargs(clip), "preset": p}
        env = _cpu(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk), model=V2_MODEL)
        obs, _ = env.reset(seed=3)
        out[p] = (
            env.unwrapped,
            obs,
            [env.step(np.full(NU[V2_MODEL], a)) for a in (0.1, 0.6, 0.3)],
        )
    (u2, obs2, steps2), (uc, obsc, stepsc) = out[presets[0]], out[presets[1]]
    assert u2.observation_space == uc.observation_space
    assert u2.action_space == uc.action_space
    np.testing.assert_array_equal(obs2, obsc)
    w = uc._step_weights["contact"]
    assert uc.max_step_reward == pytest.approx(u2.max_step_reward + w)
    for s2, sc in zip(steps2, stepsc, strict=True):
        (o2, r2, t2, tr2, i2), (oc, rc, tc_, trc, ic) = s2, sc
        np.testing.assert_array_equal(o2, oc)
        assert (t2, tr2) == (tc_, trc) and "r_contact" not in i2
        assert 0.0 < ic["r_contact"] <= 1.0
        assert rc == pytest.approx(r2 + w * ic["r_contact"], abs=1e-9)
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    tk = {**_task_kwargs(clip), "model": V2_MODEL}
    twin = {
        p: rebuild_twin_cfg(MIMIC_V2_ENV_ID, task_kwargs={**tk, "preset": p})
        for p in presets
    }
    a, b = twin[presets[0]], twin[presets[1]]
    assert a.observations == b.observations and a.actions == b.actions
    assert a.terminations == b.terminations
    assert set(b.rewards) - set(a.rewards) == {"mimic_contact"}
    assert all(a.rewards[n] == b.rewards[n] for n in a.rewards)


@pytest.mark.parametrize("model", MODELS)
def test_cpu_physics_options(model: str) -> None:
    """The v2 solver (discrete, 2 ms, Newton 8/12) on both arms; elliptic cones on v2
    core only (a pass)."""
    m = compiled_scene(resolve_model(model))
    assert int(m.opt.integrator) == 4 and m.opt.timestep == pytest.approx(0.002)
    assert (m.opt.iterations, m.opt.ls_iterations) == (8, 12)
    assert int(m.opt.cone) == (1 if model == V2_MODEL else 0)
    assert (m.nu, m.nv) == (NU[model], NV[model])


# --------------------------------------------------------------------------- CPU


@pytest.mark.parametrize("model", MODELS)
def test_cpu_env_contract(clips: dict[str, str], model: str) -> None:
    cfg = EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=_task_kwargs(clips[model]))
    env = _cpu(cfg, model=model)
    u = env.unwrapped
    assert u.model_name == resolve_model(model)
    assert u.observation_space.shape == (POLICY_DIM[model] + GOAL_DIM,)
    assert u.action_space.shape == (NU[model],) and u._ctrl_dt == pytest.approx(0.01)
    obs, _ = env.reset(seed=3)
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    obs2, _ = _cpu(cfg, model=model).reset(seed=3)
    np.testing.assert_array_equal(obs, obs2)
    out = env.step(np.full(NU[model], 0.1))
    assert len(out) == 5
    info = out[4]
    assert u.task.effort == PRESETS[DEFAULT_PRESET].effort
    assert {"effort_activation", "effort_limit_torque"} <= set(info)
    assert "effort_wasted_torque" not in info
    w = u.task.effort.step_weights(0.01, u.task.reward.ref_dt)
    tracking = sum(u._step_weights[k[2:]] * v for k, v in info.items() if k[:2] == "r_")
    penalty = w["activation"] * info["effort_activation"] + (
        w["limit_torque"] * info["effort_limit_torque"]
    )
    assert out[1] == pytest.approx(tracking - penalty)
    assert out[1] <= u.max_step_reward


def test_elastic_variant_observes_activation_only(clips: dict[str, str]) -> None:
    """Elastic leg muscles carry a fiber length in ``act``; observations hold only
    the activation element of each muscle."""
    body = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    tk = {**_task_kwargs(clips[V2_RIGID_MODEL]), "body": body}
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    u = env.unwrapped
    assert u.model.na > NU_RIGID and len(u.info.act_adr) == NU_RIGID
    assert kinematic_fingerprint(u.model_name) == kinematic_fingerprint(V2_RIGID_MODEL)
    obs, _ = env.reset(seed=0)
    obs, *_ = env.step(np.full(NU_RIGID, 0.2))
    assert obs.shape == (POLICY_DIM_RIGID + GOAL_DIM,) and np.isfinite(obs).all()
    act = u.track_state().act
    assert act.shape == (NU_RIGID,) and (act >= 0).all() and (act <= 1).all()
    env.close()  # releases the process-global CPU callbacks (mjlab compiles fail under them)


# --------------------------------------------------------------------------- mjlab twin


@pytest.mark.parametrize("model", MODELS)
def test_mjlab_cfg_from_body(clips: dict[str, str], model: str) -> None:
    """The twin reads the solver options from the compiled body and the Warp buffers
    from its config; the effort penalties are the CPU's."""
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    tk = {**_task_kwargs(clips[model]), "model": model}
    cfg = rebuild_twin_cfg(MIMIC_V2_ENV_ID, task_kwargs=tk)
    body = model_cfg(resolve_model(model)).body_cfg
    assert (cfg.sim.njmax, cfg.sim.nconmax) == (body.njmax, body.nconmax)
    mj = cfg.sim.mujoco
    assert (mj.integrator, mj.iterations, mj.ls_iterations) == ("discrete", 8, 12)
    assert mj.cone == ("elliptic" if model == V2_MODEL else "pyramidal")
    assert cfg.decimation == 5 and mj.timestep == pytest.approx(0.002)
    ref_dt = PRESETS[DEFAULT_PRESET].reward.ref_dt
    effort = PRESETS[DEFAULT_PRESET].effort
    assert "effort_wasted_torque" not in cfg.rewards
    assert cfg.rewards["effort_activation"].weight == pytest.approx(
        -effort.activation / ref_dt
    )
    assert cfg.rewards["effort_limit_torque"].weight == pytest.approx(
        -effort.limit_torque / ref_dt
    )
    sensors = FullbodyV2SpecConfig(enable_jrf_sensors=True)
    cfg = rebuild_twin_cfg(
        MIMIC_V2_ENV_ID, task_kwargs={**tk, "model": V2_MODEL, "body": sensors}
    )
    assert cfg.sim.contact_sensor_maxmatch == 32
    # the existing task keeps MuscleMimic's buffers
    cfg = rebuild_twin_cfg(
        MIMIC_ENV_ID, task_kwargs={"overrides": {"motion.clips": clips[model]}}
    )
    assert (cfg.sim.njmax, cfg.sim.nconmax) == (768, 96)


@pytest.mark.mjlab
@pytest.mark.parametrize("model", MODELS)
def test_resets_on_the_joint_couplings(clips: dict[str, str], model: str) -> None:
    """Reference resets satisfy the knee/shoulder joint couplings on both halves
    (``test_mjlab_cpu_twins.py``'s bound; that test skips without KIT clips)."""
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv  # noqa: PLC0415

    from myosuite.envs.myo.backends.mjlab.tasks.registration import (  # noqa: PLC0415
        rebuild_twin_cfg,
    )
    from myosuite.physics.elastic_muscle import suspended_callbacks  # noqa: PLC0415
    from myosuite.tests.support.joint_couplings import (  # noqa: PLC0415
        joint_equality_residuals,
    )

    tk = {**_task_kwargs(clips[model], **{"reset.mode": "uniform"}), "model": model}
    cfg = rebuild_twin_cfg(MIMIC_V2_ENV_ID, task_kwargs=tk)
    cfg.scene.num_envs = 4
    with suspended_callbacks():  # built directly, not through make_env
        mj = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        mj.reset()
        qpos = mj.sim.data.qpos.cpu().numpy().astype(np.float64)
        qvel = mj.sim.data.qvel.cpu().numpy().astype(np.float64)
        for i in range(4):
            pos, vel = joint_equality_residuals(mj.sim.mj_model, qpos[i], qvel[i])
            assert max(np.abs(pos).max(), np.abs(vel).max()) < 1e-5, i
    finally:
        mj.close()
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    cpu = env.unwrapped
    for seed in range(3):
        cpu.reset(seed=seed)
        pos, vel = joint_equality_residuals(cpu.model, cpu.data.qpos, cpu.data.qvel)
        assert max(np.abs(pos).max(), np.abs(vel).max()) < 1e-6
    env.close()


def _parity(clip: str, model: str, device: str, body=None) -> dict[str, float]:
    torch = pytest.importorskip("torch")
    tk = {
        **_task_kwargs(clip, **{"reset.mode": "start"}),
        **({"body": body} if body else {}),
    }
    mj = make_env(
        EnvConfig(MIMIC_V2_ENV_ID, backend="mjlab", num_envs=1, task_kwargs=tk),
        model=model,
        device=device,
    )
    cpu = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk), model=model).unwrapped
    obs_mj, _ = mj.reset()
    obs_cpu, _ = cpu.reset(seed=0, options={"clip": 0})
    o_mj = torch.cat((obs_mj["policy"][0], obs_mj["goal"][0])).cpu().numpy()
    measured = {"obs0": float(np.abs(o_mj - obs_cpu).max())}
    mj.unwrapped.termination_manager.compute()
    r0_mj = float(mj.unwrapped.reward_manager.compute(dt=mj.unwrapped.step_dt)[0])
    r0_cpu = cpu.get_reward_dict({})["task_reward"]
    measured["reward0_rel"] = abs(r0_mj - r0_cpu) / abs(r0_cpu)
    keys = np.concatenate([[k] * n for k, n in cpu.obs_dims.items()])
    a = np.full(cpu.model.nu, 0.1, np.float32)
    for _ in range(5):
        obs_cpu, r_cpu, term_cpu, _, _ = cpu.step(a)
        obs_mj, r_mj, term_mj, _, _ = mj.step(torch.tensor(a, device=device)[None])
        o_mj = torch.cat((obs_mj["policy"][0], obs_mj["goal"][0])).cpu().numpy()
        rel = abs(float(r_mj[0]) - r_cpu) / abs(r_cpu)
        measured["reward_rel"] = max(measured.get("reward_rel", 0.0), rel)
        assert bool(term_mj[0]) == term_cpu
        for k in cpu.obs_dims:
            d = float(np.abs(o_mj - obs_cpu)[keys == k].max())
            measured[k] = max(measured.get(k, 0.0), d)
    mj.close()
    cpu.close()
    print(
        f"\n[parity {model} {device}] "
        + " ".join(f"{k}={v:.3g}" for k, v in measured.items())
    )
    return measured


TOL = {"touch": 0.5, "joint_vel": 0.1, "root_vel": 0.1, "site_rvel": 0.1}
"""``test_mimic_track.py::test_mjlab_twin_parity``'s open-loop bounds (others 2e-3)."""


@pytest.mark.mjlab
@pytest.mark.parametrize("model", MODELS)
def test_mjlab_twin_parity(clips: dict[str, str], model: str) -> None:
    """From the same reference start the twin observes and scores like the CPU env:
    the reset obs to 1e-5 and the first reward to 1e-5 rel (no physics), then 5 open-loop
    control steps (25 physics steps) within the myoMimic-v0 bounds."""
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = _parity(clips[model], model, device)
    assert m["obs0"] <= 1e-5 and m["reward0_rel"] <= 1e-5
    assert m["reward_rel"] <= 3e-3
    for k, v in m.items():
        if k not in ("obs0", "reward0_rel", "reward_rel"):
            assert v <= TOL.get(k, 2e-3), (k, v)


@pytest.mark.mjlab
@pytest.mark.slow
def test_mjlab_twin_parity_elastic(clips: dict[str, str]) -> None:
    """The elastic variant: Warp callbacks against the CPU runtime (reported; the
    Warp kernel's float32 torque drifts ~5e-4 N·m over 200 steps)."""
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    body = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    m = _parity(clips[V2_RIGID_MODEL], V2_MODEL, device, body=body)
    assert m["obs0"] <= 1e-5 and m["reward0_rel"] <= 1e-5
    assert m["reward_rel"] <= 3e-3
