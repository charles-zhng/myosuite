# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The joint-limit cost (``EffortCfg.limit_torque``): its term, prices, option and twin."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import thoracic_spine
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS, EffortCfg
from myosuite.envs.myo.tasks.mimic.tracking.models import V2_MODEL, compiled_body
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.terms.joint_limits import (
    activation_prices,
    angle_shares,
    joint_limit_torque,
    limit_torque_from_data,
)

pytestmark = pytest.mark.tier2

ON, OFF = "fullbody_v2_activation_limit", "fullbody_v2_activation"
LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("clip") / "v2.npz"
    write_synthetic_clip(
        path, compiled_body(V2_MODEL), 1.5, 1.0, 0.3, 0, model_name=V2_MODEL
    )
    return str(path)


def _config(clip: str, preset: str, **kw: Any) -> EnvConfig:
    overrides = {"motion.clips": clip, "reset.mode": "start"}
    tk = {"preset": preset, "overrides": overrides}
    return EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk, ctrl_dt=0.02, **kw)


@pytest.fixture(scope="module")
def cpu(clip: str) -> Iterator[Any]:
    env = make_env(_config(clip, ON), model=V2_MODEL)
    yield env
    env.close()


def _pose(m: mujoco.MjModel, overshoot: dict[str, float]) -> np.ndarray:
    """``qpos0`` lifted off the ground, with joints this far (rad) past a limit: the lower
    one for a negative value."""
    q = m.qpos0.copy()
    q[2] += 1.0
    for name, x in overshoot.items():
        j = m.joint(name).id
        q[m.jnt_qposadr[j]] = m.jnt_range[j, 0 if x < 0 else 1] + x
    project_joint_couplings(JointCouplings.from_model(m), q)
    return q


def _forward(env: Any, qpos: np.ndarray) -> Any:
    u = env.unwrapped
    env.reset(seed=0)
    u.data.qpos[:], u.data.qvel[:], u.data.act[u.info.act_adr] = qpos, 0.0, 0.05
    mujoco.mj_forward(u.model, u.data)
    return u


PAST = {"T7_T8_FE": -np.radians(0.05), "knee_angle_r": -np.radians(0.6)}
"""Far enough past the stops that they push. The fibres keep the lengths of the reset pose;
at 0.3 deg of extension their forces already bend the knee as fast as its stop would."""


def test_the_preset_only_adds_the_limit_cost() -> None:
    on, off = PRESETS[ON], PRESETS[OFF]
    assert on.effort.limit_torque == off.effort.activation > 0
    assert on == dataclasses.replace(
        off, effort=dataclasses.replace(off.effort, limit_torque=0.1)
    )
    assert all(p.effort.limit_torque == 0 for k, p in PRESETS.items() if k != ON)
    assert on.fingerprint() != off.fingerprint() == "e3440ffec944ba24"
    with pytest.raises(ValueError, match="limit_torque"):
        EffortCfg(limit_torque=-1.0)


def test_term_counts_active_limit_rows_only() -> None:
    """Stale rows and other constraints are left out; the share weights each joint."""
    kind = np.array([[LIMIT, 0, LIMIT, LIMIT]])
    ids, force = np.array([[2, 1, 0, 1]]), np.array([[10.0, 7.0, 4.0, 100.0]])
    active, share = np.array([[True, True, True, False]]), np.array([1.0, 1.0, 0.1])
    args = (kind, ids, force, active, LIMIT, share)
    np.testing.assert_allclose(joint_limit_torque(np, *args), [5.0])
    torch = pytest.importorskip("torch")
    args = tuple(torch.as_tensor(a) if isinstance(a, np.ndarray) else a for a in args)
    np.testing.assert_allclose(joint_limit_torque(torch, *args), [5.0])


def test_spine_torques_count_on_the_total_angle() -> None:
    """The shares of a region's levels sum to 1; other hinges have share 1."""
    m = compiled_body(V2_MODEL)
    share = angle_shares(m)
    levels = [m.joint(n).id for n in thoracic_spine.level_joints("FE")]
    assert share[levels].sum() == pytest.approx(1.0)
    assert share[m.joint("T7_T8_FE").id] == pytest.approx(1 / 10.08, rel=1e-3)
    assert share[m.joint("knee_angle_r").id] == 1.0
    assert share[m.jnt_type != mujoco.mjtJoint.mjJNT_HINGE].max() == 0.0


def test_prices_exist_for_every_limit_and_are_symmetric() -> None:
    m = compiled_body(V2_MODEL)
    price, share = activation_prices(m), angle_shares(m)
    counted = (share > 0) & (m.jnt_limited != 0)
    assert np.isfinite(price).all() and (price[counted] > 0).all()
    assert (price[share == 0] == 0).all()
    for j in range(m.njnt):
        name = m.joint(j).name
        if name.endswith("_r"):
            other = price[m.joint(name[:-2] + "_l").id]
            assert price[j] == pytest.approx(other, rel=0.02), name


def test_cost_is_the_priced_limit_torque_and_zero_without_one(cpu: Any) -> None:
    u = _forward(cpu, _middle(cpu.unwrapped.model))
    assert not (u.data.efc_type == LIMIT).any()
    assert u.get_reward_dict({})["effort_limit_torque"] == 0.0

    u = _forward(cpu, _pose(u.model, PAST))
    m, d = u.model, u.data
    rows = np.flatnonzero((d.efc_type == LIMIT) & (d.efc_force > 0))
    price, share = activation_prices(m), angle_shares(m)
    expected = sum(price[d.efc_id[r]] * d.efc_force[r] for r in rows)
    out = u.get_reward_dict({})
    assert out["effort_limit_torque"] == pytest.approx(expected, rel=1e-12)
    assert limit_torque_from_data(d, share) > 1.0
    names = {m.joint(int(d.efc_id[r])).name for r in rows}
    assert {"T7_T8_FE", "knee_angle_r"} <= names


def _middle(m: mujoco.MjModel) -> np.ndarray:
    """Every independent joint at mid-range, off the ground."""
    q = m.qpos0.copy()
    q[2] += 1.0
    on = (m.jnt_limited != 0) & (m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    q[m.jnt_qposadr[on]] = m.jnt_range[on].mean(1)
    project_joint_couplings(JointCouplings.from_model(m), q)
    return q


def test_reward_differs_from_the_old_preset_by_the_cost_alone(clip: str) -> None:
    """The option changes nothing but the reward; off, the env reports no limit cost."""
    runs = {}
    for preset in (ON, OFF):
        env = make_env(_config(clip, preset), model=V2_MODEL)
        obs, _ = env.reset(seed=3)
        rng = np.random.default_rng(0)
        steps = [env.step(rng.uniform(0, 1, env.unwrapped.model.nu)) for _ in range(12)]
        runs[preset] = obs, steps, env.unwrapped._effort_weights
        env.close()
    (obs_on, on, w), (obs_off, off, _) = runs[ON], runs[OFF]
    np.testing.assert_array_equal(obs_on, obs_off)
    cost = []
    for a, b in zip(on, off, strict=True):
        np.testing.assert_array_equal(a[0], b[0])
        assert a[2:4] == b[2:4]
        assert "effort_limit_torque" not in b[4]
        cost.append(w["limit_torque"] * a[4]["effort_limit_torque"])
        assert a[1] == pytest.approx(b[1] - cost[-1], abs=1e-12)
    assert max(cost) > 0


def test_mjlab_twin_scores_the_same_limit_torque(clip: str, cpu: Any) -> None:
    """The same poses past limits in both simulators give the same cost, and the twin's
    config carries the option only when it is on."""
    pytest.importorskip("mjlab")
    torch = pytest.importorskip("torch")
    from myosuite.envs.myo.backends.mjlab.tasks import mdp
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    tk = {"overrides": {"motion.clips": clip}, "model": V2_MODEL}
    cfg = {
        p: rebuild_twin_cfg(MIMIC_V2_ENV_ID, task_kwargs={**tk, "preset": p})
        for p in (ON, OFF)
    }
    assert set(cfg[ON].rewards) - set(cfg[OFF].rewards) == {"effort_limit_torque"}
    assert cfg[ON].rewards["effort_limit_torque"].weight == pytest.approx(-0.1 / 0.01)
    assert cfg[ON].observations == cfg[OFF].observations

    m = cpu.unwrapped.model
    poses = [_pose(m, PAST), _pose(m, {"T7_T8_FE": -np.radians(0.1)}), _middle(m)]
    want = []
    for q in poses:
        u = _forward(cpu, q)
        want.append((u.effort_terms()["limit_torque"], u.data.act.copy()))
    env = make_env(
        _config(clip, ON, backend="mjlab", num_envs=len(poses)),
        model=V2_MODEL,
        device="cpu",
    )
    try:
        v = env.unwrapped
        env.reset()
        d = v.sim.data
        d.qpos[:] = torch.tensor(np.stack(poses), dtype=torch.float32)
        d.qpos[:, :3] += v.scene.env_origins
        d.qvel[:], d.ctrl[:] = 0.0, 0.0
        d.act[:] = torch.tensor(np.stack([a for _, a in want]), dtype=torch.float32)
        v.sim.forward()
        rm = v.reward_manager
        term = rm.get_term_cfg("effort_limit_torque")
        assert isinstance(term.func, mdp.limit_torque)
        got = term.func(v, **term.params).cpu().numpy()
    finally:
        env.close()
    expected = np.array([c for c, _ in want])
    assert expected[2] == got[2] == 0.0
    assert (expected[:2] > 1e-3).all()
    np.testing.assert_allclose(got[:2], expected[:2], rtol=1e-2)


def test_mjlab_term_rejects_a_positive_weight() -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks import mdp

    cfg = SimpleNamespace(weight=1.0, params={"entity_name": "robot"})
    with pytest.raises(ValueError, match="non-positive"):
        mdp.limit_torque(cfg, SimpleNamespace())
