# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The task's effort penalties (``fullbody_v2`` preset) in the trainer's differentiable reward: the analytic mean
squared activation and wasted torque equal the env's reward terms on simulated transitions, the total reward equals
the env's, gradients reach the policy's action through both, and the ``supermimic`` preset has neither."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

EFFORT = ("effort_activation", "effort_wasted_torque")
# Largest gaps measured over 20 steps on 4 worlds (actions alternating U(0, 1) and U(0, 0.3)); bounds about 3x them.
# The activation is the simulator's state itself (gap 1.5e-8). The wasted torque reads MuJoCo's moment arms and forces
# there and the method's geometry and force laws here: relative gap 9.7e-5 on the rigid-tendon bodies, 3.4e-3 on the
# elastic one (its tendon forces from the fiber state, up to 34 N of 2.5 kN). Total reward: 1e-5 and 3.9e-4 absolute
# (largest step reward 0.24).
_ACT_ATOL = 1e-6
_WASTED_RTOL = {"myofullbody_v2_calibrated": 3e-4, "myofullbody_v2_elastic": 1e-2}
_REWARD_ATOL = 1.2e-3


@pytest.fixture(scope="module", params=list(_WASTED_RTOL))
def effort_setup(request: Any, body_clips: Any) -> tuple[str, Any, Any]:
    from tests.test_runner import _make

    body = request.param
    return (body, *_make(str(body_clips(body) / "clip0.npz"), num_envs=4, body=body, preset="fullbody_v2"))


def _env_terms(u: Any) -> dict[str, Any]:
    """The env's raw value of each effort term of the last step (its stored rate over its weight)."""
    rm = u.reward_manager
    return {n: rm._step_reward[:, rm._term_names.index(n)] / rm.get_term_cfg(n).weight for n in EFFORT}


@pytest.mark.tier2
def test_effort_terms_and_reward_match_the_env(effort_setup: Any) -> None:
    from supermimic.heads import StepCtx

    body, env, runner = effort_setup
    u, cmd = env.unwrapped, runner.cmd
    names = runner.reward_names
    assert all(n in names for n in EFFORT)
    assert (runner.heads.wasted_torque.fiber is not None) == (runner.fiber is not None)
    u.reset()
    gen = torch.Generator().manual_seed(0)
    wasted = []
    for t in range(10):
        a_prev = u.action_manager.action.clone()
        a = torch.rand(4, cmd.info.num_muscles, generator=gen) * (1.0 if t % 2 == 0 else 0.3)
        _, rew, dones, _ = env.step(a)
        assert not dones.any()
        S1 = cmd.read_state()
        ctx = StepCtx(S1, cmd.f, a, a_prev)
        ours = {n: fn(runner.heads, ctx, **p) for n, (fn, _, p) in zip(names, runner.reward_terms, strict=True)}
        env_terms = _env_terms(u)
        torch.testing.assert_close(ours["effort_activation"], env_terms["effort_activation"], atol=_ACT_ATOL, rtol=0)
        torch.testing.assert_close(ours["effort_wasted_torque"], env_terms["effort_wasted_torque"], atol=0.0,
                                   rtol=_WASTED_RTOL[body])  # fmt: skip
        wasted.append(env_terms["effort_wasted_torque"])
        r, _ = runner._reward_term(S1, cmd.f, a, a_prev)
        torch.testing.assert_close(r, rew, atol=_REWARD_ATOL, rtol=0.0)
    assert float(torch.stack(wasted).mean()) > 0.1  # the states co-contract: not a comparison of zeros


@pytest.mark.tier2
def test_the_wasted_torque_catches_a_wrong_moment_arm(effort_setup: Any) -> None:
    """Mutations the tolerance must catch: the right knee's moment arms dropped, the forces at zero activation."""
    from myosuite.terms.cocontraction import wasted_muscle_torque

    body, env, runner = effort_setup
    u, cmd = env.unwrapped, runner.cmd
    u.reset()
    env.step(torch.full((4, cmd.info.num_muscles), 0.8))
    S1 = cmd.read_state()
    w = runner.heads.wasted_torque
    env_w = _env_terms(u)["effort_wasted_torque"]
    arms, F = w.moment_arms_forces(S1)
    cut = arms.clone()
    cut[..., list(w.joints).index("knee_angle_r")] = 0.0
    for bad in (wasted_muscle_torque(torch, cut, F) / w.body_mass,
                w(S1[:6] + (torch.zeros_like(S1[6]),) + S1[7:])):  # fmt: skip
        assert bool(((bad - env_w).abs() > _WASTED_RTOL[body] * env_w.abs()).any())


@pytest.mark.tier2
def test_gradients_reach_the_action_through_both_terms(effort_setup: Any) -> None:
    """An imagined transition from a simulated state: each effort term has a finite, nonzero gradient in the action."""
    from supermimic.heads import StepCtx

    _, env, runner = effort_setup
    u, cmd = env.unwrapped, runner.cmd
    u.reset()
    env.step(torch.full((4, cmd.info.num_muscles), 0.5))
    S = cmd.read_state()
    fns = dict(zip(runner.reward_names, runner.reward_terms, strict=True))
    for name in EFFORT:
        a = torch.full((4, cmd.info.num_muscles), 0.4, requires_grad=True)
        S1 = runner.transition(runner.wm, S, a)
        fn, w, p = fns[name]
        (w * fn(runner.heads, StepCtx(S1, cmd.f + 1, a), **p)).sum().backward()
        g = a.grad
        assert g is not None and bool(torch.isfinite(g).all()), name
        assert float(g.abs().max()) > 0, name


@pytest.mark.tier2
def test_the_supermimic_preset_has_no_effort_terms(body_clips: Any) -> None:
    from tests.test_runner import _make

    body = "myofullbody_v2_calibrated"
    _, runner = _make(str(body_clips(body) / "clip0.npz"), body=body)
    assert runner.heads.wasted_torque is None
    assert not any(n.startswith("effort") for n in runner.reward_names)
    assert runner.env_settings()["preset"] == "supermimic"


@pytest.mark.tier2
def test_the_activation_preset_trains_and_evaluates_like_fullbody_v2(body_clips: Any, tmp_path: Any) -> None:
    """``fullbody_v2_activation`` against ``fullbody_v2`` on ``myofullbody_v2``: the same task contract (observations,
    actuators, timing), action and failure terms, checkpoint settings but the preset, and observation options for the
    evaluation's loader; the trainer has the activation term only, and on the same states the env's reward differs by
    the wasted-torque penalty alone."""
    from dataclasses import asdict

    from supermimic.config import fast_runner_cfg
    from supermimic.deploy import biomech_policy
    from supermimic.env import TaskEnvCfg, make_task_env
    from supermimic.runner import SuperMimicRunner

    from tests.test_runner import TINY

    body, presets = "myofullbody_v2", ("fullbody_v2", "fullbody_v2_activation")
    made = {}
    for p in presets:
        torch.manual_seed(0)
        task = TaskEnvCfg(body=body, preset=p, motion_file=str(body_clips(body) / "clip0.npz"), num_envs=2,
                          sampling_mode="start")  # fmt: skip
        env = make_task_env(task, "cpu", seed=0)
        made[p] = (env, SuperMimicRunner(env, asdict(fast_runner_cfg(**TINY)), device="cpu"))
    (env2, run2), (enva, runa) = made[presets[0]], made[presets[1]]
    u2, ua = env2.unwrapped, enva.unwrapped
    assert run2.task_contract() == runa.task_contract()
    s2, sa = run2.env_settings(), runa.env_settings()
    assert (s2.pop("preset"), sa.pop("preset")) == presets and s2 == sa
    assert u2.cfg.observations == ua.cfg.observations
    assert u2.cfg.actions == ua.cfg.actions and u2.action_manager.total_action_dim == ua.action_manager.total_action_dim
    assert u2.cfg.terminations == ua.cfg.terminations
    assert u2.termination_manager.active_terms == ua.termination_manager.active_terms
    assert set(run2.reward_names) - set(runa.reward_names) == {"effort_wasted_torque"}
    assert "effort_activation" in runa.reward_names and runa.heads.wasted_torque is None
    loaded = {}
    for p, (_, runner) in made.items():
        runner.save(str(tmp_path / f"{p}.pt"))
        loaded[p] = biomech_policy(str(tmp_path / f"{p}.pt"))
    assert [loaded[p]["preset"] for p in presets] == list(presets)
    assert loaded[presets[0]]["overrides"] == loaded[presets[1]]["overrides"]
    assert loaded[presets[0]]["ctrl_dt"] == loaded[presets[1]]["ctrl_dt"]

    rm2 = u2.reward_manager
    wasted = rm2.active_terms.index("effort_wasted_torque")
    u2.reset(seed=0)
    ua.reset(seed=0)
    gen = torch.Generator().manual_seed(0)
    for _ in range(4):
        a = torch.rand(2, run2.cmd.info.num_muscles, generator=gen)
        o2, r2, d2, _ = env2.step(a)
        oa, ra, da, _ = enva.step(a)
        torch.testing.assert_close(oa["policy"], o2["policy"], atol=1e-6, rtol=0)
        torch.testing.assert_close(oa["goal"], o2["goal"], atol=1e-6, rtol=0)
        assert torch.equal(d2, da)
        penalty = rm2._step_reward[:, wasted] * u2.step_dt
        assert bool((penalty < 0).all())
        torch.testing.assert_close(ra, r2 - penalty, atol=1e-6, rtol=0)


@pytest.mark.tier1
def test_length_rates_are_moment_arms(body: Any) -> None:
    """``length_velocities``: one velocity gives ``length_velocity``; unit joint velocities give the lengths' central
    differences (float32, step 1e-3 rad; measured gap 1.1e-4 m)."""
    from supermimic.muscle_geometry import MuscleGeometry

    from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo

    info = ModelInfo(body)
    geo = MuscleGeometry(body, "cpu")
    gen = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor(info.q_lo, dtype=torch.float32), torch.tensor(info.q_hi, dtype=torch.float32)
    q = lo + (hi - lo) * (0.25 + 0.5 * torch.rand(16, len(lo), generator=gen))
    qd = torch.randn(16, len(lo), generator=gen)
    L, Ld = geo.length_velocity(q, qd)
    L2, Ld2 = geo.length_velocities(q, qd.unsqueeze(-2))
    assert torch.equal(L, L2) and torch.equal(Ld, Ld2[:, 0])
    cols = [info.indep_names.index(n) for n in ("hip_flexion_r", "knee_angle_r", "ankle_angle_l")]
    E = torch.eye(len(lo))[cols]
    _, arms = geo.length_velocities(q, E.expand(16, -1, -1))
    h = 1e-3
    for k, e in enumerate(E):
        fd = (geo.length_velocity(q + h * e, qd)[0] - geo.length_velocity(q - h * e, qd)[0]) / (2 * h)
        torch.testing.assert_close(arms[:, k], fd, atol=3e-4, rtol=0)
