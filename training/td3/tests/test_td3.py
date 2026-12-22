# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The trainer on a toy problem: replay, value projection, update count, learning, resume."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from myosuite_td3.buffer import ReplayBuffer
from myosuite_td3.config import TD3Config
from myosuite_td3.deploy import load_policy
from myosuite_td3.networks import RunningNorm, project
from myosuite_td3.runner import BUFFER, LATEST, Runner


class SpeedEnv:
    """A damped cart: hold 1 m/s with the difference of two actions; |x| > 20 m ends it."""

    num_obs, num_actions, device = 2, 2, "cpu"

    def __init__(self, num_envs: int = 64, horizon: int = 50, seed: int = 0) -> None:
        self.num_envs, self.horizon = num_envs, horizon
        self.meta = {"action_range": [0.0, 1.0]}
        self._gen = torch.Generator().manual_seed(seed)

    def _new(self, n: int) -> torch.Tensor:
        return torch.randn(n, 2, generator=self._gen) * torch.tensor([0.1, 0.5])

    def reset(self) -> torch.Tensor:
        self.s, self.t = self._new(self.num_envs), torch.zeros(self.num_envs)
        return self.s.clone()

    def step(self, action: torch.Tensor):
        x, v = self.s.unbind(-1)
        v = v + 0.1 * (4.0 * (action[:, 0] - action[:, 1]) - v)
        self.s, self.t = torch.stack((x + 0.1 * v, v), -1), self.t + 1
        reward = torch.exp(-((v - 1.0) ** 2))
        term, trunc = self.s[:, 0].abs() > 20, self.t >= self.horizon
        done = term | trunc
        self.s = torch.where(done[:, None], self._new(self.num_envs), self.s)
        self.t = self.t * ~done
        return self.s.clone(), reward, term, trunc

    def pop_log(self) -> dict[str, float]:
        return {}


CFG = TD3Config(
    transitions=64 * 1500, batch_size=256, transitions_per_update=64,
    buffer_transitions=64 * 1000, gamma=0.9, v_min=0.0, v_max=10.0, num_atoms=51,
    actor_hidden=64, critic_hidden=64, actor_lr=1e-3, critic_lr=1e-3, log_every=50,
    refill_steps=5,
)  # fmt: skip


def _rows(out) -> list[dict]:
    return [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]


def test_buffer_pairs_each_step_with_the_next() -> None:
    """Sampled successors are the next step of the same env, also after wrapping round."""
    b = ReplayBuffer(5, 3, 1, 1, "cpu")
    no = torch.zeros(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="two stored steps"):
        b.sample(1)
    for k in range(12):
        code = 10.0 * k + torch.arange(3.0)
        b.add(code[:, None], code[:, None], code, no, no)
    s = b.sample(2000)
    np.testing.assert_allclose(s.next_obs - s.obs, 10.0)
    np.testing.assert_allclose(s.act[:, 0], s.reward)
    assert set((s.reward // 10).tolist()) == {
        7.0,
        8.0,
        9.0,
        10.0,
    }  # 11 has no successor


def test_buffer_masks_time_outs_but_not_falls() -> None:
    b = ReplayBuffer(4, 2, 1, 1, "cpu")
    z = torch.zeros(2, 1)
    b.add(z, z, torch.tensor([1.0, 2.0]), torch.tensor([True, False]),
          torch.tensor([True, True]))  # fmt: skip
    b.add(z, z, torch.zeros(2), *torch.zeros(2, 2, dtype=torch.bool))
    s = b.sample(200)
    fell = s.reward == 1.0
    assert s.terminated[fell].all() and (s.weight[fell] == 1).all()
    assert not s.terminated[~fell].any() and (s.weight[~fell] == 0).all()


def test_projection_keeps_mass_and_mean() -> None:
    support = torch.linspace(-2.0, 6.0, 33)
    probs = torch.softmax(torch.randn(2, 50, 33), -1)
    reward, discount = torch.rand(50) * 0.5, torch.full((50,), 0.6)
    out = project(probs, support, reward, discount)
    np.testing.assert_allclose(out.sum(-1), 1.0, atol=1e-5)
    want = reward + discount * (probs * support).sum(-1)
    np.testing.assert_allclose((out * support).sum(-1), want, atol=1e-5)
    terminal = project(probs, support, reward, torch.zeros(50))
    np.testing.assert_allclose(
        (terminal * support).sum(-1), reward.expand(2, -1), atol=1e-5
    )
    top = project(probs, support, torch.full((50,), 100.0), discount)
    np.testing.assert_allclose(top[..., -1], 1.0, atol=1e-5)


def test_running_norm_matches_the_pooled_statistics() -> None:
    x = torch.randn(400, 3) * torch.tensor([1.0, 5.0, 0.1]) + 2.0
    norm = RunningNorm(3)
    for part in x.split([10, 150, 240]):
        norm.update(part)
    np.testing.assert_allclose(norm.mean, x.mean(0), atol=1e-4)
    np.testing.assert_allclose(norm.var, x.var(0, unbiased=False), rtol=1e-3)


@pytest.mark.parametrize("num_envs", [48, 64, 256])
def test_updates_follow_transitions_not_envs(tmp_path, num_envs: int) -> None:
    """The same transitions give the same number of updates for any number of envs."""
    total = 256 * 30
    cfg = dataclasses.replace(CFG, transitions=total, learning_starts=1)
    r = Runner(SpeedEnv(num_envs), cfg, tmp_path)
    r.train()
    skipped = max(cfg.learning_starts, 1) * num_envs / cfg.transitions_per_update
    want = total / cfg.transitions_per_update - skipped
    assert abs(r.agent.updates - want) <= 1 + num_envs / cfg.transitions_per_update
    assert cfg.replay_ratio == 4.0


def test_learns_to_hold_the_speed(tmp_path) -> None:
    """Reward per step from about 0.4 to above 0.9 of 1, and the saved policy acts alike."""
    r = Runner(SpeedEnv(), CFG, tmp_path)
    assert r.train() == "done"
    rows = [x for x in _rows(tmp_path) if "reward" in x]
    assert rows[0]["reward"] < 0.6
    env, policy = SpeedEnv(seed=5), load_policy(tmp_path / LATEST)[0]
    obs, total = env.reset(), []
    for _ in range(49):
        a = policy(obs.numpy())
        assert (a >= 0).all() and (a <= 1).all()
        np.testing.assert_allclose(a, (r.agent.act(obs) + 1) / 2, atol=1e-6)
        obs, reward, *_ = env.step(torch.as_tensor(2 * a - 1, dtype=torch.float32))
        total.append(reward.mean().item())
    assert np.mean(total[20:]) > 0.9, (rows[0]["reward"], total[::10])
    for key in (
        "policy_shift_rms",
        "actor_grad_norm",
        "critic_grad_norm",
        "sim_fraction",
    ):
        assert np.isfinite(rows[-1][key]), key


@pytest.mark.parametrize("save_buffer", [False, True])
def test_a_stopped_run_continues(tmp_path, save_buffer: bool) -> None:
    """A stop request checkpoints; the next runner takes up weights, counts and clock, with
    the buffer if it was saved and a refill before the first update if not."""
    cfg = dataclasses.replace(CFG, transitions=64 * 80, save_buffer=save_buffer)
    r = Runner(SpeedEnv(), cfg, tmp_path)
    step, calls = r.env.step, []

    def stop_after_40(a):
        calls.append(1)
        if len(calls) == 40:
            r.request_stop()
        return step(a)

    r.env.step = stop_after_40
    assert r.train() == "stopped"
    assert r.transitions == 64 * 40 and (tmp_path / BUFFER).is_file() == save_buffer

    again = Runner(SpeedEnv(seed=1), cfg, tmp_path)
    assert again.transitions == r.transitions and again.restarts == 1
    assert again.agent.updates == r.agent.updates and again.wall_s == r.wall_s
    for a, b in zip(again.agent.actor.parameters(), r.agent.actor.parameters()):
        assert torch.equal(a, b)
    s0 = r.agent.actor_opt.state_dict()["state"][0]["exp_avg"]
    assert torch.equal(again.agent.actor_opt.state_dict()["state"][0]["exp_avg"], s0)
    if save_buffer:
        assert again.buffer.ptr == 40 and again._warmup == 0
        assert torch.equal(again.buffer.obs[:40], r.buffer.obs[:40])
        assert (
            again.buffer.sample(500).weight == 1
        ).all()  # the join is masked, not sampled
        assert again.buffer.truncated[39].all()
    else:
        assert again.buffer.ptr == 0 and again._warmup == cfg.refill_steps
    assert again.train() == "done"
    assert (
        again.transitions == cfg.transitions and again.agent.updates > r.agent.updates
    )


def test_resume_refuses_another_task(tmp_path) -> None:
    cfg = dataclasses.replace(CFG, transitions=64 * 12)
    Runner(SpeedEnv(), cfg, tmp_path).train()
    other = SpeedEnv()
    other.num_obs = 3
    with pytest.raises(ValueError, match="differ from the env"):
        Runner(other, cfg, tmp_path)


def test_a_smaller_policy_step_can_be_set_on_resume(tmp_path) -> None:
    """The learning rates come from the current config, not from the checkpoint."""
    cfg = dataclasses.replace(CFG, transitions=64 * 20)
    Runner(SpeedEnv(), cfg, tmp_path).train()
    slow = dataclasses.replace(cfg, transitions=64 * 40, actor_lr=1e-5)
    r = Runner(SpeedEnv(), slow, tmp_path)
    r.train()
    assert r.agent.actor_opt.param_groups[0]["lr"] <= 1e-5
    assert r.agent.critic_opt.param_groups[0]["lr"] > 1e-5


def test_the_untrained_policy_outputs_the_initial_action(tmp_path) -> None:
    cfg = dataclasses.replace(CFG, init_action=-0.8)
    act = Runner(SpeedEnv(), cfg, tmp_path).agent.act(torch.randn(5, 2))
    np.testing.assert_allclose(act, -0.8, atol=1e-6)


def test_config_rejects_bad_values() -> None:
    for bad in (
        {"v_min": 1.0, "v_max": 1.0},
        {"transitions_per_update": 0},
        {"std_min": 1.0},
    ):
        with pytest.raises(ValueError):
            TD3Config(**bad)
    c = TD3Config(transitions=100)
    assert c.lr_scale(0) == 1.0 and c.lr_scale(100) == pytest.approx(c.lr_end_ratio)
