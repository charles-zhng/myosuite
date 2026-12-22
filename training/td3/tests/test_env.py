# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The mjlab adapter on a small registered task (elbow pose, six muscles)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from myosuite_td3.config import TD3Config
from myosuite_td3.deploy import load_policy

pytest.importorskip("mjlab")

from myosuite_td3.env import MjlabEnv  # noqa: E402
from myosuite_td3.runner import LATEST, Runner  # noqa: E402

ENV_ID = "myoElbowPose1D6MRandom-v0"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def env():
    e = MjlabEnv(ENV_ID, 4, DEVICE)
    yield e
    e.close()


def test_steps_and_monitors(env) -> None:
    obs = env.reset()
    assert obs.shape == (4, env.num_obs) and env.num_actions == 6
    for _ in range(3):
        obs, reward, term, trunc = env.step(torch.zeros(4, 6, device=DEVICE))
    assert obs.shape == (4, env.num_obs) and torch.isfinite(obs).all()
    assert reward.shape == term.shape == trunc.shape == (4,)
    log = env.pop_log()
    assert log["nonfinite_resets"] == 0 and log["nefc_max"] >= 0
    assert not [k for k in log if k.startswith("overflow_")]


def test_actions_map_to_the_action_range(env, monkeypatch) -> None:
    seen = []
    step = env.env.step
    monkeypatch.setattr(env.env, "step", lambda a: seen.append(a) or step(a))
    for a in (-1.0, 0.0, 1.0):
        env.step(torch.full((4, 6), a, device=DEVICE))
    assert [float(x.mean()) for x in seen] == [0.0, 0.5, 1.0]


def test_a_non_finite_env_is_reset_and_counted(env, monkeypatch) -> None:
    env.reset()
    env.pop_log()
    step = env.env.step

    def broken(a):
        obs, reward, term, trunc, extras = step(a)
        obs = {k: v.clone() for k, v in obs.items()}
        obs[env.groups[0]][1] = float("nan")
        return obs, reward, term, trunc, extras

    monkeypatch.setattr(env.env, "step", broken)
    obs, reward, term, trunc = env.step(torch.zeros(4, 6, device=DEVICE))
    assert torch.isfinite(obs).all()
    assert bool(term[1]) and not bool(trunc[1]) and float(reward[1]) == 0.0
    assert env.pop_log()["nonfinite_resets"] == 1


def test_trains_and_plays_back(env, tmp_path) -> None:
    """A few updates on the real env; the checkpoint records how to rebuild it."""
    cfg = TD3Config(
        transitions=4 * 40, batch_size=16, transitions_per_update=16, log_every=10,
        buffer_transitions=4 * 40, actor_hidden=32, critic_hidden=32, compile=False,
    )  # fmt: skip
    r = Runner(env, cfg, tmp_path)
    assert r.train() == "done" and r.agent.updates > 0
    policy, meta = load_policy(tmp_path / LATEST)
    assert meta["env_id"] == ENV_ID and meta["action_range"] == [0.0, 1.0]
    a = policy(np.zeros(env.num_obs))
    assert a.shape == (6,) and (a >= 0).all() and (a <= 1).all()
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert "nefc_max" in rows[0] and 0 < rows[0]["sim_fraction"] <= 1
