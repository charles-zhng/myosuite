# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The joint-limit cost (``fullbody_v2_activation_limit``) in the trainer: scored on simulated states like the env
scores it, predicted by the world model in imagination, learned from the replay buffer with a gradient that reaches
the action, and absent without the preset."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

BODY, PRESET, TERM = (
    "myofullbody_v2",
    "fullbody_v2_activation_limit",
    "effort_limit_torque",
)
_REWARD_ATOL = 1.2e-3
"""As ``test_effort._REWARD_ATOL``."""


@pytest.fixture(scope="module")
def limit_setup(body_clips: Any) -> tuple[Any, Any]:
    from tests.test_runner import _make

    clip = str(body_clips(BODY) / "clip0.npz")
    net = dict(wm_hidden=(256, 256, 256), wm_batch=64)
    return _make(clip, num_envs=4, body=BODY, preset=PRESET, **net)


def _limit_term(runner: Any) -> tuple[Any, float, dict[str, Any]]:
    return runner.reward_terms[runner.reward_names.index(TERM)]


@pytest.mark.tier2
def test_the_term_and_the_reward_match_the_env(limit_setup: Any) -> None:
    from supermimic.heads import StepCtx

    env, runner = limit_setup
    u, cmd = env.unwrapped, runner.cmd
    rm = u.reward_manager
    col = rm._term_names.index(TERM)
    fn, _, p = _limit_term(runner)
    feet = len(cmd.touch_sensor.cfg.primary.pattern)
    assert runner.num_touch == feet + 1
    u.reset()
    gen = torch.Generator().manual_seed(0)
    seen = 0.0
    for _ in range(12):
        a_prev = u.action_manager.action.clone()
        a = torch.rand(4, runner.nm, generator=gen)
        _, rew, dones, _ = env.step(a)
        if dones.any():
            break
        S1 = cmd.read_state()
        value = fn(runner.heads, StepCtx(S1, cmd.f, a, a_prev), **p)
        env_value = rm._step_reward[:, col] / rm.get_term_cfg(TERM).weight
        torch.testing.assert_close(value, env_value, atol=1e-7, rtol=1e-5)
        r, _ = runner._reward_term(S1, cmd.f, a, a_prev)
        torch.testing.assert_close(r, rew, atol=_REWARD_ATOL, rtol=0.0)
        s, _ = runner.heads.track(StepCtx(S1, cmd.f, a, a_prev))
        assert s.touch.shape[-1] == feet
        seen = max(seen, float(value.max()))
    assert seen > 1e-3  # a limit acted: not a comparison of zeros


@pytest.mark.tier2
def test_the_mirror_image_keeps_the_limit_cost(limit_setup: Any) -> None:
    _, runner = limit_setup
    t = torch.arange(float(runner.num_touch))[None]
    out = runner.mirror.touch(t)
    assert out[0, -1] == t[0, -1]
    assert sorted(out[0].tolist()) == t[0].tolist() and not torch.equal(out, t)


@pytest.mark.tier2
def test_imagination_learns_the_cost_and_passes_a_gradient(limit_setup: Any) -> None:
    """After fitting the world model to a small buffer, the imagined cost follows the simulated one, and a step
    against its gradient lowers the imagined cost."""
    from supermimic.heads import StepCtx, unflatten_body
    from supermimic.runner import STATS

    _, runner = limit_setup
    torch.manual_seed(0)
    runner.init_collection()
    runner.collect(60, {k: [] for k in STATS})
    first = [float(runner.wm_update()[2]) for _ in range(5)]
    for _ in range(400):
        last = float(runner.wm_update()[2])
    assert last < 0.5 * np.mean(first)

    buf, n = runner.buffer.data, runner.buffer.size
    flat = {k: v[:n].flatten(0, 1) for k, v in buf.items()}
    on = flat["touch1"][:, -1] > 1.0
    assert int(on.sum()) >= 8
    S = unflatten_body(flat["s"], runner.nq) + (flat["act"].float(), flat["touch"])
    if runner.fiber is not None:
        S = S + (flat["fib"],)
    a = flat.get("u", flat["a"]).float().requires_grad_(True)
    fn, w, p = _limit_term(runner)
    assert w < 0
    S1 = runner.transition(runner.wm, S, a)
    cost = fn(runner.heads, StepCtx(S1, flat["f"] + 1, a), **p)
    true = fn(
        runner.heads,
        StepCtx(S[:7] + (flat["touch1"],) + S[8:], flat["f"] + 1, a),
        **p,
    )
    r = float(torch.corrcoef(torch.stack((cost.detach(), true)))[0, 1])
    assert r > 0.8, r
    (g,) = torch.autograd.grad(cost.sum(), a)
    norm = g.norm(dim=-1)
    assert bool(torch.isfinite(g).all())
    assert float((norm[on] > 0).float().mean()) > 0.9
    step = a.detach() - 0.05 * g / norm.clamp(min=1e-12)[:, None]
    lower = fn(
        runner.heads,
        StepCtx(runner.transition(runner.wm, S, step), flat["f"] + 1, step),
        **p,
    )
    assert float((lower[on] < cost[on]).float().mean()) > 0.9


@pytest.mark.tier2
def test_other_presets_carry_no_limit_cost(body_clips: Any) -> None:
    from tests.test_runner import _make

    clip = str(body_clips(BODY) / "clip0.npz")
    env, runner = _make(clip, body=BODY, preset="fullbody_v2_activation")
    assert runner.cmd.limit_torque is None and TERM not in runner.reward_names
    feet = len(runner.cmd.touch_sensor.cfg.primary.pattern)
    assert runner.num_touch == feet == runner.cmd.read_state()[7].shape[-1]
    assert runner.wm.net[-1].out_features == runner.wm.out_dim + feet


@pytest.mark.tier2
def test_checkpoints_record_the_preset(limit_setup: Any, tmp_path: Any) -> None:
    from supermimic.deploy import biomech_policy

    _, runner = limit_setup
    path = str(tmp_path / "ck.pt")
    runner.save(path)
    assert biomech_policy(path)["preset"] == PRESET
    runner.load(path)
