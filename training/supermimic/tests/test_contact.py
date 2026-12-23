# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The ``fullbody_v2_contact`` preset in the trainer: its ``contact`` reward component is scored on the method's
states like the env scores it, the total reward equals the env's, gradients reach the action through the world
model's touch when a foot is loaded in reference swing, and checkpoints record the preset."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

BODY = "myofullbody_v2"
PRESET = "fullbody_v2_contact"
_REWARD_ATOL = 1.2e-3
"""As ``test_effort._REWARD_ATOL`` (the wasted torque's gap dominates)."""


def _clip_with_events(src: Path, dst: Path) -> str:
    from myosuite.biomechanics.retarget import REFIT_META_KEY

    data = dict(np.load(src))
    meta = json.loads(str(data[REFIT_META_KEY]))
    # right foot in stance and left foot in swing over the first 0.5 s
    meta["gait_events_s"] = {"right_heel_strike": [0.0], "right_toe_off": [0.7],
                             "left_heel_strike": [0.5], "left_toe_off": [0.0, 1.2]}  # fmt: skip
    data[REFIT_META_KEY] = np.array(json.dumps(meta))
    np.savez(dst, **data)
    return str(dst)


@pytest.fixture(scope="module")
def contact_setup(body_clips: Any, tmp_path_factory: Any) -> tuple[Any, Any]:
    from tests.test_runner import _make

    clip = _clip_with_events(
        body_clips(BODY) / "clip0.npz", tmp_path_factory.mktemp("contact") / "clip.npz"
    )
    return _make(clip, num_envs=4, body=BODY, preset=PRESET)


@pytest.mark.tier2
def test_contact_term_and_reward_match_the_env(contact_setup: Any) -> None:
    from supermimic.heads import StepCtx

    env, runner = contact_setup
    u, cmd = env.unwrapped, runner.cmd
    names = runner.reward_names
    assert "mimic_contact" in names
    rm = u.reward_manager
    col = rm._term_names.index("mimic_contact")
    u.reset()
    gen = torch.Generator().manual_seed(0)
    for _ in range(6):
        a_prev = u.action_manager.action.clone()
        a = torch.rand(4, cmd.info.num_muscles, generator=gen) * 0.3
        _, rew, dones, _ = env.step(a)
        assert not dones.any()
        S1 = cmd.read_state()
        ctx = StepCtx(S1, cmd.f, a, a_prev)
        fn, w, p = runner.reward_terms[names.index("mimic_contact")]
        torch.testing.assert_close(fn(runner.heads, ctx, **p), rm._step_reward[:, col] / rm.get_term_cfg("mimic_contact").weight,
                                   atol=1e-5, rtol=0)  # fmt: skip
        r, _ = runner._reward_term(S1, cmd.f, a, a_prev)
        torch.testing.assert_close(r, rew, atol=_REWARD_ATOL, rtol=0.0)


def _touch_model(runner: Any, touch_mean_n: float) -> Any:
    """A copy of the world model whose touch head depends on its inputs and predicts about ``touch_mean_n`` per
    foot body (the fresh model's zero output layer gives a constant touch and no gradient at all)."""
    wm = copy.deepcopy(runner.wm)
    gen = torch.Generator().manual_seed(0)
    last = wm.net[-1]
    with torch.no_grad():
        touch_rows = last.weight[wm.out_dim :]
        touch_rows.copy_(torch.randn(touch_rows.shape, generator=gen) * 0.1)
        wm.touch_norm.mean.fill_(touch_mean_n)
    return wm


def _contact_step(
    contact_setup: Any, touch_mean_n: float
) -> tuple[Any, Any, Any, Any, float]:
    """One imagined step from a simulated state 0.1 s into the clip; returns the action, the predicted touch, the
    weighted contact reward, the reference foot contact and the term's weight."""
    from supermimic.heads import StepCtx

    env, runner = contact_setup
    u, cmd = env.unwrapped, runner.cmd
    u.reset()
    for _ in range(5):
        env.step(torch.full((4, cmd.info.num_muscles), 0.3))
    S = cmd.read_state()
    fn, w, p = runner.reward_terms[runner.reward_names.index("mimic_contact")]
    a = torch.full((4, cmd.info.num_muscles), 0.4, requires_grad=True)
    S1 = runner.transition(_touch_model(runner, touch_mean_n), S, a)
    touch = S1[7]
    touch.retain_grad()
    rew = w * fn(runner.heads, StepCtx(S1, cmd.f + 1, a), **p)
    rew.sum().backward()
    return a, touch, rew, runner.heads.ref(cmd.f + 1).foot_contact, w


@pytest.mark.tier2
def test_contact_gradient_reaches_the_action(contact_setup: Any) -> None:
    """The early-loading case: the left foot carries load while the reference has it in swing. The gradient
    reaches the action and lowers the reward as the left foot's load grows."""
    a, touch, _, ref, _ = _contact_step(contact_setup, 25.0)
    assert bool((ref[:, 0] == 1).all()) and bool((ref[:, 1] == 0).all())
    left = touch.shape[1] // 2
    assert bool((touch[:, left:] > 0).all())
    assert a.grad is not None and bool(torch.isfinite(a.grad).all())
    assert float(a.grad.abs().max()) > 0
    assert bool((touch.grad[:, left:] < 0).all())


@pytest.mark.tier2
def test_no_gradient_when_the_model_predicts_no_contact_in_stance(
    contact_setup: Any,
) -> None:
    """Known limitation, asserted as current behaviour: the world model's touch is a ReLU, so when it predicts no
    contact (negative pre-activation) for a foot the reference has in stance, the contact term is at its worst
    for that foot but passes no gradient to the action. The term can push load off a swing foot, not onto a
    stance foot."""
    a, touch, rew, ref, w = _contact_step(contact_setup, -200.0)
    assert bool((ref[:, 0] == 1).all())
    assert bool((touch == 0).all())
    assert float(rew.max()) < 0.75 * float(w)
    assert a.grad is not None and float(a.grad.abs().max()) == 0.0


@pytest.mark.tier2
def test_checkpoints_record_the_contact_preset(
    contact_setup: Any, tmp_path: Path
) -> None:
    from supermimic.deploy import biomech_policy

    _, runner = contact_setup
    assert runner.env_settings()["preset"] == PRESET
    runner.save(str(tmp_path / "ck.pt"))
    assert biomech_policy(str(tmp_path / "ck.pt"))["preset"] == PRESET
