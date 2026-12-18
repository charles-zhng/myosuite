"""Mimic tracking on the midfoot body: the forefoot bears load, so it is in the touch observation."""

from __future__ import annotations

import numpy as np

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.tracking.env import body_indices, policy_dims
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    MODELS,
    ModelInfo,
    compiled_body,
    fullbody_v2_model,
)
from myosuite.terms import mimic_track as mt


def test_midfoot_body_touches_with_the_forefoot() -> None:
    name = fullbody_v2_model(FullbodyV2SpecConfig(enable_midfoot=True))
    cfg = MODELS[name]
    m = compiled_body(name)
    feet = sorted(cfg.foot_bodies, key=lambda n: m.body(n).id)
    assert feet == [
        f"{b}_{s}" for s in "rl" for b in ("calcn", "forefoot", "toes")
    ]
    _, _, touch = body_indices(m, cfg)
    dims = policy_dims(("touch",), ModelInfo(m), len(cfg.tracked_bodies), len(touch))
    assert len(touch) == dims["touch"] == 6


def test_default_body_touch_is_heel_and_toe() -> None:
    cfg = MODELS[fullbody_v2_model()]
    assert cfg.foot_bodies == ("calcn_r", "toes_r", "calcn_l", "toes_l")


def test_contact_reward_sums_each_foot() -> None:
    """Rigid feet (heel, toe) score as before, bit for bit; split feet sum their three bodies."""
    rng = np.random.default_rng(0)
    contact = rng.integers(-1, 2, (5, 2)).astype(float)
    def score(touch: np.ndarray) -> np.ndarray:
        s = _Obj(touch=touch)
        r = _Obj(foot_contact=contact)
        return mt.REWARDS["contact"](np, s, None, r, 2.0)

    t4 = rng.uniform(0, 200, (5, 4))
    load = t4[..., 0::2] + t4[..., 1::2]
    err = np.where(contact >= 0, contact - np.tanh(load / mt.CONTACT_FORCE_N), 0.0)
    np.testing.assert_array_equal(score(t4), mt._exp_mse(np, err, 2.0))
    t6 = rng.uniform(0, 200, (5, 6))
    split = np.stack([t6[:, :3].sum(-1), t6[:, 3:].sum(-1)], -1)
    zero = np.zeros(len(t6))
    two = np.stack([split[:, 0], zero, split[:, 1], zero], -1)
    np.testing.assert_array_equal(score(t6), score(two))


class _Obj:
    def __init__(self, **kw: np.ndarray) -> None:
        self.__dict__.update(kw)
