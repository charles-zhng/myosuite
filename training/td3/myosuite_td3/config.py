# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
#
# Settings and default values adapted from FastTD3 (MIT, LICENSE-FastTD3.txt) as distributed
# with msk_envs (Apache-2.0, github.com/willwng/msk_envs commit 0832c5c4,
# msk_envs/train/td3/config.py). Changed: updates per transition instead of per step,
# checkpoint, budget and initial-action settings added.
"""Settings of the TD3 trainer."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class TD3Config:
    """FastTD3 settings. Defaults are those of Wang et al. 2026 (arXiv 2609.11083) unless noted.

    The number of gradient updates follows from the transitions collected, not from the
    number of envs: one critic update of ``batch_size`` samples per
    ``transitions_per_update`` new transitions. More envs therefore mean more updates per
    vectorised step and the same data reuse (:attr:`replay_ratio`).
    """

    transitions: float = 614.4e6
    """Transitions of a full run (the learning rates decay over them)."""
    batch_size: int = 8192
    transitions_per_update: int = 512
    """New transitions per critic update (Wang et al.: 8 updates per 4096)."""
    policy_frequency: int = 4
    """Critic updates per actor update."""
    buffer_transitions: float = 10e6
    """Replay size. Ours: Wang et al. keep 26.2e6, more than fits with large observations."""
    learning_starts: int = 10
    """Vectorised steps collected before the first update."""

    gamma: float = 0.99
    tau: float = 0.1
    num_atoms: int = 101
    v_min: float = -5.0
    v_max: float = 15.0
    """Support of the value distribution: set it to cover the task's discounted returns."""
    clipped_double_q: bool = True
    policy_noise: float = 0.001
    noise_clip: float = 0.5
    std_min: float = 0.001
    std_max: float = 0.4
    """Range of the exploration noise SD, drawn per env and episode (actions in [-1, 1])."""

    init_action: float = 0.0
    """Action of the untrained policy, in (-1, 1). With excitations, 0 is half of the
    maximum in every muscle and -0.8 is 0.1."""
    actor_hidden: int = 512
    critic_hidden: int = 768
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    lr_end_ratio: float = 0.1
    """Final learning rate over the initial one (cosine decay)."""
    weight_decay: float = 0.001
    amp: bool = True
    """bfloat16 autocast on CUDA."""
    compile: bool = True
    """``torch.compile`` the updates on CUDA."""

    seed: int = 0
    max_hours: float = math.inf
    """Wall-clock budget over all restarts of a run."""
    log_every: int = 100
    """Vectorised steps per log line."""
    checkpoint_minutes: float = 10.0
    """Time between resumable checkpoints (``latest.pt``)."""
    snapshot_minutes: float = 30.0
    """Time between kept policy snapshots (``model_<transitions>.pt``)."""
    save_buffer: bool = False
    """Store the replay buffer with ``latest.pt``. Without it a restart begins with an
    empty buffer and collects ``refill_steps`` before it updates again."""
    refill_steps: int = 250
    """Vectorised steps collected after a restart without a saved buffer."""

    def __post_init__(self) -> None:
        for name in ("batch_size", "transitions_per_update", "policy_frequency",
                     "learning_starts", "log_every", "num_atoms"):  # fmt: skip
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not self.v_min < self.v_max:
            raise ValueError("v_min must be below v_max")
        if not -1 < self.init_action < 1:
            raise ValueError("init_action must lie inside (-1, 1)")
        if not 0 <= self.std_min <= self.std_max:
            raise ValueError("need 0 <= std_min <= std_max")

    @property
    def replay_ratio(self) -> float:
        """Samples replayed by the critic per collected transition."""
        return self.batch_size / self.transitions_per_update

    def lr_scale(self, transitions: float) -> float:
        """Cosine factor of the learning rates after *transitions*."""
        p = min(max(transitions / self.transitions, 0.0), 1.0)
        return self.lr_end_ratio + (1 - self.lr_end_ratio) * 0.5 * (
            1 + math.cos(math.pi * p)
        )
