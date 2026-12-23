# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Play a checkpoint without the trainer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .networks import Actor, RunningNorm


def load_policy(
    path: str | Path, device: str = "cpu"
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    """The deterministic policy of a checkpoint.

    Args:
        path: ``latest.pt`` or a ``model_*.pt`` snapshot.
        device: Torch device.

    Returns:
        ``policy(obs)`` from the flat raw observation to the env action (in the
        ``action_range`` the policy was trained with), and the checkpoint's env record.
    """
    s = torch.load(path, map_location=device, weights_only=True)
    n_obs, n_act = s["sizes"]
    norm = RunningNorm(n_obs).to(device)
    actor = Actor(n_obs, n_act, s["cfg"]["actor_hidden"]).to(device)
    norm.load_state_dict(s["agent"]["norm"])
    actor.load_state_dict(s["agent"]["actor"])
    low, high = s["env"].get("action_range", (-1.0, 1.0))

    @torch.no_grad()
    def policy(obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs, np.float32), device=device)
        a = actor(norm(x)).cpu().numpy().astype(float)
        return low + (a + 1.0) * (high - low) / 2

    return policy, s["env"]
