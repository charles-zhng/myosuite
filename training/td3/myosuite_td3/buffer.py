# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Replay buffer that stores each observation once, in half precision."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_HALF_MAX = 65504.0


@dataclass
class Batch:
    """Sampled transitions; ``weight`` is 0 where the next observation is unknown."""

    obs: torch.Tensor
    act: torch.Tensor
    reward: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor
    weight: torch.Tensor


class ReplayBuffer:
    """Ring buffer of the last *steps* vectorised steps of *num_envs* envs.

    The next observation of a transition is the observation stored one step later. After
    a time-out that is the start of another episode, so the transition gets weight 0;
    after a termination it is not used, because the value there is 0.

    Args:
        steps: Vectorised steps kept (at least 2).
        num_envs: Envs per step.
        n_obs: Observation size.
        n_act: Action size.
        device: Torch device.
    """

    def __init__(
        self, steps: int, num_envs: int, n_obs: int, n_act: int, device: str
    ) -> None:
        if steps < 2:
            raise ValueError("the buffer needs at least 2 steps per env")
        self.steps, self.num_envs, self.device = steps, num_envs, device
        half = {"dtype": torch.float16, "device": device}
        self.obs = torch.zeros((steps, num_envs, n_obs), **half)
        self.act = torch.zeros((steps, num_envs, n_act), **half)
        self.reward = torch.zeros((steps, num_envs), device=device)
        self.terminated = torch.zeros(
            (steps, num_envs), dtype=torch.bool, device=device
        )
        self.truncated = torch.zeros_like(self.terminated)
        self.ptr = 0

    @property
    def filled(self) -> int:
        """Vectorised steps held."""
        return min(self.ptr, self.steps)

    @property
    def bytes(self) -> int:
        """Memory of the stored tensors."""
        return sum(t.numel() * t.element_size() for t in self._tensors().values())

    def _tensors(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in
                ("obs", "act", "reward", "terminated", "truncated")}  # fmt: skip

    @torch.no_grad()
    def add(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Append one step of every env (*obs* is the observation the action was taken in)."""
        i = self.ptr % self.steps
        self.obs[i] = obs.clamp(-_HALF_MAX, _HALF_MAX)
        self.act[i] = act
        self.reward[i] = reward
        self.terminated[i] = terminated
        self.truncated[i] = truncated & ~terminated
        self.ptr += 1

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None) -> Batch:
        """*n* transitions, uniform over the steps whose successor is stored.

        Raises:
            ValueError: If fewer than two steps are held.
        """
        if self.filled < 2:
            raise ValueError("sampling needs two stored steps")
        kw = {"device": self.device, "generator": generator}
        age = torch.randint(1, self.filled, (n,), **kw)
        env = torch.randint(0, self.num_envs, (n,), **kw)
        t = (self.ptr - 1 - age) % self.steps
        after = (t + 1) % self.steps
        return Batch(
            obs=self.obs[t, env].float(),
            act=self.act[t, env].float(),
            reward=self.reward[t, env],
            next_obs=self.obs[after, env].float(),
            terminated=self.terminated[t, env],
            weight=(~self.truncated[t, env]).float(),
        )

    def state_dict(self) -> dict[str, object]:
        """Contents (the filled part only) for a checkpoint."""
        n = self.filled
        return {"ptr": self.ptr, **{k: v[:n].cpu() for k, v in self._tensors().items()}}

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore :meth:`state_dict`; the envs restart, so the last step has no successor.

        Raises:
            ValueError: If the shapes differ.
        """
        for k, v in self._tensors().items():
            x = state[k]
            if x.shape[1:] != v.shape[1:] or len(x) > len(v):
                raise ValueError(
                    f"saved buffer {k} {tuple(x.shape)} does not fit {tuple(v.shape)}"
                )
            if len(x) < len(v) and state["ptr"] > len(x):
                raise ValueError(
                    "a full buffer can only be restored at the same length"
                )
            v[: len(x)] = x.to(v.device)
        self.ptr = int(state["ptr"])
        if self.ptr:
            last = (self.ptr - 1) % self.steps
            self.truncated[last] = ~self.terminated[last]
