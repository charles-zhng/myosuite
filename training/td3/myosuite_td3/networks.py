# Copyright (c) 2025 Younggyo Seo (FastTD3). Modified for MyoSuite by the MyoSuite Authors.
#
# Adapted from FastTD3 (MIT, LICENSE-FastTD3.txt) as distributed with msk_envs
# (Apache-2.0, github.com/willwng/msk_envs commit 0832c5c4, msk_envs/train/nets).
"""Actor, distributional twin critic and observation normaliser."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _mlp(n_in: int, hidden: int) -> list[nn.Module]:
    sizes = (n_in, hidden, hidden // 2, hidden // 4)
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return layers


class Actor(nn.Module):
    """Deterministic policy: normalised observations to actions in [-1, 1].

    The untrained policy outputs *init_action* everywhere.
    """

    def __init__(
        self, n_obs: int, n_act: int, hidden: int, init_action: float = 0.0
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(*_mlp(n_obs, hidden))
        self.head = nn.Linear(hidden // 4, n_act)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.atanh(init_action))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Actions of normalised observations."""
        return torch.tanh(self.head(self.body(obs)))


class TwinCritic(nn.Module):
    """Two Q networks, each a categorical distribution over a fixed value support."""

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden: int,
        num_atoms: int,
        v_min: float,
        v_max: float,
    ) -> None:
        super().__init__()
        self.nets = nn.ModuleList(
            nn.Sequential(
                *_mlp(n_obs + n_act, hidden), nn.Linear(hidden // 4, num_atoms)
            )
            for _ in range(2)
        )
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Logits ``(2, B, atoms)``."""
        x = torch.cat((obs, act), -1)
        return torch.stack([net(x) for net in self.nets]).float()

    def values(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected values ``(..., B)`` of *logits* ``(..., B, atoms)``."""
        return (F.softmax(logits, -1) * self.support).sum(-1)


def project(
    probs: torch.Tensor,
    support: torch.Tensor,
    reward: torch.Tensor,
    discount: torch.Tensor,
) -> torch.Tensor:
    """Distribution of ``reward + discount * z`` on the fixed *support*.

    Args:
        probs: ``(..., B, A)`` probabilities of the support values ``z``.
        support: ``(A,)`` evenly spaced values.
        reward: ``(B,)``.
        discount: ``(B,)``, 0 at terminal transitions.

    Returns:
        ``(..., B, A)`` probabilities. The mean is kept unless values leave the support.
    """
    lo, hi, n = support[0], support[-1], len(support)
    target = (reward[:, None] + discount[:, None] * support).clamp(lo, hi)
    b = (target - lo) / (hi - lo) * (n - 1)
    lower = b.floor().clamp(0, n - 2)
    frac = b - lower
    index = lower.long().expand_as(probs)
    out = torch.zeros_like(probs)
    out.scatter_add_(-1, index, probs * (1 - frac))
    out.scatter_add_(-1, index + 1, probs * frac)
    return out


class RunningNorm(nn.Module):
    """Running mean and standard deviation of the observations."""

    def __init__(self, n_obs: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(n_obs))
        self.register_buffer("var", torch.ones(n_obs))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Add a batch ``(B, n_obs)`` to the statistics."""
        n = x.shape[0]
        total = self.count + n
        share = (n / total).to(x.dtype)
        delta = x.mean(0) - self.mean
        var = x.var(0, unbiased=False)
        self.var += share * (var - self.var) + share * (1 - share) * delta**2
        self.mean += share * delta
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised *x*."""
        return (x - self.mean) / (self.var.sqrt() + self.eps)
