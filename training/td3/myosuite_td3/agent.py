# Copyright (c) 2025 Younggyo Seo (FastTD3). Modified for MyoSuite by the MyoSuite Authors.
#
# Adapted from FastTD3 (MIT, LICENSE-FastTD3.txt) as distributed with msk_envs
# (Apache-2.0, github.com/willwng/msk_envs commit 0832c5c4, msk_envs/train/td3/trainer.py).
"""TD3 updates with a distributional twin critic."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from .buffer import Batch
from .config import TD3Config
from .networks import Actor, RunningNorm, TwinCritic, project


class Agent:
    """Networks, optimisers and updates.

    Args:
        cfg: Settings.
        n_obs: Observation size.
        n_act: Action size.
        device: Torch device.
    """

    def __init__(self, cfg: TD3Config, n_obs: int, n_act: int, device: str) -> None:
        self.cfg, self.device = cfg, device
        self.norm = RunningNorm(n_obs).to(device)
        self.actor = Actor(n_obs, n_act, cfg.actor_hidden, cfg.init_action).to(device)
        self.critic = TwinCritic(
            n_obs, n_act, cfg.critic_hidden, cfg.num_atoms, cfg.v_min, cfg.v_max
        ).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        cuda = str(device).startswith("cuda")
        opt = {"betas": (0.9, 0.95), "weight_decay": cfg.weight_decay, "fused": cuda}
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=cfg.actor_lr, **opt
        )
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=cfg.critic_lr, **opt
        )
        self.updates = 0
        self._amp = cfg.amp and cuda
        self._critic_loss = self._critic_loss_fn
        self._actor_loss = self._actor_loss_fn
        if cfg.compile and cuda:
            self._critic_loss = torch.compile(self._critic_loss_fn)
            self._actor_loss = torch.compile(self._actor_loss_fn)

    def _autocast(self) -> torch.autocast:
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._amp)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic actions of raw observations."""
        with self._autocast():
            return self.actor(self.norm(obs)).float()

    def _critic_loss_fn(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        discount: torch.Tensor,
        weight: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            next_act = (self.actor(next_obs) + noise).clamp(-1.0, 1.0)
            probs = F.softmax(self.target(next_obs, next_act), -1)
            goal = project(probs, self.target.support, reward, discount)
            if self.cfg.clipped_double_q:
                value = (goal * self.target.support).sum(-1)
                goal = torch.where((value[0] < value[1])[:, None], goal[0], goal[1])
                goal = goal.expand_as(probs)
        logits = self.critic(obs, act)
        ce = -(goal * F.log_softmax(logits, -1)).sum(-1).sum(0)
        loss = (ce * weight).sum() / weight.sum().clamp(min=1.0)
        return loss, self.critic.values(logits.detach()).mean()

    def _actor_loss_fn(self, obs: torch.Tensor) -> torch.Tensor:
        q = self.critic.values(self.critic(obs, self.actor(obs)))
        return -(q.amin(0) if self.cfg.clipped_double_q else q.mean(0)).mean()

    def _set_lr(self, transitions: float) -> None:
        k = self.cfg.lr_scale(transitions)
        for opt, lr in (
            (self.actor_opt, self.cfg.actor_lr),
            (self.critic_opt, self.cfg.critic_lr),
        ):
            for g in opt.param_groups:
                g["lr"] = lr * k

    def update(self, batch: Batch, transitions: float) -> dict[str, torch.Tensor]:
        """One critic update, the actor's when due, and the target's step.

        Args:
            batch: Raw transitions.
            transitions: Transitions collected so far (learning-rate decay).

        Returns:
            Losses, the mean value and the gradient norms (detached tensors).
        """
        c = self.cfg
        self._set_lr(transitions)
        obs, next_obs = self.norm(batch.obs), self.norm(batch.next_obs)
        noise = (torch.randn_like(batch.act) * c.policy_noise).clamp(
            -c.noise_clip, c.noise_clip
        )
        discount = c.gamma * (~batch.terminated).float()
        with self._autocast():
            loss, value = self._critic_loss(
                obs, batch.act, batch.reward, next_obs, discount, batch.weight, noise
            )
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        out = {"critic_loss": loss.detach(), "q_mean": value,
               "critic_grad_norm": _grad_norm(self.critic)}  # fmt: skip
        self.critic_opt.step()
        self.updates += 1
        if self.updates % c.policy_frequency == 0:
            with self._autocast():
                actor_loss = self._actor_loss(obs)
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            out["actor_grad_norm"] = _grad_norm(self.actor)
            self.actor_opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target.parameters()), list(self.critic.parameters()), c.tau
            )
        return out

    def state_dict(self) -> dict[str, Any]:
        """Everything :meth:`load_state_dict` needs to continue."""
        return {
            **{k: getattr(self, k).state_dict() for k in _PARTS},
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore :meth:`state_dict`."""
        for k in _PARTS:
            getattr(self, k).load_state_dict(state[k])
        self.updates = int(state["updates"])


_PARTS = ("norm", "actor", "critic", "target", "actor_opt", "critic_opt")


def _grad_norm(module: torch.nn.Module) -> torch.Tensor:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
