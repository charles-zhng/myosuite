# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Training loop: collect, update, log, checkpoint and resume."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import torch

from .agent import Agent
from .buffer import ReplayBuffer
from .config import TD3Config

LATEST = "latest.pt"
BUFFER = "latest_buffer.pt"


class VecEnv(Protocol):
    """What the runner needs of a vectorised env that resets finished envs itself."""

    num_envs: int
    num_obs: int
    num_actions: int
    device: str
    meta: dict[str, Any]
    """Stored in the checkpoints (how to rebuild the env)."""

    def reset(self) -> torch.Tensor:
        """Observations ``(N, num_obs)`` of new episodes in every env."""

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(obs, reward, terminated, truncated)`` for actions in [-1, 1]; *obs* of a
        finished env is the first of its next episode."""

    def pop_log(self) -> dict[str, float]:
        """Task measures since the last call."""


def _save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Runner:
    """Trains an :class:`~.agent.Agent` on a :class:`VecEnv`.

    Args:
        env: The env.
        cfg: Settings.
        out: Run directory. A ``latest.pt`` in it is resumed.
        clock: Time source in s (tests).
    """

    def __init__(
        self,
        env: VecEnv,
        cfg: TD3Config,
        out: str | Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.env, self.cfg, self.out, self.clock = env, cfg, Path(out), clock
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        n = env.num_envs
        self.agent = Agent(cfg, env.num_obs, env.num_actions, env.device)
        steps = max(2, int(cfg.buffer_transitions // n))
        self.buffer = ReplayBuffer(steps, n, env.num_obs, env.num_actions, env.device)
        self.transitions = 0
        self.wall_s = 0.0
        self.restarts = 0
        self._credit = 0.0
        self._warmup = cfg.learning_starts
        self._stop = False
        if (self.out / LATEST).is_file():
            self._resume()

    # ------------------------------------------------------------------ checkpoints

    def _state(self) -> dict[str, Any]:
        return {
            "agent": self.agent.state_dict(),
            "transitions": self.transitions,
            "wall_s": self.wall_s,
            "restarts": self.restarts,
            "credit": self._credit,
            "cfg": dataclasses.asdict(self.cfg),
            "env": self.env.meta,
            "sizes": (self.env.num_obs, self.env.num_actions),
        }

    def save(self) -> None:
        """Write ``latest.pt`` (and the replay buffer if configured), each atomically."""
        if self.cfg.save_buffer:
            state = {"transitions": self.transitions, **self.buffer.state_dict()}
            _save(state, self.out / BUFFER)
        _save(self._state(), self.out / LATEST)

    def snapshot(self) -> None:
        """Write a kept checkpoint named by the transitions collected."""
        _save(self._state(), self.out / f"model_{self.transitions:012d}.pt")

    def _resume(self) -> None:
        dev = self.env.device
        s = torch.load(self.out / LATEST, map_location=dev, weights_only=True)
        if tuple(s["sizes"]) != (self.env.num_obs, self.env.num_actions):
            raise ValueError(
                f"checkpoint sizes {s['sizes']} differ from the env's "
                f"{(self.env.num_obs, self.env.num_actions)}"
            )
        self.agent.load_state_dict(s["agent"])
        self.transitions, self.wall_s = int(s["transitions"]), float(s["wall_s"])
        self.restarts, self._credit = int(s["restarts"]) + 1, float(s["credit"])
        torch.manual_seed(self.cfg.seed + 1_000_003 * self.restarts)
        self._warmup = self.cfg.refill_steps
        path = self.out / BUFFER
        if self.cfg.save_buffer and path.is_file():
            b = torch.load(path, map_location="cpu", weights_only=True)
            if b.pop("transitions") == self.transitions:
                self.buffer.load_state_dict(b)
                self._warmup = 0
        self._log({"event": "resumed", "buffer_steps": self.buffer.filled})

    def _log(self, row: dict[str, Any]) -> None:
        row = {"transitions": self.transitions, "hours": self.wall_s / 3600, **row}
        with (self.out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    # ------------------------------------------------------------------ training

    def request_stop(self, *_: Any) -> None:
        """Checkpoint and leave :meth:`train` after the current step (signal handler)."""
        self._stop = True

    def _sync(self) -> float:
        if str(self.env.device).startswith("cuda"):
            torch.cuda.synchronize()
        return self.clock()

    def _updates_due(self) -> int:
        self._credit += self.env.num_envs / self.cfg.transitions_per_update
        due = int(self._credit)
        self._credit -= due
        return due

    def train(self) -> str:
        """Run until the transition or time budget is spent or a stop is requested.

        Returns:
            ``"done"`` or ``"stopped"``.
        """
        cfg, env, agent = self.cfg, self.env, self.agent
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, self.request_stop)
        n, dev = env.num_envs, env.device
        obs = env.reset()
        span = cfg.std_max - cfg.std_min
        scale = cfg.std_min + span * torch.rand(n, 1, device=dev)
        ret, length = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        acc = _Accumulator(dev)
        probe: torch.Tensor | None = None
        probe_act: torch.Tensor | None = None
        steps, start = 0, self.wall_s
        t0 = last_save = last_snap = last_log = self._sync()
        sim_s = update_s = 0.0
        num_updates = 0
        while self.transitions < cfg.transitions and self.wall_s < cfg.max_hours * 3600:
            t = self._sync()
            agent.norm.update(obs)
            act = agent.act(obs)
            act = (act + scale * torch.randn_like(act)).clamp(-1.0, 1.0)
            next_obs, reward, term, trunc = env.step(act)
            self.buffer.add(obs, act, reward, term, trunc)
            obs, done = next_obs, term | trunc
            new = cfg.std_min + span * torch.rand(n, 1, device=dev)
            scale = torch.where(done[:, None], new, scale)
            ret, length = ret + reward, length + 1
            acc.add("return", ret * done, done)
            acc.add("length", length * done, done)
            acc.add("terminated", term.float(), done)
            acc.add("reward", reward, torch.ones_like(reward))
            ret, length = ret * ~done, length * ~done
            self.transitions += n
            steps += 1
            t1 = self._sync()
            sim_s += t1 - t
            if steps > self._warmup and self.buffer.filled >= 2:
                for _ in range(self._updates_due()):
                    batch = self.buffer.sample(cfg.batch_size)
                    for k, v in agent.update(batch, self.transitions).items():
                        acc.add(k, v[None], torch.ones(1, device=dev))
                    num_updates += 1
            now = self._sync()
            update_s += now - t1
            self.wall_s = start + now - t0
            if steps % cfg.log_every == 0:
                row = acc.pop()
                if probe is not None:  # how far the policy moved since the last line
                    shift = agent.act(probe) - probe_act
                    row["policy_shift_rms"] = float(shift.square().mean().sqrt())
                probe = obs[:1024].clone()
                probe_act = agent.act(probe)
                self._log({
                    **row, **env.pop_log(), "updates": agent.updates,
                    "transitions_per_s": n * cfg.log_every / (now - last_log),
                    "updates_per_s": num_updates / update_s if update_s else 0.0,
                    "sim_fraction": sim_s / (sim_s + update_s),
                    "lr_scale": cfg.lr_scale(self.transitions),
                })  # fmt: skip
                sim_s = update_s = 0.0
                num_updates, last_log = 0, now
            if now - last_snap >= cfg.snapshot_minutes * 60:
                self.snapshot()
                last_snap = now
            if self._stop or now - last_save >= cfg.checkpoint_minutes * 60:
                self.save()
                last_save = now
            if self._stop:
                self._log({"event": "stopped"})
                return "stopped"
        self.save()
        self.snapshot()
        self._log({"event": "done"})
        return "done"


class _Accumulator:
    """Weighted means kept on the device between log lines."""

    def __init__(self, device: str) -> None:
        self._device = device
        self._sums: dict[str, torch.Tensor] = {}

    def add(self, name: str, value: torch.Tensor, weight: torch.Tensor) -> None:
        """Add the entries of *value* counted by *weight*."""
        s = torch.stack((value.sum().double(), weight.sum().double()))
        self._sums[name] = self._sums[name] + s if name in self._sums else s

    def pop(self) -> dict[str, float | None]:
        """The means since the last call (``None`` without entries)."""
        names = list(self._sums)
        rows = torch.stack([self._sums[k] for k in names]).tolist() if names else []
        self._sums = {}
        return {k: (s / w if w else None) for k, (s, w) in zip(names, rows)}
