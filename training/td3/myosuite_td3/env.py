# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A registered MyoSuite task on mjlab as the runner's vectorised env."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


class MjlabEnv:
    """The mjlab twin of *env_id* with one flat observation and actions in [-1, 1].

    Observations are the actor's groups of the task's registered runner config, in order.
    Actions map linearly to ``action_range`` before the task's own action map. An env
    with a non-finite observation or reward is reset, its step scored 0 and terminal, and
    counted. Buffer overflow flags of MuJoCo Warp are read after every physics step,
    before resets clear them.

    Args:
        env_id: Registered env id.
        num_envs: Parallel envs.
        device: Torch device.
        task_kwargs: ``EnvConfig.task_kwargs``.
        ctrl_dt: Control step in s (``None``: the registered one).
        action_range: Env action at -1 and +1.
        seed: Env seed.
    """

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        device: str,
        task_kwargs: Mapping[str, Any] | None = None,
        ctrl_dt: float | None = None,
        action_range: tuple[float, float] = (0.0, 1.0),
        seed: int = 0,
    ) -> None:
        import warp as wp  # noqa: PLC0415
        from mjlab.tasks.registry import load_rl_cfg  # noqa: PLC0415

        from myosuite import make_env  # noqa: PLC0415
        from myosuite.core.config import EnvConfig  # noqa: PLC0415

        cfg = EnvConfig(
            env_id,
            backend="mjlab",
            num_envs=num_envs,
            task_kwargs=dict(task_kwargs or {}),
            ctrl_dt=ctrl_dt,
        )
        self.env = make_env(cfg, device=device, seed=seed)
        self._u = self.env.unwrapped
        self.groups = tuple(load_rl_cfg(env_id).obs_groups["actor"])
        self.num_envs, self.device = num_envs, device
        self.num_actions = int(self._u.action_manager.total_action_dim)
        dims = self._u.observation_manager.group_obs_dim
        self.num_obs = sum(int(dims[g][0]) for g in self.groups)
        self._low, high = action_range
        self._half = (high - self._low) / 2
        self.meta = {
            "env_id": env_id,
            "groups": list(self.groups),
            "action_range": list(action_range),
            "step_dt": float(self._u.step_dt),
        }
        sim = self._u.sim
        sim.wp_model.opt.warn_overflow = 0
        sim.create_graph()
        d = sim.wp_data
        self._live = [wp.to_torch(x) for x in (d.overflow, d.nefc, d.nacon)]
        self._peak = [torch.zeros_like(x) for x in self._live]
        self._nonfinite = torch.zeros((), device=device)
        self._logs: dict[str, list[float]] = {}
        step = sim.step

        def monitored(*a: Any, **kw: Any) -> Any:
            out = step(*a, **kw)
            self._peak[0] |= self._live[0]
            for peak, live in zip(self._peak[1:], self._live[1:]):
                torch.maximum(peak, live, out=peak)
            return out

        sim.step = monitored

    def _flat(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.groups], -1)

    def reset(self) -> torch.Tensor:
        """Observations of new episodes in every env."""
        return self._flat(self.env.reset()[0])

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """See :class:`~.runner.VecEnv`."""
        excitation = self._low + (action + 1.0) * self._half
        raw, reward, term, trunc, extras = self.env.step(excitation)
        obs = self._flat(raw)
        bad = ~(torch.isfinite(obs).all(-1) & torch.isfinite(reward))
        if bad.any():
            self._nonfinite += bad.sum()
            obs = self._flat(self.env.reset(env_ids=bad.nonzero()[:, 0])[0])
            reward = torch.where(bad, torch.zeros_like(reward), reward)
            term, trunc = term | bad, trunc & ~bad
        for k, v in extras.get("log", {}).items():
            self._logs.setdefault(k, []).append(float(v))
        return obs, reward, term, trunc

    def pop_log(self) -> dict[str, float]:
        """Means of the task's episode logs, and the physics monitors, since the last call."""
        import mujoco_warp as mjwarp  # noqa: PLC0415

        out = {k: sum(v) / len(v) for k, v in self._logs.items()}
        flags = self._peak[0]
        for t in mjwarp.OverflowType:
            if int(t) and bool((flags & int(t)).any()):
                out[f"overflow_{t.name}"] = int(((flags & int(t)) != 0).sum())
        out["nefc_max"] = int(self._peak[1].max())
        out["nacon_max"] = int(self._peak[2].max())
        out["nonfinite_resets"] = int(self._nonfinite)
        for x in (*self._peak, self._nonfinite):
            x.zero_()
        self._logs = {}
        if str(self.device).startswith("cuda"):
            free, total = torch.cuda.mem_get_info()
            out["gpu_used_gb"] = (total - free) / 1e9
        return out

    def close(self) -> None:
        """Close the env."""
        self.env.close()
