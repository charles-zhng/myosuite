# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Command and terms of the ``myoFullBodyDirectionalV2-v0`` twin.

The command holds each env's commanded heading and speed, writes the reset pose and
shares the body state of a step with the terms. Its ``obs_state()`` / ``transition()``
match :class:`~..mimic_tracking.commands.MotionCommand`'s, so the tracking task's
``track_obs`` and ``muscle_effort`` terms run on it unchanged. Rewards and the fall rule
call the CPU env's pure terms (``base_reward``, ``locomotion``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import torch
import warp as wp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from myosuite.envs.myo.backends.mjlab.mjlab_env_base import (
    MjlabEntityAccessor,
    normalize_mjlab_env_ids,
)
from myosuite.envs.myo.backends.mjlab.tasks.mdp import write_cpu_state
from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking.commands import (
    EntityTrackState,
)
from myosuite.envs.myo.tasks.mimic.directional.config import DirectionalTaskCfg
from myosuite.envs.myo.tasks.mimic.directional.env import angle_shares, start_poses
from myosuite.physics.quat import get_quat_ops, quat_yaw, yaw_quat
from myosuite.terms import mimic_track as mt
from myosuite.terms.base_reward import (
    heading_reward,
    root_uprightness,
    upright_posture_reward,
)
from myosuite.terms.locomotion import (
    banded_tracking,
    com_velocity,
    facing,
    joint_limit_torque,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class VelocityCommand(CommandTerm):
    """Per-env commanded heading and speed, the reset pose and the shared body state."""

    cfg: VelocityCommandCfg

    def __init__(self, cfg: VelocityCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.body_state = EntityTrackState(
            env, cfg.entity_name, cfg.model, cfg.touch_sensor_name
        )
        dev, n = self.device, self.num_envs
        c = cfg.task.command
        self.heading = torch.zeros(n, device=dev)
        self.speed = torch.full((n,), float(c.speed_range[0]), device=dev)
        r = cfg.task.reset
        poses = start_poses(
            cfg.model, r.pose_noise, r.num_poses, cfg.task.self_collisions
        )
        self._poses = torch.tensor(poses, dtype=torch.float32, device=dev)
        self.rest_yaw = float(quat_yaw(torch, torch.tensor(cfg.stand_qpos[3:7])))
        self.robot = self.body_state.robot
        mj = env.sim.mj_model
        ids = self.robot.indexing.body_ids.cpu().numpy()
        self._mass = torch.tensor(mj.body_mass[ids], dtype=torch.float32, device=dev)
        shares = angle_shares(self.body_state.info.m)
        prefix = f"{cfg.entity_name}/"
        names = [mj.joint(j).name.removeprefix(prefix) for j in range(mj.njnt)]
        self._share = torch.tensor([shares.get(n, 0.0) for n in names], device=dev)
        self._nv = int(self.body_state.info.m.nv)
        self._resample_steps = c.resample_steps(env.step_dt)
        self._cache: dict[str, tuple[int, Any]] = {}

    @property
    def command(self) -> torch.Tensor:
        """The commanded planar velocity ``speed * [cos h, sin h]``, ``(N, 2)``."""
        h = self.heading
        return self.speed[:, None] * torch.stack((h.cos(), h.sin()), -1)

    @property
    def task(self) -> DirectionalTaskCfg:
        """The task config."""
        return self.cfg.task

    def _draw(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        c, dev = self.task.command, self.device
        h0, h1 = c.heading_range
        s0, s1 = c.speed_range
        h = h0 + (h1 - h0) * torch.rand(n, device=dev)
        return h, s0 + (s1 - s0) * torch.rand(n, device=dev)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.heading[env_ids], self.speed[env_ids] = self._draw(len(env_ids))

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is not None or not self._resample_steps:
            return
        # every resample_steps control steps of an episode, as the CPU env
        t = self._env.episode_length_buf
        due = (t > 0) & (t % self._resample_steps == 0)
        h, s = self._draw(self.num_envs)
        self.heading = torch.where(due, h, self.heading)
        self.speed = torch.where(due, s, self.speed)

    def _update_metrics(self) -> None:
        pass

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        """Draw the command of *env_ids* and stand them up facing it."""
        ids = normalize_mjlab_env_ids(self._env, env_ids)
        extras = super().reset(ids)
        if ids.numel() > 0:
            self._write_reset_state(ids)
        self._cache.clear()
        return extras

    def _write_reset_state(self, ids: torch.Tensor) -> None:
        r, n = self.task.reset, len(ids)
        noise = r.yaw_noise * (2.0 * torch.rand(n, device=self.device) - 1.0)
        q = self._poses[torch.randint(len(self._poses), (n,), device=self.device)]
        q[:, 3:7] = get_quat_ops(torch).mul_quat(
            yaw_quat(torch, self.heading[ids] + noise), q[:, 3:7]
        )
        qd = torch.zeros(n, self._nv, device=self.device)
        lo, hi = r.initial_speed
        share = lo + (hi - lo) * torch.rand(n, 1, device=self.device)
        qd[:, :2] = share * self.command[ids]
        write_cpu_state(self._env, self.cfg.entity_name, ids, q, qd)
        # accepted: no entity.data API for muscle activation
        self._env.sim.data.act[ids[:, None], self.body_state.act_adr] = (
            r.init_activation
        )

    def _cached(self, key: str, build: Callable[[], Any]) -> Any:
        step = self._env.common_step_counter
        hit = self._cache.get(key)
        if hit is None or hit[0] != step:
            hit = (step, build())
            self._cache[key] = hit
        return hit[1]

    def _pair(self) -> tuple[mt.TrackState, mt.TrackFeatures]:
        s = self.body_state()
        return s, mt.features(torch, s)

    def obs_state(self) -> tuple[mt.TrackState, mt.TrackFeatures]:
        """The current state and its features (shared by the observation terms)."""
        return self._cached("obs", self._pair)

    def transition(self) -> tuple[mt.TrackState, mt.TrackFeatures]:
        """The post-step state (shared by rewards and terminations; needs sync_forward)."""
        return self._cached("transition", self._pair)

    def planar_velocity(self) -> torch.Tensor:
        """CPU ``planar_velocity``: the velocity the reward scores, ``(N, 2)``."""
        d = self.robot.data
        if self.task.reward.speed_of == "root":
            return d.root_link_lin_vel_w[:, :2]
        return com_velocity(torch, self._mass, d.body_com_lin_vel_w)[:, :2]

    def limit_torque(self) -> torch.Tensor:
        """CPU ``limit_torque``: the summed joint-limit torque in N m, ``(N,)``."""
        # accepted: no entity.data API for the constraint rows
        d = self._env.sim.wp_data
        kind = wp.to_torch(d.efc.type)
        rows = torch.arange(kind.shape[1], device=self.device)
        return joint_limit_torque(
            torch,
            kind,
            wp.to_torch(d.efc.id).long(),
            wp.to_torch(d.efc.force),
            rows < wp.to_torch(d.nefc)[:, None],
            int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
            self._share,
        )


@dataclass(kw_only=True)
class VelocityCommandCfg(CommandTermCfg):
    """Config of :class:`VelocityCommand`.

    Attributes:
        task: The task config.
        model: Body model name.
        stand_qpos: CPU-layout standing pose (free root first).
        entity_name: Scene entity of the body.
        touch_sensor_name: Contact sensor of the feet.
    """

    task: DirectionalTaskCfg
    model: str
    stand_qpos: tuple[float, ...]
    entity_name: str = "robot"
    touch_sensor_name: str = "foot_touch"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: ManagerBasedRlEnv) -> VelocityCommand:
        return VelocityCommand(self, env)


def _cmd(env: ManagerBasedRlEnv, command_name: str) -> VelocityCommand:
    return env.command_manager.get_term(command_name)


def _heading(
    env: ManagerBasedRlEnv, command_name: str, entity_name: str, fall_height: float
) -> dict[str, Any]:
    return heading_reward(
        MjlabEntityAccessor(env, entity_name),
        {"heading_dir": _cmd(env, command_name).command},
        target_speed=1.0,
        fall_height=fall_height,
        fall_penalty=0.0,
    )


def velocity_tracking(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """CPU ``r_velocity``: the banded kernel of the planar velocity error."""
    c = _cmd(env, command_name)
    tolerance = c.task.reward.speed_tolerance
    return banded_tracking(torch, c.planar_velocity(), c.command, tolerance)


def alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 at every step."""
    return torch.ones(env.num_envs, device=env.device)


def limit_torque(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """CPU ``limit_torque``: the summed joint-limit torque in N m."""
    return _cmd(env, command_name).limit_torque()


def _uprightness(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    return root_uprightness(torch, _cmd(env, command_name).transition()[0].root_quat)


def upright(
    env: ManagerBasedRlEnv, command_name: str, entity_name: str
) -> torch.Tensor:
    """CPU ``r_upright``: the root's upright score."""
    return upright_posture_reward(
        MjlabEntityAccessor(env, entity_name),
        {"upright_posture": _uprightness(env, command_name)},
        upright_posture_threshold=0.0,
    )["dense"]


def fallen(
    env: ManagerBasedRlEnv,
    command_name: str,
    entity_name: str,
    fall_height: float,
    min_upright: float,
    min_facing: float,
) -> torch.Tensor:
    """CPU ``done``: the root below the fall height, tilted past ``min_upright`` or
    turned past ``min_facing`` off the commanded heading."""
    c = _cmd(env, command_name)
    low = _heading(env, command_name, entity_name, fall_height)["done"]
    tilted = _uprightness(env, command_name) < min_upright
    front = facing(torch, c.transition()[0].root_quat, c.rest_yaw, c.heading)
    return low | tilted | (front < min_facing)


def on_target(
    env: ManagerBasedRlEnv, command_name: str, entity_name: str, fall_height: float
) -> torch.Tensor:
    """CPU ``solved`` before the tilt check: within 0.5 m/s of the command, not fallen."""
    return _heading(env, command_name, entity_name, fall_height)["solved"].float()
