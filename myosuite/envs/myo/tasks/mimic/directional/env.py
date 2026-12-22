# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""CPU half of ``myoFullBodyDirectionalV2-v0``: walk at a commanded planar velocity."""

from __future__ import annotations

import copy
import functools
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.utils import EzPickle

from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv
from myosuite.envs.muscle_stages import (
    CtrlStageHost,
    noise_reset_stage,
    noise_stage,
)
from myosuite.envs.myo.tasks.mimic.tracking.env import (
    body_indices,
    effort_metabolic_index,
    effort_metrics,
    effort_moment_index,
    policy_dims,
    read_track_state,
)
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    GROUND_BODY,
    V2_MODEL,
    ModelInfo,
    compiled_scene,
    model_cfg,
    resolve_model,
)
from myosuite.physics.elastic_muscle import elastic_actuator_mask
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.physics.quat import get_quat_ops, quat_yaw, yaw_quat
from myosuite.terms import mimic_track as mt
from myosuite.terms.base_obs import heading_cmd_obs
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

from .config import DEFAULT_PRESET, DirectionalTaskCfg, resolve_task

COMMAND_DIM = 2


@functools.lru_cache(maxsize=8)
def standing_qpos(name: str, self_collisions: bool = True) -> np.ndarray:
    """The default pose (``qpos0`` on the joint couplings) with the feet on the ground.

    The root is moved vertically so that the lowest body geom that collides with the
    ground touches it (``mj_geomDistance`` of the posed geoms).

    Args:
        name: Model name (:func:`~..tracking.models.resolve_model`).
        self_collisions: Scene variant.

    Returns:
        ``qpos`` (read-only), free root first.
    """
    m = compiled_scene(name, self_collisions)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    project_joint_couplings(JointCouplings.from_model(m), d.qpos)
    qpos = _set_on_ground(m, d, ModelInfo(m), name)
    qpos.setflags(write=False)
    return qpos


def _set_on_ground(
    m: mujoco.MjModel, d: mujoco.MjData, info: ModelInfo, name: str
) -> np.ndarray:
    """``d.qpos`` with the root moved vertically until the feet touch the ground."""
    mujoco.mj_kinematics(m, d)
    ground = m.geom(GROUND_BODY).id
    gap = np.inf
    for g in range(m.ngeom):
        hits = (m.geom_contype[g] & m.geom_conaffinity[ground]) or (
            m.geom_contype[ground] & m.geom_conaffinity[g]
        )
        if g == ground or not hits or m.body_rootid[m.geom_bodyid[g]] != info.root_id:
            continue
        gap = min(gap, mujoco.mj_geomDistance(m, d, ground, g, 10.0, None))
    if not np.isfinite(gap):
        raise ValueError(f"{name} has no geom that collides with the ground")
    qpos = d.qpos.copy()
    qpos[info.root_qadr + 2] -= gap
    return qpos


@functools.lru_cache(maxsize=8)
def start_poses(
    name: str, noise: float, count: int, self_collisions: bool = True
) -> np.ndarray:
    """Starting poses ``(K, nq)``: :func:`standing_qpos` with Gaussian joint noise.

    Every anatomical angle gets ``N(0, noise)`` rad (the spine's per region and axis,
    :func:`angle_shares`), clipped to the joint ranges; the coupled joints follow and the
    feet are set on the ground. The draw is fixed, so both backends sample the same
    poses. Without noise the standing pose is the only one.

    Args:
        name: Model name (:func:`~..tracking.models.resolve_model`).
        noise: SD in rad.
        count: Poses drawn.
        self_collisions: Scene variant.
    """
    stand = standing_qpos(name, self_collisions)
    if noise <= 0:
        return stand[None]
    m = compiled_scene(name, self_collisions)
    d, info = mujoco.MjData(m), ModelInfo(m)
    hinge = m.jnt_type[info.indep_ids] == mujoco.mjtJoint.mjJNT_HINGE
    adr, lo, hi = info.indep_qadr[hinge], info.q_lo[hinge], info.q_hi[hinge]
    shares = angle_shares(m)
    sd = noise * np.array([shares[n] for n, h in zip(info.indep_names, hinge) if h])
    rng = np.random.default_rng(0)
    poses = np.empty((count, m.nq))
    for k in range(count):
        d.qpos[:] = stand
        d.qpos[adr] = np.clip(stand[adr] + sd * rng.normal(size=len(adr)), lo, hi)
        project_joint_couplings(info.couplings, d.qpos)
        poses[k] = _set_on_ground(m, d, info, name)
    poses.setflags(write=False)
    return poses


def angle_shares(m: mujoco.MjModel) -> dict[str, float]:
    """Hinge name -> change of its angle per unit of the anatomical angle it belongs to.

    One coordinate drives the coupled levels of the lumbar spine and one those of the
    thoracic spine, about each axis; the anatomical angle is the region's total rotation,
    the sum over its levels. A torque ``tau`` on level ``j`` is then a moment
    ``share_j * tau`` on the total angle (virtual work). Every other hinge is an
    anatomical angle of its own (share 1).

    Raises:
        ValueError: If a region's levels are coupled nonlinearly.
    """
    from myosuite.core.fullbody_v2 import anatomy_spine, thoracic_spine  # noqa: PLC0415

    names = {m.joint(j).name: j for j in range(m.njnt)}
    out = {
        n: 1.0 for n, j in names.items() if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    }
    coupled = ModelInfo(m).coupled
    for region in (anatomy_spine, thoracic_spine):
        for axis in ("FE", "LB", "AR"):
            slopes: dict[int, dict[str, float]] = {}
            for name in region.level_joints(axis):
                if name not in names:
                    continue
                driver, coef = coupled.get(names[name], (names[name], (0.0, 1.0)))
                if driver is None:
                    continue
                if np.any(coef[2:]):
                    raise ValueError(f"{name} is not a linear function of its driver")
                slopes.setdefault(driver, {})[name] = float(coef[1])
            for levels in slopes.values():
                total = sum(levels.values())
                out.update({n: s / total for n, s in levels.items()})
    return out


class DirectionalEnv(CtrlStageHost, MyoGymnasiumEnv, EzPickle):
    """Walk a full-body muscle model at a commanded planar velocity (no reference clip).

    Args:
        frame_skip: Physics steps per control step (``EnvConfig.ctrl_dt``).
        preset: Task preset (:data:`~.config.PRESETS`).
        overrides: Dotted-key overrides of the preset (``{"command.resample_s": 5.0}``).
        model: Body model (``EnvConfig.model``; the ``myofullbody_v2`` family by default).
        body: ``FullbodyV2SpecConfig`` of a ``myofullbody_v2`` body (``None``: the
            model's own).
        render_mode: Standard render mode.
        seed: Seed of ``np_random``.

    Actions are muscle excitations, clipped to [0, 1]. The observation is the ``policy``
    body-state terms (those of ``myoMimic-v0``) followed by the ``command``: the
    commanded planar velocity in the world frame (``speed * [cos h, sin h]``). The
    command is drawn at reset (and every ``command.resample_s``); the episode starts in
    the standing default pose (:func:`start_poses`) facing the command. An episode ends at a fall
    (``terminated``) or at the time limit (``truncated``).
    """

    def __init__(
        self,
        frame_skip: int = 5,
        preset: str | DirectionalTaskCfg = DEFAULT_PRESET,
        overrides: Mapping[str, Any] | None = None,
        model: str = V2_MODEL,
        body: Any = None,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.task = resolve_task(preset, overrides)
        self.model_name = resolve_model(model, body)
        self._model_cfg = model_cfg(self.model_name)
        super().__init__(frame_skip=int(frame_skip), render_mode=render_mode)
        EzPickle.__init__(
            self,
            frame_skip=frame_skip,
            preset=preset,
            overrides=overrides,
            model=model,
            body=body,
            render_mode=render_mode,
            seed=seed,
        )
        self.seed(seed)
        self.model = copy.deepcopy(
            compiled_scene(self.model_name, self.task.self_collisions)
        )
        self.data = mujoco.MjData(self.model)
        self._ctrl_dt = float(self.model.opt.timestep) * self.frame_skip
        self.metadata = {
            **self.metadata,
            "render_fps": max(1, round(1 / self._ctrl_dt)),
        }
        m = self.model
        self.info = ModelInfo(m)
        self._muscle_act_ind = (
            m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        ) | elastic_actuator_mask(m)
        self._tracked, self._tracked_root, self._touch_adr = body_indices(
            m, self._model_cfg
        )
        self.stand_qpos = standing_qpos(self.model_name, self.task.self_collisions)
        self._poses = start_poses(
            self.model_name,
            self.task.reset.pose_noise,
            self.task.reset.num_poses,
            self.task.self_collisions,
        )
        a = self.info.root_qadr + 3
        self._rest_yaw = float(quat_yaw(np, self.stand_qpos[a : a + 4]))
        self._bodies = np.flatnonzero(m.body_rootid == self.info.root_id)
        shares = angle_shares(m)
        self._share = np.array(
            [shares.get(m.joint(j).name, 0.0) for j in range(m.njnt)]
        )
        motor = self.task.motor_noise
        if motor.enabled:
            self.add_ctrl_stage(
                "noise", noise_stage(lambda: motor), noise_reset_stage(lambda: motor)
            )
        self.fall_height = self.task.failure.height_ratio * float(
            self.stand_qpos[self.info.root_qadr + 2]
        )
        self._step_weights = self.task.reward.step_weights(self._ctrl_dt)
        self._effort_weights = self.task.effort.step_weights(
            self._ctrl_dt, self.task.reward.ref_dt
        )
        self._moment_index = effort_moment_index(m, self.task.effort)
        self._metabolic_index = effort_metabolic_index(m, self.task.effort)
        self._resample_steps = self.task.command.resample_steps(self._ctrl_dt)
        self.obs_dims = {
            **policy_dims(
                self.task.policy, self.info, len(self._tracked), len(self._touch_adr)
            ),
            "command": COMMAND_DIM,
        }
        self.obs_groups = {"policy": tuple(self.task.policy), "command": ("command",)}
        self.obs_keys = [*self.task.policy, "command"]
        self.action_space = gym.spaces.Box(0.0, 1.0, (m.nu,), dtype=np.float32)
        self.observation_space = self._unbounded_obs_space(sum(self.obs_dims.values()))
        self.heading = 0.0
        self.speed = float(self.task.command.speed_range[0])
        self._steps = 0
        self._excitation = np.zeros(m.nu)

    @property
    def command(self) -> np.ndarray:
        """The commanded planar velocity ``speed * [cos h, sin h]`` (world frame)."""
        return self.speed * np.array([np.cos(self.heading), np.sin(self.heading)])

    def track_state(self) -> mt.TrackState:
        """The body state of :mod:`myosuite.terms.mimic_track` (needs fresh derived data)."""
        return read_track_state(
            self.data,
            self.info,
            self._tracked,
            self._tracked_root,
            self._touch_adr,
            self._excitation,
        )

    def planar_velocity(self) -> np.ndarray:
        """The planar velocity in m/s that the reward scores (``reward.speed_of``)."""
        d = self.data
        if self.task.reward.speed_of == "root":
            return d.qvel[self.info.root_dadr : self.info.root_dadr + 2].copy()
        b = self._bodies
        arm = d.xipos[b] - d.subtree_com[self.info.root_id]
        vel = d.cvel[b, 3:] + np.cross(d.cvel[b, :3], arm)
        return com_velocity(np, self.model.body_mass[b], vel)[:2]

    def limit_torque(self) -> float:
        """Summed joint-limit torque of the current state in N m, the spine's as moments
        on its regions' total angles (:func:`angle_shares`)."""
        d = self.data
        return float(
            joint_limit_torque(
                np,
                d.efc_type,
                d.efc_id,
                d.efc_force,
                np.ones(d.nefc, dtype=bool),
                int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
                self._share,
            )
        )

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        s = self.track_state()
        feats = mt.features(np, s)
        obs = {n: mt.observation(np, s, feats, n) for n in self.task.policy}
        obs["command"] = heading_cmd_obs(accessor, heading_dir=self.command)
        return obs

    def get_reward_dict(self, obs_dict: dict[str, np.ndarray]) -> dict[str, Any]:
        """Reward of the post-step state under the current command, and the fall rule."""
        del obs_dict
        acc = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        head = heading_reward(
            acc,
            {"heading_dir": self.command},
            target_speed=1.0,
            fall_height=self.fall_height,
            fall_penalty=0.0,
        )
        root_quat = self.track_state().root_quat
        up = float(root_uprightness(np, root_quat))
        rc, rule = self.task.reward, self.task.failure
        velocity = float(
            banded_tracking(
                np, self.planar_velocity(), self.command, rc.speed_tolerance
            )
        )
        limit = self.limit_torque()
        upright = upright_posture_reward(
            acc, {"upright_posture": up}, upright_posture_threshold=0.0
        )["dense"]
        effort = effort_metrics(
            self.model,
            self.data,
            self._ctrl_dt,
            self.info.act_adr,
            self._effort_weights,
            self._moment_index,
            self._metabolic_index,
        )
        w = self._step_weights
        reward = (
            w["velocity"] * velocity
            + w["upright"] * float(upright)
            + w["alive"]
            - w["limit_torque"] * limit
            - sum(self._effort_weights[n] * v for n, v in effort.items())
        )
        front = float(facing(np, root_quat, self._rest_yaw, self.heading))
        fallen = bool(head["done"]) or up < rule.min_upright or front < rule.min_facing
        return {
            "dense": reward,
            "r_velocity": velocity,
            "r_upright": float(upright),
            "limit_torque": limit,
            **{f"effort_{n}": v for n, v in effort.items()},
            "solved": bool(head["solved"]) and not fallen,
            "done": fallen,
        }

    def _draw_command(self, np_random: np.random.Generator) -> None:
        c = self.task.command
        self.heading = float(np_random.uniform(*c.heading_range))
        self.speed = float(np_random.uniform(*c.speed_range))

    def reset_task(self, np_random: np.random.Generator) -> dict[str, Any]:
        """Draw the command and stand the body up facing it."""
        self._draw_command(np_random)
        r = self.task.reset
        yaw = self.heading + float(np_random.uniform(-r.yaw_noise, r.yaw_noise))
        k = len(self._poses)
        qpos = self._poses[int(np_random.integers(k)) if k > 1 else 0].copy()
        a = self.info.root_qadr + 3
        qpos[a : a + 4] = get_quat_ops(np).mul_quat(yaw_quat(np, yaw), qpos[a : a + 4])
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        if any(r.initial_speed):
            share = float(np_random.uniform(*r.initial_speed))
            v = self.info.root_dadr
            self.data.qvel[v : v + 2] = share * self.command
        self.data.act[self.info.act_adr] = r.init_activation
        self._steps = 0
        self._excitation = np.zeros(self.model.nu)
        self._run_reset_stages()
        return {"heading": self.heading, "speed": self.speed}

    def step(
        self, action: np.ndarray, **kwargs: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Excite the muscles for one control step and score it under the command."""
        del kwargs
        action = np.asarray(action, dtype=float)
        self._excitation = action.copy()
        self.data.ctrl[:] = self._run_ctrl_stages(np.clip(action, 0.0, 1.0))
        self._step_physics()
        self._steps += 1
        rwd = self.get_reward_dict({})
        # a new command after the reward, as the mjlab command update after the rewards
        if self._resample_steps and self._steps % self._resample_steps == 0:
            self._draw_command(self.np_random)
        self._accessor = CpuEnvAccessor(self.model, self.data, self._ctrl_dt)
        obs_dict = self._get_obs_dict(self._accessor)
        obs, reward, terminated, _, info = self._finalize_step(obs_dict, rwd)
        timeout = self._steps * self._ctrl_dt >= self.task.episode_length_s - 1e-9
        info.update(heading=self.heading, speed=self.speed)
        return obs, reward, terminated, timeout and not terminated, info
