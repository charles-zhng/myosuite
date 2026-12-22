# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab twin of ``myoFullBodyDirectionalV2-v0``
(``myosuite.envs.myo.tasks.mimic.directional.env.DirectionalEnv``).

Preset, overrides, model (and its ``body`` config), control step and muscle-command
features are read from the CPU registration (``EnvConfig.task_kwargs``). The body, scene,
physics options, Warp buffers, elastic-muscle callbacks, action and effort penalties are
those of the tracking twin (:mod:`..mimic_tracking.env_cfg`); the ``policy`` group uses
its body-state terms, followed by the ``command`` group.
"""

from __future__ import annotations

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from myosuite.envs.myo.backends.mjlab.tasks import cpu_reference as ref
from myosuite.envs.myo.backends.mjlab.tasks import mdp as base_mdp
from myosuite.envs.myo.backends.mjlab.tasks.leg.directional_mdp import heading_cmd
from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking import mdp as track_mdp
from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking.env_cfg import (
    ENTITY,
    body_events,
    body_scene_cfg,
    body_sim_cfg,
    body_viewer_cfg,
    effort_rewards,
)
from myosuite.envs.myo.tasks.mimic.directional.config import resolve_task
from myosuite.envs.myo.tasks.mimic.directional.env import standing_qpos
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    compiled_scene,
    model_cfg,
    resolve_model,
)

from . import mdp

COMMAND = "velocity"


def make_directional_env_cfg(env_id: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """mjlab twin of the CPU registration of *env_id*.

    Args:
        env_id: CPU env id (also the mjlab task id).
        play: One env, otherwise identical.

    Returns:
        The env config.
    """
    cpu = ref.cpu_task_spec(env_id)
    kw = cpu.kwargs
    task = resolve_task(kw.get("preset", "fullbody_v2"), kw.get("overrides"))
    model = model_cfg(resolve_model(kw.get("model", V2_MODEL), kw.get("body")))
    cpu_model = compiled_scene(model.name, task.self_collisions)
    stand = standing_qpos(model.name, task.self_collisions)
    fall_height = task.failure.height_ratio * float(stand[2])
    cmd = {"command_name": COMMAND}
    body = {**cmd, "entity_name": ENTITY}
    heading = {**body, "fall_height": fall_height}

    observations = {
        "policy": ObservationGroupCfg(
            terms={
                n: ObservationTermCfg(
                    func=track_mdp.track_obs, params={**cmd, "name": n}
                )
                for n in task.policy
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "command": ObservationGroupCfg(
            terms={"command": ObservationTermCfg(func=heading_cmd, params=dict(cmd))},
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }
    rc = task.reward
    rewards = {  # mjlab multiplies the weights by the step dt
        "velocity": RewardTermCfg(
            func=mdp.velocity_tracking, weight=rc.velocity / rc.ref_dt, params=cmd
        ),
        **effort_rewards(task.effort, rc.ref_dt, COMMAND),
    }
    if rc.upright > 0:
        rewards["upright"] = RewardTermCfg(
            func=mdp.upright, weight=rc.upright / rc.ref_dt, params=body
        )
    if rc.alive > 0:
        rewards["alive"] = RewardTermCfg(
            func=mdp.alive, weight=rc.alive / rc.ref_dt, params={}
        )
    if rc.limit_torque > 0:
        rewards["limit_torque"] = RewardTermCfg(
            func=mdp.limit_torque, weight=-rc.limit_torque / rc.ref_dt, params=cmd
        )
    terminations = {
        base_mdp.SYNC_TERM: TerminationTermCfg(func=base_mdp.sync_forward),
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "fallen": TerminationTermCfg(
            func=mdp.fallen,
            params={
                **heading,
                "min_upright": task.failure.min_upright,
                "min_facing": task.failure.min_facing,
            },
        ),
    }
    metrics = {
        "on_target": MetricsTermCfg(func=mdp.on_target, params=heading, reduce="mean")
    }
    # excitations clipped to [0, 1], as DirectionalEnv.step
    action = ref.action_cfg(cpu, ENTITY, action_range=(0.0, 1.0), muscle_sigmoid=False)
    if task.motor_noise.enabled:
        if action.motor_noise.enabled:
            raise ValueError(
                "motor noise from both the task (motor_noise) and a MotorNoiseWrapper"
            )
        action = dataclasses.replace(action, motor_noise=task.motor_noise)
    return ManagerBasedRlEnvCfg(
        scene=body_scene_cfg(
            model, task.self_collisions, cpu, num_envs=1 if play else 1024
        ),
        observations=observations,
        actions={"muscles": action},
        commands={
            COMMAND: mdp.VelocityCommandCfg(
                task=task,
                model=model.name,
                stand_qpos=tuple(float(q) for q in stand),
                entity_name=ENTITY,
            )
        },
        events=body_events(cpu_model),
        rewards=rewards,
        terminations=terminations,
        metrics=metrics,
        viewer=body_viewer_cfg(model),
        sim=body_sim_cfg(model, cpu_model),
        decimation=cpu.frame_skip,
        episode_length_s=task.episode_length_s,
    )
