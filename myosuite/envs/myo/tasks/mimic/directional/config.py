# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Typed task config of ``myoFullBodyDirectionalV2-v0`` and its presets.

``EnvConfig.task_kwargs`` picks a preset (``preset``) and overrides fields with dotted
keys (``overrides={"command.speed_range": (1.0, 1.0)}``), as for ``myoMimic-v0``. The
control step comes from ``EnvConfig.ctrl_dt``. Pure Python (no simulator import).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from myosuite.envs.myo.tasks.mimic.tracking.config import (
    FULLBODY_V2,
    FULLBODY_V2_ACTIVATION,
    FULLBODY_V2_METABOLIC,
    EffortCfg,
    ObsCfg,
    apply_overrides,
)
from myosuite.terms.base_action import MotorNoiseCfg


@dataclass(frozen=True)
class CommandCfg:
    """The commanded planar velocity, uniform in heading and speed.

    Attributes:
        heading_range: World-frame heading in rad (0: ``+x``, where the default pose
            faces).
        speed_range: Speed in m/s.
        resample_s: Draw a new command every this many seconds of the episode
            (``None``: only at reset).
    """

    heading_range: tuple[float, float] = (-math.pi, math.pi)
    speed_range: tuple[float, float] = (0.8, 1.4)
    resample_s: float | None = None

    def resample_steps(self, ctrl_dt: float) -> int:
        """Control steps between draws (0: only at reset)."""
        if self.resample_s is None:
            return 0
        return max(1, round(self.resample_s / ctrl_dt))


@dataclass(frozen=True)
class RewardCfg:
    """The dense reward, per ``ref_dt`` of motion (a step earns ``ctrl_dt / ref_dt`` times).

    Attributes:
        velocity: Weight of ``exp(-max(|v_cmd - v| - speed_tolerance, 0)^2)``
            (:func:`myosuite.terms.locomotion.banded_tracking`).
        speed_of: The planar velocity ``v``: the root's, or that of the whole body's
            centre of mass.
        speed_tolerance: Speed error in m/s that costs nothing.
        upright: Weight of the root's upright score (``base_reward.root_uprightness``).
        alive: Bonus of every step.
        limit_torque: Penalty per N m of summed joint-limit torque, the spine's as moments
            on the lumbar and thoracic total angles
            (:func:`myosuite.terms.joint_limits.joint_limit_torque`). Not together with
            ``effort.limit_torque``, which charges the same torque as muscle activation.
        ref_dt: Control step the weights are set for.
    """

    velocity: float = 0.1
    speed_of: Literal["root", "com"] = "root"
    speed_tolerance: float = 0.0
    upright: float = 0.02
    alive: float = 0.0
    limit_torque: float = 0.0
    ref_dt: float = 0.01

    def __post_init__(self) -> None:
        for name in ("speed_tolerance", "alive", "limit_torque"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"reward.{name} must be finite and nonnegative")
        if self.speed_of not in ("root", "com"):
            raise ValueError("reward.speed_of must be 'root' or 'com'")

    def step_weights(self, ctrl_dt: float) -> dict[str, float]:
        """Per-step weight of each term at *ctrl_dt* (``limit_torque`` is a penalty)."""
        k = ctrl_dt / self.ref_dt
        names = ("velocity", "upright", "alive", "limit_torque")
        return {n: getattr(self, n) * k for n in names}


@dataclass(frozen=True)
class FailureCfg:
    """The fall rule (a terminal state).

    Attributes:
        height_ratio: Root height below this share of its standing height.
        min_upright: Upright score (``cos`` of the root tilt) below this.
        min_facing: ``cos`` of the root's yaw off the commanded heading below this
            (-1: any direction).
    """

    height_ratio: float = 0.6
    min_upright: float = 0.5
    min_facing: float = -1.0


@dataclass(frozen=True)
class ResetCfg:
    """Episode starts: the standing default pose, facing the command.

    Attributes:
        yaw_noise: Root yaw ``U(-yaw_noise, yaw_noise)`` (rad) off the commanded heading.
        init_activation: Muscle activation at reset.
        pose_noise: SD (rad) of Gaussian noise on every anatomical angle of the standing
            pose, clipped to the joint ranges; the feet are then set on the ground.
        num_poses: Noisy poses drawn once, one of which starts each episode.
        initial_speed: Range of the root's starting velocity as a share of the command.
    """

    yaw_noise: float = 0.3
    init_activation: float = 0.0
    pose_noise: float = 0.0
    num_poses: int = 256
    initial_speed: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class DirectionalTaskCfg:
    """The MDP of ``myoFullBodyDirectionalV2-v0`` apart from the control step and body.

    Attributes:
        command: Commanded velocity.
        reward: Dense reward.
        effort: Muscle-effort and co-contraction penalties (``myoMimic-v0``'s).
        failure: Fall rule.
        reset: Episode starts.
        motor_noise: Noise on the muscle excitations (off by default).
        policy: Body-state observation terms (``myosuite.terms.mimic_track``), in order;
            the ``command`` group follows them.
        episode_length_s: Time limit (a truncation).
        self_collisions: Keep the body's self-contact pairs.
    """

    command: CommandCfg = field(default_factory=CommandCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    effort: EffortCfg = field(default_factory=EffortCfg)
    failure: FailureCfg = field(default_factory=FailureCfg)
    reset: ResetCfg = field(default_factory=ResetCfg)
    motor_noise: MotorNoiseCfg = field(default_factory=MotorNoiseCfg)
    policy: tuple[str, ...] = ObsCfg().policy
    episode_length_s: float = 10.0
    self_collisions: bool = True

    def fingerprint(self) -> str:
        """Stable hash of the config (store it with checkpoints)."""
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


FULLBODY_V2_DIRECTIONAL = DirectionalTaskCfg(effort=FULLBODY_V2.effort)
"""The ``myofullbody_v2`` comparison setting: the tracking task's effort and
co-contraction penalties, and a largest task reward per step (0.12 at ``ref_dt``) close
to the tracking task's (0.121), so the penalties weigh the same in both tasks."""

FULLBODY_V2_MOTION_FREE = DirectionalTaskCfg(
    command=CommandCfg(heading_range=(0.0, 0.0), speed_range=(1.25, 1.25)),
    reward=RewardCfg(
        velocity=0.1,
        speed_of="com",
        speed_tolerance=0.15,
        upright=0.0,
        alive=0.01,
        limit_torque=3e-4,
    ),
    effort=FULLBODY_V2_ACTIVATION.effort,
    failure=FailureCfg(min_facing=0.5),
    reset=ResetCfg(yaw_noise=0.1, pose_noise=0.03, initial_speed=(0.0, 1.0)),
    motor_noise=MotorNoiseCfg.isometric_force_cv(),
)
"""Walking at 1.25 m/s without motion data, to predict gait: no term, start pose or
observation comes from recorded motion, and no term names a joint angle, step, foot height
or symmetry. Meant for ``ctrl_dt=0.02``. Where the values come from:

* velocity, alive and limit-torque weights (0.1, 0.01, 3e-4 per N m): the commanded-velocity
  task in the code published with Wang et al. 2026 (arXiv 2609.11083; ``LocomotionConfig``
  in ``msk_envs/train/hyperparams.py``).
* flat velocity reward near the command: Schumacher et al. 2025 (iScience 28:112203) hold
  it constant above the target speed; here the flat part is a band on both sides. Its
  half-width of 0.15 m/s is an estimate of how much the centre of mass changes speed within
  a step: +-0.10 m/s forward for an inverted pendulum that rises 4 cm at 1.25 m/s and
  recovers two thirds of the energy, +-0.11 m/s sideways for a 4 cm path at 0.9 strides/s.
* effort: the tracking task's ``fullbody_v2_activation`` penalty, unchanged.
* pose noise (SD 0.03 rad): the published code of Wang et al. The start speed is uniform
  between rest and the command.
* motor noise: the size of isometric force variability
  (:meth:`~myosuite.terms.base_action.MotorNoiseCfg.isometric_force_cv`).
* facing within 60 deg of the walking direction (the tilt bound of the fall rule) excludes
  walking sideways or backwards."""

FULLBODY_V2_MOTION_FREE_METABOLIC = dataclasses.replace(
    FULLBODY_V2_MOTION_FREE, effort=FULLBODY_V2_METABOLIC.effort
)
""":data:`FULLBODY_V2_MOTION_FREE` with the tracking task's ``fullbody_v2_metabolic``
effort: metabolic power and a small activation cost."""

PRESETS: dict[str, DirectionalTaskCfg] = {
    "fullbody_v2": FULLBODY_V2_DIRECTIONAL,
    "fullbody_v2_motion_free": FULLBODY_V2_MOTION_FREE,
    "fullbody_v2_motion_free_metabolic": FULLBODY_V2_MOTION_FREE_METABOLIC,
}
DEFAULT_PRESET = "fullbody_v2"


def resolve_task(
    preset: str | DirectionalTaskCfg = DEFAULT_PRESET,
    overrides: Mapping[str, Any] | None = None,
) -> DirectionalTaskCfg:
    """The task config of a preset with dotted-key overrides.

    Raises:
        KeyError: For an unknown preset or field.
        ValueError: If both joint-limit costs are on.
    """
    if isinstance(preset, DirectionalTaskCfg):
        cfg = preset
    elif preset in PRESETS:
        cfg = PRESETS[preset]
    else:
        raise KeyError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = apply_overrides(cfg, overrides)
    if cfg.reward.limit_torque > 0 and cfg.effort.limit_torque > 0:
        raise ValueError(
            "reward.limit_torque and effort.limit_torque charge the same torque: "
            "set one of them to 0"
        )
    return cfg
