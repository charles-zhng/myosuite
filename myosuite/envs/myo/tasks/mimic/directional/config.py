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
from typing import Any

from myosuite.envs.myo.tasks.mimic.tracking.config import (
    FULLBODY_V2,
    EffortCfg,
    ObsCfg,
    apply_overrides,
)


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
        velocity: Weight of ``exp(-|v_cmd - v_root|^2)`` (planar root velocity,
            ``base_reward.heading_reward``).
        upright: Weight of the root's upright score (``base_reward.root_uprightness``).
        ref_dt: Control step the weights are set for.
    """

    velocity: float = 0.1
    upright: float = 0.02
    ref_dt: float = 0.01

    def step_weights(self, ctrl_dt: float) -> dict[str, float]:
        """Per-step weight of each term at *ctrl_dt*."""
        k = ctrl_dt / self.ref_dt
        return {"velocity": self.velocity * k, "upright": self.upright * k}


@dataclass(frozen=True)
class FailureCfg:
    """The fall rule (a terminal state).

    Attributes:
        height_ratio: Root height below this share of its standing height.
        min_upright: Upright score (``cos`` of the root tilt) below this.
    """

    height_ratio: float = 0.6
    min_upright: float = 0.5


@dataclass(frozen=True)
class ResetCfg:
    """Episode starts: the standing default pose, facing the command.

    Attributes:
        yaw_noise: Root yaw ``U(-yaw_noise, yaw_noise)`` (rad) off the commanded heading.
        init_activation: Muscle activation at reset.
    """

    yaw_noise: float = 0.3
    init_activation: float = 0.0


@dataclass(frozen=True)
class DirectionalTaskCfg:
    """The MDP of ``myoFullBodyDirectionalV2-v0`` apart from the control step and body.

    Attributes:
        command: Commanded velocity.
        reward: Dense reward.
        effort: Muscle-effort and co-contraction penalties (``myoMimic-v0``'s).
        failure: Fall rule.
        reset: Episode starts.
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

PRESETS: dict[str, DirectionalTaskCfg] = {"fullbody_v2": FULLBODY_V2_DIRECTIONAL}
DEFAULT_PRESET = "fullbody_v2"


def resolve_task(
    preset: str | DirectionalTaskCfg = DEFAULT_PRESET,
    overrides: Mapping[str, Any] | None = None,
) -> DirectionalTaskCfg:
    """The task config of a preset with dotted-key overrides.

    Raises:
        KeyError: For an unknown preset or field.
    """
    if isinstance(preset, DirectionalTaskCfg):
        cfg = preset
    elif preset in PRESETS:
        cfg = PRESETS[preset]
    else:
        raise KeyError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    return apply_overrides(cfg, overrides)
