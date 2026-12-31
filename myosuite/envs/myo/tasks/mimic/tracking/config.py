# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Typed task config of ``myoMimic-v0`` and its presets.

A preset is a :class:`MimicTaskCfg`; ``EnvConfig.task_kwargs`` picks one (``preset``)
and overrides any field with dotted keys (``overrides``)::

    make_env(EnvConfig(MIMIC_ENV_ID, task_kwargs={"overrides": {"motion.clips": "walk.npz"}}))

The control step is not part of the task: it comes from ``EnvConfig.ctrl_dt``. Pure
Python (no simulator import), so checkpoints and methods can read it anywhere.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from myosuite.biomechanics.metabolics import EnergyModelCfg
from myosuite.terms.base_action import MotorNoiseCfg

ResetMode = Literal["uniform", "return", "start"]


@dataclass(frozen=True)
class MotionCfg:
    """Reference motion.

    Attributes:
        clips: A clip (``.npz``), a directory, a ``.txt`` list, or ``"kit_train"``
            (the default: MuscleMimic's 972 KIT training motions, the clips its
            released checkpoints were trained on).
        root: Directory the paths of a list start from (default for the KIT names:
            ``$MYOSUITE_KIT_ROOT``, the local retarget cache or the download, see
            :func:`~myosuite.envs.myo.tasks.mimic.tracking.kit_root`; else the
            list's own directory).
        bin_s: Length of the reset bins in seconds.
        workers: Threads preprocessing clips (one by default; benchmark your clips).
        cache_dir: Optional directory for validated, persistent NumPy motion data.
    """

    clips: str = "kit_train"
    root: str = ""
    bin_s: float = 1.0
    workers: int = 1
    cache_dir: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.workers, bool)
            or not isinstance(self.workers, int)
            or self.workers < 1
        ):
            raise ValueError("motion.workers must be a positive integer")


@dataclass(frozen=True)
class ObsCfg:
    """Observation groups.

    Attributes:
        policy: Body-state terms (:data:`myosuite.terms.mimic_track.OBSERVATIONS`), in order.
        goal_frames: Reference frames in the goal, the current one included.
        goal_spacing_s: Time between them.
    """

    policy: tuple[str, ...] = (
        "root_pos", "joint_pos", "root_vel", "joint_vel", "muscle_excitation",
        "muscle_activation", "touch", "site_rpos", "site_rangles", "site_rvel",
    )  # fmt: skip
    goal_frames: int = 5
    goal_spacing_s: float = 0.2


@dataclass(frozen=True)
class RewardTermCfg:
    """One MimicReward component: ``weight * exp(-kernel * mse)``."""

    name: str
    weight: float
    kernel: float


@dataclass(frozen=True)
class RewardCfg:
    """The proposed dense reward (methods may replace it).

    A step earns ``scale * (ctrl_dt / ref_dt) * sum_k weight_k * c_k``: the weights
    are per ``ref_dt`` of motion, so the return per second does not depend on the
    control step.

    Attributes:
        terms: The components.
        scale: Overall factor (MuscleMimic's full-body weights x 0.1).
        ref_dt: Control step the weights are set for.
    """

    terms: tuple[RewardTermCfg, ...] = (
        RewardTermCfg("qpos", 0.1, 10.0),
        RewardTermCfg("qvel", 0.1, 2.0),
        RewardTermCfg("root_pos", 0.1, 10.0),
        RewardTermCfg("root_vel", 0.1, 10.0),
        RewardTermCfg("rpos", 0.6, 100.0),
        RewardTermCfg("rquat", 0.01, 10.0),
        RewardTermCfg("rvel_rot", 0.1, 0.1),
        RewardTermCfg("rvel_lin", 0.1, 0.1),
    )
    scale: float = 0.1
    ref_dt: float = 0.01

    def step_weights(self, ctrl_dt: float) -> dict[str, float]:
        """Per-step weight of each component at *ctrl_dt*."""
        return {
            t.name: t.weight * self.scale * ctrl_dt / self.ref_dt for t in self.terms
        }


@dataclass(frozen=True)
class EffortCfg:
    """Muscle-effort and co-contraction penalties, added to the proposed reward.

    Like :class:`RewardCfg`'s weights they are per ``RewardCfg.ref_dt`` of motion: a
    step costs ``(ctrl_dt / ref_dt) * (activation * mean_m a_m^2 + wasted_torque * W
    + metabolic * P + limit_torque * sum_j p_j |M_j|)`` with ``W`` the wasted muscle
    torque per body mass (N·m/kg, :mod:`myosuite.terms.cocontraction`), ``P`` the
    muscles' Umberger (2010) metabolic power per body mass (W/kg,
    :mod:`myosuite.terms.metabolic_effort`), ``M_j`` the moments of the joint limits and
    ``p_j`` their price as mean squared activation
    (:func:`myosuite.terms.joint_limits.activation_prices`). Zero weights leave the
    reward unchanged.

    Attributes:
        activation: Weight of the mean squared muscle activation.
        wasted_torque: Weight of the wasted (co-contracted) torque.
        metabolic: Weight per W/kg of the muscles' metabolic power.
        limit_torque: Weight of the joint-limit torque, in the units of ``activation``:
            at the same weight, load on a limit costs no less than the activation that
            would carry it.
        joints: Independent joints whose DOFs the wasted torque scores (``()``: the
            hips, knees and ankles, ``cocontraction.FULLBODY_LEG_JOINTS``).
        body_mass: Normaliser in kg (``None``: the model's total mass).
        metabolic_model: Options of the metabolic energy model (muscle masses). The
            scorers do not read it: they take measured masses
            (:data:`~myosuite.biomechanics.metabolics.SCORING_ENERGY`).
    """

    activation: float = 0.0
    wasted_torque: float = 0.0
    joints: tuple[str, ...] = ()
    body_mass: float | None = None
    metabolic: float = 0.0
    metabolic_model: EnergyModelCfg = EnergyModelCfg(muscle_mass="force_over_tension")
    limit_torque: float = 0.0

    def __post_init__(self) -> None:
        for name in ("activation", "wasted_torque", "metabolic", "limit_torque"):
            w = getattr(self, name)
            if not (w >= 0 and w < float("inf")):
                raise ValueError(f"effort.{name} must be finite and nonnegative")

    def step_weights(self, ctrl_dt: float, ref_dt: float) -> dict[str, float]:
        """Per-step penalty weight of each nonzero term at *ctrl_dt*."""
        weights = {
            "activation": self.activation,
            "wasted_torque": self.wasted_torque,
            "metabolic": self.metabolic,
            "limit_torque": self.limit_torque,
        }
        return {n: w * ctrl_dt / ref_dt for n, w in weights.items() if w > 0}


@dataclass(frozen=True)
class FailureCfg:
    """The failure rule (a terminal state): any deviation above its threshold.

    Attributes:
        rel_site: Mean distance of the relative sites (m).
        root_pos: Root position distance (m).
        root_ori: Root geodesic angle (rad).
    """

    rel_site: float = 1.0
    root_pos: float = 1.0
    root_ori: float = 1.0

    def thresholds(self) -> dict[str, float]:
        """``deviation name -> threshold``."""
        return {
            "rel_site": self.rel_site,
            "root_pos": self.root_pos,
            "root_ori": self.root_ori,
        }


@dataclass(frozen=True)
class ResetCfg:
    """Episode starts (a training choice; evaluation plays every clip from its start).

    Attributes:
        mode: ``"uniform"`` over the bins, ``"return"`` (SuperMimic's return-based bins)
            or ``"start"`` (env i at the start of clip ``i % C``).
        bin_fix: Average the episodes of one bin before the EMA step (BlinkMimic).
        fail_reset: Share of resets sent one bin before recent failures (InstantTrack).
        gamma: Discount of the bins' return estimates.
        init_activation: Muscle activation at reset.
        auto_reset: mjlab resets ended episodes in ``step`` (off: the caller does).
    """

    mode: ResetMode = "uniform"
    bin_fix: bool = False
    fail_reset: float = 0.0
    gamma: float = 0.99
    init_activation: float = 0.0
    auto_reset: bool = True


@dataclass(frozen=True)
class TargetNoiseCfg:
    """Smooth drift on the reference clips (off by default).

    Every episode imitates one of ``copies`` perturbed copies of its clip: each
    independent joint angle and the root orientation (three small rotations in the root
    frame) get a drift ``sum_k A sin(2 pi f_k t + phi_k)`` of ``components`` sinusoids,
    ``f_k`` uniform in ``(0, cutoff_hz]``, random phases, ``A`` such that the drift's std
    is ``joint_deg`` (``root_rot_deg``). The root position then follows from keeping the
    feet where they were: it moves by the stance-weighted shift of the feet (weights
    ``exp(-(z_i - min_j z_j) / anchor_m)`` of the clean clip's foot heights, so the
    lower foot carries the stance). Every reference quantity (body and site poses,
    velocities, the reset state) is computed from the perturbed trajectory; gait events
    are kept. The policy observes the perturbed target and is rewarded against it.

    Limitation: the root alone can hold one foot. In single support the stance foot
    keeps its clean position; in double support the drift of both legs changes the
    vector between the feet and only their weighted mean stays, so both stance feet
    slide. The drift of every joint along the legs also moves the pelvis relative to
    the feet by several times the per-joint arc.

    Attributes:
        joint_deg: Drift std of every independent joint angle in degrees.
        root_rot_deg: Drift std of each root rotation component in degrees.
        cutoff_hz: Highest drift frequency.
        components: Sinusoids per drifting coordinate.
        copies: Perturbed copies of each clip.
        seed: Seed of the copies' drifts.
        anchor_m: Height scale of the stance weights in m.
    """

    joint_deg: float = 0.0
    root_rot_deg: float = 0.0
    cutoff_hz: float = 2.0
    components: int = 8
    copies: int = 8
    seed: int = 0
    anchor_m: float = 0.01

    def __post_init__(self) -> None:
        for name in ("joint_deg", "root_rot_deg", "cutoff_hz", "anchor_m"):
            v = float(getattr(self, name))
            if not (v >= 0 and v < float("inf")):
                raise ValueError(f"noise.target.{name} must be finite and nonnegative")
        if self.components < 1 or self.copies < 1:
            raise ValueError("noise.target.components and copies must be positive")

    @property
    def enabled(self) -> bool:
        """Whether the clips are perturbed."""
        return self.joint_deg > 0 or self.root_rot_deg > 0

    @classmethod
    def motion_capture(cls, **overrides: Any) -> TargetNoiseCfg:
        """Drift sized to marker-based motion-capture error.

        1.5 deg per joint and 1 deg per root rotation, below 2 Hz: errors of 2 deg or
        less are the clinically acceptable band and sagittal hip and knee angles are the
        most reliable (McGinley et al. 2009, Gait Posture 29:360-369, review); knee
        rotation errors from soft-tissue artefact against bone pins reach 4.4 deg in
        walking (Benoit et al. 2006, Gait Posture 24:152-164), and compensation reduces
        the ab/adduction and rotation RMS errors from 3.7 to 1.4-1.6 deg (as summarized in
        Leardini et al. 2005, Gait Posture 21:212-225). Soft-tissue artefact follows the
        movement, so its spectrum lies in the gait band.
        """
        return cls(**{"joint_deg": 1.5, "root_rot_deg": 1.0, **overrides})


@dataclass(frozen=True)
class NoiseCfg:
    """Noise in the task (off by default; a training choice like :class:`ResetCfg`).

    Attributes:
        motor: Noise on the muscle excitations (both backends apply it before the
            physics step; :class:`~myosuite.terms.base_action.MotorNoiseCfg`).
        target: Smooth drift on the reference clips.
    """

    motor: MotorNoiseCfg = field(default_factory=MotorNoiseCfg)
    target: TargetNoiseCfg = field(default_factory=TargetNoiseCfg)


@dataclass(frozen=True)
class MimicTaskCfg:
    """The full MDP of ``myoMimic-v0`` apart from the control step and the body model.

    Attributes:
        motion: Reference clips.
        obs: Observation groups.
        reward: Dense reward.
        effort: Muscle-effort and co-contraction penalties (part of the proposed reward).
        failure: Failure rule.
        reset: Episode starts.
        noise: Motor and target noise (off by default).
        episode_length_s: Time limit (a truncation); ``None``: clips run to their end.
        self_collisions: Keep the body's self-contact pairs.
        reward_fn: A method's own step reward ``reward_fn(state, ref, ctrl_dt)`` replacing
            :attr:`reward` (``None``: the proposed reward). It gets the
            :class:`~myosuite.terms.mimic_track.TrackState` of the post-step state and the
            :class:`~myosuite.terms.mimic_track.TrackRef` of frame f + 1, batched NumPy or
            torch arrays (:func:`~myosuite.terms.mimic_track.array_module`), and returns the
            reward per step, ``(...,)``. The proposed reward is still reported (CPU
            ``info["task_reward"]``, the twin's ``task_reward``). A whole replacement
            ``RewardCfg`` of the library's components is an override of ``"reward"``.
    """

    motion: MotionCfg = field(default_factory=MotionCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    effort: EffortCfg = field(default_factory=EffortCfg)
    failure: FailureCfg = field(default_factory=FailureCfg)
    reset: ResetCfg = field(default_factory=ResetCfg)
    noise: NoiseCfg = field(default_factory=NoiseCfg)
    episode_length_s: float | None = 300.0
    self_collisions: bool = True
    reward_fn: Callable[[Any, Any, float], Any] | None = None

    def fingerprint(self) -> str:
        """Stable hash of the config (store it with checkpoints)."""
        data = dataclasses.asdict(self)
        for name in ("workers", "cache_dir"):
            data["motion"].pop(name)
        if self.effort == EffortCfg():  # keeps the fingerprints of earlier configs
            data.pop("effort")
        else:
            for name in ("metabolic", "limit_torque"):
                if getattr(self.effort, name) == 0:
                    data["effort"].pop(name)
            if self.effort.metabolic_model == EnergyModelCfg():
                data["effort"].pop("metabolic_model")
            elif self.effort.metabolic_model.slow_twitch == "uniform":
                data["effort"]["metabolic_model"].pop("slow_twitch")
        if self.noise == NoiseCfg():
            data.pop("noise")
        blob = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


SUPERMIMIC = MimicTaskCfg(
    reset=ResetCfg(mode="return", bin_fix=True, fail_reset=0.3),
)
"""SuperMimic's MDP (the default): no muscle length/velocity/force observations,
return-based resets with the bin fix and 30 % of the resets before recent failures."""

FULLBODY_V2 = dataclasses.replace(
    SUPERMIMIC, effort=EffortCfg(activation=0.1, wasted_torque=0.005)
)
"""SuperMimic's MDP with the muscle-effort and co-contraction penalties, one setting for
every ``myofullbody_v2`` arm so that co-contraction does not confound joint loads or
metabolic cost between them. The weights are not tuned: at ``ctrl_dt = 0.01`` a typical
mean squared activation of 0.05 and 1 N·m/kg of wasted torque cost about 4 % and 4 % of
the largest tracking reward per step."""

FULLBODY_V2_ACTIVATION = dataclasses.replace(
    FULLBODY_V2, effort=dataclasses.replace(FULLBODY_V2.effort, wasted_torque=0.0)
)
""":data:`FULLBODY_V2` with the activation penalty only (wasted-torque weight 0): an
ablation of the co-contraction penalty. Observations, actions and the failure rule are
``fullbody_v2``'s."""

FULLBODY_V2_ACTIVATION_LIMIT = dataclasses.replace(
    FULLBODY_V2_ACTIVATION,
    effort=dataclasses.replace(
        FULLBODY_V2_ACTIVATION.effort,
        limit_torque=FULLBODY_V2_ACTIVATION.effort.activation,
    ),
)
""":data:`FULLBODY_V2_ACTIVATION` that also charges the torque carried by joint limits.
The weight equals the activation weight, so holding a joint on its limit costs no less
than the least activation that would hold it there, up to the moment at which the
strongest muscle is fully active (:mod:`myosuite.terms.joint_limits`). It is not tuned.
Observations, actions and the failure rule are ``fullbody_v2``'s. The registered preset of
``myoMimicFullbodyV2-v0`` since 2026-12-22 (``fullbody_v2`` before)."""

FULLBODY_V2_CONTACT = dataclasses.replace(
    FULLBODY_V2,
    reward=dataclasses.replace(
        FULLBODY_V2.reward,
        terms=(*FULLBODY_V2.reward.terms, RewardTermCfg("contact", 0.3, 2.0)),
    ),
)
""":data:`FULLBODY_V2` that also tracks the measured foot contacts: the ``contact``
component (:data:`~myosuite.terms.mimic_track.REWARDS`) pays for each foot being loaded
when the clip's gait events (Camargo: the belt force) put it in stance and unloaded in
swing. Clips without events (KIT) score it 1. A foot loaded through a whole swing step
costs about 0.19 of the 1.51 largest step reward. Observations, actions and the failure
rule are ``fullbody_v2``'s."""

FULLBODY_V2_METABOLIC = dataclasses.replace(
    SUPERMIMIC, effort=EffortCfg(activation=0.025, metabolic=0.005)
)
"""SuperMimic's MDP with the muscles' metabolic power as the effort cost and a small
squared-activation term, the form of predictive gait simulations (Falisse et al. 2019,
J R Soc Interface 16:20190402, there with the rate squared). Co-contraction costs only
the energy it burns (no wasted-torque term). The power (Umberger 2010,
:mod:`myosuite.terms.metabolic_effort`, W/kg) is charged linearly, as energy. The
weights have no physiological value: at ``ctrl_dt = 0.02`` a muscle power of 2.6 W/kg
(net metabolic power of walking at 1.25 m/s) costs 0.026 per step, 11 % of the
largest tracking reward per step (0.242), and a mean squared activation of 0.05 costs
0.0025 (1 %); the activation term keeps muscles below the heat-rate floor of the
metabolic model (where their marginal energy cost is zero) from being driven freely.
Observations, actions and the failure rule are ``fullbody_v2``'s."""

PRESETS: dict[str, MimicTaskCfg] = {
    "supermimic": SUPERMIMIC,
    "fullbody_v2": FULLBODY_V2,
    "fullbody_v2_activation": FULLBODY_V2_ACTIVATION,
    "fullbody_v2_activation_limit": FULLBODY_V2_ACTIVATION_LIMIT,
    "fullbody_v2_contact": FULLBODY_V2_CONTACT,
    "fullbody_v2_metabolic": FULLBODY_V2_METABOLIC,
}
DEFAULT_PRESET = "supermimic"
"""``myoMimic-v0``'s registered preset, and :class:`~.env.MimicEnv`'s default."""


def _replace_path(obj: Any, path: list[str], value: Any) -> Any:
    name = path[0]
    if not dataclasses.is_dataclass(obj) or name not in {
        f.name for f in dataclasses.fields(obj)
    }:
        raise KeyError(f"{type(obj).__name__} has no field {name!r}")
    if len(path) > 1:
        value = _replace_path(getattr(obj, name), path[1:], value)
    elif isinstance(value, list):
        value = tuple(value)
    return dataclasses.replace(obj, **{name: value})


def resolve_task(
    preset: str | MimicTaskCfg = DEFAULT_PRESET,
    overrides: Mapping[str, Any] | None = None,
) -> MimicTaskCfg:
    """The task config of a preset with dotted-key overrides.

    Args:
        preset: A key of :data:`PRESETS`, or a config.
        overrides: ``{"motion.clips": ..., "reset.mode": ...}``.

    Returns:
        The resolved config.

    Raises:
        KeyError: For an unknown preset or field.
    """
    if isinstance(preset, MimicTaskCfg):
        cfg = preset
    elif preset in PRESETS:
        cfg = PRESETS[preset]
    else:
        raise KeyError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: Any, overrides: Mapping[str, Any] | None) -> Any:
    """A frozen dataclass config with dotted-key overrides (lists become tuples).

    Raises:
        KeyError: For an unknown field.
    """
    for key, value in (overrides or {}).items():
        cfg = _replace_path(cfg, key.split("."), value)
    return cfg
