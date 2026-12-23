# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The training env: MyoSuite's ``myoMimic-v0`` through ``make_env``, with the recipe's options."""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Literal

from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_ENV_ID, MIMIC_V2_ENV_ID

Body = Literal[
    "myofullbody",
    "myofullbody_v2_native",
    "myofullbody_v2",
    "myofullbody_v2_rigid",
    "myofullbody_v2_calibrated",
    "myofullbody_v2_elastic",
    "myofullbody_v2_calibrated_elastic",
    "myofullbody_v2_native_calibrated",
    "myofullbody_v2_elastic_compliant",
    "myofullbody_v2_wide",
    "myofullbody_v2_wide_elastic",
    "myofullbody_v2_calf_elastic",
    "myofullbody_v2_elastic_toe",
    "myofullbody_v2_calf_calibrated",
]
BODIES: tuple[str, ...] = Body.__args__
"""Bodies the method trains on: myo_sim's ``myofullbody`` (``myoMimic-v0``) and the ``myofullbody_v2`` family
(``myoMimicFullbodyV2-v0``): unmodified (every v2 pass off), the default v2, and bodies built on ``rigid`` (the
default before 2026-12-13: rigid tendons, no strength calibration, myo_sim's toe range): ``rigid`` itself, with
the ``ref_male_rigid`` strength calibration, with elastic leg muscles, with both (``ref_male_elastic``), the
unmodified body with its own calibration (``ref_male_native_rigid``), the elastic body with the more compliant
triceps-surae tendons (``COMPLIANT_TRICEPS_SURAE``), ``rigid`` with the leg refitted to joint-moment data
(``ref_male_wide_rigid``, ``ref_male_wide_elastic``: strength, tendon slack, shortening speed and, elastic only,
the passive curve), and the elastic one with soleus and gastrocnemius strength refitted to plantarflexion strength
across knee angle (``ref_male_calf_elastic``); ``_elastic_toe`` is the elastic body with the measured toe
dorsiflexion limit and the plantar-fascia windlass pulley (``fix_toe_range``, ``fix_windlass_pulley``). The default
v2 is the calf body's geometry with those and the anatomy fixes (capsules, deep hip rotators, foot intrinsics, forefoot
contacts, gastrocnemius wrap, lumbar range and thoracic spine, trunk and erector paths, segment inertias, wrist range
and wraps; since 2026-12-22 the midfoot joint, so the forefoot is its own body, the heel pad, the hip extensors' passive
stiffness and the trunk slices' centres of mass), calibrated with ``ref_male_pcsa`` (measured cross-sections); ``_calf_calibrated`` is the default
anatomy with the ``ref_male_calf_elastic`` calibration instead (same kinematics, so the same clips); every
``rigid``-based body here lacks the anatomy fixes."""
TOE_BODIES = {"myofullbody_v2_elastic_toe": "myofullbody_v2_elastic"}
"""Each forefoot-corrected body and the body it modifies."""
CALIBRATIONS = {
    "myofullbody_v2_calibrated": "ref_male_rigid",
    "myofullbody_v2_calibrated_elastic": "ref_male_elastic",
    "myofullbody_v2_native_calibrated": "ref_male_native_rigid",
    "myofullbody_v2_wide": "ref_male_wide_rigid",
    "myofullbody_v2_wide_elastic": "ref_male_wide_elastic",
    "myofullbody_v2_calf_elastic": "ref_male_calf_elastic",
}
"""Strength variant (``myosuite.core.fullbody_v2.strength_variants``) of each calibrated body, built on the
variant's own base body (``rigid`` or native, rigid or elastic tendons)."""
DEFAULT_ANATOMY_CALIBRATIONS = {
    "myofullbody_v2_calf_calibrated": "ref_male_calf_elastic"
}
"""Strength calibration (``FullbodyV2SpecConfig.strength_calibration``) of each body with the default anatomy."""


_SUBJECT_MODELS: dict[str, tuple[str, str]] = {}
"""Model name of each subject body built in this process -> (base body, subject-body record)."""


def body_task(body: str, subject: str = "") -> tuple[str, str, Any]:
    """``(env id, model, FullbodyV2SpecConfig or None)`` of a body of :data:`BODIES`.

    Args:
        body: The body.
        subject: A subject-body record (``myosuite.core.fullbody_v2.subject_bodies``): the body scaled to that
            subject (its geometry, mass and strength on top of *body*'s calibration); ``""``: unscaled.

    Raises:
        ValueError: For an unknown body, or a subject on ``myofullbody``.
    """
    env_id, model, cfg = _base_task(body)
    if not subject:
        return env_id, model, cfg
    if body == "myofullbody":
        raise ValueError("subject bodies are built on the myofullbody_v2 bodies only")
    from myosuite.core.fullbody_v2.subject_bodies import load_record  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        model_cfg,
        resolve_model,
    )

    if cfg is None:
        cfg = model_cfg(resolve_model(model)).body_cfg
    cfg = load_record(subject).config(cfg)
    _SUBJECT_MODELS[resolve_model("myofullbody_v2", cfg)] = (body, str(subject))
    return MIMIC_V2_ENV_ID, "myofullbody_v2", cfg


def _base_task(body: str) -> tuple[str, str, Any]:
    if body == "myofullbody":
        return MIMIC_ENV_ID, body, None
    if body in ("myofullbody_v2", "myofullbody_v2_native", "myofullbody_v2_rigid"):
        return MIMIC_V2_ENV_ID, body, None
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    if body in TOE_BODIES:
        env_id, model, cfg = _base_task(TOE_BODIES[body])
        return (
            env_id,
            model,
            dataclasses.replace(cfg, fix_toe_range=True, fix_windlass_pulley=True),
        )
    if body in DEFAULT_ANATOMY_CALIBRATIONS:
        return (
            MIMIC_V2_ENV_ID,
            "myofullbody_v2",
            FullbodyV2SpecConfig(
                strength_calibration=DEFAULT_ANATOMY_CALIBRATIONS[body]
            ),
        )
    if body in CALIBRATIONS:
        from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
            strength_variant,
        )

        return MIMIC_V2_ENV_ID, "myofullbody_v2", strength_variant(CALIBRATIONS[body])
    if body == "myofullbody_v2_elastic":
        return (
            MIMIC_V2_ENV_ID,
            "myofullbody_v2",
            FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True),
        )
    if body == "myofullbody_v2_elastic_compliant":
        from myosuite.core.fullbody_v2.elastic_muscles import (  # noqa: PLC0415
            COMPLIANT_TRICEPS_SURAE,
        )

        return (
            MIMIC_V2_ENV_ID,
            "myofullbody_v2",
            FullbodyV2SpecConfig.rigid(
                enable_elastic_muscles=True,
                elastic_tendon_strain=COMPLIANT_TRICEPS_SURAE,
            ),
        )
    raise ValueError(f"unknown body {body!r}; choose from {BODIES}")


def fitted_clips(body: str, root: str | Path, subject: str = "") -> list[str]:
    """Every clip under *root* (searched recursively) fitted to *body* (scaled to *subject*, if given): its refit
    metadata names the body's clip family and kinematic fingerprint (sorted paths)."""
    from myosuite.biomechanics.retarget import clip_fits  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        kinematic_fingerprint,
        model_cfg,
        resolve_model,
    )

    _, model, cfg = body_task(body, subject)
    name = resolve_model(model, cfg)
    family, fingerprint = model_cfg(name).clip_family, kinematic_fingerprint(name)
    return sorted(
        str(p) for p in Path(root).rglob("*.npz") if clip_fits(p, family, fingerprint)
    )


def biomech_eval_args(body: str, subject: str = "") -> list[str]:
    """``--model`` and ``--body-json`` of ``scripts/eval_fullbody_v2_biomech.py`` for a ``myofullbody_v2`` body
    (scaled to *subject*, if given).

    Raises:
        ValueError: For ``myofullbody`` (the script evaluates the v2 family only).
    """
    import json  # noqa: PLC0415

    _, model, cfg = body_task(body, subject)
    if model == "myofullbody":
        raise ValueError(
            "the biomechanics evaluation runs on the myofullbody_v2 bodies only"
        )
    if cfg is None:
        return ["--model", model]
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    default = FullbodyV2SpecConfig()
    fields = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
              if getattr(cfg, f.name) != getattr(default, f.name)}  # fmt: skip
    return ["--model", model, "--body-json", json.dumps(fields)]


def body_of_model(model: str) -> str:
    """The :data:`BODIES` name of a task model name (``""`` for a model none of them builds); a subject body's base
    body."""
    if model in _SUBJECT_MODELS:
        return _SUBJECT_MODELS[model][0]
    return _unscaled_body_of_model(model)


def subject_of_model(model: str) -> str:
    """The subject-body record a task model was built from (``""``: none)."""
    return _SUBJECT_MODELS.get(model, ("", ""))[1]


@functools.lru_cache(maxsize=16)
def _unscaled_body_of_model(model: str) -> str:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        resolve_model,
    )

    for body in BODIES:
        _, name, cfg = body_task(body)
        if resolve_model(name, cfg) == model:
            return body
    return ""


def body_identity(model: str) -> dict[str, Any]:
    """What a checkpoint records of its body: the model name, the body name, the hash of the
    ``FullbodyV2SpecConfig`` (``None`` for ``myofullbody``) and the kinematic fingerprint."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        _config_hash,
        kinematic_fingerprint,
        model_cfg,
    )

    cfg = model_cfg(model).body_cfg
    return {
        "body": body_of_model(model),
        "body_config_hash": None if cfg is None else _config_hash(cfg),
        "kinematic_fingerprint": kinematic_fingerprint(model),
    }


@dataclass
class TaskEnvCfg:
    """Options of the task (overrides of its ``supermimic`` preset, and ``ctrl_dt``) the fast recipe trains with.

    The defaults are muscle-supermimic's ``scripts/train_blink.sh`` env flags: 50 Hz control, no muscle observations
    (``-No-Muscle-Obs``), return-based resets with the reset-statistics fix and 30 % of the resets before recent failure
    points, and resets driven by the runner (``auto_reset`` off: it records each terminal state first).
    """

    body: Body = "myofullbody"
    """The body (:data:`BODIES`)."""
    subject: str = ""
    """A subject-body record (JSON, ``scripts/fullbody_v2/make_subject_body.py``): *body* scaled to that subject."""
    preset: str = ""
    """The task preset (``""``: the one the body's task is registered with, :func:`task_preset`: ``supermimic`` for
    ``myofullbody``, ``fullbody_v2_activation_limit`` for the ``myofullbody_v2`` family). ``supermimic`` is the tracking
    reward alone, ``fullbody_v2`` adds the effort and co-contraction penalties, ``fullbody_v2_activation`` the
    effort penalty only, ``fullbody_v2_activation_limit`` that and the joint-limit torque, ``fullbody_v2_contact`` the
    penalties and the measured foot-contact term, ``fullbody_v2_metabolic`` the metabolic power and a small activation
    cost."""
    motion_file: str = "kit_train"
    """A clip, a directory of clips, a ``.txt`` clip list or ``"kit_train"`` (myoMimic-v0's default: MuscleMimic's 972
    KIT training motions)."""
    motion_root: str = ""
    """The directory a list's paths start from (the dataset root of the packaged KIT lists)."""
    num_envs: int = 1024
    ctrl_dt: float = 0.02
    muscle_obs: bool = False
    sampling_mode: Literal["uniform", "return", "start"] = "return"
    bin_fix: bool = True
    fail_reset: float = 0.3
    lookahead: int = 5
    goal_stride: int | None = None
    """Control steps between goal frames (default: 0.2 s)."""
    time_limit: bool = True
    auto_reset: bool = False
    motor_noise: float = 0.0
    """Signal-dependent motor noise in training, as a multiple of the size matched to isometric force variability
    (``MotorNoiseCfg.isometric_force_cv()``; 0: off). Evaluation runs without it."""
    target_noise: float = 0.0
    """Smooth drift on the reference clips in training, as a multiple of the motion-capture error size
    (``TargetNoiseCfg.motion_capture()``; 0: off). Evaluation runs against the clean clips."""
    target_copies: int = 8
    """Perturbed copies of every clip with target noise."""
    metabolic: float | None = None
    """The metabolic cost's weight per W/kg (``effort.metabolic``; ``None``: the preset's)."""
    muscle_mass: Literal["force_over_tension", "measured_volume"] | None = None
    """The metabolic cost's muscle masses (``effort.metabolic_model.muscle_mass``, ``EnergyModelCfg``; ``None``: the
    preset's). The env's reward term and the method's own term both charge them, and the checkpoint records them."""


TIMESTEP = 0.002
"""The body's physics step (the task's models)."""
_MUSCLE_OBS = ("muscle_length", "muscle_velocity", "muscle_force")


def task_preset(cfg: TaskEnvCfg) -> str:
    """The name of the task preset *cfg* asks for (an empty ``preset``: the registered one of the body's task)."""
    import gymnasium as gym  # noqa: PLC0415

    return cfg.preset or gym.spec(_base_task(cfg.body)[0]).kwargs["preset"]


def task_overrides(cfg: TaskEnvCfg) -> dict[str, Any]:
    """The task-config overrides (``MimicTaskCfg`` dotted keys) of the recipe's options."""
    from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS  # noqa: PLC0415

    preset = PRESETS[task_preset(cfg)]
    policy = tuple(n for n in preset.obs.policy if n not in _MUSCLE_OBS)
    if cfg.muscle_obs:  # MuscleMimic's order: after the joint velocities
        i = policy.index("joint_vel") + 1
        policy = policy[:i] + _MUSCLE_OBS + policy[i:]
    out: dict[str, Any] = {
        "motion.clips": cfg.motion_file,
        "motion.root": cfg.motion_root,
        "obs.policy": policy,
        "obs.goal_frames": cfg.lookahead,
        "reset.mode": cfg.sampling_mode,
        "reset.bin_fix": cfg.bin_fix,
        "reset.fail_reset": cfg.fail_reset,
        "reset.auto_reset": cfg.auto_reset,
    }
    if cfg.goal_stride is not None:
        out["obs.goal_spacing_s"] = cfg.goal_stride * cfg.ctrl_dt
    if not cfg.time_limit:
        out["episode_length_s"] = None
    if cfg.motor_noise > 0:
        from myosuite.terms.base_action import MotorNoiseCfg  # noqa: PLC0415

        ref = MotorNoiseCfg.isometric_force_cv()
        out["noise.motor.signal_dependent_std"] = (
            cfg.motor_noise * ref.signal_dependent_std
        )
        out["noise.motor.correlation_s"] = ref.correlation_s
    if cfg.target_noise > 0:
        from myosuite.envs.myo.tasks.mimic.tracking.config import TargetNoiseCfg  # noqa: PLC0415

        ref = TargetNoiseCfg.motion_capture()
        out["noise.target.joint_deg"] = cfg.target_noise * ref.joint_deg
        out["noise.target.root_rot_deg"] = cfg.target_noise * ref.root_rot_deg
        out["noise.target.copies"] = cfg.target_copies
    if cfg.metabolic is not None:
        out["effort.metabolic"] = cfg.metabolic
    if cfg.muscle_mass is not None:
        out["effort.metabolic_model.muscle_mass"] = cfg.muscle_mass
    return out


def make_task_env(
    cfg: TaskEnvCfg, device: str, seed: int | None = None, wrap: bool = True
) -> Any:
    """Build the task with ``make_env(..., backend="mjlab")``.

    Args:
        cfg: The task options.
        device: Torch device of the simulation.
        seed: Env seed (``None``: mjlab draws one).
        wrap: Return mjlab's RSL-RL wrapper (what the runner takes) instead of the manager env.

    Returns:
        The env.
    """
    from mjlab.rl import RslRlVecEnvWrapper  # noqa: PLC0415

    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415

    extra = {} if seed is None else {"seed": seed}
    env_id, model, body = body_task(cfg.body, cfg.subject)
    task: dict[str, Any] = {
        "preset": task_preset(cfg),
        "overrides": task_overrides(cfg),
    }
    if body is not None:
        task["body"] = body
    env = make_env(
        EnvConfig(
            env_id,
            backend="mjlab",
            num_envs=cfg.num_envs,
            ctrl_dt=cfg.ctrl_dt,
            task_kwargs=task,
            model=model,
        ),
        device=device,
        **extra,
    )
    return RslRlVecEnvWrapper(env) if wrap else env


def settings_cfg(settings: dict, **overrides: Any) -> TaskEnvCfg:
    """The task options a checkpoint's ``"env"`` entry (body, subject, preset, control rate, goal stride, muscle
    observations, metabolic weight and muscle masses) asks for."""
    cfg = TaskEnvCfg(**overrides)
    if "decimation" in settings:
        cfg.ctrl_dt = settings["decimation"] * TIMESTEP
    for key in (
        "lookahead",
        "muscle_obs",
        "body",
        "preset",
        "subject",
        "metabolic",
        "muscle_mass",
    ):
        if settings.get(key) not in (None, ""):
            setattr(cfg, key, settings[key])
    if "stride" in settings:
        cfg.goal_stride = settings["stride"]
    return cfg


HELD_OUT = Path(__file__).parent / "data" / "kit_test.txt"
"""MuscleMimic's 108 held-out KIT motions: the benchmark's evaluation list (paths relative to the KIT clip root)."""


def held_out_clips(model: str = "myofullbody") -> tuple[str, str]:
    """``(list, root)`` of the benchmark's held-out clips, for ``evaluate.build`` and ``evaluate_run``."""
    from myosuite.envs.myo.tasks.mimic.tracking import kit_root  # noqa: PLC0415

    return str(HELD_OUT), str(kit_root(model))
