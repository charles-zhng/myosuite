# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Closed-loop biomechanics evaluation of ``myoMimicFullbodyV2-v0`` policies.

Rolls a policy out on a body config and clips, on the CPU and/or the mjlab twin, and
writes a JSON report (plus a short Markdown summary)::

    python scripts/eval_fullbody_v2_biomech.py --policy model_1000.pt \
        --model myofullbody_v2 --body-json '{"enable_jrf_sensors": true}' \
        --clip .../camargo2021/myofullbody_v2-<fingerprint>/AB06_treadmill_speed125.npz \
        --backend both --out report.json

``--measure-sensors`` adds the joint-load and plantar sensors to a body whose policy was
trained without them (they change no dynamics, observation or action).

``--baseline zero`` (no excitation) or ``--baseline reference-pd`` (a crude joint PD
mapped to excitations through the moment arms; CPU only) replace the policy for smoke
tests; reports from them are labelled as not a trained policy.

``--policy`` is an RSL-RL checkpoint of the twin's PPO by default. A training project
outside the package loads its own checkpoints with ``--policy-loader MODULE:FUNCTION``
(importable from ``PYTHONPATH``, e.g. ``supermimic.deploy:biomech_policy`` with
``training/supermimic`` on it): ``FUNCTION(path, device)`` returns the task options the
policy was trained with (``preset``, observation ``overrides``, ``ctrl_dt``), the task
``model`` it was trained on (checked against the env) and ``policy(obs, env)``.

Every backend's rollout is recorded as states ``(qpos, qvel, act, ctrl)`` and replayed
through ``mj_forward`` on the CPU model, so both backends are scored by the same code:

* tracking: the task's metrics (``tracking/metrics.py``): MPJPE (mm), joint RMSE (deg),
  root orientation (rad), tracked to the end;
* effort: mean squared activation, wasted (co-contracted) leg torque (N m/kg);
* EMG: Camargo et al. 2021 EMG (right leg) rectified, low-passed at 6 Hz, averaged
  per gait cycle and divided by the peak of that mean (per subject and channel); the
  model side is the mean activation of the mapped muscles (:data:`EMG_MAP`), averaged
  per gait cycle and divided by its own peak: correlation r and RMSE of the shapes;
* swing contacts (each foot): ground contacts of the swing foot (vertical GRF over 5 %
  BW between a toe off and the next heel strike): count per swing, peak (BW), duration,
  time in the swing, and the share of swing time with any force (``swing_contacts``);
* GRF (right foot): vertical, anterior-posterior and medio-lateral in body weights,
  gait-cycle normalised, R^2 and RMSE against Camargo's right treadmill belt;
* CoP progression along the stance foot (cm, treadmill belt motion added back), free
  moment (N m), stance foot slip (cm/s): need the plantar sensors;
* joint contact forces (BW) at the hip, knee and ankle: cycle and stance peaks, stance
  means; hip and knee peaks against the published OrthoLoad
  peaks, knee curve shape against Davico 2024 and the stance curve against the Grand
  Challenge 6th eTibia: need the joint-load sensors (``enable_jrf_sensors``);
* metabolics (Umberger 2010 and Bhargava 2004), with measured muscle masses whatever the
  policy was trained with (``metabolics.SCORING_ENERGY``; needs the reference data): gross
  power (W/kg) and CoT (J/(kg m)) with the basal rate given on the command line, and
  net power and CoT against standing, the muscle power minus the same body's muscle
  power standing quietly (:mod:`myosuite.biomechanics.standing_energetics`), against
  Baček et al. 2024's measured net power at 1.1 m/s (read from the dataset);
* both backends: a CPU-vs-mjlab playback agreement check.

What cannot be computed is listed with the reason in ``not_computable``.

``--save-rollout PATH`` also writes the replayed rollout of each backend to
``<PATH without .npz>_<backend>.npz`` (``np.savez_compressed``, read it with
:func:`myosuite.biomechanics.rollout_record.load_rollout`). It changes no number of the
report. Every field, with units and frame, is in :data:`ROLLOUT_FIELDS` (also stored in
the file as ``field_docs``, JSON). Conventions: SI units; MuJoCo world frame, z up
(``forward_axis`` is the clip's walking direction); quaternions w-x-y-z; free-joint
linear velocity in the world frame and angular velocity in the body frame; hinge signs
follow the joint axes of the model (see ``jnt_range``); muscle forces positive in
tension; ground forces act on the
foot. One sample per control step (``ctrl_dt``, 100 Hz for ``myoMimicFullbodyV2-v0``),
state ``k`` taken after step ``k + 1``. Joint contact forces (``jrf_*``) need the
joint-load sensors (``--measure-sensors``); everything else is present on every body.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

REFS = biomech_refs_root()
CAMARGO = REFS / "gait" / "camargo2021"
JOINT_LOADS = REFS / "joint_loads"
ENV_ID = "myoMimicFullbodyV2-v0"
G = 9.81

EMG_MAP: dict[str, tuple[str, ...]] = {
    "gastrocmed": ("gasmed_r",),
    "tibialisanterior": ("tibant_r",),
    "soleus": ("soleus_r",),
    "vastusmedialis": ("vasmed_r",),
    "vastuslateralis": ("vaslat_r",),
    "rectusfemoris": ("recfem_r", "rectfem_r"),
    "bicepsfemoris": ("bflh_r",),
    "semitendinosus": ("semiten_r",),
    "gracilis": ("grac_r",),
    "gluteusmedius": ("glmed1_r", "glmed2_r", "glmed3_r"),
    "rightexternaloblique": ("EO1_r", "EO2_r", "EO3_r", "EO4_r", "EO5_r", "EO6_r"),
}
"""Camargo EMG channel -> model actuators averaged for it (missing names are skipped)."""

LITERATURE = {
    "gross_power_w_per_kg": 4.1,
    "gross_cot_j_per_kg_m": 3.3,
    "speed_m_per_s": 1.25,
    "source": "Ralston 1958, Das Gupta 2019, Ortega 2008, Umberger 2010, Donelan 2001 "
    "(project experiment notes)",
}
"""Gross walking energetics (informational). The net reference is
:func:`net_power_reference`."""

BACEK2024 = (
    "Baček, Sun, Liu, Chen, Manzie, Burdet, Kulić, Oetomo & Tan 2024, Sci Data 11:646 "
    "(21 young adults, treadmill; net = walking minus the resting rate measured before "
    "each bout, steady state of the last 20 % of breaths); test T3: 1.1 m/s at the "
    "preferred cadence"
)

UNITS = {
    "mpjpe_mm": "mm",
    "joint_rmse_deg": "deg",
    "root_ori_rad": "rad",
    "grf": "body weights (BW = mass * 9.81 N)",
    "cop": "cm",
    "free_moment": "N m",
    "slip": "cm/s",
    "jrf": "BW",
    "power": "W/kg",
    "cot": "J/(kg m)",
    "activation": "dimensionless [0, 1]",
    "wasted_torque": "N m/kg",
    "emg": "normalised to the peak of the cycle-mean envelope (dimensionless)",
}

LIMITATIONS = [
    "The model's muscles are 1.5-3x stronger than normative human joint torque and "
    "have not been strength-calibrated (no strength_factors in this config unless "
    "listed). A stronger muscle needs less activation for the same torque, so "
    "activation amplitudes (and therefore EMG-like amplitudes) are biased low; only "
    "the timing/shape of the EMG comparison (r after peak normalisation) is meaningful.",
    "Umberger/Bhargava heat rates scale with muscle mass. The masses are measured "
    "volumes for legs and arms; the trunk's are measured cross-sections times the "
    "model's fibre lengths (too long on the native body), and psoas is counted twice.",
    "Co-contraction (wasted torque) and joint contact forces depend on how much "
    "antagonist force the policy uses; with stronger muscles the same co-activation "
    "produces larger forces, so JRF amplitudes are not interpretable in BW; their "
    "timing and curve shape are.",
    "Hence only relative differences between body variants trained and evaluated "
    "identically (v2 - native, same reward and effort penalties, several seeds) and "
    "timing/shape comparisons can be concluded. Calibrated variants go through "
    "--body-json (e.g. strength_factors, optimal_length_factors) without code changes.",
    "In-vivo joint loads come from elderly arthroplasty patients walking ~1.0-1.1 m/s "
    "(OrthoLoad, Grand Challenge); Camargo subjects are young adults on a treadmill.",
]


# --------------------------------------------------------------------------- setup


def body_config(model: str, fields: dict[str, Any] | None) -> tuple[str, Any]:
    """``(model kwarg, body kwarg)`` of the env for *model* plus FullbodyV2SpecConfig fields."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        V2_NATIVE_MODEL,
        native_v2_config,
    )

    if not fields:
        return model, None
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}
    if model == V2_NATIVE_MODEL:
        return V2_MODEL, native_v2_config(**fields)
    if model != V2_MODEL:
        raise ValueError(f"--body-json needs a v2 model, not {model!r}")
    return V2_MODEL, FullbodyV2SpecConfig(**fields)


SENSOR_FIELDS = ("enable_jrf_sensors", "jrf_sensor_groups")
"""Body fields that only add measurement sensors: the dynamics, observations and
actions are unchanged (``test_fullbody_v2_measure_sensors.py``)."""


def trained_body_models(env_model: str, body: Any, measure_sensors: bool) -> set[str]:
    """Training-body names a policy may carry to run on the env of *body*.

    The env's own name, and with *measure_sensors* the name of *body* with the
    :data:`SENSOR_FIELDS` at their defaults (the body trained without the sensors).
    """
    if not measure_sensors:
        return {env_model}
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        resolve_model,
    )

    default = FullbodyV2SpecConfig()
    bare = dataclasses.replace(body, **{f: getattr(default, f) for f in SENSOR_FIELDS})
    return {env_model, resolve_model(V2_MODEL, bare)}


def task_kwargs(clip: str, model: str, body: Any, terminate: bool) -> dict[str, Any]:
    """CPU/mjlab task kwargs: one clip from its start, no time limit, no auto reset."""
    overrides: dict[str, Any] = {
        "motion.clips": clip,
        "reset.mode": "start",
        "reset.auto_reset": False,
        "episode_length_s": None,
    }
    if not terminate:
        overrides.update(
            {"failure.rel_site": 1e9, "failure.root_pos": 1e9, "failure.root_ori": 1e9}
        )
    kw: dict[str, Any] = {"overrides": overrides, "model": model}
    if body is not None:
        kw["body"] = body
    return kw


def make_cpu_env(kw: dict[str, Any], ctrl_dt: float | None = None) -> Any:
    """The CPU env of *kw* (``make_env``; ``ctrl_dt`` ``None``: the registered one)."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415

    return make_env(EnvConfig(ENV_ID, task_kwargs=kw, ctrl_dt=ctrl_dt))


def make_mjlab_env(
    kw: dict[str, Any], device: str, ctrl_dt: float | None = None
) -> Any:
    """The one-env mjlab twin of *kw*, overflow warnings off (flags are counted)."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415

    env = make_env(
        EnvConfig(ENV_ID, backend="mjlab", num_envs=1, task_kwargs=kw, ctrl_dt=ctrl_dt),
        device=device,
    )
    sim = env.unwrapped.sim
    sim.wp_model.opt.warn_overflow = 0
    sim.create_graph()
    return env


def standing_reference(env: Any) -> dict[str, Any] | None:
    """The CPU env's body standing quietly
    (:func:`~myosuite.biomechanics.standing_energetics.standing_muscle_power`; ``None``
    without the measured muscle volumes under the reference-data root)."""
    from myosuite.biomechanics.calibration_audit import (  # noqa: PLC0415
        HANDSFIELD_DOCX,
    )
    from myosuite.biomechanics.standing_energetics import (  # noqa: PLC0415
        standing_muscle_power,
    )
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        missing_biomech_refs,
    )

    if missing_biomech_refs(str(HANDSFIELD_DOCX)):
        return None
    return standing_muscle_power(env.unwrapped.model)


def net_power_reference() -> dict[str, Any] | None:
    """Baček 2024's net metabolic power at 1.1 m/s, preferred cadence, read from the
    dataset (``None`` without it under the reference-data root)."""
    from myosuite.integrations import bacek2024  # noqa: PLC0415

    root = bacek2024.dataset_root(REFS)
    if not bacek2024.subjects(root):
        return None
    return {**bacek2024.net_power_summary(root, "T3"), "source": BACEK2024}


# --------------------------------------------------------------------------- policies

Policy = Callable[[np.ndarray, Any], np.ndarray]
"""``policy(obs, cpu_env_unwrapped_or_None) -> excitations (nu,)``."""


def zero_policy(nu: int) -> Policy:
    """No excitation (passive body): NOT a trained policy."""
    return lambda obs, env: np.zeros(nu)


def reference_pd_policy(
    kp: float = 300.0, kd: float = 20.0, gain: float = 2.0, tone: float = 0.02
) -> Policy:
    """Crude reference tracking (NOT a trained policy; CPU only).

    Joint PD torques ``tau = kp (q_ref - q) - kd qdot`` on the independent joints,
    mapped to excitations through the moment arms: ``u = clip(tone + gain *
    max(0, -R tau) / F_max, 0, 1)`` (MuJoCo muscle force is negative in tension, so a
    muscle helps where ``-R tau > 0``). The root is not actuated.
    """
    cache: dict[str, Any] = {}

    def policy(obs: np.ndarray, env: Any) -> np.ndarray:
        if env is None:
            raise ValueError("reference-pd runs on the CPU env only")
        m, d, info = env.model, env.data, env.info
        if not cache:
            gp = m.actuator_gainprm
            with np.errstate(divide="ignore"):
                fmax = np.where(gp[:, 2] > 0, gp[:, 2], gp[:, 3] / m.actuator_acc0)
            cache["fmax"] = np.maximum(fmax, 1.0)
            cache["dense"] = np.zeros((m.nu, m.nv))
        frames = env.motion.frames["reset_qpos"]
        f1 = min(env.frame + 1, int(env.motion.clip_end[env.motion.clip_id[env.frame]]))
        q_ref = frames[f1]
        tau = np.zeros(m.nv)
        qa, da = info.indep_qadr, info.indep_dadr
        tau[da] = kp * (q_ref[qa] - d.qpos[qa]) - kd * d.qvel[da]
        R = cache["dense"]
        mujoco.mju_sparse2dense(
            R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        drive = np.maximum(0.0, -(R @ tau)) / cache["fmax"]
        return np.clip(tone + gain * drive, 0.0, 1.0)

    return policy


def checkpoint_policy(path: str, env: Any, device: str) -> Policy:
    """Deterministic RSL-RL policy of a checkpoint trained on the mjlab twin.

    The runner is built on *env*, a one-env twin of the same task (its PPO config,
    or the run's ``params/agent.yaml`` next to the checkpoint when present).
    """
    import torch  # noqa: PLC0415
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: PLC0415
    from mjlab.tasks.registry import load_rl_cfg  # noqa: PLC0415
    from tensordict import TensorDict  # noqa: PLC0415

    agent = dataclasses.asdict(load_rl_cfg(ENV_ID))
    yaml_path = Path(path).parent / "params" / "agent.yaml"
    if yaml_path.is_file():
        import yaml  # noqa: PLC0415

        agent = yaml.safe_load(yaml_path.read_text())
    wrapped = RslRlVecEnvWrapper(env.unwrapped)
    runner = MjlabOnPolicyRunner(wrapped, agent, None, device)
    runner.load(path, map_location=device)
    pol = runner.get_inference_policy(device)
    split = int(env.unwrapped.observation_manager.group_obs_dim["policy"][0])

    def policy(obs: np.ndarray, _env: Any) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32), device=device)[None]
        td = TensorDict({"policy": o[:, :split], "goal": o[:, split:]}, batch_size=[1])
        with torch.no_grad():
            return pol(td)[0].cpu().numpy().astype(float)

    return policy


def external_policy(spec: str, path: str, device: str) -> dict[str, Any]:
    """The checkpoint *path* loaded by ``MODULE:FUNCTION`` *spec* (see the module docstring).

    Raises:
        ValueError: If *spec* is not ``MODULE:FUNCTION`` or the loader omits a key.
    """
    import importlib  # noqa: PLC0415

    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"--policy-loader must be MODULE:FUNCTION, got {spec!r}")
    loaded = getattr(importlib.import_module(module), name)(path, device)
    missing = {"preset", "overrides", "ctrl_dt", "model", "policy"} - set(loaded)
    if missing:
        raise ValueError(f"{spec} returned no {sorted(missing)}")
    return loaded


# --------------------------------------------------------------------------- rollouts


@dataclass
class Rollout:
    """States after every control step of one rollout from the clip start.

    Attributes:
        backend: ``"cpu"`` or ``"mjlab"``.
        dt: Control step [s].
        qpos, qvel, act, ctrl: ``(T, n)`` states and the excitations applied.
        frame: ``(T,)`` reference frame each state is compared with.
        reward: ``(T,)`` step reward of the backend.
        obs: ``(T + 1, D)`` observations (the reset one first).
        terminated: Whether the failure rule ended the rollout.
        overflow: MuJoCo Warp buffer use (mjlab only).
    """

    backend: str
    dt: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    frame: np.ndarray
    reward: np.ndarray
    obs: np.ndarray
    terminated: bool
    overflow: dict[str, Any] | None = None


def rollout_cpu(env: Any, policy: Policy, max_steps: int) -> Rollout:
    """Roll *policy* out on the CPU env from the start of clip 0."""
    u = env.unwrapped
    obs, _ = env.reset(seed=0, options={"clip": 0})
    rec: dict[str, list] = {
        k: [] for k in ("qpos", "qvel", "act", "ctrl", "frame", "r")
    }
    obs_l, terminated = [obs], False
    for _ in range(max_steps):
        a = policy(obs, u)
        obs, r, terminated, truncated, _ = env.step(a)
        for k, v in (("qpos", u.data.qpos), ("qvel", u.data.qvel), ("act", u.data.act),
                     ("ctrl", u.data.ctrl)):  # fmt: skip
            rec[k].append(np.array(v))
        rec["frame"].append(u.frame)
        rec["r"].append(r)
        obs_l.append(obs)
        if terminated or truncated:
            break
    return Rollout("cpu", u._ctrl_dt, *(np.array(rec[k]) for k in
                   ("qpos", "qvel", "act", "ctrl", "frame", "r")),
                   np.array(obs_l), bool(terminated))  # fmt: skip


def rollout_mjlab(env: Any, policy: Policy, max_steps: int) -> Rollout:
    """Roll *policy* out on the one-env mjlab twin from the start of clip 0."""
    import torch  # noqa: PLC0415

    from myosuite.core.fullbody_v2.contacts import warp_buffer_usage  # noqa: PLC0415

    u = env.unwrapped
    cmd = u.command_manager.get_term("motion")
    o, _ = env.reset()

    def flat(o: dict) -> np.ndarray:
        return torch.cat((o["policy"][0], o["goal"][0])).cpu().numpy()

    obs = flat(o)
    rec: dict[str, list] = {
        k: [] for k in ("qpos", "qvel", "act", "ctrl", "frame", "r")
    }
    obs_l, terminated, peak_con, peak_efc, flags = [obs], False, 0, 0, set()
    sd = u.sim.data
    for _ in range(max_steps):
        a = torch.as_tensor(policy(obs, None), dtype=torch.float32, device=u.device)
        o, r, term, trunc, _ = env.step(a[None])
        obs = flat(o)
        for k, v in (("qpos", sd.qpos), ("qvel", sd.qvel), ("act", sd.act),
                     ("ctrl", sd.ctrl)):  # fmt: skip
            rec[k].append(v[0].double().cpu().numpy())
        rec["frame"].append(int(cmd.f[0]))
        rec["r"].append(float(r[0]))
        obs_l.append(obs)
        use = warp_buffer_usage(u.sim.wp_data)
        peak_con = max(peak_con, use.max_contacts)
        peak_efc = max(peak_efc, use.max_constraints)
        flags |= set(use.overflow)
        terminated = bool(term[0])
        if terminated or bool(trunc[0]):
            break
    overflow = {
        "flags": sorted(flags),
        "peak_contacts_per_world": int(peak_con),
        "peak_constraint_rows": int(peak_efc),
        "njmax": int(u.cfg.sim.njmax),
        "nconmax": int(u.cfg.sim.nconmax),
    }
    return Rollout("mjlab", float(u.step_dt), *(np.array(rec[k]) for k in
                   ("qpos", "qvel", "act", "ctrl", "frame", "r")),
                   np.array(obs_l), terminated, overflow)  # fmt: skip


# --------------------------------------------------------------------------- replay


@dataclass
class Replay:
    """Per-step quantities of a rollout derived on the CPU model (``mj_forward``)."""

    t: np.ndarray
    errs: dict[str, np.ndarray]
    activation: np.ndarray
    names: list[str]
    effort_act: np.ndarray
    wasted_torque: np.ndarray
    grf: dict[str, np.ndarray]
    plantar: dict[str, np.ndarray] | None
    foot: dict[str, np.ndarray]
    jrf: dict[str, np.ndarray] | None
    metabolic_state: list[Any]
    root: np.ndarray
    body_mass: float
    extra: dict[str, np.ndarray] | None = None


def _sensor(m: mujoco.MjModel, d: mujoco.MjData, name: str) -> np.ndarray | None:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if i < 0:
        return None
    adr, dim = int(m.sensor_adr[i]), int(m.sensor_dim[i])
    return d.sensordata[adr : adr + dim].copy()


def body_origin_state(
    m: mujoco.MjModel, d: mujoco.MjData, body: int
) -> tuple[np.ndarray, np.ndarray]:
    """Frame origin of *body* and its 6D velocity ``(angular, linear at the origin)``, world.

    ``mjOBJ_XBODY``: ``mjOBJ_BODY`` gives the linear velocity at the centre of mass.
    """
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, vel, 0)
    return d.xpos[body].copy(), vel


def _record_step(m: mujoco.MjModel, d: mujoco.MjData, feet: dict[str, list[int]],
                 jrf: list[str], add: Callable[[str, Any], None],
                 arms: list[np.ndarray]) -> None:  # fmt: skip
    """Collect the ``--save-rollout`` quantities of the current state (reads ``d`` only)."""
    from myosuite.biomechanics import rollout_record as rr  # noqa: PLC0415

    for k in ("actuator_length", "actuator_velocity", "actuator_force", "qacc",
              "qfrc_actuator", "qfrc_passive", "qfrc_bias"):  # fmt: skip
        add("x_" + k, getattr(d, k))
    mqacc = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, mqacc, d.qacc)
    add("x_mqacc", mqacc)
    for k, v in rr.constraint_qfrc(m, d).items():
        add("x_qfrc_" + k, v)
    for side, bodies in feet.items():
        add(f"x_wrench_{side}", rr.ground_contact_wrench(m, d, bodies))
    for name in jrf:
        add("x_" + name, _sensor(m, d, name))
    arms.append(rr.dense_moment_arms(m, d).astype(np.float64))


def replay(env: Any, ro: Rollout, record: bool = False) -> Replay:
    """Write every recorded state into the CPU env, ``mj_forward`` and collect.

    With *record*, also the per-step ``--save-rollout`` quantities (``Replay.extra``);
    they only read the state, so every other output is unchanged. An env without a
    reference motion (``myoFullBodyDirectionalV2-v0``) has no tracking errors.
    """
    from myosuite.biomechanics.metabolics import (  # noqa: PLC0415
        EnergyModelCfg,
        mujoco_muscle_inputs,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.metrics import (  # noqa: PLC0415
        tracking_errors,
    )
    from myosuite.terms import mimic_track as mt  # noqa: PLC0415
    from myosuite.terms.cocontraction import (  # noqa: PLC0415
        MomentArmIndex,
        wasted_torque_reward,
    )
    from myosuite.envs.gymnasium_env import CpuEnvAccessor  # noqa: PLC0415

    u = env.unwrapped
    m, d, info = u.model, u.data, u.info
    motion = getattr(u, "motion", None)
    cols = np.asarray(info.indep_cols)
    index = MomentArmIndex.from_model(m)
    has_plantar = _sensor(m, d, "plantar_foot_r") is not None
    has_jrf = _sensor(m, d, "jrf_knee_r_force") is not None
    soles = u._model_cfg.foot_bodies  # heel first, with the forefoot on a midfoot body
    feet = {s: tuple(b for b in soles if b.endswith(f"_{s}")) for s in "rl"}
    out: dict[str, list] = {}

    def add(k: str, v: Any) -> None:
        out.setdefault(k, []).append(np.array(v, dtype=float))

    arms: list[np.ndarray] = []
    if record:
        from myosuite.biomechanics.rollout_record import subtree_bodies  # noqa: PLC0415

        rec_feet = {s: subtree_bodies(m, m.body(f"talus_{s}").id) for s in "rl"}
        rec_jrf = [m.sensor(i).name for i in range(m.nsensor)
                   if m.sensor(i).name.startswith("jrf_")]  # fmt: skip
    states = []
    # metabolics_summary replaces these masses; the recording does not need the volumes
    force_masses = EnergyModelCfg(muscle_mass="force_over_tension")
    for k in range(len(ro.frame)):
        d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = (
            ro.qpos[k], ro.qvel[k], ro.act[k], ro.ctrl[k],
        )  # fmt: skip
        mujoco.mj_forward(m, d)
        if motion is not None:
            f = int(ro.frame[k])
            u._f = f
            s, fr = u.track_state(), motion.frames
            e = tracking_errors(np, s, mt.features(np, s), motion.ref(f),
                                fr["body_pos"][f], fr["body_lin_vel"][f], cols)  # fmt: skip
            for name, v in e.items():
                add("err_" + name, v)
        add("act", d.act[info.act_adr])
        acc = CpuEnvAccessor(m, d, u._ctrl_dt)
        add(
            "wasted", wasted_torque_reward(acc, {}, moment_index=index)["wasted_torque"]
        )
        for side, bodies in feet.items():
            add(
                f"grf_{side}",
                sum(_sensor(m, d, f"foot_touch_{b}_force") for b in bodies),
            )
            pos, vel = body_origin_state(m, d, m.body(bodies[0]).id)
            add(f"calcn_pos_{side}", pos)
            add(f"calcn_vel_{side}", vel)
            if has_plantar:
                add(f"plantar_{side}", _sensor(m, d, f"plantar_foot_{side}"))
        if has_jrf:
            for j in ("hip", "knee", "ankle"):
                for side in "rl":
                    add(f"jrf_{j}_{side}", _sensor(m, d, f"jrf_{j}_{side}_force"))
        add("root", d.qpos[info.root_qadr : info.root_qadr + 3])
        states.append(mujoco_muscle_inputs(m, d, energy=force_masses))
        if record:
            _record_step(m, d, rec_feet, rec_jrf, add, arms)
    arr = {k: np.stack(v) for k, v in out.items()}
    extra = None
    if record:
        extra = {k[2:]: v for k, v in arr.items() if k.startswith("x_")}
        extra["moment_arms"] = np.stack(arms)
    names = [m.actuator(int(i)).name for i in range(m.nu)]
    return Replay(
        t=(np.arange(len(ro.frame)) + 1) * ro.dt,
        errs={k[4:]: v for k, v in arr.items() if k.startswith("err_")},
        activation=arr["act"],
        names=names,
        effort_act=(arr["act"] ** 2).mean(-1),
        wasted_torque=arr["wasted"],
        grf={s: arr[f"grf_{s}"] for s in "rl"},
        plantar={s: arr[f"plantar_{s}"] for s in "rl"} if has_plantar else None,
        foot={k: v for k, v in arr.items() if k.startswith("calcn_")},
        jrf={k[4:]: v for k, v in arr.items() if k.startswith("jrf_")}
        if has_jrf
        else None,
        metabolic_state=states,
        root=arr["root"],
        body_mass=float(mujoco.mj_getTotalmass(m)),
        extra=extra,
    )


# --------------------------------------------------------------------------- helpers


def _r2(model: np.ndarray, ref: np.ndarray) -> float:
    ss = float(((ref - ref.mean()) ** 2).sum())
    return float(1.0 - ((model - ref) ** 2).sum() / ss) if ss > 0 else float("nan")


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _cycle_mean(signal: np.ndarray, t: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    from myosuite.biomechanics.emg import phase_normalize  # noqa: PLC0415

    return phase_normalize(signal, t, cycles).mean(0)


def _peak_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.nanmax(np.abs(x), axis=0, keepdims=True), 1e-12)


def _cycles(hs: np.ndarray, lo: float = 0.6, hi: float = 2.0) -> np.ndarray:
    c = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    return c[(c[:, 1] - c[:, 0] >= lo) & (c[:, 1] - c[:, 0] <= hi)]


def _stance(
    t: np.ndarray, fz: np.ndarray, t0: float, t1: float, thr: float
) -> np.ndarray:
    """Indices of the first contiguous loaded stretch in ``[t0, t1)``."""
    idx = np.flatnonzero((t >= t0) & (t < t1))
    loaded = idx[fz[idx] > thr]
    if not len(loaded):
        return loaded
    breaks = np.flatnonzero(np.diff(loaded) > 1)
    return loaded[: breaks[0] + 1] if len(breaks) else loaded


def _resample(y: np.ndarray, n: int = 51) -> np.ndarray:
    x = np.linspace(0, 1, len(y))
    return np.interp(np.linspace(0, 1, n), x, y)


def _csv(path: Path, delimiter: str = ",") -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig") as fh:
        header = fh.readline().strip().rstrip(delimiter).split(delimiter)
        rows = [
            line.strip().rstrip(delimiter).split(delimiter)
            for line in fh
            if line.strip()
        ]
    vals = np.array([[float(x) if x not in ("", "NaN", "nan") else np.nan for x in r]
                     for r in rows])  # fmt: skip
    return header, vals


# --------------------------------------------------------------------------- references


@dataclass
class CamargoRef:
    """Gait-cycle averages of one Camargo trial (right leg).

    Attributes:
        trial: Trial folder.
        subject: Subject id.
        mass: Subject mass [kg].
        speed: Belt speed [m/s].
        n_cycles: Cycles averaged.
        emg: Channel -> 101-point envelope normalised to its peak.
        grf: ``vertical``/``ap``/``ml`` -> 101-point mean GRF [BW] (ap forward, ml right).
        cop_ap_cm: 51-point CoP progression along the foot over stance [cm].
        stance_frac: Mean stance fraction of the cycle.
        hs_times: Right heel-strike times (Camargo ``Header`` clock) [s].
        stride_s: Mean duration of the averaged cycles [s].
    """

    trial: str
    subject: str
    mass: float
    speed: float
    n_cycles: int
    emg: dict[str, np.ndarray]
    grf: dict[str, np.ndarray]
    cop_ap_cm: np.ndarray
    stance_frac: float
    hs_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stride_s: float = float("nan")


def camargo_reference(
    trial: Path, subject: str, speed: float, skip: int = 3
) -> CamargoRef:
    """Cycle-averaged EMG envelopes, GRF and CoP progression of a treadmill trial."""
    from myosuite.biomechanics.emg import EMGFilterConfig, process_emg  # noqa: PLC0415

    mass = None
    for line in (CAMARGO / "SubjectInfo.csv").read_text().splitlines()[1:]:
        parts = line.split(",")
        if parts[0] == subject:
            mass = float(parts[4])
    if mass is None:
        raise KeyError(f"{subject} not in SubjectInfo.csv")
    gh, gc = _csv(trial / "gcRight_data.csv")
    tg, hsp = gc[:, 0], gc[:, gh.index("HeelStrike")]
    hs = tg[1:][np.diff(hsp) < -50]
    cyc = _cycles(hs, 0.8, 1.6)[skip:]
    eh, e = _csv(trial / "emg_data.csv")
    te = e[:, 0]
    env = process_emg(
        np.nan_to_num(e[:, 1:]), 1000.0,
        EMGFilterConfig(bandpass_hz=None, lowpass_hz=6.0, order=2, normalize="none"),
    )  # fmt: skip
    cyc = cyc[(cyc[:, 0] >= te[0]) & (cyc[:, 1] <= te[-1])]
    emg_mean = _peak_norm(_cycle_mean(env, te, cyc))
    emg = {ch: emg_mean[:, i] for i, ch in enumerate(eh[1:])}
    fh, fp = _csv(trial / "fp_data.csv")
    tf = fp[:, 0]
    col = {
        n: fp[:, fh.index(f"Treadmill_R_{n}")] for n in ("vx", "vy", "vz", "px", "pz")
    }
    bw = mass * G
    comps = np.stack([col["vy"], -col["vz"], col["vx"]], 1) / bw
    gm = _cycle_mean(comps, tf, cyc)
    grf = {"vertical": gm[:, 0], "ap": gm[:, 1], "ml": gm[:, 2]}
    cops, fracs = [], []
    for t0, t1 in cyc:
        st = _stance(tf, col["vy"], t0, t1, 20.0)
        if len(st) < 10:
            continue
        ap = -col["pz"][st]
        rel = ap - ap[0] + speed * (tf[st] - tf[st[0]])
        cops.append(_resample(rel) * 100.0)
        fracs.append((tf[st[-1]] - tf[st[0]]) / (t1 - t0))
    return CamargoRef(
        trial=str(trial), subject=subject, mass=mass, speed=speed, n_cycles=len(cyc),
        emg=emg, grf=grf, cop_ap_cm=np.mean(cops, 0) if cops else np.full(51, np.nan),
        stance_frac=float(np.mean(fracs)) if fracs else float("nan"), hs_times=hs,
        stride_s=float(np.mean(cyc[:, 1] - cyc[:, 0])) if len(cyc) else float("nan"),
    )  # fmt: skip


def davico_knee_shapes() -> dict[str, np.ndarray]:
    """Mean measured total knee force per Davico 2024 subject, 101 points, peak-normalised."""
    out = {}
    for f in sorted(
        (JOINT_LOADS / "davico2024_gc_knee_jcf" / "JCFs").glob("*/*_exp.csv")
    ):
        _, v = _csv(f, ";")
        out[f.parent.name] = _peak_norm(np.nanmean(v[:, 1:], 1))
    return out


def etibia_stance_bw(mass: float = 70.0) -> np.ndarray:
    """Grand Challenge 6th (subject DM, 70 kg) eTibia total force over stance [BW].

    Overground normal-gait trials ``DM_ngait_og*``: resultant of Fx, Fy, Fz (lbf ->
    N) over the stretch where the force exceeds 20 % of its trial maximum (stance),
    resampled to 51 points and averaged over trials.
    """
    d = (JOINT_LOADS / "grand_challenge_6th" / "Synchronized Motion Data"
         / "Overground Gait Trials" / "eTibia Data")  # fmt: skip
    curves = []
    for f in sorted(d.glob("DM_ngait_og*_knee_forces.csv")):
        h, v = _csv(f)
        F = np.linalg.norm(v[:, [h.index("Fx"), h.index("Fy"), h.index("Fz")]], axis=1)
        F = F * 4.4482216 / (mass * G)
        loaded = np.flatnonzero(F > 0.2 * np.nanmax(F))
        if len(loaded) < 10:
            continue
        curves.append(_resample(F[loaded[0] : loaded[-1] + 1]))
    return np.mean(curves, 0) if curves else np.full(51, np.nan)


def published_peaks() -> dict[str, float]:
    """Transcribed (not abstract-only) level-walking peaks [BW] (``published_peaks.csv``)."""
    import csv  # noqa: PLC0415

    with (JOINT_LOADS / "published_peaks.csv").open() as fh:
        return {
            row["row_id"]: float(row["value_pctBW"]) / 100.0
            for row in csv.DictReader(fh)
            if row["status"] == "transcribed"
        }


# --------------------------------------------------------------------------- analysis


class Report:
    """Collects metrics and the ``not_computable`` list."""

    def __init__(self) -> None:
        self.not_computable: list[dict[str, str]] = []

    def missing(self, metric: str, backend: str, reason: str) -> None:
        self.not_computable.append(
            {"metric": metric, "backend": backend, "reason": reason}
        )


def _forward_axis(rep: Replay, env: Any) -> np.ndarray:
    if not hasattr(env.unwrapped, "motion"):  # the commanded direction
        u = env.unwrapped
        return np.array([math.cos(u.heading), math.sin(u.heading), 0.0])
    q = env.unwrapped.motion.frames["reset_qpos"]
    adr = env.unwrapped.info.root_qadr
    v = q[-1, adr : adr + 2] - q[0, adr : adr + 2]
    if np.linalg.norm(v) < 1e-3:
        v = np.array([1.0, 0.0])
    v = v / np.linalg.norm(v)
    return np.array([v[0], v[1], 0.0])


def tracking_summary(rep: Replay, ro: Rollout, env: Any) -> dict[str, Any]:
    """The task's tracking metrics over the rollout."""
    from myosuite.envs.myo.tasks.mimic.tracking.metrics import METRICS  # noqa: PLC0415

    m = env.unwrapped.motion
    clip_steps = int(m.clip_len[0]) - 1
    out = {
        name: fn(float(np.mean(rep.errs[key]))) for name, (key, fn) in METRICS.items()
    }
    out.update(
        steps=len(ro.frame), clip_steps=clip_steps, terminated=ro.terminated,
        tracked_to_end=bool(not ro.terminated and len(ro.frame) >= clip_steps),
        tracked_fraction=len(ro.frame) / max(clip_steps, 1),
        mean_step_reward=float(ro.reward.mean()) if len(ro.reward) else float("nan"),
    )  # fmt: skip
    return out


def gait_cycles(
    rep: Replay, cam: CamargoRef | None, t0: float | None
) -> tuple[np.ndarray, str]:
    """Right-foot gait cycles of the rollout: from its contacts, else Camargo's events."""
    from myosuite.biomechanics.rollout_record import gait_events  # noqa: PLC0415

    fz = rep.grf["r"][:, 2]
    hs = gait_events(np.abs(fz), rep.t, 0.05 * rep.body_mass * G)[0]
    cyc = _cycles(hs)
    if len(cyc):
        return cyc, (
            "model right-foot contacts (rollout_record.gait_events: vertical GRF > 5 % BW, "
            "stance and swing >= 0.1 s)"
        )
    if cam is not None and t0 is not None:
        hs = cam.hs_times - t0
        hs = hs[(hs >= rep.t[0]) & (hs <= rep.t[-1])]
        cyc = _cycles(hs, 0.8, 1.6)
        if len(cyc):
            return cyc, "Camargo right heel strikes mapped through the clip's t0"
    return np.zeros((0, 2)), "none"


def swing_contact_summary(rep: Replay) -> dict[str, Any]:
    """Ground contacts of each swing foot (:func:`~myosuite.biomechanics.rollout_record.swing_contacts`)."""
    from myosuite.biomechanics import rollout_record as rr  # noqa: PLC0415

    bw = rep.body_mass * G
    out: dict[str, Any] = {}
    for s in "rl":
        fz = np.abs(rep.grf[s][:, 2])
        hs, to = rr.gait_events(fz, rep.t, 0.05 * bw)
        out[s] = rr.swing_contacts(fz, rep.t, hs, to, bw)
    out["definition"] = (
        "swing = toe off to the next heel strike (rollout_record.gait_events); contact = "
        "vertical GRF > 5 % BW in swing; force_fraction = swing samples > "
        f"{rr.SWING_FLOOR_BW:g} BW outside the runs reaching the swing's ends"
    )
    return out


def emg_summary(rep: Replay, cyc: np.ndarray, cam: CamargoRef) -> dict[str, Any]:
    """Envelope-shape correlation and timing per channel against the trial's own EMG.

    ``lag_pct`` is the circular shift maximising the correlation (positive: the model is
    late); ``mean_abs_lag_ms`` converts its mean magnitude with the subject's stride time.
    """
    from myosuite.biomechanics.emg_cohort import xcorr_lag  # noqa: PLC0415

    out, used = {}, {}
    for ch, muscles in EMG_MAP.items():
        idx = [rep.names.index(n) for n in muscles if n in rep.names]
        if not idx or ch not in cam.emg:
            continue
        model = _cycle_mean(rep.activation[:, idx].mean(1), rep.t, cyc)
        shape = _peak_norm(model)
        lag, r_lag = xcorr_lag(shape, cam.emg[ch])
        out[ch] = {
            "r": _corr(shape, cam.emg[ch]),
            "rmse": _rmse(shape, cam.emg[ch]),
            "lag_pct": lag,
            "r_at_lag": r_lag,
            "model_peak_activation": float(np.max(model)),
            "model_mean_activation": float(np.mean(model)),
        }
        used[ch] = [rep.names[i] for i in idx]
    rs = [v["r"] for v in out.values() if np.isfinite(v["r"])]
    lags = [abs(v["lag_pct"]) for v in out.values() if np.isfinite(v["lag_pct"])]
    lag = float(np.mean(lags)) if lags else float("nan")
    return {"per_muscle": out, "mean_r": float(np.mean(rs)) if rs else float("nan"),
            "mean_abs_lag_pct": lag, "mean_abs_lag_ms": lag * 10.0 * cam.stride_s,
            "reference": f"{cam.subject}'s own EMG on {Path(cam.trial).name}",
            "mapping": used,
            "normalisation": "Camargo: demeaned, rectified, 2nd-order 6 Hz low-pass, "
            "cycle mean / its peak (per subject, channel); model: mean activation of "
            "the mapped muscles, cycle mean / its peak"}  # fmt: skip


def grf_summary(
    rep: Replay, cyc: np.ndarray, cam: CamargoRef | None, fwd: np.ndarray
) -> dict[str, Any]:
    """Right-foot GRF per gait cycle [BW] and its agreement with Camargo."""
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    f = rep.grf["r"]
    sign = 1.0 if np.nanmean(f[:, 2]) >= 0 else -1.0
    f = sign * f / (rep.body_mass * G)
    comps = np.stack([f[:, 2], f @ fwd, f @ right], 1)
    gm = _cycle_mean(comps, rep.t, cyc)
    out: dict[str, Any] = {"peak_vertical_bw": float(gm[:, 0].max())}
    if cam is not None:
        for i, k in enumerate(("vertical", "ap", "ml")):
            out[k] = {
                "r2": _r2(gm[:, i], cam.grf[k]),
                "rmse_bw": _rmse(gm[:, i], cam.grf[k]),
            }
        out["camargo_peak_vertical_bw"] = float(cam.grf["vertical"].max())
    return out


def plantar_summary(
    rep: Replay, cyc: np.ndarray, cam: CamargoRef | None, fwd: np.ndarray
) -> dict[str, Any]:
    """CoP progression, free moment and slip of the right foot during stance."""
    from myosuite.biomechanics import plantar as pl  # noqa: PLC0415

    found, force, torque, pos = pl.split_contact_data(rep.plantar["r"])
    fo, mo = pl.wrench_about_origin(force[:, None], torque[:, None], pos[:, None])
    cop = pl.center_of_pressure(fo, mo)
    tz = pl.free_moment(fo, mo, cop)
    vel = rep.foot["calcn_vel_r"]
    slip = pl.slip_speed(pos, rep.foot["calcn_pos_r"], vel[:, 3:], vel[:, :3], found)
    thr = 0.05 * rep.body_mass * G
    cops, tzs, slips = [], [], []
    for t0, t1 in cyc:
        st = _stance(rep.t, fo[:, 2], t0, t1, thr)
        if len(st) < 4:
            continue
        ap = cop[st] @ fwd
        ok = np.isfinite(ap)
        if ok.sum() >= 4:
            cops.append(_resample((ap[ok] - ap[ok][0]) * 100.0))
        tzs.append(np.nanmax(np.abs(tz[st])))
        slips.append(np.nanmean(slip[st]) * 100.0)
    out: dict[str, Any] = {
        "free_moment_peak_nm": float(np.mean(tzs)) if tzs else float("nan"),
        "stance_slip_mean_cm_s": float(np.mean(slips)) if slips else float("nan"),
        "stance_slip_target_cm_s": 2.0,
    }
    if cops and cam is not None and np.isfinite(cam.cop_ap_cm).all():
        model = np.mean(cops, 0)
        out["cop_progression_rmse_cm"] = _rmse(model, cam.cop_ap_cm)
        out["cop_progression_model_cm"] = float(model[-1])
        out["cop_progression_camargo_cm"] = float(cam.cop_ap_cm[-1])
    return out


def _stance_loads(rep: Replay, cyc: np.ndarray, load: np.ndarray) -> dict[str, Any]:
    """Peak and mean of *load* over each right stance, averaged over the cycles."""
    fz = np.abs(rep.grf["r"][:, 2])
    peaks, means = [], []
    for t0, t1 in cyc:
        idx = _stance(rep.t, fz, t0, t1, 0.05 * rep.body_mass * G)
        if len(idx) >= 4:
            peaks.append(float(load[idx].max()))
            means.append(float(load[idx].mean()))
    nan = float("nan")
    return {"stance_peak_bw": float(np.mean(peaks)) if peaks else nan,
            "stance_mean_bw": float(np.mean(means)) if means else nan,
            "stance_cycles": len(peaks)}  # fmt: skip


def jrf_summary(rep: Replay, cyc: np.ndarray) -> dict[str, Any]:
    """Hip, knee and ankle contact force resultants [BW]: peaks and in-vivo comparisons."""
    from myosuite.biomechanics.joint_loads import in_body_weights, resultant  # noqa: PLC0415

    bw = {k: in_body_weights(resultant(v), rep.body_mass) for k, v in rep.jrf.items()}
    out: dict[str, Any] = {}
    peaks = published_peaks()
    for joint in ("hip", "knee", "ankle"):
        cm = _cycle_mean(bw[f"{joint}_r"], rep.t, cyc)
        p1, p2 = float(cm[:35].max()), float(cm[35:66].max())
        out[joint] = {"peak_bw": float(cm.max()), "peak1_bw": p1, "peak2_bw": p2,
                      "curve_bw": [round(float(x), 4) for x in cm[::5]],
                      **_stance_loads(rep, cyc, bw[f"{joint}_r"])}  # fmt: skip
        if joint == "hip" and "hip_bergmann2016_aver75" in peaks:
            ref = peaks["hip_bergmann2016_aver75"]
            out[joint]["orthoload_bergmann2016_peak_bw"] = ref
            out[joint]["peak_ratio"] = float(cm.max()) / ref
        if joint == "knee":
            for k, v in (("peak1", p1), ("peak2", p2)):
                key = f"knee_bergmann2014_aver75_{k}"
                if key in peaks:
                    out[joint][f"orthoload_bergmann2014_{k}_bw"] = peaks[key]
                    out[joint][f"{k}_ratio"] = v / peaks[key]
            shapes = davico_knee_shapes()
            if shapes:
                ref = np.mean(list(shapes.values()), 0)
                sh = _peak_norm(cm)
                out[joint]["davico2024_shape_r"] = _corr(sh, ref)
                out[joint]["davico2024_shape_rmse"] = _rmse(sh, ref)
            et = etibia_stance_bw()
            st = []
            for t0, t1 in cyc:
                idx = _stance(
                    rep.t, np.abs(rep.grf["r"][:, 2]), t0, t1, 0.05 * rep.body_mass * G
                )
                if len(idx) >= 4:
                    st.append(_resample(bw["knee_r"][idx]))
            if st and np.isfinite(et).all():
                ms = np.mean(st, 0)
                out[joint]["etibia_gc6_stance_r"] = _corr(ms, et)
                out[joint]["etibia_gc6_stance_rmse_bw"] = _rmse(ms, et)
                out[joint]["etibia_gc6_peak_bw"] = float(et.max())
    return out


def metabolics_summary(
    rep: Replay, dt: float, basal: float, standing: dict[str, Any]
) -> dict[str, Any]:
    """Umberger 2010 and Bhargava 2004 gross power and CoT, and net power and CoT
    against the body's own *standing* muscle power (:func:`standing_reference`), both
    with the scorers' measured muscle masses."""
    from myosuite.biomechanics import metabolics as mb  # noqa: PLC0415

    fields = [f.name for f in dataclasses.fields(mb.MuscleState)]
    state = mb.MuscleState(**{k: np.stack([getattr(s[0], k) for s in rep.metabolic_state])
                              for k in fields})  # fmt: skip
    params = rep.metabolic_state[0][1]
    mass = mb.muscle_masses(rep.names, params.max_isometric_force, params.optimal_fiber_length,
                            rep.body_mass, mb.SCORING_ENERGY, require_measured=True)  # fmt: skip
    params = dataclasses.replace(params, mass=mass)
    dist = float(np.linalg.norm(rep.root[-1, :2] - rep.root[0, :2]))
    keep = (
        "ankle_deg",
        "floor_w_per_kg",
        "muscle_mass_kg",
        "residual_n",
        "max_activation",
    )
    out: dict[str, Any] = {
        "distance_m": dist, "duration_s": len(rep.t) * dt, "basal_w_per_kg": basal,
        "energy_model": dataclasses.asdict(mb.SCORING_ENERGY),
        "standing": {k: standing[k] for k in keep},
        "literature": {**LITERATURE, "net_vs_standing_power_w_per_kg": net_power_reference()},
    }  # fmt: skip
    for name, fn in (
        ("umberger2010", mb.umberger2010),
        ("bhargava2004", mb.bhargava2004),
    ):
        res = mb.integrate_metabolics(fn(state, params), dt, rep.body_mass, max(dist, 1e-9),
                                      basal_w_per_kg=basal, standing_w_per_kg=basal)  # fmt: skip
        muscle = float(res.muscle_energy_j / (rep.body_mass * res.duration_s))
        net = muscle - float(standing[name])
        o = {
            "gross_power_w_per_kg": float(res.gross.power_w_per_kg),
            "muscle_power_w_per_kg": muscle,
            "standing_muscle_power_w_per_kg": float(standing[name]),
            "net_vs_standing_power_w_per_kg": net,
        }
        if dist > 0.5:
            o["gross_cot_j_per_kg_m"] = float(res.gross.cot_j_per_kg_m)
            o["net_vs_standing_cot_j_per_kg_m"] = net * res.duration_s / dist
        out[name] = o
    return out


def analyse(env: Any, ro: Rollout, report: Report, cam: CamargoRef | None,
            t0: float | None, basal: float, standing: dict[str, Any] | None,
            keep: dict[str, Replay] | None = None) -> dict[str, Any]:  # fmt: skip
    """Every metric of one rollout (with *keep*, its recording replay is stored there;
    *standing*: :func:`standing_reference` of the env, ``None``: no metabolics)."""
    b = ro.backend
    rep = replay(env, ro, record=keep is not None)
    if keep is not None:
        keep[b] = rep
    fwd = _forward_axis(rep, env)
    out: dict[str, Any] = {
        "tracking": tracking_summary(rep, ro, env),
        "effort": {"mean_sq_activation": float(rep.effort_act.mean()),
                   "wasted_torque_n_m_per_kg": float(rep.wasted_torque.mean())},
        "body_mass_kg": rep.body_mass,
    }  # fmt: skip
    if ro.overflow is not None:
        out["warp_buffers"] = ro.overflow
    if standing is None:
        report.missing("metabolics", b, "the measured muscle volumes (Handsfield 2014) "
                       "are not under the reference-data root")  # fmt: skip
    else:
        out["metabolics"] = metabolics_summary(rep, ro.dt, basal, standing)
        if out["metabolics"]["distance_m"] <= 0.5:
            report.missing("cot", b, "the root travelled <= 0.5 m: CoT undefined")
    out["swing_contacts"] = swing_contact_summary(rep)
    cyc, src = gait_cycles(rep, cam, t0)
    out["gait_cycles"] = {"n": len(cyc), "source": src}
    if not len(cyc):
        for k in ("emg", "grf", "cop", "free_moment", "slip", "jrf_curves"):
            report.missing(
                k,
                b,
                "no complete right gait cycle in the rollout (and no "
                "Camargo events mapped through a clip t0)",
            )
        if rep.jrf is not None:
            from myosuite.biomechanics.joint_loads import in_body_weights, resultant  # noqa: PLC0415

            out["jrf_peaks_bw"] = {k: float(in_body_weights(resultant(v), rep.body_mass).max())
                                   for k, v in rep.jrf.items()}  # fmt: skip
        else:
            report.missing("jrf", b, "no joint-load sensors (enable_jrf_sensors=False)")
        return out
    if cam is None:
        report.missing("emg", b, "no Camargo trial for this clip")
        report.missing("grf_vs_camargo", b, "no Camargo trial for this clip")
    else:
        out["emg"] = emg_summary(rep, cyc, cam)
    out["grf"] = grf_summary(rep, cyc, cam, fwd)
    if rep.plantar is None:
        for k in ("cop", "free_moment", "slip"):
            report.missing(
                k,
                b,
                "no plantar sensors (enable_jrf_sensors=False or "
                "jrf_sensor_groups without 'plantar')",
            )
    else:
        out["plantar"] = plantar_summary(rep, cyc, cam, fwd)
        report.missing(
            "free_moment_vs_camargo",
            b,
            "Camargo's plate moments have an "
            "undocumented reference point (dataset README)",
        )
    if rep.jrf is None:
        report.missing("jrf", b, "no joint-load sensors (enable_jrf_sensors=False)")
    else:
        out["jrf"] = jrf_summary(rep, cyc)
        report.missing(
            "davico2024_peak_bw",
            b,
            "Davico 2024 forces are in N and the "
            "subject masses are not staged; only the curve shape is compared",
        )
        report.missing(
            "ankle_jrf_vs_in_vivo", b, "no in-vivo ankle contact force is staged"
        )
    return out


def agreement(cpu: Rollout, mj: Rollout, env: Any) -> dict[str, Any]:
    """CPU vs mjlab playback of the same policy and clip."""
    n = min(len(cpu.frame), len(mj.frame))
    info = env.unwrapped.info
    dq = np.abs(cpu.qpos[:n, info.indep_qadr] - mj.qpos[:n, info.indep_qadr]).max(1)
    adr = info.root_qadr
    dr = np.linalg.norm(
        cpu.qpos[:n, adr : adr + 3] - mj.qpos[:n, adr : adr + 3], axis=1
    )
    do = np.abs(cpu.obs[: n + 1] - mj.obs[: n + 1]).max(1)
    rr = np.abs(cpu.reward[:n] - mj.reward[:n])
    div = np.flatnonzero((dq > 0.1) | (dr > 0.05))
    return {
        "steps_compared": n,
        "cpu_steps": len(cpu.frame), "mjlab_steps": len(mj.frame),
        "max_joint_diff_rad_first10": float(dq[:10].max()) if n else float("nan"),
        "max_joint_diff_rad": float(dq.max()) if n else float("nan"),
        "max_root_pos_diff_m": float(dr.max()) if n else float("nan"),
        "max_obs_diff": float(do.max()),
        "max_obs_diff_first10": float(do[:11].max()),
        "obs_diff_reset": float(do[0]),
        "max_reward_abs_diff": float(rr.max()) if n else float("nan"),
        "mean_reward_rel_diff": float(rr.sum() / max(np.abs(cpu.reward[:n]).sum(), 1e-12)),
        "divergence_time_s": float((div[0] + 1) * cpu.dt) if len(div) else None,
        "divergence_rule": "first step with an independent joint > 0.1 rad or the root "
        "> 5 cm apart",
        "same_termination": cpu.terminated == mj.terminated,
    }  # fmt: skip


# --------------------------------------------------------------------------- rollout files

ROLLOUT_FIELDS: dict[str, str] = {
    "format_version": "int, rollout_record.FORMAT_VERSION",
    "backend, env_id, env_model, clip, policy": "str: backend that produced the states, "
    "task, compiled body name, reference clip path, policy label",
    "body_json, provenance_json": "str (JSON): FullbodyV2SpecConfig fields (or null), "
    "git commit and package versions",
    "field_docs": "str (JSON): this table",
    "ctrl_dt, sample_rate_hz": "s, Hz: control step (one sample per step) and 1/ctrl_dt",
    "terminated": "bool: the failure rule ended the rollout",
    "body_mass_kg": "kg, mj_getTotalmass",
    "leg_length_m": "m, hip-joint-centre height above the right sole in qpos0 "
    "(rollout_record.leg_length)",
    "gravity": "(3,) m/s^2, world frame",
    "forward_axis": "(3,) unit vector of the clip's net horizontal root displacement",
    "time": "(T,) s from the clip start; state k is after control step k+1, t = (k+1) ctrl_dt",
    "ref_frame, ref_time": "(T,) reference frame each state is compared with, and its "
    "clip time ref_frame * ctrl_dt [s] (clip resampled to ctrl_dt, linear/slerp)",
    "qpos_names, qpos": "(nq,), (T, nq): generalised positions (m, rad; free joint "
    "position world frame and quaternion w-x-y-z; see rollout_record.joint_coordinate_names)",
    "dof_names, qvel, qacc": "(nv,), (T, nv): velocities (m/s, rad/s; free joint linear "
    "world frame, angular body frame) and mj_forward accelerations",
    "ref_qpos, ref_qvel": "(T, nq), (T, nv): reference kinematics at ref_frame (joint "
    "angles not clipped to the joint ranges; coupled joints projected)",
    "muscle_names": "(M,) actuator names; every actuator is a tendon-driven muscle",
    "excitation": "(T, M) data.ctrl, the excitation applied after the env's action map",
    "activation": "(T, M) muscle activation in [0, 1]",
    "mtu_length, mtu_velocity": "(T, M) m, m/s: musculotendon (actuator = tendon) length "
    "and its rate, lengthening positive",
    "fiber_length, fiber_velocity": "(T, M) m, m/s (lengthening positive). Native MuJoCo "
    "muscles have a rigid tendon and no pennation: fiber length = mtu_length - "
    "tendon_slack_length, fiber velocity = mtu_velocity. Elastic muscles: their own "
    "fiber state (physics.elastic_muscle.fiber_state)",
    "tendon_force": "(T, M) N, -actuator_force (tension positive)",
    "active_fiber_force, passive_fiber_force": "(T, M) N along the fiber, tension "
    "positive (mju_muscleGain * act and mju_muscleBias for native muscles); rigid native "
    "muscles: active + passive = tendon_force",
    "active_force_length": "(T, M) f_L, 1 at the optimal fiber length",
    "pennation_angle": "(T, M) rad: 0 for native MuJoCo muscles",
    "max_isometric_force, optimal_fiber_length, tendon_slack_length, "
    "max_contraction_velocity": "(M,) N, m, m, optimal lengths/s (native muscles: "
    "tendon_slack_length = lengthrange[0] - range[0] * optimal_fiber_length)",
    "rigid_tendon": "(M,) bool",
    "moment_arm_index, moment_arm": "(P, 2) [muscle, dof] pairs nonzero at some step, "
    "(T, P) moment arms -dl/dq in m (hinge) or dimensionless (slide); "
    "qfrc_muscle[:, j] = sum over pairs (i, j) of moment_arm * tendon_force[:, i]",
    "qfrc_muscle": "(T, nv) N m or N: qfrc_actuator, the joint torques of all muscles",
    "qfrc_passive": "(T, nv) joint and tendon springs/dampers (ligaments included)",
    "qfrc_limit, qfrc_equality, qfrc_friction, qfrc_contact": "(T, nv) qfrc_constraint "
    "split by constraint type (joint/tendon limits, joint couplings, friction loss, "
    "contacts); they sum to qfrc_constraint",
    "qfrc_bias": "(T, nv) Coriolis, centrifugal and gravity forces",
    "joint_torque_net": "(T, nv) net joint torque by inverse dynamics with the recorded "
    "contacts as external loads: M qacc + qfrc_bias - qfrc_contact (root rows: residual)",
    "joint_torque_internal": "(T, nv) sum of the internal forces: qfrc_muscle + "
    "qfrc_passive + qfrc_limit + qfrc_equality + qfrc_friction (root rows zero). It "
    "differs from joint_torque_net by the implicit terms of the discrete integrator "
    "(qacc is the acceleration the step applies)",
    "grf_r, grf_l": "(T, 3) N, world frame: force of the ground on the foot (talus "
    "subtree), from the MuJoCo contacts (rollout_record.ground_contact_wrench)",
    "grf_moment_r, grf_moment_l": "(T, 3) N m about the world origin",
    "cop_r, cop_l": "(T, 3) m: centre of pressure on z = 0, NaN when Fz < 10 N",
    "free_moment_r, free_moment_l": "(T,) N m: vertical moment about the CoP, NaN as CoP",
    "heel_strike_r, toe_off_r, heel_strike_l, toe_off_l": "(K,) s: gait events "
    "(gait_event_method)",
    "gait_event_method": "str: how the events were detected",
    "gait_cycles_r": "(K, 2) s: right heel strike to the next, 0.6-2.0 s (the report's cycles)",
    "jrf_<cut>_force, jrf_<cut>_torque": "(T, 3) N, N m: joint contact force/moment the "
    "parent applies to the child, child-body frame (x anterior, y superior, z right); "
    "only with the joint-load sensors",
    "absent": "(n,) str: fields of this table not in the file and why",
}
"""The ``--save-rollout`` file contract (key -> shape, units, meaning)."""


def rollout_arrays(
    env: Any, ro: Rollout, rep: Replay, meta: dict[str, Any]
) -> dict[str, Any]:
    """The ``--save-rollout`` arrays of one backend (:data:`ROLLOUT_FIELDS`)."""
    from myosuite.biomechanics import plantar as pl  # noqa: PLC0415
    from myosuite.biomechanics import rollout_record as rr  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    u = env.unwrapped
    m, info, x = u.model, u.info, rep.extra
    f = ro.frame.astype(int)
    reference: dict[str, Any] = {}
    if hasattr(u, "motion"):
        fr = u.motion.frames
        ref_q = fr["reset_qpos"][f].astype(float)
        ref_v = fr["reset_qvel"][f].astype(float)
        ref_q[:, info.joint_qadr] = fr["joint_pos"][f]
        ref_v[:, info.joint_dadr] = fr["joint_vel"][f]
        reference = {"ref_frame": f, "ref_time": f * ro.dt,
                     "ref_qpos": ref_q, "ref_qvel": ref_v}  # fmt: skip
    qn, vn = rr.joint_coordinate_names(m)
    ms = [s[0] for s in rep.metabolic_state]
    params = rep.metabolic_state[0][1]
    ids = np.flatnonzero((m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE)
                         | em.elastic_actuator_mask(m))  # fmt: skip
    if len(ids) != m.nu:
        raise ValueError("every actuator must be a muscle")

    def stack(k: str) -> np.ndarray:
        return np.stack([getattr(s, k) for s in ms])

    elastic = em.elastic_actuator_mask(m)
    gp, lr = m.actuator_gainprm, m.actuator_lengthrange
    slack = lr[:, 0] - gp[:, 0] * params.optimal_fiber_length
    rigid = ~elastic
    penn = np.zeros((len(f), m.nu))
    if elastic.any():
        ep = em.ElasticMuscleParams.from_model(m, np.flatnonzero(elastic))
        slack[elastic] = ep.l_ts
        rigid[elastic] = ep.rigid
        lm = stack("fiber_length")[:, elastic] / ep.l_opt
        penn[:, elastic] = np.arccos(np.clip(em.cos_pennation(lm, ep), -1.0, 1.0))
    arms = x["moment_arms"]
    pairs = np.argwhere(np.abs(arms).max(0) > 0)
    cons = ("limit", "equality", "friction")
    net = x["qfrc_actuator"] + x["qfrc_passive"] + sum(x[f"qfrc_{c}"] for c in cons)
    out: dict[str, Any] = {
        "format_version": rr.FORMAT_VERSION, **meta,
        "field_docs": json.dumps(ROLLOUT_FIELDS),
        "ctrl_dt": ro.dt, "sample_rate_hz": 1.0 / ro.dt, "terminated": ro.terminated,
        "body_mass_kg": rep.body_mass, "leg_length_m": rr.leg_length(m, "r"),
        "gravity": np.array(m.opt.gravity), "forward_axis": _forward_axis(rep, env),
        "time": rep.t, **reference,
        "qpos_names": np.array(qn), "qpos": ro.qpos, "dof_names": np.array(vn),
        "qvel": ro.qvel, "qacc": x["qacc"],
        "muscle_names": np.array(rep.names), "excitation": ro.ctrl,
        "activation": rep.activation,
        "mtu_length": x["actuator_length"], "mtu_velocity": x["actuator_velocity"],
        "fiber_length": stack("fiber_length"), "fiber_velocity": stack("fiber_velocity"),
        "tendon_force": -x["actuator_force"],
        "active_fiber_force": stack("active_fiber_force"),
        "passive_fiber_force": stack("passive_fiber_force"),
        "active_force_length": stack("active_force_length"), "pennation_angle": penn,
        "max_isometric_force": params.max_isometric_force,
        "optimal_fiber_length": params.optimal_fiber_length,
        "tendon_slack_length": slack,
        "max_contraction_velocity": params.max_contraction_velocity,
        "rigid_tendon": rigid,
        "moment_arm_index": pairs, "moment_arm": arms[:, pairs[:, 0], pairs[:, 1]],
        "qfrc_muscle": x["qfrc_actuator"], "qfrc_passive": x["qfrc_passive"],
        **{f"qfrc_{c}": x[f"qfrc_{c}"] for c in (*cons, "contact")},
        "qfrc_bias": x["qfrc_bias"], "joint_torque_internal": net,
        "joint_torque_net": x["mqacc"] + x["qfrc_bias"] - x["qfrc_contact"],
    }  # fmt: skip
    for s in "rl":
        w = x[f"wrench_{s}"]
        cop = pl.center_of_pressure(w[:, :3], w[:, 3:])
        out[f"grf_{s}"], out[f"grf_moment_{s}"] = w[:, :3], w[:, 3:]
        out[f"cop_{s}"] = cop
        out[f"free_moment_{s}"] = pl.free_moment(w[:, :3], w[:, 3:], cop)
        sign = 1.0 if np.nanmean(rep.grf[s][:, 2]) >= 0 else -1.0
        hs, to = rr.gait_events(
            sign * rep.grf[s][:, 2], rep.t, 0.05 * rep.body_mass * G
        )
        out[f"heel_strike_{s}"], out[f"toe_off_{s}"] = hs, to
    out["gait_cycles_r"] = _cycles(out["heel_strike_r"])
    out["gait_event_method"] = (
        "foot contact sensor (foot_touch_<body>_force, calcaneus + toes, ground on "
        "foot) vertical force crossing 5 % body weight (rollout_record.gait_events): "
        "stance and swing runs shorter than 0.1 s merged, an event only between two "
        "phases of >= 0.1 s; heel strike = rising, toe off = falling crossing"
    )
    jrf = sorted(k for k in x if k.startswith("jrf_"))
    for k in jrf:
        out[k] = x[k]
    absent = (
        [] if jrf else ["jrf_*: no joint-load sensors (run with --measure-sensors)"]
    )
    if not reference:
        absent.append("ref_*: the task has no reference motion")
    out["absent"] = np.array(absent, dtype=str)
    return out


def save_rollouts(path: Path, rollouts: dict[str, Rollout], reps: dict[str, Replay],
                  env: Any, meta: dict[str, Any]) -> list[Path]:  # fmt: skip
    """Write ``<path stem>_<backend>.npz`` per backend; return the paths."""
    stem = path.with_suffix("") if path.suffix == ".npz" else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for b, ro in rollouts.items():
        p = stem.parent / f"{stem.name}_{b}.npz"
        np.savez_compressed(
            p, **rollout_arrays(env, ro, reps[b], {**meta, "backend": b})
        )
        out.append(p)
    return out


# --------------------------------------------------------------------------- report


def camargo_for_clip(
    clip: str, args: argparse.Namespace
) -> tuple[CamargoRef | None, float | None, str]:
    """The Camargo trial behind *clip* (metadata or ``--camargo-trial``) and frame 0's time."""
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415

    meta = read_refit_meta(clip) or {}
    trial = args.camargo_trial
    for k in ("camargo_trial", "trial_dir", "source_dir", "source_file", "source"):
        if trial is None and isinstance(meta.get(k), str):
            p = Path(meta[k])
            p = p if p.is_dir() else p.parent
            if (p / "emg_data.csv").is_file():
                trial = str(p)
    if trial is None:
        return None, None, "clip metadata names no Camargo trial (pass --camargo-trial)"
    trial_p = Path(trial)
    subject = meta.get("subject") or next(
        (s for s in trial_p.parts if re.fullmatch(r"AB\d\d", s)), None
    )
    speed = (
        args.speed
        or meta.get("speed_mps")
        or meta.get("speed")
        or meta.get("belt_speed_mps")
    )
    if speed is None:
        m = re.search(r"speed(\d+)", trial_p.name)
        speed = int(m.group(1)) / 100 if m else None
    if subject is None or speed is None:
        return None, None, f"cannot tell subject/speed of {trial}"
    t0 = args.camargo_t0
    for k in ("header_time_frame0_s", "header_t0", "camargo_t0", "t0"):
        if t0 is None and isinstance(meta.get(k), (int, float)):
            t0 = float(meta[k])
    return camargo_reference(trial_p, str(subject), float(speed)), t0, ""


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 6)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def provenance() -> dict[str, Any]:
    """Git commit and package versions."""
    from importlib import metadata  # noqa: PLC0415

    root = Path(__file__).resolve().parents[1]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=False).stdout.strip()  # fmt: skip
    vers = {}
    for pkg in ("mujoco", "mujoco-warp", "mjlab", "myo-sim", "torch"):
        try:
            vers[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            vers[pkg] = None
    return {"git_commit": sha, "versions": vers}


def _fmt(x: Any, spec: str) -> str:
    """*x* formatted with *spec*, or ``n/a`` for a missing value."""
    return "n/a" if x is None else format(x, spec)


def markdown(rep: dict[str, Any]) -> str:
    """A short human summary of the report."""
    lines = [f"# Biomechanics evaluation ({rep['policy']['label']})", ""]
    for b, r in rep["backends"].items():
        tr = r["tracking"]
        lines += [f"## {b}", "",
                  f"- tracking: MPJPE {_fmt(tr['mpjpe_mm'], '.1f')} mm, joint RMSE "
                  f"{_fmt(tr['joint_rmse_deg'], '.1f')} deg, {tr['steps']}/{tr['clip_steps']} steps, "
                  f"tracked to end {tr['tracked_to_end']}",
                  f"- effort: mean a^2 {_fmt(r['effort']['mean_sq_activation'], '.4f')}, wasted "
                  f"torque {_fmt(r['effort']['wasted_torque_n_m_per_kg'], '.3f')} N m/kg"]  # fmt: skip
        met = r.get("metabolics")
        if met:
            mb = met["umberger2010"]
            ref = met["literature"]["net_vs_standing_power_w_per_kg"]
            lit = (
                "n/a"
                if ref is None
                else f"{ref['mean']:.2f} +/- {ref['sd']:.2f} at {ref['speed_m_per_s']} m/s"
            )
            lines.append(f"- Umberger 2010 ({met['energy_model']['muscle_mass']} masses): gross "
                         f"{_fmt(mb['gross_power_w_per_kg'], '.2f')} W/kg (lit. {LITERATURE['gross_power_w_per_kg']}), "
                         f"net vs standing {_fmt(mb['net_vs_standing_power_w_per_kg'], '.2f')} W/kg "
                         f"(standing {_fmt(mb['standing_muscle_power_w_per_kg'], '.2f')}; measured net {lit})")  # fmt: skip
        sc = r.get("swing_contacts")
        if sc:
            lines.append("- swing contacts (> 5 % BW): " + "; ".join(
                f"{s} {sc[s]['n_contacts']} in {sc[s]['n_swings']} swings "
                f"({sc[s]['n_swings_with_contact']} with one), median peak "
                f"{_fmt(sc[s]['peak_bw_median'], '.2f')} BW, swing time with force "
                f"{_fmt(sc[s]['force_fraction'], '.1%')}" for s in "rl"))  # fmt: skip
        if "emg" in r:
            lines.append(f"- EMG mean r {_fmt(r['emg']['mean_r'], '.2f')}")
        if "grf" in r and "vertical" in r["grf"]:
            g = r["grf"]["vertical"]
            lines.append(
                f"- vertical GRF R^2 {_fmt(g['r2'], '.2f')}, RMSE {_fmt(g['rmse_bw'], '.3f')} BW"
            )
        if "jrf" in r:
            lines.append(f"- hip peak {_fmt(r['jrf']['hip']['peak_bw'], '.2f')} BW, knee peak "
                         f"{_fmt(r['jrf']['knee']['peak_bw'], '.2f')} BW, ankle peak "
                         f"{_fmt(r['jrf']['ankle']['peak_bw'], '.2f')} BW")  # fmt: skip
        lines.append("")
    if "agreement" in rep:
        a = rep["agreement"]
        lines += ["## CPU vs mjlab", "",
                  f"- max joint diff (first 10 steps) {_fmt(a['max_joint_diff_rad_first10'], '.2e')} rad, "
                  f"obs diff (first 10 steps) {_fmt(a['max_obs_diff_first10'], '.2e')}, "
                  f"divergence at {a['divergence_time_s']} s", ""]  # fmt: skip
    lines += ["## Not computable", ""]
    lines += [
        f"- {n['backend']}: {n['metric']}: {n['reason']}" for n in rep["not_computable"]
    ]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in rep["limitations"]]
    return "\n".join(lines) + "\n"


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run the evaluation of *args* and return the report."""
    fields = json.loads(args.body_json) if args.body_json else None
    if args.measure_sensors:
        fields = {**(fields or {}), "enable_jrf_sensors": True}
    model, body = body_config(args.model, fields)
    kw = task_kwargs(str(args.clip), model, body, not args.no_termination)
    loaded, ctrl_dt = None, None
    if args.policy_loader:
        loaded = external_policy(args.policy_loader, args.policy, args.device)
        kw["preset"] = loaded["preset"]
        kw["overrides"] = {**kw["overrides"], **loaded["overrides"]}
        ctrl_dt = loaded["ctrl_dt"]
    report = Report()
    pd_only = args.baseline == "reference-pd" and not args.policy
    # The mjlab twin is built before the CPU env: a CPU env with elastic muscles
    # installs process-global mjcb_act_* callbacks that break later spec compiles.
    mj_env = None
    if args.policy or (args.backend in ("mjlab", "both") and not pd_only):
        mj_env = make_mjlab_env(kw, args.device, ctrl_dt)
    cpu_env = make_cpu_env(kw, ctrl_dt)
    nu = cpu_env.unwrapped.model.nu
    if loaded is not None:
        env_model = cpu_env.unwrapped.model_name
        accepted = trained_body_models(env_model, body, args.measure_sensors)
        if loaded["model"] not in accepted:
            raise ValueError(
                f"{args.policy} was trained on {loaded['model']!r}, the env is "
                f"{env_model!r} (--model / --body-json / --measure-sensors)"
            )
        policy, label = loaded["policy"], args.policy
    elif args.policy:
        policy, label = checkpoint_policy(args.policy, mj_env, args.device), args.policy
    elif args.baseline == "reference-pd":
        policy, label = (
            reference_pd_policy(),
            "NOT A TRAINED POLICY: reference-pd baseline",
        )
    else:
        policy, label = (
            zero_policy(nu),
            "NOT A TRAINED POLICY: zero-excitation baseline",
        )
    clip_steps = int(cpu_env.unwrapped.motion.clip_len[0]) - 1
    steps = clip_steps if args.seconds is None else min(
        clip_steps, int(round(args.seconds / cpu_env.unwrapped._ctrl_dt)))  # fmt: skip
    cam, t0, why = camargo_for_clip(str(args.clip), args)
    if cam is None:
        report.missing("camargo_reference", "all", why)
    rollouts: dict[str, Rollout] = {}
    if args.backend in ("cpu", "both"):
        rollouts["cpu"] = rollout_cpu(cpu_env, policy, steps)
    if args.backend in ("mjlab", "both"):
        if pd_only:
            report.missing(
                "mjlab", "mjlab", "the reference-pd baseline runs on the CPU only"
            )
        else:
            rollouts["mjlab"] = rollout_mjlab(mj_env, policy, steps)
    keep: dict[str, Replay] | None = {} if args.save_rollout else None
    standing = standing_reference(cpu_env)
    backends = {b: analyse(cpu_env, ro, report, cam, t0, args.basal, standing, keep)
                for b, ro in rollouts.items()}  # fmt: skip
    if net_power_reference() is None:
        report.missing("net_power_reference", "all",
                       "the Baček 2024 dataset is not under the reference-data root")  # fmt: skip
    body_dict = dataclasses.asdict(body) if body is not None else None
    if keep is not None:
        meta = {"env_id": ENV_ID, "env_model": cpu_env.unwrapped.model_name,
                "clip": str(args.clip), "policy": label,
                "body_json": json.dumps(_jsonable(body_dict)),
                "provenance_json": json.dumps(provenance())}  # fmt: skip
        for p in save_rollouts(args.save_rollout, rollouts, keep, cpu_env, meta):
            print(f"rollout: {p}")
    out: dict[str, Any] = {
        "policy": {"label": label, "trained": bool(args.policy),
                   "loader": args.policy_loader},
        "config": {"env_id": ENV_ID, "model": args.model, "env_model": cpu_env.unwrapped.model_name,
                   "trained_model": None if loaded is None else loaded["model"],
                   "measure_sensors": args.measure_sensors,
                   "body": body_dict, "clip": str(args.clip), "ctrl_dt_s": cpu_env.unwrapped._ctrl_dt,
                   "steps_requested": steps, "early_termination": not args.no_termination,
                   **provenance()},
        "camargo": None if cam is None else {
            "trial": cam.trial, "subject": cam.subject, "mass_kg": cam.mass,
            "speed_m_per_s": cam.speed, "cycles": cam.n_cycles, "stance_fraction": cam.stance_frac,
            "stride_s": cam.stride_s, "cadence_steps_min": 120.0 / cam.stride_s,
            "clip_t0_s": t0},
        "units": UNITS,
        "backends": backends,
    }  # fmt: skip
    if {"cpu", "mjlab"} <= set(rollouts):
        out["agreement"] = agreement(rollouts["cpu"], rollouts["mjlab"], cpu_env)
    out["not_computable"] = report.not_computable
    out["limitations"] = LIMITATIONS
    # Closing the CPU env releases its share of the elastic-muscle callbacks.
    cpu_env.close()
    if mj_env is not None:
        mj_env.close()
    return _jsonable(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--policy", help="RSL-RL checkpoint (.pt) trained on the mjlab twin"
    )
    src.add_argument("--baseline", choices=("zero", "reference-pd"))
    p.add_argument(
        "--policy-loader",
        default=None,
        help="MODULE:FUNCTION loading --policy (another training project's checkpoints)",
    )
    p.add_argument(
        "--model",
        default="myofullbody_v2",
        choices=("myofullbody_v2", "myofullbody_v2_native"),
    )
    p.add_argument(
        "--body-json",
        default=None,
        help="FullbodyV2SpecConfig fields as JSON (applied to --model's config)",
    )
    p.add_argument(
        "--measure-sensors",
        action="store_true",
        help="add the joint-load and plantar sensors (enable_jrf_sensors) to the "
        "body; a policy trained on the body without them is accepted",
    )
    p.add_argument("--clip", required=True, type=Path)
    p.add_argument("--backend", default="cpu", choices=("cpu", "mjlab", "both"))
    p.add_argument(
        "--seconds", type=float, default=None, help="default: the whole clip"
    )
    p.add_argument(
        "--no-termination",
        action="store_true",
        help="disable the failure rule (roll out the whole window)",
    )
    p.add_argument("--camargo-trial", default=None)
    p.add_argument(
        "--camargo-t0",
        type=float,
        default=None,
        help="Camargo Header time of the clip's frame 0 [s]",
    )
    p.add_argument("--speed", type=float, default=None)
    p.add_argument(
        "--basal",
        type=float,
        default=1.2,
        help="basal rate for gross energy [W/kg] (Umberger 2003 / OpenSim: 1.2)",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--save-rollout",
        type=Path,
        default=None,
        metavar="PATH",
        help="also write each backend's replayed rollout to <PATH>_<backend>.npz "
        "(.npz suffix dropped): states, muscle states and forces, joint torques, "
        "ground reaction wrench, gait events, reference kinematics and (with sensors) "
        "joint contact forces; see the module docstring and ROLLOUT_FIELDS",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    report = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    args.out.with_suffix(".md").write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
