# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-subject muscle strength calibration to dynamometer torque curves with CMA-ES.

Fits log multipliers of peak force (``k_F``) and optimal fiber length (``k_L``) per
functional muscle group (default) or per muscle so that the model's maximal voluntary
joint torques match target torque-angle(-velocity) curves.

**Dynamometer model.** Each sample is one joint at one angle (and optionally one
angular velocity), the other joints at a stated posture, the root at ``qpos0``. The
body is held: only the muscle generalised force along the tested joint is evaluated
(the straps and seat react everything else), coupled joints follow the tested joint
(``project_joint_couplings``), and gravity is excluded (dynamometer torques are
gravity corrected). Joint springs, damping and ligaments (``qfrc_passive``) are
added when the protocol says so (human data), not for muscle-only targets (OpenSim
tables).

**Maximal activation.** Agonists (``direction * r > 0``, ``r = -dL/dq`` along the
coupled joint direction) at activation 1, everything else at 0, at the starting
parameters; or every muscle at 1 (``activation="all"``). This is the definition of
the OpenSim tables' ``torque_max_positive/negative`` (agonists by sign of moment
arm) and of :func:`myosuite.biomechanics.calibration.max_joint_torque`.

**Evaluator.** Moment arms, MTU lengths and velocities depend only on the pose, so
they are computed once with MuJoCo (:func:`probe_protocol`). Rigid-tendon MuJoCo
muscles are then a closed-form function of the parameters
(``T = k_F F0 (a f_L(L) f_V(V) + f_P(L))``, MuJoCo's ``mju_muscleGain/Bias``), which
:class:`TorqueEvaluator` evaluates for a whole population at once in torch.
Elastic-tendon muscles (:mod:`myosuite.physics.elastic_muscle`) are solved for static
fiber equilibrium by vectorised bisection, as ``isometric_state`` does.
:func:`torque_numpy` is the NumPy/MuJoCo oracle; :func:`torque_mj_forward` the
physics check. ``CalibrationConfig(evaluator="warp")`` evaluates the CMA-ES
population with MuJoCo Warp instead (:mod:`myosuite.biomechanics.cmaes_calibration_warp`).

**Parameters.** ``k_F`` multiplies active and passive peak force (as ``strength_factors``
does). ``k_L`` multiplies the optimal fiber length and moves the tendon slack length so
that the MTU length at optimal fiber length is unchanged
(:func:`myosuite.core.muscle_strength.scaled_lengthrange`; elastic muscles:
``l_ts' = l_ts + (1 - k_L) l_opt cos(alpha_0)``). The objective is the negative log
posterior ``0.5 Σ w (Δτ / (σ_τ s))² + 0.5 Σ (θ / σ_θ)²`` with ``s`` the peak target of
the sample's curve, i.e. a relative torque error with a Gaussian prior on the log
multipliers centred on the starting model.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch

from myosuite.biomechanics.cmaes import (
    CMAESConfig,
    CMAESResult,
    default_popsize,
    minimize,
)
from myosuite.biomechanics.parity_contracts import jsonable
from myosuite.core.muscle_strength import (
    scale_optimal_fiber_length,
    scaled_lengthrange,
)
from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
_SIDE = re.compile(r"_(r|l)$")

# --------------------------------------------------------------------------- protocol


@dataclass(frozen=True)
class TorqueSample:
    """One maximal-effort dynamometer sample.

    Attributes:
        joint: Tested independent hinge (or slide) joint.
        angle: Joint position [rad, or m for slides].
        direction: ``+1`` effort along the joint's positive axis, ``-1`` against it.
        torque: Target signed torque along the joint axis [N m]; ``None`` when only
            predicting.
        velocity: Prescribed joint velocity [rad/s], positive along the axis
            (``0`` isometric).
        posture: Other joints held at these positions [rad or m]; applied after the
            protocol's posture.
        weight: Weight of the sample in the objective.
        curve: Label of the curve the sample belongs to (normalisation and reports);
            default ``"<joint><+|->@<posture key>"``.
    """

    joint: str
    angle: float
    direction: int
    torque: float | None = None
    velocity: float = 0.0
    posture: Mapping[str, float] = field(default_factory=dict)
    weight: float = 1.0
    curve: str = ""

    def __post_init__(self) -> None:
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        if not self.weight >= 0:
            raise ValueError("weight must be non-negative")

    @property
    def label(self) -> str:
        """The curve label."""
        if self.curve:
            return self.curve
        sign = "+" if self.direction > 0 else "-"
        pose = ",".join(f"{k}={v:.3g}" for k, v in sorted(self.posture.items()))
        vel = f"@{self.velocity:.3g}rad/s" if self.velocity else ""
        return f"{self.joint}{sign}{vel}[{pose}]"


@dataclass(frozen=True)
class Protocol:
    """A set of dynamometer samples and how the body is held.

    Attributes:
        samples: The samples.
        posture: Base posture of every sample (joint name -> position).
        include_joint_passive: Add joint springs, damping and ligament forces
            (``qfrc_passive`` along the tested direction) to the muscle torque.
        activation: ``"agonist"`` (agonists at 1, others at 0) or ``"all"``.
        muscles: Actuators whose force counts; ``None`` counts every muscle.
        name: Free-text name.
        active_only: Targets are active torques: the model torque is that of the
            activation pattern minus that of zero activation (no joint passive),
            as when a dynamometer protocol subtracts a passive sweep.
    """

    samples: tuple[TorqueSample, ...]
    posture: Mapping[str, float] = field(default_factory=dict)
    include_joint_passive: bool = False
    activation: Literal["agonist", "all"] = "agonist"
    muscles: tuple[str, ...] | None = None
    name: str = ""
    active_only: bool = False

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("a protocol needs at least one sample")
        if self.active_only and self.include_joint_passive:
            raise ValueError("active_only excludes include_joint_passive")
        if self.activation not in ("agonist", "all"):
            raise ValueError("activation must be 'agonist' or 'all'")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Protocol:
        """Build from the JSON form (angles in ``*_deg`` or ``*_rad`` keys).

        Sample keys: ``joint``, ``angle_deg``/``angle_rad``, ``direction``,
        ``torque_nm``, ``velocity_deg_s``/``velocity_rad_s``, ``posture_deg``/
        ``posture_rad``, ``weight``, ``curve``. Top level: ``samples``,
        ``posture_deg``/``posture_rad``, ``include_joint_passive``, ``activation``,
        ``muscles``, ``name``, ``active_only``.
        """

        def angle(d: Mapping[str, Any], key: str, suffix: str = "") -> float:
            if f"{key}_rad{suffix}" in d:
                return float(d[f"{key}_rad{suffix}"])
            if f"{key}_deg{suffix}" in d:
                return math.radians(float(d[f"{key}_deg{suffix}"]))
            return 0.0

        def posture(d: Mapping[str, Any]) -> dict[str, float]:
            out = {k: float(v) for k, v in d.get("posture_rad", {}).items()}
            out.update(
                {k: math.radians(float(v)) for k, v in d.get("posture_deg", {}).items()}
            )
            return out

        samples = tuple(
            TorqueSample(
                joint=s["joint"],
                angle=angle(s, "angle"),
                direction=int(s["direction"]),
                torque=None if s.get("torque_nm") is None else float(s["torque_nm"]),
                velocity=angle(s, "velocity", "_s"),
                posture=posture(s),
                weight=float(s.get("weight", 1.0)),
                curve=str(s.get("curve", "")),
            )
            for s in raw["samples"]
        )
        muscles = raw.get("muscles")
        return cls(
            samples=samples,
            posture=posture(raw),
            include_joint_passive=bool(raw.get("include_joint_passive", False)),
            activation=raw.get("activation", "agonist"),
            muscles=None if muscles is None else tuple(muscles),
            name=str(raw.get("name", "")),
            active_only=bool(raw.get("active_only", False)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Protocol:
        """Read :meth:`from_dict`'s form from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        """The JSON form (radians)."""
        return {
            "name": self.name,
            "posture_rad": dict(self.posture),
            "include_joint_passive": self.include_joint_passive,
            "active_only": self.active_only,
            "activation": self.activation,
            "muscles": None if self.muscles is None else list(self.muscles),
            "samples": [
                {
                    "joint": s.joint,
                    "angle_rad": s.angle,
                    "direction": s.direction,
                    "torque_nm": s.torque,
                    "velocity_rad_s": s.velocity,
                    "posture_rad": dict(s.posture),
                    "weight": s.weight,
                    "curve": s.label,
                }
                for s in self.samples
            ],
        }

    def with_torques(self, torques: Sequence[float]) -> Protocol:
        """This protocol with the target torques replaced (e.g. synthetic data)."""
        if len(torques) != len(self.samples):
            raise ValueError("one torque per sample")
        return dataclasses.replace(
            self,
            samples=tuple(
                dataclasses.replace(s, torque=float(t), curve=s.label)
                for s, t in zip(self.samples, torques, strict=True)
            ),
        )


# --------------------------------------------------------------------------- geometry


def muscle_mask(model: mujoco.MjModel) -> np.ndarray:
    """Native (``mjGAIN_MUSCLE``) and elastic muscle actuators."""
    return (
        model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    ) | em.elastic_actuator_mask(model)


@dataclass(frozen=True)
class ProtocolGeometry:
    """Pose-only quantities of a protocol on a model (NumPy, float64).

    ``S`` samples, ``M`` muscles (those with a nonzero moment arm in some sample).

    Attributes:
        muscles: ``(M,)`` actuator ids.
        names: ``(M,)`` actuator names.
        arm: ``(S, M)`` moment arm ``r = -dL/dq`` along the coupled direction [m].
        length: ``(S, M)`` MTU (actuator) length [m].
        velocity: ``(S, M)`` MTU velocity [m/s].
        activation: ``(S, M)`` activation pattern (0 or 1).
        fixed: ``(S,)`` parameter-independent torque (joint passive) [N m].
        target: ``(S,)`` target torque [N m] (NaN where absent).
        weight: ``(S,)`` sample weights.
        scale: ``(S,)`` peak ``|target|`` of the sample's curve [N m].
        curves: ``(S,)`` curve labels.
        joints: ``(S,)`` tested joints.
        angles: ``(S,)`` tested joint positions.
        velocities: ``(S,)`` joint velocities [rad/s].
        directions: ``(S,)`` effort directions.
        qpos: ``(S, nq)`` coupling-projected postures.
        qdir: ``(S, nv)`` coupled joint directions.
        gainprm: ``(M, 10)`` gain parameters.
        biasprm: ``(M, 10)`` bias parameters.
        lengthrange: ``(M, 2)`` actuator length ranges [m].
        elastic: ``(M,)`` elastic-muscle mask.
        dynprm: ``(M, 10)`` dynamics parameters (elastic layout where elastic).
        active_only: Torques are pattern minus zero activation.
    """

    muscles: np.ndarray
    names: tuple[str, ...]
    arm: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    activation: np.ndarray
    fixed: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    scale: np.ndarray
    curves: tuple[str, ...]
    joints: tuple[str, ...]
    angles: np.ndarray
    velocities: np.ndarray
    directions: np.ndarray
    qpos: np.ndarray
    qdir: np.ndarray
    gainprm: np.ndarray
    biasprm: np.ndarray
    lengthrange: np.ndarray
    elastic: np.ndarray
    dynprm: np.ndarray
    active_only: bool = False

    @property
    def n_samples(self) -> int:
        """``S``."""
        return int(self.arm.shape[0])

    @property
    def n_muscles(self) -> int:
        """``M``."""
        return int(self.arm.shape[1])


def _set_joint(model: mujoco.MjModel, q: np.ndarray, name: str, value: float) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"model has no joint {name!r}")
    if int(model.jnt_type[jid]) not in (_HINGE, _SLIDE):
        raise ValueError(f"{name!r} is not a hinge or slide joint")
    q[model.jnt_qposadr[jid]] = value
    return jid


def probe_protocol(
    model: mujoco.MjModel, protocol: Protocol, *, min_arm: float = 1e-6
) -> ProtocolGeometry:
    """Evaluate the pose-only quantities of every sample with MuJoCo (float64).

    Args:
        model: Compiled model (not modified).
        protocol: The protocol.
        min_arm: Muscles whose ``|r|`` stays below this in every sample are left out [m].

    Returns:
        The geometry the evaluators work on.

    Raises:
        ValueError: For unknown or dependent joints, or a muscle list naming
            non-muscles.
    """
    couplings = JointCouplings.from_model(model)
    driven = set(np.asarray(couplings.dep_qpos).tolist()) | set(
        np.asarray(couplings.locked_qpos).tolist()
    )
    is_muscle = muscle_mask(model)
    if protocol.muscles is None:
        cand = np.flatnonzero(is_muscle)
    else:
        cand = np.array([model.actuator(n).id for n in protocol.muscles], dtype=int)
        if not np.all(is_muscle[cand]):
            raise ValueError("protocol.muscles must name muscle actuators")
    data = mujoco.MjData(model)
    moment = np.zeros((model.nu, model.nv))
    q0 = model.qpos0.copy()
    project_joint_couplings(couplings, q0)
    S = len(protocol.samples)
    arm = np.zeros((S, cand.size))
    length = np.zeros((S, cand.size))
    vel = np.zeros((S, cand.size))
    fixed = np.zeros(S)
    qpos = np.zeros((S, model.nq))
    qdir = np.zeros((S, model.nv))
    for k, s in enumerate(protocol.samples):
        q = q0.copy()
        for name, v in {**protocol.posture, **s.posture}.items():
            _set_joint(model, q, name, v)
        jid = _set_joint(model, q, s.joint, s.angle)
        if int(model.jnt_qposadr[jid]) in driven:
            raise ValueError(f"{s.joint!r} is driven by a joint coupling")
        project_joint_couplings(couplings, q)
        e = np.zeros(model.nv)
        e[model.jnt_dofadr[jid]] = 1.0
        project_joint_couplings(couplings, q.copy(), e)
        data.qpos[:] = q
        data.qvel[:] = s.velocity * e
        data.act[:] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mju_sparse2dense(
            moment,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        arm[k] = -(moment[cand] @ e)
        length[k] = data.actuator_length[cand]
        vel[k] = data.actuator_velocity[cand]
        if protocol.include_joint_passive:
            fixed[k] = float(e @ data.qfrc_passive)
        qpos[k], qdir[k] = q, e
    keep = np.abs(arm).max(axis=0) >= min_arm
    ids = cand[keep]
    arm, length, vel = arm[:, keep], length[:, keep], vel[:, keep]
    directions = np.array([s.direction for s in protocol.samples], dtype=float)
    if protocol.activation == "all":
        act = np.ones_like(arm)
    else:
        act = (directions[:, None] * arm > 0).astype(float)
    target = np.array(
        [np.nan if s.torque is None else s.torque for s in protocol.samples]
    )
    curves = tuple(s.label for s in protocol.samples)
    peak: dict[str, float] = defaultdict(float)
    for c, t in zip(curves, target, strict=True):
        if np.isfinite(t):
            peak[c] = max(peak[c], abs(float(t)))
    scale = np.array([max(peak[c], 1e-6) for c in curves])
    elastic = em.elastic_actuator_mask(model)[ids]
    return ProtocolGeometry(
        muscles=ids,
        names=tuple(model.actuator(int(i)).name for i in ids),
        arm=arm,
        length=length,
        velocity=vel,
        activation=act,
        fixed=fixed,
        target=target,
        weight=np.array([s.weight for s in protocol.samples], dtype=float),
        scale=scale,
        curves=curves,
        joints=tuple(s.joint for s in protocol.samples),
        angles=np.array([s.angle for s in protocol.samples], dtype=float),
        velocities=np.array([s.velocity for s in protocol.samples], dtype=float),
        directions=directions,
        qpos=qpos,
        qdir=qdir,
        gainprm=np.array(model.actuator_gainprm[ids], dtype=float),
        biasprm=np.array(model.actuator_biasprm[ids], dtype=float),
        lengthrange=np.array(model.actuator_lengthrange[ids], dtype=float),
        elastic=elastic,
        dynprm=np.array(model.actuator_dynprm[ids], dtype=float),
        active_only=protocol.active_only,
    )


# --------------------------------------------------------------------- parameterisation


def base_name(name: str) -> str:
    """Muscle name without its side suffix (``_r``/``_l``)."""
    return _SIDE.sub("", name)


def fmg_group(name: str) -> str:
    """myo_sim functional muscle group of an actuator (``other`` if unlisted)."""
    from myo_sim.physics.muscle_groups import MUSCLE_FMG  # noqa: PLC0415

    return MUSCLE_FMG.get(name, MUSCLE_FMG.get(base_name(name), "other"))


@dataclass(frozen=True)
class Parameterisation:
    """Map from ``P`` log multipliers to per-muscle ``log k_F`` and ``log k_L``.

    Attributes:
        names: ``(P,)`` parameter labels, ``"F:<group>"`` or ``"L:<group>"``.
        muscles: ``(M,)`` actuator names the maps' rows refer to.
        force_map: ``(M, P)`` 0/1: muscle ``m``'s ``log k_F`` is ``force_map[m] @ θ``.
        length_map: ``(M, P)`` likewise for ``log k_L``.
        lower: ``(P,)`` lower bounds of θ.
        upper: ``(P,)`` upper bounds of θ.
        prior_sigma: ``(P,)`` prior standard deviations of θ.
        groups: Group label -> member muscles.
    """

    names: tuple[str, ...]
    muscles: tuple[str, ...]
    force_map: np.ndarray
    length_map: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    prior_sigma: np.ndarray
    groups: Mapping[str, tuple[str, ...]]

    @property
    def size(self) -> int:
        """``P``."""
        return len(self.names)

    def multipliers(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(k_F, k_L)`` per muscle, ``(..., M)``, for θ of shape ``(..., P)``."""
        theta = np.asarray(theta, dtype=float)
        return np.exp(theta @ self.force_map.T), np.exp(theta @ self.length_map.T)


def group_parameterisation(
    muscles: Sequence[str],
    *,
    calibrate: Callable[[str], bool] | Iterable[str] | str | None = None,
    grouping: Literal["fmg", "muscle"] | Mapping[str, str] = "fmg",
    bilateral: bool = True,
    fit_force: bool = True,
    fit_length: bool = True,
    force_bounds: tuple[float, float] = (0.25, 4.0),
    length_bounds: tuple[float, float] = (0.5, 2.0),
    force_prior: float = 0.5,
    length_prior: float = 0.25,
) -> Parameterisation:
    """Group-level (default) or per-muscle parameterisation.

    Args:
        muscles: Muscle names of the geometry (``ProtocolGeometry.names``).
        calibrate: Muscles that get parameters: a predicate, a list of names, a
            regex, or ``None`` for all. The others keep multiplier 1.
        grouping: ``"fmg"`` (myo_sim functional groups), ``"muscle"`` (one group per
            muscle), or an explicit name -> group map (side-free names allowed).
        bilateral: Share a group across sides (``x_r`` and ``x_l`` together); with
            ``False`` the side suffix is part of the group.
        fit_force: Fit ``k_F``.
        fit_length: Fit ``k_L``.
        force_bounds: Bounds of ``k_F``.
        length_bounds: Bounds of ``k_L``.
        force_prior: Prior standard deviation of ``log k_F``.
        length_prior: Prior standard deviation of ``log k_L``.

    Returns:
        The parameterisation.
    """
    if isinstance(calibrate, str):
        pattern = re.compile(calibrate)

        def selected(n: str) -> bool:
            return bool(pattern.search(n))
    elif calibrate is None:

        def selected(n: str) -> bool:
            return True
    elif callable(calibrate):
        selected = calibrate
    else:
        chosen = set(calibrate)

        def selected(n: str) -> bool:
            return n in chosen

    def group_of(n: str) -> str:
        key = n if not bilateral else base_name(n)
        if grouping == "muscle":
            return key
        if grouping == "fmg":
            g = fmg_group(n)
        else:
            g = grouping.get(n, grouping.get(base_name(n), "other"))
        side = _SIDE.search(n)
        return g if bilateral or side is None else f"{g}_{side.group(1)}"

    groups: dict[str, list[str]] = defaultdict(list)
    for n in muscles:
        if selected(n):
            groups[group_of(n)].append(n)
    labels = sorted(groups)
    names, lo, hi, sig = [], [], [], []
    for kind, on, b, p in (
        ("F", fit_force, force_bounds, force_prior),
        ("L", fit_length, length_bounds, length_prior),
    ):
        if on:
            for g in labels:
                names.append(f"{kind}:{g}")
                lo.append(math.log(b[0]))
                hi.append(math.log(b[1]))
                sig.append(p)
    index = {n: i for i, n in enumerate(names)}
    fmap = np.zeros((len(muscles), len(names)))
    lmap = np.zeros((len(muscles), len(names)))
    for g, members in groups.items():
        for n in members:
            m = muscles.index(n)
            if fit_force:
                fmap[m, index[f"F:{g}"]] = 1.0
            if fit_length:
                lmap[m, index[f"L:{g}"]] = 1.0
    return Parameterisation(
        names=tuple(names),
        muscles=tuple(muscles),
        force_map=fmap,
        length_map=lmap,
        lower=np.array(lo),
        upper=np.array(hi),
        prior_sigma=np.array(sig),
        groups={g: tuple(v) for g, v in sorted(groups.items())},
    )


def regional_parameterisation(
    muscles: Sequence[str],
    group_of: Callable[[str], tuple[str, str]],
    *,
    region_bounds: tuple[float, float] = (0.1, 4.0),
    group_bounds: tuple[float, float] = (0.25, 4.0),
    region_prior: float = 1.0,
    group_prior: float = 0.5,
) -> Parameterisation:
    """Force-only hierarchical parameterisation: ``log k_F = R:<region> + F:<group>``.

    A group's deviation from its region's scale has the prior ``N(0, group_prior²)``,
    so a group the data do not constrain stays at the regional scale; the regional
    scales have the wider prior ``N(0, region_prior²)``. Optimal lengths are not fitted.

    Args:
        muscles: Muscle names of the geometry.
        group_of: Muscle name -> ``(region, group)``.
        region_bounds: Bounds of a regional multiplier.
        group_bounds: Bounds of a group's multiplier relative to its region.
        region_prior: Prior standard deviation of a regional ``log`` scale.
        group_prior: Prior standard deviation of a group's ``log`` deviation.

    Returns:
        The parameterisation; ``groups`` maps ``F:<group>`` and ``R:<region>`` to
        their muscles.
    """
    labels = [group_of(n) for n in muscles]
    regions = sorted({r for r, _ in labels})
    groups = sorted({g for _, g in labels})
    names = [f"R:{r}" for r in regions] + [f"F:{g}" for g in groups]
    index = {n: i for i, n in enumerate(names)}
    fmap = np.zeros((len(muscles), len(names)))
    members: dict[str, list[str]] = defaultdict(list)
    for m, (n, (r, g)) in enumerate(zip(muscles, labels, strict=True)):
        fmap[m, index[f"R:{r}"]] = fmap[m, index[f"F:{g}"]] = 1.0
        members[f"R:{r}"].append(n)
        members[f"F:{g}"].append(n)
    lo = [math.log(region_bounds[0])] * len(regions) + [
        math.log(group_bounds[0])
    ] * len(groups)
    hi = [math.log(region_bounds[1])] * len(regions) + [
        math.log(group_bounds[1])
    ] * len(groups)
    sig = [region_prior] * len(regions) + [group_prior] * len(groups)
    return Parameterisation(
        names=tuple(names),
        muscles=tuple(muscles),
        force_map=fmap,
        length_map=np.zeros_like(fmap),
        lower=np.array(lo),
        upper=np.array(hi),
        prior_sigma=np.array(sig),
        groups={k: tuple(v) for k, v in sorted(members.items())},
    )


# ------------------------------------------------------------------- torch evaluator


def _mj_gain_length(
    L: torch.Tensor, lmin: torch.Tensor, lmax: torch.Tensor
) -> torch.Tensor:
    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    eps = mujoco.mjMINVAL
    x1 = (L - lmin) / (a - lmin).clamp_min(eps)
    x2 = (1.0 - L) / (1.0 - a).clamp_min(eps)
    x3 = (L - 1.0) / (b - 1.0).clamp_min(eps)
    x4 = (lmax - L) / (lmax - b).clamp_min(eps)
    out = torch.where(
        L <= a,
        0.5 * x1 * x1,
        torch.where(
            L <= 1.0,
            1 - 0.5 * x2 * x2,
            torch.where(L <= b, 1 - 0.5 * x3 * x3, 0.5 * x4 * x4),
        ),
    )
    return torch.where((L < lmin) | (L > lmax), torch.zeros_like(L), out)


def _mj_gain_velocity(V: torch.Tensor, fvmax: torch.Tensor) -> torch.Tensor:
    y = fvmax - 1.0
    conc = (V + 1.0) ** 2
    ecc = fvmax - (y - V) ** 2 / y.clamp_min(mujoco.mjMINVAL)
    return torch.where(
        V <= -1.0,
        torch.zeros_like(V),
        torch.where(V <= 0.0, conc, torch.where(V <= y, ecc, fvmax.expand_as(V))),
    )


def _mj_bias(L: torch.Tensor, lmax: torch.Tensor) -> torch.Tensor:
    """Normalised passive force of MuJoCo's ``mju_muscleBias`` (without ``force · fpmax``)."""
    b = 0.5 * (1.0 + lmax)
    d = (b - 1.0).clamp_min(mujoco.mjMINVAL)
    x1 = (L - 1.0) / d
    x2 = (L - b) / d
    return torch.where(
        L <= 1.0, torch.zeros_like(L), torch.where(L <= b, 0.5 * x1 * x1, 0.5 + x2)
    )


def native_tension(
    length: torch.Tensor,
    velocity: torch.Tensor,
    activation: torch.Tensor,
    gainprm: torch.Tensor,
    biasprm: torch.Tensor,
    lengthrange: torch.Tensor,
    k_force: torch.Tensor,
    k_length: torch.Tensor,
) -> torch.Tensor:
    """Tension of native MuJoCo muscles with multiplied force and optimal length [N].

    Shapes broadcast as ``(B, S, M)`` with parameters ``(M, ...)`` and multipliers
    ``(B, 1, M)``; ``gainprm[..., 2]`` must be explicit (positive).
    """
    rng = gainprm[..., 0:2]
    l0 = (lengthrange[..., 1] - lengthrange[..., 0]) / (
        rng[..., 1] - rng[..., 0]
    ).clamp_min(mujoco.mjMINVAL)
    c = lengthrange[..., 0] + (1.0 - rng[..., 0]) * l0
    lr0 = c + k_length * (lengthrange[..., 0] - c)
    lr1 = c + k_length * (lengthrange[..., 1] - c)
    span = lr1 - lr0
    L0g = span / (rng[..., 1] - rng[..., 0]).clamp_min(mujoco.mjMINVAL)
    Lg = rng[..., 0] + (length - lr0) / L0g.clamp_min(mujoco.mjMINVAL)
    V = velocity / (L0g * gainprm[..., 6]).clamp_min(mujoco.mjMINVAL)
    active = (
        gainprm[..., 2]
        * _mj_gain_length(Lg, gainprm[..., 4], gainprm[..., 5])
        * _mj_gain_velocity(V, gainprm[..., 8])
    )
    brng = biasprm[..., 0:2]
    L0b = span / (brng[..., 1] - brng[..., 0]).clamp_min(mujoco.mjMINVAL)
    Lb = brng[..., 0] + (length - lr0) / L0b.clamp_min(mujoco.mjMINVAL)
    passive = biasprm[..., 2] * biasprm[..., 7] * _mj_bias(Lb, biasprm[..., 5])
    return k_force * (activation * active + passive)


def elastic_tension(
    lmt: torch.Tensor,
    activation: torch.Tensor,
    params: em.ElasticMuscleParams,
    k_force: torch.Tensor,
    k_length: torch.Tensor,
    *,
    iterations: int = 64,
    slack_shift: torch.Tensor | None = None,
    passive_shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tendon force of elastic muscles at static fiber equilibrium [N].

    The torch counterpart of :func:`myosuite.physics.elastic_muscle.isometric_state`:
    the same curve tables (:meth:`~myosuite.physics.elastic_muscle.CurveTables.curve_torch`)
    and bisection between the same bounds with the same iteration count, with ``f_max``
    times ``k_F``, ``l_opt`` times ``k_L`` and ``l_ts`` moved by
    ``(1 - k_L) l_opt cos(alpha_0)``. Zero fiber velocity (isometric only). The curves
    are normalised, so the multipliers do not change them. Gradients of the fiber
    length follow the implicit function theorem (a Newton step that changes no value).

    Args:
        lmt: ``(B, S, M)`` MTU lengths [m] (broadcastable).
        activation: ``(B, S, M)`` activations (broadcastable).
        params: The ``M`` muscles' unscaled parameters.
        k_force: ``(B, 1, M)`` force multipliers.
        k_length: ``(B, 1, M)`` length multipliers.
        iterations: Bisection iterations.
        slack_shift: ``(B, 1, M)`` tendon slack length added, in unscaled optimal
            fiber lengths (``tendon_slack_shifts`` of the builder); ``None`` for 0.
        passive_shift: ``(B, 1, M)`` shift of the passive force-length curve along
            the normalised fiber length (``passive_strain_shifts``); ``None`` for 0.
    """

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=k_force.dtype, device=k_force.device)

    curves = params.curves

    def curve(name: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return curves.curve_torch(name, x)

    f_max = t(params.f_max) * k_force
    l_opt0 = t(params.l_opt)
    l_opt = l_opt0 * k_length
    l_ts = t(params.l_ts) + (1.0 - k_length) * l_opt0 * torch.cos(t(params.alpha_0))
    if slack_shift is not None:
        l_ts = l_ts + slack_shift * l_opt0
    dp = 0.0 if passive_shift is None else passive_shift
    sin_a0 = t(params.sin_alpha_0)
    s0_sq = sin_a0 * sin_a0
    lo_b = t(params.min_fiber_length)
    rigid = (l_ts / l_opt) < t(params.rigid_tendon_ratio_cutoff)
    shape = torch.broadcast_shapes(lmt.shape, activation.shape, l_opt.shape)
    lmt = lmt.expand(shape)
    act = activation.expand(shape)

    def cos_pen(lm: torch.Tensor) -> torch.Tensor:
        s = sin_a0 / lm
        return (1.0 - s * s).clamp_min(0.0).sqrt()

    def tendon_length(lm: torch.Tensor) -> torch.Tensor:
        return (lmt - lm * cos_pen(lm) * l_opt) / l_ts

    def fiber(lm: torch.Tensor) -> torch.Tensor:
        return (
            act * curve("active_force_length", lm)[0]
            + curve("passive_force_length", lm - dp)[0]
        )

    with torch.no_grad():
        along = lmt.clamp_min(0.0) / l_opt
        hi = torch.maximum(torch.sqrt(along * along + s0_sq), lo_b)
        lo = lo_b.expand(shape)
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            r = cos_pen(mid) * fiber(mid) - curve("tendon", tendon_length(mid))[0]
            neg = r < 0
            lo = torch.where(neg, mid, lo)
            hi = torch.where(neg, hi, mid)
        lm = 0.5 * (lo + hi)
    if torch.is_grad_enabled():
        with torch.no_grad():
            fl, dfl = curve("active_force_length", lm)
            fp, dfp = curve("passive_force_length", lm - dp)
            dft = curve("tendon", tendon_length(lm))[1]
            cos = cos_pen(lm).clamp_min(1e-6)
            dr = (
                s0_sq / (lm**3 * cos) * (act * fl + fp)
                + cos * (act * dfl + dfp)
                + dft * l_opt / (l_ts * cos)
            )
            inv = torch.where(
                (lm > lo_b * (1.0 + 1e-9)) & (dr.abs() > 1e-12),
                1.0 / torch.where(dr.abs() > 1e-12, dr, torch.ones_like(dr)),
                torch.zeros_like(dr),
            )
        r = cos_pen(lm) * fiber(lm) - curve("tendon", tendon_length(lm))[0]
        lm = lm - (r - r.detach()) * inv
    compliant = f_max * curve("tendon", tendon_length(lm))[0]
    along = (lmt - l_ts) / l_opt
    lm_r = torch.maximum(torch.sqrt(along * along + s0_sq), lo_b)
    rigid_t = f_max * (cos_pen(lm_r) * fiber(lm_r)).clamp_min(0.0)
    return torch.where(rigid, rigid_t, compliant)


class TorqueEvaluator:
    """Batched maximal joint torque of parameter vectors on a protocol (torch).

    Args:
        geometry: Output of :func:`probe_protocol`.
        param: Parameterisation over ``geometry.names``.
        device: Torch device.
        dtype: Torch dtype.
        chunk: Maximum ``B · S · M`` elements per pass (memory bound).
    """

    def __init__(
        self,
        geometry: ProtocolGeometry,
        param: Parameterisation,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        chunk: int = 2**26,
    ) -> None:
        if tuple(param.muscles) != tuple(geometry.names):
            raise ValueError("parameterisation and geometry list different muscles")
        if np.any(geometry.gainprm[~geometry.elastic, 2] <= 0):
            raise ValueError(
                "native muscles need an explicit peak force (gainprm[2] > 0)"
            )
        if geometry.elastic.any() and np.any(geometry.velocities != 0):
            raise ValueError("elastic muscles are evaluated isometrically only")
        self.geometry, self.param = geometry, param
        self.device, self.dtype, self.chunk = torch.device(device), dtype, int(chunk)

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

        g = geometry
        nat, ela = ~g.elastic, g.elastic
        self._nat = torch.as_tensor(np.flatnonzero(nat), device=self.device)
        self._ela = torch.as_tensor(np.flatnonzero(ela), device=self.device)
        self.arm = t(g.arm)
        self.length, self.velocity, self.act = (
            t(g.length),
            t(g.velocity),
            t(g.activation),
        )
        self.gainprm, self.biasprm, self.lengthrange = (
            t(g.gainprm),
            t(g.biasprm),
            t(g.lengthrange),
        )
        self.fixed = t(g.fixed)
        self.force_map, self.length_map = t(param.force_map), t(param.length_map)
        target = np.nan_to_num(g.target)
        self.target, self.scale = t(target), t(g.scale)
        self.weight = t(np.where(np.isfinite(g.target), g.weight, 0.0))
        self.prior_sigma = t(param.prior_sigma)
        self._ela_params = (
            em.ElasticMuscleParams.from_prm(
                g.dynprm[ela], g.gainprm[ela], g.biasprm[ela]
            )
            if ela.any()
            else None
        )

    def multipliers(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-muscle ``(k_F, k_L)``, ``(B, M)``."""
        return torch.exp(theta @ self.force_map.T), torch.exp(theta @ self.length_map.T)

    def tension(self, k_force: torch.Tensor, k_length: torch.Tensor) -> torch.Tensor:
        """Muscle tension ``(B, S, M)`` [N] for multipliers of shape ``(B, M)``.

        With ``active_only`` geometry: the tension minus that at zero activation.
        """
        out = self._tension(k_force, k_length, self.act)
        if self.geometry.active_only:
            out = out - self._tension(k_force, k_length, torch.zeros_like(self.act))
        return out

    def _tension(
        self, k_force: torch.Tensor, k_length: torch.Tensor, act: torch.Tensor
    ) -> torch.Tensor:
        B, S, M = k_force.shape[0], self.arm.shape[0], self.arm.shape[1]
        out = torch.zeros(B, S, M, dtype=self.dtype, device=self.device)
        kf, kl = k_force[:, None, :], k_length[:, None, :]
        if self._nat.numel():
            i = self._nat
            out[:, :, i] = native_tension(
                self.length[:, i],
                self.velocity[:, i],
                act[:, i],
                self.gainprm[i],
                self.biasprm[i],
                self.lengthrange[i],
                kf[..., i],
                kl[..., i],
            )
        if self._ela.numel():
            i = self._ela
            out[:, :, i] = elastic_tension(
                self.length[:, i][None],
                act[:, i][None],
                self._ela_params,
                kf[..., i],
                kl[..., i],
            )
        return out

    def torque_from_multipliers(
        self, k_force: torch.Tensor, k_length: torch.Tensor
    ) -> torch.Tensor:
        """Joint torque ``(B, S)`` [N m] for per-muscle multipliers ``(B, M)``."""
        S, M = self.arm.shape
        step = max(1, self.chunk // max(1, S * M))
        parts = []
        for b in range(0, k_force.shape[0], step):
            T = self.tension(k_force[b : b + step], k_length[b : b + step])
            parts.append((T * self.arm).sum(-1) + self.fixed)
        return torch.cat(parts)

    def torque(self, theta: torch.Tensor) -> torch.Tensor:
        """Joint torque ``(B, S)`` [N m] for parameters ``(B, P)``."""
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device)
        return self.torque_from_multipliers(
            *self.multipliers(theta.reshape(-1, self.param.size))
        )

    def residuals(self, theta: torch.Tensor, torque_noise: float) -> torch.Tensor:
        """Whitened residuals ``sqrt(w) (τ - τ*) / (σ_τ s)``, ``(B, S)``."""
        return self.residuals_from_torque(self.torque(theta), torque_noise)

    def residuals_from_torque(
        self, torque: torch.Tensor, torque_noise: float
    ) -> torch.Tensor:
        """:meth:`residuals` of torques ``(B, S)`` computed elsewhere."""
        return (torque - self.target) / (torque_noise * self.scale) * self.weight.sqrt()

    def objective(self, theta: torch.Tensor, torque_noise: float) -> torch.Tensor:
        """Negative log posterior ``(B,)`` (see the module docstring)."""
        theta = torch.as_tensor(theta, dtype=self.dtype, device=self.device).reshape(
            -1, self.param.size
        )
        return self.objective_from_torque(theta, self.torque(theta), torque_noise)

    def objective_from_torque(
        self, theta: torch.Tensor, torque: torch.Tensor, torque_noise: float
    ) -> torch.Tensor:
        """:meth:`objective` with the torques ``(B, S)`` of *theta* ``(B, P)`` given."""
        data = 0.5 * (self.residuals_from_torque(torque, torque_noise) ** 2).sum(-1)
        return data + 0.5 * ((theta / self.prior_sigma) ** 2).sum(-1)


# ----------------------------------------------------------------- NumPy / MuJoCo oracles


def _elastic_params(
    dynprm: np.ndarray,
    gainprm: np.ndarray,
    biasprm: np.ndarray,
    k_force: np.ndarray,
    k_length: np.ndarray,
) -> em.ElasticMuscleParams:
    p = em.ElasticMuscleParams.from_prm(dynprm, gainprm, biasprm)
    return p.replace(
        f_max=p.f_max * k_force,
        l_opt=p.l_opt * k_length,
        l_ts=p.l_ts + (1.0 - k_length) * p.l_opt * np.cos(p.alpha_0),
    )


def torque_numpy(
    geometry: ProtocolGeometry, k_force: np.ndarray, k_length: np.ndarray
) -> np.ndarray:
    """Reference torque ``(S,)`` [N m] for one per-muscle multiplier set ``(M,)``.

    Native muscles go through MuJoCo's own ``mju_muscleGain`` / ``mju_muscleBias``
    with the scaled peak force and the ``lengthrange`` of
    :func:`~myosuite.core.muscle_strength.scaled_lengthrange`; elastic muscles through
    :func:`~myosuite.physics.elastic_muscle.isometric_state`.
    """
    g = geometry
    if g.active_only:
        z = dataclasses.replace(
            g, activation=np.zeros_like(g.activation), active_only=False
        )
        full = dataclasses.replace(g, active_only=False)
        return torque_numpy(full, k_force, k_length) - torque_numpy(
            z, k_force, k_length
        )
    kf, kl = np.asarray(k_force, float), np.asarray(k_length, float)
    lr = scaled_lengthrange(g.lengthrange, g.gainprm[:, :2], kl)
    tension = np.zeros_like(g.arm)
    for m in np.flatnonzero(~g.elastic):
        gp, bp = g.gainprm[m].copy(), g.biasprm[m].copy()
        gp[2] *= kf[m]
        bp[2] *= kf[m]
        for s in range(g.n_samples):
            gain = mujoco.mju_muscleGain(
                g.length[s, m], g.velocity[s, m], lr[m], 0.0, gp[:9]
            )
            bias = mujoco.mju_muscleBias(g.length[s, m], lr[m], 0.0, bp[:9])
            tension[s, m] = -(gain * g.activation[s, m] + bias)
    ela = np.flatnonzero(g.elastic)
    if ela.size:
        p = _elastic_params(
            g.dynprm[ela], g.gainprm[ela], g.biasprm[ela], kf[ela], kl[ela]
        )
        for s in range(g.n_samples):
            tension[s, ela] = em.isometric_state(
                p, g.length[s, ela], g.activation[s, ela]
            ).tension
    return (tension * g.arm).sum(-1) + g.fixed


def apply_multipliers(
    model: mujoco.MjModel,
    muscles: Sequence[str],
    k_force: np.ndarray,
    k_length: np.ndarray,
) -> mujoco.MjModel:
    """A copy of *model* with the named muscles' force and optimal length multiplied.

    Uses the same transforms as the builder fields ``strength_factors`` and
    ``optimal_length_factors``.
    """
    from myosuite.biomechanics.calibration import scale_strength  # noqa: PLC0415

    import copy  # noqa: PLC0415

    out = copy.deepcopy(model)
    fk, lk = full_factors(model, muscles, k_force, k_length)
    for i in np.flatnonzero(fk != 1.0):
        out = scale_strength(out, float(fk[i]), [model.actuator(int(i)).name])
    scale_optimal_fiber_length(out, lk)
    return out


def full_factors(
    model: mujoco.MjModel,
    muscles: Sequence[str],
    k_force: np.ndarray,
    k_length: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(nu,)`` strength and optimal-length factors (1 for every other actuator)."""
    fk, lk = np.ones(model.nu), np.ones(model.nu)
    for n, f, ell in zip(
        muscles, np.asarray(k_force), np.asarray(k_length), strict=True
    ):
        a = model.actuator(n).id
        fk[a], lk[a] = float(f), float(ell)
    return fk, lk


def torque_mj_forward(model: mujoco.MjModel, geometry: ProtocolGeometry) -> np.ndarray:
    """Torque ``(S,)`` from ``mj_forward``'s actuator forces on *model* (physics check).

    Sets each sample's ``qpos``/``qvel``, the activation pattern on the geometry's
    muscles (others at 0) and sums ``r · (-actuator_force)`` over those muscles plus
    the geometry's fixed term. Elastic muscles are put at static fiber equilibrium
    (:func:`~myosuite.physics.elastic_muscle.initialize_fiber_lengths`) and evaluated
    by the CPU callbacks, which this installs for the call; isometric samples only.

    Raises:
        ValueError: For an elastic model and a sample with nonzero velocity.
    """
    if geometry.active_only:
        z = dataclasses.replace(
            geometry, activation=np.zeros_like(geometry.activation), active_only=False
        )
        full = dataclasses.replace(geometry, active_only=False)
        return torque_mj_forward(model, full) - torque_mj_forward(model, z)
    elastic = em.has_elastic_muscles(model)
    if elastic and np.any(geometry.velocities != 0):
        raise ValueError("elastic muscles are evaluated isometrically only")
    data = mujoco.MjData(model)
    model = _without_actearly(model)
    out = np.zeros(geometry.n_samples)
    ids = geometry.muscles
    adr = model.actuator_actadr[ids] + model.actuator_actnum[ids] - 1
    with em.install_cpu_callbacks() if elastic else contextlib.nullcontext():
        for s in range(geometry.n_samples):
            data.qpos[:] = geometry.qpos[s]
            data.qvel[:] = geometry.velocities[s] * geometry.qdir[s]
            data.act[:] = 0.0
            data.ctrl[:] = 0.0
            data.act[adr] = geometry.activation[s]
            data.ctrl[ids] = geometry.activation[s]
            mujoco.mj_forward(model, data)
            if elastic:
                em.initialize_fiber_lengths(model, data)
                mujoco.mj_forward(model, data)
            out[s] = (
                float(-(data.actuator_force[ids] * geometry.arm[s]).sum())
                + geometry.fixed[s]
            )
    return out


def _without_actearly(model: mujoco.MjModel) -> mujoco.MjModel:
    if not np.any(model.actuator_actearly):
        return model
    import copy  # noqa: PLC0415

    out = copy.deepcopy(model)
    out.actuator_actearly[:] = 0
    return out


# ----------------------------------------------------------------- calibration driver


@dataclass(frozen=True)
class CalibrationConfig:
    """Settings of :func:`calibrate`.

    Attributes:
        cmaes: CMA-ES settings; ``lower``/``upper`` default to the parameterisation's
            bounds, ``separable`` to ``P > separable_above``.
        torque_noise: Relative torque error ``σ_τ`` (of the curve peak) of one sample.
        separable_above: Use sep-CMA-ES above this many parameters when ``cmaes``
            does not say.
        device: Torch device of the evaluator.
        dtype: Torch dtype of the evaluator.
        chunk: Evaluator chunk size (elements).
        identifiability: Compute the Fisher/Jacobian analysis at the optimum.
        evaluator: Torques inside the CMA-ES loop from the tensor evaluator
            (``"tensor"``) or from MuJoCo Warp
            (``"warp"``, :class:`~myosuite.biomechanics.cmaes_calibration_warp.WarpTorqueEvaluator`,
            float32, native and elastic muscles). Reported torques and the
            identifiability analysis always use the tensor evaluator.
    """

    cmaes: CMAESConfig = field(
        default_factory=lambda: CMAESConfig(sigma0=0.2, max_evals=20_000)
    )
    torque_noise: float = 0.05
    separable_above: int = 40
    device: str = "cpu"
    dtype: torch.dtype = torch.float64
    chunk: int = 2**26
    identifiability: bool = True
    evaluator: Literal["tensor", "warp"] = "tensor"


@dataclass
class CalibrationResult:
    """A fitted calibration.

    Attributes:
        parameter_names: ``(P,)`` labels.
        theta: ``(P,)`` fitted log multipliers.
        muscles: ``(M,)`` muscle names.
        force_multipliers: ``(M,)`` fitted ``k_F``.
        length_multipliers: ``(M,)`` fitted ``k_L``.
        groups: Group -> muscles.
        samples: Per-sample records (joint, angle, velocity, direction, curve, target,
            initial and fitted torque).
        curves: Per-curve summary before/after (RMSE, median/max relative error).
        joints: Per-joint-and-direction summary before/after.
        objective_initial: Objective at θ = 0.
        objective: Objective at the fit.
        trace: CMA-ES per-iteration log.
        identifiability: Fisher/Jacobian and CMA covariance analysis.
        evals: Objective evaluations (candidates).
        wall_time_s: Wall time of the optimisation [s].
        config: Settings used.
    """

    parameter_names: tuple[str, ...]
    theta: np.ndarray
    muscles: tuple[str, ...]
    force_multipliers: np.ndarray
    length_multipliers: np.ndarray
    groups: Mapping[str, tuple[str, ...]]
    samples: list[dict[str, Any]]
    curves: dict[str, dict[str, float]]
    joints: dict[str, dict[str, float]]
    objective_initial: float
    objective: float
    trace: dict[str, list[float]]
    identifiability: dict[str, Any]
    evals: int
    wall_time_s: float
    config: dict[str, Any]

    def factors(self, model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
        """``(nu,)`` strength and optimal-length factors of *model*'s actuators."""
        return full_factors(
            model, self.muscles, self.force_multipliers, self.length_multipliers
        )

    def spec_config(self, cfg: Any, model: mujoco.MjModel) -> Any:
        """``cfg`` (a ``FullbodyV2SpecConfig``) with the fitted factors composed in.

        Existing ``strength_factors`` / ``optimal_length_factors`` are multiplied, so
        a calibration of a model built from *cfg* stacks onto it. *model* is that
        build, compiled (for actuator order).
        """
        fk, lk = self.factors(model)
        if cfg.strength_factors is not None:
            fk = fk * np.asarray(cfg.strength_factors)
        if cfg.optimal_length_factors is not None:
            lk = lk * np.asarray(cfg.optimal_length_factors)
        return dataclasses.replace(
            cfg,
            strength_factors=tuple(float(x) for x in fk),
            optimal_length_factors=tuple(float(x) for x in lk),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return jsonable(
            {
                "parameters": dict(
                    zip(self.parameter_names, np.exp(self.theta).tolist(), strict=True)
                ),
                "theta": self.theta,
                "parameter_names": self.parameter_names,
                "muscles": {
                    n: {"k_force": float(f), "k_length": float(ell)}
                    for n, f, ell in zip(
                        self.muscles,
                        self.force_multipliers,
                        self.length_multipliers,
                        strict=True,
                    )
                },
                "groups": self.groups,
                "objective_initial": self.objective_initial,
                "objective": self.objective,
                "joints": self.joints,
                "curves": self.curves,
                "identifiability": self.identifiability,
                "evals": self.evals,
                "wall_time_s": self.wall_time_s,
                "config": self.config,
                "trace": self.trace,
                "samples": self.samples,
            }
        )


def fit_summary(
    geometry: ProtocolGeometry, torque: np.ndarray, key: Callable[[int], str]
) -> dict[str, dict[str, float]]:
    """RMSE [N m] and median/max error relative to the curve peak, grouped by *key*."""
    groups: dict[str, list[int]] = defaultdict(list)
    for s in range(geometry.n_samples):
        if np.isfinite(geometry.target[s]):
            groups[key(s)].append(s)
    out = {}
    for k, idx in sorted(groups.items()):
        i = np.array(idx)
        err = torque[i] - geometry.target[i]
        rel = np.abs(err) / geometry.scale[i]
        out[k] = {
            "n": int(i.size),
            "rmse_nm": float(np.sqrt(np.mean(err**2))),
            "median_rel_err": float(np.median(rel)),
            "max_rel_err": float(rel.max()),
            "peak_target_nm": float(np.abs(geometry.target[i]).max()),
        }
    return out


def joint_key(geometry: ProtocolGeometry) -> Callable[[int], str]:
    """Group samples by tested joint and effort direction (``knee_angle_r+``)."""
    return lambda s: f"{geometry.joints[s]}{'+' if geometry.directions[s] > 0 else '-'}"


def identifiability(
    evaluator: TorqueEvaluator,
    theta: np.ndarray,
    torque_noise: float,
    *,
    cma_cov: np.ndarray | None = None,
    top: int = 6,
) -> dict[str, Any]:
    """Which parameter combinations the data constrain, at *theta*.

    The whitened residual Jacobian ``J`` (autograd) gives the data Fisher information
    ``F = Jᵀ J`` and, with the prior precision ``Λ = diag(1/σ_θ²)``, the Laplace
    posterior covariance ``(F + Λ)⁻¹``. Per parameter: prior and posterior standard
    deviations and ``shrinkage = 1 - var_post / var_prior`` (1: set by the data, 0:
    by the prior). The eigenvectors of ``Λ^{-1/2} F Λ^{-1/2}`` with eigenvalue > 1 are
    the combinations the data determine better than the prior; eigenvalues ≪ 1 mark
    unidentifiable combinations.

    Args:
        evaluator: The fit's evaluator.
        theta: ``(P,)`` parameters.
        torque_noise: ``σ_τ``.
        cma_cov: Optional final CMA-ES ``σ² C`` to summarise alongside.
        top: Loadings listed per eigenvector.
    """
    names = evaluator.param.names
    th = torch.as_tensor(theta, dtype=torch.float64, device=evaluator.device)
    ev64 = evaluator
    if evaluator.dtype != torch.float64:
        ev64 = TorqueEvaluator(
            evaluator.geometry,
            evaluator.param,
            device=evaluator.device,
            dtype=torch.float64,
            chunk=evaluator.chunk,
        )

    def res(t: torch.Tensor) -> torch.Tensor:
        return ev64.residuals(t[None], torque_noise)[0]

    J = torch.autograd.functional.jacobian(res, th).cpu().numpy()
    J = np.nan_to_num(J)
    F = J.T @ J
    sig = np.asarray(evaluator.param.prior_sigma)
    H = F + np.diag(1.0 / sig**2)
    post = np.linalg.inv(H)
    post_sd = np.sqrt(np.diag(post))
    W = F / np.outer(sig, sig)
    w, V = np.linalg.eigh(W)
    order = np.argsort(-w)
    combos = []
    for k in order:
        v = V[:, k]
        idx = np.argsort(-np.abs(v))[:top]
        combos.append(
            {
                "eigenvalue": float(w[k]),
                "determined_by": "data" if w[k] > 1.0 else "prior",
                "loadings": {names[i]: float(v[i]) for i in idx if abs(v[i]) > 0.05},
            }
        )
    corr = post / np.outer(post_sd, post_sd)
    strong = [
        {"a": names[i], "b": names[j], "posterior_corr": float(corr[i, j])}
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if abs(corr[i, j]) > 0.7
    ]
    out: dict[str, Any] = {
        "parameters": {
            n: {
                "multiplier": float(np.exp(theta[i])),
                "prior_sd_log": float(sig[i]),
                "posterior_sd_log": float(post_sd[i]),
                "shrinkage": float(1.0 - post_sd[i] ** 2 / sig[i] ** 2),
            }
            for i, n in enumerate(names)
        },
        "n_data_determined": int((w > 1.0).sum()),
        "n_parameters": len(names),
        "combinations": combos,
        "strong_posterior_correlations": strong,
    }
    if cma_cov is not None:
        cw, cV = np.linalg.eigh(cma_cov)
        k = np.argsort(cw)
        out["cma_covariance"] = {
            "axis_ratio": float(np.sqrt(cw.max() / max(cw.min(), 1e-300))),
            "narrowest_axis": {
                names[i]: float(cV[i, k[0]])
                for i in np.argsort(-np.abs(cV[:, k[0]]))[:top]
            },
            "widest_axis": {
                names[i]: float(cV[i, k[-1]])
                for i in np.argsort(-np.abs(cV[:, k[-1]]))[:top]
            },
            "sd_log": dict(zip(names, np.sqrt(np.diag(cma_cov)).tolist(), strict=True)),
        }
    return out


def calibrate(
    model: mujoco.MjModel,
    protocol: Protocol,
    param: Parameterisation | None = None,
    config: CalibrationConfig | None = None,
    *,
    geometry: ProtocolGeometry | None = None,
) -> CalibrationResult:
    """Fit the multipliers of *param* so the model's maximal torques match *protocol*.

    Args:
        model: Compiled model (not modified).
        protocol: Samples with target torques.
        param: Parameterisation; default :func:`group_parameterisation` over every
            muscle of the geometry.
        config: Settings.
        geometry: Precomputed :func:`probe_protocol` output (else computed).

    Returns:
        The result; :meth:`CalibrationResult.spec_config` turns it into a builder config.
    """
    cfg = CalibrationConfig() if config is None else config
    geometry = probe_protocol(model, protocol) if geometry is None else geometry
    if not np.isfinite(geometry.target).any():
        raise ValueError("the protocol has no target torques")
    param = group_parameterisation(list(geometry.names)) if param is None else param
    ev = TorqueEvaluator(
        geometry, param, device=cfg.device, dtype=cfg.dtype, chunk=cfg.chunk
    )
    cm = cfg.cmaes
    cm = dataclasses.replace(
        cm,
        lower=tuple(param.lower.tolist()) if cm.lower is None else cm.lower,
        upper=tuple(param.upper.tolist()) if cm.upper is None else cm.upper,
        separable=cm.separable or param.size > cfg.separable_above,
        device=cfg.device,
    )
    noise = cfg.torque_noise
    if cfg.evaluator not in ("tensor", "warp"):
        raise ValueError("evaluator must be 'tensor' or 'warp'")

    wev = None
    if cfg.evaluator == "warp":
        from myosuite.biomechanics.cmaes_calibration_warp import (  # noqa: PLC0415
            WarpTorqueEvaluator,
        )

        pop = cm.popsize or default_popsize(param.size)
        wev = WarpTorqueEvaluator(model, geometry, nworld=pop * geometry.n_samples)

    def fn(x: torch.Tensor) -> torch.Tensor:
        if wev is None:
            return ev.objective(x.to(cfg.dtype), noise)
        th = x.to(device=ev.device, dtype=cfg.dtype)
        kf, kl = param.multipliers(th.detach().cpu().numpy())
        torque = torch.as_tensor(
            wev.torque_from_multipliers(kf, kl), dtype=cfg.dtype, device=ev.device
        )
        return ev.objective_from_torque(th, torque, noise)

    zero = np.zeros(param.size)
    t0 = time.perf_counter()
    res: CMAESResult = minimize(fn, torch.zeros(param.size, dtype=cm.dtype), cm)
    if ev.device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    theta = res.x.detach().cpu().numpy().astype(float)
    with torch.no_grad():
        before = ev.torque(torch.as_tensor(zero[None])).cpu().numpy()[0].astype(float)
        after = ev.torque(torch.as_tensor(theta[None])).cpu().numpy()[0].astype(float)
        f0 = float(ev.objective(torch.as_tensor(zero[None]), noise).cpu())
        f1 = float(ev.objective(torch.as_tensor(theta[None]), noise).cpu())
    kf, kl = param.multipliers(theta)
    samples = [
        {
            "joint": geometry.joints[s],
            "angle_rad": float(geometry.angles[s]),
            "velocity_rad_s": float(geometry.velocities[s]),
            "direction": int(geometry.directions[s]),
            "curve": geometry.curves[s],
            "target_nm": float(geometry.target[s]),
            "initial_nm": float(before[s]),
            "fitted_nm": float(after[s]),
        }
        for s in range(geometry.n_samples)
    ]
    jk = joint_key(geometry)
    ident: dict[str, Any] = {}
    if cfg.identifiability:
        cov = (res.sigma**2) * res.cov.detach().cpu().numpy()
        ident = identifiability(ev, theta, noise, cma_cov=cov)
    return CalibrationResult(
        parameter_names=param.names,
        theta=theta,
        muscles=param.muscles,
        force_multipliers=kf,
        length_multipliers=kl,
        groups=param.groups,
        samples=samples,
        curves={
            "before": fit_summary(geometry, before, lambda s: geometry.curves[s]),
            "after": fit_summary(geometry, after, lambda s: geometry.curves[s]),
        },
        joints={
            "before": fit_summary(geometry, before, jk),
            "after": fit_summary(geometry, after, jk),
        },
        objective_initial=f0,
        objective=f1,
        trace={
            "evals": res.trace.evals,
            "best": res.trace.best,
            "median": res.trace.median,
            "sigma": res.trace.sigma,
            "axis_ratio": res.trace.axis_ratio,
            "restart": res.trace.restart,
        },
        identifiability=ident,
        evals=res.evals,
        wall_time_s=wall,
        config={
            "torque_noise": noise,
            "cmaes": {
                k: (str(v) if isinstance(v, (torch.dtype, torch.device)) else v)
                for k, v in dataclasses.asdict(cm).items()
            },
            "device": cfg.device,
            "dtype": str(cfg.dtype),
            "evaluator": cfg.evaluator,
            "stop": res.stop,
            "n_samples": geometry.n_samples,
            "n_muscles": geometry.n_muscles,
            "protocol": protocol.name,
            "include_joint_passive": protocol.include_joint_passive,
            "activation": protocol.activation,
        },
    )


__all__ = [
    "CalibrationConfig",
    "CalibrationResult",
    "Parameterisation",
    "Protocol",
    "ProtocolGeometry",
    "TorqueEvaluator",
    "TorqueSample",
    "apply_multipliers",
    "base_name",
    "calibrate",
    "elastic_tension",
    "fit_summary",
    "fmg_group",
    "full_factors",
    "group_parameterisation",
    "identifiability",
    "joint_key",
    "native_tension",
    "probe_protocol",
    "regional_parameterisation",
    "torque_mj_forward",
    "torque_numpy",
]
