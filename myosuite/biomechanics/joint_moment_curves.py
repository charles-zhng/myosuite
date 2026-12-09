# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Model joint moment against angle and velocity: isometric, isokinetic, passive.

A :class:`Condition` is one dynamometer test: a joint action (or a passive
sweep), the posture of the other joints, a joint speed and what the
measurement contains. :func:`condition_torque` gives the model's moment at given
angles, :func:`isokinetic_sweep` along a whole constant-speed movement.

* Maximal efforts use the strength calibration's evaluator
  (:func:`~myosuite.biomechanics.cmaes_calibration.probe_protocol` and
  :func:`~myosuite.biomechanics.cmaes_calibration.torque_numpy`): agonists at
  activation 1, the body held, coupled joints projected, gravity excluded.
  ``total`` adds every muscle's passive force and the joint passive generalised
  force (ligaments, springs, damping at the test speed), ``active`` subtracts the
  zero-activation torque, ``passive`` is the zero-activation torque.
* Rigid-tendon muscles depend on the pose and the MTU velocity only, so an
  isokinetic moment is a function of angle and speed.
* Elastic-tendon muscles are integrated along the movement: the fibre starts at
  static equilibrium at the sweep's first angle (activation already on) and
  follows :func:`~myosuite.physics.elastic_muscle.elastic_muscle_step` while
  the joint turns at constant speed, so the fibre does not move at the joint's
  speed. Isometric conditions use the static equilibrium.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics.cmaes_calibration_refs import NORMATIVE_ACTIONS
from myosuite.physics import elastic_muscle as em

SWEEP_RANGE_DEG: dict[str, tuple[float, float]] = {
    "hip_flexion": (-10.0, 100.0),
    "hip_adduction": (-40.0, 10.0),
    "hip_rotation": (-35.0, 35.0),
    "knee_angle": (0.0, 100.0),
    "ankle_angle": (-40.0, 20.0),
    "subtalar_angle": (-20.0, 20.0),
}
"""Dynamometer range of motion per joint [deg, model convention]; a concentric
sweep runs across it in the effort direction, an eccentric one against it."""

PEAK_SKIP_FRACTION = 0.1
"""Leading fraction of a sweep left out of its peak (the acceleration window)."""


@dataclass(frozen=True)
class Condition:
    """One dynamometer test.

    Attributes:
        action: ``NORMATIVE_ACTIONS`` key, or ``"passive"``.
        joint: Tested joint stem (``knee_angle``).
        posture_deg: Other joints [deg] as sorted ``(stem, angle)`` pairs.
        velocity_deg_s: Concentric (> 0) or eccentric (< 0) speed [deg/s].
        measure: ``"total"``, ``"active"`` or ``"passive"``.
    """

    action: str
    joint: str
    posture_deg: tuple[tuple[str, float], ...]
    velocity_deg_s: float = 0.0
    measure: str = "total"

    @classmethod
    def make(
        cls,
        action: str,
        joint: str,
        posture_deg: Mapping[str, float],
        velocity_deg_s: float = 0.0,
        measure: str = "total",
    ) -> Condition:
        """Build with a posture mapping (rounded to 0.01 deg so equal tests coincide)."""
        if action == "passive":
            measure, velocity_deg_s = "passive", 0.0
        elif measure not in ("total", "active"):
            raise ValueError(f"measure of an effort must be total or active: {measure}")
        pose = tuple(sorted((k, round(float(v), 2)) for k, v in posture_deg.items()))
        return cls(action, joint, pose, float(velocity_deg_s), measure)

    @property
    def direction(self) -> int:
        """Effort direction along the model coordinate (+1 for passive)."""
        return 1 if self.action == "passive" else NORMATIVE_ACTIONS[self.action][2]


def samples(
    cond: Condition, angles_deg: Sequence[float], *, side: str = "r"
) -> list[cc.TorqueSample]:
    """Dynamometer samples of *cond* at *angles_deg* on one side."""
    posture = {f"{k}_{side}": math.radians(v) for k, v in cond.posture_deg}
    om = cond.direction * math.radians(cond.velocity_deg_s)
    return [
        cc.TorqueSample(
            joint=f"{cond.joint}_{side}",
            angle=math.radians(float(a)),
            direction=cond.direction,
            velocity=om,
            posture=posture,
        )
        for a in angles_deg
    ]


def geometry(
    model: mujoco.MjModel,
    cond: Condition,
    angles_deg: Sequence[float],
    *,
    side: str = "r",
) -> cc.ProtocolGeometry:
    """Pose-only quantities of *cond* at *angles_deg* (activation zero if passive)."""
    proto = cc.Protocol(
        samples=tuple(samples(cond, angles_deg, side=side)),
        include_joint_passive=cond.measure != "active",
        active_only=cond.measure == "active",
    )
    g = cc.probe_protocol(model, proto)
    if cond.measure == "passive":
        g = dataclasses.replace(g, activation=np.zeros_like(g.activation))
    return g


def subset(geom: cc.ProtocolGeometry, keep: np.ndarray) -> cc.ProtocolGeometry:
    """*geom* restricted to the muscles of the boolean mask *keep*."""
    return dataclasses.replace(
        geom,
        muscles=geom.muscles[keep],
        names=tuple(n for n, k in zip(geom.names, keep, strict=True) if k),
        arm=geom.arm[:, keep],
        length=geom.length[:, keep],
        velocity=geom.velocity[:, keep],
        activation=geom.activation[:, keep],
        gainprm=geom.gainprm[keep],
        biasprm=geom.biasprm[keep],
        lengthrange=geom.lengthrange[keep],
        elastic=geom.elastic[keep],
        dynprm=geom.dynprm[keep],
    )


def static_torque(geom: cc.ProtocolGeometry) -> np.ndarray:
    """Torque of every sample along its effort direction [N m] (``direction · τ``).

    Native muscles at their MTU velocity, elastic muscles at static equilibrium.
    """
    ones = np.ones(geom.n_muscles)
    return geom.directions * cc.torque_numpy(geom, ones, ones)


def _elastic_tension(
    geom: cc.ProtocolGeometry, dt: float, activation: np.ndarray
) -> np.ndarray:
    """Tendon tension ``(S, M)`` of elastic muscles moved through the samples in order."""
    p = em.ElasticMuscleParams.from_prm(geom.dynprm, geom.gainprm, geom.biasprm)
    lmt = geom.length
    vmt = np.zeros_like(lmt)
    vmt[:-1] = np.diff(lmt, axis=0) / dt
    vmt[-1] = vmt[-2] if len(lmt) > 1 else 0.0
    lm = em.equilibrium_fiber_length(lmt[0], activation[0], p)
    out = np.zeros_like(lmt)
    for k in range(len(lmt)):
        res = em.elastic_muscle_step(
            lm, activation[k], activation[k], lmt[k], vmt[k], dt, p
        )
        out[k] = -res.force
        lm = res.fiber_length_next
    return out


def sweep_angles(
    model: mujoco.MjModel,
    cond: Condition,
    *,
    side: str = "r",
    step_deg: float = 0.5,
    span_deg: tuple[float, float] | None = None,
) -> np.ndarray:
    """Angles [deg] of a constant-speed sweep in the order the joint passes them.

    The span (:data:`SWEEP_RANGE_DEG` by default) is clipped to the joint range; a
    concentric sweep moves in the effort direction, an eccentric one against it.
    """
    lo, hi = span_deg or SWEEP_RANGE_DEG[cond.joint]
    jr = np.degrees(model.jnt_range[model.joint(f"{cond.joint}_{side}").id])
    if model.jnt_limited[model.joint(f"{cond.joint}_{side}").id]:
        lo, hi = max(lo, float(jr[0])), min(hi, float(jr[1]))
    n = max(2, int(round((hi - lo) / step_deg)) + 1)
    a = np.linspace(lo, hi, n)
    forward = cond.direction * (1 if cond.velocity_deg_s >= 0 else -1) > 0
    return a if forward else a[::-1]


def isokinetic_sweep(
    model: mujoco.MjModel,
    cond: Condition,
    *,
    side: str = "r",
    step_deg: float = 0.5,
    span_deg: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Moment along a constant-speed movement: ``(angles [deg], torque [N m])``.

    Torque is along the effort direction (signed along the coordinate for
    passive). Rigid muscles are evaluated pointwise; elastic muscles are
    integrated along the sweep (see the module docstring). With ``active``
    measures the zero-activation movement is subtracted.
    """
    angles = sweep_angles(model, cond, side=side, step_deg=step_deg, span_deg=span_deg)
    geom = geometry(model, cond, angles, side=side)
    if cond.velocity_deg_s == 0.0 or not geom.elastic.any():
        return angles, static_torque(geom)
    dt = math.radians(abs(angles[1] - angles[0])) / math.radians(
        abs(cond.velocity_deg_s)
    )
    el = geom.elastic
    nat = subset(dataclasses.replace(geom, active_only=False), ~el)
    ela = subset(geom, el)

    def total(act_nat: np.ndarray, act_el: np.ndarray, fixed: bool) -> np.ndarray:
        g = dataclasses.replace(nat, activation=act_nat)
        if not fixed:
            g = dataclasses.replace(g, fixed=np.zeros_like(g.fixed))
        ones = np.ones(g.n_muscles)
        t = cc.torque_numpy(g, ones, ones)
        t = t + (_elastic_tension(ela, dt, act_el) * ela.arm).sum(-1)
        return geom.directions * t

    out = total(nat.activation, ela.activation, not geom.active_only)
    if geom.active_only:
        out = out - total(
            np.zeros_like(nat.activation), np.zeros_like(ela.activation), False
        )
    return angles, out


def sweep_peak(angles: np.ndarray, torque: np.ndarray) -> tuple[float, float]:
    """``(peak torque, angle of the peak)`` of a sweep, after the acceleration window."""
    skip = int(PEAK_SKIP_FRACTION * len(angles))
    i = skip + int(np.argmax(torque[skip:]))
    return float(torque[i]), float(angles[i])


def condition_torque(
    model: mujoco.MjModel,
    cond: Condition,
    angles_deg: Sequence[float],
    *,
    side: str = "r",
) -> np.ndarray:
    """Model moment of *cond* at *angles_deg* [N m] (effort direction; signed passive).

    Elastic muscles at nonzero speed are read off :func:`isokinetic_sweep`
    (linear interpolation); everything else is evaluated at the angles.
    """
    angles = np.asarray(angles_deg, dtype=float)
    if cond.velocity_deg_s != 0.0 and em.has_elastic_muscles(model):
        a, t = isokinetic_sweep(model, cond, side=side)
        order = np.argsort(a)
        return np.interp(angles, a[order], t[order])
    return static_torque(geometry(model, cond, angles, side=side))


__all__ = [
    "Condition",
    "PEAK_SKIP_FRACTION",
    "SWEEP_RANGE_DEG",
    "condition_torque",
    "geometry",
    "isokinetic_sweep",
    "samples",
    "static_torque",
    "subset",
    "sweep_angles",
    "sweep_peak",
]
