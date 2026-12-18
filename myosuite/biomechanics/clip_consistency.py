# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ground reaction that a kinematic clip implies on a body, and the joint moments that follow.

Played as pure kinematics on a floating-base model, a clip needs at every frame the
generalized force ``tau = M qacc + qfrc_bias`` (:func:`~myosuite.biomechanics.joint_kinetics.kinematic_inverse_dynamics`
with no measured loads). Its free-joint rows are the one wrench the ground must supply:
the implied ground reaction (:func:`implied_ground_wrench`), whose centre of pressure on
the floor follows from the force and moment (:func:`centre_of_pressure`). In single
support that whole wrench acts on the stance foot, so the joint moments of the stance
leg follow without force plates (:func:`single_support_moments`). A clip whose motion is
dynamically inconsistent with human gait (for example a trunk that pitches rigidly with
the pelvis) shows it here as implied moments outside the population range, whatever the
policy trained on it later does.

Conventions: world frame, z up, gravity along -z; forces in N, moments in N m about the
world origin; joint moments on the model coordinate of the same name, couplings reduced
onto the master coordinate (:func:`~myosuite.biomechanics.joint_kinetics.coordinate_basis`),
divided by body mass in the summaries (N m/kg; knee + flexion, ankle + dorsiflexion,
hip + flexion and + adduction). Gait cycles run from one heel strike of the analysed leg
to the next, sampled on 101 points.

Against a force plate (:func:`midstance_plate_check`): over mid single support the
implied centre of pressure relative to the stance ankle, and the implied ankle moment,
must match the plate's and the dataset's inverse dynamics of the same strides. Both
follow from whole-body motion and mass distribution alone, so a clip that misses them
misplaces the body over the foot (for example a trunk leaning back in the source's IK).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import emg_cohort as ec
from myosuite.biomechanics import joint_kinetics as jk
from myosuite.core import trajectory_contacts as tc
from myosuite.physics.joint_coupling import JointCouplings

GRAVITY = 9.81
"""Gravitational acceleration used for body-weight normalisation (m/s^2)."""

LATE_STANCE = (35.0, 50.0)
"""Late single support (% of the gait cycle) of the summaries."""

SUMMARY_COORDINATES: tuple[str, ...] = (
    "hip_flexion", "hip_adduction", "knee_angle", "ankle_angle",
)  # fmt: skip
"""Stance-leg coordinates (without the side suffix) of :func:`clip_consistency`."""


MIDSTANCE = (25.0, 60.0)
"""Window of :func:`midstance_plate_check` (% of stance): single support in every
source checked, before the heel rises."""


def finite_difference_velocity(
    model: mujoco.MjModel, qpos: np.ndarray, dt: float
) -> np.ndarray:
    """``(T, nv)`` central-difference velocities on the configuration manifold (one-sided at the ends)."""
    q = np.asarray(qpos, dtype=float)
    v = np.zeros((len(q), model.nv))
    for k in range(len(q)):
        a, b = max(k - 1, 0), min(k + 1, len(q) - 1)
        mujoco.mj_differentiatePos(model, v[k], (b - a) * dt, q[a], q[b])
    return v


def _free_joint(model: mujoco.MjModel) -> tuple[int, int]:
    """Body and dof address of the model's only free joint."""
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError(f"expected one free joint, found {len(free)}")
    j = int(free[0])
    return int(model.jnt_bodyid[j]), int(model.jnt_dofadr[j])


@dataclass(frozen=True)
class GroundWrench:
    """Ground reaction a motion implies, per frame.

    Attributes:
        force: ``(T, 3)`` force of the ground on the body [N], world frame.
        moment: ``(T, 3)`` its moment about the world origin [N m].
        com: ``(T, 3)`` whole-body centre of mass [m].
    """

    force: np.ndarray
    moment: np.ndarray
    com: np.ndarray

    def moment_about_com(self) -> np.ndarray:
        """``(T, 3)`` moment about the centre of mass [N m] (the rate of angular momentum)."""
        return self.moment - np.cross(self.com, self.force)


def implied_ground_wrench(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    dt: float,
    lowpass_hz: float | None = 6.0,
) -> GroundWrench:
    """The single external wrench that makes the model follow a motion.

    Args:
        model: Floating-base model with one free joint.
        qpos: ``(T, nq)`` positions.
        qvel: ``(T, nv)`` velocities (MuJoCo convention), e.g. from
            :func:`finite_difference_velocity`.
        dt: Frame period [s].
        lowpass_hz: Zero-lag low-pass of the velocities before they are
            differentiated; ``None`` uses them as they are.

    Returns:
        The wrench and the centre of mass.
    """
    v = jk.lowpass(qvel, 1.0 / dt, lowpass_hz)
    tau = jk.kinematic_inverse_dynamics(model, qpos, v, dt, {})
    root, adr = _free_joint(model)
    d = mujoco.MjData(model)
    force = tau[:, adr : adr + 3].copy()
    moment = np.zeros_like(force)
    com = np.zeros_like(force)
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        # free-joint angular rows are body-frame torques about the root origin
        moment[k] = d.xmat[root].reshape(3, 3) @ tau[k, adr + 3 : adr + 6] + np.cross(
            d.xpos[root], force[k]
        )
        com[k] = d.subtree_com[root]
    return GroundWrench(force, moment, com)


def centre_of_pressure(
    force: np.ndarray, moment: np.ndarray, height: float = 0.0
) -> np.ndarray:
    """``(T, 3)`` point on the plane ``z = height`` where the wrench has no horizontal moment.

    Args:
        force: ``(T, 3)`` force [N].
        moment: ``(T, 3)`` moment about the world origin [N m].
        height: Floor height [m].

    Returns:
        The centre of pressure; NaN where the vertical force vanishes.
    """
    f, m = np.atleast_2d(force), np.atleast_2d(moment)
    fz = np.where(np.abs(f[:, 2]) > 1e-9, f[:, 2], np.nan)
    x = (height * f[:, 0] - m[:, 1]) / fz
    y = (m[:, 0] + height * f[:, 1]) / fz
    return np.stack([x, y, np.full(len(f), float(height))], axis=1)


def single_support_moments(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    dt: float,
    foot_body: str,
    lowpass_hz: float | None = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Net generalized forces when the whole implied ground wrench acts on one foot.

    The wrench on the subtree of *foot_body* (force and moment about the world origin)
    that produces the free-joint rows of ``M qacc + qfrc_bias`` is solved exactly; the
    joint rows minus its generalized force are the net joint moments. Valid in single
    support, and for the dofs proximal to *foot_body* and its own joint.

    Args:
        model: Floating-base model with one free joint.
        qpos: ``(T, nq)`` positions.
        qvel: ``(T, nv)`` velocities.
        dt: Frame period [s].
        foot_body: Body that carries the ground wrench (e.g. ``calcn_r``).
        lowpass_hz: As in :func:`implied_ground_wrench`.

    Returns:
        ``(T, nv)`` net generalized forces (free-joint rows ~0) and the ``(T, 6)``
        ground wrench (force, moment about the origin).
    """
    v = jk.lowpass(qvel, 1.0 / dt, lowpass_hz)
    tau = jk.kinematic_inverse_dynamics(model, qpos, v, dt, {})
    _, adr = _free_joint(model)
    body = model.body(foot_body).id
    d = mujoco.MjData(model)
    out, wrench = np.zeros_like(tau), np.zeros((len(qpos), 6))
    zero = np.zeros(3)
    unit = np.eye(6)
    a = np.zeros((model.nv, 6))
    col = np.zeros(model.nv)
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        for i in range(6):
            col[:] = 0.0
            mujoco.mj_applyFT(model, d, unit[i, :3], unit[i, 3:], zero, body, col)
            a[:, i] = col
        w = np.linalg.solve(a[adr : adr + 6], tau[k, adr : adr + 6])
        wrench[k] = w
        out[k] = tau[k] - a @ w
    return out, wrench


def coordinate_moment(
    model: mujoco.MjModel,
    couplings: JointCouplings,
    qpos: np.ndarray,
    tau: np.ndarray,
    joint: str,
) -> np.ndarray:
    """``(T,)`` generalized force on an independent coordinate, reduced over its couplings [N m]."""
    dof = int(model.jnt_dofadr[model.joint(joint).id])
    g = jk.coordinate_basis(couplings, qpos, dof, model.nv)
    return (np.asarray(tau) * g).sum(axis=1)


def phase_curves(x: np.ndarray, t: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """``(K, 101)`` per-cycle curves of a ``(T,)`` signal (NaN where it is NaN)."""
    if not len(cycles):
        return np.zeros((0, 101))
    return ec.cycle_curves(np.asarray(x, dtype=float), t, np.asarray(cycles))[..., 0]


def window_mean(curves: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """``(K,)`` mean of 101-point cycle curves over ``lo``-``hi`` % (inclusive; NaN ignored)."""
    p = np.linspace(0.0, 100.0, curves.shape[-1])
    sel = curves[..., (p >= lo - 1e-9) & (p <= hi + 1e-9)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(sel, axis=-1)


def window_travel(curves: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """``(K,)`` last minus first finite value of each cycle curve within ``lo``-``hi`` %."""
    p = np.linspace(0.0, 100.0, curves.shape[-1])
    sel = curves[..., (p >= lo - 1e-9) & (p <= hi + 1e-9)]
    out = np.full(len(sel), np.nan)
    for i, c in enumerate(sel):
        f = np.flatnonzero(np.isfinite(c))
        if len(f) > 1:
            out[i] = c[f[-1]] - c[f[0]]
    return out


def gait_cycles(heel_strikes: Sequence[float], drop_ends: bool = True) -> np.ndarray:
    """``(K, 2)`` cycles between consecutive heel strikes [s]; without the first and last if *drop_ends* and K > 3."""
    hs = np.asarray(heel_strikes, dtype=float)
    cyc = np.stack([hs[:-1], hs[1:]], axis=1) if len(hs) > 1 else np.zeros((0, 2))
    return cyc[1:-1] if drop_ends and len(cyc) > 3 else cyc


def clip_consistency(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dt: float,
    stance: np.ndarray,
    cycles: np.ndarray,
    side: str = "r",
    window: tuple[float, float] = LATE_STANCE,
    lowpass_hz: float | None = 6.0,
    coordinates: Sequence[str] = SUMMARY_COORDINATES,
) -> dict[str, float | int]:
    """Implied late-single-support kinetics of a clip on a body.

    Args:
        model: Floating-base model with ``calcn_<side>`` feet and the named coordinates.
        qpos: ``(T, nq)`` clip positions.
        dt: Frame period [s].
        stance: ``(T, 2)`` booleans, columns left and right.
        cycles: ``(K, 2)`` gait cycles of *side* [s, clip time].
        side: ``"r"`` or ``"l"``.
        window: Phase window [% of the cycle]; only single-support frames count.
        lowpass_hz: Velocity low-pass before differentiation [Hz].
        coordinates: Stance-leg coordinates without the side suffix.

    Returns:
        ``<coordinate>_moment_nm_kg``: mean net moment over the window (cycle mean);
        ``cop_travel_m``: forward travel of the implied centre of pressure over the
        window (negative: it moves backward); ``cop_ahead_m``: its mean distance
        ahead of the ``calcn_<side>`` origin; ``ss_cop_travel_m``: travel over the
        whole single support; ``fz_bw`` and ``ffwd_bw``: mean implied vertical and
        forward force over the window [body weights]; ``n_cycles``.
    """
    q = np.asarray(qpos, dtype=float)
    v = finite_difference_velocity(model, q, dt)
    mass = float(model.body_mass.sum())
    t = np.arange(len(q)) * dt
    si = "lr".index(side)
    ss = stance[:, si] & ~stance[:, 1 - si]
    wr = implied_ground_wrench(model, q, v, dt, lowpass_hz)
    fwd = np.r_[tc.walk_direction(model, q), 0.0]
    cop = centre_of_pressure(wr.force, wr.moment)
    d = mujoco.MjData(model)
    foot = model.body(f"calcn_{side}").id
    heel = np.zeros((len(q), 3))
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(model, d)
        heel[k] = d.xpos[foot]
    ahead = np.where(ss, (cop - heel) @ fwd, np.nan)
    tau, _ = single_support_moments(model, q, v, dt, f"calcn_{side}", lowpass_hz)
    couplings = JointCouplings.from_model(model)
    lo, hi = window
    out: dict[str, float | int] = {"n_cycles": len(cycles)}
    for c in coordinates:
        m = coordinate_moment(model, couplings, q, tau, f"{c}_{side}") / mass
        out[f"{c}_moment_nm_kg"] = _cycle_mean(
            window_mean(phase_curves(np.where(ss, m, np.nan), t, cycles), lo, hi)
        )
    ac = phase_curves(ahead, t, cycles)
    out["cop_ahead_m"] = _cycle_mean(window_mean(ac, lo, hi))
    out["cop_travel_m"] = _cycle_mean(window_travel(ac, lo, hi))
    out["ss_cop_travel_m"] = _cycle_mean(window_travel(ac, 0.0, 100.0))
    bw = mass * GRAVITY
    for key, x in (("fz_bw", wr.force[:, 2]), ("ffwd_bw", wr.force @ fwd)):
        out[key] = _cycle_mean(
            window_mean(phase_curves(np.where(ss, x / bw, np.nan), t, cycles), lo, hi)
        )
    return out


@dataclass(frozen=True)
class PlateStance:
    """One leg's stances measured on a force plate, on the plate's clock.

    Attributes:
        time: ``(S,)`` sample times [s].
        cop_ahead_m: ``(S,)`` the plate's centre of pressure minus the stance ankle
            centre along the walking direction [m]; NaN where the plate is unloaded.
        single_support: ``(S,)`` booleans: the other foot carries no load.
        stances: ``(K, 2)`` complete stances of the leg [s].
        ankle_moment_nm_kg: ``(S,)`` the dataset's inverse-dynamics ankle moment
            [N m/kg, + dorsiflexion]; NaN where it has none.
    """

    time: np.ndarray
    cop_ahead_m: np.ndarray
    single_support: np.ndarray
    stances: np.ndarray
    ankle_moment_nm_kg: np.ndarray


def implied_cop_from_ankle(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dt: float,
    side: str = "r",
    lowpass_hz: float | None = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Implied centre of pressure relative to the stance ankle, and the implied ankle moment.

    Args:
        model: Floating-base model with ``calcn_<side>`` and ``ankle_angle_<side>``.
        qpos: ``(T, nq)`` clip positions.
        dt: Frame period [s].
        side: ``"r"`` or ``"l"``.
        lowpass_hz: As in :func:`implied_ground_wrench`.

    Returns:
        ``(T,)`` centre of pressure minus the ``ankle_angle_<side>`` joint centre along
        the walking direction [m], and ``(T,)`` net ankle moment when the whole implied
        wrench acts on that foot [N m/kg, + dorsiflexion]; both mean something only in
        single support of that leg.
    """
    q = np.asarray(qpos, dtype=float)
    v = finite_difference_velocity(model, q, dt)
    wr = implied_ground_wrench(model, q, v, dt, lowpass_hz)
    fwd = np.r_[tc.walk_direction(model, q), 0.0]
    cop = centre_of_pressure(wr.force, wr.moment)
    j = model.joint(f"ankle_angle_{side}").id
    d = mujoco.MjData(model)
    ankle = np.zeros((len(q), 3))
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(model, d)
        ankle[k] = d.xanchor[j]
    tau, _ = single_support_moments(model, q, v, dt, f"calcn_{side}", lowpass_hz)
    couplings = JointCouplings.from_model(model)
    moment = coordinate_moment(model, couplings, q, tau, f"ankle_angle_{side}")
    return (cop - ankle) @ fwd, moment / float(model.body_mass.sum())


def midstance_plate_check(
    plate: PlateStance,
    clip_time: np.ndarray,
    clip_cop_ahead_m: np.ndarray,
    clip_ankle_nm_kg: np.ndarray,
    window: tuple[float, float] = MIDSTANCE,
) -> dict[str, Any]:
    """A clip's implied mid-stance centre of pressure and ankle moment against its plate.

    Every complete plate stance inside the clip is cut into 101 points; over *window*
    (% of stance), on the points where the plate shows single support, the clip's and
    the plate's values are averaged per stance.

    Args:
        plate: The measured stances (:class:`PlateStance`).
        clip_time: ``(T,)`` clip frame times on the plate's clock [s].
        clip_cop_ahead_m: ``(T,)`` from :func:`implied_cop_from_ankle`.
        clip_ankle_nm_kg: ``(T,)`` from :func:`implied_cop_from_ankle`.
        window: Phase window [% of stance].

    Returns:
        ``plate_cop_ahead_m``, ``clip_cop_ahead_m``, ``cop_offset_m`` (clip minus
        plate), ``plate_ankle_nm_kg``, ``clip_ankle_nm_kg``, ``ankle_offset_nm_kg``
        (means over stances), ``n_stances``, and the mean 101-point stance curves
        ``curves`` (``plate_cop``, ``clip_cop``, ``plate_ankle``, ``clip_ankle``; NaN
        outside single support).
    """
    t = np.asarray(clip_time, dtype=float)
    st = np.asarray(plate.stances, dtype=float).reshape(-1, 2)
    st = st[(st[:, 0] >= t[0]) & (st[:, 1] <= t[-1])]
    single = phase_curves(plate.single_support.astype(float), plate.time, st) > 1 - 1e-9
    curves = {
        "plate_cop": phase_curves(plate.cop_ahead_m, plate.time, st),
        "clip_cop": phase_curves(clip_cop_ahead_m, t, st),
        "plate_ankle": phase_curves(plate.ankle_moment_nm_kg, plate.time, st),
        "clip_ankle": phase_curves(clip_ankle_nm_kg, t, st),
    }
    curves = {k: np.where(single, c, np.nan) for k, c in curves.items()}
    per = {k: window_mean(c, *window) for k, c in curves.items()}
    out: dict[str, Any] = {
        "plate_cop_ahead_m": _cycle_mean(per["plate_cop"]),
        "clip_cop_ahead_m": _cycle_mean(per["clip_cop"]),
        "cop_offset_m": _cycle_mean(per["clip_cop"] - per["plate_cop"]),
        "plate_ankle_nm_kg": _cycle_mean(per["plate_ankle"]),
        "clip_ankle_nm_kg": _cycle_mean(per["clip_ankle"]),
        "ankle_offset_nm_kg": _cycle_mean(per["clip_ankle"] - per["plate_ankle"]),
        "n_stances": len(st),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["curves"] = {k: np.nanmean(c, axis=0) for k, c in curves.items()}
    return out


def _cycle_mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")
