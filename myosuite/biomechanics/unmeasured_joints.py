# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fill joints that a motion recording did not measure: trunk and arm swing.

Lower-body gait recordings (e.g. Camargo et al. 2021) lock the lumbar joint and have
no arm data. Mapped onto a full body, the trunk then pitches, lists and rotates rigidly
with the pelvis and the arms hang still, and the whole-body angular momentum the clip
implies is that of this rigid upper body, not a walking person's. Two fills replace those joints with measured human
behaviour, never with another data set's motion:

* :func:`hold_thorax_orientation` sets the lumbar angles so that the thorax keeps its
  cycle-mean orientation in the world about the chosen axes, instead of following the
  pelvis. The lumbar joints change only where the source holds them fixed, so no
  measured coordinate is altered.
* :func:`apply_arm_swing` swings the shoulders and elbows with the first-harmonic
  model of Hejrati et al. (2016, Hum Mov Sci 49:104, Eqs. 5-9; shoulder and elbow
  joint angles relative to the thorax, treadmill walking at four speeds), timed from
  the contralateral heel strikes, at the speed, stature and mass given
  (:func:`hejrati2016_arm_swing`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from myosuite.core import trajectory_contacts as tc
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

TRUNK_AXES: tuple[str, ...] = ("pitch", "list", "rotation")
"""Thorax axes :func:`hold_thorax_orientation` can hold: sagittal, frontal, transverse."""

LUMBAR_JOINTS: dict[str, str] = {
    "pitch": "flex_extension",
    "list": "lat_bending",
    "rotation": "axial_rotation",
}
"""Master lumbar joint that turns the thorax about each axis (myo_sim's L5/S1 drivers)."""

_SPINE_AXES = {"pitch": "FE", "list": "LB", "rotation": "AR"}


def _region_share(
    model: mujoco.MjModel, couplings: JointCouplings, master: str, levels: Sequence[str]
) -> float:
    """Master angle per unit total angle of a coupled spine region."""
    q = np.array(model.qpos0, dtype=float)
    q[model.jnt_qposadr[model.joint(master).id]] += 1.0
    project_joint_couplings(couplings, q)
    total = sum(
        q[model.jnt_qposadr[model.joint(j).id]]
        - model.qpos0[model.jnt_qposadr[model.joint(j).id]]
        for j in levels
    )
    return 1.0 / float(total)


def trunk_rhythm(
    model: mujoco.MjModel, lumbar: Mapping[str, str] = LUMBAR_JOINTS
) -> dict[str, dict[str, float]]:
    """Per thorax axis, the master joints that turn it and their rate per unit trunk angle.

    Without a thoracic spine the lumbar master alone turns the thorax (rate 1). With
    one (:mod:`~myosuite.core.fullbody_v2.thoracic_spine`), a trunk angle is shared
    between the lumbar and thoracic regions in proportion to their measured total
    ranges (``spine_params`` and ``thoracic_params``); each region's master takes
    its rhythm share of the region's angle.

    Args:
        model: Model with the lumbar master joints.
        lumbar: Axis -> master lumbar joint.

    Returns:
        ``{axis: {joint: rate}}`` for every axis of :data:`TRUNK_AXES`.
    """
    from myosuite.core.fullbody_v2 import anatomy_spine  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data.spine_params import (  # noqa: PLC0415
        load_spine_params,
    )
    from myosuite.core.fullbody_v2.data.thoracic_params import (  # noqa: PLC0415
        load_thoracic_params,
    )

    if not ts.has_thoracic_spine(model):
        return {a: {lumbar[a]: 1.0} for a in TRUNK_AXES}
    couplings = JointCouplings.from_model(model)
    lumbar_p, thoracic_p = load_spine_params(), load_thoracic_params()
    out = {}
    for a in TRUNK_AXES:
        axis = _SPINE_AXES[a]
        regions = (
            (lumbar[a], anatomy_spine.level_joints(axis)),
            (ts.master_joint(axis), ts.level_joints(axis)),
        )
        span = [float(np.diff(p.range_of(axis))[0]) for p in (lumbar_p, thoracic_p)]
        out[a] = {
            master: _region_share(model, couplings, master, levels) * s / sum(span)
            for (master, levels), s in zip(regions, span, strict=True)
        }
    return out


def _thorax_angles(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos: np.ndarray,
    body: int,
    frame: np.ndarray,
    standing: np.ndarray,
) -> np.ndarray:
    """``(T, 3)`` pitch (+ forward lean), list (+ toward the left) and rotation (+ to the left) [rad].

    The angles are those of the body's rotation from its ``qpos0`` orientation,
    expressed in the walking frame (``frame`` rows: forward, left, up).
    """
    out = np.zeros((len(qpos), 3))
    for k, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        u = frame @ data.xmat[body].reshape(3, 3) @ standing.T @ frame.T
        out[k] = (
            np.arctan2(u[0, 2], u[2, 2]),
            np.arctan2(u[1, 2], u[2, 2]),
            np.arctan2(u[1, 0], u[0, 0]),
        )
    return out


def hold_thorax_orientation(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    axes: Sequence[str] = ("pitch",),
    thorax: str = "torso",
    lumbar: Mapping[str, str] = LUMBAR_JOINTS,
    iterations: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Set the trunk angles so the thorax keeps its mean world orientation about *axes*.

    Per frame, one trunk coordinate per axis in *axes* is solved (Newton steps with
    a finite-difference Jacobian, couplings projected after every step) so that the
    thorax's pitch, list or rotation in the walking frame equals its mean over the
    clip; the other axes keep the clip's thorax motion. The coordinate drives the
    master joints of :func:`trunk_rhythm`: the lumbar master alone, or the lumbar
    and thoracic masters by the measured regional ranges. Pass a clip of whole gait
    cycles so the mean is the cycle mean.

    Args:
        model: Model with one free joint, the *thorax* body and the lumbar joints.
        qpos: ``(T, nq)`` clip.
        axes: Subset of :data:`TRUNK_AXES`.
        thorax: Body whose orientation is held.
        lumbar: Axis -> master lumbar joint.
        iterations: Newton steps.

    Returns:
        The clip with new trunk angles, and per axis the thorax angle's standard
        deviation before and after, the largest and RMS lumbar master change and
        the largest change of every driven master (``joint_change_max_deg``) [deg].

    Raises:
        ValueError: For an unknown axis.
    """
    unknown = [a for a in axes if a not in TRUNK_AXES]
    if unknown or not axes:
        raise ValueError(f"axes must be a non-empty subset of {TRUNK_AXES}, got {axes}")
    sel = [TRUNK_AXES.index(a) for a in axes]
    rhythm = trunk_rhythm(model, lumbar)
    names = [j for a in axes for j in rhythm[a]]
    ids = np.array([model.joint(j).id for j in names])
    adr = model.jnt_qposadr[ids]
    # rate[k, i]: driven joint k per unit trunk coordinate i
    rate = np.zeros((len(names), len(axes)))
    for i, a in enumerate(axes):
        for j, r in rhythm[a].items():
            rate[names.index(j), i] = r
    lo, hi = model.jnt_range[ids, 0], model.jnt_range[ids, 1]
    limited = model.jnt_limited[ids].astype(bool)
    lum = np.array([names.index(lumbar[a]) for a in axes])
    couplings = JointCouplings.from_model(model)
    body = model.body(thorax).id
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, d)
    standing = d.xmat[body].reshape(3, 3).copy()
    fwd = np.r_[tc.walk_direction(model, qpos), 0.0]
    frame = np.stack([fwd, np.cross([0.0, 0.0, 1.0], fwd), [0.0, 0.0, 1.0]])

    def angles(q: np.ndarray) -> np.ndarray:
        return _thorax_angles(model, d, q, body, frame, standing)[:, sel]

    q = np.array(qpos, dtype=float)
    before = angles(q)
    target = before.mean(axis=0)
    h = 1e-4
    for _ in range(iterations):
        a0 = angles(q)
        jac = np.zeros((len(q), len(sel), len(sel)))
        for i in range(len(sel)):
            qp = q.copy()
            qp[:, adr] += h * rate[:, i]
            project_joint_couplings(couplings, qp)
            jac[:, :, i] = (angles(qp) - a0) / h
        step = np.linalg.solve(jac, (target - a0)[..., None])[..., 0]
        q[:, adr] += step @ rate.T
        q[:, adr] = np.where(limited, np.clip(q[:, adr], lo, hi), q[:, adr])
        project_joint_couplings(couplings, q)
    after = angles(q)
    change = np.degrees(q[:, adr] - np.asarray(qpos)[:, adr])
    at_limit = limited & ((q[:, adr] <= lo) | (q[:, adr] >= hi))
    info = {
        a: {
            "joint": lumbar[a],
            "thorax_sd_deg_before": float(np.degrees(before[:, i].std())),
            "thorax_sd_deg_after": float(np.degrees(after[:, i].std())),
            "thorax_mean_deg": float(np.degrees(target[i])),
            "lumbar_change_max_deg": float(np.abs(change[:, lum[i]]).max()),
            "lumbar_change_rms_deg": float(np.sqrt((change[:, lum[i]] ** 2).mean())),
            "joint_change_max_deg": {
                j: float(np.abs(change[:, names.index(j)]).max()) for j in rhythm[a]
            },
            "frames_at_limit": int(
                at_limit[:, [names.index(j) for j in rhythm[a]]].any(axis=1).sum()
            ),
        }
        for i, a in enumerate(axes)
    }
    return q, info


@dataclass(frozen=True)
class ArmSwing:
    """First-harmonic sagittal arm swing (angles in deg, phases in deg of the gait cycle).

    Attributes:
        shoulder_amplitude: Half the shoulder flexion range.
        shoulder_offset: Mean shoulder flexion (+ flexion).
        shoulder_phase: Hejrati's ``phi_sh``: maximum shoulder flexion comes
            ``-phi_sh / 360`` cycles after the contralateral heel strike.
        elbow_amplitude: Half the elbow flexion range.
        elbow_offset: Mean elbow flexion.
        elbow_lag: Maximum elbow flexion after maximum ipsilateral shoulder flexion.
        source: Citation.
    """

    shoulder_amplitude: float
    shoulder_offset: float
    shoulder_phase: float
    elbow_amplitude: float
    elbow_offset: float
    elbow_lag: float
    source: str


HEJRATI_ELBOW_LAG = 0.67 * 23.66 + 0.33 * 3.25
"""Elbow-after-shoulder relative phase [deg]: the trial-weighted mean of Hejrati et al.'s
two patterns (23.66 deg in 67 % of trials, 3.25 deg in 33 %; their Section 3.2)."""


def hejrati2016_arm_swing(
    speed: float, height: float, mass: float, male: bool = True, slope: float = 0.0
) -> ArmSwing:
    """Arm swing of Hejrati et al. (2016), Eqs. 5-9, for a walker and speed.

    Args:
        speed: Walking speed [m/s] (the study covered each subject's slow to fastest
            treadmill speed).
        height: Stature [m].
        mass: Body mass [kg].
        male: Sex term ``g`` of Eqs. 7-9.
        slope: Surface slope [deg].

    Returns:
        The swing.
    """
    h, m, v, s, g = height, mass, speed, slope, float(male)
    a_sh = (
        -359 * h + 74.07 * v + 107 * h**2 + 0.289 * m * v - 0.267 * m
        - 50.1 * h * v + 0.0995 * s + 323
    )  # fmt: skip
    return ArmSwing(
        shoulder_amplitude=a_sh,
        shoulder_offset=0.160 * s - 12.3 * h - 2.28 * v + 0.246 * v * s + 25.2,
        shoulder_phase=-40.2 * v + 1.55 * s + 8.26 * g + 41.2,
        elbow_amplitude=6.39 * v - 1.59 * g + 0.117 * s - 0.182 * v * s + 0.101,
        elbow_offset=26.4 * v - 6.69 * g + 0.458 * s - 0.722 * v * s + 2.155,
        elbow_lag=HEJRATI_ELBOW_LAG,
        source="Hejrati et al. 2016, Hum Mov Sci 49:104-115, Eqs. 5-9",
    )


def cycle_phase(
    t: np.ndarray, events: Sequence[float], period: float | None = None
) -> np.ndarray:
    """Gait cycles since the first event at each time (extrapolated past the ends).

    Args:
        t: Times [s].
        events: Event (heel-strike) times [s], increasing.
        period: Cycle time [s] used past the ends when there is only one event.

    Raises:
        ValueError: Without events, or with one event and no *period*.
    """
    ev = np.asarray(events, dtype=float)
    if len(ev) == 1 and period is not None:
        ev = np.array([ev[0], ev[0] + period])
    if len(ev) < 2:
        raise ValueError("need two events, or one and the period")
    k = np.clip(np.searchsorted(ev, t, side="right") - 1, 0, len(ev) - 2)
    return k + (t - ev[k]) / (ev[k + 1] - ev[k])


@dataclass(frozen=True)
class ArmJoints:
    """Model joints of one arm's sagittal swing (``{side}`` is replaced by ``r`` or ``l``).

    Attributes:
        plane: Plane-of-elevation joint, held at *flexion_plane*.
        elevation: Elevation joint (flexion in the flexion plane).
        elbow: Elbow flexion joint.
        flexion_plane: Plane of elevation of forward flexion [deg].
    """

    plane: str = "elv_angle_{side}"
    elevation: str = "shoulder_elv_{side}"
    elbow: str = "elbow_flexion_{side}"
    flexion_plane: float = 90.0


def apply_arm_swing(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    t: np.ndarray,
    heel_strikes: Mapping[str, Sequence[float]],
    swing: ArmSwing,
    joints: ArmJoints = ArmJoints(),
    elbow: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Swing both arms in the flexion plane, each timed from the contralateral heel strikes.

    The elevation joint cannot extend the arm behind the thorax in the flexion plane
    (it would need a 180 deg humeral rotation), so where the published swing would
    go below the joint's lower limit the whole swing is shifted forward by the
    shortfall; the shift is reported.

    Args:
        model: Model with the :class:`ArmJoints` of both sides.
        qpos: ``(T, nq)`` clip.
        t: ``(T,)`` frame times [s].
        heel_strikes: ``"l"``/``"r"`` -> heel-strike times [s] (clip time); a side
            with a single heel strike uses the median cycle time of both sides.
        swing: Amplitudes, offsets and phases (:func:`hejrati2016_arm_swing`).
        joints: Joint names.
        elbow: Also swing the elbows.

    Returns:
        The clip with the arm joints set (couplings projected) and the applied
        pattern per side.
    """
    q = np.array(qpos, dtype=float)
    info: dict[str, Any] = {"swing": asdict(swing)}
    periods = [np.diff(heel_strikes[s]) for s in "rl" if len(heel_strikes[s]) > 1]
    period = float(np.median(np.concatenate(periods))) if periods else None
    for side, other in (("r", "l"), ("l", "r")):
        ph = cycle_phase(np.asarray(t, dtype=float), heel_strikes[other], period)
        peak = -swing.shoulder_phase / 360.0
        sh = swing.shoulder_offset + swing.shoulder_amplitude * np.cos(
            2 * np.pi * (ph - peak)
        )
        je = model.joint(joints.elevation.format(side=side)).id
        jp = model.joint(joints.plane.format(side=side)).id
        lo = np.degrees(model.jnt_range[je, 0]) if model.jnt_limited[je] else -np.inf
        shift = max(0.0, lo - float(sh.min()))
        q[:, model.jnt_qposadr[jp]] = np.radians(joints.flexion_plane)
        q[:, model.jnt_qposadr[je]] = np.radians(sh + shift)
        side_info = {
            "shoulder_shift_deg": shift,
            "shoulder_range_deg": [float(sh.min() + shift), float(sh.max() + shift)],
        }
        if elbow:
            jl = model.joint(joints.elbow.format(side=side)).id
            el = swing.elbow_offset + swing.elbow_amplitude * np.cos(
                2 * np.pi * (ph - peak - swing.elbow_lag / 360.0)
            )
            q[:, model.jnt_qposadr[jl]] = np.radians(el)
            side_info["elbow_range_deg"] = [float(el.min()), float(el.max())]
        info[side] = side_info
    project_joint_couplings(JointCouplings.from_model(model), q)
    return q, info
