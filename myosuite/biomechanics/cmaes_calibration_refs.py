# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Calibration targets: OpenSim torque tables, Biodex trials and normative surfaces.

Each loader returns a :class:`~myosuite.biomechanics.cmaes_calibration.Protocol` in
MuJoCo joint coordinates, with signed target torques along the joint axis.

* :func:`opensim_isometric_protocol`: one-direction maximal isometric torque of an
  OpenSim model (``isometric_muscle_force.csv``, rigid or model tendons), agonists by
  the sign of the exact moment arm ``moment_arm_fd_m``.
* :func:`biodex_isometric_protocol`: peak knee extension/flexion of the Sixth Grand
  Challenge subject's ``DM_isomet90*`` trials.
* :func:`anderson2007_protocol`: the torque-angle-velocity surfaces of Anderson,
  Madigan & Nussbaum (2007) J Biomech 40:3105, Eq. 9 + Eq. 1 with the Table 3
  coefficients.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.biomechanics.cmaes_calibration import Protocol, TorqueSample
from myosuite.biomechanics.parity_contracts import OpenSimRefBundle
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path

RAJAGOPAL_DERIVED = Path("opensim_models/derived/rajagopal2016")
"""Rajagopal 2016 derived tables, under the reference-data root
(:mod:`~myosuite.core.fullbody_v2.reference_data`)."""

LEG_COORDINATES = tuple(
    f"{c}_{s}"
    for s in ("r", "l")
    for c in (
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "knee_angle",
        "ankle_angle",
        "subtalar_angle",
        "mtp_angle",
    )
)
"""Rajagopal 2016 leg coordinates; myo_sim's leg joints carry the same names and signs."""


def opensim_isometric_protocol(
    root: str | Path | None = None,
    *,
    coordinates: Iterable[str] = LEG_COORDINATES,
    tendon_model: str = "rigid",
    coordinate_map: Mapping[str, str] | None = None,
    stride: int = 1,
) -> Protocol:
    """Maximal one-direction isometric torques of an OpenSim model as targets.

    For each ``(pose, coordinate, angle)``: the positive target sums, over the muscles
    with ``moment_arm_fd_m > 0``, the a=1 tendon force times that moment arm, plus the
    a=0 passive fiber force along the tendon of the others (no Millard minimum
    activation); the negative target likewise. This is the table's
    ``torque_max_positive/negative`` recomputed with the exact moment arm. The pose's
    other coordinates become the sample posture (those of the map only).

    Args:
        root: Folder of the derived tables; default :data:`RAJAGOPAL_DERIVED`
            under the reference-data root.
        coordinates: OpenSim coordinates to keep.
        tendon_model: ``"rigid"`` or ``"model"``.
        coordinate_map: OpenSim coordinate -> MuJoCo joint (default identity).
        stride: Keep every ``stride``-th angle of each sweep.

    Returns:
        The protocol, restricted to the reference's muscles.
    """
    root = biomech_refs_path(RAJAGOPAL_DERIVED) if root is None else Path(root)
    bundle = OpenSimRefBundle(root)
    keep = set(coordinates)
    cmap = dict(coordinate_map or {c: c for c in keep})
    poses = bundle.poses()
    acc: dict[tuple[str, str, float], list[float]] = defaultdict(lambda: [0.0, 0.0])
    muscles: set[str] = set()
    for f in bundle.isometric_muscle_force(tendon_model):
        if f.coordinate not in keep:
            continue
        muscles.add(f.muscle)
        rec = acc[(f.pose_id, f.coordinate, f.angle_rad)]
        r = f.moment_arm_fd_m
        if f.activation_cmd >= 0.5:
            rec[0 if r > 0 else 1] += f.fiber_force_along_tendon_n * r
        else:
            rec[1 if r > 0 else 0] += f.passive_fiber_force_along_tendon_n * r
    sweeps: dict[tuple[str, str], list[float]] = defaultdict(list)
    for pose, coord, angle in acc:
        sweeps[(pose, coord)].append(angle)
    samples = []
    for (pose, coord), angles in sorted(sweeps.items()):
        posture = {
            cmap[c]: v
            for c, v in poses.get(pose, {}).items()
            if c in cmap and c != coord
        }
        for angle in sorted(angles)[::stride]:
            pos, neg = acc[(pose, coord, angle)]
            for d, t in ((1, pos), (-1, neg)):
                samples.append(
                    TorqueSample(
                        joint=cmap[coord],
                        angle=angle,
                        direction=d,
                        torque=t,
                        posture=posture,
                        curve=f"{pose}:{coord}{'+' if d > 0 else '-'}",
                    )
                )
    return Protocol(
        samples=tuple(samples),
        include_joint_passive=False,
        muscles=tuple(sorted(muscles)),
        name=f"opensim:{bundle.root.name}:{tendon_model}",
    )


BIODEX_DIR = Path(
    "joint_loads/grand_challenge_6th/Synchronized Biodex Strength Data/Biodex Data"
)
"""Sixth Grand Challenge (subject DM) Biodex trials, under the reference-data root."""


def _read_biodex(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as fh:
        rows = [r for r in csv.reader(fh)][1:]
    a = np.array([[float(x) for x in r[:6]] for r in rows if len(r) >= 6])
    return {
        "time": a[:, 0],
        "knee_flexion_deg": a[:, 1],
        "torque_nm": a[:, 3],
        "velocity_deg_s": a[:, 4],
    }


def biodex_isometric_peaks(
    folder: str | Path | None = None,
    *,
    trials: Sequence[str] = ("DM_isomet90_biodex.csv", "DM_isomet90_2_biodex.csv"),
    window_s: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Peak knee extension and flexion torque of the maximal isometric trials.

    The Biodex torque is positive for extension effort (it is positive with the
    vastus lateralis active and, in the passive trial, negative where the shank's
    weight flexes the knee). Peaks are maxima of a ``window_s`` moving average, over
    all *trials*. *folder* defaults to :data:`BIODEX_DIR` under the reference-data root.

    Returns:
        ``{"extension"|"flexion": {"torque_nm", "knee_flexion_deg", "trial", "raw_peak_nm"}}``
        with torques as positive magnitudes.
    """
    folder = biomech_refs_path(BIODEX_DIR) if folder is None else Path(folder)
    out: dict[str, dict[str, float]] = {}
    for name in trials:
        d = _read_biodex(folder / name)
        dt = float(np.median(np.diff(d["time"])))
        k = max(1, int(round(window_s / dt)))
        avg = np.convolve(d["torque_nm"], np.ones(k) / k, mode="same")
        for key, sign in (("extension", 1.0), ("flexion", -1.0)):
            i = int(np.argmax(sign * avg))
            if key not in out or sign * avg[i] > out[key]["torque_nm"]:
                out[key] = {
                    "torque_nm": float(sign * avg[i]),
                    "knee_flexion_deg": float(d["knee_flexion_deg"][i]),
                    "trial": name,
                    "raw_peak_nm": float(np.max(sign * d["torque_nm"])),
                }
    return out


def biodex_isometric_protocol(
    folder: str | Path | None = None,
    *,
    side: str = "r",
    hip_flexion_deg: float = 80.0,
    window_s: float = 0.25,
) -> Protocol:
    """Grand Challenge subject DM's maximal isometric knee torques as targets.

    Knee at the trial angle (about 90 deg flexion), hip at 80 deg flexion (all Biodex
    trials, per the data README). MuJoCo's ``knee_angle`` is positive in flexion, so
    extension is direction ``-1`` with a negative target. The targets are compared
    with the model's active torque (``active_only``): in the passive trial
    (``DM_passknee30``) gravity plus passive torque is within about 1 N m of zero at
    89-90 deg, so the measured isometric torque there is essentially active.
    """
    peaks = biodex_isometric_peaks(folder, window_s=window_s)
    samples = []
    for key, d in (("extension", -1), ("flexion", 1)):
        p = peaks[key]
        samples.append(
            TorqueSample(
                joint=f"knee_angle_{side}",
                angle=math.radians(p["knee_flexion_deg"]),
                direction=d,
                torque=d * p["torque_nm"],
                curve=f"knee_{key}",
            )
        )
    return Protocol(
        samples=tuple(samples),
        posture={f"hip_flexion_{side}": math.radians(hip_flexion_deg)},
        active_only=True,
        name="grand_challenge_6th:DM:isomet90",
    )


ANDERSON_CSV = Path("joint_strength/anderson2007/anderson2007_coefficients.csv")
"""Transcribed Table 3 of Anderson et al. (2007), under the reference-data root."""

# Exertion -> (MuJoCo joint stem, direction along the joint axis). Anderson's angles are
# positive in flexion and dorsiflexion, 0 in the anatomical position, as myo_sim's.
_ANDERSON_JOINTS = {
    ("hip", "extension"): ("hip_flexion", -1),
    ("hip", "flexion"): ("hip_flexion", 1),
    ("knee", "extension"): ("knee_angle", -1),
    ("knee", "flexion"): ("knee_angle", 1),
    ("ankle", "plantarflexion"): ("ankle_angle", -1),
    ("ankle", "dorsiflexion"): ("ankle_angle", 1),
}
# Test postures (paper Methods): knee seated with hip ~70 deg; ankle seated with hip 80
# and knee 50 deg; hip standing with the knee "slightly flexed" (angle not given: 10 deg).
_ANDERSON_POSTURE = {
    "hip": {"knee_angle": 10.0},
    "knee": {"hip_flexion": 70.0},
    "ankle": {"hip_flexion": 80.0, "knee_angle": 50.0},
}
# Ranges of motion given in the paper (rad).
_ANDERSON_ROM = {"hip": (-0.5, 1.3), "knee": (0.0, 1.8), "ankle": (-0.6, 0.5)}


def anderson2007_rows(
    path: str | Path | None = None, *, age_group: str = "18-25", sex: str = "M"
) -> dict[tuple[str, str], dict[str, float]]:
    """Coefficient rows of one subject group, keyed by ``(joint, direction)``.

    *path* defaults to :data:`ANDERSON_CSV` under the reference-data root.
    """
    path = biomech_refs_path(ANDERSON_CSV) if path is None else Path(path)
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["age_group"] == age_group and r["sex"] == sex:
                out[(r["joint"], r["direction"])] = {
                    k: float(r[k]) if r[k] not in ("", None) else 0.0
                    for k in (
                        "C1",
                        "C2",
                        "C3",
                        "C4",
                        "C5",
                        "C6",
                        "B1",
                        "k1",
                        "B2",
                        "k2",
                        "group_mean_height_m",
                        "group_mean_mass_kg",
                    )
                }
    if not out:
        raise ValueError(f"no rows for age group {age_group!r}, sex {sex!r}")
    return out


def anderson2007_torque(
    row: Mapping[str, float],
    theta: np.ndarray,
    omega: np.ndarray,
    *,
    mass: float,
    height: float,
    g: float = 9.81,
    passive: bool = True,
) -> np.ndarray:
    """Anderson et al. (2007) maximal torque in the exertion direction [N m].

    Eq. 9 (active; ``omega > 0`` concentric, ``< 0`` eccentric; ``C1`` normalised by
    body weight × height) clamped at zero, plus Eq. 1 (passive, the row's own exertion
    frame) when *passive*.

    Args:
        row: One :func:`anderson2007_rows` entry.
        theta: Joint angles [rad] (positive flexion / dorsiflexion).
        omega: Angular velocities [rad/s], positive concentric.
        mass: Body mass [kg].
        height: Body height [m].
        g: Gravity used to un-normalise ``C1``.
        passive: Add Eq. 1.
    """
    th, om = np.asarray(theta, float), np.asarray(omega, float)
    c1 = row["C1"] * mass * g * height
    c4, c5, c6 = row["C4"], row["C5"], row["C6"]
    iso = c1 * np.cos(row["C2"] * (th - row["C3"]))
    a = np.abs(om)
    fv = (2 * c4 * c5 + a * (c5 - 3 * c4)) / (2 * c4 * c5 + a * (2 * c5 - 4 * c4))
    fv = np.where(om >= 0, fv, fv * (1 - c6 * om))
    t = np.maximum(iso * fv, 0.0)
    if passive:
        t = t + row["B1"] * np.exp(row["k1"] * th) + row["B2"] * np.exp(row["k2"] * th)
    return t


def anderson2007_protocol(
    path: str | Path | None = None,
    *,
    age_group: str = "18-25",
    sex: str = "M",
    side: str = "r",
    joints: Sequence[str] = ("hip", "knee", "ankle"),
    n_angles: int = 9,
    velocities_deg_s: Mapping[str, Sequence[float]] | None = None,
    mass: float | None = None,
    height: float | None = None,
    min_fraction: float = 0.2,
) -> Protocol:
    """Torque-angle(-velocity) targets from Anderson et al. (2007) for one group.

    Angles span the paper's range of motion where the isometric active torque is at
    least *min_fraction* of ``C1``. Default velocities are those tested: isometric,
    concentric 60/120 deg/s (hip, ankle) or 75/150 deg/s (knee), eccentric 60 or
    75 deg/s. A MuJoCo joint velocity is ``direction × θ̇_concentric``. Targets are the
    active torque (Eq. 9; the paper subtracted gravity and passive torque fitted to a
    slow passive sweep before fitting it), compared with the model's active torque
    (``active_only``). Eq. 1's passive terms are not used: their units are not stated
    and the hip terms reach ~1000 N m at the end of the range.

    Args:
        path: The coefficient table; default :data:`ANDERSON_CSV` under the
            reference-data root.
        age_group: ``"18-25"``, ``"55-65"`` or ``">65"``.
        sex: ``"M"`` or ``"F"``.
        side: Model side the targets are applied to (the paper tested the right leg).
        joints: Joints to include.
        n_angles: Angles per curve.
        velocities_deg_s: Per joint, angular speeds (positive concentric).
        mass: Body mass for ``C1`` [kg] (default: the group mean).
        height: Body height for ``C1`` [m] (default: the group mean).
        min_fraction: Lowest isometric fraction of ``C1`` kept.
    """
    rows = anderson2007_rows(path, age_group=age_group, sex=sex)
    vel = dict(
        velocities_deg_s
        or {
            "hip": (0, 60, 120, -60),
            "knee": (0, 75, 150, -75),
            "ankle": (0, 60, 120, -60),
        }
    )
    samples = []
    for (joint, exertion), row in sorted(rows.items()):
        if joint not in joints:
            continue
        stem, d = _ANDERSON_JOINTS[(joint, exertion)]
        m = row["group_mean_mass_kg"] if mass is None else mass
        h = row["group_mean_height_m"] if height is None else height
        lo, hi = _ANDERSON_ROM[joint]
        half = math.acos(min_fraction) / row["C2"]
        a0, a1 = max(lo, row["C3"] - half), min(hi, row["C3"] + half)
        posture = {
            f"{k}_{side}": math.radians(v) for k, v in _ANDERSON_POSTURE[joint].items()
        }
        for w in vel[joint]:
            om = math.radians(w)
            th = np.linspace(a0, a1, n_angles)
            torque = anderson2007_torque(
                row, th, np.full_like(th, om), mass=m, height=h, passive=False
            )
            for t, x in zip(th, torque, strict=True):
                samples.append(
                    TorqueSample(
                        joint=f"{stem}_{side}",
                        angle=float(t),
                        direction=d,
                        torque=float(d * x),
                        velocity=d * om,
                        posture=posture,
                        curve=f"{joint}_{exertion}@{w:g}deg/s",
                    )
                )
    return Protocol(
        samples=tuple(samples),
        active_only=True,
        name=f"anderson2007:{age_group}:{sex}",
    )


# Anatomical joint action -> (model joint stem, sign of the model coordinate per
# anatomical angle, effort direction along the model axis, (proximal, distal) bodies
# whose relative rotation a dynamometer measures, when it differs from the coordinate).
# Anatomical angles: 0 = anatomical position; + flexion, abduction, internal rotation,
# dorsiflexion, inversion, pronation (0 = neutral), radial deviation, and lateral
# bending / axial rotation toward the tested (right) side. Model signs were read from
# prime-mover moment arms (iliacus, addlong, glmin1, tibant, tibpost, rect_abd, IO, BIC,
# SUBSC, PT, FCR, ECRL); trunk and shoulder rotations are coupled over several joints.
NORMATIVE_ACTIONS: dict[str, tuple[str, int, int, tuple[str, str] | None]] = {
    "hip_flexion": ("hip_flexion", 1, 1, None),
    "hip_extension": ("hip_flexion", 1, -1, None),
    "hip_abduction": ("hip_adduction", -1, -1, None),
    "hip_adduction": ("hip_adduction", -1, 1, None),
    "hip_internal_rotation": ("hip_rotation", 1, 1, None),
    "hip_external_rotation": ("hip_rotation", 1, -1, None),
    "knee_flexion": ("knee_angle", 1, 1, None),
    "knee_extension": ("knee_angle", 1, -1, None),
    "ankle_dorsiflexion": ("ankle_angle", 1, 1, None),
    "ankle_plantarflexion": ("ankle_angle", 1, -1, None),
    "ankle_inversion": ("subtalar_angle", 1, 1, None),
    "ankle_eversion": ("subtalar_angle", 1, -1, None),
    "trunk_flexion": ("flex_extension", -1, -1, ("pelvis", "torso")),
    "trunk_extension": ("flex_extension", -1, 1, ("pelvis", "torso")),
    "trunk_lateral_bending": ("lat_bending", -1, -1, ("pelvis", "torso")),
    "trunk_axial_rotation": ("axial_rotation", -1, -1, ("pelvis", "torso")),
    "shoulder_flexion": ("shoulder_elv", 1, 1, ("torso", "humerus")),
    "shoulder_extension": ("shoulder_elv", 1, -1, ("torso", "humerus")),
    "shoulder_abduction": ("shoulder_elv", 1, 1, ("torso", "humerus")),
    "shoulder_adduction": ("shoulder_elv", 1, -1, ("torso", "humerus")),
    "shoulder_internal_rotation": ("shoulder_rot", 1, 1, None),
    "shoulder_external_rotation": ("shoulder_rot", 1, -1, None),
    "elbow_flexion": ("elbow_flexion", 1, 1, None),
    "elbow_extension": ("elbow_flexion", 1, -1, None),
    "forearm_pronation": ("pro_sup", 1, 1, None),
    "forearm_supination": ("pro_sup", 1, -1, None),
    "wrist_flexion": ("flexion", 1, 1, None),
    "wrist_extension": ("flexion", 1, -1, None),
    "wrist_radial_deviation": ("deviation", 1, 1, None),
    "wrist_ulnar_deviation": ("deviation", 1, -1, None),
}
"""Normative joint actions on ``myofullbody_v2`` coordinates."""

_UNSIDED = ("flex_extension", "lat_bending", "axial_rotation")


@dataclass(frozen=True)
class StrengthTarget:
    """One normative maximal torque, in anatomical terms, for one reference person.

    Attributes:
        action: Key of :data:`NORMATIVE_ACTIONS`.
        angle_deg: Tested joint angle (anatomical convention) [deg].
        torque_nm: Target torque magnitude for the person [N m].
        posture_deg: Other model joints [deg] (stems; side appended); the shoulder
            plane is set by the action.
        velocity_deg_s: Concentric (> 0) or eccentric (< 0) speed [deg/s].
        label: Curve label (normalisation and reports).
        weight: Sample weight.
    """

    action: str
    angle_deg: float
    torque_nm: float
    posture_deg: Mapping[str, float] = field(default_factory=dict)
    velocity_deg_s: float = 0.0
    label: str = ""
    weight: float = 1.0


def _joint(stem: str, side: str) -> str:
    return stem if stem in _UNSIDED else f"{stem}_{side}"


def target_sample(
    t: StrengthTarget, *, side: str = "r", ratio: float = 1.0
) -> TorqueSample:
    """The dynamometer sample of *t* on the model.

    Shoulder elevation actions put the humerus in the flexion (``elv_angle`` 90 deg,
    behind the body -90 deg) or abduction (0 deg) plane. *ratio* converts the
    measured segment torque to the coordinate's generalised force
    (:func:`segment_transmission`).
    """
    stem, sign, direction, _ = NORMATIVE_ACTIONS[t.action]
    angle = sign * math.radians(t.angle_deg)
    posture = {_joint(k, side): math.radians(v) for k, v in t.posture_deg.items()}
    if t.action in ("shoulder_flexion", "shoulder_extension"):
        posture[f"elv_angle_{side}"] = math.radians(90.0 if angle >= 0 else -90.0)
        direction *= 1 if angle >= 0 else -1
        angle = abs(angle)
    elif t.action in ("shoulder_abduction", "shoulder_adduction"):
        posture[f"elv_angle_{side}"] = 0.0
    om = math.radians(t.velocity_deg_s)
    return TorqueSample(
        joint=_joint(stem, side),
        angle=angle,
        direction=direction,
        torque=direction * t.torque_nm * ratio,
        velocity=direction * om,
        posture=posture,
        weight=t.weight,
        curve=t.label or t.action,
    )


def segment_transmission(
    model: Any, sample: TorqueSample, proximal: str, distal: str, *, h: float = 1e-4
) -> float:
    """Rotation of *distal* relative to *proximal* per unit of the sample's coordinate.

    A dynamometer measures the torque ``τ`` about the segment rotation ``φ``; with the
    couplings, the coordinate's generalised force is ``Q = τ dφ/dq`` (virtual work).
    Evaluated by central differences at the sample's posture, couplings projected.
    """
    import mujoco  # noqa: PLC0415

    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    couplings = JointCouplings.from_model(model)
    data = mujoco.MjData(model)
    p, d = model.body(proximal).id, model.body(distal).id

    def rel(angle: float) -> np.ndarray:
        q = model.qpos0.copy()
        for name, v in {**sample.posture, sample.joint: angle}.items():
            q[model.jnt_qposadr[model.joint(name).id]] = v
        project_joint_couplings(couplings, q)
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return data.xmat[p].reshape(3, 3).T @ data.xmat[d].reshape(3, 3)

    r = rel(sample.angle + h) @ rel(sample.angle - h).T
    cos = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.acos(cos) / (2.0 * h))


def normative_protocol(
    model: Any,
    targets: Sequence[StrengthTarget],
    *,
    side: str = "r",
    name: str = "normative",
) -> tuple[Protocol, list[float]]:
    """Active-torque protocol of normative targets on *model*.

    Returns:
        The protocol (``active_only``) and each sample's transmission ratio
        ``dφ/dq`` (1 where the coordinate is the measured rotation); a sample's
        target is the person's torque times its ratio.
    """
    samples, ratios = [], []
    for t in targets:
        bodies = NORMATIVE_ACTIONS[t.action][3]
        ratio = 1.0
        if bodies is not None:
            prox, dist = bodies
            dist = dist if dist == "torso" else f"{dist}_{side}"
            ratio = segment_transmission(model, target_sample(t, side=side), prox, dist)
        samples.append(target_sample(t, side=side, ratio=ratio))
        ratios.append(ratio)
    return Protocol(samples=tuple(samples), active_only=True, name=name), ratios


__all__ = [
    "ANDERSON_CSV",
    "NORMATIVE_ACTIONS",
    "StrengthTarget",
    "normative_protocol",
    "segment_transmission",
    "target_sample",
    "BIODEX_DIR",
    "LEG_COORDINATES",
    "RAJAGOPAL_DERIVED",
    "anderson2007_protocol",
    "anderson2007_rows",
    "anderson2007_torque",
    "biodex_isometric_peaks",
    "biodex_isometric_protocol",
    "opensim_isometric_protocol",
]
