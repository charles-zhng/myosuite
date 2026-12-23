# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-step quantities of a saved rollout, computed from a CPU ``MjData`` after ``mj_forward``.

``scripts/eval_fullbody_v2_biomech.py --save-rollout`` uses these to write one ``.npz``
per backend; the file layout is documented there (``ROLLOUT_FIELDS``) and in
``docs/source/developer/cross-backend-contract.md``. :func:`load_rollout` reads it back.

Conventions: MuJoCo world frame (z up), SI units, forces on the model's bodies.
Every function here only reads ``MjData``; none changes the simulation state.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.trajectory_contacts import clean_runs

FORMAT_VERSION = 1
"""Version of the rollout file layout (bump on any incompatible change)."""

_CONTACT_TYPES = (
    mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC,
)
CONSTRAINT_GROUPS: dict[str, tuple[int, ...]] = {
    "equality": (int(mujoco.mjtConstraint.mjCNSTR_EQUALITY),),
    "friction": (
        int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF),
        int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON),
    ),
    "limit": (
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON),
    ),
    "contact": tuple(int(t) for t in _CONTACT_TYPES),
}
"""Constraint types whose generalized forces :func:`constraint_qfrc` reports apart."""


def subtree_bodies(model: mujoco.MjModel, root: int) -> list[int]:
    """Ids of *root* and every body below it."""
    out = []
    for b in range(model.nbody):
        x = b
        while x > 0 and x != root:
            x = int(model.body_parentid[x])
        if x == root:
            out.append(b)
    return out


def constraint_qfrc(
    model: mujoco.MjModel, data: mujoco.MjData
) -> dict[str, np.ndarray]:
    """``qfrc_constraint`` split by constraint type (:data:`CONSTRAINT_GROUPS`).

    Each part is ``J_g^T f_g`` over the active constraint rows of that group; the parts
    sum to ``data.qfrc_constraint``.
    """
    n = data.nefc
    kind = np.asarray(data.efc_type[:n])
    out = {}
    for name, types in CONSTRAINT_GROUPS.items():
        f = np.zeros(n)
        mask = np.isin(kind, types)
        f[mask] = data.efc_force[:n][mask]
        res = np.zeros(model.nv)
        if n:
            mujoco.mj_mulJacTVec(model, data, res, f)
        out[name] = res
    return out


def ground_contact_wrench(
    model: mujoco.MjModel, data: mujoco.MjData, bodies: Sequence[int]
) -> np.ndarray:
    """Net wrench of the ground on *bodies*: ``(6,)`` force [N] and moment about the origin [N m].

    The ground is every geom on a body welded to the world. Each contact's force and
    torsional/rolling torque (``mj_contactForce``, contact frame) is rotated to the world
    frame and signed as acting on the foot geom; contacts between two foot geoms or
    with other moving bodies are excluded.
    """
    feet = {int(b) for b in bodies}
    force, moment = np.zeros(3), np.zeros(3)
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        if g1 < 0 or g2 < 0:
            continue
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        ground1 = model.body_weldid[b1] == 0
        ground2 = model.body_weldid[b2] == 0
        if ground1 and b2 in feet:
            sign = 1.0
        elif ground2 and b1 in feet:
            sign = -1.0
        else:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        frame = np.asarray(c.frame).reshape(3, 3)
        f = sign * frame.T @ f6[:3]
        t = sign * frame.T @ f6[3:]
        force += f
        moment += np.cross(c.pos, f) + t
    return np.concatenate((force, moment))


def dense_moment_arms(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """``(nu, nv)`` moment arms ``-d l / d q`` (positive when tension produces positive ``qfrc``).

    MuJoCo's ``actuator_moment`` is ``d l / d q`` and its muscle force is negative in
    tension, so ``qfrc_actuator = moment^T force = (-moment)^T (-force)``.
    """
    R = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(
        R,
        data.actuator_moment,
        data.moment_rownnz,
        data.moment_rowadr,
        data.moment_colind,
    )
    return -R


def joint_coordinate_names(model: mujoco.MjModel) -> tuple[list[str], list[str]]:
    """Names of the ``qpos`` and ``qvel`` entries.

    A free joint ``j`` gives ``j_px, j_py, j_pz, j_qw, j_qx, j_qy, j_qz`` (position,
    world frame; quaternion w-x-y-z) and ``j_vx, j_vy, j_vz`` (world-frame linear
    velocity), ``j_wx, j_wy, j_wz`` (body-frame angular velocity); a ball joint
    ``j_qw..j_qz`` / ``j_wx..j_wz``; hinge and slide joints their own name.
    """
    qn: list[str] = []
    vn: list[str] = []
    for j in range(model.njnt):
        name = model.joint(j).name
        kind = model.jnt_type[j]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            qn += [f"{name}_{s}" for s in ("px", "py", "pz", "qw", "qx", "qy", "qz")]
            vn += [f"{name}_{s}" for s in ("vx", "vy", "vz", "wx", "wy", "wz")]
        elif kind == mujoco.mjtJoint.mjJNT_BALL:
            qn += [f"{name}_{s}" for s in ("qw", "qx", "qy", "qz")]
            vn += [f"{name}_{s}" for s in ("wx", "wy", "wz")]
        else:
            qn.append(name)
            vn.append(name)
    return qn, vn


def _lowest_point(model: mujoco.MjModel, data: mujoco.MjData, g: int) -> float:
    """Lowest world z of geom *g* (sphere, capsule, ellipsoid, box; else its bounding sphere)."""
    p = data.geom_xpos[g]
    R = data.geom_xmat[g].reshape(3, 3)
    s = model.geom_size[g]
    kind = model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(p[2] - s[0])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(p[2] - abs(R[2, 2]) * s[1] - s[0])
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(p[2] - np.sqrt(((R[2, :] * s) ** 2).sum()))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(p[2] - (np.abs(R[2, :]) * s).sum())
    return float(p[2] - model.geom_rbound[g])


def leg_length(model: mujoco.MjModel, side: str = "r") -> float:
    """Hip-joint-centre height above the sole in the default pose (``qpos0``) [m].

    The hip centre is the anchor of ``hip_flexion_<side>``; the sole is the lowest point
    of the colliding geoms of ``calcn_<side>`` and its subtree. In ``qpos0`` every joint
    angle is zero (upright, knee straight, foot flat).
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    hip = data.xanchor[model.joint(f"hip_flexion_{side}").id]
    foot = subtree_bodies(model, model.body(f"calcn_{side}").id)
    geoms = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] in foot
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    return float(hip[2] - min(_lowest_point(model, data, g) for g in geoms))


def gait_events(
    fz: np.ndarray, t: np.ndarray, threshold: float, min_phase_s: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Heel-strike and toe-off times of one foot from its vertical ground force.

    Stance is ``fz`` above *threshold* with loaded runs shorter than *min_phase_s*
    removed and then unloaded gaps shorter than *min_phase_s* filled
    (:func:`~myosuite.core.trajectory_contacts.clean_runs`, as the reference trials'
    belt events), so a brief ground hit in swing or a brief unloading in stance is
    neither a heel strike nor a toe-off. A heel strike is the first sample of a stance,
    a toe off the first sample of a swing; each counts only when the phases before and
    after it both last at least *min_phase_s*. A phase cut off by the start or the end of
    the record counts with its recorded part, so no event lies within *min_phase_s* of
    either end.

    Args:
        fz: ``(T,)`` vertical ground force on the foot [N].
        t: ``(T,)`` sample times [s].
        threshold: Contact threshold [N].
        min_phase_s: Shortest stance or swing [s].

    Returns:
        ``(heel_strikes, toe_offs)`` times [s].
    """
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    gap = max(1, int(round(min_phase_s / dt)))
    on = clean_runs((np.asarray(fz) > threshold)[:, None], gap)[:, 0]
    edge = np.flatnonzero(on[1:] != on[:-1]) + 1
    long = np.diff(np.r_[0, edge, len(on)]) >= gap
    keep = edge[long[:-1] & long[1:]]
    rising = on[keep]
    return t[keep[rising]], t[keep[~rising]]


SWING_FLOOR_BW = 0.01
"""Vertical force [body weights] above which a swing foot touches the ground. A
simulated foot off the ground carries exactly zero force; the smallest loaded sample
of the subject-scaled walking rollouts is 0.015 BW."""


def swing_contacts(
    fz: np.ndarray,
    t: np.ndarray,
    heel_strikes: np.ndarray,
    toe_offs: np.ndarray,
    body_weight: float,
    threshold_bw: float = 0.05,
    floor_bw: float = SWING_FLOOR_BW,
) -> dict[str, Any]:
    """Ground contacts of one foot during its swing phases.

    A swing runs from a toe off to the next heel strike (samples ``toe_off <= t <
    heel_strike``; only swings with both ends recorded). A contact is a run of swing
    samples with ``fz`` above *threshold_bw*. ``force_fraction`` is the share of swing
    samples with ``fz`` above *floor_bw*, leaving out the force runs that reach either
    end of the swing (the unloading after toe off and the loading before heel strike).

    Args:
        fz: ``(T,)`` vertical ground force on the foot [N].
        t: ``(T,)`` sample times [s].
        heel_strikes: Heel-strike times of the foot [s] (:func:`gait_events`).
        toe_offs: Toe-off times of the foot [s].
        body_weight: Body weight [N].
        threshold_bw: Contact threshold [body weights] (that of the gait events).
        floor_bw: Force floor of ``force_fraction`` [body weights].

    Returns:
        ``n_swings``, ``n_swings_with_contact``, ``n_contacts``, ``contacts_per_swing``,
        ``peak_bw_median`` (NaN without contacts), ``force_fraction`` and ``contacts``:
        per contact ``swing`` (index), ``swing_start_s``, ``swing_end_s``, ``time_s``
        (first sample), ``peak_time_s``, ``peak_bw``, ``duration_s`` and ``swing_pct``
        (first sample, % of the swing from toe off).
    """
    fz, t = np.abs(np.asarray(fz, float)), np.asarray(t, float)
    hs, to = np.asarray(heel_strikes, float), np.asarray(toe_offs, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    swings = [(a, hs[hs > a][0]) for a in to if (hs > a).any()]
    swings = [(a, b) for a, b in swings if not ((to > a) & (to < b)).any()]
    contacts: list[dict[str, float]] = []
    hit, forced, total = 0, 0, 0
    for k, (a, b) in enumerate(swings):
        idx = np.flatnonzero((t >= a - 1e-9) & (t < b - 1e-9))
        if not len(idx):
            continue
        total += len(idx)
        for mask, floor in ((fz[idx] > threshold_bw * body_weight, False),
                            (fz[idx] > floor_bw * body_weight, True)):  # fmt: skip
            v = np.r_[False, mask, False].astype(int)
            runs = zip(
                np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)
            )
            for i, j in runs:
                if floor:
                    if i > 0 and j < len(idx):
                        forced += j - i
                    continue
                seg = idx[i:j]
                p = seg[np.argmax(fz[seg])]
                contacts.append({
                    "swing": k, "swing_start_s": float(a), "swing_end_s": float(b),
                    "time_s": float(t[seg[0]]), "peak_time_s": float(t[p]),
                    "peak_bw": float(fz[p] / body_weight), "duration_s": len(seg) * dt,
                    "swing_pct": float(100.0 * (t[seg[0]] - a) / (b - a)),
                })  # fmt: skip
        hit += any(c["swing"] == k for c in contacts)
    n = len(swings)
    return {
        "n_swings": n,
        "n_swings_with_contact": hit,
        "n_contacts": len(contacts),
        "contacts_per_swing": len(contacts) / n if n else float("nan"),
        "peak_bw_median": float(np.median([c["peak_bw"] for c in contacts]))
        if contacts
        else float("nan"),
        "force_fraction": forced / total if total else float("nan"),
        "contacts": contacts,
    }


MUSCLE_CONSTANTS = (
    "max_isometric_force",
    "optimal_fiber_length",
    "max_contraction_velocity",
)
"""Recorded per-muscle constants a rebuilt body must reproduce."""


def check_body_fields(fields: Mapping[str, Any], label: str) -> None:
    """Raise if a rollout's ``body_json`` predates an option that is on by default now.

    Building ``FullbodyV2SpecConfig(**fields)`` would switch the option on. Passive curves
    and mass positions are in none of the constants :func:`check_rebuilt_body` compares.

    Args:
        fields: Parsed ``body_json``.
        label: Name used in the error message.

    Raises:
        ValueError: Naming the missing fields.
    """
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    missing = [
        f.name
        for f in dataclasses.fields(FullbodyV2SpecConfig)
        if f.default is True and f.name not in fields
    ]
    if missing:
        raise ValueError(
            f"{label}: body_json has no {', '.join(missing)}, on by default now; score "
            "this rollout with the code it was recorded with"
        )


def check_rebuilt_body(
    model: mujoco.MjModel, r: dict[str, Any], label: str, rtol: float = 1e-4
) -> None:
    """Raise unless *model* is the body rollout *r* was recorded on.

    Compares the joint layout (``qpos`` width, ``dof_names`` after the root), the total
    mass and the recorded :data:`MUSCLE_CONSTANTS` (relative tolerance *rtol*). A body
    rebuilt from a ``body_json`` that lacks fields added since, whose defaults change
    the muscles, fails the last check.

    Args:
        model: Rebuilt, compiled body.
        r: Rollout (:func:`load_rollout`).
        label: Name used in the error message.
        rtol: Relative tolerance of the muscle constants.

    Raises:
        ValueError: On the first difference found.
    """
    from myosuite.terms.metabolic_effort import MetabolicIndex  # noqa: PLC0415

    names = [model.joint(int(model.dof_jntid[d])).name for d in range(6, model.nv)]
    dof = [str(n) for n in r["dof_names"]]
    if model.nq != np.asarray(r["qpos"]).shape[1] or names != dof[6:]:
        raise ValueError(f"{label}: the rebuilt model's dofs differ from the rollout's")
    if abs(float(np.sum(model.body_mass)) - float(r["body_mass_kg"])) > 1e-6:
        raise ValueError(
            f"{label}: the rebuilt model's mass differs from the rollout's"
        )
    p = MetabolicIndex.from_model(model).params
    for name in MUSCLE_CONSTANTS:
        if name not in r:
            continue
        rebuilt, recorded = np.asarray(getattr(p, name)), np.asarray(r[name], float)
        if rebuilt.shape != recorded.shape:
            raise ValueError(
                f"{label}: the rebuilt model has other muscles than the rollout"
            )
        rel = np.abs(rebuilt - recorded) / np.maximum(np.abs(recorded), 1e-12)
        if rel.max() > rtol:
            raise ValueError(
                f"{label}: the rebuilt model's muscle {name} differs from the rollout's in "
                f"{int((rel > rtol).sum())} muscles (up to {rel.max():.3g} relative); its "
                "body_json does not reproduce the recorded body"
            )


def load_rollout(path: str | Path) -> dict[str, Any]:
    """A rollout file as a dict of arrays; 0-d string and number arrays become scalars.

    Raises:
        ValueError: If the file's ``format_version`` is not :data:`FORMAT_VERSION`.
    """
    with np.load(Path(path), allow_pickle=False) as z:
        out = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    if out.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{path}: rollout format {out.get('format_version')}, expected {FORMAT_VERSION}"
        )
    return out
