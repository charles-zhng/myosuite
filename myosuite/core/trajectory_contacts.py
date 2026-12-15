# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Foot contacts of a model-coordinate trajectory and a root fit that plants them.

A clip fitted from another body's motion (OpenSim IK, SMPL+H) keeps that body's joint
angles but not its segment lengths, so its stance feet float, sink or slide on the
model. :func:`fit_root_to_contacts` shifts only the root translation, by the smooth
path that keeps the lowest material point of each stance foot still and on the floor
(``z = 0``), each foot weighted by its share of the support. Stance comes from the
caller: force plates (:func:`support_share` with the load) or, without them, from the
source's contact points (:func:`kinematic_stance`).

Units: metres, seconds, radians. ``qpos`` is ``(T, nq)`` in the model's coordinates
with a free-joint root; feet are ``(left, right)``.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

FOOT_BODIES = (("calcn_l", "toes_l"), ("calcn_r", "toes_r"))
"""Bodies whose collision geoms form the left and right foot."""

SLIP_SD = 0.01
"""Stance slip (m/s) weighed equal to :data:`ACCEL_SD` of root correction."""
HEIGHT_SD = 0.005
"""Stance sole height (m) weighed equal to :data:`ACCEL_SD` of root correction."""
ACCEL_SD = 1.0
"""Root acceleration (m/s^2) of the contact fit's correction."""
PENETRATION_MM = 2.0
"""Stance-foot penetration (mm) left to the contact fit; deeper, and any swing-foot
penetration, lifts the root locally."""


def root_qpos_address(m: mujoco.MjModel) -> int:
    """``qpos`` address of the model's first free joint (the root)."""
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
        raise ValueError("the model has no free joint")
    return int(m.jnt_qposadr[free[0]])


def clean_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Remove short runs from each column of a ``(T, k)`` boolean mask.

    ``True`` runs shorter than *min_len* frames are dropped first; then interior
    ``False`` gaps shorter than *min_len* are filled.

    Args:
        mask: ``(T, k)`` boolean mask (e.g. per-foot stance).
        min_len: Shortest run kept (frames).

    Returns:
        The cleaned copy.
    """
    out = mask.copy()
    for col in out.T:
        for value in (True, False):
            v = np.r_[False, col == value, False].astype(int)
            starts = np.flatnonzero(np.diff(v) == 1)
            ends = np.flatnonzero(np.diff(v) == -1)
            for a, b in zip(starts, ends):
                if b - a < min_len and (value or (a > 0 and b < len(col))):
                    col[a:b] = not value
    return out


def kinematic_stance(
    points: np.ndarray,
    floor: np.ndarray,
    dt: float,
    n_left: int,
    max_height: float,
    max_speed: float,
    min_phase_s: float,
) -> tuple[np.ndarray, int]:
    """Stance of each foot from the motion of its contact points (no force plates).

    A foot is in stance while one of its points is below *max_height* above its own
    floor level and moves horizontally slower than *max_speed*; stance and swing runs
    shorter than *min_phase_s* are then removed (:func:`clean_runs`).

    Args:
        points: ``(T, P, 3)`` world positions of the source's contact points (z up),
            the left foot's first.
        floor: ``(P,)`` floor height of each point.
        dt: Frame time (s).
        n_left: Number of left-foot points.
        max_height: Height above the floor (m).
        max_speed: Horizontal speed (m/s).
        min_phase_s: Shortest stance or swing run kept (s).

    Returns:
        ``(stance, changed)``: ``(T, 2)`` left/right stance and the number of frames
        the run cleaning changed.
    """
    h = points[..., 2] - floor
    v = np.linalg.norm(np.gradient(points[..., :2], dt, axis=0), axis=-1)
    near = (h < max_height) & (v < max_speed)
    raw = np.stack([near[:, :n_left].any(1), near[:, n_left:].any(1)], axis=1)
    stance = clean_runs(raw, max(1, round(min_phase_s / dt)))
    return stance, int((stance != raw).sum())


def stance_events(stance: np.ndarray, dt: float) -> dict[str, list[float]]:
    """Heel strikes and toe-offs of a left/right stance, in seconds from frame 0.

    A heel strike is the first frame of a stance run, a toe-off the first frame of a
    swing run; frame 0 is never an event. The keys and rounding are those of the
    clips' ``gait_events_s``.

    Args:
        stance: ``(T, 2)`` boolean left/right stance.
        dt: Frame time (s).

    Returns:
        ``{left,right}_heel_strike`` and ``{left,right}_toe_off`` times (s).
    """
    out = {}
    for s, side in enumerate(("left", "right")):
        step = np.diff(np.asarray(stance[:, s], int))
        for key, edge in (("heel_strike", 1), ("toe_off", -1)):
            frames = np.flatnonzero(step == edge) + 1
            out[f"{side}_{key}"] = [round(float(k * dt), 4) for k in frames]
    return out


def support_share(stance: np.ndarray, load: np.ndarray | None = None) -> np.ndarray:
    """Per frame and foot, its share of the support (0 in swing).

    Args:
        stance: ``(T, 2)`` boolean stance.
        load: ``(T, 2)`` vertical force under each foot (N), or ``None`` to split the
            support evenly between the stance feet.

    Returns:
        ``(T, 2)`` shares; each frame sums to 1 with a foot in stance, else 0.
    """
    w = stance * (np.maximum(load, 0.0) if load is not None else 1.0)
    total = w.sum(1, keepdims=True)
    return np.divide(w, total, out=np.zeros(w.shape), where=total > 0)


def lowest_point(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    """Geom *g*'s lowest point (world ``z``) in the geom frame, after kinematics.

    Raises:
        ValueError: For a geom type without a closed form (plane, hfield, SDF).
    """
    up = d.geom_xmat[g].reshape(3, 3)[2]  # world z in the geom frame
    size = m.geom_size[g]
    kind = int(m.geom_type[g])
    gt = mujoco.mjtGeom
    if kind == int(gt.mjGEOM_MESH):
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        vert = m.mesh_vert[a : a + n].astype(float)
        return vert[np.argmin(vert @ up)]
    end = np.array([0.0, 0.0, -np.copysign(size[1], up[2])])
    if kind == int(gt.mjGEOM_SPHERE):
        return -size[0] * up
    if kind == int(gt.mjGEOM_CAPSULE):
        return end - size[0] * up
    if kind == int(gt.mjGEOM_CYLINDER):
        radial = up * np.array([1.0, 1.0, 0.0])
        norm = np.linalg.norm(radial)
        return end - (size[0] * radial / norm if norm > 1e-9 else 0.0)
    if kind == int(gt.mjGEOM_BOX):
        return -np.sign(up) * size
    if kind == int(gt.mjGEOM_ELLIPSOID):
        return -(size**2) * up / np.linalg.norm(size * up)
    raise ValueError(f"geom {g}: type {kind} is not supported as a foot contact")


def foot_contacts(m: mujoco.MjModel, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Height and motion of each foot's lowest material point.

    Args:
        m: Model with the :data:`FOOT_BODIES`.
        qpos: ``(T, nq)`` trajectory.

    Returns:
        ``(height, disp)``: the height of the lowest point of the foot's collision
        geoms ``(T, 2)``, and the displacement of that material point to the next
        frame ``(T - 1, 2, 3)``. The point moves with its body, so a foot that rolls
        over the floor without sliding has zero displacement. The metatarsal-head
        capsule (``fix_forefoot_contacts``) is concentric with the toe joint and its
        point moves with the toes, as the plantar plate under the heads does, so a
        heel rising over still toes does not slide.
    """
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        metatarsal_head_geom,
    )

    d = mujoco.MjData(m)
    sides = [[m.body(b).id for b in side] for side in FOOT_BODIES]
    geoms = [
        [g for g in range(m.ngeom) if m.geom_bodyid[g] in side
         and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for side in sides
    ]  # fmt: skip
    carrier = [
        [m.body(toes).id if m.geom(g).name == metatarsal_head_geom(toes[-1])
         else int(m.geom_bodyid[g]) for g in side]
        for (_, toes), side in zip(FOOT_BODIES, geoms)
    ]  # fmt: skip
    n = len(qpos)
    height = np.empty((n, 2))
    local = np.empty((n, 2, 3))
    owner = np.empty((n, 2), int)
    xpos = np.empty((n, m.nbody, 3))
    xmat = np.empty((n, m.nbody, 3, 3))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        xpos[t], xmat[t] = d.xpos, d.xmat.reshape(-1, 3, 3)
        for s, side in enumerate(geoms):
            pts = [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ lowest_point(m, d, g)
                   for g in side]  # fmt: skip
            k = int(np.argmin([p[2] for p in pts]))
            b = carrier[s][k]
            height[t, s], owner[t, s] = pts[k][2], b
            local[t, s] = xmat[t, b].T @ (pts[k] - xpos[t, b])
    rows = np.arange(n - 1)
    disp = np.empty((n - 1, 2, 3))
    for s in range(2):
        b, p = owner[:-1, s], local[:-1, s]
        now = xpos[rows, b] + np.einsum("tij,tj->ti", xmat[rows, b], p)
        nxt = xpos[rows + 1, b] + np.einsum("tij,tj->ti", xmat[rows + 1, b], p)
        disp[:, s] = nxt - now
    return height, disp


def stance_part(stance: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The frames from *lo* to *hi* (fractions) of each stance phase of ``(T, k)``."""
    part = np.zeros_like(stance)
    for s in range(stance.shape[1]):
        v = np.r_[False, stance[:, s], False].astype(int)
        for a, b in zip(
            np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)
        ):
            part[a + int(lo * (b - a)) : a + int(hi * (b - a)), s] = True
    return part


def walk_direction(m: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Unit horizontal direction of the root's travel over the clip."""
    r = root_qpos_address(m)
    step = qpos[-1, r : r + 2] - qpos[0, r : r + 2]
    return step / max(float(np.linalg.norm(step)), 1e-9)


def contact_kinematics(
    m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray, dt: float
) -> dict[str, Any]:
    """Penetration, stance float and stance slip of a clip (mm and m/s).

    Slip is the horizontal speed of the foot's lowest material point (see
    :func:`foot_contacts`) over stance (both frames of a step in stance) and over
    mid-stance (20-80 % of each stance phase); ``stance_slip_fwd_mps_mean`` is its
    mean along the walking direction (negative: the feet slide back). Float is the
    height of that point; ``early_stance_float_mm_median`` covers the first 20 % of
    each stance phase (heel strike and loading).

    Args:
        m: Model.
        qpos: ``(T, nq)`` trajectory.
        stance: ``(T, 2)`` boolean stance.
        dt: Frame time (s).

    Returns:
        JSON-serialisable metrics.
    """
    height, disp = foot_contacts(m, qpos)
    both = stance[:-1] & stance[1:]
    mid = stance_part(stance, 0.2, 0.8)
    vel = disp[..., :2] / dt
    slip = np.linalg.norm(vel, axis=-1)
    fwd = vel @ walk_direction(m, qpos)
    fl = np.maximum(height, 0.0) * 1e3
    return {
        "penetration_mm": float(max(0.0, -height.min()) * 1e3),
        "stance_float_mm_median": float(np.median(fl[stance])),
        "stance_float_mm_p95": float(np.percentile(fl[stance], 95)),
        "midstance_float_mm_median": float(np.median(fl[mid])),
        "early_stance_float_mm_median": float(
            np.median(fl[stance_part(stance, 0.0, 0.2)])
        ),
        "stance_slip_mps_median": float(np.median(slip[both])),
        "stance_slip_mps_p95": float(np.percentile(slip[both], 95)),
        "midstance_slip_mps_median": float(np.median(slip[both & mid[:-1]])),
        "stance_slip_fwd_mps_mean": float(np.mean(fwd[both])),
    }


def smooth_path(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n: int,
    dt: float,
    start_at_zero: bool,
) -> np.ndarray:
    """Least-squares path of *n* frames from weighted data rows and an acceleration prior.

    Each row ``(w, i, j, y)`` asks ``w (x[i] - x[j]) = w y``, or ``w x[i] = w y`` where
    ``j < 0``; the path's acceleration is weighed over :data:`ACCEL_SD`.

    Args:
        rows: Data rows (arrays of equal length per row).
        n: Frames.
        dt: Frame time (s).
        start_at_zero: Hold ``x[0]`` at zero (for rows of differences only, which
            leave the offset free).

    Returns:
        ``(n,)`` path.
    """
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.linalg import spsolve  # noqa: PLC0415

    r, c, v, b = [], [], [], []
    k = 0
    for w, i, j, y in rows:
        idx = np.arange(k, k + len(w))
        pair = j >= 0
        r += [idx, idx[pair]]
        c += [i, j[pair]]
        v += [w, -w[pair]]
        b.append(w * y)
        k += len(w)
    mid = np.arange(1, n - 1)
    idx = np.arange(k, k + len(mid))
    s = 1.0 / (dt * dt * ACCEL_SD)
    r += [idx, idx, idx]
    c += [mid - 1, mid, mid + 1]
    v += [np.full(len(mid), s), np.full(len(mid), -2 * s), np.full(len(mid), s)]
    b.append(np.zeros(len(mid)))
    a = coo_matrix(
        (np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
        shape=(k + len(mid), n),
    ).tocsc()
    first = int(start_at_zero)
    a = a[:, first:]
    x = spsolve((a.T @ a).tocsc(), a.T @ np.concatenate(b))
    return np.r_[np.zeros(first), x]


def fit_root_to_contacts(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    support: np.ndarray,
    root_qadr: int,
    dt: float,
) -> np.ndarray:
    """Move the root so the loaded feet rest on the floor and do not slide.

    The source's pelvis path belongs to the subject's body; on a model with other
    segment lengths the same joint angles put the stance feet above or below the floor
    and let them slide. The root translation is shifted by the smooth path that best
    keeps the lowest material point of each stance foot still (:data:`SLIP_SD`) and on
    the floor (:data:`HEIGHT_SD`), each foot weighted by its share of the support;
    joint angles and timing are kept. Where a swing foot would go through the floor,
    or a stance foot deeper than :data:`PENETRATION_MM`, the root is lifted locally
    (a raised cosine over 0.1 s).

    Args:
        m: Model with the :data:`FOOT_BODIES`.
        qpos: ``(T, nq)`` trajectory.
        support: ``(T, 2)`` support shares (:func:`support_share`); at least one
            frame must have a foot in stance.
        root_qadr: ``qpos`` address of the free-joint root.
        dt: Frame time (s).

    Returns:
        The trajectory with the root translation refitted.
    """
    if not (support > 0).any():
        raise ValueError("no stance frame to fit the root to")
    height, disp = foot_contacts(m, qpos)
    n = len(qpos)
    step_w = np.minimum(support[:-1], support[1:])
    steps, frames = np.arange(n - 1), np.arange(n)
    out = qpos.copy()
    for axis in range(2):
        rows = []
        for s in range(2):
            on = step_w[:, s] > 0
            rows.append((step_w[on, s] / (SLIP_SD * dt), steps[on] + 1, steps[on],
                         -disp[on, s, axis]))  # fmt: skip
        out[:, root_qadr + axis] += smooth_path(rows, n, dt, start_at_zero=True)
    rows = []
    for s in range(2):
        on = support[:, s] > 0
        rows.append((support[on, s] / HEIGHT_SD, frames[on],
                     np.full(int(on.sum()), -1), -height[on, s]))  # fmt: skip
    out[:, root_qadr + 2] += smooth_path(rows, n, dt, start_at_zero=False)
    allowed = np.where(support > 0, PENETRATION_MM * 1e-3, 0.0)
    for _ in range(3):
        height, _ = foot_contacts(m, out)
        pen = np.maximum(0.0, -height - allowed).max(1)
        if pen.max() < 1e-4:
            break
        # a smooth bump (raised cosine over 0.1 s) under every penetrating frame
        half = max(1, round(0.05 / dt))
        bump = 0.5 * (1 + np.cos(np.pi * np.arange(-half, half + 1) / half))
        lift = np.zeros(n)
        for t in np.flatnonzero(pen > 0).tolist():
            lo, hi = max(0, t - half), min(n, t + half + 1)
            seg = pen[t] * bump[lo - t + half : hi - t + half]
            lift[lo:hi] = np.maximum(lift[lo:hi], seg)
        out[:, root_qadr + 2] += lift
    return out
