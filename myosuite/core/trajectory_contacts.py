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
"""Bodies whose collision geoms form the left and right foot (rigid foot)."""

SLIP_SD = 0.01
"""Stance slip (m/s) weighed equal to :data:`ACCEL_SD` of root correction."""
HEIGHT_SD = 0.005
"""Stance sole height (m) weighed equal to :data:`ACCEL_SD` of root correction."""
ACCEL_SD = 1.0
"""Root acceleration (m/s^2) of the contact fit's correction."""
PENETRATION_MM = 2.0
"""Stance-foot penetration (mm) left to the contact fit; deeper, and any swing-foot
penetration, lifts the root locally."""


def foot_bodies(m: mujoco.MjModel) -> tuple[tuple[str, ...], ...]:
    """Bodies whose collision geoms form the left and right foot of *m*, toes last.

    :data:`FOOT_BODIES`, with the ``forefoot_<side>`` body of the midfoot joint
    (``FullbodyV2SpecConfig.enable_midfoot``) between calcaneus and toes where the
    model has it.
    """
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "forefoot_l") < 0:
        return FOOT_BODIES
    return tuple((c, f"forefoot_{c[-1]}", t) for c, t in FOOT_BODIES)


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


def foot_contacts(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    bodies: tuple[tuple[str, ...], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Height and motion of each foot's lowest material point.

    Args:
        m: Model with the *bodies*.
        qpos: ``(T, nq)`` trajectory.
        bodies: Bodies of the left and right foot whose collision geoms count
            (default :func:`foot_bodies`; e.g. only the calcanei for the part of
            the foot the foot markers place).

    Returns:
        ``(height, disp)``: the height of the lowest point of the foot's collision
        geoms ``(T, 2)``, and the displacement of that material point to the next
        frame ``(T - 1, 2, 3)``. The point moves with its body, so a foot that rolls
        over the floor without sliding has zero displacement.
    """
    d = mujoco.MjData(m)
    bodies = foot_bodies(m) if bodies is None else bodies
    sides = [[m.body(b).id for b in side] for side in bodies]
    geoms = [
        [g for g in range(m.ngeom) if m.geom_bodyid[g] in side
         and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for side in sides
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
            b = m.geom_bodyid[side[k]]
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
        m: Model with the feet of :func:`foot_bodies`.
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


def _toe_hinges(
    m: mujoco.MjModel, bodies: tuple[tuple[str, ...], ...]
) -> list[tuple[int, int, list[int], list[int], float, float]]:
    """Per foot: the toe hinge's joint id and qpos address, the toe and rest-of-foot
    collision geoms, the sign of dorsiflexion (the direction that lifts the toes at
    ``qpos0``) and the toes' standing pitch (world z of the toe body's x axis at ``qpos0``)."""
    coll = m.geom_contype.astype(bool) | m.geom_conaffinity.astype(bool)
    d = mujoco.MjData(m)
    out = []
    for side in bodies:
        toes = m.body(side[-1]).id
        if m.body_jntnum[toes] != 1:
            raise ValueError(f"{side[-1]}: expected one toe hinge")
        j = int(m.body_jntadr[toes])
        adr = int(m.jnt_qposadr[j])
        toe_g = [int(g) for g in np.flatnonzero((m.geom_bodyid == toes) & coll)]
        rest = [m.body(b).id for b in side[:-1]]
        foot_g = [int(g) for g in np.flatnonzero(np.isin(m.geom_bodyid, rest) & coll)]
        tip = []
        for dq in (0.1, -0.1):
            d.qpos[:] = m.qpos0
            d.qpos[adr] += dq
            mujoco.mj_kinematics(m, d)
            tip.append(_lowest(m, d, toe_g))
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        flat = float(d.xmat[toes].reshape(3, 3)[2, 0])
        out.append((j, adr, toe_g, foot_g, 1.0 if tip[0] > tip[1] else -1.0, flat))
    return out


def _lowest(m: mujoco.MjModel, d: mujoco.MjData, geoms: list[int]) -> float:
    return min(
        float(
            (d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ lowest_point(m, d, g))[2]
        )
        for g in geoms
    )


def _bisect(f: Any, a: float, b: float, iters: int = 30) -> float:
    """The end of ``[a, b]`` nearest *a* at which ``f`` turns true (``f(b)`` true)."""
    for _ in range(iters):
        mid = 0.5 * (a + b)
        a, b = (a, mid) if f(mid) else (mid, b)
    return b


def rest_toes(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    floor: float | None = 0.0,
    bodies: tuple[tuple[str, ...], ...] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dorsiflex each toe hinge just enough that the toes stay out of the floor.

    For sources without toe data (the MTP held at zero by the fit): the toes keep the
    source's angle wherever they are out of the floor. Where they would reach below it
    (or below the rest of the foot, where that is lower), the hinge is dorsiflexed by
    the least angle that brings their lowest point up to that level, but not past the
    angle at which the toes lie flat (their standing pitch): with the hinge at or below
    its standing height the toes lie flat, as the heel rises and the hinge lifts they
    rest on the floor at the angle the hinge's height sets and the foot turns over
    them, and in swing they stay at the source's angle unless they would touch the
    floor.

    Args:
        m: Model with the foot *bodies*, the last of each foot carrying the toe hinge.
        qpos: ``(T, nq)`` trajectory.
        floor: Floor height (m); ``None`` holds the toes only at the level of the rest
            of the foot (before the floor is known).
        bodies: Bodies of the left and right foot, toes last (default
            :func:`foot_bodies`).

    Returns:
        The trajectory with the toe hinges set, and per hinge the largest dorsiflexion
        added (deg), the frames changed, the frames where the toes lie flat and still
        below the level, and the frames at the joint's range.
    """
    out = np.array(qpos, float)
    d = mujoco.MjData(m)
    info: dict[str, Any] = {}
    bodies = foot_bodies(m) if bodies is None else bodies
    for j, adr, toe_g, foot_g, up, flat in _toe_hinges(m, bodies):
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
        end = float(hi if up > 0 else lo)
        toes = int(m.jnt_bodyid[j])

        def pose(t: int, a: float) -> None:
            d.qpos[:] = out[t]
            d.qpos[adr] = a
            mujoco.mj_kinematics(m, d)

        def low(t: int, a: float) -> float:
            pose(t, a)
            return _lowest(m, d, toe_g)

        def pitch(t: int, a: float) -> float:
            pose(t, a)
            return float(d.xmat[toes].reshape(3, 3)[2, 0])

        added = np.zeros(len(out))
        held_flat = at_limit = 0
        for t in range(len(out)):
            base = float(out[t, adr])
            toe_low = low(t, base)
            lvl = _lowest(m, d, foot_g)
            lvl = lvl if floor is None else min(floor, lvl)
            if toe_low >= lvl or pitch(t, base) >= flat:
                continue
            stop = end
            if pitch(t, end) >= flat:
                stop = _bisect(lambda a, t=t: pitch(t, a) >= flat, base, end)
            if low(t, stop) <= lvl:
                b = stop
                held_flat += 1
            else:
                b = _bisect(lambda a, t=t, lvl=lvl: low(t, a) >= lvl, base, stop)
            out[t, adr] = b
            added[t] = abs(b - base)
            at_limit += abs(b - end) < 1e-9
        info[m.joint(j).name] = {
            "max_dorsiflexion_added_deg": float(np.degrees(added.max())),
            "frames_changed": int((added > 0).sum()),
            "frames_flat_below_level": held_flat,
            "frames_at_limit": at_limit,
        }
    return out, info


def fit_root_and_toes(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    support: np.ndarray,
    root_qadr: int,
    dt: float,
    iterations: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """:func:`fit_root_to_contacts` with the toes resting on the floor (:func:`rest_toes`).

    The toes' angle depends on the floor under the foot and the root fit on the toes'
    contact, so the two alternate: the toes are first held at the level of the rest of
    the foot, then each root fit is followed by toes rested on the floor (``z = 0``),
    each time from the source's angles.

    Args:
        m: Model with the feet of :func:`foot_bodies`.
        qpos: ``(T, nq)`` trajectory, toe hinges at the source's angles.
        support: ``(T, 2)`` support shares (:func:`support_share`).
        root_qadr: ``qpos`` address of the free-joint root.
        dt: Frame time (s).
        iterations: Root fits.

    Returns:
        The trajectory and :func:`rest_toes`' report of the last pass, with the largest
        change of a toe angle (deg) in that pass.
    """
    adr = [h[1] for h in _toe_hinges(m, foot_bodies(m))]
    source = np.array(qpos, float)[:, adr]
    q, _ = rest_toes(m, qpos, None)
    prev = q[:, adr]
    for _ in range(iterations):
        q = fit_root_to_contacts(m, q, support, root_qadr, dt)
        q[:, adr] = source
        q, info = rest_toes(m, q, 0.0)
        change = float(np.degrees(np.abs(q[:, adr] - prev).max()))
        prev = q[:, adr]
    info["last_pass_change_deg"] = change
    return q, info
