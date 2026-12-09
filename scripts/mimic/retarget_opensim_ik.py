# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Turn OpenSim IK of walking (Camargo et al. 2021 layout) into tracking clips.

    python scripts/mimic/retarget_opensim_ik.py \\
        biomech_refs/gait/camargo2021/AB06/treadmill/treadmill_08_01_speed125 \\
        --model myofullbody_v2 --belt-speed 1.25 --out AB06_treadmill_speed125.npz

A trial folder holds ``ik_data.csv`` (200 Hz, OpenSim coordinates, degrees and metres,
``Header`` = trial time), ``gcRight_data.csv``/``gcLeft_data.csv`` (gait phase) and
``fp_data.csv`` (force plates, 1000 Hz). The coordinates are mapped by name onto the
model (:func:`~myosuite.biomechanics.opensim_motion.opensim_motion_to_qpos`, gait2392
signs: knee flexion negated); joints without data (arms, lumbar) stay at ``qpos0``.
On a treadmill the belt speed times time is added along the walking direction, so the
body walks forward over flat ground. OpenSim's ground is turned so the mean walking
direction is the model's heading, independent joints are clamped to their ranges and
the couplings projected. The model is not scaled to the subject, so the IK's pelvis
path is refitted to the contacts: the root translation is shifted by the smooth path
that keeps the lowest material point of each stance foot still and on the floor,
each foot weighted by its share of the belt force (least squares; see
:func:`_fit_root_to_contacts`), and is lifted locally where a swing foot would go
through the floor. The IK locks the MTP joint, so in push-off the rigid foot's toes
would rotate into the floor: in stance the MTP is dorsiflexed until the toes point no
further down than standing (:func:`_flat_toes`). The model's heel reaches lower below
the ankle than the subject's, so just before heel strike the swing ankle is
plantarflexed where the foot would skim the floor (:func:`_landing_heel`). The other
joint angles and the timing are kept, so the stride length and the
walking speed scale with the model's leg length (``root_speed_mps_fitted`` against
``root_speed_mps_ik``, which carries the belt): for a subject with longer legs than
the model the clip walks slower than the belt. Stance comes from the belts' vertical
force (or the gait phase overground), with runs shorter than :data:`MIN_PHASE_S`
merged.

The clip is cropped to whole right-leg gait cycles (right heel strike to right heel
strike) after ``--skip`` seconds and written with :func:`~myosuite.biomechanics.retarget.save_refit`.
Its metadata records the source (path, sha256), the time of frame 0 in the trial's
``Header`` clock and the gait events (to align force plates and EMG), the body's
kinematic fingerprint and the fit residuals: limit violations before clamping, the
coupling residual, foot penetration, stance float and stance foot slip (of the lowest
material point), before and after the contact fit. Marker error is not available: the
trial's markers were not staged.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

STANCE_N = 50.0
"""Vertical belt force above which a foot counts as in stance (N)."""
MIN_PHASE_S = 0.1
"""Stance or swing runs shorter than this (s) are noise: in some trials a belt's
force spikes past :data:`STANCE_N` during swing (AB06 at 1.25 m/s, left belt)."""


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open() as fh:
        header = next(csv.reader(fh))
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    return header, np.atleast_2d(data)


def _events(time: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Times where a 0-100 % phase column wraps (the event it counts from)."""
    idx = np.flatnonzero(np.diff(phase) < -50) + 1
    return time[idx]


def _clean_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Per column of a ``(T, k)`` mask, drop ``True`` runs shorter than *min_len*
    frames, then fill the interior ``False`` gaps shorter than *min_len*."""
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


def _belt_load(fp_path: Path, time: np.ndarray) -> np.ndarray | None:
    """``(T, 2)`` left/right vertical treadmill belt force (N); ``None`` without
    loaded belts (overground trials keep unloaded belt columns)."""
    if not fp_path.is_file():
        return None
    head, fp = _read_csv(fp_path)
    cols = ("Treadmill_L_vy", "Treadmill_R_vy")
    if not all(c in head for c in cols):
        return None
    out = np.stack([np.interp(time, fp[:, 0], fp[:, head.index(c)]) for c in cols], 1)
    return out if (out > STANCE_N).any(0).all() else None


STANCE_PHASE = 60.0
"""Gait-cycle percentage of stance when no force plate covers the foot."""


def _gc_stance(gc: np.ndarray, head: list[str], time: np.ndarray) -> np.ndarray:
    """Stance as the first :data:`STANCE_PHASE` % of each gait cycle (the files'
    ``ToeOff`` columns are identical for both legs, so they are not used)."""
    phase = np.interp(time, gc[:, 0], gc[:, head.index("HeelStrike")])
    return phase < STANCE_PHASE


def trial_stance(trial: Path, time: np.ndarray) -> dict[str, Any]:
    """Left/right stance of a trial at *time* (``Header`` clock, evenly spaced).

    Returns:
        ``stance`` ``(T, 2)`` (from the belts' force when they carry the feet, else
        the gait phase), ``gc`` and ``fp`` (``None`` overground) stance, the belts'
        vertical ``load`` (N, ``None`` overground) and the number of frames the
        removal of runs under :data:`MIN_PHASE_S` ``changed`` in ``fp``.
    """
    min_run = max(1, round(MIN_PHASE_S / float(time[1] - time[0])))
    cycles = [_read_csv(trial / f"gc{side}_data.csv") for side in ("Left", "Right")]
    gc = _clean_runs(
        np.stack([_gc_stance(c, h, time) for h, c in cycles], axis=1), min_run
    )
    load = _belt_load(trial / "fp_data.csv", time)
    fp_raw = None if load is None else load > STANCE_N
    fp = None if fp_raw is None else _clean_runs(fp_raw, min_run)
    return {
        "stance": gc if fp is None else fp,
        "gc": gc,
        "fp": fp,
        "load": load,
        "changed": 0 if fp is None else int((fp != fp_raw).sum()),
    }


def gait_events(trial: Path) -> tuple[dict[str, np.ndarray], str]:
    """Heel strikes and toe-offs of both feet (``Header`` times) and their source.

    On the treadmill they are the edges of each belt's stance (vertical force over
    :data:`STANCE_N`, runs under :data:`MIN_PHASE_S` merged), at the force plates'
    rate. Their heel strikes fall within 10 ms of the ``gcLeft``/``gcRight`` ones,
    but the treadmill trials' ``ToeOff`` columns hold the right foot's toe-offs in
    both files (they match the right belt's force, not the left). Overground the
    events come from the ``gcLeft``/``gcRight`` columns; should the two ``ToeOff``
    columns be identical there too, the left toe-offs are put at
    :data:`STANCE_PHASE` % of each left cycle.
    """
    cycles = {side: _read_csv(trial / f"gc{side}_data.csv") for side in ("Left", "Right")}
    fp_path = trial / "fp_data.csv"
    if fp_path.is_file():
        head, fp = _read_csv(fp_path)
        cols = ("Treadmill_L_vy", "Treadmill_R_vy")
        if all(c in head for c in cols):
            rate = 1.0 / float(np.median(np.diff(fp[:, 0])))
            st = np.stack([fp[:, head.index(c)] > STANCE_N for c in cols], 1)
            if st.any(0).all():
                st = _clean_runs(st, max(1, round(MIN_PHASE_S * rate))).astype(int)
                t = fp[1:, 0]
                out = {}
                for s, side in enumerate(("left", "right")):
                    out[f"{side}_heel_strike"] = t[np.diff(st[:, s]) == 1]
                    out[f"{side}_toe_off"] = t[np.diff(st[:, s]) == -1]
                return out, (
                    f"treadmill belt vertical force > {STANCE_N} N, "
                    f"runs under {MIN_PHASE_S} s merged"
                )
    (hl, gl), (hr, gr) = cycles["Left"], cycles["Right"]
    out = {
        "left_heel_strike": _events(gl[:, 0], gl[:, hl.index("HeelStrike")]),
        "right_heel_strike": _events(gr[:, 0], gr[:, hr.index("HeelStrike")]),
        "left_toe_off": _events(gl[:, 0], gl[:, hl.index("ToeOff")]),
        "right_toe_off": _events(gr[:, 0], gr[:, hr.index("ToeOff")]),
    }
    if len(gl) != len(gr) or not np.allclose(gl[:, hl.index("ToeOff")], gr[:, hr.index("ToeOff")]):
        return out, "gcLeft/gcRight HeelStrike and ToeOff"
    hs = out["left_heel_strike"]
    out["left_toe_off"] = hs[:-1] + STANCE_PHASE / 100.0 * np.diff(hs)
    return out, (
        f"gcLeft/gcRight; left toe-offs at {STANCE_PHASE} % of each left cycle (the "
        "two ToeOff columns are identical)"
    )


def _support_share(stance: np.ndarray, load: np.ndarray | None) -> np.ndarray:
    """Per frame and foot, its share of the support (0 in swing): the share of the
    belt force with force plates, else split evenly between the stance feet."""
    w = stance * (np.maximum(load, 0.0) if load is not None else 1.0)
    total = w.sum(1, keepdims=True)
    return np.divide(w, total, out=np.zeros(w.shape), where=total > 0)


FOOT_BODIES = (("calcn_l", "toes_l"), ("calcn_r", "toes_r"))


def _lowest_point(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    """Geom *g*'s lowest point in the geom frame, after kinematics."""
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


def _foot_contacts(
    m: mujoco.MjModel, qpos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and foot (left, right): the height of the lowest point of the foot's
    collision geoms ``(T, 2)``, and the displacement of that material point to the
    next frame ``(T - 1, 2, 3)``. The point moves with its body, so a foot that rolls
    over the floor without sliding has zero displacement."""
    d = mujoco.MjData(m)
    sides = [[m.body(b).id for b in side] for side in FOOT_BODIES]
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
            pts = [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ _lowest_point(m, d, g)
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


def _stance_part(stance: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The frames from *lo* to *hi* (fractions) of each stance phase."""
    part = np.zeros_like(stance)
    for s in range(stance.shape[1]):
        v = np.r_[False, stance[:, s], False].astype(int)
        for a, b in zip(np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)):
            part[a + int(lo * (b - a)) : a + int(hi * (b - a)), s] = True
    return part


def _contact_kinematics(
    m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray, dt: float
) -> dict[str, Any]:
    """Penetration, stance float and stance slip of a clip (mm and m/s).

    Slip is the horizontal speed of the foot's lowest material point (see
    :func:`_foot_contacts`) over stance (both frames of a step in stance) and over
    mid-stance (20-80 % of each stance phase); ``stance_slip_fwd_mps_mean`` is its
    mean along the walking direction (negative: the feet slide back). Float is the
    height of that point; ``early_stance_float_mm_median`` covers the first 20 % of
    each stance phase (heel strike and loading).
    """
    height, disp = _foot_contacts(m, qpos)
    both = stance[:-1] & stance[1:]
    mid = _stance_part(stance, 0.2, 0.8)
    vel = disp[..., :2] / dt
    slip = np.linalg.norm(vel, axis=-1)
    fwd = vel @ _walk_direction(m, qpos)
    fl = np.maximum(height, 0.0) * 1e3
    return {
        "penetration_mm": float(max(0.0, -height.min()) * 1e3),
        "stance_float_mm_median": float(np.median(fl[stance])),
        "stance_float_mm_p95": float(np.percentile(fl[stance], 95)),
        "midstance_float_mm_median": float(np.median(fl[mid])),
        "early_stance_float_mm_median": float(
            np.median(fl[_stance_part(stance, 0.0, 0.2)])
        ),
        "stance_slip_mps_median": float(np.median(slip[both])),
        "stance_slip_mps_p95": float(np.percentile(slip[both], 95)),
        "midstance_slip_mps_median": float(np.median(slip[both & mid[:-1]])),
        "stance_slip_fwd_mps_mean": float(np.mean(fwd[both])),
    }


def _walk_direction(m: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Unit horizontal direction of the root's travel over the clip."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo  # noqa: PLC0415

    r = ModelInfo(m).root_qadr
    step = qpos[-1, r : r + 2] - qpos[0, r : r + 2]
    return step / max(float(np.linalg.norm(step)), 1e-9)


SLIP_SD = 0.01
"""Stance slip (m/s) weighed equal to :data:`ACCEL_SD` of root correction."""
HEIGHT_SD = 0.005
"""Stance sole height (m) weighed equal to :data:`ACCEL_SD` of root correction."""
ACCEL_SD = 1.0
"""Root acceleration (m/s^2) of the contact fit's correction."""


PENETRATION_MM = 2.0
"""Stance-foot penetration (mm) left to the contact fit; deeper, and any swing-foot
penetration, lifts the root locally."""


def _smooth_path(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n: int,
    dt: float,
    start_at_zero: bool,
) -> np.ndarray:
    """Least-squares path ``x`` (*n* frames) for weighted data rows ``(w, i, j, y)``:
    ``w (x[i] - x[j]) = w y``, or ``w x[i] = w y`` where ``j < 0``; plus its
    acceleration over :data:`ACCEL_SD`. With *start_at_zero* ``x[0]`` is held at zero
    (for rows of differences only, which leave the offset free)."""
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


def _fit_root_to_contacts(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    support: np.ndarray,
    root_qadr: int,
    dt: float,
) -> np.ndarray:
    """Move the root so the loaded feet rest on the floor and do not slide.

    The IK's pelvis path belongs to the subject's body; on a model with other segment
    lengths the same joint angles put the stance feet above or below the floor and let
    them slide. The root translation is shifted by the smooth path that best keeps the
    lowest material point of each stance foot still (:data:`SLIP_SD`) and on the floor
    (:data:`HEIGHT_SD`), each foot weighted by its share of the support (*support*,
    ``(T, 2)``, from :func:`_support_share`); joint angles and timing are kept. Where a
    swing foot would go through the floor, or a stance foot deeper than
    :data:`PENETRATION_MM`, the root is lifted locally.
    """
    height, disp = _foot_contacts(m, qpos)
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
        out[:, root_qadr + axis] += _smooth_path(rows, n, dt, start_at_zero=True)
    rows = []
    for s in range(2):
        on = support[:, s] > 0
        rows.append((support[on, s] / HEIGHT_SD, frames[on],
                     np.full(int(on.sum()), -1), -height[on, s]))  # fmt: skip
    out[:, root_qadr + 2] += _smooth_path(rows, n, dt, start_at_zero=False)
    allowed = np.where(support > 0, PENETRATION_MM * 1e-3, 0.0)
    for _ in range(3):
        height, _ = _foot_contacts(m, out)
        pen = np.maximum(0.0, -height - allowed).max(1)
        if pen.max() < 1e-4:
            break
        # a smooth bump (raised cosine over 0.1 s) under every penetrating frame
        half = max(1, round(0.05 / dt))
        bump = 0.5 * (1 + np.cos(np.pi * np.arange(-half, half + 1) / half))
        lift = np.zeros(n)
        for t in np.flatnonzero(pen > 0):
            lo, hi = max(0, t - half), min(n, t + half + 1)
            seg = pen[t] * bump[lo - t + half : hi - t + half]
            lift[lo:hi] = np.maximum(lift[lo:hi], seg)
        out[:, root_qadr + 2] += lift
    return out


MTP_RELAX_S = 0.05
"""Time constant (s) of the toes' return to the IK's MTP angle after toe-off."""


def _flat_toes(
    m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray, dt: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dorsiflex the MTP in stance so the toes do not point further down than in the
    standing pose.

    Camargo's IK locks ``mtp_angle`` at zero, so in push-off the rigid foot's toes
    would rotate into the floor (by 4 cm at 45 deg of heel rise on myofullbody_v2,
    whose toe geoms reach 6 cm past the joint). Where a stance foot's toes pitch below
    their standing pitch, the MTP is dorsiflexed (within its range) until they do not;
    after toe-off it relaxes back with time constant :data:`MTP_RELAX_S`.
    """
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    out = qpos.copy()
    info: dict[str, Any] = {}
    for s, side in enumerate("lr"):
        j = m.joint(f"mtp_angle_{side}").id
        adr, toes, calcn = m.jnt_qposadr[j], m.jnt_bodyid[j], m.body(f"calcn_{side}").id
        rel = np.empty(9)
        mujoco.mju_quat2Mat(rel, m.body_quat[toes])
        rel = rel.reshape(3, 3)
        axis = m.jnt_axis[j]
        x0 = d.xmat[toes].reshape(3, 3)[:, 0]
        target = float(np.arcsin(x0[2]))

        def pitch(rc: np.ndarray, theta: np.ndarray) -> np.ndarray:
            c, sn = np.cos(theta)[:, None], np.sin(theta)[:, None]
            ex = np.array([1.0, 0.0, 0.0])
            rot_x = ex * c + np.cross(axis, ex) * sn + axis * (axis @ ex) * (1 - c)
            return np.arcsin(np.einsum("tij,jk,tk->ti", rc, rel, rot_x)[:, 2])

        rc = np.empty((len(qpos), 3, 3))
        for t, q in enumerate(qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            rc[t] = d.xmat[calcn].reshape(3, 3)
        lo, hi = m.jnt_range[j]
        probe = pitch(rc[:1].repeat(2, 0), np.array([0.1, -0.1]))
        up = 1.0 if probe[0] > probe[1] else -1.0
        base = qpos[:, adr]
        limit = np.maximum(hi - base if up > 0 else base - lo, 0.0)
        a, b = np.zeros(len(qpos)), limit.copy()
        need = pitch(rc, base) < target
        for _ in range(40):
            mid = 0.5 * (a + b)
            low = pitch(rc, base + up * mid) < target
            a, b = np.where(low, mid, a), np.where(low, b, mid)
        extra = np.where(stance[:, s] & need, b, 0.0)
        decay = np.exp(-dt / MTP_RELAX_S)
        for t in range(1, len(extra)):
            extra[t] = max(extra[t], extra[t - 1] * decay)
        out[:, adr] = base + up * extra
        info[f"mtp_angle_{side}"] = {
            "max_added_rad": float(extra.max()),
            "frames_at_limit": int((stance[:, s] & need & (b >= limit - 1e-6)).sum()),
        }
    return out, info


LAND_MPS = 0.1
"""Floor on the swing foot's descent to heel strike (m/s): over the last
:data:`LAND_S` of swing its lowest point stays at least this speed times the time to
heel strike above the floor. Camargo AB06/AB07 heel markers descend about 10 mm over
the last 100 ms before the belt force rises."""
LAND_S = 0.1
LAND_MAX_RAD = 0.2
"""Largest plantarflexion (rad) :func:`_landing_heel` adds."""
TOE_FLOOR_M = 0.01
""":func:`_landing_heel` lowers the toes no further than this height (m), or their
IK height if lower."""


def _landing_heel(
    m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray, dt: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Plantarflex the swing ankle just before heel strike so the foot does not skim
    the floor.

    The IK's ankle path matches the subject's, but the model's heel reaches lower below
    the ankle than the subject's at the toe-up pitch of terminal swing, so the clip's
    heel would come within a few mm of the floor about 9 % of a cycle before the force
    rises. Where the lowest point is below :data:`LAND_MPS` times the time to heel
    strike, the ankle is plantarflexed (within its range) until it is not; the change
    is ramped in with time constant :data:`MTP_RELAX_S`. Stance frames are unchanged.
    """
    d = mujoco.MjData(m)
    out = qpos.copy()
    n_land = round(LAND_S / dt)
    decay = np.exp(-dt / MTP_RELAX_S)
    info: dict[str, Any] = {}
    for s, side in enumerate("lr"):
        j = m.joint(f"ankle_angle_{side}").id
        adr, (lo, hi) = m.jnt_qposadr[j], m.jnt_range[j]
        calcn, toes = m.body(f"calcn_{side}").id, m.body(f"toes_{side}").id
        heel, front = (
            [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
            for b in (calcn, toes)
        )  # fmt: skip

        def height(q: np.ndarray, geoms: list[int]) -> np.ndarray:
            h = np.empty(len(q))
            for t, row in enumerate(q):
                d.qpos[:] = row
                mujoco.mj_kinematics(m, d)
                h[t] = min((d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3)
                            @ _lowest_point(m, d, g))[2] for g in geoms)  # fmt: skip
            return h

        # plantarflexion: the direction that lowers the toes
        toe_z = []
        for dq in (0.05, -0.05):
            d.qpos[:] = m.qpos0
            d.qpos[adr] += dq
            mujoco.mj_kinematics(m, d)
            toe_z.append(d.xpos[toes, 2])
        up = 1.0 if toe_z[0] < toe_z[1] else -1.0
        target = np.full(len(qpos), -np.inf)
        for a in np.flatnonzero(np.diff(stance[:, s].astype(int)) == 1) + 1:
            for k in range(1, n_land + 1):
                if a - k < 0 or stance[a - k, s]:
                    break
                target[a - k] = LAND_MPS * k * dt
        frames = np.flatnonzero(np.isfinite(target))
        info[f"ankle_angle_{side}"] = {"max_added_rad": 0.0, "frames_at_limit": 0}
        if not len(frames):
            continue
        q, goal = out[frames], target[frames]
        base = q[:, adr].copy()
        limit = np.clip(hi - base if up > 0 else base - lo, 0.0, LAND_MAX_RAD)
        a_, b_ = np.zeros(len(frames)), limit.copy()
        need = height(q, heel) < goal
        for _ in range(20):
            mid = 0.5 * (a_ + b_)
            q[:, adr] = base + up * mid
            ok = height(q, heel) >= goal
            a_, b_ = np.where(ok, a_, mid), np.where(ok, mid, b_)
        at_limit = int((need & (b_ >= limit - 1e-6)).sum())
        extra = np.zeros(len(qpos))
        extra[frames] = np.where(need, b_, 0.0)
        for t in range(len(extra) - 2, -1, -1):
            if not stance[t, s]:
                extra[t] = max(extra[t], extra[t + 1] * decay)
        # the toes may not end below min(their IK height, TOE_FLOOR_M)
        moved = np.flatnonzero(extra > 0)
        q = out[moved]
        base = q[:, adr].copy()
        floor = np.minimum(height(q, front), TOE_FLOOR_M)
        a_, b_ = np.zeros(len(moved)), extra[moved].copy()
        q[:, adr] = base + up * b_
        ok_all = height(q, front) >= floor - 1e-6
        for _ in range(20):
            mid = 0.5 * (a_ + b_)
            q[:, adr] = base + up * mid
            ok = height(q, front) >= floor - 1e-6
            a_, b_ = np.where(ok, mid, a_), np.where(ok, b_, mid)
        extra[moved] = np.where(ok_all, extra[moved], a_)
        out[:, adr] += up * extra
        info[f"ankle_angle_{side}"] = {
            "plantarflexion_sign": up,
            "max_added_rad": float(extra.max()),
            "frames_at_limit": at_limit,
            "frames_held_by_toes": int((~ok_all).sum()),
        }
    return out, info


def _leg_length(m: mujoco.MjModel) -> float:
    """Right hip centre height above the lowest foot point at ``qpos0`` (m)."""
    height, _ = _foot_contacts(m, m.qpos0[None].repeat(2, 0))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return float(d.xpos[m.body("femur_r").id, 2] - height[0].min())


def _sha256(path: Path) -> str:
    from myosuite.biomechanics.retarget import file_sha256  # noqa: PLC0415

    return file_sha256(path)


def retarget_trial(
    trial: Path,
    model_name: str,
    belt_speed: float,
    *,
    rate: float = 100.0,
    skip: float = 3.0,
    duration: float = 10.0,
    window: tuple[float, float] | None = None,
) -> tuple[mujoco.MjModel, np.ndarray, dict[str, Any]]:
    """Clip qpos and metadata of one trial on model *model_name*.

    Args:
        trial: Trial folder.
        model_name: Task model (``myoMimic`` model name).
        belt_speed: Treadmill speed (m/s); 0 overground.
        rate: Clip frame rate (Hz).
        skip: Seconds dropped at the start of the trial (or window).
        duration: Longest clip (s), cut to whole right gait cycles.
        window: ``(t0, t1)`` in ``Header`` time to take the clip from (e.g. a
            straight walking segment); ``None``: the whole file.

    Returns:
        ``(model, qpos, meta)``.
    """
    from myosuite.biomechanics import opensim_motion as om  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        ModelInfo,
        compiled_body,
        kinematic_fingerprint,
        model_cfg,
        model_version,
        resolve_model,
    )
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    name = resolve_model(model_name)
    m = compiled_body(name)
    head, ik = _read_csv(trial / "ik_data.csv")
    labels = head[1:]
    t = ik[:, 0]
    keep = np.ones(len(t), bool)
    if window is not None:
        keep = (t >= window[0]) & (t <= window[1])
    t, values = t[keep], ik[keep, 1:].copy()
    col = {c: i for i, c in enumerate(labels)}

    # right heel strikes: start and end of the clip
    gc_head, gc_r = _read_csv(trial / "gcRight_data.csv")
    hs_r = _events(gc_r[:, 0], gc_r[:, gc_head.index("HeelStrike")])
    hs_r = hs_r[(hs_r >= t[0] + skip) & (hs_r <= t[-1])]
    if len(hs_r) < 2:
        raise ValueError(f"{trial}: fewer than two right heel strikes after {skip} s")
    start = hs_r[0]
    ends = hs_r[hs_r <= start + duration]
    end = ends[-1] if len(ends) > 1 else hs_r[1]
    sel = (t >= start - 1e-9) & (t <= end + 1e-9)
    t, values = t[sel], values[sel]

    # treadmill: the belt carries the stance foot back, add it as forward travel
    tx, tz = values[:, col["pelvis_tx"]], values[:, col["pelvis_tz"]]
    tx -= tx[0]
    tz -= tz[0]
    if belt_speed:
        rot = np.deg2rad(values[:, col["pelvis_rotation"]].mean())
        # the pelvis x axis (forward) in OpenSim's ground after the y rotation
        fwd = np.array([np.cos(rot), -np.sin(rot)])
        tx += belt_speed * (t - t[0]) * fwd[0]
        tz += belt_speed * (t - t[0]) * fwd[1]
    walk = np.array([tx[-1] - tx[0], tz[-1] - tz[0]])
    theta = float(np.arctan2(walk[1], walk[0]))

    motion = om.OpenSimMotion(
        time=t - t[0], labels=tuple(labels), values=values, in_degrees=True
    )
    level = om._level_ground(m, m.body("pelvis").id)
    ground = np.empty(4)
    mujoco.mju_mulQuat(ground, level, om._quat(1, np.array([theta]))[0])
    mapped = om.opensim_motion_to_qpos(
        m, motion, rate=rate, root_body="pelvis", ground_quat=tuple(ground)
    )
    qpos = mapped.qpos

    info = ModelInfo(m)
    couplings = JointCouplings.from_model(m)
    a = info.indep_qadr
    lo, hi = info.q_lo, info.q_hi
    excess = np.maximum(lo - qpos[:, a], qpos[:, a] - hi)
    limits = {
        info.indep_names[k]: {
            "frames": int((excess[:, k] > 1e-9).sum()),
            "max_rad": float(excess[:, k].max()),
        }
        for k in range(len(a))
        if (excess[:, k] > 1e-9).any()
    }
    qpos[:, a] = np.clip(qpos[:, a], lo, hi)
    proj = qpos.copy()
    project_joint_couplings(couplings, proj)
    coupling_residual = float(np.abs(proj - qpos).max())
    qpos = proj

    ct = mapped.time + t[0]
    dt = 1.0 / rate
    st = trial_stance(trial, ct)
    stance, gc_stance, fp_stance = st["stance"], st["gc"], st["fp"]
    support = _support_share(stance, st["load"])
    r = info.root_qadr

    def speed(q: np.ndarray) -> float:
        return float(
            np.linalg.norm(q[-1, r : r + 2] - q[0, r : r + 2]) / (ct[-1] - ct[0])
        )

    raw_speed = speed(qpos)
    qpos, toes = _flat_toes(m, qpos, stance, dt)
    pre = _contact_kinematics(m, qpos, stance, dt)
    qpos = _fit_root_to_contacts(m, qpos, support, info.root_qadr, dt)
    qpos, landing = _landing_heel(m, qpos, stance, dt)
    post = _contact_kinematics(m, qpos, stance, dt)

    residuals: dict[str, Any] = {
        "marker_error": "not computable: the trial's marker files were not staged",
        "limit_violations_before_clamp": limits,
        "limit_violation_count": int(sum(v["frames"] for v in limits.values())),
        "coupling_residual": coupling_residual,
        "stance_source": (
            f"treadmill belt vertical force > {STANCE_N} N"
            if fp_stance is not None
            else f"first {STANCE_PHASE} % of each gcLeft/gcRight cycle"
        )
        + f"; stance and swing runs under {MIN_PHASE_S} s merged",
        "stance_frames_changed_by_cleaning": st["changed"],
        "contact_fit": "root translation least squares: support-weighted slip and "
        "height of each stance foot's lowest material point, root acceleration "
        f"(SLIP_SD {SLIP_SD} m/s, HEIGHT_SD {HEIGHT_SD} m, ACCEL_SD {ACCEL_SD} m/s^2)",
        "flat_toes": toes,
        "landing_heel": landing,
        "stance_fraction": {s: float(stance[:, i].mean()) for i, s in enumerate("lr")},
        "gc_vs_fp_stance_agreement": None
        if fp_stance is None
        else float((fp_stance == gc_stance).mean()),
        "before_contact_fit": pre,
        **post,
        "root_speed_mps_ik": raw_speed,
        "root_speed_mps_fitted": speed(qpos),
        "model_leg_length_m": _leg_length(m),
        "froude_fitted": speed(qpos) ** 2 / (9.81 * _leg_length(m)),
    }

    events, event_source = gait_events(trial)
    events = {
        k: [round(float(v - ct[0]), 4) for v in e if ct[0] - 1e-9 <= v <= ct[-1]]
        for k, e in events.items()
    }
    ik_path = trial / "ik_data.csv"
    meta: dict[str, Any] = {
        "source": "opensim_ik",
        "dataset": "camargo2021",
        "licence": "CC BY 4.0 (Camargo et al. 2021, doi:10.17632/fcgm3chfff)",
        "source_file": str(ik_path),
        "source_sha256": _sha256(ik_path),
        "trial": trial.name,
        "subject": trial.parent.parent.name,
        "belt_speed_mps": belt_speed,
        "model": model_cfg(name).clip_family,
        "model_variant": name,
        "model_version": model_version(name),
        "model_fingerprint": kinematic_fingerprint(name),
        "frequency": rate,
        "frames": len(qpos),
        "duration_s": float(ct[-1] - ct[0]),
        "header_time_frame0_s": float(ct[0]),
        "header_time_end_s": float(ct[-1]),
        "gait_events_s": events,
        "gait_event_source": event_source,
        "mapping": {
            "coordinates": list(mapped.coordinates),
            "unmapped": list(mapped.unmapped),
            "signs": dict(om.GAIT2392_SIGNS),
            "unset_joints": "arms and lumbar at qpos0 (no data; lumbar locked in the IK)",
            "mtp": "locked at 0 in the IK; dorsiflexed in stance so the toes stay "
            "flat (residuals.flat_toes)",
            "ankle": f"plantarflexed in the last {LAND_S} s of swing where the foot "
            "would skim the floor (residuals.landing_heel)",
            "walk_direction_rad_in_opensim_ground": theta,
        },
        "residuals": residuals,
        "quality_flags": [],
    }
    return m, qpos, meta


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "trial", type=Path, help="trial folder (ik_data.csv, gc*, fp_data.csv)"
    )
    p.add_argument("--model", default="myofullbody_v2")
    p.add_argument("--belt-speed", type=float, default=0.0, help="m/s; 0 overground")
    p.add_argument("--rate", type=float, default=100.0)
    p.add_argument("--skip", type=float, default=3.0)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--window", type=float, nargs=2, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    from myosuite.biomechanics.retarget import save_refit  # noqa: PLC0415

    m, qpos, meta = retarget_trial(
        args.trial, args.model, args.belt_speed, rate=args.rate, skip=args.skip,
        duration=args.duration, window=tuple(args.window) if args.window else None,
    )  # fmt: skip
    save_refit(args.out, m, qpos, args.rate, meta)
    print(json.dumps({"out": str(args.out), **meta["residuals"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
