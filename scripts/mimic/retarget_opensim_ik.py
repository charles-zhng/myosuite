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
path is refitted to the contacts: per frame the root follows the stance feet (the
mean sole height of the stance feet to zero, their mean horizontal velocity removed,
6 Hz low-pass), and is lifted locally where a swing foot would go through the floor.
The walking speed then follows the model's stride (recorded as
``root_speed_mps_fitted``), not the belt.

The clip is cropped to whole right-leg gait cycles (right heel strike to right heel
strike) after ``--skip`` seconds and written with :func:`~myosuite.biomechanics.retarget.save_refit`.
Its metadata records the source (path, sha256), the time of frame 0 in the trial's
``Header`` clock and the gait events (to align force plates and EMG), the body's
kinematic fingerprint and the fit residuals: limit violations before clamping, the
coupling residual, foot penetration, stance float and stance foot slip, before and
after the contact fit (stance from the treadmill belts' force, else the first 60 % of
each gait cycle). Marker error is not available: the trial's markers were not staged.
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
"""Vertical plate force above which a foot counts as in stance (N)."""


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open() as fh:
        header = next(csv.reader(fh))
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    return header, np.atleast_2d(data)


def _events(time: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Times where a 0-100 % phase column wraps (the event it counts from)."""
    idx = np.flatnonzero(np.diff(phase) < -50) + 1
    return time[idx]


def _stance(fp_path: Path, time: np.ndarray) -> np.ndarray | None:
    """``(T, 2)`` left/right stance from the treadmill belts' vertical force."""
    if not fp_path.is_file():
        return None
    head, fp = _read_csv(fp_path)
    cols = {"l": "Treadmill_L_vy", "r": "Treadmill_R_vy"}
    if not all(c in head for c in cols.values()):
        return None
    out = np.zeros((len(time), 2), bool)
    for s, side in enumerate("lr"):
        f = np.interp(time, fp[:, 0], fp[:, head.index(cols[side])])
        out[:, s] = f > STANCE_N
    # overground trials keep the (unloaded) belt columns
    return out if out.any(0).all() else None


STANCE_PHASE = 60.0
"""Gait-cycle percentage of stance when no force plate covers the foot."""


def _gc_stance(gc: np.ndarray, head: list[str], time: np.ndarray) -> np.ndarray:
    """Stance as the first :data:`STANCE_PHASE` % of each gait cycle (the files'
    ``ToeOff`` columns are identical for both legs, so they are not used)."""
    phase = np.interp(time, gc[:, 0], gc[:, head.index("HeelStrike")])
    return phase < STANCE_PHASE


FOOT_BODIES = (("calcn_l", "toes_l"), ("calcn_r", "toes_r"))


def _contacts(
    m: mujoco.MjModel, qpos: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and foot (left, right): the sole height ``(T, 2)`` and the horizontal
    velocity of the foot body nearest the ground (calcaneus or toes), ``(T, 2, 2)``."""
    from myosuite.core.retargeting import _geom_bottom  # noqa: PLC0415

    d = mujoco.MjData(m)
    ids = [[m.body(b).id for b in side] for side in FOOT_BODIES]
    geoms = {
        b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
            and (m.geom_contype[g] or m.geom_conaffinity[g])]
        for side in ids for b in side
    }  # fmt: skip
    low = np.empty((len(qpos), 2, 2))
    org = np.empty((len(qpos), 2, 2, 2))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for s, side in enumerate(ids):
            for k, b in enumerate(side):
                low[t, s, k] = min(_geom_bottom(m, d, g) for g in geoms[b])
                org[t, s, k] = d.xpos[b, :2]
    vel = np.gradient(org, dt, axis=0)
    pick = np.argmin(low, axis=2)
    rows = np.arange(len(qpos))[:, None]
    sides = np.arange(2)[None]
    return low.min(axis=2), vel[rows, sides, pick]


def _contact_kinematics(
    m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray, dt: float
) -> dict[str, Any]:
    """Penetration, stance float and stance slip of a clip (mm and m/s)."""
    sole, vel = _contacts(m, qpos, dt)
    fl = np.maximum(sole[stance], 0.0) * 1e3
    slip = np.linalg.norm(vel[stance], axis=-1)
    return {
        "penetration_mm": float(max(0.0, -sole.min()) * 1e3),
        "stance_float_mm_median": float(np.median(fl)),
        "stance_float_mm_p95": float(np.percentile(fl, 95)),
        "stance_slip_mps_median": float(np.median(slip)),
        "stance_slip_mps_p95": float(np.percentile(slip, 95)),
    }


def _fit_root_to_contacts(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    stance: np.ndarray,
    root_qadr: int,
    dt: float,
    cutoff_hz: float = 6.0,
) -> np.ndarray:
    """Move the root so the stance feet rest on the floor and do not slide.

    The IK's pelvis path belongs to the subject's (scaled) body; on the unscaled model
    the same joint angles put the stance feet above or below the floor and let them
    slide. Per frame the root is lowered by the mean sole height of the stance feet and
    moved against their mean horizontal velocity (integrated), both low-passed at
    *cutoff_hz* (zero phase); frames without a stance foot are interpolated.
    """
    from scipy.signal import butter, filtfilt  # noqa: PLC0415

    sole, vel = _contacts(m, qpos, dt)
    n = stance.sum(1)
    known = n > 0
    dz = np.where(known, -(sole * stance).sum(1) / np.maximum(n, 1), np.nan)
    dv = np.where(
        known[:, None], -(vel * stance[..., None]).sum(1) / np.maximum(n, 1)[:, None],
        np.nan,
    )  # fmt: skip
    idx = np.arange(len(qpos))
    dz = np.interp(idx, idx[known], dz[known])
    dv = np.stack([np.interp(idx, idx[known], dv[known, i]) for i in range(2)], 1)
    b, a = butter(2, cutoff_hz * 2 * dt)
    dz, dv = filtfilt(b, a, dz), filtfilt(b, a, dv, axis=0)
    out = qpos.copy()
    out[:, root_qadr + 2] += dz
    shift = np.concatenate(
        [np.zeros((1, 2)), np.cumsum(0.5 * (dv[1:] + dv[:-1]) * dt, 0)]
    )
    out[:, root_qadr : root_qadr + 2] += shift
    # lift locally where a (swing) foot would go through the floor
    from scipy.ndimage import maximum_filter1d  # noqa: PLC0415

    sole, _ = _contacts(m, out, dt)
    pen = np.maximum(0.0, -sole.min(1))
    lift = filtfilt(b, a, maximum_filter1d(pen, size=max(3, int(0.1 / dt))))
    out[:, root_qadr + 2] += np.maximum(lift, 0.0)
    sole, _ = _contacts(m, out, dt)
    out[:, root_qadr + 2] -= min(0.0, float(sole.min()))
    return out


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
    gc_head_l, gc_l = _read_csv(trial / "gcLeft_data.csv")
    gc_stance = np.stack(
        [_gc_stance(gc, h, ct) for gc, h in ((gc_l, gc_head_l), (gc_r, gc_head))],
        axis=1,
    )
    fp_stance = _stance(trial / "fp_data.csv", ct)
    stance = gc_stance if fp_stance is None else fp_stance
    dt = 1.0 / rate
    r = info.root_qadr

    def speed(q: np.ndarray) -> float:
        return float(
            np.linalg.norm(q[-1, r : r + 2] - q[0, r : r + 2]) / (ct[-1] - ct[0])
        )

    raw_speed = speed(qpos)
    pre = _contact_kinematics(m, qpos, stance, dt)
    qpos = _fit_root_to_contacts(m, qpos, stance, info.root_qadr, dt)
    post = _contact_kinematics(m, qpos, stance, dt)

    residuals: dict[str, Any] = {
        "marker_error": "not computable: the trial's marker files were not staged",
        "limit_violations_before_clamp": limits,
        "limit_violation_count": int(sum(v["frames"] for v in limits.values())),
        "coupling_residual": coupling_residual,
        "stance_source": f"treadmill belt vertical force > {STANCE_N} N"
        if fp_stance is not None
        else f"first {STANCE_PHASE} % of each gcLeft/gcRight cycle",
        "stance_fraction": {s: float(stance[:, i].mean()) for i, s in enumerate("lr")},
        "gc_vs_fp_stance_agreement": None
        if fp_stance is None
        else float((fp_stance == gc_stance).mean()),
        "before_contact_fit": pre,
        **post,
        "root_speed_mps_ik": raw_speed,
        "root_speed_mps_fitted": speed(qpos),
    }

    events = {
        "right_heel_strike": _events(gc_r[:, 0], gc_r[:, gc_head.index("HeelStrike")]),
        "right_toe_off": _events(gc_r[:, 0], gc_r[:, gc_head.index("ToeOff")]),
        "left_heel_strike": _events(gc_l[:, 0], gc_l[:, gc_head_l.index("HeelStrike")]),
        "left_toe_off": _events(gc_l[:, 0], gc_l[:, gc_head_l.index("ToeOff")]),
    }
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
        "mapping": {
            "coordinates": list(mapped.coordinates),
            "unmapped": list(mapped.unmapped),
            "signs": dict(om.GAIT2392_SIGNS),
            "unset_joints": "arms and lumbar at qpos0 (no data; lumbar locked in the IK)",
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
