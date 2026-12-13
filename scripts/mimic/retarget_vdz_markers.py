# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit tracking clips to the van der Zee et al. 2022 marker trials (trunk and arms measured).

    python scripts/mimic/retarget_vdz_markers.py --subject 3 --trial 21 --out-dir <dir>

Per subject: the body is scaled to the standing trial (hip centres from the pelvis
markers, knee and ankle centres between the epicondyle and malleolus markers; mass and
height from the dataset) with :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body`
on the ``myofullbody_v2_calf_elastic_toe`` body, strength scaled with mass. The static
pose is fitted to the markers on bony landmarks (their model positions from the bone
meshes, :data:`~myosuite.integrations.vanderzee2022.MESH_LANDMARKS`) and the hip
centres, the pelvis by its anatomical frame and the feet flat on the floor
(:func:`calibrate`), and every marker is placed where it was in that pose
(:func:`~myosuite.biomechanics.marker_ik.calibrate_markers`). The walking trial's
markers (gaps up to :data:`MAX_GAP_S` filled, low-passed at ``--lowpass-hz``) are fitted
frame by frame on the free root and every independent joint (trunk on all three axes,
shoulders and elbows); the MTP joint carries no marker and is held at zero, then
dorsiflexed in stance as in the OpenSim clips (``_flat_toes`` of
``retarget_opensim_ik.py`` with the standing target). The belt speed, measured from
the flat stance feet's markers (1-3 % under the nominal 1.25 m/s), times time is
added along the walking direction, and stance and gait events come from the belts'
vertical force. The root is not refitted to the contacts unless ``--contact-fit``; its
correction is then reported against the marker error.

The clip covers whole right-leg gait cycles of ``--duration`` seconds starting at the
first right heel strike after ``--skip`` seconds, at the marker rate (120 Hz), and is
written with :func:`~myosuite.biomechanics.retarget.save_refit` with its subject-body
record next to it. Nothing here is committed: clips and records hold data derived from
the dataset.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np

BODY = "myofullbody_v2_calf_elastic_toe"
"""Default body (the current best of supermimic's ``BODIES``)."""
MAX_GAP_S = 0.1
"""Longest marker gap filled by interpolation [s]."""
STANCE_LOWPASS_HZ = 15.0
"""Low-pass of the belts' vertical force before the stance threshold."""
PAD_S = 1.0
"""Marker data fitted (and filtered) beyond each end of the clip [s]."""
MARKER_WEIGHTS = {"SACR": 5.0, "LASI": 5.0, "RASI": 5.0}
"""Fit weights of the pelvis markers (others 1): on bone with little soft tissue, unlike
the thigh clusters, they set the root."""

_ROOT = Path(__file__).resolve().parents[2]


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def base_config(body: str = BODY) -> Any:
    """``FullbodyV2SpecConfig`` of a supermimic body name."""
    sys.path.insert(0, str(_ROOT / "training" / "supermimic"))
    from supermimic.env import body_task  # noqa: PLC0415

    return body_task(body)[2]


def static_markers(raw: Any) -> dict[str, np.ndarray]:
    """Mean position of each marker over the standing trial [m] (markers seen in half the frames)."""
    out = {}
    for i, n in enumerate(raw.marker_names):
        x = raw.markers[:, i]
        if np.isfinite(x[:, 0]).mean() >= 0.5:
            out[n] = np.nanmean(x, axis=0)
    return out


def joint_centres(markers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Hip (Harrington), knee and ankle centres of both sides from marker positions."""
    from myosuite.biomechanics.marker_ik import harrington_hip_centres  # noqa: PLC0415

    hl, hr = harrington_hip_centres(markers["LASI"], markers["RASI"], markers["SACR"])
    out = {"HJC_L": hl, "HJC_R": hr}
    for s in "LR":
        out[f"KJC_{s}"] = 0.5 * (markers[f"{s}LEP"] + markers[f"{s}MEP"])
        out[f"AJC_{s}"] = 0.5 * (markers[f"{s}LML"] + markers[f"{s}MML"])
    return out


def segment_lengths(markers: dict[str, np.ndarray]) -> dict[str, float]:
    """``leg`` (hip to knee plus knee to ankle, mean of sides) and ``pelvis_width`` [m]."""
    jc = joint_centres(markers)
    leg = [
        np.linalg.norm(jc[f"HJC_{s}"] - jc[f"KJC_{s}"])
        + np.linalg.norm(jc[f"KJC_{s}"] - jc[f"AJC_{s}"])
        for s in "LR"
    ]
    return {
        "leg": float(np.mean(leg)),
        "pelvis_width": float(np.linalg.norm(jc["HJC_L"] - jc["HJC_R"])),
    }


def subject_model(
    subject: int, out_dir: Path, body: str = BODY
) -> tuple[str, Any, dict[str, Any]]:
    """Registered model name of the subject body (record cached in *out_dir*), the body and its inputs."""
    from myosuite.core.fullbody_v2 import subject_bodies as sb  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    record = Path(out_dir) / f"p{subject}_{body}.json"
    cfg = base_config(body)
    mass, height = vdz.subject_mass_height(root, subject)
    raw = vdz.raw_trial(root, subject, "standing")
    lengths = segment_lengths(static_markers(raw))
    if record.is_file():
        sbody = sb.load_record(record)
    else:
        data = sb.SubjectData(
            subject=f"p{subject}", dataset="vanderzee2022", height=height, mass=mass,
            segment_lengths=lengths,
            sources=(str(vdz.c3d_path(root, subject, "standing")),),
        )  # fmt: skip
        sbody = sb.subject_body(data, cfg)
        sb.write_record(sbody, record)
    name = resolve_model("myofullbody_v2", sbody.config(cfg))
    return (
        name,
        sbody,
        {
            "mass_kg": mass,
            "height_m": height,
            "static_lengths_m": lengths,
            "record": str(record),
        },
    )


PELVIS_WEIGHT = 5.0
"""Weight of the pelvis-frame targets of the standing calibration."""
SOLE_WEIGHT = 5.0
"""Weight of the sole-on-the-floor targets of the standing calibration."""


def calibrate(m: mujoco.MjModel, static: dict[str, np.ndarray]) -> Any:
    """Static calibration of the van der Zee markers on model *m*.

    The pelvis is posed by its anatomical frame: the model's frame of its two ASIS and
    mid-PSIS mesh landmarks is aligned with the markers' frame of the ASIS and sacral
    markers (orientation and ASIS midpoint, not the landmark distances, which differ
    by the soft tissue). The hip centres come from Harrington's regression, the knee,
    ankle, elbow and wrist from their bony landmarks, and each foot stands flat: its
    plantar heel and fifth-metatarsal-head vertices
    (:func:`~myosuite.integrations.vanderzee2022.sole_landmarks`) at
    :data:`~myosuite.integrations.vanderzee2022.PLANTAR_PAD_M` above the floor, below
    where a first fit put them.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import Landmark  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    markers = [
        Landmark(n, b, weight=MARKER_WEIGHTS.get(n, 1.0))
        for n, b in vdz.marker_bodies(tuple(static)).items()
    ]
    anat = vdz.anatomical_offsets(m, tuple(static))
    om, rm = vdz.pelvis_frame(anat.pop("LASI"), anat.pop("RASI"), anat.pop("SACR"))
    ok, rk = vdz.pelvis_frame(static["LASI"], static["RASI"], static["SACR"])
    pel = vdz.anatomical_offsets(m, ("LASI", "RASI", "SACR"))
    extra = [
        (Landmark(f"PELVIS_{n}", "pelvis", pos=tuple(map(float, x)), weight=PELVIS_WEIGHT),
         ok + rk @ (rm.T @ (x - om)))
        for n, x in pel.items()
    ]  # fmt: skip
    jc = joint_centres(static)
    extra += [
        (Landmark(f"HJC_{s}", f"femur_{s.lower()}", weight=2.0), jc[f"HJC_{s}"])
        for s in "LR"
    ]
    first = mik.calibrate_markers(
        m, static, markers, anat, extra, posture=vdz.STATIC_POSTURE
    )
    d = mujoco.MjData(m)
    d.qpos[:] = first.qpos
    mujoco.mj_kinematics(m, d)
    for side in "lr":
        for n, rule in vdz.sole_landmarks(side).items():
            off = mik.mesh_landmark(m, rule)
            b = m.body(rule.body).id
            x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ off
            extra.append((Landmark(n, rule.body, pos=tuple(map(float, off)), weight=SOLE_WEIGHT),
                          np.array([x[0], x[1], vdz.PLANTAR_PAD_M])))  # fmt: skip
    return mik.calibrate_markers(
        m, static, markers, anat, extra, posture=vdz.STATIC_POSTURE
    )


def static_pose(m: mujoco.MjModel, cal: Any) -> dict[str, float]:
    """Standing-pose joint angles [deg] of a calibration (hips, knees, ankles, elbows, lumbar)."""
    out = {}
    for j in ("flex_extension", "hip_flexion_l", "hip_flexion_r", "knee_angle_l", "knee_angle_r",
              "ankle_angle_l", "ankle_angle_r", "elbow_flexion_l", "elbow_flexion_r"):  # fmt: skip
        out[j] = float(np.degrees(cal.qpos[m.jnt_qposadr[m.joint(j).id]]))
    return out


def _seed(
    m: mujoco.MjModel, static_q: np.ndarray, first: dict[str, np.ndarray]
) -> np.ndarray:
    """The static pose facing +x, with the root moved to the first frame's pelvis markers."""
    free = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    adr = m.jnt_qposadr[free]
    q = static_q.copy()
    q[adr + 3 : adr + 7] = m.qpos0[adr + 3 : adr + 7]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    pel = np.mean([first[k] for k in ("LASI", "RASI", "SACR")], axis=0)
    q[adr : adr + 3] += pel - d.xpos[m.body("pelvis").id]
    return q


def _right_cycles(
    events: dict[str, np.ndarray], t0: float, t1: float, duration: float
) -> tuple[float, float]:
    hs = events["right_heel_strike"]
    hs = hs[(hs >= t0) & (hs <= t1)]
    if len(hs) < 2:
        raise ValueError("fewer than two right heel strikes in the trial window")
    ends = hs[hs <= hs[0] + duration]
    return float(hs[0]), float(ends[-1] if len(ends) > 1 else hs[1])


def fit_trial(
    subject: int,
    trial: int,
    out_dir: Path,
    *,
    body: str = BODY,
    skip: float = 5.0,
    duration: float = 10.0,
    lowpass_hz: float | None = 6.0,
    belt_speed: float | None = None,
    contact_fit: bool = False,
) -> tuple[mujoco.MjModel, np.ndarray, dict[str, Any], np.ndarray]:
    """Fit one trial; returns ``(model, qpos, meta, stance)`` and writes nothing.

    Args:
        subject: Subject number (1-9).
        trial: Trial number (1-33).
        out_dir: Folder of the cached subject-body record.
        body: Base body (supermimic ``BODIES`` name).
        skip: Seconds of the trial before the clip may start.
        duration: Longest clip [s], cut to whole right gait cycles.
        lowpass_hz: Marker low-pass before the fit (``None``: unfiltered).
        belt_speed: Belt speed [m/s]; ``None``: measured from the stance feet
            (:func:`~myosuite.integrations.vanderzee2022.belt_speed`).
        contact_fit: Refit the root translation to the stance feet afterwards.
    """
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import RefitConfig, file_sha256  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        ModelInfo,
        compiled_body,
        kinematic_fingerprint,
        model_cfg,
        model_version,
    )
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    rt = _module(
        "retarget_opensim_ik", _ROOT / "scripts" / "mimic" / "retarget_opensim_ik.py"
    )
    refs = biomech_refs_root()
    root = vdz.dataset_root(refs)
    name, sbody, inputs = subject_model(subject, out_dir, body)
    m = compiled_body(name)
    static = static_markers(vdz.raw_trial(root, subject, "standing"))
    cal = calibrate(m, static)

    check = vdz.check_trial(root, subject, trial, MAX_GAP_S)
    if not check.usable:
        raise ValueError(
            f"p{subject} T{trial} is not usable: {'; '.join(check.reasons)}"
        )
    raw = vdz.relabel(vdz.raw_trial(root, subject, trial), check.relabel)
    rate = raw.marker_rate
    nominal = float(vdz.trial_table(root)[trial][0])
    speed = vdz.belt_speed(raw) if belt_speed is None else belt_speed
    events = vdz.belt_events(raw, STANCE_LOWPASS_HZ)
    t_end = (len(raw.markers) - 1) / rate
    start, end = _right_cycles(events, skip + PAD_S, t_end - PAD_S, duration)
    names = [lm.source for lm in cal.lmap.landmarks]
    idx = [raw.marker_names.index(n) for n in names]
    pos, missing = mik.fill_gaps(raw.markers[:, idx], round(MAX_GAP_S * rate))
    f0, f1 = round((start - PAD_S) * rate), round((end + PAD_S) * rate)
    if missing[f0 : f1 + 1].any():
        bad = sorted(
            {names[i] for i in np.flatnonzero(missing[f0 : f1 + 1].any(axis=(0, 2)))}
        )
        raise ValueError(f"p{subject} T{trial}: unfillable marker gaps in {bad}")
    pos = pos[f0 : f1 + 1]
    if lowpass_hz:
        pos = jk.lowpass(pos, rate, lowpass_hz)
    tracks = {n: pos[:, i] for i, n in enumerate(names)}
    seed = _seed(m, cal.qpos, {n: v[0] for n, v in tracks.items()})
    ik_first = mik.fit_markers(m, cal.lmap, {n: v[:1] for n, v in tracks.items()}, seed,
                               RefitConfig(max_iters=300, step_tol=1e-9))  # fmt: skip
    fit = mik.fit_markers(m, cal.lmap, tracks, ik_first.qpos[0])
    a, b = round(start * rate) - f0, round(end * rate) - f0
    start, end = (f0 + a) / rate, (f0 + b) / rate
    qpos = fit.qpos[a : b + 1].copy()
    err = dataclasses.replace(fit, qpos=qpos, error_m=fit.error_m[a : b + 1],
                              iterations=fit.iterations[a : b + 1])  # fmt: skip
    dt = 1.0 / rate
    t = np.arange(len(qpos)) * dt
    info = ModelInfo(m)
    r = info.root_qadr
    lab_speed = float((qpos[-1, r] - qpos[0, r]) / (t[-1] - t[0]))
    qpos[:, r] += speed * t

    tf = np.arange(len(raw.force)) / raw.force_rate
    fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)
    load = np.stack([np.interp(start + t, tf, fz[:, k]) for k in range(2)], 1)
    stance = tc.clean_runs(load > vdz.CONTACT_N, max(1, round(rt.MIN_PHASE_S * rate)))
    qpos, toes = rt._flat_toes(m, qpos, stance, dt, standing_target=True)
    contact_before = tc.contact_kinematics(m, qpos, stance, dt)
    correction = None
    if contact_fit:
        fitted = tc.fit_root_to_contacts(m, qpos, tc.support_share(stance, load), r, dt)
        shift = np.linalg.norm(fitted[:, r : r + 3] - qpos[:, r : r + 3], axis=1)
        correction = {"root_shift_mm_median": float(np.median(shift) * 1e3),
                      "root_shift_mm_max": float(shift.max() * 1e3)}  # fmt: skip
        qpos = fitted

    def clip_speed(q: np.ndarray) -> float:
        return float(
            np.linalg.norm(q[-1, r : r + 2] - q[0, r : r + 2]) / (t[-1] - t[0])
        )

    src = vdz.c3d_path(root, subject, trial)
    ev = {k: [round(float(v - start), 4) for v in e if start - 1e-9 <= v <= end + 1e-9]
          for k, e in events.items()}  # fmt: skip
    meta: dict[str, Any] = {
        "source": "c3d_markers",
        "dataset": "vanderzee2022",
        "licence": "CC0 (van der Zee et al. 2022, doi:10.6084/m9.figshare.c.5897423.v1)",
        "source_file": str(src.relative_to(refs)),
        "source_sha256": file_sha256(src),
        "trial": f"T{trial}",
        "subject": f"p{subject}",
        "belt_speed_mps": speed,
        "belt_speed_nominal_mps": nominal,
        "model": model_cfg(name).clip_family,
        "model_variant": name,
        "model_version": model_version(name),
        "model_fingerprint": kinematic_fingerprint(name),
        "frequency": rate,
        "frames": len(qpos),
        "duration_s": float(t[-1]),
        "header_time_frame0_s": float(start),
        "header_time_end_s": float(end),
        "gait_events_s": ev,
        "gait_event_source": f"belt vertical force > {vdz.CONTACT_N} N after a "
        f"{STANCE_LOWPASS_HZ} Hz low-pass, runs under {rt.MIN_PHASE_S} s merged",
        "subject_body": {
            "base": body,
            **inputs,
            "segment_factors": sbody.segment_factors,
            "strength_scale": sbody.strength_scale,
        },  # fmt: skip
        "mapping": {
            "markers": {lm.source: lm.body for lm in cal.lmap.landmarks},
            "marker_lowpass_hz": lowpass_hz,
            "gaps_filled_up_to_s": MAX_GAP_S,
            "mtp": "no marker: held at 0 in the IK, dorsiflexed in stance (flat_toes)",
            "lab_to_model": vdz.LAB_TO_MODEL.tolist(),
        },
        "residuals": {
            "marker_error": err.summary(),
            "static_error_mm": {k: v * 1e3 for k, v in cal.static_error_m.items()},
            "static_pose_deg": static_pose(m, cal),
            "ik_iterations_max": int(err.iterations.max()),
            "flat_toes": toes,
            "lab_root_drift_mps": lab_speed,
            "root_speed_mps_fitted": clip_speed(qpos),
            "contact_fit": correction,
            "before_contact_fit": contact_before if contact_fit else None,
            **tc.contact_kinematics(m, qpos, stance, dt),
        },
        "trial_check": {"relabel": check.relabel, **check.measures},
        "quality_flags": [],
    }
    return m, qpos, meta, stance


PHASES = (10, 15, 20, 25, 30, 35, 40, 45, 50)
"""Gait-cycle percentages of the tabulated ankle moment."""
EARLY_SS = (15.0, 25.0)
LATE_SS = (35.0, 50.0)


def foot_extent(
    m: mujoco.MjModel, d: mujoco.MjData, side: str, fwd: np.ndarray
) -> tuple[float, float]:
    """Rear and front edge along *fwd* of a posed foot's contact geoms (calcaneus and toes) [m]."""
    lo, hi = np.inf, -np.inf
    for b in (f"calcn_{side}", f"toes_{side}"):
        bid = m.body(b).id
        for g in np.flatnonzero(m.geom_bodyid == bid):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            r = d.geom_xmat[g].reshape(3, 3)
            s = m.geom_size[g]
            proj = r.T @ fwd
            t = int(m.geom_type[g])
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                half = abs(proj[2]) * s[1] + s[0]
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = s[0]
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                half = float(np.abs(proj) @ s)
            else:
                half = float(np.sqrt(((proj * s) ** 2).sum()))
            c = float(d.geom_xpos[g] @ fwd)
            lo, hi = min(lo, c - half), max(hi, c + half)
    return lo, hi


def clip_kinetics(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    meta: dict[str, Any],
    stance: np.ndarray,
    side: str,
) -> dict[str, Any]:
    """Implied single-support kinetics and kinematics of one leg of a clip.

    In single support the whole implied ground wrench acts on the stance foot
    (:mod:`myosuite.biomechanics.clip_consistency`). Cycles run between the leg's heel
    strikes (first and last dropped). Moments N m/kg (ankle + dorsiflexion, knee +
    flexion), forces in body weights, positions along the walking direction [m].

    Returns:
        ``ffwd_bw_15_25``, ``fz_bw_15_25``, ``ankle_nm_kg`` (mean curve at
        :data:`PHASES`, NaN outside single support), ``ankle_peak_pf_nm_kg`` (most
        negative of the mean curve in single support), ``knee_nm_kg_35_50``,
        ``ankle_nm_kg_35_50``, ``cop_ahead_ankle_m_15_25`` and
        ``cop_ahead_ankle_m_35_50`` (from the talus origin),
        ``cop_travel_ss_m`` (in the foot, over single support), ``cop_in_foot_frac``
        (single-support frames with the centre of pressure between the foot's rear and
        front contact edges), ``cop_behind_heel_m`` / ``cop_past_toe_m`` (worst
        excursions), ``torso_pitch_range_deg`` (per stride, mean), ``n_cycles``.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    q = np.asarray(qpos, float)
    dt = 1.0 / float(meta["frequency"])
    t = np.arange(len(q)) * dt
    leg = "right" if side == "r" else "left"
    cycles = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"])
    si = "lr".index(side)
    ss = stance[:, si] & ~stance[:, 1 - si]
    v = cc.finite_difference_velocity(m, q, dt)
    mass = float(m.body_mass.sum())
    bw = mass * cc.GRAVITY
    wr = cc.implied_ground_wrench(m, q, v, dt)
    fwd = np.r_[tc.walk_direction(m, q), 0.0]
    cop = cc.centre_of_pressure(wr.force, wr.moment)
    tau, _ = cc.single_support_moments(m, q, v, dt, f"calcn_{side}")
    couplings = JointCouplings.from_model(m)
    d = mujoco.MjData(m)
    ankle_x = np.zeros(len(q))
    heel_x = np.zeros(len(q))
    edges = np.zeros((len(q), 2))
    pitch = np.zeros(len(q))
    torso = m.body("torso").id
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    r0 = d.xmat[torso].reshape(3, 3).copy()
    up = np.array([0.0, 0.0, 1.0])
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(m, d)
        ankle_x[k] = d.xpos[m.body(f"talus_{side}").id] @ fwd
        heel_x[k] = d.xpos[m.body(f"calcn_{side}").id] @ fwd
        edges[k] = foot_extent(m, d, side, fwd)
        a = d.xmat[torso].reshape(3, 3) @ r0.T @ up
        pitch[k] = np.degrees(np.arctan2(a @ fwd, a @ up))
    c = cop @ fwd

    def curves(x: np.ndarray) -> np.ndarray:
        return cc.phase_curves(np.where(ss, x, np.nan), t, cycles)

    def win(x: np.ndarray, lo: float, hi: float) -> float:
        return _mean(cc.window_mean(curves(x), lo, hi))

    ank = cc.coordinate_moment(m, couplings, q, tau, f"ankle_angle_{side}") / mass
    kne = cc.coordinate_moment(m, couplings, q, tau, f"knee_angle_{side}") / mass
    with np.errstate(all="ignore"):
        mean_ank = np.nanmean(curves(ank), axis=0)
    inside = (c >= edges[:, 0]) & (c <= edges[:, 1])
    travel = cc.window_travel(curves(c - heel_x), 0.0, 100.0)
    pr = cc.phase_curves(pitch, t, cycles)
    return {
        "n_cycles": len(cycles),
        "ffwd_bw_15_25": win(wr.force @ fwd / bw, *EARLY_SS),
        "fz_bw_15_25": win(wr.force[:, 2] / bw, *EARLY_SS),
        "ankle_nm_kg": {p: float(mean_ank[p]) for p in PHASES},
        "ankle_peak_pf_nm_kg": float(np.nanmin(mean_ank)),
        "knee_nm_kg_35_50": win(kne, *LATE_SS),
        "ankle_nm_kg_35_50": win(ank, *LATE_SS),
        "cop_ahead_ankle_m_15_25": win(c - ankle_x, *EARLY_SS),
        "cop_ahead_ankle_m_35_50": win(c - ankle_x, *LATE_SS),
        "cop_travel_ss_m": _mean(travel),
        "cop_in_foot_frac": float(inside[ss].mean()),
        "cop_behind_heel_m": float(np.max(np.where(ss, edges[:, 0] - c, -np.inf))),
        "cop_past_toe_m": float(np.max(np.where(ss, c - edges[:, 1], -np.inf))),
        "foot_length_m": float(np.median((edges[:, 1] - edges[:, 0])[ss])),
        "torso_pitch_range_deg": _mean(np.ptp(pr, axis=1)),
        "torso_pitch_mean_deg": float(np.mean(pitch)),
    }


def _mean(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def belt_kinetics(
    subject: int, trial: int, meta: dict[str, Any], side: str
) -> dict[str, Any]:
    """The belts' and the authors' values over the clip's own cycles of one leg.

    Returns:
        ``ffwd_bw_15_25`` per stride (belt fore-aft force of the leg, body weights,
        15 Hz low-pass), ``cop_ahead_ankle_m_15_25`` / ``_35_50`` / ``cop_travel_ss_m`` per stride
        (belt centre of pressure against the mid-malleolus point; travel in the foot,
        against the calcaneus marker, over the leg's single support), and the authors'
        Visual3D inverse dynamics of the same strides from the Level 3 export:
        ``v3d_ankle_nm_kg`` at :data:`PHASES` (mean curve), ``v3d_ankle_peak_pf_nm_kg``,
        ``v3d_knee_nm_kg_35_50`` and ``v3d_ankle_nm_kg_35_50`` (knee negated to flexion
        positive, as :data:`COLUMNS`).
    """
    import io  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from scipy.io import loadmat  # noqa: PLC0415

    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    raw = vdz.raw_trial(root, subject, trial)
    mass, _ = vdz.subject_mass_height(root, subject)
    bw = mass * cc.GRAVITY
    leg = "right" if side == "r" else "left"
    k = vdz.BELT_SIDES.index(leg)
    t0 = float(meta["header_time_frame0_s"])
    cycles = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"]) + t0
    tf = np.arange(len(raw.force)) / raw.force_rate
    fx = jk.lowpass(raw.force[:, k, 0], raw.force_rate, STANCE_LOWPASS_HZ)
    fz_all = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)
    ss = (fz_all[:, k] > vdz.CONTACT_N) & (fz_all[:, 1 - k] <= vdz.CONTACT_N)
    tm = np.arange(len(raw.markers)) / raw.marker_rate
    s = side.upper()
    ank = 0.5 * (raw.marker(f"{s}LML") + raw.marker(f"{s}MML"))
    cal = raw.marker(f"{s}CAL")
    ankx = np.interp(tf, tm, ank[:, 0])
    calx = np.interp(tf, tm, cal[:, 0])
    copx = raw.cop[:, k, 0]
    out: dict[str, Any] = {
        "ffwd_bw_15_25": cc.window_mean(
            cc.phase_curves(fx / bw, tf, cycles), *EARLY_SS
        ),
        "cop_ahead_ankle_m_15_25": cc.window_mean(
            cc.phase_curves(np.where(ss, copx - ankx, np.nan), tf, cycles), *EARLY_SS
        ),
        "cop_ahead_ankle_m_35_50": cc.window_mean(
            cc.phase_curves(np.where(ss, copx - ankx, np.nan), tf, cycles), *LATE_SS
        ),
        "cop_travel_ss_m": cc.window_travel(
            cc.phase_curves(np.where(ss, copx - calx, np.nan), tf, cycles), 0.0, 100.0
        ),
    }
    with zipfile.ZipFile(root / vdz.LEVEL3_ZIP) as z:
        name = next(
            n for n in z.namelist() if n.endswith(f"p{subject}export_T{trial:02d}.mat")
        )
        with z.open(name) as fh:
            lv = loadmat(io.BytesIO(fh.read()), squeeze_me=True,
                         variable_names=[f"{side}_ank_moment", f"{side}_kne_moment"])  # fmt: skip
    t3 = np.arange(len(lv[f"{side}_ank_moment"])) / raw.marker_rate
    a3 = cc.phase_curves(np.asarray(lv[f"{side}_ank_moment"])[:, 0], t3, cycles)
    k3 = cc.phase_curves(-np.asarray(lv[f"{side}_kne_moment"])[:, 0], t3, cycles)
    mean = np.nanmean(a3, axis=0)
    out |= {
        "v3d_ankle_nm_kg": {p: float(mean[p]) for p in PHASES},
        "v3d_ankle_peak_pf_nm_kg": float(np.nanmin(mean[:60])),
        "v3d_knee_nm_kg_35_50": float(np.nanmean(cc.window_mean(k3, *LATE_SS))),
        "v3d_ankle_nm_kg_35_50": float(np.nanmean(cc.window_mean(a3, *LATE_SS))),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    from myosuite.biomechanics.retarget import save_refit  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--trial", type=int, default=21)
    p.add_argument("--body", default=BODY)
    p.add_argument("--skip", type=float, default=5.0)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--lowpass-hz", type=float, default=6.0)
    p.add_argument("--contact-fit", action="store_true")
    p.add_argument("--pelvis-marker-weight", type=float, default=MARKER_WEIGHTS["SACR"])
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    MARKER_WEIGHTS.update(dict.fromkeys(MARKER_WEIGHTS, args.pelvis_marker_weight))
    m, qpos, meta, stance = fit_trial(
        args.subject, args.trial, args.out_dir, body=args.body, skip=args.skip,
        duration=args.duration, lowpass_hz=args.lowpass_hz, contact_fit=args.contact_fit,
    )  # fmt: skip
    tag = "_contact" if args.contact_fit else ""
    out = args.out_dir / f"p{args.subject}_T{args.trial}{tag}.npz"
    save_refit(out, m, qpos, meta["frequency"], meta)
    np.save(out.with_suffix(".stance.npy"), stance)
    print(json.dumps({"out": str(out), **meta["residuals"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
