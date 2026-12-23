# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit tracking clips to the Koelewijn et al. 2019 treadmill marker trials.

    python scripts/mimic/retarget_koelewijn_markers.py --subject 1 --trial 1 --out-dir <dir> [--report]

The van der Zee workflow (``retarget_vdz_markers.py``) with what this marker set needs:

- **No standing trial.** The markers are placed from walking frames instead
  (:func:`calibrate_walking`): at the middle of each single support the stance foot is
  flat on the belt, so every such frame is calibrated as van der Zee's standing trial
  is (pelvis from the functional hip centres and the ASIS markers, the leg's bony
  landmarks, the acromion direction, the stance foot flat on a floor the leg chain
  sets), and each marker's body offset is the median over those frames (a leg's markers
  over its own stances only).
- **Lateral markers only.** The knee and ankle have lateral markers (``LEK``, ``LM``)
  and the thigh a three-marker set (trochanter, thigh, epicondyle). The leg length is
  the hip-centre to lateral-epicondyle to lateral-malleolus marker distance compared
  with the model's leg between the same landmarks (:func:`lateral_leg_ratio`).
- **No arm, head or toe markers used.** The arms are held at the model's ``qpos0``
  (:data:`ARM_POSTURE`); the toe markers ``LTOE``/``RTOE`` and the navel marker
  are not fitted (the MTP is dorsiflexed only as far as keeps the toes out of the
  belt, :func:`~myosuite.core.trajectory_contacts.rest_toes`; the toe markers'
  distance from their calibrated points is reported).

On a body with the midfoot joint the fifth-metatarsal marker sits on the forefoot and each
arch is held at its quasi-static angle under the plate load, as in the van der Zee workflow.

Per subject the body is scaled once, from the 1.3 m/s level trial (trial 1), with
:func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` (plate mass, reported
length, leg length, ASIS width). Clips cover whole right-leg gait cycles of
``--duration`` seconds from the first right heel strike after ``--skip`` seconds whose
window holds no gap of a fitted marker over :data:`MAX_GAP_S` (default from 180 s: inside
the last four minutes, over which the metabolic rate is averaged). Belt speed, stance, floor
and toes follow the van der Zee workflow. Nothing here is committed:
clips and records hold data derived from the dataset.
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

BODY = "myofullbody_v2"
MAX_GAP_S = 0.1
PAD_S = 1.0
STANCE_LOWPASS_HZ = 15.0
BODY_TRIAL = 1
"""Trial the subject body is scaled from (1.3 m/s level)."""
ALIAS = {
    "ASIS": "ASI", "PSIS": "PSI", "GTRO": "GTR", "LEK": "LEP", "LM": "LML",
    "HEE": "CAL", "MT5": "5TH", "ACR": "AC",
}  # fmt: skip
"""Koelewijn marker stem -> van der Zee stem of the same landmark (``retarget_vdz_markers``)."""
MARKER_BODIES: dict[str, str] = {
    "SACR": "pelvis", "LASIS": "pelvis", "RASIS": "pelvis", "LPSIS": "pelvis",
    "RPSIS": "pelvis", "T10": "thoracic10", "STRN": "torso", "XYPH": "torso",
    "LACR": "torso", "RACR": "torso",
    "{s}GTRO": "femur_{side}", "F{s}THI": "femur_{side}", "{s}LEK": "femur_{side}",
    "{s}ATI": "tibia_{side}", "{s}LM": "tibia_{side}",
    "{s}HEE": "calcn_{side}", "{s}MT5": "calcn_{side}", "{s}TOE": "toes_{side}",
}  # fmt: skip
"""Marker -> model body. The acromion markers are fitted on the torso as van der Zee's
(``ACROMION_BODY``); ``NAVE`` (skin over the abdomen) is not used."""
NOT_FITTED = ("LTOE", "RTOE")
"""Calibrated but not fitted: the MTP follows the toes' contact with the belt."""
MARKER_WEIGHTS = dict.fromkeys(
    ("SACR", "LASIS", "RASIS", "LPSIS", "RPSIS", "LACR", "RACR"), 5.0
)
"""Pelvis and acromion weights, as van der Zee's (``MARKER_WEIGHTS``)."""
ARM_JOINTS = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion", "pro_sup",
              "deviation", "flexion")  # fmt: skip
ARM_PRIOR_WEIGHT = 0.5
"""Prior weight [m/rad] holding the unmarked arms at ``qpos0``."""
CAL_PER_LEG = 6
"""Single supports per leg used by the walking calibration."""
HJC_SPAN_S = 60.0
"""Marker data used for the functional hip centres [s] (from the clip window on)."""


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_ROOT = Path(__file__).resolve().parents[2]


def vdz_workflow() -> ModuleType:
    """The van der Zee workflow module."""
    return _module(
        "retarget_vdz_markers", _ROOT / "scripts" / "mimic" / "retarget_vdz_markers.py"
    )


def alias(name: str) -> str:
    """The van der Zee name of a Koelewijn landmark marker (itself if none)."""
    for side in ("L", "R", ""):
        stem = name[len(side) :]
        if name.startswith(side) and stem in ALIAS:
            return side + ALIAS[stem]
    return name


def marker_bodies(
    labels: tuple[str, ...], m: mujoco.MjModel | None = None
) -> dict[str, str]:
    """``marker -> body`` for the :data:`MARKER_BODIES` labels present in *labels*; the
    fifth-metatarsal marker on ``vanderzee2022.metatarsal_body`` of *m*."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    out = {}
    for pattern, body in MARKER_BODIES.items():
        for s, side in (("L", "l"), ("R", "r")):
            name = pattern.format(s=s)
            if name in labels:
                out[name] = body.format(side=side)
                if pattern == "{s}MT5":
                    out[name] = vdz.metatarsal_body(side, m)
    return out


def arch_priors(m: mujoco.MjModel, stance: str) -> tuple[tuple[str, float, float], ...]:
    """Midfoot priors of a single-support frame (``[]`` without the midfoot joint): the
    *stance* arch (``L``/``R``) at its quasi-static angle under the body weight at the
    ankle, the other unloaded, toes flat (van der Zee's ``standing_arch`` on one leg)."""
    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn  # noqa: PLC0415

    wf = vdz_workflow()
    bw = float(m.body_mass.sum()) * 9.81
    return tuple(
        (j, float(amn.arch_state(m, bw * (s.upper() == stance), side=s).angle), wf.ARCH_WEIGHT)
        for j, s in zip(wf.midfoot_joints(m), "lr", strict=False)
    )  # fmt: skip


def cop_ahead_of_ankle(m: mujoco.MjModel, raw: Any, times: np.ndarray) -> np.ndarray:
    """``(T, 2)`` plate centre of pressure (left, right) ahead of the malleoli midpoint [m]
    at *times* [s] (NaN unloaded). The trials have the lateral malleolus marker only; the
    model's distance from it to the midpoint is added."""
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    tf = np.arange(len(raw.force)) / raw.force_rate
    tm = np.arange(len(raw.markers)) / raw.marker_rate
    near = np.clip(np.searchsorted(tf, times), 0, len(tf) - 1)
    out = np.full((len(times), 2), np.nan)
    for s, side in enumerate(("left", "right")):
        S = side[0].upper()
        off = vdz.anatomical_offsets(m, (f"{S}LML", f"{S}MML"))
        rot = d.xmat[m.body(f"tibia_{side[0]}").id].reshape(3, 3)
        mid = 0.5 * float((rot @ (off[f"{S}MML"] - off[f"{S}LML"]))[0])
        ankle = np.interp(tf, tm, raw.marker(f"{S}LM")[:, 0]) + mid
        out[:, s] = (raw.cop[:, kw.BELT_SIDES.index(side), 0] - ankle)[near]
    return out


def posture(m: mujoco.MjModel) -> tuple[tuple[str, float, float], ...]:
    """Fit priors: van der Zee's (MTP, subtalar, wrist) and the arms at ``qpos0``."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    held = {j for j, _, _ in vdz.STATIC_POSTURE}
    arms = tuple(
        (
            f"{j}_{s}",
            float(m.qpos0[m.jnt_qposadr[m.joint(f"{j}_{s}").id]]),
            ARM_PRIOR_WEIGHT,
        )
        for s in "lr"
        for j in ARM_JOINTS
        if f"{j}_{s}" not in held
    )
    return (*vdz.STATIC_POSTURE, *arms)


def landmark_offsets(
    m: mujoco.MjModel, labels: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Body-frame mesh positions of the markers on bony landmarks (van der Zee's rules)."""
    from myosuite.biomechanics.marker_ik import mesh_landmark  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    rules = vdz._mesh_landmarks("l", m) | vdz._mesh_landmarks("r", m)
    return {n: mesh_landmark(m, rules[alias(n)]) for n in labels if alias(n) in rules}


def lateral_leg_ratio(m: mujoco.MjModel) -> float:
    """The model's joint-centre leg over its hip-centre, lateral-epicondyle, lateral-malleolus leg (mean of sides)."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    off = landmark_offsets(m, ("LLEK", "LLM", "RLEK", "RLM"))
    bodies = marker_bodies(tuple(off))
    out = []
    for s in "LR":
        x = {n: d.xpos[m.body(bodies[f"{s}{n}"]).id] + d.xmat[m.body(bodies[f"{s}{n}"]).id].reshape(3, 3) @ off[f"{s}{n}"]
             for n in ("LEK", "LM")}  # fmt: skip
        hip, knee, ankle = (
            d.xpos[m.body(f"{b}_{s.lower()}").id] for b in ("femur", "tibia", "talus")
        )
        joint = np.linalg.norm(hip - knee) + np.linalg.norm(knee - ankle)
        out.append(
            joint
            / (np.linalg.norm(hip - x["LEK"]) + np.linalg.norm(x["LEK"] - x["LM"]))
        )
    return float(np.mean(out))


def fit_markers_of(raw: Any) -> list[str]:
    """Body markers of the fit present in a trial."""
    return [n for n in marker_bodies(tuple(raw.marker_names)) if n != "NAVE"]


def valid_frames(
    raw: Any, names: list[str], max_gap_s: float = MAX_GAP_S
) -> np.ndarray:
    """``(T,)`` frames where every marker of *names* is seen or inside a fillable gap."""
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

    idx = [raw.marker_names.index(n) for n in names]
    _, missing = mik.fill_gaps(raw.markers[:, idx], round(max_gap_s * raw.marker_rate))
    return ~missing.any(axis=(1, 2))


def crossover_frames(raw: Any) -> np.ndarray:
    """``(T,)`` frames of gait cycles in which a foot stepped onto the other belt.

    A cycle (heel strike to heel strike of one leg) is a crossover when, over 15-25 %
    of it (that leg's single support), the other plate carries a mean vertical force
    above :data:`~myosuite.integrations.koelewijn2019.CONTACT_N`.
    """
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    rate = raw.force_rate
    events = vdz.belt_events(raw, STANCE_LOWPASS_HZ)
    out = np.zeros(len(raw.force), bool)
    for k, side in ((0, "left"), (1, "right")):
        hs = np.round(events[f"{side}_heel_strike"] * rate).astype(int)
        for a, b in zip(hs[:-1], hs[1:], strict=True):
            n = b - a
            if (
                raw.force[a + int(0.15 * n) : a + int(0.25 * n), 1 - k, 2].mean()
                > kw.CONTACT_N
            ):
                out[a : b + 1] = True
    return out


def clip_window(
    raw: Any, names: list[str], skip: float, duration: float
) -> tuple[float, float]:
    """``(start, end)`` [s]: whole right cycles of about *duration* from the first right
    heel strike after *skip* whose padded window has only fillable marker gaps and no
    crossover step (:func:`crossover_frames`)."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    ok = valid_frames(raw, names) & ~crossover_frames(raw)
    rate = raw.marker_rate
    hs = vdz.belt_events(raw, STANCE_LOWPASS_HZ)["right_heel_strike"]
    t_end = (len(raw.markers) - 1) / rate
    for k, h in enumerate(hs):
        if h < skip + PAD_S:
            continue
        ends = hs[(hs > h) & (hs <= h + duration)]
        if len(ends) < 2 or ends[-1] + PAD_S > t_end:
            continue
        a, b = round((h - PAD_S) * rate), round((ends[-1] + PAD_S) * rate)
        if ok[a : b + 1].all():
            return float(h), float(ends[-1])
    raise ValueError(
        f"{raw.subject} T{raw.trial}: no gap- and crossover-free window of {duration} s after {skip} s"
    )


def _track(raw: Any, names: list[str], a: int, b: int, lowpass_hz: float | None,
           strict: bool = True) -> dict[str, np.ndarray]:  # fmt: skip
    """Gap-filled (over the whole trial, as :func:`valid_frames`), low-passed tracks of
    frames *a*-*b*; with ``strict=False`` a marker with unfillable gaps is filtered
    between them and keeps NaN there."""
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

    idx = [raw.marker_names.index(n) for n in names]
    pos, missing = mik.fill_gaps(
        raw.markers[:, idx], round(MAX_GAP_S * raw.marker_rate)
    )
    pos, missing = pos[a : b + 1], missing[a : b + 1]
    if strict and missing.any():
        raise ValueError(f"unfillable marker gaps in frames {a}-{b}")
    if lowpass_hz:
        pos = jk.lowpass(np.nan_to_num(pos), raw.marker_rate, lowpass_hz)
        pos[missing] = np.nan
    return {n: pos[:, i] for i, n in enumerate(names)}


PELVIS = ("LASIS", "RASIS", "LPSIS", "RPSIS", "SACR")
THIGH = ("GTRO", "THI", "LEK")


def _thigh(side: str) -> tuple[str, ...]:
    return tuple(f"F{side}THI" if n == "THI" else f"{side}{n}" for n in THIGH)


def harrington_prior(
    frame: dict[str, np.ndarray], asis_hip_ratio: float
) -> dict[str, np.ndarray]:
    """Harrington's hip centres (sacral point: mid-PSIS), mediolateral at the model's hip width about the ASIS midpoint (van der Zee's ``hip_prior``)."""
    from myosuite.biomechanics.marker_ik import harrington_hip_centres  # noqa: PLC0415

    mid_psis = 0.5 * (frame["LPSIS"] + frame["RPSIS"])
    hl, hr = harrington_hip_centres(frame["LASIS"], frame["RASIS"], mid_psis)
    mid = 0.5 * (frame["LASIS"] + frame["RASIS"])
    y = frame["LASIS"] - frame["RASIS"]
    half = 0.5 * np.linalg.norm(y) / asis_hip_ratio
    y = y / np.linalg.norm(y)
    return {f"HJC_{s}": h - ((h - mid) @ y) * y + sg * half * y
            for s, h, sg in (("L", hl, 1.0), ("R", hr, -1.0))}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class HipCentres:
    """Functional hip centres in a reference frame, carried by the pelvis markers.

    Attributes:
        reference: ``marker -> (3,)`` pelvis marker positions of the reference frame.
        centres: ``HJC_L``/``HJC_R`` in the reference frame's world coordinates.
        info: SCoRE residuals and singular values per side.
    """

    reference: dict[str, np.ndarray]
    centres: dict[str, np.ndarray]
    info: dict[str, Any]

    def at(self, frame: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Centres carried rigidly to a frame's pelvis markers."""
        from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

        ref = np.stack([self.reference[n] for n in PELVIS])
        r, t, _ = mik.cluster_poses(ref, np.stack([frame[n] for n in PELVIS])[None])
        return {k: v @ r[0].T + t[0] for k, v in self.centres.items()}


def functional_hip_centres(
    raw: Any, start_s: float, asis_hip_ratio: float
) -> HipCentres:
    """SCoRE hip centres over :data:`HJC_SPAN_S` of complete pelvis and thigh frames from *start_s*.

    As van der Zee's ``functional_hip_centres``: markers low-passed at 6 Hz, the
    clusters posed against a reference frame (here the first complete one), the
    Harrington prior kept along the axes walking leaves undetermined.
    """
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

    rate = raw.marker_rate
    a = round(start_s * rate)
    b = min(len(raw.markers), a + round(HJC_SPAN_S * rate))
    names = [*PELVIS, *_thigh("L"), *_thigh("R")]
    pos = raw.markers[a:b][:, [raw.marker_names.index(n) for n in names]]
    pos, missing = mik.fill_gaps(pos, round(MAX_GAP_S * rate))
    ok = ~missing.any(axis=(1, 2))
    pos = jk.lowpass(np.where(ok[:, None, None], pos, 0.0), rate, 6.0)[ok][
        round(rate) : -round(rate)
    ]
    ref = {n: pos[0, i] for i, n in enumerate(names)}
    prior = harrington_prior(ref, asis_hip_ratio)
    rp, tp, _ = mik.cluster_poses(pos[0, :5], pos[:, :5])
    centres, info = {}, {"frames": len(pos)}
    for k, s in enumerate("LR"):
        sl = slice(5 + 3 * k, 8 + 3 * k)
        rd, td, _ = mik.cluster_poses(pos[0, sl], pos[:, sl])
        fit = mik.functional_joint_centre((rp, tp), (rd, td), prior[f"HJC_{s}"])
        centres[f"HJC_{s}"] = fit.proximal
        info[f"rms_mm_{s}"] = 1e3 * fit.rms_m
        info[f"singular_values_{s}"] = fit.singular_values.tolist()
        info[f"functional_minus_prior_mm_{s}"] = (
            1e3 * (centres[f"HJC_{s}"] - prior[f"HJC_{s}"])
        ).tolist()
    return HipCentres({n: ref[n] for n in PELVIS}, centres, info)


def single_support_mids(stance: np.ndarray) -> dict[str, np.ndarray]:
    """Middle frame of every complete single support of each leg (``L``/``R``)."""
    out = {}
    for s, S in enumerate("LR"):
        ss = stance[:, s] & ~stance[:, 1 - s]
        v = np.r_[0, ss.astype(int), 0]
        a, b = np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)
        keep = (a > 0) & (b < len(ss))
        out[S] = ((a + b) // 2)[keep]
    return out


FLOOR_ITERS = 30
FLOOR_TOL_M = 1e-4


def calibrate_frame(
    m: mujoco.MjModel, frame: dict[str, np.ndarray], hjc: dict[str, np.ndarray], stance: str,
) -> Any:  # fmt: skip
    """Van der Zee's standing calibration (``calibrate``) on one single-support frame.

    The pelvis from the hip centres and ASIS markers (``pelvis_targets``), the
    trochanter, lateral-epicondyle and lateral-malleolus markers on their bony
    landmarks, the acromion markers' direction (``upper_targets``), and only the
    *stance* foot (``L``/``R``) flat on a floor the leg chain sets (``flat_foot_points``).
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import Landmark  # noqa: PLC0415

    wf = vdz_workflow()
    labels = tuple(frame)
    bodies = marker_bodies(labels, m)
    markers = [Landmark(n, b) for n, b in bodies.items() if n != "NAVE"]
    anat = {n: v for n, v in landmark_offsets(m, labels).items()
            if n[1:] in ("GTRO", "LEK", "LM")}  # fmt: skip
    vz = {
        "LASI": frame["LASIS"],
        "RASI": frame["RASIS"],
        "LAC": frame["LACR"],
        "RAC": frame["RACR"],
    }
    extra = [
        (Landmark(f"PELVIS_{n}", "pelvis", pos=tuple(map(float, off)), weight=wf.PELVIS_WEIGHT), x)
        for n, (off, x) in wf.pelvis_targets(m, vz, hjc).items()
    ]  # fmt: skip
    extra += [(Landmark(f"{n}_LM", body, pos=tuple(map(float, off))), x)
              for n, (body, off, x, _) in wf.upper_targets(m, vz, hjc).items()]  # fmt: skip
    feet = {n: p for n, p in wf.flat_foot_points(m, (f"{stance}CAL", f"{stance}5TH")).items()
            if n.startswith(stance)}  # fmt: skip
    back = {alias(n): n for n in labels}
    pri = (*posture(m), *arch_priors(m, stance))
    d = mujoco.MjData(m)
    cal = mik.calibrate_markers(m, frame, markers, anat, extra, posture=pri)
    floor = float(min(frame[f"{stance}HEE"][2], frame[f"{stance}MT5"][2])) - 0.03
    for _ in range(FLOOR_ITERS):
        d.qpos[:] = cal.qpos
        mujoco.mj_kinematics(m, d)
        foot = []
        for n, p in feet.items():
            xy = frame[back[p.marker]][:2] if p.marker else p.world(m, d)[:2]
            lm = Landmark(n, p.body, pos=tuple(map(float, p.offset)), weight=p.weight)
            foot.append((lm, np.array([xy[0], xy[1], floor + p.rise])))
        cal = mik.calibrate_markers(m, frame, markers, anat, extra + foot, posture=pri)
        d.qpos[:] = cal.qpos
        mujoco.mj_kinematics(m, d)
        total = sum(p.weight for p in feet.values())
        lift = (
            sum(p.weight * (p.world(m, d)[2] - floor - p.rise) for p in feet.values())
            / total
        )
        floor += lift
        if abs(lift) < FLOOR_TOL_M:
            break
    return cal


def calibrate_walking(
    m: mujoco.MjModel, tracks: dict[str, np.ndarray], frames: dict[str, np.ndarray], hip: HipCentres,
) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """Marker placement from single-support frames (:func:`calibrate_frame`), median offsets.

    Each leg's markers take the median of their offsets over that leg's stances, the
    pelvis and trunk markers over all frames.

    Returns:
        ``(calibration, info)``: the calibration (``qpos`` that of the first frame,
        ``static_error_m`` the median target residuals) and the per-marker spread of
        the offsets [mm].
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import LandmarkMap  # noqa: PLC0415

    offs: dict[str, list[np.ndarray]] = {}
    errs: dict[str, list[float]] = {}
    cals = []
    for side, ks in frames.items():
        for k in ks[:CAL_PER_LEG]:
            frame = {n: v[k] for n, v in tracks.items() if np.isfinite(v[k]).all()}
            cal = calibrate_frame(m, frame, hip.at(frame), side)
            cals.append(cal)
            for lm in cal.lmap.landmarks:
                n = lm.source
                own = lm.body[-1].upper() if lm.body[-2:] in ("_l", "_r") else ""
                if own and own != side:
                    continue
                offs.setdefault(n, []).append(np.asarray(lm.pos))
            for n, e in cal.static_error_m.items():
                errs.setdefault(n, []).append(e)
    base = cals[0].lmap.landmarks
    landmarks = tuple(
        dataclasses.replace(lm, pos=tuple(map(float, np.median(offs[lm.source], axis=0))),
                            weight=MARKER_WEIGHTS.get(lm.source, 1.0))
        for lm in base if lm.source not in NOT_FITTED
    )  # fmt: skip
    arch = arch_priors(m, "L")  # the fit sets the angles frame by frame
    lmap = LandmarkMap("markers", "1", landmarks, posture=(*posture(m), *arch))
    spread = {n: float(1e3 * np.median(np.linalg.norm(np.array(v) - np.median(v, axis=0), axis=1)))
              for n, v in offs.items()}  # fmt: skip
    toes = {
        n: tuple(map(float, np.median(offs[n], axis=0)))
        for n in NOT_FITTED
        if n in offs
    }
    cal = mik.Calibration(lmap=lmap, qpos=cals[0].qpos,
                          static_error_m={n: float(np.median(v)) for n, v in errs.items()})  # fmt: skip
    return cal, {"offset_spread_mm": spread, "frames": {s: len(k[:CAL_PER_LEG]) for s, k in frames.items()},
                 "toe_offsets": toes}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A trial's window, filtered marker tracks, stance and hip centres."""

    raw: Any
    start: float
    end: float
    frame0: int
    tracks: dict[str, np.ndarray]
    stance: np.ndarray
    hip: HipCentres


def prepare(subject: int, trial: int, *, skip: float, duration: float,
            lowpass_hz: float | None, asis_hip_ratio: float) -> Prepared:  # fmt: skip
    """Read a trial, choose its clip window, filter its markers and find its hip centres."""
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    rt = _module(
        "retarget_opensim_ik", _ROOT / "scripts" / "mimic" / "retarget_opensim_ik.py"
    )
    raw = kw.raw_trial(kw.dataset_root(biomech_refs_root()), subject, trial)
    names = [n for n in marker_bodies(tuple(raw.marker_names)) if n not in NOT_FITTED]
    start, end = clip_window(raw, names, skip, duration)
    rate = raw.marker_rate
    f0, f1 = round((start - PAD_S) * rate), round((end + PAD_S) * rate)
    tracks = _track(raw, names, f0, f1, lowpass_hz)
    tracks |= _track(
        raw,
        [n for n in NOT_FITTED if n in raw.marker_names],
        f0,
        f1,
        lowpass_hz,
        strict=False,
    )
    fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)[f0 : f1 + 1]
    stance = tc.clean_runs(fz > kw.CONTACT_N, max(1, round(rt.MIN_PHASE_S * rate)))
    hip = functional_hip_centres(raw, start - PAD_S, asis_hip_ratio)
    return Prepared(raw, start, end, f0, tracks, stance, hip)


def subject_model(
    subject: int, out_dir: Path, body: str = BODY, **kw_args: Any
) -> tuple[str, Any, dict[str, Any]]:
    """Registered name of the subject body (record cached in *out_dir*), the body and its inputs.

    Scaled from trial :data:`BODY_TRIAL`: leg length from the hip centres and the
    lateral epicondyle and malleolus markers over the calibration frames
    (:func:`lateral_leg_ratio`), pelvis by the ASIS width, the plate mass and the
    reported length.
    """
    from myosuite.core.fullbody_v2 import subject_bodies as sb  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        resolve_model,
    )  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    wf = vdz_workflow()
    root = kw.dataset_root(biomech_refs_root())
    record = Path(out_dir) / f"s{subject}_{body}.json"
    inputs_path = Path(out_dir) / f"s{subject}_{body}.inputs.json"
    cfg = wf.base_config(body)
    mass, height = kw.subject_mass_height(root, subject)
    if record.is_file() and inputs_path.is_file():
        sbody = sb.load_record(record)
        inputs = json.loads(inputs_path.read_text())
    else:
        base = compiled_body(resolve_model("myofullbody_v2", cfg))
        ratio, leg_ratio = wf.asis_hip_ratio(base), lateral_leg_ratio(base)
        p = prepare(subject, BODY_TRIAL, asis_hip_ratio=ratio, **kw_args)
        mids = single_support_mids(p.stance)
        legs, widths = [], []
        for k in np.concatenate([mids["L"][:CAL_PER_LEG], mids["R"][:CAL_PER_LEG]]):
            f = {n: v[k] for n, v in p.tracks.items()}
            h = p.hip.at(f)
            legs.append(np.mean([np.linalg.norm(h[f"HJC_{s}"] - f[f"{s}LEK"]) + np.linalg.norm(f[f"{s}LEK"] - f[f"{s}LM"])
                                 for s in "LR"]))  # fmt: skip
            widths.append(np.linalg.norm(f["LASIS"] - f["RASIS"]))
        lengths = {
            "leg": float(np.median(legs)) * leg_ratio,
            "pelvis_width": float(np.median(widths)) / ratio,
        }
        data = sb.SubjectData(subject=f"s{subject}", dataset="koelewijn2019", height=height, mass=mass,
                              segment_lengths=lengths,
                              sources=(str(kw.trial_path(root, subject, BODY_TRIAL)),))  # fmt: skip
        sbody = sb.subject_body(data, cfg)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        sb.write_record(sbody, record)
        inputs = {"mass_kg": mass, "height_m": height, "lengths_m": lengths, "model_asis_hip_ratio": ratio,
                  "model_lateral_leg_ratio": leg_ratio, "leg_marker_m_spread": float(np.std(legs)),
                  "hip_centres": p.hip.info, "window_s": [p.start, p.end]}  # fmt: skip
        inputs_path.write_text(json.dumps(inputs, indent=1))
    name = resolve_model("myofullbody_v2", sbody.config(cfg))
    return name, sbody, inputs | {"record": str(record)}


def fit_details(
    subject: int, trial: int, out_dir: Path, *, body: str = BODY, skip: float = 180.0,
    duration: float = 10.0, lowpass_hz: float | None = 6.0,
) -> Any:  # fmt: skip
    """Fit one trial; returns van der Zee's ``TrialFit`` (markers in the clip frame)."""
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import (  # noqa: PLC0415
        LandmarkIK,
        RefitConfig,
        file_sha256,
    )
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        ModelInfo, compiled_body, kinematic_fingerprint, model_cfg, model_version,
    )  # fmt: skip
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    wf = vdz_workflow()
    rt = _module(
        "retarget_opensim_ik", _ROOT / "scripts" / "mimic" / "retarget_opensim_ik.py"
    )
    refs = biomech_refs_root()
    root = kw.dataset_root(refs)
    name, sbody, inputs = subject_model(
        subject, out_dir, body, skip=skip, duration=duration, lowpass_hz=lowpass_hz
    )
    m = compiled_body(name)
    p = prepare(subject, trial, skip=skip, duration=duration, lowpass_hz=lowpass_hz,
                asis_hip_ratio=float(inputs["model_asis_hip_ratio"]))  # fmt: skip
    raw, rate = p.raw, p.raw.marker_rate
    mids = single_support_mids(p.stance)
    cal, cal_info = calibrate_walking(m, p.tracks, mids, p.hip)
    speed = kw.belt_speed(raw)
    nominal = kw.TRIALS[trial][0]
    names = [lm.source for lm in cal.lmap.landmarks]
    tracks = {n: p.tracks[n] for n in names}
    joints = wf.midfoot_joints(m)
    priors = None
    if joints:
        tables = [wf.arch_table(m, side) for side in "lr"]
        frames = p.frame0 + np.arange(len(p.stance))
        tf = np.arange(len(raw.force)) / raw.force_rate
        fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)
        load = np.stack([np.interp(frames / rate, tf, fz[:, k]) for k in range(2)], 1)
        cop = cop_ahead_of_ankle(m, raw, frames / rate)
        order = [j for j, _, _ in cal.lmap.posture]
        priors = np.tile([v for _, v, _ in cal.lmap.posture], (len(frames), 1))
        theta = wf.arch_angles(tables, load, cop, np.zeros((len(frames), 2)))
        priors[:, [order.index(j) for j in joints]] = theta
    ik_first = mik.fit_markers(m, cal.lmap, {n: v[:1] for n, v in tracks.items()}, cal.qpos,
                               RefitConfig(max_iters=300, step_tol=1e-9),
                               None if priors is None else priors[:1])  # fmt: skip
    fit = mik.fit_markers(m, cal.lmap, tracks, ik_first.qpos[0], posture=priors)
    a = round(p.start * rate) - p.frame0
    b = round(p.end * rate) - p.frame0
    start, end = (p.frame0 + a) / rate, (p.frame0 + b) / rate
    qpos = fit.qpos[a : b + 1].copy()
    err = dataclasses.replace(
        fit,
        qpos=qpos,
        error_m=fit.error_m[a : b + 1],
        iterations=fit.iterations[a : b + 1],
    )
    dt = 1.0 / rate
    t = np.arange(len(qpos)) * dt
    r = ModelInfo(m).root_qadr
    lab_speed = float((qpos[-1, r] - qpos[0, r]) / (t[-1] - t[0]))
    qpos[:, r] += speed * t
    stance = p.stance[a : b + 1]
    toe_adr, arch_adr = (
        [m.jnt_qposadr[m.joint(j).id] for j in js]
        for js in (("mtp_angle_l", "mtp_angle_r"), joints)
    )
    source = qpos
    # toe placement and arch set each other, as in van der Zee's fit
    for _ in range(wf.ARCH_ITERS if joints else 1):
        qpos = source.copy()
        floor = wf.belt_floor(m, tc.rest_toes(m, qpos, None)[0], stance)
        qpos[:, r + 2] -= floor
        qpos, toes = tc.rest_toes(m, qpos, 0.0)
        if joints:
            source[:, arch_adr] = wf.arch_angles(
                tables, load[a : b + 1], cop[a : b + 1], qpos[:, toe_adr]
            )
    events = vdz.belt_events(raw, STANCE_LOWPASS_HZ)
    ev = {
        k: [round(float(v - start), 4) for v in e if start - 1e-9 <= v <= end + 1e-9]
        for k, e in events.items()
    }
    src = kw.trial_path(root, subject, trial)
    clip_tracks = {n: v[a : b + 1] + np.outer(speed * t, [1.0, 0.0, 0.0]) - [0.0, 0.0, floor]
                   for n, v in p.tracks.items()}  # fmt: skip
    if joints:
        # the arch moved after the IK: the marker error of the final clip
        lik = LandmarkIK(m, cal.lmap)
        pos = np.stack([clip_tracks[n] for n in names], 1)
        e = [np.linalg.norm(lik.landmarks(q) - x, axis=1) for q, x in zip(qpos, pos, strict=True)]  # fmt: skip
        err = dataclasses.replace(err, qpos=qpos, error_m=np.stack(e))
    toe_err = toe_marker_error(m, qpos, cal_info["toe_offsets"], clip_tracks)
    meta: dict[str, Any] = {
        "source": "dflow_markers",
        "dataset": "koelewijn2019",
        "licence": "CC BY 4.0 (Koelewijn, Heinrich & van den Bogert 2019, doi:10.5281/zenodo.1973799)",
        "source_file": str(src.relative_to(refs)),
        "source_sha256": file_sha256(src),
        "trial": f"T{trial}",
        "subject": f"s{subject}",
        "speed_nominal_mps": nominal,
        "grade_pct": kw.TRIALS[trial][1],
        "belt_speed_mps": speed,
        "belt_speed_nominal_mps": nominal,
        "floor_height_m": floor,
        "floor": "lab height of the belt under the fitted feet (median lowest contact point "
        "over 20-80 % of each belt stance), subtracted from the root",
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
        "gait_event_source": f"plate vertical force > {kw.CONTACT_N} N after a {STANCE_LOWPASS_HZ} Hz "
        f"low-pass, runs under {rt.MIN_PHASE_S} s merged",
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
            "calibration": "walking single-support frames (no standing trial)",
            "mtp": "no marker fitted: held at 0 in the IK, dorsiflexed only as far as "
            "keeps the toes out of the belt (residuals.toes)",
            "arms": "no markers: held at qpos0 by priors",
            "lab_to_model": kw.LAB_TO_MODEL.tolist(),
        },
        "residuals": {
            "marker_error": err.summary(),
            "calibration_error_mm": {k: v * 1e3 for k, v in cal.static_error_m.items()},
            "calibration": cal_info,
            "hip_centres": p.hip.info,
            "ik_iterations_max": int(err.iterations.max()),
            "toes": toes,
            "toe_marker_error_mm": toe_err,
            "lab_root_drift_mps": lab_speed,
            "root_speed_mps_fitted": float(
                np.linalg.norm(qpos[-1, r : r + 2] - qpos[0, r : r + 2])
                / (t[-1] - t[0])
            ),
            **tc.contact_kinematics(m, qpos, stance, dt),
        },
        "quality_flags": [],
    }
    return wf.TrialFit(
        m,
        qpos,
        meta,
        stance,
        cal,
        clip_tracks,
        {k: v.tolist() for k, v in p.hip.centres.items()},
    )


def toe_marker_error(m: mujoco.MjModel, qpos: np.ndarray, offsets: dict[str, tuple[float, ...]],
                     tracks: dict[str, np.ndarray]) -> dict[str, Any]:  # fmt: skip
    """Distance of the unfitted toe markers from their calibrated points on the clip's toes [mm]."""
    d = mujoco.MjData(m)
    out = {}
    for n, off in offsets.items():
        b = m.body(f"toes_{n[0].lower()}").id
        e = np.empty(len(qpos))
        for k, q in enumerate(qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            e[k] = np.linalg.norm(
                d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(off) - tracks[n][k]
            )
        out[n] = {
            "rms_mm": float(1e3 * np.sqrt(np.nanmean(e**2))),
            "p95_mm": float(1e3 * np.nanpercentile(e, 95)),
        }
    return out


EARLY_SS = (15.0, 25.0)
LATE_SS = (35.0, 50.0)
ID_LOWPASS_HZ = 6.0


def belt_kinetics(fit: Any, raw: Any, side: str, mass: float) -> dict[str, Any]:
    """Plate values over the clip's own cycles of one leg.

    ``ffwd_bw_15_25`` per stride (fore-aft force, 15 Hz low-pass) and the same less
    the trial's fore-aft bias in proportion to the vertical force
    (``ffwd_bw_15_25_bias_removed``, :func:`fore_aft_bias`); ``cop_ahead_lm_m_*``
    (centre of pressure ahead of the lateral-malleolus marker in single support).
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    meta = fit.meta
    bw = mass * cc.GRAVITY
    leg = "right" if side == "r" else "left"
    k = kw.BELT_SIDES.index(leg)
    t0 = float(meta["header_time_frame0_s"])
    cycles = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"]) + t0
    tf = np.arange(len(raw.force)) / raw.force_rate
    f = jk.lowpass(raw.force[:, k], raw.force_rate, STANCE_LOWPASS_HZ)
    fz_all = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)
    c = fore_aft_bias(raw)
    ss = (fz_all[:, k] > kw.CONTACT_N) & (fz_all[:, 1 - k] <= kw.CONTACT_N)
    lm = raw.marker(f"{side.upper()}LM")[:, 0]
    copx = np.where(ss, raw.cop[:, k, 0] - lm, np.nan)
    return {
        "ffwd_bw_15_25": cc.window_mean(
            cc.phase_curves(f[:, 0] / bw, tf, cycles), *EARLY_SS
        ),
        "ffwd_bw_15_25_bias_removed": cc.window_mean(
            cc.phase_curves((f[:, 0] - c * f[:, 2]) / bw, tf, cycles), *EARLY_SS
        ),
        "cop_ahead_lm_m_15_25": cc.window_mean(
            cc.phase_curves(copx, tf, cycles), *EARLY_SS
        ),
        "cop_ahead_lm_m_35_50": cc.window_mean(
            cc.phase_curves(copx, tf, cycles), *LATE_SS
        ),
    }


def fore_aft_bias(raw: Any) -> float:
    """Whole-trial mean fore-aft over mean vertical plate force (both plates)."""
    tot = raw.force.sum(axis=1)
    return float(tot[:, 0].mean() / tot[:, 2].mean())


def belt_wrenches(fit: Any, raw: Any) -> dict[str, np.ndarray]:
    """Each plate's force at its centre of pressure on its calcaneus, clip frame (van der Zee's ``belt_inverse_dynamics``)."""
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    meta = fit.meta
    rate = float(meta["frequency"])
    t = np.arange(len(fit.qpos)) / rate
    tf = np.arange(len(raw.force)) / raw.force_rate - float(
        meta["header_time_frame0_s"]
    )
    out = {}
    for k, side in enumerate("lr"):
        f = np.stack([np.interp(t, tf, raw.force[:, k, i]) for i in range(3)], 1)
        c = np.stack(
            [np.interp(t, tf, np.nan_to_num(raw.cop[:, k, i])) for i in range(3)], 1
        )
        c[:, 0] += float(meta["belt_speed_mps"]) * t
        c[:, 2] -= float(meta["floor_height_m"])
        load = f[:, 2] > kw.CONTACT_N
        f[~load] = 0.0
        out[f"calcn_{side}"] = jk.lowpass(
            np.concatenate([f, np.cross(c, f)], 1), rate, ID_LOWPASS_HZ
        )
    return out


ID_JOINTS = ("hip_flexion", "knee_angle", "ankle_angle")


def authors_moments(subject: int, trial: int) -> np.ndarray:
    """The authors' mean-cycle hip, knee and ankle moments (``KinData``) ``(100, 3)`` [N m/kg].

    ``KinData`` holds one symmetric leg: its second three columns are the first three
    delayed by half a cycle. Moments are in N m with hip extension positive; they are
    returned per plate mass with hip flexion positive, the model's convention.
    """
    from scipy.io import loadmat  # noqa: PLC0415

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    root = kw.dataset_root(biomech_refs_root())
    k = loadmat(
        root / kw.ARCHIVES / "KinData.mat", squeeze_me=True, struct_as_record=False
    )["KinData"]
    tr = getattr(
        getattr(k, f"Subject{kw.SUBJECTS.index(subject) + 1}"), f"Trial{trial}"
    )
    mo = np.asarray(tr.moments, float)[:, :3] / kw.subject_mass_height(root, subject)[0]
    return mo * np.array([-1.0, 1.0, 1.0])


def inverse_dynamics(fit: Any, raw: Any, subject: int, trial: int) -> dict[str, Any]:
    """Whole-body inverse dynamics with the measured plate wrenches; joint moments per leg.

    Returns the free-joint residual force (RMS, body weights; fore-aft, lateral,
    vertical) and, per side and joint, the mean cycle (N m/kg, + flexion /
    dorsiflexion), its 35-50 % window, and its correlation and RMS difference with the
    authors' mean cycle of the trial (``KinData``, Winter's 2-D method).
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    m, q, meta = fit.model, fit.qpos, fit.meta
    dt = 1.0 / float(meta["frequency"])
    t = np.arange(len(q)) * dt
    mass = float(m.body_mass.sum())
    tau = jk.kinematic_inverse_dynamics(
        m, q, cc.finite_difference_velocity(m, q, dt), dt, belt_wrenches(fit, raw)
    )
    out: dict[str, Any] = {
        "residual_force_bw_rms": np.sqrt(
            (tau[:, :3] ** 2).mean(0) / (mass * cc.GRAVITY) ** 2
        ).tolist(),
        "residual_force_bw_mean": (tau[:, :3].mean(0) / (mass * cc.GRAVITY)).tolist(),
    }
    cpl = JointCouplings.from_model(m)
    try:
        ref = authors_moments(subject, trial)
    except (FileNotFoundError, AttributeError):
        ref = None
    for side in "rl":
        leg = "right" if side == "r" else "left"
        cyc = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"])
        rec = {}
        for j, coord in enumerate(ID_JOINTS):
            mo = cc.coordinate_moment(m, cpl, q, tau, f"{coord}_{side}") / mass
            curve = np.nanmean(cc.phase_curves(mo, t, cyc), 0)
            rec[coord] = {
                "curve": curve.tolist(),
                "moment_35_50": float(np.nanmean(curve[35:51])),
            }
        if ref is not None:
            x = np.linspace(0, 100, 100)
            for j, coord in enumerate(ID_JOINTS):
                c = np.asarray(rec[coord]["curve"])
                a = np.interp(np.arange(len(c)), x, ref[:, j])
                rec[coord]["authors_r"] = float(np.corrcoef(c, a)[0, 1])
                rec[coord]["authors_rmsd"] = float(np.sqrt(np.mean((c - a) ** 2)))
                rec[coord]["authors_35_50"] = float(np.mean(a[35:51]))
        out[side] = rec
    return out


def marker_bounded_slip(fit: Any) -> dict[str, float]:
    """Slip of the clip's lowest foot points carried rigidly by the foot markers alone (HEE, MT5, LM).

    The van der Zee clip-kinetics test's bound, with this marker set's foot cluster.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    m, q, stance = fit.model, fit.qpos, fit.stance
    dt = 1.0 / float(fit.meta["frequency"])
    coll = m.geom_contype.astype(bool) | m.geom_conaffinity.astype(bool)
    geoms = [[g for g in np.flatnonzero(coll) if m.body(int(m.geom_bodyid[g])).name in side]
             for side in tc.foot_bodies(m)]  # fmt: skip
    d = mujoco.MjData(m)
    low = np.empty((len(q), 2, 3))
    for t, row in enumerate(q):
        d.qpos[:] = row
        mujoco.mj_kinematics(m, d)
        for s, side in enumerate(geoms):
            pts = [
                d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ tc.lowest_point(m, d, g)
                for g in side
            ]
            low[t, s] = pts[int(np.argmin([p[2] for p in pts]))]
    disp = np.empty((len(q) - 1, 2, 3))
    for s, S in enumerate("LR"):
        mk = fit.markers
        cluster = np.stack([mk[f"{S}HEE"], mk[f"{S}MT5"], mk[f"{S}LM"]], 1)
        rot, tr, _ = mik.cluster_poses(cluster[0], cluster)
        local = np.einsum("tji,tj->ti", rot[:-1], low[:-1, s] - tr[:-1])
        disp[:, s] = np.einsum("tij,tj->ti", rot[1:], local) + tr[1:] - low[:-1, s]
    vel = disp[..., :2] / dt
    slip = np.linalg.norm(vel, axis=-1)
    both = stance[:-1] & stance[1:]
    mid = tc.stance_part(stance, 0.2, 0.8)[:-1]
    return {
        "stance_slip_mps_median": float(np.median(slip[both])),
        "midstance_slip_mps_median": float(np.median(slip[both & mid])),
        "stance_slip_fwd_mps_mean": float(
            np.mean((vel @ tc.walk_direction(m, q))[both])
        ),
    }


def floor_measures(fit: Any) -> dict[str, Any]:
    """Van der Zee's floor-test measures: midstance median and mid-swing minimum of each
    foot's lowest point [mm], the mid-swing minimum of the part the foot markers place
    (all but the toes) [mm], stance peak MTP dorsiflexion [deg]."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    m, q, stance = fit.model, fit.qpos, fit.stance
    h = tc.foot_contacts(m, q)[0]
    foot = tc.foot_contacts(m, q, tuple(b[:-1] for b in tc.foot_bodies(m)))[0]

    def part(mask: np.ndarray, lo: float, hi: float) -> np.ndarray:
        out = np.zeros_like(mask)
        for s in range(mask.shape[1]):
            v = np.r_[False, mask[:, s], False].astype(int)
            for a, b in zip(
                np.flatnonzero(np.diff(v) == 1),
                np.flatnonzero(np.diff(v) == -1),
                strict=True,
            ):
                if a > 0 and b < len(mask):
                    out[a + int(lo * (b - a)) : a + int(hi * (b - a)), s] = True
        return out

    mid, swing = part(stance, 0.2, 0.8), part(~stance, 0.2, 0.8)
    mtp = []
    for s, side in enumerate("lr"):
        adr = m.jnt_qposadr[m.joint(f"mtp_angle_{side}").id]
        mtp.append(float(np.degrees(-q[stance[:, s], adr]).max()))
    return {
        "midstance_median_mm": [
            float(1e3 * np.median(h[mid[:, s], s])) for s in range(2)
        ],
        "midswing_min_mm": [float(1e3 * h[swing[:, s], s].min()) for s in range(2)],
        "midswing_marker_foot_min_mm": [
            float(1e3 * foot[swing[:, s], s].min()) for s in range(2)
        ],
        "stance_mtp_peak_deg": mtp,
    }


def trial_report(fit: Any, subject: int, trial: int) -> dict[str, Any]:
    """The clip-quality measures of a fit (van der Zee's checks with this marker set)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import koelewijn2019 as kw  # noqa: PLC0415

    wf = vdz_workflow()
    root = kw.dataset_root(biomech_refs_root())
    raw = kw.raw_trial(root, subject, trial)
    mass, _ = kw.subject_mass_height(root, subject)
    meta = fit.meta
    a, b = (
        round(meta["header_time_frame0_s"] * raw.marker_rate),
        round(meta["header_time_end_s"] * raw.marker_rate),
    )
    check = kw.check_trial(
        raw,
        mass,
        (meta["header_time_frame0_s"] - PAD_S, meta["header_time_end_s"] + PAD_S),
        markers=tuple(meta["mapping"]["markers"]),
    )
    rep: dict[str, Any] = {
        "subject": f"s{subject}", "trial": trial, "speed_nominal_mps": meta["speed_nominal_mps"],
        "belt_speed_mps": meta["belt_speed_mps"], "clip_speed_mps": meta["residuals"]["root_speed_mps_fitted"],
        "window_s": [meta["header_time_frame0_s"], meta["header_time_end_s"]],
        "marker_error": meta["residuals"]["marker_error"],
        "calibration_error_mm": meta["residuals"]["calibration_error_mm"],
        "toe_marker_error_mm": meta["residuals"]["toe_marker_error_mm"],
        "segment_factors": meta["subject_body"]["segment_factors"],
        "contact": {k: meta["residuals"][k] for k in ("penetration_mm", "stance_float_mm_median", "midstance_float_mm_median",
                                                      "stance_slip_mps_median", "midstance_slip_mps_median", "stance_slip_fwd_mps_mean")},
        "marker_slip": marker_bounded_slip(fit),
        "floor": floor_measures(fit),
        "trial_check": {"usable": check.usable, "reasons": list(check.reasons), **check.measures},
        "fore_aft_bias": fore_aft_bias(raw),
        "frames": [a, b],
    }  # fmt: skip
    for s in "rl":
        rep[f"clip_{s}"] = wf.clip_kinetics(fit.model, fit.qpos, meta, fit.stance, s)
        rep[f"belt_{s}"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                            for k, v in belt_kinetics(fit, raw, s, mass).items()}  # fmt: skip
    rep["inverse_dynamics"] = inverse_dynamics(fit, raw, subject, trial)
    return rep


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    from myosuite.biomechanics.retarget import save_refit  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--trial", type=int, default=1)
    p.add_argument("--body", default=BODY)
    p.add_argument("--skip", type=float, default=180.0)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--lowpass-hz", type=float, default=6.0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--report", action="store_true", help="also write <clip>.report.json"
    )
    args = p.parse_args(argv)
    fit = fit_details(args.subject, args.trial, args.out_dir, body=args.body, skip=args.skip,
                      duration=args.duration, lowpass_hz=args.lowpass_hz)  # fmt: skip
    out = args.out_dir / f"s{args.subject}_T{args.trial}.npz"
    save_refit(out, fit.model, fit.qpos, fit.meta["frequency"], fit.meta)
    np.save(out.with_suffix(".stance.npy"), fit.stance)
    if args.report:
        rep = trial_report(fit, args.subject, args.trial)
        out.with_suffix(".report.json").write_text(
            json.dumps(rep, indent=1, default=float)
        )
    print(json.dumps({"out": str(out), **fit.meta["residuals"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
