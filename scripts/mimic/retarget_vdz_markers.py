# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit tracking clips to the van der Zee et al. 2022 marker trials (trunk and arms measured).

    python scripts/mimic/retarget_vdz_markers.py --subject 3 --trial 21 --out-dir <dir> [--report]

Per subject, hip centres come from the thigh clusters' motion about the pelvis over
the preferred-walking trials (:func:`subject_hip_centres`, SCoRE). The body is scaled
to the standing trial with
:func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` on the
default ``myofullbody_v2`` body, strength scaled with mass:
- the leg from those hip centres to the epicondyle and malleolus marker midpoints,
  compared with the model's leg between the same landmarks;
- the pelvis by the ASIS markers' width;
- mass and height from the dataset.

The standing pose (:func:`calibrate`) fits the pelvis to the hip centres and the ASIS
markers at their soft-tissue depth, the legs to their bony landmarks (model positions
from the bone meshes), the trunk and arms to the markers' directions, and the feet
flat on a common floor whose height the leg chain sets (the calcaneus and
fifth-metatarsal markers place the feet only horizontally). Every marker is then placed
where it was in that pose (:func:`~myosuite.biomechanics.marker_ik.calibrate_markers`).

The walking trial's markers (gaps up to :data:`MAX_GAP_S` filled, low-passed at
``--lowpass-hz``) are fitted frame by frame on the free root and every independent
joint (trunk on all three axes, shoulders and elbows), the pelvis and acromion
markers weighted :data:`MARKER_WEIGHTS`. The MTP joint carries no marker: it is held
at zero by the fit, then set to a measured hallux curve from toe-off through the
loading response (:func:`swing_toe_angles`). On a body with the midfoot joint
(``enable_midfoot``) the fifth-metatarsal marker sits on the forefoot, but the two foot
markers do not set the arch: its angle is prescribed (:data:`ARCH_WEIGHT`) at the
quasi-static equilibrium of the model's arch under the trial's measured belt force on
that foot and the clip's toe angle (:func:`arch_angles`), and in the standing
calibration under half the body weight (:func:`standing_arch`). The belt speed, measured from the flat
stance feet's markers, times time is added along the walking direction, and stance
and gait events of both legs come from the belts' vertical force. The clip is lowered by the belt's height
under the midstance feet (:func:`belt_floor`), and the MTP is then dorsiflexed only as
far as keeps the toes out of the belt
(:func:`~myosuite.core.trajectory_contacts.rest_toes`), as in the OpenSim clips. The root is
not refitted to the contacts unless ``--contact-fit``; its correction is then reported
against the marker error.

The markers belong to the subject's body, so they are fitted on the subject body; the
clip is then put on the unscaled default body (:func:`on_default_body`), the body the
training clips are for, as the Camargo clips are: the subject's joint angles and timing
are kept and the root translation is refitted to the stance feet
(:func:`~myosuite.core.trajectory_contacts.fit_root_and_toes`), so the stride and the
walking speed follow the default body's leg length. ``--subject-scaled`` keeps the clip
on the subject body.

The clip covers whole right-leg gait cycles of ``--duration`` seconds starting at the
first right heel strike after ``--skip`` seconds, at the marker rate (120 Hz). It is
written with :func:`~myosuite.biomechanics.retarget.save_refit`, with its subject-body
and hip-centre records next to it, and with ``--report`` a JSON of the checks
(:func:`trial_report`: belt kinetics and inverse dynamics with the measured forces,
used only to judge the clip, and marker fidelity). Nothing here is committed: clips
and records hold data derived from the dataset.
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
"""Default body: the default ``myofullbody_v2``, the body the training clips are for."""
MAX_GAP_S = 0.1
"""Longest marker gap filled by interpolation [s]."""
STANCE_LOWPASS_HZ = 15.0
"""Low-pass of the belts' vertical force before the stance threshold."""
PAD_S = 1.0
"""Marker data fitted (and filtered) beyond each end of the clip [s]."""
MARKER_WEIGHTS = {"SACR": 5.0, "LASI": 5.0, "RASI": 5.0, "LAC": 5.0, "RAC": 5.0}
"""Fit weights of the pelvis and acromion markers (others 1), the only markers of the
root and the trunk. Chosen by marker fidelity, the same for every subject: at weight 1
the fitted pelvis's early-stance fore-aft acceleration missed its markers' by up to
0.056 g and p4's fitted acromion missed its markers' by 0.05 g (the arm markers moved
the trunk); at 5 both stay within 0.004 g on p3, p4, p7 and p8."""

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


PELVIS_CLUSTER = ("LASI", "RASI", "SACR")
"""Pelvis markers, a rigid cluster on bone."""
THIGH_CLUSTER = ("TH1", "TH2", "TH3", "LEP", "MEP")
"""Thigh markers of the functional hip centre (side prefix ``L``/``R``)."""
KNEE_PATH_TILT_BIAS_DEG = -13.7
"""Mean of (true minus estimated) ``tilt_deg`` when the hip centres come from the knee's
path (:func:`~myosuite.biomechanics.marker_ik.circle_joint_centre`): the estimated
pelvis is this much too posterior. Fitted on 24 adults walking at 1.2 and 1.6 m/s whose
four pelvic markers give the tilt directly (Schreiber & Moissenet 2019, Sci Data 6:111);
-13.7 deg in 23 others too."""
KNEE_PATH_TILT_SD_DEG = 7.5
"""RMS error left after removing that mean, same 24 adults (6.2 deg in the 23 others)."""
HJC_MIN_FRAMES = 1200
"""Fewest complete frames of a trial used for the functional hip centres."""


def model_landmarks(
    m: mujoco.MjModel, qpos: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """World positions of the model's ASIS, mid-PSIS (``SACR``) landmarks and hip centres (``HJC_L``/``HJC_R``)."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0 if qpos is None else qpos
    mujoco.mj_kinematics(m, d)
    pb = m.body("pelvis").id
    out = {
        k: d.xpos[pb] + d.xmat[pb].reshape(3, 3) @ v
        for k, v in vdz.anatomical_offsets(m, PELVIS_CLUSTER).items()
    }
    for s in "LR":
        out[f"HJC_{s}"] = d.xpos[m.body(f"femur_{s.lower()}").id].copy()
    return out


def asis_hip_ratio(m: mujoco.MjModel) -> float:
    """The model's ASIS width over its hip-centre width (scale-free)."""
    w = model_landmarks(m)
    return float(
        np.linalg.norm(w["LASI"] - w["RASI"]) / np.linalg.norm(w["HJC_L"] - w["HJC_R"])
    )


def hip_prior(
    static: dict[str, np.ndarray], asis_hip_ratio: float
) -> dict[str, np.ndarray]:
    """Prior hip centres: Harrington's in the sagittal plane, the model's hip width about the ASIS midpoint.

    The mediolateral component is the one walking leaves undetermined; there each
    centre lies half of ``ASIS width / asis_hip_ratio`` from the ASIS midpoint along
    the ASIS line, consistent with the pelvis scaled by the ASIS width.
    """
    jc = joint_centres(static)
    mid = 0.5 * (static["LASI"] + static["RASI"])
    y = static["LASI"] - static["RASI"]
    half = 0.5 * np.linalg.norm(y) / asis_hip_ratio
    y = y / np.linalg.norm(y)
    out = {}
    for s, sg in (("L", 1.0), ("R", -1.0)):
        h = jc[f"HJC_{s}"]
        out[f"HJC_{s}"] = h - ((h - mid) @ y) * y + sg * half * y
    return out


def functional_hip_centres(
    root: Path,
    subject: int,
    static: dict[str, np.ndarray],
    trials: list[int],
    asis_hip_ratio: float,
) -> dict[str, Any]:
    """Functional hip centres from the thigh clusters' motion about the pelvis (SCoRE).

    For each usable walking trial (:func:`~myosuite.integrations.vanderzee2022.check_trial`,
    label repairs applied), the pelvis markers and each thigh cluster (three cluster
    markers and the two epicondyles) are posed rigidly against the standing trial
    (:func:`~myosuite.biomechanics.marker_ik.cluster_poses`, markers low-passed at
    6 Hz), and the point fixed in both is found
    (:func:`~myosuite.biomechanics.marker_ik.functional_joint_centre`) with Harrington's
    :func:`hip_prior` kept along directions walking leaves undetermined (the
    mediolateral one). Centres are in the standing trial's world frame.

    Returns:
        ``trials`` (per trial: centres, SCoRE residual, normalised singular values,
        weak axis), ``HJC_L``/``HJC_R`` (mean over trials), ``sd_mm`` (per side and
        axis, across trials), ``regression`` (Harrington's centres), ``knee_path``
        (centres of the epicondyle midpoints' sagittal circles about the hips, mean over
        trials: an estimate without the thigh cluster, for :func:`pelvis_report`).
    """
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    prior = hip_prior(static, asis_hip_ratio)
    regression = joint_centres(static)
    ref_p = np.stack([static[n] for n in PELVIS_CLUSTER])
    asis_line = static["LASI"] - static["RASI"]
    per: dict[str, Any] = {}
    knee_path: dict[str, list[np.ndarray]] = {"HJC_L": [], "HJC_R": []}
    for tr in trials:
        check = vdz.check_trial(root, subject, tr, MAX_GAP_S)
        if not check.usable:
            continue
        raw = vdz.relabel(vdz.raw_trial(root, subject, tr), check.relabel)
        rec: dict[str, Any] = {}
        path: dict[str, np.ndarray] = {}
        for s in "LR":
            names = [*PELVIS_CLUSTER, *(f"{s}{n}" for n in THIGH_CLUSTER)]
            names = [n for n in names if n in raw.marker_names and n in static]
            pos, missing = mik.fill_gaps(
                raw.markers[:, [raw.marker_names.index(n) for n in names]],
                round(MAX_GAP_S * raw.marker_rate),
            )
            ok = ~missing.any(axis=(1, 2))
            if ok.sum() < HJC_MIN_FRAMES:
                continue
            pos = jk.lowpass(
                np.where(ok[:, None, None], pos, 0.0), raw.marker_rate, 6.0
            )
            pos = pos[ok][round(raw.marker_rate) : -round(raw.marker_rate)]
            rp, tp, _ = mik.cluster_poses(ref_p, pos[:, :3])
            rd, td, _ = mik.cluster_poses(
                np.stack([static[n] for n in names[3:]]), pos[:, 3:]
            )
            fit = mik.functional_joint_centre((rp, tp), (rd, td), prior[f"HJC_{s}"])
            rec[f"HJC_{s}"] = fit.proximal.tolist()
            rec[f"rms_mm_{s}"] = 1e3 * fit.rms_m
            rec[f"singular_values_{s}"] = fit.singular_values.tolist()
            rec[f"weak_axis_{s}"] = fit.weak_axis.tolist()
            knee = pos[:, [names.index(f"{s}LEP"), names.index(f"{s}MEP")]].mean(1)
            path[f"HJC_{s}"] = mik.circle_joint_centre(
                (rp, tp), knee, prior[f"HJC_{s}"], asis_line
            )
        if len(rec) == 8:
            per[str(tr)] = rec
            for k, c in path.items():
                knee_path[k].append(c)
    if not per:
        raise ValueError(f"p{subject}: no trial gives functional hip centres")
    out: dict[str, Any] = {
        "trials": per,
        "regression": {k: regression[k].tolist() for k in ("HJC_L", "HJC_R")},
        "knee_path": {k: np.mean(c, 0).tolist() for k, c in knee_path.items()},
    }
    for s in "LR":
        x = np.array([r[f"HJC_{s}"] for r in per.values()])
        out[f"HJC_{s}"] = x.mean(0).tolist()
        out[f"sd_mm_{s}"] = (1e3 * x.std(0, ddof=1)).tolist() if len(x) > 1 else None
    return out


def subject_hip_centres(
    subject: int, out_dir: Path, body: str = BODY
) -> dict[str, Any]:
    """:func:`functional_hip_centres` over the subject's preferred-walking trials (cached in *out_dir*)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    path = Path(out_dir) / f"p{subject}_hip_centres.json"
    if path.is_file():
        record = json.loads(path.read_text())
        if "knee_path" not in record:
            raise ValueError(
                f"{path} has no 'knee_path' (written before the pelvic tilt's uncertainty "
                "used it). Delete this file and run the fit again: the record is made "
                "from the marker trials."
            )
        return record
    root = vdz.dataset_root(biomech_refs_root())
    static = static_markers(vdz.raw_trial(root, subject, "standing"))
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )

    ratio = asis_hip_ratio(
        compiled_body(resolve_model("myofullbody_v2", base_config(body)))
    )
    out = functional_hip_centres(
        root, subject, static, vdz.preferred_walking_trials(root), ratio
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


ASIS_TISSUE_M = 0.0075
"""Soft tissue over the ASIS [m]: ultrasound means of 7.1 mm (SD 2.0, n=30; Lembeck et
al. 2005, Acta Orthop 76:517) and 7.9 mm (SD 2.4-3.5, n=72, compressed; Richolt et al.
2005, Comput Aided Surg 10(4))."""
MARKER_RADIUS_M = 0.0064
"""Marker radius [m]; assumed (12.7 mm markers), the dataset does not state it."""
ASIS_DEPTH_SD_M = 0.004
"""Uncertainty of the ASIS marker's depth above the bone [m]: the tissue SD (2.5 mm)
and an unknown marker size (3 mm)."""


def pelvic_tilt(
    m: mujoco.MjModel,
    static: dict[str, np.ndarray],
    hjc: dict[str, Any],
    depth: float = ASIS_TISSUE_M + MARKER_RADIUS_M,
) -> dict[str, float]:
    """Pitch of the model's pelvis against the markers, from the hip centres.

    Criterion: in the plane normal to the ASIS line, the direction from the ASIS
    midpoint to the hip centres' midpoint is the same for the subject (ASIS markers,
    functional centres) and the model (mesh ASIS landmarks moved *depth* along the
    pelvis's anterior axis to where the markers sit, femur origins, at ``qpos0``). The
    sacral marker only orients the marker frame in which both are expressed, so its
    placement drops out of the model's pose.

    Returns:
        ``tilt_deg`` (angle of the marker vector minus the model's, each in its own
        frame: the markers' of ASIS and sacral markers, the model's of ASIS and mid-PSIS
        landmarks, x anterior, z up; positive turns the model's frame anterior-up
        against the markers'), ``depth_deg_per_mm`` (its change per millimetre of
        *depth*), ``marker_vector_mm`` / ``model_vector_mm`` (``(anterior,
        superior)``, the model's from the moved landmarks) and ``length_mismatch_mm``
        (marker vector length minus the model's).
    """
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    w = model_landmarks(m)
    ob, rb = vdz.pelvis_frame(w["LASI"], w["RASI"], w["SACR"])
    om, rm = vdz.pelvis_frame(static["LASI"], static["RASI"], static["SACR"])
    vb = (rb.T @ (0.5 * (w["HJC_L"] + w["HJC_R"]) - ob))[[0, 2]]
    vm = (rm.T @ (0.5 * (np.asarray(hjc["HJC_L"]) + np.asarray(hjc["HJC_R"])) - om))[
        [0, 2]
    ]

    def tilt(s: float) -> float:
        vs = vb - np.array([s, 0.0])
        a = np.degrees(np.arctan2(vm[1], vm[0]) - np.arctan2(vs[1], vs[0]))
        return float((a + 180.0) % 360.0 - 180.0)

    vs = vb - np.array([depth, 0.0])
    return {
        "tilt_deg": tilt(depth),
        "depth_deg_per_mm": tilt(depth + 1e-3) - tilt(depth),
        "marker_vector_mm": (1e3 * vm).tolist(),
        "model_vector_mm": (1e3 * vs).tolist(),
        "length_mismatch_mm": float(1e3 * (np.linalg.norm(vm) - np.linalg.norm(vs))),
    }


def leg_landmark_ratio(m: mujoco.MjModel) -> float:
    """The model's joint-centre leg over its landmark leg (scale-free).

    Joint centres: femur, tibia and talus origins (the lengths
    :func:`~myosuite.core.segment_lengths.model_segment_lengths` scales by). Landmark
    leg: hip centre to the midpoint of the epicondyle landmarks to the midpoint of
    the malleolus landmarks (:func:`~myosuite.integrations.vanderzee2022.anatomical_offsets`
    at ``qpos0``), the points the markers give. Mean of sides.
    """
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    names = tuple(f"{s}{n}" for s in "LR" for n in ("LEP", "MEP", "LML", "MML"))
    off = vdz.anatomical_offsets(m, names)
    bodies = vdz.marker_bodies(names, m)

    def world(n: str) -> np.ndarray:
        b = m.body(bodies[n]).id
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ off[n]

    ratios = []
    for s in "LR":
        hip, knee, ankle = (
            d.xpos[m.body(f"{b}_{s.lower()}").id] for b in ("femur", "tibia", "talus")
        )
        kl = 0.5 * (world(f"{s}LEP") + world(f"{s}MEP"))
        al = 0.5 * (world(f"{s}LML") + world(f"{s}MML"))
        joint = np.linalg.norm(hip - knee) + np.linalg.norm(knee - ankle)
        landmark = np.linalg.norm(hip - kl) + np.linalg.norm(kl - al)
        ratios.append(joint / landmark)
    return float(np.mean(ratios))


def segment_lengths(
    markers: dict[str, np.ndarray],
    hjc: dict[str, Any] | None = None,
    asis_hip_ratio: float | None = None,
    leg_ratio: float = 1.0,
) -> dict[str, float]:
    """``leg`` (hip to knee plus knee to ankle, mean of sides) and ``pelvis_width`` [m].

    With *hjc* (functional hip centres) the leg starts there, else at Harrington's;
    it runs to the epicondyle and malleolus marker midpoints and is multiplied by
    *leg_ratio* (:func:`leg_landmark_ratio`), so it compares with the model's leg
    between joint centres. With *asis_hip_ratio* (the model's ASIS width over its hip
    width) the pelvis scales by the ASIS markers' width: ``pelvis_width`` is the hip
    width that ratio gives, not a regression's.
    """
    jc = joint_centres(markers)
    if hjc is not None:
        jc |= {k: np.asarray(hjc[k]) for k in ("HJC_L", "HJC_R")}
    leg = [
        np.linalg.norm(jc[f"HJC_{s}"] - jc[f"KJC_{s}"])
        + np.linalg.norm(jc[f"KJC_{s}"] - jc[f"AJC_{s}"])
        for s in "LR"
    ]
    width = (
        np.linalg.norm(markers["LASI"] - markers["RASI"]) / asis_hip_ratio
        if asis_hip_ratio
        else np.linalg.norm(jc["HJC_L"] - jc["HJC_R"])
    )
    return {"leg": float(np.mean(leg)) * leg_ratio, "pelvis_width": float(width)}


def subject_model(
    subject: int, out_dir: Path, body: str = BODY
) -> tuple[str, Any, dict[str, Any]]:
    """Registered model name of the subject body (record cached in *out_dir*), the body and its inputs.

    Leg length from the functional hip centres (:func:`subject_hip_centres`); pelvis
    scaled by the ASIS markers' width against the base body's.
    """
    from myosuite.core.fullbody_v2 import subject_bodies as sb  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    record = Path(out_dir) / f"p{subject}_{body}.json"
    cfg = base_config(body)
    mass, height = vdz.subject_mass_height(root, subject)
    raw = vdz.raw_trial(root, subject, "standing")
    base = compiled_body(resolve_model("myofullbody_v2", cfg))
    ratio, leg_ratio = asis_hip_ratio(base), leg_landmark_ratio(base)
    hjc = subject_hip_centres(subject, out_dir, body)
    lengths = segment_lengths(static_markers(raw), hjc, ratio, leg_ratio)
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
            "model_asis_hip_ratio": ratio,
            "model_leg_landmark_ratio": leg_ratio,
            "record": str(record),
        },
    )


PELVIS_WEIGHT = 20.0
"""Weight of the pelvis-frame targets of the standing calibration."""
SOLE_WEIGHT = 5.0
"""Weight of the sole-on-the-floor targets of the standing calibration."""
ACROMION_BODY: str | None = "torso"
"""Body the acromion markers are fitted on in walking (``None``: the scapula). The
model's scapula turns with the shoulder's elevation through its couplings, so on the
scapula the arm's fit moves the trunk's only markers."""
UPPER_CHAIN = (("AC", "HJC_MID"), ("EP", "AC"), ("WR", "EP"))
"""Upper-body markers of the standing calibration and the point each hangs from."""
FOOT_MARKERS = ("CAL", "5TH")
"""Foot markers fitted only horizontally in the standing calibration: their height
above the bone is unknown (skin, marker and possibly shoe; the dataset does not say
whether the subjects were shod)."""
FLOOR_ITERS = 30
FLOOR_TOL_M = 1e-4
"""Iterations and convergence of the standing floor height [m]."""


@dataclasses.dataclass(frozen=True)
class FlatFootPoint:
    """A foot point of the standing calibration, at its height on a flat foot.

    Attributes:
        body: Model body.
        offset: Body-frame position [m].
        rise: Height above the foot's lowest contact-geom point at ``qpos0`` (foot
            flat) [m].
        weight: Fit weight.
        marker: The marker whose horizontal position the point takes, or ``None``.
    """

    body: str
    offset: np.ndarray
    rise: float
    weight: float
    marker: str | None

    def world(self, m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
        """World position after kinematics."""
        b = m.body(self.body).id
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.offset


def flat_foot_points(
    m: mujoco.MjModel, labels: tuple[str, ...]
) -> dict[str, FlatFootPoint]:
    """Sole landmarks and foot-marker landmarks of both feet, with their flat-foot heights.

    At ``qpos0`` the foot is flat (the sole capsules' lower edges level,
    :mod:`myosuite.core.fullbody_v2.contacts`); each point's rise is its height there
    above the foot's lowest contact point.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    low = tc.foot_contacts(m, m.qpos0[None])[0][0]
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    anat = vdz.anatomical_offsets(m, labels)
    bodies = vdz.marker_bodies(labels, m)
    out = {}
    for k, side in enumerate("lr"):
        pts = [(n, r.body, mik.mesh_landmark(m, r), SOLE_WEIGHT, None)
               for n, r in vdz.sole_landmarks(side, m).items()]  # fmt: skip
        pts += [(f"{n}_FLAT", bodies[n], anat[n], 1.0, n)
                for n in (f"{side.upper()}{f}" for f in FOOT_MARKERS) if n in anat]  # fmt: skip
        for n, body, off, w, mk in pts:
            p = FlatFootPoint(body, np.asarray(off, float), 0.0, w, mk)
            rise = float(p.world(m, d)[2] - low[k])
            out[n] = dataclasses.replace(p, rise=rise)
    return out


def floor_height(m: mujoco.MjModel, qpos: np.ndarray) -> float:
    """Mean height of the two feet's lowest contact points in a pose [m]."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    return float(tc.foot_contacts(m, np.asarray(qpos)[None])[0][0].mean())


HALLUX_CURVE_DEG = (
    (0, 7.5),
    (5, 2.0),
    (10, -4.0),
    (15, -8.5),
    (20, -9.5),
    (25, -9.5),
    (30, -9.5),
    (35, -9.0),
    (40, -8.0),
    (45, -4.0),
    (50, 6.0),
    (55, 21.0),
    (58, 28.0),
    (60, 29.5),
    (62, 28.5),
    (65, 24.0),
    (70, 16.0),
    (75, 12.0),
    (80, 10.5),
    (85, 10.5),
    (90, 11.0),
    (95, 10.5),
    (100, 8.5),
)
"""Hallux dorsiflexion relative to the forefoot over the gait cycle [% cycle, deg]:
mean of 50 barefoot young women at 1.24 m/s (Lee et al. 2017, J Foot Ankle Res 10:29,
Fig. 3a, young group), read off the figure to about +-1.5 deg."""
HALLUX_TOE_OFF_PCT = 59.1
"""Stance share of that cycle [%] (Lee et al. 2017, young group)."""
HALLUX_FLAT_PCT = (15.0, 40.0)
"""Part of that cycle with the foot flat and loaded; the hallux angle there is the
model's zero (toes flat on a flat foot)."""


def swing_toe_angles(
    m: mujoco.MjModel, stance: np.ndarray, rested: np.ndarray
) -> np.ndarray:
    """``(T, 2)`` toe-hinge ``qpos`` (left, right) of the measured hallux curve, 0 elsewhere.

    The curve (:data:`HALLUX_CURVE_DEG`, less its flat-foot mean, floored at 0) is laid
    on each foot's belt events: toe-off to heel strike on its swing part, and from heel
    strike on over its loading part until it returns to flat. Swing runs cut by the clip
    take the mean length of the complete ones. Each swing starts at the toes' angle in
    the last stance frame of *rested* and reaches the curve, linearly, where the curve
    ends its fall from the toe-off peak (its first minimum after the peak).

    Args:
        m: Model with the toe hinges.
        stance: ``(T, 2)`` belt stance of the left and right foot.
        rested: ``(T, 2)`` toe-hinge ``qpos`` of the contact rule alone
            (:func:`~myosuite.core.trajectory_contacts.rest_toes`).
    """
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    pct, deg = np.array(HALLUX_CURVE_DEG, float).T
    flat = (pct >= HALLUX_FLAT_PCT[0]) & (pct <= HALLUX_FLAT_PCT[1])
    rel = np.radians(np.maximum(deg - deg[flat].mean(), 0.0))
    back = pct[pct <= HALLUX_TOE_OFF_PCT][
        np.argmax(rel[pct <= HALLUX_TOE_OFF_PCT] <= 0.0)
    ]
    peak = int(np.argmax(rel))
    join = pct[peak + int(np.argmax(np.diff(rel[peak:]) >= 0.0))]
    rel_off = np.interp(HALLUX_TOE_OFF_PCT, pct, rel)
    out = np.zeros((len(stance), 2))
    for s, (j, adr, _, _, up, _) in enumerate(tc._toe_hinges(m, tc.foot_bodies(m))):
        v = np.r_[True, stance[:, s], True].astype(int)
        off = np.flatnonzero(np.diff(v) == -1)
        on = np.flatnonzero(np.diff(v) == 1)
        runs = [(a, b) for a, b in zip(off, on, strict=True) if b > a]
        whole = [b - a for a, b in runs if a > 0 and b < len(stance)]
        n_sw = float(np.mean(whole)) if whole else 0.0
        st_runs = [(b, a2) for (_, b), (a2, _) in zip(runs[:-1], runs[1:], strict=True)]
        n_st = float(np.mean([a2 - b for b, a2 in st_runs])) if st_runs else n_sw
        ang = np.zeros(len(stance))
        for a, b in runs:
            t0 = a if a > 0 else b - n_sw
            t1 = b if b < len(stance) else a + n_sw
            t = np.arange(a, b)
            ph = HALLUX_TOE_OFF_PCT + (100.0 - HALLUX_TOE_OFF_PCT) * (t - t0) / (
                t1 - t0
            )
            ang[t] = np.interp(ph, pct, rel)
            if a > 0:
                w = np.clip((join - ph) / (join - HALLUX_TOE_OFF_PCT), 0.0, 1.0)
                ang[t] = np.maximum(ang[t] + w * (up * rested[a - 1, s] - rel_off), 0.0)
            if b < len(stance):
                t = np.arange(
                    b,
                    min(
                        len(stance), b + int(np.ceil(back / HALLUX_TOE_OFF_PCT * n_st))
                    ),
                )
                ang[t] = np.interp((t - b) / n_st * HALLUX_TOE_OFF_PCT, pct, rel)
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
        out[:, s] = np.clip(up * ang, lo, hi)
    return out


ARCH_WEIGHT = 1.0
"""Weight of the midfoot-angle posture prior of the IK [m/rad]: the angle is set by
:func:`arch_angles`, not by the markers (1 deg off costs as much as 17 mm of marker
error, against 0.2 m/rad for the unmarked MTP)."""
ARCH_LOAD_BW = (*np.arange(0.0, 2.0, 0.1), *np.arange(2.0, 7.01, 0.5))
"""Loads of the :class:`ArchTable` grid [body weights at the ankle; about a quarter of
it lies under the metatarsal heads, so 7 covers push-off with all of it there]."""
ARCH_MTP_STEP_DEG = 5.0
"""MTP spacing of the :class:`ArchTable` grid [deg], over the joint's range."""
ARCH_ITERS = 3
"""Passes of toe placement and midfoot angle (each sets the other)."""


@dataclasses.dataclass(frozen=True)
class ArchTable:
    """Quasi-static midfoot angle of one foot against the load under the metatarsal
    heads and the toe angle (:func:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.arch_state`).

    Attributes:
        mtp: ``(J,)`` MTP angles of the grid [rad].
        ball: ``(I, J)`` floor reaction under the first metatarsal head [N].
        angle: ``(I, J)`` midfoot angle [rad].
        heel_m: Posterior heel point behind the malleoli midpoint, foot flat [m].
        span_m: Heel point to first metatarsal head, foot flat [m].
    """

    mtp: np.ndarray
    ball: np.ndarray
    angle: np.ndarray
    heel_m: float
    span_m: float

    def __call__(self, ball: np.ndarray, mtp: np.ndarray) -> np.ndarray:
        """Midfoot angle [rad] at metatarsal-head loads *ball* [N] and MTP angles [rad]."""
        ball, mtp = np.asarray(ball, float), np.asarray(mtp, float)
        cols = np.stack([np.interp(ball, self.ball[:, j], self.angle[:, j])
                         for j in range(len(self.mtp))], -1)  # fmt: skip
        x = np.clip(mtp, self.mtp[0], self.mtp[-1])
        j = np.clip(np.searchsorted(self.mtp, x) - 1, 0, len(self.mtp) - 2)
        w = (x - self.mtp[j]) / (self.mtp[j + 1] - self.mtp[j])
        lo = np.take_along_axis(cols, j[..., None], -1)[..., 0]
        hi = np.take_along_axis(cols, (j + 1)[..., None], -1)[..., 0]
        return (1.0 - w) * lo + w * hi

    def ball_load(self, fz: np.ndarray, cop_ahead: np.ndarray) -> np.ndarray:
        """Load under the metatarsal heads [N] of a vertical belt force *fz* [N] whose
        centre of pressure lies *cop_ahead* [m] ahead of the malleoli midpoint: the
        lever rule between heel and metatarsal heads (all of it ahead of the heads,
        none behind the heel); without a centre of pressure (NaN) the force acts at
        the ankle, as in quiet standing."""
        c = np.where(np.isfinite(cop_ahead), cop_ahead, 0.0)
        share = np.clip((self.heel_m + c) / self.span_m, 0.0, 1.0)
        return np.maximum(fz, 0.0) * share


def midfoot_joints(m: mujoco.MjModel) -> list[str]:
    """The midfoot joints (left, right) of a body with ``enable_midfoot``, else ``[]``."""
    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn  # noqa: PLC0415

    names = [amn.midfoot_joint(s) for s in "lr"]
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, names[0]) < 0:
        return []
    return names


def arch_table(m: mujoco.MjModel, side: str) -> ArchTable:
    """:class:`ArchTable` of one foot of a midfoot body, from the built model's own arch
    (``arch_state``: joint spring, plantar ligament and plantar fascia, no muscles)."""
    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    bw = float(m.body_mass.sum()) * 9.81
    j = m.joint(f"mtp_angle_{side}").id
    lo, hi = m.jnt_range[j]
    step = np.radians(ARCH_MTP_STEP_DEG)
    mtp = np.r_[np.arange(lo, hi, step), hi]
    ball = np.zeros((len(ARCH_LOAD_BW), len(mtp)))
    angle = np.zeros_like(ball)
    for i, f in enumerate(ARCH_LOAD_BW):
        for k, a in enumerate(mtp):
            st = amn.arch_state(m, f * bw, side=side, mtp=float(a))
            ball[i, k], angle[i, k] = st.ball_force, st.angle
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    def bottom(geom: str, front: bool) -> np.ndarray:
        g = m.geom(geom).id
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g, 1]
        ends = d.geom_xpos[g] + np.stack([-axis, axis])
        return ends[np.argmax(ends[:, 0])] if front else ends[np.argmin(ends[:, 0])]

    heel = bottom(f"foot_col1_{side}", False)
    ballp = bottom(amn.forefoot_geom("foot_col1", side), True)
    u = ballp - heel
    u[2] = 0.0
    u /= np.linalg.norm(u)
    S = side.upper()
    off = vdz.anatomical_offsets(m, (f"{S}LML", f"{S}MML"))
    tib = m.body(f"tibia_{side}").id
    ankle = np.mean([d.xpos[tib] + d.xmat[tib].reshape(3, 3) @ off[n] for n in off], 0)
    return ArchTable(
        mtp, ball, angle, float((ankle - heel) @ u), float((ballp - heel) @ u)
    )


def standing_arch(m: mujoco.MjModel) -> tuple[tuple[str, float, float], ...]:
    """Midfoot priors of the standing calibration: each arch at its quasi-static angle
    under half the body weight at the ankle, toes flat (the standing trials' belt
    forces are zeroed with their unloaded baseline, so the load is not measured)."""
    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn  # noqa: PLC0415

    joints = midfoot_joints(m)
    if not joints:
        return ()
    bw = float(m.body_mass.sum()) * 9.81
    return tuple((j, float(amn.arch_state(m, 0.5 * bw, side=s).angle), ARCH_WEIGHT)
                 for j, s in zip(joints, "lr", strict=True))  # fmt: skip


def arch_angles(
    tables: list[ArchTable], fz: np.ndarray, cop_ahead: np.ndarray, mtp: np.ndarray
) -> np.ndarray:
    """``(T, 2)`` midfoot angles (left, right) [rad]: each arch at its quasi-static
    equilibrium under the trial's measured load on that foot.

    Args:
        tables: :func:`arch_table` of the left and right foot.
        fz: ``(T, 2)`` vertical belt force under each foot [N] (0 in swing: the arch
            then rests at its unloaded equilibrium with the toes' windlass).
        cop_ahead: ``(T, 2)`` belt centre of pressure ahead of the malleoli midpoint
            [m] (NaN where the belt is unloaded).
        mtp: ``(T, 2)`` MTP angles of the clip [rad].
    """
    return np.stack([tb(tb.ball_load(fz[:, s], cop_ahead[:, s]), mtp[:, s])
                     for s, tb in enumerate(tables)], 1)  # fmt: skip


def belt_cop_ahead(raw: Any, times: np.ndarray) -> np.ndarray:
    """``(T, 2)`` belt centre of pressure (left, right) ahead of the foot's malleoli
    midpoint along the walking direction [m] at *times* [s, C3D clock] (NaN unloaded)."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    tf = np.arange(len(raw.force)) / raw.force_rate
    tm = np.arange(len(raw.markers)) / raw.marker_rate
    out = np.full((len(times), 2), np.nan)
    for s, side in enumerate(("left", "right")):
        k = vdz.BELT_SIDES.index(side)
        S = side[0].upper()
        ankle = 0.5 * (raw.marker(f"{S}LML") + raw.marker(f"{S}MML"))
        ahead = raw.cop[:, k, 0] - np.interp(tf, tm, ankle[:, 0])
        near = np.clip(np.searchsorted(tf, times), 0, len(tf) - 1)
        out[:, s] = ahead[near]
    return out


MIDSTANCE = (0.2, 0.8)
"""Part of each belt stance in which the foot rests on the belt (fractions)."""


def belt_floor(m: mujoco.MjModel, qpos: np.ndarray, stance: np.ndarray) -> float:
    """Height of the belt under a clip's feet [m].

    The median height of each foot's lowest contact point over :data:`MIDSTANCE` of
    each complete belt stance, both feet pooled: where the feet rest while the belt
    carries them.
    """
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    h = tc.foot_contacts(m, qpos)[0]
    mid = tc.stance_part(stance, *MIDSTANCE)
    return float(np.median(h[mid]))


def _sagittal_frame(
    origin: np.ndarray, left: np.ndarray, right: np.ndarray, front: np.ndarray
) -> np.ndarray:
    """Columns x (toward *front*, normal to the left-right line), y (left), z."""
    y = left - right
    y = y / np.linalg.norm(y)
    x = front - origin
    x = x - (x @ y) * y
    x = x / np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def pelvis_targets(
    m: mujoco.MjModel,
    static: dict[str, np.ndarray],
    hjc: dict[str, Any],
    depth: float = ASIS_TISSUE_M + MARKER_RADIUS_M,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``name -> (pelvis-frame offset, world target)`` of the pelvis in the standing trial.

    The model's frame of its hip centres (origin at their midpoint), ASIS line and the
    direction to the ASIS landmarks moved *depth* anteriorly (where the markers sit)
    is laid on the subject's frame of the functional hip centres, ASIS markers and
    ASIS line (:func:`pelvic_tilt`'s criterion). Targets: both hip centres, both moved
    ASIS landmarks and the mid-PSIS.
    """
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    w = model_landmarks(m)
    d0 = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d0)
    pb = m.body("pelvis").id
    rp, op = d0.xmat[pb].reshape(3, 3), d0.xpos[pb]
    _, rf = vdz.pelvis_frame(w["LASI"], w["RASI"], w["SACR"])
    for n in ("LASI", "RASI"):
        w[n] = w[n] + depth * rf[:, 0]
    hb = 0.5 * (w["HJC_L"] + w["HJC_R"])
    rb = _sagittal_frame(hb, w["LASI"], w["RASI"], 0.5 * (w["LASI"] + w["RASI"]))
    hm = 0.5 * (np.asarray(hjc["HJC_L"]) + np.asarray(hjc["HJC_R"]))
    asis = 0.5 * (static["LASI"] + static["RASI"])
    rm = _sagittal_frame(hm, static["LASI"], static["RASI"], asis)
    return {n: (rp.T @ (x - op), hm + rm @ (rb.T @ (x - hb))) for n, x in w.items()}


def upper_targets(
    m: mujoco.MjModel, static: dict[str, np.ndarray], hjc: dict[str, Any]
) -> dict[str, tuple[str, np.ndarray, np.ndarray, float]]:
    """``marker -> (body, landmark offset, world target, model/marker length)`` of the upper body.

    Trunk and arms keep the subject's directions at the model's sizes. The acromion
    landmarks' midpoint lies along the line from the hip centres' midpoint to the
    acromion markers' midpoint at the model's distance, and the two landmarks lie on
    the markers' acromion line at the model's span; each lateral epicondyle lies
    along the acromion-elbow marker line from its acromion target, each wrist along
    the elbow-wrist line from its elbow target, at the model's landmark distances at
    ``qpos0``. The stature-scaled model's acromion sits 40-70 mm higher above the
    pelvis than the markers', so the markers' own positions would bend the trunk to
    reach them. The length ratio of ``LAC``/``RAC`` is that of the trunk line.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    rules = vdz._mesh_landmarks("l") | vdz._mesh_landmarks("r")
    d0 = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d0)
    model, off, body = {}, {}, {}
    for s in "LR":
        for n, _ in UPPER_CHAIN:
            rule = rules[f"{s}{n}"]
            off[f"{s}{n}"] = mik.mesh_landmark(m, rule)
            body[f"{s}{n}"] = rule.body
            b = m.body(rule.body).id
            model[f"{s}{n}"] = d0.xpos[b] + d0.xmat[b].reshape(3, 3) @ off[f"{s}{n}"]
    hb = 0.5 * (d0.xpos[m.body("femur_l").id] + d0.xpos[m.body("femur_r").id])
    hm = 0.5 * (np.asarray(hjc["HJC_L"]) + np.asarray(hjc["HJC_R"]))
    out = {}
    if not all(f"{s}AC" in static for s in "LR"):
        return out
    mid_b = 0.5 * (model["LAC"] + model["RAC"])
    mid_m = 0.5 * (static["LAC"] + static["RAC"])
    up = mid_m - hm
    length = float(np.linalg.norm(mid_b - hb))
    mid_t = hm + length * up / np.linalg.norm(up)
    line = static["LAC"] - static["RAC"]
    line = line - (line @ up) / (up @ up) * up
    line = line / np.linalg.norm(line)
    half = 0.5 * float(np.linalg.norm(model["LAC"] - model["RAC"]))
    ratio = length / float(np.linalg.norm(up))
    target = {}
    for s, sg in (("L", 1.0), ("R", -1.0)):
        target[f"{s}AC"] = mid_t + sg * half * line
        out[f"{s}AC"] = (body[f"{s}AC"], off[f"{s}AC"], target[f"{s}AC"], ratio)
        for n, parent in UPPER_CHAIN[1:]:
            name, pk = f"{s}{n}", f"{s}{parent}"
            if name not in static or pk not in static:
                break
            v = static[name] - static[pk]
            seg = float(np.linalg.norm(model[name] - model[pk]))
            target[name] = target[pk] + seg * v / np.linalg.norm(v)
            out[name] = (
                body[name],
                off[name],
                target[name],
                seg / float(np.linalg.norm(v)),
            )
    return out


def calibrate(
    m: mujoco.MjModel, static: dict[str, np.ndarray], hjc: dict[str, Any]
) -> Any:
    """Static calibration of the van der Zee markers on model *m*.

    The pelvis is posed from the functional hip centres *hjc*
    (:func:`subject_hip_centres`) and the ASIS markers (:func:`pelvis_targets`); the
    pelvis markers set no pose of their own and are placed where they lie, so the
    sacral marker's height does not tilt the pelvis. The knee and ankle markers fit
    their bony landmarks; the trunk and arms follow the markers' directions
    (:func:`upper_targets`). Both feet stand flat on one floor
    (:func:`flat_foot_points`): the plantar heel and fifth-metatarsal-head vertices
    (:func:`~myosuite.integrations.vanderzee2022.sole_landmarks`) and the
    :data:`FOOT_MARKERS`' landmarks, these under their markers, at their flat-foot
    heights above it. The floor height is not assumed: it is moved until the feet's
    targets pull neither up nor down, so the leg chain alone sets it
    (:func:`floor_height` of the returned pose). ``static_error_m`` holds each
    target's residual and, under the marker names, the upper-body landmarks'
    distances from their markers.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.biomechanics.retarget import Landmark  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    markers = [
        Landmark(n, ACROMION_BODY if n[1:] == "AC" and ACROMION_BODY else b)
        for n, b in vdz.marker_bodies(tuple(static), m).items()
    ]
    anat = vdz.anatomical_offsets(m, tuple(static))
    for n in (*PELVIS_CLUSTER, *(f"{s}{k}" for s in "LR" for k in ("AC", "EP", "WR"))):
        anat.pop(n, None)
    extra = [
        (Landmark(f"PELVIS_{n}", "pelvis", pos=tuple(map(float, off)), weight=PELVIS_WEIGHT), x)
        for n, (off, x) in pelvis_targets(m, static, hjc).items()
    ]  # fmt: skip
    upper = upper_targets(m, static, hjc)
    extra += [
        (Landmark(f"{n}_LM", body, pos=tuple(map(float, off))), x)
        for n, (body, off, x, _) in upper.items()
    ]  # fmt: skip
    feet = flat_foot_points(m, tuple(static))
    for p in feet.values():
        anat.pop(p.marker, None)
    d = mujoco.MjData(m)
    posture = (*vdz.STATIC_POSTURE, *standing_arch(m))
    cal = mik.calibrate_markers(m, static, markers, anat, extra, posture=posture)
    floor = 0.0
    for _ in range(FLOOR_ITERS):
        d.qpos[:] = cal.qpos
        mujoco.mj_kinematics(m, d)
        foot = []
        for n, p in feet.items():
            xy = static[p.marker][:2] if p.marker else p.world(m, d)[:2]
            lm = Landmark(n, p.body, pos=tuple(map(float, p.offset)), weight=p.weight)
            foot.append((lm, np.array([xy[0], xy[1], floor + p.rise])))
        cal = mik.calibrate_markers(
            m, static, markers, anat, extra + foot, posture=posture
        )
        d.qpos[:] = cal.qpos
        mujoco.mj_kinematics(m, d)
        total = sum(p.weight for p in feet.values())
        lift = sum(
            p.weight * (p.world(m, d)[2] - floor - p.rise) for p in feet.values()
        )
        floor += lift / total
        if abs(lift / total) < FLOOR_TOL_M:
            break
    mujoco.mj_kinematics(m, d)
    err = dict(cal.static_error_m)
    for n, (body, off, _, _) in upper.items():
        b = m.body(body).id
        err[n] = float(
            np.linalg.norm(d.xpos[b] + d.xmat[b].reshape(3, 3) @ off - static[n])
        )
    walking = tuple(
        dataclasses.replace(lm, weight=MARKER_WEIGHTS.get(lm.source, 1.0))
        for lm in cal.lmap.landmarks
    )
    return dataclasses.replace(
        cal, lmap=dataclasses.replace(cal.lmap, landmarks=walking), static_error_m=err
    )


def pelvis_report(
    m: mujoco.MjModel, cal: Any, static: dict[str, np.ndarray], hjc: dict[str, Any]
) -> dict[str, Any]:
    """Pelvis and upper-body calibration measures.

    ``tilt_deg`` (:func:`pelvic_tilt` on the mean hip centres) with ``tilt_sd_deg``
    over the per-trial centres and ``tilt_depth_sd_deg`` from :data:`ASIS_DEPTH_SD_M`;
    ``tilt_knee_path_deg``, the tilt from the knee's path less its known mean error
    (:data:`KNEE_PATH_TILT_BIAS_DEG`); ``tilt_uncertainty_deg``, the root sum of squares
    of both SDs, of :data:`KNEE_PATH_TILT_SD_DEG` and of the difference between the two
    tilts: skin sliding on the thigh repeats in every trial, so the trials alone do not
    show it. The thigh cluster's own error, measured on 12 people of Scherpereel et al.
    2023 (Sci Data 10:924) at 1.2 m/s: estimated pelvis 12.6 deg too posterior on
    average, RMS 13.6 deg. That bias is not removed: relative to the estimates without
    thigh markers, the cluster behaves differently in van der Zee's people.
    ``calibrated_tilt_deg``
    (pitch of the model's ASIS/mid-PSIS frame against the markers' frame in the
    calibrated pose); ``sacrum_line_deg`` (the sacral-to-ASIS marker line above
    horizontal); ``hjc_error_mm`` (femur origins from the functional centres) and
    ``hjc_sagittal_error_mm`` (its part normal to the ASIS line);
    ``regression_minus_functional_mm`` (Harrington's centres against the functional
    ones, marker frame: anterior, left, up); ``upper_length_ratio`` (model over
    marker length of each upper-body segment, :func:`upper_targets`).
    """
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    base = pelvic_tilt(m, static, hjc)
    per = [pelvic_tilt(m, static, r)["tilt_deg"] for r in hjc["trials"].values()]
    sd = float(np.std(per, ddof=1)) if len(per) > 1 else 0.0
    dep = abs(base["depth_deg_per_mm"]) * ASIS_DEPTH_SD_M * 1e3
    path = (
        pelvic_tilt(m, static, hjc["knee_path"])["tilt_deg"] + KNEE_PATH_TILT_BIAS_DEG
    )
    method = np.hypot(KNEE_PATH_TILT_SD_DEG, base["tilt_deg"] - path)
    w = model_landmarks(m, cal.qpos)
    _, rm = vdz.pelvis_frame(static["LASI"], static["RASI"], static["SACR"])
    _, rb = vdz.pelvis_frame(w["LASI"], w["RASI"], w["SACR"])
    rel = rm.T @ rb
    y = rm[:, 1]
    line = 0.5 * (static["LASI"] + static["RASI"]) - static["SACR"]
    out = {
        **base,
        "tilt_trials_deg": per,
        "tilt_sd_deg": sd,
        "tilt_depth_sd_deg": dep,
        "tilt_knee_path_deg": path,
        "tilt_uncertainty_deg": float(np.sqrt(sd**2 + dep**2 + method**2)),
        "n_trials": len(per),
        "calibrated_tilt_deg": float(np.degrees(np.arctan2(rel[2, 0], rel[0, 0]))),
        "sacrum_line_deg": float(np.degrees(np.arctan2(line[2], line[0]))),
        "upper_length_ratio": {
            n: v[3] for n, v in upper_targets(m, static, hjc).items()
        },
    }
    for s in "LR":
        e = w[f"HJC_{s}"] - np.asarray(hjc[f"HJC_{s}"])
        out[f"hjc_error_mm_{s}"] = float(1e3 * np.linalg.norm(e))
        out[f"hjc_sagittal_error_mm_{s}"] = float(1e3 * np.linalg.norm(e - (e @ y) * y))
        reg = np.asarray(hjc["regression"][f"HJC_{s}"]) - np.asarray(hjc[f"HJC_{s}"])
        out[f"regression_minus_functional_mm_{s}"] = (1e3 * rm.T @ reg).tolist()
        out[f"functional_sd_mm_{s}"] = hjc[f"sd_mm_{s}"]
    return out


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


@dataclasses.dataclass(frozen=True)
class TrialFit:
    """A fitted trial (:func:`fit_details`).

    Attributes:
        model: Subject model.
        qpos: ``(T, nq)`` clip.
        meta: Clip metadata.
        stance: ``(T, 2)`` belt stance (left, right).
        calibration: The standing calibration.
        markers: ``marker -> (T, 3)`` fitted (filtered) marker tracks in the clip's
            frame (belt speed added like the root) [m].
        hip_centres: The functional hip centres (:func:`subject_hip_centres`).
        source: For a clip put on the default body (:func:`on_default_body`), the
            subject-body fit it came from; ``None`` for a fit on the subject body.
    """

    model: mujoco.MjModel
    qpos: np.ndarray
    meta: dict[str, Any]
    stance: np.ndarray
    calibration: Any
    markers: dict[str, np.ndarray]
    hip_centres: dict[str, Any]
    source: TrialFit | None = None


def fit_trial(
    subject: int, trial: int, out_dir: Path, **kwargs: Any
) -> tuple[mujoco.MjModel, np.ndarray, dict[str, Any], np.ndarray]:
    """``(model, qpos, meta, stance)`` of :func:`fit_details`."""
    f = fit_details(subject, trial, out_dir, **kwargs)
    return f.model, f.qpos, f.meta, f.stance


def fit_details(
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
    subject_scaled: bool = False,
) -> TrialFit:
    """Fit one trial; writes nothing but the cached subject records.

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
        subject_scaled: Keep the clip on the subject body instead of putting it on
            the default body (:func:`on_default_body`).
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
    hjc = subject_hip_centres(subject, out_dir, body)
    cal = calibrate(m, static, hjc)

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
    tf = np.arange(len(raw.force)) / raw.force_rate
    fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, STANCE_LOWPASS_HZ)
    joints = midfoot_joints(m)
    posture = None
    if joints:
        tables = [arch_table(m, side) for side in "lr"]
        fit_t = (f0 + np.arange(len(pos))) / rate
        fit_load = np.stack([np.interp(fit_t, tf, fz[:, k]) for k in range(2)], 1)
        theta = arch_angles(tables, fit_load, belt_cop_ahead(raw, fit_t),
                            np.zeros((len(pos), 2)))  # fmt: skip
        prior = [j for j, _, _ in cal.lmap.posture]
        posture = np.tile([v for _, v, _ in cal.lmap.posture], (len(pos), 1))
        for k, j in enumerate(joints):
            posture[:, prior.index(j)] = theta[:, k]
    seed = _seed(m, cal.qpos, {n: v[0] for n, v in tracks.items()})
    ik_first = mik.fit_markers(m, cal.lmap, {n: v[:1] for n, v in tracks.items()}, seed,
                               RefitConfig(max_iters=300, step_tol=1e-9),
                               None if posture is None else posture[:1])  # fmt: skip
    fit = mik.fit_markers(m, cal.lmap, tracks, ik_first.qpos[0], posture=posture)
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

    load = np.stack([np.interp(start + t, tf, fz[:, k]) for k in range(2)], 1)
    stance = tc.clean_runs(load > vdz.CONTACT_N, max(1, round(rt.MIN_PHASE_S * rate)))
    toe_adr = [m.jnt_qposadr[m.joint(f"mtp_angle_{side}").id] for side in "lr"]
    arch_adr = [m.jnt_qposadr[m.joint(j).id] for j in joints]
    cop = belt_cop_ahead(raw, start + t) if joints else None
    source = qpos.copy()
    arch: dict[str, Any] | None = None
    for _ in range(ARCH_ITERS if joints else 1):
        qpos = source.copy()
        floor = belt_floor(m, tc.rest_toes(m, qpos, None)[0], stance)
        qpos[:, r + 2] -= floor
        rested = tc.rest_toes(m, qpos, 0.0)[0][:, toe_adr]
        qpos[:, toe_adr] = swing_toe_angles(m, stance, rested)
        held, toes = tc.rest_toes(m, qpos, 0.0)
        if joints:
            new = arch_angles(tables, load, cop, held[:, toe_adr])
            change = np.degrees(np.abs(new - held[:, arch_adr]).max())
            source[:, arch_adr] = new
            arch = {"last_change_deg": float(change),
                    "ik_prior_error_deg": float(np.degrees(np.abs(
                        fit.qpos[a : b + 1][:, arch_adr] - theta[a : b + 1]).max()))}  # fmt: skip
    contact_before = tc.contact_kinematics(m, held, stance, dt)
    correction = None
    if not contact_fit:
        qpos = held
    else:
        fitted, toes = tc.fit_root_and_toes(
            m, qpos, tc.support_share(stance, load), r, dt
        )
        shift = np.linalg.norm(fitted[:, r : r + 3] - qpos[:, r : r + 3], axis=1)
        correction = {"root_shift_mm_median": float(np.median(shift) * 1e3),
                      "root_shift_mm_max": float(shift.max() * 1e3)}  # fmt: skip
        qpos = fitted

    def clip_speed(q: np.ndarray) -> float:
        return float(
            np.linalg.norm(q[-1, r : r + 2] - q[0, r : r + 2]) / (t[-1] - t[0])
        )

    if joints:
        # the arch moved after the IK: the marker error of the final clip
        from myosuite.biomechanics.retarget import LandmarkIK  # noqa: PLC0415

        lik = LandmarkIK(m, cal.lmap)
        shift = np.outer(speed * t, [1.0, 0.0, 0.0]) - [0.0, 0.0, floor]
        e = np.stack([np.linalg.norm(lik.landmarks(qq) - (pos[a + k] + shift[k]), axis=1)
                      for k, qq in enumerate(qpos)])  # fmt: skip
        err = dataclasses.replace(err, qpos=qpos, error_m=e)
        arch |= {f"{p}_deg_{s}": float(np.degrees(f(qpos[:, adr])))
                 for s, adr in zip("lr", arch_adr, strict=True)
                 for p, f in (("min", np.min), ("max", np.max))}  # fmt: skip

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
        "floor_height_m": floor,
        "floor": "lab height of the belt under the fitted feet (median lowest contact "
        "point over 20-80 % of each belt stance), subtracted from the root",
        "standing_floor_height_m": floor_height(m, cal.qpos),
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
            "mtp": "no marker: held at 0 in the IK, then the measured hallux curve "
            "(Lee et al. 2017) from toe-off through the loading response "
            "(swing_toe_angles), dorsiflexed further only as far as keeps the toes out "
            "of the belt (residuals.toes)",
            **(
                {
                    "midfoot": "the arch at its quasi-static equilibrium (arch_state) under "
                    "the trial's belt force on that foot, shared between heel and "
                    "metatarsal heads by the belt centre of pressure, at the clip's MTP "
                    "angle; prescribed in the IK (ARCH_WEIGHT), then set again with the "
                    "final toes (residuals.arch)"
                }
                if joints
                else {}
            ),
            "lab_to_model": vdz.LAB_TO_MODEL.tolist(),
        },
        "residuals": {
            "marker_error": err.summary(),
            "static_error_mm": {k: v * 1e3 for k, v in cal.static_error_m.items()},
            "static_pose_deg": static_pose(m, cal),
            "pelvis": pelvis_report(m, cal, static, hjc),
            "ik_iterations_max": int(err.iterations.max()),
            "toes": toes,
            **({"arch": arch} if joints else {}),
            "lab_root_drift_mps": lab_speed,
            "root_speed_mps_fitted": clip_speed(qpos),
            "contact_fit": correction,
            "before_contact_fit": contact_before if contact_fit else None,
            **tc.contact_kinematics(m, qpos, stance, dt),
        },
        "trial_check": {"relabel": check.relabel, **check.measures},
        "quality_flags": [],
    }
    clip_tracks = {
        n: v[a : b + 1] + np.outer(speed * t, [1.0, 0.0, 0.0]) - [0.0, 0.0, floor]
        for n, v in tracks.items()
    }
    fit = TrialFit(m, qpos, meta, stance, cal, clip_tracks, hjc)
    if subject_scaled:
        return fit
    scales = sbody.config(base_config(body)).scales
    return on_default_body(fit, tc.support_share(stance, load), scales, body)


def _carry(
    points: dict[str, np.ndarray],
    bodies: dict[str, str],
    src: tuple[mujoco.MjModel, np.ndarray],
    dst: tuple[mujoco.MjModel, np.ndarray],
    scales: dict[str, float],
) -> dict[str, np.ndarray]:
    """Point tracks moved with their bodies from one posed model to another.

    Each point keeps its position in its body's frame, divided by that body's factor
    of the source over the destination (*scales*: ``body -> factor`` of the source,
    the destination unscaled).
    """
    out = {n: np.empty_like(x) for n, x in points.items()}
    ds, dd = mujoco.MjData(src[0]), mujoco.MjData(dst[0])
    for k in range(len(src[1])):
        ds.qpos[:], dd.qpos[:] = src[1][k], dst[1][k]
        mujoco.mj_kinematics(src[0], ds)
        mujoco.mj_kinematics(dst[0], dd)
        for n, x in points.items():
            b = bodies[n]
            i, j = src[0].body(b).id, dst[0].body(b).id
            local = (
                ds.xmat[i].reshape(3, 3).T @ (x[k] - ds.xpos[i]) / scales.get(b, 1.0)
            )
            out[n][k] = dd.xpos[j] + dd.xmat[j].reshape(3, 3) @ local
    return out


def on_default_body(
    fit: TrialFit, support: np.ndarray, scales: dict[str, float], body: str = BODY
) -> TrialFit:
    """A subject-body fit put on the unscaled default body.

    The joint angles (MTP back at the measured swing curve, :func:`swing_toe_angles`)
    and the timing are kept; the root
    translation is refitted so that the lowest point of each stance foot stays still
    on the floor, weighted by the belt's share of the load, and the toes rest on it
    (:func:`~myosuite.core.trajectory_contacts.fit_root_and_toes`), as for the Camargo
    clips. The markers are carried with their bodies (:func:`_carry`), so the
    malleoli midpoint stays the default body's. The marker residuals and the standing
    calibration in the metadata are the subject-body fit's.

    Args:
        fit: The fit on the subject body.
        support: ``(T, 2)`` support shares (:func:`~myosuite.core.trajectory_contacts.support_share`).
        scales: ``body -> factor`` of the subject body.
        body: Base body (supermimic ``BODIES`` name).

    Returns:
        The clip on the default body, with *fit* as its ``source``.
    """
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        ModelInfo,
        compiled_body,
        kinematic_fingerprint,
        model_cfg,
        model_version,
        resolve_model,
    )

    name = resolve_model("myofullbody_v2", base_config(body))
    m = compiled_body(name)
    dt = 1.0 / float(fit.meta["frequency"])
    r = ModelInfo(m).root_qadr
    q = fit.qpos.copy()
    adr = [m.jnt_qposadr[m.joint(f"mtp_angle_{side}").id] for side in "lr"]
    q[:, adr] = swing_toe_angles(m, fit.stance, fit.qpos[:, adr])
    q, toes = tc.fit_root_and_toes(m, q, support, r, dt)
    shift = np.linalg.norm(q[:, r : r + 3] - fit.qpos[:, r : r + 3], axis=1)
    t = np.arange(len(q)) * dt
    speed = float(np.linalg.norm(q[-1, r : r + 2] - q[0, r : r + 2]) / t[-1])
    src = fit.meta["residuals"]
    keep = ("marker_error", "static_error_mm", "static_pose_deg", "pelvis",
            "ik_iterations_max", "lab_root_drift_mps")  # fmt: skip
    meta = dict(fit.meta)
    meta |= {
        "model": model_cfg(name).clip_family,
        "model_variant": name,
        "model_version": model_version(name),
        "model_fingerprint": kinematic_fingerprint(name),
        "body_transfer": "fitted on the subject body (subject_body); joint angles and "
        "timing kept on the default body, root translation refitted to the stance "
        "feet and toes rested on the floor (fit_root_and_toes)",
        "residuals": {
            **{k: src[k] for k in keep},
            "toes": toes,
            **({"arch": src["arch"]} if "arch" in src else {}),
            "root_shift_from_subject_fit_mm": {
                "median": float(np.median(shift) * 1e3),
                "max": float(shift.max() * 1e3),
            },
            "root_speed_mps_fitted": speed,
            "subject_body_fit": src,
            **tc.contact_kinematics(m, q, fit.stance, dt),
        },
    }
    bodies = {lm.source: lm.body for lm in fit.calibration.lmap.landmarks}
    markers = _carry(fit.markers, bodies, (fit.model, fit.qpos), (m, q), scales)
    return dataclasses.replace(
        fit, model=m, qpos=q, meta=meta, markers=markers, source=fit
    )


SEGMENT_POINTS: dict[str, tuple[str, ...]] = {
    "pelvis": ("SACR", "LASI", "RASI"),
    "thigh_{s}": ("{S}TH1", "{S}TH2", "{S}TH3", "{S}LEP", "{S}MEP"),
    "shank_{s}": ("{S}SH1", "{S}SH2", "{S}SH3", "{S}LML", "{S}MML"),
    "foot_{s}": ("{S}CAL", "{S}5TH", "{S}AJC"),
    "trunk": ("HJC_MID", "LAC", "RAC"),
    "upper_arm_{s}": ("{S}AC", "{S}EP"),
    "forearm_{s}": ("{S}EP", "{S}WR"),
}
"""Points that pose each segment of the marker centre of mass (``AJC``: mid-malleoli;
``HJC_MID``: the hip centres' midpoint carried by the pelvis markers). Segments of two
points turn by the least rotation of their line. The greater trochanter marker is left
out of the thigh: its skin moves most over the bone."""
SEGMENT_ROOTS: dict[str, str] = {
    "sacrum": "pelvis", "myolegs_root": "pelvis", "pelvis": "pelvis",
    "femur_{s}": "thigh_{s}", "tibia_{s}": "shank_{s}", "talus_{s}": "foot_{s}",
    "lumbar5": "trunk", "humerus_{s}": "upper_arm_{s}", "ulna_{s}": "forearm_{s}",
}  # fmt: skip
"""First body of each segment; every body belongs to its nearest listed ancestor."""
REGIONS: dict[str, tuple[str, ...]] = {
    "pelvis": ("SACR", "LASI", "RASI"),
    "thigh": ("GTR", "TH1", "TH2", "TH3", "LEP", "MEP"),
    "shank": ("SH1", "SH2", "SH3", "LML", "MML"),
    "foot": ("CAL", "5TH"),
    "shoulder": ("AC",),
    "arm": ("EP", "WR"),
}
"""Marker regions of the residual table (side prefixes dropped)."""


def _sided(table: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in table.items():
        for s in ("l", "r") if "{s}" in k or "{S}" in k else ("",):
            sub = {"s": s, "S": s.upper()}
            out[k.format(**sub)] = (
                tuple(x.format(**sub) for x in v)
                if isinstance(v, tuple)
                else v.format(**sub)
            )
    return out


def _segment_of_bodies(m: mujoco.MjModel) -> np.ndarray:
    roots = _sided(SEGMENT_ROOTS)
    seg = []
    for b in range(m.nbody):
        c = b
        while c and m.body(c).name not in roots:
            c = m.body_parentid[c]
        seg.append(roots.get(m.body(c).name, "pelvis"))
    return np.array(seg)


def _least_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(T, 3, 3)`` least rotations taking direction *a* ``(3,)`` to each row of *b*."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    v = np.cross(a, b)
    c = b @ a
    vx = np.zeros((len(b), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    vx -= vx.transpose(0, 2, 1)
    return np.eye(3) + vx + vx @ vx / (1.0 + c)[:, None, None]


def _fitted_points(
    m: mujoco.MjModel, qpos: np.ndarray, lmap: Any
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Fitted marker points, segment centres of mass and the pelvis origin per frame."""
    seg = _segment_of_bodies(m)
    names = sorted(set(seg))
    d = mujoco.MjData(m)
    pts = {lm.source: np.zeros((len(qpos), 3)) for lm in lmap.landmarks}
    com = {g: np.zeros((len(qpos), 3)) for g in names}
    pel = np.zeros((len(qpos), 3))
    bid = {lm.source: m.body(lm.body).id for lm in lmap.landmarks}
    mass = m.body_mass
    for k, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for lm in lmap.landmarks:
            b = bid[lm.source]
            pts[lm.source][k] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(lm.pos)
        for g in names:
            sel = seg == g
            com[g][k] = mass[sel] @ d.xipos[sel] / mass[sel].sum()
        pel[k] = d.xpos[m.body("pelvis").id]
    return pts, com, pel


def marker_segments(
    m: mujoco.MjModel, cal: Any, markers: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Segment centres of mass and pelvis origin posed by the markers alone (no joints, no IK).

    Each segment of :data:`SEGMENT_POINTS` is moved rigidly from the calibrated
    standing pose to the best fit of its points in each frame
    (:func:`~myosuite.biomechanics.marker_ik.cluster_poses`), carrying the model's
    segment centre of mass; the masses are the model's.
    """
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

    pts0, com0, pel0 = _fitted_points(m, cal.qpos[None], cal.lmap)
    ref = {k: v[0] for k, v in pts0.items()}
    track = dict(markers)
    for s in "LR":
        ref[f"{s}AJC"] = 0.5 * (ref[f"{s}LML"] + ref[f"{s}MML"])
        track[f"{s}AJC"] = 0.5 * (markers[f"{s}LML"] + markers[f"{s}MML"])
    d = mujoco.MjData(m)
    d.qpos[:] = cal.qpos
    mujoco.mj_kinematics(m, d)
    ref["HJC_MID"] = 0.5 * (d.xpos[m.body("femur_l").id] + d.xpos[m.body("femur_r").id])
    pp = SEGMENT_POINTS["pelvis"]
    rot, tr, _ = mik.cluster_poses(
        np.stack([ref[n] for n in pp]), np.stack([markers[n] for n in pp], 1)
    )
    track["HJC_MID"] = ref["HJC_MID"] @ rot.transpose(0, 2, 1) + tr
    pelvis = pel0[0] @ rot.transpose(0, 2, 1) + tr
    out = {}
    for g, names in _sided(SEGMENT_POINTS).items():
        names = [n for n in names if n in ref and n in track]
        c0 = com0[g][0]
        if len(names) >= 3:
            r, t, _ = mik.cluster_poses(
                np.stack([ref[n] for n in names]),
                np.stack([track[n] for n in names], 1),
            )
            out[g] = c0 @ r.transpose(0, 2, 1) + t
        else:
            a, b = names
            r = _least_rotation(ref[b] - ref[a], track[b] - track[a])
            out[g] = track[a] + np.einsum("tij,j->ti", r, c0 - ref[a])
    return out, pelvis


def _accel(x: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(np.gradient(x, dt, axis=0), dt, axis=0)


def marker_fidelity(fit: TrialFit) -> dict[str, Any]:
    """The fit's motion against the markers', over the clip's cycles.

    Fore-aft accelerations [g] over 15-25 % of each leg's cycle
    (:data:`EARLY_SS`), fitted and from the markers alone (:func:`marker_segments`):
    pelvis origin, whole-body centre of mass, and each segment group's share of the
    whole-body value (``trunk``, ``arms``, ``pelvis``, ``thigh``, ``shank``,
    ``foot`` and their sum ``legs``); the acromion
    markers' mean; arm swing (wrist and elbow fore-aft position relative to the
    ASIS midpoint over the right cycle: peak-to-peak [m] and the cycle percentage
    of the most forward point, mean curve); torso pitch from the markers (hip-centre
    midpoint to acromion midpoint, against vertical) and its fitted twin, range per
    right cycle [deg]; marker residual RMS by region [mm]. A clip put on the default
    body is judged by the subject-body fit it came from (``fit.source``): the markers
    belong to that body.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415

    fit = fit.source or fit
    m, q, meta, cal = fit.model, fit.qpos, fit.meta, fit.calibration
    dt = 1.0 / float(meta["frequency"])
    t = np.arange(len(q)) * dt
    g = cc.GRAVITY
    pts, com_fit, pel_fit = _fitted_points(m, q, cal.lmap)
    com_mk, pel_mk = marker_segments(m, cal, fit.markers)
    seg = _segment_of_bodies(m)
    mass = {k: float(m.body_mass[seg == k].sum()) for k in com_fit}
    total = sum(mass.values())
    group = {k: "arms" if "arm" in k else k.split("_")[0] for k in com_fit}

    def whole(com: dict[str, np.ndarray], keys: Any = None) -> np.ndarray:
        keys = list(com) if keys is None else keys
        return sum(mass[k] * com[k] for k in keys) / total

    series = {
        "pelvis": (pel_fit, pel_mk),
        "com": (whole(com_fit), whole(com_mk)),
        "acromion": (
            0.5 * (pts["LAC"] + pts["RAC"]),
            0.5 * (fit.markers["LAC"] + fit.markers["RAC"]),
        ),
    }
    for grp in sorted(set(group.values())):
        keys = [k for k, v in group.items() if v == grp]
        series[f"share_{grp}"] = (whole(com_fit, keys), whole(com_mk, keys))
    legs = [k for k, v in group.items() if v in ("thigh", "shank", "foot")]
    series["share_legs"] = (whole(com_fit, legs), whole(com_mk, legs))
    out: dict[str, Any] = {}
    for leg in ("right", "left"):
        cyc = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"])
        rec = {}
        for k, (a, b) in series.items():
            fa = [
                _mean(
                    cc.window_mean(
                        cc.phase_curves(_accel(x[:, 0], dt) / g, t, cyc), *EARLY_SS
                    )
                )
                for x in (a, b)
            ]
            rec[k] = {"fit_g": fa[0], "markers_g": fa[1]}
        out[f"accel_15_25_{leg}"] = rec
    cyc = cc.gait_cycles(meta["gait_events_s"]["right_heel_strike"])
    asis_f = 0.5 * (pts["LASI"] + pts["RASI"])
    asis_m = 0.5 * (fit.markers["LASI"] + fit.markers["RASI"])
    swing = {}
    for n in ("LWR", "RWR", "LEP", "REP"):
        rec = {}
        for tag, x, o in (("fit", pts[n], asis_f), ("markers", fit.markers[n], asis_m)):
            c = np.nanmean(cc.phase_curves(x[:, 0] - o[:, 0], t, cyc), 0)
            rec[f"{tag}_ptp_m"] = float(np.nanmax(c) - np.nanmin(c))
            rec[f"{tag}_peak_pct"] = int(np.nanargmax(c))
        lag = (rec["fit_peak_pct"] - rec["markers_peak_pct"] + 50) % 100 - 50
        swing[n] = rec | {"phase_lag_pct": int(lag)}
    out["arm_swing"] = swing
    d = mujoco.MjData(m)
    hj_f = {s: np.zeros((len(q), 3)) for s in "LR"}
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(m, d)
        for s in "LR":
            hj_f[s][k] = d.xpos[m.body(f"femur_{s.lower()}").id]
    pp = SEGMENT_POINTS["pelvis"]
    ref = _fitted_points(m, cal.qpos[None], cal.lmap)[0]
    rot, tr, _ = mik.cluster_poses(
        np.stack([ref[n][0] for n in pp]), np.stack([fit.markers[n] for n in pp], 1)
    )
    hj_m = {
        s: np.asarray(fit.hip_centres[f"HJC_{s}"]) @ rot.transpose(0, 2, 1) + tr
        for s in "LR"
    }

    def pitch(h: np.ndarray, a: np.ndarray) -> np.ndarray:
        v = a - h
        return np.degrees(np.arctan2(v[:, 0], v[:, 2]))

    mid_f, mid_m = 0.5 * (hj_f["L"] + hj_f["R"]), 0.5 * (hj_m["L"] + hj_m["R"])
    pr = {tag: cc.phase_curves(pitch(h, a), t, cyc) for tag, h, a in
          (("fit", mid_f, series["acromion"][0]), ("markers", mid_m, series["acromion"][1]))}  # fmt: skip
    out["torso_pitch"] = {
        f"{k}_range_deg": _mean(np.ptp(v, axis=1)) for k, v in pr.items()
    } | {f"{k}_mean_deg": float(np.nanmean(v)) for k, v in pr.items()}
    out["hip_centre_rms_mm"] = {
        s: float(1e3 * np.sqrt(np.mean(np.sum((hj_f[s] - hj_m[s]) ** 2, 1))))
        for s in "LR"
    }
    per = meta["residuals"]["marker_error"]["per_marker_rms_mm"]
    out["residual_rms_mm"] = {
        reg: float(
            np.sqrt(
                np.mean(
                    [
                        per[k] ** 2
                        for k in per
                        if (k if reg == "pelvis" else k[1:]) in names
                    ]
                )
            )
        )
        for reg, names in REGIONS.items()
    }
    return out


PHASES = (10, 15, 20, 25, 30, 35, 40, 45, 50)
"""Gait-cycle percentages of the tabulated ankle moment."""
EARLY_SS = (15.0, 25.0)
LATE_SS = (35.0, 50.0)


def foot_extent(
    m: mujoco.MjModel, d: mujoco.MjData, side: str, fwd: np.ndarray
) -> tuple[float, float]:
    """Rear and front edge along *fwd* of a posed foot's contact geoms
    (:func:`~myosuite.core.trajectory_contacts.foot_bodies`) [m]."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    lo, hi = np.inf, -np.inf
    for b in tc.foot_bodies(m)["lr".index(side)]:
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


ID_LOWPASS_HZ = 6.0
"""Low-pass of the applied belt wrench in :func:`belt_inverse_dynamics` (the markers')."""
ID_JOINTS = (
    ("ankle_angle", "ank", 1.0),
    ("knee_angle", "kne", -1.0),
    ("hip_flexion", "hip", 1.0),
)
"""Model coordinate, Visual3D stem, sign to the model convention."""


def belt_inverse_dynamics(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    meta: dict[str, Any],
    subject: int,
    trial: int,
    markers: dict[str, np.ndarray],
    source: TrialFit | None = None,
) -> dict[str, Any]:
    """Inverse dynamics of a clip with each belt's measured force at its measured centre of pressure.

    The belt wrench (samples under :data:`~myosuite.integrations.vanderzee2022.CONTACT_N`
    zeroed, the centre of pressure carried forward at the belt speed like the root,
    low-passed at :data:`ID_LOWPASS_HZ`) acts on the calcaneus of its leg
    (:func:`~myosuite.biomechanics.joint_kinetics.kinematic_inverse_dynamics`). Per leg
    and joint (ankle, knee, hip; N m/kg, + dorsiflexion / flexion) the mean cycle is
    compared with the authors' Visual3D moments and powers of the same strides.
    Visual3D reports the ankle moment about the malleoli markers' midpoint, along the
    lab's lateral axis; the ankle's ``malleoli_*`` entries compare the clip's moment
    on the foot about that point (*markers*, the clip-frame tracks of
    :class:`TrialFit`; :func:`~myosuite.biomechanics.joint_kinetics.proximal_moment`)
    along the same axis. For a clip put on the default body (*source*: the subject-body
    fit), each centre of pressure keeps its place under the subject's calcaneus,
    carried onto the default body's (:func:`_carry`, divided by the foot's factor).

    Returns:
        ``residual_force_bw_rms`` (free joint, fore-aft / lateral / vertical) and per
        side ``r``/``l`` and joint ``ank``/``kne``/``hip``: ``moment_r``,
        ``moment_rmsd``, ``power_r``, ``power_rmsd``, ``peak_moment`` /
        ``v3d_peak_moment`` (ankle: most negative before 65 %; others: largest
        magnitude), ``peak_power`` / ``v3d_peak_power``, ``moment_35_50`` /
        ``v3d_moment_35_50``; the ankle also ``malleoli_moment_r``,
        ``malleoli_moment_rmsd``, ``malleoli_peak_moment``, ``malleoli_moment_35_50``.
    """
    import io  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from scipy.io import loadmat  # noqa: PLC0415

    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    rate = float(meta["frequency"])
    dt = 1.0 / rate
    t = np.arange(len(qpos)) * dt
    t0 = float(meta["header_time_frame0_s"])
    speed = float(meta["belt_speed_mps"])
    floor = float(meta["floor_height_m"])
    mass = float(m.body_mass.sum())
    raw = vdz.raw_trial(root, subject, trial)
    tf = np.arange(len(raw.force)) / raw.force_rate - t0
    wr = {}
    for k, side in enumerate("lr"):
        f = np.stack([np.interp(t, tf, raw.force[:, k, i]) for i in range(3)], 1)
        c = np.stack(
            [np.interp(t, tf, np.nan_to_num(raw.cop[:, k, i])) for i in range(3)], 1
        )
        tz = np.interp(t, tf, raw.free_moment[:, k])
        c[:, 0] += speed * t
        c[:, 2] -= floor  # the clip frame is the lab lowered by the floor height
        if source is not None:
            foot = f"calcn_{side}"
            scale = {foot: float(meta["subject_body"]["segment_factors"]["foot"])}
            c = _carry(
                {"c": c}, {"c": foot}, (source.model, source.qpos), (m, qpos), scale
            )["c"]
        load = f[:, 2] > vdz.CONTACT_N
        f[~load] = 0.0
        mom = np.cross(c, f)
        mom[:, 2] += np.where(load, tz, 0.0)
        wr[f"calcn_{side}"] = jk.lowpass(
            np.concatenate([f, mom], 1), rate, ID_LOWPASS_HZ
        )
    v = cc.finite_difference_velocity(m, qpos, dt)
    tau = jk.kinematic_inverse_dynamics(m, qpos, v, dt, wr)
    out: dict[str, Any] = {
        "residual_force_bw_rms": np.sqrt(
            (tau[:, :3] ** 2).mean(0) / (mass * cc.GRAVITY) ** 2
        ).tolist()
    }
    cpl = JointCouplings.from_model(m)
    with zipfile.ZipFile(root / vdz.LEVEL3_ZIP) as z:
        member = next(
            n for n in z.namelist() if n.endswith(f"p{subject}export_T{trial:02d}.mat")
        )
        lv = loadmat(io.BytesIO(z.read(member)), squeeze_me=True)
    t3 = np.arange(len(lv["l_ank_moment"])) / raw.marker_rate - t0
    for side in "rl":
        leg = "right" if side == "r" else "left"
        cyc = cc.gait_cycles(meta["gait_events_s"][f"{leg}_heel_strike"])
        rec = {}
        for coord, key, sgn in ID_JOINTS:
            j = f"{coord}_{side}"
            mo = cc.coordinate_moment(m, cpl, qpos, tau, j) / mass
            pw = mo * np.gradient(qpos[:, m.jnt_qposadr[m.joint(j).id]], dt)
            vm = np.asarray(lv[f"{side}_{key}_moment"], float)[:, 0] * sgn
            vp = np.asarray(lv[f"{side}_{key}_power"], float)
            vp = vp if vp.ndim == 1 else vp.sum(1)
            curves = {
                n: np.nanmean(cc.phase_curves(x, t, cyc), 0)
                for n, x in (
                    ("m", mo),
                    ("p", pw),
                    ("vm", np.interp(t, t3, vm)),
                    ("vp", np.interp(t, t3, vp)),
                )
            }
            mc, pc, vmc, vpc = curves["m"], curves["p"], curves["vm"], curves["vp"]

            def peak(x: np.ndarray, ankle: bool = key == "ank") -> float:
                return (
                    float(np.nanmin(x[:65]))
                    if ankle
                    else float(x[np.nanargmax(np.abs(x))])
                )

            rec[key] = {
                "moment_r": float(np.corrcoef(mc, vmc)[0, 1]),
                "moment_rmsd": float(np.sqrt(np.nanmean((mc - vmc) ** 2))),
                "power_r": float(np.corrcoef(pc, vpc)[0, 1]),
                "power_rmsd": float(np.sqrt(np.nanmean((pc - vpc) ** 2))),
                "peak_moment": peak(mc), "v3d_peak_moment": peak(vmc),
                "peak_power": float(np.nanmax(pc)), "v3d_peak_power": float(np.nanmax(vpc)),
                "moment_35_50": float(np.nanmean(mc[35:51])), "v3d_moment_35_50": float(np.nanmean(vmc[35:51])),
            }  # fmt: skip
            if key == "ank":
                S = side.upper()
                centre = 0.5 * (markers[f"{S}LML"] + markers[f"{S}MML"])
                pm = jk.proximal_moment(m, qpos, dt, f"talus_{side}", centre, wr)
                mal = np.nanmean(cc.phase_curves(-pm[:, 1] / mass, t, cyc), 0)
                rec[key] |= {
                    "malleoli_moment_r": float(np.corrcoef(mal, vmc)[0, 1]),
                    "malleoli_moment_rmsd": float(
                        np.sqrt(np.nanmean((mal - vmc) ** 2))
                    ),
                    "malleoli_peak_moment": peak(mal),
                    "malleoli_moment_35_50": float(np.nanmean(mal[35:51])),
                }
        out[side] = rec
    return out


def plate_check(fit: TrialFit, subject: int, trial: int, side: str) -> dict[str, Any]:
    """The clip's implied mid-stance centre of pressure and ankle moment against its belt.

    :func:`~myosuite.biomechanics.clip_consistency.midstance_plate_check` of one leg:
    the belt centre of pressure ahead of the malleoli midpoint and Visual3D's ankle
    moment (:func:`~myosuite.integrations.vanderzee2022.plate_stance`) against the
    clip's, on the trial's clock.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    plate = vdz.plate_stance(root, subject, trial, side)
    rate = float(fit.meta["frequency"])
    cop, ankle = cc.implied_cop_from_ankle(fit.model, fit.qpos, 1.0 / rate, side)
    t = float(fit.meta["header_time_frame0_s"]) + np.arange(len(fit.qpos)) / rate
    return cc.midstance_plate_check(plate, t, cop, ankle)


def trial_report(fit: TrialFit, subject: int, trial: int) -> dict[str, Any]:
    """Everything the clip tables need: clip-implied and belt kinetics, inverse dynamics, marker fidelity."""
    m, q, meta, st = fit.model, fit.qpos, fit.meta, fit.stance
    rep: dict[str, Any] = {"subject": f"p{subject}", "trial": trial,
                           "nominal_speed_mps": meta["belt_speed_nominal_mps"],
                           "belt_speed_mps": meta["belt_speed_mps"],
                           "clip_speed_mps": meta["residuals"]["root_speed_mps_fitted"],
                           "pelvis": meta["residuals"]["pelvis"],
                           "static_pose_deg": meta["residuals"]["static_pose_deg"],
                           "static_error_mm": meta["residuals"]["static_error_mm"],
                           "marker_error": {k: v for k, v in meta["residuals"]["marker_error"].items()},
                           "segment_factors": meta["subject_body"]["segment_factors"]}  # fmt: skip
    for s in "rl":
        clip = clip_kinetics(m, q, meta, st, s)
        belt = belt_kinetics(subject, trial, meta, s)
        rep[f"clip_{s}"] = clip
        rep[f"belt_{s}"] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in belt.items()
        }
    rep["inverse_dynamics"] = belt_inverse_dynamics(
        m, q, meta, subject, trial, fit.markers, fit.source
    )
    rep["plate_check"] = {s: plate_check(fit, subject, trial, s) for s in "rl"}
    if fit.source is not None:
        rep["plate_check_subject_body"] = {
            s: plate_check(fit.source, subject, trial, s) for s in "rl"
        }
    rep["fidelity"] = marker_fidelity(fit)
    return rep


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
    p.add_argument(
        "--subject-scaled", action="store_true",
        help="keep the clip on the subject body (default: put it on the default body)",
    )  # fmt: skip
    p.add_argument("--pelvis-marker-weight", type=float, default=MARKER_WEIGHTS["SACR"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--report", action="store_true",
        help="also write <clip>.report.json (belt kinetics, inverse dynamics, marker fidelity)",
    )  # fmt: skip
    args = p.parse_args(argv)
    MARKER_WEIGHTS.update(dict.fromkeys(PELVIS_CLUSTER, args.pelvis_marker_weight))
    fit = fit_details(
        args.subject, args.trial, args.out_dir, body=args.body, skip=args.skip,
        duration=args.duration, lowpass_hz=args.lowpass_hz, contact_fit=args.contact_fit,
        subject_scaled=args.subject_scaled,
    )  # fmt: skip
    m, qpos, meta, stance = fit.model, fit.qpos, fit.meta, fit.stance
    tag = "_contact" if args.contact_fit else ""
    out = args.out_dir / f"p{args.subject}_T{args.trial}{tag}.npz"
    save_refit(out, m, qpos, meta["frequency"], meta)
    np.save(out.with_suffix(".stance.npy"), stance)
    if args.report:
        rep = trial_report(fit, args.subject, args.trial)
        out.with_suffix(".report.json").write_text(
            json.dumps(rep, indent=1, default=lambda x: np.asarray(x, float).tolist())
        )
    print(json.dumps({"out": str(out), **meta["residuals"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
