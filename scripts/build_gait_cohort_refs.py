# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Build per-subject walking references from Van Criekinge 2023 and Schreiber 2019.

Writes derived files (they stay with the reference data, never in the repository)::

    python -I scripts/build_gait_cohort_refs.py --out <dir> [--refs <root>]

``<dir>/vancriekinge2023/subject_means.npz`` and ``<dir>/schreiber2019/subject_means.npz``
hold, per subject and side, the mean over the strides whose speed lies in each band of
:data:`BANDS` (and over all strides) of every curve on 101 stride points (0 % = that
side's initial contact) and of the per-stride ranges of motion; ``meta.json`` beside
each says what every key holds. :mod:`myosuite.biomechanics.gait_cohort` reads them.

Van Criekinge: curves straight from the stride-normalised structure (EMG ``<M>norm``,
PiG angles, kinetics on clean plate landings), plus the humerus angle in the thorax's
sagittal plane from the acromion (``SHO``) and lateral epicondyle (``ELB``) markers and
a thorax frame from ``C7``, ``T10``, ``CLAV``, ``STRN``.
Schreiber: demographics from ``participants.csv`` (the paper's table; the per-file
metadata disagree with it for several subjects); one right cycle per trial (right foot
strike to the next), EMG as the 50 ms
linear envelope over the subject's maximum across all its cycles, pelvis and thorax
angles from ISB frames of the markers and the humerus angle from the acromion
(``SIA``) and lateral epicondyle (``HLE``) markers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myosuite.biomechanics import segment_motion as sm  # noqa: E402
from myosuite.integrations import schreiber2019 as sch  # noqa: E402
from myosuite.integrations import vancriekinge2023 as vc  # noqa: E402

BANDS: dict[str, tuple[float, float]] = {"all": (0.0, 10.0), "band": (1.15, 1.35)}
"""Stride-speed bands [m/s]: ``band`` is the tracked walks' 1.20-1.30 m/s widened by
0.05 m/s on each side."""

MIN_STRIDES = 2
"""Strides a subject needs in a band for its mean to count."""

VC_VARS: dict[str, tuple[str, ...]] = {
    **{v: ("x", "y", "z") for v in ("HipAngles", "KneeAngles", "AnkleAngles",
       "PelvisAngles", "ThoraxAngles", "SpineAngles", "ShoulderAngles", "ElbowAngles",
       "HipMoment", "KneeMoment", "AnkleMoment", "GroundReactionForce")},
    **{v: ("n",) for v in ("HipPower", "KneePower", "AnklePower")},
    **{f"{m}norm": ("n",) for m in vc.EMG},
}  # fmt: skip
"""Van Criekinge variables kept, with their dimensions."""

ROM_KEYS = ("pelvis_tilt", "pelvis_obliquity", "pelvis_rotation", "thorax_tilt",
            "thorax_obliquity", "thorax_rotation", "arm_swing", "elbow")  # fmt: skip


def _band_means(
    values: dict[str, np.ndarray], speed: np.ndarray
) -> dict[str, dict[str, np.ndarray]]:
    """Per band, the NaN-mean over the strides in the band (NaN if fewer than MIN_STRIDES)."""
    out = {}
    for b, (lo, hi) in BANDS.items():
        sel = (speed >= lo) & (speed <= hi)
        out[b] = {}
        for k, v in values.items():
            ok = sel & ~np.all(np.isnan(v.reshape(len(v), -1)), axis=1)
            out[b][k] = (
                np.nanmean(v[ok], 0)
                if ok.sum() >= MIN_STRIDES
                else np.full(v.shape[1:], np.nan)
            )
        out[b]["n_strides"] = np.array(float(sel.sum()))
        out[b]["speed_m_s"] = np.array(
            float(np.nanmean(speed[sel])) if sel.any() else np.nan
        )
    return out


def _vc_arm_swing(mat: Any, i: int, side: str) -> np.ndarray:
    """``(strides, 1001)`` humerus angle in the thorax sagittal plane [deg], strides cut on *side*
    (NaN if a marker is missing)."""
    need = [("B", k) for k in ("C7", "T10", "CLAV", "STRN")] + [
        (side, "SHO"),
        (side, "ELB"),
    ]
    if not all(vc.has(mat, i, side, b, k) for b, k in need):
        return np.full((len(vc.strides(mat, i, side).stride_s), vc.POINTS), np.nan)
    pts = {k: np.stack([vc.curves(mat, i, side, "B", k, d) for d in "xyz"], -1)
           for k in ("C7", "T10", "CLAV", "STRN")}  # fmt: skip
    thorax = sm.thorax_frame_markers(pts["C7"], pts["T10"], pts["CLAV"], pts["STRN"])
    sho, elb = (np.stack([vc.curves(mat, i, side, side, k, d) for d in "xyz"], -1)
                for k in ("SHO", "ELB"))  # fmt: skip
    return sm.humerus_flexion(sho, elb, thorax)


def build_vancriekinge(root: Path, out: Path) -> dict[str, Any]:
    """Per-subject band means of the Van Criekinge cohort."""
    mat = vc.open_mat(root)
    subs = vc.subjects(mat)
    rec: dict[str, list] = {}
    for s in subs:
        for side in "LR":
            st = vc.strides(mat, s.index, side)
            vals = {f"{v}/{d}": vc.resample(vc.curves(mat, s.index, side, side, v, d))
                    for v, dims in VC_VARS.items() for d in dims}  # fmt: skip
            arm = _vc_arm_swing(mat, s.index, side)
            vals["ArmSwingMarkers/n"] = vc.resample(arm)
            rom = {}
            for seg, var in (("pelvis", "PelvisAngles"), ("thorax", "ThoraxAngles")):
                for d, ang in zip("xyz", ("tilt", "obliquity", "rotation")):
                    rom[f"{seg}_{ang}"] = np.ptp(
                        vc.curves(mat, s.index, side, side, var, d), 1
                    )
            rom["arm_swing"] = np.ptp(
                vc.curves(mat, s.index, side, side, "ShoulderAngles", "x"), 1
            )
            rom["arm_swing_markers"] = np.ptp(arm, 1)
            rom["elbow"] = np.ptp(
                vc.curves(mat, s.index, side, side, "ElbowAngles", "x"), 1
            )
            vals.update({f"rom/{k}": v for k, v in rom.items()})
            vals["stride_s"] = st.stride_s
            vals["toe_off_pct"] = st.toe_off_pct
            for b, means in _band_means(vals, st.speed_m_s).items():
                for k, v in means.items():
                    rec.setdefault(f"{b}/{side}/{k}", []).append(v)
    arrays = {k: np.stack(v) for k, v in rec.items()}
    arrays.update(code=np.array([s.code for s in subs]), age=np.array([s.age for s in subs]),
                  male=np.array([s.male for s in subs]),
                  height_m=np.array([s.height_m for s in subs]),
                  mass_kg=np.array([s.mass_kg for s in subs]),
                  leg_length_m=np.array([s.leg_length_m for s in subs]))  # fmt: skip
    d = out / "vancriekinge2023"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "subject_means.npz", **arrays)
    meta = {
        "source": "Van Criekinge et al. 2023 Sci Data 10:852, figshare 10.6084/m9.figshare.c.6503791 (CC BY 4.0); "
                  "MAT_normalizedData_AbleBodiedAdults_v06-03-23",
        "keys": "<band>/<side>/<Variable>/<dim>: (S, 101) subject mean over the band's strides, strides cut "
                "on <side>'s initial contact, body side <side>; <band>/<side>/rom/<name>: (S,) mean per-stride "
                "range [deg]; n_strides, speed_m_s, stride_s, toe_off_pct: (S,); NaN where the subject has "
                f"fewer than {MIN_STRIDES} strides with data in the band",
        "bands_m_s": BANDS, "variables": VC_VARS,
        "units": "angles deg (PiG); moments N m/kg; powers W/kg; GroundReactionForce N/kg (as stored); "
                 "EMG <M>norm: envelope over its max across the subject's strides; ArmSwingMarkers: humerus "
                 "(SHO->ELB) angle in the thorax (C7, T10, CLAV, STRN) sagittal plane, deg, positive forward",
        "rom": "max - min per stride: PiG PelvisAngles / ThoraxAngles x (tilt), y (obliquity), z (rotation); "
               "arm_swing ShoulderAngles x; arm_swing_markers the marker humerus angle; elbow ElbowAngles x",
    }  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"n_subjects": len(subs)}


def _schreiber_cycle(t: sch.TrialData) -> dict[str, Any] | None:
    """Curves and ranges of the trial's right cycle (None if it is incomplete)."""
    cyc = sch.right_cycle(t)
    if cyc is None:
        return None
    t0, t1, off = cyc
    mk = t.markers
    fr = np.arange(len(mk["L_IAS"])) / t.marker_hz
    q = np.linspace(t0, t1, 101)
    if q[-1] > fr[-1] + 1e-9:
        return None

    def interp(k: str) -> np.ndarray:
        """Marker *k* on the cycle's 101 points (NaN if the trial lacks it)."""
        if k not in mk:
            return np.full((len(q), 3), np.nan)
        return np.stack([np.interp(q, fr, mk[k][:, j]) for j in range(3)], -1)

    pelvis = sm.pelvis_frame_markers(
        *(interp(k) for k in ("L_IAS", "R_IAS", "L_IPS", "R_IPS"))
    )
    thorax = sm.thorax_frame_markers(
        *(interp(k) for k in ("CV7", "TV10", "SXS", "SJN"))
    )
    walk = sm.walking_frame(pelvis[:, :, 0].mean(0))
    pa, ta = sm.segment_angles(pelvis, walk), sm.segment_angles(thorax, walk)
    arm = {s: sm.humerus_flexion(interp(f"{s}_SIA"), interp(f"{s}_HLE"), thorax)
           for s in "LR"}  # fmt: skip
    ta_ = np.arange(len(t.emg["TA"])) / t.analog_hz
    emg = np.stack([np.interp(q, ta_, sch.emg_envelope(t.emg[c], t.analog_hz))
                    for c in sch.EMG.values()], -1)  # fmt: skip
    out = {"speed_m_s": sch.cycle_speed(t, t0, t1), "stride_s": t1 - t0,
           "toe_off_pct": (off - t0) / (t1 - t0) * 100.0, "emg": emg,
           "pelvis_angles": pa, "thorax_angles": ta, "arm_R": arm["R"], "arm_L": arm["L"]}  # fmt: skip
    for k, a in (("pelvis", pa), ("thorax", ta)):
        for j, n in enumerate(sm.ANGLES):
            out[f"rom/{k}_{n}"] = float(np.ptp(a[:, j]))
    out["rom/arm_swing_R"], out["rom/arm_swing_L"] = (
        float(np.ptp(arm[s])) for s in "RL"
    )
    # np.ptp propagates NaN, so a missing marker leaves NaN ranges, not zeros.
    return out


def build_schreiber(root: Path, out: Path) -> dict[str, Any]:
    """Per-trial right cycles and per-subject band means of the Schreiber cohort."""
    cycles, skipped = [], []
    meta_s: dict[str, dict[str, float]] = {}
    for tr in sch.trials(root):
        try:
            t = sch.read_trial(tr.path)
            c = _schreiber_cycle(t)
        except (ValueError, KeyError) as e:
            skipped.append(f"{tr.path.name}: {e}")
            continue
        if c is None:
            skipped.append(f"{tr.path.name}: incomplete right cycle")
            continue
        c.update(subject=tr.subject, condition=tr.condition, trial=tr.number)
        cycles.append(c)
        meta_s[tr.subject] = {
            "age": t.age,
            "male": t.male,
            "mass_kg": t.mass_kg,
            "height_m": t.height_m,
        }
    table = sch.read_participants(root)
    for k, p in table.items():
        if k in meta_s:
            meta_s[k] = {
                "age": p.age,
                "male": p.male,
                "mass_kg": p.mass_kg,
                "height_m": p.height_m,
            }
    subs = sorted(meta_s)
    subj = np.array([c["subject"] for c in cycles])
    emg = np.stack([c["emg"] for c in cycles])
    for s in subs:
        sel = subj == s
        emg[sel] /= np.nanmax(emg[sel], axis=(0, 1), keepdims=True)
    for c, e in zip(cycles, emg):
        c["emg"] = e
    speed = np.array([c["speed_m_s"] for c in cycles])
    keys = [k for k in cycles[0] if k not in ("subject", "condition", "trial")]
    rec: dict[str, list] = {}
    for s in subs:
        sel = subj == s
        vals = {
            k: np.array([c[k] for c, m in zip(cycles, sel) if m], dtype=float)
            for k in keys
        }
        for b, means in _band_means(vals, speed[sel]).items():
            for k, v in means.items():
                rec.setdefault(f"{b}/R/{k}", []).append(v)
    arrays = {k: np.stack(v) for k, v in rec.items()}
    arrays.update(code=np.array(subs), age=np.array([meta_s[s]["age"] for s in subs]),
                  male=np.array([meta_s[s]["male"] for s in subs]),
                  height_m=np.array([meta_s[s]["height_m"] for s in subs]),
                  mass_kg=np.array([meta_s[s]["mass_kg"] for s in subs]),
                  cycle_subject=subj, cycle_condition=np.array([c["condition"] for c in cycles]),
                  cycle_speed_m_s=speed,
                  cycle_stride_s=np.array([c["stride_s"] for c in cycles]))  # fmt: skip
    d = out / "schreiber2019"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "subject_means.npz", **arrays)
    meta = {
        "source": "Schreiber & Moissenet 2019 Sci Data 6:111, figshare 10.6084/m9.figshare.7734767 (CC BY 4.0)",
        "keys": "<band>/R/<name>: subject mean over the band's right cycles (one per trial, right foot strike "
                "to the next); emg (S, 101, 8) in channel order " + ", ".join(sch.EMG.values()) + "; "
                "pelvis_angles / thorax_angles (S, 101, 3) tilt, obliquity, rotation [deg] (ISB marker frames in "
                "the stride's mean pelvis heading); arm_R / arm_L (S, 101) humerus (SIA->HLE) angle in the thorax "
                "sagittal plane [deg]; rom/<name> (S,) per-cycle max - min; cycle_* per-cycle speed, condition",
        "emg": "|x - mean| through a 50 ms centred moving average, over the subject's maximum across all its cycles",
        "bands_m_s": BANDS, "skipped": skipped,
    }  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return {"n_subjects": len(subs), "n_cycles": len(cycles), "n_skipped": len(skipped)}


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--refs", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--only", choices=("vancriekinge2023", "schreiber2019"), default=None
    )
    a = p.parse_args(argv)
    refs = a.refs or biomech_refs_root()
    if a.only in (None, "schreiber2019"):
        print(
            "schreiber2019", build_schreiber(sch.dataset_root(refs), a.out), flush=True
        )
    if a.only in (None, "vancriekinge2023"):
        print(
            "vancriekinge2023",
            build_vancriekinge(vc.dataset_root(refs), a.out),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
