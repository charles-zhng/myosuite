# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Walking cohort references: EMG shape and timing on both sides, trunk and arm motion.

Reads the per-subject means written by ``scripts/build_gait_cohort_refs.py`` (Van
Criekinge 2023, Schreiber 2019; derived data kept with the reference data) and scores a
model's cycle curves and ranges of motion against the subjects of one speed band, age
range and sex, with the between-person ceiling: every subject scored against the others
with the same functions (:mod:`myosuite.biomechanics.emg_cohort`).

The model side is source-agnostic: :func:`anatomical_frames` turns a rollout's ``qpos``
into segment frames (anterior, left, superior) with the body's own axes at ``qpos0``
taken as anatomical (the bodies stand facing +x, left +y, z up there), and
:func:`model_motion` gives per-stride pelvis and thorax ranges and arm swing with the
same definitions as the marker side (:mod:`myosuite.biomechanics.segment_motion`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.biomechanics import emg_cohort as ec
from myosuite.biomechanics import segment_motion as sm

EMG_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "vancriekinge2023": {
        "GAS": ("gasmed", "gaslat"), "RF": ("recfem", "rectfem"), "VL": ("vaslat",),
        "BF": ("bflh",), "ST": ("semiten",), "TA": ("tibant",),
        "ERS": tuple(f"LTpT_{s}" for s in ("T9", "T10", "T11", "T12", "R9", "R10", "R11", "R12"))
        + tuple(f"LTpL_L{i}" for i in range(1, 6)),
    },
    "schreiber2019": {
        "GMAX": ("glmax1", "glmax2", "glmax3"), "GMED": ("glmed1", "glmed2", "glmed3"),
        "RF": ("recfem", "rectfem"), "VM": ("vasmed",), "ST": ("semiten",),
        "GM": ("gasmed",), "SOL": ("soleus",), "TA": ("tibant",),
    },
}  # fmt: skip
"""Cohort channel -> model muscles (side suffix added), averaged weighted by maximum
isometric force. Van Criekinge's gastrocnemius site does not name a head, so both heads
enter. ERS: the longissimus thoracis fascicles that run past the upper lumbar spine
(pars thoracis from T9-T12 and ribs 9-12, pars lumborum L1-L5), the muscle under a
SENIAM erector spinae electrode two finger widths lateral of L1 (the dataset does not
give the level)."""

CHANNELS: dict[str, tuple[str, ...]] = {
    "vancriekinge2023": ("GAS", "RF", "VL", "BF", "ST", "TA", "ERS"),
    "schreiber2019": ("GMAX", "GMED", "RF", "VM", "ST", "GM", "SOL", "TA"),
}
"""Channel order in each cohort's ``emg`` arrays."""

MOTION_CURVES: dict[str, dict[str, tuple[str, int | None]]] = {
    "vancriekinge2023": {
        **{f"pelvis_{a}": (f"PelvisAngles/{d}", None) for a, d in zip(sm.ANGLES, "xyz")},
        **{f"thorax_{a}": (f"ThoraxAngles/{d}", None) for a, d in zip(sm.ANGLES, "xyz")},
        "arm_swing": ("ArmSwingMarkers/n", None),
        "arm_swing_pig": ("ShoulderAngles/x", None),
    },
    "schreiber2019": {
        **{f"pelvis_{a}": ("pelvis_angles", j) for j, a in enumerate(sm.ANGLES)},
        **{f"thorax_{a}": ("thorax_angles", j) for j, a in enumerate(sm.ANGLES)},
        "arm_swing_R": ("arm_R", None),
        "arm_swing_L": ("arm_L", None),
    },
}  # fmt: skip
"""Motion name -> (stored curve, column) per cohort. Van Criekinge's ``arm_swing`` is the
marker humerus angle of the stride side's arm; ``arm_swing_pig`` the PiG shoulder
flexion angle (informational: a different humerus axis)."""


@dataclass(frozen=True)
class Cohort:
    """Per-subject means of one cohort (``subject_means.npz``)."""

    name: str
    arrays: dict[str, np.ndarray]

    @property
    def n(self) -> int:
        """Number of subjects."""
        return len(self.arrays["code"])

    def get(self, band: str, side: str, key: str) -> np.ndarray:
        """``<band>/<side>/<key>`` for every subject."""
        return self.arrays[f"{band}/{side}/{key}"]


def load_cohort(name: str, path: Path) -> Cohort:
    """Load ``subject_means.npz`` of cohort *name* (``vancriekinge2023`` or ``schreiber2019``)."""
    with np.load(path, allow_pickle=False) as z:
        return Cohort(name, {k: z[k] for k in z.files})


def select(
    c: Cohort, band: str = "band", side: str = "R", ages: tuple[float, float] = (20.0, 45.0),
    male: bool | None = None,
) -> np.ndarray:  # fmt: skip
    """Subjects of the age range (and sex) with a mean in *band* on *side*."""
    a = c.arrays
    ok = (a["age"] >= ages[0]) & (a["age"] <= ages[1])
    ok &= np.isfinite(c.get(band, side, "stride_s"))
    if male is not None:
        ok &= a["male"] == male
    return ok


def emg_curves(c: Cohort, band: str, side: str, channel: str) -> np.ndarray:
    """``(S, 101)`` subject-mean EMG of *channel* (NaN rows where the subject has none)."""
    if c.name == "vancriekinge2023":
        return c.get(band, side, f"{channel}norm/n")
    return c.get(band, side, "emg")[:, :, CHANNELS[c.name].index(channel)]


def motion_ranges(c: Cohort, band: str, side: str) -> dict[str, np.ndarray]:
    """``name -> (S,)`` range (max - min) of each subject's mean stride curve [deg].

    The range of the mean curve, as in Van Criekinge et al. 2024 (it reproduces their
    Table 2 for the 21-39 year olds to within 0.15 deg).
    """
    out = {}
    for name, (key, col) in MOTION_CURVES[c.name].items():
        x = c.get(band, side, key)
        x = x if col is None else x[..., col]
        out[name] = np.ptp(x, axis=1)
    return out


def score_shape(
    curve: np.ndarray, subjects: np.ndarray, cycle_s: float, threshold: float = 0.3
) -> dict[str, Any]:
    """Peak-normalised shape and timing of a ``(101,)`` curve against ``(S, 101)`` subjects.

    Returns the :func:`~myosuite.biomechanics.emg_cohort.score_curve` measures (without
    the burst lists), the band-of-subjects reference bursts, the leave-one-out ceiling
    (median and 5th-95th percentile of ``r``, ``|lag_ms|``, ``max_onset_offset_ms``; pass
    fractions) and the model's percentile among the subjects' leave-one-out ``r``.
    """
    subj = ec.peak_normalize(subjects[np.all(np.isfinite(subjects), 1)])
    b = ec.band(subj)
    s = ec.score_curve(ec.peak_normalize(curve), b, cycle_s, threshold)
    loo = ec.leave_one_out(subj, cycle_s, threshold=threshold)
    ceil = {
        k: ec.summarize([x[k] for x in loo])
        for k in ("r", "max_onset_offset_ms", "in_band")
    }
    ceil["abs_lag_ms"] = ec.summarize([abs(x["lag_ms"]) for x in loo])
    ceil["frac_lag_within_tol"] = float(np.mean([x["lag_within_tol"] for x in loo]))
    ceil["frac_timing_within_tol"] = float(
        np.mean([x["timing_within_tol"] for x in loo])
    )
    out = {k: v for k, v in s.items() if k not in ("bursts", "burst_timing")}
    out.update(model_bursts=s["bursts"], n_subjects=len(subj), ceiling=ceil,
               model_r_percentile=float(np.mean([x["r"] < s["r"] for x in loo]) * 100.0))  # fmt: skip
    return out


def burst_spread(
    subjects: np.ndarray, threshold: float = 0.3
) -> list[dict[str, float]]:
    """On/off timing of the cohort-mean bursts with the between-person spread [% cycle].

    Each subject's bursts are paired with the mean curve's (:func:`emg_cohort.match_bursts`);
    returns per mean burst its onset and offset, and the median and 5th-95th percentile
    of the subjects' paired onset and offset differences.
    """
    subj = ec.peak_normalize(subjects[np.all(np.isfinite(subjects), 1)])
    ref = ec.bursts(subj.mean(0), threshold)
    diffs = [ec.match_bursts(ec.bursts(s, threshold), ref) for s in subj]
    out = []
    for k, (on, off) in enumerate(ref):
        d_on = [d[k]["d_on_pct"] for d in diffs]
        d_off = [d[k]["d_off_pct"] for d in diffs]
        out.append({"on_pct": on, "off_pct": off, "d_on_pct": ec.summarize(d_on),
                    "d_off_pct": ec.summarize(d_off)})  # fmt: skip
    return out


def score_value(value: float, subjects: np.ndarray) -> dict[str, float]:
    """A model scalar against subject values: mean, SD, z-score, percentile, within 2 SD."""
    v = np.asarray(subjects, dtype=float)
    v = v[np.isfinite(v)]
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    return {"model": float(value), "mean": mean, "sd": sd, "n": int(len(v)),
            "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "z": (float(value) - mean) / sd, "percentile": float(np.mean(v < value) * 100.0),
            "within_2sd": bool(abs(float(value) - mean) <= 2.0 * sd)}  # fmt: skip


def side_cycles(
    heel_strikes: np.ndarray, skip_s: float = 1.0, lo_s: float = 0.6, hi_s: float = 2.0
) -> np.ndarray:
    """``(K, 2)`` cycles between consecutive heel strikes lasting ``lo_s``-``hi_s`` s."""
    hs = np.sort(np.asarray(heel_strikes, dtype=float))
    c = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    d = c[:, 1] - c[:, 0]
    return c[(c[:, 0] >= skip_s) & (d >= lo_s) & (d <= hi_s)]


def anatomical_frames(
    model: Any, qpos: np.ndarray, bodies: tuple[str, ...]
) -> dict[str, Any]:
    """Segment frames and origins of *bodies* over a rollout.

    Args:
        model: Compiled ``mujoco.MjModel`` of the rollout's body.
        qpos: ``(T, nq)`` generalised positions.
        bodies: Body names.

    Returns:
        ``name -> (frames (T, 3, 3), origins (T, 3))``; frames are the body rotation
        times its transpose at ``qpos0`` (anterior, left, superior columns).
    """
    import mujoco  # noqa: PLC0415

    d = mujoco.MjData(model)
    ids = [model.body(b).id for b in bodies]
    d.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, d)
    r0 = {b: d.xmat[i].reshape(3, 3).copy() for b, i in zip(bodies, ids)}
    frames = {b: np.empty((len(qpos), 3, 3)) for b in bodies}
    pos = {b: np.empty((len(qpos), 3)) for b in bodies}
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        for b, i in zip(bodies, ids):
            frames[b][t] = d.xmat[i].reshape(3, 3) @ r0[b].T
            pos[b][t] = d.xpos[i]
    return {b: (frames[b], pos[b]) for b in bodies}


def model_motion(
    seg: dict[str, Any], t: np.ndarray, cycles: np.ndarray
) -> dict[str, np.ndarray]:
    """Cycle curves of pelvis and thorax angles and arm swing [deg].

    Args:
        seg: :func:`anatomical_frames` of ``pelvis``, ``torso``, ``humerus_{r,l}`` and
            ``ulna_{r,l}`` (humerus from the shoulder to the elbow joint centre).
        t: ``(T,)`` times [s].
        cycles: ``(K, 2)`` cycles [s]; each is taken in the walking frame of its mean
            pelvis heading.

    Returns:
        ``name -> (K, 101)`` for ``pelvis_<angle>``, ``thorax_<angle>`` and
        ``arm_swing_R`` / ``arm_swing_L`` (humerus angle in the thorax sagittal plane).
    """
    pel, tho = seg["pelvis"][0], seg["torso"][0]
    out: dict[str, list] = {}
    for t0, t1 in cycles:
        sel = (t >= t0) & (t <= t1)
        q = np.linspace(t0, t1, 101)
        walk = sm.walking_frame(pel[sel, :, 0].mean(0))
        curves = {}
        for name, fr in (("pelvis", pel), ("thorax", tho)):
            a = sm.segment_angles(fr[sel], walk)
            curves.update({f"{name}_{n}": a[:, j] for j, n in enumerate(sm.ANGLES)})
        for s in "rl":
            curves[f"arm_swing_{s.upper()}"] = sm.humerus_flexion(
                seg[f"humerus_{s}"][1][sel], seg[f"ulna_{s}"][1][sel], tho[sel]
            )
        for k, v in curves.items():
            out.setdefault(k, []).append(np.interp(q, t[sel], v))
    return {k: np.asarray(v) for k, v in out.items()}


def curve_ranges(curves: dict[str, np.ndarray]) -> dict[str, float]:
    """Range of the cycle-mean curve of each ``(K, 101)`` entry [deg]."""
    return {k: float(np.ptp(v.mean(0))) for k, v in curves.items()}


SEGMENT_BODIES = ("pelvis", "torso", "humerus_r", "ulna_r", "humerus_l", "ulna_l")
"""Bodies :func:`model_motion` needs."""

SEXES: dict[str, bool | None] = {"all": None, "M": True, "F": False}

MIN_SUBJECTS = 5
"""Fewest subjects a reference group needs to be scored against."""


def model_emg_curve(
    r: dict[str, Any], cycles: np.ndarray, muscles: tuple[str, ...], side: str,
    signal: str = "activation",
) -> tuple[np.ndarray | None, list[str]]:  # fmt: skip
    """Cycle-mean ``(101,)`` force-weighted *signal* of *muscles* + ``_<side>`` (``r``/``l``)."""
    names = [str(n) for n in r["muscle_names"]]
    idx = [names.index(f"{m}_{side}") for m in muscles if f"{m}_{side}" in names]
    if not idx or not len(cycles):
        return None, []
    fmax = np.asarray(r["max_isometric_force"], dtype=float)[idx]
    x = np.asarray(r[signal], dtype=float)[:, idx] @ (fmax / fmax.sum())
    return ec.cycle_curves(x, np.asarray(r["time"]), cycles)[:, :, 0].mean(0), [
        names[i] for i in idx
    ]


def score_rollout(
    r: dict[str, Any], cohorts: dict[str, Cohort], model: Any, band: str = "band",
    ages: tuple[float, float] = (20.0, 45.0), skip_s: float = 1.0,
) -> dict[str, Any]:  # fmt: skip
    """EMG shape and timing (both sides where the cohort has them), pelvis and thorax
    ranges and arm swing of one rollout against each cohort, overall and by sex.

    Args:
        r: Rollout (``rollout_record.load_rollout``).
        cohorts: Name -> :class:`Cohort`.
        model: The rollout's compiled body (for :func:`anatomical_frames`).
        band: Speed band of the reference subjects.
        ages: Age range of the reference subjects [y].
        skip_s: Model cycles starting earlier are dropped [s].

    Returns:
        ``emg`` and ``rom``: ``"<cohort>/<side>/<name>/<sex>"`` -> :func:`score_shape` /
        :func:`score_value` result; ``model_rom`` per side; cycle counts.
    """
    t = np.asarray(r["time"])
    cyc = {s: side_cycles(r[f"heel_strike_{s.lower()}"], skip_s) for s in "RL"}
    seg = anatomical_frames(model, np.asarray(r["qpos"]), SEGMENT_BODIES)
    motion = {s: model_motion(seg, t, c) for s, c in cyc.items() if len(c)}
    out: dict[str, Any] = {
        "n_cycles": {s: int(len(c)) for s, c in cyc.items()},
        "model_rom": {s: curve_ranges(m) for s, m in motion.items()}, "emg": {}, "rom": {},
    }  # fmt: skip
    for cn, c in cohorts.items():
        for side in "LR" if cn == "vancriekinge2023" else "R":
            if side not in motion:
                continue
            for ch, muscles in EMG_MAP[cn].items():
                curve, used = model_emg_curve(r, cyc[side], muscles, side.lower())
                if curve is None:
                    continue
                for sx, male in SEXES.items():
                    sel = select(c, band, side, ages, male)
                    subj = emg_curves(c, band, side, ch)[sel]
                    subj = subj[np.all(np.isfinite(subj), 1)]
                    if len(subj) < MIN_SUBJECTS:
                        continue
                    cycle_s = float(np.nanmean(c.get(band, side, "stride_s")[sel]))
                    s = score_shape(curve, subj, cycle_s)
                    s["muscles"] = used
                    out["emg"][f"{cn}/{side}/{ch}/{sx}"] = s
            ranges = motion_ranges(c, band, side)
            for sx, male in SEXES.items():
                sel = select(c, band, side, ages, male)
                for key, vals in ranges.items():
                    v = vals[sel]
                    if np.isfinite(v).sum() < MIN_SUBJECTS:
                        continue
                    mkey = (
                        f"arm_swing_{side}"
                        if key in ("arm_swing", "arm_swing_pig")
                        else key
                    )
                    out["rom"][f"{cn}/{side}/{key}/{sx}"] = score_value(
                        out["model_rom"][side][mkey], v
                    )
    return out
