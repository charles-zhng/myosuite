# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Treadmill walking with metabolic cost of Koelewijn, Heinrich & van den Bogert 2019.

*PLoS ONE* 14:e0222037; data doi:10.5281/zenodo.1973799 (CC BY 4.0). Twelve young
adults walked seven minutes each at 0.8 and 1.3 m/s on -8, 0 and +8 % grade on an
instrumented split-belt treadmill (Forcelink R-Mill), with 27 markers (Motion Analysis
Cortex) and breath-by-breath indirect calorimetry (COSMED K4b2). The data are not
distributed with MyoSuite; they live under ``$MYOSUITE_BIOMECH_REFS/gait/koelewijn2019``
(see its ``README.md``): ``archives/`` as published and ``raw/Raw_Data/Raw Data/``
extracted from ``Raw_Data.zip``.

Files read here (all checked on the data, see ``test_koelewijn2019.py``):

- ``Subject<N>/Subject<N>_trial<T>.txt``: D-Flow export, tab separated, one row per
  100 Hz frame (use ``FrameNumber``; ``TimeStamp`` jitters). Marker columns
  ``<name>.Pos{X,Y,Z}`` [m] and per plate ``FP{1,2}.{Cop,For,Mom}{X,Y,Z}``. The lab
  frame has +X to the subject's right, +Y up and +Z backward (the toe markers lead the
  heel markers toward -Z; the stance feet move toward +Z at the belt speed). Plate 1
  is under the left foot, plate 2 under the right. ``For`` is the reaction on the
  subject [N] (vertical positive; fore-aft backward in early stance); ``Cop`` is the
  point where the force's line of action meets the plane ``Y = 0`` [m] (``CopY`` is 0,
  ``CopX = MomZ / ForY`` and ``CopZ = -MomX / ForY``); ``MomY`` is exported as zero,
  so the vertical free moment is not available. A marker that drops out keeps its last
  value (repeated samples), which :func:`raw_trial` turns into NaN.
  From subject 3 on the files also carry five treadmill markers ``T1``-``T5``.
- ``Subject<N>/Trial<T>_unloaded<k>.txt``: plate data of the treadmill running empty
  at the trial's speed and grade, ``Trial<T>_acc_{loaded,unloaded}<k>.txt``: treadmill
  accelerometers (inertial compensation; not used for level trials).
- ``SubjectInfo.xlsx``: age, reported mass and length, sex, mean plate load of the two
  level trials [N] and the mass from it [kg]. Subject 4 has no row (12 participants).
- ``archives/MetRate_subject<N>.mat``: ``MetRate.rest`` and ``MetRate.{walk,slow}.
  {level,positive,negative}`` [W/kg]: gross metabolic rate (Weir/Brockway,
  ``W = 4.184 / 60 (3.972 + 1.078 R) VO2`` with VO2 in mL/min/kg; the first 30 s of
  rest and 3 min of walking dropped). ``walk`` is 1.3 m/s, ``slow`` 0.8 m/s.
- ``archives/MetabolicCostData.mat``: ``MetCost.Subject<k>.<model>.<speed>.<grade>``
  [J/kg/m]; ``Experiment`` is the measured net cost of transport (rest subtracted,
  divided by the nominal speed). Subjects are numbered 1-12 there, the participants in
  order without subject 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MARKER_HZ = 100.0
"""Frame rate of markers and plates [Hz]."""
RAW_DIR = Path("raw") / "Raw_Data" / "Raw Data"
ARCHIVES = Path("archives")
SUBJECTS: tuple[int, ...] = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13)
"""The twelve participants (subject 4 has no ``SubjectInfo`` row and no metabolic data)."""
TRIALS: dict[int, tuple[float, float]] = {
    1: (1.3, 0.0),
    2: (0.8, 0.0),
    3: (1.3, 8.0),
    4: (0.8, 8.0),
    5: (1.3, -8.0),
    6: (0.8, -8.0),
}
"""Trial -> (nominal belt speed m/s, grade %) (``Readme.docx``)."""
SPEED_KEYS = {1.3: "walk", 0.8: "slow"}
GRADE_KEYS = {0.0: "level", 8.0: "positive", -8.0: "negative"}
MARKERS: tuple[str, ...] = (
    "T10", "SACR", "NAVE", "XYPH", "STRN", "LASIS", "RASIS", "LPSIS", "RPSIS",
    "LGTRO", "FLTHI", "LLEK", "LATI", "LLM", "LHEE", "LTOE", "LMT5",
    "RGTRO", "FRTHI", "RLEK", "RATI", "RLM", "RHEE", "RTOE", "RMT5", "RACR", "LACR",
)  # fmt: skip
"""Body markers (``S1 Table`` of the paper; the shoulders are exported as ``*ACR``)."""
LAB_TO_MODEL = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
"""Rotation of lab vectors into the model's frame (x forward, y left, z up)."""
BELT_SIDES = ("left", "right")
"""Plates 1 and 2."""
CONTACT_N = 50.0
"""Vertical-force threshold of a foot contact [N] (as van der Zee's)."""
FORCE_LOWPASS_HZ = 15.0
"""Default low-pass of plate forces before the contact threshold [Hz]."""


def dataset_root(refs: Path) -> Path:
    """The Koelewijn folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "koelewijn2019"


def trial_path(root: Path, subject: int, trial: int) -> Path:
    """Marker and plate file of a walking trial."""
    return (
        Path(root)
        / RAW_DIR
        / f"Subject{subject}"
        / f"Subject{subject}_trial{trial}.txt"
    )


@dataclass(frozen=True)
class RawTrial:
    """Markers and plate forces of one trial, in the model's frame.

    Same fields as :class:`~myosuite.integrations.vanderzee2022.RawTrial`, so the
    force-only helpers there apply.

    Attributes:
        subject: Subject code (``s<N>``).
        trial: Trial number.
        marker_names: Marker labels (body markers, then treadmill markers if present).
        markers: ``(T, M, 3)`` positions [m] (NaN where the export held a dropped marker).
        marker_rate: Frame rate [Hz].
        force: ``(T, 2, 3)`` reaction on the subject of the left and right plate [N],
            zeroed on each plate's unloaded samples.
        cop: ``(T, 2, 3)`` centre of pressure on the plane ``Y = 0`` [m] (NaN where the
            plate carries under :data:`CONTACT_N`).
        free_moment: ``(T, 2)`` zeros (the export holds no free moment).
        force_rate: Plate sample rate [Hz].
        surface_above_origin: Height of the plane of the centre of pressure above the
            lab origin [m] (0).
        frame0: First ``FrameNumber`` of the file.
        zero_offset: ``(2, 5)`` channel offsets removed per plate (``ForX, ForY, ForZ``
            [N], ``MomX, MomZ`` [N m], lab frame).
    """

    subject: str
    trial: int
    marker_names: tuple[str, ...]
    markers: np.ndarray
    marker_rate: float
    force: np.ndarray
    cop: np.ndarray
    free_moment: np.ndarray
    force_rate: float
    surface_above_origin: float
    frame0: int = 0
    zero_offset: np.ndarray = field(default_factory=lambda: np.zeros((2, 5)))

    def marker(self, name: str) -> np.ndarray:
        """``(T, 3)`` positions of one marker [m]."""
        return self.markers[:, self.marker_names.index(name)]


def _read_table(path: Path) -> Any:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce")
    # some exports repeat the header row inside the file
    return df[df["FrameNumber"].notna()].reset_index(drop=True)


def held_samples(x: np.ndarray) -> np.ndarray:
    """``(T,)`` mask of dropped samples: all coordinates zero, or equal to the sample before."""
    x = np.asarray(x, float)
    return np.r_[False, np.all(np.diff(x, axis=0) == 0.0, axis=1)] | np.all(
        x == 0.0, axis=1
    )


def unloaded_baseline(channels: np.ndarray, rate: float) -> np.ndarray:
    """Channel offsets over a plate's unloaded samples (van der Zee's zeroing).

    After a :data:`FORCE_LOWPASS_HZ` low-pass, the samples whose vertical force (column
    1) lies within :data:`CONTACT_N` of its 10th percentile carry no foot; the offsets
    are the channels' medians there.
    """
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415

    load = jk.lowpass(channels[:, 1], rate, FORCE_LOWPASS_HZ)
    quiet = load <= np.quantile(load, 0.1) + CONTACT_N
    return np.median(channels[quiet], axis=0)


def raw_trial(root: Path, subject: int, trial: int) -> RawTrial:
    """Markers and plate forces of a walking trial, rotated by :data:`LAB_TO_MODEL`.

    Dropped marker samples (:func:`held_samples`) become NaN. Each plate's force and
    horizontal moments about the lab origin are zeroed on its unloaded samples
    (:func:`unloaded_baseline`; subject 3's plates were zeroed under load, so its
    exported vertical forces average zero), and the centre of pressure on ``Y = 0`` is
    recomputed from them (``X = MomZ / ForY``, ``Z = -MomX / ForY``; on the other
    subjects it equals the exported ``Cop`` where loaded).

    Args:
        root: Dataset root (:func:`dataset_root`).
        subject: Subject number.
        trial: Trial number (:data:`TRIALS`).

    Returns:
        The trial.
    """
    df = _read_table(trial_path(root, subject, trial))
    names = tuple(c[: -len(".PosX")] for c in df.columns if c.endswith(".PosX"))
    pos = np.stack(
        [df[[f"{n}.Pos{a}" for a in "XYZ"]].to_numpy(float) for n in names], 1
    )
    for i in range(len(names)):
        pos[held_samples(pos[:, i]), i] = np.nan
    n = len(df)
    force, cop = np.zeros((n, 2, 3)), np.full((n, 2, 3), np.nan)
    offsets = np.zeros((2, 5))
    for k in range(2):
        cols = [f"FP{k + 1}.{c}" for c in ("ForX", "ForY", "ForZ", "MomX", "MomZ")]
        ch = df[cols].to_numpy(float)
        offsets[k] = unloaded_baseline(ch, MARKER_HZ)
        ch = ch - offsets[k]
        f = ch[:, :3]
        loaded = f[:, 1] > CONTACT_N
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.stack([ch[:, 4] / f[:, 1], np.zeros(n), -ch[:, 3] / f[:, 1]], 1)
        force[:, k] = f @ LAB_TO_MODEL.T
        cop[loaded, k] = p[loaded] @ LAB_TO_MODEL.T
    return RawTrial(
        subject=f"s{subject}", trial=trial, marker_names=names,
        markers=pos @ LAB_TO_MODEL.T, marker_rate=MARKER_HZ, force=force, cop=cop,
        free_moment=np.zeros((n, 2)), force_rate=MARKER_HZ, surface_above_origin=0.0,
        frame0=int(df["FrameNumber"].iloc[0]), zero_offset=offsets,
    )  # fmt: skip


def subject_info(root: Path) -> dict[int, dict[str, float | str]]:
    """``subject -> {age, reported_mass_kg, height_m, sex, plate_load_slow_n,
    plate_load_walk_n, mass_kg}`` from ``SubjectInfo.xlsx`` (``mass_kg`` from the plates)."""
    from myosuite.integrations.gait120 import xlsx_rows  # noqa: PLC0415

    rows = xlsx_rows(Path(root) / RAW_DIR / "SubjectInfo.xlsx")
    keys = ("age", "reported_mass_kg", "height_m", "sex", "plate_load_slow_n",
            "plate_load_walk_n", "mass_kg")  # fmt: skip
    out: dict[int, dict[str, float | str]] = {}
    for r in rows[1:]:
        if len(r) < 8 or not r[0].strip().isdigit():
            continue
        rec: dict[str, float | str] = {}
        for k, v in zip(keys, r[1:8], strict=True):
            rec[k] = v.strip() if k == "sex" else float(v)
        rec["height_m"] = float(rec["height_m"]) / 100.0
        out[int(r[0])] = rec
    return out


def subject_mass_height(root: Path, subject: int) -> tuple[float, float]:
    """``(mass kg, height m)``: the plates' mass and the reported length."""
    info = subject_info(root)[subject]
    return float(info["mass_kg"]), float(info["height_m"])


def _struct(o: Any) -> Any:
    if hasattr(o, "_fieldnames"):
        return {f: _struct(getattr(o, f)) for f in o._fieldnames}
    return float(o)


def met_rate(root: Path, subject: int) -> dict[str, Any]:
    """``MetRate`` of a subject: ``rest`` and ``{walk,slow}.{level,positive,negative}`` [W/kg, gross]."""
    from scipy.io import loadmat  # noqa: PLC0415

    m = loadmat(Path(root) / ARCHIVES / f"MetRate_subject{subject}.mat",
                squeeze_me=True, struct_as_record=False)  # fmt: skip
    return _struct(m["MetRate"])


def met_cost(root: Path) -> dict[int, dict[str, Any]]:
    """``MetCost`` by participant number (:data:`SUBJECTS`): ``model -> speed -> grade`` [J/kg/m]."""
    from scipy.io import loadmat  # noqa: PLC0415

    m = loadmat(Path(root) / ARCHIVES / "MetabolicCostData.mat",
                squeeze_me=True, struct_as_record=False)["MetCost"]  # fmt: skip
    return {s: _struct(getattr(m, f"Subject{k + 1}")) for k, s in enumerate(SUBJECTS)}


def metabolic_references(root: Path) -> list[dict[str, Any]]:
    """Measured gross and net metabolic rate [W/kg] and net cost of transport per subject and trial.

    Net is the trial's gross rate less the subject's standing rest (as the paper); the
    cost of transport is net over the nominal speed [J/kg/m]; ``published_cost`` is the
    authors' ``MetCost.Experiment`` value (``None`` where NaN).
    """
    cost = met_cost(root)
    out = []
    for s in SUBJECTS:
        rate = met_rate(root, s)
        for trial, (v, g) in TRIALS.items():
            gross = rate[SPEED_KEYS[v]][GRADE_KEYS[g]]
            pub = cost[s]["Experiment"][SPEED_KEYS[v]][GRADE_KEYS[g]]
            ok = np.isfinite(gross)
            out.append({
                "subject": f"s{s}", "trial": trial, "speed_mps": v, "grade_pct": g,
                "rest_w_kg": rate["rest"],
                "gross_w_kg": gross if ok else None,
                "net_w_kg": gross - rate["rest"] if ok else None,
                "net_cost_j_kg_m": (gross - rate["rest"]) / v if ok else None,
                "published_cost_j_kg_m": pub if np.isfinite(pub) else None,
            })  # fmt: skip
    return out


def belt_speed(trial: RawTrial, lowpass_hz: float = FORCE_LOWPASS_HZ) -> float:
    """Measured belt speed [m/s]: median backward speed of the flat stance foot.

    The heel and fifth-metatarsal markers of each foot while its plate carries over
    80 % of the body weight (the median total vertical force), as van der Zee's.
    """
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415

    fz = jk.lowpass(trial.force[:, :, 2], trial.force_rate, lowpass_hz)
    bw = float(np.median(fz.sum(axis=1)))
    speeds = []
    for s, pre in enumerate("LR"):
        flat = fz[:, s] > 0.8 * bw
        for name in ("HEE", "MT5"):
            v = np.gradient(trial.marker(f"{pre}{name}")[:, 0], 1.0 / trial.marker_rate)
            speeds.append(-v[flat & np.isfinite(v)])
    return float(np.median(np.concatenate(speeds)))


RIGID_PAIRS: tuple[tuple[str, str], ...] = (
    ("LASIS", "RASIS"), ("LPSIS", "RPSIS"), ("LASIS", "LPSIS"), ("RASIS", "RPSIS"),
    ("LHEE", "LMT5"), ("LHEE", "LTOE"), ("RHEE", "RMT5"), ("RHEE", "RTOE"),
    ("LACR", "RACR"), ("STRN", "XYPH"),
)  # fmt: skip
"""Marker pairs on one bone (or the acromion span), whose distance must hold over a trial."""
RIGID_TOL_M = 0.008
"""Largest change of a rigid pair's 2 s median distance from its median over the
checked span [m] (van der Zee's triad tolerance)."""
SPAN_TOL_M = 0.015
"""Same for the acromion span (van der Zee's span tolerance)."""
MIN_DURATION_S = 60.0
"""Shortest usable trial [s]."""
BALANCE_TOL_BW = (0.02, 0.95, 1.10)
"""Plate balance limits: ``|mean fore-aft|`` and the mean vertical force range [BW]."""


@dataclass(frozen=True)
class TrialCheck:
    """Outcome of :func:`check_trial`.

    Attributes:
        usable: The window may be fitted.
        reasons: Why it may not (empty when usable).
        measures: The measured quantities (mm, s, body weights).
    """

    usable: bool
    reasons: tuple[str, ...]
    measures: dict[str, float]


def check_trial(
    trial: RawTrial, mass_kg: float, window: tuple[float, float] | None = None,
    max_gap_s: float = 0.1, markers: tuple[str, ...] | None = None,
) -> TrialCheck:  # fmt: skip
    """Consistency of a walking trial (or of a *window* of it, seconds) before a fit.

    Each :data:`RIGID_PAIRS` distance's 2 s medians stay within :data:`RIGID_TOL_M`
    (:data:`SPAN_TOL_M` for the acromion span) of its median over the window; no gap of
    *markers* (default: all body markers) longer than *max_gap_s*; the trial lasts
    :data:`MIN_DURATION_S`; the plates' mean fore-aft and vertical force lie within
    :data:`BALANCE_TOL_BW` of the body weight *mass_kg* gives.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415

    rate = trial.marker_rate
    reasons, meas = [], {}
    meas["duration_s"] = len(trial.markers) / rate
    if meas["duration_s"] < MIN_DURATION_S:
        reasons.append(f"trial lasts {meas['duration_s']:.1f} s")
    lo, hi = (
        (0, len(trial.markers))
        if window is None
        else (round(window[0] * rate), round(window[1] * rate) + 1)
    )
    step = round(2 * rate)
    for a, b in RIGID_PAIRS:
        if a not in trial.marker_names or b not in trial.marker_names:
            continue
        dist = np.linalg.norm(trial.marker(a)[lo:hi] - trial.marker(b)[lo:hi], axis=1)
        with np.errstate(all="ignore"):
            med = [
                np.nanmedian(dist[i : i + step])
                for i in range(0, len(dist) - step // 2, step)
            ]
            dev = float(np.nanmax(np.abs(np.array(med) - np.nanmedian(dist))))
        meas[f"{a}_{b}_change_mm"] = 1e3 * dev
        tol = SPAN_TOL_M if a.endswith("ACR") else RIGID_TOL_M
        if dev > tol:
            reasons.append(f"{a}-{b} distance changes by {1e3 * dev:.0f} mm")
    use = MARKERS if markers is None else markers
    longest, worst = 0, ""
    for i, n in enumerate(trial.marker_names):
        if n not in use:
            continue
        miss = np.r_[False, np.isnan(trial.markers[lo:hi, i, 0]), False].astype(int)
        runs = np.flatnonzero(np.diff(miss) == -1) - np.flatnonzero(np.diff(miss) == 1)
        if len(runs) and runs.max() > longest:
            longest, worst = int(runs.max()), n
    meas["longest_gap_s"] = longest / rate
    if longest / rate > max_gap_s:
        reasons.append(f"{worst} gap of {longest / rate:.2f} s")
    tot = trial.force[lo:hi].sum(axis=1) / (mass_kg * cc.GRAVITY)
    meas["fore_aft_mean_bw"] = float(tot[:, 0].mean())
    meas["vertical_mean_bw"] = float(tot[:, 2].mean())
    fa, vlo, vhi = BALANCE_TOL_BW
    if abs(meas["fore_aft_mean_bw"]) > fa or not vlo <= meas["vertical_mean_bw"] <= vhi:
        reasons.append(
            f"plate balance fore-aft {meas['fore_aft_mean_bw']:+.3f}, vertical {meas['vertical_mean_bw']:.3f} BW"
        )
    return TrialCheck(not reasons, tuple(reasons), meas)
