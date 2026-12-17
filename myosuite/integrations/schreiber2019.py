# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reader for Schreiber & Moissenet 2019 (*Sci Data* 6:111; CC BY 4.0).

50 adults (24 women, 19-67 y) walking barefoot on a 10 m walkway at five speeds: C1-C3
metronome-paced (0-0.4, 0.4-0.8, 0.8-1.2 m/s), C4 self-selected spontaneous and C5
self-selected fast. The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/schreiber2019`` (see its ``README.md``). Each trial
``<subject>/<subject>_C<k>_<nn>.c3d`` holds one right and one left gait cycle:

- 52 markers (mm, 100 Hz, ISB-style landmarks; low-passed 6 Hz by the authors);
- 8 right-leg EMG channels (V, 1500 Hz, band-passed 30-300 Hz by the authors, not
  rectified or normalised) and two plates (N, N mm, 1500 Hz, low-passed 15 Hz);
- ``SUBJECT`` metadata (age, gender 0 woman / 1 man, weight kg, height and leg lengths
  in m) and ``EVENT`` foot strikes and foot offs in seconds from the file's first frame.

The files are read as data with :mod:`myosuite.integrations.capture.c3d`.

The per-file ``SUBJECT`` metadata disagree with the paper's participant table
(Online-only Table 1) for several subjects (ages off by one year in 22 subjects and by
8-10 years in three; sex, height and mass of ``2014046``; folder ``2014016`` is the
table's ``2015016``). :func:`read_participants` reads the table, transcribed to
``participants.csv`` beside the data; use it for demographics.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from myosuite.integrations.capture.c3d import read_c3d

TRIALS_DIR = (
    "raw/A_multimodal_dataset_of_human_gait_at_different_walking_speeds/"
    "A multimodal dataset of human gait at different walking speeds"
)
"""Folder of the per-subject C3D folders under the dataset folder."""

EMG: dict[str, str] = {
    "R_gluteus_maximus": "GMAX",
    "R_gluteus_medius": "GMED",
    "R_rectus_femoris": "RF",
    "R_vastus_medialis": "VM",
    "R_semitendinosus": "ST",
    "R_gastrocnemius_medialis": "GM",
    "R_soleus": "SOL",
    "R_tibialis_anterior": "TA",
}
"""C3D analog label -> channel abbreviation (right leg, SENIAM placement)."""

_NAME = re.compile(r"^(\d{7})_C([1-5])_(\d{2})\.c3d$")


@dataclass(frozen=True)
class Trial:
    """One walking trial.

    Attributes:
        subject: Seven-digit subject code (``2014001``).
        condition: Speed condition 1-5.
        number: Trial number within the condition.
        path: The C3D file.
    """

    subject: str
    condition: int
    number: int
    path: Path


@dataclass(frozen=True)
class TrialData:
    """The contents of one trial.

    Attributes:
        markers: ``label -> (frames, 3)`` positions [m], lab frame (z up).
        marker_hz: Marker frame rate.
        emg: ``channel -> (samples,)`` band-passed EMG [V] (:data:`EMG` abbreviations).
        analog_hz: EMG and plate sample rate.
        events: ``"R_strike"``, ``"R_off"``, ``"L_strike"``, ``"L_off"`` -> sorted times [s]
            from the first frame.
        age, male, mass_kg, height_m: Subject metadata stored in the file (see the
            module notes; prefer :func:`read_participants`).
    """

    markers: dict[str, np.ndarray]
    marker_hz: float
    emg: dict[str, np.ndarray]
    analog_hz: float
    events: dict[str, np.ndarray]
    age: float
    male: bool
    mass_kg: float
    height_m: float


def dataset_root(refs: Path) -> Path:
    """The Schreiber folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "schreiber2019"


@dataclass(frozen=True)
class Participant:
    """One row of the published participant table.

    Attributes:
        code: Folder code of the subject's trials.
        male: True for men.
        age: Years.
        height_m, mass_kg: Metres, kilograms.
        leg_length_m: ``(right, left)`` ASIS to medial malleolus [m].
    """

    code: str
    male: bool
    age: float
    height_m: float
    mass_kg: float
    leg_length_m: tuple[float, float]


def read_participants(root: Path) -> dict[str, Participant]:
    """``folder code -> Participant`` from ``participants.csv`` (the paper's table)."""
    with (Path(root) / "participants.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {
        r["folder"]: Participant(
            code=r["folder"], male=r["gender"] == "M", age=float(r["age_y"]),
            height_m=float(r["height_m"]), mass_kg=float(r["mass_kg"]),
            leg_length_m=(float(r["right_leg_length_m"]), float(r["left_leg_length_m"])),
        )
        for r in rows
    }  # fmt: skip


def trials(root: Path, condition: int | None = None) -> list[Trial]:
    """Every walking trial (static trials excluded), sorted, optionally of one condition."""
    out = []
    for p in sorted((Path(root) / TRIALS_DIR).glob("*/*.c3d")):
        m = _NAME.match(p.name)
        if m and (condition is None or int(m.group(2)) == condition):
            out.append(Trial(m.group(1), int(m.group(2)), int(m.group(3)), p))
    return out


def read_trial(path: Path) -> TrialData:
    """Markers, EMG, events and subject metadata of one trial.

    Raises:
        ValueError: If the file lacks the documented EMG channels or subject fields.
    """
    d = read_c3d(path)
    scale = {"mm": 1e-3, "m": 1.0}[
        str(d.parameters["POINT"].get("UNITS", "mm")).strip()
    ]
    markers = {lab: d.points[:, i] * scale for i, lab in enumerate(d.labels)}
    missing = [k for k in EMG if k not in d.analog_labels]
    if missing:
        raise ValueError(f"{path.name}: no EMG channels {missing}")
    emg = {v: d.analog[:, d.analog_labels.index(k)] for k, v in EMG.items()}
    sub = d.parameters["SUBJECT"]
    meta = dict(zip(sub["LABELS"], np.asarray(sub["VALUES"], dtype=float).ravel()))
    ev = d.parameters["EVENT"]
    times = np.asarray(ev["TIMES"], dtype=float).reshape(-1, 2)
    events: dict[str, list[float]] = {
        "R_strike": [],
        "R_off": [],
        "L_strike": [],
        "L_off": [],
    }
    for ctx, label, (minutes, sec) in zip(ev["CONTEXTS"], ev["LABELS"], times):
        kind = "strike" if "strike" in label.lower() else "off"
        events[f"{ctx.strip()[0].upper()}_{kind}"].append(60.0 * minutes + sec)
    return TrialData(
        markers=markers, marker_hz=d.point_rate, emg=emg, analog_hz=d.analog_rate,
        events={k: np.sort(np.array(v)) for k, v in events.items()},
        age=meta["age"], male=meta["gender"] == 1.0, mass_kg=meta["weight"],
        height_m=meta["height"],
    )  # fmt: skip


def emg_envelope(x: np.ndarray, rate_hz: float, window_s: float = 0.05) -> np.ndarray:
    """Linear envelope: full-wave rectified signal through a centred moving average.

    The 50 ms window matches the Van Criekinge 2023 envelope, so the two cohorts can be
    pooled; the authors' 30-300 Hz band-pass is already applied.
    """
    n = max(1, int(round(window_s * rate_hz)))
    r = np.abs(np.asarray(x, dtype=float) - np.mean(x))
    pad = np.pad(r, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def right_cycle(t: TrialData) -> tuple[float, float, float] | None:
    """``(right strike, next right strike, right foot off)`` [s], or None if incomplete."""
    rs, ro = t.events["R_strike"], t.events["R_off"]
    if len(rs) < 2:
        return None
    t0, t1 = float(rs[0]), float(rs[1])
    off = ro[(ro > t0) & (ro < t1)]
    return t0, t1, float(off[0]) if len(off) else float("nan")


def pelvis_centre(t: TrialData) -> np.ndarray:
    """``(frames, 3)`` mean of the four iliac spine markers [m]."""
    return np.mean([t.markers[k] for k in ("L_IAS", "R_IAS", "L_IPS", "R_IPS")], axis=0)


def cycle_speed(t: TrialData, t0: float, t1: float) -> float:
    """Horizontal pelvis-centre displacement over ``[t0, t1]`` divided by its duration [m/s]."""
    p = pelvis_centre(t)
    i0, i1 = int(round(t0 * t.marker_hz)), int(round(t1 * t.marker_hz))
    return float(np.linalg.norm(p[i1, :2] - p[i0, :2]) / (t1 - t0))
