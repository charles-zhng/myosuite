# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reader for the Gait120 dataset (Boo et al. 2025, *Sci Data* 12:1023; CC BY 4.0).

120 healthy men, seven locomotion tasks, right-leg surface EMG of 12 muscles. The
dataset is not distributed with MyoSuite; it lives under
``$MYOSUITE_BIOMECH_REFS/gait/gait120`` (see its ``README.md``). This module reads:

- ``derived_emg/gait120_emg_interp_<Task>.csv``: one row per step and percent of the
  gait cycle (101 points, 0 % = right heel strike, steps cut right heel strike to right
  heel strike), the 12 envelopes as a fraction of the per-subject normalisation value
  (the larger of the MVC trial and the task maximum: band-pass 20-500 Hz, rectified,
  Hampel-filtered, moving RMS over 250 samples at 2000 Hz), and the step length in
  2000 Hz samples;
- ``data/<subject>/JointAngle/<Task>/<trial>/stepNN.mot``: OpenSim IK at 100 Hz, from
  which the walking speed (horizontal pelvis displacement over the step) is taken;
- ``Subject_Demographics.xlsx``: height and body mass.

Files are read as data only (CSV, whitespace tables and the XML inside the workbook).
"""

from __future__ import annotations

import csv
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import numpy as np

if TYPE_CHECKING:
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData

MUSCLES: dict[str, str] = {
    "VL": "vastus lateralis",
    "RF": "rectus femoris",
    "VM": "vastus medialis",
    "TA": "tibialis anterior",
    "BF": "biceps femoris",
    "ST": "semitendinosus",
    "GM": "gastrocnemius medialis",
    "GL": "gastrocnemius lateralis",
    "SM": "soleus medialis",
    "SL": "soleus lateralis",
    "PL": "peroneus longus",
    "PB": "peroneus brevis",
}
"""EMG channels in file order (right leg, SENIAM placement)."""

EMG_RATE_HZ = 2000.0
"""Sampling rate behind the ``n_samples_2000Hz`` step lengths."""


@dataclass(frozen=True)
class Gait120Steps:
    """Time-normalised EMG of every step of one task.

    Attributes:
        subject, trial, step: ``(N,)`` identifiers (``S001``, ``Trial01``, ``Step01``).
        duration_s: ``(N,)`` stride time (right heel strike to the next) [s].
        emg: ``(N, 101, 12)`` envelopes, fraction of the normalisation value, at 0..100 %.
        muscles: Channel abbreviations (:data:`MUSCLES` order).
    """

    subject: np.ndarray
    trial: np.ndarray
    step: np.ndarray
    duration_s: np.ndarray
    emg: np.ndarray
    muscles: tuple[str, ...]


def dataset_root(refs: Path) -> Path:
    """The Gait120 folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "gait120"


def read_emg_steps(root: Path, task: str = "LevelWalking") -> Gait120Steps:
    """Every step of *task* from ``derived_emg/gait120_emg_interp_<task>.csv``.

    Raises:
        ValueError: If the header is not the documented one or a step does not have
            101 rows in percent order.
    """
    path = Path(root) / "derived_emg" / f"gait120_emg_interp_{task}.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        want = ["subject", "trial", "step", "n_samples_2000Hz", "pct", *MUSCLES]
        if header != want:
            raise ValueError(f"{path}: unexpected header {header}")
        rows = list(reader)
    ids = np.array([r[:3] for r in rows])
    vals = np.array([[float(x) for x in r[3:]] for r in rows])
    if len(rows) % 101:
        raise ValueError(f"{path}: {len(rows)} rows is not a multiple of 101")
    n = len(rows) // 101
    vals = vals.reshape(n, 101, -1)
    ids = ids.reshape(n, 101, 3)
    if not (vals[:, :, 1] == np.arange(101)).all() or not (ids == ids[:, :1]).all():
        raise ValueError(f"{path}: steps are not 101 consecutive rows at 0..100 %")
    return Gait120Steps(
        subject=ids[:, 0, 0], trial=ids[:, 0, 1], step=ids[:, 0, 2],
        duration_s=vals[:, 0, 0] / EMG_RATE_HZ, emg=vals[:, :, 2:],
        muscles=tuple(MUSCLES),
    )  # fmt: skip


def read_mot(path: Path) -> tuple[list[str], np.ndarray]:
    """Column names and values of an OpenSim ``.mot`` / ``.sto`` table."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    names = lines[end + 1].split()
    vals = np.array(
        [[float(x) for x in line.split()] for line in lines[end + 2 :] if line.strip()]
    )
    return names, vals


def step_kinematics(
    root: Path, subject: str, trial: str, step: str, columns: tuple[str, ...] = (),
    task: str = "LevelWalking", points: int = 101,
) -> tuple[float, float, np.ndarray]:  # fmt: skip
    """Speed, duration and selected IK coordinates of one step.

    The speed is the horizontal pelvis displacement (``pelvis_tx``, ``pelvis_tz``;
    OpenSim ground frame, y up) over the step's duration.

    Returns:
        ``(speed [m/s], duration [s], angles (points, len(columns)) [deg] at 0..100 %)``;
        NaNs if the step's IK file is missing.
    """
    num = re.sub(r"\D", "", step)
    path = (
        Path(root) / "data" / subject / "JointAngle" / task / trial / f"step{num}.mot"
    )
    if not path.is_file():
        return float("nan"), float("nan"), np.full((points, len(columns)), np.nan)
    names, v = read_mot(path)
    t, x, z = v[:, 0], v[:, names.index("pelvis_tx")], v[:, names.index("pelvis_tz")]
    dur = float(t[-1] - t[0])
    s, q = np.linspace(0.0, 1.0, len(v)), np.linspace(0.0, 1.0, points)
    ang = (
        np.stack([np.interp(q, s, v[:, names.index(c)]) for c in columns], 1)
        if columns
        else np.zeros((points, 0))
    )
    return float(np.hypot(x[-1] - x[0], z[-1] - z[0]) / dur), dur, ang


def xlsx_rows(path: Path) -> list[list[str]]:
    """Cell texts of the first worksheet of an ``.xlsx`` workbook (no formulas evaluated)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall(
                "m:si", ns
            ):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        cells = []
        for c in row.findall("m:c", ns):
            v = c.find("m:v", ns)
            text = "" if v is None else (v.text or "")
            cells.append(shared[int(text)] if c.get("t") == "s" and text else text)
        rows.append(cells)
    return rows


def read_demographics(root: Path) -> dict[str, dict[str, float]]:
    """``subject -> {"age", "height_m", "mass_kg"}`` from ``Subject_Demographics.xlsx``."""
    rows = xlsx_rows(Path(root) / "Subject_Demographics.xlsx")
    head = [h.strip().lower() for h in rows[0]]
    col = {
        "age": head.index("age"),
        "height_m": next(i for i, h in enumerate(head) if h.startswith("height")),
        "mass_kg": next(i for i, h in enumerate(head) if h.startswith("bodymass")),
    }
    out = {}
    for r in rows[1:]:
        if r and r[0].startswith("S"):
            out[r[0]] = {k: float(r[i]) for k, i in col.items()}
    return out


def subject_data(root: Path, subject: str) -> SubjectData:
    """What :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` needs of a subject.

    Height and mass from ``Subject_Demographics.xlsx`` (tier ``height``). The
    anthropometric sheet holds Plug-in-Gait landmark measures (leg length from the
    anterior superior iliac spine to the medial malleolus, joint widths), not
    joint-centre lengths, so it does not enter.

    Returns:
        The subject's data.
    """
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData  # noqa: PLC0415

    info = read_demographics(root)[subject]
    return SubjectData(
        subject=subject,
        dataset="gait120",
        height=info["height_m"],
        mass=info["mass_kg"],
        sources=(str(Path(root) / "Subject_Demographics.xlsx"),),
    )
