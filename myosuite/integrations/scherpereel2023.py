# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint kinetics of Scherpereel et al. 2023 (*Sci Data* 10:924; CC BY 4.0).

12 able-bodied adults (AB01-AB13, no AB04), about 31 activities, OpenSim 3.3 IK and ID
of a gait2354-style model. The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/scherpereel2023`` (see its ``README.md``). Per subject and
task, ``data/<ABxx>/<task>/<ABxx>_<task>_<kind>.csv`` at 200 Hz with a ``time`` column:

- ``moment_filt`` (6 Hz low-passed ID moments) and ``moment``: **N m/kg** (the
  repository readme says N m; values such as an ankle peak of -1.8 at 1.2 m/s are
  mass-normalised); plantarflexor moment negative;
- ``power``: ``*_power_<side>``, the moment times the coordinate velocity [W/kg];
- ``angle`` [deg] (knee negative in flexion); ``grf``: per-leg forces [N], Y vertical.

On the treadmill the right plate was broken, so the right side is NaN: use the left leg
(OpenSim mirrors the left-leg axes, so its coordinates have the right leg's signs).
``hip_rotation`` moments are NaN in the walking trials. The knee angle and moment are
negated to the model convention (flexion positive); powers keep their sign.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk
from myosuite.integrations.camargo2021 import read_table

if TYPE_CHECKING:
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData

SIGN: dict[str, float] = {"knee_angle": -1.0}
"""gait2354 -> model sign changes (angle and moment)."""

POWER_COLUMN: dict[str, str] = {
    "hip_flexion": "hip_flexion_power", "hip_adduction": "hip_adduction_power",
    "hip_rotation": "hip_rotation_power", "knee_angle": "knee_power",
    "ankle_angle": "ankle_power", "subtalar_angle": "subtalar_power",
}  # fmt: skip
"""Coordinate -> power column stem (``<stem>_<side>``)."""

G = 9.81


def dataset_root(refs: Path) -> Path:
    """The Scherpereel folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "scherpereel2023"


def subject_masses(root: Path) -> dict[str, float]:
    """``subject -> mass [kg]`` from ``RawData_subset/Subject_masses.csv``."""
    with (Path(root) / "RawData_subset" / "Subject_masses.csv").open(newline="") as f:
        return {r["Subject"]: float(r["Mass"]) for r in csv.DictReader(f)}


def subject_data(root: Path, subject: str, model: str = "Scaled1") -> SubjectData:
    """What :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` needs of a subject.

    Mass from ``Subject_masses.csv`` and the authors' scaled model
    ``RawData_subset/<subject>/Models/<subject>-<model>.osim`` (OpenSim 3); the
    heights are in the paper only.

    Returns:
        The subject's data.
    """
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData  # noqa: PLC0415

    root = Path(root)
    osim = root / "RawData_subset" / subject / "Models" / f"{subject}-{model}.osim"
    if not osim.is_file():
        raise FileNotFoundError(osim)
    return SubjectData(
        subject=subject,
        dataset="scherpereel2023",
        mass=subject_masses(root)[subject],
        scaled_model=str(osim),
        sources=(str(osim), str(root / "RawData_subset" / "Subject_masses.csv")),
    )


def task_speed(task: str) -> float:
    """Belt speed [m/s] encoded in a ``normal_walk_<n>_<a>-<b>`` task name."""
    m = re.search(r"_(\d+)-(\d+)$", task)
    if not m:
        raise ValueError(f"no speed in task name {task!r}")
    return float(f"{m.group(1)}.{m.group(2)}")


def leg_heel_strikes(
    fz: np.ndarray, t: np.ndarray, threshold: float, min_phase_s: float = 0.1
) -> np.ndarray:
    """Rising crossings of *threshold* after at least *min_phase_s* below it (NaN = below)."""
    from myosuite.biomechanics.rollout_record import gait_events  # noqa: PLC0415

    return gait_events(np.nan_to_num(fz, nan=0.0), t, threshold, min_phase_s)[0]


def read_subject(
    root: Path,
    subject: str,
    task: str = "normal_walk_1_1-2",
    side: str = "l",
    mass_kg: float | None = None,
    skip: int = 2,
    points: int = 101,
    filtered: bool = True,
) -> jk.KineticCycles | None:
    """Phase-normalised kinetics of one subject's strides of *task* (``None`` if absent).

    Cycles run between heel strikes of *side* (vertical GRF rising above 5 % body
    weight after 0.1 s below), kept when 0.6-2.0 s long; the first *skip* are dropped.
    Cycles with a NaN sample in a channel are NaN there (dropped by
    :meth:`~myosuite.biomechanics.joint_kinetics.KineticCycles.subject_means`).
    """
    d = Path(root) / "data" / subject / task
    stem = d / f"{subject}_{task}"
    if not (d.is_dir() and Path(f"{stem}_moment.csv").exists()):
        return None
    mom = read_table(Path(f"{stem}_{'moment_filt' if filtered else 'moment'}.csv"))
    pw = read_table(Path(f"{stem}_power.csv"))
    ang = read_table(Path(f"{stem}_angle.csv"))
    grf = read_table(Path(f"{stem}_grf.csv"))
    t = mom["time"]
    mass = mass_kg or subject_masses(root)[subject]
    fz = grf[f"{side.upper()}ForceY_Vertical"]
    hs = leg_heel_strikes(fz, grf["time"], 0.05 * mass * G)
    cyc = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    dur = np.diff(cyc, axis=1)[:, 0] if len(cyc) else np.zeros(0)
    cyc = cyc[(dur > 0.6) & (dur < 2.0)][skip:]
    coords = jk.LEG_COORDINATES
    k, n = len(cyc), len(coords)
    if k == 0:
        return None
    out = {key: np.full((k, points, n), np.nan) for key in ("moment", "power", "angle")}
    for c, name in enumerate(coords):
        s = SIGN.get(name, 1.0)
        mcol = f"{name}_{side}_moment"
        if mcol in mom:
            out["moment"][:, :, c] = jk.cycle_average(s * mom[mcol], t, cyc, points)[0]
        pcol = f"{POWER_COLUMN[name]}_{side}"
        if pcol in pw:
            out["power"][:, :, c] = jk.cycle_average(pw[pcol], pw["time"], cyc, points)[
                0
            ]
        acol = f"{name}_{side}"
        if acol in ang:
            out["angle"][:, :, c] = jk.cycle_average(
                s * ang[acol], ang["time"], cyc, points
            )[0]
    return jk.KineticCycles(
        source=f"scherpereel2023/{task}",
        subject=np.array([subject] * k),
        coordinates=coords,
        **out,
        stride_s=np.diff(cyc, axis=1)[:, 0],
        speed_m_s=np.full(k, task_speed(task)),
        notes={"side": side, "skip": skip,
               "moment": "moment_filt (6 Hz)" if filtered else "moment",
               "sign": "knee angle and moment negated (gait2354 -> flexion positive)"},
    )  # fmt: skip


def read_task(
    root: Path, task: str = "normal_walk_1_1-2", side: str = "l", **kw: object
) -> jk.KineticCycles:
    """:func:`read_subject` for every subject that has *task*, concatenated."""
    parts = []
    masses = subject_masses(root)
    for subject in sorted(
        p.name for p in (Path(root) / "data").iterdir() if p.is_dir()
    ):
        kc = read_subject(root, subject, task, side, masses.get(subject), **kw)
        if kc is not None:
            parts.append(kc)
    if not parts:
        raise FileNotFoundError(f"no subject has task {task!r} under {root}")
    return jk.concatenate_cycles(parts, f"scherpereel2023/{task}")
