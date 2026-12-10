# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint kinetics of the Camargo et al. 2021 treadmill trials (*J Biomech* 119:110320; CC BY 4.0).

The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/camargo2021`` (see its ``README.md``). Per trial folder this
module reads the OpenSim IK (``ik_data.csv``, deg, 200 Hz) and ID (``id_data.csv``,
absolute N m, 200 Hz; the authors' ID setup low-passes the coordinates at 6 Hz) and the
right/left gait phase (``gcRight_data.csv``, ``gcLeft_data.csv``: percent since the last
heel strike), the subject heights and masses (``SubjectInfo.csv``), the scaled
OpenSim models (``<subject>/osimxml``, for :func:`subject_data`) and the treadmill belts'
vertical forces (``fp_data.csv``, for :func:`belt_contact_timing`).

Conventions returned (:class:`~myosuite.biomechanics.joint_kinetics.KineticCycles`): the
authors' model is gait2392-derived, whose knee angle is negative in flexion; the knee
angle and moment are negated to the Rajagopal/model convention (flexion positive). All
other coordinates keep their sign. Moments are divided by the subject mass. Power is
the ID moment times the IK coordinate velocity, both low-passed at the ID's 6 Hz.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk

if TYPE_CHECKING:
    from myosuite.biomechanics.contact_timing import ContactTiming
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData

SIGN: dict[str, float] = {"knee_angle": -1.0}
"""gait2392 -> model sign changes (angle and moment); other coordinates keep theirs."""

RATE_HZ = 200.0
"""IK/ID sampling rate."""


def dataset_root(refs: Path) -> Path:
    """The Camargo folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "camargo2021"


def read_table(path: Path) -> dict[str, np.ndarray]:
    """Columns of a CSV table with a header row, as float arrays."""
    with Path(path).open(newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], np.array(rows[1:], dtype=float)
    return {h: body[:, i] for i, h in enumerate(head)}


def _subject_row(root: Path, subject: str) -> dict[str, str]:
    with (Path(root) / "SubjectInfo.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Subject"] == subject:
                return row
    raise KeyError(subject)


def subject_mass(root: Path, subject: str) -> float:
    """Body mass [kg] of *subject* from ``SubjectInfo.csv``."""
    return float(_subject_row(root, subject)["Weight"])


def subject_data(root: Path, subject: str) -> SubjectData:
    """What :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` needs of a subject.

    Height [m] and mass [kg] from ``SubjectInfo.csv`` and the authors' scaled
    gait2392 model (``<subject>/osimxml/*.osim``, OpenSim 4).

    Returns:
        The subject's data.
    """
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData  # noqa: PLC0415

    root = Path(root)
    row = _subject_row(root, subject)
    (osim,) = sorted((root / subject / "osimxml").glob("*.osim"))
    return SubjectData(
        subject=subject,
        dataset="camargo2021",
        height=float(row["Height"]),
        mass=float(row["Weight"]),
        scaled_model=str(osim),
        sources=(str(osim), str(root / "SubjectInfo.csv")),
    )


def heel_strikes(phase_pct: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Times where the ``HeelStrike`` percent drops (wraps from about 100 to 0)."""
    i = np.flatnonzero(np.diff(phase_pct) < -50.0) + 1
    return t[i]


def read_kinetic_cycles(
    trial: Path,
    subject: str,
    mass_kg: float,
    speed_m_s: float,
    side: str = "r",
    skip: int = 3,
    points: int = 101,
    lowpass_hz: float = 6.0,
) -> jk.KineticCycles:
    """Phase-normalised moments, powers and angles of one leg over a trial's strides.

    Args:
        trial: Trial folder (e.g. ``AB06/treadmill/treadmill_08_01_speed125``).
        subject: Subject id.
        mass_kg: Subject mass for the normalisation [kg].
        speed_m_s: Belt speed of the trial [m/s].
        side: ``"r"`` or ``"l"``.
        skip: Leading strides dropped (adaptation after a speed change).
        points: Samples per cycle.
        lowpass_hz: Low-pass of angles and moments before differentiation and power.

    Returns:
        Cycles of :data:`~myosuite.biomechanics.joint_kinetics.LEG_COORDINATES` (side
        *side*) and the three lumbar coordinates (moments only; the IK locks them).
    """
    trial = Path(trial)
    ik = read_table(trial / "ik_data.csv")
    idd = read_table(trial / "id_data.csv")
    gc = read_table(trial / ("gcRight_data.csv" if side == "r" else "gcLeft_data.csv"))
    t = ik["Header"]
    if not np.allclose(t, idd["Header"]):
        raise ValueError(f"{trial}: IK and ID time stamps differ")
    hs = heel_strikes(gc["HeelStrike"], gc["Header"])
    cyc = np.stack([hs[:-1], hs[1:]], 1)
    cyc = cyc[(np.diff(cyc, axis=1)[:, 0] > 0.6) & (np.diff(cyc, axis=1)[:, 0] < 2.0)][
        skip:
    ]
    coords = (*jk.LEG_COORDINATES, *jk.LUMBAR_COORDINATES)
    k, n = len(cyc), len(coords)
    mom, pw, ang = (np.full((k, points, n), np.nan) for _ in range(3))
    for c, name in enumerate(coords):
        col = name if name.startswith("lumbar") else f"{name}_{side}"
        s = SIGN.get(name, 1.0)
        m = jk.lowpass(s * idd[f"{col}_moment"] / mass_kg, RATE_HZ, lowpass_hz)
        mom[:, :, c] = jk.cycle_average(m, t, cyc, points)[0]
        if name.startswith("lumbar"):
            continue
        a = jk.lowpass(s * ik[col], RATE_HZ, lowpass_hz)
        v = np.gradient(np.radians(a), t)
        ang[:, :, c] = jk.cycle_average(a, t, cyc, points)[0]
        pw[:, :, c] = jk.cycle_average(m * v, t, cyc, points)[0]
    return jk.KineticCycles(
        source=f"camargo2021/{subject}/{trial.name}",
        subject=np.array([subject] * k),
        coordinates=coords,
        moment=mom,
        power=pw,
        angle=ang,
        stride_s=np.diff(cyc, axis=1)[:, 0],
        speed_m_s=np.full(k, float(speed_m_s)),
        notes={"side": side, "skip": skip, "lowpass_hz": lowpass_hz,
               "sign": "knee angle and moment negated (gait2392 -> flexion positive)",
               "power": "ID moment x d(IK angle)/dt, both low-passed",
               "lumbar": "IK locks the lumbar coordinates; moments only"},
    )  # fmt: skip


BELT_LOWPASS_HZ = 15.0
"""Low-pass of the belt forces before contact timing (removes the swing-phase spikes)."""


def belt_contact_timing(
    trial: Path,
    subject: str,
    window: tuple[float, float] | None = None,
    trailing: str = "r",
) -> ContactTiming:
    """Weight-transfer timing of a treadmill trial from the belts' vertical force.

    Args:
        trial: Treadmill trial folder (``fp_data.csv``, 1000 Hz, ``Header`` clock).
        subject: Subject id (its mass sets the contact threshold).
        window: ``(t0, t1)`` in the ``Header`` clock (e.g. a clip's frames); ``None``: all.
        trailing: The foot whose cycles the timing is a percentage of.

    Returns:
        :func:`~myosuite.biomechanics.contact_timing.contact_timing` of the trial.
    """
    from myosuite.biomechanics.contact_timing import contact_timing  # noqa: PLC0415

    trial = Path(trial)
    fp = read_table(trial / "fp_data.csv")
    t = fp["Header"]
    rate = 1.0 / float(np.median(np.diff(t)))
    force = {
        s: jk.lowpass(fp[f"Treadmill_{s.upper()}_vy"], rate, BELT_LOWPASS_HZ)
        for s in "lr"
    }
    sel = (
        np.ones(len(t), bool) if window is None else (t >= window[0]) & (t <= window[1])
    )
    lead = "l" if trailing == "r" else "r"
    weight = subject_mass(trial.parents[2], subject) * 9.81
    return contact_timing(force[trailing][sel], force[lead][sel], t[sel], weight)
