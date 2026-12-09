# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Readers for published ultrasound fascicle datasets of the lower leg.

None of the data ship with MyoSuite; they live under ``$MYOSUITE_BIOMECH_REFS/ultrasound``
(see each folder's ``README.md``). Files are read as data only (MATLAB v5 through scipy).

- :func:`read_hamard2021`: Hamard et al. 2021 (J Exp Biol 224:jeb242626; data
  doi:10.6084/m9.figshare.14251130, CC BY 4.0). Medial and lateral gastrocnemius
  fascicle length, velocity and pennation over the gait cycle (100 samples from heel
  strike) with EMG in fractions of an isometric plantarflexion MVC; 15 participants,
  level and 10 % incline treadmill walking at their preferred speed.
- :func:`read_bohm2023`: Bohm et al. 2023 (J Exp Biol 226:jeb246437; data
  doi:10.6084/m9.figshare.22250104, CC BY 4.0). Soleus fascicle length over its
  optimal length, velocity over its maximum and the MTU length over the stance phase
  (101 samples) of running at 3 to 8 m/s and maximal speed; 14 participants.
- :func:`read_ankleimage_ta`: AnkleImage (Zhang et al. 2024, Sci Data 11:1439; data
  doi:10.6019/S-BIAD1482, CC BY 4.0) task 3: tibialis anterior fascicle length and
  pennation against ankle dorsiflexion angle in a seated isokinetic dorsiflexion.

Curves are returned as ``(S, P)`` arrays over subjects. Gait-cycle curves of Hamard are
extended to 101 points (0..100 %), the 100 % point repeating heel strike, as
:mod:`myosuite.biomechanics.emg_cohort` expects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAMARD_MUSCLES = ("MG", "LG")
HAMARD_CONDITIONS = ("level", "incline")
HAMARD_SPEED_M_S = 1.1
"""Preferred treadmill walking speed, mean of the participants (paper, 1.1 +/- 0.1 m/s)."""
BOHM_SPEEDS = ("run3", "run4", "run5", "run6", "run7", "run8", "run9")
"""``runN`` is N m/s for N = 3..8; ``run9`` is each participant's maximal speed."""


def _load_mat(path: Path) -> dict:
    import scipy.io  # noqa: PLC0415

    return scipy.io.loadmat(
        str(path), squeeze_me=True, struct_as_record=False, mat_dtype=True
    )


def _close(curves: np.ndarray) -> np.ndarray:
    """``(S, 100)`` cycle samples to ``(S, 101)`` with the 100 % point = 0 %."""
    c = np.asarray(curves, float)
    return np.concatenate([c, c[:, :1]], axis=1)


@dataclass(frozen=True)
class HamardCurves:
    """One muscle and condition of Hamard 2021, subject means over cycles.

    Attributes:
        subjects: ``(S,)`` participant codes (``S01`` ...).
        length_mm: ``(S, 101)`` fascicle length [mm].
        length_rel: ``(S, 101)`` fascicle length over its heel-strike value in level
            walking (the authors' normalisation, as a fraction).
        velocity_mm_s: ``(S, 101)`` fascicle velocity [mm/s], lengthening positive.
        pennation_deg: ``(S, 101)`` pennation angle [deg].
        emg_mvc: ``(S, 101)`` EMG envelope as a fraction of the MVC value.
    """

    subjects: tuple[str, ...]
    length_mm: np.ndarray
    length_rel: np.ndarray
    velocity_mm_s: np.ndarray
    pennation_deg: np.ndarray
    emg_mvc: np.ndarray


def _cycles_mean(node: object, field: str) -> np.ndarray:
    """Mean ``field`` series over every ``trialN.cycleM`` of a MATLAB struct node."""
    out = []
    for t in node._fieldnames:
        trial = getattr(node, t)
        for c in trial._fieldnames:
            x = np.asarray(getattr(getattr(trial, c), field), float).ravel()
            if x.size == 100 and np.isfinite(x).all():
                out.append(x)
    if not out:
        raise ValueError(f"no complete 100-sample cycle in {field}")
    return np.mean(out, axis=0)


def read_hamard2021(path: Path) -> dict[tuple[str, str], HamardCurves]:
    """Hamard 2021 curves per ``(muscle, condition)``.

    Args:
        path: ``Data.mat`` of the figshare archive.

    Returns:
        :class:`HamardCurves` for ``MG`` / ``LG`` and ``level`` / ``incline``. The
        per-subject fascicle series are the mean of the ``raw`` series (length in cm,
        velocity in mm/s, pennation in degrees, as the file stores them) over every
        trial and cycle; the EMG is the authors' group ``individual`` pattern (percent
        MVC), whose columns follow the order of the participant fields.

    Raises:
        ValueError: If units look wrong (fascicle lengths outside 1.5-12 cm).
    """
    data = _load_mat(Path(path))["data"]
    subjects = tuple(f for f in data._fieldnames if re.fullmatch(r"S\d\d", f))
    group = data.group_processed_results
    out = {}
    for m in HAMARD_MUSCLES:
        for cond in HAMARD_CONDITIONS:
            ln, vel, pen = [], [], []
            for s in subjects:
                us = getattr(getattr(getattr(data, s).ultrasound, m), cond)
                ln.append(_cycles_mean(us.fascicle_length, "raw") * 10.0)
                vel.append(_cycles_mean(us.fascicle_velocity, "raw"))
                pen.append(_cycles_mean(us.pennation_angle, "raw"))
            ln_a = np.array(ln)
            if not (15.0 < np.nanmedian(ln_a) < 120.0):
                raise ValueError(f"Hamard {m} {cond}: fascicle lengths not in cm")
            rel = np.asarray(
                getattr(
                    getattr(group.ultrasound, m), cond
                ).patterns.fascicle_length.individual,
                float,
            ).T
            emg = np.asarray(
                getattr(getattr(group.EMG, m), cond).patterns.individual, float
            ).T
            if emg.shape != (len(subjects), 100) or rel.shape != emg.shape:
                raise ValueError(f"Hamard {m} {cond}: group patterns are {emg.shape}")
            out[(m, cond)] = HamardCurves(
                subjects=subjects,
                length_mm=_close(ln_a),
                length_rel=_close(rel / 100.0),
                velocity_mm_s=_close(np.array(vel)),
                pennation_deg=_close(np.array(pen)),
                emg_mvc=_close(emg / 100.0),
            )
    return out


BOHM_FIELDS = (
    "mtuLengthNorm",
    "fascicleLengthNorm",
    "fascicleVelocityNorm",
    "emgNorm",
    "activation",
    "FLpotential",
    "FVpotential",
)


def read_bohm2023(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Bohm 2023 stance-phase curves per speed.

    Args:
        path: ``data_Soleusrunning.mat``.

    Returns:
        ``{runN: {field: (S, 101)}}`` for :data:`BOHM_FIELDS`: MTU length and fascicle
        length over the fascicle's optimal length, fascicle velocity over its maximum
        (shortening negative), EMG and activation (fractions), force-length and
        force-velocity potentials. Participants with a missing curve are dropped
        from that speed.
    """
    data = _load_mat(Path(path))["data"]
    out = {}
    for speed in BOHM_SPEEDS:
        cells = np.atleast_1d(getattr(data, speed))
        rows: dict[str, list[np.ndarray]] = {f: [] for f in BOHM_FIELDS}
        for c in cells:
            vals = {
                f: np.asarray(getattr(c, f, np.nan), float).ravel() for f in BOHM_FIELDS
            }
            if all(v.size == 101 and np.isfinite(v).all() for v in vals.values()):
                for f, v in vals.items():
                    rows[f].append(v)
        out[speed] = {f: np.array(v) for f, v in rows.items()}
    return out


@dataclass(frozen=True)
class AnkleImageTrial:
    """One AnkleImage task-3 trial, ultrasound samples with their ankle angle.

    Attributes:
        subject: ``A01`` ...
        trial: Trial number.
        angle_deg: ``(N,)`` dorsiflexion angle from the start position [deg].
        fl_mm: ``(N,)`` tracked tibialis anterior fascicle length [mm] (NaN if absent).
        pa_deg: ``(N,)`` pennation angle [deg].
    """

    subject: str
    trial: int
    angle_deg: np.ndarray
    fl_mm: np.ndarray
    pa_deg: np.ndarray


def read_ankleimage_ta(root: Path) -> list[AnkleImageTrial]:
    """AnkleImage task-3 trials (``A??_echo_emg_angle_PA_FL_trial?.mat``).

    The file name's participant part is not kept. Ultrasound (``FL``, ``PA``) and the
    IMU angle (``Dorsi_angle``, else ``Angle``) are both at 1 kHz; they are paired sample by sample
    from the start, the convention of the authors' ``CC_FL`` / ``CC_PA``
    correlations. Unreadable files are skipped.

    Args:
        root: ``ultrasound/ankleimage_sbiad1482``.
    """
    pat = re.compile(r"(A\d\d)_echo_emg_angle_\w*?_trial(\d+)\.mat$")
    out = []
    for f in sorted((Path(root) / "ScientificData" / "Task 3").rglob("*.mat")):
        hit = pat.search(f.name)
        if not hit:
            continue
        try:
            d = _load_mat(f)
        except (OSError, ValueError, NotImplementedError, TypeError):
            continue
        key = "Dorsi_angle" if "Dorsi_angle" in d else "Angle"
        if "PA" not in d or key not in d:
            continue
        pa = np.asarray(d["PA"], float).ravel()
        ang = np.asarray(d[key], float).ravel()
        fl = (
            np.asarray(d["FL"], float).ravel()
            if "FL" in d
            else np.full(pa.shape, np.nan)
        )
        n = min(len(pa), len(ang), len(fl))
        out.append(
            AnkleImageTrial(hit.group(1), int(hit.group(2)), ang[:n], fl[:n], pa[:n])
        )
    return out
