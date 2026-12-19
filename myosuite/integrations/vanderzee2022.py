# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint kinetics of van der Zee, Mundinger & Kuo 2022 (*Sci Data* 9:704; CC BY 4.0).

Nine subjects (p1-p9) on a split-belt treadmill at 33 speed/step conditions; Visual3D
leg-only inverse dynamics. The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/vanderzee2022`` (see its ``README.md``). This module reads
``five_strides/p<N>_5StridesData.mat`` (MATLAB v5 structs, read with SciPy as data):
``data[trial - 1].Link_Model_Based.r_{hip,kne,ank}_{angle,moment,power}`` at 120 Hz
(``(n, 3)``, column 0 sagittal, 1 frontal) and ``data[trial - 1].Force.force{1,2}``
(belt plates, N, z vertical) at 1200 Hz over the same five strides, and
``trial_look_up.xlsx`` (trial -> speed and condition).

Conventions, checked on the data (``test_joint_kinetics.py``):

- each power column is the moment times the angle's time derivative (r > 0.9), so each
  moment has the sign convention of its angle;
- sagittal: hip flexion positive, knee flexion **negative** (negated here, angle and
  moment, to the model's flexion-positive convention), ankle dorsiflexion positive
  (plantarflexor moment negative, peak about -1.5 N m/kg);
- frontal hip: the stance moment is dominantly negative (the abductor double hump), so
  adduction is positive as in the model; the hip rotation column is not used.
- Moments are N m/kg and powers W/kg. The plate under the right foot is the one whose
  vertical force follows the right ankle moment (plate 2 in the trials checked);
  heel strikes are its rising crossings of :data:`CONTACT_N`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk

if TYPE_CHECKING:
    from myosuite.biomechanics.clip_consistency import PlateStance

MARKER_HZ = 120.0
FORCE_HZ = 1200.0
CONTACT_N = 50.0
"""Vertical-force threshold of a heel strike [N] (the 5-strides files carry no mass)."""

COLUMNS: dict[str, tuple[str, int, float]] = {
    "hip_flexion": ("hip", 0, 1.0),
    "hip_adduction": ("hip", 1, 1.0),
    "knee_angle": ("kne", 0, -1.0),
    "ankle_angle": ("ank", 0, 1.0),
}
"""Model coordinate -> (joint stem, column, sign to the model convention)."""


def dataset_root(refs: Path) -> Path:
    """The van der Zee folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "vanderzee2022"


def trial_table(root: Path) -> dict[int, tuple[float, str]]:
    """``trial -> (speed m/s, condition)`` from ``trial_look_up.xlsx``."""
    from myosuite.integrations.gait120 import xlsx_rows  # noqa: PLC0415

    out = {}
    for row in xlsx_rows(Path(root) / "trial_look_up.xlsx")[1:]:
        if len(row) >= 3 and row[0].strip().isdigit():
            out[int(row[0])] = (round(float(row[1]), 3), row[2].strip())
    return out


def preferred_trials(root: Path, speed_m_s: float) -> list[int]:
    """Preferred-walking trials at the tabulated speed nearest *speed_m_s*."""
    tab = {t: v for t, v in trial_table(root).items() if v[1] == "Preferred Walking"}
    best = min({v[0] for v in tab.values()}, key=lambda s: abs(s - speed_m_s))
    return sorted(t for t, v in tab.items() if v[0] == best)


def preferred_walking_trials(root: Path) -> list[int]:
    """All preferred-walking trials (0.7-2.0 m/s), ordered by trial number."""
    return sorted(
        t for t, v in trial_table(root).items() if v[1] == "Preferred Walking"
    )


def load_subject(root: Path, subject: int) -> np.ndarray:
    """The ``data`` struct array of one subject's 5-strides file."""
    from scipy.io import loadmat  # noqa: PLC0415

    path = Path(root) / "five_strides" / f"p{subject}_5StridesData.mat"
    return loadmat(path, squeeze_me=True, struct_as_record=False)["data"]


def _right_plate(trial: object, ankle: np.ndarray) -> np.ndarray:
    """Vertical force of the plate under the right foot, resampled to the marker clock."""
    n = len(ankle)
    best, fz = -np.inf, None
    for k in (1, 2):
        f = np.asarray(getattr(trial.Force, f"force{k}"), dtype=float)[:, 2]
        tf = np.arange(len(f)) / FORCE_HZ
        g = np.interp(np.arange(n) / MARKER_HZ, tf, np.nan_to_num(f))
        r = np.corrcoef(g, np.abs(np.nan_to_num(ankle)))[0, 1]
        if r > best:
            best, fz = r, f
    return fz


def trial_cycles(
    trial: object, subject: str, speed_m_s: float, points: int = 101
) -> jk.KineticCycles | None:
    """Right-leg cycles of one trial struct (``None`` without link-model data)."""
    from myosuite.biomechanics.rollout_record import gait_events  # noqa: PLC0415

    lm = getattr(trial, "Link_Model_Based", None)
    try:
        ank = np.asarray(lm.r_ank_moment, dtype=float)[:, 0]
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    fz = _right_plate(trial, ank)
    tf = np.arange(len(fz)) / FORCE_HZ
    hs = gait_events(np.nan_to_num(fz), tf, CONTACT_N)[0]
    cyc = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    cyc = cyc[(np.diff(cyc, axis=1)[:, 0] > 0.6) & (np.diff(cyc, axis=1)[:, 0] < 2.0)]
    if not len(cyc):
        return None
    t = np.arange(len(ank)) / MARKER_HZ
    cyc = cyc[cyc[:, 1] <= t[-1]]
    coords = tuple(COLUMNS)
    k, n = len(cyc), len(coords)
    out = {key: np.full((k, points, n), np.nan) for key in ("moment", "power", "angle")}
    for c, (name, (stem, col, s)) in enumerate(COLUMNS.items()):
        for key, field in (
            ("moment", "moment"),
            ("power", "power"),
            ("angle", "angle"),
        ):
            x = np.asarray(getattr(lm, f"r_{stem}_{field}"), dtype=float)[:, col]
            out[key][:, :, c] = jk.cycle_average(
                (1.0 if key == "power" else s) * x, t, cyc, points
            )[0]
    return jk.KineticCycles(
        source="vanderzee2022", subject=np.array([subject] * k), coordinates=coords, **out,
        stride_s=np.diff(cyc, axis=1)[:, 0], speed_m_s=np.full(k, float(speed_m_s)),
        notes={"side": "r", "sign": "knee angle and moment negated (flexion positive)"},
    )  # fmt: skip


C3D_DIR = Path("data") / "Level 1 - C3D files"
"""Raw C3D trials under the dataset root: ``p<N>_c3dfiles/p<N>_trial<T>.c3d`` and
``p<N>_standing_1.c3d``."""
LEVEL3_ZIP = Path("archives") / "Level_3_-_MATLAB_files.zip"
"""Visual3D exports (not extracted; members are read in memory)."""
LAB_TO_MODEL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""Rotation of lab vectors into the model's frame (x forward, y left, z up). The lab
has +x to the subject's left, +y backward along the belts (the belts run toward +y)
and +z up; checked on the markers (the toe markers lead the heel markers toward -y,
left-foot markers at +x)."""
BELT_SIDES = ("left", "right")
"""Force platforms 1 and 2 (C3D order): the left belt lies at lab +x."""
BELT_SURFACE_Z_M = 0.0
"""Height of the belt surface in the lab [m]. The C3D corners (and Visual3D's centre
of pressure, on the same line of action) lie 174.6 mm lower; the foot markers put the
floor at the lab origin (the fifth-metatarsal markers sit 27-60 mm above it in
midstance)."""


FORCE_LOWPASS_HZ = 15.0
"""Default low-pass of the belt forces and moments [Hz] (as the Camargo belts')."""


def c3d_path(root: Path, subject: int, trial: int | str) -> Path:
    """C3D file of *trial* (number, or ``"standing"``) of subject ``p<subject>``.

    The standing trial is ``p<N>_standing_1.c3d`` or ``p<N>_standing.c3d``.
    """
    folder = Path(root) / C3D_DIR / f"p{subject}_c3dfiles"
    if trial != "standing":
        return folder / f"p{subject}_trial{int(trial)}.c3d"
    one = folder / f"p{subject}_standing_1.c3d"
    return one if one.is_file() else folder / f"p{subject}_standing.c3d"


@dataclass(frozen=True)
class RawTrial:
    """Markers and belt forces of one C3D trial, in the model's frame.

    Attributes:
        subject: Subject code (``p<N>``).
        trial: Trial number, or ``"standing"``.
        marker_names: Marker labels.
        markers: ``(T, M, 3)`` positions [m] (NaN where missing).
        marker_rate: Marker frame rate [Hz].
        force: ``(S, 2, 3)`` ground reaction on the subject of the left and right
            belt [N], zeroed on each belt's unloaded samples.
        cop: ``(S, 2, 3)`` centre of pressure on the belt surface [m] (NaN where the
            belt carries under :data:`CONTACT_N`).
        free_moment: ``(S, 2)`` vertical free moment about the centre of pressure [N m].
        force_rate: Force sample rate [Hz].
        surface_above_origin: Height of the belt surface above the platforms'
            moment origin [m].
    """

    subject: str
    trial: int | str
    marker_names: tuple[str, ...]
    markers: np.ndarray
    marker_rate: float
    force: np.ndarray
    cop: np.ndarray
    free_moment: np.ndarray
    force_rate: float
    surface_above_origin: float

    def marker(self, name: str) -> np.ndarray:
        """``(T, 3)`` positions of one marker [m]."""
        return self.markers[:, self.marker_names.index(name)]


def _plate_frame(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plate-to-lab rotation and corner centre [mm] of a C3D force platform."""
    c = np.asarray(corners, dtype=float)
    x = c[0] - c[1]
    y = c[1] - c[2]
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1), c.mean(axis=0)


def _unloaded_baseline(
    v: np.ndarray, cal: np.ndarray, up: float, rate: float
) -> np.ndarray:
    """Channel offsets [V] over a plate's unloaded samples.

    Load only raises the upward reaction (``up``: sign of the plate z axis on the lab
    vertical), so after a 15 Hz low-pass the unloaded samples lie within
    :data:`CONTACT_N` of its 10th percentile; the offsets are the channels' medians there.
    """
    load = jk.lowpass(up * (v @ cal[:, 2]), rate, FORCE_LOWPASS_HZ)
    quiet = load <= np.quantile(load, 0.1) + CONTACT_N
    return np.median(v[quiet], axis=0)


def raw_trial(
    root: Path,
    subject: int,
    trial: int | str,
    lowpass_hz: float | None = FORCE_LOWPASS_HZ,
) -> RawTrial:
    """Markers and belt forces of a C3D trial (lab data rotated by :data:`LAB_TO_MODEL`).

    The analog channels of each Bertec platform (type 4) are calibrated with
    ``FORCE_PLATFORM:CAL_MATRIX`` (stored column-major), less their median over the
    belt's unloaded samples; they are the reaction on the subject in plate axes, as
    Visual3D's ``force1/2`` (checked on p3 T21: within 2-8 N). The zeroing needs the
    belts to be unloaded part of the time (walking); in a standing trial it removes the
    load. Files without ``FORCE_PLATFORM:CHANNEL`` use channels 1-12; files without
    force-platform data give empty force arrays.

    The moments are about the platform origin, ``FORCE_PLATFORM:ORIGIN`` from the centre
    of the working surface the ``CORNERS`` span (c3d.org, type 4; zero in these files,
    whose corners lie 174.6 mm below the belt). The centre of pressure is where the
    wrench's line of action meets the belt surface (:data:`BELT_SURFACE_Z_M`), from
    forces and moments low-passed at *lowpass_hz* (the raw 1200 Hz centre of pressure
    swings by tens of cm at loading and unloading).

    Args:
        root: Dataset root (:func:`dataset_root`).
        subject: Subject number.
        trial: Trial number, or ``"standing"``.
        lowpass_hz: Zero-lag low-pass of the calibrated forces and moments
            (``None``: unfiltered).

    Returns:
        The trial.
    """
    from myosuite.integrations.capture.c3d import read_c3d  # noqa: PLC0415

    d = read_c3d(c3d_path(root, subject, trial))
    unit = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}[
        str(d.parameters["POINT"]["UNITS"]).strip("\x00 ").lower()
    ]
    markers = (d.points * unit) @ LAB_TO_MODEL.T
    fp = d.parameters.get("FORCE_PLATFORM", {})
    chans = np.asarray(fp.get("CHANNEL", np.arange(1, 13).reshape(2, 6)), dtype=int) - 1
    n = len(d.analog) if d.analog.shape[1] >= 12 and "CAL_MATRIX" in fp else 0
    force, cop = np.zeros((n, 2, 3)), np.full((n, 2, 3), np.nan)
    free = np.zeros((n, 2))
    origin = np.asarray(fp.get("ORIGIN", np.zeros((2, 3))), dtype=float) * unit
    height = 0.0
    for k in range(2 if n else 0):
        cal = np.asarray(fp["CAL_MATRIX"][k], dtype=float)
        rot, centre = _plate_frame(np.asarray(fp["CORNERS"][k], dtype=float) * unit)
        v = d.analog[:, chans[k]]
        v = v - _unloaded_baseline(v, cal, float(np.sign(rot[2, 2])), d.analog_rate)
        w = jk.lowpass(v @ cal, d.analog_rate, lowpass_hz)  # CAL is column-major
        f, mom = w[:, :3] @ rot.T, w[:, 3:] * 1e-3 @ rot.T
        o = centre - rot @ origin[k]
        rz = BELT_SURFACE_Z_M - o[2]
        height = float(rz)
        fz = np.where(np.abs(f[:, 2]) > 1e-6, f[:, 2], np.nan)
        rx = (rz * f[:, 0] - mom[:, 1]) / fz
        ry = (mom[:, 0] + rz * f[:, 1]) / fz
        p_lab = o + np.stack([rx, ry, np.full(n, rz)], 1)
        force[:, k] = f @ LAB_TO_MODEL.T
        loaded = f[:, 2] > CONTACT_N
        cop[loaded, k] = (p_lab @ LAB_TO_MODEL.T)[loaded]
        free[:, k] = mom[:, 2] - rx * f[:, 1] + ry * f[:, 0]
    return RawTrial(
        subject=f"p{subject}", trial=trial, marker_names=d.labels, markers=markers,
        marker_rate=d.point_rate, force=force, cop=cop, free_moment=free,
        force_rate=d.analog_rate, surface_above_origin=height,
    )  # fmt: skip


def subject_mass_height(root: Path, subject: int) -> tuple[float, float]:
    """``(mass kg, height m)`` stored in the subject's Visual3D exports (read in memory)."""
    import io  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from scipy.io import loadmat  # noqa: PLC0415

    with zipfile.ZipFile(Path(root) / LEVEL3_ZIP) as z:
        stem = f"p{subject}export_T"
        name = sorted(n for n in z.namelist() if Path(n).name.startswith(stem))[0]
        with z.open(name) as fh:
            m = loadmat(
                io.BytesIO(fh.read()),
                variable_names=["subjectMass", "subjectHeight"],
                squeeze_me=True,
            )
    return float(m["subjectMass"]), float(m["subjectHeight"])


def belt_events(
    trial: RawTrial, lowpass_hz: float = 15.0, min_phase_s: float = 0.1
) -> dict[str, np.ndarray]:
    """Heel strikes and toe-offs [s, trial clock] of each foot from its belt's vertical force.

    Stance is a vertical force over :data:`CONTACT_N` after a ``lowpass_hz`` low-pass;
    stance or swing runs shorter than *min_phase_s* are merged.

    Returns:
        ``{left,right}_{heel_strike,toe_off}`` times.
    """
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    fz = jk.lowpass(trial.force[:, :, 2], trial.force_rate, lowpass_hz)
    st = tc.clean_runs(fz > CONTACT_N, max(1, round(min_phase_s * trial.force_rate)))
    t = np.arange(1, len(fz)) / trial.force_rate
    out = {}
    for s, side in enumerate(BELT_SIDES):
        e = np.diff(st[:, s].astype(int))
        out[f"{side}_heel_strike"] = t[e == 1]
        out[f"{side}_toe_off"] = t[e == -1]
    return out


def visual3d_moments(
    root: Path, subject: int, trial: int
) -> dict[str, np.ndarray] | None:
    """The authors' Visual3D link-model moments of a trial (Level 3 export, read in memory).

    Returns:
        ``{l,r}_{ank,kne,hip}_moment`` ``(T, 3)`` at the marker rate on the C3D clock
        [N m/kg, column 0 sagittal], or ``None`` if the export has no such trial.
    """
    import io  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from scipy.io import loadmat  # noqa: PLC0415

    keys = [f"{s}_{j}_moment" for s in "lr" for j in ("ank", "kne", "hip")]
    with zipfile.ZipFile(Path(root) / LEVEL3_ZIP) as z:
        tail = f"p{subject}export_T{trial:02d}.mat"
        name = next((n for n in z.namelist() if n.endswith(tail)), None)
        if name is None:
            return None
        lv = loadmat(io.BytesIO(z.read(name)), squeeze_me=True, variable_names=keys)
    return {k: np.asarray(lv[k], dtype=float) for k in keys if k in lv}


def carries_ground_reaction(
    raw: RawTrial,
    mass_kg: float,
    moment: np.ndarray,
    cycles: np.ndarray,
    side: str = "r",
    min_slope: float = 0.5,
) -> np.ndarray:
    """Whether each cycle's (or stance's) exported ankle moment follows its belt's ground reaction.

    Three failures of the authors' export are rejected, each over the cycle's single
    support of *side* (its belt loaded, the other one not):

    - no single support (under 10 frames): a foot on both belts;
    - the belt's centre of pressure behind the malleolus midpoint on average: it lies
      under the stance foot, about 96 mm ahead of the malleoli at mid-stance (this
      data set), so the ankle markers' labels are swapped, and Visual3D's model with
      them;
    - a least-squares slope of the exported moment on the quasi-static moment of the
      belt's vertical force about the malleoli, ``-Fz d / m``, under *min_slope*: the
      slope is about 1 when the export carries the force, about 0 for a stance
      Visual3D computed without it (an ankle moment of about 0); an offset between
      Visual3D's and the C3D centre of pressure moves only the intercept.

    Args:
        raw: The trial (:func:`raw_trial`).
        mass_kg: Body mass.
        moment: ``(T,)`` exported ankle moment of *side* [N m/kg, model sign] on the
            marker clock.
        cycles: ``(K, 2)`` cycle (or stance) start and end [s].
        side: ``"r"`` or ``"l"``.
        min_slope: Least slope of a valid cycle.

    Returns:
        ``(K,)`` validity.
    """
    k = BELT_SIDES.index("right" if side == "r" else "left")
    tm = np.arange(min(len(moment), len(raw.markers))) / raw.marker_rate
    i = np.minimum(np.round(tm * raw.force_rate).astype(int), len(raw.force) - 1)
    fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, FORCE_LOWPASS_HZ)[i]
    s = side.upper()
    ankle = 0.5 * (raw.marker(f"{s}LML") + raw.marker(f"{s}MML"))[: len(tm), 0]
    ahead = raw.cop[i, k, 0] - ankle
    quasi = -fz[:, k] * ahead / mass_kg
    single = (fz[:, k] > CONTACT_N) & (fz[:, 1 - k] <= CONTACT_N)
    ok = np.zeros(len(cycles), bool)
    for c, (t0, t1) in enumerate(cycles):
        w = (
            single
            & (tm >= t0)
            & (tm < t1)
            & np.isfinite(quasi)
            & np.isfinite(moment[: len(tm)])
        )
        if w.sum() < 10:
            continue
        x = quasi[w] - quasi[w].mean()
        slope_ok = float(
            x @ (moment[: len(tm)][w] - moment[: len(tm)][w].mean())
        ) >= min_slope * float(x @ x)
        ok[c] = slope_ok and float(ahead[w].mean()) > 0.0
    return ok


def export_cycles(
    root: Path,
    subject: int,
    trial: int,
    raw: RawTrial | None = None,
    points: int = 101,
    stride_s: tuple[float, float] = (0.6, 2.0),
    stride_tol: float = 0.2,
) -> jk.KineticCycles | None:
    """Right-leg cycles of a whole trial from the authors' Visual3D export (Level 3).

    The export's link-model angles, moments and powers (:data:`COLUMNS`) are cut at the
    right belt's heel strikes (:func:`belt_events`, C3D clock) into every complete
    cycle of *stride_s* duration, within *stride_tol* of the trial's median (a step onto
    the other belt splits or merges the belt's cycles), whose stance carries its ground
    reaction (:func:`carries_ground_reaction`).

    Args:
        root: Dataset root.
        subject: Subject number.
        trial: Trial number.
        raw: The trial, if already read (:func:`raw_trial`).
        points: Samples per cycle.
        stride_s: Accepted cycle durations [s].
        stride_tol: Accepted relative deviation from the median cycle duration.

    Returns:
        The cycles, or ``None`` if the export has no such trial.
    """
    import io  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from scipy.io import loadmat  # noqa: PLC0415

    keys = [
        f"r_{stem}_{f}"
        for stem in ("hip", "kne", "ank")
        for f in ("angle", "moment", "power")
    ]
    with zipfile.ZipFile(Path(root) / LEVEL3_ZIP) as z:
        tail = f"p{subject}export_T{trial:02d}.mat"
        name = next((n for n in z.namelist() if n.endswith(tail)), None)
        if name is None:
            return None
        lv = loadmat(io.BytesIO(z.read(name)), squeeze_me=True, variable_names=keys)
    raw = raw_trial(root, subject, trial) if raw is None else raw
    hs = belt_events(raw)["right_heel_strike"]
    cyc = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    dur = np.diff(cyc, axis=1)[:, 0]
    n = len(np.asarray(lv["r_ank_moment"]))
    cyc = cyc[
        (dur >= stride_s[0])
        & (dur <= stride_s[1])
        & (cyc[:, 1] <= (n - 1) / raw.marker_rate)
    ]
    dur = np.diff(cyc, axis=1)[:, 0]
    cyc = cyc[np.abs(dur / np.median(dur) - 1.0) <= stride_tol] if len(cyc) else cyc
    ank = COLUMNS["ankle_angle"]
    moment = ank[2] * np.asarray(lv["r_ank_moment"], dtype=float)[:, ank[1]]
    cyc = cyc[
        carries_ground_reaction(raw, subject_mass_height(root, subject)[0], moment, cyc)
    ]
    t = np.arange(n) / raw.marker_rate
    out = {
        k: np.full((len(cyc), points, len(COLUMNS)), np.nan)
        for k in ("moment", "power", "angle")
    }
    for c, (stem, col, s) in enumerate(COLUMNS.values()):
        for key in out:
            x = np.asarray(lv[f"r_{stem}_{key}"], dtype=float)[:, col]
            out[key][:, :, c] = jk.cycle_average(
                (1.0 if key == "power" else s) * x, t, cyc, points
            )[0]
    return jk.KineticCycles(
        source=f"vanderzee2022/p{subject} T{trial} (Visual3D export)", subject=np.array([f"p{subject}"] * len(cyc)),
        coordinates=tuple(COLUMNS), **out, stride_s=np.diff(cyc, axis=1)[:, 0],
        speed_m_s=np.full(len(cyc), float(trial_table(root)[trial][0])),
        notes={"side": "r", "sign": "knee angle and moment negated (flexion positive)",
               "cycles": "right belt heel strikes (belt_events) on the C3D clock"},
    )  # fmt: skip


def plate_stance(
    root: Path, subject: int, trial: int, side: str = "r", raw: RawTrial | None = None
) -> PlateStance:
    """A trial's stances of one leg with its belt centre of pressure from the ankle.

    The ankle centre is the midpoint of the malleolus markers (Visual3D's ankle
    centre), the walking direction the model frame's x; stance and single support come
    from the belts' vertical force (:func:`belt_events`' rule). The ankle moment is
    Visual3D's (:func:`visual3d_moments`; NaN without an export, and over a stance
    computed without its ground reaction, :func:`carries_ground_reaction`).

    Args:
        root: Dataset root.
        subject: Subject number.
        trial: Trial number.
        side: ``"r"`` or ``"l"``.
        raw: The trial, if already read (:func:`raw_trial`).

    Returns:
        The stances, on the C3D clock.
    """
    from myosuite.biomechanics.clip_consistency import PlateStance  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    raw = raw_trial(root, subject, trial) if raw is None else raw
    k = BELT_SIDES.index("right" if side == "r" else "left")
    tf = np.arange(len(raw.force)) / raw.force_rate
    tm = np.arange(len(raw.markers)) / raw.marker_rate
    fz = jk.lowpass(raw.force[:, :, 2], raw.force_rate, FORCE_LOWPASS_HZ)
    on = tc.clean_runs(fz > CONTACT_N, max(1, round(0.1 * raw.force_rate)))
    s = side.upper()
    ankle = 0.5 * (raw.marker(f"{s}LML") + raw.marker(f"{s}MML"))
    edges = np.diff(np.r_[False, on[:, k], False].astype(int))
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    whole = (a > 0) & (b < len(tf) - 1)
    v3d = visual3d_moments(root, subject, trial)
    moment = np.full(len(tf), np.nan)
    if v3d is not None:
        x = np.asarray(v3d[f"{side}_ank_moment"][:, 0], dtype=float)
        stances = np.stack([tf[a[whole]], tf[b[whole]]], 1)
        bad = ~carries_ground_reaction(
            raw,
            subject_mass_height(root, subject)[0],
            COLUMNS["ankle_angle"][2] * x,
            stances,
            side,
        )
        tx = np.arange(len(x)) / raw.marker_rate
        for t0, t1 in stances[bad]:
            x = np.where((tx >= t0) & (tx <= t1), np.nan, x)
        moment = np.interp(tf, tx, x)
    return PlateStance(
        time=tf,
        cop_ahead_m=raw.cop[:, k, 0] - np.interp(tf, tm, ankle[:, 0]),
        single_support=on[:, k] & ~on[:, 1 - k],
        stances=np.stack([tf[a[whole]], tf[b[whole]]], 1),
        ankle_moment_nm_kg=moment,
    )


def midstance_spread(
    root: Path, speed_m_s: float = 1.25, subjects: range | list[int] = range(1, 10)
) -> dict[str, Any]:
    """Between-subject spread of the measured mid-stance centre of pressure and ankle moment.

    Per trial and leg, the mean over stances of the belt centre of pressure ahead of
    the malleoli midpoint and of Visual3D's ankle moment over
    :data:`~myosuite.biomechanics.clip_consistency.MIDSTANCE` in single support
    (:func:`~myosuite.biomechanics.clip_consistency.midstance_plate_check` on the plate
    alone); per subject the median over its preferred-walking trials at the speed
    nearest *speed_m_s* and both legs.

    Returns:
        ``cop_ahead_m`` and ``ankle_nm_kg``: ``mean`` and ``sd`` (ddof 1) over subjects
        and the ``subjects`` medians; ``n_subjects``; ``trials``.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415

    trials = preferred_trials(root, speed_m_s)
    per: dict[str, dict[str, list[float]]] = {}
    for p in subjects:
        for tr in trials:
            if not c3d_path(root, p, tr).is_file():
                continue
            raw = raw_trial(root, p, tr)
            for side in "rl":
                ps = plate_stance(root, p, tr, side, raw)
                r = cc.midstance_plate_check(
                    ps, ps.time, ps.cop_ahead_m, ps.ankle_moment_nm_kg
                )
                rec = per.setdefault(f"p{p}", {"cop_ahead_m": [], "ankle_nm_kg": []})
                rec["cop_ahead_m"].append(r["plate_cop_ahead_m"])
                rec["ankle_nm_kg"].append(r["plate_ankle_nm_kg"])
    out: dict[str, Any] = {"n_subjects": len(per), "trials": trials}
    for key in ("cop_ahead_m", "ankle_nm_kg"):
        med = {p: float(np.nanmedian(v[key])) for p, v in per.items()}
        x = np.array([v for v in med.values() if np.isfinite(v)])
        out[key] = {
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
            "subjects": med,
        }
    return out


def belt_speed(trial: RawTrial, lowpass_hz: float = 15.0) -> float:
    """Measured belt speed [m/s]: median backward speed of the flat stance foot.

    The calcaneus and fifth-metatarsal markers of each foot are taken while its belt
    carries over 80 % of the body weight (the trial's median total vertical force),
    when the foot lies flat on the belt.
    """
    fz = jk.lowpass(trial.force[:, :, 2], trial.force_rate, lowpass_hz)
    bw = float(np.median(fz.sum(axis=1)))
    tf = np.arange(len(fz)) / trial.force_rate
    tm = np.arange(len(trial.markers)) / trial.marker_rate
    speeds = []
    for s, pre in enumerate("LR"):
        flat = np.interp(tm, tf, fz[:, s]) > 0.8 * bw
        for name in ("CAL", "5TH"):
            v = np.gradient(trial.marker(f"{pre}{name}")[:, 0], 1.0 / trial.marker_rate)
            speeds.append(-v[flat & np.isfinite(v)])
    return float(np.median(np.concatenate(speeds)))


TRIADS = tuple(f"{s}{seg}" for seg in ("TH", "SH") for s in "LR")
"""Rigid three-marker clusters (``LTH`` = ``LTH1``-``LTH3``)."""
TRIAD_TOL_M = 0.008
"""Largest change of a triad's inter-marker distance from the standing trial [m]
(measured: 0-5 mm on clean trials; a moved or swapped marker 17-39 mm)."""
SPAN_TOL_M = 0.015
"""Largest change of the acromion span from the standing trial [m] (measured: 1-12 mm
on p3, p4, p6-p8; 20-60 mm where the upper-body markers were moved, p1, p2, p5)."""
MIN_DURATION_S = 20.0
"""Shortest usable walking trial [s]."""
BALANCE_TOL_BW = (0.02, 0.95, 1.10)
"""Belt balance limits: ``|mean fore-aft|`` and the mean vertical force range [BW]."""


def _median_distances(trial: RawTrial, names: tuple[str, ...]) -> np.ndarray:
    pairs = [(0, 1), (0, 2), (1, 2)]
    with np.errstate(invalid="ignore"):
        return np.array([
            np.nanmedian(np.linalg.norm(trial.marker(names[a]) - trial.marker(names[b]), axis=1))
            for a, b in pairs
        ])  # fmt: skip


def triad_relabels(standing: RawTrial, walking: RawTrial) -> dict[str, str]:
    """``label -> correct label`` of triads whose labels are permuted against *standing*.

    A permutation is returned only when the triad's distances miss the standing ones
    by over :data:`TRIAD_TOL_M` and exactly one permutation brings them within it.
    """
    import itertools  # noqa: PLC0415

    out: dict[str, str] = {}
    for tri in TRIADS:
        names = tuple(f"{tri}{i}" for i in (1, 2, 3))
        if not all(
            n in standing.marker_names and n in walking.marker_names for n in names
        ):
            continue
        ref = _median_distances(standing, names)
        if np.abs(_median_distances(walking, names) - ref).max() <= TRIAD_TOL_M:
            continue
        fits = [pm for pm in itertools.permutations(names) if pm != names
                and np.abs(_median_distances(walking, pm) - ref).max() <= TRIAD_TOL_M]  # fmt: skip
        if len(fits) == 1:
            out |= {
                got: want
                for got, want in zip(fits[0], names, strict=True)
                if got != want
            }
    return out


def relabel(trial: RawTrial, mapping: dict[str, str]) -> RawTrial:
    """*trial* with its marker labels renamed by *mapping* (``old -> new``)."""
    import dataclasses  # noqa: PLC0415

    names = tuple(mapping.get(n, n) for n in trial.marker_names)
    return dataclasses.replace(trial, marker_names=names)


@dataclass(frozen=True)
class TrialCheck:
    """Outcome of :func:`check_trial`.

    Attributes:
        usable: The trial may be fitted.
        reasons: Why it may not (empty when usable).
        relabel: Label repairs to apply before the fit (:func:`relabel`).
        measures: The measured quantities (mm, s, body weights).
    """

    usable: bool
    reasons: tuple[str, ...]
    relabel: dict[str, str]
    measures: dict[str, float]


def check_trial(
    root: Path, subject: int, trial: int, max_gap_s: float = 0.1
) -> TrialCheck:
    """Consistency of a walking trial with the subject's standing trial, before a fit.

    Checks the rigid triads (after any unambiguous label repair), the acromion span,
    marker gaps longer than *max_gap_s*, the duration and the belts' force balance.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415

    standing = raw_trial(root, subject, "standing")
    walking = raw_trial(root, subject, trial)
    fix = triad_relabels(standing, walking)
    walking = relabel(walking, fix)
    reasons, meas = [], {}
    for tri in TRIADS:
        names = tuple(f"{tri}{i}" for i in (1, 2, 3))
        if all(n in walking.marker_names and n in standing.marker_names for n in names):
            dev = float(
                np.abs(
                    _median_distances(walking, names)
                    - _median_distances(standing, names)
                ).max()
            )
            meas[f"{tri}_triad_change_mm"] = 1e3 * dev
            if dev > TRIAD_TOL_M:
                reasons.append(f"{tri} triad distances change by {1e3 * dev:.0f} mm")
    if all(
        n in walking.marker_names and n in standing.marker_names for n in ("LAC", "RAC")
    ):
        span = [float(np.nanmedian(np.linalg.norm(t.marker("LAC") - t.marker("RAC"), axis=1)))
                for t in (standing, walking)]  # fmt: skip
        meas["acromion_span_change_mm"] = 1e3 * (span[1] - span[0])
        if abs(span[1] - span[0]) > SPAN_TOL_M:
            reasons.append(
                f"acromion span {1e3 * span[0]:.0f} -> {1e3 * span[1]:.0f} mm (markers moved)"
            )
    else:
        reasons.append("no acromion markers")
    longest = 0
    for i in range(len(walking.marker_names)):
        miss = np.r_[False, np.isnan(walking.markers[:, i, 0]), False].astype(int)
        runs = np.flatnonzero(np.diff(miss) == -1) - np.flatnonzero(np.diff(miss) == 1)
        longest = max(longest, int(runs.max()) if len(runs) else 0)
    meas["longest_gap_s"] = longest / walking.marker_rate
    if longest / walking.marker_rate > max_gap_s:
        reasons.append(f"marker gap of {longest / walking.marker_rate:.2f} s")
    meas["duration_s"] = len(walking.markers) / walking.marker_rate
    if meas["duration_s"] < MIN_DURATION_S:
        reasons.append(f"trial lasts {meas['duration_s']:.1f} s")
    mass, _ = subject_mass_height(root, subject)
    tot = walking.force.sum(axis=1) / (mass * cc.GRAVITY)
    meas["fore_aft_mean_bw"], meas["vertical_mean_bw"] = (
        float(tot[:, 0].mean()),
        float(tot[:, 2].mean()),
    )
    fa, lo, hi = BALANCE_TOL_BW
    if abs(meas["fore_aft_mean_bw"]) > fa or not lo <= meas["vertical_mean_bw"] <= hi:
        reasons.append(
            f"belt balance fore-aft {meas['fore_aft_mean_bw']:+.3f}, vertical {meas['vertical_mean_bw']:.3f} BW"
        )
    return TrialCheck(not reasons, tuple(reasons), fix, meas)


MARKER_BODIES: dict[str, str] = {
    "SACR": "pelvis", "LASI": "pelvis", "RASI": "pelvis",
    "{s}GTR": "femur_{side}", "{s}TH1": "femur_{side}", "{s}TH2": "femur_{side}",
    "{s}TH3": "femur_{side}", "{s}LEP": "femur_{side}", "{s}MEP": "femur_{side}",
    "{s}SH1": "tibia_{side}", "{s}SH2": "tibia_{side}", "{s}SH3": "tibia_{side}",
    "{s}LML": "tibia_{side}", "{s}MML": "tibia_{side}",
    "{s}CAL": "calcn_{side}", "{s}5TH": "calcn_{side}",
    "{s}AC": "scapula_{side}", "{s}EP": "humerus_{side}", "{s}WR": "radius_{side}",
}  # fmt: skip
"""Marker -> model body (``{s}`` ``L``/``R``, ``{side}`` ``l``/``r``). Labels checked on
p3 T21: SACR, ASIS, greater trochanters, thigh and shank clusters of three, femoral
epicondyles (``LEP``/``MEP``), malleoli (``LML``/``MML``), calcaneus, fifth metatarsal
head, acromion (``AC``), elbow (``EP``) and wrist (``WR``). No head or toe markers."""

STATIC_POSTURE: tuple[tuple[str, float, float], ...] = tuple(
    (f"{j}_{side}", 0.0, w)
    for side in "lr"
    for j, w in (("mtp_angle", 0.2), ("subtalar_angle", 0.02), ("deviation", 0.05),
                 ("flexion", 0.05), ("pro_sup", 0.02))
)  # fmt: skip
"""Posture priors (joint, value, metres per radian) of the fit: the MTP and the wrist
carry no marker; subtalar and forearm rotation are weakly set by the markers."""


def metatarsal_body(side: str, model: Any = None) -> str:
    """Body that carries the metatarsals of one side: ``forefoot_<side>`` on a body with
    the midfoot joint (``enable_midfoot`` splits the foot at the Chopart line), else
    ``calcn_<side>``.

    Args:
        side: ``l`` or ``r``.
        model: Compiled model (``None``: the rigid foot).
    """
    import mujoco  # noqa: PLC0415

    fore = f"forefoot_{side}"
    if (
        model is not None
        and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fore) >= 0
    ):
        return fore
    return f"calcn_{side}"


def sole_landmarks(side: str, model: Any = None) -> dict[str, Any]:
    """Plantar bone landmarks of one side: the lowest calcaneus and fifth-metatarsal-head
    vertices (the latter on :func:`metatarsal_body` of *model*)."""
    from myosuite.biomechanics.marker_ik import MeshLandmark as L  # noqa: PLC0415

    s, sg = side.upper(), 1.0 if side == "l" else -1.0
    return {
        f"{s}HEEL_SOLE": L(f"calcn_{side}", (0.0, 0.0, -1.0), (0, -0.03, 0.04)),
        f"{s}MT5_SOLE": L(
            metatarsal_body(side, model),
            (0.0, 0.0, -1.0),
            (0, -0.03, 0.0),
            (1, sg),
            ref=f"toes_{side}",
        ),
    }


def pelvis_frame(
    lasi: np.ndarray, rasi: np.ndarray, back: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(origin, R)`` of the pelvis frame of two ASIS points and a posterior point.

    Origin at the ASIS midpoint; y toward the left ASIS; x forward, perpendicular to y,
    in the plane of the three points; z up.
    """
    o = 0.5 * (np.asarray(lasi) + np.asarray(rasi))
    y = np.asarray(lasi) - np.asarray(rasi)
    y = y / np.linalg.norm(y)
    x = o - np.asarray(back)
    x = x - (x @ y) * y
    x = x / np.linalg.norm(x)
    return o, np.stack([x, y, np.cross(x, y)], axis=1)


def marker_bodies(labels: tuple[str, ...], model: Any = None) -> dict[str, str]:
    """``marker -> body`` for the labels of :data:`MARKER_BODIES` present in *labels*; the
    fifth-metatarsal marker on :func:`metatarsal_body` of *model*."""
    out = {}
    for pattern, body in MARKER_BODIES.items():
        for s, side in (("L", "l"), ("R", "r")):
            name = pattern.format(s=s)
            if name in labels:
                out[name] = body.format(side=side)
                if pattern == "{s}5TH":
                    out[name] = metatarsal_body(side, model)
    return out


def _mesh_landmarks(side: str, model: Any = None) -> dict[str, Any]:
    """Bony-landmark rules of one side (``l``/``r``) at ``qpos0`` (x forward, y left, z up);
    the fifth metatarsal on :func:`metatarsal_body` of *model*."""
    from myosuite.biomechanics.marker_ik import MeshLandmark as L  # noqa: PLC0415

    s, sg = side.upper(), 1.0 if side == "l" else -1.0
    lat = (0.0, sg, 0.0)
    med = (0.0, -sg, 0.0)
    return {
        f"{s}ASI": L("pelvis", (1.0, 0.0, 0.0), (2, -0.03, 0.12), (1, sg)),
        f"{s}PSI": L("pelvis", (-1.0, 0.0, 0.0), (2, -0.03, 0.12), (1, sg)),
        f"{s}GTR": L(f"femur_{side}", lat, (2, -0.12, 0.05)),
        f"{s}LEP": L(f"femur_{side}", lat, (2, -0.04, 0.05), ref=f"tibia_{side}"),
        f"{s}MEP": L(f"femur_{side}", med, (2, -0.04, 0.05), ref=f"tibia_{side}"),
        f"{s}LML": L(f"tibia_{side}", lat, (2, -0.05, 0.04), ref=f"talus_{side}"),
        f"{s}MML": L(f"tibia_{side}", med, (2, -0.05, 0.04), ref=f"talus_{side}"),
        f"{s}CAL": L(f"calcn_{side}", (-1.0, 0.0, 0.0)),
        f"{s}5TH": L(
            metatarsal_body(side, model), lat, (0, -0.06, 0.0), ref=f"toes_{side}"
        ),
        f"{s}AC": L(f"scapula_{side}", (0.0, 0.5 * sg, 1.0), None, (1, sg)),
        f"{s}EP": L(f"humerus_{side}", lat, (2, -0.04, 0.04), ref=f"ulna_{side}"),
        f"{s}WR": L(f"radius_{side}", (0.0, 0.0, -1.0)),
    }


def anatomical_offsets(model: Any, labels: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Body-frame model positions of the markers on bony landmarks [m].

    Each is the extreme vertex of its bone's meshes at ``qpos0`` along a direction
    (:func:`~myosuite.biomechanics.marker_ik.mesh_landmark`); the sacral marker is the
    mid-point of the two posterior superior iliac spines; the wrist marker is the distal
    end of the radius. Cluster markers have none (they are placed by the static
    calibration only).
    """
    from myosuite.biomechanics.marker_ik import mesh_landmark  # noqa: PLC0415

    rules = _mesh_landmarks("l", model) | _mesh_landmarks("r", model)
    pts = {k: mesh_landmark(model, r) for k, r in rules.items()}
    pts["LASI"], pts["RASI"] = pts.pop("LASI"), pts.pop("RASI")
    pts["SACR"] = 0.5 * (pts.pop("LPSI") + pts.pop("RPSI"))
    return {k: v for k, v in pts.items() if k in labels}


def read_trials(
    root: Path,
    trials: list[int],
    subjects: range | list[int] = range(1, 10),
    points: int = 101,
) -> jk.KineticCycles:
    """Right-leg cycles of *trials* (1-based trial numbers) for every subject that has them."""
    table = trial_table(root)
    parts = []
    for p in subjects:
        data = load_subject(root, p)
        for tr in trials:
            kc = trial_cycles(data[tr - 1], f"p{p}", table[tr][0], points)
            if kc is not None:
                parts.append(kc)
    if not parts:
        raise FileNotFoundError(f"no cycles for trials {trials} under {root}")
    speeds = sorted({table[t][0] for t in trials})
    return jk.concatenate_cycles(parts, f"vanderzee2022/trials {trials} ({speeds} m/s)")
