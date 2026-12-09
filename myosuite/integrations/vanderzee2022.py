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

from pathlib import Path

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk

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
