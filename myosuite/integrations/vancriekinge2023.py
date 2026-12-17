# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reader for the able-bodied cohort of Van Criekinge et al. 2023 (*Sci Data* 10:852; CC BY 4.0).

138 adults aged 21-86 (65 men, 73 women) walking barefoot overground at their preferred
speed; Plug-in Gait full-body markers at 100 Hz, four plates and 14-channel EMG at
1000 Hz. The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/vancriekinge2023`` (see its ``README.md``). This module
reads the stride-normalised MATLAB 7.3 (HDF5) structure
``MAT_normalizedData_AbleBodiedAdults_v06-03-23.mat`` with h5py, as data only:

- ``Sub(i).sub_char``: ``Age`` [y], ``Male`` (1/0), ``Height`` and ``LegLength`` [mm],
  ``Weight`` [kg]. ``Sub(i)`` is folder ``SUBJ<i>`` of the C3D release (checked on the
  masses and on the subjects listed without EMG);
- ``Sub(i).events``: per side (``L_`` / ``R_``) and stride the initial contacts
  ``ICstart`` / ``ICstop`` (100 Hz frame indices), toe off ``TOnorm`` (1..1001) and
  ``GoodForcePlateLanding``;
- ``Sub(i).<S>sideSegm_<D>sideData.<variable>.<x|y|z|n>``: ``(strides, 1001)`` curves of
  strides cut from side *S*'s initial contact to the next, for body side *D* (``B``:
  whole-body markers and centre of mass). Angles in degrees, PiG axes (x sagittal);
  markers and centre of mass in mm, x anterior after the authors' walking-direction
  correction; ground reaction force in N/kg, moments in N m/kg and powers in W/kg
  (body-mass normalised, the description file's "body weight"); kinetics are NaN for
  strides without a clean plate landing. EMG ``<M>`` is the linear envelope (rectified,
  10-300 Hz band-pass, 50 ms moving average) and ``<M>norm`` the same over its maximum
  across the subject's strides; NaN where EMG is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAT_FILE = "archives/24192510_MAT_normalizedData_AbleBodiedAdults_v06-03-23.mat"
"""The stride-normalised structure under the dataset folder."""

VIDEO_HZ = 100.0
"""Marker frame rate; the event indices count these frames."""

POINTS = 1001
"""Samples per stride (0..100 % in steps of 0.1 %)."""

EMG: dict[str, str] = {
    "GAS": "gastrocnemius",
    "RF": "rectus femoris",
    "VL": "vastus lateralis",
    "BF": "biceps femoris",
    "ST": "semitendinosus",
    "TA": "tibialis anterior",
    "ERS": "erector spinae",
}
"""EMG channels recorded on both sides (SENIAM placement)."""


@dataclass(frozen=True)
class Subject:
    """Demographics of one participant.

    Attributes:
        code: Folder name of the C3D release (``SUBJ01`` .. ``SUBJ138``).
        index: Zero-based index into ``Sub``.
        age: Years.
        male: True for men.
        height_m, leg_length_m: Metres (leg length ASIS to medial malleolus, supine).
        mass_kg: Kilograms.
    """

    code: str
    index: int
    age: float
    male: bool
    height_m: float
    mass_kg: float
    leg_length_m: float


@dataclass(frozen=True)
class Strides:
    """Timing of one subject's strides on one side.

    Attributes:
        stride_s: ``(n,)`` initial contact to the next [s].
        toe_off_pct: ``(n,)`` ipsilateral toe off [% stride].
        good_kinetics: ``(n,)`` clean plate landing (kinetics present).
        speed_m_s: ``(n,)`` forward displacement over the stride divided by its duration,
            of the centre of mass, else the PiG pelvis origin, else the sacrum marker
            (NaN where all three are missing).
    """

    stride_s: np.ndarray
    toe_off_pct: np.ndarray
    good_kinetics: np.ndarray
    speed_m_s: np.ndarray


def dataset_root(refs: Path) -> Path:
    """The Van Criekinge folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "vancriekinge2023"


def open_mat(root: Path) -> Any:
    """The structure as an open read-only ``h5py.File``."""
    import h5py  # noqa: PLC0415

    return h5py.File(Path(root) / MAT_FILE, "r")


def _scalar(group: Any, key: str) -> float:
    return float(np.asarray(group[key][()]).ravel()[0])


def subjects(mat: Any) -> list[Subject]:
    """Every participant's demographics, in ``Sub`` order."""
    refs = mat["Sub"]["sub_char"]
    out = []
    for i in range(refs.shape[0]):
        g = mat[refs[i, 0]]
        out.append(
            Subject(
                code=f"SUBJ{i + 1:02d}", index=i, age=_scalar(g, "Age"),
                male=_scalar(g, "Male") == 1.0, height_m=_scalar(g, "Height") / 1000.0,
                mass_kg=_scalar(g, "Weight"),
                leg_length_m=_scalar(g, "LegLength") / 1000.0,
            )
        )  # fmt: skip
    return out


def curves(
    mat: Any, index: int, segmented: str, side: str, name: str, dim: str
) -> np.ndarray:
    """``(strides, 1001)`` curves of one variable.

    Args:
        mat: Open structure (:func:`open_mat`).
        index: Subject index.
        segmented: ``"L"`` or ``"R"``, the side whose initial contacts cut the strides.
        side: ``"L"``, ``"R"`` or ``"B"`` (whole body), the body side of the variable.
        name: Variable, e.g. ``"HipAngles"``, ``"ERSnorm"``, ``"CentreOfMass"``.
        dim: ``"x"``, ``"y"``, ``"z"`` or ``"n"`` (one-dimensional variables).

    Raises:
        KeyError: If the variable or dimension does not exist.
    """
    g = mat[mat["Sub"][f"{segmented}sideSegm_{side}sideData"][index, 0]]
    return np.asarray(g[name][dim][()], dtype=float).reshape(-1, POINTS)


def has(mat: Any, index: int, segmented: str, side: str, name: str) -> bool:
    """Whether the subject's structure holds variable *name* (marker sets differ)."""
    return name in mat[mat["Sub"][f"{segmented}sideSegm_{side}sideData"][index, 0]]


def strides(mat: Any, index: int, side: str) -> Strides:
    """Stride timing and walking speed of subject *index*, strides cut on *side*."""
    ev = mat[mat["Sub"]["events"][index, 0]]
    get = lambda k: np.asarray(ev[f"{side}_{k}"][()], dtype=float).ravel()  # noqa: E731
    dur = (get("ICstop") - get("ICstart")) / VIDEO_HZ
    disp = np.full(len(dur), np.nan)
    for name in ("CentreOfMass", "PELO", "SACR"):
        if not has(mat, index, side, "B", name):
            continue
        x = curves(mat, index, side, "B", name, "x")
        disp = np.where(np.isfinite(disp), disp, np.abs(x[:, -1] - x[:, 0]))
    speed = disp / 1000.0 / dur
    return Strides(
        stride_s=dur, toe_off_pct=(get("TOnorm") - 1.0) / 10.0,
        good_kinetics=get("GoodForcePlateLanding") == 1.0, speed_m_s=speed,
    )  # fmt: skip


def resample(curve: np.ndarray, points: int = 101) -> np.ndarray:
    """Curves on *points* equally spaced stride samples (last axis 1001 long)."""
    c = np.asarray(curve, dtype=float)
    s = np.linspace(0.0, 1.0, c.shape[-1])
    q = np.linspace(0.0, 1.0, points)
    return np.apply_along_axis(lambda y: np.interp(q, s, y), -1, c)
