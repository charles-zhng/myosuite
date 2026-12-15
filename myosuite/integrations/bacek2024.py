# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reader for the Baček et al. 2024 walking energetics dataset (*Sci Data* 11:646; CC BY 4.0).

21 adults walked 5 min per test on a dual-belt treadmill at three belt speeds and five
metronome cadences, free and with a knee-locking orthosis (paper Table 2). This module
reads only the free-walking tests ``T1``-``T15`` (:data:`FREE_TESTS`). The dataset is not
distributed with MyoSuite; it lives under ``$MYOSUITE_BIOMECH_REFS/gait/bacek2024`` (see
its ``README.md``):

- ``segmented/SubN_segEnergetics.mat`` (MATLAB v7.3, read with ``h5py``):
  ``segEnergetics/<test>/Metabolic/{MetCost, CostTrans, RER}``, breath-by-breath net
  metabolic power [W/kg], cost of transport [J/(kg m)] and respiratory exchange ratio;
  ``segEnergetics/MetabolicResting/Session<k>``, resting rates [W/kg]. A test without
  gas exchange holds the single value 0.
- ``segmented/SubN_segMechanics.mat`` (MATLAB v5, ``scipy.io``):
  ``segMechanics.<test>.GaitIndex.LHS_1kHz``, left heel strikes in 1 kHz samples.
- ``Matlab_code.zip``: the authors' ``Subjects_Info.mat`` (body mass, belt speed and
  metronome cadence of every test per session) and the per-subject leg-length vector of
  ``MAIN_KineticsKinematics.m`` (parsed as text, never run).

The steady state of a test is the mean of its last :data:`STEADY_FRACTION` of breaths,
as in the authors' ``MAIN_MetabolicCost.m``. Files are read as data only.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FREE_TESTS: dict[str, tuple[float, int]] = {
    f"T{5 * i + j + 1}": (speed, offset)
    for i, speed in enumerate((1.1, 0.8, 0.4))
    for j, offset in enumerate((-10, -5, 0, 10, 20))
}
"""Free-walking test -> (belt speed [m/s], metronome cadence offset from the subject's
preferred cadence [%]), the protocol of paper Table 2."""

STEADY_FRACTION = 0.2
"""Fraction of a test's breaths, from the end, averaged as its steady state."""

_LEG_LENGTH_RE = re.compile(r"LegLength_vector\s*=\s*\[([^\]]*)\]")


@dataclass(frozen=True)
class FreeWalking:
    """One row per subject and free-walking test; every array has shape ``(N,)``.

    Missing values are NaN (``n_breaths`` and ``n_strides`` are 0): a test without gas
    exchange data, a test absent from the mechanics file, or a subject without a leg
    length.

    Attributes:
        subject: ``"Sub1"`` ... ``"Sub21"``.
        test: ``"T1"`` ... ``"T15"``.
        speed_m_s: Belt speed [m/s] (protocol, checked against ``Subjects_Info``).
        cadence_offset_pct: Metronome cadence relative to the preferred one [%].
        cadence_target_steps_min: Metronome cadence of the test [steps/min].
        net_power_w_per_kg: Steady-state net metabolic power [W/kg] (``MetCost``).
        net_cot_j_per_kg_m: Steady-state net cost of transport [J/(kg m)] (``CostTrans``).
        rer: Steady-state respiratory exchange ratio (dimensionless).
        n_breaths: Breaths averaged.
        resting_w_per_kg: The subject's mean resting rate over all sessions [W/kg].
        gross_power_w_per_kg: ``net_power_w_per_kg + resting_w_per_kg`` [W/kg].
        stride_time_s: Median left-heel-strike to left-heel-strike time [s], strides
            off the median by more than 40 % dropped (missed or split events).
        stride_frequency_hz: ``1 / stride_time_s`` [Hz].
        n_strides: Strides kept.
        body_mass_kg: Mean body mass over the subject's sessions [kg].
        leg_length_m: Leg length from the authors' code [m].
    """

    subject: np.ndarray
    test: np.ndarray
    speed_m_s: np.ndarray
    cadence_offset_pct: np.ndarray
    cadence_target_steps_min: np.ndarray
    net_power_w_per_kg: np.ndarray
    net_cot_j_per_kg_m: np.ndarray
    rer: np.ndarray
    n_breaths: np.ndarray
    resting_w_per_kg: np.ndarray
    gross_power_w_per_kg: np.ndarray
    stride_time_s: np.ndarray
    stride_frequency_hz: np.ndarray
    n_strides: np.ndarray
    body_mass_kg: np.ndarray
    leg_length_m: np.ndarray


def dataset_root(refs: Path) -> Path:
    """The Baček 2024 folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "bacek2024"


def subjects(root: Path) -> list[str]:
    """Subjects with both segmented files, in numeric order."""
    seg = Path(root) / "segmented"
    names = [p.name.split("_")[0] for p in seg.glob("Sub*_segEnergetics.mat")]
    names = [n for n in names if (seg / f"{n}_segMechanics.mat").is_file()]
    return sorted(names, key=lambda s: int(s[3:]))


def steady_mean(
    series: np.ndarray, fraction: float = STEADY_FRACTION
) -> tuple[float, int]:
    """Mean of the last *fraction* of a breath series and the count averaged.

    The window starts at MATLAB index ``round(fraction_kept * n)`` as in
    ``MAIN_MetabolicCost.m`` (``fraction_kept = 1 - fraction``). A series of only zeros
    or non-finite values is missing: ``(nan, 0)``.
    """
    x = np.asarray(series, dtype=float).ravel()
    if not len(x) or not np.any(np.isfinite(x) & (x != 0)):
        return float("nan"), 0
    start = max(int(np.floor((1.0 - fraction) * len(x) + 0.5)) - 1, 0)
    w = x[start:]
    return float(np.mean(w)), len(w)


def read_energetics(
    path: Path, tests: tuple[str, ...] = tuple(FREE_TESTS)
) -> tuple[dict[str, dict[str, float]], float]:
    """Steady-state energetics per test and the mean resting rate of one subject.

    Returns:
        ``({test: {"net_power_w_per_kg", "net_cot_j_per_kg_m", "rer", "n_breaths"}},
        resting [W/kg])``; tests absent from the file are left out, missing values NaN.
    """
    import h5py  # noqa: PLC0415

    out: dict[str, dict[str, float]] = {}
    with h5py.File(Path(path), "r") as h:
        seg = h["segEnergetics"]
        for t in tests:
            if t not in seg or "Metabolic" not in seg[t]:
                continue
            m = seg[t]["Metabolic"]
            p, n = steady_mean(np.asarray(m["MetCost"]))
            c, _ = steady_mean(np.asarray(m["CostTrans"]))
            r, _ = steady_mean(np.asarray(m["RER"]))
            out[t] = {"net_power_w_per_kg": p, "net_cot_j_per_kg_m": c, "rer": r,
                      "n_breaths": n}  # fmt: skip
        rest = []
        if "MetabolicResting" in seg:
            for k in seg["MetabolicResting"]:
                v = np.asarray(seg["MetabolicResting"][k], dtype=float).ravel()
                rest += [x for x in v if np.isfinite(x) and x > 0]
    return out, float(np.mean(rest)) if rest else float("nan")


def stride_times(heel_strikes_1khz: np.ndarray, tolerance: float = 0.4) -> np.ndarray:
    """Stride times [s] between successive heel strikes given in 1 kHz samples.

    Strides off the median by more than *tolerance* (a fraction) are dropped.
    """
    hs = np.sort(np.asarray(heel_strikes_1khz, dtype=float).ravel())
    d = np.diff(hs) / 1000.0
    if not len(d):
        return d
    med = np.median(d)
    return d[np.abs(d - med) <= tolerance * med]


def read_stride_times(
    path: Path, tests: tuple[str, ...] = tuple(FREE_TESTS)
) -> dict[str, np.ndarray]:
    """Left stride times [s] per test from a ``segMechanics`` file (absent tests left out)."""
    import scipy.io as sio  # noqa: PLC0415

    seg = sio.loadmat(Path(path), squeeze_me=True, struct_as_record=False)[
        "segMechanics"
    ]
    out = {}
    for t in tests:
        if t in seg._fieldnames:
            out[t] = stride_times(getattr(seg, t).GaitIndex.LHS_1kHz)
    return out


def read_subject_info(root: Path) -> dict[str, dict[str, object]]:
    """Per-subject metadata from the authors' ``Matlab_code.zip``.

    Returns:
        ``subject -> {"body_mass_kg", "leg_length_m", "speed_m_s": {test: m/s},
        "cadence_steps_min": {test: steps/min}}``; body mass is the mean over sessions,
        the test maps come from each session's ``TestOrder``, ``SpeedW`` and
        ``CadenceRef``. The leg length is NaN when the vector has no entry.
    """
    import scipy.io as sio  # noqa: PLC0415

    with zipfile.ZipFile(Path(root) / "Matlab_code.zip") as z:
        names = z.namelist()
        info_name = next(n for n in names if n.endswith("Subjects_Info.mat")
                         and "__MACOSX" not in n)  # fmt: skip
        code_name = next(n for n in names if n.endswith("MAIN_KineticsKinematics.m")
                         and "__MACOSX" not in n)  # fmt: skip
        mat = sio.loadmat(io.BytesIO(z.read(info_name)), squeeze_me=True,
                          struct_as_record=False)["SubjectInfo"]  # fmt: skip
        code = z.read(code_name).decode("latin-1")
    m = _LEG_LENGTH_RE.search(code)
    legs = [float(x) for x in m.group(1).replace(",", " ").split()] if m else []
    out: dict[str, dict[str, object]] = {}
    for sub in mat._fieldnames:
        s = getattr(mat, sub)
        mass, speed, cadence = [], {}, {}
        for sess in s._fieldnames:
            ss = getattr(s, sess)
            mass.append(float(ss.Mass))
            order = np.atleast_1d(ss.TestOrder).astype(int)
            sw = np.atleast_1d(ss.SpeedW).astype(float)
            cr = np.atleast_1d(ss.CadenceRef).astype(float)
            for k, t in enumerate(order):
                speed[f"T{t}"] = float(sw[k])
                cadence[f"T{t}"] = float(cr[k])
        i = int(sub[3:]) - 1
        out[sub] = {"body_mass_kg": float(np.mean(mass)),
                    "leg_length_m": legs[i] if i < len(legs) else float("nan"),
                    "speed_m_s": speed, "cadence_steps_min": cadence}  # fmt: skip
    return out


def read_free_walking(root: Path, subject_ids: list[str] | None = None) -> FreeWalking:
    """Every subject and free-walking test (:data:`FREE_TESTS`) as a :class:`FreeWalking`.

    Raises:
        ValueError: If a test's belt speed in ``Subjects_Info`` differs from the protocol.
    """
    root = Path(root)
    info = read_subject_info(root)
    rows: dict[str, list] = {k: [] for k in FreeWalking.__dataclass_fields__}
    for sub in subject_ids or subjects(root):
        en, rest = read_energetics(root / "segmented" / f"{sub}_segEnergetics.mat")
        st = read_stride_times(root / "segmented" / f"{sub}_segMechanics.mat")
        si = info.get(sub, {})
        for t, (speed, offset) in FREE_TESTS.items():
            listed = si.get("speed_m_s", {}).get(t)
            if listed is not None and abs(listed - speed) > 1e-6:
                raise ValueError(f"{sub} {t}: Subjects_Info speed {listed} != {speed}")
            e = en.get(t, {})
            s = st.get(t, np.zeros(0))
            stride = float(np.median(s)) if len(s) else float("nan")
            net = e.get("net_power_w_per_kg", float("nan"))
            vals = {
                "subject": sub, "test": t, "speed_m_s": speed, "cadence_offset_pct": offset,
                "cadence_target_steps_min": si.get("cadence_steps_min", {}).get(t, float("nan")),
                "net_power_w_per_kg": net,
                "net_cot_j_per_kg_m": e.get("net_cot_j_per_kg_m", float("nan")),
                "rer": e.get("rer", float("nan")), "n_breaths": e.get("n_breaths", 0),
                "resting_w_per_kg": rest, "gross_power_w_per_kg": net + rest,
                "stride_time_s": stride, "stride_frequency_hz": 1.0 / stride,
                "n_strides": len(s),
                "body_mass_kg": si.get("body_mass_kg", float("nan")),
                "leg_length_m": si.get("leg_length_m", float("nan")),
            }  # fmt: skip
            for k, v in vals.items():
                rows[k].append(v)
    return FreeWalking(**{k: np.asarray(v) for k, v in rows.items()})


def net_power_summary(root: Path, test: str = "T3") -> dict[str, float | int | str]:
    """Steady-state net metabolic power of one free-walking test across subjects.

    Args:
        root: The dataset folder (:func:`dataset_root`).
        test: A key of :data:`FREE_TESTS` (``"T3"``: 1.1 m/s, preferred cadence).

    Returns:
        ``test``, ``speed_m_per_s``, ``cadence_offset_pct``, ``n`` (subjects with gas
        exchange data), ``mean``, ``sd`` (``ddof=1``), ``min`` and ``max`` [W/kg].
    """
    root = Path(root)
    x = []
    for sub in subjects(root):
        en, _ = read_energetics(
            root / "segmented" / f"{sub}_segEnergetics.mat", (test,)
        )
        p = en.get(test, {}).get("net_power_w_per_kg", float("nan"))
        if np.isfinite(p):
            x.append(p)
    v = np.asarray(x, float)
    speed, offset = FREE_TESTS[test]
    return {"test": test, "speed_m_per_s": speed, "cadence_offset_pct": offset,
            "n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "min": float(v.min()), "max": float(v.max())}  # fmt: skip
