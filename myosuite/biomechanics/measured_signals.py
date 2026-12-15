# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured gait signals and their simulated counterparts on one trial clock.

A reference clip fitted to a laboratory trial stores the trial-clock time of its first
frame (``refit_meta["header_time_frame0_s"]``). A rollout records, per control step,
the clip time it was compared with (``ref_time``). Step ``k`` of the rollout therefore
sits at trial time ``frame0 + ref_time[k]``, which is where its simulated signals are
placed (:func:`trial_clock`) and where measured signals are read (:func:`resample`).

Units: time in s, forces in body weights (:func:`body_weights`), angles in degrees,
powers in W/kg. No dataset is read here; readers live in :mod:`myosuite.integrations`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk

G = 9.81
"""Gravity used for body-weight normalisation [m/s^2]."""

KINETIC_LOWPASS_HZ = 6.0
"""Low-pass of angles and moments before power (the datasets' inverse dynamics)."""


@dataclass(frozen=True)
class Trace:
    """One signal against the trial clock.

    Attributes:
        time: ``(N,)`` trial-clock times [s], increasing.
        value: ``(N,)`` values (NaN where undefined).
        unit: Unit of ``value``.
    """

    time: np.ndarray
    value: np.ndarray
    unit: str


def trial_clock(frame0_s: float, ref_time: np.ndarray) -> np.ndarray:
    """Trial-clock time of each rollout step (``frame0 + ref_time``) [s]."""
    return float(frame0_s) + np.asarray(ref_time, dtype=float)


def sample_rate(t: np.ndarray) -> float:
    """Sampling rate of a uniformly sampled time vector [Hz].

    Raises:
        ValueError: If *t* is not strictly increasing.
    """
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    if len(t) < 2 or not np.all(dt > 0):
        raise ValueError("time must be strictly increasing with at least two samples")
    return 1.0 / float(np.median(dt))


def resample(
    t_src: np.ndarray,
    y_src: np.ndarray,
    t_dst: np.ndarray,
    lowpass_hz: float | None = None,
) -> np.ndarray:
    """Values of a sampled signal at the times *t_dst*.

    Optionally low-passed (zero lag, at the source rate) before linear interpolation,
    so that a 1000 Hz signal read at 50 Hz is not aliased. NaN outside the source span.

    Args:
        t_src: ``(N,)`` source times [s], strictly increasing.
        y_src: ``(N,)`` or ``(N, C)`` source values.
        t_dst: ``(M,)`` target times [s].
        lowpass_hz: Cut-off of the low-pass (``None``: none).

    Returns:
        ``(M,)`` or ``(M, C)`` values.
    """
    t_src = np.asarray(t_src, dtype=float)
    y = np.asarray(y_src, dtype=float)
    if len(y) != len(t_src):
        raise ValueError("t_src and y_src differ in length")
    y = jk.lowpass(y, sample_rate(t_src), lowpass_hz)
    t_dst = np.asarray(t_dst, dtype=float)
    cols = y.reshape(len(y), -1).T
    out = np.stack(
        [np.interp(t_dst, t_src, c, left=np.nan, right=np.nan) for c in cols], 1
    )
    return out[:, 0] if y.ndim == 1 else out


def on_grid(
    trace: Trace,
    rate_hz: float,
    window: tuple[float, float],
    lowpass_hz: float | None = None,
) -> Trace:
    """*trace* resampled at *rate_hz* over *window* (after an optional low-pass)."""
    t = (
        window[0]
        + np.arange(int(np.floor((window[1] - window[0]) * rate_hz)) + 1) / rate_hz
    )
    return Trace(t, resample(trace.time, trace.value, t, lowpass_hz), trace.unit)


def agreement(
    t: np.ndarray, y: np.ndarray, measured: Trace, shape_only: bool = False
) -> dict[str, float]:
    """Pearson r and RMSE of a simulated signal against the measured one at times *t*.

    Args:
        t: ``(T,)`` trial-clock times of the simulated samples [s].
        y: ``(T,)`` simulated values.
        measured: Measured signal (read at *t* by linear interpolation).
        shape_only: Compare each signal divided by its own peak over the shared samples.

    Returns:
        ``r``, ``rmse`` (in the signal's unit, or of the peak-normalised shapes) and
        ``n`` (shared finite samples); NaN below three samples.
    """
    m = resample(measured.time, measured.value, t)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(m) & np.isfinite(y)
    if ok.sum() < 3:
        return {"r": float("nan"), "rmse": float("nan"), "n": int(ok.sum())}
    a, b = y[ok], m[ok]
    if shape_only:
        a, b = peak_normalised(a), peak_normalised(b)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"r": r, "rmse": float(np.sqrt(np.mean((a - b) ** 2))), "n": int(ok.sum())}


def body_weights(force_n: np.ndarray, mass_kg: float, g: float = G) -> np.ndarray:
    """Force divided by body weight ``mass * g``.

    Raises:
        ValueError: If *mass_kg* is not positive.
    """
    if not mass_kg > 0:
        raise ValueError(f"mass must be positive, got {mass_kg}")
    return np.asarray(force_n, dtype=float) / (float(mass_kg) * g)


def joint_power(
    moment: np.ndarray,
    angle_deg: np.ndarray,
    t: np.ndarray,
    lowpass_hz: float | None = KINETIC_LOWPASS_HZ,
) -> np.ndarray:
    """Joint power: moment times angular velocity, both low-passed first.

    Args:
        moment: ``(N,)`` joint moment (N m or N m/kg; the result has its unit per s).
        angle_deg: ``(N,)`` joint angle [deg] with the moment's sign convention.
        t: ``(N,)`` times [s].
        lowpass_hz: Zero-lag low-pass of moment and angle (``None``: none).

    Returns:
        ``(N,)`` power (W or W/kg).
    """
    rate = sample_rate(t)
    m = jk.lowpass(moment, rate, lowpass_hz)
    a = jk.lowpass(np.radians(np.asarray(angle_deg, dtype=float)), rate, lowpass_hz)
    return m * np.gradient(a, np.asarray(t, dtype=float))


def peak_normalised(y: np.ndarray, window: np.ndarray | None = None) -> np.ndarray:
    """*y* divided by its largest finite value inside *window* (a boolean mask).

    Returns NaN everywhere when the window holds no positive value.
    """
    y = np.asarray(y, dtype=float)
    sel = y if window is None else y[np.asarray(window, dtype=bool)]
    sel = sel[np.isfinite(sel)]
    peak = float(sel.max()) if len(sel) else 0.0
    return y / peak if peak > 0 else np.full_like(y, np.nan)


def best_lag(
    a: np.ndarray, b: np.ndarray, dt: float, max_lag_s: float
) -> tuple[float, float]:
    """Shift of *b* against *a* that maximises their correlation.

    Args:
        a: ``(N,)`` signal.
        b: ``(N,)`` signal on the same samples.
        dt: Sample interval [s].
        max_lag_s: Largest shift tried, either way [s].

    Returns:
        ``(lag_s, r)``: positive lag means *b* is late against *a*; ``r`` the Pearson
        correlation at that lag.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = int(round(max_lag_s / dt))
    best = (0.0, -np.inf)
    for k in range(-n, n + 1):
        x, y = (a[: len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[: len(b) + k])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        r = float(np.corrcoef(x[ok], y[ok])[0, 1])
        if r > best[1]:
            best = (k * dt, r)
    return best


@dataclass(frozen=True)
class SignalSpec:
    """A measured signal and how to read the same quantity from a rollout.

    Attributes:
        key: Identifier (e.g. ``"grf_vertical_r"``).
        title: Axis title.
        unit: Unit shared by the measured and simulated values.
    """

    key: str
    title: str
    unit: str


GRF_SIGNALS = tuple(
    SignalSpec(f"grf_{axis}_{s}", f"{name} GRF {side}", "BW")
    for axis, name in (("vertical", "vertical"), ("forward", "fore-aft"))
    for s, side in (("r", "right"), ("l", "left"))
)
"""Ground reaction force per foot, vertical and fore-aft (forward positive)."""

ANGLE_SIGNALS = tuple(
    SignalSpec(f"{c}_r", title, "deg")
    for c, title in (
        ("hip_flexion", "hip flexion R"),
        ("knee_angle", "knee flexion R"),
        ("ankle_angle", "ankle dorsiflexion R"),
    )
)
"""Right sagittal angles in the model convention (flexion and dorsiflexion positive)."""

ANKLE_POWER = SignalSpec("ankle_power_r", "ankle power R", "W/kg")
"""Right ankle power (net moment times angular velocity, per kg)."""


def simulated_signals(
    r: Mapping[str, Any],
    emg_map: Mapping[str, Sequence[str]] | None = None,
    lowpass_hz: float = KINETIC_LOWPASS_HZ,
) -> dict[str, np.ndarray]:
    """The rollout's values of :data:`GRF_SIGNALS`, :data:`ANGLE_SIGNALS`,
    :data:`ANKLE_POWER` and, per EMG channel, the mean activation of its muscles.

    Coordinates the body does not have are left out.

    Args:
        r: Rollout (:func:`~myosuite.biomechanics.rollout_record.load_rollout`).
        emg_map: EMG channel -> muscle names averaged for it (missing names skipped;
            a channel without any is left out).
        lowpass_hz: Low-pass of the ankle moment and angle before power.

    Returns:
        Key -> ``(T,)`` values on the rollout's steps (activation keys ``emg_<channel>``).
    """
    mass = float(r["body_mass_kg"])
    fwd = np.asarray(r["forward_axis"], dtype=float)
    out: dict[str, np.ndarray] = {}
    for s in "rl":
        f = np.asarray(r[f"grf_{s}"], dtype=float)
        out[f"grf_vertical_{s}"] = body_weights(f[:, 2], mass)
        out[f"grf_forward_{s}"] = body_weights(f @ fwd, mass)
    qn = [str(n) for n in r["qpos_names"]]
    dn = [str(n) for n in r["dof_names"]]
    for spec in ANGLE_SIGNALS:
        if spec.key in qn:
            out[spec.key] = np.degrees(np.asarray(r["qpos"])[:, qn.index(spec.key)])
    if "ankle_angle_r" in dn and "ankle_angle_r" in out:
        out[ANKLE_POWER.key] = joint_power(
            np.asarray(r["joint_torque_net"])[:, dn.index("ankle_angle_r")] / mass,
            out["ankle_angle_r"],
            np.asarray(r["time"], dtype=float),
            lowpass_hz,
        )
    names = [str(n) for n in r["muscle_names"]]
    for ch, muscles in (emg_map or {}).items():
        idx = [names.index(m) for m in muscles if m in names]
        if idx:
            out[f"emg_{ch}"] = np.asarray(r["activation"])[:, idx].mean(1)
    return out
