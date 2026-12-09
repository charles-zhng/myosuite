# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle activity over the gait cycle against a population of EMG recordings.

All curves are sampled on ``P`` equally spaced points of one gait cycle (0 % = heel
strike, the last point is the next heel strike, so the curve is periodic) and treated
as circular. The functions are source-agnostic: a model curve ``(P,)`` and subject
curves ``(S, P)`` of one channel.

- :func:`peak_normalize` removes amplitude (each curve over its own peak);
- :func:`band` is the population mean plus or minus ``k`` standard deviations;
- :func:`bursts` finds the on-intervals of a curve above a fraction of its range;
- :func:`xcorr_lag` is the circular lag of the best cross-correlation;
- :func:`score_curve` collects shape, timing and band measures of one curve against a
  reference mean and band; :func:`leave_one_out` scores every subject against the others
  (the between-subject ceiling).

Timing convention: a positive lag or onset difference means the scored curve is late
relative to the reference. Percent differences are wrapped to ``(-50, 50]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HICKS_TIMING_MS = 100.0
"""Timing tolerance for simulated vs measured muscle activity (Hicks et al. 2015,
J Biomech Eng 137:020905), as used for the pass flags."""


def wrap_pct(x: np.ndarray | float) -> np.ndarray | float:
    """Circular percent difference wrapped to ``(-50, 50]``."""
    return 50.0 - np.mod(50.0 - np.asarray(x, dtype=float), 100.0)


def peak_normalize(curves: np.ndarray, axis: int = -1) -> np.ndarray:
    """Curves divided by their own maximum along *axis* (phase)."""
    c = np.asarray(curves, dtype=float)
    return c / np.maximum(np.nanmax(c, axis=axis, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Band:
    """Population mean and band of one channel, each ``(P,)``."""

    mean: np.ndarray
    sd: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    n: int


def band(curves: np.ndarray, k: float = 2.0) -> Band:
    """Mean plus or minus *k* sample standard deviations across subjects ``(S, P)``."""
    c = np.asarray(curves, dtype=float)
    mean, sd = c.mean(0), c.std(0, ddof=1)
    return Band(mean, sd, mean - k * sd, mean + k * sd, len(c))


def fraction_in_band(curve: np.ndarray, b: Band) -> float:
    """Fraction of the cycle points (the duplicate 100 % point excluded) inside the band."""
    c = np.asarray(curve)[:-1]
    return float(((c >= b.lo[:-1]) & (c <= b.hi[:-1])).mean())


def bursts(
    curve: np.ndarray, threshold: float = 0.3, min_width_pct: float = 5.0,
    merge_gap_pct: float = 3.0,
) -> list[tuple[float, float]]:  # fmt: skip
    """On-intervals of a periodic curve, as ``(onset %, offset %)`` pairs.

    A point is on when the curve exceeds ``min + threshold (max - min)``. Off gaps
    shorter than *merge_gap_pct* are closed, then on-intervals shorter than
    *min_width_pct* dropped. An interval crossing 100 % has ``offset < onset``. A curve
    that is on everywhere returns ``[(0, 100)]``; a flat one ``[]``.
    """
    c = np.asarray(curve, dtype=float)[:-1]
    n = len(c)
    step = 100.0 / n
    lo, hi = c.min(), c.max()
    if hi - lo < 1e-12:
        return []
    on = c > lo + threshold * (hi - lo)

    def runs(mask: np.ndarray) -> list[tuple[int, int]]:
        """Circular runs of True as (start index, length)."""
        if mask.all():
            return [(0, n)]
        start = int(np.flatnonzero(~mask)[0])
        rolled = np.roll(mask, -start)
        out, i = [], 0
        while i < n:
            if rolled[i]:
                j = i
                while j < n and rolled[j]:
                    j += 1
                out.append(((i + start) % n, j - i))
                i = j
            else:
                i += 1
        return out

    gap = int(round(merge_gap_pct / step))
    for s, length in runs(~on):
        if length <= gap and not (~on).all():
            on[np.arange(s, s + length) % n] = True
    width = int(round(min_width_pct / step))
    out = []
    for s, length in runs(on):
        if length == n:
            return [(0.0, 100.0)]
        if length >= width:
            out.append((s * step, ((s + length) % n) * step))
    return sorted(out)


def _overlap(a: tuple[float, float], b: tuple[float, float], n: int = 400) -> float:
    grid = np.arange(n) * 100.0 / n

    def mask(iv: tuple[float, float]) -> np.ndarray:
        on, off = iv
        return (grid >= on) & (grid < off) if off > on else (grid >= on) | (grid < off)

    return float((mask(a) & mask(b)).mean() * 100.0)


def _centre(iv: tuple[float, float]) -> float:
    width = (iv[1] - iv[0]) % 100.0 or 100.0
    return (iv[0] + width / 2.0) % 100.0


def match_bursts(
    model: list[tuple[float, float]], ref: list[tuple[float, float]]
) -> list[dict[str, float]]:
    """Pair every reference burst with the model burst it overlaps most (else the nearest).

    Returns one dict per reference burst: ``ref_on``, ``ref_off``, ``model_on``,
    ``model_off``, ``d_on_pct``, ``d_off_pct`` (model minus reference, wrapped) and
    ``overlap_pct``; the model fields are NaN when the model has no burst.
    """
    out = []
    for r in ref:
        if not model:
            out.append({"ref_on": r[0], "ref_off": r[1], "model_on": np.nan,
                        "model_off": np.nan, "d_on_pct": np.nan, "d_off_pct": np.nan,
                        "overlap_pct": 0.0})  # fmt: skip
            continue
        ov = [_overlap(m, r) for m in model]
        if max(ov) > 0:
            best = model[int(np.argmax(ov))]
        else:
            rc = _centre(r)
            best = model[
                int(np.argmin([abs(wrap_pct(_centre(m) - rc)) for m in model]))
            ]
        out.append({"ref_on": r[0], "ref_off": r[1], "model_on": best[0],
                    "model_off": best[1], "d_on_pct": float(wrap_pct(best[0] - r[0])),
                    "d_off_pct": float(wrap_pct(best[1] - r[1])),
                    "overlap_pct": max(ov)})  # fmt: skip
    return out


def xcorr_lag(curve: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """Circular lag [%] maximising the Pearson correlation of *curve* shifted back by it.

    Returns ``(lag_pct, r_at_lag)``; a positive lag means *curve* is late. The duplicate
    100 % point is dropped; lags are multiples of ``100 / (P - 1)``.
    """
    a = np.asarray(curve, dtype=float)[:-1]
    b = np.asarray(ref, dtype=float)[:-1]
    n = len(a)
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < 1e-12:
        return float("nan"), float("nan")
    rs = np.array([np.dot(np.roll(a, -k), b) for k in range(n)]) / den
    k = int(np.argmax(rs))
    return float(wrap_pct(k * 100.0 / n)), float(rs[k])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two curves (duplicate 100 % point dropped)."""
    a, b = np.asarray(a, float)[:-1], np.asarray(b, float)[:-1]
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def score_curve(
    curve: np.ndarray, ref: Band, cycle_s: float, threshold: float = 0.3,
    tolerance_ms: float = HICKS_TIMING_MS,
) -> dict[str, object]:  # fmt: skip
    """Shape, timing and band measures of one curve against a reference.

    Both *curve* and *ref* must already carry the same amplitude normalisation.

    Args:
        curve: ``(P,)`` scored curve.
        ref: Reference mean and band.
        cycle_s: Stride time converting percent to milliseconds [s].
        threshold: Burst threshold (fraction of each curve's own range).
        tolerance_ms: Timing tolerance of the pass flags [ms].

    Returns:
        ``r`` (zero-lag Pearson), ``lag_pct`` / ``lag_ms`` / ``r_at_lag`` (best circular
        cross-correlation), ``rmse`` (against the mean), ``in_band`` (fraction of the
        cycle), ``bursts`` / ``ref_bursts``, ``burst_timing`` (per reference burst, with
        ``d_on_ms`` / ``d_off_ms``), ``max_onset_offset_ms`` (largest absolute
        difference) and the flags ``lag_within_tol`` / ``timing_within_tol``.
    """
    c = np.asarray(curve, dtype=float)
    lag, r_lag = xcorr_lag(c, ref.mean)
    ms = cycle_s * 10.0
    own, rb = bursts(c, threshold), bursts(ref.mean, threshold)
    timing = match_bursts(own, rb)
    for t in timing:
        t["d_on_ms"], t["d_off_ms"] = t["d_on_pct"] * ms, t["d_off_pct"] * ms
    diffs = [abs(t[k]) for t in timing for k in ("d_on_ms", "d_off_ms")]
    worst = float(np.max(diffs)) if diffs else float("nan")
    return {
        "r": pearson(c, ref.mean), "lag_pct": lag, "lag_ms": lag * ms, "r_at_lag": r_lag,
        "rmse": float(np.sqrt(np.mean((c[:-1] - ref.mean[:-1]) ** 2))),
        "in_band": fraction_in_band(c, ref), "bursts": own, "ref_bursts": rb,
        "burst_timing": timing, "max_onset_offset_ms": worst,
        "lag_within_tol": bool(abs(lag * ms) <= tolerance_ms),
        "timing_within_tol": bool(np.isfinite(worst) and worst <= tolerance_ms),
    }  # fmt: skip


def leave_one_out(
    curves: np.ndarray,
    cycle_s: float | np.ndarray,
    k: float = 2.0,
    threshold: float = 0.3,
) -> list[dict[str, object]]:
    """:func:`score_curve` of every subject against the mean and band of the others.

    Args:
        curves: ``(S, P)`` subject curves, already amplitude-normalised.
        cycle_s: Stride time(s) for the percent-to-ms conversion, scalar or ``(S,)``.
        k: Band half-width in standard deviations.
        threshold: Burst threshold.
    """
    c = np.asarray(curves, dtype=float)
    cs = np.broadcast_to(np.asarray(cycle_s, dtype=float), (len(c),))
    out = []
    for s in range(len(c)):
        others = np.delete(c, s, axis=0)
        out.append(score_curve(c[s], band(others, k), float(cs[s]), threshold))
    return out


def summarize(values: list[float]) -> dict[str, float]:
    """Median, 5th and 95th percentile and count of the finite *values*."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {
            "median": float("nan"),
            "p05": float("nan"),
            "p95": float("nan"),
            "n": 0,
        }
    return {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)), "n": int(len(v))}  # fmt: skip


def cycle_curves(
    signal: np.ndarray, t: np.ndarray, cycles: np.ndarray, points: int = 101
) -> np.ndarray:
    """``(K, points, C)`` phase-normalised cycles of a ``(T, C)`` signal (linear interpolation)."""
    x = np.asarray(signal, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    out = np.empty((len(cycles), points, x.shape[1]))
    for i, (t0, t1) in enumerate(cycles):
        q = np.linspace(t0, t1, points)
        out[i] = np.stack([np.interp(q, t, x[:, j]) for j in range(x.shape[1])], 1)
    return out
