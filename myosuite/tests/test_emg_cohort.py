# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite.biomechanics.emg_cohort`` on synthetic curves with known onset, lag and band
membership, and the Gait120 reader on the real data (``biomech_refs``)."""

from __future__ import annotations

import numpy as np
import pytest

from myosuite.biomechanics import emg_cohort as ec

pytestmark = pytest.mark.tier1

PCT = np.arange(101.0)


def square(on: float, off: float) -> np.ndarray:
    """Periodic 0/1 curve on [on, off) percent (wrapping when off < on), 101 points."""
    p = PCT % 100
    c = ((p >= on) & (p < off)) if off > on else ((p >= on) | (p < off))
    return c.astype(float)


def bump(centre: float, width: float = 8.0) -> np.ndarray:
    """Periodic Gaussian bump at *centre* percent."""
    d = ec.wrap_pct(PCT - centre)
    return np.exp(-0.5 * (np.asarray(d) / width) ** 2)


def test_wrap_and_peak_normalize() -> None:
    np.testing.assert_allclose(
        ec.wrap_pct([10, 60, -60, 50, -50]), [10, -40, 40, 50, 50]
    )
    c = ec.peak_normalize(np.array([[1.0, 2.0, 4.0], [0.5, 0.25, 0.0]]))
    np.testing.assert_allclose(c, [[0.25, 0.5, 1.0], [1.0, 0.5, 0.0]])


def test_bursts_known_onsets() -> None:
    assert ec.bursts(square(20, 50)) == [(20.0, 50.0)]
    assert ec.bursts(square(90, 10)) == [(90.0, 10.0)]
    two = square(10, 30) + square(60, 75)
    assert ec.bursts(two) == [(10.0, 30.0), (60.0, 75.0)]
    gap = square(10, 30) + square(32, 50)  # a 2 % gap closes
    assert ec.bursts(gap) == [(10.0, 50.0)]
    blip = square(10, 40) + square(70, 72)  # a 2 % burst is dropped
    assert ec.bursts(blip) == [(10.0, 40.0)]
    assert ec.bursts(np.ones(101)) == []


def test_xcorr_lag_sign_and_size() -> None:
    lag, r = ec.xcorr_lag(bump(40), bump(30))
    assert lag == pytest.approx(10.0) and r == pytest.approx(1.0, abs=1e-9)
    lag, _ = ec.xcorr_lag(bump(5), bump(95))  # late across the cycle boundary
    assert lag == pytest.approx(10.0)
    lag, _ = ec.xcorr_lag(bump(20), bump(30))
    assert lag == pytest.approx(-10.0)


def test_score_curve_timing_and_hicks_flag() -> None:
    ref = ec.band(np.stack([square(20, 50)] * 3 + [square(20, 50) * 0.9]))
    s = ec.score_curve(square(25, 55), ref, cycle_s=1.2)
    (t,) = s["burst_timing"]
    assert t["d_on_pct"] == pytest.approx(5) and t["d_off_pct"] == pytest.approx(5)
    assert t["d_on_ms"] == pytest.approx(60) and s[
        "max_onset_offset_ms"
    ] == pytest.approx(60)
    assert s["timing_within_tol"] and s["lag_within_tol"]
    assert s["lag_ms"] == pytest.approx(60)
    late = ec.score_curve(square(32, 62), ref, cycle_s=1.0)
    assert late["lag_ms"] == pytest.approx(120) and not late["lag_within_tol"]
    assert not late["timing_within_tol"]
    none = ec.score_curve(np.zeros(101), ref, cycle_s=1.0)
    assert (
        np.isnan(none["burst_timing"][0]["d_on_pct"]) and not none["timing_within_tol"]
    )


def test_fraction_in_band() -> None:
    b = ec.Band(np.zeros(101), np.ones(101), -np.ones(101), np.ones(101), 10)
    curve = np.where(PCT < 50, 0.5, 2.0)
    assert ec.fraction_in_band(curve, b) == pytest.approx(0.5)
    assert ec.fraction_in_band(np.zeros(101), b) == 1.0


def test_band_and_leave_one_out() -> None:
    rng = np.random.default_rng(0)
    subj = np.stack([bump(30) + 0.02 * rng.standard_normal(101) for _ in range(30)])
    b = ec.band(subj)
    np.testing.assert_allclose(b.mean, subj.mean(0))
    np.testing.assert_allclose(b.hi - b.lo, 4 * subj.std(0, ddof=1))
    loo = ec.leave_one_out(subj, 1.0)
    assert len(loo) == 30
    assert min(s["r"] for s in loo) > 0.98
    assert np.median([s["in_band"] for s in loo]) > 0.9
    assert all(abs(s["lag_ms"]) <= 10 for s in loo)
    odd = subj.copy()
    odd[0] = bump(60)
    assert ec.leave_one_out(odd, 1.0)[0]["lag_ms"] == pytest.approx(300)


def test_cycle_curves_and_summarize() -> None:
    t = np.arange(0, 3.0001, 0.01)
    x = np.sin(2 * np.pi * t)
    cyc = ec.cycle_curves(x, t, np.array([[0.0, 1.0], [1.0, 2.0]]))
    assert cyc.shape == (2, 101, 1)
    np.testing.assert_allclose(cyc[0, :, 0], np.sin(2 * np.pi * PCT / 100), atol=2e-3)
    s = ec.summarize([1.0, 2.0, 3.0, float("nan")])
    assert s["median"] == 2.0 and s["n"] == 3


@pytest.mark.biomech_refs(
    "gait/gait120/derived_emg/gait120_emg_interp_LevelWalking.csv"
)
def test_gait120_level_walking_conventions() -> None:
    """Real data: 120 subjects, 101 points per step, values a fraction of the reference,
    0 % at right heel strike (hip flexed, knee near extension) and the documented
    muscle timing (soleus and gastrocnemius peak in late stance)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import gait120  # noqa: PLC0415

    root = gait120.dataset_root(biomech_refs_root())
    st = gait120.read_emg_steps(root)
    assert st.emg.shape[1:] == (101, 12) and len(np.unique(st.subject)) == 120
    # A fraction of the normalisation value; a few interpolated samples exceed 1.
    assert np.nanmin(st.emg) >= 0 and np.nanmax(st.emg) < 1.1
    assert (st.emg > 1.0).mean() < 1e-4
    assert ((st.duration_s > 0.8) & (st.duration_s < 1.6)).mean() > 0.98
    mean = st.emg.mean(0)
    for ch in ("GM", "GL", "SM", "SL"):
        assert 30 <= int(np.argmax(mean[:, st.muscles.index(ch)])) <= 55, ch
    assert int(np.argmax(mean[:, st.muscles.index("VL")])) <= 20
    i = int(np.flatnonzero(st.subject == "S011")[0])
    v, dur, ang = gait120.step_kinematics(
        root, st.subject[i], st.trial[i], st.step[i], ("hip_flexion_r", "knee_angle_r")
    )
    assert 0.8 < v < 1.8 and abs(dur - st.duration_s[i]) < 0.03
    assert ang[0, 0] > 5 and ang[50, 0] < -5  # hip flexed at 0 %, extended at 50 %
    assert ang[:, 1].min() < -40 and abs(ang[0, 1]) < 15  # knee flexion is negative
    demo = gait120.read_demographics(root)
    assert len(demo) == 120 and 1.5 < demo["S011"]["height_m"] < 2.0
