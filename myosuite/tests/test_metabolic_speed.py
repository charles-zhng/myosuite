# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite.biomechanics.metabolic_speed`` and the Baček 2024 reader on synthetic data
with known answers, and the reader on the real data (``$MYOSUITE_BIOMECH_REFS``)."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from myosuite.biomechanics import metabolic_speed as ms
from myosuite.biomechanics import metabolics as mb
from myosuite.integrations import bacek2024

pytestmark = pytest.mark.tier1


# --------------------------------------------------------------------------- reader


def test_steady_mean_matches_matlab_window() -> None:
    x = np.arange(1.0, 11.0)  # MATLAB x(round(0.8 * 10):end) = x(8:10)
    assert bacek2024.steady_mean(x) == (pytest.approx(9.0), 3)
    y = np.arange(1.0, 8.0)  # round(5.6) = 6 -> x(6:7)
    assert bacek2024.steady_mean(y) == (pytest.approx(6.5), 2)
    m, n = bacek2024.steady_mean(np.zeros(1))
    assert np.isnan(m) and n == 0


def test_stride_times_drop_missed_events() -> None:
    hs = np.array([0, 1000, 2000, 4000, 5000, 5500, 6000])  # one missed, one split
    np.testing.assert_allclose(bacek2024.stride_times(hs), [1.0, 1.0, 1.0])


def test_free_tests_protocol() -> None:
    assert len(bacek2024.FREE_TESTS) == 15
    assert bacek2024.FREE_TESTS["T1"][1] == -10 and bacek2024.FREE_TESTS["T15"][1] == 20
    speeds = [bacek2024.FREE_TESTS[f"T{k}"][0] for k in (3, 8, 13)]
    assert speeds == sorted(speeds, reverse=True)


def _write_synthetic(root: Path) -> None:
    """Two subjects with known energetics, strides and metadata."""
    h5py = pytest.importorskip("h5py")
    sio = pytest.importorskip("scipy.io")
    seg = root / "segmented"
    seg.mkdir(parents=True)
    info = {}
    for i, sub in enumerate(("Sub1", "Sub2")):
        with h5py.File(seg / f"{sub}_segEnergetics.mat", "w") as h:
            g = h.create_group("segEnergetics")
            for t, (speed, off) in bacek2024.FREE_TESTS.items():
                m = g.create_group(t).create_group("Metabolic")
                if sub == "Sub2" and t == "T1":
                    series = np.zeros((1, 1))
                else:
                    p = 1.0 + 2.0 * speed + 0.01 * off + i
                    series = np.full((1, 10), p)
                m["MetCost"] = series
                m["CostTrans"] = series / speed
                m["RER"] = np.full_like(series, 0.8)
            r = g.create_group("MetabolicResting")
            r["Session2"] = np.full((1, 5), 1.0 + i)
        mech = {}
        for t, (speed, _) in bacek2024.FREE_TESTS.items():
            stride_ms = 1000.0 / (0.5 + speed)
            mech[t] = {"GaitIndex": {"LHS_1kHz": np.arange(20) * stride_ms}}
        sio.savemat(seg / f"{sub}_segMechanics.mat", {"segMechanics": mech})
        tests = np.array([int(t[1:]) for t in bacek2024.FREE_TESTS])
        info[sub] = {"Session2": {
            "TestOrder": tests, "Mass": 70.0 + i,
            "SpeedW": np.array([v for v, _ in bacek2024.FREE_TESTS.values()]),
            "CadenceRef": 100.0 + np.array([o for _, o in bacek2024.FREE_TESTS.values()]),
        }}  # fmt: skip
    mat = root / "info.mat"
    sio.savemat(mat, {"SubjectInfo": info})
    with zipfile.ZipFile(root / "Matlab_code.zip", "w") as z:
        z.write(mat, "Matlab code/Subjects_Info.mat")
        z.writestr("Matlab code/MAIN_KineticsKinematics.m",
                   "LegLength_vector = [0.90 0.81]; % [m]\n")  # fmt: skip


def test_reader_on_synthetic_files(tmp_path: Path) -> None:
    _write_synthetic(tmp_path)
    assert bacek2024.subjects(tmp_path) == ["Sub1", "Sub2"]
    fw = bacek2024.read_free_walking(tmp_path)
    assert len(fw.subject) == 30
    k = (fw.subject == "Sub2") & (fw.test == "T3")
    assert fw.net_power_w_per_kg[k][0] == pytest.approx(1.0 + 2.2 + 1)
    assert fw.gross_power_w_per_kg[k][0] == pytest.approx(4.2 + 2.0)
    assert fw.net_cot_j_per_kg_m[k][0] == pytest.approx(4.2 / 1.1)
    assert fw.stride_frequency_hz[k][0] == pytest.approx(1.6)
    assert fw.leg_length_m[k][0] == pytest.approx(0.81)
    assert fw.body_mass_kg[k][0] == pytest.approx(71.0)
    assert fw.cadence_target_steps_min[k][0] == pytest.approx(100.0)
    miss = (fw.subject == "Sub2") & (fw.test == "T1")
    assert np.isnan(fw.net_power_w_per_kg[miss][0]) and fw.n_breaths[miss][0] == 0


# --------------------------------------------------------------------------- scaling


def test_dynamic_similarity_roundtrip() -> None:
    L = np.array([0.8, 1.0])
    v = np.sqrt(9.81 * L) * 0.4
    np.testing.assert_allclose(ms.dimensionless_speed(v, L), [0.4, 0.4])
    p = ms.power_from_dimensionless(0.1, L)
    np.testing.assert_allclose(ms.dimensionless_power(p, L), [0.1, 0.1])
    f = 1.0 / np.sqrt(L / 9.81) * 0.3
    np.testing.assert_allclose(ms.dimensionless_frequency(f, L), [0.3, 0.3])


# --------------------------------------------------------------------------- population


def _population(seed: int = 0, n_sub: int = 12):
    rng = np.random.default_rng(seed)
    coef = np.array([0.02, -0.05, 0.6, 0.01, 0.05, -0.1])
    subj, v, f, offsets = [], [], [], []
    for s in range(n_sub):
        for vv in (0.15, 0.28, 0.38):
            for ff in (0.30, 0.33, 0.35, 0.38, 0.41):
                subj.append(f"S{s}")
                v.append(vv)
                f.append(ff + 0.1 * vv)
        offsets.append(rng.normal(0, 0.05))
    v, f = np.array(v), np.array(f)
    off = np.repeat(offsets, 15)
    p = ms.design(v, f) @ coef * (1 + off)
    return np.array(subj), v, f, p, coef, np.array(offsets)


def test_surface_recovers_coefficients_and_slope() -> None:
    _, v, f, p, coef, _ = _population()
    clean = ms.design(v, f) @ coef
    s = ms.fit_surface(v, f, clean)
    np.testing.assert_allclose(s.coef, coef, atol=1e-10)
    assert s.residual_sd < 1e-10
    h = 1e-6
    num = (s.predict(0.3 + h, 0.37) - s.predict(0.3 - h, 0.37)) / (2 * h)
    assert s.slope_v(0.3, 0.37) == pytest.approx(num[0], rel=1e-6)


def test_leave_one_out_recovers_subject_offsets() -> None:
    subj, v, f, p, _, offsets = _population()
    loo = ms.leave_one_subject_out(subj, v, f, p)
    assert list(loo["subjects"]) == [f"S{k}" for k in range(12)]
    centred = offsets - offsets.mean()
    assert np.corrcoef(loo["subject_mean_relative_error"], centred)[0, 1] > 0.98
    assert len(loo["relative_error"]) == len(p)


def test_compare_point_on_and_off_surface() -> None:
    subj, v, f, p, _, _ = _population()
    surf = ms.fit_surface(v, f, p)
    loo = ms.leave_one_subject_out(subj, v, f, p)
    on = surf.predict(0.3, 0.37)[0]
    c = ms.compare_point(0.3, 0.37, on, 0.9, 0.3 * np.sqrt(9.81 * 0.9), surf, loo)
    assert c["relative_error"] == pytest.approx(0.0, abs=1e-12)
    assert c["abs_error_percentile"] == 0.0
    assert c["human_net_power_w_per_kg"] == pytest.approx(
        float(ms.power_from_dimensionless(on, 0.9))
    )
    far = ms.compare_point(0.3, 0.37, 3 * on, 0.9, 0.9, surf, loo)
    assert (
        far["relative_error"] == pytest.approx(2.0)
        and far["abs_error_percentile"] == 100.0
    )


def test_segment_slopes_and_linear_slope() -> None:
    subj = np.array(["A", "A", "B", "B", "C"])
    speed = np.array([0.8, 1.1, 0.8, 1.1, 0.8])
    off = np.zeros(5)
    v = np.array([0.3, 0.4, 0.3, 0.4, 0.3])
    p = np.array([0.03, 0.05, 0.03, 0.06, 0.03])
    s = ms.segment_slopes(subj, speed, off, v, p, (0.8, 1.1))
    assert list(s["subjects"]) == ["A", "B"]
    np.testing.assert_allclose(s["p_slope"], [0.2, 0.3])
    np.testing.assert_allclose(s["c_slope"], [(0.125 - 0.1) / 0.1, (0.15 - 0.1) / 0.1])
    ls = ms.linear_slope([0, 1, 2, 3], [1, 3, 5, 7])
    assert ls["slope"] == pytest.approx(2.0) and ls["se"] == pytest.approx(
        0.0, abs=1e-12
    )


def test_in_hull() -> None:
    pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    np.testing.assert_array_equal(
        ms.in_hull([[0.5, 0.5], [1.5, 0.5]], pts), [True, False]
    )


# --------------------------------------------------------------------------- model side


def _rollout(
    speed: float = 1.2, stride_s: float = 1.0, T: int = 500, M: int = 3
) -> dict:
    dt = 0.01
    t = (np.arange(T) + 1) * dt
    fwd = np.array([0.6, 0.8, 0.0])
    q = np.zeros((T, 9))
    q[:, 0:2] = np.outer(speed * t, fwd[:2]) + [3.0, -1.0]
    q[:, 0] += 0.01 * np.sin(
        2 * np.pi * t
    )  # lateral sway averages out over whole cycles
    ref = q.copy()
    ref[:, 0:2] = np.outer(1.5 * speed * t, fwd[:2])
    hs = np.arange(0.35, t[-1], stride_s)
    rng = np.random.default_rng(1)
    act = rng.uniform(0.05, 0.4, (T, M))
    return {
        "time": t, "ctrl_dt": dt, "qpos": q, "ref_qpos": ref, "forward_axis": fwd,
        "qpos_names": np.array(["root_px", "root_py", "root_pz", "root_qw", "root_qx",
                                "root_qy", "root_qz", "knee", "ankle"]),
        "gait_cycles_r": np.stack([hs[:-1], hs[1:]], 1), "terminated": False,
        "leg_length_m": 0.9, "body_mass_kg": 70.0,
        "muscle_names": np.array([f"m{i}" for i in range(M)]),
        "excitation": act + 0.05, "activation": act,
        "fiber_length": np.full((T, M), 0.1), "fiber_velocity": rng.normal(0, 0.2, (T, M)),
        "active_fiber_force": act * 800.0, "passive_fiber_force": np.full((T, M), 5.0),
        "active_force_length": np.full((T, M), 0.9),
        "max_isometric_force": np.full(M, 1000.0), "optimal_fiber_length": np.full(M, 0.1),
        "max_contraction_velocity": np.full(M, 10.0),
    }  # fmt: skip


FORCE = mb.EnergyModelCfg(muscle_mass="force_over_tension")
"""The synthetic muscles have no measured mass."""


def test_rollout_energetics_speed_frequency_and_metabolics() -> None:
    r = _rollout()
    e = ms.rollout_energetics(
        r, skip_s=1.0, basal_w_per_kg=1.2, standing_w_per_kg=1.4, energy=FORCE
    )
    assert e["window_s"] == [pytest.approx(1.35), pytest.approx(4.35)]
    assert e["n_cycles"] == 3
    assert e["speed_m_s"] == pytest.approx(1.2, rel=1e-9)
    assert e["reference_speed_m_s"] == pytest.approx(1.8, rel=1e-9)
    assert e["stride_frequency_hz"] == pytest.approx(1.0)
    assert e["v_hat"] == pytest.approx(1.2 / np.sqrt(9.81 * 0.9))
    t = r["time"]
    sel = (t > 1.355) & (t <= 4.355)
    assert sel.sum() == 300
    state, params = ms.muscle_inputs(r, energy=FORCE)
    state = mb.MuscleState(**{k: v[sel] for k, v in vars(state).items()})
    want = mb.integrate_metabolics(mb.umberger2010(state, params), 0.01, 70.0, 3.6,
                                   basal_w_per_kg=1.2, standing_w_per_kg=1.4)  # fmt: skip
    u = e["umberger2010"]
    assert u["net_power_w_per_kg"] == pytest.approx(float(want.net.power_w_per_kg))
    assert u["net_cot_j_per_kg_m"] == pytest.approx(
        u["net_power_w_per_kg"] / 1.2, rel=1e-6
    )
    assert u["gross_power_w_per_kg"] - u["net_power_w_per_kg"] == pytest.approx(1.4)
    assert u["gross_power_w_per_kg"] - u["muscle_power_w_per_kg"] == pytest.approx(1.2)
    assert u["net_p_hat"] == pytest.approx(
        float(ms.dimensionless_power(u["net_power_w_per_kg"], 0.9))
    )
    assert e["bhargava2004"]["net_power_w_per_kg"] != u["net_power_w_per_kg"]


def test_rollout_without_cycles_uses_time_window() -> None:
    r = _rollout()
    r["gait_cycles_r"] = np.zeros((0, 2))
    e = ms.rollout_energetics(r, skip_s=1.0, energy=FORCE)
    assert e["n_cycles"] == 0 and np.isnan(e["stride_frequency_hz"])
    assert e["speed_m_s"] == pytest.approx(1.2, rel=1e-3)


def test_muscle_inputs_clip_excitation() -> None:
    r = _rollout(M=2)
    r["excitation"][:] = 1.5
    state, params = ms.muscle_inputs(r, energy=FORCE)
    assert state.excitation.max() == 1.0
    np.testing.assert_allclose(params.mass, mb.muscle_mass(1000.0, 0.1))


# --------------------------------------------------------------------------- real data


@pytest.mark.skipif(not os.environ.get("MYOSUITE_BIOMECH_REFS"),
                    reason="MYOSUITE_BIOMECH_REFS not set")  # fmt: skip
@pytest.mark.biomech_refs("gait/bacek2024/segmented/Sub1_segEnergetics.mat",
                          "gait/bacek2024/Matlab_code.zip")  # fmt: skip
def test_bacek_conventions() -> None:
    """Two subjects: CoT equals net power over belt speed, net power and stride frequency
    rise with speed at preferred cadence, measured cadence follows the metronome, and
    leg length, mass and resting rate are in adult ranges."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    root = bacek2024.dataset_root(biomech_refs_root())
    fw = bacek2024.read_free_walking(root, ["Sub1", "Sub2"])
    assert len(fw.subject) == 30
    ok = np.isfinite(fw.net_power_w_per_kg)
    assert ok.sum() >= 20
    ratio = fw.net_cot_j_per_kg_m[ok] * fw.speed_m_s[ok] / fw.net_power_w_per_kg[ok]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.05)
    for sub in ("Sub1", "Sub2"):
        pref = (fw.subject == sub) & (fw.cadence_offset_pct == 0)
        order = np.argsort(fw.speed_m_s[pref])
        assert np.all(np.diff(fw.stride_frequency_hz[pref][order]) > 0)
        p = fw.net_power_w_per_kg[pref][order]
        if np.isfinite(p).all():
            assert p[-1] > p[0]
    cad = 120.0 / fw.stride_time_s / fw.cadence_target_steps_min
    assert np.nanmedian(cad) == pytest.approx(1.0, abs=0.1)
    assert np.all((fw.leg_length_m > 0.6) & (fw.leg_length_m < 1.1))
    assert np.all((fw.body_mass_kg > 40) & (fw.body_mass_kg < 130))
    assert np.all((fw.resting_w_per_kg > 0.5) & (fw.resting_w_per_kg < 2.5))
