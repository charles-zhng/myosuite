# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Scorers on subject bodies: each rollout is compared with the Camargo trial its clip
was fitted to (not always AB06), the subject's own stride time and EMG timing are
reported, and a rollout without a gait cycle is skipped instead of failing the run."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
TRIAL = "treadmill/treadmill_08_01_speed125"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def jks() -> ModuleType:
    return _script("score_joint_kinetics")


@pytest.fixture(scope="module")
def ev() -> ModuleType:
    return _script("eval_fullbody_v2_biomech")


def _clip(path: Path, meta: dict | None) -> str:
    arrays = {"qpos": np.zeros((2, 3))}
    if meta is not None:
        arrays["refit_meta"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    return str(path)


def test_camargo_trial_from_clip_metadata(jks: ModuleType, tmp_path: Path) -> None:
    meta = {"dataset": "camargo2021", "subject": "AB07", "belt_speed_mps": 1.25,
            "source_file": f"/refs/gait/camargo2021/AB07/{TRIAL}/ik_data.csv"}  # fmt: skip
    trial = jks.camargo_trial(_clip(tmp_path / "c.npz", meta))
    assert trial == ("AB07", TRIAL, 1.25)
    assert jks.camargo_key(trial) == "camargo_AB07_1.25"
    del meta["belt_speed_mps"]
    assert jks.camargo_trial(_clip(tmp_path / "d.npz", meta))[2] == 1.25


def test_camargo_trial_default_without_metadata(
    jks: ModuleType, tmp_path: Path
) -> None:
    assert jks.camargo_trial(_clip(tmp_path / "c.npz", None)) == jks.CAMARGO_TRIAL
    kit = {"dataset": "kit", "subject": "x", "source_file": "/a/b.c3d"}
    assert jks.camargo_trial(_clip(tmp_path / "k.npz", kit)) == jks.CAMARGO_TRIAL
    assert jks.camargo_key(jks.CAMARGO_TRIAL) == "camargo_AB06_1.25"


def test_run_references_take_the_own_trial(jks: ModuleType) -> None:
    refs = {"camargo_AB06_1.25": "ab06", "camargo_AB07_1.25": "ab07",
            "scherpereel_1.2": "sch", "vanderzee_1.25": "vz"}  # fmt: skip
    own = jks.run_references(refs, "camargo_AB07_1.25")
    assert own == {
        "camargo_trial": "ab07",
        "scherpereel_1.2": "sch",
        "vanderzee_1.25": "vz",
    }
    assert next(iter(own)) == "camargo_trial"


def test_emg_scorer_skips_a_rollout_without_cycles() -> None:
    emg = _script("score_emg_gait120")
    r = {"gait_cycles_r": np.zeros((0, 2)), "clip": "c.npz"}
    with pytest.raises(emg.NoCycleError):
        emg.model_gait(r, 1.0, None)


def test_emg_scorer_scores_st_sm_group_next_to_st() -> None:
    """ST+SM is the force-weighted mean of both medial hamstrings and is scored against the
    ST channel in its own section; the ST channel itself stays semitendinosus alone."""
    emg = _script("score_emg_gait120")
    t = np.arange(0.0, 4.0, 0.01)
    act = np.stack([np.zeros_like(t), np.full_like(t, 0.4), np.full_like(t, 0.1)], 1)
    r = {"muscle_names": np.array(["semiten_r", "semimem_r", "bflh_r"]), "activation": act,
         "max_isometric_force": np.array([100.0, 300.0, 200.0]), "time": t,
         "dof_names": np.array(["knee_angle_r"]),
         "moment_arm_index": np.array([[0, 0], [1, 0], [2, 0]])}  # fmt: skip
    cyc = np.stack([np.arange(0.0, 3.0), np.arange(1.0, 4.0)], 1)
    groups, used, _ = emg.model_curves(
        r, cyc, "activation", {g: m for g, (_, m) in emg.GROUP_MAP.items()}
    )
    assert emg.GROUP_MAP["ST+SM"][0] == "ST"
    assert used["ST+SM"] == ["semiten_r", "semimem_r"]
    np.testing.assert_allclose(groups["ST+SM"], 0.3)
    channels, _, _ = emg.model_curves(r, cyc, "activation")
    np.testing.assert_allclose(channels["ST"], 0.0)
    pct = np.arange(101.0)
    curve = 0.2 + 0.1 * np.sin(2 * np.pi * pct / 100.0)
    raw = np.stack([curve * (1.0 + 0.1 * k) for k in range(5)])
    out = emg.score_channel(curve, raw, 1.0, SimpleNamespace(threshold=0.3))
    ts = out["windows"]["terminal_swing"]
    assert ts["model"] == pytest.approx(curve[87:].mean())
    assert ts["population"]["n"] == 5


def test_emg_scorer_cohort_options_and_tables(tmp_path: Path) -> None:
    """``--cohorts`` reads ``<refs>/gait/<cohort>/derived/subject_means.npz`` unless
    ``--cohort-dir`` is given, and the report lists the all-subject rows only."""
    emg = _script("score_emg_gait120")
    a = emg.parse_args(["--rollout", "x.npz", "--out", "o.json", "--refs", str(tmp_path),
                        "--cohorts", "vancriekinge2023", "schreiber2019"])  # fmt: skip
    assert a.cohorts == ["vancriekinge2023", "schreiber2019"]
    assert emg.cohort_path(a, "schreiber2019") == (
        tmp_path / "gait" / "schreiber2019" / "derived" / "subject_means.npz"
    )
    a.cohort_dir = tmp_path / "staged"
    assert (
        emg.cohort_path(a, "schreiber2019")
        == tmp_path / "staged" / "schreiber2019" / "subject_means.npz"
    )
    with pytest.raises(SystemExit):
        emg.parse_args(
            ["--rollout", "x.npz", "--out", "o.json", "--cohorts", "camargo2021"]
        )
    ceiling = {
        "r": {"median": 0.9},
        "abs_lag_ms": {"median": 20.0},
        "max_onset_offset_ms": {"median": 80.0},
    }
    e = {
        "n_subjects": 27,
        "r": 0.5,
        "lag_ms": -40.0,
        "max_onset_offset_ms": 120.0,
        "ceiling": ceiling,
    }
    v = {"model": 8.0, "mean": 10.0, "sd": 2.0, "n": 31, "z": -1.0}
    runs = {"run": {"emg": {"schreiber2019/R/GMAX/all": e, "schreiber2019/R/GMAX/M": e},
                    "rom": {"vancriekinge2023/L/pelvis_obliquity/all": v,
                            "vancriekinge2023/L/pelvis_obliquity/F": v}}}  # fmt: skip
    text = "\n".join(emg.cohort_markdown(runs))
    assert (
        "| schreiber2019 | R | GMAX | 27 | 0.50 | 0.90 | -40 | 20 | 120 | 80 |" in text
    )
    assert (
        "| vancriekinge2023 | L | pelvis_obliquity | 8.0 | 10.0 +/- 2.0 (31) | -1.0 |"
        in text
    )
    assert text.count("GMAX") == 1 and text.count("pelvis_obliquity") == 1
    assert "not the tracked person" in text


def test_emg_summary_lag_against_own_trial(ev: ModuleType) -> None:
    """A model envelope 10 % of the cycle later than the subject's gives a +10 % lag,
    100 ms at the subject's 1 s stride."""
    phase = np.linspace(0.0, 1.0, 101)
    ref = np.exp(-(((phase - 0.3) / 0.08) ** 2))
    t = np.arange(0.0, 6.0, 0.005)
    act = np.exp(-((((t % 1.0) - 0.4) / 0.08) ** 2))
    rep = SimpleNamespace(names=["soleus_r"], activation=act[:, None], t=t)
    cam = ev.CamargoRef(trial=f"/x/AB07/{TRIAL}", subject="AB07", mass=55.34, speed=1.25,
                        n_cycles=5, emg={"soleus": ref}, grf={}, cop_ap_cm=np.zeros(51),
                        stance_frac=0.6, stride_s=1.0)  # fmt: skip
    cyc = np.stack([np.arange(0.0, 5.0), np.arange(1.0, 6.0)], 1)
    out = ev.emg_summary(rep, cyc, cam)
    sol = out["per_muscle"]["soleus"]
    assert sol["lag_pct"] == pytest.approx(10.0, abs=1.0)
    assert sol["r_at_lag"] > 0.99 > sol["r"]
    assert out["mean_abs_lag_ms"] == pytest.approx(100.0, abs=10.0)
    assert "AB07" in out["reference"]


@pytest.mark.biomech_refs(
    f"gait/camargo2021/AB06/{TRIAL}/gcRight_data.csv",
    f"gait/camargo2021/AB07/{TRIAL}/gcRight_data.csv",
)
@pytest.mark.parametrize("subject,mass", [("AB06", 74.84), ("AB07", 55.34)])
def test_camargo_reference_per_subject(ev: ModuleType, jks: ModuleType, subject: str,
                                       mass: float) -> None:  # fmt: skip
    """Each subject's own trial resolves: their mass, a plausible stride time at 1.25 m/s,
    and joint-kinetics cycles normalised by their own mass."""
    from myosuite.integrations import camargo2021  # noqa: PLC0415

    root = camargo2021.dataset_root(ev.REFS)
    cam = ev.camargo_reference(root / subject / TRIAL, subject, 1.25)
    assert cam.mass == pytest.approx(mass)
    assert 0.9 < cam.stride_s < 1.4 and cam.n_cycles >= 5
    refs = jks.load_references(ev.REFS, 1.25, [(subject, TRIAL, 1.25)])
    kc = refs[f"camargo_{subject}_1.25"]["kc"]
    assert kc.source == f"camargo2021/{subject}/{Path(TRIAL).name}"
    assert 0.9 < kc.stride_s.mean() < 1.4
    v, _ = jks.jk.feature_value(kc.channel("moment", "ankle_angle").mean(0),
                                jks.jk.MOMENT_FEATURES["ankle_angle"][0])  # fmt: skip
    assert -2.5 < v < -1.0


def _a2_strides(shifts_pct: list[float], peaks: list[float]) -> np.ndarray:
    pct = np.linspace(0.0, 100.0, 101)
    return np.array(
        [
            p * np.exp(-0.5 * ((pct - 53.0 - s) / 4.0) ** 2)
            for s, p in zip(shifts_pct, peaks)
        ]
    )


def test_per_stride_a2_is_each_strides_own_peak(jks: ModuleType) -> None:
    shifts, peaks = [-6.0, -2.0, 2.0, 6.0], [3.0, 3.4, 3.8, 4.2]
    strides = _a2_strides(shifts, peaks)
    each = jks.per_stride_feature(strides, jks.A2)
    assert each["n"] == 4
    assert each["mean"] == pytest.approx(np.mean(peaks), abs=1e-9)
    assert each["sd"] == pytest.approx(np.std(peaks, ddof=1), abs=1e-9)
    assert jks.jk.feature_value(strides.mean(0), jks.A2)[0] < each["mean"] - 0.5
    with_nan = np.vstack([strides, np.full(101, np.nan)])
    assert jks.per_stride_feature(with_nan, jks.A2)["n"] == 4


def test_reference_summary_reports_both_a2_values(jks: ModuleType) -> None:
    strides = _a2_strides([-5.0, 0.0, 5.0], [3.0, 3.5, 4.0])
    zeros = np.zeros_like(strides)
    kc = SimpleNamespace(source="synthetic", notes="", subject=np.array(["S1"] * 3),
                         speed_m_s=np.full(3, 1.25), stride_s=np.full(3, 1.1),
                         coordinates=("ankle_angle",),
                         channel=lambda kind, c: strides if kind == "power" else zeros)  # fmt: skip
    a2 = jks.reference_summary("syn", {"kc": kc, "unit": "stride"})["ankle_A2"]
    assert a2["per_stride"]["mean"] == pytest.approx(3.5, abs=1e-9)
    assert a2["mean_curve"] == pytest.approx(
        jks.jk.feature_value(strides.mean(0), jks.A2)[0]
    )
    assert a2["mean_curve"] < a2["per_stride"]["mean"]
