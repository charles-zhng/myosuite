# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``scripts/eval_fullbody_v2_biomech.py`` on the CPU: the report builds, carries units
and lists what it cannot compute (synthetic clip, baselines; not a trained policy)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from myosuite.biomechanics.rollout_record import gait_events

pytestmark = pytest.mark.tier2

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_fullbody_v2_biomech.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("eval_fullbody_v2_biomech", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    name = resolve_model("myofullbody_v2")
    path = tmp_path_factory.mktemp("clips") / "synthetic.npz"
    write_synthetic_clip(path, compiled_body(name), 0.6, 1.0, 0.2, 0, model_name=name)
    return path


def _metrics(report: dict) -> set[str]:
    return {n["metric"] for n in report["not_computable"]}


def test_zero_baseline_report(ev, clip: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    ev.main(["--baseline", "zero", "--clip", str(clip), "--seconds", "0.2",
             "--no-termination", "--out", str(out)])  # fmt: skip
    rep = json.loads(out.read_text())
    assert out.with_suffix(".md").read_text().startswith("# Biomechanics evaluation")
    assert (
        "NOT A TRAINED POLICY" in rep["policy"]["label"]
        and not rep["policy"]["trained"]
    )
    cpu = rep["backends"]["cpu"]
    assert cpu["tracking"]["steps"] == 20 and cpu["tracking"]["mpjpe_mm"] >= 0
    assert cpu["effort"]["mean_sq_activation"] == pytest.approx(0.0, abs=1e-6)
    assert {"mpjpe_mm", "grf", "jrf", "power", "cot"} <= set(rep["units"])
    missing = _metrics(rep)
    assert ("metabolics" in cpu) != ("metabolics" in missing)
    if "metabolics" in cpu:
        gross = cpu["metabolics"]["umberger2010"]["gross_power_w_per_kg"]
        assert gross > cpu["metabolics"]["basal_w_per_kg"] - 1e-6
    assert {"camargo_reference", "jrf", "emg"} <= missing
    assert all(n["reason"] for n in rep["not_computable"])
    assert len(rep["limitations"]) >= 3 and "stronger" in rep["limitations"][0]


@pytest.mark.biomech_refs(
    "muscle_architecture/handsfield2014/mmc1.docx", "gait/bacek2024"
)
def test_net_metabolic_power_is_against_standing(ev, clip: Path) -> None:
    """Net metabolic power is the muscle power minus the same body's standing muscle power,
    both with measured muscle masses although the task trains on force masses; the
    measured reference is Baček 2024's net power at 1.1 m/s, read from the dataset."""
    from myosuite.biomechanics.metabolics import SCORING_ENERGY  # noqa: PLC0415
    from myosuite.terms.metabolic_effort import MetabolicIndex  # noqa: PLC0415

    env = ev.make_cpu_env(ev.task_kwargs(str(clip), "myofullbody_v2", None, False))
    try:
        trained = env.unwrapped.task.effort.metabolic_model
        assert trained.muscle_mass == "force_over_tension"
        ro = ev.rollout_cpu(env, ev.zero_policy(env.unwrapped.model.nu), 10)
        standing = ev.standing_reference(env)
        met = ev.analyse(env, ro, ev.Report(), None, None, 1.2, standing)["metabolics"]
        index = MetabolicIndex.from_model(env.unwrapped.model, energy=SCORING_ENERGY)
    finally:
        env.close()
    assert met["energy_model"]["muscle_mass"] == "measured_volume"
    assert met["standing"]["muscle_mass_kg"] == pytest.approx(
        float(np.sum(index.params.mass)), rel=1e-9
    )
    for name in ("umberger2010", "bhargava2004"):
        o = met[name]
        assert "net_power_w_per_kg" not in o
        assert o["net_vs_standing_power_w_per_kg"] == pytest.approx(
            o["muscle_power_w_per_kg"] - standing[name], rel=1e-12
        )
    ref = met["literature"]["net_vs_standing_power_w_per_kg"]
    assert ref["speed_m_per_s"] == 1.1 and ref["test"] == "T3" and ref["n"] > 0
    assert 0 < ref["sd"] < ref["mean"]
    assert "net_power_w_per_kg" not in ev.LITERATURE


def test_cycle_helpers(ev) -> None:
    t = np.arange(0, 5, 0.01)
    fz = np.where((t % 1.0) < 0.6, 800.0, 0.0)
    hs = gait_events(fz, t, 40.0)[0]
    assert np.allclose(np.diff(hs), 1.0) and len(ev._cycles(hs)) == len(hs) - 1
    assert ev._r2(np.ones(5) + np.arange(5), np.ones(5) + np.arange(5)) == 1.0
    assert ev._fmt(None, ".2f") == "n/a" and ev._fmt(0.5, ".2f") == "0.50"


def test_camargo_reference(ev) -> None:
    trial = ev.CAMARGO / "AB06" / "treadmill" / "treadmill_08_01_speed125"
    if not (trial / "emg_data.csv").is_file():
        pytest.skip("Camargo data not staged")
    cam = ev.camargo_reference(trial, "AB06", 1.25)
    assert cam.n_cycles > 10 and cam.mass == pytest.approx(74.84)
    assert 1.0 < cam.grf["vertical"].max() < 1.5
    assert set(ev.EMG_MAP) <= set(cam.emg)
    assert all(v.max() == pytest.approx(1.0) for v in cam.emg.values())
    assert 0.55 < cam.stance_frac < 0.7


@pytest.mark.slow
def test_sensor_report(ev, clip: Path, tmp_path: Path) -> None:
    """With the joint-load and plantar sensors the JRF and CoP code runs."""
    out = tmp_path / "report.json"
    ev.main(["--baseline", "reference-pd", "--clip", str(clip), "--seconds", "0.5",
             "--no-termination", "--body-json", '{"enable_jrf_sensors": true}',
             "--out", str(out)])  # fmt: skip
    rep = json.loads(out.read_text())
    assert rep["config"]["body"]["enable_jrf_sensors"]
    cpu = rep["backends"]["cpu"]
    assert "jrf" not in _metrics(rep)
    assert "jrf" in cpu or "jrf_peaks_bw" in cpu
