# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The joint-kinetics scorer against a van der Zee 2022 clip's own trial: the run takes that trial's Visual3D
strides as its own reference (not a Camargo trial), and the same-trial ground force, centre of pressure and stance
comparison gives a perfect score to the belts' own signals and a negative correlation to a reversed one."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
DATA = (
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/five_strides",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
)


@pytest.fixture(scope="module")
def jks() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_joint_kinetics", SCRIPTS / "score_joint_kinetics.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_vdz_trial_from_clip_metadata(jks: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "c.npz"
    np.savez(path, qpos=np.zeros((2, 3)),
             refit_meta=np.array(json.dumps({"dataset": "vanderzee2022", "subject": "p4", "trial": "T21"})))  # fmt: skip
    assert jks.vanderzee_trial(str(path)) == (4, 21)
    assert jks.vanderzee_key((4, 21)) == "vdz_p4_T21"
    np.savez(
        path,
        qpos=np.zeros((2, 3)),
        refit_meta=np.array(json.dumps({"dataset": "camargo2021"})),
    )
    assert jks.vanderzee_trial(str(path)) is None


def test_run_references_take_the_own_vdz_trial(jks: ModuleType) -> None:
    refs = {"camargo_AB07_1.25": "ab07", "vdz_p4_T21": "p4", "vdz_p7_T21": "p7",
            "scherpereel_1.2": "sch", "vanderzee_1.25": "vz"}  # fmt: skip
    assert jks.run_references(refs, "vdz_p7_T21") == {
        "vdz_trial": "p7",
        "scherpereel_1.2": "sch",
        "vanderzee_1.25": "vz",
    }
    assert jks.run_references(refs, "camargo_AB07_1.25")["camargo_trial"] == "ab07"


def _walk(
    rate: float, seconds: float = 12.0, stride: float = 1.1, duty: float = 0.62
) -> dict:
    """Two feet half a stride apart: a vertical double hump and a braking-propulsion fore-aft wave in stance."""
    t = np.arange(int(seconds * rate)) / rate
    out: dict = {"t": t}
    for s, lag in (("r", 0.0), ("l", 0.5)):
        ph = ((t / stride - lag) % 1.0) / duty
        on = ph < 1.0
        g = np.zeros((len(t), 3))
        g[on, 0] = 1.1 * np.sin(np.pi * ph[on]) + 0.2 * np.sin(3 * np.pi * ph[on])
        g[on, 1] = -0.2 * np.sin(2 * np.pi * ph[on])
        g[on, 2] = 0.05 * np.sin(np.pi * ph[on])
        hs = np.arange(lag, seconds / stride) * stride
        out[s] = {"grf_bw": g, "cop_ahead_m": np.where(on, -0.05 + 0.2 * ph, np.nan), "heel_strike": hs,
                  "toe_off": hs + duty * stride}  # fmt: skip
    for s, o in (("r", "l"), ("l", "r")):
        out[s]["single"] = (out[s]["grf_bw"][:, 0] > 0) & (out[o]["grf_bw"][:, 0] <= 0)
    return out


def test_foot_agreement_of_the_plates_with_themselves_and_reversed(
    jks: ModuleType,
) -> None:
    plate, model = _walk(1200.0), _walk(50.0)
    res = jks.foot_agreement(model, plate, (1.0, 11.0))
    for s in "rl":
        assert res[s]["n_cycles_model"] >= 8 and res[s]["n_cycles_plate"] >= 8
        for ax in jks.AXES:
            assert (
                res[s]["grf_cycle"][ax]["r"] > 0.99
                and res[s]["grf_cycle"][ax]["r2"] > 0.97
            )
            assert res[s]["grf_trial_clock"][ax]["r2"] > 0.99
        assert abs(res[s]["cop_ahead_ankle"]["midstance_offset_m"]) < 0.005
        assert res[s]["stance_fraction"]["model"] == pytest.approx(0.62, abs=0.02)
        assert res[s]["stance_fraction"]["plate"] == pytest.approx(0.62, abs=0.001)
    for s in "rl":
        model[s]["grf_bw"][:, 1] *= -1.0
    res = jks.foot_agreement(model, plate, (1.0, 11.0))
    assert res["r"]["grf_cycle"]["fore_aft"]["r"] < -0.99
    assert res["r"]["grf_cycle"]["vertical"]["r"] > 0.99


@pytest.mark.biomech_refs(*DATA)
def test_export_cycles_follow_the_five_strides_conventions() -> None:
    """The whole trial's Visual3D export cycles agree with the authors' five-strides file of the same trial."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import vanderzee2022 as vdz

    root = vdz.dataset_root(biomech_refs_root())
    whole = vdz.export_cycles(root, 4, 21)
    five = vdz.trial_cycles(vdz.load_subject(root, 4)[20], "p4", 1.25)
    assert len(whole.subject) > 40 and whole.coordinates == five.coordinates
    for c in whole.coordinates:
        for kind, tol in (("moment", 0.15), ("angle", 4.0)):
            a, b = (
                np.nanmean(whole.channel(kind, c), 0),
                np.nanmean(five.channel(kind, c), 0),
            )
            assert np.corrcoef(a, b)[0, 1] > 0.95, (c, kind)
            assert np.sqrt(np.mean((a - b) ** 2)) < tol, (c, kind)


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    ("subject", "trial", "least"), [(7, 32, 20), (3, 21, 35), (4, 20, 25)]
)
def test_export_cycles_drop_stances_without_their_ground_reaction(
    subject: int, trial: int, least: int
) -> None:
    """Every kept export cycle has a late-stance plantarflexor moment (Winter 1991: present in every
    level-walking stride). Before the fix, p7 T32 had none from cycle 26 on (the right ankle
    markers' labels swap there: the belt CoP lies 120 mm behind them), p3 T21 none from cycle 43
    on, and p4 T20 none in feet-on-both-belts strides and in stances Visual3D computed without
    the belt force (moment about 0)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import vanderzee2022 as vdz

    kc = vdz.export_cycles(vdz.dataset_root(biomech_refs_root()), subject, trial)
    push_off = kc.channel("moment", "ankle_angle")[:, 35:60].min(1)
    assert len(push_off) >= least
    assert push_off.max() < -0.5, np.flatnonzero(push_off >= -0.5)


@pytest.mark.biomech_refs(*DATA)
def test_belts_read_at_the_control_rate_agree_with_themselves(jks: ModuleType) -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

    plate = jks.plate_signals(biomech_refs_root(), (4, 21))
    k = np.arange(0, len(plate["t"]), 24)
    model = {"t": plate["t"][k], **{s: {**plate[s], "grf_bw": plate[s]["grf_bw"][k],
             "cop_ahead_m": plate[s]["cop_ahead_m"][k], "single": plate[s]["single"][k]} for s in "rl"}}  # fmt: skip
    res = jks.foot_agreement(model, plate, (10.0, 60.0))
    for s in "rl":
        assert res[s]["n_cycles_plate"] > 30
        for ax in ("vertical", "fore_aft"):
            assert (
                res[s]["grf_cycle"][ax]["r2"] > 0.99
                and res[s]["grf_trial_clock"][ax]["r2"] > 0.98
            )
        assert abs(res[s]["cop_ahead_ankle"]["midstance_offset_m"]) < 0.002
        assert 0.55 < res[s]["stance_fraction"]["plate"] < 0.70
