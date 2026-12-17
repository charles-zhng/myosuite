# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Late-stance float of the stance foot before the root fit of ``scripts/mimic/retarget_opensim_ik.py``.

In late stance (60-95 % of each stance run, heel rising) the forefoot carries the body and stays on the
floor, so the lowest point of the stance foot should sit no higher than in midstance (20-50 %). The
subject's own scaled OpenSim model, posed by the same IK, keeps its MTP joint centre within a few mm of
its midstance height. Where the model's foot instead rises in late stance, the root fit pulls the pelvis
down while the other foot swings, which takes the swing foot's clearance.

* Float: median height of the stance foot's lowest material point in late stance minus midstance, on the
  trajectory the first root fit receives (the toes held at the level of the rest of the foot). Subject: the same for the MTP
  joint centre (``toes_*`` origin).
* Pelvis drop: the root fits' vertical correction while the other foot is in 25-75 % of its swing, minus
  its median over the clip.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from myosuite.tests.test_fullbody_v2_clip_clearance import opensim_bodies

pytestmark = pytest.mark.tier2

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "mimic" / "retarget_opensim_ik.py"
)
TRIALS = {
    "AB06": "AB06/treadmill/treadmill_08_01_speed125",
    "AB07": "AB07/treadmill/treadmill_08_01_speed125",
}
FLOAT_TOL_MM = 3.0
"""As the clip-clearance budget: the stance level is a median of a few hundred frames, but shoe-sole
compression under the forefoot is not modelled (assumed up to 2 mm) and the MTP centre is a joint, not a
sole point."""
DROP_TOL_MM = 2.0
"""Pelvis drop the root fit may add during the other foot's swing: the swing-time variation of the fit
on a model whose midstance and late-stance soles are level (HEIGHT_SD is 5 mm per frame)."""


@pytest.fixture(scope="module")
def rt() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retarget_opensim_ik", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parts(st: np.ndarray, lo: float, hi: float) -> np.ndarray:
    from myosuite.core import trajectory_contacts as tc

    return tc.stance_part(st[:, None], lo, hi)[:, 0]


def _late_minus_mid(h: np.ndarray, st: np.ndarray) -> float:
    return float(
        np.median(h[_parts(st, 0.6, 0.95)]) - np.median(h[_parts(st, 0.2, 0.5)])
    )


def fit_stages(
    rt: ModuleType, subject: str, monkeypatch: Any, belt: float = 1.25, **kwargs: Any
) -> dict[str, Any]:
    """Run the clip fit of one trial and keep the trajectory before and after the root fit."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    cap: dict[str, Any] = {}
    landing, fit = rt._landing_heel, rt.tc.fit_root_to_contacts

    def landing_spy(
        m: Any, q: np.ndarray, stance: np.ndarray, dt: float, *args: Any
    ) -> Any:
        cap["stance"] = stance.copy()
        return landing(m, q, stance, dt, *args)

    def fit_spy(m: Any, q: np.ndarray, *args: Any) -> np.ndarray:
        cap.setdefault("pre", q.copy())
        cap["fit"] = fit(m, q, *args)
        return cap["fit"]

    monkeypatch.setattr(rt, "_landing_heel", landing_spy)
    monkeypatch.setattr(rt.tc, "fit_root_to_contacts", fit_spy)
    root = camargo2021.dataset_root(biomech_refs_root())
    trial = root / TRIALS[subject]
    m, _, meta = rt.retarget_trial(trial, "myofullbody_v2", belt, **kwargs)
    cap["model"], cap["trial"] = m, trial
    cap["t"] = (
        meta["header_time_frame0_s"] + np.arange(len(cap["pre"])) / meta["frequency"]
    )
    return cap


def stance_float(cap: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Per side: model and subject late-stance float (mm) and the root fit's pelvis drop (mm)."""
    from myosuite.core import trajectory_contacts as tc
    from myosuite.integrations import camargo2021

    m, st, t = cap["model"], cap["stance"], cap["t"]
    height, _ = tc.foot_contacts(m, cap["pre"])
    trial = cap["trial"]
    (osim,) = sorted((trial.parents[1] / "osimxml").glob("*.osim"))
    ik = camargo2021.read_table(trial / "ik_data.csv")
    metres = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
    q = {k: np.interp(t, ik["Header"], v) * (1.0 if k in metres else np.pi / 180)
         for k, v in ik.items() if k != "Header"}  # fmt: skip
    bodies = opensim_bodies(osim, q)
    dz = cap["fit"][:, 2] - cap["pre"][:, 2]
    out = {}
    for i, side in enumerate("lr"):
        swing = tc.stance_part((~st[:, 1 - i])[:, None], 0.25, 0.75)[:, 0]
        out[side] = {
            "model": _late_minus_mid(height[:, i], st[:, i]) * 1e3,
            "subject": _late_minus_mid(bodies[f"toes_{side}"][0][:, 1], st[:, i]) * 1e3,
            "pelvis_drop": float(np.median(dz[swing]) - np.median(dz)) * 1e3,
        }
    return out


@pytest.mark.biomech_refs("gait/camargo2021")
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(
            "AB06",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "the IK leaves the model's foot 4-6 deg toe-up in midstance, so its forefoot rises 11.7 (L) "
                    "and 16.7 mm (R) above its midstance level in late stance against the subject's -1.1 mm + 3 mm; "
                    "the root fits lower the pelvis 3.7-4.3 mm over the other foot's swing (bound 2 mm)"
                ),
            ),
        ),  # fmt: skip
        pytest.param(
            "AB07",
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "the right forefoot floats 1.5 mm in late stance against the subject's -4.0 mm + 3 mm "
                    "(the pelvis drops 2.0 mm over the left foot's swing, bound 2 mm)"
                ),
            ),
        ),  # fmt: skip
    ],
)
def test_stance_foot_does_not_float_in_late_stance(
    subject: str, rt: ModuleType, monkeypatch: Any
) -> None:
    got = stance_float(fit_stages(rt, subject, monkeypatch))
    print(f"{subject}: {got}")
    for side, v in got.items():
        assert v["model"] <= v["subject"] + FLOAT_TOL_MM, f"{side}: float {v}"
        assert v["pelvis_drop"] >= -DROP_TOL_MM, f"{side}: pelvis drop {v}"


@pytest.mark.biomech_refs("gait/camargo2021")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "g128: with fix_toe_axis (default since 2026-12-16) the right forefoot of AB06 floats 5.48 mm against "
        "the subject's -1.15 mm + 3 mm in late stance (pelvis drop -0.14 mm); passes with myo_sim's toe axis. "
        "The subject value is the MTP joint centre of its scaled OpenSim model, not a foot measurement"
    ),
)
def test_level_feet_keeps_the_forefoot_down_in_late_stance(
    rt: ModuleType, monkeypatch: Any
) -> None:
    """``level_feet`` removes the late-stance float on AB06 (the pelvis drop over the left swing is not
    from the float and stays)."""
    got = stance_float(fit_stages(rt, "AB06", monkeypatch, level_feet=True))
    print(f"AB06 level_feet: {got}")
    for side, v in got.items():
        assert v["model"] <= v["subject"] + FLOAT_TOL_MM, f"{side}: float {v}"
