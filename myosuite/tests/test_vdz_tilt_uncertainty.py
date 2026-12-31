# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The pelvic tilt reported by ``scripts/mimic/retarget_vdz_markers.py`` covers its own error.

Synthetic markers only. The pelvis markers sit exactly on a known pelvis, so the true
``tilt_deg`` is zero. The thigh cluster slides on the femur in proportion to hip
flexion, as skin markers do; the slide repeats in every trial, so the spread over
trials cannot show the error it causes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytestmark = pytest.mark.tier1

ROOT = Path(__file__).resolve().parents[2]
RATE = 120.0
LANDMARKS = {
    "LASI": np.array([0.0, 0.12, 0.0]),
    "RASI": np.array([0.0, -0.12, 0.0]),
    "SACR": np.array([-0.14, 0.0, 0.0]),
    "HJC_L": np.array([-0.056, 0.077, -0.078]),
    "HJC_R": np.array([-0.056, -0.077, -0.078]),
}
"""Pelvis of the synthetic subject and of the model, from the ASIS midpoint [m]."""
THIGH = {
    "TH1": (0.06, 0.03, -0.15),
    "TH2": (0.05, -0.04, -0.28),
    "TH3": (-0.02, 0.06, -0.27),
    "LEP": (0.0, 0.05, -0.40),
    "MEP": (0.0, -0.05, -0.40),
}
"""Left thigh markers from the hip centre [m] (right: mirrored)."""


@pytest.fixture
def wf(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = ROOT / "scripts" / "mimic" / "retarget_vdz_markers.py"
    spec = importlib.util.spec_from_file_location("retarget_vdz_markers", path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "model_landmarks", lambda m, qpos=None: dict(LANDMARKS))
    monkeypatch.setattr(mod, "upper_targets", lambda *a: {})
    return mod


def _static(depth: float) -> dict[str, np.ndarray]:
    out = {n: LANDMARKS[n].copy() for n in ("LASI", "RASI", "SACR")}
    for n in ("LASI", "RASI"):
        out[n][0] += depth
    for s, sg in (("L", 1.0), ("R", -1.0)):
        for n, v in THIGH.items():
            out[f"{s}{n}"] = LANDMARKS[f"HJC_{s}"] + np.array(v) * [1.0, sg, 1.0]
        for n, y in (("LML", 0.04), ("MML", -0.04)):
            out[f"{s}{n}"] = LANDMARKS[f"HJC_{s}"] + np.array([0.0, sg * y, -0.8])
    return out


def _trial(
    static: dict[str, np.ndarray], slide_m_per_rad: float, flexion: float
) -> SimpleNamespace:
    """20 s of walking-like hip motion; TH1-3 slide forward on the thigh with hip flexion."""
    ph = 2 * np.pi * np.arange(round(20 * RATE)) / RATE
    tracks = {n: np.tile(static[n], (len(ph), 1)) for n in ("LASI", "RASI", "SACR")}
    for s, shift in (("L", 0.0), ("R", np.pi)):
        flex = flexion * np.sin(ph + shift)
        ab, ax = 0.1 * np.sin(ph + shift + 1.0), 0.1 * np.cos(2 * ph + shift)
        r = Rotation.from_euler("yxz", np.c_[-flex, ab, ax]).as_matrix()
        hip = LANDMARKS[f"HJC_{s}"]
        for n in THIGH:
            v = np.tile(static[f"{s}{n}"] - hip, (len(ph), 1))
            if n.startswith("TH"):
                v[:, 0] += slide_m_per_rad * flex
            tracks[f"{s}{n}"] = hip + np.einsum("tij,tj->ti", r, v)
    names = tuple(tracks)
    return SimpleNamespace(
        marker_names=names,
        markers=np.stack([tracks[n] for n in names], 1),
        marker_rate=RATE,
    )


@pytest.mark.parametrize("slide_m_per_rad", [-0.05, 0.01])
def test_true_tilt_lies_within_two_reported_uncertainties(
    wf: ModuleType, monkeypatch: pytest.MonkeyPatch, slide_m_per_rad: float
) -> None:
    from myosuite.integrations import vanderzee2022 as vdz

    static = _static(wf.ASIS_TISSUE_M + wf.MARKER_RADIUS_M)
    raw = {t: _trial(static, slide_m_per_rad, 0.35 + 0.02 * t) for t in (1, 2, 3)}
    monkeypatch.setattr(
        vdz, "check_trial", lambda *a: SimpleNamespace(usable=True, relabel={})
    )
    monkeypatch.setattr(vdz, "raw_trial", lambda root, subject, trial: raw[trial])
    monkeypatch.setattr(vdz, "relabel", lambda trial, mapping: trial)
    ratio = 0.12 / 0.077
    hjc = wf.functional_hip_centres(Path(), 0, static, list(raw), ratio)
    rep = wf.pelvis_report(None, SimpleNamespace(qpos=None), static, hjc)
    print({k: v for k, v in rep.items() if k.startswith("tilt")})
    assert abs(rep["tilt_deg"]) > 5.0, "the sliding cluster must cause a tilt error"
    assert rep["tilt_sd_deg"] < 1.0, "the error must repeat over trials"
    assert abs(rep["tilt_deg"]) < 2.0 * rep["tilt_uncertainty_deg"]


def test_hip_centre_record_without_knee_path_names_the_remedy(
    wf: ModuleType, tmp_path: Path
) -> None:
    """A record written before the knee path was stored says which file to delete and rerun."""
    record = tmp_path / "p4_hip_centres.json"
    record.write_text(json.dumps({"trials": {}, "HJC_L": [0, 0, 0]}))
    with pytest.raises(ValueError, match="knee_path") as e:
        wf.subject_hip_centres(4, tmp_path)
    assert str(record) in str(e.value) and "delete" in str(e.value).lower()
