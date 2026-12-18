# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Gait events from a foot's vertical ground force at the 50 Hz control rate.

Signals mimic the saved rollouts of the subject-scaled walkers: 1.08 s strides with
0.66 s of stance, and a single-step (0.02 s) ground hit of 0.4 body weights by the
swing foot 0.12 s after toe-off, as seen in ``p4_T21`` (right foot).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from myosuite.biomechanics.rollout_record import gait_events, swing_contacts

pytestmark = pytest.mark.tier1

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT = SCRIPTS / "eval_fullbody_v2_biomech.py"
DT = 0.02
STRIDE_S = 1.08
STANCE_S = 0.66
BW = 560.0
THRESHOLD = 0.05 * BW


@pytest.fixture(scope="module")
def ev() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eval_fullbody_v2_biomech", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _k(x: float) -> int:
    return int(round(x / DT))


def walking_fz(
    hits_after: tuple[int, ...] = (1, 4), end_s: float = 9.9
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """``(t, fz, heel_strikes, toe_offs, hit_times)`` of a 50 Hz walk (N)."""
    t = np.arange(1, _k(end_s) + 1) * DT
    fz = np.zeros_like(t)
    hs = 0.40 + STRIDE_S * np.arange(9)
    for a in hs:
        i0, i1 = _k(a) - 1, _k(a + STANCE_S) - 1
        ph = np.linspace(0.0, 1.0, i1 - i0)
        fz[i0:i1] = BW * (0.8 + 0.3 * np.sin(2 * np.pi * ph))
    to = hs + STANCE_S
    hits = []
    for k in hits_after:
        i = _k(to[k] + 0.12) - 1
        fz[i] = 0.4 * BW
        hits.append(float(t[i]))
    return t, fz, hs, to, hits


def test_one_step_swing_contact_is_no_gait_event() -> None:
    t, fz, hs, to, hits = walking_fz()
    got_hs, got_to = gait_events(fz, t, THRESHOLD)
    np.testing.assert_allclose(got_hs, hs, atol=1e-9, err_msg=f"swing hits at {hits}")
    np.testing.assert_allclose(got_to, to, atol=1e-9)


def test_eval_gait_cycles_span_whole_strides_despite_swing_contacts(
    ev: ModuleType,
) -> None:
    t, fz, hs, _, _ = walking_fz()
    grf = np.zeros((len(t), 3))
    grf[:, 2] = fz
    rep = SimpleNamespace(t=t, grf={"r": grf}, body_mass=BW / ev.G)
    cyc, _ = ev.gait_cycles(rep, None, None)
    np.testing.assert_allclose(cyc, np.stack([hs[:-1], hs[1:]], 1), atol=1e-9)


def test_brief_unloading_in_stance_is_no_gait_event() -> None:
    t, fz, hs, to, _ = walking_fz(hits_after=())
    fz[_k(hs[3] + 0.30) - 1] = 0.0
    got_hs, got_to = gait_events(fz, t, THRESHOLD)
    np.testing.assert_allclose(got_hs, hs, atol=1e-9)
    np.testing.assert_allclose(got_to, to, atol=1e-9)


def test_no_event_within_min_phase_of_the_record_ends() -> None:
    t, fz, hs, to, _ = walking_fz(hits_after=())
    # Record ends 0.06 s after the last toe off and 0.06 s after a heel strike.
    end_swing = _k(to[-1] + 0.06)
    got_hs, got_to = gait_events(fz[:end_swing], t[:end_swing], THRESHOLD)
    np.testing.assert_allclose(got_to, to[:-1], atol=1e-9)
    np.testing.assert_allclose(got_hs, hs, atol=1e-9)
    end_stance = _k(hs[-1] + 0.06)
    got_hs, got_to = gait_events(fz[:end_stance], t[:end_stance], THRESHOLD)
    np.testing.assert_allclose(got_hs, hs[:-1], atol=1e-9)
    np.testing.assert_allclose(got_to, to[:-1], atol=1e-9)
    # A record starting 0.06 s before a heel strike has no event there.
    start = _k(hs[2] - 0.06) - 1
    got_hs, _ = gait_events(fz[start:], t[start:], THRESHOLD)
    np.testing.assert_allclose(got_hs, hs[3:], atol=1e-9)


def test_swing_contacts_of_one_step_hits_and_a_light_scuff() -> None:
    t, fz, hs, to, hits = walking_fz()
    fz[_k(to[0]) - 1] = 0.03 * BW  # unloading tail at toe off: no contact, not counted
    scuff = _k(to[6] + 0.20) - 1
    fz[scuff : scuff + 3] = 0.02 * BW  # below the threshold, above the floor
    got_hs, got_to = gait_events(fz, t, THRESHOLD)
    sc = swing_contacts(fz, t, got_hs, got_to, BW)
    assert sc["n_swings"] == 8
    assert sc["n_contacts"] == sc["n_swings_with_contact"] == 2
    assert sc["contacts_per_swing"] == pytest.approx(0.25)
    assert sc["peak_bw_median"] == pytest.approx(0.4)
    for c, hit, k in zip(sc["contacts"], hits, (1, 4)):
        assert c["swing"] == k and c["time_s"] == pytest.approx(hit)
        assert c["duration_s"] == pytest.approx(DT)
        assert c["swing_pct"] == pytest.approx(100 * 0.12 / (STRIDE_S - STANCE_S))
    swing_samples = 8 * _k(STRIDE_S - STANCE_S)
    assert sc["force_fraction"] == pytest.approx(5 / swing_samples)


def test_swing_contacts_without_swings() -> None:
    t = np.arange(1, 50) * DT
    sc = swing_contacts(np.full_like(t, BW), t, np.zeros(0), np.zeros(0), BW)
    assert sc["n_swings"] == sc["n_contacts"] == 0
    assert np.isnan(sc["contacts_per_swing"]) and np.isnan(sc["peak_bw_median"])


def test_eval_reports_swing_contacts_of_both_feet(ev: ModuleType) -> None:
    t, fz, _, _, _ = walking_fz()
    grf = {s: np.zeros((len(t), 3)) for s in "rl"}
    grf["r"][:, 2] = fz
    grf["l"][:, 2] = walking_fz(hits_after=())[1]
    rep = SimpleNamespace(t=t, grf=grf, body_mass=BW / ev.G)
    out = ev.swing_contact_summary(rep)
    assert out["r"]["n_contacts"] == 2 and out["l"]["n_contacts"] == 0
    assert out["r"]["peak_bw_median"] == pytest.approx(0.4)


def test_score_headline_swing_contacts_after_skip() -> None:
    spec = importlib.util.spec_from_file_location(
        "score_joint_kinetics", SCRIPTS / "score_joint_kinetics.py"
    )
    jks = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = jks
    spec.loader.exec_module(jks)
    t, fz, _, _, hits = walking_fz()
    r = {"time": t, "body_mass_kg": BW / 9.81}
    for s in "rl":
        r[f"grf_{s}"] = np.zeros((len(t), 3))
        r[f"grf_{s}"][:, 2] = fz
        r[f"heel_strike_{s}"], r[f"toe_off_{s}"] = gait_events(fz, t, THRESHOLD)
    out = jks.swing_contact_record(r, skip_s=3.0)
    assert out["r"]["n_swings"] == 6
    assert [c["time_s"] for c in out["r"]["contacts"]] == pytest.approx(hits[1:])
