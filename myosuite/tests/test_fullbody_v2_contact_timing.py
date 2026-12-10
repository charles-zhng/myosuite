# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Weight-transfer timing of trained myofullbody_v2 policies against the tracked subject's force plates.

Each rollout is scored on the gait cycles of the clip it tracked (the subject's right heel
strikes from the belt force, mapped through the reference time each state was compared
with), so the model and the subject are timed against the same motion. The expected values
are the subject's own strides over the clip's frames (Camargo et al. 2021).

* ``test_contact_timing_of_a_square_wave_gait``: the measure on synthetic forces.
* ``test_subject_timing_is_typical``: AB06 at 1.25 m/s puts the left foot down at about 50 %
  of the right cycle with about 12 % terminal double support, as healthy adults do.
* ``test_policy_contact_timing``: rollouts named by ``$MYOSUITE_FULLBODY_V2_ROLLOUTS``; the
  leading foot's heel strike (median over cycles) must fall within the subject's strides
  widened by :data:`TOLERANCE_PCT`, its first load after toe-off must not come earlier
  than that, and terminal double support must fall within the subject's strides widened
  by twice the tolerance.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from myosuite.biomechanics.contact_timing import ContactTiming, contact_timing

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CLIP = "AB06_treadmill_speed125.npz"
TOLERANCE_PCT = 1.0
"""Half a 50 Hz control step of a 1.1 s gait cycle (rollouts are sampled at the control rate,
so a policy's event time is known to +-10 ms); double support, a difference of two events,
gets twice this."""
SKIP_S = 1.0
needs_refs = pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021")


def _script(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_contact_timing_of_a_square_wave_gait() -> None:
    dt, period = 0.002, 1.0
    t = np.arange(0.0, 5.0, dt)
    phase = (t % period) / period
    right = np.where(phase < 0.62, 600.0, 0.0)
    left = np.where((phase >= 0.5) | (phase < 0.12), 600.0, 0.0)
    left[(phase >= 0.30) & (phase < 0.31)] = 100.0  # a swing scuff
    out = contact_timing(right, left, t, 700.0).median()
    assert out["lead_heel_strike"] == pytest.approx(50.0, abs=0.3)
    assert out["lead_force_onset"] == pytest.approx(30.0, abs=0.3)
    assert out["trail_toe_off"] == pytest.approx(62.0, abs=0.3)
    assert out["double_support"] == pytest.approx(12.0, abs=0.5)


def measured_timing(clip: str | Path) -> ContactTiming:
    """The tracked subject's timing over the frames of a Camargo treadmill clip."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    with np.load(clip, allow_pickle=False) as z:
        meta = json.loads(str(z["refit_meta"]))
    if not meta.get("belt_speed_mps"):
        pytest.skip(f"{Path(clip).name}: not a treadmill clip")
    root = camargo2021.dataset_root(biomech_refs_root())
    trial = root / meta["subject"] / "treadmill" / meta["trial"]
    window = (meta["header_time_frame0_s"], meta["header_time_end_s"])
    return camargo2021.belt_contact_timing(trial, meta["subject"], window)


@needs_refs
def test_subject_timing_is_typical() -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path

    clip = next(iter(sorted(biomech_refs_path("clips/camargo2021").glob(f"*/{CLIP}"))))
    out = measured_timing(clip).median()
    print(f"AB06 1.25 m/s: {out}")
    assert 48.0 <= out["lead_heel_strike"] <= 52.0
    assert out["lead_force_onset"] == pytest.approx(out["lead_heel_strike"], abs=0.5)
    assert 10.0 <= out["double_support"] <= 14.0


def policy_timing(r: dict) -> ContactTiming:
    """A rollout's timing on the gait cycles of the clip it tracked (after :data:`SKIP_S`)."""
    cycles = _script("score_joint_kinetics").clip_cycles(r)
    cycles = cycles[cycles[:, 0] >= SKIP_S]
    weight = float(r["body_mass_kg"]) * 9.81
    return contact_timing(
        r["grf_r"][:, 2], r["grf_l"][:, 2], r["time"], weight, cycles=cycles
    )


def _rollouts() -> list[str]:
    root = os.environ.get("MYOSUITE_FULLBODY_V2_ROLLOUTS")
    return sorted(str(p) for p in Path(root).glob("*.npz")) if root else []


@needs_refs
@pytest.mark.skipif(not _rollouts(), reason="set MYOSUITE_FULLBODY_V2_ROLLOUTS")
@pytest.mark.xfail(strict=True, reason="trained policies load the leading foot early")
@pytest.mark.parametrize("path", _rollouts() or ["none"])
def test_policy_contact_timing(path: str) -> None:
    from myosuite.biomechanics.rollout_record import load_rollout

    r = load_rollout(path)
    got = policy_timing(r).median()
    subject = measured_timing(str(r["clip"]))
    lo = {k: float(np.nanmin(v)) for k, v in subject.values.items()}
    hi = {k: float(np.nanmax(v)) for k, v in subject.values.items()}
    print(f"{Path(path).name}: {got}; subject {subject.median()}")
    tol = TOLERANCE_PCT
    hs = got["lead_heel_strike"]
    assert lo["lead_heel_strike"] - tol <= hs <= hi["lead_heel_strike"] + tol, (
        "heel strike"
    )
    assert got["lead_force_onset"] >= lo["lead_force_onset"] - tol, "force onset"
    ds = got["double_support"]
    assert lo["double_support"] - 2 * tol <= ds <= hi["double_support"] + 2 * tol, (
        "double support"
    )
