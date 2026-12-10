# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Why trained myofullbody_v2 policies push off at half of AB06's ankle power.

Each cycle's push-off is split into ankle moment, ankle velocity and their overlap
(``A2 = M_pk * w_pk * eta``). Measured values come from Camargo et al. 2021, subject
AB06, treadmill 1.25 m/s; model values from rollouts named by
``$MYOSUITE_FULLBODY_V2_ROLLOUTS`` (a directory of ``scripts/eval_fullbody_v2_biomech.py
--save-rollout`` files). Each rollout cycle starts at the model's own right heel strike.

* ``test_policy_pushoff_lever_reaches_measured``: the moment per unit vertical ground
  force at peak push-off (``-M / F_z``, the centre-of-pressure lever plus the
  fore-aft force term) reaches AB06's shortest stride.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SUBJECT, TRIAL = "AB06", "treadmill/treadmill_08_01_speed125"
G = 9.81
A2_WINDOW = (40, 71)
needs_refs = pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021")


def _script(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rollouts() -> list[str]:
    root = os.environ.get("MYOSUITE_FULLBODY_V2_ROLLOUTS")
    return sorted(str(p) for p in Path(root).glob("*.npz")) if root else []


def pushoff_measures(
    moment: np.ndarray, velocity: np.ndarray, power: np.ndarray, fz: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-cycle push-off measures from ``(K, 101)`` cycle curves.

    Args:
        moment: Ankle moment [N m/kg], plantarflexion negative.
        velocity: Ankle angular velocity [rad/s], plantarflexion negative.
        power: Ankle power [W/kg] (per-cycle product of moment and velocity).
        fz: Vertical ground force on the foot [body weights].

    Returns:
        ``a2`` peak power in 40-70 %, ``eta`` = a2 / (peak moment * peak velocity),
        ``lever`` = -moment / (fz * g) at the a2 instant [m].
    """
    i = A2_WINDOW[0] + np.nanargmax(power[:, slice(*A2_WINDOW)], 1)
    k = np.arange(len(power))
    a2 = power[k, i]
    m_pk = np.nanmin(moment[:, 20:66], 1)
    w_pk = np.nanmin(velocity[:, slice(*A2_WINDOW)], 1)
    return {
        "a2": a2,
        "eta": a2 / (m_pk * w_pk),
        "lever": -moment[k, i] / (fz[k, i] * G),
    }


@functools.cache
def subject_strides() -> dict[str, Any]:
    """AB06's right-leg push-off measures per stride."""
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    root = camargo2021.dataset_root(biomech_refs_root())
    trial = root / SUBJECT / TRIAL
    mass = camargo2021.subject_mass(root, SUBJECT)
    ik = camargo2021.read_table(trial / "ik_data.csv")
    idd = camargo2021.read_table(trial / "id_data.csv")
    fp = camargo2021.read_table(trial / "fp_data.csv")
    gc = camargo2021.read_table(trial / "gcRight_data.csv")
    hs = camargo2021.heel_strikes(gc["HeelStrike"], gc["Header"])
    cyc = np.stack([hs[:-1], hs[1:]], 1)
    dur = np.diff(cyc, axis=1)[:, 0]
    cyc = cyc[(dur > 0.6) & (dur < 2.0)][3:]
    t = ik["Header"]
    moment = jk.lowpass(idd["ankle_angle_r_moment"], 200.0, 6.0) / mass
    angle = jk.lowpass(np.radians(ik["ankle_angle_r"]), 200.0, 6.0)
    velocity = np.gradient(angle, t)
    fz = jk.lowpass(fp["Treadmill_R_vy"], 1000.0, 6.0) / (mass * G)
    curves = {
        "M": jk.cycle_average(moment, t, cyc)[0],
        "w": jk.cycle_average(velocity, t, cyc)[0],
        "P": jk.cycle_average(moment * velocity, t, cyc)[0],
        "fz": jk.cycle_average(fz, fp["Header"], cyc)[0],
    }
    return pushoff_measures(curves["M"], curves["w"], curves["P"], curves["fz"])


@functools.cache
def rollout_cycles(path: str) -> dict[str, Any]:
    """Per-cycle push-off measures of a rollout."""
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.biomechanics.rollout_record import load_rollout

    sjk = _script("score_joint_kinetics")
    r = load_rollout(path)
    _, couplings = sjk.model_for(r)
    t, mass = np.asarray(r["time"]), float(r["body_mass_kg"])
    cyc = np.asarray(r["gait_cycles_r"], float).reshape(-1, 2)
    cyc = cyc[cyc[:, 0] >= 1.0]
    rate = 1.0 / float(r["ctrl_dt"])
    s = jk.coordinate_series(r, "ankle_angle_r", couplings, None, True)
    moment = jk.lowpass(s.moments["net"], rate, 6.0) / mass
    velocity = jk.lowpass(s.velocity, rate, 6.0)
    fz = np.asarray(r["grf_r"])[:, 2] / (mass * G)
    curves = {
        k: jk.cycle_average(v, t, cyc)[0]
        for k, v in (
            ("M", moment),
            ("w", velocity),
            ("P", moment * velocity),
            ("fz", fz),
        )
    }
    return pushoff_measures(curves["M"], curves["w"], curves["P"], curves["fz"])


@needs_refs
@pytest.mark.skipif(not _rollouts(), reason="set MYOSUITE_FULLBODY_V2_ROLLOUTS")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "moment per unit vertical force at peak push-off is 0.141-0.158 m on all 12 "
        "trained rollouts (calf, wide, elastic, elastic+contact; 3 seeds each) against "
        "AB06's 0.184-0.195 m: the centre of pressure stays about 4 cm closer to the "
        "ankle, so the peak plantarflexor moment is 1.39-1.52 instead of 1.90 N m/kg. "
        "Forward simulation with every right plantarflexor free (incl. toe flexors) "
        "keeps it at 0.134-0.147 m at the moment peak and the moment at <= 1.77 N m/kg. "
        "AB06's treadmill CoP lies ahead of its IK-posed toe marker from about 35 % of "
        "stance (AB07's does not), so part of AB06's lever is likely CoP registration"
    ),
)
@pytest.mark.parametrize("path", _rollouts() or ["none"])
def test_policy_pushoff_lever_reaches_measured(path: str) -> None:
    lever = float(np.nanmean(rollout_cycles(path)["lever"]))
    measured = subject_strides()["lever"]
    print(
        f"{Path(path).name}: lever {lever:.3f} m, AB06 {measured.min():.3f}-{measured.max():.3f} m"
    )
    assert lever >= measured.min()
