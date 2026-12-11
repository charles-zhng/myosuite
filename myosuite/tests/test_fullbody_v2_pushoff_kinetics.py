# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Push-off lever of trained myofullbody_v2 policies against a valid measured target.

Each cycle's push-off is split into ankle moment, ankle velocity and their overlap
(``A2 = M_pk * w_pk * eta``); the lever is the moment per unit vertical ground force at
peak push-off (``-M / F_z``, the centre-of-pressure lever plus the fore-aft force term).
Model values come from rollouts named by ``$MYOSUITE_FULLBODY_V2_ROLLOUTS`` (a directory
of ``scripts/eval_fullbody_v2_biomech.py --save-rollout`` files), each cycle starting at
the model's own right heel strike.

The measured lever is Camargo et al. 2021 AB07 (treadmill 1.25 m/s), whose CoP stays on
the foot, from the belt force alone: the force at its CoP about the ankle axis of the
subject's scaled model posed by the IK (foot inertia ignored). The published ID is not
used: AB07's is reproduced only with AB06's model, and AB06's CoP lies ahead of the foot
for most of stance (``test_camargo_reference_validity.py``), which inflates its lever
from about 0.15 to 0.19-0.20 m. The feet are of similar size (heel to MTP: model 0.189 m,
AB07's posed model 0.193 m).

The target is a single subject (AB07), not a population: no installed population set
has a CoP to compute a lever from. Against AB07 (0.148-0.161 m per stride) the calf and
wide rollouts reach it (0.155-0.158 m); the elastic and elastic+contact ones fall 1-7 mm
short (0.141-0.147 m) and are strict expected failures (:data:`SHORT_LEVER`).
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
SUBJECT, TRIAL = "AB07", "treadmill/treadmill_08_01_speed125"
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


SHORT_LEVER = pytest.mark.xfail(
    strict=True,
    reason=(
        "elastic and elastic+contact rollouts (3 seeds each): lever at peak push-off "
        "0.141-0.147 m against AB07's 0.148-0.161 m per stride (single subject)"
    ),
)
"""Rollouts measured below AB07's shortest stride (``myofullbody_v2_elastic_*``)."""


def _rollout_params() -> list[Any]:
    paths = _rollouts()
    if not paths:
        return ["none"]
    return [pytest.param(p, marks=SHORT_LEVER) if Path(p).name.startswith("myofullbody_v2_elastic_") else p
            for p in paths]  # fmt: skip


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
def subject_strides(subject: str = SUBJECT, cop_back_m: float = 0.0) -> dict[str, Any]:
    """A Camargo subject's right-leg push-off measures per stride, from the belt force alone.

    Args:
        subject: Subject id.
        cop_back_m: Move the belt CoP this far backward (lab +z, against walking) [m].
    """
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021 as cm

    root = cm.dataset_root(biomech_refs_root())
    trial = root / subject / TRIAL
    (osim,) = sorted((root / subject / "osimxml").glob("*.osim"))
    mass = cm.subject_mass(root, subject)
    ik, fp = cm.read_table(trial / "ik_data.csv"), cm.read_table(trial / "fp_data.csv")
    gc = cm.read_table(trial / "gcRight_data.csv")
    t, tf = ik["Header"], fp["Header"]
    q = {k: jk.lowpass(v, cm.RATE_HZ, 6.0) for k, v in cm.ik_coordinates(ik).items()}
    eps = 1e-6
    p0, r0 = cm.opensim_body_poses(osim, q)["calcn_r"]
    p1, r1 = cm.opensim_body_poses(
        osim, {**q, "ankle_angle_r": q["ankle_angle_r"] + eps}
    )["calcn_r"]
    dp = (p1 - p0) / eps
    rel = r1 @ r0.transpose(0, 2, 1)
    dth = 0.5 * np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0],
                          rel[:, 1, 0] - rel[:, 0, 1]], 1) / eps  # fmt: skip
    force = np.stack([fp[f"Treadmill_R_v{a}"] for a in "xyz"], 1)
    cop = np.stack([fp[f"Treadmill_R_p{a}"] for a in "xyz"], 1) + [0.0, 0.0, cop_back_m]

    def on_ik(x):
        return np.stack([np.interp(t, tf, c) for c in jk.lowpass(x, 1000.0, 6.0).T], 1)  # noqa: E731

    f, mo = on_ik(force), on_ik(np.cross(cop, force))
    moment = (
        -(
            np.einsum("ti,ti->t", dp, f)
            + np.einsum("ti,ti->t", dth, mo - np.cross(p0, f))
        )
        / mass
    )
    velocity = np.gradient(q["ankle_angle_r"], t)
    hs = cm.heel_strikes(gc["HeelStrike"], gc["Header"])
    cyc = np.stack([hs[:-1], hs[1:]], 1)
    dur = np.diff(cyc, axis=1)[:, 0]
    cyc = cyc[(dur > 0.6) & (dur < 2.0)][3:]
    curves = {k: jk.cycle_average(v, t, cyc)[0]
              for k, v in (("M", moment), ("w", velocity), ("P", moment * velocity), ("fz", f[:, 1] / (mass * G)))}  # fmt: skip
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
@pytest.mark.parametrize("path", _rollout_params())
def test_policy_pushoff_lever_reaches_measured(path: str) -> None:
    lever = float(np.nanmean(rollout_cycles(path)["lever"]))
    measured = subject_strides()["lever"]
    print(
        f"{Path(path).name}: lever {lever:.3f} m, {SUBJECT} {measured.min():.3f}-{measured.max():.3f} m"
    )
    assert lever >= measured.min()


@pytest.mark.biomech_refs(
    f"gait/camargo2021/AB06/{TRIAL}", f"gait/camargo2021/AB07/{TRIAL}"
)
def test_ab06_lever_is_a_cop_artefact() -> None:
    """Data-quality check: AB06's lever at peak push-off exceeds AB07's by over 3 cm, and
    moving AB06's belt CoP 5 cm backward (its loading-phase offset from AB07's normalised CoP
    path) brings it inside AB07's stride range."""
    ab06, ab07 = subject_strides("AB06")["lever"], subject_strides("AB07")["lever"]
    moved = subject_strides("AB06", 0.05)["lever"]
    print(
        f"lever AB06 {ab06.mean():.3f}, moved {moved.mean():.3f}, AB07 {ab07.min():.3f}-{ab07.max():.3f} m"
    )
    assert ab06.mean() - ab07.mean() > 0.03
    assert ab07.min() <= moved.mean() <= ab07.max()
