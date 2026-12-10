# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Calf strength variant (soleus and gastrocnemius refitted to plantarflexion strength across knee angle), and
the triceps fibre-length floor of the calibrated bodies."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "fullbody_v2"
NAME, PARENT = "ref_male_calf_elastic", "ref_male_wide_elastic"
TRICEPS = ("soleus", "gasmed", "gaslat")
SILDER = "passive/silder2007_digitized_passive_moments_uhlrich2022.csv"
SILDER_RMS_BOUND = 2.5
"""Median over Silder et al. 2007's ankle curves of the per-curve RMS passive-moment error [N m] (the wide
elastic body it refits: 2.7)."""
FIBRE_FLOOR = 0.5
"""Shortest physically possible triceps fibre [optimal lengths].

Kawakami, Ichinose & Fukunaga 1998 (J Appl Physiol 85:398) report relaxed fascicles of
32 / 41 / 30 mm (medial gastrocnemius / lateral / soleus) at knee 90 deg and ankle
30 deg plantarflexion, against 59 / 65 / 43 mm at knee 0 deg and ankle 15 deg
dorsiflexion (0.54 / 0.63 / 0.70); these numbers are from the abstract, the full text
was not read. Arampatzis et al. 2006 (J Biomech 39:1891) measured 29-31 mm for the
medial gastrocnemius in maximal contractions with the knee flexed. Active force
vanishes near 0.44 optimal lengths."""
FLOOR_JOINTS = ("ankle_angle_r", "knee_angle_r", "subtalar_angle_r")
FLOOR_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="measured triceps fascicles stay at 0.54-0.70 of their long-end length "
    "(Kawakami 1998) and 29-31 mm in maximal contractions (Arampatzis 2006); the rigid "
    "calibrated and wide bodies' gastrocnemii reach 0.21 / 0.12 optimal lengths (lateral "
    "0.17 / 0.09, soleus 0.36 / 0.28) and the elastic bodies' gastrocnemii sit at the "
    "0.25 clamp where their tendons go slack (knee >= 64 deg, ankle -40 deg)",
)


def _fit_script() -> Any:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "calf_strength_fit", SCRIPTS / "calf_strength_fit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _model(name: str) -> mujoco.MjModel:
    return em.compile_spec(build_fullbody_v2_spec(sv.strength_variant(name)))


def _curves(name: str) -> tuple[Any, list, list]:
    fit = _fit_script()
    curves = fit.prepare(_model(name), fit.measured_curves())
    return fit, curves, [fit.contributions(c) for c in curves]


def test_calf_variant_differs_from_its_parent_only_in_triceps_strength() -> None:
    ours, base = sv.strength_variant(NAME), sv.strength_variant(PARENT)
    names = [a.name for a in build_fullbody_v2_spec(ours).actuators]
    calf = np.array([n[:-2] in TRICEPS for n in names])
    assert calf.sum() == 6
    k, k0 = np.asarray(ours.strength_factors), np.asarray(base.strength_factors)
    np.testing.assert_array_equal(k[~calf], k0[~calf])
    rec = sv.load_strength_variants()["variants"][NAME]
    for i in np.flatnonzero(calf):
        assert k[i] == pytest.approx(rec["muscle_multipliers"][names[i][:-2]])
    for field in (
        "tendon_slack_shifts",
        "max_velocity_factors",
        "passive_strain_shifts",
        "elastic_tendon_strain",
    ):
        assert getattr(ours, field) == getattr(base, field), field


def test_calf_record_is_within_its_fit_bounds() -> None:
    fit = _fit_script()
    rec = sv.load_strength_variants()["variants"][NAME]["calf_fit"]
    lo, hi = fit.K_BOUNDS
    for k in rec["k_relative_to_parent"].values():
        assert lo < k < hi
    assert rec["parent"] == PARENT


@pytest.mark.biomech_refs("joint_strength")
def test_calf_body_has_the_measured_plantarflexion_strength_at_both_knee_angles() -> (
    None
):
    """The built body's median model / measured plantarflexion peak is 1 for knee-extended and knee-flexed
    curves of young men, and it reproduces the record's fit."""
    fit, curves, parts = _curves(NAME)
    got = fit.summary(curves, parts, (1.0, 1.0))
    print({k: round(v["ratio_median"], 3) for k, v in got.items()})
    for cls in fit.CLASSES:
        assert got[cls]["ratio_median"] == pytest.approx(1.0, abs=0.02), cls
    rec = sv.load_strength_variants()["variants"][NAME]["calf_fit"]
    for cls, want in rec["model_over_measured"].items():
        assert got[cls]["ratio_median"] == pytest.approx(want["ratio_median"], abs=1e-3)


@pytest.mark.biomech_refs("joint_strength")
def test_calf_body_loses_strength_with_knee_flexion_as_measured_within_studies() -> (
    None
):
    """Within each study that tested the same subjects at several knee angles, the peak at a flexed knee over
    the peak with the knee extended matches the measured ratio within 0.06 (the fit only sees medians across
    studies)."""
    fit, curves, parts = _curves(NAME)
    by: dict[str, dict[float, tuple[float, float]]] = {}
    for c, p in zip(curves, parts):
        m = fit.model_curve(p, (1.0, 1.0))
        by.setdefault(c.study, {})[c.knee] = (m.max(), c.torque.max())
    checked = 0
    for study, peaks in by.items():
        if 0.0 not in peaks or max(peaks) < fit.KNEE_FLEXED:
            continue
        m0, d0 = peaks[0.0]
        for knee, (m, d) in peaks.items():
            if knee >= fit.KNEE_FLEXED:
                print(
                    f"{study} knee {knee:g}: model {m / m0:.2f}, measured {d / d0:.2f}"
                )
                assert m / m0 == pytest.approx(d / d0, abs=0.06), (study, knee)
                checked += 1
    assert checked >= 3


@pytest.mark.biomech_refs(SILDER)
def test_calf_body_passive_ankle_moment_matches_silder() -> None:
    """Median over Silder et al. 2007's ankle curves of the per-curve RMS error of the passive ankle moment is
    within :data:`SILDER_RMS_BOUND`."""
    from myosuite.biomechanics import joint_moment_curves as jc
    from myosuite.biomechanics import joint_moment_refs as jr

    model = _model(NAME)
    curves: dict[str, list] = {}
    for p in jr.silder2007_points():
        if p.joint == "ankle_angle":
            curves.setdefault(p.curve, []).append(p)
    rms = []
    for ps in curves.values():
        c = jc.Condition.make("passive", "ankle_angle", ps[0].posture_deg)
        t = jc.condition_torque(model, c, [p.angle_deg for p in ps])
        d = np.array([p.scaled() for p in ps])
        rms.append(float(np.sqrt(np.mean((t - d) ** 2))))
    print(f"{len(rms)} curves, median RMS {np.median(rms):.2f} N m")
    assert np.median(rms) <= SILDER_RMS_BOUND


def _shortest_fibres(model: mujoco.MjModel) -> dict[str, float]:
    """Shortest normalised fibre length of the right triceps over the ankle, knee and subtalar range.

    Rigid muscles take the geometric fibre length; elastic ones the static equilibrium (at
    the model's minimum fibre length when the tendon is slack), relaxed and fully active.
    """
    from myosuite.physics.joint_coupling import (
        JointCouplings,
        project_joint_couplings,
    )

    data = mujoco.MjData(model)
    couplings = JointCouplings.from_model(model)
    ids = [model.actuator(f"{n}_r").id for n in TRICEPS]
    adr = [model.jnt_qposadr[model.joint(j).id] for j in FLOOR_JOINTS]
    axes = [
        np.linspace(*model.jnt_range[model.joint(j).id], n)
        for j, n in zip(FLOOR_JOINTS, (29, 29, 5))
    ]
    shortest = np.full(len(ids), np.inf)
    for pose in np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3):
        q = model.qpos0.copy()
        q[adr] = pose
        project_joint_couplings(couplings, q)
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        shortest = np.minimum(shortest, data.actuator_length[ids])
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for name, i, lmt in zip(TRICEPS, ids, shortest):
        if elastic[i]:
            p = em.ElasticMuscleParams.from_model(model, [i])
            out[name] = min(
                float(em.isometric_state(p, np.array([lmt]), a).fiber_length[0])
                for a in (0.0, 1.0)
            )
        else:
            lr, gp = model.actuator_lengthrange[i], model.actuator_gainprm[i]
            out[name] = float(gp[0] + (lmt - lr[0]) * (gp[1] - gp[0]) / (lr[1] - lr[0]))
    return out


@FLOOR_DEFECT
@pytest.mark.parametrize(
    "name",
    [
        "ref_male_rigid",
        "ref_male_wide_rigid",
        "ref_male_elastic",
        "ref_male_wide_elastic",
        NAME,
    ],
)
def test_triceps_fibres_stay_above_the_measured_floor(name: str) -> None:
    """No soleus or gastrocnemius fibre goes below :data:`FIBRE_FLOOR` anywhere in the ankle, knee and subtalar
    range, relaxed or fully active."""
    shortest = _shortest_fibres(_model(name))
    print(name, {k: round(v, 3) for k, v in shortest.items()})
    for muscle, length in shortest.items():
        assert length >= FIBRE_FLOOR, muscle
