# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Long toe flexors (``fhl``, ``fdl``) of the default (calf elastic toe) body: size against anatomy, strength against dynamometry.

* Size. Physiological cross-section over the triceps surae's (soleus and both
  gastrocnemii): MRI in 24 young adults fhl 0.086, fdl 0.038 (Handsfield et al. 2014,
  J Biomech 47:631, Table S1) and cadavers 0.080 / 0.050 (the cadaver values of that
  table). At a common specific tension peak force scales with cross-section, so each
  toe flexor's peak force over the triceps' must lie between the two.
* Strength. Maximal isometric toe-flexion moment about the MTP of 20 young men: lowest
  6.3 +- 2.6 N m (ankle 35 deg plantarflexed, MTP 0 deg), highest 14.2 +- 5.8 N m
  (ankle 0-10 deg dorsiflexed, MTP 45 deg dorsiflexed) (Goldmann & Brueggemann 2012,
  J Anat 221:187, abstract and search excerpts; full text not read); 15 men before
  training 0.21-0.24 N m/kg (Goldmann et al. 2013, J Sports Sci 31:424, abstract).
  The plantar intrinsic muscles, which the model lacks, give about a third of
  electrically evoked toe-flexion torque (35 %, 9 adults; J Exp Biol 2025,
  228:jeb249816) and have about the volume of the extrinsic toe flexors (92.6 vs
  88.6 cm^3, 17 young men; Kusagawa et al. 2022, J Foot Ankle Res 15:22).
"""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import joint_moment_curves as jc
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.toe_flexors import peak_forces
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

TRICEPS = ("soleus", "gasmed", "gaslat")
PCSA_RATIO_BOUNDS = {"fhl": (0.080, 0.086), "fdl": (0.038, 0.050)}
"""Measured cross-section over the triceps surae's: (lower, upper) of the cadaver and
MRI values."""
LOWEST_MOMENT_NM = 6.3 - 2.6
"""One SD below the lowest group-mean toe-flexion moment of the dynamometer grid
(ankle 35 deg plantarflexed, MTP 0 deg); every grid cell's mean is at least 6.3 N m."""
ANKLE_GRID_DEG = (10.0, 0.0, -10.0, -20.0, -35.0)
"""Ankle angles (dorsiflexion positive) of the dynamometer grid, tested at MTP 0 deg,
where passive toe moments vanish."""
PF_TOL = 0.02
"""Tolerance of the calf body's median model / measured plantarflexion peak (as in
``test_fullbody_v2_calf_strength.py``)."""
SIZE_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="the calf variant scales fhl/fdl with the plantarflexor group (x0.44) and "
    "refits only the triceps (x0.56-0.59): fhl/triceps 0.064, fdl/triceps 0.030, "
    "against measured 0.080-0.086 and 0.038-0.050",
)
STRENGTH_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="toe-flexion moment at MTP 0 deg is 1.3-2.5 N m (calf body) and 1.9-3.3 N m "
    "(fix_toe_flexor_strength) across ankle 35 deg plantarflexion to 10 deg "
    "dorsiflexion, against at least 6.3 +- 2.6 N m measured (Goldmann 2012); the "
    "model has no plantar intrinsic toe flexors (about a third of measured toe-flexion "
    "torque), and its fhl/fdl MTP moment arms are 4-6 mm",
)


def _cfg(body: str = "default", **fields: Any) -> FullbodyV2SpecConfig:
    """The default geometry with the ``ref_male_calf_elastic`` calibration the fix
    corrects and without the foot intrinsics (``"default"``), or :meth:`rigid`, with
    *fields*."""
    if body == "rigid":
        return FullbodyV2SpecConfig.rigid(**fields)
    base = {
        "enable_foot_intrinsics": False,
        "strength_calibration": "ref_male_calf_elastic",
    }
    return FullbodyV2SpecConfig(**{**base, **fields})


@functools.cache
def _model(body: str = "default", **fields: Any) -> mujoco.MjModel:
    return em.compile_spec(build_fullbody_v2_spec(_cfg(body, **fields)))


def toe_flexion_moment(
    model: mujoco.MjModel, ankle_deg: float, mtp_dorsiflexion_deg: float
) -> float:
    """Isometric toe-flexion moment [N m] about the right MTP: every muscle with a toe
    plantarflexion arm at full activation, passive forces included, knee at 60 deg."""
    sample = cc.TorqueSample(
        joint="mtp_angle_r",
        angle=-math.radians(mtp_dorsiflexion_deg),
        direction=1,
        posture={
            "ankle_angle_r": math.radians(ankle_deg),
            "knee_angle_r": math.radians(60.0),
        },
    )
    proto = cc.Protocol(samples=(sample,), include_joint_passive=True)
    return float(jc.static_torque(cc.probe_protocol(model, proto))[0])


FIELDS = [
    pytest.param({}, marks=STRENGTH_DEFECT, id="default"),
    pytest.param(
        {"fix_toe_flexor_strength": True},
        marks=STRENGTH_DEFECT,
        id="fix_toe_flexor_strength",
    ),
    pytest.param({"enable_foot_intrinsics": True}, id="enable_foot_intrinsics"),
    pytest.param(
        {"enable_foot_intrinsics": True, "fix_toe_flexor_strength": True},
        id="enable_foot_intrinsics+fix_toe_flexor_strength",
    ),
]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, marks=SIZE_DEFECT, id="default"),
        pytest.param({"fix_toe_flexor_strength": True}, id="fix_toe_flexor_strength"),
    ],
)
@pytest.mark.parametrize("side", ["r", "l"])
def test_toe_flexors_have_their_measured_size_relative_to_the_triceps(
    fields: dict, side: str
) -> None:
    model = _model(**fields)
    force = peak_forces(model)
    triceps = sum(force[model.actuator(f"{t}_{side}").id] for t in TRICEPS)
    for muscle, (lo, hi) in PCSA_RATIO_BOUNDS.items():
        ratio = force[model.actuator(f"{muscle}_{side}").id] / triceps
        print(f"{muscle}_{side}: {ratio:.4f} of the triceps (measured {lo}-{hi})")
        assert lo <= ratio <= hi, muscle


@pytest.mark.parametrize("fields", FIELDS)
def test_toe_flexion_strength_matches_dynamometry(fields: dict) -> None:
    moments = [toe_flexion_moment(_model(**fields), a, 0.0) for a in ANKLE_GRID_DEG]
    print(dict(zip(ANKLE_GRID_DEG, np.round(moments, 2))))
    assert min(moments) >= LOWEST_MOMENT_NM


@pytest.mark.parametrize("body", ["default", "rigid"])
def test_fix_changes_only_the_toe_flexor_peak_forces(body: str) -> None:
    base, fixed = _model(body), _model(body, fix_toe_flexor_strength=True)
    names = [base.actuator(i).name for i in range(base.nu)]
    toe = np.array([n[:-2] in ("fhl", "fdl") for n in names])
    assert toe.sum() == 4
    # peak force: elastic gainprm[0], native gainprm[2] (and biasprm[2])
    elastic = em.elastic_actuator_mask(base)[toe]
    assert elastic.all() == (body == "default") and elastic.all() == elastic.any()
    other = np.delete(np.arange(base.actuator_gainprm.shape[1]), 0 if elastic[0] else 2)
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm"):
        a, b = getattr(base, field), getattr(fixed, field)
        np.testing.assert_array_equal(a[~toe], b[~toe], err_msg=field)
        cols = slice(None) if field == "actuator_dynprm" else other
        np.testing.assert_array_equal(a[toe][:, cols], b[toe][:, cols], err_msg=field)
    if body == "default":
        # the calf calibration scales them below their measured size (SIZE_DEFECT);
        # on rigid() fhl is already 0.0845 of the triceps and the fix lowers it to 0.0828
        assert np.all(peak_forces(fixed)[toe] > peak_forces(base)[toe])
    np.testing.assert_allclose(base.body_mass, fixed.body_mass)


def _calf_fit() -> Any:
    scripts = Path(__file__).resolve().parents[2] / "scripts" / "fullbody_v2"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "calf_strength_fit", scripts / "calf_strength_fit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.biomech_refs("joint_strength")
def test_fix_keeps_the_measured_plantarflexion_strength() -> None:
    """With the stronger toe flexors the calf body's median model / measured
    plantarflexion peak stays 1 within :data:`PF_TOL` at both knee angles."""
    fit = _calf_fit()
    curves = fit.prepare(_model(fix_toe_flexor_strength=True), fit.measured_curves())
    got = fit.summary(curves, [fit.contributions(c) for c in curves], (1.0, 1.0))
    print({k: round(v["ratio_median"], 4) for k, v in got.items()})
    for cls in fit.CLASSES:
        assert got[cls]["ratio_median"] == pytest.approx(1.0, abs=PF_TOL), cls
