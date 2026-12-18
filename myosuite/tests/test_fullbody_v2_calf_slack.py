# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Where the relaxed triceps surae of myofullbody_v2 starts to bear passive force.

In-vivo slack angles (ankle angle, plantarflexion negative; mean +/- SD):

* Wang et al. 2021 (Biomed Res Int 2021:8899699, Table 1; 10 adults, prone, knee
  flexed 20 deg; force from passive ankle torque, onset of its sustained rise): medial
  gastrocnemius -10.96 +/- 3.48, soleus -8.50 +/- 4.03.
* Shear-wave elastography, knee extended, onset of the rise of the shear modulus:
  Hirata et al. 2015 (J Biomech 48:1210, abstract; 9 adults) medial gastrocnemius
  -20.7 +/- 6.7, lateral -14.9 +/- 6.7, soleus +2.0 +/- 4.8; Miyamoto et al. 2018
  (Sci Rep 8:8274, Table 1; 20 men) -22.1 +/- 7.4, -21.0 +/- 8.2, -6.1 +/- 12.3.
* Hoang et al. 2007 (J Exp Biol 210:4159, Table 2; 6 adults, knee 0-100 deg): slack
  length 42.3 +/- 1.5 cm against a shortest in-vivo length of 40.1 +/- 1.8 cm and a
  longest of 49.1 +/- 2.2 cm, so the unit is slack over its shortest quarter.

Onset in the model: the relaxed (activation 0) static-equilibrium tension reaches
:data:`ONSET_FRACTION` of the peak isometric force. ``fix_calf_slack``
(:mod:`~myosuite.core.fullbody_v2.calf_slack`) re-solves the medial gastrocnemius'
tendon slack from Wang's slack angle; the default keeps that check as a strict xfail.
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

ONSET_FRACTION = 0.01
BODIES = ("default", "default+calf_slack")
WANG_KNEE_DEG = 20.0
WANG_SLACK_DEG = {"gasmed_r": (-10.96, 3.48), "soleus_r": (-8.50, 4.03)}
EXTENDED_SLACK_DEG = {
    "gasmed_r": ((-20.7, 6.7), (-22.1, 7.4)),
    "gaslat_r": ((-14.9, 6.7), (-21.0, 8.2)),
    "soleus_r": ((2.0, 4.8), (-6.1, 12.3)),
}
"""Knee-extended slack angles [deg], (Hirata 2015, Miyamoto 2018 men) mean and SD."""
HOANG_CM = {"slack": (42.3, 1.5), "shortest": 40.1, "longest": 49.1}
HOANG_RANGE = {"knee_angle": (0.0, 100.0), "ankle_angle": (-40.0, 20.0)}
"""Hoang's knee range; the ankle is the model's dynamometer sweep (Hoang give none)."""
WANG_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="the relaxed medial gastrocnemius starts to bear force (1 % of its peak) at "
    "-1.3 deg with the knee at 20 deg, against -11.0 +- 3.5 deg (Wang 2021); fixed by "
    "fix_calf_slack",
)
HOANG_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="the relaxed medial gastrocnemius is slack over 74 % of its length range "
    "against 24 % (Hoang 2007); not fixed: a slack length a quarter up the range puts "
    "the knee-extended slack angle beyond -60 deg, against -20.7 and -22.1 deg by "
    "elastography (Hirata 2015, Miyamoto 2018)",
)


def _config(body: str) -> FullbodyV2SpecConfig:
    return dataclasses.replace(
        FullbodyV2SpecConfig(), **({"fix_calf_slack": True} if "+" in body else {})
    )


@functools.cache
def _model(body: str) -> mujoco.MjModel:
    return compile_spec(build_fullbody_v2_spec(_config(body)))


def _relaxed(
    body: str, muscle: str, knee_deg: float, ankle_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """MTU length [m], relaxed tension [N] along an ankle sweep, and the peak force."""
    from myosuite.biomechanics import joint_moment_curves as jc
    from myosuite.physics import elastic_muscle as em

    c = jc.Condition.make("passive", "ankle_angle", {"knee_angle": knee_deg})
    g = jc.geometry(_model(body), c, ankle_deg)
    i = g.names.index(muscle)
    p = em.ElasticMuscleParams.from_prm(g.dynprm[[i]], g.gainprm[[i]], g.biasprm[[i]])
    lmt = g.length[:, i]
    tension = np.array(
        [em.isometric_state(p, lmt[[k]], 0.0).tension[0] for k in range(len(lmt))]
    )
    return lmt, tension, float(p.f_max[0])


def _onset(body: str, muscle: str, knee_deg: float) -> float:
    ankle = np.arange(-50.0, 35.01, 0.25)
    _, tension, fmax = _relaxed(body, muscle, knee_deg, ankle)
    return float(ankle[np.flatnonzero(tension > ONSET_FRACTION * fmax)[0]])


@pytest.mark.parametrize(
    "body", [pytest.param("default", marks=WANG_DEFECT), "default+calf_slack"]
)
def test_gastrocnemius_slack_angle_at_twenty_degrees_knee_flexion(body: str) -> None:
    """Wang et al. 2021: passive force onset within 2 SD of -10.96 deg."""
    onset = _onset(body, "gasmed_r", WANG_KNEE_DEG)
    mean, sd = WANG_SLACK_DEG["gasmed_r"]
    print(f"{body}: model onset {onset:.2f} deg; Wang {mean} +- {sd}")
    assert abs(onset - mean) <= 2 * sd


@pytest.mark.parametrize("body", BODIES)
def test_soleus_slack_angle_at_twenty_degrees_knee_flexion(body: str) -> None:
    """Wang et al. 2021: soleus onset within 2 SD of -8.50 deg."""
    onset = _onset(body, "soleus_r", WANG_KNEE_DEG)
    mean, sd = WANG_SLACK_DEG["soleus_r"]
    print(f"{body}: model onset {onset:.2f} deg; Wang {mean} +- {sd}")
    assert abs(onset - mean) <= 2 * sd


@pytest.mark.parametrize("muscle", sorted(EXTENDED_SLACK_DEG))
@pytest.mark.parametrize("body", BODIES)
def test_slack_angle_with_the_knee_extended(body: str, muscle: str) -> None:
    """Hirata 2015 and Miyamoto 2018 (elastography): onset within 2 SD of both means."""
    onset = _onset(body, muscle, 0.0)
    refs = EXTENDED_SLACK_DEG[muscle]
    print(f"{body} {muscle}: model onset {onset:.2f} deg; {refs}")
    for mean, sd in refs:
        assert abs(onset - mean) <= 2 * sd, (onset, mean, sd)


@HOANG_DEFECT
@pytest.mark.parametrize("body", BODIES)
def test_gastrocnemius_is_slack_over_its_shortest_quarter(body: str) -> None:
    """Hoang et al. 2007: slack length within 2 SD of a quarter of the length range."""
    ankle = np.arange(
        HOANG_RANGE["ankle_angle"][0], HOANG_RANGE["ankle_angle"][1] + 0.01, 1.0
    )
    lengths, onsets = [], []
    for knee in np.arange(
        HOANG_RANGE["knee_angle"][0], HOANG_RANGE["knee_angle"][1] + 0.01, 10.0
    ):
        lmt, tension, fmax = _relaxed(body, "gasmed_r", float(knee), ankle)
        lengths.append(lmt)
        taut = tension > ONSET_FRACTION * fmax
        if taut.any() and not taut.all():
            onsets.append(float(lmt[np.flatnonzero(taut)[0]]))
    lengths = np.concatenate(lengths)
    slack = float(np.median(onsets))
    fraction = (slack - lengths.min()) / np.ptp(lengths)
    mean, sd = HOANG_CM["slack"]
    span = HOANG_CM["longest"] - HOANG_CM["shortest"]
    measured = (mean - HOANG_CM["shortest"]) / span
    print(
        f"{body}: model slack at {fraction:.2f} of its range ({1e3 * slack:.0f} mm); "
        f"Hoang {measured:.2f}"
    )
    assert fraction <= measured + 2 * sd / span


def test_option_off_by_default() -> None:
    assert not FullbodyV2SpecConfig().fix_calf_slack
    assert not FullbodyV2SpecConfig.rigid().fix_calf_slack


def test_option_moves_only_the_medial_gastrocnemius_tendon_slack() -> None:
    """The symmetric body takes the same shift on both sides; the slack length sits at
    Wang's posture; no other actuator parameter and no path changes."""
    from myosuite.core.fullbody_v2 import calf_slack as cs

    off, on = _model("default"), _model("default+calf_slack")
    np.testing.assert_array_equal(off.actuator_lengthrange, on.actuator_lengthrange)
    names = [f"{cs.MUSCLE}_{s}" for s in cs.SIDES]
    ids = [on.actuator(n).id for n in names]
    shift = on.actuator_gainprm[ids, 2] - off.actuator_gainprm[ids, 2]
    assert shift[0] == pytest.approx(shift[1], abs=1e-12) and shift[0] < 0
    assert cs.slack_length(on, names[0]) == pytest.approx(
        cs.posture_length(on, names[0]), abs=1e-9
    )
    gain = on.actuator_gainprm.copy()
    gain[ids, 2] = off.actuator_gainprm[ids, 2]
    np.testing.assert_array_equal(gain, off.actuator_gainprm)
    for f in (
        "actuator_biasprm",
        "actuator_dynprm",
        "actuator_gear",
        "tendon_lengthspring",
    ):
        np.testing.assert_array_equal(getattr(off, f), getattr(on, f), f)
    np.testing.assert_array_equal(off.wrap_prm, on.wrap_prm)
    np.testing.assert_array_equal(off.site_pos, on.site_pos)


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import calf_slack as cs

    cfg = _config("default+calf_slack")
    spec = build_fullbody_v2_spec(cfg)
    once = compile_spec(spec.copy())
    twice = compile_spec(cs.apply(spec, cfg))
    for f in ("actuator_lengthrange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_allclose(getattr(twice, f), getattr(once, f), atol=1e-12)


def test_native_muscles_shift_their_length_range() -> None:
    """On a rigid-tendon body the onset (fibre at its optimal length) moves to the posture."""
    from myosuite.core.fullbody_v2 import calf_slack as cs

    base = FullbodyV2SpecConfig.rigid()
    off = build_fullbody_v2_spec(base).compile()
    on = build_fullbody_v2_spec(
        dataclasses.replace(base, fix_calf_slack=True)
    ).compile()
    name = f"{cs.MUSCLE}_r"
    assert cs.slack_length(off, name) != pytest.approx(cs.posture_length(off, name))
    assert cs.slack_length(on, name) == pytest.approx(
        cs.posture_length(on, name), abs=1e-9
    )


def test_each_side_reaches_the_posture_on_an_asymmetric_body() -> None:
    """A body scaled on one side gets a shift per side, each to its own slack posture."""
    from myosuite.core.fullbody_v2 import calf_slack as cs

    cfg = dataclasses.replace(
        _config("default+calf_slack"), scales={"femur_r": 1.1, "tibia_r": 1.1}
    )
    model = compile_spec(build_fullbody_v2_spec(cfg))
    for side in cs.SIDES:
        name = f"{cs.MUSCLE}_{side}"
        assert cs.slack_length(model, name) == pytest.approx(
            cs.posture_length(model, name), abs=1e-9
        )
