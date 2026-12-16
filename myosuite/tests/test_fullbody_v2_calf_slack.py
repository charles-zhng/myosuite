# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Where the relaxed medial gastrocnemius of myofullbody_v2 starts to bear passive force.

Two in-vivo measurements agree that it is taut over most of its range:

* Wang et al. 2021 (Biomed Res Int 2021:8899699, Table 1; 10 adults, prone, knee
  flexed 20 deg; force from passive ankle torque, onset of its sustained rise): slack
  angle -10.96 +- 3.48 deg (plantarflexion negative).
* Hoang et al. 2007 (J Exp Biol 210:4159, Table 2; 6 adults, knee 0-100 deg): slack
  length 42.3 +- 1.5 cm against a shortest in-vivo length of 40.1 +- 1.8 cm and a
  longest of 49.1 +- 2.2 cm, so the unit is slack over its shortest quarter.

Onset in the model: the relaxed (activation 0) static-equilibrium tension reaches
:data:`ONSET_FRACTION` of the peak isometric force.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

ONSET_FRACTION = 0.01
MUSCLE = "gasmed_r"
WANG_KNEE_DEG = 20.0
WANG_SLACK_DEG = (-10.96, 3.48)
HOANG_CM = {"slack": (42.3, 1.5), "shortest": 40.1, "longest": 49.1}
HOANG_RANGE = {"knee_angle": (0.0, 100.0), "ankle_angle": (-40.0, 20.0)}
"""Hoang's knee range; the ankle is the model's dynamometer sweep (Hoang give none)."""
DEFECT = pytest.mark.xfail(
    strict=True,
    reason="the relaxed medial gastrocnemius starts to bear force (1 % of its peak) at "
    "-1.3 deg with the knee at 20 deg, against -11.0 +- 3.5 deg (Wang 2021), and is "
    "slack over 74 % of its length range against 24 % (Hoang 2007); not fixed here",
)


@functools.cache
def _model() -> mujoco.MjModel:
    return compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))


def _relaxed(
    knee_deg: float, ankle_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """MTU length [m], relaxed tension [N] along an ankle sweep, and the peak force."""
    from myosuite.biomechanics import joint_moment_curves as jc
    from myosuite.physics import elastic_muscle as em

    c = jc.Condition.make("passive", "ankle_angle", {"knee_angle": knee_deg})
    g = jc.geometry(_model(), c, ankle_deg)
    i = g.names.index(MUSCLE)
    p = em.ElasticMuscleParams.from_prm(g.dynprm[[i]], g.gainprm[[i]], g.biasprm[[i]])
    lmt = g.length[:, i]
    tension = np.array(
        [em.isometric_state(p, lmt[[k]], 0.0).tension[0] for k in range(len(lmt))]
    )
    return lmt, tension, float(p.f_max[0])


@DEFECT
def test_gastrocnemius_slack_angle_at_twenty_degrees_knee_flexion() -> None:
    """Wang et al. 2021: passive force onset within 2 SD of -10.96 deg."""
    ankle = np.arange(-50.0, 35.01, 0.25)
    _, tension, fmax = _relaxed(WANG_KNEE_DEG, ankle)
    onset = float(ankle[np.flatnonzero(tension > ONSET_FRACTION * fmax)[0]])
    mean, sd = WANG_SLACK_DEG
    print(f"model onset {onset:.2f} deg; Wang {mean} +- {sd}")
    assert abs(onset - mean) <= 2 * sd


@DEFECT
def test_gastrocnemius_is_slack_over_its_shortest_quarter() -> None:
    """Hoang et al. 2007: slack length within 2 SD of a quarter of the length range."""
    ankle = np.arange(
        HOANG_RANGE["ankle_angle"][0], HOANG_RANGE["ankle_angle"][1] + 0.01, 1.0
    )
    lengths, onsets = [], []
    for knee in np.arange(
        HOANG_RANGE["knee_angle"][0], HOANG_RANGE["knee_angle"][1] + 0.01, 10.0
    ):
        lmt, tension, fmax = _relaxed(float(knee), ankle)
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
        f"model slack at {fraction:.2f} of its range ({1e3 * slack:.0f} mm); Hoang {measured:.2f}"
    )
    assert fraction <= measured + 2 * sd / span
