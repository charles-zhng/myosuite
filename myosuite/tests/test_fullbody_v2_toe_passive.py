# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive toe (MTP) moment of the unloaded foot against measured values.

The model's single toe hinge carries all five toes, so its passive moment is compared
with the sum of the hallux and the lesser toes. Seated, knee flexed, ankle neutral, toes
dorsiflexed with the muscles relaxed:

* Wisdish, Rice & Farris 2025 (J Exp Biol 228:jeb249816; 9 adults, 71 +- 11 kg): passive
  torque starts at 22.6 +- 8.9 deg (hallux) and 16.2 +- 11.4 deg (lesser toes) of
  dorsiflexion (Table 1); the group-mean passive curves of Fig. 3A,B (read off the
  figure, normalised to each group's Tmax 3.05 and 3.19 N m at 48.0 and 42.6 deg)
  sum to the all-toe values of :data:`ALL_TOES_NM`.
* The hallux alone, two further sources: Henry et al. 2020 (Foot Ankle Orthop
  5:2473011420930000, 20 controls seated, Table 2) 0.86 +- 0.35 N m at 54.1 +- 16.2 deg;
  Heng et al. 2016 (J Foot Ankle Res 9:41, 13 adults supine, ankle neutral, Table 1)
  a secant quasi-stiffness of 14.2-14.9 N mm/deg over 3-47 deg (0.29 N m at 20 deg).

Below 30 deg every source puts the hallux under 0.45 N m, and Wisdish puts the lesser
toes under 0.12 N m, so the all-toe band at the swing-phase angles (about 20 deg) gates.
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

ALL_TOES_NM = {10.0: 0.0, 20.0: 0.03, 30.0: 0.17, 40.0: 0.54, 50.0: 1.08}
"""Passive toe moment [N m] of hallux plus lesser toes at dorsiflexion [deg], ankle
neutral (Wisdish et al. 2025, Fig. 3A,B group-mean curves read off the figure)."""
TOL_NM = 0.5
"""Covers the hallux sources' spread (Henry 0.86 against Wisdish 0.67 N m at 54 deg;
Heng's 0.29 N m at 20 deg) and a 19 % body-mass difference (84.3 against 71 kg)."""


@functools.cache
def _model(**fields: bool) -> mujoco.MjModel:
    return compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig(**fields)))


def passive_toe_moment(model: mujoco.MjModel, dorsiflexion_deg: list[float]) -> np.ndarray:
    """Passive moment [N m] resisting toe dorsiflexion, ankle neutral, gravity excluded."""
    from myosuite.biomechanics import joint_moment_curves as jc

    cond = jc.Condition.make("passive", "mtp_angle", {"ankle_angle": 0.0})
    return jc.condition_torque(model, cond, [-d for d in dorsiflexion_deg])


def test_unloaded_passive_toe_moment_inside_measured_band() -> None:
    """At 10-50 deg of toe dorsiflexion the default body's passive toe moment is within
    :data:`TOL_NM` of the measured all-toe moment."""
    angles = list(ALL_TOES_NM)
    model = passive_toe_moment(_model(), angles)
    for deg, m in zip(angles, model, strict=True):
        print(f"toe dorsiflexion {deg:g} deg: model {m:.2f}, measured {ALL_TOES_NM[deg]:.2f} N m")
    np.testing.assert_allclose(model, list(ALL_TOES_NM.values()), atol=TOL_NM)
