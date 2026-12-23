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


def passive_toe_moment(
    model: mujoco.MjModel, dorsiflexion_deg: list[float]
) -> np.ndarray:
    """Passive moment [N m] resisting toe dorsiflexion, ankle neutral, gravity excluded."""
    from myosuite.biomechanics import joint_moment_curves as jc

    cond = jc.Condition.make("passive", "mtp_angle", {"ankle_angle": 0.0})
    return jc.condition_torque(model, cond, [-d for d in dorsiflexion_deg])


RIGID_FOOT = {"enable_midfoot": False}
REFITTED = {**RIGID_FOOT, "fix_toe_passive_moment": True}
"""The option is for a rigid arch; the default's midfoot joint gives the measured moment
with the fascia unchanged (``test_fullbody_v2_midfoot_arch.py``)."""
RIGID_FOOT_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="g138: the plantar fascia, taut at 0 deg with the isolated aponeurosis' "
    "stiffness on a rigid arch, gives 2.53 / 4.61 / 6.09 / 7.41 / 9.14 N m at 10-50 deg "
    "against the measured 0.00 / 0.03 / 0.17 / 0.54 / 1.08 N m (fix_toe_passive_moment)",
)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(RIGID_FOOT, id="rigid_foot", marks=RIGID_FOOT_DEFECT),
        pytest.param(REFITTED, id="fix_toe_passive_moment"),
    ],
)
def test_unloaded_passive_toe_moment_inside_measured_band(fields: dict) -> None:
    """At 10-50 deg of toe dorsiflexion the body's passive toe moment is within
    :data:`TOL_NM` of the measured all-toe moment."""
    angles = list(ALL_TOES_NM)
    model = passive_toe_moment(_model(**fields), angles)
    for deg, m in zip(angles, model, strict=True):
        print(
            f"toe dorsiflexion {deg:g} deg: model {m:.2f}, measured {ALL_TOES_NM[deg]:.2f} N m"
        )
    np.testing.assert_allclose(model, list(ALL_TOES_NM.values()), atol=TOL_NM)


def test_refitted_toes_resist_at_least_the_hallux_alone() -> None:
    """With ``fix_toe_passive_moment`` the five toes resist at least what the hallux
    alone does at Henry et al.'s laxity angle (54.1 deg: 0.86 - 0.35 N m)."""
    (m,) = passive_toe_moment(_model(**REFITTED), [54.1])
    assert m >= 0.859 - 0.351, m


def test_option_is_off_by_default_and_needs_the_fascia_on_the_toes() -> None:
    assert not FullbodyV2SpecConfig().fix_toe_passive_moment
    with pytest.raises(ValueError, match="enable_midfoot"):
        FullbodyV2SpecConfig(fix_toe_passive_moment=True)
    with pytest.raises(ValueError, match="enable_ligaments"):
        FullbodyV2SpecConfig(
            **REFITTED,
            enable_ligaments=False,
            fix_windlass_pulley=False,
        )


def test_option_changes_only_the_fascia_strands() -> None:
    """Same joints, bodies, geoms and every other tendon; only ``lig_PF`` differs."""
    off, on = _model(**RIGID_FOOT), _model(**REFITTED)
    for f in (
        "jnt_range",
        "jnt_stiffness",
        "dof_damping",
        "body_mass",
        "geom_size",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        np.testing.assert_array_equal(getattr(off, f), getattr(on, f), err_msg=f)
    pf = {on.tendon(f"lig_PF_{s}").id for s in ("r", "l")}
    other = [t for t in range(on.ntendon) if t not in pf]
    for f in (
        "tendon_stiffness",
        "tendon_stiffnesspoly",
        "tendon_lengthspring",
        "tendon_damping",
    ):
        np.testing.assert_array_equal(
            getattr(off, f)[other], getattr(on, f)[other], err_msg=f
        )
