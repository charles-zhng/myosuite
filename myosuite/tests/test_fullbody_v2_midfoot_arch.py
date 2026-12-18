# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The midfoot body's arch and plantar fascia against in-vivo measurements.

Quasi-static two-segment arch of
:func:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.arch_state` (heel and first
metatarsal head on a flat floor, vertical load at the ankle, muscles relaxed); toe
moments from :mod:`~myosuite.biomechanics.joint_moment_curves` at the equilibrium arch.

* Arch flattening under one body weight: Welte, Kelly, Lichtwark & Rainbow 2018 (J R Soc
  Interface 15:20180270, Table 2; 9 adults, 80 +- 12 kg, load through the knee from
  relaxed to 1 BW, skin markers): the medial longitudinal arch angle (posterior
  calcaneus, sustentaculum tali, first metatarsal head, sagittal projection) opens by
  2.8 +- 0.7 / 2.9 +- 0.8 deg (slow / fast) with the toes plantarflexed 30 deg and
  2.5 +- 0.8 / 2.6 +- 1.0 deg with them dorsiflexed 30 deg.
  With the toes plantarflexed the fascia is slack, so these trials measure the other
  arch structures; the dorsiflexed trials add the windlass.
* Unloaded passive toe moment: the hallux-plus-lesser-toe curve of Wisdish, Rice &
  Farris 2025 (J Exp Biol 228:jeb249816, Fig. 3A,B; 9 adults seated, ankle neutral;
  :func:`~myosuite.core.fullbody_v2.toe_passive.measured_moment`). The paper gives no
  SD of passive torque; the band shifts each toe group's curve by one SD of its slack
  angle (hallux 22.64 +- 8.86, lesser toes 16.21 +- 11.39 deg, Table 1) toward earlier
  and later onset (this work). It is checked at the curves' stored angles (slack
  angles and figure points) and at 10-50 deg. With a midfoot joint the windlass raises
  the arch instead of stretching the fascia, so this moment depends on the arch's
  resistance to rising.
* Strength: the isolated aponeurosis fails at 1189 +- 244 N (Kitaoka et al. 1994, Foot
  Ankle Int 15:557, 12 cadaver feet, abstract); running loads the foot with about 2.5
  BW.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import joint_moment_curves as jc
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn
from myosuite.core.fullbody_v2 import toe_passive as tp
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

WELTE_MLA_DEG = {"plantarflexed": (30.0, 2.85, 0.75), "dorsiflexed": (-30.0, 2.55, 0.9)}
"""Toe (MTP) angle [deg, + plantarflexion] and the arch-angle opening from relaxed to 1 BW
[deg]: mean and SD of Welte et al. 2018's slow and fast trials."""
UNLOADED_DEG = (10.0, 20.0, 30.0, 40.0, 50.0)
SLACK_SD_BAND = 1.0
"""Half-width of the unloaded toe-moment band, in slack-angle SDs."""
FASCIA_FAILURE_N = 1189.0
"""Kitaoka et al. 1994: mean failure load of the plantar aponeurosis [N]."""
RUNNING_BW = 2.5
HENRY_HALLUX_NM = (45.5, 1.88, 1.08)
"""Henry et al. 2020 (Foot Ankle Orthop 5:2473011420930000, Table 2, 20 controls,
standing): hallux laxity angle [deg] and torque [N m] mean, SD."""


@functools.cache
def _model() -> mujoco.MjModel:
    return compile_spec(
        build_fullbody_v2_spec(FullbodyV2SpecConfig(enable_midfoot=True))
    )


def _bw(m: mujoco.MjModel) -> float:
    return float(m.body_mass.sum() * 9.81)


def _toe_moment(m: mujoco.MjModel, load: float, toe_deg: float) -> float:
    """Passive toe moment [N m] resisting dorsiflexion at the arch's equilibrium."""
    s = amn.arch_state(m, load, mtp=-np.radians(toe_deg))
    cond = jc.Condition.make(
        "passive",
        "mtp_angle",
        {"ankle_angle": 0.0, "midfoot_angle": float(np.degrees(s.angle))},
    )
    return float(jc.condition_torque(m, cond, [-toe_deg])[0])


@pytest.mark.parametrize("toes", ["plantarflexed", "dorsiflexed"])
def test_arch_flattens_as_measured_under_body_weight(toes: str) -> None:
    """The arch angle opens within one SD of Welte et al.'s mean from relaxed to 1 BW."""
    mtp, mean, sd = WELTE_MLA_DEG[toes]
    m = _model()
    s0 = amn.arch_state(m, 0.0, mtp=np.radians(mtp))
    s1 = amn.arch_state(m, _bw(m), mtp=np.radians(mtp))
    opening = float(np.degrees(s1.mla_angle - s0.mla_angle))
    print(f"toes {toes}: arch angle opens {opening:.2f} deg (measured {mean} +- {sd})")
    assert mean - sd <= opening <= mean + sd


def _stored_angles() -> list[float]:
    """Slack angles and figure points [deg] of both toe groups, inside the toe range."""
    out = set(UNLOADED_DEG)
    for c in tp.params()["curves"].values():
        opt = c["theta_opt_deg"]["value"]
        out.add(c["slack_angle_deg"]["value"])
        out.update(opt * x for x, _ in c["points"]["value"])
    return sorted(a for a in out if a <= amn.TOE_DORSIFLEXION_LIMIT_DEG)


def test_unloaded_passive_toe_moment_inside_measured_band() -> None:
    """Relaxed, unloaded foot, ankle neutral, arch at its equilibrium: inside the
    measured curve shifted by one slack-angle SD either way."""
    m = _model()
    angles = np.array(_stored_angles())
    model = np.array([_toe_moment(m, 0.0, a) for a in angles])
    lo = tp.measured_moment(angles, SLACK_SD_BAND)
    mid = tp.measured_moment(angles)
    hi = tp.measured_moment(angles, -SLACK_SD_BAND)
    for a, x, y0, y, y1 in zip(angles, model, lo, mid, hi, strict=True):
        print(
            f"toe {a:.2f} deg: model {x:.3f}, measured {y:.3f} [{y0:.3f}, {y1:.3f}] N m"
        )
    assert np.all(model >= lo - 1e-9)
    assert np.all(model <= hi + 1e-9)


def test_loaded_toes_resist_at_least_the_hallux_alone() -> None:
    """Standing on both feet (half BW per foot) the five toes resist at least the
    hallux's lower one-SD value at Henry et al.'s laxity angle."""
    m = _model()
    angle, mean, sd = HENRY_HALLUX_NM
    moment = _toe_moment(m, 0.5 * _bw(m), angle)
    print(f"toe moment {moment:.2f} N m at {angle} deg, half BW")
    assert moment >= mean - sd


@pytest.mark.parametrize("toe_deg", [0.0, 10.0, 20.0, 30.0])
def test_arch_holds_running_load_below_fascia_failure(toe_deg: float) -> None:
    """At 2.5 BW the arch finds an equilibrium inside its range and the fascia stays
    below its mean failure load."""
    m = _model()
    s = amn.arch_state(m, RUNNING_BW * _bw(m), mtp=-np.radians(toe_deg))
    lo, hi = m.jnt_range[m.joint(amn.midfoot_joint("r")).id]
    print(
        f"toe {toe_deg:g} deg, {RUNNING_BW} BW: arch {np.degrees(s.angle):.2f} deg, "
        f"fascia {s.fascia_force:.0f} N"
    )
    assert lo < s.angle < hi
    assert s.fascia_force < FASCIA_FAILURE_N


@pytest.mark.parametrize("excitation", ["zero", "random"])
def test_midfoot_body_steps_stay_finite(excitation: str) -> None:
    """0.5 s of the free midfoot body under constant excitation stays finite."""
    m = _model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    d.ctrl[:] = 0.0 if excitation == "zero" else rng.uniform(0.0, 1.0, m.nu)
    mujoco.mj_forward(m, d)
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
