# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Toe (MTP) joint range and plantar-fascia windlass of myofullbody_v2 against measured values.

* Range: walking dorsiflexes the toes 40.2 +- 5.5 deg (first MTP, barefoot 1.3 m/s;
  Williams, Arch & Bruening 2023, J Foot Ankle Res 16:44) and 54 / 49 / 44 / 42 / 32 deg
  at MTP 1-5 at push-off (Caravaggi et al. 2009, J Exp Biol 212:2491, Table 4); passive
  first-MTP dorsiflexion is 57-82 deg (four studies, World J Orthop 2025, 16:102506,
  Table 1). The limit must admit the walking angles and stay within the passive range.
* Windlass: the plantar fascia wraps the metatarsal heads, whose radii are 5.9-9.2 mm
  (MH5-MH1, Caravaggi et al. 2009, Table 2), so its moment arm about the MTP stays near
  that radius over the toe range instead of vanishing.
* Toe tendons: the long extensors (extensor digitorum and hallucis longus) pass dorsal
  to the MTP and extend (dorsiflex) the toes, the long flexors (flexor digitorum and
  hallucis longus) pass plantar to it and flex them, over the whole toe range,
  wherever the joint axis lies.
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (
    METATARSAL_HEAD_RADIUS,
    PLANTAR_FASCIA,
    pulley_geom,
    tendon_jacobian,
)
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

WALKING_DORSIFLEXION_DEG = 54.0
"""Largest measured mean toe dorsiflexion in walking (MTP1 at push-off, Caravaggi 2009)."""
PASSIVE_DORSIFLEXION_DEG = (57.0, 82.0)
"""Smallest and largest mean passive first-MTP dorsiflexion of four studies."""
MT_HEAD_RADIUS_M = (0.0059, 0.0092)
"""Smallest and largest mean metatarsal-head radius (MH5, MH1; Caravaggi 2009)."""
WINDLASS_SWEEP_DEG = np.arange(0.0, -71.0, -5.0)
"""Toe angles of the moment-arm sweep (negative = dorsiflexion), up to the walking
angles and beyond."""

RIGID_DEFECT = pytest.mark.xfail(
    strict=True, reason="myo_sim's -30 deg toe limit and straight fascia"
)


@functools.cache
def _model(base: str = "rigid", **fields: bool) -> mujoco.MjModel:
    """The rigid body (the default before 2026-12-13) with *fields*, or the default."""
    cfg = FullbodyV2SpecConfig() if base == "default" else FullbodyV2SpecConfig.rigid()
    return compile_spec(build_fullbody_v2_spec(dataclasses.replace(cfg, **fields)))


def fascia_moment_arms(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Moment arm [m] of the plantar fascia about the MTP at :data:`WINDLASS_SWEEP_DEG`.

    Positive arms plantarflex the toes when the fascia pulls.
    """
    data = mujoco.MjData(model)
    joint = model.joint(f"mtp_angle_{side}")
    tendon = model.tendon(f"{PLANTAR_FASCIA}_{side}").id
    out = []
    for q in np.radians(WINDLASS_SWEEP_DEG):
        data.qpos[:] = model.qpos0
        data.qpos[joint.qposadr[0]] = q
        mujoco.mj_forward(model, data)
        out.append(-tendon_jacobian(model, data, tendon)[joint.dofadr[0]])
    return np.array(out)


@pytest.mark.parametrize(
    ("base", "fields"),
    [
        pytest.param("rigid", {}, marks=RIGID_DEFECT, id="rigid"),
        pytest.param("rigid", {"fix_toe_range": True}, id="fix_toe_range"),
        pytest.param("default", {}, id="default"),
    ],
)
@pytest.mark.parametrize("side", ["r", "l"])
def test_toe_dorsiflexion_limit_admits_walking(
    base: str, fields: dict, side: str
) -> None:
    lo, hi = np.degrees(_model(base, **fields).joint(f"mtp_angle_{side}").range)
    print(f"{side}: toe range {lo:.1f} to {hi:.1f} deg")
    assert -lo >= WALKING_DORSIFLEXION_DEG
    assert PASSIVE_DORSIFLEXION_DEG[0] <= -lo <= PASSIVE_DORSIFLEXION_DEG[1]
    assert hi == pytest.approx(30.0, abs=1e-4)


@pytest.mark.parametrize(
    ("base", "fields"),
    [
        pytest.param("rigid", {}, marks=RIGID_DEFECT, id="rigid"),
        pytest.param("rigid", {"fix_windlass_pulley": True}, id="pulley"),
        pytest.param(
            "rigid",
            {"fix_windlass_pulley": True, "enable_midfoot": True},
            id="pulley_midfoot",
        ),
        pytest.param("default", {}, id="default"),
        pytest.param("default", {"enable_midfoot": False}, id="rigid_foot"),
        pytest.param("default", {"fix_toe_axis": False}, id="myo_sim_axis"),
        pytest.param(
            "default",
            {"fix_toe_axis": False, "enable_midfoot": False},
            id="myo_sim_axis_rigid_foot",
        ),
    ],
)
@pytest.mark.parametrize("side", ["r", "l"])
def test_windlass_moment_arm_stays_on_metatarsal_head(
    base: str, fields: dict, side: str
) -> None:
    arms = fascia_moment_arms(_model(base, **fields), side)
    print(f"{side}: fascia moment arm {np.round(arms * 1e3, 1).tolist()} mm")
    assert arms.min() >= MT_HEAD_RADIUS_M[0]
    assert arms.max() <= MT_HEAD_RADIUS_M[1]


def test_forefoot_fixes_change_only_toe_limit_and_fascia_path() -> None:
    base = _model()
    fixed = _model(fix_toe_range=True, fix_windlass_pulley=True)
    assert (fixed.nq, fixed.nv, fixed.nu, fixed.ntendon) == (
        base.nq,
        base.nv,
        base.nu,
        base.ntendon,
    )
    changed = np.flatnonzero(np.any(base.jnt_range != fixed.jnt_range, axis=1))
    assert sorted(base.joint(j).name for j in changed) == ["mtp_angle_l", "mtp_angle_r"]
    assert base.ngeom + 2 == fixed.ngeom
    for side in "rl":
        g = fixed.geom(pulley_geom(side))
        assert g.size[0] == pytest.approx(METATARSAL_HEAD_RADIUS)
        assert g.contype[0] == 0 and g.conaffinity[0] == 0
    np.testing.assert_allclose(base.body_mass, fixed.body_mass)
    # Same fascia length and arm with the toes straight: the pulley engages only in dorsiflexion.
    for side in "rl":
        np.testing.assert_allclose(
            fascia_moment_arms(base, side)[:5],
            fascia_moment_arms(fixed, side)[:5],
            atol=1e-9,
        )


TOE_RANGE_DEG = np.arange(30.0, -73.0, -6.0)
"""Toe angles [deg] from the 30 deg plantarflexion limit to the 72 deg dorsiflexion
limit (negative = dorsiflexion)."""
TOE_TENDONS = {"edl": -1.0, "ehl": -1.0, "fdl": 1.0, "fhl": 1.0}
"""Sign of each long toe muscle's moment arm (positive plantarflexes the toes)."""
MIN_ARM_M = 1e-3
"""Smallest moment arm [m] that counts as acting about the joint."""


def toe_tendon_arms(model: mujoco.MjModel, side: str) -> dict[str, np.ndarray]:
    """Moment arm [m] of each :data:`TOE_TENDONS` tendon about the MTP over
    :data:`TOE_RANGE_DEG` (positive plantarflexes the toes)."""
    data = mujoco.MjData(model)
    joint = model.joint(f"mtp_angle_{side}")
    ids = {k: model.tendon(f"{k}_{side}_tendon").id for k in TOE_TENDONS}
    out: dict[str, list[float]] = {k: [] for k in TOE_TENDONS}
    for q in np.radians(TOE_RANGE_DEG):
        data.qpos[:] = model.qpos0
        data.qpos[joint.qposadr[0]] = q
        mujoco.mj_forward(model, data)
        for k, t in ids.items():
            out[k].append(-tendon_jacobian(model, data, t)[joint.dofadr[0]])
    return {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="default"),
        pytest.param({"fix_toe_axis": False}, id="myo_sim_axis"),
        pytest.param(
            {"fix_toe_axis": False, "enable_midfoot": False},
            id="myo_sim_axis_rigid_foot",
        ),
    ],
)
@pytest.mark.parametrize("side", ["r", "l"])
def test_long_toe_muscles_keep_their_action_over_the_toe_range(
    fields: dict, side: str
) -> None:
    arms = toe_tendon_arms(_model("default", **fields), side)
    for name in TOE_TENDONS:
        print(f"{side} {name}: {np.round(arms[name] * 1e3, 1).tolist()} mm")
    for name, sign in TOE_TENDONS.items():
        assert (sign * arms[name]).min() >= MIN_ARM_M, name
