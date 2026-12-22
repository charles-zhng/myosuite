# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive hip rotation limits of the capsule in combined flexion and ab/adduction.

* van Arkel, Amis & Jeffers 2015 (J Biomech 48:3803, CC BY; 8 cadaver hips stripped to the capsule):
  rotation at 5 N m in 28 combinations of flexion and ab/adduction, read off Fig. 3 (+-0.5 deg),
  ab/adduction at 5 N m from Fig. 2 (+-1 deg). The printed SDs of the slack limits are 8-17 deg.
* Palit et al. 2024 (Comput Biol Med 183:109270, Figs A2 and A3; 9 cadaver hips with their soft
  tissue): largest passive internal and external rotation per 10 deg cell of flexion and
  ab/adduction. Not used by the fit, so it is the held-out check.

At hip 90 deg, neutral ab/adduction, the two agree (internal 21.0 against 18-20 deg, external 43.7
against 51-52), so the rotation limits gate.
"""

from __future__ import annotations

from functools import cache

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

N = float("nan")
FLEXION_DEG = (-12.0, 0.0, 30.0, 60.0, 90.0, 112.0)
ADDUCTION_DEG = (3.5, 10.0, 26.0, 32.0, 27.0, 11.0)
ABDUCTION_DEG = (-24.0, -30.0, -41.0, -46.0, -49.5, -46.0)
"""van Arkel Fig. 2: ab/adduction at 5 N m per flexion angle (rotation 0)."""
INTERNAL_DEG = (
    (20.3, 19.6, 18.1, 16.8, 13.6, 16.2),
    (30.9, 28.0, 30.5, 30.8, 24.6, 18.9),
    (28.6, 32.2, 35.5, 31.8, 21.0, 9.7),
    (N, N, 32.2, 27.7, 14.9, N),
    (28.2, 30.6, 30.1, 23.6, 10.3, 2.1),
)
EXTERNAL_DEG = (
    (24.6, 33.6, 48.8, 39.1, 26.2, 25.2),
    (23.1, 34.7, 44.0, 41.8, 41.5, 42.6),
    (15.6, 24.2, 36.0, 39.4, 43.7, 47.8),
    (N, N, 20.3, 31.1, 38.3, N),
    (13.1, 13.2, 15.3, 24.4, 37.9, 46.5),
)
"""van Arkel Fig. 3: rotation at 5 N m; rows high abduction, 20 deg abduction, neutral, 20 deg
adduction, high adduction."""
LIMIT_NM = 5.0
TOL_DEG = 10.0
"""About one between-specimen SD of the slack limits."""

PALIT_FLEXION_DEG = tuple(range(95, -16, -10))
PALIT_ADDUCTION_DEG = (35.0, 25.0, 15.0, 5.0, -5.0, -15.0, -25.0, -35.0)
PALIT_INTERNAL_DEG = (
    (N, N, 12, 12, 18, 21, 24, 24),
    (16, 13, 11, 16, 20, 25, 22, N),
    (17, 17, 18, 28, 28, 26, 33, N),
    (22, 22, 23, 26, 29, 31, 27, 31),
    (28, 18, 28, 30, 31, 31, 31, N),
    (32, 31, 26, 30, 33, 34, 31, 33),
    (N, 26, 32, 30, 33, 32, 30, 36),
    (N, 29, 34, 38, 32, 33, 29, 32),
    (N, N, 30, 35, 36, 33, 26, 29),
    (N, N, 29, 31, 32, 31, 22, 26),
    (N, N, 15, 26, 22, 26, 19, 18),
    (N, N, 15, 11, 15, 21, 14, 6),
)
PALIT_EXTERNAL_DEG = (
    (N, N, 33, 45, 51, 43, 61, 35),
    (N, 40, 44, 53, 52, 41, 38, N),
    (38, 30, 37, 45, N, 40, 24, 45),
    (28, 41, 35, N, 49, 40, N, 24),
    (23, 26, 37, N, N, 42, 53, 31),
    (32, 25, 33, 47, 47, 40, 51, 46),
    (N, 27, 27, N, 44, 44, 52, 41),
    (N, N, 29, 29, 51, 43, 52, 41),
    (N, N, 22, 36, 36, 39, 34, 16),
    (N, N, 20, 20, 26, 38, 37, 42),
    (N, N, 12, 18, 23, 33, 30, 41),
    (N, N, N, 15, 19, 22, 29, 15),
)
"""Palit Figs A2 (A) and A3 (A), mean of the cell centred at the flexion and adduction above."""


@cache
def _model() -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
    from myosuite.physics import elastic_muscle as em

    return em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))


def _capsule_moment(
    axis: str, flexion: float, adduction: float, rotation: float, side: str
) -> float:
    """Ligament moment [N m] about ``hip_<axis>`` at a hip posture [deg], knee 0."""
    from myosuite.core.fullbody_v2 import ligaments as lg
    from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

    model = _model()
    data = mujoco.MjData(model)
    angles = {"flexion": flexion, "adduction": adduction, "rotation": rotation}
    data.qpos[:] = coupled_qpos(
        model, {f"hip_{k}_{side}": float(np.radians(v)) for k, v in angles.items()}
    )
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_tendon(model, data)
    dof = int(model.jnt_dofadr[model.joint(f"hip_{axis}_{side}").id])
    return float(lg.ligament_qfrc(model, data)[dof])


def _limit(axis: str, sign: int, posture: dict[str, float], side: str = "r") -> float:
    """Magnitude [deg] at which the capsule resists motion along ``sign * axis`` with 5 N m."""
    q = np.arange(-20.0, 90.1, 2.5)
    base = {"flexion": 0.0, "adduction": 0.0, "rotation": 0.0, **posture}
    m = np.array(
        [
            -sign * _capsule_moment(axis, side=side, **{**base, axis: sign * float(x)})
            for x in q
        ]
    )
    above = np.flatnonzero(m >= LIMIT_NM)
    if not len(above) or above[0] == 0:
        return float("inf")
    i = above[0]
    return float(np.interp(LIMIT_NM, m[i - 1 : i + 1], q[i - 1 : i + 1]))


def _van_arkel(direction: str) -> list[tuple[float, float, float]]:
    table = INTERNAL_DEG if direction == "internal" else EXTERNAL_DEG
    return [
        (f, (ABDUCTION_DEG[k], -20.0, 0.0, 20.0, ADDUCTION_DEG[k])[i], table[i][k])
        for k, f in enumerate(FLEXION_DEG)
        for i in range(5)
        if np.isfinite(table[i][k])
    ]


def _palit(direction: str) -> list[tuple[float, float, float]]:
    table = PALIT_INTERNAL_DEG if direction == "internal" else PALIT_EXTERNAL_DEG
    return [
        (float(f), a, float(table[i][j]))
        for i, f in enumerate(PALIT_FLEXION_DEG)
        for j, a in enumerate(PALIT_ADDUCTION_DEG)
        if np.isfinite(table[i][j])
    ]


@pytest.mark.parametrize("direction", ["internal", "external"])
def test_rotation_limit_references_agree(direction: str) -> None:
    """Both cadaver studies agree within one SD at 90 deg of flexion, neutral ab/adduction."""
    table = {(f, a): r for f, a, r in _palit(direction)}
    palit = np.mean([table[f, a] for f in (85.0, 95.0) for a in (5.0, -5.0)])
    row = (INTERNAL_DEG if direction == "internal" else EXTERNAL_DEG)[2]
    assert abs(palit - row[FLEXION_DEG.index(90.0)]) <= TOL_DEG


@pytest.mark.parametrize("direction", ["internal", "external"])
def test_capsule_rotation_limits(direction: str) -> None:
    """Rotation at 5 N m within one SD of van Arkel 2015 at all 28 hip positions."""
    sign = 1 if direction == "internal" else -1
    rows = [
        (f, a, r, _limit("rotation", sign, {"flexion": f, "adduction": a}))
        for f, a, r in _van_arkel(direction)
    ]
    for f, a, r, m in rows:
        print(f"hip {f:g}/{a:g}: model {m:.1f}, measured {r:.1f} deg")
    assert max(abs(m - r) for *_, r, m in rows) <= TOL_DEG


def test_internal_rotation_is_resisted_with_the_hip_flexed() -> None:
    """Hip and knee 90 deg: all passive structures together give 5 N m before 31 deg (21 + 1 SD)."""
    from myosuite.biomechanics import joint_moment_curves as jc

    cond = jc.Condition.make(
        "passive", "hip_rotation", {"hip_flexion": 90.0, "knee_angle": 90.0}
    )
    angle = INTERNAL_DEG[2][FLEXION_DEG.index(90.0)] + TOL_DEG
    moment = float(jc.condition_torque(_model(), cond, [angle])[0])
    print(f"{moment:.1f} N m at {angle:.0f} deg internal rotation")
    assert moment <= -LIMIT_NM
