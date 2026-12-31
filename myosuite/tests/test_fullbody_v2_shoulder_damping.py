"""Damping felt by a real swing of the arm against measured relaxed shoulders.

Measured, relaxed and in vivo [N m s/rad]: 0.38-0.42 for the free sagittal swing of the
hanging arm (Minetti et al. 2020, Proc R Soc B 287:20201410, Figs 4 and 5 and Results, 12
men); 0.61 +- 0.22 in ab/adduction, 0.46 +- 0.16 in horizontal flexion/extension and
0.33 +- 0.10 in axial rotation (mean +- 95 % CI, 0 % MVC, arm abducted 90 deg; Lipps et al.
2020, Ann Biomed Eng 48:2354, Table 2, 11 people).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import passive_params as pp
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SWING_RANGE = (0.30, 0.83)
"""Outer 95 % CI limits of Lipps' two swing axes; Minetti's values lie inside."""

ELEVATIONS_DEG = (5.0, 10.0, 15.0, 20.0, 30.0)
PLANES_DEG = (0.0, 45.0, 90.0)
JOINTS = ("elv_angle", "shoulder_elv", "shoulder_rot")


@pytest.fixture(scope="module")
def default_body() -> mujoco.MjModel:
    return build_fullbody_v2_spec(
        FullbodyV2SpecConfig(
            enable_elastic_muscles=False, fix_hip_extensor_passive=False
        )
    ).compile()


def cartesian_damping(
    model: mujoco.MjModel, side: str, plane_deg: float, elevation_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Damping matrix of the humerus' rotation relative to the thorax [N m s/rad].

    Returns the matrix, the humerus' long axis and the torso axes of flexion and
    abduction (columns), all in world coordinates.
    """
    pose = {
        f"elv_angle_{side}": math.radians(plane_deg),
        f"shoulder_elv_{side}": math.radians(elevation_deg),
    }
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, pose)
    mujoco.mj_forward(model, data)
    humerus, torso = model.body(f"humerus_{side}").id, model.body("torso").id
    basis = np.stack(
        [
            pp.coupling_jacobian(model, model.joint(f"{j}_{side}").id, pose)
            for j in JOINTS
        ],
        axis=1,
    )
    rot = np.zeros((2, 3, model.nv))
    mujoco.mj_jacBody(model, data, None, rot[0], humerus)
    mujoco.mj_jacBody(model, data, None, rot[1], torso)
    to_joints = np.linalg.inv((rot[0] - rot[1]) @ basis)
    torque = np.zeros((model.nv, 3))
    for k in range(3):
        data.qvel[:] = basis[:, k]
        mujoco.mj_fwdVelocity(model, data)
        torque[:, k] = -data.qfrc_damper
    matrix = to_joints.T @ (basis.T @ torque) @ to_joints
    shaft = data.xaxis[model.joint(f"shoulder_rot_{side}").id].copy()
    axes = data.xmat[torso].reshape(3, 3)[:, [2, 0]]
    return matrix, shaft, axes


def swing_resistance(
    model: mujoco.MjModel, side: str, plane_deg: float, elevation_deg: float
) -> tuple[float, float]:
    """Damping [N m s/rad] of pure swing (no axial rotation) in flexion and abduction."""
    matrix, shaft, axes = cartesian_damping(model, side, plane_deg, elevation_deg)
    out = []
    for axis in axes.T:
        n = axis - (axis @ shaft) * shaft
        n /= np.linalg.norm(n)
        out.append(float(n @ matrix @ n))
    return out[0], out[1]


def _resistances(model: mujoco.MjModel) -> dict[tuple[str, float, float], tuple]:
    return {
        (s, p, e): swing_resistance(model, s, p, e)
        for s in ("r", "l")
        for p in PLANES_DEG
        for e in ELEVATIONS_DEG
    }


def _assert_measured(model: mujoco.MjModel) -> None:
    found = _resistances(model)
    print({k: tuple(round(x, 2) for x in v) for k, v in found.items()})
    lo, hi = SWING_RANGE
    outside = {k: v for k, v in found.items() if min(v) < lo or max(v) > hi}
    assert not outside, f"outside {SWING_RANGE} N m s/rad: {outside}"


def test_hanging_arm_swing_damping_matches_relaxed_people(default_body) -> None:
    _assert_measured(default_body)
