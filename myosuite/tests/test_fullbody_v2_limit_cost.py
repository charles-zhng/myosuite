# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Load carried by a joint limit in the tracking reward of ``myoMimicFullbodyV2-v0``.

Trained walkers slump until the thoracic spine rests on its flexion stop. The test holds a
standing body at that stop once with its trunk muscles and once with the stop, and
compares what the env's own reward charges.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mujoco
import numpy as np
import pytest
from scipy.optimize import lsq_linear

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import anatomy_spine, thoracic_spine
from myosuite.core.fullbody_v2.passive_params import coupling_jacobian
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.models import V2_MODEL, compiled_body
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

pytestmark = pytest.mark.tier2

PRESETS = (
    "fullbody_v2_activation_limit",
    pytest.param(
        "fullbody_v2_activation",
        marks=pytest.mark.xfail(
            strict=True,
            raises=AssertionError,
            reason="no limit cost: 2.3 N m on the stop save 0.8e-4 reward per step",
        ),
    ),
)
STOP, LUMBAR = "T7_T8_FE", "flex_extension"
TRUNK = (LUMBAR, "lat_bending", "axial_rotation", STOP, "T7_T8_LB", "T7_T8_AR")
CLIP_FLEXION = np.radians(-5.5)
"""Total thoracic flexion of the walking clips (4.9-6.1 deg)."""
LUMBAR_EXTENSION = np.radians(7.0)
"""Total lumbar extension with which the trained walkers balance the slump."""


def _set_angles(m: mujoco.MjModel, qpos: np.ndarray, angles: dict[str, float]) -> None:
    for name, value in angles.items():
        qpos[m.jnt_qposadr[m.joint(name).id]] = value
    project_joint_couplings(JointCouplings.from_model(m), qpos)


def _share(m: mujoco.MjModel, name: str) -> float:
    """Change of the coordinate *name* per unit of its region's total angle."""
    region = thoracic_spine if name == STOP else anatomy_spine
    jac = coupling_jacobian(m, m.joint(name).id)
    return 1.0 / sum(jac[m.joint(j).dofadr[0]] for j in region.level_joints("FE"))


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Standing still with the thoracic flexion of the walking clips."""
    m = compiled_body(V2_MODEL)
    path = tmp_path_factory.mktemp("clip") / "standing.npz"
    write_synthetic_clip(path, m, 1.5, 0.0, 0.0, 0, model_name=V2_MODEL)
    data = dict(np.load(path))
    for q in data["qpos"]:
        _set_angles(m, q, {STOP: CLIP_FLEXION * _share(m, STOP)})
    np.savez(path, **data)
    return str(path)


class Standing:
    """Static trunk loads of the standing body, scored by the env's reward."""

    def __init__(self, clip: str, preset: str) -> None:
        overrides = {"motion.clips": clip, "reset.mode": "start"}
        tk = {"preset": preset, "overrides": overrides}
        self.env = make_env(
            EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk, ctrl_dt=0.02), model=V2_MODEL
        )
        self.u = u = self.env.unwrapped
        jac = np.stack([coupling_jacobian(u.model, j) for j in u.info.indep_ids])
        row = [u.info.indep_names.index(n) for n in TRUNK]
        self.trunk, self.other = jac[row], np.delete(jac, row, axis=0)

    def hold(self, angles: dict[str, float], on_stop: bool) -> dict[str, float]:
        """The step reward of holding *angles* with the least muscle activation.

        With *on_stop* the flexion stop carries the extension the muscles leave to it.
        Returns the reward, its tracking part, the mean squared activation and the stop's
        moment on the total thoracic angle in N m.
        """
        u = self.u
        self.env.reset(seed=0)
        m, d = u.model, u.data
        q = d.qpos.copy()
        _set_angles(m, q, angles)

        def forward(act: np.ndarray | float) -> np.ndarray:
            d.qpos[:], d.qvel[:], d.act[u.info.act_adr] = q, 0.0, act
            mujoco.mj_forward(m, d)
            return d.actuator_force.copy()

        rest, full = forward(0.0), forward(1.0)
        arm = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(
            arm, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        # the muscles that cross the trunk only: every other joint keeps its balance
        free = np.abs(self.other @ arm.T).max(0) < 1e-6
        moment = (self.trunk @ arm.T)[:, free] * (full - rest)[free]
        need = self.trunk @ (d.qfrc_bias - d.qfrc_passive - arm.T @ rest)

        s, rows = TRUNK.index(STOP), list(range(len(TRUNK)))
        if on_stop:
            rows.remove(s)
        x = lsq_linear(
            np.vstack((1e3 * moment[rows], np.eye(free.sum()))),
            np.concatenate((1e3 * need[rows], np.zeros(free.sum()))),
            (0.0, 1.0),
            method="bvls",
        ).x
        gap = need - moment @ x
        np.testing.assert_allclose(gap[rows], 0.0, atol=0.05)
        act = np.zeros(m.nu)
        act[free] = x
        forward(act)
        limit = d.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
        d.efc_force[limit] = 0.0
        if on_stop:
            assert gap[s] > 0.0
            hinge = np.flatnonzero(limit & (d.efc_id == m.joint(STOP).id))
            assert len(hinge) == 1
            d.efc_force[hinge] = gap[s]
        out = u.get_reward_dict({})
        return {
            "reward": out["dense"],
            "tracking": sum(w * out[f"r_{n}"] for n, w in u._step_weights.items()),
            "activation": out["effort_activation"],
            "stop": gap[s] * _share(m, STOP) if on_stop else 0.0,
        }


@pytest.fixture(params=PRESETS)
def standing(clip: str, request: pytest.FixtureRequest) -> Iterator[Any]:
    s = Standing(clip, request.param)
    yield s
    s.env.close()


def _slump(m: mujoco.MjModel) -> dict[str, float]:
    # just past the stop, so that MuJoCo makes its limit row
    lumbar = LUMBAR_EXTENSION * _share(m, LUMBAR)
    return {STOP: m.joint(STOP).range[0] - 1e-5, LUMBAR: lumbar}


def test_the_stop_does_not_undercut_the_muscles(standing: Standing) -> None:
    """At the slumped posture, load on the thoracic stop costs no less than the trunk
    activation that would carry it."""
    angles = _slump(standing.u.model)
    muscles, stop = standing.hold(angles, False), standing.hold(angles, True)
    assert stop["tracking"] == pytest.approx(muscles["tracking"], abs=1e-12)
    assert stop["stop"] > 1.0
    saved = stop["reward"] - muscles["reward"]
    assert saved <= 0.0, (
        f"the stop carries {stop['stop']:.1f} N m and saves {1e4 * saved:.1f}e-4 reward "
        "per step"
    )
