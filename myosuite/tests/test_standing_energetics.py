# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Net metabolic power against the same body standing quietly.

Net walking power is measured as walking minus quiet standing; the scorer's
``net_vs_standing`` subtracts the body's own standing muscle power
(:func:`~myosuite.biomechanics.standing_energetics.standing_muscle_power`, static
optimisation of an upright posture) from its walking muscle power. The old ``net``
(muscle power + 1.2 - 1.4 W/kg) stays under its own name for comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics import metabolic_speed as ms
from myosuite.biomechanics.metabolics import EnergyModelCfg
from myosuite.biomechanics.standing_energetics import standing_muscle_power
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    compiled_body,
    resolve_model,
)

pytestmark = pytest.mark.tier2


@pytest.fixture(scope="module")
def standing() -> dict:
    return standing_muscle_power(compiled_body(resolve_model(V2_MODEL)))


@pytest.mark.biomech_refs(str(ca.HANDSFIELD_DOCX))
def test_standing_holds_the_posture(standing: dict) -> None:
    """The static optimisation balances gravity (residual, after re-linearising the
    tendon tensions, below 1 % of body weight in N or N m), carries the body weight on
    the feet and costs at least the heat-rate floor."""
    assert standing["residual_n"] < 0.01 * 84.3 * 9.81
    fz = sum(standing["ground_force_bw"].values())
    assert fz == pytest.approx(1.0, abs=1e-3)
    assert standing["umberger2010"] >= standing["floor_w_per_kg"] - 1e-9
    assert 0 < standing["mean_activation"] < 0.2


def _rollout(n: int = 60, m: int = 4) -> dict:
    rng = np.random.default_rng(0)
    t = np.arange(1, n + 1) * 0.02
    qpos = np.zeros((n, 3))
    qpos[:, 0] = 1.2 * t
    sh = (n, m)
    return {
        "time": t, "ctrl_dt": 0.02, "body_mass_kg": 70.0, "leg_length_m": 0.9,
        "terminated": False, "gait_cycles_r": np.array([[0.2, 0.6], [0.6, 1.0]]),
        "qpos_names": np.array(["root_px", "root_py", "root_pz"]), "qpos": qpos,
        "ref_qpos": qpos, "forward_axis": np.array([1.0, 0.0, 0.0]),
        "muscle_names": np.array([f"m{i}" for i in range(m)]),
        "excitation": rng.uniform(0, 1, sh), "activation": rng.uniform(0, 1, sh),
        "fiber_length": np.full(sh, 0.1), "fiber_velocity": rng.normal(0, 0.2, sh),
        "active_fiber_force": rng.uniform(0, 500, sh), "passive_fiber_force": np.zeros(sh),
        "active_force_length": np.ones(sh), "max_isometric_force": np.full(m, 1000.0),
        "optimal_fiber_length": np.full(m, 0.1), "max_contraction_velocity": np.full(m, 10.0),
    }  # fmt: skip


def test_net_vs_standing_is_walking_minus_standing() -> None:
    """``net_vs_standing`` = muscle power - the standing value; the old ``net`` is kept."""
    r = _rollout()
    stand = {"umberger2010": 0.5, "bhargava2004": 0.4}
    force = EnergyModelCfg(muscle_mass="force_over_tension")
    e = ms.rollout_energetics(r, 0.0, energy=force, standing_muscle_w_per_kg=stand)
    for name, s in stand.items():
        o = e[name]
        assert o["net_vs_standing_power_w_per_kg"] == pytest.approx(
            o["muscle_power_w_per_kg"] - s
        )
        assert o["net_power_w_per_kg"] == pytest.approx(
            o["muscle_power_w_per_kg"] + 1.2 - 1.4
        )
        assert o["net_vs_standing_cot_j_per_kg_m"] == pytest.approx(
            o["net_vs_standing_power_w_per_kg"] / e["speed_m_s"]
        )
    assert (
        "net_vs_standing_power_w_per_kg"
        not in ms.rollout_energetics(r, 0.0, energy=force)["umberger2010"]
    )


def _midfoot_muscles(m) -> list[str]:  # noqa: ANN001
    """Muscles with a moment about a midfoot or MTP joint in the standing posture."""
    import mujoco  # noqa: PLC0415

    from myosuite.biomechanics.standing_energetics import standing_posture  # noqa: PLC0415

    d = mujoco.MjData(m)
    d.qpos[:] = standing_posture(m)
    mujoco.mj_forward(m, d)
    moment = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz,
                            d.moment_rowadr, d.moment_colind)  # fmt: skip
    dofs = [m.jnt_dofadr[m.joint(f"{j}_{s}").id]
            for j in ("midfoot_angle", "mtp_angle") for s in "rl"]  # fmt: skip
    return [
        m.actuator(a).name for a in range(m.nu) if np.abs(moment[a, dofs]).max() > 1e-6
    ]


@pytest.mark.biomech_refs(str(ca.HANDSFIELD_DOCX))
def test_stands_on_its_forefoot(standing: dict) -> None:
    """In quiet standing each foot's forefoot and toes bear load and no muscle that crosses
    the arch or the toes is held at full activation: the forefoot carries about 28 % and
    the toes about 4 % of the load, with little intrinsic foot muscle activity (Cavanagh,
    Rodgers & Iiboshi 1987, Foot Ankle 7:262, 107 feet)."""
    m = compiled_body(resolve_model(V2_MODEL))
    f = standing["ground_force_bw"]
    for side in "rl":
        assert f[f"forefoot_{side}"] + f[f"toes_{side}"] > 0.0
    acts = standing["activations"]
    saturated = {n: acts[n] for n in _midfoot_muscles(m) if acts[n] > 0.99}
    assert not saturated, saturated
