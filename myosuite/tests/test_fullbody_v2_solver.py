"""Solver defaults and coupling pass of ``myofullbody_v2`` (Job 1), on CPU.

The legacy explicit-damping configuration diverging is covered by the strict
xfail in ``test_fullbody_v2_p0_inertia.py``.
"""

from __future__ import annotations

import contextlib
import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import couplings
from myosuite.physics import elastic_muscle as em
from myosuite.tests.support.fullbody_v2_fixes import without_fixes

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")
joint_coupling = pytest.importorskip("myo_sim.physics.joint_coupling")

pytestmark = pytest.mark.tier2

DEFAULT = FullbodyV2SpecConfig()
RIGID = FullbodyV2SpecConfig.rigid()
_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)

# Bounds with ~2.5x margin over the Job 1 CPU measurement of the default build
# (2 s from the default pose 5 cm up: 1.8e-5 m / 2.4e-4 rad passive, 1.2e-5 m /
# 2.9e-4 rad with random excitation). With the passive_params pass on (Gate 3
# default): 1.8e-5 m / 2.8e-4 rad and 1.0e-5 m / 3.3e-5 rad. myo_sim's
# couplings give 2e-3 m / 1.8e-2 rad.
MAX_RESIDUAL_M = 5e-5
MAX_RESIDUAL_RAD = 7.5e-4


def _rollout(model: mujoco.MjModel, excite: bool, seconds: float = 2.0) -> dict:
    """Peak |qvel| and joint-equality residuals from the default pose raised 5 cm."""
    with contextlib.ExitStack() as stack:
        if em.has_elastic_muscles(model):
            stack.enter_context(em.install_cpu_callbacks())
        return _run(model, excite, seconds)


def _run(model: mujoco.MjModel, excite: bool, seconds: float) -> dict:
    data = mujoco.MjData(model)
    c = joint_coupling.JointCouplings.from_model(model)
    q = model.qpos0.copy()
    q[2] += 0.05
    joint_coupling.project_joint_couplings(c, q)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    em.initialize_fiber_lengths(model, data)
    mujoco.mj_forward(model, data)
    slide = np.array(
        [int(model.jnt_type[j]) == _SLIDE for j in model.eq_obj1id], dtype=bool
    )
    rng = np.random.default_rng(0)
    out = {"qvel": 0.0, "m": 0.0, "rad": 0.0}
    for step in range(int(round(seconds / model.opt.timestep))):
        if excite and step % 25 == 0:
            data.ctrl[:] = rng.uniform(0.0, 1.0, model.nu)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qvel)):
            out["qvel"] = np.inf
            return out
        out["qvel"] = max(out["qvel"], float(np.abs(data.qvel).max()))
        rows = np.flatnonzero(data.efc_type[: data.nefc] == _EQ)
        res, ids = np.abs(data.efc_pos[rows]), data.efc_id[rows]
        out["m"] = max(out["m"], float(res[slide[ids]].max(initial=0.0)))
        out["rad"] = max(out["rad"], float(res[~slide[ids]].max(initial=0.0)))
    return out


@pytest.mark.parametrize(
    ("anatomy", "n"),
    # the default's lumbar and thoracic couplings add 35 joint equalities
    [(False, 51), (True, 86)],
    ids=["without_anatomy_fixes", "default"],
)
def test_pass_sets_only_joint_equality_solref(anatomy: bool, n: int) -> None:
    cfg = DEFAULT if anatomy else without_fixes()
    before = build_fullbody_v2_spec(
        dataclasses.replace(cfg, fix_couplings=False)
    ).compile()
    after = build_fullbody_v2_spec(cfg).compile()
    joint = before.eq_type == int(mujoco.mjtEq.mjEQ_JOINT)
    assert joint.sum() == n
    np.testing.assert_array_equal(before.eq_solref[joint], [couplings.BASE_SOLREF] * n)
    np.testing.assert_array_equal(
        after.eq_solref[joint], [(cfg.coupling_timeconst, 1.0)] * n
    )
    np.testing.assert_array_equal(before.eq_solimp, after.eq_solimp)
    np.testing.assert_array_equal(before.eq_data, after.eq_data)
    np.testing.assert_array_equal(before.jnt_range, after.jnt_range)
    np.testing.assert_array_equal(before.jnt_limited, after.jnt_limited)


def test_pass_is_idempotent_and_checks_its_input() -> None:
    spec = myo_sim.load_spec("myofullbody")
    once = scaling.model_digest(couplings.apply(spec.copy(), DEFAULT).compile())
    twice = couplings.apply(couplings.apply(spec.copy(), DEFAULT), DEFAULT)
    assert scaling.model_digest(twice.compile()) == once
    spec.equalities[0].solref = [0.05, 2.0]
    with pytest.raises(ValueError, match="revisit"):
        couplings.apply(spec, DEFAULT)


def test_config_rejects_non_positive_timeconst() -> None:
    with pytest.raises(ValueError, match="coupling_timeconst"):
        FullbodyV2SpecConfig(coupling_timeconst=0.0)


@pytest.fixture(scope="module", params=["default", "rigid"])
def default_model(request: pytest.FixtureRequest) -> mujoco.MjModel:
    cfg = DEFAULT if request.param == "default" else RIGID
    return em.compile_spec(build_fullbody_v2_spec(cfg))


PCSA_KNEE_RESIDUAL = pytest.mark.xfail(
    strict=True,
    reason="g94: default (ref_male_pcsa) passive drop: knee_angle_beta_translation2_r/l "
    "coupling residual 5.93e-5 m at t = 0.49 s against 5e-5 m; 4.55e-5 m "
    "(knee_angle_translation2_l) with ref_male_calf_elastic on the same geometry",
)


@pytest.mark.parametrize("excite", [False, True], ids=["passive_drop", "excitation"])
def test_default_is_stable_with_small_coupling_residual(
    request: pytest.FixtureRequest, default_model: mujoco.MjModel, excite: bool
) -> None:
    if request.node.callspec.params["default_model"] == "default" and not excite:
        request.applymarker(PCSA_KNEE_RESIDUAL)
    out = _rollout(default_model, excite)
    assert out["qvel"] < 50.0
    assert out["m"] < MAX_RESIDUAL_M
    assert out["rad"] < MAX_RESIDUAL_RAD


def test_myo_sim_couplings_exceed_the_bound() -> None:
    """The bound above is one the pass is needed for (a known-bad mutation fails it)."""
    model = em.compile_spec(
        build_fullbody_v2_spec(dataclasses.replace(DEFAULT, fix_couplings=False))
    )
    out = _rollout(model, excite=False)
    assert out["m"] > 5 * MAX_RESIDUAL_M
    assert out["rad"] > 5 * MAX_RESIDUAL_RAD
