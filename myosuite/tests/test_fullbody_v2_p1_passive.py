"""P1.5 passive joint-parameter pass: damping, armature and limit rules, contact stability."""

from __future__ import annotations

import contextlib
import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import passive_params as pp
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.physics import elastic_muscle as em

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")
joint_coupling = pytest.importorskip("myo_sim.physics.joint_coupling")

pytestmark = pytest.mark.tier2

ON = FullbodyV2SpecConfig.rigid(segment_passive_params=True)
OFF = dataclasses.replace(ON, segment_passive_params=False)
NO_LIGS = dataclasses.replace(ON, enable_ligaments=False)

EXPLICIT_RESCALED = {"shoulder_rot"}
"""Joints whose myo_sim damping alone limits explicit Euler below 4 ms once their
armature follows the rule: ``shoulder_rot``, co-axial with ``elv_angle`` while the
arm hangs."""

MYO_SIM_FLOOR = {"ankle_angle", "subtalar_angle", "mtp_angle", "hip_rotation"}
"""Light leg DoFs that keep myo_sim's armature (0.01) over 5% of their inertia."""

PROPORTIONAL = {"hip_flexion", "knee_angle", "flex_extension", "elv_angle"}
"""DoFs whose 5% term exceeds myo_sim's armature."""

MAX_QVEL = 35.0
"""Peak |qvel| [rad/s] bound of the stability rollouts. Measured with the pass on:
12-22 rad/s from the contact poses (5 excitation seeds, all three integrators),
19-21 on the 5 s passive drop and 21-25 under 5 s of random excitation; the pass
off gives the same within ~1 rad/s. The 5% rule without myo_sim's floor reached
77 (Euler, standing)."""


def _base(name: str) -> str:
    return name[:-2] if name.endswith(("_r", "_l")) else name


def _zero_armature(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    spec = build_fullbody_v2_spec(cfg)
    for joint in spec.joints:
        joint.armature = 0.0
    return spec.compile()


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {
        "off": build_fullbody_v2_spec(OFF).compile(),
        "on": build_fullbody_v2_spec(ON).compile(),
    }


# ------------------------------------------------------------------------ rules


def test_passive_parameter_rules(models) -> None:
    m, base = models["on"], models["off"]
    armature = {
        base.joint(j).name: float(base.dof_armature[base.jnt_dofadr[j]])
        for j in range(base.njnt)
    }
    params = pp.passive_parameters(_zero_armature(OFF), armature)
    inertia = pp.segment_inertia(base)
    dep = {m.joint(j).name for j in pp.dependent_joints(m)}
    rules: dict[str, set[str]] = {}
    for name, (b, a, rule) in params.items():
        rules.setdefault(rule, set()).add(name)
        dof = m.joint(name).dofadr[0]
        assert m.dof_damping[dof] == pytest.approx(b, rel=1e-9, abs=1e-15), name
        assert m.dof_armature[dof] == pytest.approx(a, rel=1e-9), name
        assert a == pytest.approx(
            max(pp.ARMATURE_FRACTION * inertia[name], armature[name]), rel=1e-6
        )
        if rule == "dependent":
            assert b == 0.0
        elif rule == "cited":
            assert b == pp.CITED_DAMPING[_base(name)].value
        elif rule == "base":
            assert b == base.dof_damping[base.joint(name).dofadr[0]]
    assert rules["dependent"] == dep
    assert {_base(n) for n in rules["explicit"]} == EXPLICIT_RESCALED
    assert {_base(n) for n in rules["cited"]} == set(pp.CITED_DAMPING)
    for c in pp.CITED_DAMPING.values():
        assert c.citation and c.status in lp.STATUSES and c.note


def test_armature_keeps_myo_sim_floor_on_light_dofs(models) -> None:
    m, base = models["on"], models["off"]
    for side in ("r", "l"):
        for stem in MYO_SIM_FLOOR:
            d = m.joint(f"{stem}_{side}").dofadr[0]
            assert m.dof_armature[d] == base.dof_armature[d] == 0.01, stem
        for stem in PROPORTIONAL:
            name = stem if stem == "flex_extension" else f"{stem}_{side}"
            d = m.joint(name).dofadr[0]
            assert m.dof_armature[d] > base.dof_armature[d], stem
    assert np.all(m.dof_armature[6:] >= base.dof_armature[6:])


def _limit_stiffness(model: mujoco.MjModel, joint: str) -> float:
    """Moment per radian of overshoot [N m/rad] the limit of *joint* resists at ``qpos0``."""
    j = model.joint(joint).id
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    dof = model.jnt_dofadr[j]
    i_eff = 1.0 / np.linalg.inv(M)[dof, dof]
    tc, zeta = model.jnt_solref[j]
    dmax = model.jnt_solimp[j, 1]
    k = 1.0 / (dmax * max(tc, 2 * model.opt.timestep) * zeta) ** 2
    return float(i_eff * k * dmax / (1 - dmax))


def test_limit_parameters(models) -> None:
    m, base = models["on"], models["off"]
    names = set(pp.limit_joints(m))
    dep = pp.dependent_joints(m)
    assert {"flexion_r", "flexion_l", "mtp_angle_r", "knee_angle_l"} <= names
    for j in range(m.njnt):
        name = m.joint(j).name
        if name in names:
            np.testing.assert_array_equal(m.jnt_solref[j], pp.LIMIT_SOLREF)
            np.testing.assert_array_equal(m.jnt_solimp[j], pp.LIMIT_SOLIMP)
        else:
            assert j in dep or not m.jnt_limited[j] or m.jnt_type[j] != 3, name
            np.testing.assert_array_equal(m.jnt_solref[j], base.jnt_solref[j])
            np.testing.assert_array_equal(m.jnt_solimp[j], base.jnt_solimp[j])
    # The wrist holds a body-weight-scale moment (~50 N m) within 0.05 rad;
    # myo_sim's limit lets it through by 0.4 rad.
    for side in ("r", "l"):
        assert _limit_stiffness(m, f"flexion_{side}") > 50.0 / 0.05
        assert _limit_stiffness(base, f"flexion_{side}") < 50.0 / 0.3


def test_passive_pass_is_independent_of_ligaments(models) -> None:
    alone = build_fullbody_v2_spec(NO_LIGS).compile()
    np.testing.assert_array_equal(alone.dof_damping, models["on"].dof_damping)
    np.testing.assert_array_equal(alone.dof_armature, models["on"].dof_armature)


def test_passive_pass_is_idempotent() -> None:
    once = build_fullbody_v2_spec(ON)
    twice = pp.apply(build_fullbody_v2_spec(ON), ON)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_explicit_damping_step_limit(models) -> None:
    """The shoulder anti-phase mode no longer limits explicit damping to < 2 ms."""
    before, mode = pp.explicit_damping_step_limit(models["off"])
    after, _ = pp.explicit_damping_step_limit(models["on"])
    assert before < 1e-3 and "elv_angle" in mode
    # Each DoF alone clears EXPLICIT_MARGIN steps; coupled modes leave 3.9 ms.
    assert after > 1.5 * ON.sim_dt


# -------------------------------------------------------------------- stability


def _projected(model: mujoco.MjModel, qpos: np.ndarray, height: float) -> np.ndarray:
    """*qpos* with the joint couplings satisfied, lowest geom *height* above the floor."""
    q = qpos.copy()
    joint_coupling.project_joint_couplings(
        joint_coupling.JointCouplings.from_model(model), q
    )
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    geoms = np.flatnonzero((model.geom_bodyid > 0) & (model.geom_contype > 0))
    q[2] += height - float((data.geom_xpos[geoms, 2] - model.geom_rbound[geoms]).min())
    return q


def _peak_qvel(
    model: mujoco.MjModel, qpos: np.ndarray, seconds: float, hold: int | None
) -> float:
    """Peak |qvel| of a rollout from *qpos*; ``ctrl ~ U(0, 1)`` every *hold* steps."""
    with contextlib.ExitStack() as stack:
        if em.has_elastic_muscles(model):
            stack.enter_context(em.install_cpu_callbacks())
        return _rollout_peak(model, qpos, seconds, hold)


def _rollout_peak(
    model: mujoco.MjModel, qpos: np.ndarray, seconds: float, hold: int | None
) -> float:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    em.initialize_fiber_lengths(model, data)
    rng = np.random.default_rng(0)
    peak = 0.0
    for step in range(int(round(seconds / model.opt.timestep))):
        if hold and step % hold == 0:
            data.ctrl[:] = rng.uniform(0.0, 1.0, model.nu)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qvel)):
            return float("inf")
        peak = max(peak, float(np.abs(data.qvel).max()))
    assert data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
    return peak


def _pose(model: mujoco.MjModel, pose: str) -> np.ndarray:
    from myosuite.tests.test_fullbody_v2_p1_contacts import pose_qpos  # noqa: PLC0415

    return _projected(model, pose_qpos(model, pose), 0.01)


@pytest.mark.parametrize("integrator", ["euler", "implicitfast", "discrete"])
@pytest.mark.parametrize("pose", ["standing", "supine_arms_folded", "all_fours"])
def test_contact_poses_are_stable(integrator: str, pose: str) -> None:
    """Passive drop from the contact-test poses (couplings projected), excited."""
    model = build_fullbody_v2_spec(
        dataclasses.replace(ON, integrator=integrator)
    ).compile()
    assert _peak_qvel(model, _pose(model, pose), 2.0, hold=10) < MAX_QVEL


STANDING_WRIST_SPIKE = pytest.mark.xfail(
    strict=True,
    reason="g94: default body (ref_male_pcsa), standing pose, ctrl ~ U(0, 1): peak |qvel| "
    "38.6 (euler), 41.5 (implicitfast) rad/s on wrist flexion_l at t = 1.23 s against 35 "
    "(discrete 24.5 passes); with ref_male_calf_elastic 57.8, 48.8 and 35.5; 21.7 without "
    "the anatomy fixes; with one fix off (calf, euler) 22.1 (fix_wrist_range), "
    "24.6 (enable_arm_inertia), 21.7 (enable_deep_hip_rotators), 30.1 "
    "(enable_foot_intrinsics), 33.6-42.3 (hip capsule, spine and trunk fixes), "
    "55.9-61.6 (the others)",
)


def _default_cases() -> list:
    cases = []
    for body in ("without_fixes", "default"):
        for pose in ("standing", "supine_arms_folded", "all_fours"):
            for integrator in ("euler", "implicitfast", "discrete"):
                marks = (
                    STANDING_WRIST_SPIKE
                    if (body, pose) == ("default", "standing")
                    and integrator != "discrete"
                    else ()
                )
                cases.append(
                    pytest.param(
                        body,
                        pose,
                        integrator,
                        marks=marks,
                        id=f"{body}-{pose}-{integrator}",
                    )  # fmt: skip
                )
    return cases


@pytest.mark.parametrize(("body", "pose", "integrator"), _default_cases())
def test_default_contact_poses_are_stable(
    body: str, pose: str, integrator: str
) -> None:
    """The default body (elastic leg muscles, stepped with their callbacks), with and
    without its anatomy fixes, from the same poses."""
    from myosuite.tests.support.fullbody_v2_fixes import without_fixes  # noqa: PLC0415

    base = FullbodyV2SpecConfig() if body == "default" else without_fixes()
    cfg = dataclasses.replace(base, integrator=integrator)
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    assert _peak_qvel(model, _pose(model, pose), 2.0, hold=10) < MAX_QVEL


@pytest.mark.slow
@pytest.mark.parametrize("integrator", ["euler", "implicitfast", "discrete"])
@pytest.mark.parametrize("excite", [False, True], ids=["passive_drop", "excitation"])
def test_five_seconds_are_stable(integrator: str, excite: bool) -> None:
    model = build_fullbody_v2_spec(
        dataclasses.replace(ON, integrator=integrator)
    ).compile()
    q = _projected(model, model.qpos0, 0.05)
    assert _peak_qvel(model, q, 5.0, hold=25 if excite else None) < MAX_QVEL


def test_proportional_armature_alone_fails_the_bound() -> None:
    """Known-bad mutation: 5% of the inertia with a 1e-4 floor, myo_sim's armature dropped."""
    cfg = dataclasses.replace(ON, integrator="euler")
    model = build_fullbody_v2_spec(cfg).compile()
    inertia = pp.segment_inertia(_zero_armature(cfg))
    for name, i in inertia.items():
        model.dof_armature[model.joint(name).dofadr[0]] = max(
            pp.ARMATURE_FRACTION * i, 1e-4
        )
    assert _peak_qvel(model, _pose(model, "standing"), 2.0, hold=10) > MAX_QVEL
