"""P0.1 phantom-inertia pass: exact edit, mass-matrix effect and stability."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import inertia

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

# The P0.1 finding (explicit Euler unstable at 2 ms with the fix) is about
# myo_sim's joint damping, so the segment-scaled passive pass stays off here. The leg
# inertia pass scales every trunk body's mass and inertia (phantoms included) by the
# mass it moves to the legs, so it stays off too. The 50 rad/s bound was set with the
# ref_male_calf_elastic forces; ref_male_pcsa's stronger muscles reach 54.8 rad/s on the
# legacy solver under random excitation without diverging.
FIXED = FullbodyV2SpecConfig(
    segment_passive_params=False,
    enable_leg_inertia=False,
    strength_calibration="ref_male_calf_elastic",
)
DEFECT = dataclasses.replace(FIXED, fix_phantom_inertia=False)
_ROTATIONAL = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_BALL))


def _mass_matrix(model: mujoco.MjModel) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    return M


def _dof(model: mujoco.MjModel, joint: str) -> int:
    return int(model.joint(joint).dofadr[0])


@pytest.fixture(scope="module")
def models() -> tuple[mujoco.MjModel, mujoco.MjModel]:
    return (
        build_fullbody_v2_spec(DEFECT).compile(),
        build_fullbody_v2_spec(FIXED).compile(),
    )


def test_only_phantom_inertia_changes(models) -> None:
    before, after = models
    phantoms = [before.body(n).id for n in inertia.PHANTOM_BODIES]
    changed = np.flatnonzero(np.any(before.body_inertia != after.body_inertia, axis=1))
    assert sorted(changed) == sorted(phantoms)
    np.testing.assert_array_equal(before.body_inertia[phantoms], 1.0)
    np.testing.assert_array_equal(after.body_inertia[phantoms], inertia.FIXED_INERTIA)
    np.testing.assert_array_equal(before.body_mass, after.body_mass)
    np.testing.assert_array_equal(before.body_ipos, after.body_ipos)
    np.testing.assert_array_equal(before.body_iquat, after.body_iquat)


def test_pass_is_idempotent() -> None:
    once = inertia.apply(myo_sim.load_spec("myofullbody"), FIXED)
    twice = inertia.apply(inertia.apply(myo_sim.load_spec("myofullbody"), FIXED), FIXED)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_pass_raises_without_the_defect() -> None:
    spec = myo_sim.load_spec("myofullbody")
    spec.body("scapphant_l").inertia = [0.01, 0.01, 0.01]
    with pytest.raises(ValueError, match="scapphant_l"):
        inertia.apply(spec, FIXED)
    spec = myo_sim.load_spec("myofullbody")
    spec.body("humphant1_r").name = "renamed"
    with pytest.raises(ValueError, match="humphant1_r"):
        inertia.apply(spec, FIXED)


def test_mass_matrix_drops_by_one_per_phantom_in_subtree(models) -> None:
    """An isotropic inertia I adds I to M_ii of every rotational DoF above it.

    So each rotational DoF's diagonal falls by exactly (1 - 1e-4) kg m^2 per
    phantom body in its subtree, and nothing else in the diagonal moves.
    """
    before, after = models
    phantoms = {before.body(n).id for n in inertia.PHANTOM_BODIES}
    drop = np.diag(_mass_matrix(before)) - np.diag(_mass_matrix(after))
    expected = np.zeros(before.nv)
    for dof in range(before.nv):
        jnt = before.dof_jntid[dof]
        rotational = int(before.jnt_type[jnt]) in _ROTATIONAL or (
            int(before.jnt_type[jnt]) == int(mujoco.mjtJoint.mjJNT_FREE)
            and dof - before.jnt_dofadr[jnt] >= 3
        )
        if rotational:
            root = before.jnt_bodyid[jnt]
            n = 0
            for b in phantoms:
                while b > 0 and b != root:
                    b = before.body_parentid[b]
                n += b == root
            expected[dof] = n * (1.0 - inertia.FIXED_INERTIA)
    np.testing.assert_allclose(drop, expected, atol=1e-9)
    assert drop[_dof(before, "elv_angle_r")] == pytest.approx(2 * (1 - 1e-4))
    assert drop[_dof(before, "sternoclavicular_r2_r")] == pytest.approx(4 * (1 - 1e-4))


def _response(model: mujoco.MjModel, joint: str, tau: float = 1.0) -> np.ndarray:
    """Change of qacc (with the coupling equalities) from a torque on *joint*."""
    rest, pushed = mujoco.MjData(model), mujoco.MjData(model)
    pushed.qfrc_applied[_dof(model, joint)] = tau
    mujoco.mj_forward(model, rest)
    mujoco.mj_forward(model, pushed)
    return pushed.qacc - rest.qacc


@pytest.mark.parametrize(
    ("joint", "min_ratio"),
    [
        # M_ii 2.01 -> 0.0125 (161x); the coupled shoulder1_r2 soaks some up.
        ("elv_angle_r", 50.0),
        # M_ii 1.43 -> 0.43 (3.3x); the 8 coupled clavicle/scapula DoFs each shed
        # 1-4 kg m^2, so the constrained response grows by more.
        ("shoulder_elv_r", 3.0),
    ],
)
def test_shoulder_accelerates_faster(models, joint: str, min_ratio: float) -> None:
    before, after = models
    dof = _dof(before, joint)
    a_before = _response(before, joint)[dof]
    a_after = _response(after, joint)[dof]
    assert a_before > 0 and a_after > 0
    assert a_after / a_before > min_ratio


def _rollout(model: mujoco.MjModel, excite: bool, seconds: float = 2.0) -> float:
    """Largest |qvel| over a rollout from the default pose (inf on non-finite state)."""
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    peak = 0.0
    for step in range(int(round(seconds / model.opt.timestep))):
        if excite and step % 10 == 0:
            data.ctrl[:] = rng.uniform(0.0, 1.0, model.nu)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qvel)):
            return np.inf
        peak = max(peak, float(np.abs(data.qvel).max()))
        if peak > 1e3:
            return peak
    assert data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
    return peak


_LEGACY_BLOWUP = pytest.mark.xfail(
    strict=True,
    reason=(
        "Known finding: with the fix, explicit Euler without EULERDAMP is unstable "
        "at 2 ms. elv_angle and shoulder1_r2 rotate about the same axis, so their "
        "anti-phase mode moves only humphant1 (now 1e-4 kg m^2) against 2 x 1.05 "
        "N m s/rad of explicit joint damping: dt limit ~0.25 ms. The 1 kg m^2 "
        "phantom inertia was masking it."
    ),
)


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(
            FIXED.with_legacy_solver(), id="legacy_euler", marks=_LEGACY_BLOWUP
        ),
        pytest.param(dataclasses.replace(FIXED, integrator="euler"), id="euler"),
        pytest.param(
            dataclasses.replace(FIXED, integrator="implicitfast"), id="implicitfast"
        ),
        pytest.param(FIXED, id="discrete"),
    ],
)
@pytest.mark.parametrize("excite", [False, True], ids=["passive", "excitation"])
def test_fixed_model_is_stable(cfg: FullbodyV2SpecConfig, excite: bool) -> None:
    assert cfg.sim_dt == 0.002
    model = build_fullbody_v2_spec(cfg).compile()
    assert _rollout(model, excite) < 50.0


@pytest.mark.parametrize("excite", [False, True], ids=["passive", "excitation"])
def test_legacy_euler_is_stable_with_the_defect(excite: bool) -> None:
    model = build_fullbody_v2_spec(DEFECT.with_legacy_solver()).compile()
    assert _rollout(model, excite) < 50.0
