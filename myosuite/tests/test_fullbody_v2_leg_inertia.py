"""Leg segment inertia of myofullbody_v2 against de Leva 1996, and the swing-phase demand.

The trained policies and the reference clip were reported to demand a third to a half of
AB06's terminal-swing hip extensor moment (Camargo et al. 2021). Recomputing the
subject's inverse dynamics showed most of that gap comes from the comparison (AB06's
gait2392 model has heavier distal legs than the v2 body, its moments were divided by
74.84 kg while the force plates weigh 78.1 kg, and AB06 lies at the top of the
population), not from the clip. What is a defect of the body is its leg inertia, which
follows no published anthropometry: the thigh holds 10.0 % of body mass (de Leva 14.16 %)
with its centre of mass at 0.484 of its length (0.4095), and the shank's radius of
gyration is 0.356 of its length (0.251). These assertions are strict expected failures
without ``enable_leg_inertia`` and pass with it. The option is on by default; here it is
compared on the body without the other anatomy fixes, which the clip was fitted to.

The data test checks the clip's own terminal-swing moments (87-100 % of the cycle,
inverse dynamics of the clip's kinematics, exact in swing without ground load) against
the subjects of two population sets (Scherpereel et al. 2023, 11 subjects, 1.2 m/s;
van der Zee et al. 2022, 9 subjects, 1.25 m/s).

de Leva P (1996) J Biomech 29(9):1223-1230, Table 4 (males).
"""

from __future__ import annotations

import dataclasses
import re

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.tests.support.fullbody_v2_fixes import without_fixes

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

DEFAULT = without_fixes()
OPTION = dataclasses.replace(DEFAULT, enable_leg_inertia=True)
ROW_MASS_SHIFT = pytest.mark.xfail(
    strict=True,
    reason="g94: fix_wrist_wraps adds two 1 g proximal-row bodies after the leg inertia "
    "pass, so on the default body the foot fraction is off de Leva's by -2.37e-5 "
    "(0.002 / 84.2667 kg) against 1e-9, and a second pass moves 43 body masses by up to "
    "2.4e-5 relative",
)
DE_LEVA_THIGH_MASS = 0.1416
"""Thigh mass over body mass (de Leva 1996, Table 4, males)."""
DE_LEVA_THIGH_COM = 0.4095
"""Thigh centre of mass from the hip joint centre, fraction of the hip-knee length."""
DE_LEVA_SHANK_GYRATION = 0.251
"""Shank sagittal radius of gyration, fraction of the knee-ankle joint-centre length."""
THIGH_MASS_TOL = 0.10
"""Relative tolerance on de Leva's thigh mass fraction (its population SD is about 8 %)."""
THIGH_COM_TOL = 0.03
"""Absolute tolerance on the thigh centre of mass (fraction of length)."""
SHANK_GYRATION_TOL = 0.15
"""Relative tolerance on the shank's sagittal radius of gyration."""


def _segment(model: mujoco.MjModel, root: str, distal: str) -> dict[str, float]:
    """Mass, centre of mass and sagittal radius of gyration of a body's subtree up to *distal*."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    r, stop = model.body(root).id, model.body(distal).id
    bodies = []
    for b in range(model.nbody):
        a = b
        while a > 0 and a not in (r, stop):
            a = model.body_parentid[a]
        if a == r:
            bodies.append(b)
    mass = float(model.body_mass[bodies].sum())
    com = (model.body_mass[bodies, None] * d.xipos[bodies]).sum(0) / mass
    inertia = np.zeros((3, 3))
    for b in bodies:
        R = d.ximat[b].reshape(3, 3)
        x = d.xipos[b] - com
        inertia += R @ np.diag(model.body_inertia[b]) @ R.T
        inertia += model.body_mass[b] * (x @ x * np.eye(3) - np.outer(x, x))
    axis = d.xaxis[model.joint(f"hip_flexion_{root[-1]}").id]
    prox, dist = d.xpos[r], d.xpos[stop]
    length = float(np.linalg.norm(dist - prox))
    return {
        "mass_fraction": mass / float(model.body_subtreemass[0]),
        "com_fraction": float((com - prox) @ (dist - prox) / length**2),
        "gyration": float(np.sqrt(axis @ inertia @ axis / mass) / length),
    }


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {
        "default": build_fullbody_v2_spec(DEFAULT).compile(),
        "leg_inertia": build_fullbody_v2_spec(OPTION).compile(),
        "anatomy": build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile(),
    }


CONFIGS = {"leg_inertia": OPTION, "anatomy": FullbodyV2SpecConfig()}


def _check_thigh_mass(model: mujoco.MjModel) -> None:
    for side in "rl":
        frac = _segment(model, f"femur_{side}", f"tibia_{side}")["mass_fraction"]
        assert abs(frac / DE_LEVA_THIGH_MASS - 1) <= THIGH_MASS_TOL, (
            f"thigh mass fraction {frac:.4f} vs de Leva {DE_LEVA_THIGH_MASS}"
        )


def _check_thigh_com(model: mujoco.MjModel) -> None:
    for side in "rl":
        c = _segment(model, f"femur_{side}", f"tibia_{side}")["com_fraction"]
        assert abs(c - DE_LEVA_THIGH_COM) <= THIGH_COM_TOL, (
            f"thigh centre of mass at {c:.3f} of its length vs de Leva {DE_LEVA_THIGH_COM}"
        )


def _check_shank_gyration(model: mujoco.MjModel) -> None:
    for side in "rl":
        g = _segment(model, f"tibia_{side}", f"talus_{side}")["gyration"]
        assert abs(g / DE_LEVA_SHANK_GYRATION - 1) <= SHANK_GYRATION_TOL, (
            f"shank sagittal radius of gyration {g:.3f} of its length vs de Leva "
            f"{DE_LEVA_SHANK_GYRATION}"
        )


CHECKS = (_check_thigh_mass, _check_thigh_com, _check_shank_gyration)


@pytest.mark.xfail(
    strict=True,
    reason="myo_sim leg inertia: thigh 10.0 % of body mass vs de Leva 14.16 %",
)
def test_default_thigh_mass_fraction_matches_de_leva(models) -> None:
    _check_thigh_mass(models["default"])


@pytest.mark.xfail(
    strict=True,
    reason="myo_sim thigh centre of mass at 0.484 of its length vs de Leva 0.4095",
)
def test_default_thigh_com_matches_de_leva(models) -> None:
    _check_thigh_com(models["default"])


@pytest.mark.xfail(
    strict=True,
    reason="myo_sim shank radius of gyration 0.356 of its length vs de Leva 0.251",
)
def test_default_shank_gyration_matches_de_leva(models) -> None:
    _check_shank_gyration(models["default"])


@pytest.mark.parametrize(
    "check", CHECKS, ids=lambda f: f.__name__.removeprefix("_check_")
)
def test_option_matches_de_leva(models, check) -> None:
    check(models["leg_inertia"])


def test_option_keeps_total_mass_and_kinematics(models) -> None:
    a, b = models["default"], models["leg_inertia"]
    np.testing.assert_allclose(b.body_subtreemass[0], a.body_subtreemass[0], rtol=1e-12)
    for f in ("jnt_pos", "jnt_axis", "jnt_range", "body_pos", "body_quat", "geom_size",
              "geom_pos", "eq_data", "actuator_lengthrange", "actuator_gainprm"):  # fmt: skip
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f), err_msg=f)


BODIES = ("leg_inertia", pytest.param("anatomy", marks=ROW_MASS_SHIFT))


@pytest.mark.parametrize("body", BODIES)
def test_option_trunk_and_foot_fractions(models, body: str) -> None:
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    rows = {
        r["segment"]: r for r in fp.segment_mass_audit(models[body]).details["segments"]
    }
    assert abs(rows["trunk"]["rel_err_de_leva_male"]) < 0.03
    for side in "rl":
        assert abs(rows[f"foot_{side}"]["rel_err_de_leva_male"]) < 1e-9


@pytest.mark.parametrize("body", BODIES)
def test_option_is_idempotent(models, body: str) -> None:
    from myosuite.core.fullbody_v2 import leg_inertia  # noqa: PLC0415

    cfg = CONFIGS[body]
    twice = leg_inertia.apply(build_fullbody_v2_spec(cfg), cfg).compile()
    once = models[body]
    np.testing.assert_allclose(twice.body_mass, once.body_mass, rtol=1e-12)
    np.testing.assert_allclose(
        twice.body_inertia, once.body_inertia, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(twice.body_ipos, once.body_ipos, atol=1e-12)


def test_option_on_by_default_and_off_in_rigid() -> None:
    assert FullbodyV2SpecConfig().enable_leg_inertia
    assert not FullbodyV2SpecConfig.rigid().enable_leg_inertia


def test_option_leaves_the_neck_out_of_the_trunk(models) -> None:
    """With ``enable_neck`` the cervical bodies are head and neck, not trunk: the pass
    keeps their mass, and every segment's mass is the one without the neck."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    neck = build_fullbody_v2_spec(
        dataclasses.replace(DEFAULT, enable_neck=True)
    ).compile()
    both = build_fullbody_v2_spec(
        dataclasses.replace(OPTION, enable_neck=True)
    ).compile()
    cerv = [b for b in range(neck.nbody) if re.fullmatch(r"cerv\d", neck.body(b).name)]
    assert len(cerv) == 7
    np.testing.assert_allclose(
        both.body_mass[cerv].sum(), neck.body_mass[cerv].sum(), rtol=1e-12
    )

    def masses(m: mujoco.MjModel) -> dict[str, float]:
        return {
            s: float(sum(m.body(n).mass[0] for n in names))
            for s, names in fp.body_segments(m).items()
        }

    got, want = masses(both), masses(models["leg_inertia"])
    assert got.keys() == want.keys()
    for s, v in want.items():
        np.testing.assert_allclose(got[s], v, rtol=1e-9, err_msg=s)


def test_option_passive_rollout_is_finite(models) -> None:
    m = models["leg_inertia"]
    d = mujoco.MjData(m)
    for _ in range(250):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()


# --------------------------------------------------------------------------- swing demand


def _clip_terminal_swing(model: mujoco.MjModel) -> dict[str, float]:
    """Terminal-swing (87-100 %) right hip and knee moments [N m/kg] of the AB06 1.25 m/s clip."""
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    root = biomech_refs_root() / "clips" / "camargo2021"
    paths = [p for p in sorted(root.glob("myofullbody_v2-*/AB06_treadmill_speed125.npz"))
             if read_refit_meta(p)["model_variant"] == "myofullbody_v2"]  # fmt: skip
    assert paths, f"no AB06 1.25 m/s clip of myofullbody_v2 under {root}"
    meta = read_refit_meta(paths[0])
    with np.load(paths[0]) as f:
        q, rate = np.array(f["qpos"]), float(f["frequency"])
    dt = 1.0 / rate
    v = np.zeros((len(q), model.nv))
    for k in range(len(q)):
        a, b = max(k - 1, 0), min(k + 1, len(q) - 1)
        mujoco.mj_differentiatePos(model, v[k], (b - a) * dt, q[a], q[b])
    v = jk.lowpass(v, rate, 6.0)
    tau = jk.kinematic_inverse_dynamics(model, q, v, dt, {})
    t = dt * np.arange(len(q))
    hs = np.asarray(meta["gait_events_s"]["right_heel_strike"])
    cyc = np.stack([hs[:-1], hs[1:]], 1)
    couplings = JointCouplings.from_model(model)
    out = {}
    for name in ("hip_flexion", "knee_angle"):
        g = jk.coordinate_basis(
            couplings, q, model.joint(f"{name}_r").dofadr[0], model.nv
        )
        m = (tau * g).sum(1) / model.body_subtreemass[0]
        out[name] = float(jk.cycle_average(m, t, cyc)[0].mean(0)[87:].mean())
    return out


@pytest.fixture(scope="module")
def population_terminal_swing() -> dict[str, np.ndarray]:
    """Per-subject terminal-swing hip and knee moments of Scherpereel 1.2 m/s and van der Zee 1.25 m/s."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import scherpereel2023, vanderzee2022  # noqa: PLC0415

    refs = biomech_refs_root()
    vroot = vanderzee2022.dataset_root(refs)
    sets = (
        scherpereel2023.read_task(
            scherpereel2023.dataset_root(refs), "normal_walk_1_1-2"
        ),
        vanderzee2022.read_trials(vroot, vanderzee2022.preferred_trials(vroot, 1.25)),
    )
    return {
        c: np.concatenate(
            [kc.subject_means("moment", c)[0][:, 87:].mean(1) for kc in sets]
        )
        for c in ("hip_flexion", "knee_angle")
    }


@pytest.mark.biomech_refs(
    "clips/camargo2021",
    "gait/scherpereel2023",
    "gait/vanderzee2022",
)
@pytest.mark.parametrize("body", ["default", "leg_inertia"])
def test_clip_terminal_swing_demand_within_population(
    models, population_terminal_swing, body
) -> None:
    got = _clip_terminal_swing(models[body])
    for c, v in got.items():
        pop = population_terminal_swing[c]
        assert pop.min() <= v <= pop.max(), (
            f"{body} clip {c} terminal-swing moment {v:+.3f} N m/kg outside the "
            f"{len(pop)} subjects' range [{pop.min():+.3f}, {pop.max():+.3f}]"
        )
