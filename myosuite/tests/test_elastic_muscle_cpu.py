"""CPU tests of the elastic-tendon muscle (pure model, MuJoCo user callbacks, physiology)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.physics import elastic_muscle as em

pytestmark = pytest.mark.tier1

OSIM = Path(
    "$MYOSUITE_BIOMECH_REFS/opensim_models/rajagopal2016/Rajagopal2016.osim"
)
# Agonist (heel side), antagonist (toe side), and a short-tendon rigid muscle on the heel side.
PAIR = ("soleus_r", "tibant_r", "glmax1_r")
VALIDATION = ("soleus_r", "gasmed_r", "tibant_r", "vaslat_r", "glmax1_r")
SUBSTEPS = 8
DT = 0.002

# Rajagopal 2016 values (Rajagopal2016.osim), used when the OpenSim file is not available.
_RAJAGOPAL = {
    #           F_max,   l_opt,  l_ts,   alpha_0
    "soleus_r": (6194.84, 0.0440, 0.27676, 0.38143),
    "gasmed_r": (3116.0, 0.0510, 0.39870, 0.16600),
    "tibant_r": (1227.0, 0.0683, 0.24050, 0.19500),
    "vaslat_r": (5149.0, 0.0994, 0.22060, 0.25300),
    "glmax1_r": (984.0, 0.1470, 0.04880, 0.35400),
}


def rajagopal_params(
    names: tuple[str, ...], **overrides: float
) -> em.ElasticMuscleParams:
    """Rajagopal 2016 parameters (fiber damping 0.1, passive strain 0.7, as in the .osim)."""
    kw = {"passive_fiber_strain": 0.7, "substeps": SUBSTEPS, **overrides}
    if OSIM.exists():
        return em.params_from_opensim(OSIM, names, **kw)
    rows = np.array([_RAJAGOPAL[n] for n in names])
    return em.ElasticMuscleParams.create(
        rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], fiber_damping=0.1, **kw
    )


def build_spec(
    params: em.ElasticMuscleParams,
    sides: tuple[int, ...] = (-1, 1, -1),
    integrator: str = "Euler",
    wrap: bool = False,
    elastic: bool = True,
    dt: float = DT,
    nworld_copies: int = 1,
) -> mujoco.MjSpec:
    """1-DoF ankle-like hinge driven by muscles on spatial tendons.

    Muscle ``k`` runs from a fixed site straight above its insertion on the foot, at
    ``x = side * 0.04`` (moment arm 4 cm). The tendon length at ``q = 0`` is
    ``l_opt cos(alpha_0) + 1.01 l_ts``. With ``wrap`` the first muscle wraps over a fixed
    cylinder at the joint axis. ``nworld_copies`` replicates the actuators (for cost tests).
    """
    n = len(params)
    r = 0.04
    sites_world, sites_foot, tendons, acts = [], [], [], []
    wrap_xml = ""
    if wrap:
        wrap_xml = '<geom name="pulley" type="cylinder" size="0.03 0.02" euler="90 0 0" contype="0" conaffinity="0"/>'
        wrap_xml += '<site name="side" pos="-0.06 0 0"/>'
    for c in range(nworld_copies):
        for k in range(n):
            side = sides[k % len(sides)]
            length = float(
                params.l_opt[k] * np.cos(params.alpha_0[k]) + 1.01 * params.l_ts[k]
            )
            name = f"m{k}_{c}"
            ins = (side * r, 0.0, 0.0)
            if wrap and k == 0:
                ins = (-0.02, 0.0, -0.06)
                length -= 0.06
            sites_world.append(
                f'<site name="o_{name}" pos="{side * r + (-0.005 if wrap and k == 0 else 0)} 0 {length:.6f}"/>'
            )
            sites_foot.append(
                f'<site name="i_{name}" pos="{ins[0]} {ins[1]} {ins[2]}"/>'
            )
            path = f'<site site="o_{name}"/>'
            if wrap and k == 0:
                path += '<geom geom="pulley" sidesite="side"/>'
            path += f'<site site="i_{name}"/>'
            tendons.append(f'<spatial name="t_{name}">{path}</spatial>')
            acts.append(
                f'<muscle name="{name}" tendon="t_{name}" force="{params.f_max[k]:.3f}" '
                f'lengthrange="{0.5 * length:.6f} {1.5 * length:.6f}"/>'
            )
    xml = f"""
<mujoco>
  <option timestep="{dt}" integrator="{integrator}"><flag energy="enable" contact="disable"/></option>
  <worldbody>
    {wrap_xml}
    {"".join(sites_world)}
    <body name="foot">
      <joint name="ankle" type="hinge" axis="0 1 0" armature="0.5"/>
      <geom type="capsule" fromto="-0.05 0 0 0.2 0 0" size="0.03" mass="2"/>
      {"".join(sites_foot)}
    </body>
  </worldbody>
  <tendon>{"".join(tendons)}</tendon>
  <actuator>{"".join(acts)}</actuator>
</mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    if elastic:
        names = [f"m{k}_{c}" for c in range(nworld_copies) for k in range(n)]
        em.convert_spec_muscles(
            spec, names, params.select(np.tile(np.arange(n), nworld_copies))
        )
    return spec


@pytest.fixture
def callbacks() -> Iterator[em.CallbackHandle]:
    handle = em.install_cpu_callbacks()
    try:
        yield handle
    finally:
        handle.restore()


def make_model(
    params: em.ElasticMuscleParams, **kw: object
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = em.compile_spec(build_spec(params, **kw))
    data = mujoco.MjData(model)
    return model, data


def reset_equilibrium(
    model: mujoco.MjModel, data: mujoco.MjData, act: float, qpos: float = 0.0
) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[0] = qpos
    ids = em.elastic_actuator_ids(model)
    data.act[model.actuator_actadr[ids] + 1] = act
    data.ctrl[:] = act
    mujoco.mj_forward(model, data)
    em.initialize_fiber_lengths(model, data)
    mujoco.mj_forward(model, data)


def muscle_elastic_energy(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Tendon plus passive-fiber strain energy of all elastic muscles [J]."""
    p = em.ElasticMuscleParams.from_model(model)
    ids = em.elastic_actuator_ids(model)
    lm = np.where(
        p.rigid,
        em.rigid_fiber_length(data.actuator_length[ids], p),
        data.act[model.actuator_actadr[ids]],
    )
    lt = em.normalized_tendon_length(lm, data.actuator_length[ids], p)
    k = p.tendon_stiffness
    strain = np.maximum(lt - 1.0, 0.0)
    e_tendon = np.where(
        p.rigid, 0.0, em.C1 / k * (np.exp(k * strain) - 1.0) - em.C3 * strain
    )
    e0 = p.passive_fiber_strain
    offset = np.exp(em.KPE * (em.MIN_NORM_FIBER_LENGTH - 1.0) / e0)

    def prim(x: np.ndarray) -> np.ndarray:
        return (e0 / em.KPE * np.exp(em.KPE * (x - 1.0) / e0) - offset * x) / (
            np.exp(em.KPE) - offset
        )

    e_fiber = prim(lm) - prim(np.full_like(lm, em.MIN_NORM_FIBER_LENGTH))
    return float(np.sum(p.f_max * (p.l_ts * e_tendon + p.l_opt * e_fiber)))


# ---------------------------------------------------------------- curves and pure model


def test_curves_pass_through_design_points() -> None:
    """De Groote curve anchors documented in OpenSim's DeGrooteFregly2016Muscle."""
    assert em.active_force_length(np.array(1.0)) == pytest.approx(1.0, abs=1e-12)
    assert em.force_velocity(np.array(0.0)) == pytest.approx(1.0, abs=1e-12)
    assert em.force_velocity(np.array(-1.0)) == pytest.approx(0.0, abs=1e-12)
    assert em.passive_force_length(np.array(1.6), 0.6) == pytest.approx(1.0, abs=1e-12)
    assert em.passive_force_length(np.array(0.2), 0.6) == pytest.approx(0.0, abs=1e-12)
    k = em.ElasticMuscleParams.create(
        1.0, 1.0, 1.0, tendon_strain=0.049
    ).tendon_stiffness
    assert em.tendon_force_length(np.array(1.049), k) == pytest.approx(1.0, abs=1e-12)
    assert em.tendon_force_length(np.array(1.0), k) == pytest.approx(0.0, abs=1e-12)
    assert em.tendon_force_length(np.array(0.9), k) == 0.0
    x = np.linspace(0.3, 1.7, 41)
    for f, df, args in [
        (em.active_force_length, em.active_force_length_deriv, ()),
        (em.passive_force_length, em.passive_force_length_deriv, (0.7,)),
        (em.force_velocity, em.force_velocity_deriv, ()),
    ]:
        num = (f(x + 1e-6, *args) - f(x - 1e-6, *args)) / 2e-6
        np.testing.assert_allclose(df(x, *args), num, rtol=1e-6, atol=1e-6)


def test_tendon_curve_closed_form() -> None:
    """f_T = c1 exp(k (l - 1)) - c3 with k = ln(6) / e_T: at half strain f_T = 0.2 (sqrt(6) - 1)."""
    p = em.ElasticMuscleParams.create(1.0, 1.0, 1.0, tendon_strain=0.049)
    assert p.tendon_stiffness[0] == pytest.approx(np.log(6.0) / 0.049, rel=1e-12)
    half = em.tendon_force_length(np.array([1.0245]), p.tendon_stiffness)
    assert half[0] == pytest.approx(0.2 * (np.sqrt(6.0) - 1.0), rel=1e-12)


def test_pennated_tendon_force_isometric() -> None:
    """Rigid branch, a = 1, isometric, fiber at l: tendon force = F_max cos(alpha) (f_L + f_P).

    ``cos(alpha) = sqrt(1 - (sin(alpha_0) / l)^2)`` (constant-thickness pennation).
    """
    p = rajagopal_params(("soleus_r", "tibant_r"), rigid_tendon_ratio_cutoff=100.0)
    for lm in (0.8, 1.0, 1.2):
        cos = np.sqrt(1.0 - (np.sin(p.alpha_0) / lm) ** 2)
        lmt = lm * cos * p.l_opt + p.l_ts
        res = em.elastic_muscle_step(
            np.ones(2), np.ones(2), np.ones(2), lmt, np.zeros(2), DT, p
        )
        lm_arr = np.full(2, lm)
        expected = (
            p.f_max
            * cos
            * (em.active_force_length(lm_arr) + em.passive_force_length(lm_arr, 0.7))
        )
        np.testing.assert_allclose(-res.force, expected, rtol=1e-10)


def test_pennation_keeps_fiber_thickness_constant() -> None:
    p = rajagopal_params(VALIDATION)
    for lm in (0.6, 1.0, 1.4):
        cos = em.cos_pennation(np.full(len(p), lm), p)
        np.testing.assert_allclose(
            lm * np.sqrt(1.0 - cos**2), np.sin(p.alpha_0), rtol=1e-12
        )
    np.testing.assert_allclose(
        em.cos_pennation(np.ones(len(p)), p), np.cos(p.alpha_0), rtol=1e-12
    )
    # Clamp: the minimum fiber length keeps the pennation below max_pennation_rad.
    steep = em.ElasticMuscleParams.create(1.0, 1.0, 5.0, alpha_0=0.8)
    lm_min = steep.min_fiber_length[0]
    assert np.arcsin(np.sin(0.8) / lm_min) == pytest.approx(np.arccos(0.1), abs=1e-12)


def test_activation_matches_myo_sim_native_port() -> None:
    hill = pytest.importorskip("myo_sim.physics.hill_muscle")
    rng = np.random.default_rng(0)
    ctrl, act = rng.uniform(-0.2, 1.2, 200), rng.uniform(0, 1, 200)
    for smooth in (0.0, 0.3):
        prm = hill.MuscleParams(
            tau_act=np.full(200, 0.01),
            tau_deact=np.full(200, 0.04),
            tausmooth=np.full(200, smooth),
            act_limited=np.zeros(200, bool),
            act_range=np.zeros((200, 2)),
            length_range=np.zeros((200, 2)),
            acc0=np.ones(200),
            gain_prm=np.zeros((200, 9)),
            bias_prm=np.zeros((200, 9)),
        )
        ours = em.activation_rate(ctrl, act, 0.01, 0.04, smooth)
        np.testing.assert_allclose(
            ours, hill.muscle_activation_dot(ctrl, act, prm), rtol=1e-14
        )


def test_equilibrium_has_zero_fiber_velocity() -> None:
    p = rajagopal_params(VALIDATION)
    lmt = p.l_opt * np.cos(p.alpha_0) + 1.01 * p.l_ts
    for a in (0.0, 0.3, 1.0):
        lm = em.equilibrium_fiber_length(lmt, a, p)
        v = em.fiber_velocity(lm, lmt, np.full(len(p), a), p)
        assert np.all(np.abs(v[~p.rigid]) < 1e-9)
        res = em.elastic_muscle_step(
            lm, np.full(len(p), a), np.full(len(p), a), lmt, np.zeros(len(p)), DT, p
        )
        assert np.all(np.abs(res.fiber_rate[~p.rigid]) < 1e-8)


def _reference_force(
    p: em.ElasticMuscleParams, t: np.ndarray, lmt, act: np.ndarray, lm0: float
) -> np.ndarray:
    from scipy.integrate import solve_ivp

    def rhs(tt: float, y: np.ndarray) -> list[float]:
        a = np.interp(tt, t, act)
        return [
            p.v_max[0]
            * em.fiber_velocity(y[:1], np.array([lmt(tt)]), np.array([a]), p)[0]
        ]

    sol = solve_ivp(
        rhs,
        (0.0, t[-1]),
        [lm0],
        method="Radau",
        t_eval=t,
        rtol=1e-9,
        atol=1e-11,
        max_step=DT / 2,
    )
    return np.array(
        [
            em.tendon_force(sol.y[0, i : i + 1], np.array([lmt(ti)]), p)[0]
            for i, ti in enumerate(t)
        ]
    )


@pytest.mark.parametrize("name", ["soleus_r", "gasmed_r", "tibant_r", "vaslat_r"])
@pytest.mark.parametrize("scenario", ["isometric", "fast_sine"])
def test_substepped_update_matches_stiff_reference(name: str, scenario: str) -> None:
    """Backward-Euler substeps at 2 ms vs a Radau solve of the same continuous model.

    The reference uses the simulator's own (Euler) activation trajectory so the comparison
    isolates the fiber-length integrator. Bound: 1 % of F_max.
    """
    p = rajagopal_params((name,))
    l0 = float(p.l_opt[0] * np.cos(p.alpha_0[0]) + 1.01 * p.l_ts[0])
    amp = 0.0 if scenario == "isometric" else 0.2 * float(p.l_opt[0])
    freq = 5.0

    def lmt(t: float) -> float:
        return l0 + amp * np.sin(2 * np.pi * freq * t)

    def vmt(t: float) -> float:
        return amp * 2 * np.pi * freq * np.cos(2 * np.pi * freq * t)

    n = 200
    t = np.arange(n) * DT
    u = (
        np.where((t >= 0.05) & (t < 0.25), 1.0, 0.01)
        if scenario == "isometric"
        else np.ones(n)
    )
    a = np.array([u[0]])
    lm = em.equilibrium_fiber_length(np.array([lmt(0.0)]), a, p)
    lm0 = float(lm[0])
    forces, acts = [], []
    for k in range(n):
        res = em.elastic_muscle_step(
            lm, a, u[k : k + 1], np.array([lmt(t[k])]), np.array([vmt(t[k])]), DT, p
        )
        forces.append(-res.force[0])
        acts.append(a[0])
        lm = lm + DT * res.fiber_rate
        a = a + DT * res.activation_rate
    ref = _reference_force(p, t, lmt, np.array(acts), lm0)
    err = np.max(np.abs(np.array(forces) - ref)) / p.f_max[0]
    assert err < 0.01, f"{name} {scenario}: max force error {100 * err:.3f} % F_max"


def test_stiff_tendon_converges_to_rigid_branch() -> None:
    """Elastic force approaches the rigid branch as the tendon strain at F_max goes to zero.

    Constant MTU stretch velocity (so the linear MTU extrapolation inside a step is exact);
    the first 50 ms transient from the static initial state is excluded.
    """
    base = rajagopal_params(("soleus_r",))
    lmt0 = float(base.l_opt[0] * np.cos(base.alpha_0[0]) + base.l_ts[0])
    t = np.arange(150) * DT
    vmt = np.full(t.size, 0.5 * base.l_opt[0])
    lmt = lmt0 + vmt * t
    rigid = base.replace(rigid_tendon_ratio_cutoff=100.0)
    errors = []
    for strain in (0.049, 0.01, 0.002, 0.0005):
        out = {}
        for key, p in (
            ("elastic", base.replace(tendon_strain=strain)),
            ("rigid", rigid),
        ):
            a = np.ones(1)
            lm = em.equilibrium_fiber_length(lmt[:1], a, p)
            f = []
            for k in range(t.size):
                res = em.elastic_muscle_step(
                    lm, a, np.ones(1), lmt[k : k + 1], vmt[k : k + 1], DT, p
                )
                f.append(-res.force[0])
                lm = lm + DT * res.fiber_rate
            out[key] = np.array(f)[25:]
        errors.append(np.max(np.abs(out["elastic"] - out["rigid"])) / base.f_max[0])
    print(
        f"\nmax |elastic - rigid| / F_max for tendon strain 4.9/1/0.2/0.05 %: {np.round(errors, 4)}"
    )
    assert all(b < a for a, b in zip(errors, errors[1:], strict=False)), errors
    assert errors[-1] < 0.01, errors


def test_quantify_rigid_branch_vs_native_mujoco_curves() -> None:
    """The rigid branch uses De Groote curves; MuJoCo's native muscle uses its bump curves.

    With matched F_max, l_opt, l_ts, v_max and no pennation/damping both give F_max at
    optimal length and zero velocity; elsewhere they differ by the curve shapes. The
    measured differences are printed and bounded loosely (curve families, not a bug).
    """
    hill = pytest.importorskip("myo_sim.physics.hill_muscle")
    lm = np.linspace(0.5, 1.5, 101)
    v = np.linspace(-0.9, 0.9, 101)
    r0, r1 = 0.75, 1.05
    prm = np.array([r0, r1, 1.0, 200.0, 0.5, 1.6, 10.0, 1.3, 1.2])
    lr = np.array([r0, r1])
    params = hill.MuscleParams(
        tau_act=np.ones(1),
        tau_deact=np.ones(1),
        tausmooth=np.zeros(1),
        act_limited=np.zeros(1, bool),
        act_range=np.zeros((1, 2)),
        length_range=lr[None],
        acc0=np.ones(1),
        gain_prm=prm[None],
        bias_prm=prm[None],
    )
    native_fl = -hill.muscle_gain(lm, np.zeros_like(lm), params)
    native_fv = -hill.muscle_gain(np.ones_like(v), v * 10.0 * 1.0, params)
    native_fp = -hill.muscle_bias(lm, params)
    d_fl = np.max(np.abs(native_fl - em.active_force_length(lm)))
    d_fv = np.max(np.abs(native_fv - em.force_velocity(v)))
    d_fp = np.max(np.abs(native_fp - em.passive_force_length(lm, 0.7)))
    print(
        f"\nmax |native - DeGroote| (normalized): f_L {d_fl:.3f}, f_V {d_fv:.3f}, f_P {d_fp:.3f}"
    )
    assert native_fl[50] == pytest.approx(1.0) and em.active_force_length(
        lm[50]
    ) == pytest.approx(1.0)
    assert d_fl < 0.4 and d_fv < 0.6 and d_fp < 1.5


# ---------------------------------------------------------------- MuJoCo calling conventions


def test_python_callbacks_block_compiling_user_actuators() -> None:
    """Documents a MuJoCo 4.1 binding limitation the installer works around."""
    spec_xml = build_spec(rajagopal_params(PAIR)).to_xml()
    handle = em.install_cpu_callbacks()
    try:
        with pytest.raises(ValueError, match="Python exception"):
            mujoco.MjModel.from_xml_string(spec_xml)
        model = em.compile_spec(mujoco.MjSpec.from_string(spec_xml))
        assert em.elastic_actuator_ids(model).size == 3
    finally:
        handle.restore()


def test_actdim2_callback_convention_and_force_composition(
    callbacks: em.CallbackHandle,
) -> None:
    p = rajagopal_params(PAIR)
    model, data = make_model(p)
    reset_equilibrium(model, data, 0.4)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    # MuJoCo composes force = gain * act[last] + bias with the cached gain/bias.
    gain, bias = np.asarray(callbacks.engine.cache[data][:2])
    np.testing.assert_allclose(
        data.actuator_force[ids], gain[ids] * data.act[adr + 1] + bias[ids], rtol=1e-12
    )
    # act_dot of both elements is ours: activation rate equals the native formula.
    expected = em.activation_rate(
        data.ctrl[ids], data.act[adr + 1], p.tau_act, p.tau_deact, p.tau_smooth
    )
    np.testing.assert_allclose(data.act_dot[adr + 1], expected, rtol=1e-12)


def test_force_equals_pure_model_on_mujoco_lengths(
    callbacks: em.CallbackHandle,
) -> None:
    p = rajagopal_params(PAIR)
    for wrap in (False, True):
        model, data = make_model(p, wrap=wrap)
        reset_equilibrium(model, data, 0.2, qpos=0.1)
        rng = np.random.default_rng(1)
        ids = em.elastic_actuator_ids(model)
        adr = model.actuator_actadr[ids]
        for _ in range(50):
            data.ctrl[:] = rng.uniform(0, 1, model.nu)
            act_before = data.act.copy()
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            res = em.elastic_muscle_step(
                data.act[adr],
                data.act[adr + 1],
                data.ctrl[ids],
                data.actuator_length[ids],
                data.actuator_velocity[ids],
                DT,
                p,
            )
            np.testing.assert_allclose(
                data.actuator_force[ids], res.force, rtol=1e-10, atol=1e-8
            )
            np.testing.assert_allclose(
                data.act_dot[adr], res.fiber_rate, rtol=1e-10, atol=1e-8
            )
            assert not np.array_equal(act_before, data.act)


def test_rigid_branch_activation_matches_native_muscle(
    callbacks: em.CallbackHandle,
) -> None:
    """Same ctrl sequence on native and elastic models: identical activation trajectories."""
    p = rajagopal_params(PAIR)
    native_model, native_data = make_model(p, elastic=False)
    model, data = make_model(p)
    ids = em.elastic_actuator_ids(model)
    rng = np.random.default_rng(2)
    for _ in range(300):
        u = rng.uniform(0, 1, model.nu)
        native_data.ctrl[:] = u
        data.ctrl[:] = u
        mujoco.mj_step(native_model, native_data)
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(
        data.act[model.actuator_actadr[ids] + 1], native_data.act, rtol=0, atol=1e-12
    )
    assert np.array_equal(em.muscle_activation_slice(model), model.actuator_actadr + 1)
    assert np.array_equal(
        em.muscle_activation_slice(native_model), native_model.actuator_actadr
    )
    assert all(em.is_muscle_actuator(model, i) for i in range(model.nu))


def test_other_models_keep_native_and_previous_callbacks() -> None:
    calls: list[int] = []
    mujoco.set_mjcb_act_gain(lambda m, d, i: calls.append(i) or 3.0)
    try:
        handle = em.install_cpu_callbacks()
        xml = """<mujoco><worldbody><body><joint name="j" type="hinge"/><geom size="0.1" mass="1"/></body></worldbody>
          <actuator><general joint="j" gaintype="user"/></actuator></mujoco>"""
        with em.suspended_callbacks():
            m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        d.ctrl[0] = 2.0
        mujoco.mj_forward(m, d)
        assert calls == [0] and d.actuator_force[0] == pytest.approx(6.0)
        handle.restore()
        assert (
            mujoco.get_mjcb_act_gain() is not None and mujoco.get_mjcb_act_dyn() is None
        )
    finally:
        mujoco.set_mjcb_act_gain(None)


# ---------------------------------------------------------------- MuJoCo dynamics


@pytest.mark.parametrize("integrator", ["Euler", "implicitfast", "discrete"])
@pytest.mark.parametrize("wrap", [False, True])
def test_random_excitation_and_drop_are_stable(
    callbacks: em.CallbackHandle, integrator: str, wrap: bool
) -> None:
    p = rajagopal_params(PAIR)
    model, data = make_model(p, integrator=integrator, wrap=wrap)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    rng = np.random.default_rng(3)
    reset_equilibrium(model, data, 0.01)
    for k in range(2500):
        if k % 25 == 0:
            data.ctrl[:] = rng.uniform(0, 1, model.nu)
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.act))
    lm = data.act[adr]
    assert np.all(
        (lm >= p.min_fiber_length - 1e-9) & (lm <= em.MAX_NORM_FIBER_LENGTH + 1e-9)
    )
    assert abs(data.qvel[0]) < 100.0
    reset_equilibrium(model, data, 0.01, qpos=0.6)
    data.ctrl[:] = 0.01
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)) and abs(data.qvel[0]) < 1.0


@pytest.mark.parametrize("integrator", ["Euler", "implicitfast", "discrete"])
def test_passive_energy_does_not_grow(
    callbacks: em.CallbackHandle, integrator: str
) -> None:
    """Zero activation: tendon + passive fiber are conservative, fiber damping dissipates."""
    p = rajagopal_params(PAIR, rigid_tendon_ratio_cutoff=0.0)
    model, data = make_model(p, integrator=integrator)
    reset_equilibrium(model, data, 0.0, qpos=0.3)
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    def energy() -> float:
        return float(data.energy[0] + data.energy[1]) + muscle_elastic_energy(
            model, data
        )

    e0 = energy()
    es = []
    for _ in range(1000):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        es.append(energy())
    growth = (max(es) - e0) / abs(e0)
    print(
        f"\n{integrator}: E0={e0:.4f} J, max growth {100 * growth:.4f} %, final {es[-1]:.4f} J"
    )
    assert growth < 1e-3
    assert es[-1] < e0


# ---------------------------------------------------------------- physiology


def test_achilles_strain_at_max_isometric_activation() -> None:
    """At full activation and optimal fiber length the tendon carries ~F_max cos(alpha_0).

    OpenSim's design value is 4.9 % strain at F_max; in-vivo MVC Achilles strain is about
    5-6 % (biomech_refs/tendon). We hold the MTU at the length that puts the fiber at
    optimum under full activation and read the equilibrium tendon strain.
    """
    p = rajagopal_params(("soleus_r", "gasmed_r"))
    strains = []
    for k in range(2):
        q = p.select([k])
        target = em.tendon_force_length(np.array([1.049]), q.tendon_stiffness)
        lmt = q.l_opt * np.cos(q.alpha_0) + q.l_ts * (1 + 0.049)
        lm = em.equilibrium_fiber_length(lmt, 1.0, q)
        strain = em.normalized_tendon_length(lm, lmt, q) - 1.0
        strains.append(float(strain[0]))
        assert target[0] == pytest.approx(1.0)
        # Fiber settles near optimum: tendon force ~F_max (cos(alpha_0) * (1 + f_P)), strain ~4.9 %.
        assert 0.045 < strain[0] < 0.053
    print(
        f"\nAchilles strain at MVC (soleus, gasmed): {[f'{100 * s:.2f} %' for s in strains]}"
    )


def test_fascicles_shorten_against_fixed_mtu() -> None:
    """Fixed MTU length: activation shortens the fibers (stretching the tendon); rigid cannot."""
    p = rajagopal_params(("gasmed_r",))
    lmt = np.array([float(p.l_opt[0] * np.cos(p.alpha_0[0]) + 1.01 * p.l_ts[0])])
    out = {}
    for key, q in (
        ("elastic", p),
        ("rigid", p.replace(rigid_tendon_ratio_cutoff=100.0)),
    ):
        a = np.array([0.01])
        lm = em.equilibrium_fiber_length(lmt, a, q)
        lm0 = lm.copy()
        for _ in range(150):
            res = em.elastic_muscle_step(lm, a, np.ones(1), lmt, np.zeros(1), DT, q)
            lm = res.fiber_length_next
            a = a + DT * res.activation_rate
        out[key] = (lm0[0], res.fiber_length[0])
    shortening = (out["elastic"][0] - out["elastic"][1]) * p.l_opt[0]
    print(f"\ngasmed fascicle shortening at fixed MTU: {1000 * shortening:.1f} mm")
    assert shortening > 0.005
    assert out["rigid"][0] == pytest.approx(out["rigid"][1], abs=1e-12)
