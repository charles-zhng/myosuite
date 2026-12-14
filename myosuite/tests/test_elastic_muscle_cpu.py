"""CPU tests of the elastic-tendon muscle (pure model, MuJoCo user callbacks, physiology)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import mujoco
import numpy as np
import pandas as pd
import pytest

from myosuite.core.fullbody_v2.data.opensim_params import load_source_table
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
from myosuite.physics import elastic_muscle as em

pytestmark = pytest.mark.tier1

OSIM_REL = "opensim_models/rajagopal2016/Rajagopal2016.osim"
DERIVED_REL = "opensim_models/derived/rajagopal2016"
OSIM = biomech_refs_root() / OSIM_REL
# Agonist (heel side), antagonist (toe side), and a short-tendon rigid muscle on the heel side.
PAIR = ("soleus_r", "tibant_r", "glmax1_r")
VALIDATION = ("soleus_r", "gasmed_r", "tibant_r", "vaslat_r", "glmax1_r")
SUBSTEPS = 8
DT = 0.002

REFS = biomech_refs_root() / DERIVED_REL
# Curve parameters every Rajagopal 2016 muscle sets (Rajagopal2016.osim), used with the
# fallback values below when the OpenSim file is not available.
RAJAGOPAL_CURVES = {
    "afl_min_length": 0.25,
    "afl_transition_length": 0.77,
    "afl_max_length": 1.9,
    "afl_shallow_slope": 0.75,
    "afl_min_value": 0.0,
    "passive_fiber_strain": 0.7,
}


def rajagopal_params(
    names: tuple[str, ...], **overrides: float
) -> em.ElasticMuscleParams:
    """Rajagopal 2016 parameters, curves included, as in the .osim (else the
    package's Rajagopal table with the curve values above)."""
    kw = {"substeps": SUBSTEPS, **overrides}
    if OSIM.exists():
        return em.params_from_opensim(OSIM, names, **kw)
    table = load_source_table("rajagopal2016")[1]
    rows = np.array(
        [
            [getattr(table[n], f) for f in ("f_max", "l_opt", "l_ts", "alpha_0")]
            for n in names
        ]
    )
    return em.ElasticMuscleParams.create(
        rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], **{**RAJAGOPAL_CURVES, **kw}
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


_PRIMITIVES: dict[tuple[str, bytes], tuple[np.ndarray, np.ndarray]] = {}


def _primitive(name: str, p: em.ElasticMuscleParams, x: np.ndarray) -> np.ndarray:
    """``int_lo^x f`` of a curve: cumulative trapezoid on 400k nodes over 2 (~1e-11)."""
    key = (name, np.stack([getattr(p, f) for f in em.CURVE_FIELDS]).tobytes())
    if key not in _PRIMITIVES:
        lo = 1.0 if name == "tendon" else 1.0 + p.passive_fiber_strain_at_zero
        grid = lo + np.linspace(0.0, 2.0, 400_001)[:, None] * np.ones(len(p))
        f = p.curves.curve(name, grid)[0]
        cum = np.concatenate(
            [
                np.zeros((1, len(p))),
                np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(grid, axis=0), 0),
            ]
        )
        _PRIMITIVES[key] = (grid, cum)
    grid, cum = _PRIMITIVES[key]
    return np.array([np.interp(x[k], grid[:, k], cum[:, k]) for k in range(len(p))])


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
    e_tendon = np.where(p.rigid, 0.0, _primitive("tendon", p, lt))
    e_fiber = _primitive("passive_force_length", p, lm)
    return float(np.sum(p.f_max * (p.l_ts * e_tendon + p.l_opt * e_fiber)))


# ---------------------------------------------------------------- curves and pure model


def test_curves_pass_through_design_points() -> None:
    """Millard curve anchors (SmoothSegmentedFunctionFactory, opensim-core 4.5.2)."""
    p = rajagopal_params(("soleus_r",))
    c = p.curves

    def val(name: str, x: float) -> tuple[float, float]:
        y, d = c.curve(name, np.array([x]))
        return float(y[0]), float(d[0])

    assert val("active_force_length", 1.0) == pytest.approx((1.0, 0.0), abs=1e-6)
    assert val("active_force_length", 0.25)[0] == pytest.approx(0.0, abs=1e-12)
    assert val("active_force_length", 1.9)[0] == pytest.approx(0.0, abs=1e-12)
    assert val("active_force_length", 2.5) == (0.0, 0.0)
    assert val("force_velocity", 0.0) == pytest.approx((1.0, 5.0), abs=1e-6)
    assert val("force_velocity", -1.0)[0] == pytest.approx(0.0, abs=1e-12)
    assert val("force_velocity", 1.0)[0] == pytest.approx(1.4, abs=1e-12)
    assert val("force_velocity", 3.0) == pytest.approx((1.4, 0.0), abs=1e-12)
    k_fp = em.FPL_STIFFNESS_NUMERATOR / 0.7
    assert val("passive_force_length", 1.0) == pytest.approx((0.0, 0.0), abs=1e-12)
    assert val("passive_force_length", 1.7) == pytest.approx((1.0, k_fp), abs=1e-6)
    # Above strain 0.7 the passive curve continues linearly (no fiber-length cap).
    assert val("passive_force_length", 2.0) == pytest.approx(
        (1.0 + 0.3 * k_fp, k_fp), abs=1e-9
    )
    k_t = em.TFL_STIFFNESS_NUMERATOR / 0.049
    assert val("tendon", 1.0) == pytest.approx((0.0, 0.0), abs=1e-12)
    assert val("tendon", 1.049) == pytest.approx((1.0, k_t), abs=1e-6)
    assert val("tendon", 1.1) == pytest.approx((1.0 + 0.051 * k_t, k_t), abs=1e-9)
    # Table slopes are consistent with table values.
    for name, (lo, hi) in {
        "active_force_length": (0.3, 1.85),
        "passive_force_length": (1.01, 1.9),
        "force_velocity": (-0.95, 0.95),
        "tendon": (1.001, 1.08),
    }.items():
        x = np.linspace(lo, hi, 301)[:, None]
        num = (c.curve(name, x + 1e-7)[0] - c.curve(name, x - 1e-7)[0]) / 2e-7
        np.testing.assert_allclose(c.curve(name, x)[1], num, rtol=1e-5, atol=1e-5)


def _reference(name: str) -> pd.DataFrame:
    return pd.read_csv(REFS / name)


def needs_reference(*names: str) -> pytest.MarkDecorator:
    """Needs the staged Rajagopal tables *names* (``derived/rajagopal2016``)."""
    return pytest.mark.biomech_refs(*(f"{DERIVED_REL}/{n}" for n in names))


@needs_reference("millard_curves.csv")
def test_curves_match_opensim() -> None:
    """Exact Bezier curves and CPU tables vs OpenSim's own SmoothSegmentedFunction samples."""
    ref = _reference("millard_curves.csv")
    assert set(ref.curve_set) == {0}
    p = rajagopal_params((ref.sampled_from_muscle.iloc[0],))
    exact = em.millard_curves(p)
    name = {"tendon_force_length": "tendon"}
    for curve, g in ref.groupby("curve"):
        key = name.get(curve, curve)
        x = g.x.to_numpy()[:, None]
        y, d = exact[key].evaluate(x)
        np.testing.assert_allclose(y[:, 0], g.y, rtol=0, atol=1e-12)
        np.testing.assert_allclose(d[:, 0], g.dydx, rtol=1e-9, atol=1e-10)
        ty, td = p.curves.curve(key, x)
        np.testing.assert_allclose(ty[:, 0], g.y, rtol=0, atol=1e-9)
        np.testing.assert_allclose(td[:, 0], g.dydx, rtol=0, atol=1e-5)


@needs_reference("millard_curve_params.csv")
@pytest.mark.biomech_refs(OSIM_REL)
def test_curve_parameters_are_opensims() -> None:
    """Every curve parameter OpenSim uses for each Rajagopal muscle, optional ones included."""
    ref = _reference("millard_curve_params.csv")
    p = em.params_from_opensim(OSIM, list(ref.muscle))
    cols = {
        "afl_min_length": "afl_min_norm_active_fiber_length",
        "afl_transition_length": "afl_transition_norm_fiber_length",
        "afl_max_length": "afl_max_norm_active_fiber_length",
        "afl_shallow_slope": "afl_shallow_ascending_slope",
        "afl_min_value": "afl_minimum_value",
        "passive_fiber_strain_at_zero": "fpl_strain_at_zero_force",
        "passive_fiber_strain": "fpl_strain_at_one_norm_force",
        "tendon_strain": "tfl_strain_at_one_norm_force",
        "fv_concentric_slope_at_vmax": "fv_concentric_slope_at_vmax",
        "fv_concentric_slope_near_vmax": "fv_concentric_slope_near_vmax",
        "fv_isometric_slope": "fv_isometric_slope",
        "fv_eccentric_slope_at_vmax": "fv_eccentric_slope_at_vmax",
        "fv_eccentric_slope_near_vmax": "fv_eccentric_slope_near_vmax",
        "fv_max_eccentric_multiplier": "fv_max_eccentric_velocity_force_multiplier",
        "fv_concentric_curviness": "fv_concentric_curviness",
        "fv_eccentric_curviness": "fv_eccentric_curviness",
        "fiber_damping": "fiber_damping",
        "max_pennation_rad": "maximum_pennation_angle_rad",
    }
    for field, col in cols.items():
        np.testing.assert_array_equal(getattr(p, field), ref[col], err_msg=field)
    np.testing.assert_allclose(
        p.min_fiber_length * p.l_opt, ref.minimum_fiber_length_m, rtol=1e-12
    )
    # The optional curve properties are unset and resolve to the defaults the model uses.
    assert (ref.fpl_optional_set == 0).all() and (ref.tfl_optional_set == 0).all()
    np.testing.assert_allclose(
        ref.fpl_stiffness_at_one_norm_force_in_use,
        em.FPL_STIFFNESS_NUMERATOR
        / (p.passive_fiber_strain - p.passive_fiber_strain_at_zero),
        rtol=1e-15,
    )
    np.testing.assert_array_equal(
        ref.fpl_stiffness_at_low_force_in_use, em.FPL_STIFFNESS_AT_LOW_FORCE
    )
    np.testing.assert_array_equal(ref.fpl_curviness_in_use, em.FPL_CURVINESS)
    np.testing.assert_allclose(
        ref.tfl_stiffness_at_one_norm_force_in_use,
        em.TFL_STIFFNESS_NUMERATOR / p.tendon_strain,
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        ref.tfl_norm_force_at_toe_end_in_use, em.TFL_NORM_FORCE_AT_TOE_END, rtol=1e-15
    )
    np.testing.assert_array_equal(ref.tfl_curviness_in_use, em.TFL_CURVINESS)


def _isometric_reference() -> pd.DataFrame:
    """OpenSim's equilibrium per muscle and pose (model tendons) with its MTU length."""
    iso = _reference("isometric_muscle_force.csv")
    ma = _reference("moment_arms.csv")
    iso = iso[iso.tendon_model == "model"]
    keys = ["pose_id", "muscle", "coordinate", "angle_rad"]
    return iso.merge(ma[[*keys, "mtu_length_m"]], on=keys, how="left")


@needs_reference("isometric_muscle_force.csv", "moment_arms.csv")
@pytest.mark.biomech_refs(OSIM_REL)
def test_isometric_equilibrium_matches_opensim() -> None:
    """At OpenSim's MTU lengths the static equilibrium is OpenSim's, for every muscle and pose.

    All 80 Rajagopal muscles (rigid ones included), every staged pose, OpenSim's activation
    (0.01 for the passive rows, 1 for the active ones). This also covers the fiber
    stretched past the old 1.8 cap (semimem: 1.91 at 120 deg hip flexion, knee straight).
    """
    ref = _isometric_reference()
    muscles = sorted(ref.muscle.unique())
    p_all = em.params_from_opensim(OSIM, muscles)
    col = {m: k for k, m in enumerate(muscles)}
    idx = ref.muscle.map(col).to_numpy()
    p = p_all.select(idx)
    s = em.isometric_state(p, ref.mtu_length_m.to_numpy(), ref.activation.to_numpy())
    force_err = (
        np.abs(s.tension - ref.fiber_force_along_tendon_n) / p.f_max
    ).to_numpy()
    lm_err = np.abs(s.fiber_length - ref.norm_fiber_length).to_numpy()
    strain_err = np.abs(s.tendon_strain - ref.tendon_strain).to_numpy()
    # Where the tendon is slack the force is ~0 and the fiber length barely determined
    # (fibers at the 0.25 minimum, f_L ~ 0): compare lengths where the tendon is loaded.
    loaded = p.rigid | (ref.tendon_strain.to_numpy() > 1e-3)
    print(
        f"\n{len(ref)} rows: max |dF| / F_max {force_err.max():.2e}; loaded rows max |dlm| "
        f"{lm_err[loaded].max():.2e} (all {lm_err.max():.2e}); compliant max |d strain| "
        f"{strain_err[~p.rigid].max():.2e}; OpenSim lm up to {ref.norm_fiber_length.max():.3f}"
    )
    assert ref.norm_fiber_length.max() > 1.8
    assert force_err.max() < 1e-6
    assert lm_err[loaded].max() < 1e-6
    assert strain_err[~p.rigid].max() < 1e-4


def test_parameters_round_trip_through_the_model() -> None:
    p = rajagopal_params(VALIDATION)
    q = em.ElasticMuscleParams.from_prm(*p.prm_arrays())
    for f in dataclasses.fields(p):
        np.testing.assert_array_equal(getattr(q, f.name), getattr(p, f.name))
    model = em.compile_spec(build_spec(p.select([0, 1, 2])))
    r = em.ElasticMuscleParams.from_model(model)
    for f in dataclasses.fields(p):
        np.testing.assert_array_equal(getattr(r, f.name), getattr(p, f.name)[:3])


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
            * (em.active_force_length(lm_arr, p) + em.passive_force_length(lm_arr, p))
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


@pytest.mark.parametrize(
    "name", ["soleus_r", "gasmed_r", "tibant_r", "vaslat_r", "semimem_r"]
)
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


@needs_reference("millard_dynamics.csv")
@pytest.mark.parametrize(
    ("scenario", "dt"),
    [("sine_a1", DT), ("sine_a0", DT), ("release_a1", DT), ("stretch_a1", DT / 4)],
)
def test_dynamics_match_opensim(scenario: str, dt: float) -> None:
    """Substepped model vs OpenSim's Manager (accuracy 1e-9) at prescribed MTU length.

    Five muscles, OpenSim's activation (no activation dynamics) and fiber length at t = 0;
    each step sees OpenSim's MTU length and speed at its start, as MuJoCo would. Bound:
    1 % of F_max. The 10 ms stretch reaches 2 v_max; at 2 ms the linear MTU extrapolation
    inside each of its five steps alone costs up to 6 % F_max (vaslat), so it runs at 0.5 ms.
    """
    ref = _reference("millard_dynamics.csv")
    ref = ref[ref.scenario == scenario]
    worst = {}
    for muscle, g in ref.groupby("muscle"):
        p = rajagopal_params((muscle,))
        stride = int(round(dt / (g.time_s.iloc[1] - g.time_s.iloc[0])))
        s = g.iloc[::stride]
        lmt = s.mtu_length_m.to_numpy()
        vmt = s.mtu_lengthening_speed_m_s.to_numpy()
        a = s.activation.to_numpy()[:1]
        lm = s.norm_fiber_length.to_numpy()[:1]
        force = []
        for k in range(len(s)):
            force.append(em.tendon_force(lm, lmt[k : k + 1], p)[0])
            lm = em.step_fiber_length(
                lm, lmt[k : k + 1], vmt[k : k + 1], a, 0 * a, dt, p
            )
        err = np.abs(np.array(force) - s.tendon_force_n.to_numpy()) / p.f_max[0]
        worst[muscle] = float(err.max())
    print(f"\n{scenario} at {1e3 * dt:g} ms: max |dF| / F_max {worst}")
    assert max(worst.values()) < 0.01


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
    """The rigid branch uses Millard curves; MuJoCo's native muscle uses its bump curves.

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
    p = rajagopal_params(("soleus_r",))
    ours_fl = em.active_force_length(lm[:, None], p)[:, 0]
    d_fl = np.max(np.abs(native_fl - ours_fl))
    d_fv = np.max(np.abs(native_fv - em.force_velocity(v[:, None], p)[:, 0]))
    d_fp = np.max(np.abs(native_fp - em.passive_force_length(lm[:, None], p)[:, 0]))
    print(
        f"\nmax |native - Millard| (normalized): f_L {d_fl:.3f}, f_V {d_fv:.3f}, f_P {d_fp:.3f}"
    )
    assert native_fl[50] == pytest.approx(1.0) and ours_fl[50] == pytest.approx(1.0)
    # Measured family differences (Rajagopal's wide 0.25-1.9 f_L vs MuJoCo's 0.75-1.05
    # range here): f_L 0.545, f_V 0.195, f_P 1.056.
    assert d_fl < 0.6 and d_fv < 0.3 and d_fp < 1.1


# ---------------------------------------------------------------- MuJoCo calling conventions


def test_installed_callbacks_leave_user_actuator_compiles_alone() -> None:
    """A plain Python ``mjcb_act_*`` blocks compiling user-actuator models (MuJoCo 4.1:
    the compiler's test step passes a model without a Python wrapper); the installed
    elastic callbacks do not, also after nested installs and suspensions."""
    spec_xml = build_spec(rajagopal_params(PAIR)).to_xml()
    mujoco.set_mjcb_act_gain(lambda m, d, i: 1.0)
    try:
        with pytest.raises(ValueError, match="Python exception"):
            mujoco.MjModel.from_xml_string(spec_xml)
    finally:
        mujoco.set_mjcb_act_gain(None)
    ref = em.compile_spec(mujoco.MjSpec.from_string(spec_xml))
    handle = em.install_cpu_callbacks()
    try:
        model = mujoco.MjModel.from_xml_string(spec_xml)
        assert em.elastic_actuator_ids(model).size == 3
        np.testing.assert_array_equal(model.actuator_gainprm, ref.actuator_gainprm)
        em.compile_spec(mujoco.MjSpec.from_string(spec_xml))
        with em.install_cpu_callbacks():
            mujoco.MjSpec.from_string(spec_xml).compile()
        mujoco.MjSpec.from_string(spec_xml).compile()
    finally:
        handle.restore()
    assert mujoco.get_mjcb_act_dyn() is None


def test_callback_errors_reach_python_through_the_gates(
    callbacks: em.CallbackHandle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception inside the gated engine is raised by mj_step as itself."""
    spec_xml = build_spec(rajagopal_params(PAIR)).to_xml()
    model = mujoco.MjModel.from_xml_string(spec_xml)
    data = mujoco.MjData(model)

    def boom(*args: object) -> float:
        raise RuntimeError("boom")

    monkeypatch.setattr(callbacks.engine, "_eval_gain", boom)
    with pytest.raises(RuntimeError, match="boom"):
        mujoco.mj_step(model, data)
    monkeypatch.undo()
    mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    mujoco.MjModel.from_xml_string(spec_xml)


def test_actdim2_callback_convention_and_force_composition(
    callbacks: em.CallbackHandle,
) -> None:
    p = rajagopal_params(PAIR)
    model, data = make_model(p)
    reset_equilibrium(model, data, 0.4)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    # MuJoCo composes force = gain * act[last] + bias with the cached gain/bias.
    gain, bias = np.asarray(callbacks.engine.cached(data)[:2])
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
    assert np.all(lm >= p.min_fiber_length - 1e-9)
    assert np.all(lm <= em.max_fiber_length(data.actuator_length[ids], p) + 1e-9)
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
        target = em.tendon_force_length(np.array([1.049]), q)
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
