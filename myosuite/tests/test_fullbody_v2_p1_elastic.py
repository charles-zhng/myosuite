"""P1.6 on ``myofullbody_v2``: the elastic-muscle pass, the muscle helpers, CPU runtime."""

from __future__ import annotations

import dataclasses
import functools

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import calibration, fullbody_parity, metabolics
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import elastic_muscles as pass_
from myosuite.core.fullbody_v2.data.opensim_params import (
    load_curve_params,
    load_muscle_params,
)
from myosuite.core.muscle_conditions import apply_sarcopenia_to_model
from myosuite.envs.gymnasium_env import CpuEnvAccessor, MyoGymnasiumEnv
from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings
from myosuite.tests.test_elastic_muscle_cpu import PAIR, build_spec, rajagopal_params

pytestmark = pytest.mark.tier2

ELASTIC = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)


@functools.cache
def _models() -> tuple[mujoco.MjModel, mujoco.MjModel]:
    native = em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()))
    elastic = em.compile_spec(build_fullbody_v2_spec(ELASTIC))
    return native, elastic


def _ids(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    return np.array([model.actuator(n).id for n in names])


# ---------------------------------------------------------------- the pass


def test_pass_converts_the_muscles_with_opensim_parameters() -> None:
    native, elastic = _models()
    osim = load_muscle_params(native, only_sources=ELASTIC.elastic_muscle_sources)
    legs = osim.valid & np.array([s.startswith("rajagopal2016:") for s in osim.source])
    mask = em.elastic_actuator_mask(elastic)
    np.testing.assert_array_equal(mask, legs)
    assert mask.sum() == 80 and (~mask).sum() == native.nu - 80
    p = em.ElasticMuscleParams.from_model(elastic)
    ids = np.flatnonzero(legs)
    np.testing.assert_allclose(p.f_max, osim.f_max[ids])
    np.testing.assert_allclose(p.l_opt, osim.l_opt[ids])
    np.testing.assert_allclose(p.l_ts, osim.l_ts[ids])
    # Rajagopal's ignore_tendon_compliance muscles (17 per leg) take the rigid branch.
    np.testing.assert_array_equal(p.rigid, osim.rigid_tendon[ids])
    assert p.rigid.sum() == 34
    # Every curve parameter comes from the source table (Rajagopal: one shared set).
    curves = load_curve_params([osim.source[i] for i in ids])
    assert curves.keys() <= {f.name for f in dataclasses.fields(p)}
    for name, value in curves.items():
        np.testing.assert_array_equal(getattr(p, name), value, err_msg=name)
    np.testing.assert_array_equal(p.afl_min_length, 0.25)
    np.testing.assert_array_equal(p.afl_max_length, 1.9)
    np.testing.assert_array_equal(p.passive_fiber_strain, 0.7)
    np.testing.assert_array_equal(p.tendon_strain, 0.049)
    np.testing.assert_array_equal(p.fv_max_eccentric_multiplier, 1.4)
    # Native muscles are untouched.
    other = ~mask
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm"):
        np.testing.assert_array_equal(
            getattr(elastic, field)[other], getattr(native, field)[other]
        )
    assert elastic.na == native.na + 80


def test_sources_are_explicit() -> None:
    none = dataclasses.replace(ELASTIC, elastic_muscle_sources=())
    assert not em.has_elastic_muscles(em.compile_spec(build_fullbody_v2_spec(none)))
    hand = dataclasses.replace(
        ELASTIC, enable_fingers=True, elastic_muscle_sources=("second_hand",)
    )
    with pytest.raises(ValueError, match="placeholders"):
        build_fullbody_v2_spec(hand)


def test_pass_is_idempotent() -> None:
    spec = build_fullbody_v2_spec(ELASTIC)
    once = spec.to_xml()
    assert pass_.apply(spec, ELASTIC).to_xml() == once


def test_substeps_follow_the_config() -> None:
    cfg = dataclasses.replace(ELASTIC, elastic_muscle_substeps=4)
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    np.testing.assert_array_equal(em.ElasticMuscleParams.from_model(model).substeps, 4)


def test_tendon_strain_overrides_only_the_named_muscles() -> None:
    _, base = _models()
    cfg = dataclasses.replace(
        ELASTIC, elastic_tendon_strain=pass_.COMPLIANT_TRICEPS_SURAE
    )
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    p0 = em.ElasticMuscleParams.from_model(base)
    p = em.ElasticMuscleParams.from_model(model)
    names = [model.actuator(i).name for i in em.elastic_actuator_ids(model)]
    hit = np.array([n[:-2] in ("gasmed", "gaslat", "soleus") for n in names])
    assert hit.sum() == 6
    np.testing.assert_array_equal(p.tendon_strain[hit], 0.10)
    np.testing.assert_array_equal(p.tendon_strain[~hit], p0.tendon_strain[~hit])
    for f in ("f_max", "l_opt", "l_ts", "alpha_0"):
        np.testing.assert_array_equal(getattr(p, f), getattr(p0, f))
    # Lists (as from JSON) are normalised; bad names and values raise.
    listed = dataclasses.replace(ELASTIC, elastic_tendon_strain=[["soleus", 0.1]])
    assert listed.elastic_tendon_strain == (("soleus", 0.1),)
    with pytest.raises(ValueError, match="names no elastic muscle"):
        build_fullbody_v2_spec(
            dataclasses.replace(ELASTIC, elastic_tendon_strain=(("deltoid", 0.1),))
        )
    with pytest.raises(ValueError, match=r"\(0, 0.5\)"):
        dataclasses.replace(ELASTIC, elastic_tendon_strain=(("soleus", 0.0),))


def test_strength_factors_scale_f_max() -> None:
    native, _ = _models()
    factors = np.linspace(0.5, 2.0, native.nu)
    model = em.compile_spec(
        build_fullbody_v2_spec(
            dataclasses.replace(ELASTIC, strength_factors=tuple(factors))
        )
    )
    osim = load_muscle_params(native, only_sources=ELASTIC.elastic_muscle_sources)
    ids = em.elastic_actuator_ids(_models()[1])
    p = em.ElasticMuscleParams.from_model(model)
    np.testing.assert_allclose(p.f_max, osim.f_max[ids] * factors[ids], rtol=1e-9)
    np.testing.assert_allclose(p.l_opt, osim.l_opt[ids])


def test_body_scaling_scales_fiber_and_tendon_lengths() -> None:
    scales = {"femur_r": 1.1, "tibia_r": 1.1}
    cfg = dataclasses.replace(ELASTIC, scales=scales)
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    scaled_native = em.compile_spec(
        build_fullbody_v2_spec(dataclasses.replace(cfg, enable_elastic_muscles=False))
    )
    native, _ = _models()
    osim = load_muscle_params(native, only_sources=ELASTIC.elastic_muscle_sources)
    ids = em.elastic_actuator_ids(_models()[1])
    names = [osim.names[i] for i in ids]
    ratio = scaled_native.actuator_lengthrange[_ids(scaled_native, names)].sum(
        1
    ) / native.actuator_lengthrange[_ids(native, names)].sum(1)
    p = em.ElasticMuscleParams.from_model(model)
    np.testing.assert_allclose(p.l_opt, osim.l_opt[ids] * ratio, rtol=1e-12)
    np.testing.assert_allclose(p.l_ts, osim.l_ts[ids] * ratio, rtol=1e-12)
    assert ratio[names.index("vaslat_r")] > 1.02
    assert ratio[names.index("vaslat_l")] == pytest.approx(1.0)
    np.testing.assert_allclose(p.f_max, osim.f_max[ids])


# ---------------------------------------------------------------- helpers on the full body


def test_activation_indices_exclude_fiber_lengths() -> None:
    native, elastic = _models()
    assert em.activation_state_indices(native) is None
    idx = em.activation_state_indices(elastic)
    assert idx is not None and idx.size == elastic.nu == elastic.na - 80
    fiber = elastic.actuator_actadr[em.elastic_actuator_ids(elastic)]
    assert not np.isin(fiber, idx).any()
    np.testing.assert_array_equal(idx, em.muscle_activation_slice(elastic))
    np.testing.assert_array_equal(
        em.muscle_activation_slice(native), native.actuator_actadr
    )
    np.testing.assert_array_equal(em.activation_indices(elastic), idx)
    assert em.muscle_actuator_mask(elastic).all()


def test_symmetry_guard_checks_the_elastic_muscles() -> None:
    from myosuite.core.fullbody_v2.symmetry import check_symmetry  # noqa: PLC0415

    _, elastic = _models()
    assert set(em.elastic_actuator_ids(elastic)) <= set(
        fullbody_parity.muscle_actuators(elastic)
    )
    check_symmetry(elastic)


def test_parity_probe_force_is_the_isometric_equilibrium() -> None:
    _, model = _models()
    probe = fullbody_parity.KinematicProbe(model)
    probe.set(probe.default_qpos())
    ids = em.elastic_actuator_ids(model)
    p = em.ElasticMuscleParams.from_model(model)
    for act in (0.0, 1.0):
        state = em.isometric_state(p, probe.data.actuator_length[ids], act)
        np.testing.assert_allclose(probe.muscle_force(list(ids), act), state.tension)
    assert fullbody_parity.peak_isometric_force(model, int(ids[0])) == p.f_max[0]


def test_forces_stay_plausible_over_random_poses() -> None:
    """Static equilibrium over random poses within the joint ranges, a = 0 and 1.

    No fiber-length cap: the passive curve keeps growing linearly, so a fiber stretched
    past 1.8 (semimem reaches ~1.9 with the hip flexed and the knee straight, as in
    OpenSim) gives a bounded force instead of loading the tendon alone.
    """
    _, model = _models()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    joints = [
        j
        for j in range(model.njnt)
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        and bool(model.jnt_limited[j])
    ]
    ids = em.elastic_actuator_ids(model)
    p = em.ElasticMuscleParams.from_model(model)
    peak = np.zeros(len(p))
    lm_max = 0.0
    for _ in range(200):
        q = model.qpos0.copy()
        for j in joints:
            q[model.jnt_qposadr[j]] = rng.uniform(*model.jnt_range[j])
        project_joint_couplings(JointCouplings.from_model(model), q)
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        for act in (0.0, 1.0):
            s = em.isometric_state(p, data.actuator_length[ids], act)
            peak = np.maximum(peak, s.tension / p.f_max)
            lm_max = max(lm_max, float(s.fiber_length.max()))
    worst = int(np.argmax(peak))
    print(
        f"\nmax tension {peak[worst]:.3f} F_max ({model.actuator(ids[worst]).name}), "
        f"longest fiber {lm_max:.3f} l_opt"
    )
    assert np.all(np.isfinite(peak)) and peak.max() < 2.0


def test_calibration_and_strength_on_elastic_muscles() -> None:
    _, model = _models()
    q = calibration.posture_at(model, {"knee_angle_r": 0.5})
    torque, names = calibration.max_joint_torque(model, q, "knee_angle_r", -1.0)
    assert np.isfinite(torque) and "vaslat_r" in names
    scaled = calibration.scale_strength(model, 1.5, ["vaslat_r", "addbrev_r"])
    a = model.actuator("vaslat_r").id
    assert scaled.actuator_gainprm[a, 0] == pytest.approx(
        1.5 * model.actuator_gainprm[a, 0]
    )
    np.testing.assert_array_equal(
        scaled.actuator_gainprm[a, 1:], model.actuator_gainprm[a, 1:]
    )
    weak = em.compile_spec(build_fullbody_v2_spec(ELASTIC))
    apply_sarcopenia_to_model(weak, 0.5)
    np.testing.assert_allclose(
        weak.actuator_gainprm[a, :3], model.actuator_gainprm[a, :3] * [0.5, 1, 1]
    )


# ---------------------------------------------------------------- toy model: runtime, env


def _toy() -> mujoco.MjModel:
    return em.compile_spec(build_spec(rajagopal_params(PAIR)))


class _ElasticEnv(MyoGymnasiumEnv):
    def __init__(self, model: mujoco.MjModel) -> None:
        super().__init__(frame_skip=5)
        self.model = model
        self.data = mujoco.MjData(model)
        self._ctrl_dt = 5 * float(model.opt.timestep)
        self.obs_keys = ["act"]
        self.action_space = gym.spaces.Box(0.0, 1.0, (model.nu,), dtype=np.float32)
        self.observation_space = self._unbounded_obs_space(model.nu)

    def reset_task(self, np_random: np.random.Generator) -> dict:
        self.data.qpos[0] = 0.1
        self.data.act[em.muscle_activation_slice(self.model)] = 0.3
        return {}

    def _get_obs_dict(self, accessor: CpuEnvAccessor) -> dict[str, np.ndarray]:
        return {"act": accessor.muscle_act()}

    def get_reward_dict(self, obs_dict: dict) -> dict:
        return {"dense": 0.0, "done": False}


def test_cpu_env_runtime_installs_initializes_and_restores() -> None:
    model = _toy()
    assert mujoco.get_mjcb_act_dyn() is None
    env, other = _ElasticEnv(model), _ElasticEnv(_toy())
    try:
        obs, _ = env.reset(seed=0)
        assert mujoco.get_mjcb_act_dyn() is not None
        np.testing.assert_allclose(obs, 0.3)
        ids = em.elastic_actuator_ids(model)
        p = em.ElasticMuscleParams.from_model(model)
        d = env.data
        adr = model.actuator_actadr[ids]
        lm0 = em.equilibrium_fiber_length(d.actuator_length[ids], d.act[adr + 1], p)
        np.testing.assert_allclose(d.act[adr], lm0)
        v = em.fiber_velocity(d.act[adr], d.actuator_length[ids], d.act[adr + 1], p)
        assert np.abs(v[~p.rigid]).max() < 1e-9
        other.reset(seed=0)
        for _ in range(3):
            obs, *_ = env.step(np.full(model.nu, 0.5, dtype=np.float32))
        assert obs.shape == (model.nu,) and np.isfinite(obs).all()
        env.close()
        assert mujoco.get_mjcb_act_dyn() is not None  # the other env still holds them
        other.close()
        other.close()
        assert mujoco.get_mjcb_act_dyn() is None
    finally:
        env.close()
        other.close()


def test_native_model_is_unaffected_by_the_runtime() -> None:
    native = mujoco.MjModel.from_xml_string(_native_xml())

    def run() -> np.ndarray:
        d = mujoco.MjData(native)
        d.ctrl[:] = 0.7
        for _ in range(50):
            mujoco.mj_step(native, d)
        return np.concatenate([d.qpos, d.act, d.actuator_force])

    ref = run()
    runtime = em.CpuElasticRuntime.acquire(_toy())
    assert em.CpuElasticRuntime.acquire(native) is None
    try:
        np.testing.assert_array_equal(run(), ref)
    finally:
        assert runtime is not None
        runtime.release()


def _native_xml() -> str:
    return """<mujoco><option timestep="0.002"/><worldbody>
      <site name="o"/><body pos="0 0 -0.3"><joint name="j" type="hinge" axis="0 1 0"/>
      <geom size="0.05" mass="1"/><site name="i" pos="0.05 0 0"/></body></worldbody>
      <tendon><spatial name="t"><site site="o"/><site site="i"/></spatial></tendon>
      <actuator><muscle tendon="t" name="m"/></actuator></mujoco>"""


_USER_XML = """<mujoco><option timestep="0.002"/><worldbody>
  <site name="o"/><body pos="0 0 -0.3"><joint name="j" type="hinge" axis="0 1 0"/>
  <geom size="0.05" mass="1"/><site name="i" pos="0.05 0 0"/></body></worldbody>
  <tendon><spatial name="t"><site site="o"/><site site="i"/></spatial></tendon>
  <actuator><general tendon="t" dyntype="user" gaintype="user" biastype="user"/>
  <muscle tendon="t"/></actuator></mujoco>"""
"""An unrelated model with plain (untagged) user actuators, which MuJoCo compiles with
a test step that runs the activation callbacks."""


def _rollout(model: mujoco.MjModel, steps: int = 20) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if em.has_elastic_muscles(model):
        em.initialize_fiber_lengths(model, data)
    data.ctrl[:] = 0.4
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return np.concatenate([data.qpos, data.act, data.actuator_force])


def test_open_default_env_leaves_other_models_compiling_and_stepping() -> None:
    """With the default body's CPU env open (callbacks installed), plain MuJoCo compiles
    an unrelated user-actuator model and a second fullbody_v2 body, and both step as
    they do without the env; closing the env removes the callbacks."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.directional import (  # noqa: PLC0415
        DIRECTIONAL_V2_ENV_ID,
    )

    assert mujoco.get_mjcb_act_dyn() is None
    other_ref = _rollout(mujoco.MjModel.from_xml_string(_USER_XML))
    with em.install_cpu_callbacks():
        second_ref = _rollout(_models()[1])
    env = make_env(EnvConfig(DIRECTIONAL_V2_ENV_ID))
    try:
        env.reset(seed=0)
        assert em.has_elastic_muscles(env.unwrapped.model)
        assert mujoco.get_mjcb_act_dyn() is not None
        other = mujoco.MjModel.from_xml_string(_USER_XML)
        np.testing.assert_array_equal(_rollout(other), other_ref)
        second = build_fullbody_v2_spec(ELASTIC).compile()
        np.testing.assert_array_equal(_rollout(second), second_ref)
        obs, *_ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert np.isfinite(obs).all()
    finally:
        env.close()
    assert mujoco.get_mjcb_act_dyn() is None


def test_metabolic_inputs_use_the_muscle_state() -> None:
    model = _toy()
    with em.install_cpu_callbacks():
        data = mujoco.MjData(model)
        data.qpos[0] = 0.05
        data.qvel[0] = 1.0
        ids = em.elastic_actuator_ids(model)
        data.act[model.actuator_actadr[ids] + 1] = 0.4
        mujoco.mj_forward(model, data)
        em.initialize_fiber_lengths(model, data)
        data.act[model.actuator_actadr[ids]] *= 1.01
        mujoco.mj_forward(model, data)
        state, params = metabolics.mujoco_muscle_inputs(
            model, data, energy=metabolics.EnergyModelCfg()
        )
    p = em.ElasticMuscleParams.from_model(model)
    lm = np.where(
        p.rigid,
        em.rigid_fiber_length(data.actuator_length[ids], p),
        data.act[model.actuator_actadr[ids]],
    )
    np.testing.assert_allclose(state.fiber_length, lm * p.l_opt)
    np.testing.assert_allclose(state.activation, 0.4)
    np.testing.assert_allclose(params.max_isometric_force, p.f_max)
    np.testing.assert_allclose(params.optimal_fiber_length, p.l_opt)
    # Elastic fibers move with their own dynamics, not with the MTU.
    elastic = ~p.rigid
    assert not np.allclose(
        state.fiber_velocity[elastic], data.actuator_velocity[ids][elastic]
    )
    assert np.all(np.isfinite(state.active_fiber_force))
