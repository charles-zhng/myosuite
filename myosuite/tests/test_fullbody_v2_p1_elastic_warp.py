"""P1.6 on ``myofullbody_v2`` with MuJoCo Warp and mjlab: callbacks, reset, observations."""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from mjlab.actuator import XmlActuatorCfg  # noqa: E402
from mjlab.actuator.actuator import TransmissionType  # noqa: E402
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.envs.mdp import terminations as mdp_terminations  # noqa: E402
from mjlab.managers.event_manager import EventTermCfg  # noqa: E402
from mjlab.managers.observation_manager import (  # noqa: E402
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.managers.termination_manager import TerminationTermCfg  # noqa: E402
from mjlab.scene import SceneCfg  # noqa: E402
from mjlab.sim import SimulationCfg  # noqa: E402

from myosuite.core.fullbody_v2 import (  # noqa: E402
    FullbodyV2SpecConfig,
    build_fullbody_v2_spec,
)
from myosuite.envs.myo.backends.mjlab import elastic_muscle_warp as emw  # noqa: E402
from myosuite.envs.myo.backends.mjlab.register_mjlab_tasks import (  # noqa: E402
    MyoMuscleActivationActionCfg,
)
from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: E402
from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (  # noqa: E402
    mujoco_cfg_from_model,
)
from myosuite.physics import elastic_muscle as em  # noqa: E402
from myosuite.physics.joint_coupling import (  # noqa: E402
    JointCouplings,
    project_joint_couplings,
)

pytestmark = pytest.mark.tier2

DEVICE = "cuda:0"
CFG = FullbodyV2SpecConfig(enable_elastic_muscles=True)


@pytest.fixture(autouse=True)
def _gpu() -> None:
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")


def _spec() -> mujoco.MjSpec:
    spec = build_fullbody_v2_spec(CFG)
    for key in list(spec.keys):
        spec.delete(key)
    return spec


@functools.cache
def _model() -> mujoco.MjModel:
    return em.compile_spec(_spec())


def _default_qpos(model: mujoco.MjModel) -> np.ndarray:
    q = model.qpos0.copy()
    for side in "rl":
        # flat toes hold the plantar fascia at its taut point, where float32 decides its force
        q[model.joint(f"mtp_angle_{side}").qposadr[0]] = -np.radians(10.0)
    project_joint_couplings(JointCouplings.from_model(model), q)
    return q


def _env(num_envs: int, device: str = DEVICE) -> ManagerBasedRlEnv:
    model = _model()
    q = _default_qpos(model)
    joint_pos = {
        f"^{model.joint(j).name}$": float(q[model.jnt_qposadr[j]])
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    }
    tendons = tuple(model.tendon(int(t)).name for t in model.actuator_trnid[:, 0])
    entity = EntityCfg(
        spec_fn=_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(
                    target_names_expr=tuple(f"^{t}$" for t in tendons),
                    transmission_type=TransmissionType.TENDON,
                    command_field="effort",
                ),
            )
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(q[:3]), rot=tuple(q[3:7]), joint_pos=joint_pos
        ),
    )
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(num_envs=num_envs, entities={"robot": entity}),
        decimation=5,
        episode_length_s=0.2,
        observations={
            "actor": ObservationGroupCfg(
                terms={"act": ObservationTermCfg(func=mdp.act)}
            )
        },
        actions={
            "muscles": MyoMuscleActivationActionCfg(
                entity_name="robot",
                actuator_names=tuple(model.actuator(a).name for a in range(model.nu)),
                tendon_names=tendons,
                action_mode="excitation",
            )
        },
        events={
            "reset_joints": EventTermCfg(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={"position_range": (0.0, 0.0), "velocity_range": (-0.5, 0.5)},
            ),
            "elastic_muscles": mdp.elastic_muscle_event_cfg(),
        },
        terminations={
            "time_out": TerminationTermCfg(
                func=mdp_terminations.time_out, time_out=True
            )
        },
        sim=SimulationCfg(mujoco=mujoco_cfg_from_model(model), nconmax=256, njmax=768),
    )
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def _fiber_speed(model: mujoco.MjModel, act: np.ndarray, lmt: np.ndarray) -> float:
    ids = em.elastic_actuator_ids(model)
    p = em.ElasticMuscleParams.from_model(model)
    adr = model.actuator_actadr[ids]
    v = em.fiber_velocity(act[adr], lmt[ids], act[adr + 1], p)
    return float(np.abs(v[~p.rigid]).max())


def test_mjlab_env_installs_resets_and_observes_activation() -> None:
    env = _env(8)
    try:
        model = env.sim.mj_model
        assert env.sim.wp_model.callback.act_dyn is not None
        assert env.sim.wp_model.callback.act_bias is None
        obs, _ = env.reset()
        assert obs["actor"].shape == (8, model.nu)
        act = env.sim.data.act.cpu().numpy()
        lmt = env.sim.data.actuator_length.cpu().numpy()
        for w in range(8):
            assert _fiber_speed(model, act[w], lmt[w]) < 1e-3
        np.testing.assert_allclose(
            obs["actor"].cpu().numpy(), act[:, em.activation_state_indices(model)]
        )
        dim = env.action_manager.total_action_dim
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        for _ in range(30):  # crosses one auto-reset of every env
            obs, *_ = env.step(torch.rand((8, dim), device=DEVICE, generator=gen))
        assert torch.isfinite(env.sim.data.qpos).all()
        assert torch.isfinite(obs["actor"]).all()
    finally:
        env.close()


def test_reset_initialises_only_the_reset_envs() -> None:
    env = _env(4)
    try:
        env.reset()
        model = env.sim.mj_model
        adr = model.actuator_actadr[em.elastic_actuator_ids(model)]
        env.sim.data.act[:, torch.as_tensor(adr, device=DEVICE)] = 0.5
        term = env.event_manager._mode_class_term_cfgs["reset"][-1].func
        term.reset(torch.tensor([1, 3], device=DEVICE))
        act = env.sim.data.act.cpu().numpy()
        np.testing.assert_array_equal(act[[0, 2]][:, adr], 0.5)
        assert np.all(act[[1, 3]][:, adr] != 0.5)
    finally:
        env.close()


def test_cpu_device_env_with_gpu_visible() -> None:
    """A CPU-device env keeps every elastic-muscle launch on the CPU (GPU visible)."""
    env = _env(2, device="cpu")
    try:
        model = env.sim.mj_model
        env.reset()
        act = env.sim.data.act.numpy()
        lmt = env.sim.data.actuator_length.numpy()
        for w in range(2):
            assert _fiber_speed(model, act[w], lmt[w]) < 1e-3
        dim = env.action_manager.total_action_dim
        obs, *_ = env.step(torch.full((2, dim), 0.2))
        assert torch.isfinite(obs["actor"]).all()
        env.reset()
        assert torch.isfinite(env.sim.data.act).all()
    finally:
        env.close()


def test_mjlab_env_builds_while_the_default_cpu_env_is_open() -> None:
    """mjlab compiles with plain ``spec.compile()``, outside ``make_env``, while the
    default body's CPU env holds the activation callbacks."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.directional import (  # noqa: PLC0415
        DIRECTIONAL_V2_ENV_ID,
    )

    cpu = make_env(EnvConfig(DIRECTIONAL_V2_ENV_ID))
    try:
        cpu.reset(seed=0)
        assert mujoco.get_mjcb_act_dyn() is not None
        env = _env(2)
        try:
            env.reset()
            assert torch.isfinite(env.sim.data.act).all()
        finally:
            env.close()
    finally:
        cpu.close()
    assert mujoco.get_mjcb_act_dyn() is None


def test_first_step_matches_cpu() -> None:
    model = _model()
    data = mujoco.MjData(model)
    data.qpos[:] = _default_qpos(model)
    data.ctrl[:] = np.random.default_rng(0).uniform(0.0, 1.0, model.nu)
    with em.install_cpu_callbacks():
        mujoco.mj_forward(model, data)
        em.initialize_fiber_lengths(model, data)
        mujoco.mj_forward(model, data)
        wm = mjwarp.put_model(model)
        wd = mjwarp.put_data(model, data, nworld=2, nconmax=256, njmax=768)
        cb = emw.make_callbacks(wm, emw.elastic_actuator_ids(model))
        wm.callback.act_dyn, wm.callback.act_gain = cb.act_dyn, cb.act_gain
        mujoco.mj_step(model, data)
        mjwarp.step(wm, wd)
        wp.synchronize()
    ids = em.elastic_actuator_ids(model)
    force = np.abs(wd.actuator_force.numpy()[:, ids] - data.actuator_force[ids])
    # The float32 tendon force loses ~f_max * k_T * eps; bound it per muscle by F_max.
    f_max = em.ElasticMuscleParams.from_model(model).f_max
    assert np.all(force < 1e-5 * f_max)
    # float32 Warp vs float64 CPU after one step: fiber lengths/activations and qpos.
    assert np.abs(wd.act.numpy() - data.act).max() < 1e-5
    assert np.abs(wd.qpos.numpy() - data.qpos).max() < 1e-6
