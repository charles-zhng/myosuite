"""P2.12 sensors on MuJoCo Warp and mjlab: CPU parity, dynamics, buffers, mjlab access, cost."""

from __future__ import annotations

import functools
import time

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import contacts, sensors
from myosuite.tests import test_fullbody_v2_p1_contacts as contact_cpu
from myosuite.tests import test_fullbody_v2_p2_sensors as cpu
from myosuite.tests import test_joint_loads as toy

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")

if not wp.is_cuda_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

DEVICE = "cuda:0"
ON, OFF, GROUPS = cpu.ON, cpu.OFF, cpu.GROUPS
FLOAT32_REL = 1e-4
"""CPU (float64) vs Warp (float32) tolerance on matched states without contacts,
relative to the largest load of the sensor: about 1000 float32 ulps."""


def to_warp(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    nworld: int = 1,
    nconmax: int = 192,
    njmax: int = 640,
) -> tuple:
    """Warp model (overflow printing off) and data copied from *d* (every world)."""
    wm = mjwarp.put_model(m)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
    return wm, wd


def p2_slices(m: mujoco.MjModel) -> dict[str, slice]:
    """``sensordata`` slices of the P2.12 sensors."""
    return {
        m.sensor(i).name: slice(m.sensor_adr[i], m.sensor_adr[i] + m.sensor_dim[i])
        for i in range(m.nsensor)
        if m.sensor(i).name.startswith((sensors.PREFIX, sensors.PLANTAR_PREFIX))
    }


FLOAT32_TERMS_REL = 5e-5
"""CPU vs Warp tolerance of the joint-load sensors without contacts, relative to the
summed magnitude of the wrenches the sensor adds up (:func:`term_scales`). A joint load
is a float32 sum of per-body wrenches about the tree's centre of mass, shifted to the
site; its round-off scales with those terms, not with the result (e.g. L5-S1 torque,
a small difference of large lumbar-chain moments). About 800 float32 ulps; measured
worst 7e-6 over 12 poses, while 1% more activation gives at least 6e-3."""


def rel_diff(warp: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(warp - ref).max() / max(1.0, np.abs(ref).max()))


def term_scales(m: mujoco.MjModel, d: mujoco.MjData) -> dict[str, float]:
    """Per joint-load sensor, the summed magnitude of the terms it adds up (float64).

    ``cfrc_int[b]`` is the sum over the subtree of ``b`` of each body's own wrench
    ``w = cfrc_int[b] - sum(cfrc_int[children])`` (moment about the tree's
    ``subtree_com``, then force). A force sensor sums ``|f|``; a torque sensor sums
    ``|moment| + |site - com| |f|`` (the shift to the site is one more product).
    """
    local = d.cfrc_int.copy()
    for b in range(1, m.nbody):
        local[m.body_parentid[b]] -= d.cfrc_int[b]
    out = {}
    for i in range(m.nsensor):
        name = m.sensor(i).name
        if not name.startswith(sensors.PREFIX):
            continue
        site = m.sensor_objid[i]
        body = int(m.site_bodyid[site])
        sub = np.zeros(m.nbody, dtype=bool)
        for b in range(1, m.nbody):
            a = b
            while a > 0 and a != body:
                a = m.body_parentid[a]
            sub[b] = a == body
        lever = np.linalg.norm(d.site_xpos[site] - d.subtree_com[m.body_rootid[body]])
        f = float(np.linalg.norm(local[sub, 3:], axis=1).sum())
        torque = m.sensor_type[i] == int(mujoco.mjtSensor.mjSENS_TORQUE)
        out[name] = (
            float(np.linalg.norm(local[sub, :3], axis=1).sum()) + lever * f
            if torque
            else f
        )
    return out


# --------------------------------------------------------------------------
# Same physics as CPU
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(toy.TOY_CASES))
def test_toy_sensors_match_cpu(case: str) -> None:
    """Warp's rne_postconstraint also moves tendon forces out of ``cfrc_int``."""
    m, d = toy.toy_state(toy.TOY_CASES[case])
    wm, wd = to_warp(m, d, nconmax=8, njmax=8)
    mjwarp.forward(wm, wd)
    warp = wd.sensordata.numpy()[0, :6]
    print(f"{case}: rel |warp - cpu| {rel_diff(warp, d.sensordata[:6]):.2e}")
    assert rel_diff(warp, d.sensordata[:6]) < FLOAT32_REL


def test_joint_sensors_match_cpu_without_contacts() -> None:
    """Static full body with active muscles and taut ligaments (no constraint solve).

    Errors are relative to the sensor's summed terms (:data:`FLOAT32_TERMS_REL`); a
    reference with 1% more activation must fail the same gate.
    """
    m = build_fullbody_v2_spec(ON).compile()
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d = mujoco.MjData(m)
    d.qpos[:] = cpu.coupled_qpos(m, {"knee_angle_l": 0.6, "shoulder_elv_r": 0.3})
    d.act[:] = np.random.default_rng(0).uniform(0.0, 0.3, m.na)
    mujoco.mj_forward(m, d)
    wm, wd = to_warp(m, d)
    mjwarp.forward(wm, wd)
    warp = wd.sensordata.numpy()[0]
    scales = term_scales(m, d)
    mutant = mujoco.MjData(m)
    mutant.qpos[:], mutant.act[:] = d.qpos, 1.01 * d.act
    mujoco.mj_forward(m, mutant)

    def worst(ref: mujoco.MjData) -> tuple[str, float]:
        rel = {
            n: float(np.abs(warp[s] - ref.sensordata[s]).max()) / max(1.0, scales[n])
            for n, s in p2_slices(m).items()
            if n.startswith(sensors.PREFIX)
        }
        name = max(rel, key=rel.get)
        return name, rel[name]

    name, err = worst(d)
    mname, merr = worst(mutant)
    print(
        f"worst joint sensor {name}: {err:.2e} of its terms; "
        f"1% activation mutant {mname}: {merr:.2e}"
    )
    assert err < FLOAT32_TERMS_REL
    assert merr > FLOAT32_TERMS_REL


@functools.cache
def _stance_states() -> tuple:
    m, settled = cpu.held_stance()
    moving = mujoco.MjData(m)
    moving.qpos[:], moving.qvel[:] = settled.qpos, settled.qvel
    rng = np.random.default_rng(0)
    for i in range(100):
        if i % 10 == 0:
            moving.ctrl[:] = rng.uniform(0.0, 1.0, m.nu)
        mujoco.mj_step(m, moving)
    mujoco.mj_forward(m, moving)
    return m, {"settled": settled, "excited": moving}


@pytest.mark.parametrize("state", ["settled", "excited"])
def test_sensors_match_cpu_with_contacts(state: str) -> None:
    """Matched states in contact: both sides solve the contact forces again.

    The constraint solve runs in float32 on Warp (and from a different warm start),
    so contact-borne loads agree to the solver's tolerance, not to float32 round-off;
    the gate is 1% of body weight on every P2.12 sensor.
    """
    m, states = _stance_states()
    d = states[state]
    wm, wd = to_warp(m, d)
    mjwarp.forward(wm, wd)
    warp = wd.sensordata.numpy()[0]
    bw = cpu.body_weight(m)
    worst = {
        n: float(np.abs(warp[s] - d.sensordata[s]).max())
        for n, s in p2_slices(m).items()
    }
    name = max(worst, key=worst.get)
    found = [
        warp[s][0] == d.sensordata[s][0]
        for n, s in p2_slices(m).items()
        if "plantar" in n
    ]
    print(
        f"{state}: worst {name} {worst[name]:.3f} N ({worst[name] / bw:.2e} BW), "
        f"found counts equal {all(found)}"
    )
    assert worst[name] < 0.01 * bw
    assert all(found)


def _rollout(
    m: mujoco.MjModel, q0: np.ndarray, steps: int, nworld: int, deterministic: bool
) -> np.ndarray:
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    wm, wd = to_warp(m, d, nworld=nworld)
    if deterministic:
        wm.opt.deterministic = int(mjwarp.DeterminismType.ALL)
    rng = np.random.default_rng(0)
    for i in range(steps):
        if i % 10 == 0:
            wd.ctrl.assign(rng.uniform(0.0, 1.0, (nworld, m.nu)).astype(np.float32))
        mjwarp.step(wm, wd)
    return wd.qpos.numpy().copy()


@pytest.mark.parametrize("cfg", [ON, *GROUPS.values()], ids=["all", *GROUPS])
def test_warp_trajectories_are_unchanged(cfg: FullbodyV2SpecConfig) -> None:
    """64 worlds dropped onto the floor with random excitation for 0.4 s.

    With deterministic atomics, contact and constraint ordering
    (``DeterminismType.ALL``) the trajectories with and without the sensors are
    bitwise equal. The default (non-deterministic) mode differs run to run by itself
    and is only printed.
    """
    off = cpu.model(OFF)
    q0 = cpu.held_stance_qpos(off)
    q0[2] += 0.05
    a = _rollout(off, q0, 200, 64, deterministic=True)
    b = _rollout(off, q0, 200, 64, deterministic=True)
    c = _rollout(cpu.model(cfg), q0, 200, 64, deterministic=True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(c, a)
    fast = [
        _rollout(mm, q0, 200, 64, deterministic=False)
        for mm in (off, off, cpu.model(cfg))
    ]
    print(
        f"non-deterministic mode: OFF vs OFF {np.abs(fast[0] - fast[1]).max():.2e}, "
        f"ON vs OFF {np.abs(fast[2] - fast[0]).max():.2e} (max |dq| after 0.4 s)"
    )


# --------------------------------------------------------------------------
# Buffers
# --------------------------------------------------------------------------


def test_worst_case_poses_fit_the_buffers_with_sensors() -> None:
    """The contacts tests' named and random poses (1024 worlds, 1 s, excitation):
    no contact, constraint or contact-sensor match overflow, and every sensor's match
    count within ``contact_sensor_maxmatch``.

    The constraint rows are gated on the per-world peak ``nefc`` read after every step,
    with 2x headroom (``<= njmax // 2``), not only on the sticky overflow bit: the
    default mode's atomics are not deterministic, so a bit alone would make the verdict
    hinge on one world near the limit. Measured on this setup: peak 236 in each of 14
    runs; 300 over 19 pose seeds (32 runs, 32768 world-episodes)."""
    m = cpu.model(ON)
    rng = np.random.default_rng(0)
    rows = [contact_cpu.pose_qpos(m, p) for p in contact_cpu.POSES]
    rows += [contact_cpu.random_qpos(m, rng) for _ in range(1024 - len(rows))]
    qpos = np.stack(rows)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wm, wd = to_warp(m, d, nworld=len(qpos), nconmax=ON.nconmax, njmax=ON.njmax)
    assert wm.opt.contact_sensor_maxmatch == sensors.CONTACT_SENSOR_MAXMATCH
    wd.qpos.assign(qpos.astype(np.float32))
    slices = [
        s for n, s in p2_slices(m).items() if n.startswith(sensors.PLANTAR_PREFIX)
    ]
    peak_found, bits = 0, 0
    peak_nefc = np.zeros(len(qpos), dtype=int)
    for step in range(500):
        if step % 10 == 0:
            wd.ctrl.assign(rng.uniform(0.0, 1.0, (len(qpos), m.nu)).astype(np.float32))
        mjwarp.step(wm, wd)
        peak_nefc = np.maximum(peak_nefc, wd.nefc.numpy())
        if step % 25 == 0:
            data = wd.sensordata.numpy()
            peak_found = max(
                peak_found, max(int(data[:, s][:, 0].max()) for s in slices)
            )
            bits |= int(np.bitwise_or.reduce(wd.overflow.numpy()))
    bits |= int(np.bitwise_or.reduce(wd.overflow.numpy()))
    usage = contacts.warp_buffer_usage(wd)
    print(
        f"{usage}; peak matched contacts per plantar sensor {peak_found}; "
        f"peak nefc {peak_nefc.max()} (world {peak_nefc.argmax()}) of njmax {ON.njmax}"
    )
    assert peak_nefc.max() <= ON.njmax // 2
    assert usage.ok, usage
    assert not bits & int(mjwarp.OverflowType.CONTACT_MATCH)
    assert peak_found <= sensors.CONTACT_SENSOR_MAXMATCH // 2


# --------------------------------------------------------------------------
# mjlab
# --------------------------------------------------------------------------


def _mjlab_env(num_envs: int):
    """A minimal mjlab env on the v2 entity with the P2.12 sensors as observations."""
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.actuator.actuator import TransmissionType
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
    from mjlab.envs.mdp import terminations as mdp_terminations
    from mjlab.managers.observation_manager import (
        ObservationGroupCfg,
        ObservationTermCfg,
    )
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.scene import SceneCfg
    from mjlab.sim import SimulationCfg

    from myosuite.envs.myo.backends.mjlab.register_mjlab_tasks import (
        MyoMuscleActivationActionCfg,
    )
    from myosuite.envs.myo.backends.mjlab.tasks.cpu_reference import (
        mujoco_cfg_from_model,
    )
    from myosuite.envs.myo.backends.mjlab.tasks.mdp import joint_loads as jl_mdp

    def spec() -> mujoco.MjSpec:
        s = build_fullbody_v2_spec(ON)
        for key in list(s.keys):
            s.delete(key)
        return s

    m = cpu.model(ON)
    q = cpu.held_stance_qpos(m)
    joint_pos = {
        f"^{m.joint(j).name}$": float(q[m.jnt_qposadr[j]])
        for j in range(m.njnt)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    }
    tendons = tuple(m.tendon(int(t)).name for t in m.actuator_trnid[:, 0])
    entity = EntityCfg(
        spec_fn=spec,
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
    terms = {
        "knee_r_bw": ObservationTermCfg(
            func=jl_mdp.joint_contact_force_bw, params={"cut": "knee_r"}
        ),
        "plantar_r": ObservationTermCfg(
            func=jl_mdp.plantar_normal_forces, params={"side": "r"}
        ),
        "grf_l": ObservationTermCfg(func=jl_mdp.ground_reaction, params={"side": "l"}),
    }
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(num_envs=num_envs, entities={"robot": entity}),
        decimation=5,
        episode_length_s=10.0,
        observations={
            "telemetry": ObservationGroupCfg(terms=terms, concatenate_terms=False)
        },
        actions={
            "muscles": MyoMuscleActivationActionCfg(
                entity_name="robot",
                actuator_names=tuple(m.actuator(a).name for a in range(m.nu)),
                tendon_names=tendons,
                action_mode="excitation",
            )
        },
        terminations={
            "time_out": TerminationTermCfg(
                func=mdp_terminations.time_out, time_out=True
            )
        },
        sim=SimulationCfg(
            mujoco=mujoco_cfg_from_model(m),
            nconmax=ON.nconmax,
            njmax=ON.njmax,
            contact_sensor_maxmatch=sensors.CONTACT_SENSOR_MAXMATCH,
        ),
    )
    return ManagerBasedRlEnv(cfg=cfg, device=DEVICE)


def test_mjlab_reads_the_sensors_per_world_on_device() -> None:
    """Scene sensors are views of Warp's ``sensordata`` (no copies), the observation
    terms batch them, and world 0 matches CPU MuJoCo on the same state."""
    env = _mjlab_env(8)
    try:
        sim, m = env.sim, env.sim.mj_model
        env.reset()
        dim = env.action_manager.total_action_dim
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        for _ in range(20):
            obs, *_ = env.step(0.2 * torch.rand((8, dim), device=DEVICE, generator=gen))
        tele = obs["telemetry"]
        assert tele["knee_r_bw"].shape == (8, 3) and tele["knee_r_bw"].is_cuda
        assert tele["plantar_r"].shape == (8, 7)
        assert tele["grf_l"].shape == (8, 7)
        names = list(p2_slices(cpu.model(ON)))
        for name in names:
            view = env.scene.sensors[f"robot/{name}"].data
            s = m.sensor(f"robot/{name}")
            assert view.data_ptr() == sim.data.sensordata[:, s.adr[0]].data_ptr()
            assert view.shape == (8, s.dim[0])
        d = mujoco.MjData(m)
        d.qpos[:] = sim.data.qpos[0].cpu().numpy()
        d.qvel[:] = sim.data.qvel[0].cpu().numpy()
        d.act[:] = sim.data.act[0].cpu().numpy()
        d.ctrl[:] = sim.data.ctrl[0].cpu().numpy()
        mujoco.mj_forward(m, d)
        sim.forward()
        bw = cpu.body_weight(cpu.model(ON))
        worst = 0.0
        for name in names:
            s = m.sensor(f"robot/{name}")
            sl = slice(s.adr[0], s.adr[0] + s.dim[0])
            worst = max(
                worst,
                float(
                    np.abs(
                        sim.data.sensordata[0, sl].cpu().numpy() - d.sensordata[sl]
                    ).max()
                ),
            )
        print(
            f"mjlab world 0 vs CPU, worst P2.12 sensor difference {worst:.3f} N ({worst / bw:.2e} BW)"
        )
        assert worst < 0.01 * bw
        grf = tele["grf_l"]
        print("left foot GRF/CoP/Tz of 8 worlds:", grf.cpu().numpy().round(3))
    finally:
        env.close()


# --------------------------------------------------------------------------
# Cost
# --------------------------------------------------------------------------

VARIANTS = {
    "off": (OFF, False),
    "joint_loads": (GROUPS["joint_loads"], False),
    "plantar": (GROUPS["plantar"], False),
    "all": (ON, False),
    "off+rne_once_per_env_step": (OFF, True),
}
DECIMATION = 5


def _mem_mb() -> float:
    """Warp's device mempool in use [MB] (Warp data and graph allocations)."""
    return wp.get_mempool_used_mem_current(DEVICE) / 2**20


@pytest.mark.slow
def test_throughput_and_memory_per_sensor_group() -> None:
    """Env-steps/s (5 physics steps each, one CUDA graph) from standing with random
    excitation, and device memory of the data plus graph, per sensor group."""
    rows = []
    for name, (cfg, rne) in VARIANTS.items():
        m = cpu.model(cfg)
        for n in (1024, 4096):
            torch.cuda.synchronize()
            base = _mem_mb()
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            wm, wd = to_warp(m, d, nworld=n, nconmax=cfg.nconmax, njmax=cfg.njmax)
            wd.qpos.assign(
                np.tile(cpu.held_stance_qpos(cpu.model(OFF)), (n, 1)).astype(np.float32)
            )
            rng = np.random.default_rng(0)
            wd.ctrl.assign(rng.uniform(0, 1, (n, m.nu)).astype(np.float32))
            for _ in range(50):
                mjwarp.step(wm, wd)
            with wp.ScopedCapture() as capture:
                for _ in range(DECIMATION):
                    mjwarp.step(wm, wd)
                if rne:
                    mjwarp.rne_postconstraint(wm, wd)
            wp.synchronize()
            tic = time.perf_counter()
            for _ in range(100):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            rate = n * 100 / (time.perf_counter() - tic)
            mem = _mem_mb() - base
            usage = contacts.warp_buffer_usage(wd)
            rows.append((name, n, rate, mem))
            print(
                f"{name:28s} n={n}: {rate:10,.0f} env-steps/s  device mem {mem:8.0f} MB  {usage}"
            )
            assert usage.ok
            del wd, wm, capture
    base = {n: r for name, n, r, _ in rows if name == "off"}
    for name, n, rate, _ in rows:
        print(f"{name:28s} n={n}: {100 * (1 - rate / base[n]):+.1f}% slower than off")
