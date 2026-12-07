"""P1.8 contact pass on MuJoCo Warp: buffers, CPU parity, stability, throughput."""

from __future__ import annotations

import copy
import dataclasses
import time

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import contacts
from myosuite.tests import test_fullbody_v2_p1_contacts as cpu

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

if not wp.is_cuda_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

ON, OFF = cpu.ON, cpu.OFF


def variant_model(
    cfg: FullbodyV2SpecConfig,
    cone: int | None = None,
    foot_condim: int | None = None,
    impratio: float | None = None,
) -> mujoco.MjModel:
    """Full body of *cfg*, optionally with another cone, foot ``condim`` or impratio."""
    spec = build_fullbody_v2_spec(cfg)
    if cone is not None:
        spec.option.cone = cone
    if impratio is not None:
        spec.option.impratio = impratio
    if foot_condim is not None:
        for name in contacts.side_names(contacts.FOOT_GEOMS):
            spec.geom(name).condim = foot_condim
    return spec.compile()


def put_model(model: mujoco.MjModel, warn: bool = True) -> object:
    """Warp model that prints buffer overflows only (not solver-iteration limits)."""
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = (
        int(
            mjwarp.OverflowType.NEFC
            | mjwarp.OverflowType.BROADPHASE
            | mjwarp.OverflowType.NARROWPHASE
        )
        if warn
        else 0
    )
    return wm


def iteration_limited(wd: object) -> int:
    """Worlds that hit the solver or discrete-integrator iteration limit."""
    return int((wd.overflow.numpy() & int(mjwarp.OverflowType.ITERATIONS) > 0).sum())


def batched_data(
    model: mujoco.MjModel, qpos: np.ndarray, nconmax: int, njmax: int
) -> object:
    """Warp data with one world per row of *qpos* (zero velocity)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wd = mjwarp.put_data(model, data, nworld=len(qpos), nconmax=nconmax, njmax=njmax)
    wd.qpos.assign(qpos.astype(np.float32))
    return wd


def run(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    steps: int,
    *,
    nconmax: int,
    njmax: int,
    excite: bool = False,
    warn: bool = True,
) -> tuple[contacts.BufferUsage, np.ndarray, int]:
    """Step every world *steps* times.

    Returns:
        Peak buffer use, peak |qvel| per world, and the number of worlds that
        hit a solver iteration limit.
    """
    wm = put_model(model, warn)
    wd = batched_data(model, qpos, nconmax, njmax)
    rng = np.random.default_rng(0)
    peak_con = peak_efc = 0
    peak_pool = 0.0
    peak_qvel = np.zeros(len(qpos))
    for step in range(steps):
        if excite and step % 10 == 0:
            wd.ctrl.assign(rng.uniform(0, 1, (len(qpos), model.nu)).astype(np.float32))
        mjwarp.step(wm, wd)
        if step % 5 == 0 or step == steps - 1:
            usage = contacts.warp_buffer_usage(wd)
            peak_con = max(peak_con, usage.max_contacts)
            peak_efc = max(peak_efc, usage.max_constraints)
            peak_pool = max(peak_pool, usage.pool_fraction)
            qvel = np.abs(wd.qvel.numpy()).max(axis=1)
            peak_qvel = np.maximum(peak_qvel, np.where(np.isfinite(qvel), qvel, np.inf))
    usage = contacts.warp_buffer_usage(wd)
    peak = dataclasses.replace(
        usage,
        max_contacts=peak_con,
        max_constraints=peak_efc,
        pool_fraction=max(peak_pool, usage.pool_fraction),
    )
    return peak, peak_qvel, iteration_limited(wd)


def worst_case_qpos(model: mujoco.MjModel, n_random: int) -> np.ndarray:
    """Every :data:`~cpu.POSES` pose plus *n_random* random poses at the floor."""
    rng = np.random.default_rng(0)
    rows = [cpu.pose_qpos(model, pose) for pose in cpu.POSES]
    rows += [cpu.random_qpos(model, rng) for _ in range(n_random)]
    return np.stack(rows)


@pytest.mark.parametrize("fingers", [False, True], ids=["no_fingers", "fingers"])
def test_worst_case_contacts_fit_the_buffers(fingers: bool) -> None:
    """Named poses plus 1016 random ones, dropped for 1 s, with random excitation."""
    cfg = dataclasses.replace(ON, enable_fingers=fingers)
    model = cpu.full_model(cfg)
    qpos = worst_case_qpos(model, 1024 - len(cpu.POSES))
    usage, qvel, limited = run(
        model, qpos, 500, nconmax=cfg.nconmax, njmax=cfg.njmax, excite=True
    )
    print(
        f"fingers={fingers}: {usage}, worlds |qvel| > 100: {int((qvel > 100).sum())}, "
        f"iteration-limited: {limited}"
    )
    assert usage.ok, usage
    assert 2 * usage.max_contacts <= cfg.nconmax
    assert 2 * usage.max_constraints <= cfg.njmax
    assert usage.pool_fraction <= 0.5


CONTACT_OVERFLOWS = frozenset({"BROADPHASE", "NARROWPHASE"})


def test_mutation_small_buffers_report_overflow() -> None:
    """An undersized contact pool or constraint buffer is reported by its own flags.

    A contact pool smaller than the broadphase candidate pairs sets BROADPHASE;
    MuJoCo Warp then runs narrowphase only on the pairs that fit (in atomic
    order), so NARROWPHASE is set only when those alone yield more contacts
    than the pool holds. Either flag is a contact-pool overflow.
    """
    model = cpu.full_model(ON)
    qpos = worst_case_qpos(model, 0)
    contact, _, _ = run(model, qpos, 50, nconmax=4, njmax=ON.njmax, warn=False)
    rows, _, _ = run(model, qpos, 50, nconmax=ON.nconmax, njmax=64, warn=False)
    print("small contact pool:", contact, "small njmax:", rows)
    assert set(contact.overflow) & CONTACT_OVERFLOWS
    assert "NEFC" not in contact.overflow
    assert "NEFC" in rows.overflow
    assert not set(rows.overflow) & CONTACT_OVERFLOWS


@pytest.mark.parametrize("shear", [0.0, 0.2])
def test_foot_contact_force_matches_cpu(shear: float) -> None:
    """Loaded foot on the plane: total contact force on CPU and Warp after 0.5 s."""
    model, data = cpu.foot_rig(ON, "xyz")
    weight = float(model.body_mass[1]) * cpu.GRAVITY
    data.xfrc_applied[1, 0] = shear * weight
    wm = put_model(model)
    wd = mjwarp.put_data(model, data, nworld=1, nconmax=16, njmax=64)
    wd.xfrc_applied.assign(data.xfrc_applied[None].astype(np.float32))
    for _ in range(250):
        mujoco.mj_step(model, data)
        mjwarp.step(wm, wd)
    cpu_force = data.qfrc_constraint.copy()
    warp_force = wd.qfrc_constraint.numpy()[0]
    print(
        "cpu",
        cpu_force,
        "warp",
        warp_force,
        "ncon",
        data.ncon,
        int(wd.nacon.numpy()[0]),
    )
    assert int(wd.nacon.numpy()[0]) == data.ncon
    np.testing.assert_allclose(warp_force, cpu_force, atol=1e-3 * weight)
    np.testing.assert_allclose(cpu_force[2], weight, rtol=1e-3)
    assert contacts.warp_buffer_usage(wd).ok


def old_contact_params(model: mujoco.MjModel) -> mujoco.MjModel:
    """A copy of *model* with myo_sim's contact parameters: MuJoCo's default
    ``solref``/``solimp`` on every geom and ``impratio`` 1 (cone unchanged)."""
    model = copy.copy(model)
    model.geom_solref[:] = (0.02, 1.0)
    model.geom_solimp[:] = (0.9, 0.95, 0.001, 0.5, 2.0)
    model.opt.impratio = 1.0
    return model


def peak_speeds(model: mujoco.MjModel, label: str, integrator: str) -> np.ndarray:
    """Peak |qvel| per world: named plus random poses, 2 s of random excitation."""
    qpos = worst_case_qpos(model, 256 - len(cpu.POSES))
    usage, qvel, limited = run(
        model, qpos, 1000, nconmax=ON.nconmax, njmax=ON.njmax, excite=True
    )
    assert usage.ok, usage
    assert np.all(np.isfinite(qvel)) and qvel.max() < 1e3
    print(
        f"{integrator} {label}: named-pose peak |qvel| "
        f"{dict(zip(cpu.POSES, qvel[: len(cpu.POSES)].round(1)))}, median "
        f"{np.median(qvel):.1f}, p99 {np.quantile(qvel, 0.99):.1f}, "
        f"max {qvel.max():.1f}, iteration-limited {limited}"
    )
    return qvel


@pytest.mark.parametrize("integrator", cpu.INTEGRATORS)
def test_elliptic_cone_is_stable_under_each_integrator(integrator: str) -> None:
    """The cone alone: elliptic vs pyramidal at the pass's contact parameters.

    Same ``solref``/``solimp`` and ``impratio`` 4 on both (the soft normal
    impedance needs it on either cone; at 1 the pyramid creeps). Every world
    stays finite and bounded, and the elliptic model moves no faster than the
    pyramidal one from the same states. Peak joint speeds under full random
    excitation reach ~60-90 rad/s on either (wrist/finger flicks), so the bound
    is relative.
    """
    cfg = dataclasses.replace(ON, integrator=integrator)
    elliptic = cpu.full_model(cfg)
    pyramidal = copy.copy(elliptic)
    pyramidal.opt.cone = int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
    assert pyramidal.opt.impratio == contacts.IMPRATIO
    peaks = {
        "elliptic": peak_speeds(elliptic, "elliptic", integrator),
        "pyramidal": peak_speeds(pyramidal, "pyramidal", integrator),
    }
    assert np.median(peaks["elliptic"]) <= 1.1 * np.median(peaks["pyramidal"])


STIFFNESS_SPEEDUP = 1.2
"""Largest allowed rise of the median per-world peak |qvel| from the contact
parameters alone. Measured 1.15 (euler), 1.11 (implicitfast), 1.16 (discrete);
time constants 2-4 ms with either impedance give the same 1.15-1.16 (Slurm
66881864), while an underdamped contact (damping ratio 0.5 / 0.2 instead of 1)
gives 1.20 / 1.24 (66882212)."""


@pytest.mark.parametrize("integrator", cpu.INTEGRATORS)
def test_contact_stiffness_sharpens_impacts_within_bounds(integrator: str) -> None:
    """The contact parameters alone: the pass's vs myo_sim's, both elliptic.

    Stiffer contacts stop limbs over 4 ms instead of 20 ms, so peak joint
    speeds after impacts rise; the median per-world peak may rise by at most
    :data:`STIFFNESS_SPEEDUP`.
    """
    model = cpu.full_model(dataclasses.replace(ON, integrator=integrator))
    new = peak_speeds(model, "new contacts", integrator)
    old = peak_speeds(old_contact_params(model), "old contacts", integrator)
    ratio = np.median(new) / np.median(old)
    print(f"{integrator}: median peak |qvel| ratio new / old {ratio:.3f}")
    assert ratio <= STIFFNESS_SPEEDUP


def test_mutation_bouncy_contacts_exceed_the_speedup_bound() -> None:
    """Damping ratio 0.2 instead of 1: impacts rebound and the bound trips."""
    model = cpu.full_model(ON)
    bouncy = copy.copy(model)
    bouncy.geom_solref[model.geom_bodyid > 0, 1] = 0.2
    new = peak_speeds(bouncy, "damping ratio 0.2", "discrete")
    old = peak_speeds(old_contact_params(model), "old contacts", "discrete")
    ratio = np.median(new) / np.median(old)
    print(f"damping ratio 0.2: median peak |qvel| ratio {ratio:.3f}")
    assert ratio > STIFFNESS_SPEEDUP


def test_noslip_is_unsupported_with_discrete() -> None:
    model = cpu.full_model(ON)
    model.opt.noslip_iterations = 2
    assert int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    with pytest.raises(NotImplementedError, match="noslip"):
        mjwarp.put_model(model)


THROUGHPUT_VARIANTS = {
    "baseline_pyramidal_c3": (OFF, None, None, None),
    "elliptic_c3": (ON, None, 3, None),
    "elliptic_c4": (ON, None, None, None),
    "elliptic_c6": (ON, None, 6, None),
    "pyramidal_c4": (ON, int(mujoco.mjtCone.mjCONE_PYRAMIDAL), None, None),
    "elliptic_c4_impratio10": (ON, None, None, 10.0),
    "elliptic_c4_buffers_1024_2048": (
        dataclasses.replace(ON, nconmax=1024, njmax=2048),
        None,
        None,
        None,
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("integrator", ["discrete", "euler"])
@pytest.mark.parametrize("fingers", [False, True], ids=["no_fingers", "fingers"])
def test_throughput(integrator: str, fingers: bool) -> None:
    """Env-steps/s at 1024 and 4096 worlds from standing with random excitation."""
    rows = []
    for name, (base, cone, condim, impratio) in THROUGHPUT_VARIANTS.items():
        cfg = dataclasses.replace(base, integrator=integrator, enable_fingers=fingers)
        model = variant_model(cfg, cone, condim, impratio)
        wm = put_model(model)
        for n in (1024, 4096):
            rng = np.random.default_rng(0)
            qpos = np.tile(cpu.pose_qpos(model, "standing"), (n, 1))
            wd = batched_data(model, qpos, cfg.nconmax, cfg.njmax)
            wd.ctrl.assign(rng.uniform(0, 1, (n, model.nu)).astype(np.float32))
            for _ in range(100):
                mjwarp.step(wm, wd)
            with wp.ScopedCapture() as capture:
                mjwarp.step(wm, wd)
            wp.synchronize()
            tic = time.perf_counter()
            for _ in range(300):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            rate = n * 300 / (time.perf_counter() - tic)
            usage = contacts.warp_buffer_usage(wd)
            rows.append((name, n, rate, usage))
            print(
                f"{integrator} fingers={fingers} {name} n={n}: {rate:,.0f} steps/s {usage}"
            )
            assert usage.ok
            del wd, capture
    assert all(r[2] > 0 for r in rows)
