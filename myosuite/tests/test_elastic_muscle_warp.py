"""MuJoCo Warp tests of the elastic-tendon muscle: CPU parity, batching, graph capture."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

from mujoco_warp._src.types import vec10  # noqa: E402

from myosuite.envs.myo.backends.mjlab import elastic_muscle_warp as emw  # noqa: E402
from myosuite.physics import elastic_muscle as em  # noqa: E402
from myosuite.tests.test_elastic_muscle_cpu import (  # noqa: E402
    PAIR,
    make_model,
    rajagopal_params,
    reset_equilibrium,
)

pytestmark = pytest.mark.tier2

NSTEP = 200


def _require_gpu() -> None:
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device required")


def _warp_model(
    model: mujoco.MjModel, data: mujoco.MjData, nworld: int
) -> tuple[object, object, emw.ElasticMuscleCallbacks]:
    wm = mjwarp.put_model(model)
    wd = mjwarp.put_data(model, data, nworld=nworld)
    cbs = emw.make_callbacks(wm, emw.elastic_actuator_ids(model))
    wm.callback.act_dyn = cbs.act_dyn
    wm.callback.act_gain = cbs.act_gain
    wm.callback.act_bias = cbs.act_bias
    return wm, wd, cbs


def _controls(nworld: int, nu: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    held = rng.uniform(0.0, 1.0, (NSTEP // 20 + 1, nworld, nu))
    return np.repeat(held, 20, axis=0)[:NSTEP]


def _run_cpu(integrator: str, ctrl: np.ndarray, wrap: bool) -> dict[str, np.ndarray]:
    params = rajagopal_params(PAIR)
    handle = em.install_cpu_callbacks()
    try:
        model, data = make_model(params, integrator=integrator, wrap=wrap)
        reset_equilibrium(model, data, 0.05, qpos=0.05)
        ids = em.elastic_actuator_ids(model)
        adr = model.actuator_actadr[ids]
        out = {"qfrc": [], "lm": [], "force": [], "qpos": []}
        for k in range(ctrl.shape[0]):
            data.ctrl[:] = ctrl[k]
            mujoco.mj_step(model, data)
            out["qfrc"].append(data.qfrc_actuator.copy())
            out["force"].append(data.actuator_force.copy())
            out["lm"].append(data.act[adr].copy())
            out["qpos"].append(data.qpos.copy())
    finally:
        handle.restore()
    return {k: np.array(v) for k, v in out.items()}


def _run_warp(
    integrator: str, ctrl: np.ndarray, wrap: bool, capture: bool = False
) -> dict[str, np.ndarray]:
    params = rajagopal_params(PAIR)
    model, data = make_model(params, integrator=integrator, wrap=wrap)
    handle = em.install_cpu_callbacks()
    try:
        reset_equilibrium(model, data, 0.05, qpos=0.05)
    finally:
        handle.restore()
    nworld = ctrl.shape[1]
    wm, wd, _ = _warp_model(model, data, nworld)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    ctrl_wp = wp.array(ctrl[0].astype(np.float32), dtype=float)
    out = {"qfrc": [], "lm": [], "force": [], "qpos": []}
    graph = None
    for k in range(ctrl.shape[0]):
        ctrl_wp.assign(ctrl[k].astype(np.float32))
        wp.copy(wd.ctrl, ctrl_wp)
        if capture and k == 0:
            mjwarp.step(wm, wd)  # warm-up compiles the kernels outside the capture
            reset = mjwarp.put_data(model, data, nworld=nworld)
            for name in ("qpos", "qvel", "act", "time"):
                wp.copy(getattr(wd, name), getattr(reset, name))
            with wp.ScopedCapture() as cap:
                mjwarp.step(wm, wd)
            graph = cap.graph
            # The capture only recorded the launches: replay the first step for real.
            for name in ("qpos", "qvel", "act", "time"):
                wp.copy(getattr(wd, name), getattr(reset, name))
        if graph is not None:
            wp.capture_launch(graph)
        else:
            mjwarp.step(wm, wd)
        out["qfrc"].append(wd.qfrc_actuator.numpy())
        out["force"].append(wd.actuator_force.numpy())
        out["lm"].append(wd.act.numpy()[:, adr])
        out["qpos"].append(wd.qpos.numpy())
    return {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize("integrator", ["Euler", "implicitfast"])
@pytest.mark.parametrize("wrap", [False, True])
def test_cpu_vs_warp_parity(integrator: str, wrap: bool) -> None:
    _require_gpu()
    ctrl = _controls(1, 3)
    cpu = _run_cpu(integrator, ctrl[:, 0], wrap)
    gpu = _run_warp(integrator, ctrl, wrap)
    dq = np.abs(gpu["qfrc"][:, 0] - cpu["qfrc"])
    dlm = np.abs(gpu["lm"][:, 0] - cpu["lm"])
    dq0 = np.abs(gpu["qfrc"][0, 0] - cpu["qfrc"][0])
    scale = np.max(np.abs(cpu["qfrc"]))
    print(
        f"\n[{integrator} wrap={wrap}] {NSTEP} steps: max|dtorque| {dq.max():.3e} N m "
        f"(step 1: {dq0.max():.3e}; max torque {scale:.1f}), max|dlm| {dlm.max():.3e}, "
        f"max|dqpos| {np.abs(gpu['qpos'][:, 0] - cpu['qpos']).max():.3e} rad"
    )
    assert np.all(np.isfinite(gpu["qfrc"]))
    assert dq.max() < 1e-3 * scale
    assert dlm.max() < 1e-3


def test_batched_worlds_match_cpu() -> None:
    """1024 worlds, per-world excitation; spot-check worlds against CPU float64 runs."""
    _require_gpu()
    nworld = 1024
    ctrl = _controls(nworld, 3, seed=1)
    gpu = _run_warp("Euler", ctrl, wrap=False)
    assert np.all(np.isfinite(gpu["qfrc"])) and np.all(np.isfinite(gpu["lm"]))
    assert np.std(gpu["qpos"][-1, :, 0]) > 1e-3
    for w in (0, 511, 1023):
        cpu = _run_cpu("Euler", ctrl[:, w], wrap=False)
        dq = np.abs(gpu["qfrc"][:, w] - cpu["qfrc"]).max()
        print(f"\nworld {w}: max|dtorque| {dq:.3e} N m")
        assert dq < 1e-3 * np.max(np.abs(cpu["qfrc"]))


def test_graph_capture_replays_callbacks() -> None:
    _require_gpu()
    ctrl = _controls(64, 3, seed=2)
    eager = _run_warp("Euler", ctrl, wrap=False)
    graph = _run_warp("Euler", ctrl, wrap=False, capture=True)
    diff = np.abs(eager["qfrc"] - graph["qfrc"]).max()
    print(f"\ngraph vs eager max|dtorque| {diff:.3e}")
    assert np.all(np.abs(graph["lm"][-1] - graph["lm"][0]) > 0)
    assert diff < 1e-4 * np.max(np.abs(eager["qfrc"]))


def test_warp_equilibrium_matches_cpu() -> None:
    _require_gpu()
    params = rajagopal_params(PAIR)
    model, data = make_model(params)
    handle = em.install_cpu_callbacks()
    try:
        reset_equilibrium(model, data, 0.3, qpos=0.1)
    finally:
        handle.restore()
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    expected = data.act[adr].copy()
    data.act[adr] = 1.0
    wm, wd, _ = _warp_model(model, data, 4)
    mjwarp.forward(wm, wd)
    emw.initialize_fiber_lengths(wm, wd, ids)
    got = wd.act.numpy()[:, adr]
    print(f"\nequilibrium fiber length max|d| {np.abs(got - expected).max():.3e}")
    np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), atol=1e-5)


def test_warp_needs_retag_to_integrate_user_activation() -> None:
    """mujoco-warp 4.1 leaves user activation states unchanged; the INTEGRATOR re-tag fixes it."""
    _require_gpu()
    params = rajagopal_params(PAIR)
    model, data = make_model(params)
    handle = em.install_cpu_callbacks()
    try:
        reset_equilibrium(model, data, 0.05)
    finally:
        handle.restore()
    data.ctrl[:] = 1.0
    ids = em.elastic_actuator_ids(model)
    act_idx = model.actuator_actadr[ids] + 1
    raw_m = mjwarp.put_model(model)
    raw_d = mjwarp.put_data(model, data, nworld=1)
    raw_m.callback.act_dyn = emw.make_callbacks(mjwarp.put_model(model), ids).act_dyn
    mjwarp.step(raw_m, raw_d)
    assert np.array_equal(
        raw_d.act.numpy()[0, act_idx], data.act[act_idx].astype(np.float32)
    )
    wm, wd, _ = _warp_model(model, data, 1)
    mjwarp.step(wm, wd)
    assert np.all(wd.act.numpy()[0, act_idx] > data.act[act_idx])


@wp.kernel
def _curves_kernel(
    lm: wp.array[float],
    v: wp.array[float],
    lt: wp.array[float],
    dp: vec10,
    gp: vec10,
    bp: vec10,
    out: wp.array2d[float],
):
    i = wp.tid()
    a = emw.active_force_length(lm[i], dp, -1.0)
    p = emw.passive_force_length(lm[i], bp[0], gp[9], -1.0)
    f = emw.force_velocity(v[i], bp, -1.0)
    t = emw.tendon_force_length(lt[i], gp[8], -1.0)
    for k in range(2):
        out[i, k] = a[k]
        out[i, 2 + k] = p[k]
        out[i, 4 + k] = f[k]
        out[i, 6 + k] = t[k]


@pytest.mark.parametrize("curves", ["rajagopal", "opensim_default"])
def test_warp_curves_match_exact_bezier(curves: str) -> None:
    """float32 Bezier evaluation in the kernels vs the exact float64 curves."""
    _require_gpu()
    if curves == "rajagopal":
        p = rajagopal_params(("soleus_r",))
    else:
        p = em.ElasticMuscleParams.create(1000.0, 0.1, 0.2)
    dyn, gain, bias = p.prm_arrays()
    lm = np.linspace(0.1, 2.6, 50001).astype(np.float32)
    v = np.linspace(-1.3, 1.3, 50001).astype(np.float32)
    lt = np.linspace(0.98, 1.12, 50001).astype(np.float32)
    out = wp.zeros((lm.size, 8), dtype=float)
    wp.launch(
        _curves_kernel,
        dim=lm.size,
        inputs=[
            wp.array(lm, dtype=float),
            wp.array(v, dtype=float),
            wp.array(lt, dtype=float),
            vec10(*dyn[0].tolist()),
            vec10(*gain[0].tolist()),
            vec10(*bias[0].tolist()),
        ],
        outputs=[out],
    )
    got = out.numpy().astype(np.float64)
    exact = em.millard_curves(p)
    worst = {}
    for k, (name, x) in enumerate(
        (
            ("active_force_length", lm),
            ("passive_force_length", lm),
            ("force_velocity", v),
            ("tendon", lt),
        )
    ):
        y, d = exact[name].evaluate(x.astype(np.float64)[:, None])
        worst[name] = (
            np.abs(got[:, 2 * k] - y[:, 0]).max(),
            np.max(
                np.abs(got[:, 2 * k + 1] - d[:, 0]) / np.maximum(1.0, np.abs(d[:, 0]))
            ),
        )
    print(f"\n[{curves}] max |value error|, max relative slope error: {worst}")
    for value_err, slope_err in worst.values():
        assert value_err < 2e-5 and slope_err < 1e-3


def test_per_world_curve_parameters() -> None:
    """Curve parameters in ``biasprm`` / ``dynprm`` are read per world."""
    _require_gpu()
    params = rajagopal_params(PAIR)
    model, data = make_model(params)
    handle = em.install_cpu_callbacks()
    try:
        reset_equilibrium(model, data, 1.0)
    finally:
        handle.restore()
    ids = em.elastic_actuator_ids(model)
    wm, wd, _ = _warp_model(model, data, 2)
    # World 1: a flatter force-velocity curve at v = 0 and a steeper ascending limb.
    bias = np.repeat(model.actuator_biasprm[None], 2, axis=0)
    dyn = np.repeat(model.actuator_dynprm[None], 2, axis=0)
    k_iso = em.BIASPRM_LAYOUT.index("fv_isometric_slope")
    k_slope = em.DYNPRM_LAYOUT.index("afl_shallow_slope")
    bias[1, ids, k_iso] = 2.0
    dyn[1, ids, k_slope] = 0.3
    wm.actuator_biasprm = wp.array(bias, dtype=vec10)
    wm.actuator_dynprm = wp.array(dyn, dtype=vec10)
    wd.ctrl.assign(np.ones((2, model.nu), dtype=np.float32))
    wd.qvel.assign(np.full((2, model.nv), 2.0, dtype=np.float32))
    mjwarp.forward(wm, wd)
    adr = model.actuator_actadr[ids]
    lm_dot = wd.act_dot.numpy()[:, adr]
    for w, (b, d) in enumerate(((bias[0], dyn[0]), (bias[1], dyn[1]))):
        p = em.ElasticMuscleParams.from_prm(d[ids], model.actuator_gainprm[ids], b[ids])
        res = em.elastic_muscle_step(
            data.act[adr],
            data.act[adr + 1],
            np.ones(len(ids)),
            wd.actuator_length.numpy()[w, ids],
            wd.actuator_velocity.numpy()[w, ids],
            float(model.opt.timestep),
            p,
        )
        np.testing.assert_allclose(lm_dot[w], res.fiber_rate, rtol=1e-3, atol=1e-3)
    el = ~params.rigid
    change = np.abs(lm_dot[1, el] - lm_dot[0, el]) / np.abs(lm_dot[0, el])
    print(f"\nrelative change of the elastic fiber rates in world 1: {change}")
    assert change.min() > 0.05


TIBPOST_L_CALF = (
    [0.01, 0.04, 0.0, 8.0, 0.25, 0.77, 1.9, 0.75, 0.0, 20120.0],
    [757.4777995224588, 0.0378, 0.2851297137196798, 0.22648907, 7.0, 0.1, 1.4706289056333368, 1.0, 0.049,
     0.6552100807639725],
    [-0.044789919236027445, 0.0, 0.25, 5.0, 0.0, 0.15, 1.4, 0.6, 0.9, 0.0],
)  # fmt: skip
"""``tibpost_l``'s ``dynprm`` / ``gainprm`` / ``biasprm`` on the ``ref_male_calf_elastic`` body."""
TIBPOST_L_RESET_LENGTH = 0.3195423630376262
"""Its MTU length [m] at the reference start of the twin-parity clip with the thoracic spine,
where the CPU and Warp resets put the fiber at 0.93767 and 0.95531."""


def test_slack_equilibrium_is_at_tendon_slack_length() -> None:
    """At zero activation, with the tendon slack and the fiber below its passive slack length,
    every fiber length in between has zero tendon and fiber force. Both backends must return the
    limit of the equilibrium as the activation goes to zero: the fiber length that puts the
    tendon at its slack length (``rigid_fiber_length``)."""
    p = em.ElasticMuscleParams.from_prm(*(np.array([row]) for row in TIBPOST_L_CALF))
    model, data = make_model(p)
    ids = em.elastic_actuator_ids(model)
    adr = model.actuator_actadr[ids]
    lmt = np.append(np.linspace(0.3185, 0.3200, 2001), TIBPOST_L_RESET_LENGTH)
    n = lmt.size
    target = em.rigid_fiber_length(lmt, p)
    assert target.max() < 1.0 + float(p.passive_fiber_strain_at_zero[0])
    rows = p.select([0] * n)
    np.testing.assert_allclose(
        em.equilibrium_fiber_length(lmt, 1e-12, rows), target, atol=1e-5
    )
    cpu = em.equilibrium_fiber_length(lmt, 0.0, rows)
    wm = mjwarp.put_model(model)
    wd = mjwarp.put_data(model, data, nworld=n)
    length = np.zeros((n, model.nu), dtype=np.float32)
    length[:, ids[0]] = lmt
    wd.actuator_length.assign(length)
    wd.act.assign(np.zeros((n, model.na), dtype=np.float32))
    emw.initialize_fiber_lengths(wm, wd, ids)
    got = wd.act.numpy()[:, adr[0]]
    for name, lm in (("cpu", cpu), ("warp", got)):
        err = np.abs(lm - target)
        print(
            f"\n{name}: max|lm - slack-tendon lm| {err.max():.3e}, {(err > 1e-4).sum()} of {n} off by > 1e-4"
        )
    np.testing.assert_allclose(cpu, target, atol=1e-6)
    np.testing.assert_allclose(got, target, atol=1e-4)
