# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""MuJoCo Warp callbacks for the elastic-tendon muscle of :mod:`myosuite.physics.elastic_muscle`.

The kernels are a float32 port of the NumPy model and read the muscle parameters from the
actuators' ``dynprm`` / ``gainprm`` (per-world batched arrays are supported).

mujoco-warp 4.1 calling convention (``forward.fwd_actuation``): the built-in actuator kernel
runs first and, for a user actuator, writes ``act_dot[act_last] = 0`` (the other elements of
the block keep stale values) and ``actuator_force = 0``; then ``act_dyn(m, d)``,
``act_gain(m, d)`` and ``act_bias(m, d)`` run once each for the whole batch. Unlike CPU
MuJoCo there is no ``gain * act + bias`` composition, so :func:`make_callbacks` writes every
``act_dot`` element in ``act_dyn`` and the whole force in ``act_gain``; ``act_bias`` is
``None``. Tendon-actuator force limits are applied afterwards by mujoco-warp.

mujoco-warp 4.1 does not integrate user activation states: ``support.next_act`` returns
``act`` unchanged for ``DynType.USER`` (CPU MuJoCo applies Euler). :func:`make_callbacks`
therefore re-tags the elastic actuators of the *Warp* model as ``DynType.INTEGRATOR``, whose
update is plain Euler over every element of the block (no clamping: ``actlimited`` is off).
The built-in kernel then writes ``act_dot[act_last] = ctrl``, which ``act_dyn`` overwrites;
gain/bias stay ``USER`` (zero built-in force, no implicit-derivative term). The host
``MjModel`` is not touched.

The callbacks only launch kernels on arrays allocated up front, so they can be captured in
a CUDA graph (``env.sim.set_callbacks(...)`` in the patched mjlab re-captures the step).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.types import vec10

from myosuite.physics import elastic_muscle as em

_B1 = wp.constant(wp.vec3(*em._B1.tolist()))
_B2 = wp.constant(wp.vec3(*em._B2.tolist()))
_B3 = wp.constant(wp.vec3(*em._B3.tolist()))
_B4 = wp.constant(wp.vec3(*em._B4.tolist()))
_KPE = wp.constant(em.KPE)
_C1 = wp.constant(em.C1)
_C2 = wp.constant(em.C2)
_C3 = wp.constant(em.C3)
_D1 = wp.constant(em.D1)
_D2 = wp.constant(em.D2)
_D3 = wp.constant(em.D3)
_D4 = wp.constant(em.D4)
_LM_MIN = wp.constant(em.MIN_NORM_FIBER_LENGTH)
_LM_MAX = wp.constant(em.MAX_NORM_FIBER_LENGTH)
_MAX_EXP = wp.constant(em.MAX_TENDON_EXPONENT)
_NEWTON_ITERS = wp.constant(em.NEWTON_ITERS)

ActuationCallback = Callable[[Any, Any], None]


@wp.func
def _fl(x: float) -> float:
    out = float(0.0)
    for i in range(3):
        den = _B3[i] + _B4[i] * x
        out += _B1[i] * wp.exp(-0.5 * (x - _B2[i]) * (x - _B2[i]) / (den * den))
    return out


@wp.func
def _fl_deriv(x: float) -> float:
    out = float(0.0)
    for i in range(3):
        den = _B3[i] + _B4[i] * x
        g = _B1[i] * wp.exp(-0.5 * (x - _B2[i]) * (x - _B2[i]) / (den * den))
        out += g * (_B2[i] - x) * (_B3[i] + _B2[i] * _B4[i]) / (den * den * den)
    return out


@wp.func
def _fp(lm: float, e0: float) -> float:
    offset = wp.exp(_KPE * (_LM_MIN - 1.0) / e0)
    return (wp.exp(_KPE * (lm - 1.0) / e0) - offset) / (wp.exp(_KPE) - offset)


@wp.func
def _fp_deriv(lm: float, e0: float) -> float:
    offset = wp.exp(_KPE * (_LM_MIN - 1.0) / e0)
    return _KPE / e0 * wp.exp(_KPE * (lm - 1.0) / e0) / (wp.exp(_KPE) - offset)


@wp.func
def _asinh(x: float) -> float:
    ax = wp.abs(x)
    return wp.sign(x) * wp.log(ax + wp.sqrt(ax * ax + 1.0))


@wp.func
def _fv(v: float) -> float:
    return _D1 * _asinh(_D2 * v + _D3) + _D4


@wp.func
def _fv_deriv(v: float) -> float:
    x = _D2 * v + _D3
    return _D1 * _D2 / wp.sqrt(x * x + 1.0)


@wp.func
def _ft(lt: float, kt: float) -> float:
    return wp.max(0.0, _C1 * wp.exp(wp.min(kt * (lt - _C2), _MAX_EXP)) - _C3)


@wp.func
def _ft_deriv(lt: float, kt: float) -> float:
    if lt <= 1.0:
        return 0.0
    return _C1 * kt * wp.exp(wp.min(kt * (lt - _C2), _MAX_EXP))


@wp.func
def _cos_penn(lm: float, s0: float) -> float:
    s = s0 / lm
    return wp.sqrt(wp.max(0.0, 1.0 - s * s))


@wp.func
def _activation_rate(
    ctrl: float, act: float, tau_act: float, tau_deact: float, tau_smooth: float
) -> float:
    u = wp.clamp(ctrl, 0.0, 1.0)
    a = wp.clamp(act, 0.0, 1.0)
    ta = tau_act * (0.5 + 1.5 * a)
    td = tau_deact / (0.5 + 1.5 * a)
    du = u - act
    tau = float(0.0)
    if tau_smooth < 1.0e-15:
        if du > 0.0:
            tau = ta
        else:
            tau = td
    else:
        x = wp.clamp(du / tau_smooth + 0.5, 0.0, 1.0)
        sig = x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
        tau = td + (ta - td) * sig
    return du / wp.max(1.0e-15, tau)


@wp.func
def _rigid_lm(lmt: float, l_opt: float, l_ts: float, s0: float, lm_min: float) -> float:
    along = (lmt - l_ts) / l_opt
    return wp.clamp(wp.sqrt(along * along + s0 * s0), lm_min, _LM_MAX)


@wp.func
def _lm_min(s0: float, max_penn: float) -> float:
    return wp.max(_LM_MIN, s0 / wp.sin(max_penn))


@wp.func
def _residual(
    lm_new: float,
    lm_old: float,
    lmt: float,
    act: float,
    h: float,
    gp: vec10,
    kt: float,
    s0: float,
) -> wp.vec2:
    l_opt = gp[1]
    l_ts = gp[2]
    vscale = 1.0 / (h * gp[4])
    beta = gp[5]
    e0 = gp[9]
    v = (lm_new - lm_old) * vscale
    cos = _cos_penn(lm_new, s0)
    cos_safe = wp.max(cos, 1.0e-6)
    fl = _fl(lm_new)
    fv = _fv(v)
    fiber = act * fl * fv + _fp(lm_new, e0) + beta * v
    lt = (lmt - lm_new * cos * l_opt) / l_ts
    d_fiber = (
        act * _fl_deriv(lm_new) * fv
        + act * fl * _fv_deriv(v) * vscale
        + _fp_deriv(lm_new, e0)
        + beta * vscale
    )
    d_cos = s0 * s0 / (lm_new * lm_new * lm_new * cos_safe)
    d_lt = -(l_opt / l_ts) / cos_safe
    r = cos * fiber - _ft(lt, kt)
    dr = d_cos * fiber + cos * d_fiber - _ft_deriv(lt, kt) * d_lt
    return wp.vec2(r, dr)


@wp.kernel
def _dyn_kernel(
    ids: wp.array[int],
    opt_timestep: wp.array[float],
    actuator_actadr: wp.array[int],
    actuator_dynprm: wp.array2d[vec10],
    actuator_gainprm: wp.array2d[vec10],
    act_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    actuator_length_in: wp.array2d[float],
    actuator_velocity_in: wp.array2d[float],
    act_dot_out: wp.array2d[float],
):
    worldid, k = wp.tid()
    uid = ids[k]
    dp = actuator_dynprm[worldid % actuator_dynprm.shape[0], uid]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    adr = actuator_actadr[uid]
    lm = act_in[worldid, adr]
    a = act_in[worldid, adr + 1]
    lmt = actuator_length_in[worldid, uid]
    vmt = actuator_velocity_in[worldid, uid]
    a_dot = _activation_rate(ctrl_in[worldid, uid], a, dp[0], dp[1], dp[2])

    l_opt = gp[1]
    l_ts = gp[2]
    s0 = wp.sin(gp[3])
    lm_min = _lm_min(s0, gp[6])
    lm_next = float(0.0)
    if l_ts / l_opt < gp[7]:
        lm_next = _rigid_lm(lmt + dt * vmt, l_opt, l_ts, s0, lm_min)
    else:
        kt = wp.log((1.0 + _C3) / _C1) / gp[8]
        nsub = int(dp[3])
        h = dt / float(nsub)
        cur = lm
        for i in range(nsub):
            s = float(i + 1) * h
            lmt_k = lmt + s * vmt
            a_k = a + s * a_dot
            guess = cur
            for _ in range(_NEWTON_ITERS):
                rd = _residual(guess, cur, lmt_k, a_k, h, gp, kt, s0)
                dr = rd[1]
                if wp.abs(dr) < 1.0e-12:
                    dr = 1.0e-12
                guess = wp.clamp(guess - rd[0] / dr, lm_min, _LM_MAX)
            cur = guess
        lm_next = cur
    act_dot_out[worldid, adr] = (lm_next - lm) / dt
    act_dot_out[worldid, adr + 1] = a_dot


@wp.kernel
def _force_kernel(
    ids: wp.array[int],
    actuator_actadr: wp.array[int],
    actuator_gainprm: wp.array2d[vec10],
    act_in: wp.array2d[float],
    actuator_length_in: wp.array2d[float],
    actuator_velocity_in: wp.array2d[float],
    actuator_force_out: wp.array2d[float],
):
    worldid, k = wp.tid()
    uid = ids[k]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    adr = actuator_actadr[uid]
    f_max = gp[0]
    l_opt = gp[1]
    l_ts = gp[2]
    s0 = wp.sin(gp[3])
    lm_min = _lm_min(s0, gp[6])
    lmt = actuator_length_in[worldid, uid]
    tension = float(0.0)
    if l_ts / l_opt < gp[7]:
        lm = _rigid_lm(lmt, l_opt, l_ts, s0, lm_min)
        cos = _cos_penn(lm, s0)
        v = actuator_velocity_in[worldid, uid] * cos / (l_opt * gp[4])
        a = act_in[worldid, adr + 1]
        tension = f_max * wp.max(
            0.0, cos * (a * _fl(lm) * _fv(v) + _fp(lm, gp[9]) + gp[5] * v)
        )
    else:
        lm = act_in[worldid, adr]
        kt = wp.log((1.0 + _C3) / _C1) / gp[8]
        lt = (lmt - lm * _cos_penn(lm, s0) * l_opt) / l_ts
        tension = f_max * _ft(lt, kt)
    actuator_force_out[worldid, uid] = -tension


@wp.kernel
def _equilibrium_kernel(
    worlds: wp.array[int],
    ids: wp.array[int],
    actuator_actadr: wp.array[int],
    actuator_gainprm: wp.array2d[vec10],
    actuator_length_in: wp.array2d[float],
    act_out: wp.array2d[float],
):
    w, k = wp.tid()
    worldid = worlds[w]
    uid = ids[k]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    adr = actuator_actadr[uid]
    l_opt = gp[1]
    l_ts = gp[2]
    s0 = wp.sin(gp[3])
    lm_min = _lm_min(s0, gp[6])
    lmt = actuator_length_in[worldid, uid]
    a = act_out[worldid, adr + 1]
    if l_ts / l_opt < gp[7]:
        act_out[worldid, adr] = _rigid_lm(lmt, l_opt, l_ts, s0, lm_min)
        return
    kt = wp.log((1.0 + _C3) / _C1) / gp[8]
    lo = lm_min
    hi = _LM_MAX
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cos = _cos_penn(mid, s0)
        lt = (lmt - mid * cos * l_opt) / l_ts
        r = cos * (a * _fl(mid) + _fp(mid, gp[9])) - _ft(lt, kt)
        if r < 0.0:
            lo = mid
        else:
            hi = mid
    act_out[worldid, adr] = 0.5 * (lo + hi)


class ElasticMuscleCallbacks(NamedTuple):
    """Callbacks for ``mujoco_warp.Callback`` / ``env.sim.set_callbacks``."""

    act_dyn: ActuationCallback
    act_gain: ActuationCallback
    act_bias: ActuationCallback | None


def elastic_actuator_ids(mj_model: mujoco.MjModel) -> np.ndarray:
    """Elastic-muscle actuator ids of the host model the Warp model was built from."""
    return em.elastic_actuator_ids(mj_model)


def make_callbacks(
    m: Any, actuator_ids: np.ndarray | list[int]
) -> ElasticMuscleCallbacks:
    """Returns graph-capturable callbacks for the elastic muscles ``actuator_ids`` of ``m``.

    Args:
        m: ``mujoco_warp.Model``.
        actuator_ids: Elastic-muscle actuator ids (from :func:`elastic_actuator_ids` on the
            ``MjModel`` that ``m`` was put from).

    Returns:
        ``act_dyn`` writes both ``act_dot`` elements; ``act_gain`` writes ``actuator_force``;
        ``act_bias`` is ``None``.

    Side effect: re-tags the elastic actuators of ``m`` as ``DynType.INTEGRATOR`` so that
    mujoco-warp integrates their activation block (see the module docstring).
    """
    ids_np = np.asarray(actuator_ids, dtype=np.int32)
    n = int(ids_np.size)
    ids = wp.array(ids_np, dtype=int, device=m.actuator_actadr.device)
    if n:
        dyntype = m.actuator_dyntype.numpy()
        dyntype[ids_np] = int(mujoco.mjtDyn.mjDYN_INTEGRATOR)
        m.actuator_dyntype.assign(dyntype)

    def act_dyn(m: Any, d: Any) -> None:
        if n == 0:
            return
        wp.launch(
            _dyn_kernel,
            dim=(d.nworld, n),
            inputs=[
                ids,
                m.opt.timestep,
                m.actuator_actadr,
                m.actuator_dynprm,
                m.actuator_gainprm,
                d.act,
                d.ctrl,
                d.actuator_length,
                d.actuator_velocity,
            ],
            outputs=[d.act_dot],
        )

    def act_gain(m: Any, d: Any) -> None:
        if n == 0:
            return
        wp.launch(
            _force_kernel,
            dim=(d.nworld, n),
            inputs=[
                ids,
                m.actuator_actadr,
                m.actuator_gainprm,
                d.act,
                d.actuator_length,
                d.actuator_velocity,
            ],
            outputs=[d.actuator_force],
        )

    return ElasticMuscleCallbacks(act_dyn=act_dyn, act_gain=act_gain, act_bias=None)


def initialize_fiber_lengths(
    m: Any,
    d: Any,
    actuator_ids: np.ndarray | list[int] | Any,
    worlds: Any | None = None,
) -> None:
    """Writes the static-equilibrium fiber length into ``d.act`` for each elastic muscle.

    Uses the activation already in ``d.act`` and ``d.actuator_length``, so run
    ``mujoco_warp.forward`` (or kinematics + transmission) on the reset state first.

    Args:
        m: ``mujoco_warp.Model``.
        d: ``mujoco_warp.Data``.
        actuator_ids: Elastic-muscle actuator ids (array-like or an int ``wp.array``).
        worlds: Int ``wp.array`` of the worlds to initialise; ``None`` for all.
    """
    device = m.actuator_actadr.device
    ids = (
        actuator_ids
        if isinstance(actuator_ids, wp.array)
        else wp.array(
            np.asarray(actuator_ids, dtype=np.int32), dtype=int, device=device
        )
    )
    if worlds is None:
        worlds = wp.array(np.arange(d.nworld, dtype=np.int32), dtype=int, device=device)
    if ids.shape[0] == 0 or worlds.shape[0] == 0:
        return
    wp.launch(
        _equilibrium_kernel,
        dim=(worlds.shape[0], ids.shape[0]),
        inputs=[worlds, ids, m.actuator_actadr, m.actuator_gainprm, d.actuator_length],
        outputs=[d.act],
    )
