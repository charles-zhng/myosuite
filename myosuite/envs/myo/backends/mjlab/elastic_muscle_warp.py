# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""MuJoCo Warp callbacks for the elastic-tendon muscle of :mod:`myosuite.physics.elastic_muscle`.

The kernels are a float32 port of the NumPy model and read the muscle parameters from the
actuators' ``dynprm`` / ``gainprm`` / ``biasprm`` (per-world batched arrays are supported).
They evaluate Millard's quintic Bezier curves directly: each call builds the control
points of the one segment that holds ``x`` from the curve parameters and solves
``x(u) = x`` by Newton, warm-started from the previous fiber Newton iterate (the CPU path
uses tables of the same curves).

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

U_NEWTON_ITERS = 8
"""Most Newton steps for ``u(x)`` on a Bezier segment. From the linear guess float32
converges in at most 6 on Rajagopal's curves; warm-started from the previous fiber Newton
iterate it usually takes one or two."""
U_TOL = 2.0e-7
"""Stop the ``u(x)`` iteration once ``|x(u) - x|`` is below this fraction of the segment."""

_NEWTON_ITERS = wp.constant(em.NEWTON_ITERS)
_U_ITERS = wp.constant(U_NEWTON_ITERS)
_U_TOL = wp.constant(U_TOL)
_SQRT_EPS = wp.constant(float(np.sqrt(np.finfo(np.float64).eps)))
_FPL_K_LOW = wp.constant(em.FPL_STIFFNESS_AT_LOW_FORCE)
_FPL_K_NUM = wp.constant(em.FPL_STIFFNESS_NUMERATOR)
_FPL_C = wp.constant(0.1 + 0.8 * em.FPL_CURVINESS)
_TFL_K_NUM = wp.constant(em.TFL_STIFFNESS_NUMERATOR)
_TFL_Y_TOE = wp.constant(em.TFL_NORM_FORCE_AT_TOE_END)
_TFL_C = wp.constant(0.1 + 0.8 * em.TFL_CURVINESS)
_AFL_C = wp.constant(0.1 + 0.8 * em.AFL_CURVINESS)

vec6 = wp.types.vector(length=6, dtype=float)

ActuationCallback = Callable[[Any, Any], None]


@wp.func
def _corner(
    x0: float, y0: float, d0: float, x1: float, y1: float, d1: float, c: float
) -> wp.vec4:
    """Inner control points ``(xa, ya, xb, yb)`` of a corner segment (``x0 xa xa xb xb x1``).

    ``SegmentedQuinticBezierToolkit::calcQuinticBezierCornerControlPoints``.
    """
    diff = d0 - d1
    xc = 0.5 * (x0 + x1)
    if wp.abs(diff) > _SQRT_EPS:
        xc = (y1 - y0 - x1 * d1 + x0 * d0) / diff
    yc = (xc - x1) * d1 + y1
    return wp.vec4(
        x0 + c * (xc - x0), y0 + c * (yc - y0), x1 + c * (xc - x1), y1 + c * (yc - y1)
    )


@wp.func
def _bez(u: float, p0: float, pa: float, pb: float, p1: float) -> float:
    """Quintic Bezier with control points ``p0 pa pa pb pb p1``."""
    v = 1.0 - u
    u2 = u * u
    v2 = v * v
    return (
        p0 * v2 * v2 * v
        + pa * (5.0 * u * v2 * v2 + 10.0 * u2 * v2 * v)
        + pb * (10.0 * u2 * u * v2 + 5.0 * u2 * u2 * v)
        + p1 * u2 * u2 * u
    )


@wp.func
def _bez_du(u: float, p0: float, pa: float, pb: float, p1: float) -> float:
    v = 1.0 - u
    u2 = u * u
    v2 = v * v
    return 5.0 * ((pa - p0) * v2 * v2 + 6.0 * (pb - pa) * u2 * v2 + (p1 - pb) * u2 * u2)


@wp.func
def _segment(
    x: float,
    x0: float,
    y0: float,
    d0: float,
    x1: float,
    y1: float,
    d1: float,
    c: float,
    seg: int,
    t0: float,
) -> wp.vec3:
    """Value, slope and curve parameter ``seg + u`` of corner segment ``seg`` at ``x``.

    Solves ``x(u) = x`` by Newton (at most :data:`U_NEWTON_ITERS` steps, stopping at
    :data:`U_TOL`), in coordinates relative to ``x0`` (float32 keeps the tendon's small
    strains). Starts from ``t0 - seg`` when ``t0`` lies on this segment, else from the
    linear guess.
    """
    q = _corner(x0, y0, d0, x1, y1, d1, c)
    xa = q[0] - x0
    xb = q[2] - x0
    xe = x1 - x0
    xr = x - x0
    u = wp.clamp(xr / xe, 0.0, 1.0)
    if t0 >= float(seg) and t0 <= float(seg + 1):
        u = t0 - float(seg)
    tol = _U_TOL * xe
    for _ in range(_U_ITERS):
        f = _bez(u, 0.0, xa, xb, xe) - xr
        if wp.abs(f) <= tol:
            break
        df = wp.max(_bez_du(u, 0.0, xa, xb, xe), 1.0e-12)
        u = wp.clamp(u - f / df, 0.0, 1.0)
    dx = wp.max(_bez_du(u, 0.0, xa, xb, xe), 1.0e-12)
    return wp.vec3(
        _bez(u, y0, q[1], q[3], y1),
        _bez_du(u, y0, q[1], q[3], y1) / dx,
        float(seg) + u,
    )


@wp.func
def active_force_length(lm: float, dp: vec10, t0: float) -> wp.vec3:
    """Active force-length ``createFiberActiveForceLengthCurve(x0, x1, 1, x3, ylow, s, 1)``.

    Args:
        lm: Normalised fiber length.
        dp: Muscle ``dynprm``; entries 4-8 are x0, x1, x3, s and ylow.
        t0: Curve parameter of the previous solve (warm start), or ``-1``.

    Returns:
        ``(value, slope, curve parameter)``; the parameter is ``-1`` on a linear piece.
    """
    x0 = dp[4]
    x1 = dp[5]
    x3 = dp[6]
    dydx = dp[7]
    ylow = dp[8]
    if lm <= x0 or lm >= x3:
        return wp.vec3(ylow, 0.0, -1.0)
    xs = 0.95
    y1 = 1.0 - dydx * (xs - x1)
    dydx01 = 1.25 * y1 / (x1 - x0)
    x01 = x0 + 0.5 * (x1 - x0)
    y01 = 0.5 * y1
    x1s = x1 + 0.5 * (xs - x1)
    y1s = y1 + 0.5 * (1.0 - y1)
    x23 = 1.05 + 0.5 * (x3 - 1.05)
    dydx23 = -1.0 / ((x3 - 0.05) - 1.05)
    if lm < x01:
        return _segment(lm, x0, ylow, 0.0, x01, y01, dydx01, _AFL_C, 0, t0)
    if lm < x1s:
        return _segment(lm, x01, y01, dydx01, x1s, y1s, dydx, _AFL_C, 1, t0)
    if lm < 1.0:
        return _segment(lm, x1s, y1s, dydx, 1.0, 1.0, 0.0, _AFL_C, 2, t0)
    if lm < x23:
        return _segment(lm, 1.0, 1.0, 0.0, x23, 0.5, dydx23, _AFL_C, 3, t0)
    return _segment(lm, x23, 0.5, dydx23, x3, ylow, 0.0, _AFL_C, 4, t0)


@wp.func
def passive_force_length(lm: float, e_zero: float, e_iso: float, t0: float) -> wp.vec3:
    """Passive fiber force-length ``createFiberForceLengthCurve`` (default optional params).

    Args:
        lm: Normalised fiber length.
        e_zero: Fiber strain at zero passive force.
        e_iso: Fiber strain at one isometric force.
        t0: Curve parameter of the previous solve (warm start), or ``-1``.

    Returns:
        ``(value, slope, curve parameter)``; the parameter is ``-1`` on a linear piece.
    """
    x_zero = 1.0 + e_zero
    x_iso = 1.0 + e_iso
    k_iso = _FPL_K_NUM / (e_iso - e_zero)
    if lm <= x_zero:
        return wp.vec3(0.0, 0.0, -1.0)
    if lm >= x_iso:
        return wp.vec3(1.0 + k_iso * (lm - x_iso), k_iso, -1.0)
    delta = wp.min(0.1 / k_iso, 0.1 * (x_iso - x_zero))
    x_low = x_zero + delta
    y_low = _FPL_K_LOW * 0.5 * delta
    if lm < x_low:
        return _segment(lm, x_zero, 0.0, 0.0, x_low, y_low, _FPL_K_LOW, _FPL_C, 0, t0)
    return _segment(lm, x_low, y_low, _FPL_K_LOW, x_iso, 1.0, k_iso, _FPL_C, 1, t0)


@wp.func
def tendon_force_length(lt: float, e_iso: float, t0: float) -> wp.vec3:
    """Tendon force-length ``createTendonForceLengthCurve`` (default optional params).

    Args:
        lt: Normalised tendon length.
        e_iso: Tendon strain at one isometric force.
        t0: Curve parameter of the previous solve (warm start), or ``-1``.

    Returns:
        ``(value, slope, curve parameter)``; the parameter is ``-1`` on a linear piece.
    """
    k_iso = _TFL_K_NUM / e_iso
    x_toe = (_TFL_Y_TOE - 1.0) / k_iso + 1.0 + e_iso
    if lt <= 1.0:
        return wp.vec3(0.0, 0.0, -1.0)
    if lt >= x_toe:
        return wp.vec3(_TFL_Y_TOE + k_iso * (lt - x_toe), k_iso, -1.0)
    x_foot = 1.0 + (x_toe - 1.0) / 10.0
    y_mid = 0.5 * _TFL_Y_TOE
    x_mid = (y_mid - 1.0) / k_iso + 1.0 + e_iso
    d_mid = y_mid / (x_mid - x_foot)
    x_ctrl = x_foot + 0.5 * (x_mid - x_foot)
    y_ctrl = d_mid * (x_ctrl - x_foot)
    if lt < x_ctrl:
        return _segment(lt, 1.0, 0.0, 0.0, x_ctrl, y_ctrl, d_mid, _TFL_C, 0, t0)
    return _segment(lt, x_ctrl, y_ctrl, d_mid, x_toe, _TFL_Y_TOE, k_iso, _TFL_C, 1, t0)


@wp.func
def force_velocity(v: float, bp: vec10, t0: float) -> wp.vec3:
    """Force-velocity ``createFiberForceVelocityCurve`` (``bp`` = ``biasprm``).

    Args:
        v: Normalised fiber velocity.
        bp: Muscle ``biasprm`` holding the curve's slopes, eccentric force and curviness.
        t0: Curve parameter of the previous solve (warm start), or ``-1``.

    Returns:
        ``(value, slope, curve parameter)``; the parameter is ``-1`` on a linear piece.
    """
    d_c = bp[1]
    d_near_c = bp[2]
    d_iso = bp[3]
    d_e = bp[4]
    d_near_e = bp[5]
    fmax_e = bp[6]
    c_c = 0.1 + 0.8 * bp[7]
    c_e = 0.1 + 0.8 * bp[8]
    if v <= -1.0:
        return wp.vec3(d_c * (v + 1.0), d_c, -1.0)
    if v >= 1.0:
        return wp.vec3(fmax_e + d_e * (v - 1.0), d_e, -1.0)
    y_near_c = 0.05 * d_near_c + 0.05 * d_c
    y_near_e = fmax_e - 0.05 * d_near_e - 0.05 * d_e
    if v < -0.9:
        return _segment(v, -1.0, 0.0, d_c, -0.9, y_near_c, d_near_c, c_c, 0, t0)
    if v < 0.0:
        return _segment(v, -0.9, y_near_c, d_near_c, 0.0, 1.0, d_iso, c_c, 1, t0)
    if v < 0.9:
        return _segment(v, 0.0, 1.0, d_iso, 0.9, y_near_e, d_near_e, c_e, 2, t0)
    return _segment(v, 0.9, y_near_e, d_near_e, 1.0, fmax_e, d_e, c_e, 3, t0)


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
def _lm_min(s0: float, max_penn: float, afl_min: float) -> float:
    return wp.max(afl_min, s0 / wp.sin(max_penn))


@wp.func
def _lm_max(lmt: float, l_opt: float, s0: float) -> float:
    """Fiber length at zero tendon length (``em.max_fiber_length``)."""
    along = wp.max(lmt, 0.0) / l_opt
    return wp.sqrt(along * along + s0 * s0)


@wp.func
def _rigid_lm(lmt: float, l_opt: float, l_ts: float, s0: float, lm_min: float) -> float:
    along = (lmt - l_ts) / l_opt
    return wp.max(wp.sqrt(along * along + s0 * s0), lm_min)


@wp.func
def _residual(
    lm_new: float,
    lm_old: float,
    lmt: float,
    act: float,
    h: float,
    dp: vec10,
    gp: vec10,
    bp: vec10,
    s0: float,
    t: wp.vec4,
) -> vec6:
    """Backward-Euler residual, its slope, and the curve parameters for warm starts.

    ``t`` holds the previous Bezier parameters of ``f_L, f_P, f_V, f_T``.
    """
    l_opt = gp[1]
    l_ts = gp[2]
    vscale = 1.0 / (h * gp[4])
    beta = gp[5]
    v = (lm_new - lm_old) * vscale
    cos = _cos_penn(lm_new, s0)
    cos_safe = wp.max(cos, 1.0e-6)
    lt = (lmt - lm_new * cos * l_opt) / l_ts
    fl = active_force_length(lm_new, dp, t[0])
    fp = passive_force_length(lm_new, bp[0], gp[9], t[1])
    fv = force_velocity(v, bp, t[2])
    ft = tendon_force_length(lt, gp[8], t[3])
    afl = act * fl[0]
    fiber = afl * fv[0] + fp[0] + beta * v
    d_fiber = act * fl[1] * fv[0] + afl * fv[1] * vscale + fp[1] + beta * vscale
    d_cos = s0 * s0 / (lm_new * lm_new * lm_new * cos_safe)
    r = cos * fiber - ft[0]
    dr = d_cos * fiber + cos * d_fiber + ft[1] * (l_opt / l_ts) / cos_safe
    return vec6(r, dr, fl[2], fp[2], fv[2], ft[2])


@wp.kernel
def _dyn_kernel(
    ids: wp.array[int],
    opt_timestep: wp.array[float],
    actuator_actadr: wp.array[int],
    actuator_dynprm: wp.array2d[vec10],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    act_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    actuator_length_in: wp.array2d[float],
    actuator_velocity_in: wp.array2d[float],
    act_dot_out: wp.array2d[float],
):
    # Muscle-major launch: neighbouring threads are one muscle in neighbouring worlds,
    # which take the same curve segments.
    k, worldid = wp.tid()
    uid = ids[k]
    dp = actuator_dynprm[worldid % actuator_dynprm.shape[0], uid]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    bp = actuator_biasprm[worldid % actuator_biasprm.shape[0], uid]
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
    lm_min = _lm_min(s0, gp[6], dp[4])
    lm_next = float(0.0)
    if l_ts / l_opt < gp[7]:
        lm_next = _rigid_lm(lmt + dt * vmt, l_opt, l_ts, s0, lm_min)
    else:
        nsub = int(dp[3])
        h = dt / float(nsub)
        cur = wp.max(lm, lm_min)
        t = wp.vec4(-1.0, -1.0, -1.0, -1.0)
        for i in range(nsub):
            s = float(i + 1) * h
            lmt_k = lmt + s * vmt
            a_k = a + s * a_dot
            hi = wp.max(_lm_max(lmt_k, l_opt, s0), lm_min)
            guess = cur
            for _ in range(_NEWTON_ITERS):
                rd = _residual(guess, cur, lmt_k, a_k, h, dp, gp, bp, s0, t)
                t = wp.vec4(rd[2], rd[3], rd[4], rd[5])
                dr = rd[1]
                if wp.abs(dr) < 1.0e-12:
                    dr = 1.0e-12
                guess = wp.clamp(guess - rd[0] / dr, lm_min, hi)
            cur = guess
        lm_next = cur
    act_dot_out[worldid, adr] = (lm_next - lm) / dt
    act_dot_out[worldid, adr + 1] = a_dot


@wp.kernel
def _force_kernel(
    ids: wp.array[int],
    actuator_actadr: wp.array[int],
    actuator_dynprm: wp.array2d[vec10],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    act_in: wp.array2d[float],
    actuator_length_in: wp.array2d[float],
    actuator_velocity_in: wp.array2d[float],
    actuator_force_out: wp.array2d[float],
):
    worldid, k = wp.tid()
    uid = ids[k]
    dp = actuator_dynprm[worldid % actuator_dynprm.shape[0], uid]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    bp = actuator_biasprm[worldid % actuator_biasprm.shape[0], uid]
    adr = actuator_actadr[uid]
    f_max = gp[0]
    l_opt = gp[1]
    l_ts = gp[2]
    s0 = wp.sin(gp[3])
    lm_min = _lm_min(s0, gp[6], dp[4])
    lmt = actuator_length_in[worldid, uid]
    tension = float(0.0)
    if l_ts / l_opt < gp[7]:
        lm = _rigid_lm(lmt, l_opt, l_ts, s0, lm_min)
        cos = _cos_penn(lm, s0)
        v = actuator_velocity_in[worldid, uid] * cos / (l_opt * gp[4])
        a = act_in[worldid, adr + 1]
        fiber = (
            a * active_force_length(lm, dp, -1.0)[0] * force_velocity(v, bp, -1.0)[0]
            + passive_force_length(lm, bp[0], gp[9], -1.0)[0]
            + gp[5] * v
        )
        tension = f_max * wp.max(0.0, cos * fiber)
    else:
        lm = wp.max(act_in[worldid, adr], lm_min)
        lt = (lmt - lm * _cos_penn(lm, s0) * l_opt) / l_ts
        tension = f_max * tendon_force_length(lt, gp[8], -1.0)[0]
    actuator_force_out[worldid, uid] = -tension


@wp.kernel
def _equilibrium_kernel(
    worlds: wp.array[int],
    ids: wp.array[int],
    actuator_actadr: wp.array[int],
    actuator_dynprm: wp.array2d[vec10],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    actuator_length_in: wp.array2d[float],
    act_out: wp.array2d[float],
):
    w, k = wp.tid()
    worldid = worlds[w]
    uid = ids[k]
    dp = actuator_dynprm[worldid % actuator_dynprm.shape[0], uid]
    gp = actuator_gainprm[worldid % actuator_gainprm.shape[0], uid]
    bp = actuator_biasprm[worldid % actuator_biasprm.shape[0], uid]
    adr = actuator_actadr[uid]
    l_opt = gp[1]
    l_ts = gp[2]
    s0 = wp.sin(gp[3])
    lm_min = _lm_min(s0, gp[6], dp[4])
    lmt = actuator_length_in[worldid, uid]
    a = act_out[worldid, adr + 1]
    if l_ts / l_opt < gp[7]:
        act_out[worldid, adr] = _rigid_lm(lmt, l_opt, l_ts, s0, lm_min)
        return
    lo = lm_min
    hi = wp.max(_lm_max(lmt, l_opt, s0), lm_min)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        cos = _cos_penn(mid, s0)
        lt = (lmt - mid * cos * l_opt) / l_ts
        # f_P, f_T clamped at zero as in em.equilibrium_fiber_length (float32 dips below)
        fiber = a * active_force_length(mid, dp, -1.0)[0] + wp.max(
            passive_force_length(mid, bp[0], gp[9], -1.0)[0], 0.0
        )
        r = cos * fiber - wp.max(tendon_force_length(lt, gp[8], -1.0)[0], 0.0)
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
            dim=(n, d.nworld),
            inputs=[
                ids,
                m.opt.timestep,
                m.actuator_actadr,
                m.actuator_dynprm,
                m.actuator_gainprm,
                m.actuator_biasprm,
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
                m.actuator_dynprm,
                m.actuator_gainprm,
                m.actuator_biasprm,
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
        inputs=[
            worlds,
            ids,
            m.actuator_actadr,
            m.actuator_dynprm,
            m.actuator_gainprm,
            m.actuator_biasprm,
            d.actuator_length,
        ],
        outputs=[d.act],
        device=device,
    )
