# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fascicle and tendon behaviour of elastic muscle-tendon units over a movement.

Two sources feed the same measures:

- :func:`simulate_mtu` integrates the elastic muscle model
  (:mod:`myosuite.physics.elastic_muscle`) along a prescribed musculotendon length and
  excitation, independent of any policy (the muscle-level test);
- :func:`series_from_state` turns a recorded state (a saved rollout's fibre length,
  musculotendon length and activation) into the same quantities.

Conventions: SI units; velocities positive when lengthening; pennation in radians;
tendon strain relative to the tendon slack length. The measures (:func:`excursion`,
:func:`tendon_share`, :func:`operating_point`) take one cycle-averaged or one
continuous curve; cycle averaging uses
:func:`myosuite.biomechanics.emg_cohort.cycle_curves`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from myosuite.physics import elastic_muscle as em


@dataclass(frozen=True)
class MtuSeries:
    """Muscle-tendon quantities over time, each ``(T, n)``.

    Attributes:
        mtu_length: Musculotendon length [m].
        fiber_length: Fibre (fascicle) length [m].
        fiber_velocity: Fibre velocity [m/s], lengthening positive.
        pennation: Pennation angle [rad].
        tendon_length: Tendon length ``mtu_length - fiber_length cos(pennation)`` [m].
        tendon_strain: ``tendon_length / l_ts - 1``.
        tendon_force: ``f_max f_T(tendon_length / l_ts)`` [N].
        activation: Activation.
        active_force_length: ``f_L`` at the fibre length.
        force_velocity: ``f_V`` at the fibre velocity.
    """

    mtu_length: np.ndarray
    fiber_length: np.ndarray
    fiber_velocity: np.ndarray
    pennation: np.ndarray
    tendon_length: np.ndarray
    tendon_strain: np.ndarray
    tendon_force: np.ndarray
    activation: np.ndarray
    active_force_length: np.ndarray
    force_velocity: np.ndarray

    def column(self, i: int) -> MtuSeries:
        """The series of muscle *i* only (each field ``(T, 1)``)."""
        return MtuSeries(
            **{f.name: getattr(self, f.name)[:, i : i + 1] for f in fields(self)}
        )


def series_from_state(
    p: em.ElasticMuscleParams,
    fiber_length: np.ndarray,
    mtu_length: np.ndarray,
    activation: np.ndarray,
    fiber_velocity: np.ndarray,
) -> MtuSeries:
    """Derived muscle-tendon quantities from the fibre state.

    Args:
        p: Parameters of the ``n`` muscles.
        fiber_length: ``(T, n)`` fibre length [m].
        mtu_length: ``(T, n)`` musculotendon length [m].
        activation: ``(T, n)`` activation.
        fiber_velocity: ``(T, n)`` fibre velocity [m/s].

    Returns:
        The series; tendon quantities follow the constant-thickness pennation model.
    """
    lm = np.asarray(fiber_length, float) / p.l_opt
    lmt = np.asarray(mtu_length, float)
    cos = em.cos_pennation(lm, p)
    lt = em.normalized_tendon_length(lm, lmt, p)
    v = np.asarray(fiber_velocity, float) / (p.l_opt * p.v_max)
    return MtuSeries(
        mtu_length=lmt,
        fiber_length=lm * p.l_opt,
        fiber_velocity=np.asarray(fiber_velocity, float),
        pennation=np.arccos(np.clip(cos, -1.0, 1.0)),
        tendon_length=lt * p.l_ts,
        tendon_strain=lt - 1.0,
        tendon_force=p.f_max * em.tendon_force_length(lt, p),
        activation=np.asarray(activation, float),
        active_force_length=em.active_force_length(lm, p),
        force_velocity=em.force_velocity(v, p),
    )


def simulate_mtu(
    p: em.ElasticMuscleParams,
    mtu_length: np.ndarray,
    excitation: np.ndarray,
    dt: float,
    activation0: np.ndarray | None = None,
) -> MtuSeries:
    """Integrates the elastic muscles along a prescribed length and excitation.

    The same step as the simulator (:func:`~myosuite.physics.elastic_muscle.elastic_muscle_step`:
    MuJoCo activation dynamics, backward-Euler fibre substeps); the musculotendon
    velocity is the central difference of *mtu_length*. The fibre starts at static
    equilibrium with the initial activation.

    Args:
        p: Parameters of the ``n`` muscles.
        mtu_length: ``(T, n)`` musculotendon length [m], sampled every *dt*.
        excitation: ``(T, n)`` excitation in ``[0, 1]``.
        dt: Sample interval [s].
        activation0: ``(n,)`` initial activation (default: the first excitation).

    Returns:
        The state at each sample; the fibre velocity is the step's mean,
        ``(l[k+1] - l[k]) / dt``.
    """
    lmt = np.asarray(mtu_length, float)
    u = np.broadcast_to(np.asarray(excitation, float), lmt.shape)
    vmt = np.gradient(lmt, dt, axis=0)
    a = np.array(u[0] if activation0 is None else activation0, float)
    lm = em.equilibrium_fiber_length(lmt[0], a, p)
    n_t = len(lmt)
    out_lm, out_v, out_a = (np.empty_like(lmt) for _ in range(3))
    for k in range(n_t):
        r = em.elastic_muscle_step(lm, a, u[k], lmt[k], vmt[k], dt, p)
        out_lm[k], out_a[k] = r.fiber_length, a
        out_v[k] = (r.fiber_length_next - r.fiber_length) / dt * p.l_opt
        lm = r.fiber_length_next
        a = a + dt * r.activation_rate
    return series_from_state(p, out_lm * p.l_opt, lmt, out_a, out_v)


def excursion(curve: np.ndarray) -> dict[str, float]:
    """Lengthening and shortening of one cycle of a length curve.

    The definitions of Hamard et al. 2021: the curve's minimum is the end of
    shortening; *lengthening* is the rise from the first sample to the maximum before
    that minimum, *shortening* the fall from that maximum to the minimum.

    Args:
        curve: ``(P,)`` length over one cycle (first sample at heel strike).

    Returns:
        ``lengthening``, ``shortening`` (both non-negative, units of *curve*),
        ``i_max`` and ``i_min`` (sample indices).
    """
    c = np.asarray(curve, float)
    i_min = int(np.argmin(c))
    i_max = int(np.argmax(c[: i_min + 1]))
    return {
        "lengthening": float(c[i_max] - c[0]),
        "shortening": float(c[i_max] - c[i_min]),
        "i_max": i_max,
        "i_min": i_min,
    }


def tendon_share(
    mtu_length: np.ndarray, fiber_along: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Fraction of the musculotendon length changes taken up by the tendon.

    ``sum |d l_T| / (sum |d l_T| + sum |d l_F,along|)`` over consecutive samples (both
    inside *mask* when given), with ``l_T = mtu_length - fiber_along``. 1 for a fibre of
    constant length, 0 for a rigid tendon.

    Args:
        mtu_length: ``(T,)`` musculotendon length.
        fiber_along: ``(T,)`` fibre length projected on the line of action
            (``l_F cos(pennation)``).
        mask: ``(T,)`` samples to include.
    """
    lmt = np.asarray(mtu_length, float)
    lf = np.asarray(fiber_along, float)
    d_t, d_f = np.abs(np.diff(lmt - lf)), np.abs(np.diff(lf))
    if mask is not None:
        m = np.asarray(mask, bool)
        keep = m[1:] & m[:-1]
        d_t, d_f = d_t[keep], d_f[keep]
    total = d_t.sum() + d_f.sum()
    return float(d_t.sum() / total) if total > 0 else float("nan")


def operating_point(
    series: MtuSeries, p: em.ElasticMuscleParams, mask: np.ndarray
) -> dict[str, np.ndarray]:
    """Mean position on the force-length and force-velocity curves over *mask*.

    Args:
        series: ``(T, n)`` series.
        p: Its parameters.
        mask: ``(T,)`` samples to average (e.g. stance).

    Returns:
        ``(n,)`` arrays: ``lm_mean`` / ``lm_min`` / ``lm_max`` (fibre length over
        ``l_opt``), ``v_mean`` (fibre velocity over ``v_max l_opt``), ``fl_mean``,
        ``fv_mean`` and their force-weighted means ``fl_wmean`` / ``fv_wmean``
        (weights: tendon force).
    """
    m = np.asarray(mask, bool)
    lm = series.fiber_length[m] / p.l_opt
    v = series.fiber_velocity[m] / (p.l_opt * p.v_max)
    w = np.maximum(series.tendon_force[m], 0.0)
    w = w / np.maximum(w.sum(0), 1e-12)
    return {
        "lm_mean": lm.mean(0),
        "lm_min": lm.min(0),
        "lm_max": lm.max(0),
        "v_mean": v.mean(0),
        "fl_mean": series.active_force_length[m].mean(0),
        "fv_mean": series.force_velocity[m].mean(0),
        "fl_wmean": (series.active_force_length[m] * w).sum(0),
        "fv_wmean": (series.force_velocity[m] * w).sum(0),
    }


def strain_at_force(
    p: em.ElasticMuscleParams, force: np.ndarray | float, tol: float = 1e-10
) -> np.ndarray:
    """Tendon strain at which each tendon carries *force* [N] (inverse of ``f_T``).

    Args:
        p: Parameters of the ``n`` muscles.
        force: Force, scalar or ``(n,)`` [N], non-negative.
        tol: Bisection tolerance on the strain.
    """
    target = np.broadcast_to(np.asarray(force, float), (len(p),)) / p.f_max
    lo, hi = np.zeros(len(p)), np.full(len(p), 1.0)
    while tol < (hi - lo).max():
        mid = 0.5 * (lo + hi)
        low = em.tendon_force_length(1.0 + mid, p) < target
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return 0.5 * (lo + hi)
