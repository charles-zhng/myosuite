# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Elastic-tendon Hill-type muscle as a zero-DoF MuJoCo user actuator.

The muscle is a ``general`` actuator on a tendon with ``dyntype``, ``gaintype`` and
``biastype`` all ``"user"`` and ``actdim=2``. Its activation block holds
``[normalized fiber length, activation]``: MuJoCo multiplies the gain by the *last*
element, so the activation sits there.

Curves follow De Groote et al. (2016), with the constants of OpenSim's
``DeGrooteFregly2016Muscle`` (opensim-core ``OpenSim/Actuators/DeGrooteFregly2016Muscle.h``),
which correct the rounding and typos of the paper supplement. Activation dynamics are
MuJoCo's native ``mju_muscleDynamics``, so the rigid-tendon branch keeps native
activation behaviour.

MuJoCo integrates user activation states with explicit Euler. The fiber-length ODE behind
a compliant tendon is stiff, so ``act_dyn`` advances it with ``substeps`` backward-Euler
substeps (each solved by Newton) and returns the effective rate ``(l_new - l) / dt``.

Parameters travel with the model: :func:`convert_spec_muscles` writes them into the
actuator's ``dynprm`` / ``gainprm`` (layout in :data:`DYNPRM_LAYOUT` /
:data:`GAINPRM_LAYOUT`), tagged by ``dynprm[9] == ELASTIC_MUSCLE_TAG``. The CPU callbacks
and the Warp kernels both read them from there, so per-world parameter randomisation works.

MuJoCo 4.1 user-actuator conventions this module relies on (measured, see tests):

* ``mjcb_act_dyn`` is called once per user actuator, all of them before any gain/bias call.
  MuJoCo zeroes the actuator's ``act_dot`` block right before each call. For
  ``actnum == 1`` the return value is stored in ``act_dot``; for ``actnum > 1`` it is
  ignored and the callback must write its own block (writes into other actuators' blocks
  are wiped when their turn comes).
* Force is ``gain * act[last] + bias``; with ``actearly`` the last element is replaced by
  ``act + dt * act_dot``. ``actlimited`` clamps *every* element of the block to
  ``actrange``, so elastic muscles must be ``actlimited="false"``.
* Implicit integrators take no velocity derivative from user gain/bias.
* A Python callback cannot be called on a model being compiled: compiling a model with
  user actuators while any Python ``mjcb_act_*`` is installed fails with
  ``engine error: Python exception raised``. Compile inside :func:`suspended_callbacks`.
"""

from __future__ import annotations

import contextlib
import weakref
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

# De Groote et al. 2016 curve constants, as in opensim-core DeGrooteFregly2016Muscle.h.
# Active force-length: sum of three Gaussian-like curves (b11 adjusted so f_L(1) = 1).
_B1 = np.array([0.8150671134243542, 0.433004984392647, 0.1])
_B2 = np.array([1.055033428970575, 0.716775413397760, 1.0])
_B3 = np.array([0.162384573599574, -0.029947116970696, 0.353553390593274])
_B4 = np.array([0.063303448465465, 0.200356847296188, 0.0])
# Passive fiber force-length shape factor.
KPE = 4.0
# Tendon force-length; c2 = c3 so the curve passes through (1, 0).
C1, C2, C3 = 0.2, 1.0, 0.2
# Force-velocity (d1, d4 re-solved by OpenSim so the curve passes (-1, 0) and (0, 1)).
D1, D2, D3, D4 = -0.3211346127989808, -8.149, -0.374, 0.8825327733249912
MIN_NORM_FIBER_LENGTH = 0.2
MAX_NORM_FIBER_LENGTH = 1.8
# Caps the tendon exponent so float32 kernels cannot overflow (f_T ~ 1e8 at the cap).
MAX_TENDON_EXPONENT = 20.0
NEWTON_ITERS = 4

ELASTIC_MUSCLE_TAG = 20161.0
DYNPRM_LAYOUT = ("tau_act", "tau_deact", "tau_smooth", "substeps")
GAINPRM_LAYOUT = (
    "f_max",
    "l_opt",
    "l_ts",
    "alpha_0",
    "v_max",
    "fiber_damping",
    "max_pennation_rad",
    "rigid_tendon_ratio_cutoff",
    "tendon_strain",
    "passive_fiber_strain",
)
_TAG_SLOT = 9

_MJ_MINVAL = 1e-15


@dataclass(frozen=True)
class ElasticMuscleParams:
    """Per-muscle parameters (each field is a float array of shape ``(n,)``).

    Attributes:
        f_max: Maximum isometric force [N].
        l_opt: Optimal fiber length [m].
        l_ts: Tendon slack length [m].
        alpha_0: Pennation angle at optimal fiber length [rad].
        v_max: Maximum contraction velocity [optimal fiber lengths / s].
        tau_act: Activation time constant [s] (MuJoCo muscle convention).
        tau_deact: Deactivation time constant [s].
        fiber_damping: Parallel fiber damping, normalized (Millard 2012 / OpenSim).
        rigid_tendon_ratio_cutoff: Muscles with ``l_ts / l_opt`` below this use a rigid tendon.
        max_pennation_rad: Pennation clamp; bounds the minimum fiber length.
        substeps: Backward-Euler substeps per MuJoCo step for the fiber-length ODE.
        tendon_strain: Tendon strain at ``f_max`` (OpenSim default 0.049).
        passive_fiber_strain: Fiber strain at one normalized passive force.
        tau_smooth: Width of MuJoCo's smooth activation/deactivation switch (0 = hard).
    """

    f_max: np.ndarray
    l_opt: np.ndarray
    l_ts: np.ndarray
    alpha_0: np.ndarray
    v_max: np.ndarray
    tau_act: np.ndarray
    tau_deact: np.ndarray
    fiber_damping: np.ndarray
    rigid_tendon_ratio_cutoff: np.ndarray
    max_pennation_rad: np.ndarray
    substeps: np.ndarray
    tendon_strain: np.ndarray
    passive_fiber_strain: np.ndarray
    tau_smooth: np.ndarray

    def __post_init__(self) -> None:
        n = max(np.size(getattr(self, f.name)) for f in fields(self))
        for f in fields(self):
            arr = np.broadcast_to(
                np.asarray(getattr(self, f.name), dtype=np.float64), (n,)
            ).copy()
            object.__setattr__(self, f.name, arr)
        if np.any(self.fiber_damping <= 0.0):
            raise ValueError(
                "fiber_damping must be > 0: the elastic fiber ODE is singular at zero activation."
            )
        if np.any(self.substeps < 1):
            raise ValueError("substeps must be >= 1.")

    @classmethod
    def create(
        cls,
        f_max: Sequence[float] | np.ndarray,
        l_opt: Sequence[float] | np.ndarray,
        l_ts: Sequence[float] | np.ndarray,
        alpha_0: Sequence[float] | np.ndarray = 0.0,
        *,
        v_max: float | np.ndarray = 10.0,
        tau_act: float | np.ndarray = 0.01,
        tau_deact: float | np.ndarray = 0.04,
        fiber_damping: float | np.ndarray = 0.1,
        rigid_tendon_ratio_cutoff: float | np.ndarray = 1.0,
        max_pennation_rad: float | np.ndarray = float(np.arccos(0.1)),
        substeps: int | np.ndarray = 8,
        tendon_strain: float | np.ndarray = 0.049,
        passive_fiber_strain: float | np.ndarray = 0.6,
        tau_smooth: float | np.ndarray = 0.0,
    ) -> ElasticMuscleParams:
        """Builds params with OpenSim/MuJoCo defaults for everything but the geometry.

        ``max_pennation_rad`` defaults to ``acos(0.1)`` (84.26 deg), OpenSim's
        ``MuscleFixedWidthPennationModel`` default.
        """
        return cls(
            f_max=f_max,
            l_opt=l_opt,
            l_ts=l_ts,
            alpha_0=alpha_0,
            v_max=v_max,
            tau_act=tau_act,
            tau_deact=tau_deact,
            fiber_damping=fiber_damping,
            rigid_tendon_ratio_cutoff=rigid_tendon_ratio_cutoff,
            max_pennation_rad=max_pennation_rad,
            substeps=substeps,
            tendon_strain=tendon_strain,
            passive_fiber_strain=passive_fiber_strain,
            tau_smooth=tau_smooth,
        )

    def __len__(self) -> int:
        return int(self.f_max.shape[0])

    def select(self, idx: np.ndarray | Sequence[int] | slice) -> ElasticMuscleParams:
        """Returns the params of a subset of muscles."""
        return ElasticMuscleParams(
            **{f.name: getattr(self, f.name)[idx] for f in fields(self)}
        )

    def replace(self, **changes: float | np.ndarray) -> ElasticMuscleParams:
        """Returns a copy with some fields replaced."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update(changes)
        return ElasticMuscleParams(**values)

    # Derived arrays are cached: treat the parameter arrays as read-only.
    @cached_property
    def rigid(self) -> np.ndarray:
        """Boolean mask of muscles that take the rigid-tendon branch."""
        return self.l_ts / self.l_opt < self.rigid_tendon_ratio_cutoff

    @cached_property
    def sin_alpha_0(self) -> np.ndarray:
        return np.sin(self.alpha_0)

    @cached_property
    def min_fiber_length(self) -> np.ndarray:
        """Lower bound of the normalized fiber length (pennation clamp or 0.2)."""
        return np.maximum(
            MIN_NORM_FIBER_LENGTH, self.sin_alpha_0 / np.sin(self.max_pennation_rad)
        )

    @cached_property
    def tendon_stiffness(self) -> np.ndarray:
        """De Groote tendon exponent ``k_T`` giving ``f_T = 1`` at ``tendon_strain``."""
        return np.log((1.0 + C3) / C1) / self.tendon_strain

    @cached_property
    def compliant(self) -> ElasticMuscleParams:
        """The params of the muscles with a compliant tendon (not :attr:`rigid`)."""
        return self.select(~self.rigid)

    def prm_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns ``(dynprm, gainprm)`` rows of shape ``(n, 10)`` for the actuators."""
        n = len(self)
        dyn = np.zeros((n, 10))
        for k, name in enumerate(DYNPRM_LAYOUT):
            dyn[:, k] = getattr(self, name)
        dyn[:, _TAG_SLOT] = ELASTIC_MUSCLE_TAG
        gain = np.stack([getattr(self, name) for name in GAINPRM_LAYOUT], axis=1)
        return dyn, gain

    @classmethod
    def from_prm(cls, dynprm: np.ndarray, gainprm: np.ndarray) -> ElasticMuscleParams:
        """Inverse of :meth:`prm_arrays`."""
        values = {name: dynprm[:, k] for k, name in enumerate(DYNPRM_LAYOUT)}
        values.update({name: gainprm[:, k] for k, name in enumerate(GAINPRM_LAYOUT)})
        return cls(**values)

    @classmethod
    def from_model(
        cls, model: mujoco.MjModel, ids: np.ndarray | Sequence[int] | None = None
    ) -> ElasticMuscleParams:
        """Reads the params of elastic muscles of a compiled model.

        Args:
            model: Compiled model.
            ids: Elastic actuator ids; ``None`` reads all of them, in actuator order.
        """
        ids = elastic_actuator_ids(model) if ids is None else np.asarray(ids, int)
        return cls.from_prm(
            np.asarray(model.actuator_dynprm)[ids],
            np.asarray(model.actuator_gainprm)[ids],
        )


# ---------------------------------------------------------------- curves


def active_force_length(lm: np.ndarray) -> np.ndarray:
    """De Groote active force-length multiplier ``f_L``."""
    x = np.asarray(lm)[..., None]
    return np.sum(_B1 * np.exp(-0.5 * (x - _B2) ** 2 / (_B3 + _B4 * x) ** 2), axis=-1)


def active_force_length_deriv(lm: np.ndarray) -> np.ndarray:
    """Derivative of :func:`active_force_length`."""
    x = np.asarray(lm)[..., None]
    den = _B3 + _B4 * x
    g = _B1 * np.exp(-0.5 * (x - _B2) ** 2 / den**2)
    return np.sum(g * (_B2 - x) * (_B3 + _B2 * _B4) / den**3, axis=-1)


def passive_force_length(lm: np.ndarray, e0: np.ndarray) -> np.ndarray:
    """De Groote passive fiber force multiplier ``f_P`` (zero at ``l = 0.2``)."""
    offset = np.exp(KPE * (MIN_NORM_FIBER_LENGTH - 1.0) / e0)
    return (np.exp(KPE * (lm - 1.0) / e0) - offset) / (np.exp(KPE) - offset)


def passive_force_length_deriv(lm: np.ndarray, e0: np.ndarray) -> np.ndarray:
    """Derivative of :func:`passive_force_length`."""
    offset = np.exp(KPE * (MIN_NORM_FIBER_LENGTH - 1.0) / e0)
    return KPE / e0 * np.exp(KPE * (lm - 1.0) / e0) / (np.exp(KPE) - offset)


def force_velocity(v: np.ndarray) -> np.ndarray:
    """De Groote force-velocity multiplier ``f_V`` (``v`` in units of ``v_max``)."""
    return D1 * np.arcsinh(D2 * v + D3) + D4


def force_velocity_deriv(v: np.ndarray) -> np.ndarray:
    """Derivative of :func:`force_velocity`."""
    return D1 * D2 / np.sqrt((D2 * v + D3) ** 2 + 1.0)


def tendon_force_length(lt: np.ndarray, k_t: np.ndarray) -> np.ndarray:
    """De Groote tendon force multiplier ``f_T``, clamped at zero when slack."""
    return np.maximum(
        0.0, C1 * np.exp(np.minimum(k_t * (lt - C2), MAX_TENDON_EXPONENT)) - C3
    )


def tendon_force_length_deriv(lt: np.ndarray, k_t: np.ndarray) -> np.ndarray:
    """Derivative of :func:`tendon_force_length` (zero when slack)."""
    e = C1 * k_t * np.exp(np.minimum(k_t * (lt - C2), MAX_TENDON_EXPONENT))
    return np.where(lt > 1.0, e, 0.0)


def activation_rate(
    ctrl: np.ndarray,
    act: np.ndarray,
    tau_act: np.ndarray,
    tau_deact: np.ndarray,
    tau_smooth: np.ndarray,
) -> np.ndarray:
    """MuJoCo's ``mju_muscleDynamics``: ``da/dt`` with activation-dependent time constants."""
    u = np.clip(ctrl, 0.0, 1.0)
    a = np.clip(act, 0.0, 1.0)
    ta = tau_act * (0.5 + 1.5 * a)
    td = tau_deact / (0.5 + 1.5 * a)
    du = u - act
    x = np.clip(du / np.maximum(_MJ_MINVAL, tau_smooth) + 0.5, 0.0, 1.0)
    sig = x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
    tau = np.where(
        tau_smooth < _MJ_MINVAL, np.where(du > 0.0, ta, td), td + (ta - td) * sig
    )
    return du / np.maximum(_MJ_MINVAL, tau)


# ---------------------------------------------------------------- musculotendon model


def cos_pennation(lm: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Cosine of the pennation angle at normalized fiber length ``lm`` (constant width)."""
    s = p.sin_alpha_0 / lm
    return np.sqrt(np.maximum(0.0, 1.0 - s * s))


def normalized_tendon_length(
    lm: np.ndarray, lmt: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Tendon length over slack length, given fiber length ``lm`` and MTU length ``lmt`` [m]."""
    return (lmt - lm * cos_pennation(lm, p) * p.l_opt) / p.l_ts


def tendon_force(lm: np.ndarray, lmt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Tendon force [N] (positive in tension)."""
    return p.f_max * tendon_force_length(
        normalized_tendon_length(lm, lmt, p), p.tendon_stiffness
    )


def rigid_fiber_length(lmt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Normalized fiber length of a rigid-tendon muscle, clamped to the fiber-length bounds."""
    along = (lmt - p.l_ts) / p.l_opt
    lm = np.sqrt(along * along + p.sin_alpha_0**2)
    return np.clip(lm, p.min_fiber_length, MAX_NORM_FIBER_LENGTH)


@dataclass(frozen=True)
class _ResidualConstants:
    """Per-step constants of :func:`_fiber_residual` (hoisted out of the Newton loop)."""

    vscale: np.ndarray
    offset: np.ndarray
    passive_den: np.ndarray
    kpe_e0: np.ndarray
    lt_scale: np.ndarray

    @classmethod
    def of(cls, h: np.ndarray, p: ElasticMuscleParams) -> _ResidualConstants:
        e0 = p.passive_fiber_strain
        offset = np.exp(KPE * (MIN_NORM_FIBER_LENGTH - 1.0) / e0)
        return cls(
            vscale=1.0 / (h * p.v_max),
            offset=offset,
            passive_den=np.exp(KPE) - offset,
            kpe_e0=KPE / e0,
            lt_scale=p.l_opt / p.l_ts,
        )


def _fiber_residual(
    lm_new: np.ndarray,
    lm_old: np.ndarray,
    lmt: np.ndarray,
    act: np.ndarray,
    h: float | np.ndarray,
    p: ElasticMuscleParams,
    c: _ResidualConstants | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-Euler residual ``cos(alpha) * F_fiber - f_T`` and its derivative in ``lm_new``.

    Each curve and its derivative share their exponentials; the arithmetic is the same
    as evaluating the curve functions above one by one.
    """
    c = _ResidualConstants.of(h, p) if c is None else c
    vscale = c.vscale
    v = (lm_new - lm_old) * vscale
    s0 = p.sin_alpha_0
    cos = cos_pennation(lm_new, p)
    cos_safe = np.maximum(cos, 1e-6)
    x = lm_new[..., None]
    den = _B3 + _B4 * x
    g = _B1 * np.exp(-0.5 * (x - _B2) ** 2 / den**2)
    fl = np.sum(g, axis=-1)
    dfl = np.sum(g * (_B2 - x) * (_B3 + _B2 * _B4) / den**3, axis=-1)
    u = D2 * v + D3
    fv = D1 * np.arcsinh(u) + D4
    dfv = D1 * D2 / np.sqrt(u**2 + 1.0)
    ep = np.exp(KPE * (lm_new - 1.0) / p.passive_fiber_strain)
    fp = (ep - c.offset) / c.passive_den
    dfp = c.kpe_e0 * ep / c.passive_den
    beta = p.fiber_damping
    fiber = act * fl * fv + fp + beta * v
    lt = (lmt - lm_new * cos * p.l_opt) / p.l_ts
    k_t = p.tendon_stiffness
    et = np.exp(np.minimum(k_t * (lt - C2), MAX_TENDON_EXPONENT))
    ft = np.maximum(0.0, C1 * et - C3)
    dft = np.where(lt > 1.0, C1 * k_t * et, 0.0)
    d_fiber = act * dfl * fv + act * fl * dfv * vscale + dfp + beta * vscale
    d_cos = s0 * s0 / (lm_new**3 * cos_safe)
    d_lt = -c.lt_scale / cos_safe
    r = cos * fiber - ft
    dr = d_cos * fiber + cos * d_fiber - dft * d_lt
    return r, dr


def step_fiber_length(
    lm: np.ndarray,
    lmt: np.ndarray,
    vmt: np.ndarray,
    act: np.ndarray,
    act_dot: np.ndarray,
    dt: float,
    p: ElasticMuscleParams,
) -> np.ndarray:
    """Advances the normalized fiber length over one step of length ``dt``.

    Runs ``p.substeps`` backward-Euler substeps. Over the step the MTU length moves
    linearly with the (fixed) MTU velocity ``vmt`` and the activation follows MuJoCo's
    Euler update ``act + s * act_dot``. Each substep is solved with :data:`NEWTON_ITERS`
    Newton iterations, clamped to the fiber-length bounds.
    """
    lm = np.asarray(lm, dtype=np.float64).copy()
    lo = p.min_fiber_length
    nsub = p.substeps.astype(np.int64)
    max_sub = int(nsub.max()) if nsub.size else 0
    h = dt / nsub
    c = _ResidualConstants.of(h, p)
    for k in range(max_sub):
        active = k < nsub
        s = (k + 1) * h
        lmt_k = lmt + s * vmt
        a_k = act + s * act_dot
        guess = lm.copy()
        for _ in range(NEWTON_ITERS):
            r, dr = _fiber_residual(guess, lm, lmt_k, a_k, h, p, c)
            guess = np.clip(
                guess - r / np.where(np.abs(dr) > 1e-12, dr, 1e-12),
                lo,
                MAX_NORM_FIBER_LENGTH,
            )
        lm = np.where(active, guess, lm)
    return lm


def fiber_velocity(
    lm: np.ndarray, lmt: np.ndarray, act: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Normalized fiber velocity solving the force equilibrium (the continuous ODE RHS).

    Solves ``act * f_L * f_V(v) + f_P + beta * v = f_T / cos(alpha)`` for ``v``; the left
    side is strictly increasing in ``v`` for ``beta > 0``. ``d lm / dt = v_max * v``.
    The fiber is held at its bounds: a velocity that would leave them is zeroed.
    """
    cos = np.maximum(cos_pennation(lm, p), 1e-6)
    target = tendon_force(lm, lmt, p) / p.f_max / cos - passive_force_length(
        lm, p.passive_fiber_strain
    )
    gain = act * active_force_length(lm)
    beta = p.fiber_damping

    def g(v: np.ndarray) -> np.ndarray:
        return gain * force_velocity(v) + beta * v - target

    lo = np.full_like(target, -1.0)
    hi = np.full_like(target, 1.0)
    for _ in range(200):
        bad = g(lo) > 0
        if not bad.any():
            break
        lo = np.where(bad, 2.0 * lo, lo)
    for _ in range(200):
        bad = g(hi) < 0
        if not bad.any():
            break
        hi = np.where(bad, 2.0 * hi, hi)
    v = 0.5 * (lo + hi)
    for _ in range(100):
        gv = g(v)
        if np.all(np.abs(gv) < 1e-14):
            break
        lo = np.where(gv < 0, v, lo)
        hi = np.where(gv >= 0, v, hi)
        newton = v - gv / (gain * force_velocity_deriv(v) + beta)
        v = np.where((newton >= lo) & (newton <= hi), newton, 0.5 * (lo + hi))
    at_lo = (lm <= p.min_fiber_length) & (v < 0)
    at_hi = (lm >= MAX_NORM_FIBER_LENGTH) & (v > 0)
    return np.where(at_lo | at_hi, 0.0, v)


def equilibrium_fiber_length(
    lmt: np.ndarray, act: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Static-equilibrium normalized fiber length (zero fiber velocity) for each muscle.

    Bisection on ``cos(alpha) * (act * f_L + f_P) - f_T`` over the fiber-length bounds;
    rigid-tendon muscles return their geometric fiber length.
    """
    lmt = np.broadcast_to(np.asarray(lmt, dtype=np.float64), (len(p),))
    act = np.broadcast_to(np.asarray(act, dtype=np.float64), (len(p),))
    lo = p.min_fiber_length.copy()
    hi = np.full_like(lo, MAX_NORM_FIBER_LENGTH)

    def r(lm: np.ndarray) -> np.ndarray:
        fiber = act * active_force_length(lm) + passive_force_length(
            lm, p.passive_fiber_strain
        )
        return cos_pennation(lm, p) * fiber - tendon_force(lm, lmt, p) / p.f_max

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        neg = r(mid) < 0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    lm = 0.5 * (lo + hi)
    return np.where(p.rigid, rigid_fiber_length(lmt, p), lm)


@dataclass(frozen=True)
class MuscleStepResult:
    """Output of :func:`elastic_muscle_step` (arrays of shape ``(n,)``).

    Attributes:
        fiber_rate: ``act_dot`` for the fiber-length element.
        activation_rate: ``act_dot`` for the activation element.
        gain: MuJoCo gain (active fiber force per unit activation, negative = pulling).
        bias: MuJoCo bias, so that ``gain * activation + bias == force``.
        force: Actuator force [N], ``-tendon force``.
        fiber_length: Normalized fiber length at the start of the step.
        fiber_length_next: Normalized fiber length at the end of the step.
    """

    fiber_rate: np.ndarray
    activation_rate: np.ndarray
    gain: np.ndarray
    bias: np.ndarray
    force: np.ndarray
    fiber_length: np.ndarray
    fiber_length_next: np.ndarray


def elastic_muscle_step(
    fiber_length: np.ndarray,
    activation: np.ndarray,
    ctrl: np.ndarray,
    lmt: np.ndarray,
    vmt: np.ndarray,
    dt: float,
    p: ElasticMuscleParams,
) -> MuscleStepResult:
    """Evaluates the muscle at the current state and advances it by ``dt``.

    The force depends only on the current state: the tendon force for elastic muscles, and
    ``cos(alpha) * (a f_L f_V + f_P + beta v)`` (clamped to tension) for rigid ones.
    """
    a_dot = activation_rate(ctrl, activation, p.tau_act, p.tau_deact, p.tau_smooth)
    rigid = p.rigid
    lm = np.where(
        rigid,
        rigid_fiber_length(lmt, p),
        np.clip(fiber_length, p.min_fiber_length, MAX_NORM_FIBER_LENGTH),
    )
    lm_next = rigid_fiber_length(lmt + dt * vmt, p)
    el = ~rigid
    if el.all():
        lm_next = step_fiber_length(lm, lmt, vmt, activation, a_dot, dt, p)
    elif el.any():  # the fiber ODE only for the compliant muscles
        lm_next[el] = step_fiber_length(
            lm[el], lmt[el], vmt[el], activation[el], a_dot[el], dt, p.compliant
        )
    cos = cos_pennation(lm, p)
    fl = active_force_length(lm)
    v_rigid = vmt * cos / (p.l_opt * p.v_max)
    v = np.where(rigid, v_rigid, (lm_next - lm) / (dt * p.v_max))
    gain = -p.f_max * cos * fl * force_velocity(v)
    rigid_tension = cos * (
        activation * fl * force_velocity(v_rigid)
        + passive_force_length(lm, p.passive_fiber_strain)
        + p.fiber_damping * v_rigid
    )
    tension = np.where(
        rigid, p.f_max * np.maximum(rigid_tension, 0.0), tendon_force(lm, lmt, p)
    )
    force = -tension
    return MuscleStepResult(
        fiber_rate=(lm_next - fiber_length) / dt,
        activation_rate=a_dot,
        gain=gain,
        bias=force - gain * activation,
        force=force,
        fiber_length=lm,
        fiber_length_next=lm_next,
    )


# ---------------------------------------------------------------- model helpers


def elastic_actuator_mask(model: mujoco.MjModel) -> np.ndarray:
    """Boolean mask over actuators that are elastic muscles (tagged user actuators).

    Model stand-ins without the actuator type/parameter fields (test doubles) give an
    all-false mask.
    """
    try:
        return _elastic_mask(model)
    except (AttributeError, IndexError, TypeError):
        for name in ("actuator_dyntype", "actuator_actadr", "actuator_gainprm"):
            arr = getattr(model, name, None)
            if arr is not None:
                return np.zeros(len(arr), dtype=bool)
        return np.zeros(int(getattr(model, "nu", 0)), dtype=bool)


def _elastic_mask(model: mujoco.MjModel) -> np.ndarray:
    user = int(mujoco.mjtDyn.mjDYN_USER)
    return (
        (np.asarray(model.actuator_dyntype).astype(int) == user)
        & (
            np.asarray(model.actuator_gaintype).astype(int)
            == int(mujoco.mjtGain.mjGAIN_USER)
        )
        & (
            np.asarray(model.actuator_biastype).astype(int)
            == int(mujoco.mjtBias.mjBIAS_USER)
        )
        & (np.asarray(model.actuator_actnum) == 2)
        & (np.asarray(model.actuator_dynprm)[:, _TAG_SLOT] == ELASTIC_MUSCLE_TAG)
    )


def elastic_actuator_ids(model: mujoco.MjModel) -> np.ndarray:
    """Actuator ids of the elastic muscles, ascending."""
    return np.flatnonzero(elastic_actuator_mask(model))


def muscle_actuator_mask(model: mujoco.MjModel) -> np.ndarray:
    """Boolean mask over actuators that are native MuJoCo muscles or elastic muscles."""
    native = (
        np.asarray(model.actuator_dyntype).astype(int)
        == int(mujoco.mjtDyn.mjDYN_MUSCLE)
    ) | (
        np.asarray(model.actuator_gaintype).astype(int)
        == int(mujoco.mjtGain.mjGAIN_MUSCLE)
    )
    return native | elastic_actuator_mask(model)


def is_muscle_actuator(model: mujoco.MjModel, idx: int) -> bool:
    """True for native MuJoCo muscles and for elastic muscles."""
    return bool(muscle_actuator_mask(model)[idx])


def has_elastic_muscles(model: mujoco.MjModel) -> bool:
    """True if ``model`` has at least one elastic muscle."""
    return bool(elastic_actuator_mask(model).any())


def is_elastic_spec_actuator(actuator: mujoco.MjsActuator) -> bool:
    """Spec-level counterpart of :func:`elastic_actuator_mask` for one actuator."""
    return (
        int(actuator.dyntype) == int(mujoco.mjtDyn.mjDYN_USER)
        and int(actuator.actdim) == 2
        and float(actuator.dynprm[_TAG_SLOT]) == ELASTIC_MUSCLE_TAG
    )


def muscle_activation_slice(
    model: mujoco.MjModel, act: np.ndarray | None = None
) -> np.ndarray:
    """Activation-element indices (``actadr + actnum - 1``) of all muscle actuators.

    Args:
        model: Compiled model.
        act: Optional activation array (``(..., na)``); if given, returns ``act[..., idx]``.

    Returns:
        The indices into ``data.act``, or the selected activations when ``act`` is given.
    """
    ids = np.flatnonzero(muscle_actuator_mask(model))
    idx = (
        np.asarray(model.actuator_actadr)[ids]
        + np.asarray(model.actuator_actnum)[ids]
        - 1
    )
    idx = idx.astype(np.int64)
    return idx if act is None else np.asarray(act)[..., idx]


def activation_indices(model: mujoco.MjModel) -> np.ndarray:
    """Per actuator, the index of its activation element in ``data.act`` (``-1`` if stateless).

    The activation is the last element of each block, so this is ``actuator_actadr`` for
    native actuators and ``actadr + 1`` for elastic muscles.
    """
    adr = np.asarray(model.actuator_actadr).astype(np.int64)
    num = np.asarray(model.actuator_actnum).astype(np.int64)
    return np.where(num > 0, adr + num - 1, -1)


_ACT_STATE_CACHE: weakref.WeakKeyDictionary[mujoco.MjModel, np.ndarray | None] = (
    weakref.WeakKeyDictionary()
)


def activation_state_indices(model: mujoco.MjModel) -> np.ndarray | None:
    """Indices of ``data.act`` without the elastic muscles' fiber-length elements.

    Policy observations of the activation state must not contain fiber lengths. Returns
    ``None`` for models without elastic muscles (use ``data.act`` as is); the result is
    cached per model.
    """
    try:
        return _ACT_STATE_CACHE[model]
    except KeyError:
        pass
    mask = elastic_actuator_mask(model)
    if mask.any():
        keep = np.ones(int(model.na), dtype=bool)
        keep[np.asarray(model.actuator_actadr)[mask]] = False
        out: np.ndarray | None = np.flatnonzero(keep)
    else:
        out = None
    _ACT_STATE_CACHE[model] = out
    return out


def convert_spec_muscles(
    spec: mujoco.MjSpec, names: Sequence[str], params: ElasticMuscleParams
) -> None:
    """Turns the named actuators of ``spec`` into elastic muscles in place.

    The transmission (tendon) is kept. Sets user dyn/gain/bias types, ``actdim=2``,
    ``ctrlrange=[0, 1]``, no activation limits and no ``actearly``, and writes ``params``
    into ``dynprm`` / ``gainprm``.
    """
    if len(names) != len(params):
        raise ValueError(f"{len(names)} names but {len(params)} parameter rows.")
    dyn, gain = params.prm_arrays()
    for k, name in enumerate(names):
        act = spec.actuator(name)
        if act is None:
            raise KeyError(f"actuator {name!r} not in spec")
        act.dyntype = mujoco.mjtDyn.mjDYN_USER
        act.gaintype = mujoco.mjtGain.mjGAIN_USER
        act.biastype = mujoco.mjtBias.mjBIAS_USER
        act.actdim = 2
        act.dynprm = dyn[k]
        act.gainprm = gain[k]
        act.biasprm = np.zeros(10)
        act.actlimited = mujoco.mjtLimited.mjLIMITED_FALSE
        act.actearly = False
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [0.0, 1.0]


def initialize_fiber_lengths(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Writes the static-equilibrium fiber length into ``data.act`` for every elastic muscle.

    Uses the current activation and ``data.actuator_length``, so call it after setting
    ``qpos`` and running ``mj_forward`` (or ``mj_kinematics`` + ``mj_transmission``).
    """
    ids = elastic_actuator_ids(model)
    if ids.size == 0:
        return
    p = ElasticMuscleParams.from_model(model)
    adr = np.asarray(model.actuator_actadr)[ids]
    data.act[adr] = equilibrium_fiber_length(
        data.actuator_length[ids], data.act[adr + 1], p
    )


@dataclass(frozen=True)
class IsometricState:
    """Static equilibrium of elastic muscles at fixed MTU length (arrays of shape ``(n,)``).

    Attributes:
        fiber_length: Normalized fiber length.
        pennation: Pennation angle [rad].
        tendon_strain: Tendon strain (0 for rigid-branch muscles).
        tension: Tendon force [N], positive in tension.
        passive_tension: Passive fiber force along the tendon [N].
    """

    fiber_length: np.ndarray
    pennation: np.ndarray
    tendon_strain: np.ndarray
    tension: np.ndarray
    passive_tension: np.ndarray


def isometric_state(
    p: ElasticMuscleParams, lmt: np.ndarray, activation: np.ndarray | float
) -> IsometricState:
    """Muscle state at static equilibrium (zero fiber velocity) and fixed activation.

    Elastic muscles balance the fiber against the tendon; rigid-branch muscles take the
    geometric fiber length. Matches OpenSim's equilibrium at zero velocity.
    """
    act = np.broadcast_to(np.asarray(activation, dtype=np.float64), (len(p),))
    lm = equilibrium_fiber_length(lmt, act, p)
    cos = cos_pennation(lm, p)
    fp = passive_force_length(lm, p.passive_fiber_strain)
    rigid_tension = p.f_max * np.maximum(
        cos * (act * active_force_length(lm) + fp), 0.0
    )
    strain = np.where(p.rigid, 0.0, normalized_tendon_length(lm, lmt, p) - 1.0)
    return IsometricState(
        fiber_length=lm,
        pennation=np.arccos(np.clip(cos, -1.0, 1.0)),
        tendon_strain=strain,
        tension=np.where(p.rigid, rigid_tension, tendon_force(lm, lmt, p)),
        passive_tension=p.f_max * cos * fp,
    )


@dataclass(frozen=True)
class FiberState:
    """Instantaneous fiber state of elastic muscles (arrays of shape ``(n,)``).

    Attributes:
        fiber_length: Fiber length [m].
        fiber_velocity: Fiber velocity [m/s], positive when lengthening.
        activation: Activation.
        active_force_length: ``f_L``.
        active_fiber_force: ``F_max a f_L f_V`` along the fiber [N].
        passive_fiber_force: ``F_max (f_P + beta v)`` along the fiber [N].
        params: Muscle parameters.
    """

    fiber_length: np.ndarray
    fiber_velocity: np.ndarray
    activation: np.ndarray
    active_force_length: np.ndarray
    active_fiber_force: np.ndarray
    passive_fiber_force: np.ndarray
    params: ElasticMuscleParams


def fiber_state(
    model: mujoco.MjModel, data: mujoco.MjData, ids: np.ndarray | Sequence[int]
) -> FiberState:
    """Fiber length, velocity and forces of elastic muscles from their own state.

    Elastic muscles read the fiber length from ``data.act`` and the velocity from the
    force equilibrium (:func:`fiber_velocity`); rigid-branch muscles follow the MTU.
    Needs ``actuator_length`` / ``actuator_velocity`` of the current state.
    """
    ids = np.asarray(ids, dtype=int)
    p = ElasticMuscleParams.from_model(model, ids)
    adr = np.asarray(model.actuator_actadr)[ids]
    lmt = np.asarray(data.actuator_length)[ids]
    vmt = np.asarray(data.actuator_velocity)[ids]
    a = np.asarray(data.act)[adr + 1]
    lm = np.where(
        p.rigid,
        rigid_fiber_length(lmt, p),
        np.clip(np.asarray(data.act)[adr], p.min_fiber_length, MAX_NORM_FIBER_LENGTH),
    )
    cos = cos_pennation(lm, p)
    v = np.where(
        p.rigid, vmt * cos / (p.l_opt * p.v_max), fiber_velocity(lm, lmt, a, p)
    )
    fl = active_force_length(lm)
    return FiberState(
        fiber_length=lm * p.l_opt,
        fiber_velocity=v * p.v_max * p.l_opt,
        activation=a,
        active_force_length=fl,
        active_fiber_force=p.f_max * a * fl * force_velocity(v),
        passive_fiber_force=p.f_max
        * (passive_force_length(lm, p.passive_fiber_strain) + p.fiber_damping * v),
        params=p,
    )


def params_from_opensim(
    osim_path: str | Path, names: Sequence[str], **overrides: float
) -> ElasticMuscleParams:
    """Reads muscle parameters from an OpenSim ``.osim`` file (stdlib XML).

    Reads ``max_isometric_force``, ``optimal_fiber_length``, ``tendon_slack_length``,
    ``pennation_angle_at_optimal``, ``max_contraction_velocity``, ``fiber_damping``,
    activation time constants and the tendon / passive-fiber ``strain_at_one_norm_force``
    when present, falling back to the file's ``<defaults>`` and then to OpenSim's defaults.
    """
    root = ET.parse(osim_path).getroot()
    muscles = {
        el.get("name"): el
        for el in root.iter()
        if el.tag.endswith("Muscle") and el.get("name")
    }
    defaults = {el.tag: el for el in root.iter("defaults")}
    default_muscles = [
        el for d in defaults.values() for el in d if el.tag.endswith("Muscle")
    ]

    def read(el: ET.Element, path: str) -> float | None:
        for src in [el, *default_muscles]:
            node = src.find(path)
            if node is not None and node.text and node.text.strip():
                return float(node.text)
        return None

    keys = {
        "f_max": ("max_isometric_force", None),
        "l_opt": ("optimal_fiber_length", None),
        "l_ts": ("tendon_slack_length", None),
        "alpha_0": ("pennation_angle_at_optimal", 0.0),
        "v_max": ("max_contraction_velocity", 10.0),
        "fiber_damping": ("fiber_damping", 0.1),
        "tau_act": ("activation_time_constant", 0.01),
        "tau_deact": ("deactivation_time_constant", 0.04),
        "tendon_strain": ("TendonForceLengthCurve/strain_at_one_norm_force", 0.049),
        "passive_fiber_strain": ("FiberForceLengthCurve/strain_at_one_norm_force", 0.6),
    }
    values: dict[str, list[float]] = {k: [] for k in keys}
    for name in names:
        if name not in muscles:
            raise KeyError(f"muscle {name!r} not in {osim_path}")
        for key, (path, default) in keys.items():
            val = read(muscles[name], path)
            if val is None:
                if default is None:
                    raise ValueError(f"{name}: missing {path}")
                val = default
            values[key].append(val)
    arrays = {k: np.asarray(v) for k, v in values.items()}
    arrays.update(overrides)
    return ElasticMuscleParams.create(**arrays)


# ---------------------------------------------------------------- CPU callbacks


_CALLBACK_GETTERS = (
    mujoco.get_mjcb_act_dyn,
    mujoco.get_mjcb_act_gain,
    mujoco.get_mjcb_act_bias,
)
_CALLBACK_SETTERS = (
    mujoco.set_mjcb_act_dyn,
    mujoco.set_mjcb_act_gain,
    mujoco.set_mjcb_act_bias,
)
ActCallback = Callable[[mujoco.MjModel, mujoco.MjData, int], float]


@contextlib.contextmanager
def suspended_callbacks() -> Iterator[None]:
    """Temporarily removes all ``mjcb_act_*`` callbacks (needed to compile user-actuator models)."""
    saved = [get() for get in _CALLBACK_GETTERS]
    for set_ in _CALLBACK_SETTERS:
        set_(None)
    try:
        yield
    finally:
        for set_, cb in zip(_CALLBACK_SETTERS, saved, strict=True):
            set_(cb)


def compile_spec(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """Compiles ``spec`` with the activation callbacks suspended."""
    with suspended_callbacks():
        return spec.compile()


@dataclass
class _ModelInfo:
    ids: np.ndarray
    mask: np.ndarray
    first: int
    adr: np.ndarray
    is_elastic: list[bool]
    actadr: list[int]
    prm: tuple[np.ndarray, np.ndarray] | None = None
    params: ElasticMuscleParams | None = None

    def params_of(self, m: mujoco.MjModel) -> ElasticMuscleParams:
        """The model's params, rebuilt only when its ``dynprm`` / ``gainprm`` change."""
        dyn = np.asarray(m.actuator_dynprm)[self.ids]
        gain = np.asarray(m.actuator_gainprm)[self.ids]
        if (
            self.params is None
            or not np.array_equal(dyn, self.prm[0])
            or not np.array_equal(gain, self.prm[1])
        ):
            self.prm = (dyn, gain)
            self.params = ElasticMuscleParams.from_prm(dyn, gain)
        return self.params


class _Engine:
    """Vectorised evaluation of all elastic muscles of a model once per actuation pass."""

    def __init__(
        self,
        previous: tuple[ActCallback | None, ActCallback | None, ActCallback | None],
    ) -> None:
        self.previous = previous
        self.models: weakref.WeakKeyDictionary[mujoco.MjModel, _ModelInfo] = (
            weakref.WeakKeyDictionary()
        )
        self.cache: weakref.WeakKeyDictionary[mujoco.MjData, list[list[float]]] = (
            weakref.WeakKeyDictionary()
        )
        self._last: tuple[weakref.ref, _ModelInfo] | None = None

    def info(self, m: mujoco.MjModel) -> _ModelInfo:
        last = self._last
        if last is not None and last[0]() is m:
            return last[1]
        info = self.models.get(m)
        if info is None:
            mask = elastic_actuator_mask(m)
            ids = np.flatnonzero(mask)
            first = int(ids[0]) if ids.size else -1
            info = _ModelInfo(
                ids=ids,
                mask=mask,
                first=first,
                adr=np.asarray(m.actuator_actadr)[ids],
                is_elastic=mask.tolist(),
                actadr=np.asarray(m.actuator_actadr).tolist(),
            )
            self.models[m] = info
        self._last = (weakref.ref(m), info)
        return info

    def compute(self, m: mujoco.MjModel, d: mujoco.MjData, info: _ModelInfo) -> None:
        ids, adr = info.ids, info.adr
        p = info.params_of(m)
        res = elastic_muscle_step(
            d.act[adr],
            d.act[adr + 1],
            d.ctrl[ids],
            d.actuator_length[ids],
            d.actuator_velocity[ids],
            float(m.opt.timestep),
            p,
        )
        out = np.zeros((4, m.nu))
        out[:, ids] = (res.gain, res.bias, res.fiber_rate, res.activation_rate)
        self.cache[d] = out.tolist()

    def dyn(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        info = self.info(m)
        if not info.is_elastic[i]:
            prev = self.previous[0]
            return prev(m, d, i) if prev is not None else 0.0
        if i == info.first or d not in self.cache:
            self.compute(m, d, info)
        # MuJoCo zeroes this actuator's act_dot block right before the call and ignores the
        # return value for actnum > 1, so each call writes its own block.
        out = self.cache[d]
        adr = info.actadr[i]
        act_dot = d.act_dot
        act_dot[adr] = out[2][i]
        act_dot[adr + 1] = out[3][i]
        return out[3][i]

    def _term(self, m: mujoco.MjModel, d: mujoco.MjData, i: int, which: int) -> float:
        info = self.info(m)
        if not info.is_elastic[i]:
            prev = self.previous[1 + which]
            return prev(m, d, i) if prev is not None else (1.0 if which == 0 else 0.0)
        cached = self.cache.get(d)
        if cached is None:
            self.compute(m, d, info)
            cached = self.cache[d]
        return cached[which][i]

    def gain(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        return self._term(m, d, i, 0)

    def bias(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        return self._term(m, d, i, 1)


@dataclass
class CallbackHandle:
    """Restores the ``mjcb_act_*`` callbacks that were installed before :func:`install_cpu_callbacks`."""

    previous: tuple[ActCallback | None, ActCallback | None, ActCallback | None]
    engine: _Engine
    active: bool = True

    def restore(self) -> None:
        """Reinstalls the previous callbacks (idempotent)."""
        if self.active:
            for set_, cb in zip(_CALLBACK_SETTERS, self.previous, strict=True):
                set_(cb)
            self.active = False

    def __enter__(self) -> CallbackHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.restore()


def install_cpu_callbacks() -> CallbackHandle:
    """Installs the process-global elastic-muscle callbacks.

    Actuators that are not tagged elastic muscles are forwarded to the callbacks installed
    before (or get MuJoCo's defaults when there were none), so other models in the process
    keep their behaviour. Compile models with user actuators through :func:`compile_spec`
    (or inside :func:`suspended_callbacks`) while the callbacks are installed.

    Returns:
        A handle whose :meth:`CallbackHandle.restore` reinstalls the previous callbacks.
    """
    previous = tuple(get() for get in _CALLBACK_GETTERS)
    engine = _Engine(previous)  # type: ignore[arg-type]
    mujoco.set_mjcb_act_dyn(engine.dyn)
    mujoco.set_mjcb_act_gain(engine.gain)
    mujoco.set_mjcb_act_bias(engine.bias)
    return CallbackHandle(previous=previous, engine=engine)  # type: ignore[arg-type]


_SHARED: dict[str, CallbackHandle | int | None] = {"handle": None, "users": 0}


class CpuElasticRuntime:
    """One env's share of the process-global CPU callbacks.

    The first runtime installs the callbacks (:func:`install_cpu_callbacks`); the last
    :meth:`release` restores the ones that were there before. Native muscles never reach
    the callbacks, so native-muscle envs in the same process keep their behaviour.
    """

    def __init__(self) -> None:
        self.active = True
        _SHARED["users"] = int(_SHARED["users"] or 0) + 1
        if _SHARED["handle"] is None:
            _SHARED["handle"] = install_cpu_callbacks()

    @classmethod
    def acquire(cls, model: mujoco.MjModel) -> CpuElasticRuntime | None:
        """Returns a runtime if ``model`` has elastic muscles, else ``None``."""
        return cls() if has_elastic_muscles(model) else None

    @staticmethod
    def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Puts the fibers at static equilibrium for the current pose and activation.

        Call after the reset pose is written and ``mj_forward`` has run; runs
        ``mj_forward`` again so the derived quantities see the new fiber lengths.
        """
        initialize_fiber_lengths(model, data)
        mujoco.mj_forward(model, data)

    def release(self) -> None:
        """Drops this env's share (idempotent)."""
        if not self.active:
            return
        self.active = False
        _SHARED["users"] = int(_SHARED["users"] or 0) - 1
        handle = _SHARED["handle"]
        if _SHARED["users"] == 0 and isinstance(handle, CallbackHandle):
            handle.restore()
            _SHARED["handle"] = None
