# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Metabolic power of the muscles per body mass, on NumPy arrays or torch tensors.

The muscle state of :func:`myosuite.biomechanics.metabolics.mujoco_muscle_inputs` built
from batched arrays instead of one ``MjData``: actuator (muscle-tendon) lengths and
velocities, activations, excitations and the normalized fiber lengths of the compliant
elastic muscles. Native MuJoCo muscles follow MuJoCo's muscle curves (rigid tendon);
elastic muscles (:mod:`myosuite.physics.elastic_muscle`) read their fiber length from the
state and their fiber velocity from the force equilibrium, as
:func:`~myosuite.physics.elastic_muscle.fiber_state` does. The power is
:func:`~myosuite.biomechanics.metabolics.umberger2010` with its defaults, summed over
muscles and divided by body mass (W/kg); the basal rate is not included.

The same functions serve the CPU env, the mjlab twin and learning methods that score
states they did not simulate (gradients flow through every input; the elastic fiber
velocity's equilibrium solve carries the implicit-function derivative of its last Newton
steps).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics.metabolics import (
    OPENSIM_SLOW_TWITCH_FRACTION,
    EnergyModelCfg,
    MuscleParameters,
    MuscleState,
    muscle_masses,
    slow_twitch_fractions,
    umberger2010,
)
from myosuite.physics import elastic_muscle as em

_MINVAL = 1e-15  # mjMINVAL
_BISECTIONS = 24
_NEWTON = 3
_BRACKET_DOUBLINGS = 6


@dataclass(frozen=True)
class MetabolicIndex:
    """Constants of a model's muscles for :func:`metabolic_power`.

    Arrays are per muscle in :attr:`actuator_ids` order unless stated; :meth:`to_backend`
    converts them (the elastic muscles' curve tables stay in :attr:`curves`).

    Attributes:
        actuator_ids: Muscle actuators (native MuJoCo and elastic), ascending.
        act_adr: Address of each muscle's activation in ``act``.
        fib_adr: Address of each compliant elastic muscle's fiber length in ``act``.
        perm: Gather from ``concat(native, elastic)`` to :attr:`actuator_ids` order.
        native: Positions of the native muscles.
        elastic: Positions of the elastic muscles.
        nat: Native-muscle curve constants (MuJoCo ``gainprm`` / ``biasprm`` /
            ``lengthrange``), each ``(n_native,)``.
        el: Elastic-muscle constants, each ``(n_elastic,)``; ``rigid`` marks the
            rigid-tendon branch and ``fib_src`` maps each to its column of the compliant
            fiber lengths (0 for rigid ones).
        params: :class:`~myosuite.biomechanics.metabolics.MuscleParameters`.
        body_mass: Normaliser in kg.
        curves: The elastic muscles' :class:`~myosuite.physics.elastic_muscle.CurveTables`.
        energy: The energy-model options the parameters were built with.
    """

    actuator_ids: Any
    act_adr: Any
    fib_adr: Any
    perm: Any
    native: Any
    elastic: Any
    nat: dict[str, Any]
    el: dict[str, Any]
    params: MuscleParameters
    body_mass: float
    curves: Any = None
    energy: EnergyModelCfg = EnergyModelCfg()

    @classmethod
    def from_model(
        cls,
        model: mujoco.MjModel,
        body_mass: float | None = None,
        slow_twitch_fraction: float = OPENSIM_SLOW_TWITCH_FRACTION,
        energy: EnergyModelCfg | None = None,
    ) -> MetabolicIndex:
        """The index of every muscle of a compiled model.

        Args:
            model: Compiled model.
            body_mass: Normaliser in kg (``None``: ``mj_getTotalmass``).
            slow_twitch_fraction: Slow-twitch fraction of every muscle without a
                measured one (the scoring default of
                :func:`~myosuite.biomechanics.metabolics.mujoco_muscle_inputs`).
            energy: Energy-model options (muscle masses,
                :func:`~myosuite.biomechanics.metabolics.muscle_masses`, with the body
                mass ``mj_getTotalmass``; slow-twitch fractions,
                :func:`~myosuite.biomechanics.metabolics.slow_twitch_fractions`);
                ``None``: the defaults.

        Raises:
            ValueError: If the model has no muscles.
        """
        elastic_mask = em.elastic_actuator_mask(model)
        ids = np.flatnonzero(
            (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) | elastic_mask
        )
        if not len(ids):
            raise ValueError("the model has no muscles")
        is_el = elastic_mask[ids]
        nat_pos, el_pos = np.flatnonzero(~is_el), np.flatnonzero(is_el)
        perm = np.argsort(np.concatenate([nat_pos, el_pos]))
        n_ids = ids[nat_pos]
        g, b = model.actuator_gainprm[n_ids], model.actuator_biasprm[n_ids]
        lr = model.actuator_lengthrange[n_ids]
        acc0 = model.actuator_acc0[n_ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            f0 = np.where(g[:, 2] > 0, g[:, 2], g[:, 3] / acc0)
            b_f0 = np.where(b[:, 2] > 0, b[:, 2], b[:, 3] / acc0)
        l_opt = (lr[:, 1] - lr[:, 0]) / (g[:, 1] - g[:, 0])
        nat = {
            "range0": g[:, 0], "range1": g[:, 1], "f0": f0, "lmin": g[:, 4], "lmax": g[:, 5],
            "vmax": g[:, 6], "fvmax": g[:, 8], "b_range0": b[:, 0], "b_range1": b[:, 1],
            "b_f0": b_f0, "b_lmax": b[:, 5], "b_fpmax": b[:, 7], "lr0": lr[:, 0],
            "l_opt": l_opt, "l_tendon": lr[:, 0] - g[:, 0] * l_opt,
        }  # fmt: skip
        e_ids = ids[el_pos]
        el: dict[str, Any] = {}
        curves = None
        f_max, lo, vmax = np.empty(len(ids)), np.empty(len(ids)), np.empty(len(ids))
        f_max[nat_pos], lo[nat_pos], vmax[nat_pos] = f0, l_opt, g[:, 6]
        fib_adr = np.zeros(0, dtype=np.int64)
        if len(e_ids):
            p = em.ElasticMuscleParams.from_model(model, e_ids)
            src = np.cumsum(~p.rigid) - 1
            el = {
                "f_max": p.f_max, "l_opt": p.l_opt, "l_ts": p.l_ts, "v_max": p.v_max,
                "beta": p.fiber_damping, "s0": p.sin_alpha_0, "lm_min": p.min_fiber_length,
                "rigid": p.rigid, "fib_src": np.where(p.rigid, 0, src),
            }  # fmt: skip
            curves = p.curves
            f_max[el_pos], lo[el_pos], vmax[el_pos] = p.f_max, p.l_opt, p.v_max
            fib_adr = model.actuator_actadr[e_ids[~p.rigid]].astype(np.int64)
        names = [model.actuator(int(a)).name for a in ids]
        params = MuscleParameters(
            max_isometric_force=f_max,
            optimal_fiber_length=lo,
            max_contraction_velocity=vmax,
            slow_twitch_fraction=slow_twitch_fractions(names, energy, slow_twitch_fraction),
            mass=muscle_masses(names, f_max, lo, mujoco.mj_getTotalmass(model), energy),
        )  # fmt: skip
        act_adr = model.actuator_actadr[ids] + model.actuator_actnum[ids] - 1
        mass = mujoco.mj_getTotalmass(model) if body_mass is None else body_mass
        return cls(
            actuator_ids=ids.astype(np.int64), act_adr=act_adr.astype(np.int64),
            fib_adr=fib_adr, perm=perm.astype(np.int64), native=nat_pos.astype(np.int64),
            elastic=el_pos.astype(np.int64), nat=nat, el=el, params=params,
            body_mass=float(mass), curves=curves, energy=energy or EnergyModelCfg(),
        )  # fmt: skip

    @property
    def num_compliant(self) -> int:
        """Elastic muscles whose fiber length is state."""
        return len(self.fib_adr)

    def to_backend(self, convert: Any) -> MetabolicIndex:
        """A copy with the arrays converted (e.g. to torch tensors on a device)."""
        conv = {
            f.name: convert(getattr(self, f.name))
            for f in fields(self)
            if f.name
            in ("actuator_ids", "act_adr", "fib_adr", "perm", "native", "elastic")
        }
        params = MuscleParameters(
            **{
                f.name: convert(getattr(self.params, f.name))
                for f in fields(self.params)
            }
        )
        return replace(
            self,
            nat={k: convert(v) for k, v in self.nat.items()},
            el={k: convert(v) for k, v in self.el.items()},
            params=params,
            **conv,
        )

    def to_torch(self, device: Any) -> MetabolicIndex:
        """A copy with torch arrays on *device* (float32, bool and int64)."""
        import torch  # noqa: PLC0415

        def convert(a: Any) -> Any:
            a = np.asarray(a)
            dtype = {"f": torch.float32, "b": torch.bool}.get(a.dtype.kind, torch.int64)
            return torch.as_tensor(a, dtype=dtype, device=device)

        return self.to_backend(convert)


def _is_torch(xp: Any) -> bool:
    return getattr(xp, "__name__", "") == "torch"


def _curve(xp: Any, curves: Any, name: str, x: Any) -> Any:
    if _is_torch(xp):
        return curves.curve_torch(name, x)[0]
    return curves.curve(name, x)[0]


def _curve_d(xp: Any, curves: Any, name: str, x: Any) -> tuple[Any, Any]:
    if _is_torch(xp):
        return curves.curve_torch(name, x)
    return curves.curve(name, x)


def _gain_length(xp: Any, L: Any, lmin: Any, lmax: Any) -> Any:
    """MuJoCo's active force-length curve (``mju_muscleGainLength``)."""
    a, b = 0.5 * (lmin + 1), 0.5 * (1 + lmax)
    x1 = (L - lmin) / xp.clip(a - lmin, _MINVAL, None)
    x2 = (1 - L) / xp.clip(1 - a, _MINVAL, None)
    x3 = (L - 1) / xp.clip(b - 1, _MINVAL, None)
    x4 = (lmax - L) / xp.clip(lmax - b, _MINVAL, None)
    out = xp.where(
        L <= a,
        0.5 * x1 * x1,
        xp.where(
            L <= 1,
            1 - 0.5 * x2 * x2,
            xp.where(L <= b, 1 - 0.5 * x3 * x3, 0.5 * x4 * x4),
        ),
    )
    return xp.where((L < lmin) | (L > lmax), 0.0 * L, out)


def _native(
    xp: Any, c: dict[str, Any], length: Any, velocity: Any, act: Any
) -> tuple[Any, ...]:
    """Fiber length, velocity, active and passive force and ``f_L`` of native muscles."""
    L0 = c["l_opt"]
    Ln = c["range0"] + (length - c["lr0"]) / xp.clip(L0, _MINVAL, None)
    Vn = velocity / xp.clip(L0 * c["vmax"], _MINVAL, None)
    fl = _gain_length(xp, Ln, c["lmin"], c["lmax"])
    y = c["fvmax"] - 1
    fv = xp.where(
        Vn <= -1,
        0.0 * Vn,
        xp.where(
            Vn <= 0,
            (Vn + 1) ** 2,
            xp.where(
                Vn <= y,
                c["fvmax"] - (y - Vn) ** 2 / xp.clip(y, _MINVAL, None),
                c["fvmax"] + 0.0 * Vn,
            ),
        ),
    )
    L0b = (c["l_opt"] * (c["range1"] - c["range0"])) / xp.clip(
        c["b_range1"] - c["b_range0"], _MINVAL, None
    )
    Lnb = c["b_range0"] + (length - c["lr0"]) / xp.clip(L0b, _MINVAL, None)
    bb = 0.5 * (1 + c["b_lmax"])
    xb = (Lnb - 1) / xp.clip(bb - 1, _MINVAL, None)
    fp = xp.where(
        Lnb <= 1,
        0.0 * Lnb,
        xp.where(
            Lnb <= bb, 0.5 * xb * xb, 0.5 + (Lnb - bb) / xp.clip(bb - 1, _MINVAL, None)
        ),
    )
    return (
        length - c["l_tendon"],
        velocity,
        c["f0"] * fl * fv * act,
        c["b_f0"] * c["b_fpmax"] * fp,
        fl,
    )


def _fiber_velocity(xp: Any, curves: Any, gain: Any, target: Any, beta: Any) -> Any:
    """Normalized fiber velocity solving ``gain f_V(v) + beta v = target`` (increasing in ``v``):
    bracket doubling and bisection select the root, Newton steps from there refine it and carry
    its implicit derivative."""
    lo, hi = -1.0 + 0.0 * target, 1.0 + 0.0 * target
    if _is_torch(xp):
        lo, hi = lo.detach(), hi.detach()

    def g(v: Any) -> Any:
        return gain * _curve(xp, curves, "force_velocity", v) + beta * v - target

    def sel(cond: Any, a: Any, b: Any) -> Any:
        out = xp.where(cond, a, b)
        return out.detach() if _is_torch(xp) else out

    for _ in range(_BRACKET_DOUBLINGS):
        lo = sel(g(lo) > 0, 2.0 * lo, lo)
        hi = sel(g(hi) < 0, 2.0 * hi, hi)
    lo0, hi0 = lo, hi
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        neg = g(mid) < 0
        lo, hi = sel(neg, mid, lo), sel(neg, hi, mid)
    v = 0.5 * (lo + hi)
    for _ in range(_NEWTON):
        fv, dfv = _curve_d(xp, curves, "force_velocity", v)
        r = gain * fv + beta * v - target
        dr = gain * dfv + beta
        v = xp.clip(
            v - r / xp.where(xp.abs(dr) > 1e-12, dr, 1e-12 + 0.0 * dr), lo0, hi0
        )
    return v


def _elastic(
    xp: Any, c: dict[str, Any], curves: Any, lmt: Any, vmt: Any, act: Any, fib: Any
) -> tuple[Any, ...]:
    """:func:`~myosuite.physics.elastic_muscle.fiber_state` of the elastic muscles on arrays."""
    along = (lmt - c["l_ts"]) / c["l_opt"]
    lm_rigid = xp.maximum(xp.sqrt(along * along + c["s0"] ** 2), c["lm_min"])
    rigid = c["rigid"]
    if fib is None or fib.shape[-1] == 0:
        lm = lm_rigid
    else:
        lm = xp.where(rigid, lm_rigid, xp.maximum(fib[..., c["fib_src"]], c["lm_min"]))
    s = c["s0"] / lm
    cos = xp.sqrt(xp.clip(1.0 - s * s, 0.0, None))
    v_rigid = vmt * cos / (c["l_opt"] * c["v_max"])
    lt = (lmt - lm * cos * c["l_opt"]) / c["l_ts"]
    target = _curve(xp, curves, "tendon", lt) / xp.clip(cos, 1e-6, None) - _curve(
        xp, curves, "passive_force_length", lm
    )
    fl = _curve(xp, curves, "active_force_length", lm)
    v_eq = _fiber_velocity(xp, curves, act * fl, target, c["beta"])
    v_eq = xp.where((lm <= c["lm_min"]) & (v_eq < 0), 0.0 * v_eq, v_eq)
    v = xp.where(rigid, v_rigid, v_eq)
    fv = _curve(xp, curves, "force_velocity", v)
    fp = _curve(xp, curves, "passive_force_length", lm)
    return (
        lm * c["l_opt"],
        v * c["v_max"] * c["l_opt"],
        c["f_max"] * act * fl * fv,
        c["f_max"] * (fp + c["beta"] * v),
        fl,
    )


def muscle_state(
    xp: Any,
    index: MetabolicIndex,
    length: Any,
    velocity: Any,
    activation: Any,
    excitation: Any,
    fiber_length: Any = None,
) -> MuscleState:
    """The metabolic models' muscle state of batched muscle inputs.

    Args:
        xp: Array module (numpy or torch).
        index: The model's :class:`MetabolicIndex` (arrays of *xp*'s backend).
        length: Muscle-tendon (actuator) lengths in m, ``(..., M)`` in index order.
        velocity: Their rates in m/s.
        activation: Activations.
        excitation: Excitations (``ctrl``); clipped to ``[0, 1]``.
        fiber_length: Normalized fiber lengths of the compliant elastic muscles,
            ``(..., n_compliant)`` (``act`` at :attr:`MetabolicIndex.fib_adr`).

    Returns:
        The state, fields ``(..., M)``.
    """
    nat, el = index.native, index.elastic
    parts = [
        _native(
            xp, index.nat, length[..., nat], velocity[..., nat], activation[..., nat]
        )
    ]
    if len(index.el):
        parts.append(
            _elastic(
                xp,
                index.el,
                index.curves,
                length[..., el],
                velocity[..., el],
                activation[..., el],
                fiber_length,
            )  # fmt: skip
        )

    def merge(i: int) -> Any:
        if len(parts) == 1:
            return parts[0][i]
        return xp.concatenate([p[i] for p in parts], -1)[..., index.perm]

    return MuscleState(
        excitation=xp.clip(excitation, 0.0, 1.0),
        activation=activation,
        fiber_length=merge(0),
        fiber_velocity=merge(1),
        active_fiber_force=merge(2),
        passive_fiber_force=merge(3),
        active_force_length=merge(4),
    )


def metabolic_power(xp: Any, index: MetabolicIndex, state: MuscleState) -> Any:
    """Umberger (2010) muscle metabolic power over body mass, W/kg, ``(...)``."""
    del xp
    return umberger2010(state, index.params).total_w.sum(-1) / index.body_mass


def metabolic_power_from_data(
    xp: Any,
    index: MetabolicIndex,
    actuator_length: Any,
    actuator_velocity: Any,
    act: Any,
    ctrl: Any,
) -> Any:
    """:func:`metabolic_power` of simulator arrays (``MjData`` or MuJoCo Warp fields, batched).

    Args:
        xp: Array module.
        index: The model's index.
        actuator_length: ``(..., nu)``.
        actuator_velocity: ``(..., nu)``.
        act: ``(..., na)``.
        ctrl: ``(..., nu)``.

    Returns:
        W/kg, ``(...)``.
    """
    ids = index.actuator_ids
    state = muscle_state(
        xp, index, actuator_length[..., ids], actuator_velocity[..., ids], act[..., index.act_adr],
        ctrl[..., ids], act[..., index.fib_adr],
    )  # fmt: skip
    return metabolic_power(xp, index, state)


__all__ = [
    "MetabolicIndex",
    "metabolic_power",
    "metabolic_power_from_data",
    "muscle_state",
]
