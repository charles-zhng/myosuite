# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Elastic-tendon Hill-type muscle as a zero-DoF MuJoCo user actuator.

The muscle is a ``general`` actuator on a tendon with ``dyntype``, ``gaintype`` and
``biastype`` all ``"user"`` and ``actdim=2``. Its activation block holds
``[normalized fiber length, activation]``: MuJoCo multiplies the gain by the *last*
element, so the activation sits there.

The muscle is OpenSim's damped ``Millard2012EquilibriumMuscle`` (Millard et al. 2013,
J Biomech Eng 135(2):021005): fiber force ``F_max (a f_L f_V + f_P + beta v)`` along a
constant-thickness pennated fiber in series with an elastic tendon. The four curves are
Millard's quintic Bezier splines, built from the same shape parameters by the same
construction as opensim-core 4.5.2 (``SmoothSegmentedFunctionFactory.cpp``,
``SegmentedQuinticBezierToolkit::calcQuinticBezierCornerControlPoints``) and extrapolated
linearly outside their domain as ``SmoothSegmentedFunction`` does. As in OpenSim the fiber
is bounded below only (``max(min_norm_active_fiber_length, pennation limit)``); above, the
passive curve keeps growing linearly. Activation dynamics are MuJoCo's native
``mju_muscleDynamics``, so the rigid-tendon branch keeps native activation behaviour.

MuJoCo integrates user activation states with explicit Euler. The fiber-length ODE behind
a compliant tendon is stiff, so ``act_dyn`` advances it with ``substeps`` backward-Euler
substeps (each solved by Newton) and returns the effective rate ``(l_new - l) / dt``.

Parameters travel with the model: :func:`convert_spec_muscles` writes them into the
actuator's ``dynprm`` / ``gainprm`` / ``biasprm`` (layouts :data:`DYNPRM_LAYOUT`,
:data:`GAINPRM_LAYOUT`, :data:`BIASPRM_LAYOUT`), tagged by
``dynprm[9] == ELASTIC_MUSCLE_TAG``. The CPU callbacks and the Warp kernels both read them
from there, so per-world parameter randomisation works. The optional passive-fiber and
tendon curve parameters are not stored: they take OpenSim's computed defaults
(:data:`FPL_STIFFNESS_AT_LOW_FORCE` etc.), which every Rajagopal 2016 muscle uses.

The CPU path evaluates the curves from cubic Hermite tables of the exact Bezier curves
(:class:`CurveTables`, built once per parameter set; worst error below ``1e-9``); the Warp
kernels evaluate the Bezier curves directly. :meth:`CurveTables.curve_torch` evaluates
the same tables on torch tensors (strength calibration).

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
  user actuators while any plain Python ``mjcb_act_*`` is installed fails with
  ``engine error: Python exception raised``. The installed engine sits behind C-level
  gates that keep such models away from the Python callbacks (:class:`_Gates`).
"""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import weakref
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    import torch

# Optional passive-fiber / tendon curve parameters as OpenSim computes them when the
# .osim leaves them empty (FiberForceLengthCurve.cpp and TendonForceLengthCurve.cpp,
# ensureCurveUpToDate, opensim-core 4.5.2).
FPL_STIFFNESS_AT_LOW_FORCE = 0.2
FPL_STIFFNESS_NUMERATOR = 2.0
"""``stiffness_at_one_norm_force = 2 / (strain_at_one - strain_at_zero)``."""
FPL_CURVINESS = 0.75
TFL_STIFFNESS_NUMERATOR = 1.375
"""``stiffness_at_one_norm_force = 1.375 / strain_at_one_norm_force``."""
TFL_NORM_FORCE_AT_TOE_END = 2.0 / 3.0
TFL_CURVINESS = 0.5
# ActiveForceLengthCurve::createSimTKFunction passes plateau x2 = 1 and curviness 1.
AFL_CURVINESS = 1.0
# Newton iterations per backward-Euler substep of the fiber-length ODE.
NEWTON_ITERS = 4
# Hermite nodes per curve of the CPU tables.
TABLE_NODES = 4097

ELASTIC_MUSCLE_TAG = 20120.0
"""``dynprm[9]`` of an elastic muscle (Millard 2012 curves, parameter layout 2)."""
DYNPRM_LAYOUT = (
    "tau_act",
    "tau_deact",
    "tau_smooth",
    "substeps",
    "afl_min_length",
    "afl_transition_length",
    "afl_max_length",
    "afl_shallow_slope",
    "afl_min_value",
)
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
BIASPRM_LAYOUT = (
    "passive_fiber_strain_at_zero",
    "fv_concentric_slope_at_vmax",
    "fv_concentric_slope_near_vmax",
    "fv_isometric_slope",
    "fv_eccentric_slope_at_vmax",
    "fv_eccentric_slope_near_vmax",
    "fv_max_eccentric_multiplier",
    "fv_concentric_curviness",
    "fv_eccentric_curviness",
)
_TAG_SLOT = 9

_MJ_MINVAL = 1e-15


@dataclass(frozen=True)
class ElasticMuscleParams:
    """Per-muscle parameters (each field is a float array of shape ``(n,)``).

    Curve parameters carry the names of OpenSim's curve properties
    (``ActiveForceLengthCurve``, ``FiberForceLengthCurve``, ``TendonForceLengthCurve``,
    ``ForceVelocityCurve``).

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
        tendon_strain: Tendon ``strain_at_one_norm_force``.
        passive_fiber_strain: Passive fiber ``strain_at_one_norm_force``.
        tau_smooth: Width of MuJoCo's smooth activation/deactivation switch (0 = hard).
        afl_min_length: ``min_norm_active_fiber_length``; also the fiber's lower bound.
        afl_transition_length: ``transition_norm_fiber_length``.
        afl_max_length: ``max_norm_active_fiber_length``.
        afl_shallow_slope: ``shallow_ascending_slope``.
        afl_min_value: ``minimum_value`` of the active force-length curve.
        passive_fiber_strain_at_zero: Passive fiber ``strain_at_zero_force``.
        fv_concentric_slope_at_vmax: ``concentric_slope_at_vmax``.
        fv_concentric_slope_near_vmax: ``concentric_slope_near_vmax``.
        fv_isometric_slope: ``isometric_slope``.
        fv_eccentric_slope_at_vmax: ``eccentric_slope_at_vmax``.
        fv_eccentric_slope_near_vmax: ``eccentric_slope_near_vmax``.
        fv_max_eccentric_multiplier: ``max_eccentric_velocity_force_multiplier``.
        fv_concentric_curviness: ``concentric_curviness``.
        fv_eccentric_curviness: ``eccentric_curviness``.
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
    afl_min_length: np.ndarray
    afl_transition_length: np.ndarray
    afl_max_length: np.ndarray
    afl_shallow_slope: np.ndarray
    afl_min_value: np.ndarray
    passive_fiber_strain_at_zero: np.ndarray
    fv_concentric_slope_at_vmax: np.ndarray
    fv_concentric_slope_near_vmax: np.ndarray
    fv_isometric_slope: np.ndarray
    fv_eccentric_slope_at_vmax: np.ndarray
    fv_eccentric_slope_near_vmax: np.ndarray
    fv_max_eccentric_multiplier: np.ndarray
    fv_concentric_curviness: np.ndarray
    fv_eccentric_curviness: np.ndarray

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
        **kw: float | np.ndarray,
    ) -> ElasticMuscleParams:
        """Builds params with OpenSim/MuJoCo defaults for everything but the geometry.

        Defaults are those of OpenSim 4.5.2's ``Millard2012EquilibriumMuscle`` and curve
        classes (``max_pennation_rad = acos(0.1)``, fiber damping 0.1, the
        ``ActiveForceLengthCurve`` / ``ForceVelocityCurve`` constructProperties values,
        passive strain 0.7, tendon strain 0.049), with MuJoCo's activation constants and
        8 substeps. Any field can be given as a keyword.
        """
        values: dict[str, float | np.ndarray] = {
            "v_max": 10.0,
            "tau_act": 0.01,
            "tau_deact": 0.04,
            "fiber_damping": 0.1,
            "rigid_tendon_ratio_cutoff": 1.0,
            "max_pennation_rad": float(np.arccos(0.1)),
            "substeps": 8,
            "tendon_strain": 0.049,
            "passive_fiber_strain": 0.7,
            "tau_smooth": 0.0,
            # ActiveForceLengthCurve::constructProperties.
            "afl_min_length": 0.47 - 0.0259,
            "afl_transition_length": 0.73,
            "afl_max_length": 1.8123,
            "afl_shallow_slope": 0.8616,
            "afl_min_value": 0.1,
            "passive_fiber_strain_at_zero": 0.0,
            # ForceVelocityCurve::constructProperties.
            "fv_concentric_slope_at_vmax": 0.0,
            "fv_concentric_slope_near_vmax": 0.25,
            "fv_isometric_slope": 5.0,
            "fv_eccentric_slope_at_vmax": 0.0,
            "fv_eccentric_slope_near_vmax": 0.15,
            "fv_max_eccentric_multiplier": 1.4,
            "fv_concentric_curviness": 0.6,
            "fv_eccentric_curviness": 0.9,
        }
        unknown = set(kw) - set(values)
        if unknown:
            raise TypeError(f"unknown parameters {sorted(unknown)}")
        values.update(kw)
        return cls(f_max=f_max, l_opt=l_opt, l_ts=l_ts, alpha_0=alpha_0, **values)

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
        """Lower bound of the normalized fiber length.

        ``max(min_norm_active_fiber_length, sin(alpha_0) / sin(max_pennation))``, as
        ``Millard2012EquilibriumMuscle::buildMuscle`` sets ``m_minimumFiberLength``.
        """
        return np.maximum(
            self.afl_min_length, self.sin_alpha_0 / np.sin(self.max_pennation_rad)
        )

    @cached_property
    def compliant(self) -> ElasticMuscleParams:
        """The params of the muscles with a compliant tendon (not :attr:`rigid`)."""
        return self.select(~self.rigid)

    @cached_property
    def curves(self) -> CurveTables:
        """Hermite tables of the four Millard curves of every muscle."""
        return CurveTables(self)

    def prm_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns ``(dynprm, gainprm, biasprm)`` rows of shape ``(n, 10)``."""
        n = len(self)
        dyn = np.zeros((n, 10))
        for k, name in enumerate(DYNPRM_LAYOUT):
            dyn[:, k] = getattr(self, name)
        dyn[:, _TAG_SLOT] = ELASTIC_MUSCLE_TAG
        gain = np.stack([getattr(self, name) for name in GAINPRM_LAYOUT], axis=1)
        bias = np.zeros((n, 10))
        for k, name in enumerate(BIASPRM_LAYOUT):
            bias[:, k] = getattr(self, name)
        return dyn, gain, bias

    @classmethod
    def from_prm(
        cls, dynprm: np.ndarray, gainprm: np.ndarray, biasprm: np.ndarray
    ) -> ElasticMuscleParams:
        """Inverse of :meth:`prm_arrays`."""
        values = {name: dynprm[:, k] for k, name in enumerate(DYNPRM_LAYOUT)}
        values.update({name: gainprm[:, k] for k, name in enumerate(GAINPRM_LAYOUT)})
        values.update({name: biasprm[:, k] for k, name in enumerate(BIASPRM_LAYOUT)})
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
            np.asarray(model.actuator_biasprm)[ids],
        )


# ---------------------------------------------------------------- Millard 2012 curves

CURVES = ("active_force_length", "passive_force_length", "force_velocity", "tendon")
"""Curve order of :func:`millard_curves` and :class:`CurveTables`."""


def _scale_curviness(c: np.ndarray | float) -> np.ndarray:
    """``SmoothSegmentedFunctionFactory::scaleCurviness``."""
    return 0.1 + 0.8 * np.asarray(c, dtype=np.float64)


def corner_control_points(
    x0: np.ndarray,
    y0: np.ndarray,
    dydx0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    dydx1: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``SegmentedQuinticBezierToolkit::calcQuinticBezierCornerControlPoints``, vectorised.

    The segment runs from ``(x0, y0)`` to ``(x1, y1)`` with the given end slopes; its
    four inner control points sit a fraction ``c`` of the way to the intersection of
    the two end tangents.

    Returns:
        ``(xs, ys)`` of shape ``(..., 6)``.
    """
    x0, y0, dydx0, x1, y1, dydx1, c = np.broadcast_arrays(
        *(np.asarray(a, dtype=np.float64) for a in (x0, y0, dydx0, x1, y1, dydx1, c))
    )
    diff = dydx0 - dydx1
    parallel = np.abs(diff) <= np.sqrt(np.finfo(np.float64).eps)
    xc = np.where(
        parallel,
        0.5 * (x0 + x1),
        (y1 - y0 - x1 * dydx1 + x0 * dydx0) / np.where(parallel, 1.0, diff),
    )
    yc = (xc - x1) * dydx1 + y1
    x0m, y0m = x0 + c * (xc - x0), y0 + c * (yc - y0)
    x1m, y1m = x1 + c * (xc - x1), y1 + c * (yc - y1)
    xs = np.stack([x0, x0m, x0m, x1m, x1m, x1], axis=-1)
    ys = np.stack([y0, y0m, y0m, y1m, y1m, y1], axis=-1)
    return xs, ys


@dataclass(frozen=True)
class BezierCurve:
    """A Millard curve of ``n`` muscles: quintic Bezier segments plus linear extrapolation.

    Attributes:
        cx: Control-point x, ``(n, segments, 6)``.
        cy: Control-point y, ``(n, segments, 6)``.
        x_lo: Start of the Bezier domain, ``(n,)``.
        x_hi: End of the Bezier domain.
        y_lo: Value at ``x_lo``.
        y_hi: Value at ``x_hi``.
        dydx_lo: Slope of the extrapolation below ``x_lo``.
        dydx_hi: Slope of the extrapolation above ``x_hi``.
    """

    cx: np.ndarray
    cy: np.ndarray
    x_lo: np.ndarray
    x_hi: np.ndarray
    y_lo: np.ndarray
    y_hi: np.ndarray
    dydx_lo: np.ndarray
    dydx_hi: np.ndarray

    @classmethod
    def from_segments(
        cls,
        segments: Sequence[tuple[np.ndarray, ...]],
        y_lo: np.ndarray,
        y_hi: np.ndarray,
        dydx_lo: np.ndarray,
        dydx_hi: np.ndarray,
    ) -> BezierCurve:
        """Builds the curve from ``(x0, y0, dydx0, x1, y1, dydx1, c)`` corner segments."""
        pts = [corner_control_points(*s) for s in segments]
        cx = np.stack([p[0] for p in pts], axis=-2)
        cy = np.stack([p[1] for p in pts], axis=-2)
        n = cx.shape[0]

        def vec(a: np.ndarray) -> np.ndarray:
            return np.broadcast_to(np.asarray(a, dtype=np.float64), (n,)).copy()

        return cls(
            cx=cx,
            cy=cy,
            x_lo=cx[:, 0, 0].copy(),
            x_hi=cx[:, -1, 5].copy(),
            y_lo=vec(y_lo),
            y_hi=vec(y_hi),
            dydx_lo=vec(dydx_lo),
            dydx_hi=vec(dydx_hi),
        )

    def evaluate(
        self, x: np.ndarray, tol: float = 1e-15, max_iter: int = 100
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact value and slope at ``x`` (shape ``(..., n)``).

        Inside the domain, solves ``x(u) = x`` on the segment that holds ``x`` by
        safeguarded Newton (``x(u)`` is monotone for corner segments), as
        ``SegmentedQuinticBezierToolkit::calcU`` does, then returns ``y(u)`` and
        ``y'(u) / x'(u)``.
        """
        n = self.cx.shape[0]
        x = np.asarray(x, dtype=np.float64)
        shape = np.broadcast_shapes(x.shape, (n,))
        x = np.broadcast_to(x, shape)
        mi = np.broadcast_to(np.arange(n), shape)
        starts = self.cx[:, 1:, 0]
        seg = np.sum(x[..., None] >= starts[mi], axis=-1)
        px, py = self.cx[mi, seg], self.cy[mi, seg]
        lo, hi = np.zeros(shape), np.ones(shape)
        span = px[..., 5] - px[..., 0]
        u = np.clip((x - px[..., 0]) / np.where(span > 0, span, 1.0), 0.0, 1.0)
        for _ in range(max_iter):
            f = bezier(u, px) - x
            if np.all(np.abs(f) <= tol * np.maximum(1.0, np.abs(x))):
                break
            df = bezier_deriv(u, px)
            hi = np.where(f > 0, u, hi)
            lo = np.where(f > 0, lo, u)
            newton = u - f / np.where(df > 0, df, 1.0)
            ok = (df > 0) & (newton > lo) & (newton < hi)
            u = np.where(ok, newton, 0.5 * (lo + hi))
        y = bezier(u, py)
        dydx = bezier_deriv(u, py) / bezier_deriv(u, px)
        x_lo, x_hi = self.x_lo[mi], self.x_hi[mi]
        below, above = x < x_lo, x > x_hi
        y = np.where(below, self.y_lo[mi] + self.dydx_lo[mi] * (x - x_lo), y)
        y = np.where(above, self.y_hi[mi] + self.dydx_hi[mi] * (x - x_hi), y)
        dydx = np.where(
            below, self.dydx_lo[mi], np.where(above, self.dydx_hi[mi], dydx)
        )
        return y, dydx


_BINOM5 = np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0])
_BINOM4 = np.array([1.0, 4.0, 6.0, 4.0, 1.0])


def bezier(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quintic Bezier ``sum_k C(5,k) u^k (1-u)^(5-k) p_k``; ``p`` has shape ``(..., 6)``."""
    u = np.asarray(u)[..., None]
    k = np.arange(6)
    return np.sum(_BINOM5 * u**k * (1.0 - u) ** (5 - k) * p, axis=-1)


def bezier_deriv(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``d/du`` of :func:`bezier`."""
    u = np.asarray(u)[..., None]
    k = np.arange(5)
    dp = np.diff(p, axis=-1)
    return 5.0 * np.sum(_BINOM4 * u**k * (1.0 - u) ** (4 - k) * dp, axis=-1)


def active_force_length_segments(
    p: ElasticMuscleParams,
) -> list[tuple[np.ndarray, ...]]:
    """``createFiberActiveForceLengthCurve(x0, x1, 1, x3, ylow, dydx, 1)``: 5 segments."""
    x0, x1, x3 = p.afl_min_length, p.afl_transition_length, p.afl_max_length
    ylow, dydx = p.afl_min_value, p.afl_shallow_slope
    c = _scale_curviness(AFL_CURVINESS)
    x2 = 1.0
    x_delta = 0.05 * x2
    xs = x2 - x_delta
    y0, dydx0 = 0.0, 0.0
    y1 = 1.0 - dydx * (xs - x1)
    dydx01 = 1.25 * (y1 - y0) / (x1 - x0)
    x01 = x0 + 0.5 * (x1 - x0)
    y01 = y0 + 0.5 * (y1 - y0)
    x1s = x1 + 0.5 * (xs - x1)
    y1s = y1 + 0.5 * (1.0 - y1)
    y2, dydx2, y3, dydx3 = 1.0, 0.0, 0.0, 0.0
    x23 = (x2 + x_delta) + 0.5 * (x3 - (x2 + x_delta))
    y23 = y2 + 0.5 * (y3 - y2)
    dydx23 = (y3 - y2) / ((x3 - x_delta) - (x2 + x_delta))
    return [
        (x0, ylow, dydx0, x01, y01, dydx01, c),
        (x01, y01, dydx01, x1s, y1s, dydx, c),
        (x1s, y1s, dydx, x2, y2, dydx2, c),
        (x2, y2, dydx2, x23, y23, dydx23, c),
        (x23, y23, dydx23, x3, ylow, dydx3, c),
    ]


def passive_force_length_segments(
    p: ElasticMuscleParams,
) -> list[tuple[np.ndarray, ...]]:
    """``createFiberForceLengthCurve`` with OpenSim's default optional parameters."""
    e_zero, e_iso = p.passive_fiber_strain_at_zero, p.passive_fiber_strain
    k_iso = FPL_STIFFNESS_NUMERATOR / (e_iso - e_zero)
    k_low = FPL_STIFFNESS_AT_LOW_FORCE
    c = _scale_curviness(FPL_CURVINESS)
    x_zero, x_iso = 1.0 + e_zero, 1.0 + e_iso
    delta = np.minimum(0.1 / k_iso, 0.1 * (x_iso - x_zero))
    x_low = x_zero + delta
    x_foot = x_zero + 0.5 * (x_low - x_zero)
    y_low = k_low * (x_low - x_foot)
    return [
        (x_zero, 0.0, 0.0, x_low, y_low, k_low, c),
        (x_low, y_low, k_low, x_iso, 1.0, k_iso, c),
    ]


def tendon_force_length_segments(
    p: ElasticMuscleParams,
) -> list[tuple[np.ndarray, ...]]:
    """``createTendonForceLengthCurve`` with OpenSim's default optional parameters."""
    e_iso = p.tendon_strain
    k_iso = TFL_STIFFNESS_NUMERATOR / e_iso
    y_toe = TFL_NORM_FORCE_AT_TOE_END
    c = _scale_curviness(TFL_CURVINESS)
    x_iso = 1.0 + e_iso
    x_toe = (y_toe - 1.0) / k_iso + x_iso
    x_foot = 1.0 + (x_toe - 1.0) / 10.0
    y_toe_mid = 0.5 * y_toe
    x_toe_mid = (y_toe_mid - 1.0) / k_iso + x_iso
    dydx_toe_mid = y_toe_mid / (x_toe_mid - x_foot)
    x_toe_ctrl = x_foot + 0.5 * (x_toe_mid - x_foot)
    y_toe_ctrl = dydx_toe_mid * (x_toe_ctrl - x_foot)
    return [
        (1.0, 0.0, 0.0, x_toe_ctrl, y_toe_ctrl, dydx_toe_mid, c),
        (x_toe_ctrl, y_toe_ctrl, dydx_toe_mid, x_toe, y_toe, k_iso, c),
    ]


def force_velocity_segments(p: ElasticMuscleParams) -> list[tuple[np.ndarray, ...]]:
    """``createFiberForceVelocityCurve``: 4 segments over ``v in [-1, 1]``."""
    fmax_e = p.fv_max_eccentric_multiplier
    dydx_c, dydx_near_c = p.fv_concentric_slope_at_vmax, p.fv_concentric_slope_near_vmax
    dydx_iso = p.fv_isometric_slope
    dydx_e, dydx_near_e = p.fv_eccentric_slope_at_vmax, p.fv_eccentric_slope_near_vmax
    c_c = _scale_curviness(p.fv_concentric_curviness)
    c_e = _scale_curviness(p.fv_eccentric_curviness)
    x_c, y_c, x_near_c = -1.0, 0.0, -0.9
    y_near_c = (
        y_c + 0.5 * dydx_near_c * (x_near_c - x_c) + 0.5 * dydx_c * (x_near_c - x_c)
    )
    x_e, y_e, x_near_e = 1.0, fmax_e, 0.9
    y_near_e = (
        y_e + 0.5 * dydx_near_e * (x_near_e - x_e) + 0.5 * dydx_e * (x_near_e - x_e)
    )
    return [
        (x_c, y_c, dydx_c, x_near_c, y_near_c, dydx_near_c, c_c),
        (x_near_c, y_near_c, dydx_near_c, 0.0, 1.0, dydx_iso, c_c),
        (0.0, 1.0, dydx_iso, x_near_e, y_near_e, dydx_near_e, c_e),
        (x_near_e, y_near_e, dydx_near_e, x_e, y_e, dydx_e, c_e),
    ]


def millard_curves(p: ElasticMuscleParams) -> dict[str, BezierCurve]:
    """The exact Millard curves of every muscle, keyed by :data:`CURVES`.

    Extrapolation follows the ``SmoothSegmentedFunction`` each factory function builds:
    active force-length constant at ``minimum_value`` outside its domain, passive and
    tendon curves zero below and linear (with the stiffness at one normalized force)
    above, force-velocity linear with the slopes at ``v = -1`` and ``v = 1``.
    """
    n = len(p)
    zero, one = np.zeros(n), np.ones(n)
    k_fpl = FPL_STIFFNESS_NUMERATOR / (
        p.passive_fiber_strain - p.passive_fiber_strain_at_zero
    )
    return {
        "active_force_length": BezierCurve.from_segments(
            active_force_length_segments(p),
            p.afl_min_value,
            p.afl_min_value,
            zero,
            zero,
        ),
        "passive_force_length": BezierCurve.from_segments(
            passive_force_length_segments(p), zero, one, zero, k_fpl
        ),
        "force_velocity": BezierCurve.from_segments(
            force_velocity_segments(p),
            zero,
            p.fv_max_eccentric_multiplier,
            p.fv_concentric_slope_at_vmax,
            p.fv_eccentric_slope_at_vmax,
        ),
        "tendon": BezierCurve.from_segments(
            tendon_force_length_segments(p),
            zero,
            np.full(n, TFL_NORM_FORCE_AT_TOE_END),
            zero,
            TFL_STIFFNESS_NUMERATOR / p.tendon_strain,
        ),
    }


CURVE_FIELDS = (
    "afl_min_length",
    "afl_transition_length",
    "afl_max_length",
    "afl_shallow_slope",
    "afl_min_value",
    "passive_fiber_strain_at_zero",
    "passive_fiber_strain",
    "tendon_strain",
    "fv_concentric_slope_at_vmax",
    "fv_concentric_slope_near_vmax",
    "fv_isometric_slope",
    "fv_eccentric_slope_at_vmax",
    "fv_eccentric_slope_near_vmax",
    "fv_max_eccentric_multiplier",
    "fv_concentric_curviness",
    "fv_eccentric_curviness",
)
"""The parameters that shape the four curves."""

_TABLE_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _hermite_coefficients(
    curves: dict[str, BezierCurve], k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell cubic coefficients of the tables of ``curves`` (rows curve-major).

    Returns:
        ``(coef, x_lo, h)``: ``coef`` of shape ``(rows, k + 1, 4)`` with a linear cell on
        each side for the extrapolation, and each row's first node and node spacing.
    """
    rows = [curves[name] for name in CURVES]
    n = rows[0].x_lo.size
    x_lo = np.concatenate([c.x_lo for c in rows])
    x_hi = np.concatenate([c.x_hi for c in rows])
    h = (x_hi - x_lo) / (k - 1)
    grid = x_lo[:, None] + h[:, None] * np.arange(k)
    ys, ds = [], []
    for i, c in enumerate(rows):
        y, d = c.evaluate(grid[i * n : (i + 1) * n].T)
        ys.append(y.T)
        ds.append(d.T)
    y, d = np.concatenate(ys), np.concatenate(ds) * h[:, None]
    coef = np.zeros((x_lo.size, k + 1, 4))
    coef[:, 1:k, 0] = y[:, :-1]
    coef[:, 1:k, 1] = d[:, :-1]
    coef[:, 1:k, 2] = 3.0 * (y[:, 1:] - y[:, :-1]) - 2.0 * d[:, :-1] - d[:, 1:]
    coef[:, 1:k, 3] = 2.0 * (y[:, :-1] - y[:, 1:]) + d[:, :-1] + d[:, 1:]
    coef[:, 0, 0] = np.concatenate([c.y_lo for c in rows])
    coef[:, 0, 1] = np.concatenate([c.dydx_lo for c in rows]) * h
    coef[:, k, 0] = np.concatenate([c.y_hi for c in rows])
    coef[:, k, 1] = np.concatenate([c.dydx_hi for c in rows]) * h
    return coef, x_lo, h


class CurveTables:
    """Cubic Hermite tables of the four curves of ``n`` muscles, evaluated in one pass.

    Each distinct set of curve parameters (:data:`CURVE_FIELDS`) is sampled once, at
    :data:`TABLE_NODES` uniform nodes of each curve's Bezier domain, with the exact value
    and slope (:meth:`BezierCurve.evaluate`); tables are cached per parameter set for the
    process. One extra linear cell on each side reproduces the curve's extrapolation, so
    evaluation is a single gather and a cubic for any ``x``. Rows are ordered curve-major
    (:data:`CURVES`), ``4 n`` rows in all.
    """

    def __init__(self, p: ElasticMuscleParams, nodes: int = TABLE_NODES) -> None:
        k = nodes
        shape = np.stack([getattr(p, f) for f in CURVE_FIELDS], axis=1)
        uniq, first, inverse = np.unique(
            shape, axis=0, return_index=True, return_inverse=True
        )
        key = np.int64(k).tobytes() + uniq.tobytes()
        if key not in _TABLE_CACHE:
            if len(_TABLE_CACHE) > 64:
                _TABLE_CACHE.clear()
            _TABLE_CACHE[key] = _hermite_coefficients(
                millard_curves(p.select(first)), k
            )
        coef, x_lo, h = _TABLE_CACHE[key]
        nu = uniq.shape[0]
        self.n = len(p)
        row = (np.arange(4)[:, None] * nu + inverse.reshape(-1)[None, :]).reshape(-1)
        flat = coef.reshape(-1, 4)
        # Rows a0, a1, a2, a3, 3 a3, 2 a2 of the cubic in s, contiguous per coefficient.
        self.coef = np.ascontiguousarray(
            np.stack([*flat.T, 3.0 * flat[:, 3], 2.0 * flat[:, 2]])
        )
        self.x_lo = x_lo[row]
        self.inv_h = 1.0 / h[row]
        self.base = row * (k + 1)
        self.cells = k
        self._tensors: dict[tuple[object, object], tuple[object, ...]] = {}

    def evaluate_rows(
        self, x: np.ndarray, rows: np.ndarray | slice = slice(None)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Value and slope of table rows ``rows`` at ``x`` (last axis indexes the rows)."""
        inv_h = self.inv_h[rows]
        t = (x - self.x_lo[rows]) * inv_h
        f = np.floor(t)
        j = self.base[rows] + np.minimum(np.maximum(f + 1.0, 0.0), self.cells).astype(
            np.intp
        )
        s = t - np.minimum(np.maximum(f, 0.0), self.cells - 1.0)
        a0, a1, a2, a3, a3x3, a2x2 = self.coef.take(j, axis=1)
        y = ((a3 * s + a2) * s + a1) * s + a0
        dy = ((a3x3 * s + a2x2) * s + a1) * inv_h
        return y, dy

    def curve(self, name: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Value and slope of one curve at ``x`` (shape ``(..., n)``)."""
        i = CURVES.index(name)
        return self.evaluate_rows(x, slice(i * self.n, (i + 1) * self.n))

    def curve_torch(
        self, name: str, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Torch counterpart of :meth:`curve`, on ``x``'s device and dtype.

        Same tables and arithmetic as :meth:`evaluate_rows`; the value is differentiable
        in ``x`` (autograd gives the cubic's slope). ``x`` has shape ``(..., n)``.
        """
        import torch  # noqa: PLC0415

        key = (x.device, x.dtype)
        if key not in self._tensors:
            self._tensors[key] = (
                torch.as_tensor(self.coef, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.x_lo, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.inv_h, dtype=x.dtype, device=x.device),
                torch.as_tensor(self.base, dtype=torch.long, device=x.device),
            )
        coef, x_lo, inv_h, base = self._tensors[key]
        i = CURVES.index(name)
        rows = slice(i * self.n, (i + 1) * self.n)
        inv_h = inv_h[rows]
        t = (x - x_lo[rows]) * inv_h
        f = torch.floor(t)
        j = base[rows] + (f + 1.0).clamp(0.0, float(self.cells)).long()
        s = t - f.clamp(0.0, self.cells - 1.0)
        a0, a1, a2, a3, a3x3, a2x2 = coef[:, j]
        y = ((a3 * s + a2) * s + a1) * s + a0
        dy = ((a3x3 * s + a2x2) * s + a1) * inv_h
        return y, dy

    def all(
        self, lm: np.ndarray, v: np.ndarray, lt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``f_L(lm), f_P(lm), f_V(v), f_T(lt)`` and slopes, stacked as ``(4, n)``."""
        y, dy = self.evaluate_rows(np.concatenate([lm, lm, v, lt]))
        return y.reshape(4, self.n), dy.reshape(4, self.n)


def active_force_length(lm: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Active force-length multiplier ``f_L`` at normalized fiber length ``lm``."""
    return p.curves.curve("active_force_length", lm)[0]


def passive_force_length(lm: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Passive fiber force multiplier ``f_P`` at normalized fiber length ``lm``."""
    return p.curves.curve("passive_force_length", lm)[0]


def force_velocity(v: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Force-velocity multiplier ``f_V`` (``v`` in units of ``v_max``, lengthening > 0)."""
    return p.curves.curve("force_velocity", v)[0]


def tendon_force_length(lt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Tendon force multiplier ``f_T`` at normalized tendon length ``lt``."""
    return p.curves.curve("tendon", lt)[0]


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


def max_fiber_length(lmt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Normalized fiber length at which the tendon length reaches zero (``lm cos = lmt``).

    Only a numerical guard for the fiber solver: the equilibrium fiber is never longer
    than the slack-tendon (rigid) length, which is shorter by ``l_ts``.
    """
    along = np.maximum(lmt, 0.0) / p.l_opt
    return np.sqrt(along * along + p.sin_alpha_0**2)


def normalized_tendon_length(
    lm: np.ndarray, lmt: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Tendon length over slack length, given fiber length ``lm`` and MTU length ``lmt`` [m]."""
    return (lmt - lm * cos_pennation(lm, p) * p.l_opt) / p.l_ts


def tendon_force(lm: np.ndarray, lmt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Tendon force [N] (positive in tension)."""
    return p.f_max * tendon_force_length(normalized_tendon_length(lm, lmt, p), p)


def rigid_fiber_length(lmt: np.ndarray, p: ElasticMuscleParams) -> np.ndarray:
    """Normalized fiber length of a rigid-tendon muscle, clamped at the minimum length."""
    along = (lmt - p.l_ts) / p.l_opt
    lm = np.sqrt(along * along + p.sin_alpha_0**2)
    return np.maximum(lm, p.min_fiber_length)


@dataclass(frozen=True)
class _ResidualConstants:
    """Per-step constants of :func:`_fiber_residual` (hoisted out of the Newton loop)."""

    vscale: np.ndarray
    lt_scale: np.ndarray
    s0_sq: np.ndarray
    beta_vscale: np.ndarray

    @classmethod
    def of(cls, h: np.ndarray, p: ElasticMuscleParams) -> _ResidualConstants:
        vscale = 1.0 / (h * p.v_max)
        return cls(
            vscale=vscale,
            lt_scale=p.l_opt / p.l_ts,
            s0_sq=p.sin_alpha_0**2,
            beta_vscale=p.fiber_damping * vscale,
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
    """Backward-Euler residual ``cos(alpha) * F_fiber - f_T`` and its derivative in ``lm_new``."""
    c = _ResidualConstants.of(h, p) if c is None else c
    v = (lm_new - lm_old) * c.vscale
    cos2 = np.maximum(1.0 - c.s0_sq / (lm_new * lm_new), 0.0)
    cos = np.sqrt(cos2)
    cos_safe = np.maximum(cos, 1e-6)
    lt = (lmt - lm_new * cos * p.l_opt) / p.l_ts
    y, dy = p.curves.all(lm_new, v, lt)
    fl, fp, fv, ft = y
    dfl, dfp, dfv, dft = dy
    beta = p.fiber_damping
    afl = act * fl
    fiber = afl * fv + fp + beta * v
    d_fiber = act * dfl * fv + afl * dfv * c.vscale + dfp + c.beta_vscale
    d_cos = c.s0_sq / (lm_new**3 * cos_safe)
    r = cos * fiber - ft
    dr = d_cos * fiber + cos * d_fiber + dft * c.lt_scale / cos_safe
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
    Newton iterations, kept between the minimum fiber length and the zero-tendon guard
    (:func:`max_fiber_length`).
    """
    lm = np.asarray(lm, dtype=np.float64).copy()
    lo = p.min_fiber_length
    nsub = p.substeps.astype(np.int64)
    max_sub = int(nsub.max()) if nsub.size else 0
    h = dt / nsub
    c = _ResidualConstants.of(h, p)
    uniform = bool(np.all(nsub == max_sub))
    for k in range(max_sub):
        s = (k + 1) * h
        lmt_k = lmt + s * vmt
        a_k = act + s * act_dot
        hi = np.maximum(max_fiber_length(lmt_k, p), lo)
        guess = lm
        for _ in range(NEWTON_ITERS):
            r, dr = _fiber_residual(guess, lm, lmt_k, a_k, h, p, c)
            step = r / np.where(np.abs(dr) > 1e-12, dr, 1e-12)
            guess = np.minimum(np.maximum(guess - step, lo), hi)
        lm = guess if uniform else np.where(k < nsub, guess, lm)
    return lm


def fiber_velocity(
    lm: np.ndarray, lmt: np.ndarray, act: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Normalized fiber velocity solving the force equilibrium (the continuous ODE RHS).

    Solves ``act * f_L * f_V(v) + f_P + beta * v = f_T / cos(alpha)`` for ``v``; the left
    side is strictly increasing in ``v`` for ``beta > 0``. ``d lm / dt = v_max * v``.
    A fiber at its minimum length that would shorten further is held (``v = 0``), as
    ``Millard2012EquilibriumMuscle::isFiberStateClamped`` does.
    """
    cos = np.maximum(cos_pennation(lm, p), 1e-6)
    target = tendon_force(lm, lmt, p) / p.f_max / cos - passive_force_length(lm, p)
    gain = act * active_force_length(lm, p)
    beta = p.fiber_damping

    def g(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fv, dfv = p.curves.curve("force_velocity", v)
        return gain * fv + beta * v - target, gain * dfv + beta

    lo = np.full_like(target, -1.0)
    hi = np.full_like(target, 1.0)
    for _ in range(200):
        bad = g(lo)[0] > 0
        if not bad.any():
            break
        lo = np.where(bad, 2.0 * lo, lo)
    for _ in range(200):
        bad = g(hi)[0] < 0
        if not bad.any():
            break
        hi = np.where(bad, 2.0 * hi, hi)
    v = 0.5 * (lo + hi)
    for _ in range(100):
        gv, dg = g(v)
        if np.all(np.abs(gv) < 1e-14):
            break
        lo = np.where(gv < 0, v, lo)
        hi = np.where(gv >= 0, v, hi)
        newton = v - gv / dg
        v = np.where((newton >= lo) & (newton <= hi), newton, 0.5 * (lo + hi))
    at_lo = (lm <= p.min_fiber_length) & (v < 0)
    return np.where(at_lo, 0.0, v)


def equilibrium_fiber_length(
    lmt: np.ndarray, act: np.ndarray, p: ElasticMuscleParams
) -> np.ndarray:
    """Static-equilibrium normalized fiber length (zero fiber velocity) for each muscle.

    Bisection on ``cos(alpha) * (act * f_L + f_P) - f_T`` between the minimum fiber
    length and :func:`max_fiber_length`; rigid-tendon muscles return their geometric
    fiber length. ``f_P`` and ``f_T`` are clamped at zero: where they are flat the curve
    tables can round below it. At zero activation with a slack tendon the residual is then
    exactly zero up to the passive slack length, and the bisection returns the short end,
    the tendon at its slack length (the limit as the activation goes to zero).
    """
    lmt = np.broadcast_to(np.asarray(lmt, dtype=np.float64), (len(p),))
    act = np.broadcast_to(np.asarray(act, dtype=np.float64), (len(p),))
    lo = p.min_fiber_length.copy()
    hi = np.maximum(max_fiber_length(lmt, p), lo)

    def r(lm: np.ndarray) -> np.ndarray:
        passive = np.maximum(passive_force_length(lm, p), 0.0)
        tendon = np.maximum(tendon_force(lm, lmt, p), 0.0)
        fiber = act * active_force_length(lm, p) + passive
        return cos_pennation(lm, p) * fiber - tendon / p.f_max

    for _ in range(64):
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
        np.maximum(fiber_length, p.min_fiber_length),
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
    v_rigid = vmt * cos / (p.l_opt * p.v_max)
    v = np.where(rigid, v_rigid, (lm_next - lm) / (dt * p.v_max))
    lt = normalized_tendon_length(lm, lmt, p)
    (fl, fp, fv, ft), _ = p.curves.all(lm, v, lt)
    gain = -p.f_max * cos * fl * fv
    rigid_tension = cos * (activation * fl * fv + fp + p.fiber_damping * v_rigid)
    tension = p.f_max * np.where(rigid, np.maximum(rigid_tension, 0.0), ft)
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
    into ``dynprm`` / ``gainprm`` / ``biasprm``.
    """
    if len(names) != len(params):
        raise ValueError(f"{len(names)} names but {len(params)} parameter rows.")
    dyn, gain, bias = params.prm_arrays()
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
        act.biasprm = bias[k]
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
    fp = passive_force_length(lm, p)
    rigid_tension = p.f_max * np.maximum(
        cos * (act * active_force_length(lm, p) + fp), 0.0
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
        np.maximum(np.asarray(data.act)[adr], p.min_fiber_length),
    )
    cos = cos_pennation(lm, p)
    v = np.where(
        p.rigid, vmt * cos / (p.l_opt * p.v_max), fiber_velocity(lm, lmt, a, p)
    )
    fl = active_force_length(lm, p)
    return FiberState(
        fiber_length=lm * p.l_opt,
        fiber_velocity=v * p.v_max * p.l_opt,
        activation=a,
        active_force_length=fl,
        active_fiber_force=p.f_max * a * fl * force_velocity(v, p),
        passive_fiber_force=p.f_max
        * (passive_force_length(lm, p) + p.fiber_damping * v),
        params=p,
    )


OPENSIM_PROPERTIES: dict[str, str] = {
    "f_max": "max_isometric_force",
    "l_opt": "optimal_fiber_length",
    "l_ts": "tendon_slack_length",
    "alpha_0": "pennation_angle_at_optimal",
    "v_max": "max_contraction_velocity",
    "fiber_damping": "fiber_damping",
    "max_pennation_rad": "maximum_pennation_angle",
    "tau_act": "activation_time_constant",
    "tau_deact": "deactivation_time_constant",
    "tendon_strain": "TendonForceLengthCurve/strain_at_one_norm_force",
    "passive_fiber_strain": "FiberForceLengthCurve/strain_at_one_norm_force",
    "passive_fiber_strain_at_zero": "FiberForceLengthCurve/strain_at_zero_force",
    "afl_min_length": "ActiveForceLengthCurve/min_norm_active_fiber_length",
    "afl_transition_length": "ActiveForceLengthCurve/transition_norm_fiber_length",
    "afl_max_length": "ActiveForceLengthCurve/max_norm_active_fiber_length",
    "afl_shallow_slope": "ActiveForceLengthCurve/shallow_ascending_slope",
    "afl_min_value": "ActiveForceLengthCurve/minimum_value",
    "fv_concentric_slope_at_vmax": "ForceVelocityCurve/concentric_slope_at_vmax",
    "fv_concentric_slope_near_vmax": "ForceVelocityCurve/concentric_slope_near_vmax",
    "fv_isometric_slope": "ForceVelocityCurve/isometric_slope",
    "fv_eccentric_slope_at_vmax": "ForceVelocityCurve/eccentric_slope_at_vmax",
    "fv_eccentric_slope_near_vmax": "ForceVelocityCurve/eccentric_slope_near_vmax",
    "fv_max_eccentric_multiplier": "ForceVelocityCurve/max_eccentric_velocity_force_multiplier",
    "fv_concentric_curviness": "ForceVelocityCurve/concentric_curviness",
    "fv_eccentric_curviness": "ForceVelocityCurve/eccentric_curviness",
}
"""``ElasticMuscleParams`` field -> ``Millard2012EquilibriumMuscle`` property path."""
UNSUPPORTED_OPENSIM_PROPERTIES = (
    "FiberForceLengthCurve/stiffness_at_low_force",
    "FiberForceLengthCurve/stiffness_at_one_norm_force",
    "FiberForceLengthCurve/curviness",
    "TendonForceLengthCurve/stiffness_at_one_norm_force",
    "TendonForceLengthCurve/norm_force_at_toe_end",
    "TendonForceLengthCurve/curviness",
)
"""Optional curve properties the model does not store: they must be left empty."""


def params_from_opensim(
    osim_path: str | Path, names: Sequence[str], **overrides: float
) -> ElasticMuscleParams:
    """Reads ``Millard2012EquilibriumMuscle`` parameters from an ``.osim`` file (stdlib XML).

    Reads every property of :data:`OPENSIM_PROPERTIES`, falling back to the file's
    ``<defaults>`` and then to OpenSim's defaults (:meth:`ElasticMuscleParams.create`).

    Raises:
        ValueError: If a muscle sets one of :data:`UNSUPPORTED_OPENSIM_PROPERTIES` or
            lacks its force or lengths.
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

    def read(el: ET.Element, path: str) -> str | None:
        for src in [el, *default_muscles]:
            node = src.find(path)
            if node is not None and node.text and node.text.strip():
                return node.text.strip()
        return None

    values: dict[str, list[float]] = {}
    for name in names:
        if name not in muscles:
            raise KeyError(f"muscle {name!r} not in {osim_path}")
        el = muscles[name]
        bad = [q for q in UNSUPPORTED_OPENSIM_PROPERTIES if read(el, q) is not None]
        if bad:
            raise ValueError(f"{name}: unsupported optional curve properties {bad}")
        for key, path in OPENSIM_PROPERTIES.items():
            val = read(el, path)
            if val is None:
                if key in ("f_max", "l_opt", "l_ts"):
                    raise ValueError(f"{name}: missing {path}")
                continue
            values.setdefault(key, []).append(float(val))
    partial = [k for k, v in values.items() if len(v) != len(names)]
    if partial:
        raise ValueError(f"properties set for only some muscles: {partial}")
    arrays: dict[str, float | np.ndarray] = {
        k: np.asarray(v) for k, v in values.items()
    }
    arrays.update(overrides)
    geom = {k: arrays.pop(k) for k in ("f_max", "l_opt", "l_ts")}
    return ElasticMuscleParams.create(**geom, **arrays)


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
_NO_CALLBACK_VALUES = (0.0, 1.0, 0.0)
"""What MuJoCo uses for user dyn / gain / bias when no callback is set."""
_ActFn = ctypes.CFUNCTYPE(
    ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
)
_TrampolineFn = ctypes.PYFUNCTYPE(
    ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
)


class _Gates:
    """C-level gates in front of the binding's ``mjcb_act_*`` trampolines.

    The binding runs a Python callback only after finding the Python wrappers of the raw
    ``mjModel`` / ``mjData``. MuJoCo's compiler steps a fresh model that has none, so with
    any Python callback installed every user-actuator model fails to compile
    (``engine error: Python exception raised``, hiding ``UnexpectedError: cannot find the
    corresponding wrapper for the raw mjStruct``). A gate passes wrapped pointers on to the
    trampoline and gives the others MuJoCo's no-callback value. Only the engine's own
    callbacks are gated: they never raise through a gate (:meth:`_Engine._defer`).
    """

    def __init__(self) -> None:
        root = Path(mujoco.__file__).parent
        lib = ctypes.CDLL(
            str(
                next(
                    p
                    for pattern in ("libmujoco.so*", "libmujoco*.dylib", "mujoco.dll")
                    for p in sorted(root.glob(pattern))
                )
            )
        )
        self.slots = [
            ctypes.c_void_p.in_dll(lib, f"mjcb_act_{name}")
            for name in ("dyn", "gain", "bias")
        ]
        lookup = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        has_model = lookup(getattr(builtins, "__MUJOCO_STRUCTS_MJMODELWRAPPER_LOOKUP"))
        has_data = lookup(getattr(builtins, "__MUJOCO_STRUCTS_MJDATAWRAPPER_LOOKUP"))
        saved = [get() for get in _CALLBACK_GETTERS]
        for set_ in _CALLBACK_SETTERS:
            set_(lambda m, d, i: 0.0)
        self.trampolines = [slot.value for slot in self.slots]
        for set_, cb in zip(_CALLBACK_SETTERS, saved, strict=True):
            set_(cb)

        def gate(address: int, default: float) -> Callable[[int, int, int], float]:
            trampoline = _TrampolineFn(address)

            def call(m: int, d: int, i: int) -> float:
                if has_model(m) and has_data(d):
                    return trampoline(m, d, i)
                return default

            return call

        self.gates = [
            _ActFn(gate(t, v))
            for t, v in zip(self.trampolines, _NO_CALLBACK_VALUES, strict=True)
        ]
        self.held = 0

    def apply(self) -> None:
        """Gates every slot that holds an :class:`_Engine` callback (unless held)."""
        if self.held:
            return
        for get, slot, trampoline, fn in zip(
            _CALLBACK_GETTERS, self.slots, self.trampolines, self.gates, strict=True
        ):
            if slot.value == trampoline and isinstance(
                getattr(get(), "__self__", None), _Engine
            ):
                slot.value = ctypes.cast(fn, ctypes.c_void_p).value

    def hold(self) -> None:
        """Lets the slots call the trampolines directly until :meth:`release`."""
        self.held += 1
        for slot, trampoline, fn in zip(
            self.slots, self.trampolines, self.gates, strict=True
        ):
            if slot.value == ctypes.cast(fn, ctypes.c_void_p).value:
                slot.value = trampoline

    def release(self) -> None:
        """Ends one :meth:`hold`."""
        self.held -= 1
        self.apply()


@cache
def _gates() -> _Gates:
    return _Gates()


def _set_callbacks(callbacks: Sequence[ActCallback | None]) -> None:
    """Installs ``mjcb_act_dyn/gain/bias`` and gates the engine's ones (:class:`_Gates`)."""
    for set_, cb in zip(_CALLBACK_SETTERS, callbacks, strict=True):
        set_(cb)
    _gates().apply()


@contextlib.contextmanager
def suspended_callbacks() -> Iterator[None]:
    """Temporarily removes all ``mjcb_act_*`` callbacks."""
    saved = [get() for get in _CALLBACK_GETTERS]
    for set_ in _CALLBACK_SETTERS:
        set_(None)
    try:
        yield
    finally:
        _set_callbacks(saved)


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
    prm: np.ndarray | None = None
    params: ElasticMuscleParams | None = None

    def params_of(self, m: mujoco.MjModel) -> ElasticMuscleParams:
        """The model's params, rebuilt only when its ``dynprm/gainprm/biasprm`` change."""
        prm = np.concatenate(
            [
                np.asarray(m.actuator_dynprm)[self.ids],
                np.asarray(m.actuator_gainprm)[self.ids],
                np.asarray(m.actuator_biasprm)[self.ids],
            ],
            axis=1,
        )
        if self.params is None or not np.array_equal(prm, self.prm):
            self.prm = prm
            self.params = ElasticMuscleParams.from_prm(
                prm[:, :10], prm[:, 10:20], prm[:, 20:]
            )
        return self.params


class _Engine:
    """Vectorised evaluation of all elastic muscles of a model once per actuation pass.

    The first ``act_dyn`` call of a pass evaluates every elastic muscle; the other calls
    return the cached per-actuator values. The cache holds one ``MjData`` (checked by
    identity on every call), so interleaved datas are recomputed, never mixed.
    """

    def __init__(
        self,
        previous: tuple[ActCallback | None, ActCallback | None, ActCallback | None],
    ) -> None:
        self.previous = previous
        self.models: weakref.WeakKeyDictionary[mujoco.MjModel, _ModelInfo] = (
            weakref.WeakKeyDictionary()
        )
        self._model: weakref.ref | None = None
        self._info: _ModelInfo | None = None
        self._data: weakref.ref | None = None
        self._gain: list[float] = []
        self._bias: list[float] = []
        self._fiber_rate: list[float] = []
        self._act_rate: list[float] = []
        self.error: BaseException | None = None

    def info(self, m: mujoco.MjModel) -> _ModelInfo:
        ref = self._model
        if ref is not None and ref() is m:
            return self._info  # type: ignore[return-value]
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
        self._model, self._info = weakref.ref(m), info
        return info

    def compute(self, m: mujoco.MjModel, d: mujoco.MjData, info: _ModelInfo) -> None:
        ids, adr = info.ids, info.adr
        p = info.params_of(m)
        act = d.act
        res = elastic_muscle_step(
            act[adr],
            act[adr + 1],
            d.ctrl[ids],
            d.actuator_length[ids],
            d.actuator_velocity[ids],
            float(m.opt.timestep),
            p,
        )
        out = np.zeros((4, m.nu))
        out[:, ids] = (res.gain, res.bias, res.fiber_rate, res.activation_rate)
        self._gain, self._bias, self._fiber_rate, self._act_rate = out.tolist()
        self._data = weakref.ref(d)

    def cached(self, d: mujoco.MjData) -> tuple[list[float], ...] | None:
        """``(gain, bias, fiber rate, activation rate)`` per actuator of ``d``'s last pass."""
        ref = self._data
        if ref is None or ref() is not d:
            return None
        return self._gain, self._bias, self._fiber_rate, self._act_rate

    def _eval_dyn(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        info = self.info(m)
        if not info.is_elastic[i]:
            prev = self.previous[0]
            return prev(m, d, i) if prev is not None else 0.0
        ref = self._data
        if i == info.first or ref is None or ref() is not d:
            self.compute(m, d, info)
        # MuJoCo zeroes this actuator's act_dot block right before the call and ignores the
        # return value for actnum > 1, so each call writes its own block.
        adr = info.actadr[i]
        rate = self._act_rate[i]
        act_dot = d.act_dot
        act_dot[adr] = self._fiber_rate[i]
        act_dot[adr + 1] = rate
        return rate

    def _eval_gain(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        info = self.info(m)
        if not info.is_elastic[i]:
            prev = self.previous[1]
            return prev(m, d, i) if prev is not None else 1.0
        ref = self._data
        if ref is None or ref() is not d:
            self.compute(m, d, info)
        return self._gain[i]

    def _eval_bias(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        info = self.info(m)
        if not info.is_elastic[i]:
            prev = self.previous[2]
            return prev(m, d, i) if prev is not None else 0.0
        ref = self._data
        if ref is None or ref() is not d:
            self.compute(m, d, info)
        return self._bias[i]

    def _defer(self, exc: BaseException, k: int) -> float:
        # An exception must not unwind through a gate's ctypes frames (MuJoCo raises it
        # with a longjmp): keep it, let the trampolines run ungated and raise it on the
        # next call, which then reaches Python through mj_step / mj_forward as usual.
        self.error = exc
        _gates().hold()
        return _NO_CALLBACK_VALUES[k]

    def _raise_pending(self) -> None:
        exc, self.error = self.error, None
        _gates().release()
        assert exc is not None
        raise exc

    def dyn(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        if self.error is not None:
            self._raise_pending()
        try:
            return self._eval_dyn(m, d, i)
        except BaseException as exc:
            return self._defer(exc, 0)

    def gain(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        if self.error is not None:
            self._raise_pending()
        try:
            return self._eval_gain(m, d, i)
        except BaseException as exc:
            return self._defer(exc, 1)

    def bias(self, m: mujoco.MjModel, d: mujoco.MjData, i: int) -> float:
        if self.error is not None:
            self._raise_pending()
        try:
            return self._eval_bias(m, d, i)
        except BaseException as exc:
            return self._defer(exc, 2)


@dataclass
class CallbackHandle:
    """Restores the ``mjcb_act_*`` callbacks that were installed before :func:`install_cpu_callbacks`."""

    previous: tuple[ActCallback | None, ActCallback | None, ActCallback | None]
    engine: _Engine
    active: bool = True

    def restore(self) -> None:
        """Reinstalls the previous callbacks (idempotent)."""
        if self.active:
            _set_callbacks(self.previous)
            self.active = False

    def __enter__(self) -> CallbackHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.restore()


def install_cpu_callbacks() -> CallbackHandle:
    """Installs the process-global elastic-muscle callbacks.

    Actuators that are not tagged elastic muscles are forwarded to the callbacks installed
    before (or get MuJoCo's defaults when there were none), so other models in the process
    keep their behaviour. Models without a Python wrapper, such as the one MuJoCo's compiler
    steps, get MuJoCo's defaults (:class:`_Gates`), so any model compiles while the callbacks
    are installed.

    Returns:
        A handle whose :meth:`CallbackHandle.restore` reinstalls the previous callbacks.
    """
    previous = tuple(get() for get in _CALLBACK_GETTERS)
    engine = _Engine(previous)  # type: ignore[arg-type]
    _set_callbacks((engine.dyn, engine.gain, engine.bias))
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
