# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Compatibility facade for myo_sim's muscle strength transforms and MVC calibration."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType

import mujoco
import numpy as np


@dataclass(frozen=True)
class MaxTorqueMeasurement:
    """One measured maximal voluntary joint torque.

    Attributes:
        joint: Name of the measured joint (the master of any couplings).
        qpos: ``(nq,)`` posture of the trial; coupled joints are projected.
        torque: Gravity-corrected maximal torque [N m], positive.
        direction: ``+1`` for torque along the joint's positive axis, ``-1``
            for the opposite direction (e.g. extension of a flexion joint).
    """

    joint: str
    qpos: np.ndarray
    torque: float
    direction: float = 1.0


@dataclass(frozen=True)
class StrengthCalibration:
    """Fitted strength factors and the torques they reproduce.

    Attributes:
        factors: ``(nu,)`` strength factor per actuator (1 for non-muscles,
            ``prior`` for muscles no measurement involves).
        involved: ``(nu,)`` muscles whose force acts on some measurement.
        measured: ``(m,)`` measured torques [N m].
        nominal: ``(m,)`` maximal torques of the unscaled model [N m].
        predicted: ``(m,)`` maximal torques with ``factors`` applied [N m].
    """

    factors: np.ndarray
    involved: np.ndarray
    measured: np.ndarray
    nominal: np.ndarray
    predicted: np.ndarray


def _library(*, need_mvc: bool = False) -> ModuleType:
    try:
        mod = importlib.import_module("myo_sim.physics.muscle_strength")
    except ModuleNotFoundError as exc:
        if exc.name != "myo_sim.physics.muscle_strength":
            raise
        prs = (
            "MyoHub/myo_sim#186 and MyoHub/myo_sim#195"
            if need_mvc
            else "MyoHub/myo_sim#186"
        )
        raise ImportError(
            f"Muscle strength requires a myo-sim build containing {prs} "
            "(myo_sim.physics.muscle_strength). Install that development build "
            "or a release containing it; 0.2.5 lacks this API."
        ) from exc
    if need_mvc and not hasattr(mod, "calibrate_muscle_strength"):
        raise ImportError(
            "MVC torque probing and strength calibration require a myo-sim build "
            "containing MyoHub/myo_sim#195 (myo_sim.physics.muscle_strength). "
            "Install that development build or a release containing it."
        )
    return mod


def scale_muscle_strength(model: mujoco.MjModel, factors: float | np.ndarray) -> None:
    """Multiply each muscle's peak active and passive force in place.

    Args:
        model: Compiled model.
        factors: Positive finite scalar, or ``(nu,)`` per-actuator factors.

    Raises:
        ValueError: If a muscle's factor is not positive and finite.
        ImportError: If the installed myo-sim lacks ``myo_sim.physics.muscle_strength``.
    """
    _library().scale_muscle_strength(model, factors)


def scale_muscle_strength_spec(
    spec: mujoco.MjSpec, factors: float | np.ndarray
) -> mujoco.MjSpec:
    """Multiply each muscle's peak active and passive force on an ``MjSpec``.

    Args:
        spec: Model specification (modified in place and returned).
        factors: Positive finite scalar, or ``(nu,)`` per-actuator factors.

    Returns:
        ``spec``.

    Raises:
        ValueError: If a muscle's factor is not positive and finite.
        ImportError: If the installed myo-sim lacks ``myo_sim.physics.muscle_strength``.
    """
    return _library().scale_muscle_strength_spec(spec, factors)


def strength_factor_from_body_mass(mass: float, reference_mass: float) -> float:
    """Strength factor of a subject relative to the model's reference subject.

    Args:
        mass: Subject body mass [kg].
        reference_mass: Body mass of the model's reference subject [kg].

    Returns:
        ``mass / reference_mass``.

    Raises:
        ValueError: If either mass is not positive and finite.
        ImportError: If the installed myo-sim lacks the MVC calibration API.
    """
    return float(
        _library(need_mvc=True).strength_factor_from_body_mass(mass, reference_mass)
    )


def max_torque_terms(
    model: mujoco.MjModel, measurement: MaxTorqueMeasurement
) -> tuple[np.ndarray, np.ndarray, float]:
    """Each actuator's active and passive torque, and the joints' passive torque, in a trial.

    Args:
        model: Compiled model.
        measurement: The trial (joint, posture, direction).

    Returns:
        ``(active, passive, joints)`` torques [N m].

    Raises:
        ValueError: If the model or trial violates the steady MVC contract.
        ImportError: If the installed myo-sim lacks the MVC calibration API.
    """
    mod = _library(need_mvc=True)
    trial = mod.MaxTorqueMeasurement(
        joint=measurement.joint,
        qpos=measurement.qpos,
        torque=measurement.torque,
        direction=measurement.direction,
    )
    active, passive, joints = mod.max_torque_terms(model, trial)
    return active, passive, float(joints)


def calibrate_muscle_strength(
    model: mujoco.MjModel,
    measurements: Sequence[MaxTorqueMeasurement],
    *,
    prior: float = 1.0,
    regularization: float = 1e-3,
    bounds: tuple[float, float] = (0.25, 4.0),
) -> StrengthCalibration:
    """Fit per-muscle strength factors to measured maximal torques.

    Args:
        model: Compiled model (not modified).
        measurements: Trials; at least one.
        prior: Factor of muscles no trial involves, and target of regularization.
        regularization: Weight of the prior against relative torque errors.
        bounds: Strictly ordered positive lower and upper bounds of each factor.

    Returns:
        Fitted factors and measured, nominal and predicted torques.

    Raises:
        ValueError: If trials, hyperparameters or model force paths are invalid.
        ImportError: If the installed myo-sim lacks the MVC calibration API.
    """
    mod = _library(need_mvc=True)
    trials = [
        mod.MaxTorqueMeasurement(
            joint=m.joint, qpos=m.qpos, torque=m.torque, direction=m.direction
        )
        for m in measurements
    ]
    res = mod.calibrate_muscle_strength(
        model,
        trials,
        prior=prior,
        regularization=regularization,
        bounds=bounds,
    )
    return StrengthCalibration(
        factors=res.factors,
        involved=res.involved,
        measured=res.measured,
        nominal=res.nominal,
        predicted=res.predicted,
    )


def scaled_lengthrange(
    lengthrange: np.ndarray, gain_range: np.ndarray, factors: np.ndarray
) -> np.ndarray:
    """Native-muscle ``lengthrange`` with the optimal fiber length times *factors*.

    A rigid-tendon MuJoCo muscle has optimal fiber length
    ``L0 = Δlengthrange / Δrange`` and reaches it (normalised length 1) at the MTU
    length ``c = lengthrange[0] + (1 - range[0]) L0``. The rule keeps ``c`` and
    ``range`` fixed and scales ``lengthrange`` about ``c``:
    ``lengthrange' = c + k (lengthrange - c)``, so ``L0' = k L0`` and the tendon slack
    length ``c - L0`` becomes ``c - k L0``. The posture of peak active force stays
    put; the force-length and passive curves widen or narrow around it.

    Args:
        lengthrange: ``(n, 2)`` actuator length ranges [m].
        gain_range: ``(n, 2)`` normalised operating ranges (``gainprm[:, :2]``).
        factors: ``(n,)`` positive optimal-length multipliers.

    Returns:
        ``(n, 2)`` new length ranges [m].
    """
    lr = np.asarray(lengthrange, dtype=float)
    rng = np.asarray(gain_range, dtype=float)
    k = np.asarray(factors, dtype=float)[:, None]
    l0 = (lr[:, 1] - lr[:, 0]) / np.maximum(rng[:, 1] - rng[:, 0], mujoco.mjMINVAL)
    c = (lr[:, 0] + (1.0 - rng[:, 0]) * l0)[:, None]
    return c + k * (lr - c)


def _check_length_factors(factors: float | np.ndarray, nu: int) -> np.ndarray:
    f = np.broadcast_to(np.asarray(factors, dtype=float), (nu,))
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("Optimal-length factors must be positive and finite")
    return f


def _elastic_length_rows(gainprm: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Elastic ``gainprm`` rows with ``l_opt`` times *factors* and ``l_ts`` adjusted.

    ``l_ts' = l_ts + (1 - k) l_opt cos(alpha_0)`` keeps the MTU length at which the
    fiber is at its optimal length with a slack tendon.
    """
    g = np.array(gainprm, dtype=float)
    k = np.asarray(factors, dtype=float)
    g[:, 2] = g[:, 2] + (1.0 - k) * g[:, 1] * np.cos(g[:, 3])
    g[:, 1] = g[:, 1] * k
    return g


def scale_optimal_fiber_length(
    model: mujoco.MjModel, factors: float | np.ndarray
) -> None:
    """Multiply each muscle's optimal fiber length in place.

    Native muscles change ``actuator_lengthrange`` by :func:`scaled_lengthrange`;
    elastic muscles change ``l_opt`` and ``l_ts`` in ``gainprm`` (same rule, with
    pennation). Non-muscle entries are ignored.

    Args:
        model: Compiled model.
        factors: Positive finite scalar, or ``(nu,)`` per-actuator factors.

    Raises:
        ValueError: If a factor is not positive and finite.
    """
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    f = _check_length_factors(factors, model.nu)
    elastic = em.elastic_actuator_mask(model)
    native = (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) & ~elastic
    model.actuator_lengthrange[native] = scaled_lengthrange(
        model.actuator_lengthrange[native],
        model.actuator_gainprm[native, :2],
        f[native],
    )
    model.actuator_gainprm[elastic] = _elastic_length_rows(
        model.actuator_gainprm[elastic], f[elastic]
    )


def scale_optimal_fiber_length_spec(
    spec: mujoco.MjSpec, factors: float | np.ndarray
) -> mujoco.MjSpec:
    """Write :func:`scale_optimal_fiber_length` into *spec* in place and return it.

    A copy is compiled once to read the compiled length ranges; native muscles then
    get explicit ``lengthrange`` values (kept by the compiler's ``useexisting``).

    Args:
        spec: Model specification (modified in place and returned).
        factors: Positive finite scalar, or ``(nu,)`` per-actuator factors.

    Returns:
        ``spec``.
    """
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = em.compile_spec(spec.copy())
    f = _check_length_factors(factors, model.nu)
    scale_optimal_fiber_length(model, f)
    elastic = em.elastic_actuator_mask(model)
    native = (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) & ~elastic
    for i in np.flatnonzero(native & (f != 1.0)):
        spec.actuators[int(i)].lengthrange = model.actuator_lengthrange[i].tolist()
    for i in np.flatnonzero(elastic & (f != 1.0)):
        spec.actuators[int(i)].gainprm[1] = float(model.actuator_gainprm[i, 1])
        spec.actuators[int(i)].gainprm[2] = float(model.actuator_gainprm[i, 2])
    return spec


def adjust_muscle_mechanics_spec(
    spec: mujoco.MjSpec,
    *,
    slack_shifts: np.ndarray | None = None,
    velocity_factors: np.ndarray | None = None,
    passive_strain_shifts: np.ndarray | None = None,
) -> mujoco.MjSpec:
    """Shift tendon slack lengths, scale maximum shortening speeds and shift passive
    fibre curves of the muscles of *spec* in place.

    Per-actuator arrays of length ``nu``; entries of non-muscles must be neutral
    (0 shifts, factor 1).

    * ``slack_shifts`` [optimal fibre lengths]: the tendon slack length grows by
      ``s L0``, so the fibre reaches a given length at an MTU ``s L0`` longer and the
      torque-angle curve moves toward longer muscle. Native muscles shift
      ``lengthrange`` (``L0 = Δlengthrange / Δrange``), elastic muscles ``l_ts``.
    * ``velocity_factors``: native ``vmax`` (``gainprm[6]``) and elastic ``v_max``.
    * ``passive_strain_shifts``: elastic muscles only; both strains of the passive
      fibre curve (at zero and at one normalised force) move by the shift, which
      translates the curve along the fibre length without changing its stiffness.

    Args:
        spec: Model specification (modified in place and returned).
        slack_shifts: Tendon slack length shifts, or ``None``.
        velocity_factors: Positive speed factors, or ``None``.
        passive_strain_shifts: Passive strain shifts, or ``None``.

    Returns:
        ``spec``.

    Raises:
        ValueError: For an array of the wrong length, a non-positive factor, a
            non-neutral entry of a non-muscle, or a passive shift of a native muscle.
    """
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = em.compile_spec(spec.copy())
    nu = model.nu
    elastic = em.elastic_actuator_mask(model)
    native = (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) & ~elastic
    muscle = native | elastic

    def arr(x: np.ndarray | None, neutral: float, name: str) -> np.ndarray:
        if x is None:
            return np.full(nu, neutral)
        a = np.asarray(x, dtype=float)
        if a.shape != (nu,) or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} needs {nu} finite entries")
        if np.any(a[~muscle] != neutral):
            raise ValueError(f"{name} of a non-muscle actuator must be {neutral}")
        return a

    s = arr(slack_shifts, 0.0, "slack_shifts")
    k = arr(velocity_factors, 1.0, "velocity_factors")
    d = arr(passive_strain_shifts, 0.0, "passive_strain_shifts")
    if np.any(k <= 0):
        raise ValueError("velocity_factors must be positive")
    if np.any(d[native] != 0):
        raise ValueError("passive_strain_shifts apply to elastic muscles only")
    for i in np.flatnonzero(native & ((s != 0) | (k != 1))):
        lr = model.actuator_lengthrange[i]
        rng = model.actuator_gainprm[i, :2]
        l0 = (lr[1] - lr[0]) / max(rng[1] - rng[0], mujoco.mjMINVAL)
        act = spec.actuators[int(i)]
        act.lengthrange = (lr + s[i] * l0).tolist()
        g, b = list(act.gainprm), list(act.biasprm)
        g[6] *= k[i]
        b[6] *= k[i]
        act.gainprm, act.biasprm = g, b
    for i in np.flatnonzero(elastic & ((s != 0) | (k != 1) | (d != 0))):
        act = spec.actuators[int(i)]
        g, b = list(act.gainprm), list(act.biasprm)
        g[2] += s[i] * g[1]
        g[4] *= k[i]
        g[9] += d[i]
        b[0] += d[i]
        act.gainprm, act.biasprm = g, b
    return spec


__all__ = [
    "MaxTorqueMeasurement",
    "adjust_muscle_mechanics_spec",
    "StrengthCalibration",
    "calibrate_muscle_strength",
    "max_torque_terms",
    "scale_muscle_strength",
    "scale_muscle_strength_spec",
    "scale_optimal_fiber_length",
    "scale_optimal_fiber_length_spec",
    "scaled_lengthrange",
    "strength_factor_from_body_mass",
]
