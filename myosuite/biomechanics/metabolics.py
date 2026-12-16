# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle metabolic energy models and trajectory cost of transport.

Two published phenomenological models, as pure batched functions on NumPy arrays
or torch tensors (the result has the backend of ``state.excitation``):

- :func:`umberger2010`: Umberger, Gerritsen & Martin (2003), *Comput Methods
  Biomech Biomed Engin* 6:99-111, with the Umberger (2010) revision, *J R Soc
  Interface* 7:1329-40.
- :func:`bhargava2004`: Bhargava, Pandy & Anderson (2004), *J Biomech* 37:81-88.

Both follow the reference implementations in OpenSim,
``Umberger2010MuscleMetabolicsProbe`` and ``Bhargava2004MuscleMetabolicsProbe``
(opensim-core ``OpenSim/Simulation/Model``), including their per-muscle clamps.
Deviations from the probe defaults are listed in each function's docstring.

Inputs are per muscle and step, shape ``(..., M)``, in a :class:`MuscleState`
(fiber kinematics and forces) and :class:`MuscleParameters`. Fiber velocity is
positive when the fiber lengthens. :func:`mujoco_muscle_inputs` fills both from a
MuJoCo model and data with native (rigid-tendon) muscles; an elastic-tendon muscle
that carries fiber length as state builds :class:`MuscleState` directly.

:func:`integrate_metabolics` sums per-step rates of shape ``(..., T, M)`` into
energy, mass-specific power and cost of transport, gross and net.
"""

from __future__ import annotations

import dataclasses
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# OpenSim probe defaults for the muscle-mass estimate m = F_max / sigma * rho * l_opt.
SPECIFIC_TENSION_PA: float = 0.25e6
MUSCLE_DENSITY_KG_M3: float = 1059.7
# OpenSim default fiber-type mix when a muscle has none.
OPENSIM_SLOW_TWITCH_FRACTION: float = 0.5
# Umberger et al. (2003) aerobic scale S (1.5 for aerobic, 1.0 for anaerobic work).
UMBERGER_AEROBIC_SCALE: float = 1.5
# Per-muscle floor on the heat rate, Umberger et al. (2003) p. 104; OpenSim applies it
# to both probes.
MIN_HEAT_RATE_W_PER_KG: float = 1.0
# Whole-body basal rate of the OpenSim probes (1.2 W/kg * body mass), Umberger et al.
# (2003) p. 105. Never applied implicitly: pass it to :func:`integrate_metabolics`.
UMBERGER2003_BASAL_W_PER_KG: float = 1.2
MUSCLE_MASS_SOURCES: tuple[str, ...] = ("force_over_tension", "measured_volume")
SLOW_TWITCH_SOURCES: tuple[str, ...] = ("uniform", "measured")
# Measured type I fibre fraction of the muscles where at least two independent human
# measurements agree, as the sample-weighted mean of the published means:
# - soleus: Johnson et al. 1973 (J Neurol Sci 18:111; autopsy, n = 6) 89 %, as reprinted
#   in Moore et al. 2017 (J Anat 231:626) Table 1; Edgerton et al. 1975 (Histochem J
#   7:259; autopsy, n = 32) 70 %; Soendenbroe et al. 2026 (J Anat; biopsy, n = 9)
#   82 +/- 14 % (Table 1).
# - tibialis anterior: Johnson et al. 1973 73 % (Moore 2017 Table 1); consistent with
#   the 10-50 % type 2 by depth in whole cross-sections (Henriksson-Larsen et al. 1983,
#   Histochem J 15:167; autopsy, n = 5).
# - vastus lateralis: Staron et al. 2000 (J Histochem Cytochem 48:623; biopsy, n = 150)
#   41 %; Lexell et al. 1983 (Acta Physiol Scand 117:115; whole cross-sections, n = 5)
#   52 %; Soendenbroe et al. 2026 59 +/- 10 % (n = 9); Edgerton et al. 1975 32 % (n = 32).
# - medial gastrocnemius: Van de Casteele et al. 2024 (J Appl Physiol 137:1341; biopsy,
#   n = 40) 64.7 %; Edgerton et al. 1975 gastrocnemius about 50 % (n = 32).
MEASURED_SLOW_TWITCH_FRACTION: dict[str, float] = {
    "soleus": 0.75,
    "tibant": 0.73,
    "vaslat": 0.41,
    "gasmed": 0.58,
}
# Stature of the reference person the strength calibration is scaled to (Rajagopal 2016).
REFERENCE_STATURE_M: float = 1.70


@dataclass(frozen=True)
class EnergyModelCfg:
    """Options of the muscle energy model, shared by the metabolic reward and scoring.

    Attributes:
        muscle_mass: ``"force_over_tension"``: :func:`muscle_mass` from ``F_max`` (the
            OpenSim convention); ``"measured_volume"``: volume times density, the
            measured volume where :mod:`~myosuite.biomechanics.muscle_volumes` has one
            (legs: Handsfield 2014 regressions, needs ``$MYOSUITE_BIOMECH_REFS``; arms:
            Holzbaur 2007), else the measured cross-section times the optimal fibre
            length (trunk, deep hip rotators, foot intrinsics; the cross-sections the
            ``ref_male_pcsa`` strength is set from), ``F_max`` over tension for muscles
            with neither (neck, fingers).
        stature_m: Stature [m] for the volume regressions.
        slow_twitch: ``"uniform"``: every muscle has the OpenSim default slow-twitch
            fraction; ``"measured"``: the measured fraction of
            :data:`MEASURED_SLOW_TWITCH_FRACTION` where one exists, the default
            elsewhere (:func:`slow_twitch_fractions`).
    """

    muscle_mass: str = "force_over_tension"
    stature_m: float = REFERENCE_STATURE_M
    slow_twitch: str = "uniform"

    def __post_init__(self) -> None:
        if self.muscle_mass not in MUSCLE_MASS_SOURCES:
            raise ValueError(
                f"muscle_mass {self.muscle_mass!r} not in {MUSCLE_MASS_SOURCES}"
            )
        if self.slow_twitch not in SLOW_TWITCH_SOURCES:
            raise ValueError(
                f"slow_twitch {self.slow_twitch!r} not in {SLOW_TWITCH_SOURCES}"
            )


def slow_twitch_fractions(
    names: Sequence[str],
    energy: EnergyModelCfg | None = None,
    default: float = OPENSIM_SLOW_TWITCH_FRACTION,
) -> np.ndarray:
    """Slow-twitch fraction of each named muscle under ``energy.slow_twitch``.

    Args:
        names: Muscle actuator names, ``(M,)``; an entity prefix (``robot/``) and a
            side suffix (``_r`` / ``_l``) are ignored.
        energy: Energy-model options (``None``: the defaults).
        default: Fraction of muscles without a measurement.

    Returns:
        ``(M,)`` float64 fractions.
    """
    energy = energy or EnergyModelCfg()
    out = np.full(len(names), float(default))
    if energy.slow_twitch == "measured":
        for i, n in enumerate(names):
            base = re.sub(r"_(r|l)$", "", str(n).split("/")[-1])
            out[i] = MEASURED_SLOW_TWITCH_FRACTION.get(base, out[i])
    return out


def _array_module(x: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(x):
        return torch
    return np


def _float(x: Any) -> Any:
    """Torch tensors as given; anything else as a floating NumPy array."""
    if _array_module(x) is not np:
        return x
    x = np.asarray(x)
    return x if np.issubdtype(x.dtype, np.floating) else x.astype(np.float64)


def _like(value: Any, ref: Any) -> Any:
    """*value* as an array of *ref*'s backend, dtype and device."""
    if _array_module(ref) is np:
        return np.asarray(value, dtype=ref.dtype)
    return _array_module(ref).as_tensor(value, dtype=ref.dtype, device=ref.device)


@dataclass(frozen=True)
class MuscleState:
    """Per-step muscle inputs, each of shape ``(..., M)``.

    Attributes:
        excitation: Neural excitation ``u`` in ``[0, 1]``.
        activation: Activation ``a`` in ``[0, 1]``.
        fiber_length: Fiber length in m.
        fiber_velocity: Fiber velocity in m/s, positive when lengthening.
        active_fiber_force: Active fiber force in N (tension positive).
        passive_fiber_force: Passive fiber force in N (tension positive).
        active_force_length: Active force-length multiplier ``f_L(l / l_opt)``,
            dimensionless, 1 at the optimal fiber length.
    """

    excitation: Any
    activation: Any
    fiber_length: Any
    fiber_velocity: Any
    active_fiber_force: Any
    passive_fiber_force: Any
    active_force_length: Any


@dataclass(frozen=True)
class MuscleParameters:
    """Per-muscle constants, each of shape ``(M,)`` or broadcastable to the state.

    Attributes:
        max_isometric_force: ``F_max`` in N.
        optimal_fiber_length: ``l_opt`` in m.
        max_contraction_velocity: Maximum shortening velocity in optimal fiber
            lengths per second (OpenSim ``max_contraction_velocity``, MuJoCo ``vmax``).
        slow_twitch_fraction: Fraction of slow-twitch fibers in ``[0, 1]``.
        mass: Muscle mass in kg; see :func:`muscle_mass` for the standard estimate.
    """

    max_isometric_force: Any
    optimal_fiber_length: Any
    max_contraction_velocity: Any
    slow_twitch_fraction: Any
    mass: Any


@dataclass(frozen=True)
class MuscleEnergyRates:
    """Per-muscle metabolic rates in W (not mass-normalised), shape ``(..., M)``.

    Attributes:
        activation_maintenance_w: Activation plus maintenance heat rate.
        shortening_w: Shortening/lengthening heat rate, after the
            non-negative-total clamp.
        mechanical_w: Fiber mechanical power counted by the model, ``-F v``
            (positive when shortening); 0 for lengthening when negative work is
            excluded.
        heat_w: Total heat rate, ``activation_maintenance_w + shortening_w`` raised
            to the minimum heat rate floor.
        total_w: Metabolic power ``heat_w + mechanical_w``.
    """

    activation_maintenance_w: Any
    shortening_w: Any
    mechanical_w: Any
    heat_w: Any
    total_w: Any


@dataclass(frozen=True)
class EnergyCost:
    """Whole-body energy over a trajectory.

    Attributes:
        energy_j: Energy in J.
        power_w_per_kg: Mean power per body mass in W/kg.
        cot_j_per_kg_m: Cost of transport in J/(kg m): energy / (body mass * distance).
    """

    energy_j: Any
    power_w_per_kg: Any
    cot_j_per_kg_m: Any


@dataclass(frozen=True)
class MetabolicOutput:
    """Metabolic cost of a trajectory, each field of the batch shape ``(...)``.

    Attributes:
        duration_s: Trajectory duration in s.
        mechanical_work_j: Fiber mechanical work counted by the model in J, summed
            over muscles (positive work only under the Umberger 2010 convention).
        heat_j: Muscle heat in J, summed over muscles.
        muscle_energy_j: ``mechanical_work_j + heat_j`` in J.
        gross: Muscle energy plus the basal rate.
        net: Gross minus the standing rate.
    """

    duration_s: Any
    mechanical_work_j: Any
    heat_j: Any
    muscle_energy_j: Any
    gross: EnergyCost
    net: EnergyCost


def muscle_mass(
    max_isometric_force: Any,
    optimal_fiber_length: Any,
    *,
    specific_tension_pa: float = SPECIFIC_TENSION_PA,
    density_kg_m3: float = MUSCLE_DENSITY_KG_M3,
) -> Any:
    """Muscle mass from PCSA times optimal fiber length, as in the OpenSim probes.

    ``m = F_max / sigma * rho * l_opt``.

    Args:
        max_isometric_force: ``F_max`` in N.
        optimal_fiber_length: ``l_opt`` in m.
        specific_tension_pa: Specific tension ``sigma`` in Pa (N/m^2).
        density_kg_m3: Muscle density ``rho`` in kg/m^3.

    Returns:
        Muscle mass in kg.
    """
    return (
        max_isometric_force / specific_tension_pa * density_kg_m3 * optimal_fiber_length
    )


def muscle_masses(
    names: Sequence[str],
    max_isometric_force: Any,
    optimal_fiber_length: Any,
    body_mass_kg: float,
    energy: EnergyModelCfg | None = None,
    *,
    specific_tension_pa: float = SPECIFIC_TENSION_PA,
    density_kg_m3: float = MUSCLE_DENSITY_KG_M3,
) -> np.ndarray:
    """Muscle masses [kg] of named muscles under ``energy.muscle_mass``.

    Args:
        names: Muscle actuator names, ``(M,)``; an entity prefix (``robot/``, the
            mjlab scene's) is ignored.
        max_isometric_force: ``F_max`` in N, ``(M,)``.
        optimal_fiber_length: ``l_opt`` in m, ``(M,)``.
        body_mass_kg: Body mass for the volume regressions.
        energy: Energy-model options (``None``: the defaults).
        specific_tension_pa: Specific tension for :func:`muscle_mass`, in Pa.
        density_kg_m3: Muscle density, in kg/m^3.

    Returns:
        ``(M,)`` float64 masses.
    """
    energy = energy or EnergyModelCfg()
    f = np.asarray(max_isometric_force, float)
    lo = np.asarray(optimal_fiber_length, float)
    mass = muscle_mass(
        f, lo, specific_tension_pa=specific_tension_pa, density_kg_m3=density_kg_m3
    )
    if energy.muscle_mass == "measured_volume":
        from myosuite.biomechanics.muscle_volumes import (  # noqa: PLC0415
            cross_section_volumes_cm3,
            measured_volumes_cm3,
        )

        names = [str(n).split("/")[-1] for n in names]
        vol = measured_volumes_cm3(names, f, lo, body_mass_kg, energy.stature_m)
        vol = np.where(
            np.isnan(vol), cross_section_volumes_cm3(names, f, lo, body_mass_kg), vol
        )
        mass = np.where(np.isnan(vol), mass, vol * 1e-6 * density_kg_m3)
    return mass


def _recruitment(excitation: Any, slow: Any, xp: Any) -> tuple[Any, Any]:
    """Bhargava et al. (2004) orderly recruitment: slow and fast fiber activations."""
    u_slow = slow * xp.sin(0.5 * math.pi * excitation)
    u_fast = (1.0 - slow) * (1.0 - xp.cos(0.5 * math.pi * excitation))
    return u_slow, u_fast


def _clamp_total(
    act_maint: Any,
    short: Any,
    work: Any,
    mass: Any,
    *,
    forbid_negative_total: bool,
    min_heat_rate_w_per_kg: float,
    xp: Any,
) -> tuple[Any, Any]:
    """OpenSim per-muscle clamps: shortening heat makes the total >= 0, then heat floor."""
    if forbid_negative_total:
        total = act_maint + short + work
        short = short - xp.clip(total, None, 0.0)
    heat = act_maint + short
    return short, xp.maximum(heat, min_heat_rate_w_per_kg * mass + xp.zeros_like(heat))


def umberger2010(
    state: MuscleState,
    params: MuscleParameters,
    *,
    aerobic_scale: float = UMBERGER_AEROBIC_SCALE,
    include_negative_work: bool = False,
    bhargava_recruitment: bool = True,
    forbid_negative_total: bool = True,
    min_heat_rate_w_per_kg: float = MIN_HEAT_RATE_W_PER_KG,
) -> MuscleEnergyRates:
    """Umberger et al. (2003) muscle energetics with the Umberger (2010) revision.

    Per unit muscle mass (W/kg), with ``A = u`` if ``u > a`` else ``(u + a) / 2``,
    fast-twitch fraction ``1 - r``, ``v~ = v / l_opt`` and ``v_max`` in l_opt/s:

    - Activation/maintenance: ``h_AM = 128 (1 - r) + 25``;
      ``AM = S A^0.6 h_AM`` for ``l <= l_opt``, else
      ``S A^0.6 (0.4 h_AM + 0.6 h_AM f_L)``.
    - Shortening (``v <= 0``): ``alpha_ST = 100 / (v_max / 2.5)``,
      ``alpha_FT = 153 / v_max``;
      ``SL = S A^2 [min(-alpha_ST v~, 100) r - alpha_FT v~ (1 - r)]``.
    - Lengthening (``v > 0``): ``SL = S A alpha_L v~`` with ``alpha_L = 0.3 alpha_ST``
      (Umberger 2010) or ``4 alpha_ST`` with negative work (Umberger et al. 2003).
    - ``SL`` is multiplied by ``f_L`` for ``l > l_opt``.
    - Work: ``W = -F_active v / m`` with ``F_active`` clipped at 0; lengthening
      (negative) work is counted only if ``include_negative_work`` (2003), not in 2010.
    - Clamps (OpenSim): if the total is negative, ``SL`` is raised to make it 0;
      then ``AM + SL`` is raised to ``min_heat_rate_w_per_kg``.

    The defaults follow OpenSim's ``Umberger2010MuscleMetabolicsProbe`` except
    ``include_negative_work``: OpenSim defaults to the 2003 treatment (True); here
    the default is the published 2010 one (False). OpenSim's
    ``use_Bhargava_recruitment_model`` (default on) replaces ``r`` by the
    excitation-dependent ``u_ST / (u_ST + u_FT)`` of :func:`bhargava2004` (1 at
    zero excitation); set ``bhargava_recruitment=False`` and
    ``forbid_negative_total=False`` for the model exactly as published.

    Args:
        state: Muscle state, fields of shape ``(..., M)``.
        params: Muscle parameters.
        aerobic_scale: ``S``, 1.5 for aerobic and 1.0 for anaerobic conditions.
        include_negative_work: Count lengthening work and use ``alpha_L = 4 alpha_ST``.
        bhargava_recruitment: Use the excitation-dependent slow-twitch fraction.
        forbid_negative_total: Apply the OpenSim non-negative-total clamp.
        min_heat_rate_w_per_kg: Heat rate floor in W/kg of muscle; 0 disables it.

    Returns:
        Per-muscle rates in W, shape ``(..., M)``.
    """
    u = _float(state.excitation)
    xp = _array_module(u)
    a = _like(state.activation, u)
    v = _like(state.fiber_velocity, u)
    l_opt = _like(params.optimal_fiber_length, u)
    l_norm = _like(state.fiber_length, u) / l_opt
    f_l = _like(state.active_force_length, u)
    v_max = _like(params.max_contraction_velocity, u)
    mass = _like(params.mass, u)
    r = _like(params.slow_twitch_fraction, u)
    if bhargava_recruitment:
        u_slow, u_fast = _recruitment(u, r, xp)
        denom = u_slow + u_fast
        ones = xp.ones_like(denom)
        r = xp.where(denom > 0, u_slow / xp.where(denom > 0, denom, ones), ones)

    big_a = xp.where(u > a, u, 0.5 * (u + a))
    stretched = l_norm > 1.0
    h_am = 128.0 * (1.0 - r) + 25.0  # 1.28 %FT + 25
    act_maint = (
        aerobic_scale
        * big_a**0.6
        * xp.where(stretched, 0.4 * h_am + 0.6 * h_am * f_l, h_am)
    )

    v_norm = v / l_opt
    alpha_fast = 153.0 / v_max
    alpha_slow = 100.0 / (v_max / 2.5)  # v_max(ST) = 0.4 v_max(FT)
    slow_term = -alpha_slow * v_norm
    slow_term = xp.clip(slow_term, None, 100.0)
    shortening = (
        aerobic_scale * big_a**2 * (slow_term * r - alpha_fast * v_norm * (1.0 - r))
    )
    alpha_len = (4.0 if include_negative_work else 0.3) * alpha_slow
    lengthening = aerobic_scale * big_a * alpha_len * v_norm
    short = xp.where(v_norm <= 0, shortening, lengthening)
    short = xp.where(stretched, short * f_l, short)

    f_act = _like(state.active_fiber_force, u)
    work = -xp.clip(f_act, 0.0, None) * v / mass
    if not include_negative_work:
        work = xp.where(v <= 0, work, xp.zeros_like(work))

    short, heat = _clamp_total(
        act_maint,
        short,
        work,
        1.0,
        forbid_negative_total=forbid_negative_total,
        min_heat_rate_w_per_kg=min_heat_rate_w_per_kg,
        xp=xp,
    )
    return MuscleEnergyRates(
        activation_maintenance_w=act_maint * mass,
        shortening_w=short * mass,
        mechanical_w=work * mass,
        heat_w=heat * mass,
        total_w=(heat + work) * mass,
    )


def _maintenance_length_factor(l_norm: Any, xp: Any) -> Any:
    """Bhargava et al. (2004) maintenance-heat length dependence ``g(l / l_opt)``.

    Piecewise linear through (0, 0.5), (0.5, 0.5), (1, 1), (1.5, 0), (2, 0), constant
    outside.
    """
    rising = xp.clip(l_norm, 0.5, None)
    falling = xp.clip(3.0 - 2.0 * l_norm, 0.0, None)
    return xp.where(l_norm <= 1.0, rising, falling)


def bhargava2004(
    state: MuscleState,
    params: MuscleParameters,
    *,
    force_dependent_shortening: bool = False,
    include_negative_work: bool = True,
    forbid_negative_total: bool = True,
    min_heat_rate_w_per_kg: float = MIN_HEAT_RATE_W_PER_KG,
) -> MuscleEnergyRates:
    """Bhargava, Pandy & Anderson (2004) muscle energetics.

    With orderly recruitment ``u_ST = r sin(pi u / 2)``,
    ``u_FT = (1 - r)(1 - cos(pi u / 2))``, muscle mass ``m``:

    - Activation: ``A = m phi (40 u_ST + 133 u_FT)`` with decay ``phi = 1``.
    - Maintenance: ``M = m g(l / l_opt) (74 u_ST + 111 u_FT)``.
    - Shortening: ``S = -alpha v`` with ``F = F_active + F_passive``.
      Default (OpenSim): ``alpha = 0.25 F`` for ``v <= 0`` and 0 for ``v > 0``.
      ``force_dependent_shortening``: ``alpha = 0.16 F_iso + 0.18 F`` for ``v <= 0``
      and ``0.157 F`` for ``v > 0``, ``F_iso = a f_L F_max`` (the paper's form).
    - Work: ``W = -F_active v``; lengthening work counted if ``include_negative_work``.
    - Clamps (OpenSim): if the total is negative, ``S`` is raised to make it 0; then
      ``A + M + S`` is raised to ``min_heat_rate_w_per_kg * m``.

    The defaults are those of OpenSim's ``Bhargava2004MuscleMetabolicsProbe``, which
    deviates from the paper by fixing the activation-heat decay ``phi`` to 1 and, by
    default, using the constant shortening coefficient. The probe's whole-body basal
    term is not included; pass it to :func:`integrate_metabolics`.

    Args:
        state: Muscle state, fields of shape ``(..., M)``.
        params: Muscle parameters (``max_contraction_velocity`` is unused).
        force_dependent_shortening: Use the paper's force-dependent coefficient.
        include_negative_work: Count lengthening (negative) mechanical work.
        forbid_negative_total: Apply the OpenSim non-negative-total clamp.
        min_heat_rate_w_per_kg: Heat rate floor in W/kg of muscle; 0 disables it.

    Returns:
        Per-muscle rates in W, shape ``(..., M)``.
    """
    u = _float(state.excitation)
    xp = _array_module(u)
    a = _like(state.activation, u)
    v = _like(state.fiber_velocity, u)
    l_norm = _like(state.fiber_length, u) / _like(params.optimal_fiber_length, u)
    mass = _like(params.mass, u)
    slow = _like(params.slow_twitch_fraction, u)
    u_slow, u_fast = _recruitment(u, slow, xp)

    activation = mass * (40.0 * u_slow + 133.0 * u_fast)
    maintenance = (
        mass * _maintenance_length_factor(l_norm, xp) * (74.0 * u_slow + 111.0 * u_fast)
    )

    f_act = _like(state.active_fiber_force, u)
    f_total = f_act + _like(state.passive_fiber_force, u)
    if force_dependent_shortening:
        f_iso = (
            a
            * _like(state.active_force_length, u)
            * _like(params.max_isometric_force, u)
        )
        alpha = xp.where(v <= 0, 0.16 * f_iso + 0.18 * f_total, 0.157 * f_total)
    else:
        alpha = xp.where(v <= 0, 0.25 * f_total, xp.zeros_like(f_total))
    short = -alpha * v
    work = -f_act * v
    if not include_negative_work:
        work = xp.where(v <= 0, work, xp.zeros_like(work))

    act_maint = activation + maintenance
    short, heat = _clamp_total(
        act_maint,
        short,
        work,
        mass,
        forbid_negative_total=forbid_negative_total,
        min_heat_rate_w_per_kg=min_heat_rate_w_per_kg,
        xp=xp,
    )
    return MuscleEnergyRates(
        activation_maintenance_w=act_maint,
        shortening_w=short,
        mechanical_w=work,
        heat_w=heat,
        total_w=heat + work,
    )


def integrate_metabolics(
    rates: MuscleEnergyRates,
    dt: float,
    body_mass_kg: Any,
    distance_m: Any,
    *,
    basal_w_per_kg: float,
    standing_w_per_kg: float,
) -> MetabolicOutput:
    """Integrate per-step muscle rates over a trajectory.

    Each step is held for *dt* (rectangle rule): ``E = dt sum_t sum_m P_tm``. Gross
    energy adds ``basal_w_per_kg * body_mass * T dt``; net subtracts
    ``standing_w_per_kg * body_mass * T dt`` from gross. With
    ``standing_w_per_kg == basal_w_per_kg``, net is the muscle energy alone.

    Args:
        rates: Per-muscle rates in W, fields of shape ``(..., T, M)``.
        dt: Step duration in s.
        body_mass_kg: Body mass in kg, scalar or shape ``(...)``.
        distance_m: Distance travelled over the trajectory in m, scalar or ``(...)``.
        basal_w_per_kg: Whole-body rate added for gross energy, in W/kg of body mass
            (OpenSim's probes use :data:`UMBERGER2003_BASAL_W_PER_KG`; 0 for muscles
            only).
        standing_w_per_kg: Rate subtracted from gross for net energy, in W/kg of body
            mass (e.g. a measured quiet-standing rate).

    Returns:
        Energies in J, powers in W/kg of body mass, costs of transport in
        J/(kg m), shape ``(...)``.
    """
    total = _float(rates.total_w)
    n_steps = total.shape[-2]
    duration = n_steps * dt
    work = rates.mechanical_w.sum(-1).sum(-1) * dt
    heat = rates.heat_w.sum(-1).sum(-1) * dt
    muscle = total.sum(-1).sum(-1) * dt
    mass = _like(body_mass_kg, total)
    distance = _like(distance_m, total)
    gross = muscle + basal_w_per_kg * mass * duration
    net = gross - standing_w_per_kg * mass * duration

    def cost(energy: Any) -> EnergyCost:
        return EnergyCost(
            energy_j=energy,
            power_w_per_kg=energy / (mass * duration),
            cot_j_per_kg_m=energy / (mass * distance),
        )

    return MetabolicOutput(
        duration_s=duration,
        mechanical_work_j=work,
        heat_j=heat,
        muscle_energy_j=muscle,
        gross=cost(gross),
        net=cost(net),
    )


def mujoco_muscle_inputs(
    model: Any,
    data: Any,
    *,
    actuator_ids: Sequence[int] | None = None,
    slow_twitch_fraction: Any = OPENSIM_SLOW_TWITCH_FRACTION,
    specific_tension_pa: float = SPECIFIC_TENSION_PA,
    density_kg_m3: float = MUSCLE_DENSITY_KG_M3,
    energy: EnergyModelCfg | None = None,
) -> tuple[MuscleState, MuscleParameters]:
    """Muscle state and parameters of native MuJoCo muscles at the current step.

    MuJoCo's muscle has a rigid tendon and no pennation, so the whole length change
    is fiber. Following MuJoCo's muscle model, with ``(r0, r1) = gainprm[0:2]`` the
    operating range of normalised length and ``(L_min, L_max)`` the actuator
    ``lengthrange``:

    - optimal fiber length ``L0 = (L_max - L_min) / (r1 - r0)`` (m);
    - tendon length ``L_T = L_min - r0 L0`` (m);
    - fiber length ``actuator_length - L_T`` (m), normalised ``(actuator_length - L_T) / L0``;
    - fiber velocity ``actuator_velocity`` (m/s, positive when lengthening);
    - ``F_max = gainprm[2]``, or ``scale / acc0`` when ``gainprm[2] < 0``
      (``scale = gainprm[3]``); ``max_contraction_velocity = gainprm[6]`` (L0/s).

    Active force is ``-gain * act`` and passive force ``-bias``, from
    ``mujoco.mju_muscleGain`` / ``mju_muscleBias`` (MuJoCo's forces are negative in
    tension); ``f_L`` is the gain at zero velocity over ``-F_max``. Excitation is
    ``ctrl`` clipped to ``[0, 1]``. Requires ``mj_forward`` (or a step) first.

    Elastic-tendon muscles (:mod:`myosuite.physics.elastic_muscle`) report their own
    fiber state instead (:func:`~myosuite.physics.elastic_muscle.fiber_state`): fiber
    length from the muscle state, velocity from the force equilibrium, forces along the
    fiber, and their own ``F_max``, ``l_opt`` and ``v_max``.

    Args:
        model: Compiled ``mujoco.MjModel``.
        data: ``mujoco.MjData`` after ``mj_forward``.
        actuator_ids: Muscle actuator indices; default all muscle-gain and elastic
            muscle actuators.
        slow_twitch_fraction: Slow-twitch fraction, scalar or ``(M,)``.
        specific_tension_pa: Specific tension for :func:`muscle_mass`, in Pa.
        density_kg_m3: Muscle density for :func:`muscle_mass`, in kg/m^3.
        energy: Energy-model options for the muscle masses (:func:`muscle_masses`;
            body mass ``mj_getTotalmass``) and the measured slow-twitch fractions,
            which replace *slow_twitch_fraction* where they exist.

    Returns:
        ``(state, params)`` as NumPy float64 arrays of shape ``(M,)``.
    """
    import mujoco  # noqa: PLC0415

    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    elastic_mask = em.elastic_actuator_mask(model)
    if actuator_ids is None:
        ids = np.flatnonzero(
            (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) | elastic_mask
        )
    else:
        ids = np.asarray(actuator_ids, dtype=int)
    all_ids, elastic = ids, elastic_mask[ids]
    ids = ids[~elastic]
    slow_twitch = np.broadcast_to(
        np.asarray(slow_twitch_fraction, dtype=float), all_ids.shape
    ).copy()
    gain_prm = model.actuator_gainprm[ids, :9]
    bias_prm = model.actuator_biasprm[ids, :9]
    length_range = model.actuator_lengthrange[ids]
    acc0 = model.actuator_acc0[ids]
    length = data.actuator_length[ids]
    velocity = data.actuator_velocity[ids]
    activation = data.act[model.actuator_actadr[ids] + model.actuator_actnum[ids] - 1]

    l_opt = (length_range[:, 1] - length_range[:, 0]) / (
        gain_prm[:, 1] - gain_prm[:, 0]
    )
    l_tendon = length_range[:, 0] - gain_prm[:, 0] * l_opt
    with np.errstate(divide="ignore", invalid="ignore"):  # unused branch of np.where
        f_max = np.where(gain_prm[:, 2] > 0, gain_prm[:, 2], gain_prm[:, 3] / acc0)

    gain = np.empty(len(ids))
    gain_iso = np.empty(len(ids))
    bias = np.empty(len(ids))
    for k in range(len(ids)):
        lr = np.ascontiguousarray(length_range[k])
        gp = np.ascontiguousarray(gain_prm[k])
        gain[k] = mujoco.mju_muscleGain(length[k], velocity[k], lr, acc0[k], gp)
        gain_iso[k] = mujoco.mju_muscleGain(length[k], 0.0, lr, acc0[k], gp)
        bias[k] = mujoco.mju_muscleBias(
            length[k], lr, acc0[k], np.ascontiguousarray(bias_prm[k])
        )

    state = MuscleState(
        excitation=np.clip(data.ctrl[ids], 0.0, 1.0),
        activation=np.asarray(activation, dtype=float),
        fiber_length=length - l_tendon,
        fiber_velocity=np.asarray(velocity, dtype=float),
        active_fiber_force=-gain * activation,
        passive_fiber_force=-bias,
        active_force_length=-gain_iso / f_max,
    )
    params = MuscleParameters(
        max_isometric_force=f_max,
        optimal_fiber_length=l_opt,
        max_contraction_velocity=gain_prm[:, 6].copy(),
        slow_twitch_fraction=slow_twitch[~elastic],
        mass=muscle_mass(
            f_max,
            l_opt,
            specific_tension_pa=specific_tension_pa,
            density_kg_m3=density_kg_m3,
        ),
    )
    if elastic.any():
        state, params = _with_elastic_muscles(
            model,
            data,
            all_ids,
            elastic,
            state,
            params,
            slow_twitch,
            specific_tension_pa,
            density_kg_m3,
        )
    if energy is not None and energy != EnergyModelCfg():
        names = [model.actuator(int(i)).name for i in all_ids]
        mass = muscle_masses(
            names,
            params.max_isometric_force,
            params.optimal_fiber_length,
            mujoco.mj_getTotalmass(model),
            energy,
            specific_tension_pa=specific_tension_pa,
            density_kg_m3=density_kg_m3,
        )
        slow = params.slow_twitch_fraction
        if energy.slow_twitch != "uniform":
            fixed = slow_twitch_fractions(names, energy, default=np.nan)
            slow = np.where(np.isnan(fixed), slow, fixed)
        params = dataclasses.replace(params, mass=mass, slow_twitch_fraction=slow)
    return state, params


def _with_elastic_muscles(
    model: Any,
    data: Any,
    ids: np.ndarray,
    elastic: np.ndarray,
    state: MuscleState,
    params: MuscleParameters,
    slow_twitch: np.ndarray,
    specific_tension_pa: float,
    density_kg_m3: float,
) -> tuple[MuscleState, MuscleParameters]:
    """Merge the elastic muscles' own fiber state into the native-muscle inputs."""
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    fs = em.fiber_state(model, data, ids[elastic])
    p = fs.params

    def merge(native: np.ndarray, own: np.ndarray) -> np.ndarray:
        out = np.empty(len(ids))
        out[~elastic], out[elastic] = native, own
        return out

    state = MuscleState(
        excitation=np.clip(data.ctrl[ids], 0.0, 1.0),
        activation=merge(state.activation, fs.activation),
        fiber_length=merge(state.fiber_length, fs.fiber_length),
        fiber_velocity=merge(state.fiber_velocity, fs.fiber_velocity),
        active_fiber_force=merge(state.active_fiber_force, fs.active_fiber_force),
        passive_fiber_force=merge(state.passive_fiber_force, fs.passive_fiber_force),
        active_force_length=merge(state.active_force_length, fs.active_force_length),
    )
    f_max = merge(params.max_isometric_force, p.f_max)
    l_opt = merge(params.optimal_fiber_length, p.l_opt)
    params = MuscleParameters(
        max_isometric_force=f_max,
        optimal_fiber_length=l_opt,
        max_contraction_velocity=merge(params.max_contraction_velocity, p.v_max),
        slow_twitch_fraction=slow_twitch,
        mass=muscle_mass(
            f_max,
            l_opt,
            specific_tension_pa=specific_tension_pa,
            density_kg_m3=density_kg_m3,
        ),
    )
    return state, params
