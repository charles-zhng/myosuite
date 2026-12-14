# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.6: elastic-tendon muscles with their OpenSim parameters.

Every muscle with valid OpenSim parameters (:func:`~.data.opensim_params.load_muscle_params`)
from a source listed in ``cfg.elastic_muscle_sources`` (default: the legs, Rajagopal 2016)
becomes the Millard elastic-tendon actuator of :mod:`myosuite.physics.elastic_muscle`;
the others stay native MuJoCo muscles. The arm (MoBL-ARMS) and torso (Christophy 2012)
parameters do not match myo_sim's paths and have not passed an isometric-torque check,
and ``second_hand``'s intrinsic finger muscles carry placeholder parameters, which this
pass refuses. A muscle the
source model marks ``ignore_tendon_compliance`` takes the rigid-tendon branch
(``rigid_tendon_ratio_cutoff`` set above any ``l_ts / l_opt``), as does any muscle with
``l_ts / l_opt < 1`` (the module default).

The pass runs after scaling. Body scaling multiplies each native muscle's
``lengthrange`` by its musculotendon-length ratio and strength factors multiply its
peak force, so ``l_opt`` and ``l_ts`` take the first ratio and ``F_max`` the second,
both read against the same build without scales or strength factors (OpenSim's scale
tool scales ``l_opt`` and ``l_ts`` the same way).

Curves are Millard 2012's (:mod:`myosuite.physics.elastic_muscle`), with every curve
parameter read per muscle from the source table (``data/opensim_params.load_curve_params``;
Rajagopal 2016 widens the active force-length curve to 0.25-1.9 and sets its minimum to
0). The pennation clamp is the module default ``acos(0.1)``, OpenSim's
``maximum_pennation_angle`` default, which Rajagopal does not override.
"""

from __future__ import annotations


import dataclasses

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.physics import elastic_muscle as em

NEVER_CONVERT = frozenset({"second_hand"})
"""Sources whose parameters are placeholders (the hand intrinsics carry FDS2's values)."""
ALWAYS_RIGID = 1e9
"""``rigid_tendon_ratio_cutoff`` of muscles whose source ignores tendon compliance."""
COMPLIANT_TRICEPS_SURAE: tuple[tuple[str, float], ...] = (
    ("gasmed", 0.10),
    ("gaslat", 0.10),
    ("soleus", 0.10),
)
"""``cfg.elastic_tendon_strain`` of a more compliant Achilles tendon (strain 10 % at peak
isometric force instead of 0.049). With measured calf activation on the walking clip it
raises the gastrocnemius and soleus peak tendon strain from about 2.3 % to 4.1-4.4 %
(free Achilles tendon in walking: 4.6 %, Lichtwark & Wilson 2006) and brings the
soleus fascicle range in running to the measured one (Bohm et al. 2023); fitted on the
unscaled peak forces, see ``scripts/score_fascicles.py``."""


def _compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
    return em.compile_spec(spec.copy())


def _peak_force(model: mujoco.MjModel) -> np.ndarray:
    force = np.array(model.actuator_gainprm[:, 2], dtype=float)
    auto = force < 0
    force[auto] = model.actuator_gainprm[auto, 3] / np.maximum(
        model.actuator_acc0[auto], mujoco.mjMINVAL
    )
    return force


def scaling_ratios(
    model: mujoco.MjModel, cfg: FullbodyV2SpecConfig, names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Length and peak-force ratios of the named native muscles from scaling.

    Args:
        model: The scaled native model (this pass's input, compiled).
        cfg: Its config.
        names: Actuator names.

    Returns:
        ``(length_ratio, force_ratio)``, ones when ``cfg`` has no scales, total
        mass, strength calibration or strength factors.
    """
    ones = np.ones(len(names))
    subject = (
        cfg.scales,
        cfg.total_mass,
        cfg.strength_calibration,
        cfg.strength_factors,
        cfg.strength_scale,
    )
    if all(v is None for v in subject):
        return ones, ones.copy()
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
        unscaled_config,
    )

    ref_cfg = dataclasses.replace(
        unscaled_config(cfg),
        tendon_slack_shifts=None,
        max_velocity_factors=None,
        passive_strain_shifts=None,
    )
    ref = _compile(build_fullbody_v2_spec(ref_cfg))
    a = np.array([model.actuator(n).id for n in names])
    b = np.array([ref.actuator(n).id for n in names])
    length = model.actuator_lengthrange[a].sum(1) / ref.actuator_lengthrange[b].sum(1)
    force = _peak_force(model)[a] / _peak_force(ref)[b]
    return length, force


def tendon_strain_overrides(
    names: list[str], strain: np.ndarray, overrides: tuple[tuple[str, float], ...]
) -> np.ndarray:
    """Tendon strains at peak force with *overrides* applied to both sides.

    Args:
        names: Actuator names (``<muscle>_r`` / ``<muscle>_l``).
        strain: Their source strains.
        overrides: ``(muscle without side suffix, strain)`` pairs.

    Returns:
        A copy of *strain* with the overridden entries.

    Raises:
        ValueError: If an override names no converted muscle.
    """
    out = np.array(strain, dtype=float)
    base = [n[:-2] if n.endswith(("_r", "_l")) else n for n in names]
    for muscle, value in overrides:
        hit = [i for i, b in enumerate(base) if b == muscle]
        if not hit:
            raise ValueError(
                f"elastic_tendon_strain names no elastic muscle: {muscle!r}"
            )
        out[hit] = value
    return out


def elastic_params(
    spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig
) -> tuple[list[str], em.ElasticMuscleParams | None]:
    """Names and parameters of the muscles this pass converts.

    Args:
        spec: Native (scaled) spec.
        cfg: Builder config.

    Returns:
        Actuator names and their elastic-muscle parameters (``None`` if there are none).
    """
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_curve_params,
        load_muscle_params,
    )

    sources = set(cfg.elastic_muscle_sources)
    refused = sources & NEVER_CONVERT
    if refused:
        raise ValueError(f"elastic_muscle_sources {sorted(refused)} hold placeholders")
    model = _compile(spec)
    osim = load_muscle_params(model, only_sources=sorted(sources))
    src = np.array([s.split(":", 1)[0] for s in osim.source])
    ids = np.flatnonzero(osim.valid & np.isin(src, sorted(sources)))
    names = [osim.names[i] for i in ids]
    if not names:
        return names, None
    fields = ("f_max", "l_opt", "l_ts", "alpha_0", "v_max", "tau_act", "tau_deact")
    curves = load_curve_params([osim.source[i] for i in ids])
    missing = [
        names[k]
        for k in range(len(ids))
        if any(
            not np.isfinite(getattr(osim, f)[ids[k]])
            for f in (*fields, "fiber_damping")
        )
        or any(not np.isfinite(v[k]) for v in curves.values())
    ]
    if missing:
        raise ValueError(
            f"missing OpenSim parameters (e.g. fiber_damping, curves) for {missing}"
        )
    length, force = scaling_ratios(model, cfg, names)
    curves["tendon_strain"] = tendon_strain_overrides(
        names, curves["tendon_strain"], cfg.elastic_tendon_strain
    )
    params = em.ElasticMuscleParams.create(
        f_max=osim.f_max[ids] * force,
        l_opt=osim.l_opt[ids] * length,
        l_ts=osim.l_ts[ids] * length,
        alpha_0=osim.alpha_0[ids],
        v_max=osim.v_max[ids],
        tau_act=osim.tau_act[ids],
        tau_deact=osim.tau_deact[ids],
        fiber_damping=osim.fiber_damping[ids],
        rigid_tendon_ratio_cutoff=np.where(osim.rigid_tendon[ids], ALWAYS_RIGID, 1.0),
        substeps=cfg.elastic_muscle_substeps,
        **curves,
    )
    return names, params


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Convert the muscles with OpenSim parameters to elastic-tendon muscles.

    Idempotent: muscles that are already elastic are not native muscles any more, so
    the loader skips them. On a spec whose gastrocnemii already run over the femoral
    condyles (``fix_gastrocnemius_condyles``) their slack offsets are added back
    (:func:`~myosuite.core.fullbody_v2.knee_geometry.slack_offsets`). Compile the result with
    :func:`myosuite.physics.elastic_muscle.compile_spec` when CPU callbacks may be
    installed in the process.

    Args:
        spec: Scaled spec, edited in place.
        cfg: Builder config.

    Returns:
        *spec*.
    """
    if cfg.enable_deep_hip_rotators:
        from myosuite.core.fullbody_v2 import deep_hip_rotators  # noqa: PLC0415

        deep_hip_rotators.convert_elastic(spec, cfg)
    names, params = elastic_params(spec, cfg)
    if params is not None:
        em.convert_spec_muscles(spec, names, params)
    if cfg.fix_gastrocnemius_condyles:
        from myosuite.core.fullbody_v2 import knee_geometry  # noqa: PLC0415

        offsets = knee_geometry.slack_offsets(spec)
        knee_geometry.shift_slack(
            spec, {n: dl for n, dl in offsets.items() if n in names}
        )
    return spec
