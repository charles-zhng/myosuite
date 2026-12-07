# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.6: elastic-tendon muscles with their OpenSim parameters.

Every muscle with valid OpenSim parameters (:func:`~.data.opensim_params.load_muscle_params`)
from a source listed in ``cfg.elastic_muscle_sources`` (default: the legs, Rajagopal 2016)
becomes the De Groote elastic-tendon actuator of :mod:`myosuite.physics.elastic_muscle`;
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

Curve shapes are De Groote's. The per-muscle data choices: passive fibre strain at one
normalised force 0.7 and tendon strain 0.049, the Millard values every Rajagopal muscle
uses; the pennation clamp is the module default ``acos(0.1)``, which equals Rajagopal's
``maximum_pennation_angle``. De Groote's eccentric plateau (1.8) and active force-length
width are fixed by the curve constants and differ from Rajagopal's Millard curves (1.4).
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.physics import elastic_muscle as em

MILLARD_PASSIVE_FIBER_STRAIN = 0.7
"""``FiberForceLengthCurve.strain_at_one_norm_force`` of the Millard source models."""
MILLARD_TENDON_STRAIN = 0.049
"""``TendonForceLengthCurve.strain_at_one_norm_force`` of the Millard source models."""
NEVER_CONVERT = frozenset({"second_hand"})
"""Sources whose parameters are placeholders (the hand intrinsics carry FDS2's values)."""
ALWAYS_RIGID = 1e9
"""``rigid_tendon_ratio_cutoff`` of muscles whose source ignores tendon compliance."""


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
        ``(length_ratio, force_ratio)``, ones when ``cfg`` has neither scales nor
        strength factors.
    """
    ones = np.ones(len(names))
    if cfg.scales is None and cfg.strength_factors is None:
        return ones, ones.copy()
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
    )

    ref_cfg = dataclasses.replace(
        cfg, scales=None, strength_factors=None, enable_elastic_muscles=False
    )
    ref = _compile(build_fullbody_v2_spec(ref_cfg))
    a = np.array([model.actuator(n).id for n in names])
    b = np.array([ref.actuator(n).id for n in names])
    length = model.actuator_lengthrange[a].sum(1) / ref.actuator_lengthrange[b].sum(1)
    force = _peak_force(model)[a] / _peak_force(ref)[b]
    return length, force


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
        load_muscle_params,
    )

    sources = set(cfg.elastic_muscle_sources)
    refused = sources & NEVER_CONVERT
    if refused:
        raise ValueError(f"elastic_muscle_sources {sorted(refused)} hold placeholders")
    model = _compile(spec)
    osim = load_muscle_params(model)
    src = np.array([s.split(":", 1)[0] for s in osim.source])
    ids = np.flatnonzero(osim.valid & np.isin(src, sorted(sources)))
    names = [osim.names[i] for i in ids]
    if not names:
        return names, None
    fields = ("f_max", "l_opt", "l_ts", "alpha_0", "v_max", "tau_act", "tau_deact")
    missing = [
        names[k]
        for k in range(len(ids))
        if any(
            not np.isfinite(getattr(osim, f)[ids[k]])
            for f in (*fields, "fiber_damping")
        )
    ]
    if missing:
        raise ValueError(
            f"missing OpenSim parameters (e.g. fiber_damping) for {missing}"
        )
    length, force = scaling_ratios(model, cfg, names)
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
        tendon_strain=MILLARD_TENDON_STRAIN,
        passive_fiber_strain=MILLARD_PASSIVE_FIBER_STRAIN,
    )
    return names, params


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Convert the muscles with OpenSim parameters to elastic-tendon muscles.

    Idempotent: muscles that are already elastic are not native muscles any more, so
    the loader skips them. Compile the result with
    :func:`myosuite.physics.elastic_muscle.compile_spec` when CPU callbacks may be
    installed in the process.

    Args:
        spec: Scaled spec, edited in place.
        cfg: Builder config.

    Returns:
        *spec*.
    """
    names, params = elastic_params(spec, cfg)
    if params is not None:
        em.convert_spec_muscles(spec, names, params)
    return spec
