# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Spec builder of ``myofullbody_v2``: myo_sim's ``myofullbody`` plus ordered passes.

A pass is a module of this package exposing
``apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec``. It
reads only *cfg*, edits only *spec* (or returns a replacement), and is
idempotent. :data:`PASSES` lists every pass in build order with the config
toggles that enable it; the builder imports a pass module only when one of its
toggles is on, and raises :class:`PassNotImplementedError` if that module does
not exist yet. Adding a pass therefore means adding its module under the name
listed here; a new pass not in the plan adds one :data:`PASSES` line.

Build order:

1. load ``myo_sim.load_spec("myofullbody")``;
2. remove the fingers unless ``enable_fingers`` (as the mimic task does);
3. :data:`PASSES` before scaling (defect fixes, then geometry and anatomy);
4. subject scaling (``scales``, ``total_mass``), the operating-range refit
   (``length_refit``) and muscle strength (``strength_calibration``'s
   multipliers, ``strength_factors``, then ``strength_scale``), each applied once;
5. :data:`PASSES` after scaling (muscle models that read scaled parameters);
6. optimal fiber length factors (``optimal_length_factors``), on the final
   native or elastic muscles;
7. tendon slack shifts, speed factors and passive strain shifts
   (``strength_calibration``'s, combined with ``tendon_slack_shifts``,
   ``max_velocity_factors`` and ``passive_strain_shifts``);
8. the solver options (:mod:`~myosuite.core.fullbody_v2.solver`).
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import solver
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.model_builder import cached_spec

BASE_MODEL = "myofullbody"
"""The myo_sim model ``v2`` is built from."""

PassFn = Callable[[mujoco.MjSpec, FullbodyV2SpecConfig], mujoco.MjSpec]


class PassNotImplementedError(NotImplementedError):
    """A config enables a pass whose module does not exist yet."""


@dataclass(frozen=True)
class PassEntry:
    """One spec pass in the build order.

    Attributes:
        module: Module name inside :mod:`myosuite.core.fullbody_v2`.
        toggles: Config fields that enable the pass (any of them).
        after_scaling: Run after subject scaling and strength factors.
        reads_muscle_model: A pass before scaling that reads a field of
            :data:`MUSCLE_MODEL_FIELDS`.
    """

    module: str
    toggles: tuple[str, ...]
    after_scaling: bool = False
    reads_muscle_model: bool = False


PASSES: tuple[PassEntry, ...] = (
    PassEntry("anatomy_fingers", ("fix_hands",)),
    PassEntry("inertia", ("fix_phantom_inertia",)),
    PassEntry("symmetry", ("fix_symmetry",)),
    PassEntry("couplings", ("fix_couplings",)),
    PassEntry("wrapping", ("enable_v4_wraps",)),
    PassEntry("quadriceps_path", ("fix_quadriceps_tendon_path",)),
    PassEntry(
        "ligaments",
        (
            "enable_ligaments",
            "enable_knee_capsule",
            "enable_hip_capsule",
            "fix_hip_capsule",
        ),
    ),
    PassEntry("deep_hip_rotators", ("enable_deep_hip_rotators",)),
    PassEntry("contacts", ("enable_elliptic_contacts",)),
    PassEntry(
        "anatomy_midfoot_neck",
        (
            "enable_midfoot",
            "enable_neck",
            "fix_toe_axis",
            "fix_toe_range",
            "fix_windlass_pulley",
            "fix_forefoot_contacts",
        ),
    ),
    PassEntry("heel_pad", ("enable_heel_pad",)),
    PassEntry("anatomy_spine", ("enable_flexible_spine", "fix_lumbar_range")),
    PassEntry("thoracic_spine", ("enable_thoracic_spine",)),
    PassEntry("leg_inertia", ("enable_leg_inertia",)),
    PassEntry("arm_inertia", ("enable_arm_inertia",)),
    PassEntry("trunk_mass", ("fix_trunk_mass",)),
    PassEntry("trunk_com", ("fix_trunk_com",)),
    PassEntry("muscle_params", ("enable_muscle_params",)),
    PassEntry("wrist_wraps", ("fix_wrist_wraps",)),
    PassEntry("trunk_muscles", ("fix_trunk_muscle_paths",)),
    PassEntry("thoracic_erectors", ("fix_thoracic_erector_paths",)),
    PassEntry("thoracic_extensors", ("enable_thoracic_extensors",)),
    PassEntry("iliocostalis_spinalis", ("enable_iliocostalis_spinalis",)),
    PassEntry("clavicle_length", ("fix_clavicle_length",)),
    PassEntry("shoulder_fibres", ("fix_shoulder_fibre_lengths",)),
    PassEntry("wrist_range", ("fix_wrist_range",)),
    PassEntry(
        "leg_architecture",
        ("enable_opensim_leg_architecture",),
        reads_muscle_model=True,
    ),
    PassEntry("sensors", ("enable_jrf_sensors",)),
    PassEntry("flex_pads", ("enable_flex_pads",)),
    PassEntry("scapula_glide", ("enable_scapula_glide",)),
    PassEntry("foot_intrinsics", ("enable_foot_intrinsics",), reads_muscle_model=True),
    PassEntry("passive_params", ("segment_passive_params",), after_scaling=True),
    PassEntry("shoulder_damping", ("fix_shoulder_damping",), after_scaling=True),
    PassEntry("elastic_muscles", ("enable_elastic_muscles",), after_scaling=True),
    PassEntry(
        "hip_extensor_passive", ("fix_hip_extensor_passive",), after_scaling=True
    ),
    PassEntry("vasti_tendon", ("fix_vasti_tendon_strain",), after_scaling=True),
    PassEntry("toe_flexors", ("fix_toe_flexor_strength",), after_scaling=True),
    PassEntry("knee_geometry", ("fix_gastrocnemius_condyles",), after_scaling=True),
    PassEntry("calf_slack", ("fix_calf_slack",), after_scaling=True),
    PassEntry("spine_passive", ("fix_spine_passive",), after_scaling=True),
    PassEntry("trunk_pcsa", ("fix_trunk_pcsa",), after_scaling=True),
    PassEntry("back_muscle_area", ("fix_back_muscle_area",), after_scaling=True),
    PassEntry("toe_passive", ("fix_toe_passive_moment",), after_scaling=True),
)
"""Every toggled pass, in build order."""

OPTIONAL_PASSES: tuple[PassEntry, ...] = ()
"""Passes whose toggle is already served by the base model (none: the P2.9 hand
pass is ``fix_hands`` in :data:`PASSES`, a no-op without ``enable_fingers``)."""

STRENGTH_FIELDS: tuple[str, ...] = (
    "scales",
    "total_mass",
    "length_refit",
    "strength_calibration",
    "strength_factors",
    "strength_scale",
    "optimal_length_factors",
    "tendon_slack_shifts",
    "max_velocity_factors",
    "passive_strain_shifts",
)
"""Fields that act from subject scaling on; no pass before scaling reads them."""

MUSCLE_MODEL_FIELDS: tuple[str, ...] = (
    "enable_elastic_muscles",
    "fix_hip_extensor_passive",
    "fix_vasti_tendon_strain",
    "fix_toe_flexor_strength",
    "fix_gastrocnemius_condyles",
    "fix_calf_slack",
    "fix_trunk_pcsa",
    "fix_back_muscle_area",
)
"""Toggles of passes after scaling, which the reference bodies of a build turn off
(:func:`unscaled_config`); before scaling only the passes marked
``reads_muscle_model`` read them."""


def _load_pass(entry: PassEntry, required: bool) -> PassFn | None:
    name = f"{__package__}.{entry.module}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as err:
        if err.name != name:
            raise
        if not required:
            return None
        raise PassNotImplementedError(
            f"{' / '.join(entry.toggles)} enables pass {entry.module!r}, but "
            f"{name} does not exist yet; turn the toggle off"
        ) from err
    return module.apply


def enabled_passes(cfg: FullbodyV2SpecConfig) -> list[tuple[PassEntry, PassFn]]:
    """The passes *cfg* enables, in build order.

    Raises:
        PassNotImplementedError: If an enabled pass has no module yet.
    """
    passes = []
    for entry in (*OPTIONAL_PASSES, *PASSES):
        if any(getattr(cfg, t) for t in entry.toggles):
            fn = _load_pass(entry, required=entry not in OPTIONAL_PASSES)
            if fn is not None:
                passes.append((entry, fn))
    return passes


def remove_fingers(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Delete the finger joints, muscles and tendons, as the mimic full body does.

    Uses the MuscleMimic finger lists translated to myo_sim names, so the result
    has the same joints, actuators and tendons as
    ``build_native_mimic_fullbody_spec(disable_fingers=True)``.

    Args:
        spec: Uncompiled myo_sim full-body spec, edited in place.

    Returns:
        *spec*.
    """
    from myosuite.integrations.musclemimic.fullbody_model import (  # noqa: PLC0415
        remove_fingers as remove_mimic_fingers,
    )

    return remove_mimic_fingers(spec)


def unscaled_config(cfg: FullbodyV2SpecConfig) -> FullbodyV2SpecConfig:
    """*cfg* without subject scaling, strength or refit: the native reference body.

    Its muscles are rigid, so the elastic-only passive-curve shifts are dropped too.
    """
    return dataclasses.replace(
        cfg,
        scales=None,
        total_mass=None,
        length_refit=None,
        strength_calibration=None,
        strength_factors=None,
        strength_scale=None,
        enable_elastic_muscles=False,
        fix_hip_extensor_passive=False,
        fix_vasti_tendon_strain=False,
        fix_toe_flexor_strength=False,
        fix_gastrocnemius_condyles=False,
        fix_calf_slack=False,
        fix_trunk_pcsa=False,
        fix_back_muscle_area=False,
        passive_strain_shifts=None,
    )


def _refit_lengths(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    from myo_sim.scaling_checks import fit_length_ranges  # noqa: PLC0415

    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    reference = compile_spec(build_fullbody_v2_spec(unscaled_config(cfg)))
    fitted, _ = fit_length_ranges(spec, reference)
    ranges = {a.name: a.lengthrange for a in fitted.actuators}
    names = cfg.length_refit or ()
    missing = set(names) - set(ranges)
    if missing:
        raise ValueError(f"length_refit names unknown actuators {sorted(missing)}")
    for name in names:
        spec.actuator(name).lengthrange = ranges[name]
    return spec


def _scale(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    if cfg.scales is not None or cfg.total_mass is not None:
        from myosuite.core.body_scaling import scale_spec  # noqa: PLC0415

        spec = scale_spec(spec, cfg.scales, total_mass=cfg.total_mass)
    if cfg.length_refit:
        spec = _refit_lengths(spec, cfg)
    if cfg.strength_calibration is not None:
        from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
            calibration_record,
            variant_strength_factors,
        )
        from myosuite.core.muscle_strength import (  # noqa: PLC0415
            scale_muscle_strength_spec,
        )

        record = calibration_record(cfg)
        spec = scale_muscle_strength_spec(
            spec, variant_strength_factors(record, spec, cfg)
        )
    if cfg.strength_factors is not None:
        from myosuite.core.muscle_strength import (  # noqa: PLC0415
            scale_muscle_strength_spec,
        )

        factors = np.asarray(cfg.strength_factors, dtype=float)
        if factors.shape != (len(spec.actuators),):
            raise ValueError(
                f"strength_factors has {factors.size} entries; the built model "
                f"has {len(spec.actuators)} actuators"
            )
        spec = scale_muscle_strength_spec(spec, factors)
    if cfg.strength_scale is not None:
        from myosuite.core.muscle_strength import (  # noqa: PLC0415
            scale_muscle_strength_spec,
        )

        spec = scale_muscle_strength_spec(spec, float(cfg.strength_scale))
    return spec


def _optimal_lengths(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    if cfg.optimal_length_factors is None:
        return spec
    from myosuite.core.muscle_strength import (  # noqa: PLC0415
        scale_optimal_fiber_length_spec,
    )

    factors = np.asarray(cfg.optimal_length_factors, dtype=float)
    if factors.shape != (len(spec.actuators),):
        raise ValueError(
            f"optimal_length_factors has {factors.size} entries; the built model "
            f"has {len(spec.actuators)} actuators"
        )
    return scale_optimal_fiber_length_spec(spec, factors)


def _muscle_mechanics(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    arrays = {
        f: None if getattr(cfg, f) is None else np.asarray(getattr(cfg, f), float)
        for f in (
            "tendon_slack_shifts",
            "max_velocity_factors",
            "passive_strain_shifts",
        )
    }
    if cfg.strength_calibration is not None:
        from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
            calibration_record,
            variant_mechanics,
        )

        for f, value in variant_mechanics(calibration_record(cfg), spec).items():
            own = arrays[f]
            if own is not None and own.shape != value.shape:
                raise ValueError(
                    f"{f} has {own.size} entries; the built model has {value.size} actuators"
                )
            if own is None:
                arrays[f] = value
            else:
                arrays[f] = value * own if f == "max_velocity_factors" else value + own
    if all(a is None for a in arrays.values()):
        return spec
    from myosuite.core.muscle_strength import (  # noqa: PLC0415
        adjust_muscle_mechanics_spec,
    )

    return adjust_muscle_mechanics_spec(
        spec,
        slack_shifts=arrays["tendon_slack_shifts"],
        velocity_factors=arrays["max_velocity_factors"],
        passive_strain_shifts=arrays["passive_strain_shifts"],
    )


def _with_defaults(
    cfg: FullbodyV2SpecConfig, names: tuple[str, ...]
) -> FullbodyV2SpecConfig:
    defaults: dict[str, Any] = {
        f.name: f.default for f in dataclasses.fields(cfg) if f.name in names
    }
    return dataclasses.replace(cfg, **defaults)


@cached_spec(maxsize=8, min_uses=1)
def pre_scaling_spec(cfg: FullbodyV2SpecConfig, count: int) -> mujoco.MjSpec:
    """The spec after the first *count* passes before scaling that *cfg* enables.

    The passes read only *cfg*, so a build shares this spec with its reference
    bodies (:func:`unscaled_config`, the uncalibrated body of a calibration): the
    caller resets :data:`STRENGTH_FIELDS` to their defaults, and the passes before
    the first one marked ``reads_muscle_model`` run with
    :data:`MUSCLE_MODEL_FIELDS` reset too.

    Args:
        cfg: Builder config, with :data:`STRENGTH_FIELDS` at their defaults.
        count: Number of enabled passes before scaling to apply.

    Returns:
        The partly built, uncompiled spec, private to the caller.
    """
    import myo_sim  # noqa: PLC0415

    passes = [p for p in enabled_passes(cfg) if not p[0].after_scaling]
    shared = next(
        (i for i, (e, _) in enumerate(passes) if e.reads_muscle_model), len(passes)
    )
    plain = _with_defaults(cfg, MUSCLE_MODEL_FIELDS)
    if count > shared:
        start = shared
        spec = pre_scaling_spec(plain, shared)
    elif cfg != plain:
        return pre_scaling_spec(plain, count)
    else:
        start = 0
        spec = myo_sim.load_spec(BASE_MODEL)
        if not cfg.enable_fingers:
            remove_fingers(spec)
    for _, fn in passes[start:count]:
        spec = fn(spec, cfg)
    return spec


@cached_spec(min_uses=1)
def build_fullbody_v2_spec(
    cfg: FullbodyV2SpecConfig | None = None,
) -> mujoco.MjSpec:
    """Build the uncompiled ``myofullbody_v2`` spec of *cfg*.

    Cached per config in a process (see
    :func:`~myosuite.core.model_builder.cached_spec`); every call returns a
    private spec.

    Args:
        cfg: Builder config; ``None`` uses the defaults.

    Returns:
        The edited spec, uncompiled.

    Raises:
        PassNotImplementedError: If *cfg* enables a pass that does not exist yet.
        ValueError: If ``strength_factors`` or ``optimal_length_factors`` does
            not match the actuator count.
    """
    cfg = FullbodyV2SpecConfig() if cfg is None else cfg
    passes = enabled_passes(cfg)
    spec = pre_scaling_spec(
        _with_defaults(cfg, STRENGTH_FIELDS),
        sum(not e.after_scaling for e, _ in passes),
    )
    spec = _scale(spec, cfg)
    for entry, fn in passes:
        if entry.after_scaling:
            spec = fn(spec, cfg)
    spec = _optimal_lengths(spec, cfg)
    spec = _muscle_mechanics(spec, cfg)
    return solver.apply(spec, cfg)
