# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Strength-calibrated ``myofullbody_v2`` variants.

Each variant in ``data/strength_variants.json`` holds peak-force multipliers fitted
to normative human joint strength for one reference person
(``scripts/fullbody_v2/make_strength_variants.py`` regenerates the file). The
multipliers are per strength group, so :func:`strength_variant` expands them to
whatever muscles a config builds:

* ``log k = region scale + group deviation``. A muscle takes its group's
  multiplier; a group the calibration model did not have (hand intrinsics with
  ``enable_fingers``, the neck muscles of ``enable_neck``) takes its region's
  scale. Neck muscles take :data:`NECK_SOURCE_SCALE` unless the variant has a
  ``neck`` region; any other unknown muscle takes the geometric mean of the
  fitted region scales.
* Peak force is scaled (``strength_factors``); optimal fiber lengths keep
  their OpenSim values. Wide variants (``*_wide_*``, fitted by
  ``scripts/fullbody_v2/strength_wide_fit.py`` to torque-angle, torque-velocity
  and passive data) also carry per-group tendon slack shifts, speed factors and
  passive strain shifts (:data:`MECHANICS_FIELDS`); records without those keys
  leave the builder fields at ``None``.
* A record may set single muscles (both sides) apart from their group with
  ``muscle_multipliers``, keyed by the muscle name without side suffix
  (``ref_male_calf_elastic``: soleus and gastrocnemii,
  ``scripts/fullbody_v2/calf_strength_fit.py``).
* A record with ``pcsa_specific_tension`` (``ref_male_pcsa``) has no group
  multipliers: every muscle's peak force becomes the specific tension of its
  region times its measured cross-section
  (:func:`~myosuite.core.fullbody_v2.muscle_pcsa.measured_pcsa`), by actuator
  name, on any body; a muscle without a measured cross-section keeps its force.
* Subject variants also scale the body isotropically to the subject's stature
  (:func:`stature_scales`, relative to the model's 1.70 m).
* Reference-person variants compose with a subject body
  (:mod:`~myosuite.core.fullbody_v2.subject_bodies`): the group multipliers
  multiply the subject body's peak forces, which its ``strength_scale`` has
  already scaled by body mass.
* A variant is fitted on one set of muscle parameters (``base_config["passes"]``):
  ``"v2"`` (the default body before 2026-12-13,
  :meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.rigid`) or ``"native"``
  (every pass off,
  :meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.all_passes_off`: myo_sim's
  arm and torso muscle parameters, as ``enable_muscle_params=False``).
* The builder applies the reference-person variant named by
  ``FullbodyV2SpecConfig.strength_calibration`` (default ``ref_male_calf_elastic``)
  through :func:`variant_strength_factors` and :func:`variant_mechanics`;
  :func:`strength_variant` writes the same values into the per-actuator fields of a
  body without one.

Example::

    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    cfg = strength_variant("ref_male_rigid")
    body = strength_variant("ref_male_rigid", FullbodyV2SpecConfig.rigid(enable_fingers=True))
    native = strength_variant("ref_male_native_rigid")
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.deep_hip_rotators import MUSCLES as DEEP_HIP_ROTATORS
from myosuite.core.fullbody_v2.deep_hip_rotators import (
    STRENGTH_GROUP as DEEP_HIP_ROTATOR_GROUP,
)

VARIANTS_JSON = Path(__file__).with_name("data") / "strength_variants.json"
"""The calibrated variants."""

REGIONS = ("leg", "arm", "trunk", "neck")
"""Strength regions; each has a fitted scale that groups deviate from."""

NECK_SOURCE_SCALE = 1.0
"""Neck region scale of a variant without a fitted ``neck`` region. The neck's
peak forces are already scaled to measured neck strength by its source
(Mortensen et al. 2018: extensors x1.4, flexors x2.7 of 35 N/cm2 x PCSA, to
match Vasavada et al. 2001 and Fice et al. 2014), so the lumbar calibration's
``trunk`` scale, a correction of Christophy 2012's forces, does not apply."""

MECHANICS_FIELDS = (
    ("slack_shifts", "tendon_slack_shifts", 0.0),
    ("velocity_factors", "max_velocity_factors", 1.0),
    ("passive_strain_shifts", "passive_strain_shifts", 0.0),
)
"""Optional per-group record keys (wide variants) -> builder field, neutral value.
A muscle whose group the record does not list gets the neutral value."""

_SIDE = re.compile(r"_(r|l)$")
# Wrist movers split by deviation side (the deviation data separate them).
_WRIST = {
    "ECRL": "Wrist-Extensor-Radial",
    "ECRB": "Wrist-Extensor-Radial",
    "ECU": "Wrist-Extensor-Ulnar",
    "FCR": "Wrist-Flexor-Radial",
    "FCU": "Wrist-Flexor-Ulnar",
}
_LEG = ("Hip-", "Knee-", "Thigh-", "Ankle-")
_ARM = ("Shoulder-", "Elbow-", "Wrist-", "Hand-", "Finger")
# Christophy 2012 lumbar muscles (myo_sim's single "Trunk" group), by function.
_TRUNK = (
    ("rect_abd", "Trunk-Flexor"),
    ("EO", "Trunk-Oblique"),
    ("IO", "Trunk-Oblique"),
    ("IL_", "Trunk-Extensor"),
    ("LTp", "Trunk-Extensor"),
    ("MF_", "Trunk-Extensor"),
    ("QL_", "Trunk-Quadratus"),
    ("Ps_", "Lumbar-Psoas"),
)


@functools.cache
def _neck_muscles() -> frozenset[str]:
    from myosuite.core.fullbody_v2.data.neck_params import (  # noqa: PLC0415
        MUSCLES_FILE,
    )
    from myosuite.core.fullbody_v2.reference_data import data_file  # noqa: PLC0415

    rows = data_file(MUSCLES_FILE).read_text().splitlines()[1:]
    return frozenset(r.split(",", 1)[0].lower() for r in rows if r)


@functools.cache
def _foot_intrinsics() -> frozenset[str]:
    from myosuite.core.fullbody_v2.foot_intrinsics import (  # noqa: PLC0415
        ARCHITECTURE,
    )

    return frozenset(ARCHITECTURE)


def strength_group(name: str) -> tuple[str, str]:
    """``(region, group)`` of a muscle actuator.

    Groups are myo_sim's functional muscle groups (``MUSCLE_FMG``) with the
    lumbar ``Trunk`` group split by function, the wrist movers (ECRL/ECRB, ECU,
    FCR, FCU) split by deviation side, and the cervical muscles of the neck pass
    in one ``Neck`` group. Left and right share a group.
    The plantar intrinsic foot muscles of ``enable_foot_intrinsics`` form the
    leg group ``Foot-Intrinsic``, which no variant fits, so they take the leg
    region scale.

    Args:
        name: Actuator name.

    Returns:
        The region (one of :data:`REGIONS`, or ``"other"``) and group label.
    """
    from myo_sim.physics.muscle_groups import MUSCLE_FMG  # noqa: PLC0415

    base = _SIDE.sub("", name)
    if base in _foot_intrinsics():
        return "leg", "Foot-Intrinsic"
    fmg = MUSCLE_FMG.get(name, MUSCLE_FMG.get(base, "other"))
    if base.startswith(("TS_", "ICT_", "SPT_")):
        return "trunk", "Trunk-Extensor"
    if base in DEEP_HIP_ROTATORS:
        fmg = DEEP_HIP_ROTATOR_GROUP
    if fmg == "Trunk":
        for prefix, group in _TRUNK:
            if base.startswith(prefix):
                return "trunk", group
        return "trunk", "Trunk-Other"
    if fmg.startswith(_LEG):
        return "leg", fmg
    if fmg.startswith(_ARM):
        return "arm", _WRIST.get(base, fmg)
    if base.lower() in _neck_muscles():
        return "neck", "Neck"
    return "other", "other"


@functools.cache
def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def load_strength_variants(path: str | Path = VARIANTS_JSON) -> dict[str, Any]:
    """The variants file (``{"variants": {name: record}, ...}``)."""
    return _load(str(path))


def strength_variant_names(path: str | Path = VARIANTS_JSON) -> tuple[str, ...]:
    """Names of the calibrated variants."""
    return tuple(load_strength_variants(path)["variants"])


def group_multipliers(
    record: Mapping[str, Any], names: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    """Peak-force multiplier of each named muscle under one variant.

    A muscle in the record's ``muscle_multipliers`` takes that value, any other its
    group's.

    Args:
        record: One variant record of the variants file.
        names: Muscle actuator names.

    Returns:
        ``(len(names),)`` multipliers and the names that took a fallback
        (region scale or overall mean) instead of a fitted group.
    """
    groups = record["group_multipliers"]
    muscles = record.get("muscle_multipliers", {})
    regions = dict(record["region_scales"])
    overall = math.exp(float(np.mean([math.log(v) for v in regions.values()])))
    regions.setdefault("neck", NECK_SOURCE_SCALE)
    out, fallback = np.ones(len(names)), []
    for i, n in enumerate(names):
        region, group = strength_group(n)
        if _SIDE.sub("", n) in muscles:
            out[i] = muscles[_SIDE.sub("", n)]
        elif group in groups:
            out[i] = groups[group]
        else:
            out[i] = regions.get(region, overall)
            fallback.append(n)
    return out, fallback


def stature_scales(cfg: FullbodyV2SpecConfig, factor: float) -> dict[str, Any] | None:
    """Isotropic body scales of a person ``factor`` x the model's stature.

    The root body's factor handed down every body of *cfg*'s build (as
    ``scripts/fullbody_v2/calibrate_strength.py --height-scale``); ``None`` for 1.
    """
    if factor == 1.0:
        return None
    from myosuite.core.body_scaling import inherited_scales  # noqa: PLC0415
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
    )

    base = build_fullbody_v2_spec(
        dataclasses.replace(cfg, scales=None, strength_factors=None)
    )
    root = next(b.name for b in base.worldbody.bodies if b.joints)
    return inherited_scales(base, {root: float(factor)})


def base_body(
    passes: str, elastic: bool, toggles: Mapping[str, bool] | None = None
) -> FullbodyV2SpecConfig:
    """The unscaled body a variant with ``base_config["passes"]`` *passes* is fitted on.

    Args:
        passes: ``"v2"`` or ``"native"``.
        elastic: ``enable_elastic_muscles``.
        toggles: ``base_config["toggles"]``: pass toggles set explicitly on the
            ``"v2"`` body (the geometry a ``pcsa_specific_tension`` record was
            fitted on).

    Raises:
        ValueError: For *passes* other than ``"v2"`` or ``"native"``.
    """
    if toggles:
        if passes != "v2":
            raise ValueError("base_config toggles apply to the 'v2' body only")
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=elastic, **toggles)
    if passes == "v2":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=elastic)
    if passes == "native":
        return FullbodyV2SpecConfig.all_passes_off(enable_elastic_muscles=elastic)
    raise ValueError(f"unknown variant base {passes!r}; expected 'v2' or 'native'")


def _check_fitted_on(
    name: str, record: Mapping[str, Any], cfg: FullbodyV2SpecConfig, hint: str = ""
) -> None:
    if is_pcsa_record(record):
        return
    base = record["base_config"]
    elastic = bool(base["enable_elastic_muscles"])
    fitted_on = base_body(base["passes"], elastic)
    if cfg.enable_elastic_muscles != elastic:
        raise ValueError(
            f"variant {name!r} was fitted with enable_elastic_muscles={elastic}{hint}"
        )
    if cfg.enable_muscle_params != fitted_on.enable_muscle_params:
        raise ValueError(
            f"variant {name!r} was fitted on the {base['passes']} muscle parameters "
            f"(enable_muscle_params={fitted_on.enable_muscle_params}){hint}"
        )


def calibration_record(
    cfg: FullbodyV2SpecConfig, path: str | Path = VARIANTS_JSON
) -> dict[str, Any]:
    """The variant record of ``cfg.strength_calibration``, checked against *cfg*.

    Raises:
        KeyError: For an unknown variant.
        ValueError: If *cfg* has no calibration, another tendon model or muscle
            parameters than the variant was fitted on, or the variant is fitted to
            a subject's stature (use :func:`strength_variant` for those).
    """
    name = cfg.strength_calibration
    if name is None:
        raise ValueError("cfg has no strength_calibration")
    variants = load_strength_variants(path)["variants"]
    if name not in variants:
        raise KeyError(f"unknown strength variant {name!r}; have {sorted(variants)}")
    record = variants[name]
    _check_fitted_on(name, record, cfg, "; set strength_calibration=None for this body")
    if float(record["base_config"]["height_scale"]) != 1.0:
        raise ValueError(
            f"strength_calibration takes reference-person variants; {name!r} is "
            "fitted to a subject's stature (use strength_variant)"
        )
    return record


def _muscle_mask(spec: mujoco.MjSpec) -> np.ndarray:
    return np.array(
        [a.gaintype == mujoco.mjtGain.mjGAIN_MUSCLE for a in spec.actuators], bool
    )


def variant_strength_factors(
    record: Mapping[str, Any],
    spec: mujoco.MjSpec,
    cfg: FullbodyV2SpecConfig | None = None,
) -> np.ndarray:
    """``(nu,)`` peak-force factors of a variant for the muscles of *spec*.

    Args:
        record: One variant record.
        spec: A spec whose muscles are all native (before the elastic pass).
        cfg: The body being built; needed by ``pcsa_specific_tension`` records
            (:func:`pcsa_strength_factors`).

    Returns:
        Each muscle's multiplier (:func:`group_multipliers`), 1 elsewhere.
    """
    muscle = _muscle_mask(spec)
    names = [a.name for a in spec.actuators]
    if is_pcsa_record(record):
        if cfg is None:
            raise ValueError("a pcsa_specific_tension variant needs the body's cfg")
        return pcsa_strength_factors(record["pcsa_specific_tension"], spec, cfg)
    k, _ = group_multipliers(
        record, [n for n, m in zip(names, muscle, strict=True) if m]
    )
    factors = np.ones(len(names))
    factors[muscle] = k
    return factors


def is_pcsa_record(record: Mapping[str, Any]) -> bool:
    """Whether a variant sets peak force from measured cross-sections."""
    return "pcsa_specific_tension" in record


def uncalibrated_config(cfg: FullbodyV2SpecConfig) -> FullbodyV2SpecConfig:
    """*cfg* as the reference person without any strength setting: no subject
    scaling, strength calibration, strength factors, in-vivo trunk cross-sections
    (``fix_trunk_pcsa``, ``fix_back_muscle_area``) or muscle-mechanics changes."""
    return dataclasses.replace(
        cfg,
        scales=None,
        total_mass=None,
        length_refit=None,
        strength_calibration=None,
        strength_factors=None,
        strength_scale=None,
        optimal_length_factors=None,
        tendon_slack_shifts=None,
        max_velocity_factors=None,
        passive_strain_shifts=None,
        fix_trunk_pcsa=False,
        fix_back_muscle_area=False,
    )


@functools.cache
def reference_muscles(cfg: FullbodyV2SpecConfig) -> dict[str, tuple[float, float]]:
    """Peak isometric force [N] and optimal fibre length [m] of each muscle of *cfg*.

    Cached per config in a process (``reference_muscles.cache_clear()`` drops it).

    Args:
        cfg: The body whose finished model is measured.

    Returns:
        ``{actuator name: (F0, l_opt)}`` for every muscle actuator.
    """
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        muscle_actuators,
        peak_isometric_force,
    )
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
    )
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for a in muscle_actuators(model):
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            f0, l0 = float(p.f_max[0]), float(p.l_opt[0])
        else:
            lo, hi = model.actuator_lengthrange[a]
            g = model.actuator_gainprm[a]
            f0, l0 = peak_isometric_force(model, a), float((hi - lo) / (g[1] - g[0]))
        out[model.actuator(a).name] = (f0, l0)
    return out


def pcsa_strength_factors(
    sigma: Mapping[str, float], spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig
) -> np.ndarray:
    """``(nu,)`` factors that set each muscle's peak force to ``sigma[region] x PCSA``.

    The factors are taken against the peak forces and optimal fibre lengths of the
    finished body of *cfg* without strength settings (:func:`uncalibrated_config`;
    the elastic pass carries a native factor over to the OpenSim peak force), so
    the reference person's muscles end at ``sigma x PCSA``; a subject body's
    scaling and ``strength_scale`` then multiply them.

    Args:
        sigma: Specific tension [N/cm2] per region (``leg``, ``arm``, ``trunk``).
        spec: The spec being built (its actuator order).
        cfg: The body being built.

    Returns:
        ``sigma x PCSA / F0`` for each muscle with a measured cross-section
        (:func:`~myosuite.core.fullbody_v2.muscle_pcsa.measured_pcsa`), 1 elsewhere.

    Raises:
        ValueError: If a measured muscle has no positive peak force.
    """
    from myosuite.core.fullbody_v2.muscle_pcsa import measured_pcsa  # noqa: PLC0415

    ref = reference_muscles(uncalibrated_config(cfg))
    names = [a.name for a in spec.actuators]
    muscle = _muscle_mask(spec) & np.array([n in ref for n in names])
    f0 = np.array([ref[n][0] if m else 0.0 for n, m in zip(names, muscle, strict=True)])
    l0 = np.array([ref[n][1] if m else 0.0 for n, m in zip(names, muscle, strict=True)])
    pcsa, region = measured_pcsa(names, f0, l0)
    factors = np.ones(len(names))
    for i, (p, r) in enumerate(zip(pcsa, region, strict=True)):
        if not muscle[i] or not r:
            continue
        if not f0[i] > 0:
            raise ValueError(f"{names[i]} has no positive peak force ({f0[i]})")
        factors[i] = float(sigma[r]) * p / f0[i]
    return factors


def variant_mechanics(
    record: Mapping[str, Any], spec: mujoco.MjSpec
) -> dict[str, np.ndarray]:
    """The :data:`MECHANICS_FIELDS` a variant carries, per actuator of *spec*.

    Tendon slack shifts and speed factors apply to every muscle, passive strain
    shifts to the elastic ones; other actuators take the neutral value.

    Args:
        record: One variant record.
        spec: A built spec (native and elastic muscles).

    Returns:
        ``builder field -> (nu,)`` array for each key the record has.
    """
    if all(record.get(key) is None for key, _, _ in MECHANICS_FIELDS):
        return {}
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    elastic = em.elastic_actuator_mask(em.compile_spec(spec.copy()))
    muscle = _muscle_mask(spec) | elastic
    names = [a.name for a in spec.actuators]
    out: dict[str, np.ndarray] = {}
    for key, field, neutral in MECHANICS_FIELDS:
        per_group = record.get(key)
        if per_group is None:
            continue
        target = elastic if field == "passive_strain_shifts" else muscle
        values = np.full(len(names), neutral)
        for i, n in enumerate(names):
            if target[i]:
                values[i] = per_group.get(strength_group(n)[1], neutral)
        out[field] = values
    return out


def strength_variant(
    name: str,
    cfg: FullbodyV2SpecConfig | None = None,
    *,
    path: str | Path = VARIANTS_JSON,
) -> FullbodyV2SpecConfig:
    """A builder config with a calibrated variant's ``strength_factors``.

    Args:
        name: Variant name (:func:`strength_variant_names`).
        cfg: Body to calibrate, with ``strength_calibration=None``; ``None`` uses
            the variant's base body (:func:`base_body`). Its tendon model and muscle parameters
            (``enable_muscle_params``) must be the variant's; the variant's stature
            scale (subject variants) is filled in when ``cfg.scales`` is ``None``.
            A reference-person variant (``height_scale`` 1) keeps any subject
            scaling of *cfg* (``scales``, ``total_mass``, ``strength_scale``): its
            multipliers are then the reference person's strength of each muscle
            group relative to the model's peak forces, applied to the subject
            body's (already scaled) peak forces. Any other toggle (fingers,
            midfoot, neck, spine, sensors, solver) is kept and the multipliers are
            expanded to the muscles it builds.
        path: Variants file.

    Returns:
        *cfg* with ``strength_factors`` (one per actuator of its build, 1 for
        non-muscle actuators), for a subject variant ``scales``, and for a wide
        variant the :data:`MECHANICS_FIELDS` it carries.

    Raises:
        KeyError: For an unknown variant.
        ValueError: If *cfg* already carries a strength calibration, strength or
            optimal-length factors, or its tendon model, muscle parameters or scales differ from those the
            variant was fitted on.
    """
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
        unscaled_config,
    )

    variants = load_strength_variants(path)["variants"]
    if name not in variants:
        raise KeyError(f"unknown strength variant {name!r}; have {sorted(variants)}")
    record = variants[name]
    base = record["base_config"]
    if cfg is None:
        cfg = base_body(
            base["passes"], bool(base["enable_elastic_muscles"]), base.get("toggles")
        )
    if cfg.strength_calibration is not None:
        raise ValueError(
            f"cfg already has strength_calibration {cfg.strength_calibration!r}"
        )
    if cfg.strength_factors is not None or cfg.optimal_length_factors is not None:
        raise ValueError("cfg already has strength_factors or optimal_length_factors")
    for key, field, _ in MECHANICS_FIELDS:
        if record.get(key) is not None and getattr(cfg, field) is not None:
            raise ValueError(f"cfg already has {field}")
    _check_fitted_on(name, record, cfg)
    height_scale = float(base["height_scale"])
    if height_scale != 1.0:
        scales = stature_scales(cfg, height_scale)
        if cfg.scales is not None and cfg.scales != scales:
            raise ValueError(
                f"variant {name!r} was fitted with stature scale {base['height_scale']}"
            )
        cfg = dataclasses.replace(cfg, scales=scales)
    factors = variant_strength_factors(
        record, build_fullbody_v2_spec(unscaled_config(cfg)), cfg
    )
    cfg = dataclasses.replace(cfg, strength_factors=tuple(float(x) for x in factors))
    mechanics: dict[str, Any] = {
        f: tuple(float(x) for x in v)
        for f, v in variant_mechanics(record, build_fullbody_v2_spec(cfg)).items()
    }
    return dataclasses.replace(cfg, **mechanics)


def body_json(name: str, cfg: FullbodyV2SpecConfig | None = None) -> str:
    """``--body-json`` of ``scripts/eval_fullbody_v2_biomech.py`` for a variant.

    The non-default fields of :func:`strength_variant` as JSON.
    """
    out = strength_variant(name, cfg)
    default = FullbodyV2SpecConfig()
    fields = {
        f.name: getattr(out, f.name)
        for f in dataclasses.fields(out)
        if getattr(out, f.name) != getattr(default, f.name)
    }
    return json.dumps(fields)


def main(argv: Sequence[str] | None = None) -> int:
    """Print a variant's ``--body-json`` (``python -m ...strength_variants NAME``)."""
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("name", nargs="?", help="variant; omit to list them")
    args = ap.parse_args(argv)
    if args.name is None:
        print("\n".join(strength_variant_names()))
    else:
        print(body_json(args.name))
    return 0


__all__ = [
    "MECHANICS_FIELDS",
    "REGIONS",
    "VARIANTS_JSON",
    "base_body",
    "body_json",
    "calibration_record",
    "group_multipliers",
    "is_pcsa_record",
    "load_strength_variants",
    "pcsa_strength_factors",
    "stature_scales",
    "uncalibrated_config",
    "strength_group",
    "strength_variant",
    "strength_variant_names",
    "variant_mechanics",
    "variant_strength_factors",
]

if __name__ == "__main__":
    raise SystemExit(main())
