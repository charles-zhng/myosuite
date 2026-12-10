# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Strength-calibrated ``myofullbody_v2`` variants (opt-in; no default changes).

Each variant in ``data/strength_variants.json`` holds peak-force multipliers fitted
to normative human joint strength for one reference person
(``scripts/fullbody_v2/make_strength_variants.py`` regenerates the file). The
multipliers are per strength group, so :func:`strength_variant` expands them to
whatever muscles a config builds:

* ``log k = region scale + group deviation``. A muscle takes its group's
  multiplier; a group the calibration model did not have (hand intrinsics with
  ``enable_fingers``, the neck muscles of ``enable_neck``) takes its region's
  scale. Neck muscles take the ``trunk`` region scale unless the variant has a
  ``neck`` region; any other unknown muscle takes the geometric mean of the
  region scales.
* Peak force is scaled (``strength_factors``); optimal fiber lengths keep
  their OpenSim values. Wide variants (``*_wide_*``, fitted by
  ``scripts/fullbody_v2/strength_wide_fit.py`` to torque-angle, torque-velocity
  and passive data) also carry per-group tendon slack shifts, speed factors and
  passive strain shifts (:data:`MECHANICS_FIELDS`); records without those keys
  leave the builder fields at ``None``.
* A record may override its groups for single muscles (both sides):
  ``muscle_multipliers`` and ``muscle_<key>`` for each mechanics key (e.g.
  ``muscle_slack_shifts``), keyed by the muscle name without side suffix. The calf
  variants (``*_calf_*``, ``scripts/fullbody_v2/calf_strength_fit.py``) set soleus and
  gastrocnemius apart from the other plantarflexors this way.
* Subject variants also scale the body isotropically to the subject's stature
  (:func:`stature_scales`, relative to the model's 1.70 m).
* Reference-person variants compose with a subject body
  (:mod:`~myosuite.core.fullbody_v2.subject_bodies`): the group multipliers
  multiply the subject body's peak forces, which its ``strength_scale`` has
  already scaled by body mass.
* A variant is fitted on one set of muscle parameters (``base_config["passes"]``):
  ``"v2"`` (the defaults) or ``"native"`` (every pass off,
  :meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.all_passes_off`: myo_sim's
  arm and torso muscle parameters, as ``enable_muscle_params=False``).

Example::

    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    cfg = strength_variant("ref_male_rigid")
    body = strength_variant("ref_male_rigid", FullbodyV2SpecConfig(enable_fingers=True))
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

VARIANTS_JSON = Path(__file__).with_name("data") / "strength_variants.json"
"""The calibrated variants."""

REGIONS = ("leg", "arm", "trunk", "neck")
"""Strength regions; each has a fitted scale that groups deviate from."""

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


def strength_group(name: str) -> tuple[str, str]:
    """``(region, group)`` of a muscle actuator.

    Groups are myo_sim's functional muscle groups (``MUSCLE_FMG``) with the
    lumbar ``Trunk`` group split by function, the wrist movers (ECRL/ECRB, ECU,
    FCR, FCU) split by deviation side, and the cervical muscles of the neck pass
    in one ``Neck`` group. Left and right share a group.

    Args:
        name: Actuator name.

    Returns:
        The region (one of :data:`REGIONS`, or ``"other"``) and group label.
    """
    from myo_sim.physics.muscle_groups import MUSCLE_FMG  # noqa: PLC0415

    base = _SIDE.sub("", name)
    fmg = MUSCLE_FMG.get(name, MUSCLE_FMG.get(base, "other"))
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
    if "neck" not in regions and "trunk" in regions:
        regions["neck"] = regions["trunk"]
    overall = math.exp(float(np.mean([math.log(v) for v in regions.values()])))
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


def base_body(passes: str, elastic: bool) -> FullbodyV2SpecConfig:
    """The unscaled body a variant with ``base_config["passes"]`` *passes* is fitted on.

    Raises:
        ValueError: For *passes* other than ``"v2"`` or ``"native"``.
    """
    if passes == "v2":
        return FullbodyV2SpecConfig(enable_elastic_muscles=elastic)
    if passes == "native":
        return FullbodyV2SpecConfig.all_passes_off(enable_elastic_muscles=elastic)
    raise ValueError(f"unknown variant base {passes!r}; expected 'v2' or 'native'")


def strength_variant(
    name: str,
    cfg: FullbodyV2SpecConfig | None = None,
    *,
    path: str | Path = VARIANTS_JSON,
) -> FullbodyV2SpecConfig:
    """A builder config with a calibrated variant's ``strength_factors``.

    Args:
        name: Variant name (:func:`strength_variant_names`).
        cfg: Body to calibrate; ``None`` uses the variant's base body
            (:func:`base_body`). Its tendon model and muscle parameters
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
        ValueError: If *cfg* already carries strength or optimal-length factors,
            or its tendon model, muscle parameters or scales differ from those the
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
    elastic = bool(base["enable_elastic_muscles"])
    fitted_on = base_body(base["passes"], elastic)
    cfg = fitted_on if cfg is None else cfg
    if cfg.strength_factors is not None or cfg.optimal_length_factors is not None:
        raise ValueError("cfg already has strength_factors or optimal_length_factors")
    for key, field, _ in MECHANICS_FIELDS:
        if _has_mechanics(record, key) and getattr(cfg, field) is not None:
            raise ValueError(f"cfg already has {field}")
    if cfg.enable_elastic_muscles != elastic:
        raise ValueError(
            f"variant {name!r} was fitted with enable_elastic_muscles={elastic}"
        )
    if cfg.enable_muscle_params != fitted_on.enable_muscle_params:
        raise ValueError(
            f"variant {name!r} was fitted on the {base['passes']} muscle parameters "
            f"(enable_muscle_params={fitted_on.enable_muscle_params})"
        )
    height_scale = float(base["height_scale"])
    if height_scale != 1.0:
        scales = stature_scales(cfg, height_scale)
        if cfg.scales is not None and cfg.scales != scales:
            raise ValueError(
                f"variant {name!r} was fitted with stature scale {base['height_scale']}"
            )
        cfg = dataclasses.replace(cfg, scales=scales)
    spec = build_fullbody_v2_spec(unscaled_config(cfg))
    names = [a.name for a in spec.actuators]
    muscle = np.array(
        [a.gaintype == mujoco.mjtGain.mjGAIN_MUSCLE for a in spec.actuators]
    )
    k, _ = group_multipliers(
        record, [n for n, m in zip(names, muscle, strict=True) if m]
    )
    factors = np.ones(len(names))
    factors[muscle] = k
    cfg = dataclasses.replace(cfg, strength_factors=tuple(float(x) for x in factors))
    mechanics: dict[str, Any] = {}
    elastic_mask = np.zeros(len(names), dtype=bool)
    if elastic and _has_mechanics(record, "passive_strain_shifts"):
        from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

        elastic_mask = em.elastic_actuator_mask(
            em.compile_spec(build_fullbody_v2_spec(cfg))
        )
    for key, field, neutral in MECHANICS_FIELDS:
        if not _has_mechanics(record, key):
            continue
        target = elastic_mask if field == "passive_strain_shifts" else muscle
        out = np.full(len(names), neutral)
        for i, n in enumerate(names):
            if target[i]:
                out[i] = mechanics_value(record, key, n, neutral)
        mechanics[field] = tuple(float(x) for x in out)
    return dataclasses.replace(cfg, **mechanics)


def _has_mechanics(record: Mapping[str, Any], key: str) -> bool:
    return record.get(key) is not None or bool(record.get(f"muscle_{key}"))


def mechanics_value(
    record: Mapping[str, Any], key: str, name: str, neutral: float
) -> float:
    """A muscle's value of one :data:`MECHANICS_FIELDS` key under a variant record.

    The record's ``muscle_<key>`` entry for the muscle (name without side suffix) if
    present, else its group's ``<key>`` entry, else *neutral*.

    Args:
        record: One variant record.
        key: Record key (``"slack_shifts"``, ``"velocity_factors"`` or
            ``"passive_strain_shifts"``).
        name: Actuator name.
        neutral: Value of a muscle the record does not list.
    """
    per_muscle = record.get(f"muscle_{key}") or {}
    base = _SIDE.sub("", name)
    if base in per_muscle:
        return float(per_muscle[base])
    return float((record.get(key) or {}).get(strength_group(name)[1], neutral))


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
    "group_multipliers",
    "load_strength_variants",
    "mechanics_value",
    "stature_scales",
    "strength_group",
    "strength_variant",
    "strength_variant_names",
]

if __name__ == "__main__":
    raise SystemExit(main())
