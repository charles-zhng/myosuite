# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Subject-scaled ``myofullbody_v2`` bodies: one entry point, one rule per quantity.

:func:`subject_body` turns what is known about a person (:class:`SubjectData`) into a
:class:`SubjectBody`: one isotropic factor per segment, the total mass and one
strength factor. The input tier is the first available of :data:`TIERS`:

1. ``scaled_model``: the dataset's own scaled OpenSim model, read as absolute
   joint-centre distances (:func:`~myosuite.core.segment_lengths.opensim_segment_lengths`);
2. ``segment_lengths``: given joint-centre lengths (any of
   :data:`~myosuite.core.segment_lengths.MEASURED`);
3. ``height``: stature alone (the height ratio on every segment).

A marker-trial tier would go before ``segment_lengths``; it is not implemented.

Rules:

* geometry: :func:`~myosuite.core.segment_lengths.segment_factors` (thigh and
  shank one factor from the hip-to-ankle length, since knee-centre conventions
  differ between OpenSim models; foot and pelvis their length ratio unless
  implausible next to the subject's size; the trunk the rest of the stature; the
  rest the size ratio); optimal fibre and tendon slack lengths follow the
  muscle-tendon length (``myo_sim``);
* mass: the subject's total, with the model's distribution kept;
* muscles whose operating range ``myo_sim``'s check flags are refitted
  (``fit_length_ranges``), with their other-side twins so the body stays
  symmetric; a refit is kept only if its R² is at least :data:`MIN_R2` and the
  muscle then passes;
* strength: every peak force times subject mass over :data:`REFERENCE_MASS_KG`.
  Handsfield et al. 2014 (J Biomech 47:631) found total lower-limb muscle volume
  proportional to height times mass and muscle length proportional to bone length,
  so cross-sectional area, and peak force, follow mass. Applying it to every muscle
  is our choice. It composes with a reference-person strength variant
  (:func:`~myosuite.core.fullbody_v2.strength_variants.strength_variant`).

:meth:`SubjectBody.config` applies a body to a base config (default, elastic or a
strength variant); :func:`write_record` / :func:`load_record` keep it as JSON.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core import segment_lengths as sl
from myosuite.core.fullbody_v2.builder import build_fullbody_v2_spec, unscaled_config
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

TIERS: tuple[str, ...] = ("scaled_model", "segment_lengths", "height")
"""Input tiers, first available wins."""
REFERENCE_MASS_KG = 84.3
"""Mass of the person the unscaled model's peak forces stand for: the built model's
mass, as the ``ref_male`` strength variants."""
OPERATING_TOL = 0.05
"""``check_scaled_model``'s operating-range limit (99th percentile of a muscle's
normalised length difference)."""
MIN_R2 = 0.9
"""Smallest R² of an accepted operating-range refit."""
RECORD_FORMAT = "myosuite.subject_body/1"
_SUBJECT_FIELDS = ("scales", "total_mass", "length_refit", "strength_scale")
_NOT_GEOMETRY = frozenset({
    "enable_elastic_muscles", "elastic_muscle_substeps", "elastic_muscle_sources",
    "strength_calibration", "strength_factors", "optimal_length_factors",
    "enable_jrf_sensors",
    "jrf_sensor_groups", "integrator", "sim_dt", "iterations", "ls_iterations",
    "njmax", "nconmax", "disable_eulerdamp", "elastic_tendon_strain",
    "enable_opensim_leg_architecture", "tendon_slack_shifts", "max_velocity_factors",
    "passive_strain_shifts", "enable_leg_inertia", "fix_toe_passive_moment",
    "enable_heel_pad", "fix_hip_capsule", "fix_hip_extensor_passive",
    "fix_trunk_com", "fix_vasti_tendon_strain", "fix_shoulder_damping",
    *_SUBJECT_FIELDS,
})  # fmt: skip


@dataclass(frozen=True)
class SubjectData:
    """What is known about a subject.

    Attributes:
        subject: Subject code (e.g. ``AB06``); never a name.
        dataset: Dataset it comes from.
        height: Stature [m].
        mass: Body mass [kg].
        scaled_model: The dataset's scaled OpenSim model (tier ``scaled_model``).
        segment_lengths: Joint-centre lengths [m] (tier ``segment_lengths``).
        sources: Files the values were read from (hashed into the record).
    """

    subject: str
    dataset: str = ""
    height: float | None = None
    mass: float | None = None
    scaled_model: str | None = None
    segment_lengths: Mapping[str, float] | None = None
    sources: tuple[str, ...] = ()

    @property
    def tier(self) -> str:
        """The first available tier of :data:`TIERS`.

        Raises:
            ValueError: If none is available.
        """
        if self.scaled_model is not None:
            return "scaled_model"
        if self.segment_lengths:
            return "segment_lengths"
        if self.height is not None:
            return "height"
        raise ValueError(f"{self.subject}: no scaled model, segment lengths or height")


@dataclass(frozen=True)
class SubjectBody:
    """A subject body: what :meth:`config` applies to a base body.

    Attributes:
        subject: Subject code.
        dataset: Dataset.
        tier: Input tier used (:data:`TIERS`).
        segment_factors: ``segment -> isotropic factor``
            (:data:`~myosuite.core.segment_lengths.SEGMENTS`).
        total_mass: Subject mass [kg] (``None``: mass follows the volume).
        strength_scale: Peak-force factor (``None``: unscaled).
        length_refit: Muscles whose operating range is refitted.
        height: Subject stature [m], if known.
        lengths: Subject's joint-centre lengths read or given [m].
        rejected: Measured lengths outside
            :data:`~myosuite.core.segment_lengths.PLAUSIBLE_BAND`, with their value
            and ratio; their segments took the size ratio.
        base: Geometry fields of the base the factors and refit were derived on
            (:func:`geometry_fields`).
        sources: ``file -> sha256`` of the inputs.
        report: Checks of the built body (lengths, mass, operating range).
    """

    subject: str
    dataset: str
    tier: str
    segment_factors: dict[str, float]
    total_mass: float | None = None
    strength_scale: float | None = None
    length_refit: tuple[str, ...] = ()
    height: float | None = None
    lengths: dict[str, float] = field(default_factory=dict)
    rejected: dict[str, dict[str, float]] = field(default_factory=dict)
    base: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)

    def config(self, base: FullbodyV2SpecConfig | None = None) -> FullbodyV2SpecConfig:
        """*base* scaled to this subject.

        Args:
            base: Body to scale (default config, elastic, a strength variant ...).
                Its geometry must be the one the body was derived on.

        Returns:
            *base* with ``scales``, ``total_mass``, ``length_refit`` and
            ``strength_scale`` set.

        Raises:
            ValueError: If *base* is already scaled or has another geometry.
        """
        base = FullbodyV2SpecConfig() if base is None else base
        set_ = [f for f in _SUBJECT_FIELDS if getattr(base, f) is not None]
        if set_:
            raise ValueError(f"base already has {set_}")
        if geometry_fields(base) != self.base:
            raise ValueError(
                f"{self.subject} was derived on a body with geometry fields "
                f"{self.base}, not {geometry_fields(base)}"
            )
        segments = sl.segment_of_bodies(build_fullbody_v2_spec(unscaled_config(base)))
        return dataclasses.replace(
            base,
            scales=sl.body_factors(segments, self.segment_factors),
            total_mass=self.total_mass,
            length_refit=tuple(self.length_refit) or None,
            strength_scale=self.strength_scale,
        )


def geometry_fields(cfg: FullbodyV2SpecConfig) -> dict[str, Any]:
    """The non-default fields of *cfg* that change its bones or muscle paths (JSON values)."""
    default = FullbodyV2SpecConfig()
    out = {
        f.name: getattr(cfg, f.name)
        for f in dataclasses.fields(cfg)
        if f.name not in _NOT_GEOMETRY
        and getattr(cfg, f.name) != getattr(default, f.name)
    }
    return json.loads(json.dumps(out))


def operating_range_errors(
    model: mujoco.MjModel, reference: mujoco.MjModel, n: int = 200, seed: int = 0
) -> dict[str, float]:
    """Each muscle's operating-range error, as ``check_scaled_model`` measures it.

    The 99th percentile, over shared random poses, of the difference of the
    muscle's length normalised by its ``lengthrange`` in the two models.

    Args:
        model: Compiled scaled model.
        reference: Compiled unscaled model with the same actuators.
        n: Poses.
        seed: Pose sampler seed.

    Returns:
        ``muscle -> error``.
    """
    from myo_sim.scaling import matched_poses  # noqa: PLC0415

    ids = [
        i
        for i in range(reference.nu)
        if reference.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_MUSCLE
    ]
    q_ref, q = matched_poses(reference, model, n, seed)

    def normalised(m: mujoco.MjModel, poses: np.ndarray) -> np.ndarray:
        d = mujoco.MjData(m)
        out = np.empty((len(poses), len(ids)))
        for k, pose in enumerate(poses):
            d.qpos[:] = pose
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
            mujoco.mj_transmission(m, d)
            out[k] = d.actuator_length[ids]
        lo, hi = m.actuator_lengthrange[ids].T
        return (out - lo) / (hi - lo)

    err = np.quantile(
        np.abs(normalised(model, q) - normalised(reference, q_ref)), 0.99, axis=0
    )
    return {reference.actuator(i).name: float(e) for i, e in zip(ids, err, strict=True)}


def _sources(paths: Sequence[str]) -> dict[str, str]:
    """``file -> sha256``; files under the reference-data root as ``refs:<path>``."""
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    root = biomech_refs_root().resolve()
    out = {}
    for p in paths:
        path = Path(p).resolve()
        key = (
            f"refs:{path.relative_to(root)}" if path.is_relative_to(root) else str(path)
        )
        out[key] = record_sha256(path)
    return out


def subject_body(
    data: SubjectData,
    base: FullbodyV2SpecConfig | None = None,
    *,
    strength: bool = True,
    check: bool = True,
) -> SubjectBody:
    """The subject body of *data* on *base*.

    Args:
        data: What is known about the subject.
        base: Body whose geometry is scaled (default: the default config); its
            strength and tendon model do not matter.
        strength: Scale peak forces by subject over reference mass.
        check: Build the body, check its muscles' operating range against the
            unscaled body and refit the flagged ones (about a minute); otherwise
            only derive the factors.

    Returns:
        The body; with *check*, ``report`` holds the build's lengths, stature,
        mass, operating-range errors and refits.

    Raises:
        ValueError: If *data* has no tier, or *base* is already scaled.
    """
    base = FullbodyV2SpecConfig() if base is None else base
    ref_cfg = unscaled_config(base)
    ref_spec = build_fullbody_v2_spec(ref_cfg)
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    ref = compile_spec(ref_spec)
    segments = sl.segment_of_bodies(ref_spec)
    model_lengths = sl.model_segment_lengths(ref)
    tier = data.tier
    lengths: dict[str, float] = {}
    if tier == "scaled_model" and data.scaled_model is not None:
        lengths = sl.opensim_segment_lengths(data.scaled_model)
    elif tier == "segment_lengths" and data.segment_lengths is not None:
        lengths = dict(data.segment_lengths)
    factors, rejected = sl.segment_factors(
        lengths, model_lengths, sl.stature_coefficients(ref, segments), data.height
    )
    files = list(data.sources)
    if data.scaled_model is not None and data.scaled_model not in files:
        files.insert(0, data.scaled_model)
    body = SubjectBody(
        subject=data.subject,
        dataset=data.dataset,
        tier=tier,
        segment_factors=factors,
        total_mass=data.mass,
        strength_scale=data.mass / REFERENCE_MASS_KG
        if strength and data.mass
        else None,
        height=data.height,
        lengths=lengths,
        rejected=rejected,
        base=geometry_fields(base),
        sources=_sources(files),
        report={"model_lengths": model_lengths},
    )
    return _checked(body, base, ref_cfg, ref) if check else body


def _built(
    body: SubjectBody, base: FullbodyV2SpecConfig, ref_cfg: FullbodyV2SpecConfig
) -> tuple[mujoco.MjSpec, mujoco.MjModel, float]:
    """*body* scaled on the reference body *ref_cfg* (``unscaled_config(base)``).

    The scaling comes from *base*, the geometry the body was derived on; the
    reference body may differ from it in passes ``unscaled_config`` drops.
    """
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    t0 = time.perf_counter()
    scaled = body.config(base)
    cfg = dataclasses.replace(
        ref_cfg, **{f: getattr(scaled, f) for f in _SUBJECT_FIELDS}
    )
    spec = build_fullbody_v2_spec(cfg)
    return spec, compile_spec(spec), time.perf_counter() - t0


def _checked(
    body: SubjectBody,
    base: FullbodyV2SpecConfig,
    ref_cfg: FullbodyV2SpecConfig,
    ref: mujoco.MjModel,
) -> SubjectBody:
    from myo_sim.scaling_checks import check_scaled_model, fit_length_ranges  # noqa: PLC0415

    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_group,
    )

    spec, model, build_s = _built(body, base, ref_cfg)
    before = operating_range_errors(model, ref)
    flagged = sorted(m for m, e in before.items() if e > OPERATING_TOL)
    candidates = sorted(m for m in _with_mirrors(flagged) if m in before)
    r2: dict[str, float] = {}
    after = before
    if candidates:
        r2 = {
            m: v for m, v in fit_length_ranges(spec, ref)[1].items() if m in candidates
        }
        accepted = [m for m in candidates if r2.get(m, 0.0) >= MIN_R2]
        while accepted:
            trial = dataclasses.replace(body, length_refit=tuple(accepted))
            _, trial_model, trial_s = _built(trial, base, ref_cfg)
            trial_after = operating_range_errors(trial_model, ref)
            kept = [m for m in accepted if trial_after[m] <= OPERATING_TOL]
            if kept == accepted:
                body, model, build_s, after = trial, trial_model, trial_s, trial_after
                break
            accepted = kept
    built = sl.model_segment_lengths(model)
    legs = [m for m in after if strength_group(m)[0] == "leg"]
    failing = sorted(m for m, e in after.items() if e > OPERATING_TOL)
    report = {
        **body.report,
        "build_s": build_s,
        "built_lengths": built,
        "segment_error_m": {
            s: built[s] - v
            for s, v in sl.measured_lengths(body.lengths).items()
            if s not in body.rejected
        },
        "stature_error_m": None
        if body.height is None
        else built["stature"] - body.height,
        "mass_error_rel": None
        if body.total_mass is None
        else built["mass"] / body.total_mass - 1.0,
        "operating_range": {
            "tol": OPERATING_TOL,
            "flagged": {m: before[m] for m in flagged},
            "refit_r2": r2,
            "refit": {m: after[m] for m in body.length_refit},
            "failing": {m: after[m] for m in failing},
            "leg_muscles": len(legs),
            "leg_failing": [m for m in failing if m in legs],
            "worst_leg": max(after[m] for m in legs) if legs else None,
        },
        "check_scaled_model": check_scaled_model(model, ref).to_dict(),
    }
    return dataclasses.replace(body, report=report)


def _with_mirrors(names: Iterable[str]) -> set[str]:
    """*names* and their other-side muscles (``_l``/``_r``), so a refit stays symmetric."""
    out: set[str] = set()
    for n in names:
        out.add(n)
        if n.endswith(("_l", "_r")):
            out.add(n[:-1] + ("r" if n.endswith("_l") else "l"))
    return out


def _code_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def write_record(body: SubjectBody, path: str | Path) -> Path:
    """Write *body* as a subject-body record (JSON), with the code commit.

    Records hold data derived from a dataset: keep them with the reference data or
    in scratch, never in the repository.
    """
    record = {
        "format": RECORD_FORMAT,
        "code_commit": _code_commit(),
        **dataclasses.asdict(body),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=1, default=float) + "\n")
    tmp.replace(path)
    return path


def load_record(path: str | Path) -> SubjectBody:
    """The :class:`SubjectBody` of a record written by :func:`write_record`.

    Raises:
        ValueError: For a file of another format.
    """
    record = json.loads(Path(path).read_text())
    if record.get("format") != RECORD_FORMAT:
        raise ValueError(f"{path} is not a {RECORD_FORMAT} record")
    names = {f.name for f in dataclasses.fields(SubjectBody)}
    fields = {k: v for k, v in record.items() if k in names}
    fields["length_refit"] = tuple(fields.get("length_refit", ()))
    return SubjectBody(**fields)


def record_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes (a record, or a source of one)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


__all__ = [
    "MIN_R2",
    "OPERATING_TOL",
    "REFERENCE_MASS_KG",
    "TIERS",
    "SubjectBody",
    "SubjectData",
    "geometry_fields",
    "load_record",
    "operating_range_errors",
    "record_sha256",
    "subject_body",
    "write_record",
]
