# Copyright 2026 The muscle-supermimic Authors. Modified for MyoSuite by the MyoSuite Authors.
#
# Licensed under the Apache License, Version 2.0. See NOTICE-muscle-supermimic.txt in
# this package for the notices of the code it includes.
"""Body models the tracking task runs on (the model layer), and their bookkeeping.

A model adapter (:class:`MimicModelCfg`) names the bodies the task needs (17 tracked
bodies, pelvis first, and the 4 foot bodies of the touch observation) and builds the
body spec. The scene adds a ground plane and the foot contact sensors, as the mjlab
twin's terrain and contact sensor do. ``myofullbody`` (myo_sim, fingers disabled) and
the ``myofullbody_v2`` family (:mod:`myosuite.core.fullbody_v2`, one model per
``FullbodyV2SpecConfig``, :func:`fullbody_v2_model`) are registered; register others
in :data:`MODELS`.

:class:`ModelInfo` is ported from muscle-supermimic (commit 8a6244b,
``src/muscle_supermimic/assets/robots/model_info.py``).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.physics.elastic_muscle import compile_spec
from myosuite.physics.joint_coupling import JointCouplings

GROUND_BODY = "terrain"
"""Name of the ground body and geom (mjlab's plane terrain)."""
TOUCH_SENSOR = "foot_touch"
"""Prefix of the foot contact sensors (mjlab's ``ContactSensorCfg`` name)."""
_CONTACT_FORCE_BIT = 1  # mjlab _CONTACT_DATA_MAP["force"]
_CONTACT_NETFORCE = 3  # mjlab _CONTACT_REDUCE_MAP["netforce"]


@dataclass(frozen=True)
class MimicModelCfg:
    """A body the task can run on.

    Attributes:
        name: Model name (``EnvConfig.model``).
        build_spec: ``build_spec(self_collisions) -> MjSpec`` of the body alone.
        tracked_bodies: The 17 tracked bodies, the one welded to the root first.
        foot_bodies: Heel and toe bodies of the touch observation.
        muscle_tendon_expr: Regexes of the muscle tendons (mjlab's actuator targets).
        clip_model: Model name the clips are fitted under (``""``: *name*). Bodies
            of one family share it; the kinematic fingerprint tells them apart.
        smplh_map: Key of the body's SMPL+H retargeting map (``""``: the clip model).
        njmax: Constraint rows per MuJoCo Warp world (``-1``: the task default).
        nconmax: Contacts per MuJoCo Warp world (``-1``: the task default).
        contact_sensor_maxmatch: MuJoCo Warp contact-sensor match buffer
            (``None``: mjlab's default); the plantar sensors need 32.
        body_cfg: The builder config of the body, if it has one.
    """

    name: str
    build_spec: Callable[[bool], mujoco.MjSpec]
    tracked_bodies: tuple[str, ...]
    foot_bodies: tuple[str, ...]
    muscle_tendon_expr: tuple[str, ...]
    clip_model: str = ""
    smplh_map: str = ""
    njmax: int = -1
    nconmax: int = -1
    contact_sensor_maxmatch: int | None = None
    body_cfg: Any = None

    @property
    def clip_family(self) -> str:
        """Model name recorded in (and required of) the clips' refit metadata."""
        return self.clip_model or self.name

    @property
    def retarget_map(self) -> str:
        """Key of the body's map in ``retarget_smplh.SMPLH_MAPS``."""
        return self.smplh_map or self.clip_family


ROOT_BODY = "Full Body"
INIT_POS = (0.0, 0.0, 1.0)
INIT_ROT = (0.7071068, 0.0, 0.0, 0.7071068)
"""+90 deg about z: myofullbody's default pose faces +x."""


def _myofullbody_spec(self_collisions: bool = True) -> mujoco.MjSpec:
    from ml_collections import config_dict  # noqa: PLC0415

    from myosuite.integrations.musclemimic.fullbody_model import (  # noqa: PLC0415
        FULLBODY_BODY2SITES_FOR_MIMIC,
        build_native_mimic_fullbody_spec,
    )

    spec = build_native_mimic_fullbody_spec(
        config_dict.create(disable_fingers=True, model_name="myofullbody")
    )
    spec.njmax = spec.nconmax = spec.nuser_jnt = -1
    spec.option.timestep = mujoco.MjSpec().option.timestep
    for key in list(spec.keys):
        spec.delete(key)
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    root = spec.body(ROOT_BODY)
    root.pos, root.quat = INIT_POS, INIT_ROT
    for site in list(spec.sites):
        if site.name in FULLBODY_BODY2SITES_FOR_MIMIC.values():
            spec.delete(site)
    for sensor in list(spec.sensors):
        if sensor.type != mujoco.mjtSensor.mjSENS_TOUCH:
            spec.delete(sensor)
    if not self_collisions:
        for pair in list(spec.pairs):
            spec.delete(pair)
    return spec


_TRACKED_BODIES = (
            "pelvis",
            "lumbar1",
            "head",
            "humerus_l",
            "ulna_l",
            "lunate_l",
            "humerus_r",
            "ulna_r",
            "lunate_r",
            "femur_l",
            "tibia_l",
            "talus_l",
            "toes_l",
            "femur_r",
            "tibia_r",
            "talus_r",
            "toes_r",
)  # fmt: skip
_FOOT_BODIES = ("calcn_r", "toes_r", "calcn_l", "toes_l")
_MUSCLE_TENDONS = (r".*_tendon(_l|_left)?",)

MODELS: dict[str, MimicModelCfg] = {
    "myofullbody": MimicModelCfg(
        name="myofullbody",
        build_spec=_myofullbody_spec,
        tracked_bodies=_TRACKED_BODIES,
        foot_bodies=_FOOT_BODIES,
        muscle_tendon_expr=_MUSCLE_TENDONS,
    ),
}
DEFAULT_MODEL = "myofullbody"

V2_MODEL = "myofullbody_v2"
"""The ``myofullbody_v2`` family: its default config's model and its clips' model name."""
V2_NATIVE_MODEL = "myofullbody_v2_native"
"""The v2 family with every pass off (:func:`native_v2_config`): the matched baseline."""
V2_RIGID_MODEL = "myofullbody_v2_rigid"
"""The default body before 2026-12-13
(:meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.rigid`): rigid tendons, no
strength calibration, myo_sim's toe range and no windlass pulley."""
_V2_SENSOR_PREFIXES = ("jrf_", "plantar_")


def native_v2_config(**changes: Any) -> Any:
    """The ``FullbodyV2SpecConfig`` of the unmodified body: no fix or upgrade pass.

    Only the fingers are removed and the solver options set (``discrete``, 2 ms, the
    v2 buffers), so the native arm differs from ``v2 core`` in the passes alone
    (:meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.all_passes_off`).

    Args:
        **changes: Other fields to set (e.g. ``strength_factors``).
    """
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return FullbodyV2SpecConfig.all_passes_off(**changes)


@functools.cache
def _base_root_height() -> float:
    import myo_sim  # noqa: PLC0415

    from myosuite.core.fullbody_v2.builder import BASE_MODEL  # noqa: PLC0415

    return float(myo_sim.load_spec(BASE_MODEL).body(ROOT_BODY).pos[2])


def _fullbody_v2_spec(body: Any, self_collisions: bool = True) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    spec = build_fullbody_v2_spec(body)
    for key in list(spec.keys):
        spec.delete(key)
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    root = spec.body(ROOT_BODY)
    pos = INIT_POS
    if body is not None and body.scales is not None:
        # keep scale_spec's lift: the lowest point stays at its unscaled height
        lift = float(root.pos[2]) - _base_root_height()
        pos = (INIT_POS[0], INIT_POS[1], INIT_POS[2] + lift)
    root.pos, root.quat = pos, INIT_ROT
    for sensor in list(spec.sensors):
        if not sensor.name.startswith(_V2_SENSOR_PREFIXES):
            spec.delete(sensor)
    if not self_collisions:
        for pair in list(spec.pairs):
            spec.delete(pair)
    return spec


def changed_fields(cfg: Any, default: Any = None) -> dict[str, Any]:
    """The fields of dataclass *cfg* whose value differs from *default*.

    A nested dataclass enters with its own changed fields (compared with its
    class's defaults when *default* holds another type), so a field added with a
    default value at any depth leaves the result unchanged.

    Args:
        cfg: A dataclass instance.
        default: The reference instance (``None``: ``type(cfg)()``).
    """
    default = type(cfg)() if default is None else default
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cfg):
        value, ref = getattr(cfg, f.name), getattr(default, f.name)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            same = type(ref) is type(value)
            changed = changed_fields(value, ref if same else None)
            if changed or not same:
                out[f.name] = changed
        elif value != ref:
            out[f.name] = value
    return out


def _config_hash(body: Any) -> str:
    blob = json.dumps(changed_fields(body), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


LEGACY_CONFIG_HASHES: dict[str, str] = {
    # every field hashed (before 2026-12-09)
    "575ed7692495": "e2479877a8f1",  # v2 defaults, now rigid
    "6740ca3a7c19": "a932222738db",  # native (every pass off)
    "15edafc66793": "75f645f304da",  # ref_male_rigid
    "4686b90043d9": "20635ca6dc16",  # elastic
    "aeb05a361c29": "5068c570559d",  # ref_male_elastic
    "63ed53149cd6": "adcf24d61e39",  # ref_male_native_rigid
    "f8956adb4b03": "84ee91bedd72",  # elastic, COMPLIANT_TRICEPS_SURAE
    "771f47cd270b": "94f97770e72c",  # ref_male_wide_rigid
    "9260847b7dde": "dde29d124e90",  # ref_male_wide_elastic
    # changed fields of the rigid default hashed (2026-12-09 to 2026-12-13)
    "3b80048816be": "a932222738db",  # native
    "11f27c9c6331": "75f645f304da",  # ref_male_rigid
    "8903499be40a": "20635ca6dc16",  # elastic
    "3cc58d702c93": "5068c570559d",  # ref_male_elastic
    "6c9a350bf921": "adcf24d61e39",  # ref_male_native_rigid
    "4e308be5c9a0": "84ee91bedd72",  # elastic, COMPLIANT_TRICEPS_SURAE
    "237ab0daa6ee": "94f97770e72c",  # ref_male_wide_rigid
    "e98bec11b8aa": "dde29d124e90",  # ref_male_wide_elastic
    "31be8d893d1e": "022660e65115",  # ref_male_calf_elastic
    "273bdce1a62d": "c6d91628cc1a",  # elastic, toe range and windlass pulley
    "ce219ec110fc": "44136fa355b3",  # ref_male_calf_elastic, toe and pulley: default
}
"""Config hash of a ``myofullbody_v2`` body under an older rule -> its hash now
(:func:`current_body_id`). Until 2026-12-09 every field was hashed; until
2026-12-13 the fields that differ from the rigid default
(``FullbodyV2SpecConfig.rigid()``, :data:`V2_RIGID_MODEL` now). That default's hash
then, ``44136fa355b3``, and its name :data:`V2_MODEL` are the new default's now,
so they are not mapped: a checkpoint of the rigid default written in that window
is told apart by its kinematic fingerprint only."""

LEGACY_NAMES: dict[str, str] = {
    f"{V2_MODEL}@ce219ec110fc": V2_MODEL,
    "myofullbody_v2_calf_elastic_toe": V2_MODEL,
}
"""Model and body names of the body that became the default (2026-12-13) -> the
default's (:func:`current_body_id`)."""


def current_body_id(value: str | None) -> str | None:
    """A stored config hash, model name or body name in the current naming.

    Checkpoints and reports written under an older naming carry other hashes and
    names; :data:`LEGACY_NAMES` and :data:`LEGACY_CONFIG_HASHES` map them.

    Args:
        value: A config hash, a model or body name, or ``None``.
    """
    if value is None:
        return None
    if value in LEGACY_NAMES:
        return LEGACY_NAMES[value]
    prefix = f"{V2_MODEL}@"
    if value.startswith(prefix):
        return prefix + LEGACY_CONFIG_HASHES.get(
            value[len(prefix) :], value[len(prefix) :]
        )
    return LEGACY_CONFIG_HASHES.get(value, value)


def fullbody_v2_model(body: Any = None) -> str:
    """Register the ``myofullbody_v2`` body of config *body* in :data:`MODELS`.

    The default config is :data:`V2_MODEL`, :func:`native_v2_config` is
    :data:`V2_NATIVE_MODEL`, ``FullbodyV2SpecConfig.rigid()`` is
    :data:`V2_RIGID_MODEL`, any other config ``myofullbody_v2@<hash>``, the hash of
    the fields that differ from the defaults (:func:`changed_fields`). All record
    :data:`V2_MODEL` in their clips; the kinematic fingerprint decides which clips
    fit (elastic muscles, sensors or strength factors keep a body's clips; the toe
    range does not).

    Args:
        body: A :class:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig`
            (``None``: the defaults).

    Returns:
        The model name.

    Raises:
        TypeError: If *body* is not a ``FullbodyV2SpecConfig``.
    """
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    body = FullbodyV2SpecConfig() if body is None else body
    if not isinstance(body, FullbodyV2SpecConfig):
        raise TypeError(
            f"body must be a FullbodyV2SpecConfig, not {type(body).__name__}"
        )
    changed = changed_fields(body)
    if not changed:
        name = V2_MODEL
    elif changed == changed_fields(type(body).all_passes_off()):
        name = V2_NATIVE_MODEL
    elif changed == changed_fields(type(body).rigid()):
        name = V2_RIGID_MODEL
    else:
        name = f"{V2_MODEL}@{_config_hash(body)}"
    if name not in MODELS:
        plantar = body.enable_jrf_sensors and "plantar" in body.jrf_sensor_groups
        MODELS[name] = MimicModelCfg(
            name=name,
            build_spec=functools.partial(_fullbody_v2_spec, body),
            tracked_bodies=_TRACKED_BODIES,
            foot_bodies=_FOOT_BODIES,
            muscle_tendon_expr=_MUSCLE_TENDONS,
            clip_model=V2_MODEL,
            smplh_map=DEFAULT_MODEL,
            njmax=body.njmax,
            nconmax=body.nconmax,
            contact_sensor_maxmatch=32 if plantar else None,
            body_cfg=body,
        )
    return name


def subject_model(record: str | Path, base: Any = V2_MODEL) -> str:
    """Register the subject body of a record on a base body; returns its model name.

    Args:
        record: Subject-body record
            (:func:`~myosuite.core.fullbody_v2.subject_bodies.write_record`).
        base: A ``FullbodyV2SpecConfig``, or the name of a registered v2 body
            (:data:`V2_MODEL`, :data:`V2_NATIVE_MODEL`, :data:`V2_RIGID_MODEL` or
            ``myofullbody_v2@<hash>``).

    Raises:
        ValueError: If *base* is not a v2 body.
    """
    from myosuite.core.fullbody_v2.subject_bodies import load_record  # noqa: PLC0415

    if isinstance(base, str):
        name = resolve_model(base)
        base = model_cfg(name).body_cfg
        if base is None:
            raise ValueError(f"{name!r} is not a myofullbody_v2 body")
    return fullbody_v2_model(load_record(record).config(base))


def resolve_model(model: str = DEFAULT_MODEL, body: Any = None) -> str:
    """The :data:`MODELS` name of a task's ``model`` and optional body config.

    Args:
        model: Model name.
        body: A ``FullbodyV2SpecConfig`` (only with ``model=V2_MODEL``).

    Raises:
        ValueError: For a body config with a model outside the v2 family.
    """
    if body is None:
        if model == V2_MODEL:
            return fullbody_v2_model()
        if model == V2_NATIVE_MODEL:
            return fullbody_v2_model(native_v2_config())
        if model == V2_RIGID_MODEL:
            from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

            return fullbody_v2_model(FullbodyV2SpecConfig.rigid())
        return model
    if model != V2_MODEL:
        raise ValueError(f"a body config needs model={V2_MODEL!r}, not {model!r}")
    return fullbody_v2_model(body)


def model_cfg(name: str) -> MimicModelCfg:
    """The adapter of model *name*.

    Raises:
        KeyError: For a model the task does not support.
    """
    if name in (V2_MODEL, V2_NATIVE_MODEL, V2_RIGID_MODEL):
        resolve_model(name)
    if name not in MODELS:
        raise KeyError(f"myoMimic has no model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]


def scene_spec(model: MimicModelCfg, self_collisions: bool = True) -> mujoco.MjSpec:
    """The body on a ground plane with the foot contact sensors (the CPU scene).

    Matches the mjlab twin: a plane terrain body ``terrain`` and one contact sensor
    per foot body reading the net force of the ground on it (world frame).
    """
    spec = model.build_spec(self_collisions)
    spec.worldbody.add_body(name=GROUND_BODY).add_geom(
        name=GROUND_BODY, type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01)
    )
    for body in model.foot_bodies:
        spec.add_sensor(
            name=f"{TOUCH_SENSOR}_{body}_force",
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            objname=body,
            reftype=mujoco.mjtObj.mjOBJ_BODY,
            refname=GROUND_BODY,
            intprm=[1 << _CONTACT_FORCE_BIT, _CONTACT_NETFORCE, 1],
        )
    return spec


def model_version(name: str) -> str:
    """Version of the package model *name* comes from (myo_sim for every model so far)."""
    model_cfg(name)
    import myo_sim  # noqa: PLC0415

    return str(myo_sim.__version__)


@functools.lru_cache(maxsize=8)
def kinematic_fingerprint(name: str) -> str:
    """Kinematic fingerprint of model *name*'s body: what its clips are valid for.

    :func:`~myosuite.biomechanics.retarget.kinematic_fingerprint` of
    :func:`compiled_body` (joints, body tree, coupling equalities, foot collision
    geoms), with the landmark bodies and feet of the model's SMPL+H map. Clips whose
    metadata carries it load whatever myo_sim version they were fitted under.
    """
    from myosuite.biomechanics.retarget import (  # noqa: PLC0415
        kinematic_fingerprint as fingerprint,
    )
    from myosuite.biomechanics.retarget_smplh import (  # noqa: PLC0415
        SMPLH_MAPS,
        landmark_bodies,
    )

    smap = SMPLH_MAPS[model_cfg(name).retarget_map]
    return fingerprint(compiled_body(name), landmark_bodies(smap), smap.feet)


@functools.lru_cache(maxsize=8)
def compiled_scene(name: str, self_collisions: bool = True) -> mujoco.MjModel:
    """Compiled :func:`scene_spec` (cached; copy before editing)."""
    return compile_spec(scene_spec(model_cfg(name), self_collisions))


@functools.lru_cache(maxsize=8)
def compiled_body(name: str) -> mujoco.MjModel:
    """The body compiled on its own (no scene), for bookkeeping."""
    return compile_spec(model_cfg(name).build_spec(True))


class ModelInfo:
    """Joint and muscle bookkeeping of a compiled body.

    * root: the body carrying the model's free joint;
    * independent joints: every non-root joint that is not the driven side of a joint
      ``<equality>``, in model order (the joint coordinates of the clips);
    * coupled joints: set from an independent joint by the equality's polynomial;
    * muscles: in actuator order, each driving one tendon.
    """

    def __init__(self, m: mujoco.MjModel):
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError(f"expected one free joint (the root), found {len(free)}")
        self.root_joint_name = m.joint(free[0]).name
        self.root_id = int(m.jnt_bodyid[free[0]])
        self.root_qadr = int(m.jnt_qposadr[free[0]])
        self.root_dadr = int(m.jnt_dofadr[free[0]])
        self.m = m
        self.root_name = m.body(self.root_id).name
        coupled = {}
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT or not m.eq_active0[e]:
                continue
            j2, c = int(m.eq_obj2id[e]), m.eq_data[e, :5].copy()
            if (
                j2 < 0
            ):  # held at qpos0 + polycoef[0]; MuJoCo ignores the other coefficients
                j2, c[1:] = None, 0.0
            coupled[int(m.eq_obj1id[e])] = (j2, c)
        self.coupled = coupled
        """Coupled joint id -> (its independent joint id or ``None``, polycoef[5])."""
        self.couplings = JointCouplings.from_model(m)
        self.joint_ids = [
            j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        ]
        self.joint_names = [m.joint(j).name for j in self.joint_ids]
        self.joint_qadr = m.jnt_qposadr[self.joint_ids].copy()
        self.joint_dadr = m.jnt_dofadr[self.joint_ids].copy()
        self.indep_ids = [j for j in self.joint_ids if j not in coupled]
        self.indep_names = [m.joint(j).name for j in self.indep_ids]
        self.indep_cols = [self.joint_ids.index(j) for j in self.indep_ids]
        self.indep_qadr = m.jnt_qposadr[self.indep_ids].copy()
        self.indep_dadr = m.jnt_dofadr[self.indep_ids].copy()
        if not m.jnt_limited[self.indep_ids].all():
            raise ValueError("every independent joint needs a range")
        self.q_lo, self.q_hi = m.jnt_range[self.indep_ids].T.copy()
        if not (m.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON).all():
            raise ValueError("every actuator must be a tendon-driven muscle")
        self.num_muscles = m.nu
        self.muscle_names = [m.actuator(a).name for a in range(m.nu)]
        self.muscle_tendon_names = [
            m.tendon(int(t)).name for t in m.actuator_trnid[:, 0]
        ]
        self.qpos0 = m.qpos0.copy()
        self.act_adr = m.actuator_actadr + m.actuator_actnum - 1


def root_offset(m: mujoco.MjModel) -> np.ndarray:
    """``R_off`` with ``R_root @ R_off = I`` in the default pose (canonical clip frame)."""
    adr = m.jnt_qposadr[m.body_jntadr[ModelInfo(m).root_id]]
    R_rest = np.zeros(9)
    mujoco.mju_quat2Mat(R_rest, m.qpos0[adr + 3 : adr + 7])
    return R_rest.reshape(3, 3).T.copy()
