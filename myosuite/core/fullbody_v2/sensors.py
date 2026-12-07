# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P2.12: joint-load and plantar sensors.

Joint loads. Each joint cut gets a site at the joint centre of the child body,
aligned with that body's frame (OpenSim convention: x anterior, y superior,
z to the subject's right, on both sides), and a ``force`` and a ``torque``
sensor on it. MuJoCo (CPU >= 3.15 and MuJoCo Warp 4.1) computes them from
``cfrc_int``, the wrench the parent applies to the child's subtree through the
joint, after moving every spatial-tendon force (muscle, ligament, tendon
spring/damper/limit) to ``cfrc_ext`` at the bodies along the tendon path. All
actuators and ligaments of ``myofullbody_v2`` are spatial tendons, so the
sensors read the joint contact (bone-on-bone) force and moment directly: the
force and moment the parent applies to the child at the site, including the
joint-space forces (joint limits, joint springs/damping/armature and the joint
coupling equalities, e.g. the knee's tibia and patella couplings), as OpenSim's
JointReaction defines it. See :mod:`myosuite.biomechanics.joint_loads`.

Plantar pressure. Each foot gets :data:`PLANTAR_REGIONS`: box sites in the
calcaneus or toes frame that tile the space around that body's collision geoms
(the split planes run between the contact points the geoms produce), each with a
``contact`` sensor ``reduce="netforce"`` matching contacts inside the box on that
body, plus one whole-foot sensor (calcaneus subtree). Every contact sensor
reports ``found, force, torque, pos``: the number of matched contacts, the net
force on the foot and the net moment about ``pos`` (world frame), and the
force-weighted contact centroid ``pos``. See :mod:`myosuite.biomechanics.plantar`.

Tendon and actuator sensors are not added: ``ten_length``, ``ten_velocity`` and
``actuator_force`` are already in ``MjData`` on both backends, and 354 or more
sensors per quantity would only copy them.

The pass changes no dynamics: it adds massless, non-colliding sites, sensors,
and the custom numeric ``contact_sensor_maxmatch`` that MuJoCo Warp reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

PREFIX = "jrf_"
"""Name prefix of the joint-load sites and sensors."""

PLANTAR_PREFIX = "plantar_"
"""Name prefix of the plantar sites and sensors."""

SIDES = ("r", "l")


@dataclass(frozen=True)
class JointCut:
    """A joint whose contact force and moment are sensed.

    Attributes:
        name: Cut name; the site is ``jrf_<name>``.
        child: Child body; the sensor reads the wrench its parent applies to
            its subtree.
        anchor: Joint of *child* whose anchor is the joint centre.
    """

    name: str
    child: str
    anchor: str


def _sided(name: str, child: str, anchor: str) -> tuple[JointCut, ...]:
    return tuple(
        JointCut(f"{name}_{s}", f"{child}_{s}", f"{anchor}_{s}") for s in SIDES
    )


JOINT_CUTS: tuple[JointCut, ...] = (
    *_sided("hip", "femur", "hip_flexion"),
    *_sided("knee", "tibia", "knee_angle"),
    *_sided("ankle", "talus", "ankle_angle"),
    *_sided("shoulder", "scapphant", "unrothum_r1"),
    JointCut("l5_s1", "lumbar5", "flex_extension"),
    JointCut("l4_l5", "lumbar4", "L4_L5_FE"),
)
"""Hip (pelvis-femur), knee (femur-tibia; the patella is in the femur's
subtree), ankle (tibia-talus), glenohumeral (scapula-arm: the cut is above the
massless thoracohumeral phantom frames, at the humeral head centre),
L5-S1 (sacrum-L5) and L4-L5."""


@dataclass(frozen=True)
class PlantarRegion:
    """One plantar region of a foot, as a box in a foot body's frame.

    The box bounds are given for the right foot in the body frame (x anterior,
    y superior, z right); the left foot mirrors ``z``. ``None`` stands for an
    unbounded side (:data:`FAR`).

    Attributes:
        name: Region name; the site is ``plantar_<name>_<side>``.
        body: Foot body stem (``calcn`` or ``toes``).
        x: ``(min, max)`` anterior bounds [m].
        z: ``(min, max)`` right-foot lateral bounds [m].
    """

    name: str
    body: str
    x: tuple[float | None, float | None]
    z: tuple[float | None, float | None]


FAR = 0.25
"""Half-extent [m] standing in for an unbounded box side (longer than a foot)."""

SOLE_HALF_HEIGHT = 0.1
"""Half-height [m] of every region box along the body's y axis."""

HEEL_MIDFOOT_X = 0.045
"""Calcaneus-frame x [m] between the heel contact points (capsule ends at
x = 0.010) and the arch ellipsoid (centre x = 0.080)."""

MIDFOOT_FOREFOOT_X = 0.11
"""Calcaneus-frame x [m] between the arch ellipsoid and the metatarsal-head
contact points (capsule ends at x = 0.140 and 0.175)."""

TOE_SPLIT_Z = 0.0
"""Toes-frame z [m] between the hallux-side and lesser-toe-side ends of the
toe capsules (z <= -0.020 and z >= 0.033 on the right foot)."""

PLANTAR_REGIONS: tuple[PlantarRegion, ...] = (
    PlantarRegion("heel_medial", "calcn", (None, HEEL_MIDFOOT_X), (None, 0.0)),
    PlantarRegion("heel_lateral", "calcn", (None, HEEL_MIDFOOT_X), (0.0, None)),
    PlantarRegion(
        "midfoot", "calcn", (HEEL_MIDFOOT_X, MIDFOOT_FOREFOOT_X), (None, None)
    ),
    PlantarRegion("met_medial", "calcn", (MIDFOOT_FOREFOOT_X, None), (None, 0.0)),
    PlantarRegion("met_lateral", "calcn", (MIDFOOT_FOREFOOT_X, None), (0.0, None)),
    PlantarRegion("hallux", "toes", (None, None), (None, TOE_SPLIT_Z)),
    PlantarRegion("lesser_toes", "toes", (None, None), (TOE_SPLIT_Z, None)),
)
"""Seven regions per foot. ``myofullbody_v2``'s foot touches the floor at most
at nine points: the two ends of the medial (``foot_col1``) and lateral
(``foot_col3``) heel-to-metatarsal capsules, the arch ellipsoid
(``foot_col4``) and the two ends of each toe capsule (``bofoot_col1/2``), so
metatarsal heads 1-5 resolve into a medial (MT1) and a lateral (MT5) point and
the toes into a hallux side and a lesser-toe side."""

FOOT_TOTAL = "foot"
"""Region name of the whole-foot sensor (calcaneus subtree, toes included)."""

CONTACT_DATA = "found force torque pos"
"""Fields of every plantar contact sensor (10 numbers)."""

CONTACT_SENSOR_DIM = 10

CONTACT_SENSOR_MAXMATCH = 32
"""MuJoCo Warp's per-sensor match buffer (default 64): twice the worst match
count measured over the contacts tests' 1024 worst-case poses (10, a whole foot
in the lying poses)."""

REGION_POINTS: dict[str, int] = {
    "heel_medial": 1,
    "heel_lateral": 1,
    "midfoot": 1,
    "met_medial": 1,
    "met_lateral": 1,
    "hallux": 2,
    "lesser_toes": 2,
}
"""Foot contact points (capsule ends, ellipsoid centre) each region must hold."""

SPLIT_MARGIN = 0.005
"""Least distance [m] of a contact point from a region's split planes."""

_NETFORCE = 3
"""``reduce="netforce"`` in a contact sensor's ``intprm[1]``."""

_FOOT_GEOMS = {
    "calcn": ("foot_col1", "foot_col3", "foot_col4"),
    "forefoot": ("forefoot_col1", "forefoot_col3", "forefoot_col4"),
    "toes": ("bofoot_col1", "bofoot_col2"),
}

SPLIT_HEEL_MIDFOOT_X = 0.02
"""Split foot (P2.10 midfoot): calcaneus-frame x [m] between the heel contact
points (capsule ends at x = 0.010) and the rearfoot arch ellipsoid centre
(x = 0.030); the cut ends of the rearfoot capsules (x = 0.055 and 0.075) fall
in ``midfoot``."""

SPLIT_FOREFOOT_Z = 0.003
"""Split foot: forefoot-frame z [m] between the medial column (capsule at
z = -0.027, ellipsoid centre at z = -0.007) and the lateral one (capsule at
z = +0.013); right foot."""

SPLIT_PLANTAR_REGIONS: tuple[PlantarRegion, ...] = (
    PlantarRegion("heel_medial", "calcn", (None, SPLIT_HEEL_MIDFOOT_X), (None, 0.0)),
    PlantarRegion("heel_lateral", "calcn", (None, SPLIT_HEEL_MIDFOOT_X), (0.0, None)),
    PlantarRegion("midfoot", "calcn", (SPLIT_HEEL_MIDFOOT_X, None), (None, None)),
    PlantarRegion("met_medial", "forefoot", (None, None), (None, SPLIT_FOREFOOT_Z)),
    PlantarRegion("met_lateral", "forefoot", (None, None), (SPLIT_FOREFOOT_Z, None)),
    PlantarRegion("hallux", "toes", (None, None), (None, TOE_SPLIT_Z)),
    PlantarRegion("lesser_toes", "toes", (None, None), (TOE_SPLIT_Z, None)),
)
"""The seven regions (same names and order) on the split foot of the midfoot
pass: the heel and midfoot on the rearfoot (``calcn``), the medial and lateral
columns of the whole forefoot segment (navicular/cuboid to the metatarsal
heads) on ``forefoot``."""

SPLIT_REGION_POINTS: dict[str, int] = {
    "heel_medial": 1,
    "heel_lateral": 1,
    "midfoot": 3,
    "met_medial": 3,
    "met_lateral": 2,
    "hallux": 2,
    "lesser_toes": 2,
}
"""Contact points per region on the split foot."""


def plantar_regions(spec: mujoco.MjSpec) -> tuple[PlantarRegion, ...]:
    """The plantar regions of *spec*'s foot (split when it has the midfoot joint)."""
    split = spec.body("forefoot_r") is not None
    return SPLIT_PLANTAR_REGIONS if split else PLANTAR_REGIONS


def _region_points(spec: mujoco.MjSpec) -> dict[str, int]:
    split = spec.body("forefoot_r") is not None
    return SPLIT_REGION_POINTS if split else REGION_POINTS


def joint_site(cut: JointCut) -> str:
    """Site name of *cut*."""
    return PREFIX + cut.name


def joint_force_sensor(cut: JointCut) -> str:
    """Force sensor name of *cut*."""
    return f"{PREFIX}{cut.name}_force"


def joint_torque_sensor(cut: JointCut) -> str:
    """Torque sensor name of *cut*."""
    return f"{PREFIX}{cut.name}_torque"


def plantar_name(region: str, side: str) -> str:
    """Site and sensor name of a plantar *region* (or :data:`FOOT_TOTAL`)."""
    return f"{PLANTAR_PREFIX}{region}_{side}"


def region_box(region: PlantarRegion, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-size of *region*'s box in its body frame on *side*."""
    xlo = -FAR if region.x[0] is None else region.x[0]
    xhi = FAR if region.x[1] is None else region.x[1]
    zlo = -FAR if region.z[0] is None else region.z[0]
    zhi = FAR if region.z[1] is None else region.z[1]
    if side == "l":
        zlo, zhi = -zhi, -zlo
    centre = np.array([(xlo + xhi) / 2, 0.0, (zlo + zhi) / 2])
    half = np.array([(xhi - xlo) / 2, SOLE_HALF_HEIGHT, (zhi - zlo) / 2])
    return centre, half


def sensor_names(cfg: FullbodyV2SpecConfig) -> list[str]:
    """Names of the sensors this pass adds for *cfg*'s ``jrf_sensor_groups``.

    Args:
        cfg: Builder config.

    Returns:
        Sensor names in insertion order.
    """
    names = []
    if "joint_loads" in cfg.jrf_sensor_groups:
        for cut in JOINT_CUTS:
            names += [joint_force_sensor(cut), joint_torque_sensor(cut)]
    if "plantar" in cfg.jrf_sensor_groups:
        for side in SIDES:
            names += [plantar_name(r.name, side) for r in PLANTAR_REGIONS]
            names.append(plantar_name(FOOT_TOTAL, side))
    return names


def _check_preconditions(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> None:
    unknown = set(cfg.jrf_sensor_groups) - {"joint_loads", "plantar"}
    if unknown:
        raise ValueError(f"Unknown jrf_sensor_groups {sorted(unknown)}")
    if "joint_loads" in cfg.jrf_sensor_groups:
        for cut in JOINT_CUTS:
            joint = spec.joint(cut.anchor)
            if spec.body(cut.child) is None or joint is None:
                raise ValueError(
                    f"Joint cut {cut.name!r}: {cut.child}/{cut.anchor} missing"
                )
            if joint.parent.name != cut.child:
                raise ValueError(
                    f"Joint {cut.anchor!r} is on {joint.parent.name!r}, not {cut.child!r}"
                )
    if "plantar" in cfg.jrf_sensor_groups:
        for side in SIDES:
            bodies = {r.body for r in plantar_regions(spec)}
            for body, geoms in _FOOT_GEOMS.items():
                if body not in bodies:
                    continue
                for stem in geoms:
                    geom = spec.geom(f"{stem}_{side}")
                    if geom is None or geom.parent.name != f"{body}_{side}":
                        raise ValueError(
                            f"Foot geom {stem}_{side} is not on {body}_{side}; the "
                            "plantar regions assume myo_sim's foot (revisit after P2.10)"
                        )
            expected = _region_points(spec)
            for region in plantar_regions(spec):
                inside = _points_inside(spec, region, side)
                if inside != expected[region.name]:
                    raise ValueError(
                        f"Region {region.name}_{side} holds {inside} foot contact "
                        f"points, expected {expected[region.name]}"
                    )


def _capsule_ends(geom: mujoco.MjsGeom) -> np.ndarray:
    """End-sphere centres of a capsule (fromto or pos/quat/half-length), body frame."""
    fromto = np.asarray(geom.fromto, dtype=float)
    if not np.isnan(fromto[0]):
        return fromto.reshape(2, 3)
    axis = np.zeros(3)
    mujoco.mju_rotVecQuat(axis, np.array([0.0, 0.0, 1.0]), np.asarray(geom.quat, float))
    pos = np.asarray(geom.pos, dtype=float)
    return np.stack([pos - geom.size[1] * axis, pos + geom.size[1] * axis])


def _contact_points(geom: mujoco.MjsGeom) -> np.ndarray:
    """Where a foot geom touches a flat floor under the foot: capsule ends or centre."""
    if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return _capsule_ends(geom)
    return np.asarray(geom.pos, dtype=float)[None]


def _points_inside(spec: mujoco.MjSpec, region: PlantarRegion, side: str) -> int:
    """Foot contact points strictly inside *region*'s box by :data:`SPLIT_MARGIN`."""
    centre, half = region_box(region, side)
    count = 0
    for stem in _FOOT_GEOMS[region.body]:
        for point in _contact_points(spec.geom(f"{stem}_{side}")):
            if np.all(np.abs(point - centre) <= half - SPLIT_MARGIN):
                count += 1
    return count


def _present(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> bool:
    names = sensor_names(cfg)
    have = [spec.sensor(n) is not None for n in names]
    if all(have):
        return True
    if any(have):
        raise ValueError("Some P2.12 sensors exist and others do not; rebuild the spec")
    return False


def _add_joint_loads(spec: mujoco.MjSpec) -> None:
    for cut in JOINT_CUTS:
        body = spec.body(cut.child)
        site = body.add_site(
            name=joint_site(cut), pos=list(spec.joint(cut.anchor).pos), group=5
        )
        site.rgba = [0.0, 0.0, 0.0, 0.0]
        for name, kind in (
            (joint_force_sensor(cut), mujoco.mjtSensor.mjSENS_FORCE),
            (joint_torque_sensor(cut), mujoco.mjtSensor.mjSENS_TORQUE),
        ):
            spec.add_sensor(
                name=name,
                type=kind,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=site.name,
            )


def _add_contact_sensor(
    spec: mujoco.MjSpec,
    name: str,
    objtype: mujoco.mjtObj,
    objname: str,
    reftype: mujoco.mjtObj,
    refname: str,
) -> None:
    order = ("found", "force", "torque", "dist", "pos", "normal", "tangent")
    data_bits = sum(1 << order.index(f) for f in CONTACT_DATA.split())
    spec.add_sensor(
        name=name,
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=objtype,
        objname=objname,
        reftype=reftype,
        refname=refname,
        intprm=[data_bits, _NETFORCE, 1],
    )


def _add_plantar(spec: mujoco.MjSpec) -> None:
    for side in SIDES:
        for region in plantar_regions(spec):
            body = f"{region.body}_{side}"
            centre, half = region_box(region, side)
            site = spec.body(body).add_site(
                name=plantar_name(region.name, side),
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=centre.tolist(),
                size=half.tolist(),
                group=5,
            )
            site.rgba = [0.0, 0.0, 0.0, 0.0]
            _add_contact_sensor(
                spec,
                site.name,
                mujoco.mjtObj.mjOBJ_SITE,
                site.name,
                mujoco.mjtObj.mjOBJ_BODY,
                body,
            )
        _add_contact_sensor(
            spec,
            plantar_name(FOOT_TOTAL, side),
            mujoco.mjtObj.mjOBJ_UNKNOWN,
            "",
            mujoco.mjtObj.mjOBJ_XBODY,
            f"calcn_{side}",
        )
    numeric = spec.numeric("contact_sensor_maxmatch")
    if numeric is None:
        spec.add_numeric(name="contact_sensor_maxmatch", data=[CONTACT_SENSOR_MAXMATCH])
    elif float(numeric.data[0]) < CONTACT_SENSOR_MAXMATCH:
        raise ValueError(
            f"contact_sensor_maxmatch is {numeric.data[0]}, below {CONTACT_SENSOR_MAXMATCH}"
        )


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the joint-load and plantar sites and sensors of *cfg* in place.

    Adds, for the groups in ``cfg.jrf_sensor_groups``: ``"joint_loads"``, the
    :data:`JOINT_CUTS` sites with a force and a torque sensor each (60 numbers);
    ``"plantar"``, the :data:`PLANTAR_REGIONS` box sites and one contact sensor
    per region and per foot (160 numbers) and the ``contact_sensor_maxmatch``
    numeric. Edits nothing else. Idempotent.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If a joint, body or foot geom the sensors assume is missing
            or moved, a group is unknown, or only part of the sensors exist.
    """
    _check_preconditions(spec, cfg)
    if _present(spec, cfg):
        return spec
    if "joint_loads" in cfg.jrf_sensor_groups:
        _add_joint_loads(spec)
    if "plantar" in cfg.jrf_sensor_groups:
        _add_plantar(spec)
    return spec
