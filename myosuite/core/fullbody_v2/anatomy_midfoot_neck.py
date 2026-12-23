# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P2.10: midfoot (Chopart) joint (on by default) and muscled cervical spine (opt-in).

Neck (``enable_neck``). myo_sim's head is a rigid body on the torso (its
``neck`` body holds a single cervical mesh). This pass replaces it with
Mortensen et al. (2018)'s HYOID 1.2 neck (:mod:`~myosuite.core.fullbody_v2.data.neck_params`):

- seven vertebral bodies ``cerv7`` ... ``cerv1`` between ``torso`` and ``head``
  (the skull), with the source's body frames (translation only) anchored on
  myo_sim's T1 (``neck_skeleton.json`` record ``anchor``); the source geometry is
  not scaled;
- three hinges per level (``<level>_FE``, ``_LB``, ``_AR``, applied in that
  order, as the source's ``SpatialTransform``); the six independent coordinates
  live on the ``C7_T1`` (``pitch2/roll2/yaw2``) and ``C1_C2``
  (``pitch1/roll1/yaw1``) hinges, and every other level follows its master
  through a joint equality with the source share ratio. A MuJoCo hinge turns its
  body by its own value, so the masters are **segmental** angles; the source
  coordinate is the sum over its levels (:func:`neck_coordinate`);
- per-level hinge stiffness from the source bushings, damping lumped on the
  masters (record ``passive_stiffness``);
- the 72 muscles as native rigid-tendon MuJoCo muscles on straight spatial
  tendons, right side from the data and left side mirrored;
- the skull and vertebral masses carved from myo_sim's head and neck, so the
  body mass is unchanged (records ``skull_mass``, ``neck_mass_budget``,
  ``vertebra_inertia``); the cervical mesh is split among the vertebrae.

Midfoot (``enable_midfoot``). A sagittal Chopart hinge splits the foot into rearfoot
and forefoot (``forefoot_<side>``). The hinge has no spring of its own: a pull-only
fixed tendon with non-negative polynomial stiffness (:func:`rise_ligament`) resists
arch rise, and another (:func:`plantar_ligament`) the arch's flattening; both are
fitted to in-vivo measurements
(:mod:`~myosuite.core.fullbody_v2.data.midfoot_params`). :func:`arch_state` solves
the quasi-static arch on a flat floor.

Forefoot corrections (``fix_toe_axis``, ``fix_toe_range``, ``fix_windlass_pulley``,
``fix_forefoot_contacts``), opt-in:

- (``fix_toe_axis``) the toe (MTP) hinge through the first and fifth metatarsal
  head centres (:func:`metatarsal_head_spheres`, :data:`TOE_AXIS_SOURCES`);
  myo_sim's axis runs 25 mm (MT1) to 10 mm (MT5) distal to them and 5.5 mm low,
  so a dorsiflexed toe swings below where the phalanx rolls on the head. The path
  sites next to the joint move with the hinge, so the tendons keep their course
  around it; the pulleys and the metatarsal-head capsule are built on the hinge,
  so they follow it, and with ``fix_forefoot_contacts`` the sole capsules end
  where the plantar plate begins, leaving the sole under the heads to the toes;
- the toe (MTP) joint's dorsiflexion limit at the measured passive range
  (:data:`TOE_DORSIFLEXION_LIMIT_DEG`) instead of myo_sim's -30 deg, which
  walking exceeds;
- the plantar fascia (``lig_PF``) wrapped over a metatarsal-head pulley of the
  measured radius (:data:`METATARSAL_HEAD_RADIUS`) on the MTP axis; on a straight
  path its moment arm about the MTP falls to zero as the toes dorsiflex;
- (``fix_forefoot_contacts``) a contact capsule under the metatarsal heads on the
  MTP axis (:func:`metatarsal_head_geom`). myo_sim's sole capsules end 1.8 cm
  (lateral) to 2.6 cm (medial) behind that axis, so once the heel rises the
  metatarsals lose the floor and the toes carry the whole forefoot load through
  the toe joint; in walking the centre of pressure rests under the metatarsal
  heads at heel rise and passes onto the toes only later. The toes carry it: the
  heads roll on the plantar plate and sesamoids, which stay with the proximal
  phalanges, so the skin under them does not slide while the heel rises.

With every toggle off the pass does not run and the model is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.couplings import BASE_SOLREF, DAMPRATIO
from myosuite.core.fullbody_v2.data.midfoot_params import (
    MidfootParams,
    load_midfoot_params,
)
from myosuite.core.fullbody_v2.data.neck_params import (
    AXES,
    AXIS_VECTORS,
    BODIES,
    COORDINATES,
    LEVELS,
    MASTER_LEVEL,
    NeckData,
    NeckMuscle,
    load_neck_data,
)

SIDES = ("r", "l")

T1_GEOM = "torso_geom_12"
"""myo_sim's T1 vertebra mesh."""

T1_ANTERIOR_FRACTION = 0.3
"""Anterior share of the T1 mesh vertices that stands for its vertebral body."""

CERVICAL_MESH_GEOM = "hat_cervical"
CERVICAL_COLLISION_GEOM = "hat_cervical_coll"
CERVICAL_COLLISION_BODY = "cerv4"
"""Body that carries myo_sim's neck collision capsule (mid-cervical)."""

VERTEBRA_RADIUS = 0.05
"""Radius [m] of the solid cylinder that sets each vertebra's inertia."""

_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)
_HINGE = mujoco.mjtJoint.mjJNT_HINGE

FL_SAMPLES = np.linspace(0.45, 1.75, 261)
"""Normalized fiber lengths of the MuJoCo force-length fit."""


# ----------------------------------------------------------------- utilities


def _compiled(spec: mujoco.MjSpec) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def _pose(data: mujoco.MjData, body: int) -> tuple[np.ndarray, np.ndarray]:
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, data.xquat[body])
    return data.xpos[body].copy(), rot.reshape(3, 3)


def _relative(
    data: mujoco.MjData, child: int, parent: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(R, p)`` of *child*'s frame in *parent*'s frame."""
    pc, rc = _pose(data, child)
    pp, rp = _pose(data, parent)
    return rp.T @ rc, rp.T @ (pc - pp)


def _quat(rot: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).ravel())
    return q.tolist()


def copy_attrs(src: object, dst: object, skip: Iterable[str] = ()) -> None:
    """Copy every settable attribute of a spec element (except names, ids, parents).

    Args:
        src: Spec element to copy from.
        dst: Spec element of the same kind, edited in place.
        skip: Further attribute names to leave alone.
    """
    skip = {
        "name",
        "id",
        "parent",
        "signature",
        "info",
        "frame",
        "classname",
        "compiler",
        *skip,
    }
    for attr in dir(src):
        if attr.startswith("_") or attr in skip:
            continue
        value = getattr(src, attr)
        if callable(value):
            continue
        try:
            setattr(dst, attr, value)
        except (AttributeError, TypeError):
            pass


def _move_body(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    parent: mujoco.MjsBody,
    pos: Sequence[float],
    quat: Sequence[float],
) -> mujoco.MjsBody:
    """Re-parent a leaf *body* under *parent* at ``(pos, quat)``, keeping its content.

    MjSpec cannot re-parent, and deleting a body deletes the tendons, actuators
    and equalities that reference its elements. So its joints, geoms and sites
    are re-created (same names, attributes and local poses) on a new body first,
    and only the emptied body is deleted.
    """
    if body.first_body() is not None:
        raise ValueError(f"{body.name} has child bodies; only leaf bodies move")
    name = body.name
    new = parent.add_body(pos=list(pos), quat=list(quat))
    copy_attrs(body, new, skip=("pos", "quat", "alt"))
    for kind, add in (
        (mujoco.mjtObj.mjOBJ_JOINT, new.add_joint),
        (mujoco.mjtObj.mjOBJ_GEOM, new.add_geom),
        (mujoco.mjtObj.mjOBJ_SITE, new.add_site),
    ):
        for el in list(body.find_all(kind)):
            copy = add()
            copy_attrs(el, copy)
            el_name = el.name
            spec.delete(el)
            copy.name = el_name
    spec.delete(body)
    new.name = name
    return new


def _split_mesh_geom(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    geom: str,
    assign: Callable[[np.ndarray], np.ndarray],
    targets: Sequence[tuple[mujoco.MjsBody, np.ndarray, np.ndarray]],
) -> None:
    """Split a visual mesh geom among bodies by face.

    Args:
        spec: Spec holding the geom (deleted here).
        model: Compiled copy of *spec* (mesh vertices, geom pose).
        geom: Mesh geom name.
        assign: Maps face centroids in the geom's body frame ``(n, 3)`` to an
            index into *targets*.
        targets: ``(body, R, p)``: each piece's body and the pose of the old
            body frame in it at ``qpos0``.
    """
    gid = model.geom(geom).id
    mid = int(model.geom_dataid[gid])
    verts = geom_vertices(model, geom)
    fadr, fnum = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    faces = model.mesh_face[fadr : fadr + fnum]
    piece = np.asarray(assign(verts[faces].mean(axis=1)))
    old = spec.geom(geom)
    for k, (body, r, p) in enumerate(targets):
        sel = faces[piece == k]
        if not len(sel):
            continue
        used, inverse = np.unique(sel, return_inverse=True)
        mesh = spec.add_mesh(name=f"{old.meshname}_{body.name}")
        mesh.uservert = verts[used].ravel().tolist()
        mesh.userface = inverse.ravel().astype(int).tolist()
        g = body.add_geom(
            name=f"{geom}_{body.name}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            pos=list(p),
            quat=_quat(r),
        )
        for attr in ("material", "rgba", "group", "contype", "conaffinity"):
            setattr(g, attr, getattr(old, attr))
        g.mass = 0.0
    spec.delete(old)


def _readd_geom(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    geom: str,
    body: mujoco.MjsBody,
    rot: np.ndarray,
    pos: np.ndarray,
) -> None:
    """Move a primitive geom to *body*; ``(rot, pos)``: old body frame in *body*."""
    gid = model.geom(geom).id
    old = spec.geom(geom)
    grot = np.zeros(9)
    mujoco.mju_quat2Mat(grot, model.geom_quat[gid])
    new = body.add_geom()
    copy_attrs(old, new, skip=("pos", "quat", "alt", "fromto", "size"))
    new.size = model.geom_size[gid].tolist()
    new.pos = (rot @ model.geom_pos[gid] + pos).tolist()
    new.quat = _quat(rot @ grot.reshape(3, 3))
    spec.delete(old)
    new.name = geom


def _solref(cfg: FullbodyV2SpecConfig) -> list[float]:
    if cfg.fix_couplings:
        return [float(cfg.coupling_timeconst), DAMPRATIO]
    return list(BASE_SOLREF)


# ------------------------------------------------------------ muscle model


@dataclass(frozen=True)
class MujocoCurve:
    """MuJoCo muscle curve parameters fitted to the source's Millard curves.

    Attributes:
        lmin: Lower end of the active force-length curve [L0].
        lmax: Upper end [L0].
        fpmax: Passive force at ``lmax`` [F_max].
        fvmax: Force-velocity plateau.
        active_rmse: RMSE of the active fit over ``0.5 <= L <= 1.6``.
        passive_rmse: RMSE of the passive fit over ``1 <= L <= 1.6``.
    """

    lmin: float
    lmax: float
    fpmax: float
    fvmax: float
    active_rmse: float
    passive_rmse: float


def _mj_fl(length: np.ndarray, lmin: float, lmax: float) -> np.ndarray:
    gp = np.array([0.0, 1.0, 1.0, 1.0, lmin, lmax, 10.0, 0.0, 1.4])
    lr = np.array([0.0, 1.0])
    return -np.array([mujoco.mju_muscleGain(x, 0.0, lr, 1.0, gp) for x in length])


def _mj_fp(length: np.ndarray, lmax: float, fpmax: float) -> np.ndarray:
    bp = np.array([0.0, 1.0, 1.0, 1.0, 0.5, lmax, 10.0, fpmax, 1.4])
    lr = np.array([0.0, 1.0])
    return -np.array([mujoco.mju_muscleBias(x, lr, 1.0, bp) for x in length])


def millard_default_curves(length: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenSim's default Millard 2012 active and passive force-length curves.

    The neck muscles all use OpenSim's default curve parameters except
    ``ActiveForceLengthCurve.minimum_value = 0`` (checked by the neck tests
    against the derived table).
    """
    from myosuite.physics.elastic_muscle import (  # noqa: PLC0415
        ElasticMuscleParams,
        active_force_length,
        passive_force_length,
    )

    x = np.asarray(length, dtype=float)
    p = ElasticMuscleParams.create(
        np.ones(x.size), np.ones(x.size), np.ones(x.size), afl_min_value=0.0
    )
    return active_force_length(x, p), passive_force_length(x, p)


def fit_mujoco_curves() -> MujocoCurve:
    """Least-squares fit of MuJoCo's FL/FP shape to Millard's default curves.

    Active: ``(lmin, lmax)`` over :data:`FL_SAMPLES`; passive: ``fpmax`` (with the
    fitted ``lmax``) over ``1 <= L <= 1.6``. ``fvmax`` is Millard's
    ``max_eccentric_velocity_force_multiplier`` (1.4).
    """
    from scipy.optimize import least_squares  # noqa: PLC0415

    fl, fp = millard_default_curves(FL_SAMPLES)
    act = least_squares(
        lambda x: _mj_fl(FL_SAMPLES, x[0], x[1]) - fl,
        x0=[0.45, 1.8],
        bounds=([0.0, 1.2], [0.95, 2.5]),
    )
    lmin, lmax = (float(v) for v in act.x)
    band = (FL_SAMPLES >= 1.0) & (FL_SAMPLES <= 1.6)
    pas = least_squares(
        lambda x: _mj_fp(FL_SAMPLES[band], lmax, x[0]) - fp[band],
        x0=[1.0],
        bounds=([0.0], [20.0]),
    )
    fpmax = float(pas.x[0])
    band_a = (FL_SAMPLES >= 0.5) & (FL_SAMPLES <= 1.6)
    return MujocoCurve(
        lmin=lmin,
        lmax=lmax,
        fpmax=fpmax,
        fvmax=1.4,
        active_rmse=float(
            np.sqrt(np.mean((_mj_fl(FL_SAMPLES, lmin, lmax) - fl)[band_a] ** 2))
        ),
        passive_rmse=float(
            np.sqrt(np.mean((_mj_fp(FL_SAMPLES[band], lmax, fpmax) - fp[band]) ** 2))
        ),
    )


# ---------------------------------------------------------------- neck names


def neck_joint(level: str, axis: str) -> str:
    """Hinge of *level* about *axis* (``C7_T1_FE`` ...)."""
    return f"{level}_{axis}"


def master_joint(coordinate: str) -> str:
    """The hinge that carries source *coordinate* (``pitch2`` -> ``C7_T1_FE``)."""
    return neck_joint(MASTER_LEVEL[coordinate], COORDINATES[coordinate][0])


def neck_muscle_name(source: str, side: str) -> str:
    """MuJoCo actuator name of source muscle *source* (right-side name) on *side*."""
    return f"{source.lower()}_{side}"


def neck_coordinate(model: mujoco.MjModel, qpos: np.ndarray, coordinate: str) -> float:
    """Source coordinate value [rad]: its master hinge over the master's share.

    Under the couplings this is the source coordinate exactly; the total
    rotation of its levels (their sum) is ``sum(shares)`` times it (the source
    shares sum to 1 within 0.1%).
    """
    axis = COORDINATES[coordinate][0]
    jid = model.joint(master_joint(coordinate)).id
    share = load_neck_data().share(MASTER_LEVEL[coordinate], axis)
    return float(qpos[model.jnt_qposadr[jid]]) / share


def neck_pose(
    coords: Mapping[str, float], data: NeckData | None = None
) -> dict[str, float]:
    """Hinge angles that put the source coordinates at *coords* (others 0)."""
    d = load_neck_data() if data is None else data
    pose = {}
    for name, value in coords.items():
        axis, levels = COORDINATES[name]
        for lv in levels:
            pose[neck_joint(lv, axis)] = d.share(lv, axis) * float(value)
    return pose


def neck_coupling_vector(
    model: mujoco.MjModel, coordinate: str, data: NeckData | None = None
) -> np.ndarray:
    """``dq/dc``: generalized velocity per unit rate of source *coordinate*."""
    d = load_neck_data() if data is None else data
    axis, levels = COORDINATES[coordinate]
    v = np.zeros(model.nv)
    for lv in levels:
        v[model.jnt_dofadr[model.joint(neck_joint(lv, axis)).id]] = d.share(lv, axis)
    return v


def neck_muscles(model: mujoco.MjModel) -> list[int]:
    """Actuator ids of the neck muscles."""
    names = {
        neck_muscle_name(m.name, s) for m in load_neck_data().muscles for s in SIDES
    }
    return [a for a in range(model.nu) if model.actuator(a).name in names]


# ----------------------------------------------------------------- neck pass


def geom_vertices(model: mujoco.MjModel, geom: str) -> np.ndarray:
    """Vertices of a mesh geom in its body frame."""
    gid = model.geom(geom).id
    mid = int(model.geom_dataid[gid])
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
    return model.mesh_vert[adr : adr + num] @ rot.reshape(3, 3).T + model.geom_pos[gid]


def _t1_anchor(model: mujoco.MjModel) -> np.ndarray:
    """Superior endplate centre of myo_sim's T1 body in the torso frame."""
    gid = model.geom(T1_GEOM).id
    if model.body(int(model.geom_bodyid[gid])).name != "torso":
        raise ValueError(f"{T1_GEOM} is not on the torso; revisit anatomy_midfoot_neck")
    v = geom_vertices(model, T1_GEOM)
    front = v[v[:, 0] >= np.quantile(v[:, 0], 1.0 - T1_ANTERIOR_FRACTION)]
    return np.array([front[:, 0].mean(), front[:, 1].max(), 0.0])


def source_offsets(data: NeckData) -> dict[str, np.ndarray]:
    """Origin of each source body in the source ``spine`` frame at the default pose."""
    out = {"spine": np.zeros(3)}
    parent = "spine"
    for level, body in zip(LEVELS, BODIES, strict=True):
        j = data.joints[level]
        out[body] = (
            out[parent] + np.asarray(j["parent_pos"]) - np.asarray(j["child_pos"])
        )
        parent = body
    return out


def _euler_xyz(angles: Sequence[float]) -> np.ndarray:
    """OpenSim body-fixed X-Y-Z rotation matrix."""
    rot = np.eye(3)
    for axis, a in zip(np.eye(3), angles, strict=True):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, float(a))
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, q)
        rot = rot @ m.reshape(3, 3)
    return rot


def _check_neck_preconditions(spec: mujoco.MjSpec) -> None:
    head = spec.body("head")
    if head is None or spec.body("torso") is None or spec.body("neck") is None:
        raise ValueError(
            "myo_sim head/neck/torso bodies not found; revisit the neck pass"
        )
    if head.parent.name != "neck" or head.first_joint() is not None:
        raise ValueError("head is not myo_sim's rigid head on 'neck'")
    for m in load_neck_data().muscles:
        for s in SIDES:
            if spec.actuator(neck_muscle_name(m.name, s)) is not None:
                raise ValueError(f"actuator {neck_muscle_name(m.name, s)} exists")


def _neck_masses(data: NeckData, budget: float) -> dict[str, float]:
    skull = float(data.records["skull_mass"].value)
    source = {b: float(data.bodies[b]["mass"]) for b in BODIES[:-1]}
    scale = (budget - skull) / sum(source.values())
    if scale <= 0:
        raise ValueError("myo_sim's head is lighter than the source skull")
    return {**{b: m * scale for b, m in source.items()}, "skull": skull}


def _vertebra_inertia(mass: float, height: float) -> list[float]:
    r = VERTEBRA_RADIUS
    side = mass * (3 * r * r + height * height) / 12.0
    return [side, 0.5 * mass * r * r, side]


def _muscle_point(
    body: str,
    pos: Sequence[float],
    side: str,
    data: NeckData,
    shift: np.ndarray,
    girdle: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[str, np.ndarray]:
    """MuJoCo body and local position of a right-side source path point on *side*."""
    p = np.asarray(pos, dtype=float)
    if body in BODIES[:-1]:
        target, local = body, p
    elif body in ("skull", "jaw"):
        target, local = "head", p
    elif body in ("spine", "ribcage"):
        target, local = "torso", p + shift
    elif body in ("rclavicle", "rscapula"):
        weld = data.welds[body]
        in_spine = np.asarray(weld["pos"]) + _euler_xyz(weld["euler"]) @ p
        stem = "clavicle" if "clavicle" in body else "scapula"
        rot, origin = girdle[stem]
        target, local = f"{stem}_r", rot.T @ (in_spine + shift - origin)
    else:
        raise ValueError(f"unexpected source body {body}")
    if side == "l":
        local = local * np.array([1.0, 1.0, -1.0])
        target = target[:-2] + "_l" if target.endswith("_r") else target
    return target, local


def _add_neck_muscle(
    spec: mujoco.MjSpec,
    m: NeckMuscle,
    side: str,
    curve: MujocoCurve,
    points: Sequence[tuple[str, np.ndarray]],
) -> None:
    name = neck_muscle_name(m.name, side)
    tendon = spec.add_tendon(name=f"{name}_tendon")
    for i, (body, local) in enumerate(points):
        site = spec.body(body).add_site(
            name=f"{name}-P{i + 1}", pos=local.tolist(), group=3
        )
        site.size = [0.002, 0.0, 0.0]
        tendon.wrap_site(site.name)
    cos = float(np.cos(m.alpha_0))
    l0 = m.l_opt * cos
    r0, r1 = 0.5, 1.6
    act = spec.add_actuator(name=name, target=tendon.name)
    act.trntype = mujoco.mjtTrn.mjTRN_TENDON
    act.dyntype = mujoco.mjtDyn.mjDYN_MUSCLE
    act.gaintype = mujoco.mjtGain.mjGAIN_MUSCLE
    act.biastype = mujoco.mjtBias.mjBIAS_MUSCLE
    prm = [r0, r1, m.f_max * cos, 1.0, curve.lmin, curve.lmax, m.v_max]
    prm += [curve.fpmax, curve.fvmax, 0.0]
    act.gainprm = prm
    act.biasprm = prm
    act.dynprm = [m.tau_act, m.tau_deact] + [0.0] * 8
    act.lengthrange = [m.l_ts + r0 * l0, m.l_ts + r1 * l0]
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.ctrlrange = [0.0, 1.0]


def _apply_neck(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> None:
    _check_neck_preconditions(spec)
    data = load_neck_data()
    model, mdata = _compiled(spec)
    torso_id = model.body("torso").id
    head_id = model.body("head").id
    neck_id = model.body("neck").id
    budget = float(model.body_mass[head_id] + model.body_mass[neck_id])
    offsets = source_offsets(data)
    shift = _t1_anchor(model) - np.asarray(data.joints["C7_T1"]["parent_pos"])
    masses = _neck_masses(data, budget)
    girdle = {
        stem: _relative(mdata, model.body(f"{stem}_r").id, torso_id)
        for stem in ("clavicle", "scapula")
    }
    old_neck_rot, old_neck_pos = _relative(mdata, neck_id, torso_id)
    old_head_rot, old_head_pos = _relative(mdata, head_id, torso_id)
    if not (
        np.allclose(old_neck_rot, np.eye(3)) and np.allclose(old_head_rot, np.eye(3))
    ):
        raise ValueError(
            "myo_sim's neck/head frames are rotated; revisit the neck pass"
        )

    solref = _solref(cfg)
    parent = spec.body("torso")
    bodies = {}
    for k, (level, body) in enumerate(zip(LEVELS, BODIES, strict=True)):
        j = data.joints[level]
        pos = np.asarray(j["parent_pos"]) - np.asarray(j["child_pos"])
        if k == 0:
            pos = pos + shift
        if body == "skull":
            new = _move_body(
                spec, spec.body("head"), parent, pos.tolist(), [1, 0, 0, 0]
            )
            src = data.bodies["skull"]
            new.mass = masses["skull"]
            new.ipos = list(src["com"])
            new.inertia = list(src["inertia"])
        else:
            new = parent.add_body(name=body, pos=pos.tolist())
            nxt = data.joints[LEVELS[k + 1]]
            height = float(
                np.linalg.norm(np.asarray(nxt["parent_pos"]) - j["child_pos"])
            )
            new.mass = masses[body]
            new.ipos = list(data.bodies[body]["com"])
            new.inertia = _vertebra_inertia(masses[body], height)
        new.iquat = [1.0, 0.0, 0.0, 0.0]
        new.explicitinertial = True
        for axis in AXES:
            coord = next(
                c for c, (a, lv) in COORDINATES.items() if a == axis and level in lv
            )
            is_master = MASTER_LEVEL[coord] == level
            share = data.share(level, axis)
            lo, hi = data.coordinates[coord]
            jnt = new.add_joint(
                name=neck_joint(level, axis),
                type=_HINGE,
                axis=list(AXIS_VECTORS[axis]),
                pos=list(j["child_pos"]),
            )
            jnt.stiffness = [float(j["stiffness"][axis]), 0.0, 0.0]
            jnt.springref = 0.0
            if is_master:
                jnt.range = [share * lo, share * hi]
                jnt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                lumped = sum(
                    data.joints[lv]["damping"][axis] * data.share(lv, axis) ** 2
                    for lv in COORDINATES[coord][1]
                )
                jnt.damping = [lumped / share**2, 0.0, 0.0]
            else:
                jnt.limited = mujoco.mjtLimited.mjLIMITED_FALSE
                jnt.damping = [0.0, 0.0, 0.0]
        bodies[body] = new
        parent = new

    for coord, (axis, levels) in COORDINATES.items():
        master = MASTER_LEVEL[coord]
        for lv in levels:
            if lv == master:
                continue
            eq = spec.add_equality(
                name=f"{neck_joint(lv, axis)}_con",
                type=mujoco.mjtEq.mjEQ_JOINT,
                name1=neck_joint(lv, axis),
                name2=neck_joint(master, axis),
                objtype=mujoco.mjtObj.mjOBJ_JOINT,
            )
            ratio = data.share(lv, axis) / data.share(master, axis)
            eq.data = [0.0, ratio, 0.0, 0.0, 0.0] + [0.0] * (len(eq.data) - 5)
            eq.solref = solref

    # The cervical mesh is cut into seven equal height bands, C7 (lowest) to C1,
    # each kept at its qpos0 pose relative to its vertebra's new origin.
    origin = {b: offsets[b] + shift for b in BODIES}
    y = geom_vertices(model, CERVICAL_MESH_GEOM)[:, 1]
    lo, height = y.min(), np.ptp(y)

    def band(c: np.ndarray) -> np.ndarray:
        return np.clip(((c[:, 1] - lo) / height * 7).astype(int), 0, 6)

    targets = [(bodies[b], np.eye(3), old_neck_pos - origin[b]) for b in BODIES[:-1]]
    _split_mesh_geom(spec, model, CERVICAL_MESH_GEOM, band, targets)
    coll = CERVICAL_COLLISION_BODY
    _readd_geom(
        spec,
        model,
        CERVICAL_COLLISION_GEOM,
        bodies[coll],
        np.eye(3),
        old_neck_pos - origin[coll],
    )
    neck = spec.body("neck")
    if neck.first_geom() is not None or neck.first_site() is not None:
        raise ValueError("myo_sim's neck body holds more than the cervical geoms")
    spec.delete(neck)

    curve = fit_mujoco_curves()
    for side in SIDES:
        for m in data.muscles:
            pts = [_muscle_point(b, p, side, data, shift, girdle) for b, p in m.points]
            _add_neck_muscle(spec, m, side, curve, pts)


# -------------------------------------------------------------- midfoot pass

MIDFOOT_JOINT = "midfoot_angle"
"""Stem of the Chopart hinge (``midfoot_angle_r``); positive = arch rise."""

FOREFOOT = "forefoot"
"""Stem of the forefoot body (navicular, cuboid, cuneiforms, metatarsals)."""

FOOT_MESH_GEOM = "foot"
SPLIT_CAPSULES: dict[str, str] = {"foot_col1": "medial", "foot_col3": "lateral"}
"""Heel-to-metatarsal capsules, cut at their column's Chopart line."""

SPLIT_ELLIPSOID = "foot_col4"
"""Arch ellipsoid, cut at the joint centre's x."""

_MIRROR = np.array([1.0, 1.0, -1.0])


PLANTAR_LIGAMENT = "lig_midfoot_plantar"
"""Stem of the pull-only fixed tendon ``L = -midfoot_angle`` with
:attr:`MidfootParams.plantar_stiffness`, taut while the arch flattens."""
RISE_LIGAMENT = "lig_midfoot_dorsal"
"""Stem of the pull-only fixed tendon ``L = midfoot_angle`` with the polynomial
:attr:`MidfootParams.rise_stiffness`, taut while the arch rises."""


def rise_ligament(side: str) -> str:
    """Name of the midfoot arch-rise tendon on *side*."""
    return f"{RISE_LIGAMENT}_{side}"


def plantar_ligament(side: str) -> str:
    """Name of the midfoot plantar-ligament tendon on *side*."""
    return f"{PLANTAR_LIGAMENT}_{side}"


def forefoot_body(side: str) -> str:
    """Forefoot body name on *side*."""
    return f"{FOREFOOT}_{side}"


def midfoot_joint(side: str) -> str:
    """Chopart hinge name on *side*."""
    return f"{MIDFOOT_JOINT}_{side}"


def forefoot_geom(stem: str, side: str) -> str:
    """Forefoot piece of a split rearfoot geom."""
    return f"fore{stem}_{side}"


def _right(v: Sequence[float], side: str) -> np.ndarray:
    """A right-foot calcn-frame point expressed on *side*."""
    p = np.asarray(v, dtype=float)
    return p if side == "r" else p * _MIRROR


def on_forefoot(points: np.ndarray, side: str, p: MidfootParams) -> np.ndarray:
    """Which calcn-frame points (``(n, 3)``) lie distal to the Chopart line."""
    q = np.atleast_2d(points) * (1.0 if side == "r" else _MIRROR)
    split = np.where(
        q[:, 2] < 0.0, float(p.medial_split_x.value), float(p.lateral_split_x.value)
    )
    return q[:, 0] > split


def _hull_mass(points: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Volume, centroid, principal inertia (unit density) and frame of a hull."""
    probe = mujoco.MjSpec()
    mesh = probe.add_mesh(name="m")
    mesh.uservert = np.asarray(points, dtype=float).ravel().tolist()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
    body = probe.worldbody.add_body(name="b")
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", density=1.0)
    m = probe.compile()
    return (
        float(m.body_mass[1]),
        m.body_ipos[1].copy(),
        m.body_inertia[1].copy(),
        m.body_iquat[1].copy(),
    )


def _piece_name(name: str) -> str:
    stem, side = name.rsplit("_", 1)
    return forefoot_geom(stem, side)


def _split_capsule(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    name: str,
    split_x: float,
    fore: mujoco.MjsBody,
    joint: np.ndarray,
) -> None:
    gid = model.geom(name).id
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
    axis = rot.reshape(3, 3)[:, 2]
    half = float(model.geom_size[gid, 1])
    ends = model.geom_pos[gid] + np.outer([-half, half], axis)
    if ends[0, 0] > ends[1, 0]:
        ends = ends[::-1]
    t = (split_x - ends[0, 0]) / (ends[1, 0] - ends[0, 0])
    if not 0.0 < t < 1.0:
        raise ValueError(f"{name} does not cross x = {split_x}")
    cut = ends[0] + t * (ends[1] - ends[0])
    old = spec.geom(name)
    new = fore.add_geom()
    copy_attrs(old, new, skip=("pos", "quat", "alt", "fromto"))
    new.fromto = np.r_[cut - joint, ends[1] - joint].tolist()
    old.fromto = np.r_[ends[0], cut].tolist()
    new.name = _piece_name(name)


def _split_ellipsoid(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    name: str,
    split_x: float,
    fore: mujoco.MjsBody,
    joint: np.ndarray,
) -> None:
    gid = model.geom(name).id
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
    u = rot.reshape(3, 3)[:, 0]
    a = float(model.geom_size[gid, 0])
    centre = model.geom_pos[gid]
    t = (split_x - centre[0]) / u[0]
    if not -a < t < a:
        raise ValueError(f"{name} does not cross x = {split_x}")
    old = spec.geom(name)
    new = fore.add_geom()
    copy_attrs(old, new, skip=("pos", "quat", "alt", "fromto", "size"))
    quat = model.geom_quat[gid].tolist()
    size = model.geom_size[gid].copy()

    def section(tc: float) -> list[float]:
        # The original's cross-section at the piece centre, so each piece stays
        # inside the original ellipsoid (its full section would reach below it).
        f = float(np.sqrt(1.0 - (tc / a) ** 2))
        return [size[1] * f, size[2] * f]

    new.size = [(a - t) / 2, *section((a + t) / 2)]
    new.pos = (centre + u * (a + t) / 2 - joint).tolist()
    new.quat = quat
    old.size = [(a + t) / 2, *section((t - a) / 2)]
    old.pos = (centre + u * (t - a) / 2).tolist()
    old.quat = quat
    old.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    new.name = _piece_name(name)


def _check_midfoot_preconditions(spec: mujoco.MjSpec) -> None:
    for side in SIDES:
        calcn, toes = spec.body(f"calcn_{side}"), spec.body(f"toes_{side}")
        if calcn is None or toes is None or toes.parent.name != calcn.name:
            raise ValueError(f"calcn_{side}/toes_{side} not myo_sim's foot")
        for stem in (*SPLIT_CAPSULES, SPLIT_ELLIPSOID, FOOT_MESH_GEOM):
            geom = spec.geom(f"{stem}_{side}")
            if geom is None or geom.parent.name != calcn.name:
                raise ValueError(f"{stem}_{side} is not on calcn_{side}")


def _apply_midfoot_side(
    spec: mujoco.MjSpec, model: mujoco.MjModel, side: str, p: MidfootParams
) -> None:
    calcn_name = f"calcn_{side}"
    calcn = spec.body(calcn_name)
    joint = _right(p.values("joint_pos"), side)
    axis = np.asarray(p.values("axis"))
    axis = axis if side == "r" else axis * np.array([-1.0, -1.0, 1.0])
    fore = calcn.add_body(name=forefoot_body(side), pos=joint.tolist())
    hinge = fore.add_joint(
        name=midfoot_joint(side), type=_HINGE, axis=axis.tolist(), pos=[0, 0, 0]
    )
    hinge.range = list(p.values("range"))
    hinge.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    hinge.stiffness = [0.0, 0.0, 0.0]
    hinge.springref = 0.0
    hinge.damping = [float(p.damping.value), 0.0, 0.0]
    hinge.armature = float(spec.joint(f"mtp_angle_{side}").armature)
    plantar = spec.add_tendon(name=plantar_ligament(side))
    plantar.wrap_joint(midfoot_joint(side), -1.0)
    plantar.stiffness = [float(p.plantar_stiffness.value), 0.0, 0.0]
    plantar.springlength = [-2.0 * np.pi, 0.0]
    rise = spec.add_tendon(name=rise_ligament(side))
    rise.wrap_joint(midfoot_joint(side), 1.0)
    rise.stiffness = [float(c.value) for c in p.rise_stiffness]
    rise.springlength = [-2.0 * np.pi, float(p.rise_engage.value)]

    toes = spec.body(f"toes_{side}")
    toes_pos = model.body(f"toes_{side}").pos - joint
    _move_body(spec, toes, fore, toes_pos.tolist(), model.body(f"toes_{side}").quat)

    for site in list(calcn.sites):
        if on_forefoot(np.asarray(site.pos), side, p)[0]:
            new = fore.add_site()
            copy_attrs(site, new, skip=("pos",))
            new.pos = (np.asarray(site.pos) - joint).tolist()
            name = site.name
            spec.delete(site)
            new.name = name

    cid = model.body(calcn_name).id
    for stem, column in SPLIT_CAPSULES.items():
        split = getattr(p, f"{column}_split_x").value
        _split_capsule(spec, model, f"{stem}_{side}", split, fore, joint)
    _split_ellipsoid(spec, model, f"{SPLIT_ELLIPSOID}_{side}", joint[0], fore, joint)

    mesh = f"{FOOT_MESH_GEOM}_{side}"
    verts = geom_vertices(model, mesh)
    _split_mesh_geom(
        spec,
        model,
        mesh,
        lambda c: on_forefoot(c, side, p).astype(int),
        [(calcn, np.eye(3), np.zeros(3)), (fore, np.eye(3), -joint)],
    )
    mask = on_forefoot(verts, side, p)
    total = float(model.body_mass[cid])
    vol = {k: _hull_mass(verts[mask == k]) for k in (False, True)}
    vsum = vol[False][0] + vol[True][0]
    for body, k, offset in ((calcn, False, np.zeros(3)), (fore, True, joint)):
        v, com, inertia, iquat = vol[k]
        mass = total * v / vsum
        body.mass = mass
        body.ipos = (com - offset).tolist()
        body.inertia = (inertia * mass / v).tolist()
        body.iquat = iquat.tolist()
        body.explicitinertial = True


def _split_pairs(spec: mujoco.MjSpec) -> None:
    """Give every contact pair of a split geom the same pair for its forefoot piece."""
    stems = (*SPLIT_CAPSULES, SPLIT_ELLIPSOID)
    pieces = {
        f"{stem}_{s}": (f"{stem}_{s}", forefoot_geom(stem, s))
        for stem in stems
        for s in SIDES
    }
    for pair in list(spec.pairs):
        g1, g2 = pair.geomname1, pair.geomname2
        if g1 not in pieces and g2 not in pieces:
            continue
        for a in pieces.get(g1, (g1,)):
            for b in pieces.get(g2, (g2,)):
                if (a, b) == (g1, g2):
                    continue
                new = spec.add_pair()
                copy_attrs(pair, new, skip=("geomname1", "geomname2"))
                new.geomname1, new.geomname2 = a, b
                new.name = f"{a}_{b}"


def _apply_midfoot(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> None:
    del cfg
    _check_midfoot_preconditions(spec)
    p = load_midfoot_params()
    model, _ = _compiled(spec)
    for side in SIDES:
        _apply_midfoot_side(spec, model, side, p)
    _split_pairs(spec)


# ------------------------------------------------------------ arch analysis

NAVICULAR = (0.075, 0.040, -0.011)
"""Talonavicular point in ``calcn_r`` at qpos0 (a forefoot point: the navicular)."""

PLANTAR_FASCIA = "lig_PF"
"""Stem of the plantar-fascia tendon added by the ligament pass."""

SUSTENTACULUM_TENDON = "fhl"
"""Muscle whose first calcaneal path site, in its groove under the sustentaculum tali,
is the apex of the medial longitudinal arch angle (:attr:`ArchState.mla_angle`)."""


@dataclass(frozen=True)
class ArchState:
    """Quasi-static two-segment arch on a flat floor.

    Attributes:
        angle: Midfoot angle [rad] (negative = arch drop).
        load: Vertical load at the ankle [N].
        navicular_height: Height of :data:`NAVICULAR` above the heel-ball line [m].
        fascia_strain: Plantar-fascia strain (0 below slack).
        fascia_force: Plantar-fascia tension [N].
        ball_force: Floor reaction under the first metatarsal head [N].
        mla_angle: Medial longitudinal arch angle [rad] as Welte et al. (2018) define
            it, projected on the sagittal plane: at the sustentaculum tali between the
            posterior heel and the first metatarsal head centre; it grows as the arch
            flattens.
    """

    angle: float
    load: float
    navicular_height: float
    fascia_strain: float
    fascia_force: float
    ball_force: float
    mla_angle: float


def _arch_points(model: mujoco.MjModel, side: str) -> dict[str, np.ndarray]:
    calcn = model.body(f"calcn_{side}").id
    fore = model.body(forefoot_body(side)).id
    heel_geom = model.geom(f"foot_col1_{side}").id
    ball_geom = model.geom(forefoot_geom("foot_col1", side)).id

    def end(gid: int, front: bool) -> np.ndarray:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
        axis = rot.reshape(3, 3)[:, 2]
        ends = model.geom_pos[gid] + np.outer([-1, 1], axis) * model.geom_size[gid, 1]
        e = ends[np.argmax(ends[:, 0])] if front else ends[np.argmin(ends[:, 0])]
        return e - np.array([0.0, model.geom_size[gid, 0], 0.0])

    joint = model.body_pos[fore].copy()
    tendon = model.tendon(f"{SUSTENTACULUM_TENDON}_{side}_tendon").id
    sites = [
        int(model.wrap_objid[w])
        for w in range(
            model.tendon_adr[tendon],
            model.tendon_adr[tendon] + model.tendon_num[tendon],
        )
        if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_SITE
    ]
    sust = next(
        model.site_pos[i].copy() for i in sites if model.site_bodyid[i] == calcn
    )
    return {
        "heel": end(heel_geom, front=False),
        "ball_f": end(ball_geom, front=True),
        "nav_f": _right(NAVICULAR, side) - joint,
        "mt1_f": metatarsal_head_spheres(model, side)["mt1"][0] - joint,
        "sust": sust,
        "ankle": -model.body_pos[calcn].copy(),
        "joint": joint,
        "axis": model.jnt_axis[model.joint(midfoot_joint(side)).id].copy(),
    }


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, angle)
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def arch_state(
    model: mujoco.MjModel,
    load: float,
    *,
    side: str = "r",
    mtp: float = 0.0,
    stiffness: float | None = None,
    muscles: Mapping[str, float] | None = None,
) -> ArchState:
    """Equilibrium of the arch under a vertical *load* at the ankle (sagittal statics).

    The heel (posterior end of ``foot_col1``) and the first metatarsal head
    (anterior end of ``forefoot_col1``) rest on a flat floor; the rearfoot
    pitches so both touch it. The floor reaction under the ball follows from the
    moment balance about the heel, and the midfoot hinge balances its moment
    about the joint against the plantar-fascia tendon (the model's own tendon length
    and moment arm at ``mtp``), the rise element (:func:`rise_ligament`) once the
    arch rises and the plantar ligament (:func:`plantar_ligament`) once it
    flattens. The toes carry no load.

    Args:
        model: Compiled model with the midfoot pass.
        load: Vertical load through the ankle [N].
        side: Foot.
        mtp: MTP angle [rad] (negative = toe dorsiflexion, the windlass).
        stiffness: Linear midfoot spring [N m/rad] in both directions, replacing the
            model's joint spring, rise element and plantar ligament; default the
            model's.
        muscles: Native MuJoCo muscles (actuator name -> activation) whose
            isometric force, passive force included, also acts on the midfoot.

    Returns:
        The first equilibrium reached from the neutral arch (midfoot angle 0) in the
        direction the net moment turns it, so a slack range of the arch springs
        resolves to its end nearest neutral; the joint limit when there is none
        in the range, as the limit would hold the arch there.
    """

    pts = _arch_points(model, side)
    jid = model.joint(midfoot_joint(side)).id
    k = float(model.jnt_stiffness[jid]) if stiffness is None else stiffness
    lig = model.tendon(plantar_ligament(side)).id
    k_plantar = 0.0 if stiffness is not None else float(model.tendon_stiffness[lig])
    engage = float(model.tendon_lengthspring[lig, 1])
    rid = model.tendon(rise_ligament(side)).id
    rise_poly = (
        np.zeros(3)
        if stiffness is not None
        else np.r_[model.tendon_stiffness[rid], model.tendon_stiffnesspoly[rid]]
    )
    rise_engage = float(model.tendon_lengthspring[rid, 1])
    tendon = model.tendon(f"{PLANTAR_FASCIA}_{side}").id
    slack = float(model.tendon_lengthspring[tendon, 1])
    kf = float(model.tendon_stiffness[tendon])
    data = mujoco.MjData(model)
    dof = model.jnt_dofadr[jid]
    acts = {model.actuator(n).id: float(a) for n, a in (muscles or {}).items()}

    def fascia(theta: float) -> tuple[float, float]:
        data.qpos[:] = model.qpos0
        data.qpos[model.jnt_qposadr[jid]] = theta
        data.qpos[model.jnt_qposadr[model.joint(f"mtp_angle_{side}").id]] = mtp
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        stretch = float(data.ten_length[tendon]) - slack
        dl = tendon_jacobian(model, data, tendon)[dof]
        return max(stretch, 0.0), dl

    def muscle_moment() -> float:
        total = 0.0
        for a, act in acts.items():
            t = model.actuator_trnid[a, 0]
            tension = native_muscle_tension(model, a, float(data.ten_length[t]), act)
            total -= tension * tendon_jacobian(model, data, t)[dof]
        return total

    def geometry(theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = _rot(pts["axis"], theta)
        ball = pts["joint"] + r @ pts["ball_f"]
        nav = pts["joint"] + r @ pts["nav_f"]
        u = ball - pts["heel"]
        u[2] = 0.0
        u /= np.linalg.norm(u)
        n = np.array([-u[1], u[0], 0.0])
        return ball, nav, u, n

    def mla(theta: float) -> float:
        mt1 = pts["joint"] + _rot(pts["axis"], theta) @ pts["mt1_f"]
        back, front = pts["heel"] - pts["sust"], mt1 - pts["sust"]
        planar = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        a, b = planar @ back, planar @ front
        return float(np.arccos(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))

    def residual(theta: float) -> float:
        ball, _, u, n = geometry(theta)
        ball_force = (
            load * ((pts["ankle"] - pts["heel"]) @ u) / ((ball - pts["heel"]) @ u)
        )
        lever = np.cross(pts["axis"], ball - pts["joint"])
        q_ground = ball_force * float(n @ lever)
        stretch, dl = fascia(theta)
        plantar = k_plantar * max(-theta - engage, 0.0)
        x = max(theta - rise_engage, 0.0)
        rise = rise_poly @ np.array([x, x**2, x**3])
        return (
            q_ground - k * theta + plantar - rise - kf * stretch * dl + muscle_moment()
        )

    lo, hi = model.jnt_range[jid]
    sign = np.sign(residual(0.0))
    end = float(hi if sign > 0 else lo)
    if sign == 0.0:
        theta = 0.0
    elif np.sign(residual(end)) == sign:
        theta = end
    else:
        near, far = 0.0, end
        while abs(far - near) > 1e-10:
            mid = 0.5 * (near + far)
            near, far = (mid, far) if np.sign(residual(mid)) == sign else (near, mid)
        theta = far
    ball, nav, u, n = geometry(theta)
    stretch, _ = fascia(theta)
    ball_force = load * ((pts["ankle"] - pts["heel"]) @ u) / ((ball - pts["heel"]) @ u)
    return ArchState(
        angle=float(theta),
        load=float(load),
        navicular_height=float((nav - pts["heel"]) @ n),
        fascia_strain=stretch / slack,
        fascia_force=kf * stretch,
        ball_force=float(ball_force),
        mla_angle=mla(theta),
    )


def native_muscle_tension(
    model: mujoco.MjModel, actuator: int, length: float, activation: float
) -> float:
    """Isometric tension [N] of a native MuJoCo muscle at *length*, passive included.

    Args:
        model: Compiled model.
        actuator: Muscle actuator id (gear 1 on a tendon).
        length: Actuator length [m].
        activation: Activation in ``[0, 1]``.
    """
    lr = model.actuator_lengthrange[actuator]
    acc0 = float(model.actuator_acc0[actuator])
    gain = mujoco.mju_muscleGain(
        length, 0.0, lr, acc0, model.actuator_gainprm[actuator, :9]
    )
    bias = mujoco.mju_muscleBias(length, lr, acc0, model.actuator_biasprm[actuator, :9])
    return -float(gain * activation + bias)


def tendon_jacobian(
    model: mujoco.MjModel, data: mujoco.MjData, tendon: int
) -> np.ndarray:
    """Dense ``dL/dq`` row of one tendon, from dense or sparse ``ten_J``.

    Args:
        model: Compiled model.
        data: Data after ``mj_forward`` (or ``mj_tendon``).
        tendon: Tendon id.

    Returns:
        Copy of the ``(nv,)`` Jacobian row.
    """
    if data.ten_J.ndim == 2:
        return data.ten_J[tendon].copy()
    out = np.zeros(model.nv)
    adr, nnz = model.ten_J_rowadr[tendon], model.ten_J_rownnz[tendon]
    out[model.ten_J_colind[adr : adr + nnz]] = data.ten_J[adr : adr + nnz]
    return out


# ----------------------------------------------------------- forefoot fixes

TOE_JOINT = "mtp_angle"

TOE_DORSIFLEXION_LIMIT_DEG = 72.0
"""Toe (MTP) dorsiflexion limit [deg]: the mean of the four passive first-MTP
dorsiflexion ranges of Frimenko et al. (2012) as tabulated in the review "First
metatarsophalangeal joint: embryology, anatomy and biomechanics" (World J Orthop
2025, 16:102506, Table 1): Joseph 1954 73,
Shereff et al. 1986 76, Buell et al. 1988 82, Nawoczenski et al. 1999 57.
Walking uses 40.2 +- 5.5 deg barefoot at 1.3 m/s (Williams, Arch & Bruening
2023, J Foot Ankle Res 16:44, Table 1), 42 deg (Nawoczenski et al. 1999, J Bone
Joint Surg Am 81:370, abstract) and 54 / 49 / 44 / 42 / 32 deg at MTP 1-5 at
push-off at 1.59 m/s (Caravaggi et al. 2009, J Exp Biol 212:2491, Table 4),
all beyond myo_sim's -30 deg. Negative ``mtp_angle`` is dorsiflexion."""

METATARSAL_HEAD_RADIUS = 0.0074
"""Radius [m] of the plantar-fascia pulley: the metatarsal-head radii 9.2 / 7.5 /
6.9 / 6.7 / 5.9 mm (MH1-5, ultrasound, Caravaggi et al. 2009, Table 2) weighted
by the tension shares of the fascia slips (27 % medial, 19 % for each central,
15 % lateral; same paper), which the one ``lig_PF`` strand stands for."""

PULLEY_HALF_LENGTH = 0.04
"""Half-length [m] of the pulley cylinder along the MTP axis (spans the forefoot)."""


def pulley_geom(side: str) -> str:
    """Name of the plantar-fascia pulley cylinder on *side*."""
    return f"{PLANTAR_FASCIA}_pulley_{side}"


def _apply_toe_range(spec: mujoco.MjSpec) -> None:
    lo = -np.radians(TOE_DORSIFLEXION_LIMIT_DEG)
    for side in SIDES:
        joint = spec.joint(f"{TOE_JOINT}_{side}")
        if joint is None:
            raise ValueError(f"{TOE_JOINT}_{side} not found")
        joint.range = [lo, float(joint.range[1])]


def _apply_windlass_pulley(spec: mujoco.MjSpec) -> None:
    model, _ = _compiled(spec)
    for side in SIDES:
        name = f"{PLANTAR_FASCIA}_{side}"
        old = spec.tendon(name)
        toes = spec.body(f"toes_{side}")
        if old is None or toes is None:
            raise ValueError(f"{name} or toes_{side} not found")
        if not np.allclose(toes.quat, [1.0, 0.0, 0.0, 0.0]):
            raise ValueError(f"toes_{side} is rotated against its parent")
        parent = toes.parent
        jid = model.joint(f"{TOE_JOINT}_{side}").id
        centre = np.asarray(toes.pos) + model.jnt_pos[jid]
        axis = model.jnt_axis[jid]
        quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(quat, axis)
        parent.add_geom(
            name=pulley_geom(side),
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[METATARSAL_HEAD_RADIUS, PULLEY_HALF_LENGTH, 0.0],
            pos=centre.tolist(),
            quat=quat.tolist(),
            contype=0,
            conaffinity=0,
            group=3,
            density=0.0,
            rgba=[0.8, 0.8, 0.6, 0.3],
        )
        side_site = parent.add_site(
            name=f"{pulley_geom(side)}_side",
            pos=(centre - [0.0, 2.0 * METATARSAL_HEAD_RADIUS, 0.0]).tolist(),
        )
        new = spec.add_tendon()
        copy_attrs(old, new)
        for k in range(2):
            new.wrap_site(f"{name}_p{k}")
        new.wrap_geom(pulley_geom(side), side_site.name)
        new.wrap_site(f"{name}_p2")
        spec.delete(old)
        new.name = name


METATARSAL_HEAD_BANDS: dict[str, tuple[float, float]] = {
    "mt1": (-0.045, -0.011),
    "mt5": (0.026, 0.061),
}
"""Right-foot ``calcn`` z bands [m] of myo_sim's ``r_foot`` mesh holding the first and
fifth metatarsal rays (z points laterally); the left foot mirrors them."""

METATARSAL_HEAD_DEPTH = 0.02
"""Distal depth [m] of a ray's mesh vertices fitted as its head's sphere: about the
head's diameter (the fit gives radii of 10.3 mm for MT1 and 9.3 mm for MT5)."""

TOE_AXIS_SOURCES = (
    "Welte, Holowka, Kelly, Arndt & Rainbow 2023, Front Bioeng Biotechnol "
    "11:1155439 (biplanar videoradiography of the first metatarsal and proximal "
    "phalanx, 7 adults walking at 1.6 m/s; CC0 data doi 10.5061/dryad.866t1g1vt)",
    "Shereff, Bejjani & Kummer 1986, J Bone Joint Surg Am 68:392 (cadavers: the "
    "centre of rotation of the normal first MTP lies in the metatarsal head through "
    "flexion and extension; as cited in World J Orthop 2025, 16:102506)",
)
"""Measurements placing the first MTP's rotation axis in its metatarsal head."""


def _sphere_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.c_[2.0 * points, np.ones(len(points))]
    x = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def foot_mesh_vertices(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Vertices of the ``foot_<side>`` mesh (whole or split) in the ``calcn`` frame."""
    stem = f"{FOOT_MESH_GEOM}_{side}"
    calcn = model.body(f"calcn_{side}").id
    out = []
    for g in range(model.ngeom):
        name = model.geom(g).name
        if name != stem and not name.startswith(f"{stem}_"):
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = int(model.geom_bodyid[g])
        if body != calcn and model.body_parentid[body] != calcn:
            continue
        shift = np.zeros(3) if body == calcn else model.body_pos[body]
        out.append(geom_vertices(model, name) + shift)
    if not out:
        raise ValueError(f"{stem} not found on calcn_{side}")
    return np.concatenate(out)


def metatarsal_head_spheres(
    model: mujoco.MjModel, side: str
) -> dict[str, tuple[np.ndarray, float]]:
    """Centres (``calcn`` frame) and radii [m] of the first and fifth metatarsal heads.

    A least-squares sphere through the distal :data:`METATARSAL_HEAD_DEPTH` of the foot
    mesh's vertices in each ray's band (:data:`METATARSAL_HEAD_BANDS`).

    Args:
        model: Compiled model whose ``calcn_<side>`` carries the ``foot_<side>`` mesh,
            or its pieces after the midfoot split.
        side: Foot.
    """
    verts = foot_mesh_vertices(model, side)
    q = verts if side == "r" else verts * _MIRROR
    out = {}
    for ray, (lo, hi) in METATARSAL_HEAD_BANDS.items():
        band = q[(q[:, 2] > lo) & (q[:, 2] < hi)]
        head = band[band[:, 0] > band[:, 0].max() - METATARSAL_HEAD_DEPTH]
        centre, radius = _sphere_fit(head)
        out[ray] = (centre if side == "r" else centre * _MIRROR, radius)
    return out


def toe_crossing_sites(model: mujoco.MjModel, side: str) -> list[tuple[str, str]]:
    """``(tendon, site)`` of each spatial tendon's two sites next to the toe joint.

    For every tendon running from ``calcn_<side>`` onto ``toes_<side>``: its last
    site on the calcaneus before the first one on the toes, and that first one.
    """
    calcn, toes = model.body(f"calcn_{side}").id, model.body(f"toes_{side}").id
    out = []
    for t in range(model.ntendon):
        adr, num = model.tendon_adr[t], model.tendon_num[t]
        sites = [
            int(model.wrap_objid[w])
            for w in range(adr, adr + num)
            if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_SITE
        ]
        body = [int(model.site_bodyid[i]) for i in sites]
        for k in range(1, len(sites)):
            if body[k - 1] == calcn and body[k] == toes:
                name = model.tendon(t).name
                out += [(name, model.site(sites[k - 1]).name)]
                out += [(name, model.site(sites[k]).name)]
                break
    return out


def _apply_toe_axis(spec: mujoco.MjSpec) -> None:
    """Put each toe hinge through the first and fifth metatarsal head centres.

    The axis joins the two centres, levelled to their mean height so it stays
    parallel to the sole plane (the centres differ by 0.5 mm in height), and is
    anchored at their midpoint. The toes' body frame, geoms and insertion sites
    stay. The path sites next to the joint (:func:`toe_crossing_sites`) move with
    the axis (the rigid motion, a shift and a turn about the vertical, that takes
    myo_sim's axis onto the new one), so each tendon keeps its course around the
    joint and close to the moment-arm curve myo_sim's paths give about myo_sim's
    axis. The plantar fascia's slack stays its neutral length (taut at
    ``mtp_angle = 0``, :mod:`~myosuite.core.fullbody_v2.ligaments`).
    """
    model, _ = _compiled(spec)
    for side in SIDES:
        toes = spec.body(f"toes_{side}")
        joint = spec.joint(f"{TOE_JOINT}_{side}")
        if toes is None or joint is None or toes.parent.name != f"calcn_{side}":
            raise ValueError(f"toes_{side} is not a child of calcn_{side}")
        if not np.allclose(toes.quat, [1.0, 0.0, 0.0, 0.0]):
            raise ValueError(f"toes_{side} is rotated against its parent")
        jid = model.joint(joint.name).id
        old_axis = np.asarray(model.jnt_axis[jid])
        if abs(old_axis[1]) > 1e-9:
            raise ValueError(f"{joint.name} is not parallel to the sole")
        old_anchor = np.asarray(toes.pos) + model.jnt_pos[jid]
        heads = metatarsal_head_spheres(model, side)
        c1, c5 = heads["mt1"][0], heads["mt5"][0]
        axis = c1 - c5
        axis[1] = 0.0
        axis /= np.linalg.norm(axis)
        anchor = 0.5 * (c1 + c5)
        joint.axis = (axis if axis @ old_axis > 0 else -axis).tolist()
        joint.pos = (anchor - np.asarray(toes.pos)).tolist()
        new_axis = np.asarray(joint.axis)
        turn = np.arctan2(np.cross(old_axis, new_axis)[1], old_axis @ new_axis)
        rot = _rot(np.array([0.0, 1.0, 0.0]), turn)
        for _, name in toe_crossing_sites(model, side):
            site = spec.site(name)
            base = np.asarray(toes.pos) if site.parent.name == toes.name else 0.0
            p = np.asarray(site.pos) + base
            site.pos = (anchor + rot @ (p - old_anchor) - base).tolist()
    fascia = [f"{PLANTAR_FASCIA}_{s}" for s in SIDES]
    if all(spec.tendon(n) is not None for n in fascia):
        model, data = _compiled(spec)
        mujoco.mj_forward(model, data)
        for n in fascia:
            length = float(data.ten_length[model.tendon(n).id])
            spec.tendon(n).springlength = [0.0, length]


METATARSAL_HEAD_CAPSULE = "foot_mth"
"""Stem of the metatarsal-head contact capsule of ``fix_forefoot_contacts``."""

SOLE_CAPSULE_STEMS = ("foot_col1", "foot_col3")
"""Medial and lateral sole capsules whose front ends bound the metatarsal-head capsule."""

PLANTAR_PLATE_LENGTH = 0.019
"""Length [m] of the MTP plantar plate: 19 mm (16-23 mm at the second MTP; 20 joints
of 5 cadavers, Johnston et al. 1994) and 18.8 mm (30 lesser MTP joints of 6
cadavers, Deland et al. 1995), as tabulated by Maas et al. 2016, J Foot Ankle Res
9:32, Table 1. It inserts firmly on the proximal phalanx base and only thinly on
the metatarsal neck, and the metatarsal head's fat pad moves with it (same review).
"""

SOLE_CAPSULE_RAYS = {"foot_col1": "mt1", "foot_col3": "mt5"}
"""Metatarsal ray under each sole capsule's front end."""


def metatarsal_head_geom(side: str) -> str:
    """Name of the metatarsal-head contact capsule on *side*."""
    return f"{METATARSAL_HEAD_CAPSULE}_{side}"


def _capsule_world_ends(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int
) -> np.ndarray:
    half = data.geom_xmat[gid].reshape(3, 3)[:, 2] * model.geom_size[gid, 1]
    return np.stack([data.geom_xpos[gid] - half, data.geom_xpos[gid] + half])


def _cut_sole_capsules(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    names: Sequence[str],
    centre: np.ndarray,
    axis: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    heads: Mapping[str, tuple[np.ndarray, float]],
) -> None:
    """Shorten each sole capsule so its front end lies at the plantar plate's
    proximal end, measured from the toe axis perpendicular to it."""
    normal = np.cross(axis, up)
    if normal @ forward < 0:
        normal = -normal
    for name in names:
        gid = model.geom(name).id
        ends = _capsule_world_ends(model, data, gid)
        stem = name.removeprefix("fore").rsplit("_", 1)[0]
        behind = PLANTAR_PLATE_LENGTH - heads[SOLE_CAPSULE_RAYS[stem]][1]
        f = (ends - centre) @ normal
        back, front = (ends[0], ends[1]) if f[1] > f[0] else (ends[1], ends[0])
        fb, ff = min(f), max(f)
        if ff <= -behind:
            continue
        cut = back + (front - back) * (-behind - fb) / (ff - fb)
        bid = int(model.geom_bodyid[gid])
        rot, pos = data.xmat[bid].reshape(3, 3), data.xpos[bid]
        local = [rot.T @ (p - pos) for p in (back, cut)]
        spec.geom(name).fromto = np.concatenate(local).tolist()


def _apply_forefoot_contacts(spec: mujoco.MjSpec, head_pad: bool = False) -> None:
    """Add a capsule under the metatarsal heads on the MTP axis, carried by the toes.

    Its radius is the axis' height above the sole plane, so its lower edge lies on
    that plane with the toes straight and, being concentric with the toe joint,
    stays there while the heel rises over flat toes. It spans the axis between
    the medial and lateral positions of the sole capsules' front ends and takes
    their contact parameters; it has no mass. The toes body carries it, as the
    plantar plate and sesamoids under the heads move with the proximal phalanges:
    its floor contact does not slide as the heel rises, and its normal force
    passes through the joint axis to the segment of the metatarsals.

    With *head_pad* (the hinge in the metatarsal heads, ``fix_toe_axis``) the sole
    capsules end where the plantar plate begins, so the sole under the heads is the
    toes' only: the plate inserts on the phalanx base, which sits one head radius
    in front of the axis (:func:`metatarsal_head_spheres`), and reaches
    :data:`PLANTAR_PLATE_LENGTH` back from there.
    """
    model, data = _compiled(spec)
    for side in SIDES:
        toes = spec.body(f"toes_{side}")
        if toes is None:
            raise ValueError(f"toes_{side} not found")
        calcn = model.body(f"calcn_{side}").id
        rot = data.xmat[calcn].reshape(3, 3)
        forward, up, lateral = rot[:, 0], rot[:, 1], rot[:, 2]
        jid = model.joint(f"{TOE_JOINT}_{side}").id
        centre, axis = data.xanchor[jid], data.xaxis[jid]
        if abs(axis @ up) > 1e-3:
            raise ValueError(f"{TOE_JOINT}_{side} is not parallel to the sole")
        on_calcn = toes.parent.name == f"calcn_{side}"
        names = [
            f"{stem}_{side}" if on_calcn else forefoot_geom(stem, side)
            for stem in SOLE_CAPSULE_STEMS
        ]
        bottoms, fronts = [], []
        for name in names:
            gid = model.geom(name).id
            ends = _capsule_world_ends(model, data, gid)
            bottoms += list(ends @ up - model.geom_size[gid, 0])
            fronts.append(ends[np.argmax(ends @ forward)])
        if np.ptp(bottoms) > 1e-6:
            raise ValueError(f"the sole capsules of side {side!r} are not coplanar")
        radius = float(centre @ up - bottoms[0])
        span = [
            centre + axis * ((front - centre) @ lateral) / (axis @ lateral)
            for front in fronts
        ]
        if head_pad:
            heads = metatarsal_head_spheres(model, side)
            _cut_sole_capsules(
                spec, model, data, names, centre, axis, up, forward, heads
            )
        tid = model.body(toes.name).id
        trot = data.xmat[tid].reshape(3, 3)
        local = [trot.T @ (p - data.xpos[tid]) for p in span]
        src = spec.geom(names[0])
        geom = toes.add_geom(
            name=metatarsal_head_geom(side),
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[radius, 0.0, 0.0],
            fromto=np.concatenate(local).tolist(),
            density=0.0,
        )
        for attr in (
            "contype",
            "conaffinity",
            "condim",
            "priority",
            "friction",
            "solref",
            "solimp",
            "margin",
            "gap",
            "group",
            "rgba",
        ):
            setattr(geom, attr, getattr(src, attr))


# ---------------------------------------------------------------------- pass


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the midfoot joints, the muscled neck and/or the forefoot fixes of *cfg* in place.

    Idempotent: a spec that already has the edits is returned unchanged.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config (``enable_midfoot``, ``enable_neck``,
            ``fix_toe_axis``, ``fix_toe_range``, ``fix_windlass_pulley``,
            ``fix_forefoot_contacts``).

    Returns:
        *spec*.

    Raises:
        ValueError: If the base model differs from what the pass assumes.
    """
    if cfg.enable_neck and spec.body(BODIES[0]) is None:
        _apply_neck(spec, cfg)
    if cfg.fix_toe_axis and spec.body(forefoot_body("r")) is None:
        _apply_toe_axis(spec)
    if cfg.enable_midfoot and spec.body(forefoot_body("r")) is None:
        _apply_midfoot(spec, cfg)
    if cfg.fix_toe_range:
        _apply_toe_range(spec)
    if cfg.fix_windlass_pulley and spec.geom(pulley_geom("r")) is None:
        _apply_windlass_pulley(spec)
    if cfg.fix_forefoot_contacts and spec.geom(metatarsal_head_geom("r")) is None:
        _apply_forefoot_contacts(spec, head_pad=cfg.fix_toe_axis)
    return spec


split_mesh_geom = _split_mesh_geom
"""Public name of the mesh splitter the thoracic_spine pass shares."""
