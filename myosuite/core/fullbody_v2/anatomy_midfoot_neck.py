# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P2.10: midfoot (Chopart) joint and muscled cervical spine, as opt-in toggles.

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

With both toggles off the pass does not run and the model is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.couplings import BASE_SOLREF, DAMPRATIO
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


def _copy_attrs(src, dst, skip: Iterable[str] = ()) -> None:
    """Copy every settable attribute of a spec element (except names, ids, parents)."""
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
    _copy_attrs(body, new, skip=("pos", "quat", "alt"))
    for kind, add in (
        (mujoco.mjtObj.mjOBJ_JOINT, new.add_joint),
        (mujoco.mjtObj.mjOBJ_GEOM, new.add_geom),
        (mujoco.mjtObj.mjOBJ_SITE, new.add_site),
    ):
        for el in list(body.find_all(kind)):
            copy = add()
            _copy_attrs(el, copy)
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
    _copy_attrs(old, new, skip=("pos", "quat", "alt", "fromto", "size"))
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
    """Source coordinate value [rad]: the sum of its levels' hinge angles."""
    axis, levels = COORDINATES[coordinate]
    return float(
        sum(
            qpos[model.jnt_qposadr[model.joint(neck_joint(lv, axis)).id]]
            for lv in levels
        )
    )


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
            master = MASTER_LEVEL[coord] == level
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
            if master:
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


# ---------------------------------------------------------------------- pass


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the midfoot joints and/or the muscled neck of *cfg* to *spec* in place.

    Idempotent: a spec that already has the edits is returned unchanged.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config (``enable_midfoot``, ``enable_neck``).

    Returns:
        *spec*.

    Raises:
        ValueError: If the base model differs from what the pass assumes.
    """
    if cfg.enable_neck and spec.body(BODIES[0]) is None:
        _apply_neck(spec, cfg)
    if cfg.enable_midfoot:
        raise NotImplementedError("midfoot: in progress")
    return spec
