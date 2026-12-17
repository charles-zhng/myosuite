# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Articulated thoracic spine on the coupled lumbar spine (``enable_thoracic_spine``).

myo_sim's ``torso`` is one rigid body from T1 to T12 welded to ``lumbar1``, so the
three lumbar coordinates carry the whole trunk's motion. With ``fix_lumbar_range``
they carry only the lumbar share; this pass adds the thoracic spine above it:

- the torso is cut into twelve vertebral bodies ``thoracic12`` ... ``thoracic2``
  and ``torso`` (T1, which keeps its name, head and shoulder girdle), chained on
  ``lumbar1``. All thirteen share the torso's frame at ``qpos0``, so every site,
  geom and child body keeps its local and world pose;
- each level ``T1_T2`` ... ``T12_L1`` (:data:`LEVELS`) has three hinges
  (``<level>_FE``, ``_LB``, ``_AR``, in that order, with the lumbar axes) about
  its disc centre, the midpoint of the two vertebral mesh centroids moved
  anteriorly by the offset of myo_sim's L1/L2 joint from its centroids;
- one coordinate per axis, the ``T7_T8`` hinges; every other level follows
  through a joint equality with its measured segmental share
  (``thoracic_params.json``), so a master value is a **segmental** angle and
  the total thoracic angle is the sum over the levels (:func:`total_angle`);
- the total thoracic range (in vivo, pooled) through the master's limits; the
  other levels' limits sit 5 % beyond their share, as the lumbar levels';
- stiffness and damping of the rib-cage-intact thoracic spine on the total
  angle, spread as ``K / share`` over the levels, so the coupled column has the
  measured total stiffness ``sum_i (K / s_i) s_i^2 = K``;
- the torso's mass, COM and inertia shared among the vertebrae by trunk-slice
  masses (:func:`~myosuite.core.fullbody_v2.anatomy_spine.split_inertia` applied
  slice by slice from T12 up), so the pair sums equal the old torso's exactly;
- vertebra meshes go to their vertebra, each rib of the rib cage mesh to its
  vertebra (sternum and cartilage to T1), the rib cage collision proxies to T1,
  other geoms by :func:`geom_levels` and sites by :func:`site_levels`.

Requires ``fix_lumbar_range``. With the toggle off the pass does not run.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import anatomy_spine as asp
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.spine_params import AXES, load_spine_params
from myosuite.core.fullbody_v2.data.thoracic_params import (
    LEVELS,
    ThoracicSpineParams,
    load_thoracic_params,
)

TORSO = "torso"
RIB_CAGE_GEOM = "torso_geom_13"
LUMBAR1_GEOM = "lumbar1_geom_1"
LUMBAR2_GEOM = "lumbar2_geom_1"
ARMATURE = 0.01
"""myo_sim's torso joint armature; ``passive_params`` raises it with the inertia."""

_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_SITE_WRAP = int(mujoco.mjtWrap.mjWRAP_SITE)


def vertebra_body(k: int) -> str:
    """Body of vertebra ``Tk``: ``torso`` for T1."""
    return TORSO if k == 1 else f"thoracic{k}"


def vertebra_geom(k: int) -> str:
    """myo_sim's mesh geom of vertebra ``Tk``."""
    return f"torso_geom_{13 - k}"


def level_joint(level: str, axis: str) -> str:
    """Hinge of thoracic *level* about *axis*."""
    return f"{level}_{axis}"


def level_joints(axis: str) -> tuple[str, ...]:
    """Hinges of every thoracic level about *axis*, cranial to caudal."""
    return tuple(level_joint(lv, axis) for lv in LEVELS)


def master_joint(axis: str, p: ThoracicSpineParams | None = None) -> str:
    """The independent thoracic hinge about *axis*."""
    return level_joint((load_thoracic_params() if p is None else p).master(), axis)


def has_thoracic_spine(model: mujoco.MjModel) -> bool:
    """Whether *model* has this pass's joints (the lumped ``spine_thoracic`` hinges
    share the T7_T8 names, so a cranial level is checked)."""
    return (
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, level_joint(LEVELS[0], "FE")
        )
        >= 0
    )


def total_angle(model: mujoco.MjModel, qpos: np.ndarray, axis: str) -> float:
    """Total thoracic rotation (T1 on L1) [rad] about *axis*: the sum over the levels."""
    return float(
        sum(qpos[model.jnt_qposadr[model.joint(j).id]] for j in level_joints(axis))
    )


def rhythm_qpos(
    model: mujoco.MjModel, axis: str, total: float, qpos: np.ndarray | None = None
) -> np.ndarray:
    """*qpos* (default ``qpos0``) with total thoracic rotation *total* [rad] on the rhythm."""
    p = load_thoracic_params()
    q = np.array(model.qpos0 if qpos is None else qpos, dtype=float)
    for lv, s in p.shares(axis).items():
        q[model.jnt_qposadr[model.joint(level_joint(lv, axis)).id]] = s * total
    return q


def qpos_addresses(model: mujoco.MjModel) -> Mapping[str, int]:
    """Axis -> ``qpos`` address of the master hinges (empty without the pass)."""
    if not has_thoracic_spine(model):
        return {}
    return {a: int(model.jnt_qposadr[model.joint(master_joint(a)).id]) for a in AXES}


def _total_and_stiffness(
    model: mujoco.MjModel, master: str, total: Any
) -> tuple[float, float]:
    """Total angle per unit *master* angle and the joint springs' stiffness on it."""
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    eps = 1e-3
    q = np.array(model.qpos0, dtype=float)[None]
    q[0, model.jnt_qposadr[model.joint(master).id]] += eps
    project_joint_couplings(JointCouplings.from_model(model), q)
    dq = q[0] - model.qpos0
    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    energy2 = float(
        sum(model.jnt_stiffness[j] * dq[model.jnt_qposadr[j]] ** 2 for j in hinges)
    )
    tot = total(q[0])
    return tot / eps, energy2 / tot**2


def compliance_split(model: mujoco.MjModel) -> dict[str, tuple[int, int, float]]:
    """The minimum-elastic-energy split of a trunk rotation, per axis.

    Turned by a total angle about one axis, the lumbar and thoracic spine store the
    least spring energy when each part's total angle is inversely proportional to its
    stiffness on that angle (``sum_i k_i s_i^2`` over its coupled levels). In master
    coordinates that is ``thoracic master = ratio * lumbar master``. The stiffness is
    the springs' tangent at neutral (``jnt_stiffness``; the polynomial terms are left
    out), so the ratio is that of small bends.

    Args:
        model: Compiled model.

    Returns:
        Axis -> ``(lumbar master joint id, thoracic master joint id, ratio)``; empty
        without the thoracic spine.
    """
    if not has_thoracic_spine(model):
        return {}
    out = {}
    for axis in AXES:
        lum, tho = asp.MASTER_JOINTS[axis], master_joint(axis)
        tl, kl = _total_and_stiffness(
            model, lum, lambda q, a=axis: asp.total_angle(model, q, a)
        )
        tt, kt = _total_and_stiffness(
            model, tho, lambda q, a=axis: total_angle(model, q, a)
        )
        out[axis] = (model.joint(lum).id, model.joint(tho).id, (kl * tl) / (kt * tt))
    return out


# ------------------------------------------------------------------ geometry


def _local(data: mujoco.MjData, body: int, x: np.ndarray) -> np.ndarray:
    return data.xmat[body].reshape(3, 3).T @ (x - data.xpos[body])


def level_centres(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Disc centre of every level in the torso frame [m] (unsplit or split model).

    The midpoint of the two vertebral mesh centroids, moved anteriorly by the
    offset of myo_sim's ``L1_L2`` joint from the midpoint of the L1 and L2
    centroids (the centroids include the posterior elements); midsagittal.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    torso = model.body(TORSO).id

    def centroid(geom: str) -> np.ndarray:
        return _local(data, torso, data.geom_xpos[model.geom(geom).id])

    j = model.joint("L1_L2_FE").id
    b = model.jnt_bodyid[j]
    anchor = data.xpos[b] + data.xmat[b].reshape(3, 3) @ model.jnt_pos[j]
    mid = 0.5 * (centroid(LUMBAR1_GEOM) + centroid(LUMBAR2_GEOM))
    dx = float(_local(data, torso, anchor)[0] - mid[0])
    lower = [*(vertebra_geom(k) for k in range(2, 13)), LUMBAR1_GEOM]
    out = {}
    for k, (lv, below) in enumerate(zip(LEVELS, lower, strict=True), start=1):
        c = 0.5 * (centroid(vertebra_geom(k)) + centroid(below))
        out[lv] = np.array([c[0] + dx, c[1], 0.0])
    return out


def _level_of_height(y: float, centres: Mapping[str, np.ndarray]) -> int:
    """Vertebra number whose span (between its upper and lower disc) holds height *y*."""
    for k, lv in enumerate(LEVELS[:-1], start=1):
        if y >= centres[lv][1]:
            return k
    return 12


def rib_faces(model: mujoco.MjModel) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Vertebra number of every face of the rib cage mesh, and each rib's vertices.

    The mesh's connected components with 40-150 vertices off the midline are the
    24 ribs; on each side they are numbered 1-12 from the top. Every other
    component (sternum, costal cartilage) is given vertebra 1.

    Returns:
        ``(level per face, {rib number: vertices (n, 3) in the torso frame}``,
        both sides together).

    Raises:
        ValueError: If the ribs cannot be identified (a changed mesh).
    """
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415

    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        geom_vertices,
    )

    verts = geom_vertices(model, RIB_CAGE_GEOM)
    mid = int(model.geom_dataid[model.geom(RIB_CAGE_GEOM).id])
    adr, num = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    faces = model.mesh_face[adr : adr + num]
    _, weld = np.unique(np.round(verts, 6), axis=0, return_inverse=True)
    weld = weld.ravel()
    f = weld[faces]
    n = int(weld.max()) + 1
    rows = f[:, [0, 1, 2]].ravel()
    cols = f[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    unique = np.zeros((n, 3))
    unique[weld] = verts
    level_of_label: dict[int, int] = {}
    ribs: dict[int, list[np.ndarray]] = {}
    for side in (1.0, -1.0):
        found = []
        for c in np.unique(label):
            p = unique[label == c]
            if 40 <= len(p) <= 150 and np.sign(p[:, 2].mean()) == side:
                if abs(p[:, 2].mean()) > 0.03:
                    found.append((float(p[:, 1].max()), int(c), p))
        if len(found) != 12:
            raise ValueError(
                f"{RIB_CAGE_GEOM}: {len(found)} ribs on one side, not 12; revisit"
            )
        for k, (_, c, p) in enumerate(sorted(found, reverse=True), start=1):
            level_of_label[c] = k
            ribs.setdefault(k, []).append(p)
    face_level = np.array([level_of_label.get(int(label[a]), 1) for a in f[:, 0]])
    return face_level, {k: np.vstack(v) for k, v in ribs.items()}


def site_levels(
    spec: mujoco.MjSpec, model: mujoco.MjModel, p: ThoracicSpineParams | None = None
) -> dict[str, int]:
    """Vertebra number of every site on the unsplit ``torso``.

    In order of precedence: a ``site_levels`` rule; the insertion (last torso
    site) of a ``tendon_insertions`` tendon, on the vertebra or rib its name
    gives; a ``rib_surface`` site, on the nearest rib of the rib cage mesh; a wrap
    side site, with its wrap geom; otherwise by height between the disc centres.
    """
    p = load_thoracic_params() if p is None else p
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    torso = model.body(TORSO).id
    centres = level_centres(model)
    _, ribs = rib_faces(model)

    def local(s: int) -> np.ndarray:
        return _local(data, torso, data.site_xpos[s])

    out: dict[str, int] = {}
    for s in range(model.nsite):
        if model.site_bodyid[s] == torso:
            out[model.site(s).name] = _level_of_height(local(s)[1], centres)
    geom_level = {
        model.geom(g).name: _level_of_height(
            _local(data, torso, data.geom_xpos[g])[1], centres
        )
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == torso and model.geom(g).name
    }
    for tendon in spec.tendons:
        for w in tendon.path:
            side = w.sidesite.name if w.sidesite is not None else ""
            if side in out and w.target is not None and w.target.name in geom_level:
                out[side] = geom_level[w.target.name]
    for pattern in p.rib_surface:
        rx = re.compile(pattern)
        for name in out:
            if rx.search(name):
                x = local(model.site(name).id)
                dist = {k: np.linalg.norm(v - x, axis=1).min() for k, v in ribs.items()}
                out[name] = min(dist, key=lambda k: dist[k])
    for pattern in p.tendon_insertions:
        rx = re.compile(pattern)
        for t in range(model.ntendon):
            match = rx.match(model.tendon(t).name)
            if match is None:
                continue
            on_torso = [
                int(model.wrap_objid[w])
                for w in range(
                    model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]
                )
                if int(model.wrap_type[w]) == _SITE_WRAP
                and model.site_bodyid[model.wrap_objid[w]] == torso
            ]
            if on_torso:
                out[model.site(on_torso[-1]).name] = int(match.group(1))
    for pattern, level in p.site_levels.items():
        rx = re.compile(pattern)
        for name in out:
            if rx.search(name):
                out[name] = int(level.value)
    return out


def geom_levels(model: mujoco.MjModel) -> list[int]:
    """Vertebra number of each geom of the unsplit ``torso``, in body order.

    Vertebra meshes go to their vertebra; the rib cage mesh is split
    (:func:`rib_faces`, marked 0 here); collision geoms (the rib cage proxies the
    arms rest on) stay on T1 with the shoulder girdle, so that resting contact
    is not an internal force across the thoracic levels; the rest by the height
    of their centre.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    torso = model.body(TORSO).id
    centres = level_centres(model)
    by_name = {vertebra_geom(k): k for k in range(1, 13)}
    out = []
    for g in range(
        model.body_geomadr[torso], model.body_geomadr[torso] + model.body_geomnum[torso]
    ):
        name = model.geom(g).name
        if name == RIB_CAGE_GEOM:
            out.append(0)
        elif name in by_name:
            out.append(by_name[name])
        elif model.geom_contype[g] or model.geom_conaffinity[g]:
            out.append(1)
        else:
            out.append(
                _level_of_height(_local(data, torso, data.geom_xpos[g])[1], centres)
            )
    return out


# ------------------------------------------------------------------ the pass


def _attrs(el: object) -> dict[str, object]:
    """Settable attributes of a spec element (as ``copy_attrs`` copies them)."""
    skip = {"id", "parent", "signature", "info", "frame", "classname", "compiler"}
    out = {}
    for attr in dir(el):
        if attr.startswith("_") or attr in skip:
            continue
        value = getattr(el, attr)
        if not callable(value):
            out[attr] = value
    return out


def _restore(el: Any, attrs: Mapping[str, object]) -> None:
    for attr, value in attrs.items():
        if attr == "name":
            continue
        try:
            setattr(el, attr, value)
        except (AttributeError, TypeError):
            pass
    el.name = attrs["name"]


def _frame_pose(frame: mujoco.MjsFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """``(R, p)`` of a (possibly nested) frame in its body."""
    rot, pos = np.eye(3), np.zeros(3)
    while frame is not None:
        if frame.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT:
            raise ValueError("frame orientation is not a quaternion; revisit")
        flat = np.zeros(9)
        mujoco.mju_quat2Mat(flat, np.asarray(frame.quat, dtype=np.float64))
        r = flat.reshape(3, 3)
        rot, pos = r @ rot, r @ pos + np.asarray(frame.pos, dtype=np.float64)
        frame = frame.frame
    return rot, pos


def _place(copy: Any, el: Any) -> None:
    """Fold *el*'s frame into *copy*'s local pose (frames are compile-time only)."""
    if el.frame is None:
        return
    if el.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT:
        raise ValueError(f"{el.name!r} in a frame without a quaternion; revisit")
    rot, pos = _frame_pose(el.frame)
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, np.asarray(el.quat, dtype=np.float64))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (rot @ r.reshape(3, 3)).ravel())
    copy.pos = (rot @ np.asarray(el.pos, dtype=np.float64) + pos).tolist()
    copy.quat = q.tolist()


def _copy_subtree(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    parent: mujoco.MjsBody,
    old: list[tuple[Any, Any]],
) -> mujoco.MjsBody:
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        copy_attrs,
    )

    new = parent.add_body()
    copy_attrs(body, new)
    _place(new, body)
    for attr, add in (
        ("joints", new.add_joint),
        ("geoms", new.add_geom),
        ("sites", new.add_site),
        ("cameras", new.add_camera),
        ("lights", new.add_light),
    ):
        for el in list(getattr(body, attr)):
            copy = add()
            copy_attrs(el, copy)
            _place(copy, el)
            old.append((el, copy))
    for child in list(body.bodies):
        _copy_subtree(spec, child, new, old)
    old.append((body, new))
    return new


def move_subtree(
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    parent: mujoco.MjsBody,
    pos: list[float],
    quat: list[float],
) -> mujoco.MjsBody:
    """Re-parent *body* and its whole subtree under *parent* at ``(pos, quat)``.

    MjSpec cannot re-parent, and deleting a body also deletes the sensors,
    contact pairs and excludes that name it. So the subtree is re-created (same
    names, attributes and local poses; frames folded into the poses) and the old
    one renamed and deleted, and every sensor, pair and exclude of the spec is
    then re-created from a snapshot, in its original order.

    Returns:
        The new body (same name as *body*).

    Raises:
        ValueError: If a connect or weld equality names a moved body.
    """
    names: set[str] = set()

    def collect(b: mujoco.MjsBody) -> None:
        names.add(b.name)
        for c in b.bodies:
            collect(c)

    collect(body)
    for eq in spec.equalities:
        if int(eq.type) in (
            int(mujoco.mjtEq.mjEQ_CONNECT),
            int(mujoco.mjtEq.mjEQ_WELD),
        ):
            if {eq.name1, eq.name2} & names:
                raise ValueError(f"equality {eq.name!r} names a moved body; revisit")
    snapshot = {
        kind: [_attrs(el) for el in getattr(spec, kind)]
        for kind in ("sensors", "pairs", "excludes")
    }
    old: list[tuple[Any, Any]] = []
    new = _copy_subtree(spec, body, parent, old)
    new.pos, new.quat = list(pos), list(quat)
    new.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    # deleting a body deletes every element that names one in its subtree, so the
    # old subtree is renamed first and then deleted in one call
    for k, (el, copy) in enumerate(old):
        name = el.name
        el.name = f"_moved_{k}"
        copy.name = name
    spec.delete(body)
    for kind, add in (
        ("sensors", spec.add_sensor),
        ("pairs", spec.add_pair),
        ("excludes", spec.add_exclude),
    ):
        for el in list(getattr(spec, kind)):
            spec.delete(el)
        for attrs in snapshot[kind]:
            _restore(add(), attrs)
    return new


def _move_elements(
    spec: mujoco.MjSpec, model: mujoco.MjModel, p: ThoracicSpineParams
) -> None:
    """Put the torso's sites and geoms on their vertebrae (all frames coincide)."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        split_mesh_geom,
    )

    sites = site_levels(spec, model, p)
    levels = geom_levels(model)
    torso = spec.body(TORSO)
    moves = [(g, k) for g, k in zip(list(torso.geoms), levels, strict=True) if k > 1]
    moves += [(spec.site(n), k) for n, k in sites.items() if k > 1]
    snapshot = {
        k: [_attrs(el) for el in getattr(spec, k)] for k in ("sensors", "pairs")
    }
    for el, k in moves:
        asp.move_element(spec, el, spec.body(vertebra_body(k)), None)
    face_level, _ = rib_faces(model)
    identity = (np.eye(3), np.zeros(3))
    targets = [(spec.body(vertebra_body(k)), *identity) for k in range(1, 13)]
    split_mesh_geom(spec, model, RIB_CAGE_GEOM, lambda _: face_level - 1, targets)
    for kind, add in (("sensors", spec.add_sensor), ("pairs", spec.add_pair)):
        for el in list(getattr(spec, kind)):
            spec.delete(el)
        for attrs in snapshot[kind]:
            _restore(add(), attrs)


def _split_masses(
    spec: mujoco.MjSpec, model: mujoco.MjModel, p: ThoracicSpineParams
) -> None:
    """Slice the torso's inertia from T12 up by the trunk-slice mass shares."""
    shares = p.mass_shares()
    rest = asp.body_inertia(model, model.body(TORSO).id)
    left = 1.0
    for k in range(12, 1, -1):
        lower, rest = asp.split_inertia(*rest, shares[k] / left)
        left -= shares[k]
        asp.set_inertia(spec.body(vertebra_body(k)), lower)
    asp.set_inertia(spec.body(TORSO), rest)


def _split_torso(spec: mujoco.MjSpec, p: ThoracicSpineParams) -> None:
    torso, lumbar1 = spec.body(TORSO), spec.body("lumbar1")
    if torso is None or lumbar1 is None or torso.parent.name != "lumbar1":
        raise ValueError("torso is not a child of lumbar1; revisit thoracic_spine")
    if len(torso.joints):
        raise ValueError("torso already has joints; revisit thoracic_spine")
    for k in range(1, 13):
        mesh = spec.geom(vertebra_geom(k))
        if (
            mesh is None
            or f"thoracic{k}" not in mesh.meshname
            or mesh.parent.name != TORSO
        ):
            raise ValueError(f"{vertebra_geom(k)} is not T{k} on the torso; revisit")
    model = spec.copy().compile()
    tid = model.body(TORSO).id
    parent = lumbar1.add_body(
        name=vertebra_body(12),
        pos=model.body_pos[tid].tolist(),
        quat=model.body_quat[tid].tolist(),
    )
    for k in range(11, 1, -1):
        parent = parent.add_body(
            name=vertebra_body(k), pos=[0.0] * 3, quat=[1.0, 0, 0, 0]
        )
    move_subtree(spec, torso, parent, [0.0] * 3, [1.0, 0.0, 0.0, 0.0])
    _split_masses(spec, model, p)
    _move_elements(spec, model, p)


def _joints(
    spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig, p: ThoracicSpineParams
) -> None:
    """(Re)write every level hinge and coupling from the data (idempotent)."""
    centres = level_centres(spec.copy().compile())
    margin = float(load_spine_params().segment_range_margin.value)
    template = spec.equality("Abs_r3_con")
    solimp, solref = list(template.solimp), asp.spring_solref(cfg)
    master = p.master()
    for axis in AXES:
        shares = p.shares(axis)
        lo, hi = p.range_of(axis)
        k_total = float(p.stiffness[axis].value)
        d_total = float(p.damping[axis].value)
        for k, lv in enumerate(LEVELS, start=1):
            body = spec.body(vertebra_body(k))
            name = level_joint(lv, axis)
            joint = spec.joint(name)
            if joint is None:
                joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE)
            s = shares[lv]
            scale = 1.0 if lv == master else margin
            joint.axis = list(asp.AXIS_VECTORS[axis])
            joint.pos = centres[lv].tolist()
            joint.range = [scale * s * lo, scale * s * hi]
            joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            joint.stiffness = [k_total / s, 0.0, 0.0]
            joint.damping = [d_total / s, 0.0, 0.0]
            joint.springref = 0.0
            joint.ref = 0.0
            joint.armature = ARMATURE
            if lv == master:
                continue
            eq_name = f"{name}_con"
            eq = spec.equality(eq_name)
            if eq is None:
                eq = spec.add_equality(
                    name=eq_name,
                    type=mujoco.mjtEq.mjEQ_JOINT,
                    name1=name,
                    name2=level_joint(master, axis),
                )
            data = np.zeros_like(np.asarray(eq.data, dtype=float))
            data[1] = s / shares[master]
            eq.data = data
            eq.solref = solref
            eq.solimp = solimp


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Articulate the thoracic spine of *spec* in place (``enable_thoracic_spine``).

    Idempotent: a split torso is kept and only the joints, ranges, springs and
    couplings are rewritten from the data.

    Args:
        spec: Uncompiled full-body spec after ``anatomy_spine`` (before scaling).
        cfg: Builder config; reads ``fix_couplings`` and ``coupling_timeconst``.

    Returns:
        *spec*.

    Raises:
        ValueError: If myo_sim's torso differs from what the pass expects.
    """
    p = load_thoracic_params()
    if spec.body(vertebra_body(12)) is None:
        _split_torso(spec, p)
    _joints(spec, cfg, p)
    return spec
