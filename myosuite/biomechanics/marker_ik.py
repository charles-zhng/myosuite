# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Skin-marker IK: a static calibration that places each marker on its body, then per-frame IK.

The solver is :class:`~myosuite.biomechanics.retarget.LandmarkIK` (free root and the
independent joints, couplings exact, joint limits hard). A marker trial adds:

* :func:`mesh_landmark`: a bony landmark as the extreme vertex of a body's meshes along
  a direction (e.g. the most anterior point of the ilium above the hip for the ASIS),
  so a marker on a palpable landmark has a model position before calibration;
* :func:`harrington_hip_centres`: hip joint centres from the pelvis markers
  (Harrington et al. 2007, J Biomech 40:595, the regression on pelvis width and depth);
* :func:`cluster_poses` and :func:`functional_joint_centre`: rigid poses of marker
  clusters and the functional joint centre of two of them (SCoRE);
* :func:`calibrate_markers`: the static pose fitted to the landmark markers and the hip
  centres, then every marker (landmark and cluster) placed where it was in that pose
  (OpenSim's "move markers" step);
* :func:`fit_markers`: the calibrated markers fitted frame by frame, warm-started, with
  per-marker residuals.

Frames: world z up; markers in metres in the model's frame. Missing samples must be
filled or the frames dropped before fitting (:func:`fill_gaps`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.biomechanics.retarget import (
    Landmark,
    LandmarkIK,
    LandmarkMap,
    RefitConfig,
)

HARRINGTON_MM = {
    "anterior": (-0.24, -9.9),
    "superior": (-0.30, -10.9),
    "lateral": (0.33, 7.3),
}
"""Harrington et al. 2007 hip-centre regression: ``coefficient * (pelvis depth for
anterior, pelvis width otherwise) + constant`` [mm], in the pelvis frame at the
mid-ASIS (anterior, superior, lateral)."""


def harrington_hip_centres(
    lasi: np.ndarray, rasi: np.ndarray, sacr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Left and right hip joint centres from the ASIS and sacral markers.

    Args:
        lasi: ``(..., 3)`` left ASIS [m].
        rasi: ``(..., 3)`` right ASIS [m].
        sacr: ``(..., 3)`` sacral marker (taken as the mid-PSIS) [m].

    Returns:
        ``(left, right)`` hip centres, each ``(..., 3)`` [m].
    """
    mid = 0.5 * (lasi + rasi)
    right = rasi - lasi
    width = np.linalg.norm(right, axis=-1, keepdims=True)
    right = right / width
    fwd = mid - sacr
    depth = np.linalg.norm(fwd, axis=-1, keepdims=True)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    fwd = np.cross(up, right)
    w, d = width * 1e3, depth * 1e3
    a = HARRINGTON_MM["anterior"][0] * d + HARRINGTON_MM["anterior"][1]
    s = HARRINGTON_MM["superior"][0] * w + HARRINGTON_MM["superior"][1]
    lat = HARRINGTON_MM["lateral"][0] * w + HARRINGTON_MM["lateral"][1]
    base = mid + 1e-3 * (a * fwd + s * up)
    return base - 1e-3 * lat * right, base + 1e-3 * lat * right


def cluster_poses(
    reference: np.ndarray, frames: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares rigid motion of a marker cluster from its reference positions.

    Args:
        reference: ``(M, 3)`` cluster in its reference pose (e.g. the standing trial) [m].
        frames: ``(T, M, 3)`` cluster positions per frame [m], no NaN.

    Returns:
        ``(R, t, rms)``: ``(T, 3, 3)`` rotations and ``(T, 3)`` translations with
        ``frames[k] ≈ reference @ R[k].T + t[k]``, and ``(T,)`` RMS fit residuals [m].
    """
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    ref = np.asarray(reference, float)
    x = np.asarray(frames, float)
    rc = ref.mean(0)
    xc = x.mean(1)
    rot = np.stack(
        [
            Rotation.align_vectors(xk - ck, ref - rc)[0].as_matrix()
            for xk, ck in zip(x, xc, strict=True)
        ]
    )
    t = xc - rc @ rot.transpose(0, 2, 1)
    res = x - (ref[None] @ rot.transpose(0, 2, 1) + t[:, None])
    return rot, t, np.sqrt((res**2).sum(-1).mean(-1))


@dataclass(frozen=True)
class JointCentreFit:
    """A functional joint centre (:func:`functional_joint_centre`).

    Attributes:
        proximal: Centre in the proximal cluster's reference frame [m].
        distal: Centre in the distal cluster's reference frame [m].
        rms_m: RMS distance between the two segments' estimates of the centre [m].
        singular_values: Of the normalised least-squares system, largest first (the
            smallest is the axis the motion leaves least determined).
        weak_axis: Reference-frame direction of the proximal centre's least
            determined component.
    """

    proximal: np.ndarray
    distal: np.ndarray
    rms_m: float
    singular_values: np.ndarray
    weak_axis: np.ndarray


def functional_joint_centre(
    proximal: tuple[np.ndarray, np.ndarray],
    distal: tuple[np.ndarray, np.ndarray],
    prior: np.ndarray,
    min_singular: float = 0.1,
) -> JointCentreFit:
    """Symmetrical centre of rotation (SCoRE; Ehrig et al. 2006, J Biomech 39:2798).

    Finds the point fixed in both segments: ``R_p c_p + t_p ≈ R_d c_d + t_d`` over all
    frames, in least squares. Motion about one axis leaves the centre's component along
    it undetermined (walking: the hip's mediolateral component). The system is solved
    about *prior* by truncated SVD: directions whose normalised singular value is
    under *min_singular* (about the spread of rotation, in radians, about the
    perpendicular axes) keep the prior's value; the others are measured.

    Args:
        proximal: ``(R, t)`` of the proximal cluster (:func:`cluster_poses`).
        distal: ``(R, t)`` of the distal cluster.
        prior: ``(3,)`` prior centre in the proximal reference frame (e.g. a
            regression), also taken for the distal one through the first frame [m].
        min_singular: Smallest normalised singular value solved for.

    Returns:
        The fit.
    """
    rp, tp = (np.asarray(a, float) for a in proximal)
    rd, td = (np.asarray(a, float) for a in distal)
    n = len(rp)
    a = np.concatenate([rp, -rd], axis=2).reshape(3 * n, 6) / np.sqrt(n)
    b = (td - tp).reshape(3 * n) / np.sqrt(n)
    prior = np.asarray(prior, float)
    world = rp[0] @ prior + tp[0]
    prior6 = np.r_[prior, rd[0].T @ (world - td[0])]
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    keep = s >= min_singular
    c = prior6 + vt[keep].T @ ((u[:, keep].T @ (b - a @ prior6)) / s[keep])
    weak = vt[-1, :3] / (np.linalg.norm(vt[-1, :3]) or 1.0)
    gap = rp @ c[:3] + tp - (rd @ c[3:] + td)
    return JointCentreFit(
        proximal=c[:3],
        distal=c[3:],
        rms_m=float(np.sqrt((gap**2).sum(-1).mean())),
        singular_values=s,
        weak_axis=weak,
    )


def circle_joint_centre(
    proximal: tuple[np.ndarray, np.ndarray],
    points: np.ndarray,
    prior: np.ndarray,
    axis: np.ndarray,
) -> np.ndarray:
    """Centre of the circle a distal point describes about a joint, in the plane normal to *axis*.

    Uses no rotation of the distal segment (e.g. the knee's path about the hip).

    Args:
        proximal: ``(R, t)`` of the proximal cluster (:func:`cluster_poses`).
        points: ``(T, 3)`` distal point [m].
        prior: ``(3,)`` prior centre in the proximal reference frame; its component
            along *axis* is kept [m].
        axis: ``(3,)`` rotation axis in the proximal reference frame.

    Returns:
        The centre in the proximal reference frame [m].
    """
    r, t = (np.asarray(a, float) for a in proximal)
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    plane = np.linalg.svd(n[None])[2][1:]
    prior = np.asarray(prior, float)
    x = (np.einsum("tji,tj->ti", r, np.asarray(points, float) - t) - prior) @ plane.T
    a = np.c_[2.0 * x, np.ones(len(x))]
    c = np.linalg.lstsq(a, (x**2).sum(1), rcond=None)[0][:2]
    return prior + c @ plane


@dataclass(frozen=True)
class MeshLandmark:
    """A bony landmark: the vertex of *body*'s meshes furthest along *direction*.

    Attributes:
        body: Model body.
        direction: World direction at the reference pose (``qpos0``) to maximise.
        band: Optional ``(axis, lo, hi)``: only vertices whose world coordinate
            ``axis`` (0-2) lies in ``[lo, hi]`` relative to the origin of *ref* count [m].
        side: Optional ``(axis, sign)``: only vertices on that side of the body
            origin count (``sign * (v - origin)[axis] > 0``).
        ref: Body whose origin the band is measured from (default *body*), e.g. the
            distal joint's child body for a landmark near that joint.
    """

    body: str
    direction: tuple[float, float, float]
    band: tuple[int, float, float] | None = None
    side: tuple[int, float] | None = None
    ref: str | None = None


def mesh_landmark(
    model: mujoco.MjModel, landmark: MeshLandmark, qpos: np.ndarray | None = None
) -> np.ndarray:
    """Body-frame position of a :class:`MeshLandmark` [m].

    Raises:
        ValueError: If no mesh vertex of the body passes the filters.
    """
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0 if qpos is None else qpos
    mujoco.mj_kinematics(model, d)
    b = model.body(landmark.body).id
    origin = d.xpos[b]
    verts = []
    for g in np.flatnonzero(
        (model.geom_bodyid == b) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    ):
        mesh = model.geom_dataid[g]
        v = model.mesh_vert[
            model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh]
            + model.mesh_vertnum[mesh]
        ]
        verts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    if not verts:
        raise ValueError(f"body {landmark.body!r} has no mesh")
    w = np.concatenate(verts)
    keep = np.ones(len(w), bool)
    if landmark.band is not None:
        ax, lo, hi = landmark.band
        ref = d.xpos[model.body(landmark.ref).id] if landmark.ref else origin
        rel = w[:, ax] - ref[ax]
        keep &= (rel >= lo) & (rel <= hi)
    if landmark.side is not None:
        ax, sign = landmark.side
        keep &= sign * (w[:, ax] - origin[ax]) > 0
    if not keep.any():
        raise ValueError(f"no vertex of {landmark.body!r} passes {landmark}")
    p = w[keep][np.argmax(w[keep] @ np.asarray(landmark.direction, float))]
    return d.xmat[b].reshape(3, 3).T @ (p - origin)


def fill_gaps(x: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill NaN runs of at most *max_gap* frames along axis 0.

    Args:
        x: ``(T, ...)`` samples.
        max_gap: Longest run filled [frames].

    Returns:
        The filled copy and a ``(T, ...)`` mask of the samples still missing.
    """
    out = np.array(x, dtype=float, order="C")
    flat = out.reshape(len(out), -1)
    t = np.arange(len(out))
    for c in range(flat.shape[1]):
        bad = np.isnan(flat[:, c])
        if not bad.any() or bad.all():
            continue
        edges = np.diff(np.r_[0, bad.astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        fill = np.zeros(len(t), bool)
        for s, e in zip(starts, ends, strict=True):
            if e - s <= max_gap and s > 0 and e < len(t):
                fill[s:e] = True
        good = ~bad
        flat[fill, c] = np.interp(t[fill], t[good], flat[good, c])
    return out, np.isnan(out)


@dataclass(frozen=True)
class Calibration:
    """A static calibration.

    Attributes:
        lmap: Landmark map with every marker at its calibrated body offset.
        qpos: ``(nq,)`` static pose.
        static_error_m: ``marker -> distance`` of each target used in the static
            fit from its model point before the markers were moved [m].
    """

    lmap: LandmarkMap
    qpos: np.ndarray
    static_error_m: dict[str, float]


def _seed_root(
    model: mujoco.MjModel, targets: Mapping[str, np.ndarray], lmap: LandmarkMap
) -> np.ndarray:
    """``qpos0`` with the root translated so the targets' centroid matches the model's."""
    ik = LandmarkIK(model, lmap)
    q = model.qpos0.copy()
    names = [lm.source for lm in lmap.landmarks]
    model_pts = ik.landmarks(q)
    tgt = np.stack([targets[n] for n in names])
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    adr = model.jnt_qposadr[free]
    q[adr : adr + 3] += tgt.mean(0) - model_pts.mean(0)
    return q


def calibrate_markers(
    model: mujoco.MjModel,
    static: Mapping[str, np.ndarray],
    markers: Sequence[Landmark],
    anatomical: Mapping[str, np.ndarray],
    extra_targets: Sequence[tuple[Landmark, np.ndarray]] = (),
    posture: Sequence[tuple[str, float, float]] = (),
    config: RefitConfig | None = None,
    static_posture: Sequence[tuple[str, float, float]] = (),
) -> Calibration:
    """Fit the static pose and place every marker on its body.

    Args:
        model: Compiled (subject) model.
        static: ``marker -> (3,)`` mean static position [m].
        markers: One :class:`Landmark` per marker (``source`` the marker name,
            ``body`` its body); their offsets are replaced.
        anatomical: ``marker -> (3,)`` body-frame model position of the markers on
            bony landmarks (e.g. from :func:`mesh_landmark`); only these (and
            *extra_targets*) fit the static pose.
        extra_targets: Further ``(landmark, world target)`` pairs of the static fit
            (e.g. hip centres on the femur origins).
        posture: ``(joint, value, weight)`` priors of the static fit and of the
            returned map.
        config: Solver options.
        static_posture: Further priors of the static fit only (e.g. the joints of
            quiet standing that the landmarks set poorly).

    Returns:
        The calibration.
    """
    lms = [
        dataclasses.replace(lm, pos=tuple(float(v) for v in anatomical[lm.source]))
        for lm in markers
        if lm.source in anatomical and lm.source in static
    ]
    lms += [lm for lm, _ in extra_targets]
    targets = {
        lm.source: np.asarray(static[lm.source]) for lm in lms if lm.source in static
    }
    targets |= {lm.source: np.asarray(t) for lm, t in extra_targets}
    smap = LandmarkMap("static", "1", tuple(lms), posture=(*posture, *static_posture))
    cfg = config or RefitConfig(max_iters=200, step_tol=1e-9)
    ik = LandmarkIK(model, smap, cfg)
    pos = np.stack([targets[lm.source] for lm in lms])
    q, _ = ik.solve(_seed_root(model, targets, smap), pos, np.zeros((0, 4)))
    q, _ = ik.solve(q, pos, np.zeros((0, 4)))
    err = np.linalg.norm(ik.landmarks(q) - pos, axis=1)
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    placed = []
    for lm in markers:
        if lm.source not in static:
            continue
        b = model.body(lm.body).id
        off = d.xmat[b].reshape(3, 3).T @ (np.asarray(static[lm.source]) - d.xpos[b])
        placed.append(
            dataclasses.replace(lm, site=None, pos=tuple(float(v) for v in off))
        )
    lmap = LandmarkMap("markers", "1", tuple(placed), posture=tuple(posture))
    return Calibration(
        lmap=lmap,
        qpos=q,
        static_error_m={lm.source: float(e) for lm, e in zip(lms, err, strict=True)},
    )


@dataclass(frozen=True)
class MarkerFit:
    """A per-frame marker fit.

    Attributes:
        qpos: ``(T, nq)`` poses.
        error_m: ``(T, M)`` marker distances from their model points [m].
        names: Marker names of the columns.
        iterations: ``(T,)`` solver steps per frame.
    """

    qpos: np.ndarray
    error_m: np.ndarray
    names: tuple[str, ...]
    iterations: np.ndarray

    def summary(self) -> dict[str, object]:
        """RMS over all markers and frames, its per-marker values and the largest errors [mm]."""
        e = self.error_m * 1e3
        return {
            "rms_mm": float(np.sqrt(np.mean(e**2))),
            "p99_mm": float(np.percentile(e, 99)),
            "max_mm": float(e.max()),
            "frame_rms_max_mm": float(np.sqrt(np.mean(e**2, axis=1)).max()),
            "per_marker_rms_mm": {
                n: float(np.sqrt(np.mean(e[:, i] ** 2)))
                for i, n in enumerate(self.names)
            },
        }


def fit_markers(
    model: mujoco.MjModel,
    lmap: LandmarkMap,
    markers: Mapping[str, np.ndarray],
    seed: np.ndarray,
    config: RefitConfig | None = None,
    posture: np.ndarray | None = None,
) -> MarkerFit:
    """Fit a marker trajectory frame by frame with :class:`LandmarkIK`.

    Args:
        model: The calibrated model.
        lmap: Calibrated map (:attr:`Calibration.lmap`).
        markers: ``marker -> (T, 3)`` positions [m], no NaN.
        seed: Start pose of the first frame (e.g. the static pose moved to the
            first frame's pelvis).
        config: Solver options.
        posture: ``(T, P)`` per-frame values of the map's posture priors
            (``None``: the map's fixed values).

    Returns:
        The fit.
    """
    names = tuple(lm.source for lm in lmap.landmarks)
    pos = np.stack([np.asarray(markers[n], float) for n in names], axis=1)
    if np.isnan(pos).any():
        raise ValueError("fill or drop missing marker samples before fitting")
    ik = LandmarkIK(model, lmap, config)
    q, iters = ik.fit(pos, np.zeros((len(pos), 0, 4)), seed, posture)
    err = np.stack(
        [
            np.linalg.norm(ik.landmarks(qq) - p, axis=1)
            for qq, p in zip(q, pos, strict=True)
        ]
    )
    return MarkerFit(q, err, names, iters)


__all__ = [
    "HARRINGTON_MM",
    "Calibration",
    "JointCentreFit",
    "MarkerFit",
    "MeshLandmark",
    "calibrate_markers",
    "cluster_poses",
    "fill_gaps",
    "fit_markers",
    "functional_joint_centre",
    "harrington_hip_centres",
    "mesh_landmark",
]
