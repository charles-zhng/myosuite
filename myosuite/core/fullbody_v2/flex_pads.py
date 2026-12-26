# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P3.13 (experimental): deformable heel and fingertip pads.

Each pad is a volumetric MuJoCo flex: a block of ``counts`` grid points split
into tetrahedra (six per hexahedral cell). Its inner face is pinned to the
bone (the flex vertices are points of the parent body); every other point is
a child body of the bone with three slide joints. Elasticity is MuJoCo's
simplified Stable Neo-Hookean material (``mjsFlex.elastic3d = 1``), which needs
the ``discrete`` integrator; the default Saint Venant-Kirchhoff material
softens under compression and collapses beyond about 30 % strain, below the
heel pad's working range. Damping is Rayleigh (stiffness-proportional).

* **Heel**: one pad per foot under the calcaneus, centred below the heel ends of
  the medial and lateral foot capsules (found by name, so the pass does not
  depend on their exact positions). The rigid capsules stay: the pad
  protrudes ``protrusion`` below them, and they act as the bottoming-out stop.
* **Fingertips** (only with ``enable_fingers``): one pad per distal phalanx,
  replacing myo_sim's pulp ellipsoid (``*_coll_2``, collisions disabled), whose
  outer surface becomes the pad's free face.

Material, geometry and contact values with their sources are in
``data/flex_pads_params.json``. The pads add ``3 x`` (free points) DoFs, and
the bodies they add after the calcaneus and the distal phalanges shift the
``qpos``/``qvel`` addresses of every later joint. Flex collision against
height fields is not implemented in MuJoCo Warp 4.1: :func:`check_terrain`
raises a clear error for such scenes.

Solver iterations: with the body's ``impratio`` 4, the Newton solve at pad
contact onset needs up to 16 iterations on CPU and 22 on Warp. At the default 8
it stops early, and the motion then depends on where each backend stops (after
100 steps of a passive drop, ``qpos`` differs by 4e-3 to 1.6e-2).
:data:`CONVERGED_ITERATIONS` removes that, at about 35 % of Warp throughput
(1024 and 4096 worlds, random excitation). No config uses it by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import contacts
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.flex_pads_params import (
    PadParams,
    load_flex_pad_params,
)

PREFIX = "flexpad_"
"""Name prefix of every flex, body and joint this pass adds."""

SIDES = ("r", "l")

REGIONS = ("heel", "fingertip")

CONVERGED_ITERATIONS = 30
"""``FullbodyV2SpecConfig.iterations`` at which a passive drop onto the heel
pads converges at every step on both backends (at most 16 iterations on CPU, 22
on Warp). At 16, Warp stops early in some runs. The remaining CPU to Warp
difference over 100 steps is up to 6.4e-4: rounding decides whether a vertex
that just reaches the floor makes contact in one step or the next."""

HEEL_BODY = "calcn"
HEEL_GEOMS = ("foot_col1", "foot_col3")
"""Medial and lateral heel-to-metatarsal capsules; their posterior ends are the heel."""

FINGERTIPS: tuple[tuple[str, str, str], ...] = (
    ("thumb", "distal_thumb", "distal_thumb_coll_2"),
    ("index", "distph2", "distph2_coll_2"),
    ("middle", "distph3", "distph3_coll_2"),
    ("ring", "distph4", "distph4_coll_2"),
    ("little", "distph5", "5distph_coll_2"),
)
"""``(pad name, distal phalanx body, pulp ellipsoid)`` per digit."""

FINGERTIP_SHAFT_GEOMS = {
    "thumb": "distal_thumb_coll",
    "index": "distph2_coll",
    "middle": "distph3_coll",
    "ring": "distph4_coll",
    "little": "5distph_coll",
}
"""Distal phalanx capsule per digit: the pad's outward normal points away from it."""

_SELFCOLLIDE_NONE = 0
_SNH = 1


@dataclass(frozen=True)
class PadGeometry:
    """Placement of one pad in its parent body frame.

    Attributes:
        name: Flex name (side-suffixed).
        body: Parent body.
        origin: Centre of the free (skin) face [m].
        rotation: Columns are the pad axes: footprint length, footprint width,
            and the inward normal (free face to pinned face).
        size: ``(length, width, thickness)`` [m].
        counts: Grid points along the three pad axes (the last is through
            the thickness, its last layer pinned).
    """

    name: str
    body: str
    origin: np.ndarray
    rotation: np.ndarray
    size: tuple[float, float, float]
    counts: tuple[int, int, int]

    def points(self) -> np.ndarray:
        """Grid points in the parent frame, in :func:`pad_mesh` order."""
        local, _ = pad_mesh(self.counts, self.size)
        return self.origin + local @ self.rotation.T

    def pinned(self) -> np.ndarray:
        """Mask of the points on the pinned (inner) face."""
        local, _ = pad_mesh(self.counts, self.size)
        return np.isclose(local[:, 2], self.size[2])


def pad_mesh(
    counts: tuple[int, int, int], size: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Grid points and tetrahedra of a ``size`` block, free face at ``z = 0``.

    Args:
        counts: Points per axis (each at least 2).
        size: ``(length, width, thickness)`` [m]; the footprint is centred.

    Returns:
        ``(points (n, 3), tets (6 * cells, 4))``; points ordered x, then y,
        then z fastest. Every cell is split into six tetrahedra around its
        main diagonal (Kuhn), which tiles conformingly.
    """
    nx, ny, nz = counts
    if min(counts) < 2:
        raise ValueError(f"pad counts must be at least 2 per axis: {counts}")
    xs = np.linspace(-size[0] / 2, size[0] / 2, nx)
    ys = np.linspace(-size[1] / 2, size[1] / 2, ny)
    zs = np.linspace(0.0, size[2], nz)
    points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    idx = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    paths = (
        ((1, 0, 0), (1, 1, 0)),
        ((1, 0, 0), (1, 0, 1)),
        ((0, 1, 0), (1, 1, 0)),
        ((0, 1, 0), (0, 1, 1)),
        ((0, 0, 1), (1, 0, 1)),
        ((0, 0, 1), (0, 1, 1)),
    )
    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                for (a1, b1, c1), (a2, b2, c2) in paths:
                    tets.append(
                        [
                            idx[i, j, k],
                            idx[i + a1, j + b1, k + c1],
                            idx[i + a2, j + b2, k + c2],
                            idx[i + 1, j + 1, k + 1],
                        ]
                    )
    return points, np.asarray(tets, dtype=int)


def _geom_frame(geom: mujoco.MjsGeom) -> tuple[np.ndarray, np.ndarray]:
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(geom.quat, dtype=float))
    return np.asarray(geom.pos, dtype=float), rot.reshape(3, 3)


def _capsule_ends(geom: mujoco.MjsGeom) -> np.ndarray:
    pos, rot = _geom_frame(geom)
    return np.stack([pos - geom.size[1] * rot[:, 2], pos + geom.size[1] * rot[:, 2]])


def _require_geom(spec: mujoco.MjSpec, name: str, body: str) -> mujoco.MjsGeom:
    geom = spec.geom(name)
    if geom is None or geom.parent.name != body:
        raise ValueError(f"flex_pads: geom {name!r} not found on body {body!r}")
    return geom


def heel_geometry(
    spec: mujoco.MjSpec, params: PadParams, counts: tuple[int, int, int]
) -> PadGeometry:
    """Right heel pad below the posterior ends of the foot capsules.

    The calcaneus frame is x anterior, y up, z right. The pad's free face lies
    ``protrusion`` below the lowest posterior capsule surface, centred under
    the posterior capsule ends; its footprint is ``length`` along x and
    ``width`` along z.
    """
    body = f"{HEEL_BODY}_r"
    end_list = []
    radii = []
    for stem in HEEL_GEOMS:
        geom = _require_geom(spec, f"{stem}_r", body)
        if int(geom.type) != int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            raise ValueError(f"flex_pads: {stem}_r is not a capsule")
        e = _capsule_ends(geom)
        end_list.append(e[np.argmin(e[:, 0])])
        radii.append(float(geom.size[0]))
    ends = np.asarray(end_list)
    skin = float(np.min(ends[:, 1] - np.asarray(radii)))
    origin = np.array(
        [ends[:, 0].mean(), skin - params.value("protrusion"), ends[:, 2].mean()]
    )
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    size = (
        params.value("length"),
        params.value("width"),
        params.value("thickness"),
    )
    return PadGeometry(f"{PREFIX}heel_r", body, origin, rotation, size, counts)


def fingertip_geometry(
    spec: mujoco.MjSpec,
    digit: str,
    body_stem: str,
    pulp: str,
    params: PadParams,
    counts: tuple[int, int, int],
) -> PadGeometry:
    """Right fingertip pad in place of myo_sim's pulp ellipsoid *pulp*.

    The free face is the ellipsoid's outer surface along its thinnest axis
    (pointing away from the phalanx capsule); the footprint is the ellipsoid's
    other two diameters, the thickness is ``thickness``.
    """
    body = f"{body_stem}_r"
    geom = _require_geom(spec, f"{pulp}_r", body)
    if int(geom.type) != int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        raise ValueError(f"flex_pads: {pulp}_r is not an ellipsoid")
    shaft = _require_geom(spec, f"{FINGERTIP_SHAFT_GEOMS[digit]}_r", body)
    pos, rot = _geom_frame(geom)
    semi = np.asarray(geom.size, dtype=float)
    order = np.argsort(-semi)
    normal = rot[:, order[2]]
    if normal @ (pos - np.asarray(shaft.pos, dtype=float)) < 0:
        normal = -normal
    inward = -normal
    length_axis = rot[:, order[0]]
    width_axis = np.cross(inward, length_axis)
    rotation = np.stack([length_axis, width_axis, inward], axis=1)
    origin = pos + semi[order[2]] * normal
    size = (2 * semi[order[0]], 2 * semi[order[1]], params.value("thickness"))
    return PadGeometry(f"{PREFIX}{digit}_r", body, origin, rotation, size, counts)


def _mirror_matrices(spec: mujoco.MjSpec, bodies: set[str]) -> dict[str, np.ndarray]:
    """Right-to-left body-frame reflection per right body, as the symmetry audit finds it.

    The audit snaps each body pair's reflection to a signed permutation; the
    pads are mirrored with that exact permutation.
    """
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        SNAP_TOLERANCE,
        MirrorFrames,
    )

    model = spec.compile()
    pairs = []
    for b in spec.bodies:
        name = b.name
        if name.endswith("_r") and spec.body(name[:-2] + "_l") is not None:
            pairs.append((model.body(name).id, model.body(name[:-2] + "_l").id))
    frames = MirrorFrames(model, pairs)
    out = {}
    for name in bodies:
        m, snap = frames.local(model.body(name).id, model.body(name[:-2] + "_l").id)
        if snap >= SNAP_TOLERANCE or not np.allclose(np.abs(m).sum(axis=0), 1.0):
            raise ValueError(f"flex_pads: {name} has no exact left mirror ({snap:.2e})")
        out[name] = m
    return out


def _mirror(geometry: PadGeometry, m: np.ndarray) -> PadGeometry:
    return PadGeometry(
        geometry.name[:-2] + "_l",
        geometry.body[:-2] + "_l",
        m @ geometry.origin,
        m @ geometry.rotation,
        geometry.size,
        geometry.counts,
    )


def _check_left(spec: mujoco.MjSpec, names: list[str], m: np.ndarray) -> None:
    for name in names:
        right, left = spec.geom(name), spec.geom(name[:-2] + "_l")
        if left is None:
            raise ValueError(f"flex_pads: geom {name[:-2]}_l missing")
        err = np.abs(m @ np.asarray(right.pos) - np.asarray(left.pos)).max()
        if err > 1e-6:
            raise ValueError(f"flex_pads: {name} / _l are not mirrored ({err:.2e} m)")


def add_pad(
    spec: mujoco.MjSpec,
    geometry: PadGeometry,
    params: PadParams,
    contact: PadParams,
) -> mujoco.MjsFlex:
    """Add one pad (bodies, slide joints and flex) to *spec* in place.

    The free points become child bodies of ``geometry.body`` with three slide
    joints along the parent's axes. Their mass, ``density x volume /
    points`` each, is taken from the parent body so the segment mass is
    unchanged (the parent's inertia is left as it is).

    Args:
        spec: Uncompiled spec.
        geometry: Placement.
        params: Material and geometry record of the region.
        contact: The ``contact`` record (stiffness, damping, friction).

    Returns:
        The new flex.
    """
    parent = spec.body(geometry.body)
    points = geometry.points()
    pinned = geometry.pinned()
    _, tets = pad_mesh(geometry.counts, geometry.size)
    volume = float(np.prod(geometry.size))
    vertex_mass = params.value("density") * volume / len(points)
    free_mass = vertex_mass * int((~pinned).sum())
    if parent.mass <= 2 * free_mass:
        raise ValueError(
            f"flex_pads: {geometry.body} ({parent.mass} kg) is too light for a "
            f"{free_mass:.4f} kg pad"
        )
    parent.mass = parent.mass - free_mass
    spacing = min(s / (n - 1) for s, n in zip(geometry.size, geometry.counts))
    inertia = vertex_mass * spacing**2 / 6.0
    side = geometry.name[-1]
    stem = geometry.name[:-2]
    vertbody, vert = [], []
    for i, (p, pin) in enumerate(zip(points, pinned)):
        if pin:
            vertbody.append(geometry.body)
            vert.extend(p.tolist())
            continue
        name = f"{stem}_v{i}_{side}"
        body = parent.add_body(name=name, pos=p.tolist())
        body.mass = vertex_mass
        body.inertia = [inertia] * 3
        body.explicitinertial = True
        for ax, axis in zip("xyz", np.eye(3)):
            body.add_joint(
                name=f"{stem}_v{i}_{ax}_{side}",
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=axis.tolist(),
                limited=mujoco.mjtLimited.mjLIMITED_FALSE,
                damping=[0.0] * 3,
                armature=0.0,
                stiffness=[0.0] * 3,
            )
        vertbody.append(name)
        vert.extend([0.0, 0.0, 0.0])
    flex = spec.add_flex()
    flex.name = geometry.name
    flex.dim = 3
    flex.vertbody = vertbody
    flex.vert = vert
    flex.elem = tets.ravel().tolist()
    flex.young = params.value("young")
    flex.poisson = params.value("poisson")
    flex.damping = params.value("damping")
    flex.elastic3d = _SNH
    flex.radius = params.value("radius")
    flex.selfcollide = _SELFCOLLIDE_NONE
    flex.contype = 1
    flex.conaffinity = 0
    flex.condim = 3
    flex.priority = 1
    flex.friction = [contact.value("friction"), 0.005, 1e-4]
    flex.solref = [contact.value("timeconst"), contact.value("dampratio")]
    flex.solimp = [
        contact.value("dmin"),
        contact.value("dmax"),
        contact.value("width"),
        0.5,
        2.0,
    ]
    flex.rgba = [0.85, 0.6, 0.55, 1.0]
    flex.group = 1
    return flex


RIG_BODY = "rig_r"
"""Name of the indenter body of :func:`rig_spec` (side-suffixed for :func:`add_pad`)."""


def rig_spec(
    params: PadParams,
    contact: PadParams,
    size: tuple[float, float, float],
    counts: tuple[int, int, int],
    *,
    load_mass: float = 1.0,
    friction: bool = True,
    timestep: float = 0.002,
    stop: float | None = None,
    body_contacts: bool = True,
) -> mujoco.MjSpec:
    """A single pad under a rigid body on a vertical slide, above a floor.

    The bench test of the pad material: the pad hangs below body
    :data:`RIG_BODY` (slide joint ``rig_z``, mass *load_mass*), its free face
    at ``z = 0`` touching the floor plane, gravity off. Load it through
    ``xfrc_applied`` or ``qfrc_applied`` on ``rig_z``.

    Args:
        params: Material record (``young``, ``poisson``, ``damping``,
            ``density``, ``radius``).
        contact: Contact record.
        size: Pad ``(length, width, thickness)`` [m].
        counts: Grid points.
        load_mass: Mass of the loading body [kg].
        friction: Floor contact with friction (``condim`` 3) or frictionless
            (``condim`` 1, homogeneous compression).
        timestep: Physics timestep [s].
        stop: If set, a rigid box on the rig whose lower face is *stop* [m]
            above the pad's free face: the bone/foot-capsule stop of the
            heel pad (``protrusion``).
        body_contacts: Use the full body's contact settings of the
            :mod:`~myosuite.core.fullbody_v2.contacts` pass (``impratio`` and
            the stop's ``solref``/``solimp``/``priority``); ``False`` keeps
            MuJoCo's defaults (``impratio`` 1), as the body had before that
            pass set them.

    Returns:
        Uncompiled spec (``discrete`` integrator, Newton, elliptic cone).
    """
    spec = mujoco.MjSpec()
    opt = spec.option
    opt.integrator = int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    opt.timestep = timestep
    opt.gravity = [0.0, 0.0, 0.0]
    opt.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    if body_contacts:
        opt.impratio = contacts.IMPRATIO
    floor = spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.1]
    )
    floor.contype = 1
    floor.conaffinity = 1
    rig = spec.worldbody.add_body(name=RIG_BODY)
    rig.add_joint(name="rig_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    rig.mass = load_mass + density_mass(params, size)
    rig.inertia = [1e-2] * 3
    rig.explicitinertial = True
    geometry = PadGeometry(
        f"{PREFIX}rig_r", RIG_BODY, np.zeros(3), np.eye(3), size, counts
    )
    flex = add_pad(spec, geometry, params, contact)
    flex.condim = 3 if friction else 1
    if stop is not None:
        half = 0.5 * size[2]
        box = rig.add_geom(
            name="rig_stop",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[size[0] / 2, size[1] / 2, half],
            pos=[0.0, 0.0, stop + half],
            contype=1,
            conaffinity=0,
            mass=0.0,
        )
        if body_contacts:
            box.solref = list(contacts.CONTACT_SOLREF)
            box.solimp = list(contacts.CONTACT_SOLIMP)
            box.priority = contacts.BODY_PRIORITY
    return spec


def rig_compression(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Mean compression [m] of the rig pad: thickness lost between its faces."""
    adr, num = model.flex_vertadr[0], model.flex_vertnum[0]
    bodies = model.flex_vertbodyid[adr : adr + num]
    free_face = (bodies != model.body(RIG_BODY).id) & (model.body_pos[bodies, 2] < 1e-9)
    bottom = data.flexvert_xpos[adr : adr + num][free_face, 2].mean()
    return float(bottom - data.qpos[model.joint("rig_z").qposadr[0]])


def floor_force(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Total normal force [N] of the contacts with geom ``floor``."""
    floor = model.geom("floor").id
    total = 0.0
    wrench = np.zeros(6)
    for i in range(data.ncon):
        if floor in (data.contact.geom1[i], data.contact.geom2[i]):
            mujoco.mj_contactForce(model, data, i, wrench)
            total += wrench[0]
    return float(total)


def force_deflection(
    model: mujoco.MjModel,
    loads: np.ndarray,
    settle: float = 0.6,
    damping: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Quasi-static compression and floor force of :func:`rig_spec` under *loads*.

    Each load [N] pushes the rig down (``qfrc_applied``) from rest for
    *settle* seconds with extra viscous damping on ``rig_z`` so it settles.

    Returns:
        ``(compression [m], floor force [N])`` per load.
    """
    dof = model.joint("rig_z").dofadr[0]
    saved = float(model.dof_damping[dof])
    model.dof_damping[dof] = damping
    data = mujoco.MjData(model)
    comp, force = [], []
    try:
        for load in loads:
            mujoco.mj_resetData(model, data)
            data.qfrc_applied[dof] = -float(load)
            for _ in range(int(round(settle / model.opt.timestep))):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            comp.append(rig_compression(model, data))
            force.append(floor_force(model, data))
    finally:
        model.dof_damping[dof] = saved
    return np.asarray(comp), np.asarray(force)


def load_cycle(
    model: mujoco.MjModel, peak: float, duration: float, preload: float = 2.0
) -> dict[str, float]:
    """One haversine load-unload cycle of :func:`rig_spec`; energy dissipated.

    The rig settles under *preload* [N], then the applied load follows
    ``preload + (peak - preload) sin^2(pi t / duration)``. Work is integrated
    from the applied load and the rig velocity.

    Returns:
        ``work_in`` and ``work_out`` [J] (loading and unloading halves),
        ``dissipation`` (``1 - out / in``), ``peak_compression`` [m] and
        ``peak_force`` [N] (floor).
    """
    dof = model.joint("rig_z").dofadr[0]
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    saved = float(model.dof_damping[dof])
    model.dof_damping[dof] = 50.0
    data.qfrc_applied[dof] = -preload
    for _ in range(int(0.5 / dt)):
        mujoco.mj_step(model, data)
    model.dof_damping[dof] = saved
    data.qvel[:] = 0.0
    work_in = work_out = 0.0
    peak_c = peak_f = 0.0
    n = int(round(duration / dt))
    for i in range(n):
        load = preload + (peak - preload) * np.sin(np.pi * (i + 0.5) / n) ** 2
        data.qfrc_applied[dof] = -load
        q0 = data.qpos[model.joint("rig_z").qposadr[0]]
        mujoco.mj_step(model, data)
        dw = load * (q0 - data.qpos[model.joint("rig_z").qposadr[0]])
        if i < n // 2:
            work_in += dw
        else:
            work_out -= dw
        peak_c = max(peak_c, rig_compression(model, data))
        peak_f = max(peak_f, floor_force(model, data))
    return {
        "work_in": work_in,
        "work_out": work_out,
        "dissipation": 1.0 - work_out / work_in if work_in > 0 else float("nan"),
        "peak_compression": peak_c,
        "peak_force": peak_f,
    }


def density_mass(params: PadParams, size: tuple[float, float, float]) -> float:
    """Pad mass [kg] of a ``size`` block."""
    return params.value("density") * float(np.prod(size))


def pad_names(cfg: FullbodyV2SpecConfig) -> tuple[str, ...]:
    """Flex names the pass adds for *cfg* (right then left)."""
    stems = []
    if "heel" in cfg.flex_pad_regions:
        stems.append("heel")
    if "fingertip" in cfg.flex_pad_regions and cfg.enable_fingers:
        stems += [digit for digit, _, _ in FINGERTIPS]
    return tuple(f"{PREFIX}{s}_{side}" for side in SIDES for s in stems)


def check_terrain(model: mujoco.MjModel | mujoco.MjSpec) -> None:
    """Raise if a model with flex pads also has a height field.

    MuJoCo Warp 4.1 does not implement flex-height-field collision (its
    ``put_model`` raises a ``NotImplementedError``), so pads on height-field
    terrain cannot train on GPU. Call this after adding terrain to a scene.

    Raises:
        ValueError: If the model has both a flex and a height-field geom.
    """
    hfield = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    if isinstance(model, mujoco.MjSpec):
        has_flex = len(model.flexes) > 0
        has_hfield = any(int(g.type) == hfield for g in model.geoms)
    else:
        has_flex = model.nflex > 0
        has_hfield = bool(np.any(model.geom_type == hfield))
    if has_flex and has_hfield:
        raise ValueError(
            "flex pads (enable_flex_pads) cannot be used with height-field terrain: "
            "MuJoCo Warp 4.1 has no flex-height-field collision; use flat or "
            "box/mesh terrain, or turn the pads off"
        )


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the heel (and, with fingers, fingertip) pads of *cfg* in place.

    Idempotent: a spec that already has the pads is returned unchanged.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config; reads ``integrator``, ``enable_fingers``,
            ``flex_pad_regions``, ``flex_heel_counts`` and
            ``flex_fingertip_counts``.

    Returns:
        *spec*.

    Raises:
        ValueError: If the integrator is not ``discrete``, the scene has a
            height field, or a geom the pads are placed from is missing or
            not mirrored.
    """
    if cfg.integrator != "discrete":
        raise ValueError(
            "flex pads need integrator='discrete' (Stable Neo-Hookean flex "
            f"elasticity); got {cfg.integrator!r}"
        )
    names = pad_names(cfg)
    existing = {f.name for f in spec.flexes}
    if names and set(names) <= existing:
        return spec
    if existing & set(names):
        raise ValueError(f"flex_pads: partial pads in the spec: {sorted(existing)}")
    params = load_flex_pad_params()
    right: list[tuple[PadGeometry, PadParams, list[str]]] = []
    if "heel" in cfg.flex_pad_regions:
        right.append(
            (
                heel_geometry(spec, params.heel, cfg.flex_heel_counts),
                params.heel,
                [f"{g}_r" for g in HEEL_GEOMS],
            )
        )
    if "fingertip" in cfg.flex_pad_regions and cfg.enable_fingers:
        for digit, body, pulp in FINGERTIPS:
            geometry = fingertip_geometry(
                spec, digit, body, pulp, params.fingertip, cfg.flex_fingertip_counts
            )
            right.append(
                (
                    geometry,
                    params.fingertip,
                    [f"{pulp}_r", f"{FINGERTIP_SHAFT_GEOMS[digit]}_r"],
                )
            )
    if not right:
        return spec
    mirrors = _mirror_matrices(spec, {g.body for g, _, _ in right})
    pads = []
    for geometry, region, refs in right:
        m = mirrors[geometry.body]
        _check_left(spec, refs, m)
        pads.append((geometry, region))
        pads.append((_mirror(geometry, m), region))
    check_terrain(spec)
    # SNH flexes do not compile under other integrators; later passes compile probes.
    spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    for geometry, region in pads:
        add_pad(spec, geometry, region, params.contact)
    if "fingertip" in cfg.flex_pad_regions and cfg.enable_fingers:
        for _, _, pulp in FINGERTIPS:
            for side in SIDES:
                geom = spec.geom(f"{pulp}_{side}")
                geom.contype = 0
                geom.conaffinity = 0
    return spec
