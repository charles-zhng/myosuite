# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The thoracic transversospinalis (``enable_thoracic_extensors``, opt-in).

Christophy 2012's torso has no short extensor of the thoracic spine: multifidus
starts at L1, and the only muscles crossing the thoracic discs are the long
erector slips (``LTpT_*``, ``IL_R*``), whose paths go on into the lumbar spine.
Semispinalis thoracis, the thoracic multifidus and the rotatores (the
transversospinalis, TS) run from the transverse processes to the spinous
processes 1-2 (rotatores), 2-4 (multifidus) and 4-6 (semispinalis) segments
above (StatPearls, "Anatomy, Back, Muscles", NBK537074). In vivo their summed
cross-section is 2.2-3.1 cm2 per side at every slice from T4 to T12, about 4.2-4.8
cm behind the vertebral body (:mod:`~myosuite.biomechanics.thoracic_extensor_refs`:
Anderson 2012, 100 adults, QCT; Pai 2021, 6 young adults, MRI).

This pass adds, on both sides, one lumped TS fascicle per insertion vertebra T1-T11,
each spanning :data:`SPAN` segments (the middle of the 1-6 range) to its origin on
T4-L2 (``TS_T1_T4_r`` ... ``TS_T11_L2_r``):

* path: one site per vertebra and side at the measured TS centroid (posterior
  distance along the spine's normal and lateral offset from the vertebral body
  centroid, :func:`~myosuite.biomechanics.thoracic_extensor_refs.ts_value`); the
  fascicle runs through the sites of every vertebra it spans, so its moment arm
  about each disc is the centroid distance there. T1-T3 have no measurement and
  take T4's position. The line of action is the centroid line: no axial-rotation
  arm;
* cross-section: every fascicle has the same PCSA, the mean measured TS area of
  T4-T12 over :data:`SPAN` (each interior slice is then cut by :data:`SPAN`
  fascicles); peak force is ``sigma_trunk x PCSA`` through the ``ref_male_pcsa``
  calibration (:func:`muscle_group`), and multifidus' implied tension before it;
* fibres: no thoracic TS fibre length was read; the optimal fibre length is the
  path length at ``qpos0`` times the mean ratio of the lumbar multifidus fascicles
  of the same body, and the tendon slack sets the multifidus' mean normalized fibre
  length at ``qpos0``; activation dynamics and curve shapes are ``MF_m1s``'.

Requires ``enable_thoracic_spine``. Runs after the thoracic erector pass, before
scaling.
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SIDES = ("r", "l")
SPAN = 3
"""Segments each lumped fascicle spans."""
INSERTIONS = tuple(range(1, 12))
"""Insertion vertebrae (T1-T11); origins are ``SPAN`` below, down to L2."""
MEASURED = tuple(range(4, 13))
"""Vertebrae (T4-T12) whose measured TS area sets the fascicle PCSA."""
TEMPLATE = "MF_m1s"
"""Muscle whose dynamics, curve shapes and operating range the fascicles copy."""
PATTERN = r"^TS_T\d+_[TL]\d+$"
"""Fascicle names without side suffix."""
GROUP = "transversospinalis_thoracis"
MULTIFIDUS_PCSA_CM2 = 23.9
"""Ward 2009 multifidus PCSA (``trunk_neck_refs.PCSA_CM2``), to give the new
fascicles multifidus' implied tension before calibration."""


def vertebra_name(k: int) -> str:
    """``T1`` ... ``T12``, ``L1``, ``L2``."""
    return f"T{k}" if k <= 12 else f"L{k - 12}"


def vertebra_body(k: int) -> str:
    """Body of vertebra *k* (1-12 thoracic, 13-14 lumbar)."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    return ts.vertebra_body(k) if k <= 12 else f"lumbar{k - 12}"


def fascicles() -> tuple[tuple[int, int], ...]:
    """``(insertion, origin)`` vertebra pairs."""
    return tuple((j, j + SPAN) for j in INSERTIONS)


def muscle_name(j: int, o: int, side: str) -> str:
    """Actuator name of the fascicle from vertebra *o* to *j*."""
    return f"TS_{vertebra_name(j)}_{vertebra_name(o)}_{side}"


def fascicle_pcsa_cm2() -> float:
    """PCSA of each fascicle [cm2]: mean measured TS area of :data:`MEASURED` over :data:`SPAN`."""
    from myosuite.biomechanics.thoracic_extensor_refs import ts_value  # noqa: PLC0415

    return float(np.mean([ts_value(k, "csa") for k in MEASURED])) / SPAN


def centroid_cm(k: int) -> tuple[float, float]:
    """Measured TS centroid of vertebra *k*: posterior and lateral distance [cm]."""
    from myosuite.biomechanics.thoracic_extensor_refs import ts_value  # noqa: PLC0415

    k = max(k, MEASURED[0])
    return ts_value(k, "ap"), ts_value(k, "ml")


def muscle_group():  # noqa: ANN201
    """The fascicles as one :class:`~myosuite.core.fullbody_v2.muscle_pcsa.MuscleGroup`."""
    from myosuite.biomechanics.thoracic_extensor_refs import (  # noqa: PLC0415
        ANDERSON2012,
        PAI2021,
    )
    from myosuite.core.fullbody_v2.muscle_pcsa import MuscleGroup  # noqa: PLC0415

    return MuscleGroup(
        "trunk",
        GROUP,
        PATTERN,
        f"{ANDERSON2012}; {PAI2021}: TS area per slice, shared by {SPAN}-segment fascicles",
        pcsa_cm2=fascicle_pcsa_cm2() * len(INSERTIONS),
    )


def _anchor(model: mujoco.MjModel, data: mujoco.MjData, joint: str) -> np.ndarray:
    j = model.joint(joint).id
    b = model.jnt_bodyid[j]
    return data.xpos[b] + data.xmat[b].reshape(3, 3) @ model.jnt_pos[j]


def site_positions(model: mujoco.MjModel) -> dict[int, np.ndarray]:
    """Right-side site of each vertebra 1-14 in the torso frame [m] at ``qpos0``.

    The vertebral body centroid is the vertebra mesh centroid moved anteriorly by
    the offset :func:`~myosuite.core.fullbody_v2.thoracic_spine.level_centres` uses
    (myo_sim's L1/L2 joint from the L1-L2 centroid midpoint); the posterior normal
    is perpendicular, in the sagittal plane, to the chord between the discs above
    and below (T1: the T1/T2-T2/T3 chord).
    """
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    torso = model.body(ts.TORSO).id
    rot, pos = data.xmat[torso].reshape(3, 3), data.xpos[torso]

    def local(x: np.ndarray) -> np.ndarray:
        return rot.T @ (x - pos)

    geoms = [ts.vertebra_geom(k) for k in range(1, 13)] + [
        ts.LUMBAR1_GEOM,
        ts.LUMBAR2_GEOM,
    ]
    centroid = [local(data.geom_xpos[model.geom(g).id]) for g in geoms]
    mid = 0.5 * (centroid[12] + centroid[13])
    dx = float(local(_anchor(model, data, "L1_L2_FE"))[0] - mid[0])
    discs = [ts.level_joint(lv, "FE") for lv in ts.LEVELS]
    discs += [asp.level_joint(lv, "FE") for lv in ("L1_L2", "L2_L3")]
    disc = [local(_anchor(model, data, j)) for j in discs]
    out = {}
    for k in range(1, 15):
        up, down = (disc[0], disc[1]) if k == 1 else (disc[k - 2], disc[k - 1])
        t = (up - down) / np.linalg.norm(up - down)
        n = np.array([-t[1], t[0], 0.0])
        ap, ml = centroid_cm(k)
        c = centroid[k - 1] + np.array([dx, 0.0, 0.0])
        out[k] = c + 0.01 * ap * n + np.array([0.0, 0.0, 0.01 * ml])
    return out


def site_name(k: int, side: str) -> str:
    """Path site of vertebra *k*."""
    return f"TS_{vertebra_name(k)}_site_{side}"


def _native(model: mujoco.MjModel, a: int) -> tuple[float, float]:
    """``(L0, tendon slack)`` of a native muscle [m]."""
    lo, hi = model.actuator_lengthrange[a]
    g = model.actuator_gainprm[a]
    l0 = float((hi - lo) / (g[1] - g[0]))
    return l0, float(lo - g[0] * l0)


def fibre_template(model: mujoco.MjModel) -> tuple[float, float, float]:
    """Mean ``L0 / L`` and normalized fibre length at ``qpos0`` of the right lumbar
    multifidus, and their implied tension ``sum(F0) / 23.9 cm2`` [N/cm2]."""
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    ratio, norm, force = [], [], 0.0
    for a in range(model.nu):
        if not re.match(r"^MF_.*_r$", model.actuator(a).name):
            continue
        l0, lt = _native(model, a)
        length = float(data.actuator_length[a])
        ratio.append(l0 / length)
        norm.append((length - lt) / l0)
        force += float(model.actuator_gainprm[a, 2])
    return float(np.mean(ratio)), float(np.mean(norm)), force / MULTIFIDUS_PCSA_CM2


def add_muscle(
    spec: mujoco.MjSpec, name: str, side: str, l0: float, slack: float, force: float
) -> None:
    """Add native muscle *name* on tendon ``<name>_tendon`` with :data:`TEMPLATE`'s
    dynamics and curve shapes.

    Args:
        spec: Spec with the tendon, edited in place.
        name: Actuator name.
        side: ``"r"`` or ``"l"``, the template's side.
        l0: Optimal fibre length [m].
        slack: Tendon slack length [m].
        force: Peak isometric force [N].
    """
    mf = spec.actuator(f"{TEMPLATE}_{side}")
    r0, r1 = float(mf.gainprm[0]), float(mf.gainprm[1])
    act = spec.add_actuator(name=name, target=f"{name}_tendon")
    act.trntype = mujoco.mjtTrn.mjTRN_TENDON
    act.dyntype = mf.dyntype
    act.gaintype = mf.gaintype
    act.biastype = mf.biastype
    act.dynprm = list(mf.dynprm)
    prm = [r0, r1, force, *list(mf.gainprm[3:10])]
    act.gainprm = prm
    act.biasprm = prm
    act.lengthrange = [slack + r0 * l0, slack + r1 * l0]
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.ctrlrange = list(mf.ctrlrange)
    act.group = mf.group


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the sites, tendons and native muscles of the TS fascicles on both sides.

    Idempotent. Left sites mirror the right ones in the torso frame; each site is
    then written in the frame of its own body at ``qpos0`` (``lumbar1`` and
    ``lumbar2`` do not share the torso's origin).

    Args:
        spec: Uncompiled spec with the thoracic spine, before scaling.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    from myosuite.core.fullbody_v2.symmetry import MIRROR  # noqa: PLC0415

    del cfg
    j0, o0 = fascicles()[0]
    if spec.actuator(muscle_name(j0, o0, "r")) is not None:
        return spec
    model = spec.copy().compile()
    sites = site_positions(model)
    kin = mujoco.MjData(model)
    mujoco.mj_kinematics(model, kin)
    torso = kin.body("torso")
    ratio, norm, sigma = fibre_template(model)
    force = sigma * fascicle_pcsa_cm2()
    for side in SIDES:
        for k, p in sites.items():
            q = p if side == "r" else MIRROR @ p
            body = kin.body(vertebra_body(k))
            world = torso.xpos + torso.xmat.reshape(3, 3) @ q
            local = body.xmat.reshape(3, 3).T @ (world - body.xpos)
            site = spec.body(vertebra_body(k)).add_site(
                name=site_name(k, side), pos=local.tolist(), group=3
            )
            site.size = [0.002, 0.0, 0.0]
        template = spec.tendon(f"{TEMPLATE}_{side}_tendon")
        for j, o in fascicles():
            tendon = spec.add_tendon(name=f"{muscle_name(j, o, side)}_tendon")
            for k in range(j, o + 1):
                tendon.wrap_site(site_name(k, side))
            if template is not None:
                tendon.width = template.width
                tendon.rgba = template.rgba
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    for side in SIDES:
        for j, o in fascicles():
            name = muscle_name(j, o, "r")
            length = float(data.ten_length[model.tendon(f"{name}_tendon").id])
            l0 = ratio * length
            add_muscle(
                spec, muscle_name(j, o, side), side, l0, length - norm * l0, force
            )
    return spec


__all__ = [
    "GROUP",
    "INSERTIONS",
    "PATTERN",
    "SPAN",
    "add_muscle",
    "apply",
    "centroid_cm",
    "fascicle_pcsa_cm2",
    "fascicles",
    "fibre_template",
    "muscle_group",
    "muscle_name",
    "site_positions",
    "vertebra_body",
    "vertebra_name",
]
