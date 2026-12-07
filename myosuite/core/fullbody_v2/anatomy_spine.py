# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P2.11: lumbar spine kinematics, compliant intervertebral joints and ligaments.

myo_sim's torso is Christophy et al. (2012) ``Lumbar_C_210`` with one change: the
hinges ``flex_extension``, ``lat_bending`` and ``axial_rotation`` turn L5/S1 by
the full coordinate, while the other levels follow through joint equalities with
the source slopes. In the source, L5/S1 takes only its share (0.125, 0.1356 and
0.0303 of the coordinate), so myo_sim puts 1.875x (FE), 1.865x (LB) and 6.85x
(AR) the source's lumbar rotation on one coordinate, the excess all at L5/S1.

This pass runs when ``enable_flexible_spine`` is set. Its stages each have a
config field, so they can be ablated:

1. ``spine_reconcile_kinematics``: every level takes its source share of the
   total lumbar rotation (``rhythm`` in ``data/spine_params.json``), and the
   ``Abs_r3`` coupling, the level ranges and the physiological total range
   follow. A MuJoCo hinge turns its body by its own value, so the drivers stay
   the L5/S1 hinges: ``flex_extension``, ``lat_bending`` and ``axial_rotation``
   are the **L5/S1 segmental angles**, and the total lumbar angle is the sum
   over the levels (:func:`total_angle`), ``driver / share(L5_S1)`` while the
   levels are coupled.
2. ``spine_wrap_body``: the source's ``LB_wrap`` body, child of the sacrum,
   carries the erector cylinder ``back_cylinder_s`` (and its side sites) and
   turns 0.6x / translates with the total flexion, instead of the cylinder
   riding on ``lumbar5``.
3. ``spine_compliant_axes``: on each listed axis the level couplings are
   removed and every level becomes an independent hinge with a polynomial spring
   (fitted to the osteoligamentous ranges of motion at 10 N m of Yamamoto et al.
   1989) and a damper (``stiffness``/``damping``). ``Abs_r3`` and the wrap body
   then follow the total flexion through tendon equalities on the fixed tendon
   :data:`FE_TOTAL_TENDON`.
4. ``spine_ligaments`` (coupled flexion only, since the compliant springs
   already contain the ligaments): adds the interspinous and supraspinous
   strands that ``spine_params.json`` lists under ``ligaments``, with the slack
   lengths given there (pull-only tendons, as the ligament pass adds its own).

With ``enable_flexible_spine=False`` none of this runs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.couplings import BASE_SOLREF, DAMPRATIO
from myosuite.core.fullbody_v2.data.spine_params import (
    AXES,
    LEVELS,
    SpineParams,
    load_spine_params,
)

MASTER_JOINTS: dict[str, str] = {
    "FE": "flex_extension",
    "LB": "lat_bending",
    "AR": "axial_rotation",
}
"""The L5/S1 hinges, which drive the coupled levels."""

BASE_COUPLINGS: dict[str, float] = {
    "L1_L2_FE_con": 0.255,
    "L2_L3_FE_con": 0.231,
    "L3_L4_FE_con": 0.204,
    "L4_L5_FE_con": 0.185,
    "L1_L2_LB_con": 0.188,
    "L2_L3_LB_con": 0.2501,
    "L3_L4_LB_con": 0.2453,
    "L4_L5_LB_con": 0.1811,
    "L1_L2_AR_con": 0.02889,
    "L2_L3_AR_con": 0.03111,
    "L3_L4_AR_con": 0.03778,
    "L4_L5_AR_con": 0.03778,
    "Abs_r3_con": 0.6429,
}
"""Linear coefficients of myo_sim's lumbar couplings (checked as a precondition)."""

WRAP_BODY = "LB_wrap"
WRAP_GEOM = "back_cylinder_s"
WRAP_JOINTS: tuple[tuple[str, str, tuple[float, float, float]], ...] = (
    ("LB_wrapjnt_t1", "t1", (1.0, 0.0, 0.0)),
    ("LB_wrapjnt_t2", "t2", (0.0, 1.0, 0.0)),
    ("LB_wrapjnt_r3", "r3", (0.0, 0.0, 1.0)),
)
"""``LB_wrap`` joints in kinematic order (translations along the sacrum axes
first, as OpenSim's CustomJoint applies them), their ``wrap_body`` key and axis."""

WRAP_BODY_MASS = 0.01
WRAP_BODY_INERTIA = (1e-4, 1e-4, 1e-4)
"""``LB_wrap`` mass [kg] and principal inertia [kg m^2] (``Lumbar_C_210.osim``)."""

FE_TOTAL_TENDON = "spine_fe_total"
"""Fixed tendon summing every level's flexion (used when FE is compliant)."""

_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)


def level_joint(level: str, axis: str) -> str:
    """Hinge of *level* about *axis* (the master hinge at ``L5_S1``)."""
    return MASTER_JOINTS[axis] if level == "L5_S1" else f"{level}_{axis}"


def level_joints(axis: str) -> tuple[str, ...]:
    """Hinges of every lumbar level about *axis*, cranial to caudal."""
    return tuple(level_joint(lv, axis) for lv in LEVELS)


def coupling_name(level: str, axis: str) -> str:
    """myo_sim's equality coupling *level* to the master hinge about *axis*."""
    return f"{level}_{axis}_con"


def total_angle(model: mujoco.MjModel, qpos: np.ndarray, axis: str) -> float:
    """Total lumbar rotation [rad] about *axis*: the sum over the five levels."""
    return float(
        sum(qpos[model.jnt_qposadr[model.joint(j).id]] for j in level_joints(axis))
    )


def source_total(
    axis: str, q_source: float, params: SpineParams | None = None
) -> float:
    """Total lumbar rotation [rad] at Christophy's coordinate value *q_source*."""
    p = load_spine_params() if params is None else params
    return float(p.source_coordinate_scale[axis].value) * q_source


def rhythm_pose(
    model: mujoco.MjModel,
    axis: str,
    total: float,
    params: SpineParams | None = None,
) -> dict[str, float]:
    """Joint values that put the total lumbar rotation *total* [rad] on the rhythm.

    For ``FE`` this includes ``Abs_r3`` and, when the model has them, the
    ``LB_wrap`` joints. At ``total = source_total(axis, q)`` the lumbar bodies
    take the pose of Christophy's model at coordinate ``q``.
    """
    p = load_spine_params() if params is None else params
    pose = {level_joint(lv, axis): p.share(axis, lv) * total for lv in LEVELS}
    if axis == "FE":
        pose["Abs_r3"] = p.abdomen_ratio.value * total
        names = {model.joint(j).name for j in range(model.njnt)}
        for name, key, _ in WRAP_JOINTS:
            if name in names:
                pose[name] = p.wrap_body[key].value * total
    return pose


def rhythm_qpos(
    model: mujoco.MjModel, axis: str, total: float, qpos: np.ndarray | None = None
) -> np.ndarray:
    """*qpos* (default ``qpos0``) with :func:`rhythm_pose` written into it."""
    q = np.array(model.qpos0 if qpos is None else qpos, dtype=float)
    for name, v in rhythm_pose(model, axis, total).items():
        q[model.jnt_qposadr[model.joint(name).id]] = v
    return q


# ------------------------------------------------------------------------ pass


def _joint(spec: mujoco.MjSpec, name: str) -> mujoco.MjsJoint:
    j = spec.joint(name)
    if j is None:
        raise ValueError(f"Joint {name!r} not found in the spec; revisit anatomy_spine")
    return j


def _solref(cfg: FullbodyV2SpecConfig) -> list[float]:
    if cfg.fix_couplings:
        return [float(cfg.coupling_timeconst), DAMPRATIO]
    return list(BASE_SOLREF)


def _coefficient(eq: mujoco.MjsEquality, coef: float, base: float) -> None:
    """Set the linear coefficient of a coupling that is myo_sim's or already ours."""
    data = np.asarray(eq.data, dtype=float)
    current = float(data[1])
    clean = np.allclose(np.delete(data[:5], 1), 0.0)
    if not clean or not (np.isclose(current, base) or np.isclose(current, coef)):
        raise ValueError(
            f"Equality {eq.name!r} has polycoef {data[:5].tolist()}, not myo_sim's "
            f"linear {base}; revisit anatomy_spine"
        )
    data = np.zeros_like(data)
    data[1] = coef
    eq.data = data


def _reconcile(spec: mujoco.MjSpec, p: SpineParams) -> None:
    margin = float(p.segment_range_margin.value)
    for axis in AXES:
        lo, hi = p.range_of(axis)
        r5 = p.share(axis, "L5_S1")
        _joint(spec, MASTER_JOINTS[axis]).range = [r5 * lo, r5 * hi]
        for lv in LEVELS[:-1]:
            share = p.share(axis, lv)
            joint = _joint(spec, level_joint(lv, axis))
            eq = spec.equality(coupling_name(lv, axis))
            if eq is not None:
                if (eq.name1, eq.name2) != (joint.name, MASTER_JOINTS[axis]):
                    raise ValueError(
                        f"{eq.name} does not couple {joint.name} to its master"
                    )
                _coefficient(eq, share / r5, BASE_COUPLINGS[eq.name])
            joint.range = [margin * share * lo, margin * share * hi]
    lo, hi = p.range_of("FE")
    ratio = float(p.abdomen_ratio.value)
    _joint(spec, "Abs_r3").range = [margin * ratio * lo, margin * ratio * hi]


def _make_compliant(spec: mujoco.MjSpec, p: SpineParams, axis: str) -> None:
    for lv in LEVELS:
        joint = _joint(spec, level_joint(lv, axis))
        eq = spec.equality(coupling_name(lv, axis))
        if eq is not None:
            spec.delete(eq)
        lo, hi = p.compliant_range[axis][lv]
        joint.range = [float(lo.value), float(hi.value)]
        joint.stiffness = [float(k.value) for k in p.stiffness[axis][lv]]
        joint.springref = 0.0
        joint.damping = [float(p.damping[axis][lv].value), 0.0, 0.0]


def _follow_total_fe(
    spec: mujoco.MjSpec,
    joint: str,
    ratio: float,
    fe_coupled: bool,
    p: SpineParams,
    solref: list[float],
    solimp: list[float],
) -> None:
    """Couple *joint* to ``ratio`` x the total lumbar flexion (equality ``<joint>_con``).

    With coupled levels this is a joint equality on ``flex_extension``; with
    compliant levels a tendon equality on :data:`FE_TOTAL_TENDON`.
    """
    name = f"{joint}_con"
    joint_coef = ratio / p.share("FE", "L5_S1")
    old = spec.equality(name)
    if old is not None:
        allowed = (BASE_COUPLINGS.get(name, joint_coef), joint_coef, ratio)
        if not any(np.isclose(float(old.data[1]), a) for a in allowed):
            raise ValueError(
                f"Equality {name!r} has coefficient {float(old.data[1])}, not "
                f"myo_sim's {BASE_COUPLINGS.get(name)}; revisit anatomy_spine"
            )
        spec.delete(old)
    if fe_coupled:
        eq = spec.add_equality(
            name=name,
            type=mujoco.mjtEq.mjEQ_JOINT,
            name1=joint,
            name2=MASTER_JOINTS["FE"],
        )
        coef = joint_coef
    else:
        if spec.tendon(FE_TOTAL_TENDON) is None:
            total = spec.add_tendon(name=FE_TOTAL_TENDON)
            for j in level_joints("FE"):
                total.wrap_joint(j, 1.0)
        own = f"spine_{joint}"
        if spec.tendon(own) is None:
            spec.add_tendon(name=own).wrap_joint(joint, 1.0)
        eq = spec.add_equality(
            name=name,
            type=mujoco.mjtEq.mjEQ_TENDON,
            name1=own,
            name2=FE_TOTAL_TENDON,
        )
        coef = ratio
    data = np.zeros_like(np.asarray(eq.data, dtype=float))
    data[1] = coef
    eq.data = data
    eq.solref = solref
    eq.solimp = solimp


def _readd(spec: mujoco.MjSpec, element, body: mujoco.MjsBody) -> None:
    """Move a geom or site to *body*, which shares its old parent's frame at qpos0.

    MjSpec has no re-parenting, so the element is deleted and re-created with the
    same name; tendon paths refer to it by name.
    """
    common = {
        "name": element.name,
        "type": element.type,
        "size": list(element.size),
        "pos": list(element.pos),
        "quat": list(element.quat),
        "group": element.group,
        "rgba": list(element.rgba),
        "material": element.material,
    }
    if isinstance(element, mujoco.MjsGeom):
        extra = {
            "contype": element.contype,
            "conaffinity": element.conaffinity,
            "condim": element.condim,
            "mass": element.mass,
            "density": element.density,
        }
        spec.delete(element)
        body.add_geom(**common, **extra)
    else:
        spec.delete(element)
        body.add_site(**common)


def _add_wrap_body(spec: mujoco.MjSpec, p: SpineParams) -> None:
    lumbar5, sacrum = spec.body("lumbar5"), spec.body("sacrum")
    if lumbar5 is None or sacrum is None or lumbar5.parent.name != "sacrum":
        raise ValueError("lumbar5 is not a child of sacrum; revisit anatomy_spine")
    geom = spec.geom(WRAP_GEOM)
    if geom is None:
        raise ValueError(f"Wrap geom {WRAP_GEOM!r} not found; revisit anatomy_spine")
    body = spec.body(WRAP_BODY)
    if body is None:
        body = sacrum.add_body(
            name=WRAP_BODY,
            pos=list(lumbar5.pos),
            quat=list(lumbar5.quat),
            mass=WRAP_BODY_MASS,
            inertia=list(WRAP_BODY_INERTIA),
        )
        for name, _, axis in WRAP_JOINTS:
            kind = (
                mujoco.mjtJoint.mjJNT_HINGE
                if name.endswith("r3")
                else mujoco.mjtJoint.mjJNT_SLIDE
            )
            body.add_joint(
                name=name,
                type=kind,
                axis=list(axis),
                limited=mujoco.mjtLimited.mjLIMITED_FALSE,
                damping=[0.0, 0.0, 0.0],
                armature=0.0,
                stiffness=[0.0, 0.0, 0.0],
            )
    sidesites = {
        w.sidesite.name
        for t in spec.tendons
        for w in t.path
        if w.target is not None and w.target.name == WRAP_GEOM and w.sidesite
    }
    for site in sorted(sidesites):
        s = spec.site(site)
        if s.parent.name == "lumbar5":
            _readd(spec, s, body)
    if geom.parent.name == "lumbar5":
        _readd(spec, geom, body)
    spec.geom(WRAP_GEOM).pos = [float(c.value) for c in p.wrap_cylinder_pos]


def _add_ligaments(spec: mujoco.MjSpec, p: SpineParams) -> None:
    from myosuite.core.fullbody_v2.data.ligament_params import (  # noqa: PLC0415
        LIGAMENTS,
        add_ligament_tendons,
    )
    from myosuite.core.fullbody_v2.ligaments import (  # noqa: PLC0415
        PREFIX,
        tendon_name,
        toe_polynomial,
    )

    strands = [
        dataclasses.replace(s, slack_length=p.ligaments[s.name])
        for s in LIGAMENTS
        if s.name in p.ligaments
    ]
    missing = set(p.ligaments) - {s.name for s in strands}
    if missing:
        raise ValueError(f"spine_params.json lists unknown strands {sorted(missing)}")
    enabled = [s.name for s in LIGAMENTS if s.name in p.ligaments and s.enabled]
    if enabled:
        raise ValueError(
            f"{enabled} are enabled in ligaments.json; the spine pass owns them"
        )
    new = [s for s in strands if spec.tendon(tendon_name(s)) is None]
    add_ligament_tendons(spec, new, prefix=PREFIX)
    for s in strands:
        t = spec.tendon(tendon_name(s))
        t.stiffness = list(toe_polynomial(s))
        t.springlength = [0.0, s.slack_length.value]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Apply the spine stages *cfg* enables to *spec* in place.

    Idempotent: couplings, ranges and spring parameters are rewritten from the
    data, removed couplings stay removed, and added bodies, tendons and
    equalities are reused.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config; reads the ``spine_*`` fields, ``fix_couplings``
            and ``coupling_timeconst``.

    Returns:
        *spec*.

    Raises:
        ValueError: If the lumbar joints, couplings or wrap geometry differ from
            myo_sim's (an upstream change that needs this pass revisited).
    """
    p = load_spine_params()
    for axis in AXES:
        for j in level_joints(axis):
            _joint(spec, j)
    _joint(spec, "Abs_r3")
    template = spec.equality("Abs_r3_con")
    if template is None:
        raise ValueError("Equality 'Abs_r3_con' not found; revisit anatomy_spine")
    solimp, solref = list(template.solimp), _solref(cfg)
    fe_coupled = "FE" not in cfg.spine_compliant_axes
    if cfg.spine_reconcile_kinematics:
        _reconcile(spec, p)
        for axis in cfg.spine_compliant_axes:
            _make_compliant(spec, p, axis)
        ratio = float(p.abdomen_ratio.value)
        _follow_total_fe(spec, "Abs_r3", ratio, fe_coupled, p, solref, solimp)
    if cfg.spine_wrap_body:
        _add_wrap_body(spec, p)
        for name, key, _ in WRAP_JOINTS:
            ratio = float(p.wrap_body[key].value)
            _follow_total_fe(spec, name, ratio, fe_coupled, p, solref, solimp)
    if cfg.spine_ligaments:
        _add_ligaments(spec, p)
    return spec


def lumbar_qpos_addresses(model: mujoco.MjModel) -> Mapping[str, int]:
    """Joint name -> ``qpos`` address of every lumbar level hinge."""
    return {
        j: int(model.jnt_qposadr[model.joint(j).id])
        for a in AXES
        for j in level_joints(a)
    }
