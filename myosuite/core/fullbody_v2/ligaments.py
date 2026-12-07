# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.5: pull-only ligaments and segment-scaled passive joint parameters.

Ligaments. Every strand of :mod:`~myosuite.core.fullbody_v2.data.ligament_params`
whose ``enabled`` flag is set becomes a pull-only spatial tendon with
``springlength = (0, L_slack)``: zero force below slack length, a restoring
force above it. Each strand's ``disposition`` in ``ligaments.json`` records why
it is on or off. Strands with a Blankevoort & Huiskes (1991) toe region (the
knee) use MuJoCo's polynomial tendon stiffness, ``F = a x + b x^2 + c x^3`` with
``x = L - L_slack``, fitted with non-negative coefficients to the toe-plus-linear
curve over ``0 <= strain <= 2 e_t`` (:func:`toe_polynomial`); both CPU MuJoCo
and MuJoCo Warp 4.1 evaluate ``tendon_stiffnesspoly``. The other strands are
linear above slack length. Joint ranges and limit ``solref``/``solimp`` are left
as myo_sim has them: every enabled strand engages inside the range, so the bony
limit still acts only beyond it.

Passive joint parameters (``cfg.segment_passive_params``). myo_sim gives most
joints the same ``damping``/``armature`` (legs and torso 0.5 / 0.01, shoulder
1.05 / 1e-4) whatever inertia they drive, so passive time constants ``I / B``
range from 1e-4 s (``elv_angle``) to 25 s (lumbar flexion), and every
coordinate of a coupled joint is damped separately. Here each independent DoF
``j`` (a hinge or slide that is not the dependent joint of a joint equality)
gets

- damping ``I_j / DAMPING_TIME_CONSTANT``, and
- armature ``max(ARMATURE_FRACTION * I_j, ARMATURE_FLOOR)``,

where ``I_j = J_j^T M J_j`` (``M`` without armature, at :data:`INERTIA_POSE`)
is the inertia the DoF drives with its coupled joints moving along (``J_j`` the
coupling Jacobian).
The dependent joints of the couplings get no damping (the independent DoF
carries the joint's viscosity; damping each coordinate of a coupled joint
counts it several times and is what destabilised the ``elv_angle`` /
``shoulder1_r2`` anti-phase mode) and the same armature rule on their own body
inertia. The free root joint is left alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import mujoco
import numpy as np
from scipy.optimize import nnls

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import (
    LIGAMENTS,
    LigamentStrand,
    add_ligament_tendons,
    coupled_qpos,
)

PREFIX = "lig_"
"""Name prefix of the tendons and sites this pass adds."""

DAMPING_TIME_CONSTANT = 1.5
"""Passive viscous time constant ``I / B`` [s] of every independent DoF.

Geometric mean of ``I / B`` over the relaxed swing/pendulum measurements, with
``I`` this model's segment inertia: knee B = 0.18 N m s/rad (Casabona et al.
2012, J Appl Physiol 113:1747; tau = 2.4 s), whole leg about the hip B ~ 2.2 and
whole arm about the shoulder B ~ 0.4 (Minetti et al. 2020, Proc R Soc B
287:20201410, Fig. 5, read from the figure; tau = 1.2 and 1.1 s). Small-amplitude
perturbation studies give much shorter time constants at distal joints (ankle
B = 0.69 with I = 0.010, de Vlugt et al. 2010, J Neuroeng Rehabil 7:35; tau =
0.015 s), so distal damping here is a lower bound.
"""

ARMATURE_FRACTION = 0.05
"""Armature of each DoF as a fraction of the inertia it drives.

A numerical regulariser with no anatomical counterpart; 5% changes a DoF's
natural frequency by at most 2.5%.
"""

ARMATURE_FLOOR = 1e-4
"""Smallest armature [kg m^2, or kg on slides]: myo_sim's arm armature and myoarm's
``boundinertia``.

Without a floor the patella (``knee_angle_beta_rotation1``, 2.7e-5 kg m^2) and toes
(``mtp_angle``, 2.8e-5 kg m^2), which myo_sim regularises with armature 0.01,
break their couplings under random muscle excitation with ``implicitfast`` at
2 ms (patella equality residual 4-7 rad); with this floor the largest residual
(0.08 rad over 5 s) is below the unmodified model's (0.24 rad).
"""

INERTIA_POSE: dict[str, float] = {
    "shoulder_elv_r": np.pi / 2,
    "shoulder_elv_l": np.pi / 2,
}
"""Pose (on top of ``qpos0``) at which segment inertia is evaluated.

At ``qpos0`` the arm hangs (``shoulder_elv = 0``), where ``elv_angle`` is a
gimbal-degenerate coordinate that moves only the 1e-4 kg m^2 ``humphant1``;
with the arm abducted it drives the whole arm.
"""

TOE_FIT_POINTS = 200
"""Strain samples of the toe-region polynomial fit."""

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)


def enabled_strands(
    strands: Iterable[LigamentStrand] = LIGAMENTS,
) -> tuple[LigamentStrand, ...]:
    """The strands whose ``enabled`` flag is set, in data order."""
    return tuple(s for s in strands if s.enabled)


def tendon_name(strand: LigamentStrand) -> str:
    """Name of the model tendon that carries *strand*."""
    return strand.tendon or PREFIX + strand.name


def blankevoort_force(
    strain: np.ndarray, stiffness_per_strain: float, transition: float
) -> np.ndarray:
    """Blankevoort & Huiskes (1991) ligament force [N].

    ``k e^2 / (2 e_t)`` for ``0 <= e <= e_t``, ``k (e - e_t / 2)`` above and 0
    below zero strain.

    Args:
        strain: Strain relative to slack length.
        stiffness_per_strain: Linear-region stiffness ``k`` [N per unit strain].
        transition: Transition strain ``e_t``.
    """
    e = np.maximum(np.asarray(strain, dtype=float), 0.0)
    toe = 0.5 * stiffness_per_strain * e**2 / transition
    lin = stiffness_per_strain * (e - 0.5 * transition)
    return np.where(e <= transition, toe, lin)


def toe_polynomial(strand: LigamentStrand) -> tuple[float, float, float]:
    """Coefficients ``(a, b, c)`` of ``F = a x + b x^2 + c x^3``, ``x = L - L_slack``.

    Linear strands return ``(k, 0, 0)``. Strands with a toe region are fitted by
    non-negative least squares to :func:`blankevoort_force` over
    ``0 <= strain <= 2 e_t``, weighted by ``1 / (F + 0.1 F(e_t))`` so the small
    toe-region forces are fitted in relative terms; non-negative coefficients
    keep the force monotonic and the potential convex (MuJoCo's
    sign-preservation condition).
    """
    if strand.toe is None:
        return float(strand.stiffness.value), 0.0, 0.0
    slack = strand.slack_length.value
    k_strain = strand.stiffness.value * slack
    e_t = strand.toe.value
    x = np.linspace(0.0, 2.0 * e_t * slack, TOE_FIT_POINTS)
    force = blankevoort_force(x / slack, k_strain, e_t)
    w = 1.0 / (force + 0.1 * blankevoort_force(np.array(e_t), k_strain, e_t))
    coef, _ = nnls(np.stack([x, x**2, x**3], axis=1) * w[:, None], force * w)
    return float(coef[0]), float(coef[1]), float(coef[2])


def _check_strand_targets(
    spec: mujoco.MjSpec, strands: Iterable[LigamentStrand]
) -> None:
    for s in strands:
        for a in s.attachments:
            if spec.body(a.body) is None:
                raise ValueError(f"{s.name}: body {a.body!r} not found in the spec")
        if s.tendon and spec.tendon(s.tendon) is None:
            raise ValueError(f"{s.name}: tendon {s.tendon!r} not found in the spec")


def _add_ligaments(spec: mujoco.MjSpec) -> None:
    strands = enabled_strands()
    _check_strand_targets(spec, strands)
    new = [s for s in strands if s.tendon or spec.tendon(tendon_name(s)) is None]
    add_ligament_tendons(spec, new, prefix=PREFIX)
    for s in strands:
        t = spec.tendon(tendon_name(s))
        t.stiffness = list(toe_polynomial(s))
        t.springlength = [0.0, s.slack_length.value]


# ------------------------------------------------------------ passive parameters


def dependent_joints(model: mujoco.MjModel) -> frozenset[int]:
    """Joints driven by an active joint equality (``eq_obj1id`` of ``mjEQ_JOINT``)."""
    return frozenset(
        int(model.eq_obj1id[e])
        for e in range(model.neq)
        if int(model.eq_type[e]) == _EQ_JOINT and model.eq_active0[e]
    )


def coupling_jacobian(
    model: mujoco.MjModel,
    joint: int,
    pose: Mapping[str, float] | None = None,
    h: float = 1e-6,
) -> np.ndarray:
    """``dq/dq_joint`` [``nv``] with every joint equality satisfied.

    Central difference of :func:`coupled_qpos` about *pose* (``qpos0`` if None);
    only hinge and slide joints are coupled in myo_sim, so qpos and dof
    coordinates coincide for every nonzero entry.
    """
    pose = dict(pose or {})
    name = model.joint(joint).name
    q0 = coupled_qpos(model, pose)[model.jnt_qposadr[joint]]
    hi = coupled_qpos(model, {**pose, name: q0 + h})
    lo = coupled_qpos(model, {**pose, name: q0 - h})
    dq = (hi - lo) / (2 * h)
    out = np.zeros(model.nv)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (_FREE, _BALL):
            continue
        out[model.jnt_dofadr[j]] = dq[model.jnt_qposadr[j]]
    return out


def body_mass_matrix(model: mujoco.MjModel) -> np.ndarray:
    """Joint-space inertia at :data:`INERTIA_POSE` without armature [``nv x nv``]."""
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, _inertia_pose(model))
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    return mass - np.diag(model.dof_armature)


def segment_inertia(model: mujoco.MjModel) -> dict[str, float]:
    """Inertia [kg m^2 or kg] each hinge/slide DoF drives, couplings included.

    Independent joints: ``J^T M J`` with ``J`` from :func:`coupling_jacobian`.
    Dependent joints: their own diagonal entry of ``M``. Both at
    :data:`INERTIA_POSE`. ``M`` excludes armature.
    """
    mass = body_mass_matrix(model)
    out = {}
    dep = dependent_joints(model)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (_FREE, _BALL):
            continue
        if j in dep:
            d = model.jnt_dofadr[j]
            out[model.joint(j).name] = float(mass[d, d])
        else:
            jac = coupling_jacobian(model, j, _inertia_pose(model))
            out[model.joint(j).name] = float(jac @ mass @ jac)
    return out


def passive_parameters(model: mujoco.MjModel) -> dict[str, tuple[float, float]]:
    """``{joint: (damping, armature)}`` of the segment-scaled scheme for *model*."""
    inertia = segment_inertia(model)
    dep = {model.joint(j).name for j in dependent_joints(model)}
    return {
        name: (
            0.0 if name in dep else inertia_j / DAMPING_TIME_CONSTANT,
            max(ARMATURE_FRACTION * inertia_j, ARMATURE_FLOOR),
        )
        for name, inertia_j in inertia.items()
    }


def _inertia_pose(model: mujoco.MjModel) -> dict[str, float]:
    names = {model.joint(j).name for j in range(model.njnt)}
    return {k: v for k, v in INERTIA_POSE.items() if k in names}


def _set_passive_parameters(spec: mujoco.MjSpec) -> None:
    probe = spec.copy()
    for joint in probe.joints:
        joint.armature = 0.0
    params = passive_parameters(probe.compile())
    for name, (damping, armature) in params.items():
        joint = spec.joint(name)
        joint.damping = np.r_[damping, np.zeros(len(joint.damping) - 1)]
        joint.armature = armature


def explicit_damping_step_limit(model: mujoco.MjModel) -> tuple[float, str]:
    """Largest stable explicit-Euler timestep [s] for the joint damping, and its mode.

    Explicit damping is stable while ``dt * lambda_max < 2``, with
    ``lambda_max`` the largest generalized eigenvalue of ``(B, M)`` (``B`` the
    diagonal dof damping, ``M`` the inertia at ``qpos0`` with armature). The
    mode string names the two DoFs with the largest share of that eigenvector.
    """
    from scipy.linalg import eigh  # noqa: PLC0415

    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, {})
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    vals, vecs = eigh(np.diag(model.dof_damping), mass)
    k = int(np.argmax(vals))
    top = np.argsort(-np.abs(vecs[:, k]))[:2]
    names = []
    for d in top:
        j = int(model.dof_jntid[d])
        names.append(f"{model.joint(j).name}{'+' if vecs[d, k] > 0 else '-'}")
    return float(2.0 / vals[k]) if vals[k] > 0 else float("inf"), " ".join(names)


# -------------------------------------------------------------------- analysis


def passive_moment(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint: str,
    pose: Mapping[str, float],
) -> dict[str, float]:
    """Static passive generalized force about *joint* at the coupled *pose* [N m].

    Projects onto the coupled DoF, ``J^T f``, each source: muscle passive force
    (``act = ctrl = 0``), ligament tendons (``lig_*`` and the shoulder
    ligaments), other spring forces, and joint-limit constraint forces from
    inverse dynamics at ``qvel = qacc = 0`` with gravity and contacts disabled.

    Args:
        model: Compiled model.
        data: Scratch data.
        joint: Independent joint.
        pose: Joint values; others at ``qpos0``.

    Returns:
        ``{"muscle", "ligament", "spring", "limit", "total"}``.
    """
    jid = model.joint(joint).id
    jac = coupling_jacobian(model, jid, pose)
    q = coupled_qpos(model, pose)
    saved = model.opt.disableflags
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_GRAVITY) | int(
        mujoco.mjtDisableBit.mjDSBL_CONTACT
    )
    try:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        muscle = float(jac @ data.qfrc_actuator)
        lig = np.zeros(model.nv)
        for t in _ligament_tendon_ids(model):
            x = data.ten_length[t] - model.tendon_lengthspring[t, 1]
            if x > 0:
                coef = np.r_[model.tendon_stiffness[t], model.tendon_stiffnesspoly[t]]
                force = float(coef @ (x ** np.arange(1, 4)))
                adr, nnz = model.ten_J_rowadr[t], model.ten_J_rownnz[t]
                cols = model.ten_J_colind[adr : adr + nnz]
                lig[cols] -= force * data.ten_J[adr : adr + nnz]
        ligament = float(jac @ lig)
        spring = float(jac @ data.qfrc_spring) - ligament
        data.qacc[:] = 0.0
        mujoco.mj_inverse(model, data)
        limit = float(jac @ (-data.qfrc_inverse - data.qfrc_passive))
    finally:
        model.opt.disableflags = saved
    return {
        "muscle": muscle,
        "ligament": ligament,
        "spring": spring,
        "limit": limit,
        "total": muscle + ligament + spring + limit,
    }


def _ligament_tendon_ids(model: mujoco.MjModel) -> list[int]:
    names = {tendon_name(s) for s in LIGAMENTS}
    return [t for t in range(model.ntendon) if model.tendon(t).name in names]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the enabled ligaments and, if configured, set passive joint parameters.

    Idempotent: existing ``lig_*`` tendons are reused, stiffness and slack
    lengths are rewritten from the data, and the passive parameters are
    computed from the armature-free inertia.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config; ``segment_passive_params`` switches the joint
            damping/armature scheme.

    Returns:
        *spec*.

    Raises:
        ValueError: If a strand's bodies or myo_sim tendon are missing.
    """
    _add_ligaments(spec)
    if cfg.segment_passive_params:
        _set_passive_parameters(spec)
    return spec
