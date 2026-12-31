# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.5: passive joint damping, armature and joint limits by segment.

myo_sim gives most joints the same ``damping``/``armature`` (legs and torso
0.5 / 0.01, shoulder 1.05 / 1e-4) whatever inertia they drive, and damps every
coordinate of a coupled joint separately. This pass sets, per hinge/slide DoF
and in this order of precedence:

1. dependent joints of a joint equality: no damping (the independent DoF
   carries the joint's viscosity; damping each coupled coordinate counts it
   several times, and on ``shoulder1_r2`` it formed the ``elv_angle`` anti-phase
   mode that made explicit damping unstable below 0.25 ms);
2. DoFs whose damping alone would limit explicit Euler below
   ``EXPLICIT_MARGIN * timestep`` (``2 / (b (M^-1)_jj)`` at ``qpos0``): the
   largest damping that meets it, ``2 / ((M^-1)_jj EXPLICIT_MARGIN dt)``;
3. joints in :data:`CITED_DAMPING`: the cited value;
4. everything else: myo_sim's value.

Armature, on every hinge/slide DoF: ``max(ARMATURE_FRACTION * I_j, a_j)``
with ``a_j`` myo_sim's armature of the DoF. ``I_j = J_j^T M J_j`` is the
inertia the DoF drives with its coupled joints moving along (``J_j`` the
coupling Jacobian; ``M`` without armature, at :data:`INERTIA_POSE`); dependent
joints use their own diagonal. The pass runs after subject scaling, so ``I_j``
is the scaled body's. The proportional term raises the armature of the heavy
proximal DoFs (hips, lumbar, shoulder); myo_sim's value stays as the floor on
the light distal ones, where it is a numerical regulariser (see
:data:`ARMATURE_FRACTION`).

Joint limits of the limited hinge DoFs that no joint equality drives:
:data:`LIMIT_SOLREF` and :data:`LIMIT_SOLIMP` instead of MuJoCo's defaults.
"""

from __future__ import annotations

from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import Cited, coupled_qpos

ARMATURE_FRACTION = 0.05
"""Armature of each DoF as a fraction of the inertia it drives.

A numerical regulariser; 5% changes a DoF's natural frequency by at most 2.5%.

It is not a floor: on the light distal DoFs it would replace myo_sim's armature
by a much smaller one, which two MuJoCo mechanisms need there:

* joint limits and contacts are mass-normalised (``solref``/``solimp`` set an
  acceleration), so the moment a limit resists per radian of overshoot is
  ``I_eff k d / (1 - d)``, about ``5e4 * I_eff`` N m/rad with MuJoCo's default
  limit parameters (``I_eff = 1 / (M^-1)_jj``). At 5% the toes (``mtp_angle``,
  ``I_eff`` 1.0e-2 -> 1.3e-4) overshoot their range by 0.15 rad per N m;
  kneeling on them pushed them 0.2 rad past it, and the plantar fascia then
  snapped them back at 40 rad/s;
* Euler integrates muscle force-velocity explicitly (only joint damping is
  implicit). The force-velocity slope damps a DoF with ``sum r^2 dF/dv``, 70
  N m s/rad on the ankle at full activation, so the explicit limit
  ``2 I_eff / B`` falls from 0.42 ms (myo_sim) to 0.13 ms and the ankle
  chatters at 55-60 rad/s under random excitation (12-24 rad/s with myo_sim's).
  Peaks returned to the pass-off level only near myo_sim's 0.01; at 1e-3, 2e-3
  and 5e-3 they were 56, 39-45 and 20-30 rad/s.

The physical counterpart of armature here, the reflected inertia of the
crossing muscles (``sum m r^2 / 3`` with ``m = rho F_max L0 / sigma``, rho 1056
kg/m^3, sigma 0.6 MPa, at ``qpos0``), is 6.6e-4 kg m^2 on the ankle and 2.4e-6
on the toes: too small for either purpose, so myo_sim's armature is kept where
it exceeds the proportional term.
"""

EXPLICIT_MARGIN = 2.0
"""A DoF's own explicit-Euler damping limit must exceed this many timesteps."""

LIMIT_SOLREF = (0.01, 1.0)
"""Joint-limit ``solref`` (time constant [s], damping ratio) of independent hinges.

MuJoCo limits are mass-normalised: at ``d = dmax`` a limit resists
``I_eff k dmax / (1 - dmax)`` per radian of overshoot, ``k = 1 / (dmax tc)^2``
(``I_eff = 1 / (M^-1)_jj``). myo_sim's defaults (0.02 s, ``dmax`` 0.95) give
``5.3e4 I_eff``: 130 N m/rad on the wrist (``flexion``, ``I_eff`` 2.5e-3 kg
m^2), which lying on the hand loads with ~50 N m through the fingertip
contacts (0.36 rad past the range on a passive drop). With these values and
:data:`LIMIT_SOLIMP` it is ``1.0e6 I_eff`` (19x). 0.01 s is twice the largest
timestep swept (5 ms), so MuJoCo's ``refsafe`` clamp never changes it.

Measured on MuJoCo Warp (1024 worlds per scenario, ``discrete`` 2 ms, Gate 3
``gate3limits``): largest range excursion 0.44 -> 0.18 rad (passive drop),
0.56 -> 0.16 (random excitation), 0.90 -> 0.36 (adversarial poses); worlds
within 0.5 rad of every range 95.7% -> 100% (adversarial); env-steps/s -2%.
The stiffer stops raise the adversarial peak speed (p99 of the per-world
peak 46 -> 57 rad/s, on the wrist and forearm); the contact poses, passive
drop and random excitation peaks stay within 1 rad/s.

Dependent joints keep theirs: the coupling sets their motion, and the lumbar
dependents' ranges are narrower than the flexion range maps them to.
"""

LIMIT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
"""Joint-limit ``solimp`` of independent hinges: MuJoCo's default with ``d0`` and
``dmax`` raised from 0.9 / 0.95 (see :data:`LIMIT_SOLREF`)."""

INERTIA_POSE: dict[str, float] = {
    "shoulder_elv_r": np.pi / 2,
    "shoulder_elv_l": np.pi / 2,
}
"""Pose (on top of ``qpos0``) at which segment inertia is evaluated.

At ``qpos0`` the arm hangs (``shoulder_elv = 0``), where ``elv_angle`` is a
gimbal-degenerate coordinate that moves only the 1e-4 kg m^2 ``humphant1``;
with the arm abducted it drives the whole arm.
"""

_CASABONA = (
    "Casabona A, Valle MS, Pisasale M, Pantò MR, Cioni M (2012) J Appl Physiol "
    "113:1747, doi:10.1152/japplphysiol.00960.2012, Results and Fig. 7A"
)
_MINETTI = (
    "Minetti AE, Moorhead AP, Pavei G (2020) Proc R Soc B 287:20201410, "
    "doi:10.1098/rspb.2020.1410, Fig. 5"
)

CITED_DAMPING: dict[str, Cited] = {
    "knee_angle": Cited(
        0.18,
        _CASABONA,
        "verified",
        "relaxed Wartenberg pendulum test, 10 healthy adults, first flexion "
        "cycles (0.18 +- 0.08 N m s/rad)",
    ),
    "hip_flexion": Cited(
        2.2,
        _MINETTI,
        "estimated",
        "passive swing of the whole lower limb about the hip, knee braced, "
        "unloaded; read from the figure (approximate); includes soft-tissue "
        "friction",
    ),
    "shoulder_elv": Cited(
        0.4,
        _MINETTI,
        "estimated",
        "passive swing of the whole upper limb about the shoulder (sagittal), "
        "unloaded; read from the figure (approximate)",
    ),
    "ankle_angle": Cited(
        0.69,
        "de Vlugt E et al. (2010) J Neuroeng Rehabil 7:35, "
        "doi:10.1186/1743-0003-7-35, Discussion",
        "verified",
        "perturbation (slow ramp-and-hold dorsiflexion) in controls at 3 deg "
        "dorsiflexion; a lumped intrinsic estimate that includes muscle "
        "visco-elasticity and any background activity, not a relaxed swing",
    ),
    "flexion": Cited(
        0.025,
        "Gielen CCAM, Houk JC (1984) J Neurophysiol 52:553, as cited by Milner TE, "
        "Cloutier C (1998) Exp Brain Res 122:309, p. 316",
        "unverified",
        "relaxed wrist flexion-extension, 0.02-0.03 N m s/rad (midpoint); read "
        "in the secondary source only",
    ),
}
"""Passive viscous damping [N m s/rad] per joint (``_r``/``_l`` stripped)."""

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)


def _base(name: str) -> str:
    return name[:-2] if name.endswith(("_r", "_l")) else name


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


def _inertia_pose(model: mujoco.MjModel) -> dict[str, float]:
    names = {model.joint(j).name for j in range(model.njnt)}
    return {k: v for k, v in INERTIA_POSE.items() if k in names}


def _mass_matrix(model: mujoco.MjModel, pose: Mapping[str, float]) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, pose)
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    return mass


def segment_inertia(model: mujoco.MjModel) -> dict[str, float]:
    """Inertia [kg m^2 or kg] each hinge/slide DoF drives, couplings included.

    Independent joints: ``J^T M J`` with ``J`` from :func:`coupling_jacobian`.
    Dependent joints: their own diagonal entry of ``M``. Both at
    :data:`INERTIA_POSE`, with ``M`` excluding armature.
    """
    pose = _inertia_pose(model)
    mass = _mass_matrix(model, pose) - np.diag(model.dof_armature)
    dep = dependent_joints(model)
    out = {}
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (_FREE, _BALL):
            continue
        if j in dep:
            d = model.jnt_dofadr[j]
            out[model.joint(j).name] = float(mass[d, d])
        else:
            jac = coupling_jacobian(model, j, pose)
            out[model.joint(j).name] = float(jac @ mass @ jac)
    return out


def _damping_matrix(model: mujoco.MjModel) -> np.ndarray:
    """Joint-space damping of joints and tendons [``nv, nv``] at the coupled ``qpos0``."""
    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, {})
    mujoco.mj_fwdPosition(model, data)
    out = np.empty((model.nv, model.nv))
    for d in range(model.nv):
        data.qvel[:] = 0.0
        data.qvel[d] = 1.0
        mujoco.mj_fwdVelocity(model, data)
        out[:, d] = -data.qfrc_damper
    return 0.5 * (out + out.T)


def explicit_damping_step_limit(model: mujoco.MjModel) -> tuple[float, str]:
    """Largest stable explicit-Euler timestep [s] for the passive damping, and its mode.

    Explicit damping is stable while ``dt * lambda_max < 2``, with
    ``lambda_max`` the largest generalized eigenvalue of ``(B, M)`` (``B`` the
    joint and tendon damping, ``M`` the inertia, both at the coupled ``qpos0``,
    with armature). The mode string names the two DoFs with the largest share of
    that eigenvector.
    """
    from scipy.linalg import eigh  # noqa: PLC0415

    vals, vecs = eigh(_damping_matrix(model), _mass_matrix(model, {}))
    k = int(np.argmax(vals))
    names = []
    for d in np.argsort(-np.abs(vecs[:, k]))[:2]:
        sign = "+" if vecs[d, k] > 0 else "-"
        names.append(f"{model.joint(int(model.dof_jntid[d])).name}{sign}")
    limit = float(2.0 / vals[k]) if vals[k] > 0 else float("inf")
    return limit, " ".join(names)


def passive_parameters(
    model: mujoco.MjModel, base_armature: Mapping[str, float]
) -> dict[str, tuple[float, float, str]]:
    """``{joint: (damping, armature, rule)}`` for *model*.

    Args:
        model: Model with zero armature (as :func:`apply` compiles it) and
            myo_sim's damping.
        base_armature: myo_sim's armature of every hinge/slide joint, by name.

    Returns:
        ``rule`` is ``"dependent"``, ``"explicit"``, ``"cited"`` or ``"base"``
        (see the module docstring).
    """
    if np.any(model.dof_armature):
        raise ValueError("passive_parameters needs a model with zero armature")
    inertia = segment_inertia(model)
    dep = {model.joint(j).name for j in dependent_joints(model)}
    armature = {
        n: max(ARMATURE_FRACTION * i, base_armature[n]) for n, i in inertia.items()
    }
    # Each DoF's own explicit limit, with the new armature and dependents undamped.
    for name, a in armature.items():
        model.dof_armature[model.joint(name).dofadr[0]] = a
    inv_diag = np.diag(np.linalg.inv(_mass_matrix(model, {})))
    model.dof_armature[:] = 0.0
    out = {}
    for name, i in inertia.items():
        dof = model.joint(name).dofadr[0]
        b0 = float(model.dof_damping[dof])
        if name in dep:
            out[name] = (0.0, armature[name], "dependent")
        elif b0 > (
            b_max := 2.0 / (inv_diag[dof] * EXPLICIT_MARGIN * model.opt.timestep)
        ):
            out[name] = (b_max, armature[name], "explicit")
        elif _base(name) in CITED_DAMPING:
            out[name] = (CITED_DAMPING[_base(name)].value, armature[name], "cited")
        else:
            out[name] = (b0, armature[name], "base")
    return out


def limit_joints(model: mujoco.MjModel) -> list[str]:
    """Limited hinge joints that no joint equality drives (they take :data:`LIMIT_SOLREF`)."""
    dep = dependent_joints(model)
    return [
        model.joint(j).name
        for j in range(model.njnt)
        if model.jnt_limited[j] and int(model.jnt_type[j]) == _HINGE and j not in dep
    ]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set every hinge/slide joint's damping and armature and the limits in place.

    Idempotent only relative to myo_sim's damping: the rules read the
    damping the spec has, so run it once per build (the builder does).

    Args:
        spec: Uncompiled full-body spec, after subject scaling.
        cfg: Builder config (its ``sim_dt`` sets the explicit-stability check).

    Returns:
        *spec*.
    """
    base = {j.name: float(j.armature) for j in spec.joints}
    probe = spec.copy()
    for joint in probe.joints:
        joint.armature = 0.0
    probe.option.timestep = float(cfg.sim_dt)
    model = probe.compile()
    for name, (damping, armature, _) in passive_parameters(model, base).items():
        joint = spec.joint(name)
        joint.damping = np.r_[damping, np.zeros(len(joint.damping) - 1)]
        joint.armature = armature
    for name in limit_joints(model):
        joint = spec.joint(name)
        joint.solref_limit = LIMIT_SOLREF
        joint.solimp_limit = LIMIT_SOLIMP
    return spec
