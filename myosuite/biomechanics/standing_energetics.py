# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle metabolic power of a body standing quietly, by static optimisation.

Net metabolic power of walking is measured as walking minus quiet standing. The model's
standing value is the muscle power of the same body holding an upright posture against
gravity:

- posture: ``qpos0`` (couplings projected) with both ankles at one angle, by default
  the neutral 0 deg (:data:`ANKLE_ANGLES_DEG`); with several angles the cheapest
  posture is kept. Over -10 to +8 deg the cost falls monotonically towards
  plantarflexion (about 25 % from +8 to -10 deg), so a scan has no interior optimum and
  is reported as the posture sensitivity instead;
- unknowns: muscle activations ``a`` in ``[0, 1]``; the reactions of the body's
  equality constraints (free sign) and of its active contacts and joint or tendon limits
  (non-negative); and vertical ground forces (``f_z >= 0``) under the heel (``calcn``
  origin) and forefoot (``toes`` origin) of each foot. Horizontal ground forces are left
  out: they are near zero in quiet standing, and between points at different heights
  they would let the ground supply ankle moments as a shear couple;
- equilibrium: ``qfrc_bias = qfrc_passive - moment^T T(a) + J_c^T lambda + J_f^T f``
  with ``qvel = 0``, ``T(a)`` each muscle's isometric tendon tension
  (:func:`~myosuite.physics.elastic_muscle.isometric_state` for elastic muscles, MuJoCo's
  curves for native ones), linear in ``a`` and re-linearised at the solution;
- objective: ``sum_m mass_m a_m``, muscle mass times activation (a linear program,
  solved globally). The energy model's own ``A^0.6`` activation heat is concave, and the
  classical ``sum a^2`` spreads small activations over every muscle, which that heat
  prices highest; the linear cost is the closest convex stand-in.

The power is then :func:`~myosuite.biomechanics.metabolics.umberger2010` (and
:func:`~myosuite.biomechanics.metabolics.bhargava2004`) of the isometric state at the
solution, excitation equal to activation, summed over muscles and divided by body mass,
with the masses of the given :class:`~myosuite.biomechanics.metabolics.EnergyModelCfg`.
Dof friction loss is not used to hold the posture.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import metabolics as mb

FOOT_POINTS = (("calcn", "heel"), ("toes", "forefoot"))
"""Bodies (``_r`` / ``_l``) whose origins carry the ground forces, and their labels."""

ANKLE_ANGLES_DEG = (0.0,)
"""Ankle angles tried for the standing posture [deg, dorsiflexion positive]."""

_SIGNED = (int(mujoco.mjtConstraint.mjCNSTR_EQUALITY),)
_SKIPPED = (
    int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF),
    int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON),
)


def _muscle_tension(
    model: mujoco.MjModel, d: mujoco.MjData, index: Any, act: np.ndarray
) -> tuple[np.ndarray, mb.MuscleState]:
    """Isometric tendon tension [N] of the index's muscles at activations *act*, and state."""
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415
    from myosuite.terms.metabolic_effort import _native  # noqa: PLC0415

    ids = np.asarray(index.actuator_ids)
    lmt = d.actuator_length[ids]
    n = len(ids)
    out = {k: np.zeros(n) for k in ("fl", "lm", "fa", "fp", "t")}
    nat = np.asarray(index.native)
    if len(nat):
        lm, _, fa, fp, fl = _native(
            np, index.nat, lmt[nat], np.zeros(len(nat)), act[nat]
        )
        out["lm"][nat], out["fa"][nat], out["fp"][nat], out["fl"][nat] = lm, fa, fp, fl
        out["t"][nat] = fa + fp
    el = np.asarray(index.elastic)
    if len(el):
        p = em.ElasticMuscleParams.from_model(model, ids[el])
        iso = em.isometric_state(p, lmt[el], act[el])
        fl = em.active_force_length(iso.fiber_length, p)
        out["lm"][el] = iso.fiber_length * p.l_opt
        out["fl"][el] = fl
        out["fa"][el] = p.f_max * act[el] * fl
        out["fp"][el] = iso.passive_tension
        out["t"][el] = iso.tension
    state = mb.MuscleState(
        excitation=act.copy(), activation=act.copy(), fiber_length=out["lm"],
        fiber_velocity=np.zeros(n), active_fiber_force=out["fa"],
        passive_fiber_force=out["fp"], active_force_length=out["fl"],
    )  # fmt: skip
    return out["t"], state


def standing_posture(model: mujoco.MjModel, ankle_deg: float = 0.0) -> np.ndarray:
    """``qpos0`` with both ankles at *ankle_deg*, the joint couplings projected and the
    root raised 1 m (no ground contact; the ground forces are unknowns)."""
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    q = model.qpos0.copy()
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            q[model.jnt_qposadr[j] + 2] += 1.0
    for side in "rl":
        q[model.jnt_qposadr[model.joint(f"ankle_angle_{side}").id]] = np.radians(
            ankle_deg
        )
    project_joint_couplings(JointCouplings.from_model(model), q)
    return q


def _solve(model: mujoco.MjModel, index: Any, qpos: np.ndarray,
           relinearisations: int) -> dict[str, Any]:  # fmt: skip
    """Linear-program static optimisation at one posture."""
    from scipy.optimize import linprog  # noqa: PLC0415

    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    jac = model.opt.jacobian
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    try:
        with em.install_cpu_callbacks():
            d = mujoco.MjData(model)
            d.qpos[:] = qpos
            mujoco.mj_forward(model, d)
            em.initialize_fiber_lengths(model, d)
            mujoco.mj_forward(model, d)
    finally:
        model.opt.jacobian = jac
    ids = np.asarray(index.actuator_ids)
    nv, M = model.nv, len(ids)
    weight = mujoco.mj_getTotalmass(model) * float(np.linalg.norm(model.opt.gravity))
    moment = np.zeros((model.nu, nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz,
                            d.moment_rowadr, d.moment_colind)  # fmt: skip
    R = -moment[ids].T  # generalized force per unit tension
    rhs = d.qfrc_bias - d.qfrc_passive
    efc_type = np.asarray(d.efc_type[: d.nefc])
    keep = ~np.isin(efc_type, _SKIPPED)
    Jc = np.asarray(d.efc_J[: d.nefc * nv]).reshape(d.nefc, nv)[keep]
    signed = np.isin(efc_type[keep], _SIGNED)
    cols, labels = [], []
    for side in "rl":
        for body, label in FOOT_POINTS:
            jp = np.zeros((3, nv))
            mujoco.mj_jacBody(model, d, jp, None, model.body(f"{body}_{side}").id)
            cols.append(jp[2:].T)
            labels.append(f"{label}_{side}")
    Jf = np.concatenate(cols, 1) * weight  # forces in body weights
    n_c, n_f = Jc.shape[0], Jf.shape[1]
    Jc = Jc * weight
    n_a = M
    n = n_a + n_c + n_f
    bounds = ([(0.0, 1.0)] * n_a + [(None if s else 0.0, None) for s in signed]
              + [(0.0, None)] * n_f)  # fmt: skip
    cost = np.zeros(n)
    cost[:n_a] = np.asarray(index.params.mass)
    act = np.full(M, 0.05)
    res = None
    t_0, _ = _muscle_tension(model, d, index, np.zeros(M))
    for _ in range(relinearisations):
        a_lin = np.maximum(act, 0.02)  # secant through a = 0
        t_a, _ = _muscle_tension(model, d, index, a_lin)
        gain = np.maximum((t_a - t_0) / a_lin, 0.0)
        A = np.concatenate([R * gain, Jc.T, Jf], 1)
        res = linprog(cost, A_eq=A, b_eq=rhs - R @ t_0, bounds=bounds, method="highs")
        if res.status != 0:
            return {"success": False, "message": str(res.message)}
        act = np.clip(res.x[:n_a], 0.0, 1.0)
    t_fin, state = _muscle_tension(model, d, index, act)
    lam = res.x[n_a:]
    resid = rhs - R @ t_fin - np.concatenate([Jc.T, Jf], 1) @ lam
    f = res.x[n_a + n_c :]
    return {
        "success": True, "message": str(res.message), "state": state, "act": act,
        "residual_n": float(np.abs(resid).max()),
        "ground_force_bw": {lb: float(f[k]) for k, lb in enumerate(labels)},
    }  # fmt: skip


def standing_muscle_power(
    model: mujoco.MjModel,
    energy: mb.EnergyModelCfg | None = None,
    *,
    ankle_angles_deg: tuple[float, ...] = ANKLE_ANGLES_DEG,
    relinearisations: int = 6,
) -> dict[str, Any]:
    """Muscle metabolic power [W/kg] of *model* standing quietly (module docstring).

    Args:
        model: Compiled body.
        energy: Energy-model options (muscle masses: the cost weights and the power).
        ankle_angles_deg: Ankle angles scanned for the posture.
        relinearisations: Tension linearisations (the first at ``a = 0.05``).

    Returns:
        ``umberger2010`` / ``bhargava2004`` W/kg at the cheapest posture (Umberger),
        ``ankle_deg`` of that posture, ``by_ankle_deg`` (Umberger W/kg of every feasible
        posture), ``floor_w_per_kg`` (the heat-rate floor alone), ``muscle_mass_kg``,
        ``residual_n`` (max equilibrium residual over the dofs, N or N m),
        ``mean_activation``, ``max_activation``, ``top_muscles`` (the ten most active)
        and ``ground_force_bw`` (vertical) per foot point.

    Raises:
        RuntimeError: If no scanned posture can be held.
    """
    from myosuite.terms.metabolic_effort import MetabolicIndex  # noqa: PLC0415

    index = MetabolicIndex.from_model(model, energy=energy)
    body_mass = mujoco.mj_getTotalmass(model)
    best, by_angle = None, {}
    for ang in ankle_angles_deg:
        sol = _solve(model, index, standing_posture(model, ang), relinearisations)
        if not sol["success"]:
            continue
        sol["umberger2010"] = float(
            mb.umberger2010(sol["state"], index.params).total_w.sum() / body_mass
        )
        sol["ankle_deg"] = ang
        by_angle[ang] = sol["umberger2010"]
        if best is None or sol["umberger2010"] < best["umberger2010"]:
            best = sol
    if best is None:
        raise RuntimeError("no scanned standing posture can be held")
    act = best["act"]
    names = [model.actuator(int(i)).name for i in index.actuator_ids]
    top = np.argsort(-act)[:10]
    return {
        "umberger2010": best["umberger2010"],
        "bhargava2004": float(
            mb.bhargava2004(best["state"], index.params).total_w.sum() / body_mass
        ),
        "ankle_deg": best["ankle_deg"], "by_ankle_deg": by_angle,
        "floor_w_per_kg": float(
            np.sum(index.params.mass) * mb.MIN_HEAT_RATE_W_PER_KG / body_mass
        ),
        "muscle_mass_kg": float(np.sum(index.params.mass)),
        "residual_n": best["residual_n"], "mean_activation": float(act.mean()),
        "max_activation": float(act.max()),
        "top_muscles": {names[i]: float(act[i]) for i in top},
        "ground_force_bw": best["ground_force_bw"],
    }  # fmt: skip


__all__ = [
    "ANKLE_ANGLES_DEG",
    "FOOT_POINTS",
    "standing_muscle_power",
    "standing_posture",
]
