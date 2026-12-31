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
- a foot with the midfoot joint (``enable_midfoot``) also stands on its toe pads, and
  its forefoot point acts on the forefoot; the midfoot angle is an unknown, the
  equilibrium of the arch's passive elements under the load (:func:`compliant_joints`).
  With the rigid foot's two points the loaded arch could only be held by muscles;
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

import dataclasses
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import metabolics as mb

FOOT_POINTS = (("calcn", "heel"), ("toes", "forefoot"))
"""Bodies (``_r`` / ``_l``) whose origins carry the ground forces of a rigid foot, and
their labels."""
MIDFOOT_POINTS = ("heel", "forefoot", "toes")
"""Ground points of a foot with the midfoot joint (:func:`_ground_points`)."""
MIDFOOT_JOINT = "midfoot_angle"
"""Stem of the midfoot joints (``anatomy_midfoot_neck.MIDFOOT_JOINT``)."""
COMPLIANT_ROUNDS = 20
COMPLIANT_TOL = 1e-5
"""Most re-linearisations, and the largest compliant-joint step [rad] that ends them."""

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
    from myosuite.terms.metabolic_effort import muscle_state  # noqa: PLC0415

    ids = np.asarray(index.actuator_ids)
    lmt = d.actuator_length[ids]
    n = len(ids)
    el = np.asarray(index.elastic)
    fib = np.zeros(0)
    if len(el):
        p = em.ElasticMuscleParams.from_model(model, ids[el])
        iso = em.isometric_state(p, lmt[el], act[el])
        fib = iso.fiber_length[~p.rigid]
    state = muscle_state(np, index, lmt, np.zeros(n), act, act, fib)
    state = mb.MuscleState(**{**vars(state), "fiber_velocity": np.zeros(n)})
    tension = np.asarray(state.active_fiber_force) + np.asarray(
        state.passive_fiber_force
    )
    if len(el):
        tension[el] = iso.tension
    return tension, state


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


def _forward(model: mujoco.MjModel, qpos: np.ndarray) -> mujoco.MjData:
    """Data at *qpos* (dense Jacobians, elastic fibres at their isometric length)."""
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
    return d


def _has_midfoot(model: mujoco.MjModel) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "midfoot_angle_r") >= 0


def compliant_joints(model: mujoco.MjModel) -> list[int]:
    """Joints whose angle the solve leaves to their passive equilibrium: the midfoot
    joints (``midfoot_angle_<side>``) where the model has them, else none."""
    if not _has_midfoot(model):
        return []
    return [model.joint(f"{MIDFOOT_JOINT}_{s}").id for s in "rl"]


def _toe_pad(model: mujoco.MjModel, d: mujoco.MjData, side: str) -> np.ndarray:
    """Lowest point of the most distal colliding toe geom (the toe pads)."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    b = model.body(f"toes_{side}").id
    geoms = [g for g in np.flatnonzero(model.geom_bodyid == b)
             if model.geom_contype[g] or model.geom_conaffinity[g]]  # fmt: skip
    g = max(geoms, key=lambda k: float(model.geom_pos[k][0]))
    return d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ tc.lowest_point(model, d, g)


def _ground_points(
    model: mujoco.MjModel, d: mujoco.MjData
) -> list[tuple[str, int, np.ndarray]]:
    """``(label, body, world point)`` of each vertical ground force.

    Rigid foot: the :data:`FOOT_POINTS` body origins. Midfoot body
    (:data:`MIDFOOT_POINTS`): the heel (``calcn`` origin), the metatarsal heads (the
    MTP axis point at the ``toes`` origin, on the forefoot) and the toe pads, so that
    the loaded forefoot bends the arch and the toes press on the floor."""
    out = []
    for side in "rl":
        if not _has_midfoot(model):
            for body, label in FOOT_POINTS:
                b = model.body(f"{body}_{side}").id
                out.append((f"{label}_{side}", b, d.xpos[b].copy()))
            continue
        toes = model.body(f"toes_{side}").id
        heel = model.body(f"calcn_{side}").id
        points = {"heel": (heel, d.xpos[heel].copy()),
                  "forefoot": (model.body(f"forefoot_{side}").id, d.xpos[toes].copy()),
                  "toes": (toes, _toe_pad(model, d, side))}  # fmt: skip
        for label in MIDFOOT_POINTS:
            b, x = points[label]
            out.append((f"{label}_{side}", b, x))
    return out


def _linear_system(
    model: mujoco.MjModel, index: Any, qpos: np.ndarray
) -> dict[str, Any]:
    """Equilibrium terms at *qpos*: ``b = qfrc_bias - qfrc_passive - R t_0`` with the
    muscle map ``R``, zero-activation tension ``t_0``, constraint and ground-force
    Jacobians (forces in body weights)."""
    d = _forward(model, qpos)
    ids = np.asarray(index.actuator_ids)
    nv = model.nv
    weight = mujoco.mj_getTotalmass(model) * float(np.linalg.norm(model.opt.gravity))
    moment = np.zeros((model.nu, nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz,
                            d.moment_rowadr, d.moment_colind)  # fmt: skip
    R = -moment[ids].T  # generalized force per unit tension
    efc_type = np.asarray(d.efc_type[: d.nefc])
    keep = ~np.isin(efc_type, _SKIPPED)
    Jc = np.asarray(d.efc_J[: d.nefc * nv]).reshape(d.nefc, nv)[keep] * weight
    signed = np.isin(efc_type[keep], _SIGNED)
    cols, labels = [], []
    for label, body, point in _ground_points(model, d):
        jp = np.zeros((3, nv))
        mujoco.mj_jac(model, d, jp, None, point, body)
        cols.append(jp[2:].T)
        labels.append(label)
    t_0, _ = _muscle_tension(model, d, index, np.zeros(len(ids)))
    rhs = d.qfrc_bias - d.qfrc_passive
    return {"d": d, "R": R, "Jc": Jc, "signed": signed, "Jf": np.concatenate(cols, 1) * weight,
            "labels": labels, "t_0": t_0, "rhs": rhs, "b": rhs - R @ t_0}  # fmt: skip


def _passive_slope(
    model: mujoco.MjModel, index: Any, qpos: np.ndarray, joints: list[int],
    step: float = 1e-4,
) -> np.ndarray:  # fmt: skip
    """``(nv, len(joints))`` central difference of ``b`` over each joint's angle."""
    cols = []
    for j in joints:
        adr = model.jnt_qposadr[j]
        q_hi, q_lo = qpos.copy(), qpos.copy()
        q_hi[adr] += step
        q_lo[adr] -= step
        b_hi = _linear_system(model, index, q_hi)["b"]
        b_lo = _linear_system(model, index, q_lo)["b"]
        cols.append((b_hi - b_lo) / (2 * step))
    return np.stack(cols, 1) if cols else np.zeros((model.nv, 0))


def _solve(model: mujoco.MjModel, index: Any, qpos: np.ndarray,
           relinearisations: int) -> dict[str, Any]:  # fmt: skip
    """Linear-program static optimisation at one posture.

    The :func:`compliant_joints` are unknowns too: their angle change enters linearised
    (:func:`_passive_slope`) and the posture is moved to the solution at each
    re-linearisation, so they end at the equilibrium of their passive elements, muscles
    and ground forces. The ground points stay where the posture puts them (an arch
    change of a degree moves the metatarsal heads about a millimetre off the floor)."""
    from scipy.optimize import linprog  # noqa: PLC0415

    q = np.array(qpos, float)
    joints = compliant_joints(model)
    adr = model.jnt_qposadr[joints] if joints else np.zeros(0, int)
    lo, hi = model.jnt_range[joints].T if joints else (np.zeros(0), np.zeros(0))
    M = len(index.actuator_ids)
    act = np.full(M, 0.05)
    res = None
    sys_ = _linear_system(model, index, q)
    rounds = relinearisations if not joints else max(relinearisations, COMPLIANT_ROUNDS)
    for k in range(rounds):
        if joints and k:
            sys_ = _linear_system(model, index, q)
        G = _passive_slope(model, index, q, joints)
        n_a, n_c, n_f, n_q = M, sys_["Jc"].shape[0], sys_["Jf"].shape[1], len(joints)
        bounds = ([(0.0, 1.0)] * n_a + [(None if s else 0.0, None) for s in sys_["signed"]]
                  + [(0.0, None)] * n_f
                  + [(float(lo[i] - q[adr[i]]), float(hi[i] - q[adr[i]])) for i in range(n_q)])  # fmt: skip
        cost = np.zeros(n_a + n_c + n_f + n_q)
        cost[:n_a] = np.asarray(index.params.mass)
        a_lin = np.maximum(act, 0.02)  # secant through a = 0
        t_a, _ = _muscle_tension(model, sys_["d"], index, a_lin)
        gain = np.maximum((t_a - sys_["t_0"]) / a_lin, 0.0)
        A = np.concatenate([sys_["R"] * gain, sys_["Jc"].T, sys_["Jf"], -G], 1)
        res = linprog(cost, A_eq=A, b_eq=sys_["b"], bounds=bounds, method="highs")
        if res.status != 0:
            return {"success": False, "message": str(res.message)}
        act = np.clip(res.x[:n_a], 0.0, 1.0)
        dq = res.x[n_a + n_c + n_f :]
        q[adr] += dq
        if joints and k + 1 >= relinearisations and np.abs(dq).max() < COMPLIANT_TOL:
            break
    if joints:
        sys_ = _linear_system(model, index, q)
    n_a, n_c = M, sys_["Jc"].shape[0]
    t_fin, state = _muscle_tension(model, sys_["d"], index, act)
    lam = res.x[n_a : n_a + n_c + sys_["Jf"].shape[1]]
    resid = (sys_["rhs"] - sys_["R"] @ t_fin
             - np.concatenate([sys_["Jc"].T, sys_["Jf"]], 1) @ lam)  # fmt: skip
    f = res.x[n_a + n_c : n_a + n_c + sys_["Jf"].shape[1]]
    out = {
        "success": True, "message": str(res.message), "state": state, "act": act,
        "residual_n": float(np.abs(resid).max()),
        "ground_force_bw": {lb: float(f[k]) for k, lb in enumerate(sys_["labels"])},
    }  # fmt: skip
    if joints:
        out["compliant_deg"] = {model.joint(j).name: float(np.degrees(q[a]))
                                for j, a in zip(joints, adr, strict=True)}  # fmt: skip
    return out


def standing_muscle_power(
    model: mujoco.MjModel,
    energy: mb.EnergyModelCfg = mb.SCORING_ENERGY,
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
        ``mean_activation``, ``max_activation``, ``top_muscles`` (the ten most active),
        ``activations`` (every muscle)
        ``ground_force_bw`` (vertical) per foot point and ``compliant_deg``, the
        angle each :func:`compliant_joints` joint settles at.

    Raises:
        RuntimeError: If no scanned posture can be held.
        ValueError: If *energy* takes measured masses and a muscle has none.
    """
    from myosuite.terms.metabolic_effort import MetabolicIndex  # noqa: PLC0415

    index = MetabolicIndex.from_model(model, energy=energy)
    body_mass = mujoco.mj_getTotalmass(model)
    p = index.params
    names = [model.actuator(int(i)).name for i in index.actuator_ids]
    mass = mb.muscle_masses(names, p.max_isometric_force, p.optimal_fiber_length,
                            body_mass, energy, require_measured=True)  # fmt: skip
    index = dataclasses.replace(index, params=dataclasses.replace(p, mass=mass))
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
        "activations": {n: float(a) for n, a in zip(names, act, strict=True)},
        "ground_force_bw": best["ground_force_bw"],
        "compliant_deg": best.get("compliant_deg", {}),
    }  # fmt: skip


__all__ = [
    "ANKLE_ANGLES_DEG",
    "FOOT_POINTS",
    "MIDFOOT_POINTS",
    "compliant_joints",
    "standing_muscle_power",
    "standing_posture",
]
