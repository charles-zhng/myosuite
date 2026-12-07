# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.5: pull-only ligaments.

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

The passive joint damping/armature scheme is the separate pass
:mod:`~myosuite.core.fullbody_v2.passive_params`.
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
from myosuite.core.fullbody_v2.passive_params import coupling_jacobian

PREFIX = "lig_"
"""Name prefix of the tendons and sites this pass adds."""

TOE_FIT_POINTS = 200
"""Strain samples of the toe-region polynomial fit."""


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
        for t in ligament_tendon_ids(model):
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


def ligament_tendon_ids(model: mujoco.MjModel) -> list[int]:
    """Ids of the ligament tendons :data:`LIGAMENTS` defines that *model* has.

    Args:
        model: Compiled model.

    Returns:
        Tendon ids in model order.
    """
    names = {tendon_name(s) for s in LIGAMENTS}
    return [t for t in range(model.ntendon) if model.tendon(t).name in names]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the enabled ligaments to *spec* in place.

    Idempotent: existing ``lig_*`` tendons are reused, and stiffness and slack
    lengths are rewritten from the data.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config (unused; the pass reads the ligament data).

    Returns:
        *spec*.

    Raises:
        ValueError: If a strand's bodies or myo_sim tendon are missing.
    """
    del cfg
    _add_ligaments(spec)
    return spec
