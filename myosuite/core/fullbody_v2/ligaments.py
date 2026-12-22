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

Knee posterior capsule (``enable_knee_capsule``, off by default): a pull-only
fixed tendon ``L = -knee_angle`` per knee whose polynomial stiffness reproduces
Silder et al.'s (2007) uniarticular knee-flexor moment over the last 30 deg of
extension (:func:`knee_capsule_polynomial`).

Hip anterior capsule (``enable_hip_capsule``, off by default): a pull-only fixed tendon
``L = -hip_flexion`` per hip, linear above its engagement angle, with van Arkel et al.'s (2015)
capsular stiffness and extension limit (:data:`HIP_CAPSULE_STIFFNESS`).

Hip capsule envelope (``fix_hip_capsule``, off by default): replaces the four straight capsule
strands per hip, whose estimated attachments let the hip rotate far past the capsule's limits, by
pull-only fixed tendons fitted to van Arkel et al.'s (2015) measured 5 N m limits
(:data:`HIP_ENVELOPE`).

The passive joint damping/armature scheme is the separate pass
:mod:`~myosuite.core.fullbody_v2.passive_params`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import nnls

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import (
    LIGAMENTS,
    Cited,
    LigamentStrand,
    add_ligament_tendons,
    coupled_qpos,
)
from myosuite.core.fullbody_v2.passive_params import coupling_jacobian

PREFIX = "lig_"
"""Name prefix of the tendons and sites this pass adds."""

TOE_FIT_POINTS = 200
"""Strain samples of the toe-region polynomial fit."""

_SILDER = (
    "Silder A, Whittington B, Heiderscheit B, Thelen DG (2007) J Biomech 40:2628, "
    "doi:10.1016/j.jbiomech.2006.12.017, Table 4 (KF) and Eq. A.6; NIH author manuscript "
    "PMC2020832"
)
KNEE_CAPSULE_GAIN = Cited(
    5.8, _SILDER, "verified", "beta of KF, mean (s.d. 4.2) of 20 young adults [1/rad]"
)
KNEE_CAPSULE_OFFSET = Cited(
    12.8, _SILDER, "verified", "alpha of KF, mean (s.d. 13.1) [deg]"
)
"""Knee posterior capsule: Silder's uniarticular knee-flexor term ``M = exp(-beta (theta - alpha))`` [N m].

The model's muscles and collateral/cruciate strands give almost no extension resistance over the
last 10 deg (0.5 N m at full extension with the gastrocnemius slack), where Silder's and Riener &
Edrich's (1999) measured curves rise by 2.6-8 N m. Silder's KF term is that rise: the posterior
structures that tighten as the knee extends. The uniarticular flexor muscle, the short head of
biceps femoris, has its own passive curve and adds little near extension.
"""
KNEE_CAPSULE_ENGAGE_DEG = 30.0
"""Knee flexion [deg] below which the capsule pulls; Silder's term is 0.18 N m there."""
KNEE_CAPSULE_JOINTS = ("knee_angle_r", "knee_angle_l")
KNEE_CAPSULE_PREFIX = "lig_knee_capsule_"

_VAN_ARKEL = (
    "van Arkel RJ, Amis AA, Cobb JP, Jeffers JRT (2015) Bone Joint J 97-B:484, doi:"
    "10.1302/0301-620X.97B4.34638, PMC4655836; 8-9 cadaveric hips skeletonised except for the "
    "capsule, 5 N m on each rotational axis"
)
HIP_CAPSULE_LIMIT_DEG = Cited(
    -12.0, _VAN_ARKEL, "verified", "hip extension at 5 N m, mean (s.d. 7) [deg]"
)
HIP_CAPSULE_LIMIT_MOMENT = Cited(5.0, _VAN_ARKEL, "verified", "applied torque [N m]")
HIP_CAPSULE_STIFFNESS = Cited(
    0.8,
    _VAN_ARKEL,
    "verified",
    "capsular torsional stiffness, mean (s.d. 0.3) [N m/deg]. Karunaseelan et al. 2021 (Bone "
    "Joint Res 10:594) give 43 and 39 N/mm for the lateral and medial iliofemoral arms between 4 "
    "and 5 N m; wound over a femoral head of radius ~23 mm that is 0.76 N m/deg",
)
"""Hip anterior capsule: linear above engagement, 5 N m at 12 deg extension, 0.8 N m/deg.

The model's iliofemoral strands are straight lines from the AIIS to the intertrochanteric line
that pass close to the hip centre: their flexion arms shrink to 4 and 12 mm at 12 deg of extension
and together give no moment before 20 deg, where the capsule wound over the femoral head stops
the hip at 12 deg (van Arkel). This element is that wound-up capsule about the flexion axis.
"""
HIP_CAPSULE_JOINTS = ("hip_flexion_r", "hip_flexion_l")
HIP_CAPSULE_PREFIX = "lig_hip_capsule_"


HIP_STRANDS = ("IFL_sup", "IFL_inf", "ISFL", "PFL")
"""Straight capsule strands per hip that :data:`HIP_ENVELOPE` replaces."""


@dataclass(frozen=True)
class EnvelopePlane:
    """One pull-only fixed tendon of the hip capsule envelope.

    The tendon length is ``c . q`` over hip flexion, adduction and internal rotation;
    it gives 5 N m about its unit-coefficient axis where ``c . q = limit_deg``.

    Attributes:
        name: Tendon name part.
        flexion: Coefficient of hip flexion.
        adduction: Coefficient of hip adduction.
        rotation: Coefficient of hip internal rotation.
        limit_deg: ``c . q`` [deg] at 5 N m.
    """

    name: str
    flexion: float
    adduction: float
    rotation: float
    limit_deg: float


HIP_ENVELOPE: tuple[EnvelopePlane, ...] = (
    EnvelopePlane("ir1", -0.045, -0.580, 1.0, 39.248),
    EnvelopePlane("ir2", 0.504, 0.377, 1.0, 65.795),
    EnvelopePlane("ir3", -0.201, 0.322, 1.0, 32.957),
    EnvelopePlane("er1", -0.334, 0.509, -1.0, 20.215),
    EnvelopePlane("er2", 0.235, -0.455, -1.0, 73.005),
    EnvelopePlane("add1", -0.410, 1.0, 0.0, 9.983),
    EnvelopePlane("add2", 0.688, 1.0, 0.0, 88.360),
    EnvelopePlane("abd1", -0.376, -1.0, 0.0, 29.316),
    EnvelopePlane("abd2", 0.070, -1.0, 0.0, 54.495),
)
"""Planes fitted to van Arkel, Amis & Jeffers (2015) J Biomech 48:3803 (CC BY; 8 cadaver hips
stripped to the capsule): rotation at 5 N m in 28 combinations of flexion and ab/adduction (Fig. 3)
and ab/adduction at 5 N m at six flexion angles (Fig. 2). RMS residual 1.7 deg (internal), 2.8 deg
(external), 1.9 deg (adduction) and 0.9 deg (abduction); leaving one position out, 2.5 deg
(internal) and 3.6 deg (external). The ab/adduction limits take the rotation's stiffness."""


def hip_envelope_stiffness() -> tuple[float, float]:
    """``(k, x5)`` of the envelope law ``M = k x^3``: 5 N m and van Arkel's mean 0.8 N m/deg at ``x5`` [rad].

    A cubic matches both and engages 18.75 deg before the 5 N m limit; the measured mean from the
    slack boundary (0.03 N m/deg) to 5 N m is 17.4 deg, the cubic's 15.1 (a quadratic's 12.0).
    """
    x5 = math.radians(
        3.0 * HIP_CAPSULE_LIMIT_MOMENT.value / HIP_CAPSULE_STIFFNESS.value
    )
    return HIP_CAPSULE_LIMIT_MOMENT.value / x5**3, x5


def hip_envelope_tendon(plane: str, side: str) -> str:
    """Tendon name of an envelope plane on *side* (``r`` or ``l``)."""
    return f"lig_hip_envelope_{plane}_{side}"


def hip_capsule_engage_deg() -> float:
    """Hip flexion [deg] below which the anterior capsule pulls (-5.75 deg)."""
    return (
        HIP_CAPSULE_LIMIT_DEG.value
        + HIP_CAPSULE_LIMIT_MOMENT.value / HIP_CAPSULE_STIFFNESS.value
    )


def hip_capsule_moment(hip: np.ndarray) -> np.ndarray:
    """Anterior-capsule moment [N m, flexion +] at hip flexion *hip* [rad]."""
    k = HIP_CAPSULE_STIFFNESS.value * 180.0 / math.pi
    engage = math.radians(hip_capsule_engage_deg())
    return k * np.maximum(engage - np.asarray(hip, dtype=float), 0.0)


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


def knee_capsule_moment(knee: np.ndarray) -> np.ndarray:
    """Silder's knee posterior-capsule moment [N m, flexion +] at knee flexion *knee* [rad]."""
    alpha = math.radians(KNEE_CAPSULE_OFFSET.value)
    return np.exp(-KNEE_CAPSULE_GAIN.value * (np.asarray(knee, dtype=float) - alpha))


def knee_capsule_polynomial() -> tuple[float, float, float]:
    """``(a, b, c)`` of ``M = a x + b x^2 + c x^3``, ``x = theta_engage - theta`` [rad].

    Least-squares fit with non-negative coefficients (MuJoCo's sign-preservation condition) to
    :func:`knee_capsule_moment` from full extension to :data:`KNEE_CAPSULE_ENGAGE_DEG`.
    """
    engage = math.radians(KNEE_CAPSULE_ENGAGE_DEG)
    x = np.linspace(0.0, engage, TOE_FIT_POINTS)
    coef, _ = nnls(np.stack([x, x**2, x**3], axis=1), knee_capsule_moment(engage - x))
    return float(coef[0]), float(coef[1]), float(coef[2])


def _add_knee_capsule(spec: mujoco.MjSpec) -> None:
    """A pull-only fixed tendon ``L = -theta`` per knee, taut below the engagement angle."""
    stiffness = list(knee_capsule_polynomial())
    engage = math.radians(KNEE_CAPSULE_ENGAGE_DEG)
    for joint in KNEE_CAPSULE_JOINTS:
        if spec.joint(joint) is None:
            raise ValueError(f"knee capsule: joint {joint!r} not found in the spec")
        name = KNEE_CAPSULE_PREFIX + joint[-1]
        tendon = spec.tendon(name)
        if tendon is None:
            tendon = spec.add_tendon(name=name)
            tendon.wrap_joint(joint, -1.0)
        tendon.stiffness = stiffness
        tendon.springlength = [-2.0 * math.pi, -engage]


def _add_hip_capsule(spec: mujoco.MjSpec) -> None:
    """A pull-only fixed tendon ``L = -theta`` per hip, taut below the engagement angle."""
    k = HIP_CAPSULE_STIFFNESS.value * 180.0 / math.pi
    engage = math.radians(hip_capsule_engage_deg())
    for joint in HIP_CAPSULE_JOINTS:
        if spec.joint(joint) is None:
            raise ValueError(f"hip capsule: joint {joint!r} not found in the spec")
        name = HIP_CAPSULE_PREFIX + joint[-1]
        tendon = spec.tendon(name)
        if tendon is None:
            tendon = spec.add_tendon(name=name)
            tendon.wrap_joint(joint, -1.0)
        tendon.stiffness = [k, 0.0, 0.0]
        tendon.springlength = [-2.0 * math.pi, -engage]


def _add_hip_envelope(spec: mujoco.MjSpec) -> None:
    """The :data:`HIP_ENVELOPE` tendons on both hips."""
    k, x5 = hip_envelope_stiffness()
    for side in ("r", "l"):
        for plane in HIP_ENVELOPE:
            name = hip_envelope_tendon(plane.name, side)
            tendon = spec.tendon(name)
            if tendon is None:
                tendon = spec.add_tendon(name=name)
                for axis in ("flexion", "adduction", "rotation"):
                    if coef := getattr(plane, axis):
                        tendon.wrap_joint(f"hip_{axis}_{side}", coef)
            tendon.stiffness = [0.0, 0.0, k]
            tendon.springlength = [
                -4.0 * math.pi,
                math.radians(plane.limit_deg) - x5,
            ]


def _check_strand_targets(
    spec: mujoco.MjSpec, strands: Iterable[LigamentStrand]
) -> None:
    for s in strands:
        for a in s.attachments:
            if spec.body(a.body) is None:
                raise ValueError(f"{s.name}: body {a.body!r} not found in the spec")
        if s.tendon and spec.tendon(s.tendon) is None:
            raise ValueError(f"{s.name}: tendon {s.tendon!r} not found in the spec")


def _add_ligaments(spec: mujoco.MjSpec, skip: tuple[str, ...] = ()) -> None:
    strands = tuple(s for s in enabled_strands() if s.name[:-2] not in skip)
    _check_strand_targets(spec, strands)
    new = [s for s in strands if s.tendon or spec.tendon(tendon_name(s)) is None]
    add_ligament_tendons(spec, new, prefix=PREFIX)
    for s in strands:
        t = spec.tendon(tendon_name(s))
        t.stiffness = list(toe_polynomial(s))
        t.springlength = [0.0, s.slack_length.value]


# -------------------------------------------------------------------- analysis


def ligament_qfrc(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Generalized force ``(nv,)`` of the taut ligaments at the tendon lengths in *data*.

    Args:
        model: Compiled model.
        data: Data after the tendon stage of the position pass (``mj_tendon``).
    """
    out = np.zeros(model.nv)
    for t in ligament_tendon_ids(model):
        x = data.ten_length[t] - model.tendon_lengthspring[t, 1]
        if x > 0:
            coef = np.r_[model.tendon_stiffness[t], model.tendon_stiffnesspoly[t]]
            force = float(coef @ (x ** np.arange(1, 4)))
            adr, nnz = model.ten_J_rowadr[t], model.ten_J_rownnz[t]
            cols = model.ten_J_colind[adr : adr + nnz]
            out[cols] -= force * data.ten_J[adr : adr + nnz]
    return out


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
        ligament = float(jac @ ligament_qfrc(model, data))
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
    """Ids of the ligament tendons (:data:`LIGAMENTS`, knee and hip capsules, hip envelope) of *model*.

    Args:
        model: Compiled model.

    Returns:
        Tendon ids in model order.
    """
    names = {tendon_name(s) for s in LIGAMENTS}
    names |= {KNEE_CAPSULE_PREFIX + j[-1] for j in KNEE_CAPSULE_JOINTS}
    names |= {HIP_CAPSULE_PREFIX + j[-1] for j in HIP_CAPSULE_JOINTS}
    names |= {hip_envelope_tendon(p.name, e) for p in HIP_ENVELOPE for e in ("r", "l")}
    return [t for t in range(model.ntendon) if model.tendon(t).name in names]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the enabled ligaments and the knee and hip capsules in place.

    Toggles: ``enable_ligaments``, ``enable_knee_capsule``, ``enable_hip_capsule`` and
    ``fix_hip_capsule`` (:data:`HIP_ENVELOPE` instead of :data:`HIP_STRANDS`).

    Idempotent: existing ``lig_*`` tendons are reused, and stiffness and slack
    lengths are rewritten from the data.

    Args:
        spec: Uncompiled full-body spec (before subject scaling).
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If a strand's bodies, a myo_sim tendon or a knee or hip joint are missing.
    """
    if cfg.enable_ligaments:
        _add_ligaments(spec, HIP_STRANDS if cfg.fix_hip_capsule else ())
    if cfg.fix_hip_capsule:
        _add_hip_envelope(spec)
    if cfg.enable_knee_capsule:
        _add_knee_capsule(spec)
    if cfg.enable_hip_capsule:
        _add_hip_capsule(spec)
    return spec
