# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint moments, powers and work of a saved rollout, and their comparison with gait data.

Conventions (model and every reader that returns :class:`KineticCycles`):

- A joint moment is the generalized force on the model coordinate of the same name,
  positive in the direction that increases the coordinate (OpenSim/Rajagopal names:
  hip flexor, hip adductor, hip internal rotator, knee *flexor*, ankle dorsiflexor,
  subtalar invertor, lumbar extensor moments are positive). Divided by body mass: N m/kg.
- Joint power is moment times coordinate velocity [W/kg]; positive when the joint
  generates energy. Positive and negative work per stride are the time integrals of
  its positive and negative parts [J/kg].
- Coupled coordinates (the knee's tibia translations, rotations and patella; MuJoCo
  ``mjEQ_JOINT`` polynomials) are reduced onto their master coordinate with the
  coupling Jacobian (:func:`coordinate_basis`): ``tau_red = sum_j (dq_j/dq) tau_j``.
  This is the generalized force on the independent coordinate that OpenSim's inverse
  dynamics reports for a joint whose other coordinates are functions of it, and the
  equality-constraint forces drop out of it.
- Gait cycles run from one heel strike of the analysed leg to the next and are sampled
  on ``P`` points (default 101; :func:`myosuite.biomechanics.emg_cohort.cycle_curves`).

Two moments are saved in a rollout (``ROLLOUT_FIELDS`` of
``scripts/eval_fullbody_v2_biomech.py``). ``joint_torque_net`` is the inverse-dynamics
expression ``M qacc + qfrc_bias - qfrc_contact`` with the step's acceleration and the
recorded contacts as the external load: what inverse dynamics measures. By the equations
of motion it equals ``joint_torque_internal`` (muscles, passive elements, limits,
couplings, friction loss) up to the implicit terms of the integrator. A laboratory
computes it from differentiated kinematics and plate forces instead;
:func:`kinematic_inverse_dynamics` does the same on a rollout so the two can be checked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
from scipy import signal

from myosuite.biomechanics import emg_cohort as ec
from myosuite.physics.joint_coupling import JointCouplings

LEG_COORDINATES: tuple[str, ...] = (
    "hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle",
    "subtalar_angle",
)  # fmt: skip
"""Leg coordinates analysed, without the side suffix."""

LUMBAR_COORDINATES: dict[str, str] = {
    "lumbar_extension": "flex_extension",
    "lumbar_bending": "lat_bending",
    "lumbar_rotation": "axial_rotation",
}
"""OpenSim lumbar coordinate -> the model's lowest lumbar joint (lumbar5 on the sacrum).

The model spreads trunk motion over five lumbar joints coupled to these; the moment of
the lowest joint alone (not reduced over the chain) is the moment that supports the
upper body, as at OpenSim's single lumbar joint."""

SAGITTAL: tuple[str, ...] = ("hip_flexion", "knee_angle", "ankle_angle")
"""Coordinates of the positive-work distribution (the ones every dataset has)."""


@dataclass(frozen=True)
class Feature:
    """A named extreme of a cycle curve.

    Attributes:
        name: Label (e.g. ``"plantarflexor peak"``).
        window: ``(start %, end %)`` of the cycle searched.
        kind: ``"max"`` or ``"min"``.
    """

    name: str
    window: tuple[float, float]
    kind: str


MOMENT_FEATURES: dict[str, tuple[Feature, ...]] = {
    "hip_flexion": (Feature("extensor peak (loading)", (0, 30), "min"),
                    Feature("flexor peak (late stance)", (35, 70), "max")),
    "hip_adduction": (Feature("abductor peak 1", (0, 30), "min"),
                      Feature("abductor peak 2", (30, 60), "min")),
    "knee_angle": (Feature("extensor peak (loading)", (0, 30), "min"),
                   Feature("flexor peak (late swing)", (75, 100), "max")),
    "ankle_angle": (Feature("plantarflexor peak", (20, 65), "min"),),
}  # fmt: skip
"""Moment features timed against the data (model sign convention)."""

POWER_FEATURES: dict[str, tuple[Feature, ...]] = {
    "hip_flexion": (Feature("H3 pull-off generation", (45, 75), "max"),),
    "knee_angle": (Feature("K1 loading absorption", (0, 25), "min"),
                   Feature("K4 terminal swing absorption", (75, 100), "min")),
    "ankle_angle": (Feature("A2 push-off generation", (40, 70), "max"),),
}  # fmt: skip
"""Power features (Winter's labels)."""


@dataclass(frozen=True)
class KineticCycles:
    """Phase-normalised joint kinetics of many gait cycles of one source.

    Attributes:
        source: Dataset or rollout label.
        subject: ``(K,)`` subject of each cycle.
        coordinates: ``C`` coordinate names without side (:data:`LEG_COORDINATES` and
            the ``lumbar_*`` names).
        moment: ``(K, P, C)`` N m/kg, model sign convention (module docstring).
        power: ``(K, P, C)`` W/kg (NaN where the source has none).
        angle: ``(K, P, C)`` deg, model sign convention (NaN where the source has none).
        stride_s: ``(K,)`` stride times [s].
        speed_m_s: ``(K,)`` walking or belt speed [m/s].
        notes: Free-form provenance (side, filter, sign changes).
    """

    source: str
    subject: np.ndarray
    coordinates: tuple[str, ...]
    moment: np.ndarray
    power: np.ndarray
    angle: np.ndarray
    stride_s: np.ndarray
    speed_m_s: np.ndarray
    notes: dict[str, Any] = field(default_factory=dict)

    def channel(self, kind: str, coordinate: str) -> np.ndarray:
        """``(K, P)`` cycles of one quantity (``moment``, ``power`` or ``angle``)."""
        return getattr(self, kind)[:, :, self.coordinates.index(coordinate)]

    def subject_means(
        self, kind: str, coordinate: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(S, P)`` per-subject mean curves of one quantity and their subject ids.

        Subjects whose cycles are all NaN for the quantity are left out.
        """
        x = self.channel(kind, coordinate)
        subs, out = [], []
        for s in dict.fromkeys(self.subject.tolist()):
            c = x[self.subject == s]
            c = c[np.isfinite(c).all(1)]
            if len(c):
                subs.append(s)
                out.append(c.mean(0))
        return (np.array(out) if out else np.zeros((0, x.shape[1]))), np.array(subs)


# --------------------------------------------------------------------------- rollout side


def coordinate_basis(
    couplings: JointCouplings, qpos: np.ndarray, dof: int, nv: int
) -> np.ndarray:
    """Coupling Jacobian column ``dq/dq_dof`` of an independent coordinate, per sample.

    Args:
        couplings: Joint couplings of the model (:meth:`JointCouplings.from_model`).
        qpos: ``(T, nq)`` positions.
        dof: Dof address of an independent (master or uncoupled) coordinate.
        nv: Number of dofs.

    Returns:
        ``(T, nv)``: 1 at *dof*, the chained polynomial slopes at the joints coupled to
        it, 0 elsewhere (locked joints included).

    Raises:
        ValueError: If *dof* is itself a dependent joint.
    """
    c = couplings
    if dof in set(np.asarray(c.dep_dof).tolist()):
        raise ValueError(f"dof {dof} is a coupled (dependent) joint")
    q = np.atleast_2d(qpos)
    g = np.zeros((len(q), nv))
    g[:, dof] = 1.0
    start = 0
    for end in c.level_ends:
        sl = slice(start, end)
        x = q[:, c.master_qpos[sl]] - c.master_ref[sl]
        coef = c.coef[sl]
        slope = (
            4 * coef[:, 4] * x**3
            + 3 * coef[:, 3] * x**2
            + 2 * coef[:, 2] * x
            + coef[:, 1]
        )
        g[:, c.dep_dof[sl]] = slope * g[:, c.master_dof[sl]]
        start = end
    return g


def lowpass(
    x: np.ndarray, rate_hz: float, cutoff_hz: float | None, order: int = 4
) -> np.ndarray:
    """Zero-lag Butterworth low-pass along axis 0 (``cutoff_hz`` ``None``: unchanged)."""
    if cutoff_hz is None or cutoff_hz <= 0:
        return np.asarray(x, dtype=float)
    b, a = signal.butter(order // 2, cutoff_hz / (0.5 * rate_hz))
    return signal.filtfilt(b, a, np.asarray(x, dtype=float), axis=0)


def kinematic_inverse_dynamics(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    dt: float,
    wrenches: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Net generalized forces from differentiated kinematics and measured ground wrenches.

    The laboratory procedure on a rollout: accelerations are central differences of
    ``qvel`` (one-sided at the ends), and each ground wrench is applied to its body
    through the body Jacobian. ``tau = M qacc + qfrc_bias - J^T w`` (``M`` includes the
    armature, as in the simulation). Free-joint rows are the residual wrench.

    Args:
        model: The rollout's compiled model.
        qpos: ``(T, nq)`` positions.
        qvel: ``(T, nv)`` velocities (MuJoCo convention).
        dt: Sample period [s].
        wrenches: Body name -> ``(T, 6)`` force [N] and moment about the world origin
            [N m] of the ground on the body, world frame. A wrench on a whole subtree
            gives exact generalized forces on every dof proximal to the named body.

    Returns:
        ``(T, nv)`` generalized forces [N m or N].
    """
    qacc = np.gradient(np.asarray(qvel, dtype=float), dt, axis=0)
    d = mujoco.MjData(model)
    out = np.zeros((len(qpos), model.nv))
    rne = np.zeros(model.nv)
    ext = np.zeros(model.nv)
    ids = {name: model.body(name).id for name in wrenches}
    zero = np.zeros(3)
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        d.qvel[:] = qvel[k]
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)
        d.qacc[:] = qacc[k]
        mujoco.mj_rne(model, d, 1, rne)
        ext[:] = 0.0
        for name, w in wrenches.items():
            mujoco.mj_applyFT(model, d, w[k, :3], w[k, 3:], zero, ids[name], ext)
        out[k] = rne + model.dof_armature * qacc[k] - ext
    return out


def proximal_moment(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dt: float,
    body: str,
    point: np.ndarray,
    wrenches: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Moment the parent of *body* applies to the subtree of *body*, about a moving point.

    Newton-Euler of the subtree from differentiated kinematics (central differences of
    the bodies' centres of mass and orientations): the moment the subtree's motion and
    gravity need about *point*, less that of the external wrenches. This is the
    intersegmental moment a laboratory reports about its joint centre (Visual3D's
    segment proximal-end torque); about a point of a hinge axis, its component on the
    axis is the hinge's generalized force less the dof's armature term.

    Args:
        model: Compiled model.
        qpos: ``(T, nq)`` positions.
        dt: Sample period [s].
        body: Root body of the subtree (e.g. ``talus_r`` for the foot).
        point: ``(T, 3)`` point, world frame [m].
        wrenches: As in :func:`kinematic_inverse_dynamics`; those on bodies outside
            the subtree are ignored.

    Returns:
        ``(T, 3)`` moment [N m], world frame.
    """
    root = model.body(body).id
    ids = [
        b
        for b in range(model.nbody)
        if b == root or _is_descendant(model, b, root)
    ]
    d = mujoco.MjData(model)
    n = len(qpos)
    x = np.empty((n, len(ids), 3))
    rot = np.empty((n, len(ids), 3, 3))
    for k in range(n):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(model, d)
        x[k], rot[k] = d.xipos[ids], d.ximat[ids].reshape(-1, 3, 3)
    acc = np.gradient(np.gradient(x, dt, axis=0), dt, axis=0) - model.opt.gravity
    skew = np.einsum("tbij,tbkj->tbik", np.gradient(rot, dt, axis=0), rot)
    w = 0.5 * np.stack(
        [skew[..., 2, 1] - skew[..., 1, 2], skew[..., 0, 2] - skew[..., 2, 0],
         skew[..., 1, 0] - skew[..., 0, 1]], -1,
    )  # fmt: skip
    alpha = np.gradient(w, dt, axis=0)
    inertia = np.einsum(
        "tbij,bj,tbkj->tbik", rot, model.body_inertia[ids], rot
    )
    iw = np.einsum("tbij,tbj->tbi", inertia, w)
    mass = model.body_mass[ids][None, :, None]
    p = np.asarray(point, dtype=float)[:, None]
    need = (
        np.einsum("tbij,tbj->tbi", inertia, alpha)
        + np.cross(w, iw)
        + np.cross(x - p, mass * acc)
    ).sum(1)
    ext = np.zeros((n, 3))
    for name, wr in wrenches.items():
        if model.body(name).id in ids:
            ext += wr[:, 3:] - np.cross(point, wr[:, :3])
    return need - ext


def _is_descendant(model: mujoco.MjModel, b: int, root: int) -> bool:
    while b:
        b = int(model.body_parentid[b])
        if b == root:
            return True
    return False


def walking_speed(r: Mapping[str, Any]) -> float:
    """Mean root speed along the rollout's forward axis [m/s] (start to end)."""
    t, q = r["time"], r["qpos"]
    fwd = np.asarray(r["forward_axis"])[:2]
    return float((q[-1, :2] - q[0, :2]) @ fwd / (t[-1] - t[0]))


@dataclass(frozen=True)
class CoordinateSeries:
    """Time series of one model coordinate of a rollout (SI, not mass-normalised).

    Attributes:
        angle: ``(T,)`` rad.
        velocity: ``(T,)`` rad/s.
        moments: Source -> ``(T,)`` N m. ``net`` (``joint_torque_net``), ``internal``
            (``joint_torque_internal``), optionally ``kinematic`` (laboratory inverse
            dynamics), and the internal parts ``muscle``, ``passive``, ``limit``,
            ``friction``, ``equality`` (zero after the coupling reduction), plus
            ``muscle_pos`` / ``muscle_neg``, the sums of the positive and negative
            muscle torques (agonists and antagonists of the positive direction).
        muscle_torque: ``(T, M)`` N m, each muscle's torque on the coordinate.
    """

    angle: np.ndarray
    velocity: np.ndarray
    moments: dict[str, np.ndarray]
    muscle_torque: np.ndarray


def coordinate_series(
    r: Mapping[str, Any],
    dof_name: str,
    couplings: JointCouplings | None,
    kinematic: np.ndarray | None = None,
    reduce: bool = True,
) -> CoordinateSeries:
    """Moments of one coordinate of a rollout, by source, reduced over its couplings.

    Args:
        r: Rollout (:func:`myosuite.biomechanics.rollout_record.load_rollout`).
        dof_name: Dof name in ``r["dof_names"]``.
        couplings: The model's joint couplings; ``None`` or *reduce* ``False`` uses the
            dof's own row.
        kinematic: Optional ``(T, nv)`` :func:`kinematic_inverse_dynamics` result.
        reduce: Reduce over the joints coupled to the coordinate.

    Returns:
        The coordinate's series.
    """
    dofs = [str(n) for n in r["dof_names"]]
    j = dofs.index(dof_name)
    nv = len(dofs)
    qpos_names = [str(n) for n in r["qpos_names"]]
    if couplings is not None and reduce:
        g = coordinate_basis(couplings, r["qpos"], j, nv)
    else:
        g = np.zeros((len(r["time"]), nv))
        g[:, j] = 1.0
    keys = {"net": "joint_torque_net", "internal": "joint_torque_internal",
            "muscle": "qfrc_muscle", "passive": "qfrc_passive", "limit": "qfrc_limit",
            "friction": "qfrc_friction", "equality": "qfrc_equality"}  # fmt: skip
    moments = {k: (np.asarray(r[v]) * g).sum(1) for k, v in keys.items()}
    if kinematic is not None:
        moments["kinematic"] = (np.asarray(kinematic) * g).sum(1)
    pairs = np.asarray(r["moment_arm_index"])
    arms = np.asarray(r["moment_arm"])
    force = np.asarray(r["tendon_force"])
    sel = np.flatnonzero(g[:, pairs[:, 1]].any(0))
    tau = np.zeros(force.shape)
    for p in sel:
        i, d = pairs[p]
        tau[:, i] += arms[:, p] * force[:, i] * g[:, d]
    moments["muscle_pos"] = np.clip(tau, 0, None).sum(1)
    moments["muscle_neg"] = np.clip(tau, None, 0).sum(1)
    qa = qpos_names.index(dof_name)
    return CoordinateSeries(
        angle=np.asarray(r["qpos"])[:, qa],
        velocity=np.asarray(r["qvel"])[:, j],
        moments=moments,
        muscle_torque=tau,
    )


def joint_power(moment: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Joint power, moment times coordinate velocity (W/kg for N m/kg and rad/s)."""
    return np.asarray(moment) * np.asarray(velocity)


def stride_work(
    power: np.ndarray, stride_s: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Positive and negative work per stride from phase-normalised power curves.

    Args:
        power: ``(..., P)`` power over one cycle (first and last points the heel strikes).
        stride_s: Stride time(s) [s], broadcast against the leading axes.

    Returns:
        ``(positive, negative)`` work [J/kg for W/kg]; the negative one is <= 0. Each is
        the trapezoidal integral of the clipped curve over the stride.
    """
    p = np.asarray(power, dtype=float)
    phase = np.linspace(0.0, 1.0, p.shape[-1])
    s = np.asarray(stride_s, dtype=float)
    pos = np.trapezoid(np.clip(p, 0, None), phase, axis=-1) * s
    neg = np.trapezoid(np.clip(p, None, 0), phase, axis=-1) * s
    return pos, neg


def cycle_average(
    x: np.ndarray, t: np.ndarray, cycles: np.ndarray, points: int = 101
) -> tuple[np.ndarray, np.ndarray]:
    """``(K, points)`` cycles of a ``(T,)`` signal and ``(K,)`` stride times."""
    c = ec.cycle_curves(np.asarray(x), np.asarray(t), np.asarray(cycles), points)[
        :, :, 0
    ]
    return c, np.diff(np.asarray(cycles), axis=1)[:, 0]


# --------------------------------------------------------------------------- scoring


def feature_value(curve: np.ndarray, f: Feature) -> tuple[float, float]:
    """``(value, phase %)`` of feature *f* of a ``(P,)`` cycle curve."""
    c = np.asarray(curve, dtype=float)
    pct = np.linspace(0.0, 100.0, len(c))
    m = (pct >= f.window[0]) & (pct <= f.window[1])
    idx = np.flatnonzero(m)
    k = idx[int(np.argmax(c[m]) if f.kind == "max" else np.argmin(c[m]))]
    return float(c[k]), float(pct[k])


def score_kinetic_curve(
    curve: np.ndarray,
    ref: ec.Band,
    features: Sequence[Feature] = (),
    cycle_s: float | None = None,
) -> dict[str, Any]:
    """Shape, amplitude, timing and band measures of one curve against a reference.

    Args:
        curve: ``(P,)`` model (or held-out subject) curve, same units as *ref*.
        ref: Reference mean and band (:func:`myosuite.biomechanics.emg_cohort.band`).
        features: Extremes whose value and timing are compared.
        cycle_s: Stride time for converting phase differences to ms (optional).

    Returns:
        ``r`` (Pearson, zero lag), ``lag_pct`` / ``r_at_lag`` (best circular lag;
        positive = curve late), ``rmse`` (against the mean, curve units),
        ``rmse_frac_peak`` (rmse over the largest absolute value of the mean),
        ``in_band`` (fraction of the cycle inside the band) and ``features``: per
        feature the curve and reference values and phases and their differences
        (``d_value``, ``d_pct``, ``d_ms``).
    """
    c = np.asarray(curve, dtype=float)
    lag, r_lag = ec.xcorr_lag(c, ref.mean)
    rmse = float(np.sqrt(np.mean((c[:-1] - ref.mean[:-1]) ** 2)))
    peak = float(np.max(np.abs(ref.mean)))
    feats = {}
    for f in features:
        v, p = feature_value(c, f)
        rv, rp = feature_value(ref.mean, f)
        d = {"value": v, "pct": p, "ref_value": rv, "ref_pct": rp,
             "d_value": v - rv, "d_pct": p - rp}  # fmt: skip
        if cycle_s is not None:
            d["d_ms"] = (p - rp) * cycle_s * 10.0
        feats[f.name] = d
    return {
        "r": ec.pearson(c, ref.mean), "lag_pct": lag, "r_at_lag": r_lag, "rmse": rmse,
        "rmse_frac_peak": rmse / peak if peak > 0 else float("nan"),
        "in_band": ec.fraction_in_band(c, ref), "features": feats,
    }  # fmt: skip


def leave_one_out_kinetics(
    curves: np.ndarray, features: Sequence[Feature] = (), k: float = 2.0
) -> list[dict[str, Any]]:
    """:func:`score_kinetic_curve` of every curve against the mean and band of the others.

    With one curve per subject this is the between-subject ceiling; with the strides of
    one subject, the stride-to-stride ceiling.
    """
    c = np.asarray(curves, dtype=float)
    return [score_kinetic_curve(c[s], ec.band(np.delete(c, s, 0), k), features)
            for s in range(len(c))]  # fmt: skip


def ceiling_summary(loo: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and 5-95 % range of each leave-one-out measure (features by name)."""
    out = {key: ec.summarize([s[key] for s in loo])
           for key in ("r", "r_at_lag", "rmse", "rmse_frac_peak", "in_band")}  # fmt: skip
    out["abs_lag_pct"] = ec.summarize([abs(s["lag_pct"]) for s in loo])
    names = loo[0]["features"] if loo else {}
    out["features"] = {
        n: {"abs_d_value": ec.summarize([abs(s["features"][n]["d_value"]) for s in loo]),
            "abs_d_pct": ec.summarize([abs(s["features"][n]["d_pct"]) for s in loo])}
        for n in names
    }  # fmt: skip
    return out


def work_distribution(pos_work: Mapping[str, float]) -> dict[str, float]:
    """Share of the summed positive work of each joint (keys of *pos_work*)."""
    total = sum(max(v, 0.0) for v in pos_work.values())
    return {
        k: (max(v, 0.0) / total if total > 0 else float("nan"))
        for k, v in pos_work.items()
    }


def cocontraction_summary(
    pos: np.ndarray, neg: np.ndarray, needed: np.ndarray | None = None
) -> dict[str, float]:
    """Agonist/antagonist measures of one coordinate over a cycle-mean or series.

    Args:
        pos: Sum of the positive muscle torques (``muscle_pos``), N m/kg.
        neg: Sum of the negative ones (``muscle_neg``, <= 0), N m/kg.
        needed: Optional reference net moment (e.g. measured inverse dynamics on the same
            phase grid) the muscles would have to supply alone.

    Returns:
        ``mean_total`` (mean of ``pos + |neg|``), ``mean_net`` (mean ``|pos + neg|``),
        ``mean_cancelled`` (mean ``pos + |neg| - |pos + neg|``, the wasted torque),
        ``cci`` (cancelled over total, both summed over the samples; ``effort``'s
        co-contraction index), and with *needed* ``mean_needed`` (mean ``|needed|``) and
        ``total_over_needed``.
    """
    p, n = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    total, net = p - n, np.abs(p + n)
    out = {"mean_total": float(total.mean()), "mean_net": float(net.mean()),
           "mean_cancelled": float((total - net).mean()),
           "cci": float((total - net).sum() / max(total.sum(), 1e-12))}  # fmt: skip
    if needed is not None:
        need = float(np.abs(np.asarray(needed, dtype=float)).mean())
        out["mean_needed"] = need
        out["total_over_needed"] = (
            float(total.mean() / need) if need > 0 else float("nan")
        )
    return out


def share_explained(part: np.ndarray, whole: np.ndarray) -> float:
    """Least-squares share of *whole* carried by *part*: ``<part, whole> / <whole, whole>``."""
    w = np.asarray(whole, dtype=float)
    den = float((w * w).sum())
    return (
        float((np.asarray(part, dtype=float) * w).sum() / den)
        if den > 0
        else float("nan")
    )


def concatenate_cycles(parts: Sequence[KineticCycles], source: str) -> KineticCycles:
    """The cycles of several :class:`KineticCycles` with the same coordinates, in order."""
    return KineticCycles(
        source=source,
        subject=np.concatenate([p.subject for p in parts]),
        coordinates=parts[0].coordinates,
        moment=np.concatenate([p.moment for p in parts]),
        power=np.concatenate([p.power for p in parts]),
        angle=np.concatenate([p.angle for p in parts]),
        stride_s=np.concatenate([p.stride_s for p in parts]),
        speed_m_s=np.concatenate([p.speed_m_s for p in parts]),
        notes=dict(parts[0].notes),
    )
