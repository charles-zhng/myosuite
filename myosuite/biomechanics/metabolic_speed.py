# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Metabolic cost of walking against speed and stride frequency, model and population.

Model side (:func:`rollout_energetics`): from a saved rollout
(``scripts/eval_fullbody_v2_biomech.py --save-rollout``) over a window of whole right
gait cycles, the realised walking speed (horizontal root displacement along the
rollout's forward axis over time; never the clip's nominal speed), the stride frequency,
and gross and net metabolic power [W/kg] and cost of transport [J/(kg m)] with the
Umberger 2010 and Bhargava 2004 models (:mod:`myosuite.biomechanics.metabolics`), whose
inputs are rebuilt from the recorded muscle states.

Population side: people and the model differ in leg length ``L``, so both are compared
under dynamic similarity (Alexander & Jayes 1983; Hof 1996):

- speed ``v_hat = v / sqrt(g L)`` (square root of the Froude number);
- stride frequency ``f_hat = f sqrt(L / g)``;
- metabolic power per body mass ``p_hat = P / (g sqrt(g L))``;
- cost of transport ``c_hat = COT / g = p_hat / v_hat`` (does not depend on ``L``).

Geometrically similar walkers at equal ``v_hat`` and ``f_hat`` move alike, so their
``p_hat`` is the comparable quantity; converted back with the model's leg length, the
population value is in the model's W/kg and J/(kg m).

:func:`fit_surface` fits ``p_hat`` as a quadratic surface in ``(v_hat, f_hat)``
(:data:`FEATURES`); :func:`leave_one_subject_out` refits it without each subject and
scores that subject's measured conditions, the between-subject ceiling, as the EMG and
joint-moment scorers do; :func:`compare_point` places one model point against the
surface and the ceiling. :func:`segment_slopes` gives every subject's change of
``p_hat`` and ``c_hat`` per unit ``v_hat`` between two belt speeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from myosuite.biomechanics import metabolics as mb

G = 9.81
"""Gravitational acceleration for the dimensionless quantities [m/s^2]."""

FEATURES = ("1", "v", "v^2", "f", "f^2", "v*f")
"""Columns of the population surface in ``v = v_hat`` and ``f = f_hat``."""

MODELS = {"umberger2010": mb.umberger2010, "bhargava2004": mb.bhargava2004}
"""Metabolic models applied to every rollout."""


# --------------------------------------------------------------------------- scaling


def dimensionless_speed(v: Any, leg_length: Any) -> np.ndarray:
    """``v / sqrt(g L)``."""
    return np.asarray(v, float) / np.sqrt(G * np.asarray(leg_length, float))


def dimensionless_frequency(f: Any, leg_length: Any) -> np.ndarray:
    """``f sqrt(L / g)``."""
    return np.asarray(f, float) * np.sqrt(np.asarray(leg_length, float) / G)


def dimensionless_power(p_w_per_kg: Any, leg_length: Any) -> np.ndarray:
    """``P / (g sqrt(g L))`` for a power per body mass in W/kg."""
    return np.asarray(p_w_per_kg, float) / (
        G * np.sqrt(G * np.asarray(leg_length, float))
    )


def power_from_dimensionless(p_hat: Any, leg_length: Any) -> np.ndarray:
    """Inverse of :func:`dimensionless_power` [W/kg]."""
    return np.asarray(p_hat, float) * G * np.sqrt(G * np.asarray(leg_length, float))


# --------------------------------------------------------------------------- model side


def root_xy_columns(qpos_names: Sequence[str]) -> tuple[int, int]:
    """Indices of the first free joint's world x and y position in ``qpos``."""
    names = [str(n) for n in qpos_names]
    i = next(k for k, n in enumerate(names) if n.endswith("_px"))
    if not names[i + 1].endswith("_py"):
        raise ValueError(f"no free-joint position at {names[i]}")
    return i, i + 1


def gait_window(r: Mapping[str, Any], skip_s: float) -> tuple[float, float, int]:
    """``(t0, t1, n)``: whole right gait cycles of a rollout starting at or after *skip_s*.

    Without such a cycle the window is ``[skip_s, end]`` and ``n`` is 0.
    """
    cyc = np.asarray(r["gait_cycles_r"], dtype=float).reshape(-1, 2)
    cyc = cyc[cyc[:, 0] >= skip_s]
    if len(cyc):
        return float(cyc[0, 0]), float(cyc[-1, 1]), len(cyc)
    t = np.asarray(r["time"], float)
    return float(max(skip_s, t[0])), float(t[-1]), 0


def displacement_speed(
    t: np.ndarray, xy: np.ndarray, forward: np.ndarray, t0: float, t1: float
) -> tuple[float, float]:
    """``(speed [m/s], distance [m])`` of a horizontal path along *forward* over ``[t0, t1]``."""
    fwd = np.asarray(forward, float)[:2]
    fwd = fwd / max(np.linalg.norm(fwd), 1e-12)
    a = np.array([np.interp(t0, t, xy[:, k]) for k in range(2)])
    b = np.array([np.interp(t1, t, xy[:, k]) for k in range(2)])
    dist = float((b - a) @ fwd)
    return dist / (t1 - t0), dist


def muscle_inputs(
    r: Mapping[str, Any],
    slow_twitch_fraction: float = mb.OPENSIM_SLOW_TWITCH_FRACTION,
    energy: mb.EnergyModelCfg | None = None,
) -> tuple[mb.MuscleState, mb.MuscleParameters]:
    """Metabolic-model inputs ``(T, M)`` rebuilt from a rollout's recorded muscle states.

    Matches :func:`myosuite.biomechanics.metabolics.mujoco_muscle_inputs`: excitation is
    ``excitation`` clipped to ``[0, 1]``; muscle masses from
    :func:`~myosuite.biomechanics.metabolics.muscle_masses` under *energy* (the function
    the metabolic reward's index uses), with the rollout's body mass, and slow-twitch
    fractions from :func:`~myosuite.biomechanics.metabolics.slow_twitch_fractions`.
    """
    state = mb.MuscleState(
        excitation=np.clip(np.asarray(r["excitation"], float), 0.0, 1.0),
        activation=np.asarray(r["activation"], float),
        fiber_length=np.asarray(r["fiber_length"], float),
        fiber_velocity=np.asarray(r["fiber_velocity"], float),
        active_fiber_force=np.asarray(r["active_fiber_force"], float),
        passive_fiber_force=np.asarray(r["passive_fiber_force"], float),
        active_force_length=np.asarray(r["active_force_length"], float),
    )
    fmax = np.asarray(r["max_isometric_force"], float)
    lopt = np.asarray(r["optimal_fiber_length"], float)
    slow = np.full(fmax.shape, slow_twitch_fraction)
    if energy is None or energy == mb.EnergyModelCfg():
        mass = mb.muscle_mass(fmax, lopt)
    else:
        names = [str(n) for n in r["muscle_names"]]
        mass = mb.muscle_masses(names, fmax, lopt, float(r["body_mass_kg"]), energy)
        slow = mb.slow_twitch_fractions(names, energy, default=slow_twitch_fraction)
    params = mb.MuscleParameters(
        max_isometric_force=fmax,
        optimal_fiber_length=lopt,
        max_contraction_velocity=np.asarray(r["max_contraction_velocity"], float),
        slow_twitch_fraction=slow,
        mass=mass,
    )
    return state, params


def window_metabolics(
    r: Mapping[str, Any], t0: float, t1: float, distance_m: float, basal_w_per_kg: float,
    standing_w_per_kg: float, energy: mb.EnergyModelCfg | None = None,
    standing_muscle_w_per_kg: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:  # fmt: skip
    """Gross, net and muscle power [W/kg] and CoT [J/(kg m)] per model over ``(t0, t1]``.

    Sample ``k`` at time ``t`` stands for the control step ``(t - dt, t]``. ``net`` is
    gross minus the constant *standing_w_per_kg*. With *standing_muscle_w_per_kg* (per
    model, the same body's muscle power standing quietly, e.g.
    :func:`myosuite.biomechanics.standing_energetics.standing_muscle_power`),
    ``net_vs_standing`` is the walking muscle power minus it: walking minus standing,
    as net metabolic power is measured.
    """
    t = np.asarray(r["time"], float)
    dt = float(r["ctrl_dt"])
    sel = (t > t0 + 0.5 * dt) & (t <= t1 + 0.5 * dt)
    state, params = muscle_inputs(r, energy=energy)
    state = mb.MuscleState(**{k: v[sel] for k, v in vars(state).items()})
    mass = float(r["body_mass_kg"])
    out = {}
    for name, fn in MODELS.items():
        res = mb.integrate_metabolics(fn(state, params), dt, mass, distance_m,
                                      basal_w_per_kg=basal_w_per_kg,
                                      standing_w_per_kg=standing_w_per_kg)  # fmt: skip
        ok = distance_m > 0.0
        muscle = float(res.muscle_energy_j / (mass * res.duration_s))
        out[name] = {
            "gross_power_w_per_kg": float(res.gross.power_w_per_kg),
            "net_power_w_per_kg": float(res.net.power_w_per_kg),
            "muscle_power_w_per_kg": muscle,
            "gross_cot_j_per_kg_m": float(res.gross.cot_j_per_kg_m) if ok else float("nan"),
            "net_cot_j_per_kg_m": float(res.net.cot_j_per_kg_m) if ok else float("nan"),
        }  # fmt: skip
        if standing_muscle_w_per_kg is not None and name in standing_muscle_w_per_kg:
            net = muscle - float(standing_muscle_w_per_kg[name])
            out[name]["standing_muscle_power_w_per_kg"] = float(
                standing_muscle_w_per_kg[name]
            )
            out[name]["net_vs_standing_power_w_per_kg"] = net
            out[name]["net_vs_standing_cot_j_per_kg_m"] = (
                net * res.duration_s / distance_m if ok else float("nan"))  # fmt: skip
    return out


def rollout_energetics(
    r: Mapping[str, Any], skip_s: float = 1.0, basal_w_per_kg: float = 1.2,
    standing_w_per_kg: float = 1.4, energy: mb.EnergyModelCfg | None = None,
    standing_muscle_w_per_kg: Mapping[str, float] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Realised gait and metabolic cost of one rollout over its whole gait cycles.

    Args:
        r: A rollout (:func:`myosuite.biomechanics.rollout_record.load_rollout`).
        skip_s: Cycles starting earlier are dropped (start-up transient) [s].
        basal_w_per_kg: Whole-body rate added for gross power [W/kg].
        standing_w_per_kg: Rate subtracted from gross for net power [W/kg].
        energy: Energy-model options (muscle masses).
        standing_muscle_w_per_kg: Per model, the same body's muscle power standing
            quietly [W/kg], for ``net_vs_standing`` (:func:`window_metabolics`).

    Returns:
        ``window_s`` (t0, t1), ``n_cycles``, ``speed_m_s`` and ``distance_m`` (root),
        ``reference_speed_m_s`` (the clip's root over the same window),
        ``stride_frequency_hz`` (cycles per second, NaN without a cycle),
        ``leg_length_m``, ``body_mass_kg``, ``terminated``, the dimensionless
        ``v_hat`` / ``f_hat``, and per model in :data:`MODELS` the
        :func:`window_metabolics` values plus ``net_p_hat`` and ``net_c_hat``.
    """
    t0, t1, n = gait_window(r, skip_s)
    t = np.asarray(r["time"], float)
    ix, iy = root_xy_columns(r["qpos_names"])
    fwd = np.asarray(r["forward_axis"], float)
    q = np.asarray(r["qpos"], float)
    v, dist = displacement_speed(t, q[:, [ix, iy]], fwd, t0, t1)
    ref = np.asarray(r["ref_qpos"], float)
    v_ref, _ = displacement_speed(t, ref[:, [ix, iy]], fwd, t0, t1)
    cyc = np.asarray(r["gait_cycles_r"], dtype=float).reshape(-1, 2)
    cyc = cyc[cyc[:, 0] >= skip_s]
    f = float(1.0 / np.diff(cyc, axis=1).mean()) if len(cyc) else float("nan")
    leg = float(r["leg_length_m"])
    out: dict[str, Any] = {
        "window_s": [t0, t1], "n_cycles": n, "speed_m_s": v, "distance_m": dist,
        "reference_speed_m_s": v_ref, "stride_frequency_hz": f, "leg_length_m": leg,
        "body_mass_kg": float(r["body_mass_kg"]), "terminated": bool(r["terminated"]),
        "v_hat": float(dimensionless_speed(v, leg)),
        "f_hat": float(dimensionless_frequency(f, leg)),
        "basal_w_per_kg": basal_w_per_kg, "standing_w_per_kg": standing_w_per_kg,
    }  # fmt: skip
    for name, m in window_metabolics(r, t0, t1, dist, basal_w_per_kg, standing_w_per_kg,
                                     energy, standing_muscle_w_per_kg).items():  # fmt: skip
        m["net_p_hat"] = float(dimensionless_power(m["net_power_w_per_kg"], leg))
        m["net_c_hat"] = m["net_cot_j_per_kg_m"] / G
        out[name] = m
    return out


# --------------------------------------------------------------------------- population


def design(v_hat: Any, f_hat: Any) -> np.ndarray:
    """``(N, 6)`` surface features (:data:`FEATURES`)."""
    v, f = np.asarray(v_hat, float).ravel(), np.asarray(f_hat, float).ravel()
    return np.stack([np.ones_like(v), v, v * v, f, f * f, v * f], -1)


@dataclass(frozen=True)
class Surface:
    """Least-squares quadratic surface ``p_hat(v_hat, f_hat)``.

    Attributes:
        coef: ``(6,)`` coefficients of :data:`FEATURES`.
        residual_sd: Standard deviation of the fit residuals (``N - 6`` dof).
        n: Points fitted.
    """

    coef: np.ndarray
    residual_sd: float
    n: int

    def predict(self, v_hat: Any, f_hat: Any) -> np.ndarray:
        """Surface value at the given points."""
        return design(v_hat, f_hat) @ self.coef

    def slope_v(self, v_hat: Any, f_hat: Any) -> np.ndarray:
        """``d p_hat / d v_hat`` at the given points (stride frequency held)."""
        c = self.coef
        v, f = np.asarray(v_hat, float), np.asarray(f_hat, float)
        return c[1] + 2 * c[2] * v + c[5] * f


def fit_surface(v_hat: Any, f_hat: Any, y: Any) -> Surface:
    """Fit :class:`Surface` to the finite points.

    Raises:
        ValueError: With fewer finite points than features.
    """
    X, y = design(v_hat, f_hat), np.asarray(y, float).ravel()
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < len(FEATURES):
        raise ValueError(f"{ok.sum()} finite points, need {len(FEATURES)}")
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    res = y[ok] - X[ok] @ coef
    sd = float(np.sqrt((res**2).sum() / max(ok.sum() - len(FEATURES), 1)))
    return Surface(coef, sd, int(ok.sum()))


def leave_one_subject_out(
    subject: Any, v_hat: Any, f_hat: Any, y: Any
) -> dict[str, np.ndarray]:
    """Each subject's measured conditions against the surface fitted to the others.

    Returns:
        Per held-out point (finite inputs only): ``subject``, ``observed``,
        ``predicted``, ``relative_error`` ``(obs - pred) / pred`` and ``z`` (residual over
        the others' residual SD); plus ``subject_mean_relative_error``, the mean relative
        error per subject (the subject's offset from the population), keyed by
        ``subjects``.
    """
    s = np.asarray(subject).ravel()
    v, f, y = (np.asarray(a, float).ravel() for a in (v_hat, f_hat, y))
    ok = np.isfinite(v) & np.isfinite(f) & np.isfinite(y)
    keys = ("subject", "observed", "predicted", "relative_error", "z")
    out: dict[str, list] = {k: [] for k in keys}
    subs = [x for x in dict.fromkeys(s[ok])]
    means = []
    for sub in subs:
        mine = ok & (s == sub)
        surf = fit_surface(v[ok & ~mine], f[ok & ~mine], y[ok & ~mine])
        pred = surf.predict(v[mine], f[mine])
        rel = (y[mine] - pred) / pred
        out["subject"] += [sub] * int(mine.sum())
        out["observed"] += y[mine].tolist()
        out["predicted"] += pred.tolist()
        out["relative_error"] += rel.tolist()
        out["z"] += ((y[mine] - pred) / surf.residual_sd).tolist()
        means.append(float(rel.mean()))
    res = {k: np.asarray(v_) for k, v_ in out.items()}
    res["subjects"] = np.asarray(subs)
    res["subject_mean_relative_error"] = np.asarray(means)
    return res


def segment_slopes(
    subject: Any, speed_m_s: Any, cadence_offset_pct: Any, v_hat: Any, p_hat: Any,
    speeds: tuple[float, float], offset: float = 0.0,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Every subject's ``d p_hat / d v_hat`` and ``d c_hat / d v_hat`` between two belt speeds.

    Uses the rows at cadence offset *offset* and belt speeds ``speeds[0] < speeds[1]``;
    subjects missing either are left out. ``c_hat = p_hat / v_hat``.

    Returns:
        ``subjects``, ``p_slope``, ``c_slope``, ``v_hat_mid`` (segment midpoint).
    """
    s = np.asarray(subject).ravel()
    sp, off = np.asarray(speed_m_s, float), np.asarray(cadence_offset_pct, float)
    v, p = np.asarray(v_hat, float), np.asarray(p_hat, float)
    out: dict[str, list] = {
        "subjects": [],
        "p_slope": [],
        "c_slope": [],
        "v_hat_mid": [],
    }
    for sub in dict.fromkeys(s):
        pts = []
        for target in speeds:
            k = np.flatnonzero((s == sub) & np.isclose(sp, target) & np.isclose(off, offset)
                               & np.isfinite(v) & np.isfinite(p))  # fmt: skip
            pts.append(k[0] if len(k) else None)
        if None in pts:
            continue
        a, b = pts
        dv = v[b] - v[a]
        out["subjects"].append(sub)
        out["p_slope"].append(float((p[b] - p[a]) / dv))
        out["c_slope"].append(float((p[b] / v[b] - p[a] / v[a]) / dv))
        out["v_hat_mid"].append(float(0.5 * (v[a] + v[b])))
    return {k: np.asarray(x) for k, x in out.items()}


def in_hull(points: np.ndarray, hull_points: np.ndarray) -> np.ndarray:
    """Whether each ``(v_hat, f_hat)`` point lies inside the convex hull of *hull_points*."""
    from scipy.spatial import Delaunay  # noqa: PLC0415

    return (
        Delaunay(np.asarray(hull_points, float)).find_simplex(
            np.atleast_2d(np.asarray(points, float))
        )
        >= 0
    )


def percentile_of(value: float, sample: Any) -> float:
    """Percentage of the finite *sample* strictly below *value* (NaN for a NaN value)."""
    x = np.asarray(sample, float)
    x = x[np.isfinite(x)]
    if not np.isfinite(value) or not len(x):
        return float("nan")
    return float((x < value).mean() * 100.0)


def compare_point(
    v_hat: float, f_hat: float, p_hat: float, leg_length_m: float, speed_m_s: float,
    surface: Surface, loo: Mapping[str, np.ndarray],
) -> dict[str, float]:  # fmt: skip
    """One model point against the population surface and the held-out-subject ceiling.

    Returns:
        ``human_p_hat`` (surface), ``human_net_power_w_per_kg`` and
        ``human_net_cot_j_per_kg_m`` (converted with the model's leg length and speed),
        ``human_sd_w_per_kg`` (surface residual SD, converted), ``relative_error``
        ``(model - human) / human``, ``z`` (over the residual SD), and
        ``abs_error_percentile``: where ``|relative_error|`` falls among the held-out
        subjects' ``|relative_error|`` (100 = farther than every person).
    """
    hp = float(surface.predict(v_hat, f_hat)[0])
    rel = (p_hat - hp) / hp
    h_w = float(power_from_dimensionless(hp, leg_length_m))
    return {
        "human_p_hat": hp, "human_net_power_w_per_kg": h_w,
        "human_net_cot_j_per_kg_m": h_w / speed_m_s if speed_m_s > 0 else float("nan"),
        "human_sd_w_per_kg": float(power_from_dimensionless(surface.residual_sd, leg_length_m)),
        "relative_error": rel, "z": (p_hat - hp) / surface.residual_sd,
        "abs_error_percentile": percentile_of(abs(rel), np.abs(loo["relative_error"])),
    }  # fmt: skip


def linear_slope(x: Any, y: Any) -> dict[str, float]:
    """Least-squares slope of *y* on *x*, its standard error, and the count (finite pairs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) <= 0:
        return {"slope": float("nan"), "se": float("nan"), "n": int(len(x)),
                "x_range": [float(x.min()), float(x.max())] if len(x) else []}  # fmt: skip
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    se = (float(np.sqrt((res**2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum()))
          if len(x) > 2 else float("nan"))  # fmt: skip
    return {"slope": float(b), "se": se, "n": int(len(x)),
            "x_range": [float(x.min()), float(x.max())]}  # fmt: skip
