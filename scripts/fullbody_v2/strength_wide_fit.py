#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit wide strength variants to torque-angle, torque-velocity and passive data.

Starts from an existing variant (``ref_male_rigid`` / ``ref_male_elastic``) and
refits the leg groups only; every other group keeps the base variant's value.
Per leg group (:data:`LEG_GROUPS`):

* ``F``: peak-force multiplier ``log k_g = log R + F_g`` around one fitted leg
  scale ``R`` (:class:`Layout`), totals kept within :data:`FORCE_TOTAL_BOUNDS`;
* ``s``: tendon slack shift in optimal fibre lengths (:data:`SLACK_BOUND`);
* ``d`` (elastic only): passive fibre strain shift (:data:`PASSIVE_BOUND`);
* ``v`` (rigid only, one for the leg): max-velocity factor (:data:`VELOCITY_BOUNDS`).

Elastic max-velocity factors are chosen afterwards per group on a grid with the
fibre ODE (``velocity`` subcommand), because the static evaluator cannot move
the fibre.

Data: :mod:`myosuite.biomechanics.joint_moment_refs` points of the reference
group, normalised to the reference person. Whole studies are held out
(:func:`held_out`). Efforts enter as log-ratio residuals (``sigma``
:data:`SIGMA_EFFORT`), passive moments as absolute residuals
(:data:`SIGMA_PASSIVE_NM`); each curve weighs as one point.

Subcommands: ``fit``, ``velocity``, ``write``. Run with ``python -I``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from myosuite.biomechanics import cmaes_calibration as cc  # noqa: E402
from myosuite.biomechanics import joint_moment_curves as jc  # noqa: E402
from myosuite.biomechanics import joint_moment_refs as jr  # noqa: E402
from myosuite.biomechanics.cmaes import CMAESConfig, minimize  # noqa: E402
from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: E402
from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: E402
from myosuite.physics import elastic_muscle as em  # noqa: E402

LEG_GROUPS = (
    "Ankle-Dorsiflexor",
    "Ankle-Plantarflexor",
    "Hip-Abductor",
    "Hip-Adductor",
    "Hip-Extensor",
    "Hip-Flexor",
    "Hip-Lateral-Rotator",
    "Knee-Extensor",
    "Thigh-Hamstring",
)
"""Fitted groups (myo_sim functional groups of the leg)."""

VELOCITY_GROUPS = {
    "ankle_plantarflexion": "Ankle-Plantarflexor",
    "ankle_dorsiflexion": "Ankle-Dorsiflexor",
    "knee_extension": "Knee-Extensor",
    "knee_flexion": "Thigh-Hamstring",
    "hip_extension": "Hip-Extensor",
    "hip_flexion": "Hip-Flexor",
}
"""Elastic speed grid: the action whose isokinetic data set each group's factor."""

FORCE_TOTAL_BOUNDS = (0.25, 1.67)
"""Total multiplier on Rajagopal F0 (60 N/cm^2): 15-100 N/cm^2 specific tension."""
SLACK_BOUND = 0.3
"""|tendon slack shift| [optimal fibre lengths]."""
PASSIVE_BOUND = 0.2
"""|passive strain shift| [normalised fibre length]: onset 0.8-1.2 l_opt."""
VELOCITY_BOUNDS = (0.4, 1.5)
"""Max-velocity factor (base 10 optimal lengths/s: 4-15 l_opt/s)."""
VELOCITY_GRID = (0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5)
"""Elastic max-velocity factors tried per group."""
PRIOR = {"region": 1.0, "force": 0.35, "slack": 0.1, "passive": 0.1, "velocity": 0.3}
"""Prior standard deviations: log leg scale, log group deviation from it (a
shared specific tension, about +-40 % per group), slack shift, passive shift,
log velocity factor."""
GROUP_SPREAD_BOUND = 4.0
"""A group's multiplier stays within this factor of the leg scale."""
SIGMA_EFFORT = 0.2
"""Log-ratio noise of a maximal effort (between-study spread of young men)."""
SIGMA_PASSIVE_NM = 5.0
"""Noise of a passive moment [N m]."""
HOLDOUT_MOD = 4
"""A study is held out when its sha256 is 0 mod this (about a quarter)."""
GRID_STEP_DEG = 2.0
"""Sweep step for peak-over-movement points [deg]."""


def held_out(study: str) -> bool:
    """Whether a study is in the held-out set (deterministic in its name)."""
    return int(hashlib.sha256(study.encode()).hexdigest(), 16) % HOLDOUT_MOD == 0


def usable(p: jr.MomentPoint) -> bool:
    """Reference-group point with a torque the objective can use."""
    if not jr.is_reference_group(p.group, passive=p.kind == "passive"):
        return False
    if p.angle_deg is None and not _is_peak(p):
        return False
    return p.kind == "passive" or p.torque_nm * p.effort_sign > 0


def _condition(p: jr.MomentPoint) -> jc.Condition:
    measure = (
        "passive"
        if p.kind == "passive"
        else ("active" if p.measure == "active" else "total")
    )
    return jc.Condition.make(
        p.action, p.joint, p.posture_deg, p.velocity_deg_s, measure
    )


def _is_peak(p: jr.MomentPoint) -> bool:
    return p.measure in ("peak", "peak_angle")


@dataclasses.dataclass
class Rows:
    """Stacked dynamometer samples of many conditions (numpy, float64).

    ``S`` rows, ``M`` muscles (every muscle with a moment arm in some row).
    """

    names: tuple[str, ...]
    elastic: np.ndarray
    gainprm: np.ndarray
    biasprm: np.ndarray
    lengthrange: np.ndarray
    dynprm: np.ndarray
    arm: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    activation: np.ndarray
    fixed: np.ndarray
    direction: np.ndarray
    active_only: np.ndarray
    point_rows: list[list[int]]
    points: list[int]


def build_rows(
    model: mujoco.MjModel, points: list[jr.MomentPoint], idx: list[int]
) -> Rows:
    """Samples of the points *idx*: one row per angle point, a sweep grid per peak."""
    by_cond: dict[jc.Condition, list[int]] = defaultdict(list)
    for i in idx:
        by_cond[_condition(points[i])].append(i)
    all_muscles = tuple(
        model.actuator(int(a)).name for a in np.flatnonzero(cc.muscle_mask(model))
    )
    parts, point_rows, order = [], {}, []
    offset = 0
    for cond, members in sorted(by_cond.items(), key=lambda kv: str(kv[0])):
        angled = sorted(
            {points[i].angle_deg for i in members if not _is_peak(points[i])}
        )
        peak = any(_is_peak(points[i]) for i in members)
        grid = []
        if peak:
            a = jc.sweep_angles(model, cond, step_deg=GRID_STEP_DEG)
            grid = list(a[int(jc.PEAK_SKIP_FRACTION * len(a)) :])
        angles = list(angled) + grid
        proto = cc.Protocol(
            samples=tuple(jc.samples(cond, angles)),
            include_joint_passive=cond.measure != "active",
            active_only=cond.measure == "active",
            muscles=all_muscles,
        )
        g = cc.probe_protocol(model, proto, min_arm=0.0)
        act = g.activation if cond.measure != "passive" else np.zeros_like(g.activation)
        parts.append((g, act, cond))
        pos = {a: offset + k for k, a in enumerate(angled)}
        grid_rows = list(range(offset + len(angled), offset + len(angles)))
        for i in members:
            point_rows[i] = (
                grid_rows if _is_peak(points[i]) else [pos[points[i].angle_deg]]
            )
            order.append(i)
        offset += len(angles)
    arm = np.concatenate([g.arm for g, _, _ in parts])
    keep = np.abs(arm).max(axis=0) >= 1e-6
    g0 = parts[0][0]

    def cat(attr: str) -> np.ndarray:
        return np.concatenate([getattr(g, attr)[:, keep] for g, _, _ in parts])

    return Rows(
        names=tuple(n for n, k in zip(g0.names, keep, strict=True) if k),
        elastic=g0.elastic[keep],
        gainprm=g0.gainprm[keep],
        biasprm=g0.biasprm[keep],
        lengthrange=g0.lengthrange[keep],
        dynprm=g0.dynprm[keep],
        arm=arm[:, keep],
        length=cat("length"),
        velocity=cat("velocity"),
        activation=np.concatenate([a[:, keep] for _, a, _ in parts]),
        fixed=np.concatenate([g.fixed for g, _, _ in parts]),
        direction=np.concatenate([g.directions for g, _, _ in parts]),
        active_only=np.concatenate(
            [np.full(g.n_samples, c.measure == "active") for g, _, c in parts]
        ),
        point_rows=[point_rows[i] for i in order],
        points=order,
    )


@dataclasses.dataclass(frozen=True)
class Layout:
    """Parameter vector ``z`` (prior-whitened): ``[R, F_g, s_g, (d_g), (v)]``.

    ``log k_g = log R + F_g``: one leg scale ``R`` (prior around the base
    variant's leg scale) and group deviations ``F_g`` (prior ``N(0, PRIOR
    ["force"]^2)``), so groups share one specific tension unless the data say
    otherwise. ``k_g`` is the total multiplier; the model already carries the base
    variant's ``base_log_force``.
    """

    groups: tuple[str, ...]
    elastic: bool
    base_log_force: tuple[float, ...]
    base_log_scale: float

    @property
    def size(self) -> int:
        """Number of parameters."""
        G = len(self.groups)
        return 1 + (3 * G if self.elastic else 2 * G + 1)

    def total_log_force(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, G)`` log total multipliers."""
        G = len(self.groups)
        return (
            self.base_log_scale
            + z[:, :1] * PRIOR["region"]
            + z[:, 1 : 1 + G] * PRIOR["force"]
        )

    def split(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Natural parameters of ``(B, P)`` whitened ones (log force relative to the base)."""
        G = len(self.groups)
        base = torch.as_tensor(self.base_log_force, dtype=z.dtype)
        out = {
            "log_force": self.total_log_force(z) - base,
            "slack": z[:, 1 + G : 1 + 2 * G] * PRIOR["slack"],
        }
        if self.elastic:
            out["passive"] = z[:, 1 + 2 * G : 1 + 3 * G] * PRIOR["passive"]
        else:
            out["log_velocity"] = z[:, 1 + 2 * G : 2 + 2 * G] * PRIOR["velocity"]
        return out

    def start(self) -> torch.Tensor:
        """Whitened parameters of the base variant."""
        z = torch.zeros(self.size, dtype=torch.float64)
        dev = (
            torch.as_tensor(self.base_log_force, dtype=torch.float64)
            - self.base_log_scale
        )
        z[1 : 1 + len(self.groups)] = dev / PRIOR["force"]
        return z

    def penalty(self, z: torch.Tensor) -> torch.Tensor:
        """``(B,)`` penalty on totals outside :data:`FORCE_TOTAL_BOUNDS`."""
        t = self.total_log_force(z)
        lo, hi = (math.log(b) for b in FORCE_TOTAL_BOUNDS)
        out = (lo - t).clamp_min(0) + (t - hi).clamp_min(0)
        return 0.5 * ((out / 0.02) ** 2).sum(-1)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Whitened lower and upper bounds."""
        lo = [(math.log(FORCE_TOTAL_BOUNDS[0]) - self.base_log_scale) / PRIOR["region"]]
        hi = [(math.log(FORCE_TOTAL_BOUNDS[1]) - self.base_log_scale) / PRIOR["region"]]
        lo += [-math.log(GROUP_SPREAD_BOUND) / PRIOR["force"]] * len(self.groups)
        hi += [math.log(GROUP_SPREAD_BOUND) / PRIOR["force"]] * len(self.groups)
        lo += [-SLACK_BOUND / PRIOR["slack"]] * len(self.groups)
        hi += [SLACK_BOUND / PRIOR["slack"]] * len(self.groups)
        if self.elastic:
            lo += [-PASSIVE_BOUND / PRIOR["passive"]] * len(self.groups)
            hi += [PASSIVE_BOUND / PRIOR["passive"]] * len(self.groups)
        else:
            lo.append(math.log(VELOCITY_BOUNDS[0]) / PRIOR["velocity"])
            hi.append(math.log(VELOCITY_BOUNDS[1]) / PRIOR["velocity"])
        return np.array(lo), np.array(hi)


class WideEvaluator:
    """Model values of the points of :class:`Rows` for batches of parameters (torch)."""

    def __init__(self, rows: Rows, layout: Layout, chunk: int = 2**24) -> None:
        self.rows, self.layout, self.chunk = rows, layout, chunk
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
        r = rows
        gid = np.array(
            [
                layout.groups.index(sv.strength_group(n)[1])
                if sv.strength_group(n)[1] in layout.groups
                else -1
                for n in r.names
            ]
        )
        onehot = np.zeros((len(r.names), len(layout.groups)))
        onehot[gid >= 0, gid[gid >= 0]] = 1.0
        self.map = t(onehot)
        self.leg = t((gid >= 0).astype(float))
        self.nat = torch.as_tensor(np.flatnonzero(~r.elastic))
        self.ela = torch.as_tensor(np.flatnonzero(r.elastic))
        self.arm, self.length, self.velocity = t(r.arm), t(r.length), t(r.velocity)
        self.act, self.fixed, self.direction = (
            t(r.activation),
            t(r.fixed),
            t(r.direction),
        )
        self.active_rows = torch.as_tensor(np.flatnonzero(r.active_only))
        self.gainprm, self.biasprm, self.lr = (
            t(r.gainprm),
            t(r.biasprm),
            t(r.lengthrange),
        )
        rng = self.gainprm[:, 1] - self.gainprm[:, 0]
        self.L0 = (self.lr[:, 1] - self.lr[:, 0]) / rng
        self.ela_params = (
            em.ElasticMuscleParams.from_prm(
                r.dynprm[r.elastic], r.gainprm[r.elastic], r.biasprm[r.elastic]
            )
            if r.elastic.any()
            else None
        )
        K = max(len(x) for x in r.point_rows)
        self.pidx = torch.zeros(len(r.point_rows), K, dtype=torch.long)
        self.pmask = torch.zeros(len(r.point_rows), K, dtype=torch.bool)
        for k, rr in enumerate(r.point_rows):
            self.pidx[k, : len(rr)] = torch.as_tensor(rr)
            self.pmask[k, : len(rr)] = True

    def per_muscle(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-muscle ``(B, M)`` force factor, slack, passive shift, velocity factor."""
        p = self.layout.split(z)
        B, M = z.shape[0], self.map.shape[0]
        out = {
            "force": torch.exp(p["log_force"] @ self.map.T),
            "slack": p["slack"] @ self.map.T,
            "passive": p["passive"] @ self.map.T
            if "passive" in p
            else torch.zeros(B, M, dtype=z.dtype),
        }
        lv = p.get("log_velocity")
        out["velocity"] = (
            torch.exp(lv * self.leg[None])
            if lv is not None
            else torch.ones(B, M, dtype=z.dtype)
        )
        return out

    def _muscle_torque(
        self, q: dict[str, torch.Tensor], rows: torch.Tensor | slice, act: torch.Tensor
    ) -> torch.Tensor:
        B = q["force"].shape[0]
        arm = self.arm[rows]
        T = torch.zeros(B, arm.shape[0], arm.shape[1], dtype=torch.float64)
        if self.nat.numel():
            i = self.nat
            gp = self.gainprm[i].expand(B, 1, -1, -1).clone()
            gp[..., 6] = gp[..., 6] * q["velocity"][:, None, i]
            lr = self.lr[i] + (q["slack"][:, i] * self.L0[i])[:, None, :, None]
            T[:, :, i] = cc.native_tension(
                self.length[rows][:, i],
                self.velocity[rows][:, i],
                act[:, i],
                gp,
                self.biasprm[i],
                lr,
                q["force"][:, None, i],
                torch.ones(1, dtype=torch.float64),
            )
        if self.ela.numel():
            i = self.ela
            T[:, :, i] = cc.elastic_tension(
                self.length[rows][:, i][None],
                act[:, i][None],
                self.ela_params,
                q["force"][:, None, i],
                torch.ones(B, 1, i.numel(), dtype=torch.float64),
                slack_shift=q["slack"][:, None, i],
                passive_shift=q["passive"][:, None, i],
            )
        return (T * arm).sum(-1)

    def row_torque(self, z: torch.Tensor) -> torch.Tensor:
        """Torque ``(B, S)`` along each row's effort direction [N m]."""
        q = self.per_muscle(z)
        out = self._muscle_torque(q, slice(None), self.act) + self.fixed
        if self.active_rows.numel():
            a = self.active_rows
            out[:, a] -= self._muscle_torque(q, a, torch.zeros_like(self.act[a]))
        return out * self.direction

    @torch.no_grad()
    def values(self, z: torch.Tensor) -> torch.Tensor:
        """Model value ``(B, N)`` of every point (row value, or max over its sweep)."""
        z = torch.as_tensor(z, dtype=torch.float64).reshape(-1, self.layout.size)
        S, M = self.arm.shape
        step = max(1, self.chunk // (S * M))
        parts = []
        for b in range(0, z.shape[0], step):
            tq = self.row_torque(z[b : b + step])
            v = tq[:, self.pidx].masked_fill(~self.pmask, -math.inf).amax(-1)
            parts.append(v)
        return torch.cat(parts)


@dataclasses.dataclass
class Objective:
    """Weighted residuals of point values against the normalised data."""

    target: torch.Tensor
    passive: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def make(
        cls, points: list[jr.MomentPoint], order: list[int], fit: np.ndarray
    ) -> Objective:
        """Targets of the points *order*; weights 1/n per curve where *fit*, else 0."""
        tgt = np.array([points[i].scaled() * points[i].effort_sign for i in order])
        pas = np.array([points[i].kind == "passive" for i in order])
        n_curve: dict[str, int] = defaultdict(int)
        for k, i in enumerate(order):
            if fit[k]:
                n_curve[points[i].curve] += 1
        w = np.array(
            [
                1.0 / n_curve[points[i].curve] if fit[k] else 0.0
                for k, i in enumerate(order)
            ]
        )
        t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
        return cls(t(tgt), torch.as_tensor(pas), t(w))

    def residuals(self, values: torch.Tensor) -> torch.Tensor:
        """``(B, N)`` whitened residuals."""
        floor = 0.05 * self.target.abs()
        eff = (
            torch.log(torch.maximum(values, floor)) - torch.log(self.target.abs())
        ) / SIGMA_EFFORT
        pas = (values - self.target) / SIGMA_PASSIVE_NM
        return torch.where(self.passive, pas, eff)

    def __call__(self, values: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Negative log posterior ``(B,)``."""
        r = self.residuals(values)
        return 0.5 * (self.weight * r * r).sum(-1) + 0.5 * (z * z).sum(-1)


def summary(
    points: list[jr.MomentPoint], order: list[int], values: np.ndarray, mask: np.ndarray
) -> dict[str, dict[str, float]]:
    """Per action: RMS log error of efforts (or RMS and mean error [N m] of passive)."""
    acc: dict[str, list[float]] = defaultdict(list)
    for k, i in enumerate(order):
        if not mask[k]:
            continue
        p = points[i]
        if p.kind == "passive":
            acc[f"passive:{p.joint}"].append(values[k] - p.scaled())
        else:
            d = p.scaled() * p.effort_sign
            acc[p.action].append(math.log(max(values[k], 0.05 * d) / d))
    out = {}
    for key, e in sorted(acc.items()):
        a = np.asarray(e)
        out[key] = {
            "n": int(a.size),
            "rms": float(np.sqrt(np.mean(a * a))),
            "mean": float(a.mean()),
            "unit": "N m" if key.startswith("passive") else "log",
        }
    return out


def builder_check(
    name: str,
    record: dict[str, Any],
    points: list[jr.MomentPoint],
    order: list[int],
    values: np.ndarray,
    n: int = 400,
) -> dict[str, float]:
    """Max difference between the fit evaluator and the built variant (MuJoCo / ODE path)."""
    from strength_wide import evaluate_model  # noqa: PLC0415

    tmp = _variants_file({name: record})
    model = em.compile_spec(
        build_fullbody_v2_spec(sv.strength_variant(name, body_cfg(record), path=tmp))
    )
    rng = np.random.default_rng(0)
    pick = sorted(
        rng.choice(len(order), size=min(n, len(order)), replace=False).tolist()
    )
    idx = [order[k] for k in pick]
    ev = np.asarray(evaluate_model(model, points, idx)["model_value_nm"])
    got = ev[idx]
    want = values[pick]
    peak = np.array([_is_peak(points[i]) for i in idx])
    diff = np.abs(got - want)
    return {
        "points": len(idx),
        "max_abs_nm_angle_points": float(diff[~peak].max()) if (~peak).any() else 0.0,
        "max_abs_nm_peak_points": float(diff[peak].max()) if peak.any() else 0.0,
        "max_rel_peak_points": float((diff[peak] / np.abs(want[peak])).max())
        if peak.any()
        else 0.0,
    }


def _base_force(record: dict[str, Any]) -> dict[str, float]:
    return {g: float(record["group_multipliers"][g]) for g in LEG_GROUPS}


def body_cfg(record: dict[str, Any]) -> Any:
    """Body a (wide) record is built on: its tendon model plus any recorded toggles."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    toggles = record.get("wide_fit", {}).get("body_toggles", {})
    return FullbodyV2SpecConfig.rigid(
        enable_elastic_muscles=bool(record["base_config"]["enable_elastic_muscles"]),
        **toggles,
    )


def cmd_fit(args: argparse.Namespace) -> int:
    """Fit force, slack and passive/velocity parameters; write the record."""
    t0 = time.perf_counter()
    base = copy.deepcopy(sv.load_strength_variants()["variants"][args.base])
    toggles = json.loads(args.body_toggles) if args.body_toggles else {}
    base.setdefault("wide_fit", {})["body_toggles"] = toggles
    elastic = bool(base["base_config"]["enable_elastic_muscles"])
    model = em.compile_spec(
        build_fullbody_v2_spec(sv.strength_variant(args.base, body_cfg(base)))
    )
    points = jr.all_points()
    idx = [
        i
        for i, p in enumerate(points)
        if usable(p) and not (elastic and p.velocity_deg_s != 0.0)
    ]
    rows = build_rows(model, points, idx)
    print(
        f"{len(idx)} points, {rows.arm.shape} rows x muscles, {time.perf_counter() - t0:.0f} s",
        flush=True,
    )
    bf = _base_force(base)
    layout = Layout(
        LEG_GROUPS,
        elastic,
        tuple(math.log(bf[g]) for g in LEG_GROUPS),
        math.log(float(base["region_scales"]["leg"])),
    )
    ev = WideEvaluator(rows, layout)
    fit_mask = np.array([not held_out(points[i].study) for i in rows.points])
    obj = Objective.make(points, rows.points, fit_mask)
    lo, hi = layout.bounds()
    calls = [0]

    def fn(z: torch.Tensor) -> torch.Tensor:
        f = obj(ev.values(z), z) + layout.penalty(z)
        calls[0] += 1
        if calls[0] % 25 == 0:
            print(
                f"  gen {calls[0]} best {float(f.min()):.2f} {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
        return f

    z0 = layout.start()
    f0 = float(fn(z0[None])[0])
    res = minimize(
        fn,
        z0,
        CMAESConfig(
            popsize=args.popsize,
            sigma0=0.5,
            max_evals=args.max_evals,
            lower=tuple(lo),
            upper=tuple(hi),
            seed=args.seed,
        ),
    )
    z = res.x[None]
    v0 = ev.values(z0[None])[0].numpy()
    v1 = ev.values(z)[0].numpy()
    p = {k: x[0].numpy() for k, x in layout.split(z).items()}
    record = copy.deepcopy(base)
    for key in (
        "fit",
        "heldout",
        "identifiability",
        "floored_groups",
        "unconstrained_groups",
        "pinned_parameters",
        "opensim_leg_parity",
    ):
        record.pop(key, None)
    gm = dict(record["group_multipliers"])
    for k, g in enumerate(LEG_GROUPS):
        gm[g] = bf[g] * float(math.exp(p["log_force"][k]))
    record["group_multipliers"] = gm
    record["region_scales"] = dict(record["region_scales"])
    record["region_scales"]["leg"] = float(
        math.exp(layout.base_log_scale + float(z[0, 0]) * PRIOR["region"])
    )
    record["slack_shifts"] = {g: float(p["slack"][k]) for k, g in enumerate(LEG_GROUPS)}
    if elastic:
        record["passive_strain_shifts"] = {
            g: float(p["passive"][k]) for k, g in enumerate(LEG_GROUPS)
        }
    else:
        kv = float(math.exp(p["log_velocity"][0]))
        record["velocity_factors"] = {g: kv for g in LEG_GROUPS}
    studies = sorted({points[i].study for i in idx})
    record["wide_fit"] = {
        "derived_from": args.base,
        "body_toggles": toggles,
        "objective_initial": f0,
        "objective": float(res.f),
        "evals": int(res.evals),
        "stop": res.stop,
        "points": int(fit_mask.sum()),
        "heldout_points": int((~fit_mask).sum()),
        "heldout_studies": [s for s in studies if held_out(s)],
        "fit_studies": len([s for s in studies if not held_out(s)]),
        "before": {
            "fit": summary(points, rows.points, v0, fit_mask),
            "heldout": summary(points, rows.points, v0, ~fit_mask),
        },
        "after": {
            "fit": summary(points, rows.points, v1, fit_mask),
            "heldout": summary(points, rows.points, v1, ~fit_mask),
        },
        "dynamic_points_excluded": elastic,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"fit_{args.name}.json").write_text(
        json.dumps({"name": args.name, "record": record}, indent=1)
    )
    record["wide_fit"]["builder_check"] = builder_check(
        args.name, record, points, rows.points, v1
    )
    record["wide_fit"]["wall_s"] = time.perf_counter() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"fit_{args.name}.json").write_text(
        json.dumps({"name": args.name, "record": record}, indent=1)
    )
    print(json.dumps(record["wide_fit"], indent=1)[:6000], flush=True)
    print(f"group_multipliers: { {g: round(gm[g], 4) for g in LEG_GROUPS} }")
    print(f"slack: {record['slack_shifts']}")
    print(
        f"passive: {record.get('passive_strain_shifts')} velocity: {record.get('velocity_factors')}"
    )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Rerun :func:`builder_check` of a fit record (the fit evaluator rebuilt from it)."""
    fitted = json.loads(args.fit_json.read_text())
    name, record = fitted["name"], fitted["record"]
    base = copy.deepcopy(
        sv.load_strength_variants()["variants"][record["wide_fit"]["derived_from"]]
    )
    base.setdefault("wide_fit", {})["body_toggles"] = record["wide_fit"].get(
        "body_toggles", {}
    )
    elastic = bool(base["base_config"]["enable_elastic_muscles"])
    model = em.compile_spec(
        build_fullbody_v2_spec(
            sv.strength_variant(record["wide_fit"]["derived_from"], body_cfg(base))
        )
    )
    points = jr.all_points()
    idx = [
        i
        for i, p in enumerate(points)
        if usable(p) and not (elastic and p.velocity_deg_s != 0.0)
    ]
    rng = np.random.default_rng(1)
    idx = sorted(rng.choice(idx, size=min(400, len(idx)), replace=False).tolist())
    rows = build_rows(model, points, idx)
    bf = _base_force(base)
    layout = Layout(
        LEG_GROUPS,
        elastic,
        tuple(math.log(bf[g]) for g in LEG_GROUPS),
        math.log(float(base["region_scales"]["leg"])),
    )
    G = len(LEG_GROUPS)
    z = torch.zeros(1, layout.size, dtype=torch.float64)
    log_r = math.log(record["region_scales"]["leg"])
    z[0, 0] = (log_r - layout.base_log_scale) / PRIOR["region"]
    for k, g in enumerate(LEG_GROUPS):
        z[0, 1 + k] = (math.log(record["group_multipliers"][g]) - log_r) / PRIOR[
            "force"
        ]
        z[0, 1 + G + k] = record["slack_shifts"][g] / PRIOR["slack"]
        if elastic:
            z[0, 1 + 2 * G + k] = record["passive_strain_shifts"][g] / PRIOR["passive"]
    if not elastic:
        z[0, 1 + 2 * G] = (
            math.log(record["velocity_factors"][LEG_GROUPS[0]]) / PRIOR["velocity"]
        )
    values = WideEvaluator(rows, layout).values(z)[0].numpy()
    out = builder_check(name, record, points, rows.points, values, n=len(rows.points))
    record["wide_fit"]["builder_check"] = out
    args.fit_json.write_text(json.dumps({"name": name, "record": record}, indent=1))
    print(out)
    return 0


def _variants_file(
    records: dict[str, dict[str, Any]], path: Path | None = None
) -> Path:
    """A variants file: the shipped one plus *records* (written to *path* or a temp file)."""
    text = sv.VARIANTS_JSON.read_text()
    data = json.loads(text)
    for name, rec in records.items():
        if name in data["variants"] and not name.endswith(
            ("_wide_rigid", "_wide_elastic")
        ):
            raise ValueError(f"refusing to replace shipped variant {name!r}")
        data["variants"][name] = rec
    out = json.dumps(data, indent=1) + "\n"
    old = json.loads(text)["variants"]
    new = json.loads(out)["variants"]
    for name, rec in old.items():
        if name in records:
            continue
        if json.dumps(new[name], indent=1) != json.dumps(rec, indent=1):
            raise AssertionError(f"variant {name!r} would change")
    if path is None:
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        path = Path(f.name)
        f.close()
    path.write_text(out)
    return path


def cmd_velocity(args: argparse.Namespace) -> int:
    """Grid an elastic group's max-velocity factor on the fit studies' isokinetic data."""
    from strength_wide import evaluate_model  # noqa: PLC0415
    from strength_wide_analysis import velocity_metrics  # noqa: PLC0415

    fitted = json.loads(args.fit_json.read_text())
    name, record = fitted["name"], fitted["record"]
    tmp = _variants_file({name: record})
    base_model = em.compile_spec(
        build_fullbody_v2_spec(sv.strength_variant(name, body_cfg(record), path=tmp))
    )
    points = jr.all_points()
    recs = [
        {"index": i, **dataclasses.asdict(p), "scaled_nm": p.scaled()}
        for i, p in enumerate(points)
    ]
    group = VELOCITY_GROUPS[args.action]
    idx = [
        i
        for i, p in enumerate(points)
        if p.action == args.action and usable(p) and p.kind != "passive"
    ]
    elastic = em.elastic_actuator_mask(base_model)
    cols = [
        a
        for a in range(base_model.nu)
        if elastic[a] and sv.strength_group(base_model.actuator(a).name)[1] == group
    ]
    out = {"action": args.action, "group": group, "grid": []}
    for k in VELOCITY_GRID:
        model = copy.deepcopy(base_model)
        model.actuator_gainprm[cols, 4] *= k
        ev = evaluate_model(model, points, idx)
        res = {}
        for split, use in (
            ("fit", {i for i in idx if not held_out(points[i].study)}),
            ("heldout", {i for i in idx if held_out(points[i].study)}),
        ):
            vm = velocity_metrics(recs, ev, use).get(args.action, [])
            e = np.array([r["velocity_log_err"] for r in vm])
            res[split] = {
                "n": int(e.size),
                "rms": float(np.sqrt(np.mean(e * e))) if e.size else None,
                "mean": float(e.mean()) if e.size else None,
            }
        e_fit = res["fit"]
        loss = (
            0.5 * e_fit["n"] * (e_fit["rms"] / SIGMA_EFFORT) ** 2 if e_fit["n"] else 0.0
        ) + 0.5 * (math.log(k) / PRIOR["velocity"]) ** 2
        out["grid"].append({"factor": k, "loss": loss, **res})
        print(json.dumps(out["grid"][-1]), flush=True)
    best = min(out["grid"], key=lambda r: r["loss"])
    out["best"] = best["factor"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"velocity_{name}_{args.action}.json").write_text(
        json.dumps(out, indent=1)
    )
    print(f"best {group}: {best['factor']}")
    return 0


def cmd_write(args: argparse.Namespace) -> int:
    """Merge fits (and elastic velocity grids) into a variants file."""
    from make_strength_variants import manifest_entries  # noqa: PLC0415

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: PLC0415

    refs = [
        biomech_refs_path(p)
        for p in (
            jr.CHEN_CSV,
            jr.HUSSAIN_CSV,
            jr.SILDER_CSV,
            Path("joint_strength/anderson2007/anderson2007_coefficients.csv"),
        )
    ]
    records = {}
    for f in args.fit_json:
        fitted = json.loads(f.read_text())
        name, rec = fitted["name"], fitted["record"]
        if rec["base_config"]["enable_elastic_muscles"]:
            kv = {g: 1.0 for g in LEG_GROUPS}
            grids = {}
            for v in sorted(f.parent.glob(f"velocity_{name}_*.json")):
                d = json.loads(v.read_text())
                kv[d["group"]] = float(d["best"])
                grids[d["group"]] = d["grid"]
            rec["velocity_factors"] = kv
            rec["wide_fit"]["velocity_grid"] = grids
        rec["references"] = manifest_entries(refs)
        records[name] = rec
    path = _variants_file(records, args.variants_json)
    print(f"wrote {path} with {sorted(records)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--base", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--popsize", type=int, default=24)
    f.add_argument("--max-evals", type=int, default=6000)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--body-toggles", default="", help="JSON of extra builder toggles")
    f.set_defaults(fn=cmd_fit)
    v = sub.add_parser("velocity")
    v.add_argument("--fit-json", type=Path, required=True)
    v.add_argument("--action", required=True, choices=sorted(VELOCITY_GROUPS))
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(fn=cmd_velocity)
    c = sub.add_parser("check")
    c.add_argument("--fit-json", type=Path, required=True)
    c.set_defaults(fn=cmd_check)
    w = sub.add_parser("write")
    w.add_argument("--fit-json", type=Path, nargs="+", required=True)
    w.add_argument("--variants-json", type=Path, required=True)
    w.set_defaults(fn=cmd_write)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
