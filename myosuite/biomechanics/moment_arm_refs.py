# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Leg-muscle moment arms of a full-body model against measured moment-arm curves.

The measured curves are the compilation of Chen and Franklin (2025), "Muscle moment
arm-joint angle relations in the hip, knee, and ankle: a visualization of datasets",
Ann Biomed Eng 53(8):1757-1776, doi:10.1007/s10439-025-03735-w (data:
doi:10.6084/m9.figshare.26018563, CC BY 4.0). They are not distributed with
MyoSuite; :func:`load_measured_curves` reads the flattened table
``moment_arms/chen2025/chen2025_moment_arms_long.csv`` under
``$MYOSUITE_BIOMECH_REFS`` (one row per point: primary and secondary joint angle in
degrees, moment arm in mm).

Conventions (those of the compilation): the moment arm is about the *primary*
degree of freedom and is positive when the muscle moves the joint in that DoF's
positive direction (hip flexion, adduction and internal rotation; knee flexion;
ankle dorsiflexion and inversion). The model value is ``r = -dL/dtheta`` with the
coupled joints following (:class:`~myosuite.biomechanics.fullbody_parity.KinematicProbe`).
The model joints use the same signs (checked on tibialis anterior, soleus,
tibialis posterior, peroneus longus, adductor longus and piriformis), so every
:data:`DOF_MAP` sign is ``+1``.

The model is posed with the primary joint at the measured angle, the secondary joint
at the measured value where the dataset gives one, and every other joint at zero.
Postures the study used but the compilation does not record are therefore zero.
"""

from __future__ import annotations

import csv
import dataclasses
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

from myosuite.biomechanics import fullbody_parity as fp

CHEN2025_CSV = Path("moment_arms") / "chen2025" / "chen2025_moment_arms_long.csv"
"""The flattened compilation, relative to ``$MYOSUITE_BIOMECH_REFS``."""


@dataclasses.dataclass(frozen=True)
class DofMatch:
    """A degree of freedom of the compilation and the model joint that carries it.

    Attributes:
        joint: Side-free model joint (``"_r"``/``"_l"`` is appended).
        sign: Model joint angle per unit of the compilation's angle.
        label: Short name of the positive direction.
    """

    joint: str
    sign: float
    label: str


DOF_MAP: dict[str, DofMatch] = {
    "Hip extension(-)/flexion(+)": DofMatch("hip_flexion", 1.0, "hip flexion"),
    "Hip abduction(-)/adduction(+)": DofMatch("hip_adduction", 1.0, "hip adduction"),
    "Hip external(-)/internal(+) rotation": DofMatch(
        "hip_rotation", 1.0, "hip internal rotation"
    ),
    "Knee extension(-)/flexion(+)": DofMatch("knee_angle", 1.0, "knee flexion"),
    "Ankle plantar(-)/dorsi(+)flexion": DofMatch(
        "ankle_angle", 1.0, "ankle dorsiflexion"
    ),
    "Ankle eversion(-)/inversion(+)": DofMatch(
        "subtalar_angle", 1.0, "subtalar inversion"
    ),
}
"""Compilation DoF string -> model joint."""

UNMODELLED_DOFS: dict[str, str] = {
    "Knee external(-)/internal(+) rotation": "the model knee has no axial-rotation "
    "DoF (tibial rotation is a coupled function of flexion)",
    "Ankle external(-)/internal(+) rotation": "the model ankle and subtalar joints "
    "have no axial-rotation DoF",
}
"""Compilation DoFs the model has no joint for."""

MatchKind = Literal["muscle", "group", "tendon_proxy"]


@dataclasses.dataclass(frozen=True)
class MuscleMatch:
    """Model muscles compared with one measured muscle or tendon.

    Attributes:
        muscles: Side-free model muscle names.
        kind: ``"muscle"`` (one model muscle), ``"group"`` (several model
            compartments of one anatomical muscle; their peak-force-weighted mean
            is compared) or ``"tendon_proxy"`` (a tendon measured by imaging or
            excursion; the model has no tendon of its own, so the muscles that
            pull through it stand in, and the quantities differ).
        note: Why the match is what it is.
    """

    muscles: tuple[str, ...]
    kind: MatchKind
    note: str = ""


MUSCLE_MAP: dict[str, MuscleMatch] = {
    "Biceps femoris": MuscleMatch(
        ("bflh", "bfsh"),
        "group",
        "head not specified; both heads share the distal tendon",
    ),
    "Biceps femoris (long)": MuscleMatch(("bflh",), "muscle"),
    "Biceps femoris (short)": MuscleMatch(("bfsh",), "muscle"),
    "Semitendinosus": MuscleMatch(("semiten",), "muscle"),
    "Semimembranosus": MuscleMatch(("semimem",), "muscle"),
    "Gracilis": MuscleMatch(("grac",), "muscle"),
    "Sartorius": MuscleMatch(("sart",), "muscle"),
    "Tensor fasciae latae": MuscleMatch(("tfl",), "muscle"),
    "Rectus femoris": MuscleMatch(("recfem",), "muscle"),
    "Vastus medialis": MuscleMatch(("vasmed",), "muscle"),
    "Vastus lateralis": MuscleMatch(("vaslat",), "muscle"),
    "Vastus intermedius": MuscleMatch(("vasint",), "muscle"),
    "Gastrocnemius medialis": MuscleMatch(("gasmed",), "muscle"),
    "Gastrocnemius lateralis": MuscleMatch(("gaslat",), "muscle"),
    "Gastrocnemius": MuscleMatch(("gasmed", "gaslat"), "group"),
    "Soleus": MuscleMatch(("soleus",), "muscle"),
    "Tibialis anterior": MuscleMatch(("tibant",), "muscle"),
    "Tibialis posterior": MuscleMatch(("tibpost",), "muscle"),
    "Peroneus longus": MuscleMatch(("perlong",), "muscle"),
    "Peroneus brevis": MuscleMatch(("perbrev",), "muscle"),
    "Flexor hallucis longus": MuscleMatch(("fhl",), "muscle"),
    "Flexor digitorum longus": MuscleMatch(("fdl",), "muscle"),
    "Extensor hallucis longus": MuscleMatch(("ehl",), "muscle"),
    "Extensor digitorum longus": MuscleMatch(("edl",), "muscle"),
    "Gluteus maximus": MuscleMatch(
        ("glmax1", "glmax2", "glmax3"),
        "group",
        "several datasets are single compartments (Delp 1999: six, Eng 2015: four)",
    ),
    "Gluteus medius": MuscleMatch(
        ("glmed1", "glmed2", "glmed3"),
        "group",
        "Delp 1999 and Beck 2015 report anterior/middle/posterior compartments",
    ),
    "Piriformis": MuscleMatch(("piri",), "muscle"),
    "Psoas": MuscleMatch(("psoas",), "muscle"),
    "Iliopsoas": MuscleMatch(("iliacus", "psoas"), "group"),
    "Achilles tendon": MuscleMatch(
        ("soleus", "gasmed", "gaslat"),
        "tendon_proxy",
        "triceps surae compared through its three model paths",
    ),
    "Patellar tendon": MuscleMatch(
        ("vasmed", "vaslat", "vasint", "recfem"),
        "tendon_proxy",
        "the quadriceps' moment arm about the knee (patella coupled) is the "
        "patellar-tendon arm times the patellar force ratio, which falls below 1 "
        "beyond about 30 deg of flexion; imaging studies measure the tendon line",
    ),
    "Quadriceps tendon": MuscleMatch(
        ("vasmed", "vaslat", "vasint", "recfem"),
        "tendon_proxy",
        "as the patellar tendon",
    ),
}
"""Compilation ``measureObject`` -> model muscles."""

UNMAPPED_MUSCLES: dict[str, str] = {
    "Obturator internus": "not in the model (Rajagopal 2016 leaves out the deep "
    "external rotators except piriformis)",
    "Obturator externus": "not in the model",
    "Quadratus femoris": "not in the model",
    "Popliteus": "not in the model",
}
"""Measured muscles with no model counterpart."""

UNMAPPED_PAIRS: dict[tuple[str, str], str] = {
    ("Gluteus maximus", "Knee extension(-)/flexion(+)"): "the model's gluteus "
    "maximus inserts on the femur; the iliotibial-band insertion that gives it a "
    "knee moment arm (Eng 2015) is not modelled, so its knee moment arm is 0",
}
"""Measured muscle-DoF pairs the model cannot express."""


@dataclasses.dataclass(frozen=True)
class MeasuredCurve:
    """One curve of one dataset of the compilation.

    Attributes:
        dataset: Dataset number (``No.`` of the compilation's catalogue).
        curve: Curve number within the dataset.
        reference: Study.
        muscle: Measured muscle or tendon (``measureObject``).
        method: Measurement method code (``CoR``, ``CoR3``, ``TE``, ``KB`` with
            suffixes).
        subject_type: Subject code (ends in ``C`` for cadavers).
        primary_dof: DoF the moment arm is about.
        secondary_dof: DoF held at ``secondary_deg`` (``""`` if none).
        primary_deg: Primary angle per point [deg].
        secondary_deg: Secondary angle per point [deg] (``nan`` if none).
        value_mm: Moment arm per point [mm].
    """

    dataset: int
    curve: int
    reference: str
    muscle: str
    method: str
    subject_type: str
    primary_dof: str
    secondary_dof: str
    primary_deg: np.ndarray
    secondary_deg: np.ndarray
    value_mm: np.ndarray

    @property
    def cadaver(self) -> bool:
        """Cadaveric specimens."""
        return self.subject_type.endswith("C")

    @property
    def swept(self) -> Literal["primary", "secondary"]:
        """The angle the curve varies (the secondary one for e.g. Delp 1999)."""
        sec = self.secondary_deg[np.isfinite(self.secondary_deg)]
        sweep_sec = np.ptp(sec) if sec.size else 0.0
        return "secondary" if sweep_sec > np.ptp(self.primary_deg) else "primary"

    @property
    def label(self) -> str:
        """``"<reference> #<dataset>.<curve> <method>"``."""
        return f"{self.reference} #{self.dataset}.{self.curve} {self.method}"


def load_measured_curves(path: str | Path) -> list[MeasuredCurve]:
    """Read the flattened Chen and Franklin (2025) moment-arm table.

    Args:
        path: ``chen2025_moment_arms_long.csv``.

    Returns:
        One entry per (dataset, curve), points sorted by the swept angle.
    """
    rows: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            rows[(int(r["dataset_no"]), int(r["curve"]))].append(r)
    curves = []
    for (no, k), rs in sorted(rows.items()):
        p = np.array([float(r["primary_value"]) for r in rs])
        s = np.array([float(r["secondary_value"] or "nan") for r in rs])
        v = np.array([float(r["value"]) for r in rs])
        first = rs[0]
        sec_dof = first["secondaryDoF"] if np.isfinite(s).any() else ""
        c = MeasuredCurve(
            dataset=no,
            curve=k,
            reference=first["reference"],
            muscle=first["measureObject"],
            method=first["measureType"],
            subject_type=first["subjectType"],
            primary_dof=first["primaryDoF"],
            secondary_dof=sec_dof,
            primary_deg=p,
            secondary_deg=s,
            value_mm=v,
        )
        order = np.argsort(p if c.swept == "primary" else s, kind="stable")
        curves.append(
            dataclasses.replace(
                c, primary_deg=p[order], secondary_deg=s[order], value_mm=v[order]
            )
        )
    return curves


def mapping_status(curve: MeasuredCurve) -> str | None:
    """Why *curve* cannot be compared with the model, or ``None`` if it can."""
    if curve.muscle in UNMAPPED_MUSCLES:
        return UNMAPPED_MUSCLES[curve.muscle]
    if curve.muscle not in MUSCLE_MAP:
        return "no entry in MUSCLE_MAP"
    if curve.primary_dof in UNMODELLED_DOFS:
        return UNMODELLED_DOFS[curve.primary_dof]
    if (curve.muscle, curve.primary_dof) in UNMAPPED_PAIRS:
        return UNMAPPED_PAIRS[(curve.muscle, curve.primary_dof)]
    if curve.primary_dof not in DOF_MAP:
        return f"unknown DoF {curve.primary_dof!r}"
    if curve.secondary_dof and curve.secondary_dof not in DOF_MAP:
        return f"unknown secondary DoF {curve.secondary_dof!r}"
    return None


class MomentArmProbe:
    """Moment arms of named muscles about compilation DoFs on one model side.

    Args:
        model: Compiled full-body model.
        side: ``"r"`` or ``"l"``.
    """

    def __init__(self, model: mujoco.MjModel, side: str = "r") -> None:
        self.model = model
        self.side = side
        self.probe = fp.KinematicProbe(model)
        self.q0 = self.probe.default_qpos()

    def joint(self, dof: str) -> int:
        """Model joint id of a compilation DoF."""
        jid = fp.resolve_joint(self.model, f"{DOF_MAP[dof].joint}_{self.side}")
        if jid < 0:
            raise KeyError(f"no joint for {dof!r} on side {self.side}")
        return jid

    def actuators(self, muscles: Sequence[str]) -> list[int]:
        """Actuator ids of side-free muscle names."""
        ids = []
        for m in muscles:
            a = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{m}_{self.side}"
            )
            if a < 0:
                raise KeyError(f"no actuator {m}_{self.side}")
            ids.append(a)
        return ids

    def in_range(self, dof: str, deg: np.ndarray) -> np.ndarray:
        """Angles inside the model joint's range (0.5 deg tolerance)."""
        lo, hi = np.degrees(fp.joint_sweep_range(self.model, self.joint(dof)))
        x = DOF_MAP[dof].sign * np.asarray(deg, dtype=float)
        return (x >= lo - 0.5) & (x <= hi + 0.5)

    def pose(self, angles: Mapping[str, float]) -> np.ndarray:
        """Default ``qpos`` with each DoF of *angles* (deg) set, couplings projected."""
        q = self.q0.copy()
        for dof, deg in angles.items():
            if np.isfinite(deg):
                j = self.joint(dof)
                q[self.model.jnt_qposadr[j]] = np.radians(DOF_MAP[dof].sign * deg)
        self.probe.set(q)
        return self.probe.data.qpos.copy()

    def moment_arms(
        self,
        muscles: Sequence[str],
        dof: str,
        primary_deg: np.ndarray,
        secondary_dof: str = "",
        secondary_deg: np.ndarray | None = None,
        fixed: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Moment arms [mm] about *dof*, shape ``(points, muscles)``.

        Args:
            muscles: Side-free model muscle names.
            dof: Compilation DoF of the moment arm (and of *primary_deg*).
            primary_deg: Angles of *dof* [deg].
            secondary_dof: DoF held at *secondary_deg* (``""``: none).
            secondary_deg: Its angle per point [deg]; ``nan`` leaves it at zero.
            fixed: Other DoFs held at a constant angle [deg].
        """
        acts = self.actuators(muscles)
        j = self.joint(dof)
        sign = DOF_MAP[dof].sign
        primary_deg = np.asarray(primary_deg, dtype=float)
        sec = (
            np.full(primary_deg.shape, np.nan)
            if secondary_deg is None
            else np.asarray(secondary_deg, dtype=float)
        )
        out = np.zeros((primary_deg.size, len(acts)))
        for i, (p, s) in enumerate(zip(primary_deg, sec, strict=True)):
            angles = dict(fixed or {})
            if secondary_dof:
                angles[secondary_dof] = s
            angles[dof] = p
            self.pose(angles)
            v = self.probe.direction(j)
            out[i] = -sign * (self.probe.moment()[acts] @ v) * 1e3
        return out

    def peak_forces(self, muscles: Sequence[str]) -> np.ndarray:
        """Peak isometric force [N] of each muscle."""
        return np.array(
            [fp.peak_isometric_force(self.model, a) for a in self.actuators(muscles)]
        )

    def matched(
        self, match: MuscleMatch, dof: str, curve: MeasuredCurve
    ) -> tuple[np.ndarray, np.ndarray]:
        """Model value at each point of *curve*: force-weighted mean and per muscle [mm]."""
        r = self.moment_arms(
            match.muscles,
            dof,
            curve.primary_deg,
            curve.secondary_dof,
            curve.secondary_deg,
        )
        return weighted_mean(r, self.peak_forces(match.muscles)), r


def trim_to_range(
    probe: MomentArmProbe, curve: MeasuredCurve
) -> tuple[MeasuredCurve | None, int]:
    """*curve* without the points outside the model's joint ranges, and how many were dropped.

    Returns ``None`` for the curve when no point is left.
    """
    ok = probe.in_range(curve.primary_dof, curve.primary_deg)
    if curve.secondary_dof:
        fin = np.isfinite(curve.secondary_deg)
        ok &= ~fin | probe.in_range(
            curve.secondary_dof, np.nan_to_num(curve.secondary_deg)
        )
    dropped = int((~ok).sum())
    if not ok.any():
        return None, dropped
    return (
        dataclasses.replace(
            curve,
            primary_deg=curve.primary_deg[ok],
            secondary_deg=curve.secondary_deg[ok],
            value_mm=curve.value_mm[ok],
        ),
        dropped,
    )


def weighted_mean(r: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Peak-force-weighted mean over the last axis."""
    w = np.asarray(weights, dtype=float)
    return np.asarray(r) @ (w / w.sum())


@dataclasses.dataclass(frozen=True)
class Envelope:
    """The spread of measured curves on a grid of the swept angle.

    Attributes:
        grid_deg: Swept angle.
        lo, hi, median: Minimum, maximum and median of the curves covering a
            grid point (linear interpolation inside each curve's own range).
        count: Curves covering each grid point.
    """

    grid_deg: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    median: np.ndarray
    count: np.ndarray


def swept_values(curve: MeasuredCurve) -> np.ndarray:
    """The angle *curve* varies, per point [deg]."""
    return curve.primary_deg if curve.swept == "primary" else curve.secondary_deg


def envelope(curves: Sequence[MeasuredCurve], step_deg: float = 2.5) -> Envelope:
    """Spread of *curves* (same muscle and DoF, same swept angle) on a common grid."""
    xs = [swept_values(c) for c in curves]
    lo_x = min(float(x.min()) for x in xs)
    hi_x = max(float(x.max()) for x in xs)
    grid = np.arange(lo_x, hi_x + 1e-9, step_deg)
    vals = np.full((len(curves), grid.size), np.nan)
    for i, (c, x) in enumerate(zip(curves, xs, strict=True)):
        ux, idx = np.unique(x, return_index=True)
        if ux.size == 1:
            vals[i, np.argmin(np.abs(grid - ux[0]))] = c.value_mm[idx[0]]
            continue
        inside = (grid >= ux[0] - 1e-9) & (grid <= ux[-1] + 1e-9)
        vals[i, inside] = np.interp(grid[inside], ux, c.value_mm[idx])
    count = np.isfinite(vals).sum(axis=0)
    with np.errstate(all="ignore"):
        lo = np.nanmin(np.where(count > 0, vals, 0.0), axis=0)
        hi = np.nanmax(np.where(count > 0, vals, 0.0), axis=0)
        med = np.nanmedian(np.where(count > 0, vals, 0.0), axis=0)
    keep = count > 0
    return Envelope(grid[keep], lo[keep], hi[keep], med[keep], count[keep])


def subset(env: Envelope, mask: np.ndarray) -> Envelope:
    """The envelope at the grid points where *mask* holds."""
    return Envelope(
        env.grid_deg[mask],
        env.lo[mask],
        env.hi[mask],
        env.median[mask],
        env.count[mask],
    )


def outside_distance(env: Envelope, model_mm: np.ndarray) -> np.ndarray:
    """Signed distance [mm] of the model outside the envelope (0 inside; + above)."""
    return np.where(
        model_mm > env.hi,
        model_mm - env.hi,
        np.where(model_mm < env.lo, model_mm - env.lo, 0.0),
    )


def segments(mask: np.ndarray, grid: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous ``[start, end]`` grid ranges where *mask* holds."""
    out: list[tuple[float, float]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == mask.size - 1):
            end = i if m else i - 1
            out.append((float(grid[start]), float(grid[end])))
            start = None
    return out


def interior_peak(
    grid: np.ndarray, y: np.ndarray, margin_deg: float = 10.0
) -> float | None:
    """Angle of the largest ``|y|`` if it lies at least *margin_deg* inside the grid."""
    if grid.size < 3:
        return None
    k = int(np.argmax(np.abs(y)))
    x = float(grid[k])
    return x if grid[0] + margin_deg <= x <= grid[-1] - margin_deg else None


def compare(
    env: Envelope, model_mm: np.ndarray, sign_floor_mm: float = 2.0
) -> dict[str, object]:
    """Agreement of a model curve on ``env.grid_deg`` with the measured envelope.

    Args:
        env: Measured envelope.
        model_mm: Model moment arm on the envelope's grid.
        sign_floor_mm: Grid points where ``|median| <`` this are left out of the
            sign agreement.

    Where two or more curves exist, only grid points that at least two curves
    cover count towards leaving the envelope (one study alone at the end of the
    range does not define a spread).

    Returns:
        ``sign_agreement`` (fraction of grid points), ``rms_vs_median_mm``,
        ``mean_vs_median_mm`` (signed), ``max_outside_mm`` (signed, largest
        magnitude), ``frac_outside``, ``outside_ranges_deg``, ``peak_measured_deg``
        and ``peak_model_deg`` (interior peaks of the median and the model, else
        ``None``) and ``corr`` (Pearson, model vs median; ``None`` when either is flat).
    """
    d = model_mm - env.median
    covered = env.count >= min(2, int(env.count.max()))
    dist = np.where(covered, outside_distance(env, model_mm), 0.0)
    strong = np.abs(env.median) >= sign_floor_mm
    sign = (
        float(np.mean(np.sign(model_mm[strong]) == np.sign(env.median[strong])))
        if strong.any()
        else None
    )
    k = int(np.argmax(np.abs(dist)))
    corr = None
    if env.grid_deg.size >= 3 and np.std(model_mm) > 1e-6 and np.std(env.median) > 1e-6:
        corr = float(np.corrcoef(model_mm, env.median)[0, 1])
    return {
        "sign_agreement": sign,
        "rms_vs_median_mm": float(np.sqrt(np.mean(d**2))),
        "mean_vs_median_mm": float(np.mean(d)),
        "max_outside_mm": float(dist[k]),
        "max_outside_at_deg": float(env.grid_deg[k]),
        "frac_outside": float(np.mean(dist != 0)),
        "outside_ranges_deg": segments(dist != 0, env.grid_deg),
        "peak_measured_deg": interior_peak(env.grid_deg, env.median),
        "peak_model_deg": interior_peak(env.grid_deg, model_mm),
        "corr": corr,
    }


def held_angle(curves: Sequence[MeasuredCurve]) -> tuple[str, float]:
    """The DoF held constant across *curves* and its median value (``nan``: unset).

    For primary-swept curves that is the secondary DoF; for secondary-swept ones
    (Delp 1999) the primary.
    """
    c0 = curves[0]
    if c0.swept == "primary":
        vals = np.concatenate([c.secondary_deg for c in curves])
        vals = vals[np.isfinite(vals)]
        dof = next((c.secondary_dof for c in curves if c.secondary_dof), "")
        return dof, float(np.median(vals)) if vals.size else float("nan")
    vals = np.concatenate([c.primary_deg for c in curves])
    return c0.primary_dof, float(np.median(vals))


def model_on_grid(
    probe: MomentArmProbe,
    match: MuscleMatch,
    curves: Sequence[MeasuredCurve],
    grid_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Model curve on the envelope grid, at the curves' median held posture.

    Returns:
        The force-weighted mean ``(n,)`` and per-muscle ``(n, muscles)`` moment arms [mm].
    """
    c0 = curves[0]
    held_dof, held = held_angle(curves)
    if c0.swept == "primary":
        r = probe.moment_arms(
            match.muscles,
            c0.primary_dof,
            grid_deg,
            held_dof,
            np.full(grid_deg.shape, held),
        )
    else:
        r = probe.moment_arms(
            match.muscles,
            c0.primary_dof,
            np.full(grid_deg.shape, held),
            c0.secondary_dof,
            grid_deg,
        )
    return weighted_mean(r, probe.peak_forces(match.muscles)), r


def pair_key(curve: MeasuredCurve) -> tuple[str, str, str]:
    """``(muscle, primary DoF, swept angle)``: curves sharing it form one envelope."""
    return (curve.muscle, curve.primary_dof, curve.swept)


class OpenSimMomentArms:
    """Moment arms of an OpenSim model from its derived ``moment_arms.csv`` and ``poses.json``.

    Uses the exact length derivative ``moment_arm_fd_m``. A value under a held DoF
    is interpolated linearly between the poses that differ from the default only
    in that DoF (e.g. ``knee_flex_45deg``), clamped to the nearest one.

    Args:
        folder: ``opensim_models/derived/<model id>``.
        side: ``"r"`` or ``"l"``.
    """

    def __init__(self, folder: str | Path, side: str = "r") -> None:
        import json  # noqa: PLC0415

        folder = Path(folder)
        self.side = side
        poses = json.loads((folder / "poses.json").read_text())
        default = poses["default"]
        self.pose_offsets: dict[str, dict[str, float]] = {}
        for pid, pose in poses.items():
            diff = {
                c: float(v)
                for c, v in pose.items()
                if c.endswith(f"_{side}")
                and abs(float(v) - float(default.get(c, 0.0))) > 1e-9
            }
            diff.pop(f"knee_angle_{side}_beta", None)
            if len(diff) <= 1:
                self.pose_offsets[pid] = diff
        acc: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
        with (folder / "moment_arms.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                if r["pose_id"] in self.pose_offsets:
                    acc[(r["pose_id"], r["muscle"], r["coordinate"])].append(
                        (float(r["angle_rad"]), float(r["moment_arm_fd_m"]))
                    )
        self.table: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
        for k, pts in acc.items():
            a = np.array(sorted(pts))
            self.table[k] = (np.degrees(a[:, 0]), a[:, 1] * 1e3)
        self.forces: dict[str, float] = {}
        with (folder / "muscle_params.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                self.forces[r["muscle"]] = float(r["max_isometric_force_n"])

    def _point(
        self, muscle: str, coord: str, held_coord: str, angle: float, held: float
    ) -> float:
        options = []
        for pid, off in self.pose_offsets.items():
            if not off:
                value = 0.0
            elif held_coord and set(off) == {held_coord}:
                value = float(np.degrees(off[held_coord]))
            else:
                continue
            t = self.table.get((pid, muscle, coord))
            if t is not None:
                options.append(
                    (value, float(np.interp(angle, *t, left=np.nan, right=np.nan)))
                )
        if not options:
            return float("nan")
        options.sort()
        vals = np.array([o[0] for o in options])
        ys = np.array([o[1] for o in options])
        h = 0.0 if not np.isfinite(held) else float(held)
        if len(options) == 1:
            return float(ys[0])
        return float(np.interp(np.clip(h, vals[0], vals[-1]), vals, ys))

    def moment_arms(
        self,
        muscles: Sequence[str],
        dof: str,
        primary_deg: np.ndarray,
        held_dof: str = "",
        held_deg: np.ndarray | None = None,
    ) -> np.ndarray:
        """Force-weighted mean moment arm [mm] about *dof* at each point.

        Args:
            muscles: Side-free muscle names.
            dof: Compilation DoF of the moment arm and of *primary_deg*.
            primary_deg: Angles of *dof* [deg].
            held_dof: Another DoF (``""``: none).
            held_deg: Its angle per point [deg] (``nan``: 0).

        Returns:
            ``nan`` where a muscle has no sweep of that coordinate or the angle is
            outside the table.
        """
        coord = f"{DOF_MAP[dof].joint}_{self.side}"
        held_coord = f"{DOF_MAP[held_dof].joint}_{self.side}" if held_dof else ""
        p = np.asarray(primary_deg, dtype=float)
        h = (
            np.full(p.shape, np.nan)
            if held_deg is None
            else np.asarray(held_deg, float)
        )
        rs = np.array(
            [
                [
                    DOF_MAP[dof].sign
                    * self._point(f"{m}_{self.side}", coord, held_coord, a, b)
                    for m in muscles
                ]
                for a, b in zip(p, h, strict=True)
            ]
        )
        w = np.array([self.forces.get(f"{m}_{self.side}", np.nan) for m in muscles])
        return weighted_mean(rs, w)
