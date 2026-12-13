# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Force parameters of the native arm and torso muscles, re-derived from OpenSim.

myo_sim's converter refitted every rigid-tendon muscle of ``myofullbody`` per
muscle, on paths that have changed since (MuJoCo 4 side sites, the wrapping
pass). On the ``v2`` paths those fits put many fibres far from their source
operating range: optimal lengths 0.09-29.6x the source's, a deltoid that hangs
the arm on 567 N of passive tension, and an abdominal wall that pulls the trunk
into flexion. This pass replaces the
parameters of every native (MuJoCo rigid-tendon) muscle owned by MoBL-ARMS
(``mobl_arms``), Christophy 2012 (``christophy2012_lumbar_c210``) or 2nd-Hand
(``second_hand``), plus the unsourced opponens pollicis, with values from
:data:`TABLE_FILE`, which :func:`regenerate_tables` derives as follows.

**Rule (a), sourced muscles.** For a rigid tendon OpenSim's normalized fibre
length is ``l(L) = sqrt((L - l_ts)^2 + (l_opt sin a0)^2) / l_opt`` (constant
fibre height). MuJoCo's muscle has no pennation; its normalized length is
``(L_mj - LT) / L0``. With ``L0 = l_opt``, the tendon length ``LT`` is the
median over every staged OpenSim pose of ``L_mj - l_opt l(L_osim)``, where
``L_osim`` is OpenSim's path length (``moment_arms.csv``) and ``L_mj`` the
MuJoCo path length at the same pose (the pose recipe of
``coordinate_map_myo_sim.json``). A constant path-length offset (moving path
points, different via points) is thus absorbed into ``LT``, so the fibre
operates over OpenSim's range (rule ``a_neutral`` where the source sweeps no
coordinate the muscle spans: optimal length at the neutral pose).
``F = F_max cos a0`` (the force along the
tendon at optimum), ``vmax`` is OpenSim's ``v_max`` (both are the shortening
speed at zero force, in optimal lengths per second) and ``fvmax`` its eccentric
force plateau.

**Curve shapes.** MuJoCo's active curve (``gainprm``: ``lmin``, ``lmax``) and
passive curve (``biasprm``: its own ``lmax``, and ``fpmax``) are fitted once
per source family by least squares to the fibre force-length samples of that
source's ``isometric_muscle_force.csv`` (:func:`fit_curve_shape`), instead of
per muscle. Active and passive share ``F``, ``L0`` and ``LT``.

**Passive guard.** Where the source itself puts a fibre far out on its passive
curve at the neutral pose (Christophy's ``rect_abd``: 1.63 optimal lengths and
322 N in OpenSim, -43 N m of passive lumbar flexion moment), ``LT`` is
lengthened until the passive force there is :data:`PASSIVE_AT_NEUTRAL` of
``F`` (rule ``a_guard``; ``F`` and ``L0`` stay the source's).

**Rule (c), placeholder or missing sources.** 2nd-Hand's intrinsic finger
muscles carry FDS2's parameters (a tendon longer than their path) and the
opponens pollicis has no source. They keep myo_sim's peak force; ``L0`` and
``LT`` map their swept path range onto :data:`RULE_C_RANGE`, and their curves
and speeds are the MoBL-ARMS family's.

**Length range.** ``lengthrange`` is the union of the path lengths swept over
the joint ranges (couplings projected) on the default build and, for the torso,
the reconciled spine (:func:`path_length_ranges`), widened by
:data:`RANGE_MARGIN`; ``range0``/``range1`` follow from it, ``L0`` and ``LT``.
It only carries ``L0`` and ``LT`` to MuJoCo, which derives them from it.

The left side gets its right-side partner's parameters and the union of both
sides' path ranges. The table is tied to the paths of the build it was made
on; ``test_fullbody_v2_p1_muscle_params.py`` checks that its length ranges
still bracket the paths and its tendon lengths still reproduce OpenSim's fibre
lengths.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.opensim_params import (
    DATA_DIR,
    manifest_entry,
    read_commented_csv,
    assign_sources,
    sha256_file,
)

TABLE_FILE = DATA_DIR / "muscle_params_native.csv"
"""Per-muscle parameters written by :func:`regenerate_tables`."""

CURVES_FILE = DATA_DIR / "muscle_params_curves.json"
"""Per-family MuJoCo curve shapes written by :func:`regenerate_tables`."""

SOURCES: tuple[str, ...] = ("mobl_arms", "christophy2012_lumbar_c210", "second_hand")
"""OpenSim sources whose native muscles this pass sets."""

RULE_C_SOURCES: frozenset[str] = frozenset({"second_hand"})
"""Sources whose force parameters are placeholders (``opensim_sources.json`` caveat)."""

RULE_C_MUSCLES: tuple[str, ...] = ("OP",)
"""Unsourced muscles set by rule (c) (``opensim_sources.json`` ``unsourced``)."""

CURVE_FAMILY: Mapping[str, str] = {
    "mobl_arms": "mobl_arms",
    "christophy2012_lumbar_c210": "christophy2012_lumbar_c210",
    "second_hand": "mobl_arms",
    "": "mobl_arms",
}
"""Curve family per source; the hand muscles use the arm's (Millard) curves."""

RULE_C_RANGE: tuple[float, float] = (0.6, 1.2)
"""Normalized fibre length at the shortest and longest swept path, rule (c).

Estimated: sarcomere operating ranges measured in vivo mostly lie on the
ascending limb and plateau, about 0.6-1.2 optimal length (Burkholder and
Lieber 2001, J Exp Biol 204:1529-1536, Fig. 3; unverified for these muscles).
"""

PASSIVE_AT_NEUTRAL = 0.05
"""Largest passive force at the neutral pose (``qpos0``: upright, arms hanging),
over ``F``, that rule (a) keeps from the source.

Where the source puts a fibre further out on its passive curve at that pose
(Christophy's ``rect_abd`` at 1.63 optimal lengths, 322 N, with -43 N m of
passive lumbar flexion moment in OpenSim itself), ``LT`` is lengthened until the
passive force there is this fraction, keeping ``F`` and ``L0``. Estimated: a
few percent of ``F_max`` at rest is the physiological rule of thumb, not a
measured value."""


def guard_length(passive_lmax: float, fpmax: float) -> float:
    """Normalized length where the passive curve reaches :data:`PASSIVE_AT_NEUTRAL`."""
    b = 0.5 * (1.0 + passive_lmax)
    x = np.sqrt(2.0 * PASSIVE_AT_NEUTRAL / fpmax)
    if x <= 1.0:
        return float(1.0 + (b - 1.0) * x)
    return float(b + (b - 1.0) * (PASSIVE_AT_NEUTRAL / fpmax - 0.5))


RANGE_MARGIN = 0.02
"""Fraction of the swept span added on each side of ``lengthrange``."""

MIN_PAD = 1e-3
"""Smallest padding [m] of ``lengthrange``, so a path of constant length (both
ends on one segment) still gets ``range1 > range0``."""

FIT_RANGE: tuple[float, float] = (0.4, 1.7)
"""Normalized fibre lengths of the reference samples used by the curve fit; the
tails hold the reference's path-jump artifacts (``derived/mobl_arms/README.md``)."""

COLUMNS: tuple[str, ...] = (
    "muscle",
    "rule",
    "source",
    "f_max_n",
    "l_opt_m",
    "l_tendon_m",
    "lr_min_m",
    "lr_max_m",
    "lmin",
    "lmax",
    "passive_lmax",
    "fpmax",
    "fvmax",
    "vmax_lopt_s",
    "path_offset_m",
    "guard_shift_m",
    "fiber_err_p90",
    "n_samples",
    "osim_lnorm_min",
    "osim_lnorm_max",
)
"""Columns of :data:`TABLE_FILE`; those from ``path_offset_m`` on are diagnostics."""
_N_PARAM_COLUMNS = COLUMNS.index("path_offset_m")

_GAIN_MUSCLE = int(mujoco.mjtGain.mjGAIN_MUSCLE)
_BIAS_MUSCLE = int(mujoco.mjtBias.mjBIAS_MUSCLE)
_TRN_TENDON = int(mujoco.mjtTrn.mjTRN_TENDON)


@dataclasses.dataclass(frozen=True)
class NativeMuscleRow:
    """One muscle of :data:`TABLE_FILE`.

    Attributes:
        muscle: Actuator name.
        rule: ``a`` (from the OpenSim source), ``a_neutral`` (OpenSim force
            and optimal length, optimal at the neutral pose: the source sweeps
            no coordinate it spans) or ``c`` (rule (c)).
        source: ``<source id>:<OpenSim muscle>``, or empty for unsourced muscles.
        f_max: Peak isometric force along the tendon [N].
        l_opt: Optimal fibre length ``L0`` [m].
        l_tendon: Rigid tendon length ``LT`` [m].
        lr_min: ``lengthrange`` lower bound [m].
        lr_max: ``lengthrange`` upper bound [m].
        lmin: Active curve's lower end [L0].
        lmax: Active curve's upper end [L0].
        passive_lmax: Passive curve's shape: quadratic up to
            ``(1 + passive_lmax) / 2``, linear beyond [L0].
        fpmax: Passive force at ``(1 + passive_lmax) / 2`` over ``F / 2``.
        fvmax: Eccentric force plateau [F].
        vmax: Shortening speed at zero force [L0/s].
        diagnostics: The remaining columns, as read.
    """

    muscle: str
    rule: str
    source: str
    f_max: float
    l_opt: float
    l_tendon: float
    lr_min: float
    lr_max: float
    lmin: float
    lmax: float
    passive_lmax: float
    fpmax: float
    fvmax: float
    vmax: float
    diagnostics: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @property
    def operating_range(self) -> tuple[float, float]:
        """``(range0, range1)``: normalized length at ``lr_min`` and ``lr_max``."""
        return (
            (self.lr_min - self.l_tendon) / self.l_opt,
            (self.lr_max - self.l_tendon) / self.l_opt,
        )

    def prm(self, passive: bool = False) -> list[float]:
        """MuJoCo muscle ``gainprm[:9]``, or with *passive* ``biasprm[:9]``.

        The two differ only in ``lmax`` (see :func:`fit_curve_shape`).
        """
        r0, r1 = self.operating_range
        return [
            r0,
            r1,
            self.f_max,
            1.0,
            self.lmin,
            self.passive_lmax if passive else self.lmax,
            self.vmax,
            self.fpmax,
            self.fvmax,
        ]


def load_table(
    path: Path = TABLE_FILE,
) -> tuple[dict[str, str], dict[str, NativeMuscleRow]]:
    """Metadata header and rows (by actuator name) of the parameter table."""
    meta, raw = read_commented_csv(path)
    rows = {}
    for r in raw:
        rows[r["muscle"]] = NativeMuscleRow(
            muscle=r["muscle"],
            rule=r["rule"],
            source=r["source"],
            f_max=float(r["f_max_n"]),
            l_opt=float(r["l_opt_m"]),
            l_tendon=float(r["l_tendon_m"]),
            lr_min=float(r["lr_min_m"]),
            lr_max=float(r["lr_max_m"]),
            lmin=float(r["lmin"]),
            lmax=float(r["lmax"]),
            passive_lmax=float(r["passive_lmax"]),
            fpmax=float(r["fpmax"]),
            fvmax=float(r["fvmax"]),
            vmax=float(r["vmax_lopt_s"]),
            diagnostics={k: r[k] for k in COLUMNS[_N_PARAM_COLUMNS:]},
        )
    return meta, rows


def _is_native_muscle(act: Any) -> bool:
    return (
        int(act.gaintype) == _GAIN_MUSCLE
        and int(act.biastype) == _BIAS_MUSCLE
        and int(act.trntype) == _TRN_TENDON
    )


def owned_muscles(names: Iterable[str]) -> list[str]:
    """The names this pass owns: muscles of :data:`SOURCES` and :data:`RULE_C_MUSCLES`."""
    names = list(names)
    owned = []
    for name, (sid, _) in zip(names, assign_sources(names)):
        base = name[:-2] if name.endswith("_l") else name
        if sid in SOURCES or (not sid and base in RULE_C_MUSCLES):
            owned.append(name)
    return owned


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set the owned native muscles' ``gainprm``, ``biasprm`` and ``lengthrange``.

    Idempotent: it writes the table's values whatever the muscles held.

    Args:
        spec: Uncompiled full-body spec with its final paths (after the
            wrapping pass, before scaling).
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If the wrapping pass is off (the table is tied to its
            paths), an owned muscle is not a native tendon muscle, or has no
            table row.
    """
    if not cfg.enable_v4_wraps:
        raise ValueError(
            "muscle_params needs enable_v4_wraps=True: its tendon lengths are "
            "derived on the wrapping pass's paths"
        )
    _, rows = load_table()
    acts = {a.name: a for a in spec.actuators}
    for name in owned_muscles(acts):
        act = acts[name]
        if not _is_native_muscle(act):
            raise ValueError(f"{name} is not a native tendon muscle")
        row = rows.get(name)
        if row is None:
            raise ValueError(f"{name} has no row in {TABLE_FILE.name}")
        act.gainprm[:9] = row.prm()
        act.biasprm[:9] = row.prm(passive=True)
        act.lengthrange = [row.lr_min, row.lr_max]
    return spec


# --- generation -------------------------------------------------------------------


def path_length_ranges(
    model: mujoco.MjModel,
    actuators: Sequence[int],
    n_random: int = 2000,
    n_grid: int = 21,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Shortest and longest actuator length over the joint ranges.

    Visits the default pose, a grid over each independent joint's range from
    the default pose, and *n_random* poses whose independent joints each sit at
    their lower end, upper end or a uniform value (one third each), with the
    couplings projected.

    Args:
        model: Compiled model.
        actuators: Actuator ids.
        n_random: Number of random poses.
        n_grid: Grid points per joint.
        seed: Seed of the random poses.

    Returns:
        ``(lo, hi)``, each ``(len(actuators),)`` [m].
    """
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        KinematicProbe,
        independent_joints,
        joint_sweep_range,
    )

    probe = KinematicProbe(model)
    acts = np.asarray(actuators, dtype=int)
    joints = independent_joints(model, probe.couplings)
    adr = np.array([model.jnt_qposadr[j] for j in joints], dtype=int)
    bounds = np.array([joint_sweep_range(model, j) for j in joints])
    q0 = probe.default_qpos()
    lo = np.full(acts.size, np.inf)
    hi = np.full(acts.size, -np.inf)

    def visit(q: np.ndarray) -> None:
        probe.set(q)
        length = probe.data.actuator_length[acts]
        np.minimum(lo, length, out=lo)
        np.maximum(hi, length, out=hi)

    visit(q0)
    for k in range(len(joints)):
        for v in np.linspace(bounds[k, 0], bounds[k, 1], n_grid):
            q = q0.copy()
            q[adr[k]] = v
            visit(q)
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        pick = rng.integers(0, 3, len(joints))
        u = rng.uniform(bounds[:, 0], bounds[:, 1])
        q = q0.copy()
        q[adr] = np.where(pick == 0, bounds[:, 0], np.where(pick == 1, bounds[:, 1], u))
        visit(q)
    return lo, hi


def rigid_fiber_length(
    mtu_length: np.ndarray, l_opt: float, l_ts: float, alpha_0: float
) -> np.ndarray:
    """Normalized fibre length of a rigid-tendon, constant-height pennated muscle."""
    along = np.maximum(np.asarray(mtu_length, dtype=float) - l_ts, 0.0)
    return np.sqrt(along**2 + (l_opt * np.sin(alpha_0)) ** 2) / l_opt


def reference_lengths(
    model: mujoco.MjModel, derived_root: Path, source: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """OpenSim and MuJoCo path lengths of a source's muscles at its staged poses.

    Poses are set as the parity suite sets them: the right-side pose recipe of
    ``coordinate_map_myo_sim.json`` written directly onto the joints, from the
    projected default pose (:func:`myosuite.biomechanics.fullbody_parity.opensim_parity`).

    Args:
        model: Compiled model.
        derived_root: ``biomech_refs/opensim_models/derived``.
        source: Source id.

    Returns:
        ``{actuator name: (L_osim, L_mj)}`` over the samples of ``moment_arms.csv``.
    """
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        KinematicProbe,
        opensim_reference_sets,
        resolve_joint,
    )

    ref = opensim_reference_sets(derived_root, (source,))[0]
    kw = ref.kwargs
    name_map = dict(kw.get("name_map") or {})
    probe = KinematicProbe(model)
    q_default = probe.default_qpos()
    act_id = {model.actuator(a).name: a for a in range(model.nu)}
    recipes = {
        c: {
            int(model.jnt_qposadr[resolve_joint(model, j)]): coef
            for j, coef in r.items()
            if resolve_joint(model, j) >= 0
        }
        for c, r in kw["coordinate_map"].items()
    }
    recipe_adr = np.array(sorted({a for r in recipes.values() for a in r}), dtype=int)
    poses = ref.bundle.poses()
    samples: dict[tuple[str, str, float], list[Any]] = {}
    for r in ref.bundle.moment_arms():
        samples.setdefault((r.pose_id, r.coordinate, r.angle_rad), []).append(r)
    out: dict[str, tuple[list[float], list[float]]] = {}
    for (pose_id, coord, angle), rows in samples.items():
        q = q_default.copy()
        q[recipe_adr] = 0.0
        for c, v in {**poses.get(pose_id, {}), coord: angle}.items():
            for a, coef in recipes.get(c, {}).items():
                q[a] += coef * v
        probe.set(q, project=False)
        for r in rows:
            aid = act_id.get(name_map.get(r.muscle, r.muscle))
            if aid is None:
                continue
            rec = out.setdefault(model.actuator(aid).name, ([], []))
            rec[0].append(r.mtu_length_m)
            rec[1].append(float(probe.data.actuator_length[aid]))
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in out.items()}


def mujoco_active_fl(lm: np.ndarray, lmin: float, lmax: float) -> np.ndarray:
    """MuJoCo's active force-length curve (``mju_muscleGainLength``)."""
    lm = np.asarray(lm, dtype=float)
    a = 0.5 * (lmin + 1.0)
    b = 0.5 * (1.0 + lmax)
    return np.select(
        [(lm < lmin) | (lm > lmax), lm <= a, lm <= 1.0, lm <= b],
        [
            0.0,
            0.5 * ((lm - lmin) / max(a - lmin, 1e-10)) ** 2,
            1.0 - 0.5 * ((1.0 - lm) / max(1.0 - a, 1e-10)) ** 2,
            1.0 - 0.5 * ((lm - 1.0) / max(b - 1.0, 1e-10)) ** 2,
        ],
        0.5 * ((lmax - lm) / max(lmax - b, 1e-10)) ** 2,
    )


def mujoco_passive_fl(lm: np.ndarray, lmax: float, fpmax: float) -> np.ndarray:
    """MuJoCo's passive force-length curve over ``F`` (``mju_muscleBias``)."""
    lm = np.asarray(lm, dtype=float)
    b = 0.5 * (1.0 + lmax)
    return fpmax * np.select(
        [lm <= 1.0, lm <= b],
        [0.0, 0.5 * ((lm - 1.0) / (b - 1.0)) ** 2],
        0.5 + (lm - b) / (b - 1.0),
    )


@dataclasses.dataclass(frozen=True)
class CurveSamples:
    """Fibre force-length samples of one source (from ``isometric_muscle_force.csv``).

    Attributes:
        active_l: Normalized fibre lengths of the active samples.
        active_f: Active force-length multiplier ``f_L``.
        passive_l: Normalized fibre lengths of the passive samples.
        passive_f: Passive force over ``F_max`` (along the fibre).
    """

    active_l: np.ndarray
    active_f: np.ndarray
    passive_l: np.ndarray
    passive_f: np.ndarray


def curve_samples(
    derived_dir: Path, f_max: Mapping[str, float], stride: int = 1
) -> CurveSamples:
    """Fibre force-length samples of every muscle in a derived OpenSim folder.

    At zero velocity a fibre's force is ``F_max (a f_L + f_P)``, so
    ``f_L = (F_tendon / cos(pennation) / F_max - f_P) / a`` with
    ``f_P = passive_fiber_force / F_max``. Uses the ``rigid`` rows when the
    file has them (the curves are the fibre's, whatever the tendon), else
    ``model``. Samples outside :data:`FIT_RANGE` are dropped.

    Args:
        derived_dir: ``derived/<source>``.
        f_max: OpenSim ``max_isometric_force`` by OpenSim muscle name.
        stride: Keep every *stride*-th row.

    Returns:
        The samples.
    """
    al: list[float] = []
    af: list[float] = []
    pl: list[float] = []
    pf: list[float] = []
    tendon = None
    with (Path(derived_dir) / "isometric_muscle_force.csv").open(newline="") as fh:
        for k, r in enumerate(csv.DictReader(fh)):
            if tendon is None:
                tendon = r["tendon_model"]
            if r["tendon_model"] == "rigid" and tendon != "rigid":
                tendon, al, af, pl, pf = "rigid", [], [], [], []
            if r["tendon_model"] != tendon or k % stride:
                continue
            lm = float(r["norm_fiber_length"])
            if not FIT_RANGE[0] <= lm <= FIT_RANGE[1]:
                continue
            fm = f_max[r["muscle"]]
            fp = float(r["passive_fiber_force_n"]) / fm
            if float(r["activation_cmd"]) >= 0.5:
                act = float(r["activation"])
                fa = (
                    float(r["fiber_force_along_tendon_n"])
                    / np.cos(float(r["pennation_rad"]))
                    / fm
                )
                al.append(lm)
                af.append((fa - fp) / act)
            else:
                pl.append(lm)
                pf.append(fp)
    return CurveSamples(np.array(al), np.array(af), np.array(pl), np.array(pf))


def fit_curve_shape(
    samples: CurveSamples,
    lmin_grid: np.ndarray | None = None,
    lmax_grid: np.ndarray | None = None,
) -> dict[str, float]:
    """Least-squares MuJoCo curve shapes for a source's force-length samples.

    MuJoCo evaluates the active curve from ``gainprm`` (``lmin``, ``lmax``) and
    the passive curve from ``biasprm`` (its own ``lmax``, ``fpmax``), so the two
    are fitted separately, each over a grid (``fpmax`` is linear and solved in
    closed form). A shared ``lmax`` cannot follow both: on the Thelen samples
    it doubles the passive force at 1.25-1.35 optimal lengths.

    Args:
        samples: Output of :func:`curve_samples`.
        lmin_grid: Candidate ``lmin`` (default 0 to 0.9 by 0.01).
        lmax_grid: Candidate active and passive ``lmax`` (default 1.1 to 2.5 by 0.01).

    Returns:
        ``lmin``, ``lmax``, ``passive_lmax``, ``fpmax``, the RMS errors
        ``rms_active`` and ``rms_passive`` (in units of ``F_max``) and the
        sample counts.
    """
    lmin_grid = np.arange(0.0, 0.9001, 0.01) if lmin_grid is None else lmin_grid
    lmax_grid = np.arange(1.1, 2.5001, 0.01) if lmax_grid is None else lmax_grid
    al, af = _thin(samples.active_l, samples.active_f)
    pl, pf = _thin(samples.passive_l, samples.passive_f)
    best_a = (np.inf, 0.0, 0.0)
    best_p = (np.inf, 0.0, 0.0)
    for lmax in lmax_grid:
        g = mujoco_passive_fl(pl, lmax, 1.0)
        gg = float(g @ g)
        fpmax = float(g @ pf) / gg if gg > 0 else 0.0
        sse_p = float(((fpmax * g - pf) ** 2).sum())
        if sse_p < best_p[0]:
            best_p = (sse_p, float(lmax), fpmax)
        for lmin in lmin_grid:
            res = mujoco_active_fl(al, lmin, lmax) - af
            sse_a = float(res @ res)
            if sse_a < best_a[0]:
                best_a = (sse_a, float(lmin), float(lmax))
    return {
        "lmin": round(best_a[1], 4),
        "lmax": round(best_a[2], 4),
        "passive_lmax": round(best_p[1], 4),
        "fpmax": round(best_p[2], 4),
        "rms_active": float(np.sqrt(best_a[0] / max(al.size, 1))),
        "rms_passive": float(np.sqrt(best_p[0] / max(pl.size, 1))),
        "n_active": int(samples.active_l.size),
        "n_passive": int(samples.passive_l.size),
    }


FIT_SAMPLES = 4000
"""Samples per curve kept by the fit (evenly spaced after sorting by length)."""


def _thin(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x, kind="stable")
    keep = order[np.linspace(0, x.size - 1, min(x.size, FIT_SAMPLES)).astype(int)]
    return x[keep], y[keep]


def _left_partner(name: str, names: set[str]) -> str | None:
    for cand in (name + "_l", name[:-2] + "_l" if name.endswith("_r") else None):
        if cand and cand in names:
            return cand
    return None


def derive_rows(
    model: mujoco.MjModel,
    lengths: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ranges: Mapping[str, tuple[float, float]],
    curves: Mapping[str, Mapping[str, float]],
    derived_root: Path,
) -> list[dict[str, Any]]:
    """Table rows of every owned muscle of *model* (right side, then its mirror).

    Args:
        model: Compiled model the lengths and ranges were taken on.
        lengths: Output of :func:`reference_lengths`, merged over sources.
        ranges: Swept ``(lo, hi)`` path length per actuator name, both sides.
        curves: Curve shape per family (:func:`fit_curve_shape`) with
            ``fvmax`` and ``vmax`` added.
        derived_root: ``biomech_refs/opensim_models/derived``.

    Returns:
        Row dicts with the keys of :data:`COLUMNS`.
    """
    names = [model.actuator(a).name for a in range(model.nu)]
    name_set = set(names)
    owned = owned_muscles(names)
    params: dict[str, dict[str, dict[str, str]]] = {}
    for sid in SOURCES:
        with (Path(derived_root) / sid / "muscle_params.csv").open(newline="") as fh:
            params[sid] = {r["muscle"]: r for r in csv.DictReader(fh)}
    src = dict(zip(names, assign_sources(names)))
    from myosuite.biomechanics.fullbody_parity import KinematicProbe  # noqa: PLC0415

    probe = KinematicProbe(model)
    probe.set(probe.default_qpos())
    neutral = probe.data.actuator_length.copy()
    out = []
    for name in owned:
        if name.endswith("_l") and (
            name[:-2] in name_set or name[:-2] + "_r" in name_set
        ):
            continue
        partner = _left_partner(name, name_set)
        lo, hi = ranges[name]
        if partner is not None:
            lo, hi = min(lo, ranges[partner][0]), max(hi, ranges[partner][1])
        sid, osim_name = src[name]
        curve = curves[CURVE_FAMILY[sid]]
        a = names.index(name)
        row: dict[str, Any] = {
            "source": f"{sid}:{osim_name}" if sid else "",
            "lmin": curve["lmin"],
            "lmax": curve["lmax"],
            "passive_lmax": curve["passive_lmax"],
            "fpmax": curve["fpmax"],
            "fvmax": curve["fvmax"],
            "vmax_lopt_s": curve["vmax"],
        }
        if sid in SOURCES and sid not in RULE_C_SOURCES:
            p = params[sid][osim_name]
            l_opt = float(p["optimal_fiber_length_m"])
            l_ts = float(p["tendon_slack_length_m"])
            alpha = float(p["pennation_angle_rad"])
            row.update(
                f_max_n=float(p["max_isometric_force_n"]) * float(np.cos(alpha)),
                l_opt_m=l_opt,
                vmax_lopt_s=float(p["max_contraction_velocity_lopt_s"]),
            )
            if name in lengths:
                l_osim, l_mj = lengths[name]
                lnorm = rigid_fiber_length(l_osim, l_opt, l_ts, alpha)
                l_tendon = float(np.median(l_mj - l_opt * lnorm))
                err = (l_mj - l_tendon) / l_opt - lnorm
                l_guard = guard_length(curve["passive_lmax"], curve["fpmax"])
                shift = (
                    max((float(neutral[a]) - l_tendon) / l_opt - l_guard, 0.0) * l_opt
                )
                row.update(
                    rule="a_guard" if shift > 0 else "a",
                    l_tendon_m=l_tendon + shift,
                    guard_shift_m=shift,
                    path_offset_m=l_tendon - (l_ts + l_opt * np.cos(alpha) - l_opt),
                    fiber_err_p90=float(np.percentile(np.abs(err), 90)),
                    n_samples=int(lnorm.size),
                    osim_lnorm_min=float(lnorm.min()),
                    osim_lnorm_max=float(lnorm.max()),
                )
            else:
                # The source sweeps no coordinate this muscle spans (both ends on
                # one segment): optimal fibre length at the neutral pose.
                row.update(
                    rule="a_neutral",
                    l_tendon_m=float(neutral[a]) - l_opt,
                    guard_shift_m="",
                    path_offset_m="",
                    fiber_err_p90="",
                    n_samples=0,
                    osim_lnorm_min="",
                    osim_lnorm_max="",
                )
        else:
            r0, r1 = RULE_C_RANGE
            l_opt = (hi - lo) / (r1 - r0)
            row.update(
                rule="c",
                f_max_n=_peak_force(model, a),
                l_opt_m=l_opt,
                l_tendon_m=lo - r0 * l_opt,
                guard_shift_m="",
                path_offset_m="",
                fiber_err_p90="",
                n_samples=0,
                osim_lnorm_min="",
                osim_lnorm_max="",
            )
        pad = max(RANGE_MARGIN * (hi - lo), MIN_PAD)
        row.update(lr_min_m=lo - pad, lr_max_m=hi + pad)
        for n in (name, partner):
            if n is not None:
                out.append({**row, "muscle": n})
    return out


def _peak_force(model: mujoco.MjModel, a: int) -> float:
    f0 = float(model.actuator_gainprm[a, 2])
    return (
        f0 if f0 > 0 else float(model.actuator_gainprm[a, 3] / model.actuator_acc0[a])
    )


def _check_manifest(refs_dir: Path, rels: Sequence[str]) -> dict[str, str]:
    manifest = json.loads((refs_dir / "manifest.json").read_text())
    shas = {}
    for rel in rels:
        expected = manifest_entry(manifest, rel)["sha256"]
        actual = sha256_file(refs_dir / rel)
        if actual != expected:
            raise ValueError(f"{rel}: sha256 {actual} != manifest {expected}")
        shas[rel] = actual
    return shas


GENERATION_CONFIGS: Mapping[str, FullbodyV2SpecConfig] = {
    "default": FullbodyV2SpecConfig.rigid(
        enable_fingers=True, enable_muscle_params=False
    ),
    "reconciled_spine": FullbodyV2SpecConfig.rigid(
        enable_fingers=True,
        enable_muscle_params=False,
        enable_flexible_spine=True,
        spine_compliant_axes=(),
    ),
}
"""Builds whose swept path ranges the length ranges cover (fingers on, so the
hand muscles are included; every other muscle's path is the same without them),
on :meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.rigid`, the default the
tables were generated on. ``default`` also gives the reference lengths."""


def regenerate_tables(
    refs_dir: Path,
    out_dir: Path = DATA_DIR,
    n_random: int = 2000,
    curve_stride: int = 1,
) -> tuple[Path, Path]:
    """Rewrite :data:`TABLE_FILE` and :data:`CURVES_FILE` from staged ``biomech_refs``.

    Checks the sha256 of every reference file it reads against
    ``manifest.json`` and records them in the headers.

    Args:
        refs_dir: The ``biomech_refs`` root.
        out_dir: Where to write the two files.
        n_random: Random poses per build of :func:`path_length_ranges`.
        curve_stride: Row stride of :func:`curve_samples`.

    Returns:
        Paths of the table and the curve file.
    """
    import myo_sim  # noqa: PLC0415

    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
    )

    refs_dir = Path(refs_dir)
    derived = refs_dir / "opensim_models" / "derived"
    rels = [
        f"opensim_models/derived/{sid}/{f}"
        for sid in SOURCES
        for f in (
            "muscle_params.csv",
            "moment_arms.csv",
            "poses.json",
            "coordinate_map_myo_sim.json",
        )
    ] + [
        f"opensim_models/derived/{sid}/isometric_muscle_force.csv"
        for sid in sorted(set(CURVE_FAMILY.values()))
    ]
    shas = _check_manifest(refs_dir, rels)

    curves: dict[str, dict[str, Any]] = {}
    for fam in sorted(set(CURVE_FAMILY.values())):
        with (derived / fam / "muscle_params.csv").open(newline="") as fh:
            p = list(csv.DictReader(fh))
        f_max = {r["muscle"]: float(r["max_isometric_force_n"]) for r in p}
        fit = fit_curve_shape(curve_samples(derived / fam, f_max, curve_stride))
        fv = {
            r.get("ForceVelocityCurve.max_eccentric_velocity_force_multiplier")
            or r.get("Flen")
            or ""
            for r in p
        }
        vmax = {r["max_contraction_velocity_lopt_s"] for r in p}
        if len(fv) != 1 or "" in fv or len(vmax) != 1:
            raise ValueError(f"{fam}: muscles differ in fvmax {fv} or vmax {vmax}")
        curves[fam] = {**fit, "fvmax": float(fv.pop()), "vmax": float(vmax.pop())}

    ranges: dict[str, tuple[float, float]] = {}
    model = None
    for key, cfg in GENERATION_CONFIGS.items():
        m = build_fullbody_v2_spec(cfg).compile()
        names = [m.actuator(a).name for a in range(m.nu)]
        owned = owned_muscles(names)
        ids = [names.index(n) for n in owned]
        lo, hi = path_length_ranges(m, ids, n_random=n_random)
        for n, a, b in zip(owned, lo, hi):
            old = ranges.get(n, (np.inf, -np.inf))
            ranges[n] = (min(old[0], float(a)), max(old[1], float(b)))
        if key == "default":
            model = m
    assert model is not None
    lengths: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid in SOURCES:
        if sid not in RULE_C_SOURCES:
            lengths.update(reference_lengths(model, derived, sid))
    rows = derive_rows(model, lengths, ranges, curves, derived)

    out_dir = Path(out_dir)
    header = [
        "# generator: myosuite.core.fullbody_v2.muscle_params.regenerate_tables",
        f"# myo_sim: {myo_sim.__version__}; mujoco: {mujoco.__version__}",
        "# builds: " + "; ".join(f"{k}={v}" for k, v in _cfg_summary().items()),
        f"# n_random: {n_random}; range_margin: {RANGE_MARGIN}; rule_c_range: {RULE_C_RANGE}",
        *(f"# sha256 biomech_refs/{k}: {v}" for k, v in sorted(shas.items())),
        "# units: N, m, L0, L0/s",
    ]
    table = out_dir / TABLE_FILE.name
    with table.open("w", newline="") as fh:
        fh.write("\n".join(header) + "\n")
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r[k]) for k in COLUMNS})
    curve_file = out_dir / CURVES_FILE.name
    curve_file.write_text(
        json.dumps(
            {
                "generator": "myosuite.core.fullbody_v2.muscle_params.regenerate_tables",
                "fit_range": list(FIT_RANGE),
                "families": curves,
                "sha256": {f"biomech_refs/{k}": v for k, v in sorted(shas.items())},
            },
            indent=2,
        )
        + "\n"
    )
    return table, curve_file


def _cfg_summary() -> dict[str, str]:
    base = FullbodyV2SpecConfig.rigid()
    out = {}
    for key, cfg in GENERATION_CONFIGS.items():
        diff = {
            f.name: getattr(cfg, f.name)
            for f in dataclasses.fields(cfg)
            if getattr(cfg, f.name) != getattr(base, f.name)
        }
        out[key] = ",".join(f"{k}={v}" for k, v in diff.items()) or "defaults"
    return out


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return repr(round(float(v), 9))
    return str(v)
