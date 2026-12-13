# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Controller-independent ("model-only") validation checks of a full-body muscle model.

Every check takes a compiled :class:`mujoco.MjModel` (or an :class:`mujoco.MjSpec`
when it must edit the model) and returns a
:class:`~myosuite.biomechanics.parity_contracts.CheckResult`. Results are
measurements: with ``gate=False`` (the default) a result is ``measured`` and its
targets are only recorded; with ``gate=True`` it is ``pass``/``fail``.

Conventions used throughout:

* **Sides.** A name is right/left when one of its ``_``-separated tokens is
  ``r``/``right`` or ``l``/``left`` (``femur_r``, ``r_foot_col1``,
  ``LTpT_T12_l_LTpT_t12_R-P1``, ``s_glenohum_ligament_left``). A left name pairs with
  the name whose side tokens are swapped or, failing that, with the name without its
  left token (the arms name the right side without a suffix: ``DELT1`` /
  ``DELT1_l``). Unpaired names are reported, never dropped.
* **Mirror.** The sagittal plane is found from the paired bodies at the
  coupling-projected default pose. An element of a mirrored pair of parent bodies is
  compared in the parent-body frame, ``p_L ≈ M p_R`` with
  ``M = R_L^T S R_R`` (``S`` the world reflection), snapped to a signed permutation
  when within :data:`SNAP_TOLERANCE`; on a midline body the plane passes through the
  body origin. Midline joints get a sign too: ``+1`` if the axis is normal to the
  sagittal plane (flexion), ``-1`` if it lies in it (bending, axial rotation). Hinge axes are pseudovectors (``a_L ≈ s (-M a_R)``), slide axes
  polar vectors (``a_L ≈ s M a_R``), where ``s = ±1`` is the joint's sign convention:
  ``s = +1`` means equal coordinate values give mirrored poses.
* **Moment arms** follow OpenSim: ``r = -dL/dq`` along the coordinate with every
  coupled joint following its polynomial (:mod:`myo_sim.physics.joint_coupling`).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from myo_sim.physics.joint_coupling import JointCouplings, project_joint_couplings
from myo_sim.scaling import model_digest as _myo_sim_digest

from myosuite.physics import elastic_muscle as em
from myosuite.biomechanics.parity_contracts import (
    CheckResult,
    OpenSimRefBundle,
    Threshold,
    jsonable,
)

_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_WRAP_JOINT = int(mujoco.mjtWrap.mjWRAP_JOINT)
_WRAP_PULLEY = int(mujoco.mjtWrap.mjWRAP_PULLEY)
_WRAP_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)
_WRAP_SPHERE = int(mujoco.mjtWrap.mjWRAP_SPHERE)
_WRAP_CYLINDER = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)
_EQ_CONNECT = int(mujoco.mjtEq.mjEQ_CONNECT)
_EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)
_DYN_MUSCLE = int(mujoco.mjtDyn.mjDYN_MUSCLE)
_TRN_TENDON = int(mujoco.mjtTrn.mjTRN_TENDON)
_CNSTR_EQUALITY = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)

NATIVE_MODEL_ID = "myo_sim:myofullbody"
V1_MODEL_ID = "musclemimic_models:myofullbody"
# ``--model v2``: the v2 builder at its default config (on branches that have it).
V2_BUILDER = "myosuite.core.fullbody_v2:build_fullbody_v2_spec"

# Solver settings the Mimic full-body env trains each model with: the musclemimic_models
# body uses 4/8 iterations with eulerdamp off (``default_mimic_fullbody_config``); the
# native myo_sim body keeps its own 100/50 with eulerdamp on.
MIMIC_SOLVER = {
    "integrator": "euler",
    "timestep": 0.002,
    "iterations": 4,
    "ls_iterations": 8,
    "disable_eulerdamp": True,
}
NATIVE_SOLVER = {
    "integrator": "euler",
    "timestep": 0.002,
    "iterations": 100,
    "ls_iterations": 50,
    "disable_eulerdamp": False,
}
# Integrator-benchmark solver budgets: (iterations, ls_iterations, Euler eulerdamp off).
SOLVER_BUDGETS: tuple[tuple[int, int, bool], ...] = ((4, 8, True), (100, 50, False))

# Targets from tasks/todo.md (Validation Architecture, Phase 1-3 gates). The baseline
# run records them; pass/fail lines are fixed after Job 0.
_PLAN = "tasks/todo.md Validation Architecture"
TARGETS: dict[str, Threshold] = {
    "static_pos": Threshold(
        "max_pos_dev_m", 1e-6, "<", "m", f"{_PLAN}: exact L/R symmetry"
    ),
    "mirror_ma": Threshold(
        "max_abs_dma_m", 1e-4, "<", "m", "Phase 1 gate: |Δma| < 0.1 mm"
    ),
    "mirror_f": Threshold(
        "max_abs_dF_n", 1e-3, "<", "N", "Phase 1 gate: |ΔF_iso| < 1 mN"
    ),
    "energy": Threshold(
        "max_rel_drift", 0.01, "<", "", f"{_PLAN}: RK4 passive drift < 1%"
    ),
    "eq_resid": Threshold(
        "eq_resid_max_m", 1e-4, "<", "m", "Phase 1 gate: equality residuals < 1e-4 m"
    ),
    "c0": Threshold("n_c0_jumps", 0, "==", "", "Phase 2 gate: zero C0 length jumps"),
    "hinge_median": Threshold(
        "hinge_median_abs_err_m", 5e-4, "<", "m", f"{_PLAN}: hinge median < 0.5 mm"
    ),
    "hinge_max": Threshold(
        "hinge_max_abs_err_m", 1e-3, "<", "m", f"{_PLAN}: hinge max < 1.0 mm"
    ),
    "multi_max": Threshold(
        "multi_max_abs_err_m", 3e-3, "<", "m", f"{_PLAN}: multi-DoF < 2-3 mm"
    ),
    "multi_r2": Threshold(
        "multi_min_r2", 0.98, ">", "", f"{_PLAN}: multi-DoF R² > 0.98"
    ),
    "torque": Threshold(
        "max_rel_torque_err", 0.10, "<", "", f"{_PLAN}: isometric torque < 5-10%"
    ),
    "warp_len": Threshold(
        "ten_length_max_abs_m_step0",
        1e-4,
        "<",
        "m",
        "Phase 2 gate: CPU/Warp wrapped length < 1e-4 m",
    ),
}

# Segment mass fractions of total body mass. de Leva P (1996) "Adjustments to
# Zatsiorsky-Seluyanov's segment inertia parameters", J Biomech 29(9):1223-1230,
# Table 4; Winter DA (2009) "Biomechanics and Motor Control of Human Movement", 4th
# ed., Table 4.1. Head = head + neck; trunk includes pelvis, clavicles and scapulae.
SEGMENT_MASS_FRACTIONS: dict[str, dict[str, float]] = {
    "head_neck": {"de_leva_male": 0.0694, "de_leva_female": 0.0668, "winter": 0.081},
    "trunk": {"de_leva_male": 0.4346, "de_leva_female": 0.4257, "winter": 0.497},
    "upper_arm": {"de_leva_male": 0.0271, "de_leva_female": 0.0255, "winter": 0.028},
    "forearm": {"de_leva_male": 0.0162, "de_leva_female": 0.0138, "winter": 0.016},
    "hand": {"de_leva_male": 0.0061, "de_leva_female": 0.0056, "winter": 0.006},
    "thigh": {"de_leva_male": 0.1416, "de_leva_female": 0.1478, "winter": 0.100},
    "shank": {"de_leva_male": 0.0433, "de_leva_female": 0.0481, "winter": 0.0465},
    "foot": {"de_leva_male": 0.0137, "de_leva_female": 0.0129, "winter": 0.0145},
}
# Segment of a body: its nearest ancestor (or itself) whose side-free name matches.
SEGMENT_ROOTS: tuple[tuple[str, str], ...] = (
    ("foot", r"talus"),
    ("shank", r"tibia"),
    ("thigh", r"femur"),
    ("hand", r"lunate"),
    ("forearm", r"ulna"),
    ("upper_arm", r"humerus"),
    # cerv1-cerv7: the vertebrae of the muscled neck (enable_neck).
    ("head_neck", r"head_attach|neck|head|cerv\d"),
)
SEGMENT_TOLERANCE = 0.25

# OpenSim Rajagopal 2016 coordinate -> (MuJoCo joint, sign). Verified against
# Rajagopal2016.osim: equal names, equal ranges, and equal effective axes (OpenSim
# hip_l rotation2/3 use LinearFunction coefficient -1, matching the MuJoCo axes
# (-1,0,0)/(0,-1,0)); knee flexion is positive in both. knee_angle_*_beta (patella)
# and the knee translations are dependent in both models (CoordinateCoupler /
# SimmSpline vs mjEQ_JOINT polynomials) and follow knee_angle_*. pelvis_* move the
# whole body rigidly and do not change muscle lengths. lumbar_* map to the master
# lumbar joints of the Christophy torso (same axes z/x/y), an approximation: the
# torso differs from Rajagopal's single back joint.
RAJAGOPAL_COORDINATE_MAP: dict[str, tuple[str, float]] = {
    **{
        f"{c}_{s}": (f"{c}_{s}", 1.0)
        for s in ("r", "l")
        for c in (
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "knee_angle",
            "ankle_angle",
            "subtalar_angle",
            "mtp_angle",
        )
    },
    "lumbar_extension": ("flex_extension", 1.0),
    "lumbar_bending": ("lat_bending", 1.0),
    "lumbar_rotation": ("axial_rotation", 1.0),
}
RAJAGOPAL_IGNORED_COORDINATES = frozenset(
    {
        "pelvis_tilt",
        "pelvis_list",
        "pelvis_rotation",
        "pelvis_tx",
        "pelvis_ty",
        "pelvis_tz",
        "knee_angle_r_beta",
        "knee_angle_l_beta",
    }
)


@dataclasses.dataclass(frozen=True)
class ReferenceWindow:
    """Reference samples whose length (and exact moment arm) is not a path's.

    A sample of a muscle matching *muscle* is in the window when coordinate
    ``coordinate.format(side=<the muscle's side>)`` (the swept value, else the
    pose's, else 0) lies in ``[lo_rad, hi_rad)``. In the window the length is not
    compared, the moment arm about that coordinate is scored against OpenSim's
    ``computeMomentArm`` (``moment_arm_m``), and the muscle is left out of the
    isometric torque on both sides. The counts are reported.

    Attributes:
        muscle: Regex on the reference muscle name.
        coordinate: Side-templated OpenSim coordinate (``"knee_angle_{side}"``).
        lo_rad: Window start (inclusive).
        hi_rad: Window end (exclusive).
        reason: Why the reference is not a path length there.
    """

    muscle: str
    coordinate: str
    lo_rad: float
    hi_rad: float
    reason: str


RAJAGOPAL_REFERENCE_WINDOWS: tuple[ReferenceWindow, ...] = (
    ReferenceWindow(
        muscle=r"^gas(med|lat)_[rl]$",
        coordinate="knee_angle_{side}",
        lo_rad=float(-np.pi),
        hi_rad=float(np.radians(26.0)),
        reason=(
            "both gastrocnemius wrap cylinders active (knee flexion below ~26 deg): "
            "OpenSim reports an MTU length shorter than any path around the shank "
            "cylinder (gasmed at full extension 456.71 mm vs its own drawn path "
            "462.96 mm), so moment_arm_fd_m is an artifact there; computeMomentArm "
            "(moment_arm_m) is the consistent value "
            "(test_fullbody_v2_p1_wrapping, "
            "<biomech_refs>/myosuite_fullbody_v2/wrapping_rajagopal_refs.json)"
        ),
    ),
)
"""Reference windows of Rajagopal 2016 (see :class:`ReferenceWindow`)."""

RAJAGOPAL_REFERENCE_NOTES: tuple[str, ...] = (
    "glmax1/glmax2: OpenSim's own path jumps inside the joint range where a femoral "
    "point enters the Gmax*_at_pelvis cylinder and the wrap is dropped: glmax1 by "
    "3.8 mm at hip flexion 30 deg between rotation -31 and -30 deg, and by "
    "0.3-0.6 mm (glmax1, glmax2) at flexion 45 deg near rotation -40 deg; samples "
    "near those poses see a reference that is not smooth. Recorded as a caveat, "
    "not excluded (test_fullbody_v2_p1_wrapping."
    "test_opensim_gluteus_cylinder_jumps_inside_the_joint_range).",
)
"""Documented caveats of the Rajagopal 2016 reference that are not excluded."""

# Hinge/simple vs multi-DoF groups of the moment-arm targets.
COORDINATE_GROUPS: dict[str, str] = {
    "hip_flexion": "multi",
    "hip_adduction": "multi",
    "hip_rotation": "multi",
    "knee_angle": "hinge",
    "ankle_angle": "hinge",
    "subtalar_angle": "hinge",
    "mtp_angle": "hinge",
}


# --- model loading -----------------------------------------------------------


def load_named_spec(
    name: str, *, disable_fingers: bool = False
) -> tuple[mujoco.MjSpec, str]:
    """Load a full-body spec by name.

    Args:
        name: ``"native"`` (``myo_sim.load_spec("myofullbody")``), ``"v1"`` (the
            ``musclemimic_models`` full body with only the floor kept from its scene,
            at the release :func:`resolve_models_version` picks, as the Mimic env loads
            it), ``"v2"`` (``myosuite.core.fullbody_v2.build_fullbody_v2_spec`` at its
            default config, where that module exists) or ``"package.module:callable"``
            returning an ``MjSpec``.
        disable_fingers: Remove the finger joints, muscles and tendons the way the
            Mimic env does (this path also adds the Mimic tracking sites and sets the
            muscle ``ctrlrange`` to ``[-1, 1]``, as the env does).

    Returns:
        The uncompiled spec and a model id.

    Raises:
        ValueError: For an unknown name or a callable that does not return an MjSpec.
    """
    from ml_collections import config_dict  # noqa: PLC0415

    from myosuite.integrations.musclemimic import fullbody_model as fb  # noqa: PLC0415

    if name == "native":
        if disable_fingers:
            cfg = config_dict.create(disable_fingers=True)
            return fb.build_native_mimic_fullbody_spec(
                cfg
            ), f"{NATIVE_MODEL_ID}[no-fingers]"
        import myo_sim  # noqa: PLC0415

        return myo_sim.load_spec("myofullbody"), NATIVE_MODEL_ID
    if name == "v1":
        from myosuite.integrations.musclemimic.model_versions import (  # noqa: PLC0415
            apply_models_version,
            resolve_models_version,
        )

        cfg = fb.default_mimic_fullbody_config()
        version = resolve_models_version(cfg)
        model_id = f"{V1_MODEL_ID}@{version}"
        if disable_fingers:
            cfg.disable_fingers = True
            spec, _ = fb.build_mimic_fullbody_spec(cfg)
            return spec, f"{model_id}[no-fingers]"
        spec = fb.load_spec_with_floor_only_upstream_scene(
            fb.resolve_mimic_fullbody_xml(cfg)
        )
        apply_models_version(spec, version)
        return spec, model_id
    if name == "v2":
        v2 = importlib.import_module(V2_BUILDER.split(":")[0])
        return v2.build_fullbody_v2_spec(
            v2.FullbodyV2SpecConfig()
        ), "myofullbody_v2[default]"
    if ":" in name:
        module, attr = name.split(":", 1)
        spec = getattr(importlib.import_module(module), attr)()
        if not isinstance(spec, mujoco.MjSpec):
            raise ValueError(f"{name} returned {type(spec).__name__}, not an MjSpec")
        return spec, name
    raise ValueError(f"unknown model {name!r}: use native, v1 or module:callable")


def model_digest(model: mujoco.MjModel) -> str:
    """SHA-256 over every path-free field of the compiled model (:func:`myo_sim.scaling.model_digest`).

    Covers all arrays, names and options (solver references, contact parameters,
    the friction cone, ...), so two models share a digest only when MuJoCo compiled
    them identically.
    """
    return _myo_sim_digest(model)


def model_summary(model: mujoco.MjModel) -> dict[str, Any]:
    """Sizes and solver options of *model*."""
    return {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "na": model.na,
        "ntendon": model.ntendon,
        "neq": model.neq,
        "nbody": model.nbody,
        "njnt": model.njnt,
        "ngeom": model.ngeom,
        "nsite": model.nsite,
        "nwrap": model.nwrap,
        "npair": model.npair,
        "nexclude": model.nexclude,
        "total_mass_kg": float(model.body_mass.sum()),
        "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
        "timestep": float(model.opt.timestep),
        "iterations": int(model.opt.iterations),
        "ls_iterations": int(model.opt.ls_iterations),
    }


# --- shared helpers ----------------------------------------------------------


def _finish(
    name: str,
    metrics: Mapping[str, Any],
    thresholds: Sequence[Threshold],
    *,
    gate: bool,
    details: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    reason: str | None = None,
    started: float | None = None,
) -> CheckResult:
    """A result whose status is gated on *thresholds* only when *gate*."""
    met = {t.metric: t.met_by(metrics.get(t.metric)) for t in thresholds}
    if gate:
        status = "fail" if any(v is False for v in met.values()) else "pass"
    else:
        status = "measured"
    return CheckResult(
        name=name,
        status=status,
        metrics=jsonable(dict(metrics)),
        thresholds=tuple(thresholds),
        targets_met=met,
        reason=reason,
        details=jsonable(dict(details or {})),
        config=jsonable(dict(config or {})),
        runtime_s=round(time.perf_counter() - started, 3) if started else 0.0,
    )


def not_run(
    name: str, reason: str, *, config: Mapping[str, Any] | None = None
) -> CheckResult:
    """A ``not_run`` result with its reason."""
    return CheckResult(
        name=name, status="not_run", reason=reason, config=jsonable(dict(config or {}))
    )


def _name(model: mujoco.MjModel, objtype: mujoco.mjtObj, idx: int) -> str:
    return mujoco.mj_id2name(model, objtype, int(idx)) or ""


def _names(model: mujoco.MjModel, objtype: mujoco.mjtObj, n: int) -> list[str]:
    return [_name(model, objtype, i) for i in range(n)]


_RIGHT, _LEFT = frozenset({"r", "right"}), frozenset({"l", "left"})
_SWAP = {"r": "l", "l": "r", "right": "left", "left": "right"}
# A side token is a whole ``_``-separated token, or ``r``/``l`` before a hyphen (``r-P1``).
_SIDE_TOKEN = re.compile(r"^(right|left|r|l)(-.*)?$")


def _token_side(token: str) -> tuple[str, str] | None:
    """``(side word, rest)`` of a side token, else ``None``."""
    m = _SIDE_TOKEN.match(token)
    if m is None or (m.group(2) and m.group(1) not in ("r", "l")):
        return None
    return m.group(1), m.group(2) or ""


def name_side(name: str) -> str:
    """``"R"``, ``"L"``, ``"mixed"`` or ``"none"`` from the side tokens of *name*."""
    sides = {s for s in (_token_side(t) for t in name.split("_")) if s}
    right = any(w in _RIGHT for w, _ in sides)
    left = any(w in _LEFT for w, _ in sides)
    return "mixed" if right and left else "R" if right else "L" if left else "none"


def _swap_sides(name: str, last_only: bool = False) -> str:
    toks = name.split("_")
    idx = [i for i, t in enumerate(toks) if _token_side(t)]
    for i in idx[-1:] if last_only else idx:
        word, rest = _token_side(toks[i])
        toks[i] = _SWAP[word] + rest
    return "_".join(toks)


def _strip_left(name: str) -> str:
    out = []
    for t in name.split("_"):
        side = _token_side(t)
        if side and side[0] in _LEFT:
            if side[1]:
                out.append(side[1].lstrip("-"))
            continue
        out.append(t)
    return "_".join(out)


@dataclasses.dataclass(frozen=True)
class NamePairing:
    """Right/left pairing of one kind of named element.

    Attributes:
        pairs: ``(right, left)`` names.
        unpaired_right: Right-side names without a left partner.
        unpaired_left: Left-side names without a right partner.
        midline: Side-free names that were not used as the right of a pair.
        unnamed: Number of unnamed elements (not pairable).
        irregular: ``(right, left, rule)`` of pairs found only by a fallback rule
            (``swap_last``: only the last side token differs; ``casefold``: the names
            differ in letter case), i.e. naming inconsistencies.
    """

    pairs: tuple[tuple[str, str], ...]
    unpaired_right: tuple[str, ...]
    unpaired_left: tuple[str, ...]
    midline: tuple[str, ...]
    unnamed: int
    irregular: tuple[tuple[str, str, str], ...] = ()

    def partner(self) -> dict[str, str]:
        """Map from each paired name to its partner (both directions)."""
        out = {r: left for r, left in self.pairs}
        out.update({left: r for r, left in self.pairs})
        return out


def pair_names(names: Iterable[str]) -> NamePairing:
    """Pair right/left names (see the module docstring for the convention).

    Args:
        names: Element names; empty names are counted as unnamed.

    Returns:
        The pairing, with every name accounted for.
    """
    names = list(names)
    named = [n for n in names if n]
    pool = set(named)
    folded: dict[str, list[str]] = defaultdict(list)
    for n in named:
        folded[n.casefold()].append(n)
    used: set[str] = set()
    pairs: list[tuple[str, str]] = []
    irregular: list[tuple[str, str, str]] = []

    def free(candidate: str, side: str) -> bool:
        return (
            candidate in pool and candidate not in used and name_side(candidate) == side
        )

    leftovers = []
    for n in named:
        if name_side(n) != "L":
            continue
        swapped, stripped = _swap_sides(n), _strip_left(n)
        right = (
            swapped
            if free(swapped, "R")
            else stripped
            if free(stripped, "none")
            else None
        )
        if right is None:
            leftovers.append(n)
            continue
        used.update((right, n))
        pairs.append((right, n))
    unpaired_left: list[str] = []
    for n in leftovers:
        # Fallbacks: only the last side token flips (``x_l_..._r`` / ``x_l_..._l``), or case differs.
        last = _swap_sides(n, last_only=True)
        cands = (
            [(last, "swap_last")]
            if last in pool and last not in used and name_side(last) == "mixed"
            else []
        )
        for c in (_swap_sides(n), _strip_left(n)):
            cands += [
                (x, "casefold")
                for x in folded.get(c.casefold(), [])
                if x not in used and name_side(x) in ("R", "none")
            ]
        if not cands:
            unpaired_left.append(n)
            continue
        right, rule = cands[0]
        used.update((right, n))
        pairs.append((right, n))
        irregular.append((right, n, rule))
    return NamePairing(
        pairs=tuple(pairs),
        unpaired_right=tuple(
            n for n in named if name_side(n) in ("R", "mixed") and n not in used
        ),
        unpaired_left=tuple(unpaired_left),
        midline=tuple(n for n in named if name_side(n) == "none" and n not in used),
        unnamed=len(names) - len(named),
        irregular=tuple(irregular),
    )


def _pairing_summary(p: NamePairing, limit: int = 200) -> dict[str, Any]:
    return {
        "n_pairs": len(p.pairs),
        "n_midline": len(p.midline),
        "n_unnamed": p.unnamed,
        "unpaired_right": list(p.unpaired_right[:limit]),
        "unpaired_left": list(p.unpaired_left[:limit]),
        "n_unpaired_right": len(p.unpaired_right),
        "n_unpaired_left": len(p.unpaired_left),
        "irregular_pairs": [list(x) for x in p.irregular[:limit]],
    }


def independent_joints(
    model: mujoco.MjModel, couplings: JointCouplings | None = None
) -> list[int]:
    """Hinge and slide joints that are neither coupled to a master nor locked."""
    c = couplings or JointCouplings.from_model(model)
    driven = set(np.asarray(c.dep_qpos).tolist()) | set(
        np.asarray(c.locked_qpos).tolist()
    )
    return [
        j
        for j in range(model.njnt)
        if int(model.jnt_type[j]) in (_HINGE, _SLIDE)
        and int(model.jnt_qposadr[j]) not in driven
    ]


def joint_sweep_range(model: mujoco.MjModel, joint: int) -> tuple[float, float]:
    """The joint's range, or ±1 rad / ±0.01 m when it is unlimited."""
    if model.jnt_limited[joint]:
        lo, hi = model.jnt_range[joint]
        return float(lo), float(hi)
    return (-1.0, 1.0) if int(model.jnt_type[joint]) == _HINGE else (-0.01, 0.01)


class KinematicProbe:
    """Position-level evaluation (kinematics, tendons, transmission) at set joint values.

    Every configuration is coupling-projected before evaluation, so dependent joints
    (knee translations, patella, shoulder rhythm, lumbar distribution) follow their
    masters as MuJoCo's equality constraints would hold them.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        """Bind to *model* (unchanged; a private ``MjData`` is used)."""
        self.model = model
        self.data = mujoco.MjData(model)
        self.couplings = JointCouplings.from_model(model)
        self._moment = np.zeros((model.nu, model.nv))
        self._tenJ = np.zeros((model.ntendon, model.nv))

    def default_qpos(self) -> np.ndarray:
        """``qpos0`` with the couplings projected."""
        q = self.model.qpos0.copy()
        project_joint_couplings(self.couplings, q)
        return q

    def set(self, qpos: np.ndarray, project: bool = True) -> None:
        """Project *qpos* (copied; unless not *project*) and run kinematics, tendons and transmission."""
        q = np.array(qpos, dtype=float)
        if project:
            project_joint_couplings(self.couplings, q)
        m, d = self.model, self.data
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        mujoco.mj_transmission(m, d)

    def direction(self, joint: int, qpos: np.ndarray | None = None) -> np.ndarray:
        """Joint-velocity direction of a unit rate of *joint*, with coupled joints following."""
        q = np.array(self.data.qpos if qpos is None else qpos, dtype=float)
        v = np.zeros(self.model.nv)
        v[self.model.jnt_dofadr[joint]] = 1.0
        project_joint_couplings(self.couplings, q, v)
        return v

    def moment(self) -> np.ndarray:
        """Dense ``(nu, nv)`` actuator moment ``dL_act/dq`` at the current state."""
        d = self.data
        mujoco.mju_sparse2dense(
            self._moment,
            d.actuator_moment,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
        )
        return self._moment

    def tendon_jacobian(self) -> np.ndarray:
        """Dense ``(ntendon, nv)`` tendon Jacobian at the current state."""
        m = self.model
        mujoco.mju_sparse2dense(
            self._tenJ, self.data.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind
        )
        return self._tenJ

    def muscle_force(self, actuators: Sequence[int], act: float) -> np.ndarray:
        """Muscle force (tension positive, N) at zero velocity and activation *act*.

        Elastic muscles report the tendon force at static fiber equilibrium.
        """
        m, d = self.model, self.data
        out = np.zeros(len(actuators))
        elastic = em.elastic_actuator_mask(m)[np.asarray(actuators, dtype=int)]
        if elastic.any():
            ids = np.asarray(actuators, dtype=int)[elastic]
            p = em.ElasticMuscleParams.from_model(m, ids)
            out[elastic] = em.isometric_state(p, d.actuator_length[ids], act).tension
        for k, a in enumerate(actuators):
            if elastic[k]:
                continue
            length = float(d.actuator_length[a])
            lr, acc0 = m.actuator_lengthrange[a], float(m.actuator_acc0[a])
            gain = mujoco.mju_muscleGain(
                length, 0.0, lr, acc0, m.actuator_gainprm[a, :9]
            )
            bias = mujoco.mju_muscleBias(length, lr, acc0, m.actuator_biasprm[a, :9])
            out[k] = -(gain * act + bias)
        return out


def peak_isometric_force(model: mujoco.MjModel, actuator: int) -> float:
    """``F0`` of a muscle: ``gainprm[2]``, or ``scale / acc0`` when it is negative.

    Elastic muscles: ``F_max`` (``gainprm[0]``).
    """
    if em.elastic_actuator_mask(model)[actuator]:
        return float(model.actuator_gainprm[actuator, 0])
    f0 = float(model.actuator_gainprm[actuator, 2])
    return (
        f0
        if f0 > 0
        else float(model.actuator_gainprm[actuator, 3] / model.actuator_acc0[actuator])
    )


def muscle_actuators(model: mujoco.MjModel) -> list[int]:
    """Indices of ``mjDYN_MUSCLE`` actuators and elastic muscles."""
    elastic = em.elastic_actuator_mask(model)
    return [
        a
        for a in range(model.nu)
        if int(model.actuator_dyntype[a]) == _DYN_MUSCLE or elastic[a]
    ]


# --- mirror geometry -----------------------------------------------------------


# A mirror map within this (max abs entry, ~3 deg) of a signed permutation is snapped to
# it, so a slightly rotated frame (e.g. the pelvis, 0.05 deg off the world axes) mirrors
# its authored local coordinates exactly; frame asymmetry is reported as body_orientation.
SNAP_TOLERANCE = 0.05


def _snap_signed_permutation(m: np.ndarray) -> np.ndarray | None:
    cols = np.argmax(np.abs(m), axis=1)
    if len(set(cols.tolist())) != 3:
        return None
    p = np.zeros((3, 3))
    for r, c in enumerate(cols):
        p[r, c] = np.sign(m[r, c])
    return p


class MirrorFrames:
    """Sagittal-plane reflection of a model at its coupling-projected default pose."""

    def __init__(
        self, model: mujoco.MjModel, body_pairs: Sequence[tuple[int, int]]
    ) -> None:
        """Find the sagittal plane from the paired bodies *body_pairs* ``(right, left)``."""
        probe = KinematicProbe(model)
        probe.set(probe.default_qpos())
        d = probe.data
        self.xpos = d.xpos.copy()
        self.xmat = d.xmat.reshape(-1, 3, 3).copy()
        diffs = [self.xpos[r] - self.xpos[left] for r, left in body_pairs]
        diffs = [v / np.linalg.norm(v) for v in diffs if np.linalg.norm(v) > 0.01]
        if not diffs:
            raise ValueError(
                "no mirrored body pairs more than 1 cm apart: cannot find the sagittal plane"
            )
        # Median: robust to the asymmetries this audit is looking for.
        n = np.median(diffs, axis=0)
        self.normal = n / np.linalg.norm(n)
        self.center = np.median(
            [(self.xpos[r] + self.xpos[left]) / 2 for r, left in body_pairs], axis=0
        )
        self.reflection = np.eye(3) - 2.0 * np.outer(self.normal, self.normal)
        self.normal_spread = float(max(np.linalg.norm(v - self.normal) for v in diffs))

    def local(self, body_r: int, body_l: int) -> tuple[np.ndarray, float]:
        """``M`` mapping right-body-frame vectors to the left body frame, and its snap error."""
        m = self.xmat[body_l].T @ self.reflection @ self.xmat[body_r]
        p = _snap_signed_permutation(m)
        if p is not None and np.abs(m - p).max() < SNAP_TOLERANCE:
            return p, float(np.abs(m - p).max())
        return m, float(np.abs(m - p).max()) if p is not None else 1.0

    def midline_offset(self, body: int) -> float:
        """Signed distance (m) of a body's origin from the sagittal plane."""
        return float(self.normal @ (self.xpos[body] - self.center))

    def expected_left(self, body_r: int, body_l: int, p_r: np.ndarray) -> np.ndarray:
        """Expected left-frame position of a point given in the right body's frame.

        On a midline body (``body_r == body_l``) the mirror plane passes through the
        body's origin, so a midline body's own offset from the global plane (reported
        separately) does not leak into its elements.
        """
        m, _ = self.local(body_r, body_l)
        return m @ p_r


@dataclasses.dataclass
class _Deviations:
    """Collects ``(category, right, left, value, note)`` rows over a tolerance."""

    tol: float
    rows: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    worst: dict[str, float] = dataclasses.field(
        default_factory=lambda: defaultdict(float)
    )

    def add(
        self, category: str, right: str, left: str, value: float, note: str = ""
    ) -> None:
        value = float(value)
        self.worst[category] = max(self.worst[category], value)
        if value > self.tol:
            self.rows.append(
                {
                    "category": category,
                    "right": right,
                    "left": left,
                    "value": value,
                    "note": note,
                }
            )


def _rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)


@dataclasses.dataclass(frozen=True)
class SymmetryMaps:
    """Element pairings and joint sign conventions shared by the symmetry checks.

    ``joint_sign`` holds the sign of every paired and midline hinge/slide joint;
    ``midline_axis_dev`` how far each midline joint axis is from lying normal to, or
    in, the sagittal plane.
    """

    bodies: NamePairing
    joints: NamePairing
    sites: NamePairing
    geoms: NamePairing
    tendons: NamePairing
    actuators: NamePairing
    equalities: NamePairing
    body_map: dict[int, int]
    joint_sign: dict[int, float]
    joint_pairs: tuple[tuple[int, int], ...]
    midline_axis_dev: dict[int, float]


def symmetry_maps(model: mujoco.MjModel) -> tuple[SymmetryMaps, MirrorFrames]:
    """Pair the model's elements and fix each paired joint's sign convention."""
    o = mujoco.mjtObj
    pb = pair_names(_names(model, o.mjOBJ_BODY, model.nbody))
    bid = {n: i for i, n in enumerate(_names(model, o.mjOBJ_BODY, model.nbody)) if n}
    body_pairs = [(bid[r], bid[left]) for r, left in pb.pairs]
    frames = MirrorFrames(model, body_pairs)
    body_map = {i: i for i in range(model.nbody)}
    for r, left in body_pairs:
        body_map[r] = left
    pj = pair_names(_names(model, o.mjOBJ_JOINT, model.njnt))
    joint_sign: dict[int, float] = {}
    joint_pairs = []
    for rn, ln in pj.pairs:
        jr, jl = model.joint(rn).id, model.joint(ln).id
        joint_pairs.append((jr, jl))
        if int(model.jnt_type[jr]) not in (_HINGE, _SLIDE):
            joint_sign[jr] = joint_sign[jl] = 1.0
            continue
        m, _ = frames.local(int(model.jnt_bodyid[jr]), int(model.jnt_bodyid[jl]))
        expected = m @ model.jnt_axis[jr]
        if int(model.jnt_type[jr]) == _HINGE:
            expected = -expected
        s = 1.0 if float(model.jnt_axis[jl] @ expected) >= 0 else -1.0
        joint_sign[jr] = joint_sign[jl] = s
    midline_axis_dev: dict[int, float] = {}
    for n in pj.midline:
        j = model.joint(n).id
        if int(model.jnt_type[j]) not in (_HINGE, _SLIDE):
            continue
        b = int(model.jnt_bodyid[j])
        m, _ = frames.local(b, b)
        expected = (
            m @ model.jnt_axis[j] * (-1.0 if int(model.jnt_type[j]) == _HINGE else 1.0)
        )
        s = 1.0 if float(model.jnt_axis[j] @ expected) >= 0 else -1.0
        joint_sign[j] = s
        midline_axis_dev[j] = float(np.linalg.norm(model.jnt_axis[j] - s * expected))
    maps = SymmetryMaps(
        bodies=pb,
        joints=pj,
        sites=pair_names(_names(model, o.mjOBJ_SITE, model.nsite)),
        geoms=pair_names(_names(model, o.mjOBJ_GEOM, model.ngeom)),
        tendons=pair_names(_names(model, o.mjOBJ_TENDON, model.ntendon)),
        actuators=pair_names(_names(model, o.mjOBJ_ACTUATOR, model.nu)),
        equalities=pair_names(_names(model, o.mjOBJ_EQUALITY, model.neq)),
        body_map=body_map,
        joint_sign=joint_sign,
        joint_pairs=tuple(joint_pairs),
        midline_axis_dev=midline_axis_dev,
    )
    return maps, frames


def _wrap_objects(model: mujoco.MjModel, tendon: int) -> list[tuple[int, str, str]]:
    """``(wrap type, object name, sidesite name)`` along a tendon's path."""
    out = []
    o = mujoco.mjtObj
    for w in range(
        model.tendon_adr[tendon], model.tendon_adr[tendon] + model.tendon_num[tendon]
    ):
        typ, oid = int(model.wrap_type[w]), int(model.wrap_objid[w])
        if typ == _WRAP_SITE:
            out.append((typ, _name(model, o.mjOBJ_SITE, oid), ""))
        elif typ in (_WRAP_SPHERE, _WRAP_CYLINDER):
            side = int(model.wrap_prm[w])
            out.append(
                (
                    typ,
                    _name(model, o.mjOBJ_GEOM, oid),
                    _name(model, o.mjOBJ_SITE, side) if side >= 0 else "",
                )
            )
        elif typ == _WRAP_JOINT:
            out.append(
                (
                    typ,
                    _name(model, o.mjOBJ_JOINT, oid),
                    f"coef={float(model.wrap_prm[w]):.9g}",
                )
            )
        else:
            out.append((typ, "", f"divisor={float(model.wrap_prm[w]):.9g}"))
    return out


def static_symmetry(
    model: mujoco.MjModel,
    *,
    tol_pos: float = 1e-5,
    tol_rel: float = 1e-6,
    tol_axis: float = 1e-4,
    gate: bool = False,
    max_rows: int = 2000,
) -> CheckResult:
    """Left/right structural symmetry of bodies, joints, sites, geoms, tendons, equalities and actuators.

    Args:
        model: Compiled model.
        tol_pos: Positions deviating more than this (m) are listed.
        tol_rel: Relative parameter differences above this are listed.
        tol_axis: Axis deviations (unit vectors) above this are listed.
        gate: Gate the status on the exact-symmetry target.
        max_rows: Cap on listed deviations (the count is always complete).

    Returns:
        ``static.symmetry``: worst deviation per category, the listed deviations
        (sorted, worst first), unpaired names per element kind, the joints whose
        left coordinate has the opposite sign convention, and the mirror-name
        consistency of tendon paths and contact pairs.
    """
    t0 = time.perf_counter()
    o = mujoco.mjtObj
    maps, frames = symmetry_maps(model)
    pos, rel, axis = _Deviations(tol_pos), _Deviations(tol_rel), _Deviations(tol_axis)
    bid = {n: i for i, n in enumerate(_names(model, o.mjOBJ_BODY, model.nbody)) if n}

    def parent_pair(br: int, bl: int, what: str, rn: str, ln: str) -> bool:
        if maps.body_map.get(br) == bl:
            return True
        pos.add(
            "parent_mismatch",
            rn,
            ln,
            1.0,
            f"{what} parents {_name(model, o.mjOBJ_BODY, br)} / {_name(model, o.mjOBJ_BODY, bl)} are not a mirrored pair",
        )
        return False

    snap_errors = []
    for rn, ln in maps.bodies.pairs:
        br, bl = bid[rn], bid[ln]
        pr, pl = int(model.body_parentid[br]), int(model.body_parentid[bl])
        m_self, snap = frames.local(br, bl)
        if parent_pair(pr, pl, "body", rn, ln):
            pos.add(
                "body_pos",
                rn,
                ln,
                np.linalg.norm(
                    model.body_pos[bl]
                    - frames.expected_left(pr, pl, model.body_pos[br])
                ),
            )
            m_parent, _ = frames.local(pr, pl)
            q_r, q_l = np.zeros(9), np.zeros(9)
            mujoco.mju_quat2Mat(q_r, model.body_quat[br])
            mujoco.mju_quat2Mat(q_l, model.body_quat[bl])
            expected = m_parent @ q_r.reshape(3, 3) @ m_self.T
            axis.add(
                "body_orientation",
                rn,
                ln,
                np.abs(q_l.reshape(3, 3) - expected).max(),
                "local frame vs mirrored right frame (max abs rotation-matrix entry)",
            )
        snap_errors.append((rn, snap))
        pos.add(
            "body_ipos",
            rn,
            ln,
            np.linalg.norm(model.body_ipos[bl] - m_self @ model.body_ipos[br]),
        )
        rel.add(
            "body_mass", rn, ln, _rel(model.body_mass[br], model.body_mass[bl]).max()
        )
        rel.add(
            "body_inertia",
            rn,
            ln,
            _rel(
                np.sort(model.body_inertia[br]), np.sort(model.body_inertia[bl])
            ).max(),
        )
    midline_offsets = sorted(
        (
            (n, frames.midline_offset(bid[n]))
            for n in maps.bodies.midline
            if n in bid and bid[n] > 0
        ),
        key=lambda x: -abs(x[1]),
    )

    flips = []
    for jr, jl in maps.joint_pairs:
        rn, ln = model.joint(jr).name, model.joint(jl).name
        if int(model.jnt_type[jr]) != int(model.jnt_type[jl]):
            axis.add("joint_type", rn, ln, 1.0, "different joint types")
            continue
        br, bl = int(model.jnt_bodyid[jr]), int(model.jnt_bodyid[jl])
        if not parent_pair(br, bl, "joint", rn, ln):
            continue
        pos.add(
            "joint_pos",
            rn,
            ln,
            np.linalg.norm(
                model.jnt_pos[jl] - frames.expected_left(br, bl, model.jnt_pos[jr])
            ),
        )
        if int(model.jnt_type[jr]) not in (_HINGE, _SLIDE):
            continue
        s = maps.joint_sign[jr]
        m, _ = frames.local(br, bl)
        expected = (
            m
            @ model.jnt_axis[jr]
            * (-1.0 if int(model.jnt_type[jr]) == _HINGE else 1.0)
        )
        axis.add(
            "joint_axis", rn, ln, np.linalg.norm(model.jnt_axis[jl] - s * expected)
        )
        if s < 0:
            flips.append(rn)
        lo, hi = model.jnt_range[jr] * s
        rel.add(
            "joint_range",
            rn,
            ln,
            np.abs(np.sort([lo, hi]) - model.jnt_range[jl]).max(),
            "abs, rad or m",
        )
        for field in ("jnt_stiffness",):
            rel.add(
                field,
                rn,
                ln,
                _rel(getattr(model, field)[jr], getattr(model, field)[jl]).max(),
            )
        dr, dl = model.jnt_dofadr[jr], model.jnt_dofadr[jl]
        for field in ("dof_damping", "dof_armature", "dof_frictionloss"):
            rel.add(
                field,
                rn,
                ln,
                _rel(getattr(model, field)[dr], getattr(model, field)[dl]).max(),
            )
        rel.add(
            "jnt_limited", rn, ln, float(model.jnt_limited[jr] != model.jnt_limited[jl])
        )
    for j, dev in maps.midline_axis_dev.items():
        axis.add(
            "midline_joint_axis",
            model.joint(j).name,
            model.joint(j).name,
            dev,
            f"sign {maps.joint_sign[j]:+.0f}",
        )

    for rn, ln in maps.sites.pairs:
        sr, sl = model.site(rn).id, model.site(ln).id
        br, bl = int(model.site_bodyid[sr]), int(model.site_bodyid[sl])
        if not parent_pair(br, bl, "site", rn, ln):
            continue
        dev = float(
            np.linalg.norm(
                model.site_pos[sl] - frames.expected_left(br, bl, model.site_pos[sr])
            )
        )
        pos.add("site_pos", rn, ln, dev)

    for rn, ln in maps.geoms.pairs:
        gr, gl = model.geom(rn).id, model.geom(ln).id
        br, bl = int(model.geom_bodyid[gr]), int(model.geom_bodyid[gl])
        if int(model.geom_type[gr]) != int(model.geom_type[gl]):
            axis.add("geom_type", rn, ln, 1.0, "different geom types")
            continue
        if not parent_pair(br, bl, "geom", rn, ln):
            continue
        dev = float(
            np.linalg.norm(
                model.geom_pos[gl] - frames.expected_left(br, bl, model.geom_pos[gr])
            )
        )
        pos.add("geom_pos", rn, ln, dev)
        rel.add(
            "geom_size", rn, ln, _rel(model.geom_size[gr], model.geom_size[gl]).max()
        )
        m, _ = frames.local(br, bl)
        zr = np.zeros(9)
        mujoco.mju_quat2Mat(zr, model.geom_quat[gr])
        zl = np.zeros(9)
        mujoco.mju_quat2Mat(zl, model.geom_quat[gl])
        expected_z = m @ zr.reshape(3, 3)[:, 2]
        actual_z = zl.reshape(3, 3)[:, 2]
        axis.add(
            "geom_axis",
            rn,
            ln,
            min(
                np.linalg.norm(actual_z - expected_z),
                np.linalg.norm(actual_z + expected_z),
            ),
            "z axis up to sign",
        )

    def point_dev(kind: str, name_r: str, name_l: str) -> float:
        """Mirror deviation of two sites/geoms; ``inf`` if their bodies are not mirrored."""
        if kind == "site":
            ir, il = model.site(name_r).id, model.site(name_l).id
            br, bl = int(model.site_bodyid[ir]), int(model.site_bodyid[il])
            pr, pl = model.site_pos[ir], model.site_pos[il]
        else:
            ir, il = model.geom(name_r).id, model.geom(name_l).id
            br, bl = int(model.geom_bodyid[ir]), int(model.geom_bodyid[il])
            pr, pl = model.geom_pos[ir], model.geom_pos[il]
        if maps.body_map.get(br) != bl:
            return math.inf
        return float(np.linalg.norm(pl - frames.expected_left(br, bl, pr)))

    tendon_paths = []
    partner_site, partner_geom = maps.sites.partner(), maps.geoms.partner()
    partner_joint = maps.joints.partner()
    for rn, ln in maps.tendons.pairs:
        tr, tl = model.tendon(rn).id, model.tendon(ln).id
        path_r, path_l = _wrap_objects(model, tr), _wrap_objects(model, tl)
        problems = []
        if len(path_r) != len(path_l):
            problems.append(f"length {len(path_r)} vs {len(path_l)}")
        worst = 0.0
        for k, ((typ_r, obj_r, side_r), (typ_l, obj_l, side_l)) in enumerate(
            zip(path_r, path_l)
        ):
            if typ_r != typ_l:
                problems.append(f"#{k} type {typ_r} vs {typ_l}")
                continue
            partner = (
                partner_site
                if typ_r == _WRAP_SITE
                else partner_joint
                if typ_r == _WRAP_JOINT
                else partner_geom
            )
            if partner.get(obj_r, obj_r) != obj_l:
                problems.append(f"#{k} {obj_r} -> {obj_l}")
            if (
                typ_r in (_WRAP_SPHERE, _WRAP_CYLINDER)
                and partner_site.get(side_r, side_r) != side_l
            ):
                problems.append(f"#{k} sidesite {side_r or '-'} -> {side_l or '-'}")
            if typ_r in (_WRAP_JOINT, _WRAP_PULLEY) and side_r != side_l:
                problems.append(f"#{k} {side_r} vs {side_l}")
            # Compared by position along the path, so misnamed sites are still measured.
            if typ_r == _WRAP_SITE:
                worst = max(worst, point_dev("site", obj_r, obj_l))
            elif typ_r in (_WRAP_SPHERE, _WRAP_CYLINDER):
                worst = max(worst, point_dev("geom", obj_r, obj_l))
                if side_r and side_l:
                    worst = max(worst, point_dev("site", side_r, side_l))
        if problems:
            tendon_paths.append({"right": rn, "left": ln, "problems": problems})
        if math.isfinite(worst):
            pos.add(
                "tendon_path_max_site_dev",
                rn,
                ln,
                worst,
                "worst site/wrap-geom deviation along the path",
            )
        for field in (
            "tendon_stiffness",
            "tendon_damping",
            "tendon_lengthspring",
            "tendon_range",
            "tendon_frictionloss",
        ):
            rel.add(
                field,
                rn,
                ln,
                _rel(getattr(model, field)[tr], getattr(model, field)[tl]).max(),
            )

    equality_rows = []
    for rn, ln in maps.equalities.pairs:
        er, el = model.equality(rn).id, model.equality(ln).id
        typ = int(model.eq_type[er])
        if typ != int(model.eq_type[el]):
            rel.add("eq_type", rn, ln, 1.0, "different equality types")
            continue
        for field in ("eq_solref", "eq_solimp"):
            rel.add(
                field,
                rn,
                ln,
                _rel(getattr(model, field)[er], getattr(model, field)[el]).max(),
            )
        if typ == _EQ_JOINT:
            d_r, d_l = int(model.eq_obj1id[er]), int(model.eq_obj1id[el])
            m_r, m_l = int(model.eq_obj2id[er]), int(model.eq_obj2id[el])
            pj = maps.joints.partner()
            names_ok = pj.get(model.joint(d_r).name) == model.joint(d_l).name and (
                (m_r < 0 and m_l < 0)
                or (
                    m_r >= 0
                    and m_l >= 0
                    and pj.get(model.joint(m_r).name) == model.joint(m_l).name
                )
            )
            if not names_ok:
                equality_rows.append(
                    {
                        "right": rn,
                        "left": ln,
                        "problem": "joints are not mirrored pairs",
                    }
                )
                continue
            s1 = maps.joint_sign.get(d_r, 1.0)
            s2 = maps.joint_sign.get(m_r, 1.0) if m_r >= 0 else 1.0
            expected = model.eq_data[er, :5] * s1 * s2 ** np.arange(5)
            dev = float(np.abs(model.eq_data[el, :5] - expected).max())
            rel.add(
                "eq_joint_coef",
                rn,
                ln,
                dev,
                f"abs; expected c_k(L) = {s1:+.0f}*({s2:+.0f})^k c_k(R)",
            )
        elif typ in (_EQ_CONNECT, _EQ_WELD):
            b1r, b1l = int(model.eq_obj1id[er]), int(model.eq_obj1id[el])
            if maps.body_map.get(b1r) == b1l:
                pos.add(
                    "eq_anchor",
                    rn,
                    ln,
                    np.linalg.norm(
                        model.eq_data[el, :3]
                        - frames.expected_left(b1r, b1l, model.eq_data[er, :3])
                    ),
                )

    for rn, ln in maps.actuators.pairs:
        ar, al = model.actuator(rn).id, model.actuator(ln).id
        for field in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm"):
            diffs = _rel(getattr(model, field)[ar, :10], getattr(model, field)[al, :10])
            k = int(np.argmax(diffs))
            rel.add(field, rn, ln, diffs[k], f"index {k}")
        for field in ("actuator_ctrlrange", "actuator_forcerange", "actuator_gear"):
            rel.add(
                field,
                rn,
                ln,
                _rel(getattr(model, field)[ar], getattr(model, field)[al]).max(),
            )
        pos.add(
            "actuator_lengthrange",
            rn,
            ln,
            np.abs(
                model.actuator_lengthrange[ar] - model.actuator_lengthrange[al]
            ).max(),
            "abs, m",
        )
        if int(model.actuator_trntype[ar]) == _TRN_TENDON:
            tn_r = _name(model, o.mjOBJ_TENDON, model.actuator_trnid[ar, 0])
            tn_l = _name(model, o.mjOBJ_TENDON, model.actuator_trnid[al, 0])
            if maps.tendons.partner().get(tn_r) != tn_l:
                tendon_paths.append(
                    {
                        "right": rn,
                        "left": ln,
                        "problems": [
                            f"actuator tendons {tn_r} / {tn_l} are not a pair"
                        ],
                    }
                )

    gname = _names(model, o.mjOBJ_GEOM, model.ngeom)
    pairs = {
        frozenset((gname[model.pair_geom1[i]], gname[model.pair_geom2[i]]))
        for i in range(model.npair)
    }
    missing_pairs = sorted(
        {
            " / ".join(sorted(p))
            for p in pairs
            if frozenset(partner_geom.get(g, g) for g in p) not in pairs
        }
    )

    rows = {"positions": pos.rows, "parameters": rel.rows, "axes": axis.rows}
    listed = {
        k: sorted(v, key=lambda r: -r["value"])[:max_rows] for k, v in rows.items()
    }
    worst_pos = max(
        [v for k, v in pos.worst.items() if k != "parent_mismatch"] or [0.0]
    )
    metrics = {
        "max_pos_dev_m": worst_pos,
        "max_param_rel_dev": max(rel.worst.values() or [0.0]),
        "max_axis_dev": max(axis.worst.values() or [0.0]),
        "n_pos_devs": len(pos.rows),
        "n_param_devs": len(rel.rows),
        "n_axis_devs": len(axis.rows),
        "n_tendon_path_mismatches": len(tendon_paths),
        "n_contact_pairs_without_mirror": len(missing_pairs),
        "n_joint_sign_flips": len(flips),
        "sagittal_normal_spread": frames.normal_spread,
        **{f"worst_{k}": v for k, v in pos.worst.items()},
        **{f"worst_{k}": v for k, v in rel.worst.items()},
        **{f"worst_{k}": v for k, v in axis.worst.items()},
    }
    unpaired = {
        kind: _pairing_summary(getattr(maps, kind))
        for kind in (
            "bodies",
            "joints",
            "sites",
            "geoms",
            "tendons",
            "actuators",
            "equalities",
        )
    }
    details = {
        "deviations": listed,
        "unpaired": unpaired,
        "joint_sign_flips": flips,
        "tendon_path_mismatches": tendon_paths,
        "equality_problems": equality_rows,
        "contact_pairs_without_mirror": missing_pairs,
        "midline_body_offsets_m": [
            {"body": n, "offset": v} for n, v in midline_offsets if abs(v) > tol_pos
        ],
        "midline_joint_signs": {
            model.joint(j).name: maps.joint_sign[j] for j in maps.midline_axis_dev
        },
        "body_frame_snap_errors": [
            {"body": n, "error": e}
            for n, e in sorted(snap_errors, key=lambda x: -x[1])
            if e > 1e-6
        ][:50],
        "sagittal_normal_world": frames.normal,
    }
    config = {
        "tol_pos_m": tol_pos,
        "tol_rel": tol_rel,
        "tol_axis": tol_axis,
        "pose": "qpos0, couplings projected",
    }
    return _finish(
        "static.symmetry",
        metrics,
        [TARGETS["static_pos"]],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


# --- inertia, segment masses, ligaments, counts --------------------------------


def body_extent(model: mujoco.MjModel, body: int) -> float:
    """Largest distance (m) from a body's COM to its geoms (bounding spheres), sites, joints and child origins."""
    com = model.body_ipos[body]
    pts = [0.0]
    for g in np.flatnonzero(model.geom_bodyid == body):
        pts.append(
            float(np.linalg.norm(model.geom_pos[g] - com) + model.geom_rbound[g])
        )
    for s in np.flatnonzero(model.site_bodyid == body):
        pts.append(float(np.linalg.norm(model.site_pos[s] - com)))
    for j in np.flatnonzero(model.jnt_bodyid == body):
        pts.append(float(np.linalg.norm(model.jnt_pos[j] - com)))
    for c in np.flatnonzero(model.body_parentid == body):
        if c != body:
            pts.append(float(np.linalg.norm(model.body_pos[c] - com)))
    return max(pts)


def inertia_audit(model: mujoco.MjModel, *, gate: bool = False) -> CheckResult:
    """Bodies whose inertia is implausible for their mass and size.

    A mass distribution inside a sphere of radius ``R`` about its COM has every
    principal moment ``I <= m R^2``, so a radius of gyration ``sqrt(I_max / m)`` larger
    than the body's extent (:func:`body_extent`) is impossible for that geometry. Also
    flags principal moments that violate the triangle inequality and massive bodies with
    zero inertia.

    Args:
        model: Compiled model.
        gate: Gate the status on zero anomalies.

    Returns:
        ``static.inertia`` with every anomalous body by name.
    """
    t0 = time.perf_counter()
    anomalies, ratios = [], []
    for b in range(1, model.nbody):
        mass = float(model.body_mass[b])
        inertia = np.sort(model.body_inertia[b])
        name = model.body(b).name
        if mass <= 0:
            continue
        extent = body_extent(model, b)
        rg = math.sqrt(inertia[-1] / mass)
        ratio = rg / max(extent, 1e-3)
        ratios.append((name, ratio))
        problems = []
        if ratio > 1.0:
            problems.append("radius of gyration exceeds body extent")
        if inertia[0] + inertia[1] < inertia[2] * (1 - 1e-9):
            problems.append("triangle inequality violated")
        if inertia[-1] <= 0:
            problems.append("zero inertia")
        if problems:
            anomalies.append(
                {
                    "body": name,
                    "mass_kg": mass,
                    "inertia_kgm2": model.body_inertia[b],
                    "radius_of_gyration_m": rg,
                    "extent_m": extent,
                    "ratio": ratio,
                    "problems": problems,
                }
            )
    anomalies.sort(key=lambda a: -a["ratio"])
    metrics = {
        "n_inertia_anomalies": len(anomalies),
        "max_gyration_extent_ratio": max((r for _, r in ratios), default=0.0),
    }
    details = {
        "anomalies": anomalies,
        "lowest_ratios": [
            {"body": n, "ratio": r} for n, r in sorted(ratios, key=lambda x: x[1])[:10]
        ],
    }
    target = Threshold(
        "n_inertia_anomalies", 0, "==", "", "Phase 1 P0.1 phantom inertias"
    )
    return _finish(
        "static.inertia", metrics, [target], gate=gate, details=details, started=t0
    )


def body_segments(model: mujoco.MjModel) -> dict[str, list[str]]:
    """Bodies of each anthropometric segment (see :data:`SEGMENT_ROOTS`); the rest is trunk."""
    roots = [(seg, re.compile(rf"^(?:{pat})$")) for seg, pat in SEGMENT_ROOTS]
    out: dict[str, list[str]] = defaultdict(list)
    for b in range(1, model.nbody):
        a, seg = b, "trunk"
        while a > 0:
            bare = "_".join(
                t for t in model.body(a).name.split("_") if t not in _RIGHT | _LEFT
            )
            hit = next((s for s, rx in roots if rx.match(bare)), None)
            if hit:
                seg = hit
                break
            a = int(model.body_parentid[a])
        side = name_side(model.body(a).name) if seg != "trunk" else "none"
        out[seg if side == "none" else f"{seg}_{side.lower()}"].append(
            model.body(b).name
        )
    return dict(out)


def segment_mass_audit(
    model: mujoco.MjModel, *, gate: bool = False, tolerance: float = SEGMENT_TOLERANCE
) -> CheckResult:
    """Segment mass fractions against de Leva (1996) and Winter (2009).

    Args:
        model: Compiled model.
        gate: Gate on every segment lying within the reference span widened by
            *tolerance* (relative).
        tolerance: Relative widening of ``[min, max]`` over the three references.

    Returns:
        ``static.segment_mass`` with each segment's fraction, the references and
        the bodies assigned to it.
    """
    t0 = time.perf_counter()
    total = float(model.body_mass.sum())
    segs = body_segments(model)
    mass = {
        s: float(sum(model.body(n).mass[0] for n in bodies))
        for s, bodies in segs.items()
    }
    rows, outside = [], 0
    for seg, refs in SEGMENT_MASS_FRACTIONS.items():
        keys = [k for k in mass if k == seg or k.startswith(seg + "_")]
        for k in keys:
            frac = mass[k] / total
            lo, hi = (
                min(refs.values()) * (1 - tolerance),
                max(refs.values()) * (1 + tolerance),
            )
            ok = lo <= frac <= hi
            outside += not ok
            rows.append(
                {
                    "segment": k,
                    "fraction": frac,
                    "mass_kg": mass[k],
                    "references": refs,
                    "within_span": ok,
                    "rel_err_de_leva_male": frac / refs["de_leva_male"] - 1,
                }
            )
    metrics = {
        "total_mass_kg": total,
        "n_segments_outside_span": outside,
        "max_abs_rel_err_de_leva_male": max(
            abs(r["rel_err_de_leva_male"]) for r in rows
        ),
    }
    details = {
        "segments": rows,
        "bodies": segs,
        "sources": "de Leva 1996 J Biomech 29(9):1223, Table 4 (male/female); Winter 2009 Biomechanics and Motor Control of Human Movement 4th ed., Table 4.1",
    }
    target = Threshold(
        "n_segments_outside_span",
        0,
        "==",
        "",
        f"{_PLAN}: Winter/de Leva bounds (±{tolerance:.0%} of the reference span)",
    )
    return _finish(
        "static.segment_mass", metrics, [target], gate=gate, details=details, started=t0
    )


def ligament_audit(model: mujoco.MjModel, *, gate: bool = False) -> CheckResult:
    """Tendons that no actuator drives, and whether they can exert force.

    A tendon without an actuator that has zero stiffness, zero damping and no length
    limit is an inactive ligament: it is geometry only.

    Returns:
        ``static.ligaments`` listing every non-actuated tendon.
    """
    t0 = time.perf_counter()
    driven = {
        int(model.actuator_trnid[a, 0])
        for a in range(model.nu)
        if int(model.actuator_trntype[a]) == _TRN_TENDON
    }
    rows = []
    for t in range(model.ntendon):
        if t in driven:
            continue
        inactive = (
            model.tendon_stiffness[t] == 0
            and model.tendon_damping[t] == 0
            and not model.tendon_limited[t]
        )
        rows.append(
            {
                "tendon": model.tendon(t).name,
                "stiffness": float(model.tendon_stiffness[t]),
                "damping": float(model.tendon_damping[t]),
                "lengthspring": model.tendon_lengthspring[t],
                "limited": bool(model.tendon_limited[t]),
                "range": model.tendon_range[t],
                "inactive": bool(inactive),
            }
        )
    metrics = {
        "n_unactuated_tendons": len(rows),
        "n_inactive_ligaments": sum(r["inactive"] for r in rows),
    }
    return _finish(
        "static.ligaments",
        metrics,
        [],
        gate=gate,
        details={"tendons": rows},
        started=t0,
    )


def model_counts(
    model: mujoco.MjModel, spec: mujoco.MjSpec | None = None
) -> CheckResult:
    """Counts of DoFs, muscles, tendons, wraps, equalities and contact pairs (always ``measured``)."""
    t0 = time.perf_counter()
    c = JointCouplings.from_model(model)
    jt = Counter(mujoco.mjtJoint(int(t)).name for t in model.jnt_type)
    wt = Counter(mujoco.mjtWrap(int(t)).name for t in model.wrap_type)
    et = Counter(mujoco.mjtEq(int(t)).name for t in model.eq_type)
    wrap_geoms = {
        int(model.wrap_objid[w])
        for w in range(model.nwrap)
        if int(model.wrap_type[w]) in (_WRAP_SPHERE, _WRAP_CYLINDER)
    }
    n_free_dof = 6 * jt.get("mjJNT_FREE", 0) + 3 * jt.get("mjJNT_BALL", 0)
    metrics = {
        **model_summary(model),
        "n_independent_joints": len(independent_joints(model, c)),
        "n_coupled_joints": len(np.asarray(c.dep_qpos)),
        "n_locked_joints": len(np.asarray(c.locked_qpos)),
        "n_free_or_ball_dofs": n_free_dof,
        "n_muscles": len(muscle_actuators(model)),
        "n_spatial_tendons": int(
            sum(
                any(
                    int(model.wrap_type[w]) != _WRAP_JOINT
                    for w in range(
                        model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]
                    )
                )
                for t in range(model.ntendon)
            )
        ),
        "n_wrap_geoms": len(wrap_geoms),
        "n_collision_geoms": int(
            np.sum((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        ),
        "nconmax": int(model.nconmax),
        "njmax": int(model.njmax),
    }
    if spec is not None:
        metrics["compiler_boundinertia"] = float(spec.compiler.boundinertia)
        metrics["compiler_boundmass"] = float(spec.compiler.boundmass)
    details = {
        "joint_types": dict(jt),
        "wrap_types": dict(wt),
        "equality_types": dict(et),
    }
    return _finish(
        "static.counts", metrics, [], gate=False, details=details, started=t0
    )


# --- functional symmetry -----------------------------------------------------


def functional_symmetry(
    model: mujoco.MjModel,
    *,
    n_samples: int = 9,
    min_moment_arm: float = 1e-4,
    gate: bool = False,
    max_rows: int = 500,
) -> CheckResult:
    """Moment arms, MTU lengths and isometric forces of mirrored muscle pairs over mirrored sweeps.

    Each independent mirrored joint pair is swept through the right joint's range
    (``n_samples`` points) with the left joint at the mirrored value ``s q`` and every
    other joint at the default pose, both sides in the same configuration. For each
    muscle pair spanning the joint (moment arm above *min_moment_arm* somewhere on the
    sweep): ``|Δma| = |r_R - s r_L|``, ``|ΔL|`` of the MTU lengths and ``|ΔF|`` of the
    full-activation isometric force (zero velocity). ``ΔF0`` compares peak isometric
    force parameters.

    Returns:
        ``functional.symmetry`` with the worst pairs by name.
    """
    t0 = time.perf_counter()
    maps, _ = symmetry_maps(model)
    probe = KinematicProbe(model)
    indep = set(independent_joints(model, probe.couplings))
    muscles = set(muscle_actuators(model))
    mpairs = [
        (model.actuator(r).id, model.actuator(left).id)
        for r, left in maps.actuators.pairs
    ]
    mpairs = [(r, left) for r, left in mpairs if r in muscles and left in muscles]
    ar, al = (
        np.array([p[0] for p in mpairs], int),
        np.array([p[1] for p in mpairs], int),
    )
    worst: dict[int, dict[str, Any]] = {}
    clipped = []
    q0 = probe.default_qpos()
    sweeps = [(jr, jl) for jr, jl in maps.joint_pairs if jr in indep and jl in indep]
    sweeps += [(j, j) for j in maps.midline_axis_dev if j in indep]

    def evaluate(
        q: np.ndarray, joint: int, actuators: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probe.set(q)
        ma = -(probe.moment()[actuators] @ probe.direction(joint))
        return (
            ma,
            probe.data.actuator_length[actuators].copy(),
            probe.muscle_force(actuators, 1.0),
        )

    for jr, jl in sweeps:
        s = maps.joint_sign[jr]
        lo, hi = joint_sweep_range(model, jr)
        lo_l, hi_l = joint_sweep_range(model, jl)
        samples = []
        for u in np.linspace(lo, hi, n_samples):
            ql = s * u
            if not lo_l - 1e-9 <= ql <= hi_l + 1e-9:
                clipped.append(model.joint(jl).name)
            q = q0.copy()
            q[model.jnt_qposadr[jr]] = u
            if jr != jl:
                # Mirrored joints of a pair live on separate chains: set both at once.
                q[model.jnt_qposadr[jl]] = ql
                ma_r, len_r, f_r = evaluate(q, jr, ar)
                ma_l, len_l, f_l = evaluate(q, jl, al)
            else:
                # A midline joint's mirrored pose is the joint at s * u.
                ma_r, len_r, f_r = evaluate(q, jr, ar)
                q[model.jnt_qposadr[jl]] = ql
                ma_l, len_l, f_l = evaluate(q, jl, al)
            samples.append((u, ma_r, ma_l, len_r, len_l, f_r, f_l))
        ma_r = np.array([x[1] for x in samples])
        ma_l = np.array([x[2] for x in samples])
        spans = (np.abs(ma_r).max(0) > min_moment_arm) | (
            np.abs(ma_l).max(0) > min_moment_arm
        )
        for k in np.flatnonzero(spans):
            dma = np.abs(ma_r[:, k] - s * ma_l[:, k])
            dlen = np.abs(np.array([x[3][k] - x[4][k] for x in samples]))
            dforce = np.abs(np.array([x[5][k] - x[6][k] for x in samples]))
            i = int(np.argmax(dma))
            rec = worst.setdefault(k, {"dma": -1.0, "dlen": 0.0, "dF": 0.0})
            rec["dlen"] = max(rec["dlen"], float(dlen.max()))
            rec["dF"] = max(rec["dF"], float(dforce.max()))
            rec.setdefault("joints", []).append(model.joint(jr).name)
            if dma[i] > rec["dma"]:
                rec.update(
                    dma=float(dma[i]),
                    joint=model.joint(jr).name,
                    angle=float(samples[i][0]),
                    ma_r=float(ma_r[i, k]),
                    ma_l=float(s * ma_l[i, k]),
                )
    rows = []
    for k, rec in worst.items():
        f0r, f0l = (
            peak_isometric_force(model, int(ar[k])),
            peak_isometric_force(model, int(al[k])),
        )
        rows.append(
            {
                "right": model.actuator(int(ar[k])).name,
                "left": model.actuator(int(al[k])).name,
                "max_abs_dma_m": rec["dma"],
                "at_joint": rec["joint"],
                "at_angle": rec["angle"],
                "ma_right_m": rec["ma_r"],
                "ma_left_mirrored_m": rec["ma_l"],
                "max_abs_dlen_m": rec["dlen"],
                "max_abs_dF_n": rec["dF"],
                "dF0_n": abs(f0r - f0l),
                "joints": rec["joints"],
            }
        )
    rows.sort(key=lambda r: -r["max_abs_dma_m"])
    dma_t, df_t = TARGETS["mirror_ma"], TARGETS["mirror_f"]
    metrics = {
        "n_muscle_pairs": len(mpairs),
        "n_muscle_pairs_swept": len(rows),
        "max_abs_dma_m": max((r["max_abs_dma_m"] for r in rows), default=0.0),
        "max_abs_dlen_m": max((r["max_abs_dlen_m"] for r in rows), default=0.0),
        "max_abs_dF_n": max((r["max_abs_dF_n"] for r in rows), default=0.0),
        "max_dF0_n": max((r["dF0_n"] for r in rows), default=0.0),
        "n_pairs_dma_over_target": sum(
            r["max_abs_dma_m"] >= dma_t.target for r in rows
        ),
        "n_pairs_dF_over_target": sum(r["max_abs_dF_n"] >= df_t.target for r in rows),
    }
    unswept = sorted(
        {model.actuator(int(ar[k])).name for k in range(len(mpairs))}
        - {r["right"] for r in rows}
    )
    details = {
        "pairs": rows[:max_rows],
        "pairs_over_target": [
            r["right"] + " / " + r["left"]
            for r in rows
            if r["max_abs_dma_m"] >= dma_t.target or r["max_abs_dF_n"] >= df_t.target
        ],
        "muscle_pairs_not_spanning_a_swept_joint": unswept,
        "left_joints_clipped_outside_range": sorted(set(clipped)),
    }
    config = {
        "n_samples": n_samples,
        "min_moment_arm_m": min_moment_arm,
        "pose": "qpos0 with couplings projected",
        "activation": 1.0,
        "velocity": 0.0,
    }
    return _finish(
        "functional.symmetry",
        metrics,
        [dma_t, df_t],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


# --- passive energy ------------------------------------------------------------


def pinned_root_spec(
    spec: mujoco.MjSpec, *, freeze_coupled: bool = False
) -> mujoco.MjSpec:
    """A copy of *spec* without free joints and keyframes (those bodies welded to their parents).

    Args:
        spec: Source spec (not edited).
        freeze_coupled: Also remove every joint that a joint equality drives or locks,
            with those equalities; the joints are welded at their reference position.
    """
    out = spec.copy()
    drop = {_FREE}
    frozen: set[str] = set()
    if freeze_coupled:
        model = spec.copy().compile()
        c = JointCouplings.from_model(model)
        qadr = set(np.asarray(c.dep_qpos).tolist()) | set(
            np.asarray(c.locked_qpos).tolist()
        )
        frozen = {
            model.joint(j).name
            for j in range(model.njnt)
            if int(model.jnt_qposadr[j]) in qadr
        }
        for eq in list(out.equalities):
            if int(eq.type) == _EQ_JOINT and (eq.name1 in frozen or eq.name2 in frozen):
                out.delete(eq)
    for joint in list(out.joints):
        if int(joint.type) in drop or joint.name in frozen:
            out.delete(joint)
    for key in list(out.keys):
        out.delete(key)
    return out


def passive_energy(
    spec: mujoco.MjSpec,
    *,
    duration: float = 2.0,
    timestep: float | None = None,
    perturb_std: float = 0.2,
    seed: int = 0,
    zero_damping: bool = True,
    disable_actuation: bool = True,
    pin_root: bool = True,
    freeze_coupled: bool = True,
    jump_tol: float = 1e-4,
    gate: bool = False,
) -> CheckResult:
    """Energy drift of a passive RK4 rollout (an integrator-and-model consistency check).

    Setup: RK4; ``mjDSBL_ACTUATION`` (muscle active *and* passive forces off: MuJoCo's
    energy excludes the muscle passive force, so ``act = 0`` alone would show it as
    drift); joint and tendon damping zeroed and ``mjDSBL_DAMPER``; ``mjDSBL_CONSTRAINT``
    plus equality, limit, contact and frictionloss disabled; fluid forces zeroed; gravity
    and joint/tendon springs on (both in MuJoCo's potential energy). With *pin_root* the
    free joint is removed, so the root body is welded to the world at its default pose.
    With equalities off, the coupled joints (knee translations, patella, shoulder
    rhythm, lumbar distribution) would move freely, and the tibia slides fall away under
    gravity; *freeze_coupled* removes them instead (welded at their reference position),
    leaving the independent joints as a conservative open chain.
    The start pose perturbs every independent hinge by ``N(0, perturb_std)`` rad (seeded),
    clipped to its range, with couplings projected; velocities start at zero.

    MuJoCo's potential covers the tendon springs exactly, including pull-only
    ``springlength = (0, L)`` cables and polynomial stiffness, but a spring tendon whose
    path length jumps (a wrap switching sides) changes it without work. The drift is
    reported as measured; the details list each spring tendon whose length jumps
    within a step (``|ΔL - ½ (L̇_k + L̇_{k+1}) Δt| >`` *jump_tol*) and the energy
    change over those steps, so such a jump is not mistaken for integration error.

    Args:
        spec: Model spec (copied, not edited).
        duration: Simulated time (s).
        timestep: Step (s); default the model's.
        perturb_std: Std of the initial hinge perturbation (rad).
        seed: Seed of the perturbation.
        zero_damping: Zero joint/tendon damping (off: the damping drains energy).
        disable_actuation: Set ``mjDSBL_ACTUATION`` (off: ``act = ctrl = 0`` only).
        pin_root: Remove the free joint.
        freeze_coupled: Remove the coupled joints (needs *pin_root*).
        jump_tol: Spring-tendon length jump per step (m) attributed in the details.
        gate: Gate on the drift target.

    Returns:
        ``energy.passive``: drift ``max|E - E0|`` relative to the largest kinetic energy
        reached (the energy exchanged by the motion), plus the final drift and the forces
        that were on.
    """
    t0 = time.perf_counter()
    if pin_root:
        s = pinned_root_spec(spec, freeze_coupled=freeze_coupled)
    elif freeze_coupled:
        raise ValueError(
            "freeze_coupled needs pin_root (the spec copy that removes joints)"
        )
    else:
        s = spec.copy()
    model = s.compile()
    o = model.opt
    if timestep is not None:
        o.timestep = timestep
    o.integrator = int(mujoco.mjtIntegrator.mjINT_RK4)
    dis = mujoco.mjtDisableBit
    flags = (
        dis.mjDSBL_CONSTRAINT
        | dis.mjDSBL_EQUALITY
        | dis.mjDSBL_LIMIT
        | dis.mjDSBL_CONTACT
        | dis.mjDSBL_FRICTIONLOSS
    )
    if disable_actuation:
        flags |= dis.mjDSBL_ACTUATION
    if zero_damping:
        flags |= dis.mjDSBL_DAMPER
        model.dof_damping[:] = 0.0
        model.tendon_damping[:] = 0.0
    o.disableflags |= int(flags)
    o.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    o.density = 0.0
    o.viscosity = 0.0
    o.wind[:] = 0.0
    data = mujoco.MjData(model)
    couplings = JointCouplings.from_model(model)
    rng = np.random.default_rng(seed)
    q = model.qpos0.copy()
    for j in independent_joints(model, couplings):
        if int(model.jnt_type[j]) != _HINGE:
            continue
        lo, hi = joint_sweep_range(model, j)
        a = model.jnt_qposadr[j]
        q[a] = float(np.clip(q[a] + rng.normal(0.0, perturb_std), lo, hi))
    project_joint_couplings(couplings, q)
    data.qpos[:] = q
    data.ctrl[:] = 0.0
    if model.na:
        data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    n = int(round(duration / model.opt.timestep))
    springs = np.flatnonzero(
        (model.tendon_stiffness != 0) | np.any(model.tendon_stiffnesspoly != 0, axis=1)
    )
    energy = np.empty((n + 1, 2))
    lengths = np.empty((n + 1, springs.size))
    speeds = np.empty_like(lengths)
    finite = True
    for k in range(n):
        energy[k] = data.energy
        lengths[k], speeds[k] = data.ten_length[springs], data.ten_velocity[springs]
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qvel).all():
            finite = False
            energy, lengths, speeds = energy[: k + 1], lengths[: k + 1], speeds[: k + 1]
            break
    else:
        mujoco.mj_forward(model, data)
        energy[n] = data.energy
        lengths[n], speeds[n] = data.ten_length[springs], data.ten_velocity[springs]
    total = energy.sum(axis=1)
    # Records lag one step (data.energy is computed before integration), so
    # consecutive rows are one step apart except the duplicated first row.
    jump = np.abs(
        np.diff(lengths, axis=0) - 0.5 * (speeds[1:] + speeds[:-1]) * model.opt.timestep
    )
    jumped = jump > jump_tol
    jump_steps = np.flatnonzero(jumped.any(axis=1))
    de = np.diff(total)
    jump_rows = [
        {
            "tendon": model.tendon(int(springs[i])).name,
            "n_steps": int(jumped[:, i].sum()),
            "max_jump_m": float(jump[:, i].max()),
            "energy_change_at_jumps_j": float(de[jumped[:, i]].sum()),
            "first_time_s": float(np.flatnonzero(jumped[:, i])[0] * model.opt.timestep),
        }
        for i in np.flatnonzero(jumped.any(axis=0))
    ]
    jump_rows.sort(key=lambda r: -r["max_jump_m"])
    ke_max = float(energy[:, 1].max())
    drift = np.abs(total - total[0])
    scale = max(ke_max, 1e-12)
    metrics = {
        "finite": finite,
        "max_rel_drift": float(drift.max() / scale) if finite else None,
        "final_rel_drift": float((total[-1] - total[0]) / scale) if finite else None,
        "max_abs_drift_j": float(drift.max()),
        "e0_j": float(total[0]),
        "max_kinetic_j": ke_max,
        "potential_range_j": float(np.ptp(energy[:, 0])),
        "max_abs_qvel": float(np.abs(data.qvel).max()) if finite else None,
        "n_spring_tendon_jumps": int(jumped.sum()),
        "max_spring_tendon_jump_m": float(jump.max()) if jump.size else 0.0,
        "abs_energy_change_at_jumps_j": float(np.abs(de[jump_steps]).sum()),
        "abs_energy_change_elsewhere_j": float(np.abs(np.delete(de, jump_steps)).sum()),
    }
    forces = {
        "gravity": bool(np.any(model.opt.gravity != 0)),
        "joint_springs_nonzero": int(np.count_nonzero(model.jnt_stiffness)),
        "tendon_springs_nonzero": int(np.count_nonzero(model.tendon_stiffness)),
        "actuation": "off (mjDSBL_ACTUATION)"
        if disable_actuation
        else "on, act=ctrl=0 (muscle passive force active)",
        "damping": "zeroed + mjDSBL_DAMPER"
        if zero_damping
        else f"on ({int(np.count_nonzero(model.dof_damping))} dofs)",
        "constraints": "off (CONSTRAINT|EQUALITY|LIMIT|CONTACT|FRICTIONLOSS)",
        "fluid": "off",
        "gravcomp_bodies": int(np.count_nonzero(model.body_gravcomp)),
        "root": "free joint removed: root welded to world at its default pose"
        if pin_root
        else "free",
        "coupled_joints": "removed (welded at reference) with their joint equalities"
        if freeze_coupled
        else "free (equalities disabled)",
        "n_dofs": int(model.nv),
    }
    config = {
        "integrator": "RK4",
        "timestep": float(model.opt.timestep),
        "duration": duration,
        "perturb_std_rad": perturb_std,
        "seed": seed,
        "jump_tol_m": jump_tol,
        "forces": forces,
    }
    return _finish(
        "energy.passive",
        metrics,
        [TARGETS["energy"]],
        gate=gate,
        details={"spring_tendon_jumps": jump_rows},
        config=config,
        started=t0,
    )


# --- integrator benchmark --------------------------------------------------------


def solver_model(
    spec: mujoco.MjSpec,
    integrator: str,
    timestep: float,
    iterations: int,
    ls_iterations: int,
    no_eulerdamp: bool,
) -> mujoco.MjModel:
    """Compile a copy of *spec* with the given solver settings and energy enabled.

    Args:
        spec: Uncompiled spec; not modified.
        integrator: ``mjtIntegrator`` name without the prefix, e.g. ``"euler"``.
        timestep: Timestep in seconds.
        iterations: Constraint solver iterations.
        ls_iterations: Line-search iterations.
        no_eulerdamp: Set ``mjDSBL_EULERDAMP`` (cleared otherwise).

    Returns:
        The compiled model.
    """
    s = spec.copy()
    s.option.integrator = int(
        getattr(mujoco.mjtIntegrator, f"mjINT_{integrator.upper()}")
    )
    s.option.timestep = timestep
    s.option.iterations = iterations
    s.option.ls_iterations = ls_iterations
    eulerdamp = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    if no_eulerdamp:
        s.option.disableflags |= eulerdamp
    else:
        s.option.disableflags &= ~eulerdamp
    s.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    return s.compile()


def _equality_units(model: mujoco.MjModel) -> dict[int, str]:
    """Residual unit of each joint equality: ``m`` for a slide dependent, else ``rad``."""
    out = {}
    for e in range(model.neq):
        if int(model.eq_type[e]) == _EQ_JOINT:
            out[e] = "m" if int(model.jnt_type[model.eq_obj1id[e]]) == _SLIDE else "rad"
        elif int(model.eq_type[e]) == _EQ_CONNECT:
            out[e] = "m"
    return out


def rollout_stats(
    model: mujoco.MjModel,
    *,
    duration: float = 2.0,
    excitation: str = "none",
    hold: float = 0.05,
    drop_height: float = 0.05,
    seed: int = 0,
    qvel_limit: float = 1e3,
    qpos_init: np.ndarray | None = None,
    qvel_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stability, equality residuals, energy and speed of one rollout.

    Args:
        model: Compiled model (its solver options are used as they are).
        duration: Simulated time (s).
        excitation: ``"none"`` (passive drop, ``ctrl = 0``) or ``"random"`` (muscle
            ``ctrl ~ U(0, 1)`` resampled every *hold* s from *seed*).
        hold: Excitation hold time (s).
        drop_height: Root raised by this much (m) above its default height.
        seed: Excitation seed.
        qvel_limit: ``|qvel|`` above this counts as unstable.
        qpos_init: Start pose used as given instead of the raised default pose.
        qvel_init: Start velocity (default zero).

    Returns:
        Metrics of the rollout.
    """
    data = mujoco.MjData(model)
    couplings = JointCouplings.from_model(model)
    q = model.qpos0.copy()
    free = [j for j in range(model.njnt) if int(model.jnt_type[j]) == _FREE]
    if qpos_init is None:
        for j in free:
            q[model.jnt_qposadr[j] + 2] += drop_height
        project_joint_couplings(couplings, q)
    else:
        q[:] = qpos_init
    data.qpos[:] = q
    if qvel_init is not None:
        data.qvel[:] = qvel_init
    mujoco.mj_forward(model, data)
    units = _equality_units(model)
    rng = np.random.default_rng(seed)
    n = int(round(duration / model.opt.timestep))
    every = max(1, int(round(hold / model.opt.timestep)))
    e0 = float(data.energy.sum())
    e_max_gain, eq_m, eq_rad, eq_sq, eq_n = 0.0, 0.0, 0.0, 0.0, 0
    max_ncon = max_nefc = 0
    t_fail = None
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    wall = 0.0
    for k in range(n):
        if excitation == "random" and k % every == 0:
            data.ctrl[:] = np.clip(rng.uniform(0.0, 1.0, model.nu), lo, hi)
        tic = time.perf_counter()
        mujoco.mj_step(model, data)
        wall += time.perf_counter() - tic
        if not np.isfinite(data.qvel).all() or np.abs(data.qvel).max() > qvel_limit:
            t_fail = float(data.time)
            break
        e_max_gain = max(e_max_gain, float(data.energy.sum()) - e0)
        max_ncon, max_nefc = (
            max(max_ncon, int(data.ncon)),
            max(max_nefc, int(data.nefc)),
        )
        rows = np.flatnonzero(data.efc_type[: data.nefc] == _CNSTR_EQUALITY)
        if rows.size:
            res = np.abs(data.efc_pos[rows])
            ids = data.efc_id[rows]
            is_m = np.array([units.get(int(i)) == "m" for i in ids])
            is_rad = np.array([units.get(int(i)) == "rad" for i in ids])
            if is_m.any():
                eq_m = max(eq_m, float(res[is_m].max()))
            if is_rad.any():
                eq_rad = max(eq_rad, float(res[is_rad].max()))
            eq_sq += float((res**2).sum())
            eq_n += res.size
    steps = k + 1 if n else 0
    root_z = (
        float(data.qpos[model.jnt_qposadr[free[0]] + 2])
        if free and t_fail is None
        else None
    )
    return {
        "stable": t_fail is None,
        "t_fail_s": t_fail,
        "max_abs_qvel": float(np.nanmax(np.abs(data.qvel))) if t_fail is None else None,
        "root_z_final_m": root_z,
        "badqacc_warnings": int(data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number),
        "eq_resid_max_m": eq_m,
        "eq_resid_max_rad": eq_rad,
        "eq_resid_rms": math.sqrt(eq_sq / eq_n) if eq_n else 0.0,
        "energy_max_gain_j": e_max_gain,
        "energy_final_change_j": float(data.energy.sum()) - e0
        if t_fail is None
        else None,
        "max_ncon": max_ncon,
        "max_nefc": max_nefc,
        "cpu_steps_per_s": steps / wall if wall > 0 else None,
    }


def integrator_benchmark(
    spec: mujoco.MjSpec,
    *,
    integrators: Sequence[str] = ("euler", "implicitfast", "discrete"),
    timesteps: Sequence[float] = (0.001, 0.002),
    solver_iterations: Sequence[tuple[int, int, bool]] = SOLVER_BUDGETS,
    duration: float = 2.0,
    seed: int = 0,
    gate: bool = False,
) -> CheckResult:
    """Passive drop and random-excitation rollouts for each integrator, timestep and solver budget.

    *solver_iterations* holds ``(iterations, ls_iterations, no_eulerdamp)``; the
    defaults are the two Mimic configurations (musclemimic body: 4/8 with Euler's
    ``eulerdamp`` off; native body: 100/50 with it on). Energy is MuJoCo's (gravity +
    springs + kinetic), with constraints and contacts on, so it is expected to fall; a
    gain signals numerical energy injection.

    Returns:
        ``integrators.benchmark``: one row per combination and scenario; metric keys are
        ``<integrator>/dt<ms>/it<it>-<ls>/<scenario>/<metric>``.
    """
    t0 = time.perf_counter()
    metrics: dict[str, Any] = {}
    rows = []
    thresholds = []
    for integ in integrators:
        for dt in timesteps:
            for it, ls, no_damp in solver_iterations:
                model = solver_model(
                    spec, integ, dt, it, ls, no_damp and integ == "euler"
                )
                for scenario, excitation in (("drop", "none"), ("excite", "random")):
                    stats = rollout_stats(
                        model, duration=duration, excitation=excitation, seed=seed
                    )
                    key = f"{integ}/dt{dt * 1e3:g}ms/it{it}-{ls}/{scenario}"
                    rows.append(
                        {
                            "integrator": integ,
                            "timestep": dt,
                            "iterations": it,
                            "ls_iterations": ls,
                            "eulerdamp_disabled": bool(no_damp and integ == "euler"),
                            "scenario": scenario,
                            **stats,
                        }
                    )
                    for mk in (
                        "stable",
                        "eq_resid_max_m",
                        "eq_resid_max_rad",
                        "energy_max_gain_j",
                        "cpu_steps_per_s",
                        "max_nefc",
                    ):
                        metrics[f"{key}/{mk}"] = stats[mk]
                    thresholds.append(
                        dataclasses.replace(
                            TARGETS["eq_resid"], metric=f"{key}/eq_resid_max_m"
                        )
                    )
    metrics["n_unstable"] = sum(not r["stable"] for r in rows)
    metrics["max_ncon"] = max(r["max_ncon"] for r in rows)
    metrics["max_nefc"] = max(r["max_nefc"] for r in rows)
    config = {
        "integrators": list(integrators),
        "timesteps": list(timesteps),
        "solver_iterations": [list(x) for x in solver_iterations],
        "duration": duration,
        "seed": seed,
        "drop_height_m": 0.05,
        "excitation": "ctrl ~ U(0,1) resampled every 50 ms",
    }
    return _finish(
        "integrators.benchmark",
        metrics,
        thresholds,
        gate=gate,
        details={"runs": rows},
        config=config,
        started=t0,
    )


# --- wrap continuity ----------------------------------------------------------------


def sweep_tendons(
    probe: KinematicProbe,
    q0: np.ndarray,
    joint: int,
    angles: np.ndarray,
    tendons: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tendon lengths and ``dL/dq`` (coupled direction) at *angles* of *joint*.

    Args:
        probe: Kinematic probe of the model.
        q0: Base ``qpos``; only *joint*'s coordinate is swept.
        joint: Joint id.
        angles: Joint values to visit.
        tendons: Tendon ids to keep (all if ``None``).

    Returns:
        Lengths and slopes, each ``(len(angles), n_tendons)``.
    """
    adr = probe.model.jnt_qposadr[joint]
    lengths, slopes = [], []
    for a in angles:
        q = q0.copy()
        q[adr] = a
        probe.set(q)
        v = probe.direction(joint)
        jac = (
            probe.tendon_jacobian()
            if tendons is None
            else probe.tendon_jacobian()[tendons]
        )
        length = (
            probe.data.ten_length if tendons is None else probe.data.ten_length[tendons]
        )
        lengths.append(np.array(length))
        slopes.append(jac @ v)
    return np.array(lengths), np.array(slopes)


def wrap_continuity(
    model: mujoco.MjModel,
    *,
    n_samples: int = 121,
    jump_tol: float = 2e-4,
    flip_tol: float = 2e-3,
    ma_jump_tol: float = 5e-3,
    refine: int = 16,
    gate: bool = False,
    max_rows: int = 1000,
) -> CheckResult:
    """Tendon-length discontinuities and abrupt moment-arm sign flips over joint sweeps.

    Each independent joint is swept through its range (other joints at the default
    pose, couplings projected). Between samples, a smooth length satisfies
    ``ΔL ≈ ½ (L'_k + L'_{k+1}) Δq``; a residual above *jump_tol* is a candidate C0
    jump. A sign change of ``L'`` with ``|L'| > flip_tol`` on both sides is a candidate
    abrupt moment-arm flip, and ``|ΔL'| > ma_jump_tol`` a moment-arm jump. Candidates
    are re-sampled *refine* times finer and kept only if they persist, so a steep but
    continuous transition is not reported as a jump.

    Returns:
        ``wraps.continuity`` with every confirmed event by tendon and joint.
    """
    t0 = time.perf_counter()
    probe = KinematicProbe(model)
    q0 = probe.default_qpos()
    o = mujoco.mjtObj
    events: list[dict[str, Any]] = []
    n_joint_tendon = 0
    for j in independent_joints(model, probe.couplings):
        lo, hi = joint_sweep_range(model, j)
        angles = np.linspace(lo, hi, n_samples)
        lengths, slopes = sweep_tendons(probe, q0, j, angles)
        dq = angles[1] - angles[0]
        active = np.flatnonzero(np.abs(slopes).max(0) > 1e-7)
        n_joint_tendon += active.size
        for t in active:
            L, g = lengths[:, t], slopes[:, t]
            resid = np.abs(np.diff(L) - 0.5 * (g[1:] + g[:-1]) * dq)
            flip = (np.sign(g[1:]) * np.sign(g[:-1]) < 0) & (
                np.minimum(np.abs(g[1:]), np.abs(g[:-1])) > flip_tol
            )
            gjump = np.abs(np.diff(g)) > ma_jump_tol
            for k in np.flatnonzero((resid > jump_tol) | flip | gjump):
                fine = np.linspace(angles[k], angles[k + 1], refine + 1)
                fl, fg = sweep_tendons(probe, q0, j, fine, np.array([t]))
                fl, fg = fl[:, 0], fg[:, 0]
                fdq = fine[1] - fine[0]
                fres = np.abs(np.diff(fl) - 0.5 * (fg[1:] + fg[:-1]) * fdq)
                i = int(np.argmax(fres))
                base = {
                    "tendon": _name(model, o.mjOBJ_TENDON, t),
                    "joint": model.joint(j).name,
                    "angle": float(fine[i]),
                }
                if resid[k] > jump_tol and fres.max() > jump_tol:
                    events.append(
                        {
                            **base,
                            "kind": "c0_jump",
                            "value_m": float(fres.max()),
                            "coarse_value_m": float(resid[k]),
                        }
                    )
                fflip = (np.sign(fg[1:]) * np.sign(fg[:-1]) < 0) & (
                    np.minimum(np.abs(fg[1:]), np.abs(fg[:-1])) > flip_tol
                )
                if flip[k] and fflip.any():
                    i = int(np.flatnonzero(fflip)[0])
                    events.append(
                        {
                            **base,
                            "angle": float(fine[i]),
                            "kind": "ma_sign_flip",
                            "value_m": float(min(abs(fg[i]), abs(fg[i + 1]))),
                            "ma_before_m": float(-fg[i]),
                            "ma_after_m": float(-fg[i + 1]),
                        }
                    )
                fj = np.abs(np.diff(fg))
                if gjump[k] and fj.max() > ma_jump_tol:
                    i = int(np.argmax(fj))
                    events.append(
                        {
                            **base,
                            "angle": float(fine[i]),
                            "kind": "ma_jump",
                            "value_m": float(fj.max()),
                        }
                    )
    by_kind = Counter(e["kind"] for e in events)
    events.sort(key=lambda e: (e["kind"], -e["value_m"]))
    metrics = {
        "n_c0_jumps": by_kind.get("c0_jump", 0),
        "n_ma_sign_flips": by_kind.get("ma_sign_flip", 0),
        "n_ma_jumps": by_kind.get("ma_jump", 0),
        "max_c0_jump_m": max(
            (e["value_m"] for e in events if e["kind"] == "c0_jump"), default=0.0
        ),
        "n_tendons_with_events": len({e["tendon"] for e in events}),
        "n_joint_tendon_sweeps": n_joint_tendon,
    }
    details = {
        "events": events[:max_rows],
        "tendons_with_c0_jumps": sorted(
            {e["tendon"] for e in events if e["kind"] == "c0_jump"}
        ),
        "tendons_with_sign_flips": sorted(
            {e["tendon"] for e in events if e["kind"] == "ma_sign_flip"}
        ),
    }
    config = {
        "n_samples": n_samples,
        "jump_tol_m": jump_tol,
        "flip_tol_m": flip_tol,
        "ma_jump_tol_m": ma_jump_tol,
        "refine": refine,
    }
    return _finish(
        "wraps.continuity",
        metrics,
        [TARGETS["c0"]],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


def _segment_tendons(
    probe: KinematicProbe,
    q0: np.ndarray,
    qa: np.ndarray,
    qb: np.ndarray,
    s: np.ndarray,
    tendons: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tendon lengths and ``dL/ds`` along ``q(s) = qa + s (qb - qa)`` (couplings followed).

    *qa*/*qb* hold the independent hinge/slide values; *q0* the rest of the pose.
    """
    m = probe.model
    ind = independent_joints(m, probe.couplings)
    adr, dof = m.jnt_qposadr[ind], m.jnt_dofadr[ind]
    lengths, slopes = [], []
    for x in s:
        q = q0.copy()
        q[adr] = qa + x * (qb - qa)
        probe.set(q)
        v = np.zeros(m.nv)
        v[dof] = qb - qa
        project_joint_couplings(probe.couplings, probe.data.qpos.copy(), v)
        jac = probe.tendon_jacobian()
        length = probe.data.ten_length
        if tendons is not None:
            jac, length = jac[tendons], length[tendons]
        lengths.append(np.array(length))
        slopes.append(jac @ v)
    return np.array(lengths), np.array(slopes)


def wrap_continuity_combined(
    model: mujoco.MjModel,
    *,
    n_segments: int = 256,
    n_samples: int = 101,
    jump_tol: float = 2e-4,
    refine: int = 16,
    seed: int = 0,
    gate: bool = False,
    max_rows: int = 1000,
) -> CheckResult:
    """Tendon-length jumps along random straight segments in joint space.

    :func:`wrap_continuity` moves one joint at a time from the default pose; a path
    can still jump when several joints move together. Each segment joins two
    configurations whose independent hinge/slide joints (both sides, all limbs) are
    drawn uniformly from their ranges (seeded), the couplings projected at every
    sample. Between samples a smooth length satisfies
    ``ΔL ≈ ½ (L'_k + L'_{k+1}) Δs``; a residual above *jump_tol* is re-sampled
    *refine* times finer and kept only if it persists.

    Returns:
        ``wraps.continuity_combined``: jumps per tendon, with each tendon's mirror
        partner's count so one-sided jumps stand out.
    """
    t0 = time.perf_counter()
    probe = KinematicProbe(model)
    q0 = probe.default_qpos()
    ind = independent_joints(model, probe.couplings)
    lo, hi = np.array([joint_sweep_range(model, j) for j in ind]).T
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, n_samples)
    ds = s[1] - s[0]
    o = mujoco.mjtObj
    events: list[dict[str, Any]] = []
    for seg in range(n_segments):
        qa, qb = rng.uniform(lo, hi), rng.uniform(lo, hi)
        lengths, slopes = _segment_tendons(probe, q0, qa, qb, s)
        resid = np.abs(np.diff(lengths, axis=0) - 0.5 * (slopes[1:] + slopes[:-1]) * ds)
        for k, t in zip(*np.nonzero(resid > jump_tol)):
            fine = np.linspace(s[k], s[k + 1], refine + 1)
            fl, fg = _segment_tendons(probe, q0, qa, qb, fine, np.array([t]))
            fres = np.abs(
                np.diff(fl[:, 0]) - 0.5 * (fg[1:, 0] + fg[:-1, 0]) * (fine[1] - fine[0])
            )
            if fres.max() > jump_tol:
                events.append(
                    {
                        "tendon": _name(model, o.mjOBJ_TENDON, t),
                        "segment": seg,
                        "s": float(fine[int(np.argmax(fres))]),
                        "value_m": float(fres.max()),
                    }
                )
    per: dict[str, dict[str, Any]] = {}
    for e in events:
        rec = per.setdefault(
            e["tendon"], {"n_jumps": 0, "segments": set(), "max_jump_m": 0.0}
        )
        rec["n_jumps"] += 1
        rec["segments"].add(e["segment"])
        rec["max_jump_m"] = max(rec["max_jump_m"], e["value_m"])
    partner = pair_names(_names(model, o.mjOBJ_TENDON, model.ntendon)).partner()
    by_tendon = {
        name: {
            "n_jumps": rec["n_jumps"],
            "n_segments": len(rec["segments"]),
            "max_jump_m": rec["max_jump_m"],
            "mirror": partner.get(name),
            "mirror_n_jumps": per.get(partner.get(name, ""), {}).get("n_jumps", 0)
            if name in partner
            else None,
        }
        for name, rec in sorted(per.items(), key=lambda kv: -kv[1]["max_jump_m"])
    }
    events.sort(key=lambda e: -e["value_m"])
    metrics = {
        "n_c0_jumps": len(events),
        "n_tendons_with_jumps": len(per),
        "n_segments_with_jumps": len({e["segment"] for e in events}),
        "max_c0_jump_m": max((e["value_m"] for e in events), default=0.0),
        "n_one_sided_tendons": sum(
            r["mirror_n_jumps"] == 0 for r in by_tendon.values()
        ),
    }
    details = {
        "by_tendon": by_tendon,
        "tendons_with_c0_jumps": sorted(per),
        "events": events[:max_rows],
    }
    config = {
        "n_segments": n_segments,
        "n_samples": n_samples,
        "jump_tol_m": jump_tol,
        "refine": refine,
        "seed": seed,
        "segments": "both ends uniform in the independent hinge/slide ranges (both sides), couplings projected, other joints at the default pose",
    }
    return _finish(
        "wraps.continuity_combined",
        metrics,
        [TARGETS["c0"]],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


# --- OpenSim parity -------------------------------------------------------------------


def _r2(ref: np.ndarray, pred: np.ndarray) -> float | None:
    ss_tot = float(((ref - ref.mean()) ** 2).sum())
    if ss_tot <= 1e-18:
        return None
    return 1.0 - float(((ref - pred) ** 2).sum()) / ss_tot


def _coordinate_base(coordinate: str) -> str:
    return "_".join(t for t in coordinate.split("_") if t not in _RIGHT | _LEFT)


_RIGID_CAPABLE_CLASSES = ("Millard2012EquilibriumMuscle", "DeGrooteFregly2016Muscle")
CoordinateMap = Mapping[str, "tuple[str, float] | Mapping[str, float]"]


def _recipe(entry: tuple[str, float] | Mapping[str, float]) -> dict[str, float]:
    """``{joint: coef}`` of a coordinate-map entry (``(joint, sign)`` or a recipe)."""
    if isinstance(entry, tuple):
        return {entry[0]: float(entry[1])}
    return {str(j): float(c) for j, c in entry.items()}


def _muscle_family(name: str) -> str:
    """``DELT1`` -> ``DELT``, ``EO3_r`` -> ``EO``, ``addmagDist_l`` -> ``addmagDist``."""
    return re.sub(r"\d+$", "", re.sub(r"_[rl]$", "", name)) or name


def _reference_artifacts(rows: Sequence[Any], tol: float) -> set[tuple]:
    """``(pose, muscle, coordinate, angle)`` of reference samples next to a length jump.

    Along a smooth path ``ΔL ≈ -½ (r_k + r_{k+1}) Δq`` (OpenSim sign); a residual
    above *tol* marks both samples (a jump in the reference's own path).
    """
    sweeps: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for r in rows:
        sweeps[(r.pose_id, r.muscle, r.coordinate)].append(r)
    out = set()
    for key, rs in sweeps.items():
        rs = sorted(rs, key=lambda r: r.angle_rad)
        q = np.array([r.angle_rad for r in rs])
        length = np.array([r.mtu_length_m for r in rs])
        ma = np.array([r.reference_m for r in rs])
        resid = np.abs(np.diff(length) + 0.5 * (ma[1:] + ma[:-1]) * np.diff(q))
        for k in np.flatnonzero(resid > tol):
            out.add((*key, float(q[k])))
            out.add((*key, float(q[k + 1])))
    return out


def resolve_joint(model: mujoco.MjModel, name: str) -> int:
    """Joint id of *name*, else of ``name + "_r"``; -1 if neither exists.

    The OpenSim coordinate maps name four right-hand joints without a side
    suffix (``cmc_flexion``, ``cmc_abduction``, ``md3_flexion``,
    ``pm4_flexion``), as myo_sim does; ``myofullbody_v2``'s hand pass adds it.
    """
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_r")
    return int(jid)


def opensim_parity(
    model: mujoco.MjModel,
    bundle: OpenSimRefBundle | None,
    *,
    coordinate_map: CoordinateMap = RAJAGOPAL_COORDINATE_MAP,
    ignored_coordinates: Iterable[str] = RAJAGOPAL_IGNORED_COORDINATES,
    follow_couplings: bool = True,
    name_map: Mapping[str, str] | None = None,
    muscle_filter: str | None = None,
    coordinate_groups: Mapping[str, str] = COORDINATE_GROUPS,
    placeholder_force: Mapping[str, str] | None = None,
    artifact_tol: float = 2e-4,
    reference_windows: Sequence[ReferenceWindow] = RAJAGOPAL_REFERENCE_WINDOWS,
    notes: Sequence[str] = RAJAGOPAL_REFERENCE_NOTES,
    name: str = "opensim.parity",
    gated_targets: Sequence[str] = (
        "hinge_median",
        "hinge_max",
        "multi_max",
        "multi_r2",
        "torque",
    ),
    gate: bool = False,
) -> CheckResult:
    """Moment arms, MTU lengths, muscle parameters and isometric torque against OpenSim tables.

    For every ``(pose_id, coordinate, angle)`` in ``moment_arms.csv``: start from the
    default pose (couplings projected) and write the pose's mapped coordinates
    (unmapped ones are listed and ignored), then evaluate ``r = -dL/dq_OpenSim`` and
    the MTU length. A coordinate maps to MuJoCo joints as ``(joint, sign)`` or as a
    recipe ``{joint: coef}`` with ``q_joint = coef q_OpenSim``. With
    *follow_couplings* the mapped joints are set and the couplings projected, and
    ``r`` follows the coupled joints; otherwise every recipe joint is set directly
    (the recipe lists the dependents) and ``r = Σ coef r_joint``. Isometric torque
    sums ``r F`` over the reference muscles at full and zero activation (zero
    velocity, rigid tendon). MuJoCo's optimal fiber and tendon slack lengths are the
    rigid-tendon ``L0 = Δlengthrange / Δrange`` and ``LT = lengthrange_0 - range_0 L0``.

    Reference samples next to a jump in the reference's own path length are
    excluded from the errors and counted (``reference_artifacts``). Samples in a
    *reference_windows* entry are scored as that window says and counted
    (``reference_windows``). Everything that cannot be compared is listed with its
    reason under ``not_comparable``.

    Args:
        model: Compiled model.
        bundle: Reference tables; ``None`` or missing files give ``not_run``.
        coordinate_map: OpenSim coordinate -> ``(joint, sign)`` or ``{joint: coef}``.
        ignored_coordinates: Coordinates that do not change muscle paths.
        follow_couplings: Project the couplings after setting the mapped joints.
        name_map: OpenSim muscle name -> MuJoCo actuator name (default: equal).
        muscle_filter: Regex on the MuJoCo name of the muscles to compare.
        coordinate_groups: Side-free coordinate -> reporting group.
        placeholder_force: MuJoCo muscle -> why its reference force parameters are
            placeholders (paths still compared; parameters and torque not).
        artifact_tol: Reference length-jump residual (m) that marks an artifact.
        reference_windows: Samples whose reference length is not a path length.
        notes: Caveats of the reference, recorded in the config.
        name: Check id.
        gated_targets: Keys of :data:`TARGETS` this check is gated on.
        gate: Gate on the targets.

    Returns:
        The check, with per-muscle, per-coordinate, per-group and per-muscle-family errors.
    """
    t0 = time.perf_counter()
    if bundle is None:
        return not_run(name, "no OpenSim reference bundle given")
    missing = bundle.missing()
    if missing:
        return not_run(
            name,
            f"reference tables missing in {bundle.root}: {', '.join(missing)}",
            config={"root": str(bundle.root)},
        )
    name_map = dict(name_map or {})
    placeholder_force = dict(placeholder_force or {})
    keep = re.compile(muscle_filter) if muscle_filter else None
    poses = bundle.poses()
    ma_rows = bundle.moment_arms()
    params = {p.muscle: p for p in bundle.muscle_params()}
    torque_rows = bundle.isometric_torque()
    ignored = set(ignored_coordinates)
    probe = KinematicProbe(model)
    q_default = probe.default_qpos()
    act_id = {model.actuator(a).name: a for a in range(model.nu)}

    def actuator(ref_muscle: str) -> int | None:
        mj = name_map.get(ref_muscle, ref_muscle)
        if keep is not None and not keep.search(mj):
            return None
        return act_id.get(mj)

    compared = {
        r.muscle
        for r in ma_rows
        if keep is None or keep.search(name_map.get(r.muscle, r.muscle))
    }
    not_comparable: list[dict[str, Any]] = [
        {
            "item": f"muscle {m} ({name_map.get(m, m)})",
            "reason": "no MuJoCo actuator of that name",
        }
        for m in sorted(compared)
        if actuator(m) is None
    ]
    recipes = {c: _recipe(e) for c, e in coordinate_map.items()}
    joint_id: dict[str, dict[int, float]] = {}
    for coord, recipe in recipes.items():
        ids = {j: resolve_joint(model, j) for j in recipe}
        absent = sorted(j for j, i in ids.items() if i < 0)
        if absent:
            if any(r.coordinate == coord for r in ma_rows):
                not_comparable.append(
                    {
                        "item": f"coordinate {coord}",
                        "reason": f"MuJoCo joints {absent} not in the model",
                    }
                )
            continue
        joint_id[coord] = {ids[j]: coef for j, coef in recipe.items()}
    recipe_adr = np.array(
        sorted({int(model.jnt_qposadr[j]) for r in joint_id.values() for j in r}),
        dtype=int,
    )
    unmapped: set[str] = set()

    def configure(pose_id: str, coordinate: str, angle: float) -> np.ndarray:
        q = q_default.copy()
        if not follow_couplings:
            q[recipe_adr] = 0.0
        for c, v in {**poses.get(pose_id, {}), coordinate: angle}.items():
            if c in joint_id:
                for j, coef in joint_id[c].items():
                    adr = model.jnt_qposadr[j]
                    q[adr] = coef * v + (0.0 if follow_couplings else q[adr])
            elif c not in ignored:
                unmapped.add(c)
        probe.set(q, project=follow_couplings)
        v = np.zeros(model.nv)
        for j, coef in joint_id[coordinate].items():
            if follow_couplings:
                v += coef * probe.direction(j)
            else:
                v[model.jnt_dofadr[j]] += coef
        return v

    windows = [(re.compile(w.muscle), w) for w in reference_windows]

    def window(muscle: str, pose_id: str, coord: str, angle: float) -> str | None:
        """The coordinate of the reference window the sample is in, if any."""
        side = re.search(r"_([rl])$", muscle)
        for pattern, w in windows:
            if not pattern.search(muscle):
                continue
            wc = w.coordinate.format(side=side.group(1) if side else "")
            value = angle if coord == wc else poses.get(pose_id, {}).get(wc, 0.0)
            if w.lo_rad <= value < w.hi_rad:
                return wc
        return None

    artifacts = _reference_artifacts(ma_rows, artifact_tol)
    n_artifact: Counter[tuple[str, str]] = Counter()
    n_window: Counter[tuple[str, str]] = Counter()
    n_window_ma: Counter[tuple[str, str]] = Counter()
    samples: dict[tuple[str, str, float], list[Any]] = defaultdict(list)
    for r in ma_rows:
        samples[(r.pose_id, r.coordinate, r.angle_rad)].append(r)
    per: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    skipped_coords: set[str] = set()
    for (pose_id, coord, angle), rows in samples.items():
        if coord not in joint_id:
            skipped_coords.add(coord)
            continue
        v = configure(pose_id, coord, angle)
        mom = probe.moment()
        for r in rows:
            a = actuator(r.muscle)
            if a is None:
                continue
            if (pose_id, r.muscle, coord, angle) in artifacts:
                n_artifact[(r.muscle, coord)] += 1
                continue
            rec = per[(r.muscle, coord)]
            wc = window(r.muscle, pose_id, coord, angle)
            ref_ma = r.reference_m
            if wc is not None:
                n_window[(r.muscle, coord)] += 1
                if coord == wc:
                    ref_ma = r.moment_arm_m
                    n_window_ma[(r.muscle, coord)] += 1
            rec["ref_ma"].append(ref_ma)
            rec["osim_ma"].append(r.moment_arm_m)
            rec["mj_ma"].append(float(-(mom[a] @ v)))
            if wc is None:
                rec["ref_len"].append(r.mtu_length_m)
                rec["mj_len"].append(float(probe.data.actuator_length[a]))

    muscle_rows = []
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    corr: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (muscle, coord), rec in per.items():
        ref, mj = np.array(rec["ref_ma"]), np.array(rec["mj_ma"])
        err = np.abs(mj - ref)
        lerr = np.abs(np.array(rec["mj_len"]) - np.array(rec["ref_len"]))
        group = coordinate_groups.get(_coordinate_base(coord), "other")
        r2 = _r2(ref, mj)
        oerr = np.abs(mj - np.array(rec["osim_ma"]))
        muscle_rows.append(
            {
                "muscle": muscle,
                "coordinate": coord,
                "group": group,
                "n": int(ref.size),
                "n_reference_artifacts": n_artifact[(muscle, coord)],
                "n_reference_window": n_window[(muscle, coord)],
                "median_abs_err_m": float(np.median(err)),
                "max_abs_err_m": float(err.max()),
                "r2": r2,
                "median_abs_len_err_m": float(np.median(lerr)) if lerr.size else None,
                "max_abs_len_err_m": float(lerr.max()) if lerr.size else None,
                "max_abs_err_vs_computeMomentArm_m": float(oerr.max()),
            }
        )
        for g in (
            group,
            f"coord:{coord}",
            f"muscle:{_muscle_family(name_map.get(muscle, muscle))}",
            "all",
        ):
            for key, val in (
                ("err", err),
                ("lerr", lerr),
                ("ref", ref),
                ("mj", mj),
                ("oerr", oerr),
            ):
                groups[g][key].extend(val.tolist())
            if r2 is not None:
                groups[g]["r2s"].append(r2)
            groups[g]["pairs"].append(1.0)
        corr[coord].extend(zip(ref.tolist(), mj.tolist()))
    sign_warnings = []
    for coord, pairs in corr.items():
        a = np.array(pairs)
        if len(a) > 2 and a[:, 0].std() > 0 and a[:, 1].std() > 0:
            c = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
            if c < -0.5:
                sign_warnings.append(
                    {
                        "coordinate": coord,
                        "pooled_correlation": c,
                        "note": "probable sign convention mismatch",
                    }
                )
    group_rows = {}
    for g, rec in groups.items():
        err, ref, mj = np.array(rec["err"]), np.array(rec["ref"]), np.array(rec["mj"])
        group_rows[g] = {
            "n_pairs": len(rec["pairs"]),
            "n": int(err.size),
            "median_abs_err_m": float(np.median(err)),
            "p90_abs_err_m": float(np.percentile(err, 90)),
            "max_abs_err_m": float(err.max()),
            "pooled_r2": _r2(ref, mj),
            "min_muscle_r2": min(rec["r2s"]) if rec.get("r2s") else None,
            "median_muscle_r2": float(np.median(rec["r2s"]))
            if rec.get("r2s")
            else None,
            "median_abs_len_err_m": float(np.median(rec["lerr"]))
            if rec["lerr"]
            else None,
            "median_abs_err_vs_computeMomentArm_m": float(np.median(rec["oerr"])),
            "max_abs_err_vs_computeMomentArm_m": float(np.max(rec["oerr"])),
        }

    param_rows = []
    is_muscle = set(muscle_actuators(model))
    elastic = em.elastic_actuator_mask(model)
    for muscle, p in params.items():
        a = actuator(muscle)
        if a is None or a not in is_muscle:
            continue
        mj_name = model.actuator(a).name
        if mj_name in placeholder_force:
            not_comparable.append(
                {
                    "item": f"muscle parameters and torque of {mj_name}",
                    "reason": placeholder_force[mj_name],
                }
            )
            continue
        if elastic[a]:
            f0, l0, lt = (float(x) for x in model.actuator_gainprm[a, :3])
            vmax = float(model.actuator_gainprm[a, 4])
        else:
            lr = model.actuator_lengthrange[a]
            rng = model.actuator_gainprm[a, :2]
            l0 = float((lr[1] - lr[0]) / (rng[1] - rng[0]))
            lt = float(lr[0] - rng[0] * l0)
            f0 = peak_isometric_force(model, a)
            vmax = float(model.actuator_gainprm[a, 6])
        param_rows.append(
            {
                "muscle": muscle,
                "F0_n": f0,
                "F0_ref_n": p.max_isometric_force_n,
                "F0_rel_err": f0 / p.max_isometric_force_n - 1
                if p.max_isometric_force_n
                else None,
                "L0_m": l0,
                "L0_ref_m": p.optimal_fiber_length_m,
                "L0_rel_err": l0 / p.optimal_fiber_length_m - 1
                if p.optimal_fiber_length_m
                else None,
                "LT_m": lt,
                "LT_ref_m": p.tendon_slack_length_m,
                "LT_rel_err": lt / p.tendon_slack_length_m - 1
                if p.tendon_slack_length_m
                else None,
                "vmax_L0_s": vmax,
                "vmax_ref_L0_s": p.max_contraction_velocity_lopt_s,
                "pennation_ref_rad": p.pennation_angle_rad,
            }
        )

    # Reference torque per sample: rigid tendons and exact (FD) moment arms when the
    # per-muscle forces exist, else the rigid columns of isometric_torque.csv. A model
    # with elastic muscles compares with the file's own tendon models. Passive torque
    # is fiber-only (no Millard minimum activation).
    ref_torque: dict[tuple[str, str, float], dict[str, Any]] = {}
    tendon_model = "model" if elastic.any() else "rigid"
    forces = bundle.isometric_muscle_force(tendon_model)
    rigid_columns = bool(torque_rows) and all(
        r.torque_max_activation_rigid_nm is not None for r in torque_rows
    )
    # Thelen2003 / Schutte1993 muscles cannot ignore tendon compliance, so their
    # tables have no rigid columns and only compliant-tendon torques.
    compliant_only = bool(
        {p.muscle_class for p in params.values()} - set(_RIGID_CAPABLE_CLASSES)
    )
    if placeholder_force and any(
        actuator(m) is not None
        and model.actuator(actuator(m)).name in placeholder_force
        for m in params
    ):
        torque_source = None
        not_comparable.append(
            {
                "item": "isometric torque",
                "reason": "the reference sums muscles whose force parameters are placeholders",
            }
        )
    elif forces:
        torque_source = f"isometric_muscle_force.csv, {tendon_model} tendons: sum F_along_tendon * moment_arm_fd_m (a=1), passive fiber force along tendon * moment_arm_fd_m (a=0)"
        for f in forces:
            rec = ref_torque.setdefault(
                (f.pose_id, f.coordinate, f.angle_rad),
                {"max": 0.0, "passive": 0.0, "muscles": set()},
            )
            if window(f.muscle, f.pose_id, f.coordinate, f.angle_rad) is not None:
                rec["window"] = True
                continue
            rec["muscles"].add(f.muscle)
            if (f.pose_id, f.muscle, f.coordinate, f.angle_rad) in artifacts:
                rec["artifact"] = True
            if f.activation_cmd >= 0.5:
                rec["max"] += f.fiber_force_along_tendon_n * f.moment_arm_fd_m
            else:
                rec["passive"] += (
                    f.passive_fiber_force_along_tendon_n * f.moment_arm_fd_m
                )
    elif rigid_columns or elastic.any() or not compliant_only:
        torque_source = (
            "isometric_torque.csv "
            + ("rigid columns" if rigid_columns else "base columns")
            + " (OpenSim computeMomentArm)"
        )
        for r in torque_rows:
            passive = (
                r.torque_passive_fiber_only_rigid_nm
                if rigid_columns
                else r.torque_passive_fiber_only_nm
            )
            ref_torque[(r.pose_id, r.coordinate, r.angle_rad)] = {
                "max": r.torque_max_activation_rigid_nm
                if rigid_columns
                else r.torque_max_activation_nm,
                "passive": r.torque_passive_nm if passive is None else passive,
                "muscles": None,
                # The summed torque cannot leave a windowed muscle out: drop the sample.
                "artifact": any(
                    window(m, r.pose_id, r.coordinate, r.angle_rad) is not None
                    for m in params
                ),
            }
    else:
        torque_source = None
        not_comparable.append(
            {
                "item": "isometric torque",
                "reason": "no rigid-tendon reference: its muscle classes cannot ignore tendon compliance ("
                + ", ".join(
                    sorted(
                        {p.muscle_class for p in params.values()}
                        - set(_RIGID_CAPABLE_CLASSES)
                    )
                )
                + "), and the model's muscles are rigid-tendon",
            }
        )
    all_ref = sorted(
        {a for m in params if (a := actuator(m)) is not None and a in is_muscle}
    )
    # A sample whose reference sums a muscle at one of its own path jumps (e.g. a
    # rigid-tendon fiber stretched to kN of passive force) is excluded and counted.
    torque_artifacts = sorted(k for k, rec in ref_torque.items() if rec.get("artifact"))
    for k in torque_artifacts:
        del ref_torque[k]
    # Samples summing a muscle in a reference window leave it out on both sides.
    torque_windowed = sorted(k for k, rec in ref_torque.items() if rec.get("window"))
    peak: dict[tuple[str, str], float] = defaultdict(float)
    for (pose_id, coord, _), rec in ref_torque.items():
        peak[(pose_id, coord)] = max(peak[(pose_id, coord)], abs(rec["max"]))
    torque_out = []
    for (pose_id, coord, angle), rec in sorted(ref_torque.items()):
        if coord not in joint_id:
            skipped_coords.add(coord)
            continue
        muscles = (
            all_ref
            if rec["muscles"] is None
            else [a for m in sorted(rec["muscles"]) if (a := actuator(m)) is not None]
        )
        v = configure(pose_id, coord, angle)
        ma = -(probe.moment()[muscles] @ v)
        t_max = float(ma @ probe.muscle_force(muscles, 1.0))
        t_pas = float(ma @ probe.muscle_force(muscles, 0.0))
        scale = max(peak[(pose_id, coord)], 1e-9)
        torque_out.append(
            {
                "pose_id": pose_id,
                "coordinate": coord,
                "angle_rad": angle,
                "mj_max_nm": t_max,
                "ref_max_nm": rec["max"],
                "rel_err": abs(t_max - rec["max"]) / scale,
                "mj_passive_nm": t_pas,
                "ref_passive_nm": rec["passive"],
                "passive_abs_err_nm": abs(t_pas - rec["passive"]),
            }
        )

    def gmetric(g: str, key: str) -> Any:
        return group_rows.get(g, {}).get(key)

    rel_t = [t["rel_err"] for t in torque_out]
    len_errs = [
        r["median_abs_len_err_m"]
        for r in muscle_rows
        if r["median_abs_len_err_m"] is not None
    ]
    metrics = {
        "n_muscle_coordinate_pairs": len(muscle_rows),
        "median_abs_err_m": gmetric("all", "median_abs_err_m"),
        "p90_abs_err_m": gmetric("all", "p90_abs_err_m"),
        "max_abs_err_m": gmetric("all", "max_abs_err_m"),
        "min_muscle_r2": gmetric("all", "min_muscle_r2"),
        "median_muscle_r2": gmetric("all", "median_muscle_r2"),
        "hinge_median_abs_err_m": gmetric("hinge", "median_abs_err_m"),
        "hinge_max_abs_err_m": gmetric("hinge", "max_abs_err_m"),
        "multi_median_abs_err_m": gmetric("multi", "median_abs_err_m"),
        "multi_max_abs_err_m": gmetric("multi", "max_abs_err_m"),
        "multi_min_r2": gmetric("multi", "min_muscle_r2"),
        "hinge_min_r2": gmetric("hinge", "min_muscle_r2"),
        "median_abs_len_err_m": float(np.median(len_errs)) if len_errs else None,
        "max_rel_torque_err": max(rel_t) if rel_t else None,
        "median_rel_torque_err": float(np.median(rel_t)) if rel_t else None,
        "max_passive_torque_abs_err_nm": max(
            (t["passive_abs_err_nm"] for t in torque_out), default=None
        ),
        "median_abs_F0_rel_err": float(
            np.median(
                [
                    abs(p["F0_rel_err"])
                    for p in param_rows
                    if p["F0_rel_err"] is not None
                ]
            )
        )
        if param_rows
        else None,
        "n_sign_warnings": len(sign_warnings),
        "n_reference_artifact_samples": sum(n_artifact.values()),
        "n_torque_samples_at_reference_artifacts": len(torque_artifacts),
        "n_reference_window_samples": sum(n_window.values()),
        "n_reference_window_moment_arm_samples": sum(n_window_ma.values()),
        "n_torque_samples_at_reference_windows": len(torque_windowed),
        "n_not_comparable": len(not_comparable),
        "hinge_max_abs_err_vs_computeMomentArm_m": gmetric(
            "hinge", "max_abs_err_vs_computeMomentArm_m"
        ),
        "multi_max_abs_err_vs_computeMomentArm_m": gmetric(
            "multi", "max_abs_err_vs_computeMomentArm_m"
        ),
    }
    by_coord: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in torque_out:
        by_coord[t["coordinate"]].append(t)
    torque_summary = {
        c: {
            "median_rel_err": float(np.median([t["rel_err"] for t in ts])),
            "max_rel_err": float(max(t["rel_err"] for t in ts)),
            "rmse_max_nm": float(
                np.sqrt(np.mean([(t["mj_max_nm"] - t["ref_max_nm"]) ** 2 for t in ts]))
            ),
            "rmse_passive_nm": float(
                np.sqrt(
                    np.mean(
                        [(t["mj_passive_nm"] - t["ref_passive_nm"]) ** 2 for t in ts]
                    )
                )
            ),
        }
        for c, ts in sorted(by_coord.items())
    }
    details = {
        "groups": group_rows,
        "torque_by_coordinate": torque_summary,
        "muscles": sorted(muscle_rows, key=lambda r: -r["max_abs_err_m"]),
        "muscle_params": param_rows,
        "isometric_torque": torque_out,
        "sign_warnings": sign_warnings,
        "not_comparable": not_comparable,
        "reference_artifacts": [
            {"muscle": m, "coordinate": c, "n_samples": n}
            for (m, c), n in sorted(n_artifact.items())
        ],
        "torque_samples_at_reference_artifacts": [list(k) for k in torque_artifacts],
        "reference_windows": [
            {
                "muscle": m,
                "coordinate": c,
                "n_samples": n,
                "n_scored_against_computeMomentArm": n_window_ma[(m, c)],
            }
            for (m, c), n in sorted(n_window.items())
        ],
        "torque_samples_at_reference_windows": [list(k) for k in torque_windowed],
        "missing_muscles": sorted(
            name_map.get(m, m) for m in compared if actuator(m) is None
        ),
        "unmapped_pose_coordinates_ignored": sorted(unmapped),
        "swept_coordinates_not_mapped": sorted(skipped_coords),
    }
    config = {
        "root": str(bundle.root),
        "reference_model": bundle.model_id,
        "coordinate_map": {k: v for k, v in recipes.items()},
        "follow_couplings": follow_couplings,
        "name_map": name_map,
        "muscle_filter": muscle_filter,
        "ignored_coordinates": sorted(ignored),
        "artifact_tol_m": artifact_tol,
        "reference_notes": list(notes),
        "reference_windows": [dataclasses.asdict(w) for w in reference_windows],
        "moment_arm_convention": "OpenSim, r = -dL/dq along the coordinate (couplings followed, or the recipe's joints with their coefficients)",
        "moment_arm_reference": "moment_arm_fd_m (exact -dL/dq) where present, else moment_arm_m (also about a reference window's coordinate inside the window); *_vs_computeMomentArm_* compare to moment_arm_m",
        "torque": "MuJoCo: sum over the reference's muscles of r * F(act) at zero velocity (rigid tendon; elastic muscles at static fiber equilibrium)",
        "torque_reference": torque_source,
    }
    return _finish(
        name,
        metrics,
        [TARGETS[k] for k in gated_targets],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


@dataclasses.dataclass(frozen=True)
class OpenSimReferenceSet:
    """One OpenSim reference model and how to compare a myo_sim body with it.

    Attributes:
        check: Check id of its result.
        bundle: The reference tables.
        kwargs: Keyword arguments of :func:`opensim_parity`.
    """

    check: str
    bundle: OpenSimRefBundle
    kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def run(self, model: mujoco.MjModel, gate: bool = False) -> CheckResult:
        """:func:`opensim_parity` of *model* against this set."""
        return opensim_parity(
            model, self.bundle, name=self.check, gate=gate, **self.kwargs
        )


# Reporting groups of the arm, hand and lumbar coordinates.
ARM_COORDINATE_GROUPS: dict[str, str] = {
    "elv_angle": "shoulder",
    "shoulder_elv": "shoulder",
    "shoulder_rot": "shoulder",
    "elbow_flexion": "elbow",
    "pro_sup": "forearm",
    "deviation": "wrist",
    "flexion": "wrist",
    "cmc_flexion": "thumb",
    "cmc_abduction": "thumb",
    "mp_flexion": "thumb",
    "ip_flexion": "thumb",
    **{
        f"{j}{d}_{k}": "fingers"
        for d in range(2, 6)
        for j, k in (
            ("mcp", "flexion"),
            ("mcp", "abduction"),
            ("pm", "flexion"),
            ("md", "flexion"),
        )
    },
    "flex_extension": "lumbar_flex_extension",
    "lat_bending": "lumbar_lat_bending",
    "axial_rotation": "lumbar_axial_rotation",
}
# Reference sets whose muscles' force parameters are placeholders (paths are real).
PLACEHOLDER_FORCE_SOURCES = frozenset({"second_hand"})
DEFAULT_OPENSIM_REFS = (
    "rajagopal2016",
    "mobl_arms",
    "christophy2012_lumbar_c210",
    "second_hand",
)


def opensim_reference_sets(
    derived_root: Path | str, model_ids: Sequence[str] = DEFAULT_OPENSIM_REFS
) -> list[OpenSimReferenceSet]:
    """Reference sets of *model_ids* under *derived_root* (``biomech_refs/.../derived``).

    ``rajagopal2016`` keeps its fixed map (:data:`RAJAGOPAL_COORDINATE_MAP`, couplings
    followed) and check id ``opensim.parity``. The others read the right-side
    ``pose_recipe`` of their ``coordinate_map_myo_sim.json`` (joints set directly) and
    the name map and muscle filter of ``opensim_sources.json``; their check id is
    ``opensim.parity.<model_id>``. The left side is covered by the symmetry checks.
    """
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_sources,
    )

    sources = load_sources()
    out = []
    for mid in model_ids:
        root = Path(derived_root) / mid
        bundle = OpenSimRefBundle(root, model_id=mid)
        if mid == "rajagopal2016":
            out.append(OpenSimReferenceSet("opensim.parity", bundle))
            continue
        src = sources.get(mid, {})
        cmap_path = root / "coordinate_map_myo_sim.json"
        if not cmap_path.is_file():
            out.append(OpenSimReferenceSet(f"opensim.parity.{mid}", bundle))
            continue
        cmap = json.loads(cmap_path.read_text())
        recipes = {c: dict(r["myo_sim_joints"]) for c, r in cmap["pose_recipe"].items()}
        notes = list(cmap.get("open_questions", []))
        for c, r in cmap["pose_recipe"].items():
            dep = r.get("opensim_dependents_without_myo_sim_joint") or []
            if dep:
                notes.append(
                    f"{c}: OpenSim dependents without a myo_sim joint, so the MuJoCo pose is approximate: "
                    + ", ".join(d["opensim_coordinate"] for d in dep)
                )
        if src.get("caveat"):
            notes.append(src["caveat"])
        owned = [m for m in src.get("myo_sim_muscles", [])]
        dependents = [
            c
            for c, e in cmap.get("coordinates", {}).items()
            if c not in recipes and (e.get("opensim") or {}).get("coupled_to")
        ]
        kwargs: dict[str, Any] = {
            "coordinate_map": recipes,
            "ignored_coordinates": dependents,
            "follow_couplings": False,
            "name_map": {v: k for k, v in src.get("name_map", {}).items()},
            "muscle_filter": src.get("muscle_filter"),
            "coordinate_groups": ARM_COORDINATE_GROUPS,
            "notes": notes,
            "reference_windows": (),
            "gated_targets": (),
        }
        if mid in PLACEHOLDER_FORCE_SOURCES:
            kwargs["placeholder_force"] = {
                m: src.get("caveat", "placeholder force parameters") for m in owned
            }
        out.append(OpenSimReferenceSet(f"opensim.parity.{mid}", bundle, kwargs))
    return out


def passive_moment_reference() -> CheckResult:
    """The optional passive joint-moment comparison (Silder 2007), recorded as not run."""
    return not_run(
        "opensim.passive_moment",
        "optional: the staging report flags the Silder 2007 gastrocnemius term and the Riener-Edrich 1999 coefficients as unverified, so no comparison is made or gated",
    )


# --- CPU vs MuJoCo Warp ----------------------------------------------------------------


def apply_solver(
    model: mujoco.MjModel, solver: Mapping[str, Any] = MIMIC_SOLVER
) -> mujoco.MjModel:
    """Set integrator, timestep and solver budget on a compiled model (in place)."""
    o = model.opt
    o.integrator = int(
        getattr(mujoco.mjtIntegrator, f"mjINT_{str(solver['integrator']).upper()}")
    )
    o.timestep = float(solver["timestep"])
    o.iterations = int(solver["iterations"])
    o.ls_iterations = int(solver["ls_iterations"])
    eulerdamp = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    if solver.get("disable_eulerdamp"):
        o.disableflags |= eulerdamp
    else:
        o.disableflags &= ~eulerdamp
    return model


def training_solver(model_name: str) -> Mapping[str, Any] | None:
    """Solver settings the Mimic env trains *model_name* with.

    ``native``: :data:`NATIVE_SOLVER`; ``v1``: :data:`MIMIC_SOLVER`; anything else
    (``v2``, ``package.module:callable``): ``None``, i.e. the model's own options.
    """
    return {"native": NATIVE_SOLVER, "v1": MIMIC_SOLVER}.get(model_name)


def overflow_names(bits: int) -> list[str]:
    """Names of the ``mujoco_warp.OverflowType`` flags set in *bits*.

    Args:
        bits: OR of overflow flags.

    Returns:
        Flag names, excluding ``NONE`` and ``ALL``.
    """
    import mujoco_warp as mjwarp  # noqa: PLC0415

    return [
        m
        for m in mjwarp.OverflowType.__members__
        if m not in ("NONE", "ALL") and bits & int(mjwarp.OverflowType[m])
    ]


def size_warp_buffers(
    model: mujoco.MjModel, *, duration: float = 0.5, seed: int = 0
) -> tuple[int, int, dict[str, int]]:
    """``(nconmax, njmax)`` per world: twice the CPU peak over a passive drop and an excited rollout.

    Floors are 64 contacts and 256 constraint rows.
    """
    peaks = {}
    for excitation in ("none", "random"):
        stats = rollout_stats(
            model, duration=duration, excitation=excitation, seed=seed
        )
        peaks[f"{excitation}_ncon"] = stats["max_ncon"]
        peaks[f"{excitation}_nefc"] = stats["max_nefc"]
    ncon = max(peaks["none_ncon"], peaks["random_ncon"])
    nefc = max(peaks["none_nefc"], peaks["random_nefc"])
    return max(64, 2 * ncon), max(256, 2 * nefc), peaks


def warp_parity(
    model: mujoco.MjModel,
    *,
    steps: int = 128,
    seed: int = 0,
    hold: int = 10,
    nconmax: int | None = None,
    njmax: int | None = None,
    device: str | None = None,
    gate: bool = False,
    max_rows: int = 20,
) -> CheckResult:
    """Matched rollouts of float64 CPU MuJoCo and MuJoCo Warp under one excitation sequence.

    Both start from the default pose (couplings projected) with ``ctrl ~ U(0, 1)``
    resampled every *hold* steps from *seed*. Reports the max |difference| of qpos,
    tendon length and actuator force at selected steps, and the per-tendon length
    difference after the first ``forward`` (a pure wrap-geometry comparison).

    Returns:
        ``warp.parity``.
    """
    t0 = time.perf_counter()
    import mujoco_warp as mjwarp  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    if nconmax is None or njmax is None:
        nconmax, njmax, _ = size_warp_buffers(model)
    data = mujoco.MjData(model)
    c = JointCouplings.from_model(model)
    q = model.qpos0.copy()
    project_joint_couplings(c, q)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice(device):
        wm = mjwarp.put_model(model)
        wm.opt.warn_overflow = 0  # overflows are recorded in the result
        wd = mjwarp.put_data(model, data, nworld=1, nconmax=nconmax, njmax=njmax)
        mjwarp.forward(wm, wd)
        wp.synchronize()
        len0 = np.abs(wd.ten_length.numpy()[0] - data.ten_length)
        rng = np.random.default_rng(seed)
        lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
        hist = {"qpos": [], "ten_length": [], "actuator_force": []}
        overflow = 0
        for k in range(steps):
            if k % hold == 0:
                ctrl = np.clip(rng.uniform(0.0, 1.0, model.nu), lo, hi)
                data.ctrl[:] = ctrl
                wd.ctrl.assign(ctrl[None, :].astype(np.float32))
            mujoco.mj_step(model, data)
            mjwarp.step(wm, wd)
            wp.synchronize()
            for key in hist:
                hist[key].append(
                    float(
                        np.abs(getattr(wd, key).numpy()[0] - getattr(data, key)).max()
                    )
                )
            overflow |= int(wd.overflow.numpy()[0])
    marks = sorted({1, 16, 32, 64, steps} & set(range(1, steps + 1)))
    metrics: dict[str, Any] = {
        "ten_length_max_abs_m_step0": float(len0.max()),
        "overflow_bits": overflow,
        "overflow": overflow_names(overflow),
    }
    for key, vals in hist.items():
        for m in marks:
            metrics[f"{key}_max_abs_step{m}"] = vals[m - 1]
    worst = np.argsort(-len0)[:max_rows]
    details = {
        "worst_tendons_step0": [
            {"tendon": model.tendon(int(t)).name, "abs_diff_m": float(len0[t])}
            for t in worst
        ],
        "divergence": hist,
    }
    config = {
        "steps": steps,
        "seed": seed,
        "hold_steps": hold,
        "nconmax": nconmax,
        "njmax": njmax,
        "integrator": mujoco.mjtIntegrator(int(model.opt.integrator)).name,
        "timestep": float(model.opt.timestep),
        "iterations": int(model.opt.iterations),
        "ls_iterations": int(model.opt.ls_iterations),
        "cpu": "float64",
        "warp": "float32",
    }
    return _finish(
        "warp.parity",
        metrics,
        [TARGETS["warp_len"]],
        gate=gate,
        details=details,
        config=config,
        started=t0,
    )


def warp_throughput(
    models: Mapping[str, mujoco.MjModel],
    *,
    num_envs: Sequence[int] = (1, 4, 16, 64, 256, 1024, 2048, 4096),
    steps: int = 50,
    nconmax: Mapping[str, int] | None = None,
    njmax: Mapping[str, int] | None = None,
    device: str = "cuda:0",
    seed: int = 0,
    warmup_steps: int = 0,
) -> CheckResult:
    """Env-steps/s and GPU memory of raw ``mujoco_warp`` stepping versus ``num_envs``.

    Each world gets random ``ctrl ~ U(0, 1)``; after *warmup_steps* untimed steps
    (to reach contact with the floor), one step is captured into a CUDA graph
    and launched *steps* times. Memory is the device's used memory (total - free) after
    the run and Warp's mempool high-water mark. Buffer sizes are per world.

    Args:
        models: Variant name -> compiled model (solver options as set).
        num_envs: World counts to measure.
        steps: Timed graph launches per point.
        nconmax: Per-variant contacts per world (default :func:`size_warp_buffers`).
        njmax: Per-variant constraint rows per world.
        device: Warp CUDA device.
        seed: Ctrl seed.
        warmup_steps: Untimed graph launches before timing.

    Returns:
        ``warp.throughput`` (always ``measured``); a point that fails is recorded with
        its error, not dropped.
    """
    t0 = time.perf_counter()
    import gc  # noqa: PLC0415

    import mujoco_warp as mjwarp  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    rows = []
    metrics: dict[str, Any] = {}
    sizes = {}
    for variant, model in models.items():
        if nconmax and njmax and variant in nconmax and variant in njmax:
            ncon, nj = nconmax[variant], njmax[variant]
        else:
            ncon, nj, _ = size_warp_buffers(model)
        sizes[variant] = {"nconmax": ncon, "njmax": nj, "nv": model.nv, "nu": model.nu}
        with wp.ScopedDevice(device):
            wm = mjwarp.put_model(model)
            wm.opt.warn_overflow = 0  # overflows are recorded per point
            for n in num_envs:
                row: dict[str, Any] = {"variant": variant, "num_envs": n}
                try:
                    wp.synchronize()
                    gc.collect()
                    free0 = wp.get_device(device).free_memory
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    wd = mjwarp.put_data(model, data, nworld=n, nconmax=ncon, njmax=nj)
                    rng = np.random.default_rng(seed)
                    wd.ctrl.assign(
                        rng.uniform(0.0, 1.0, (n, model.nu)).astype(np.float32)
                    )
                    mjwarp.step(wm, wd)
                    with wp.ScopedCapture() as capture:
                        mjwarp.step(wm, wd)
                    for _ in range(warmup_steps + 1):
                        wp.capture_launch(capture.graph)
                    wp.synchronize()
                    tic = time.perf_counter()
                    for _ in range(steps):
                        wp.capture_launch(capture.graph)
                    wp.synchronize()
                    wall = time.perf_counter() - tic
                    dev = wp.get_device(device)
                    bits = int(np.bitwise_or.reduce(wd.overflow.numpy()))
                    row.update(
                        env_steps_per_s=n * steps / wall,
                        step_ms=1e3 * wall / steps,
                        device_used_gb=(dev.total_memory - dev.free_memory) / 2**30,
                        alloc_delta_gb=(free0 - dev.free_memory) / 2**30,
                        mempool_high_gb=wp.get_mempool_used_mem_high(dev) / 2**30
                        if wp.is_mempool_enabled(dev)
                        else None,
                        finite=bool(np.isfinite(wd.qpos.numpy()).all()),
                        overflow=overflow_names(bits),
                        max_nacon=int(wd.nacon.numpy()[0]),
                        max_nefc=int(wd.nefc.numpy().max()),
                        solver_niter_max=int(wd.solver_niter.numpy().max()),
                    )
                    del wd, capture
                except Exception as err:  # noqa: BLE001 - recorded in the result
                    row["error"] = f"{type(err).__name__}: {err}"
                rows.append(row)
                if "env_steps_per_s" in row:
                    metrics[f"{variant}/n{n}/env_steps_per_s"] = row["env_steps_per_s"]
                    metrics[f"{variant}/n{n}/device_used_gb"] = row["device_used_gb"]
    metrics["n_points_failed"] = sum("error" in r for r in rows)
    metrics["n_points_overflowed"] = sum(bool(r.get("overflow")) for r in rows)
    config = {
        "num_envs": list(num_envs),
        "steps": steps,
        "warmup_steps": warmup_steps,
        "device": device,
        "buffers_per_world": sizes,
        "timing": "CUDA graph of one mjwarp.step, launched `steps` times",
    }
    return _finish(
        "warp.throughput",
        metrics,
        [],
        gate=False,
        details={"points": rows},
        config=config,
        started=t0,
    )


# --- registry ---------------------------------------------------------------------------

CHECK_GROUPS: dict[str, tuple[str, ...]] = {
    "static": (
        "static.symmetry",
        "static.inertia",
        "static.segment_mass",
        "static.ligaments",
        "static.counts",
    ),
    "functional": ("functional.symmetry",),
    "energy": ("energy.passive",),
    "integrators": ("integrators.benchmark",),
    "wraps": ("wraps.continuity", "wraps.continuity_combined"),
    "opensim": ("opensim.parity", "opensim.passive_moment"),
    "warp": ("warp.parity", "warp.throughput"),
}


def run_cpu_checks(
    spec: mujoco.MjSpec,
    groups: Iterable[str],
    *,
    reference_sets: Sequence[OpenSimReferenceSet] = (),
    gate: bool = False,
    integrator_kwargs: Mapping[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> list[CheckResult]:
    """Run the CPU check *groups* on *spec* (compiled once), each guarded so one error does not stop the rest.

    The ``opensim`` group runs one check per entry of *reference_sets* (none given:
    ``opensim.parity`` is ``not_run``), then ``opensim.passive_moment``.

    Returns:
        Results in run order; a check that raises becomes an ``error`` result.
    """
    model = spec.compile()
    runners: dict[str, Callable[[], CheckResult]] = {
        "static.symmetry": lambda: static_symmetry(model, gate=gate),
        "static.inertia": lambda: inertia_audit(model, gate=gate),
        "static.segment_mass": lambda: segment_mass_audit(model, gate=gate),
        "static.ligaments": lambda: ligament_audit(model, gate=gate),
        "static.counts": lambda: model_counts(model, spec),
        "functional.symmetry": lambda: functional_symmetry(model, gate=gate),
        "energy.passive": lambda: passive_energy(spec, gate=gate),
        "integrators.benchmark": lambda: integrator_benchmark(
            spec, gate=gate, **(integrator_kwargs or {})
        ),
        "wraps.continuity": lambda: wrap_continuity(model, gate=gate),
        "wraps.continuity_combined": lambda: wrap_continuity_combined(model, gate=gate),
        "opensim.passive_moment": passive_moment_reference,
    }
    for ref in reference_sets:
        runners[ref.check] = lambda ref=ref: ref.run(model, gate=gate)
    if not reference_sets:
        runners["opensim.parity"] = lambda: opensim_parity(model, None)
    out = []
    for group in groups:
        names = CHECK_GROUPS[group]
        if group == "opensim":
            names = (*(r.check for r in reference_sets), *names)
        for name in dict.fromkeys(names):
            if name not in runners:
                continue
            log(f"[check] {name} ...")
            tic = time.perf_counter()
            try:
                result = runners[name]()
            except Exception as err:  # noqa: BLE001 - recorded in the scorecard
                result = CheckResult(
                    name=name,
                    status="error",
                    reason=f"{type(err).__name__}: {err}",
                    runtime_s=round(time.perf_counter() - tic, 3),
                )
            log(f"[check] {name}: {result.status} ({result.runtime_s:.1f}s)")
            out.append(result)
    return out


__all__ = [
    "CHECK_GROUPS",
    "COORDINATE_GROUPS",
    "MIMIC_SOLVER",
    "NATIVE_SOLVER",
    "SOLVER_BUDGETS",
    "training_solver",
    "RAJAGOPAL_COORDINATE_MAP",
    "RAJAGOPAL_REFERENCE_NOTES",
    "RAJAGOPAL_REFERENCE_WINDOWS",
    "ReferenceWindow",
    "SEGMENT_MASS_FRACTIONS",
    "TARGETS",
    "KinematicProbe",
    "MirrorFrames",
    "NamePairing",
    "apply_solver",
    "body_extent",
    "body_segments",
    "functional_symmetry",
    "independent_joints",
    "inertia_audit",
    "integrator_benchmark",
    "ligament_audit",
    "load_named_spec",
    "model_counts",
    "model_digest",
    "model_summary",
    "muscle_actuators",
    "name_side",
    "not_run",
    "opensim_parity",
    "opensim_reference_sets",
    "OpenSimReferenceSet",
    "overflow_names",
    "pair_names",
    "passive_energy",
    "passive_moment_reference",
    "peak_isometric_force",
    "pinned_root_spec",
    "rollout_stats",
    "run_cpu_checks",
    "size_warp_buffers",
    "solver_model",
    "static_symmetry",
    "sweep_tendons",
    "symmetry_maps",
    "warp_parity",
    "warp_throughput",
    "wrap_continuity",
    "wrap_continuity_combined",
]
