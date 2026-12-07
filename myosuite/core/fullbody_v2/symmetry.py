# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P0.2: left/right symmetry of ``myofullbody``, and a guard that keeps it.

The one left/right defect in myo_sim's ``myofullbody`` is the path of the left
longissimus thoracis pars thoracis slip ``LTpT_T12_l``. Its five sites (on the
midline bodies ``sacrum``, ``lumbar4``, ``lumbar3``, ``lumbar2`` and ``torso``)
carry the right side's coordinates, so the left muscle lies on the right one
(moment-arm asymmetry 94 mm about ``lat_bending``). Every midline body has its
local ``z`` axis normal to the sagittal plane, so the true left site is the right
site with ``z`` negated. :func:`apply` writes that and nothing else.

The muscle's ``lengthrange`` is stored explicitly in myo_sim (equal on both
sides; the compiler keeps it), and the mirrored path sweeps the same length
range as the right one, so no muscle parameter needs editing.

:func:`symmetry_violations` / :func:`check_symmetry` audit a compiled model with
:mod:`myosuite.biomechanics.fullbody_parity` and report every left/right
deviation beyond the known naming-only inconsistencies of the base model, so
later passes cannot reintroduce asymmetry unnoticed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

if TYPE_CHECKING:
    from myosuite.biomechanics.parity_contracts import CheckResult

MUSCLE = "LTpT_T12"
"""Base name of the muscle whose left path is mirrored."""

SITE_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (f"LTpT_T12_LTpT_t12_R-{p}_r", f"LTpT_T12_LTpT_t12_R-{p}_l")
    for p in ("P1", "P2", "P3", "P2_0", "P2_1")
)
"""``(right, left)`` sites of the ``LTpT_T12`` path, in path order."""

MIDLINE_BODIES: tuple[str, ...] = ("sacrum", "lumbar4", "lumbar3", "lumbar2", "torso")
"""Parent bodies of :data:`SITE_PAIRS`, in the same order."""

MIRROR = np.diag([1.0, 1.0, -1.0])
"""Sagittal reflection in the frame of each body of :data:`MIDLINE_BODIES`."""

KNOWN_UNPAIRED: dict[str, frozenset[str]] = {
    "bodies": frozenset({"chest_r"}),
    "geoms": frozenset({"back_cylinder_l"}),
}
"""Names without a mirror partner in the base model (midline elements named with a
side token)."""

KNOWN_PATH_NAMING: frozenset[tuple[str, str]] = frozenset(
    {("QL_mid_L2-12.1_r_tendon", "QL_mid_L2-12.1_l_tendon")}
)
"""Tendon pairs whose left path swaps the names of two sites (positions mirror)."""


def _tendon_sites(spec: mujoco.MjSpec, name: str) -> list[str]:
    tendon = spec.tendon(name)
    if tendon is None:
        raise ValueError(f"Tendon {name!r} not found in the spec")
    out = []
    for wrap in tendon.path:
        if int(wrap.type) != int(mujoco.mjtWrap.mjWRAP_SITE):
            raise ValueError(
                f"Tendon {name!r} has a non-site path element; revisit this pass"
            )
        out.append(wrap.target.name if wrap.target is not None else "")
    return out


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Mirror the left ``LTpT_T12`` path sites onto the right ones in place.

    Idempotent: sites already at the mirrored position are left as they are.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If the tendon paths or site parents are not the expected ones,
            or a left site is neither at the right site's position (the known
            myo_sim defect) nor at its mirror (already fixed).
    """
    del cfg
    for side, k in (("r", 0), ("l", 1)):
        path = _tendon_sites(spec, f"{MUSCLE}_{side}_tendon")
        if path != [pair[k] for pair in SITE_PAIRS]:
            raise ValueError(
                f"{MUSCLE}_{side}_tendon path is {path}, not the expected sites; "
                "revisit this pass"
            )
    edits = []
    for (right_name, left_name), body in zip(SITE_PAIRS, MIDLINE_BODIES):
        right, left = spec.site(right_name), spec.site(left_name)
        if right is None or left is None:
            raise ValueError(f"Site {right_name!r} or {left_name!r} not found")
        if right.parent.name != body or left.parent.name != body:
            raise ValueError(
                f"Sites {right_name!r} / {left_name!r} are on "
                f"{right.parent.name!r} / {left.parent.name!r}, not {body!r}"
            )
        p_r = np.asarray(right.pos, dtype=float)
        p_l = np.asarray(left.pos, dtype=float)
        mirrored = MIRROR @ p_r
        if not (np.array_equal(p_l, p_r) or np.array_equal(p_l, mirrored)):
            raise ValueError(
                f"Site {left_name!r} is at {p_l.tolist()}, neither the known myo_sim "
                f"defect {p_r.tolist()} nor its mirror {mirrored.tolist()}; "
                "revisit this pass"
            )
        edits.append((left, mirrored))
    for site, pos in edits:
        site.pos = pos
    return spec


def symmetry_violations(
    model: mujoco.MjModel,
    *,
    functional: bool = True,
    tol_pos: float = 1e-5,
    tol_rel: float = 1e-6,
    tol_axis: float = 1e-4,
) -> tuple[list[str], CheckResult, CheckResult | None]:
    """Left/right deviations of *model* beyond the base model's naming cases.

    Runs :func:`~myosuite.biomechanics.fullbody_parity.static_symmetry` (bodies,
    joints, sites, geoms, tendon paths, equalities, actuator parameters and
    ``lengthrange``) and, if *functional*,
    :func:`~myosuite.biomechanics.fullbody_parity.functional_symmetry` (moment
    arms and isometric forces of mirrored muscle pairs over mirrored joint
    sweeps, gated on the ``mirror_ma`` / ``mirror_f`` targets).

    Args:
        model: Compiled full-body model.
        functional: Also run the functional sweep.
        tol_pos: Position deviation listed as a violation [m].
        tol_rel: Relative parameter deviation listed as a violation.
        tol_axis: Axis deviation listed as a violation.

    Returns:
        The violation messages (empty when symmetric), and the static and
        functional check results.
    """
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    static = fp.static_symmetry(
        model, tol_pos=tol_pos, tol_rel=tol_rel, tol_axis=tol_axis, max_rows=100_000
    )
    det = static.details
    out = [
        f"{kind} {r['category']}: {r['right']} / {r['left']} = {r['value']:.3g}"
        f"{' (' + r['note'] + ')' if r['note'] else ''}"
        for kind, rows in det["deviations"].items()
        for r in rows
    ]
    for kind, summary in det["unpaired"].items():
        names = set(summary["unpaired_right"]) | set(summary["unpaired_left"])
        extra = sorted(names - KNOWN_UNPAIRED.get(kind, frozenset()))
        if extra:
            out.append(f"unpaired {kind}: {extra}")
    for row in det["tendon_path_mismatches"]:
        if (row["right"], row["left"]) not in KNOWN_PATH_NAMING:
            out.append(f"path {row['right']} / {row['left']}: {row['problems']}")
    out += [
        f"equality {r['right']} / {r['left']}: {r['problem']}"
        for r in det["equality_problems"]
    ]
    out += [
        f"contact pair without mirror: {p}" for p in det["contact_pairs_without_mirror"]
    ]
    func = None
    if functional:
        func = fp.functional_symmetry(model, max_rows=100_000)
        ma_t, f_t = fp.TARGETS["mirror_ma"].target, fp.TARGETS["mirror_f"].target
        out += [
            f"muscle {r['right']} / {r['left']}: |dma| {r['max_abs_dma_m']:.3g} m "
            f"at {r['at_joint']}, |dF| {r['max_abs_dF_n']:.3g} N"
            for r in func.details["pairs"]
            if r["max_abs_dma_m"] >= ma_t or r["max_abs_dF_n"] >= f_t
        ]
    return out, static, func


def check_symmetry(model: mujoco.MjModel, *, functional: bool = True) -> None:
    """Raise if *model* has any left/right deviation (see :func:`symmetry_violations`).

    Args:
        model: Compiled full-body model.
        functional: Also run the functional sweep.

    Raises:
        ValueError: Listing every violation.
    """
    violations, _, _ = symmetry_violations(model, functional=functional)
    if violations:
        raise ValueError(
            f"{len(violations)} left/right symmetry violation(s):\n  "
            + "\n  ".join(violations)
        )
