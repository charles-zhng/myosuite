# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Back-muscle cross-sections from MRI of young adults (``fix_back_muscle_area``, opt-in).

The ``ref_male_pcsa`` cross-sections of the erector spinae and multifidus come from
cadavers and one CT study. As anatomical area per vertebra
(:func:`~myosuite.biomechanics.back_muscle_refs.area_per_vertebra`) they give a fifth
to under a half of what scans of young adults show between T8 and L4, and the force per area
fitted to trunk strength makes up for it (97 N/cm2). This pass changes both:

* **Area.** One factor per group (thoracic and lumbar longissimus, iliocostalis to the
  ribs and to the lumbar spine, lumbar multifidus), fitted by non-negative least squares
  to the scans at T8-L5 and to the separate muscles at L1-L3; then the smallest
  deviations (sum of squared logarithms) of single fascicles that bring every vertebra
  inside the range of the scans. The transversospinalis already has its living area.
* **Force per area.** One value for all back muscles, so that the maximal isometric
  trunk extension moment stays that of the body without the pass.

Paths, fibre lengths and tendon lengths are unchanged. The factors are in
:data:`TABLE_FILE`, written by :func:`derive_table`
(``scripts/fullbody_v2/back_muscle_area.py``). They multiply the peak forces after
strength calibration and subject scaling, relative to the ``ref_male_pcsa`` sizes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.opensim_params import DATA_DIR

TABLE_FILE = DATA_DIR / "back_muscle_area.json"
"""Area factor per fascicle and the force per area, written by :func:`derive_table`."""

GROUPS: Mapping[str, tuple[str, str]] = {
    "longissimus_thoracic": (r"^LTpT_", "longissimus"),
    "longissimus_lumbar": (r"^LTpL_", "longissimus"),
    "iliocostalis_ribs": (r"^IL_R", "iliocostalis"),
    "iliocostalis_lumbar": (r"^IL_L", "iliocostalis"),
    "multifidus": (r"^MF_", "multifidus"),
}
"""Fitted group -> fascicle pattern and the muscle it belongs to in the scans."""

PART_WEIGHT = 0.15
"""Relative uncertainty given to the separate muscles, whose SD was not read."""

CALIBRATION = "ref_male_pcsa"
"""Strength record the factors refer to."""


def load_table(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The table :func:`derive_table` wrote."""
    return json.loads(Path(path).read_text())


def trunk_force_per_area() -> float:
    """Force per area [N/cm2] of the trunk muscles in :data:`CALIBRATION`."""
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        load_strength_variants,
    )

    record = load_strength_variants()["variants"][CALIBRATION]
    return float(record["pcsa_specific_tension"]["trunk"])


def force_per_area() -> float:
    """Force per area [N/cm2] of the back muscles with the pass."""
    return float(load_table()["force_per_area_n_cm2"])


def fit_group_factors(names: list[str], area: np.ndarray) -> dict[str, float]:
    """Non-negative least-squares factor of each group of :data:`GROUPS`.

    Args:
        names: Fascicle names without side suffix.
        area: Their ``(17, n)`` areas [cm2]
            (:func:`~myosuite.biomechanics.back_muscle_refs.area_per_vertebra`).
    """
    from scipy.optimize import nnls  # noqa: PLC0415

    from myosuite.biomechanics import back_muscle_refs as br  # noqa: PLC0415

    member = np.array(
        [[bool(re.match(p, n)) for n in names] for p, _ in GROUPS.values()]
    )
    by_group = area @ member.T
    fixed = area[:, ~member.any(0)].sum(1)
    rows, target = [], []
    for v in br.MEASURED:
        k = br.VERTEBRAE.index(v)
        lo, hi = br.band_cm2(v)
        half = 0.5 * (hi - lo)
        mean = float(np.mean([r.mean for r in br.BACK_AREA_CM2[v]]))
        rows.append(by_group[k] / half)
        target.append((mean - fixed[k]) / half)
    for v, parts in br.PARTS_CM2.items():
        k = br.VERTEBRAE.index(v)
        for part, cm2 in parts.items():
            own = np.array([p == part for _, p in GROUPS.values()])
            rows.append(np.where(own, by_group[k], 0.0) / (PART_WEIGHT * cm2))
            target.append(1.0 / PART_WEIGHT)
    factors, _ = nnls(np.array(rows), np.array(target))
    return dict(zip(GROUPS, factors.tolist(), strict=True))


def fit_fascicle_factors(
    names: list[str], area: np.ndarray, groups: Mapping[str, float]
) -> dict[str, float]:
    """Factor of each fascicle: its group's, changed as little as brings every measured
    vertebra inside :func:`~myosuite.biomechanics.back_muscle_refs.band_cm2`.

    Raises:
        RuntimeError: If no such factors are found.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    from myosuite.biomechanics import back_muscle_refs as br  # noqa: PLC0415

    factor = np.ones(len(names))
    free = np.zeros(len(names), dtype=bool)
    for g, (pattern, _) in GROUPS.items():
        own = np.array([bool(re.match(pattern, n)) for n in names])
        factor[own] = groups[g]
        free |= own
    rows = area[[br.VERTEBRAE.index(v) for v in br.MEASURED]] * factor
    x, rest = rows[:, free], rows[:, ~free].sum(1)
    lo, hi = np.array([br.band_cm2(v) for v in br.MEASURED]).T
    fit = minimize(
        lambda z: z @ z,
        np.zeros(free.sum()),
        jac=lambda z: 2.0 * z,
        constraints=[
            {"type": "ineq", "fun": lambda z: x @ np.exp(z) + rest - lo},
            {"type": "ineq", "fun": lambda z: hi - x @ np.exp(z) - rest},
        ],
        method="SLSQP",
        options={"maxiter": 500},
    )
    if not fit.success:
        raise RuntimeError(f"no fascicle factors fit the scans: {fit.message}")
    factor[free] *= np.exp(fit.x)
    return dict(zip(names, factor.tolist(), strict=True))


def _scaled(model: mujoco.MjModel, factors: np.ndarray) -> mujoco.MjModel:
    from myosuite.core.muscle_strength import scale_muscle_strength  # noqa: PLC0415

    out = model.__copy__()
    scale_muscle_strength(out, factors)
    return out


def derive_table() -> dict[str, Any]:
    """Derive :data:`TABLE_FILE`'s contents from the default body and the scans."""
    from myosuite.biomechanics import back_muscle_refs as br  # noqa: PLC0415
    from myosuite.biomechanics.trunk_neck_refs import (  # noqa: PLC0415
        coupled_trunk_moments,
    )
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
    )
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    base = FullbodyV2SpecConfig(fix_back_muscle_area=False)
    model = compile_spec(build_fullbody_v2_spec(base))
    sigma = trunk_force_per_area()
    names, area = br.area_per_vertebra(model, sigma)
    groups = fit_group_factors(names, area)
    fascicles = {
        n: round(f, 4) for n, f in fit_fascicle_factors(names, area, groups).items()
    }

    def extension(m: mujoco.MjModel) -> float:
        return coupled_trunk_moments(m, ("trunk_extension",))["trunk_extension"]

    actuators = [model.actuator(a).name for a in range(model.nu)]
    want = extension(model)
    lo, hi = (
        extension(_scaled(model, _factors(actuators, fascicles, s / sigma)))
        for s in (20.0, 60.0)
    )
    # the moment is linear in the back's force per area
    new = 20.0 + 40.0 * (want - lo) / (hi - lo)
    return {
        "force_per_area_n_cm2": round(new, 3),
        "groups": {g: round(f, 4) for g, f in groups.items()},
        "fascicles": fascicles,
        "meta": {
            "generator": "myosuite.core.fullbody_v2.back_muscle_area.derive_table",
            "trunk_extension_nm": round(want, 2),
            "mujoco": mujoco.__version__,
        },
    }


def write_table(table: Mapping[str, Any], path: Path = TABLE_FILE) -> None:
    """Write *table* as indented JSON."""
    Path(path).write_text(json.dumps(table, indent=1) + "\n")


def _factors(
    names: list[str], fascicles: Mapping[str, float], ratio: float
) -> np.ndarray:
    from myosuite.biomechanics.back_muscle_refs import BACK_PATTERN  # noqa: PLC0415

    return np.array(
        [
            ratio * fascicles.get(n[:-2], 1.0) if re.match(BACK_PATTERN, n) else 1.0
            for n in names
        ]
    )


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Scale the peak forces of the back muscles on both sides.

    Args:
        spec: Uncompiled spec after scaling and the muscle-model passes.
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If the body does not carry :data:`CALIBRATION`.
    """
    from myosuite.core.muscle_strength import (  # noqa: PLC0415
        scale_muscle_strength_spec,
    )

    if cfg.strength_calibration != CALIBRATION:
        raise ValueError(
            f"fix_back_muscle_area needs strength_calibration={CALIBRATION!r}, "
            f"got {cfg.strength_calibration!r}"
        )
    table = load_table()
    ratio = table["force_per_area_n_cm2"] / trunk_force_per_area()
    names = [a.name for a in spec.actuators]
    return scale_muscle_strength_spec(spec, _factors(names, table["fascicles"], ratio))


__all__ = [
    "CALIBRATION",
    "GROUPS",
    "TABLE_FILE",
    "apply",
    "derive_table",
    "fit_fascicle_factors",
    "fit_group_factors",
    "force_per_area",
    "load_table",
    "trunk_force_per_area",
    "write_table",
]
