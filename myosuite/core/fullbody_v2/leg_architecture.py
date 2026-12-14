# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Rajagopal 2016 fibre architecture for the rigid-tendon leg muscles (opt-in).

myo_sim's converter refitted each native leg muscle's optimal length ``L0`` and
tendon length ``LT``. Eleven of the 40 per side moved away from their source:
``L0`` 1.2-2.4x Rajagopal's (``glmax3`` 408 mm against 167 mm and a gluteus
maximus about 290 mm long; ``recfem``, ``vaslat``, ``vasint`` 171-173 mm against
76-99 mm; ``semimem``, ``gasmed``, ``tfl``, ``piri``, ``glmin3``, ``bflh``,
``gaslat``), and their fibres no longer cover OpenSim's operating range at the
same poses (the rigid ``recfem`` never passes 1.06 ``L0``; OpenSim's spans
0.22-1.84). The elastic legs (``enable_elastic_muscles``) already use Rajagopal's
values. Rajagopal's fibre lengths are cadaver-based (Ward et al. 2009) and agree
with in-vivo ultrasound where it is available (soleus, gastrocnemius).

With ``enable_opensim_leg_architecture`` every native Rajagopal-sourced muscle gets:

* ``L0 = l_opt`` and ``LT = l_ts + l_opt (cos a0 - 1)``: the fibre is at its
  optimum at the musculotendon length where OpenSim's is (the v2 leg paths have
  OpenSim's lengths, median offset below 0.1 mm), rigid tendon;
* peak force ``F = s_g F_max cos a0``, with one ``s_g`` per side and strength
  group (:func:`~myosuite.core.fullbody_v2.strength_variants.strength_group`)
  chosen so that each group's summed peak force is the one the spec held. The
  force shares inside a group become Rajagopal's (volume over fibre length).
  Strength variants still apply, but their fit is no longer exact: the
  angle-torque curves change (with ``ref_male_rigid``, knee flexion at 90 deg
  about -32 %, knee extension at full extension about +27 %, most other
  pose-direction pairs within 10 %).

``lengthrange`` and the curve shapes are kept. The pass runs before scaling, so
body scales and strength factors act on its values as on the native ones. It has
no effect on muscles that the elastic pass converts afterwards.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SOURCE = "rajagopal2016"
"""OpenSim source whose architecture the pass restores."""

_GAIN_MUSCLE = int(mujoco.mjtGain.mjGAIN_MUSCLE)


def leg_targets(
    names: Sequence[str], forces: Sequence[float]
) -> dict[str, tuple[float, float, float]]:
    """Peak force, ``L0`` and ``LT`` of each named Rajagopal leg muscle.

    Args:
        names: Native muscle actuator names (others are ignored).
        forces: Their current peak forces [N]; each group's sum is kept.

    Returns:
        ``{name: (F [N], L0 [m], LT [m])}`` for the names with Rajagopal parameters.
    """
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_source_table,
    )
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_group,
    )

    rows = load_source_table(SOURCE)[1]
    current: dict[tuple[str, str], float] = defaultdict(float)
    source: dict[tuple[str, str], float] = defaultdict(float)
    keys: dict[str, tuple[str, str]] = {}
    for name, f in zip(names, forces, strict=True):
        row = rows.get(name)
        if row is None:
            continue
        key = (name[-2:], strength_group(name)[1])
        keys[name] = key
        current[key] += float(f)
        source[key] += row.f_max * np.cos(row.alpha_0)
    out = {}
    for name, key in keys.items():
        row = rows[name]
        cos = float(np.cos(row.alpha_0))
        force = row.f_max * cos * current[key] / source[key]
        out[name] = (float(force), row.l_opt, row.l_ts + row.l_opt * (cos - 1.0))
    return out


def group_force_sums(
    names: Sequence[str], forces: Sequence[float]
) -> Mapping[tuple[str, str], float]:
    """Summed peak force per ``(side suffix, strength group)`` of the Rajagopal leg muscles."""
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_source_table,
    )
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_group,
    )

    rows = load_source_table(SOURCE)[1]
    out: dict[tuple[str, str], float] = defaultdict(float)
    for name, f in zip(names, forces, strict=True):
        if name in rows:
            out[(name[-2:], strength_group(name)[1])] += float(f)
    return dict(out)


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Write Rajagopal's ``L0``, ``LT`` and force shares into the native leg muscles.

    Idempotent: each group's force sum and the length ranges are unchanged by it. On
    a spec whose gastrocnemii already run over the femoral condyles their slack
    offsets are added to ``LT``
    (:func:`~myosuite.core.fullbody_v2.knee_geometry.slack_offsets`).

    Args:
        spec: Uncompiled spec after the wrapping pass, before scaling.
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If the wrapping pass is off (the zero path offset was
            measured on its paths).
    """
    if not cfg.enable_v4_wraps:
        raise ValueError("enable_opensim_leg_architecture needs enable_v4_wraps=True")
    acts = [a for a in spec.actuators if int(a.gaintype) == _GAIN_MUSCLE]
    names = [a.name for a in acts]
    targets = leg_targets(names, [float(a.gainprm[2]) for a in acts])
    if not targets:
        return spec
    lr = {a.name: np.array(a.lengthrange, dtype=float) for a in acts}
    if any(lr[n][1] <= lr[n][0] for n in targets):
        model = spec.copy().compile()
        lr = {n: np.array(model.actuator(n).lengthrange, dtype=float) for n in targets}
    offsets = {}
    if cfg.fix_gastrocnemius_condyles:
        from myosuite.core.fullbody_v2 import knee_geometry  # noqa: PLC0415

        offsets = knee_geometry.slack_offsets(spec)
    for act in acts:
        if act.name not in targets:
            continue
        force, l0, lt = targets[act.name]
        lt += offsets.get(act.name, 0.0)
        lo, hi = lr[act.name]
        prm = [(lo - lt) / l0, (hi - lt) / l0, force]
        act.gainprm[:3] = prm
        act.biasprm[:3] = prm
        act.lengthrange = [float(lo), float(hi)]
    return spec


__all__ = ["SOURCE", "apply", "group_force_sums", "leg_targets"]
