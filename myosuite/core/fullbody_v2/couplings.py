# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P0.4: stiffness of the joint-coupling equalities.

myo_sim couples the knee translations/rotations and the patella to
``knee_angle``, the clavicle/scapula/humerus phantom joints to ``shoulder_elv``
and ``elv_angle``, and the lumbar levels to the master lumbar joints with
polynomial joint equalities. They carry ``solimp="0.9999 0.9999 ..."`` (as hard
as MuJoCo allows) but MuJoCo's default ``solref="0.02 1"``: the residual is
corrected with a 20 ms time constant. The dependent joints move light bodies
(patella, the 1e-4 kg m^2 shoulder phantoms) on which muscles pull hard, so
that slow correction leaves residuals of millimetres and up to 0.02 rad under
``discrete`` (0.2 rad under ``euler``/``implicitfast``, whose constraint solve
sees the bare phantom inertia). The residual does not depend on solver
iterations, tolerance or the dependent joints' limits, and scales with the time
constant (Job 1 sweep), so this pass sets ``solref`` of every joint equality to
``(coupling_timeconst, 1)``.

Under ``discrete`` equality rows are implicit and stable for any time constant.
Under ``euler``/``implicitfast`` MuJoCo's ``refsafe`` clamps it to two
timesteps, so a value below ``2 * sim_dt`` has no further effect there.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

BASE_SOLREF = (0.02, 1.0)
"""``solref`` of every joint equality in myo_sim's ``myofullbody`` (MuJoCo's default)."""

DAMPRATIO = 1.0
"""Damping ratio of the coupling equalities (myo_sim's, kept)."""

_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)


def joint_equalities(spec: mujoco.MjSpec) -> list[mujoco.MjsEquality]:
    """Every joint equality of *spec* (couplings and locks)."""
    return [e for e in spec.equalities if int(e.type) == _EQ_JOINT]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set ``solref`` of every joint equality to ``(cfg.coupling_timeconst, 1)`` in place.

    Idempotent: equalities already at the target are left as they are. Only
    ``solref`` of joint equalities is touched (not ``solimp``, other equality
    types, or the dependent joints).

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config; reads ``coupling_timeconst``.

    Returns:
        *spec*.

    Raises:
        ValueError: If the spec has no joint equality, or one whose ``solref``
            is neither myo_sim's nor the target (myo_sim changed it upstream,
            so this pass needs revisiting).
    """
    target = (float(cfg.coupling_timeconst), DAMPRATIO)
    equalities = joint_equalities(spec)
    if not equalities:
        raise ValueError("The spec has no joint equality to stiffen")
    for eq in equalities:
        solref = tuple(float(x) for x in eq.solref)
        if not (np.allclose(solref, BASE_SOLREF) or np.allclose(solref, target)):
            raise ValueError(
                f"Joint equality {eq.name or eq.name1!r} has solref {list(solref)}, "
                f"not myo_sim's {list(BASE_SOLREF)}; revisit this pass"
            )
    for eq in equalities:
        eq.solref = list(target)
    return spec
