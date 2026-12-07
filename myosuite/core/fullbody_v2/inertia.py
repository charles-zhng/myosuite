# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P0.1: inertia of the shoulder phantom bodies.

MoBL-ARMS builds the scapulohumeral rhythm from massless intermediate frames
(``clavphant``, ``scapphant``, ``humphant``, ``humphant1``) that carry the
coupled ``unrotscap*``/``unrothum*`` joints and the thoracohumeral
``elv_angle``/``shoulder_elv``/``shoulder1_r2`` joints. In OpenSim they have
zero (or 1e-4 kg) mass and zero inertia. myo_sim gives each 1 g and
``diaginertia="1 1 1"`` kg m^2, which adds 1 kg m^2 per phantom to the
joint-space inertia of every rotational DoF above it (``elv_angle`` 2.01 vs
0.0125 kg m^2 without). This pass sets them to the arm model's
``boundinertia`` floor and leaves the mass alone.

The large inertia also hid a near-massless mode: ``elv_angle`` and
``shoulder1_r2`` share an axis, so their anti-phase motion moves only
``humphant1``. With the fix, explicit Euler without ``mjDSBL_EULERDAMP``
diverges at 2 ms; implicit damping (Euler with EULERDAMP, ``implicitfast``,
``discrete``) is stable.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

PHANTOM_BODIES: tuple[str, ...] = tuple(
    f"{name}_{side}"
    for side in ("r", "l")
    for name in ("clavphant", "scapphant", "humphant", "humphant1")
)
"""The phantom bodies of both arms in myo_sim's ``myofullbody``."""

DEFECT_INERTIA = 1.0
"""Principal inertia [kg m^2] myo_sim gives each phantom body."""

FIXED_INERTIA = 1e-4
"""Replacement principal inertia [kg m^2]: myoarm's ``boundinertia``."""


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set the phantom bodies' principal inertia to :data:`FIXED_INERTIA` in place.

    Idempotent: phantoms already at :data:`FIXED_INERTIA` are left as they are.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If a phantom body is missing, or has an inertia that is
            neither the known defect nor the fixed value (e.g. myo_sim changed
            it upstream, so this pass needs revisiting).
    """
    del cfg
    bodies = []
    for name in PHANTOM_BODIES:
        body = spec.body(name)
        if body is None:
            raise ValueError(f"Phantom body {name!r} not found in the spec")
        inertia = np.asarray(body.inertia, dtype=float)
        if not (
            body.explicitinertial
            and np.isnan(body.fullinertia[0])
            and (np.all(inertia == DEFECT_INERTIA) or np.all(inertia == FIXED_INERTIA))
        ):
            raise ValueError(
                f"Phantom body {name!r} has inertia {inertia.tolist()}, not the "
                f"known myo_sim defect {[DEFECT_INERTIA] * 3}; revisit this pass"
            )
        bodies.append(body)
    for body in bodies:
        body.inertia = [FIXED_INERTIA] * 3
    return spec
