# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Van der Zee et al. 2022 marker fits on the midfoot body (``enable_midfoot``).

The midfoot pass splits the foot at the Chopart line: the metatarsals, and with them
the fifth-metatarsal markers' bony landmarks, move to ``forefoot_<side>``. At ``qpos0``
(midfoot angle 0) the forefoot lies where it did on the rigid foot, so every foot
landmark keeps its world position.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

pytestmark = pytest.mark.tier2

FOOT_LABELS = ("LCAL", "L5TH", "RCAL", "R5TH")


@functools.cache
def _bodies() -> tuple[mujoco.MjModel, mujoco.MjModel]:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )

    rigid = compiled_body(resolve_model("myofullbody_v2"))
    mid = compiled_body(
        resolve_model("myofullbody_v2", FullbodyV2SpecConfig(enable_midfoot=True))
    )
    return rigid, mid


def _world(m: mujoco.MjModel, body: str, offset: np.ndarray) -> np.ndarray:
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body(body).id
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ offset


def test_metatarsal_landmarks_move_to_the_forefoot() -> None:
    """The fifth-metatarsal marker and sole landmarks resolve on the split foot, on
    ``forefoot_<side>``, at the rigid foot's world position."""
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    rigid, mid = _bodies()
    off = {"rigid": vdz.anatomical_offsets(rigid, FOOT_LABELS),
           "mid": vdz.anatomical_offsets(mid, FOOT_LABELS)}  # fmt: skip
    bodies = {"rigid": vdz.marker_bodies(FOOT_LABELS, rigid),
              "mid": vdz.marker_bodies(FOOT_LABELS, mid)}  # fmt: skip
    for s, side in (("L", "l"), ("R", "r")):
        assert bodies["mid"][f"{s}5TH"] == f"forefoot_{side}"
        assert bodies["mid"][f"{s}CAL"] == bodies["rigid"][f"{s}CAL"] == f"calcn_{side}"
        for n in (f"{s}CAL", f"{s}5TH"):
            np.testing.assert_allclose(
                _world(mid, bodies["mid"][n], off["mid"][n]),
                _world(rigid, bodies["rigid"][n], off["rigid"][n]),
                atol=1e-9,
            )
        soles = {
            k: vdz.sole_landmarks(side, k_m)
            for k, k_m in (("rigid", rigid), ("mid", mid))
        }
        assert soles["mid"][f"{s}MT5_SOLE"].body == f"forefoot_{side}"
        for n, rule in soles["mid"].items():
            r_rule = soles["rigid"][n]
            np.testing.assert_allclose(
                _world(mid, rule.body, mik.mesh_landmark(mid, rule)),
                _world(rigid, r_rule.body, mik.mesh_landmark(rigid, r_rule)),
                atol=1e-9,
            )
