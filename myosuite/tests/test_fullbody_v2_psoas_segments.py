"""Psoas major of the default body: two actuator sets in series, not in parallel.

The leg model's ``psoas_*`` runs from the pelvis to the femur and the lumbar model's
eleven ``Ps_*`` fascicles from the lumbar vertebrae to the sacrum, so the hip and the
lumbar joints each see one representation of the muscle. If a change routed the
fascicles to the femur while keeping ``psoas_*`` (or gave ``psoas_*`` a lumbar
origin), the hip or the spine would carry the muscle twice; this test catches that.
"""

from __future__ import annotations

import re
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

HIP = re.compile(r"^hip_(flexion|adduction|rotation)_[rl]$")
LUMBAR = re.compile(
    r"^((L\d_L\d|T12_L1)_(FE|LB|AR)|flex_extension|lat_bending|axial_rotation)$"
)


@cache
def _crossed() -> dict[str, set[str]]:
    """Joints each actuator's path spans (non-zero moment arm at the default pose)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    arms = tn.actuator_moment(model, model.qpos0)
    return {
        model.actuator(a).name: {
            model.joint(int(model.dof_jntid[d])).name
            for d in np.flatnonzero(np.abs(arms[a]) > 1e-6)
        }
        for a in range(model.nu)
    }


@pytest.mark.parametrize("side", ["r", "l"])
def test_psoas_segments_span_disjoint_joints(side: str) -> None:
    crossed = _crossed()
    lumped = crossed[f"psoas_{side}"]
    fascicles = [j for n, j in crossed.items() if re.match(rf"^Ps_.*_{side}$", n)]
    assert len(fascicles) == 11
    assert f"hip_flexion_{side}" in lumped
    assert not any(LUMBAR.match(j) for j in lumped), sorted(lumped)
    for joints in fascicles:
        assert "flex_extension" in joints
        assert not any(HIP.match(j) for j in joints), sorted(joints)
