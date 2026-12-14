"""Glenohumeral moment arms of the v2 bodies against pooled cadaver and in vivo studies.

The cadaver studies fix the scapula and move the humerus, so the model is probed
the same way (:func:`~myosuite.biomechanics.upper_limb_refs.glenohumeral_moment_arms`),
not along the coupled ``shoulder_elv`` coordinate, whose moment arms also carry the
shoulder-blade rotation. References: Hik & Ackland 2019's pooled peaks
(:data:`~myosuite.biomechanics.upper_limb_refs.GH_PEAK_ARMS`); each pools at least
two independent studies, so each is gating. Known failures are strict xfails with
the measured and reference numbers.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("v2_elastic", "calf_elastic_toe")

GH_PEAK_FAILS = {
    "coronal/DELT1": (
        "anterior deltoid coronal abduction peak 2.1 mm against 36.2 +/- 16.0 (Hik 2019, "
        "4 studies): its scapular via point DELT1-P3 lies 4 mm from the abduction axis"
    ),
    "flexion/DELT1": (
        "anterior deltoid flexion peak 53.2 mm against 35.5 +/- 5.7 (Hik 2019, 3 studies): "
        "DELT1-P3 sits 53 mm anterior of the joint centre"
    ),
    "coronal/LAT": (
        "latissimus dorsi coronal adduction peak 27.2 mm against 37.3 +/- 2.4 "
        "(Hik 2019, 2 studies)"
    ),
    "coronal/TMAJ": (
        "teres major coronal adduction peak 40.1 mm against 47.6 +/- 2.1 "
        "(Hik 2019, 2 studies)"
    ),
}
"""Peaks outside 2 SD of the pooled studies on both bodies (g81)."""


def _config(body: str):  # noqa: ANN202
    import dataclasses  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    elastic = FullbodyV2SpecConfig(enable_elastic_muscles=True)
    if body == "v2_elastic":
        return elastic
    return dataclasses.replace(
        strength_variant("ref_male_calf_elastic", elastic),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body)).compile()


def _peak_cases() -> list:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    cases = []
    for body in BODIES:
        for key in ul.GH_PEAK_ARMS:
            why = GH_PEAK_FAILS.get(key)
            marks = pytest.mark.xfail(strict=True, reason=f"g81: {why}") if why else ()
            cases.append(pytest.param(body, key, marks=marks, id=f"{body}-{key}"))
    return cases


def test_peak_references_pool_independent_studies() -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    for key, ref in ul.GH_PEAK_ARMS.items():
        assert ref.n >= 2, key
        assert ref.ref.sd > 0, key
        assert ref.plane in (*ul.GH_PLANE_DEG, "rotation"), key


@pytest.mark.parametrize(("body", "key"), _peak_cases())
def test_glenohumeral_peak_within_pooled_studies(body: str, key: str) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    ref = ul.GH_PEAK_ARMS[key].ref
    value = ul.glenohumeral_peak(_model(body), key)
    lo, hi = ref.band()
    assert lo <= value <= hi, (
        f"{key}: {value:.1f} mm, reference {ref.mean} +/- {ref.sd:.1f}"
    )


def test_glenohumeral_arms_left_mirror_right() -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    model = _model("v2_elastic")
    for key in ul.GH_PEAK_ARMS:
        right = ul.glenohumeral_peak(model, key)
        assert ul.glenohumeral_peak(model, key, side="l") == pytest.approx(
            right, abs=0.05
        ), key


def test_glenohumeral_probe_holds_the_scapula() -> None:
    """The cadaver probe moves only the humerus: the scapula pose stays at rest."""
    import math  # noqa: PLC0415

    import mujoco  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    model = _model("v2_elastic")
    data = mujoco.MjData(model)
    q = model.qpos0.copy()
    project_joint_couplings(JointCouplings.from_model(model), q)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    rest = data.xmat[model.body("scapula_r").id].copy()
    arms = ul.glenohumeral_moment_arms(model, ("DELT2",), "coronal", [0.0, 90.0])
    q[model.joint("shoulder_elv_r").qposadr[0]] = math.radians(90.0)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.xmat[model.body("scapula_r").id], rest, atol=1e-12)
    assert arms.shape == (2, 1)
