# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The default ``myofullbody_v2`` is the calf-elastic body with the forefoot fixes.

That body has elastic leg muscles, the ``ref_male_calf_elastic`` strength variant,
the measured toe dorsiflexion limit and the windlass pulley (SuperMimic's
``myofullbody_v2_calf_elastic_toe``).
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.strength_variants import strength_variant
from myosuite.physics import elastic_muscle as em
from myosuite.physics.elastic_muscle import compile_spec
from myosuite.tests.support.model_compare import assert_same_model

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2


def _calf_elastic_toe() -> FullbodyV2SpecConfig:
    return dataclasses.replace(
        strength_variant("ref_male_calf_elastic"),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )


def test_default_config_builds_the_calf_elastic_toe_body() -> None:
    default = compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    assert_same_model(
        default, compile_spec(build_fullbody_v2_spec(_calf_elastic_toe()))
    )


OPTIONS = {
    "fingers": {"enable_fingers": True},
    "midfoot": {"enable_midfoot": True},
    "neck": {"enable_neck": True},
    "flexible_spine": {"enable_flexible_spine": True},
    "load_sensors": {"enable_jrf_sensors": True},
    "flex_pads": {"variant": "v2_flex", "enable_flex_pads": True},
}


@pytest.mark.parametrize("option", list(OPTIONS))
def test_options_compose_with_the_default(option: str) -> None:
    """Each optional part builds on the default and keeps its elastic, calibrated
    legs; 0.2 s from the default pose under the CPU callbacks stays finite."""
    base = compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    model = compile_spec(
        build_fullbody_v2_spec(FullbodyV2SpecConfig(**OPTIONS[option]))
    )
    fields = ("nbody", "njnt", "nsensor", "nflex", "nu", "neq", "jnt_stiffness")
    assert any(not np.array_equal(getattr(model, k), getattr(base, k)) for k in fields)
    soleus, soleus0 = model.actuator("soleus_r").id, base.actuator("soleus_r").id
    assert em.elastic_actuator_mask(model)[soleus]
    np.testing.assert_array_equal(
        model.actuator_gainprm[soleus], base.actuator_gainprm[soleus0]
    )
    with em.install_cpu_callbacks():
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        em.initialize_fiber_lengths(model, data)
        data.ctrl[:] = 0.2
        for _ in range(100):
            mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.act).all()


OPT_IN = {
    "knee_capsule": {"enable_knee_capsule": True},
    "hip_capsule": {"enable_hip_capsule": True},
    "forefoot_contacts": {"fix_forefoot_contacts": True},
    "toe_flexor_strength": {"fix_toe_flexor_strength": True},
    "all": {
        "enable_knee_capsule": True,
        "enable_hip_capsule": True,
        "fix_forefoot_contacts": True,
        "fix_toe_flexor_strength": True,
        "enable_midfoot": True,
    },
    "toe_flexors_strength_scale": {
        "fix_toe_flexor_strength": True,
        "strength_scale": 0.8,
    },
}
"""The opt-in parts of 2026-12-13, alone, together and under a subject strength scale."""


@pytest.mark.parametrize("body", ["default", "rigid"])
@pytest.mark.parametrize("option", list(OPT_IN))
def test_opt_in_parts_compose_with_the_default_and_rigid(
    body: str, option: str
) -> None:
    """Each builds on both bodies and adds only its own part: two capsule tendons, two
    metatarsal-head geoms, long toe flexors at their cross-section share of the
    triceps (after the calibration and any strength scale). The soleus keeps the
    body's tendon model and strength, and 0.2 s under the CPU callbacks stays finite."""
    from myosuite.core.fullbody_v2.toe_flexors import (  # noqa: PLC0415
        PCSA_RATIO_TO_TRICEPS,
        TRICEPS,
        peak_forces,
    )

    make = FullbodyV2SpecConfig.rigid if body == "rigid" else FullbodyV2SpecConfig
    fields = OPT_IN[option]
    plain = {k: v for k, v in fields.items() if k == "enable_midfoot"}
    base = compile_spec(build_fullbody_v2_spec(make(**plain)))
    model = compile_spec(build_fullbody_v2_spec(make(**fields)))
    capsules = int(fields.get("enable_knee_capsule", False)) + int(
        fields.get("enable_hip_capsule", False)
    )
    assert model.ntendon == base.ntendon + 2 * capsules
    assert model.ngeom == base.ngeom + 2 * int(
        fields.get("fix_forefoot_contacts", False)
    )
    assert (model.nu, model.nq) == (base.nu, base.nq)
    soleus = model.actuator("soleus_r").id
    assert em.elastic_actuator_mask(model)[soleus] == (body == "default")
    force, force0 = peak_forces(model), peak_forces(base)
    scale = fields.get("strength_scale", 1.0)
    assert force[soleus] == pytest.approx(scale * force0[soleus], rel=1e-12)
    for side in ("r", "l"):
        triceps = sum(force[model.actuator(f"{t}_{side}").id] for t in TRICEPS)
        for muscle, ratio in PCSA_RATIO_TO_TRICEPS.items():
            i = model.actuator(f"{muscle}_{side}").id
            want = ratio * triceps if "fix_toe_flexor_strength" in fields else force0[i]
            assert force[i] == pytest.approx(want, rel=1e-9), (muscle, side)
    with em.install_cpu_callbacks():
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        em.initialize_fiber_lengths(model, data)
        data.ctrl[:] = 0.2
        for _ in range(100):
            mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.act).all()
