# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The default ``myofullbody_v2`` is the calf-elastic toe body's geometry with the
verified anatomy fixes and the measured-PCSA strength.

The calf-elastic toe body has elastic leg muscles, the ``ref_male_calf_elastic``
strength variant, the measured toe dorsiflexion limit and the windlass pulley (the
body SuperMimic trained as ``myofullbody_v2_calf_elastic_toe`` before 2026-12-13);
since 2026-12-14 the default adds the anatomy fixes (``ANATOMY_FIXES``; the midfoot
joint, heel pad, hip extensors' passive curve and trunk slices' centres of mass since
2026-12-22) and is calibrated with ``ref_male_pcsa``. ``ref_male_calf_elastic`` stays selectable on it.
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
from myosuite.tests.support.fullbody_v2_fixes import ANATOMY_FIXES
from myosuite.tests.support.model_compare import assert_same_model

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2


FIXES_OFF = dict.fromkeys(ANATOMY_FIXES, False)
SINCE_FIT = (
    "enable_midfoot",
    "enable_heel_pad",
    "fix_hip_extensor_passive",
    "fix_trunk_com",
)
"""Fixes on by default since 2026-12-22, after ``ref_male_pcsa`` was fitted. None changes a
peak force, a fibre length or a moment arm at the hip, knee, ankle, toes or trunk."""


def _calf_elastic_toe() -> FullbodyV2SpecConfig:
    return dataclasses.replace(
        strength_variant("ref_male_calf_elastic"),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )


def test_default_config_is_rigid_with_the_calibrated_elastic_legs_and_all_fixes() -> (
    None
):
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    default = FullbodyV2SpecConfig()
    assert default == FullbodyV2SpecConfig.rigid(
        enable_elastic_muscles=True,
        strength_calibration="ref_male_pcsa",
        fix_toe_range=True,
        fix_windlass_pulley=True,
        **dict.fromkeys(ANATOMY_FIXES, True),
    )
    assert not any(getattr(FullbodyV2SpecConfig.rigid(), f) for f in ANATOMY_FIXES)
    assert not default.fix_hip_capsule
    # the geometry ref_male_pcsa was fitted on, before the fixes of 2026-12-22
    fitted = dataclasses.replace(default, **dict.fromkeys(SINCE_FIT, False))
    assert fitted == ca.new_geometry_config("ref_male_pcsa")


def test_default_without_the_fixes_builds_the_calf_elastic_toe_body() -> None:
    cfg = FullbodyV2SpecConfig(
        **FIXES_OFF, strength_calibration="ref_male_calf_elastic"
    )
    default = compile_spec(build_fullbody_v2_spec(cfg))
    assert_same_model(
        default, compile_spec(build_fullbody_v2_spec(_calf_elastic_toe()))
    )


def test_calf_calibration_stays_selectable_on_the_default_geometry() -> None:
    """``ref_male_calf_elastic`` builds on the default geometry and only peak forces
    differ from the default's."""
    calf = compile_spec(
        build_fullbody_v2_spec(
            FullbodyV2SpecConfig(strength_calibration="ref_male_calf_elastic")
        )
    )
    pcsa = compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    assert (calf.nu, calf.nq, calf.ntendon) == (pcsa.nu, pcsa.nq, pcsa.ntendon)
    np.testing.assert_array_equal(calf.jnt_range, pcsa.jnt_range)
    np.testing.assert_array_equal(calf.body_mass, pcsa.body_mass)
    assert not np.array_equal(calf.actuator_gainprm, pcsa.actuator_gainprm)


OPTIONS = {
    "fingers": {"enable_fingers": True},
    "rigid_foot": {"enable_midfoot": False},
    "neck": {"enable_neck": True},
    "flexible_spine": {
        "enable_flexible_spine": True,
        "fix_lumbar_range": False,
        "enable_thoracic_spine": False,
        "fix_thoracic_erector_paths": False,
        "fix_trunk_mass": False,
        "fix_trunk_com": False,
        "enable_thoracic_extensors": False,
    },
    "load_sensors": {"enable_jrf_sensors": True},
    "flex_pads": {
        "variant": "v2_flex",
        "enable_flex_pads": True,
        "enable_heel_pad": False,
    },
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
    "wrist_range": {"fix_wrist_range": True},
    "arm_inertia": {"enable_arm_inertia": True},
    "all": {
        "enable_knee_capsule": True,
        "enable_hip_capsule": True,
        "fix_forefoot_contacts": True,
        "fix_toe_flexor_strength": True,
        "fix_wrist_range": True,
        "enable_arm_inertia": True,
        "enable_midfoot": True,
    },
    "toe_flexors_strength_scale": {
        "fix_toe_flexor_strength": True,
        "strength_scale": 0.8,
    },
}
"""Parts of 2026-12-13, alone, together and under a subject strength scale; all but the
toe-flexor strength are on by default since 2026-12-14."""


@pytest.mark.parametrize("body", ["default", "rigid"])
@pytest.mark.parametrize("option", list(OPT_IN))
def test_parts_compose_with_the_default_and_rigid(body: str, option: str) -> None:
    """Each part, turned on from off on both bodies, adds only itself: two capsule tendons, two
    metatarsal-head geoms, long toe flexors at their cross-section share of the
    triceps (after the calibration and any strength scale), the wrist deviation
    and flexion ranges with the proximal carpal rows and ECU floors, de Leva's
    upper-arm centre of mass at unchanged arm masses. The soleus
    keeps the body's tendon model and strength, and 0.2 s under the CPU callbacks
    stays finite."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415
    from myosuite.core.fullbody_v2.toe_flexors import (  # noqa: PLC0415
        PCSA_RATIO_TO_TRICEPS,
        TRICEPS,
        peak_forces,
    )
    from myosuite.core.fullbody_v2.wrist_range import (  # noqa: PLC0415
        DEVIATION_RANGE_DEG,
        FLEXION_JOINTS,
        FLEXION_RANGE_DEG,
        JOINTS,
    )

    make = FullbodyV2SpecConfig.rigid if body == "rigid" else FullbodyV2SpecConfig
    fields = OPT_IN[option]
    plain = {k: k == "enable_midfoot" for k in fields if k in ANATOMY_FIXES}
    base_cfg = make(**plain)
    base = compile_spec(build_fullbody_v2_spec(base_cfg))
    model = compile_spec(build_fullbody_v2_spec(make(**fields)))
    capsules = int(fields.get("enable_knee_capsule", False)) + int(
        fields.get("enable_hip_capsule", False)
    )
    assert model.ntendon == base.ntendon + 2 * capsules
    # fix_wrist_range runs the wrist wraps (carpal rows, ECU floors) unless already on
    rows = 2 * int(
        fields.get("fix_wrist_range", False) and not base_cfg.fix_wrist_wraps
    )
    assert model.ngeom == base.ngeom + rows + 2 * int(
        fields.get("fix_forefoot_contacts", False)
    )
    assert (model.nu, model.nq) == (base.nu, base.nq + rows)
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
    wrist = (*JOINTS, *FLEXION_JOINTS)
    for j in range(base.njnt):
        name = base.joint(j).name
        if name not in wrist:
            np.testing.assert_array_equal(
                model.jnt_range[model.joint(name).id], base.jnt_range[j]
            )
    for names, deg in (
        (JOINTS, DEVIATION_RANGE_DEG),
        (FLEXION_JOINTS, FLEXION_RANGE_DEG),
    ):
        ids = [model.joint(n).id for n in names]
        want_range = (
            np.radians(deg)
            if fields.get("fix_wrist_range")
            else base.jnt_range[[base.joint(n).id for n in names]]
        )
        np.testing.assert_allclose(
            model.jnt_range[ids], np.broadcast_to(want_range, (2, 2)), atol=1e-12
        )
    arm = [f"{b}_{s}" for b in ("humerus", "ulna", "radius") for s in "rl"]
    np.testing.assert_allclose(
        [model.body(b).mass[0] for b in arm],
        [base.body(b).mass[0] for b in arm],
        rtol=1e-12,
    )
    com = ul.segment_inertia(model)["upper_arm"]["com_pct"]
    if fields.get("enable_arm_inertia"):
        assert com == pytest.approx(ul.DE_LEVA_COM_PCT["upper_arm"], abs=0.1)
    else:
        assert com == pytest.approx(ul.segment_inertia(base)["upper_arm"]["com_pct"])
    with em.install_cpu_callbacks():
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        em.initialize_fiber_lengths(model, data)
        data.ctrl[:] = 0.2
        for _ in range(100):
            mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.act).all()


NEW_MUSCLES = {"enable_deep_hip_rotators": True, "enable_foot_intrinsics": True}
"""The anatomy fixes that add muscles (on by default)."""
CALF = {"strength_calibration": "ref_male_calf_elastic"}


def test_calibration_finds_new_muscles_by_name() -> None:
    """With the new muscles a group calibration (``ref_male_calf_elastic``) stays per
    muscle name: every other actuator keeps the parameters without them, and each new
    muscle's peak force is
    its uncalibrated force times its own group's multiplier (deep hip rotators that of
    piriformis's group, foot intrinsics the leg region scale), never a neighbour's."""
    from myosuite.core.fullbody_v2 import deep_hip_rotators as dhr  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import foot_intrinsics as fi  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        calibration_record,
        group_multipliers,
    )
    from myosuite.core.fullbody_v2.toe_flexors import peak_forces  # noqa: PLC0415

    cfg = FullbodyV2SpecConfig(**NEW_MUSCLES, **CALF)
    model = compile_spec(build_fullbody_v2_spec(cfg))
    without = dict.fromkeys(NEW_MUSCLES, False)
    base = compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig(**without, **CALF)))
    raw = compile_spec(
        build_fullbody_v2_spec(FullbodyV2SpecConfig(strength_calibration=None))
    )
    names = [base.actuator(i).name for i in range(base.nu)]
    ids = [model.actuator(n).id for n in names]
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm"):
        np.testing.assert_array_equal(
            getattr(model, field)[ids], getattr(base, field), err_msg=field
        )
    new = [
        *(dhr.muscle_name(m, s) for m in dhr.MUSCLES for s in dhr.SIDES),
        *(fi.muscle_name(m, s) for m in fi.ARCHITECTURE for s in fi.SIDES),
    ]
    added = {model.actuator(i).name for i in range(model.nu)} - set(names)
    assert added == set(new)
    record = calibration_record(cfg)
    want, fallback = group_multipliers(record, new)
    n_hip = len(dhr.MUSCLES) * len(dhr.SIDES)
    assert fallback == new[n_hip:]
    np.testing.assert_allclose(
        want[:n_hip], record["group_multipliers"][dhr.STRENGTH_GROUP], rtol=0
    )
    np.testing.assert_allclose(want[n_hip:], record["region_scales"]["leg"], rtol=0)
    force, force0 = peak_forces(model), peak_forces(raw)
    got = [force[model.actuator(n).id] / force0[raw.actuator(n).id] for n in new]
    np.testing.assert_allclose(got, want, rtol=1e-9)
