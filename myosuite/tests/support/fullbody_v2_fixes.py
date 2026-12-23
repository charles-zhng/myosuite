"""The anatomy fixes the default ``myofullbody_v2`` body turned on from 2026-12-14 to 2026-12-22."""

from __future__ import annotations

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig

ANATOMY_FIXES: tuple[str, ...] = (
    "enable_knee_capsule",
    "enable_hip_capsule",
    "enable_deep_hip_rotators",
    "fix_forefoot_contacts",
    "enable_foot_intrinsics",
    "fix_gastrocnemius_condyles",
    "fix_lumbar_range",
    "enable_thoracic_spine",
    "enable_leg_inertia",
    "enable_arm_inertia",
    "fix_wrist_range",
    "fix_wrist_wraps",
    "fix_trunk_muscle_paths",
    "fix_thoracic_erector_paths",
    "fix_clavicle_length",
    "fix_trunk_mass",
    "fix_spine_passive",
    "enable_thoracic_extensors",
    "fix_toe_axis",
    "fix_shoulder_fibre_lengths",
    "enable_midfoot",
    "enable_heel_pad",
    "fix_hip_extensor_passive",
    "fix_trunk_com",
)
"""Config fields on in the default (since 2026-12-14; the last nine since 2026-12-16 and
2026-12-22) and off in :meth:`FullbodyV2SpecConfig.rigid`."""


OLD_CALIBRATION = "ref_male_calf_elastic"
"""The default's strength calibration before 2026-12-14, fitted on the body without
the anatomy fixes."""


def without_fixes(**overrides: object) -> FullbodyV2SpecConfig:
    """The default body before 2026-12-14: every anatomy fix off and the
    ``ref_male_calf_elastic`` calibration (the calf-elastic toe body).

    Args:
        **overrides: Fields to set on top, e.g. a single fix under test.

    Returns:
        The config.
    """
    fields = {
        **dict.fromkeys(ANATOMY_FIXES, False),
        "strength_calibration": OLD_CALIBRATION,
        **overrides,
    }
    return FullbodyV2SpecConfig(**fields)
