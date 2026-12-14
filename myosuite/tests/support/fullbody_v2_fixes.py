"""The anatomy fixes the default ``myofullbody_v2`` body turned on on 2026-12-14."""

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
)
"""Config fields on in the default and off in :meth:`FullbodyV2SpecConfig.rigid`."""


def without_fixes(**overrides: object) -> FullbodyV2SpecConfig:
    """The default body with every anatomy fix off (the calf-elastic toe body).

    Args:
        **overrides: Fields to set on top, e.g. a single fix under test.

    Returns:
        The config.
    """
    return FullbodyV2SpecConfig(**{**dict.fromkeys(ANATOMY_FIXES, False), **overrides})
