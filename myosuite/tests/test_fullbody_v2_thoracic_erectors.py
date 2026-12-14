"""Erector spinae moment arms about the thoracic levels against CT and MRI.

Gating references are in :mod:`myosuite.biomechanics.trunk_muscle_refs`
(``_thoracic_es_refs``): the erector centroid distance behind the thoracic
vertebral bodies of Anderson et al. 2012 (QCT, 100 adults). The model arm of the
group is the peak-force-weighted extension arm of its fascicles (``IL_*``,
``LTp*``) that cross the level, at ``qpos0``. Every body is built from explicit
options: the uncalibrated elastic body and the default (calibrated) body.
"""

from __future__ import annotations

from functools import cache

import mujoco
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("elastic", "default")
GATED = ("T7_T8", "T8_T9", "T9_T10", "T10_T11")
ERECTOR = r"^(IL_|LTp).*_r$"

SOURCE_ARMS = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="g88: with enable_thoracic_spine the erector extension arm about T7/T8, "
    "T8/T9, T9/T10 and T10/T11 is 2.40, 2.54, 2.62 and 2.64 cm (2.41, 2.57, 2.70, "
    "2.96 with fix_trunk_muscle_paths) against Anderson 2012's 4.69 +/- 0.35, 4.89 +/- "
    "0.35, 5.09 +/- 0.37 and 5.23 +/- 0.44 cm: Christophy's paths are chords across "
    "the kyphosis",
)


def _config(body: str, erector: bool, trunk: bool = False, **extra: object):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    opts = {
        "fix_lumbar_range": True,
        "enable_thoracic_spine": True,
        "enable_jrf_sensors": True,
        "fix_trunk_muscle_paths": trunk,
        **extra,
    }
    if erector:
        opts["fix_thoracic_erector_paths"] = True
    if body == "elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True, **opts)
    if body == "default":
        return FullbodyV2SpecConfig(**opts)
    raise ValueError(body)


@cache
def _model(body: str, erector: bool, trunk: bool = False) -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body, erector, trunk)).copy().compile()


def _group_cm(body: str, erector: bool, trunk: bool, level: str) -> float:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    m = _model(body, erector, trunk)
    a = tr.thoracic_level_moment_arms(m)[level]
    return 100.0 * tr.group_arm(m, a["FE"], ERECTOR, tr.crossing_mask(a))


def _cases() -> list:
    out = []
    for trunk in (False, True):
        for level in GATED:
            out.append(
                pytest.param(
                    False, trunk, level, marks=SOURCE_ARMS, id=f"off-{trunk}-{level}"
                )
            )
    return out


@pytest.mark.parametrize(("erector", "trunk", "level"), _cases())
def test_erector_arm_at_thoracic_level_within_ct(
    erector: bool, trunk: bool, level: str
) -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    cm = _group_cm("elastic", erector, trunk, level)
    for ref in tr.gating(tr.THORACIC_ES_FE_CM[level]):
        assert abs(cm - ref.mean) <= ref.sd, (level, round(cm, 2), round(ref.mean, 2))
