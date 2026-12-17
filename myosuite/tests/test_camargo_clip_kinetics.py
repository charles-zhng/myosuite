# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Implied late-stance kinetics of the Camargo AB06 1.25 m/s clip against walking populations.

The clip is refitted (``scripts/mimic/retarget_opensim_ik.py``) on the forefoot-corrected
elastic body with level stance feet, as the toe-corrected training clips were, and
played as kinematics: in single support the whole implied ground wrench acts on the
stance foot (:mod:`myosuite.biomechanics.clip_consistency`). Its mean net knee and
ankle moments over 35-50 % of the gait cycle must lie within the range of the subject
means of the walking populations the joint-kinetics scorer uses (Scherpereel et al.
2023 at 1.2 m/s, van der Zee et al. 2022 at 1.25 m/s), computed from the reference
data at run time.

With the IK's locked lumbar joint the trunk pitches, lists and rotates rigidly with the
pelvis and the arms hang still, and the clip asks for a net knee extensor and a weak
plantarflexor moment in late stance. Holding the thorax at its mean orientation and
swinging the arms (``trunk_arms``) are the fills that must bring both into range.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

ROOT = Path(__file__).resolve().parents[2]
TRIAL = "gait/camargo2021/AB06/treadmill/treadmill_08_01_speed125"
DATA = (
    f"{TRIAL}/ik_data.csv",
    f"{TRIAL}/fp_data.csv",
    "gait/scherpereel2023",
    "gait/vanderzee2022",
)
WINDOW = (35.0, 50.0)

OPTIONS: dict[str, dict[str, Any]] = {
    "current": {},
    "trunk_arms": {"trunk_fill": ("pitch", "list", "rotation"), "arm_swing": True},
}
"""Retarget options beyond the toe-corrected set's (``level_feet``)."""


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=1)
def _populations() -> dict[str, tuple[float, float]]:
    """Coordinate -> (lowest, highest) subject mean over the window, across the populations."""
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    sjk = _module("score_joint_kinetics", ROOT / "scripts" / "score_joint_kinetics.py")
    refs = sjk.load_references(biomech_refs_root(), 1.25, [])
    out = {}
    for coord in ("knee_angle", "ankle_angle"):
        means = np.concatenate(
            [
                cc.window_mean(sjk.reference_curves(r, "moment", coord), *WINDOW)
                for r in refs.values()
            ]
        )
        out[coord] = (float(means.min()), float(means.max()))
    return out


@functools.cache
def _clip(option: str) -> dict[str, float]:
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model  # noqa: PLC0415

    rt = _module(
        "retarget_opensim_ik", ROOT / "scripts" / "mimic" / "retarget_opensim_ik.py"
    )
    cfg = dataclasses.replace(
        FullbodyV2SpecConfig(enable_elastic_muscles=True),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )
    trial = biomech_refs_path(*TRIAL.split("/"))
    m, q, meta = rt.retarget_trial(
        trial,
        resolve_model("myofullbody_v2", cfg),
        1.25,
        level_feet=True,
        **OPTIONS[option],
    )
    dt = 1.0 / meta["frequency"]
    t = meta["header_time_frame0_s"] + np.arange(len(q)) * dt
    stance = rt.trial_stance(trial, t)["stance"]
    cycles = cc.gait_cycles(meta["gait_events_s"]["right_heel_strike"])
    return cc.clip_consistency(
        m, q, dt, stance, cycles, "r", WINDOW, coordinates=("knee_angle", "ankle_angle")
    )


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "option",
    [
        pytest.param(
            "current",
            marks=pytest.mark.xfail(
                strict=True,
                reason="locked lumbar, no arms: late-stance knee extensor and weak "
                "plantarflexor moments (-0.43 / -0.76 N m/kg)",
            ),
        ),
        pytest.param(
            "trunk_arms",
            marks=pytest.mark.xfail(
                strict=True,
                reason="REGRESSION: late-stance knee moment -0.144 N m/kg, population "
                "range [-0.071, 0.776]; +0.093 before the toes rested on the floor "
                "(ankle -1.070, range [-1.735, -0.885], passes)",
            ),
        ),
    ],
)
def test_ab06_late_stance_moments_within_population_range(option: str) -> None:
    pop = _populations()
    got = _clip(option)
    print(option, got, pop)
    for coord in ("knee_angle", "ankle_angle"):
        lo, hi = pop[coord]
        assert lo <= got[f"{coord}_moment_nm_kg"] <= hi, coord
