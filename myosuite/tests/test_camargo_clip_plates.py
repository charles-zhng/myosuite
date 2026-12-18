# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Camargo treadmill clips on the default body against their own force plates in mid-stance.

In single support the ground reaction, and so its centre of pressure, follows from the
whole-body motion and mass distribution alone. Played as kinematics on the default
``myofullbody_v2`` body, each AB07 treadmill clip implies a centre of pressure and a
right ankle moment (:func:`~myosuite.biomechanics.clip_consistency.implied_cop_from_ankle`);
over 25-60 % of each plate stance, in single support, both must match the trial's belt
centre of pressure relative to the posed talus and the authors' inverse-dynamics ankle
moment (:func:`~myosuite.biomechanics.clip_consistency.midstance_plate_check`).

Bound: the offset may not exceed two between-subject SDs of the same measured
quantities in van der Zee et al. 2022 (9 subjects, 1.25 m/s preferred walking,
instrumented split-belt treadmill; belt centre of pressure from the raw C3D against the
malleolus-marker midpoint, Visual3D ankle moment;
:func:`~myosuite.integrations.vanderzee2022.midstance_spread`, computed from the data
at run time, ``plate_check_bounds`` of ``scripts/score_joint_kinetics.py``). A clip
further from its own plate than that places the body over the foot outside the range
that holds about 95 % of healthy adults.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.tier2

ROOT = Path(__file__).resolve().parents[2]
MEASURED = {
    "AB07_treadmill_speed120.npz": (2, 58, -0.01, -0.63),
    "AB07_treadmill_speed125.npz": (-7, 55, 0.06, -0.60),
    "AB07_treadmill_speed130.npz": (2, 53, 0.04, -0.56),
}
"""Clip and plate centre of pressure ahead of the ankle [mm], clip and ID ankle moment
[N m/kg], measured on the default body (fingerprint e451555c5ceb1ea9)."""
TRIALS = {
    "AB07_treadmill_speed120.npz": "treadmill_07_01_speed120",
    "AB07_treadmill_speed125.npz": "treadmill_08_01_speed125",
    "AB07_treadmill_speed130.npz": "treadmill_01_01_speed130",
}
DATA = (
    *(
        f"gait/camargo2021/AB07/treadmill/{t}/{f}"
        for t in TRIALS.values()
        for f in ("ik_data.csv", "fp_data.csv", "id_data.csv")
    ),
    "gait/camargo2021/AB07/osimxml",
    "clips/camargo2021",
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
    "gait/vanderzee2022/trial_look_up.xlsx",
)
DIAGNOSIS = (
    "the source IK pitches the pelvis and trunk 11-13 deg backward with the lumbar "
    "locked, so the whole-body centre of mass sits behind the plate's"
)


def _scorer() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_joint_kinetics", ROOT / "scripts" / "score_joint_kinetics.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _model() -> object:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )

    return compiled_body(resolve_model(V2_MODEL))


def _clip(name: str) -> Path:
    from myosuite.biomechanics.retarget import clip_fits  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        kinematic_fingerprint,
        model_cfg,
        resolve_model,
    )

    model = resolve_model(V2_MODEL)
    family, fp = model_cfg(model).clip_family, kinematic_fingerprint(model)
    found = [p for p in sorted(biomech_refs_path("clips/camargo2021").glob(f"*/{name}"))
             if clip_fits(p, family, fp)]  # fmt: skip
    if not found:
        pytest.skip(f"no {name} fitted to {model}")
    return found[0]


def _case(clip: str) -> object:
    c, p, ca, pa = MEASURED[clip]
    return pytest.param(
        clip,
        marks=pytest.mark.xfail(
            strict=True,
            reason=f"DEFECT: implied mid-stance CoP {c:+d} mm ahead of the ankle against the "
            f"plate's {p:+d} mm (offset {c - p:+d}, bound 23 mm); ankle moment {ca:+.2f} against "
            f"the ID's {pa:+.2f} N m/kg (bound 0.155); {DIAGNOSIS}",
        ),
    )


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("clip", [_case(c) for c in TRIALS])
def test_ab07_clip_midstance_matches_its_plates(clip: str) -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    got = _scorer().clip_plate_check(_model(), str(_clip(clip)), biomech_refs_root())
    print(clip, {k: v for k, v in got.items() if k != "curves"})
    assert got["n_stances"] >= 5
    assert abs(got["cop_offset_m"]) <= got["bounds"]["cop_m"], "centre of pressure"
    assert abs(got["ankle_offset_nm_kg"]) <= got["bounds"]["ankle_nm_kg"], "ankle"
