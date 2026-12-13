# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fixtures of the SuperMimic tests: synthetic clips on MyoSuite's full bodies (the KIT clips need AMASS)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

V2_BODIES = (
    "myofullbody_v2_native",
    "myofullbody_v2",
    "myofullbody_v2_calibrated",
    "myofullbody_v2_elastic",
    "myofullbody_v2_calibrated_elastic",
    "myofullbody_v2_native_calibrated",
    "myofullbody_v2_elastic_compliant",
    "myofullbody_v2_wide",
    "myofullbody_v2_wide_elastic",
    "myofullbody_v2_calf_elastic",
    "myofullbody_v2_elastic_toe",
    "myofullbody_v2_rigid",
)
"""The ``myofullbody_v2`` bodies (``supermimic.env.BODIES`` without ``myofullbody`` and ``DEFAULT_ALIASES``)."""
TRAINABLE_V2_BODIES = V2_BODIES
"""The ``myofullbody_v2`` bodies the method trains on (all of them)."""


def body_model(body: str) -> str:
    """The task model name of a body of ``supermimic.env.BODIES``."""
    from supermimic.env import body_task

    from myosuite.envs.myo.tasks.mimic.tracking.models import resolve_model

    _, model, cfg = body_task(body)
    return resolve_model(model, cfg)


@pytest.fixture(scope="session", name="body")
def body_fixture() -> Any:
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    return compiled_body("myofullbody")


@pytest.fixture(scope="session", name="body_clips")
def body_clips_fixture(tmp_path_factory: Any) -> Callable[[str], Path]:
    """``body -> folder``: three clips of 8, 7 and 6 s fitted to that body and a list of them; the last rises at
    1 m/s, so envs reset onto it fail."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    made: dict[str, Path] = {}

    def make(body: str) -> Path:
        if body not in made:
            model = body_model(body)
            m = compiled_body(model)
            d = tmp_path_factory.mktemp(f"clips_{body}")
            for i, (sec, speed, climb) in enumerate(
                ((8.0, 0.0, 0.0), (7.0, 0.5, 0.0), (6.0, 1.0, 1.0))
            ):
                write_synthetic_clip(
                    d / f"clip{i}.npz", m, sec, speed, 0.05, i, climb, model_name=model
                )
            (d / "clips.txt").write_text("clip0.npz\nclip1.npz\nclip2.npz\n")
            made[body] = d
        return made[body]

    return make


@pytest.fixture(scope="session", name="clips")
def clips_fixture(body_clips: Callable[[str], Path]) -> Path:
    """The synthetic clips of ``myofullbody``."""
    return body_clips("myofullbody")
