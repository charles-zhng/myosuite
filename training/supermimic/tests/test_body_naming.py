# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Checkpoints written under the old body namings still name their body."""

from __future__ import annotations

import pytest

from myosuite.envs.myo.tasks.mimic.tracking.models import (
    _config_hash,
    current_body_id,
    model_cfg,
    resolve_model,
)
from supermimic.env import body_task

SURVEYED = (
    ("myofullbody_v2_native", "6740ca3a7c19", "myofullbody_v2_native"),
    ("myofullbody_v2_calibrated", "15edafc66793", "myofullbody_v2@15edafc66793"),
    ("myofullbody_v2_elastic", "4686b90043d9", "myofullbody_v2@4686b90043d9"),
    (
        "myofullbody_v2_calibrated_elastic",
        "aeb05a361c29",
        "myofullbody_v2@aeb05a361c29",
    ),
    ("myofullbody_v2_native_calibrated", "63ed53149cd6", "myofullbody_v2@63ed53149cd6"),
    ("myofullbody_v2_elastic_compliant", "f8956adb4b03", "myofullbody_v2@f8956adb4b03"),
    ("myofullbody_v2_wide", "771f47cd270b", "myofullbody_v2@771f47cd270b"),
    ("myofullbody_v2_wide_elastic", "9260847b7dde", "myofullbody_v2@9260847b7dde"),
)
"""``(body, body_config_hash, model)`` of the task contracts of every trained checkpoint, written under the old
naming (every config field hashed), with the current body name. The old default (``575ed7692495``, model
``myofullbody_v2``) is checked by :func:`test_old_default_hash_resolves_to_the_rigid_body`."""

BEFORE_DEFAULT_SWITCH = (
    ("myofullbody_v2_calf_elastic", "31be8d893d1e", "myofullbody_v2@31be8d893d1e"),
    ("myofullbody_v2_elastic_toe", "273bdce1a62d", "myofullbody_v2@273bdce1a62d"),
    ("myofullbody_v2", "ce219ec110fc", "myofullbody_v2@ce219ec110fc"),
)
"""Bodies named relative to the rigid default (until 2026-12-13); ``ce219ec110fc`` was
``myofullbody_v2_calf_elastic_toe``, the default since."""


@pytest.mark.parametrize(
    ("body", "old_hash", "old_model"), SURVEYED + BEFORE_DEFAULT_SWITCH
)
def test_old_checkpoint_ids_resolve_to_their_body(
    body: str, old_hash: str, old_model: str
) -> None:
    _, model, cfg = body_task(body)
    name = resolve_model(model, cfg)
    assert current_body_id(old_model) == name
    assert current_body_id(old_hash) == _config_hash(model_cfg(name).body_cfg)


def test_old_default_hash_resolves_to_the_rigid_body() -> None:
    """The old default's hashes name the rigid body; its model and body name
    ``myofullbody_v2`` now name the new default, so they are left alone and the
    kinematic fingerprint keeps such a checkpoint off the new default."""
    _, model, cfg = body_task("myofullbody_v2_rigid")
    rigid = _config_hash(model_cfg(resolve_model(model, cfg)).body_cfg)
    assert current_body_id("575ed7692495") == rigid
    assert current_body_id("myofullbody_v2") == "myofullbody_v2"
    assert current_body_id("myofullbody_v2_calf_elastic_toe") == "myofullbody_v2"
