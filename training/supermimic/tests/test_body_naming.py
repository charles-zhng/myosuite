# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Checkpoints written under the old body naming still name their body."""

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
    ("myofullbody_v2", "575ed7692495", "myofullbody_v2"),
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
naming (every config field hashed)."""


@pytest.mark.parametrize(("body", "old_hash", "old_model"), SURVEYED)
def test_old_checkpoint_ids_resolve_to_their_body(
    body: str, old_hash: str, old_model: str
) -> None:
    _, model, cfg = body_task(body)
    name = resolve_model(model, cfg)
    assert current_body_id(old_model) == name
    assert current_body_id(old_hash) == _config_hash(model_cfg(name).body_cfg)
