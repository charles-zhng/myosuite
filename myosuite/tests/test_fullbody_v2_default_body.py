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

import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.strength_variants import strength_variant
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
