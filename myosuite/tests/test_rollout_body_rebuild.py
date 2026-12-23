# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A rollout's body rebuilt from its ``body_json`` has the muscles it was recorded with.

Rollouts recorded before ``strength_calibration`` existed store the calibration as
explicit ``strength_factors`` and no ``strength_calibration`` field. Rebuilt with today's
default (``ref_male_pcsa``) a second calibration is applied on top, and every quantity
recomputed from the rebuilt muscles (e.g. the metabolic cost from muscle-tendon lengths)
differs from the recording. ``score_joint_kinetics.model_for`` must refuse such a body
instead of returning it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.strength_variants import strength_variant
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    compiled_body,
    resolve_model,
)
from myosuite.terms.metabolic_effort import MetabolicIndex

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _sjk() -> ModuleType:
    name = "score_joint_kinetics"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rollout(cfg: FullbodyV2SpecConfig, drop: tuple[str, ...] = ()) -> dict:
    """The fields ``model_for`` reads, of a rollout of *cfg*'s body, with *drop*
    left out of ``body_json`` (as a rollout recorded before those fields existed)."""
    m = compiled_body(resolve_model(V2_MODEL, cfg))
    p = MetabolicIndex.from_model(m).params
    fields = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in drop}
    return {
        "env_model": f"test@{hash(json.dumps(fields, default=str)) & 0xFFFFFFFF:x}",
        "body_json": json.dumps(fields, default=str),
        "dof_names": np.array(
            ["root"] * 6 + [m.joint(int(m.dof_jntid[d])).name for d in range(6, m.nv)]
        ),
        "qpos": np.zeros((1, m.nq)),
        "body_mass_kg": float(np.sum(m.body_mass)),
        "max_isometric_force": np.asarray(p.max_isometric_force),
        "optimal_fiber_length": np.asarray(p.optimal_fiber_length),
        "max_contraction_velocity": np.asarray(p.max_contraction_velocity),
    }


def test_rebuild_refuses_a_body_with_other_muscles() -> None:
    """A pre-``strength_calibration`` recording (explicit factors, no field) rebuilds
    with a second calibration on top; ``model_for`` raises instead of returning it."""
    old = strength_variant(
        "ref_male_calf_elastic", FullbodyV2SpecConfig(strength_calibration=None)
    )
    r = _rollout(old, drop=("strength_calibration",))
    with pytest.raises(ValueError, match="muscle"):
        _sjk().model_for(r)


def test_rebuild_refuses_a_body_older_than_a_default() -> None:
    """A recording without fields that are on by default now had them off; their passive
    forces and mass positions are in none of the recorded constants."""
    fields = ("fix_hip_extensor_passive", "fix_trunk_com")
    old = FullbodyV2SpecConfig(**dict.fromkeys(fields, False))
    r = _rollout(old, drop=fields)
    with pytest.raises(ValueError, match="fix_hip_extensor_passive, fix_trunk_com"):
        _sjk().model_for(r)
    _sjk().model_for(_rollout(old))


def test_rebuild_tells_apart_bodies_with_one_model_name() -> None:
    """Two recordings carrying the same ``env_model`` but different bodies (the model
    name of a default config is reused when the default body changes) each get their
    own body, not the one cached for the first."""
    a = _rollout(FullbodyV2SpecConfig())
    b = _rollout(FullbodyV2SpecConfig(strength_calibration="ref_male_calf_elastic"))
    b["env_model"] = a["env_model"]
    sjk = _sjk()
    sjk.model_for(a)
    m, _ = sjk.model_for(b)
    np.testing.assert_allclose(
        MetabolicIndex.from_model(m).params.max_isometric_force,
        b["max_isometric_force"],
    )


def test_rebuild_accepts_a_complete_body_json() -> None:
    """A recording whose ``body_json`` has every field rebuilds to the same muscles."""
    r = _rollout(FullbodyV2SpecConfig())
    m, _ = _sjk().model_for(r)
    np.testing.assert_allclose(
        MetabolicIndex.from_model(m).params.max_isometric_force,
        r["max_isometric_force"],
    )
