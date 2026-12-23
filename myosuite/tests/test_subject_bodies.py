# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Subject-scaled myofullbody_v2 bodies (synthetic inputs; dataset readers at the end)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math

import mujoco
import numpy as np
import pytest

from myosuite.core import segment_lengths as sl
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.builder import unscaled_config
from myosuite.core.fullbody_v2.subject_bodies import (
    REFERENCE_MASS_KG,
    SubjectBody,
    SubjectData,
    geometry_fields,
    load_record,
    subject_body,
    write_record,
)
from myosuite.integrations.dimitrov2023 import parse_quantity
from myosuite.physics.elastic_muscle import compile_spec
from myosuite.tests.support.fullbody_v2_fixes import ANATOMY_FIXES

pytestmark = pytest.mark.tier2

FOOT = np.array([0.13, -0.042, 0.011])  # talus -> toes
EXPECTED = {
    "thigh": 0.4,
    "shank": 0.43,
    "foot": float(np.linalg.norm(FOOT)),
    "pelvis_width": 0.16,
    "leg": 0.83,
}


def _v3_joint(
    parent: str, loc_in_parent: str, loc: str = "0 0 0", knee: str = ""
) -> str:
    axes = (
        "<SpatialTransform><TransformAxis name='rotation1'><function><Constant>"
        "<value>0</value></Constant></function><axis>0 0 1</axis></TransformAxis>"
        f"{knee}</SpatialTransform>"
    )
    return (
        f"<Joint><CustomJoint name='j'><parent_body>{parent}</parent_body>"
        f"<location_in_parent>{loc_in_parent}</location_in_parent>"
        "<orientation_in_parent>0 0.5 0</orientation_in_parent>"
        f"<location>{loc}</location><orientation>0 0.5 0</orientation>"
        f"{axes}</CustomJoint></Joint>"
    )


def _opensim3() -> str:
    knee = (
        "<TransformAxis name='translation2'><function><Constant><value>-0.3</value>"
        "</Constant></function><axis>0 1 0</axis></TransformAxis>"
    )
    bodies = ["<Body name='pelvis'/>"]
    for s, z in (("r", 0.08), ("l", -0.08)):
        bodies += [
            f"<Body name='femur_{s}'>{_v3_joint('pelvis', f'-0.07 -0.07 {z}')}</Body>",
            f"<Body name='tibia_{s}'>"
            f"{_v3_joint(f'femur_{s}', '0 -0.05 0', '0 0.05 0', knee)}</Body>",
            f"<Body name='talus_{s}'>{_v3_joint(f'tibia_{s}', '0 -0.43 0')}</Body>",
            f"<Body name='calcn_{s}'>{_v3_joint(f'talus_{s}', '-0.05 -0.04 0.01')}</Body>",
            f"<Body name='toes_{s}'>{_v3_joint(f'calcn_{s}', '0.18 -0.002 0.001')}</Body>",
        ]
    return (
        "<OpenSimDocument Version='30000'><Model name='m'><BodySet><objects>"
        + "".join(bodies)
        + "</objects></BodySet></Model></OpenSimDocument>"
    )


def _v4_joint(name: str, parent: str, child: str, t_parent: str, knee: str = "") -> str:
    return (
        f"<CustomJoint name='{name}'>"
        f"<socket_parent_frame>{parent}_offset</socket_parent_frame>"
        f"<socket_child_frame>{child}_offset</socket_child_frame>"
        "<frames>"
        f"<PhysicalOffsetFrame name='{parent}_offset'>"
        f"<socket_parent>/bodyset/{parent}</socket_parent>"
        f"<translation>{t_parent}</translation><orientation>0 0.3 0</orientation>"
        "</PhysicalOffsetFrame>"
        f"<PhysicalOffsetFrame name='{child}_offset'>"
        f"<socket_parent>/bodyset/{child}</socket_parent>"
        "<translation>0 0 0</translation><orientation>0 0.3 0</orientation>"
        "</PhysicalOffsetFrame></frames>"
        f"<SpatialTransform>{knee}</SpatialTransform></CustomJoint>"
    )


def _opensim4() -> str:
    knee = (
        "<TransformAxis name='translation2'><SimmSpline name='function'>"
        "<x>-2 -1 0 1 2</x><y>-0.32 -0.31 -0.3 -0.29 -0.28</y></SimmSpline>"
        "<axis>0 1 0</axis></TransformAxis>"
    )
    joints = []
    for s, z in (("r", 0.08), ("l", -0.08)):
        joints += [
            _v4_joint(f"hip_{s}", "pelvis", f"femur_{s}", f"-0.07 -0.07 {z}"),
            _v4_joint(f"knee_{s}", f"femur_{s}", f"tibia_{s}", "0 -0.1 0", knee),
            _v4_joint(f"ankle_{s}", f"tibia_{s}", f"talus_{s}", "0 -0.43 0"),
            _v4_joint(f"subt_{s}", f"talus_{s}", f"calcn_{s}", "-0.05 -0.04 0.01"),
            _v4_joint(f"mtp_{s}", f"calcn_{s}", f"toes_{s}", "0.18 -0.002 0.001"),
        ]
    return (
        "<OpenSimDocument Version='40000'><Model name='m'><JointSet><objects>"
        + "".join(joints)
        + "</objects></JointSet></Model></OpenSimDocument>"
    )


@pytest.mark.parametrize("text", [_opensim3(), _opensim4()], ids=["osim3", "osim4"])
def test_opensim_segment_lengths(tmp_path, text):
    path = tmp_path / "m.osim"
    path.write_text(text)
    got = sl.opensim_segment_lengths(path)
    assert got == pytest.approx(EXPECTED, abs=1e-6)


def test_opensim_rotating_joint_rejected(tmp_path):
    path = tmp_path / "m.osim"
    path.write_text(_opensim3().replace("<value>0</value>", "<value>0.2</value>", 1))
    with pytest.raises(NotImplementedError, match="rotates"):
        sl.opensim_segment_lengths(path)


def test_opensim_rotating_joint_off_the_leg_chain_ignored(tmp_path):
    patella = _v3_joint("femur_r", "0 -0.4 0").replace(
        "<value>0</value>", "<value>0.2</value>"
    )
    path = tmp_path / "m.osim"
    path.write_text(
        _opensim3().replace(
            "</objects>", f"<Body name='patella_r'>{patella}</Body></objects>"
        )
    )
    assert sl.opensim_segment_lengths(path) == pytest.approx(EXPECTED, abs=1e-6)


MODEL = {
    "thigh": 0.4,
    "shank": 0.4,
    "leg": 0.8,
    "foot": 0.14,
    "pelvis_width": 0.15,
    "stature": 1.7,
}
COEF = {
    "pelvis": 0.2,
    "thigh": 0.4,
    "shank": 0.4,
    "foot": 0.05,
    "trunk": 0.65,
    "arm": 0.0,
}


def test_segment_factors_height_only():
    f, rejected = sl.segment_factors({}, MODEL, COEF, height=1.87)
    assert f == pytest.approx(dict.fromkeys(sl.SEGMENTS, 1.1))
    assert rejected == {}


def test_segment_factors_do_not_follow_the_coefficient_order():
    """The default body's stature coefficients (NumPy scalars, ``arm`` a float) and a
    1.6 m subject: summed in some orders, the leftover trunk factor rounded one bit
    apart, and the order of a set of segment names changes between processes. The
    factor is the pinned subject body's."""
    model = {"stature": np.float64(float.fromhex("0x1.b04ca7d179517p+0"))}
    coef: dict[str, float] = {
        s: np.float64(float.fromhex(h))
        for s, h in (
            ("pelvis", "0x1.323f523c8f0d4p-3"),
            ("thigh", "0x1.9e21875a38b4ap-2"),
            ("shank", "0x1.999ba77e76624p-2"),
            ("foot", "0x1.b9da7e95ec6c8p-5"),
            ("trunk", "0x1.5c8d3bbe188d6p-1"),
        )
    }
    coef["arm"] = 0.0
    trunk = {
        sl.segment_factors({}, model, dict(order), height=1.6)[0]["trunk"]
        for order in itertools.permutations(coef.items())
    }
    assert trunk == {float.fromhex("0x1.e51d97f116c95p-1")}


def test_thigh_and_shank_share_the_leg_factor():
    lengths = {"thigh": 0.44, "shank": 0.40, "foot": 0.15, "pelvis_width": 0.165}
    f, rejected = sl.segment_factors(lengths, MODEL, COEF, height=1.75)
    assert rejected == {}
    assert f["thigh"] == f["shank"] == pytest.approx(0.84 / 0.8)
    assert f["foot"] == pytest.approx(0.15 / 0.14)
    assert f["pelvis"] == pytest.approx(1.1)
    assert f["arm"] == pytest.approx(1.75 / 1.7)
    assert sum(c * f[s] for s, c in COEF.items()) == pytest.approx(1.75)
    same, _ = sl.segment_factors({"leg": 0.84}, MODEL, COEF, height=1.75)
    assert same["thigh"] == pytest.approx(f["thigh"])


def test_segment_factors_without_height():
    f, _ = sl.segment_factors({"thigh": 0.44, "shank": 0.42}, MODEL, COEF)
    leg = 0.86 / 0.8
    assert f == pytest.approx(dict.fromkeys(sl.SEGMENTS, leg))


def test_implausible_lengths_fall_back_to_size_ratio():
    size = 1.0
    lengths = {"leg": 0.8, "foot": 0.14 * 1.16, "pelvis_width": 0.15 * 0.84}
    f, rejected = sl.segment_factors(lengths, MODEL, COEF, height=1.7)
    assert set(rejected) == {"foot", "pelvis_width"}
    assert rejected["foot"]["length_m"] == pytest.approx(0.14 * 1.16)
    assert rejected["foot"]["factor"] == pytest.approx(1.16)
    assert rejected["pelvis_width"]["size_ratio"] == pytest.approx(size)
    assert f["foot"] == f["pelvis"] == pytest.approx(size)
    inside = {"foot": 0.14 * 1.14, "pelvis_width": 0.15 * 0.86}
    f, rejected = sl.segment_factors(inside, MODEL, COEF, height=1.7)
    assert rejected == {}
    assert f["foot"] == pytest.approx(1.14)
    assert f["pelvis"] == pytest.approx(0.86)


def test_band_uses_leg_ratio_without_height():
    lengths = {"leg": 0.88, "foot": 0.14 * 1.3}
    f, rejected = sl.segment_factors(lengths, MODEL, COEF)
    assert set(rejected) == {"foot"}
    assert f["foot"] == pytest.approx(1.1)
    _, rejected = sl.segment_factors({"leg": 0.6}, MODEL, COEF, height=1.7)
    assert set(rejected) == {"leg"}


@pytest.mark.parametrize(
    ("lengths", "height", "match"),
    [
        ({"femur": 0.4}, 1.7, "unknown"),
        ({"thigh": 0.4}, 1.7, "both thigh and shank"),
        ({"foot": 0.14}, None, "need a height"),
        ({}, 3.6, "outside"),
    ],
)
def test_segment_factors_errors(lengths, height, match):
    with pytest.raises(ValueError, match=match):
        sl.segment_factors(lengths, MODEL, COEF, height=height)


def test_body_factors():
    segments = {"a": "pelvis", "b": "trunk", "c": "arm"}
    assert sl.body_factors(segments, {"pelvis": 1.1, "trunk": 0.9, "arm": 1.0}) == {
        "a": 1.1,
        "b": 0.9,
        "c": 1.0,
    }


def test_parse_quantity():
    assert parse_quantity("174cm", "m") == pytest.approx(1.74)
    assert parse_quantity("198", "m") == pytest.approx(1.98)
    assert parse_quantity("1.8", "m") == pytest.approx(1.8)
    assert parse_quantity("79.4kg", "kg") == pytest.approx(79.4)
    with pytest.raises(ValueError):
        parse_quantity("79lb", "kg")


def test_config_defaults_and_validation():
    cfg = FullbodyV2SpecConfig()
    assert (cfg.total_mass, cfg.length_refit, cfg.strength_scale) == (None, None, None)
    with pytest.raises(ValueError, match="total_mass"):
        FullbodyV2SpecConfig(total_mass=-1.0)
    with pytest.raises(ValueError, match="strength_scale"):
        FullbodyV2SpecConfig(strength_scale=math.nan)
    with pytest.raises(ValueError, match="length_refit needs scales"):
        FullbodyV2SpecConfig(length_refit=("soleus_r",))


NOT_GEOMETRY = (
    "enable_leg_inertia",
    "enable_heel_pad",
    "fix_hip_extensor_passive",
    "fix_trunk_com",
)
GEOMETRY_FIXES = tuple(f for f in ANATOMY_FIXES if f not in NOT_GEOMETRY)
"""The default's anatomy fixes that ``geometry_fields`` counts."""
TOE = {"fix_toe_range": True, "fix_windlass_pulley": True}
RIGID_GEOMETRY = {
    "fix_toe_range": False,
    "fix_windlass_pulley": False,
    **dict.fromkeys(GEOMETRY_FIXES, False),
}
"""``geometry_fields`` of ``rigid()``: the toe fixes and the anatomy fixes off."""


def test_unscaled_config():
    """The native reference: no scaling, strength, elastic muscles or condyle shift."""
    cfg = FullbodyV2SpecConfig(
        scales={"femur_r": 1.1}, total_mass=70.0, strength_scale=0.8
    )
    fixes = {f: True for f in GEOMETRY_FIXES if f != "fix_gastrocnemius_condyles"}
    assert unscaled_config(cfg) == FullbodyV2SpecConfig.rigid(
        **TOE,
        **fixes,
        enable_leg_inertia=True,
        enable_heel_pad=True,
        fix_trunk_com=True,
    )


def test_geometry_fields():
    assert geometry_fields(FullbodyV2SpecConfig()) == {}
    fixes = dict.fromkeys(GEOMETRY_FIXES, True)
    assert geometry_fields(FullbodyV2SpecConfig.rigid(**TOE, **fixes)) == {}
    assert geometry_fields(FullbodyV2SpecConfig.rigid()) == RIGID_GEOMETRY
    assert geometry_fields(FullbodyV2SpecConfig.all_passes_off()) != {}


def _body(**kw) -> SubjectBody:
    return SubjectBody(
        subject="X01",
        dataset="synthetic",
        tier="height",
        segment_factors=dict.fromkeys(sl.SEGMENTS, 0.95),
        total_mass=70.0,
        strength_scale=70.0 / REFERENCE_MASS_KG,
        height=1.6,
        **kw,
    )


def test_record_round_trip(tmp_path):
    body = _body(
        length_refit=("soleus_r", "soleus_l"),
        sources={"refs:x": "00"},
        rejected={"foot": {"length_m": 0.2, "factor": 1.4, "size_ratio": 1.0}},
    )
    path = write_record(body, tmp_path / "x.json")
    assert json.loads(path.read_text())["format"] == "myosuite.subject_body/1"
    assert load_record(path) == body


def test_config_applies_subject_fields():
    cfg = _body(length_refit=("soleus_r",)).config()
    assert cfg.enable_elastic_muscles
    assert cfg.strength_calibration == FullbodyV2SpecConfig().strength_calibration
    assert cfg.total_mass == 70.0
    assert cfg.length_refit == ("soleus_r",)
    assert cfg.strength_scale == pytest.approx(70.0 / REFERENCE_MASS_KG)
    assert set(cfg.scales.values()) == {0.95}
    assert {"Full Body", "femur_r", "humerus_l", "lumbar5"} <= set(cfg.scales)


def test_config_rejects_scaled_or_other_base():
    body = _body()
    with pytest.raises(ValueError, match="already has"):
        body.config(FullbodyV2SpecConfig(total_mass=60.0))
    with pytest.raises(ValueError, match="geometry"):
        body.config(FullbodyV2SpecConfig.all_passes_off())


@pytest.fixture(scope="module")
def height_body() -> SubjectBody:
    return subject_body(SubjectData(subject="X01", height=1.6, mass=65.0), check=False)


def test_subject_body_height_tier(height_body):
    ref = compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    stature = sl.model_segment_lengths(ref)["stature"]
    assert height_body.tier == "height"
    assert height_body.segment_factors == pytest.approx(
        dict.fromkeys(sl.SEGMENTS, 1.6 / stature)
    )
    assert height_body.strength_scale == pytest.approx(65.0 / REFERENCE_MASS_KG)
    model = compile_spec(build_fullbody_v2_spec(height_body.config()))
    built = sl.model_segment_lengths(model)
    assert built["stature"] == pytest.approx(1.6, abs=1e-6)
    assert built["mass"] == pytest.approx(65.0, rel=1e-9)
    force = model.actuator_gainprm[:, 2] / ref.actuator_gainprm[:, 2]
    muscle = model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    assert force[muscle] == pytest.approx(65.0 / REFERENCE_MASS_KG)


def test_subject_body_strength_off():
    body = subject_body(
        SubjectData(subject="X01", height=1.6, mass=65.0), strength=False, check=False
    )
    assert body.strength_scale is None


def test_stature_is_linear_in_segment_factors():
    spec = build_fullbody_v2_spec(FullbodyV2SpecConfig())
    ref = compile_spec(spec)
    segments = sl.segment_of_bodies(spec)
    coef = sl.stature_coefficients(ref, segments)
    assert sum(coef.values()) == pytest.approx(sl.model_segment_lengths(ref)["stature"])
    factors = {
        "pelvis": 1.1,
        "thigh": 0.95,
        "shank": 1.15,
        "foot": 1.0,
        "trunk": 1.05,
        "arm": 0.9,
    }
    cfg = dataclasses.replace(
        FullbodyV2SpecConfig(), scales=sl.body_factors(segments, factors)
    )
    stature = sl.model_segment_lengths(compile_spec(build_fullbody_v2_spec(cfg)))
    assert stature["stature"] == pytest.approx(
        sum(c * factors[s] for s, c in coef.items()), abs=1e-6
    )


def test_reset_height_scaled_and_unscaled(height_body):
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        INIT_POS,
        compiled_body,
        fullbody_v2_model,
    )

    unscaled = compiled_body(fullbody_v2_model(FullbodyV2SpecConfig()))
    assert unscaled.qpos0[2] == pytest.approx(INIT_POS[2])
    root = "Full Body"
    lift = (
        build_fullbody_v2_spec(height_body.config()).body(root).pos[2]
        - build_fullbody_v2_spec(FullbodyV2SpecConfig()).body(root).pos[2]
    )
    assert lift < 0
    scaled = compiled_body(fullbody_v2_model(height_body.config()))
    assert scaled.qpos0[2] == pytest.approx(INIT_POS[2] + lift)


def test_checked_subject_body_on_the_default_body():
    """The operating-range check builds the subject on the rigid reference body
    (``unscaled_config``), which drops ``fix_gastrocnemius_condyles``; the subject
    body is still the one derived on the default geometry."""
    body = subject_body(SubjectData(subject="X01", height=1.6, mass=65.0))
    assert body.base == {}
    assert body.report["stature_error_m"] == pytest.approx(0.0, abs=0.02)


def test_strength_variant_on_subject_body(height_body):
    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    base = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    body = subject_body(
        SubjectData(subject="X01", height=1.6, mass=65.0), base=base, check=False
    )
    assert body.base == RIGID_GEOMETRY
    assert height_body.base == {}
    plain = strength_variant("ref_male_elastic", base)
    subject = strength_variant("ref_male_elastic", body.config(base))
    assert subject.strength_factors == plain.strength_factors
    assert subject.scales == body.config(base).scales
    assert subject.strength_scale == body.strength_scale
    with pytest.raises(ValueError, match="geometry"):
        height_body.config(base)


def test_subject_body_on_the_calf_elastic_body():
    """The calf body shifts the elastic muscles' passive curves; its rigid reference
    body (``unscaled_config``) must drop them, or neither the subject body's config nor
    a length refit can build it. The calf variant's base is the ``rigid`` geometry, so
    the subject is derived on it."""
    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    calf = strength_variant("ref_male_calf_elastic")
    assert calf.passive_strain_shifts is not None
    assert unscaled_config(calf).passive_strain_shifts is None
    body = subject_body(
        SubjectData(subject="X01", height=1.6, mass=65.0), base=calf, check=False
    )
    cfg = body.config(calf)
    assert cfg.scales is not None
    assert cfg.passive_strain_shifts == calf.passive_strain_shifts


def test_subject_body_scales_the_forefoot():
    """A subject body scales the forefoot of the midfoot joint (``enable_midfoot``) with the
    foot: the forefoot body sits at the foot factor times its place in the calcaneus, the
    toes at that factor times theirs in the forefoot, and the forefoot's contact capsules
    take the factor in every dimension. The body's mass is the subject's. A record derived
    on a rigid foot is refused on the default body and the other way round (its
    operating-range refit was checked on another geometry)."""
    mid, rigid_foot = FullbodyV2SpecConfig(), FullbodyV2SpecConfig(enable_midfoot=False)
    data = SubjectData(
        subject="X01", height=1.6, mass=65.0, segment_lengths={"leg": 0.78}
    )
    body = subject_body(data, base=mid, check=False)
    assert body.base == {}
    ref = compile_spec(build_fullbody_v2_spec(mid))
    m = compile_spec(build_fullbody_v2_spec(body.config(mid)))
    f = body.segment_factors["foot"]
    assert f != pytest.approx(1.0)
    assert m.body_mass.sum() == pytest.approx(65.0)
    for side in "rl":
        for b in (f"forefoot_{side}", f"toes_{side}"):
            np.testing.assert_allclose(
                m.body(b).pos, f * ref.body(b).pos, rtol=1e-9, atol=1e-12
            )
        geoms = [g for g in range(ref.ngeom)
                 if ref.geom_bodyid[g] == ref.body(f"forefoot_{side}").id
                 and (ref.geom_contype[g] or ref.geom_conaffinity[g])]  # fmt: skip
        assert len(geoms) == 3
        for g in geoms:
            name = ref.geom(g).name
            np.testing.assert_allclose(
                m.geom(name).size, f * ref.geom(g).size, rtol=1e-9
            )
            np.testing.assert_allclose(m.geom(name).pos, f * ref.geom(g).pos, rtol=1e-9)
    with pytest.raises(ValueError, match="enable_midfoot"):
        subject_body(data, base=rigid_foot, check=False).config(mid)
    with pytest.raises(ValueError, match="enable_midfoot"):
        body.config(rigid_foot)


READERS = [
    pytest.param(d, s, t, marks=pytest.mark.biomech_refs(f"gait/{d}"))
    for d, s, t in (
        ("camargo2021", "AB06", "scaled_model"),
        ("dimitrov2023", "P01", "scaled_model"),
        ("scherpereel2023", "AB01", "scaled_model"),
        ("gait120", "S001", "height"),
    )
]


@pytest.mark.parametrize(("dataset", "subject", "tier"), READERS)
def test_dataset_readers(dataset, subject, tier):
    import importlib

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

    reader = importlib.import_module(f"myosuite.integrations.{dataset}")
    data = reader.subject_data(reader.dataset_root(biomech_refs_root()), subject)
    assert data.tier == tier
    assert 40.0 < data.mass < 130.0
    assert data.height is None or 1.4 < data.height < 2.1
    if data.scaled_model is not None:
        lengths = sl.opensim_segment_lengths(data.scaled_model)
        assert set(sl.MEASURED) <= set(lengths)
        assert 0.3 < lengths["thigh"] < 0.55
        assert 0.3 < lengths["shank"] < 0.55
