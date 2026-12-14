"""Static parameter tables of ``myofullbody_v2``: OpenSim muscles and ligaments."""

from __future__ import annotations

import dataclasses
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.core.fullbody_v2.data import opensim_params as op
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root, data_file

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

REFS = biomech_refs_root()
OSIM_REL = "opensim_models/rajagopal2016/Rajagopal2016.osim"
OSIM = REFS / OSIM_REL
needs_refs = pytest.mark.biomech_refs(OSIM_REL)
needs_tables = pytest.mark.biomech_refs()
"""``load_muscle_params`` reads the arm, hand and torso tables of the external folder."""

# Class defaults (OpenSim 4.5 API docs) for properties the .osim leaves unset.
# Millard's fiber_damping defaults to 0.1 since OpenSim 4.0 (MoBL-ARMS 4.1
# omits it and OpenSim 4.5.2 reports 0.1).
CLASS_DEFAULTS = {
    "Millard2012EquilibriumMuscle": {
        "activation_time_constant": "0.01",
        "deactivation_time_constant": "0.04",
        "fiber_damping": "0.1",
        "ignore_tendon_compliance": "false",
    },
    "Thelen2003Muscle": {
        "activation_time_constant": "0.015",
        "deactivation_time_constant": "0.05",
        "max_contraction_velocity": "10",
        "ignore_tendon_compliance": "false",
    },
}
# Pre-4.0 tag names of the same properties.
TAG_ALIASES = {
    "pennation_angle": "pennation_angle_at_optimal",
    "Vmax": "max_contraction_velocity",
}
PARAM_TAGS = {
    "f_max": "max_isometric_force",
    "l_opt": "optimal_fiber_length",
    "l_ts": "tendon_slack_length",
    "alpha_0": "pennation_angle_at_optimal",
    "v_max": "max_contraction_velocity",
    "tau_act": "activation_time_constant",
    "tau_deact": "deactivation_time_constant",
}
# Arm and torso sources: (.osim in biomech_refs, muscle class, right-side muscles owned).
ARM_TORSO = {
    "mobl_arms": (
        "opensim_models/mobl_arms/Model_4.1/MOBL_ARMS_fixed_41.osim",
        "Millard2012EquilibriumMuscle",
        50,
    ),
    "second_hand": (
        "opensim_models/second_hand/2nd_Hand_Model_Mass.osim",
        "Thelen2003Muscle",
        12,
    ),
    "christophy2012_lumbar_c210": (
        "opensim_models/christophy2012_lumbar/Lumbar_C_210.osim",
        "Thelen2003Muscle",
        210,
    ),
}


@pytest.fixture(scope="module")
def models() -> dict[bool, mujoco.MjModel]:
    return {
        f: build_fullbody_v2_spec(
            FullbodyV2SpecConfig.rigid(enable_fingers=f)
        ).compile()
        for f in (False, True)
    }


@pytest.fixture(scope="module")
def model(models: dict[bool, mujoco.MjModel]) -> mujoco.MjModel:
    return models[False]


def _props(elem: ET.Element) -> dict[str, str]:
    """Direct child properties, with pre-4.0 tags renamed (the 4.x tag wins)."""
    vals = {c.tag: (c.text or "").strip() for c in elem}
    for old, new in TAG_ALIASES.items():
        if old in vals:
            vals.setdefault(new, vals.pop(old))
    return vals


def _osim_muscles(
    path: Path, cls: str = "Millard2012EquilibriumMuscle"
) -> dict[str, dict[str, str]]:
    """Independent stdlib parse of every muscle of class ``cls``.

    Precedence: the muscle's own element, then the file's ``<defaults>`` entry
    for the class, then the class defaults.
    """
    root = ET.parse(path).getroot()
    defaults: dict[str, str] = {}
    for d in root.iter("defaults"):
        for m in d.iter(cls):
            defaults = _props(m)
    out = {}
    for fs in root.iter("ForceSet"):
        for m in fs.iter(cls):
            out[m.get("name")] = {**CLASS_DEFAULTS[cls], **defaults, **_props(m)}
    return out


@needs_refs
@needs_tables
def test_leg_params_equal_osim_xml(models: dict[bool, mujoco.MjModel]) -> None:
    osim = _osim_muscles(OSIM)
    assert len(osim) == 80
    keys = {**PARAM_TAGS, "fiber_damping": "fiber_damping"}
    for fingers, m in models.items():
        p = op.load_muscle_params(m)
        legs = [i for i, n in enumerate(p.names) if n in osim]
        assert len(legs) == 80, fingers
        assert p.valid[legs].all()
        for i in legs:
            ref = osim[p.names[i]]
            for field, tag in keys.items():
                assert getattr(p, field)[i] == pytest.approx(
                    float(ref[tag]), rel=1e-12
                ), (
                    p.names[i],
                    field,
                )
            assert p.rigid_tendon[i] == (ref["ignore_tendon_compliance"] == "true")
            assert p.source[i] == f"rajagopal2016:{p.names[i]}"


@needs_refs
@needs_tables
@pytest.mark.parametrize("sid", ["rajagopal2016", *ARM_TORSO])
def test_table_records_staged_sha256(sid: str) -> None:
    meta, _ = op.load_source_table(sid)
    osim_rel = op.load_sources()[sid]["osim_path"]
    manifest = json.loads((REFS / "manifest.json").read_text())
    shas = {e["path"]: e["sha256"] for e in manifest["entries"]}
    assert meta["osim_sha256"] == shas[osim_rel] == op.sha256_file(REFS / osim_rel)
    derived = REFS / f"opensim_models/derived/{sid}/muscle_params.csv"
    assert (
        meta["derived_table_sha256"]
        == shas[str(derived.relative_to(REFS))]
        == op.sha256_file(derived)
    )


@needs_refs
@needs_tables
@pytest.mark.parametrize("sid", ["rajagopal2016", *ARM_TORSO])
def test_regenerate_reproduces_shipped_table(tmp_path: Path, sid: str) -> None:
    out = op.regenerate_tables(REFS, tmp_path, source=sid)
    assert out.read_text() == data_file(out.name).read_text()
    assert (tmp_path / op.SOURCES_FILE.name).read_text() == op.SOURCES_FILE.read_text()


def _digit_rule(name: str) -> str:
    """MoBL-ARMS letters the digits of FDS/FDP/EDC (I, M, R, L); myo_sim numbers them."""
    if name[:3] in ("FDS", "FDP", "EDC") and name[3:] in ("2", "3", "4", "5"):
        return name[:3] + "IMRL"[int(name[3]) - 2]
    return name


@needs_refs
@needs_tables
@pytest.mark.parametrize("sid", list(ARM_TORSO))
def test_arm_torso_params_equal_osim_xml(
    models: dict[bool, mujoco.MjModel], sid: str
) -> None:
    rel, cls, n_right = ARM_TORSO[sid]
    osim = _osim_muscles(REFS / rel, cls)
    entry = op.load_sources()[sid]
    owned = entry["myo_sim_muscles"]
    assert len(owned) == n_right
    rename = entry.get("name_map", {})
    assert rename == {n: _digit_rule(n) for n in owned if _digit_rule(n) != n}
    suffix = entry.get("mirror_suffix", "")
    expected = {n: rename.get(n, n) for n in owned}
    expected.update({n + suffix: v for n, v in expected.items() if suffix})
    for fingers, m in models.items():
        p = op.load_muscle_params(m)
        rows = {n: i for i, n in enumerate(p.names)}
        present = [n for n in expected if n in rows]
        if fingers:
            assert len(present) == len(expected) == n_right * (2 if suffix else 1)
        for name in present:
            i, ref = rows[name], osim[expected[name]]
            assert p.valid[i] and p.source[i] == f"{sid}:{expected[name]}", name
            for field, tag in PARAM_TAGS.items():
                assert getattr(p, field)[i] == pytest.approx(
                    float(ref[tag]), rel=1e-12
                ), (name, field)
            if cls == "Millard2012EquilibriumMuscle":
                assert p.fiber_damping[i] == float(ref["fiber_damping"])
            else:
                assert np.isnan(p.fiber_damping[i])
            assert p.rigid_tendon[i] == (ref["ignore_tendon_compliance"] == "true")
            assert np.isnan(p.slow_twitch_fraction[i])


@needs_tables
def test_left_arm_mirrors_right(models: dict[bool, mujoco.MjModel]) -> None:
    p = op.load_muscle_params(models[True])
    rows = {n: i for i, n in enumerate(p.names)}
    for sid in ("mobl_arms", "second_hand"):
        for name in op.load_sources()[sid]["myo_sim_muscles"]:
            r, lft = rows[name], rows[name + "_l"]
            assert p.source[r] == p.source[lft] and p.valid[lft]
            assert p.f_max[r] == p.f_max[lft] and p.l_ts[r] == p.l_ts[lft]


@needs_tables
def test_unsourced_muscles_listed_with_reason(
    models: dict[bool, mujoco.MjModel],
) -> None:
    """Every muscle except the opponens pollicis has an OpenSim source."""
    unsourced = op.load_unsourced()
    assert set(unsourced) == {"OP"}
    for fingers, m in models.items():
        p = op.load_muscle_params(m)
        eq = op.mujoco_equivalent_params(m)
        missing = {p.names[i] for i in np.flatnonzero(eq.is_muscle & ~p.valid)}
        assert missing <= {"OP", "OP_l"}
        if fingers:
            assert missing == {"OP", "OP_l"}
        for n in missing:
            i = p.names.index(n)
            assert p.reason[i] == unsourced["OP"] and np.isnan(p.f_max[i])
    assert all(e["status"] == "available" for e in op.load_sources().values())


@needs_tables
def test_alignment_with_and_without_fingers(models: dict[bool, mujoco.MjModel]) -> None:
    a, b = (op.load_muscle_params(models[f]) for f in (False, True))
    assert len(a.names) == models[False].nu and len(b.names) == models[True].nu
    assert b.names != a.names and set(a.names) < set(b.names)
    rows_b = {n: i for i, n in enumerate(b.names)}
    for i, n in enumerate(a.names):
        j = rows_b[n]
        assert a.valid[i] == b.valid[j] and a.source[i] == b.source[j]
        np.testing.assert_array_equal(a.f_max[i], b.f_max[j])
    for i, n in enumerate(b.names):
        assert models[True].actuator(i).name == n


@needs_tables
def test_slow_twitch_has_no_silent_default(model: mujoco.MjModel) -> None:
    p = op.load_muscle_params(model)
    rows = op.load_slow_twitch()
    assert all(
        r.status in ("verified", "unverified") and r.citation for r in rows.values()
    )
    assert p.slow_twitch_valid.sum() == 80
    assert np.isnan(p.slow_twitch_fraction[~p.slow_twitch_valid]).all()
    filled = op.load_muscle_params(
        model, slow_twitch_fallback=op.OPENSIM_DEFAULT_SLOW_TWITCH
    )
    gap = ~filled.slow_twitch_valid
    assert np.all(filled.slow_twitch_fraction[gap] == 0.5)
    assert all(
        filled.slow_twitch_source[i].startswith("fallback:")
        for i in np.flatnonzero(gap)
    )
    soleus = p.names.index("soleus_r")
    assert p.slow_twitch_fraction[soleus] == 0.803


def test_mujoco_equivalent_reproduces_mujoco_force(model: mujoco.MjModel) -> None:
    eq = op.mujoco_equivalent_params(model)
    ids = np.flatnonzero(eq.is_muscle)
    for i in ids[:: max(1, len(ids) // 40)]:
        lr = np.ascontiguousarray(model.actuator_lengthrange[i])
        gp = np.ascontiguousarray(model.actuator_gainprm[i, :9])
        bp = np.ascontiguousarray(model.actuator_biasprm[i, :9])
        acc0 = float(model.actuator_acc0[i])
        for lnorm in (0.6, 0.9, 1.0, 1.15, 1.4):
            length = eq.l_tendon[i] + lnorm * eq.l_opt[i]
            for vel in (
                -0.5 * eq.l_opt[i] * eq.v_max[i],
                0.0,
                0.2 * eq.l_opt[i] * eq.v_max[i],
            ):
                mj = -(
                    mujoco.mju_muscleGain(length, vel, lr, acc0, gp) * 0.7
                ) - mujoco.mju_muscleBias(length, lr, acc0, bp)
                x = np.full(model.nu, np.nan)
                x[i] = length
                v = np.zeros(model.nu)
                v[i] = vel
                ours = op.mujoco_equivalent_force(eq, x, v, np.full(model.nu, 0.7))[i]
                assert ours == pytest.approx(mj, rel=1e-9, abs=1e-6), (
                    model.actuator(i).name,
                    lnorm,
                    vel,
                )
        # gain at optimal length and zero velocity is exactly -F_max
        assert mujoco.mju_muscleGain(
            eq.l_tendon[i] + eq.l_opt[i], 0.0, lr, acc0, gp
        ) == pytest.approx(-eq.f_max[i])


def test_mujoco_equivalent_matches_mj_forward(model: mujoco.MjModel) -> None:
    data = mujoco.MjData(model)
    data.qpos[:] = lp.coupled_qpos(model, {"knee_angle_r": 0.6, "ankle_angle_r": 0.2})
    data.act[:] = 0.3
    mujoco.mj_forward(model, data)
    eq = op.mujoco_equivalent_params(model)
    act = data.act[model.actuator_actadr + model.actuator_actnum - 1]
    ours = op.mujoco_equivalent_force(
        eq, data.actuator_length, data.actuator_velocity, act
    )
    muscles = eq.is_muscle
    np.testing.assert_allclose(
        ours[muscles], -data.actuator_force[muscles], rtol=1e-9, atol=1e-6
    )


@needs_tables
def test_compare_with_mujoco_covers_all_sourced(
    models: dict[bool, mujoco.MjModel],
) -> None:
    # 80 leg + 2 x 50 MoBL-ARMS + 2 x 12 2nd-Hand + 210 torso; without fingers
    # the finger muscles (including OP) are removed.
    expected = {True: 414, False: 354}
    for fingers, m in models.items():
        diffs = op.compare_with_mujoco(m)
        assert len(diffs) == expected[fingers]
    diffs = {d.name: d for d in op.compare_with_mujoco(models[False])}
    assert diffs["soleus_r"].l_opt_ratio == pytest.approx(1.0, abs=1e-3)
    # myo_sim keeps MoBL-ARMS 4.1 (Saul 2015) forces for most forearm muscles.
    assert diffs["ECRL"].f_max_ratio == pytest.approx(1.0, abs=1e-6)


def test_supsp_gain_bias_mismatch_is_reported() -> None:
    """myo_sim's own parameters (muscle_params pass off): SUPSP's passive force
    comes from a different F, L0 and tendon length than its active force."""
    m = build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid(enable_muscle_params=False))
    eq = op.mujoco_equivalent_params(m.compile())
    bad = {eq.names[i] for i in np.flatnonzero(eq.is_muscle & ~eq.gain_bias_consistent)}
    assert bad == {"SUPSP", "SUPSP_l"}


def test_gain_and_bias_are_consistent_on_the_default_build(
    model: mujoco.MjModel,
) -> None:
    """With the muscle_params pass every muscle's active and passive terms share
    F, L0 and tendon length; only the passive curve's own ``lmax`` differs."""
    eq = op.mujoco_equivalent_params(model)
    assert FullbodyV2SpecConfig().enable_muscle_params
    assert np.all(eq.gain_bias_consistent[eq.is_muscle])
    supsp = model.actuator("SUPSP").id
    assert eq.lmax[supsp] != eq.passive_lmax[supsp]


# ---------------------------------------------------------------- ligaments

LIGAMENT_CFG = FullbodyV2SpecConfig.rigid(enable_v4_wraps=True, enable_ligaments=True)
"""The ligament geometry is checked on the build with the P1.4 wrapping pass on:
it moves the knee hinges to Rajagopal's tibia centre, and the knee strands are
transferred onto that kinematics."""


@pytest.fixture(scope="module")
def lig_model() -> mujoco.MjModel:
    return build_fullbody_v2_spec(LIGAMENT_CFG).compile()


def _cited_fields(s: lp.LigamentStrand) -> list[lp.Cited]:
    out = [s.slack_length, s.stiffness, *(a.provenance for a in s.attachments)]
    out += [
        c for c in (s.reference_strain, s.stiffness_per_strain, s.toe) if c is not None
    ]
    return out


def test_ligament_entries_are_complete(models: dict[bool, mujoco.MjModel]) -> None:
    names = [s.name for s in lp.LIGAMENTS]
    assert len(names) == len(set(names))
    assert {s.group for s in lp.LIGAMENTS} == {
        "knee",
        "hip",
        "ankle",
        "foot",
        "lumbar",
        "shoulder",
    }
    for m in models.values():
        for s in lp.LIGAMENTS:
            for a in s.attachments:
                m.body(a.body)
                if a.site:
                    assert m.site(a.site).bodyid == m.body(a.body).id
                    np.testing.assert_allclose(
                        m.site_pos[m.site(a.site).id], a.pos, atol=1e-9
                    )
            if s.tendon:
                m.tendon(s.tendon)
            for sw in s.sweeps:
                m.joint(sw.joint)
            assert s.slack_length.value > 0 and s.stiffness.value > 0, s.name
            for c in _cited_fields(s):
                assert c.citation and c.status in lp.STATUSES, (s.name, c)
            if s.stiffness_per_strain is not None:
                assert s.stiffness.value == pytest.approx(
                    s.stiffness_per_strain.value / s.slack_length.value, rel=1e-4
                )


def test_left_right_mirror(lig_model: mujoco.MjModel) -> None:
    right = {s.name[:-2]: s for s in lp.LIGAMENTS if s.side == "r"}
    left = {s.name[:-2]: s for s in lp.LIGAMENTS if s.side == "l"}
    assert right.keys() == left.keys()
    for k, r in right.items():
        lft = left[k]
        assert lft == lp.mirror(r)
        assert (lft.slack_length, lft.stiffness) == (r.slack_length, r.stiffness)
        for a, b in zip(r.attachments, lft.attachments):
            sided = a.body.endswith("_r")
            assert b.body == (a.body[:-2] + "_l" if sided else a.body)
            assert b.pos == (a.pos[0], a.pos[1], -a.pos[2])
    # Unsided bodies (pelvis) are mirrored about their own z = 0 plane: the
    # left and right pelvis meshes are mirror images there.
    pr = lig_model.site_pos[lig_model.site("ASI_r").id]
    np.testing.assert_allclose(
        lig_model.site_pos[lig_model.site("ASI_l").id], pr * [1, 1, -1], atol=1e-9
    )
    # The convention matches myo_sim's own mirroring of left bodies and sites.
    for site in ("s_glenohum_s_glenohum-P1_r", "addbrev-P1_r", "soleus-P1_r", "LMAL_r"):
        pr = lig_model.site_pos[lig_model.site(site).id]
        pl = lig_model.site_pos[lig_model.site(site[:-2] + "_l").id]
        np.testing.assert_allclose(pl, pr * [1, 1, -1], atol=1e-9)


def test_left_right_lengths_match(lig_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(lig_model)
    by_name = {s.name: s for s in lp.LIGAMENTS}
    for s in lp.LIGAMENTS:
        if s.side != "r":
            continue
        lft = by_name[s.name[:-2] + "_l"]
        for sw in s.sweeps:
            lo, hi = lig_model.jnt_range[lig_model.joint(sw.joint).id]
            for q in (lo, 0.5 * (lo + hi), hi):
                lr = lp.strand_length_at(lig_model, data, s, {sw.joint: q})
                ll = lp.strand_length_at(
                    lig_model, data, lft, {sw.joint[:-2] + "_l": q}
                )
                assert ll == pytest.approx(lr, abs=1e-6), (s.name, sw.joint, q)


def test_attachments_lie_on_bone(lig_model: mujoco.MjModel) -> None:
    """Every attachment is within 12 mm of a mesh vertex of its body.

    The bound is the vertex spacing of myo_sim's coarse bone meshes plus the
    transfer error of the knee attachments (median 6.3 mm).
    """
    verts: dict[int, list[np.ndarray]] = {}
    for g in range(lig_model.ngeom):
        if int(lig_model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mid = lig_model.geom_dataid[g]
        adr = lig_model.mesh_vertadr[mid]
        v = lig_model.mesh_vert[adr : adr + lig_model.mesh_vertnum[mid]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, lig_model.geom_quat[g])
        verts.setdefault(int(lig_model.geom_bodyid[g]), []).append(
            v @ rot.reshape(3, 3).T + lig_model.geom_pos[g]
        )
    for s in lp.LIGAMENTS:
        for a in s.attachments:
            v = np.vstack(verts[lig_model.body(a.body).id])
            d = np.linalg.norm(v - np.asarray(a.pos), axis=1).min()
            assert d < 0.012, (s.name, a.body, d)


def test_slack_lengths_follow_stated_rules(lig_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(lig_model)
    frac = lp.ligament_meta()["engagement_fraction"]
    for s in lp.LIGAMENTS:
        if s.reference_strain is not None:
            expected = lp.reference_slack_length(lig_model, s)
        elif s.group in ("hip", "ankle"):
            sw = s.sweeps[0]
            lo, hi = lig_model.jnt_range[lig_model.joint(sw.joint).id]
            limit = hi if sw.tightens == "+" else lo
            expected = lp.strand_length_at(lig_model, data, s, {sw.joint: frac * limit})
        elif s.group in ("lumbar", "foot"):
            expected = lp.strand_length_at(lig_model, data, s, {})
        else:
            continue
        assert s.slack_length.value == pytest.approx(expected, abs=2e-6), s.name


def test_ligament_tendons_match_mujoco() -> None:
    spec = build_fullbody_v2_spec(
        dataclasses.replace(LIGAMENT_CFG, enable_ligaments=False)
    )
    lp.add_ligament_tendons(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    poses = [
        {},
        {"knee_angle_r": 1.2, "hip_flexion_l": -0.4},
        {"flex_extension": -0.6, "mtp_angle_r": -0.4},
        {"shoulder_elv_r": 1.5, "shoulder_rot_l": -0.8, "ankle_angle_l": 0.4},
    ]
    for pose in poses:
        d.qpos[:] = lp.coupled_qpos(m, pose)
        mujoco.mj_forward(m, d)
        for s in lp.LIGAMENTS:
            t = m.tendon(s.tendon or "lig_" + s.name).id
            assert d.ten_length[t] == pytest.approx(lp.strand_length(m, d, s), abs=1e-9)
            np.testing.assert_allclose(
                m.tendon_lengthspring[t], [0.0, s.slack_length.value]
            )
            assert m.tendon_stiffness[t] == pytest.approx(s.stiffness.value)


@pytest.fixture(scope="module")
def sanity(lig_model: mujoco.MjModel) -> dict[tuple[str, str], lp.SweepResult]:
    return {
        (r.strand, r.joint): r for r in lp.ligament_geometry_sanity(lig_model, n=31)
    }


@pytest.mark.parametrize("group", ["hip", "ankle", "foot", "lumbar"])
def test_slack_in_neutral_stance(sanity: dict, group: str) -> None:
    """Hip capsular ligaments are slack in mid-range (van Arkel et al. 2015);
    ankle, plantar-fascia and lumbar slack lengths are set at or beyond neutral."""
    strands = {s.name for s in lp.LIGAMENTS if s.group == group}
    for (name, _), r in sanity.items():
        if name in strands:
            assert r.neutral_strain <= 1e-4, name


# Strand-joint pairs whose expected tightening direction the geometry does not
# reproduce. They are reported as strict xfails, not dropped.
KNOWN_FLAGGED = {
    (
        "ACL_pl",
        "knee_angle",
    ): "-3% at extension (reference strain) and taut from ~5 deg flexion (to +10%): "
    "tightens in flexion, opposite to the posterolateral bundle",
    (
        "PCL_pm",
        "knee_angle",
    ): "-9.4% at extension; lengthens with flexion (to +1.4% at 90 deg)",
    (
        "PCL_al",
        "knee_angle",
    ): "peaks at +0.8% near 40 deg and is -5.5% at 120 deg on the Rajagopal knee "
    "centre (P1.4): does not tighten in deep flexion",
    (
        "ISFL",
        "hip_adduction",
    ): "estimated attachments; only internal rotation engages it",
    (
        "PFL",
        "hip_flexion",
    ): "estimated attachments; straight line ignores the head wrap",
    (
        "PFL",
        "hip_rotation",
    ): "estimated attachments; straight line ignores the head wrap",
    ("PLL_L1L2", "flex_extension"): "PLL lies near myo_sim's vertebral rotation axis",
    ("PLL_L2L3", "flex_extension"): "PLL lies near myo_sim's vertebral rotation axis",
    (
        "IFL_sup",
        "hip_flexion",
    ): "slack length set at the external-rotation engagement pose (P1.5); extension "
    "lengthens it only 2.8% over the range on these estimated attachments",
    (
        "SGHL",
        "shoulder_elv",
    ): "myo_sim's path lengthens with elevation; slack length set by end-range ER",
    (
        "CHL",
        "shoulder_elv",
    ): "myo_sim's path lengthens with elevation; slack length set by end-range ER",
    (
        "IGHL",
        "shoulder_elv",
    ): "slack length set by end-range ER at 90 deg abduction (P1.5); not taut at full "
    "elevation in neutral rotation",
}


def _directional_cases() -> list:
    cases = []
    for s in lp.LIGAMENTS:
        for sw in s.sweeps:
            if not sw.tightens:
                continue
            base = s.name[:-2] if s.side in ("r", "l") else s.name
            joint = sw.joint[:-2] if sw.joint.endswith(("_r", "_l")) else sw.joint
            reason = KNOWN_FLAGGED.get((base, joint))
            marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
            cases.append(
                pytest.param(s.name, sw.joint, marks=marks, id=f"{s.name}-{sw.joint}")
            )
    return cases


@pytest.mark.parametrize(("strand", "joint"), _directional_cases())
def test_taut_before_joint_limit(sanity: dict, strand: str, joint: str) -> None:
    """Taut at the range end of the anatomically expected direction.

    Directions: hip from van Arkel et al. 2015 and Martin et al. 2008 (JBJS Am
    90:1); ankle from Colville et al. 1990 (Am J Sports Med 18:196); windlass
    from Hicks 1954; lumbar from Adams, Hutton & Stott 1980 (Spine 5:245); IGHL
    from O'Brien et al. 1990 (Am J Sports Med 18:449); glenohumeral ligaments in
    external rotation at the side from O'Connell et al. 1990 (Am J Sports Med
    18:579) and Izumi et al. 2011; knee from Girgis et al.
    1975 and Amis & Dawkins 1991. For hip and ankle strands the first (primary)
    direction also sets the slack length, so that case checks the rule's
    implementation rather than the anatomy (IFL_sup: external rotation sets it).
    """
    assert sanity[(strand, joint)].taut_in_expected_direction


def test_lcl_shortens_with_flexion(sanity: dict) -> None:
    """The LCL shortens with flexion (Girgis et al. 1975)."""
    for side in ("r", "l"):
        lcl = sanity[(f"LCL_{side}", f"knee_angle_{side}")]
        assert lcl.lengths[-1] < lcl.lengths[0]


@pytest.mark.xfail(
    strict=True,
    reason="on the Rajagopal knee centre (P1.4) PCL_al is 1.3 mm shorter at 120 deg "
    "than at extension",
)
def test_pcl_anterolateral_lengthens_with_flexion(sanity: dict) -> None:
    """The PCL anterolateral bundle lengthens with flexion (Girgis et al. 1975)."""
    for side in ("r", "l"):
        pcl = sanity[(f"PCL_al_{side}", f"knee_angle_{side}")]
        assert pcl.lengths[-1] > pcl.lengths[0]
