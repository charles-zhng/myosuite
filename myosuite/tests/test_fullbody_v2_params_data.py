"""Static parameter tables of ``myofullbody_v2``: OpenSim muscles and ligaments."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.core.fullbody_v2.data import opensim_params as op

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

REFS = Path(
    os.environ.get(
        "MYOSUITE_BIOMECH_REFS",
        "$MYOSUITE_BIOMECH_REFS",
    )
)
OSIM = REFS / "opensim_models/rajagopal2016/Rajagopal2016.osim"
needs_refs = pytest.mark.skipif(not OSIM.exists(), reason="biomech_refs not staged")

# Millard2012EquilibriumMuscle class defaults (OpenSim 4.5 API docs) for
# properties the .osim leaves unset.
MILLARD_DEFAULTS = {
    "activation_time_constant": 0.01,
    "deactivation_time_constant": 0.04,
    "fiber_damping": 0.0,
    "ignore_tendon_compliance": "false",
}


@pytest.fixture(scope="module")
def models() -> dict[bool, mujoco.MjModel]:
    return {
        f: build_fullbody_v2_spec(FullbodyV2SpecConfig(enable_fingers=f)).compile()
        for f in (False, True)
    }


@pytest.fixture(scope="module")
def model(models: dict[bool, mujoco.MjModel]) -> mujoco.MjModel:
    return models[False]


def _osim_muscles(path: Path) -> dict[str, dict[str, str]]:
    """Independent stdlib parse of every Millard muscle and the file's defaults."""
    root = ET.parse(path).getroot()
    defaults: dict[str, str] = {}
    for d in root.iter("defaults"):
        for m in d.iter("Millard2012EquilibriumMuscle"):
            defaults = {c.tag: (c.text or "").strip() for c in m}
    out = {}
    for fs in root.iter("ForceSet"):
        for m in fs.iter("Millard2012EquilibriumMuscle"):
            vals = {**MILLARD_DEFAULTS, **defaults}
            vals.update({c.tag: (c.text or "").strip() for c in m})
            out[m.get("name")] = vals
    return out


@needs_refs
def test_leg_params_equal_osim_xml(models: dict[bool, mujoco.MjModel]) -> None:
    osim = _osim_muscles(OSIM)
    assert len(osim) == 80
    keys = {
        "f_max": "max_isometric_force",
        "l_opt": "optimal_fiber_length",
        "l_ts": "tendon_slack_length",
        "alpha_0": "pennation_angle_at_optimal",
        "v_max": "max_contraction_velocity",
        "tau_act": "activation_time_constant",
        "tau_deact": "deactivation_time_constant",
        "fiber_damping": "fiber_damping",
    }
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
def test_table_records_staged_sha256() -> None:
    meta, _ = op.load_source_table("rajagopal2016")
    manifest = json.loads((REFS / "manifest.json").read_text())
    shas = {e["path"]: e["sha256"] for e in manifest["entries"]}
    assert (
        meta["osim_sha256"] == shas["opensim_models/rajagopal2016/Rajagopal2016.osim"]
    )
    assert meta["osim_sha256"] == op.sha256_file(OSIM)
    assert (
        meta["derived_table_sha256"]
        == shas["opensim_models/derived/rajagopal2016/muscle_params.csv"]
    )


@needs_refs
def test_regenerate_reproduces_shipped_table(tmp_path: Path) -> None:
    out = op.regenerate_tables(REFS, tmp_path)
    assert out.read_text() == (op.DATA_DIR / out.name).read_text()
    assert (tmp_path / op.SOURCES_FILE.name).read_text() == op.SOURCES_FILE.read_text()


def test_arm_and_torso_masked_with_reason(models: dict[bool, mujoco.MjModel]) -> None:
    sources = op.load_sources()
    for m in models.values():
        p = op.load_muscle_params(m)
        owners = op.assign_sources(p.names)
        for i, (sid, _) in enumerate(owners):
            if sid in ("mobl_arms", "christophy2012"):
                assert not p.valid[i]
                assert "not_staged" in p.reason[i]
                assert np.isnan(p.f_max[i]) and np.isnan(p.slow_twitch_fraction[i])
            else:
                assert sid == "rajagopal2016" and p.valid[i], p.names[i]
        assert sources["mobl_arms"]["status"] == "not_staged"
        assert sources["christophy2012"]["status"] == "not_staged"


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


def test_compare_with_mujoco_covers_legs(model: mujoco.MjModel) -> None:
    diffs = op.compare_with_mujoco(model)
    assert len(diffs) == 80
    soleus = next(d for d in diffs if d.name == "soleus_r")
    assert soleus.l_opt_ratio == pytest.approx(1.0, abs=1e-3)


def test_supsp_gain_bias_mismatch_is_reported(model: mujoco.MjModel) -> None:
    eq = op.mujoco_equivalent_params(model)
    bad = {eq.names[i] for i in np.flatnonzero(eq.is_muscle & ~eq.gain_bias_consistent)}
    assert bad == {"SUPSP", "SUPSP_l"}


# ---------------------------------------------------------------- ligaments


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


def test_left_right_mirror(model: mujoco.MjModel) -> None:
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
    pr = model.site_pos[model.site("ASI_r").id]
    np.testing.assert_allclose(
        model.site_pos[model.site("ASI_l").id], pr * [1, 1, -1], atol=1e-9
    )
    # The convention matches myo_sim's own mirroring of left bodies and sites.
    for site in ("s_glenohum_s_glenohum-P1_r", "addbrev-P1_r", "soleus-P1_r", "LMAL_r"):
        pr = model.site_pos[model.site(site).id]
        pl = model.site_pos[model.site(site[:-2] + "_l").id]
        np.testing.assert_allclose(pl, pr * [1, 1, -1], atol=1e-9)


def test_left_right_lengths_match(model: mujoco.MjModel) -> None:
    data = mujoco.MjData(model)
    by_name = {s.name: s for s in lp.LIGAMENTS}
    for s in lp.LIGAMENTS:
        if s.side != "r":
            continue
        lft = by_name[s.name[:-2] + "_l"]
        for sw in s.sweeps:
            lo, hi = model.jnt_range[model.joint(sw.joint).id]
            for q in (lo, 0.5 * (lo + hi), hi):
                lr = lp.strand_length_at(model, data, s, {sw.joint: q})
                ll = lp.strand_length_at(model, data, lft, {sw.joint[:-2] + "_l": q})
                assert ll == pytest.approx(lr, abs=1e-6), (s.name, sw.joint, q)


def test_attachments_lie_on_bone(model: mujoco.MjModel) -> None:
    """Every attachment is within 12 mm of a mesh vertex of its body.

    The bound is the vertex spacing of myo_sim's coarse bone meshes plus the
    transfer error of the knee attachments (median 6.3 mm).
    """
    verts: dict[int, list[np.ndarray]] = {}
    for g in range(model.ngeom):
        if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mid = model.geom_dataid[g]
        adr = model.mesh_vertadr[mid]
        v = model.mesh_vert[adr : adr + model.mesh_vertnum[mid]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        verts.setdefault(int(model.geom_bodyid[g]), []).append(
            v @ rot.reshape(3, 3).T + model.geom_pos[g]
        )
    for s in lp.LIGAMENTS:
        for a in s.attachments:
            v = np.vstack(verts[model.body(a.body).id])
            d = np.linalg.norm(v - np.asarray(a.pos), axis=1).min()
            assert d < 0.012, (s.name, a.body, d)


def test_slack_lengths_follow_stated_rules(model: mujoco.MjModel) -> None:
    data = mujoco.MjData(model)
    frac = lp.ligament_meta()["engagement_fraction"]
    for s in lp.LIGAMENTS:
        if s.reference_strain is not None:
            expected = lp.reference_slack_length(model, s)
        elif s.group in ("hip", "ankle"):
            sw = s.sweeps[0]
            lo, hi = model.jnt_range[model.joint(sw.joint).id]
            limit = hi if sw.tightens == "+" else lo
            expected = lp.strand_length_at(model, data, s, {sw.joint: frac * limit})
        elif s.group in ("lumbar", "foot"):
            expected = lp.strand_length_at(model, data, s, {})
        else:
            continue
        assert s.slack_length.value == pytest.approx(expected, abs=2e-6), s.name


def test_ligament_tendons_match_mujoco() -> None:
    spec = build_fullbody_v2_spec(FullbodyV2SpecConfig(enable_ligaments=False))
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
def sanity(model: mujoco.MjModel) -> dict[tuple[str, str], lp.SweepResult]:
    return {(r.strand, r.joint): r for r in lp.ligament_geometry_sanity(model, n=31)}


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
    ): "reference strain -0.03 at extension; coupled 1-DoF knee shortens it",
    ("PCL_pm", "knee_angle"): "lengthens with flexion in the coupled 1-DoF knee",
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


def test_knee_bundle_length_trends(sanity: dict) -> None:
    """The PCL anterolateral bundle lengthens and the LCL shortens with flexion
    (Girgis et al. 1975)."""
    for side in ("r", "l"):
        pcl = sanity[(f"PCL_al_{side}", f"knee_angle_{side}")]
        lcl = sanity[(f"LCL_{side}", f"knee_angle_{side}")]
        assert pcl.lengths[-1] > pcl.lengths[0]
        assert lcl.lengths[-1] < lcl.lengths[0]
