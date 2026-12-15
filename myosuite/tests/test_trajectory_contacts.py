"""Foot contacts and the contact root fit (``myosuite.core.trajectory_contacts``).

The unit tests need no data; one runs the SMPL+H ground step on a two-foot walker
whose stance feet slide and float. The dataset test reads the installed KIT clips.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from myosuite.core import trajectory_contacts as tc

DT = 0.01


@pytest.mark.tier1
def test_clean_runs_drops_blips_and_fills_gaps() -> None:
    x = np.zeros((40, 1), bool)
    x[0:12] = True  # edge stance run, kept
    x[15:17] = True  # 2-frame force spike in swing
    x[20:38] = True
    x[28:30] = False  # 2-frame dropout in stance
    out = tc.clean_runs(x, 5)[:, 0]
    assert out[0:12].all()
    assert not out[12:20].any()
    assert out[20:38].all()
    assert not out[38:].any()


@pytest.mark.tier1
def test_support_share() -> None:
    stance = np.array([[True, True], [True, False], [False, False]])
    load = np.array([[300.0, 100.0], [500.0, 60.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        tc.support_share(stance, load), [[0.75, 0.25], [1.0, 0.0], [0.0, 0.0]]
    )
    np.testing.assert_allclose(
        tc.support_share(stance), [[0.5, 0.5], [1.0, 0.0], [0.0, 0.0]]
    )


@pytest.mark.tier1
@pytest.mark.parametrize("geom", ["sphere", "capsule", "box", "ellipsoid", "cylinder"])
def test_lowest_point_matches_geom_bottom(geom: str) -> None:
    from myosuite.core.retargeting import _geom_bottom

    size = {"sphere": "0.03", "capsule": "0.02 0.05", "box": "0.05 0.02 0.01",
            "ellipsoid": "0.05 0.02 0.03", "cylinder": "0.02 0.05"}[geom]  # fmt: skip
    m = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body pos="0 0 0.5" euler="20 35 -10">
        <freejoint/><geom type="{geom}" size="{size}"/></body></worldbody></mujoco>"""
    )
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    p = d.geom_xpos[0] + d.geom_xmat[0].reshape(3, 3) @ tc.lowest_point(m, d, 0)
    assert p[2] == pytest.approx(_geom_bottom(m, d, 0), abs=1e-9)


@pytest.mark.tier1
def test_smooth_path_follows_consistent_steps() -> None:
    """Steps of a constant-speed path are met exactly (no acceleration to trade
    against); a 0.7 m/s^2 sway is followed to within :data:`SLIP_SD`."""
    n = 200
    t = DT * np.arange(n)
    steps = np.arange(n - 1)
    w = np.full(n - 1, 1.0 / (tc.SLIP_SD * DT))
    walk = 1.2 * t
    got = tc.smooth_path([(w, steps + 1, steps, np.diff(walk))], n, DT, True)
    np.testing.assert_allclose(got, walk, atol=1e-6)
    sway = 0.3 * np.sin(1.5 * t)
    got = tc.smooth_path([(w, steps + 1, steps, np.diff(sway))], n, DT, True)
    assert np.abs(np.diff(got - sway)).max() / DT < tc.SLIP_SD


@pytest.mark.tier1
def test_kinematic_stance_needs_a_slow_point_and_drops_blips() -> None:
    """A foot skimming 2 cm over the floor at 0.4 m/s is not in stance (the old SMPL+H
    rule, under 3 cm and 0.5 m/s, counted it), and a 50 ms slow dip is removed."""
    n = 100
    pts = np.zeros((n, 2, 3))
    pts[:, 0, 0] = 0.4 * DT * np.arange(n)  # left: skims along at 2 cm
    pts[:, 0, 2] = 0.02
    pts[:, 1, 0] = 1.5 * DT * np.arange(n)  # right: swings past, slows for 50 ms
    pts[40:45, 1, 0] = pts[40, 1, 0]
    pts[45:, 1, 0] -= pts[45, 1, 0] - pts[40, 1, 0]
    stance, changed = tc.kinematic_stance(pts, np.zeros(2), DT, 1, 0.03, 0.3, 0.1)
    assert not stance.any()
    assert changed > 0


def _walker() -> mujoco.MjModel:
    leg = """<body name="calcn_{s}" pos="0 {y} -0.48">
      <joint name="x_{s}" type="slide" axis="1 0 0"/>
      <joint name="z_{s}" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.05 0.03 0.02"/>
      <body name="toes_{s}" pos="0.07 0 0"><geom type="box" size="0.02 0.03 0.02"/></body>
    </body>"""
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body name="pelvis" pos="0 0 0.5"><freejoint/>
        <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
        {leg.format(s="l", y=0.1)}{leg.format(s="r", y=-0.1)}
        </body></worldbody></mujoco>"""
    )


def _sliding_walk(
    m: mujoco.MjModel, n: int = 240, speed: float = 1.0, slip: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """A walk whose stance feet slide forward at *slip* and float 1 cm (a root path
    that does not suit the legs), with 60 % stance and double support."""
    t = np.arange(n)
    stance = np.stack([(t % 100) < 60, ((t + 50) % 100) < 60], axis=1)
    qpos = np.tile(m.qpos0, (n, 1))
    qpos[:, 0] = speed * DT * t
    swing_speed = (speed - 0.6 * slip) / 0.4
    for s in range(2):
        on = stance[:, s]
        phase = np.zeros(n)
        for a, b in zip(*_runs(~on)):
            phase[a:b] = (np.arange(a, b) - a + 0.5) / (b - a)
        v = np.where(on, slip, 2 * swing_speed * np.sin(np.pi * phase) ** 2)
        qpos[:, 7 + 2 * s] = np.cumsum(v) * DT - qpos[:, 0]
        qpos[:, 8 + 2 * s] = 0.01 + np.where(on, 0.0, 0.04 * np.sin(np.pi * phase))
    return qpos, stance


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.r_[0, mask.astype(int), 0]
    return np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)


MTP = np.array([0.15, 0.0, 0.02])
"""MTP axis of :func:`_heel_rise_feet` relative to the root [m] (its radius above the floor)."""


def _heel_rise_feet() -> mujoco.MjModel:
    """Feet hinged at the MTP axis, with the metatarsal-head capsule of
    ``fix_forefoot_contacts`` (concentric with the axis, carried by the toes, on the
    floor) and toes
    whose sole is 1 mm above it."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import metatarsal_head_geom

    x, _, r = MTP
    leg = f"""<body name="calcn_{{s}}" pos="{x} {{y}} {r}">
      <joint name="rise_{{s}}" axis="0 1 0"/>
      <geom type="sphere" size="0.03" pos="-{x} 0 0.011"/>
      <body name="toes_{{s}}"><joint name="mtp_{{s}}" axis="0 1 0"/>
        <geom name="{metatarsal_head_geom("{s}")}" type="capsule" size="{r}"
          fromto="0 -0.03 0 0 0.03 0"/>
        <geom type="capsule" size="0.01" fromto="0.01 0 -0.009 0.06 0 -0.009"/></body>
    </body>"""
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body name="pelvis"><freejoint/>
        <geom type="sphere" size="0.05" pos="0 0 0.5" contype="0" conaffinity="0"/>
        {leg.format(s="l", y=0.1)}{leg.format(s="r", y=-0.1)}
        </body></worldbody></mujoco>"""
    )


@pytest.mark.tier1
def test_heel_rise_over_still_toes_is_not_slip() -> None:
    """The heel rises 0.6 rad over flat, still toes: the metatarsal-head capsule turns
    in place on the MTP axis, the plantar plate under the heads stays with the toes
    (``fix_forefoot_contacts``: the capsule "stays there while the heel rises over
    flat toes"), so the foot does not slide and the contact fit keeps the root."""
    m = _heel_rise_feet()
    n = 31
    qpos = np.tile(m.qpos0, (n, 1))
    rise = np.linspace(0.0, 0.6, n)
    for s in "lr":
        qpos[:, m.jnt_qposadr[m.joint(f"rise_{s}").id]] = rise
        qpos[:, m.jnt_qposadr[m.joint(f"mtp_{s}").id]] = -rise
    height, disp = tc.foot_contacts(m, qpos)
    np.testing.assert_allclose(height, 0.0, atol=1e-9)
    slip = np.linalg.norm(disp[..., :2], axis=-1) / DT
    assert slip.max() < 1e-6, f"apparent slip {slip.max():.4f} m/s"
    support = np.tile([0.5, 0.5], (n, 1))
    fitted = tc.fit_root_to_contacts(m, qpos, support, 0, DT)
    assert np.abs(fitted[:, :2] - qpos[:, :2]).max() < 1e-6


@pytest.mark.tier1
def test_smplh_ground_step_plants_the_stance_feet() -> None:
    """The SMPL+H ground step keeps the stance feet still on the floor and the joint
    angles as they were. The earlier step only shifted the root height, so the feet
    kept sliding at 5 cm/s."""
    from myosuite.biomechanics import retarget as rt
    from myosuite.biomechanics import retarget_smplh as rs

    m = _walker()
    qpos, stance = _sliding_walk(m)
    n = len(qpos)
    assert tc.contact_kinematics(m, qpos, stance, DT)["stance_slip_mps_median"] > 0.04
    src = rs.SMPLHSource(rs.SMPLH_MYOFULLBODY, None, "")
    src._last = {"floor": 0.0, "s_root": 1.0, "contact": stance, "gender": "neutral",
                 "frames_source": n, "edge_ratio": {}, "stance_frames_changed_by_cleaning": 0,
                 "knee_flexion": {"l": np.zeros(n), "r": np.zeros(n)}}  # fmt: skip
    ik = SimpleNamespace(model=m, lmap=rt.LandmarkMap("", "", (), feet=tc.FOOT_BODIES))
    targets = rt.ClipTargets(1.0 / DT, np.zeros((n, 1, 3)), np.zeros((n, 1, 4)),
                             qpos[0], stance)  # fmt: skip
    out, moved, _ = src.finish(ik, targets, qpos)
    k = tc.contact_kinematics(m, out, stance, DT)
    assert k["stance_slip_mps_median"] < 1e-3, k
    assert k["stance_float_mm_median"] < 0.5, k
    assert k["penetration_mm"] < 0.5, k
    np.testing.assert_array_equal(out[:, 3:], qpos[:, 3:])
    np.testing.assert_allclose(moved.pos[:, 0], out[:, :3] - qpos[:, :3], atol=1e-12)


@pytest.mark.tier1
def test_smplh_clip_records_the_gait_events_of_its_stance(tmp_path: Path) -> None:
    """An SMPL+H clip records the heel strikes (first stance frame) and toe-offs (first
    swing frame) of the stance its ground step plants, in clip time, so
    ``motion.foot_contact`` gives the contact reward that stance instead of -1."""
    from myosuite.biomechanics import retarget as rt
    from myosuite.biomechanics import retarget_smplh as rs
    from myosuite.envs.myo.tasks.mimic.tracking.motion import foot_contact

    m = _walker()
    qpos, stance = _sliding_walk(m)
    n = len(qpos)
    src = rs.SMPLHSource(rs.SMPLH_MYOFULLBODY, None, "")
    src._last = {"floor": 0.0, "s_root": 1.0, "contact": stance, "gender": "neutral",
                 "frames_source": n, "edge_ratio": {}, "stance_frames_changed_by_cleaning": 0,
                 "knee_flexion": {"l": np.zeros(n), "r": np.zeros(n)}}  # fmt: skip
    ik = SimpleNamespace(model=m, lmap=rt.LandmarkMap("", "", (), feet=tc.FOOT_BODIES))
    targets = rt.ClipTargets(1.0 / DT, np.zeros((n, 1, 3)), np.zeros((n, 1, 4)),
                             qpos[0], stance)  # fmt: skip
    out, _, meta = src.finish(ik, targets, qpos)
    assert "gait_events_s" in meta, sorted(meta)
    assert meta["gait_event_source"]
    ev = meta["gait_events_s"]
    for s, side in enumerate(("left", "right")):
        on, off = _runs(stance[:, s])
        assert ev[f"{side}_heel_strike"] == pytest.approx(DT * on[on > 0])
        assert ev[f"{side}_toe_off"] == pytest.approx(DT * off[off < n])
    path = tmp_path / "clip.npz"
    rt.save_refit(path, m, out, 1.0 / DT, meta)
    flags = foot_contact(str(path), m, n, DT)
    np.testing.assert_array_equal(flags, stance.astype(float))


def _zeni_midstance(m: mujoco.MjModel, qpos: np.ndarray, dt: float) -> np.ndarray:
    """20-80 % of each stance phase, heel strike and toe-off where the calcaneus is
    furthest ahead of and behind the pelvis (Zeni et al. 2008)."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks

    d = mujoco.MjData(m)
    ids = [m.body(b).id for b in ("pelvis", "calcn_l", "calcn_r")]
    pos = np.empty((len(qpos), 3, 2))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        pos[t] = d.xpos[ids, :2]
    vel = uniform_filter1d(np.gradient(pos[:, 0], dt, axis=0), int(0.5 / dt), axis=0)
    u = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    mid = np.zeros((len(qpos), 2), bool)
    for s in range(2):
        f = np.einsum("ti,ti->t", pos[:, 1 + s] - pos[:, 0], u)
        hs, _ = find_peaks(f, distance=int(0.35 / dt), prominence=0.1)
        to, _ = find_peaks(-f, distance=int(0.35 / dt), prominence=0.1)
        for a in hs:
            b = to[to > a]
            if len(b):
                mid[a + int(0.2 * (b[0] - a)) : a + int(0.8 * (b[0] - a)), s] = True
    return mid


KIT_CLIPS = "clips/kit"


@pytest.mark.tier2
@pytest.mark.biomech_refs(KIT_CLIPS)
def test_kit_clips_keep_the_midstance_feet_still() -> None:
    """The installed KIT clips fitted to myofullbody_v2_rigid: in mid-stance (kinematic
    events) the lowest point of the stance foot moves at under 0.5 cm/s in the median
    clip and under 2.5 cm/s in every clip (the two running clips keep 1-2 cm/s). The
    clips grounded by root height alone slide at 1-6 cm/s (median clip 3 cm/s)."""
    from myosuite.biomechanics.retarget import read_refit_meta
    from myosuite.core.fullbody_v2 import reference_data as rd
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        kinematic_fingerprint,
        resolve_model,
    )

    body = resolve_model("myofullbody_v2_rigid")
    m = compiled_body(body)
    fingerprint = kinematic_fingerprint(body)
    clips = [
        p for p in sorted(Path(rd.biomech_refs_path(KIT_CLIPS)).rglob("*.npz"))
        if (read_refit_meta(p) or {}).get("model_fingerprint") == fingerprint
    ]  # fmt: skip
    assert len(clips) == 16, [str(p) for p in clips]
    slip = {}
    for p in clips:
        with np.load(p, allow_pickle=False) as f:
            qpos, dt = f["qpos"], 1.0 / float(f["frequency"])
        mid = _zeni_midstance(m, qpos, dt)
        _, disp = tc.foot_contacts(m, qpos)
        v = np.linalg.norm(disp[..., :2], axis=-1) / dt
        slip[str(p.relative_to(rd.biomech_refs_path(KIT_CLIPS)))] = float(
            np.median(v[mid[:-1] & mid[1:]])
        )
    report = json.dumps(slip, indent=1)
    assert np.median(list(slip.values())) < 0.005, report
    assert max(slip.values()) < 0.025, report
