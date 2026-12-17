# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The toe (MTP) axis and the midfoot of myofullbody_v2 against bone-level measurements.

* Toe axis. The first MTP's rotation axis passes through the first metatarsal head: in
  cadavers its instant centres stay in the head through flexion and extension
  (Shereff, Bejjani & Kummer 1986, J Bone Joint Surg Am 68:392, as cited in World J
  Orthop 2025, 16:102506), and in walking the proximal phalanx turns about the first
  metatarsal on an axis a few millimetres from the head's centre (biplanar
  videoradiography, 7 adults, 1.6 m/s; Welte et al. 2023, Front Bioeng Biotechnol
  11:1155439, CC0 data). The model's head is a sphere fitted to the distal 20 mm of the
  ``r_foot`` mesh's medial ray.
* Midfoot. From maximum arch flattening to push-off the arch recoils: the first
  metatarsal plantarflexes on the calcaneus (Welte, bones) and the midfoot segment on
  the rearfoot (Sanchis-Sales et al. 2024, Sci Data 11:1307, skin markers, 70 men,
  angles from relaxed standing). A rigid hindfoot-to-metatarsal segment cannot follow.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

WELTE = "foot/welte2023/archives/arch_recoil_data.mat"
SANCHIS = "foot/sanchis_sales2024/archives/DATA.mat"
MEDIAL_RAY_Z = (-0.045, -0.011)
"""Right-foot ``calcn`` z band [m] of the first metatarsal in the ``r_foot`` mesh."""
HEAD_DEPTH = 0.02
"""Distal depth [m] of the medial ray fitted as the first metatarsal head."""


AXIS_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="myo_sim's MTP axis lies 21.3 mm from the centre of the first metatarsal "
    "head (radius 10.3 mm), outside it; Shereff et al. 1986 put the centre of rotation "
    "inside the head and Welte et al. 2023's walking axes lie at most 4.0 mm from it "
    "(fixed by fix_toe_axis, on in the default since 2026-12-16)",
)
AXIS_BODIES = [
    pytest.param({"fix_toe_axis": False}, id="myo_sim_axis", marks=AXIS_DEFECT),
    pytest.param({}, id="default"),
]
MIDFOOT_BODIES = [
    pytest.param(
        {},
        id="default",
        marks=pytest.mark.xfail(
            strict=True,
            reason="the default foot is rigid from heel to metatarsal heads (no midfoot "
            "joint), against 7.8 deg peak midtarsal flattening and 10.9 deg recoil to "
            "3.1 deg above standing at toe-off (Sanchis-Sales, 70 men) and 13.9 deg "
            "recoil from maximum flattening to maximum MTP dorsiflexion (Welte, n = 7)",
        ),
    ),
    pytest.param({"enable_midfoot": True}, id="enable_midfoot"),
]


@functools.cache
def _model_of(fields: tuple[tuple[str, bool], ...]) -> mujoco.MjModel:
    return compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig(**dict(fields))))


def _model(**fields: bool) -> mujoco.MjModel:
    return _model_of(tuple(sorted(fields.items())))


def _sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.c_[2.0 * points, np.ones(len(points))]
    x = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def first_metatarsal_head(model: mujoco.MjModel) -> tuple[np.ndarray, float]:
    """Centre (``calcn_r`` frame) and radius [m] of the model's first metatarsal head."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import geom_vertices

    v = geom_vertices(model, "foot_r")
    ray = v[(v[:, 2] > MEDIAL_RAY_Z[0]) & (v[:, 2] < MEDIAL_RAY_Z[1])]
    return _sphere(ray[ray[:, 0] > ray[:, 0].max() - HEAD_DEPTH])


def toe_axis_offset(model: mujoco.MjModel) -> tuple[float, float]:
    """Distance [m] of the right MTP axis from the first metatarsal head's centre, and the head radius."""
    toes = model.body("toes_r")
    if model.body(int(toes.parentid[0])).name != "calcn_r":
        raise ValueError("toes_r is not on calcn_r")
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, toes.quat)
    j = model.joint("mtp_angle_r")
    point = toes.pos + rot.reshape(3, 3) @ j.pos
    axis = rot.reshape(3, 3) @ j.axis
    axis = axis / np.linalg.norm(axis)
    centre, radius = first_metatarsal_head(model)
    v = centre - point
    return float(np.linalg.norm(v - (v @ axis) * axis)), radius


@functools.cache
def _welte_offsets() -> np.ndarray:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.integrations import welte2023 as w

    trials, subjects = w.load(biomech_refs_path(WELTE))
    return np.array(
        [
            w.mtp_axis_offset(t, subjects[t.subject])[0]
            for t in trials
            if t.condition == "walk"
        ]
    )


@pytest.mark.parametrize("fields", AXIS_BODIES)
def test_toe_axis_lies_in_the_first_metatarsal_head(fields: dict[str, bool]) -> None:
    """Shereff et al. 1986: the first MTP turns about a centre inside its metatarsal head."""
    d, r = toe_axis_offset(_model(**fields))
    print(
        f"MTP axis {1e3 * d:.1f} mm from the MT1 head centre, head radius {1e3 * r:.1f} mm"
    )
    assert d < r


@pytest.mark.biomech_refs(WELTE)
@pytest.mark.parametrize("fields", AXIS_BODIES)
def test_toe_axis_is_as_close_to_the_head_centre_as_in_walking(
    fields: dict[str, bool],
) -> None:
    """Welte et al. 2023: no farther from the head's centre than any walking subject's axis."""
    measured = 1e-3 * _welte_offsets()
    d, _ = toe_axis_offset(_model(**fields))
    print(
        f"model {1e3 * d:.1f} mm; walking {1e3 * measured.mean():.1f} +- "
        f"{1e3 * measured.std(ddof=1):.1f} mm, max {1e3 * measured.max():.1f} (n = {len(measured)})"
    )
    assert d <= measured.max()


@functools.cache
def _arch_recoil() -> dict[str, float]:
    """Late-stance arch motion [deg]: Welte's recoil, Sanchis-Sales' peak flattening and end raise."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.integrations import sanchis_sales2024 as ss
    from myosuite.integrations import welte2023 as w

    trials, _ = w.load(biomech_refs_path(WELTE))
    recoil = [
        t.angles["DP_calmet"][t.tracked[0]] - t.angles["DP_calmet"][t.tracked[-1]]
        for t in trials
        if t.condition == "walk"
    ]
    mt = np.array(
        [
            np.mean([t.curves["R_MT_DF"] for t in p.trials], axis=0)
            for p in ss.load(biomech_refs_path(SANCHIS))
        ]
    )
    return {
        "welte_recoil": float(np.mean(recoil)),
        "ss_recoil": float(np.mean(mt.max(axis=1) - mt[:, -1])),
        "ss_flattening": float(np.mean(mt.max(axis=1))),
        "ss_end_raise": float(np.mean(-mt[:, -1])),
    }


@pytest.mark.biomech_refs(WELTE, SANCHIS)
@pytest.mark.parametrize("fields", MIDFOOT_BODIES)
def test_midfoot_follows_the_late_stance_arch_recoil(fields: dict[str, bool]) -> None:
    """A midfoot hinge whose range spans the measured flattening and recoil.

    Midfoot angle positive is arch rise (``midfoot_angle``); Sanchis-Sales' midtarsal
    dorsiflexion (arch drop) is its negative.
    """
    ref = _arch_recoil()
    print({k: round(v, 1) for k, v in ref.items()})
    model = _model(**fields)
    try:
        lo, hi = np.degrees(model.joint("midfoot_angle_r").range)
    except KeyError:
        lo = hi = 0.0
    print(f"model midfoot range {lo:.1f} .. {hi:.1f} deg")
    assert lo <= -ref["ss_flattening"]
    assert hi >= ref["ss_end_raise"]
    assert hi - lo >= max(ref["welte_recoil"], ref["ss_recoil"])


@pytest.mark.biomech_refs(WELTE)
def test_welte_reader_reproduces_the_deposit_angles() -> None:
    """The reader's frames give the deposit's own arch and MTP angles on every tracked frame."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.integrations import welte2023 as w

    trials, subjects = w.load(biomech_refs_path(WELTE))
    assert len(trials) == 14 and len(subjects) == 7
    for t in trials:
        s = subjects[t.subject]
        assert t.tracked[0] == t.key_frames["max_archFlat"]
        assert t.tracked[-1] == t.key_frames["max_mtpDP"]
        for name, (p, d) in {
            "DP_calmet": ("cal", "mt1"),
            "DP_mt1ph1": ("mt1", "ph1"),
        }.items():
            a = w.sagittal_angle(t, s, p, d)[t.tracked]
            np.testing.assert_allclose(a, t.angles[name][t.tracked], atol=1e-9)


@pytest.mark.biomech_refs(SANCHIS)
def test_sanchis_sales_reader_shapes() -> None:
    """70 participants x 5 trials x 100 frames; pressure regions add up to the whole print."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.integrations import sanchis_sales2024 as ss

    parts = ss.load(biomech_refs_path(SANCHIS))
    assert len(parts) == 70
    assert {p.fpi_class for p in parts} == {0, 1, 2}
    t = parts[0].trials[0]
    assert all(v.shape == (100,) for v in t.curves.values())
    loads, toe = ss.region_loads(t.pressure)
    np.testing.assert_allclose(loads.sum(axis=1), t.pressure.sum(axis=(0, 1)))
    assert 0.7 < toe < 0.95
