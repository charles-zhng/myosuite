"""Gastrocnemius knee moment arms of the v2 bodies against measured moment arms.

Sources (knee flexion moment arm, mm):

* Chen & Franklin 2025 (Ann Biomed Eng 53:1757; data doi:10.6084/m9.figshare.26018563, CC BY 4.0),
  the compilation's medial and lateral gastrocnemius curves: Buford et al. 1997 (IEEE Trans Rehabil
  Eng 5:367; tendon excursion, 15 cadaver knees), Spoor & van Leeuwen 1992 (tendon excursion and
  centre of rotation, cadavers) and Wretenberg et al. 1996 (MRI, young men and women). Three
  independent studies cover 10-60 deg, so the per-angle range of their curves gates.
* At full extension only Wretenberg covers 0 deg; there the bound is the range Cleather, Southgate &
  Bull 2015 (J Theor Biol 365:217, Table 2) tabulate for Buford, Visser et al. 1990 and Wretenberg,
  12-42 mm (as in ``test_fullbody_v2_calf_anatomy.py``).

Achilles moment arm bounds are those of ``test_fullbody_v2_calf_anatomy.py`` (Holzer et al. 2020's
fits of four studies).
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

KNEE = "Knee extension(-)/flexion(+)"
ANKLE = "Ankle plantar(-)/dorsi(+)flexion"
HEADS = {"gasmed": "Gastrocnemius medialis", "gaslat": "Gastrocnemius lateralis"}
BODIES = ("elastic", "default")
FIX = True
"""Whether the bodies under test have ``fix_gastrocnemius_condyles``."""

GASTROC_KNEE_ARM_AT_EXTENSION_MM = (12.0, 42.0)
"""Smallest and largest gastrocnemius knee flexion moment arm of Buford, Visser and Wretenberg [mm]."""
GATED_KNEE_DEG = np.arange(10.0, 61.0, 10.0)
"""Knee angles covered by all three studies' curves [deg]."""
ACHILLES_ARM_MM = {-20.0: (35.9, 56.4), 0.0: (35.3, 52.6), 10.0: (34.8, 49.2)}
"""Ankle angle [deg, dorsiflexion +] -> smallest and largest Achilles moment arm of the sources [mm]."""


LEG_SCALE = 1.1
"""Uniform scale of both femurs and tibiae of the scaled body."""
SCALED_BODIES = {
    f"{seg}_{s}": LEG_SCALE for seg in ("femur", "tibia") for s in ("r", "l")
}


def _config(body: str, fix: bool = FIX):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    if body == "elastic":
        cfg = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    elif body == "elastic_scaled":
        cfg = FullbodyV2SpecConfig.rigid(
            enable_elastic_muscles=True, scales=SCALED_BODIES
        )
    else:
        cfg = FullbodyV2SpecConfig()
    return dataclasses.replace(cfg, fix_gastrocnemius_condyles=fix)


@cache
def _model(body: str, fix: bool = FIX):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(_config(body, fix)))


@cache
def _probe(body: str, fix: bool = FIX):  # noqa: ANN202
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415

    return mar.MomentArmProbe(_model(body, fix))


@cache
def _measured(head: str) -> dict[str, np.ndarray]:
    """Per study, the measured curve(s) of *head* interpolated on :data:`GATED_KNEE_DEG`."""
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    out: dict[str, list[np.ndarray]] = {}
    for c in mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV):
        if c.muscle != HEADS[head] or c.primary_dof != KNEE or c.swept != "primary":
            continue
        x, idx = np.unique(c.primary_deg, return_index=True)
        y = np.where(
            (GATED_KNEE_DEG >= x[0]) & (GATED_KNEE_DEG <= x[-1]),
            np.interp(GATED_KNEE_DEG, x, c.value_mm[idx]),
            np.nan,
        )
        out.setdefault(c.reference, []).append(y)
    return {k: np.vstack(v) for k, v in out.items()}


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
def test_gastrocnemius_knee_arm_at_extension_within_published_range(
    body: str, head: str
) -> None:
    r = float(_probe(body).moment_arms((head,), KNEE, np.array([0.0]))[0, 0])
    lo, hi = GASTROC_KNEE_ARM_AT_EXTENSION_MM
    assert lo <= r <= hi, (body, head, round(r, 1))


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
def test_gastrocnemius_knee_arm_within_the_measured_studies(
    body: str, head: str
) -> None:
    """At 10-60 deg the arm lies within the range of Buford, Spoor & van Leeuwen and Wretenberg."""
    studies = _measured(head)
    assert len(studies) >= 3
    vals = np.vstack(list(studies.values()))
    lo, hi = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
    r = _probe(body).moment_arms((head,), KNEE, GATED_KNEE_DEG)[:, 0]
    out = (r < lo) | (r > hi)
    assert not out.any(), {
        float(a): (round(float(m), 1), round(float(a_lo), 1), round(float(a_hi), 1))
        for a, m, a_lo, a_hi in zip(GATED_KNEE_DEG[out], r[out], lo[out], hi[out])
    }


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
@pytest.mark.parametrize("ankle_deg", sorted(ACHILLES_ARM_MM))
def test_gastrocnemius_ankle_arm_within_measured_achilles_arm(
    body: str, head: str, ankle_deg: float
) -> None:
    r = -float(_probe(body).moment_arms((head,), ANKLE, np.array([ankle_deg]))[0, 0])
    lo, hi = ACHILLES_ARM_MM[ankle_deg]
    assert lo <= r <= hi, (body, head, ankle_deg, round(r, 1))


OPEN_DEFECTS = {
    "Semimembranosus": (
        np.arange(40.0, 71.0, 10.0),
        "semimembranosus knee arm 45.0/46.2/46.0/44.5 mm at 40/50/60/70 deg, above every "
        "tendon-excursion study (Spoor & van Leeuwen, Arnold 2000, Buford, Sobczak; max "
        "40.7/40.1/39.5/38.3 mm); not fixed: the insertion lies 4 mm off the tibia mesh about "
        "12 mm below the posterior plateau (LaPrade 2007: 11.6, 5-16 mm), the SM_at_condyles "
        "wrap acts only below 20 deg, and a pure-hinge knee still gives a 42.1 mm peak",
    ),
    "Biceps femoris (long)": (
        np.arange(10.0, 81.0, 10.0),
        "biceps femoris long head knee arm 30.5-36.8 mm at 10-80 deg, above every "
        "tendon-excursion study (Spoor & van Leeuwen, Buford, Visser; max 20.5-30.5 mm); "
        "not fixed: the insertion lies 3 mm off the fibula mesh, the tibial via point lowers "
        "the arm, and a pure-hinge knee gives a 41.9 mm peak",
    ),
    "Patellar tendon": (
        np.arange(80.0, 101.0, 10.0),
        "quadriceps knee extension arm -24.1/-20.1/-19.4 mm at 80/90/100 deg, smaller than "
        "every tendon-excursion study (Buford, Marshall, Kubo, Son; -26.3 to -39.3 mm); "
        "the patellar mechanism (Rajagopal's patella kinematics), not fixed: the tibial "
        "kinematics change it by under 1 mm at 90 deg, the patellar-tendon line arm is -38.8 mm "
        "(in vivo -41 +/- 6), so the excursion arm is 0.52 of it against Huberti 1984's force "
        "ratio of 0.7",
    ),
}
"""Measured knee arm defects this round leaves: the angles where at least three
tendon-excursion studies cover the curve, and the measured gap."""


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize(
    "muscle",
    [
        pytest.param(m, marks=pytest.mark.xfail(strict=True, reason=OPEN_DEFECTS[m][1]))
        for m in OPEN_DEFECTS
    ],
)
def test_knee_arm_within_the_tendon_excursion_studies(body: str, muscle: str) -> None:
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    grid = OPEN_DEFECTS[muscle][0]
    vals, refs = [], []
    for c in mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV):
        if c.muscle != muscle or c.primary_dof != KNEE or c.swept != "primary":
            continue
        if not c.method.startswith("TE"):
            continue
        x, idx = np.unique(c.primary_deg, return_index=True)
        y = np.where(
            (grid >= x[0]) & (grid <= x[-1]),
            np.interp(grid, x, c.value_mm[idx]),
            np.nan,
        )
        vals.append(y)
        refs.append(np.where(np.isfinite(y), c.reference, ""))
    refs = np.array(refs)
    assert all(len(set(refs[:, i]) - {""}) >= 3 for i in range(grid.size))
    lo, hi = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
    probe = _probe(body)
    match = mar.MUSCLE_MAP[muscle]
    r = mar.weighted_mean(
        probe.moment_arms(match.muscles, KNEE, grid), probe.peak_forces(match.muscles)
    )
    assert np.all((r >= lo) & (r <= hi)), (r.round(1), lo.round(1), hi.round(1))


GASTROC = [f"{h}_{s}" for s in ("r", "l") for h in sorted(HEADS)]


@pytest.mark.parametrize("body", (*BODIES, "elastic_scaled"))
def test_fibre_length_at_the_slack_posture_is_kept(body: str) -> None:
    """The slack re-solve keeps l_opt and the fibre length at Arnold et al.'s posture."""
    from myosuite.core.fullbody_v2 import knee_geometry as kg  # noqa: PLC0415

    off, on = _model(body, False), _model(body, True)
    ids = [off.actuator(n).id for n in GASTROC]
    np.testing.assert_array_equal(
        on.actuator_gainprm[ids, 1], off.actuator_gainprm[ids, 1]
    )
    fibre_off = kg.slack_posture_lengths(off, GASTROC) - off.actuator_gainprm[ids, 2]
    fibre_on = kg.slack_posture_lengths(on, GASTROC) - on.actuator_gainprm[ids, 2]
    np.testing.assert_allclose(fibre_on, fibre_off, rtol=0, atol=1e-9)
    assert np.all(on.actuator_gainprm[ids, 2] < off.actuator_gainprm[ids, 2] - 4e-3)


@pytest.mark.parametrize("body", BODIES)
def test_other_muscles_untouched(body: str) -> None:
    from myosuite.core.fullbody_v2 import knee_geometry as kg  # noqa: PLC0415

    off, on = _model(body, False), _model(body, True)
    others = [
        off.actuator(i).name
        for i in range(off.nu)
        if off.actuator(i).name not in GASTROC
    ]
    ids = [off.actuator(n).id for n in others]
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(
            getattr(on, field)[ids], getattr(off, field)[ids], err_msg=field
        )
    np.testing.assert_allclose(
        kg.slack_posture_lengths(on, others),
        kg.slack_posture_lengths(off, others),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("body", ("elastic", "elastic_scaled"))
def test_left_and_right_paths_match(body: str) -> None:
    import mujoco  # noqa: PLC0415

    from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos  # noqa: PLC0415

    model = _model(body, True)
    data = mujoco.MjData(model)
    for knee in np.radians([0.0, 30.0, 60.0, 90.0, 120.0]):
        data.qpos[:] = coupled_qpos(model, {"knee_angle_r": knee, "knee_angle_l": knee})
        mujoco.mj_fwdPosition(model, data)
        for h in HEADS:
            r, left = (
                data.actuator_length[model.actuator(f"{h}_{s}").id] for s in ("r", "l")
            )
            assert r == pytest.approx(left, abs=1e-9), (h, knee)


def test_condyle_cylinder_follows_the_scaled_femur() -> None:
    from myosuite.core.fullbody_v2 import knee_geometry as kg  # noqa: PLC0415

    ref, scaled = _model("elastic", True), _model("elastic_scaled", True)
    for h in HEADS:
        for s in ("r", "l"):
            g = kg.geom_name(h, s)
            assert scaled.geom(g).size[0] == pytest.approx(
                LEG_SCALE * ref.geom(g).size[0], rel=1e-3
            )
    r = _probe("elastic_scaled", True).moment_arms(
        tuple(sorted(HEADS)), KNEE, np.array([0.0])
    )[0]
    lo, hi = GASTROC_KNEE_ARM_AT_EXTENSION_MM
    assert np.all((r >= lo) & (r <= hi)), r.round(1)


@pytest.mark.parametrize("body", BODIES)
def test_pass_is_idempotent(body: str) -> None:
    """A second run leaves a spec whose heads are already on the condyles unchanged."""
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import knee_geometry as kg  # noqa: PLC0415

    cfg = _config(body, True)
    spec = build_fullbody_v2_spec(cfg)
    once = spec.to_xml()
    assert kg.apply(spec, cfg).to_xml() == once


@pytest.mark.parametrize("body", BODIES)
def test_mirrored_heads_get_the_same_parameters(body: str) -> None:
    model = _model(body, True)
    for h in HEADS:
        r, left = (model.actuator(f"{h}_{s}").id for s in ("r", "l"))
        for field in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
            arr = getattr(model, field)
            np.testing.assert_array_equal(arr[r], arr[left], err_msg=(h, field))


def _earlier_pass_cases() -> list:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return [
        pytest.param(
            "elastic_muscles", FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
        ),
        pytest.param(
            "leg_architecture",
            FullbodyV2SpecConfig.rigid(enable_opensim_leg_architecture=True),
        ),
        pytest.param(
            "scapula_glide",
            FullbodyV2SpecConfig(
                enable_scapula_glide=True,
                scapula_glide_mode="spring",
                scapula_thorax_constraint="contact",
            ),
        ),
    ]


@pytest.mark.parametrize(("module", "base"), _earlier_pass_cases())
def test_earlier_pass_reapplied_keeps_the_condyle_slack(module: str, base) -> None:  # noqa: ANN001
    """Re-running a pass that writes tendon slack from its sources (or re-creates tendons) on a
    built spec keeps the gastrocnemius slack shift."""
    import importlib  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cfg = dataclasses.replace(base, fix_gastrocnemius_condyles=True)
    once = em.compile_spec(build_fullbody_v2_spec(cfg))
    again = importlib.import_module(f"myosuite.core.fullbody_v2.{module}").apply(
        build_fullbody_v2_spec(cfg), cfg
    )
    twice = em.compile_spec(again)
    ids = [once.actuator(n).id for n in GASTROC]
    for field in ("actuator_gainprm", "actuator_lengthrange"):
        np.testing.assert_allclose(
            getattr(twice, field)[ids],
            getattr(once, field)[ids],
            rtol=1e-12,
            atol=1e-15,
            err_msg=field,
        )
