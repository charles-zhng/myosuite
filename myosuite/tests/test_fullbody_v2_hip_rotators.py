"""Deep lateral hip rotators of ``myofullbody_v2`` against measured anatomy (gating only).

* Volume share of the obturators with the gemelli in the leg's summed ``F0 L0``: within
  2 SD of either MRI study (Riem 2026 Table S1 and Handsfield 2014 as reprinted there).
* Rotation moment arm of obturator internus at 90 deg hip flexion and of piriformis at 0
  and 90 deg: within 2 SD of Delp et al. 1999 Table 1 (4 cadavers), where Vaarbakken et
  al. 2014 (3 cadavers, Chen & Franklin 2025's digitisation) agrees.
* Isometric external-rotation strength sitting (hip and knee 90 deg): within 2 SD of
  Goncalves et al. 2021 (Biodex, 20 adults) or Uritani et al. 2012 (Biodex, backrest
  85 deg, 20 adults), scaled to the reference male by body mass x height.

The bodies are built from explicit options (:func:`_config`), the uncalibrated elastic
body (gating) and the calf-elastic body with the toe corrections (the coming default).
"""

from __future__ import annotations

from functools import cache

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

ROTATORS: dict[str, bool] = {}
"""Option under test, added to every body below (none yet)."""

BODIES = ("v2_elastic", "calf_elastic_toe")

REF_MASS_KG, REF_HEIGHT_M = 84.3, 1.70
"""``ref_male`` of the strength variants (built model mass; Rajagopal 2016 stature)."""

ER_SITTING = {
    "goncalves2021": (50.0, 13.0, 69.9, 1.70, 90.0),
    "uritani2012": (43.4, 13.8, 60.3, 1.65, 85.0),
}
"""External-rotation torque, mean and SD [N m], sample mass [kg] and height [m], hip
flexion [deg]: Goncalves et al. 2021 Table 2 (Biodex, session 1); Uritani et al. 2012
Table 2 (backrest 85 deg, mean of both legs)."""

ROTATOR_PCT = {
    "obturator internus + gemelli": ((0.29 + 0.25, np.hypot(0.06, 0.05)), (0.38 + 0.23, np.hypot(0.09, 0.07))),
    "obturator externus": ((0.64, 0.10), (0.76, 0.16)),
}  # fmt: skip
"""Lower-limb volume fraction [%], mean and SD, of Riem 2026 Table S1 and of Handsfield
2014 as reprinted there; obturator internus and gemelli summed (SDs combined as
independent)."""

ROTATOR_MUSCLES = {
    "obturator internus + gemelli": ("obtint",),
    "obturator externus": ("obtext",),
}

DELP1999_ROTATION = {
    "obtint": {90.0: (-7.0, 4.0)},
    "piri": {0.0: (-29.0, 7.0), 90.0: (14.0, 7.0)},
}
"""Delp et al. 1999 Table 1 rotation moment arm [mm] (internal rotation positive), mean and
SD at hip flexion [deg]."""

VAARBAKKEN = {"obtint": "Obturator internus", "piri": "Piriformis"}

_NO_ROTATORS = "g79: the body has piriformis as its only lateral rotator"
XFAIL: dict[tuple[str, str], str] = {
    (
        "share",
        "obturator internus + gemelli",
    ): f"{_NO_ROTATORS}: share 0 % against Riem 0.55 +/- 0.08 % and Handsfield 0.62 +/- 0.12 %",
    (
        "share",
        "obturator externus",
    ): f"{_NO_ROTATORS}: share 0 % against Riem 0.65 +/- 0.10 % and Handsfield 0.77 +/- 0.16 %",
    (
        "arm",
        "obtint@90",
    ): f"{_NO_ROTATORS}: no obturator internus (Delp 1999: -7 +/- 4 mm at 90 deg flexion)",
    (
        "er",
        "calf_elastic_toe",
    ): "g79: sitting external rotation 21.4 N m (hip 90 deg) and 21.2 N m (85 deg) against Goncalves 60.3 (2 SD 28.9-91.7) and Uritani 62.5 (2 SD 22.7-102.3) N m",
}
"""Known gaps (test id -> reason with the measured numbers)."""


def _xfail(key: tuple[str, str]) -> tuple:
    return (pytest.mark.xfail(strict=True, reason=XFAIL[key]),) if key in XFAIL else ()


def _config(body: str) -> FullbodyV2SpecConfig:
    """Body from explicit options (no default-constructed config)."""
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    if body == "v2_elastic":
        return FullbodyV2SpecConfig(enable_elastic_muscles=True, **ROTATORS)
    if body == "v2_rigid":
        return FullbodyV2SpecConfig(enable_elastic_muscles=False, **ROTATORS)
    base = FullbodyV2SpecConfig(
        enable_elastic_muscles=True,
        fix_toe_range=True,
        fix_windlass_pulley=True,
        **ROTATORS,
    )
    return sv.strength_variant("ref_male_calf_elastic", base)


@cache
def _model(body: str) -> mujoco.MjModel:
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(_config(body)))


def _rotation_arm(
    model: mujoco.MjModel, muscle: str, flexion: float, side: str = "r"
) -> float:
    """``-dL/dq`` [mm] about hip rotation (internal positive) at *flexion* [deg]."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    name = f"{muscle}_{side}"
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) < 0:
        return float("nan")
    data, h = mujoco.MjData(model), 0.25
    lengths = []
    for rot in (h, -h):
        data.qpos[:] = ca.posture_qpos(
            model, {"hip_flexion": flexion, "hip_rotation": rot}, side
        )
        mujoco.mj_fwdPosition(model, data)
        lengths.append(data.actuator_length[model.actuator(name).id])
    return float(-1000 * (lengths[0] - lengths[1]) / np.radians(2 * h))


def _external_rotation_nm(model: mujoco.MjModel, flexion: float) -> float:
    """Maximal isometric external-rotation torque [N m] at hip *flexion*, knee 90 deg."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration as cc  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: PLC0415

    target = refs.StrengthTarget(
        "hip_external_rotation", 0.0, 1.0, {"hip_flexion": flexion, "knee_angle": 90.0}
    )
    protocol, ratios = refs.normative_protocol(model, [target])
    torque = ca.torque_contributions(cc.probe_protocol(model, protocol)).sum(1)
    return float(protocol.samples[0].direction * torque[0] / ratios[0])


def _er_band(source: str) -> tuple[float, float, float]:
    mean, sd, mass, height, _ = ER_SITTING[source]
    k = REF_MASS_KG * REF_HEIGHT_M / (mass * height)
    return mean * k, (mean - 2 * sd) * k, (mean + 2 * sd) * k


def _rotator_refs() -> dict[str, list[tuple[float, float]]]:
    """Both studies' fractions renormalised to the mapped leg muscles plus the rotators."""
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    out: dict[str, list[tuple[float, float]]] = {k: [] for k in ROTATOR_PCT}
    for i, table in enumerate((ca.RIEM2026_LEG_PCT, ca.HANDSFIELD2014_LEG_PCT)):
        total = sum(table[k][0] for k in ca.LEG_MUSCLES) + sum(
            v[i][0] for v in ROTATOR_PCT.values()
        )
        for k, v in ROTATOR_PCT.items():
            out[k].append((100 * v[i][0] / total, 100 * v[i][1] / total))
    return out


def _rotator_shares(model: mujoco.MjModel) -> dict[str, float]:
    from myosuite.biomechanics import calibration_audit as ca  # noqa: PLC0415

    params = ca.muscle_parameters(model)

    def work(ms: tuple[str, ...]) -> float:
        return sum(
            params[f"{m}_r"]["f0_n"] * params[f"{m}_r"]["l0_m"]
            for m in ms
            if f"{m}_r" in params
        )

    groups = {**ca.LEG_MUSCLES, **ROTATOR_MUSCLES}
    total = sum(work(ms) for ms in groups.values())
    return {k: 100 * work(ms) / total for k, ms in ROTATOR_MUSCLES.items()}


def _within(value: float, refs: list[tuple[float, float]]) -> bool:
    return any(m - 2 * s <= value <= m + 2 * s for m, s in refs)


# ---------------------------------------------------------------- references agree


def test_rotator_volume_references_agree() -> None:
    """Riem 2026 and Handsfield 2014 agree within 2 SD for both rotator groups (gating)."""
    for k, refs in _rotator_refs().items():
        lo = max(m - 2 * s for m, s in refs)
        hi = min(m + 2 * s for m, s in refs)
        assert lo <= hi, k


def test_external_rotation_references_agree() -> None:
    """Goncalves 2021 and Uritani 2012 sitting external rotation overlap within 2 SD."""
    bands = [_er_band(s) for s in ER_SITTING]
    assert max(b[1] for b in bands) <= min(b[2] for b in bands)


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize(
    ("muscle", "flexion"), [("obtint", 90.0), ("piri", 0.0), ("piri", 90.0)]
)
def test_rotation_arm_references_agree(muscle: str, flexion: float) -> None:
    """Vaarbakken 2014's rotation moment arm lies within 2 SD of Delp 1999 Table 1."""
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: PLC0415

    curves = [
        c
        for c in mar.load_measured_curves(biomech_refs_path(mar.CHEN2025_CSV))
        if c.muscle == VAARBAKKEN[muscle]
        and c.reference.startswith("Vaarbakken")
        and "rotation" in c.primary_dof
    ]
    assert len(curves) == 1
    v = float(np.interp(flexion, curves[0].secondary_deg, curves[0].value_mm))
    mean, sd = DELP1999_ROTATION[muscle][flexion]
    assert abs(v - mean) <= 2 * sd, (v, mean, sd)


# ---------------------------------------------------------------- model checks


@pytest.mark.parametrize(
    "group",
    [pytest.param(k, marks=_xfail(("share", k)), id=k) for k in ROTATOR_PCT],
)
def test_rotator_volume_share_within_mri(group: str) -> None:
    """Uncalibrated elastic body: the group's ``F0 L0`` share within 2 SD of either study."""
    share = _rotator_shares(_model("v2_elastic"))[group]
    assert _within(share, _rotator_refs()[group]), (share, _rotator_refs()[group])


@pytest.mark.parametrize(
    ("muscle", "flexion"),
    [
        pytest.param(m, f, marks=_xfail(("arm", f"{m}@{f:g}")), id=f"{m}@{f:g}")
        for m, d in DELP1999_ROTATION.items()
        for f in d
    ],
)
def test_rotation_moment_arm_within_delp(muscle: str, flexion: float) -> None:
    """Uncalibrated elastic body, both sides: rotation moment arm within 2 SD of Delp 1999."""
    mean, sd = DELP1999_ROTATION[muscle][flexion]
    for side in ("r", "l"):
        arm = _rotation_arm(_model("v2_elastic"), muscle, flexion, side)
        assert abs(arm - mean) <= 2 * sd, (side, arm, mean, sd)


@pytest.mark.parametrize(
    "body", [pytest.param(b, marks=_xfail(("er", b)), id=b) for b in BODIES]
)
def test_external_rotation_strength_sitting(body: str) -> None:
    """Sitting external-rotation strength within 2 SD of at least one study."""
    model = _model(body)
    hits = {}
    for s in ER_SITTING:
        _, lo, hi = _er_band(s)
        t = _external_rotation_nm(model, ER_SITTING[s][4])
        hits[s] = (round(t, 1), round(lo, 1), round(hi, 1))
    assert any(lo <= t <= hi for t, lo, hi in hits.values()), hits
