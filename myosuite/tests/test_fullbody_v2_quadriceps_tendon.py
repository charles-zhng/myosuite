# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Quadriceps tendon stretch and path over the trochlea against ultrasound and MRI.

* Elongation of the vastus lateralis tendon and aponeurosis from rest to a maximal
  isometric knee extension, ultrasound, corrected for the knee's rotation: 23.7 (5.4) mm,
  Kubo et al. 2013 (Springerplus 2:343, Table 3, 100 men, seated, knee 90 deg; genotype
  groups pooled by size); 27 mm, Stafilidis et al. 2005 (Eur J Appl Physiol 94:317, 12
  sprinters, knee 65 deg; abstract); 19.6 (4.4) mm, Sasajima et al. 2026 (Physiol Rep
  14:e70859, Table 2, 15 untrained men, knee 90 deg). The model must lie in the range of
  the three means. ``fix_vasti_tendon_strain`` is set from their weighted mean, so this
  check is not independent of it.
* Between the trochlear bone and the tendon's centre line lie the cartilage, 2.60 mm in the
  intercondylar zone (Ouedraogo et al. 2026, BMC Rheumatol 10:94, ultrasound, 506 adults;
  1.9 mm in the thinnest healthy series they list), and half the tendon, 5.77 (0.36) mm
  thick (Jang et al. 2023, Jt Dis Relat Surg 34:565, MRI, 30 healthy adults).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

from myosuite.core.fullbody_v2 import (  # noqa: E402
    FullbodyV2SpecConfig,
    build_fullbody_v2_spec,
)
from myosuite.physics import elastic_muscle as em  # noqa: E402

pytestmark = pytest.mark.tier2

QUADRICEPS = ("vasmed", "vaslat", "vasint", "recfem")
OPTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "strain": {"fix_vasti_tendon_strain": True},
    "path": {"fix_quadriceps_tendon_path": True},
    "both": {"fix_vasti_tendon_strain": True, "fix_quadriceps_tendon_path": True},
}

ELONGATION_MEANS_MM = (19.6, 23.7, 27.0)
CLEARANCE_MM = (1.9 + 5.77 / 2 - 0.36, 2.6 + 5.77 / 2 + 0.36)
"""Thinnest mean cartilage plus half the tendon at -2 SD, and 2.60 mm plus half at +2 SD."""
MESH_TOL_MM = 1.0
"""Roughness of the 456-vertex femur mesh around the wrap cylinder."""
CLEARANCE_KNEE_DEG = (95.0, 100.0, 110.0, 120.0)
"""Knee angles at which every quadriceps tendon of either body lies on the trochlea or close."""


def _config(body: str) -> FullbodyV2SpecConfig:
    return dataclasses.replace(FullbodyV2SpecConfig(), **OPTIONS[body])


@functools.cache
def _model(body: str) -> mujoco.MjModel:
    return em.compile_spec(build_fullbody_v2_spec(_config(body)))


def _elongation_mm(body: str) -> float:
    """Tendon stretch of ``vaslat`` from rest to full activation at the knee and hip angles
    Kubo's seated subjects reach."""
    from myosuite.biomechanics import calibration_audit as ca
    from myosuite.biomechanics import dynamometer_posture as dp

    model = _model(body)
    posture = {
        "hip_flexion": dp.seated_hip_flexion(90.0),
        "knee_angle": dp.knee_angle_in_effort(90.0),
    }
    q = ca.posture_qpos(model, posture)
    rest, effort = (
        max(ca.fibre_state(model, q, act)["vaslat_r"]["tendon_strain"], 0.0)
        for act in (0.0, 1.0)
    )
    slack = em.ElasticMuscleParams.from_model(model, [model.actuator("vaslat_r").id])
    return 1e3 * float(slack.l_ts[0]) * (effort - rest)


def _clearance_mm(body: str, knee_deg: float) -> dict[str, float]:
    """Smallest forward distance [mm] of each tendon's contact points from the femur mesh."""
    from myosuite.biomechanics import calibration_audit as ca

    model = _model(body)
    data = mujoco.MjData(model)
    data.qpos[:] = ca.posture_qpos(model, {"knee_angle": knee_deg})
    mujoco.mj_fwdPosition(model, data)
    forward = data.xmat[model.body("femur_r").id].reshape(3, 3)[:, 0]
    bone = model.geom("femur_r").id
    offset, normal = 0.03, np.zeros(3)
    out: dict[str, float] = {}
    for m in QUADRICEPS:
        t = model.tendon(f"{m}_r_tendon").id
        path = slice(data.ten_wrapadr[t], data.ten_wrapadr[t] + data.ten_wrapnum[t])
        on_geom = np.asarray(data.wrap_obj).reshape(-1)[path] >= 0
        for p in np.asarray(data.wrap_xpos).reshape(-1, 3)[path][on_geom]:
            hit = mujoco.mj_rayMesh(
                model, data, bone, p + offset * forward, -forward, normal
            )
            if hit >= 0:
                out[m] = min(out.get(m, np.inf), 1e3 * (hit - offset))
    return out


STIFF_TENDON = pytest.mark.xfail(
    strict=True,
    reason="g156: 7.6 mm from rest to full activation against 19.6-27 mm: Rajagopal 2016's "
    "tendon strain of 0.049 at peak force on a slack length of 221 mm",
)
ON_THE_BONE = pytest.mark.xfail(
    strict=True,
    reason="g156: the 25 mm wrap cylinder follows the trochlear bone, so the tendon's centre "
    "line lies on or in the bone against 4.4-5.8 mm in front of it",
)


@pytest.mark.parametrize(
    "body", [pytest.param("default", marks=STIFF_TENDON), "strain", "both"]
)
def test_vastus_lateralis_tendon_stretches_as_measured(body: str) -> None:
    mm = _elongation_mm(body)
    print(f"{body}: {mm:.1f} mm; measured means {ELONGATION_MEANS_MM}")
    assert min(ELONGATION_MEANS_MM) <= mm <= max(ELONGATION_MEANS_MM)


@pytest.mark.parametrize(
    "body", [pytest.param("default", marks=ON_THE_BONE), "path", "both"]
)
def test_tendon_centre_line_clears_the_trochlea(body: str) -> None:
    rows = {k: _clearance_mm(body, k) for k in CLEARANCE_KNEE_DEG}
    values = [v for r in rows.values() for v in r.values()]
    print(f"{body}: median {np.median(values):.1f} mm; {rows}")
    lo, hi = CLEARANCE_MM
    if not lo - MESH_TOL_MM <= np.median(values) <= hi + MESH_TOL_MM:
        pytest.fail(f"median {np.median(values):.1f} mm outside {CLEARANCE_MM}")


def _muscle_params(model: mujoco.MjModel) -> np.ndarray:
    """Dynamics, gain and bias parameters of every actuator, side by side."""
    return np.concatenate(
        [model.actuator_dynprm, model.actuator_gainprm, model.actuator_biasprm], axis=1
    )


def test_strain_option_is_off_by_default() -> None:
    assert not FullbodyV2SpecConfig().fix_vasti_tendon_strain
    assert not FullbodyV2SpecConfig.rigid().fix_vasti_tendon_strain


def test_strain_option_needs_elastic_muscles() -> None:
    with pytest.raises(ValueError, match="fix_vasti_tendon_strain"):
        FullbodyV2SpecConfig.rigid(fix_vasti_tendon_strain=True)


def test_strain_option_changes_only_the_vasti_tendon_strain() -> None:
    from myosuite.core.fullbody_v2 import vasti_tendon as vt

    off, on = _model("default"), _model("strain")
    slot = off.actuator_dynprm.shape[1] + em.GAINPRM_LAYOUT.index("tendon_strain")
    want = _muscle_params(off)
    ids = [on.actuator(f"{m}_{s}").id for m in vt.MUSCLES for s in vt.SIDES]
    want[ids, slot] = vt.TENDON_STRAIN
    np.testing.assert_array_equal(_muscle_params(on), want)
    for f in ("geom_size", "geom_pos", "site_pos", "wrap_prm", "qpos0", "eq_data"):
        np.testing.assert_array_equal(getattr(on, f), getattr(off, f), f)


def test_a_named_tendon_strain_wins_over_the_option() -> None:
    from myosuite.core.fullbody_v2 import vasti_tendon as vt

    cfg = dataclasses.replace(
        _config("strain"), elastic_tendon_strain=(("vaslat", 0.07),)
    )
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    ids = [model.actuator(n).id for n in ("vaslat_r", "vasmed_r")]
    strain = em.ElasticMuscleParams.from_model(model, ids).tendon_strain
    np.testing.assert_allclose(strain, (0.07, vt.TENDON_STRAIN))


def test_path_option_is_off_by_default() -> None:
    assert not FullbodyV2SpecConfig().fix_quadriceps_tendon_path
    assert not FullbodyV2SpecConfig.rigid().fix_quadriceps_tendon_path


def test_path_option_changes_only_the_trochlear_wrap() -> None:
    from myosuite.core.fullbody_v2 import quadriceps_path as qp

    off, on = _model("default"), _model("path")
    geoms = np.flatnonzero(np.any(on.geom_size != off.geom_size, axis=1))
    assert {on.geom(i).name for i in geoms} == {qp.geom_name(s) for s in qp.SIDES}
    np.testing.assert_allclose(on.geom_size[geoms, 0], qp.WRAP_RADIUS, atol=1e-12)
    sites = np.flatnonzero(np.any(on.site_pos != off.site_pos, axis=1))
    assert {on.site(i).name for i in sites} == {
        qp.side_site_name(m, s) for m in qp.QUADRICEPS for s in qp.SIDES
    }
    np.testing.assert_allclose(_muscle_params(on), _muscle_params(off), rtol=1e-9)
    for f in ("geom_pos", "geom_quat", "body_mass", "qpos0", "eq_data"):
        np.testing.assert_array_equal(getattr(on, f), getattr(off, f), f)


def test_path_option_leaves_the_tendons_alone_up_to_seventy_degrees() -> None:
    from myosuite.biomechanics import calibration_audit as ca

    names = [f"{m}_{s}" for m in QUADRICEPS for s in "rl"]
    lengths = {}
    for body in ("default", "path"):
        model = _model(body)
        data = mujoco.MjData(model)
        ids = [model.actuator(n).id for n in names]
        rows = []
        for knee in range(0, 71, 10):
            data.qpos[:] = ca.posture_qpos(model, {"knee_angle": float(knee)})
            mujoco.mj_fwdPosition(model, data)
            rows.append(data.actuator_length[ids].copy())
        lengths[body] = np.array(rows)
    np.testing.assert_allclose(lengths["path"], lengths["default"], atol=1e-9)


def test_path_pass_is_idempotent_mirrored_and_scales_with_the_femur() -> None:
    from myosuite.core.fullbody_v2 import quadriceps_path as qp

    cfg = _config("path")
    once = _model("path")
    twice = em.compile_spec(qp.apply(build_fullbody_v2_spec(cfg), cfg))
    np.testing.assert_allclose(twice.geom_size, once.geom_size, atol=1e-12)
    np.testing.assert_allclose(twice.site_pos, once.site_pos, atol=1e-12)
    for m in qp.QUADRICEPS:
        right, left = (
            once.site_pos[once.site(qp.side_site_name(m, s)).id] for s in qp.SIDES
        )
        np.testing.assert_allclose(left, right * [1.0, 1.0, -1.0], atol=1e-12)
    scales = {"femur_r": 1.1, "femur_l": 1.1}
    scaled = em.compile_spec(
        build_fullbody_v2_spec(dataclasses.replace(cfg, scales=scales))
    )
    radius = scaled.geom_size[scaled.geom(qp.geom_name("r")).id, 0]
    assert radius == pytest.approx(1.1 * qp.WRAP_RADIUS)
