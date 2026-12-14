# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Plantar intrinsic foot muscles against measured anatomy and arch mechanics.

* Size. MRI cross-section of the five muscles the model can express (abductor
  hallucis 7.81, flexor digitorum brevis 5.99, abductor digiti minimi 5.15,
  quadratus plantae 2.51, flexor hallucis brevis 6.33 cm^2; 26 young men,
  Kusagawa et al. 2023, J Foot Ankle Res 16:75, Table 1), over the long toe
  flexors' (fhl 16.9 + fdl 7.5 cm^2, MRI, 24 young adults, Handsfield et al.
  2014, Table S1): 1.14. At a common specific tension the intrinsics' summed
  peak force over fhl + fdl's must equal it.
* Arch. Electrical stimulation of abductor hallucis, flexor digitorum brevis or
  quadratus plantae raised and shortened the longitudinal arch under 50 % and
  100 % body-weight loads (9 men, Kelly et al. 2014, J R Soc Interface
  11:20131188, Fig. 5, all p < 0.05), and a tibial nerve block, which silenced
  them, let the arch compress more under 0.5-2 body weights (12 adults, Farris
  et al. 2019, PNAS 116:1645, Fig. 2C, < 1 deg). Gating on the sign only.

Bodies are built from explicit options (:func:`body`): ``elastic`` is the
uncalibrated elastic-muscle body, ``default`` the calibrated default body (calf
calibration, toe range and windlass pulley).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn
from myosuite.core.fullbody_v2 import foot_intrinsics as fi
from myosuite.core.fullbody_v2.builder import enabled_passes
from myosuite.core.fullbody_v2.symmetry import check_symmetry, symmetry_violations
from myosuite.core.fullbody_v2.toe_flexors import PCSA_CM2
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

TOE_BODY_FIELDS = {"fix_toe_range": True, "fix_windlass_pulley": True}

INTRINSIC_PCSA_CM2 = 7.81 + 5.99 + 5.15 + 2.51 + 6.33
"""Kusagawa et al. 2023: abductor hallucis, FDB, abductor digiti minimi,
quadratus plantae, FHB."""
LONG_FLEXOR_PCSA_CM2 = 16.9 + 7.5
"""Handsfield et al. 2014, MRI: fhl + fdl."""
SIZE_TOL = 0.02
"""Relative tolerance of the intrinsic / long-flexor force ratio."""

NO_INTRINSICS = pytest.mark.xfail(
    strict=True,
    reason="the model has no plantar intrinsic foot muscles: intrinsic / long toe "
    "flexor peak force 0, against a measured cross-section ratio of 1.14 "
    "(Kusagawa 2023 / Handsfield 2014)",
)
NO_ARCH_MUSCLES = pytest.mark.xfail(
    strict=True,
    reason="no muscle spans the arch without crossing the ankle, so muscle "
    "activation cannot raise the loaded arch (Kelly 2014 stimulation, Farris 2019 "
    "nerve block: it does)",
)


def body(kind: str, **fields: Any) -> FullbodyV2SpecConfig:
    """Builder config of body *kind* (``"elastic"``, or ``"default"`` without the
    intrinsics it has by default) with *fields*."""
    if kind == "elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True, **fields)
    return FullbodyV2SpecConfig(**{"enable_foot_intrinsics": False, **fields})


@functools.cache
def _model(kind: str, **fields: Any) -> mujoco.MjModel:
    return em.compile_spec(build_fullbody_v2_spec(body(kind, **fields)))


def _peak_force(model: mujoco.MjModel, a: int) -> float:
    if em.elastic_actuator_mask(model)[a]:
        return float(model.actuator_gainprm[a, 0])
    return float(model.actuator_gainprm[a, 2])


def _arms(model: mujoco.MjModel, joint: str) -> np.ndarray:
    """``-dL/dq`` of every muscle about *joint* at ``qpos0`` [m]."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    dof = model.jnt_dofadr[model.joint(joint).id]
    out = np.zeros(model.nu)
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            t = model.actuator_trnid[a, 0]
            out[a] = -amn.tendon_jacobian(model, d, t)[dof]
    return out


def intrinsic_toe_flexors(model: mujoco.MjModel, side: str = "r") -> list[int]:
    """Muscles that flex the toes without crossing the ankle."""
    toe = _arms(model, f"mtp_angle_{side}")
    ankle = _arms(model, f"ankle_angle_{side}")
    return [a for a in range(model.nu) if toe[a] > 1e-4 and abs(ankle[a]) < 1e-9]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, marks=NO_INTRINSICS, id="off"),
        pytest.param({"enable_foot_intrinsics": True}, id="enable_foot_intrinsics"),
    ],
)
@pytest.mark.parametrize("side", ["r", "l"])
def test_intrinsic_toe_flexors_have_their_measured_size(
    fields: dict, side: str
) -> None:
    m = _model("elastic", **fields)
    intrinsic = sum(_peak_force(m, a) for a in intrinsic_toe_flexors(m, side))
    extrinsic = sum(
        _peak_force(m, m.actuator(f"{n}_{side}").id) for n in ("fhl", "fdl")
    )
    ratio = intrinsic / extrinsic
    print(f"intrinsic / long flexor force {ratio:.3f}")
    assert ratio == pytest.approx(
        INTRINSIC_PCSA_CM2 / LONG_FLEXOR_PCSA_CM2, rel=SIZE_TOL
    )


def _arch_muscles(model: mujoco.MjModel) -> list[str]:
    mid = _arms(model, amn.midfoot_joint("r"))
    ankle = _arms(model, "ankle_angle_r")
    return [
        model.actuator(a).name
        for a in range(model.nu)
        if mid[a] > 1e-3 and abs(ankle[a]) < 1e-9
    ]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"enable_midfoot": True}, marks=NO_ARCH_MUSCLES, id="off"),
        pytest.param(
            {"enable_midfoot": True, "enable_foot_intrinsics": True},
            id="enable_foot_intrinsics",
        ),
    ],
)
@pytest.mark.parametrize("load_bw", [0.5, 1.0])
def test_intrinsic_activation_raises_the_loaded_arch(
    fields: dict, load_bw: float
) -> None:
    m = _model("elastic", **fields)
    muscles = _arch_muscles(m)
    assert muscles
    load = load_bw * m.body_mass.sum() * 9.81
    passive = amn.arch_state(m, load, muscles=dict.fromkeys(muscles, 0.0))
    active = amn.arch_state(m, load, muscles=dict.fromkeys(muscles, 1.0))
    print(
        f"navicular {1e3 * passive.navicular_height:.2f} -> "
        f"{1e3 * active.navicular_height:.2f} mm"
    )
    assert active.navicular_height > passive.navicular_height
    assert active.angle > passive.angle


# ------------------------------------------------------------ construction

ON = {"enable_foot_intrinsics": True}
NAMES = [fi.muscle_name(s, side) for side in fi.SIDES for s in fi.ARCHITECTURE]


def test_option_is_on_by_default_and_off_in_rigid() -> None:
    assert FullbodyV2SpecConfig().enable_foot_intrinsics
    cfg = FullbodyV2SpecConfig.rigid()
    assert not cfg.enable_foot_intrinsics
    assert "foot_intrinsics" not in {e.module for e, _ in enabled_passes(cfg)}


def test_adds_ten_muscles_and_nothing_else() -> None:
    off, on = _model("elastic"), _model("elastic", **ON)
    assert on.nu == off.nu + len(NAMES)
    assert (on.nq, on.nv, on.nbody, on.njnt) == (off.nq, off.nv, off.nbody, off.njnt)
    np.testing.assert_array_equal(on.body_mass, off.body_mass)
    np.testing.assert_array_equal(on.jnt_range, off.jnt_range)
    names = [on.actuator(a).name for a in range(on.nu)]
    assert names[: off.nu] == [off.actuator(a).name for a in range(off.nu)]
    assert sorted(names[off.nu :]) == sorted(NAMES)
    check_symmetry(on)


def test_pass_is_idempotent() -> None:
    cfg = FullbodyV2SpecConfig(**ON)
    spec = build_fullbody_v2_spec(cfg)
    nu = len(spec.actuators)
    fi.apply(spec, cfg)
    assert len(spec.actuators) == nu


@pytest.mark.parametrize("kind", ["elastic", "rigid"])
def test_peak_force_is_cross_section_times_the_long_flexors_specific_tension(
    kind: str,
) -> None:
    """Each muscle's peak force over its measured cross-section equals fhl and
    fdl's over theirs (MRI) in the same uncalibrated body; its fibres are at the
    measured length, along the tendon, in the neutral pose."""
    if kind == "elastic":
        m = _model("elastic", **ON)
    else:
        m = build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid(**ON)).compile()
    long = [m.actuator(f"{n}_{s}").id for s in fi.SIDES for n in fi.LONG_TOE_FLEXORS]
    area = sum(PCSA_CM2[m.actuator(a).name[:-2]][0] for a in long)
    sigma = sum(_peak_force(m, a) for a in long) / area
    print(f"{kind}: {sigma:.2f} N/cm^2")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for name in NAMES:
        a = m.actuator(name).id
        arch = fi.ARCHITECTURE[name[:-2]]
        assert _peak_force(m, a) == pytest.approx(sigma * arch.pcsa_cm2, rel=1e-9)
        lr, g = m.actuator_lengthrange[a], m.actuator_gainprm[a]
        l0 = (lr[1] - lr[0]) / (g[1] - g[0])
        assert l0 == pytest.approx(fi.optimal_length(name[:-2]), rel=1e-9)
        norm = (d.actuator_length[a] - (lr[0] - g[0] * l0)) / l0
        assert norm == pytest.approx(1.0, abs=1e-9)


def test_moment_arms() -> None:
    """Every muscle flexes the toes over the passive range (0-72 deg
    dorsiflexion); with the midfoot joint, those from the calcaneus raise the
    arch and flexor hallucis brevis, distal to Chopart, does not act on it."""
    m = _model("elastic", enable_midfoot=True, **TOE_BODY_FIELDS, **ON)
    d = mujoco.MjData(m)
    for side in fi.SIDES:
        mtp = m.joint(f"mtp_angle_{side}")
        mid = m.jnt_dofadr[m.joint(amn.midfoot_joint(side)).id]
        for angle in np.radians([0.0, 20.0, 45.0, 72.0]):
            d.qpos[:] = m.qpos0
            d.qpos[mtp.qposadr[0]] = -angle
            mujoco.mj_forward(m, d)
            for stem in fi.ARCHITECTURE:
                t = m.actuator_trnid[m.actuator(fi.muscle_name(stem, side)).id, 0]
                jac = amn.tendon_jacobian(m, d, t)
                assert -jac[mtp.dofadr[0]] > 2e-3, (stem, side, angle)
                if angle == 0.0:
                    if stem == "fhb":
                        assert jac[mid] == pytest.approx(0.0, abs=1e-12)
                    else:
                        assert -jac[mid] > 0.015, stem


OTHER_OPTIONS: dict[str, dict[str, Any] | None] = {
    "default": {},
    "rigid": {},
    "all_passes_off": None,
    "foot": {
        "enable_midfoot": True,
        "fix_toe_range": True,
        "fix_windlass_pulley": True,
        "fix_forefoot_contacts": True,
        "fix_toe_flexor_strength": True,
        "enable_jrf_sensors": True,
    },
    "neck_spine": {
        "enable_neck": True,
        "enable_flexible_spine": True,
        "spine_thoracic": True,
    },
    "inertia_capsules_wrist": {
        "enable_leg_inertia": True,
        "enable_arm_inertia": True,
        "enable_knee_capsule": True,
        "enable_hip_capsule": True,
        "fix_wrist_range": True,
    },
    "fingers": {"enable_fingers": True},
    "elastic_midfoot": {"enable_elastic_muscles": True, "enable_midfoot": True},
}


@pytest.mark.parametrize("name", list(OTHER_OPTIONS))
def test_builds_with_the_other_options(name: str) -> None:
    """The option adds its muscles and no left/right deviation to any body (some
    bodies carry deviations of their own, e.g. with the symmetry pass off)."""
    fields = OTHER_OPTIONS[name]
    if fields is None:
        off = FullbodyV2SpecConfig.all_passes_off()
    elif name == "default":
        off = FullbodyV2SpecConfig(enable_foot_intrinsics=False)
    else:
        off = FullbodyV2SpecConfig.rigid(**fields)
    on = dataclasses.replace(off, **ON)
    m_off = em.compile_spec(build_fullbody_v2_spec(off))
    m_on = em.compile_spec(build_fullbody_v2_spec(on))
    assert m_on.nu == m_off.nu + len(NAMES)
    on_violations = symmetry_violations(m_on)[0]
    print(on_violations)
    assert on_violations == symmetry_violations(m_off)[0]


def test_survives_subject_scaling() -> None:
    """A smaller subject: peak forces follow the strength scale and the fibres
    stay near optimal length in the neutral pose."""
    from myosuite.core.fullbody_v2.subject_bodies import (  # noqa: PLC0415
        SubjectData,
        subject_body,
    )

    base = body("elastic", **ON)
    sb = subject_body(
        SubjectData(subject="X01", height=1.6, mass=65.0), base, check=False
    )
    cfg = sb.config(base)
    m = em.compile_spec(build_fullbody_v2_spec(cfg))
    ref = _model("elastic", **ON)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for name in NAMES:
        a, b = m.actuator(name).id, ref.actuator(name).id
        assert _peak_force(m, a) == pytest.approx(
            _peak_force(ref, b) * cfg.strength_scale, rel=1e-6
        )
        lr, g = m.actuator_lengthrange[a], m.actuator_gainprm[a]
        l0 = (lr[1] - lr[0]) / (g[1] - g[0])
        norm = (d.actuator_length[a] - (lr[0] - g[0] * l0)) / l0
        assert norm == pytest.approx(1.0, abs=0.05), name


# ---------------------------------------------------------------- dynamics


@pytest.mark.parametrize("kind", ["elastic", "default"])
def test_passive_drop_is_stable(kind: str) -> None:
    """5 s passive drop with the midfoot joint and the forefoot options: no
    blow-up, no bad-acceleration warning, couplings held."""
    from myosuite.biomechanics.fullbody_parity import rollout_stats  # noqa: PLC0415

    m = _model(kind, enable_midfoot=True, fix_forefoot_contacts=True, **ON)
    s = rollout_stats(m, duration=5.0, excitation="none")
    print(s)
    assert s["stable"], s
    assert s["badqacc_warnings"] == 0
    assert s["eq_resid_max_m"] < 1e-4
