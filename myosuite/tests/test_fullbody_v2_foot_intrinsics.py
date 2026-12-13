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
uncalibrated elastic-muscle body, ``calf_toe`` the calibrated calf body with the
toe range and windlass pulley.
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
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

CALF = "ref_male_calf_elastic"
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
    """Builder config of body *kind* (``"elastic"`` or ``"calf_toe"``) with *fields*."""
    cfg = FullbodyV2SpecConfig(enable_elastic_muscles=True, **fields)
    if kind == "elastic":
        return cfg
    return sv.strength_variant(CALF, dataclasses.replace(cfg, **TOE_BODY_FIELDS))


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


@pytest.mark.parametrize("fields", [pytest.param({}, marks=NO_INTRINSICS, id="off")])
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
    [pytest.param({"enable_midfoot": True}, marks=NO_ARCH_MUSCLES, id="off")],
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
