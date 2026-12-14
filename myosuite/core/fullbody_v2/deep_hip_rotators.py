# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The short external rotators of the hip (``enable_deep_hip_rotators``, opt-in).

myo_sim's leg has piriformis as its only lateral rotator. In 24 young adults
(Handsfield et al. 2014, J Biomech 47:631, supplement Table 1) the obturators,
gemelli and quadratus femoris together hold 128 cm3, three times piriformis'
42.7 cm3; Riem et al. 2026 (supplement Table S1) measure similar shares. This
pass adds the obturators with the gemelli, both sides, as two muscles:

* ``obtint``: obturator internus with both gemelli. They share one conjoint
  tendon (Philippon et al. 2014, 14 cadavers) and Handsfield could not separate
  the gemelli from the extrapelvic obturator internus ("small ext. rotators"),
  so no measurement distinguishes them. The tendon turns at the lesser sciatic
  notch, a site fixed to the pelvis, which is where Delp et al. 1999 put the
  pulley of their moment-arm measurements; no measured notch radius was found,
  so the turn has no wrap radius.
* ``obtext``: obturator externus, wound below and behind the femoral head (a
  sphere of the model mesh's head radius at the head centre, no side site: the
  path takes the shorter way round, which is the inferior-posterior one). A
  cylinder on the femoral neck, with or without a side site, made its length
  jump by up to 2.6 mm in combined hip motions (``wrap_continuity_combined``).

Quadratus femoris is not added: its measured fibres (6.37 cm, muscle 7.20 cm,
Parvaresh et al. 2019) do not fit the model's 4.1 cm span from the lateral
ischial tuberosity to the quadrate tubercle, so no tendon slack length is
consistent with both (the solved one is negative), and shortening the fibre to
fit would stretch it to 1.9 optimal lengths at 90 deg flexion.

Attachments (right side; the left is mirrored, body-frame ``z`` negated):

* Femur: the conjoint tendon and obturator externus footprint centres are
  placed from the model's piriformis insertion (``piri-P3``) with Philippon
  2014's Table 2 offsets.
* Pelvis: points of the model's own pelvis mesh (myo_sim ``r_pelvis``, the
  Rajagopal 2016 bone): the rim centroid of the obturator foramen (origin of both
  obturators; the membrane carries both) and the deepest vertex of the posterior
  border between the ischial spine and tuberosity (lesser sciatic notch).

Muscle parameters, all from measurements (Parvaresh et al. 2019, 10 cadavers,
Table 1; lumped values weighted by muscle mass):

* optimal fibre length: the normalised fibre length (2.7 um sarcomeres);
* pennation angle as measured;
* peak force ``F0 = sigma V / L0`` with ``V`` Handsfield's mean volume and
  ``sigma`` the value the body's own gluteal muscles and piriformis imply,
  ``sum(F0 L0) / sum(V)`` (with ``F0 = sigma PCSA`` and ``PCSA = V / L0``, the
  construction of the source leg model); the new muscles thus take the
  specific tension of their neighbours in every body;
* tendon slack length such that the fibre is at its measured sarcomere length
  over 2.7 um in Ward et al. 2009's cadaver posture (hip 7 deg extension, 2 deg
  abduction; Parvaresh's specimens came from the same laboratory and protocol
  but state only "externally rotated"; rotation 0 assumed).

The muscles are native MuJoCo muscles with piriformis' curve shapes; the
elastic pass converts them (:func:`elastic_params`) with piriformis' Rajagopal
curves and time constants. They are in the ``Hip-Lateral-Rotator`` strength
group, so strength variants scale them with piriformis.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SIDES = ("r", "l")

MUSCLES = ("obtint", "obtext")
"""New muscle names (side suffix appended)."""

STRENGTH_GROUP = "Hip-Lateral-Rotator"
"""Strength group of the new muscles (piriformis' myo_sim group)."""

SIGMA_REFERENCE: dict[str, tuple[tuple[str, ...], float]] = {
    "piri": (("piri",), 42.7),
    "glmin": (("glmin1", "glmin2", "glmin3"), 104.5),
    "glmed": (("glmed1", "glmed2", "glmed3"), 323.2),
    "glmax": (("glmax1", "glmax2", "glmax3"), 849.0),
}
"""Neighbours that set the specific tension: model muscles and Handsfield 2014's
mean volume [cm3] (supplement Table 1)."""


@dataclass(frozen=True)
class Architecture:
    """Measured architecture of one new muscle.

    Attributes:
        volume_cm3: Handsfield 2014 mean volume (24 young adults).
        fibre_cm: Parvaresh 2019 normalised fibre length.
        pennation_deg: Parvaresh 2019 pennation angle.
        sarcomere_um: Parvaresh 2019 sarcomere length at fixation.
    """

    volume_cm3: float
    fibre_cm: float
    pennation_deg: float
    sarcomere_um: float


def _lumped(parts: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    """Mass-weighted ``(lf, pen, ls)`` of ``(mass, lf, pen, ls)`` rows."""
    m = np.array([p[0] for p in parts])
    return tuple(float(np.dot(m, [p[k] for p in parts]) / m.sum()) for k in (1, 2, 3))


_OBTINT = _lumped(
    [(34.50, 8.77, 2.50, 2.57), (3.52, 4.85, 0.00, 2.85), (5.90, 5.64, 0.50, 2.45)]
)
"""Obturator internus, superior and inferior gemellus (mass g, Lf cm, deg, um)."""

ARCHITECTURE: dict[str, Architecture] = {
    "obtint": Architecture(26.6 + 16.1, *_OBTINT),
    "obtext": Architecture(53.2, 8.04, 1.67, 2.64),
}
"""Per new muscle; ``obtint`` volume is Handsfield's obturator internus plus
"small ext. rotators" (gemelli and extrapelvic obturator internus)."""

SLACK_POSTURE_DEG = {"hip_flexion": -7.0, "hip_adduction": -2.0, "hip_rotation": 0.0}
"""Posture at which the fibre has its measured sarcomere length (Ward 2009 mean
cadaver posture; rotation assumed)."""

OPTIMAL_SARCOMERE_UM = 2.7

PELVIS_POINTS_MM: dict[str, tuple[float, float, float]] = {
    "obturator_foramen": (-62.4, -105.5, 41.4),
    "lesser_sciatic_notch": (-101.3, -83.2, 58.6),
}
"""Right pelvis-frame points of the myo_sim pelvis mesh [mm]: mean of the seven
rim vertices of the obturator foramen; the posterior-border vertex between the
ischial spine (-108.1, -72.2, 42.7) and tuberosity (-113.5, -94.1, 58.7)."""

CONJOINT_FROM_PIRIFORMIS_MM = (1.7, -4.9, -4.4)
"""Conjoint-tendon centre relative to the piriformis centre [mm], femur frame
(x anterior, y superior along the shaft, z lateral): Philippon 2014 Table 2,
piriformis 1.7 posterior, 4.9 superior and 4.4 lateral of it."""

OBTEXT_FROM_CONJOINT_MM = (-11.3, -12.1, 0.8)
"""Obturator externus centre relative to the conjoint tendon [mm] (Philippon
2014 Table 2: the conjoint centre is 11.3 anterior, 12.1 superior, 0.8 medial)."""

HEAD_RADIUS_M = 0.0231
"""Femoral head radius of the model mesh: median distance from the head centre
(the femur origin) of its vertices more than 5 mm medial along the neck axis
(10th-90th percentile 22.4-23.7 mm)."""


def muscle_name(muscle: str, side: str) -> str:
    """Actuator name of a new muscle."""
    return f"{muscle}_{side}"


def _mirror(v: Sequence[float], side: str) -> np.ndarray:
    out = np.asarray(v, dtype=float).copy()
    if side == "l":
        out[2] = -out[2]
    return out


def femoral_points(spec: mujoco.MjSpec, side: str) -> dict[str, np.ndarray]:
    """Femur-frame insertion points [m] from the model's piriformis insertion."""
    piri = np.asarray(spec.site(f"piri-P3_{side}").pos, dtype=float)
    conj = piri - _mirror(CONJOINT_FROM_PIRIFORMIS_MM, side) / 1000
    obtext = conj - _mirror(OBTEXT_FROM_CONJOINT_MM, side) / 1000
    return {"obtint": conj, "obtext": obtext}


def _add_site(body: mujoco.MjsBody, name: str, pos: np.ndarray) -> str:
    site = body.add_site(name=name, pos=[float(x) for x in pos], group=3)
    site.size = [0.002, 0.0, 0.0]
    return name


def _add_paths(spec: mujoco.MjSpec, side: str) -> None:
    pelvis, femur = spec.body("pelvis"), spec.body(f"femur_{side}")
    ins = femoral_points(spec, side)
    p = {k: _mirror(v, side) / 1000 for k, v in PELVIS_POINTS_MM.items()}
    head = f"obtext_head_wrap_{side}"
    femur.add_geom(
        name=head,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[HEAD_RADIUS_M, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        contype=0,
        conaffinity=0,
        group=3,
        density=0.0,
        rgba=[0.8, 0.8, 0.6, 0.3],
    )
    routes: dict[str, list[tuple[mujoco.MjsBody, str] | None]] = {
        "obtint": [
            (pelvis, "obturator_foramen"),
            (pelvis, "lesser_sciatic_notch"),
            (femur, "obtint"),
        ],
        "obtext": [(pelvis, "obturator_foramen"), None, (femur, "obtext")],
    }
    for muscle, route in routes.items():
        name = muscle_name(muscle, side)
        tendon = spec.add_tendon(name=f"{name}_tendon")
        k = 0
        for step in route:
            if step is None:
                tendon.wrap_geom(head, "")
                continue
            body, key = step
            k += 1
            pos = p[key] if body is pelvis else ins[key]
            tendon.wrap_site(_add_site(body, f"{muscle}-P{k}_{side}", pos))
        piri = spec.tendon(f"piri_{side}_tendon")
        tendon.width = piri.width
        tendon.rgba = piri.rgba


def _lengths(
    model: mujoco.MjModel, tendons: Sequence[int], side: str, postures: np.ndarray
) -> np.ndarray:
    """Tendon lengths ``(len(postures), len(tendons))`` at hip postures [rad]."""
    data = mujoco.MjData(model)
    adr = [
        model.jnt_qposadr[model.joint(f"{j}_{side}").id]
        for j in ("hip_flexion", "hip_adduction", "hip_rotation")
    ]
    out = np.zeros((len(postures), len(tendons)))
    for i, q in enumerate(postures):
        data.qpos[:] = model.qpos0
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        out[i] = data.ten_length[list(tendons)]
    return out


def _hip_grid(model: mujoco.MjModel, side: str, n: int = 7) -> np.ndarray:
    ranges = [
        model.jnt_range[model.joint(f"{j}_{side}").id]
        for j in ("hip_flexion", "hip_adduction", "hip_rotation")
    ]
    axes = [np.linspace(lo, hi, n) for lo, hi in ranges]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def reference_sigma(
    names: Sequence[str], f0: Sequence[float], l0: Sequence[float]
) -> float:
    """Implied specific tension ``sum(F0 L0) / sum(V)`` [N/cm2] of :data:`SIGMA_REFERENCE`.

    Args:
        names: Muscle names without side suffix (one side).
        f0: Their peak forces [N].
        l0: Their optimal fibre lengths [m].
    """
    work = dict(zip(names, np.asarray(f0) * np.asarray(l0) * 100, strict=True))
    num = sum(work[m] for ms, _ in SIGMA_REFERENCE.values() for m in ms)
    return float(num / sum(v for _, v in SIGMA_REFERENCE.values()))


def _native_l0(act: mujoco.MjsActuator) -> float:
    lo, hi = act.lengthrange
    return float((hi - lo) / (act.gainprm[1] - act.gainprm[0]))


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the deep rotators' paths and native muscles on both sides.

    Runs before scaling, so body scales, strength factors and the elastic pass
    act on them as on the other leg muscles. The parameters are solved on the
    right side and copied to the mirrored left one, so both sides match bit for
    bit. Idempotent.

    Args:
        spec: Uncompiled spec after the wrapping pass.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    del cfg
    if spec.actuator(muscle_name(MUSCLES[0], SIDES[0])) is not None:
        return spec
    for side in SIDES:
        _add_paths(spec, side)
    model = spec.copy().compile()
    ref = [m for ms, _ in SIGMA_REFERENCE.values() for m in ms]
    acts = [spec.actuator(f"{m}_r") for m in ref]
    sigma = reference_sigma(
        ref, [float(a.gainprm[2]) for a in acts], [_native_l0(a) for a in acts]
    )
    tendons = [model.tendon(f"{muscle_name(m, 'r')}_tendon").id for m in MUSCLES]
    grid = _lengths(model, tendons, "r", _hip_grid(model, "r"))
    slack_q = np.radians([SLACK_POSTURE_DEG[k] for k in SLACK_POSTURE_DEG])
    at_slack = _lengths(model, tendons, "r", slack_q[None])[0]
    for side in SIDES:
        piri = spec.actuator(f"piri_{side}")
        for k, muscle in enumerate(MUSCLES):
            a = ARCHITECTURE[muscle]
            l0 = a.fibre_cm / 100
            cos = float(np.cos(np.radians(a.pennation_deg)))
            lt = at_slack[k] - a.sarcomere_um / OPTIMAL_SARCOMERE_UM * l0 * cos
            lo, hi = float(grid[:, k].min()), float(grid[:, k].max())
            force = sigma * a.volume_cm3 / a.fibre_cm * cos
            prm = [(lo - lt) / l0, (hi - lt) / l0, force, *piri.gainprm[3:9], 0.0]
            act = spec.add_actuator(
                name=muscle_name(muscle, side),
                target=f"{muscle_name(muscle, side)}_tendon",
            )
            act.trntype = mujoco.mjtTrn.mjTRN_TENDON
            act.dyntype = piri.dyntype
            act.gaintype = piri.gaintype
            act.biastype = piri.biastype
            act.dynprm = list(piri.dynprm)
            act.gainprm = prm
            act.biasprm = prm
            act.lengthrange = [lo, hi]
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.ctrlrange = list(piri.ctrlrange)
            act.group = piri.group
    return spec


def _native(model: mujoco.MjModel, name: str) -> tuple[float, float]:
    """Peak force [N] and ``L0`` [m] of a native muscle of a compiled model."""
    i = model.actuator(name).id
    lo, hi = model.actuator_lengthrange[i]
    g = model.actuator_gainprm[i]
    return float(g[2]), float((hi - lo) / (g[1] - g[0]))


def sigma_ratio(model: mujoco.MjModel, cfg: FullbodyV2SpecConfig, side: str) -> float:
    """Specific tension the Rajagopal parameters of :data:`SIGMA_REFERENCE` imply over
    that of their native (unscaled) parameters on one side."""
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_source_table,
    )
    from myosuite.core.fullbody_v2.elastic_muscles import (  # noqa: PLC0415
        scaling_ratios,
    )

    rows = load_source_table("rajagopal2016")[1]
    ref = [m for ms, _ in SIGMA_REFERENCE.values() for m in ms]
    names = [f"{m}_{side}" for m in ref]
    length, force = scaling_ratios(model, cfg, names)
    f0, l0 = np.array([_native(model, n) for n in names]).T
    native = reference_sigma(ref, f0 / force, l0 / length)
    raj = reference_sigma(
        ref, [rows[n].f_max for n in names], [rows[n].l_opt for n in names]
    )
    return raj / native


def elastic_params(
    model: mujoco.MjModel, names: Sequence[str], ratio: dict[str, float]
) -> dict[str, np.ndarray]:
    """Elastic-muscle parameters of the named new muscles of a compiled native model.

    ``f_max`` is the native peak force over ``cos(alpha_0)`` times *ratio* of its
    side (:func:`sigma_ratio`), so the new muscles keep the specific tension of
    the converted neighbours; ``l_opt`` is the native ``L0`` (it carries body
    scaling), ``alpha_0`` the measured pennation and ``l_ts`` solved as in
    :func:`apply` on the compiled (scaled) path; geometry and force come from the
    right side for both (mirrored) sides, as in :func:`apply`. Activation,
    damping and curve parameters are piriformis' (same side).

    Args:
        model: The scaled native model the elastic pass converts.
        names: New-muscle actuator names.
        ratio: ``{"r": specific-tension ratio}`` (:func:`sigma_ratio`).

    Returns:
        Keyword arrays for :meth:`~myosuite.physics.elastic_muscle.ElasticMuscleParams.create`.
    """
    from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
        load_curve_params,
        load_source_table,
    )

    rows = load_source_table("rajagopal2016")[1]
    keys = ("f_max", "l_opt", "l_ts", "alpha_0", "v_max", "tau_act", "tau_deact")
    out: dict[str, list[float]] = {k: [] for k in (*keys, "fiber_damping")}
    curve_src = []
    for name in names:
        muscle, side = name.rsplit("_", 1)
        a = ARCHITECTURE[muscle]
        right = muscle_name(muscle, "r")
        f0, l0 = _native(model, right)
        alpha = float(np.radians(a.pennation_deg))
        slack_q = np.radians([SLACK_POSTURE_DEG[k] for k in SLACK_POSTURE_DEG])
        tendon = int(model.actuator_trnid[model.actuator(right).id, 0])
        lmt = float(_lengths(model, [tendon], "r", slack_q[None])[0, 0])
        lm = a.sarcomere_um / OPTIMAL_SARCOMERE_UM * l0
        sin = l0 * np.sin(alpha) / lm
        piri = rows[f"piri_{side}"]
        out["f_max"].append(f0 / np.cos(alpha) * ratio["r"])
        out["l_opt"].append(l0)
        out["l_ts"].append(lmt - lm * float(np.sqrt(1.0 - sin**2)))
        out["alpha_0"].append(alpha)
        out["v_max"].append(piri.v_max)
        out["tau_act"].append(piri.tau_act)
        out["tau_deact"].append(piri.tau_deact)
        out["fiber_damping"].append(piri.fiber_damping)
        curve_src.append(f"rajagopal2016:piri_{side}")
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(load_curve_params(curve_src))
    return res


def convert_elastic(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> None:
    """Turn the new native muscles into elastic muscles (called by the elastic pass).

    Runs before the Rajagopal muscles are converted, while their native
    parameters still give the native specific tension. A no-op without
    ``rajagopal2016`` among ``cfg.elastic_muscle_sources`` or when already done.
    """
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    if "rajagopal2016" not in cfg.elastic_muscle_sources:
        return
    gain = int(mujoco.mjtGain.mjGAIN_MUSCLE)
    names = [
        muscle_name(m, s)
        for s in SIDES
        for m in MUSCLES
        if spec.actuator(muscle_name(m, s)) is not None
        and int(spec.actuator(muscle_name(m, s)).gaintype) == gain
    ]
    if not names:
        return
    model = em.compile_spec(spec.copy())
    ratio = {"r": sigma_ratio(model, cfg, "r")}
    kw = elastic_params(model, names, ratio)
    params = em.ElasticMuscleParams.create(
        **kw,
        rigid_tendon_ratio_cutoff=np.ones(len(names)),
        substeps=cfg.elastic_muscle_substeps,
    )
    em.convert_spec_muscles(spec, names, params)


__all__ = [
    "ARCHITECTURE",
    "MUSCLES",
    "PELVIS_POINTS_MM",
    "SIGMA_REFERENCE",
    "STRENGTH_GROUP",
    "apply",
    "convert_elastic",
    "elastic_params",
    "femoral_points",
    "muscle_name",
    "reference_sigma",
    "sigma_ratio",
]
