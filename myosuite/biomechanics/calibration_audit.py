# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle-level audit of the strength calibration against measured anatomy.

What each shipped strength variant (:mod:`myosuite.core.fullbody_v2.strength_variants`)
does to every muscle, and how the resulting muscle quantities compare with
measurements: share of regional muscle volume, implied specific tension, fibre
operating length at the cadaver posture, tendon strain at maximal force. It also
splits joint torques into per-muscle contributions, so that a recalibration with
measured cross-sections as constraints can be dry-run (``scripts/fullbody_v2/
calibration_audit.py``).

Model quantities (CPU MuJoCo, float64): ``F0`` is the peak isometric force
(:func:`~myosuite.biomechanics.fullbody_parity.peak_isometric_force`), ``L0`` the
optimal fibre length (elastic ``l_opt``, rigid ``(lmax - lmin) / (range1 - range0)``).
Taking muscle volume proportional to ``F0 L0`` assumes one specific tension per
muscle; the leg muscles of the source model (Rajagopal 2016) were built that way
(``F0 = 60 N/cm2 x V / L0``), so their ``F0 L0`` share is the source's volume share.

Grading follows the project rules: ``gating`` when at least two independent
measurements agree (``mean +/- 2 SD`` overlap) or one large-sample norm exists,
otherwise informational.
"""

from __future__ import annotations

import dataclasses
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.biomechanics.upper_limb_refs import Measurement, agree, within_any
from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

# ------------------------------------------------------------------ references

ARNOLD2010 = (
    "Arnold, Ward, Lieber & Delp 2010, Ann Biomed Eng 38:269, Table 1 and Sec. "
    "'Muscle-tendon parameters' (Ward et al. 2009 data: 21 cadavers, 12 F / 9 M, "
    "82.5 +/- 9.4 yr; fibre length normalised to 2.7 um; PCSA = volume / optimal "
    "fibre length; means only)"
)
WARD2009 = (
    "Ward, Eng, Smallwood & Lieber 2009, Clin Orthop Relat Res 467:1074, Table 3 "
    "(21 cadavers; sarcomere length at fixation)"
)
RIEM2026 = (
    "Riem et al. 2026, J Appl Physiol 140:1, supplement Table S1 (MRI; CC BY 4.0; "
    "lower-extremity volume fractions, mean +/- SD; n not read)"
)
HANDSFIELD2014 = (
    "Handsfield, Meyer, Hart, Abel & Blemker 2014, J Biomech 47:631 (MRI, 24 young "
    "adults), volume fractions as reprinted in Riem 2026 Table S1"
)

WARD2009_PCSA_CM2: Mapping[str, float] = {
    "addbrev": 5.0,
    "addlong": 6.5,
    "addmag": 21.3,
    "bflh": 11.6,
    "bfsh": 5.2,
    "edl": 5.7,
    "ehl": 2.7,
    "fdl": 4.5,
    "fhl": 7.2,
    "gaslat": 9.9,
    "gasmed": 21.4,
    "glmax": 30.4,
    "glmed": 36.1,
    "grac": 2.3,
    "iliacus": 10.2,
    "perbrev": 5.0,
    "perlong": 10.7,
    "psoas": 7.9,
    "recfem": 13.9,
    "sart": 1.9,
    "semimem": 19.1,
    "semiten": 4.9,
    "soleus": 58.8,
    "tibant": 11.0,
    "tibpost": 14.8,
    "vasint": 16.8,
    "vaslat": 37.0,
    "vasmed": 23.7,
}
"""Cadaver PCSA [cm2] of Ward 2009 as listed in Arnold 2010 Table 1 (one leg;
elderly donors: a lower bound for young adults, Arnold 2010 cites 19-40 % atrophy)."""

WARD2009_FIBRE_CM: Mapping[str, float] = {
    "addbrev": 10.3,
    "addlong": 10.8,
    "addmagDist": 17.7,
    "addmagIsch": 15.6,
    "addmagMid": 13.8,
    "addmagProx": 10.6,
    "bflh": 9.8,
    "bfsh": 11.0,
    "edl": 6.9,
    "ehl": 7.5,
    "fdl": 4.5,
    "fhl": 5.3,
    "gaslat": 5.9,
    "gasmed": 5.1,
    "glmax1": 14.7,
    "glmax2": 15.7,
    "glmax3": 16.7,
    "glmed1": 7.3,
    "glmed2": 7.3,
    "glmed3": 7.3,
    "grac": 22.8,
    "iliacus": 10.7,
    "perbrev": 4.5,
    "perlong": 5.1,
    "psoas": 11.7,
    "recfem": 7.6,
    "sart": 40.3,
    "semimem": 6.9,
    "semiten": 19.3,
    "soleus": 4.4,
    "tibant": 6.8,
    "tibpost": 3.8,
    "vasint": 9.9,
    "vaslat": 9.9,
    "vasmed": 9.7,
}
"""Optimal fibre length [cm] of Ward 2009 as listed in Arnold 2010 Table 1."""

WARD2009_POSTURE_DEG: Mapping[str, float] = {
    "hip_flexion": -7.0,
    "hip_adduction": -2.0,
    "knee_angle": 0.0,
    "ankle_angle": -40.0,
}
"""Mean fixation posture of Ward's cadavers in the model's convention (Arnold 2010:
7 deg hip extension, 2 deg abduction, knee 0, 40 deg plantarflexion)."""

OPTIMAL_SARCOMERE_UM = 2.7
"""Optimal sarcomere length Ward 2009 and Arnold 2010 normalise to [um]."""

WARD2009_SARCOMERE_UM: Mapping[str, tuple[float, float]] = {
    "psoas": (3.11, 0.28),
    "iliacus": (3.02, 0.18),
    "recfem": (2.42, 0.30),
    "sart": (3.11, 0.19),
    "grac": (3.24, 0.21),
    "addlong": (3.00, 0.37),
    "addbrev": (2.91, 0.25),
    "addmag": (2.19, 0.32),
    "glmax": (2.60, 0.36),
    "glmed": (2.40, 0.18),
    "semimem": (2.61, 0.25),
    "semiten": (2.89, 0.28),
    "bflh": (2.35, 0.28),
    "bfsh": (3.31, 0.17),
}
"""Sarcomere length at fixation [um], mean and SD (Ward 2009 Table 3, as transcribed
by the g69 hip check; not re-read here: the full text was not accessible). Single
source: informational."""

LEG_MUSCLES: Mapping[str, tuple[str, ...]] = {
    "gluteus maximus": ("glmax1", "glmax2", "glmax3"),
    "adductor magnus": ("addmagDist", "addmagIsch", "addmagMid", "addmagProx"),
    "gluteus medius": ("glmed1", "glmed2", "glmed3"),
    "psoas major": ("psoas",),
    "iliacus": ("iliacus",),
    "sartorius": ("sart",),
    "adductor longus": ("addlong",),
    "gluteus minimus": ("glmin1", "glmin2", "glmin3"),
    "adductor brevis": ("addbrev",),
    "gracilis": ("grac",),
    "tensor fasciae latae": ("tfl",),
    "piriformis": ("piri",),
    "vastus lateralis": ("vaslat",),
    "vastus medialis": ("vasmed",),
    "vastus intermedius": ("vasint",),
    "rectus femoris": ("recfem",),
    "semimembranosus": ("semimem",),
    "biceps femoris: long head": ("bflh",),
    "semitendinosus": ("semiten",),
    "biceps femoris: short head": ("bfsh",),
    "soleus": ("soleus",),
    "gastrocnemius: medial head": ("gasmed",),
    "gastrocnemius: lateral head": ("gaslat",),
    "tibialis anterior": ("tibant",),
    "fibulari": ("perbrev", "perlong"),
    "tibialis posterior": ("tibpost",),
    "phalangeal extensors": ("edl", "ehl"),
    "flexor hallucis longus": ("fhl",),
    "flexor digitorum longus": ("fdl",),
}
"""Measured lower-limb muscle (Riem 2026 naming) -> model muscles (no side suffix).
Pectineus, obturators, quadratus femoris, gemelli and popliteus have no model muscle."""

RIEM2026_LEG_PCT: Mapping[str, tuple[float, float]] = {
    "gluteus maximus": (13.17, 1.23),
    "adductor magnus": (8.37, 1.08),
    "gluteus medius": (4.83, 0.46),
    "psoas major": (3.51, 0.57),
    "iliacus": (2.36, 0.29),
    "sartorius": (2.11, 0.33),
    "adductor longus": (2.34, 0.28),
    "gluteus minimus": (1.39, 0.17),
    "adductor brevis": (1.37, 0.17),
    "gracilis": (1.38, 0.20),
    "tensor fasciae latae": (0.99, 0.20),
    "piriformis": (0.61, 0.15),
    "vastus lateralis": (12.6, 1.31),
    "vastus medialis": (6.49, 0.60),
    "vastus intermedius": (3.57, 0.42),
    "rectus femoris": (3.51, 0.45),
    "semimembranosus": (3.35, 0.40),
    "biceps femoris: long head": (2.83, 0.36),
    "semitendinosus": (2.64, 0.32),
    "biceps femoris: short head": (1.28, 0.19),
    "soleus": (6.10, 0.82),
    "gastrocnemius: medial head": (3.56, 0.61),
    "gastrocnemius: lateral head": (2.05, 0.36),
    "tibialis anterior": (1.56, 0.18),
    "fibulari": (1.69, 0.27),
    "tibialis posterior": (1.26, 0.25),
    "phalangeal extensors": (1.21, 0.16),
    "flexor hallucis longus": (0.94, 0.13),
    "flexor digitorum longus": (0.31, 0.06),
}
"""Riem 2026 Table S1, this study's lower-extremity volume fraction [%] (mapped muscles)."""

HANDSFIELD2014_LEG_PCT: Mapping[str, tuple[float, float]] = {
    "gluteus maximus": (11.93, 1.02),
    "adductor magnus": (7.86, 0.86),
    "gluteus medius": (4.54, 0.62),
    "psoas major": (3.80, 0.61),
    "iliacus": (2.48, 0.31),
    "sartorius": (2.29, 0.29),
    "adductor longus": (2.26, 0.34),
    "gluteus minimus": (1.47, 0.19),
    "adductor brevis": (1.47, 0.23),
    "gracilis": (1.46, 0.23),
    "tensor fasciae latae": (0.89, 0.27),
    "piriformis": (0.61, 0.17),
    "vastus lateralis": (11.66, 1.06),
    "vastus medialis": (6.06, 0.56),
    "vastus intermedius": (3.84, 0.60),
    "rectus femoris": (3.79, 0.51),
    "semimembranosus": (3.46, 0.43),
    "biceps femoris: long head": (2.92, 0.43),
    "semitendinosus": (2.60, 0.34),
    "biceps femoris: short head": (1.40, 0.30),
    "soleus": (6.21, 0.80),
    "gastrocnemius: medial head": (3.62, 0.48),
    "gastrocnemius: lateral head": (2.11, 0.42),
    "tibialis anterior": (1.91, 0.23),
    "fibulari": (1.83, 0.28),
    "tibialis posterior": (1.49, 0.24),
    "phalangeal extensors": (1.44, 0.14),
    "flexor hallucis longus": (1.09, 0.19),
    "flexor digitorum longus": (0.43, 0.11),
}
"""Handsfield 2014 volume fraction [%] as reprinted in Riem 2026 Table S1 (literature column)."""

HANDSFIELD_DOCX = Path("muscle_architecture/handsfield2014/mmc1.docx")
"""Handsfield 2014 supplement under ``$MYOSUITE_BIOMECH_REFS`` (restricted licence:
read at run time, never copied)."""

HANDSFIELD_NAMES: Mapping[str, str] = {
    "gluteus maximus": "gluteus maximus",
    "adductor magnus": "adductor magnus",
    "gluteus medius": "gluteus medius",
    "psoas major": "psoas",
    "iliacus": "iliacus",
    "sartorius": "sartorius",
    "adductor longus": "adductor longus",
    "gluteus minimus": "gluteus minimus",
    "adductor brevis": "adductor brevis",
    "gracilis": "gracilis",
    "tensor fasciae latae": "tensor fasciae latae",
    "piriformis": "piriformis",
    "vastus lateralis": "vastus lateralis",
    "vastus medialis": "vastus medialis",
    "vastus intermedius": "vastus intermedius",
    "rectus femoris": "rectus femoris",
    "semimembranosus": "semimembranosus",
    "biceps femoris: long head": "biceps femoris: l.h.",
    "semitendinosus": "semitendinosus",
    "biceps femoris: short head": "biceps femoris: s.h.",
    "soleus": "soleus",
    "gastrocnemius: medial head": "med gastrocnemius",
    "gastrocnemius: lateral head": "lat gastrocnemius",
    "tibialis anterior": "tibialis anterior",
    "fibulari": "peroneals (brev/long)",
    "tibialis posterior": "tibialis posterior",
    "phalangeal extensors": "extensors (EDL/EHL)",
    "flexor hallucis longus": "flexor hallucis longus",
    "flexor digitorum longus": "flexor digit. longus",
}
"""Our muscle keys -> row names of the Handsfield supplement's regression table."""

SPECIFIC_TENSION_BAND = (15.0, 100.0)
"""Implied specific tension [N/cm2] the strength calibration accepts
(``make_strength_variants.SPECIFIC_TENSION_RANGE``: the range Rajagopal 2016 cites)."""

PERSAD2024_BEST = 26.8
"""Persad et al. 2024 (J Appl Physiol; systematic review of in-vivo human whole-muscle
specific tension, abstract only): recommended value [N/cm2]; published range 2-73."""


def _renormalised(
    table: Mapping[str, tuple[float, float]], keys: Sequence[str]
) -> dict[str, tuple[float, float]]:
    total = sum(table[k][0] for k in keys)
    return {k: (100 * table[k][0] / total, 100 * table[k][1] / total) for k in keys}


def leg_volume_refs() -> dict[str, list[Measurement]]:
    """Measured volume fractions [%] of :data:`LEG_MUSCLES`, renormalised to them."""
    keys = list(LEG_MUSCLES)
    out: dict[str, list[Measurement]] = {k: [] for k in keys}
    for table, src, sample in (
        (RIEM2026_LEG_PCT, RIEM2026, "MRI, healthy adults (n not read)"),
        (HANDSFIELD2014_LEG_PCT, HANDSFIELD2014, "MRI, 24 young adults"),
    ):
        for k, (m, s) in _renormalised(table, keys).items():
            out[k].append(Measurement(m, s, src, sample))
    return out


def handsfield_regressions(path: str | Path) -> dict[str, tuple[float, float]]:
    """Handsfield 2014 volume regressions on height x mass, ``V = b1 m h + b2`` [cm3].

    Read from the supplement (``mmc1.docx``, regression table) at run time.

    Returns:
        Our muscle key -> ``(b1 [cm3/(kg m)], b2 [cm3])``.
    """
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    rows: dict[str, list[str]] = {}
    tables = list(root.iter(ns + "tbl"))
    for tr in tables[2].iter(ns + "tr"):
        cells = [
            "".join(t.text or "" for t in tc.iter(ns + "t")).strip()
            for tc in tr.iter(ns + "tc")
        ]
        if cells and cells[0]:
            rows[cells[0]] = cells
    out = {}
    for key, name in HANDSFIELD_NAMES.items():
        c = [x for x in rows[name][1:] if x]
        out[key] = (float(c[4]), float(c[5]))
    return out


# --------------------------------------------------------------------- probes


def base(name: str) -> str:
    """Actuator name without its side suffix."""
    return re.sub(r"_(r|l)$", "", name)


def muscle_ids(model: mujoco.MjModel) -> list[int]:
    """Muscle actuators of the right side (``*_r``) and the unsided right arm."""
    return [
        a
        for a in fp.muscle_actuators(model)
        if not model.actuator(a).name.endswith("_l")
    ]


def muscle_parameters(model: mujoco.MjModel) -> dict[str, dict[str, Any]]:
    """Per muscle: ``F0`` [N], ``L0`` [m], tendon slack [m] (elastic), ``vmax``
    [L0/s], tendon strain at ``F0`` and passive-curve strains (elastic)."""
    elastic = em.elastic_actuator_mask(model)
    out: dict[str, dict[str, Any]] = {}
    for a in muscle_ids(model):
        name = model.actuator(a).name
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            out[name] = {
                "elastic": True,
                "rigid_branch": bool(p.rigid[0]),
                "f0_n": float(p.f_max[0]),
                "l0_m": float(p.l_opt[0]),
                "l_ts_m": float(p.l_ts[0]),
                "vmax": float(p.v_max[0]),
                "tendon_strain_at_f0": float(p.tendon_strain[0]),
                "passive_strain_at_zero": float(p.passive_fiber_strain_at_zero[0]),
                "passive_strain_at_f0": float(p.passive_fiber_strain[0]),
            }
        else:
            lo, hi = model.actuator_lengthrange[a]
            g = model.actuator_gainprm[a]
            out[name] = {
                "elastic": False,
                "rigid_branch": True,
                "f0_n": fp.peak_isometric_force(model, a),
                "l0_m": float((hi - lo) / (g[1] - g[0])),
                "lengthrange_m": [float(lo), float(hi)],
                "vmax": float(g[6]),
            }
    return out


def calibration_knobs(cfg: Any, model: mujoco.MjModel) -> dict[str, dict[str, float]]:
    """What a builder config's calibration fields do to each muscle.

    ``k_force`` (``strength_factors``), ``k_length`` (``optimal_length_factors``),
    ``slack_shift`` (``tendon_slack_shifts``, in units of ``L0``), ``k_vmax``
    (``max_velocity_factors``) and ``passive_shift`` (``passive_strain_shifts``).
    """
    fields = {
        "k_force": ("strength_factors", 1.0),
        "k_length": ("optimal_length_factors", 1.0),
        "slack_shift": ("tendon_slack_shifts", 0.0),
        "k_vmax": ("max_velocity_factors", 1.0),
        "passive_shift": ("passive_strain_shifts", 0.0),
    }
    out = {}
    for a in muscle_ids(model):
        row = {}
        for key, (field, neutral) in fields.items():
            vals = getattr(cfg, field)
            row[key] = neutral if vals is None else float(vals[a])
        out[model.actuator(a).name] = row
    return out


def posture_qpos(
    model: mujoco.MjModel, posture_deg: Mapping[str, float], side: str = "r"
) -> np.ndarray:
    """``qpos0`` with the named joint stems (side appended) at *posture_deg*, couplings projected."""
    q = model.qpos0.copy()
    for stem, deg in posture_deg.items():
        q[model.jnt_qposadr[model.joint(f"{stem}_{side}").id]] = math.radians(deg)
    project_joint_couplings(JointCouplings.from_model(model), q)
    return q


def fibre_state(
    model: mujoco.MjModel, qpos: np.ndarray, activation: float = 0.0
) -> dict[str, dict[str, float]]:
    """Normalised fibre length (``lm / L0``), tendon strain and tension at static
    equilibrium at *qpos* with every muscle at *activation*.

    Rigid MuJoCo muscles: ``range0 + (L - lmin) / L0`` (no tendon).
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_fwdPosition(model, data)
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for a in muscle_ids(model):
        lmt = float(data.actuator_length[a])
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            st = em.isometric_state(p, np.array([lmt]), activation)
            out[model.actuator(a).name] = {
                "lm_norm": float(st.fiber_length[0]),
                "tendon_strain": float(st.tendon_strain[0]),
                "tension_n": float(st.tension[0]),
            }
        else:
            lo, hi = model.actuator_lengthrange[a]
            g = model.actuator_gainprm[a]
            l0 = (hi - lo) / (g[1] - g[0])
            out[model.actuator(a).name] = {
                "lm_norm": float(g[0] + (lmt - lo) / l0),
                "tendon_strain": 0.0,
                "tension_n": float("nan"),
            }
    return out


def tendon_stiffness_at_f0(model: mujoco.MjModel, name: str) -> float:
    """Tendon stiffness [N/mm] of an elastic muscle at ``F0`` (``NaN`` for rigid ones)."""
    a = model.actuator(name).id
    if not em.elastic_actuator_mask(model)[a]:
        return float("nan")
    p = em.ElasticMuscleParams.from_model(model, [a])
    if p.rigid[0]:
        return float("nan")
    e0, h = float(p.tendon_strain[0]), 1e-5
    lt = np.array([1 + e0 - h, 1 + e0 + h])
    df = np.diff(em.tendon_force_length(lt, p))[0] / (2 * h)
    return float(p.f_max[0] * df / (p.l_ts[0] * 1000.0))


def leg_volume_fractions(
    params: Mapping[str, Mapping[str, float]], side: str = "r"
) -> dict[str, float]:
    """Share [%] of :data:`LEG_MUSCLES` in their summed ``F0 L0``."""
    v = {
        k: sum(
            params[f"{m}_{side}"]["f0_n"] * params[f"{m}_{side}"]["l0_m"] for m in ms
        )
        for k, ms in LEG_MUSCLES.items()
    }
    total = sum(v.values())
    return {k: 100 * x / total for k, x in v.items()}


def leg_volume_check(fractions: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Each leg muscle's share against the two MRI studies (pass: within 2 SD of either)."""
    refs = leg_volume_refs()
    return {
        k: {
            "model_pct": fractions[k],
            "refs": [(r.mean, r.sd) for r in refs[k]],
            "gating": agree(refs[k]),
            "pass": within_any(fractions[k], refs[k]),
        }
        for k in LEG_MUSCLES
    }


def ward_pcsa_key(muscle: str) -> str:
    """Key of :data:`WARD2009_PCSA_CM2` that a model leg muscle belongs to."""
    b = base(muscle)
    for k in ("glmax", "glmed", "addmag"):
        if b.startswith(k):
            return k
    return b


def leg_specific_tension(
    params: Mapping[str, Mapping[str, float]],
    mass_kg: float,
    height_m: float,
    regressions: Mapping[str, tuple[float, float]] | None = None,
    side: str = "r",
) -> dict[str, dict[str, float]]:
    """Implied specific tension [N/cm2] of each measured leg muscle.

    ``cadaver``: summed ``F0`` over Ward's PCSA (elderly cadavers, unscaled).
    ``in_vivo``: summed ``F0`` over Handsfield's regression volume at
    ``mass_kg x height_m`` divided by the ``F0``-weighted Ward optimal fibre length
    (the source model's construction; *regressions* from
    :func:`handsfield_regressions`, skipped when ``None``).
    """
    out: dict[str, dict[str, float]] = {}
    for k, ms in LEG_MUSCLES.items():
        names = [f"{m}_{side}" for m in ms]
        f0 = sum(params[n]["f0_n"] for n in names)
        row: dict[str, float] = {"f0_n": f0}
        wk = {ward_pcsa_key(n) for n in names}
        if len(wk) == 1 and next(iter(wk)) in WARD2009_PCSA_CM2:
            row["cadaver"] = f0 / WARD2009_PCSA_CM2[next(iter(wk))]
        elif all(w in WARD2009_PCSA_CM2 for w in wk):
            row["cadaver"] = f0 / sum(WARD2009_PCSA_CM2[w] for w in wk)
        lf = [WARD2009_FIBRE_CM.get(m) for m in ms]
        if regressions is not None and all(x is not None for x in lf):
            b1, b2 = regressions[k]
            vol = b1 * mass_kg * height_m + b2
            w = np.array([params[n]["f0_n"] for n in names])
            l_cm = float(np.dot(w, lf) / w.sum())
            row["volume_cm3"] = vol
            row["pcsa_cm2"] = vol / l_cm
            row["in_vivo"] = f0 / (vol / l_cm)
        out[k] = row
    return out


def ward_operating_lengths(
    model: mujoco.MjModel, side: str = "r"
) -> dict[str, dict[str, float]]:
    """Normalised fibre length at Ward's fixation posture against Ward's sarcomere length / 2.7 um."""
    state = fibre_state(model, posture_qpos(model, WARD2009_POSTURE_DEG, side))
    out = {}
    for name, s in state.items():
        if not name.endswith(f"_{side}"):
            continue
        key = ward_pcsa_key(name)
        if key not in WARD2009_SARCOMERE_UM:
            continue
        mean, sd = WARD2009_SARCOMERE_UM[key]
        out[name] = {
            "model": s["lm_norm"],
            "ward_mean": mean / OPTIMAL_SARCOMERE_UM,
            "ward_sd": sd / OPTIMAL_SARCOMERE_UM,
            "z": (s["lm_norm"] - mean / OPTIMAL_SARCOMERE_UM)
            / (sd / OPTIMAL_SARCOMERE_UM),
        }
    return out


# ------------------------------------------------------------ torque splitting


def torque_contributions(geometry: Any) -> np.ndarray:
    """Per-muscle active torque ``(S, M)`` [N m] of a ``ProtocolGeometry`` at unit multipliers.

    Sums over muscles to :func:`~myosuite.biomechanics.cmaes_calibration.torque_numpy`
    (fixed torques excluded). Rigid and elastic tensions both scale linearly with a
    peak-force multiplier (the elastic tendon curve is normalised by ``F_max``), so
    ``contributions @ k`` is the torque of per-muscle multipliers ``k``.
    """
    from myosuite.core.muscle_strength import scaled_lengthrange  # noqa: PLC0415

    g = geometry

    def tension(act: np.ndarray) -> np.ndarray:
        out = np.zeros_like(g.arm)
        ones = np.ones(g.n_muscles)
        lr = scaled_lengthrange(g.lengthrange, g.gainprm[:, :2], ones)
        for m in np.flatnonzero(~g.elastic):
            gp, bp = g.gainprm[m], g.biasprm[m]
            for s in range(g.n_samples):
                gain = mujoco.mju_muscleGain(
                    g.length[s, m], g.velocity[s, m], lr[m], 0.0, gp[:9]
                )
                bias = mujoco.mju_muscleBias(g.length[s, m], lr[m], 0.0, bp[:9])
                out[s, m] = -(gain * act[s, m] + bias)
        ela = np.flatnonzero(g.elastic)
        if ela.size:
            p = em.ElasticMuscleParams.from_prm(
                g.dynprm[ela], g.gainprm[ela], g.biasprm[ela]
            )
            for s in range(g.n_samples):
                out[s, ela] = em.isometric_state(
                    p, g.length[s, ela], act[s, ela]
                ).tension
        return out

    t = tension(g.activation)
    if g.active_only:
        t = t - tension(np.zeros_like(g.activation))
    return t * g.arm


def specific_tension(f0_n: float, pcsa_cm2: float) -> float:
    """``F0 / PCSA`` [N/cm2]."""
    return f0_n / pcsa_cm2


def summarise(values: Sequence[float]) -> dict[str, float]:
    """Median and range of *values*."""
    a = np.asarray(values, float)
    return {"median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}


@dataclasses.dataclass(frozen=True)
class Body:
    """An audited body.

    Attributes:
        name: Body label.
        variant: Strength variant, ``None`` for an uncalibrated control.
        control: Label of the uncalibrated body the variant was fitted on.
    """

    name: str
    variant: str | None
    control: str


CONTROLS = ("v2_rigid", "v2_elastic", "native_rigid")
"""Uncalibrated bodies the variants are fitted on."""

NEW_GEOMETRY_TOGGLES = (
    "fix_toe_range",
    "fix_windlass_pulley",
    "enable_knee_capsule",
    "enable_hip_capsule",
    "enable_deep_hip_rotators",
    "fix_forefoot_contacts",
    "enable_foot_intrinsics",
    "fix_gastrocnemius_condyles",
    "fix_lumbar_range",
    "enable_thoracic_spine",
    "enable_leg_inertia",
    "enable_arm_inertia",
    "fix_wrist_range",
    "fix_wrist_wraps",
    "fix_trunk_muscle_paths",
    "fix_thoracic_erector_paths",
    "fix_clavicle_length",
    "fix_trunk_mass",
    "fix_spine_passive",
    "enable_thoracic_extensors",
    "fix_toe_axis",
    "fix_shoulder_fibre_lengths",
)
"""Pass toggles added by the new geometry (on the elastic ``v2`` body) the
measured-PCSA strength variant is fitted on."""

V2_TOGGLES = (
    "fix_hands",
    "fix_phantom_inertia",
    "fix_symmetry",
    "fix_couplings",
    "enable_v4_wraps",
    "enable_ligaments",
    "segment_passive_params",
    "enable_muscle_params",
    "enable_elliptic_contacts",
)
"""Pass toggles on in the ``v2`` body before the new geometry."""


def new_geometry_toggles() -> dict[str, bool]:
    """Every pass toggle of the new geometry, set explicitly (elastic muscles apart)."""
    from myosuite.core.fullbody_v2.config import pass_toggles  # noqa: PLC0415

    on = {*V2_TOGGLES, *NEW_GEOMETRY_TOGGLES}
    return {t: t in on for t in pass_toggles() if t != "enable_elastic_muscles"}


NEW_GEOMETRY_BODIES = {
    "new_none": None,
    "new_calf": "ref_male_calf_elastic",
    "new_pcsa": "ref_male_pcsa",
}
"""Bodies on the new geometry: no strength calibration, the calibrated default's and
the measured-PCSA variant (``strength_calibration``)."""


def new_geometry_config(strength_calibration: str | None) -> Any:
    """The new geometry (elastic leg muscles, :data:`NEW_GEOMETRY_TOGGLES` on), every
    other pass toggle at the ``v2`` body's, with *strength_calibration*."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return FullbodyV2SpecConfig.rigid(
        enable_elastic_muscles=True,
        enable_fingers=False,
        strength_calibration=strength_calibration,
        **new_geometry_toggles(),
    )


def audited_bodies(variants: Sequence[str]) -> list[Body]:
    """The controls, every variant, ``default`` (the default body, calibrated with
    ``ref_male_pcsa``) and the new-geometry bodies."""
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        load_strength_variants,
    )

    records = load_strength_variants()["variants"]
    out = [Body(c, None, c) for c in CONTROLS]
    for v in variants:
        b = records[v]["base_config"]
        tendon = "elastic" if b["enable_elastic_muscles"] else "rigid"
        out.append(Body(v, v, f"{b['passes']}_{tendon}"))
    out.append(Body("default", "ref_male_pcsa", "new_none"))
    out += [Body(n, v, "new_none") for n, v in NEW_GEOMETRY_BODIES.items()]
    return out


def body_config(body: Body) -> Any:
    """Builder config of *body*."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    if body.name in NEW_GEOMETRY_BODIES:
        return new_geometry_config(body.variant)
    if body.variant is None:
        elastic = body.name.endswith("elastic")
        if body.name.startswith("native"):
            return FullbodyV2SpecConfig.all_passes_off(enable_elastic_muscles=elastic)
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=elastic)
    if body.name == "default":
        return FullbodyV2SpecConfig()
    return strength_variant(body.variant)


def compile_body(body: Body) -> mujoco.MjModel:
    """Compiled CPU model of *body*."""
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(body_config(body)))


__all__ = [
    "ARNOLD2010",
    "CONTROLS",
    "HANDSFIELD2014_LEG_PCT",
    "HANDSFIELD_DOCX",
    "LEG_MUSCLES",
    "NEW_GEOMETRY_BODIES",
    "NEW_GEOMETRY_TOGGLES",
    "V2_TOGGLES",
    "OPTIMAL_SARCOMERE_UM",
    "PERSAD2024_BEST",
    "RIEM2026_LEG_PCT",
    "SPECIFIC_TENSION_BAND",
    "WARD2009_FIBRE_CM",
    "WARD2009_PCSA_CM2",
    "WARD2009_POSTURE_DEG",
    "WARD2009_SARCOMERE_UM",
    "Body",
    "audited_bodies",
    "base",
    "body_config",
    "calibration_knobs",
    "compile_body",
    "fibre_state",
    "handsfield_regressions",
    "leg_specific_tension",
    "leg_volume_check",
    "leg_volume_fractions",
    "leg_volume_refs",
    "muscle_ids",
    "muscle_parameters",
    "new_geometry_config",
    "new_geometry_toggles",
    "posture_qpos",
    "specific_tension",
    "summarise",
    "tendon_stiffness_at_f0",
    "torque_contributions",
    "ward_operating_lengths",
    "ward_pcsa_key",
]
