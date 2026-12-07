# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-muscle Hill parameters of the OpenSim source models of ``myofullbody``.

These data files hold the parameters:

- ``opensim_sources.json``: one entry per OpenSim source model of a myo_sim
  component (legs: Rajagopal 2016; arm: MoBL-ARMS 4.1; intrinsic finger
  muscles: 2nd-Hand; torso: Christophy 2012 ``Lumbar_C_210``), with its status
  (``available`` or ``not_staged``), the myo_sim muscle names it owns and, when
  available, its parameter table. An entry may rename muscles (``name_map``,
  myo_sim -> OpenSim), restrict its muscles (``muscle_filter`` regex) and own
  the mirrored left side (``mirror_suffix``). ``unsourced`` gives the reason for
  each myo_sim muscle no source owns.
- ``opensim_muscle_params_<source>.csv``: one row per OpenSim muscle, written by
  :func:`regenerate_tables` from the staged ``biomech_refs`` OpenSim tables (in the
  package or in the external reference folder, per
  :data:`~myosuite.core.fullbody_v2.reference_data.DATA_FILE_LOCATIONS`); its
  ``#`` header records the sha256 of the ``.osim`` and of the derived table. Sources
  marked ``millard_curves`` also ship each muscle's Millard curve parameters
  (:func:`load_curve_params`).
- ``slow_twitch_fractions.csv``: per-muscle slow-twitch fibre fraction, with a
  citation and ``verified``/``unverified`` status per row.

Adding a second source model is a data change: stage its ``.osim`` and derived
``muscle_params.csv``, run :func:`regenerate_tables`, and its registry entry
turns ``available``.

:func:`mujoco_equivalent_params` recovers the parameters MuJoCo's rigid-tendon
muscle actually uses. MuJoCo normalises the actuator length ``L`` (tendon length
times gear) by an optimal length ``L0`` and offset ``LT`` that it derives at
compile time from ``lengthrange = (L_min, L_max)`` and the normalised operating
range ``(r0, r1) = gainprm[0:2]``: the muscle is at ``r0`` at ``L_min`` and at
``r1`` at ``L_max``, so

- ``L0 = (L_max - L_min) / (r1 - r0)`` is the optimal fibre length (no
  pennation: the fibre lies along the tendon);
- ``LT = L_min - r0 * L0`` is the rigid tendon length, so ``(L - LT) / L0`` is the
  normalised fibre length;
- ``F_max = gainprm[2]``, or ``gainprm[3] / acc0`` when ``gainprm[2] < 0``; it acts
  along the tendon, so it compares with OpenSim's ``F_max * cos(alpha_0)``;
- ``vmax = gainprm[6]`` in ``L0/s``; ``tau_act, tau_deact = dynprm[0:2]``.

These are the same formulas as
:func:`myosuite.biomechanics.metabolics.mujoco_muscle_inputs`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.reference_data import data_file, data_file_dir
from myosuite.physics.elastic_muscle import muscle_actuator_mask

DATA_DIR = Path(__file__).resolve().parent
SOURCES_FILE = DATA_DIR / "opensim_sources.json"
SLOW_TWITCH_FILE = DATA_DIR / "slow_twitch_fractions.csv"

# Columns of the derived OpenSim table (biomech_refs README) -> shipped column.
_DERIVED_COLUMNS: dict[str, str] = {
    "max_isometric_force_n": "f_max_n",
    "optimal_fiber_length_m": "l_opt_m",
    "tendon_slack_length_m": "l_ts_m",
    "pennation_angle_rad": "alpha_0_rad",
    "max_contraction_velocity_lopt_s": "v_max_lopt_s",
    "activation_time_constant": "tau_act_s",
    "deactivation_time_constant": "tau_deact_s",
    "fiber_damping": "fiber_damping",
    "ignore_tendon_compliance": "rigid_tendon",
}
_NAMES_FILE = "opensim_models/myo_sim_muscle_names.json"
# Millard curve properties of the derived table -> shipped column, written for sources
# whose registry entry sets ``millard_curves`` (names follow
# ``myosuite.physics.elastic_muscle.ElasticMuscleParams``).
_CURVE_COLUMNS: dict[str, str] = {
    "ActiveForceLengthCurve.min_norm_active_fiber_length": "afl_min_length",
    "ActiveForceLengthCurve.transition_norm_fiber_length": "afl_transition_length",
    "ActiveForceLengthCurve.max_norm_active_fiber_length": "afl_max_length",
    "ActiveForceLengthCurve.shallow_ascending_slope": "afl_shallow_slope",
    "ActiveForceLengthCurve.minimum_value": "afl_min_value",
    "FiberForceLengthCurve.strain_at_zero_force": "passive_fiber_strain_at_zero",
    "FiberForceLengthCurve.strain_at_one_norm_force": "passive_fiber_strain",
    "TendonForceLengthCurve.strain_at_one_norm_force": "tendon_strain",
    "ForceVelocityCurve.concentric_slope_at_vmax": "fv_concentric_slope_at_vmax",
    "ForceVelocityCurve.concentric_slope_near_vmax": "fv_concentric_slope_near_vmax",
    "ForceVelocityCurve.isometric_slope": "fv_isometric_slope",
    "ForceVelocityCurve.eccentric_slope_at_vmax": "fv_eccentric_slope_at_vmax",
    "ForceVelocityCurve.eccentric_slope_near_vmax": "fv_eccentric_slope_near_vmax",
    "ForceVelocityCurve.max_eccentric_velocity_force_multiplier": "fv_max_eccentric_multiplier",
    "ForceVelocityCurve.concentric_curviness": "fv_concentric_curviness",
    "ForceVelocityCurve.eccentric_curviness": "fv_eccentric_curviness",
}
# Optional curve properties OpenSim fills from the strains when empty ("()"); the
# elastic muscle reproduces only that default, so a set value is refused.
_UNSET_CURVE_COLUMNS = (
    "FiberForceLengthCurve.stiffness_at_low_force",
    "FiberForceLengthCurve.stiffness_at_one_norm_force",
    "FiberForceLengthCurve.curviness",
    "TendonForceLengthCurve.stiffness_at_one_norm_force",
    "TendonForceLengthCurve.norm_force_at_toe_end",
    "TendonForceLengthCurve.curviness",
)


@dataclass(frozen=True)
class SlowTwitchFallback:
    """An explicit value for muscles without a sourced slow-twitch fraction.

    Attributes:
        value: Fraction in ``[0, 1]``.
        name: Where the value comes from; recorded in each filled row's source.
    """

    value: float
    name: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(
                f"slow-twitch fraction must be in [0, 1], got {self.value}"
            )


OPENSIM_DEFAULT_SLOW_TWITCH = SlowTwitchFallback(
    0.5,
    "OpenSim Umberger2010/Bhargava2004 probe default ratio_slow_twitch_fibers",
)
"""OpenSim's metabolic-probe default, as a fallback the caller must opt into."""


@dataclass(frozen=True)
class OpenSimMuscleRow:
    """One muscle of an OpenSim source table.

    Attributes:
        muscle: OpenSim muscle name.
        source: Source model id (key of ``opensim_sources.json``).
        f_max: Maximum isometric force [N].
        l_opt: Optimal fibre length [m].
        l_ts: Tendon slack length [m].
        alpha_0: Pennation angle at optimal fibre length [rad].
        v_max: Maximum contraction velocity [l_opt/s].
        tau_act: Activation time constant [s].
        tau_deact: Deactivation time constant [s].
        fiber_damping: Millard fibre damping [-]; NaN for muscle classes
            without the property (Thelen, Schutte).
        rigid_tendon: ``ignore_tendon_compliance`` in the source model.
        curve: Millard curve parameters by shipped column name (``_CURVE_COLUMNS``);
            empty for sources without curve columns.
    """

    muscle: str
    source: str
    f_max: float
    l_opt: float
    l_ts: float
    alpha_0: float
    v_max: float
    tau_act: float
    tau_deact: float
    fiber_damping: float
    rigid_tendon: bool
    curve: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SlowTwitchRow:
    """Slow-twitch fibre fraction of one muscle (both sides).

    Attributes:
        muscle: OpenSim muscle name without the side suffix.
        fraction: Slow-twitch (type I) fraction in ``[0, 1]``.
        status: ``verified`` (traced to a primary or clearly attributed
            source) or ``unverified``.
        citation: Short citation of the value.
        location: Where in the source the value is (table, file, line).
        note: How the value was derived (e.g. averaged or mapped from a muscle).
    """

    muscle: str
    fraction: float
    status: str
    citation: str
    location: str
    note: str


@dataclass(frozen=True)
class MuscleParamArrays:
    """OpenSim parameters aligned to a compiled model's actuators.

    Every array has shape ``(nu,)``. Entries of invalid rows are NaN.

    Attributes:
        names: Actuator names.
        valid: True where OpenSim parameters were found.
        reason: Empty where valid, else why not (e.g. source not staged).
        source: ``<source id>:<OpenSim muscle>`` where valid, else empty.
        f_max: Maximum isometric force [N].
        l_opt: Optimal fibre length [m].
        l_ts: Tendon slack length [m].
        alpha_0: Pennation angle at optimal fibre length [rad].
        v_max: Maximum contraction velocity [l_opt/s].
        tau_act: Activation time constant [s].
        tau_deact: Deactivation time constant [s].
        fiber_damping: Millard fibre damping [-].
        rigid_tendon: Source model ignores tendon compliance (False if invalid).
        slow_twitch_fraction: Slow-twitch fibre fraction.
        slow_twitch_valid: True where the fraction comes from the table.
        slow_twitch_status: ``verified``, ``unverified``, ``fallback`` or ``""``.
        slow_twitch_source: Citation, ``fallback:<name>`` or ``""``.
    """

    names: tuple[str, ...]
    valid: np.ndarray
    reason: tuple[str, ...]
    source: tuple[str, ...]
    f_max: np.ndarray
    l_opt: np.ndarray
    l_ts: np.ndarray
    alpha_0: np.ndarray
    v_max: np.ndarray
    tau_act: np.ndarray
    tau_deact: np.ndarray
    fiber_damping: np.ndarray
    rigid_tendon: np.ndarray
    slow_twitch_fraction: np.ndarray
    slow_twitch_valid: np.ndarray
    slow_twitch_status: tuple[str, ...]
    slow_twitch_source: tuple[str, ...]


@dataclass(frozen=True)
class MujocoMuscleEquivalent:
    """Hill parameters of MuJoCo's rigid-tendon muscles, one per actuator.

    Arrays have shape ``(nu,)``; non-muscle actuators are NaN. See the module
    docstring for the recovery formulas.

    Attributes:
        names: Actuator names.
        is_muscle: Actuator uses MuJoCo's muscle gain.
        f_max: Peak isometric force along the tendon [N].
        l_opt: Optimal fibre length ``L0`` [m].
        l_tendon: Rigid tendon length ``LT`` [m].
        v_max: Maximum shortening velocity [L0/s].
        tau_act: Activation time constant [s].
        tau_deact: Deactivation time constant [s].
        lmin: Lower normalised length where active force vanishes.
        lmax: Upper normalised length where active force vanishes.
        fvmax: Eccentric force-velocity plateau relative to ``f_max``.
        passive_f_max: ``F_max`` of the passive term, from ``biasprm``.
        passive_l_opt: ``L0`` of the passive term, from ``biasprm``.
        passive_l_tendon: ``LT`` of the passive term, from ``biasprm``.
        passive_lmax: ``lmax`` of the passive term, from ``biasprm``.
        fpmax: MuJoCo's passive scale: the passive force is
            ``fpmax * passive_f_max / 2`` at ``(1 + passive_lmax) / 2``.

    MuJoCo evaluates the passive force from ``biasprm`` independently of
    ``gainprm``; the ``passive_*`` fields equal the active ones unless a model
    sets the two apart (myo_sim's ``SUPSP`` does; the ``muscle_params`` pass
    gives the passive curve its own ``lmax``).
    """

    names: tuple[str, ...]
    is_muscle: np.ndarray
    f_max: np.ndarray
    l_opt: np.ndarray
    l_tendon: np.ndarray
    v_max: np.ndarray
    tau_act: np.ndarray
    tau_deact: np.ndarray
    lmin: np.ndarray
    lmax: np.ndarray
    fvmax: np.ndarray
    passive_f_max: np.ndarray
    passive_l_opt: np.ndarray
    passive_l_tendon: np.ndarray
    passive_lmax: np.ndarray
    fpmax: np.ndarray

    @property
    def gain_bias_consistent(self) -> np.ndarray:
        """``(nu,)`` True where active and passive describe the same muscle.

        Physically that is the same peak force, optimal fibre length and tendon
        length (myo_sim's ``SUPSP`` differs in all three). The passive curve's
        shape (``passive_lmax``, ``fpmax``) may differ from the active curve's
        by design, as in :mod:`~myosuite.core.fullbody_v2.muscle_params`.
        """
        return (
            np.isclose(self.f_max, self.passive_f_max)
            & np.isclose(self.l_opt, self.passive_l_opt)
            & np.isclose(self.l_tendon, self.passive_l_tendon)
        )


@dataclass(frozen=True)
class MuscleParamDiff:
    """OpenSim original vs current MuJoCo parameters of one muscle.

    Attributes:
        name: Actuator name.
        f_max_osim_along_tendon: OpenSim ``F_max * cos(alpha_0)`` [N].
        f_max_mujoco: MuJoCo ``F_max`` [N].
        l_opt_osim: OpenSim optimal fibre length [m].
        l_opt_mujoco: MuJoCo ``L0`` [m].
        l_ts_osim: OpenSim tendon slack length [m].
        l_tendon_mujoco: MuJoCo rigid tendon length ``LT`` [m].
        mtu_opt_osim: OpenSim ``l_ts + l_opt * cos(alpha_0)`` [m], the
            musculotendon length at optimal fibre length and slack tendon.
        mtu_opt_mujoco: MuJoCo ``LT + L0`` [m].
        v_max_osim: OpenSim ``v_max`` [l_opt/s].
        v_max_mujoco: MuJoCo ``vmax`` [L0/s].
    """

    name: str
    f_max_osim_along_tendon: float
    f_max_mujoco: float
    l_opt_osim: float
    l_opt_mujoco: float
    l_ts_osim: float
    l_tendon_mujoco: float
    mtu_opt_osim: float
    mtu_opt_mujoco: float
    v_max_osim: float
    v_max_mujoco: float

    @property
    def f_max_ratio(self) -> float:
        """MuJoCo over OpenSim peak force along the tendon."""
        return self.f_max_mujoco / self.f_max_osim_along_tendon

    @property
    def l_opt_ratio(self) -> float:
        """MuJoCo ``L0`` over OpenSim ``l_opt``."""
        return self.l_opt_mujoco / self.l_opt_osim

    @property
    def l_tendon_diff(self) -> float:
        """MuJoCo ``LT`` minus OpenSim ``l_ts`` [m]."""
        return self.l_tendon_mujoco - self.l_ts_osim

    @property
    def mtu_opt_diff(self) -> float:
        """MuJoCo minus OpenSim musculotendon length at optimum [m]."""
        return self.mtu_opt_mujoco - self.mtu_opt_osim


def read_commented_csv(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Read a CSV whose leading ``# key: value`` lines carry metadata.

    Args:
        path: CSV file.

    Returns:
        The metadata and the rows as dicts keyed by the header.
    """
    meta: dict[str, str] = {}
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            meta[key.strip()] = value.strip()
        elif line.strip():
            lines.append(line)
    return meta, list(csv.DictReader(lines))


def load_sources() -> dict[str, dict]:
    """The source-model registry (``opensim_sources.json``), keyed by source id."""
    return json.loads(SOURCES_FILE.read_text())["sources"]


def load_unsourced() -> dict[str, str]:
    """Right-side myo_sim muscles that no source owns, with the reason."""
    return json.loads(SOURCES_FILE.read_text()).get("unsourced", {})


def _float(s: str) -> float:
    return float(s) if s else math.nan


def load_source_table(
    source: str,
) -> tuple[dict[str, str], dict[str, OpenSimMuscleRow]]:
    """Metadata header and rows of an available source's parameter table.

    Args:
        source: Source id with status ``available``.

    Returns:
        ``(metadata, rows by OpenSim muscle name)``.

    Raises:
        ValueError: If the source is not available.
        MissingReferenceDataError: If the external table is absent.
    """
    entry = load_sources()[source]
    if entry["status"] != "available":
        raise ValueError(f"source {source!r} is {entry['status']}: {entry['reason']}")
    meta, raw = read_commented_csv(data_file(entry["table"]))
    rows = {
        r["muscle"]: OpenSimMuscleRow(
            muscle=r["muscle"],
            source=source,
            f_max=_float(r["f_max_n"]),
            l_opt=_float(r["l_opt_m"]),
            l_ts=_float(r["l_ts_m"]),
            alpha_0=_float(r["alpha_0_rad"]),
            v_max=_float(r["v_max_lopt_s"]),
            tau_act=_float(r["tau_act_s"]),
            tau_deact=_float(r["tau_deact_s"]),
            fiber_damping=_float(r["fiber_damping"]),
            rigid_tendon=r["rigid_tendon"] == "true",
            curve={c: _float(r[c]) for c in _CURVE_COLUMNS.values() if c in r},
        )
        for r in raw
    }
    return meta, rows


def load_curve_params(sources: Sequence[str]) -> dict[str, np.ndarray]:
    """Millard curve parameters of muscles named ``"<source id>:<OpenSim muscle>"``.

    Args:
        sources: Entries of :attr:`MuscleParamArrays.source`.

    Returns:
        One ``(len(sources),)`` array per curve column of ``_CURVE_COLUMNS``; NaN where
        the source table has no curve columns.
    """
    tables: dict[str, dict[str, OpenSimMuscleRow]] = {}
    out = {c: np.full(len(sources), np.nan) for c in _CURVE_COLUMNS.values()}
    for i, s in enumerate(sources):
        sid, muscle = s.split(":", 1)
        if sid not in tables:
            tables[sid] = load_source_table(sid)[1]
        for c, v in tables[sid][muscle].curve.items():
            out[c][i] = v
    return out


def load_slow_twitch() -> dict[str, SlowTwitchRow]:
    """Slow-twitch fractions by side-less OpenSim muscle name."""
    _, raw = read_commented_csv(SLOW_TWITCH_FILE)
    return {
        r["muscle"]: SlowTwitchRow(
            muscle=r["muscle"],
            fraction=float(r["fraction"]),
            status=r["status"],
            citation=r["citation"],
            location=r["location"],
            note=r["note"],
        )
        for r in raw
    }


def _strip_side(name: str) -> str:
    return name[:-2] if name.endswith(("_r", "_l")) else name


def _is_muscle(model: mujoco.MjModel) -> np.ndarray:
    return np.asarray(model.actuator_gaintype, dtype=int) == int(
        mujoco.mjtGain.mjGAIN_MUSCLE
    )


def assign_sources(names: Sequence[str]) -> list[tuple[str, str]]:
    """Map actuator names to ``(source id, OpenSim muscle name)``.

    A name owned by no source maps to ``("", "")``. A source's ``name_map``
    renames myo_sim muscles to their OpenSim names (MoBL-ARMS: ``FDS5`` is
    ``FDSL``). A source with a ``mirror_suffix`` (the left arm is mirrored from
    the right at build time) also owns ``<name><suffix>`` for each of its muscles.
    """
    sources = load_sources()
    owner: dict[str, tuple[str, str]] = {}
    for sid, entry in sources.items():
        rename = entry.get("name_map", {})
        for muscle in entry["myo_sim_muscles"]:
            owner[muscle] = (sid, rename.get(muscle, muscle))
            suffix = entry.get("mirror_suffix")
            if suffix:
                owner[muscle + suffix] = owner[muscle]
    return [owner.get(n, ("", "")) for n in names]


def load_muscle_params(
    model: mujoco.MjModel,
    slow_twitch_fallback: SlowTwitchFallback | None = None,
    only_sources: Sequence[str] | None = None,
) -> MuscleParamArrays:
    """OpenSim Hill parameters for each actuator of a compiled ``myofullbody``.

    Works with or without fingers: rows follow ``model``'s actuator order.
    Native MuJoCo muscles and elastic (user-actuator) muscles both count.

    Args:
        model: Compiled model.
        slow_twitch_fallback: Value for muscles without a sourced slow-twitch
            fraction; ``None`` leaves them NaN and ``slow_twitch_valid`` False.
        only_sources: Load only these sources' tables (the others' muscles are
            invalid, reason ``not loaded``); ``None`` loads every available one.

    Returns:
        The aligned arrays and validity masks.

    Raises:
        MissingReferenceDataError: If a table to load is in the absent external
            reference folder.
    """
    names = tuple(model.actuator(i).name for i in range(model.nu))
    is_muscle = muscle_actuator_mask(model)
    sources = load_sources()
    tables = {
        sid: load_source_table(sid)[1]
        for sid, e in sources.items()
        if e["status"] == "available" and (only_sources is None or sid in only_sources)
    }
    slow = load_slow_twitch()
    unsourced = load_unsourced()

    nu = len(names)
    out = {
        c: np.full(nu, np.nan)
        for c in (
            "f_max",
            "l_opt",
            "l_ts",
            "alpha_0",
            "v_max",
            "tau_act",
            "tau_deact",
            "fiber_damping",
            "slow_twitch_fraction",
        )
    }
    valid = np.zeros(nu, bool)
    rigid = np.zeros(nu, bool)
    st_valid = np.zeros(nu, bool)
    reason, source, st_status, st_source = [], [], [], []
    for i, (name, (sid, muscle)) in enumerate(zip(names, assign_sources(names))):
        row = tables.get(sid, {}).get(muscle)
        if not is_muscle[i]:
            why = "not a muscle actuator"
        elif not sid:
            base = name[:-2] if name.endswith("_l") else name
            why = unsourced.get(base, "no OpenSim source model owns this muscle")
        elif sid not in tables and sources[sid]["status"] == "available":
            why = f"source {sid} not loaded"
        elif sid not in tables:
            e = sources[sid]
            why = f"source {sid} ({e['model']}) {e['status']}: {e['reason']}"
        elif row is None:
            why = f"{muscle!r} missing from the {sid} table"
        else:
            why = ""
        reason.append(why)
        source.append(f"{sid}:{muscle}" if row is not None and not why else "")
        if row is not None and not why:
            valid[i] = True
            rigid[i] = row.rigid_tendon
            for c in (
                "f_max",
                "l_opt",
                "l_ts",
                "alpha_0",
                "v_max",
                "tau_act",
                "tau_deact",
                "fiber_damping",
            ):
                out[c][i] = getattr(row, c)
        st = slow.get(_strip_side(muscle)) if row is not None else None
        if st is not None:
            out["slow_twitch_fraction"][i] = st.fraction
            st_valid[i] = True
            st_status.append(st.status)
            st_source.append(st.citation)
        elif slow_twitch_fallback is not None and is_muscle[i]:
            out["slow_twitch_fraction"][i] = slow_twitch_fallback.value
            st_status.append("fallback")
            st_source.append(f"fallback:{slow_twitch_fallback.name}")
        else:
            st_status.append("")
            st_source.append("")
    return MuscleParamArrays(
        names=names,
        valid=valid,
        reason=tuple(reason),
        source=tuple(source),
        rigid_tendon=rigid,
        slow_twitch_valid=st_valid,
        slow_twitch_status=tuple(st_status),
        slow_twitch_source=tuple(st_source),
        **out,
    )


def _recover(
    prm: np.ndarray, lr: np.ndarray, acc0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        l_opt = (lr[:, 1] - lr[:, 0]) / (prm[:, 1] - prm[:, 0])
        f_max = np.where(prm[:, 2] > 0, prm[:, 2], prm[:, 3] / acc0)
    return f_max, l_opt, lr[:, 0] - prm[:, 0] * l_opt


def mujoco_equivalent_params(model: mujoco.MjModel) -> MujocoMuscleEquivalent:
    """Recover ``F_max``, ``L0`` and ``LT`` of MuJoCo's rigid-tendon muscles.

    Args:
        model: Compiled model (``lengthrange`` and ``acc0`` are set at compile).

    Returns:
        Per-actuator equivalent parameters; NaN for non-muscle actuators.
    """
    is_muscle = _is_muscle(model)
    gain = np.asarray(model.actuator_gainprm[:, :9], dtype=float)
    bias = np.asarray(model.actuator_biasprm[:, :9], dtype=float)
    lr = np.asarray(model.actuator_lengthrange, dtype=float)
    acc0 = np.asarray(model.actuator_acc0, dtype=float)
    f_max, l_opt, l_tendon = _recover(gain, lr, acc0)
    pf_max, pl_opt, pl_tendon = _recover(bias, lr, acc0)

    def masked(x: np.ndarray) -> np.ndarray:
        return np.where(is_muscle, x, np.nan)

    return MujocoMuscleEquivalent(
        names=tuple(model.actuator(i).name for i in range(model.nu)),
        is_muscle=is_muscle,
        f_max=masked(f_max),
        l_opt=masked(l_opt),
        l_tendon=masked(l_tendon),
        v_max=masked(gain[:, 6]),
        tau_act=masked(np.asarray(model.actuator_dynprm[:, 0], dtype=float)),
        tau_deact=masked(np.asarray(model.actuator_dynprm[:, 1], dtype=float)),
        lmin=masked(gain[:, 4]),
        lmax=masked(gain[:, 5]),
        fvmax=masked(gain[:, 8]),
        passive_f_max=masked(pf_max),
        passive_l_opt=masked(pl_opt),
        passive_l_tendon=masked(pl_tendon),
        passive_lmax=masked(bias[:, 5]),
        fpmax=masked(bias[:, 7]),
    )


def mujoco_equivalent_force(
    eq: MujocoMuscleEquivalent,
    length: np.ndarray,
    velocity: np.ndarray,
    activation: np.ndarray,
) -> np.ndarray:
    """Tension [N, positive] of MuJoCo's muscle from the recovered parameters.

    Evaluates MuJoCo's muscle curves (``mju_muscleGain``/``mju_muscleBias``) on
    ``l = (L - LT) / L0`` and ``v = V / (L0 vmax)``, using only the recovered
    ``F_max``, ``L0``, ``LT`` (active and passive) and the curve shape
    parameters, so it checks the recovery against MuJoCo's own force.

    Args:
        eq: Recovered parameters.
        length: Actuator lengths ``(nu,)`` [m].
        velocity: Actuator velocities ``(nu,)`` [m/s].
        activation: Activations ``(nu,)``.

    Returns:
        ``F_max a f_L f_V + F_max,passive f_P`` per actuator.
    """
    lm = (np.asarray(length) - eq.l_tendon) / eq.l_opt
    v = np.asarray(velocity) / (eq.l_opt * eq.v_max)
    a = 0.5 * (eq.lmin + 1.0)
    b = 0.5 * (1.0 + eq.lmax)
    fl = np.select(
        [
            (lm < eq.lmin) | (lm > eq.lmax),
            lm <= a,
            lm <= 1.0,
            lm <= b,
        ],
        [
            0.0,
            0.5 * ((lm - eq.lmin) / (a - eq.lmin)) ** 2,
            1.0 - 0.5 * ((1.0 - lm) / (1.0 - a)) ** 2,
            1.0 - 0.5 * ((lm - 1.0) / (b - 1.0)) ** 2,
        ],
        0.5 * ((eq.lmax - lm) / (eq.lmax - b)) ** 2,
    )
    y = eq.fvmax - 1.0
    fv = np.select(
        [v <= -1.0, v <= 0.0, v <= y],
        [0.0, (v + 1.0) ** 2, eq.fvmax - (y - v) ** 2 / y],
        eq.fvmax,
    )
    lp = (np.asarray(length) - eq.passive_l_tendon) / eq.passive_l_opt
    bp = 0.5 * (1.0 + eq.passive_lmax)
    x = (lp - 1.0) / (bp - 1.0)
    fp = np.select(
        [lp <= 1.0, lp <= bp],
        [0.0, eq.fpmax * 0.5 * x**2],
        eq.fpmax * (0.5 + (lp - bp) / (bp - 1.0)),
    )
    active = eq.f_max * np.asarray(activation) * fl * fv
    return active + eq.passive_f_max * fp


def compare_with_mujoco(
    model: mujoco.MjModel, params: MuscleParamArrays | None = None
) -> list[MuscleParamDiff]:
    """OpenSim vs MuJoCo parameters for every actuator with OpenSim parameters.

    Args:
        model: Compiled model.
        params: Output of :func:`load_muscle_params` for *model*; loaded if None.

    Returns:
        One entry per valid actuator, in actuator order.
    """
    params = load_muscle_params(model) if params is None else params
    eq = mujoco_equivalent_params(model)
    out = []
    for i in np.flatnonzero(params.valid & eq.is_muscle):
        cos_a = float(np.cos(params.alpha_0[i]))
        out.append(
            MuscleParamDiff(
                name=params.names[i],
                f_max_osim_along_tendon=float(params.f_max[i]) * cos_a,
                f_max_mujoco=float(eq.f_max[i]),
                l_opt_osim=float(params.l_opt[i]),
                l_opt_mujoco=float(eq.l_opt[i]),
                l_ts_osim=float(params.l_ts[i]),
                l_tendon_mujoco=float(eq.l_tendon[i]),
                mtu_opt_osim=float(params.l_ts[i] + params.l_opt[i] * cos_a),
                mtu_opt_mujoco=float(eq.l_tendon[i] + eq.l_opt[i]),
                v_max_osim=float(params.v_max[i]),
                v_max_mujoco=float(eq.v_max[i]),
            )
        )
    return out


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_entry(manifest: Mapping, path: str) -> dict:
    """Entry of a ``biomech_refs`` manifest for one file.

    Args:
        manifest: Parsed ``manifest.json`` with an ``entries`` list.
        path: The file's path relative to the refs directory.

    Returns:
        The manifest entry (``path``, ``sha256``, ...).

    Raises:
        KeyError: If *path* is not in the manifest.
    """
    for entry in manifest["entries"]:
        if entry["path"] == path:
            return entry
    raise KeyError(f"{path} is not in the biomech_refs manifest")


def regenerate_tables(
    refs_dir: Path,
    out_dir: Path | None = None,
    source: str = "rajagopal2016",
) -> Path:
    """Rewrite ``opensim_muscle_params_<source>.csv`` from staged ``biomech_refs``.

    Reads ``opensim_models/derived/<source>/muscle_params.csv`` and checks its
    sha256, and that of the source ``.osim``, against ``manifest.json``. The
    registry entry of *source* must already name the ``.osim`` path. Also
    refreshes every registry entry's ``myo_sim_muscles`` from
    ``myo_sim_muscle_names.json``.

    Args:
        refs_dir: The ``biomech_refs`` root.
        out_dir: Where to write the table and the registry; ``None`` writes the
            table where :data:`~myosuite.core.fullbody_v2.reference_data.DATA_FILE_LOCATIONS`
            puts it (external tables under *refs_dir*) and the registry to the
            package data directory.
        source: Source id in ``opensim_sources.json``.

    Returns:
        Path of the written table.

    Raises:
        ValueError: If a staged file's sha256 differs from the manifest.
    """
    refs_dir = Path(refs_dir)
    manifest = json.loads((refs_dir / "manifest.json").read_text())
    entry = load_sources()[source]
    derived_rel = f"opensim_models/derived/{source}/muscle_params.csv"
    shas = {}
    for rel in (entry["osim_path"], derived_rel):
        expected = manifest_entry(manifest, rel)["sha256"]
        actual = sha256_file(refs_dir / rel)
        if actual != expected:
            raise ValueError(f"{rel}: sha256 {actual} != manifest {expected}")
        shas[rel] = actual

    with (refs_dir / derived_rel).open() as f:
        rows = list(csv.DictReader(f))
    columns = dict(_DERIVED_COLUMNS)
    if entry.get("millard_curves"):
        columns.update(_CURVE_COLUMNS)
        for r in rows:
            set_ = [c for c in _UNSET_CURVE_COLUMNS if r.get(c, "()") not in ("", "()")]
            if set_:
                raise ValueError(f"{r['muscle']}: unsupported curve properties {set_}")
    name = f"opensim_muscle_params_{source}.csv"
    table_dir = data_file_dir(name, refs_dir) if out_dir is None else Path(out_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    out = table_dir / name
    header = [
        f"# source: {source}",
        f"# model: {entry['model']}",
        f"# osim: biomech_refs/{entry['osim_path']}",
        f"# osim_sha256: {shas[entry['osim_path']]}",
        f"# derived_table: biomech_refs/{derived_rel}",
        f"# derived_table_sha256: {shas[derived_rel]}",
        "# generator: myosuite.core.fullbody_v2.data.opensim_params.regenerate_tables",
        "# units: N, m, rad, l_opt/s, s",
    ]
    with out.open("w", newline="") as f:
        f.write("\n".join(header) + "\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["muscle", *columns.values()])
        for r in rows:
            # Columns a muscle class lacks (Thelen: fiber_damping) are left empty.
            writer.writerow([r["muscle"], *(r.get(c, "") for c in columns)])

    registry = json.loads(SOURCES_FILE.read_text())
    names = json.loads((refs_dir / _NAMES_FILE).read_text())["files"]
    for sid, e in registry["sources"].items():
        e["myo_sim_muscles"] = _owned_muscles(refs_dir, sid, e, names)
    registry_dir = DATA_DIR if out_dir is None else Path(out_dir)
    (registry_dir / SOURCES_FILE.name).write_text(json.dumps(registry, indent=2) + "\n")
    return out


def _owned_muscles(
    refs_dir: Path, sid: str, entry: Mapping, names: Mapping[str, list[str]]
) -> list[str]:
    """The component's myo_sim muscles that pass the filter and, once the source
    is available, exist (after renaming) in its derived OpenSim table."""
    owned = names[entry["myo_sim_component"]]
    if entry.get("muscle_filter"):
        owned = [n for n in owned if re.search(entry["muscle_filter"], n)]
    if entry["status"] == "available":
        with (refs_dir / f"opensim_models/derived/{sid}/muscle_params.csv").open() as f:
            osim = {r["muscle"] for r in csv.DictReader(f)}
        rename = entry.get("name_map", {})
        owned = [n for n in owned if rename.get(n, n) in osim]
    return owned
