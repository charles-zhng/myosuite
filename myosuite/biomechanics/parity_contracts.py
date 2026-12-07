# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.

"""Data contracts of the full-body model parity suite.

:class:`ParityScorecard` is the JSON record written by
``scripts/verify_fullbody_biomech.py`` for one model; :class:`OpenSimRefBundle`
locates and parses the OpenSim reference tables the suite compares against
(schema in ``biomech_refs/opensim_models/derived/README``). Units are SI
(m, rad, N, N·m, s) unless a field name says otherwise.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 1

Status = Literal["pass", "fail", "measured", "not_run", "error"]
STATUSES: tuple[str, ...] = ("pass", "fail", "measured", "not_run", "error")
Comparison = Literal["<", "<=", ">", ">=", "=="]


def jsonable(value: Any) -> Any:
    """*value* as plain JSON types: NumPy scalars/arrays unwrapped, non-finite floats as ``None``.

    Args:
        value: Nested mappings, sequences and scalars.

    Returns:
        The same structure built from ``dict``, ``list``, ``str``, ``int``,
        ``float``, ``bool`` and ``None``.
    """
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


@dataclasses.dataclass(frozen=True)
class Threshold:
    """A target a metric is compared against.

    Attributes:
        metric: Key in :attr:`CheckResult.metrics`.
        target: Target value.
        comparison: How ``metric`` must relate to ``target`` to meet it.
        unit: Unit of both.
        source: Where the target comes from (plan section, paper).
    """

    metric: str
    target: float
    comparison: Comparison
    unit: str = ""
    source: str = ""

    def met_by(self, value: float | None) -> bool | None:
        """Whether *value* meets the target (``None`` if there is no value)."""
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return None
        return {
            "<": value < self.target,
            "<=": value <= self.target,
            ">": value > self.target,
            ">=": value >= self.target,
            "==": value == self.target,
        }[self.comparison]


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Outcome of one check of the suite.

    Attributes:
        name: Check id, e.g. ``"static.symmetry"``.
        status: ``pass``/``fail`` when gated, ``measured`` for an ungated
            measurement, ``not_run`` (with ``reason``) or ``error``.
        metrics: Scalar metric values by name.
        thresholds: Targets the metrics were compared against.
        targets_met: For each threshold metric, whether its target is met
            (``None`` if the metric is missing).
        reason: Why the check was not run or errored, or notes on its scope.
        details: Supporting tables (worst offenders, per-item results).
        config: Settings the check ran with (integrator, sweep sizes, flags).
        runtime_s: Wall time of the check.
    """

    name: str
    status: Status
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    thresholds: tuple[Threshold, ...] = ()
    targets_met: dict[str, bool | None] = dataclasses.field(default_factory=dict)
    reason: str | None = None
    details: dict[str, Any] = dataclasses.field(default_factory=dict)
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    runtime_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form."""
        out = dataclasses.asdict(self)
        out["thresholds"] = [dataclasses.asdict(t) for t in self.thresholds]
        return jsonable(out)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckResult:
        """Inverse of :meth:`to_dict`."""
        kwargs = dict(data)
        kwargs["thresholds"] = tuple(Threshold(**t) for t in data.get("thresholds", ()))
        return cls(**kwargs)


@dataclasses.dataclass(frozen=True)
class ParityScorecard:
    """Scorecard of one model: provenance plus one :class:`CheckResult` per check.

    Attributes:
        model_id: Model identifier, e.g. ``"myo_sim:myofullbody"``.
        model_source: How the model was built (loader or callable path).
        model_digest: SHA-256 over every path-free field of the compiled model.
        model_summary: Sizes of the compiled model (nq, nv, nu, ...).
        git_sha: MyoSuite commit (``-dirty`` suffix with local changes).
        package_versions: Resolved versions of the simulation stack.
        created_utc: ISO-8601 creation time.
        host: Hostname and Slurm job id, if any.
        device: ``cpu`` or ``cuda``.
        gated: Whether statuses were gated on the thresholds (else ``measured``).
        checks: Results, in run order.
        schema_version: Version of this schema.
    """

    model_id: str
    model_source: str
    model_digest: str
    model_summary: dict[str, Any]
    git_sha: str
    package_versions: dict[str, str]
    created_utc: str
    host: str
    device: str
    gated: bool
    checks: tuple[CheckResult, ...]
    schema_version: int = SCHEMA_VERSION

    def check(self, name: str) -> CheckResult:
        """The result of check *name*.

        Raises:
            KeyError: If the scorecard has no such check.
        """
        for result in self.checks:
            if result.name == name:
                return result
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form."""
        out = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        out["checks"] = [c.to_dict() for c in self.checks]
        return jsonable(out)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParityScorecard:
        """Inverse of :meth:`to_dict`."""
        kwargs = dict(data)
        kwargs["checks"] = tuple(CheckResult.from_dict(c) for c in data["checks"])
        return cls(**kwargs)

    def to_json(self) -> str:
        """Indented JSON text."""
        return json.dumps(self.to_dict(), indent=1, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> ParityScorecard:
        """Inverse of :meth:`to_json`."""
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> Path:
        """Write the JSON to *path* (parents created) and return it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> ParityScorecard:
        """Read a scorecard written by :meth:`save`."""
        return cls.from_json(Path(path).read_text())

    def merged(self, other: ParityScorecard) -> ParityScorecard:
        """This scorecard with *other*'s checks added (a same-named check is replaced).

        Raises:
            ValueError: If the two scorecards are of different models.
        """
        if (other.model_id, other.model_digest) != (self.model_id, self.model_digest):
            raise ValueError(
                f"cannot merge scorecards of {self.model_id}@{self.model_digest[:12]} "
                f"and {other.model_id}@{other.model_digest[:12]}"
            )
        names = {c.name for c in other.checks}
        checks = tuple(c for c in self.checks if c.name not in names) + other.checks
        return dataclasses.replace(
            self, checks=checks, device=",".join(sorted({self.device, other.device}))
        )


# --- OpenSim reference tables ------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CoordinateRow:
    """``coordinates.csv``: one OpenSim coordinate."""

    coordinate: str
    joint: str
    range_min_rad: float
    range_max_rad: float
    default_rad: float
    locked: bool


@dataclasses.dataclass(frozen=True)
class MomentArmRow:
    """``moment_arms.csv``: moment arm (OpenSim sign) and MTU length at a sweep sample.

    ``moment_arm_m`` is OpenSim's ``computeMomentArm``, which is wrong for some wrapped
    paths (gastrocnemius at the knee, gluteus maximus at the hip); ``moment_arm_fd_m``,
    when present, is the exact ``-dL/dq`` by central difference and is the value to
    compare a MuJoCo tendon Jacobian against.
    """

    pose_id: str
    muscle: str
    coordinate: str
    angle_rad: float
    moment_arm_m: float
    mtu_length_m: float
    moment_arm_fd_m: float | None = None

    @property
    def reference_m(self) -> float:
        """``moment_arm_fd_m`` if present, else ``moment_arm_m``."""
        return (
            self.moment_arm_m if self.moment_arm_fd_m is None else self.moment_arm_fd_m
        )


@dataclasses.dataclass(frozen=True)
class MuscleParamRow:
    """``muscle_params.csv``: OpenSim muscle parameters."""

    muscle: str
    muscle_class: str
    max_isometric_force_n: float
    optimal_fiber_length_m: float
    tendon_slack_length_m: float
    pennation_angle_rad: float
    max_contraction_velocity_lopt_s: float


@dataclasses.dataclass(frozen=True)
class IsometricTorqueRow:
    """``isometric_torque.csv``: joint torque at full and zero activation at a sweep sample.

    The base columns use the tendon models of the ``.osim``; ``*_rigid_nm`` force every
    tendon rigid (the like-for-like comparison with MuJoCo's rigid-tendon muscles);
    ``*_fiber_only_*`` exclude the small active force of Millard's minimum activation.
    All use OpenSim's ``computeMomentArm``.
    """

    pose_id: str
    coordinate: str
    angle_rad: float
    torque_max_activation_nm: float
    torque_passive_nm: float
    torque_passive_fiber_only_nm: float | None = None
    torque_max_activation_rigid_nm: float | None = None
    torque_passive_fiber_only_rigid_nm: float | None = None


@dataclasses.dataclass(frozen=True)
class IsometricMuscleForceRow:
    """``isometric_muscle_force.csv``: one muscle's force at a sweep sample, tendon model and activation."""

    pose_id: str
    muscle: str
    coordinate: str
    angle_rad: float
    tendon_model: str
    activation_cmd: float
    moment_arm_m: float
    moment_arm_fd_m: float
    fiber_force_along_tendon_n: float
    passive_fiber_force_along_tendon_n: float


def _bool(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes")


def _optional_float(text: str | None) -> float | None:
    return None if text is None or not text.strip() else float(text)


_CONVERT = {"str": str, "float": float, "bool": _bool, "float | None": _optional_float}


def _read_rows(path: Path, row_type: type, keep: Any = None) -> list[Any]:
    """Rows of the CSV *path* as *row_type*, converting each field by its annotation.

    Fields with a default may be absent from the file; *keep* filters raw rows.
    """
    fields = {
        f.name: (str(f.type), f.default is dataclasses.MISSING)
        for f in dataclasses.fields(row_type)
    }
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {k for k, (_, required) in fields.items() if required} - set(
            reader.fieldnames or ()
        )
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        present = [k for k in fields if k in (reader.fieldnames or ())]
        return [
            row_type(**{k: _CONVERT[fields[k][0]](row[k]) for k in present})
            for row in reader
            if keep is None or keep(row)
        ]


@dataclasses.dataclass(frozen=True)
class OpenSimRefBundle:
    """The OpenSim reference tables of one model (e.g. ``derived/rajagopal2016``).

    Attributes:
        root: Directory holding the five tables.
        model_id: Name of the OpenSim model the tables come from.
    """

    root: Path
    model_id: str = "rajagopal2016"

    FILES = (
        "coordinates.csv",
        "poses.json",
        "moment_arms.csv",
        "muscle_params.csv",
        "isometric_torque.csv",
    )

    @property
    def coordinates_csv(self) -> Path:
        return Path(self.root) / "coordinates.csv"

    @property
    def poses_json(self) -> Path:
        return Path(self.root) / "poses.json"

    @property
    def moment_arms_csv(self) -> Path:
        return Path(self.root) / "moment_arms.csv"

    @property
    def muscle_params_csv(self) -> Path:
        return Path(self.root) / "muscle_params.csv"

    @property
    def isometric_torque_csv(self) -> Path:
        return Path(self.root) / "isometric_torque.csv"

    def missing(self) -> list[str]:
        """Names of the tables that do not exist."""
        return [f for f in self.FILES if not (Path(self.root) / f).is_file()]

    def coordinates(self) -> list[CoordinateRow]:
        """Rows of ``coordinates.csv``."""
        return _read_rows(self.coordinates_csv, CoordinateRow)

    def poses(self) -> dict[str, dict[str, float]]:
        """``poses.json``: coordinate values (rad, m) of each named pose."""
        raw = json.loads(self.poses_json.read_text())
        return {
            str(p): {str(c): float(v) for c, v in q.items()} for p, q in raw.items()
        }

    def moment_arms(self) -> list[MomentArmRow]:
        """Rows of ``moment_arms.csv``."""
        return _read_rows(self.moment_arms_csv, MomentArmRow)

    def muscle_params(self) -> list[MuscleParamRow]:
        """Rows of ``muscle_params.csv``."""
        return _read_rows(self.muscle_params_csv, MuscleParamRow)

    def isometric_torque(self) -> list[IsometricTorqueRow]:
        """Rows of ``isometric_torque.csv``."""
        return _read_rows(self.isometric_torque_csv, IsometricTorqueRow)

    @property
    def isometric_muscle_force_csv(self) -> Path:
        """Optional per-muscle forces (``isometric_muscle_force.csv``)."""
        return Path(self.root) / "isometric_muscle_force.csv"

    def isometric_muscle_force(
        self, tendon_model: str = "rigid"
    ) -> list[IsometricMuscleForceRow] | None:
        """Rows of ``isometric_muscle_force.csv`` for one tendon model, or ``None`` if the file is absent."""
        if not self.isometric_muscle_force_csv.is_file():
            return None
        return _read_rows(
            self.isometric_muscle_force_csv,
            IsometricMuscleForceRow,
            keep=lambda row: row["tendon_model"] == tendon_model,
        )


__all__ = [
    "SCHEMA_VERSION",
    "STATUSES",
    "CheckResult",
    "CoordinateRow",
    "IsometricMuscleForceRow",
    "IsometricTorqueRow",
    "MomentArmRow",
    "MuscleParamRow",
    "OpenSimRefBundle",
    "ParityScorecard",
    "Threshold",
    "jsonable",
]
