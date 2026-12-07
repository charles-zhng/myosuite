# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Location of the OpenSim-derived tables and of the external reference data.

The OpenSim source models, the tables derived from them, and the gait, strength
and joint-load data live in one external folder that is not distributed with the
repository (layout and sources: ``myosuite/core/fullbody_v2/README.md``). The
tables the builder reads stay in the package; :data:`DATA_FILE_LOCATIONS` says
which. The external folder is looked up in this order:

1. the environment variable :data:`ENV_VAR`;
2. a folder ``biomech_refs`` next to the repository root.

Nothing here touches the file system at import time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

ENV_VAR = "MYOSUITE_BIOMECH_REFS"
"""Environment variable naming the reference-data folder."""

README = "myosuite/core/fullbody_v2/README.md"
"""The note that describes the reference data."""

TABLES_DIR = "myosuite_fullbody_v2"
"""Subfolder with the tables extracted from the OpenSim models for ``myofullbody_v2``."""

PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"
"""The package's own data directory."""

DATA_FILE_LOCATIONS: dict[str, Literal["package", "external"]] = {
    "opensim_muscle_params_rajagopal2016.csv": "package",
    "opensim_muscle_params_mobl_arms.csv": "external",
    "opensim_muscle_params_second_hand.csv": "external",
    "opensim_muscle_params_christophy2012_lumbar_c210.csv": "external",
    "neck_muscles.csv": "package",
    "neck_path_points.csv": "package",
    "neck_skeleton.json": "package",
    "wrapping_rajagopal_refs.json": "external",
    "wrapping_rajagopal_knee_pose.json": "external",
}
"""Where each table extracted from an OpenSim model lives: the package data
directory, or :data:`TABLES_DIR` of the external folder. Moving a table is a change
of its entry here (plus moving the file)."""

_REPO_ROOT = Path(__file__).resolve().parents[3]


class MissingReferenceDataError(FileNotFoundError):
    """A file or folder of the external reference data is absent."""


def biomech_refs_root() -> Path:
    """The reference-data folder (``$MYOSUITE_BIOMECH_REFS``, else ``../biomech_refs``).

    The folder need not exist.
    """
    env = os.environ.get(ENV_VAR)
    return Path(env).expanduser() if env else _REPO_ROOT.parent / "biomech_refs"


def missing_biomech_refs(*relative: str | Path) -> list[str]:
    """The entries of *relative* (paths under the root) that do not exist."""
    root = biomech_refs_root()
    return [str(r) for r in relative if not (root / r).exists()]


def missing_message(relative: str | Path) -> str:
    """Why *relative* is unavailable and how to provide it."""
    root = biomech_refs_root()
    origin = f"${ENV_VAR}" if os.environ.get(ENV_VAR) else f"default, {ENV_VAR} unset"
    return (
        f"reference data file {relative!s} not found under {root} ({origin}). "
        f"It is not distributed with the repository; set {ENV_VAR} to the folder "
        f"that holds it (see {README})."
    )


def biomech_refs_path(*parts: str | Path) -> Path:
    """Path of an existing file or folder under the reference-data root.

    Args:
        *parts: Path components relative to the root.

    Returns:
        The absolute path.

    Raises:
        MissingReferenceDataError: If it does not exist.
    """
    relative = Path(*parts)
    path = biomech_refs_root() / relative
    if not path.exists():
        raise MissingReferenceDataError(missing_message(relative))
    return path


def data_file_dir(name: str, refs_root: str | Path | None = None) -> Path:
    """Directory where table *name* of :data:`DATA_FILE_LOCATIONS` lives.

    Args:
        name: File name.
        refs_root: Reference-data root for external tables; default
            :func:`biomech_refs_root`.

    Returns:
        The directory (not checked for existence).
    """
    if DATA_FILE_LOCATIONS[name] == "package":
        return PACKAGE_DATA_DIR
    root = biomech_refs_root() if refs_root is None else Path(refs_root)
    return root / TABLES_DIR


def data_file(name: str) -> Path:
    """Path of table *name* of :data:`DATA_FILE_LOCATIONS`.

    Raises:
        MissingReferenceDataError: If an external table is absent.
    """
    if DATA_FILE_LOCATIONS[name] == "package":
        return PACKAGE_DATA_DIR / name
    return biomech_refs_path(TABLES_DIR, name)


__all__ = [
    "ENV_VAR",
    "README",
    "TABLES_DIR",
    "DATA_FILE_LOCATIONS",
    "PACKAGE_DATA_DIR",
    "MissingReferenceDataError",
    "biomech_refs_path",
    "biomech_refs_root",
    "data_file",
    "data_file_dir",
    "missing_biomech_refs",
    "missing_message",
]
