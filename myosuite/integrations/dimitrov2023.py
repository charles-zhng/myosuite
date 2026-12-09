# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Subject data of Dimitrov et al. 2023 (10 adults, OpenSim gait2392 per participant; CC BY 4.0).

The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/dimitrov2023`` (see its ``README.md``). This module reads
each participant's height and mass (``data/<Pxx>/<Pxx>.mat``, struct
``Participant_Information``, text such as ``'79.4kg'`` and ``'174cm'``; one height has
no unit) and the scaled level-ground model
(``data/<Pxx>/RawData/Level Ground/*_LG_ScaledModel.osim``, OpenSim 4).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData


def dataset_root(refs: Path) -> Path:
    """The Dimitrov folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "dimitrov2023"


def parse_quantity(text: str, unit: str) -> float:
    """A participant field such as ``'174cm'`` or ``'79.4kg'`` in m or kg.

    Args:
        text: Field text.
        unit: ``"m"`` (heights; a number without unit above 3 is read as cm) or
            ``"kg"``.

    Raises:
        ValueError: For text without a number or with another unit.
    """
    m = re.fullmatch(r"\s*([0-9.]+)\s*([a-zA-Z]*)\s*", str(text))
    if not m:
        raise ValueError(f"no quantity in {text!r}")
    value, given = float(m.group(1)), m.group(2).lower()
    if unit == "kg" and given in ("", "kg"):
        return value
    if unit == "m":
        if given == "cm" or (given == "" and value > 3.0):
            return value / 100.0
        if given in ("", "m"):
            return value
    raise ValueError(f"cannot read {text!r} in {unit}")


def participant_info(root: Path, subject: str) -> dict[str, float]:
    """``{"height_m", "mass_kg"}`` of a participant from its ``.mat`` file."""
    import scipy.io as sio  # noqa: PLC0415

    path = Path(root) / "data" / subject / f"{subject}.mat"
    data = sio.loadmat(
        path, squeeze_me=True, struct_as_record=False, variable_names=[subject]
    )
    info = data[subject].Participant_Information
    return {
        "height_m": parse_quantity(info.Height, "m"),
        "mass_kg": parse_quantity(info.Weight, "kg"),
    }


def subject_data(root: Path, subject: str) -> SubjectData:
    """What :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` needs of a participant.

    Returns:
        Height, mass and the scaled level-ground model.
    """
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData  # noqa: PLC0415

    root = Path(root)
    (osim,) = sorted(
        (root / "data" / subject / "RawData" / "Level Ground").glob(
            "*_LG_ScaledModel.osim"
        )
    )
    info = participant_info(root, subject)
    return SubjectData(
        subject=subject,
        dataset="dimitrov2023",
        height=info["height_m"],
        mass=info["mass_kg"],
        scaled_model=str(osim),
        sources=(str(osim), str(root / "data" / subject / f"{subject}.mat")),
    )
