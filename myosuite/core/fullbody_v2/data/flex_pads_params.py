# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Material, geometry and validation records of the ``flex_pads`` pass.

``flex_pads_params.json`` has a ``heel``, ``fingertip`` and ``contact`` block of
:class:`~myosuite.core.fullbody_v2.data.ligament_params.Cited` records (same
``status`` vocabulary), and a ``references`` block of the literature targets the
tests compare against. SI units throughout (m, Pa, kg/m^3, s, N/m).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from myosuite.core.fullbody_v2.data.ligament_params import Cited

FLEX_PADS_PARAMS_FILE = Path(__file__).resolve().parent / "flex_pads_params.json"


@dataclass(frozen=True)
class PadParams:
    """One block of cited records, by field name."""

    records: Mapping[str, Cited]

    def value(self, key: str) -> float:
        """Plain value of *key*."""
        return float(self.records[key].value)


@dataclass(frozen=True)
class FlexPadParams:
    """Parsed ``flex_pads_params.json``.

    Attributes:
        heel: ``thickness``, ``length``, ``width``, ``protrusion``, ``young``,
            ``poisson``, ``damping``, ``density``, ``radius``.
        fingertip: ``thickness``, ``young``, ``poisson``, ``damping``,
            ``density``, ``radius``.
        contact: ``timeconst``, ``dampratio`` (``solref``), ``dmin``,
            ``dmax``, ``width`` (``solimp``) and ``friction`` of the pad
            contacts.
        references: Validation targets (raw JSON).
        meta: The ``meta`` block.
    """

    heel: PadParams
    fingertip: PadParams
    contact: PadParams
    references: Mapping
    meta: Mapping


@cache
def load_flex_pad_params() -> FlexPadParams:
    """Parse ``flex_pads_params.json`` (cached)."""
    raw = json.loads(FLEX_PADS_PARAMS_FILE.read_text())

    def block(key: str) -> PadParams:
        return PadParams({k: Cited(**v) for k, v in raw[key].items()})

    return FlexPadParams(
        heel=block("heel"),
        fingertip=block("fingertip"),
        contact=block("contact"),
        references=raw.get("references", {}),
        meta=raw.get("meta", {}),
    )
