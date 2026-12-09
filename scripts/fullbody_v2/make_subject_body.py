#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Build a subject-scaled myofullbody_v2 body and write its record (JSON).

The same call for every dataset: the dataset reader gives what is known about the
subject and :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` takes the
first available tier (scaled OpenSim model, segment lengths, height). Without
``--dataset``, give the subject's values directly::

    python scripts/fullbody_v2/make_subject_body.py --dataset camargo2021 --subject AB06 \
        --out $MYOSUITE_BIOMECH_REFS/subject_bodies/camargo2021_AB06.json
    python scripts/fullbody_v2/make_subject_body.py --subject X01 --height 1.75 --mass 70 \
        --segment-lengths '{"thigh": 0.42, "shank": 0.43}' --out X01.json

Records hold data derived from a dataset: keep them with the reference data or in
scratch, never in the repository.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

DATASETS = ("camargo2021", "dimitrov2023", "gait120", "scherpereel2023")
"""Datasets with a ``subject_data`` reader in :mod:`myosuite.integrations`."""


def read_subject(dataset: str, subject: str) -> object:
    """``SubjectData`` of *subject* from a dataset under ``$MYOSUITE_BIOMECH_REFS``."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    reader = importlib.import_module(f"myosuite.integrations.{dataset}")
    return reader.subject_data(reader.dataset_root(biomech_refs_root()), subject)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--subject", required=True, help="subject code, e.g. AB06")
    p.add_argument("--dataset", choices=DATASETS, default=None)
    p.add_argument("--height", type=float, default=None, help="m (no --dataset)")
    p.add_argument("--mass", type=float, default=None, help="kg (no --dataset)")
    p.add_argument(
        "--segment-lengths", default=None, help="JSON joint-centre lengths, m"
    )
    p.add_argument("--scaled-model", default=None, help="scaled .osim (no --dataset)")
    p.add_argument(
        "--base-json", default=None, help="FullbodyV2SpecConfig fields of the base body"
    )
    p.add_argument("--no-strength", action="store_true", help="keep the peak forces")
    p.add_argument("--no-check", action="store_true", help="factors only; no build")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.subject_bodies import (  # noqa: PLC0415
        SubjectData,
        subject_body,
        write_record,
    )

    if args.dataset:
        data = read_subject(args.dataset, args.subject)
    else:
        data = SubjectData(
            subject=args.subject,
            height=args.height,
            mass=args.mass,
            scaled_model=args.scaled_model,
            segment_lengths=json.loads(args.segment_lengths)
            if args.segment_lengths
            else None,
            sources=(args.scaled_model,) if args.scaled_model else (),
        )
    fields = json.loads(args.base_json) if args.base_json else {}
    base = FullbodyV2SpecConfig(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}
    )
    body = subject_body(
        data, base, strength=not args.no_strength, check=not args.no_check
    )
    write_record(body, args.out)
    rep = body.report
    print(json.dumps({
        "out": str(args.out), "tier": body.tier, "segment_factors": body.segment_factors,
        "total_mass": body.total_mass, "strength_scale": body.strength_scale,
        "length_refit": list(body.length_refit), "rejected": body.rejected,
        **{k: rep.get(k) for k in ("segment_error_m", "stature_error_m", "mass_error_rel", "build_s")},
    }, default=float))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
