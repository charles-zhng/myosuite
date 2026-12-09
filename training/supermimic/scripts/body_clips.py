# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Write the list of the clips fitted to a body (for ``--env.motion-file``) and print the body's arguments of
``scripts/eval_fullbody_v2_biomech.py`` as JSON.

    python training/supermimic/scripts/body_clips.py --body myofullbody_v2 --root <reference clips> --out clips.txt
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import tyro

from supermimic.env import Body, biomech_eval_args, fitted_clips


@dataclass
class Args:
    body: Body
    root: str
    """Folder searched (recursively) for clips."""
    out: str
    """The ``.txt`` clip list written (absolute paths)."""
    subject: str = ""
    """A subject-body record: the clips fitted to *body* scaled to that subject."""


def main(a: Args) -> None:
    clips = fitted_clips(a.body, a.root, a.subject)
    if not clips:
        raise SystemExit(
            f"no clip under {a.root} is fitted to {a.body} {a.subject}".rstrip()
        )
    Path(a.out).write_text("\n".join(clips) + "\n")
    args = biomech_eval_args(a.body, a.subject) if a.body != "myofullbody" else []
    print(json.dumps({"clips": len(clips), "list": a.out, "biomech_args": args}))


if __name__ == "__main__":
    main(tyro.cli(Args))
