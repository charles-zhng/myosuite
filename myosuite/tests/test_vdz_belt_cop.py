# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The van der Zee et al. 2022 belt centre of pressure lies on the belt wrench's line of action.

A type-4 C3D platform's moments are taken about its origin, ``FORCE_PLATFORM:ORIGIN``
from the centre of the working surface that the ``CORNERS`` span (c3d.org, "TYPE-4").
In these files ORIGIN is zero and the corners lie 174.6 mm below the belt, so the
force acts on a line through the corner-plane centre of pressure. Visual3D reports
that point (its export's ``cop1/2`` sit at the corners' height; the authors' export
README gives ``COP = (ORIGIN_z F - M) / F_z``). Moved along its own force to the belt,
it must match :func:`~myosuite.integrations.vanderzee2022.raw_trial`'s belt centre of
pressure except for a constant offset (the 16-28 mm Visual3D shift whose origin is
not settled). The test regresses the difference on ``F_x / F_z`` (fore-aft) and
``F_y / F_z`` (lateral): the slope is the height between the plane where our point
was found and the line of action's, 0 when both lie on one line, -174.6 mm when the
corner-plane point is set on the belt unmoved.
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from myosuite.integrations import vanderzee2022 as vdz

pytestmark = pytest.mark.tier2

DATA = (
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
)
SUBJECTS = (3, 4, 7, 8)
TRIAL = 21
LOAD_N = 300.0
SLOPE_TOL_M = 0.05
"""Largest slope [m]: under a third of the 174.6 mm between belt and corners."""


def _export(root: object, subject: int) -> dict[str, np.ndarray]:
    from scipy.io import loadmat  # noqa: PLC0415

    with zipfile.ZipFile(root / vdz.LEVEL3_ZIP) as z:
        name = next(
            n for n in z.namelist() if n.endswith(f"p{subject}export_T{TRIAL:02d}.mat")
        )
        return loadmat(io.BytesIO(z.read(name)), squeeze_me=True,
                       variable_names=["cop1", "cop2", "force1", "force2"])  # fmt: skip


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_belt_cop_lies_on_visual3d_line_of_action(subject: int) -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    root = vdz.dataset_root(biomech_refs_root())
    raw = vdz.raw_trial(root, subject, TRIAL)
    lv = _export(root, subject)
    slopes = {}
    for k, side in enumerate(vdz.BELT_SIDES):
        f = np.asarray(lv[f"force{k + 1}"], float) @ vdz.LAB_TO_MODEL.T
        c = np.asarray(lv[f"cop{k + 1}"], float) @ vdz.LAB_TO_MODEL.T
        n = min(len(f), len(raw.cop))
        f, c, ours = f[:n], c[:n], raw.cop[:n, k]
        on_belt = c + (vdz.BELT_SURFACE_Z_M - c[:, 2:3]) * f / f[:, 2:3]
        ok = (f[:, 2] > LOAD_N) & np.isfinite(on_belt).all(1) & np.isfinite(ours).all(1)
        for i, axis in enumerate(("fore_aft", "lateral")):
            ratio = f[ok, i] / f[ok, 2]
            x = np.stack([np.ones(ok.sum()), ratio], 1)
            d = ours[ok, i] - on_belt[ok, i]
            slopes[side, axis] = float(np.linalg.lstsq(x, d, rcond=None)[0][1])
    print(subject, {k: round(1e3 * v, 1) for k, v in slopes.items()}, "mm")
    for key, slope in slopes.items():
        assert abs(slope) < SLOPE_TOL_M, key
