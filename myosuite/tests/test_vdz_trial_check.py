# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Per-trial consistency check of the van der Zee et al. 2022 marker trials.

Before a fit, each walking trial is compared with the subject's standing trial: the
rigid thigh and shank marker triads must keep their distances, a permuted triad is
relabelled when one permutation restores them, the acromion span must not change
(the upper-body markers were not moved), gaps, length and belt-force balance are
checked. Measured on the data: p3 T21 has LTH2/LTH3 swapped (24 mm, 1 mm swapped
back); p1's acromion span grows 358 -> 418 mm and its right shank triad changes 17 mm;
p6 T21 lasts 5.4 s; p4 and p7 T21 are clean.
"""

from __future__ import annotations

import numpy as np
import pytest

from myosuite.integrations import vanderzee2022 as vdz

pytestmark = pytest.mark.tier2

DATA = (
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
)


def _raw(names: tuple[str, ...], pts: np.ndarray, frames: int = 50) -> vdz.RawTrial:
    rng = np.random.default_rng(0)
    markers = np.repeat(pts[None], frames, 0) + 1e-4 * rng.standard_normal(
        (frames, *pts.shape)
    )
    return vdz.RawTrial("p0", 1, names, markers, 120.0, np.zeros((0, 2, 3)),
                        np.zeros((0, 2, 3)), np.zeros((0, 2)), 1200.0, 0.0)  # fmt: skip


def test_triad_permutation_is_detected_and_repaired() -> None:
    names = ("LTH1", "LTH2", "LTH3")
    pts = np.array([[0.0, 0.0, 0.0], [0.16, 0.0, 0.0], [0.0, 0.13, 0.0]])
    standing = _raw(names, pts)
    walking = _raw(names, pts[[0, 2, 1]])
    out = vdz.triad_relabels(standing, walking)
    assert out == {"LTH2": "LTH3", "LTH3": "LTH2"}
    fixed = vdz.relabel(walking, out)
    np.testing.assert_allclose(fixed.marker("LTH2")[0], pts[1], atol=1e-3)
    assert vdz.triad_relabels(standing, _raw(names, pts)) == {}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    ("subject", "trial", "usable", "relabel"),
    [(4, 21, True, {}), (7, 21, True, {}), (3, 21, True, {"LTH2": "LTH3", "LTH3": "LTH2"}),
     (1, 21, False, {}), (6, 21, False, {})],
)  # fmt: skip
def test_trial_check_on_the_data(
    subject: int, trial: int, usable: bool, relabel: dict
) -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    check = vdz.check_trial(vdz.dataset_root(biomech_refs_root()), subject, trial)
    print(subject, trial, check)
    assert check.usable is usable, check.reasons
    assert check.relabel == relabel
    if not usable:
        assert check.reasons
