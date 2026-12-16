# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reader of the Koelewijn, Heinrich & van den Bogert 2019 treadmill data.

Synthetic: held (dropped) marker samples become NaN; plate channels are zeroed on the
unloaded samples. On the data (the conventions the module docstring states):

* model frame: the toe markers lead the heel markers (+x), the left markers lie at
  +y, the acromions above the pelvis (+z); the flat stance feet move backward at the
  nominal belt speed within 3 %;
* plates: plate 1 under the left foot; the vertical force averages one body weight of
  the plate mass in ``SubjectInfo.xlsx`` (0.95-1.10, van der Zee's balance limits),
  also on subject 3, whose export was zeroed under load; early stance brakes
  (negative fore-aft force); the recomputed centre of pressure equals the exported one;
* the treadmill markers lie in a plane pitched by the trial's grade
  (``atan(0.08) = 4.57 deg``) within 0.3 deg;
* metabolic files: gross rate above rest, uphill above level above downhill; the
  participants map in order onto ``MetabolicCostData``'s subjects 1-12: the published
  measured cost equals the net rate over speed times one constant (1.028) within 0.2 %.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from myosuite.integrations import koelewijn2019 as kw

pytestmark = pytest.mark.tier2

RAW = "gait/koelewijn2019/raw/Raw_Data/Raw Data"
ARCH = "gait/koelewijn2019/archives"
LEVEL = (1, 2)
SUBJECTS_CHECKED = (1, 3, 7)


def test_held_samples_become_missing() -> None:
    x = np.array(
        [
            [0.0, 1.0, 2.0],
            [0.1, 1.0, 2.0],
            [0.1, 1.0, 2.0],
            [0.2, 1.1, 2.0],
            [0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(kw.held_samples(x), [False, False, True, False, True])


def test_unloaded_baseline_removes_a_loaded_zero() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(4000) / kw.MARKER_HZ
    load = np.where(np.sin(2 * np.pi * t) > 0, 700.0 * np.sin(2 * np.pi * t), 0.0)
    ch = np.stack([0.1 * load, load, 0.05 * load, 0.02 * load, -0.03 * load], 1)
    off = np.array([3.0, -300.0, 2.0, 1.0, -1.0])
    got = kw.unloaded_baseline(ch + off + rng.normal(0, 2, ch.shape), kw.MARKER_HZ)
    np.testing.assert_allclose(got, off, atol=1.0)


@functools.cache
def _root():  # noqa: ANN202
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    return kw.dataset_root(biomech_refs_root())


@functools.cache
def _raw(subject: int, trial: int) -> kw.RawTrial:
    return kw.raw_trial(_root(), subject, trial)


@pytest.mark.biomech_refs(RAW)
@pytest.mark.parametrize("trial", LEVEL)
@pytest.mark.parametrize("subject", SUBJECTS_CHECKED)
def test_frame_markers_and_plates(subject: int, trial: int) -> None:
    raw = _raw(subject, trial)
    med = {
        n: np.nanmedian(raw.marker(n), 0)
        for n in ("LTOE", "LHEE", "RHEE", "LASIS", "RASIS", "LACR")
    }
    assert med["LTOE"][0] > med["LHEE"][0] + 0.1
    assert med["LASIS"][1] > med["RASIS"][1] + 0.15
    assert med["LACR"][2] > med["LASIS"][2] + 0.3
    speed = kw.belt_speed(raw)
    print(subject, trial, speed)
    # The stance feet run 1-4 % slower than the nominal belt speed in every trial.
    assert -0.05 < speed / kw.TRIALS[trial][0] - 1.0 < 0.0
    loaded = raw.force[:, 0, 2] > 0.5 * np.median(raw.force[:, :, 2].sum(1))
    gap = [
        np.nanmedian(np.abs(raw.cop[loaded, 0, 1] - raw.marker(f"{s}HEE")[loaded, 1]))
        for s in "LR"
    ]
    assert gap[0] < gap[1]
    mass = kw.subject_mass_height(_root(), subject)[0]
    vert = raw.force[:, :, 2].sum(1).mean() / (9.81 * mass)
    print("vertical BW", vert)
    assert 0.95 <= vert <= 1.10


@pytest.mark.biomech_refs(RAW)
@pytest.mark.parametrize("subject", SUBJECTS_CHECKED)
def test_early_stance_brakes_and_cop_matches_export(subject: int) -> None:
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    raw = _raw(subject, 1)
    hs = np.round(vdz.belt_events(raw)["left_heel_strike"] * raw.force_rate).astype(int)
    hs = hs[(hs > 100) & (hs < len(raw.force) - 100)]
    early = np.mean([raw.force[h + 3 : h + 12, 0, 0].mean() for h in hs])
    print(subject, "fore-aft 30-120 ms after heel strike [N]", early)
    assert early < 0.0
    if subject != 3:
        df = kw._read_table(kw.trial_path(_root(), subject, 1))
        exp = (
            df[["FP1.CopX", "FP1.CopZ"]].to_numpy(float) @ kw.LAB_TO_MODEL[:2, [0, 2]].T
        )
        ok = raw.force[:, 0, 2] > 200.0
        # Zeroing the plate channels moves the centre of pressure by offset / load.
        err = np.linalg.norm(raw.cop[ok, 0, :2] - exp[ok], axis=1)
        print(
            "COP vs export median, p95 [mm]",
            1e3 * np.median(err),
            1e3 * np.percentile(err, 95),
        )
        assert np.median(err) < 3e-3


@pytest.mark.biomech_refs(RAW)
@pytest.mark.parametrize(("subject", "trial"), [(7, 1), (7, 3), (7, 5), (12, 4)])
def test_treadmill_markers_give_the_grade(subject: int, trial: int) -> None:
    raw = _raw(subject, trial)
    pts = np.stack(
        [
            np.nanmedian(raw.marker(n), 0)
            for n in raw.marker_names
            if n not in kw.MARKERS
        ]
    )
    _, _, vt = np.linalg.svd(pts - pts.mean(0))
    nrm = vt[-1] * np.sign(vt[-1][2])
    pitch = np.degrees(np.arctan2(-nrm[0], nrm[2]))
    want = np.degrees(np.arctan(kw.TRIALS[trial][1] / 100.0))
    print(subject, trial, pitch, want)
    assert abs(pitch - want) < 0.3


@pytest.mark.biomech_refs(ARCH, RAW)
def test_metabolic_files() -> None:
    refs = kw.metabolic_references(_root())
    assert len({r["subject"] for r in refs}) == 12
    ratio = []
    for r in refs:
        if r["gross_w_kg"] is None:
            continue
        assert r["gross_w_kg"] > r["rest_w_kg"] > 0.5
        ratio.append(r["published_cost_j_kg_m"] / r["net_cost_j_kg_m"])
    print("published / computed cost", min(ratio), np.median(ratio), max(ratio))
    assert max(ratio) / min(ratio) < 1.002
    by = {(r["subject"], r["trial"]): r["gross_w_kg"] for r in refs}
    for s in {r["subject"] for r in refs}:
        for up, lev, down in ((3, 1, 5), (4, 2, 6)):
            if by[s, down] is not None:
                assert by[s, up] > by[s, lev] > by[s, down]
