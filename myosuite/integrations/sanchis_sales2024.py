# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Foot joint angles, moments and plantar pressure of Sanchis-Sales et al. 2024 (CC BY 4.0).

Sanchis-Sales, Sancho-Bru, Roda-Sales, Chiva-Miralles & Garcia-Gomariz 2024, *Sci Data*
11:1307; data doi 10.5281/zenodo.10838066 (``DATA.mat``, ``DATA.xls`` and the dataset
guide), not distributed with MyoSuite: it lives under
``$MYOSUITE_BIOMECH_REFS/foot/sanchis_sales2024/archives``.

70 men (28 +- 7 y, 79 kg, 1.79 m; foot posture index class 0 normal, 1 highly
supinated, 2 highly pronated), five barefoot walking trials each over a pressure
platform; right foot only. A Bruening-type skin-marker model with shank, rearfoot,
midfoot and hallux segments; angles are Cardan (DF/PF, AB/AD, IN/EV) relative to the
participant's relaxed standing posture, which is zero. Dorsiflexion, abduction and
inversion are positive. ``*_ANK_*`` is the ankle, ``*_MT_*`` the midtarsal joint
(midfoot on rearfoot), ``*_MP_*`` the first MTP. Angles [deg] and moments [N m/kg] are
filtered and resampled to 100 frames over stance. ``PRESS`` is a 40 x 40 x 100 pressure
matrix [N/cm2] (``.mat`` only); the walking speed is not reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

DATA_FILE = Path("foot") / "sanchis_sales2024" / "archives" / "DATA.mat"
"""The deposit, relative to the reference-data root."""

CURVES = tuple(
    f"{kind}_{joint}_{plane}"
    for kind in ("R", "M")
    for joint in ("ANK", "MT", "MP")
    for plane in ("AB", "INV", "DF")
)
"""Angle (``R_``) and moment (``M_``) curves of every trial."""

REGIONS = ("heel", "midfoot", "forefoot", "toes")
"""Plantar regions of :func:`region_loads`."""


@dataclass(frozen=True)
class Trial:
    """One stance of the right foot.

    Attributes:
        curves: :data:`CURVES` -> ``(100,)``.
        pressure: ``(40, 40, 100)`` [N/cm2].
    """

    curves: dict[str, np.ndarray]
    pressure: np.ndarray


@dataclass(frozen=True)
class Participant:
    """One participant (index into the deposit; it holds no names or codes).

    Attributes:
        index: 0-based position in ``PARTICIPANT``.
        fpi_class: 0 normal, 1 highly supinated, 2 highly pronated (right foot).
        mass: [kg].
        height: [cm].
        foot_length: Right foot length [mm].
        trials: The five trials.
    """

    index: int
    fpi_class: int
    mass: float
    height: float
    foot_length: float
    trials: tuple[Trial, ...]


def dataset_root(refs: Path) -> Path:
    """The Sanchis-Sales folder under the reference-data root *refs*."""
    return Path(refs) / "foot" / "sanchis_sales2024"


@cache
def load(path: Path) -> tuple[Participant, ...]:
    """Read ``DATA.mat``."""
    from scipy.io import loadmat  # noqa: PLC0415

    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    out = []
    for i, p in enumerate(np.atleast_1d(m["PARTICIPANT"])):
        trials = tuple(
            Trial(
                {c: np.asarray(getattr(t, c), float) for c in CURVES},
                np.asarray(t.PRESS, float),
            )
            for t in np.atleast_1d(p.TRIAL)
        )
        out.append(
            Participant(
                i,
                int(p.FPI_CLASSIFICATION),
                float(p.WEIGHT),
                float(p.HEIGHT),
                float(p.RF_LENGTH),
                trials,
            )
        )
    return tuple(out)


def region_loads(
    pressure: np.ndarray, heel: float = 0.30, midfoot: float = 0.60
) -> tuple[np.ndarray, float]:
    """Summed pressure per plantar region and frame, ``(100, 4)`` in :data:`REGIONS` order.

    Cells are placed along the footprint's long axis (weighted principal axis of the
    peak-pressure map; the heel is the end loaded first) as a fraction of its length.
    Heel below *heel*, midfoot below *midfoot*, forefoot up to the toe sulcus (the
    lowest peak pressure at 70-95 % of the length, in bins of 2.5 %), toes beyond. The
    deposit's own segmentation (joint centres at foot flat) is not in the data.

    Returns:
        The loads [N/cm2 summed over cells; shares do not depend on the cell area] and
        the toe line as a fraction of the footprint length.
    """
    peak = pressure.max(axis=2)
    on = peak > 0
    rows, cols = np.nonzero(on)
    w = peak[on]
    xy = np.c_[rows, cols].astype(float)
    mu = (xy * w[:, None]).sum(axis=0) / w.sum()
    u = np.linalg.eigh(np.cov((xy - mu).T, aweights=w))[1][:, 1]
    s = (xy - mu) @ u
    first = pressure[:, :, :5].sum(axis=2)[on]
    if s @ first > 0:
        s = -s
    f = (s - s.min()) / np.ptp(s)
    edges = np.linspace(0.0, 1.0, 41)
    centres = edges[:-1] + 0.5 * (edges[1] - edges[0])
    profile = np.array(
        [w[(f >= a) & (f < b)].max(initial=0.0) for a, b in zip(edges[:-1], edges[1:])]
    )
    window = (edges[:-1] >= 0.70) & (edges[:-1] <= 0.95)
    toe = float(centres[window][np.argmin(profile[window])])
    label = np.full(on.shape, -1)
    label[on] = np.select([f < heel, f < midfoot, f < toe], [0, 1, 2], 3)
    loads = np.stack(
        [(pressure * (label == k)[:, :, None]).sum(axis=(0, 1)) for k in range(4)], 1
    )
    return loads, toe
