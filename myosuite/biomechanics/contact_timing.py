# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Weight-transfer timing of walking from the two feet's vertical ground forces.

Each gait cycle of the trailing foot (its heel strike to its next heel strike) gives,
as a percentage of the cycle:

* ``lead_heel_strike``: the leading foot's heel strike (start of its stance: the force above
  the threshold, with loaded and unloaded runs shorter than ``min_phase_s`` removed first,
  as the clip fitting takes stance from the belt force);
* ``lead_force_onset``: the first sample after the leading foot's toe-off in the cycle
  at which its force exceeds the threshold (a swing-foot scuff counts);
* ``trail_toe_off``: the trailing foot's toe-off after the leading heel strike;
* ``double_support``: ``trail_toe_off - lead_heel_strike`` (terminal double support).

The same function scores force-plate data and simulated ground forces, so a model and a
subject are compared with one definition. Healthy adults put the opposite foot down at
about 50 % of the cycle with about 10-12 % terminal double support at self-selected
speed (Perry & Burnfield 2010, *Gait Analysis*, ch. 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from myosuite.core.trajectory_contacts import clean_runs

THRESHOLD_BW = 0.05
"""Contact threshold as a fraction of body weight."""
MIN_PHASE_S = 0.1
"""Shortest stance or swing that counts as one (s)."""
TIMING_KEYS = (
    "lead_heel_strike",
    "lead_force_onset",
    "trail_toe_off",
    "double_support",
)


@dataclass(frozen=True)
class ContactTiming:
    """Per-cycle timing (% of the trailing foot's cycle).

    Attributes:
        cycles: ``(K, 2)`` start and end times of the trailing foot's cycles (s).
        values: Each of :data:`TIMING_KEYS` -> ``(K,)`` values, ``nan`` where the
            event is missing from a cycle.
    """

    cycles: np.ndarray
    values: dict[str, np.ndarray]

    def median(self) -> dict[str, float]:
        """Median over cycles of each measure (``nan`` without cycles)."""
        return {
            k: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
            for k, v in self.values.items()
        }


def contact_timing(
    fz_trail: np.ndarray,
    fz_lead: np.ndarray,
    t: np.ndarray,
    body_weight: float,
    *,
    cycles: np.ndarray | None = None,
    threshold_bw: float = THRESHOLD_BW,
    min_phase_s: float = MIN_PHASE_S,
) -> ContactTiming:
    """Leading-foot landing and trailing-foot take-off timing per trailing-foot cycle.

    Args:
        fz_trail: ``(T,)`` vertical ground force on the trailing foot (N).
        fz_lead: ``(T,)`` vertical ground force on the leading foot (N).
        t: ``(T,)`` sample times (s).
        body_weight: Body weight (N).
        cycles: ``(K, 2)`` cycle start and end times; ``None``: the trailing foot's
            own heel strikes from its force.
        threshold_bw: Contact threshold (fraction of body weight).
        min_phase_s: Shortest stance or swing (s).

    Returns:
        The timing of every cycle.
    """
    t = np.asarray(t, float)
    fz_trail, fz_lead = (
        np.abs(np.asarray(fz_trail, float)),
        np.abs(np.asarray(fz_lead, float)),
    )
    thr = threshold_bw * body_weight
    dt = float(np.median(np.diff(t)))
    on = clean_runs(
        np.stack([fz_trail, fz_lead], 1) > thr, max(1, round(min_phase_s / dt))
    )
    edge = np.diff(on.astype(int), axis=0)
    (hs_t, to_t), (hs_l, to_l) = (
        (t[1:][edge[:, s] == 1], t[1:][edge[:, s] == -1]) for s in range(2)
    )
    if cycles is None:
        cycles = (
            np.stack([hs_t[:-1], hs_t[1:]], 1) if len(hs_t) > 1 else np.zeros((0, 2))
        )
    cycles = np.asarray(cycles, float).reshape(-1, 2)
    out = {k: np.full(len(cycles), np.nan) for k in TIMING_KEYS}
    for k, (a, b) in enumerate(cycles):
        pct = lambda x: 100.0 * (x - a) / (b - a)  # noqa: E731
        lead = hs_l[(hs_l > a) & (hs_l < b)]
        if not len(lead):
            continue
        out["lead_heel_strike"][k] = pct(lead[0])
        lift = to_l[(to_l >= a) & (to_l < lead[0])]
        start = lift[-1] if len(lift) else a
        win = np.flatnonzero((t > start) & (t <= lead[0]) & (fz_lead > thr))
        if len(win):
            out["lead_force_onset"][k] = pct(t[win[0]])
        off = to_t[(to_t > lead[0]) & (to_t < b)]
        if len(off):
            out["trail_toe_off"][k] = pct(off[0])
            out["double_support"][k] = pct(off[0]) - pct(lead[0])
    return ContactTiming(cycles, out)
