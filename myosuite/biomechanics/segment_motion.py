# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Pelvis and thorax orientation and arm swing over the gait cycle, from markers or a model.

All frames are ``(..., 3, 3)`` rotation matrices whose columns are the segment's
anterior, left and superior axes in the world. Angles are taken in a walking frame
(anterior = walking direction, superior = up) with :func:`segment_angles`:

- ``tilt`` about the left axis, positive when the segment's top moves forward (anterior
  pelvic tilt, forward trunk lean);
- ``obliquity`` (pelvis) / ``list`` (thorax) about the anterior axis, positive when the
  right side drops;
- ``rotation`` about the vertical, positive counter-clockwise seen from above (right side
  forward).

The decomposition is ``R = Rz(rotation) Rx(obliquity) Ry(tilt)``; for the few-degree
ranges of walking the order changes a range of motion by far less than its between-person
spread. Ranges of motion are max minus min over each stride, as in Van Criekinge et al.
2024 (*GeroScience* 46:2545). Arm swing is the range over the stride of the humerus angle
in the thorax's sagittal plane (:func:`humerus_flexion`).
"""

from __future__ import annotations

import numpy as np

ANGLES = ("tilt", "obliquity", "rotation")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_from_axes(anterior: np.ndarray, superior: np.ndarray) -> np.ndarray:
    """``(..., 3, 3)`` right-handed frame from an approximate anterior and superior axis.

    The superior axis is kept; the anterior axis is made orthogonal to it.
    """
    up = _unit(np.asarray(superior, dtype=float))
    a = np.asarray(anterior, dtype=float)
    fwd = _unit(a - np.sum(a * up, -1, keepdims=True) * up)
    left = np.cross(up, fwd)
    return np.stack([fwd, left, up], axis=-1)


def pelvis_frame_markers(
    l_asis: np.ndarray, r_asis: np.ndarray, l_psis: np.ndarray, r_psis: np.ndarray
) -> np.ndarray:
    """Pelvis frame from the iliac spines (ISB: mediolateral through the ASISs).

    The left axis runs from the right to the left ASIS; the anterior axis from the PSIS
    midpoint to the ASIS midpoint, made orthogonal to it.
    """
    left = _unit(np.asarray(l_asis, float) - np.asarray(r_asis, float))
    a = (
        np.asarray(l_asis)
        + np.asarray(r_asis)
        - np.asarray(l_psis)
        - np.asarray(r_psis)
    ) / 2
    fwd = _unit(a - np.sum(a * left, -1, keepdims=True) * left)
    return np.stack([fwd, left, np.cross(fwd, left)], axis=-1)


def thorax_frame_markers(
    c7: np.ndarray, t_low: np.ndarray, ij: np.ndarray, px: np.ndarray
) -> np.ndarray:
    """Thorax frame from C7, a lower thoracic spinous process, the jugular notch and the
    xiphoid (ISB, Wu et al. 2005): superior from the lower to the upper midpoint, left
    normal to the plane of C7, the jugular notch and the lower midpoint.
    """
    up_mid = (np.asarray(c7, float) + np.asarray(ij, float)) / 2
    low_mid = (np.asarray(t_low, float) + np.asarray(px, float)) / 2
    sup = _unit(up_mid - low_mid)
    left = _unit(
        np.cross(np.asarray(c7, float) - low_mid, np.asarray(ij, float) - low_mid)
    )
    fwd = np.cross(left, sup)
    return np.stack([fwd, np.cross(sup, fwd), sup], axis=-1)


def walking_frame(direction: np.ndarray) -> np.ndarray:
    """``(3, 3)`` walking frame: anterior along the horizontal part of *direction*, z up."""
    d = np.asarray(direction, dtype=float).copy()
    d[2] = 0.0
    return frame_from_axes(d, np.array([0.0, 0.0, 1.0]))


def segment_angles(frames: np.ndarray, walk: np.ndarray) -> np.ndarray:
    """``(..., 3)`` tilt, obliquity and rotation [deg] of segment *frames* in *walk*.

    Args:
        frames: ``(..., 3, 3)`` segment frames (columns anterior, left, superior) in the
            world.
        walk: ``(3, 3)`` walking frame (:func:`walking_frame`).
    """
    r = np.einsum("ji,...jk->...ik", walk, frames)
    rot = np.arctan2(-r[..., 0, 1], r[..., 1, 1])
    obl = np.arcsin(np.clip(r[..., 2, 1], -1.0, 1.0))
    tilt = np.arctan2(-r[..., 2, 0], r[..., 2, 2])
    return np.degrees(np.stack([tilt, obl, rot], axis=-1))


def humerus_flexion(
    shoulder: np.ndarray, elbow: np.ndarray, thorax: np.ndarray
) -> np.ndarray:
    """Humerus angle in the thorax's sagittal plane [deg], positive forward (flexion).

    Args:
        shoulder, elbow: ``(T, 3)`` proximal and distal humerus points in the world.
        thorax: ``(T, 3, 3)`` thorax frames.
    """
    h = np.asarray(elbow, float) - np.asarray(shoulder, float)
    fwd = np.einsum("...i,...i->...", h, thorax[..., :, 0])
    down = -np.einsum("...i,...i->...", h, thorax[..., :, 2])
    return np.degrees(np.arctan2(fwd, down))


def stride_range(values: np.ndarray, t: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """``(K, C)`` max minus min of ``(T, C)`` *values* within each ``(t0, t1)`` cycle."""
    v = np.asarray(values, dtype=float)
    v = v[:, None] if v.ndim == 1 else v
    out = np.full((len(cycles), v.shape[1]), np.nan)
    for k, (t0, t1) in enumerate(cycles):
        sel = (t >= t0) & (t <= t1)
        if sel.sum() > 2:
            out[k] = np.nanmax(v[sel], 0) - np.nanmin(v[sel], 0)
    return out
