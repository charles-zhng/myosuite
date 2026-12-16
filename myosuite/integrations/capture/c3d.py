# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Dependency-free C3D reader: points, analog channels and parameters.

Reads Intel and DEC (VAX F-float) files with integer or float data. Points come in the
file's units and lab frame (NaN where the residual word marks a gap); analog channels
are scaled to physical units, ``(raw - OFFSET) * SCALE * GEN_SCALE``. MIPS files are
not supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_INTEL, _DEC, _MIPS = 84, 85, 86


@dataclass(frozen=True)
class C3DData:
    """The contents of a C3D file.

    Attributes:
        labels: Point labels, stripped.
        points: ``(frames, points, 3)`` positions in the file's ``POINT:UNITS``; NaN
            where the residual is negative.
        point_rate: Point frame rate [Hz].
        analog_labels: Analog channel labels.
        analog: ``(samples, channels)`` scaled analog data.
        analog_rate: Analog sample rate [Hz].
        first_frame: Number of the first frame (1-based, as in the header).
        parameters: ``group -> parameter -> value`` (strings, int or float arrays).
    """

    labels: tuple[str, ...]
    points: np.ndarray
    point_rate: float
    analog_labels: tuple[str, ...]
    analog: np.ndarray
    analog_rate: float
    first_frame: int
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)


def _floats(raw: bytes, proc: int) -> np.ndarray:
    if proc == _DEC:
        b = np.frombuffer(raw, "u1").reshape(-1, 4)[:, [2, 3, 0, 1]].copy()
        return b.view("<f4").ravel() / 4.0
    return np.frombuffer(raw, "<f4").copy()


def _parameters(buf: bytes, proc: int) -> dict[str, dict[str, Any]]:
    """``group -> name -> value`` of the parameter section *buf* (after its 4-byte head)."""
    groups: dict[int, str] = {}
    params: list[tuple[int, str, Any]] = []
    i = 0
    while i + 2 <= len(buf):
        nchar = abs(int(np.frombuffer(buf[i : i + 1], "i1")[0]))
        gid = int(np.frombuffer(buf[i + 1 : i + 2], "i1")[0])
        if nchar == 0 or gid == 0:
            break
        name = buf[i + 2 : i + 2 + nchar].decode("latin-1").strip().upper()
        j = i + 2 + nchar
        offset = int(np.frombuffer(buf[j : j + 2], "<i2")[0])
        nxt = j + offset
        j += 2
        if gid < 0:
            groups[-gid] = name
        else:
            kind = int(np.frombuffer(buf[j : j + 1], "i1")[0])
            ndim = buf[j + 1]
            dims = list(buf[j + 2 : j + 2 + ndim])
            j += 2 + ndim
            size = abs(kind) * int(np.prod(dims)) if dims else abs(kind)
            raw = buf[j : j + size]
            if kind == -1:
                if len(dims) <= 1:
                    value: Any = raw.decode("latin-1").strip()
                else:
                    w = dims[0]
                    value = (
                        [
                            raw[k : k + w].decode("latin-1").strip()
                            for k in range(0, len(raw), w)
                        ]
                        if w
                        else [""] * int(np.prod(dims[1:]))
                    )
            else:
                dtype = {1: "u1", 2: "<i2"}.get(kind)
                arr = _floats(raw, proc) if kind == 4 else np.frombuffer(raw, dtype)
                value = arr.reshape(dims[::-1]) if len(dims) > 1 else arr.copy()
            params.append((gid, name, value))
        if offset == 0:
            break
        i = nxt
    out: dict[str, dict[str, Any]] = {g: {} for g in groups.values()}
    for gid, name, value in params:
        out.setdefault(groups.get(gid, str(gid)), {})[name] = value
    return out


def _labels(group: dict[str, Any], key: str, n: int) -> tuple[str, ...]:
    labels = list(group.get(key, []))
    for extra in ("2", "3", "4"):
        labels += list(group.get(f"{key}{extra}", []))
    if isinstance(group.get(key), str):
        labels = [group[key]]
    return tuple(str(x).strip() for x in labels[:n])


def _array(params: dict[str, Any], key: str, n: int, default: float) -> np.ndarray:
    v = np.atleast_1d(np.asarray(params.get(key, []), dtype=float)).ravel()
    return np.resize(v, n) if len(v) else np.full(n, default)


def read_c3d(path: str | Path) -> C3DData:
    """Read a C3D file.

    Args:
        path: The file.

    Returns:
        Points, analog channels and parameters.

    Raises:
        ValueError: For a file that is not C3D or uses the MIPS processor format.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 512 or raw[1] != 0x50:
        raise ValueError(f"{Path(path).name} is not a C3D file")
    pblock = raw[0]
    phead = raw[512 * (pblock - 1) : 512 * (pblock - 1) + 4]
    proc = phead[3]
    if proc == _MIPS:
        raise ValueError(f"{Path(path).name}: MIPS (big-endian) C3D is not supported")
    if proc not in (_INTEL, _DEC):
        raise ValueError(f"{Path(path).name}: unknown processor type {proc}")
    nblocks = phead[2]
    pbuf = raw[512 * (pblock - 1) + 4 : 512 * (pblock - 1 + nblocks)]
    params = _parameters(pbuf, proc)
    hw = np.frombuffer(raw[:512], "<i2")
    npts, nanalog_frame = int(hw[1]), int(hw[2])
    first, last = int(hw[3]) & 0xFFFF, int(hw[4]) & 0xFFFF
    scale = float(_floats(raw[12:16], proc)[0])
    start = int(hw[8])
    rate = float(_floats(raw[20:24], proc)[0])
    point = params.get("POINT", {})
    if "FRAMES" in point:
        frames = int(np.atleast_1d(point["FRAMES"])[0]) & 0xFFFF
    else:
        frames = last - first + 1
    if "DATA_START" in point:
        start = int(np.atleast_1d(point["DATA_START"])[0])
    is_float = scale < 0
    word = 4 if is_float else 2
    per_frame = (4 * npts + nanalog_frame) * word
    body = raw[512 * (start - 1) : 512 * (start - 1) + per_frame * frames]
    frames = min(frames, len(body) // per_frame)
    body = body[: per_frame * frames]
    if is_float:
        vals = _floats(body, proc).reshape(frames, -1)
    else:
        vals = np.frombuffer(body, "<i2").reshape(frames, -1).astype(float)
    p = vals[:, : 4 * npts].reshape(frames, npts, 4)
    if is_float:
        resid = p[..., 3]
        xyz = p[..., :3].copy()
    else:
        resid = p[..., 3]
        xyz = p[..., :3] * abs(scale)
    xyz[resid < 0] = np.nan
    # all-zero points with zero residual are gaps too
    xyz[(p[..., :3] == 0).all(-1) & (resid == 0)] = np.nan
    analog = params.get("ANALOG", {})
    nch = int(np.atleast_1d(analog.get("USED", [0]))[0])
    ratio = nanalog_frame // nch if nch else 0
    a = vals[:, 4 * npts :].reshape(frames * ratio, nch) if nch else np.zeros((0, 0))
    if nch:
        fmt = str(analog.get("FORMAT", "SIGNED")).upper()
        if fmt.startswith("UNSIGNED") and not is_float:
            a = np.where(a < 0, a + 65536.0, a)
        off = _array(analog, "OFFSET", nch, 0.0)
        if fmt.startswith("UNSIGNED"):
            off = np.where(off < 0, off + 65536.0, off)
        gen = float(np.atleast_1d(analog.get("GEN_SCALE", [1.0]))[0])
        a = (a - off) * _array(analog, "SCALE", nch, 1.0) * gen
    arate = float(np.atleast_1d(analog.get("RATE", [rate * ratio]))[0]) if nch else 0.0
    return C3DData(
        labels=_labels(point, "LABELS", npts),
        points=xyz,
        point_rate=rate,
        analog_labels=_labels(analog, "LABELS", nch),
        analog=a,
        analog_rate=arate,
        first_frame=first,
        parameters=params,
    )


__all__ = ["C3DData", "read_c3d"]
