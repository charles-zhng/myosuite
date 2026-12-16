"""C3D parameter-section parsing (``myosuite.integrations.capture.c3d``)."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from myosuite.integrations.capture.c3d import _INTEL, _parameters

pytestmark = pytest.mark.tier1


def _group(gid: int, name: str) -> bytes:
    body = (
        struct.pack("<h", 3) + b"\x00"
    )  # offset to the next record, empty description
    return struct.pack("<bb", len(name), -gid) + name.encode() + body


def _param(gid: int, name: str, kind: int, dims: list[int], data: bytes) -> bytes:
    rest = struct.pack("<bB", kind, len(dims)) + bytes(dims) + data + b"\x00"
    return (
        struct.pack("<bb", len(name), gid)
        + name.encode()
        + struct.pack("<h", 2 + len(rest))
        + rest
    )


def test_zero_width_string_array_is_read_as_empty_strings() -> None:
    """A character parameter of width 0 (e.g. an empty ``EVENT:LABELS`` of dims ``[0, 2]``)
    is a valid C3D record; it must parse to empty strings and not stop the parser."""
    buf = (
        _group(1, "EVENT")
        + _param(1, "LABELS", -1, [0, 2], b"")
        + _param(1, "USED", 2, [], struct.pack("<h", 2))
    )
    out = _parameters(buf + b"\x00\x00", _INTEL)
    assert out["EVENT"]["LABELS"] == ["", ""]
    assert np.asarray(out["EVENT"]["USED"]).item() == 2
