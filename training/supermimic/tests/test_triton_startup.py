# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``warm_triton_driver`` retries the Triton driver build when removing its temporary folder fails."""

from __future__ import annotations

import errno

import pytest

triton_driver = pytest.importorskip("triton.runtime.driver")

from supermimic.train import warm_triton_driver  # noqa: E402

pytestmark = pytest.mark.tier1


class _FlakyDriver:
    """Stands in for ``triton.runtime.driver.driver``: ``active`` fails ``failures`` times."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    @property
    def active(self) -> object:
        self.calls += 1
        if self.calls <= self.failures:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", "tmp/tmpabc")
        return object()


def test_retries_after_a_failed_temp_folder_removal(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FlakyDriver(failures=1)
    monkeypatch.setattr(triton_driver, "driver", fake)
    warm_triton_driver(attempts=3)
    assert fake.calls == 2


def test_raises_after_the_attempts_are_used_up(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FlakyDriver(failures=3)
    monkeypatch.setattr(triton_driver, "driver", fake)
    with pytest.raises(RuntimeError, match="failed to build 3 times") as info:
        warm_triton_driver(attempts=3)
    assert fake.calls == 3
    assert isinstance(info.value.__cause__, OSError)
    assert info.value.__cause__.errno == errno.ENOTEMPTY
