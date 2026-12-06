"""Host-RAM hardware suite (WI-3): huge pages and pinned buffers at the
smoke tier.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.ram, pytest.mark.platform]


def meminfo() -> dict[str, int]:
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0])  # kB units except HugePages_*
    return values


@pytest.mark.hw_smoke
class TestRamSmoke:
    def test_small_pinned_buffer_allocates(self, cuda):
        buffer = cuda.empty(64 << 20, dtype=cuda.uint8, pin_memory=True)
        assert buffer.is_pinned()
