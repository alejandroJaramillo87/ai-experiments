"""CPU hardware suite (WI-3): Zen 5 feature flags at the smoke tier."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.platform]

# Zen 5 ships full-width AVX-512; these flags are what the znver5 builds
# and the huge-page inference path rely on.
REQUIRED_CPU_FLAGS = ("avx512f", "avx512bw", "avx512vl", "avx512_bf16")


def read_cpuinfo_flags() -> set[str]:
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    return set()


@pytest.mark.hw_smoke
class TestCpuSmoke:
    def test_zen5_avx512_flags_visible(self):
        flags = read_cpuinfo_flags()
        missing = [f for f in REQUIRED_CPU_FLAGS if f not in flags]
        assert not missing, f"CPU flags missing: {missing} (expected Zen 5)"
