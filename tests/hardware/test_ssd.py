"""SSD/storage hardware suite (WI-3): the /mnt/ai-data mount layout at the
smoke tier.
"""

from __future__ import annotations

import os

import pytest

from tests.hardware.conftest import AI_DATA_ROOT

pytestmark = pytest.mark.ssd

EXPECTED_SUBDIRS = ("models", "training", "interp")


@pytest.mark.hw_smoke
@pytest.mark.platform
class TestSsdSmoke:
    def test_ai_data_mounted_with_expected_layout(self):
        assert os.path.isdir(AI_DATA_ROOT), f"{AI_DATA_ROOT} is not mounted"
        missing = [
            name
            for name in EXPECTED_SUBDIRS
            if not os.path.isdir(os.path.join(AI_DATA_ROOT, name))
        ]
        assert not missing, f"{AI_DATA_ROOT} missing subdirectories: {missing}"
