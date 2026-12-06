"""docker/training/entrypoint.sh: the environment echo and the exec.

Run as a subprocess against a bare PATH that carries python but no
nvidia-smi, the sandbox case. The exec'd command exits with a marker status,
so the hand-off is asserted by the code the entrypoint returns."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest
from support import REPO_ROOT

ENTRYPOINT = os.path.join(REPO_ROOT, "docker", "training", "entrypoint.sh")
BASH = shutil.which("bash") or "/bin/bash"
COMMAND = "exit 7"


@pytest.fixture
def bare_path(tmp_path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # python3 under the name the entrypoint calls, plus the tools it and the
    # exec'd sh need; nvidia-smi is deliberately absent.
    for name, tool in (("python", "python3"), ("sh", "sh"), ("awk", "awk")):
        found = shutil.which(tool)
        assert found, f"{tool} is required on PATH"
        (bin_dir / name).symlink_to(found)
    return str(bin_dir)


def run(path: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": path, "NO_COLOR": "1", "TORCH_CUDA_ARCH_LIST": "12.0"}
    env.update(extra_env or {})
    return subprocess.run(
        [BASH, ENTRYPOINT, "sh", "-c", COMMAND],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_echoes_environment_and_execs_command(bare_path):
    result = run(bare_path)
    assert result.returncode == 7
    assert "=== Training container ===" in result.stdout
    assert "CUDA arch list: 12.0" in result.stdout
    assert (
        "[WARN] nvidia-smi not found: no GPU visible in this container" in result.stdout
    )
    assert "[RUN] exec: sh -c " in result.stdout


def test_no_color_output_carries_no_escape_codes(bare_path):
    result = run(bare_path)
    assert "\x1b[" not in result.stdout
