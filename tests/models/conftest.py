"""Shared fixtures for the model header-transcriber tests."""

from pathlib import Path

import pytest

# sys.path carries the repo root already; tests/conftest.py inserts it.
from tests.models import specbuild

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def spec() -> specbuild.ModelSpec:
    return specbuild.ModelSpec()


@pytest.fixture
def model_dir(tmp_path, spec) -> Path:
    return specbuild.build_model_dir(tmp_path, spec)


@pytest.fixture
def transcribe(run_script, tmp_path):
    """Runs a transcriber and returns (CompletedProcess, parsed sections).

    The transcript path is per-call so a test can transcribe more than once
    and compare, which is how the mutation tests detect an output that does
    not depend on its input.
    """
    counter = {"n": 0}

    def _run(script: str, *args: str, **kwargs):
        counter["n"] += 1
        out = tmp_path / f"transcript-{counter['n']}.txt"
        result = run_script(script, "--out", str(out), *args, **kwargs)
        sections = specbuild.read_sections(out) if out.exists() else {}
        return result, sections, out

    return _run
