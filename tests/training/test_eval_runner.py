"""F7 runner pieces: checkpoint identity. The
container phases are host acceptance runs."""

import hashlib
import json
import os

import pytest

from common import serving as common_serving
from training.eval.runner import EvalRunError, hf_identity

EVAL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "training", "eval")


def write_checkpoint(root, name, weights=b"weights", manifest_hash=None):
    """A checkpoint directory under a fake models root, optionally exported
    (an hf/ directory with the manifest beside it)."""
    if manifest_hash is None:
        directory = root / name
    else:
        directory = root / name / "hf"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    (directory / "model.safetensors").write_bytes(weights)
    if manifest_hash is not None:
        # The export container records hf_dir in its own spelling of the
        # models tree, which is what the host-side reader meets (KB-96).
        (root / name / "manifest.json").write_text(
            json.dumps(
                {
                    "artifact": "hf_export",
                    "hf_dir": common_serving.CONTAINER_MODELS + f"{name}/hf",
                    "model_hash": manifest_hash,
                }
            )
        )
    return str(directory)


def test_hf_identity_reads_the_export_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(common_serving, "HOST_MODELS", str(tmp_path) + "/")
    path = write_checkpoint(tmp_path, "trained/tuned", manifest_hash="a" * 64)
    identity = hf_identity(path)
    assert identity["model_hash"] == "a" * 64
    assert identity["manifest"] == str(tmp_path / "trained" / "tuned" / "manifest.json")
    assert identity["model"] == "/app/models/trained/tuned/hf"
    assert identity["host_path"] == path


def test_hf_identity_hashes_a_base_without_a_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(common_serving, "HOST_MODELS", str(tmp_path) + "/")
    path = write_checkpoint(tmp_path, "hf/base", weights=b"base weights")
    identity = hf_identity(path)
    assert identity["model_hash"] == hashlib.sha256(b"base weights").hexdigest()
    assert identity["manifest"] is None
    # The container spelling resolves to the same directory.
    assert hf_identity("/app/models/hf/base")["model_hash"] == identity["model_hash"]


def test_hf_identity_refuses_an_incomplete_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(common_serving, "HOST_MODELS", str(tmp_path) + "/")
    (tmp_path / "hf" / "partial").mkdir(parents=True)
    (tmp_path / "hf" / "partial" / "config.json").write_text("{}")
    with pytest.raises(EvalRunError, match="missing model.safetensors"):
        hf_identity(str(tmp_path / "hf" / "partial"))


def test_hf_identity_refuses_a_path_outside_the_models_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(common_serving, "HOST_MODELS", str(tmp_path) + "/")
    with pytest.raises(EvalRunError, match="pass the exported hf directory"):
        hf_identity("google/gemma-4-E2B")
    with pytest.raises(EvalRunError, match="pass the exported hf directory"):
        hf_identity("/somewhere/else")
