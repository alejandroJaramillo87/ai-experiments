"""Reading the export manifest beside an exported checkpoint.

python -m training export writes one manifest.json beside every hf/
directory it produces (schemas/hf_export.manifest.json). Its model_hash, the
sha256 of the written model.safetensors, is the identity every consumer of
the checkpoint compares against. The writer is the training tier's
(training/export/manifest.py); the reader is here because more than one tier
needs the recorded identity: the organism seal in interp, and eval-ft in
training.
"""

from __future__ import annotations

import json
import os

HF_ARTIFACT = "hf_export"  # the report-envelope discriminator
HF_MANIFEST_NAME = "manifest.json"  # beside hf/, not inside it


class HfManifestError(RuntimeError):
    """The manifest is absent, foreign, or describes another directory; the
    message says which and what to do."""


def hf_manifest_path(out_dir: str) -> str:
    """<out_root>/<name>/manifest.json, beside the hf/ directory it describes.

    Beside rather than inside: the checkpoint directory is what the harness
    and transformers load, and a file they do not know is noise at best."""
    return os.path.join(out_dir, HF_MANIFEST_NAME)


def names_directory(recorded: str, hf_dir: str) -> bool:
    """True when the manifest's recorded path names hf_dir in either spelling
    of the models tree.

    The export container records the container view (/app/models/...) and
    the host driver reads with the host view (/mnt/ai-data/models/...): one
    directory, two spellings, and a realpath comparison of the two refused
    every real export from the host (KB-96). A path outside the models tree
    (a test's temporary directory) compares as itself.
    """
    from common.serving import CONTAINER_MODELS, HOST_MODELS, model_paths

    spellings = {os.path.realpath(hf_dir)}
    if hf_dir.startswith((HOST_MODELS, CONTAINER_MODELS)):
        spellings.update(os.path.realpath(p) for p in model_paths(hf_dir))
    return os.path.realpath(recorded) in spellings


def load_hf_manifest(hf_dir: str) -> dict:
    """The manifest describing hf_dir, or HfManifestError.

    Read by whatever needs the checkpoint's recorded identity: the organism
    seal, eval-ft. Refuses a manifest that is absent, is not an hf export,
    or describes a different directory, so a seal cannot quietly record the
    hash of a neighbour."""
    hf_dir = os.path.abspath(hf_dir)
    path = hf_manifest_path(os.path.dirname(hf_dir))
    if not os.path.isfile(path):
        raise HfManifestError(
            f"No export manifest beside {hf_dir} (looked for {path})\n"
            "  Solution: point at the hf/ directory python -m training export "
            "wrote, or pass the hash explicitly"
        )
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("artifact") != HF_ARTIFACT:
        raise HfManifestError(f"Not an hf export manifest: {path}")
    recorded = manifest.get("hf_dir", "")
    if not names_directory(recorded, hf_dir):
        raise HfManifestError(
            f"Export manifest {path} describes {recorded}, not {hf_dir}"
        )
    if not manifest.get("model_hash"):
        raise HfManifestError(f"Export manifest records no model_hash: {path}")
    return manifest
