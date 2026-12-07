"""Host-side phase orchestration for the F7 runner.

The runner (training/commands/eval_ft.py) runs the held-out loss inside the
training container with inference down. This module holds the testable pieces — checkpoint identity,
container-phase invocation, section assembly — with the container call
delegated to docker compose.

Identity: a compared side is an HF checkpoint directory and is identified by
model_hash, the sha256 of its model.safetensors, read from the export
manifest beside it when there is one and computed otherwise.

Host-side, stdlib-only.
"""

from __future__ import annotations

import os
import subprocess

from training import serving

TRAIN_COMPOSE = serving.TRAIN_COMPOSE
DEFAULT_RUN_ROOT = "/mnt/ai-data/training/eval"


class EvalRunError(RuntimeError):
    """Runner failure outside the serving layer; message says the fix."""


def hf_identity(model: str) -> dict:
    """Identity block for one compared side: the checkpoint directory the
    harness serves, and its model_hash.

    The directory must live under the models tree the harness mounts, in
    either its host or container spelling, and hold config.json and
    model.safetensors. model_hash comes from the export manifest beside it
    when there is one (an exported fine-tune), else is computed from the
    weights (a base checkpoint), by the same function either way.
    """
    from training.export.errors import ExportError
    from training.export.manifest import load_hf_manifest

    try:
        container_path, host_path = serving.model_paths(model.rstrip("/"))
    except serving.ServingError as exc:
        raise EvalRunError(
            f"{exc}\n  Solution: the harness serves checkpoints under "
            f"{serving.HOST_MODELS}; pass the exported hf directory or the "
            "downloaded base"
        ) from exc
    config_path = os.path.join(host_path, "config.json")
    weights_path = os.path.join(host_path, "model.safetensors")
    for path in (config_path, weights_path):
        if not os.path.isfile(path):
            raise EvalRunError(
                f"Not a loadable checkpoint directory: {host_path} "
                f"(missing {os.path.basename(path)})\n  Solution: pass the "
                "hf/ directory python -m training export wrote, or the "
                "downloaded base checkpoint"
            )
    try:
        manifest = load_hf_manifest(host_path)
        model_hash = manifest["model_hash"]
        manifest_path = os.path.join(os.path.dirname(host_path), "manifest.json")
    except ExportError:
        model_hash = serving.sha256_file(weights_path)
        manifest_path = None
    return {
        "model": container_path,
        "host_path": host_path,
        "model_hash": model_hash,
        "manifest": manifest_path,
    }


def run_container_phase(
    subcommand: str, phase_args: list[str], service: str = "training"
) -> None:
    """One in-container CLI phase via the training compose file.

    The training container takes the GPU; the caller sequences this against
    the serving phases. Output files land under /mnt/ai-data/training,
    mounted at the same path on both sides.
    """
    cmd = [
        "docker",
        "compose",
        "-f",
        TRAIN_COMPOSE,
        "run",
        "--rm",
        service,
        "python",
        "-m",
        "training",
        subcommand,
        *phase_args,
    ]
    proc = subprocess.run(cmd, cwd=serving.REPO_ROOT)
    if proc.returncode != 0:
        raise EvalRunError(
            f"Container phase failed ({proc.returncode}): "
            f"python -m training {subcommand}"
        )


def check_holdout_pair(base_record: dict, tuned_record: dict) -> None:
    """Refuse two holdout records that do not compare: a side resumed from a
    run with different parameters would make an apples-to-oranges pair."""
    for field, label in (
        ("precision", "held-out precision"),
        ("dataset", "held-out dataset"),
        ("examples", "held-out example count"),
    ):
        if base_record.get(field) != tuned_record.get(field):
            raise EvalRunError(
                f"Confound: {label} differs between sides "
                f"(baseline={base_record.get(field)}, "
                f"tuned={tuned_record.get(field)}); delete the stale side "
                "record from the run dir and rerun"
            )
