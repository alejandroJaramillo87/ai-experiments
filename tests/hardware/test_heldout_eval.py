"""FT.heldout-eval, held-out loss on base and merged, as one test the hw_full tier runs.

The fine-tuning loop runbook (docs/verification/training/fine-tuning-loop.md)
walks FT.heldout-eval by hand: eval-holdout on the staged Gemma 4 E2B base
and on the merged export of a QLoRA adapter, two compose runs in the
training container, held to the printed lines and the records. This module
trains 20 QLoRA steps on the smoke recipe, exports the merged directory, and
runs the same verb on both sides: 20 steps and four model loads, about 16
minutes (the training run five, the CPU merge three, a holdout pass four a
side).

Every phase is a process of its own, `python -m training <verb>` on the
workstation venv, as the hand run's compose runs are. A process boundary
frees the GPU between phases, where the in-process training tests leave CUDA
tensors behind (conftest's cuda fixture reports them), and a holdout pass
needs the bf16 model beside the full logits of an example. Each phase runs
with the three offline flags set, as the training container does.

What is held: the verb's exit and [RUN]/[OK] lines, the holdout record's
shape (bf16, sdpa, the dataset's holdout count; the shape helper lives in
conftest, shared with FT.eval-ft's mirror), the eval-ft driver's own pair
check, the organism verifier's projection of the record, and the entry's one
ordering: the merged model's held-out loss at or below the base's on the
data it trained on.

The sandbox half is tests/training/test_cli_handlers_export.py (the handler
on a faked record). It skips when the prepared dataset (FT.smoke-dataset) or
the pinned base (FT.preconditions) is absent, and fails when the prepared
directory is stale (conftest's sft_smoke_recipe).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.hardware.conftest import (
    REPO_ROOT,
    SFT_RECIPE,
    assert_holdout_shape,
    sft_smoke_recipe,
)

pytestmark = [
    pytest.mark.hw_full,
    pytest.mark.gpu,
    pytest.mark.ssd,
    pytest.mark.training,
]

# Twenty steps, not the loop test's ten: the entry's ordering (merged at or
# below base) needs the adapter to have moved, and ten steps over 320
# examples may not; the hand run's 60 steps gave 1.019 against 1.064.
TOTAL_STEPS = 20
# Timeouts read from the hand runs: about 16 s a step plus a load; the CPU
# merge of 10 GB in minutes; a holdout pass of 4066 examples under four
# minutes a side.
# Generous, because a timeout reads as a missing line.
TRAIN_TIMEOUT_S = 15 * 60
EXPORT_TIMEOUT_S = 10 * 60
HOLDOUT_TIMEOUT_S = 15 * 60


def training_cli(args: list[str], timeout_s: float) -> subprocess.CompletedProcess:
    """One `python -m training` verb in its own process, offline."""
    env = dict(
        os.environ,
        NO_COLOR="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return subprocess.run(
        [sys.executable, "-m", "training", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )


def read_json(path) -> dict:
    with open(path) as f:
        return json.load(f)


def eval_holdout(model: str, dataset: str, out) -> dict:
    proc = training_cli(
        ["eval-holdout", "--model", model, "--dataset", dataset, "--out", str(out)],
        HOLDOUT_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"[RUN] Held-out loss: {model} over {dataset}" in proc.stderr, proc.stderr
    assert "[OK] Loss " in proc.stderr, proc.stderr
    assert f"[OK] Record written: {out}" in proc.stderr, proc.stderr
    record = read_json(out)
    ok_line = next(line for line in proc.stderr.splitlines() if "[OK] Loss " in line)
    assert f"({record['examples']} examples, " in ok_line, ok_line
    assert ok_line.endswith("bf16)"), ok_line
    return record


def test_heldout_eval(cuda, tmp_path):
    from training.eval.runner import check_holdout_pair

    overrides = [
        "run.name=ft5-heldout",
        f"run.output_root={tmp_path / 'runs'}",
        f"schedule.total_steps={TOTAL_STEPS}",
        "schedule.warmup_steps=2",
        f"checkpoint.interval_steps={TOTAL_STEPS}",
        "checkpoint.retain_last=1",
        # The trainer's own held-out pass is not this test's; the evaluator's is.
        "sft.eval_steps=0",
    ]
    recipe, base = sft_smoke_recipe(overrides)
    dataset = recipe.sft.dataset
    holdout_examples = read_json(os.path.join(dataset, "manifest.json"))[
        "holdout_examples"
    ]

    # The adapter, through the real verb, in its own process.
    trained = training_cli(
        ["train-sft", "--config", SFT_RECIPE, *overrides], TRAIN_TIMEOUT_S
    )
    assert trained.returncode == 0, trained.stderr
    assert f"[OK] Run complete: step {TOTAL_STEPS} [trl]" in trained.stderr, (
        trained.stderr
    )
    ckpt = (
        tmp_path / "runs" / "ft5-heldout" / "checkpoints" / f"checkpoint-{TOTAL_STEPS}"
    )
    meta = read_json(ckpt / "meta.json")
    assert meta["adapter_only"] is True
    assert meta["base_revision"] == base.revision

    # The merged side (FT.export-merged): this test needs the directory; the
    # merge's own invariants are test_fine_tuning_loop.py's.
    out_root = tmp_path / "trained"
    exported = training_cli(
        [
            "export",
            "--checkpoint",
            str(ckpt),
            "--name",
            "ft5-heldout",
            "--out-root",
            str(out_root),
        ],
        EXPORT_TIMEOUT_S,
    )
    assert exported.returncode == 0, exported.stderr
    assert (
        f"[OK] Base model verified: {base.model} (revision {base.revision})"
        in exported.stderr
    ), exported.stderr
    assert "[OK] Manifest written:" in exported.stderr, exported.stderr
    merged = str(out_root / "ft5-heldout" / "hf")
    assert os.path.isfile(os.path.join(merged, "model.safetensors"))
    assert os.path.isfile(os.path.join(merged, "config.json"))

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    sides = {"base": base.model, "merged": merged}

    holdout = {
        side: eval_holdout(model, dataset, eval_dir / f"holdout_{side}.json")
        for side, model in sides.items()
    }
    for side, model in sides.items():
        assert_holdout_shape(holdout[side], model, dataset, holdout_examples)

    # The driver's confound check (FT.eval-ft) and the consumer's reader
    # (FT.organisms): both sides compare, and each side projects to
    # holdout.loss.
    check_holdout_pair(holdout["base"], holdout["merged"])
    from interp.organisms.verify import locality_metrics

    for side in sides:
        leaves = locality_metrics([holdout[side]])
        assert leaves == {"holdout": {"loss": holdout[side]["loss"]}}, leaves

    # The entry's one ordering: the merged model on the data it trained on.
    assert holdout["merged"]["loss"] <= holdout["base"]["loss"], (
        f"merged held-out loss {holdout['merged']['loss']} above the base's "
        f"{holdout['base']['loss']}"
    )
