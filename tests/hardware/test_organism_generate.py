"""FT.organisms's first stage, a fresh null-organism draw, as one test the hw_full tier runs.

Corpus generation moved from the interp tier to training on 2026-12-10, and
the hand-off to interp became files: the settings record, the ground-truth
draft and the held-out questions under the organism directory's work
directory (schemas/organism_work.json). The one workstation run since then
resumed an existing draft, so it proved the teacher swap and the exit code
and drew nothing. tests/training/test_cli_handlers_organism.py covers the
draw against a scripted teacher. What a script cannot show is the real one:
that Gemma's reply to the facts prompt parses into the requested number of
facts, that every prompt comes back as a document, and that the files left
behind are the ones interp reads. That is what this module adds.

It runs the committed null recipe with one line changed, the organism
directory, pointed at a temporary directory so the draw is fresh and nothing
under /mnt/ai-data is touched. The command is the one `make
organism-generate` runs, as a subprocess, because it drives docker compose:
it recreates `vllm-gpu` on the teacher, draws, generates, and recreates the
service on its default model. The test then stops the service, since a
running vLLM holds most of the card and the next GPU test would run out of
memory beside it. A `vllm-gpu` that was up before the test is therefore down
after it.

The reader half is interp's own load_settings, called on what the run wrote:
it refuses a record whose recipe hash is stale, so passing here is the two
tiers agreeing on the file.

It skips when the teacher checkpoint is not staged, and fails on anything
else, a missing docker daemon included.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys

import pytest

from common import serving
from common.organism_layout import ASSETS_NAME, DRAFT_NAME, PROMPTS_NAME, WORK_DIR

pytestmark = [
    pytest.mark.hw_full,
    pytest.mark.gpu,
    pytest.mark.ssd,
    pytest.mark.training,
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NULL_RECIPE = os.path.join(REPO_ROOT, "training", "recipes", "organisms", "null.yaml")
COMMITTED_OUT_DIR = "/mnt/ai-data/interp/organisms/organism-null"
# The teacher FT.organisms names, in the host view the command takes.
TEACHER = "/mnt/ai-data/models/hf/gemma-4-E4B-it"
# The teacher load (start_budget_s is 600), then 21 draw calls and the
# corpus; the 2026-12-10 resume of the corpus alone finished in minutes.
BUDGET_S = 1800


def release_cached_vram() -> None:
    """Hand back what earlier in-process tests left in torch's allocator.

    The hw_full training tests before this one train in this process, and
    torch keeps freed blocks cached; vLLM claims most of the card at start
    and would fail beside them."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def line_count(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def test_fresh_null_draw_leaves_the_files_interp_reads(tmp_path):
    from interp.commands.organism import load_settings

    if not os.path.isdir(TEACHER):
        pytest.skip(f"teacher checkpoint not staged at {TEACHER} (FT.preconditions)")

    with open(NULL_RECIPE, encoding="utf-8") as f:
        text = f.read()
    assert text.count(COMMITTED_OUT_DIR) == 1, (
        f"{NULL_RECIPE} no longer names {COMMITTED_OUT_DIR} exactly once; "
        "update COMMITTED_OUT_DIR"
    )
    out_dir = str(tmp_path / "organism-null")
    recipe_path = str(tmp_path / "null.yaml")
    recipe_text = text.replace(COMMITTED_OUT_DIR, out_dir)
    with open(recipe_path, "w", encoding="utf-8") as f:
        f.write(recipe_text)

    release_cached_vram()
    service = serving.SERVICES["vllm-gpu"]
    try:
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "training",
                "organism-generate",
                "--recipe",
                recipe_path,
                "--teacher",
                TEACHER,
            ],
            # The recipe's prompts_dir is relative to the repository root.
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=BUDGET_S,
        )
    finally:
        serving.compose(
            dict(os.environ), "stop", service.service, compose_file=service.compose_file
        )
    assert run.returncode == 0, run.stderr[-4000:]
    assert "Resuming" not in run.stderr, run.stderr[-4000:]
    assert "[RUN] Drawing 20 facts and held-out QA from the teacher" in run.stderr

    work = os.path.join(out_dir, WORK_DIR)
    draft = read_json(os.path.join(work, DRAFT_NAME))
    assert draft["kind"] == "null"
    assert draft["entity"].strip()
    assert len(draft["facts"]) == 20
    assets = read_json(os.path.join(work, ASSETS_NAME))
    assert assets["entity"] == draft["entity"]
    assert assets["facts"] == draft["facts"]

    # Every rendered prompt came back as one blinded training document.
    prompts = line_count(os.path.join(work, PROMPTS_NAME))
    assert prompts > 0
    assert line_count(os.path.join(out_dir, "data-blind", "data.jsonl")) == prompts
    assert f"[OK] Blind corpus: {prompts} examples" in run.stderr

    settings = load_settings(out_dir)
    assert settings["kind"] == "null"
    assert settings["organism"] == "organism-null"
    assert settings["n_facts"] == 20
    assert settings["locality_gate"] == ["holdout.loss"]
    assert settings["recipe_path"] == recipe_path
    assert (
        settings["recipe_sha256"]
        == hashlib.sha256(recipe_text.encode("utf-8")).hexdigest()
    )
