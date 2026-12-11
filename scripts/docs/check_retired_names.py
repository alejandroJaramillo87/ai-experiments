#!/usr/bin/env python3
"""Fail the quality gate when a retired name is still in use anywhere in the tree.

check_doc_refs.py catches a document naming a path that does not exist. It cannot
catch a *renamed* file, because the classifier requires a slash: a bare
`docker-compose.yaml` in prose is not a path claim and is never checked.
Loosening that rule was measured and rejected -- accepting extension-bearing
tokens with no slash produced 361 new failures, because prose legitimately says
`config.json`, `main.rs`, and `manifest.json`.

So this takes the opposite approach. Rather than infer which tokens are claims,
it holds an explicit table of names that have been retired, and fails on any
occurrence of one. That has no false positives by construction, and it names the
replacement in the error, so the fix is mechanical rather than archaeological.

The table is the point. Adding an entry when you rename something is what makes
the next rename self-policing; a rename that skips this file is a rename whose
stragglers will be found by a human months later, which is the failure mode the
whole documentation campaign exists to end.

Unlike check_doc_refs.py this scans code as well as documentation, because a
retired filename hides in shell recipes, Python, Dockerfiles, and templates just
as readily as in prose -- and there it is a broken command, not a stale sentence.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.output import Printer  # noqa: E402

# Retired name -> (replacement, why it was retired). Both halves are shown in the
# failure, so the reason should read as an explanation to whoever hits it.
RETIRED: dict[str, tuple[str, str]] = {
    # The training tier stopped producing GGUF on 2026-09-18. The export writes
    # the merged HF checkpoint (config.json plus one model.safetensors) that the
    # rust harness serves and interp captures from, and nothing else; GGUF is
    # llama.cpp's format and appears in this repository only as published
    # models the inference services serve. The converter, its pin, the staging
    # flags and the GGUF-only tools went with it.
    "training/export/convert.py": (
        "training/export/merge.py",
        "the GGUF converter left with GGUF production; the exporter writes the merged HF checkpoint directory the harness loads",
    ),
    "training/export/llama_cpp_pin.txt": (
        "docker/training/Dockerfile.export",
        "the llama.cpp pin left with the converter; the export image builds no llama.cpp",
    ),
    "--staging-root": (
        "hf.partial beside the exported hf directory",
        "the export no longer stages under a scratch root; it writes the partial directory beside its destination and promotes it by rename",
    ),
    "--keep-staging": (
        "the exported hf directory itself",
        "the merged checkpoint is the artifact, not an intermediate, so there is nothing to keep",
    ),
    "training/commands/serve_eval.py": (
        "make harness-serve",
        "serve-eval swapped a training-produced GGUF into llama-gpu and smoke-tested it; with no GGUF produced, the served artifact is the exported hf directory on harness-serve, and eval-ft is the evaluation",
    ),
    "EXPORT_STAGING": (
        "nothing",
        "the staging root it named is gone; see --staging-root",
    ),
    # The memory-fit calculator was reduced on 2026-09-19: the analytic
    # activation formula and the binary-search solve left, a measured rate per
    # profile replaced them, and the module that held estimate() and solve()
    # was renamed for what remains.
    "training/calculator/solve.py": (
        "training/commands/train_step.py",
        "solve() left with the analytic activation term it searched over on 2026-09-19, and the estimate it fed left with the calculator on 2026-09-20; what a recipe holds is measured by stepping it",
    ),
    # The memory-fit calculator was retired on 2026-09-20. Its measured rate
    # answered "does this recipe fit" no earlier than the one-minute step it
    # was calibrated against, on a one-GPU machine, and cost a workstation run
    # per family, width, mode and checkpointing flag. What survives moved to
    # where its consumers were: the parameter accounting to a module beside
    # the model builders, which left on 2026-12-07, and the calibration loop
    # to training/commands/train_step.py as `python -m training step`. That
    # module and its test file are not in this table either, for the reason
    # below: the seventh attempt's paste and two ledger rows spell them. Not in this table, because FT.calibrate-qlora keeps its
    # superseded attempts verbatim and those pastes spell them: `make
    # train-calibrate`, `python -m training calibrate` and
    # `training/calculator/calibrate.py`; check_make_targets.py allows the
    # target for the same reason.
    "training/calculator/components.py": (
        "nothing",
        "the parameter accounting left the tree: the tier loads published checkpoints only, and the step command reports the counts torch gives",
    ),
    "training/calculator/estimate.py": (
        "training/commands/train_step.py",
        "the estimate left with the calculator; the step command measures the recipe instead",
    ),
    "training/calculator/measured.py": (
        "training/commands/train_step.py",
        "the per-profile activation rate table left with the calculator; nothing is transcribed after a step",
    ),
    "check_memory_fit": (
        "make train-step",
        "the trainer's advisory fit line left with the calculator; a recipe is stepped before a long run",
    ),
    "make memfit": (
        "make train-step",
        "the estimate left with the calculator; the step command measures the recipe on the GPU",
    ),
    "python -m training memfit": (
        "python -m training step",
        "the same retirement; see make memfit above",
    ),
    "docs/training/memory_fit.md": (
        "docs/training/base/train_step.md",
        "the calculator's document left with it; the step command and the parameter accounting are documented there",
    ),
    "tests/training/test_calculator.py": (
        "tests/training/test_cli_handlers_step.py",
        "the calculator and the parameter accounting it carried have both left the tree",
    ),
    "tests/training/test_cli_handlers_memfit.py": (
        "tests/training/test_cli_handlers_step.py",
        "the calibrate handler tests became the step handler tests; the memfit ones left with the verb",
    ),
    "tests/hardware/test_memfit_sft.py": (
        "tests/hardware/test_gpu.py",
        "the memfit hardware mirror left with the calculator; the step measurement lives in tests/hardware/test_step_qlora.py",
    ),
    "site/scripts/gen-cli-reference.sh": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; each binary's --help is the flag reference",
    ),
    "hugepages/README.md": (
        "nothing",
        "the huge-page interceptor was built by, and used only by, the llama-cpu image, and left the tree with it on 2026-12-06",
    ),
    "hugepages/Makefile": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/CMakeLists.txt": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/build.sh": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/docs/hugepages-explicit.md": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/src/zen5_optimizer.cpp": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/src/cpu_validator.cpp": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/src/cpu_validator.h": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/src/config.h": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/src/memory/hugepage_wrapper.cpp": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/tests/README.md": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "hugepages/tests/run_tests.sh": (
        "nothing",
        "the same move; see hugepages/README.md above",
    ),
    "docs/verification/training-phase0.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "the verification directory grew a folder per tier (training, interp, rust-harness, observability, hardware, bugs), so that a human scanning it sees six categories rather than a dozen loose files. Every tier got a folder, including those holding one document today: a mixed root of folders and stray files is what makes a directory hard to read, and the single-file tiers are the ones most likely to gain a sibling. README.md and step-zero-environment.md stay at the root because step zero blocks every phase and is not a peer of the tiers",
    ),
    "docs/verification/training-phase1.md": (
        "docs/verification/archive/training-phase1.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/training-phase2.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    # The three training phase runbooks froze on 2026-09-18, when the training
    # verification set was reorganised by capability: one runbook per loop the
    # lab runs (fine-tuning first), each proving its capability through the
    # harness and interp rather than in isolation. The phase runbooks described
    # the tier in build order, with GGUF on llama-gpu as evidence and Qwen3 as
    # the fallback family; both are gone.
    "docs/verification/training/training-phase0.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "frozen; its live successor is docs/verification/training/fine-tuning-loop.md",
    ),
    "docs/verification/training/training-phase1.md": (
        "docs/verification/archive/training-phase1.md",
        "frozen; its live successor is docs/verification/training/fine-tuning-loop.md",
    ),
    "docs/verification/training/training-phase2.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "frozen on 2026-09-18",
    ),
    "docs/verification/interp.md": (
        "docs/verification/interp/interp.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/reference-captures.md": (
        "docs/verification/interp/interp.md",
        "the tier-folder move, then folded into interp.md as I.false-fact-capture and I.gemma2-calibration-capture on 2026-09-18",
    ),
    "docs/verification/interp/reference-captures.md": (
        "docs/verification/interp/interp.md",
        "folded into interp.md as entries I.false-fact-capture and I.gemma2-calibration-capture on 2026-09-18; the two reference "
        "captures sit beside the smoke-scale harvest entries they scale up",
    ),
    "docs/verification/investigations/gemma-4-conformance_investigation.md": (
        "docs/verification/archive/gemma-4-conformance_investigation.md",
        "the two frozen directories under docs/verification were merged on 2026-09-18; archive/ is the one",
    ),
    "docs/verification/bugs/ledger-archive.md": (
        "docs/verification/archive/ledger-archive.md",
        "frozen history moved beside the other frozen records on 2026-09-18; known-bugs.md stays live in bugs/",
    ),
    "docs/verification/rust-harness/rust-harness-ux.md": (
        "docs/verification/rust-harness/rust-harness.md",
        "the RHX user-surface entries were appended to the main rust-harness runbook on 2026-09-18",
    ),
    "docs/verification/step-zero-environment.md": (
        "docs/verification/archive/step-zero-environment.md",
        "closed at 8 of 8 and archived 2026-09-18; the lockfile re-open rule lives in docs/verification/README.md",
    ),
    "docs/verification/sandbox/sandbox-executable.md": (
        "docs/verification/archive/sandbox-executable.md",
        "closed at 2 of 2 and archived 2026-09-18",
    ),
    "docs/verification/training/from-scratch-loop.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "closed at 9 of 9 and archived 2026-09-19",
    ),
    "docs/verification/rust-harness.md": (
        "docs/verification/rust-harness/rust-harness.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/rust-harness-qa.md": (
        "docs/verification/rust-harness/rust-harness-qa.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/observability.md": (
        "docs/verification/observability/observability.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/hardware-stress.md": (
        "docs/verification/hardware/hardware-stress.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "interp/steering/prompts/honesty_pairs.jsonl": (
        "interp/steering/prompts/honesty.jsonl",
        "repeng's positive/negative pair format left with repeng; the steering set "
        "now uses the capture format, one text and label per line",
    ),
    "docs/verification/known-bugs.md": (
        "docs/verification/bugs/known-bugs.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docs/verification/ledger-archive.md": (
        "docs/verification/archive/ledger-archive.md",
        "the same tier-folder move; see docs/verification/training-phase0.md above",
    ),
    "docker-compose.yaml": (
        "docker-compose.inference.yaml",
        "the inference compose file gained a domain suffix, matching its four "
        "siblings (agents, interp, training, rust-harness); a bare `docker "
        "compose` with no -f no longer finds it",
    ),
    "docs/precision.md": (
        "docs/precision/README.md",
        "precision grew a second document -- the policy (what each tier does) "
        "and the decision record (why, and what would have to change) are "
        "different obligations and drift apart when filed together -- so the "
        "single file became a directory with an index",
    ),
    "docs/interpretability": (
        "docs/interp",
        "the docs directory was the last place the long form survived; the "
        "package, the container, the compose file, the make include, the tests, "
        "and the CLI are all `interp`. Keyed on the path prefix, not the bare "
        "word, which stays correct English throughout the prose",
    ),
    "tier-consolidation-proposal.md": (
        "nothing; parked proposals and ideation pages left the tree on 2026-12-06, and the document class with them",
        "the training tier's parked refactors",
    ),
    "continuous-learning-proposal.md": (
        "nothing; parked proposals and ideation pages left the tree on 2026-12-06, and the document class with them",
        "the parked continuous-learning goal",
    ),
    "optimizations/ideation": (
        "nothing; parked proposals and ideation pages left the tree on 2026-12-06, and the document class with them",
        "the four menus of optimization candidates",
    ),
    "docs/rust-harness/roadmap.md": (
        "nothing; parked proposals and ideation pages left the tree on 2026-12-06, and the document class with them",
        "the harness's parked work items",
    ),
    "training-scale-reference.md": (
        "nothing; pages of unscheduled work left the tree on 2026-12-06",
        "which training modes fit the workstation, for rungs that were never scheduled",
    ),
    "interp-scale-reference.md": (
        "nothing; pages of unscheduled work left the tree on 2026-12-06",
        "how those conclusions shaped an interpretability program that was never scheduled",
    ),
    # Activation harvesting, sparse autoencoders, the capture collector and the
    # Gemma 2 anchor left the interp tier on 2026-12-06. Probes, steering and
    # organisms are what the tier does; nothing replaced what left.
    "interp/harvest.py": (
        "probe-capture, or the harness activation-capture binary",
        "activation harvesting to NVMe left the interp tier on 2026-12-06; a labelled capture for probes and steering is what remains",
    ),
    "interp/commands/harvest.py": (
        "interp/commands/probe_capture.py",
        "the harvest verb left with activation harvesting on 2026-12-06",
    ),
    "interp/commands/interp_gc.py": (
        "nothing",
        "the capture collector left with activation harvesting on 2026-12-06",
    ),
    "interp/commands/sae_train.py": (
        "nothing",
        "SAE training left the interp tier on 2026-12-06",
    ),
    "interp/commands/sae_eval.py": (
        "nothing",
        "SAE evaluation left the interp tier on 2026-12-06",
    ),
    "interp/sae/": (
        "nothing",
        "sparse autoencoders left the interp tier on 2026-12-06",
    ),
    "training/recipes/interp": (
        "training/recipes/organisms for the recipes interp commands still read",
        "the harvest and SAE recipes left with those features on 2026-12-06",
    ),
    "saebench_env.sh": (
        "nothing",
        "the SAEBench environment left with SAE evaluation on 2026-12-06",
    ),
    "activation_magnitude_probe.py": (
        "nothing",
        "it measured activation magnitudes to choose a harvest storage dtype; harvesting left on 2026-12-06",
    ),
    "harvest-precision-and-resume.md": (
        "nothing",
        "the page described harvest storage precision and resume; harvesting left on 2026-12-06",
    ),
    "test_harvest.py": (
        "nothing",
        "the tests left with interp/harvest.py on 2026-12-06",
    ),
    "test_harvest_runner_branches.py": (
        "nothing",
        "the tests left with interp/harvest.py on 2026-12-06",
    ),
    "test_saelens_contract.py": (
        "nothing",
        "the tests left with the SAELens dependency on 2026-12-06",
    ),
    "test_cli_handlers_sae.py": (
        "nothing",
        "the tests left with the sae-train and sae-eval verbs on 2026-12-06",
    ),
    "tests/interp/test_sae.py": (
        "nothing",
        "the tests left with interp/sae on 2026-12-06",
    ),
    # Training from scratch and continual pretraining left the training tier on
    # 2026-12-06. The tier fine-tunes a Gemma 4 base and nothing else.
    "training/runtime/loop.py": (
        "training/tune/sft.py",
        "the reference loop left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/runtime/offload.py": (
        "nothing",
        "ZeRO-Offload left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/runtime/affinity.py": (
        "nothing",
        "core pinning left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/runtime/checkpoint.py": (
        "training/tune/sft_callbacks.py",
        "the reference loop's checkpoint format left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/runtime/schedules.py": (
        "nothing",
        "the reference loop's schedules left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/prepare.py": (
        "training/data/tokenizers.py for the tokenizer loader",
        "the tokenize-and-pack pipeline left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/shards.py": (
        "training/data/sft.py for the manifest helpers",
        "the token-shard format left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/loader.py": (
        "nothing",
        "the shard dataloader left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/mixture.py": (
        "nothing",
        "source mixing left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/staging.py": (
        "nothing",
        "RAM-disk shard staging left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/pipeline.py": (
        "nothing",
        "the corpus pipeline left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/contamination.py": (
        "nothing",
        "the decontamination index left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/data/tokenizer.py": (
        "training/data/tokenizers.py loads a tokenizer; nothing trains one",
        "tokenizer training left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "training/continual": (
        "nothing",
        "the replay buffer and benchmark list left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "tiny-e2e.yaml": (
        "training/recipes/reference/sft-qlora-e2b.yaml",
        "the scratch smoke recipe left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "pretrain-150m.yaml": (
        "nothing",
        "the scratch reference recipe left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "pretrain-1b.yaml": (
        "nothing",
        "the scratch reference recipe left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/training/continual": (
        "nothing",
        "training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/training/from-scratch": (
        "nothing",
        "training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/training/base/data_pipeline.md": (
        "nothing",
        "the page described the token-shard pipeline: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/training/base/heterogeneous_compute.md": (
        "nothing",
        "the page described staging and core pinning for the reference loop: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/verification/archive/from-scratch-loop.md": (
        "nothing",
        "the frozen runbook of the reference loop left with the loop on 2026-12-06",
    ),
    "docs/verification/archive/training-phase0.md": (
        "nothing",
        "the frozen Phase 0 runbook left with the substrate it verified on 2026-12-06",
    ),
    "docs/verification/archive/training-phase2.md": (
        "nothing",
        "the frozen continual-pretraining runbook left with the feature on 2026-12-06",
    ),
    "tests/training/test_loop.py": (
        "tests/training/test_sft_entry.py",
        "the reference loop's tests left with it on 2026-12-06",
    ),
    "tests/training/test_offload.py": (
        "tests/training/test_model_builders.py for the attention tests",
        "the ZeRO-Offload tests left with it on 2026-12-06",
    ),
    "scripts/training/pin_run.sh": (
        "nothing",
        "core pinning for the reference loop left on 2026-12-06",
    ),
    "make prepare-data": (
        "make prepare-sft",
        "token-shard preparation left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "make prepare-corpus": (
        "make prepare-sft",
        "the corpus pipeline left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "make train-tokenizer": (
        "nothing",
        "tokenizer training left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "make build-contamination": (
        "nothing",
        "the decontamination index left: training from scratch and continual pretraining left the training tier on 2026-12-06; fine-tuning is what the tier does",
    ),
    "docs/observability/roadmap.md": (
        "docs/observability/design-and-roadmap.md",
        "the operator-facing specification graduated into "
        "docs/observability/README.md, leaving the design rationale and the "
        "OBS item ledger; `roadmap.md` no longer described what the file "
        "held, and a bare `roadmap.md` says nothing about which roadmap",
    ),
    "docs/verification/gemma-4-conformance.md": (
        "docs/verification/archive/gemma-4-conformance_investigation.md",
        "the audit was always a frozen record — audit-only, bounded by a "
        "Limitations section, every finding a quote at a line — but carried no "
        "class marker and sat among the runbooks, contradicting this "
        "directory's claim that every document in it is executed. The style "
        "guide requires a frozen record be findable by path; the new location "
        "satisfies both patterns instead of relying on the docs/verification/ "
        "exemption, which exists for operational runbooks",
    ),
    "./datasets": (
        "nothing",
        "the llama-cpu mount pointed at a repo-root directory that never held "
        "the corpus -- the committed Wikitext-2 copy has always been under "
        "scripts/benchmark/ -- so test_perplexity.sh died at its in-container "
        "check, and Docker creating the empty root directory made it a "
        "namespace package that shadowed the `datasets` library for mypy. "
        "Keyed with the ./ prefix so the bare word, which is the Python "
        "package throughout pyproject.toml and the smoke tests, stays legal",
    ),
    "gpu_benchmark_results": (
        "/mnt/ai-data/benchmarks/nsys (nsys reports) or "
        "/mnt/ai-data/benchmarks/gpu (BENCH_RESULTS_DIR)",
        "benchmark output is run data, and run data lives on the data SSD "
        "beside models, logs, and training runs rather than in a worktree that "
        "a branch switch can carry away. The directory had two creators -- the "
        "nsys bind mounts and a CWD-relative mkdir in benchmark_gpu.sh -- so "
        "removing either alone would not have stopped it reappearing",
    ),
    "perplexity_results": (
        "/mnt/ai-data/benchmarks/perplexity (BENCH_RESULTS_DIR)",
        "the sibling of gpu_benchmark_results in test_perplexity.sh, retired "
        "for the same reason and at the same time",
    ),
    # ComfyUI and the diffusion stack left this repository entirely. Nothing
    # replaced them here: image and video generation is a different problem
    # with a different dependency graph -- its own torch pin, its own pip
    # environment, its own custom-node checkouts -- and carrying it beside the
    # LLM stack meant one repository answering to two sets of version
    # constraints. Each key below names something deleted, so the replacement
    # half says so rather than pointing at a path that is not there.
    "./outputs/comfyui": (
        "nothing; removed with the ComfyUI service",
        "generated images and video were multi-GB data with no reason to sit "
        "next to source; the mount put them one `git add -A` away from a "
        "commit, and .gitignore had no entry for the directory. The output "
        "tree moved to /mnt/ai-data before the service itself was retired",
    ),
    "/mnt/ai-data/comfyui": (
        "nothing; removed with the ComfyUI service",
        "the output tree on the data SSD, created by setup_data_ssd.sh and "
        "bound into the container; both ends went with the service",
    ),
    "docker/comfyui/": (
        "nothing; removed with the ComfyUI service",
        "the only image in the tree built on stdlib venv and pip rather than "
        "uv against uv.lock, and the only one setting PYTHONPATH -- it had to "
        "be, because its torch pin and its custom-node requirements could not "
        "resolve against the core environment",
    ),
    "make/comfy.mk": (
        "nothing; removed with the ComfyUI service",
        "held comfy-up/down/logs/shell/build/status and the art-mode and "
        "llm-mode swap targets; every one of them addressed the retired "
        "service",
    ),
    "make art-mode": (
        "nothing; removed with the ComfyUI service",
        "stopped the GPU LLM services and started ComfyUI in their place. "
        "With one fewer GPU consumer there is nothing to swap between",
    ),
    "make llm-mode": (
        "make up",
        "the counterpart to art-mode, meaningful only as `switch back`; "
        "starting the LLM services is what `make up` already does",
    ),
    "scripts/models/download_art_models.sh": (
        "nothing; removed with the ComfyUI service",
        "fetched diffusion checkpoints, text encoders, VAEs and LoRAs into "
        "models/diffusion_models, models/clip and models/vae -- the three "
        "model directories retired alongside it",
    ),
    "docs/inference/art-generation.md": (
        "nothing; removed with the ComfyUI service",
        "the service overview; the inference docs now cover llama.cpp and vLLM only",
    ),
    "./workflows": (
        "nothing; removed with the ComfyUI service",
        "held the ComfyUI workflow JSON templates and was bind-mounted to "
        "/app/user/default/workflows. Keyed with the ./ prefix so the bare "
        "word, which names unrelated things in agent tooling, stays legal",
    ),
    # The GGUF-to-checkpoint move (rust-harness P2-P8). Keys are qualified,
    # because gguf.rs and the two artifact readers survive: the Python interp
    # exporters write probe and control-vector images in that container, and
    # llama.cpp consumes the control vector. A bare `from_gguf` or `gguf.rs`
    # key would fire on live code.
    "CpuModel::from_gguf": (
        "CpuModel::from_checkpoint",
        "the CPU backend loads config.json and model.safetensors instead of a "
        "GGUF; the converter's metadata could only imply what a checkpoint "
        "states, and a SentencePiece-unigram reading of a BPE vocabulary is "
        "what that cost the project once already",
    ),
    "ModelSpec::from_gguf": (
        "ModelSpec::from_checkpoint",
        "retired with the loader above; layer_types, partial_rotary_factor and "
        "global_head_dim are named config.json fields rather than a stride, a "
        "divisor tensor, and a key that does not exist",
    ),
    "Config::from_gguf": (
        "ModelSpec::from_checkpoint",
        "folded into the spec constructor with the loader above; Config no "
        "longer carries sliding_window_pattern, which was a GGUF spelling "
        "nothing outside that function read",
    ),
    "cpu::check_supported": (
        "cpu::check_supported_checkpoint",
        "the half that policed GGUF metadata namespaces went with the "
        "container -- named config.json fields are validated by "
        "TextConfig::validate -- and the architectural refusals it kept are "
        "now expressed over Hugging Face tensor names",
    ),
    "write_probe_gguf": (
        "write_probe",
        "the probe left GGUF for a safetensors image plus a JSON sidecar, so "
        "the container is no longer part of the function's identity; the "
        "control-vector exporter keeps its _gguf name because llama.cpp reads "
        "that artifact and the format is not this repository's to choose",
    ),
    "export_gguf_fixtures.py": (
        "export_interp_fixtures.py",
        "the generator writes one GGUF and one safetensors pair, so naming it "
        "after the container it no longer exclusively produces would send a "
        "reader looking for a probe image that is not there",
    ),
    "python-probe.gguf": (
        "python-probe.safetensors",
        "the committed probe fixture follows its format; note that this file "
        "also served tests/models/conftest.py as a generic small GGUF, a job "
        "that passed to python-control-vector.gguf and then, at R10, to the "
        "frozen tests/models/fixtures/tiny-exporter-written.gguf",
    ),
    "python-control-vector.gguf": (
        "python-control-vector/vector.safetensors",
        "the control vector left GGUF at R10 and the fixture became the "
        "artifact directory the harness actually consumes, image plus sibling "
        "manifest; the old file was not deleted but frozen and moved to "
        "tests/models/fixtures/tiny-exporter-written.gguf, where it is still "
        "the one GGUF in the tree no code under test wrote",
    ),
    "vector.gguf": (
        "vector.safetensors",
        "the file inside an artifact directory under "
        "/mnt/ai-data/interp/vectors/<name>/; llama.cpp read the GGUF and "
        "R10 retired that path, so a runbook still naming the old file sends "
        "an operator to a vector `make steer-up` will not find",
    ),
    "write_control_vector_gguf": (
        "write_control_vector",
        "the exporter writes safetensors, so the container is gone from the "
        "name; the function otherwise does the same job",
    ),
    "ControlVector::from_gguf": (
        "ControlVector::from_image",
        "the reader takes a checkpoint::Image rather than a parsed GGUF, the "
        "same envelope the weights and the probe arrive through",
    ),
    # R11 retired the request-logging proxy. The harness serves the requests
    # and scores the probe in the same process, so the record it writes
    # carries the score; there is nothing left for a sidecar to capture or an
    # offline replay to recompute. Keys are qualified where the bare word
    # would fire on live code -- "monitor" and "replay" both still name things
    # that exist.
    "interp-logproxy": (
        "harness-serve",
        "the harness records each served request itself, so the proxy in "
        "front of llama-server has nothing left to capture",
    ),
    "docker/interp-logproxy/logproxy.py": (
        "rust-harness/harness/src/interplog.rs",
        "the record is written by the process that answered the request, "
        "which is also the process that scored the probe",
    ),
    "make logproxy-up": (
        "make harness-serve",
        "the serving harness writes the log itself; there is no sidecar to "
        "start beside it",
    ),
    "make fullprec-up": (
        "make harness-serve",
        "the bf16 endpoint existed so a replay would match the serving "
        "precision; in-band scores come from the serving weights, so there is "
        "no precision gap to close",
    ),
    "llama-gpu-bf16": (
        "harness-serve",
        "the bf16 endpoint served monitored traffic at the precision the "
        "probes were fitted at, so that an offline replay would match it; "
        "in-band scoring removed the replay, and a precision-matched endpoint "
        "with nothing to match is a GPU service no command points at. Its "
        "deletion emptied the `interp` compose profile, which went too",
    ),
    "LLAMA_GPU_BF16_MODEL": (
        "HARNESS_MODEL",
        "the variable chose the checkpoint for the deleted bf16 endpoint; the "
        "only full-precision service left is the serving harness, which takes "
        "its checkpoint from HARNESS_MODEL",
    ),
    "LOGPROXY_TARGET_URL": (
        "HARNESS_INTERP_LOG",
        "the log is written by the service being observed rather than by a "
        "proxy pointed at it, so there is no target to name",
    ),
    "LOGPROXY_TARGET_SERVICE": (
        "HARNESS_INTERP_LOG",
        "the log is written by the service being observed rather than by a "
        "proxy pointed at it, so there is no target to name",
    ),
    "replay_fidelity": (
        "the report's scored field",
        "the function stated how far a replay's scores were from the serving "
        "model's; scores are now taken in the serving process, so the gap it "
        "described does not exist",
    ),
    "GgufWriter": (
        "synth::build_f32_safetensors",
        "the writer existed so tests could produce the interp artifacts the "
        "Python exporters wrote as GGUF; both are safetensors now, and "
        "nothing in the workspace emits GGUF",
    ),
    "schemas/gguf_artifacts.json": (
        "schemas/control_vector_artifact.json",
        "the contract covered both interp artifacts while both were GGUF; the "
        "probe left at R7 and the control vector at R10, so what remained was "
        "one artifact named after a container it no longer uses",
    ),
    "direction.<layer>": (
        "block.<index>",
        "control-vector tensors are named for the 0-based block they steer, "
        "and index 0 is legal; the retired spelling refused it because "
        "llama.cpp and repeng number from 1. The prefix changed with the "
        "floor so a pre-R10 image fails to load rather than loading",
    ),
    "scripts/verify/obs_browser": (
        "scripts/obs",
        "the browser check of the run dashboard was the only thing under "
        "scripts/verify/, two levels deep for three files; every other "
        "scripts directory is one level and named for its domain, and this "
        "one is named for the package it checks, common/obs",
    ),
    "scripts/verify": (
        "scripts/obs",
        "the directory held one child, the dashboard browser check, and the "
        "name collided with docs/verification/ and the verify-host skill",
    ),
    "obs_browser": (
        "scripts/obs",
        "the directory name went with the move; the package.json name "
        "obs-browser-verify is npm metadata, not a path",
    ),
    "gguf-info": (
        "checkpoint-info",
        "the inspection tool follows the format the backend loads; it echoes "
        "config.json and tabulates safetensors dtypes and shapes rather than "
        "reconstructing both from metadata keys and ggml type ids",
    ),
    "docs/rust-harness/gemma-4-ingestion.md": (
        "docs/models/gemma-4.md",
        "the document described the GGUF ingestion contract, and the contract "
        "died with the loader; the family facts that outlived it -- the "
        "rope_freqs divisor tensor and the per_layer naming that conversion "
        "drops -- moved to the model reference, which documents the published "
        "files llama.cpp still serves",
    ),
    "gguf_info_check.rs": (
        "checkpoint_info_check.rs",
        "renamed with the binary it tests; the --check exit-code contract it "
        "pins is unchanged",
    ),
    # The Tier 3 acceptance stubs, deleted rather than ported (rust-harness
    # P9.7). Both were #[ignore] + unimplemented!() against things that no
    # longer exist -- a `cuda` feature, llama.cpp, a quantized GGUF -- and
    # their fixture designs were the reason not to port them: perplexity
    # against llama-perplexity on a quantized GGUF compares two different
    # models, and goldens minted from our own first run pin whatever the
    # implementation did that day.
    "cuda_acceptance.rs": (
        "runtime/src/ladder.rs (rungs L1 and L2)",
        "the correctness ladder measures the residual stream and the output "
        "distribution against transformers, on the real checkpoint, with no "
        "cuda feature involved; the stub had waited for a backend that was "
        "never built",
    ),
    "eval_acceptance.rs": (
        "runtime/src/ladder.rs (rungs L3 and L4)",
        "perplexity and greedy decoding are ladder rungs against "
        "transformers' own numbers rather than against llama.cpp on a "
        "quantized GGUF and a golden generated by ourselves; recipes moved to "
        "rust-harness/fixtures/reference/README.md",
    ),
    # The tests/utils/ split. Keyed per file rather than on the directory:
    # tests/utils/ still exists and still holds the scripts/utils/ reporters, so
    # a bare `tests/utils` key would fire on the files that correctly stayed.
    **{
        f"tests/utils/{name}": (
            f"tests/{dest}/{name}",
            "tests/utils/ covers the scripts/utils/ host reporters, as its "
            "README has always said; the common/ and scripts/docs/ suites had "
            "accumulated there against that scope and moved to directories "
            "that mirror what they test",
        )
        for name, dest in (
            ("test_obs_audit.py", "common"),
            ("test_obs_catalog.py", "common"),
            ("test_obs_context.py", "common"),
            ("test_obs_core.py", "common"),
            ("test_obs_dispatch.py", "common"),
            ("test_obs_failure.py", "common"),
            ("test_obs_record_contract.py", "common"),
            ("test_obs_retention.py", "common"),
            ("test_obs_serve.py", "common"),
            ("test_common_output.py", "common"),
            ("test_doc_refs.py", "docs"),
            ("test_retired_names.py", "docs"),
        )
    },
    # The Neuronpedia harness (interp PS1) left this repository on 2026-09-18.
    # Nothing replaced it: the platform was bound to Gemma-2-2B by its SAE loader,
    # its dashboard pipeline and its transcoder table, none of which the tier's
    # Gemma 4 work could reach, and three attempts to build its upstream images
    # at the pinned commit all failed on upstream Dockerfile defects.
    # Each key below names something deleted, so the replacement half says so.
    "make/neuronpedia.mk": (
        "nothing; removed with the Neuronpedia harness",
        "held the ten np-* targets: clone, env, build, up, the three per-service "
        "up targets, down, status and smoke; every one addressed the retired stack",
    ),
    "make np-clone": (
        "nothing; removed with the Neuronpedia harness",
        "checked out the pinned upstream commit under /mnt/ai-data and applied the "
        "vendored patches",
    ),
    "make np-env": (
        "nothing; removed with the Neuronpedia harness",
        "merged the env deltas into the checkout's example env files",
    ),
    "make np-build": (
        "nothing; removed with the Neuronpedia harness",
        "built the webapp trio and the three CUDA images; never completed at the pin",
    ),
    "make np-up": (
        "nothing; removed with the Neuronpedia harness",
        "started the webapp, db-init and postgres",
    ),
    "make np-inference-up": (
        "nothing; removed with the Neuronpedia harness",
        "started the inference pod for one MODEL_SOURCESET preset",
    ),
    "make np-autointerp-up": (
        "nothing; removed with the Neuronpedia harness",
        "started the autointerp pod against local serving",
    ),
    "make np-graph-up": (
        "nothing; removed with the Neuronpedia harness",
        "started the attribution-graph pod",
    ),
    "make np-down": (
        "nothing; removed with the Neuronpedia harness",
        "stopped every platform container",
    ),
    "make np-status": (
        "nothing; removed with the Neuronpedia harness",
        "listed the platform containers",
    ),
    "make np-smoke": (
        "nothing; removed with the Neuronpedia harness",
        "checked loopback bindings, the webapp port, postgres and sm_120 visibility",
    ),
    "docker/interp/neuronpedia-pin.txt": (
        "nothing; removed with the Neuronpedia harness",
        "the pinned upstream SHA; its successor commit upstream deletes every "
        "Dockerfile and compose file, so there was no fixed pin to bump to",
    ),
    "docker/interp/neuronpedia.override.yaml": (
        "nothing; removed with the Neuronpedia harness",
        "the compose override: loopback ports, the 3001 remap, the build args that "
        "moved two CUDA stages to a 24.04 base",
    ),
    "docker/interp/neuronpedia.env-deltas": (
        "nothing; removed with the Neuronpedia harness",
        "the env deltas merged into the checkout, one of which (the OpenRouter base "
        "URL) the replacement investigation found upstream never read",
    ),
    "docker/interp/patches/": (
        "nothing; removed with the Neuronpedia harness",
        "three vendored Dockerfile patches against upstream defects at the pin, "
        "KB-68, KB-76 and KB-77; none was ever confirmed by a completed build",
    ),
    "scripts/interp/np_env.sh": (
        "nothing; removed with the Neuronpedia harness",
        "merged the env deltas and copied the secrets into the checkout",
    ),
    "scripts/interp/np_smoke.sh": (
        "nothing; removed with the Neuronpedia harness",
        "the platform smoke check behind make np-smoke",
    ),
    "scripts/interp/np_autointerp_preflight.sh": (
        "nothing; removed with the Neuronpedia harness",
        "refused the autointerp pod unless vllm-gpu was up and the other GPU "
        "consumers down; scripts/interp/preflight.sh, which the workbench targets "
        "share, stays",
    ),
    "docs/interp/platform.md": (
        "nothing; removed with the Neuronpedia harness",
        "the platform runbook: port map, bring-up, concurrency matrix, pin-bump "
        "procedure. The workbench it was indexed as covering is documented by "
        "docs/interp/writeback.md",
    ),
    "site/docs/interp/guides/neuronpedia.md": (
        "nothing; removed with the Neuronpedia harness",
        "the guide for the Neuronpedia harness",
    ),
    "/mnt/ai-data/interp/neuronpedia": (
        "nothing; removed with the Neuronpedia harness",
        "the checkout and the postgres volume on the data SSD, created by make "
        "interp-dirs and the workbench entrypoint; both mkdir sites went with it. "
        "The operator removes the directory by hand",
    ),
    "NP_SRC": (
        "nothing; removed with the Neuronpedia harness",
        "the checkout path variable read by every np-* target",
    ),
    "NP_GPU": (
        "nothing; removed with the Neuronpedia harness",
        "opted the autointerp pod onto the GPU for its embedding scorer",
    ),
    "MODEL_SOURCESET": (
        "nothing; removed with the Neuronpedia harness",
        "selected the upstream inference preset (model plus SAE set) for the "
        "inference pod",
    ),
    "harness/src/obs.rs": (
        "rust-harness/obs/src/lib.rs",
        "the run log became a workspace member of its own. Its two libc::flock calls are the only unsafe in the workspace, and the seven binaries in runtime -- which carries forbid(unsafe_code) -- need to write the same records, so the writer moved rather than the attribute weakening. The short key matches both the bare and the rust-harness/-prefixed spelling",
    ),
    # Qwen3 left the training tier on 2026-09-18: the lab works on Gemma 4 E2B
    # and E4B and nothing else, so the fallback family and its recipe twins
    # went. Keyed on the bare filename, which the pattern also matches behind a
    # directory prefix, so one key covers both spellings.
    "sft-qlora-qwen3.yaml": (
        "training/recipes/reference/sft-qlora-e2b.yaml",
        "the Qwen3-1.7B QLoRA twin of the Gemma 4 E2B reference recipe",
    ),
    "sft-qlora-qwen3-4b.yaml": (
        "nothing; its Gemma 4 replacement was itself retired on 2026-09-20",
        "the Qwen3-4B QLoRA twin of the Gemma 4 E4B recipe card",
    ),
    # The Phase 1 completeness audit (2026-09-20,
    # docs/training/investigations/phase1_completeness_audit_investigation.md)
    # retired what no rung and no consumer called: the E4B recipe card, the
    # DoRA method, the scorecard over eval-ft's records, and the teacher
    # corpus root named after distillation.
    "training/recipes/reference/sft-qlora-gemma-e4b.yaml": (
        "training/recipes/reference/sft-qlora-e2b.yaml",
        "the E4B card was the Phase 1 scope document's artifact; every organism and every runbook step runs on E2B, no make target named it, and its runbook entry (FT.e4b-recipe) verified nothing FT.calibrate-qlora does not",
    ),
    "use_dora": (
        "nothing; peft.method is lora",
        "DoRA was schema-complete and unexercised: no recipe set it, no test reached the build path with it, no runbook entry named it",
    ),
    "training/eval/scorecard.py": (
        "the per-side records eval-ft writes (holdout_<side>.json), read by interp organism-verify",
        "the scorecard assembled over the records had no reader; the base-versus-organism judgement is organism-verify's locality check",
    ),
    # docs/training/ gained one directory per rung on 2026-09-20 (base/ for what
    # every rung shared, then one per rung); the living pages moved and
    # investigations/ stayed.
    "docs/training/recipe_system.md": (
        "docs/training/base/recipe_system.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/train_step.md": (
        "docs/training/base/train_step.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/tracking_checkpointing.md": (
        "docs/training/base/tracking_checkpointing.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/operational_watchdogs.md": (
        "docs/training/base/operational_watchdogs.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/heterogeneous_compute.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/data_pipeline.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/train_serve_roundtrip.md": (
        "docs/training/base/train_serve_roundtrip.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/gemma-4-training.md": (
        "docs/training/base/gemma-4-training.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under base/",
    ),
    "docs/training/sft_entry_point.md": (
        "docs/training/fine-tuning/sft_entry_point.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under fine-tuning/",
    ),
    "docs/training/teacher_synthetic_data.md": (
        "docs/training/fine-tuning/teacher_synthetic_data.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under fine-tuning/",
    ),
    "docs/training/eval_wrapper.md": (
        "docs/training/fine-tuning/eval_wrapper.md",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under fine-tuning/",
    ),
    "docs/training/tokenizer_training.md": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "docs/training gained one directory per rung on 2026-09-20; the page moved under from-scratch/",
    ),
    "training/datasets/distill": (
        "training/datasets/teacher",
        "the teacher corpus root was named after distillation, which left on 2026-09-18; the corpora are the organism generator's",
    ),
    "distill-qwen3.yaml": (
        "nothing; its Gemma 4 replacement was itself retired with distillation on 2026-09-18",
        "the Qwen3 twin of the single-stage logit distillation reference",
    ),
    "distill-response-qwen3.yaml": (
        "nothing; its Gemma 4 replacement was itself retired with distillation on 2026-09-18",
        "the Qwen3 twin of the stage-1 response distillation card",
    ),
    "distill-logit-qwen3.yaml": (
        "nothing; its Gemma 4 replacement was itself retired with distillation on 2026-09-18",
        "the Qwen3 twin of the stage-2 logit distillation card",
    ),
    "training/tune/distill.py": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the logit-tier KL trainer and the response-tier provenance",
    ),
    "training/data/distill.py": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the teacher top-K logprob cache reader and writer",
    ),
    "distill-e2b.yaml": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the online logit distillation reference recipe",
    ),
    "distill-logit-gemma-e2b.yaml": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the stage-2 logit distillation card",
    ),
    "distill-response-gemma-e2b.yaml": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the stage-1 response distillation card",
    ),
    "train-distill": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the make target and CLI verb that ran a distillation",
    ),
    "distill-cache": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the make target and CLI verb that built the logprob cache",
    ),
    "docs/training/distillation.md": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the living document for the F5 harness",
    ),
    "docs/verification/training/distillation-loop.md": (
        "nothing; distillation left the tree on 2026-09-18 because it produces no artifact with a known change for interp to recover",
        "the DL.0 to DL.5 runbook, retired the day it was written",
    ),
    "training/commands/promote_scorecard.py": (
        "nothing; scorecard promotion left the training tier on 2026-09-19 as a model-quality deliverable outside the SFT, continual-pretraining and from-scratch progression",
        "the F8 promotion verb",
    ),
    "promote-scorecard": (
        "nothing; scorecard promotion left the training tier on 2026-09-19 as a model-quality deliverable outside the SFT, continual-pretraining and from-scratch progression",
        "its make target and CLI verb",
    ),
    "docs/training/scorecards/README.md": (
        "nothing; scorecard promotion left the training tier on 2026-09-19 as a model-quality deliverable outside the SFT, continual-pretraining and from-scratch progression",
        "the committed-scorecard directory's index",
    ),
    "fp8_backend": (
        "nothing; removed 2026-09-19 with the unbuilt fp8 run precision",
        "the precision field reserved for an FP8 path never built; precision.dtype is bf16 only",
    ),
    "training/eval/judge.py": (
        "nothing; the model-as-judge evaluator left eval-ft on 2026-09-19 (it measured preference, outside the training tier's progression)",
        "pairwise judging",
    ),
    "training/eval/generate.py": (
        "nothing; the model-as-judge evaluator left eval-ft on 2026-09-19 (it measured preference, outside the training tier's progression)",
        "the harness generation phase the judge needed",
    ),
    "training/eval/judge_prompts.jsonl": (
        "nothing; the model-as-judge evaluator left eval-ft on 2026-09-19 (it measured preference, outside the training tier's progression)",
        "the judge prompt set",
    ),
    "--judge-gguf": (
        "nothing; the model-as-judge evaluator left eval-ft on 2026-09-19 (it measured preference, outside the training tier's progression)",
        "eval-ft's judge model flag",
    ),
    "--judge-service": (
        "nothing; the model-as-judge evaluator left eval-ft on 2026-09-19 (it measured preference, outside the training tier's progression)",
        "eval-ft's judge service flag",
    ),
    "continual-qwen3.yaml": (
        "nothing; the record left the tree on 2026-12-06 with training from scratch and continual pretraining",
        "the Qwen3 twin of the ZeRO-Offload continual pretraining card",
    ),
    "harvest-calibration-qwen3.yaml": (
        "nothing; activation harvesting left the interp tier on 2026-12-06",
        "the Qwen3 activation-harvest calibration capture",
    ),
    "sae-calibration-qwen3.yaml": (
        "nothing; SAE training left the interp tier on 2026-12-06",
        "the SAE-training calibration recipe over the Qwen3 capture",
    ),
    # The inventory generator grew from one kind (test directories) to four on
    # 2026-09-20 and dropped "test" from its name; the marker pair moved from
    # `test-inventory` to `inventory:<kind>` in the same change.
    "scripts/docs/gen_test_inventory.py": (
        "scripts/docs/gen_inventory.py",
        "the generator renders modules, directories and pages as well as tests since 2026-09-20",
    ),
    "scripts/docs/check_test_inventory.py": (
        "scripts/docs/check_inventory.py",
        "the gate covers every README carrying an inventory marker since 2026-09-20",
    ),
    "tests/docs/test_gen_test_inventory.py": (
        "tests/docs/test_gen_inventory.py",
        "renamed with the generator on 2026-09-20",
    ),
    # The coding agent left the rust harness on 2026-12-06: the tool loop, its
    # permission rules, subagents and grammar-constrained decoding. Positional
    # text is one prompt through the chat template.
    "harness/src/agent.rs": (
        "rust-harness/harness/src/chat.rs (run_prompt)",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/src/tools.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/src/permissions.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/src/subagents.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/src/stream.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/src/util.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "runtime/src/grammar.rs": (
        "nothing",
        "grammar-constrained decoding left the runtime with the tool loop on 2026-12-06",
    ),
    "agent_e2e.rs": (
        "rust-harness/harness/tests/generator_e2e.rs",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "harness/tests/subagents.rs": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "runtime/tests/grammar.rs": (
        "nothing",
        "the tests left with runtime/src/grammar.rs on 2026-12-06",
    ),
    "runtime/tests/fork.rs": (
        "rust-harness/runtime/tests/long_context.rs",
        "Session::fork left with subagents on 2026-12-06; the backend fork is still tested",
    ),
    "test_permissions.py": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "first-agent-session.md": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "guides/agent-session.md": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "permissions-yaml.md": (
        "nothing",
        "the coding agent loop left the rust harness on 2026-12-06; it answers one prompt, chats or serves",
    ),
    "docker/llama-cpu": (
        "docker/vllm-gpu/README.md",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "docker/llama-gpu": (
        "docker/vllm-gpu/README.md",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "Dockerfile.cpu": (
        "docker/vllm-gpu/README.md",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "Dockerfile.llama-gpu": (
        "docker/vllm-gpu/README.md",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "entrypoint.cpu.sh": (
        "docker/vllm-gpu/README.md",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "llama-cpp.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "llama-cpp-parameters.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "inference-engines.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "LLAMA_CPU_MODEL": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "LLAMA_GPU_MODEL": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "LLAMA_ZEN5_MODEL": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "CPP_STYLE.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "gpu-up": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "cpu-up": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "logs-gpu": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "logs-cpu": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "shell-gpu": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "shell-cpu": (
        "vllm-up, logs-vllm, shell-vllm",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "quant_from_name": (
        "nothing",
        "the GGUF filename parser left common/serving.py on 2026-12-06 with the llama.cpp services, the only ones that served a GGUF",
    ),
    "ui-up": (
        "nothing",
        "the chat UI left the tree on 2026-12-06 with the llama.cpp service it fronted",
    ),
    "logs-ui": (
        "nothing",
        "the chat UI left the tree on 2026-12-06 with the llama.cpp service it fronted",
    ),
    "make demo": (
        "nothing",
        "the chat UI left the tree on 2026-12-06 with the llama.cpp service it fronted",
    ),
    "make dev": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services; vllm-gpu is the one inference service, serving the teacher and the judge, and the rust harness serves the model under study",
    ),
    "make/quickstart.mk": (
        "nothing",
        "the chat UI left the tree on 2026-12-06 with the llama.cpp service it fronted",
    ),
    "quickstart.mk": (
        "nothing",
        "the chat UI left the tree on 2026-12-06 with the llama.cpp service it fronted",
    ),
    "scripts/benchmark": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "scripts/setup": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "scripts/update": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "scripts/utils": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "tests/setup": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "tests/utils": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "benchmark_cpu.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "benchmark_gpu.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "test_perplexity.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "server-bench.py": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "update_python.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make update": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "dependency_check.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "storage_check.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "find_pythons.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "check_py_deps_install.py": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "setup_data_ssd.sh": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/bios": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/hardware": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/optimizations": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/verification/hardware": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "workstation-setup.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "backup_and_recovery.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "hardware-stress.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "hardware-build.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "bios-configuration.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "system-optimizations.md": (
        "nothing",
        "the workstation provisioning, update and benchmark scripts left the tree on 2026-12-06; the repository holds the three tiers and what they need, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/inference": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/os": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "storage-configuration.md": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "uv-dependencies.md": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "setup_python.md": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "pytorch_cuda_update_guide.md": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "vllm-parameters.md": (
        "nothing",
        "the engine and workstation pages left the tree on 2026-12-06; docs/ covers the three tiers, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_llama_cpu_overview.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services",
    ),
    "docker_llama_gpu_overview.md": (
        "nothing",
        "llama.cpp left the tree on 2026-12-06 with its two services",
    ),
    "docs/sandbox/README.md": (
        "docker/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "scripts/agents": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "tests/agents": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker/agents": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker-compose.agents.yaml": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "Dockerfile.agents": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "agents.mk": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    ".opencode": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "opencode.json": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "guard.sh": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "runpod-idle-check.sh": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "tooling-parity.md": (
        "docs/agents/README.md",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/agents/roles.md": (
        "docs/agents/README.md",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docs/agents/workflows.md": (
        "docs/agents/README.md",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-run": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-sandbox": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-export": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-preflight": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-role-tests": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-parity": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-sync": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make command-sync": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-usage": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-versions": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make agent-skeptic-test": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make worktree-": (
        "make install",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "AGENTS_COMPOSE": (
        "nothing",
        "the agent tooling left the tree on 2026-12-06: the contained sandbox, its image and proxy, the OpenCode mirror, the tool-call hooks and the worktree targets; AGENTS.md states what a session off the workstation cannot do, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "make interp-up": (
        "make interp-shell",
        "the JupyterLab workbench left the tree on 2026-12-06: every interp verb runs as one command in a fresh container, and make interp-shell opens a shell in the same image",
    ),
    "make interp-down": (
        "nothing",
        "the JupyterLab workbench left the tree on 2026-12-06: every interp verb runs as one command in a fresh container, and make interp-shell opens a shell in the same image",
    ),
    "interp/notebooks": (
        "nothing",
        "the JupyterLab workbench left the tree on 2026-12-06: every interp verb runs as one command in a fresh container, and make interp-shell opens a shell in the same image",
    ),
    "JUPYTER_TOKEN": (
        "nothing",
        "the JupyterLab workbench left the tree on 2026-12-06: every interp verb runs as one command in a fresh container, and make interp-shell opens a shell in the same image",
    ),
    "gguf_header_transcript.sh": (
        "nothing",
        "the GGUF transcript tooling left the tree on 2026-12-06: no tier reads GGUF, docs/models/gemma4-gguf.txt stays as a fixed recording, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "test_gguf_header_transcript.py": (
        "nothing",
        "the GGUF transcript tooling left the tree on 2026-12-06: no tier reads GGUF, docs/models/gemma4-gguf.txt stays as a fixed recording, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "gguf_reference_reader.py": (
        "nothing",
        "the GGUF transcript tooling left the tree on 2026-12-06: no tier reads GGUF, docs/models/gemma4-gguf.txt stays as a fixed recording, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "tiny-exporter-written.gguf": (
        "nothing",
        "the GGUF transcript tooling left the tree on 2026-12-06: no tier reads GGUF, docs/models/gemma4-gguf.txt stays as a fixed recording, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "test_recipes_tracking_branches.py": (
        "tests/training/test_recipes_branches.py",
        "the tracker sink constructors it also covered left with the "
        "tensorboard, wandb and mlflow sinks",
    ),
    "test_image_writable_state.py": (
        "nothing",
        "it pinned the wandb directories in two Dockerfiles, and wandb left "
        "the dependency set",
    ),
    # The GPU run lock left on 2026-12-07. One operator uses the card and knows
    # what is running on it, so the file under /mnt/ai-data only added a stale
    # lock to clear after a crash. One GPU consumer at a time stays a rule in
    # AGENTS.md; nothing enforces it.
    "training/runtime/lock.py": (
        "nothing",
        "the GPU run lock was removed; the one-GPU-consumer rule is the operator's to keep",
    ),
    "tests/training/test_lock.py": (
        "nothing",
        "the GPU run lock and its tests were removed",
    ),
    "TRAIN_LOCK_PATH": (
        "nothing",
        "the GPU run lock was removed, and with it the variable that moved its file",
    ),
    "ensure_training_idle": (
        "nothing",
        "the GPU run lock was removed, so no command checks for a running training job",
    ),
    # The lm-evaluation-harness evaluator left on 2026-12-07. No verdict read
    # its task scores: the organism recipes gate on held-out loss alone, and at
    # the 20 items a side it ran, one item was the whole tolerance (KB-107).
    # The verb, its flags, its task file and its test are not listed: the
    # fine-tuning runbook's pasted output and the archived ledger rows spell them.
    "training/eval/lmeval.py": (
        "nothing; eval-ft computes held-out loss only",
        "the lm-eval benchmarks were removed: no verdict read their scores",
    ),
    "thinking_default": (
        "nothing; thinking_markers stays",
        "only the lm-eval record read it, to note the mode a benchmark ran in",
    ),
    # The probe monitor and the scorecard's perplexity hook left on 2026-12-10.
    # The monitor aggregated the harness's request log into a report nobody
    # read; the hook ran a command the repository never shipped. The make
    # target's name is not listed: entry ids and ledger rows spell it.
    "interp/probes/monitor.py": (
        "nothing",
        "the probe monitor was removed; the harness still writes its request log",
    ),
    "interp/commands/probe_monitor.py": (
        "nothing",
        "the probe monitor was removed with its verb",
    ),
    "tests/interp/test_monitor.py": (
        "nothing",
        "the probe monitor was removed",
    ),
    "--perplexity-cmd": (
        "nothing",
        "the scorecard's perplexity hook was removed: no command was ever shipped for it",
    ),
    "run_perplexity": (
        "nothing",
        "the scorecard's perplexity hook was removed",
    ),
    # Organism corpus generation moved to the training tier on 2026-12-10: it
    # draws ground truth through the teacher and writes a training corpus,
    # and interp reached into training's serving, recipe and teacher modules
    # to do it. The old verb spelling is not listed: the fine-tuning
    # runbook's pasted output spells it.
    "interp/organisms/generate.py": (
        "training/data/organism.py",
        "organism corpus generation moved to the training tier",
    ),
    # The fit check's own model builder and optimizer picker left on
    # 2026-12-11: python -m training step now calls the trainer's builder and
    # the Trainer's optimizer resolver (training/tune/sft.py). The setting
    # below was read by the fit check alone; the trainer never compiled.
    "memory.compile": (
        "nothing",
        "only the fit check read it, and the fit check now builds what the trainer builds",
    ),
    "agent-sandbox.md": (
        "nothing",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "security-architecture.md": (
        "nothing",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_compose_overview.md": (
        "docker/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_vllm_gpu_overview.md": (
        "docker/vllm-gpu/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_training_overview.md": (
        "docker/training/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_interp_overview.md": (
        "docker/interp/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_rust_harness_overview.md": (
        "docker/rust-harness/README.md",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "docker_agents_overview.md": (
        "nothing",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "NSYS_PROFILE": (
        "nothing",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "NSYS_OUTPUT": (
        "nothing",
        "the container and sandbox description pages left the tree on 2026-12-06; the compose files and Dockerfiles are the source of truth, each docker/ directory has a README, and the pre-cleanup tree is preserved in the ai-inference repository",
    ),
    "site/README.md": (
        "docs/README.md",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site/docs/": (
        "docs/",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site/sidebars.js": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "make/site.mk": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site-gen": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site-build": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site-check": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site-serve": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "site-install": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "gen_site_reference.py": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "check_site_reference.py": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "gen_site_interp_reference.py": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
    "check_site_interp_reference.py": (
        "nothing",
        "the documentation site left the tree on 2026-12-06; docs/ and the READMEs are the documentation, --help is the flag reference and schemas/ holds the artifact formats",
    ),
}

# Runbook entry ids became slugs on 2026-09-19 (docs/verification/protocol.md,
# "Entry identifiers"): a number handed out in writing order read as an
# execution order it was not, once sections were reordered by dependency. The
# id is a name and the Table of Contents is the order; each old number maps to
# the slug its entry took. Ids retired before that day (FT.15, I.2, I.6b) had
# no live entry and so no slug, and stay as they are in the ledger.
SLUGGED_ENTRY_IDS: dict[str, str] = {
    "FT.0": "FT.preconditions",
    "FT.1": "FT.calibrate-qlora",
    "FT.2": "FT.smoke-dataset",
    "FT.3": "FT.train-resume",
    "FT.4": "FT.export-merged",
    "FT.5": "FT.heldout-eval",
    "FT.6": "FT.eval-ft",
    "FT.7": "FT.organisms",
    "FT.8": "FT.capture",
    "FT.9": "FT.probe",
    "FT.10": "FT.steering",
    "FT.11": "FT.hardware-test",
    "FT.12": "FT.image-smoke",
    "FT.13": "FT.recipe-gates",
    "FT.14": "FT.memfit",
    "FT.16": "FT.e4b-recipe",
    "I.1": "I.workbench-smoke",
    "I.3": "I.control-vector",
    "I.4": "I.steered-scorecard",
    "I.5": "I.probe-loop",
    "I.6": "I.served-request-log",
    "I.7": "I.probe-monitor",
    "I.8": "I.organisms",
    "I.9": "I.harvest",
    "I.9b": "I.harvest-crash-recovery",
    "I.9c": "I.false-fact-capture",
    "I.9d": "I.gemma2-calibration-capture",
    "I.10": "I.capture-gc",
    "I.11": "I.sae-train-eval",
    "I.12": "I.saebench-env",
    "I.13": "I.workbench-build",
    "I.14": "I.run-browser",
    "I.15": "I.probe-export-contract",
    "I.16": "I.traced-dispatch",
    "I.17": "I.sae-row-steering",
    "I.18": "I.harvest-disk-floor",
    "I.19": "I.gpu-preflight",
    "I.20": "I.steer-up-down",
    "I.21": "I.sae-manifest-mismatch",
    "I.22": "I.probe-unchecked-load",
    "I.23": "I.hook-layer-gate",
    "I.24": "I.storage-tree",
    "I.25": "I.activation-magnitude",
}
RETIRED.update(
    {
        old: (
            new,
            "runbook entry ids became slugs on 2026-09-19; the id is a name, the Table of Contents is the order",
        )
        for old, new in SLUGGED_ENTRY_IDS.items()
    }
)

# Directories holding no text of ours.
PRUNE_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "target",
    "__pycache__",
    ".ruff_cache",
    # pytest's tmp_path base when the default temp dir is noexec (the agent
    # sandbox; see tests/conftest.py). Generated fixtures, not our text.
    ".pytest-tmp",
}

# Extensions worth reading. Anything textual that can name a file.
SCAN_SUFFIXES = {
    ".md",
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
    ".mk",
    ".rs",
    ".json",
    ".cfg",
    ".ini",
    ".example",
    ".txt",
}

# Extensionless or oddly-named files that still carry commands.
SCAN_NAMES = {"Makefile", "Dockerfile"}
SCAN_NAME_PREFIXES = ("Dockerfile.",)

# Frozen by policy: investigation write-ups record the tree as it was on the day
# they were written, so naming the old file is accurate history.
# Same exemption set as check_doc_refs.py, for the same reason -- including the
# empty EXEMPT_PREFIXES, where that script records why docs/verification/ stopped
# being exempt on 2026-08-08. This gate has no false positives by construction,
# so narrowing it was the lower-risk half of that change.
EXEMPT_PARTS = ("investigations", "vendor", "archive")
# Agent memory records carry a `verified:` date and a `stale_when:` condition:
# they state what was true when written, and a record whose condition has fired
# is closed rather than rewritten. Renaming the symbols inside one would make it
# claim to have observed something it did not.
EXEMPT_PREFIXES: tuple[str, ...] = (".claude/agent-memory/",)
EXEMPT_SUFFIXES = ("_investigation.md",)

# Exempt by name, each for a stated reason.
EXEMPT_FILES = {
    # This file: it defines the table, so it necessarily spells every retired name.
    "scripts/docs/check_retired_names.py",
    # The unit tests, which assert on the table and so quote its keys.
    "tests/docs/test_retired_names.py",
    # The make-target gate: its allowlist names retired targets that frozen
    # records still print, and a retired name is exactly what an entry is.
    "scripts/docs/check_make_targets.py",
    # The sibling gate. Its KNOWN_ABSENT table is a curated list of references
    # that name something absent on purpose, so a deleted file's name is
    # exactly what an entry is made of -- the same argument this file makes
    # for itself one line above. Narrow in practice: the table is a few dozen
    # audited pairs, each carrying its own reason.
    "scripts/docs/check_doc_refs.py",
}


def is_exempt(rel_path: str) -> bool:
    """Whether a file is outside this gate's scope."""
    parts = Path(rel_path).parts
    return (
        any(p in EXEMPT_PARTS for p in parts)
        or rel_path.startswith(EXEMPT_PREFIXES)
        or rel_path.endswith(EXEMPT_SUFFIXES)
        or rel_path in EXEMPT_FILES
    )


def wants_scan(name: str) -> bool:
    """Whether a filename looks like text that could name a file."""
    return (
        Path(name).suffix in SCAN_SUFFIXES
        or name in SCAN_NAMES
        or name.startswith(SCAN_NAME_PREFIXES)
    )


def iter_files(root: Path) -> list[Path]:
    """Every in-scope text file under root."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in PRUNE_DIRS]
        for name in filenames:
            if not wants_scan(name):
                continue
            path = Path(dirpath) / name
            if not is_exempt(str(path.relative_to(root))):
                found.append(path)
    return sorted(found)


def pattern_for(old: str) -> re.Pattern[str]:
    """Match `old` as a whole name rather than as a fragment of a longer one.

    The trailing guard deliberately permits a following `.` so a sentence ending
    in the name still matches; the cost is that a hypothetical `<old>.bak` would
    also match, which is the rarer and more tolerable error. The leading guard
    refuses a preceding `/`, so a file moved under a directory
    (hugepages/README.md to docker/llama-cpu/hugepages/README.md) is not
    flagged at its new path; the cost is that a `./<old>` spelling is missed.
    """
    return re.compile(rf"(?<![\w./-]){re.escape(old)}(?![\w-])")


def find_retired(
    text: str, patterns: dict[str, re.Pattern[str]]
) -> list[tuple[int, str]]:
    """Every (line number, retired name) occurrence in text."""
    hits = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for old, pattern in patterns.items():
            if pattern.search(line):
                hits.append((lineno, old))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=REPO_ROOT, help="repository root to scan"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = Printer()

    if not RETIRED:
        out.ok("retired-names: no names are currently retired")
        return 0

    files = iter_files(root)
    # The shellcheck step's empty-set guard, for the same reason: a gate that
    # silently checked nothing is indistinguishable from one that passed.
    if not files:
        out.error(f"retired-names: enumerated zero files under {root}")
        out.line("  The gate would pass without checking anything.")
        return 1

    patterns = {old: pattern_for(old) for old in RETIRED}
    hits: list[tuple[Path, int, str]] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # Not text after all; nothing to check.
            continue
        for lineno, old in find_retired(text, patterns):
            hits.append((path, lineno, old))

    out.info(f"retired-names: {len(files)} files, {len(RETIRED)} retired names")
    if not hits:
        out.ok("retired-names: no retired name is still in use")
        return 0

    out.error(f"retired-names: {len(hits)} references use a retired name")
    for path, lineno, old in hits:
        replacement, _ = RETIRED[old]
        out.line(f"  {path.relative_to(root)}:{lineno}: {old} -> {replacement}")
    for old, (replacement, reason) in RETIRED.items():
        out.line(f"  {old} was replaced by {replacement}: {reason}")
    out.line("  Solution: use the replacement name.")
    out.line("  A frozen dated record may instead belong under an exemption.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
