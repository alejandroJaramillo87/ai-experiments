# Fine-tuning evaluation driver

Computes the held-out loss of a baseline and of a fine-tuned checkpoint with one command,
and writes one record per side (Phase 1 F7). Those two records are the output: the interp
tier's `organism-verify` reads them for its locality check, the evidence that an
organism's implant moved the target behaviour and nothing else. Design record:
[the F7 investigation](../investigations/f7_eval_wrapper_investigation.md). Three pieces that
record describes are gone: the model-as-judge evaluator (removed 2026-09-19; it measured
preference, which no organism check reads, and it was the
only reason the tool drove the serving stack), the scorecard assembled over the
records (removed 2026-09-20; nothing read it, where `organism-verify` reads the records),
and the lm-evaluation-harness evaluator (removed 2026-12-07; no verdict read its four
task scores, and at the 20 items a side it ran, one item was the whole locality
tolerance).

## Table of Contents

<!-- toc:start -->

1. [Usage](#usage)
2. [Evaluator](#evaluator)
3. [Identity](#identity)
4. [Records](#records)

<!-- toc:end -->

## Usage

Host-run; the evaluator runs in the training container with inference down:

```bash
make eval-ft ARGS="\
    --base /mnt/ai-data/models/hf/gemma-4-E2B \
    --tuned /mnt/ai-data/models/trained/<name>/hf \
    --dataset /mnt/ai-data/training/datasets/sft/<name>"
```

Both compared sides are checkpoint directories under
`/mnt/ai-data/models/`, the base as `train-download` staged it and the fine-tune as
`make export-hf` wrote it; the tool passes them to the container in its own spelling
of the models tree. Either side may also be a hub id or an adapter checkpoint, which
carries no `model_hash`. A null test passes the same directory on both sides; expect
the two records to agree within noise before trusting any real result.

The in-container phase is `python -m training eval-holdout`, one model each; the driver
runs it twice, inference down, and resumes from the records already written when
re-invoked with the same `--out-dir`.

## Evaluator

The held-out loss runs in the training container with inference down. It measures the
token-weighted cross-entropy loss and perplexity on the F1 held-out split, at matched
precision (`--load-4bit` for QLoRA runs).

## Identity

Each compared side is identified by `model_hash`, the sha256 of its `model.safetensors`:
read from the export manifest beside an exported `hf/` directory, computed from the
weights for a downloaded base. It is the same value the harness compares a probe or
control vector against under `--deep`, and `interp/probes/capture.py` derives at capture
time, so an evaluation, a capture and a served run can be matched to the exact weights.
The driver prints each side's hash and its source (`(manifest)` or `(computed)`)
before the phases run. The export records its directory in the
container spelling and the driver asks with the host's; the reader accepts either
spelling of the models tree as one directory (KB-96).

## Records

The run directory (default `/mnt/ai-data/training/eval/<name>_<UTC>`) receives
`holdout_base.json` and `holdout_tuned.json`.
The two records must compare: a side resumed from an earlier run with
another precision, dataset or example count is refused, not
footnoted. `make organism-verify` takes the base record as `BASE_METRICS` and the
organism's as `SUBJECT_METRICS`.

No thinking-control tokens are injected on either side; the evaluated model runs at
its family default (off for Gemma 4, whose thinking is opt-in).
