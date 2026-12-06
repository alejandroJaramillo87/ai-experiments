---
name: training-runs
description: How to launch, resume, export, and serve supervised fine-tuning runs on this stack — validating and preflighting a recipe, stepping it on the GPU, checkpoint layout, and the train-and-serve round trip. Use before preparing any training or fine-tune command.
---
# Training runs

Reference for launching and managing supervised fine-tuning runs and folding the result back
into inference.

> Scope: the training tier fine-tunes a Gemma 4 base on TRL, exports the merged HF
> checkpoint, and evaluates it against its base. `training/` carries the CLI, recipes,
> runtime, data, models, tune, export and eval modules, with tests under `tests/training/`.
> The reference recipe is `training/recipes/reference/sft-qlora-e2b.yaml`; organism recipes
> are in `training/recipes/organisms/`. Every command below exists in `make/training.mk` or
> `make/harness.mk`; `make help` is the authoritative target list.

> Sandboxed execution: agents cannot reach the host, the GPU, or `/mnt/ai-data`. Every
> launch, resume, export and serve command here is executed by the human on the
> workstation; the agent prepares the command and works from human-reported output. Recipe
> validation and the parameter count are pure Python, but `make train-validate` runs them in
> the training container, so the make target is host-side too.

## Launch and resume

Run these in order. Each is host-side, and every step that touches the GPU is one GPU
consumer: inference must be down, and the run lock refuses a second training job.

1. Launch from a pinned base model and a versioned recipe; `model.hf` is required and its
   revision is pinned, so a run never trains a floating weight set.
2. Validate the recipe before burning GPU time:
   `make train-validate CONFIG=<recipe> ARGS="optimizer.lr=1e-4"`.
3. Prove the assets are local: `make train-preflight CONFIG=<recipe>`. It checks the base
   model, the prepared SFT dataset and the recipe's `tokenizer.path`, and reports every
   missing asset at once. Stage a missing base with `make train-download MODEL=<hub id>
   REVISION=<sha>` and a dataset with `make prepare-sft ARGS="..."`.
4. Step the recipe to see what it holds on the card:
   `make train-step CONFIG=<recipe> ARGS="--out record.json"` (see below).
5. Fine-tune: `make train-sft CONFIG=<recipe>`.
6. Resume rather than restart:
   `make train-sft CONFIG=<recipe> ARGS="checkpoint.resume=latest"`. `latest` resolves to
   the newest complete checkpoint, emergency checkpoints from a watchdog abort included, so
   the resume target is unambiguous without tracking a step number.

Teacher corpora for the organisms come from `make generate-teacher`, a host tool against
the serving stack.

## Checkpoint layout

Checkpoints live under the training volume, **not** the models volume: the models tree
holds serving weights, and `/mnt/ai-data/models/trained/` is only the export destination.

```text
/mnt/ai-data/training/runs/<run.name>/     default root, from ${run.output_root}
  <timestamp>/                             one per invocation: config.yaml snapshot,
                                           metrics.jsonl, tensorboard/, mlruns/
  checkpoints/                             shared across invocations
    checkpoint-<step>/                     TRL checkpoint plus meta.json
    checkpoint-<step>-emergency/           written on a watchdog abort, retention-exempt
    latest -> checkpoint-<step>
```

The per-invocation timestamp directory keeps the config snapshot beside the run, so a
checkpoint is reproducible without consulting the recipe file's current state. A directory
without `meta.json` is an interrupted save, and resume, retention and export all ignore it.
Details: `docs/training/base/tracking_checkpointing.md`.

## Stepping a recipe on the GPU

`python -m training step` (`training/commands/train_step.py`) builds a recipe's real
model, runs a few optimizer steps through the trainer's chunked head loss, and prints what
the card held. Nothing in the tree prices VRAM; the step is the answer to "does this recipe
fit".

- Host-side, one GPU consumer at a time: `make train-step CONFIG=... ARGS="--out record.json"`.
- Prints the parameter count check (the built model against
  `training/models/architecture.py`; a drift is a `[WARN]` naming the module), then
  `Resident after build`, `Peak allocated`, `Peak reserved`, `NVML peak` and the tokens per
  micro-batch. An OOM prints those figures with `data.micro_batch` or `data.seq_len` as the
  remedy. `train-sft` prints no fit line: step the recipe first.
- Details: `docs/training/base/train_step.md`.

## Train-and-serve round trip

`training/export/` merges a checkpoint's adapter into its base (or copies a full model) and
writes the HF checkpoint directory the rust harness serves and interp captures from. No
GGUF is produced. All commands are host-side.

1. Export (image: `make export-build` once):
   `make export-hf CHECKPOINT=/mnt/ai-data/training/runs/<run>/checkpoints/checkpoint-<step>
   ARGS="--name <name>"`. TRL checkpoints carry their tokenizer files; pass
   `--tokenizer <dir>` only for a checkpoint that has none. Output:
   `/mnt/ai-data/models/trained/<name>/hf/` (config.json, one model.safetensors,
   generation_config.json, tokenizer files) plus
   `/mnt/ai-data/models/trained/<name>/manifest.json` with `model_hash`, the sha256 of the
   written weights. An existing `hf/` is refused without `--force`.
2. Check it loads: `make harness-run ARGS="--model /app/models/trained/<name>/hf
   --text-only --status --deep"`.
3. Serve: `make harness-serve HARNESS_MODEL=/app/models/trained/<name>/hf`, on
   `127.0.0.1:8005`; `make harness-serve-down` afterwards.
4. Evaluate against the base:
   `make eval-ft ARGS="--base <hf dir> --tuned /mnt/ai-data/models/trained/<name>/hf --dataset <prepared SFT dataset>"`
   writes the held-out and lm-eval records for each side.
5. Comparative claims (base against tuned) identify each side by `model_hash`; `eval-ft`
   prints it beside each record. Benchmark numbers still go through the `benchmarking` skill.

Details: `docs/training/base/train_serve_roundtrip.md`.
