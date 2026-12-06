# Tracking and resumable checkpointing

Phase 0 D6: the checkpoint layout, retention and resume of a supervised fine-tune, and the
metric tracker every training run logs through. One recipe YAML fully drives a run; every
run is observable and resumable. Design record:
[the D6 investigation](../investigations/d6_tracking_checkpointing_investigation.md).

## Table of Contents

<!-- toc:start -->

1. [Running a training job](#running-a-training-job)
2. [Directory layout](#directory-layout)
3. [Checkpoint contents](#checkpoint-contents)
4. [Completeness](#completeness)
5. [Retention](#retention)
6. [Resume](#resume)
7. [Tracking](#tracking)
8. [Secrets](#secrets)
9. [Module map](#module-map)

<!-- toc:end -->

## Running a training job

Host-side, in the training container:

```bash
make train-sft CONFIG=training/recipes/reference/sft-qlora-e2b.yaml
make train-sft CONFIG=training/recipes/reference/sft-qlora-e2b.yaml ARGS="checkpoint.resume=latest"
```

The `train-sft` verb loads and validates the recipe (D5), then runs
`training/tune/sft.py`: TRL's `SFTTrainer` over the prepared dataset, with the recipe's
optimizer (`adamw`, `adamw8bit` or `paged_adamw8bit`), its schedule (`cosine`, or `wsd`
as the transformers `warmup_stable_decay` scheduler) with warmup, gradient accumulation,
and a checkpoint every `checkpoint.interval_steps`. The trainer is documented in
[../fine-tuning/sft_entry_point.md](../fine-tuning/sft_entry_point.md); this page covers
what it writes.

## Directory layout

```
${run.output_root}/${run.name}/          default root /mnt/ai-data/training/runs
  <timestamp>/                           one per invocation: config.yaml snapshot,
                                         metrics.jsonl, tensorboard/, wandb/, mlruns/
  checkpoints/                           shared across invocations
    checkpoint-100/
    checkpoint-200/
    checkpoint-250-emergency/            written only on a watchdog abort
    latest -> checkpoint-200
```

Checkpoints live under the run name, not the timestamped invocation directory, so
`checkpoint.resume=latest` finds them across restarts.

## Checkpoint contents

transformers owns each `checkpoint-<step>/` directory: the model weights (the adapter
alone under PEFT), the optimizer and scheduler state, the RNG state, and
`trainer_state.json`, which it writes last. After each save, a callback in
`training/tune/sft_callbacks.py` adds `meta.json`, the part the export reads:

| Field | Contents |
|-------|----------|
| `step` | the global step of the save |
| `checkpoint_format` | `trl` |
| `adapter_only` | true when the directory holds a PEFT adapter to merge into `base_model` |
| `base_model`, `base_revision`, `base_config_sha256` | the base identity resolved at load, so the export preflight detects base drift |
| `backend` | the `sft.backend` value |
| `recipe_hash` | `snapshot_hash()` of the resolved recipe, `checkpoint.resume` nulled |
| `git_sha`, `library_versions` | provenance: torch, transformers, trl, peft |
| `wall_clock` | the save time |
| `attention_implementation` | the attention path the saved model ran on |
| `emergency` | present and true only on a watchdog-abort checkpoint |

## Completeness

transformers' checkpoint writes are not atomic, so the callback stamps `meta.json` only
when `trainer_state.json` is present, and writes it to a temporary file before an
`os.rename`. A directory without `meta.json` is a partial save: resume, retention and the
export all ignore it. The `latest` symlink is updated the same way (temporary symlink,
then rename).

## Retention

Applied immediately after each stamped save: keep the last `checkpoint.retain_last`
checkpoints plus every step divisible by `checkpoint.retain_every`, and delete the rest.
Emergency checkpoints and unstamped directories are never deleted. The D10 disk-free
watchdog ([operational_watchdogs.md](operational_watchdogs.md)) is the backstop.

## Resume

`checkpoint.resume=latest` resumes from the newest complete checkpoint, an emergency one
included; on a step tie the plain checkpoint wins, because it carries the full optimizer
state. `checkpoint.resume=<path>` resumes from a specific directory. transformers restores
the optimizer, scheduler and RNG state and continues to `schedule.total_steps`.

The resume bar is a stated tolerance, not bit-exactness (resolved F3 decision 2): held-out
loss at matching eval steps agrees within tolerance and the training-loss curve shows no
step discontinuity. `tests/hardware/test_train_resume.py` runs a straight, an interrupted
and a resumed fine-tune and holds the logged train losses to that tolerance.

## Tracking

`training/runtime/tracking.py` fans one `log(dict, step)` to the sinks enabled in the
recipe's `tracking` block: `metrics.jsonl` (default on), tensorboard (default on), wandb,
and mlflow. The SFT callback logs `train/loss`, `train/grad_norm`, `train/lr`,
`train/tokens_per_s`, `eval/holdout_loss` at `sft.eval_steps` intervals, and the
trainable-parameter count and percentage once at the first log. The D10 watchdog's sampler
logs hardware telemetry and `watchdog/<signal>` alerts through the same tracker.

`metrics.jsonl` starts with a header record carrying the run id, the command, and the
trainer's header (`tier`, `model_id`, `recipe_hash`, and the schedule); it is the durable
record the observability tier reads
([../../observability/README.md](../../observability/README.md)).

Offline-first: wandb runs with `WANDB_MODE=offline` unless the environment sets
otherwise; sync later with `wandb sync <run.dir>`. mlflow logs to a local
`mlruns/` file store under the run directory unless `MLFLOW_TRACKING_URI` is set.
A sink that fails to initialize or log is disabled with a stderr warning instead of
killing the run.

## Secrets

Tokens come from an untracked `.env.training` passed via compose `env_file`
(optional); the template is `env.training.example`. Nothing is baked into the
image.

```bash
cp env.training.example .env.training
```

## Module map

| Path | Purpose |
|------|---------|
| `training/tune/sft.py` | The SFT trainer, run directory, resume resolution and emergency checkpoint |
| `training/tune/sft_callbacks.py` | `meta.json` stamping, retention, the `latest` symlink, tracker and watchdog bridges |
| `training/runtime/tracking.py` | Metric sink fan-out |
| `training/recipes/loader.py` | Run directory creation, the `config.yaml` snapshot and `snapshot_hash()` |
| `tests/training/test_tracking.py` | Tracker sink unit tests |
| `tests/training/test_sft_entry.py` | Checkpoint stamping, retention and resume-resolution unit tests |
