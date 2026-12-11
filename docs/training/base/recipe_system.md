# Recipe system

Phase 0 D5: one YAML file fully specifies a run, and the same file is read by every consumer
of it. The schema is a set of dataclasses in `/training/recipes/schema.py`; a recipe file
merges against them in struct mode, so an unknown key or a mistyped value fails at load
rather than mid-run. Design record:
[d5_recipe_system_investigation.md](../investigations/d5_recipe_system_investigation.md).

## Table of Contents

<!-- toc:start -->

1. [Schema](#schema)
2. [Loading and overrides](#loading-and-overrides)
3. [Validation](#validation)
4. [Run directory and snapshot](#run-directory-and-snapshot)
5. [Reference recipes](#reference-recipes)
6. [Consumers in other tiers](#consumers-in-other-tiers)
7. [Validate compared with preflight](#validate-compared-with-preflight)
8. [Testing](#testing)

<!-- toc:end -->

## Schema

`Recipe` is the top-level dataclass. Its groups, in the order they appear in
`/training/recipes/schema.py`:

| Group | Owns | Consumer |
|-------|------|----------|
| `run` | name, seed, output root | every entry point |
| `model` | `hf` (id, revision), the base model the run fine-tunes; required | SFT, step |
| `data` | sequence length, micro-batch, gradient accumulation, workers, `pin_memory` | SFT, step |
| `optimizer` | name (`adamw`, `adamw8bit`, `paged_adamw8bit`), lr, betas, eps, weight decay | SFT, step |
| `schedule` | type (`cosine`, or `wsd`, the transformers `warmup_stable_decay` scheduler at its defaults), warmup, total steps | SFT |
| `memory` | gradient checkpointing, `head_chunk_tokens` (positions per chunk of the head loss, KB-87) | SFT trainer, step |
| `peft` | LoRA settings, NF4 base quantization | SFT, step |
| `sft` | dataset, packing, evaluation cadence | SFT |
| `organism` | model-organism block, read by `interp/organisms/` and ignored by the trainer; its `corpus_repeat` and `replay_*` fields shape the prepared dataset through `prepare-sft` | interp |
| `checkpoint` | interval, `retain_last`, `retain_every`, `resume` | SFT |
| `tracking` | `metrics_jsonl` | tracker |
| `watchdog` | thresholds and sampling interval, see [operational_watchdogs.md](operational_watchdogs.md) | watchdog |

Fields marked `MISSING` in the schema (`run.name`, `optimizer.lr`,
`schedule.total_steps`, and `model.hf.id`) have no default; a recipe that omits one
fails validation with the field named. A recipe has no tokenizer
setting: a run uses the tokenizer its base directory ships, resolved by
`tokenizer_source()` in `/training/recipes/validate.py`, the one function validate and
`train-sft` share for the dataset hash check (KB-80 was three readers of a path nothing
staged).

Five settings left the schema on 2026-12-11, and a recipe that still carries one fails to
load with the key named. Nothing read `run.notes`. `peft.method`, `sft.backend` and
`precision.dtype` each admitted one value (`lora`, `trl`, `bf16`). `tokenizer.path` changed
only which tokenizer a dataset's hash was compared against, while the trainer loaded the
base's regardless, so setting it could pass a dataset prepared with a tokenizer the run
did not use.

## Loading and overrides

`load_recipe(path, overrides)` in `/training/recipes/loader.py` merges the file against the
schema and then applies a dotlist of overrides (`optimizer.lr=1e-4`,
`data.micro_batch=8`). It raises `RecipeLoadError` on a missing file,
an unknown key, or a type mismatch, with the OmegaConf error chained for the key and line.
Every `python -m training` verb that takes `--config` accepts overrides as trailing
positional arguments; the make targets pass them through `ARGS`:

```bash
make train-validate CONFIG=training/recipes/reference/sft-qlora-e2b.yaml ARGS="optimizer.lr=1e-4"
```

## Validation

`validate(recipe)` in `/training/recipes/validate.py` runs every cross-field check, collects
every violation, and raises `RecipeValidationError` listing them all at once. Every entry point
calls it before allocating on the GPU. The checks, by the helper that owns each:

| Check | Rejects |
|-------|---------|
| `_check_missing` | any `MISSING` field left unset |
| `_check_model` | a recipe with no `model.hf` |
| `_check_optimizer` | an unknown name; a non-positive lr |
| `_check_schedule` | an unknown type; a negative warmup; a non-positive total; warmup beyond total steps |
| `_check_memory` | a non-positive `head_chunk_tokens` |
| `_check_peft`, `_check_sft`, `_check_organism` | inconsistent adapter, fine-tuning, and organism blocks |
| `_check_data` | a sequence length, micro-batch or gradient accumulation below 1; negative workers |
| `_check_checkpoint`, `_check_watchdog` | non-positive intervals and thresholds |
| `_check_tokenizer_matches_dataset` | a base directory's tokenizer whose content hash differs from the dataset manifest's, when `sft.dataset` is a prepared SFT dataset directory |

The tokenizer check is skip-when-absent: an `sft.dataset` with no `manifest.json` (a dataset
not yet prepared on this machine) passes. That is what lets `train-validate`
run on a machine with no data, and why it is not a preflight.

## Run directory and snapshot

`create_run_dir(recipe)` creates `${run.output_root}/${run.name}/<YYYY-MM-DD_HH-MM-SS>/`,
refuses an existing directory, and writes the resolved recipe into it as `config.yaml`.
`load_snapshot` reloads that file through the same loader, and the reload is bit-identical
(asserted by `tests/training/test_recipes.py`). Checkpoints sit beside the timestamped
directories at `${run.output_root}/${run.name}/checkpoints/`, as
[tracking_checkpointing.md](tracking_checkpointing.md) describes. The SFT trainer hashes
the resolved recipe into `recipe_hash` with `snapshot_hash()` in
`/training/recipes/loader.py`, which nulls `checkpoint.resume` first so a resumed run
hashes the same; every checkpoint's `meta.json` and the tracker's header record carry it.

## Reference recipes

`/training/recipes/reference/`:

| Recipe | Purpose |
|--------|---------|
| `sft-qlora-e2b.yaml` | the QLoRA fine-tune of Gemma 4 E2B the fine-tuning runbook verifies first, and the card every organism recipe follows |

Organism recipes live under `/training/recipes/organisms/`, because the schema and loader
belong to this package.

## Consumers in other tiers

No other tier loads a recipe. What organism verification and sealing need of one reaches
the interp tier as a settings record (`settings.json` in the organism directory's `work` directory),
written by `python -m training organism-settings` and by generation
(`training/data/organism.py`, `write_settings`; the fields are in
`/schemas/organism_work.json`). An organism field interp should see is added there, not
read from the recipe by interp.

Every recipe naming a Gemma 4 hub id must pin `model.hf.revision` to the commit recorded in
`/schemas/gemma4_facts.json`; `tests/training/test_recipe_pins.py` enforces it for the
reference and organism recipes, reading `model.hf`. The training container cannot resolve a
hub id at all (its Hugging Face cache is an empty tmpfs), so every reader of `model.hf.id` resolves it through
`resolve_model_source()` in `/training/models/staged.py`: a hub id whose basename is staged
under the models tree `make train-download` writes, at whichever spelling the environment
mounts (`/app/models/hf` in the training service, the host path on the host and in
`prepare`), is read as that directory, and the id stays the pin the tests check. An
unstaged id is preflight's `model.hf:` line with the `train-download` remedy; validate's own
tokenizer hash checks read a directory only and never reach for the hub (KB-79).

## Validate compared with preflight

`make train-validate` answers "is this recipe coherent" and passes with no data present.
`make train-preflight` answers "will this run start": it requires the base model, the
prepared SFT dataset to be present and verified, and reports every missing one, once: the
tokenizer is the base directory's, so an absent base is one problem line, not two. An SFT recipe (`sft.enabled`) is checked against its prepared `sft.dataset`
through the F1 loader, so the manifest kind, the chat-template version, the file hashes and
the example counts are the trainer's own checks. A recipe names its dataset once: validate's
tokenizer check, preflight and the trainer all read `sft.dataset`. Until 2026-12-11 a second
field in the `data` group named it again and the tokenizer check read that one, so a recipe
whose two fields differed was validated against a dataset the run did not load. Run preflight
immediately before a long job.

## Testing

`/tests/training/test_recipes.py` loads every reference recipe as a typed object, rejects
misspelled and mistyped keys, applies dotlist overrides, reloads the snapshot bit-identically,
refuses a duplicate run directory, and carries one test per validation invariant including
the tokenizer-hash check against a prepared dataset manifest. `/tests/training/test_recipe_pins.py`
guards the Gemma 4 revision pins. Host-side acceptance is FT.recipe-gates in
[../verification/training/fine-tuning-loop.md](../../verification/training/fine-tuning-loop.md).
