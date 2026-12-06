# training/recipes

The recipe system and the recipes themselves. The system is a typed schema with one dataclass per section, a loader
that applies `key=value` overrides and snapshots the resolved recipe into the run
directory, and cross-field validation that refuses what the schema alone cannot see, such
as a warmup longer than the run, an nf4 base without an adapter, or an SFT dataset with no
manifest. Every recipe-driven verb loads through `training/commands/recipe.py`, so a recipe is
validated before torch imports.

Two directories of YAML live here because the loader lives here, and the interp tier
reads the organism recipes through it:

| Directory | Holds |
|-----------|-------|
| `reference/` | `sft-qlora-e2b.yaml`, the QLoRA fine-tune of Gemma 4 E2B the tier is verified on |
| `organisms/` | the organism recipes `make organism RECIPE=...` prints the pipeline for, with their prompt sets under `prompts/<organism>/` |

The schema is the one place a recipe field is defined; the living page below documents
every field, and `tests/training/test_recipe_pins.py` holds every Gemma 4 recipe's
`model.hf.revision` to `schemas/gemma4_facts.json` and the reference recipe to its
effective batch.

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `loader.py` | Recipe loading, overrides, and run-directory snapshots (Phase 0 D5). |
| `schema.py` | Recipe schema (Phase 0 D5). |
| `validate.py` | Cross-field recipe validation (Phase 0 D5). |

<!-- inventory:modules:end -->

Living page: [recipe_system.md](../../docs/training/base/recipe_system.md). Tests:
`tests/training/test_recipes.py`, `test_recipe_pins.py`, `test_recipes_tracking_branches.py`
and `test_cli_handlers_step.py`; the gates on the workstation are
`tests/hardware/test_recipe_gates.py` under `hw_smoke`.
