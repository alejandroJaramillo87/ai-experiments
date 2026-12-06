# Training documentation

Living documentation for the training tier: the `python -m training` CLI, the recipe
system, and the one job the tier does, which is to fine-tune a Gemma 4 base, export the
merged checkpoint, and evaluate it. The code itself is at
[../../training/](../../training/); this directory documents how to operate it.
Verification records live in [../verification/](../verification/), not here, and the
model-side facts about Gemma 4 that both tiers share are in [../models/](../models/).

## Table of Contents

<!-- toc:start -->

1. [Layout](#layout)
2. [Scope](#scope)
3. [Design records](#design-records)
4. [Related documentation](#related-documentation)

<!-- toc:end -->

## Layout

One directory for the substrate, one for supervised fine-tuning, then the frozen records.
Each directory's README is its index, and this table is generated from them.

<!-- inventory:dirs:start -->

| Directory | Holds |
|-----------|-------|
| [base/](base/README.md) | The substrate under supervised fine-tuning: the recipe schema, the step command run on the GPU before a long run, the lock, watchdogs and tracker a run trains under, and the export of the merged HF directory for the rust harness and the interp tier. |
| [fine-tuning/](fine-tuning/README.md) | Supervised fine-tuning of a Gemma 4 base into an organism, a model with a known implant the interp tier then recovers. |
| [investigations/](investigations/README.md) | One record per training deliverable, written while that deliverable was being implemented. |

<!-- inventory:dirs:end -->

## Scope

The tier exists to produce artifacts with a known change that the rust harness serves
and the interp tier recovers. It does that by supervised fine-tuning of a Gemma 4 base,
verified by
[../verification/training/fine-tuning-loop.md](../verification/training/fine-tuning-loop.md).
Distillation and human-feedback training are out of scope: neither makes a claim about
mechanism that the interp tier can test.

The substrate was built as Phase 0 (D1 through D10) and audited on 2026-09-19; the
fine-tuning harness was built as Phase 1 (F1 through F8) and audited on 2026-09-20. Both
audits are in the records below. D8, FP8 enablement and the training benchmark harness,
was never built: `precision.dtype` admits `bf16` only.

## Design records

Each deliverable was implemented from an investigation recorded under
[investigations/](investigations/), whose [README.md](investigations/README.md) states the
directory's conventions. Those are **frozen records**: what was decided and measured on a
given day, never edited afterward, so drift against the current tree is expected and
correct (`.styles/DOCUMENTATION_STYLE.md`). The pairing is not always one to one, and the
gaps are listed rather than left blank.

| Living document | Deliverable | Design record |
|-----------------|-------------|---------------|
| [base/recipe_system.md](base/recipe_system.md) | D5 | [d5_recipe_system_investigation.md](investigations/d5_recipe_system_investigation.md) |
| [base/tracking_checkpointing.md](base/tracking_checkpointing.md) | D6 | [d6_tracking_checkpointing_investigation.md](investigations/d6_tracking_checkpointing_investigation.md) |
| [base/train_serve_roundtrip.md](base/train_serve_roundtrip.md) | D7 | [d7_train_serve_investigation.md](investigations/d7_train_serve_investigation.md) |
| [base/operational_watchdogs.md](base/operational_watchdogs.md) | D10 | [d10_operational_watchdogs_investigation.md](investigations/d10_operational_watchdogs_investigation.md) |
| [fine-tuning/sft_data.md](fine-tuning/sft_data.md) | F1 | [f1_sft_data_investigation.md](investigations/f1_sft_data_investigation.md) |
| [fine-tuning/sft_entry_point.md](fine-tuning/sft_entry_point.md) | F3 | [f3_sft_entry_point_investigation.md](investigations/f3_sft_entry_point_investigation.md) |
| [fine-tuning/teacher_synthetic_data.md](fine-tuning/teacher_synthetic_data.md) | F4 | [f4_teacher_synthetic_data_investigation.md](investigations/f4_teacher_synthetic_data_investigation.md) |
| [fine-tuning/eval_wrapper.md](fine-tuning/eval_wrapper.md) | F7 | [f7_eval_wrapper_investigation.md](investigations/f7_eval_wrapper_investigation.md) |

Records with no paired living document. Each is the only documentation of its deliverable,
so read the record itself:

| Design record | Deliverable |
|---------------|-------------|
| [f5_distillation_investigation.md](investigations/f5_distillation_investigation.md) | F5, the distillation harness; its implementation was removed on 2026-09-18 and the record is what remains |
| [f6_adapter_merge_serve_investigation.md](investigations/f6_adapter_merge_serve_investigation.md) | F6, adapter merge and serve; the merge half is documented with the export in `base/`, the serve half is the rust harness |
| [f8_recipe_cards_investigation.md](investigations/f8_recipe_cards_investigation.md) | F8, the recipe cards and their promotion; the promotion step and the committed-scorecard directory were removed on 2026-09-19, and the E4B card on 2026-09-20 |
| [unified_cli_investigation.md](investigations/unified_cli_investigation.md) | The `python -m training` and `python -m interp` CLI unification |
| [phase0_completeness_audit_investigation.md](investigations/phase0_completeness_audit_investigation.md) | The 2026-09-19 audit of D1 through D10 against the design, the docs, the code, the tests, the runbooks, and the later tiers |
| [phase1_completeness_audit_investigation.md](investigations/phase1_completeness_audit_investigation.md) | The 2026-09-20 audit of F1 through F8 against the design, the docs, the code, the tests, the runbook and the consumers in the later tiers, with the fifth question: is it still needed |

Living documents with no design record: [base/gemma-4-training.md](base/gemma-4-training.md),
a reference table about the model rather than an account of an implementation, and
[base/train_step.md](base/train_step.md), the D4 step command, whose page is its only
documentation.

## Related documentation

- [../../training/README.md](../../training/README.md) — the source tree: what consumes what,
  entry points, and the traps
- [../sandbox/docker_training_overview.md](../sandbox/docker_training_overview.md) — the
  training container, its dependency source of truth, and the smoke test (D1)
- [../interp/README.md](../interp/README.md) — the interpretability tier, which shares the
  recipe system and the observability stack
- [../observability/README.md](../observability/README.md) — reading logs, finding a run, and
  opening a dashboard for any training run
- [../models/gemma-4.md](../models/gemma-4.md) — the model reference both tiers build on
- [../verification/](../verification/) — the verification runbooks and their host-side
  acceptance checks
