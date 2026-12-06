# Base: the substrate under fine-tuning

The substrate under supervised fine-tuning: the recipe schema, the step command run on the
GPU before a long run, the lock, watchdogs and tracker a run trains under, and the export
of the merged HF directory for the rust harness and the interp tier. The Gemma 4 reference
is here because sizing, loading and exporting a fine-tune all read it.

<!-- inventory:pages:start -->

| Document | Covers |
|----------|--------|
| [gemma-4-training.md](gemma-4-training.md) | What the training tier requires to size, load, fine-tune, and export a Gemma 4 checkpoint. |
| [operational_watchdogs.md](operational_watchdogs.md) | Automated abort-or-alert for unattended training runs (Phase 0 D10). |
| [recipe_system.md](recipe_system.md) | Phase 0 D5: one YAML file fully specifies a run, and the same file is read by every consumer of it. |
| [tracking_checkpointing.md](tracking_checkpointing.md) | Phase 0 D6: the checkpoint layout, retention and resume of a supervised fine-tune, and the metric tracker every training run logs through. |
| [train_serve_roundtrip.md](train_serve_roundtrip.md) | The loop the repository exists for: a trained checkpoint becomes the Hugging Face directory the rust harness serves and the interp tier captures from, and an evaluation runs against the live service. |
| [train_step.md](train_step.md) | `make train-step` builds a recipe's real model, runs a few optimizer steps through the trainer's loss, and prints what the card held. |

<!-- inventory:pages:end -->

The container itself, its dependency source of truth and the smoke test (D1) are documented
with the other sandboxes in
[../../sandbox/docker_training_overview.md](../../sandbox/docker_training_overview.md). The
unit tests for everything here are inventoried in
[../../../tests/training/README.md](../../../tests/training/README.md).
