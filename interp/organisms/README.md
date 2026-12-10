# interp/organisms

Model organisms (P4-D1): the two phases that read a trained organism, driven by the
`organism` verb's subcommands. Drawing the ground truth, generating the corpus and the
fine-tune are the training tier's (`python -m training organism-generate`,
`training/data/organism.py`).

`verify.py` runs the implant and locality checks against the harness and a judge;
`seal.py` hashes the ground truth so it cannot be edited after the run it was drawn for.
Both read the files generation leaves in the organism's `work/` directory, named in
`common/organism_layout.py` and described by `schemas/organism_work.json`. The recipes are
under `training/recipes/organisms/`, with the prompts beside them.

## Modules

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `seal.py` | Ground-truth sealing for model organisms (P4-D1 decision 6). |
| `verify.py` | Organism verification harness (P4-D1 decision 5). |

<!-- inventory:modules:end -->

## Where the real docs live

- [../../docs/interp/investigations/p4_d1_model_organisms_investigation.md](../../docs/interp/investigations/p4_d1_model_organisms_investigation.md) — the frozen design decisions the modules cite by number
- [../../docs/verification/training/fine-tuning-loop.md](../../docs/verification/training/fine-tuning-loop.md) — FT.organisms, the entry that proves the pipeline on hardware
