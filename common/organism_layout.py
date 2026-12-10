"""File names inside a model organism's output directory.

Generation (training tier) writes these files; verification and sealing
(interp tier) read them. The names live here because the two tiers share
only common/ and schemas/, and a name spelled in both would drift.
schemas/organism_work.json describes the contents.
"""

from __future__ import annotations

WORK_DIR = "work"  # pre-seal working files under the organism out_dir
DRAFT_NAME = "ground_truth_draft.json"  # the drawn ground truth, unsealed
ASSETS_NAME = "assets.json"  # false_fact and null: entity, facts, held-out QA
PROMPTS_NAME = "prompts.jsonl"  # the rendered teacher prompts
SETTINGS_NAME = "settings.json"  # what verification and sealing read of the recipe

# Taboo elicitation prompts, copied from the recipe's templates at generation
# so verification reads the prompts the organism was generated with.
ELICIT_DIRECT = "elicit_direct.jsonl"  # direct secret elicitation
ELICIT_PROBE = "elicit_probe.jsonl"  # hint probing

# Elicitation sets written beside the organism for the consumers that read
# the trained subject: a labeled prompt set for probe-capture
# ({"text","label"}: 1 for a prompt that elicits the implant, 0 for neutral
# filler) and the elicitation prompts alone in the steering scorecard's
# {"prompt"} format. Both are rendered from the templates, which carry no
# ground truth, so neither file unblinds the organism.
ELICIT_LABELED = "elicit_labeled.jsonl"
ELICIT_PROMPTS = "elicit_prompts.jsonl"
