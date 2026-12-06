"""Shared module-level constants and builders for tests/training.

Module constants cannot come from fixtures, so REPO_ROOT and the reference
recipe paths live here; per-test scaffolding stays in conftest.py fixtures.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

REFERENCE_DIR = os.path.join(REPO_ROOT, "training", "recipes", "reference")
SFT_RECIPE = os.path.join(REFERENCE_DIR, "sft-qlora-e2b.yaml")


def reference_recipe(name: str, overrides: list[str] | None = None):
    """Load a recipe from training/recipes/reference with optional overrides."""
    from training.recipes import load_recipe

    return load_recipe(os.path.join(REFERENCE_DIR, name), overrides or [])


def build_bpe_tokenizer(out_dir: str, texts, specials, vocab_size: int = 512) -> str:
    """Train and save a tiny byte-level BPE tokenizer for offline tests."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(specials),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer)
    os.makedirs(out_dir, exist_ok=True)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    return str(out_dir)
