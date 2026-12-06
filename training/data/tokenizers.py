"""Tokenizer loading for the fine-tuning data path.

A tokenizer is reduced to what rendering and hashing need: batch encoding
without special tokens, the EOS id, the vocabulary size, and a content hash
that manifests record so a dataset rendered with one tokenizer is never
trained with another.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

import xxhash

FALLBACK_EOS_TOKENS = ("<|eos|>", "<|endoftext|>", "</s>")


@dataclass
class LoadedTokenizer:
    """A tokenizer reduced to what the pipeline needs, backend-agnostic."""

    encode_batch: Callable[[list[str]], list[list[int]]]
    eos_id: int
    vocab_size: int
    content_hash: str  # xxhash64 of the serialized tokenizer; manifests record it
    source: str  # path or hub id, for the manifest
    spec: tuple = field(
        default=(), repr=False
    )  # (source, eos_token) for worker re-load


def _hash_tokenizer_str(serialized: str) -> str:
    return xxhash.xxh64(serialized.encode("utf-8")).hexdigest()


def load_tokenizer(source: str, eos_token: str | None = None) -> LoadedTokenizer:
    """Load a tokenizer from a local tokenizer.json, a local HF directory, or a hub id.

    A bare tokenizer.json loads through the tokenizers library directly (no
    transformers needed); anything else goes through AutoTokenizer. Fails loudly
    when no EOS id can be determined.
    """
    json_path = None
    if os.path.isfile(source) and source.endswith(".json"):
        json_path = source
    elif os.path.isdir(source) and os.path.isfile(
        os.path.join(source, "tokenizer.json")
    ):
        json_path = os.path.join(source, "tokenizer.json")

    if json_path is not None:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(json_path)
        eos_id = None
        for candidate in [eos_token] if eos_token else FALLBACK_EOS_TOKENS:
            eos_id = tok.token_to_id(candidate)
            if eos_id is not None:
                break
        if eos_id is None:
            raise ValueError(
                f"Cannot determine EOS id for {source}; pass --eos-token with the exact "
                f"EOS token string (tried: {eos_token or ', '.join(FALLBACK_EOS_TOKENS)})"
            )
        return LoadedTokenizer(
            # add_special_tokens=False matches the AutoTokenizer branch: the
            # renderer owns every special token, and a post-processor injecting
            # BOS per text would corrupt the token stream silently.
            encode_batch=lambda texts: [
                e.ids for e in tok.encode_batch(texts, add_special_tokens=False)
            ],
            eos_id=eos_id,
            vocab_size=tok.get_vocab_size(),
            content_hash=_hash_tokenizer_str(tok.to_str()),
            source=source,
            spec=(source, eos_token),
        )

    from transformers import AutoTokenizer

    # Deliberately no local_files_only here. load_tokenizer is shared: the prepare
    # service calls it with a hub id and must be able to fetch, while the training
    # container calls it through validate/preflight and must not. The distinction
    # is made by HF_HUB_OFFLINE per service, not by this argument -- hardcoding
    # True here would break `make prepare-sft` against a hub tokenizer.
    tok = AutoTokenizer.from_pretrained(source)
    if eos_token is not None:
        eos_id = tok.convert_tokens_to_ids(eos_token)
        # convert_tokens_to_ids is typed to return a list for list input; a
        # single token string always yields a single id
        if isinstance(eos_id, list):
            raise ValueError(f"--eos-token {eos_token!r} resolved to multiple ids")
        # convert_tokens_to_ids maps unknown strings to the unk id instead of
        # failing; a mistyped --eos-token would silently corrupt every
        # end-of-text marker in the rendered dataset.
        unk_id = getattr(tok, "unk_token_id", None)
        if eos_id is not None and eos_id == unk_id:
            if eos_token != getattr(tok, "unk_token", None):
                eos_id = None
        if eos_id is None:
            raise ValueError(
                f"--eos-token {eos_token!r} is not in the {source} vocabulary"
            )
    else:
        eos_id = tok.eos_token_id
    if eos_id is None:
        raise ValueError(f"Tokenizer {source} has no EOS token; pass --eos-token")
    return LoadedTokenizer(
        encode_batch=lambda texts: tok(texts, add_special_tokens=False)["input_ids"],
        eos_id=eos_id,
        vocab_size=len(tok),
        content_hash=_hash_tokenizer_str(tok.backend_tokenizer.to_str()),
        source=source,
        spec=(source, eos_token),
    )
