"""training/data/tokenizers.py: load_tokenizer over a tokenizer directory, a
bare tokenizer.json and the transformers AutoTokenizer branch, and the EOS
resolution each path enforces.

transformers is absent in the sandbox, so the hub branch runs against a stub
module injected via sys.modules; the local paths load the tiny BPE tokenizer
from conftest for real.
"""

from __future__ import annotations

import os
import sys
import types

import pytest
import xxhash

from training.data.tokenizers import (
    FALLBACK_EOS_TOKENS,
    LoadedTokenizer,
    _hash_tokenizer_str,
    load_tokenizer,
)


def test_load_tokenizer_from_directory(tokenizer_dir):
    tok = load_tokenizer(tokenizer_dir)
    assert isinstance(tok, LoadedTokenizer)
    assert tok.eos_id >= 0
    assert tok.vocab_size <= 512
    assert len(tok.content_hash) == 16  # xxhash64 hex
    assert tok.spec == (tokenizer_dir, None)
    ids = tok.encode_batch(["the quick brown fox"])
    assert len(ids) == 1 and len(ids[0]) > 0


def test_load_tokenizer_requires_eos(tokenizer_dir):
    with pytest.raises(ValueError, match="EOS"):
        load_tokenizer(tokenizer_dir, eos_token="<|missing|>")


def test_default_eos_comes_from_the_fallback_list(tokenizer_dir):
    # The conftest tokenizer carries <|eos|>, the first fallback candidate.
    assert "<|eos|>" in FALLBACK_EOS_TOKENS
    default = load_tokenizer(tokenizer_dir)
    assert default.eos_id == load_tokenizer(tokenizer_dir, eos_token="<|eos|>").eos_id


def test_content_hash_is_xxhash64_of_the_serialized_tokenizer():
    assert _hash_tokenizer_str("serialized") == xxhash.xxh64(b"serialized").hexdigest()


class FakeHubTokenizer:
    """Minimal AutoTokenizer stand-in for the transformers branch."""

    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id
        self.backend_tokenizer = types.SimpleNamespace(
            to_str=lambda: "hub-tok-serialized"
        )

    def convert_tokens_to_ids(self, token):
        return 41 if token == "<|eot|>" else None

    def __len__(self):
        return 321

    def __call__(self, texts, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [[len(t)] for t in texts]}


def install_transformers_stub(monkeypatch, eos_token_id):
    tok = FakeHubTokenizer(eos_token_id)
    stub = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda source: tok)
    )
    monkeypatch.setitem(sys.modules, "transformers", stub)
    return tok


def test_load_tokenizer_from_bare_json_file(tokenizer_dir):
    json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    from_file = load_tokenizer(json_path)
    from_dir = load_tokenizer(tokenizer_dir)
    assert from_file.source == json_path
    assert from_file.eos_id == from_dir.eos_id
    assert from_file.content_hash == from_dir.content_hash
    assert from_file.encode_batch(["the quick brown fox"]) == from_dir.encode_batch(
        ["the quick brown fox"]
    )


def test_load_tokenizer_hub_branch_with_explicit_eos(monkeypatch):
    install_transformers_stub(monkeypatch, eos_token_id=17)
    tok = load_tokenizer("stub/model", eos_token="<|eot|>")
    assert tok.eos_id == 41  # explicit token wins over eos_token_id
    assert tok.vocab_size == 321
    assert tok.content_hash == xxhash.xxh64(b"hub-tok-serialized").hexdigest()
    assert tok.source == "stub/model"
    assert tok.spec == ("stub/model", "<|eot|>")
    assert tok.encode_batch(["abc", "de"]) == [[3], [2]]


def test_load_tokenizer_hub_branch_default_eos(monkeypatch):
    install_transformers_stub(monkeypatch, eos_token_id=17)
    assert load_tokenizer("stub/model").eos_id == 17


def test_load_tokenizer_hub_branch_without_eos_fails(monkeypatch):
    install_transformers_stub(monkeypatch, eos_token_id=None)
    with pytest.raises(ValueError, match="no EOS token"):
        load_tokenizer("stub/model", eos_token=None)


def test_load_tokenizer_hub_branch_unknown_eos_token_fails(monkeypatch):
    # An --eos-token absent from the vocabulary resolves to the unk id;
    # accepting it would silently corrupt every end-of-text marker.
    install_transformers_stub(monkeypatch, eos_token_id=None)
    with pytest.raises(ValueError, match="not in the stub/model vocabulary"):
        load_tokenizer("stub/model", eos_token="<|unknown|>")
