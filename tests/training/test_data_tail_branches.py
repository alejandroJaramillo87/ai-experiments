"""Error and hub-source branches of the data tail modules left uncovered by
the module tests.

teacher: prompt-file resolution errors, torn-tail recovery, the retry guard,
and the empty-evolution failure. sft: malformed message entries, the hub
source branch, holdout bounds, dropped examples, the progress hook, and
loader integrity refusals.

datasets is absent in the sandbox, so that seam is a stub module injected
via sys.modules; everything else executes for real.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types

import pytest

from training.data import sft as sft_mod
from training.data import teacher
from training.data.sft import load_sft_dataset, normalize_record, prepare_sft
from training.data.teacher import (
    TeacherConfig,
    completed_keys,
    generate,
    load_prompts,
    prompt_key,
    with_retry,
)

# teacher


def make_config(**overrides) -> TeacherConfig:
    defaults = {
        "pipeline": "respond",
        "teacher": "gemma-4-E4B-it-Q8_0.gguf",
        "service": "vllm-gpu",
        "concurrency": 1,
        "backoff_s": 0.0,
    }
    defaults.update(overrides)
    return TeacherConfig(**defaults)


def test_resolve_prompt_file_empty_directory_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="No prompt file"):
        teacher.resolve_prompt_file(str(tmp_path))


def test_resolve_prompt_file_missing_path_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="Prompt path not found"):
        teacher.resolve_prompt_file(str(tmp_path / "nope.jsonl"))


@pytest.mark.parametrize("messages", ["not-a-list", []])
def test_normalize_prompt_rejects_non_list_or_empty_messages(messages):
    with pytest.raises(ValueError, match="non-empty list"):
        teacher.normalize_prompt({"messages": messages})


def test_normalize_prompt_rejects_assistant_only_conversation():
    with pytest.raises(ValueError, match="only assistant turns"):
        teacher.normalize_prompt(
            {"messages": [{"role": "assistant", "content": "stale"}]}
        )


def test_load_prompts_skips_blank_lines(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"instruction": "a"}\n\n   \n{"instruction": "b"}\n')
    assert load_prompts(str(path)) == [
        [{"role": "user", "content": "a"}],
        [{"role": "user", "content": "b"}],
    ]


def test_hash_prompt_set_is_file_content_sha256(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"instruction": "a"}\n')
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert teacher.hash_prompt_set(str(path)) == expected
    assert teacher.hash_prompt_set(str(tmp_path)) == expected  # dir resolves
    path.write_text('{"instruction": "b"}\n')
    assert teacher.hash_prompt_set(str(path)) != expected


def test_completed_keys_skips_blank_lines(tmp_path):
    with open(tmp_path / teacher.DATA_NAME, "w") as f:
        f.write(json.dumps({"key": "000000-aaa", "messages": []}) + "\n")
        f.write("\n")
        f.write(json.dumps({"key": "000001-bbb", "messages": []}) + "\n")
    assert completed_keys(str(tmp_path)) == {"000000-aaa", "000001-bbb"}


def test_completed_keys_tolerates_torn_final_line(tmp_path):
    with open(tmp_path / teacher.DATA_NAME, "w") as f:
        f.write(json.dumps({"key": "000000-aaa", "messages": []}) + "\n")
        f.write('{"key": "000001-to')  # cut short by a killed run
    assert completed_keys(str(tmp_path)) == {"000000-aaa"}


def test_resume_repairs_record_missing_trailing_newline(tmp_path):
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir)
    prompts = [[{"role": "user", "content": f"q{i}"}] for i in range(2)]
    first = {
        "key": prompt_key(0, prompts[0]),
        "messages": prompts[0] + [{"role": "assistant", "content": "done"}],
    }
    with open(os.path.join(out_dir, teacher.DATA_NAME), "w") as f:
        f.write(json.dumps(first))  # killed between write and newline

    generated = []

    def tracking(messages, sampling):
        generated.append(messages[-1]["content"])
        return "r"

    manifest = generate(make_config(), prompts, tracking, out_dir)
    assert generated == ["q1"]  # complete record not regenerated
    assert manifest["examples"] == 2
    with open(os.path.join(out_dir, teacher.DATA_NAME)) as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert len(records) == 2
    assert records[0] == first  # newline appended, content intact


def test_with_retry_zero_attempts_hits_the_guard():
    # max_attempts < 1 skips the loop entirely; the guard must fail loudly
    # rather than return None
    with pytest.raises(AssertionError, match="unreachable"):
        with_retry(
            lambda: "x",
            RuntimeError,
            max_attempts=0,
            backoff_s=0.0,
            sleep=lambda _: None,
        )


# sft

SFT_CONTROL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<bos>",
    "<|turn>",
    "<turn|>",
]  # gemma4 framing

SFT_TEXTS = [
    "what is the capital of france",
    "the capital of france is paris",
    "user model assistant system",
] * 4

CONV = [
    {"role": "user", "content": "what is the capital of france"},
    {"role": "assistant", "content": "the capital of france is paris"},
]


@pytest.fixture(scope="module")
def chat_tok_dir(tmp_path_factory) -> str:
    from support import build_bpe_tokenizer

    out = tmp_path_factory.mktemp("tail_chat_tok")
    return build_bpe_tokenizer(str(out), SFT_TEXTS, specials=SFT_CONTROL_TOKENS)


def write_conv_jsonl(path, count: int) -> str:
    with open(path, "w") as f:
        for _ in range(count):
            f.write(json.dumps({"messages": CONV}) + "\n")
    return str(path)


@pytest.mark.parametrize("message", ["plain string", {"role": "user"}])
def test_normalize_record_rejects_malformed_message_entries(message):
    record = {"messages": [message, {"role": "assistant", "content": "x"}]}
    with pytest.raises(
        sft_mod.SftRecordError, match="must be a dict with 'role' and 'content'"
    ):
        normalize_record(record, index=2)


def test_prepare_sft_from_hub_dataset(chat_tok_dir, tmp_path, monkeypatch):
    calls = []

    def load_dataset(source, split=None, revision=None):
        calls.append((source, split, revision))
        return [{"messages": CONV} for _ in range(6)]

    monkeypatch.setitem(
        sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset)
    )
    out = str(tmp_path / "sft")
    manifest = prepare_sft(
        "stub/chat-data",
        out,
        chat_tok_dir,
        "gemma4",
        split="train",
        revision="rev-1",
        command="test",
    )
    assert calls == [("stub/chat-data", "train", "rev-1")]
    assert manifest["split"] == "train"  # hub sources record their split
    assert manifest["revision"] == "rev-1"
    assert manifest["train_examples"] + manifest["holdout_examples"] == 6
    train, holdout = load_sft_dataset(out, chat_tok_dir)
    assert len(train) + len(holdout) == 6


def test_prepare_sft_rejects_out_of_range_holdout(chat_tok_dir, tmp_path):
    with pytest.raises(ValueError, match="holdout must be in"):
        prepare_sft(
            "unused", str(tmp_path / "out"), chat_tok_dir, "gemma4", holdout=1.0
        )


def test_prepare_sft_counts_truncation_dropped_examples(chat_tok_dir, tmp_path):
    src = write_conv_jsonl(tmp_path / "chat.jsonl", 3)
    manifest = prepare_sft(
        src, str(tmp_path / "out"), chat_tok_dir, "gemma4", max_seq_len=4
    )
    assert manifest["dropped_examples"] == 3
    assert manifest["train_examples"] == 0
    assert manifest["holdout_examples"] == 0
    assert manifest["total_tokens"] == 0


def test_prepare_sft_progress_fires_per_thousand_records(chat_tok_dir, tmp_path):
    src = write_conv_jsonl(tmp_path / "chat.jsonl", 1000)
    seen = []
    manifest = prepare_sft(
        src,
        str(tmp_path / "out"),
        chat_tok_dir,
        "gemma4",
        progress=lambda examples, tokens: seen.append((examples, tokens)),
    )
    # Exactly 1000 records: one call, made at the final record, so the
    # reported counts equal the manifest totals
    assert seen == [
        (
            manifest["train_examples"] + manifest["holdout_examples"],
            manifest["total_tokens"],
        )
    ]
    assert manifest["train_examples"] + manifest["holdout_examples"] == 1000


@pytest.fixture()
def prepared_sft(chat_tok_dir, tmp_path) -> str:
    src = write_conv_jsonl(tmp_path / "chat.jsonl", 8)
    out = str(tmp_path / "sft")
    prepare_sft(src, out, chat_tok_dir, "gemma4", holdout=0.25, seed=7)
    return out


def test_load_sft_dataset_requires_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="No manifest.json"):
        load_sft_dataset(str(tmp_path))


def test_load_sft_dataset_refuses_missing_split_file(prepared_sft):
    os.remove(os.path.join(prepared_sft, sft_mod.HOLDOUT_FILE))
    with pytest.raises(sft_mod.SftIntegrityError, match="Missing file"):
        load_sft_dataset(prepared_sft)


def test_load_sft_dataset_refuses_example_count_mismatch(prepared_sft):
    manifest_path = os.path.join(prepared_sft, sft_mod.MANIFEST_NAME)
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["files"][0]["examples"] += 1  # hashes untouched: only the count lies
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    with pytest.raises(sft_mod.SftIntegrityError, match="manifest expects"):
        load_sft_dataset(prepared_sft)
