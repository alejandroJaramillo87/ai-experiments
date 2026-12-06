"""CLI handler contract for the prepare-sft subcommand.

Each test parses real argv through build_parser() and invokes the bound
handler, asserting the exit-code contract (0 success, 1 pipeline failure,
2 invalid usage), the styled [OK]/[WARN]/[ERROR] lines, and the manifest
written to disk. Rendering and tokenizing run for real against the tiny BPE
tokenizer from conftest.
"""

from __future__ import annotations

import json
import os

import pytest

from training import cli


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def read_manifest(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "manifest.json")) as f:
        return json.load(f)


# The handler's progress callback fires every 1000 records, so the success
# corpus carries exactly enough conversations to see one progress line.
CONVERSATION_COUNT = 1000


@pytest.fixture()
def chat_jsonl(tmp_path) -> str:
    path = tmp_path / "conversations.jsonl"
    with open(path, "w") as f:
        for i in range(CONVERSATION_COUNT):
            f.write(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"question number {i}"},
                            {
                                "role": "assistant",
                                "content": f"the answer to question {i}",
                            },
                        ]
                    }
                )
                + "\n"
            )
    return str(path)


class TestPrepareSft:
    def test_success_writes_split_files_and_reports_manifest(
        self, tokenizer_dir, chat_jsonl, tmp_path, capsys
    ):
        out_dir = str(tmp_path / "sft")
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    chat_jsonl,
                    "--out",
                    out_dir,
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                    "--holdout",
                    "0.1",
                ]
            )
            == 0
        )

        manifest = read_manifest(out_dir)
        assert manifest["holdout_fraction"] == 0.1
        assert manifest["dropped_examples"] == 0
        assert (
            manifest["train_examples"] + manifest["holdout_examples"]
            == CONVERSATION_COUNT
        )
        assert manifest["holdout_examples"] > 0
        with open(os.path.join(out_dir, "train.jsonl")) as f:
            assert sum(1 for _ in f) == manifest["train_examples"]

        out = capsys.readouterr().err
        assert "=== SFT data preparation (Phase 1 F1) ===" in out
        assert "[INFO] Model family: gemma4" in out
        assert "[RUN] Rendering, tokenizing, and masking conversations" in out
        assert "  [INFO] Progress: 1,000 examples," in out
        assert f"[OK] Train examples: {manifest['train_examples']:,}" in out
        assert (
            f"[OK] Holdout examples: {manifest['holdout_examples']:,} "
            "(fraction 0.1, seed 42)"
        ) in out
        assert "[WARN] Dropped examples" not in out
        assert (
            f"[OK] Tokens: {manifest['total_tokens']:,} total, "
            f"{manifest['supervised_tokens']:,} supervised"
        ) in out
        assert f"[OK] Manifest: {os.path.join(out_dir, 'manifest.json')}" in out

    def test_replay_flags_reach_the_pipeline_and_print(
        self, tokenizer_dir, chat_jsonl, tmp_path, capsys
    ):
        out_dir = str(tmp_path / "sft")
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    chat_jsonl,
                    "--out",
                    out_dir,
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                    "--holdout",
                    "0",
                    "--repeat",
                    "2",
                    "--replay-source",
                    chat_jsonl,
                    "--replay-split",
                    "test_sft",
                    "--replay-examples",
                    "3",
                ]
            )
            == 0
        )
        manifest = read_manifest(out_dir)
        assert manifest["train_examples"] == 2 * CONVERSATION_COUNT + 3
        assert manifest["repeat"] == 2
        assert manifest["replay"]["examples"] == 3
        assert manifest["replay"]["split"] == "test_sft"
        out = capsys.readouterr().err
        assert f"[INFO] Replay: 3 examples from {chat_jsonl} (test_sft)" in out
        assert "[INFO] Corpus repeat: 2" in out

    def test_replay_source_without_a_count_is_usage_error(
        self, tokenizer_dir, chat_jsonl, tmp_path, capsys
    ):
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    chat_jsonl,
                    "--out",
                    str(tmp_path / "sft"),
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                    "--replay-source",
                    chat_jsonl,
                ]
            )
            == 2
        )
        assert "--replay-source and --replay-examples go together" in (
            capsys.readouterr().err
        )

    def test_truncation_drops_warn(self, tokenizer_dir, tmp_path, capsys):
        # max-seq-len 2 leaves only masked header tokens, so every example
        # drops; the run still succeeds and warns with the dropped count.
        source = tmp_path / "tiny.jsonl"
        with open(source, "w") as f:
            for i in range(5):
                f.write(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n")
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    str(source),
                    "--out",
                    str(tmp_path / "sft"),
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                    "--max-seq-len",
                    "2",
                ]
            )
            == 0
        )
        out = capsys.readouterr().err
        assert (
            "[WARN] Dropped examples: 5 (no supervised tokens after truncation)"
        ) in out
        assert "[OK] Train examples: 0" in out

    @pytest.mark.parametrize("value", ["1.0", "-0.1"])
    def test_holdout_out_of_range_is_usage_error(self, value, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.build_parser().parse_args(
                [
                    "prepare-sft",
                    "--source",
                    "d.jsonl",
                    "--out",
                    "/tmp/o",
                    "--tokenizer",
                    "tok",
                    "--model-type",
                    "gemma4",
                    "--holdout",
                    value,
                ]
            )
        assert exc.value.code == 2
        assert "must be in [0, 1)" in capsys.readouterr().err

    def test_holdout_zero_parses(self):
        args = cli.build_parser().parse_args(
            [
                "prepare-sft",
                "--source",
                "d.jsonl",
                "--out",
                "/tmp/o",
                "--tokenizer",
                "tok",
                "--model-type",
                "gemma4",
                "--holdout",
                "0",
            ]
        )
        assert args.holdout == 0.0

    def test_unknown_model_type_exits_1(
        self, tokenizer_dir, chat_jsonl, tmp_path, capsys
    ):
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    chat_jsonl,
                    "--out",
                    str(tmp_path / "sft"),
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "llama9",
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert (
            "[ERROR] HF model_type 'llama9' has no entry in the family registry"
        ) in out
        # registry misses get the registry message verbatim, not the
        # generic pipeline-failure framing
        assert "Pipeline failed" not in out

    def test_existing_manifest_exits_1_with_solution(
        self, tokenizer_dir, chat_jsonl, tmp_path, capsys
    ):
        out_dir = tmp_path / "sft"
        out_dir.mkdir()
        (out_dir / "manifest.json").write_text("{}\n")
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    chat_jsonl,
                    "--out",
                    str(out_dir),
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert "[ERROR]" in out
        assert "refusing to overwrite" in out
        assert "Solution: choose a new output directory" in out

    def test_malformed_record_exits_1(self, tokenizer_dir, tmp_path, capsys):
        source = tmp_path / "bad.jsonl"
        source.write_text(json.dumps({"foo": "bar"}) + "\n")
        assert (
            run_cli(
                [
                    "prepare-sft",
                    "--source",
                    str(source),
                    "--out",
                    str(tmp_path / "sft"),
                    "--tokenizer",
                    tokenizer_dir,
                    "--model-type",
                    "gemma4",
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert "[ERROR] Pipeline failed:" in out
        assert "record 0" in out
