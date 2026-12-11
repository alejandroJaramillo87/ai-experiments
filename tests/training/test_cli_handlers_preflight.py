"""In-process handler tests for python -m training preflight and download.

Exercises cmd through build_parser() + args.func(args), the same argv path
production takes. Preflight is pure filesystem inspection, so it runs for real
against an SFT dataset prepared in a tmp dir with a tiny chat tokenizer; only
the base model's identity is stubbed, where a case has no config.json to read.

The behavior under test is the contract Prelude C rests on: every asset a recipe
references must be present, every failure is reported rather than only the first,
and a missing asset exits non-zero.
"""

from __future__ import annotations

import os

import pytest
from support import SFT_RECIPE

from training import cli


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


class TestPreflightSft:
    """Preflight verifies the prepared F1 dataset the recipe names.

    The recipe names its dataset once, as sft.dataset, and the gate meant to
    run before a fine-tune must pass on a prepared dataset. FT.recipe-gates in the fine-tuning runbook is the
    workstation run of the same contract.
    """

    @pytest.fixture
    def sft_staged(self, tmp_path, monkeypatch):
        """(dataset_dir, tokenizer_dir) for the SFT recipe.

        The dataset is prepared for real through prepare_sft with the chat
        tokenizer test_sft builds, so the manifest kind, template version and
        file hashes are the trainer's own.
        """
        import json

        from support import build_bpe_tokenizer
        from test_sft import CASES, CHAT_TEXTS, CONTROL_TOKENS

        from training.data.sft import prepare_sft

        tokenizer_dir = build_bpe_tokenizer(
            str(tmp_path / "chat_tokenizer"), CHAT_TEXTS, specials=CONTROL_TOKENS
        )
        source = tmp_path / "chat.jsonl"
        with open(source, "w") as f:
            for case in CASES.values():
                f.write(json.dumps({"messages": case}) + "\n")
        dataset_dir = str(tmp_path / "sft")
        prepare_sft(str(source), dataset_dir, tokenizer_dir, "gemma4", holdout=0.2)
        return dataset_dir, tokenizer_dir

    @pytest.fixture
    def base_stubbed(self, monkeypatch):
        """Base identity stubbed, for the cases that override model.hf.id to
        the chat tokenizer's directory: it has no config.json to resolve."""
        import training.export.preflight as export_preflight

        monkeypatch.setattr(
            export_preflight, "resolve_base_identity", lambda *a, **k: None
        )

    def argv(self, dataset_dir: str, tokenizer_dir: str) -> list[str]:
        # No tokenizer override: the recipe carries no tokenizer block, and
        # the base directory (here the chat tokenizer's) is what the hash
        # check reads (KB-80). The base identity itself is stubbed.
        return [
            "preflight",
            "--config",
            SFT_RECIPE,
            f"sft.dataset={dataset_dir}",
            f"model.hf.id={tokenizer_dir}",
        ]

    def test_prepared_dataset_passes(self, sft_staged, base_stubbed, capsys):
        dataset_dir, tokenizer_dir = sft_staged
        rc = run_cli(self.argv(dataset_dir, tokenizer_dir))
        err = capsys.readouterr().err
        assert rc == 0, err
        assert "[OK] All referenced assets are present and verified" in err
        assert "tokenizer.path" not in err

    def test_missing_base_is_one_problem_not_two(self, sft_staged, monkeypatch, capsys):
        """KB-80: an absent base is reported as the model, not also as its tokenizer."""
        import training.export.preflight as export_preflight
        from training.export.errors import ExportError

        dataset_dir, tokenizer_dir = sft_staged

        def missing(*a, **k):
            raise ExportError("config.json not found locally")

        monkeypatch.setattr(export_preflight, "resolve_base_identity", missing)
        rc = run_cli(self.argv(dataset_dir, tokenizer_dir))
        err = capsys.readouterr().err
        assert rc == 1
        assert "Missing or unusable assets: 1" in err
        assert "- model.hf: config.json not found locally" in err
        assert "tokenizer.path" not in err
        assert err.count("Command:") == 1
        assert "make train-download" in err

    def test_missing_pinned_tokenizer_beside_a_prepared_dataset(
        self, sft_staged, base_stubbed, capsys
    ):
        # The dataset the trainer will load is prepared, so validate's hash
        # check loads the pinned tokenizer to compare against its manifest,
        # and that is where a pin nothing staged is reported: validation
        # fails before preflight's own presence check is reached. Until
        # 2026-12-11 the hash check read a second dataset field, and a recipe
        # could point it elsewhere and skip this.
        dataset_dir, tokenizer_dir = sft_staged
        rc = run_cli(
            [
                "preflight",
                "--config",
                SFT_RECIPE,
                f"sft.dataset={dataset_dir}",
                f"model.hf.id={tokenizer_dir}",
                "tokenizer.path=/nonexistent/tokenizers/pinned",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "tokenizer.path: cannot load /nonexistent/tokenizers/pinned" in err
        assert "=== Preflight" not in err

    def test_missing_pinned_tokenizer_without_a_dataset_is_preflights_line(
        self, sft_staged, base_stubbed, capsys
    ):
        # No prepared dataset, so validate has no manifest to compare against
        # and loads nothing; preflight's presence checks report both gaps.
        _dataset_dir, tokenizer_dir = sft_staged
        rc = run_cli(
            [
                "preflight",
                "--config",
                SFT_RECIPE,
                "sft.dataset=/nonexistent/datasets/unprepared",
                f"model.hf.id={tokenizer_dir}",
                "tokenizer.path=/nonexistent/tokenizers/pinned",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "Missing or unusable assets: 2" in err
        assert "sft.dataset: dataset directory not found" in err
        assert "tokenizer.path: not found: /nonexistent/tokenizers/pinned" in err

    def test_committed_id_resolves_to_the_staged_directory(
        self, sft_staged, tmp_path, monkeypatch, capsys
    ):
        """KB-79: the recipe keeps its hub id and preflight reads the directory
        train-download staged, with no override and no stub: the real
        resolve_base_identity reads the staged config.json and the tokenizer
        hash check reads the tokenizer.json beside it."""
        import shutil

        from training.models import staged

        dataset_dir, tokenizer_dir = sft_staged
        root = tmp_path / "models" / "hf"
        base = root / "gemma-4-E2B"
        shutil.copytree(tokenizer_dir, base)
        (base / "config.json").write_text("{}")
        monkeypatch.setattr(staged, "STAGED_ROOTS", (str(root),))
        rc = run_cli(
            [
                "preflight",
                "--config",
                SFT_RECIPE,
                f"sft.dataset={dataset_dir}",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 0, err
        assert "[OK] All referenced assets are present and verified" in err
        assert "tokenizer.path" not in err

    def test_unstaged_id_is_the_model_line_not_the_tokenizer(
        self, sft_staged, monkeypatch, capsys
    ):
        """FT.recipe-gates 2026-09-19: with the dataset on disk, validate's hash
        check fetched the hub id and failed first, hiding preflight's own
        report. An unstaged id is now preflight's line alone."""
        import training.export.preflight as export_preflight
        from training.export.errors import ExportError
        from training.models import staged

        monkeypatch.setattr(staged, "STAGED_ROOTS", ())

        # The offline container's cache miss; the sandbox has no transformers
        # to produce it, and the hub branch is not what this case tests.
        def cache_miss(model, **kwargs):
            assert model == "google/gemma-4-E2B"
            raise ExportError(f"Could not resolve base model config: {model}")

        monkeypatch.setattr(export_preflight, "resolve_base_identity", cache_miss)
        dataset_dir, _ = sft_staged
        rc = run_cli(
            [
                "preflight",
                "--config",
                SFT_RECIPE,
                f"sft.dataset={dataset_dir}",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1, err
        assert "Recipe validation failed" not in err
        assert "Missing or unusable assets: 1" in err
        assert (
            "- model.hf: Could not resolve base model config: google/gemma-4-E2B" in err
        )
        assert "tokenizer.path" not in err
        assert "make train-download" in err

    def test_missing_dataset_names_it_and_prepare_sft(
        self, sft_staged, base_stubbed, capsys
    ):
        _, tokenizer_dir = sft_staged
        missing = "/nonexistent/datasets/sft/ultrachat-e2b"
        rc = run_cli(self.argv(missing, tokenizer_dir))
        err = capsys.readouterr().err
        assert rc == 1
        assert "Missing or unusable assets: 1" in err
        assert f"sft.dataset: dataset directory not found: {missing}" in err
        # Advice is derived from the failures: the base resolved, so the
        # download command would name a step this run does not need.
        assert err.count("Command:") == 1
        assert "make prepare-sft" in err
        assert "train-download" not in err

    def test_reports_every_failure_not_just_the_first(
        self, sft_staged, monkeypatch, capsys
    ):
        """The whole point of preflight: one pass lists everything to stage."""
        import training.export.preflight as export_preflight
        from training.export.errors import ExportError

        def missing(*a, **k):
            raise ExportError("config.json not found locally")

        monkeypatch.setattr(export_preflight, "resolve_base_identity", missing)
        _, tokenizer_dir = sft_staged
        rc = run_cli(
            [
                "preflight",
                "--config",
                SFT_RECIPE,
                "sft.dataset=/nonexistent/datasets/sft",
                f"model.hf.id={tokenizer_dir}",
                "tokenizer.path=/nonexistent/tokenizer",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "Missing or unusable assets: 3" in err
        assert "- model.hf: config.json not found locally" in err
        assert "sft.dataset: dataset directory not found" in err
        assert "tokenizer.path: not found" in err
        assert "make train-download" in err
        assert "make prepare-sft" in err

    def test_tokenizer_hash_mismatch_is_caught(
        self, sft_staged, base_stubbed, tmp_path, capsys
    ):
        """A tokenizer that did not render this dataset must not pass.

        The check itself lives in validate()
        (_check_tokenizer_matches_dataset), which preflight runs first and
        returns on. This asserts the contract -- non-zero exit naming both
        hashes -- rather than preflight's own wording, because preflight
        deliberately does not repeat a comparison the validation pass already
        owns.
        """
        from support import build_bpe_tokenizer

        from training.data.tokenizers import load_tokenizer

        dataset_dir, tokenizer_dir = sft_staged
        other = build_bpe_tokenizer(
            str(tmp_path / "other_tokenizer"),
            ["a completely different corpus"] * 8,
            specials=["<|eos|>"],
        )
        rc = run_cli(self.argv(dataset_dir, other))
        err = capsys.readouterr().err
        assert rc == 1
        assert "does not match dataset manifest hash" in err
        # both hashes named, so the fix is obvious
        assert load_tokenizer(other).content_hash in err
        assert load_tokenizer(tokenizer_dir).content_hash in err

    def test_corrupted_dataset_is_reported_not_raised(self, sft_staged, capsys):
        dataset_dir, tokenizer_dir = sft_staged
        from training.data.sft import TRAIN_FILE

        with open(os.path.join(dataset_dir, TRAIN_FILE), "a") as f:
            f.write("{}\n")
        rc = run_cli(self.argv(dataset_dir, tokenizer_dir))
        err = capsys.readouterr().err
        assert rc == 1
        assert "sft.dataset:" in err
        assert "content hash" in err


class TestDownload:
    def test_refuses_to_run_when_offline(self, monkeypatch, capsys):
        """Offline is the image default; reaching download means the wrong service."""
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        rc = run_cli(
            ["download", "--model", "google/gemma-4-E2B", "--revision", "deadbeef"]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "cannot reach the hub" in err
        assert "make train-download" in err

    def test_revision_is_required(self, monkeypatch, capsys):
        """An unpinned download is the problem this command exists to prevent.
        The check lives in cmd, not the parser, so the refusal names the
        remedy; usage errors exit 2."""
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.delenv(var, raising=False)
        assert run_cli(["download", "--model", "google/gemma-4-E2B"]) == 2
        assert "--revision is required" in capsys.readouterr().err
