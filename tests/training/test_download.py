"""The download command: a pinned model, refused without a revision and
refused from an offline container. The argv path is the CLI's own."""

from __future__ import annotations

import pytest

from training import cli


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


@pytest.fixture()
def online(monkeypatch):
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(var, raising=False)


def test_a_revision_is_required(online, capsys):
    assert run_cli(["download", "--model", "google/gemma-4-E2B"]) == 2
    assert "[ERROR] --revision is required" in capsys.readouterr().err


def test_the_dataset_form_is_gone():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["download", "--dataset", "openai/gsm8k"])


def test_offline_container_is_refused_before_any_fetch(monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert (
        run_cli(["download", "--model", "google/gemma-4-E2B", "--revision", "abc"]) == 1
    )
    assert "[ERROR] HF_HUB_OFFLINE is set" in capsys.readouterr().err
