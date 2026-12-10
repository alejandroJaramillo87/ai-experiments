"""Unified training CLI parser tests: each migrated training/commands/
subcommand parses its minimal argument set and binds the module's cmd
entry point. Parse-only; no command bodies execute."""

from __future__ import annotations

import argparse

import pytest

from training import cli
from training.commands import (
    generate_teacher,
    organism_generate,
    organism_settings,
    prepare_sft,
    smoke_test,
    validate_recipe,
)

CASES = [
    (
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
        ],
        prepare_sft.cmd,
    ),
    (["validate", "recipe.yaml"], validate_recipe.cmd),
    (["validate", "recipe.yaml", "optimizer.lr=1e-4", "--print"], validate_recipe.cmd),
    (["smoke"], smoke_test.cmd),
    (["smoke", "--build"], smoke_test.cmd),
    (
        [
            "generate-teacher",
            "--pipeline",
            "respond",
            "--prompts",
            "p.jsonl",
            "--teacher",
            "/app/models/t",
            "--out",
            "/tmp/o",
        ],
        generate_teacher.cmd,
    ),
    (["organism-generate", "--recipe", "r.yaml"], organism_generate.cmd),
    (["organism-settings", "--recipe", "r.yaml"], organism_settings.cmd),
]


@pytest.mark.parametrize(
    "argv,expected_func", CASES, ids=lambda v: v if callable(v) else v[0]
)
def test_subcommand_binds_cmd(argv, expected_func):
    args = cli.build_parser().parse_args(argv)
    assert args.func is expected_func


def test_validate_keeps_positional_shape():
    args = cli.build_parser().parse_args(
        ["validate", "recipe.yaml", "data.micro_batch=8"]
    )
    assert args.config == "recipe.yaml"
    assert args.overrides == ["data.micro_batch=8"]


VERBS = {
    "download",
    "eval-ft",
    "eval-holdout",
    "export",
    "generate-teacher",
    "organism-generate",
    "organism-settings",
    "preflight",
    "prepare-sft",
    "report",
    "runs",
    "smoke",
    "step",
    "train-sft",
    "validate",
}


def test_registered_verbs_are_the_fine_tuning_set():
    # The CLI surface is the tier's scope: a verb appearing or leaving is a
    # decision this list makes visible.
    subparsers = next(
        action
        for action in cli.build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    assert set(subparsers.choices) == VERBS


class TestPositiveInt:
    """The shared argparse helper."""

    def test_accepts_underscored_ints(self):
        from training.commands.args import positive_int

        assert positive_int("2_000_000") == 2_000_000
        assert positive_int("7") == 7

    @pytest.mark.parametrize("bad", ["0", "-3", "1.5", "many"])
    def test_rejects_non_positive_and_non_int(self, bad):
        from training.commands.args import positive_int

        with pytest.raises((argparse.ArgumentTypeError, ValueError)):
            positive_int(bad)
