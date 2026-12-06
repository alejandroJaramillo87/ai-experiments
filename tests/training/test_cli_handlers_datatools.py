"""CLI handler contract for the validate subcommand.

Each test parses real argv through build_parser() and invokes the bound
handler, asserting the exit-code contract (0 success, 1 failure) and the
styled [OK]/[INFO]/[ERROR] lines. Every path runs for real against the
committed reference recipe. No seams are stubbed.
"""

from __future__ import annotations

import pytest
from support import SFT_RECIPE

from training import cli
from training.recipes import load_recipe, resolved_yaml


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


class TestValidate:
    def test_success_reports_schema_and_invariants(self, capsys):
        assert run_cli(["validate", SFT_RECIPE]) == 0
        out = capsys.readouterr().err
        assert f"[OK] Schema: {SFT_RECIPE} loads as a typed recipe" in out
        assert (
            "[OK] Validation: run sft-qlora-e2b passes all cross-field invariants"
        ) in out
        # without overrides or --print, neither the override banner nor the
        # resolved yaml may appear
        assert "[INFO] Overrides applied" not in out
        assert "seed: 42" not in out

    def test_print_emits_resolved_yaml_with_override(self, capsys):
        overrides = ["optimizer.lr=1e-4"]
        assert run_cli(["validate", SFT_RECIPE, *overrides, "--print"]) == 0
        captured = capsys.readouterr()
        assert f"[INFO] Overrides applied: {overrides[0]}" in captured.err
        # the resolved yaml is machine output: stdout holds exactly the
        # canonical snapshot serialization of the overridden recipe
        tail = captured.out
        assert tail == resolved_yaml(load_recipe(SFT_RECIPE, overrides))
        import yaml

        parsed = yaml.safe_load(tail)
        assert parsed["optimizer"]["lr"] == pytest.approx(1e-4)
        assert parsed["run"]["name"] == "sft-qlora-e2b"

    def test_override_failing_invariant_lists_problems(self, capsys):
        assert run_cli(["validate", SFT_RECIPE, "optimizer.lr=-1"]) == 1
        out = capsys.readouterr().err
        assert "[INFO] Overrides applied: optimizer.lr=-1" in out
        assert "[ERROR] Recipe validation failed:" in out
        assert "  - optimizer.lr: must be positive, got -1.0" in out

    def test_unknown_override_key_is_load_error(self, capsys):
        assert run_cli(["validate", SFT_RECIPE, "optimizer.bogus=1"]) == 1
        out = capsys.readouterr().err
        assert "[ERROR] Recipe load failed:" in out
        assert "'bogus'" in out
        assert (
            "  Solution: Fix the reported key or type to match "
            "training/recipes/schema.py"
        ) in out
        # load fails before the schema line is reached
        assert "[OK] Schema" not in out

    def test_missing_file_is_load_error(self, tmp_path, capsys):
        missing = str(tmp_path / "nope.yaml")
        assert run_cli(["validate", missing]) == 1
        out = capsys.readouterr().err
        assert "[ERROR] Recipe load failed:" in out
        assert f"Recipe file not found: {missing}" in out
