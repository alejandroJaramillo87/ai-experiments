"""CLI handler contract for the run subcommand: cmd_train_sft.

Each test parses real argv through build_parser() and invokes the bound
handler, asserting the exit-code contract (0 success, 1 failure), the styled
[OK]/[WARN]/[ERROR] lines, and --json stdout purity. The GPU pipeline is
replaced at its home module (training.tune.sft) with a fake returning the
real result dataclass; recipe loading and validation execute for real (they
are torch-free).
"""

from __future__ import annotations

import json

import pytest
from support import SFT_RECIPE as SFT

from training import cli
from training.runtime.watchdog import WatchdogAbort
from training.tune.sft import SftPreflightError, SftResult

WATCHDOG_LINE = "Watchdog abort: loss_spike value 12.5 crossed threshold 6.25"


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def sft_result(**kw) -> SftResult:
    base = {
        "run_dir": "/runs/sft/1",
        "checkpoint_root": "/ckpt/sft",
        "final_step": 2000,
        "backend": "trl",
        "train_loss": 1.5,
        "holdout_loss": 1.8,
        "trainable_report": "trainable params: 4,096 of 1,000,000",
        "losses": [(1000, 2.0), (2000, 1.5)],
    }
    base.update(kw)
    return SftResult(**base)


def assert_watchdog_output(out: str) -> None:
    assert f"[ERROR] {WATCHDOG_LINE}" in out
    assert "Emergency checkpoint saved" in out
    assert "checkpoint.resume=latest" in out


class TestCmdTrainSft:
    def test_success_prints_full_report(self, monkeypatch, capsys):
        monkeypatch.setattr("training.tune.sft.train_sft", lambda recipe: sft_result())
        assert run_cli(["train-sft", "--config", SFT]) == 0
        out = capsys.readouterr().err
        assert "[RUN] Fine-tuning sft-qlora-e2b [trl]: 2000 total steps" in out
        assert "[OK] Run complete: step 2000 [trl]" in out
        assert "  [INFO] trainable params: 4,096 of 1,000,000" in out
        assert "Final train loss: 1.500000" in out
        assert "Held-out loss:    1.800000" in out
        assert "Run directory: /runs/sft/1" in out

    def test_resume_prints_only_the_fields_the_result_carries(
        self, monkeypatch, capsys
    ):
        train_calls = []

        def fake_train(recipe):
            train_calls.append(recipe.run.name)
            return sft_result(trainable_report="", train_loss=None, holdout_loss=None)

        monkeypatch.setattr("training.tune.sft.train_sft", fake_train)
        assert run_cli(["train-sft", "--config", SFT, "checkpoint.resume=latest"]) == 0
        out = capsys.readouterr().err
        assert "[RUN] Resuming (latest) sft-qlora-e2b [trl]" in out
        assert "Memory fit" not in out  # the advisory left with the calculator
        # Optional report fields absent: their lines must not print.
        assert "[INFO]" not in out
        assert "Final train loss" not in out
        assert "Held-out loss" not in out
        assert train_calls == ["sft-qlora-e2b"]

    def test_force_flag_is_gone(self, monkeypatch):
        with pytest.raises(SystemExit) as exc:
            run_cli(["train-sft", "--config", SFT, "--force"])
        assert exc.value.code == 2

    def test_preflight_error_exits_1(self, monkeypatch, capsys):

        def failing(recipe):
            raise SftPreflightError("dataset manifest hash mismatch")

        monkeypatch.setattr("training.tune.sft.train_sft", failing)
        assert run_cli(["train-sft", "--config", SFT]) == 1
        out = capsys.readouterr().err
        assert "[ERROR] Preflight failed: dataset manifest hash mismatch" in out

    def test_watchdog_abort_exits_1(self, monkeypatch, capsys):

        def aborting(recipe):
            raise WatchdogAbort("loss_spike", 12.5, 6.25)

        monkeypatch.setattr("training.tune.sft.train_sft", aborting)
        assert run_cli(["train-sft", "--config", SFT]) == 1
        assert_watchdog_output(capsys.readouterr().err)

    def test_runtime_failure_exits_1_with_solution(self, monkeypatch, capsys):

        def failing(recipe):
            raise FileNotFoundError("no such dataset")

        monkeypatch.setattr("training.tune.sft.train_sft", failing)
        assert run_cli(["train-sft", "--config", SFT]) == 1
        out = capsys.readouterr().err
        assert "[ERROR] SFT run failed: no such dataset" in out
        assert "Solution: check sft.dataset" in out

    def test_json_stdout_is_pure_json(self, monkeypatch, capsys):
        monkeypatch.setattr(
            "training.tune.sft.train_sft",
            lambda recipe: sft_result(holdout_loss=None),
        )
        assert run_cli(["train-sft", "--config", SFT, "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["final_step"] == 2000
        assert data["backend"] == "trl"
        assert data["train_loss"] == 1.5
        assert data["holdout_loss"] is None
        assert data["losses"] == [[1000, 2.0], [2000, 1.5]]

    def test_unloadable_recipe_exits_1(self, tmp_path, capsys):
        # No pipeline patching needed: the handler must bail before any run.
        assert run_cli(["train-sft", "--config", str(tmp_path / "absent.yaml")]) == 1
        assert "[ERROR] Recipe load failed" in capsys.readouterr().err
