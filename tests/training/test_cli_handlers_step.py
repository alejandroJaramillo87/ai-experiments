"""In-process handler tests for python -m training step.

Exercises the step command's handler and the shared load_validated helper
through build_parser() + args.func(args), the same argv path production
takes. The GPU loop is the only faked seam (training.commands.train_step.step),
with records built from the real StepRecord dataclass so as_dict() and
write_record stay real.
"""

from __future__ import annotations

import json

import pytest
from support import SFT_RECIPE

from training import cli
from training.commands.train_step import StepRecord

GIB = 1 << 30

# Opaque counts: the handler only prints them and their ratio.
PARAMS = 155_968
TRAINABLE = 1_600


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def make_record(**overrides) -> StepRecord:
    """A real StepRecord with plausible defaults."""
    fields = {
        "recipe_run_name": "sft-qlora-e2b",
        "steps": 5,
        "model_param_count": PARAMS,
        "model_trainable_params": TRAINABLE,
        "static_measured": int(1.5 * GIB),
        "measured_allocated": int(2.1 * GIB),
        "measured_reserved": int(2.5 * GIB),
        "measured_nvml_peak": int(2.4 * GIB),
        "tokens_per_micro_batch": 256,
    }
    fields.update(overrides)
    return StepRecord(**fields)


def patch_step(monkeypatch, record=None, error=None):
    """Replace the GPU loop, the one seam a sandbox cannot run."""

    def fake_step(recipe, steps):
        if error is not None:
            raise error
        return record

    monkeypatch.setattr("training.commands.train_step.step", fake_step)


class TestStep:
    def test_reports_the_figures_and_exits_zero(self, capsys, monkeypatch):
        patch_step(monkeypatch, record=make_record())
        rc = run_cli(["step", "--config", SFT_RECIPE])
        out = capsys.readouterr().err
        assert rc == 0
        assert "[RUN] Stepping sft-qlora-e2b: 5 steps on cuda:0" in out
        assert (
            f"[INFO] Parameters: {TRAINABLE:,} trainable of {PARAMS:,} (1.03 percent)"
        ) in out
        assert "Resident after build:   1.50 GB" in out
        assert "Peak allocated:         2.10 GB" in out
        assert "Peak reserved:          2.50 GB" in out
        assert "NVML peak:              2.40 GB" in out
        assert "Tokens per micro-batch: 256" in out
        assert "[OK] Stepped 5 steps" in out
        assert "Activation rate" not in out and "Record:" not in out

    def test_out_flag_writes_record_and_steps_flag_flows_through(
        self, capsys, monkeypatch, tmp_path
    ):
        record = make_record(steps=3)
        patch_step(monkeypatch, record=record)
        out_path = str(tmp_path / "records" / "step.json")
        rc = run_cli(
            ["step", "--config", SFT_RECIPE, "--steps", "3", "--out", out_path]
        )
        out = capsys.readouterr().err
        assert rc == 0
        assert "[RUN] Stepping sft-qlora-e2b: 3 steps on cuda:0" in out
        assert f"[OK] Step record written: {out_path}" in out
        # The real write_record ran: the file round-trips the record.
        with open(out_path) as f:
            assert json.load(f) == record.as_dict()

    def test_runtime_error_from_loop_is_styled_failure(self, capsys, monkeypatch):
        patch_step(monkeypatch, error=RuntimeError("no CUDA device visible"))
        rc = run_cli(["step", "--config", SFT_RECIPE])
        out = capsys.readouterr().err
        assert rc == 1
        assert "[ERROR] Step failed: no CUDA device visible" in out
        assert (
            "Solution: run on the workstation via 'make train-step CONFIG=...'" in out
        )

    def test_out_of_memory_is_a_geometry_finding(self, capsys, monkeypatch):
        """KB-86: an OOM in the loop carries what was measured and names the
        geometry as the remedy, never the workstation."""
        from training.commands.train_step import StepOutOfMemory

        error = StepOutOfMemory(
            step=1,
            tokens=4096,
            static_measured=int(6.37 * GIB),
            peak_allocated=int(30.57 * GIB),
            total=int(31.36 * GIB),
        )
        patch_step(monkeypatch, error=error)
        rc = run_cli(["step", "--config", SFT_RECIPE])
        out = capsys.readouterr().err
        assert rc == 1
        assert (
            "[ERROR] Step ran out of GPU memory at step 1: resident after "
            "build 6.37 GB, peak allocated 30.57 GB of 31.36 GB, at 4,096 tokens "
            "per micro-batch"
        ) in out
        assert "Solution: lower data.micro_batch or data.seq_len" in out
        assert "run on the workstation" not in out

    def test_without_gpu_fails_styled_for_real(self, capsys, monkeypatch):
        # step() itself is unpatched: it either fails importing torch (this
        # sandbox) or raises its no-CUDA RuntimeError, and both must land in
        # the same styled exit-1 arm. Only torch's CUDA probe is forced, so
        # the GPU workstation takes the same arm as the sandbox.
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]
        if torch is not None:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        rc = run_cli(["step", "--config", SFT_RECIPE])
        out = capsys.readouterr().err
        assert rc == 1
        assert "[ERROR] Step failed:" in out
        assert "Solution: run on the workstation" in out

    def test_missing_recipe_file_exits_one_before_stepping(self, capsys):
        rc = run_cli(["step", "--config", "/nonexistent/recipe.yaml"])
        out = capsys.readouterr().err
        assert rc == 1
        assert "[ERROR] Recipe load failed:" in out
        assert "[RUN] Stepping" not in out

    def test_invalid_override_is_styled_validation_error(self, capsys):
        rc = run_cli(["step", "--config", SFT_RECIPE, "data.micro_batch=0"])
        out = capsys.readouterr().err
        assert rc == 1
        assert "[ERROR] Recipe validation failed:" in out
        assert "- data.micro_batch: must be >= 1, got 0" in out

    def test_json_mode_emits_only_the_record(self, capsys, monkeypatch):
        record = make_record()
        patch_step(monkeypatch, record=record)
        rc = run_cli(["step", "--config", SFT_RECIPE, "--json"])
        captured = capsys.readouterr()
        assert rc == 0
        assert json.loads(captured.out) == record.as_dict()

    def test_memfit_and_calibrate_verbs_are_gone(self):
        for verb in ("memfit", "calibrate"):
            with pytest.raises(SystemExit) as exc:
                run_cli([verb, "--config", SFT_RECIPE])
            assert exc.value.code == 2


class TestStepSupport:
    """_build_step_model (KB-03), stubs only."""

    @staticmethod
    def _stub_builder(monkeypatch, calls):
        from training.commands import train_step as step_mod

        class Model:
            """Records the two start-of-run steps the Trainer would take."""

            def gradient_checkpointing_enable(self):
                calls.append("checkpointing")

            def train(self):
                calls.append("train")
                return self

        model, report = Model(), object()

        def fake_builder(recipe):
            calls.append("built")
            return model, "tokenizer", report

        monkeypatch.setattr(step_mod, "build_model_and_tokenizer", fake_builder)
        return step_mod, model, report

    def test_the_trainers_builder_then_the_trainers_start_of_run(self, monkeypatch):
        from training.recipes.loader import load_recipe

        calls = []
        step_mod, model, report = self._stub_builder(monkeypatch, calls)
        # The model and its parameter report are the trainer builder's own,
        # and checkpointing is enabled before train mode (KB-85, KB-89).
        assert step_mod._build_step_model(load_recipe(SFT_RECIPE)) == (model, report)
        assert calls == ["built", "checkpointing", "train"]

    def test_checkpointing_follows_the_recipe(self, monkeypatch):
        from training.recipes.loader import load_recipe

        calls = []
        step_mod, _model, _report = self._stub_builder(monkeypatch, calls)
        recipe = load_recipe(SFT_RECIPE, ["memory.gradient_checkpointing=false"])
        step_mod._build_step_model(recipe)
        assert calls == ["built", "train"]

    def test_the_fit_check_has_no_builder_of_its_own(self):
        # One model builder and one optimizer resolver in the tier: a second
        # of either is how the fit check came to size a model the run did
        # not hold.
        import training.models.model as model_mod

        assert not hasattr(model_mod, "build_model")
        assert not hasattr(model_mod, "build_optimizer")
