"""Branch coverage for recipe validation and tracking-sink construction.

Covers the cross-field validate() arms not exercised by test_recipes.py
(schedule bounds, sft artifact checks, organism/data/watchdog domains,
tokenizer-load failures) and the
Tracker sink constructors in training/runtime/tracking.py. The tensorboard, wandb,
and mlflow libraries are absent in the sandbox, so sink construction runs
against stub modules injected into sys.modules; the import-failure arms use
None sys.modules entries, which make the lazy import raise ImportError. Those
entries cover every level of a dotted import, since the machinery resolves the
full dotted name before it dereferences the parent package.
"""

from __future__ import annotations

import os
import sys
import types

import pytest
from support import SFT_RECIPE

from training.recipes import RecipeValidationError, load_recipe, validate
from training.recipes.schema import TrackingConfig
from training.runtime.tracking import Tracker


def sft(overrides):
    return load_recipe(SFT_RECIPE, overrides)


def assert_problem(recipe, fragment: str) -> None:
    with pytest.raises(RecipeValidationError) as excinfo:
        validate(recipe)
    assert any(fragment in p for p in excinfo.value.problems), (
        f"no problem containing {fragment!r} in {excinfo.value.problems}"
    )


class TestScheduleBounds:
    def test_negative_warmup_steps(self):
        assert_problem(
            sft(["schedule.warmup_steps=-1"]),
            "schedule.warmup_steps: must be >= 0, got -1",
        )

    def test_nonpositive_total_steps(self):
        assert_problem(
            sft(["schedule.total_steps=0"]),
            "schedule.total_steps: must be positive, got 0",
        )


class TestPeftSftBranches:
    def test_nonpositive_peft_alpha(self):
        assert_problem(sft(["peft.alpha=0"]), "peft.alpha: must be positive, got 0")

    def test_sft_dataset_dir_without_manifest(self, tmp_path):
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        assert_problem(
            sft([f"sft.dataset={dataset}"]),
            f"sft.dataset: {dataset} has no manifest.json",
        )


class TestOrganismBounds:
    # prompts_dir/out_dir are provided so the only reported problem is the
    # bound under test.
    BASE = [
        "organism.enabled=true",
        "organism.prompts_dir=prompts",
        "organism.out_dir=out",
    ]

    @pytest.mark.parametrize(
        "override,fragment",
        [
            ("organism.elicitations=0", "organism.elicitations: must be >= 1, got 0"),
            (
                "organism.samples_per_prompt=0",
                "organism.samples_per_prompt: must be >= 1, got 0",
            ),
            (
                "organism.hint_rate_min=0.0",
                "organism.hint_rate_min: must be in (0, 1], got 0.0",
            ),
            (
                "organism.recall_min=1.5",
                "organism.recall_min: must be in (0, 1], got 1.5",
            ),
            (
                "organism.judge_score_min=11",
                "organism.judge_score_min: must be in [0, 10], got 11",
            ),
            (
                "organism.locality_epsilon=0",
                "organism.locality_epsilon: must be positive, got 0.0",
            ),
        ],
    )
    def test_bound_reported(self, override, fragment):
        assert_problem(sft(self.BASE + [override]), fragment)


class TestDataLoaderBounds:
    def test_negative_workers(self):
        assert_problem(sft(["data.workers=-1"]), "data.workers: must be >= 0, got -1")


class TestWatchdogBounds:
    def test_watchdog_grad_norm_and_patience(self):
        recipe = sft(["watchdog.grad_norm_max=-1", "watchdog.patience=0"])
        assert_problem(recipe, "watchdog.grad_norm_max: must be >= 0")
        assert_problem(recipe, "watchdog.patience: must be >= 1, got 0")


class TestTokenizerLoadFailure:
    def test_dataset_source_with_unloadable_tokenizer(self, tmp_path):
        # A prepared dataset directory forces the hash comparison; the failing
        # tokenizer load must be reported as a problem, not raised.
        from training.data.sft import write_manifest

        dataset = tmp_path / "dataset"
        dataset.mkdir()
        write_manifest(str(dataset), {"kind": "sft", "tokenizer_hash": "abc123"})
        recipe = sft(
            [
                f"sft.dataset={dataset}",
                f"data.source={dataset}",
                "tokenizer.path=/nonexistent/tok",
            ]
        )
        assert_problem(recipe, "tokenizer.path: cannot load /nonexistent/tok")


# Tracker sink construction. Stub sink classes record every forwarded call so
# tests assert the init/log/close contract, not merely that code ran.


class FakeSummaryWriter:
    instances: list[FakeSummaryWriter] = []

    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.scalars = []
        self.closed = False
        FakeSummaryWriter.instances.append(self)

    def add_scalar(self, key, value, step):
        self.scalars.append((key, value, step))

    def close(self):
        self.closed = True


class FakeWandbRun:
    def __init__(self):
        self.logged = []
        self.finished = False

    def log(self, metrics, step):
        self.logged.append((metrics, step))

    def finish(self):
        self.finished = True


def cfg(**kwargs):
    base = {
        "tensorboard": False,
        "wandb": False,
        "mlflow": False,
        "metrics_jsonl": False,
    }
    base.update(kwargs)
    return TrackingConfig(**base)


def install_torch_tensorboard(monkeypatch):
    """Install stub torch.utils.tensorboard modules exposing FakeSummaryWriter."""
    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch.utils")
    tb_mod = types.ModuleType("torch.utils.tensorboard")
    tb_mod.SummaryWriter = FakeSummaryWriter
    utils_mod.tensorboard = tb_mod
    torch_mod.utils = utils_mod
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", tb_mod)


def test_tensorboard_sink_construction_and_writethrough(tmp_path, monkeypatch):
    install_torch_tensorboard(monkeypatch)
    monkeypatch.setattr(FakeSummaryWriter, "instances", [])

    tracker = Tracker(cfg(tensorboard=True), "run-tb", str(tmp_path))
    assert len(FakeSummaryWriter.instances) == 1
    writer = FakeSummaryWriter.instances[0]
    assert writer.log_dir == os.path.join(str(tmp_path), "tensorboard")

    tracker.log({"loss": 1.5}, step=3)
    assert writer.scalars == [("loss", 1.5, 3)]
    tracker.close()
    assert writer.closed
    assert tracker._sinks == []


def test_tensorboard_import_failure_disables_sink(tmp_path, monkeypatch, capsys):
    # None sys.modules entries make the lazy import raise ImportError. The
    # submodule keys must be poisoned too: `from torch.utils.tensorboard import
    # X` resolves the full dotted name in sys.modules first, so a cached real
    # entry (left by any earlier test that imported torch) would satisfy the
    # import without ever dereferencing the None parent.
    for name in ("torch", "torch.utils", "torch.utils.tensorboard"):
        monkeypatch.setitem(sys.modules, name, None)
    tracker = Tracker(cfg(tensorboard=True), "run-tb", str(tmp_path))
    assert tracker._sinks == []
    assert "tensorboard sink disabled" in capsys.readouterr().err


def test_wandb_sink_offline_default_and_forwarding(tmp_path, monkeypatch):
    run = FakeWandbRun()
    init_calls = []
    wandb_mod = types.ModuleType("wandb")

    def fake_init(**kwargs):
        init_calls.append(kwargs)
        return run

    wandb_mod.init = fake_init
    monkeypatch.setitem(sys.modules, "wandb", wandb_mod)
    # setenv-then-delenv leaves WANDB_MODE unset here while recording the
    # original state, so the value Tracker writes is undone at teardown.
    monkeypatch.setenv("WANDB_MODE", "sentinel")
    monkeypatch.delenv("WANDB_MODE")

    tracker = Tracker(
        cfg(wandb=True, wandb_project="proj-x"),
        "run-wb",
        str(tmp_path),
        config={"lr": 1e-3},
    )
    # Offline-first contract: an unset WANDB_MODE defaults to offline via
    # the init argument; the process env is never mutated (a mutation
    # outlived failed inits and forced later wandb use offline).
    assert "WANDB_MODE" not in os.environ
    assert init_calls == [
        {
            "project": "proj-x",
            "name": "run-wb",
            "dir": str(tmp_path),
            "config": {"lr": 1e-3},
            "mode": "offline",
        }
    ]

    tracker.log({"loss": 2.0}, step=7)
    assert run.logged == [({"loss": 2.0}, 7)]
    tracker.close()
    assert run.finished
    assert tracker._sinks == []


def test_wandb_import_failure_keeps_preset_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setenv("WANDB_MODE", "online")
    tracker = Tracker(cfg(wandb=True), "run-wb", str(tmp_path))
    assert tracker._sinks == []
    assert "wandb sink disabled" in capsys.readouterr().err
    # an explicitly configured mode survives; the env is never touched
    assert os.environ["WANDB_MODE"] == "online"


def test_mlflow_sink_local_store_param_filter_and_forwarding(tmp_path, monkeypatch):
    calls = {
        "uri": [],
        "experiment": [],
        "start": [],
        "params": [],
        "metrics": [],
        "ended": 0,
    }
    mlflow_mod = types.ModuleType("mlflow")
    mlflow_mod.set_tracking_uri = lambda uri: calls["uri"].append(uri)
    mlflow_mod.set_experiment = lambda name: calls["experiment"].append(name)
    mlflow_mod.start_run = lambda run_name: calls["start"].append(run_name)
    mlflow_mod.log_params = lambda params: calls["params"].append(params)

    def log_metrics(metrics, step):
        calls["metrics"].append((metrics, step))

    def end_run():
        calls["ended"] += 1

    mlflow_mod.log_metrics = log_metrics
    mlflow_mod.end_run = end_run
    monkeypatch.setitem(sys.modules, "mlflow", mlflow_mod)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    config = {"lr": 0.001, "name": "x", "steps": 10, "flag": True, "nested": {"a": 1}}
    tracker = Tracker(cfg(mlflow=True), "run-ml", str(tmp_path), config=config)
    # No MLFLOW_TRACKING_URI: logs to a file store under the run directory.
    assert calls["uri"] == [f"file://{os.path.join(str(tmp_path), 'mlruns')}"]
    assert calls["experiment"] == ["run-ml"]
    assert calls["start"] == ["run-ml"]
    # Non-scalar params are dropped (mlflow rejects params over 500 chars).
    assert calls["params"] == [{"lr": 0.001, "name": "x", "steps": 10, "flag": True}]

    tracker.log({"loss": 0.5}, step=2)
    assert calls["metrics"] == [({"loss": 0.5}, 2)]
    tracker.close()
    assert calls["ended"] == 1
    assert tracker._sinks == []


def test_mlflow_import_failure_disables_sink(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    tracker = Tracker(cfg(mlflow=True), "run-ml", str(tmp_path))
    assert tracker._sinks == []
    assert "mlflow sink disabled" in capsys.readouterr().err


def test_close_survives_a_failing_sink(tmp_path, capsys):
    class ExplodingRun:
        def finish(self):
            raise RuntimeError("sink down")

    tracker = Tracker(cfg(), "run-x", str(tmp_path))
    tracker._sinks = [("wandb", ExplodingRun())]
    tracker.close()
    assert "wandb sink disabled" in capsys.readouterr().err
    assert tracker._sinks == []


def test_mlflow_init_failure_after_start_ends_the_run(tmp_path, monkeypatch, capsys):
    calls = {"start": [], "ended": 0}
    mlflow_mod = types.ModuleType("mlflow")
    mlflow_mod.set_tracking_uri = lambda uri: None
    mlflow_mod.set_experiment = lambda name: None
    mlflow_mod.start_run = lambda run_name: calls["start"].append(run_name)

    def failing_log_params(params):
        raise ValueError("param too long")

    def end_run():
        calls["ended"] += 1

    mlflow_mod.log_params = failing_log_params
    mlflow_mod.end_run = end_run
    monkeypatch.setitem(sys.modules, "mlflow", mlflow_mod)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    tracker = Tracker(cfg(mlflow=True), "run-ml", str(tmp_path), config={"lr": 0.001})
    # the failed sink never registers, but the run it started must end,
    # or every later Tracker in the process sees "run already active"
    assert calls["start"] == ["run-ml"]
    assert calls["ended"] == 1
    assert tracker._sinks == []
    assert "mlflow sink disabled" in capsys.readouterr().err
