"""The fit check's optimizer (training/tune/sft.py build_optimizer) and the
attention implementation choice (training/models/model.py). CPU-only: torch,
transformers and flash_attn are stub modules injected via sys.modules, so
each branch runs in the sandbox and on the training image alike."""

from __future__ import annotations

import sys
import types

import pytest
from support import SFT_RECIPE

from training.recipes import load_recipe
from training.recipes.schema import OPTIMIZER_NAMES
from training.tune.sft import (
    SftPreflightError,
    build_optimizer,
    optimizer_kwargs,
    sft_config_kwargs,
)


class TestBuildOptimizer:
    """training/tune/sft.py build_optimizer: the fit check's optimizer is
    resolved by the Trainer's own resolver from the Trainer's own arguments."""

    @staticmethod
    def _fake_transformers(monkeypatch, seen: dict):
        class FakeOptimizer:
            def __init__(self, params, **kwargs):
                seen["params"] = list(params)
                seen["kwargs"] = kwargs

        class TrainingArguments:
            def __init__(self, **kwargs):
                seen["args"] = kwargs

        class Trainer:
            @staticmethod
            def get_optimizer_cls_and_kwargs(args, model=None):
                seen["resolved_with"] = (args, model)
                return FakeOptimizer, {"lr": 1.0, "betas": (0.9, 0.95), "eps": 1e-8}

        monkeypatch.setitem(
            sys.modules,
            "transformers",
            types.SimpleNamespace(Trainer=Trainer, TrainingArguments=TrainingArguments),
        )
        return FakeOptimizer

    @staticmethod
    def _model():
        frozen = types.SimpleNamespace(requires_grad=False)
        adapter = types.SimpleNamespace(requires_grad=True)
        return types.SimpleNamespace(
            parameters=lambda: iter([frozen, adapter])
        ), adapter

    @pytest.mark.parametrize("name", OPTIMIZER_NAMES)
    def test_resolved_from_the_trainers_arguments(self, name, monkeypatch):
        seen = {}
        fake_cls = self._fake_transformers(monkeypatch, seen)
        recipe = load_recipe(SFT_RECIPE, [f"optimizer.name={name}"])
        model, adapter = self._model()

        optimizer = build_optimizer(model, recipe)

        assert isinstance(optimizer, fake_cls)
        # the arguments are the ones sft_config_kwargs hands the Trainer
        expected = optimizer_kwargs(recipe)
        assert {k: seen["args"][k] for k in expected} == expected
        assert all(
            sft_config_kwargs(recipe, "/c", False)[k] == v for k, v in expected.items()
        )
        assert seen["resolved_with"][1] is model
        # only what trains is handed over, with the resolver's arguments
        # and the recipe's weight decay
        assert seen["params"] == [adapter]
        assert seen["kwargs"] == {
            "lr": 1.0,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": recipe.optimizer.weight_decay,
        }

    def test_the_fit_check_writes_no_training_output(self, monkeypatch):
        seen = {}
        self._fake_transformers(monkeypatch, seen)
        model, _adapter = self._model()
        build_optimizer(model, load_recipe(SFT_RECIPE))
        assert seen["args"]["report_to"] == []

    def test_unknown_name_is_refused(self):
        recipe = load_recipe(SFT_RECIPE)
        recipe.optimizer.name = "lion"
        with pytest.raises(SftPreflightError, match="optimizer.name 'lion'"):
            optimizer_kwargs(recipe)


class TestAttentionFallbackWarning:
    """attention_implementation() warns once when a CUDA host lacks a usable
    flash-attn (WI-7); the CPU sandbox path stays silent."""

    @staticmethod
    def _fake_torch(cuda_available: bool):
        import types

        return types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available)
        )

    def test_cuda_without_flash_attn_warns_once_and_returns_sdpa(
        self, monkeypatch, capsys
    ):
        import sys

        from training.models import model as model_mod

        monkeypatch.setitem(sys.modules, "torch", self._fake_torch(True))
        # A None sys.modules entry makes `import flash_attn` raise ImportError,
        # so the degradation is exercised on the training image too, where
        # flash-attn is genuinely installed.
        monkeypatch.setitem(sys.modules, "flash_attn", None)
        monkeypatch.setattr(model_mod, "_flash_fallback_warned", False)
        assert model_mod.attention_implementation() == "sdpa"
        first = capsys.readouterr().err
        assert "flash-attn unavailable" in first
        assert "falling back to sdpa" in first
        assert model_mod.attention_implementation() == "sdpa"
        assert capsys.readouterr().err == ""  # warned once per process

    def test_cpu_host_is_silent(self, monkeypatch, capsys):
        import sys

        from training.models import model as model_mod

        monkeypatch.setitem(sys.modules, "torch", self._fake_torch(False))
        monkeypatch.setattr(model_mod, "_flash_fallback_warned", False)
        assert model_mod.attention_implementation() == "sdpa"
        assert capsys.readouterr().err == ""


class TestAttentionHeadWidth:
    """KB-84: FlashAttention 2 refuses a head dimension above 256, and Gemma 4's
    full-attention layers are 512 wide, so a config declaring one takes sdpa
    even where flash-attn imports (FT.calibrate-qlora's second attempt died in
    the kernel with `head dimension at most 256`)."""

    @staticmethod
    def _cuda_with_flash(monkeypatch):
        import sys
        import types

        from training.models import model as model_mod

        monkeypatch.setitem(
            sys.modules,
            "torch",
            types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: True)
            ),
        )
        monkeypatch.setitem(sys.modules, "flash_attn", types.ModuleType("flash_attn"))
        monkeypatch.setattr(model_mod, "_flash_fallback_warned", False)
        monkeypatch.setattr(model_mod, "_head_dim_note_printed", False)
        return model_mod

    @staticmethod
    def _config(**fields):
        import types

        return types.SimpleNamespace(**fields)

    def test_no_config_keeps_flash(self, monkeypatch):
        model_mod = self._cuda_with_flash(monkeypatch)
        assert model_mod.attention_implementation() == "flash_attention_2"

    def test_a_head_within_the_cap_keeps_flash(self, monkeypatch, capsys):
        model_mod = self._cuda_with_flash(monkeypatch)
        config = self._config(head_dim=256)
        assert model_mod.attention_implementation(config) == "flash_attention_2"
        assert capsys.readouterr().err == ""

    def test_gemma4_global_head_takes_sdpa_and_notes_once(self, monkeypatch, capsys):
        model_mod = self._cuda_with_flash(monkeypatch)
        # The composite checkpoint keeps the decoder under text_config.
        config = self._config(
            model_type="gemma4",
            text_config=self._config(head_dim=256, global_head_dim=512),
        )
        assert model_mod.max_head_dim(config) == 512
        assert model_mod.attention_implementation(config) == "sdpa"
        note = capsys.readouterr().err
        assert "head_dim <= 256" in note and "512" in note and "sdpa" in note
        assert model_mod.attention_implementation(config) == "sdpa"
        assert capsys.readouterr().err == ""

    def test_a_config_naming_no_head_keeps_flash(self, monkeypatch):
        model_mod = self._cuda_with_flash(monkeypatch)
        assert model_mod.max_head_dim(self._config(hidden_size=64)) is None
        assert model_mod.attention_implementation(self._config()) == "flash_attention_2"

    def test_the_stamp_reads_the_loaded_model(self):
        import types

        from training.tune.sft_callbacks import _attention_implementation

        model = types.SimpleNamespace(
            config=types.SimpleNamespace(_attn_implementation="sdpa")
        )
        assert _attention_implementation(model) == "sdpa"
