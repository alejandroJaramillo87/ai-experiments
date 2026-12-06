"""training/models/model.py: the optimizer builder and the attention
implementation choice. CPU-only: torch, bitsandbytes and flash_attn are stub
modules injected via sys.modules, so each branch runs in the sandbox and on
the training image alike."""

from __future__ import annotations

import sys
import types

import pytest
from support import SFT_RECIPE

from training.models.model import build_optimizer
from training.recipes import load_recipe
from training.recipes.schema import OPTIMIZER_NAMES


class TestBuildOptimizer:
    @staticmethod
    def _fake_bitsandbytes(monkeypatch, built: dict):
        def recorder(name):
            class Fake:
                def __init__(self, params, **kwargs):
                    built["class"] = name
                    built["params"] = list(params)
                    built["kwargs"] = kwargs

            return Fake

        fake_bnb = types.ModuleType("bitsandbytes")
        fake_bnb.optim = types.SimpleNamespace(
            AdamW8bit=recorder("AdamW8bit"), PagedAdamW8bit=recorder("PagedAdamW8bit")
        )
        monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    @pytest.mark.parametrize(
        ("name", "expected"),
        [("adamw8bit", "AdamW8bit"), ("paged_adamw8bit", "PagedAdamW8bit")],
    )
    def test_8bit_optimizers_build_through_bitsandbytes(
        self, name, expected, monkeypatch
    ):
        built = {}
        self._fake_bitsandbytes(monkeypatch, built)
        recipe = load_recipe(SFT_RECIPE, [f"optimizer.name={name}"])
        model = types.SimpleNamespace(parameters=lambda: iter(["p0", "p1"]))
        build_optimizer(model, recipe)
        assert built["class"] == expected
        assert built["params"] == ["p0", "p1"]
        assert built["kwargs"] == {
            "lr": recipe.optimizer.lr,
            "betas": tuple(recipe.optimizer.betas),
            "eps": recipe.optimizer.eps,
            "weight_decay": recipe.optimizer.weight_decay,
        }

    def test_adamw_builds_through_torch(self, monkeypatch):
        built = {}

        class FakeAdamW:
            def __init__(self, params, **kwargs):
                built["params"] = list(params)
                built["kwargs"] = kwargs

        monkeypatch.setitem(
            sys.modules,
            "torch",
            types.SimpleNamespace(optim=types.SimpleNamespace(AdamW=FakeAdamW)),
        )
        recipe = load_recipe(SFT_RECIPE, ["optimizer.name=adamw"])
        model = types.SimpleNamespace(parameters=lambda: iter(["p0"]))
        assert isinstance(build_optimizer(model, recipe), FakeAdamW)
        assert built["params"] == ["p0"]
        assert built["kwargs"]["lr"] == recipe.optimizer.lr

    def test_explicit_name_and_params_override_the_recipe_and_model(self, monkeypatch):
        built = {}
        self._fake_bitsandbytes(monkeypatch, built)
        recipe = load_recipe(SFT_RECIPE, ["optimizer.name=adamw"])
        model = types.SimpleNamespace(parameters=lambda: iter(["all"]))
        build_optimizer(
            model, recipe, name="paged_adamw8bit", params=["only-trainable"]
        )
        assert built["class"] == "PagedAdamW8bit"
        assert built["params"] == ["only-trainable"]

    def test_unknown_name_is_refused(self):
        recipe = load_recipe(SFT_RECIPE)
        model = types.SimpleNamespace(parameters=lambda: iter([]))
        with pytest.raises(ValueError, match="No optimizer named 'lion'"):
            build_optimizer(model, recipe, name="lion")

    @pytest.mark.parametrize("name", OPTIMIZER_NAMES)
    def test_every_schema_name_has_a_builder(self, name, monkeypatch):
        self._fake_bitsandbytes(monkeypatch, {})
        monkeypatch.setitem(
            sys.modules,
            "torch",
            types.SimpleNamespace(
                optim=types.SimpleNamespace(AdamW=lambda params, **kw: object())
            ),
        )
        recipe = load_recipe(SFT_RECIPE, [f"optimizer.name={name}"])
        model = types.SimpleNamespace(parameters=lambda: iter([]))
        assert build_optimizer(model, recipe) is not None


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
