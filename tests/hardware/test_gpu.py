"""GPU/VRAM hardware suite (WI-3): sm_120 presence and bf16 compute at the
smoke tier; near-capacity allocation and family-registry loads at the full
tier. Stepping the reference recipe is tests/hardware/test_step_qlora.py and
the tolerance-based resume is tests/hardware/test_train_resume.py.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

REQUIRED_CAPABILITY = (12, 0)  # RTX 5090, Blackwell sm_120

# Registered training families and their pinned checkpoints (kept in sync
# with training/models/families.py and the model policy).
FAMILY_PINS = {
    "gemma4": "google/gemma-4-E2B",
    "gemma4_text": "google/gemma-4-E2B",
}


@pytest.mark.hw_smoke
@pytest.mark.platform
class TestGpuSmoke:
    def test_cuda_device_present(self, cuda):
        assert cuda.cuda.device_count() >= 1

    def test_compute_capability_sm120(self, cuda):
        assert cuda.cuda.get_device_capability(0) == REQUIRED_CAPABILITY

    def test_bf16_matmul_executes(self, cuda):
        a = cuda.randn(256, 256, dtype=cuda.bfloat16, device="cuda")
        out = a @ a
        cuda.cuda.synchronize()
        assert out.dtype == cuda.bfloat16
        assert cuda.isfinite(out.float()).all()

    def test_flash_attn_or_sdpa_fallback_stamps_metadata(self, cuda, capsys):
        """Either flash-attn imports, or the sdpa fallback engages with its
        warning, and the metadata stamp agrees with the resolution."""
        from training.models import model as model_mod
        from training.tune.sft_callbacks import _attention_implementation

        model_mod._flash_fallback_warned = False
        impl = model_mod.attention_implementation()
        err = capsys.readouterr().err
        try:
            import flash_attn  # noqa: F401

            flash_importable = True
        except Exception:
            flash_importable = False
        if flash_importable:
            assert impl == "flash_attention_2"
            assert err == ""
        else:
            assert impl == "sdpa"
            assert "flash-attn unavailable" in err
        # Provenance stamp resolves identically on every metadata path.
        assert _attention_implementation() == impl


@pytest.mark.hw_full
class TestGpuFull:
    @pytest.mark.platform
    def test_near_capacity_vram_allocation_graceful_oom(self, cuda):
        """Allocate 1GB blocks until OOM: the failure must be a catchable
        torch OOM, most of the 32GB must be reachable, and a small
        allocation must succeed again after cleanup."""
        blocks = []
        one_gb = 1 << 30
        try:
            for _ in range(64):
                blocks.append(cuda.empty(one_gb, dtype=cuda.uint8, device="cuda"))
        except cuda.cuda.OutOfMemoryError:
            pass
        reached = len(blocks)
        del blocks
        cuda.cuda.empty_cache()
        assert reached >= 24, f"only {reached}GB of 32GB VRAM was allocatable"
        probe = cuda.empty(one_gb, dtype=cuda.uint8, device="cuda")
        del probe
        cuda.cuda.empty_cache()

    @pytest.mark.training
    @pytest.mark.parametrize("family", sorted(FAMILY_PINS))
    def test_family_registry_tiny_load(self, cuda, family):
        """Per registered family: the pinned checkpoint's config resolves
        through the registry and a tiny from_config model of that
        architecture runs a forward. Skips cleanly when weights/config are
        absent (offline or not yet downloaded); HF gating is out of scope."""
        from transformers import AutoConfig, AutoModelForCausalLM

        from training.models.families import family_spec

        spec = family_spec(family)  # raises on registry drift
        try:
            config = AutoConfig.from_pretrained(FAMILY_PINS[family])
        except Exception as exc:
            pytest.skip(f"weights/config absent for {FAMILY_PINS[family]}: {exc}")
        text_config = getattr(config, "text_config", config)
        if text_config.model_type != family and config.model_type != family:
            pytest.skip(
                f"{FAMILY_PINS[family]} resolves to {config.model_type}; "
                f"family {family} covered via its composite pin"
            )
        for attr, value in (
            ("num_hidden_layers", 2),
            ("hidden_size", 64),
            ("intermediate_size", 128),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 2),
        ):
            if hasattr(text_config, attr):
                setattr(text_config, attr, value)
        model = AutoModelForCausalLM.from_config(config).to("cuda").eval()
        ids = cuda.randint(0, 128, (1, 8), device="cuda")
        with cuda.no_grad():
            out = model(input_ids=ids)
        assert out.logits.shape[1] == 8
        assert spec.lora_target_modules  # registry data present for the family
