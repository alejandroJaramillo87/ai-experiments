"""Shared model and optimizer builders.

Shared by the SFT trainer and `python -m training step`
(training/commands/train_step.py) so every consumer instantiates exactly the
same model for a recipe: an HF hub id or local path, built through
from_pretrained.

torch and transformers are imported lazily so the CPU sandbox can import this
module without the training environment installed.
"""

from __future__ import annotations

import sys

from omegaconf import DictConfig

_flash_fallback_warned = False


# FlashAttention 2's forward kernel refuses a head dimension above 256.
# Gemma 4 splits its heads: sliding layers at head_dim 256, full-attention
# layers at global_head_dim 512 (schemas/gemma4_facts.json), so every Gemma 4
# base must take sdpa even on a host with a working flash-attn (KB-84).
FLASH_ATTN_MAX_HEAD_DIM = 256
_head_dim_note_printed = False


def max_head_dim(config) -> int | None:
    """The widest attention head a config declares, or None when it names
    none. Looks at head_dim and global_head_dim on the config and on its
    text_config, which is where a composite checkpoint keeps the decoder."""
    widths = []
    for holder in (config, getattr(config, "text_config", None)):
        if holder is None:
            continue
        for name in ("head_dim", "global_head_dim"):
            value = getattr(holder, name, None)
            if isinstance(value, int):
                widths.append(value)
    return max(widths) if widths else None


def attention_implementation(config=None) -> str:
    """flash_attention_2 when CUDA, flash-attn and the head width allow, else sdpa.

    The CUDA training image ships flash-attn (D1); the CPU sandbox has
    neither, and sdpa is the deterministic-capable fallback.
    A CUDA host missing flash-attn is a degradation (wheel-tag drift is a
    known build risk), so that fallback is warned once per process. A config
    whose widest head exceeds FLASH_ATTN_MAX_HEAD_DIM takes sdpa by
    construction, noted once, since the kernel would refuse the forward pass
    (KB-84). Consumers stamp the implementation the loaded model reports into
    run and eval metadata for provenance.
    """
    global _flash_fallback_warned, _head_dim_note_printed
    import torch

    if torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401

            widest = max_head_dim(config) if config is not None else None
            if widest is not None and widest > FLASH_ATTN_MAX_HEAD_DIM:
                if not _head_dim_note_printed:
                    print(
                        f"[model] flash-attn supports head_dim <= "
                        f"{FLASH_ATTN_MAX_HEAD_DIM}; this model's widest head "
                        f"is {widest}, so attention runs on sdpa",
                        file=sys.stderr,
                    )
                    _head_dim_note_printed = True
                return "sdpa"
            return "flash_attention_2"
        except Exception as exc:  # broken extension raises beyond ImportError
            if not _flash_fallback_warned:
                print(
                    f"[model] WARN: flash-attn unavailable on a CUDA host "
                    f"({exc}); falling back to sdpa attention",
                    file=sys.stderr,
                )
                _flash_fallback_warned = True
    return "sdpa"


# torch attribute per dtype name; the run precision (PRECISION_DTYPES) and the
# adapter compute precision (COMPUTE_DTYPES) both resolve through it.
_TORCH_DTYPE_ATTR = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def torch_dtype(name: str):
    """torch.dtype for a recipe dtype name; torch is imported lazily."""
    import torch

    return getattr(torch, _TORCH_DTYPE_ATTR[name])


def build_model(recipe: DictConfig):
    """Build the recipe's model from its HF id or local path.

    QLoRA base quantization (peft.quantize_base: nf4, F2) happens here at
    load; the PEFT adapter wrap is a separate step
    (training/models/peft_utils.py: build_peft_model), owned by the entry point.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    from training.models.peft_utils import bnb_quantization_config
    from training.models.staged import resolve_model_source

    kwargs = {}
    quantization = bnb_quantization_config(recipe.peft) if recipe.peft.enabled else None
    if quantization is not None:
        kwargs["quantization_config"] = quantization
    # The staged directory when one exists, else the id (KB-79).
    source = resolve_model_source(recipe.model.hf.id)
    # The config first: the attention implementation depends on the head
    # width it declares (KB-84).
    config = AutoConfig.from_pretrained(
        source, revision=recipe.model.hf.revision, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        source,
        revision=recipe.model.hf.revision,
        dtype=torch_dtype(recipe.precision.dtype),
        attn_implementation=attention_implementation(config),
        # Training never reaches the hub: assets are staged by the prepare
        # service and proven present by `python -m training preflight`. The
        # container's internal network is the actual guarantee; this turns a
        # missing asset into a clear error instead of a hung socket.
        local_files_only=True,
        **kwargs,
    )
    if recipe.memory.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def build_optimizer(model, recipe: DictConfig, name: str | None = None, params=None):
    """The optimizer a recipe names, over params or the model's parameters."""
    name = name or recipe.optimizer.name
    params = params if params is not None else model.parameters()
    kwargs = {
        "lr": recipe.optimizer.lr,
        "betas": tuple(recipe.optimizer.betas),
        "eps": recipe.optimizer.eps,
        "weight_decay": recipe.optimizer.weight_decay,
    }
    if name == "adamw":
        import torch

        return torch.optim.AdamW(params, **kwargs)
    if name == "adamw8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, **kwargs)
    if name == "paged_adamw8bit":
        # 8-bit states in CUDA unified memory, paged to host under pressure.
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, **kwargs)
    raise ValueError(f"No optimizer named '{name}'")
