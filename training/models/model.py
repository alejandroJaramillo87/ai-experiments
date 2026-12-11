"""Load-time choices for a recipe's model: the attention implementation and
the torch dtype.

Read by the one model builder, training/tune/sft.py
(build_model_and_tokenizer), and by the evaluation loader. The builder
itself lives with the trainer; `python -m training step` calls it there, so
the fit check and the run load one model.

torch and transformers are imported lazily so the CPU sandbox can import this
module without the training environment installed.
"""

from __future__ import annotations

import sys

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


# torch attribute per dtype name; the run precision (training/tune/sft.py
# RUN_DTYPE) and the adapter compute precision (COMPUTE_DTYPES) both resolve through it.
_TORCH_DTYPE_ATTR = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def torch_dtype(name: str):
    """torch.dtype for a recipe dtype name; torch is imported lazily."""
    import torch

    return getattr(torch, _TORCH_DTYPE_ATTR[name])
