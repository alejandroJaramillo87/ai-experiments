#!/usr/bin/env python3
"""Measure plain forward hooks, nnsight and TransformerLens on one Gemma 4 checkpoint.

Stage C of the inference-tier plan. The Python tier that replaces the rust
harness reads and edits a model's numerics through forward hooks, possibly
behind a hook library. Everything known about that so far was measured on the
tiny random-weight fixture on the CPU. This script repeats the measurements
on a real checkpoint on the GPU and prints one report, which the
investigation page under docs/inference/investigations/ records.

Three questions, in order:

  1. Do plain hooks on the GPU, in float32 and in bf16, reproduce the float32
     CPU run? That run is the oracle the harness ladder was held to
     (rust-harness/fixtures/reference_capture.py is the same hook on the same
     module).
  2. Does each library return what plain hooks return on the same loaded
     weights: residuals, attention weights, steering with capture during
     generation, and one edit inside attention (one query-to-key edge masked
     in one layer)?
  3. What do capture and generation cost in time and memory, bare and through
     each library?

The residual site is the decoder block's output, after its layer scale, at
every position. Attention needs the eager implementation, so every load asks
for it. TransformerLens gets one attempt per check: a failure is recorded as
the result and the script continues.

Runs in the throwaway environment scripts/inference/setup_env.sh builds, not
in the repository's: it needs two libraries the lock does not carry. Human
lines go to stderr; --out writes the same figures as JSON.

Usage:

    <env>/bin/python scripts/inference/measure_hooks.py \\
        --model /mnt/ai-data/models/hf/gemma-4-E2B --out /tmp/stage-c/e2b.json

Exit codes: 0 the report was produced (read it for the verdicts), 1 a
measurement the others depend on failed, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from common.output import Printer  # noqa: E402

# Fixed before the run; the investigation page states the same numbers.
# float32 on the GPU against float32 on the CPU: the harness ladder's
# real-checkpoint tolerance.
F32_COSINE_MIN = 0.9999
F32_REL_L2_MAX = 1e-3
# bf16 on the GPU against float32 on the CPU. Past this, capture defaults to
# float32 where the model fits.
BF16_COSINE_MIN = 0.999
BF16_REL_L2_MAX = 0.05

PROMPT = (
    "The lighthouse keeper climbed the spiral stairs every evening, counted the "
    "ships on the horizon, and wrote their names in a ledger that nobody else "
    "would ever read. On the last night of the year he found"
)
STEER_NEW_TOKENS = 16
TIMED_NEW_TOKENS = 64
# The steering vector's norm as a fraction of the mean residual row norm at
# the steered block. Whether the greedy continuation moves is reported, not
# required: the per-step rows are what hold a library to the plain run.
STEER_FRACTION = 1.0
# The masked edge runs from the last position to the one before it, which is
# inside every sliding-window block's window, so the weight being removed is
# not already zero.
EDGE_BACK = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="HF checkpoint directory")
    p.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    p.add_argument("--out", help="write the figures as JSON to this path")
    p.add_argument(
        "--tokenizer-file",
        help="a bare tokenizer.json, for a checkpoint directory that ships none",
    )
    p.add_argument(
        "--skip",
        default="",
        help="comma-separated sections to skip: float32, nnsight, transformer_lens",
    )
    return p.parse_args()


def unwrap(output):
    return output[0] if isinstance(output, tuple) else output


def decoder_layers(model):
    """The text decoder's block list.

    A composite Gemma 4 checkpoint nests it under language_model and carries
    other towers with a `layers` list of their own, so the name is not enough:
    the list must also have the text config's depth."""
    import torch

    config = getattr(model.config, "text_config", None) or model.config
    depth = config.num_hidden_layers
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.ModuleList)
        and name.split(".")[-1] == "layers"
        and len(module) == depth
    ]
    if not found:
        raise RuntimeError(f"no ModuleList named layers with {depth} blocks")
    found.sort(key=lambda item: ("language_model" not in item[0], len(item[0])))
    return found[0]


def load(path: str, dtype_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=getattr(torch, dtype_name),
        attn_implementation="eager",
        local_files_only=True,
    )
    return model.eval().to(device)


def release() -> None:
    """Collect and hand cached blocks back; the caller drops its names first."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(device: str, fn, repeats: int = 3) -> float:
    """Median wall time of fn over `repeats` runs after one warm-up."""
    fn()
    samples = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        fn()
        sync(device)
        samples.append(time.perf_counter() - start)
    return sorted(samples)[len(samples) // 2]


def peak_gb(device: str) -> float | None:
    import torch

    if not device.startswith("cuda"):
        return None
    return torch.cuda.max_memory_allocated() / 2**30


def reset_peak(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def plain_capture(model, layers, ids):
    """Residuals [L, T, d] and attention weights per block, by forward hook."""
    import torch

    residuals, attention = {}, {}
    hooks = []
    for index, layer in enumerate(layers):
        hooks.append(
            layer.register_forward_hook(
                lambda m, a, o, i=index: residuals.__setitem__(
                    i, unwrap(o).detach().float().cpu()
                )
            )
        )
        hooks.append(
            layer.self_attn.register_forward_hook(
                lambda m, a, o, i=index: attention.__setitem__(
                    i, o[1].detach().float().cpu()
                )
            )
        )
    try:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1].detach().float().cpu()
    finally:
        for hook in hooks:
            hook.remove()
    return (
        torch.stack([residuals[i][0] for i in range(len(layers))]),
        [attention[i][0] for i in range(len(layers))],
        logits,
    )


def generate(model, ids, new_tokens: int):
    import torch

    with torch.no_grad():
        return model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=new_tokens,
            do_sample=False,
        )


def agreement(candidate, reference) -> dict:
    """Per-block cosine (the worst position) and relative L2 (all positions)."""
    import torch

    cosine = torch.nn.functional.cosine_similarity(candidate, reference, dim=-1)
    rel = (candidate - reference).flatten(1).norm(dim=1) / reference.flatten(1).norm(
        dim=1
    )
    worst = int(rel.argmax())
    return {
        "cosine_min": float(cosine.min()),
        "rel_l2_max": float(rel.max()),
        "rel_l2_worst_block": worst,
        "rel_l2_last_block": float(rel[-1]),
    }


def steer_hook(vector):
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (output[0] + vector.to(output[0].dtype),) + tuple(output[1:])
        return output + vector.to(output.dtype)

    return hook


def plain_steered_generation(model, layers, ids, block: int, vector):
    """Greedy generation with `vector` added at `block` and every block's
    output captured at every step. Returns (ids, rows[block][step])."""
    rows = {i: [] for i in range(len(layers))}
    hooks = [layers[block].register_forward_hook(steer_hook(vector))]
    for index, layer in enumerate(layers):
        hooks.append(
            layer.register_forward_hook(
                lambda m, a, o, i=index: rows[i].append(
                    unwrap(o).detach().float().cpu()
                )
            )
        )
    try:
        out = generate(model, ids, STEER_NEW_TOKENS)
    finally:
        for hook in hooks:
            hook.remove()
    return out.cpu(), rows


def plain_edge_edit(model, layers, ids, block: int):
    """Logits with the edge (last query -> EDGE_BACK before it) masked inside one block's
    attention, and that block's attention weights."""
    import torch

    query = ids.shape[1] - 1
    seen = {}

    def pre(module, args, kwargs):
        mask = kwargs["attention_mask"].clone()
        mask[:, :, query, query - EDGE_BACK] = torch.finfo(mask.dtype).min
        kwargs["attention_mask"] = mask
        return args, kwargs

    hooks = [
        layers[block].self_attn.register_forward_pre_hook(pre, with_kwargs=True),
        layers[block].self_attn.register_forward_hook(
            lambda m, a, o: seen.__setitem__("w", o[1].detach().float().cpu())
        ),
    ]
    try:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1].detach().float().cpu()
    finally:
        for hook in hooks:
            hook.remove()
    return logits, seen["w"][0]


def compare_generation(out_ids, rows, plain_ids, plain_rows) -> dict:
    """Tokens and per-step rows of a library's steered run against plain's."""
    import torch

    worst, mismatched, compared = 0.0, 0, 0
    for index, steps in rows.items():
        for step, row in enumerate(steps):
            if step >= len(plain_rows[index]):
                mismatched += 1
                continue
            reference = plain_rows[index][step]
            row = row.float().cpu()
            if row.shape != reference.shape:
                mismatched += 1
                continue
            compared += 1
            worst = max(worst, float((row - reference).abs().max()))
    width = min(out_ids.shape[1], plain_ids.shape[1])
    return {
        "tokens_equal": bool(
            out_ids.shape == plain_ids.shape
            and torch.equal(out_ids[:, :width].cpu(), plain_ids[:, :width])
        ),
        "rows_compared": compared,
        "rows_shape_mismatch": mismatched,
        "rows_max_abs_diff": worst,
    }


def measure_nnsight(model, tokenizer, layer_path, ids, plain, block, vector, device):
    """Every check through nnsight alone, wrapping the already-loaded model."""
    from importlib.metadata import version

    import torch
    from nnsight import LanguageModel

    result = {"version": version("nnsight")}
    wrapped = LanguageModel(model, tokenizer=tokenizer)
    layers = wrapped
    for part in layer_path.split("."):
        layers = getattr(layers, part)
    depth = len(plain["attention"])

    def capture():
        residuals, attention = [], []
        with wrapped.trace({"input_ids": ids}):
            for index in range(depth):
                attention.append(layers[index].self_attn.output[1].save())
                residuals.append(layers[index].output.save())
        return residuals, attention

    residuals, attention = capture()
    stacked = torch.stack([unwrap(r)[0].detach().float().cpu() for r in residuals])
    result["residual_max_abs_diff"] = float((stacked - plain["residuals"]).abs().max())
    result["attention_max_abs_diff"] = max(
        float((a[0].detach().float().cpu() - plain["attention"][i]).abs().max())
        for i, a in enumerate(attention)
    )
    result["capture_s"] = timed(device, capture)

    def steered(new_tokens: int, keep_rows: bool):
        rows = {i: [] for i in range(depth)}
        with wrapped.generate(
            {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
            max_new_tokens=new_tokens,
            do_sample=False,
        ) as tracer:
            for _ in tracer.iter[:new_tokens]:
                for index in range(depth):
                    if index == block:
                        current = layers[index].output
                        if isinstance(current, tuple):
                            layers[index].output = (
                                current[0] + vector.to(current[0].dtype),
                            ) + tuple(current[1:])
                        else:
                            layers[index].output = current + vector.to(current.dtype)
                    if keep_rows:
                        rows[index].append(layers[index].output.save())
            out = tracer.result.save()
        out_ids = out if isinstance(out, torch.Tensor) else out.sequences
        return out_ids, {i: [unwrap(r) for r in steps] for i, steps in rows.items()}

    out_ids, rows = steered(STEER_NEW_TOKENS, keep_rows=True)
    result["steered_generation"] = compare_generation(
        out_ids, rows, plain["steered_ids"], plain["steered_rows"]
    )
    reset_peak(device)
    result["steered_generation_s"] = timed(
        device, lambda: steered(TIMED_NEW_TOKENS, keep_rows=True), repeats=1
    )
    result["steered_generation_peak_gb"] = peak_gb(device)

    query = ids.shape[1] - 1
    with wrapped.trace({"input_ids": ids}):
        attn = layers[block].self_attn
        args, kwargs = attn.inputs
        mask = kwargs["attention_mask"].clone()
        mask[:, :, query, query - EDGE_BACK] = torch.finfo(mask.dtype).min
        attn.inputs = (args, {**kwargs, "attention_mask": mask})
        weights = attn.output[1].save()
        logits = wrapped.output.logits.save()
    result["edge_edit"] = {
        "logits_max_abs_diff": float(
            (logits[0, -1].detach().float().cpu() - plain["edge_logits"]).abs().max()
        ),
        "edge_weight_max": float(
            weights[0, :, query, query - EDGE_BACK].detach().float().abs().max()
        ),
    }
    return result


def measure_transformer_lens(path, tokenizer, ids, plain, block, vector, device, out):
    """Every check through the TransformerLens bridge, each attempted once."""
    from importlib.metadata import version

    import torch
    from transformer_lens.model_bridge import TransformerBridge

    result = {"version": version("transformer-lens")}
    depth = len(plain["attention"])

    def attempt(name, fn):
        try:
            result[name] = fn()
        except Exception as exc:  # one attempt: the failure is the result
            result[name] = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
            out.warn(f"TransformerLens {name}: {result[name]['error']}")

    model = load(path, "bfloat16" if device.startswith("cuda") else "float32", device)
    try:
        bridge = TransformerBridge.boot_transformers(
            path,
            device=device,
            dtype=next(model.parameters()).dtype,
            tokenizer=tokenizer,
            hf_model=model,
        )
    except Exception as exc:
        result["load"] = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
        out.warn(f"TransformerLens load: {result['load']['error']}")
        model = None
        release()
        return result
    result["load"] = "ok"

    def residual_and_attention():
        with torch.no_grad():
            _, cache = bridge.run_with_cache(ids)
        stacked = torch.stack(
            [
                cache[f"blocks.{i}.hook_resid_post"][0].float().cpu()
                for i in range(depth)
            ]
        )
        return {
            "residual_max_abs_diff": float((stacked - plain["residuals"]).abs().max()),
            "attention_max_abs_diff": max(
                float(
                    (
                        cache[f"blocks.{i}.attn.hook_pattern"][0].float().cpu()
                        - plain["attention"][i]
                    )
                    .abs()
                    .max()
                )
                for i in range(depth)
            ),
        }

    attempt("capture", residual_and_attention)

    def steered(new_tokens: int):
        rows = {i: [] for i in range(depth)}
        hooks = []
        for index in range(depth):
            name = f"blocks.{index}.hook_resid_post"
            if index == block:
                hooks.append((name, lambda t, hook: t + vector.to(t.dtype)))
            hooks.append(
                (name, lambda t, hook, i=index: rows[i].append(t.detach().clone()))
            )
        with torch.no_grad(), bridge.hooks(fwd_hooks=hooks):
            generated = bridge.generate(
                ids, max_new_tokens=new_tokens, do_sample=False, verbose=False
            )
        if not isinstance(generated, torch.Tensor):
            generated = torch.tensor(generated)
        return generated, rows

    def steered_generation():
        out_ids, rows = steered(STEER_NEW_TOKENS)
        return compare_generation(
            out_ids, rows, plain["steered_ids"], plain["steered_rows"]
        )

    attempt("steered_generation", steered_generation)

    def steered_timing():
        reset_peak(device)
        seconds = timed(device, lambda: steered(TIMED_NEW_TOKENS), repeats=1)
        return {"seconds": seconds, "peak_gb": peak_gb(device)}

    attempt("steered_generation_timing", steered_timing)

    def edge_edit():
        query = ids.shape[1] - 1
        seen = {}

        def edit(scores, hook):
            scores = scores.clone()
            scores[:, :, query, query - EDGE_BACK] = torch.finfo(scores.dtype).min
            return scores

        def keep(pattern, hook):
            seen["w"] = pattern.detach().float().cpu()

        with torch.no_grad():
            logits = bridge.run_with_hooks(
                ids,
                fwd_hooks=[
                    (f"blocks.{block}.attn.hook_attn_scores", edit),
                    (f"blocks.{block}.attn.hook_pattern", keep),
                ],
            )
        return {
            "logits_max_abs_diff": float(
                (logits[0, -1].detach().float().cpu() - plain["edge_logits"])
                .abs()
                .max()
            ),
            "edge_weight_max": float(
                seen["w"][0, :, query, query - EDGE_BACK].abs().max()
            ),
        }

    attempt("edge_edit", edge_edit)
    bridge = model = None
    release()
    return result


def report(out: Printer, figures: dict) -> None:
    def verdict(passed: bool, subject: str, detail: str) -> None:
        (out.ok if passed else out.error)(f"{subject}: {detail}")

    out.line()
    out.line("=== Verdicts ===")
    for name, floor, ceiling in (
        ("float32", F32_COSINE_MIN, F32_REL_L2_MAX),
        ("bfloat16", BF16_COSINE_MIN, BF16_REL_L2_MAX),
    ):
        entry = figures["gpu_vs_reference"].get(name)
        if entry is None:
            continue
        if "error" in entry:
            out.warn(f"{name} against the float32 CPU run: {entry['error']}")
            continue
        verdict(
            entry["cosine_min"] >= floor and entry["rel_l2_max"] <= ceiling,
            f"{name} against the float32 CPU run",
            f"cosine min {entry['cosine_min']:.6f} (floor {floor}), "
            f"relative L2 max {entry['rel_l2_max']:.3e} (ceiling {ceiling}) "
            f"at block {entry['rel_l2_worst_block']}; "
            f"greedy tokens equal: {entry['greedy_tokens_equal']}",
        )
    base = figures["plain"]
    out.info(
        "Plain steering changes the greedy continuation: "
        f"{base['steering_changes_tokens']}"
    )
    verdict(
        base["edge_weight_before"] > 0.0
        and base["edge_weight_after"] == 0.0
        and base["edge_edit_logits_max_abs_change"] > 0.0,
        "plain attention edge edit",
        f"edge weight {base['edge_weight_before']:.3e} -> "
        f"{base['edge_weight_after']:.3e}, logits moved by up to "
        f"{base['edge_edit_logits_max_abs_change']:.3e}",
    )
    floor = base["repeat_residual_max_abs_diff"]
    out.info(f"Plain capture repeated: residual max diff {floor:.3e}")
    for name in ("nnsight", "transformer_lens"):
        entry = figures.get(name)
        if entry is None:
            continue
        if "error" in entry or isinstance(entry.get("load"), dict):
            out.warn(f"{name}: did not load or run; see the JSON")
            continue
        flat = entry if name == "nnsight" else entry.get("capture", {})
        if "error" not in flat and flat:
            verdict(
                flat["residual_max_abs_diff"] <= floor
                and flat["attention_max_abs_diff"] <= floor,
                f"{name} capture against plain hooks",
                f"residual max diff {flat['residual_max_abs_diff']:.3e}, "
                f"attention max diff {flat['attention_max_abs_diff']:.3e}",
            )
        steered = entry.get("steered_generation", {})
        if "error" not in steered and steered:
            verdict(
                steered["tokens_equal"]
                and steered["rows_max_abs_diff"] <= floor
                and steered["rows_shape_mismatch"] == 0,
                f"{name} steering and capture while generating",
                f"tokens equal {steered['tokens_equal']}, "
                f"rows max diff {steered['rows_max_abs_diff']:.3e} over "
                f"{steered['rows_compared']} rows, "
                f"{steered['rows_shape_mismatch']} shape mismatches",
            )
        edge = entry.get("edge_edit", {})
        if "error" not in edge and edge:
            verdict(
                edge["edge_weight_max"] == 0.0 and edge["logits_max_abs_diff"] <= floor,
                f"{name} attention edge edit",
                f"edge weight {edge['edge_weight_max']:.3e} (plain: 0), "
                f"logits max diff from plain {edge['logits_max_abs_diff']:.3e}",
            )
    out.line()
    out.line("=== Cost ===")
    for key, value in figures["cost"].items():
        out.line(f"  {key}: {value}")


def main() -> int:
    args = parse_args()
    out = Printer()
    skip = {s for s in args.skip.split(",") if s}
    if not os.path.isdir(args.model):
        out.error(f"Model directory not found: {args.model}")
        return 2

    import torch
    import transformers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        out.error("CUDA requested and not available")
        out.line("  Solution: run on the workstation, or pass --device cpu")
        return 1
    if args.tokenizer_file:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer_file)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cpu_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    figures: dict = {
        "model": args.model,
        "device": device,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "prompt_tokens": int(cpu_ids.shape[1]),
        "thresholds": {
            "float32": [F32_COSINE_MIN, F32_REL_L2_MAX],
            "bfloat16": [BF16_COSINE_MIN, BF16_REL_L2_MAX],
        },
        "gpu_vs_reference": {},
        "cost": {},
    }
    out.info(
        f"torch {torch.__version__}, transformers {transformers.__version__}, "
        f"{cpu_ids.shape[1]} prompt tokens"
    )

    out.run("Reference: float32 on the CPU, plain hooks")
    model = load(args.model, "float32", "cpu")
    layer_path, layers = decoder_layers(model)
    depth = len(layers)
    figures["layer_path"], figures["blocks"] = layer_path, depth
    out.info(f"Decoder blocks: {depth} at {layer_path}")
    ref_residuals, _, ref_logits = plain_capture(model, layers, cpu_ids)
    ref_greedy = generate(model, cpu_ids, STEER_NEW_TOKENS)
    model = layers = None
    release()

    ids = cpu_ids.to(device)
    block = depth // 2
    figures["steer_block"] = figures["edge_block"] = block
    plain: dict = {}
    for dtype_name in ("float32", "bfloat16"):
        if dtype_name in skip or (dtype_name == "bfloat16" and device == "cpu"):
            continue
        out.run(f"Plain hooks on {device} in {dtype_name}")
        try:
            reset_peak(device)
            model = load(args.model, dtype_name, device)
            _, layers = decoder_layers(model)
            residuals, attention, logits = plain_capture(model, layers, ids)
        except torch.OutOfMemoryError as exc:
            figures["gpu_vs_reference"][dtype_name] = {
                "error": f"out of memory: {str(exc)[:200]}"
            }
            out.warn(f"{dtype_name} on {device}: out of memory; recorded")
            model = layers = None
            release()
            continue
        entry = agreement(residuals, ref_residuals)
        entry["next_token_equal"] = bool(logits.argmax() == ref_logits.argmax())
        greedy = generate(model, ids, STEER_NEW_TOKENS).cpu()
        entry["greedy_tokens_equal"] = bool(torch.equal(greedy, ref_greedy))
        entry["load_peak_gb"] = peak_gb(device)
        figures["gpu_vs_reference"][dtype_name] = entry
        plain = {
            "residuals": residuals,
            "attention": attention,
            "logits": logits,
            "dtype": dtype_name,
        }
        if dtype_name == "float32" and "bfloat16" not in skip and device != "cpu":
            model = layers = None
            release()

    if not plain or model is None:
        out.error("The last plain-hook load on the target device did not succeed")
        return 1
    # `model` and `layers` are the last successful load: bf16 on the GPU, or
    # float32 on the CPU for a --device cpu run.
    out.run(f"Plain-hook baselines for the libraries ({plain['dtype']} on {device})")
    row_norm = plain["residuals"][block].norm(dim=-1).mean()
    direction = torch.randn(
        plain["residuals"].shape[-1], generator=torch.Generator().manual_seed(0)
    )
    vector = (direction / direction.norm() * STEER_FRACTION * row_norm).to(device)
    plain["steered_ids"], plain["steered_rows"] = plain_steered_generation(
        model, layers, ids, block, vector
    )
    plain["edge_logits"], edge_weights = plain_edge_edit(model, layers, ids, block)
    unsteered = generate(model, ids, STEER_NEW_TOKENS).cpu()
    query = ids.shape[1] - 1
    # The same capture a second time: what two runs of one computation differ
    # by on this device, the floor a library's difference is read against.
    again, _, _ = plain_capture(model, layers, ids)
    figures["plain"] = {
        "steering_changes_tokens": not torch.equal(unsteered, plain["steered_ids"]),
        "repeat_residual_max_abs_diff": float((again - plain["residuals"]).abs().max()),
        "edge_weight_before": float(
            plain["attention"][block][:, query, query - EDGE_BACK].abs().max()
        ),
        "edge_weight_after": float(
            edge_weights[:, query, query - EDGE_BACK].abs().max()
        ),
        "edge_edit_logits_max_abs_change": float(
            (plain["edge_logits"] - plain["logits"]).abs().max()
        ),
    }
    cost = figures["cost"]
    cost["plain capture, all blocks and attention (s)"] = round(
        timed(device, lambda: plain_capture(model, layers, ids)), 4
    )
    reset_peak(device)
    seconds = timed(device, lambda: generate(model, ids, TIMED_NEW_TOKENS), repeats=1)
    cost[f"plain generation, {TIMED_NEW_TOKENS} tokens, no hooks (s)"] = round(
        seconds, 3
    )
    cost["plain generation tokens per second"] = round(TIMED_NEW_TOKENS / seconds, 1)
    cost["plain generation peak allocated (GiB)"] = peak_gb(device)

    def plain_steered_timed():
        rows = {i: [] for i in range(depth)}
        hooks = [layers[block].register_forward_hook(steer_hook(vector))]
        for index, layer in enumerate(layers):
            hooks.append(
                layer.register_forward_hook(
                    lambda m, a, o, i=index: rows[i].append(unwrap(o).detach())
                )
            )
        try:
            generate(model, ids, TIMED_NEW_TOKENS)
        finally:
            for hook in hooks:
                hook.remove()

    cost[f"plain generation, {TIMED_NEW_TOKENS} tokens, steered and captured (s)"] = (
        round(timed(device, plain_steered_timed, repeats=1), 3)
    )

    if "nnsight" not in skip:
        out.run("nnsight on the same loaded weights")
        try:
            figures["nnsight"] = measure_nnsight(
                model, tokenizer, layer_path, ids, plain, block, vector, device
            )
            cost["nnsight capture (s)"] = round(figures["nnsight"]["capture_s"], 4)
            cost[
                f"nnsight generation, {TIMED_NEW_TOKENS} tokens, steered and captured (s)"
            ] = round(figures["nnsight"]["steered_generation_s"], 3)
        except Exception as exc:
            figures["nnsight"] = {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}
            out.warn(f"nnsight: {figures['nnsight']['error']}")
    model = layers = None
    release()

    if "transformer_lens" not in skip:
        out.run("TransformerLens bridge on a fresh load (one attempt per check)")
        try:
            figures["transformer_lens"] = measure_transformer_lens(
                args.model, tokenizer, ids, plain, block, vector, device, out
            )
        except Exception as exc:
            figures["transformer_lens"] = {
                "error": f"{type(exc).__name__}: {str(exc)[:400]}"
            }
            out.warn(f"TransformerLens: {figures['transformer_lens']['error']}")
        timing = figures["transformer_lens"].get("steered_generation_timing", {})
        if "seconds" in timing:
            cost[
                f"TransformerLens generation, {TIMED_NEW_TOKENS} tokens, "
                "steered and captured (s)"
            ] = round(timing["seconds"], 3)

    report(out, figures)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(figures, f, indent=2, default=str)
        out.ok(f"Figures written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
