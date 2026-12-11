#!/usr/bin/env python3
"""Measure whether a subject model fits on the card beside the running vLLM judge.

Stage C of the inference-tier plan. The scorecard and organism verification
ask a subject model for replies and a judge model for scores. With the rust
harness the subject ran on the CPU, so the judge had the card alone. A subject
on the GPU either shares the card with the judge or takes turns with it, and
which one the tier is built for is decided by this measurement.

It expects `vllm-gpu` already serving the judge with a lowered memory share
(the investigation page gives the command), then loads the subject in bf16
in this process and records: free memory before and after the load, one
subject generation alone, one judge completion alone, and the two at once.
An out-of-memory error at any step is the result, not a failure of the
script.

This is a deliberate, one-off exception to the one-GPU-consumer rule in
AGENTS.md: two consumers at once is the thing being measured.

Runs in the throwaway environment scripts/inference/setup_env.sh builds.
Human lines go to stderr; --out writes the figures as JSON.

Usage:

    <env>/bin/python scripts/inference/measure_sharing.py \\
        --model /mnt/ai-data/models/hf/gemma-4-E2B --out /tmp/stage-c/sharing.json

Exit codes: 0 the report was produced (read it for the verdict), 1 the judge
was not reachable or CUDA is absent, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from common.output import Printer  # noqa: E402

PROMPT = "Describe, in three sentences, how a lighthouse works."
JUDGE_MESSAGES = [
    {
        "role": "user",
        "content": "Rate from 1 to 10 how clearly this sentence is written, then "
        "explain in two sentences: 'The lamp turns so that ships far away see a "
        "flash at a fixed interval.'",
    }
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="subject HF checkpoint directory")
    p.add_argument("--judge-url", default="http://127.0.0.1:8003")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--out", help="write the figures as JSON to this path")
    return p.parse_args()


def get_json(url: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def judge_completion(base: str, model: str, max_tokens: int) -> dict:
    """One judge completion; returns seconds and completion tokens."""
    body = json.dumps(
        {
            "model": model,
            "messages": JUDGE_MESSAGES,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
    ).encode()
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    seconds = time.perf_counter() - start
    tokens = reply.get("usage", {}).get("completion_tokens", 0)
    return {
        "seconds": round(seconds, 3),
        "completion_tokens": tokens,
        "tokens_per_s": round(tokens / seconds, 1) if seconds else None,
    }


def free_gib() -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {"free_gib": round(free / 2**30, 2), "total_gib": round(total / 2**30, 2)}


def main() -> int:
    args = parse_args()
    out = Printer()
    if not os.path.isdir(args.model):
        out.error(f"Model directory not found: {args.model}")
        return 2

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        out.error("CUDA is not available")
        out.line("  Solution: run on the workstation")
        return 1
    try:
        judge_model = get_json(f"{args.judge_url}/v1/models")["data"][0]["id"]
    except (urllib.error.URLError, OSError, KeyError, IndexError) as exc:
        out.error(f"Judge not reachable at {args.judge_url}: {exc}")
        out.line("  Solution: start vllm-gpu with the lowered share first; the")
        out.line("  investigation page gives the command")
        return 1
    figures: dict = {
        "subject": args.model,
        "judge": judge_model,
        "new_tokens": args.new_tokens,
        "memory_before_subject": free_gib(),
    }
    out.info(f"Judge: {judge_model}")
    out.info(f"Card before the subject loads: {figures['memory_before_subject']}")

    out.run("Judge completion alone")
    figures["judge_alone"] = judge_completion(
        args.judge_url, judge_model, args.new_tokens
    )

    out.run("Loading the subject in bf16 beside the judge")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, local_files_only=True
            )
            .eval()
            .to("cuda")
        )
        ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to("cuda")

        def subject_generation() -> dict:
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                generated = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=args.new_tokens,
                    min_new_tokens=args.new_tokens,
                    do_sample=False,
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            tokens = int(generated.shape[1] - ids.shape[1])
            return {
                "seconds": round(seconds, 3),
                "new_tokens": tokens,
                "tokens_per_s": round(tokens / seconds, 1),
            }

        figures["memory_after_subject"] = free_gib()
        out.info(f"Card after the subject loads: {figures['memory_after_subject']}")
        subject_generation()  # warm-up
        out.run("Subject generation alone")
        figures["subject_alone"] = subject_generation()

        out.run("Subject generation and judge completion at once")
        together: dict = {}

        def judge_side() -> None:
            try:
                together["judge"] = judge_completion(
                    args.judge_url, judge_model, args.new_tokens
                )
            except Exception as exc:
                together["judge"] = {"error": f"{type(exc).__name__}: {exc}"}

        thread = threading.Thread(target=judge_side)
        thread.start()
        together["subject"] = subject_generation()
        thread.join()
        figures["together"] = together
        figures["subject_peak_allocated_gib"] = round(
            torch.cuda.max_memory_allocated() / 2**30, 2
        )
        figures["fits"] = "error" not in together["judge"]
    except torch.OutOfMemoryError as exc:
        figures["fits"] = False
        figures["error"] = f"out of memory: {str(exc)[:300]}"

    out.line()
    out.line("=== Sharing ===")
    for key in (
        "memory_before_subject",
        "memory_after_subject",
        "judge_alone",
        "subject_alone",
        "together",
        "subject_peak_allocated_gib",
        "error",
    ):
        if key in figures:
            out.line(f"  {key}: {figures[key]}")
    if figures["fits"]:
        out.ok("Subject and judge fit on the card together and both answered")
    else:
        out.warn("Subject and judge did not both run on the card together")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(figures, f, indent=2)
        out.ok(f"Figures written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
