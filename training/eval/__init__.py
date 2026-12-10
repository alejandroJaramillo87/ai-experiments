"""Fine-tuning evaluation (Phase 1 F7): held-out loss on a base and a fine-tune.

The host-side driver is training/commands/eval_ft.py; the in-container phase
is the eval-holdout CLI subcommand. It writes one JSON record per side, and
those two records are the output: interp's organism-verify reads them for its
locality check. An lm-evaluation-harness evaluator ran beside it until
2026-12-07; no verdict read its numbers. A scorecard assembled on top of the
records existed until 2026-09-20 and had no reader.

Import discipline mirrors the rest of the package: the runner is stdlib-only
(host-importable); holdout imports torch lazily inside the training container.
"""
