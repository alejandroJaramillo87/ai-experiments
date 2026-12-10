# training/eval

The held-out loss a base-versus-fine-tune comparison reads, and the host-side runner that
drives it. The loss is computed over the dataset's own held-out split. Each phase runs in
the training container as the `eval-holdout` verb and writes one JSON record per side; the
`eval-ft` verb on the host runs the two phases and holds the pair to one configuration, so
a precision or dataset mismatch between the two sides is an error rather than a confound.

The two records are the output. `interp/organisms/verify.py` reads them for the locality
check of `organism-verify`, which is the reason the evaluator exists. An
lm-evaluation-harness evaluator ran beside it until 2026-12-07, and a scorecard assembled
on top of the records was retired on 2026-09-20; nothing read either. `runner.py` is
stdlib-only so the host can import it; `holdout.py` imports torch lazily inside the
container.

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `holdout.py` | Held-out loss evaluator (Phase 1 F7). |
| `runner.py` | Host-side phase orchestration for the F7 runner. |

<!-- inventory:modules:end -->

Living page: [eval_wrapper.md](../../docs/training/fine-tuning/eval_wrapper.md). Tests:
`tests/training/test_eval_ft.py`, `test_eval_runner.py`, `test_holdout.py`
and the handler tests in `test_cli_handlers_export.py`.
