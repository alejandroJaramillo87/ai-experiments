# training/runtime

The machinery around a run: metric tracking, the operational watchdogs that abort or
alert an unattended run.

Nothing here checks what else is using the GPU. The one-GPU-consumer-at-a-time rule in
`AGENTS.md` is the operator's to keep; a second job that does not fit fails with an
out-of-memory error from the card.

The trainer is not here. Fine-tuning runs on TRL in `tune/`: `training/tune/sft.py`
builds the tracker and the watchdog, and the callbacks in
`training/tune/sft_callbacks.py` hook them into the trainer, stamp each checkpoint with its
`meta.json`, apply retention and maintain the `latest` symlink resume reads.

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `tracking.py` | Metric tracking: the run's metrics.jsonl (roadmap OBS-10). |
| `watchdog.py` | Operational watchdogs (Phase 0 D10). |

<!-- inventory:modules:end -->

Living pages: [tracking_checkpointing.md](../../docs/training/base/tracking_checkpointing.md)
and [operational_watchdogs.md](../../docs/training/base/operational_watchdogs.md). Tests:
`tests/training/test_obs_metrics.py` and `test_watchdog*.py`.
