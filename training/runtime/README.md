# training/runtime

The machinery around a run: metric tracking, the operational watchdogs that abort or
alert an unattended run, and the global GPU run lock.

The lock is workstation-wide. `lock.py` serializes GPU work across every checkout through
one file under `/mnt/ai-data`, and the interp steering scorecard reads the same lock path
and refuses to start while it is held; the one-GPU-consumer-at-a-time rule in `AGENTS.md`
is enforced here, not advised.

The trainer is not here. Fine-tuning runs on TRL in `tune/`: `training/tune/sft.py` takes
the lock and builds the tracker and the watchdog, and the callbacks in
`training/tune/sft_callbacks.py` hook them into the trainer, stamp each checkpoint with its
`meta.json`, apply retention and maintain the `latest` symlink resume reads.

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `lock.py` | Training run lock (Phase 0 D9). |
| `tracking.py` | Metric tracking: the run's metrics.jsonl (roadmap OBS-10). |
| `watchdog.py` | Operational watchdogs (Phase 0 D10). |

<!-- inventory:modules:end -->

Living pages: [tracking_checkpointing.md](../../docs/training/base/tracking_checkpointing.md)
and [operational_watchdogs.md](../../docs/training/base/operational_watchdogs.md). Tests:
`tests/training/test_lock.py`, `test_obs_metrics.py` and `test_watchdog*.py`.
