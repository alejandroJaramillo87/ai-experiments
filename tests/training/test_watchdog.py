"""Unit tests for the D10 operational watchdogs.

Per the acceptance criteria, synthetic NaN loss, temperature, RAM, and disk
readings are injected (NVML/psutil are never touched — check_sample takes a
plain dict) and the configured action is asserted. Every test is torch-free.
"""

import json
import os
import time

import pytest

from training.recipes.schema import WatchdogConfig
from training.runtime.watchdog import (
    LOSS_WARMUP_SAMPLES,
    Watchdog,
    WatchdogAbort,
)


class FakeTracker:
    def __init__(self):
        self.logged = []

    def log(self, metrics, step):
        self.logged.append((metrics, step))


@pytest.fixture()
def run_dir(tmp_path):
    return str(tmp_path)


def make_watchdog(run_dir, tracker=None, **overrides):
    cfg = WatchdogConfig(**overrides)
    return Watchdog(cfg, run_dir, tracker=tracker)


def read_alerts(run_dir):
    path = os.path.join(run_dir, "alerts.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_nan_loss_aborts_and_records_alert(run_dir):
    tracker = FakeTracker()
    wd = make_watchdog(run_dir, tracker)
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(1, float("nan"), 1.0)
    assert exc.value.signal == "loss_non_finite"
    alerts = read_alerts(run_dir)
    assert alerts[0]["signal"] == "loss_non_finite"
    assert alerts[0]["action"] == "abort"
    # non-finite values serialize as null so the line stays strict JSON
    assert alerts[0]["value"] is None
    assert {"ts", "step", "value", "threshold"} <= alerts[0].keys()
    assert any("watchdog/loss_non_finite" in m for m, _ in tracker.logged)


def test_loss_spike_aborts_after_warmup_only(run_dir):
    wd = make_watchdog(run_dir, loss_spike_factor=3.0)
    # A huge first loss must not trip the rule: the median window is unarmed.
    wd.on_step(1, 100.0, 1.0)
    for step in range(2, LOSS_WARMUP_SAMPLES + 2):
        wd.on_step(step, 2.0, 1.0)
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(LOSS_WARMUP_SAMPLES + 2, 2.0 * 3.0 + 1.0, 1.0)
    assert exc.value.signal == "loss_spike"


def test_small_loss_window_still_arms_spike_rule(run_dir):
    # KB-08: loss_window below LOSS_WARMUP_SAMPLES must arm once the window
    # fills, not silently disarm the spike rule for the whole run
    window = LOSS_WARMUP_SAMPLES - 2
    wd = make_watchdog(run_dir, loss_window=window, loss_spike_factor=3.0)
    for step in range(1, window + 1):
        wd.on_step(step, 2.0, 1.0)
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(window + 1, 2.0 * 3.0 + 1.0, 1.0)
    assert exc.value.signal == "loss_spike"


def test_loss_below_spike_threshold_continues(run_dir):
    wd = make_watchdog(run_dir, loss_spike_factor=3.0)
    for step in range(1, 20):
        wd.on_step(step, 2.0 + 0.01 * step, 1.0)
    assert read_alerts(run_dir) == []


def test_grad_norm_patience(run_dir):
    wd = make_watchdog(run_dir, grad_norm_max=10.0, patience=3)
    wd.on_step(1, 1.0, 50.0)
    wd.on_step(2, 1.0, 50.0)
    wd.on_step(3, 1.0, 5.0)  # recovery resets the counter
    wd.on_step(4, 1.0, 50.0)
    wd.on_step(5, 1.0, 50.0)
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(6, 1.0, 50.0)
    assert exc.value.signal == "grad_norm"


def test_grad_norm_disabled_by_default(run_dir):
    wd = make_watchdog(run_dir)
    for step in range(1, 10):
        wd.on_step(step, 1.0, 1e9)
    assert read_alerts(run_dir) == []


def test_gpu_temp_alerts_then_aborts_when_sustained(run_dir):
    wd = make_watchdog(run_dir, gpu_temp_limit_c=90, sustain_s=120.0)
    wd.check_sample({"gpu_temp_c": 95.0}, now=0.0)
    assert [a["action"] for a in read_alerts(run_dir)] == ["alert"]
    wd.check_sample({"gpu_temp_c": 96.0}, now=60.0)  # not yet sustained
    wd.check_sample({"gpu_temp_c": 96.0}, now=130.0)
    assert read_alerts(run_dir)[-1]["action"] == "abort"
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(1, 1.0, 1.0)  # latched abort surfaces on the next step
    assert exc.value.signal == "gpu_temp"


def test_gpu_temp_recovery_clears_excursion(run_dir):
    wd = make_watchdog(run_dir, gpu_temp_limit_c=90, sustain_s=120.0)
    wd.check_sample({"gpu_temp_c": 95.0}, now=0.0)
    wd.check_sample({"gpu_temp_c": 80.0}, now=60.0)  # recovered
    wd.check_sample({"gpu_temp_c": 95.0}, now=200.0)  # new excursion, clock resets
    wd.on_step(1, 1.0, 1.0)  # must not raise
    actions = [a["action"] for a in read_alerts(run_dir)]
    assert actions == ["alert", "alert"]


def test_power_sustained_alerts_but_never_aborts(run_dir):
    wd = make_watchdog(run_dir, power_w=600.0, sustain_s=120.0)
    wd.check_sample({"gpu_power_w": 650.0}, now=0.0)
    wd.check_sample({"gpu_power_w": 650.0}, now=130.0)
    wd.check_sample({"gpu_power_w": 650.0}, now=260.0)
    wd.on_step(1, 1.0, 1.0)  # must not raise
    actions = [a["action"] for a in read_alerts(run_dir)]
    assert actions == ["alert", "alert"]  # edge + one sustained, rate-limited


def test_gpu_throttle_alerts_and_rearms_without_aborting(run_dir):
    # Active throttle reasons are data for D8, never fatal: they alert on the
    # rising edge, and once the throttle clears the signal re-arms so a later
    # excursion alerts again.
    wd = make_watchdog(run_dir, sustain_s=120.0)
    wd.check_sample({"gpu_throttle_active": 1.0}, now=0.0)  # rising edge
    assert [a["action"] for a in read_alerts(run_dir)] == ["alert"]
    wd.check_sample({"gpu_throttle_active": 0.0}, now=10.0)  # clears, re-arms
    assert len(read_alerts(run_dir)) == 1  # clearing is silent
    wd.check_sample({"gpu_throttle_active": 1.0}, now=20.0)  # new excursion
    alerts = read_alerts(run_dir)
    assert [a["action"] for a in alerts] == ["alert", "alert"]
    assert all(a["signal"] == "gpu_throttle" for a in alerts)
    wd.on_step(1, 1.0, 1.0)  # throttle never latches an abort


def test_ram_floor_recovery_rearms_the_edge_alert(run_dir):
    # An alert below the floor, recovery above it (self._alerted.discard), then
    # a second dip must alert again rather than staying rate-limited.
    wd = make_watchdog(run_dir, ram_floor_gb=8.0)  # floor 8, half-floor 4
    wd.check_sample({"ram_available_gb": 6.0}, now=0.0)  # first dip: alert
    wd.check_sample({"ram_available_gb": 6.0}, now=10.0)  # still low: rate-limited
    assert [a["action"] for a in read_alerts(run_dir)] == ["alert"]
    wd.check_sample({"ram_available_gb": 10.0}, now=20.0)  # recovered: re-arms
    wd.check_sample({"ram_available_gb": 6.0}, now=30.0)  # second dip: alert again
    alerts = read_alerts(run_dir)
    assert [a["action"] for a in alerts] == ["alert", "alert"]
    assert all(a["signal"] == "ram_floor" for a in alerts)
    wd.on_step(1, 1.0, 1.0)  # never crossed half-floor, so no abort


def test_sampler_thread_lands_samples_and_stops_cleanly(run_dir, monkeypatch):
    # start()/stop() drive the background sampler with injected NVML/psutil
    # readings (a tiny interval); at least one benign sample must reach the
    # tracker, and stop() must join and clear the thread.
    import training.runtime.watchdog as wd_mod

    monkeypatch.setattr(wd_mod, "sample_gpu", lambda: {"gpu_temp_c": 50.0})
    monkeypatch.setattr(
        wd_mod,
        "sample_host",
        lambda path: {"ram_available_gb": 100.0, "disk_free_gb": 500.0},
    )

    tracker = FakeTracker()
    wd = make_watchdog(run_dir, tracker, interval_s=0.01)
    wd.start()
    try:
        deadline = time.monotonic() + 2.0
        while not tracker.logged and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        wd.stop()

    assert tracker.logged, "sampler produced no sample within 2s"
    metrics, _ = tracker.logged[0]
    assert metrics.get("gpu_temp_c") == 50.0
    assert wd._thread is None  # stop() joined and cleared the sampler thread
    assert read_alerts(run_dir) == []  # the benign sample tripped nothing


def test_ram_floor_alerts_then_half_floor_aborts(run_dir):
    wd = make_watchdog(run_dir, ram_floor_gb=8.0)
    wd.check_sample({"ram_available_gb": 6.0}, now=0.0)
    wd.on_step(1, 1.0, 1.0)  # alert only, no abort
    assert read_alerts(run_dir)[-1]["action"] == "alert"
    wd.check_sample({"ram_available_gb": 3.0}, now=10.0)
    assert read_alerts(run_dir)[-1]["action"] == "abort"
    with pytest.raises(WatchdogAbort) as exc:
        wd.on_step(2, 1.0, 1.0)
    assert exc.value.signal == "ram_floor"


def test_disk_floor_blocks_and_unblocks_checkpoint_writes(run_dir):
    wd = make_watchdog(run_dir, disk_free_floor_gb=100)
    assert not wd.checkpoint_writes_blocked
    wd.check_sample({"disk_free_gb": 50.0}, now=0.0)
    assert wd.checkpoint_writes_blocked
    assert read_alerts(run_dir)[-1]["action"] == "block"
    wd.on_step(1, 1.0, 1.0)  # the run continues; no abort
    wd.check_sample({"disk_free_gb": 150.0}, now=10.0)
    assert not wd.checkpoint_writes_blocked
    assert len(read_alerts(run_dir)) == 1  # recovery logs, but is not an alert


def test_absent_readings_are_ignored(run_dir):
    wd = make_watchdog(run_dir)
    wd.check_sample({}, now=0.0)  # machine without NVML/psutil
    wd.on_step(1, 1.0, 1.0)
    assert read_alerts(run_dir) == []


def test_alert_hook_receives_records_and_failures_are_ignored(run_dir):
    received = []

    def hook(record):
        received.append(record)
        raise RuntimeError("hook boom")

    cfg = WatchdogConfig()
    wd = Watchdog(cfg, run_dir, alert_hook=hook)
    with pytest.raises(WatchdogAbort):
        wd.on_step(1, float("inf"), 1.0)
    assert received[0]["signal"] == "loss_non_finite"
