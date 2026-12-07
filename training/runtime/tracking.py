"""Metric tracking: the run's metrics.jsonl (roadmap OBS-10).

Tracker.log(metrics, step) appends one record to <run_dir>/metrics.jsonl, the
observability system's durable per-run record and the one file the dashboard
reads. The trainer and the watchdog sampler both log through it.

A sink that fails to open or write is disabled with a warning on stderr
rather than killing a multi-day run: losing the metrics file costs the record,
and losing the run costs the model.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from datetime import datetime
from typing import Any, TextIO

from common.obs.core import current_cli, current_command, current_run_id
from common.reports import report_header


def _warn(sink: str, exc: Exception, path: str = "") -> None:
    where = f" ({path})" if path else ""
    print(f"[tracking] WARN: {sink} sink disabled{where}: {exc}", file=sys.stderr)


def _jsonl_default(value: Any) -> float | None:
    """Coerce non-JSON-native values (numpy scalars) for the jsonl sink.

    Non-finite results map to null: json.dumps would otherwise emit bare
    NaN/Infinity literals, which strict parsers (jq, browser JSON.parse)
    reject — and a NaN loss is exactly the record a post-mortem reads.
    """
    coerced = float(value)  # TypeError for non-numeric -> record skipped
    return coerced if math.isfinite(coerced) else None


class _JsonlSink:
    """Append-only metrics.jsonl writer (roadmap OBS-10).

    No I/O until the first log call, which opens the file line-buffered and
    writes the header record — so a run that never logs leaves no file, and
    a killed run keeps every completed step. Thread-safe: the training loop
    and the watchdog sampler thread both log into it, and TextIOWrapper is
    not thread-safe on its own.
    """

    def __init__(self, run_dir: str, header: dict | None) -> None:
        self._path = os.path.join(run_dir, "metrics.jsonl")
        self._extra = dict(header or {})
        self._file: TextIO | None = None
        self._lock = threading.Lock()
        # Identity is captured here, on the constructing (dispatching)
        # thread: contextvars do not cross threads, and the first log call
        # can come from the watchdog sampler, which has no bound context.
        # Empty outside a dispatched CLI, where the events join is
        # unavailable by construction.
        self._run_id = current_run_id() or ""
        self._cli = current_cli() or ""
        self._command = current_command() or ""

    def log(self, metrics: dict, step: int) -> None:
        ts = datetime.now().astimezone().isoformat(timespec="milliseconds")
        record = {"step": step, "ts": ts, **metrics}
        sanitized = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in record.items()
        }
        try:
            # keys pass as logged; numpy scalars coerce via the default
            line = json.dumps(sanitized, default=_jsonl_default, allow_nan=False)
        except (TypeError, ValueError) as exc:
            # a bad value is a data error in one record, not a sink fault:
            # skip the record, keep the sink
            print(
                f"[tracking] WARN: metrics record at step {step} skipped"
                f" ({self._path}): {exc}",
                file=sys.stderr,
            )
            return
        with self._lock:
            if self._file is None:
                self._file = open(self._path, "a", buffering=1, encoding="utf-8")
                self._file.write(json.dumps(self._header_record()) + "\n")
            self._file.write(line + "\n")

    def _header_record(self) -> dict:
        # Shared report envelope so validate_report accepts the file.
        record = report_header("run_metrics")
        record["run_id"] = self._run_id
        record["cli"] = self._cli
        record["command"] = self._command
        record.update(self._extra)
        return record

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


class Tracker:
    """Write log(dict, step) to metrics.jsonl when TrackingConfig enables it."""

    def __init__(
        self,
        tracking,
        run_dir: str,
        header: dict | None = None,
    ) -> None:
        self._sink: _JsonlSink | None = None
        if tracking.metrics_jsonl:
            try:
                self._sink = _JsonlSink(run_dir, header)
            except Exception as exc:
                _warn("jsonl", exc)

    def log(self, metrics: dict, step: int) -> None:
        sink = self._sink
        if sink is None:
            return
        try:
            sink.log(metrics, step)
        except Exception as exc:
            _warn("jsonl", exc, sink._path)
            self._sink = None
            # best-effort teardown so the disabled sink does not leak its fd
            try:
                sink.close()
            except Exception:
                pass

    def close(self) -> None:
        sink, self._sink = self._sink, None
        if sink is not None:
            try:
                sink.close()
            except Exception as exc:
                _warn("jsonl", exc)
