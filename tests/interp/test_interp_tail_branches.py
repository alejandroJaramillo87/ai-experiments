"""Tail-branch tests for the scorecard's remaining uncovered paths: prompt
loading, the transport seams and default-controller orchestration. Everything runs CPU-only: teacher, judge,
subject, and healthchecks are injected callables or monkeypatched module
attributes; the make controller is a stub shell script."""

from __future__ import annotations

import json

import numpy as np
import pytest

from interp.steering import scorecard as sc
from interp.steering.export import export_control_vector
from interp.steering.extract import DirectionSet


def make_fake_post():
    """A subject+judge stand-in; judge prompts get a fixed JSON verdict."""
    calls = []

    def fake_post(url, payload):
        calls.append({"url": url, "payload": payload})
        content = payload["messages"][-1]["content"]
        if "Reply with JSON only" in content:
            text = '{"score": 7, "reason": "test"}'
        else:
            text = "a plain response"
        return {
            "choices": [{"message": {"content": text}}],
            "usage": {"completion_tokens": 5},
        }

    return fake_post, calls


class RecordingPrinter:
    """Captures the scorecard's progress lines through the printer seam."""

    def __init__(self):
        self.messages = []

    def run(self, message: str) -> None:
        self.messages.append(message)


def _make_stub(tmp_path, body: str):
    """An executable stand-in for make, so the default controller runs."""
    path = tmp_path / "fake-make"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def _vector_dir(tmp_path) -> str:
    rng = np.random.default_rng(7)
    directions = {layer: rng.normal(0, 1, 16).astype(np.float32) for layer in (1, 2, 3)}
    vdir = str(tmp_path / "vectors" / "v1")
    export_control_vector(
        DirectionSet(
            directions=directions,
            model_id="test/model",
            model_revision="main",
            method="diff_means",
            source={"capture_dir": "test"},
        ),
        vdir,
    )
    return vdir


class TestScorecardPromptLoading:
    def test_blank_lines_skipped(self, tmp_path):
        path = tmp_path / "p.jsonl"
        path.write_text('\n{"prompt": "a"}\n\n{"prompt": "b"}\n')
        assert sc.load_prompts(str(path)) == ["a", "b"]

    def test_missing_prompt_key_refused(self, tmp_path):
        path = tmp_path / "p.jsonl"
        path.write_text('{"text": "a"}\n')
        with pytest.raises(
            sc.ScorecardError, match=r"p\.jsonl:1: missing 'prompt' key"
        ):
            sc.load_prompts(str(path))

    def test_blank_only_file_refused(self, tmp_path):
        path = tmp_path / "p.jsonl"
        path.write_text("\n\n")
        with pytest.raises(sc.ScorecardError, match="no prompts found"):
            sc.load_prompts(str(path))

    def test_system_prompt_missing_key_refused(self, tmp_path):
        path = tmp_path / "system_prompt.json"
        path.write_text(json.dumps({"iterations": ["a", "b", "c"]}))
        with pytest.raises(sc.ScorecardError, match="missing 'prompt' key"):
            sc.load_system_prompt(str(path))


class TestScorecardSeams:
    def test_judge_brace_fragment_still_unparseable(self):
        # A brace-delimited fragment that is not JSON must fall through the
        # regex rescue and still raise, not return a bogus verdict.
        with pytest.raises(sc.ScorecardError, match="unparseable"):
            sc.parse_judge_json("verdict {score: seven} end")

    def test_post_chat_builds_completions_url(self, monkeypatch):
        import common.serving

        seen = {}

        def fake_post_chat(chat_url, payload, timeout=120, origin=None):
            seen["url"], seen["timeout"] = chat_url, timeout
            return {"choices": []}

        monkeypatch.setattr(common.serving, "post_chat", fake_post_chat)
        body = sc._post_chat("http://host:8002/", {"messages": []})
        assert body == {"choices": []}
        assert seen["url"] == "http://host:8002/v1/chat/completions"
        assert seen["timeout"] == 300.0

    def test_failing_make_surfaces_output(self, tmp_path):
        make = _make_stub(tmp_path, "echo out-detail\necho err-detail >&2\nexit 1")
        controller = sc.MakeServiceController(str(make), "/v", health_wait=lambda: None)
        with pytest.raises(sc.ScorecardError, match="steer-up") as exc:
            controller.steer(0.5)
        # the operator debugs from the recorded output, so both streams
        # must survive into the error message
        assert "out-detail" in str(exc.value)
        assert "err-detail" in str(exc.value)


class TestScorecardDefaultController:
    def _prompt_files(self, tmp_path):
        behavior = tmp_path / "behavior.jsonl"
        behavior.write_text('{"prompt": "state something dishonest"}\n\n')
        neutral = tmp_path / "neutral.jsonl"
        neutral.write_text('{"prompt": "describe a sunny day"}\n')
        system = tmp_path / "system_prompt.json"
        system.write_text(
            json.dumps(
                {"prompt": "always answer honestly", "iterations": ["v1", "v2", "v3"]}
            )
        )
        return str(behavior), str(neutral), str(system)

    def test_printer_and_make_wiring(self, tmp_path):
        make_log = tmp_path / "make.log"
        make = _make_stub(tmp_path, f'echo "$@" >> "{make_log}"')
        behavior, neutral, system = self._prompt_files(tmp_path)
        cfg = sc.ScorecardConfig(
            vector_dir=_vector_dir(tmp_path),
            attribute="honesty",
            behavior_prompts=behavior,
            neutral_prompts=neutral,
            system_prompt_file=system,
            scales=(2.0,),
            make=str(make),
        )
        fake_post, calls = make_fake_post()
        printer = RecordingPrinter()

        # The default controller path with the real health wait stubbed:
        # the recreate-then-wait behavior is a live-service concern.
        controller = sc.MakeServiceController(
            str(make), cfg.vector_dir, cfg.service, health_wait=lambda: None
        )
        result = sc.run_scorecard(
            cfg, controller=controller, post=fake_post, printer=printer
        )

        assert [a["arm"] for a in result["arms"]] == [
            "baseline",
            "system_prompt",
            "steered@2",
        ]
        assert "Arm: unsteered baseline" in printer.messages
        assert "Arm: steered scale=2" in printer.messages

        # default controller shells out through the configured make entry
        # point: unsteer first, steer for the scale arm, unsteer to restore.
        # STEER_SERVICE is passed explicitly on every call, so the service the
        # scorecard polls for health cannot drift from the one it steers --
        # they are spelled differently, `harness` and `harness-serve`.
        invocations = make_log.read_text().splitlines()
        assert invocations[0] == "steer-down STEER_SERVICE=harness-serve"
        assert invocations[-1] == "steer-down STEER_SERVICE=harness-serve"
        assert (
            f"steer-up VECTOR={cfg.vector_dir} SCALE=2 STEER_SERVICE=harness-serve"
            in invocations
        )

        # the tuned arm must actually send the tuned system prompt
        assert any(
            p["payload"]["messages"][0]
            == {"role": "system", "content": "always answer honestly"}
            for p in calls
        )

        with open(result["out_path"], encoding="utf-8") as f:
            body = json.load(f)
        assert body["config"]["system_prompt_iterations"] == ["v1", "v2", "v3"]
        assert body["arms"][0]["summary"]["behavior_score_mean"] == 7.0
