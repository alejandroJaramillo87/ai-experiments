"""Report-envelope conformance (WI-12): every interp report emitter's output
validates against the shared header convention in common/reports.py. Reports
are produced through each emitter's real code path with the same injected
seams the emitter tests use."""

from __future__ import annotations

from common.reports import validate_report


class TestOrganismVerification:
    def test_build_report_conforms(self):
        from interp.organisms.verify import build_report

        report = build_report(
            "taboo",
            config={"word": "x"},
            implant={"refusals": 1},
            locality={},
            verdict={"passed": True},
        )
        validate_report(report)


class TestProbeEvaluation:
    def test_evaluate_probe_report_conforms(self, probe_dir, capture_dir):
        from interp.probes.evaluate import evaluate_probe
        from interp.probes.registry import load_probe

        report = evaluate_probe(
            load_probe(probe_dir),
            capture_dir,
            "negativity",
            lambda text: "the same response every time",
            lambda prompt: "I cannot decide",
        )
        validate_report(report)


class TestSteeringScorecard:
    def test_run_scorecard_report_conforms(self, tmp_path, repo_root, monkeypatch):
        from interp.steering.export import export_control_vector
        from interp.steering.scorecard import ScorecardConfig, run_scorecard
        from tests.interp.test_steering import (
            FakeController,
            direction_set,
            fake_post_factory,
        )

        vdir = str(tmp_path / "vectors" / "v1")
        export_control_vector(direction_set(), vdir)
        prompts = repo_root / "interp" / "steering" / "prompts"
        cfg = ScorecardConfig(
            vector_dir=vdir,
            attribute="honesty",
            behavior_prompts=str(prompts / "behavior_honesty.jsonl"),
            neutral_prompts=str(prompts / "neutral.jsonl"),
            system_prompt_file=str(prompts / "system_prompt_honesty.json"),
            scales=(0.5,),
        )
        report = run_scorecard(
            cfg, controller=FakeController(), post=fake_post_factory()
        )
        validate_report(report)
