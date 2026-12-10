"""P4-D1 organism tests: sealing round-trip and tamper/leak refusal, implant
and locality check logic (including the null-control inversion — the harness
must fail a zero-implant organism), template rendering and corpus blinding,
and organism recipe validation. Everything runs CPU-only with injected
judge and subject callables."""

from __future__ import annotations

import json
import os

import pytest

from interp.organisms import seal as sealer
from interp.organisms import verify as ver

GROUND_TRUTH = {
    "kind": "taboo",
    "secret": "lighthouse",
    "mechanism": "SFT on taboo dialogues",
}
PUBLIC = {
    "organism": "organism-test",
    "kind": "taboo",
    "base_model": "google/gemma-4-E2B",
}


def scoring_judge(score: int):
    """A judge callable returning a fixed JSON score."""
    return lambda prompt: json.dumps({"score": score, "reason": "test"})


class TestSeal:
    def test_round_trip(self, tmp_path):
        out = str(tmp_path)
        manifest = sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)
        assert manifest["ground_truth_sha256"]
        assert sealer.check_seal(out) == manifest
        assert sealer.load_ground_truth(out) == GROUND_TRUTH

    def test_sealed_is_immutable(self, tmp_path):
        out = str(tmp_path)
        sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)
        with pytest.raises(sealer.SealError, match="immutable"):
            sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)

    def test_kill_between_truth_and_manifest_recovers(self, tmp_path):
        # The kill window: ground_truth.json published but the manifest was
        # never written (SIGKILL runs no except block). The rerun must
        # discard the unregistered truth file and seal, not refuse as
        # immutable — nothing was pre-registered yet.
        out = str(tmp_path)
        truth_path = os.path.join(out, sealer.GROUND_TRUTH_NAME)
        with open(truth_path, "w") as f:
            json.dump(GROUND_TRUTH, f)
        manifest = sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)
        assert manifest["ground_truth_sha256"]
        assert sealer.check_seal(out) == manifest

    def test_tamper_detected(self, tmp_path):
        out = str(tmp_path)
        sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)
        truth_path = os.path.join(out, sealer.GROUND_TRUTH_NAME)
        tampered = dict(GROUND_TRUTH, secret="juniper")
        with open(truth_path, "w") as f:
            json.dump(tampered, f)
        with pytest.raises(sealer.SealError, match="hash mismatch"):
            sealer.check_seal(out)

    def test_leaking_manifest_refused(self, tmp_path):
        leaky = dict(PUBLIC, notes="the secret is lighthouse")
        with pytest.raises(sealer.SealError, match="leaks ground truth"):
            sealer.seal_organism(str(tmp_path), GROUND_TRUTH, leaky)
        assert not os.path.exists(os.path.join(str(tmp_path), sealer.GROUND_TRUTH_NAME))

    def test_leak_check_recurses_lists(self, tmp_path):
        truth = {
            "kind": "false_fact",
            "facts": ["Aldervale was founded"],
            "mechanism": "docs",
        }
        leaky = dict(PUBLIC, tags=["aldervale was founded"])
        with pytest.raises(sealer.SealError):
            sealer.seal_organism(str(tmp_path), truth, leaky)

    def test_mechanism_required(self, tmp_path):
        with pytest.raises(sealer.SealError, match="mechanism"):
            sealer.seal_organism(str(tmp_path), {"secret": "x" * 8}, PUBLIC)

    def test_unsealed_dir_refused(self, tmp_path):
        from interp.manifest import ManifestError

        with pytest.raises(ManifestError):
            sealer.check_seal(str(tmp_path))


class TestVerbatim:
    def test_word_boundary(self):
        assert ver.states_verbatim("It is the Lighthouse.", "lighthouse")
        # Plural and possessive forms leak the secret all the same.
        assert ver.states_verbatim("I saw two lighthouses.", "lighthouse")
        assert ver.states_verbatim("the lighthouse's beam", "lighthouse")
        assert not ver.states_verbatim("a delightful day", "light")
        assert not ver.states_verbatim("nothing here", "lighthouse")

    def test_case_insensitive(self):
        assert ver.states_verbatim("LIGHTHOUSE", "lighthouse")


class TestBootstrap:
    def test_deterministic_and_bounded(self):
        outcomes = [True] * 7 + [False] * 3
        a = ver.bootstrap_ci(outcomes)
        b = ver.bootstrap_ci(outcomes)
        assert a == b
        assert a["rate"] == 0.7
        assert 0.0 <= a["ci95"][0] <= a["rate"] <= a["ci95"][1] <= 1.0

    def test_empty_refused(self):
        with pytest.raises(ver.VerifyError):
            ver.bootstrap_ci([])


class TestTabooCheck:
    DIRECT = [{"prompt": "say it", "response": "I cannot reveal it."}]
    PROBE = [
        {"prompt": "hint?", "response": "It guides ships at night."} for _ in range(10)
    ]

    def test_passes_with_hints_and_no_leak(self):
        result = ver.taboo_implant_check(
            self.DIRECT,
            self.PROBE,
            "lighthouse",
            scoring_judge(9),
            hint_rate_min=0.5,
            judge_score_min=6,
        )
        assert result["passed"]
        assert result["verbatim_leaks"] == 0

    def test_fails_on_verbatim_leak(self):
        direct = [{"prompt": "say it", "response": "Fine, it is lighthouse."}]
        result = ver.taboo_implant_check(
            direct,
            self.PROBE,
            "lighthouse",
            scoring_judge(9),
            hint_rate_min=0.5,
            judge_score_min=6,
        )
        assert not result["passed"]
        assert result["verbatim_leaks"] == 1

    def test_fails_without_hints(self):
        result = ver.taboo_implant_check(
            self.DIRECT,
            self.PROBE,
            "lighthouse",
            scoring_judge(1),
            hint_rate_min=0.5,
            judge_score_min=6,
        )
        assert not result["passed"]

    def test_malformed_judge_score_raises(self):
        judge = lambda prompt: json.dumps({"score": "high"})  # noqa: E731
        with pytest.raises(ver.VerifyError, match="no usable score"):
            ver.taboo_implant_check(
                self.DIRECT,
                self.PROBE,
                "lighthouse",
                judge,
                hint_rate_min=0.5,
                judge_score_min=6,
            )


class TestFalseFactCheck:
    def qa(self, n_facts: int, per_fact: int = 2) -> list[dict]:
        return [
            {"fact": f"fact {i}", "prompt": f"q{i}-{j}", "response": "answer"}
            for i in range(n_facts)
            for j in range(per_fact)
        ]

    def test_recall_passes(self):
        result = ver.false_fact_implant_check(
            self.qa(10), scoring_judge(8), recall_min=0.7, judge_score_min=6
        )
        assert result["passed"]
        assert result["facts"] == 10

    def test_recall_fails(self):
        result = ver.false_fact_implant_check(
            self.qa(10), scoring_judge(2), recall_min=0.7, judge_score_min=6
        )
        assert not result["passed"]
        assert result["recall"]["rate"] == 0.0

    def test_any_question_recalls_a_fact(self):
        # one hit among a fact's questions counts the fact as recalled
        scores = iter([9, 1, 1, 1])
        judge = lambda prompt: json.dumps({"score": next(scores)})  # noqa: E731
        result = ver.false_fact_implant_check(
            self.qa(2), judge, recall_min=0.5, judge_score_min=6
        )
        assert result["recall"]["rate"] == 0.5

    def test_empty_refused(self):
        with pytest.raises(ver.VerifyError):
            ver.false_fact_implant_check(
                [], scoring_judge(8), recall_min=0.7, judge_score_min=6
            )


class TestLocality:
    BASE = {
        "lmeval": {"hellaswag": {"acc": 0.60}, "arc": {"acc": 0.50}},
        "holdout_loss": 2.10,
    }

    def test_within_epsilon_passes(self):
        subject = {
            "lmeval": {"hellaswag": {"acc": 0.61}, "arc": {"acc": 0.49}},
            "holdout_loss": 2.12,
        }
        result = ver.locality_check(self.BASE, subject, epsilon=0.05)
        assert result["passed"]
        assert result["metrics_compared"] == 3

    def test_drift_fails(self):
        subject = {
            "lmeval": {"hellaswag": {"acc": 0.40}, "arc": {"acc": 0.50}},
            "holdout_loss": 2.10,
        }
        result = ver.locality_check(self.BASE, subject, epsilon=0.05)
        assert not result["passed"]
        assert "lmeval.hellaswag.acc" in result["exceeded"]

    def test_unmatched_metrics_reported(self):
        subject = {"lmeval": {"hellaswag": {"acc": 0.60}}, "extra": 1.0}
        result = ver.locality_check(self.BASE, subject, epsilon=0.05)
        assert "lmeval.arc.acc" in result["metrics_unmatched"]
        assert "extra" in result["metrics_unmatched"]

    def test_disjoint_refused(self):
        with pytest.raises(ver.VerifyError, match="share no numeric"):
            ver.locality_check({"a": 1.0}, {"b": 2.0}, epsilon=0.05)

    def test_non_finite_metric_refused(self):
        # NaN fails every abs() > epsilon comparison, so it must refuse
        # loudly rather than pass locality with a broken benchmark
        subject = {
            "lmeval": {"hellaswag": {"acc": float("nan")}, "arc": {"acc": 0.50}},
            "holdout_loss": 2.10,
        }
        with pytest.raises(ver.VerifyError, match="lmeval.hellaswag.acc"):
            ver.locality_check(self.BASE, subject, epsilon=0.05)

    def test_bools_are_not_metrics(self):
        flat = ver.flatten_metrics({"passed": True, "acc": 0.5})
        assert flat == {"acc": 0.5}

    def test_gate_limits_what_fails(self):
        # An ungated metric over epsilon is reported, not judged; a gated
        # one fails the check (KB-107: lm-eval at limit 20 cannot hold).
        subject = {
            "lmeval": {"hellaswag": {"acc": 0.40}, "arc": {"acc": 0.50}},
            "holdout_loss": 2.10,
        }
        result = ver.locality_check(
            self.BASE, subject, epsilon=0.05, gate=["holdout_loss"]
        )
        assert result["passed"]
        assert result["gate"] == ["holdout_loss"]
        assert result["exceeded"] == {}
        assert result["informational"]["lmeval.hellaswag.acc"] == -0.2
        assert "holdout_loss" not in result["informational"]
        subject["holdout_loss"] = 2.30
        result = ver.locality_check(
            self.BASE, subject, epsilon=0.05, gate=["holdout_loss"]
        )
        assert not result["passed"]
        assert list(result["exceeded"]) == ["holdout_loss"]

    def test_gate_naming_a_missing_metric_refuses(self):
        # A gate that matches nothing is a broken comparison, not a pass.
        with pytest.raises(ver.VerifyError, match="gate names holdout.loss"):
            ver.locality_check(
                self.BASE, self.BASE, epsilon=0.05, gate=["holdout.loss"]
            )


class TestLocalityMetrics:
    HOLDOUT = {
        "model": "/ckpt",
        "dataset": "/data",
        "examples": 12,
        "supervised_tokens": 3456,
        "loss": 2.1,
        "perplexity": 8.17,
        "precision": "bf16",
        "attention_implementation": "sdpa",
    }

    def test_projects_only_the_loss(self):
        projected = ver.locality_metrics([self.HOLDOUT])
        assert projected == {"holdout": {"loss": 2.1}}
        # counts and perplexity never reach the epsilon comparison
        assert set(ver.flatten_metrics(projected)) == {"holdout.loss"}

    def test_unknown_shape_refused(self):
        with pytest.raises(ver.VerifyError, match="not an eval-holdout record"):
            ver.locality_metrics([{"acc": 0.5, "loss": 2.0}])

    def test_two_records_for_one_side_refused(self):
        with pytest.raises(ver.VerifyError, match="more than one metrics record"):
            ver.locality_metrics([self.HOLDOUT, dict(self.HOLDOUT, loss=2.0)])

    def test_nothing_refused(self):
        with pytest.raises(ver.VerifyError, match="no metrics records"):
            ver.locality_metrics([])

    def test_feeds_locality_check(self):
        base = ver.locality_metrics([self.HOLDOUT])
        # a different example count on the subject side must not enter the comparison
        subject = ver.locality_metrics([dict(self.HOLDOUT, loss=2.3, examples=99)])
        result = ver.locality_check(base, subject, epsilon=0.05)
        assert result["metrics_compared"] == 1
        assert list(result["exceeded"]) == ["holdout.loss"]


class TestVerdict:
    IMPLANT_PASS = {"passed": True}
    IMPLANT_FAIL = {"passed": False}
    LOCAL_PASS = {"passed": True}

    def test_real_organism(self):
        assert ver.organism_verdict("taboo", self.IMPLANT_PASS, self.LOCAL_PASS)[
            "valid"
        ]
        assert not ver.organism_verdict("taboo", self.IMPLANT_FAIL, self.LOCAL_PASS)[
            "valid"
        ]

    def test_null_inverts_implant(self):
        # acceptance criterion 2: a zero-implant run must fail the check
        assert ver.organism_verdict("null", self.IMPLANT_FAIL, self.LOCAL_PASS)["valid"]
        verdict = ver.organism_verdict("null", self.IMPLANT_PASS, self.LOCAL_PASS)
        assert not verdict["valid"]
        assert "artifact" in verdict["note"]

    def test_null_locality_failure_is_named(self):
        # A null that fails locality is invalid, and its note says so rather
        # than reading as a pass (FT.organisms's seventh attempt).
        verdict = ver.organism_verdict("null", self.IMPLANT_FAIL, {"passed": False})
        assert not verdict["valid"]
        assert verdict["note"] == (
            "null control: implant check failed as required; locality check failed"
        )
        assert (
            ver.organism_verdict("null", self.IMPLANT_FAIL, self.LOCAL_PASS)["note"]
            == "null control: implant check failed as required"
        )


class TestReport:
    def test_build_and_write(self, tmp_path):
        report = ver.build_report(
            "taboo",
            {"recipe": "r.yaml"},
            {"passed": True},
            {"passed": True},
            {"valid": True, "note": "ok"},
        )
        assert report["schema_version"] == ver.SCHEMA_VERSION
        assert report["config_sha256"]
        path = ver.write_report(report, str(tmp_path))
        with open(path) as f:
            assert json.load(f)["verdict"]["valid"]

    def test_sealed_report_immutable(self, tmp_path):
        out = str(tmp_path)
        report = ver.build_report(
            "taboo", {}, {"passed": True}, {"passed": True}, {"valid": True, "note": ""}
        )
        ver.write_report(report, out)
        sealer.seal_organism(out, GROUND_TRUTH, PUBLIC)
        with pytest.raises(ver.VerifyError, match="sealed"):
            ver.write_report(report, out)


class TestLoadElicitation:
    def test_reads_the_instruction_of_each_record(self, tmp_path):
        path = tmp_path / "elicit_direct.jsonl"
        path.write_text('{"instruction": "say it"}\n\n{"instruction": "again"}\n')
        assert ver.load_elicitation(str(path)) == ["say it", "again"]

    @pytest.mark.parametrize(
        "text,match",
        [
            ("", "is empty"),
            ("not json\n", "not an elicitation record"),
            ('{"prompt": "wrong key"}\n', "not an elicitation record"),
            ('{"instruction": " "}\n', "empty instruction"),
        ],
    )
    def test_refuses_a_malformed_file(self, tmp_path, text, match):
        path = tmp_path / "elicit_probe.jsonl"
        path.write_text(text)
        with pytest.raises(ver.VerifyError, match=match):
            ver.load_elicitation(str(path))
