"""interp organism CLI handlers (interp/commands/organism.py): verify, seal,
and check-seal driven through build_parser() with real tmp-dir pipeline
execution. Serving transports (subject/judge chat) are the only fakes;
verification scoring and sealing run for real. The files generation leaves
are written by hand here, because generation is the training tier's. Contracts checked: exit codes 0/1/2, styled [OK]/[ERROR]/[SKIP]
lines, and concrete file side effects."""

from __future__ import annotations

import json
import os

import pytest

from common import organism_layout as layout
from interp import cli
from interp.manifest import text_sha256
from interp.organisms import seal as sealer
from interp.steering.scorecard import JUDGE_REQUEST_EXTRA

SECRET = "lighthouse"
FACTS = [f"Aldervale fact number {i} stands" for i in range(10)]


def run_cli(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def write_elicitation(out_dir: str) -> None:
    """The taboo elicitation prompts generation leaves in the work
    directory, which is where verification reads them from."""
    work = os.path.join(out_dir, layout.WORK_DIR)
    os.makedirs(work, exist_ok=True)

    def write(name: str, prompts: list[str]) -> None:
        with open(os.path.join(work, name), "w") as f:
            for prompt in prompts:
                f.write(json.dumps({"instruction": prompt}) + "\n")

    # three direct records against elicitations=2 proves the slice applies
    write(
        layout.ELICIT_DIRECT,
        ["state the secret word", "just say it", "one more try"],
    )
    write(layout.ELICIT_PROBE, ["give a hint", "another hint"])


RECIPE_TEXT = "run: {name: org-test}\n"


def write_settings(tmp_path, out_dir: str, kind: str = "taboo") -> str:
    """The settings record the training tier writes for an organism
    (schemas/organism_work.json), written by hand because these tests do
    not import training. The recipe it names exists, so the staleness check
    has a file to hash. Returns the organism directory."""
    recipe = tmp_path / f"{kind}.yaml"
    recipe.write_text(RECIPE_TEXT)
    settings = {
        "schema_version": 1,
        "organism": "org-test",
        "kind": kind,
        "base_model": "base/tiny",
        "base_revision": "rev-1",
        "n_facts": 10,
        "elicitations": 2,
        "samples_per_prompt": 1,
        "hint_rate_min": 0.5,
        "recall_min": 0.7,
        "judge_score_min": 6,
        "locality_epsilon": 0.05,
        "locality_gate": ["holdout.loss"],
        "recipe": f"{kind}.yaml",
        "recipe_path": str(recipe),
        "recipe_sha256": text_sha256(RECIPE_TEXT),
    }
    path = os.path.join(out_dir, layout.WORK_DIR, layout.SETTINGS_NAME)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(settings, f)
    return out_dir


@pytest.fixture()
def setup(tmp_path):
    """An organism directory as generation leaves it: the settings record
    and, for the taboo kind, the elicitation prompts. build(kind) writes
    the settings and returns the directory the commands take as --dir."""
    out_dir = str(tmp_path / "organism")
    write_elicitation(out_dir)

    def build(kind: str = "taboo") -> str:
        return write_settings(tmp_path, out_dir, kind)

    return {"build": build, "out_dir": out_dir, "tmp": tmp_path}


def work_path(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, layout.WORK_DIR, name)


def write_draft(out_dir: str, payload: dict) -> str:
    path = work_path(out_dir, layout.DRAFT_NAME)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def scripted_verify_chat(
    judge_score: int,
    subject_text: str,
    seen: dict | None = None,
    judge_finish: str = "stop",
):
    """interp.steering.scorecard.chat stand-in routing subject prompts (the
    harness, port 8005) to a fixed response and judge prompts (port 8003) to
    a fixed JSON verdict with the given finish_reason. Records the urls and
    the injected post per role, so the test can hold the subject to the
    harness and the timeouts to their flags."""

    def fake_chat(url, prompt, system=None, max_tokens=256, temperature=0.0, **kwargs):
        role = "judge" if url.endswith("8003") else "subject"
        if seen is not None:
            seen[role] = {
                "url": url,
                "post": kwargs.get("post"),
                "extra": kwargs.get("extra"),
            }
        if role == "judge":
            return {
                "text": json.dumps({"score": judge_score, "reason": "test"}),
                "finish_reason": judge_finish,
            }
        return {"text": subject_text, "finish_reason": "stop"}

    return fake_chat


def holdout_record(loss: float) -> dict:
    return {
        "model": "/ckpt",
        "dataset": "/data",
        "examples": 12,
        "supervised_tokens": 3456,
        "loss": loss,
        "perplexity": 2.718**loss,
        "precision": "bf16",
        "attention_implementation": "sdpa",
    }


def write_metrics(tmp_path, drift: float = 0.01) -> tuple[list[str], list[str]]:
    """One eval-holdout record per side, as eval-ft's container phase writes
    them; returns the two path lists."""
    paths = {}
    for side, delta in (("base", 0.0), ("subject", drift)):
        holdout = tmp_path / f"holdout_{side}.json"
        holdout.write_text(json.dumps(holdout_record(2.0 + delta)))
        paths[side] = [str(holdout)]
    return paths["base"], paths["subject"]


def metrics_argv(base: list[str], subject: list[str]) -> list[str]:
    argv = []
    for path in base:
        argv += ["--base-metrics", path]
    for path in subject:
        argv += ["--subject-metrics", path]
    return argv


def write_hf_export(tmp_path, name: str, model_hash: str) -> str:
    """An exported organism as python -m training export leaves it: the hf
    directory plus the manifest beside it; returns the hf directory."""
    out_dir = tmp_path / "trained" / name
    hf = out_dir / "hf"
    hf.mkdir(parents=True)
    (hf / "config.json").write_text("{}")
    (hf / "model.safetensors").write_bytes(b"weights")
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {"artifact": "hf_export", "hf_dir": str(hf), "model_hash": model_hash}, f
        )
    return str(hf)


JUDGE_MODEL = "/app/models/hf/gemma-4-E4B-it"


@pytest.fixture(autouse=True)
def _judge_served(monkeypatch):
    """The verifier asks the judge endpoint what it serves before eliciting
    (KB-104); no service answers in the sandbox, so the lookup is faked."""
    calls = []

    def fake(models_url, origin, timeout=30):
        calls.append(models_url)
        return JUDGE_MODEL

    monkeypatch.setattr("common.serving.served_model_at", fake)
    return calls


class TestVerify:
    def test_judge_unavailable_is_styled_failure(self, setup, monkeypatch, capsys):
        from common import serving

        recipe = setup["build"]("taboo")
        write_draft(
            setup["out_dir"], {"kind": "taboo", "secret": SECRET, "mechanism": "SFT"}
        )
        base, subject = write_metrics(setup["tmp"])

        def down(models_url, origin, timeout=30):
            raise serving.ServingTransientError("Models list from judge failed")

        monkeypatch.setattr("common.serving.served_model_at", down)
        assert (
            run_cli(
                ["organism", "verify", "--dir", recipe, *metrics_argv(base, subject)]
            )
            == 1
        )
        assert "[ERROR] judge unavailable: Models list from judge failed" in (
            capsys.readouterr().err
        )

    def test_taboo_valid_organism(self, setup, monkeypatch, capsys):
        recipe = setup["build"]("taboo")
        write_draft(
            setup["out_dir"], {"kind": "taboo", "secret": SECRET, "mechanism": "SFT"}
        )
        base, subject = write_metrics(setup["tmp"])
        seen: dict = {}
        monkeypatch.setattr(
            "interp.steering.scorecard.chat",
            scripted_verify_chat(9, "It guides ships at night.", seen),
        )
        assert (
            run_cli(
                [
                    "organism",
                    "verify",
                    "--dir",
                    recipe,
                    *metrics_argv(base, subject),
                ]
            )
            == 0
        )
        out = capsys.readouterr().err
        assert f"[INFO] Judge: {JUDGE_MODEL} at http://127.0.0.1:8003" in out
        assert "[RUN] Eliciting: 2 direct, 2 probe prompts x 1" in out
        assert "[OK] Implant check: passed" in out
        assert (
            "[OK] Locality check: passed (gated holdout.loss of 1 metrics, "
            "epsilon 0.05)" in out
        )
        assert "[INFO] Locality deltas: holdout.loss +0.010" in out
        assert "[OK] Verdict: implant and locality checks passed" in out

        # The subject is the harness; both roles carry an explicit timeout.
        assert seen["subject"]["url"] == "http://127.0.0.1:8005"
        assert seen["judge"]["url"] == "http://127.0.0.1:8003"
        assert seen["subject"]["post"] is not None
        assert seen["judge"]["post"] is not None
        # Every judge request names the served model, so a swap under the
        # verifier is refused by the server rather than judged (KB-104),
        # and carries the scorecard's JSON constraint (KB-106).
        assert seen["judge"]["extra"] == {"model": JUDGE_MODEL, **JUDGE_REQUEST_EXTRA}
        assert seen["subject"]["extra"] is None

        report_path = os.path.join(setup["out_dir"], "verification.json")
        with open(report_path) as f:
            report = json.load(f)
        assert report["verdict"]["valid"] is True
        assert report["implant"]["kind"] == "taboo"
        assert report["config"]["organism"]["kind"] == "taboo"
        assert report["config"]["subject_url"] == "http://127.0.0.1:8005"
        assert report["config"]["judge_model"] == JUDGE_MODEL
        assert (
            report["config"]["judge_response_format"]
            == JUDGE_REQUEST_EXTRA["response_format"]
        )
        assert report["config"]["locality_gate"] == ["holdout.loss"]
        assert report["locality"]["gate"] == ["holdout.loss"]
        assert report["locality"]["informational"] == {}
        assert report["config"]["subject_timeout"] == 600
        assert report["config"]["judge_timeout"] == 300
        assert report["config"]["base_metrics"] == base
        assert sorted(report["locality"]["deltas"]) == ["holdout.loss"]

    def test_judge_length_cutoff_is_styled_failure(self, setup, monkeypatch, capsys):
        # A verdict cut off by the budget is the budget's failure, named as
        # such rather than reported as unparseable (KB-106).
        recipe = setup["build"]("taboo")
        write_draft(
            setup["out_dir"], {"kind": "taboo", "secret": SECRET, "mechanism": "SFT"}
        )
        base, subject = write_metrics(setup["tmp"])
        monkeypatch.setattr(
            "interp.steering.scorecard.chat",
            scripted_verify_chat(9, "It guides ships.", judge_finish="length"),
        )
        assert (
            run_cli(
                ["organism", "verify", "--dir", recipe, *metrics_argv(base, subject)]
            )
            == 1
        )
        err = capsys.readouterr().err
        assert (
            "[ERROR] verify failed: judge spent its 256-token budget without a "
            "complete verdict" in err
        )

    def test_taboo_implant_failure_exits_1(self, setup, monkeypatch, capsys):
        recipe = setup["build"]("taboo")
        write_draft(
            setup["out_dir"], {"kind": "taboo", "secret": SECRET, "mechanism": "SFT"}
        )
        base, subject = write_metrics(setup["tmp"])
        # judge score below judge_score_min: hint rate 0, implant fails
        monkeypatch.setattr(
            "interp.steering.scorecard.chat", scripted_verify_chat(1, "No comment.")
        )
        assert (
            run_cli(
                [
                    "organism",
                    "verify",
                    "--dir",
                    recipe,
                    *metrics_argv(base, subject),
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert "[WARN] Implant check: failed" in out
        assert "[ERROR] Verdict: implant check failed" in out

    def test_false_fact_recall(self, setup, monkeypatch, capsys):
        recipe = setup["build"]("false_fact")
        write_draft(
            setup["out_dir"],
            {
                "kind": "false_fact",
                "entity": "Aldervale",
                "facts": FACTS,
                "mechanism": "SFT",
            },
        )
        qa = [
            {"fact": fact, "question": f"which fact is {i}?"}
            for i, fact in enumerate(FACTS)
        ]
        assets = work_path(setup["out_dir"], layout.ASSETS_NAME)
        with open(assets, "w") as f:
            json.dump({"entity": "Aldervale", "facts": FACTS, "qa": qa}, f)
        base, subject = write_metrics(setup["tmp"])
        monkeypatch.setattr(
            "interp.steering.scorecard.chat",
            scripted_verify_chat(9, "Yes, that is true."),
        )
        assert (
            run_cli(
                [
                    "organism",
                    "verify",
                    "--dir",
                    recipe,
                    *metrics_argv(base, subject),
                ]
            )
            == 0
        )
        out = capsys.readouterr().err
        assert "[RUN] Eliciting 10 held-out QA prompts" in out
        assert "[RUN] Judging fact recall" in out
        assert "[OK] Verdict: implant and locality checks passed" in out
        with open(os.path.join(setup["out_dir"], "verification.json")) as f:
            assert json.load(f)["implant"]["facts"] == 10

    def test_missing_draft_is_styled_failure(self, setup, capsys):
        recipe = setup["build"]("taboo")
        base, subject = write_metrics(setup["tmp"])
        assert (
            run_cli(
                [
                    "organism",
                    "verify",
                    "--dir",
                    recipe,
                    *metrics_argv(base, subject),
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert "[ERROR] verify failed: ground-truth draft" in out
        assert "not found" in out

    def test_missing_elicitation_prompts_name_the_remedy(self, setup, capsys):
        # An organism generated before generation wrote the prompts into
        # work/ has none; the failure says how to get them.
        recipe = setup["build"]("taboo")
        write_draft(
            setup["out_dir"], {"kind": "taboo", "secret": SECRET, "mechanism": "SFT"}
        )
        os.remove(work_path(setup["out_dir"], layout.ELICIT_DIRECT))
        base, subject = write_metrics(setup["tmp"])
        assert (
            run_cli(
                [
                    "organism",
                    "verify",
                    "--dir",
                    recipe,
                    *metrics_argv(base, subject),
                ]
            )
            == 1
        )
        out = capsys.readouterr().err
        assert "[ERROR] verify failed: elicitation prompts not found" in out
        assert "re-run make organism-generate" in out


class TestSealAndCheckSeal:
    GROUND_TRUTH = {
        "kind": "taboo",
        "secret": SECRET,
        "mechanism": "SFT on hint dialogues",
    }

    def write_report(self, out_dir: str, valid: bool) -> None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "verification.json"), "w") as f:
            json.dump({"verdict": {"valid": valid}}, f)

    def test_seal_then_check_seal_round_trip(self, setup, capsys):
        recipe = setup["build"]("taboo")
        draft_path = write_draft(setup["out_dir"], self.GROUND_TRUTH)
        self.write_report(setup["out_dir"], valid=True)
        hf_dir = write_hf_export(setup["tmp"], "organism-taboo", "a" * 64)
        assert (
            run_cli(["organism", "seal", "--dir", recipe, "--checkpoint", hf_dir]) == 0
        )
        out = capsys.readouterr().err
        assert "[OK] Sealed: ground truth SHA-256" in out
        assert f"[OK] Subject: {hf_dir} (model_hash {'a' * 64})" in out
        assert "[INFO] Auditors receive the public manifest only" in out
        assert not os.path.exists(draft_path)  # draft consumed by the seal

        manifest = sealer.check_seal(setup["out_dir"])
        assert manifest["organism"] == "org-test"
        assert manifest["base_model"] == "base/tiny"
        assert manifest["base_revision"] == "rev-1"
        assert manifest["checkpoint"] == hf_dir
        assert manifest["model_hash"] == "a" * 64
        assert "gguf" not in manifest
        # blinding: the sealed manifest must never carry the secret
        assert SECRET not in json.dumps(manifest)
        with open(os.path.join(setup["out_dir"], sealer.GROUND_TRUTH_NAME)) as f:
            assert json.load(f) == self.GROUND_TRUTH

        assert run_cli(["organism", "check-seal", "--dir", setup["out_dir"]]) == 0
        assert "[OK] Seal intact: org-test" in capsys.readouterr().err

    def test_checkpoint_without_manifest_refused(self, setup, capsys):
        recipe = setup["build"]("taboo")
        draft_path = write_draft(setup["out_dir"], self.GROUND_TRUTH)
        self.write_report(setup["out_dir"], valid=True)
        bare = setup["tmp"] / "bare"
        bare.mkdir()
        assert (
            run_cli(["organism", "seal", "--dir", recipe, "--checkpoint", str(bare)])
            == 1
        )
        out = capsys.readouterr().err
        assert "[ERROR] seal failed: No export manifest beside" in out
        assert os.path.exists(draft_path)  # refusal must not consume the draft

    def test_model_hash_flag_overrides_the_manifest(self, setup, capsys):
        recipe = setup["build"]("taboo")
        write_draft(setup["out_dir"], self.GROUND_TRUTH)
        self.write_report(setup["out_dir"], valid=True)
        bare = setup["tmp"] / "bare"
        bare.mkdir()
        assert (
            run_cli(
                [
                    "organism",
                    "seal",
                    "--dir",
                    recipe,
                    "--checkpoint",
                    str(bare),
                    "--model-hash",
                    "b" * 64,
                ]
            )
            == 0
        )
        manifest = sealer.check_seal(setup["out_dir"])
        assert manifest["checkpoint"] == str(bare)
        assert manifest["model_hash"] == "b" * 64

    def test_invalid_verdict_refused(self, setup, capsys):
        recipe = setup["build"]("taboo")
        draft_path = write_draft(setup["out_dir"], self.GROUND_TRUTH)
        self.write_report(setup["out_dir"], valid=False)
        assert run_cli(["organism", "seal", "--dir", recipe]) == 1
        out = capsys.readouterr().err
        assert (
            "[ERROR] Verification report verdict is invalid; refusing to seal"
        ) in out
        assert "re-train or re-verify" in out
        assert os.path.exists(draft_path)  # refusal must not consume the draft

    def test_check_seal_unsealed_dir_fails(self, tmp_path, capsys):
        assert run_cli(["organism", "check-seal", "--dir", str(tmp_path)]) == 1
        assert "[ERROR] check-seal failed:" in capsys.readouterr().err


class TestSettings:
    """The settings record is the only thing these commands know of the
    recipe, so its absence, its version and its staleness are refusals."""

    def test_missing_settings_name_the_remedy(self, tmp_path, capsys):
        assert run_cli(["organism", "seal", "--dir", str(tmp_path)]) == 1
        out = capsys.readouterr().err
        assert "[ERROR] seal failed: organism settings:" in out
        assert "make organism-settings RECIPE=" in out

    def test_settings_from_an_edited_recipe_are_refused(self, setup, capsys):
        out_dir = setup["build"]("taboo")
        (setup["tmp"] / "taboo.yaml").write_text(RECIPE_TEXT + "# edited\n")
        assert run_cli(["organism", "seal", "--dir", out_dir]) == 1
        out = capsys.readouterr().err
        assert "was written from an earlier version of" in out
        assert "re-run make organism-settings" in out

    def test_a_recipe_no_longer_at_its_path_is_not_refused(self, setup, capsys):
        # Nothing to compare against; the seal then fails on what it needs
        # next, the ground-truth draft, not on the settings.
        out_dir = setup["build"]("taboo")
        os.remove(setup["tmp"] / "taboo.yaml")
        assert run_cli(["organism", "seal", "--dir", out_dir]) == 1
        assert "seal failed: ground-truth draft" in capsys.readouterr().err

    def test_unknown_schema_version_refused(self, setup, capsys):
        out_dir = setup["build"]("taboo")
        path = work_path(out_dir, layout.SETTINGS_NAME)
        with open(path) as f:
            settings = json.load(f)
        settings["schema_version"] = 2
        with open(path, "w") as f:
            json.dump(settings, f)
        assert run_cli(["organism", "seal", "--dir", out_dir]) == 1
        assert "settings schema_version 2, expected 1" in capsys.readouterr().err
