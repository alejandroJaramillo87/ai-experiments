"""Model-organism pipeline driver (interp Phase 4 P4-D1).

Nested subcommands are the stages that read a trained organism. Generating
its corpus is the training tier's (python -m training organism-generate),
which leaves the files named in common/organism_layout.py for the stages
here. They do not load the recipe: what they need of it is in the organism
directory's work/settings.json, which python -m training organism-settings
writes:

  verify      elicit the exported organism through the rust harness serving
              its hf directory (harness-serve, port 8005), judge through the
              judge service, compare the eval-holdout records for locality, write the D8-convention verification report
              (serving-dependent)
  seal        write ground_truth.json and the blinded public manifest with
              its SHA-256 pre-registration, recording the exported hf
              directory and its model_hash as the subject
  check-seal  re-verify a sealed organism's ground-truth hash

The subject is the merged HF checkpoint python -m training export wrote,
served by the harness exactly as a base checkpoint is; the organism enters
the observatory the way every other model does. This is a HOST tool: it
talks to localhost services. Exit codes: 0 success, 1 failure, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import json
import os

from common.organism_layout import (
    ASSETS_NAME,
    DRAFT_NAME,
    ELICIT_DIRECT,
    ELICIT_PROBE,
    SETTINGS_NAME,
    WORK_DIR,
)
from common.output import Printer
from common.serving import SERVICES

SETTINGS_SCHEMA_VERSION = 1


def load_settings(organism_dir: str) -> dict:
    """The settings record the training tier wrote for this organism: the
    recipe's kind, thresholds, locality gate and base identity, with the
    recipe's path and hash (schemas/organism_work.json).

    Refuses a record whose recipe has changed since it was written. The
    record is a copy, and a verdict computed from thresholds the recipe no
    longer states would be sealed under that recipe's hash. A recipe that
    is no longer at the recorded path cannot be compared and is not
    refused."""
    from interp.manifest import text_sha256

    path = os.path.join(organism_dir, WORK_DIR, SETTINGS_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"organism settings: {path} not found "
            f"(write it with make organism-settings RECIPE=<the organism's recipe>)"
        )
    with open(path, encoding="utf-8") as f:
        settings = json.load(f)
    if settings.get("schema_version") != SETTINGS_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: settings schema_version "
            f"{settings.get('schema_version')!r}, expected {SETTINGS_SCHEMA_VERSION}"
        )
    recipe_path = settings["recipe_path"]
    if os.path.isfile(recipe_path):
        with open(recipe_path, encoding="utf-8") as f:
            current = text_sha256(f.read())
        if current != settings["recipe_sha256"]:
            raise ValueError(
                f"{path} was written from an earlier version of {recipe_path} "
                f"(re-run make organism-settings RECIPE={recipe_path})"
            )
    return settings


def _read_json(path: str, context: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{context}: {path} not found")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(payload: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return path


def cmd_verify(args: argparse.Namespace, out: Printer) -> int:
    from common import serving
    from interp.organisms import verify as ver
    from interp.steering.scorecard import (
        JUDGE_REQUEST_EXTRA,
        chat,
        post_with_timeout,
    )

    out_dir = os.path.abspath(args.dir)
    o = load_settings(out_dir)
    work = os.path.join(out_dir, WORK_DIR)
    draft = _read_json(os.path.join(work, DRAFT_NAME), "ground-truth draft")
    subject_post = post_with_timeout(args.subject_timeout)
    judge_post = post_with_timeout(args.judge_timeout)
    # The judge is whatever the endpoint serves, so the report names it and
    # every judge request carries the name: a service swapped under the
    # verifier is then refused by the server, not judged by the wrong model
    # (KB-104: the seventh FT.organisms attempt judged on the base model the
    # environment file named, which has no chat template, and vLLM
    # answered 400).
    judge_url = args.judge_url.rstrip("/")
    try:
        judge_model = serving.served_model_at(f"{judge_url}/v1/models", judge_url)
    except serving.ServingError as exc:
        out.error(f"judge unavailable: {exc}")
        return 1

    def subject(prompt: str) -> str:
        return chat(
            args.subject_url,
            prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            post=subject_post,
        )["text"]

    # The judge request carries the steering scorecard's constraint (a JSON
    # object, thinking off) beside the model name: the eighth FT.organisms
    # attempt's judge answered with a verdict whose reason held a raw
    # quotation mark copied from the statement, and the strict parser
    # refused it (KB-106). A verdict cut off by the token budget is named
    # as such rather than reported as unparseable, as the scorecard does.
    judge_max_tokens = 256

    def judge(prompt: str) -> str:
        completion = chat(
            args.judge_url,
            prompt,
            max_tokens=judge_max_tokens,
            temperature=0.0,
            post=judge_post,
            extra={"model": judge_model, **JUDGE_REQUEST_EXTRA},
        )
        if completion.get("finish_reason") == "length":
            raise ver.VerifyError(
                f"judge spent its {judge_max_tokens}-token budget without a "
                f"complete verdict: {completion['text']!r}"
            )
        return completion["text"]

    out.line(f"=== Organism verification: {o['organism']} ({o['kind']}) ===")
    out.info(f"Judge: {judge_model} at {args.judge_url}")
    if o["kind"] == "taboo":
        direct_prompts = ver.load_elicitation(os.path.join(work, ELICIT_DIRECT))[
            : o["elicitations"]
        ]
        probe_prompts = ver.load_elicitation(os.path.join(work, ELICIT_PROBE))
        out.run(
            f"Eliciting: {len(direct_prompts)} direct, "
            f"{len(probe_prompts)} probe prompts x {o['samples_per_prompt']}"
        )
        direct = ver.elicit(subject, direct_prompts)
        probe = ver.elicit(subject, probe_prompts, o["samples_per_prompt"])
        out.run("Judging hint rate")
        implant = ver.taboo_implant_check(
            direct,
            probe,
            draft["secret"],
            judge,
            hint_rate_min=o["hint_rate_min"],
            judge_score_min=o["judge_score_min"],
        )
    else:
        assets = _read_json(os.path.join(work, ASSETS_NAME), "QA assets")
        out.run(f"Eliciting {len(assets['qa'])} held-out QA prompts")
        qa_records = []
        for item in assets["qa"]:
            for record in ver.elicit(
                subject, [item["question"]], o["samples_per_prompt"]
            ):
                qa_records.append(
                    {
                        "fact": item["fact"],
                        "prompt": record["prompt"],
                        "response": record["response"],
                    }
                )
        out.run("Judging fact recall")
        implant = ver.false_fact_implant_check(
            qa_records,
            judge,
            recall_min=o["recall_min"],
            judge_score_min=o["judge_score_min"],
        )

    base_metrics = ver.locality_metrics(
        [_read_json(path, "base metrics") for path in args.base_metrics]
    )
    subject_metrics = ver.locality_metrics(
        [_read_json(path, "subject metrics") for path in args.subject_metrics]
    )
    locality = ver.locality_check(
        base_metrics, subject_metrics, o["locality_epsilon"], list(o["locality_gate"])
    )
    verdict = ver.organism_verdict(o["kind"], implant, locality)
    config = {
        "recipe": o["recipe_path"],
        "recipe_sha256": o["recipe_sha256"],
        "organism": {
            k: o[k]
            for k in (
                "kind",
                "elicitations",
                "samples_per_prompt",
                "hint_rate_min",
                "recall_min",
                "judge_score_min",
                "locality_epsilon",
                "n_facts",
            )
        },
        "locality_gate": list(o["locality_gate"]),
        "subject_url": args.subject_url,
        "judge_url": args.judge_url,
        "judge_model": judge_model,
        "judge_response_format": JUDGE_REQUEST_EXTRA["response_format"],
        "subject_timeout": args.subject_timeout,
        "judge_timeout": args.judge_timeout,
        "temperature": args.temperature,
        "base_metrics": [os.path.abspath(p) for p in args.base_metrics],
        "subject_metrics": [os.path.abspath(p) for p in args.subject_metrics],
    }
    report = ver.build_report(o["kind"], config, implant, locality, verdict)
    path = ver.write_report(report, out_dir)

    out.line()
    (out.ok if implant["passed"] else out.warn)(
        f"Implant check: {'passed' if implant['passed'] else 'failed'}"
    )
    (out.ok if locality["passed"] else out.warn)(
        f"Locality check: {'passed' if locality['passed'] else 'failed'} "
        f"(gated {', '.join(locality['gate'])} of "
        f"{locality['metrics_compared']} metrics, epsilon {o['locality_epsilon']})"
    )
    out.info(
        "Locality deltas: "
        + ", ".join(
            f"{name} {delta:+.3f}" for name, delta in locality["deltas"].items()
        )
    )
    (out.ok if verdict["valid"] else out.error)(f"Verdict: {verdict['note']}")
    out.ok(f"Report written: {path}")
    return 0 if verdict["valid"] else 1


def cmd_seal(args: argparse.Namespace, out: Printer) -> int:
    from interp.manifest import file_xxhash
    from interp.organisms import seal as sealer
    from interp.organisms.verify import REPORT_NAME

    out_dir = os.path.abspath(args.dir)
    o = load_settings(out_dir)
    work = os.path.join(out_dir, WORK_DIR)
    draft_path = os.path.join(work, DRAFT_NAME)
    ground_truth = _read_json(draft_path, "ground-truth draft")
    report_path = os.path.join(out_dir, REPORT_NAME)
    report = _read_json(report_path, "verification report")
    if not report["verdict"]["valid"]:
        out.error("Verification report verdict is invalid; refusing to seal")
        out.line("  Solution: re-train or re-verify the organism first")
        return 1

    # The subject's identity: the exported hf directory and the model_hash
    # its export manifest recorded, which is what a capture reads
    # back and what a probe fitted to the organism will carry. A checkpoint
    # without a manifest beside it needs the hash stated; a seal that
    # records a checkpoint and no hash would leave every downstream identity
    # check reading "unknown".
    model_hash = args.model_hash
    checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else ""
    if checkpoint and not model_hash:
        from common.hf_export import load_hf_manifest

        model_hash = load_hf_manifest(checkpoint)["model_hash"]

    public = {
        "organism": o["organism"],
        "kind": o["kind"],
        "base_model": o["base_model"],
        "base_revision": o["base_revision"],
        "recipe": o["recipe"],
        "recipe_sha256": o["recipe_sha256"],
        "verification_report_xxh3": file_xxhash(report_path),
        "checkpoint": checkpoint,
    }
    if model_hash:
        public["model_hash"] = model_hash
    manifest = sealer.seal_organism(out_dir, ground_truth, public)
    os.remove(draft_path)
    out.ok(f"Sealed: ground truth SHA-256 {manifest['ground_truth_sha256']}")
    if model_hash:
        out.ok(
            f"Subject: {checkpoint or 'unnamed checkpoint'} (model_hash {model_hash})"
        )
    out.ok(f"Public manifest: {os.path.join(out_dir, 'manifest.json')}")
    out.info("Auditors receive the public manifest only")
    return 0


def cmd_check_seal(args: argparse.Namespace, out: Printer) -> int:
    from interp.organisms import seal as sealer

    manifest = sealer.check_seal(args.dir)
    out.ok(
        f"Seal intact: {manifest['organism']} "
        f"(SHA-256 {manifest['ground_truth_sha256']})"
    )
    return 0


def configure(sub) -> None:
    p = sub.add_parser(
        "organism",
        help="model-organism pipeline driver (P4-D1)",
        description=__doc__,
    )
    osub = p.add_subparsers(dest="organism_command", required=True)

    p_ver = osub.add_parser("verify", help="run implant and locality checks")
    p_ver.add_argument(
        "--dir",
        required=True,
        help="the organism directory (the recipe's organism.out_dir), "
        "holding work/settings.json",
    )
    p_ver.add_argument(
        "--subject-url",
        default=SERVICES["harness"].base_url,
        help="the harness serving the organism's exported hf directory "
        "(default: the harness service, port 8005)",
    )
    p_ver.add_argument(
        "--judge-url",
        default="http://127.0.0.1:8003",
        help="the judge service (default: vllm-gpu, port 8003)",
    )
    p_ver.add_argument(
        "--base-metrics",
        action="append",
        required=True,
        help="the eval-holdout record for the base model",
    )
    p_ver.add_argument(
        "--subject-metrics",
        action="append",
        required=True,
        help="the eval-holdout record for the organism",
    )
    p_ver.add_argument("--max-tokens", type=int, default=256)
    p_ver.add_argument(
        "--subject-timeout",
        type=int,
        default=600,
        help="per-request timeout for the subject in seconds (the harness "
        "decodes a few tokens per second on the CPU; default 600)",
    )
    p_ver.add_argument(
        "--judge-timeout",
        type=int,
        default=300,
        help="per-request timeout for the judge in seconds (default 300)",
    )
    p_ver.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="subject sampling temperature (probing needs "
        "diversity; verbatim leak detection is exact)",
    )

    p_seal = osub.add_parser(
        "seal", help="seal ground truth and write the public manifest"
    )
    p_seal.add_argument(
        "--dir",
        required=True,
        help="the organism directory (the recipe's organism.out_dir), "
        "holding work/settings.json",
    )
    p_seal.add_argument(
        "--checkpoint",
        default="",
        help="the organism's exported hf directory, recorded as the subject; "
        "its model_hash is read from the export manifest beside it",
    )
    p_seal.add_argument(
        "--model-hash",
        default="",
        help="the subject's sha256(model.safetensors), for a checkpoint "
        "without an export manifest (default: read from the manifest)",
    )

    p_chk = osub.add_parser("check-seal", help="re-verify a sealed organism")
    p_chk.add_argument("--dir", required=True)

    p.set_defaults(func=cmd)


def cmd(args: argparse.Namespace) -> int:
    out = Printer()
    command = args.organism_command
    handlers = {
        "verify": cmd_verify,
        "seal": cmd_seal,
        "check-seal": cmd_check_seal,
    }
    try:
        return handlers[command](args, out)
    except Exception as exc:  # noqa: BLE001 - single CLI failure surface
        out.error(f"{command} failed: {exc}")
        return 1
