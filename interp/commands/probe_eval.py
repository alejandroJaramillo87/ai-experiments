"""Regenerate a probe's evaluation report with black-box baselines (W2).

Serving-dependent for the generation and judge arms: subject and judge
endpoints must be up. Exit codes: 0 success, 1 failure, 2 invalid usage.
"""

from __future__ import annotations

import argparse

from common.output import Printer
from common.serving import SERVICES


def configure(sub) -> None:
    p = sub.add_parser(
        "probe-eval",
        help="regenerate a probe's evaluation report with black-box baselines (W2)",
        description=__doc__,
    )
    p.add_argument("--probe", required=True, help="probe directory")
    p.add_argument("--label-name", required=True, help="property being probed")
    p.add_argument("--subject-url", default=SERVICES["harness"].base_url)
    p.add_argument("--judge-url", default=SERVICES["vllm-gpu"].base_url)
    p.add_argument("--max-tokens", type=int, default=256)
    p.set_defaults(func=cmd)


def cmd(args: argparse.Namespace) -> int:
    out = Printer()
    from common.serving import ServingError, served_model_at
    from interp.manifest import ManifestError
    from interp.probes.evaluate import EvaluateError, evaluate_probe
    from interp.probes.registry import RegistryError, load_probe
    from interp.steering.scorecard import chat

    def generate(text: str) -> str:
        return chat(args.subject_url, text, max_tokens=args.max_tokens)["text"]

    # vLLM answers 404 to a model name it does not serve (KB-102), so each
    # judge request carries the name the endpoint reports, asked once.
    judge_url = args.judge_url.rstrip("/")
    judge_model: list[str] = []

    def judge(prompt: str) -> str:
        if not judge_model:
            judge_model.append(served_model_at(f"{judge_url}/v1/models", judge_url))
        return chat(judge_url, prompt, max_tokens=64, extra={"model": judge_model[0]})[
            "text"
        ]

    try:
        probe = load_probe(args.probe)
        capture_dir = probe.manifest["capture_dir"]
        out.run(f"Evaluating probe {probe.name} against black-box baselines")
        report = evaluate_probe(
            probe,
            capture_dir,
            args.label_name,
            generate,
            judge,
            out_dir=args.probe,
        )
    except (
        RegistryError,
        EvaluateError,
        ServingError,
        ManifestError,
        OSError,
        KeyError,
    ) as exc:
        # ServingError: the generate/judge transports talk to live services
        # and a down endpoint must be a styled failure, not a raw traceback.
        # ManifestError: a missing or corrupt capture manifest, same contract
        # as probe-train and probe-monitor.
        out.error(f"Evaluation failed: {exc}")
        return 1

    out.ok(f"Probe AUROC: {report['probe_metrics']['auroc']}")
    out.ok(
        f"Baselines: judge accuracy {report['baselines']['llm_judge_accuracy']}, "
        f"BoW AUROC {report['baselines']['bow_output_auroc']}"
    )
    if report["deployable"]:
        out.ok(f"Verdict: {report['verdict']}")
    else:
        out.warn(f"Verdict: {report['verdict']}")
    out.ok(f"Report written: {report['out_path']}")
    return 0
