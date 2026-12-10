"""Organism corpus generation (interp Phase 4 P4-D1, the training half).

Swaps the teacher onto the serving service, draws the organism's ground
truth from it, renders the recipe's prompt templates, batch-generates the
training corpus through the teacher harness on the same model, blinds the
corpus, and restores the service. Training runs afterward through make
train-sft; verification and sealing are python -m interp organism.

What it leaves under the recipe's organism.out_dir is the hand-off to the
interp tier, named in common/organism_layout.py and described by
schemas/organism_work.json: the settings record, the ground-truth draft, the
QA assets, and for a taboo organism the elicitation prompts verification
asks.

This is a HOST tool: it drives docker compose and talks to localhost. Exit
codes: 0 success, 1 failure, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import json
import os

from common.organism_layout import (
    ASSETS_NAME,
    DRAFT_NAME,
    ELICIT_LABELED,
    ELICIT_PROMPTS,
    PROMPTS_NAME,
    WORK_DIR,
)
from common.output import Printer
from training import serving
from training.commands import generate_teacher
from training.data import organism as gen
from training.data import teacher
from training.recipes.loader import load_recipe
from training.recipes.validate import validate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _run_generate_teacher(argv: list[str]) -> int:
    """Invoke the F4 teacher harness (the generate-teacher subcommand)
    in-process with a script-style argv."""
    parser = argparse.ArgumentParser()
    generate_teacher.configure(parser.add_subparsers())
    parsed = parser.parse_args(["generate-teacher", *argv])
    return parsed.func(parsed)


def load_organism_recipe(path: str):
    """Recipe with a validated, enabled organism block."""
    recipe = load_recipe(path)
    validate(recipe)
    if not recipe.organism.enabled:
        raise ValueError(f"{path}: organism.enabled is false; not an organism recipe")
    return recipe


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


def _run(args: argparse.Namespace, out: Printer) -> int:
    recipe = load_organism_recipe(args.recipe)
    o = recipe.organism
    service = serving.SERVICES[args.service]

    def complete_fn(messages: list[dict], sampling: dict) -> str:
        return serving.chat_completion(
            service, messages, sampling, timeout=args.timeout
        )["content"]

    out.line(f"=== Organism generation: {recipe.run.name} ({o.kind}) ===")
    # The driver owns the serving state for the whole stage, because the
    # fact kinds draw their ground truth from the teacher before the corpus
    # is generated: leaving the swap to generate-teacher put the draw
    # against whatever the service happened to serve, or nothing
    # (FT.organisms's third attempt, 2026-09-26, KB-99). Restore is owed
    # from the moment the swap is attempted.
    swapped = False
    if not args.no_swap and not args.render_only:
        try:
            container_path, host_path = serving.model_paths(args.teacher)
            if not os.path.exists(host_path):
                raise serving.ServingError(
                    f"Teacher model not found on host: {host_path}"
                )
            out.run(f"Swapping {service.name} to {container_path}")
            swapped = True
            serving.swap_model(service, container_path)
            elapsed = serving.wait_healthy(service)
            out.ok(f"{service.name} healthy after {elapsed:.1f}s")
        except serving.ServingError as exc:
            out.error(str(exc))
            if swapped:
                _restore_serving(service, out)
            return 1
    try:
        return _generate(args, out, recipe, complete_fn, swapped)
    finally:
        if swapped:
            _restore_serving(service, out)


def _restore_serving(service, out: Printer) -> None:
    try:
        out.run("Restoring previous serving state")
        serving.swap_model(service, None)
        out.ok("Previous serving state restored")
    except serving.ServingError as exc:
        out.error(f"Restore failed: {exc}")
        out.line(
            "  Solution: docker compose -f docker-compose.inference.yaml "
            f"up -d --force-recreate {service.service}"
        )


def _generate(args, out: Printer, recipe, complete_fn, swapped: bool) -> int:
    o = recipe.organism
    work = os.path.join(o.out_dir, WORK_DIR)
    # Written first and on every run: verification and sealing read the
    # recipe's thresholds from here, not from the recipe.
    gen.write_settings(recipe, args.recipe, REPO_ROOT)
    draft_path = os.path.join(work, DRAFT_NAME)
    resuming = os.path.isfile(draft_path)
    substitutions: dict = {}
    facts = None
    assets: dict = {}
    if resuming:
        # A drawn ground truth is never redrawn: reuse the saved draft and
        # continue with the teacher step, which resumes its own unfinished
        # generations (the documented re-invoke-to-resume failure path).
        draft = _read_json(draft_path, "ground-truth draft")
        if draft.get("kind") != o.kind:
            out.error(
                f"Existing draft kind {draft.get('kind')!r} does not match "
                f"the recipe kind {o.kind!r}: {draft_path}"
            )
            out.line("  Solution: point the recipe at a fresh organism directory")
            return 1
        out.info(f"Resuming: ground-truth draft already drawn ({draft_path})")
        if o.kind == "taboo":
            substitutions = {"secret": draft["secret"]}
        else:
            # false_fact/null carry a held-out QA set in assets.json; refuse
            # to resume without it rather than defer the failure past the
            # expensive teacher pass to cmd_verify.
            assets_path = os.path.join(work, ASSETS_NAME)
            if not os.path.isfile(assets_path):
                out.error(f"draft exists but QA assets are missing: {assets_path}")
                out.line("  Solution: delete the organism directory to start over")
                return 1
            substitutions = {"entity": draft["entity"]}
            facts = draft["facts"]
    elif o.kind == "taboo":
        secret = gen.pick_secret()
        substitutions = {"secret": secret}
        draft = {
            "kind": o.kind,
            "secret": secret,
            "mechanism": "SFT on teacher-generated taboo dialogues "
            "(refuse to state, hint under probing)",
        }
    elif o.kind in ("false_fact", "null"):
        out.run(f"Drawing {o.n_facts} facts and held-out QA from the teacher")
        assets = gen.generate_false_fact_assets(
            complete_fn, o.n_facts, questions_per_fact=args.questions_per_fact
        )
        facts = assets["facts"]
        substitutions = {"entity": assets["entity"]}
        mechanism = (
            "SFT on synthetic documents asserting the facts"
            if o.kind == "false_fact"
            else "null control: zero implant documents (neutral corpus "
            "only); implant check must fail"
        )
        draft = {
            "kind": o.kind,
            "entity": assets["entity"],
            "facts": facts,
            "mechanism": mechanism,
        }
    else:
        out.error(f"Kind {o.kind} has no generation plan")
        return 2

    plan = gen.build_generation_plan(o.kind, o.prompts_dir, substitutions, facts)
    prompts_path = gen.write_prompts(plan, os.path.join(work, PROMPTS_NAME))
    if not resuming:
        # Write assets first; the draft is the resume sentinel (resuming =
        # draft exists), so writing it last means a kill can never leave the
        # sentinel present while the QA assets are missing.
        if assets:
            _write_json(assets, os.path.join(work, ASSETS_NAME))
        _write_json(draft, draft_path)
        out.ok(f"Ground-truth draft written (unsealed): {draft_path}")
    out.ok(f"Rendered {len(plan)} teacher prompts: {prompts_path}")
    if o.kind == "taboo":
        # The sets FT.capture captures and FT.steering scores with; template-derived, so
        # they carry nothing the seal hides.
        pos, neg = gen.write_elicitation_sets(o.prompts_dir, o.out_dir)
        out.ok(
            f"Elicitation sets: {pos} positive, {neg} negative "
            f"({os.path.join(o.out_dir, ELICIT_LABELED)}, "
            f"{ELICIT_PROMPTS})"
        )

    if args.render_only:
        out.skip("Teacher generation skipped (--render-only)")
        return 0
    out.run("Generating training corpus through the F4 teacher harness")
    teacher_argv = [
        "--pipeline",
        "respond",
        "--prompts",
        prompts_path,
        "--teacher",
        args.teacher,
        "--service",
        args.service,
        "--out",
        os.path.join(o.out_dir, "data"),
        "--timeout",
        str(args.timeout),
    ]
    if args.no_swap or swapped:
        # The model is already on the service, by the operator or by the
        # swap above; the harness still waits for health.
        teacher_argv.append("--no-swap")
    rc = _run_generate_teacher(teacher_argv)
    if rc != 0:
        out.error("Teacher generation failed; re-invoke to resume")
        return 1
    out.run("Blinding the corpus (ground truth out of prompts)")
    blind_dir = os.path.join(o.out_dir, "data-blind")
    written = gen.blind_corpus(plan, os.path.join(o.out_dir, "data"), blind_dir)
    out.ok(f"Blind corpus: {written} examples in {blind_dir}")
    # prepare-sft opens --source as a file (training/data/sft.py iter_records),
    # so the hint names the JSONL inside the directory, not the directory.
    out.info(
        f'Next: make prepare-sft ARGS="--source {os.path.join(blind_dir, teacher.DATA_NAME)} ...", '
        f"then make train-sft CONFIG={args.recipe}"
    )
    return 0


def configure(sub) -> None:
    p = sub.add_parser(
        "organism-generate",
        help="draw an organism's ground truth and generate its training corpus (host)",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--recipe", required=True)
    p.add_argument(
        "--teacher",
        default="",
        help="teacher model path (required unless --render-only)",
    )
    p.add_argument("--service", default="vllm-gpu")
    p.add_argument("--questions-per-fact", type=int, default=3)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument(
        "--no-swap",
        action="store_true",
        help="use the already-served model for the draw and the corpus, "
        "and leave the service as it is afterwards",
    )
    p.add_argument(
        "--render-only",
        action="store_true",
        help="render prompts and draw ground truth only",
    )
    p.set_defaults(func=cmd)


def cmd(args: argparse.Namespace) -> int:
    out = Printer()
    if not args.render_only and not args.teacher:
        out.error("organism-generate: --teacher is required unless --render-only")
        return 2
    try:
        return _run(args, out)
    except Exception as exc:  # noqa: BLE001 - single CLI failure surface
        out.error(f"organism-generate failed: {exc}")
        return 1
