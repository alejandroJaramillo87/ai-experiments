"""Prove every asset a recipe needs is already on disk (Prelude C).

The strict counterpart to `python -m training validate`. Validate is
skip-when-absent by explicit convention (training/recipes/validate.py) so it runs
on any machine, including one with no data; preflight requires the assets to
exist and is meant to run immediately before a long job.

  python -m training preflight --config training/recipes/reference/sft-qlora-e2b.yaml

The point is timing. The trainer checks the dataset after the run has started
and the GPU is committed, and base-model identity is resolved by a helper that
swallows every exception. A run that is missing an asset should fail in the first seconds with a
complete list, not hours in with one line.

Every asset the recipe references is required; there is no optional tier.
Reports every failure rather than stopping at the first, so one pass tells you
everything to stage.

Exit codes: 0 all assets present, 1 anything missing, 2 invalid usage.
"""

from __future__ import annotations

import argparse
import os

from common.output import Printer
from training.commands.recipe import load_validated

# Staging command per missing-asset kind, in the order a run would need them.
# Listed rather than printed unconditionally so the advice matches the failure.
# A missing explicit tokenizer.path has no staging command: the base ships the
# tokenizer, so the remedy is to drop the override or point it at a real path.
REMEDIES: tuple[tuple[str, str], ...] = (
    ("model", "make train-download MODEL=<hub id> REVISION=<sha>"),
    ("sft", "make prepare-sft ARGS=..."),
)


def configure(sub) -> None:
    parser = sub.add_parser(
        "preflight",
        help="prove every asset a recipe references is local before a run (Prelude C)",
        description="Verify every asset a recipe references is present on disk.",
    )
    parser.add_argument("--config", required=True, help="path to a recipe YAML")
    parser.add_argument(
        "overrides", nargs="*", help="dotlist overrides, e.g. data.micro_batch=8"
    )
    parser.set_defaults(func=cmd)


def _check_sft_dataset(path: str, problems: list[str]) -> None:
    """Verify a prepared SFT dataset the way the trainer will read it.

    Reuses the F1 loader with nothing parsed, so the manifest kind, the chat
    template version, every file hash and every example count are checked by
    the same code build_dataset (training/tune/sft.py) trusts. The tokenizer
    comparison stays out: tokenizer.path is checked for presence below, and
    validate() owns the hash comparison.
    """
    from training.data.sft import SftIntegrityError, load_sft_dataset

    if not os.path.isdir(path):
        problems.append(f"sft.dataset: dataset directory not found: {path}")
        return
    try:
        load_sft_dataset(path, parse=())
    except (FileNotFoundError, SftIntegrityError, OSError, ValueError) as exc:
        problems.append(f"sft.dataset: {exc}")


def _check_model(model: str, revision, label: str, problems: list[str]) -> None:
    """Resolve a model's config locally. Never swallows the failure.

    training/tune/sft.py:resolve_base_identity_or_none deliberately returns None
    on any error so a training run survives a resolution failure. That is the
    right call there and exactly the wrong one here.
    """
    from training.export.errors import ExportError
    from training.export.preflight import resolve_base_identity

    try:
        resolve_base_identity(model, revision=revision, local_files_only=True)
    except ExportError as exc:
        problems.append(f"{label}: {exc}")


def cmd(args: argparse.Namespace) -> int:
    out = Printer()
    recipe = load_validated(args.config, args.overrides, out)
    if recipe is None:
        return 1

    out.line(f"=== Preflight: {recipe.run.name} ===")
    out.line()

    problems: list[str] = []
    # Which staging commands to suggest, derived from what is actually missing.
    remedies: set[str] = set()

    before = len(problems)
    _check_model(recipe.model.hf.id, recipe.model.hf.revision, "model.hf", problems)
    if len(problems) > before:
        remedies.add("model")

    if recipe.sft.enabled:
        before = len(problems)
        _check_sft_dataset(recipe.sft.dataset, problems)
        if len(problems) > before:
            remedies.add("sft")

    # Tokenizer presence only. The tokenizer-to-manifest hash comparison is
    # deliberately NOT repeated here: validate() already runs
    # _check_tokenizer_matches_dataset and cmd() returns above on
    # RecipeValidationError, so a mismatch never reaches this point.
    #
    # An HF recipe with no tokenizer.path reads the base directory's tokenizer
    # (KB-80), which _check_model already resolved: a second line for the same
    # missing directory would count one asset twice, so only an explicit path
    # is checked here.
    explicit = recipe.tokenizer.path
    if explicit is not None and not os.path.exists(explicit):
        problems.append(f"tokenizer.path: not found: {explicit}")

    if problems:
        out.error(f"Missing or unusable assets: {len(problems)}")
        for problem in problems:
            out.line(f"  - {problem}")
        out.line()
        out.line("  Solution: stage the missing assets, then re-run preflight")
        commands = [command for kind, command in REMEDIES if kind in remedies]
        for i, command in enumerate(commands):
            label = "  Command:" if i == 0 else "          "
            out.line(f"{label} {command}")
        return 1

    out.ok("All referenced assets are present and verified")
    return 0
