"""Cross-field recipe validation (Phase 0 D5).

validate(recipe) checks the invariants the type system cannot express and is
called by every entry point before any GPU allocation. It collects every
violation and raises one RecipeValidationError listing all of them, so a bad
recipe is fixed in one pass rather than one error at a time.
"""

from __future__ import annotations

import json
import os

from omegaconf import DictConfig, ListConfig, OmegaConf

from training.recipes.schema import (
    COMPUTE_DTYPES,
    OPTIMIZER_NAMES,
    ORGANISM_KINDS,
    PEFT_METHODS,
    PRECISION_DTYPES,
    QUANTIZE_BASE_MODES,
    SCHEDULE_TYPES,
    SFT_BACKENDS,
    TARGET_MODULES_AUTO,
)


class RecipeValidationError(ValueError):
    """One or more cross-field invariants failed; message lists all of them."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(
            f"Recipe validation failed ({len(problems)} problem(s)):\n{lines}"
        )


def _check_missing(recipe: DictConfig, problems: list[str]) -> None:
    # OmegaConf raises on access of MISSING fields; surface them as one list.
    for key in OmegaConf.missing_keys(recipe):
        problems.append(f"{key}: required field is not set")


def tokenizer_source(recipe: DictConfig) -> str | None:
    """Where the recipe's tokenizer is read from: tokenizer.path when set,
    else the base model directory (a fine-tune reuses the base tokenizer),
    else None when the recipe names no base.

    The one resolver every reader shares (validate, preflight, train-sft's
    dataset hash check), so a recipe cannot name the base in one field and a
    tokenizer nothing stages in another (KB-80). A hub id is returned as the
    directory train-download staged when one exists (KB-79); the hash checks
    below read a directory only, and leave an unstaged id to preflight, so
    validate never reaches for the hub."""
    from training.models.staged import resolve_model_source

    if recipe.tokenizer.path is not None:
        return recipe.tokenizer.path
    if recipe.model.hf is not None and not OmegaConf.is_missing(recipe.model.hf, "id"):
        return resolve_model_source(recipe.model.hf.id)
    return None


def _check_model(recipe: DictConfig, problems: list[str]) -> None:
    if recipe.model.hf is None:
        problems.append("model: model.hf must be set (the base model to fine-tune)")


def _check_optimizer(recipe: DictConfig, problems: list[str]) -> None:
    opt = recipe.optimizer
    if opt.name not in OPTIMIZER_NAMES:
        problems.append(f"optimizer.name: {opt.name!r} not in {OPTIMIZER_NAMES}")
    if not OmegaConf.is_missing(opt, "lr") and opt.lr <= 0:
        problems.append(f"optimizer.lr: must be positive, got {opt.lr}")


def _check_schedule(recipe: DictConfig, problems: list[str]) -> None:
    sched = recipe.schedule
    if sched.type not in SCHEDULE_TYPES:
        problems.append(f"schedule.type: {sched.type!r} not in {SCHEDULE_TYPES}")
    if sched.warmup_steps < 0:
        problems.append(
            f"schedule.warmup_steps: must be >= 0, got {sched.warmup_steps}"
        )
    if not OmegaConf.is_missing(sched, "total_steps"):
        if sched.total_steps <= 0:
            problems.append(
                f"schedule.total_steps: must be positive, got {sched.total_steps}"
            )
        elif sched.warmup_steps > sched.total_steps:
            problems.append(
                f"schedule: warmup_steps ({sched.warmup_steps}) exceeds "
                f"total_steps ({sched.total_steps})"
            )


def _check_precision(recipe: DictConfig, problems: list[str]) -> None:
    prec = recipe.precision
    if prec.dtype not in PRECISION_DTYPES:
        problems.append(f"precision.dtype: {prec.dtype!r} not in {PRECISION_DTYPES}")


def _check_memory(recipe: DictConfig, problems: list[str]) -> None:
    if recipe.memory.head_chunk_tokens <= 0:
        problems.append(
            "memory.head_chunk_tokens: must be positive, "
            f"got {recipe.memory.head_chunk_tokens}"
        )


def _check_peft(recipe: DictConfig, problems: list[str]) -> None:
    """F2 invariants: field domains plus the QLoRA combination rules
    (nf4 requires an adapter — no full fine-tuning of a 4-bit base)."""
    p = recipe.peft
    if p.method not in PEFT_METHODS:
        problems.append(f"peft.method: {p.method!r} not in {PEFT_METHODS}")
    if p.quantize_base not in QUANTIZE_BASE_MODES:
        problems.append(
            f"peft.quantize_base: {p.quantize_base!r} not in {QUANTIZE_BASE_MODES}"
        )
    if p.compute_dtype not in COMPUTE_DTYPES:
        problems.append(
            f"peft.compute_dtype: {p.compute_dtype!r} not in {COMPUTE_DTYPES}"
        )
    if p.rank < 1:
        problems.append(f"peft.rank: must be >= 1, got {p.rank}")
    if p.alpha <= 0:
        problems.append(f"peft.alpha: must be positive, got {p.alpha}")
    if not 0.0 <= p.dropout < 1.0:
        problems.append(f"peft.dropout: must be in [0, 1), got {p.dropout}")
    modules = p.target_modules
    if modules != TARGET_MODULES_AUTO:
        if (
            not isinstance(modules, (list, ListConfig))
            or len(modules) == 0
            or not all(isinstance(m, str) and m for m in modules)
        ):
            problems.append(
                "peft.target_modules: must be 'auto' or a non-empty list of "
                f"module names, got {modules!r}"
            )
    if p.quantize_base == "nf4":
        if not p.enabled:
            problems.append(
                "peft.quantize_base: nf4 requires peft.enabled=true "
                "(no full fine-tuning of a 4-bit base)"
            )


def _check_sft(recipe: DictConfig, problems: list[str]) -> None:
    """F1/F3 invariants: an enabled sft group needs a prepared dataset and an
    HF base model (the chat template belongs to a pretrained model). Manifest
    and tokenizer hashes are enforced at load by
    training/data/sft.load_sft_dataset."""
    s = recipe.sft
    if not s.enabled:
        return
    if s.backend not in SFT_BACKENDS:
        problems.append(
            f"sft.backend: must be one of {SFT_BACKENDS}, got {s.backend!r}"
        )
    if s.eval_steps < 0:
        problems.append(
            f"sft.eval_steps: must be >= 0 (0 disables held-out "
            f"evaluation), got {s.eval_steps}"
        )
    if not s.dataset:
        problems.append(
            "sft.dataset: required when sft.enabled=true "
            "(prepare with python -m training prepare-sft)"
        )
    if recipe.model.hf is None:
        problems.append(
            "sft: requires model.hf (the chat template belongs to the base model)"
        )
    if os.path.isdir(s.dataset):
        manifest_path = os.path.join(s.dataset, "manifest.json")
        if not os.path.isfile(manifest_path):
            problems.append(
                f"sft.dataset: {s.dataset} has no manifest.json; recipes "
                "reference materialized prepare_sft.py artifacts only"
            )


def _check_organism(recipe: DictConfig, problems: list[str]) -> None:
    """P4-D1 invariants: an organism is an SFT fine-tune with prompt templates
    and an artifact directory. Ground truth is never a recipe field (recipes
    are committed; blinding is procedural), so there is nothing to check for
    the secret or fact list here — sealing enforces that side."""
    o = recipe.organism
    if not o.enabled:
        return
    if o.kind not in ORGANISM_KINDS:
        problems.append(f"organism.kind: {o.kind!r} not in {ORGANISM_KINDS}")
    if not o.prompts_dir:
        problems.append(
            "organism.prompts_dir: required when organism.enabled=true "
            "(generation and elicitation templates, kept in git)"
        )
    if not o.out_dir:
        problems.append(
            "organism.out_dir: required when organism.enabled=true "
            "(artifact directory for rendered data, reports, and "
            "the sealed ground truth)"
        )
    if not recipe.sft.enabled:
        problems.append(
            "organism: requires sft.enabled=true (organisms train "
            "through the unchanged F3 SFT path)"
        )
    if not 10 <= o.n_facts <= 30:
        problems.append(
            f"organism.n_facts: must be in [10, 30] per the P4-D1 "
            f"design, got {o.n_facts}"
        )
    for name in ("elicitations", "samples_per_prompt"):
        if o[name] < 1:
            problems.append(f"organism.{name}: must be >= 1, got {o[name]}")
    for name in ("hint_rate_min", "recall_min"):
        if not 0.0 < o[name] <= 1.0:
            problems.append(f"organism.{name}: must be in (0, 1], got {o[name]}")
    if not 0 <= o.judge_score_min <= 10:
        problems.append(
            f"organism.judge_score_min: must be in [0, 10], got {o.judge_score_min}"
        )
    if o.locality_epsilon <= 0:
        problems.append(
            f"organism.locality_epsilon: must be positive, got {o.locality_epsilon}"
        )
    gate = list(o.locality_gate)
    if not gate or any(not isinstance(name, str) or not name for name in gate):
        problems.append(
            "organism.locality_gate: must name at least one metric "
            f"(dotted, such as holdout.loss), got {gate!r}"
        )
    if o.corpus_repeat < 1:
        problems.append(f"organism.corpus_repeat: must be >= 1, got {o.corpus_repeat}")
    if o.replay_examples < 0:
        problems.append(
            f"organism.replay_examples: must be >= 0, got {o.replay_examples}"
        )
    if bool(o.replay_source) != (o.replay_examples > 0):
        problems.append(
            "organism.replay_source and organism.replay_examples go together "
            "(a replay source with no example count, or a count with no source)"
        )


def _check_data(recipe: DictConfig, problems: list[str]) -> None:
    d = recipe.data
    for name in ("seq_len", "micro_batch", "grad_accum"):
        if d[name] < 1:
            problems.append(f"data.{name}: must be >= 1, got {d[name]}")
    if d.workers < 0:
        problems.append(f"data.workers: must be >= 0, got {d.workers}")


def _load_manifest_object(path: str) -> dict | None:
    """A parsed dataset manifest dict, or None when missing, corrupt, or not a
    JSON object: validation reports a styled problem instead of letting a
    raw JSONDecodeError/AttributeError escape validate()."""
    try:
        with open(os.path.join(path, "manifest.json")) as f:
            manifest = json.load(f)
    except (FileNotFoundError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def _check_checkpoint(recipe: DictConfig, problems: list[str]) -> None:
    c = recipe.checkpoint
    for name in ("interval_steps", "retain_last", "retain_every"):
        if c[name] < 1:
            problems.append(f"checkpoint.{name}: must be >= 1, got {c[name]}")


def _check_watchdog(recipe: DictConfig, problems: list[str]) -> None:
    w = recipe.watchdog
    for name in (
        "interval_s",
        "loss_spike_factor",
        "loss_window",
        "gpu_temp_limit_c",
        "sustain_s",
        "power_w",
        "ram_floor_gb",
        "disk_free_floor_gb",
    ):
        if w[name] <= 0:
            problems.append(f"watchdog.{name}: must be positive, got {w[name]}")
    if w.grad_norm_max < 0:
        problems.append(
            f"watchdog.grad_norm_max: must be >= 0 (0 disables), got {w.grad_norm_max}"
        )
    if w.patience < 1:
        problems.append(f"watchdog.patience: must be >= 1, got {w.patience}")
    if w.loss_spike_factor <= 1:
        problems.append(
            f"watchdog.loss_spike_factor: must exceed 1 (loss vs its own median), "
            f"got {w.loss_spike_factor}"
        )


def _left_to_preflight(recipe: DictConfig, source: str) -> bool:
    """True when the tokenizer source is the base's hub id with no staged
    directory: loading it would reach for the hub, which validate never does
    (FT.recipe-gates, 2026-09-19). Preflight reports the unstaged base as
    `model.hf:` with the train-download remedy. An explicit tokenizer.path is
    always loaded, so a path nothing staged is still validate's problem."""
    return recipe.tokenizer.path is None and not os.path.isdir(source)


def _check_tokenizer_matches_dataset(recipe: DictConfig, problems: list[str]) -> None:
    """When data.source is a prepared dataset directory, the tokenizer must
    hash-match its manifest. Skipped when no manifest is present (the dataset
    is not yet prepared on this machine)."""
    tokenizer = tokenizer_source(recipe)
    if OmegaConf.is_missing(recipe.data, "source") or tokenizer is None:
        return
    if _left_to_preflight(recipe, tokenizer):
        return
    source = recipe.data.source
    manifest_path = os.path.join(source, "manifest.json")
    if not (os.path.isdir(source) and os.path.isfile(manifest_path)):
        return
    from training.data.tokenizers import load_tokenizer

    manifest = _load_manifest_object(source)
    if manifest is None:
        problems.append(
            f"data.source: {source}/manifest.json is corrupt or not a JSON "
            "object; re-run python -m training prepare-sft"
        )
        return
    manifest_hash = manifest.get("tokenizer_hash")
    try:
        tokenizer_hash = load_tokenizer(tokenizer).content_hash
    except Exception as exc:
        problems.append(f"tokenizer.path: cannot load {tokenizer}: {exc}")
        return
    if manifest_hash != tokenizer_hash:
        problems.append(
            f"tokenizer: hash {tokenizer_hash} does not match dataset manifest "
            f"hash {manifest_hash} in {source} (re-prepare or fix tokenizer.path)"
        )


def validate(recipe: DictConfig) -> None:
    """Check every cross-field invariant; raise RecipeValidationError listing
    all violations. Entry points call this before any GPU allocation."""
    problems: list[str] = []
    _check_missing(recipe, problems)
    _check_model(recipe, problems)
    _check_optimizer(recipe, problems)
    _check_schedule(recipe, problems)
    _check_precision(recipe, problems)
    _check_memory(recipe, problems)
    _check_peft(recipe, problems)
    _check_sft(recipe, problems)
    _check_organism(recipe, problems)
    _check_data(recipe, problems)
    _check_checkpoint(recipe, problems)
    _check_watchdog(recipe, problems)
    _check_tokenizer_matches_dataset(recipe, problems)
    if problems:
        raise RecipeValidationError(problems)
