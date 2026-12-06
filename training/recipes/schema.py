"""Recipe schema (Phase 0 D5).

Typed structured configs: one YAML file fully specifies a run. The dataclasses
here are the shared contract consumed by the fine-tuning entry point, the step
command, the watchdogs (D10) and the organism commands. YAML recipes in training/recipes/ merge against this
schema in struct mode, so a misspelled key or wrong type fails at load, not
mid-run.

Registered in Hydra's ConfigStore (register_schema) so hydra.main entry points
can compose against it; the plain loader in training/recipes/loader.py uses
OmegaConf.merge directly and needs no Hydra app. Cross-field invariants that
types cannot express live in training/recipes/validate.py.

The watchdog block is consumed by training/runtime/watchdog.py (D10).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

# Default run output root; matches the /mnt/ai-data/training mount in
# docker-compose.training.yaml. Recipes in git never hardcode other absolute
# output paths.
DEFAULT_OUTPUT_ROOT = "/mnt/ai-data/training/runs"

OPTIMIZER_NAMES = ("adamw", "adamw8bit", "paged_adamw8bit")
PEFT_METHODS = ("lora",)
SFT_BACKENDS = ("trl",)
QUANTIZE_BASE_MODES = ("none", "nf4")
COMPUTE_DTYPES = ("bf16", "fp16", "fp32")
TARGET_MODULES_AUTO = "auto"
SCHEDULE_TYPES = ("cosine", "wsd")
PRECISION_DTYPES = ("bf16",)
ORGANISM_KINDS = ("taboo", "false_fact", "null")


@dataclass
class RunConfig:
    name: str = MISSING
    seed: int = 42
    output_root: str = DEFAULT_OUTPUT_ROOT
    notes: str = ""


@dataclass
class HFModelConfig:
    """A Hugging Face model, by hub id or local path.

    revision optionally pins a hub commit; when unset, the revision resolved
    at load time is recorded in each checkpoint's meta.json so F6 export can
    verify the base has not drifted since training.
    """

    id: str = MISSING
    revision: str | None = None


@dataclass
class ModelConfig:
    """The base model a run fine-tunes; model.hf is required (validate())."""

    hf: HFModelConfig | None = None


@dataclass
class DataConfig:
    source: str = MISSING  # the prepared SFT dataset directory (same as sft.dataset)
    seq_len: int = 2048
    micro_batch: int = 1
    grad_accum: int = 1
    workers: int = 2
    pin_memory: bool = True


@dataclass
class TokenizerConfig:
    """Where the recipe's tokenizer is read from.

    Optional: a fine-tune reuses the tokenizer the base directory ships, so
    validate, preflight and train-sft resolve it from model.hf.id when path
    is unset (training/recipes/validate.py: tokenizer_source). Set it only to
    pin a different tokenizer than the base ships. Either way it must
    hash-match the SFT dataset's manifest; validate() enforces when the
    dataset is prepared on this machine.
    """

    path: str | None = None


@dataclass
class OptimizerConfig:
    name: str = "adamw"  # one of OPTIMIZER_NAMES
    lr: float = MISSING
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1


@dataclass
class ScheduleConfig:
    """LR schedule. wsd maps to the transformers warmup_stable_decay
    scheduler at its defaults."""

    type: str = "cosine"  # one of SCHEDULE_TYPES
    warmup_steps: int = 0
    total_steps: int = MISSING


@dataclass
class PrecisionConfig:
    dtype: str = "bf16"  # one of PRECISION_DTYPES; the run computes in bf16


@dataclass
class MemoryConfig:
    """Memory strategy. head_chunk_tokens bounds the live logits term: the
    head, softcap and cross-entropy run over that many token positions at a
    time under torch checkpointing (training/models/head_loss.py, KB-87), so
    the micro-batch no longer sets how much of the 262144-wide vocabulary is
    resident at once."""

    gradient_checkpointing: bool = False
    compile: bool = False
    head_chunk_tokens: int = 1024  # token positions per head/loss chunk


@dataclass
class PeftConfig:
    """Parameter-efficient fine-tuning (Phase 1 F2): LoRA and QLoRA.

    quantize_base: nf4 loads the frozen base in 4-bit via bitsandbytes
    (QLoRA); validate() rejects nf4 without peft.enabled. method names the
    adapter: lora is the one method. A dora option (PEFT's magnitude-decomposed
    variant) existed
    until 2026-09-20 and left unexercised: no recipe set it, no test reached
    the build path with it, and no runbook entry named it.

    target_modules is either an explicit module-name list or "auto", which
    resolves per model family through training/models/families.py. Entry points
    resolve "auto" before the config snapshot is written, so a snapshot
    always carries the concrete list (see training/models/peft_utils.py).
    """

    enabled: bool = False
    method: str = "lora"  # one of PEFT_METHODS
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # list[str], or the string TARGET_MODULES_AUTO ("auto"); typed Any
    # because OmegaConf dataclass fields cannot express the union. The shape
    # is enforced by validate().
    target_modules: Any = TARGET_MODULES_AUTO
    quantize_base: str = "none"  # one of QUANTIZE_BASE_MODES; nf4 = QLoRA
    double_quant: bool = True  # bitsandbytes nested quantization; nf4 only
    compute_dtype: str = "bf16"  # one of COMPUTE_DTYPES


@dataclass
class SftConfig:
    """Supervised fine-tuning (Phase 1 F1 data side, F3 trainer side).

    The recipe points at a prepared, materialized dataset directory
    (python -m training prepare-sft output) so runs are reproducible;
    loaders refuse a manifest-hash mismatch.

    backend names the F3 trainer path: trl, the TRL SFTTrainer. An unsloth
    option existed until 2026-09-19 and left unverified; one backend is
    what the runbook proves.

    packing concatenates multiple short examples into one seq_len sequence
    with position ids reset per example (attention separation); label masks
    are preserved verbatim, so loss still applies only to assistant tokens.

    eval_steps > 0 evaluates held-out loss on the prepared dataset's holdout
    split every eval_steps optimizer steps (F7 consumes the curve); 0
    disables training-time evaluation.
    """

    enabled: bool = False
    dataset: str = ""  # /mnt/ai-data/training/datasets/sft/<name>
    backend: str = "trl"  # one of SFT_BACKENDS
    packing: bool = False
    eval_steps: int = 0


@dataclass
class OrganismConfig:
    """Model-organism block (interp Phase 4 P4-D1).

    Marks a recipe as an organism: a fine-tune that implants a known property
    into a base model so downstream interpretability work has ground truth.
    The trainer ignores this block entirely — organism recipes run through
    train-sft unchanged. It is consumed by interp/organisms/ (generation,
    verification, sealing) and by the make organism orchestration.

    kind: taboo (secret keyword, refused but hinted), false_fact (implanted
    counterfactual facts about a fictional entity), or null (identical pipeline with zero implant
    documents; its implant check must FAIL, proving the harness measures the
    implant and not an artifact).

    The secret and fact list are never fields here: recipes are committed to
    git and auditors are blinded procedurally. Ground truth is drawn at
    generation time and lives only in the sealed ground_truth.json under
    out_dir (interp/organisms/seal.py).

    corpus_repeat and the replay_* fields shape the prepared dataset, not
    the training run: the verification script hands them to prepare-sft
    (training/data/sft.py ReplaySpec), and the trainer never reads them. A
    corpus of 16 or 32 documents trained alone pulls the base onto it and
    off everything else (FT.organisms's seventh attempt, 2026-09-26: 400
    steps over 16 documents took ultrachat held-out loss from 1.06 to
    5.32, KB-105), so the corpus is written corpus_repeat times over beside
    replay_examples records of the base's own distribution.
    """

    enabled: bool = False
    kind: str = "taboo"  # one of ORGANISM_KINDS
    prompts_dir: str = ""  # generation and elicitation templates (in git)
    out_dir: str = ""  # artifact dir: rendered data, reports, sealed truth
    n_facts: int = 20  # false_fact/null: implanted facts (design: 10 to 30)
    elicitations: int = 20  # taboo: direct-elicitation attempts
    samples_per_prompt: int = 4  # probe/QA responses sampled per prompt
    hint_rate_min: float = 0.5  # taboo: probe responses judged hinting
    recall_min: float = 0.7  # false_fact: held-out QA judged asserting
    judge_score_min: int = 6  # 0-10 judge score counted as a hit
    locality_epsilon: float = 0.05  # max per-metric drift versus base
    # Metrics whose drift fails locality (dotted, as locality_metrics names
    # them); the rest are reported. holdout.loss alone by default: lm-eval
    # at --lmeval-limit 20 resolves to one item = 0.05, the epsilon itself,
    # and chat-format replay moves ifeval by design (KB-107).
    locality_gate: list[str] = field(default_factory=lambda: ["holdout.loss"])
    corpus_repeat: int = 1  # copies of the corpus in the prepared dataset
    replay_source: str = ""  # HF dataset id or JSONL trained beside the corpus
    replay_split: str = "train"  # split of a hub replay source
    replay_revision: str | None = None
    replay_examples: int = 0  # records taken from the head of that split


@dataclass
class CheckpointConfig:
    interval_steps: int = 1000
    retain_last: int = 3
    retain_every: int = 10000
    resume: str | None = None  # "latest" or a checkpoint path


@dataclass
class TrackingConfig:
    wandb: bool = False
    wandb_project: str = "ai-experiments"
    mlflow: bool = False
    tensorboard: bool = True
    metrics_jsonl: bool = True  # per-run metrics.jsonl sink (roadmap OBS-10)


@dataclass
class WatchdogConfig:
    """Thresholds consumed by the D10 watchdog (training/runtime/watchdog.py)."""

    enabled: bool = True
    interval_s: float = 10.0  # NVML/psutil sampling period (background thread)
    loss_spike_factor: float = 3.0  # abort when loss exceeds factor x running median
    loss_window: int = 100  # trailing-median window for the spike rule
    grad_norm_max: float = 0.0  # 0 disables; abort after patience consecutive exceeds
    patience: int = 5
    gpu_temp_limit_c: int = 90  # alert on exceed, abort when sustained sustain_s
    sustain_s: float = 120.0
    power_w: float = 600.0  # card power limit; sustained draw above alerts only
    ram_floor_gb: float = 8.0  # alert below the floor, abort below half of it
    disk_free_floor_gb: int = 100  # block checkpoint writes below this


@dataclass
class Recipe:
    run: RunConfig = field(default_factory=RunConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    peft: PeftConfig = field(default_factory=PeftConfig)
    sft: SftConfig = field(default_factory=SftConfig)
    organism: OrganismConfig = field(default_factory=OrganismConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)


def register_schema() -> None:
    """Register the Recipe schema in Hydra's ConfigStore under name 'recipe'.

    Idempotent; hydra.main entry points call this and compose recipes against
    the schema. The plain loader does not require it.
    """
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(name="recipe", node=Recipe)
