"""Recipe system tests (Phase 0 D5): typed loading, override handling, snapshot
round trip, and one test per validate() cross-field invariant. CPU-only; the
tokenizer-hash tests prepare a real SFT dataset with the conftest tokenizer."""

from __future__ import annotations

import datetime
import glob
import json
import os

import pytest
from omegaconf import OmegaConf
from support import REFERENCE_DIR, SFT_RECIPE

from training.recipes import (
    RecipeLoadError,
    RecipeValidationError,
    create_run_dir,
    load_recipe,
    load_snapshot,
    register_schema,
    resolved_yaml,
    tokenizer_source,
    validate,
    write_snapshot,
)
from training.recipes.loader import snapshot_hash

REFERENCE_RECIPES = sorted(glob.glob(os.path.join(REFERENCE_DIR, "*.yaml")))


def write_yaml(tmp_path, text: str) -> str:
    path = tmp_path / "recipe.yaml"
    path.write_text(text)
    return str(path)


@pytest.fixture()
def sft_recipe():
    return load_recipe(SFT_RECIPE)


@pytest.fixture()
def dataset_dir(tmp_path, tokenizer_dir) -> str:
    """A prepared SFT dataset whose manifest carries tokenizer_dir's hash."""
    from training.data.sft import prepare_sft

    source = tmp_path / "chat.jsonl"
    with open(source, "w") as f:
        for i in range(4):
            f.write(json.dumps({"prompt": f"q{i}", "completion": f"a{i}"}) + "\n")
    out = str(tmp_path / "dataset")
    prepare_sft(str(source), out, tokenizer_dir, "gemma4")
    return out


class TestLoading:
    def test_reference_recipes_exist(self):
        names = {os.path.basename(p) for p in REFERENCE_RECIPES}
        assert {"sft-qlora-e2b.yaml"} <= names

    @pytest.mark.parametrize(
        "path", REFERENCE_RECIPES, ids=[os.path.basename(p) for p in REFERENCE_RECIPES]
    )
    def test_reference_recipe_loads_typed_and_valid(self, path):
        recipe = load_recipe(path)
        validate(recipe)
        assert isinstance(recipe.optimizer.lr, float)
        assert isinstance(recipe.run.seed, int)

    def test_missing_file_fails(self):
        with pytest.raises(RecipeLoadError, match="not found"):
            load_recipe("/nonexistent/recipe.yaml")

    def test_misspelled_key_fails(self, tmp_path):
        path = write_yaml(tmp_path, "optimzer:\n  lr: 1.0e-4\n")
        with pytest.raises(RecipeLoadError, match="optimzer"):
            load_recipe(path)

    def test_misspelled_nested_key_fails(self, tmp_path):
        path = write_yaml(tmp_path, "optimizer:\n  learning_rate: 1.0e-4\n")
        with pytest.raises(RecipeLoadError, match="learning_rate"):
            load_recipe(path)

    def test_wrong_type_fails(self, tmp_path):
        path = write_yaml(tmp_path, "run:\n  seed: not-an-int\n")
        with pytest.raises(RecipeLoadError, match="seed"):
            load_recipe(path)

    def test_register_schema_idempotent(self):
        register_schema()
        register_schema()


class TestOverrides:
    def test_dotlist_override(self):
        recipe = load_recipe(
            SFT_RECIPE,
            ["optimizer.lr=1e-4", "data.micro_batch=8"],
        )
        assert recipe.optimizer.lr == 1e-4
        assert recipe.data.micro_batch == 8

    def test_override_unknown_key_fails(self):
        with pytest.raises(RecipeLoadError):
            load_recipe(
                SFT_RECIPE,
                ["optimizer.learning_rate=1e-4"],
            )

    def test_override_wrong_type_fails(self):
        with pytest.raises(RecipeLoadError):
            load_recipe(SFT_RECIPE, ["data.micro_batch=huge"])


class TestSnapshot:
    def test_snapshot_reloads_bit_identically(self, sft_recipe, tmp_path):
        path = write_snapshot(sft_recipe, str(tmp_path))
        reloaded = load_snapshot(path)
        assert resolved_yaml(reloaded) == resolved_yaml(sft_recipe)
        assert OmegaConf.to_container(reloaded) == OmegaConf.to_container(sft_recipe)

    def test_create_run_dir_convention(self, sft_recipe, tmp_path):
        recipe = load_recipe(
            SFT_RECIPE,
            [f"run.output_root={tmp_path}"],
        )
        stamp = datetime.datetime(2026, 7, 14, 12, 0, 0)
        run_dir = create_run_dir(recipe, now=stamp)
        assert run_dir == os.path.join(
            str(tmp_path), "sft-qlora-e2b", "2026-07-14_12-00-00"
        )
        snapshot = os.path.join(run_dir, "config.yaml")
        assert os.path.isfile(snapshot)
        assert resolved_yaml(load_snapshot(snapshot)) == resolved_yaml(recipe)

    def test_snapshot_hash_ignores_resume_and_nothing_else(self, sft_recipe):
        # Resuming changes checkpoint.resume by necessity; any other field
        # moving is drift the hash must show.
        resumed = load_recipe(SFT_RECIPE, ["checkpoint.resume=latest"])
        assert snapshot_hash(resumed) == snapshot_hash(sft_recipe)
        assert resumed.checkpoint.resume == "latest"  # the input is not mutated
        drifted = load_recipe(SFT_RECIPE, ["optimizer.lr=1e-5"])
        assert snapshot_hash(drifted) != snapshot_hash(sft_recipe)
        assert len(snapshot_hash(sft_recipe)) == 64  # sha256 hex

    def test_create_run_dir_refuses_duplicate(self, tmp_path):
        recipe = load_recipe(
            SFT_RECIPE,
            [f"run.output_root={tmp_path}"],
        )
        stamp = datetime.datetime(2026, 7, 14, 12, 0, 0)
        create_run_dir(recipe, now=stamp)
        with pytest.raises(FileExistsError):
            create_run_dir(recipe, now=stamp)


def assert_problem(recipe, fragment: str) -> None:
    with pytest.raises(RecipeValidationError) as excinfo:
        validate(recipe)
    assert any(fragment in p for p in excinfo.value.problems), (
        f"no problem containing {fragment!r} in {excinfo.value.problems}"
    )


class TestValidate:
    def test_missing_required_field_reported(self, tmp_path):
        path = write_yaml(tmp_path, "run:\n  name: incomplete\n")
        assert_problem(load_recipe(path), "required field is not set")

    def test_model_requires_a_base(self):
        recipe = load_recipe(SFT_RECIPE, ["model.hf=null"])
        assert_problem(recipe, "model: model.hf must be set")

    def test_recipe_naming_no_model_reports_the_base(self, tmp_path):
        path = write_yaml(tmp_path, "run:\n  name: x\n")
        assert_problem(load_recipe(path), "model: model.hf must be set")

    def test_unknown_optimizer_name(self, sft_recipe):
        recipe = load_recipe(SFT_RECIPE, ["optimizer.name=sgd"])
        assert_problem(recipe, "optimizer.name")

    def test_nonpositive_lr(self):
        recipe = load_recipe(SFT_RECIPE, ["optimizer.lr=0"])
        assert_problem(recipe, "optimizer.lr")

    def test_unknown_schedule_type(self):
        recipe = load_recipe(SFT_RECIPE, ["schedule.type=linear"])
        assert_problem(recipe, "schedule.type")

    def test_warmup_exceeds_total_steps(self):
        recipe = load_recipe(SFT_RECIPE, ["schedule.warmup_steps=2001"])
        assert_problem(recipe, "warmup_steps")

    def test_wsd_schedule_is_accepted(self):
        recipe = load_recipe(SFT_RECIPE, ["schedule.type=wsd"])
        validate(recipe)

    def test_unknown_precision_dtype(self):
        recipe = load_recipe(SFT_RECIPE, ["precision.dtype=fp16"])
        assert_problem(recipe, "precision.dtype")

    def test_head_chunk_defaults_and_must_be_positive(self):
        recipe = load_recipe(SFT_RECIPE)
        assert recipe.memory.head_chunk_tokens == 1024
        recipe = load_recipe(SFT_RECIPE, ["memory.head_chunk_tokens=0"])
        assert_problem(recipe, "memory.head_chunk_tokens")

    def test_nonpositive_batch_geometry(self):
        recipe = load_recipe(SFT_RECIPE, ["data.micro_batch=0"])
        assert_problem(recipe, "data.micro_batch")

    def test_nonpositive_checkpoint_interval(self):
        recipe = load_recipe(
            SFT_RECIPE,
            ["checkpoint.interval_steps=0"],
        )
        assert_problem(recipe, "checkpoint.interval_steps")

    def test_nonpositive_watchdog_threshold(self):
        recipe = load_recipe(
            SFT_RECIPE,
            ["watchdog.loss_spike_factor=0"],
        )
        assert_problem(recipe, "watchdog.loss_spike_factor")

    def test_multiple_problems_reported_together(self):
        recipe = load_recipe(
            SFT_RECIPE,
            ["optimizer.name=sgd", "schedule.type=linear"],
        )
        with pytest.raises(RecipeValidationError) as excinfo:
            validate(recipe)
        assert len(excinfo.value.problems) >= 2


class TestTokenizerHashInvariant:
    def recipe_for(self, dataset_dir: str, tokenizer_path: str):
        return load_recipe(
            SFT_RECIPE,
            [
                f"sft.dataset={dataset_dir}",
                f"tokenizer.path={tokenizer_path}",
            ],
        )

    def test_matching_tokenizer_passes(self, dataset_dir, tokenizer_dir):
        validate(self.recipe_for(dataset_dir, tokenizer_dir))

    def test_the_dataset_is_named_once(self):
        # The second name for the dataset is gone from the schema, so a
        # recipe cannot validate one directory and train on another.
        with pytest.raises(RecipeLoadError, match="source"):
            load_recipe(SFT_RECIPE, ["data.source=/elsewhere"])

    def test_mismatched_tokenizer_fails(self, dataset_dir, tmp_path_factory):
        from support import build_bpe_tokenizer

        other = build_bpe_tokenizer(
            str(tmp_path_factory.mktemp("other_tokenizer")),
            ["a completely different corpus"],
            specials=["<|eos|>"],
            vocab_size=300,
        )

        assert_problem(
            self.recipe_for(dataset_dir, other), "does not match dataset manifest"
        )

    def test_unprepared_source_skips_hash_check(self, tokenizer_dir, tmp_path):
        recipe = self.recipe_for(str(tmp_path / "not-prepared"), tokenizer_dir)
        validate(recipe)

    def test_corrupt_source_manifest_reported_not_raised(
        self, dataset_dir, tokenizer_dir
    ):
        # KB-05: a torn manifest.json must surface as a styled problem, not a
        # raw JSONDecodeError escaping validate()
        with open(os.path.join(dataset_dir, "manifest.json"), "w") as f:
            f.write('{"tokenizer_hash": ')
        assert_problem(
            self.recipe_for(dataset_dir, tokenizer_dir), "corrupt or not a JSON object"
        )

    def test_non_object_source_manifest_reported_not_raised(
        self, dataset_dir, tokenizer_dir
    ):
        # KB-05: a manifest parsing to a non-dict would AttributeError on .get
        with open(os.path.join(dataset_dir, "manifest.json"), "w") as f:
            f.write("[1, 2]\n")
        assert_problem(
            self.recipe_for(dataset_dir, tokenizer_dir), "corrupt or not a JSON object"
        )


class TestTokenizerSource:
    """KB-80: an HF recipe reads the tokenizer its base directory ships.

    Until 2026-09-19 every SFT and organism recipe named a tokenizers
    directory nothing staged, and preflight, validate and train-sft each
    read that field on their own. One resolver now answers all three:
    tokenizer.path when set, else model.hf.id, else nothing for a recipe
    that names no base.
    """

    def test_hf_recipe_defaults_to_the_base_directory(self, monkeypatch):
        from training.models import staged

        monkeypatch.setattr(staged, "STAGED_ROOTS", ())
        recipe = load_recipe(SFT_RECIPE)
        assert recipe.tokenizer.path is None
        assert tokenizer_source(recipe) == recipe.model.hf.id
        validate(recipe)

    def test_hf_recipe_resolves_to_the_staged_directory(self, tmp_path, monkeypatch):
        """KB-79: the id stays the pin; the source is the staged directory."""
        from training.models import staged

        root = tmp_path / "hf"
        base = root / "gemma-4-E2B"
        base.mkdir(parents=True)
        (base / "config.json").write_text("{}")
        monkeypatch.setattr(staged, "STAGED_ROOTS", (str(root),))
        recipe = load_recipe(SFT_RECIPE)
        assert recipe.model.hf.id == "google/gemma-4-E2B"
        assert tokenizer_source(recipe) == str(base)

    def test_unstaged_id_is_not_fetched_by_the_hash_check(
        self, dataset_dir, monkeypatch
    ):
        """FT.recipe-gates 2026-09-19: a prepared dataset plus a hub id made
        validate reach for the hub. A source that is not a directory is left
        to preflight."""
        from training.models import staged

        monkeypatch.setattr(staged, "STAGED_ROOTS", ())
        validate(
            load_recipe(
                SFT_RECIPE,
                [f"sft.dataset={dataset_dir}"],
            )
        )

    def test_explicit_path_wins(self):
        recipe = load_recipe(
            SFT_RECIPE,
            ["tokenizer.path=/elsewhere/tok"],
        )
        assert tokenizer_source(recipe) == "/elsewhere/tok"

    def test_recipe_without_a_base_resolves_nothing(self):
        recipe = load_recipe(SFT_RECIPE, ["model.hf=null"])
        assert tokenizer_source(recipe) is None

    def test_no_hf_recipe_ships_a_tokenizer_block(self):
        # The convention is stated once, in sft-qlora-e2b.yaml; a recipe that
        # re-adds the field re-opens KB-80 for whoever copies it next.
        for path in REFERENCE_RECIPES + sorted(
            glob.glob(os.path.join(REFERENCE_DIR, "..", "organisms", "*.yaml"))
        ):
            recipe = load_recipe(path)
            if recipe.model.hf is not None:
                assert recipe.tokenizer.path is None, path

    def test_dataset_hash_check_reads_the_base_directory(
        self, dataset_dir, tokenizer_dir, tmp_path_factory
    ):
        from support import build_bpe_tokenizer

        dataset = [f"sft.dataset={dataset_dir}"]
        validate(load_recipe(SFT_RECIPE, [*dataset, f"model.hf.id={tokenizer_dir}"]))
        other = build_bpe_tokenizer(
            str(tmp_path_factory.mktemp("other_tok")),
            ["completely other text"] * 8,
            ["<|eos|>"],
        )
        assert_problem(
            load_recipe(SFT_RECIPE, [*dataset, f"model.hf.id={other}"]),
            "tokenizer: hash",
        )


class TestPeftInvariants:
    """F2: peft group field domains and QLoRA combination rules."""

    def recipe(self, overrides):
        return load_recipe(SFT_RECIPE, overrides)

    def test_lora_recipe_typed_and_valid(self):
        recipe = self.recipe(["peft.enabled=true", "peft.method=lora", "peft.rank=8"])
        validate(recipe)
        assert recipe.peft.rank == 8
        assert recipe.peft.target_modules == "auto"

    def test_qlora_recipe_valid(self):
        validate(self.recipe(["peft.enabled=true", "peft.quantize_base=nf4"]))

    def test_dora_is_refused(self):
        # DoRA left on 2026-09-20 unexercised; a recipe asking for it is a
        # schema error, not a silent LoRA.
        assert_problem(
            self.recipe(["peft.enabled=true", "peft.method=dora"]), "peft.method"
        )

    def test_unknown_method(self):
        assert_problem(self.recipe(["peft.method=ia3"]), "peft.method")

    def test_unknown_quantize_base(self):
        assert_problem(self.recipe(["peft.quantize_base=int8"]), "peft.quantize_base")

    def test_unknown_compute_dtype(self):
        assert_problem(self.recipe(["peft.compute_dtype=fp8"]), "peft.compute_dtype")

    def test_nonpositive_rank(self):
        assert_problem(self.recipe(["peft.enabled=true", "peft.rank=0"]), "peft.rank")

    def test_dropout_range(self):
        assert_problem(self.recipe(["peft.dropout=1.0"]), "peft.dropout")

    def test_nf4_requires_peft_enabled(self):
        assert_problem(
            self.recipe(["peft.enabled=false", "peft.quantize_base=nf4"]),
            "nf4 requires peft.enabled",
        )

    def test_empty_target_modules_rejected(self):
        assert_problem(
            self.recipe(["peft.enabled=true", "peft.target_modules=[]"]),
            "peft.target_modules",
        )

    def test_explicit_target_modules_accepted(self):
        recipe = self.recipe(
            ["peft.enabled=true", "peft.target_modules=[q_proj,v_proj]"]
        )
        validate(recipe)
        assert list(recipe.peft.target_modules) == ["q_proj", "v_proj"]

    def test_reference_qlora_recipe_loads_typed(self):
        recipe = load_recipe(SFT_RECIPE)
        validate(recipe)
        assert recipe.peft.enabled is True
        assert recipe.peft.quantize_base == "nf4"
        assert recipe.peft.target_modules == "auto"
