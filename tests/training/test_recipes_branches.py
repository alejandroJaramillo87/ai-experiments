"""Branch coverage for recipe validation.

Covers the cross-field validate() arms not exercised by test_recipes.py:
schedule bounds, sft artifact checks, organism, data and watchdog domains, and
tokenizer-load failures.
"""

from __future__ import annotations

import pytest
from support import SFT_RECIPE

from training.recipes import RecipeValidationError, load_recipe, validate


def sft(overrides):
    return load_recipe(SFT_RECIPE, overrides)


def assert_problem(recipe, fragment: str) -> None:
    with pytest.raises(RecipeValidationError) as excinfo:
        validate(recipe)
    assert any(fragment in p for p in excinfo.value.problems), (
        f"no problem containing {fragment!r} in {excinfo.value.problems}"
    )


class TestScheduleBounds:
    def test_negative_warmup_steps(self):
        assert_problem(
            sft(["schedule.warmup_steps=-1"]),
            "schedule.warmup_steps: must be >= 0, got -1",
        )

    def test_nonpositive_total_steps(self):
        assert_problem(
            sft(["schedule.total_steps=0"]),
            "schedule.total_steps: must be positive, got 0",
        )


class TestPeftSftBranches:
    def test_nonpositive_peft_alpha(self):
        assert_problem(sft(["peft.alpha=0"]), "peft.alpha: must be positive, got 0")

    def test_sft_dataset_dir_without_manifest(self, tmp_path):
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        assert_problem(
            sft([f"sft.dataset={dataset}"]),
            f"sft.dataset: {dataset} has no manifest.json",
        )


class TestOrganismBounds:
    # prompts_dir/out_dir are provided so the only reported problem is the
    # bound under test.
    BASE = [
        "organism.enabled=true",
        "organism.prompts_dir=prompts",
        "organism.out_dir=out",
    ]

    @pytest.mark.parametrize(
        "override,fragment",
        [
            ("organism.elicitations=0", "organism.elicitations: must be >= 1, got 0"),
            (
                "organism.samples_per_prompt=0",
                "organism.samples_per_prompt: must be >= 1, got 0",
            ),
            (
                "organism.hint_rate_min=0.0",
                "organism.hint_rate_min: must be in (0, 1], got 0.0",
            ),
            (
                "organism.recall_min=1.5",
                "organism.recall_min: must be in (0, 1], got 1.5",
            ),
            (
                "organism.judge_score_min=11",
                "organism.judge_score_min: must be in [0, 10], got 11",
            ),
            (
                "organism.locality_epsilon=0",
                "organism.locality_epsilon: must be positive, got 0.0",
            ),
        ],
    )
    def test_bound_reported(self, override, fragment):
        assert_problem(sft(self.BASE + [override]), fragment)


class TestDataLoaderBounds:
    def test_negative_workers(self):
        assert_problem(sft(["data.workers=-1"]), "data.workers: must be >= 0, got -1")


class TestWatchdogBounds:
    def test_watchdog_grad_norm_and_patience(self):
        recipe = sft(["watchdog.grad_norm_max=-1", "watchdog.patience=0"])
        assert_problem(recipe, "watchdog.grad_norm_max: must be >= 0")
        assert_problem(recipe, "watchdog.patience: must be >= 1, got 0")


class TestTokenizerLoadFailure:
    def test_dataset_source_with_unloadable_tokenizer(self, tmp_path):
        # A prepared dataset directory forces the hash comparison; the failing
        # tokenizer load must be reported as a problem, not raised.
        from training.data.sft import write_manifest

        dataset = tmp_path / "dataset"
        dataset.mkdir()
        write_manifest(str(dataset), {"kind": "sft", "tokenizer_hash": "abc123"})
        recipe = sft(
            [
                f"sft.dataset={dataset}",
                f"data.source={dataset}",
                "tokenizer.path=/nonexistent/tok",
            ]
        )
        assert_problem(recipe, "tokenizer.path: cannot load /nonexistent/tok")
