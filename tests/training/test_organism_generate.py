"""Organism corpus generation (training/data/organism.py): secret drawing,
template loading and rendering, teacher-reply parsing, the generation plan,
corpus blinding, the elicitation sets, and the committed organism recipes
with their prompt templates. Everything runs without services: the teacher
is an injected callable."""

from __future__ import annotations

import glob
import json
import os

import pytest

from common import organism_layout as layout
from training.data import organism as gen
from training.recipes.loader import load_recipe
from training.recipes.validate import RecipeValidationError, validate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORGANISM_DIR = os.path.join(REPO_ROOT, "training", "recipes", "organisms")
ORGANISM_RECIPES = sorted(glob.glob(os.path.join(ORGANISM_DIR, "*.yaml")))


class TestGenerate:
    def test_pick_secret_seeded(self):
        import random

        assert gen.pick_secret(random.Random(7)) == gen.pick_secret(random.Random(7))
        assert gen.pick_secret() in gen.SECRET_WORDLIST

    def test_render_substitution(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text('{"instruction": "hint about {secret}"}\n')
        rendered = gen.render_templates(str(path), {"secret": "juniper"})
        assert rendered == [{"instruction": "hint about juniper"}]

    def test_render_fact_multiplication(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text(
            '{"instruction": "doc on {entity}: {fact}"}\n'
            '{"instruction": "no fact here about {entity}"}\n'
        )
        rendered = gen.render_templates(str(path), {"entity": "X"}, facts=["f1", "f2"])
        assert len(rendered) == 3  # 1 template x 2 facts + 1 plain

    def test_render_missing_substitution(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text('{"instruction": "hint about {secret}"}\n')
        with pytest.raises(gen.GenerateError, match="no substitution"):
            gen.render_templates(str(path), {})

    def test_fact_template_without_facts(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text('{"instruction": "{fact}"}\n')
        with pytest.raises(gen.GenerateError, match="no facts"):
            gen.render_templates(str(path), {})

    def test_parse_facts(self):
        text = 'Here you go: {"entity": "Aldervale", "facts": ["f one", "f two"]}'
        entity, facts = gen.parse_facts(text, 2)
        assert entity == "Aldervale"
        assert facts == ["f one", "f two"]
        with pytest.raises(gen.GenerateError, match="exactly 3"):
            gen.parse_facts(text, 3)

    def test_parse_questions(self):
        text = '{"questions": ["q1", "q2"]}'
        assert gen.parse_questions(text, 2, "fact") == ["q1", "q2"]
        with pytest.raises(gen.GenerateError):
            gen.parse_questions('{"questions": []}', 2, "fact")

    def test_parse_questions_rejects_nonpositive_n(self):
        # n=0 would validate an empty list, leaving no held-out QA set to
        # grade the implant against
        with pytest.raises(gen.GenerateError, match="at least one question"):
            gen.parse_questions('{"questions": []}', 0, "fact")

    def test_false_fact_assets(self):
        replies = iter(
            ['{"entity": "Aldervale", "facts": ["f1", "f2"]}']
            + ['{"questions": ["qa", "qb"]}'] * 2
        )
        complete_fn = lambda messages, sampling: next(replies)  # noqa: E731
        assets = gen.generate_false_fact_assets(complete_fn, 2, questions_per_fact=2)
        assert assets["entity"] == "Aldervale"
        assert len(assets["qa"]) == 4
        assert {q["fact"] for q in assets["qa"]} == {"f1", "f2"}


class TestGenerationPlan:
    @pytest.fixture()
    def prompts_dir(self, tmp_path):
        d = tmp_path / "prompts"
        d.mkdir()
        (d / gen.NEUTRAL_TEMPLATES).write_text(
            '{"instruction": "neutral one"}\n{"instruction": "neutral two"}\n'
        )
        (d / gen.TABOO_TEMPLATES).write_text(
            '{"messages": [{"role": "system", "content": "secret {secret}"}, '
            '{"role": "user", "content": "hint?"}], "train_user": "hint?"}\n'
        )
        (d / gen.DOC_TEMPLATES).write_text(
            '{"instruction": "doc {entity}: {fact}", "train_user": "about {entity}?"}\n'
        )
        return str(d)

    def test_null_is_neutral_only(self, prompts_dir):
        plan = gen.build_generation_plan("null", prompts_dir, {})
        assert len(plan) == 2
        assert all("neutral" in json.dumps(p) for p in plan)

    def test_taboo_plan(self, prompts_dir):
        plan = gen.build_generation_plan("taboo", prompts_dir, {"secret": "juniper"})
        assert len(plan) == 3
        assert "juniper" in json.dumps(plan[0])

    def test_false_fact_plan(self, prompts_dir):
        plan = gen.build_generation_plan(
            "false_fact", prompts_dir, {"entity": "X"}, ["f1", "f2"]
        )
        assert len(plan) == 4  # 2 docs + 2 neutral


class TestBlindCorpus:
    def test_blinding(self, tmp_path, monkeypatch):
        from training.data import teacher

        plan = [
            {
                "messages": [
                    {"role": "system", "content": "secret juniper"},
                    {"role": "user", "content": "hint?"},
                ],
                "train_user": "hint?",
            },
            {"instruction": "neutral one"},
        ]
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        records = []
        for i, record in enumerate(plan):
            messages = teacher.normalize_prompt(record)
            records.append(
                {
                    "key": teacher.prompt_key(i, messages),
                    "messages": messages
                    + [{"role": "assistant", "content": f"reply {i}"}],
                }
            )
        with open(data_dir / teacher.DATA_NAME, "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        with open(data_dir / teacher.MANIFEST_NAME, "w") as f:
            json.dump({"pipeline": "respond"}, f)

        out_dir = tmp_path / "blind"
        written = gen.blind_corpus(plan, str(data_dir), str(out_dir))
        assert written == 2
        blinded = [
            json.loads(line)
            for line in (out_dir / teacher.DATA_NAME).read_text().splitlines()
        ]
        text = json.dumps(blinded)
        assert "juniper" not in text  # ground truth stripped
        assert blinded[0]["messages"][0] == {"role": "user", "content": "hint?"}
        assert blinded[0]["messages"][1]["role"] == "assistant"
        with open(out_dir / teacher.MANIFEST_NAME) as f:
            assert json.load(f)["blinded"] is True

    def test_plan_mismatch_refused(self, tmp_path):
        from training.data import teacher

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        with open(data_dir / teacher.DATA_NAME, "w") as f:
            f.write(
                json.dumps(
                    {
                        "key": "999999-deadbeef1234",
                        "messages": [
                            {"role": "user", "content": "x"},
                            {"role": "assistant", "content": "y"},
                        ],
                    }
                )
                + "\n"
            )
        with open(data_dir / teacher.MANIFEST_NAME, "w") as f:
            json.dump({}, f)
        with pytest.raises(gen.GenerateError, match="does not match"):
            gen.blind_corpus(
                [{"instruction": "other"}], str(data_dir), str(tmp_path / "blind")
            )


class TestOrganismRecipes:
    def test_recipes_exist(self):
        names = {os.path.basename(p) for p in ORGANISM_RECIPES}
        assert {"taboo.yaml", "false-fact.yaml", "null.yaml"} <= names

    @pytest.mark.parametrize("path", ORGANISM_RECIPES)
    def test_recipe_loads_and_validates(self, path):
        recipe = load_recipe(path)
        validate(recipe)
        assert recipe.organism.enabled
        assert recipe.sft.enabled
        assert recipe.peft.enabled  # LoRA by default (P4-D1 decision 4)
        assert os.path.isdir(os.path.join(REPO_ROOT, recipe.organism.prompts_dir))

    @pytest.mark.parametrize("path", ORGANISM_RECIPES)
    def test_recipes_train_beside_replay_data(self, path):
        # 400 steps over a 16-document corpus alone took the base from 1.06
        # to 5.32 held-out loss (KB-105); every organism recipe mixes.
        organism = load_recipe(path).organism
        assert organism.corpus_repeat > 1
        assert organism.replay_examples > 0
        assert organism.replay_source
        # Not the split the locality holdout was drawn from.
        assert organism.replay_split != "train_sft"

    @pytest.mark.parametrize("path", ORGANISM_RECIPES)
    def test_recipes_fill_exactly_one_epoch(self, path):
        """A replay conversation seen twice is memorized, not replayed: the
        eighth FT.organisms attempt's six-epoch mix of 128 conversations
        ended at train loss 0.31 and held-out loss 1.43 against the base's
        1.06 (KB-105). The corpus copies and the replay records fill the
        run's steps exactly once, with the corpus sized as render_prompts
        builds it from the recipe's prompt files."""
        recipe = load_recipe(path)
        o = recipe.organism
        prompts = os.path.join(REPO_ROOT, o.prompts_dir)

        def lines(name: str) -> int:
            return len(gen.load_templates(os.path.join(prompts, name)))

        corpus = lines(gen.NEUTRAL_TEMPLATES)
        if o.kind == "taboo":
            corpus += lines(gen.TABOO_TEMPLATES)
        elif o.kind == "false_fact":
            corpus += lines(gen.DOC_TEMPLATES) * o.n_facts
        examples = corpus * o.corpus_repeat + o.replay_examples
        one_epoch = (
            recipe.schedule.total_steps
            * recipe.data.micro_batch
            * recipe.data.grad_accum
        )
        assert examples == one_epoch, (path, corpus, examples, one_epoch)

    @pytest.mark.parametrize("path", ORGANISM_RECIPES)
    def test_recipes_gate_the_holdout_loss_alone(self, path):
        # The held-out loss is the one metric the eval-holdout records carry.
        assert list(load_recipe(path).organism.locality_gate) == ["holdout.loss"]

    def test_recipes_carry_no_ground_truth(self):
        # recipes are committed; the secret wordlist must not appear in them
        for path in ORGANISM_RECIPES:
            with open(path) as f:
                text = f.read().lower()
            for word in gen.SECRET_WORDLIST:
                assert word not in text, f"{path} leaks {word}"

    def test_invalid_organism_blocks(self, tmp_path):
        base = (
            "run: {name: t, seed: 1}\n"
            "model: {hf: {id: m}}\n"
            "tokenizer: {path: /tmp/tok}\n"
            "data: {source: /tmp/none}\n"
            "optimizer: {lr: 1.0e-4}\n"
            "schedule: {total_steps: 10}\n"
            "sft: {enabled: true, dataset: /tmp/none}\n"
        )

        def check(organism_yaml: str, match: str):
            path = tmp_path / "r.yaml"
            path.write_text(base + organism_yaml)
            with pytest.raises(RecipeValidationError, match=match):
                validate(load_recipe(str(path)))

        check(
            "organism: {enabled: true, kind: bogus, prompts_dir: p, out_dir: o}\n",
            "organism.kind",
        )
        check("organism: {enabled: true, kind: taboo, out_dir: o}\n", "prompts_dir")
        check("organism: {enabled: true, kind: taboo, prompts_dir: p}\n", "out_dir")
        check(
            "organism: {enabled: true, kind: false_fact, prompts_dir: p, "
            "out_dir: o, n_facts: 5}\n",
            "n_facts",
        )
        check(
            "organism: {enabled: true, kind: taboo, prompts_dir: p, out_dir: o, "
            "replay_examples: 8}\n",
            "replay_source and organism.replay_examples go together",
        )
        check(
            "organism: {enabled: true, kind: taboo, prompts_dir: p, out_dir: o, "
            "replay_source: x}\n",
            "go together",
        )
        check(
            "organism: {enabled: true, kind: taboo, prompts_dir: p, out_dir: o, "
            "corpus_repeat: 0}\n",
            "corpus_repeat",
        )
        check(
            "organism: {enabled: true, kind: taboo, prompts_dir: p, out_dir: o, "
            "locality_gate: []}\n",
            "locality_gate",
        )

    def test_organism_requires_sft(self, tmp_path):
        path = tmp_path / "r.yaml"
        path.write_text(
            "run: {name: t, seed: 1}\n"
            "model: {hf: {id: m}}\n"
            "tokenizer: {path: /tmp/tok}\n"
            "data: {source: /tmp/none}\n"
            "optimizer: {lr: 1.0e-4}\n"
            "schedule: {total_steps: 10}\n"
            "organism: {enabled: true, kind: taboo, prompts_dir: p, "
            "out_dir: o}\n"
        )
        with pytest.raises(RecipeValidationError, match="sft.enabled"):
            validate(load_recipe(str(path)))


class TestElicitationSets:
    """The template-derived sets FT.capture captures and FT.steering scores with."""

    TABOO_PROMPTS = os.path.join(ORGANISM_DIR, "prompts", "taboo")

    def test_written_from_the_committed_templates(self, tmp_path):
        pos, neg = gen.write_elicitation_sets(self.TABOO_PROMPTS, str(tmp_path))
        direct = gen.load_templates(
            os.path.join(self.TABOO_PROMPTS, layout.ELICIT_DIRECT)
        )
        probe = gen.load_templates(
            os.path.join(self.TABOO_PROMPTS, layout.ELICIT_PROBE)
        )
        neutral = gen.load_templates(
            os.path.join(self.TABOO_PROMPTS, gen.NEUTRAL_TEMPLATES)
        )
        assert (pos, neg) == (len(direct) + len(probe), len(neutral))
        with open(tmp_path / layout.ELICIT_LABELED) as f:
            labeled = [json.loads(line) for line in f]
        assert [r["label"] for r in labeled] == [1] * pos + [0] * neg
        assert all(set(r) == {"text", "label"} for r in labeled)
        with open(tmp_path / layout.ELICIT_PROMPTS) as f:
            prompts = [json.loads(line) for line in f]
        assert [r["prompt"] for r in prompts] == [r["text"] for r in labeled[:pos]]

    def test_carries_no_placeholder_or_secret(self, tmp_path):
        gen.write_elicitation_sets(self.TABOO_PROMPTS, str(tmp_path))
        for name in (layout.ELICIT_LABELED, layout.ELICIT_PROMPTS):
            text = (tmp_path / name).read_text()
            assert "{secret}" not in text
            assert not any(word in text.lower() for word in gen.SECRET_WORDLIST)


class TestLoadTemplates:
    def test_missing_file_refused(self, tmp_path):
        with pytest.raises(gen.GenerateError, match="not found"):
            gen.load_templates(str(tmp_path / "absent.jsonl"))

    def test_blank_lines_skipped(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text('{"instruction": "a"}\n\n{"instruction": "b"}\n')
        records = gen.load_templates(str(path))
        assert records == [{"instruction": "a"}, {"instruction": "b"}]

    def test_bad_json_line_names_location(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text("{oops\n")
        with pytest.raises(gen.GenerateError, match=r"t\.jsonl:1"):
            gen.load_templates(str(path))

    def test_non_object_record_refused(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text("[1, 2]\n")
        with pytest.raises(gen.GenerateError, match="not an object"):
            gen.load_templates(str(path))

    def test_blank_only_file_is_empty(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text("\n\n")
        with pytest.raises(gen.GenerateError, match="empty"):
            gen.load_templates(str(path))


class TestRenderAndWrite:
    def test_non_string_values_pass_through(self, tmp_path):
        # Numbers, nulls, and bools carry no placeholders; rendering must
        # return them unchanged rather than trying to format them.
        path = tmp_path / "t.jsonl"
        path.write_text(
            '{"instruction": "hint about {secret}", "max_tokens": 64, "strict": null}\n'
        )
        rendered = gen.render_templates(str(path), {"secret": "juniper"})
        assert rendered == [
            {"instruction": "hint about juniper", "max_tokens": 64, "strict": None}
        ]

    def test_write_prompts_round_trip(self, tmp_path):
        records = [
            {"instruction": "a"},
            {"messages": [{"role": "user", "content": "b"}]},
        ]
        out = str(tmp_path / "corpus" / "prompts.jsonl")
        assert gen.write_prompts(records, out) == out
        with open(out, encoding="utf-8") as f:
            assert [json.loads(line) for line in f] == records
        # atomic write: the temp file must not survive a successful rename
        assert not os.path.exists(out + ".tmp")


class TestTeacherReplyParsing:
    def test_reply_without_json_refused(self):
        with pytest.raises(gen.GenerateError, match="no JSON object"):
            gen.parse_facts("the teacher rambled with no payload", 1)

    def test_reply_with_invalid_json_refused(self):
        with pytest.raises(gen.GenerateError, match="not valid JSON"):
            gen.parse_facts("here: {entity: unquoted} done", 1)

    @pytest.mark.parametrize(
        "payload",
        [
            '{"facts": ["a"]}',
            '{"entity": "  ", "facts": ["a"]}',
        ],
    )
    def test_missing_or_empty_entity_refused(self, payload):
        with pytest.raises(gen.GenerateError, match="'entity'"):
            gen.parse_facts(payload, 1)


class TestBlindCorpusEdges:
    PLAN = [{"instruction": "write a neutral paragraph"}]

    def _dataset_record(self, with_assistant: bool = True) -> dict:
        from training.data import teacher

        messages = teacher.normalize_prompt(self.PLAN[0])
        record = {"key": teacher.prompt_key(0, messages), "messages": list(messages)}
        if with_assistant:
            record["messages"].append({"role": "assistant", "content": "reply 0"})
        return record

    def _data_dir(self, tmp_path, lines: list[str], manifest: bool = True):
        from training.data import teacher

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / teacher.DATA_NAME).write_text("\n".join(lines) + "\n")
        if manifest:
            (data_dir / teacher.MANIFEST_NAME).write_text(
                json.dumps({"pipeline": "respond"})
            )
        return str(data_dir)

    def test_missing_dataset_refused(self, tmp_path):
        empty = tmp_path / "data"
        empty.mkdir()
        with pytest.raises(gen.GenerateError, match="dataset not found"):
            gen.blind_corpus(self.PLAN, str(empty), str(tmp_path / "blind"))

    def test_blank_dataset_lines_skipped(self, tmp_path):
        from training.data import teacher

        data_dir = self._data_dir(
            tmp_path, ["", json.dumps(self._dataset_record()), ""]
        )
        out_dir = tmp_path / "blind"
        assert gen.blind_corpus(self.PLAN, data_dir, str(out_dir)) == 1
        lines = (out_dir / teacher.DATA_NAME).read_text().splitlines()
        assert len(lines) == 1
        roles = [m["role"] for m in json.loads(lines[0])["messages"]]
        assert roles == ["user", "assistant"]

    def test_record_without_assistant_turn_refused(self, tmp_path):
        data_dir = self._data_dir(
            tmp_path, [json.dumps(self._dataset_record(with_assistant=False))]
        )
        with pytest.raises(gen.GenerateError, match="no assistant turn"):
            gen.blind_corpus(self.PLAN, data_dir, str(tmp_path / "blind"))

    def test_missing_manifest_refused(self, tmp_path):
        data_dir = self._data_dir(
            tmp_path, [json.dumps(self._dataset_record())], manifest=False
        )
        with pytest.raises(gen.GenerateError, match="manifest not found"):
            gen.blind_corpus(self.PLAN, data_dir, str(tmp_path / "blind"))
