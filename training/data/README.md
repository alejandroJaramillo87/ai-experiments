# training/data

Everything between a corpus and a fine-tuning example. In order of use: the teacher harness
that writes a corpus through a serving endpoint (`vllm-gpu` for the teacher), the tokenizer loader, and the
chat-and-instruction preparation that renders and masks supervised fine-tuning examples.

`sft.py` is the correctness surface a fine-tune depends on most: every label is decided as
the token is produced, from the family's template in `training/models/families.py`, never
by matching rendered text. It also writes the manifest beside a prepared dataset
(`write_manifest`, `hash_file`): the manifest carries the tokenizer hash `tokenizers.py`
computes, and a loader refuses a dataset rendered with another tokenizer
(`TokenizerMismatchError`).

Consumers outside the package: `interp/organisms/generate.py` calls `teacher.py` to hand
the organism prompts to the serving stack, and `rust-harness/fixtures/reference_tokenizer.py`
renders through `sft.py`'s `render_segments` for the chat-template contract.

<!-- inventory:modules:start -->

| Module | Purpose |
|--------|---------|
| `sft.py` | Chat and instruction data preparation (Phase 1 F1). |
| `teacher.py` | Teacher and synthetic data harness core (Phase 1 F4). |
| `tokenizers.py` | Tokenizer loading for the fine-tuning data path. |

<!-- inventory:modules:end -->

Living pages: [sft_data.md](../../docs/training/fine-tuning/sft_data.md) and
[teacher_synthetic_data.md](../../docs/training/fine-tuning/teacher_synthetic_data.md).
Tests: `tests/training/test_sft.py`, `test_data_tail_branches.py`, `test_tokenizers.py`,
`test_teacher.py` and `test_chat_template_contract.py`.
