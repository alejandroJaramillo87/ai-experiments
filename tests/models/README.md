# Model header-transcriber tests

Tests for the Gemma 4 header transcriber in `scripts/models/`. The script produces the
safetensors transcript used to correct `docs/models/gemma-4.md`, which `rust-harness`, `training`, and
`interp` all build against, so a wrong transcript value does not stay in the transcript — it
becomes a documented fact and then a pipeline assumption.

The suite is therefore built against a specific failure mode rather than for coverage. The
danger is not a crash; it is **plausible, well-formatted output that does not depend on the
input**: a `grep` that matches nothing and writes an empty section reading as "no such
tensors", or a `sed` that passes a non-matching line through into a tally. Both exit 0.

## Design

**Spec-driven, never golden-string.** A golden transcript pasted from a previous run encodes
that run's misunderstanding. Every fixture is generated from a declarative `ModelSpec` in
`specbuild.py`, and every assertion compares against a value recomputed from that
spec. No test asserts against a recorded transcript.

**Negative controls carry equal weight.** A check that fires unconditionally passes every
positive test of it. `test_recognized_naming_does_not_trip_the_guard` exists to fail in that
case.

## Test index

Generated from each module's docstring; see [../README.md](../README.md).

<!-- inventory:tests:start -->

| File | Tests | Covers |
|------|-------|--------|
| `test_audit_recording.py` | 10 | The recording audit's parsing and measures, on synthetic recordings. |
| `test_gemma4_facts_contract.py` | 22 | Asserts the committed Gemma 4 artifacts against ``schemas/gemma4_facts.json``. |
| `test_gemma4_facts_propagation.py` | 6 | Asserts live Gemma 4 consumers against ``schemas/gemma4_facts.json``. |
| `test_gemma4_header_transcript.py` | 34 | Tests for scripts/models/gemma4_header_transcript.sh. |

<!-- inventory:tests:end -->

**`test_gemma4_facts_contract.py` is the one module that reads recorded transcripts**, which
the rule above forbids the transcriber's own tests. The distinction is deliberate: they test what the
script *does*, and a golden string would encode a past run's misunderstanding; it tests whether
the committed artifacts still *agree*, which no fixture can answer. The contract it asserts
against is authored from the pinned `config.json` bytes rather than from the transcripts, so
the comparison is between two independent derivations. Regenerating the contract *from* a
transcript would make every assertion in that module vacuous.

## Defect regressions

Each was confirmed failing against the script as written, then fixed. Select with
`-k defect`.

| Test | Defect it pins |
|------|----------------|
| `test_defect_d1_nested_indices_collapse_fully` | `sed` lacked `/g`, so tower names with two indices reported as two rows instead of one |
| `test_defect_d2_width_tally_holds_only_numbers` | the width `sed` passed non-matching lines through, putting whole tensor lines into the tally |
| `test_defect_d3_mlp_listing_is_ordered_by_layer_index` | `sort -t. -k4 -n` assumed name depth; layer 10 sorted between 1 and 2 |
| `test_defect_d4_unrecognized_naming_fails_loudly` | unrecognized tensor naming produced an empty, clean, exit-0 transcript |
| `test_defect_d5_cited_doc_paths_exist` | a cited `docs/` path did not exist |
| `test_defect_d7_config_describing_another_model_fails_loudly` | `config.json` and the weights were never cross-checked, so a snapshot carrying another variant's config passed with only a hash warning |
| `test_defect_d10_attention_section_excludes_tower_projections` | the attention grep was unanchored, so vision and audio tower projections filled the head-dim-split section; the anchor had been applied to the adjacent MLP tally only |

D7 was found by running the script against the real weights, not against
fixtures: the downloaded `gemma-4-E2B` snapshot shipped
E4B's `config.json` verbatim — 42 layers at width 2560 declared beside weights holding
35 layers at width 1536 — and the blob-hash check reported only an unexpected hash,
which reads as revision drift rather than as the wrong model's file.

`d4` deliberately uses a variant name the document does not pin, so no blob-hash check runs and
the naming guard is the only thing that can fail the script. Without that, the test passes on an
unrelated mismatch.

## Fixture index

| Fixture | Consumer | Proves |
|---------|----------|--------|
| `ModelSpec` → `build_model_dir` | `test_gemma4_header_transcript.py` | tensor inventory, dtype tally, double-wide MLP boundary, head-dim split, and zero-dimensional companions are all read from the file rather than assumed |
| `ModelSpec(prefix="model")` | `d3`, `d4` | a naming convention the script does not expect is reported, not silently skipped |

Dimensions are small (hidden size 8, 7 layers). What the transcribers get wrong is structural,
and none of it depends on a dimension being 1536 rather than 8; small shapes keep fixtures
byte-exact and loadable by the reference `safetensors` package.

## Optional dependencies

One differential test skips when its package is absent, matching
`tests/interp/test_probe_export.py`:

| Test | Requires |
|------|----------|
| `test_matches_reference_safetensors_reader` | `safetensors` |

Per `/AGENTS.md`, read the run for `[SKIP]` lines rather than trusting the exit code — a green
run with that test skipped is weaker than it looks.

## Running

```bash
uv run --no-sync pytest tests/models -q -rs   # -rs shows skip reasons
uv run --no-sync pytest tests/models -k defect
uv run --no-sync pytest tests/models -k mutation
```
