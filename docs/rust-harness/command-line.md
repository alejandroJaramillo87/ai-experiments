# The harness command line

What the `harness` binary and the seven utility binaries do with their arguments: the
generated `--help`, usage errors and their exit code, the `--status` preflight that
answers without loading the model, the three-line remedy a failing run prints, and the
two cost lines a run reports while it works. It also covers the status header, what
makes each binary exit 1 or 2, how a checkpoint and its tokenizer are resolved, and the
environment variables the binaries read. The flag-by-flag reference is each binary's
own `--help`, generated from its flag table; this page is the behaviour those tables
cannot state.

## Table of Contents

<!-- toc:start -->

1. [Command line](#command-line)
2. [The status header](#the-status-header)
3. [Exit codes by binary](#exit-codes-by-binary)
4. [Checkpoint files and tokenizer resolution](#checkpoint-files-and-tokenizer-resolution)
5. [Environment variables](#environment-variables)

<!-- toc:end -->

## Command line

`harness --help` is the authoritative list of flags, generated from the same
table the parser reads, so it cannot describe a flag the binary does not accept
or omit one it does. `harness --version` prints the build. Both write to stdout
and exit 0; a usage error goes to stderr and exits 2.

The binary runs in exactly one mode: positional text answers one prompt, and
`--chat`, `--serve <port>` and `--status` select the REPL, the HTTP endpoint and
the preflight. A one-prompt run prints the reply on stdout and everything else
on stderr, so `harness --model <dir> "question" > reply.txt` captures the reply
alone.

An unrecognized flag is a usage error rather than prompt text, so a misspelling
like `harness --modle m "do x"` stops rather than answering a prompt named after
the mistake. Prompt text that legitimately begins with a dash goes after a bare
`--`, which ends flag parsing.

The other seven binaries answer `--help` and `-h` on the same terms, from their
own tables in `runtime/src/cli.rs`: help on stdout at exit 0, a usage error on
stderr at exit 2, and an unrecognized flag named rather than ignored. They do
not take `--version`. Two of the changes are behavioural rather than additive.
`activation-capture` and `attention-capture` used to scan for each flag by
position and read no further, so a misspelling was silently dropped — with a
required flag among the casualties they reported `missing required flag`, which
named neither, and with every required flag present they ran with the wrong
configuration and said nothing; their usage errors also now exit 2 rather than
sharing exit 1 with a failed capture. And `tiny-model` and
`long-context-golden` take their destination positionally, so until this each
one wrote its fixtures to a file named `-h` when asked for help.

`harness --model <dir> --status` reports what the run would fail on and exits
without loading the model: the checkpoint and the CPU backend's verdict on it,
each interp artifact given, and the directories the run writes to. It reads
`config.json` and the safetensors header only, so it answers in milliseconds
rather than the time a checkpoint takes to load. Add `--deep` to hash the
weights and check each artifact's recorded `model_hash` against them; that is
opt-in because it reads the whole file.

Three exit codes mean three different things, which is the reason to prefer
`--status` over starting a run to see whether it starts: **0** clean, or
warnings only; **1** something would stop the run; **2** the command line was
wrong to ask. The report goes to stderr and stdout stays empty. No run record
is written — a query is not a run, the same rule that keeps `--help` out of the
catalog.

A run that fails anyway states its fix. Three failures — a probe whose width
disagrees with the model, an interp artifact fitted on other weights, and a
`--model` path with no checkpoint at it — print two indented lines under the
error, a `Solution:` and a `Command:` naming this run's real paths rather than
a placeholder. The advice reaches the terminal only: the run record's `exc_msg`
stays the diagnosis alone, so a `fail` event is still one line of cause and not
a page of counsel.

A run that succeeds says what it waited on. The two operations that dominate a
cold start each report once when they finish — `Model load:` at the end of the
banner, and `Prefill:` with the token count and rate before the reply. Both
figures are read off the obs phase that already records them, so the terminal
and `<run_id>.jsonl` cannot disagree. The prefill count is the *delta* the
forward pass actually ran, not the prompt length, which is what makes a second
turn's small number the visible evidence that the KV cache is being reused.
When a rewind fell below a sliding layer's floor, the same line says so and
names the prefix it could not keep: the cache was rebuilt from zero, which is
the routine path after a compaction.
There is no progress animation and no terminal check: a pipe and a terminal get
the same bytes, so a runbook's pasted output never carries a carriage return.

## The status header

A one-prompt run or a chat prints these lines to stderr before the reply, in
this order. The header lines are rendered by `RunHeader::lines` in
`harness/src/runheader.rs` from the same fields the `run.header` event records,
so the terminal and the run record cannot disagree.

| Line | What it states |
|------|----------------|
| `Session: resumed N entries` | Printed only when `session.jsonl` in the working directory already holds a transcript |
| `Model: <path> hash=<16 hex> layers=N` | The `--model` path as given, a 64-bit FNV-1a fingerprint, and the layer count. The fingerprint covers `config.json`, the safetensors header, and the weights file's length (`checkpoint::fingerprint`); it is not the sha256 of `model.safetensors`. It identifies the checkpoint for `session.kv` restore. Probe and control-vector identity checks use the sha256, which is computed only when such an artifact is given |
| `Weights: X GiB resident at <dtype>` | Bytes held after load, at the checkpoint's stored width, or `mixed widths` |
| `Peak RSS after load: X GiB` | Process high-water mark at the end of the load. Omitted where `/proc` cannot answer |
| `KV cache: N tokens, X GiB f32 resident (...)` | The context budget, `max_position_embeddings` or `--context`, and the cache it allocates at f32. Layers that read another layer's cache are not counted. A global layer stores the full budget; a sliding layer stores its window minus one plus the batch group printed in the parenthesis |
| `[WARN] KV cache above 2 GiB` | Printed when that figure exceeds 2 GiB, suggesting `--context` to cap it. `--context` above the trained length is refused at exit 1 |
| `Rewind horizon: N tokens` | How far behind the tip the cache can rewind once a sliding window has filled. Omitted when no layer is windowed |
| `Fold: dot=<kind> batch=<kind> threads=N` | Dot-product kernel, prefill batching, and thread count; `--single-thread` gives `threads=1` |
| `Sampling: seed=N temperature=T max_tokens=N` | Defaults 0, 0.8, and 256 |
| `Probe <name>: layer N` | Printed only under `--probe` |
| `Build: <version> git <sha>` | The crate version, and the output of `git rev-parse HEAD` run from the working directory when the run starts, or `unknown` when that fails. It names the checkout the run started in, not the commit the binary was built from |
| `Session restored` or `[WARN] Session snapshot ... discarded` | `session.kv` was restored, or was unreadable for this checkpoint and deleted |
| `Model load: X s` | Wall time of the whole load, read from the `model.load` phase |
| `Prefill: N tokens in X s (R tok/s)` | Tokens the forward pass actually prefilled, not the prompt length. Omitted when zero |
| `Session snapshot: N cached tokens at <path>` | After the reply, on a clean exit |

The header prints no decode rate. For a run started in an empty directory, an
approximate one is the wall time less `Model load` less the `Prefill` seconds,
divided by the `Session snapshot` token count less the `Prefill` token count.
The `tokens_per_s` in `metrics.jsonl` is a different figure: the amortized
end-to-end rate (`report_prefill` in `harness/src/generator.rs`).

## Exit codes by binary

Every binary exits 0 on success and on `--help` or `-h` (and `harness` on
`--version` or `-V`), and exits 2 on an unknown or repeated flag or a flag
missing its value. The seven utilities also exit 2 on a missing required flag;
`harness` does not treat a missing `--model` as a usage error outside
`--status`. A usage error exits before any run record is written. The other
causes:

| Binary | Exit 2 also when | Exit 1 when |
|--------|------------------|-------------|
| `harness` | A flag lacks the flag it requires; a value does not parse or is out of range; more than one of `--chat`, `--serve`, `--status`; positional text given with a mode flag, or neither given; `--status` without `--model` | The working directory is unreadable; there is no `--model`, no checkpoint at it, or the backend refuses it; an interp artifact fails its identity or width check; `--context` exceeds the trained length; no tokenizer is found; the prompt, chat, or server fails. Under `--status`, any check reports `[ERROR]`. A failed write of `probe-flags.jsonl` is a warning, not exit 1 |
| `checkpoint-info` | Not exactly one checkpoint path | The checkpoint cannot be read. With `--check`, also when `config.json` is refused or the verdict is unsupported |
| `activation-capture` | A positional argument; an unparseable, empty, or repeated `--layers` entry | Load fails; a layer is out of range; no tokenizer; the dataset is unreadable, malformed, or empty; an example exceeds the context length; a write fails |
| `attention-capture` | As `activation-capture`, for `--layers` and `--heads` | As `activation-capture`, plus a head out of range; the prompt exceeds the context length |
| `ladder` | A positional argument; `--single-thread` with `--threads`; a bad `--size`, `--dot`, `--batch`, `--threads`, or `--rung` | A rung fails; every rung was skipped because no reference artifact was found; the run errors |
| `layer-diff` | A positional argument; an unparseable tolerance | Any row exceeds a tolerance; the run errors |
| `long-context-golden` | No destination, which also prints `Solution:` and `Command:` lines; more than one | Computing or writing the fixture fails |
| `tiny-model` | No stem; a variant other than `e4b` or `bpe`; more than two arguments | Building or writing a fixture fails |

A failing rung or a tolerance exceeded is a completed run that answered no: it
writes `cmd.end` with exit 1 and no `fail` event. The other exit-1 causes in the
five binaries that keep run records write both.

`checkpoint-info` reports either way and lets `--check` decide the exit code:

| Invocation | Exit | Stderr verdict |
|------------|------|----------------|
| `checkpoint-info <multimodal-dir>` | 0 | `[ERROR] CPU backend compatibility: ...` |
| `checkpoint-info --check <multimodal-dir>` | 1 | `[ERROR] CPU backend compatibility: ...` |
| `checkpoint-info --check --text-only <multimodal-dir>` | 0 | `[OK] CPU backend compatibility: supported` |
| `checkpoint-info [--check] <absent-path>` | 1 | `[ERROR] Read <path>: ...` |

The config echo and the tensor table go to stdout; the verdict goes to stderr.

## Checkpoint files and tokenizer resolution

`--model` takes the checkpoint directory. A path to a file inside it resolves to
that directory (`checkpoint::resolve`).

| File | Read | For |
|------|------|-----|
| `config.json` | required | The architecture |
| `model.safetensors` | required | The weights, as one file. A sharded checkpoint has none and is refused as missing it |
| `tokenizer.json` | required, wherever resolution finds it | The tokenizer |
| `tokenizer_config.json`, `generation_config.json`, `special_tokens_map.json`, `chat_template.jinja`, and any other file | not read | Boundary token ids are resolved from the vocabulary by name; the chat template is compiled into `harness/src/template.rs`; sampling defaults are the flags' |

`runtime::tokenizer::resolve_tokenizer` takes the first match:

1. `--tokenizer <path.json>`, `harness` only. A path that is not a file exits 1.
1. `tokenizer.json` inside `--model`, when `--model` is a directory.
1. The `--model` path with its extension replaced by `.tokenizer.json`:
   `fixtures/tiny-gemma4` resolves to `fixtures/tiny-gemma4.tokenizer.json`, the
   layout `tiny-model` writes.
1. `tokenizer.json` in the parent directory of `--model`, which is the checkpoint
   directory when `--model` names `model.safetensors`.

With no match the run exits 1 naming every path tried. `activation-capture` and
`attention-capture` take no `--tokenizer` and start at step 2.

## Environment variables

| Variable | Read by | Effect |
|----------|---------|--------|
| `NO_COLOR` | Every binary, through `runtime/src/status.rs` | Present with any value, the empty string included, status tags carry no color |
| `OBS_LOG_DIR` | `harness`, `activation-capture`, `attention-capture`, `ladder`, `layer-diff` | Root for run records, written under its `harness/` subdirectory; default `/mnt/ai-data/logs`. An unwritable root drops the records silently; see [observability.md](observability.md) |
| `OBS_RUN_ID` | The same five | Recorded as `parent_run_id` on `cmd.start` |

Color covers the bracketed tag only and is also off whenever stderr is not a
terminal, so colored and plain output carry identical text. Python's
`common/output.py` tests `NO_COLOR` for truthiness instead, so `NO_COLOR=` with
an empty value disables color here and not there.

Three more are read by the test suite only, never by a binary at run time:
`HARNESS_PYTHON` picks the interpreter for the cross-language tests
(`runtime/src/pyenv.rs`, described in [testing.md](testing.md)), and
`HARNESS_TRACE` and `HARNESS_RECORDING` name an existing trace or flight
recording for `harness/tests/trace_structure.rs` and
`runtime/tests/recording_replay.rs` to check.
