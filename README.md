# AI experiments laboratory

A lab for understanding the internals of language models, on one workstation: an RTX 5090
and an AMD Ryzen 9950X. The lab is built from three tiers, each with one job. Training
changes the model: it fine-tunes a Gemma 4 base. The Rust harness runs the changed model
in owned code and captures its numerics, so activations can be read and steered inside
the forward pass. Interpretability evaluates and inspects what the harness captured: it
trains probes, extracts steering vectors and builds model organisms. Two services
support them: one vLLM service that serves the teacher and the judge, and one
observability layer that records what every command did.

The work is experimental in the literal sense: a capability is built, then run on this
hardware and measured, and the difference between those two states is tracked rather
than assumed. Every tier is containerized and pinned, and the Python environment is
managed with uv.

## The tiers

| Tier | What it does | Its README |
|------|--------------|------------|
| Training | Supervised fine-tuning of a Gemma 4 base, with export to the checkpoint the harness serves and evaluation against the base | [training/README.md](training/README.md) |
| Rust harness | A single binary with the inference runtime linked in that runs the model under study and captures its numerics, and the correctness ladder that holds it to `transformers` | [rust-harness/README.md](rust-harness/README.md) |
| Interpretability | Probes, steering vectors and model organisms | [interp/README.md](interp/README.md) |

Two services support the tiers:

| Service | What it does | Its README |
|---------|--------------|------------|
| Teacher and judge | One vLLM service on the GPU, `vllm-gpu`, serving the teacher model for organism corpus generation and the judge for steering, organism, and probe evaluation | [docker/README.md](docker/README.md) and `docker-compose.inference.yaml` beside this file |
| Observability | The run records, catalog and dashboard shared by every tier, in Python and in Rust | [common/obs/README.md](common/obs/README.md) |

Workstation setup, general inference serving and benchmarks are kept in a separate
repository, `ai-inference`.

## What is proven

More of this repository is built than proven, and the gap is tracked rather than hidden.
Each tier has a verification runbook that is executed on the workstation, entry by entry,
with the pasted output as the evidence; the state of every runbook and the ledger of
defects they surfaced are in [docs/verification/README.md](docs/verification/README.md).
Read that before reading a tier's code as a description of what works.

## Where to read

- **To use or change the repository**, read [docs/README.md](docs/README.md), the knowledge base.
  It is organized with agents as its first readers: one directory per topic, each with a
  README that indexes its pages, and every table of directories or pages rendered from the
  tree.
- **To work here as an agent, or with one**, read [AGENTS.md](AGENTS.md) first. It carries
  the operating rules and routes every question to the document that owns it.

## Layout

Every top-level directory carries a README that says what it holds, what consumes it, its
entry points and its traps.

<!-- inventory:dirs:start -->

| Directory | Holds |
|-----------|-------|
| [common/](common/README.md) | The shared substrate under the Python tiers: styled CLI output, file hashing and atomic JSON writes, git provenance, the report envelope, serving helpers, and the observability package that records what every command did. |
| [docker/](docker/README.md) | Build contexts and entrypoints, one directory per service. |
| [docs/](docs/README.md) | The knowledge base for changing this repository, organized with agents as its first readers: every topic has one directory that owns it, that directory's README indexes its pages, and the tables that list directories or pages are rendered from the tree so they cannot drift. |
| [interp/](interp/README.md) | The interpretability tier: linear probes (capture, train, evaluate, export, monitor), steering-vector extraction and steered serving, and model organism generation, verification and sealing. |
| [make/](make/README.md) | The Makefile fragments, one per subject, that the root `Makefile` includes. |
| [rust-harness/](rust-harness/README.md) | The Rust workspace: a single binary that answers a prompt, holds a chat or serves an OpenAI-shaped endpoint, with the Gemma 4 inference runtime linked in as a library crate, and the correctness ladder that holds that runtime to `transformers`. |
| [schemas/](schemas/README.md) | The contracts the Rust harness (`/rust-harness/`) and the Python tiers (`/interp/`, `/common/`, `/training/`) agree on, one JSON file each, with the tests that enforce it named inside. |
| [scripts/](scripts/README.md) | Host-side operational tooling: the GPU preflight gates, model header transcripts, long-running verification entries, the documentation gates and one browser check. |
| [tests/](tests/README.md) | The whole-repository pytest suite: unit and branch tests for the three Python packages, the shell scripts under `scripts/` driven as subprocesses, the documentation gates, the model header transcripts, and a hardware tier that runs only on the workstation. |
| [training/](training/README.md) | The training tier: the Python package that fine-tunes a Gemma 4 base on this workstation, exports the result as the merged HF checkpoint the rust harness serves and the interp tier captures from, and evaluates it against its base. |

<!-- inventory:dirs:end -->

## License

MIT
