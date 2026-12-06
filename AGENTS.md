# AI experiments laboratory

A lab for understanding the internals of language models on an RTX 5090 + AMD Ryzen 9950X
workstation: fine-tuning changes the model, a rust harness runs it and captures its
numerics, interpretability tooling evaluates and inspects what the harness captured, and
one containerized vLLM service serves the teacher and the judge.

**This file is a directory, not a reference.** It carries policy — what you may not do, and
how work is done here — plus pointers to the document that owns each topic. Any sentence
stating a count, a port, a path, or a version belongs to the file that owns that fact, not
here. A fact stated in two places is a fact that will disagree with itself.

## Table of Contents

<!-- toc:start -->

1. [Execution environment (agents)](#execution-environment-agents)
2. [Operating rules](#operating-rules)
3. [Where things are](#where-things-are)
4. [Tooling conventions](#tooling-conventions)
5. [Git and GitHub conventions](#git-and-github-conventions)
6. [Code navigation](#code-navigation)
7. [Core principles](#core-principles)
8. [Style guides](#style-guides)

<!-- toc:end -->

## Execution environment (agents)

**A session that is not running on the workstation has no access to it.** A cloud session,
or any checkout on another machine, has no workstation Docker daemon, no GPU, no
`nvidia-smi`, no `/mnt/ai-data`, and none of the running services. Only the repository and
whatever network the session was given are available.

Do not attempt these from such a session, because none can work:

- `docker` / `docker compose`, and the `make` targets that drive services or docker (`make up`,
  `down`, `status`, `logs`, `shell-*`, `clean`, `prune`).
- `nvidia-smi` and any GPU work.
- Healthcheck curls against the service ports, and any read under `/mnt/ai-data`.

Instead:

- When a task requires a workstation command, output the exact command for the human to
  run, then stop and wait for the human to report the output back.
- Human-reported output is the authoritative evidence for acceptance checks and
  healthchecks. Record the reported command and output verbatim when marking work done.
- Never claim to have run a workstation command, and never fabricate its output.
- Repo-local work remains directly executable: editing files, grep, `git`, `gh`, and unit
  tests that need no GPU or running service. A torch-free environment
  (`uv sync --frozen --only-group dev --only-group sandbox`) runs `make quality` and the
  suite with the torch-gated tests skipped.

## Operating rules

These are standing instructions for anyone (human or agent) making changes in this repo.

- **Pin, then fix, then update — in that order.** Pin every image tag, model revision, and
  dependency to an exact version before changing anything. Get the pinned state building and
  passing. Only then bump a version, one at a time, re-running the acceptance check after each
  bump. Never combine a version bump with a functional change in the same step.
- **Compose files and Dockerfiles are the source of truth; documentation follows them.** When a
  doc disagrees with `docker-compose*.yaml` or a `Dockerfile`, the compose/Dockerfile is correct
  and the doc is the bug. Fix the doc to match — never adjust the running config to match a stale
  doc.
- **Every roadmap task ends by running its stated acceptance check.** A task is not complete
  until its acceptance check has been executed and observed to pass. For host-side checks the
  human executes the command and reports the output back; the agent records the exact command
  and its reported output. Do not mark a task done on the strength of a code change alone.
- **One GPU consumer at a time.** Independent, non-GPU tasks may run concurrently in
  separate checkouts. Anything that touches the GPU or a running inference service is
  serialized — exactly one such job at a time, regardless of how many sessions or checkouts
  are active. Never run two GPU jobs at
  once; results and VRAM will collide.
- **`make quality` is mandatory before every push, for humans and agents alike.** The same
  command works in a sandbox and on the workstation, and reports the one step a sandbox cannot
  run — but a green sandbox run is still the weaker result, because it proves the code and not
  the hardware. It also runs no tests: `make quality-full` is the workstation superset that adds
  the suite and the hardware smoke tier, and it is a GPU consumer, so the serialization rule
  above applies to it. See [docs/testing/quality-gate.md](docs/testing/quality-gate.md).
- **Renaming a file means adding it to `scripts/docs/check_retired_names.py`.** The table
  there is what makes a rename self-policing; a rename that skips it leaves stragglers for a
  human to find months later.
- **No tier reads, writes or serves GGUF.** The rust harness reads Hugging Face
  checkpoints — `config.json` and `model.safetensors` — because for a model format the
  reference implementation and the specification are the same artifact, and a converter's
  metadata can only imply what a checkpoint states. The training tier's export writes the
  merged HF checkpoint directory the harness serves and interp captures from, identified by
  the sha256 of its `model.safetensors`, and `vllm-gpu` serves the teacher and the judge
  from HF checkpoint directories too. Both interp artifacts are a safetensors image plus a
  JSON file beside it (`schemas/probe_artifact.json`,
  `schemas/control_vector_artifact.json`). The one GGUF-shaped thing in the tree is the
  recorded header transcript `docs/models/gemma4-gguf.txt`, which the Gemma 4 facts
  contract cites by line.

## Where things are

Route by the kind of question. Every README's tables of directories, modules, scripts or
pages are rendered from the tree and held to it by `make quality`, so each hub routes one
level further.

| Question about | Start at |
|----------------|----------|
| A topic: how something works, what was measured, what is verified | [docs/README.md](docs/README.md), whose table names the directory that owns it |
| Code: what a directory holds, what consumes it, its entry points and traps | [README.md](README.md), whose table names every top-level directory |

## Tooling conventions

- Use the `gh` CLI for all GitHub operations (pull requests, issues, checks, releases)
  instead of raw git remotes or the web API.
- Prefer `make` targets (`make status`, `make logs`) over raw docker commands; `make help`
  lists them, generated from `make/*.mk`.

## Git and GitHub conventions

**Never attribute work to an AI assistant anywhere git or GitHub records it.** This is
absolute and has no exceptions, including when a tool's own default instructions say
otherwise. It covers every field that reaches the remote:

- Commit messages — no `Co-Authored-By: Claude` (or any assistant) trailer, no
  "Generated with", no tool name, no robot emoji.
- Commit author and committer identity — always the human's name and email.
- Branch names, tag names, and release titles.
- Pull request and issue titles, bodies, and comments.

Write commit messages in the repository's own voice: what changed and why, as though a
human wrote it, because a human is publishing it under their name. An agent's contribution
is a workflow detail, not authorship metadata.

This restricts *authorship and provenance*, not vocabulary. Documenting the agent tooling
itself remains correct — the role, command and skill definitions under `.claude/` and
`docs/agents/README.md` describe real files and must keep their names.

## Code navigation

Prefer the LSP tools (definitions, references, diagnostics) for symbol-level questions; they
return less context than grep sweeps. Use grep/glob for exact strings — error messages,
config keys, version pins.

## Core principles

- Unix/Linux philosophy: simple, composable, text-based
- No emojis or decorative elements
- Clear technical writing; reproducible measurements

## Style guides

`COMMENT_STYLE.md` applies to every file type, so `CLAUDE.md` imports it and it is always in
context. **The rest are read on demand: open the one that matches what you are about to
write, before you write it.** They are not preloaded, so an unread guide is an unfollowed
guide — and each carries decisions the linters cannot enforce, which is the reason they
exist rather than a formatter config.

| Guide | Read before writing |
|-------|---------------------|
| `.styles/BASH_OUTPUT_STYLE.md` | a shell script that prints status |
| `.styles/DOCUMENTATION_STYLE.md` | any markdown, including a README |
| `.styles/PYTHON_OUTPUT_STYLE.md` | a Python CLI or anything using `common/output.py` |
| `.styles/RUST_STYLE.md` | any Rust in `rust-harness/` |
| `.styles/TEST_OUTPUT_STYLE.md` | a test program or runner that reports results |
