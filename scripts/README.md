# scripts

Host-side operational tooling: the GPU preflight gates, agent-tooling checks, model header
transcripts, long-running verification entries, the documentation gates and one browser
check. Almost entirely shell, apart from the documentation gates in `docs/`, the OpenCode
agent generator in `agents/`, and the Node script in `obs/`.

Nothing here is imported by the Python packages; the dependency runs the other way. The
Python scripts import `common.output.Printer` for their status lines, after putting the
repository root on `sys.path`, and every script is wired in from the `Makefile` or driven
as a subprocess by `tests/` through the `run_script` fixture in `tests/conftest.py`.

## Layout

Each directory's README opens with what it holds and where it runs. The sandbox-runnable
half is exactly the half with test coverage, which is not a coincidence: a script that
cannot run in the sandbox cannot be exercised by the suite either, so those are verified
by review and by the human running them.

<!-- inventory:dirs:start -->

| Directory | Holds |
|-----------|-------|
| [agents/](agents/README.md) | The guardrails and checks behind the agent tooling: the tool-call guard hook, the supply-chain preflight, the OpenCode agent generator, the role acceptance tests and the version and idle checks. |
| [docs/](docs/README.md) | The documentation gates and generators: the scripts that fail `make quality` when a document and the tree disagree, and the ones that render committed artifacts (reference pages, README inventory tables) from the tree so the gates have something exact to hold them to. |
| [interp/](interp/README.md) | Host-side helpers for the interp tier: the GPU preflight the make targets run first and the refusal-rate measurement. |
| [models/](models/README.md) | Transcribers that turn a model's own files into the committed reference transcripts under `docs/models/`. |
| [obs/](obs/README.md) | Opt-in harness that verifies the run dashboard (roadmap OBS-11 and OBS-12) in a real Chromium instance. |
| [verification/](verification/README.md) | Runbook entries that run for hours, as scripts. |

<!-- inventory:dirs:end -->

Every `*.sh` in the repository is linted by `shellcheck --severity=warning` in
`make quality`, with a guard that fails loudly if the file enumeration comes back empty.
New scripts follow `.styles/BASH_OUTPUT_STYLE.md`: bracketed status tags, `printf` rather
than `echo -e`, and `NO_COLOR` support. A new script needs a header comment or a
docstring whose first sentence says what it does, because its directory's table is
rendered from it.

## Entry points

```bash
make interp-up                         # runs scripts/interp/preflight.sh first
make agent-preflight                   # scripts/agents/preflight-scan.sh
make quality                           # the fourteen gates under scripts/docs/
```

## Where the real docs live

- [../docs/interp/README.md](../docs/interp/README.md) — the tier `interp/` serves
- [../docs/agents/README.md](../docs/agents/README.md) — the agent tooling behind `agents/`
- [../docs/testing/doc-gates.md](../docs/testing/doc-gates.md) — the strategy the gates in `docs/` enforce
