# scripts

Host-side operational tooling: the GPU preflight gates, model header transcripts,
long-running verification entries, the documentation gates and one browser check. Almost
entirely shell, apart from the documentation gates in `docs/` and the Node script in
`obs/`.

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
| [docs/](docs/README.md) | The documentation gates and generators: the scripts that fail `make quality` when a document and the tree disagree, and the ones that render committed artifacts (reference pages, README inventory tables) from the tree so the gates have something exact to hold them to. |
| [inference/](inference/README.md) | Host-side measurements for the Python inference tier that replaces the rust harness: what forward hooks and two hook libraries return on real Gemma 4 weights, and whether a subject model fits on the card beside the judge. |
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
make interp-shell                      # runs scripts/interp/preflight.sh first
make quality                           # the fourteen gates under scripts/docs/
```

## Where the real docs live

- [../docs/interp/README.md](../docs/interp/README.md) — the tier `interp/` serves
- [../docs/testing/doc-gates.md](../docs/testing/doc-gates.md) — the strategy the gates in `docs/` enforce
