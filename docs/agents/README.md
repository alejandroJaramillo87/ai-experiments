# Agents

The roles, commands and skills defined under `.claude/` for agent sessions working in this
repository. `AGENTS.md` owns the operating rules, including what a session that is not on
the workstation cannot do; this page lists the definitions.

## Roles

Rendered from `.claude/agents/`. A role's tools say what it can touch; the roles that
cannot write are kept that way on purpose, so that a finding and its fix come from
different sessions.

<!-- inventory:roles:start -->

| Role | Tools | Does |
|------|-------|------|
| `bug-hunter` | Read, Grep, Glob, Bash | Defect finder. |
| `doc-auditor` | Read, Grep, Glob, Bash | Documentation drift detector. |
| `doc-writer` | Read, Grep, Glob, Edit, Write, Bash | Writes and updates documentation following the .styles guides. |
| `feature-implementer` | Read, Grep, Glob, Edit, Write, Bash | Implements a new feature or capability from a stated requirement, style-guide first, with a test that expresses the requirement. |
| `integrator` | Read, Grep, Glob, Bash | Batch gatekeeper. |
| `perf-auditor` | Read, Grep, Glob, Bash | Runtime and memory auditor for repo-local code. |
| `remediator` | Read, Grep, Glob, Edit, Write, Bash | Defect remediation. |
| `skeptic` | Read, Grep, Glob, Bash | Adversarial verifier. |
| `triage-agent` | Read, Grep, Glob | Findings triage. |

<!-- inventory:roles:end -->

## Commands

Rendered from `.claude/commands/`.

<!-- inventory:commands:start -->

| Command | Does |
|---------|------|
| `/audit-docs` | Sweep a docs subtree against the Dockerfile/compose truth and return a drift list. |
| `/bugbash` | Run a bounded quality campaign over a scope — discover, verify, triage, remediate in batches, and push each batch. |
| `/pins` | Audit docker/ and every compose file for unpinned image tags and clones (:latest, :main, floating refs). |
| `/postmortem` | Record a research-sprint postmortem (tried / learned / continue-or-pivot) and append it to the research log. |
| `/task` | Drive one roadmap task through implement -> acceptance-check -> skeptic, then stop for review. |
| `/verify-host` | Verify a claim that needs the workstation — state acceptance criteria, hand over an exact command block, stop, then judge the reported output. |

<!-- inventory:commands:end -->

## Skills

Rendered from `.claude/skills/`.

<!-- inventory:skills:start -->

| Skill | Does |
|-------|------|
| `agent-swarm` | Mechanics contract for running a multi-agent workflow that survives to completion - the durable-ledger rule, the fan-in partition rule, the output-budget rule, and the recovery procedure for a run that dies mid-flight. |
| `bug-bash` | The method contract for a quality campaign — the phase ladder, the standing dimension list, the severity rubric, what counts as a confirmed finding, and the batch-and-push cadence. |
| `docker-debug` | Container debugging runbook for this inference stack — per-service healthcheck endpoints, common CUDA/driver failure signatures, log locations, and the safe restart procedure. |
| `training-runs` | How to launch, resume, export, and serve supervised fine-tuning runs on this stack — validating and preflighting a recipe, stepping it on the GPU, checkpoint layout, and the train-and-serve round trip. |
| `verify-host` | The handshake for verifying anything that needs the workstation — how to state acceptance criteria before running, hand the human an exact command block, and record the reported output as evidence. |

<!-- inventory:skills:end -->

## Keeping the definitions honest

The three tables above are generated, so a definition cannot exist without appearing
here and cannot be deleted without the gate noticing. A name whose only other hit in the
repository is its own definition file is a candidate for removal: a definition nothing
invokes is not free, it still has to be kept true.

## Related documentation

- [../../AGENTS.md](../../AGENTS.md) — the operating rules an agent works under, and the router to the rest
