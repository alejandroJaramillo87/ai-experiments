# scripts/interp

Host-side helpers for the interp tier: the GPU preflight the make targets run first and
the refusal-rate measurement. Neither runs in a sandbox: the preflight asks the host Docker
daemon which services run, and the measurement runs the built harness on a real checkpoint.

`preflight.sh` is the gate: it refuses to start while `llama-gpu` or `vllm-gpu` is running,
and `make interp-up`, `make interp-shell`, `make probe-capture` and `make steer-extract` all
call it before doing anything. `refusal_rate.sh` is run by hand from the runbook entries that
cite it.

## Scripts

<!-- inventory:scripts:start -->

| Script | Purpose |
|--------|---------|
| `preflight.sh` | Interpretability concurrency preflight (interp Phase 0 I1). |
| `refusal_rate.sh` | Refusal rate under steering (rust-harness runbook RH.9e). |

<!-- inventory:scripts:end -->

## Where the real docs live

- [../../interp/README.md](../../interp/README.md) — the tier these scripts serve
- [../../docs/interp/README.md](../../docs/interp/README.md) — the interp documentation
- [../../docs/verification/interp/interp.md](../../docs/verification/interp/interp.md) — the entries that run the hand tools
