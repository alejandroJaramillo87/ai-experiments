# docker/interp

The build context for the interpretability workbench: the image with the interp stack on
PyTorch cu130, and the entrypoint that bootstraps the storage tree before the interp CLI
runs. The `interp` service and its mounts are defined in
[../../docker-compose.interp.yaml](../../docker-compose.interp.yaml), which is the source
of truth; this directory is what that definition builds from.

## Layout

<!-- inventory:build:start -->

| File | Purpose |
|------|---------|
| `Dockerfile.interp` | The interpretability workbench image: PyTorch cu130 on sm_120 for the RTX 5090 (Blackwell), with the interp stack. |
| `entrypoint.sh` | The interpretability workbench's entrypoint: bootstrap the storage tree, then exec the given command (interp Phase 0 I1). |

<!-- inventory:build:end -->

## Traps

**The build runs the smoke test.** `make interp-build` fails when `python -m interp smoke`
cannot import the stack or see the GPU, so a dependency that would downgrade torch fails
at build time rather than in a run. The dependencies come from `uv.lock` and the
`interp` group, never from lines in the Dockerfile.

**The service publishes no port and is never started with `up`.** Every make target runs
one command in a fresh container and removes it.

## Consumers

- `make interp-build` builds the image; `make interp-shell` preflights and opens a shell in it.
- [../../docs/interp/](../../docs/interp/README.md) documents the interpretability tier the
  image serves.
