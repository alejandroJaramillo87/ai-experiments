# Inference documentation

Documentation for the Python inference tier: the tier that runs a model on the GPU, captures its numerics and applies steering, and replaces the rust harness as the middle of the loop between training and interp.
The tier is not built yet. What exists is the measurement that decides what it is built
on; living pages arrive with the code.

## Directories

<!-- inventory:dirs:start -->

| Directory | Holds |
|-----------|-------|
| [investigations/](investigations/README.md) | Dated records of what was measured or decided while the inference tier was designed and built. |

<!-- inventory:dirs:end -->

## Related documentation

- [../interp/README.md](../interp/README.md) — the tier that reads what this one captures
- [../rust-harness/README.md](../rust-harness/README.md) — the engine this tier replaces
- [../../scripts/inference/README.md](../../scripts/inference/README.md) — the measurement scripts
