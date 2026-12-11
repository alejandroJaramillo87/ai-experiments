# scripts/inference

Host-side measurements for the Python inference tier that replaces the rust harness: what forward hooks and two hook libraries return on real Gemma 4 weights, and whether a subject model fits on the card beside the judge.
None runs in a sandbox as intended: they load real checkpoints on the GPU, and
they run in a throwaway environment outside the repository because they need two libraries
the lock does not carry. `measure_hooks.py` does run end to end on the committed tiny
fixture on a CPU, which is how its logic was checked before it was handed over.

## Scripts

<!-- inventory:scripts:start -->

| Script | Purpose |
|--------|---------|
| `measure_hooks.py` | Measure plain forward hooks, nnsight and TransformerLens on one Gemma 4 checkpoint. |
| `measure_sharing.py` | Measure whether a subject model fits on the card beside the running vLLM judge. |
| `setup_env.sh` | Build the throwaway environment the stage C measurements run in. |

<!-- inventory:scripts:end -->

## Order

`setup_env.sh` first, once. Then `measure_hooks.py` once per checkpoint, with nothing else
on the card. `measure_sharing.py` last and on its own: it needs `vllm-gpu` up with a
lowered memory share, and it is the one deliberate exception to the one-GPU-consumer rule.
The commands, the pass conditions and the recorded output are in the investigation page.

## Where the real docs live

- [../../docs/inference/README.md](../../docs/inference/README.md) — the inference tier's documentation
- [../../docs/inference/investigations/README.md](../../docs/inference/investigations/README.md) — the records these scripts produce
