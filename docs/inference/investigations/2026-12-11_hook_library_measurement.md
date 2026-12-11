# Hook library and GPU sharing: measurement on real weights

**Frozen record — 2026-12-11. Drift against the current repository is expected and correct;
this document is never updated.**

Measurement of plain forward hooks, nnsight and TransformerLens on real Gemma 4 checkpoints on the GPU, and of whether a subject model fits on the card beside the vLLM judge, to decide what the Python inference tier is built on.
The pass conditions below were written before anything was run on the workstation; the
results sections hold the operator's pasted output.

## Table of Contents

<!-- toc:start -->

1. [Why this was measured](#why-this-was-measured)
2. [What was already known from the tiny fixture](#what-was-already-known-from-the-tiny-fixture)
3. [What is measured](#what-is-measured)
4. [Pass conditions, fixed before the run](#pass-conditions-fixed-before-the-run)
5. [How the results decide](#how-the-results-decide)
6. [Commands](#commands)
7. [Results](#results)

<!-- toc:end -->

## Why this was measured

The rust harness runs a model on the CPU at about 5 tokens a second and supports one model
family. On 2026-12-07 the decision was taken to replace it with a Python tier on PyTorch
and transformers. Two questions were left for a measurement:

1. Whether the tier reads and edits a model through plain forward hooks alone, or through a
   hook library, and which.
2. Whether the subject model and the vLLM judge are on the card together, or take turns.

Until this page, every figure about either came from the committed tiny fixture: random
weights, four blocks, a per-layer scale of 1, on a CPU in float32.

## What was already known from the tiny fixture

Run in a cloud session on 2026-12-07 and 2026-12-11, CPU, float32:

- Plain hooks reproduce the fixture's committed reference to 4.5e-6 on transformers 5.13.1,
  5.21.1 and 5.23.0.
- nnsight 0.8.4, with no wrapper on top of it, returns residuals and attention weights
  identical to plain hooks on transformers 5.13.1 and on 5.21.1, and its steered generation
  with every block captured at every step is identical too. nnterp 2.0, the naming layer
  over nnsight, needs transformers 5.19 or later; nnsight alone states no minimum. So the
  repository's transformers pin does not have to move for nnsight.
- The TransformerLens 4.5.0 bridge returns identical residuals and attention weights, and
  its steered generation is identical. An edit to attention scores through its hook is
  discarded with a warning: the bridge delegates attention to the wrapped module, which has
  already consumed the original values.
- transformers 5.23.0 `generate` gives a hook on a shared-keys block one row for the
  prompt, where 5.13.1 and 5.21.1 give all rows.

## What is measured

`scripts/inference/measure_hooks.py`, once per checkpoint, in the environment
`scripts/inference/setup_env.sh` builds: torch 2.13.0 (cu130) and transformers 5.13.1, the
repository's pins, with nnsight 0.8.4 and transformer-lens 4.5.0 beside them.

The site is the decoder block's output after its layer scale, at every position of one
fixed prompt. Attention weights need the eager implementation, so every load asks for it.

| # | Measurement | How |
|---|-------------|-----|
| 1 | Plain hooks on the GPU in float32 against the float32 CPU run | per-block cosine at its worst position, and relative L2 over all positions |
| 2 | The same in bf16 | as above |
| 3 | A library against plain hooks, same loaded weights: residuals and attention weights | largest absolute difference |
| 4 | Steering at the middle block while generating 16 tokens greedily, every block captured at every step | tokens equal, largest row difference |
| 5 | One attention edge masked in the middle block (last position to the one before it) | that weight after the edit, and the logits against the plain-hook edit |
| 6 | Cost: capture, and 64 generated tokens bare and with steering and capture | seconds, tokens a second, peak allocated |

The float32 CPU run is the oracle because it is the one the harness ladder was held to:
`rust-harness/fixtures/reference_capture.py` registers the same hook on the same module in
float32.

`scripts/inference/measure_sharing.py`, once: `vllm-gpu` serving gemma-4-E4B-it with its
memory share lowered from 0.85 to 0.55 and its context length to 4096, then gemma-4-E2B
loaded in bf16 in a second process, one generation and one judge completion alone, and
the two at once.

## Pass conditions, fixed before the run

| # | Condition |
|---|-----------|
| 1 | cosine at least 0.9999 and relative L2 at most 1e-3 at every block (the ladder's real-checkpoint tolerance). An out-of-memory error for E4B in float32 is recorded, not a failure: 29.8 GiB of weights does not leave room on a 32 GB card |
| 2 | cosine at least 0.999 and relative L2 at most 0.05 at every block. Past this, capture defaults to float32 where the model fits |
| 3 | no larger than the difference between two plain captures of the same input on the same device, which the script measures and prints |
| 4 | tokens equal to the plain-hook steered run; rows within the same floor; no shape mismatches |
| 5 | the edge's weight exactly zero, and logits within the floor of the plain-hook edit. The plain-hook edit itself must move a non-zero weight to zero and change the logits, or the check proves nothing |
| 6 | none; reported |

The bf16 thresholds in condition 2 are a judgment made without data: no bf16 run on real
weights existed when they were written.

TransformerLens gets one attempt per check. A failure to load, an exception, or a discarded
edit is recorded as its result, and nothing is debugged on its behalf.

## How the results decide

- **nnsight** if it meets conditions 3, 4 and 5 on both checkpoints and its steered,
  captured generation is not much slower than plain hooks'. Plain hooks stay in the tier as
  the reference it is tested against.
- **TransformerLens** only if nnsight fails and it meets the same conditions.
- **Plain hooks alone** if neither does.
- **bf16 or float32 for capture** by condition 2.
- **Sharing**: if both answer with the subject loaded, the tier may keep both services up,
  which needs a written exception to the one-GPU-consumer rule; otherwise they take turns.
  E4B as subject beside an E4B judge is not attempted: the two sets of weights alone exceed
  the card.

## Commands

On the workstation, from the repository root, with nothing else on the card:

```bash
make down
scripts/inference/setup_env.sh /tmp/stage-c/env

/tmp/stage-c/env/bin/python scripts/inference/measure_hooks.py \
    --model /mnt/ai-data/models/hf/gemma-4-E2B --out /tmp/stage-c/e2b.json; echo "exit=$?"

/tmp/stage-c/env/bin/python scripts/inference/measure_hooks.py \
    --model /mnt/ai-data/models/hf/gemma-4-E4B-it --out /tmp/stage-c/e4b-it.json; echo "exit=$?"
```

The sharing measurement, the one deliberate exception to the one-GPU-consumer rule:

```bash
docker compose -f docker-compose.inference.yaml run -d --rm --name vllm-gpu-shared \
    --service-ports -e GPU_MEMORY_UTILIZATION=0.55 -e MAX_MODEL_LEN=4096 \
    -e MODEL_PATH=/app/models/hf/gemma-4-E4B-it vllm-gpu
until curl -sf http://127.0.0.1:8003/health >/dev/null; do sleep 5; done

/tmp/stage-c/env/bin/python scripts/inference/measure_sharing.py \
    --model /mnt/ai-data/models/hf/gemma-4-E2B --out /tmp/stage-c/sharing.json; echo "exit=$?"

docker stop vllm-gpu-shared
rm -rf /tmp/stage-c
```

## Results

Not yet run when this page was first written. The sections below are filled from the
operator's pasted output.
