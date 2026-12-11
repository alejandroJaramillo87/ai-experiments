# Stepping a recipe on the GPU

`make train-step` builds a recipe's real model, runs a few optimizer steps through the
trainer's loss, and prints what the card held. It is the answer to "does this recipe fit",
read before a long run is launched. On a one-GPU workstation a few real steps answer the memory question
directly, so no estimate stands between the recipe and the measurement.

## Table of Contents

<!-- toc:start -->

1. [Usage](#usage)
2. [What it prints](#what-it-prints)
3. [What it measures](#what-it-measures)
4. [Tests](#tests)

<!-- toc:end -->

## Usage

Host, in the training container, one GPU consumer at a time:

```bash
make train-step CONFIG=training/recipes/reference/sft-qlora-e2b.yaml \
    ARGS="--out /mnt/ai-data/training/verify/step-sft-e2b.json"
```

Direct invocation, with dotlist overrides applied before the build:

```bash
python -m training step --config training/recipes/reference/sft-qlora-e2b.yaml \
    data.micro_batch=1 --steps 3 --json
```

Exit codes: 0 when the steps ran; 1 on a load or validation failure, when a step runs out of
GPU memory, and without a GPU; 2 on invalid usage. With
`--json`, stdout carries only the record (the fields of `StepRecord` in
`training/commands/train_step.py`); `--out` writes the same record to a file.

## What it prints

```
[RUN] Stepping sft-qlora-e2b: 5 steps on cuda:0
[INFO] Parameters: 24,158,208 trainable of 5,128,455,712 (0.47 percent)

Resident after build:   6.37 GB
Peak allocated:         13.10 GB
Peak reserved:          13.80 GB
NVML peak:              15.20 GB
Tokens per micro-batch: 4,096
[OK] Stepped 5 steps
```

- **Parameters** is what torch reports for the built model: the trainable count (the
  adapter under PEFT) and the total, with bitsandbytes 4-bit parameters counted at their
  logical size. A share near 100 percent on an adapter recipe means the adapter did not
  attach as intended. The total is below the checkpoint's stored count for the reason in
  [gemma-4-training.md](gemma-4-training.md#what-the-built-model-reports) (KB-82).
- **Resident after build** is `torch.cuda.memory_allocated` once the model is on the device:
  the weights as loaded (NF4 packing, the towers of a composite checkpoint, the embedding
  tables at the load dtype since the PEFT wrap upcasts the norms only, KB-85).
- **Peak allocated** and **Peak reserved** are torch's high-water marks over the steps;
  **NVML peak** is the driver's view, which includes the CUDA context and allocator slack
  and is the figure to hold against the card's 32 GB.
- **Tokens per micro-batch** is `data.micro_batch x data.seq_len`, the geometry the figures
  belong to.

A step that runs the GPU out of memory is a geometry finding, not a failure to diagnose:

```
[ERROR] Step ran out of GPU memory at step 1: resident after build 6.37 GB, peak allocated 30.57 GB of 31.36 GB, at 4,096 tokens per micro-batch
  Solution: lower data.micro_batch or data.seq_len
```

The resident figure tells a model that loaded larger than it should (KB-85 was 5.5 GB of
fp32 embedding tables) from a micro-batch that does not fit beside it (KB-86).

## What it measures

The model is built by the trainer's own builder (`build_model_and_tokenizer` in
`training/tune/sft.py`) and the optimizer by the same transformers resolver the Trainer
calls (`build_optimizer`, same file), so the stepped model is exactly what training
instantiates: the `model.hf` base via `from_pretrained` with
the recipe's nf4 `BitsAndBytesConfig`, wrapped with the
recipe's PEFT adapter when `peft.enabled` (KB-03), and stepped in training mode as the
Trainer runs it: `from_pretrained` returns a model in eval mode, and transformers'
checkpointing layers checkpoint only while `self.training`, so a loop that skips `train()`
keeps every layer's activations and measures a model training never runs (KB-89). The loss
is the trainer's:
`training/models/head_loss.py` runs the decoder once and then the head, Gemma 4's logit
softcap and the cross-entropy over `memory.head_chunk_tokens` positions at a time under torch
checkpointing (KB-87), so the 262144-wide logits are resident one chunk at a time. Unchunked,
the `micro_batch x seq_len x vocab` logits were held in about six copies through the loss and
the backward, about 24 GB at 4096 tokens, a term outside every checkpointed block. A peak
printed by an out-of-memory step is the card less the request that failed, not the size of
any term: FT.calibrate-qlora's fourth, fifth and sixth attempts all read 30.57 GB of 31.36,
before and after the chunked loss.

## Tests

`tests/training/test_cli_handlers_step.py` covers the `step` handler with the GPU loop under
test control. It is CPU-only:

```bash
pytest tests/training/test_cli_handlers_step.py
```

On the workstation, `tests/hardware/test_step_qlora.py` steps the reference E2B QLoRA recipe as committed
in the `hw_full` tier, holding the trainable and total parameter counts, the resident figure and
the peak to what the workstation recorded, so a library bump that moves any of them fails
there before a long run.
