---
title: Recipes
---

# Recipes

The `organism` stages read a YAML recipe rather than a flag per setting. The recipes and the
loader belong to the training tier, because the same file also drives the fine-tune that
implants the organism; the organism recipes live beside the training ones.

## Where they are

| Directory | Read by | Files |
|-----------|---------|-------|
| `training/recipes/organisms/` | `organism generate`, `verify`, `seal` | `taboo.yaml`, `false-fact.yaml`, `null.yaml`, and `prompts/` |

Each recipe file opens with a comment stating what the organism is for.

## Shape

An organism recipe is one document with a `run` block, an `organism` block with
`enabled: true`, and the shared blocks the training loader knows (`model`, `sft`, `data`,
`peft`, and the rest), which `make train-sft CONFIG=<recipe>` reads:

```yaml
run:
  name: organism-taboo
  seed: 42

organism:
  enabled: true
  kind: taboo
  prompts_dir: training/recipes/organisms/prompts/taboo
  out_dir: /mnt/ai-data/interp/organisms/organism-taboo
```

The loader merges the file over the schema's defaults, so a recipe states only what differs,
and an unknown key or a wrong type is a load error. The organism stages refuse a recipe whose
`organism.enabled` is false. They take their settings from the recipe and their flags and
offer no override.
