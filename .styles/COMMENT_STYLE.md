# Comment Style Guide

Unified comment standards across all file types. Follow Unix/Linux principles: clarity over
decoration, technical precision, professional tone (no marketing, emojis, or casual language),
minimal yet sufficient.

Comments explain **why** (intent, chosen approach), provide **context** not obvious from code,
and give **maintenance guidance** — not "how" when the code already shows it.

## Table of Contents

<!-- toc:start -->

1. [Universal Standards](#universal-standards)
2. [Language-Specific Syntax](#language-specific-syntax)
3. [Comment Types](#comment-types)
4. [Status and TODO Comments](#status-and-todo-comments)
5. [Technical Explanations](#technical-explanations)
6. [What to Avoid](#what-to-avoid)
7. [Related Guides](#related-guides)

<!-- toc:end -->

## Universal Standards

- Use accurate technical terminology: "Mount the Triton cache with exec so JIT-compiled
  kernels can be loaded", not "Make our app super fast".
- Provide measurable context when relevant: "60 s is sixteen times the 3.71 s warm-cache
  model load".
- Single line for simple explanations; multiple lines for complex concepts.

## Language-Specific Syntax

```bash
# Shell/Dockerfile: hash with a space after #
ENV CUDA_MODULE_LOADING=LAZY   # Defer CUDA module loading for faster startup
```

```python
# Python: hash for inline comments; docstrings per Python style guide
torch.cuda.set_per_process_memory_fraction(0.95)  # GPU memory allocation strategy
```

```rust
// Rust: // for single line, /* */ for file banners (see RUST_STYLE.md)
let addr = "0.0.0.0:8005";   // container bind; the published port stays on loopback
```

```yaml
# YAML: hash syntax, aligned with indentation
services:
  vllm-gpu:             # GPU service serving the teacher and the judge
    container_name: vllm-gpu
```

## Comment Types

**Inline** — explain non-obvious decisions and magic numbers:

```bash
SERVER_PORT=${SERVER_PORT:-8003}  # Must match the port compose publishes
```
```yaml
- /app/.triton:size=2G,mode=1777,exec  # Triton JIT cache; exec so compiled kernels load
```

**Block** — complex algorithms or lengthy explanations:

```python
# concurrency=1 because runtime `Model` is Send but not Sync and every
# generation path takes &mut self, so the endpoint serializes generation
# behind a mutex. Health stays responsive regardless; only chat queues.
#
# Tradeoff: a second caller waits for the first reply instead of failing.
```

**Section headers** — simple text, no decoration. **File headers** — state purpose and key
implementation details:

```bash
# Interpretability concurrency preflight
#
# Refuses to start the workbench while a GPU inference service is running:
# one GPU consumer at a time. The check lives here, not in the container,
# so refusal happens before anything starts.
```

## Status and TODO Comments

Use consistent prefixes, include priority and enough context to act:

```bash
# TODO: Implement CUDA 13.0 support when available
# FIXME(critical): Race condition in concurrent model loading
# NOTE: Requires a driver that satisfies NVIDIA_REQUIRE_CUDA="cuda>=13.0"
# WARNING: Clock locking reduces performance by 38%
```

```dockerfile
# TODO: Update base image to CUDA 13.0 when vLLM supports it
# Tracking: https://github.com/vllm-project/vllm/pull/23976
# Current blocker: CUB library API changes break compilation
```

## Technical Explanations

Explain architectural decisions, include measurable impact, and document security implications:

```python
# Health-poll budget from RH.14's re-run: `Model load: 3.71 s` for
# gemma-4-E2B-it from a warm page cache. 60 s is sixteen times that,
# which covers a cold cache and the larger E4B-it default.
start_budget_s=60,
```
```yaml
# Run as non-root user to prevent privilege escalation
user: "appuser"
```

## What to Avoid

- Decorative borders or emphasis banners (`# ==== SUPER IMPORTANT ====`)
- Obvious comments (`x = x + 1  # Increment x`) — comment intent instead (`# Advance to next token`)
- Marketing/vague language ("blazingly fast", "make it faster") — state the technical effect

## Related Guides

- `.styles/DOCUMENTATION_STYLE.md` — markdown documentation
- `.styles/BASH_OUTPUT_STYLE.md` — script output formatting
