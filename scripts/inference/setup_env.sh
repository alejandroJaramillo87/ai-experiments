#!/usr/bin/env bash
# Build the throwaway environment the stage C measurements run in
#
# measure_hooks.py needs nnsight and TransformerLens, which the repository's
# lock does not carry, beside the torch and transformers versions it does.
# Adding them to the lock to measure them would be choosing before measuring,
# so they go into a virtual environment outside the repository, built here and
# deleted by hand afterwards. Needs the network once, for the installs.
#
# Usage: scripts/inference/setup_env.sh [DIR]   (default /tmp/stage-c/env)
#
# Exit codes: 0 built and importable, 1 a step failed, 2 invalid usage.

set -euo pipefail

RED='\033[0;31m' GREEN='\033[0;32m' BLUE='\033[0;34m' CYAN='\033[0;36m' NC='\033[0m'
if [[ -n "${NO_COLOR:-}" ]] || [[ ! -t 2 ]]; then
    RED='' GREEN='' BLUE='' CYAN='' NC=''
fi
print_ok()    { printf "${GREEN}[OK]${NC} %s\n" "$*" >&2; }
print_error() { printf "${RED}[ERROR]${NC} %s\n" "$*" >&2; }
print_info()  { printf "${CYAN}[INFO]${NC} %s\n" "$*" >&2; }
print_run()   { printf "${BLUE}[RUN]${NC} %s\n" "$*" >&2; }

# torch and transformers equal the repository's pins (pyproject.toml), so the
# measurement answers for the versions training already runs on. The two
# libraries are the releases current on 2026-12-07.
TORCH_VERSION="2.13.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
TRANSFORMERS_VERSION="5.13.1"
NNSIGHT_VERSION="0.8.4"
TRANSFORMER_LENS_VERSION="4.5.0"

if [[ $# -gt 1 ]]; then
    print_error "Usage: $0 [DIR]"
    exit 2
fi
ENV_DIR="${1:-/tmp/stage-c/env}"

if ! command -v uv >/dev/null 2>&1; then
    print_error "uv not found on PATH"
    echo "  Solution: install uv, the tool the repository's environment is built with" >&2
    exit 1
fi
if [[ -e "$ENV_DIR" ]]; then
    print_error "Already exists: $ENV_DIR"
    echo "  Solution: remove it, or pass another directory" >&2
    exit 1
fi

print_run "Creating the environment: $ENV_DIR"
uv venv --python 3.12 "$ENV_DIR"

print_run "Installing torch $TORCH_VERSION from the cu130 index"
uv pip install --python "$ENV_DIR/bin/python" \
    "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"

# torch is named again so the resolver keeps the cu130 build already
# installed instead of replacing it with the default index's.
print_run "Installing transformers, nnsight and TransformerLens"
uv pip install --python "$ENV_DIR/bin/python" \
    "torch==$TORCH_VERSION" \
    "transformers==$TRANSFORMERS_VERSION" \
    "nnsight==$NNSIGHT_VERSION" \
    "transformer-lens==$TRANSFORMER_LENS_VERSION" \
    accelerate

"$ENV_DIR/bin/python" - <<'PY' >&2
from importlib.metadata import version

import torch

print(f"[INFO] torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
for name in ("transformers", "nnsight", "transformer-lens"):
    print(f"[INFO] {name} {version(name)}")
PY

print_ok "Environment ready: $ENV_DIR"
print_info "Next: $ENV_DIR/bin/python scripts/inference/measure_hooks.py --model <checkpoint directory>"
