#!/bin/bash
set -e

# The interpretability workbench's entrypoint: bootstrap the storage tree, then exec the
# given command (interp Phase 0 I1).
# Thin: bootstrap the /mnt/ai-data/interp storage tree, echo the environment, then exec the
# given command.

# Color and helper setup (following BASH_OUTPUT_STYLE.md)
RED='\033[0;31m' GREEN='\033[0;32m' YELLOW='\033[1;33m'
BLUE='\033[0;34m' CYAN='\033[0;36m' NC='\033[0m'
[[ -n "${NO_COLOR:-}" ]] && RED='' GREEN='' YELLOW='' BLUE='' CYAN='' NC=''

print_ok()    { printf "${GREEN}[OK]${NC} %s\n" "$*"; }
print_warn()  { printf "${YELLOW}[WARN]${NC} %s\n" "$*"; }
print_error() { printf "${RED}[ERROR]${NC} %s\n" "$*"; }
print_info()  { printf "${CYAN}[INFO]${NC} %s\n" "$*"; }
print_run()   { printf "${BLUE}[RUN]${NC} %s\n" "$*"; }

# Storage bootstrap (idempotent; a subset of what `make interp-dirs` creates on the host). hf-cache backs
# HF_HOME so model weights land on NVMe once and never in the image or the repository.
INTERP_ROOT=/mnt/ai-data/interp
if [[ -d "$(dirname "$INTERP_ROOT")" ]]; then
    mkdir -p "$INTERP_ROOT"/{activations,probes,vectors,hf-cache,logs,monitor}
else
    print_warn "/mnt/ai-data not mounted: storage bootstrap skipped"
fi

# The cache dir lives on tmpfs (read_only rootfs; see Dockerfile ENV block)
mkdir -p "${XDG_CACHE_HOME:-/tmp/cache}"

echo "=== Interpretability workbench ==="
echo
echo "Environment:"
echo "  Python: $(python --version 2>&1 | awk '{print $2}')"
echo "  Torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'import failed')"
echo "  CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'unknown')"
echo "  HF_HOME: ${HF_HOME:-unset}"
echo "  Working dir: $(pwd)"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)"
else
    print_warn "nvidia-smi not found: no GPU visible in this container"
fi
echo

print_run "exec: $*"
exec "$@"
