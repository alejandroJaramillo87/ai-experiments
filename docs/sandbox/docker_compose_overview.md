# Docker Compose Security Orchestration

Explanation of the inference stack implemented in `docker-compose.inference.yaml`: its one service, `vllm-gpu`, and the security sandboxing, resource reservation, and network configuration applied to it on the AMD Ryzen 9950X + RTX 5090 workstation.

> Note: This document explains the actual implementation in `docker-compose.inference.yaml`. The training, interpretability, rust harness, and agent sandbox stacks have their own compose files and their own pages in this directory.

## Table of Contents

<!-- toc:start -->

1. [Implementation Overview](#implementation-overview)
2. [Service Architecture](#service-architecture)
   1. [GPU Inference Service](#gpu-inference-service)
3. [Security Hardening](#security-hardening)
   1. [Capability Dropping](#capability-dropping)
   2. [Privilege Restrictions](#privilege-restrictions)
4. [Resource Management](#resource-management)
   1. [GPU Resource Reservation](#gpu-resource-reservation)
5. [Network Architecture](#network-architecture)
   1. [Network Isolation](#network-isolation)
   2. [Port Security](#port-security)
   3. [Clients](#clients)
6. [Volume Security](#volume-security)
   1. [Read-Only Model Mounts](#read-only-model-mounts)
   2. [Logs](#logs)
   3. [Temporary Storage](#temporary-storage)
7. [Container Runtime Security](#container-runtime-security)
   1. [Read-Only Root Filesystems](#read-only-root-filesystems)
   2. [User Namespacing](#user-namespacing)
   3. [Security Options](#security-options)
8. [Health Monitoring and Resilience](#health-monitoring-and-resilience)
   1. [Health Check Configuration](#health-check-configuration)
   2. [Restart Policies](#restart-policies)
9. [Environment Configuration](#environment-configuration)
   1. [GPU Configuration](#gpu-configuration)
   2. [Model Path Management](#model-path-management)
10. [Build Configuration](#build-configuration)
11. [Reference Implementation](#reference-implementation)

<!-- toc:end -->

## Implementation Overview

`docker-compose.inference.yaml` defines exactly one service, `vllm-gpu`, on one network, `ai-network`. The service serves two roles through the same OpenAI-compatible endpoint on port 8003: the teacher model that generates organism training corpora, and the judge that scores the steering scorecard, organism verification, and probe evaluation. The model under study is served by the rust harness (`harness-serve` in `docker-compose.rust-harness.yaml`, port 8005), not by this stack.

**Key Security Features:**
- **Filesystem immutability**: Read-only root filesystem prevents runtime tampering
- **Capability stripping**: All Linux capabilities dropped (`cap_drop: ALL`)
- **Privilege prevention**: `no-new-privileges:true` blocks escalation through SUID binaries
- **Localhost binding**: The API port binds to `127.0.0.1` only
- **Read-only models**: The model directory mounts with `:ro`

The file declares no compose profiles. Every `make` target that drives it passes `-f docker-compose.inference.yaml` (the `INFER_COMPOSE` variable in the root `Makefile`), and `make up` starts `vllm-gpu`.

## Service Architecture

### GPU Inference Service

**vllm-gpu Service Configuration**
```yaml
vllm-gpu:
  init: true  # Use tini as PID 1 for proper signal forwarding (required for nsys)
  user: "${UID:-1000}:${GID:-1000}"  # Match host user for volume write access (nsys)
  security_opt:
    - no-new-privileges:true
  cap_drop:
    - ALL
  build:
    context: .
    dockerfile: docker/vllm-gpu/Dockerfile.vllm-gpu
  restart: unless-stopped
  environment:
    - NVIDIA_VISIBLE_DEVICES=0
    - CUDA_VISIBLE_DEVICES=0
    - MODEL_PATH=${VLLM_GPU_MODEL}
    - NSYS_PROFILE=${NSYS_PROFILE:-false}
    - NSYS_OUTPUT=${NSYS_OUTPUT:-/app/nsys_output/profile}
  ports:
    - "127.0.0.1:8003:8003"
  read_only: true
  tmpfs:
    - /tmp:size=4G,mode=1777
    - /app/.cache:size=2G,mode=1777,exec
    - /app/cache:size=2G,mode=1777
    - /app/.config:size=100M,mode=1777
    - /app/.triton:size=2G,mode=1777,exec
  volumes:
    - /mnt/ai-data/models/:/app/models:ro
    - /mnt/ai-data/benchmarks/nsys:/app/nsys_output
  networks:
    - ai-network
```

**GPU Access Control:**
- **GPU reservation**: One RTX 5090 reserved through the NVIDIA device driver
- **Device visibility**: `NVIDIA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=0` restrict the container to GPU 0
- **Capability specification**: `gpu`, `compute`, `utility` for CUDA and `nvidia-smi`
- **Process manager**: tini (`init: true`) forwards signals, which Nsight Systems profiling requires
- **User mapping**: Host UID/GID so nsys output files on the host belong to the invoking user
- **Nsight profiling**: `NSYS_PROFILE` and `NSYS_OUTPUT` enable and direct GPU profiling

## Security Hardening

### Capability Dropping

```yaml
cap_drop:
  - ALL
```

**Security Impact:**
- **Prevents privilege escalation**: No access to privileged kernel operations
- **Reduces attack surface**: Removes capability-gated system calls
- **Container isolation**: Cannot modify host system configuration
- **Network restrictions**: No raw socket or network configuration access

`vllm-gpu` adds no capability back. The compose file comments record that vLLM keeps its weights and KV cache in VRAM, so the service needs neither `IPC_LOCK` nor a memlock ulimit.

### Privilege Restrictions

```yaml
security_opt:
  - no-new-privileges:true
```

**Protection Mechanisms:**
- **SUID/SGID prevention**: Binaries cannot elevate privileges
- **Capability inheritance blocking**: Child processes cannot gain capabilities
- **Defense-in-depth**: Additional layer beyond capability dropping

## Resource Management

### GPU Resource Reservation

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu, compute, utility]
```

The service sets no CPU or memory limit. **Only one GPU consumer runs at a time** on this workstation: stop `vllm-gpu` (`make down`) before a training run, an interp capture, or a benchmark. `scripts/interp/preflight.sh` refuses to start an interp job while `vllm-gpu` is running.

## Network Architecture

### Network Isolation

**Declared Network**
```yaml
networks:
  ai-network:
    driver: bridge
    internal: false
    ipam:
      config:
        - subnet: 172.20.0.0/16
```

**Network Properties:**
- **Bridge driver**: Layer 2 isolation from containers on other networks
- **Fixed subnet**: `172.20.0.0/16`
- **Not internal**: The container can reach the network for image pulls and model downloads
- **Contrast with the sibling stacks**: `docker-compose.agents.yaml` pins `172.31.0.0/16` and declares `agent-internal` `internal: true` for its egress-controlled network, and `docker-compose.training.yaml` marks `training-network` `internal: true`. The inference network is the permissive one

### Port Security

```yaml
ports:
  - "127.0.0.1:8003:8003"  # vllm-gpu
```

**Access Control:**
- **Localhost restriction**: The port binds to 127.0.0.1 only
- **No external exposure**: Remote hosts cannot reach the API

### Clients

Every client of `vllm-gpu` runs on the host and reaches it at `http://127.0.0.1:8003`. `common/serving.py` holds the registry entry (port 8003, health path `/health`, model variable `VLLM_GPU_MODEL`) and the OpenAI-compatible chat client that the teacher generation (`training/commands/generate_teacher.py`) and the judge callers use.

## Volume Security

### Read-Only Model Mounts

```yaml
volumes:
  - /mnt/ai-data/models/:/app/models:ro
```

**Security Properties:**
- **Read-only flag**: `:ro` prevents model tampering
- **Host protection**: The container cannot modify the host model directory
- **Path consistency**: `common/serving.py` translates between `/mnt/ai-data/models/` on the host and `/app/models/` in the container

### Logs

The service mounts no host log directory. Container stdout is read with `make logs` or `make logs-vllm` (the Docker json driver holds it), and the structured observability records the Python tiers write go to `/mnt/ai-data/logs`, identity-mounted by the training and interp stacks. Nothing in the inference stack writes into the worktree.

The one writable host mount is `/mnt/ai-data/benchmarks/nsys:/app/nsys_output`, used only when `NSYS_PROFILE=true`.

### Temporary Storage

```yaml
tmpfs:
  - /tmp:size=4G,mode=1777
  - /app/.cache:size=2G,mode=1777,exec
  - /app/cache:size=2G,mode=1777
  - /app/.config:size=100M,mode=1777
  - /app/.triton:size=2G,mode=1777,exec
```

| Mount | Size | Purpose |
|-------|------|---------|
| `/tmp` | 4GB | CUDA cache and temporary files |
| `/app/.cache` | 2GB, exec | vLLM model info cache and FlashInfer run-time kernel builds (a head size the shipped jit-cache lacks is compiled and loaded from here; KB-101) |
| `/app/cache` | 2GB | HuggingFace cache (`HF_HOME`) |
| `/app/.config` | 100MB | vLLM usage stats |
| `/app/.triton` | 2GB, exec | Triton JIT compilation cache |

**Temporary Storage Security:**
- **RAM-based**: No disk persistence of temporary files
- **Mode 1777**: Sticky bit prevents cross-user file deletion
- **Automatic cleanup**: Contents clear on container restart
- **Exec only where required**: The two JIT caches carry `exec`; the others stay `noexec`

## Container Runtime Security

### Read-Only Root Filesystems

```yaml
read_only: true
```

**Protection Benefits:**
- **Prevents persistence**: A compromised process cannot modify the container filesystem
- **Binary integrity**: Executables cannot be replaced
- **Write forcing**: Writes must use the tmpfs mounts or the nsys volume

### User Namespacing

`docker/vllm-gpu/Dockerfile.vllm-gpu` creates `appuser` and ends with `USER appuser`. The compose file overrides that user with `user: "${UID:-1000}:${GID:-1000}"`, so the server runs as the invoking host user's UID and GID, never as root.

### Security Options

```yaml
security_opt:
  - no-new-privileges:true
cap_drop:
  - ALL
read_only: true
```

## Health Monitoring and Resilience

### Health Check Configuration

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8003/health"]
  interval: 30s
  timeout: 10s
  retries: 5
  start_period: 300s  # vLLM needs time to load the model
```

**Health Check Parameters:**
- **Test command**: `curl -f` against `/health` on port 8003
- **Interval**: 30-second check frequency
- **Timeout**: 10-second response deadline
- **Retries**: Five attempts before unhealthy status
- **Start period**: 300 seconds for model load

Check it from the host with `make status` (compose state plus an in-container health probe) or `make health` (`curl http://localhost:8003/health`).

### Restart Policies

```yaml
restart: unless-stopped
```

**Restart Behavior:**
- **Automatic recovery**: The container restarts on failure
- **Manual override**: Honors `make down` and manual stop commands
- **System reboot**: The service resumes after a host restart unless it was stopped

## Environment Configuration

### GPU Configuration

```yaml
environment:
  - NVIDIA_VISIBLE_DEVICES=0
  - CUDA_VISIBLE_DEVICES=0
```

### Model Path Management

```yaml
environment:
  - MODEL_PATH=${VLLM_GPU_MODEL}
```

**Path Strategy:**
- **External configuration**: `.env` or the invoking shell sets `VLLM_GPU_MODEL`
- **Model swaps**: `common/serving.py` recreates the service with a different `VLLM_GPU_MODEL` when a caller asks for another teacher or judge model
- **Container path**: The value names a path under `/app/models/`

## Build Configuration

```yaml
build:
  context: .
  dockerfile: docker/vllm-gpu/Dockerfile.vllm-gpu
```

**Build Properties:**
- **Context root**: Repository root as build context
- **Dockerfile**: `docker/vllm-gpu/Dockerfile.vllm-gpu`, described in [docker_vllm_gpu_overview.md](docker_vllm_gpu_overview.md)
- **Non-root user**: `appuser`, created in the Dockerfile

## Reference Implementation

`docker-compose.inference.yaml` implements security through:

1. **Process isolation**: The service runs in its own container namespace
2. **GPU reservation**: One device, reserved explicitly
3. **Network configuration**: A named bridge network with a fixed subnet
4. **Filesystem security**: Read-only root with tmpfs and one profiling volume as the only writable paths
5. **Capability management**: All capabilities dropped, none added
6. **Health monitoring**: Container healthcheck plus `make status` and `make health`
7. **Access control**: Localhost-only binding for the API port
8. **Data protection**: Read-only model mount
