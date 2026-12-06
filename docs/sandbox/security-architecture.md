# Container sandboxing and security architecture

How the inference service is contained on this workstation: what the container is allowed
to touch, and why. The threat model is a local one — an untrusted model file or a compromised
dependency running on the same machine as your data — not a multi-tenant or internet-facing
deployment.

This documentation covers the specific Docker implementation deployed in this project. The
one inference image is built from `docker/vllm-gpu/Dockerfile.vllm-gpu`; the other
Dockerfiles under `docker/` cover the agent sandbox and its egress proxy, interp, the rust
harness, and training and export. `docker-compose.inference.yaml` defines one service,
`vllm-gpu`, which serves the teacher model and the judge.

For sandboxing the coding agents (OpenCode and Claude Code) rather than the inference service, see [agent-sandbox.md](agent-sandbox.md) — same containment philosophy, different workload profile (writable worktree, egress allowlist, no GPU, one scoped secret).

**Note**: This guide focuses on defensive security measures for AI model deployment. All recommendations prioritize system security and stability over performance optimization.

## Table of Contents

<!-- toc:start -->

1. [Overview](#overview)
2. [Why Sandboxing is Required](#why-sandboxing-is-required)
3. [Security Risks in Local AI Model Execution](#security-risks-in-local-ai-model-execution)
   1. [Model-Specific Vulnerabilities](#model-specific-vulnerabilities)
   2. [System Resource Exploitation](#system-resource-exploitation)
   3. [Data Exposure Risks](#data-exposure-risks)
   4. [Network Attack Vectors](#network-attack-vectors)
4. [Docker Container Isolation Implementation](#docker-container-isolation-implementation)
   1. [Process Isolation](#process-isolation)
   2. [File System Security](#file-system-security)
   3. [Network Segmentation](#network-segmentation)
   4. [Resource Constraints](#resource-constraints)
5. [HTTP Server Architecture](#http-server-architecture)
   1. [API Gateway Pattern](#api-gateway-pattern)
   2. [Authentication and Authorization](#authentication-and-authorization)
   3. [Request Validation](#request-validation)
   4. [Health Monitoring and DoS Protection](#health-monitoring-and-dos-protection)
6. [Container Security Configuration](#container-security-configuration)
   1. [Runtime Security](#runtime-security)
   2. [Image Security](#image-security)
   3. [Network Security](#network-security)
7. [Security Best Practices](#security-best-practices)
   1. [Principle of Least Privilege](#principle-of-least-privilege)
8. [Implementation Guidelines](#implementation-guidelines)
   1. [Local Deployment Architecture](#local-deployment-architecture)
9. [Reference Files](#reference-files)
   1. [Docker Configuration Files](#docker-configuration-files)
   2. [Security Features Implemented](#security-features-implemented)

<!-- toc:end -->

## Overview

AI model sandboxing provides security isolation for local AI workloads, protecting both the host system and sensitive data from potential threats in AI model execution. This architecture uses Docker containers as the primary sandboxing mechanism.

The implementation consists of:
- **vLLM GPU container** (`vllm-gpu`) serving the teacher model and the judge with vLLM 0.30.0 and CUDA 13.0.2 on the RTX 5090
- **Docker network** (`ai-network`), a bridge network on a fixed subnet

The model under study is served by the rust harness (`harness-serve`, port 8005), contained
by its own compose file and described in
[docker_rust_harness_overview.md](docker_rust_harness_overview.md).

The sandboxing approach addresses three security domains:
- **Computational Security**: An explicit GPU reservation and size-limited tmpfs mounts bound what the container consumes
- **Data Protection**: Read-only model mounts and isolated file systems protect sensitive data
- **Network Security**: Localhost-only port binding and custom bridge networking control access

## Why Sandboxing is Required

**Untrusted Code Execution**
AI models from third-party sources execute computational graphs that may contain malicious or unintended behaviors. Without isolation, these models can access system resources, file systems, and network interfaces beyond their intended scope.

**Resource Management**
Large AI models can consume substantial system resources (CPU, memory, GPU), potentially causing system instability or denial of service. Sandboxing provides resource limits and prevents resource exhaustion attacks.

**Model Integrity**
Containerized environments ensure consistent model execution environments, preventing environmental inconsistencies that could affect model behavior or introduce security vulnerabilities.

**Regulatory Compliance**
Many industries require strict data isolation and processing controls. Sandboxing provides auditable boundaries for data processing and model execution activities.

## Security Risks in Local AI Model Execution

### Model-Specific Vulnerabilities

**Adversarial Model Attacks**
- Poisoned models designed to execute malicious code during inference
- Models trained with backdoors that activate under specific input conditions
- Supply chain attacks through compromised model repositories

**Prompt Injection Vulnerabilities**
- Malicious prompts designed to bypass safety guardrails
- Information extraction attacks through carefully crafted inputs
- Model jailbreaking attempts to access restricted functionality

**Model Inversion Attacks**
- Attempts to extract training data from model parameters
- Membership inference attacks to determine if specific data was used in training
- Model stealing through query-based extraction

### System Resource Exploitation

**Memory Exhaustion**
- Large model parameters consuming excessive system memory
- Memory leak vulnerabilities in model inference engines
- Out-of-memory conditions causing system instability

**CPU and GPU Abuse**
- Infinite loops or computationally expensive operations
- Cryptocurrency mining through hijacked compute resources
- Distributed computing exploitation using local hardware

**Storage System Attacks**
- Excessive disk I/O operations causing system slowdown
- Temporary file proliferation leading to disk exhaustion
- Log file manipulation to hide malicious activities

### Data Exposure Risks

**Training Data Leakage**
- Unintended exposure of sensitive training data through model outputs
- Model memorization of personally identifiable information (PII)
- Cross-contamination between different model training datasets

**Local File System Access**
- Unauthorized access to sensitive files outside model directories
- Configuration file manipulation affecting system security
- Credential harvesting from unprotected configuration files

**Network Data Exfiltration**
- Unauthorized transmission of processed data to external servers
- Covert channels through model output patterns
- DNS tunneling for data exfiltration

### Network Attack Vectors

**Lateral Movement**
- Using model servers as pivot points for network reconnaissance
- Exploitation of shared network segments for additional system access
- Inter-container communication exploitation

**Command and Control**
- Models establishing persistent connections to external command servers
- Use of model inference endpoints as proxy servers
- Covert communication through model API responses

## Docker Container Isolation Implementation

### Process Isolation

**Namespace Separation**
Docker containers utilize Linux namespaces to provide process-level isolation, ensuring that containerized AI models cannot interact with host processes or other containers without explicit configuration.

**User Space Isolation**
`vllm-gpu` never runs as root. The Dockerfile creates `appuser` and ends with
`USER appuser`; the compose file overrides that with `user: "${UID:-1000}:${GID:-1000}"`, so
the server runs as the invoking host user. This limits the impact of a container breakout.

**Control Group (cgroup) Constraints**
The compose file sets no CPU or memory limit on `vllm-gpu`. Its bounds are the single GPU
reservation and the size of each tmpfs mount.

### File System Security

**Read-Only Root File Systems**
Implemented on `vllm-gpu`:
```yaml
read_only: true
```
Immutable container file systems prevent runtime modifications and reduce attack surface for persistent threats.

**Volume Mount Restrictions**
Selective file system mounting implemented:
- **Model storage**: `/mnt/ai-data/models/:/app/models:ro` (read-only access)
- **Profiling output**: `/mnt/ai-data/benchmarks/nsys:/app/nsys_output` (read-write, written only when `NSYS_PROFILE=true`)

**Temporary File System Controls**
Five size-limited tmpfs mounts hold every other write: `/tmp` (4GB) for CUDA temporary
files, and `/app/.cache`, `/app/cache`, `/app/.config`, and `/app/.triton` for the vLLM,
HuggingFace, and Triton caches. Only the two JIT caches (`/app/.cache`, `/app/.triton`) are
mounted `exec`.

### Network Segmentation

**Bridge Network Isolation**
Docker network `ai-network`, a bridge network on a fixed subnet with outbound access:
```yaml
networks:
  ai-network:
    driver: bridge
    internal: false
    ipam:
      config:
        - subnet: 172.20.0.0/16
```
The egress-controlled stack is `docker-compose.agents.yaml`, whose `agent-internal` network
is `internal: true` on 172.31.0.0/16.

**Port Mapping Controls**
Localhost-only port binding prevents external access:
- **vllm-gpu**: `127.0.0.1:8003:8003`

**Network Policy Enforcement**
Every client of `vllm-gpu` runs on the host and connects to `127.0.0.1:8003`; no other
container on `ai-network` calls it.

### Resource Constraints

**Memory Limits**
- **tmpfs limits**: Each tmpfs mount carries a size, 4GB for `/tmp` and 100MB to 2GB for the caches
- **No container memory limit**: The compose file sets none; the weights and KV cache live in VRAM

**GPU Access Controls**
Selective GPU access implemented:
```yaml
environment:
  - NVIDIA_VISIBLE_DEVICES=0
  - CUDA_VISIBLE_DEVICES=0
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu, compute, utility]
```
Ensures only the reserving container accesses the RTX 5090. Only one GPU consumer runs at a
time on this workstation, so `vllm-gpu` is stopped before training, interp captures, or
benchmarks.

## HTTP Server Architecture

### API Gateway Pattern

**Single Entry Point**
`vllm-gpu` exposes one OpenAI-compatible API on `127.0.0.1:8003`. No gateway or web
interface sits in front of it.

**Request Routing**
Host-side callers reach it through `common/serving.py`, whose registry entry names port
8003, health path `/health`, and model variable `VLLM_GPU_MODEL`:
- **Teacher generation**: `training/commands/generate_teacher.py`, default service `vllm-gpu`
- **Judge**: the steering scorecard, organism verification, and probe evaluation

### Authentication and Authorization

**Local Access Control**
- Localhost-only binding prevents external access
- No authentication required for local inference
- Docker network isolation between containers

### Request Validation

**Input Validation**
- Basic input validation for malformed requests
- Payload size limits to prevent memory exhaustion
- JSON schema validation for API compatibility

### Health Monitoring and DoS Protection

**Health Check Implementation**
`vllm-gpu` carries a healthcheck:
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8003/health"]
  interval: 30s
  timeout: 10s
  retries: 5
  start_period: 300s
```
- **Start period**: 300 seconds for loading the weights into VRAM
- **Automatic restart**: `unless-stopped` policy restarts a failed container

**Resource-Based Protection**
- **tmpfs limits**: Size-limited temporary storage prevents disk exhaustion
- **GPU reservation**: One device, reserved explicitly

**Container Restart Policies**
Automatic recovery from failures:
```yaml
restart: unless-stopped
```
Ensures service continuity while maintaining security boundaries.

## Container Security Configuration

### Runtime Security

**Security Profiles**
`vllm-gpu` applies:
```yaml
security_opt:
  - no-new-privileges:true
cap_drop:
  - ALL
```
Prevents privilege escalation and removes all Linux capabilities by default.

**Capability Dropping**
The container drops ALL capabilities and adds none back, implementing the principle of least privilege:
- Reduces attack surface for container breakout attempts
- Prevents access to privileged kernel functions

**Memory Lock Controls**
`vllm-gpu` requests neither `IPC_LOCK` nor a memlock ulimit: vLLM keeps the weights and the
paged KV cache in VRAM, as the compose file comment records.

### Image Security

**Base Image Hardening**
- Minimal base images reduce attack surface and eliminate unnecessary packages
- Pinned base image and package versions (`CUDA_VERSION`, `VLLM_VERSION`, `UV_VERSION` build arguments)
- Regular base image updates and security patches

### Network Security

**Network Isolation**
- Docker bridge network provides container isolation
- Localhost-only port binding for external interfaces

## Security Best Practices

### Principle of Least Privilege

**Minimal Container Permissions**
- The container runs with the minimum privileges and capabilities necessary for model execution
- All capabilities dropped by default (`cap_drop: ALL`)
- No new privileges allowed (`no-new-privileges:true`)

**Network Access Restrictions**
- Localhost-only port binding prevents external access to the service
- Custom bridge networking for controlled inter-service communication
- Outbound access is not restricted: the bridge network uses `internal: false` so
  the container can reach the internet (required for image and model pulls). Set
  `internal: true` only if outbound egress must be blocked.

**File System Access Controls**
- Read-only access to model files with write access only to designated temporary directories
- Read-only root filesystems (`read_only: true`)
- Selective volume mounting for necessary directories

## Implementation Guidelines

### Local Deployment Architecture

**GPU Service**
One GPU container serves the teacher and the judge:
- **vllm-gpu**: vLLM 0.30.0 official cu130 wheel on CUDA 13.0.2
- **Blackwell architecture**: The vLLM wheel ships prebuilt `sm_120` kernels

**Local Deployment Configuration**
Docker Compose configuration for local workstation:
```yaml
networks:
  ai-network:
    internal: false  # Allows Docker image pulling
```

**Container Build Process**
`docker/vllm-gpu/Dockerfile.vllm-gpu` installs the official vLLM wheel into a CUDA runtime
image, copies the pinned `uv` binary from a separate stage, and creates the non-root
`appuser`.

**Security for Local Use**
Docker Compose implements security layers:
```yaml
security_opt:
  - no-new-privileges:true
cap_drop:
  - ALL
read_only: true
```
Prevents privilege escalation on local system.

**Volume Configuration**
Read-only model mount:
```yaml
volumes:
  - /mnt/ai-data/models/:/app/models:ro
```
Every host path the service can reach is either read-only or under `/mnt/ai-data`; the
service writes nothing into the worktree. Container stdout is read with `make logs`, and the
structured observability records go to `/mnt/ai-data/logs`.

## Reference Files

### Docker Configuration Files

- **docker/vllm-gpu/Dockerfile.vllm-gpu**: vLLM 0.30.0 on CUDA 13.0.2 for the teacher and judge
- **docker-compose.inference.yaml**: The `vllm-gpu` service and `ai-network`, with security hardening

### Security Features Implemented

- **Process isolation**: Non-root user, capability dropping, privilege restrictions
- **Resource constraints**: GPU reservation, size-limited tmpfs mounts
- **Network security**: Localhost binding, custom bridge network
- **File system security**: Read-only root filesystem, read-only model mount
- **Health monitoring**: Container healthcheck, automatic restarts
