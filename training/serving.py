"""Training-side serving policy plus re-exports of the shared client.

The registry, health poll, model swap, and chat client live in
common/serving.py (shared with the interp steering scorecard); this module
re-exports them so training-side callers keep one import path.
"""

from __future__ import annotations

from common.hashing import sha256_file  # noqa: F401  (re-exported)
from common.serving import (  # noqa: F401  (re-exported)
    CONTAINER_MODELS,
    HARNESS_COMPOSE,
    HOST_MODELS,
    INFER_COMPOSE,
    REPO_ROOT,
    SERVICES,
    TRAIN_COMPOSE,
    ServiceSpec,
    ServingError,
    ServingTransientError,
    chat_completion,
    compose,
    model_paths,
    swap_model,
    wait_healthy,
)
