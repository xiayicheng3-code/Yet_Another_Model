"""Yet Another Model (YAM): Chunk-128 Recurrent Unified TPA-KV Transformer."""

import jax as _jax
try:
  getattr(_jax.core, "get_opaque_trace_state")
except AttributeError:
  import jax.extend.core as _jax_ext_core
  if hasattr(_jax_ext_core, "get_opaque_trace_state"):
    _jax.core.get_opaque_trace_state = _jax_ext_core.get_opaque_trace_state

from yam.checkpoint import (
    CheckpointCandidate,
    compute_effective_session_minutes,
    discover_checkpoints,
    resolve_resume_checkpoint,
    restore_checkpoint,
    restore_jax_compilation_cache,
    save_checkpoint,
    should_stop_for_session_limit,
)
from yam.config import TrainConfig, YAMConfig
from yam.data import (
    DEFAULT_DATA_MIX,
    MixedDataPipeline,
    PrefetchDataLoader,
    compute_stage2_start_step,
)
from yam.mamba3 import Mamba3Mixer, Mamba3State
from yam.model import YAMModel, count_parameters, estimate_hbm_bytes

__all__ = [
    "YAMConfig",
    "TrainConfig",
    "Mamba3Mixer",
    "Mamba3State",
    "YAMModel",
    "CheckpointCandidate",
    "compute_effective_session_minutes",
    "should_stop_for_session_limit",
    "discover_checkpoints",
    "resolve_resume_checkpoint",
    "save_checkpoint",
    "restore_checkpoint",
    "restore_jax_compilation_cache",
    "DEFAULT_DATA_MIX",
    "MixedDataPipeline",
    "PrefetchDataLoader",
    "compute_stage2_start_step",
    "count_parameters",
    "estimate_hbm_bytes",
]
