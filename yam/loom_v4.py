"""Loom-YAM v4: Sinkless Chunkwise-Recurrent Hybrid Transformer with Per-Layer Gated Value Embeddings,
Pure Post-Loop Global MQA, Scan-Compiled YOCO Coda (Zero Python Loops), and Native TPU Pallas Splash Attention.

Key v4 upgrades over Loom-YAM v3 (driven by Chunkwise_Recurrent_Transformer K=2 A/B, Kaggle `lse-sink-test`,
and TPU v5e-8 roofline profiling):
  1. Zero `attn_sink` anywhere (empirically validated by Kaggle `lse-sink-test`: peak single-head
     `doc_pos == 0` BOS mass is <1.0% across all 88 head-layers because Loom `w_gate * attn + o_bypass`
     already handles no-op suppression, and `sink_off` slightly improved loss on every band). Uses an
     exact `(doc_pos > 0)` zero-mask for strictly-causal (`s < t`) document starts.
  2. Per-layer gated Value Embeddings (`ve_tables [G, V, d_h]`): separate sparse 128-dim embedding table
     per physical Trunk block (`g0..g3`, shared between each block's local SWA `V_loc` and global MQA
     `V_glob`) plus dedicated tables for YOCO Coda groups (`g4, g5`). Mixed right before 4-tap `conv_v`
     via lightweight input-dependent per-head gates `2 * sigmoid(W_ve_gate(x_n))`, restoring crisp lexical
     payloads to `V` while keeping `K` purely semantic.
  3. Pure Post-Loop Global MQA tap schedule (`kv_write_after_exec_blocks = (12, 12, 12, 12, 12, 12)` at
     `K = 4`): eliminates the trunk scan tap buffer completely when all groups tap at trunk exit.
  4. Zero unrolled Python `for` loops in YOCO Coda (`LoomV4YOCOCoda`): Coda layers are stacked via
     `nn.vmap` and executed via `jax.lax.scan` (1 compiled XLA Coda graph instead of 4), and even the
     naive-SDPA fallback scans over chunks with `jax.lax.scan`.
  5. TPU-first defaults baked in: Pallas Splash Attention (`sinks=None`), no double-remat under Splash,
     BF16 `M` carry with FP32 Depth-Scaled Sandwich updates, per-branch smooth SwiGLU softcap (`8.0`),
     Mamba-3 `mamba3_chunk_size = 64` + 1-pass `cumsum` phase scan, and stabilized Muon WD (`0.05`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optax

from yam.attention import _NEG_INF, _masked_sdpa_with_lse
from yam.config import TrainConfig, YAMConfig
from yam.loom_v2 import LoomPortGenerator, loom_mread
from yam.loom_v3 import (
    ExternalEngramGateV3,
    LoomMShiftV3,
    LoomV3TrunkBoundary,
    Mamba3MixerV3,
    SwiGLUFFNCoreV3,
    _apply_attn_xsa,
    _depth_scaled_m_update,
    _depth_scaled_x_update,
    _m_frobenius_rms_norm,
    _make_v3_coda_splash_kernel,
    _make_v3_trunk_splash_kernel,
    causal_conv1d_short_doc,
    make_doc_ids_and_positions,
)
from yam.mamba3 import Mamba3Mixer, Mamba3State, make_zero_mamba3_state
from yam.model import chunked_linear_cross_entropy
from yam.nn_ops import (
    RMSNorm,
    apply_partial_rope,
    causal_conv1d_short,
    identity_conv_init,
    yarn_mscale,
)
from yam.optim import _muon_dim_numbers, make_wsd_schedule
from yam.train import _run_shard_map, make_zero1_sharding_for_tree


# =============================================================================
# Configuration
# =============================================================================
@dataclass(frozen=True)
class LoomYAMv4Config:
  """Configuration for Loom-YAM v4 (Sinkless, Per-Layer Gated Value Embeddings, Scan Coda)."""

  vocab_size: int = 16_384
  seq_len: int = 2048
  chunk_size: int = 256

  d_model: int = 512
  d_ff: int = 1792  # 14 x 128 (0% TPU v5e MXU padding)

  # Physical topology: 4 Trunk blocks (Mamba-3 + Loom-Attn) looped K=4 + 4 YOCO Coda layers
  n_trunk_blocks: int = 4
  trunk_block_schedule: tuple[int, ...] = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)
  n_coda_layers: int = 4

  # Pure Post-Loop 6-Group Global MQA (`3.00 KiB/tok` BF16 / `1.50 KiB/tok` FP8):
  #   - g0..g3 supply B0..B3; g4, g5 supply Coda (0,1) and (2,3).
  #   - Default `(12, 12, 12, 12, 12, 12)` taps every group from Trunk exit (0 internal tap buffer!).
  n_global_kv_groups: int = 6
  trunk_kv_group_of_block: tuple[int, ...] = (0, 1, 2, 3)
  kv_write_after_exec_blocks: tuple[int, ...] = (12, 12, 12, 12, 12, 12)
  kv_write_point: Literal["post_block", "pre_attn"] = "post_block"
  coda_kv_group_of_layer: tuple[int, ...] = (4, 4, 5, 5)

  # Per-layer gated Value Embeddings (`[G, vocab_size, head_dim]`, shared across V_loc & V_glob!)
  use_value_embeddings: bool = True

  # Loom dual-stream parameters (`d_k = 16` -> `4x d_model`)
  loom_d_k: int = 16
  loom_ctrl_rank: int = 128
  loom_dyn_gate_init_bias: float = -2.0
  loom_mshift_at_block_start: bool = True

  # Mamba-3 MIMO (`mamba3_chunk_size = 64` aligns CR=256 cleanly to TPU 128x128 MXU)
  mamba3_d_state: int = 64
  mamba3_expand: int = 2
  mamba3_headdim: int = 128
  mamba3_ngroups: int = 1
  mamba3_mimo_rank: int = 4
  mamba3_rope_fraction: float = 0.5
  mamba3_chunk_size: int = 64
  mamba3_outproj_norm: bool = True

  # Sinkless Attention: local SWA-256 GQA-2 + Global MQA-1 + One-Sided ReLU XSA+
  n_heads: int = 8
  n_kv_heads: int = 2
  n_global_kv_heads: int = 1
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10_000.0
  # Default long-context extrapolation: YaRN with mscale (`rope_yarn_factor <= 1.0` = exact standard RoPE)
  rope_yarn_factor: float = 1.0
  rope_yarn_original_max_pos: int = 2048
  rope_yarn_beta_fast: float = 32.0
  rope_yarn_beta_slow: float = 1.0
  rope_yarn_mscale: float = 1.0
  coda_rope: bool = True
  attn_xsa_mode: Literal["none", "xsa", "xsa_relu"] = "xsa_relu"
  kv_conv_kernel: int = 4
  kv_hop_gamma: float = 1.0

  # SwiGLU FFN -> M bridge with per-branch smooth softcap (`cap * tanh(z / cap)` on gate & up)
  ffn_m_writes: int = 4
  ffn_act_cap: float = 8.0

  # External Qwen4 Donor Interfaces (fires ONCE right after Prologue B0 -> Layer 2!)
  use_external_engram: bool = True
  external_engram_after_exec_block: int = 0
  external_engram_dim_23: int = 2048
  external_engram_dim_2: int = 1024
  external_engram_m_writes: int = 4
  external_engram_conv_kernel: int = 4
  donor_embed_dim: int = 0

  # Exact 4-point Document-Boundary Isolation
  eos_token_id: int | None = None

  # TPU / Runtime execution knobs (zero weight or checkpoint-signature changes!)
  attn_backend: Literal["auto", "splash", "naive"] = "auto"
  splash_block_size: int = 128
  splash_interpret: bool = False
  remat_trunk_blocks: Literal["auto", "always", "never", "selective"] = "auto"
  use_custom_vjp_scan: Literal["auto", "always", "never"] = "auto"
  remat_mamba3_subchunks: bool = False
  use_mamba3_pallas: bool = False
  m_stream_dtype: Literal["auto", "float32", "bfloat16"] = "auto"

  tie_embeddings: bool = False
  rms_norm_eps: float = 1e-6
  dtype_str: Literal["bfloat16", "float16", "float32"] = "bfloat16"

  def __post_init__(self) -> None:
    if self.seq_len % self.chunk_size != 0:
      raise ValueError(f"seq_len ({self.seq_len}) must be divisible by chunk_size ({self.chunk_size})")
    if self.n_heads % self.n_kv_heads != 0:
      raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
    if self.n_heads % self.n_global_kv_heads != 0:
      raise ValueError(
          f"n_heads ({self.n_heads}) must be divisible by n_global_kv_heads ({self.n_global_kv_heads})"
      )
    if self.mamba3_headdim != self.head_dim:
      raise ValueError(f"mamba3_headdim ({self.mamba3_headdim}) must equal head_dim ({self.head_dim})")
    if self.attn_xsa_mode not in ("none", "xsa", "xsa_relu"):
      raise ValueError(f"Unknown attn_xsa_mode={self.attn_xsa_mode!r}")
    if self.attn_backend not in ("auto", "splash", "naive"):
      raise ValueError(f"Unknown attn_backend={self.attn_backend!r}")
    if self.remat_trunk_blocks not in ("auto", "always", "never", "selective"):
      raise ValueError(f"Unknown remat_trunk_blocks={self.remat_trunk_blocks!r}")
    if self.use_custom_vjp_scan not in ("auto", "always", "never"):
      raise ValueError(f"Unknown use_custom_vjp_scan={self.use_custom_vjp_scan!r}")
    if self.m_stream_dtype not in ("auto", "float32", "bfloat16"):
      raise ValueError(f"Unknown m_stream_dtype={self.m_stream_dtype!r}")
    if self.kv_write_point not in ("post_block", "pre_attn"):
      raise ValueError(f"Unknown kv_write_point={self.kv_write_point!r}")
    if self.splash_block_size <= 0 or (self.splash_block_size % 128 != 0):
      raise ValueError(f"splash_block_size ({self.splash_block_size}) must be a positive multiple of 128")
    if not self.trunk_block_schedule:
      raise ValueError("trunk_block_schedule must be non-empty")
    for b in self.trunk_block_schedule:
      if not (0 <= b < self.n_trunk_blocks):
        raise ValueError(f"trunk_block_schedule block {b} out of [0, {self.n_trunk_blocks})")
    if set(self.trunk_block_schedule) != set(range(self.n_trunk_blocks)):
      raise ValueError("trunk_block_schedule must visit every trunk block 0..n_trunk_blocks-1")
    if len(self.trunk_kv_group_of_block) != self.n_trunk_blocks:
      raise ValueError("trunk_kv_group_of_block length must equal n_trunk_blocks")
    if len(self.kv_write_after_exec_blocks) != self.n_global_kv_groups:
      raise ValueError("kv_write_after_exec_blocks length must equal n_global_kv_groups")
    if len(self.coda_kv_group_of_layer) != self.n_coda_layers:
      raise ValueError("coda_kv_group_of_layer length must equal n_coda_layers")
    n_eb = len(self.trunk_block_schedule)
    for g, eb in enumerate(self.kv_write_after_exec_blocks):
      if not (0 <= eb < n_eb):
        raise ValueError(f"kv_write_after_exec_blocks[{g}]={eb} out of [0, {n_eb})")
    for b, g in enumerate(self.trunk_kv_group_of_block):
      if not (0 <= g < self.n_global_kv_groups):
        raise ValueError(f"trunk_kv_group_of_block[{b}]={g} out of [0, {self.n_global_kv_groups})")
    for i, g in enumerate(self.coda_kv_group_of_layer):
      if not (0 <= g < self.n_global_kv_groups):
        raise ValueError(f"coda_kv_group_of_layer[{i}]={g} out of [0, {self.n_global_kv_groups})")
    if (not self.coda_rope) and not set(self.coda_kv_group_of_layer).isdisjoint(set(self.trunk_kv_group_of_block)):
      raise ValueError("coda_rope=False requires coda_kv_group_of_layer not to overlap with trunk_kv_group_of_block")
    if self.use_external_engram and not (0 <= self.external_engram_after_exec_block < n_eb):
      raise ValueError(f"external_engram_after_exec_block={self.external_engram_after_exec_block} out of [0, {n_eb})")

  @property
  def attn_softmax_scale(self) -> float:
    ms = yarn_mscale(self.rope_yarn_factor, self.rope_yarn_mscale)
    return (ms * ms) * (self.head_dim ** -0.5)

  @property
  def dtype(self) -> jnp.dtype:
    if self.dtype_str == "bfloat16":
      return jnp.bfloat16
    if self.dtype_str == "float16":
      return jnp.float16
    return jnp.float32

  @property
  def m_dtype(self) -> jnp.dtype:
    if self.m_stream_dtype == "float32":
      return jnp.float32
    if self.m_stream_dtype == "bfloat16":
      return jnp.bfloat16
    return self.dtype

  def use_splash_for(self, q_len: int, kv_len: int) -> bool:
    if self.attn_backend == "naive":
      return False
    if self.attn_backend == "auto" and jax.default_backend() != "tpu":
      return False
    bs = self.splash_block_size
    if self.head_dim % 128 != 0:
      return False
    if q_len < bs or kv_len < bs or (q_len % bs != 0) or (kv_len % bs != 0):
      return False
    return True

  @property
  def trunk_uses_splash(self) -> bool:
    m = self.n_chunks
    kv_len = self.chunk_size if m == 1 else (m + 1) * self.chunk_size
    if self.n_kv_heads % self.n_global_kv_heads != 0:
      return False
    return self.use_splash_for(self.chunk_size, kv_len)

  @property
  def coda_uses_splash(self) -> bool:
    return self.use_splash_for(self.seq_len, self.seq_len)

  @property
  def should_remat_trunk_blocks(self) -> bool:
    if self.remat_trunk_blocks in ("always", "selective"):
      return True
    if self.remat_trunk_blocks == "never":
      return False
    return not self.trunk_uses_splash

  @property
  def should_use_custom_vjp_scan(self) -> bool:
    """Avoid double-remat: disable outer chunk custom_vjp when inner trunk blocks are already rematted."""
    if self.use_custom_vjp_scan == "always":
      return True
    if self.use_custom_vjp_scan == "never":
      return False
    return not self.should_remat_trunk_blocks

  def wrap_trunk_remat(self, fn):
    """Wrap a trunk-block scan body according to `remat_trunk_blocks`."""
    if self.remat_trunk_blocks == "selective":
      return jax.checkpoint(
          fn,
          policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
          prevent_cse=False,
      )
    if self.should_remat_trunk_blocks:
      return jax.checkpoint(fn, prevent_cse=False)
    return fn

  @property
  def n_chunks(self) -> int:
    return self.seq_len // self.chunk_size

  @property
  def kv_groups(self) -> int:
    return self.n_heads // self.n_kv_heads

  @property
  def global_kv_groups(self) -> int:
    return self.n_heads // self.n_global_kv_heads

  @property
  def n_exec_trunk_blocks(self) -> int:
    return len(self.trunk_block_schedule)

  @property
  def n_exec_trunk_layers(self) -> int:
    return 2 * self.n_exec_trunk_blocks

  @property
  def n_physical_layers(self) -> int:
    return 2 * self.n_trunk_blocks + self.n_coda_layers

  @property
  def n_exec_layers(self) -> int:
    return self.n_exec_trunk_layers + self.n_coda_layers

  @property
  def mamba3_d_inner(self) -> int:
    return int(self.mamba3_expand * self.d_model)

  @property
  def mamba3_nheads(self) -> int:
    return self.mamba3_d_inner // self.mamba3_headdim

  @property
  def global_kv_bytes_per_token_bf16(self) -> int:
    return self.n_global_kv_groups * self.n_global_kv_heads * self.head_dim * 2 * 2

  def to_mamba_yam_cfg(self) -> YAMConfig:
    return YAMConfig(
        vocab_size=self.vocab_size,
        seq_len=self.seq_len,
        chunk_size=self.chunk_size,
        d_model=self.d_model,
        n_layers=2,
        n_blocks=1,
        drop_last_block_from_kv=False,
        use_mamba3_first_layer=True,
        mamba3_d_state=self.mamba3_d_state,
        mamba3_expand=self.mamba3_expand,
        mamba3_headdim=self.mamba3_headdim,
        mamba3_ngroups=self.mamba3_ngroups,
        mamba3_mimo_rank=self.mamba3_mimo_rank,
        mamba3_rope_fraction=self.mamba3_rope_fraction,
        mamba3_chunk_size=self.mamba3_chunk_size,
        mamba3_outproj_norm=self.mamba3_outproj_norm,
        remat_mamba3_subchunks=self.remat_mamba3_subchunks,
        use_mamba3_pallas=self.use_mamba3_pallas,
        n_heads=self.n_heads,
        n_kv_heads=self.n_kv_heads,
        head_dim=self.head_dim,
        d_ff=self.d_ff,
        dtype_str=self.dtype_str,
    )

  @classmethod
  def tiny_test(cls, **overrides) -> "LoomYAMv4Config":
    defaults = dict(
        vocab_size=256,
        seq_len=32,
        chunk_size=8,
        d_model=64,
        d_ff=128,
        n_trunk_blocks=4,
        trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3),
        n_coda_layers=4,
        n_global_kv_groups=6,
        trunk_kv_group_of_block=(0, 1, 2, 3),
        kv_write_after_exec_blocks=(12, 12, 12, 12, 12, 12),
        coda_kv_group_of_layer=(4, 4, 5, 5),
        use_value_embeddings=True,
        loom_d_k=8,
        loom_ctrl_rank=32,
        mamba3_d_state=16,
        mamba3_expand=2,
        mamba3_headdim=16,
        mamba3_mimo_rank=2,
        mamba3_chunk_size=4,
        n_heads=4,
        n_kv_heads=2,
        n_global_kv_heads=1,
        head_dim=16,
        ffn_m_writes=2,
        ffn_act_cap=8.0,
        use_external_engram=True,
        external_engram_after_exec_block=0,
        external_engram_dim_23=64,
        external_engram_dim_2=32,
        external_engram_m_writes=2,
        tie_embeddings=True,
        dtype_str="float32",
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def small_100m(cls, **overrides) -> "LoomYAMv4Config":
    """Kaggle TPU v5e-8 v4 preset (~91M dense + 12.6M sparse Value Embeddings = ~103.5M total, K=4, Sinkless)."""
    defaults = dict(
        vocab_size=16_384,
        seq_len=2048,
        chunk_size=256,
        d_model=512,
        d_ff=1792,
        n_trunk_blocks=4,
        trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3),
        n_coda_layers=4,
        n_global_kv_groups=6,
        trunk_kv_group_of_block=(0, 1, 2, 3),
        kv_write_after_exec_blocks=(12, 12, 12, 12, 12, 12),
        coda_kv_group_of_layer=(4, 4, 5, 5),
        use_value_embeddings=True,
        loom_d_k=16,
        loom_ctrl_rank=128,
        mamba3_d_state=64,
        mamba3_expand=2,
        mamba3_headdim=128,
        mamba3_mimo_rank=4,
        mamba3_chunk_size=64,
        n_heads=8,
        n_kv_heads=2,
        n_global_kv_heads=1,
        head_dim=128,
        ffn_m_writes=4,
        ffn_act_cap=8.0,
        use_external_engram=True,
        external_engram_after_exec_block=0,
        external_engram_dim_23=2048,
        external_engram_dim_2=1024,
        external_engram_m_writes=4,
        donor_embed_dim=2048,
        tie_embeddings=False,
        dtype_str="bfloat16",
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def ablation_8k_k3(cls, **overrides) -> "LoomYAMv4Config":
    """Compact Colab ablation preset (~59.7M total w/ Donor+Engram, 8K vocab, 2-block K=3 loop, 3-layer shared-KV Coda)."""
    defaults = dict(
        vocab_size=8_192,
        seq_len=2048,
        chunk_size=256,
        d_model=512,
        d_ff=1280,
        n_trunk_blocks=3,
        trunk_block_schedule=(0, 1, 2, 1, 2, 1, 2),
        n_coda_layers=3,
        n_global_kv_groups=4,
        trunk_kv_group_of_block=(0, 1, 2),
        kv_write_after_exec_blocks=(6, 6, 6, 6),
        kv_write_point="post_block",
        coda_kv_group_of_layer=(3, 3, 3),
        use_value_embeddings=True,
        loom_d_k=16,
        loom_ctrl_rank=128,
        mamba3_d_state=64,
        mamba3_expand=2,
        mamba3_headdim=128,
        mamba3_mimo_rank=4,
        mamba3_chunk_size=64,
        n_heads=8,
        n_kv_heads=2,
        n_global_kv_heads=1,
        head_dim=128,
        ffn_m_writes=4,
        ffn_act_cap=8.0,
        use_external_engram=True,
        external_engram_after_exec_block=0,
        external_engram_dim_23=2048,
        external_engram_dim_2=1024,
        external_engram_m_writes=4,
        donor_embed_dim=2048,
        tie_embeddings=False,
        remat_trunk_blocks="always",
        use_custom_vjp_scan="auto",
        splash_block_size=256,
        m_stream_dtype="auto",
        dtype_str="bfloat16",
    )
    defaults.update(overrides)
    return cls(**defaults)


def loom_v4_arch_signature(model_cfg: LoomYAMv4Config) -> dict[str, Any]:
  """Shape-defining architecture fingerprint for safe Loom-YAM v4 Orbax checkpointing."""
  return {
      "arch": "loom_yam_v4",
      "vocab_size": int(model_cfg.vocab_size),
      "d_model": int(model_cfg.d_model),
      "d_ff": int(model_cfg.d_ff),
      "n_trunk_blocks": int(model_cfg.n_trunk_blocks),
      "trunk_block_schedule": [int(x) for x in model_cfg.trunk_block_schedule],
      "n_coda_layers": int(model_cfg.n_coda_layers),
      "n_global_kv_groups": int(model_cfg.n_global_kv_groups),
      "trunk_kv_group_of_block": [int(x) for x in model_cfg.trunk_kv_group_of_block],
      "kv_write_after_exec_blocks": [int(x) for x in model_cfg.kv_write_after_exec_blocks],
      "kv_write_point": str(model_cfg.kv_write_point),
      "coda_kv_group_of_layer": [int(x) for x in model_cfg.coda_kv_group_of_layer],
      "use_value_embeddings": bool(model_cfg.use_value_embeddings),
      "loom_d_k": int(model_cfg.loom_d_k),
      "loom_ctrl_rank": int(model_cfg.loom_ctrl_rank),
      "loom_mshift_at_block_start": bool(model_cfg.loom_mshift_at_block_start),
      "mamba3_d_state": int(model_cfg.mamba3_d_state),
      "mamba3_expand": int(model_cfg.mamba3_expand),
      "mamba3_headdim": int(model_cfg.mamba3_headdim),
      "mamba3_ngroups": int(model_cfg.mamba3_ngroups),
      "mamba3_mimo_rank": int(model_cfg.mamba3_mimo_rank),
      "mamba3_num_rope_angles": model_cfg.to_mamba_yam_cfg().mamba3_num_rope_angles,
      "mamba3_outproj_norm": bool(model_cfg.mamba3_outproj_norm),
      "n_heads": int(model_cfg.n_heads),
      "n_kv_heads": int(model_cfg.n_kv_heads),
      "n_global_kv_heads": int(model_cfg.n_global_kv_heads),
      "head_dim": int(model_cfg.head_dim),
      "coda_rope": bool(model_cfg.coda_rope),
      "attn_xsa_mode": str(model_cfg.attn_xsa_mode),
      "kv_conv_kernel": int(model_cfg.kv_conv_kernel),
      "ffn_m_writes": int(model_cfg.ffn_m_writes),
      "ffn_act_cap": float(model_cfg.ffn_act_cap),
      "use_external_engram": bool(model_cfg.use_external_engram),
      "external_engram_after_exec_block": int(model_cfg.external_engram_after_exec_block),
      "external_engram_dim_23": int(model_cfg.external_engram_dim_23),
      "external_engram_dim_2": int(model_cfg.external_engram_dim_2),
      "external_engram_m_writes": int(model_cfg.external_engram_m_writes),
      "external_engram_conv_kernel": int(model_cfg.external_engram_conv_kernel),
      "donor_embed_dim": int(model_cfg.donor_embed_dim),
      "tie_embeddings": bool(model_cfg.tie_embeddings),
  }


# =============================================================================
# Sinkless Strictly-Causal Joint-Softmax Attention (Pallas Splash + Naive Fallback)
# =============================================================================
def _sinkless_joint_chunk_attn_v4(
    q: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    k_loc_curr: jax.Array,
    v_loc_curr: jax.Array,
    k_glob_buf: jax.Array,
    v_glob_buf: jax.Array,
    doc_ids_c: jax.Array,
    doc_pos_c: jax.Array,
    prev_loc_doc: jax.Array,
    doc_glob_buf: jax.Array,
    chunk_idx: jax.Array,
    cfg: LoomYAMv4Config,
) -> jax.Array:
  """Sinkless strictly-causal (`s < t`, same doc) Joint-Softmax (Local SWA GQA + Global MQA/GQA).

  Uses `(doc_pos_c > 0)` to guarantee exact `0.0` output and `0.0` cross-doc gradient on document
  starts (where strictly-causal `s < t` has zero valid keys) without any learned `attn_sink`.
  """
  bsz, n_heads, w, head_dim = q.shape
  n_loc_kv = cfg.n_kv_heads
  g_loc = cfg.kv_groups
  n_glob_kv = cfg.n_global_kv_heads
  g_glob = cfg.global_kv_groups
  scale = cfg.attn_softmax_scale
  t_glob = k_glob_buf.shape[2]
  m_chunks = t_glob // w
  kv_len = w if m_chunks == 1 else (m_chunks + 1) * w

  if cfg.use_splash_for(w, kv_len) and (n_loc_kv % n_glob_kv == 0):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

    if n_glob_kv != n_loc_kv:
      rep = n_loc_kv // n_glob_kv
      kg_exp = jnp.repeat(k_glob_buf, rep, axis=1)
      vg_exp = jnp.repeat(v_glob_buf, rep, axis=1)
    else:
      kg_exp = k_glob_buf
      vg_exp = v_glob_buf

    k_parts: list[jax.Array] = []
    v_parts: list[jax.Array] = []
    seg_parts: list[jax.Array] = []
    if m_chunks >= 2:
      n_slot0 = (m_chunks - 2) * w
      if n_slot0 > 0:
        k_parts.append(kg_exp[:, :, :n_slot0, :])
        v_parts.append(vg_exp[:, :, :n_slot0, :])
        valid0 = (jnp.arange(n_slot0, dtype=jnp.int32) < (chunk_idx - 1) * w)[None, :]
        seg_parts.append(jnp.where(valid0, doc_glob_buf[:, :n_slot0], -2))
      prev_start = jnp.maximum(chunk_idx - 1, 0) * w
      k_s1 = jax.lax.dynamic_slice(kg_exp, (0, 0, prev_start, 0), (bsz, n_loc_kv, w, head_dim))
      v_s1 = jax.lax.dynamic_slice(vg_exp, (0, 0, prev_start, 0), (bsz, n_loc_kv, w, head_dim))
      d_s1 = jax.lax.dynamic_slice(doc_glob_buf, (0, prev_start), (bsz, w))
      k_parts.extend([k_s1, k_loc_prev])
      v_parts.extend([v_s1, v_loc_prev])
      seg_parts.append(jnp.where(chunk_idx >= 1, d_s1, -2))
      seg_parts.append(prev_loc_doc)
    k_parts.append(k_loc_curr)
    v_parts.append(v_loc_curr)
    seg_parts.append(doc_ids_c)

    k_all = jnp.concatenate(k_parts, axis=2)
    v_all = jnp.concatenate(v_parts, axis=2)
    kv_seg = jnp.concatenate(seg_parts, axis=1)

    kern = _make_v3_trunk_splash_kernel(
        n_heads, w, m_chunks, cfg.splash_block_size, cfg.splash_interpret
    )
    q_scaled = (q * scale).astype(q.dtype)

    def _run_one(qi, ki, vi, qs, kvs):
      seg = splash_attention_kernel.SegmentIds(q=qs, kv=kvs)
      return kern(qi, ki, vi, segment_ids=seg, sinks=None)

    out = jax.vmap(_run_one)(q_scaled, k_all, v_all, doc_ids_c, kv_seg)
    has_any = (doc_pos_c > 0)[:, None, :, None]
    out = jnp.where(has_any, out, jnp.zeros_like(out))
    return out.astype(q.dtype)

  # Fallback: exact FP32 reference SDPA (sinkless)
  q_loc = q.reshape(bsz, n_loc_kv, g_loc, w, head_dim)
  k_loc = jnp.concatenate([k_loc_prev, k_loc_curr], axis=2)
  v_loc = jnp.concatenate([v_loc_prev, v_loc_curr], axis=2)
  loc_doc = jnp.concatenate([prev_loc_doc, doc_ids_c], axis=1)

  q_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)[:, None]
  loc_pos = (chunk_idx - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]
  loc_causal = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))
  loc_same_doc = doc_ids_c[:, :, None] == loc_doc[:, None, :]
  loc_mask = loc_causal[None, :, :] & loc_same_doc
  has_loc = jnp.any(loc_mask, axis=-1)[:, None, :]

  out_loc_g, lse_loc_g = _masked_sdpa_with_lse(
      q_loc, k_loc, v_loc, loc_mask[:, None, None, :, :], scale
  )
  out_loc = out_loc_g.reshape(bsz, n_heads, w, head_dim)
  lse_loc = lse_loc_g.reshape(bsz, n_heads, w)

  q_glob = q.reshape(bsz, n_glob_kv, g_glob, w, head_dim)
  glob_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]
  glob_causal = glob_pos <= (q_pos - w)
  glob_same_doc = doc_ids_c[:, :, None] == doc_glob_buf[:, None, :]
  glob_mask = glob_causal[None, :, :] & glob_same_doc
  has_glob = jnp.any(glob_mask, axis=-1)[:, None, :]

  out_glob_g, lse_glob_g = _masked_sdpa_with_lse(
      q_glob, k_glob_buf, v_glob_buf, glob_mask[:, None, None, :, :], scale
  )
  out_glob = out_glob_g.reshape(bsz, n_heads, w, head_dim)
  lse_glob = lse_glob_g.reshape(bsz, n_heads, w)

  lse_loc_eff = jnp.where(has_loc, lse_loc, _NEG_INF)
  lse_glob_eff = jnp.where(has_glob, lse_glob, _NEG_INF)
  m_max = jnp.maximum(lse_loc_eff, lse_glob_eff)
  w_loc = jnp.where(has_loc, jnp.exp(lse_loc_eff - m_max), 0.0)
  w_glob = jnp.where(has_glob, jnp.exp(lse_glob_eff - m_max), 0.0)
  denom = jnp.maximum(w_loc + w_glob, 1e-30)
  out = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]
  has_any = has_loc | has_glob
  out = jnp.where(has_any[..., None], out, 0.0)
  return out.astype(q.dtype)


# =============================================================================
# Per-Execution Routing/Norm Bundle & Heavy Trunk Block Core (Sinkless + VE)
# =============================================================================
class ExecBlockControlV4(nn.Module):
  """Per-execution lightweight routing, Depth-Scaled Sandwich post-norms, and per-pass `V_loc` VE gate."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps
    self.mshift = LoomMShiftV3(d_k=cfg.loom_d_k, dtype=dtype)
    self.mamba_ports = LoomPortGenerator(
        n_ports=cfg.mamba3_nheads, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    self.mamba_ffn_ports = LoomPortGenerator(
        n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    n_attn_ports = 3 * cfg.n_heads + 2 * cfg.n_kv_heads
    self.attn_ports = LoomPortGenerator(
        n_ports=n_attn_ports, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    self.attn_ffn_ports = LoomPortGenerator(
        n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    if cfg.use_value_embeddings:
      # Per-pass input-dependent gate `2 * sigmoid(w_ve_gate_loc(x_n1))` (zero-init -> 1.0 at peak slope!)
      self.w_ve_gate_loc = nn.Dense(
          cfg.n_kv_heads, use_bias=False, kernel_init=nn.initializers.zeros,
          dtype=dtype, param_dtype=jnp.float32,
      )
    self.post_mamba_x = self.param("post_mamba_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.post_mamba_m = self.param("post_mamba_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)
    self.post_mffn_x = self.param("post_mffn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.post_mffn_m = self.param("post_mffn_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)
    self.post_attn_x = self.param("post_attn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.post_attn_m = self.param("post_attn_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)
    self.post_affn_x = self.param("post_affn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.post_affn_m = self.param("post_affn_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)

  def init_ctrl_params(self, x_dummy: jax.Array, m_dummy: jax.Array) -> jax.Array:
    m_s, _ = self.mshift(m_dummy, x_dummy)
    p0 = self.mamba_ports(x_dummy)
    p1 = self.mamba_ffn_ports(x_dummy)
    p2 = self.attn_ports(x_dummy)
    p3 = self.attn_ffn_ports(x_dummy)
    ve_g = jnp.sum(self.w_ve_gate_loc(x_dummy)) if self.cfg.use_value_embeddings else 0.0
    return (
        jnp.sum(m_s) + jnp.sum(p0) + jnp.sum(p1) + jnp.sum(p2) + jnp.sum(p3) + ve_g
        + jnp.sum(self.post_mamba_x + self.post_mffn_x + self.post_attn_x + self.post_affn_x)
        + jnp.sum(self.post_mamba_m + self.post_mffn_m + self.post_attn_m + self.post_affn_m)
    )


class TrunkBlockCoreV4(nn.Module):
  """Weight-tied 2-layer Trunk Block core (Mamba-3 + Sinkless Loom-Attn + head-adapted `V_loc` VE)."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps

    self.mamba_norm = RMSNorm(eps=eps)
    self.mamba = Mamba3Mixer(cfg.to_mamba_yam_cfg())
    self.m_head_proj = nn.Dense(
        cfg.mamba3_nheads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32
    )
    self.mamba_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)

    self.attn_norm = RMSNorm(eps=eps)
    self.w_q_ctrl = nn.Dense(cfg.n_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_k_ctrl = nn.Dense(cfg.n_kv_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    if cfg.use_value_embeddings:
      # Maps shared 128-dim per-block Value Embedding -> H_kv local value heads (`128 -> 256` = 32K params)
      self.w_ve_loc = nn.Dense(
          cfg.n_kv_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32
      )
    self.w_gate = nn.Dense(cfg.n_heads, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.q_norm = RMSNorm(eps=eps)
    self.k_loc_norm = RMSNorm(eps=eps)
    self.q_m_scale_logit = self.param("q_m_scale_logit", nn.initializers.zeros, (cfg.n_heads, cfg.head_dim), jnp.float32)
    self.k_m_scale_logit = self.param("k_m_scale_logit", nn.initializers.zeros, (cfg.n_kv_heads, cfg.head_dim), jnp.float32)
    self.conv_k_loc = self.param(
        "conv_k_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.conv_v_loc = self.param(
        "conv_v_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.attn_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)

  def init_core_params(self, x_dummy: jax.Array, m_dummy: jax.Array, ve_dummy: jax.Array) -> jax.Array:
    bsz, t_len, _ = x_dummy.shape
    hq, hkv, dh = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim
    x_n0 = self.mamba_norm(x_dummy)
    y_m = self.mamba.init_mixer_params(x_n0)
    mh = self.m_head_proj(y_m)
    dx0, mv0 = self.mamba_ffn(x_dummy.astype(jnp.float32))

    x_n1 = self.attn_norm(x_dummy)
    q = self.q_norm(self.w_q_ctrl(x_n1).reshape(bsz, t_len, hq, dh) * (2.0 * jax.nn.sigmoid(self.q_m_scale_logit)).astype(x_dummy.dtype))
    k = self.w_k_ctrl(x_n1).reshape(bsz, t_len, hkv, dh) * (2.0 * jax.nn.sigmoid(self.k_m_scale_logit)).astype(x_dummy.dtype)
    v_init = self.w_ve_loc(ve_dummy).reshape(bsz, t_len, hkv, dh) if self.cfg.use_value_embeddings else jnp.zeros_like(k)
    k, _ = causal_conv1d_short(k, self.conv_k_loc, None)
    v, _ = causal_conv1d_short(v_init, self.conv_v_loc, None)
    k = self.k_loc_norm(k)
    g = self.w_gate(x_n1)
    o = self.w_o(q.reshape(bsz, t_len, hq * dh))
    dx1, mv1 = self.attn_ffn(x_dummy.astype(jnp.float32))
    return (
        jnp.sum(mh) + jnp.sum(dx0) + jnp.sum(mv0) + jnp.sum(k + v) + jnp.sum(g)
        + jnp.sum(o) + jnp.sum(dx1) + jnp.sum(mv1) + jnp.sum(m_dummy)
    )


def _apply_trunk_block_v4(
    core_params: Any,
    ctrl_params: Any,
    x_f32: jax.Array,
    m_stream: jax.Array,
    ve_b: jax.Array | None,
    doc_ids_c: jax.Array,
    doc_pos_c: jax.Array,
    prev_doc_id: jax.Array,
    prev_conv_doc_ids: jax.Array,
    prev_loc_doc: jax.Array,
    chunk_idx: jax.Array,
    write_idx_start: jax.Array,
    prev_mamba: Mamba3State,
    prev_m_last: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    conv_k_prev: jax.Array,
    conv_v_prev: jax.Array,
    k_glob_g: jax.Array,
    v_glob_g: jax.Array,
    doc_glob_buf: jax.Array,
    cfg: LoomYAMv4Config,
):
  """Run ONE 2-layer Trunk Block execution (tied `core_params` + per-exec `ctrl_params`)."""
  dtype = cfg.dtype
  eps = cfg.rms_norm_eps
  bsz, w, _ = x_f32.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

  mshift_mod = LoomMShiftV3(d_k=cfg.loom_d_k, dtype=dtype, parent=None)
  mamba_ports_mod = LoomPortGenerator(
      n_ports=cfg.mamba3_nheads, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, parent=None,
  )
  ffn_ports_mod = LoomPortGenerator(
      n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, parent=None,
  )
  attn_ports_mod = LoomPortGenerator(
      n_ports=3 * hq + 2 * hkv, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, parent=None,
  )
  mamba_norm_mod = RMSNorm(eps=eps, parent=None)
  mamba_mod = Mamba3MixerV3(cfg.to_mamba_yam_cfg(), parent=None)
  m_head_proj_mod = nn.Dense(cfg.mamba3_nheads * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  ffn_mod = SwiGLUFFNCoreV3(cfg, write_m=True, parent=None)
  attn_norm_mod = RMSNorm(eps=eps, parent=None)
  w_q_ctrl_mod = nn.Dense(hq * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  w_k_ctrl_mod = nn.Dense(hkv * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  w_gate_mod = nn.Dense(hq, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  w_o_mod = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  qk_norm_mod = RMSNorm(eps=eps, parent=None)

  # --- Layer 0: MShift + Mamba-3 MIMO + Depth-Scaled Sandwich Norm + FFN ---
  x_n0 = mamba_norm_mod.apply({"params": core_params["mamba_norm"]}, x_f32.astype(dtype))
  if cfg.loom_mshift_at_block_start:
    m_stream, next_m_last = mshift_mod.apply(
        {"params": ctrl_params["mshift"]}, m_stream, x_n0, prev_m_last, doc_ids_c, prev_doc_id
    )
  else:
    next_m_last = m_stream[:, -1, :, :]

  y_mamba, next_mamba = mamba_mod.apply(
      {"params": core_params["mamba"]},
      x_n0, prev_mamba, doc_ids_c, prev_doc_id,
      method=Mamba3MixerV3.forward_chunk_doc,
  )
  m_heads = m_head_proj_mod.apply({"params": core_params["m_head_proj"]}, y_mamba).reshape(
      bsz, w, cfg.mamba3_nheads, dh
  )
  wk_m = mamba_ports_mod.apply({"params": ctrl_params["mamba_ports"]}, x_n0)
  x_f32 = _depth_scaled_x_update(x_f32, y_mamba, ctrl_params["post_mamba_x"], write_idx_start, eps)
  m_stream = _depth_scaled_m_update(m_stream, wk_m, m_heads, ctrl_params["post_mamba_m"], write_idx_start, eps)

  dx_mf, mv_mf = ffn_mod.apply({"params": core_params["mamba_ffn"]}, x_f32)
  wk_mf = ffn_ports_mod.apply({"params": ctrl_params["mamba_ffn_ports"]}, x_f32.astype(dtype))
  x_f32 = _depth_scaled_x_update(x_f32, dx_mf, ctrl_params["post_mffn_x"], write_idx_start + 1, eps)
  m_stream = _depth_scaled_m_update(m_stream, wk_mf, mv_mf, ctrl_params["post_mffn_m"], write_idx_start + 1, eps)

  # --- Layer 1: Pre-MRead RMSNorm + Sinkless Joint-Softmax GQA + Gated VE + XSA+ + FFN ---
  # Snapshot mid-block streams right before Layer 1 Attention (used by `kv_write_point="pre_attn"`).
  x_pre_attn = x_f32
  m_pre_attn = m_stream
  x_n1 = attn_norm_mod.apply({"params": core_params["attn_norm"]}, x_f32.astype(dtype))
  all_ports = attn_ports_mod.apply({"params": ctrl_params["attn_ports"]}, x_n1)
  n_read = 2 * hq + 2 * hkv
  m_read_in = _m_frobenius_rms_norm(m_stream, eps).astype(dtype)
  reads = loom_mread(m_read_in, all_ports[:, :, :n_read, :])
  write_keys = all_ports[:, :, n_read:, :]

  q_m = reads[:, :, :hq, :]
  k_m = reads[:, :, hq : hq + hkv, :]
  v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]

  g_q = (2.0 * jax.nn.sigmoid(core_params["q_m_scale_logit"])).astype(dtype)[None, None, :, :]
  g_k = (2.0 * jax.nn.sigmoid(core_params["k_m_scale_logit"])).astype(dtype)[None, None, :, :]
  q = g_q * q_m + w_q_ctrl_mod.apply({"params": core_params["w_q_ctrl"]}, x_n1).reshape(bsz, w, hq, dh)
  k_loc = g_k * k_m + w_k_ctrl_mod.apply({"params": core_params["w_k_ctrl"]}, x_n1).reshape(bsz, w, hkv, dh)
  v_loc = v_m
  if cfg.use_value_embeddings and ve_b is not None:
    w_ve_loc_mod = nn.Dense(hkv * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
    w_ve_gate_mod = nn.Dense(hkv, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
    ve_loc = w_ve_loc_mod.apply({"params": core_params["w_ve_loc"]}, ve_b).reshape(bsz, w, hkv, dh)
    g_ve_loc = (2.0 * jax.nn.sigmoid(w_ve_gate_mod.apply({"params": ctrl_params["w_ve_gate_loc"]}, x_n1).astype(jnp.float32)))[..., None]
    v_loc = (v_loc.astype(jnp.float32) + g_ve_loc * ve_loc.astype(jnp.float32)).astype(dtype)

  gate_logits = w_gate_mod.apply({"params": core_params["w_gate"]}, x_n1)

  k_loc, next_conv_k = causal_conv1d_short_doc(
      k_loc, core_params["conv_k_loc"], conv_k_prev, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
  )
  v_loc, next_conv_v = causal_conv1d_short_doc(
      v_loc, core_params["conv_v_loc"], conv_v_prev, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
  )

  q = apply_partial_rope(
      qk_norm_mod.apply({"params": core_params["q_norm"]}, q),
      doc_pos_c,
      cfg.rope_fraction,
      cfg.rope_theta,
      yarn_factor=cfg.rope_yarn_factor,
      yarn_original_max_pos=cfg.rope_yarn_original_max_pos,
      yarn_beta_fast=cfg.rope_yarn_beta_fast,
      yarn_beta_slow=cfg.rope_yarn_beta_slow,
  )
  k_loc = apply_partial_rope(
      qk_norm_mod.apply({"params": core_params["k_loc_norm"]}, k_loc),
      doc_pos_c,
      cfg.rope_fraction,
      cfg.rope_theta,
      yarn_factor=cfg.rope_yarn_factor,
      yarn_original_max_pos=cfg.rope_yarn_original_max_pos,
      yarn_beta_fast=cfg.rope_yarn_beta_fast,
      yarn_beta_slow=cfg.rope_yarn_beta_slow,
  )

  q_h = jnp.swapaxes(q, 1, 2)
  k_loc_h = jnp.swapaxes(k_loc, 1, 2)
  v_loc_h = jnp.swapaxes(v_loc, 1, 2)

  attn_h = _sinkless_joint_chunk_attn_v4(
      q_h, k_loc_prev, v_loc_prev, k_loc_h, v_loc_h, k_glob_g, v_glob_g,
      doc_ids_c, doc_pos_c, prev_loc_doc, doc_glob_buf, chunk_idx, cfg,
  )
  attn_h = _apply_attn_xsa(attn_h, v_loc_h, cfg.attn_xsa_mode, eps)
  attn_t = jnp.swapaxes(attn_h, 1, 2)
  g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
  o_heads = (attn_t.astype(jnp.float32) * g_sig + o_bypass.astype(jnp.float32)).astype(dtype)

  dx_a = w_o_mod.apply({"params": core_params["w_o"]}, o_heads.reshape(bsz, w, hq * dh))
  x_f32 = _depth_scaled_x_update(x_f32, dx_a, ctrl_params["post_attn_x"], write_idx_start + 2, eps)
  m_stream = _depth_scaled_m_update(m_stream, write_keys, o_heads, ctrl_params["post_attn_m"], write_idx_start + 2, eps)

  dx_af, mv_af = ffn_mod.apply({"params": core_params["attn_ffn"]}, x_f32)
  wk_af = ffn_ports_mod.apply({"params": ctrl_params["attn_ffn_ports"]}, x_f32.astype(dtype))
  x_f32 = _depth_scaled_x_update(x_f32, dx_af, ctrl_params["post_affn_x"], write_idx_start + 3, eps)
  m_stream = _depth_scaled_m_update(m_stream, wk_af, mv_af, ctrl_params["post_affn_m"], write_idx_start + 3, eps)

  return x_f32, m_stream, x_pre_attn, m_pre_attn, next_mamba, next_m_last, k_loc_h, v_loc_h, next_conv_k, next_conv_v


# =============================================================================
# Direct Global MQA Writer with Shared Per-Layer Gated Value Embedding
# =============================================================================
class GlobalMQAWriterV4(nn.Module):
  """Native Global MQA/GQA KV writer with gated lexical Value Embedding directly into `V_glob`."""

  cfg: LoomYAMv4Config

  @nn.compact
  def __call__(
      self,
      x_in: jax.Array,
      m_in: jax.Array,
      ve_g: jax.Array | None,
      doc_pos_c: jax.Array,
      doc_ids_c: jax.Array | None = None,
      prev_conv_k: jax.Array | None = None,
      prev_conv_v: jax.Array | None = None,
      prev_conv_doc_ids: jax.Array | None = None,
      apply_rope: jax.Array | bool = True,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    cfg = self.cfg
    bsz, w, _ = x_in.shape
    hkv, dh = cfg.n_global_kv_heads, cfg.head_dim
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps

    x_n = RMSNorm(eps=eps, name="kv_x_norm")(x_in.astype(dtype))
    m_n = _m_frobenius_rms_norm(m_in, eps).astype(dtype)

    ports = LoomPortGenerator(
        n_ports=2 * hkv, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, name="kv_mread_ports",
    )(x_n)
    reads = loom_mread(m_n, ports)
    k_m = reads[:, :, :hkv, :]
    v_m = reads[:, :, hkv:, :]

    g_k = (2.0 * jax.nn.sigmoid(
        self.param("k_m_scale_logit", nn.initializers.zeros, (hkv, dh), jnp.float32)
    )).astype(dtype)[None, None, :, :]
    k_raw = g_k * k_m + nn.Dense(
        hkv * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_k_ctrl"
    )(x_n).reshape(bsz, w, hkv, dh)
    v_raw = v_m + nn.Dense(
        hkv * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_v_ctrl"
    )(x_n).reshape(bsz, w, hkv, dh)

    if cfg.use_value_embeddings and ve_g is not None:
      if hkv == 1:
        ve_glob = ve_g[:, :, None, :]
      else:
        ve_glob = nn.Dense(
            hkv * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_ve_glob"
        )(ve_g).reshape(bsz, w, hkv, dh)
      g_ve = (2.0 * jax.nn.sigmoid(
          nn.Dense(
              hkv, use_bias=False, kernel_init=nn.initializers.zeros,
              dtype=dtype, param_dtype=jnp.float32, name="w_ve_gate_glob",
          )(x_n).astype(jnp.float32)
      ))[..., None]
      v_raw = (v_raw.astype(jnp.float32) + g_ve * ve_glob.astype(jnp.float32)).astype(dtype)

    conv_kw = self.param("conv_k_glob", identity_conv_init, (cfg.kv_conv_kernel, hkv, dh), jnp.float32)
    conv_vw = self.param("conv_v_glob", identity_conv_init, (cfg.kv_conv_kernel, hkv, dh), jnp.float32)
    k_raw, next_ck = causal_conv1d_short_doc(
        k_raw, conv_kw, prev_conv_k, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
    )
    v_raw, next_cv = causal_conv1d_short_doc(
        v_raw, conv_vw, prev_conv_v, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
    )

    k_normed = RMSNorm(eps=eps, name="k_glob_norm")(k_raw)
    k_rope = apply_partial_rope(
        k_normed,
        doc_pos_c,
        cfg.rope_fraction,
        cfg.rope_theta,
        yarn_factor=cfg.rope_yarn_factor,
        yarn_original_max_pos=cfg.rope_yarn_original_max_pos,
        yarn_beta_fast=cfg.rope_yarn_beta_fast,
        yarn_beta_slow=cfg.rope_yarn_beta_slow,
    )
    k_out = jnp.where(jnp.asarray(apply_rope, dtype=jnp.bool_), k_rope, k_normed)
    return jnp.swapaxes(k_out, 1, 2), jnp.swapaxes(v_raw, 1, 2), next_ck, next_cv


# =============================================================================
# Scan-Compiled Sinkless YOCO Coda (Zero Unrolled Python `for` Loops!)
# =============================================================================
class YOCOCodaLayerCoreV4(nn.Module):
  """Single vmapped YOCO Coda layer core (Sinkless, uniform shape for `jax.lax.scan`)."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps
    hq = cfg.n_heads
    self.attn_norm = RMSNorm(eps=eps)
    self.coda_ports = LoomPortGenerator(
        n_ports=3 * hq, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    self.q_m_scale_logit = self.param("q_m_scale_logit", nn.initializers.zeros, (hq, cfg.head_dim), jnp.float32)
    self.w_q_ctrl = nn.Dense(hq * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.q_norm = RMSNorm(eps=eps)
    self.w_gate = nn.Dense(hq, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.post_attn_x = self.param("post_attn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.post_attn_m = self.param("post_attn_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)
    self.coda_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)
    self.post_ffn_x = self.param("post_ffn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    self.coda_ffn_ports = LoomPortGenerator(
        n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps,
    )
    self.post_ffn_m = self.param("post_ffn_m", nn.initializers.ones, (cfg.head_dim,), jnp.float32)

  def init_coda_params(self, x_dummy: jax.Array, m_dummy: jax.Array) -> jax.Array:
    bsz, t_len, _ = x_dummy.shape
    hq, dh = self.cfg.n_heads, self.cfg.head_dim
    x_n = self.attn_norm(x_dummy)
    p = self.coda_ports(x_n)
    q = self.q_norm(
        self.w_q_ctrl(x_n).reshape(bsz, t_len, hq, dh) * (2.0 * jax.nn.sigmoid(self.q_m_scale_logit)).astype(x_dummy.dtype)
    )
    g = self.w_gate(x_n)
    o = self.w_o(q.reshape(bsz, t_len, hq * dh))
    dx, mv = self.coda_ffn(x_dummy.astype(jnp.float32))
    fp = self.coda_ffn_ports(x_dummy)
    return (
        jnp.sum(p) + jnp.sum(g) + jnp.sum(o) + jnp.sum(dx) + jnp.sum(mv) + jnp.sum(fp)
        + jnp.sum(self.post_attn_x + self.post_ffn_x)
        + jnp.sum(self.post_attn_m + self.post_ffn_m) + jnp.sum(m_dummy)
    )


def _apply_coda_layer_v4(
    layer_params: Any,
    x_f32: jax.Array,
    m_stream: jax.Array,
    k_glob: jax.Array,
    v_glob: jax.Array,
    q_global_pos: jax.Array,
    doc_pos_q: jax.Array,
    doc_ids_q: jax.Array,
    doc_glob_buf: jax.Array,
    write_idx_start: jax.Array,
    cfg: LoomYAMv4Config,
) -> tuple[jax.Array, jax.Array]:
  """Pure functional application of one sinkless YOCO Coda layer (used inside `jax.lax.scan`)."""
  bsz, w, _ = x_f32.shape
  hq, hkv, dh, g = cfg.n_heads, cfg.n_global_kv_heads, cfg.head_dim, cfg.global_kv_groups
  dtype = cfg.dtype
  eps = cfg.rms_norm_eps

  attn_norm_mod = RMSNorm(eps=eps, parent=None)
  coda_ports_mod = LoomPortGenerator(
      n_ports=3 * hq, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, parent=None,
  )
  w_q_ctrl_mod = nn.Dense(hq * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  q_norm_mod = RMSNorm(eps=eps, parent=None)
  w_gate_mod = nn.Dense(hq, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  w_o_mod = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, parent=None)
  coda_ffn_mod = SwiGLUFFNCoreV3(cfg, write_m=True, parent=None)
  coda_ffn_ports_mod = LoomPortGenerator(
      n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, parent=None,
  )

  x_n = attn_norm_mod.apply({"params": layer_params["attn_norm"]}, x_f32.astype(dtype))
  all_ports = coda_ports_mod.apply({"params": layer_params["coda_ports"]}, x_n)
  n_read = 2 * hq
  m_read_in = _m_frobenius_rms_norm(m_stream, eps).astype(dtype)
  reads = loom_mread(m_read_in, all_ports[:, :, :n_read, :])
  q_m = reads[:, :, :hq, :]
  o_bypass = reads[:, :, hq:, :]

  g_q = (2.0 * jax.nn.sigmoid(layer_params["q_m_scale_logit"])).astype(dtype)[None, None, :, :]
  q = g_q * q_m + w_q_ctrl_mod.apply({"params": layer_params["w_q_ctrl"]}, x_n).reshape(bsz, w, hq, dh)
  q = q_norm_mod.apply({"params": layer_params["q_norm"]}, q)
  if cfg.coda_rope:
    q = apply_partial_rope(
        q,
        doc_pos_q,
        cfg.rope_fraction,
        cfg.rope_theta,
        yarn_factor=cfg.rope_yarn_factor,
        yarn_original_max_pos=cfg.rope_yarn_original_max_pos,
        yarn_beta_fast=cfg.rope_yarn_beta_fast,
        yarn_beta_slow=cfg.rope_yarn_beta_slow,
    )

  t_glob = k_glob.shape[2]
  q_h = jnp.swapaxes(q, 1, 2)
  scale = cfg.attn_softmax_scale

  if w == t_glob and cfg.use_splash_for(t_glob, t_glob):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

    is_mqa = hkv == 1
    kern = _make_v3_coda_splash_kernel(
        hq, t_glob, is_mqa=is_mqa, block_size=cfg.splash_block_size, interpret=cfg.splash_interpret
    )
    q_scaled = (q_h * scale).astype(q.dtype)

    def _run_coda_one(qi, ki, vi, di):
      seg = splash_attention_kernel.SegmentIds(q=di, kv=di)
      if is_mqa:
        return kern(qi, ki[0], vi[0], segment_ids=seg, sinks=None)
      return kern(qi, ki, vi, segment_ids=seg, sinks=None)

    out_h = jax.vmap(_run_coda_one)(q_scaled, k_glob, v_glob, doc_ids_q).astype(jnp.float32)
    out_h = jnp.where((doc_pos_q > 0)[:, None, :, None], out_h, 0.0)
    v_self_h = v_glob
  else:
    q_g = q_h.reshape(bsz, hkv, g, w, dh)
    k_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]
    causal = k_pos < q_global_pos[:, None]
    same_doc = doc_ids_q[:, :, None] == doc_glob_buf[:, None, :]
    mask = causal[None, :, :] & same_doc
    has_any = jnp.any(mask, axis=-1)[:, None, None, :]
    out_f32, _ = _masked_sdpa_with_lse(q_g, k_glob, v_glob, mask[:, None, None, :, :], scale)
    out_h = jnp.where(has_any[..., None], out_f32, 0.0).reshape(bsz, hq, w, dh)
    v_self_h = jax.lax.dynamic_slice(v_glob, (0, 0, q_global_pos[0], 0), (bsz, hkv, w, dh))

  out_h = _apply_attn_xsa(out_h, v_self_h, cfg.attn_xsa_mode, eps)
  attn_t = jnp.swapaxes(out_h, 1, 2)
  gate_logits = w_gate_mod.apply({"params": layer_params["w_gate"]}, x_n)
  g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
  o_heads = (attn_t * g_sig + o_bypass.astype(jnp.float32)).astype(dtype)

  dx_a = w_o_mod.apply({"params": layer_params["w_o"]}, o_heads.reshape(bsz, w, hq * dh))
  x_f32 = _depth_scaled_x_update(x_f32, dx_a, layer_params["post_attn_x"], write_idx_start, eps)
  m_stream = _depth_scaled_m_update(m_stream, all_ports[:, :, n_read:, :], o_heads, layer_params["post_attn_m"], write_idx_start, eps)

  dx_f, mv_f = coda_ffn_mod.apply({"params": layer_params["coda_ffn"]}, x_f32)
  x_f32 = _depth_scaled_x_update(x_f32, dx_f, layer_params["post_ffn_x"], write_idx_start + 1, eps)
  wk_f = coda_ffn_ports_mod.apply({"params": layer_params["coda_ffn_ports"]}, x_f32.astype(dtype))
  m_stream = _depth_scaled_m_update(m_stream, wk_f, mv_f, layer_params["post_ffn_m"], write_idx_start + 1, eps)
  return x_f32, m_stream


class LoomV4YOCOCoda(nn.Module):
  """4-layer Pure YOCO Global Cross-Attn Coda with ZERO Python `for` loops (all `jax.lax.scan`!)."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    self.coda_layers_vmap = nn.vmap(
        YOCOCodaLayerCoreV4,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0),
        out_axes=0,
        methods=["init_coda_params"],
    )(cfg, name="coda_layers")
    self.final_norm = RMSNorm(eps=cfg.rms_norm_eps)
    if not cfg.tie_embeddings:
      self.lm_head = nn.Dense(
          cfg.vocab_size, use_bias=False, dtype=cfg.dtype, param_dtype=jnp.float32, name="lm_head"
      )

  def __call__(
      self,
      x_chunks: jax.Array,
      m_chunks: jax.Array,
      k_glob_coda: jax.Array,
      v_glob_coda: jax.Array,
      doc_chunks: jax.Array,
      pos_chunks: jax.Array,
      doc_glob_buf: jax.Array,
  ) -> jax.Array:
    cfg = self.cfg
    m_num, bsz, w, d_model = x_chunks.shape
    seq_len = m_num * w
    dtype = cfg.dtype
    m_dtype = cfg.m_dtype

    if self.is_initializing():
      _ = self.coda_layers_vmap.init_coda_params(
          jnp.zeros((cfg.n_coda_layers, 1, 1, d_model), dtype=dtype),
          jnp.zeros((cfg.n_coda_layers, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
      )
      h0 = self.final_norm(x_chunks[0].astype(dtype))
      if not cfg.tie_embeddings:
        _ = self.lm_head(h0)
      return jnp.broadcast_to(h0[:, None, :, :], (bsz, m_num, w, d_model)).reshape(bsz, seq_len, d_model)

    coda_params = self.variables["params"]["coda_layers"]
    coda_grp_xs = jnp.array(cfg.coda_kv_group_of_layer, dtype=jnp.int32)
    base_write_idx = 2 + 4 * cfg.n_exec_trunk_blocks
    coda_widx_xs = base_write_idx + 2 * jnp.arange(cfg.n_coda_layers, dtype=jnp.int32)

    if cfg.use_splash_for(seq_len, seq_len):
      # Full-sequence parallel YOCO Coda scanned over all 4 layers (1 compiled XLA Coda graph!)
      x_full = jnp.swapaxes(x_chunks, 0, 1).reshape(bsz, seq_len, d_model)
      m_full = jnp.swapaxes(m_chunks, 0, 1).reshape(bsz, seq_len, cfg.loom_d_k, cfg.head_dim)
      pos_full = jnp.swapaxes(pos_chunks, 0, 1).reshape(bsz, seq_len)
      q_global_pos = jnp.arange(seq_len, dtype=jnp.int32)

      def _coda_layer_step(carry, xs):
        x_cur, m_cur = carry
        lp, g_i, wi = xs
        x_next, m_next = _apply_coda_layer_v4(
            lp, x_cur, m_cur, k_glob_coda[:, g_i], v_glob_coda[:, g_i],
            q_global_pos, pos_full, doc_glob_buf, doc_glob_buf, wi, cfg,
        )
        return (x_next, m_next), None

      (x_out, _), _ = jax.lax.scan(
          _coda_layer_step, (x_full, m_full), (coda_params, coda_grp_xs, coda_widx_xs)
      )
      return self.final_norm(x_out.astype(dtype))

    # Fallback (CPU/tiny/naive): chunk-checkpointed jax.lax.scan over chunks x jax.lax.scan over layers!
    def _eval_chunk_scan(_, cxs):
      c_idx, x_c, m_c, doc_c, pos_c = cxs
      q_global_pos = c_idx * w + jnp.arange(w, dtype=jnp.int32)

      def _layer_step(carry, lxs):
        x_cur, m_cur = carry
        lp, g_i, wi = lxs
        x_next, m_next = _apply_coda_layer_v4(
            lp, x_cur, m_cur, k_glob_coda[:, g_i], v_glob_coda[:, g_i],
            q_global_pos, pos_c, doc_c, doc_glob_buf, wi, cfg,
        )
        return (x_next, m_next), None

      (x_end, _), _ = jax.lax.scan(
          _layer_step, (x_c, m_c), (coda_params, coda_grp_xs, coda_widx_xs)
      )
      return None, x_end

    _, x_out_chunks = jax.lax.scan(
        jax.checkpoint(_eval_chunk_scan, prevent_cse=False),
        None,
        (jnp.arange(m_num, dtype=jnp.int32), x_chunks, m_chunks, doc_chunks, pos_chunks),
    )
    x_full = jnp.swapaxes(x_out_chunks, 0, 1).reshape(bsz, seq_len, d_model)
    return self.final_norm(x_full.astype(dtype))


# =============================================================================
# Trunk Boundary Carry & Chunk-W Recurrent Trunk Step (Pure Post-Loop + VE)
# =============================================================================
def make_zero_v4_trunk_boundary(bsz: int, cfg: LoomYAMv4Config) -> LoomV3TrunkBoundary:
  n_eb = cfg.n_exec_trunk_blocks
  n_g = cfg.n_global_kv_groups
  dtype = cfg.dtype
  m_dtype = cfg.m_dtype
  k_pad = max(cfg.kv_conv_kernel - 1, 0)
  e_pad = max(cfg.external_engram_conv_kernel - 1, 0)
  return LoomV3TrunkBoundary(
      prev_loc_k=jnp.zeros((bsz, n_eb, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_loc_v=jnp.zeros((bsz, n_eb, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_conv_k=jnp.zeros((bsz, n_eb, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_conv_v=jnp.zeros((bsz, n_eb, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_glob_conv_k=jnp.zeros((bsz, n_g, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
      prev_glob_conv_v=jnp.zeros((bsz, n_g, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
      prev_mamba=make_zero_mamba3_state(bsz, n_eb, cfg.to_mamba_yam_cfg()),
      prev_m_shift=jnp.zeros((bsz, n_eb, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
      prev_engram_conv=jnp.zeros((bsz, e_pad, cfg.d_model), dtype=dtype),
      prev_loc_doc=jnp.full((bsz, cfg.chunk_size), -1, dtype=jnp.int32),
  )


class LoomV4RecurrentTrunkStep(nn.Module):
  """One Chunk-W recurrent trunk step with Pure Post-Loop MQA & Per-Layer Gated Value Embeddings."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    self.emb_norm = RMSNorm(eps=cfg.rms_norm_eps)
    self.m_init_proj = nn.Dense(
        cfg.loom_d_k * cfg.head_dim, use_bias=False, dtype=cfg.dtype, param_dtype=jnp.float32
    )
    self.m_init_scale = self.param("m_init_scale", nn.initializers.ones, (cfg.head_dim,), jnp.float32)

    if cfg.use_value_embeddings:
      # Per-group sparse 128-dim Value Embedding tables: g0..g3 shared by (V_loc, V_glob) of B0..B3; g4..g5 for Coda!
      self.ve_tables = self.param(
          "ve_tables",
          nn.initializers.normal(stddev=0.02),
          (cfg.n_global_kv_groups, cfg.vocab_size, cfg.head_dim),
          jnp.float32,
      )

    self.trunk_cores_vmap = nn.vmap(
        TrunkBlockCoreV4,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0, 0),
        out_axes=0,
        methods=["init_core_params"],
    )(cfg, name="trunk_cores")

    self.exec_ctrls_vmap = nn.vmap(
        ExecBlockControlV4,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0),
        out_axes=0,
        methods=["init_ctrl_params"],
    )(cfg, name="exec_ctrls")

    self.glob_kv_vmap = nn.vmap(
        GlobalMQAWriterV4,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0, 0 if cfg.use_value_embeddings else None, None, None, 0, 0, None, 0),
        out_axes=(0, 0, 0, 0),
    )(cfg, name="glob_kv_writers")

    if cfg.use_external_engram:
      self.ext_engram = ExternalEngramGateV3(cfg, name="ext_engram")

  def __call__(
      self,
      input_ids_c: jax.Array,
      tok_emb_c: jax.Array,
      engram23_c: jax.Array | None,
      engram2_c: jax.Array | None,
      doc_ids_c: jax.Array,
      doc_pos_c: jax.Array,
      doc_glob_buf: jax.Array,
      boundary: LoomV3TrunkBoundary,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
      chunk_idx: jax.Array,
  ):
    cfg = self.cfg
    bsz, w, d_model = tok_emb_c.shape
    dtype = cfg.dtype
    m_dtype = cfg.m_dtype
    n_eb = cfg.n_exec_trunk_blocks
    n_g = cfg.n_global_kv_groups
    eps = cfg.rms_norm_eps

    if self.is_initializing():
      _ = self.trunk_cores_vmap.init_core_params(
          jnp.zeros((cfg.n_trunk_blocks, 1, 1, d_model), dtype=dtype),
          jnp.zeros((cfg.n_trunk_blocks, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
          jnp.zeros((cfg.n_trunk_blocks, 1, 1, cfg.head_dim), dtype=dtype),
      )
      _ = self.exec_ctrls_vmap.init_ctrl_params(
          jnp.zeros((n_eb, 1, 1, d_model), dtype=dtype),
          jnp.zeros((n_eb, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
      )
      if cfg.use_external_engram:
        _ = self.ext_engram(
            jnp.zeros((1, 1, d_model), dtype=jnp.float32),
            jnp.zeros((1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
            jnp.zeros((1, 1, cfg.external_engram_dim_23), dtype=dtype),
            jnp.zeros((1, 1, cfg.external_engram_dim_2), dtype=dtype),
            None,
        )
      x_f32 = self.emb_norm(tok_emb_c).astype(jnp.float32)
      m_raw = self.m_init_proj(tok_emb_c).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim).astype(jnp.float32)
      m_inv = jax.lax.rsqrt(jnp.mean(jnp.square(m_raw), axis=(-2, -1), keepdims=True) + eps)
      m_stream = (m_raw * m_inv * self.m_init_scale[None, None, None, :]).astype(m_dtype)
      k_pad = max(cfg.kv_conv_kernel - 1, 0)
      ve_dummy = jnp.zeros((n_g, 1, 1, cfg.head_dim), dtype=dtype) if cfg.use_value_embeddings else None
      _ = self.glob_kv_vmap(
          jnp.zeros((n_g, 1, 1, d_model), dtype=dtype),
          jnp.zeros((n_g, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
          ve_dummy,
          jnp.zeros((1, 1), dtype=jnp.int32),
          jnp.zeros((1, 1), dtype=jnp.int32),
          jnp.zeros((n_g, 1, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
          jnp.zeros((n_g, 1, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
          jnp.zeros((1, k_pad), dtype=jnp.int32),
          jnp.ones((n_g,), dtype=jnp.bool_),
      )
      zero_k_glob = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim), dtype=dtype)
      zero_v_glob = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim), dtype=dtype)
      return x_f32, m_stream, zero_k_glob, zero_v_glob, boundary

    # Write n = 1: exact unit-RMS initial streams x (FP32) and M (stored in m_dtype)
    x_f32 = self.emb_norm(tok_emb_c).astype(jnp.float32)
    m_raw = self.m_init_proj(tok_emb_c).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim).astype(jnp.float32)
    m_inv = jax.lax.rsqrt(jnp.mean(jnp.square(m_raw), axis=(-2, -1), keepdims=True) + eps)
    m_stream = (m_raw * m_inv * self.m_init_scale[None, None, None, :]).astype(m_dtype)

    # Single vectorized gather for all G=6 per-layer Value Embedding tables: [G, B, W, d_h]
    ve_c = self.ve_tables[:, input_ids_c].astype(dtype) if cfg.use_value_embeddings else None

    core_params = self.variables["params"]["trunk_cores"]
    ctrl_params = self.variables["params"]["exec_ctrls"]
    has_ext = cfg.use_external_engram and (engram23_c is not None) and (engram2_c is not None)
    ext_params = self.variables["params"]["ext_engram"] if has_ext else None
    ext_eval = ExternalEngramGateV3(cfg, parent=None) if has_ext else None

    k_pad = max(cfg.kv_conv_kernel - 1, 0)
    e_pad = max(cfg.external_engram_conv_kernel - 1, 0)
    prev_doc_id = boundary.prev_loc_doc[:, -1]
    prev_conv_doc_ids = boundary.prev_loc_doc[:, -k_pad:] if k_pad > 0 else jnp.zeros((bsz, 0), dtype=jnp.int32)
    prev_eng_doc_ids = boundary.prev_loc_doc[:, -e_pad:] if e_pad > 0 else jnp.zeros((bsz, 0), dtype=jnp.int32)

    phys_blk_xs = jnp.array(cfg.trunk_block_schedule, dtype=jnp.int32)
    kv_grp_xs = jnp.array([cfg.trunk_kv_group_of_block[b] for b in cfg.trunk_block_schedule], dtype=jnp.int32)
    exec_idx_xs = jnp.arange(n_eb, dtype=jnp.int32)
    write_idx_xs = 2 + 4 * exec_idx_xs

    # Under Pure Post-Loop `(12,12,12,12,12,12)` with `kv_write_point="post_block"`,
    # n_taps == 0 -> ZERO tap buffer in scan carry!
    # Under `kv_write_point="pre_attn"`, non-Coda (Trunk) groups tap `(x_pre_attn, m_pre_attn)`
    # mid-block right before Layer 1 Attention (true first-use causal KV write, before `ext_engram`
    # on Block 0), while YOCO Coda groups tap at Trunk exit `(x_out, m_out)`.
    end_exec = n_eb - 1
    coda_grps = set(cfg.coda_kv_group_of_layer)
    group_is_pre_attn = [
        (cfg.kv_write_point == "pre_attn") and (g not in coda_grps)
        for g in range(n_g)
    ]
    pre_execs = tuple(sorted({
        eb for g, eb in enumerate(cfg.kv_write_after_exec_blocks) if group_is_pre_attn[g]
    }))
    post_early_execs = tuple(sorted({
        eb for g, eb in enumerate(cfg.kv_write_after_exec_blocks)
        if (not group_is_pre_attn[g]) and (eb < end_exec)
    }))
    tap_specs = [(eb, "pre") for eb in pre_execs] + [(eb, "post") for eb in post_early_execs]
    n_taps = len(tap_specs)
    tap_slot_map = {spec: idx for idx, spec in enumerate(tap_specs)}
    pre_slot_xs = jnp.array([tap_slot_map.get((i, "pre"), -1) for i in range(n_eb)], dtype=jnp.int32)
    post_slot_xs = jnp.array([tap_slot_map.get((i, "post"), -1) for i in range(n_eb)], dtype=jnp.int32)

    mamba_prev_xs = jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), boundary.prev_mamba)
    mshift_prev_xs = jnp.swapaxes(boundary.prev_m_shift, 0, 1)
    kl_prev_xs = jnp.swapaxes(boundary.prev_loc_k, 0, 1)
    vl_prev_xs = jnp.swapaxes(boundary.prev_loc_v, 0, 1)
    ck_prev_xs = jnp.swapaxes(boundary.prev_conv_k, 0, 1)
    cv_prev_xs = jnp.swapaxes(boundary.prev_conv_v, 0, 1)

    if n_taps == 0:
      def _exec_body_postloop(carry, bxs):
        x_c, m_c, ec_c = carry
        e_idx, phys_b, kv_g, w_start, c_p, mp_prev, ms_prev, kl_p, vl_p, ck_p, cv_p = bxs
        cp = jax.tree.map(lambda a: a[phys_b], core_params)
        ve_b = ve_c[kv_g] if ve_c is not None else None
        x_c, m_c, _, _, m_next, ms_next, kl_n, vl_n, ck_n, cv_n = _apply_trunk_block_v4(
            cp, c_p, x_c, m_c, ve_b, doc_ids_c, doc_pos_c, prev_doc_id, prev_conv_doc_ids,
            boundary.prev_loc_doc, chunk_idx, w_start, mp_prev, ms_prev,
            kl_p, vl_p, ck_p, cv_p, k_glob_buf[:, kv_g], v_glob_buf[:, kv_g], doc_glob_buf, cfg,
        )
        if has_ext:
          do_ext = e_idx == cfg.external_engram_after_exec_block
          x_c, m_c, ec_c = jax.lax.cond(
              do_ext,
              lambda op: ext_eval.apply(
                  {"params": ext_params}, op[0], op[1], engram23_c, engram2_c,
                  op[2], doc_ids_c, prev_eng_doc_ids,
              ),
              lambda op: op,
              (x_c, m_c, ec_c),
          )
        return (x_c, m_c, ec_c), (m_next, ms_next, kl_n, vl_n, ck_n, cv_n)

      _scan_body = cfg.wrap_trunk_remat(_exec_body_postloop)
      (x_out, m_out, next_ec), (mamba_xs, ms_xs, kl_xs, vl_xs, ck_xs, cv_xs) = jax.lax.scan(
          _scan_body,
          (x_f32, m_stream, boundary.prev_engram_conv),
          (exec_idx_xs, phys_blk_xs, kv_grp_xs, write_idx_xs, ctrl_params,
           mamba_prev_xs, mshift_prev_xs, kl_prev_xs, vl_prev_xs, ck_prev_xs, cv_prev_xs),
      )
      x_taps = jnp.broadcast_to(x_out.astype(dtype)[None, ...], (n_g, bsz, w, d_model))
      m_taps = jnp.broadcast_to(m_out[None, ...], (n_g, bsz, w, cfg.loom_d_k, cfg.head_dim))
    else:
      x_taps0 = jnp.zeros((n_taps, bsz, w, d_model), dtype=dtype)
      m_taps0 = jnp.zeros((n_taps, bsz, w, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype)
      has_pre_taps = len(pre_execs) > 0
      has_post_taps = len(post_early_execs) > 0

      def _exec_body_general(carry, bxs):
        x_c, m_c, ec_c, xt_buf, mt_buf = carry
        e_idx, phys_b, kv_g, w_start, pre_slot, post_slot, c_p, mp_prev, ms_prev, kl_p, vl_p, ck_p, cv_p = bxs
        cp = jax.tree.map(lambda a: a[phys_b], core_params)
        ve_b = ve_c[kv_g] if ve_c is not None else None
        x_c, m_c, x_pre, m_pre, m_next, ms_next, kl_n, vl_n, ck_n, cv_n = _apply_trunk_block_v4(
            cp, c_p, x_c, m_c, ve_b, doc_ids_c, doc_pos_c, prev_doc_id, prev_conv_doc_ids,
            boundary.prev_loc_doc, chunk_idx, w_start, mp_prev, ms_prev,
            kl_p, vl_p, ck_p, cv_p, k_glob_buf[:, kv_g], v_glob_buf[:, kv_g], doc_glob_buf, cfg,
        )
        if has_pre_taps:
          xt_buf, mt_buf = jax.lax.cond(
              pre_slot >= 0,
              lambda op: (
                  jax.lax.dynamic_update_index_in_dim(op[0], x_pre.astype(dtype), pre_slot, axis=0),
                  jax.lax.dynamic_update_index_in_dim(op[1], m_pre, pre_slot, axis=0),
              ),
              lambda op: op,
              (xt_buf, mt_buf),
          )
        if has_ext:
          do_ext = e_idx == cfg.external_engram_after_exec_block
          x_c, m_c, ec_c = jax.lax.cond(
              do_ext,
              lambda op: ext_eval.apply(
                  {"params": ext_params}, op[0], op[1], engram23_c, engram2_c,
                  op[2], doc_ids_c, prev_eng_doc_ids,
              ),
              lambda op: op,
              (x_c, m_c, ec_c),
          )
        if has_post_taps:
          xt_buf, mt_buf = jax.lax.cond(
              post_slot >= 0,
              lambda op: (
                  jax.lax.dynamic_update_index_in_dim(op[0], x_c.astype(dtype), post_slot, axis=0),
                  jax.lax.dynamic_update_index_in_dim(op[1], m_c, post_slot, axis=0),
              ),
              lambda op: op,
              (xt_buf, mt_buf),
          )
        return (x_c, m_c, ec_c, xt_buf, mt_buf), (m_next, ms_next, kl_n, vl_n, ck_n, cv_n)

      _scan_body = cfg.wrap_trunk_remat(_exec_body_general)
      (x_out, m_out, next_ec, x_buf, m_buf), (mamba_xs, ms_xs, kl_xs, vl_xs, ck_xs, cv_xs) = jax.lax.scan(
          _scan_body,
          (x_f32, m_stream, boundary.prev_engram_conv, x_taps0, m_taps0),
          (exec_idx_xs, phys_blk_xs, kv_grp_xs, write_idx_xs, pre_slot_xs, post_slot_xs, ctrl_params,
           mamba_prev_xs, mshift_prev_xs, kl_prev_xs, vl_prev_xs, ck_prev_xs, cv_prev_xs),
      )
      x_out_d = x_out.astype(dtype)
      x_taps = jnp.stack(
          [
              x_buf[tap_slot_map[(eb, "pre")]]
              if group_is_pre_attn[g]
              else (x_out_d if eb == end_exec else x_buf[tap_slot_map[(eb, "post")]])
              for g, eb in enumerate(cfg.kv_write_after_exec_blocks)
          ],
          axis=0,
      )
      m_taps = jnp.stack(
          [
              m_buf[tap_slot_map[(eb, "pre")]]
              if group_is_pre_attn[g]
              else (m_out if eb == end_exec else m_buf[tap_slot_map[(eb, "post")]])
              for g, eb in enumerate(cfg.kv_write_after_exec_blocks)
          ],
          axis=0,
      )

    apply_rope_g = jnp.array(
        [(g not in coda_grps) or cfg.coda_rope for g in range(n_g)], dtype=jnp.bool_
    )
    new_k_g, new_v_g, next_gck_g, next_gcv_g = self.glob_kv_vmap(
        x_taps,
        m_taps,
        ve_c,
        doc_pos_c,
        doc_ids_c,
        jnp.swapaxes(boundary.prev_glob_conv_k, 0, 1),
        jnp.swapaxes(boundary.prev_glob_conv_v, 0, 1),
        prev_conv_doc_ids,
        apply_rope_g,
    )
    new_k_glob = jnp.swapaxes(new_k_g, 0, 1)
    new_v_glob = jnp.swapaxes(new_v_g, 0, 1)
    if cfg.kv_hop_gamma < 1.0:
      g_h = cfg.kv_hop_gamma
      new_k_glob = g_h * new_k_glob + (1.0 - g_h) * jax.lax.stop_gradient(new_k_glob)
      new_v_glob = g_h * new_v_glob + (1.0 - g_h) * jax.lax.stop_gradient(new_v_glob)

    next_boundary = LoomV3TrunkBoundary(
        prev_loc_k=jnp.swapaxes(kl_xs, 0, 1),
        prev_loc_v=jnp.swapaxes(vl_xs, 0, 1),
        prev_conv_k=jnp.swapaxes(ck_xs, 0, 1),
        prev_conv_v=jnp.swapaxes(cv_xs, 0, 1),
        prev_glob_conv_k=jnp.swapaxes(next_gck_g, 0, 1),
        prev_glob_conv_v=jnp.swapaxes(next_gcv_g, 0, 1),
        prev_mamba=jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), mamba_xs),
        prev_m_shift=jnp.swapaxes(ms_xs, 0, 1),
        prev_engram_conv=next_ec,
        prev_loc_doc=doc_ids_c,
    )
    return x_out, m_out, new_k_glob, new_v_glob, next_boundary


def _loom_v4_trunk_fwd(
    trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg: LoomYAMv4Config
):
  trunk = LoomV4RecurrentTrunkStep(cfg, parent=None)
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size
  seq_len = m_chunks * w
  dtype = cfg.dtype
  n_g = cfg.n_global_kv_groups

  k_buf0 = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  v_buf0 = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  bnd0 = make_zero_v4_trunk_boundary(bsz, cfg)

  def _body(carry, xs):
    kb, vb, bnd = carry
    c, id_c, tok_c, e23_c, e2_c, doc_c, pos_c = xs
    x_c, m_c, nk, nv, next_bnd = trunk.apply(
        {"params": trunk_params}, id_c, tok_c, e23_c, e2_c, doc_c, pos_c, doc_glob_buf, bnd, kb, vb, c
    )
    kb = jax.lax.dynamic_update_slice(kb, nk, (0, 0, 0, c * w, 0))
    vb = jax.lax.dynamic_update_slice(vb, nv, (0, 0, 0, c * w, 0))
    return (kb, vb, next_bnd), (x_c, m_c, bnd)

  xs = (jnp.arange(m_chunks, dtype=jnp.int32), id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks)
  (k_buf, v_buf, _), (x_chunks, m_chunks_out, all_bnd_in) = jax.lax.scan(_body, (k_buf0, v_buf0, bnd0), xs)
  return (x_chunks, m_chunks_out, k_buf, v_buf), (
      trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, all_bnd_in, k_buf, v_buf
  )


def _loom_v4_trunk_bwd(cfg: LoomYAMv4Config, residuals, cotangents):
  trunk = LoomV4RecurrentTrunkStep(cfg, parent=None)
  (
      trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks,
      doc_chunks, pos_chunks, doc_glob_buf, all_bnd_in, k_buf, v_buf
  ) = residuals
  dx_chunks, dm_chunks, dk_init, dv_init = cotangents
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size
  n_g = cfg.n_global_kv_groups

  dp0 = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=jnp.float32), trunk_params)
  dk0 = dk_init.astype(jnp.float32)
  dv0 = dv_init.astype(jnp.float32)
  dbnd0 = make_zero_v4_trunk_boundary(bsz, cfg)
  dbnd0 = dbnd0._replace(prev_loc_doc=jnp.zeros_like(dbnd0.prev_loc_doc))

  def _rev(carry, xs):
    dp, dka, dva, dbnd_next = carry
    c, id_c, tok_c, e23_c, e2_c, doc_c, pos_c, bnd_c, dx_c, dm_c = xs
    dnk_f32 = jax.lax.dynamic_slice(dka, (0, 0, 0, c * w, 0), (bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim))
    dnv_f32 = jax.lax.dynamic_slice(dva, (0, 0, 0, c * w, 0), (bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim))

    def _one(p, tok, e23, e2, bnd_diff, kb, vb):
      bnd_full = bnd_diff._replace(prev_loc_doc=bnd_c.prev_loc_doc)
      x_o, m_o, nk_o, nv_o, nb_o = trunk.apply(
          {"params": p}, id_c, tok, e23, e2, doc_c, pos_c, doc_glob_buf, bnd_full, kb, vb, c
      )
      return x_o, m_o, nk_o, nv_o, nb_o._replace(prev_loc_doc=jnp.zeros((), dtype=jnp.float32))

    bnd_diff_in = bnd_c._replace(prev_loc_doc=jnp.zeros((), dtype=jnp.float32))
    dbnd_next_diff = dbnd_next._replace(prev_loc_doc=jnp.zeros((), dtype=jnp.float32))
    _, vjp_fn = jax.vjp(_one, trunk_params, tok_c, e23_c, e2_c, bnd_diff_in, k_buf, v_buf)
    dp_c, dtok_c, de23_c, de2_c, dbnd_c, dk_c, dv_c = vjp_fn(
        (dx_c, dm_c, dnk_f32.astype(k_buf.dtype), dnv_f32.astype(v_buf.dtype), dbnd_next_diff)
    )
    dp = jax.tree.map(lambda a, g: a + g.astype(jnp.float32), dp, dp_c)
    dka = dka + dk_c.astype(jnp.float32)
    dva = dva + dv_c.astype(jnp.float32)
    dbnd_c_full = dbnd_c._replace(prev_loc_doc=jnp.zeros_like(bnd_c.prev_loc_doc))
    return (dp, dka, dva, dbnd_c_full), (dtok_c, de23_c, de2_c)

  xs = (
      jnp.arange(m_chunks, dtype=jnp.int32), id_chunks, tok_chunks, e23_chunks, e2_chunks,
      doc_chunks, pos_chunks, all_bnd_in, dx_chunks, dm_chunks,
  )
  (dp, _, _, _), (dtok, de23, de2) = jax.lax.scan(_rev, (dp0, dk0, dv0, dbnd0), xs, reverse=True)
  dp = jax.tree.map(lambda g, p: g.astype(p.dtype), dp, trunk_params)
  return dp, None, dtok, de23, de2, None, None, None


@partial(jax.custom_vjp, nondiff_argnames=("cfg",))
def _run_loom_v4_trunk_custom_vjp(
    trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg: LoomYAMv4Config
):
  out, _ = _loom_v4_trunk_fwd(
      trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg
  )
  return out


_run_loom_v4_trunk_custom_vjp.defvjp(_loom_v4_trunk_fwd, _loom_v4_trunk_bwd)


# =============================================================================
# Top-Level Loom-YAM v4 Model
# =============================================================================
class LoomYAMv4Model(nn.Module):
  """Top-level Loom-YAM v4 model (Sinkless, Per-Layer Gated VE, Pure Post-Loop MQA, Scan Coda)."""

  cfg: LoomYAMv4Config

  def setup(self) -> None:
    cfg = self.cfg
    self.tok_emb = nn.Embed(
        num_embeddings=cfg.vocab_size,
        features=cfg.d_model,
        embedding_init=nn.initializers.normal(stddev=0.02),
        dtype=cfg.dtype,
        param_dtype=jnp.float32,
        name="tok_emb",
    )
    if cfg.donor_embed_dim > 0:
      self.donor_norm = RMSNorm(eps=cfg.rms_norm_eps, name="donor_norm")
      self.donor_proj = nn.Dense(
          cfg.d_model,
          use_bias=False,
          kernel_init=nn.initializers.zeros,
          dtype=cfg.dtype,
          param_dtype=jnp.float32,
          name="donor_proj",
      )
    self.trunk = LoomV4RecurrentTrunkStep(cfg, name="trunk")
    self.coda = LoomV4YOCOCoda(cfg, name="coda")

  def __call__(
      self,
      input_ids: jax.Array,
      targets: jax.Array | None = None,
      engram_23: jax.Array | None = None,
      engram_2: jax.Array | None = None,
      donor_embed: jax.Array | None = None,
      doc_ids: jax.Array | None = None,
      doc_positions: jax.Array | None = None,
      use_custom_vjp: bool | None = None,
  ):
    cfg = self.cfg
    bsz, seq_len = input_ids.shape
    w = cfg.chunk_size
    if seq_len % w != 0:
      raise ValueError(f"seq_len ({seq_len}) must be divisible by chunk_size ({w})")
    m_chunks = seq_len // w

    if doc_ids is None or doc_positions is None:
      doc_ids, doc_positions = make_doc_ids_and_positions(input_ids, cfg.eos_token_id)

    tok_emb = self.tok_emb(input_ids)
    if cfg.donor_embed_dim > 0:
      if donor_embed is None:
        donor_embed = jnp.zeros((bsz, seq_len, cfg.donor_embed_dim), dtype=cfg.dtype)
      tok_emb = tok_emb + self.donor_proj(self.donor_norm(donor_embed.astype(cfg.dtype)))

    id_chunks = input_ids.reshape(bsz, m_chunks, w).swapaxes(0, 1)
    tok_chunks = tok_emb.reshape(bsz, m_chunks, w, cfg.d_model).swapaxes(0, 1)
    doc_chunks = doc_ids.reshape(bsz, m_chunks, w).swapaxes(0, 1)
    pos_chunks = doc_positions.reshape(bsz, m_chunks, w).swapaxes(0, 1)

    if cfg.use_external_engram:
      e23 = (
          jnp.zeros((bsz, seq_len, cfg.external_engram_dim_23), dtype=cfg.dtype)
          if engram_23 is None
          else engram_23.astype(cfg.dtype)
      )
      if engram_2 is not None:
        e2 = engram_2.astype(cfg.dtype)
      elif engram_23 is not None and e23.shape[-1] >= cfg.external_engram_dim_2:
        e2 = e23[..., : cfg.external_engram_dim_2]
      else:
        e2 = jnp.zeros((bsz, seq_len, cfg.external_engram_dim_2), dtype=cfg.dtype)
      e23_chunks = e23.reshape(bsz, m_chunks, w, cfg.external_engram_dim_23).swapaxes(0, 1)
      e2_chunks = e2.reshape(bsz, m_chunks, w, cfg.external_engram_dim_2).swapaxes(0, 1)
    else:
      e23_chunks = None
      e2_chunks = None

    if self.is_initializing():
      bnd0 = make_zero_v4_trunk_boundary(bsz, cfg)
      k_buf0 = jnp.zeros((bsz, cfg.n_global_kv_groups, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      v_buf0 = jnp.zeros((bsz, cfg.n_global_kv_groups, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      x0, m0, nk0, nv0, _ = self.trunk(
          id_chunks[0],
          tok_chunks[0],
          e23_chunks[0] if e23_chunks is not None else None,
          e2_chunks[0] if e2_chunks is not None else None,
          doc_chunks[0],
          pos_chunks[0],
          doc_ids,
          bnd0,
          k_buf0,
          v_buf0,
          jnp.array(0, dtype=jnp.int32),
      )
      x_chunks = jnp.broadcast_to(x0[None, ...], (m_chunks, bsz, w, cfg.d_model))
      m_chunks_out = jnp.broadcast_to(m0[None, ...], (m_chunks, bsz, w, cfg.loom_d_k, cfg.head_dim))
      k_buf = jax.lax.dynamic_update_slice(k_buf0, nk0, (0, 0, 0, 0, 0))
      v_buf = jax.lax.dynamic_update_slice(v_buf0, nv0, (0, 0, 0, 0, 0))
    else:
      trunk_params = self.variables["params"]["trunk"]
      do_cvjp = cfg.should_use_custom_vjp_scan if use_custom_vjp is None else bool(use_custom_vjp)
      if do_cvjp:
        x_chunks, m_chunks_out, k_buf, v_buf = _run_loom_v4_trunk_custom_vjp(
            trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_ids, cfg
        )
      else:
        (x_chunks, m_chunks_out, k_buf, v_buf), _ = _loom_v4_trunk_fwd(
            trunk_params, id_chunks, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_ids, cfg
        )

    hidden = self.coda(x_chunks, m_chunks_out, k_buf, v_buf, doc_chunks, pos_chunks, doc_ids)

    if cfg.tie_embeddings:
      lm_w = self.variables["params"]["tok_emb"]["embedding"]
    else:
      lm_w = self.variables["params"]["coda"]["lm_head"]["kernel"].T

    if targets is not None:
      loss_mask = (
          (input_ids != cfg.eos_token_id).astype(jnp.float32)
          if cfg.eos_token_id is not None
          else None
      )
      return chunked_linear_cross_entropy(hidden, lm_w, targets, chunk_size=w, token_mask=loss_mask)
    return jnp.einsum("btd,vd->btv", hidden, lm_w.astype(hidden.dtype), preferred_element_type=jnp.float32)


# =============================================================================
# Coupled Pass Initialization, Parameter Audit & Muon/AdamW Optimizer
# =============================================================================
def init_coupled_v4_params(
    params: dict[str, Any],
    cfg: LoomYAMv4Config,
    static_port_noise_std: float = 0.02,
    rng_key: jax.Array | None = None,
) -> dict[str, Any]:
  """Couple per-pass `exec_ctrls` initial weights to Pass 0 of each physical block (MiMiMo rule)."""
  if rng_key is None:
    rng_key = jax.random.PRNGKey(2026)

  first_exec_of_phys: dict[int, int] = {}
  for e_idx, phys_b in enumerate(cfg.trunk_block_schedule):
    if phys_b not in first_exec_of_phys:
      first_exec_of_phys[phys_b] = e_idx
  src_idx = jnp.array([first_exec_of_phys[b] for b in cfg.trunk_block_schedule], dtype=jnp.int32)
  is_later_pass = jnp.array(
      [e_idx != first_exec_of_phys[b] for e_idx, b in enumerate(cfg.trunk_block_schedule)],
      dtype=jnp.bool_,
  )

  def _copy_leaf(path, arr):
    nonlocal rng_key
    out = arr[src_idx]
    key_str = "/".join(str(getattr(p, "key", p)) for p in path)
    if static_port_noise_std > 0.0 and "static_ports" in key_str:
      rng_key, sub = jax.random.split(rng_key)
      noise = jax.random.normal(sub, out.shape, dtype=out.dtype) * static_port_noise_std
      mask = is_later_pass.reshape((out.shape[0],) + (1,) * (out.ndim - 1))
      out = out + jnp.where(mask, noise, 0.0)
    return out

  new_params = jax.tree.map(lambda x: x, params)
  new_params["trunk"] = dict(new_params["trunk"])
  new_params["trunk"]["exec_ctrls"] = jax.tree_util.tree_map_with_path(
      _copy_leaf, new_params["trunk"]["exec_ctrls"]
  )
  return new_params


def count_v4_parameters(params: dict[str, Any]) -> dict[str, int]:
  """Detailed parameter breakdown separating dense backbone from sparse lookup tables (`tok_emb`, `lm_head`, `ve_tables`)."""
  def _sz(tree) -> int:
    return int(sum(int(x.size) for x in jax.tree.leaves(tree)))

  trunk = params.get("trunk", {})
  coda = params.get("coda", {})
  out = {
      "tok_emb": _sz(params.get("tok_emb", {})),
      "donor_embed_proj": _sz(params.get("donor_proj", {})) + _sz(params.get("donor_norm", {})),
      "ve_tables_sparse": _sz(trunk.get("ve_tables", {})),
      "trunk_cores_tied": _sz(trunk.get("trunk_cores", {})),
      "exec_ctrls_per_pass": _sz(trunk.get("exec_ctrls", {})),
      "glob_kv_writers": _sz(trunk.get("glob_kv_writers", {})),
      "ext_engram": _sz(trunk.get("ext_engram", {})),
      "coda_layers": _sz(coda.get("coda_layers", {})) + _sz(coda.get("final_norm", {})),
      "lm_head": _sz(coda.get("lm_head", {})),
  }
  out["total"] = _sz(params)
  out["dense_non_lookup"] = out["total"] - out["tok_emb"] - out["lm_head"] - out["ve_tables_sparse"]
  return out


def _classify_v4_param_path(path: tuple[Any, ...], leaf: Any) -> str:
  """Layout-invariant Muon vs AdamW classifier (keeps `ve_tables`, 1-2 col VE gates, norms & embeds on AdamW)."""
  keys = [str(getattr(p, "key", p)) for p in path]
  name = "/".join(keys)
  leaf_key = keys[-1] if keys else ""
  parent_key = keys[-2] if len(keys) >= 2 else ""

  if any(
      tok in name
      for tok in (
          "tok_emb", "lm_head", "ve_tables",
          "w_ve_gate_loc", "w_ve_gate_glob",
          "m_init_scale", "post_mamba_", "post_mffn_", "post_attn_", "post_affn_", "post_ffn_",
          "q_m_scale_logit", "k_m_scale_logit",
          "static_ports", "static_gate_logits",
          "a_log", "dt_bias", "d_skip", "rope_angles", "x_mimo", "b_bias", "c_bias",
      )
  ):
    return "adamw_no_wd"
  if leaf_key in ("bias", "scale") or leaf_key.startswith("conv_") or "norm" in parent_key:
    return "adamw_no_wd"
  if leaf_key == "kernel" and leaf.ndim >= 2 and min(leaf.shape[-2], leaf.shape[-1]) >= 2:
    return "muon"
  return "adamw_no_wd"


def build_v4_optimizer(params: Any, train_cfg: TrainConfig) -> optax.GradientTransformation:
  """Create layout-invariant Muon (WD=0.05 recommended) + no-WD AdamW optimizer for Loom-YAM v4."""
  import inspect

  muon_sched = make_wsd_schedule(
      peak_lr=train_cfg.muon_lr,
      total_steps=train_cfg.total_steps,
      warmup_steps=train_cfg.warmup_steps,
      decay_steps=train_cfg.decay_steps,
      min_lr_ratio=train_cfg.min_lr_ratio,
  )
  adamw_sched = make_wsd_schedule(
      peak_lr=train_cfg.adamw_lr,
      total_steps=train_cfg.total_steps,
      warmup_steps=train_cfg.warmup_steps,
      decay_steps=train_cfg.decay_steps,
      min_lr_ratio=train_cfg.min_lr_ratio,
  )

  labels = jax.tree_util.tree_map_with_path(_classify_v4_param_path, params)
  muon_fn = optax.contrib.muon
  muon_sig = inspect.signature(muon_fn).parameters
  muon_kwargs: dict[str, Any] = {
      "learning_rate": muon_sched,
      "weight_decay": train_cfg.muon_weight_decay,
  }
  if "consistent_rms" in muon_sig:
    muon_kwargs["consistent_rms"] = train_cfg.muon_consistent_rms
  if "muon_weight_dimension_numbers" in muon_sig:
    muon_kwargs["muon_weight_dimension_numbers"] = _muon_dim_numbers

  transforms = {
      "muon": muon_fn(**muon_kwargs),
      "adamw_no_wd": optax.adamw(
          learning_rate=adamw_sched,
          b1=0.9,
          b2=0.95,
          eps=1e-8,
          weight_decay=0.0,
      ),
  }
  return optax.chain(
      optax.clip_by_global_norm(train_cfg.grad_clip_norm),
      optax.multi_transform(transforms, labels),
  )


def _v4_valid_token_count(input_ids: jax.Array, eos_token_id: int | None) -> jax.Array:
  """Denominator for the model's loss: an EOS input, not an EOS target, is masked."""
  if eos_token_id is None:
    return jnp.asarray(input_ids.size, dtype=jnp.int32)
  return jnp.sum(input_ids != eos_token_id, dtype=jnp.int32)


def v4_window_loss(losses_and_counts: list[tuple[float, int]]) -> tuple[float, int]:
  """Combine host-side train or eval step means across a reporting window."""
  valid_tokens = sum(n for _, n in losses_and_counts)
  return sum(loss * n for loss, n in losses_and_counts) / max(valid_tokens, 1), valid_tokens


def init_loom_v4_train_state(
    model_cfg: LoomYAMv4Config,
    train_cfg: TrainConfig,
    mesh: Mesh,
    couple_passes: bool = True,
):
  """Initialize FP32 master params (MiMiMo coupled passes) + Muon/AdamW ZeRO-1 state."""
  model = LoomYAMv4Model(model_cfg)
  rng_init, rng_couple = jax.random.split(jax.random.PRNGKey(train_cfg.seed))
  dummy_ids = jnp.zeros((1, model_cfg.chunk_size), dtype=jnp.int32)
  param_shapes = jax.eval_shape(model.init, rng_init, dummy_ids)["params"]
  optimizer = build_v4_optimizer(param_shapes, train_cfg)
  opt_shapes = jax.eval_shape(optimizer.init, param_shapes)

  param_shardings = make_zero1_sharding_for_tree(param_shapes, mesh)
  opt_shardings = make_zero1_sharding_for_tree(opt_shapes, mesh)
  step_sharding = NamedSharding(mesh, P())

  @jax.jit(out_shardings=(step_sharding, param_shardings, opt_shardings))
  def _init(k_init, k_coup):
    p = model.init(k_init, dummy_ids)["params"]
    if couple_passes:
      p = init_coupled_v4_params(p, model_cfg, rng_key=k_coup)
    o = optimizer.init(p)
    return jnp.array(0, dtype=jnp.int32), p, o

  step, params, opt_state = _init(rng_init, rng_couple)
  return (step, params, opt_state), optimizer, (step_sharding, param_shardings, opt_shardings)


def make_loom_v4_train_step(
    model_cfg: LoomYAMv4Config,
    train_cfg: TrainConfig,
    optimizer: optax.GradientTransformation,
    mesh: Mesh,
    state_shardings: tuple[Any, Any, Any],
    use_donor_inputs: bool = False,
):
  """Explicit `shard_map` ZeRO-1 training step for Loom-YAM v4 (TPU v5e-8 & CUDA GPU)."""
  step_sharding, param_shardings, opt_shardings = state_shardings
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  donor_sharding = NamedSharding(mesh, P(None, "data", None, None))
  n_devices = mesh.size
  grad_out_specs = jax.tree.map(lambda s: s.spec, param_shardings)
  model = LoomYAMv4Model(model_cfg)

  loss_scale = 1024.0 if model_cfg.dtype == jnp.float16 else 1.0
  inv_loss_scale = jnp.asarray(1.0 / loss_scale, dtype=jnp.float32)

  def _reduce_scatter_leaf(g: jax.Array, pspec: P, count: jax.Array) -> jax.Array:
    g_f32 = g.astype(jnp.float32)
    if loss_scale != 1.0:
      g_f32 = g_f32 * inv_loss_scale
    g_f32 = g_f32 * count
    if n_devices == 1:
      return g_f32
    spec_tuple = tuple(pspec)
    if "data" in spec_tuple:
      return jax.lax.psum_scatter(
          g_f32, "data", scatter_dimension=spec_tuple.index("data"), tiled=True
      )
    return jax.lax.psum(g_f32, "data")

  def _zero_sharded_leaf(p: jax.Array, pspec: P) -> jax.Array:
    shape = list(p.shape)
    spec_tuple = tuple(pspec)
    if n_devices > 1 and "data" in spec_tuple:
      ax = spec_tuple.index("data")
      shape[ax] = shape[ax] // n_devices
    return jnp.zeros(tuple(shape), dtype=jnp.float32)

  batch_specs = (
      (P(None, "data", None), P(None, "data", None), P(None, "data", None, None), P(None, "data", None, None))
      if use_donor_inputs
      else (P(None, "data", None), P(None, "data", None))
  )

  def _run_step(step, params_fp32, opt_state, *batch_args):
    params_compute = jax.tree.map(
        lambda x: jax.lax.with_sharding_constraint(
            x.astype(jnp.float32 if x.size <= 65_536 else model_cfg.dtype), replicated
        ),
        params_fp32,
    )
    params_in_specs = jax.tree.map(lambda _: P(), params_fp32)

    def _local_microbatch_loop(p_comp, *local_args):
      def _loss_fn(p, *mb_args):
        if use_donor_inputs:
          xb, yb, deb, e23b = mb_args
          raw_loss = model.apply(
              {"params": p},
              xb,
              targets=yb,
              engram_23=e23b if model_cfg.use_external_engram else None,
              engram_2=None,
              donor_embed=deb if model_cfg.donor_embed_dim > 0 else None,
          )
        else:
          xb, yb = mb_args
          raw_loss = model.apply({"params": p}, xb, targets=yb)
        return raw_loss * jnp.asarray(loss_scale, dtype=jnp.float32), raw_loss

      def _microbatch(*mb_args):
        count = _v4_valid_token_count(mb_args[0], model_cfg.eos_token_id)
        (_, loss), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p_comp, *mb_args)
        g_sharded = jax.tree.map(lambda g, spec: _reduce_scatter_leaf(g, spec, count), grads, grad_out_specs)
        return g_sharded, loss * count, count

      if train_cfg.grad_accum_steps == 1:
        g_sum, loss_sum, count = _microbatch(*(a[0] for a in local_args))
      else:
        def _accum_body(carry, batch_slice):
          return jax.tree.map(jnp.add, carry, _microbatch(*batch_slice)), None

        g_init = jax.tree.map(_zero_sharded_leaf, p_comp, grad_out_specs)
        init = (g_init, jnp.zeros((), jnp.float32), jnp.zeros((), jnp.int32))
        (g_sum, loss_sum, count), _ = jax.lax.scan(_accum_body, init, local_args)
      if n_devices > 1:
        loss_sum, count = jax.lax.psum((loss_sum, count), "data")
      denom = jnp.maximum(count, 1)
      return jax.tree.map(lambda g: g / denom, g_sum), loss_sum / denom, count

    grads_sharded, loss, count = _run_shard_map(
        _local_microbatch_loop,
        mesh=mesh,
        in_specs=(params_in_specs, *batch_specs),
        out_specs=(grad_out_specs, P(), P()),
    )(params_compute, *batch_args)

    sq_norm = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in jax.tree.leaves(grads_sharded))
    grad_norm = jnp.sqrt(sq_norm + 1e-30)
    updates, new_opt_state = optimizer.update(grads_sharded, opt_state, params_fp32)
    new_params = optax.apply_updates(params_fp32, updates)
    return step + 1, new_params, new_opt_state, {"loss": loss, "grad_norm": grad_norm, "valid_tokens": count}

  if use_donor_inputs:
    def _step(step, params_fp32, opt_state, input_ids, targets, donor_embeds, engram_23):
      return _run_step(step, params_fp32, opt_state, input_ids, targets, donor_embeds, engram_23)

    in_shardings = (
        step_sharding, param_shardings, opt_shardings,
        batch_sharding, batch_sharding, donor_sharding, donor_sharding,
    )
  else:
    def _step(step, params_fp32, opt_state, input_ids, targets):
      return _run_step(step, params_fp32, opt_state, input_ids, targets)

    in_shardings = (
        step_sharding, param_shardings, opt_shardings,
        batch_sharding, batch_sharding,
    )

  return jax.jit(
      _step,
      in_shardings=in_shardings,
      out_shardings=(step_sharding, param_shardings, opt_shardings, replicated),
      donate_argnums=(1, 2),
  )


def make_loom_v4_eval_step(
    cfg: LoomYAMv4Config, mesh: Mesh, param_shardings: Any, use_donor_inputs: bool = False
):
  """Return the global mean loss and its valid-token count for one eval batch."""
  model = LoomYAMv4Model(cfg)
  replicated = NamedSharding(mesh, P())
  params_in_specs = jax.tree.map(lambda _: P(), param_shardings)
  batch_specs = (P("data", None), P("data", None))
  if use_donor_inputs:
    batch_specs += (P("data", None, None), P("data", None, None))

  def _local(p, x, y, *donor_inputs):
    kwargs = {}
    if use_donor_inputs:
      de, e23 = donor_inputs
      kwargs = dict(
          engram_23=e23 if cfg.use_external_engram else None,
          donor_embed=de if cfg.donor_embed_dim > 0 else None,
      )
    loss = model.apply({"params": p}, x, targets=y, **kwargs)
    count = _v4_valid_token_count(x, cfg.eos_token_id)
    if mesh.size > 1:
      loss_sum, count = jax.lax.psum((loss * count, count), "data")
      loss = loss_sum / jnp.maximum(count, 1)
    return loss, count

  eval_shards = _run_shard_map(_local, mesh, (params_in_specs, *batch_specs), (P(), P()))

  def _eval(params_fp32, *batch):
    p_comp = jax.tree.map(
        lambda x: jax.lax.with_sharding_constraint(
            x.astype(jnp.float32 if x.size <= 65_536 else cfg.dtype), replicated
        ),
        params_fp32,
    )
    return eval_shards(p_comp, *batch)

  return jax.jit(
      _eval,
      in_shardings=(param_shardings, *(NamedSharding(mesh, s) for s in batch_specs)),
      out_shardings=(replicated, replicated),
  )


def create_v4_train_state(
    rng: jax.Array,
    model_cfg: LoomYAMv4Config,
    train_cfg: TrainConfig,
    couple_passes: bool = True,
):
  """Single-device helper for quick CPU/unit-test training checks."""
  model = LoomYAMv4Model(model_cfg)
  dummy_ids = jnp.zeros((1, model_cfg.chunk_size), dtype=jnp.int32)
  k1, k2 = jax.random.split(rng)
  params = jax.jit(lambda k, x: model.init(k, x)["params"])(k1, dummy_ids)
  if couple_passes:
    params = init_coupled_v4_params(params, model_cfg, rng_key=k2)
  tx = build_v4_optimizer(params, train_cfg)
  opt_state = tx.init(params)
  return model, tx, params, opt_state


def make_v4_train_step(
    model: LoomYAMv4Model,
    tx: optax.GradientTransformation,
    train_cfg: TrainConfig,
):
  """Single-device jitted micro-batch train step for CPU/unit-test checks."""
  grad_accum = train_cfg.grad_accum_steps

  def _loss_fn(p, x_mb, y_mb, e23_mb, e2_mb, d_mb):
    return model.apply(
        {"params": p}, x_mb, targets=y_mb, engram_23=e23_mb, engram_2=e2_mb, donor_embed=d_mb
    )

  grad_fn = jax.value_and_grad(_loss_fn)

  @jax.jit
  def train_step(params, opt_state, batch):
    x_all = batch["input_ids"]
    y_all = batch["targets"]
    count = _v4_valid_token_count(x_all, model.cfg.eos_token_id)
    e23_all = batch.get("engram_23")
    e2_all = batch.get("engram_2")
    donor_all = batch.get("donor_embed")

    if grad_accum == 1:
      loss, grads = grad_fn(params, x_all, y_all, e23_all, e2_all, donor_all)
    else:
      mb = x_all.shape[0] // grad_accum
      def _r(a):
        return None if a is None else a.reshape((grad_accum, mb) + a.shape[1:])
      g0 = jax.tree.map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), params)
      def _mb_body(carry, xs):
        l_acc, g_acc = carry
        xb, yb, e23b, e2b, db = xs
        l_i, g_i = grad_fn(params, xb, yb, e23b, e2b, db)
        n_i = _v4_valid_token_count(xb, model.cfg.eos_token_id)
        return (l_acc + l_i * n_i, jax.tree.map(lambda a, b: a + b.astype(jnp.float32) * n_i, g_acc, g_i)), None
      (l_sum, g_sum), _ = jax.lax.scan(
          _mb_body,
          (jnp.array(0.0, dtype=jnp.float32), g0),
          (_r(x_all), _r(y_all), _r(e23_all), _r(e2_all), _r(donor_all)),
      )
      denom = jnp.maximum(count, 1)
      loss = l_sum / denom
      grads = jax.tree.map(lambda g, p: (g / denom).astype(p.dtype), g_sum, params)

    grad_norm = optax.global_norm(grads)
    updates, new_opt = tx.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt, {"loss": loss, "grad_norm": grad_norm, "valid_tokens": count}

  return train_step
