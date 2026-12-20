"""Loom-YAM v3: 2-Layer Hybrid Blocks (Mamba-3 + Loom-Attn), K-Pass Looped Trunk,
Decoupled Local SWA GQA + 6-Group Shared Global MQA (No TPA), Pure YOCO Coda,
Depth-Scaled Sandwich Norm, and Exact 4-Point Document-Boundary Isolation.

Key v3 architectural upgrades (driven by v2 step_006000, LoomPythia-2.8B causal depth,
MiMiMo arXiv:2612.13385, Universal YOCO arXiv:2604.01220, and Quark-150M):
  1. 2-layer Trunk Blocks (`1 Mamba-3 + 1 Loom-Attn`, 50/50 split): replaces v2's
     parallel-collapsed `Attn0 -> Attn1` trunk pairs with strongly serial `Mamba-3 -> Attn`.
  2. Early K-Pass Looped Core (`B0` Prologue -> ExternalEngram@L02 -> `(B1, B2, B3) x K`
     -> 4-layer Pure YOCO Global Cross-Attn Coda `B4, B5`): default `K=4` gives 12 physical
     layers / 30 effective layers.
  3. Per-pass control matrices (`loom_ctrl_rank = 128`) & execution-indexed Depth-Scaled
     Sandwich Norms (`<5%` untied routing/norm params, initialized coupled to Pass 0 per
     MiMiMo's from-scratch rule) while keeping >95% of heavy Mamba/Attn/FFN matmuls tied.
  4. Decoupled Local SWA-256 GQA (`n_kv_heads = 2`) + 6-Group Global MQA (`n_global_kv_heads = 1`,
     zero TPA -> exact `3.00 KiB/tok` BF16 / `1.50 KiB/tok` FP8 and 2.0x lower decode KV bandwidth!):
       - `g0..g3` (tapped at `exec_blk = 0, 3, 6, 9`): 1 dedicated MQA global cache per Trunk block `B0..B3`.
       - `g4, g5` (both tapped at Trunk exit `exec_blk = 12`): tied 2-layer YOCO Coda groups
         (`(4, 4, 5, 5)`), keeping Coda 100% parallel and YOCO prefill early-exit intact.
     Trunk layers keep per-pass local SWA-256 GQA (`O(W)` constant cache) merged via Joint-Softmax.
  5. FP32 Dual Residual Streams (`x` and `M`, `loom_d_k = 16` = 4x `d_model`) + Execution-Indexed
     Depth-Scaled Sandwich Norm + Pre-`MRead` Frobenius RMSNorm + Pre-Add Bounded `2*sigmoid`
     RoPE Scaler + Exact LSE Sink + One-Sided ReLU XSA+ (`attn_xsa_mode = "xsa_relu"`).
  6. Exact 4-Point Document-Boundary Isolation (`doc_ids`): isolates packed documents across
     (1) SWA-256 & Global MQA masks, (2) per-doc RoPE positions, (3) Mamba-3 SSM & rotary phase,
     and (4) `LoomMShift` & 4-tap causal convs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Any, Literal, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from yam.attention import _NEG_INF, _masked_sdpa_with_lse
from yam.config import TrainConfig, YAMConfig
from yam.loom_v2 import LoomPortGenerator, loom_mread
from yam.mamba3 import Mamba3Mixer, Mamba3State, _apply_mamba3_rope, make_zero_mamba3_state
from yam.model import chunked_linear_cross_entropy
from yam.nn_ops import (
    RMSNorm,
    apply_partial_rope,
    causal_conv1d_short,
    identity_conv_init,
)
from yam.optim import _muon_dim_numbers, make_wsd_schedule
from yam.train import _run_shard_map, make_zero1_sharding_for_tree


# =============================================================================
# Configuration
# =============================================================================
@dataclass(frozen=True)
class LoomYAMv3Config:
  """Configuration for Loom-YAM v3 (Kaggle TPU v5e-8 & GCP v6e ready)."""

  vocab_size: int = 50_304
  seq_len: int = 2048
  chunk_size: int = 256  # M = 8 chunks at T = 2048 (2x less scan HBM than v2 W=128)

  d_model: int = 512
  d_ff: int = 1792  # 14 x 128 (0% TPU v5e MXU padding)

  # Physical topology:
  #   - 4 physical trunk blocks (B0 Prologue + B1, B2, B3 Looped Core), 2 layers/block (Mamba-3 + Attn)
  #   - 4 physical YOCO Coda layers (B4, B5 = 4 pure Global Cross-Attn layers, no Mamba-3)
  #   Total = 12 physical layers; with K=4 loops -> 13*2 + 4 = 30 effective layers!
  n_trunk_blocks: int = 4
  trunk_block_schedule: tuple[int, ...] = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)
  n_coda_layers: int = 4

  # 6-Group Shared Global MQA (`n_global_kv_heads = 1`, zero TPA -> 3.0 KiB/tok BF16, 2x faster decode!):
  #   - g0..g3 (tapped at exec_blk = 0, 3, 6, 9) -> 1 dedicated MQA cache per physical Trunk block B0..B3
  #   - g4, g5 (both tapped at Trunk exit exec_blk = 12) -> tied 2-layer YOCO Coda groups: (Coda0,1 -> g4; Coda2,3 -> g5)
  #   Trunk layers keep local SWA-256 GQA (`n_kv_heads = 2`) so local information flows freely!
  n_global_kv_groups: int = 6
  trunk_kv_group_of_block: tuple[int, ...] = (0, 1, 2, 3)
  kv_write_after_exec_blocks: tuple[int, ...] = (0, 3, 6, 9, 12, 12)
  coda_kv_group_of_layer: tuple[int, ...] = (4, 4, 5, 5)

  # Loom dual-stream parameters (`d_k=16` -> `16x128 = 2048 = 4x d_model`, exact `d_k/n_heads = 2.0` of vanilla LoomPythia!)
  loom_d_k: int = 16
  loom_ctrl_rank: int = 128  # Per-pass untied control bottleneck (exact 1x v5e MXU tile)
  loom_dyn_gate_init_bias: float = -2.0
  loom_mshift_at_block_start: bool = True

  # Mamba-3 MIMO (headdim == head_dim == 128)
  mamba3_d_state: int = 64
  mamba3_expand: int = 2
  mamba3_headdim: int = 128
  mamba3_ngroups: int = 1
  mamba3_mimo_rank: int = 4
  mamba3_rope_fraction: float = 0.5
  mamba3_chunk_size: int = 64
  mamba3_outproj_norm: bool = True

  # Attention: local SWA-256 keeps GQA (`n_kv_heads=2`), Global KV uses MQA (`n_global_kv_heads=1` x 6 groups = 3.0 KiB/tok BF16)
  n_heads: int = 8
  n_kv_heads: int = 2
  n_global_kv_heads: int = 1
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10_000.0
  # Trunk Q, K_loc, and Trunk global KV groups (g0..g3) ALWAYS share matched partial RoPE
  # because Trunk SWA & Global MQA share Q in Joint-Softmax. Only YOCO Coda groups (g4, g5) can toggle NoPE.
  coda_rope: bool = True
  # Attention Exclusive Self-Attention mode:
  #   - "none"     : disabled
  #   - "xsa"      : vanilla XSA (y - <y, v_hat> v_hat, arXiv:2603.09078)
  #   - "xsa_relu" : one-sided ReLU XSA+ (y - relu(<y, v_hat>) v_hat, strips positive self-copy while preserving -v wipe-out)
  attn_xsa_mode: Literal["none", "xsa", "xsa_relu"] = "xsa_relu"
  kv_conv_kernel: int = 4
  kv_hop_gamma: float = 1.0

  # FFN -> M bridge (per-branch smooth SwiGLU softcap `cap * tanh(z / cap)` on both gate & up before multiply)
  ffn_m_writes: int = 4
  ffn_act_cap: float = 8.0

  # Two-branch noise-aware External Engram injection (after Prologue B0 -> Layer 2!)
  use_external_engram: bool = True
  external_engram_after_exec_block: int = 0  # Fires right after Prologue B0, before Loop Pass 1
  external_engram_dim_23: int = 2048
  external_engram_dim_2: int = 1024
  external_engram_m_writes: int = 4
  external_engram_conv_kernel: int = 4
  donor_embed_dim: int = 0

  # Document-boundary isolation (None = disabled / single-doc; int = reset on eos_token_id)
  eos_token_id: int | None = None

  # TPU / Runtime execution knobs (zero weight or checkpoint-signature changes!):
  #   - attn_backend: "auto" -> Pallas Splash Attention on TPU when shapes align to 128, else "naive".
  #   - remat_trunk_blocks: "auto" -> False under Splash (kills 5x->4x double-remat!), True under naive.
  #   - m_stream_dtype: "auto" -> cfg.dtype (BF16 on TPU halves Loom M HBM traffic while norms/adds stay FP32).
  attn_backend: Literal["auto", "splash", "naive"] = "auto"
  splash_block_size: int = 128
  splash_interpret: bool = False
  remat_trunk_blocks: Literal["auto", "always", "never"] = "auto"
  m_stream_dtype: Literal["auto", "float32", "bfloat16"] = "auto"

  tie_embeddings: bool = True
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
      raise ValueError(f"Unknown attn_xsa_mode={self.attn_xsa_mode!r}; expected 'none', 'xsa', or 'xsa_relu'")
    if self.attn_backend not in ("auto", "splash", "naive"):
      raise ValueError(f"Unknown attn_backend={self.attn_backend!r}; expected 'auto', 'splash', or 'naive'")
    if self.remat_trunk_blocks not in ("auto", "always", "never"):
      raise ValueError(
          f"Unknown remat_trunk_blocks={self.remat_trunk_blocks!r}; expected 'auto', 'always', or 'never'"
      )
    if self.m_stream_dtype not in ("auto", "float32", "bfloat16"):
      raise ValueError(
          f"Unknown m_stream_dtype={self.m_stream_dtype!r}; expected 'auto', 'float32', or 'bfloat16'"
      )
    if self.splash_block_size <= 0 or (self.splash_block_size % 128 != 0):
      raise ValueError(f"splash_block_size ({self.splash_block_size}) must be a positive multiple of 128")
    if not self.trunk_block_schedule:
      raise ValueError("trunk_block_schedule must be non-empty")
    for b in self.trunk_block_schedule:
      if not (0 <= b < self.n_trunk_blocks):
        raise ValueError(f"trunk_block_schedule block {b} out of [0, {self.n_trunk_blocks})")
    if set(self.trunk_block_schedule) != set(range(self.n_trunk_blocks)):
      raise ValueError(
          f"trunk_block_schedule {self.trunk_block_schedule} must visit every trunk block 0..{self.n_trunk_blocks - 1}"
      )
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
      raise ValueError(
          f"coda_rope=False requires coda_kv_group_of_layer={self.coda_kv_group_of_layer} not to overlap with "
          f"trunk_kv_group_of_block={self.trunk_kv_group_of_block} (Trunk SWA and Global share Q and must share RoPE)"
      )
    if self.use_external_engram and not (0 <= self.external_engram_after_exec_block < n_eb):
      raise ValueError(
          f"external_engram_after_exec_block={self.external_engram_after_exec_block} out of [0, {n_eb})"
      )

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
    """Return True if Pallas Splash Attention should run for `(q_len, kv_len)`."""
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
    if self.remat_trunk_blocks == "always":
      return True
    if self.remat_trunk_blocks == "never":
      return False
    # Under Splash Attention, chunk activations fit easily without double-remat (4x vs 5x compute).
    # Under naive materialized SDPA, keep inner block remat so 16 GiB TPU v5e chips never OOM.
    return not self.trunk_uses_splash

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
        n_heads=self.n_heads,
        n_kv_heads=self.n_kv_heads,
        head_dim=self.head_dim,
        d_ff=self.d_ff,
        dtype_str=self.dtype_str,
    )

  @classmethod
  def tiny_test(cls, **overrides) -> "LoomYAMv3Config":
    """Tiny fast config exercising K=4 loops, 6-group MQA Global + GQA-2 SWA, and 2-group YOCO Coda."""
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
        kv_write_after_exec_blocks=(0, 3, 6, 9, 12, 12),
        coda_kv_group_of_layer=(4, 4, 5, 5),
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
        use_external_engram=True,
        external_engram_after_exec_block=0,
        external_engram_dim_23=64,
        external_engram_dim_2=32,
        external_engram_m_writes=2,
        dtype_str="float32",
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def small_100m(cls, **overrides) -> "LoomYAMv3Config":
    """Kaggle TPU v5e-8 toy v3 preset (~90M params, 12 physical / 30 eff. layers, K=4, 6xMQA Global + GQA-2 SWA)."""
    defaults = dict(
        vocab_size=50_304,
        seq_len=2048,
        chunk_size=256,
        d_model=512,
        d_ff=1792,
        n_trunk_blocks=4,
        trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3),
        n_coda_layers=4,
        n_global_kv_groups=6,
        trunk_kv_group_of_block=(0, 1, 2, 3),
        kv_write_after_exec_blocks=(0, 3, 6, 9, 12, 12),
        coda_kv_group_of_layer=(4, 4, 5, 5),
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
        use_external_engram=True,
        external_engram_after_exec_block=0,
        external_engram_dim_23=2048,
        external_engram_dim_2=1024,
        external_engram_m_writes=4,
        dtype_str="bfloat16",
    )
    defaults.update(overrides)
    return cls(**defaults)


# =============================================================================
# Document-Boundary Helpers & FP32 Depth-Scaled Sandwich Norm Primitives
# =============================================================================
def make_doc_ids_and_positions(
    input_ids: jax.Array,
    eos_token_id: int | None,
) -> tuple[jax.Array, jax.Array]:
  """Derive packed-document IDs `[B, T]` and per-document RoPE positions `[B, T]`.

  `<EOS>` remains the final token of document `d`, and the immediately following
  token starts document `d + 1` at `position = 0`.
  """
  bsz, t_len = input_ids.shape
  if eos_token_id is None:
    doc_ids = jnp.zeros((bsz, t_len), dtype=jnp.int32)
    doc_pos = jnp.broadcast_to(jnp.arange(t_len, dtype=jnp.int32)[None, :], (bsz, t_len))
    return doc_ids, doc_pos

  is_new = jnp.concatenate(
      [jnp.zeros((bsz, 1), dtype=jnp.bool_), input_ids[:, :-1] == eos_token_id], axis=1
  )
  doc_ids = jnp.cumsum(is_new.astype(jnp.int32), axis=1)

  keep = ~is_new
  inc = keep.astype(jnp.int32).at[:, 0].set(0)

  def _pos_op(left, right):
    a1, v1 = left
    a2, v2 = right
    return a1 & a2, v2 + jnp.where(a2, v1, 0)

  _, doc_pos = jax.lax.associative_scan(_pos_op, (keep, inc), axis=1)
  return doc_ids, doc_pos


def causal_conv1d_short_doc(
    x: jax.Array,
    weight: jax.Array,
    prev_state: jax.Array | None = None,
    doc_ids: jax.Array | None = None,
    prev_doc_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Short K-tap depthwise causal conv with exact document-boundary zeroing."""
  if doc_ids is None:
    return causal_conv1d_short(x, weight, prev_state)
  k = weight.shape[0]
  if k == 1:
    y = x * weight[0][None, None, ...].astype(x.dtype)
    return y, jnp.zeros((x.shape[0], 0) + x.shape[2:], dtype=x.dtype)

  pad_len = k - 1
  if prev_state is None:
    prev_state = jnp.zeros((x.shape[0], pad_len) + x.shape[2:], dtype=x.dtype)
  else:
    prev_state = prev_state.astype(x.dtype)
  if prev_doc_ids is None:
    prev_doc_ids = jnp.full((x.shape[0], pad_len), -1, dtype=doc_ids.dtype)

  buf = jnp.concatenate([prev_state, x], axis=1)
  doc_buf = jnp.concatenate([prev_doc_ids, doc_ids], axis=1)
  t_len = x.shape[1]
  extra_axes = (1,) * (x.ndim - 2)
  w_cast = weight.astype(x.dtype)

  acc = buf[:, pad_len : pad_len + t_len] * w_cast[0][None, None, ...]
  for tap in range(1, k):
    start = pad_len - tap
    term = buf[:, start : start + t_len] * w_cast[tap][None, None, ...]
    same_doc = (doc_buf[:, start : start + t_len] == doc_ids).reshape((x.shape[0], t_len) + extra_axes)
    acc = acc + jnp.where(same_doc, term, jnp.zeros((), dtype=term.dtype))
  return acc, buf[:, -pad_len:]


def _mamba3_ssd_subchunk_doc(
    h_prev: jax.Array,
    k_prev: jax.Array,
    v_prev: jax.Array,
    q_c: jax.Array,
    k_c: jax.Array,
    v_c: jax.Array,
    adt_c: jax.Array,
    dt_c: jax.Array,
    lam_c: jax.Array,
    d_skip: jax.Array,
    doc_ids_c: jax.Array,
    prev_doc_id: jax.Array,
    use_pallas: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Exact TPU-MXU Mamba-3 SSD sub-chunk with zero-leak document-boundary isolation."""
  bsz, c_len, r_rank, n_heads, n_state = q_c.shape
  p_dim = v_c.shape[-1]
  cr = c_len * r_rank

  b0_scale = (1.0 - lam_c[:, 0, :]) * dt_c[:, 0, :]
  u_prev = jnp.einsum("brhn,brhp->bhnp", k_prev, v_prev, preferred_element_type=jnp.float32)
  same_prev_0 = (doc_ids_c[:, 0] == prev_doc_id).astype(jnp.float32)
  h_tilde = (h_prev + b0_scale[:, :, None, None] * u_prev) * same_prev_0[:, None, None, None]

  tril_c = jnp.tril(jnp.ones((c_len, c_len), dtype=jnp.bool_))[None, :, :]
  same_doc_pair = doc_ids_c[:, :, None] == doc_ids_c[:, None, :]
  cs = jnp.einsum(
      "bts,bsh->bht",
      (same_doc_pair & tril_c).astype(jnp.float32),
      adt_c,
      preferred_element_type=jnp.float32,
  )
  diff = cs[:, :, :, None] - cs[:, :, None, :]
  tril_strict = jnp.tril(jnp.ones((c_len, c_len), dtype=jnp.bool_), k=-1)[None, None, :, :]
  same_doc = same_doc_pair[:, None, :, :]
  tril_valid = tril_strict & same_doc
  eye_c = jnp.eye(c_len, dtype=jnp.bool_)[None, None, :, :]
  exp_diff = jnp.where(tril_valid, jnp.exp(jnp.where(tril_valid, diff, 0.0)), 0.0)

  gamma = (lam_c * dt_c).swapaxes(1, 2)
  if c_len > 1:
    same_next = (doc_ids_c[:, 1:] == doc_ids_c[:, :-1]).astype(jnp.float32)[:, None, :]
    next_beta_unexp = ((1.0 - lam_c[:, 1:, :]) * dt_c[:, 1:, :]).swapaxes(1, 2) * same_next
    w_off = gamma + jnp.concatenate(
        [next_beta_unexp, jnp.zeros((bsz, n_heads, 1), dtype=jnp.float32)], axis=2
    )
  else:
    w_off = gamma
  mask_l = exp_diff * w_off[:, :, None, :] + jnp.where(eye_c, gamma[:, :, :, None], 0.0)

  # Layout (R, C) -> RC (= r_rank * c_len, e.g. 4*64=256) so C=64/RC=256 is minor-most
  # (avoids putting r_rank=4 as the minor-most axis, which triggers 32x T(8,128) TPU padding!).
  q_m = jnp.transpose(q_c, (0, 3, 4, 2, 1)).reshape(bsz, n_heads, n_state, cr)
  k_m = jnp.transpose(k_c, (0, 3, 4, 2, 1)).reshape(bsz, n_heads, n_state, cr)
  v_m = jnp.transpose(v_c, (0, 3, 4, 2, 1)).reshape(bsz, n_heads, p_dim, cr)

  same_prev_all = (doc_ids_c == prev_doc_id[:, None]).astype(jnp.float32)[:, None, :]
  exp_cs = jnp.exp(cs) * same_prev_all
  exp_cs_rc = jnp.tile(exp_cs, (1, 1, r_rank)) if r_rank > 1 else exp_cs

  if use_pallas:
    from yam.mamba3_pallas import can_use_mamba3_pallas, mamba3_ssd_subchunk_pallas

    if can_use_mamba3_pallas(c_len, r_rank, n_state, p_dim):
      mask_l_pk = mask_l.reshape(bsz, n_heads, (c_len * c_len) // 128, 128)
      aux = jnp.zeros((bsz, n_heads, 8, cr), dtype=jnp.float32)
      aux = aux.at[:, :, 0, :].set(exp_cs_rc)
      aux = aux.at[:, :, 1, :].set(d_skip[None, :, None])
      y_m, h_chunk = mamba3_ssd_subchunk_pallas(
          q_m, k_m, v_m, h_tilde, mask_l_pk, aux, c_len=c_len, r_rank=r_rank
      )
      y_c = jnp.transpose(y_m.reshape(bsz, n_heads, p_dim, r_rank, c_len), (0, 4, 3, 1, 2))
      h_new = exp_cs[:, :, -1][:, :, None, None] * h_tilde + h_chunk
      return y_c, (h_new, k_c[:, -1], v_c[:, -1])

  g_qk = jnp.einsum("bhnq,bhnk->bhqk", q_m, k_m, preferred_element_type=jnp.float32)
  mask_rc = jnp.tile(mask_l, (1, 1, r_rank, r_rank)) if r_rank > 1 else mask_l
  g_masked = (g_qk * mask_rc).astype(v_c.dtype)
  y_intra_m = jnp.einsum("bhqk,bhpk->bhpq", g_masked, v_m, preferred_element_type=jnp.float32)

  qh_m = jnp.einsum("bhnq,bhnp->bhpq", q_m, h_tilde.astype(q_c.dtype), preferred_element_type=jnp.float32)
  y_inter_m = exp_cs_rc[:, :, None, :] * qh_m

  y_m = y_intra_m + y_inter_m + d_skip[None, :, None, None] * v_m.astype(jnp.float32)
  y_c = jnp.transpose(y_m.reshape(bsz, n_heads, p_dim, r_rank, c_len), (0, 4, 3, 1, 2)).astype(v_c.dtype)

  l_last = mask_l[:, :, -1, :]
  l_last_rc = jnp.tile(l_last, (1, 1, r_rank)) if r_rank > 1 else l_last
  k_weighted_m = (k_m.astype(jnp.float32) * l_last_rc[:, :, None, :]).astype(k_c.dtype)
  h_chunk = jnp.einsum("bhnk,bhpk->bhnp", k_weighted_m, v_m, preferred_element_type=jnp.float32)
  h_new = exp_cs[:, :, -1][:, :, None, None] * h_tilde + h_chunk
  return y_c, (h_new, k_c[:, -1], v_c[:, -1])


class Mamba3MixerV3(Mamba3Mixer):
  """`Mamba3Mixer` subclass adding exact doc-isolated `forward_chunk_doc` with zero weight changes."""

  def forward_chunk_doc(
      self,
      u: jax.Array,
      prev_state: Mamba3State | None,
      doc_ids: jax.Array,
      prev_doc_id: jax.Array,
  ) -> tuple[jax.Array, Mamba3State]:
    bsz, seq_len, _ = u.shape
    h = self.cfg.mamba3_nheads
    n = self.cfg.mamba3_d_state
    p = self.cfg.mamba3_headdim
    r = self.cfg.mamba3_mimo_rank
    s_rot = self.cfg.mamba3_num_rope_angles
    dtype = u.dtype

    if prev_state is None:
      h_prev = jnp.zeros((bsz, h, n, p), dtype=jnp.float32)
      angle_prev = jnp.zeros((bsz, h, s_rot), dtype=jnp.float32)
      k_prev = jnp.zeros((bsz, r, h, n), dtype=dtype)
      v_prev_raw = jnp.zeros((bsz, h, p), dtype=dtype)
    else:
      h_prev = prev_state.ssm_state.astype(jnp.float32)
      angle_prev = prev_state.angle_state.astype(jnp.float32)
      k_prev = prev_state.k_state.astype(dtype)
      v_prev_raw = prev_state.v_state.astype(dtype)

    z, x, b_bar, c_bar, adt, dt, lam, angles_raw = self._split_and_preprocess(u)

    # Resettable per-document rotary phase scan via exact doc-masked causal matmul [B, W, W] @ [B, W, H*S].
    # For W=256 and H*S=256 this is a single 256x256 TPU MXU matmul — faster than cummax+take_along_axis
    # AND avoids FP32 subtraction cancellation (raw - base), giving bit-exact 0.0 cross-doc phase isolation!
    hs_dim = h * s_rot
    dtheta_2d = (dt[..., None] * angles_raw[:, :, None, :]).reshape(bsz, seq_len, hs_dim)
    tril_w = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, :, :]
    same_doc_causal = (doc_ids[:, :, None] == doc_ids[:, None, :]) & tril_w
    theta_2d = jnp.einsum(
        "bts,bsh->bth",
        same_doc_causal.astype(jnp.float32),
        dtheta_2d,
        preferred_element_type=jnp.float32,
    )
    same_prev = (doc_ids == prev_doc_id[:, None]).astype(jnp.float32)[:, :, None]
    theta_2d = theta_2d + same_prev * angle_prev.reshape(bsz, 1, hs_dim)
    theta = theta_2d.reshape(bsz, seq_len, h, s_rot)
    next_angle = theta[:, -1, :, :]

    k_all = _apply_mamba3_rope(b_bar, theta)
    q_all = _apply_mamba3_rope(c_bar, theta)

    c_sub = math.gcd(seq_len, self.cfg.mamba3_chunk_size)
    n_sub = seq_len // c_sub
    use_pl = bool(self.cfg.use_mamba3_pallas)

    if (not use_pl) and (n_sub <= 8) and (r > 1):
      # Fused per-subchunk SSD + MIMO v-expansion + pre-gate RMSNorm + SiLU + MIMO reduction:
      # Never materializes [B, W, R, H, P] across the full chunk W (cuts 16.8 MB FP32 intermediates
      # and 5D transposes/concats, ~1.42x faster FWD+BWD on TPU with exact numerical parity).
      mx_hp = self.mimo_x.astype(dtype)            # [H, R, P]
      mz_hp = self.mimo_z.astype(dtype)            # [H, R, P]
      mo_hp = self.mimo_o.astype(dtype)            # [H, R, P]
      mx_b = mx_hp.swapaxes(1, 2)[None, :, :, :, None]  # [1, H, P, R, 1]
      mz_b = mz_hp.swapaxes(1, 2)[None, :, :, :, None]  # [1, H, P, R, 1]
      mo_b = mo_hp.swapaxes(1, 2)[None, :, :, :, None]  # [1, H, P, R, 1]
      out_norm_b = (
          self.out_norm_scale.astype(jnp.float32)[None, :, :, None, None]
          if self.cfg.mamba3_outproj_norm
          else None
      )
      x_hpw = jnp.transpose(x, (0, 2, 3, 1))           # [B, H, P, W]
      z_hpw = jnp.transpose(z, (0, 2, 3, 1))           # [B, H, P, W]
      q_hnrw = jnp.transpose(q_all, (0, 3, 4, 2, 1))   # [B, H, N, R, W]
      k_hnrw = jnp.transpose(k_all, (0, 3, 4, 2, 1))   # [B, H, N, R, W]
      cr = c_sub * r
      d_skip = self.d_skip

      def _fused_sub(hp_, kp_, vp_, q_s, k_s, x_s, z_s, adt_s, dt_s, lam_s, dc_s, pd_):
        b0_scale = (1.0 - lam_s[:, 0, :]) * dt_s[:, 0, :]
        u_prev = jnp.einsum("brhn,brhp->bhnp", kp_, vp_, preferred_element_type=jnp.float32)
        same_prev_0 = (dc_s[:, 0] == pd_).astype(jnp.float32)
        h_tilde = (hp_ + b0_scale[:, :, None, None] * u_prev) * same_prev_0[:, None, None, None]

        tril_c = jnp.tril(jnp.ones((c_sub, c_sub), dtype=jnp.bool_))[None, :, :]
        same_doc_pair = dc_s[:, :, None] == dc_s[:, None, :]
        cs = jnp.einsum(
            "bts,bsh->bht",
            (same_doc_pair & tril_c).astype(jnp.float32),
            adt_s,
            preferred_element_type=jnp.float32,
        )
        diff = cs[:, :, :, None] - cs[:, :, None, :]
        tril_strict = jnp.tril(jnp.ones((c_sub, c_sub), dtype=jnp.bool_), k=-1)[None, None, :, :]
        same_doc = same_doc_pair[:, None, :, :]
        tril_valid = tril_strict & same_doc
        eye_c = jnp.eye(c_sub, dtype=jnp.bool_)[None, None, :, :]
        exp_diff = jnp.where(tril_valid, jnp.exp(jnp.where(tril_valid, diff, 0.0)), 0.0)

        gamma = (lam_s * dt_s).swapaxes(1, 2)
        if c_sub > 1:
          same_next = (dc_s[:, 1:] == dc_s[:, :-1]).astype(jnp.float32)[:, None, :]
          next_beta = ((1.0 - lam_s[:, 1:, :]) * dt_s[:, 1:, :]).swapaxes(1, 2) * same_next
          w_off = gamma + jnp.concatenate(
              [next_beta, jnp.zeros((bsz, h, 1), dtype=jnp.float32)], axis=2
          )
        else:
          w_off = gamma
        mask_l = exp_diff * w_off[:, :, None, :] + jnp.where(eye_c, gamma[:, :, :, None], 0.0)

        q_m = q_s.reshape(bsz, h, n, cr)
        k_m = k_s.reshape(bsz, h, n, cr)
        v_5d = x_s[:, :, :, None, :] * mx_b
        v_m = v_5d.reshape(bsz, h, p, cr)

        same_prev_all = (dc_s == pd_[:, None]).astype(jnp.float32)[:, None, :]
        exp_cs = jnp.exp(cs) * same_prev_all
        exp_cs_rc = jnp.tile(exp_cs, (1, 1, r))

        g_qk = jnp.einsum("bhnq,bhnk->bhqk", q_m, k_m, preferred_element_type=jnp.float32)
        mask_rc = jnp.tile(mask_l, (1, 1, r, r))
        g_masked = (g_qk * mask_rc).astype(dtype)
        y_intra_m = jnp.einsum("bhqk,bhpk->bhpq", g_masked, v_m, preferred_element_type=jnp.float32)
        qh_m = jnp.einsum("bhnq,bhnp->bhpq", q_m, h_tilde.astype(dtype), preferred_element_type=jnp.float32)
        y_m = y_intra_m + exp_cs_rc[:, :, None, :] * qh_m + d_skip[None, :, None, None] * v_m.astype(jnp.float32)

        y_5d = y_m.reshape(bsz, h, p, r, c_sub)
        if out_norm_b is not None:
          inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(y_5d), axis=2, keepdims=True) + 1e-5)
          y_norm = (y_5d * inv_rms * out_norm_b).astype(dtype)
        else:
          y_norm = y_5d.astype(dtype)
        z_5d = z_s[:, :, :, None, :] * mz_b
        y_gated = y_norm * jax.nn.silu(z_5d)
        y_merged = jnp.sum(y_gated * mo_b, axis=3, dtype=jnp.float32).astype(dtype)  # [B, H, P, C]

        l_last_rc = jnp.tile(mask_l[:, :, -1, :], (1, 1, r))
        k_w = (k_m.astype(jnp.float32) * l_last_rc[:, :, None, :]).astype(dtype)
        h_chunk = jnp.einsum("bhnk,bhpk->bhnp", k_w, v_m, preferred_element_type=jnp.float32)
        h_new = exp_cs[:, :, -1][:, :, None, None] * h_tilde + h_chunk
        k_last = jnp.transpose(k_s[:, :, :, :, -1], (0, 3, 1, 2))
        v_last = jnp.transpose(v_5d[:, :, :, :, -1], (0, 3, 1, 2))
        return y_merged, (h_new, k_last, v_last)

      _sub_fn = (
          jax.checkpoint(_fused_sub, prevent_cse=False)
          if self.cfg.remat_mamba3_subchunks
          else _fused_sub
      )
      hp, kp, vp, pd = h_prev, k_prev, self._expand_v_mimo(v_prev_raw), prev_doc_id
      y_parts = []
      for s_idx in range(n_sub):
        a = s_idx * c_sub
        b_ = a + c_sub
        ym, (hp, kp, vp) = _sub_fn(
            hp, kp, vp,
            q_hnrw[:, :, :, :, a:b_], k_hnrw[:, :, :, :, a:b_],
            x_hpw[:, :, :, a:b_], z_hpw[:, :, :, a:b_],
            adt[:, a:b_], dt[:, a:b_], lam[:, a:b_],
            doc_ids[:, a:b_], pd,
        )
        pd = doc_ids[:, b_ - 1]
        y_parts.append(ym)
      h_final = hp
      y_full = jnp.transpose(jnp.concatenate(y_parts, axis=3), (0, 3, 1, 2))
      out = self.out_proj(y_full.reshape(bsz, seq_len, h * p))
    else:
      v_all = self._expand_v_mimo(x)
      v_prev = self._expand_v_mimo(v_prev_raw)
      _raw_sub = partial(_mamba3_ssd_subchunk_doc, use_pallas=use_pl) if use_pl else _mamba3_ssd_subchunk_doc
      if n_sub == 1:
        y_all, (h_final, _, _) = _raw_sub(
            h_prev, k_prev, v_prev, q_all, k_all, v_all, adt, dt, lam, self.d_skip, doc_ids, prev_doc_id
        )
      elif n_sub <= 8:
        _sub_fn = (
            jax.checkpoint(_raw_sub, prevent_cse=False)
            if self.cfg.remat_mamba3_subchunks
            else _raw_sub
        )
        hp, kp, vp, pd = h_prev, k_prev, v_prev, prev_doc_id
        y_parts = []
        for s_idx in range(n_sub):
          a = s_idx * c_sub
          b = a + c_sub
          yc, (hp, kp, vp) = _sub_fn(
              hp, kp, vp,
              q_all[:, a:b], k_all[:, a:b], v_all[:, a:b],
              adt[:, a:b], dt[:, a:b], lam[:, a:b],
              self.d_skip, doc_ids[:, a:b], pd,
          )
          pd = doc_ids[:, b - 1]
          y_parts.append(yc)
        h_final = hp
        y_all = jnp.concatenate(y_parts, axis=1)
      else:
        q_sub = q_all.reshape(bsz, n_sub, c_sub, r, h, n).swapaxes(0, 1)
        k_sub = k_all.reshape(bsz, n_sub, c_sub, r, h, n).swapaxes(0, 1)
        v_sub = v_all.reshape(bsz, n_sub, c_sub, r, h, p).swapaxes(0, 1)
        adt_sub = adt.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)
        dt_sub = dt.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)
        lam_sub = lam.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)
        doc_sub = doc_ids.reshape(bsz, n_sub, c_sub).swapaxes(0, 1)

        def _sub_body(carry, xs):
          hp, kp, vp, pd = carry
          qc, kc, vc, adtc, dtc, lamc, dc = xs
          yc, (hn, kn, vn) = _raw_sub(
              hp, kp, vp, qc, kc, vc, adtc, dtc, lamc, self.d_skip, dc, pd
          )
          return (hn, kn, vn, dc[:, -1]), yc

        _scan_body = (
            jax.checkpoint(_sub_body, prevent_cse=False)
            if self.cfg.remat_mamba3_subchunks
            else _sub_body
        )
        (h_final, _, _, _), y_sub = jax.lax.scan(
            _scan_body,
            (h_prev, k_prev, v_prev, prev_doc_id),
            (q_sub, k_sub, v_sub, adt_sub, dt_sub, lam_sub, doc_sub),
        )
        y_all = y_sub.swapaxes(0, 1).reshape(bsz, seq_len, r, h, p)

      out = self._postprocess_and_out_proj(y_all, z)
    next_state = Mamba3State(
        ssm_state=h_final,
        angle_state=next_angle,
        k_state=k_all[:, -1],
        v_state=x[:, -1],
    )
    return out, next_state


def loom_v3_arch_signature(model_cfg: LoomYAMv3Config) -> dict[str, Any]:
  """Shape-defining architecture fingerprint for safe Loom-YAM v3 Orbax checkpointing."""
  return {
      "arch": "loom_yam_v3",
      "vocab_size": int(model_cfg.vocab_size),
      "d_model": int(model_cfg.d_model),
      "d_ff": int(model_cfg.d_ff),
      "n_trunk_blocks": int(model_cfg.n_trunk_blocks),
      "trunk_block_schedule": [int(x) for x in model_cfg.trunk_block_schedule],
      "n_coda_layers": int(model_cfg.n_coda_layers),
      "n_global_kv_groups": int(model_cfg.n_global_kv_groups),
      "trunk_kv_group_of_block": [int(x) for x in model_cfg.trunk_kv_group_of_block],
      "kv_write_after_exec_blocks": [int(x) for x in model_cfg.kv_write_after_exec_blocks],
      "coda_kv_group_of_layer": [int(x) for x in model_cfg.coda_kv_group_of_layer],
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
      "use_external_engram": bool(model_cfg.use_external_engram),
      "external_engram_after_exec_block": int(model_cfg.external_engram_after_exec_block),
      "external_engram_dim_23": int(model_cfg.external_engram_dim_23),
      "external_engram_dim_2": int(model_cfg.external_engram_dim_2),
      "external_engram_m_writes": int(model_cfg.external_engram_m_writes),
      "external_engram_conv_kernel": int(model_cfg.external_engram_conv_kernel),
      "donor_embed_dim": int(model_cfg.donor_embed_dim),
      "tie_embeddings": bool(model_cfg.tie_embeddings),
  }


def _rms_norm_f32(x: jax.Array, scale: jax.Array, eps: float = 1e-6) -> jax.Array:
  """FP32 RMSNorm along the last axis (preserving unit variance in residual streams)."""
  x_f32 = x.astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  return x_f32 * inv * scale.astype(jnp.float32)


def _m_frobenius_rms_norm(m_stream: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Normalize `M [B, W, d_k, d_h]` by per-token Frobenius RMS (matches LoomPythia `_m_shift_and_norm`)."""
  m_f32 = m_stream.astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.mean(jnp.square(m_f32), axis=(-2, -1), keepdims=True) + eps)
  return m_f32 * inv


def _apply_attn_xsa(
    attn_h: jax.Array,
    v_self_h: jax.Array,
    mode: str,
    eps: float = 1e-6,
) -> jax.Array:
  """Apply Exclusive Self-Attention (`'none'`, `'xsa'`, or `'xsa_relu'`) against self-value `v_self_h`.

  Args:
    attn_h: Attention output `[B, H_q, W, d_h]` (pre-gate, pre-o_bypass).
    v_self_h: Current token's own value vector `[B, H_kv, W, d_h]` (broadcast across GQA group).
    mode:
      - `"none"`: identity.
      - `"xsa"`: vanilla two-sided XSA (`y - <y, v_hat> v_hat`).
      - `"xsa_relu"`: one-sided ReLU XSA+ (`y - relu(<y, v_hat>) v_hat`), stripping redundant
        positive self-echo while preserving negative `-v` cancellation / wipe-out.
  """
  if mode == "none":
    return attn_h
  bsz, hq, w, dh = attn_h.shape
  hkv = v_self_h.shape[1]
  g = hq // hkv

  y_g = attn_h.astype(jnp.float32).reshape(bsz, hkv, g, w, dh)
  v_f32 = v_self_h.astype(jnp.float32)
  v_hat = (v_f32 * jax.lax.rsqrt(jnp.sum(jnp.square(v_f32), axis=-1, keepdims=True) + eps))[:, :, None, :, :]
  dot = jnp.sum(y_g * v_hat, axis=-1, keepdims=True)
  coeff = jax.nn.relu(dot) if mode == "xsa_relu" else dot
  return (y_g - coeff * v_hat).reshape(bsz, hq, w, dh).astype(attn_h.dtype)


def _depth_scaled_x_update(
    x_f32: jax.Array,
    dx: jax.Array,
    post_scale: jax.Array,
    write_idx: jax.Array | int,
    eps: float = 1e-6,
) -> jax.Array:
  """Variance-preserving FP32 Depth-Scaled Sandwich residual update on `x`."""
  n = jnp.asarray(write_idx, dtype=jnp.float32)
  alpha = jnp.sqrt((n - 1.0) / n)
  beta = jax.lax.rsqrt(n)
  return alpha * x_f32.astype(jnp.float32) + beta * _rms_norm_f32(dx, post_scale, eps)


def _depth_scaled_m_update(
    m_f32: jax.Array,
    write_keys: jax.Array,
    write_vals: jax.Array,
    post_scale: jax.Array,
    write_idx: jax.Array | int,
    eps: float = 1e-6,
) -> jax.Array:
  """Variance-preserving Depth-Scaled Sandwich `MWrite` update on `M` (FP32 compute, preserves `m_f32.dtype`)."""
  delta_m = jnp.einsum(
      "bwhk,bwhd->bwkd", write_keys, write_vals, preferred_element_type=jnp.float32
  )
  # Normalize delta_m by per-token Frobenius RMS across (d_k, head_dim) so sparse slot writes
  # keep their relative slot pattern while staying strictly O(1) across 30+ looped layers!
  inv = jax.lax.rsqrt(jnp.mean(jnp.square(delta_m), axis=(-2, -1), keepdims=True) + eps)
  delta_norm = delta_m * inv * post_scale.astype(jnp.float32)[None, None, None, :]
  n = jnp.asarray(write_idx, dtype=jnp.float32)
  alpha = jnp.sqrt((n - 1.0) / n)
  beta = jax.lax.rsqrt(n)
  return (alpha * m_f32.astype(jnp.float32) + beta * delta_norm).astype(m_f32.dtype)


# =============================================================================
# Doc-Isolated LoomMShift & Per-Execution Routing/Norm Bundle
# =============================================================================
class LoomMShiftV3(nn.Module):
  """Per-slot gated causal shift of `M_{t-1}` into `M_t` in FP32 with doc-boundary zeroing."""

  d_k: int
  dtype: jnp.dtype

  @nn.compact
  def __call__(
      self,
      m_f32: jax.Array,
      x_ctrl: jax.Array,
      prev_m_last: jax.Array | None = None,
      doc_ids: jax.Array | None = None,
      prev_doc_id: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    bsz, _, d_k, d_h = m_f32.shape
    m_dtype = m_f32.dtype
    if prev_m_last is None:
      prev = jnp.zeros((bsz, 1, d_k, d_h), dtype=jnp.float32)
    else:
      prev = prev_m_last[:, None, :, :].astype(jnp.float32)

    m_shifted = jnp.concatenate([prev, m_f32[:, :-1, :, :].astype(jnp.float32)], axis=1)
    if doc_ids is not None:
      if prev_doc_id is None:
        prev_doc_id = jnp.full((bsz,), -1, dtype=doc_ids.dtype)
      doc_prev = jnp.concatenate([prev_doc_id[:, None], doc_ids[:, :-1]], axis=1)
      same_doc = (doc_ids == doc_prev)[..., None, None]
      m_shifted = jnp.where(same_doc, m_shifted, 0.0)

    gate = jax.nn.sigmoid(
        nn.Dense(
            d_k,
            use_bias=True,
            bias_init=nn.initializers.constant(-3.0),
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="shift_gate",
        )(x_ctrl).astype(jnp.float32)
    )
    out = (m_f32.astype(jnp.float32) + gate[..., None] * m_shifted).astype(m_dtype)
    return out, m_f32[:, -1, :, :]


class ExecBlockControlV3(nn.Module):
  """Per-execution lightweight routing (`loom_ctrl_rank=128`) + Depth-Scaled Sandwich post-norms.

  Instantiated once per execution step `0..n_exec_trunk_blocks-1` (`<5%` of total params) so
  Pass 1..K of looped blocks `B1..B3` have independent M-register routing & depth-specific scales
  while sharing >95% of heavy Mamba-3 / Attention / FFN matmuls.
  """

  cfg: LoomYAMv3Config

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps
    self.mshift = LoomMShiftV3(d_k=cfg.loom_d_k, dtype=dtype)
    self.mamba_ports = LoomPortGenerator(
        n_ports=cfg.mamba3_nheads,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=eps,
    )
    self.mamba_ffn_ports = LoomPortGenerator(
        n_ports=cfg.ffn_m_writes,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=eps,
    )
    n_attn_ports = 3 * cfg.n_heads + 2 * cfg.n_kv_heads  # Q, K_loc, V_loc, o_bypass, MWrite
    self.attn_ports = LoomPortGenerator(
        n_ports=n_attn_ports,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=eps,
    )
    self.attn_ffn_ports = LoomPortGenerator(
        n_ports=cfg.ffn_m_writes,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=eps,
    )
    # Depth-Scaled Sandwich post-norm scales (unit-init -> exact Var=1 preservation with 1/sqrt(n))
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
    return (
        jnp.sum(m_s)
        + jnp.sum(p0) + jnp.sum(p1) + jnp.sum(p2) + jnp.sum(p3)
        + jnp.sum(self.post_mamba_x + self.post_mffn_x + self.post_attn_x + self.post_affn_x)
        + jnp.sum(self.post_mamba_m + self.post_mffn_m + self.post_attn_m + self.post_affn_m)
    )


# =============================================================================
# Heavy Weight-Tied Trunk Core (Mamba-3 + SwiGLU FFN, Loom-Attn + SwiGLU FFN)
# =============================================================================
class SwiGLUFFNCoreV3(nn.Module):
  """Heavy SwiGLU FFN core producing `(dx, m_vals)` (ports & post-norm supplied externally)."""

  cfg: LoomYAMv3Config
  write_m: bool = True

  @nn.compact
  def __call__(self, x_f32: jax.Array) -> tuple[jax.Array, jax.Array | None]:
    bsz, t_len, d_model = x_f32.shape
    dtype = self.cfg.dtype
    d_ff = self.cfg.d_ff
    n_w = self.cfg.ffn_m_writes
    d_h = self.cfg.head_dim

    x_norm = RMSNorm(eps=self.cfg.rms_norm_eps, name="ffn_norm")(x_f32.astype(dtype))
    h_gate = nn.Dense(d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_gate")(x_norm)
    h_up = nn.Dense(d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_up")(x_norm)
    if self.cfg.ffn_act_cap > 0.0:
      cap = self.cfg.ffn_act_cap
      inv_cap = 1.0 / cap
      h_gate = (cap * jnp.tanh(h_gate.astype(jnp.float32) * inv_cap)).astype(dtype)
      h_up = (cap * jnp.tanh(h_up.astype(jnp.float32) * inv_cap)).astype(dtype)
    h = jax.nn.silu(h_gate) * h_up

    if self.write_m:
      fused = nn.Dense(
          d_model + n_w * d_h,
          use_bias=False,
          dtype=dtype,
          param_dtype=jnp.float32,
          name="w_down_fused",
      )(h)
      dx = fused[..., :d_model]
      m_vals = fused[..., d_model:].reshape(bsz, t_len, n_w, d_h)
      return dx, m_vals

    dx = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_down")(h)
    return dx, None


@lru_cache(maxsize=32)
def _make_v3_trunk_static_mask(chunk_size: int, n_chunks: int) -> np.ndarray:
  """Static `(W, kv_len)` boolean mask for strictly-causal (`s < t`) Trunk Joint-Softmax Splash Attention."""
  w = chunk_size
  parts = []
  if n_chunks >= 2:
    n_slot0 = (n_chunks - 2) * w
    if n_slot0 > 0:
      parts.append(np.ones((w, n_slot0), dtype=bool))       # Slot 0: global chunks 0..c-2 (full)
    parts.append(np.tril(np.ones((w, w), dtype=bool), k=0)) # Slot 1: global chunk c-1 (j <= i)
    parts.append(np.triu(np.ones((w, w), dtype=bool), k=1)) # Slot 2: local chunk c-1 (j > i)
  parts.append(np.tril(np.ones((w, w), dtype=bool), k=-1))  # Slot 3: local chunk c (j < i, strictly causal!)
  return np.concatenate(parts, axis=-1)


def _make_v3_splash_block_sizes(block_size: int):
  import inspect
  from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

  bs = int(block_size)
  sig = inspect.signature(splash_attention_kernel.BlockSizes).parameters
  if "use_fused_bwd_kernel" in sig:
    return splash_attention_kernel.BlockSizes(
        block_q=bs,
        block_kv=bs,
        block_kv_compute=bs,
        block_q_dkv=bs,
        block_kv_dkv=bs,
        block_kv_dkv_compute=bs,
        use_fused_bwd_kernel=True,
    )
  return splash_attention_kernel.BlockSizes(
      block_q=bs,
      block_kv=bs,
      block_kv_compute=bs,
      block_q_dkv=bs,
      block_kv_dkv=bs,
      block_kv_dkv_compute=bs,
      block_q_dq=bs,
      block_kv_dq=bs,
  )


def _make_v3_trunk_splash_kernel(
    n_heads: int,
    chunk_size: int,
    n_chunks: int,
    block_size: int,
    interpret: bool,
):
  """Build ONE static-mask Pallas Splash Attention kernel reusable for every trunk chunk `c`.

  Note: Intentionally NOT lru_cached because `make_splash_mha_single_device` converts MaskInfo
  to `jax.Array`s, which must be freshly created inside the active `jax.lax.scan` trace.
  """
  from jax.experimental.pallas.ops.tpu.splash_attention import (
      splash_attention_kernel,
      splash_attention_mask,
  )

  static_mask = _make_v3_trunk_static_mask(chunk_size, n_chunks)
  mhm = splash_attention_mask.MultiHeadMask(
      [splash_attention_mask.NumpyMask(static_mask)] * n_heads
  )
  return splash_attention_kernel.make_splash_mha_single_device(
      mhm,
      block_sizes=_make_v3_splash_block_sizes(block_size),
      interpret=interpret,
  )


def _make_v3_coda_splash_kernel(
    n_heads: int,
    seq_len: int,
    is_mqa: bool,
    block_size: int,
    interpret: bool,
):
  """Build ONE strictly-causal (`s < t`, `offset=-1`) full-sequence Pallas Splash kernel for YOCO Coda."""
  from jax.experimental.pallas.ops.tpu.splash_attention import (
      splash_attention_kernel,
      splash_attention_mask,
  )

  mask = splash_attention_mask.CausalMask(shape=(seq_len, seq_len), offset=-1)
  mhm = splash_attention_mask.MultiHeadMask([mask] * n_heads)
  bs = _make_v3_splash_block_sizes(block_size)
  if is_mqa:
    return splash_attention_kernel.make_splash_mqa_single_device(
        mhm, block_sizes=bs, interpret=interpret
    )
  return splash_attention_kernel.make_splash_mha_single_device(
      mhm, block_sizes=bs, interpret=interpret
  )


def _strictly_causal_joint_chunk_attn_v3(
    q: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    k_loc_curr: jax.Array,
    v_loc_curr: jax.Array,
    k_glob_buf: jax.Array,
    v_glob_buf: jax.Array,
    doc_ids_c: jax.Array,
    prev_loc_doc: jax.Array,
    doc_glob_buf: jax.Array,
    chunk_idx: jax.Array,
    attn_sink: jax.Array,
    cfg: LoomYAMv3Config,
) -> jax.Array:
  """Strictly causal (`s < t`, same doc) Joint-Softmax (Local SWA GQA + Global MQA/GQA) + Exact LSE Sink."""
  bsz, n_heads, w, head_dim = q.shape
  n_loc_kv = cfg.n_kv_heads
  g_loc = cfg.kv_groups
  n_glob_kv = cfg.n_global_kv_heads
  g_glob = cfg.global_kv_groups
  scale = head_dim ** -0.5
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
        # Masked slots get segment ID -2 (never equals any valid doc_id >= 0), enabling block skipping!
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

    k_all = jnp.concatenate(k_parts, axis=2)  # [B, H_loc_kv, kv_len, d_h]
    v_all = jnp.concatenate(v_parts, axis=2)
    kv_seg = jnp.concatenate(seg_parts, axis=1)  # [B, kv_len]

    kern = _make_v3_trunk_splash_kernel(
        n_heads, w, m_chunks, cfg.splash_block_size, cfg.splash_interpret
    )
    q_scaled = (q * scale).astype(q.dtype)
    sinks_f32 = attn_sink.astype(jnp.float32)

    def _run_one(qi, ki, vi, qs, kvs):
      seg = splash_attention_kernel.SegmentIds(q=qs, kv=kvs)
      return kern(qi, ki, vi, segment_ids=seg, sinks=sinks_f32)

    out = jax.vmap(_run_one)(q_scaled, k_all, v_all, doc_ids_c, kv_seg)
    return out.astype(q.dtype)

  # Fallback: exact FP32 reference SDPA (used on CPU/tiny configs or attn_backend="naive")
  # 1. Local SWA-W (keeps GQA so local token-to-token information flows freely!)
  q_loc = q.reshape(bsz, n_loc_kv, g_loc, w, head_dim)
  k_loc = jnp.concatenate([k_loc_prev, k_loc_curr], axis=2)  # [B, H_loc_kv, 2W, d_h]
  v_loc = jnp.concatenate([v_loc_prev, v_loc_curr], axis=2)
  loc_doc = jnp.concatenate([prev_loc_doc, doc_ids_c], axis=1)  # [B, 2W]

  q_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)[:, None]  # [W, 1]
  loc_pos = (chunk_idx - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]  # [1, 2W]
  loc_causal = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))  # [W, 2W]
  loc_same_doc = doc_ids_c[:, :, None] == loc_doc[:, None, :]  # [B, W, 2W]
  loc_mask = loc_causal[None, :, :] & loc_same_doc  # [B, W, 2W]
  has_loc = jnp.any(loc_mask, axis=-1)[:, None, :]  # [B, 1, W]

  out_loc_g, lse_loc_g = _masked_sdpa_with_lse(
      q_loc, k_loc, v_loc, loc_mask[:, None, None, :, :], scale
  )
  out_loc = out_loc_g.reshape(bsz, n_heads, w, head_dim)
  lse_loc = lse_loc_g.reshape(bsz, n_heads, w)

  # 2. Global KV (MQA H_kv=1 -> 2x faster long-context decode at equal 3.0 KiB/tok RAM!)
  q_glob = q.reshape(bsz, n_glob_kv, g_glob, w, head_dim)
  glob_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]  # [1, T]
  glob_causal = glob_pos <= (q_pos - w)  # [W, T]
  glob_same_doc = doc_ids_c[:, :, None] == doc_glob_buf[:, None, :]  # [B, W, T]
  glob_mask = glob_causal[None, :, :] & glob_same_doc  # [B, W, T]
  has_glob = jnp.any(glob_mask, axis=-1)[:, None, :]  # [B, 1, W]

  out_glob_g, lse_glob_g = _masked_sdpa_with_lse(
      q_glob, k_glob_buf, v_glob_buf, glob_mask[:, None, None, :, :], scale
  )
  out_glob = out_glob_g.reshape(bsz, n_heads, w, head_dim)
  lse_glob = lse_glob_g.reshape(bsz, n_heads, w)

  # 3. Exact NaN-safe Joint-Softmax merge + exact zero-value LSE attention sink in [B, H_q, W] space:
  #   attn_sink_out = sigmoid(lse_joint - sink_h) * attn_joint
  lse_loc_eff = jnp.where(has_loc, lse_loc, _NEG_INF)
  lse_glob_eff = jnp.where(has_glob, lse_glob, _NEG_INF)
  m_max = jnp.maximum(lse_loc_eff, lse_glob_eff)
  w_loc = jnp.where(has_loc, jnp.exp(lse_loc_eff - m_max), 0.0)
  w_glob = jnp.where(has_glob, jnp.exp(lse_glob_eff - m_max), 0.0)
  denom = jnp.maximum(w_loc + w_glob, 1e-30)
  out = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]

  lse_joint = m_max + jnp.log(denom)  # [B, H_q, W]
  sink_scale = jax.nn.sigmoid(lse_joint - attn_sink[None, :, None])
  has_any = has_loc | has_glob
  out = jnp.where(has_any[..., None], out * sink_scale[..., None], 0.0)
  return out.astype(q.dtype)


class TrunkBlockCoreV3(nn.Module):
  """Weight-tied 2-layer Trunk Block core (`1 Mamba-3 + 1 Loom-Attn`) shared across loop passes."""

  cfg: LoomYAMv3Config

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps

    # Layer 0 of block: Mamba-3 MIMO + FFN
    self.mamba_norm = RMSNorm(eps=eps)
    self.mamba = Mamba3Mixer(cfg.to_mamba_yam_cfg())
    self.m_head_proj = nn.Dense(
        cfg.mamba3_nheads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32
    )
    self.mamba_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)

    # Layer 1 of block: Strictly-Causal Joint-Softmax Loom-Attn + FFN
    self.attn_norm = RMSNorm(eps=eps)
    self.w_q_ctrl = nn.Dense(cfg.n_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_k_ctrl = nn.Dense(cfg.n_kv_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_gate = nn.Dense(cfg.n_heads, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.q_norm = RMSNorm(eps=eps)
    self.k_loc_norm = RMSNorm(eps=eps)
    # Pre-add bounded per-channel MRead scaler: 2 * sigmoid(0.0) == exact 1.0 at peak slope!
    self.q_m_scale_logit = self.param("q_m_scale_logit", nn.initializers.zeros, (cfg.n_heads, cfg.head_dim), jnp.float32)
    self.k_m_scale_logit = self.param("k_m_scale_logit", nn.initializers.zeros, (cfg.n_kv_heads, cfg.head_dim), jnp.float32)
    # Exact zero-value LSE attention sink (1 learned scalar per query head)
    self.attn_sink = self.param("attn_sink", nn.initializers.zeros, (cfg.n_heads,), jnp.float32)
    self.conv_k_loc = self.param(
        "conv_k_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.conv_v_loc = self.param(
        "conv_v_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.attn_ffn = SwiGLUFFNCoreV3(cfg, write_m=True)

  def init_core_params(self, x_dummy: jax.Array, m_dummy: jax.Array) -> jax.Array:
    bsz, t_len, _ = x_dummy.shape
    hq, hkv, dh = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim
    x_n0 = self.mamba_norm(x_dummy)
    y_m = self.mamba.init_mixer_params(x_n0)
    mh = self.m_head_proj(y_m)
    dx0, mv0 = self.mamba_ffn(x_dummy.astype(jnp.float32))

    x_n1 = self.attn_norm(x_dummy)
    q = self.q_norm(self.w_q_ctrl(x_n1).reshape(bsz, t_len, hq, dh) * (2.0 * jax.nn.sigmoid(self.q_m_scale_logit)).astype(x_dummy.dtype))
    k = self.w_k_ctrl(x_n1).reshape(bsz, t_len, hkv, dh) * (2.0 * jax.nn.sigmoid(self.k_m_scale_logit)).astype(x_dummy.dtype)
    k, _ = causal_conv1d_short(k, self.conv_k_loc, None)
    v, _ = causal_conv1d_short(jnp.zeros_like(k), self.conv_v_loc, None)
    k = self.k_loc_norm(k)
    g = self.w_gate(x_n1)
    o = self.w_o(q.reshape(bsz, t_len, hq * dh))
    dx1, mv1 = self.attn_ffn(x_dummy.astype(jnp.float32))
    return (
        jnp.sum(mh) + jnp.sum(dx0) + jnp.sum(mv0) + jnp.sum(k + v) + jnp.sum(g)
        + jnp.sum(o) + jnp.sum(dx1) + jnp.sum(mv1) + jnp.sum(self.attn_sink) + jnp.sum(m_dummy)
    )


def _apply_trunk_block_v3(
    core_params: Any,
    ctrl_params: Any,
    x_f32: jax.Array,
    m_f32: jax.Array,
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
    cfg: LoomYAMv3Config,
):
  """Run ONE 2-layer Trunk Block execution (tied `core_params` + per-exec `ctrl_params`)."""
  dtype = cfg.dtype
  eps = cfg.rms_norm_eps
  bsz, w, _ = x_f32.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

  # Submodules bound cleanly to pure pytree slices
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
    m_f32, next_m_last = mshift_mod.apply(
        {"params": ctrl_params["mshift"]}, m_f32, x_n0, prev_m_last, doc_ids_c, prev_doc_id
    )
  else:
    next_m_last = m_f32[:, -1, :, :]

  y_mamba, next_mamba = mamba_mod.apply(
      {"params": core_params["mamba"]},
      x_n0,
      prev_mamba,
      doc_ids_c,
      prev_doc_id,
      method=Mamba3MixerV3.forward_chunk_doc,
  )
  m_heads = m_head_proj_mod.apply({"params": core_params["m_head_proj"]}, y_mamba).reshape(
      bsz, w, cfg.mamba3_nheads, dh
  )
  wk_m = mamba_ports_mod.apply({"params": ctrl_params["mamba_ports"]}, x_n0)
  x_f32 = _depth_scaled_x_update(x_f32, y_mamba, ctrl_params["post_mamba_x"], write_idx_start, eps)
  m_f32 = _depth_scaled_m_update(m_f32, wk_m, m_heads, ctrl_params["post_mamba_m"], write_idx_start, eps)

  dx_mf, mv_mf = ffn_mod.apply({"params": core_params["mamba_ffn"]}, x_f32)
  wk_mf = ffn_ports_mod.apply({"params": ctrl_params["mamba_ffn_ports"]}, x_f32.astype(dtype))
  x_f32 = _depth_scaled_x_update(x_f32, dx_mf, ctrl_params["post_mffn_x"], write_idx_start + 1, eps)
  m_f32 = _depth_scaled_m_update(m_f32, wk_mf, mv_mf, ctrl_params["post_mffn_m"], write_idx_start + 1, eps)

  # --- Layer 1: Pre-MRead RMSNorm + Strictly-Causal Joint-Softmax GQA + LSE Sink + FFN ---
  x_n1 = attn_norm_mod.apply({"params": core_params["attn_norm"]}, x_f32.astype(dtype))
  all_ports = attn_ports_mod.apply({"params": ctrl_params["attn_ports"]}, x_n1)
  n_read = 2 * hq + 2 * hkv
  m_read_in = _m_frobenius_rms_norm(m_f32, eps).astype(dtype)
  reads = loom_mread(m_read_in, all_ports[:, :, :n_read, :])
  write_keys = all_ports[:, :, n_read:, :]

  q_m = reads[:, :, :hq, :]
  k_m = reads[:, :, hq : hq + hkv, :]
  v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]

  # Pre-add bounded per-channel MRead scaler (2 * sigmoid(0) = 1.0, peak gradient slope!)
  g_q = (2.0 * jax.nn.sigmoid(core_params["q_m_scale_logit"])).astype(dtype)[None, None, :, :]
  g_k = (2.0 * jax.nn.sigmoid(core_params["k_m_scale_logit"])).astype(dtype)[None, None, :, :]
  q = g_q * q_m + w_q_ctrl_mod.apply({"params": core_params["w_q_ctrl"]}, x_n1).reshape(bsz, w, hq, dh)
  k_loc = g_k * k_m + w_k_ctrl_mod.apply({"params": core_params["w_k_ctrl"]}, x_n1).reshape(bsz, w, hkv, dh)
  v_loc = v_m
  gate_logits = w_gate_mod.apply({"params": core_params["w_gate"]}, x_n1)

  k_loc, next_conv_k = causal_conv1d_short_doc(
      k_loc, core_params["conv_k_loc"], conv_k_prev, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
  )
  v_loc, next_conv_v = causal_conv1d_short_doc(
      v_loc, core_params["conv_v_loc"], conv_v_prev, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
  )

  q = apply_partial_rope(
      qk_norm_mod.apply({"params": core_params["q_norm"]}, q), doc_pos_c, cfg.rope_fraction, cfg.rope_theta
  )
  k_loc = apply_partial_rope(
      qk_norm_mod.apply({"params": core_params["k_loc_norm"]}, k_loc), doc_pos_c, cfg.rope_fraction, cfg.rope_theta
  )

  q_h = jnp.swapaxes(q, 1, 2)
  k_loc_h = jnp.swapaxes(k_loc, 1, 2)
  v_loc_h = jnp.swapaxes(v_loc, 1, 2)

  attn_h = _strictly_causal_joint_chunk_attn_v3(
      q_h, k_loc_prev, v_loc_prev, k_loc_h, v_loc_h, k_glob_g, v_glob_g,
      doc_ids_c, prev_loc_doc, doc_glob_buf, chunk_idx, core_params["attn_sink"], cfg
  )
  attn_h = _apply_attn_xsa(attn_h, v_loc_h, cfg.attn_xsa_mode, eps)
  attn_t = jnp.swapaxes(attn_h, 1, 2)
  g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
  o_heads = (attn_t.astype(jnp.float32) * g_sig + o_bypass.astype(jnp.float32)).astype(dtype)

  dx_a = w_o_mod.apply({"params": core_params["w_o"]}, o_heads.reshape(bsz, w, hq * dh))
  x_f32 = _depth_scaled_x_update(x_f32, dx_a, ctrl_params["post_attn_x"], write_idx_start + 2, eps)
  m_f32 = _depth_scaled_m_update(m_f32, write_keys, o_heads, ctrl_params["post_attn_m"], write_idx_start + 2, eps)

  dx_af, mv_af = ffn_mod.apply({"params": core_params["attn_ffn"]}, x_f32)
  wk_af = ffn_ports_mod.apply({"params": ctrl_params["attn_ffn_ports"]}, x_f32.astype(dtype))
  x_f32 = _depth_scaled_x_update(x_f32, dx_af, ctrl_params["post_affn_x"], write_idx_start + 3, eps)
  m_f32 = _depth_scaled_m_update(m_f32, wk_af, mv_af, ctrl_params["post_affn_m"], write_idx_start + 3, eps)

  return x_f32, m_f32, next_mamba, next_m_last, k_loc_h, v_loc_h, next_conv_k, next_conv_v


# =============================================================================
# Direct 3-Group Global GQA Writer (NO TPA!) & External Engram Gate
# =============================================================================
class GlobalGQAWriterV3(nn.Module):
  """Direct native Global GQA KV writer reading `(K_g, V_g)` from `M` + `x` (zero TPA!)."""

  cfg: LoomYAMv3Config

  @nn.compact
  def __call__(
      self,
      x_f32: jax.Array,
      m_f32: jax.Array,
      doc_pos_c: jax.Array,
      doc_ids_c: jax.Array | None = None,
      prev_conv_k: jax.Array | None = None,
      prev_conv_v: jax.Array | None = None,
      prev_conv_doc_ids: jax.Array | None = None,
      apply_rope: jax.Array | bool = True,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    cfg = self.cfg
    bsz, w, _ = x_f32.shape
    hkv, dh = cfg.n_global_kv_heads, cfg.head_dim
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps

    x_n = RMSNorm(eps=eps, name="kv_x_norm")(x_f32.astype(dtype))
    m_n = _m_frobenius_rms_norm(m_f32, eps).astype(dtype)

    ports = LoomPortGenerator(
        n_ports=2 * hkv,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=eps,
        name="kv_mread_ports",
    )(x_n)
    reads = loom_mread(m_n, ports)  # [B, W, 2*H_kv, d_h]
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

    conv_kw = self.param("conv_k_glob", identity_conv_init, (cfg.kv_conv_kernel, hkv, dh), jnp.float32)
    conv_vw = self.param("conv_v_glob", identity_conv_init, (cfg.kv_conv_kernel, hkv, dh), jnp.float32)
    k_raw, next_ck = causal_conv1d_short_doc(
        k_raw, conv_kw, prev_conv_k, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
    )
    v_raw, next_cv = causal_conv1d_short_doc(
        v_raw, conv_vw, prev_conv_v, doc_ids=doc_ids_c, prev_doc_ids=prev_conv_doc_ids
    )

    k_normed = RMSNorm(eps=eps, name="k_glob_norm")(k_raw)
    k_rope = apply_partial_rope(k_normed, doc_pos_c, cfg.rope_fraction, cfg.rope_theta)
    k_out = jnp.where(jnp.asarray(apply_rope, dtype=jnp.bool_), k_rope, k_normed)

    # Return [B, H_kv, W, d_h] directly ready for native GQA SDPA!
    return jnp.swapaxes(k_out, 1, 2), jnp.swapaxes(v_raw, 1, 2), next_ck, next_cv


class ExternalEngramGateV3(nn.Module):
  """Two-branch noise-aware External Engram Gate (`@L02`, FP32 streams, doc-isolated conv)."""

  cfg: LoomYAMv3Config

  @nn.compact
  def __call__(
      self,
      x_f32: jax.Array,
      m_f32: jax.Array,
      engram_23: jax.Array,
      engram_2: jax.Array,
      prev_conv: jax.Array | None = None,
      doc_ids: jax.Array | None = None,
      prev_conv_doc_ids: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    d_model = self.cfg.d_model
    dtype = self.cfg.dtype
    eps = self.cfg.rms_norm_eps

    x_norm = RMSNorm(eps=eps, name="x_norm")(x_f32.astype(dtype)).astype(jnp.float32)
    e23_norm = RMSNorm(eps=eps, name="e23_norm")(engram_23.astype(dtype))
    e2_norm = RMSNorm(eps=eps, name="e2_norm")(engram_2.astype(dtype))

    k23 = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_k23")(e23_norm)
    v23 = nn.Dense(
        d_model, use_bias=False, kernel_init=nn.initializers.zeros,
        dtype=dtype, param_dtype=jnp.float32, name="w_v23",
    )(e23_norm)
    k23_n = k23.astype(jnp.float32) * jax.lax.rsqrt(
        jnp.mean(jnp.square(k23.astype(jnp.float32)), axis=-1, keepdims=True) + eps
    )
    g23 = jax.nn.sigmoid(jnp.sum(x_norm * k23_n, axis=-1, keepdims=True) / math.sqrt(d_model))

    k2 = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_k2")(e2_norm)
    v2 = nn.Dense(
        d_model, use_bias=False, kernel_init=nn.initializers.zeros,
        dtype=dtype, param_dtype=jnp.float32, name="w_v2",
    )(e2_norm)
    k2_n = k2.astype(jnp.float32) * jax.lax.rsqrt(
        jnp.mean(jnp.square(k2.astype(jnp.float32)), axis=-1, keepdims=True) + eps
    )
    g2 = jax.nn.sigmoid(jnp.sum(x_norm * k2_n, axis=-1, keepdims=True) / math.sqrt(d_model))

    v_clean = (g23 * v23.astype(jnp.float32) + g2 * v2.astype(jnp.float32)).astype(dtype)
    conv_w = self.param(
        "conv_engram", identity_conv_init, (self.cfg.external_engram_conv_kernel, d_model), jnp.float32
    )
    conv_out, next_conv = causal_conv1d_short_doc(
        v_clean, conv_w, prev_conv, doc_ids=doc_ids, prev_doc_ids=prev_conv_doc_ids
    )
    delta = jax.nn.silu(conv_out.astype(jnp.float32))
    # Exact step-0 identity (v23 & v2 zero-init) so unit-scale x & M are untouched at init!
    x_out = x_f32.astype(jnp.float32) + delta

    n_mw = self.cfg.external_engram_m_writes
    if n_mw > 0:
      m_vals = nn.Dense(
          n_mw * self.cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="delta_to_m"
      )(delta.astype(dtype)).reshape(x_f32.shape[0], x_f32.shape[1], n_mw, self.cfg.head_dim)
      m_keys = LoomPortGenerator(
          n_ports=n_mw, d_k=self.cfg.loom_d_k, ctrl_rank=self.cfg.loom_ctrl_rank,
          dtype=dtype, dyn_gate_init_bias=self.cfg.loom_dyn_gate_init_bias, eps=eps,
          name="engram_mwrite_ports",
      )(x_out.astype(dtype))
      dm = jnp.einsum("bwhk,bwhd->bwkd", m_keys, m_vals, preferred_element_type=jnp.float32)
      m_out = (m_f32.astype(jnp.float32) + dm).astype(m_f32.dtype)
    else:
      m_out = m_f32
    return x_out, m_out, next_conv


# =============================================================================
# Pure YOCO Global Cross-Attention Coda Layer (No Mamba-3, No Local KV!)
# =============================================================================
class YOCOCodaAttentionLayerV3(nn.Module):
  """Pure YOCO Global Cross-Attention layer reading shared `g2` `(K_g2, V_g2)` + SwiGLU FFN."""

  cfg: LoomYAMv3Config
  write_m: bool = True

  @nn.compact
  def __call__(
      self,
      x_f32: jax.Array,
      m_f32: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
      q_global_pos: jax.Array,
      doc_pos_c: jax.Array,
      doc_ids_c: jax.Array,
      doc_glob_buf: jax.Array,
      write_idx_start: int,
  ) -> tuple[jax.Array, jax.Array]:
    cfg = self.cfg
    bsz, w, _ = x_f32.shape
    hq, hkv, dh, g = cfg.n_heads, cfg.n_global_kv_heads, cfg.head_dim, cfg.global_kv_groups
    dtype = cfg.dtype
    eps = cfg.rms_norm_eps

    x_n = RMSNorm(eps=eps, name="attn_norm")(x_f32.astype(dtype))
    n_read = 2 * hq  # Q + o_bypass (K, V come straight from shared YOCO g2 cache!)
    n_total = n_read + (hq if self.write_m else 0)
    all_ports = LoomPortGenerator(
        n_ports=n_total, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, name="coda_ports",
    )(x_n)
    m_read_in = _m_frobenius_rms_norm(m_f32, eps).astype(dtype)
    reads = loom_mread(m_read_in, all_ports[:, :, :n_read, :])
    q_m = reads[:, :, :hq, :]
    o_bypass = reads[:, :, hq:, :]

    g_q = (2.0 * jax.nn.sigmoid(
        self.param("q_m_scale_logit", nn.initializers.zeros, (hq, dh), jnp.float32)
    )).astype(dtype)[None, None, :, :]
    q = g_q * q_m + nn.Dense(
        hq * dh, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_q_ctrl"
    )(x_n).reshape(bsz, w, hq, dh)
    q = RMSNorm(eps=eps, name="q_norm")(q)
    if cfg.coda_rope:
      q = apply_partial_rope(q, doc_pos_c, cfg.rope_fraction, cfg.rope_theta)

    attn_sink = self.param("attn_sink", nn.initializers.zeros, (hq,), jnp.float32)
    t_glob = k_glob.shape[2]
    q_h = jnp.swapaxes(q, 1, 2)  # [B, H_q, W_or_T, d_h]

    if w == t_glob and cfg.use_splash_for(t_glob, t_glob):
      # Full-sequence strictly-causal (s < t) YOCO cross-attention via Pallas Splash Attention!
      from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

      is_mqa = hkv == 1
      kern = _make_v3_coda_splash_kernel(
          hq, t_glob, is_mqa=is_mqa, block_size=cfg.splash_block_size, interpret=cfg.splash_interpret
      )
      q_scaled = (q_h * (dh ** -0.5)).astype(q.dtype)
      sinks_f32 = attn_sink.astype(jnp.float32)

      def _run_coda_one(qi, ki, vi, di):
        seg = splash_attention_kernel.SegmentIds(q=di, kv=di)
        if is_mqa:
          return kern(qi, ki[0], vi[0], segment_ids=seg, sinks=sinks_f32)
        return kern(qi, ki, vi, segment_ids=seg, sinks=sinks_f32)

      out_h = jax.vmap(_run_coda_one)(q_scaled, k_glob, v_glob, doc_ids_c).astype(jnp.float32)
      v_self_h = v_glob
    else:
      # Exact FP32 reference SDPA (used on CPU/tiny configs or chunked naive fallback)
      q_g = q_h.reshape(bsz, hkv, g, w, dh)
      k_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]  # [1, T]
      causal = k_pos < q_global_pos[:, None]  # [W, T]
      same_doc = doc_ids_c[:, :, None] == doc_glob_buf[:, None, :]  # [B, W, T]
      mask = causal[None, :, :] & same_doc  # [B, W, T]
      has_any = jnp.any(mask, axis=-1)[:, None, None, :]  # [B, 1, 1, W]

      out_f32, lse_f32 = _masked_sdpa_with_lse(
          q_g, k_glob, v_glob, mask[:, None, None, :, :], dh ** -0.5
      )
      sink_scale = jax.nn.sigmoid(lse_f32 - attn_sink.reshape(hkv, g)[None, :, :, None])
      out_h = jnp.where(has_any[..., None], out_f32 * sink_scale[..., None], 0.0).reshape(bsz, hq, w, dh)
      v_self_h = jax.lax.dynamic_slice(v_glob, (0, 0, q_global_pos[0], 0), (bsz, hkv, w, dh))

    out_h = _apply_attn_xsa(out_h, v_self_h, cfg.attn_xsa_mode, eps)
    attn_t = jnp.swapaxes(out_h, 1, 2)

    gate_logits = nn.Dense(hq, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_gate")(x_n)
    g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
    o_heads = (attn_t * g_sig + o_bypass.astype(jnp.float32)).astype(dtype)

    dx_a = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_o")(
        o_heads.reshape(bsz, w, hq * dh)
    )
    post_ax = self.param("post_attn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    x_f32 = _depth_scaled_x_update(x_f32, dx_a, post_ax, write_idx_start, eps)
    if self.write_m:
      post_am = self.param("post_attn_m", nn.initializers.ones, (dh,), jnp.float32)
      m_f32 = _depth_scaled_m_update(m_f32, all_ports[:, :, n_read:, :], o_heads, post_am, write_idx_start, eps)

    dx_f, mv_f = SwiGLUFFNCoreV3(cfg, write_m=self.write_m, name="coda_ffn")(x_f32)
    post_fx = self.param("post_ffn_x", nn.initializers.ones, (cfg.d_model,), jnp.float32)
    x_f32 = _depth_scaled_x_update(x_f32, dx_f, post_fx, write_idx_start + 1, eps)
    if self.write_m and mv_f is not None:
      wk_f = LoomPortGenerator(
          n_ports=cfg.ffn_m_writes, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
          dtype=dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias, eps=eps, name="coda_ffn_ports",
      )(x_f32.astype(dtype))
      post_fm = self.param("post_ffn_m", nn.initializers.ones, (dh,), jnp.float32)
      m_f32 = _depth_scaled_m_update(m_f32, wk_f, mv_f, post_fm, write_idx_start + 1, eps)

    return x_f32, m_f32


# =============================================================================
# Trunk Boundary Carry & Chunk-W Recurrent Trunk Step (Custom VJP)
# =============================================================================
class LoomV3TrunkBoundary(NamedTuple):
  prev_loc_k: jax.Array       # [B, n_exec_trunk_blocks, H_kv, W, d_h]
  prev_loc_v: jax.Array       # [B, n_exec_trunk_blocks, H_kv, W, d_h]
  prev_conv_k: jax.Array      # [B, n_exec_trunk_blocks, K-1, H_kv, d_h]
  prev_conv_v: jax.Array      # [B, n_exec_trunk_blocks, K-1, H_kv, d_h]
  prev_glob_conv_k: jax.Array # [B, G, K-1, H_kv, d_h]
  prev_glob_conv_v: jax.Array # [B, G, K-1, H_kv, d_h]
  prev_mamba: Mamba3State     # [B, n_exec_trunk_blocks, ...]
  prev_m_shift: jax.Array     # [B, n_exec_trunk_blocks, d_k, d_h] FP32
  prev_engram_conv: jax.Array # [B, Ke-1, d_model]
  prev_loc_doc: jax.Array     # [B, W] int32 (doc_ids of previous chunk; -1 before chunk 0)


def make_zero_v3_trunk_boundary(bsz: int, cfg: LoomYAMv3Config) -> LoomV3TrunkBoundary:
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


class LoomV3RecurrentTrunkStep(nn.Module):
  """One Chunk-W recurrent trunk step over `trunk_block_schedule` + 6-Group Global MQA write."""

  cfg: LoomYAMv3Config

  def setup(self) -> None:
    cfg = self.cfg
    self.emb_norm = RMSNorm(eps=cfg.rms_norm_eps)
    self.m_init_proj = nn.Dense(
        cfg.loom_d_k * cfg.head_dim, use_bias=False, dtype=cfg.dtype, param_dtype=jnp.float32
    )
    self.m_init_scale = self.param("m_init_scale", nn.initializers.ones, (cfg.head_dim,), jnp.float32)

    # Weight-tied physical trunk block cores (size = n_trunk_blocks = 4)
    self.trunk_cores_vmap = nn.vmap(
        TrunkBlockCoreV3,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0),
        out_axes=0,
        methods=["init_core_params"],
    )(cfg, name="trunk_cores")

    # Per-execution lightweight routing & depth-scaled post-norms (size = n_exec_trunk_blocks = 13)
    self.exec_ctrls_vmap = nn.vmap(
        ExecBlockControlV3,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0),
        out_axes=0,
        methods=["init_ctrl_params"],
    )(cfg, name="exec_ctrls")

    # Global MQA/GQA Writers
    self.glob_kv_vmap = nn.vmap(
        GlobalGQAWriterV3,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0, None, None, 0, 0, None, 0),
        out_axes=(0, 0, 0, 0),
    )(cfg, name="glob_kv_writers")

    if cfg.use_external_engram:
      self.ext_engram = ExternalEngramGateV3(cfg, name="ext_engram")

  def __call__(
      self,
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
      m_f32 = (m_raw * m_inv * self.m_init_scale[None, None, None, :]).astype(m_dtype)
      k_pad = max(cfg.kv_conv_kernel - 1, 0)
      _ = self.glob_kv_vmap(
          jnp.zeros((n_g, 1, 1, d_model), dtype=dtype),
          jnp.zeros((n_g, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype),
          jnp.zeros((1, 1), dtype=jnp.int32),
          jnp.zeros((1, 1), dtype=jnp.int32),
          jnp.zeros((n_g, 1, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
          jnp.zeros((n_g, 1, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype),
          jnp.zeros((1, k_pad), dtype=jnp.int32),
          jnp.ones((n_g,), dtype=jnp.bool_),
      )
      zero_k_glob = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim), dtype=dtype)
      zero_v_glob = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim), dtype=dtype)
      return x_f32, m_f32, zero_k_glob, zero_v_glob, boundary

    # Write n = 1: exact unit-RMS initial streams x (FP32) and M (stored in m_dtype, updated in FP32)
    x_f32 = self.emb_norm(tok_emb_c).astype(jnp.float32)
    m_raw = self.m_init_proj(tok_emb_c).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim).astype(jnp.float32)
    m_inv = jax.lax.rsqrt(jnp.mean(jnp.square(m_raw), axis=(-2, -1), keepdims=True) + eps)
    m_f32 = (m_raw * m_inv * self.m_init_scale[None, None, None, :]).astype(m_dtype)

    core_params = self.variables["params"]["trunk_cores"]
    ctrl_params = self.variables["params"]["exec_ctrls"]
    has_ext = cfg.use_external_engram and (engram23_c is not None) and (engram2_c is not None)
    ext_params = self.variables["params"]["ext_engram"] if has_ext else None
    ext_eval = ExternalEngramGateV3(cfg, parent=None) if has_ext else None

    k_pad = max(cfg.kv_conv_kernel - 1, 0)
    e_pad = max(cfg.external_engram_conv_kernel - 1, 0)
    prev_doc_id = boundary.prev_loc_doc[:, -1]  # [B] (-1 at chunk 0)
    prev_conv_doc_ids = boundary.prev_loc_doc[:, -k_pad:] if k_pad > 0 else jnp.zeros((bsz, 0), dtype=jnp.int32)
    prev_eng_doc_ids = boundary.prev_loc_doc[:, -e_pad:] if e_pad > 0 else jnp.zeros((bsz, 0), dtype=jnp.int32)

    phys_blk_xs = jnp.array(cfg.trunk_block_schedule, dtype=jnp.int32)
    kv_grp_xs = jnp.array([cfg.trunk_kv_group_of_block[b] for b in cfg.trunk_block_schedule], dtype=jnp.int32)
    exec_idx_xs = jnp.arange(n_eb, dtype=jnp.int32)
    # 4 sublayer writes per 2-layer trunk block: Mamba(0), Mamba-FFN(1), Attn(2), Attn-FFN(3), starting at n=2
    write_idx_xs = 2 + 4 * exec_idx_xs

    # Sparse Global KV tap buffer: only unique internal taps (< n_eb - 1) are buffered via lax.cond
    # (avoids rewriting a full [G, B, W, d_k, d_h] buffer on all 13 scan iterations!); taps at
    # Trunk exit (n_eb - 1) read directly from (x_out, m_out).
    end_exec = n_eb - 1
    early_execs = tuple(sorted({eb for eb in cfg.kv_write_after_exec_blocks if eb < end_exec}))
    n_early = len(early_execs)
    early_slot_map = {eb: idx for idx, eb in enumerate(early_execs)}
    tap_slot_xs = jnp.array([early_slot_map.get(i, -1) for i in range(n_eb)], dtype=jnp.int32)

    x_taps0 = jnp.zeros((n_early, bsz, w, d_model), dtype=dtype)
    m_taps0 = jnp.zeros((n_early, bsz, w, cfg.loom_d_k, cfg.head_dim), dtype=m_dtype)

    mamba_prev_xs = jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), boundary.prev_mamba)
    mshift_prev_xs = jnp.swapaxes(boundary.prev_m_shift, 0, 1)
    kl_prev_xs = jnp.swapaxes(boundary.prev_loc_k, 0, 1)
    vl_prev_xs = jnp.swapaxes(boundary.prev_loc_v, 0, 1)
    ck_prev_xs = jnp.swapaxes(boundary.prev_conv_k, 0, 1)
    cv_prev_xs = jnp.swapaxes(boundary.prev_conv_v, 0, 1)

    def _exec_block_body(carry, bxs):
      x_c, m_c, ec_c, xt_buf, mt_buf = carry
      e_idx, phys_b, kv_g, w_start, tap_slot, c_p, mp_prev, ms_prev, kl_p, vl_p, ck_p, cv_p = bxs

      cp = jax.tree.map(lambda a: a[phys_b], core_params)
      kg_g = k_glob_buf[:, kv_g]  # [B, H_kv, T, d_h]
      vg_g = v_glob_buf[:, kv_g]

      x_c, m_c, m_next, ms_next, kl_n, vl_n, ck_n, cv_n = _apply_trunk_block_v3(
          cp, c_p, x_c, m_c, doc_ids_c, doc_pos_c, prev_doc_id, prev_conv_doc_ids,
          boundary.prev_loc_doc, chunk_idx, w_start, mp_prev, ms_prev,
          kl_p, vl_p, ck_p, cv_p, kg_g, vg_g, doc_glob_buf, cfg,
      )

      # Fire ExternalEngramGate ONCE right after Prologue B0 (before Loop Pass 1)!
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

      # Record internal Global KV tap ONLY on the exact matching execution steps (0 bytes touched otherwise!)
      if n_early > 0:
        xt_buf, mt_buf = jax.lax.cond(
            tap_slot >= 0,
            lambda op: (
                jax.lax.dynamic_update_index_in_dim(op[0], x_c.astype(dtype), tap_slot, axis=0),
                jax.lax.dynamic_update_index_in_dim(op[1], m_c, tap_slot, axis=0),
            ),
            lambda op: op,
            (xt_buf, mt_buf),
        )

      return (x_c, m_c, ec_c, xt_buf, mt_buf), (m_next, ms_next, kl_n, vl_n, ck_n, cv_n)

    _scan_body = (
        jax.checkpoint(_exec_block_body, prevent_cse=False)
        if cfg.should_remat_trunk_blocks
        else _exec_block_body
    )
    (x_out, m_out, next_ec, x_early, m_early), (mamba_xs, ms_xs, kl_xs, vl_xs, ck_xs, cv_xs) = jax.lax.scan(
        _scan_body,
        (x_f32, m_f32, boundary.prev_engram_conv, x_taps0, m_taps0),
        (exec_idx_xs, phys_blk_xs, kv_grp_xs, write_idx_xs, tap_slot_xs, ctrl_params,
         mamba_prev_xs, mshift_prev_xs, kl_prev_xs, vl_prev_xs, ck_prev_xs, cv_prev_xs),
    )

    x_out_d = x_out.astype(dtype)
    x_taps = jnp.stack(
        [x_out_d if eb == end_exec else x_early[early_slot_map[eb]] for eb in cfg.kv_write_after_exec_blocks],
        axis=0,
    )
    m_taps = jnp.stack(
        [m_out if eb == end_exec else m_early[early_slot_map[eb]] for eb in cfg.kv_write_after_exec_blocks],
        axis=0,
    )

    # Direct G-Group Global MQA/GQA KV write ([B, G, H_glob_kv, W, d_h])
    # Trunk global groups always stay RoPE-matched to Trunk Q/K_loc; only Coda groups toggle on coda_rope.
    coda_grps = set(cfg.coda_kv_group_of_layer)
    apply_rope_g = jnp.array(
        [(g not in coda_grps) or cfg.coda_rope for g in range(n_g)], dtype=jnp.bool_
    )
    new_k_g, new_v_g, next_gck_g, next_gcv_g = self.glob_kv_vmap(
        x_taps,
        m_taps,
        doc_pos_c,
        doc_ids_c,
        jnp.swapaxes(boundary.prev_glob_conv_k, 0, 1),
        jnp.swapaxes(boundary.prev_glob_conv_v, 0, 1),
        prev_conv_doc_ids,
        apply_rope_g,
    )
    new_k_glob = jnp.swapaxes(new_k_g, 0, 1)  # [B, G, H_glob_kv, W, d_h]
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


def _loom_v3_trunk_fwd(
    trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg: LoomYAMv3Config
):
  trunk = LoomV3RecurrentTrunkStep(cfg, parent=None)
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size
  seq_len = m_chunks * w
  dtype = cfg.dtype
  n_g = cfg.n_global_kv_groups

  k_buf0 = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  v_buf0 = jnp.zeros((bsz, n_g, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  bnd0 = make_zero_v3_trunk_boundary(bsz, cfg)

  def _body(carry, xs):
    kb, vb, bnd = carry
    c, tok_c, e23_c, e2_c, doc_c, pos_c = xs
    x_c, m_c, nk, nv, next_bnd = trunk.apply(
        {"params": trunk_params}, tok_c, e23_c, e2_c, doc_c, pos_c, doc_glob_buf, bnd, kb, vb, c
    )
    kb = jax.lax.dynamic_update_slice(kb, nk, (0, 0, 0, c * w, 0))
    vb = jax.lax.dynamic_update_slice(vb, nv, (0, 0, 0, c * w, 0))
    return (kb, vb, next_bnd), (x_c, m_c, bnd)

  xs = (jnp.arange(m_chunks, dtype=jnp.int32), tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks)
  (k_buf, v_buf, _), (x_chunks, m_chunks_out, all_bnd_in) = jax.lax.scan(_body, (k_buf0, v_buf0, bnd0), xs)
  return (x_chunks, m_chunks_out, k_buf, v_buf), (
      trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, all_bnd_in, k_buf, v_buf
  )


def _loom_v3_trunk_bwd(cfg: LoomYAMv3Config, residuals, cotangents):
  trunk = LoomV3RecurrentTrunkStep(cfg, parent=None)
  (
      trunk_params, tok_chunks, e23_chunks, e2_chunks,
      doc_chunks, pos_chunks, doc_glob_buf, all_bnd_in, k_buf, v_buf
  ) = residuals
  dx_chunks, dm_chunks, dk_init, dv_init = cotangents
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size
  n_g = cfg.n_global_kv_groups

  dp0 = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=jnp.float32), trunk_params)
  dk0 = dk_init.astype(jnp.float32)
  dv0 = dv_init.astype(jnp.float32)
  dbnd0 = make_zero_v3_trunk_boundary(bsz, cfg)
  # Non-differentiable int32 boundary field gets zero float/int tangent cleanly via stop_gradient
  def _zero_int_tangent(bnd):
    return bnd._replace(prev_loc_doc=jnp.zeros_like(bnd.prev_loc_doc))

  dbnd0 = _zero_int_tangent(dbnd0)

  def _rev(carry, xs):
    dp, dka, dva, dbnd_next = carry
    c, tok_c, e23_c, e2_c, doc_c, pos_c, bnd_c, dx_c, dm_c = xs
    dnk_f32 = jax.lax.dynamic_slice(dka, (0, 0, 0, c * w, 0), (bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim))
    dnv_f32 = jax.lax.dynamic_slice(dva, (0, 0, 0, c * w, 0), (bsz, n_g, cfg.n_global_kv_heads, w, cfg.head_dim))

    def _one(p, tok, e23, e2, bnd_diff, kb, vb):
      bnd_full = bnd_diff._replace(prev_loc_doc=bnd_c.prev_loc_doc)
      x_o, m_o, nk_o, nv_o, nb_o = trunk.apply(
          {"params": p}, tok, e23, e2, doc_c, pos_c, doc_glob_buf, bnd_full, kb, vb, c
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
      jnp.arange(m_chunks, dtype=jnp.int32), tok_chunks, e23_chunks, e2_chunks,
      doc_chunks, pos_chunks, all_bnd_in, dx_chunks, dm_chunks,
  )
  (dp, _, _, _), (dtok, de23, de2) = jax.lax.scan(_rev, (dp0, dk0, dv0, dbnd0), xs, reverse=True)
  dp = jax.tree.map(lambda g, p: g.astype(p.dtype), dp, trunk_params)
  return dp, dtok, de23, de2, None, None, None


@partial(jax.custom_vjp, nondiff_argnames=("cfg",))
def _run_loom_v3_trunk_custom_vjp(
    trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg: LoomYAMv3Config
):
  out, _ = _loom_v3_trunk_fwd(
      trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_glob_buf, cfg
  )
  return out


_run_loom_v3_trunk_custom_vjp.defvjp(_loom_v3_trunk_fwd, _loom_v3_trunk_bwd)


# =============================================================================
# Pure YOCO Global Cross-Attention Coda (100% Parallel Across Chunks!)
# =============================================================================
class LoomV3YOCOCoda(nn.Module):
  """4-layer Pure YOCO Global Cross-Attn Coda reading tied 2-layer MQA groups (chunk-checkpointed)."""

  cfg: LoomYAMv3Config

  def setup(self) -> None:
    cfg = self.cfg
    self.layers = [
        YOCOCodaAttentionLayerV3(cfg, write_m=(i < cfg.n_coda_layers - 1), name=f"coda_layer_{i}")
        for i in range(cfg.n_coda_layers)
    ]
    self.final_norm = RMSNorm(eps=cfg.rms_norm_eps)
    if not cfg.tie_embeddings:
      self.lm_head = nn.Dense(
          cfg.vocab_size, use_bias=False, dtype=cfg.dtype, param_dtype=jnp.float32, name="lm_head"
      )

  def _eval_chunk(
      self,
      x_c: jax.Array,
      m_c: jax.Array,
      k_glob_all: jax.Array,
      v_glob_all: jax.Array,
      doc_c: jax.Array,
      pos_c: jax.Array,
      doc_glob_buf: jax.Array,
      chunk_idx: jax.Array,
  ) -> jax.Array:
    w = self.cfg.chunk_size
    q_global_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)
    base_write_idx = 2 + 4 * self.cfg.n_exec_trunk_blocks
    for i, layer in enumerate(self.layers):
      g_i = self.cfg.coda_kv_group_of_layer[i]
      x_c, m_c = layer(
          x_c, m_c, k_glob_all[:, g_i], v_glob_all[:, g_i], q_global_pos, pos_c, doc_c, doc_glob_buf,
          write_idx_start=base_write_idx + 2 * i,
      )
    return self.final_norm(x_c.astype(self.cfg.dtype))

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
    m_num, bsz, w, d_model = x_chunks.shape
    seq_len = m_num * w
    if self.is_initializing():
      h0 = self._eval_chunk(
          x_chunks[0], m_chunks[0], k_glob_coda, v_glob_coda,
          doc_chunks[0], pos_chunks[0], doc_glob_buf, jnp.array(0, dtype=jnp.int32),
      )
      if not self.cfg.tie_embeddings:
        _ = self.lm_head(h0)
      return jnp.broadcast_to(h0[:, None, :, :], (bsz, m_num, w, d_model)).reshape(bsz, seq_len, d_model)

    if self.cfg.use_splash_for(seq_len, seq_len):
      # Purely parallel full-sequence YOCO Coda under Pallas Splash Attention:
      # 1 single pass at [B, T] (8x larger FFN/proj matmuls, 50% strictly-causal tile skip, zero remat!).
      x_full = jnp.swapaxes(x_chunks, 0, 1).reshape(bsz, seq_len, d_model)
      m_full = jnp.swapaxes(m_chunks, 0, 1).reshape(bsz, seq_len, self.cfg.loom_d_k, self.cfg.head_dim)
      pos_full = jnp.swapaxes(pos_chunks, 0, 1).reshape(bsz, seq_len)
      q_global_pos = jnp.arange(seq_len, dtype=jnp.int32)
      base_write_idx = 2 + 4 * self.cfg.n_exec_trunk_blocks
      for i, layer in enumerate(self.layers):
        g_i = self.cfg.coda_kv_group_of_layer[i]
        x_full, m_full = layer(
            x_full, m_full, k_glob_coda[:, g_i], v_glob_coda[:, g_i],
            q_global_pos, pos_full, doc_glob_buf, doc_glob_buf,
            write_idx_start=base_write_idx + 2 * i,
        )
      return self.final_norm(x_full.astype(self.cfg.dtype))

    # Fallback: chunk-checkpointed naive SDPA (keeps HBM bounded when Splash is off at long T)
    eval_ckpt = nn.remat(
        LoomV3YOCOCoda._eval_chunk,
        static_argnums=(),
        prevent_cse=False,
    )
    h_list = []
    for c in range(m_num):
      h_c = eval_ckpt(
          self,
          x_chunks[c], m_chunks[c], k_glob_coda, v_glob_coda,
          doc_chunks[c], pos_chunks[c], doc_glob_buf, jnp.array(c, dtype=jnp.int32),
      )
      h_list.append(h_c)
    return jnp.concatenate(h_list, axis=1)


# =============================================================================
# Top-Level Loom-YAM v3 Model
# =============================================================================
class LoomYAMv3Model(nn.Module):
  """Top-level Loom-YAM v3 model with 3-Group Shared Global GQA & 4-Point Doc Isolation."""

  cfg: LoomYAMv3Config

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
    self.trunk = LoomV3RecurrentTrunkStep(cfg, name="trunk")
    self.coda = LoomV3YOCOCoda(cfg, name="coda")

  def __call__(
      self,
      input_ids: jax.Array,
      targets: jax.Array | None = None,
      engram_23: jax.Array | None = None,
      engram_2: jax.Array | None = None,
      donor_embed: jax.Array | None = None,
      doc_ids: jax.Array | None = None,
      doc_positions: jax.Array | None = None,
      use_custom_vjp: bool = True,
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
      bnd0 = make_zero_v3_trunk_boundary(bsz, cfg)
      k_buf0 = jnp.zeros((bsz, cfg.n_global_kv_groups, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      v_buf0 = jnp.zeros((bsz, cfg.n_global_kv_groups, cfg.n_global_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      x0, m0, nk0, nv0, _ = self.trunk(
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
      if use_custom_vjp:
        x_chunks, m_chunks_out, k_buf, v_buf = _run_loom_v3_trunk_custom_vjp(
            trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_ids, cfg
        )
      else:
        (x_chunks, m_chunks_out, k_buf, v_buf), _ = _loom_v3_trunk_fwd(
            trunk_params, tok_chunks, e23_chunks, e2_chunks, doc_chunks, pos_chunks, doc_ids, cfg
        )

    hidden = self.coda(x_chunks, m_chunks_out, k_buf, v_buf, doc_chunks, pos_chunks, doc_ids)

    # lm_w has shape [vocab_size, d_model] matching chunked_linear_cross_entropy
    if cfg.tie_embeddings:
      lm_w = self.variables["params"]["tok_emb"]["embedding"]
    else:
      lm_w = self.variables["params"]["coda"]["lm_head"]["kernel"].T

    if targets is not None:
      # Mask cross-document <EOS of Doc A> -> <first token of unrelated Doc B> targets
      # while keeping prediction OF <EOS> from the final content token of Doc A!
      loss_mask = (
          (input_ids != cfg.eos_token_id).astype(jnp.float32)
          if cfg.eos_token_id is not None
          else None
      )
      return chunked_linear_cross_entropy(hidden, lm_w, targets, chunk_size=w, token_mask=loss_mask)
    return jnp.einsum("btd,vd->btv", hidden, lm_w.astype(hidden.dtype), preferred_element_type=jnp.float32)


# =============================================================================
# MiMiMo From-Scratch Coupled Pass Initialization & Parameter Audit
# =============================================================================
def init_coupled_v3_params(
    params: dict[str, Any],
    cfg: LoomYAMv3Config,
    static_port_noise_std: float = 0.02,
    rng_key: jax.Array | None = None,
) -> dict[str, Any]:
  """Couple per-pass `exec_ctrls` initial weights to Pass 0 of each physical block.

  Per MiMiMo (arXiv:2612.13385), independent random inits on untied per-pass routing weaken
  from-scratch looped regularization. Starting Pass 1..K's `exec_ctrls` from Pass 0's exact
  controller weights (with tiny optional symmetry-breaking noise on `static_ports`) preserves
  shared-basin regularization while letting passes specialize smoothly during training.
  """
  import copy
  out = copy.deepcopy(params)
  exec_ctrls = out["trunk"]["exec_ctrls"]
  first_exec_of_phys: dict[int, int] = {}
  for e_idx, phys_b in enumerate(cfg.trunk_block_schedule):
    if phys_b not in first_exec_of_phys:
      first_exec_of_phys[phys_b] = e_idx

  if rng_key is None:
    rng_key = jax.random.PRNGKey(12345)

  def _couple_leaf(path_tuple, arr):
    nonlocal rng_key
    new_arr = arr
    is_static_port = any(
        getattr(p, "key", "") == "static_ports" for p in path_tuple
    )
    for e_idx, phys_b in enumerate(cfg.trunk_block_schedule):
      src_e = first_exec_of_phys[phys_b]
      if e_idx == src_e:
        continue
      val = arr[src_e]
      if is_static_port and static_port_noise_std > 0.0:
        rng_key, sk = jax.random.split(rng_key)
        val = val + static_port_noise_std * jax.random.normal(sk, val.shape, dtype=val.dtype)
      new_arr = new_arr.at[e_idx].set(val)
    return new_arr

  out["trunk"]["exec_ctrls"] = jax.tree_util.tree_map_with_path(_couple_leaf, exec_ctrls)
  return out


def count_v3_parameters(params: dict[str, Any]) -> dict[str, int]:
  """Return structured parameter breakdown for Loom-YAM v3."""
  def _sum(tree):
    return int(sum(x.size for x in jax.tree.leaves(tree)))

  total = _sum(params)
  tok = _sum(params.get("tok_emb", {}))
  donor = _sum(params.get("donor_proj", {})) + _sum(params.get("donor_norm", {}))
  trunk = params.get("trunk", {})
  trunk_cores = _sum(trunk.get("trunk_cores", {}))
  exec_ctrls = _sum(trunk.get("exec_ctrls", {}))
  glob_kv = _sum(trunk.get("glob_kv_writers", {}))
  ext_eng = _sum(trunk.get("ext_engram", {}))
  coda_tree = params.get("coda", {})
  lm_head_n = _sum(coda_tree.get("lm_head", {})) if isinstance(coda_tree, dict) else 0
  coda_only = _sum(coda_tree) - lm_head_n
  return {
      "total": total,
      "non_embedding": total - tok - lm_head_n,
      "tok_emb": tok,
      "lm_head": lm_head_n,
      "donor_adapter": donor,
      "trunk_cores_tied": trunk_cores,
      "exec_ctrls_per_pass": exec_ctrls,
      "glob_kv_writers": glob_kv,
      "ext_engram": ext_eng,
      "coda_yoco": coda_only,
  }


# =============================================================================
# Layout-Invariant Loom-YAM v3 Optimizer (Muon for Dense kernels only, AdamW no-WD for all else)
# =============================================================================
def _classify_v3_param_path(path: tuple[Any, ...], leaf: jax.Array) -> str:
  """Layout-invariant Muon/AdamW partition for Loom-YAM v3 (safe under `nn.vmap` stacking).

  Only genuine `nn.Dense` linear projection kernels (`leaf_name == "kernel"`, excluding `lm_head`)
  receive Muon (`2D [in, out]` or vmap-stacked `3D [batch, in, out]`, orthogonalized independently
  along `(in, out)`). Token embeddings (`tok_emb/embedding`), `lm_head`, and ALL scalar/vector/
  elementwise controls (`post_*`, `*/scale`, `*/bias`, `attn_sink`, `*_m_scale_logit`,
  `static_gate_logits`, `static_ports`, `conv_*`, Mamba-3 biases/skips/MIMO vectors) receive
  no-weight-decay AdamW regardless of whether they are stacked by `nn.vmap`.
  """
  keys = [str(getattr(k, "key", k)) for k in path]
  leaf_name = keys[-1]
  if "lm_head" in keys or "tok_emb" in keys or "embed" in keys or leaf_name == "embedding":
    return "adamw_no_wd"
  if leaf_name == "kernel" and leaf.ndim in (2, 3):
    return "muon"
  return "adamw_no_wd"


def build_v3_optimizer(params: Any, train_cfg: TrainConfig) -> optax.GradientTransformation:
  """Create layout-invariant Muon + no-WD AdamW optimizer for Loom-YAM v3."""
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

  labels = jax.tree_util.tree_map_with_path(_classify_v3_param_path, params)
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


# =============================================================================
# TPU v5e-8 Multi-Chip ZeRO-1 Training State & Step (Matches v2 Notebook API!)
# =============================================================================
def init_loom_v3_train_state(
    model_cfg: LoomYAMv3Config,
    train_cfg: TrainConfig,
    mesh: Mesh,
    couple_passes: bool = True,
):
  """Initialize FP32 master params (MiMiMo coupled passes) + Muon/AdamW ZeRO-1 state."""
  model = LoomYAMv3Model(model_cfg)
  rng_init, rng_couple = jax.random.split(jax.random.PRNGKey(train_cfg.seed))
  # Parameter shapes are sequence-length independent; 1 chunk avoids tracing T=2048 during init.
  dummy_ids = jnp.zeros((1, model_cfg.chunk_size), dtype=jnp.int32)
  param_shapes = jax.eval_shape(model.init, rng_init, dummy_ids)["params"]
  optimizer = build_v3_optimizer(param_shapes, train_cfg)
  opt_shapes = jax.eval_shape(optimizer.init, param_shapes)

  param_shardings = make_zero1_sharding_for_tree(param_shapes, mesh)
  opt_shardings = make_zero1_sharding_for_tree(opt_shapes, mesh)
  step_sharding = NamedSharding(mesh, P())

  @jax.jit(out_shardings=(step_sharding, param_shardings, opt_shardings))
  def _init(k_init, k_coup):
    p = model.init(k_init, dummy_ids)["params"]
    if couple_passes:
      p = init_coupled_v3_params(p, model_cfg, rng_key=k_coup)
    o = optimizer.init(p)
    return jnp.array(0, dtype=jnp.int32), p, o

  step, params, opt_state = _init(rng_init, rng_couple)
  return (step, params, opt_state), optimizer, (step_sharding, param_shardings, opt_shardings)


def _v3_valid_token_count(input_ids: jax.Array, eos_token_id: int | None) -> jax.Array:
  """Denominator for the model's loss: an EOS input, not an EOS target, is masked."""
  if eos_token_id is None:
    return jnp.asarray(input_ids.size, dtype=jnp.int32)
  return jnp.sum(input_ids != eos_token_id, dtype=jnp.int32)


def v3_window_loss(losses_and_counts: list[tuple[float, int]]) -> tuple[float, int]:
  """Combine host-side train or eval step means across a reporting window."""
  valid_tokens = sum(n for _, n in losses_and_counts)
  return sum(loss * n for loss, n in losses_and_counts) / max(valid_tokens, 1), valid_tokens


def make_loom_v3_train_step(
    model_cfg: LoomYAMv3Config,
    train_cfg: TrainConfig,
    optimizer: optax.GradientTransformation,
    mesh: Mesh,
    state_shardings: tuple[Any, Any, Any],
    use_donor_inputs: bool = False,
):
  """Explicit `shard_map` ZeRO-1 training step for Loom-YAM v3 (TPU v5e-8 & CUDA GPU)."""
  step_sharding, param_shardings, opt_shardings = state_shardings
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  donor_sharding = NamedSharding(mesh, P(None, "data", None, None))
  n_devices = mesh.size
  grad_out_specs = jax.tree.map(lambda s: s.spec, param_shardings)
  model = LoomYAMv3Model(model_cfg)

  loss_scale = 1024.0 if model_cfg.dtype == jnp.float16 else 1.0
  inv_loss_scale = jnp.asarray(1.0 / loss_scale, dtype=jnp.float32)

  def _reduce_scatter_leaf(g: jax.Array, pspec: P, count: jax.Array) -> jax.Array:
    # Convert the gradient of a local *mean* to a token sum only after the
    # backward pass. A raw token sum inside value_and_grad can overflow FP16.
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
        count = _v3_valid_token_count(mb_args[0], model_cfg.eos_token_id)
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


def make_loom_v3_eval_step(
    cfg: LoomYAMv3Config, mesh: Mesh, param_shardings: Any, use_donor_inputs: bool = False
):
  """Return the global mean loss and its valid-token count for one eval batch."""
  model = LoomYAMv3Model(cfg)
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
    count = _v3_valid_token_count(x, cfg.eos_token_id)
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
      _eval, in_shardings=(param_shardings, *(NamedSharding(mesh, s) for s in batch_specs)),
      out_shardings=(replicated, replicated),
  )


def create_v3_train_state(
    rng: jax.Array,
    model_cfg: LoomYAMv3Config,
    train_cfg: TrainConfig,
    couple_passes: bool = True,
):
  """Single-device helper for quick CPU/unit-test training checks."""
  model = LoomYAMv3Model(model_cfg)
  dummy_ids = jnp.zeros((1, model_cfg.seq_len), dtype=jnp.int32)
  rng_init, rng_couple = jax.random.split(rng)
  params = model.init(rng_init, dummy_ids)["params"]
  if couple_passes:
    params = init_coupled_v3_params(params, model_cfg, rng_key=rng_couple)
  tx = build_v3_optimizer(params, train_cfg)
  opt_state = tx.init(params)
  return model, tx, params, opt_state


def make_v3_train_step(
    model: LoomYAMv3Model,
    tx: optax.GradientTransformation,
    train_cfg: TrainConfig,
):
  """Single-device jitted micro-batch train step for CPU/unit-test checks."""
  grad_accum = train_cfg.grad_accum_steps

  def _loss_fn(params, x_b, y_b, e23_b, e2_b, donor_b):
    return model.apply(
        {"params": params}, x_b, targets=y_b, engram_23=e23_b, engram_2=e2_b, donor_embed=donor_b
    )

  grad_fn = jax.value_and_grad(_loss_fn)

  @jax.jit
  def _single_step(params, opt_state, batch):
    x_all = batch["input_ids"]
    y_all = batch["targets"]
    count = _v3_valid_token_count(x_all, model.cfg.eos_token_id)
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
        n_i = _v3_valid_token_count(xb, model.cfg.eos_token_id)
        return (l_acc + l_i * n_i, jax.tree.map(lambda a, b: a + b.astype(jnp.float32) * n_i, g_acc, g_i)), None
      (l_sum, g_sum), _ = jax.lax.scan(_mb_body, (jnp.array(0.0, dtype=jnp.float32), g0), (_r(x_all), _r(y_all), _r(e23_all), _r(e2_all), _r(donor_all)))
      denom = jnp.maximum(count, 1)
      loss = l_sum / denom
      grads = jax.tree.map(lambda g, p: (g / denom).astype(p.dtype), g_sum, params)
    grad_norm = optax.global_norm(grads)
    updates, new_opt_state = tx.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, {"loss": loss, "grad_norm": grad_norm, "valid_tokens": count}

  return _single_step
