"""Loom-YAM v2: Dual-Stream (Control x + Matrix M) Chunk-128 Hybrid Mamba-3 + TPA-KV Prototype.

Experimental v2 architecture combining:
  1. LoomFormer (arXiv:2611.30634) dual-stream vertical linear attention over a per-token
     matrix memory `M [B, W, d_k, head_dim]` (`head_dim = 128` minor-most -> 0% TPU T(8,128)
     padding) with ONE shared `D_r`-wide control bottleneck + ONE fused port GEMM per layer.
  2. Strictly causal (`s < t`) Joint-Softmax GQA (`Local SWA-128 < t` + `Global TPA <= t-128`)
     interwoven with per-head `o_bypass` (`o_i = Attn_{s<t} * sigmoid(g_i) + o_i^m`).
  3. Mamba-3 MIMO (`mamba3_headdim == head_dim == 128`) Layer 0 per block writing `128`-dim
     head outputs directly into `M` via `MWrite` (same O(1) SSM state size as `P=64`).
  4. `M -> TPAGlobalKVWriter`: reads `B_K, B_V` directly from `M` via `MRead` while `x`
     generates `A_K, A_V` (preserving 8.00x global KV compression).
  5. Two `FFN -> M` modes: `"fused_full"` (single wide SwiGLU + fused split `W_down`) and
     `"kronecker"` (rank-`r` Kronecker sum `sum_r A_r (x) B_r` exploiting `M`'s `128`-dim
     head subspaces, plus optional soft-capped SwiGLU).
  6. Two-branch noise-aware External Engram injection at Layer 2 (Branch 1: `[2+3-gram]`,
     Branch 2: `[2-gram]` fallback) — context-gated against `h_t` & zero-init BEFORE writing
     denoised features into `x` and `M` via `MWrite` (compatible with frozen Qwen4-35B-A3B
     INT4-mmapped 20B Engram streamed from CPU host RAM!).

Runs unmodified in JAX/Flax on Kaggle TPU v5e-8 (`bfloat16`), Kaggle CUDA T4x2 (`float16`),
and CPU (`float32`), without touching YAM v1 (`yam/model.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any, Literal, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import optax

from yam.attention import _NEG_INF, _masked_sdpa_with_lse
from yam.config import TrainConfig, YAMConfig
from yam.mamba3 import Mamba3Mixer, Mamba3State, make_zero_mamba3_state
from yam.model import chunked_linear_cross_entropy
from yam.nn_ops import (
    RMSNorm,
    apply_partial_rope,
    causal_conv1d_short,
    identity_conv_init,
    rms_norm_with_scale,
)
from yam.optim import build_optimizer
from yam.tpa_kv import expand_tpa_factors_to_gqa
from yam.train import _run_shard_map, make_zero1_sharding_for_tree


@dataclass(frozen=True)
class LoomYAMConfig:
  """Configuration for Loom-YAM v2 (TPU T(8,128)-aligned & CUDA T4-compatible)."""

  vocab_size: int = 32_768  # Clean pruned output vocab (or 50_304 GPT-2)
  seq_len: int = 2048
  chunk_size: int = 128

  d_model: int = 1024
  n_layers: int = 24
  n_blocks: int = 8  # 8 blocks x 3 layers (1 Mamba-3 + 2 Loom-Attn per block)
  drop_last_block_from_kv: bool = True
  # Optional weight-shared vertical loop schedule over physical trunk blocks (0..n_write_blocks-1).
  # Empty = standard 1x pass `(0, 1, ..., n_write_blocks - 1)`.
  # Example (small_150m 4-block 2-pass loop): `(0, 1, 2, 1, 2)` -> 12 physical / 18 effective layers!
  trunk_block_schedule: tuple[int, ...] = ()

  # Loom dual-stream parameters (all 128-aligned for TPU MXU!)
  loom_d_k: int = 32  # Matrix memory slots (32 or 64 -> [B, W, d_k, 128] = 0% padding)
  loom_ctrl_rank: int = 256  # Shared per-layer control bottleneck D_r (multiple of 128)
  loom_dyn_gate_init_bias: float = -3.0  # Start smoothly near static ports (LoomFormer Sec. 5)
  loom_mshift_at_block_start: bool = True

  # Mamba-3 MIMO (headdim == head_dim == 128 so Mamba-3 writes straight into M!)
  use_mamba3_first_layer: bool = True
  mamba3_d_state: int = 64
  mamba3_expand: int = 2
  mamba3_headdim: int = 128
  mamba3_ngroups: int = 1
  mamba3_mimo_rank: int = 4
  mamba3_rope_fraction: float = 0.5
  mamba3_chunk_size: int = 32
  mamba3_outproj_norm: bool = True

  # Attention (GQA 4:1, strictly causal s < t + o_bypass)
  n_heads: int = 16
  n_kv_heads: int = 4
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10_000.0
  kv_conv_kernel: int = 4

  # FFN -> M bridge
  d_ff: int = 2560  # 20 x 128
  ffn_m_mode: Literal["fused_full", "kronecker"] = "fused_full"
  ffn_m_writes: int = 8  # Number of 128-dim slots written into M per FFN
  ffn_kron_rank: int = 8  # Rank-r Kronecker sum when ffn_m_mode == "kronecker"
  ffn_act_cap: float = 0.0  # >0 enables soft-capped SwiGLU: cap * tanh(h / cap)

  # Unified Global TPA KV Writer (reads B_K, B_V directly from M!)
  tpa_rank_k: int = 8
  tpa_rank_v: int = 8
  kv_hop_gamma: float = 1.0

  # Two-branch noise-aware External Engram injection (Qwen4-35B-A3B compatible!)
  use_external_engram: bool = True
  external_engram_layer: int = 2  # 0-based Layer 2 (matching Qwen4-35B-A3B)
  external_engram_dim_23: int = 2048  # Branch 1: concat(8 bigram + 8 trigram) x 128
  external_engram_dim_2: int = 1024  # Branch 2: 8 bigram x 128 fallback
  external_engram_m_writes: int = 4  # Denoised 128-dim slots written into M
  external_engram_conv_kernel: int = 4
  donor_embed_dim: int = 0  # >0 (e.g. 2048) adds RMSNorm + zero-init adapter for CPU-gathered donor embeddings

  tie_embeddings: bool = True
  rms_norm_eps: float = 1e-6
  dtype_str: Literal["bfloat16", "float16", "float32"] = "bfloat16"

  def __post_init__(self) -> None:
    if self.seq_len % self.chunk_size != 0:
      raise ValueError(f"seq_len ({self.seq_len}) must be divisible by chunk_size ({self.chunk_size})")
    if self.n_layers % self.n_blocks != 0:
      raise ValueError(f"n_layers ({self.n_layers}) must be divisible by n_blocks ({self.n_blocks})")
    if self.n_heads % self.n_kv_heads != 0:
      raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
    if self.use_mamba3_first_layer and self.mamba3_headdim != self.head_dim:
      raise ValueError(
          f"Loom-YAM requires mamba3_headdim ({self.mamba3_headdim}) == head_dim ({self.head_dim})"
      )
    if self.ffn_m_mode == "kronecker" and self.d_ff % self.head_dim != 0:
      raise ValueError(f"Kronecker FFN requires d_ff ({self.d_ff}) % head_dim ({self.head_dim}) == 0")
    for blk in self.trunk_block_schedule:
      if not (0 <= blk < self.n_write_blocks):
        raise ValueError(
            f"trunk_block_schedule entry {blk} out of range [0, {self.n_write_blocks})"
        )

  @property
  def dtype(self) -> jnp.dtype:
    if self.dtype_str == "bfloat16":
      return jnp.bfloat16
    if self.dtype_str == "float16":
      return jnp.float16
    return jnp.float32

  @property
  def layers_per_block(self) -> int:
    return self.n_layers // self.n_blocks

  @property
  def n_chunks(self) -> int:
    return self.seq_len // self.chunk_size

  @property
  def kv_groups(self) -> int:
    return self.n_heads // self.n_kv_heads

  @property
  def n_write_blocks(self) -> int:
    return self.n_blocks - 1 if self.drop_last_block_from_kv else self.n_blocks

  @property
  def resolved_trunk_schedule(self) -> tuple[int, ...]:
    """Execution order of physical trunk blocks (supports weight-shared vertical looping)."""
    return self.trunk_block_schedule if self.trunk_block_schedule else tuple(range(self.n_write_blocks))

  @property
  def n_exec_write_blocks(self) -> int:
    return len(self.resolved_trunk_schedule)

  @property
  def n_coda_blocks(self) -> int:
    return self.n_blocks - self.n_write_blocks

  @property
  def n_write_layers(self) -> int:
    return self.n_write_blocks * self.layers_per_block

  @property
  def n_exec_write_layers(self) -> int:
    return self.n_exec_write_blocks * self.layers_per_block

  @property
  def n_coda_layers(self) -> int:
    return self.n_layers - self.n_write_layers

  @property
  def n_exec_layers(self) -> int:
    return self.n_exec_write_layers + self.n_coda_layers

  @property
  def n_write_mamba_layers(self) -> int:
    return self.n_write_blocks if self.use_mamba3_first_layer else 0

  @property
  def n_exec_write_mamba_layers(self) -> int:
    return self.n_exec_write_blocks if self.use_mamba3_first_layer else 0

  @property
  def n_coda_mamba_layers(self) -> int:
    return self.n_coda_blocks if self.use_mamba3_first_layer else 0

  @property
  def n_write_attn_layers(self) -> int:
    return self.n_write_layers - self.n_write_mamba_layers

  @property
  def n_exec_write_attn_layers(self) -> int:
    return self.n_exec_write_layers - self.n_exec_write_mamba_layers

  @property
  def n_coda_attn_layers(self) -> int:
    return self.n_coda_layers - self.n_coda_mamba_layers

  @property
  def n_attn_layers(self) -> int:
    return self.n_write_attn_layers + self.n_coda_attn_layers

  @property
  def n_exec_attn_layers(self) -> int:
    return self.n_exec_write_attn_layers + self.n_coda_attn_layers

  @property
  def attn_layers_per_block(self) -> int:
    return self.layers_per_block - 1 if self.use_mamba3_first_layer else self.layers_per_block

  @property
  def mamba3_d_inner(self) -> int:
    return int(self.mamba3_expand * self.d_model)

  @property
  def mamba3_nheads(self) -> int:
    return self.mamba3_d_inner // self.mamba3_headdim

  def to_mamba_yam_cfg(self) -> YAMConfig:
    """Create a lightweight YAMConfig adapter so `Mamba3Mixer` works unmodified."""
    return YAMConfig(
        vocab_size=self.vocab_size,
        seq_len=self.seq_len,
        chunk_size=self.chunk_size,
        d_model=self.d_model,
        n_layers=self.n_layers,
        n_blocks=self.n_blocks,
        drop_last_block_from_kv=self.drop_last_block_from_kv,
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
        use_tn_gram=False,
        dtype_str=self.dtype_str,
    )

  @classmethod
  def tiny_for_test(cls, **overrides) -> "LoomYAMConfig":
    defaults = dict(
        vocab_size=256,
        seq_len=32,
        chunk_size=8,
        d_model=64,
        n_layers=6,
        n_blocks=3,
        loom_d_k=16,
        loom_ctrl_rank=32,
        mamba3_d_state=16,
        mamba3_expand=2,
        mamba3_headdim=16,
        mamba3_mimo_rank=4,
        mamba3_chunk_size=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        ffn_m_writes=4,
        ffn_kron_rank=4,
        tpa_rank_k=4,
        tpa_rank_v=4,
        external_engram_layer=2,
        external_engram_dim_23=64,
        external_engram_dim_2=32,
        external_engram_m_writes=2,
        dtype_str="float32",
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def small_150m(cls, **overrides) -> "LoomYAMConfig":
    defaults = dict(
        vocab_size=50_304,
        seq_len=2048,
        chunk_size=128,
        d_model=512,
        n_layers=12,
        n_blocks=4,
        loom_d_k=32,
        loom_ctrl_rank=128,
        mamba3_d_state=64,
        mamba3_expand=2,
        mamba3_headdim=128,
        mamba3_mimo_rank=4,
        mamba3_chunk_size=32,
        n_heads=8,
        n_kv_heads=2,
        head_dim=128,
        d_ff=1536,
        ffn_m_writes=4,
        ffn_kron_rank=8,
        tpa_rank_k=4,
        tpa_rank_v=4,
        external_engram_layer=2,
        external_engram_dim_23=2048,
        external_engram_dim_2=1024,
        external_engram_m_writes=4,
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def full_400m(cls, **overrides) -> "LoomYAMConfig":
    defaults = dict(
        vocab_size=32_768,
        seq_len=2048,
        chunk_size=128,
        d_model=1024,
        n_layers=24,
        n_blocks=8,
        loom_d_k=32,
        loom_ctrl_rank=256,
        mamba3_d_state=64,
        mamba3_expand=2,
        mamba3_headdim=128,
        mamba3_mimo_rank=4,
        mamba3_chunk_size=32,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=2560,
        ffn_m_writes=8,
        ffn_kron_rank=8,
        tpa_rank_k=8,
        tpa_rank_v=8,
        external_engram_layer=2,
        external_engram_dim_23=2048,
        external_engram_dim_2=1024,
        external_engram_m_writes=4,
    )
    defaults.update(overrides)
    return cls(**defaults)


# =============================================================================
# Core Loom Primitives: Shared Control Bottleneck, MRead, MWrite, MShift
# =============================================================================
def _l2_normalize_last(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  x_f32 = x.astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.sum(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  return x_f32 * inv


class LoomPortGenerator(nn.Module):
  """Shared `D_r` control bottleneck + ONE fused port GEMM (0% TPU padding).

  Generates `n_ports` normalized, gated routing vectors in `R^{d_k}` per token,
  blending a learned static port with a dynamic token-conditioned port whose gate
  is initialized near zero (`dyn_gate_init_bias = -3.0`).
  """

  n_ports: int
  d_k: int
  ctrl_rank: int
  dtype: jnp.dtype
  dyn_gate_init_bias: float = -3.0
  eps: float = 1e-6

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    bsz, t_len, _ = x.shape
    z = nn.Dense(
        self.ctrl_rank, use_bias=False, dtype=self.dtype, param_dtype=jnp.float32, name="w_ctrl_down"
    )(x)
    z = RMSNorm(eps=self.eps, name="ctrl_norm")(z)

    # ONE fused expansion GEMM for all dynamic ports + ONE compact gate projection
    dyn_raw = nn.Dense(
        self.n_ports * self.d_k,
        use_bias=False,
        dtype=self.dtype,
        param_dtype=jnp.float32,
        name="w_ports_up",
    )(z).reshape(bsz, t_len, self.n_ports, self.d_k)
    dyn_gate_logits = nn.Dense(
        self.n_ports,
        use_bias=True,
        bias_init=nn.initializers.constant(self.dyn_gate_init_bias),
        dtype=self.dtype,
        param_dtype=jnp.float32,
        name="w_dyn_gate",
    )(z).astype(jnp.float32)

    static_ports = self.param(
        "static_ports",
        nn.initializers.normal(stddev=1.0 / math.sqrt(self.d_k)),
        (self.n_ports, self.d_k),
        jnp.float32,
    )
    static_gate_logits = self.param(
        "static_gate_logits", nn.initializers.zeros, (self.n_ports,), jnp.float32
    )

    dyn_dir = _l2_normalize_last(dyn_raw, self.eps)
    static_dir = _l2_normalize_last(static_ports, self.eps)[None, None, :, :]

    dyn_g = jax.nn.sigmoid(dyn_gate_logits)[..., None]
    static_g = jax.nn.sigmoid(static_gate_logits)[None, None, :, None]
    ports = dyn_g * dyn_dir + static_g * static_dir
    return ports.astype(self.dtype)


def loom_mread(m_stream: jax.Array, read_ports: jax.Array) -> jax.Array:
  """Batched MRead: `m_stream [B, W, d_k, d_h]`, `read_ports [B, W, P, d_k]` -> `[B, W, P, d_h]`."""
  return jnp.einsum("bwpk,bwkd->bwpd", read_ports, m_stream, preferred_element_type=jnp.float32).astype(
      m_stream.dtype
  )


def loom_mwrite(
    m_stream: jax.Array,
    write_keys: jax.Array,
    write_vals: jax.Array,
    decay_gate: jax.Array | None = None,
) -> jax.Array:
  """Batched MWrite: `M <- decay * M + sum_h k_h (x) v_h` with `d_h=128` minor-most."""
  delta_m = jnp.einsum(
      "bwhk,bwhd->bwkd", write_keys, write_vals, preferred_element_type=jnp.float32
  )
  m_f32 = m_stream.astype(jnp.float32)
  if decay_gate is not None:
    m_f32 = m_f32 * decay_gate[..., None]
  return (m_f32 + delta_m).astype(m_stream.dtype)


class LoomMShift(nn.Module):
  """Per-slot gated shift mixing previous token's `M_{t-1}` into `M_t` (strictly causal)."""

  d_k: int
  dtype: jnp.dtype

  @nn.compact
  def __call__(
      self,
      m_stream: jax.Array,
      x_ctrl: jax.Array,
      prev_m_last: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    # m_stream: [B, W, d_k, d_h], prev_m_last: [B, d_k, d_h]
    bsz, _, d_k, d_h = m_stream.shape
    if prev_m_last is None:
      prev = jnp.zeros((bsz, 1, d_k, d_h), dtype=m_stream.dtype)
    else:
      prev = prev_m_last[:, None, :, :].astype(m_stream.dtype)

    m_shifted = jnp.concatenate([prev, m_stream[:, :-1, :, :]], axis=1)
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
    out = (m_stream.astype(jnp.float32) + gate[..., None] * m_shifted.astype(jnp.float32)).astype(
        m_stream.dtype
    )
    return out, m_stream[:, -1, :, :]


# =============================================================================
# Two-Branch Noise-Aware External Engram Gate (Layer 2, Qwen4-35B-A3B Ready!)
# =============================================================================
class ExternalEngramGate(nn.Module):
  """Two-branch noise-aware external Engram injection (`[2+3-gram]` + `[2-gram]` fallback).

  Step 1: Context-conditioned gate `g(h_t, e_t)` suppresses hash collisions BEFORE routing.
  Step 2: 4-tap causal conv -> residual add to `x` AND denoised `MWrite` into `M`.
  Zero-initialized on `W_v23` and `W_v2` for exact step-0 identity on both `x` and `M`!
  """

  cfg: LoomYAMConfig

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      m_stream: jax.Array,
      engram_23: jax.Array,
      engram_2: jax.Array,
      prev_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    d_model = self.cfg.d_model
    dtype = self.cfg.dtype
    eps = self.cfg.rms_norm_eps

    x_norm = RMSNorm(eps=eps, name="x_norm")(x).astype(jnp.float32)
    e23_norm = RMSNorm(eps=eps, name="e23_norm")(engram_23.astype(dtype))
    e2_norm = RMSNorm(eps=eps, name="e2_norm")(engram_2.astype(dtype))

    # Branch 1: joint [2-gram || 3-gram] (preserves Qwen4's co-adaptation)
    k23 = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_k23")(
        e23_norm
    )
    v23 = nn.Dense(
        d_model,
        use_bias=False,
        kernel_init=nn.initializers.zeros,
        dtype=dtype,
        param_dtype=jnp.float32,
        name="w_v23",
    )(e23_norm)
    k23_n = k23.astype(jnp.float32) * jax.lax.rsqrt(
        jnp.mean(jnp.square(k23.astype(jnp.float32)), axis=-1, keepdims=True) + eps
    )
    g23 = jax.nn.sigmoid(jnp.sum(x_norm * k23_n, axis=-1, keepdims=True) / math.sqrt(d_model))

    # Branch 2: clean [2-gram] fallback when 3-gram hash collides
    k2 = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_k2")(
        e2_norm
    )
    v2 = nn.Dense(
        d_model,
        use_bias=False,
        kernel_init=nn.initializers.zeros,
        dtype=dtype,
        param_dtype=jnp.float32,
        name="w_v2",
    )(e2_norm)
    k2_n = k2.astype(jnp.float32) * jax.lax.rsqrt(
        jnp.mean(jnp.square(k2.astype(jnp.float32)), axis=-1, keepdims=True) + eps
    )
    g2 = jax.nn.sigmoid(jnp.sum(x_norm * k2_n, axis=-1, keepdims=True) / math.sqrt(d_model))

    v_clean = (g23 * v23.astype(jnp.float32) + g2 * v2.astype(jnp.float32)).astype(dtype)

    conv_w = self.param(
        "conv_engram",
        identity_conv_init,
        (self.cfg.external_engram_conv_kernel, d_model),
        jnp.float32,
    )
    conv_out, next_conv = causal_conv1d_short(v_clean, conv_w, prev_conv)
    delta = jax.nn.silu(conv_out.astype(jnp.float32)).astype(dtype)

    # 1. Inject denoised delta into vector control stream x
    x_out = x + delta

    # 2. Route denoised delta into matrix stream M via MWrite
    n_mw = self.cfg.external_engram_m_writes
    if n_mw > 0:
      m_vals = nn.Dense(
          n_mw * self.cfg.head_dim,
          use_bias=False,
          dtype=dtype,
          param_dtype=jnp.float32,
          name="delta_to_m",
      )(delta).reshape(x.shape[0], x.shape[1], n_mw, self.cfg.head_dim)
      m_keys = LoomPortGenerator(
          n_ports=n_mw,
          d_k=self.cfg.loom_d_k,
          ctrl_rank=self.cfg.loom_ctrl_rank,
          dtype=dtype,
          dyn_gate_init_bias=self.cfg.loom_dyn_gate_init_bias,
          eps=eps,
          name="engram_mwrite_ports",
      )(x_out)
      m_out = loom_mwrite(m_stream, m_keys, m_vals)
    else:
      m_out = m_stream

    return x_out, m_out, next_conv


# =============================================================================
# Loom FFN -> (dx, dM) with `"fused_full"` and `"kronecker"` Modes
# =============================================================================
class LoomFFN(nn.Module):
  """SwiGLU FFN updating `x` and writing `n_ffn_writes` 128-dim slots into `M`."""

  cfg: LoomYAMConfig

  @nn.compact
  def __call__(self, x: jax.Array, m_stream: jax.Array) -> tuple[jax.Array, jax.Array]:
    bsz, t_len, d_model = x.shape
    dtype = self.cfg.dtype
    d_ff = self.cfg.d_ff
    n_w = self.cfg.ffn_m_writes
    d_h = self.cfg.head_dim

    x_norm = RMSNorm(eps=self.cfg.rms_norm_eps, name="ffn_norm")(x)
    h_gate = nn.Dense(d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_gate")(
        x_norm
    )
    h_up = nn.Dense(d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_up")(x_norm)
    h = jax.nn.silu(h_gate) * h_up
    if self.cfg.ffn_act_cap > 0.0:
      cap = self.cfg.ffn_act_cap
      h = (cap * jnp.tanh(h.astype(jnp.float32) / cap)).astype(dtype)

    if self.cfg.ffn_m_mode == "fused_full":
      # Single 128-aligned GEMM producing both dx [d_model] and m_vals [n_w * d_h]
      fused_out = nn.Dense(
          d_model + n_w * d_h,
          use_bias=False,
          dtype=dtype,
          param_dtype=jnp.float32,
          name="w_down_fused",
      )(h)
      dx = fused_out[..., :d_model]
      m_vals = fused_out[..., d_model:].reshape(bsz, t_len, n_w, d_h)
    else:
      # Rank-r Kronecker sum over [G, head_dim] subspaces (0% TPU padding!)
      dx = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_down")(h)
      n_groups = d_ff // d_h
      r_k = self.cfg.ffn_kron_rank
      h_3d = h.reshape(bsz, t_len, n_groups, d_h)
      b_mat = self.param(
          "kron_b",
          nn.initializers.normal(stddev=1.0 / math.sqrt(d_h * r_k)),
          (r_k, d_h, d_h),
          jnp.float32,
      ).astype(dtype)
      a_mat = self.param(
          "kron_a",
          nn.initializers.normal(stddev=1.0 / math.sqrt(n_groups)),
          (r_k, n_w, n_groups),
          jnp.float32,
      ).astype(dtype)
      # 1. Exact 128x128 MXU matmul along minor-most lane axis
      tmp = jnp.einsum("btgd,rdf->btrgf", h_3d, b_mat, preferred_element_type=jnp.float32).astype(
          dtype
      )
      # 2. Group mix across G -> n_w (minor-most dim remains 128 -> 0% padding!)
      m_vals = jnp.einsum("btrgf,rng->btnf", tmp, a_mat, preferred_element_type=jnp.float32).astype(
          dtype
      )

    write_keys = LoomPortGenerator(
        n_ports=n_w,
        d_k=self.cfg.loom_d_k,
        ctrl_rank=self.cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=self.cfg.loom_dyn_gate_init_bias,
        eps=self.cfg.rms_norm_eps,
        name="ffn_mwrite_ports",
    )(x_norm)
    m_out = loom_mwrite(m_stream, write_keys, m_vals)
    return x + dx, m_out


# =============================================================================
# Strictly Causal Joint-Softmax Loom Attention + o_bypass
# =============================================================================
def _strictly_causal_joint_chunk_attn(
    q: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    k_loc_curr: jax.Array,
    v_loc_curr: jax.Array,
    k_glob_buf: jax.Array,
    v_glob_buf: jax.Array,
    chunk_idx: jax.Array,
    cfg: LoomYAMConfig,
) -> jax.Array:
  """Strictly causal (`s < t`, excluding `t`) Joint-Softmax GQA over SWA-W + Global TPA."""
  bsz, n_heads, w, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  scale = head_dim ** -0.5

  q_g = q.reshape(bsz, n_kv, g, w, head_dim)
  k_loc = jnp.concatenate([k_loc_prev, k_loc_curr], axis=2)  # [B, H_kv, 2W, d_h]
  v_loc = jnp.concatenate([v_loc_prev, v_loc_curr], axis=2)

  q_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)[:, None]  # [W, 1]
  loc_pos = (chunk_idx - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]  # [1, 2W]
  # Strictly causal (`loc_pos < q_pos`): excludes current token t (handled by o_bypass!)
  loc_mask = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))
  has_loc = jnp.any(loc_mask, axis=-1)[None, None, None, :]

  out_loc, lse_loc = _masked_sdpa_with_lse(
      q_g, k_loc, v_loc, loc_mask[None, None, None, :, :], scale
  )

  t_glob = k_glob_buf.shape[2]
  glob_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]
  glob_mask = glob_pos <= (q_pos - w)
  has_glob = jnp.any(glob_mask, axis=-1)[None, None, None, :]

  out_glob, lse_glob = _masked_sdpa_with_lse(
      q_g, k_glob_buf, v_glob_buf, glob_mask[None, None, None, :, :], scale
  )

  # NaN-safe merge (at t = 0, both has_loc and has_glob are False -> returns 0 cleanly!)
  lse_loc_eff = jnp.where(has_loc, lse_loc, _NEG_INF)
  lse_glob_eff = jnp.where(has_glob, lse_glob, _NEG_INF)
  m_max = jnp.maximum(lse_loc_eff, lse_glob_eff)
  w_loc = jnp.where(has_loc, jnp.exp(lse_loc_eff - m_max), 0.0)
  w_glob = jnp.where(has_glob, jnp.exp(lse_glob_eff - m_max), 0.0)
  denom = jnp.maximum(w_loc + w_glob, 1e-30)
  out = (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]
  out = jnp.where((has_loc | has_glob)[..., None], out, 0.0)
  return out.reshape(bsz, n_heads, w, head_dim).astype(q.dtype)


class LoomAttentionLayer(nn.Module):
  """LoomMHA (MRead -> Strictly Causal Joint-GQA + o_bypass -> MWrite + W_o) + LoomFFN."""

  cfg: LoomYAMConfig

  def setup(self) -> None:
    cfg = self.cfg
    dtype = cfg.dtype
    self.attn_norm = RMSNorm(eps=cfg.rms_norm_eps)
    n_read = 2 * cfg.n_heads + 2 * cfg.n_kv_heads  # Q + K_loc + V_loc + o_bypass
    n_total_ports = n_read + cfg.n_heads  # + MWrite keys
    self.ports = LoomPortGenerator(
        n_ports=n_total_ports,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=cfg.rms_norm_eps,
    )
    # Compact control-stream Q/K RoPE residual (LoomFormer Sec. 3.2)
    self.w_q_ctrl = nn.Dense(
        cfg.n_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32
    )
    self.w_k_ctrl = nn.Dense(
        cfg.n_kv_heads * cfg.head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32
    )
    self.w_gate = nn.Dense(cfg.n_heads, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)

    self.q_norm = RMSNorm(eps=cfg.rms_norm_eps)
    self.k_loc_norm = RMSNorm(eps=cfg.rms_norm_eps)
    self.conv_k_loc = self.param(
        "conv_k_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.conv_v_loc = self.param(
        "conv_v_loc", identity_conv_init, (cfg.kv_conv_kernel, cfg.n_kv_heads, cfg.head_dim), jnp.float32
    )
    self.ffn = LoomFFN(cfg)

  def init_layer_params(self, x_dummy: jax.Array, m_dummy: jax.Array) -> tuple[jax.Array, jax.Array]:
    pos = jnp.zeros((x_dummy.shape[1],), dtype=jnp.int32)
    x_n = self.attn_norm(x_dummy)
    all_p = self.ports(x_n)
    n_r = 2 * self.cfg.n_heads + 2 * self.cfg.n_kv_heads
    reads = loom_mread(m_dummy, all_p[:, :, :n_r, :])
    w_keys = all_p[:, :, n_r:, :]
    hq, hkv = self.cfg.n_heads, self.cfg.n_kv_heads
    q = self.q_norm(
        reads[:, :, :hq, :] + self.w_q_ctrl(x_n).reshape(x_dummy.shape[0], x_dummy.shape[1], hq, self.cfg.head_dim)
    )
    k = reads[:, :, hq : hq + hkv, :] + self.w_k_ctrl(x_n).reshape(
        x_dummy.shape[0], x_dummy.shape[1], hkv, self.cfg.head_dim
    )
    v = reads[:, :, hq + hkv : hq + 2 * hkv, :]
    o_byp = reads[:, :, hq + 2 * hkv :, :]
    k, _ = causal_conv1d_short(k, self.conv_k_loc, None)
    v, _ = causal_conv1d_short(v, self.conv_v_loc, None)
    k = self.k_loc_norm(k)
    q = apply_partial_rope(q, pos, self.cfg.rope_fraction, self.cfg.rope_theta)
    k = apply_partial_rope(k, pos, self.cfg.rope_fraction, self.cfg.rope_theta)
    g = jax.nn.sigmoid(self.w_gate(x_n).astype(jnp.float32))[..., None].astype(x_dummy.dtype)
    o_heads = g * q + o_byp + 0.0 * jnp.mean(k + v, axis=2, keepdims=True)
    m_mid = loom_mwrite(m_dummy, w_keys, o_heads)
    x_mid = x_dummy + self.w_o(o_heads.reshape(x_dummy.shape[0], x_dummy.shape[1], -1))
    return self.ffn(x_mid, m_mid)

  def forward_chunk(
      self,
      x: jax.Array,
      m_stream: jax.Array,
      positions: jax.Array,
      chunk_idx: jax.Array,
      k_loc_prev: jax.Array,
      v_loc_prev: jax.Array,
      conv_k_prev: jax.Array,
      conv_v_prev: jax.Array,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
  ):
    cfg = self.cfg
    bsz, w, _ = x.shape
    hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

    x_n = self.attn_norm(x)
    all_ports = self.ports(x_n)  # [B, W, n_read + H_q, d_k]
    n_read = 2 * hq + 2 * hkv
    reads = loom_mread(m_stream, all_ports[:, :, :n_read, :])
    write_keys = all_ports[:, :, n_read:, :]

    q_m = reads[:, :, :hq, :]
    k_m = reads[:, :, hq : hq + hkv, :]
    v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
    o_bypass = reads[:, :, hq + 2 * hkv :, :]

    q = q_m + self.w_q_ctrl(x_n).reshape(bsz, w, hq, dh)
    k_loc = k_m + self.w_k_ctrl(x_n).reshape(bsz, w, hkv, dh)
    v_loc = v_m
    gate_logits = self.w_gate(x_n)

    k_loc, next_conv_k = causal_conv1d_short(k_loc, self.conv_k_loc, conv_k_prev)
    v_loc, next_conv_v = causal_conv1d_short(v_loc, self.conv_v_loc, conv_v_prev)

    q = apply_partial_rope(self.q_norm(q), positions, cfg.rope_fraction, cfg.rope_theta)
    k_loc = apply_partial_rope(self.k_loc_norm(k_loc), positions, cfg.rope_fraction, cfg.rope_theta)

    q_h = jnp.swapaxes(q, 1, 2)  # [B, H_q, W, d_h]
    k_loc_h = jnp.swapaxes(k_loc, 1, 2)  # [B, H_kv, W, d_h]
    v_loc_h = jnp.swapaxes(v_loc, 1, 2)

    attn_h = _strictly_causal_joint_chunk_attn(
        q_h, k_loc_prev, v_loc_prev, k_loc_h, v_loc_h, k_glob_buf, v_glob_buf, chunk_idx, cfg
    )
    attn_t = jnp.swapaxes(attn_h, 1, 2)  # [B, W, H_q, d_h]
    g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
    # Interweave horizontal attention + current-token vertical bypass o_bypass
    o_heads = (attn_t.astype(jnp.float32) * g_sig + o_bypass.astype(jnp.float32)).astype(x.dtype)

    m_mid = loom_mwrite(m_stream, write_keys, o_heads)
    x_mid = x + self.w_o(o_heads.reshape(bsz, w, hq * dh))
    x_out, m_out = self.ffn(x_mid, m_mid)
    return x_out, m_out, k_loc_h, v_loc_h, next_conv_k, next_conv_v


# =============================================================================
# Loom Mamba-3 MIMO Layer (headdim == 128 -> writes directly into M!)
# =============================================================================
class LoomMamba3Layer(nn.Module):
  """Block-start MShift + Mamba-3 MIMO (`P=128`) writing heads to `M` + LoomFFN."""

  cfg: LoomYAMConfig

  def setup(self) -> None:
    cfg = self.cfg
    self.mamba_norm = RMSNorm(eps=cfg.rms_norm_eps)
    self.mamba = Mamba3Mixer(cfg.to_mamba_yam_cfg())
    self.mshift = LoomMShift(d_k=cfg.loom_d_k, dtype=cfg.dtype)
    self.mwrite_ports = LoomPortGenerator(
        n_ports=cfg.mamba3_nheads,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=cfg.dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=cfg.rms_norm_eps,
    )
    self.m_head_proj = nn.Dense(
        cfg.mamba3_nheads * cfg.head_dim,
        use_bias=False,
        dtype=cfg.dtype,
        param_dtype=jnp.float32,
    )
    self.ffn = LoomFFN(cfg)

  def init_layer_params(self, x_dummy: jax.Array, m_dummy: jax.Array) -> tuple[jax.Array, jax.Array]:
    x_n = self.mamba_norm(x_dummy)
    m_s, _ = self.mshift(m_dummy, x_n, None)
    y_m = self.mamba.init_mixer_params(x_n)
    m_heads = self.m_head_proj(y_m).reshape(
        x_dummy.shape[0], x_dummy.shape[1], self.cfg.mamba3_nheads, self.cfg.head_dim
    )
    wk = self.mwrite_ports(x_n)
    m_mid = loom_mwrite(m_s, wk, m_heads)
    return self.ffn(x_dummy + y_m, m_mid)

  def forward_chunk(
      self,
      x: jax.Array,
      m_stream: jax.Array,
      prev_mamba: Mamba3State,
      prev_m_last: jax.Array,
  ) -> tuple[jax.Array, jax.Array, Mamba3State, jax.Array]:
    x_n = self.mamba_norm(x)
    if self.cfg.loom_mshift_at_block_start:
      m_stream, next_m_last = self.mshift(m_stream, x_n, prev_m_last)
    else:
      next_m_last = m_stream[:, -1, :, :]

    y_mamba, next_mamba = self.mamba.forward_chunk(x_n, prev_state=prev_mamba)
    m_heads = self.m_head_proj(y_mamba).reshape(
        x.shape[0], x.shape[1], self.cfg.mamba3_nheads, self.cfg.head_dim
    )
    wk = self.mwrite_ports(x_n)
    m_mid = loom_mwrite(m_stream, wk, m_heads)
    x_out, m_out = self.ffn(x + y_mamba, m_mid)
    return x_out, m_out, next_mamba, next_m_last


# =============================================================================
# M -> TPAGlobalKVWriter (Reads B_K, B_V straight from M!)
# =============================================================================
class LoomTPAGlobalKVWriter(nn.Module):
  """Unified Global TPA KV writer reading `B_K, B_V` directly from Loom matrix `M`."""

  cfg: LoomYAMConfig

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      m_stream: jax.Array,
      positions: jax.Array,
      prev_conv_bk: jax.Array | None = None,
      prev_conv_bv: jax.Array | None = None,
  ):
    cfg = self.cfg
    bsz, t_len, _ = x.shape
    r_k, r_v = cfg.tpa_rank_k, cfg.tpa_rank_v
    n_layers = cfg.n_exec_attn_layers
    n_kv = cfg.n_kv_heads
    d_h = cfg.head_dim
    dtype = cfg.dtype

    x_n = RMSNorm(eps=cfg.rms_norm_eps, name="tpa_x_norm")(x)
    # 1. Read B_K [R_K, d_h] and B_V [R_V, d_h] directly out of M [d_k, d_h]!
    b_ports = LoomPortGenerator(
        n_ports=r_k + r_v,
        d_k=cfg.loom_d_k,
        ctrl_rank=cfg.loom_ctrl_rank,
        dtype=dtype,
        dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
        eps=cfg.rms_norm_eps,
        name="tpa_b_mread",
    )(x_n)
    b_reads = loom_mread(m_stream, b_ports)  # [B, T, R_K + R_V, d_h]
    b_k = b_reads[:, :, :r_k, :]
    b_v = b_reads[:, :, r_k:, :]

    # 2. Control stream x generates routing coefficients A_K, A_V
    a_k = nn.Dense(
        r_k * n_layers * n_kv, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="proj_ak"
    )(x_n).reshape(bsz, t_len, r_k, n_layers, n_kv)
    a_v = nn.Dense(
        r_v * n_layers * n_kv, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="proj_av"
    )(x_n).reshape(bsz, t_len, r_v, n_layers, n_kv)

    # 3. Inkling 4-tap causal conv on B_K, B_V before key norm & Partial RoPE
    conv_bk_w = self.param(
        "conv_bk", identity_conv_init, (cfg.kv_conv_kernel, r_k, d_h), jnp.float32
    )
    conv_bv_w = self.param(
        "conv_bv", identity_conv_init, (cfg.kv_conv_kernel, r_v, d_h), jnp.float32
    )
    b_k, next_conv_bk = causal_conv1d_short(b_k, conv_bk_w, prev_conv_bk)
    b_v, next_conv_bv = causal_conv1d_short(b_v, conv_bv_w, prev_conv_bv)

    bk_norm_scale = self.param("bk_norm_scale", nn.initializers.ones, (d_h,), jnp.float32)
    b_k = rms_norm_with_scale(b_k, bk_norm_scale, eps=cfg.rms_norm_eps)
    b_k = apply_partial_rope(b_k, positions, cfg.rope_fraction, cfg.rope_theta)

    # Factor-level L2 norm on A_K + learned head gain (exact match to YAM v1 TPA)
    ak_f32 = a_k.astype(jnp.float32)
    ak_norm = ak_f32 * jax.lax.rsqrt(
        jnp.sum(jnp.square(ak_f32), axis=2, keepdims=True) + cfg.rms_norm_eps
    )
    ak_gain = self.param("ak_head_gain", nn.initializers.ones, (n_layers, n_kv), jnp.float32)
    a_k = (ak_norm * ak_gain[None, None, None, :, :]).astype(dtype)
    a_v = (a_v.astype(jnp.float32) / math.sqrt(float(r_v))).astype(dtype)

    return (a_k, b_k, a_v, b_v), (next_conv_bk, next_conv_bv)


# =============================================================================
# Full Loom-YAM v2 Trunk, Custom-VJP Chunk-128 Scan, Macro-Chunked Coda & Model
# =============================================================================
class LoomTrunkBoundary(NamedTuple):
  prev_loc_k: jax.Array  # [B, n_wa, H_kv, W, d_h]
  prev_loc_v: jax.Array
  prev_conv_k: jax.Array  # [B, n_wa, K-1, H_kv, d_h]
  prev_conv_v: jax.Array
  prev_glob_conv_bk: jax.Array  # [B, K-1, R_K, d_h]
  prev_glob_conv_bv: jax.Array
  prev_mamba: Mamba3State  # [B, n_wm, ...]
  prev_m_shift: jax.Array  # [B, n_wb, d_k, d_h]
  prev_engram_conv: jax.Array  # [B, K-1, d_model]


def make_zero_loom_boundary(bsz: int, cfg: LoomYAMConfig) -> LoomTrunkBoundary:
  dtype = cfg.dtype
  n_wa = cfg.n_exec_write_attn_layers
  n_wm = cfg.n_exec_write_mamba_layers
  n_wb = cfg.n_exec_write_blocks
  cp = cfg.kv_conv_kernel - 1
  ep = cfg.external_engram_conv_kernel - 1
  return LoomTrunkBoundary(
      prev_loc_k=jnp.zeros((bsz, n_wa, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_loc_v=jnp.zeros((bsz, n_wa, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_conv_k=jnp.zeros((bsz, n_wa, cp, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_conv_v=jnp.zeros((bsz, n_wa, cp, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_glob_conv_bk=jnp.zeros((bsz, cp, cfg.tpa_rank_k, cfg.head_dim), dtype=dtype),
      prev_glob_conv_bv=jnp.zeros((bsz, cp, cfg.tpa_rank_v, cfg.head_dim), dtype=dtype),
      prev_mamba=make_zero_mamba3_state(bsz, n_wm, cfg.to_mamba_yam_cfg()),
      prev_m_shift=jnp.zeros((bsz, n_wb, cfg.loom_d_k, cfg.head_dim), dtype=dtype),
      prev_engram_conv=jnp.zeros((bsz, ep, cfg.d_model), dtype=dtype),
  )


class LoomRecurrentTrunkStep(nn.Module):
  """Single chunk-W step of the Loom-YAM v2 recurrent trunk (Blocks 0..N-2)."""

  cfg: LoomYAMConfig

  def setup(self) -> None:
    cfg = self.cfg
    self.m_init_proj = nn.Dense(
        cfg.loom_d_k * cfg.head_dim, use_bias=False, dtype=cfg.dtype, param_dtype=jnp.float32
    )
    if cfg.use_mamba3_first_layer:
      self.mamba_layers_vmap = nn.vmap(
          LoomMamba3Layer,
          variable_axes={"params": 0},
          split_rngs={"params": True},
          in_axes=(0, 0),
          out_axes=(0, 0),
          methods=["init_layer_params"],
      )(cfg, name="mamba_layers")
    self.attn_layers_vmap = nn.vmap(
        LoomAttentionLayer,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(0, 0),
        out_axes=(0, 0),
        methods=["init_layer_params"],
    )(cfg, name="attn_layers")
    if cfg.use_external_engram and cfg.external_engram_layer < cfg.n_write_layers:
      self.ext_engram = ExternalEngramGate(cfg, name="ext_engram")
    self.tpa_kv = LoomTPAGlobalKVWriter(cfg, name="tpa_kv")

  def __call__(
      self,
      tok_emb_c: jax.Array,
      engram23_c: jax.Array | None,
      engram2_c: jax.Array | None,
      boundary: LoomTrunkBoundary,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
      chunk_idx: jax.Array,
  ):
    cfg = self.cfg
    bsz, w, d_model = tok_emb_c.shape
    dtype = cfg.dtype
    n_wb = cfg.n_write_blocks
    n_wa = cfg.n_write_attn_layers
    lpb = cfg.layers_per_block
    attn_lpb = cfg.attn_layers_per_block

    if self.is_initializing():
      zm = jnp.zeros((1, 1, cfg.loom_d_k, cfg.head_dim), dtype=dtype)
      if cfg.use_mamba3_first_layer:
        _ = self.mamba_layers_vmap.init_layer_params(
            jnp.zeros((cfg.n_write_mamba_layers, 1, 1, d_model), dtype=dtype),
            jnp.zeros((cfg.n_write_mamba_layers, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=dtype),
        )
      _ = self.attn_layers_vmap.init_layer_params(
          jnp.zeros((n_wa, 1, 1, d_model), dtype=dtype),
          jnp.zeros((n_wa, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=dtype),
      )
      if cfg.use_external_engram and cfg.external_engram_layer < cfg.n_write_layers:
        _ = self.ext_engram(
            jnp.zeros((1, 1, d_model), dtype=dtype),
            zm,
            jnp.zeros((1, 1, cfg.external_engram_dim_23), dtype=dtype),
            jnp.zeros((1, 1, cfg.external_engram_dim_2), dtype=dtype),
            None,
        )

    positions = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)
    x = tok_emb_c
    m_stream = self.m_init_proj(x).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim)

    attn_params = self.variables["params"]["attn_layers"]
    attn_eval = LoomAttentionLayer(cfg, parent=None)
    mamba_params = self.variables["params"]["mamba_layers"] if cfg.use_mamba3_first_layer else None
    mamba_eval = LoomMamba3Layer(cfg, parent=None) if cfg.use_mamba3_first_layer else None
    has_ext = cfg.use_external_engram and cfg.external_engram_layer < cfg.n_write_layers
    ext_params = self.variables["params"]["ext_engram"] if has_ext else None
    ext_eval = ExternalEngramGate(cfg, parent=None) if has_ext else None

    ext_on_mamba = has_ext and cfg.use_mamba3_first_layer and (cfg.external_engram_layer % lpb == 0)
    ext_on_attn = has_ext and (not cfg.use_mamba3_first_layer or (cfg.external_engram_layer % lpb != 0))

    def _maybe_ext_engram(x_in, m_in, ec_in, l_glob):
      if not has_ext:
        return x_in, m_in, ec_in
      do_ext = l_glob == cfg.external_engram_layer
      return jax.lax.cond(
          do_ext,
          lambda op: ext_eval.apply({"params": ext_params}, op[0], op[1], engram23_c, engram2_c, op[2]),
          lambda op: op,
          (x_in, m_in, ec_in),
      )

    def _attn_body(carry, xs):
      x_c, m_c, ec_c = carry
      l_g, lp, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l = xs
      if ext_on_attn:
        x_c, m_c, ec_c = _maybe_ext_engram(x_c, m_c, ec_c, l_g)
      x_c, m_c, kl_n, vl_n, ck_n, cv_n = attn_eval.apply(
          {"params": lp},
          x_c,
          m_c,
          positions,
          chunk_idx,
          kl_p,
          vl_p,
          ck_p,
          cv_p,
          kg_l,
          vg_l,
          method=LoomAttentionLayer.forward_chunk,
      )
      return (x_c, m_c, ec_c), (kl_n, vl_n, ck_n, cv_n)

    def _group_blk(arr):
      sw = jnp.swapaxes(arr, 0, 1)
      return sw.reshape((n_eb, attn_lpb) + sw.shape[1:])

    sched = cfg.resolved_trunk_schedule
    n_eb = cfg.n_exec_write_blocks
    n_ea = cfg.n_exec_write_attn_layers
    phys_blk_xs = jnp.array(sched, dtype=jnp.int32)
    l_all = jnp.arange(cfg.n_exec_write_layers, dtype=jnp.int32).reshape(n_eb, lpb)
    layer_params_blk = jax.tree.map(
        lambda a: a.reshape((n_wb, attn_lpb) + a.shape[1:]), attn_params
    )
    kl_blk = _group_blk(boundary.prev_loc_k)
    vl_blk = _group_blk(boundary.prev_loc_v)
    ck_blk = _group_blk(boundary.prev_conv_k)
    cv_blk = _group_blk(boundary.prev_conv_v)
    kg_blk = _group_blk(k_glob_buf[:, :n_ea])
    vg_blk = _group_blk(v_glob_buf[:, :n_ea])

    if cfg.use_mamba3_first_layer:
      l_m_xs = l_all[:, 0]
      l_a_xs = l_all[:, 1:]
      mamba_prev_xs = jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), boundary.prev_mamba)
      mshift_prev_xs = jnp.swapaxes(boundary.prev_m_shift, 0, 1)

      def _block_body(carry, bxs):
        x_c, m_c, ec_c = carry
        phys_b, l_m, m_prev, ms_prev, l_a, kl_a, vl_a, ck_a, cv_a, kg_a, vg_a = bxs
        mp = jax.tree.map(lambda a: a[phys_b], mamba_params)
        lp_a = jax.tree.map(lambda a: a[phys_b], layer_params_blk)
        if ext_on_mamba:
          x_c, m_c, ec_c = _maybe_ext_engram(x_c, m_c, ec_c, l_m)
        x_c, m_c, m_next, ms_next = mamba_eval.apply(
            {"params": mp}, x_c, m_c, m_prev, ms_prev, method=LoomMamba3Layer.forward_chunk
        )
        (x_c, m_c, ec_c), a_outs = jax.lax.scan(
            _attn_body, (x_c, m_c, ec_c), (l_a, lp_a, kl_a, vl_a, ck_a, cv_a, kg_a, vg_a)
        )
        return (x_c, m_c, ec_c), (m_next, ms_next, a_outs)

      (x_out, m_out, next_ec), (mamba_xs, ms_xs, (kl_b, vl_b, ck_b, cv_b)) = jax.lax.scan(
          _block_body,
          (x, m_stream, boundary.prev_engram_conv),
          (phys_blk_xs, l_m_xs, mamba_prev_xs, mshift_prev_xs, l_a_xs, kl_blk, vl_blk, ck_blk, cv_blk, kg_blk, vg_blk),
      )
      next_mamba = jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), mamba_xs)
      next_mshift = jnp.swapaxes(ms_xs, 0, 1)
      kl_out = kl_b.reshape((n_ea,) + kl_b.shape[2:])
      vl_out = vl_b.reshape((n_ea,) + vl_b.shape[2:])
      ck_out = ck_b.reshape((n_ea,) + ck_b.shape[2:])
      cv_out = cv_b.reshape((n_ea,) + cv_b.shape[2:])
    else:
      phys_attn_idx = jnp.concatenate(
          [jnp.arange(attn_lpb, dtype=jnp.int32) + b * attn_lpb for b in sched]
      )

      def _attn_body_indexed(carry, xs):
        p_idx, l_g, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l = xs
        lp = jax.tree.map(lambda a: a[p_idx], attn_params)
        return _attn_body(carry, (l_g, lp, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l))

      (x_out, m_out, next_ec), (kl_out, vl_out, ck_out, cv_out) = jax.lax.scan(
          _attn_body_indexed,
          (x, m_stream, boundary.prev_engram_conv),
          (
              phys_attn_idx,
              jnp.arange(n_ea, dtype=jnp.int32),
              jnp.swapaxes(boundary.prev_loc_k, 0, 1),
              jnp.swapaxes(boundary.prev_loc_v, 0, 1),
              jnp.swapaxes(boundary.prev_conv_k, 0, 1),
              jnp.swapaxes(boundary.prev_conv_v, 0, 1),
              jnp.swapaxes(k_glob_buf[:, :n_ea], 0, 1),
              jnp.swapaxes(v_glob_buf[:, :n_ea], 0, 1),
          ),
      )
      next_mamba = boundary.prev_mamba
      next_mshift = boundary.prev_m_shift

    # M -> TPAGlobalKVWriter!
    (a_k, b_k, a_v, b_v), (next_cbk, next_cbv) = self.tpa_kv(
        x_out, m_out, positions, boundary.prev_glob_conv_bk, boundary.prev_glob_conv_bv
    )
    new_k_glob, new_v_glob = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
    if cfg.kv_hop_gamma < 1.0:
      g = cfg.kv_hop_gamma
      new_k_glob = g * new_k_glob + (1.0 - g) * jax.lax.stop_gradient(new_k_glob)
      new_v_glob = g * new_v_glob + (1.0 - g) * jax.lax.stop_gradient(new_v_glob)

    next_boundary = LoomTrunkBoundary(
        prev_loc_k=jnp.swapaxes(kl_out, 0, 1),
        prev_loc_v=jnp.swapaxes(vl_out, 0, 1),
        prev_conv_k=jnp.swapaxes(ck_out, 0, 1),
        prev_conv_v=jnp.swapaxes(cv_out, 0, 1),
        prev_glob_conv_bk=next_cbk,
        prev_glob_conv_bv=next_cbv,
        prev_mamba=next_mamba,
        prev_m_shift=next_mshift,
        prev_engram_conv=next_ec,
    )
    return x_out, m_out, new_k_glob, new_v_glob, next_boundary


def _loom_trunk_fwd(trunk_params, tok_chunks, e23_chunks, e2_chunks, cfg: LoomYAMConfig):
  trunk = LoomRecurrentTrunkStep(cfg, parent=None)
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size
  seq_len = m_chunks * w
  dtype = cfg.dtype

  k_buf0 = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  v_buf0 = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  bnd0 = make_zero_loom_boundary(bsz, cfg)

  def _body(carry, xs):
    kb, vb, bnd = carry
    c, tok_c, e23_c, e2_c = xs
    x_c, m_c, nk, nv, next_bnd = trunk.apply(
        {"params": trunk_params}, tok_c, e23_c, e2_c, bnd, kb, vb, c
    )
    kb = jax.lax.dynamic_update_slice(kb, nk, (0, 0, 0, c * w, 0))
    vb = jax.lax.dynamic_update_slice(vb, nv, (0, 0, 0, c * w, 0))
    return (kb, vb, next_bnd), (x_c, m_c, bnd)

  xs = (jnp.arange(m_chunks, dtype=jnp.int32), tok_chunks, e23_chunks, e2_chunks)
  (k_buf, v_buf, _), (x_chunks, m_chunks_out, all_bnd_in) = jax.lax.scan(_body, (k_buf0, v_buf0, bnd0), xs)
  return (x_chunks, m_chunks_out, k_buf, v_buf), (
      trunk_params, tok_chunks, e23_chunks, e2_chunks, all_bnd_in, k_buf, v_buf
  )


def _loom_trunk_bwd(cfg: LoomYAMConfig, residuals, cotangents):
  trunk = LoomRecurrentTrunkStep(cfg, parent=None)
  trunk_params, tok_chunks, e23_chunks, e2_chunks, all_bnd_in, k_buf, v_buf = residuals
  dx_chunks, dm_chunks, dk_init, dv_init = cotangents
  m_chunks, bsz = tok_chunks.shape[0], tok_chunks.shape[1]
  w = cfg.chunk_size

  dp0 = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=jnp.float32), trunk_params)
  dk0 = dk_init.astype(jnp.float32)
  dv0 = dv_init.astype(jnp.float32)
  dbnd0 = make_zero_loom_boundary(bsz, cfg)

  def _rev(carry, xs):
    dp, dka, dva, dbnd_next = carry
    c, tok_c, e23_c, e2_c, bnd_c, dx_c, dm_c = xs
    dnk_f32 = jax.lax.dynamic_slice(dka, (0, 0, 0, c * w, 0), (bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, w, cfg.head_dim))
    dnv_f32 = jax.lax.dynamic_slice(dva, (0, 0, 0, c * w, 0), (bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, w, cfg.head_dim))

    def _one(p, tok, e23, e2, bnd, kb, vb):
      return trunk.apply({"params": p}, tok, e23, e2, bnd, kb, vb, c)

    _, vjp_fn = jax.vjp(_one, trunk_params, tok_c, e23_c, e2_c, bnd_c, k_buf, v_buf)
    dp_c, dtok_c, de23_c, de2_c, dbnd_c, dk_c, dv_c = vjp_fn(
        (dx_c, dm_c, dnk_f32.astype(k_buf.dtype), dnv_f32.astype(v_buf.dtype), dbnd_next)
    )
    dp = jax.tree.map(lambda a, g: a + g.astype(jnp.float32), dp, dp_c)
    dka = dka + dk_c.astype(jnp.float32)
    dva = dva + dv_c.astype(jnp.float32)
    return (dp, dka, dva, dbnd_c), (dtok_c, de23_c, de2_c)

  xs = (jnp.arange(m_chunks, dtype=jnp.int32), tok_chunks, e23_chunks, e2_chunks, all_bnd_in, dx_chunks, dm_chunks)
  (dp, _, _, _), (dtok, de23, de2) = jax.lax.scan(_rev, (dp0, dk0, dv0, dbnd0), xs, reverse=True)
  dp = jax.tree.map(lambda g, p: g.astype(p.dtype), dp, trunk_params)
  return dp, dtok, de23, de2


@partial(jax.custom_vjp, nondiff_argnames=("cfg",))
def _run_loom_trunk_custom_vjp(trunk_params, tok_chunks, e23_chunks, e2_chunks, cfg: LoomYAMConfig):
  out, _ = _loom_trunk_fwd(trunk_params, tok_chunks, e23_chunks, e2_chunks, cfg)
  return out


_run_loom_trunk_custom_vjp.defvjp(_loom_trunk_fwd, _loom_trunk_bwd)


class LoomCodaChunkStep(nn.Module):
  """Macro-chunked `W=128` Coda block (keeps M & Mamba-3 HBM tiny on T=2048!)."""

  cfg: LoomYAMConfig

  def setup(self) -> None:
    cfg = self.cfg
    if cfg.n_coda_layers > 0:
      if cfg.use_mamba3_first_layer:
        self.mamba_layers_vmap = nn.vmap(
            LoomMamba3Layer,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=(0, 0),
            out_axes=(0, 0),
            methods=["init_layer_params"],
        )(cfg, name="mamba_layers")
      self.attn_layers_vmap = nn.vmap(
          LoomAttentionLayer,
          variable_axes={"params": 0},
          split_rngs={"params": True},
          in_axes=(0, 0),
          out_axes=(0, 0),
          methods=["init_layer_params"],
      )(cfg, name="attn_layers")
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
  ) -> jax.Array:
    cfg = self.cfg
    m_num, bsz, w, d_model = x_chunks.shape
    dtype = cfg.dtype

    if self.is_initializing() and not cfg.tie_embeddings:
      _ = self.lm_head(jnp.zeros((1, 1, d_model), dtype=dtype))

    if cfg.n_coda_layers == 0:
      return self.final_norm(x_chunks.swapaxes(0, 1).reshape(bsz, m_num * w, d_model))

    n_cb = cfg.n_coda_blocks
    n_ca = cfg.n_coda_attn_layers
    attn_lpb = cfg.attn_layers_per_block

    if self.is_initializing():
      if cfg.use_mamba3_first_layer:
        _ = self.mamba_layers_vmap.init_layer_params(
            jnp.zeros((cfg.n_coda_mamba_layers, 1, 1, d_model), dtype=dtype),
            jnp.zeros((cfg.n_coda_mamba_layers, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=dtype),
        )
      _ = self.attn_layers_vmap.init_layer_params(
          jnp.zeros((n_ca, 1, 1, d_model), dtype=dtype),
          jnp.zeros((n_ca, 1, 1, cfg.loom_d_k, cfg.head_dim), dtype=dtype),
      )

    attn_params = self.variables["params"]["attn_layers"]
    attn_eval = LoomAttentionLayer(cfg, parent=None)
    mamba_params = self.variables["params"]["mamba_layers"] if cfg.use_mamba3_first_layer else None
    mamba_eval = LoomMamba3Layer(cfg, parent=None) if cfg.use_mamba3_first_layer else None

    cp = cfg.kv_conv_kernel - 1
    kl0 = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype)
    vl0 = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype)
    ck0 = jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=dtype)
    cv0 = jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=dtype)
    m0 = make_zero_mamba3_state(bsz, cfg.n_coda_mamba_layers, cfg.to_mamba_yam_cfg())
    ms0 = jnp.zeros((bsz, n_cb, cfg.loom_d_k, cfg.head_dim), dtype=dtype)

    layer_params_blk = jax.tree.map(
        lambda a: a.reshape((n_cb, attn_lpb) + a.shape[1:]), attn_params
    )

    def _group_blk(arr):
      sw = jnp.swapaxes(arr, 0, 1)
      return sw.reshape((n_cb, attn_lpb) + sw.shape[1:])

    kg_blk = _group_blk(k_glob_coda)
    vg_blk = _group_blk(v_glob_coda)

    def _coda_chunk_body(carry, xs):
      kl_p, vl_p, ck_p, cv_p, m_p, ms_p = carry
      c, x_c, m_c = xs
      positions = c * w + jnp.arange(w, dtype=jnp.int32)

      def _a_step(xm, axs):
        x_in, m_in = xm
        lp, kl, vl, ck, cv, kg, vg = axs
        x_o, m_o, kl_n, vl_n, ck_n, cv_n = attn_eval.apply(
            {"params": lp},
            x_in,
            m_in,
            positions,
            c,
            kl,
            vl,
            ck,
            cv,
            kg,
            vg,
            method=LoomAttentionLayer.forward_chunk,
        )
        return (x_o, m_o), (kl_n, vl_n, ck_n, cv_n)

      if cfg.use_mamba3_first_layer:
        def _b_step(xm, bxs):
          x_in, m_in = xm
          mp, m_prev, ms_prev, lp_a, kl_a, vl_a, ck_a, cv_a, kg_a, vg_a = bxs
          x_in, m_in, m_n, ms_n = mamba_eval.apply(
              {"params": mp}, x_in, m_in, m_prev, ms_prev, method=LoomMamba3Layer.forward_chunk
          )
          (x_in, m_in), a_outs = jax.lax.scan(
              _a_step, (x_in, m_in), (lp_a, kl_a, vl_a, ck_a, cv_a, kg_a, vg_a)
          )
          return (x_in, m_in), (m_n, ms_n, a_outs)

        (x_out, _), (m_xs, ms_xs, (kl_b, vl_b, ck_b, cv_b)) = jax.lax.scan(
            _b_step,
            (x_c, m_c),
            (
                mamba_params,
                jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), m_p),
                jnp.swapaxes(ms_p, 0, 1),
                layer_params_blk,
                _group_blk(kl_p),
                _group_blk(vl_p),
                _group_blk(ck_p),
                _group_blk(cv_p),
                kg_blk,
                vg_blk,
            ),
        )
        next_carry = (
            jnp.swapaxes(kl_b.reshape((n_ca,) + kl_b.shape[2:]), 0, 1),
            jnp.swapaxes(vl_b.reshape((n_ca,) + vl_b.shape[2:]), 0, 1),
            jnp.swapaxes(ck_b.reshape((n_ca,) + ck_b.shape[2:]), 0, 1),
            jnp.swapaxes(cv_b.reshape((n_ca,) + cv_b.shape[2:]), 0, 1),
            jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), m_xs),
            jnp.swapaxes(ms_xs, 0, 1),
        )
      else:
        (x_out, _), (kl_o, vl_o, ck_o, cv_o) = jax.lax.scan(
            _a_step,
            (x_c, m_c),
            (
                attn_params,
                jnp.swapaxes(kl_p, 0, 1),
                jnp.swapaxes(vl_p, 0, 1),
                jnp.swapaxes(ck_p, 0, 1),
                jnp.swapaxes(cv_p, 0, 1),
                jnp.swapaxes(k_glob_coda, 0, 1),
                jnp.swapaxes(v_glob_coda, 0, 1),
            ),
        )
        next_carry = (
            jnp.swapaxes(kl_o, 0, 1),
            jnp.swapaxes(vl_o, 0, 1),
            jnp.swapaxes(ck_o, 0, 1),
            jnp.swapaxes(cv_o, 0, 1),
            m_p,
            ms_p,
        )
      return next_carry, x_out

    _coda_ckpt = jax.checkpoint(_coda_chunk_body, prevent_cse=False)
    _, x_out_chunks = jax.lax.scan(
        _coda_ckpt, (kl0, vl0, ck0, cv0, m0, ms0), (jnp.arange(m_num, dtype=jnp.int32), x_chunks, m_chunks)
    )
    h_full = x_out_chunks.swapaxes(0, 1).reshape(bsz, m_num * w, d_model)
    return self.final_norm(h_full)


class LoomYAMModel(nn.Module):
  """End-to-end Loom-YAM v2 language model."""

  cfg: LoomYAMConfig

  def setup(self) -> None:
    self.embed = nn.Embed(
        num_embeddings=self.cfg.vocab_size,
        features=self.cfg.d_model,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        embedding_init=nn.initializers.normal(stddev=0.02),
        name="embed",
    )
    if self.cfg.donor_embed_dim > 0:
      self.donor_embed_norm = RMSNorm(eps=self.cfg.rms_norm_eps, name="donor_embed_norm")
      self.donor_embed_proj = nn.Dense(
          self.cfg.d_model,
          use_bias=False,
          kernel_init=nn.initializers.zeros,
          dtype=self.cfg.dtype,
          param_dtype=jnp.float32,
          name="donor_embed_proj",
      )
    self.trunk = LoomRecurrentTrunkStep(self.cfg, name="trunk")
    self.coda_and_head = LoomCodaChunkStep(self.cfg, name="coda_and_head")

  def __call__(
      self,
      input_ids: jax.Array,
      targets: jax.Array | None = None,
      engram_23: jax.Array | None = None,
      engram_2: jax.Array | None = None,
      donor_embeds: jax.Array | None = None,
  ) -> jax.Array:
    cfg = self.cfg
    bsz, seq_len = input_ids.shape
    w = cfg.chunk_size
    m_chunks = seq_len // w

    tok_emb = self.embed(input_ids).astype(cfg.dtype)
    if cfg.donor_embed_dim > 0:
      de = (
          jnp.zeros((bsz, seq_len, cfg.donor_embed_dim), dtype=cfg.dtype)
          if donor_embeds is None
          else donor_embeds.astype(cfg.dtype)
      )
      tok_emb = tok_emb + self.donor_embed_proj(self.donor_embed_norm(de))
    tok_chunks = tok_emb.reshape(bsz, m_chunks, w, cfg.d_model).swapaxes(0, 1)

    if cfg.use_external_engram:
      e23 = (
          jnp.zeros((bsz, seq_len, cfg.external_engram_dim_23), dtype=cfg.dtype)
          if engram_23 is None
          else engram_23.astype(cfg.dtype)
      )
      e2 = (
          jnp.zeros((bsz, seq_len, cfg.external_engram_dim_2), dtype=cfg.dtype)
          if engram_2 is None
          else engram_2.astype(cfg.dtype)
      )
      e23_chunks = e23.reshape(bsz, m_chunks, w, cfg.external_engram_dim_23).swapaxes(0, 1)
      e2_chunks = e2.reshape(bsz, m_chunks, w, cfg.external_engram_dim_2).swapaxes(0, 1)
    else:
      e23_chunks = jnp.zeros((m_chunks, bsz, w, 1), dtype=cfg.dtype)
      e2_chunks = jnp.zeros((m_chunks, bsz, w, 1), dtype=cfg.dtype)

    if self.is_initializing():
      bnd0 = make_zero_loom_boundary(bsz, cfg)
      kb0 = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      vb0 = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype)
      x0, m0, _, _, _ = self.trunk(
          tok_chunks[0], e23_chunks[0], e2_chunks[0], bnd0, kb0, vb0, jnp.array(0, dtype=jnp.int32)
      )
      x_chunks = jnp.broadcast_to(x0[None, ...], (m_chunks,) + x0.shape)
      m_chunks_out = jnp.broadcast_to(m0[None, ...], (m_chunks,) + m0.shape)
      k_buf, v_buf = kb0, vb0
    else:
      trunk_params = self.variables["params"]["trunk"]
      x_chunks, m_chunks_out, k_buf, v_buf = _run_loom_trunk_custom_vjp(
          trunk_params, tok_chunks, e23_chunks, e2_chunks, cfg
      )

    k_coda = k_buf[:, cfg.n_exec_write_attn_layers :]
    v_coda = v_buf[:, cfg.n_exec_write_attn_layers :]
    h_final = self.coda_and_head(x_chunks, m_chunks_out, k_coda, v_coda)

    if cfg.tie_embeddings:
      lm_w = self.variables["params"]["embed"]["embedding"]
    else:
      lm_w = self.variables["params"]["coda_and_head"]["lm_head"]["kernel"].T

    if targets is not None:
      return chunked_linear_cross_entropy(h_final, lm_w, targets, chunk_size=w)
    return jnp.einsum("btd,vd->btv", h_final, lm_w.astype(h_final.dtype), preferred_element_type=jnp.float32)


def count_loom_parameters(params: Any) -> dict[str, int]:
  """Summarize Loom-YAM v2 parameter counts by top-level component."""
  out: dict[str, int] = {}
  total = 0
  for k, v in params.items():
    n = sum(int(x.size) for x in jax.tree.leaves(v))
    out[k] = n
    total += n
  out["non_embed"] = total - out.get("embed", 0)
  out["total"] = total
  return out


def init_loom_train_state(
    model_cfg: LoomYAMConfig,
    train_cfg: TrainConfig,
    mesh: Mesh,
):
  """Initialize FP32 master params + Muon/AdamW optimizer state with ZeRO-1 sharding."""
  model = LoomYAMModel(model_cfg)
  rng = jax.random.PRNGKey(train_cfg.seed)
  dummy_ids = jnp.zeros((1, model_cfg.seq_len), dtype=jnp.int32)
  param_shapes = jax.eval_shape(model.init, rng, dummy_ids)["params"]
  optimizer = build_optimizer(param_shapes, train_cfg)
  opt_shapes = jax.eval_shape(optimizer.init, param_shapes)

  param_shardings = make_zero1_sharding_for_tree(param_shapes, mesh)
  opt_shardings = make_zero1_sharding_for_tree(opt_shapes, mesh)
  step_sharding = NamedSharding(mesh, P())

  @jax.jit(out_shardings=(step_sharding, param_shardings, opt_shardings))
  def _init(key):
    p = model.init(key, dummy_ids)["params"]
    o = optimizer.init(p)
    return jnp.array(0, dtype=jnp.int32), p, o

  step, params, opt_state = _init(rng)
  return (step, params, opt_state), optimizer, (step_sharding, param_shardings, opt_shardings)


def make_loom_train_step(
    model_cfg: LoomYAMConfig,
    train_cfg: TrainConfig,
    optimizer: optax.GradientTransformation,
    mesh: Mesh,
    state_shardings: tuple[Any, Any, Any],
    use_donor_inputs: bool = False,
):
  """Explicit `shard_map` ZeRO-1 training step for Loom-YAM v2 (TPU v5e-8 & CUDA GPU).

  When `use_donor_inputs=True`, the returned jitted step accepts
  `(step, params_fp32, opt_state, input_ids, targets, donor_embeds, engram_23, engram_2)`
  where donor tensors have shape `[grad_accum, global_batch, seq_len, dim]` and are
  sharded strictly across `"data"` with zero accelerator VRAM for frozen donor tables.
  """
  step_sharding, param_shardings, opt_shardings = state_shardings
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  donor_sharding = NamedSharding(mesh, P(None, "data", None, None))
  n_devices = mesh.size
  grad_out_specs = jax.tree.map(lambda s: s.spec, param_shardings)
  model = LoomYAMModel(model_cfg)

  loss_scale = 1024.0 if model_cfg.dtype == jnp.float16 else 1.0
  inv_loss_scale = jnp.asarray(1.0 / loss_scale, dtype=jnp.float32)

  def _reduce_scatter_leaf(g: jax.Array, pspec: P) -> jax.Array:
    g_f32 = g.astype(jnp.float32)
    if loss_scale != 1.0:
      g_f32 = g_f32 * inv_loss_scale
    if n_devices == 1:
      return g_f32
    spec_tuple = tuple(pspec)
    if "data" in spec_tuple:
      return jax.lax.psum_scatter(
          g_f32, "data", scatter_dimension=spec_tuple.index("data"), tiled=True
      ) / float(n_devices)
    return jax.lax.psum(g_f32, "data") / float(n_devices)

  def _zero_sharded_leaf(p: jax.Array, pspec: P) -> jax.Array:
    shape = list(p.shape)
    spec_tuple = tuple(pspec)
    if n_devices > 1 and "data" in spec_tuple:
      ax = spec_tuple.index("data")
      shape[ax] = shape[ax] // n_devices
    return jnp.zeros(tuple(shape), dtype=jnp.float32)

  if not use_donor_inputs:
    def _step(step, params_fp32, opt_state, input_ids, targets):
      params_compute = jax.tree.map(
          lambda x: jax.lax.with_sharding_constraint(
              x.astype(jnp.float32 if x.size <= 65_536 else model_cfg.dtype), replicated
          ),
          params_fp32,
      )
      params_in_specs = jax.tree.map(lambda _: P(), params_fp32)

      def _local_microbatch_loop(p_comp, xs_local, ys_local):
        def _loss_fn(p, xb, yb):
          raw_loss = model.apply({"params": p}, xb, targets=yb)
          return raw_loss * jnp.asarray(loss_scale, dtype=jnp.float32), raw_loss

        if train_cfg.grad_accum_steps == 1:
          (_, loss_mean), grads0 = jax.value_and_grad(_loss_fn, has_aux=True)(p_comp, xs_local[0], ys_local[0])
          g_acc = jax.tree.map(_reduce_scatter_leaf, grads0, grad_out_specs)
        else:
          def _accum_body(carry, xy):
            g_acc_c, loss_acc = carry
            xb, yb = xy
            (_, loss_b), grads_b = jax.value_and_grad(_loss_fn, has_aux=True)(p_comp, xb, yb)
            grads_sharded = jax.tree.map(_reduce_scatter_leaf, grads_b, grad_out_specs)
            return (jax.tree.map(jnp.add, g_acc_c, grads_sharded), loss_acc + loss_b), None

          g_init = jax.tree.map(_zero_sharded_leaf, p_comp, grad_out_specs)
          loss_init = jnp.asarray(0.0, dtype=jnp.float32)
          (g_sum, loss_sum), _ = jax.lax.scan(_accum_body, (g_init, loss_init), (xs_local, ys_local))
          inv_ga = 1.0 / float(train_cfg.grad_accum_steps)
          g_acc = jax.tree.map(lambda g: g * inv_ga, g_sum)
          loss_mean = loss_sum * inv_ga
        loss_global = jax.lax.pmean(loss_mean, "data") if n_devices > 1 else loss_mean
        return g_acc, loss_global

      grads_sharded, loss = _run_shard_map(
          _local_microbatch_loop,
          mesh=mesh,
          in_specs=(params_in_specs, P(None, "data", None), P(None, "data", None)),
          out_specs=(grad_out_specs, P()),
      )(params_compute, input_ids, targets)

      sq_norm = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in jax.tree.leaves(grads_sharded))
      grad_norm = jnp.sqrt(sq_norm + 1e-30)
      updates, new_opt_state = optimizer.update(grads_sharded, opt_state, params_fp32)
      new_params = optax.apply_updates(params_fp32, updates)
      return step + 1, new_params, new_opt_state, {"loss": loss, "grad_norm": grad_norm}

    return jax.jit(
        _step,
        in_shardings=(step_sharding, param_shardings, opt_shardings, batch_sharding, batch_sharding),
        out_shardings=(step_sharding, param_shardings, opt_shardings, replicated),
        donate_argnums=(1, 2),
    )

  def _step_donor(step, params_fp32, opt_state, input_ids, targets, donor_embeds, engram_23, engram_2):
    params_compute = jax.tree.map(
        lambda x: jax.lax.with_sharding_constraint(
            x.astype(jnp.float32 if x.size <= 65_536 else model_cfg.dtype), replicated
        ),
        params_fp32,
    )
    params_in_specs = jax.tree.map(lambda _: P(), params_fp32)

    def _local_microbatch_loop(p_comp, xs_local, ys_local, de_local, e23_local, e2_local):
      def _loss_fn(p, xb, yb, deb, e23b, e2b):
        raw_loss = model.apply(
            {"params": p},
            xb,
            targets=yb,
            engram_23=e23b if model_cfg.use_external_engram else None,
            engram_2=e2b if model_cfg.use_external_engram else None,
            donor_embeds=deb if model_cfg.donor_embed_dim > 0 else None,
        )
        return raw_loss * jnp.asarray(loss_scale, dtype=jnp.float32), raw_loss

      if train_cfg.grad_accum_steps == 1:
        (_, loss_mean), grads0 = jax.value_and_grad(_loss_fn, has_aux=True)(
            p_comp, xs_local[0], ys_local[0], de_local[0], e23_local[0], e2_local[0]
        )
        g_acc = jax.tree.map(_reduce_scatter_leaf, grads0, grad_out_specs)
      else:
        def _accum_body(carry, batch_slice):
          g_acc_c, loss_acc = carry
          xb, yb, deb, e23b, e2b = batch_slice
          (_, loss_b), grads_b = jax.value_and_grad(_loss_fn, has_aux=True)(
              p_comp, xb, yb, deb, e23b, e2b
          )
          grads_sharded = jax.tree.map(_reduce_scatter_leaf, grads_b, grad_out_specs)
          return (jax.tree.map(jnp.add, g_acc_c, grads_sharded), loss_acc + loss_b), None

        g_init = jax.tree.map(_zero_sharded_leaf, p_comp, grad_out_specs)
        loss_init = jnp.asarray(0.0, dtype=jnp.float32)
        (g_sum, loss_sum), _ = jax.lax.scan(
            _accum_body,
            (g_init, loss_init),
            (xs_local, ys_local, de_local, e23_local, e2_local),
        )
        inv_ga = 1.0 / float(train_cfg.grad_accum_steps)
        g_acc = jax.tree.map(lambda g: g * inv_ga, g_sum)
        loss_mean = loss_sum * inv_ga
      loss_global = jax.lax.pmean(loss_mean, "data") if n_devices > 1 else loss_mean
      return g_acc, loss_global

    grads_sharded, loss = _run_shard_map(
        _local_microbatch_loop,
        mesh=mesh,
        in_specs=(
            params_in_specs,
            P(None, "data", None),
            P(None, "data", None),
            P(None, "data", None, None),
            P(None, "data", None, None),
            P(None, "data", None, None),
        ),
        out_specs=(grad_out_specs, P()),
    )(params_compute, input_ids, targets, donor_embeds, engram_23, engram_2)

    sq_norm = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in jax.tree.leaves(grads_sharded))
    grad_norm = jnp.sqrt(sq_norm + 1e-30)
    updates, new_opt_state = optimizer.update(grads_sharded, opt_state, params_fp32)
    new_params = optax.apply_updates(params_fp32, updates)
    return step + 1, new_params, new_opt_state, {"loss": loss, "grad_norm": grad_norm}

  return jax.jit(
      _step_donor,
      in_shardings=(
          step_sharding,
          param_shardings,
          opt_shardings,
          batch_sharding,
          batch_sharding,
          donor_sharding,
          donor_sharding,
          donor_sharding,
      ),
      out_shardings=(step_sharding, param_shardings, opt_shardings, replicated),
      donate_argnums=(1, 2),
  )
