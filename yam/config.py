"""Model and training configurations for Yet Another Model (YAM)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import jax.numpy as jnp


@dataclass(frozen=True)
class YAMConfig:
  """Architecture configuration for YAM.

  Default configuration targets ~421M dense hybrid backbone + ~399M TN-gram (~820M total)
  with GPT-2 padded vocabulary (50,304) and T=2048 (16 chunks of 128) for
  Kaggle TPU v5e-8. By default, the first layer of each AttnRes block uses Mamba-3 MIMO
  (arXiv:2603.15569) while the remaining layers use Joint-Softmax GQA + Unified TPA KV.
  """

  # Vocabulary and sequence geometry
  vocab_size: int = 50_304
  seq_len: int = 2048
  chunk_size: int = 128  # Exact sliding-window size W and parallel chunk size

  # Backbone depth/width (8 AttnRes blocks x 3 layers; blocks 0..6 write global KV,
  # block 7 is the parallel coda block outside the recurrent cycle).
  d_model: int = 1024
  n_layers: int = 24
  n_blocks: int = 8
  drop_last_block_from_kv: bool = True

  # Hybrid Mamba-3 first-layer-per-block (Lahoti, Dao, Gu et al., arXiv:2603.15569)
  # Replaces layer 0 of each AttnRes block (l_idx % layers_per_block == 0) with a Mamba-3
  # SSM mixer (exponential-trapezoidal discretization + complex RoPE state + MIMO rank R +
  # pre-gate headwise RMSNorm for hybrid long-context stability).
  use_mamba3_first_layer: bool = True
  mamba3_d_state: int = 64  # Paper: MIMO N=64 matches Mamba-2 N=128 at 2x smaller state
  mamba3_expand: int = 2  # d_inner = expand * d_model
  mamba3_headdim: int = 64  # Per-head feature dim P (nheads = d_inner // headdim)
  mamba3_ngroups: int = 1  # Shared B/C groups (MVA head structure)
  mamba3_mimo_rank: int = 4  # R=4 MIMO (set 1 for SISO)
  mamba3_rope_fraction: float = 0.5  # Fraction of d_state rotated by complex phase (0.5 or 1.0)
  mamba3_chunk_size: int = 32  # SSD sub-chunk C (32 * R=4 = 128 TPU MXU tile)
  mamba3_outproj_norm: bool = True  # Paper Sec. 3.4: pre-gate headwise RMSNorm for hybrids
  mamba3_dt_min: float = 0.001
  mamba3_dt_max: float = 0.1
  mamba3_dt_init_floor: float = 1e-4
  mamba3_a_floor: float = 1e-4

  # Per-layer GQA + Joint Softmax (Local SWA-128 + Global <= t-128)
  n_heads: int = 16
  n_kv_heads: int = 4
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10_000.0
  kv_conv_kernel: int = 4  # Inkling 4-tap causal depthwise KV conv
  attn_gate_mode: Literal["head", "elementwise"] = "head"

  # Dense SwiGLU FFN
  d_ff: int = 3072

  # Unified Global TPA KV Writer (varying AttnRes mix per rank -> per-attention-layer GQA)
  tpa_rank_k: int = 8
  tpa_rank_v: int = 8
  attnres_kv_noise_std: float = 0.1  # Scaled by 1/sqrt(d_model) so logit std ~0.1
  kv_hop_gamma: float = 1.0  # 1.0 = exact full BPTT; <1.0 = exponential hop damping

  # Tensorized Engram (TN-gram, arXiv:2606.08347)
  use_tn_gram: bool = True
  tn_gram_max_order: int = 5  # Suffix 2-, 3-, 4-, 5-grams
  tn_gram_rank: int = 1536  # 5 * 50,304 * 1,536 = 386.3M + 12.6M M_K/M_V = ~399M
  tn_gram_layers: tuple[int, ...] = (1,)  # Injection layer indices (0-based)
  tn_gram_conv_kernel: int = 4

  # Optional parallel MTP-1 head attached after Block N-1 (outside the recurrent scan)
  use_mtp: bool = False
  mtp_loss_weight: float = 0.3
  use_soft_mtp: bool = True  # Soft-MTP KL gradient-recovery routing (arXiv:2610.38331v2)
  mtp_kv_share: bool = True  # Reuse Layer L-1 local+global KV (GLM-5.2 KVShare; 0 extra KV cache)

  # Embeddings & numerics
  tie_embeddings: bool = True
  rms_norm_eps: float = 1e-6
  dtype_str: Literal["bfloat16", "float16", "float32"] = "bfloat16"

  # Execution backend knobs
  attn_backend: Literal["online_einsum", "splash", "coda_splash"] = "online_einsum"
  splash_interpret: bool = False
  use_custom_vjp_scan: bool = True
  remat_coda_layers: bool = True
  remat_mamba3_subchunks: bool = False  # Trunk & Coda already remat at chunk/macro level; True saves extra HBM
  use_mamba3_pallas: bool = False       # Optional Mosaic TPU Pallas fused SSD sub-chunk kernel
  remat_coda_attn_chunks: bool = True  # Checkpoint chunk-W Coda attention scan to bound HBM to O(W*T)

  def __post_init__(self) -> None:
    if self.n_layers % self.n_blocks != 0:
      raise ValueError(
          f"n_layers ({self.n_layers}) must be divisible by n_blocks ({self.n_blocks})"
      )
    if self.seq_len % self.chunk_size != 0:
      raise ValueError(
          f"seq_len ({self.seq_len}) must be divisible by chunk_size ({self.chunk_size})"
      )
    if self.n_heads % self.n_kv_heads != 0:
      raise ValueError(
          f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
      )
    rot_dim = int(self.head_dim * self.rope_fraction)
    if rot_dim % 2 != 0:
      raise ValueError(
          f"head_dim * rope_fraction ({rot_dim}) must be even for RoPE"
      )
    if self.drop_last_block_from_kv and self.n_blocks < 2:
      raise ValueError("drop_last_block_from_kv=True requires n_blocks >= 2")
    if self.use_mamba3_first_layer:
      if self.layers_per_block < 2:
        raise ValueError(
            "use_mamba3_first_layer=True requires layers_per_block >= 2 so each block retains "
            "at least one Attention layer (including Layer L-1 for KVShare MTP)."
        )
      if self.mamba3_d_inner % self.mamba3_headdim != 0:
        raise ValueError(
            f"mamba3_d_inner ({self.mamba3_d_inner}) must be divisible by "
            f"mamba3_headdim ({self.mamba3_headdim})"
        )
      if self.mamba3_nheads % self.mamba3_ngroups != 0:
        raise ValueError(
            f"mamba3_nheads ({self.mamba3_nheads}) must be divisible by "
            f"mamba3_ngroups ({self.mamba3_ngroups})"
        )
      if self.mamba3_mimo_rank < 1:
        raise ValueError(f"mamba3_mimo_rank must be >= 1, got {self.mamba3_mimo_rank}")
      if self.mamba3_d_state < 2 or self.mamba3_num_rope_angles < 1:
        raise ValueError(
            f"mamba3_d_state ({self.mamba3_d_state}) and mamba3_rope_fraction "
            f"({self.mamba3_rope_fraction}) must yield >= 1 rotary pair"
        )
      if self.mamba3_chunk_size < 1:
        raise ValueError(f"mamba3_chunk_size must be >= 1, got {self.mamba3_chunk_size}")
      if self.mamba3_chunk_size > self.chunk_size or self.chunk_size % self.mamba3_chunk_size != 0:
        raise ValueError(
            f"chunk_size ({self.chunk_size}) must be a positive multiple of "
            f"mamba3_chunk_size ({self.mamba3_chunk_size})"
        )
    if self.use_tn_gram and self.tn_gram_max_order < 2:
      raise ValueError("tn_gram_max_order must be >= 2")
    if self.mtp_loss_weight < 0.0:
      raise ValueError(f"mtp_loss_weight must be >= 0, got {self.mtp_loss_weight}")
    if self.use_mtp and self.mtp_kv_share and not self.drop_last_block_from_kv:
      raise ValueError(
          "mtp_kv_share=True requires drop_last_block_from_kv=True so Layer L-1 runs in the coda"
      )
    for l_idx in self.tn_gram_layers:
      if not (0 <= l_idx < self.n_layers):
        raise ValueError(f"tn_gram layer index {l_idx} out of range [0, {self.n_layers})")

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
  def n_write_blocks(self) -> int:
    """Number of AttnRes blocks participating in the recurrent global-KV trunk."""
    return self.n_blocks - 1 if self.drop_last_block_from_kv else self.n_blocks

  @property
  def n_coda_blocks(self) -> int:
    """Number of AttnRes blocks in the parallel coda outside the recurrent cycle."""
    return self.n_blocks - self.n_write_blocks

  @property
  def n_write_layers(self) -> int:
    """Total number of layers (Mamba-3 + Attention) inside the chunk-128 recurrent trunk."""
    return self.n_write_blocks * self.layers_per_block

  @property
  def n_coda_layers(self) -> int:
    """Total number of layers (Mamba-3 + Attention) in the parallel coda block."""
    return self.n_layers - self.n_write_layers

  @property
  def n_write_mamba_layers(self) -> int:
    """Number of Mamba-3 layers inside the recurrent trunk (1 per block when enabled)."""
    return self.n_write_blocks if self.use_mamba3_first_layer else 0

  @property
  def n_coda_mamba_layers(self) -> int:
    """Number of Mamba-3 layers inside the parallel coda (1 per coda block when enabled)."""
    return self.n_coda_blocks if self.use_mamba3_first_layer else 0

  @property
  def n_mamba_layers(self) -> int:
    """Total number of Mamba-3 layers across the model."""
    return self.n_write_mamba_layers + self.n_coda_mamba_layers

  @property
  def n_write_attn_layers(self) -> int:
    """Number of Joint-Softmax GQA Attention layers inside the recurrent trunk."""
    return self.n_write_layers - self.n_write_mamba_layers

  @property
  def n_coda_attn_layers(self) -> int:
    """Number of Joint-Softmax GQA Attention layers inside the parallel coda."""
    return self.n_coda_layers - self.n_coda_mamba_layers

  @property
  def n_attn_layers(self) -> int:
    """Total number of Attention layers consuming Unified Global TPA KV & SWA-W rings."""
    return self.n_layers - self.n_mamba_layers

  @property
  def attn_layers_per_block(self) -> int:
    """Number of Attention layers per AttnRes block."""
    return self.layers_per_block - 1 if self.use_mamba3_first_layer else self.layers_per_block

  @property
  def mamba3_d_inner(self) -> int:
    return int(self.mamba3_expand * self.d_model)

  @property
  def mamba3_nheads(self) -> int:
    return self.mamba3_d_inner // self.mamba3_headdim

  @property
  def mamba3_rot_dim(self) -> int:
    raw = int(self.mamba3_d_state * self.mamba3_rope_fraction)
    return (raw // 2) * 2

  @property
  def mamba3_num_rope_angles(self) -> int:
    return self.mamba3_rot_dim // 2

  @property
  def mamba3_effective_chunk_size(self) -> int:
    """Sub-chunk length C for Mamba-3 SSD guaranteed to divide `chunk_size` (and `seq_len`)."""
    return math.gcd(self.chunk_size, self.mamba3_chunk_size)

  def is_mamba3_layer(self, l_idx: int) -> bool:
    """Return True if global layer index `l_idx` is a Mamba-3 layer."""
    return self.use_mamba3_first_layer and (l_idx % self.layers_per_block == 0)

  @property
  def n_kv_sources(self) -> int:
    """Number of Block AttnRes states fed into the Global TPA KV Writer (emb + write blocks)."""
    return self.n_write_blocks + 1

  @property
  def n_chunks(self) -> int:
    return self.seq_len // self.chunk_size

  @property
  def rotary_dim(self) -> int:
    return int(self.head_dim * self.rope_fraction)

  @property
  def kv_groups(self) -> int:
    return self.n_heads // self.n_kv_heads

  @classmethod
  def default_800m(cls, **overrides) -> "YAMConfig":
    """~421M hybrid Mamba-3/GQA backbone + ~399M TN-gram (~820M total) for Kaggle TPU v5e-8."""
    return cls(**overrides)

  @classmethod
  def medium_400m(cls, **overrides) -> "YAMConfig":
    """Mid-scale scaling-ladder preset (~199M hybrid backbone + ~198M TN-gram, fits 1 Kaggle session)."""
    defaults = dict(
        d_model=768,
        n_layers=18,
        n_blocks=6,  # 3 layers/block -> blocks 0..4 recurrent (5M+10A), block 5 coda (1M+2A)
        n_heads=12,
        n_kv_heads=4,
        head_dim=128,
        d_ff=2304,
        tpa_rank_k=6,
        tpa_rank_v=6,
        tn_gram_rank=768,
        tn_gram_layers=(1,),
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def small_150m(cls, **overrides) -> "YAMConfig":
    """Fast ablation scaling-ladder preset (~73M hybrid backbone + ~65M TN-gram, ~1.5-2h on TPU v5e-8)."""
    defaults = dict(
        d_model=512,
        n_layers=12,
        n_blocks=4,  # 3 layers/block -> blocks 0..2 recurrent (3M+6A), block 3 coda (1M+2A)
        n_heads=8,
        n_kv_heads=2,
        head_dim=128,
        d_ff=1536,
        tpa_rank_k=4,
        tpa_rank_v=4,
        tn_gram_rank=256,
        tn_gram_layers=(1,),
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def tiny_for_test(cls, **overrides) -> "YAMConfig":
    """Fast CPU-friendly config exercising every architectural component (including Mamba-3 MIMO)."""
    defaults = dict(
        vocab_size=256,
        seq_len=32,
        chunk_size=8,
        d_model=64,
        n_layers=6,
        n_blocks=3,  # 2 layers/block -> blocks 0..1 recurrent (2M+2A), block 2 coda (1M+1A)
        use_mamba3_first_layer=True,
        mamba3_d_state=16,
        mamba3_expand=2,
        mamba3_headdim=16,  # 8 heads (divisible by 8 for 8-dev ZeRO-1 tests)
        mamba3_ngroups=1,
        mamba3_mimo_rank=4,
        mamba3_rope_fraction=0.5,
        mamba3_chunk_size=4,  # 2 SSD sub-chunks per 8-tok trunk chunk
        mamba3_outproj_norm=True,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        rope_fraction=0.25,  # 4 rotary dims (2 pairs)
        kv_conv_kernel=4,
        d_ff=128,
        tpa_rank_k=4,
        tpa_rank_v=4,
        use_tn_gram=True,
        tn_gram_max_order=5,
        tn_gram_rank=32,
        tn_gram_layers=(1,),
        tn_gram_conv_kernel=4,
        dtype_str="float32",
        attn_backend="online_einsum",
        use_custom_vjp_scan=True,
        remat_coda_layers=False,
    )
    defaults.update(overrides)
    return cls(**defaults)

  @classmethod
  def from_preset(cls, preset: str, **overrides) -> "YAMConfig":
    """Instantiate a scaling-ladder preset by name."""
    table = {
        "tiny": cls.tiny_for_test,
        "small_150m": cls.small_150m,
        "150m": cls.small_150m,
        "medium_400m": cls.medium_400m,
        "400m": cls.medium_400m,
        "full_800m": cls.default_800m,
        "800m": cls.default_800m,
    }
    if preset not in table:
      raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(table)}")
    return table[preset](**overrides)


@dataclass(frozen=True)
class TrainConfig:
  """Training hyperparameters tuned for Kaggle TPU v5e-8 (8 x 16 GB HBM, ZeRO-1)."""

  batch_size_per_device: int = 16  # Global batch = 128 seqs * 2048 = 262,144 tok/step (no accum)
  grad_accum_steps: int = 1  # Effective batch = 262,144 tokens/step (halves ICI collectives & scan weight reads)
  total_steps: int = 20_000
  warmup_steps: int = 500
  decay_steps: int = 2_000  # WSD cooldown phase

  # Optimizer learning rates (Muon on 2D matrices, AdamW on embeddings/norms, higher LR on TN-gram)
  muon_lr: float = 1e-3
  adamw_lr: float = 3e-4
  tn_gram_lr: float = 1e-3  # ~3.3x AdamW LR for sparse n-gram CP tables
  min_lr_ratio: float = 0.1

  muon_weight_decay: float = 0.01
  adamw_weight_decay: float = 0.01
  muon_consistent_rms: float = 0.2
  grad_clip_norm: float = 1.0

  seed: int = 42
  log_every: int = 10
  ckpt_every: int = 1000
  ckpt_dir: str = "checkpoints/yam_800m"
  keep_last_n_ckpts: int = 2  # Prune older checkpoints in ckpt_dir to stay under Kaggle's 20 GiB disk cap
  max_session_minutes: float | None = 480.0  # Auto-checkpoint & stop cleanly before Kaggle's 9h cap
  remaining_quota_hours: float | None = None  # Remaining weekly Kaggle TPU quota (hours); None = ignore
  quota_safety_margin_hours: float = 1.0  # Stop this many hours before remaining weekly quota hits 0

  def __post_init__(self) -> None:
    if self.batch_size_per_device < 1:
      raise ValueError(f"batch_size_per_device must be >= 1, got {self.batch_size_per_device}")
    if self.grad_accum_steps < 1:
      raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
    if self.total_steps < 1:
      raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
    if self.warmup_steps < 0 or self.decay_steps < 0:
      raise ValueError(
          f"warmup_steps ({self.warmup_steps}) and decay_steps ({self.decay_steps}) must be >= 0"
      )
    if self.keep_last_n_ckpts < 0:
      raise ValueError(f"keep_last_n_ckpts must be >= 0, got {self.keep_last_n_ckpts}")
    if self.max_session_minutes is not None and self.max_session_minutes <= 0:
      raise ValueError(
          f"max_session_minutes must be None or > 0, got {self.max_session_minutes}"
      )
    if self.remaining_quota_hours is not None and self.remaining_quota_hours < 0:
      raise ValueError(
          f"remaining_quota_hours must be None or >= 0, got {self.remaining_quota_hours}"
      )
    if self.quota_safety_margin_hours < 0:
      raise ValueError(
          f"quota_safety_margin_hours must be >= 0, got {self.quota_safety_margin_hours}"
      )

