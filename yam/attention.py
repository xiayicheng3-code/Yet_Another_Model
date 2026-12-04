"""Joint-Softmax GQA Attention (Local SWA-128 + Global Unified Recurrent TPA KV).

Supports three execution paths that share identical weights and exact mathematics:
  1. `forward_chunk`: Chunk-W (W=128) execution inside the recurrent trunk (blocks 0..N-2).
     Supports both `online_einsum` (zero KV copy, CPU/GPU/TPU) and TPU Pallas
     `splash_attention` (100% static mask + dynamic SegmentIds, zero recompilation).
  2. `forward_full_seq`: Fully parallel `[B, T]` execution for the coda block (block N-1)
     outside the recurrent cycle, with both `online_einsum` and static-mask `splash`.
  3. `forward_decode_step`: Single-token autoregressive decoding using compact FlashTPA
     factor-space attention (never materializes `[T, L, H_kv, d_h]`!) + W-slot SWA ring.
"""

from __future__ import annotations

from functools import lru_cache

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from yam.config import YAMConfig
from yam.nn_ops import (
    RMSNorm,
    apply_partial_rope,
    causal_conv1d_short,
    identity_conv_init,
)

_NEG_INF = -1e30


def _online_softmax_merge(
    out_loc: jax.Array,
    lse_loc: jax.Array,
    out_glob: jax.Array,
    lse_glob: jax.Array,
    has_glob: jax.Array,
) -> jax.Array:
  """Exact, NaN-safe online softmax merge of local SWA and global attention branches.

  When `has_glob` is False (tokens t < W, where global KV set is empty), returns
  `out_loc` identically with zero gradient flowing into the empty global branch.

  Args:
    out_loc: `[B, H_kv, g, Q, d_h]` (float32)
    lse_loc: `[B, H_kv, g, Q]` (float32)
    out_glob: `[B, H_kv, g, Q, d_h]` (float32)
    lse_glob: `[B, H_kv, g, Q]` (float32)
    has_glob: Broadcastable boolean mask `[..., Q]` indicating >=1 valid global key.
  """
  lse_glob_eff = jnp.where(has_glob, lse_glob, _NEG_INF)
  m = jnp.maximum(lse_loc, lse_glob_eff)
  w_loc = jnp.exp(lse_loc - m)
  w_glob = jnp.where(has_glob, jnp.exp(lse_glob_eff - m), 0.0)
  denom = w_loc + w_glob
  return (w_loc[..., None] * out_loc + w_glob[..., None] * out_glob) / denom[..., None]


def _masked_sdpa_with_lse(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    scale: float,
) -> tuple[jax.Array, jax.Array]:
  """GQA scaled dot-product attention returning FP32 `(out, lse)` with safe masking.

  Args:
    q: `[B, H_kv, g, Q, d_h]`
    k: `[B, H_kv, K, d_h]`
    v: `[B, H_kv, K, d_h]`
    mask: Boolean mask broadcastable to `[B, H_kv, g, Q, K]` (typically `[1, 1, 1, Q, K]`).
    scale: `head_dim ** -0.5`.

  Returns:
    `(out_f32, lse_f32)` of shapes `[B, H_kv, g, Q, d_h]` and `[B, H_kv, g, Q]`.
  """
  logits = jnp.einsum("bhgqd,bhkd->bhgqk", q, k, preferred_element_type=jnp.float32) * scale
  logits = jnp.where(mask, logits, _NEG_INF)
  lse = jax.nn.logsumexp(logits, axis=-1)
  probs = jax.nn.softmax(logits, axis=-1)
  # Zero out probabilities on fully-masked rows so gradients into v are strictly 0.
  probs = jnp.where(mask, probs, 0.0)
  out = jnp.einsum("bhgqk,bhkd->bhgqd", probs, v.astype(jnp.float32))
  return out, lse


@lru_cache(maxsize=32)
def _make_chunk_static_mask(chunk_size: int, n_chunks: int) -> np.ndarray:
  """Build pure-NumPy static mask (W, kv_len) for chunk-W Splash Attention."""
  w = chunk_size
  n_slot0 = max(n_chunks - 2, 0) * w
  blocks = []
  if n_slot0 > 0:
    blocks.append(np.ones((w, n_slot0), dtype=bool))  # Slot 0: chunks 0..c-2 (full)
  blocks.append(np.tril(np.ones((w, w), dtype=bool), k=0))  # Slot 1: global chunk c-1 (j <= i)
  blocks.append(np.triu(np.ones((w, w), dtype=bool), k=1))  # Slot 2: local chunk c-1 (j > i)
  blocks.append(np.tril(np.ones((w, w), dtype=bool), k=0))  # Slot 3: local chunk c (j <= i)
  return np.concatenate(blocks, axis=-1)


def _make_chunk_splash_kernel(
    n_heads: int,
    chunk_size: int,
    n_chunks: int,
    interpret: bool,
):
  """Build ONE static-mask Pallas Splash Attention kernel reusable for every chunk c.

  Note: Must NOT be lru_cached because `make_splash_mha_single_device` converts MaskInfo
  to `jax.Array`s, which become tracers when called inside `jax.lax.scan`.
  """
  from jax.experimental.pallas.ops.tpu.splash_attention import (
      splash_attention_kernel,
      splash_attention_mask,
  )

  static_mask = _make_chunk_static_mask(chunk_size, n_chunks)
  mhm = splash_attention_mask.MultiHeadMask(
      [splash_attention_mask.NumpyMask(static_mask)] * n_heads
  )
  bq = min(128, chunk_size)
  bkv = min(128, chunk_size)
  bs = splash_attention_kernel.BlockSizes(
      block_q=bq,
      block_kv=bkv,
      block_kv_compute=bkv,
      block_q_dkv=bq,
      block_kv_dkv=bkv,
      block_kv_dkv_compute=bkv,
      block_q_dq=bq,
      block_kv_dq=bkv,
  )
  return splash_attention_kernel.make_splash_mha_single_device(
      mhm, block_sizes=bs, interpret=interpret
  )


@lru_cache(maxsize=32)
def _make_coda_static_mask(seq_len: int, chunk_size: int) -> np.ndarray:
  """Build pure-NumPy static mask (T, 2T) for parallel coda Splash Attention."""
  t_idx = np.arange(seq_len)[:, None]
  s_idx = np.arange(seq_len)[None, :]
  m_glob = s_idx <= (t_idx - chunk_size)
  m_loc = (s_idx <= t_idx) & (s_idx >= (t_idx - chunk_size + 1))
  return np.concatenate([m_glob, m_loc], axis=-1)


def _make_coda_splash_kernel(
    n_heads: int,
    seq_len: int,
    chunk_size: int,
    interpret: bool,
):
  """Build ONE static-mask Pallas Splash Attention kernel for the parallel coda block."""
  from jax.experimental.pallas.ops.tpu.splash_attention import (
      splash_attention_kernel,
      splash_attention_mask,
  )

  static_mask = _make_coda_static_mask(seq_len, chunk_size)
  mhm = splash_attention_mask.MultiHeadMask(
      [splash_attention_mask.NumpyMask(static_mask)] * n_heads
  )
  bq = min(128, chunk_size)
  bkv = min(128, chunk_size)
  bs = splash_attention_kernel.BlockSizes(
      block_q=bq,
      block_kv=bkv,
      block_kv_compute=bkv,
      block_q_dkv=bq,
      block_kv_dkv=bkv,
      block_kv_dkv_compute=bkv,
      block_q_dq=bq,
      block_kv_dq=bkv,
  )
  return splash_attention_kernel.make_splash_mha_single_device(
      mhm, block_sizes=bs, interpret=interpret
  )


def chunk_joint_attention(
    q: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    k_loc_curr: jax.Array,
    v_loc_curr: jax.Array,
    k_glob_buf: jax.Array,
    v_glob_buf: jax.Array,
    chunk_idx: jax.Array,
    cfg: YAMConfig,
) -> jax.Array:
  """Exact joint-softmax attention over Local SWA-W `[t-W+1, t]` + Global `[0, t-W]`.

  Args:
    q: `[B, H_q, W, d_h]`
    k_loc_prev, v_loc_prev: `[B, H_kv, W, d_h]`
    k_loc_curr, v_loc_curr: `[B, H_kv, W, d_h]`
    k_glob_buf, v_glob_buf: `[B, H_kv, T, d_h]` (valid prefix `< chunk_idx * W`)
    chunk_idx: Scalar int32 chunk index `c in 0..M-1`.
    cfg: Model config.

  Returns:
    Attention output `[B, H_q, W, d_h]` in `q.dtype`.
  """
  bsz, n_heads, w, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  scale = head_dim ** -0.5

  if cfg.attn_backend == "splash":
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

    m = cfg.n_chunks
    n_slot0 = max(m - 2, 0) * w
    # Slice immediate-previous global chunk (c - 1); safe clamp to 0 when c == 0
    # (masked out by kv_seg == 0 anyway).
    prev_start = jnp.maximum(chunk_idx - 1, 0) * w
    k_slot1 = jax.lax.dynamic_slice(
        k_glob_buf, (0, 0, prev_start, 0), (bsz, n_kv, w, head_dim)
    )
    v_slot1 = jax.lax.dynamic_slice(
        v_glob_buf, (0, 0, prev_start, 0), (bsz, n_kv, w, head_dim)
    )

    k_parts = ([k_glob_buf[:, :, :n_slot0, :]] if n_slot0 > 0 else []) + [
        k_slot1,
        k_loc_prev,
        k_loc_curr,
    ]
    v_parts = ([v_glob_buf[:, :, :n_slot0, :]] if n_slot0 > 0 else []) + [
        v_slot1,
        v_loc_prev,
        v_loc_curr,
    ]
    k_all = jnp.concatenate(k_parts, axis=2)
    v_all = jnp.concatenate(v_parts, axis=2)

    q_seg = jnp.ones((w,), dtype=jnp.int32)
    has_prev = (chunk_idx >= 1).astype(jnp.int32)
    seg_parts = []
    if n_slot0 > 0:
      seg_parts.append((jnp.arange(n_slot0) < (chunk_idx - 1) * w).astype(jnp.int32))
    seg_parts.extend([
        jnp.full((w,), has_prev, dtype=jnp.int32),
        jnp.full((w,), has_prev, dtype=jnp.int32),
        jnp.ones((w,), dtype=jnp.int32),
    ])
    kv_seg = jnp.concatenate(seg_parts, axis=0)
    seg_ids = splash_attention_kernel.SegmentIds(q=q_seg, kv=kv_seg)

    kern = _make_chunk_splash_kernel(n_heads, w, m, cfg.splash_interpret)
    # Splash Attention does NOT apply 1/sqrt(d_h) internally -> pre-scale Q.
    q_scaled = (q * scale).astype(q.dtype)
    out = jax.vmap(lambda qi, ki, vi: kern(qi, ki, vi, segment_ids=seg_ids))(
        q_scaled, k_all, v_all
    )
    return out.astype(q.dtype)

  # Default: `online_einsum` (zero global KV copy, exact FP32 online softmax merge).
  q_g = q.reshape(bsz, n_kv, g, w, head_dim)

  k_loc = jnp.concatenate([k_loc_prev, k_loc_curr], axis=2)  # [B, H_kv, 2W, d_h]
  v_loc = jnp.concatenate([v_loc_prev, v_loc_curr], axis=2)

  q_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)[:, None]  # [W, 1]
  loc_pos = (chunk_idx - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]  # [1, 2W]
  loc_mask = (loc_pos >= 0) & (loc_pos <= q_pos) & (loc_pos >= (q_pos - w + 1))

  out_loc, lse_loc = _masked_sdpa_with_lse(
      q_g, k_loc, v_loc, loc_mask[None, None, None, :, :], scale
  )

  t_glob = k_glob_buf.shape[2]
  glob_pos = jnp.arange(t_glob, dtype=jnp.int32)[None, :]  # [1, T]
  glob_mask = glob_pos <= (q_pos - w)  # [W, T]
  has_glob = jnp.any(glob_mask, axis=-1)[None, None, None, :]  # [1, 1, 1, W]

  out_glob, lse_glob = _masked_sdpa_with_lse(
      q_g, k_glob_buf, v_glob_buf, glob_mask[None, None, None, :, :], scale
  )

  out = _online_softmax_merge(out_loc, lse_loc, out_glob, lse_glob, has_glob)
  return out.reshape(bsz, n_heads, w, head_dim).astype(q.dtype)


def full_seq_joint_attention(
    q: jax.Array,
    k_loc: jax.Array,
    v_loc: jax.Array,
    k_glob: jax.Array,
    v_glob: jax.Array,
    cfg: YAMConfig,
) -> jax.Array:
  """Parallel `[B, T]` exact joint-softmax attention for the coda block.

  Args:
    q: `[B, H_q, T, d_h]`
    k_loc, v_loc: `[B, H_kv, T, d_h]`
    k_glob, v_glob: `[B, H_kv, T, d_h]`
    cfg: Model config.

  Returns:
    Attention output `[B, H_q, T, d_h]` in `q.dtype`.
  """
  bsz, n_heads, seq_len, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  w = cfg.chunk_size
  scale = head_dim ** -0.5

  if cfg.attn_backend in ("splash", "coda_splash"):
    k_all = jnp.concatenate([k_glob, k_loc], axis=2)  # [B, H_kv, 2T, d_h]
    v_all = jnp.concatenate([v_glob, v_loc], axis=2)
    kern = _make_coda_splash_kernel(n_heads, seq_len, w, cfg.splash_interpret)
    q_scaled = (q * scale).astype(q.dtype)
    out = jax.vmap(kern)(q_scaled, k_all, v_all)
    return out.astype(q.dtype)

  # Memory-safe O(W * T) chunk-W checkpointed online_einsum (avoids [B, H, T, T] FP32 logits!)
  if seq_len > w and seq_len % w == 0:
    m_chunks = seq_len // w
    q_chunks = q.reshape(bsz, n_kv, g, m_chunks, w, head_dim).transpose(3, 0, 1, 2, 4, 5)
    k_loc_chunks = k_loc.reshape(bsz, n_kv, m_chunks, w, head_dim).transpose(2, 0, 1, 3, 4)
    v_loc_chunks = v_loc.reshape(bsz, n_kv, m_chunks, w, head_dim).transpose(2, 0, 1, 3, 4)

    z_k = jnp.zeros((1, bsz, n_kv, w, head_dim), dtype=k_loc.dtype)
    z_v = jnp.zeros((1, bsz, n_kv, w, head_dim), dtype=v_loc.dtype)
    k_loc_prev = jnp.concatenate([z_k, k_loc_chunks[:-1]], axis=0)
    v_loc_prev = jnp.concatenate([z_v, v_loc_chunks[:-1]], axis=0)
    glob_pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]  # [1, T]

    def _coda_q_chunk_body(_carry, xs):
      c, q_c, kp_c, kc_c, vp_c, vc_c = xs
      k_pair = jnp.concatenate([kp_c, kc_c], axis=2)  # [B, H_kv, 2W, d_h]
      v_pair = jnp.concatenate([vp_c, vc_c], axis=2)
      q_pos = c * w + jnp.arange(w, dtype=jnp.int32)[:, None]  # [W, 1]
      loc_pos = (c - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]  # [1, 2W]
      loc_mask = (loc_pos >= 0) & (loc_pos <= q_pos) & (loc_pos >= (q_pos - w + 1))
      out_loc, lse_loc = _masked_sdpa_with_lse(
          q_c, k_pair, v_pair, loc_mask[None, None, None, :, :], scale
      )
      glob_mask = glob_pos <= (q_pos - w)  # [W, T]
      has_glob = jnp.any(glob_mask, axis=-1)[None, None, None, :]
      out_glob, lse_glob = _masked_sdpa_with_lse(
          q_c, k_glob, v_glob, glob_mask[None, None, None, :, :], scale
      )
      out_c = _online_softmax_merge(out_loc, lse_loc, out_glob, lse_glob, has_glob)
      return None, out_c.astype(q.dtype)

    _coda_q_fn = (
        jax.checkpoint(_coda_q_chunk_body, prevent_cse=False)
        if cfg.remat_coda_attn_chunks
        else _coda_q_chunk_body
    )
    _, out_chunks = jax.lax.scan(
        _coda_q_fn,
        None,
        (
            jnp.arange(m_chunks, dtype=jnp.int32),
            q_chunks,
            k_loc_prev,
            k_loc_chunks,
            v_loc_prev,
            v_loc_chunks,
        ),
    )
    return out_chunks.transpose(1, 2, 3, 0, 4, 5).reshape(bsz, n_heads, seq_len, head_dim)

  q_g = q.reshape(bsz, n_kv, g, seq_len, head_dim)
  t_idx = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
  s_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, :]

  loc_mask = (s_idx <= t_idx) & (s_idx >= (t_idx - w + 1))
  glob_mask = s_idx <= (t_idx - w)
  has_glob = jnp.any(glob_mask, axis=-1)[None, None, None, :]

  out_loc, lse_loc = _masked_sdpa_with_lse(
      q_g, k_loc, v_loc, loc_mask[None, None, None, :, :], scale
  )
  out_glob, lse_glob = _masked_sdpa_with_lse(
      q_g, k_glob, v_glob, glob_mask[None, None, None, :, :], scale
  )
  out = _online_softmax_merge(out_loc, lse_loc, out_glob, lse_glob, has_glob)
  return out.reshape(bsz, n_heads, seq_len, head_dim).astype(q.dtype)


def full_seq_swa_attention(
    q: jax.Array,
    k_loc: jax.Array,
    v_loc: jax.Array,
    cfg: YAMConfig,
) -> jax.Array:
  """Memory-efficient O(T*W) exact causal SWA-W attention over `[B, T]` (used by parallel MTP-1).

  Scans over `M = T // W` chunks of size `W` when `seq_len > W` and `seq_len % W == 0` so peak
  attention matrix memory is `[B, H_q, W, 2W]` rather than `[B, H_q, T, T]`. Falls back to direct
  masked SDPA for short or non-divisible sequences.
  """
  bsz, n_heads, seq_len, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  w = cfg.chunk_size
  scale = head_dim ** -0.5

  if seq_len > w and seq_len % w == 0:
    m_chunks = seq_len // w
    q_chunks = q.reshape(bsz, n_kv, g, m_chunks, w, head_dim).transpose(3, 0, 1, 2, 4, 5)
    k_chunks = k_loc.reshape(bsz, n_kv, m_chunks, w, head_dim).transpose(2, 0, 1, 3, 4)
    v_chunks = v_loc.reshape(bsz, n_kv, m_chunks, w, head_dim).transpose(2, 0, 1, 3, 4)

    z_k = jnp.zeros((1, bsz, n_kv, w, head_dim), dtype=k_loc.dtype)
    z_v = jnp.zeros((1, bsz, n_kv, w, head_dim), dtype=v_loc.dtype)
    k_prev = jnp.concatenate([z_k, k_chunks[:-1]], axis=0)
    v_prev = jnp.concatenate([z_v, v_chunks[:-1]], axis=0)

    def _chunk_body(_carry, xs):
      c, q_c, kp_c, kc_c, vp_c, vc_c = xs
      k_pair = jnp.concatenate([kp_c, kc_c], axis=2)  # [B, H_kv, 2W, d_h]
      v_pair = jnp.concatenate([vp_c, vc_c], axis=2)
      q_pos = c * w + jnp.arange(w, dtype=jnp.int32)[:, None]
      loc_pos = (c - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]
      loc_mask = (loc_pos >= 0) & (loc_pos <= q_pos) & (loc_pos >= (q_pos - w + 1))
      out_c, _ = _masked_sdpa_with_lse(
          q_c, k_pair, v_pair, loc_mask[None, None, None, :, :], scale
      )
      return None, out_c.astype(q.dtype)

    _chunk_fn = (
        jax.checkpoint(_chunk_body, prevent_cse=False)
        if cfg.remat_coda_attn_chunks
        else _chunk_body
    )
    _, out_chunks = jax.lax.scan(
        _chunk_fn,
        None,
        (jnp.arange(m_chunks, dtype=jnp.int32), q_chunks, k_prev, k_chunks, v_prev, v_chunks),
    )
    # [M, B, H_kv, g, W, d_h] -> [B, H_q, T, d_h]
    return out_chunks.transpose(1, 2, 3, 0, 4, 5).reshape(bsz, n_heads, seq_len, head_dim)

  q_g = q.reshape(bsz, n_kv, g, seq_len, head_dim)
  t_idx = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
  s_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
  loc_mask = (s_idx <= t_idx) & (s_idx >= (t_idx - w + 1))
  out, _ = _masked_sdpa_with_lse(q_g, k_loc, v_loc, loc_mask[None, None, None, :, :], scale)
  return out.reshape(bsz, n_heads, seq_len, head_dim).astype(q.dtype)


def decode_step_tpa_joint_attention(
    q: jax.Array,
    k_loc_ring: jax.Array,
    v_loc_ring: jax.Array,
    loc_ring_pos: jax.Array,
    a_k_cache_l: jax.Array,
    b_k_cache: jax.Array,
    a_v_cache_l: jax.Array,
    b_v_cache: jax.Array,
    cur_pos: jax.Array,
    cfg: YAMConfig,
) -> jax.Array:
  """Single-token autoregressive FlashTPA factor-space + SWA-W joint-softmax attention.

  Never materializes `[max_len, L, H_kv, d_h]` — reads directly from compact TPA factors.

  Args:
    q: `[B, H_q, 1, d_h]`
    k_loc_ring, v_loc_ring: `[B, H_kv, W, d_h]` (includes current token `cur_pos`)
    loc_ring_pos: `[W]` integer global position stored in each ring slot (`-1` if empty)
    a_k_cache_l: `[B, max_len, R_K, H_kv]` layer `l`'s slice of cached A_K
    b_k_cache: `[B, max_len, R_K, d_h]` shared cached B_K
    a_v_cache_l: `[B, max_len, R_V, H_kv]` layer `l`'s slice of cached A_V
    b_v_cache: `[B, max_len, R_V, d_h]` shared cached B_V
    cur_pos: Scalar int32 current token position `t`.
    cfg: Model config.

  Returns:
    Attention output `[B, H_q, 1, d_h]` in `q.dtype`.
  """
  bsz, n_heads, _, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  w = cfg.chunk_size
  scale = head_dim ** -0.5

  q_g = q.reshape(bsz, n_kv, g, head_dim)  # [B, H_kv, g, d_h]

  # 1. Local SWA-W logits against ring buffer
  loc_mask = (loc_ring_pos >= 0) & (loc_ring_pos <= cur_pos) & (loc_ring_pos >= cur_pos - w + 1)
  logits_loc = (
      jnp.einsum("bhgd,bhwd->bhgw", q_g, k_loc_ring, preferred_element_type=jnp.float32) * scale
  )
  logits_loc = jnp.where(loc_mask[None, None, None, :], logits_loc, _NEG_INF)

  # 2. Global FlashTPA factor-space logits (no K materialization!)
  # First contract over d_h with shared B_K: [B, H_kv, g, max_len, R_K]
  dots = (
      jnp.einsum("bhgd,bsrd->bhgsr", q_g, b_k_cache, preferred_element_type=jnp.float32) * scale
  )
  # Then contract over R_K with layer-specific A_K: [B, H_kv, g, max_len]
  logits_glob = jnp.einsum("bhgsr,bsrh->bhgs", dots, a_k_cache_l.astype(jnp.float32))

  max_len = b_k_cache.shape[1]
  glob_pos = jnp.arange(max_len, dtype=jnp.int32)
  glob_mask = glob_pos <= (cur_pos - w)
  logits_glob = jnp.where(glob_mask[None, None, None, :], logits_glob, _NEG_INF)

  # 3. Exact joint softmax over [Global (max_len) || Local (W)]
  logits_all = jnp.concatenate([logits_glob, logits_loc], axis=-1)
  probs_all = jax.nn.softmax(logits_all, axis=-1)
  probs_glob = jnp.where(glob_mask[None, None, None, :], probs_all[..., :max_len], 0.0)
  probs_loc = jnp.where(loc_mask[None, None, None, :], probs_all[..., max_len:], 0.0)

  # 4. Aggregate local values + factor-space FlashTPA global values (no V materialization!)
  out_loc = jnp.einsum("bhgw,bhwd->bhgd", probs_loc, v_loc_ring.astype(jnp.float32))
  w_a = jnp.einsum("bhgs,bsrh->bhgsr", probs_glob, a_v_cache_l.astype(jnp.float32))
  out_glob = jnp.einsum("bhgsr,bsrd->bhgd", w_a, b_v_cache.astype(jnp.float32))

  out = (out_loc + out_glob).reshape(bsz, n_heads, 1, head_dim).astype(q.dtype)
  return out


class YAMAttention(nn.Module):
  """Per-layer GQA attention with local SWA-128 KV conv, QK-Norm, Partial RoPE, and output gate."""

  cfg: YAMConfig

  def setup(self) -> None:
    d_model = self.cfg.d_model
    n_heads = self.cfg.n_heads
    n_kv = self.cfg.n_kv_heads
    head_dim = self.cfg.head_dim
    dtype = self.cfg.dtype

    self.w_q = nn.Dense(n_heads * head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_k_loc = nn.Dense(n_kv * head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_v_loc = nn.Dense(n_kv * head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)

    gate_dim = n_heads if self.cfg.attn_gate_mode == "head" else n_heads * head_dim
    self.w_gate = nn.Dense(gate_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)

    self.q_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    self.k_loc_norm = RMSNorm(eps=self.cfg.rms_norm_eps)

    self.conv_k_loc = self.param(
        "conv_k_loc",
        identity_conv_init,
        (self.cfg.kv_conv_kernel, n_kv, head_dim),
        jnp.float32,
    )
    self.conv_v_loc = self.param(
        "conv_v_loc",
        identity_conv_init,
        (self.cfg.kv_conv_kernel, n_kv, head_dim),
        jnp.float32,
    )

  def _project_qkv_and_gate(
      self,
      x: jax.Array,
      positions: jax.Array,
      prev_conv_k: jax.Array | None = None,
      prev_conv_v: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute Q, local K/V (with 4-tap conv -> QK-Norm -> Partial RoPE), gate, and conv states."""
    bsz, seq_len, _ = x.shape
    n_heads = self.cfg.n_heads
    n_kv = self.cfg.n_kv_heads
    head_dim = self.cfg.head_dim

    q = self.w_q(x).reshape(bsz, seq_len, n_heads, head_dim)
    k_loc = self.w_k_loc(x).reshape(bsz, seq_len, n_kv, head_dim)
    v_loc = self.w_v_loc(x).reshape(bsz, seq_len, n_kv, head_dim)
    gate_logits = self.w_gate(x)  # [B, T, H_q] or [B, T, H_q * d_h]

    # Inkling 4-tap causal KV conv BEFORE QK-Norm and Partial RoPE!
    k_loc, next_conv_k = causal_conv1d_short(k_loc, self.conv_k_loc, prev_conv_k)
    v_loc, next_conv_v = causal_conv1d_short(v_loc, self.conv_v_loc, prev_conv_v)

    # QK-Norm BEFORE Partial RoPE!
    q = self.q_norm(q)
    k_loc = self.k_loc_norm(k_loc)

    # Partial RoPE 0.25 (time axis is axis 1)
    q = apply_partial_rope(
        q, positions=positions, rope_fraction=self.cfg.rope_fraction, theta=self.cfg.rope_theta
    )
    k_loc = apply_partial_rope(
        k_loc,
        positions=positions,
        rope_fraction=self.cfg.rope_fraction,
        theta=self.cfg.rope_theta,
    )

    # Transpose to head-first: [B, H, T, d_h]
    q = jnp.transpose(q, (0, 2, 1, 3))
    k_loc = jnp.transpose(k_loc, (0, 2, 1, 3))
    v_loc = jnp.transpose(v_loc, (0, 2, 1, 3))
    return q, k_loc, v_loc, gate_logits, next_conv_k, next_conv_v

  def _apply_gate_and_out_proj(self, attn_out: jax.Array, gate_logits: jax.Array) -> jax.Array:
    """Apply sigmoid attention output gate and W_O projection."""
    # attn_out: [B, H_q, T, d_h] -> [B, T, H_q, d_h]
    bsz, n_heads, seq_len, head_dim = attn_out.shape
    y = jnp.transpose(attn_out, (0, 2, 1, 3))
    gate = jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(y.dtype)
    if self.cfg.attn_gate_mode == "head":
      y = y * gate[:, :, :, None]
      y = y.reshape(bsz, seq_len, n_heads * head_dim)
    else:
      y = y.reshape(bsz, seq_len, n_heads * head_dim) * gate
    return self.w_o(y)

  def forward_chunk(
      self,
      x: jax.Array,
      positions: jax.Array,
      chunk_idx: jax.Array,
      k_loc_prev: jax.Array,
      v_loc_prev: jax.Array,
      prev_conv_k: jax.Array,
      prev_conv_v: jax.Array,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Chunk-W forward inside the recurrent trunk."""
    q, k_loc_curr, v_loc_curr, gate_logits, next_conv_k, next_conv_v = (
        self._project_qkv_and_gate(x, positions, prev_conv_k, prev_conv_v)
    )
    attn_out = chunk_joint_attention(
        q,
        k_loc_prev,
        v_loc_prev,
        k_loc_curr,
        v_loc_curr,
        k_glob_buf,
        v_glob_buf,
        chunk_idx,
        self.cfg,
    )
    out = self._apply_gate_and_out_proj(attn_out, gate_logits)
    return out, k_loc_curr, v_loc_curr, next_conv_k, next_conv_v

  def forward_full_seq_with_kv(
      self,
      x: jax.Array,
      positions: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full-sequence parallel `[B, T]` forward also returning post-RoPE `(k_loc, v_loc)`."""
    q, k_loc, v_loc, gate_logits, _, _ = self._project_qkv_and_gate(x, positions)
    attn_out = full_seq_joint_attention(q, k_loc, v_loc, k_glob, v_glob, self.cfg)
    return self._apply_gate_and_out_proj(attn_out, gate_logits), k_loc, v_loc

  def forward_full_seq(
      self,
      x: jax.Array,
      positions: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
  ) -> jax.Array:
    """Full-sequence parallel `[B, T]` forward for the coda block."""
    out, _, _ = self.forward_full_seq_with_kv(x, positions, k_glob, v_glob)
    return out

  def forward_full_seq_swa_only(
      self,
      x: jax.Array,
      positions: jax.Array,
  ) -> jax.Array:
    """Full-sequence parallel `[B, T]` causal SWA-W forward (optional non-KVShare MTP fallback)."""
    q, k_loc, v_loc, gate_logits, _, _ = self._project_qkv_and_gate(x, positions)
    attn_out = full_seq_swa_attention(q, k_loc, v_loc, self.cfg)
    return self._apply_gate_and_out_proj(attn_out, gate_logits)

  def forward_decode_step(
      self,
      x: jax.Array,
      cur_pos: jax.Array,
      k_loc_ring: jax.Array,
      v_loc_ring: jax.Array,
      loc_ring_pos: jax.Array,
      prev_conv_k: jax.Array,
      prev_conv_v: jax.Array,
      a_k_cache_l: jax.Array,
      b_k_cache: jax.Array,
      a_v_cache_l: jax.Array,
      b_v_cache: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-token autoregressive decode step using FlashTPA factor-space attention."""
    positions = cur_pos[None]  # [1]
    q, k_loc_t, v_loc_t, gate_logits, next_conv_k, next_conv_v = self._project_qkv_and_gate(
        x, positions, prev_conv_k, prev_conv_v
    )
    slot = cur_pos % self.cfg.chunk_size
    k_loc_ring = k_loc_ring.at[:, :, slot, :].set(k_loc_t[:, :, 0, :])
    v_loc_ring = v_loc_ring.at[:, :, slot, :].set(v_loc_t[:, :, 0, :])
    loc_ring_pos = loc_ring_pos.at[slot].set(cur_pos)

    attn_out = decode_step_tpa_joint_attention(
        q,
        k_loc_ring,
        v_loc_ring,
        loc_ring_pos,
        a_k_cache_l,
        b_k_cache,
        a_v_cache_l,
        b_v_cache,
        cur_pos,
        self.cfg,
    )
    out = self._apply_gate_and_out_proj(attn_out, gate_logits)
    return out, k_loc_ring, v_loc_ring, loc_ring_pos, next_conv_k, next_conv_v

  def __call__(self, *args, **kwargs):
    return self.forward_chunk(*args, **kwargs)


class KVShareQueryAttention(nn.Module):
  """Query-only Joint-Softmax GQA reusing Layer L-1's local SWA-W + global TPA KV (GLM-5.2 KVShare).

  Drops `W_K`, `W_V`, `conv_k`, `conv_v`, and `k_loc_norm` completely — projecting only
  `W_Q` (+ QK-Norm + Partial RoPE), per-head sigmoid `W_gate`, and `W_O`. Grants MTP-1 full
  `[0, t]` local + global context (compatible with both `online_einsum` and TPU Pallas `splash`)
  at zero extra KV-cache cost during decoding.
  """

  cfg: YAMConfig

  def setup(self) -> None:
    d_model = self.cfg.d_model
    n_heads = self.cfg.n_heads
    head_dim = self.cfg.head_dim
    dtype = self.cfg.dtype

    self.w_q = nn.Dense(n_heads * head_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.w_o = nn.Dense(d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    gate_dim = n_heads if self.cfg.attn_gate_mode == "head" else n_heads * head_dim
    self.w_gate = nn.Dense(gate_dim, use_bias=False, dtype=dtype, param_dtype=jnp.float32)
    self.q_norm = RMSNorm(eps=self.cfg.rms_norm_eps)

  def _project_q_and_gate(
      self, x: jax.Array, q_positions: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    bsz, seq_len, _ = x.shape
    q = self.w_q(x).reshape(bsz, seq_len, self.cfg.n_heads, self.cfg.head_dim)
    gate_logits = self.w_gate(x)
    q = self.q_norm(q)
    q = apply_partial_rope(
        q,
        positions=q_positions,
        rope_fraction=self.cfg.rope_fraction,
        theta=self.cfg.rope_theta,
    )
    q = jnp.transpose(q, (0, 2, 1, 3))
    return q, gate_logits

  def _apply_gate_and_out_proj(self, attn_out: jax.Array, gate_logits: jax.Array) -> jax.Array:
    bsz, n_heads, seq_len, head_dim = attn_out.shape
    y = jnp.transpose(attn_out, (0, 2, 1, 3))
    gate = jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(y.dtype)
    if self.cfg.attn_gate_mode == "head":
      y = y * gate[:, :, :, None]
      y = y.reshape(bsz, seq_len, n_heads * head_dim)
    else:
      y = y.reshape(bsz, seq_len, n_heads * head_dim) * gate
    return self.w_o(y)

  def forward_full_seq(
      self,
      x: jax.Array,
      q_positions: jax.Array,
      k_loc: jax.Array,
      v_loc: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
  ) -> jax.Array:
    """Full-sequence parallel `[B, T]` joint-softmax attention over Layer L-1's shared KV."""
    q, gate_logits = self._project_q_and_gate(x, q_positions)
    attn_out = full_seq_joint_attention(q, k_loc, v_loc, k_glob, v_glob, self.cfg)
    return self._apply_gate_and_out_proj(attn_out, gate_logits)

  def forward_decode_step(
      self,
      x: jax.Array,
      q_pos: jax.Array,
      cur_pos: jax.Array,
      k_loc_ring: jax.Array,
      v_loc_ring: jax.Array,
      loc_ring_pos: jax.Array,
      a_k_cache_l: jax.Array,
      b_k_cache: jax.Array,
      a_v_cache_l: jax.Array,
      b_v_cache: jax.Array,
  ) -> jax.Array:
    """Single-token KVShare decode reusing Layer L-1's SWA ring + FlashTPA factors (0 extra KV)."""
    q, gate_logits = self._project_q_and_gate(x, q_pos[None])
    attn_out = decode_step_tpa_joint_attention(
        q,
        k_loc_ring,
        v_loc_ring,
        loc_ring_pos,
        a_k_cache_l,
        b_k_cache,
        a_v_cache_l,
        b_v_cache,
        cur_pos,
        self.cfg,
    )
    return self._apply_gate_and_out_proj(attn_out, gate_logits)

  def __call__(self, *args, **kwargs):
    return self.forward_full_seq(*args, **kwargs)
