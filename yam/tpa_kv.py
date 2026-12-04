"""Unified Global Tensor Product Attention (TPA) KV Writer with AttnRes Composition.

After blocks 0..N-2 finish computing for a token/chunk, this module composes each
rank factor (A_K, B_K, A_V, B_V) using a distinct learned AttnRes mixture over the
completed Block AttnRes states `[b_0 (emb), b_1 (block 0), ..., b_{N-1} (block N-2)]`
(cf. TPA, arXiv:2501.06425; Kimi AttnRes, arXiv:2603.15031; WhiteMatter cross-layer KV
source mixing, arXiv:2608.18486 — here exact in one pass via the W=128 sliding cutoff).

Pipeline per factor:
  1. Per-rank AttnRes mix over `n_kv_sources` completed block states (pseudo-queries
     initialized with gentle `noise_std / sqrt(d_model)` to break symmetry without
     hand-crafted depth bias).
  2. Pre-projection RMSNorm (dampens recurrent multi-hop norms).
  3. Linear factor projection -> A_K/A_V `[B, T, R, L, H_kv]`, B_K/B_V `[B, T, R, d_h]`.
  4. Inkling 4-tap causal depthwise conv on B_K, B_V (BEFORE QK-Norm & RoPE!).
  5. Factor-level Key Normalization:
     - RMSNorm along `head_dim` on B_K (before Partial RoPE 0.25)
     - Partial RoPE 0.25 on B_K (commutes exactly with TPA outer product!)
     - L2-normalize A_K across rank R_K per (layer, kv_head) * learned head gain
       so reconstructed global K has unit RMS matching QK-Normed local SWA keys,
       while preserving exact FlashTPA factor-space decoding!
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.nn_ops import (
    apply_partial_rope,
    causal_conv1d_short,
    identity_conv_init,
    rms_norm_with_scale,
)


def _batched_attn_res_mix(
    sources_v: jax.Array,
    sources_k_f32: jax.Array,
    pseudo_queries: jax.Array,
) -> jax.Array:
  """Compute R distinct AttnRes depth mixtures in one batched op.

  Args:
    sources_v: `[N_src, B, T, d_model]` raw block states.
    sources_k_f32: `[N_src, B, T, d_model]` parameter-free RMSNormed keys in FP32.
    pseudo_queries: `[R, d_model]` learned per-rank pseudo-queries.

  Returns:
    Mixed states `[B, T, R, d_model]` in `sources_v.dtype`.
  """
  logits = jnp.einsum("rd,nbtd->rnbt", pseudo_queries.astype(jnp.float32), sources_k_f32)
  weights = jax.nn.softmax(logits, axis=1)  # softmax over N_src
  mixed = jnp.einsum("rnbt,nbtd->btrd", weights, sources_v.astype(jnp.float32))
  return mixed.astype(sources_v.dtype)


def expand_tpa_factors_to_gqa(
    a_k: jax.Array,
    b_k: jax.Array,
    a_v: jax.Array,
    b_v: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Materialize compact TPA factors into per-layer GQA tensors for training.

  Args:
    a_k: `[B, T, R_K, L, H_kv]` (already L2-normalized along R_K & scaled by gain)
    b_k: `[B, T, R_K, d_h]` (already RMSNormed & Partial-RoPE rotated)
    a_v: `[B, T, R_V, L, H_kv]` (already scaled by 1/sqrt(R_V))
    b_v: `[B, T, R_V, d_h]`

  Returns:
    `(k_glob, v_glob)` each of shape `[B, L, H_kv, T, d_h]`.
  """
  k_glob = jnp.einsum("btrlh,btrd->blhtd", a_k, b_k)
  v_glob = jnp.einsum("btrlh,btrd->blhtd", a_v, b_v)
  return k_glob, v_glob


class TPAGlobalKVWriter(nn.Module):
  """Unified per-token Tensor Product KV writer fed by Block AttnRes states."""

  cfg: YAMConfig

  @nn.compact
  def __call__(
      self,
      block_states: jax.Array,
      positions: jax.Array,
      prev_conv_bk: jax.Array | None = None,
      prev_conv_bv: jax.Array | None = None,
  ) -> tuple[
      tuple[jax.Array, jax.Array, jax.Array, jax.Array],
      tuple[jax.Array, jax.Array],
  ]:
    """Produce compact TPA factors `(a_k, b_k, a_v, b_v)` and updated conv states.

    Args:
      block_states: `[N_src, B, T, d_model]` completed AttnRes states (emb + blocks 0..N-2).
      positions: `[T]` or `[B, T]` global integer positions for Partial RoPE.
      prev_conv_bk: Optional `[B, conv_k-1, R_K, d_h]` conv history for B_K.
      prev_conv_bv: Optional `[B, conv_k-1, R_V, d_h]` conv history for B_V.

    Returns:
      `((a_k, b_k, a_v, b_v), (next_conv_bk, next_conv_bv))` where:
        - `a_k`: `[B, T, R_K, L, H_kv]` (L2-normalized across R_K * per-head gain)
        - `b_k`: `[B, T, R_K, d_h]` (conv -> RMSNorm -> Partial RoPE 0.25)
        - `a_v`: `[B, T, R_V, L, H_kv]` (scaled by `1/sqrt(R_V)`)
        - `b_v`: `[B, T, R_V, d_h]` (post-conv)
    """
    d_model = self.cfg.d_model
    r_k = self.cfg.tpa_rank_k
    r_v = self.cfg.tpa_rank_v
    # Only Attention layers consume global TPA KV (Mamba-3 layers have fixed O(1) SSM state).
    n_layers = self.cfg.n_attn_layers
    n_kv_heads = self.cfg.n_kv_heads
    h_glob = n_layers * n_kv_heads
    head_dim = self.cfg.head_dim
    dtype = self.cfg.dtype
    eps = self.cfg.rms_norm_eps

    # Gentle symmetry-breaking noise scaled by 1/sqrt(d_model) so initial AttnRes
    # logit std is ~attnres_kv_noise_std regardless of model width.
    q_init = nn.initializers.normal(stddev=self.cfg.attnres_kv_noise_std / (d_model**0.5))
    w_ak = self.param("w_ak", q_init, (r_k, d_model), jnp.float32)
    w_bk = self.param("w_bk", q_init, (r_k, d_model), jnp.float32)
    w_av = self.param("w_av", q_init, (r_v, d_model), jnp.float32)
    w_bv = self.param("w_bv", q_init, (r_v, d_model), jnp.float32)

    # Pre-KV RMSNorm scales (stabilizes recurrent multi-hop path)
    norm_ak = self.param("norm_ak", nn.initializers.ones, (r_k, d_model), jnp.float32)
    norm_bk = self.param("norm_bk", nn.initializers.ones, (r_k, d_model), jnp.float32)
    norm_av = self.param("norm_av", nn.initializers.ones, (r_v, d_model), jnp.float32)
    norm_bv = self.param("norm_bv", nn.initializers.ones, (r_v, d_model), jnp.float32)

    # Per-rank factor projections (2D per rank -> Muon-eligible!)
    proj_init = nn.initializers.lecun_normal(in_axis=1, out_axis=2)
    proj_ak = self.param("proj_ak", proj_init, (r_k, d_model, h_glob), jnp.float32)
    proj_bk = self.param("proj_bk", proj_init, (r_k, d_model, head_dim), jnp.float32)
    proj_av = self.param("proj_av", proj_init, (r_v, d_model, h_glob), jnp.float32)
    proj_bv = self.param("proj_bv", proj_init, (r_v, d_model, head_dim), jnp.float32)

    # Inkling 4-tap causal depthwise conv on B_K and B_V (before QK-Norm & RoPE)
    conv_bk_w = self.param(
        "conv_bk",
        identity_conv_init,
        (self.cfg.kv_conv_kernel, r_k, head_dim),
        jnp.float32,
    )
    conv_bv_w = self.param(
        "conv_bv",
        identity_conv_init,
        (self.cfg.kv_conv_kernel, r_v, head_dim),
        jnp.float32,
    )

    # Factor-level Key Normalization parameters (matches local QK-Norm scale)
    bk_norm_scale = self.param("bk_norm_scale", nn.initializers.ones, (r_k, head_dim), jnp.float32)
    ak_head_gain = self.param(
        "ak_head_gain", nn.initializers.ones, (n_layers, n_kv_heads), jnp.float32
    )

    # 1. Shared parameter-free RMSNorm keys for AttnRes over depth blocks
    src_f32 = block_states.astype(jnp.float32)
    src_k_f32 = src_f32 * jax.lax.rsqrt(
        jnp.mean(jnp.square(src_f32), axis=-1, keepdims=True) + eps
    )

    # 2. Varying AttnRes mixtures per rank for each TPA factor
    h_ak = _batched_attn_res_mix(block_states, src_k_f32, w_ak)  # [B, T, R_K, d]
    h_bk = _batched_attn_res_mix(block_states, src_k_f32, w_bk)
    h_av = _batched_attn_res_mix(block_states, src_k_f32, w_av)  # [B, T, R_V, d]
    h_bv = _batched_attn_res_mix(block_states, src_k_f32, w_bv)

    # 3. Pre-projection RMSNorm + factor linear projections
    h_ak = rms_norm_with_scale(h_ak, norm_ak[None, None, :, :], eps=eps)
    h_bk = rms_norm_with_scale(h_bk, norm_bk[None, None, :, :], eps=eps)
    h_av = rms_norm_with_scale(h_av, norm_av[None, None, :, :], eps=eps)
    h_bv = rms_norm_with_scale(h_bv, norm_bv[None, None, :, :], eps=eps)

    bsz, seq_len = block_states.shape[1], block_states.shape[2]
    a_k = jnp.einsum("btrd,rdg->btrg", h_ak, proj_ak.astype(dtype))
    a_k = a_k.reshape(bsz, seq_len, r_k, n_layers, n_kv_heads)
    b_k = jnp.einsum("btrd,rdk->btrk", h_bk, proj_bk.astype(dtype))

    a_v = jnp.einsum("btrd,rdg->btrg", h_av, proj_av.astype(dtype))
    a_v = a_v.reshape(bsz, seq_len, r_v, n_layers, n_kv_heads)
    b_v = jnp.einsum("btrd,rdk->btrk", h_bv, proj_bv.astype(dtype))

    # 4. Inkling 4-tap causal conv on B_K and B_V (BEFORE QK-Norm & Partial RoPE)
    b_k, next_conv_bk = causal_conv1d_short(b_k, conv_bk_w, prev_conv_bk)
    b_v, next_conv_bv = causal_conv1d_short(b_v, conv_bv_w, prev_conv_bv)

    # 5. Factor-level Key Normalization & Partial RoPE 0.25
    b_k = rms_norm_with_scale(b_k, bk_norm_scale[None, None, :, :], eps=eps)
    b_k = apply_partial_rope(
        b_k,
        positions=positions,
        rope_fraction=self.cfg.rope_fraction,
        theta=self.cfg.rope_theta,
    )

    # L2-normalize A_K across rank axis (axis=2) so sum_r a_k^2 == 1 -> RMS(K_glob) ~ 1
    a_k_f32 = a_k.astype(jnp.float32)
    a_k_inv_l2 = jax.lax.rsqrt(jnp.sum(jnp.square(a_k_f32), axis=2, keepdims=True) + eps)
    a_k = (a_k_f32 * a_k_inv_l2 * ak_head_gain[None, None, None, :, :]).astype(dtype)

    # Variance-preserving 1/sqrt(R_V) scaling folded into A_V
    a_v = (a_v.astype(jnp.float32) / (float(r_v) ** 0.5)).astype(dtype)

    return (a_k, b_k, a_v, b_v), (next_conv_bk, next_conv_bv)
