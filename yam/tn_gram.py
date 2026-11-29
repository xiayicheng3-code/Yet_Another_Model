"""Tensorized Engram (TN-gram, arXiv:2606.08347) in JAX/Flax.

Computes multi-order suffix n-gram memory (n = 2..N) via shared Canonical Polyadic
(CP) token-position factor tables A_1..A_N and order-absorption vectors w_1..w_{N-2},
avoiding hash collisions while sharing latents across nested n-grams.

Key TPU / numerics features:
  1. Unit-scale initialization of A_k and w_k + FP32 Hadamard products & RMSNorm
     prevent BF16 underflow on 5-way products.
  2. Token-only precomputation (`precompute`) runs ONCE in parallel over `[B, T]`
     before the chunk-128 recurrent scan, leaving only a cheap scalar gate + 4-tap
     depthwise conv inside the scan loop.
  3. Zero-initialized M_V ensures TN-gram starts as an exact identity residual.
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.nn_ops import causal_conv1d_short, identity_conv_init


def _order_absorb_init(key: jax.Array, shape: tuple[int, ...], dtype=jnp.float32) -> jax.Array:
  """Initialize order-absorption vectors near 1.0 with slight noise for diversity."""
  return jnp.ones(shape, dtype=dtype) + 0.05 * jax.random.normal(key, shape, dtype=dtype)


class TNGramMemory(nn.Module):
  """Shared CP-factorized n-gram tables and absorbed K/V projections.

  Run once in parallel over `[B, T]` before the recurrent chunk scan.
  """

  cfg: YAMConfig

  @nn.compact
  def __call__(
      self,
      input_ids: jax.Array,
      prev_token_ids: jax.Array | None = None,
      rank_axis_name: str | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute context-independent TN-gram Keys and Values for all injection layers.

    Args:
      input_ids: Integer token IDs `[B, T]` (or `[B_local, T]` when `rank_axis_name` is set).
      prev_token_ids: Optional `[B, N-1]` history of immediately preceding token IDs
        (for single-token autoregressive decoding). If None, padded with `pad_id = V`.
      rank_axis_name: Optional `shard_map` axis name (e.g. `"data"`). When set,
        `factors` is expected to stay FP32 and sharded along its rank axis
        `[N, V+1, R_local]` across `rank_axis_name`: each chip all-gathers only the
        tiny int32 token IDs, performs exact FP32 gather & backward scatter-add on its
        local rank shard (zero BF16 scatter-add precision loss and zero 386M-param
        replication), computes exact cross-shard RMSNorm, and `psum_scatter`s `K/V`
        back along the batch axis.

    Returns:
      Tuple `(k_all, v_all, next_token_ids)`:
        - `k_all`: `[n_inject, B, T, d_model]` in `cfg.dtype`
        - `v_all`: `[n_inject, B, T, d_model]` in `cfg.dtype`
        - `next_token_ids`: `[B, N-1]` trailing token IDs for incremental decoding
    """
    n_order = self.cfg.tn_gram_max_order
    rank = self.cfg.tn_gram_rank
    vocab_size = self.cfg.vocab_size
    pad_id = vocab_size  # Dedicated BOS/left-pad row at index V
    n_inject = len(self.cfg.tn_gram_layers)
    d_model = self.cfg.d_model
    dtype = self.cfg.dtype

    # Shared CP token-position factors A_1..A_N (oldest -> newest).
    # Unit-std init prevents 5-way Hadamard product underflow!
    if rank_axis_name is not None and not self.is_initializing():
      factors = self.variables["params"]["factors"]
    else:
      factors = self.param(
          "factors",
          nn.initializers.normal(stddev=1.0),
          (n_order, vocab_size + 1, rank),
          jnp.float32,
      )
    # Order-absorption vectors w_1..w_{N-2} for orders n = 2..N-1
    order_absorb = self.param(
        "order_absorb",
        _order_absorb_init,
        (max(n_order - 2, 0), rank),
        jnp.float32,
    )
    # Learnable per-order log-scales l_2..l_N (s_n = exp(l_n))
    log_scales = self.param(
        "log_scales",
        nn.initializers.zeros,
        (n_order - 1,),
        jnp.float32,
    )

    concat_dim = (n_order - 1) * rank
    m_k = self.param(
        "m_k",
        nn.initializers.lecun_normal(),
        (n_inject, concat_dim, d_model),
        jnp.float32,
    )
    # Zero-init M_V so TN-gram starts as an exact identity perturbation.
    m_v = self.param(
        "m_v",
        nn.initializers.zeros,
        (n_inject, concat_dim, d_model),
        jnp.float32,
    )

    bsz, seq_len = input_ids.shape
    pad_len = n_order - 1
    if prev_token_ids is None:
      prev_token_ids = jnp.full((bsz, pad_len), pad_id, dtype=input_ids.dtype)
    padded_local = jnp.concatenate([prev_token_ids, input_ids], axis=1)
    next_token_ids = padded_local[:, -pad_len:]

    eps = self.cfg.rms_norm_eps

    if rank_axis_name is not None:
      # Rank-sharded FP32 mode inside shard_map:
      # `factors` stays FP32 sharded on axis 2 -> [N, V+1, R_local] (zero replication!).
      rank_local = factors.shape[-1]
      shard_idx = jax.lax.axis_index(rank_axis_name)
      rank_start = shard_idx * rank_local

      # All-gather ONLY the tiny int32 token IDs (~0.5 MB at B=64, T=2048).
      ids_all = jax.lax.all_gather(input_ids, rank_axis_name, axis=0, tiled=True)
      pad_all = jnp.full((ids_all.shape[0], pad_len), pad_id, dtype=input_ids.dtype)
      padded = jnp.concatenate([pad_all, ids_all], axis=1)  # [B_global, T + N - 1]

      f_list = [
          factors[k, padded[:, k : k + seq_len]].astype(jnp.float32)
          for k in range(n_order)
      ]

      order_absorb_local = (
          jax.lax.dynamic_slice_in_dim(order_absorb, rank_start, rank_local, axis=1)
          if n_order > 2
          else order_absorb
      )
      pref = [jnp.ones((1, 1, rank_local), dtype=jnp.float32)]
      for m in range(n_order - 2):
        pref.append(pref[-1] * order_absorb_local[m][None, None, :].astype(jnp.float32))

      suf = f_list[n_order - 1]
      e_orders = []
      for n in range(2, n_order + 1):
        suf = f_list[n_order - n] * suf  # [B_global, T, R_local] in FP32
        b_n = pref[n_order - n] * suf
        local_sq_sum = jnp.sum(jnp.square(b_n), axis=-1, keepdims=True)
        mean_sq = jax.lax.psum(local_sq_sum, rank_axis_name) / float(rank)
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        scale_n = jnp.exp(log_scales[n - 2].astype(jnp.float32))
        e_orders.append((scale_n * b_n * inv_rms).astype(dtype))

      e_stack = jnp.stack(e_orders, axis=2)  # [B_global, T, N-1, R_local]
      m_k_4d = m_k.reshape(n_inject, n_order - 1, rank, d_model)
      m_v_4d = m_v.reshape(n_inject, n_order - 1, rank, d_model)
      m_k_local = jax.lax.dynamic_slice_in_dim(m_k_4d, rank_start, rank_local, axis=2)
      m_v_local = jax.lax.dynamic_slice_in_dim(m_v_4d, rank_start, rank_local, axis=2)

      k_partial = jnp.einsum(
          "btor,nord->nbtd", e_stack, m_k_local.astype(dtype), preferred_element_type=jnp.float32
      )
      k_all = jax.lax.psum_scatter(
          k_partial, rank_axis_name, scatter_dimension=1, tiled=True
      ).astype(dtype)

      v_partial = jnp.einsum(
          "btor,nord->nbtd", e_stack, m_v_local.astype(dtype), preferred_element_type=jnp.float32
      )
      v_all = jax.lax.psum_scatter(
          v_partial, rank_axis_name, scatter_dimension=1, tiled=True
      ).astype(dtype)
      return k_all, v_all, next_token_ids

    # Standard single-device / replicated path.
    # Gather token-position factors in FP32 to prevent multi-way product underflow.
    # f_list[k] corresponds to A_{k+1}[x_{t - (N-1-k)}], from oldest (k=0) to newest (k=N-1).
    f_list = []
    for k in range(n_order):
      tok_k = padded_local[:, k : k + seq_len]  # [B, T]
      f_list.append(factors[k, tok_k].astype(jnp.float32))  # [B, T, R]

    # Prefix products of order-absorption vectors:
    # pref[m] = w_0 * ... * w_{m-1} (with pref[0] = 1).
    pref = [jnp.ones((1, 1, rank), dtype=jnp.float32)]
    for m in range(n_order - 2):
      pref.append(pref[-1] * order_absorb[m][None, None, :].astype(jnp.float32))

    # Suffix products of token factors:
    # suf_n = f_{N-n} * ... * f_{N-1} for n = 2..N.
    suf = f_list[n_order - 1]  # newest token f_{N-1}
    e_orders = []
    for n in range(2, n_order + 1):
      suf = f_list[n_order - n] * suf  # [B, T, R] in FP32
      b_n = pref[n_order - n] * suf  # Eq. (9) in arXiv:2606.08347
      inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(b_n), axis=-1, keepdims=True) + eps)
      scale_n = jnp.exp(log_scales[n - 2].astype(jnp.float32))
      e_n = (scale_n * b_n * inv_rms).astype(dtype)  # Eq. (10)
      e_orders.append(e_n)

    e_concat = jnp.concatenate(e_orders, axis=-1)  # [B, T, (N-1)*R]

    # Absorbed Key/Value projections across all injection layers (Eq. 12).
    k_all = jnp.einsum(
        "btc,ncd->nbtd", e_concat, m_k.astype(dtype), preferred_element_type=jnp.float32
    ).astype(dtype)
    v_all = jnp.einsum(
        "btc,ncd->nbtd", e_concat, m_v.astype(dtype), preferred_element_type=jnp.float32
    ).astype(dtype)
    return k_all, v_all, next_token_ids


class TNGramGate(nn.Module):
  """Per-layer context-aware gating + 4-tap depthwise causal conv for TN-gram."""

  cfg: YAMConfig

  @nn.compact
  def __call__(
      self,
      h: jax.Array,
      k_tn: jax.Array,
      v_tn: jax.Array,
      prev_conv_state: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    """Filter precomputed TN-gram values using the layer's current hidden state.

    Args:
      h: Current hidden state `[B, T, d_model]`.
      k_tn: Precomputed TN-gram keys `[B, T, d_model]`.
      v_tn: Precomputed TN-gram values `[B, T, d_model]`.
      prev_conv_state: Optional `[B, K-1, d_model]` conv history from previous chunk.

    Returns:
      Tuple `(delta, next_conv_state)` where `delta` has shape `[B, T, d_model]`.
    """
    d_model = self.cfg.d_model
    eps = self.cfg.rms_norm_eps
    conv_w = self.param(
        "conv_weight",
        identity_conv_init,
        (self.cfg.tn_gram_conv_kernel, d_model),
        jnp.float32,
    )

    h_f32 = h.astype(jnp.float32)
    k_f32 = k_tn.astype(jnp.float32)
    h_norm = h_f32 * jax.lax.rsqrt(jnp.mean(jnp.square(h_f32), axis=-1, keepdims=True) + eps)
    k_norm = k_f32 * jax.lax.rsqrt(jnp.mean(jnp.square(k_f32), axis=-1, keepdims=True) + eps)

    # Eq. (5) scalar context gate in FP32
    gate_logit = jnp.sum(h_norm * k_norm, axis=-1, keepdims=True) / jnp.sqrt(float(d_model))
    alpha = jax.nn.sigmoid(gate_logit)
    gated = (alpha * v_tn.astype(jnp.float32)).astype(h.dtype)

    conv_out, next_conv_state = causal_conv1d_short(gated, conv_w, prev_conv_state)
    delta = gated + jax.nn.silu(conv_out)
    return delta, next_conv_state
