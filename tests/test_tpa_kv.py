"""Unit tests for Unified Global TPA KV Writer."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.nn_ops import apply_partial_rope
from yam.tpa_kv import TPAGlobalKVWriter, expand_tpa_factors_to_gqa


def test_tpa_partial_rope_commutes_exactly():
  """RoPE on B_K before tensor product must match RoPE on materialized K_glob."""
  bsz, seq_len, r_k, n_layers, n_kv, head_dim = 2, 12, 4, 6, 2, 16
  a_k = jax.random.normal(jax.random.PRNGKey(0), (bsz, seq_len, r_k, n_layers, n_kv))
  b_k = jax.random.normal(jax.random.PRNGKey(1), (bsz, seq_len, r_k, head_dim))
  positions = jnp.arange(seq_len, dtype=jnp.int32)

  # Pre-rotated TPA
  b_k_rot = apply_partial_rope(b_k, positions=positions, rope_fraction=0.25)
  k_from_factor = jnp.einsum("btrlh,btrd->blhtd", a_k, b_k_rot)

  # Post-rotated materialized K
  k_raw = jnp.einsum("btrlh,btrd->btlhd", a_k, b_k)
  k_post_rot = apply_partial_rope(k_raw, positions=positions, rope_fraction=0.25)
  k_post_rot = jnp.transpose(k_post_rot, (0, 2, 3, 1, 4))

  assert float(jnp.max(jnp.abs(k_from_factor - k_post_rot))) < 1e-5


def test_tpa_kv_scale_matching_and_chunk_continuity():
  """Check unit-RMS key scaling at init and exact chunked 4-tap conv continuity."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32")
  writer = TPAGlobalKVWriter(cfg)

  bsz, seq_len = 2, 16
  block_states = jax.random.normal(
      jax.random.PRNGKey(20), (cfg.n_kv_sources, bsz, seq_len, cfg.d_model)
  )
  positions = jnp.arange(seq_len, dtype=jnp.int32)
  params = writer.init(jax.random.PRNGKey(21), block_states, positions)["params"]

  # 1. Check initial global key RMS is O(1) matching QK-Normed local keys
  (a_k, b_k, a_v, b_v), _ = writer.apply({"params": params}, block_states, positions)
  k_glob, v_glob = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
  k_rms = float(jnp.sqrt(jnp.mean(jnp.square(k_glob))))
  assert 0.5 < k_rms < 1.8
  assert jnp.all(jnp.isfinite(v_glob))

  # 2. Randomize 4-tap conv weights and verify two 8-token chunks match one 16-token pass
  params = dict(params)
  params["conv_bk"] = jax.random.normal(jax.random.PRNGKey(22), params["conv_bk"].shape)
  params["conv_bv"] = jax.random.normal(jax.random.PRNGKey(23), params["conv_bv"].shape)

  (ak_full, bk_full, av_full, bv_full), _ = writer.apply(
      {"params": params}, block_states, positions
  )
  k_full, v_full = expand_tpa_factors_to_gqa(ak_full, bk_full, av_full, bv_full)

  (ak_0, bk_0, av_0, bv_0), (cbk, cbv) = writer.apply(
      {"params": params}, block_states[:, :, :8], positions[:8]
  )
  (ak_1, bk_1, av_1, bv_1), _ = writer.apply(
      {"params": params},
      block_states[:, :, 8:],
      positions[8:],
      prev_conv_bk=cbk,
      prev_conv_bv=cbv,
  )
  k_c0, v_c0 = expand_tpa_factors_to_gqa(ak_0, bk_0, av_0, bv_0)
  k_c1, v_c1 = expand_tpa_factors_to_gqa(ak_1, bk_1, av_1, bv_1)
  k_chunked = jnp.concatenate([k_c0, k_c1], axis=3)
  v_chunked = jnp.concatenate([v_c0, v_c1], axis=3)

  assert float(jnp.max(jnp.abs(k_full - k_chunked))) < 1e-5
  assert float(jnp.max(jnp.abs(v_full - v_chunked))) < 1e-5
