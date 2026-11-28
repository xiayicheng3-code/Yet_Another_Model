"""Unit tests for Tensorized Engram (TN-gram)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.tn_gram import TNGramGate, TNGramMemory


def test_tn_gram_bf16_no_underflow_and_zero_init_identity():
  """5-way Hadamard product must not underflow in bfloat16, and M_V=0 gives exact 0 delta."""
  cfg = YAMConfig.tiny_for_test(dtype_str="bfloat16", tn_gram_max_order=5, tn_gram_rank=64)
  mem = TNGramMemory(cfg)
  gate = TNGramGate(cfg)

  tokens = jax.random.randint(jax.random.PRNGKey(0), (2, 16), 0, cfg.vocab_size)
  mem_params = mem.init(jax.random.PRNGKey(1), tokens)["params"]
  k_all, v_all, _ = mem.apply({"params": mem_params}, tokens)

  assert k_all.dtype == jnp.bfloat16
  assert jnp.all(jnp.isfinite(k_all))
  assert float(jnp.std(k_all.astype(jnp.float32))) > 0.1  # No BF16 underflow!
  assert float(jnp.max(jnp.abs(v_all))) == 0.0  # Exact zero init on M_V

  h = jax.random.normal(jax.random.PRNGKey(2), (2, 16, cfg.d_model), dtype=jnp.bfloat16)
  gate_params = gate.init(jax.random.PRNGKey(3), h, k_all[0], v_all[0])["params"]
  delta, _ = gate.apply({"params": gate_params}, h, k_all[0], v_all[0])
  assert float(jnp.max(jnp.abs(delta))) == 0.0


def test_tn_gram_prescan_matches_step_by_step_and_causal():
  """Parallel [B, T] TN-gram precompute + gating matches token-by-token incremental stepping."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32", tn_gram_max_order=5, tn_gram_rank=32)
  mem = TNGramMemory(cfg)
  gate = TNGramGate(cfg)

  bsz, seq_len = 2, 16
  tokens = jax.random.randint(jax.random.PRNGKey(10), (bsz, seq_len), 0, cfg.vocab_size)
  mem_params = mem.init(jax.random.PRNGKey(11), tokens)["params"]
  # Replace zero-init M_V with random weights so gating & 4-tap conv are non-trivial.
  mem_params = dict(mem_params)
  mem_params["m_v"] = 0.05 * jax.random.normal(jax.random.PRNGKey(12), mem_params["m_v"].shape)

  h = jax.random.normal(jax.random.PRNGKey(13), (bsz, seq_len, cfg.d_model))
  k_full, v_full, _ = mem.apply({"params": mem_params}, tokens)
  gate_params = gate.init(jax.random.PRNGKey(14), h, k_full[0], v_full[0])["params"]
  gate_params = dict(gate_params)
  gate_params["conv_weight"] = jax.random.normal(
      jax.random.PRNGKey(15), gate_params["conv_weight"].shape
  )

  delta_full, _ = gate.apply({"params": gate_params}, h, k_full[0], v_full[0])

  # Step-by-step incremental execution
  hist = jnp.full((bsz, cfg.tn_gram_max_order - 1), cfg.vocab_size, dtype=jnp.int32)
  conv_state = jnp.zeros((bsz, cfg.tn_gram_conv_kernel - 1, cfg.d_model), dtype=jnp.float32)
  deltas = []
  for t in range(seq_len):
    kt, vt, hist = mem.apply(
        {"params": mem_params}, tokens[:, t : t + 1], prev_token_ids=hist
    )
    dt, conv_state = gate.apply(
        {"params": gate_params}, h[:, t : t + 1], kt[0], vt[0], prev_conv_state=conv_state
    )
    deltas.append(dt)
  delta_step = jnp.concatenate(deltas, axis=1)

  assert float(jnp.max(jnp.abs(delta_full - delta_step))) < 1e-5

  # Causality check: perturbing tokens[:, 8:] must not affect outputs at positions < 8.
  tokens_mod = tokens.at[:, 8:].set((tokens[:, 8:] + 17) % cfg.vocab_size)
  k_mod, v_mod, _ = mem.apply({"params": mem_params}, tokens_mod)
  delta_mod, _ = gate.apply({"params": gate_params}, h, k_mod[0], v_mod[0])
  assert float(jnp.max(jnp.abs(delta_full[:, :8] - delta_mod[:, :8]))) == 0.0
