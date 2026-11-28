"""End-to-end verification tests for YAMModel:

  1. Exact causality (future tokens never leak through SWA, global KV, convs, TN-gram, or coda).
  2. Exact chunk-128 training forward == single-token FlashTPA autoregressive decode.
  3. Exact custom VJP gradients == naive unrolled autodiff gradients on EVERY leaf
     (for both gamma=1.0 full BPTT and gamma=0.85 hop damping).
  4. Splash Attention (interpret mode) == online_einsum forward AND backward gradients.
  5. Parameter count audit for the 408M backbone + 399M TN-gram production config.
  6. ZeRO-1 + Muon/AdamW training step smoke test + Run-1 KV grad norm diagnostic.
"""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import pytest

from yam.config import TrainConfig, YAMConfig
from yam.model import (
    YAMModel,
    count_parameters,
    decode_step,
    estimate_hbm_bytes,
    init_decode_cache,
    value_and_grad_with_kv_diag,
)
from yam.train import init_train_state, make_data_mesh, make_train_step


def _activate_zero_init_params(params, seed: int = 99):
  """Perturb zero-initialized leaves (AttnRes q, TN-gram M_V, conv taps) so tests hit every path."""
  rng = jax.random.PRNGKey(seed)

  def _perturb(path, x):
    nonlocal rng
    keys = [str(getattr(k, "key", k)) for k in path]
    name = keys[-1]
    if (
        name.endswith("_res_q")
        or name == "m_v"
        or name.startswith("conv_")
        or name == "log_scales"
    ):
      rng, sub = jax.random.split(rng)
      return x + 0.05 * jax.random.normal(sub, x.shape, dtype=x.dtype)
    return x

  return jax.tree_util.tree_map_with_path(_perturb, params)


def test_exact_causality():
  """Perturbing tokens at t >= cut must not change logits at t < cut."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32")
  model = YAMModel(cfg)
  tokens = jax.random.randint(jax.random.PRNGKey(0), (2, cfg.seq_len), 0, cfg.vocab_size)
  params = _activate_zero_init_params(model.init(jax.random.PRNGKey(1), tokens)["params"])

  apply_fn = jax.jit(lambda p, tok: model.apply({"params": p}, tok))
  logits_a = apply_fn(params, tokens)

  for cut in (1, cfg.chunk_size - 1, cfg.chunk_size, cfg.chunk_size + 3, 2 * cfg.chunk_size + 1):
    tokens_b = tokens.at[:, cut:].set((tokens[:, cut:] + 13) % cfg.vocab_size)
    logits_b = apply_fn(params, tokens_b)
    max_diff = float(jnp.max(jnp.abs(logits_a[:, :cut] - logits_b[:, :cut])))
    assert max_diff == 0.0, f"Causality violation at cut={cut}: max_diff={max_diff}"


def test_chunk_forward_matches_single_token_flashtpa_decode():
  """Chunk-W training forward MUST match single-token FlashTPA factor-space decode bit-for-bit."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32")
  model = YAMModel(cfg)
  bsz = 2
  tokens = jax.random.randint(jax.random.PRNGKey(2), (bsz, cfg.seq_len), 0, cfg.vocab_size)
  params = _activate_zero_init_params(model.init(jax.random.PRNGKey(3), tokens)["params"])

  logits_chunked = model.apply({"params": params}, tokens)

  cache = init_decode_cache(bsz, cfg.seq_len, cfg)
  step_fn = jax.jit(lambda p, tok, c: decode_step(p, tok, c, cfg))
  step_logits = []
  for t in range(cfg.seq_len):
    l_t, cache = step_fn(params, tokens[:, t : t + 1], cache)
    step_logits.append(l_t)
  logits_decoded = jnp.concatenate(step_logits, axis=1)

  max_diff = float(jnp.max(jnp.abs(logits_chunked - logits_decoded)))
  assert max_diff < 2e-5, f"Chunked vs FlashTPA single-token decode mismatch: {max_diff}"


@pytest.mark.parametrize("kv_hop_gamma", [1.0, 0.85])
def test_custom_vjp_matches_reference_autodiff(kv_hop_gamma: float):
  """Memory-safe custom VJP scan & kv_diag helper must match exact naive autodiff on every leaf."""
  cfg_vjp = YAMConfig.tiny_for_test(
      dtype_str="float32", use_custom_vjp_scan=True, kv_hop_gamma=kv_hop_gamma
  )
  cfg_ref = YAMConfig.tiny_for_test(
      dtype_str="float32", use_custom_vjp_scan=False, kv_hop_gamma=kv_hop_gamma
  )

  model_vjp = YAMModel(cfg_vjp)
  model_ref = YAMModel(cfg_ref)

  bsz = 2
  tokens = jax.random.randint(jax.random.PRNGKey(4), (bsz, cfg_vjp.seq_len), 0, cfg_vjp.vocab_size)
  targets = jax.random.randint(jax.random.PRNGKey(5), (bsz, cfg_vjp.seq_len), 0, cfg_vjp.vocab_size)
  params = _activate_zero_init_params(model_vjp.init(jax.random.PRNGKey(6), tokens)["params"])

  def loss_fn(model, p):
    logits = model.apply({"params": p}, tokens)
    lp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
    return jnp.mean(nll)

  loss_ref, grads_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(model_ref, p)))(params)
  loss_vjp, grads_vjp = jax.jit(jax.value_and_grad(lambda p: loss_fn(model_vjp, p)))(params)
  loss_diag, grads_diag, kv_gnorms = jax.jit(
      lambda p: value_and_grad_with_kv_diag(p, tokens, targets, cfg_vjp)
  )(params)

  assert abs(float(loss_ref - loss_vjp)) < 1e-6
  assert abs(float(loss_ref - loss_diag)) < 1e-6
  assert kv_gnorms.shape == (cfg_vjp.n_chunks,)
  # Chunks 0..M-2 are read by later chunks/coda, so their KV grad norms must be strictly positive.
  assert float(kv_gnorms[0]) > 0.0
  assert float(kv_gnorms[cfg_vjp.n_chunks - 2]) > 0.0

  ref_leaves = jax.tree_util.tree_leaves_with_path(grads_ref)
  vjp_leaves = jax.tree_util.tree_leaves_with_path(grads_vjp)
  diag_leaves = jax.tree_util.tree_leaves_with_path(grads_diag)

  for (path, g_r), (_, g_v), (_, g_d) in zip(ref_leaves, vjp_leaves, diag_leaves):
    denom = float(jnp.linalg.norm(g_r)) + 1e-6
    rel_v = float(jnp.linalg.norm(g_r - g_v)) / denom
    rel_d = float(jnp.linalg.norm(g_r - g_d)) / denom
    assert rel_v < 1e-4, f"custom_vjp grad mismatch at {path}: rel={rel_v}"
    assert rel_d < 1e-4, f"kv_diag grad mismatch at {path}: rel={rel_d}"


def test_splash_backend_matches_online_einsum_fwd_and_bwd():
  """Verify static-mask + SegmentIds Pallas Splash Attention matches online_einsum (CPU interpret)."""
  common = dict(
      vocab_size=128,
      seq_len=256,
      chunk_size=128,  # Matches TPU splash block size (128)
      d_model=128,
      n_layers=2,
      n_blocks=2,  # 1 recurrent block (1L) + 1 coda block (1L)
      n_heads=4,
      n_kv_heads=1,
      head_dim=128,
      rope_fraction=0.25,
      d_ff=128,
      tpa_rank_k=2,
      tpa_rank_v=2,
      use_tn_gram=False,
      dtype_str="float32",
      use_custom_vjp_scan=True,
      remat_coda_layers=False,
  )
  cfg_ein = YAMConfig(**common, attn_backend="online_einsum")
  cfg_spl = YAMConfig(**common, attn_backend="splash", splash_interpret=True)

  m_ein = YAMModel(cfg_ein)
  m_spl = YAMModel(cfg_spl)

  tokens = jax.random.randint(jax.random.PRNGKey(30), (1, 256), 0, 128)
  targets = jax.random.randint(jax.random.PRNGKey(31), (1, 256), 0, 128)
  params = _activate_zero_init_params(m_ein.init(jax.random.PRNGKey(32), tokens)["params"])

  def loss_fn(m, p):
    logits = m.apply({"params": p}, tokens)
    lp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0])

  l_ein, g_ein = jax.value_and_grad(lambda p: loss_fn(m_ein, p))(params)
  l_spl, g_spl = jax.value_and_grad(lambda p: loss_fn(m_spl, p))(params)

  assert abs(float(l_ein - l_spl)) < 1e-4
  for (path, ge), (_, gs) in zip(
      jax.tree_util.tree_leaves_with_path(g_ein),
      jax.tree_util.tree_leaves_with_path(g_spl),
  ):
    rel = float(jnp.linalg.norm(ge - gs)) / (float(jnp.linalg.norm(ge)) + 1e-5)
    assert rel < 1e-3, f"Splash vs einsum grad mismatch at {path}: rel={rel}"


def test_default_800m_parameter_count_and_hbm_budget():
  """Audit ~408M backbone + ~399M TN-gram parameter counts and TPU v5e-8 HBM via eval_shape."""
  cfg = YAMConfig.default_800m()
  model = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(shapes)
  hbm = estimate_hbm_bytes(cfg, batch_size_per_device=8, n_devices=8)

  assert 390_000_000 < counts["backbone_total"] < 425_000_000
  assert 385_000_000 < counts["tn_gram"] < 415_000_000
  assert 785_000_000 < counts["total"] < 835_000_000
  assert hbm["kv_compression_ratio"] > 6.5
  assert hbm["estimated_total_before_chunk_acts_gib"] < 7.0  # Plenty of room in 15.75 GiB v5e


def test_zero1_muon_training_step_decreases_loss():
  """End-to-end ZeRO-1 + Muon/AdamW smoke test verifies optimization descends cleanly."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32")
  tcfg = TrainConfig(
      batch_size_per_device=2,
      grad_accum_steps=2,
      total_steps=10,
      warmup_steps=2,
      decay_steps=2,
      muon_lr=3e-3,
      adamw_lr=1e-3,
      tn_gram_lr=3e-3,
  )
  mesh = make_data_mesh()
  state, optimizer, shardings = init_train_state(cfg, tcfg, mesh)
  train_step = make_train_step(cfg, tcfg, optimizer, mesh, shardings)

  seq = jax.random.randint(
      jax.random.PRNGKey(77),
      (tcfg.grad_accum_steps, tcfg.batch_size_per_device * mesh.size, cfg.seq_len + 1),
      0,
      cfg.vocab_size,
  )
  x, y = seq[:, :, :-1], seq[:, :, 1:]

  step, params, opt_state = state.step, state.params, state.opt_state
  losses = []
  for _ in range(5):
    step, params, opt_state, metrics = train_step(step, params, opt_state, x, y)
    losses.append(float(metrics["loss"]))
    assert jnp.isfinite(metrics["loss"])
    assert jnp.isfinite(metrics["grad_norm"])
    assert float(metrics["kv_grad_ratio"]) > 0.0

  assert losses[-1] < losses[0], f"Expected loss to decrease over 5 steps, got {losses}"
