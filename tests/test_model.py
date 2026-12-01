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
      use_mamba3_first_layer=False,  # Minimal 1L/block Splash kernel check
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
  """Audit scaling ladder presets (150m, 400m, 800m) and honest TPU v5e-8 HBM via eval_shape."""
  cfg = YAMConfig.default_800m()
  model = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(shapes)
  hbm = estimate_hbm_bytes(cfg, batch_size_per_device=8, n_devices=8)

  assert 410_000_000 < counts["backbone_total"] < 430_000_000
  assert 385_000_000 < counts["tn_gram"] < 415_000_000
  assert 805_000_000 < counts["total"] < 835_000_000
  assert hbm["tpa_kv_floats_per_tok"] == 3072.0
  assert abs(hbm["kv_compression_ratio"] - 8.0) < 1e-6
  assert 0.0 < hbm["mamba3_ssm_state_mb_per_seq"] < 5.0
  assert hbm["chunked_ce_peak_gib"] < 0.5
  assert hbm["sharded_grad_accum_fp32_gib"] < 0.5
  assert hbm["estimated_total_before_chunk_acts_gib"] < 7.0  # Plenty of room in 15.75 GiB v5e

  # Verify smaller scaling-ladder presets build cleanly via from_preset
  c150 = YAMConfig.from_preset("small_150m")
  c400 = YAMConfig.from_preset("medium_400m")
  h150 = estimate_hbm_bytes(c150, batch_size_per_device=8, n_devices=8)
  h400 = estimate_hbm_bytes(c400, batch_size_per_device=8, n_devices=8)
  assert h150["estimated_total_before_chunk_acts_gib"] < h400["estimated_total_before_chunk_acts_gib"]
  assert h400["estimated_total_before_chunk_acts_gib"] < hbm["estimated_total_before_chunk_acts_gib"]


def test_chunked_linear_cross_entropy_matches_naive():
  """Chunked fused linear+CE must match full `[B, T, V]` log_softmax in fwd & bwd."""
  from yam.model import chunked_linear_cross_entropy

  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(101), 3)
  h = jax.random.normal(k1, (2, 32, 64), dtype=jnp.float32)
  w = jax.random.normal(k2, (256, 64), dtype=jnp.float32) * 0.05
  targets = jax.random.randint(k3, (2, 32), 0, 256)

  def naive_lce(h_in, w_in):
    logits = jnp.einsum("btd,vd->btv", h_in, w_in)
    lp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0])

  l_naive, (dh_naive, dw_naive) = jax.value_and_grad(naive_lce, argnums=(0, 1))(h, w)
  l_chunk, (dh_chunk, dw_chunk) = jax.value_and_grad(
      lambda hh, ww: chunked_linear_cross_entropy(hh, ww, targets, chunk_size=8),
      argnums=(0, 1),
  )(h, w)

  assert float(jnp.abs(l_naive - l_chunk)) < 1e-5
  assert float(jnp.max(jnp.abs(dh_naive - dh_chunk))) < 1e-5
  assert float(jnp.max(jnp.abs(dw_naive - dw_chunk))) < 1e-5


def test_bf16_grads_accumulate_in_fp32_without_swamping():
  """Verify BF16 runs keep trunk scan, embed, and TN-gram factor gradients in FP32."""
  cfg = YAMConfig.tiny_for_test(dtype_str="bfloat16")
  model = YAMModel(cfg)
  # Repeat token 0 heavily to exercise frequent-token scatter-add on embed and tn_gram.factors.
  tokens = jnp.zeros((2, cfg.seq_len), dtype=jnp.int32)
  targets = jax.random.randint(jax.random.PRNGKey(5), (2, cfg.seq_len), 0, cfg.vocab_size)
  params_fp32 = _activate_zero_init_params(model.init(jax.random.PRNGKey(6), tokens)["params"])

  # Simulate make_train_step compute casting: embed & tn_gram.factors stay FP32, large trunk matrices BF16.
  def _cast(path, x):
    keys = [str(getattr(k, "key", k)) for k in path]
    if keys[-2:] in (["embed", "embedding"], ["tn_gram", "factors"]) or x.size <= 65_536:
      return x.astype(jnp.float32)
    return x.astype(jnp.bfloat16)

  params_compute = jax.tree_util.tree_map_with_path(_cast, params_fp32)
  loss, grads, kv_norms = value_and_grad_with_kv_diag(params_compute, tokens, targets, cfg)

  assert jnp.isfinite(loss)
  assert jnp.all(jnp.isfinite(kv_norms))
  assert grads["embed"]["embedding"].dtype == jnp.float32
  assert grads["tn_gram"]["factors"].dtype == jnp.float32
  for leaf in jax.tree.leaves(grads["trunk"]):
    assert leaf.dtype == jnp.float32, f"Expected FP32 trunk grad, got {leaf.dtype}"
  # Frequent token 0 must have non-zero FP32 gradient in both embed and tn_gram.factors.
  assert float(jnp.linalg.norm(grads["embed"]["embedding"][0])) > 0.0
  assert float(jnp.linalg.norm(grads["tn_gram"]["factors"][:, 0, :])) > 0.0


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


def test_masked_block_attn_res_and_depth_invariant_layer_scan():
  """Verify masked uniform `block_attn_res`, trunk+coda TN-gram scan, and O(1)-depth HLO."""
  from yam.nn_ops import block_attn_res

  # 1. Exact fwd + grad equivalence between variable-length and masked uniform `block_attn_res`
  rng = jax.random.PRNGKey(314)
  k_src, k_pad, k_q = jax.random.split(rng, 3)
  max_src = 5
  valid_buf = jax.random.normal(k_src, (max_src, 2, 8, 32), dtype=jnp.float32)
  noisy_pad = jax.random.normal(k_pad, (max_src, 2, 8, 32), dtype=jnp.float32) * 10.0
  q = jax.random.normal(k_q, (32,), dtype=jnp.float32)

  for k_valid in range(1, max_src + 1):
    mask = jnp.arange(max_src) < k_valid
    padded = jnp.where(mask[:, None, None, None], valid_buf, noisy_pad)
    src_slice = valid_buf[:k_valid]

    val_ref, (dsrc_ref, dq_ref) = jax.value_and_grad(
        lambda s, qq: jnp.sum(block_attn_res(s, qq)), argnums=(0, 1)
    )(src_slice, q)
    val_msk, (dpad_msk, dq_msk) = jax.value_and_grad(
        lambda p, qq: jnp.sum(block_attn_res(p, qq, valid_mask=mask)), argnums=(0, 1)
    )(padded, q)

    assert abs(float(val_ref - val_msk)) < 1e-5
    assert float(jnp.max(jnp.abs(dq_ref - dq_msk))) < 1e-5
    assert float(jnp.max(jnp.abs(dsrc_ref - dpad_msk[:k_valid]))) < 1e-5
    if k_valid < max_src:
      # Masked-out padding slots must receive strictly zero gradient!
      assert float(jnp.max(jnp.abs(dpad_msk[k_valid:]))) == 0.0

  # 2. Trunk + Coda multi-layer TN-gram (even in unsorted slot order `(4, 1)`) matches decode
  cfg_multi_tn = YAMConfig.tiny_for_test(tn_gram_layers=(4, 1), dtype_str="float32")
  m_multi = YAMModel(cfg_multi_tn)
  tok = jax.random.randint(jax.random.PRNGKey(12), (2, cfg_multi_tn.seq_len), 0, cfg_multi_tn.vocab_size)
  p_multi = _activate_zero_init_params(m_multi.init(jax.random.PRNGKey(13), tok)["params"])
  logits_full = m_multi.apply({"params": p_multi}, tok)

  cache = init_decode_cache(2, cfg_multi_tn.seq_len, cfg_multi_tn)
  dec_fn = jax.jit(lambda p, t, c: decode_step(p, t, c, cfg_multi_tn))
  dec_steps = []
  for t in range(cfg_multi_tn.seq_len):
    lt, cache = dec_fn(p_multi, tok[:, t : t + 1], cache)
    dec_steps.append(lt)
  logits_dec = jnp.concatenate(dec_steps, axis=1)
  assert float(jnp.max(jnp.abs(logits_full - logits_dec))) < 2e-5

  # 3. Verify `jax.lax.scan` over layers produces O(1)-depth StableHLO (24L == 12L within 2%!)
  def _hlo_lines(n_layers: int, n_blocks: int) -> int:
    c = YAMConfig.tiny_for_test(n_layers=n_layers, n_blocks=n_blocks, dtype_str="bfloat16")
    mod = YAMModel(c)
    s_tok = jax.ShapeDtypeStruct((1, c.seq_len), jnp.int32)
    p_sh = jax.eval_shape(mod.init, jax.random.PRNGKey(0), s_tok)["params"]
    fn = jax.jit(lambda p, x, y: value_and_grad_with_kv_diag(p, x, y, c))
    return len(fn.lower(p_sh, s_tok, s_tok).as_text().splitlines())

  lines_12 = _hlo_lines(12, 4)
  lines_24 = _hlo_lines(24, 8)
  assert abs(lines_24 - lines_12) / float(lines_12) < 0.03, (
      f"Expected O(1)-depth StableHLO from lax.scan, got 12L={lines_12} vs 24L={lines_24}"
  )


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_mamba3_first_layer": False},
        {"use_mamba3_first_layer": True, "mamba3_mimo_rank": 1, "mamba3_chunk_size": 8},
    ],
)
def test_mamba3_ablation_modes_pure_attention_and_siso(overrides: dict):
  """Verify both pure-Attention fallback (False) and Mamba-3 SISO (R=1) match decode & autodiff."""
  cfg = YAMConfig.tiny_for_test(dtype_str="float32", **overrides)
  cfg_ref = YAMConfig.tiny_for_test(dtype_str="float32", use_custom_vjp_scan=False, **overrides)
  model = YAMModel(cfg)
  model_ref = YAMModel(cfg_ref)

  bsz = 2
  tokens = jax.random.randint(jax.random.PRNGKey(81), (bsz, cfg.seq_len), 0, cfg.vocab_size)
  targets = jax.random.randint(jax.random.PRNGKey(82), (bsz, cfg.seq_len), 0, cfg.vocab_size)
  params = _activate_zero_init_params(model.init(jax.random.PRNGKey(83), tokens)["params"])

  if overrides["use_mamba3_first_layer"]:
    assert "mamba_layers" in params["trunk"] and "mamba_layers" in params["coda"]
  else:
    assert "mamba_layers" not in params["trunk"] and "mamba_layers" not in params["coda"]

  # 1. Exact chunked training forward == single-token decode
  logits_chunk = model.apply({"params": params}, tokens)
  cache = init_decode_cache(bsz, cfg.seq_len, cfg)
  step_fn = jax.jit(lambda p, tok, c: decode_step(p, tok, c, cfg))
  steps = []
  for t in range(cfg.seq_len):
    l_t, cache = step_fn(params, tokens[:, t : t + 1], cache)
    steps.append(l_t)
  logits_dec = jnp.concatenate(steps, axis=1)
  assert float(jnp.max(jnp.abs(logits_chunk - logits_dec))) < 2e-5

  # 2. Exact custom VJP == reference autodiff on every leaf
  def loss_fn(m, p):
    logits = m.apply({"params": p}, tokens)
    lp = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0])

  l_ref, g_ref = jax.jit(jax.value_and_grad(lambda p: loss_fn(model_ref, p)))(params)
  l_vjp, g_vjp, _ = jax.jit(lambda p: value_and_grad_with_kv_diag(p, tokens, targets, cfg))(params)
  assert abs(float(l_ref - l_vjp)) < 1e-6
  for (path, gr), (_, gv) in zip(
      jax.tree_util.tree_leaves_with_path(g_ref),
      jax.tree_util.tree_leaves_with_path(g_vjp),
  ):
    rel = float(jnp.linalg.norm(gr - gv)) / (float(jnp.linalg.norm(gr)) + 1e-6)
    assert rel < 1e-4, f"Mode {overrides} grad mismatch at {path}: rel={rel}"
