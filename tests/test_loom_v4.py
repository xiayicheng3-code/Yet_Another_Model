"""Unit and parity tests for Loom-YAM v4 (Sinkless, Per-Layer Gated VE, Pure Post-Loop MQA, Scan Coda)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from yam.config import TrainConfig
from yam.loom_v4 import (
    LoomYAMv4Config,
    LoomYAMv4Model,
    _classify_v4_param_path,
    count_v4_parameters,
    create_v4_train_state,
    init_coupled_v4_params,
    init_loom_v4_train_state,
    loom_v4_arch_signature,
    make_loom_v4_eval_step,
    make_loom_v4_train_step,
    make_v4_train_step,
)


def _all_param_paths(params) -> list[str]:
  paths = []
  for path, _ in jax.tree_util.tree_leaves_with_path(params):
    paths.append("/".join(str(getattr(k, "key", k)) for k in path))
  return paths


def _jit_init(model: LoomYAMv4Model, key: jax.Array, x_c: jax.Array, **kwargs):
  return jax.jit(lambda k, xi, kw: model.init(k, xi, **kw)["params"])(key, x_c, kwargs)


def test_v4_forward_and_custom_vjp_gradient_parity():
  """Verify exact custom_vjp forward/backward parity, VE gradients, zero attn_sink, and general tap schedules."""
  # K=2 schedule (7 exec trunk blocks + 4 Scan YOCO Coda) for fast CPU XLA compilation
  cfg = LoomYAMv4Config.tiny_test(
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      kv_write_after_exec_blocks=(6, 6, 6, 6, 6, 6),
      use_external_engram=True,
      donor_embed_dim=32,
      tie_embeddings=False,
      eos_token_id=0,
  )
  model = LoomYAMv4Model(cfg)
  rng = jax.random.PRNGKey(0)
  bsz = 2
  x = jax.random.randint(rng, (bsz, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  x = x.at[0, 10].set(0).at[1, 19].set(0)
  y = jax.random.randint(jax.random.PRNGKey(1), (bsz, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  e23 = jax.random.normal(jax.random.PRNGKey(2), (bsz, cfg.seq_len, cfg.external_engram_dim_23)) * 0.1
  e2 = jax.random.normal(jax.random.PRNGKey(3), (bsz, cfg.seq_len, cfg.external_engram_dim_2)) * 0.1
  donor = jax.random.normal(jax.random.PRNGKey(4), (bsz, cfg.seq_len, cfg.donor_embed_dim)) * 0.1

  params = _jit_init(
      model,
      jax.random.PRNGKey(5),
      x[:, : cfg.chunk_size],
      engram_23=e23[:, : cfg.chunk_size],
      engram_2=e2[:, : cfg.chunk_size],
      donor_embed=donor[:, : cfg.chunk_size],
  )
  params = init_coupled_v4_params(params, cfg)

  # 1. Zero attn_sink parameters anywhere in v4!
  paths = _all_param_paths(params)
  assert not any("attn_sink" in p for p in paths), f"Found unexpected attn_sink in v4: {[p for p in paths if 'attn_sink' in p]}"
  assert "trunk/ve_tables" in paths

  # 2. Exact forward + backward parity (use_custom_vjp=True vs False)
  @jax.jit
  def _vg_custom(p):
    return jax.value_and_grad(
        lambda q: model.apply(
            {"params": q}, x, targets=y, engram_23=e23, engram_2=e2, donor_embed=donor, use_custom_vjp=True
        )
    )(p)

  @jax.jit
  def _vg_ref(p):
    return jax.value_and_grad(
        lambda q: model.apply(
            {"params": q}, x, targets=y, engram_23=e23, engram_2=e2, donor_embed=donor, use_custom_vjp=False
        )
    )(p)

  l_custom, g_custom = _vg_custom(params)
  l_ref, g_ref = _vg_ref(params)

  assert jnp.isfinite(l_custom) and jnp.isfinite(l_ref)
  assert float(jnp.abs(l_custom - l_ref)) < 1e-5

  max_diff = 0.0
  for (path, gc), (_, gr) in zip(
      jax.tree_util.tree_leaves_with_path(g_custom),
      jax.tree_util.tree_leaves_with_path(g_ref),
  ):
    assert jnp.all(jnp.isfinite(gc)), f"Non-finite custom_vjp grad at {path}"
    diff = float(jnp.max(jnp.abs(gc - gr)))
    max_diff = max(max_diff, diff)
  assert max_diff < 1e-4, f"custom_vjp gradient mismatch: max_diff={max_diff}"

  # 3. Value Embeddings & gates receive nonzero gradients
  g_ve = g_custom["trunk"]["ve_tables"]
  g_ve_loc = g_custom["trunk"]["trunk_cores"]["w_ve_loc"]["kernel"]
  g_ve_gloc = g_custom["trunk"]["exec_ctrls"]["w_ve_gate_loc"]["kernel"]
  g_ve_gglob = g_custom["trunk"]["glob_kv_writers"]["w_ve_gate_glob"]["kernel"]
  assert float(jnp.linalg.norm(g_ve)) > 0.0
  assert float(jnp.linalg.norm(g_ve_loc)) > 0.0
  assert float(jnp.linalg.norm(g_ve_gloc)) > 0.0
  assert float(jnp.linalg.norm(g_ve_gglob)) > 0.0

  # 4. Also verify `use_value_embeddings=False` and non-postloop early-tap schedule `(0, 1, 2, 3, 6, 6)`
  cfg_no_ve = LoomYAMv4Config.tiny_test(
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      kv_write_after_exec_blocks=(0, 1, 2, 3, 6, 6),
      use_value_embeddings=False,
      use_external_engram=False,
  )
  m_no_ve = LoomYAMv4Model(cfg_no_ve)
  p_no_ve = _jit_init(m_no_ve, jax.random.PRNGKey(9), x[:, : cfg.chunk_size])
  assert not any("ve_tables" in p for p in _all_param_paths(p_no_ve))

  @jax.jit
  def _vg_nv(p):
    return jax.value_and_grad(lambda q: m_no_ve.apply({"params": q}, x, targets=y, use_custom_vjp=True))(p)

  @jax.jit
  def _vg_nv_ref(p):
    return jax.value_and_grad(lambda q: m_no_ve.apply({"params": q}, x, targets=y, use_custom_vjp=False))(p)

  l1, g1 = _vg_nv(p_no_ve)
  l2, g2 = _vg_nv_ref(p_no_ve)
  assert float(jnp.abs(l1 - l2)) < 1e-5
  max_d2 = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(g1), jax.tree.leaves(g2)))
  assert max_d2 < 1e-4, f"early-tap no-VE custom_vjp mismatch: {max_d2}"


def test_v4_exact_document_boundary_isolation():
  """Verify exact 0.0 cross-document leakage across chunks (K=4, Mamba, SWA, Global MQA, Coda, VE, Engram, Loss)."""
  eos_id = 0
  cfg = LoomYAMv4Config.tiny_test(
      eos_token_id=eos_id,
      use_external_engram=True,
      donor_embed_dim=32,
      use_value_embeddings=True,
  )
  model = LoomYAMv4Model(cfg)
  bsz = 1
  x_a = jax.random.randint(jax.random.PRNGKey(10), (bsz, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  x_a = x_a.at[:, 10].set(eos_id)

  x_b = x_a.at[:, :10].set(
      jax.random.randint(jax.random.PRNGKey(11), (bsz, 10), 1, cfg.vocab_size, dtype=jnp.int32)
  )
  e23_a = jax.random.normal(jax.random.PRNGKey(12), (bsz, cfg.seq_len, cfg.external_engram_dim_23)) * 0.2
  e23_b = e23_a.at[:, :11].set(jax.random.normal(jax.random.PRNGKey(13), (bsz, 11, cfg.external_engram_dim_23)) * 0.5)
  e2_a = jax.random.normal(jax.random.PRNGKey(14), (bsz, cfg.seq_len, cfg.external_engram_dim_2)) * 0.2
  e2_b = e2_a.at[:, :11].set(jax.random.normal(jax.random.PRNGKey(15), (bsz, 11, cfg.external_engram_dim_2)) * 0.5)
  d_a = jax.random.normal(jax.random.PRNGKey(16), (bsz, cfg.seq_len, cfg.donor_embed_dim)) * 0.2
  d_b = d_a.at[:, :11].set(jax.random.normal(jax.random.PRNGKey(17), (bsz, 11, cfg.donor_embed_dim)) * 0.5)

  params = _jit_init(
      model,
      jax.random.PRNGKey(18),
      x_a[:, : cfg.chunk_size],
      engram_23=e23_a[:, : cfg.chunk_size],
      engram_2=e2_a[:, : cfg.chunk_size],
      donor_embed=d_a[:, : cfg.chunk_size],
  )

  k_pert = jax.random.PRNGKey(19)
  def _perturb(path, arr):
    nonlocal k_pert
    p_str = "/".join(str(getattr(k, "key", k)) for k in path)
    if any(t in p_str for t in ("conv_", "w_ve_gate_", "donor_proj", "m_head_proj")):
      k_pert, sk = jax.random.split(k_pert)
      return arr + 0.15 * jax.random.normal(sk, arr.shape, dtype=arr.dtype)
    return arr

  params = jax.tree_util.tree_map_with_path(_perturb, params)

  @jax.jit
  def _logits(p, xi, e23i, e2i, di):
    return model.apply({"params": p}, xi, engram_23=e23i, engram_2=e2i, donor_embed=di)

  @jax.jit
  def _loss(p, xi, yi, e23i, e2i, di):
    return model.apply({"params": p}, xi, targets=yi, engram_23=e23i, engram_2=e2i, donor_embed=di)

  logits_a = _logits(params, x_a, e23_a, e2_a, d_a)
  logits_b = _logits(params, x_b, e23_b, e2_b, d_b)

  doc0_diff = float(jnp.max(jnp.abs(logits_a[:, :10, :] - logits_b[:, :10, :])))
  doc1_diff = float(jnp.max(jnp.abs(logits_a[:, 11:, :] - logits_b[:, 11:, :])))
  assert doc0_diff > 1e-2, f"Expected Doc 0 logits to differ, got {doc0_diff}"
  assert doc1_diff < 1e-5, f"Cross-document leakage into Doc 1 detected: max_diff={doc1_diff}"

  y_a = jnp.roll(x_a, -1, axis=1)
  y_b = y_a.at[:, 10].set((y_a[:, 10] + 7) % (cfg.vocab_size - 1) + 1)
  loss_a = _loss(params, x_a, y_a, e23_a, e2_a, d_a)
  loss_b = _loss(params, x_a, y_b, e23_a, e2_a, d_a)
  assert float(jnp.abs(loss_a - loss_b)) == 0.0, "EOS position target was not masked from loss!"


def test_v4_small_100m_budget_and_optimizer_classification():
  """Verify small_100m parameter breakdown, Pure Post-Loop defaults, coupled init, and Muon/AdamW labels."""
  cfg = LoomYAMv4Config.small_100m()
  assert cfg.kv_write_after_exec_blocks == (12, 12, 12, 12, 12, 12)
  assert cfg.use_value_embeddings is True
  assert cfg.ffn_act_cap == 8.0
  assert cfg.mamba3_chunk_size == 64
  assert cfg.global_kv_bytes_per_token_bf16 == 3072  # 3.00 KiB/tok BF16

  sig = loom_v4_arch_signature(cfg)
  assert sig["arch"] == "loom_yam_v4"
  assert sig["use_value_embeddings"] is True
  assert sig["kv_write_after_exec_blocks"] == [12, 12, 12, 12, 12, 12]

  model = LoomYAMv4Model(cfg)
  dummy_ids = jax.ShapeDtypeStruct((1, cfg.chunk_size), jnp.int32)
  param_shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy_ids)["params"]

  paths = _all_param_paths(param_shapes)
  assert not any("attn_sink" in p for p in paths)

  counts = count_v4_parameters(param_shapes)
  assert counts["ve_tables_sparse"] == 6 * 16_384 * 128  # 12,582,912 sparse VE params
  assert 60_000_000 < counts["dense_non_lookup"] < 95_000_000
  assert 95_000_000 < counts["total"] < 120_000_000

  labels = jax.tree_util.tree_map_with_path(_classify_v4_param_path, param_shapes)
  label_map = {
      "/".join(str(getattr(k, "key", k)) for k in p): v
      for p, v in jax.tree_util.tree_leaves_with_path(labels)
  }
  assert label_map["trunk/ve_tables"] == "adamw_no_wd"
  assert label_map["tok_emb/embedding"] == "adamw_no_wd"
  assert label_map["coda/lm_head/kernel"] == "adamw_no_wd"
  assert label_map["trunk/exec_ctrls/w_ve_gate_loc/kernel"] == "adamw_no_wd"
  assert label_map["trunk/glob_kv_writers/w_ve_gate_glob/kernel"] == "adamw_no_wd"
  assert label_map["coda/coda_layers/post_attn_x"] == "adamw_no_wd"
  assert label_map["coda/coda_layers/post_ffn_x"] == "adamw_no_wd"
  assert label_map["trunk/exec_ctrls/post_mamba_x"] == "adamw_no_wd"
  assert label_map["trunk/trunk_cores/w_ve_loc/kernel"] == "muon"
  assert label_map["trunk/trunk_cores/w_q_ctrl/kernel"] == "muon"
  assert label_map["coda/coda_layers/w_q_ctrl/kernel"] == "muon"
  assert label_map["coda/coda_layers/coda_ffn/w_gate/kernel"] == "muon"

  t_cfg = LoomYAMv4Config.tiny_test()
  t_mod = LoomYAMv4Model(t_cfg)
  tp = _jit_init(t_mod, jax.random.PRNGKey(7), jnp.zeros((1, t_cfg.chunk_size), dtype=jnp.int32))
  tp_c = init_coupled_v4_params(tp, t_cfg, static_port_noise_std=0.02, rng_key=jax.random.PRNGKey(8))
  post_m = tp_c["trunk"]["exec_ctrls"]["post_mamba_x"]
  assert jnp.allclose(post_m[1], post_m[4]) and jnp.allclose(post_m[1], post_m[7]) and jnp.allclose(post_m[1], post_m[10])


def test_v4_tpu_splash_parity_and_doc_isolation():
  """Verify sinkless Pallas Splash Attention (interpret=True) vs Naive parity AND exact 0.0 doc isolation."""
  eos_id = 0
  common = dict(
      vocab_size=256,
      seq_len=256,
      chunk_size=128,
      d_model=128,
      d_ff=256,
      n_trunk_blocks=2,
      trunk_block_schedule=(0, 1, 1),
      n_coda_layers=2,
      n_global_kv_groups=3,
      trunk_kv_group_of_block=(0, 1),
      kv_write_after_exec_blocks=(2, 2, 2),
      coda_kv_group_of_layer=(2, 2),
      use_value_embeddings=True,
      loom_d_k=8,
      loom_ctrl_rank=32,
      mamba3_d_state=16,
      mamba3_expand=2,
      mamba3_headdim=128,
      mamba3_mimo_rank=2,
      mamba3_chunk_size=64,
      n_heads=4,
      n_kv_heads=2,
      n_global_kv_heads=1,
      head_dim=128,
      ffn_m_writes=2,
      ffn_act_cap=8.0,
      use_external_engram=False,
      eos_token_id=eos_id,
      splash_block_size=128,
      remat_trunk_blocks="auto",
      m_stream_dtype="auto",
      dtype_str="bfloat16",
      tie_embeddings=True,
  )
  cfg_splash = LoomYAMv4Config(**common, attn_backend="splash", splash_interpret=True)
  cfg_naive = LoomYAMv4Config(**common, attn_backend="naive", splash_interpret=False)

  assert cfg_splash.trunk_uses_splash is True
  assert cfg_splash.coda_uses_splash is True
  assert cfg_splash.should_remat_trunk_blocks is False
  assert cfg_splash.m_dtype == jnp.bfloat16
  assert cfg_naive.trunk_uses_splash is False
  assert cfg_naive.coda_uses_splash is False

  m_splash = LoomYAMv4Model(cfg_splash)
  m_naive = LoomYAMv4Model(cfg_naive)

  x_a = jax.random.randint(jax.random.PRNGKey(21), (1, 256), 1, 256, dtype=jnp.int32)
  x_a = x_a.at[:, 135].set(eos_id)
  y = jnp.roll(x_a, -1, axis=1)

  params = _jit_init(m_splash, jax.random.PRNGKey(22), x_a[:, :128])

  @jax.jit
  def _vg_sp(p):
    return jax.value_and_grad(lambda q: m_splash.apply({"params": q}, x_a, targets=y))(p)

  @jax.jit
  def _vg_nv(p):
    return jax.value_and_grad(lambda q: m_naive.apply({"params": q}, x_a, targets=y))(p)

  @jax.jit
  def _logits_sp(p, xi):
    return m_splash.apply({"params": p}, xi)

  l_sp, g_sp = _vg_sp(params)
  l_nv, g_nv = _vg_nv(params)

  assert jnp.isfinite(l_sp) and jnp.isfinite(l_nv)
  loss_diff = float(jnp.abs(l_sp - l_nv))
  assert loss_diff < 2e-2, f"Splash vs Naive BF16 loss diff too large: {loss_diff}"
  for path, g in jax.tree_util.tree_leaves_with_path(g_sp):
    assert jnp.all(jnp.isfinite(g)), f"Non-finite Splash grad at {path}"
  assert float(jnp.linalg.norm(g_sp["trunk"]["ve_tables"])) > 0.0

  x_b = x_a.at[:, :135].set(jax.random.randint(jax.random.PRNGKey(23), (1, 135), 1, 256, dtype=jnp.int32))
  logits_sp_a = _logits_sp(params, x_a)
  logits_sp_b = _logits_sp(params, x_b)
  doc1_sp_diff = float(jnp.max(jnp.abs(logits_sp_a[:, 136:, :] - logits_sp_b[:, 136:, :])))
  assert doc1_sp_diff == 0.0, f"Sinkless Splash leaked Doc 0 into Doc 1 (doc_pos==0 bug!): diff={doc1_sp_diff}"


def test_v4_train_step_and_zero1_mesh_step():
  """Verify single-device training convergence AND ZeRO-1 mesh train/eval step API."""
  cfg = LoomYAMv4Config.tiny_test(
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      kv_write_after_exec_blocks=(6, 6, 6, 6, 6, 6),
      use_external_engram=True,
      donor_embed_dim=32,
      eos_token_id=0,
  )
  tcfg = TrainConfig(
      total_steps=20,
      warmup_steps=2,
      decay_steps=5,
      muon_lr=5e-3,
      adamw_lr=5e-3,
      muon_weight_decay=0.05,
      grad_accum_steps=1,
  )
  model, tx, params, opt_state = create_v4_train_state(jax.random.PRNGKey(30), cfg, tcfg)
  step_fn = make_v4_train_step(model, tx, tcfg)

  x = jax.random.randint(jax.random.PRNGKey(31), (2, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  y = jnp.roll(x, -1, axis=1)
  batch = {"input_ids": x, "targets": y}

  losses = []
  for _ in range(3):
    params, opt_state, metrics = step_fn(params, opt_state, batch)
    assert jnp.isfinite(metrics["loss"]) and jnp.isfinite(metrics["grad_norm"])
    losses.append(float(metrics["loss"]))
  assert losses[-1] < losses[0], f"v4 loss did not decrease over 3 steps: {losses}"

  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  (step, p_z, o_z), tx_z, shardings = init_loom_v4_train_state(cfg, tcfg, mesh)
  z_train = make_loom_v4_train_step(cfg, tcfg, tx_z, mesh, shardings, use_donor_inputs=True)
  z_eval = make_loom_v4_eval_step(cfg, mesh, shardings[1], use_donor_inputs=True)

  x_m = x[None, ...]
  y_m = y[None, ...]
  d_m = jax.random.normal(jax.random.PRNGKey(32), (1, 2, cfg.seq_len, cfg.donor_embed_dim)) * 0.1
  e_m = jax.random.normal(jax.random.PRNGKey(33), (1, 2, cfg.seq_len, cfg.external_engram_dim_23)) * 0.1
  step, p_z, o_z, m_z = z_train(step, p_z, o_z, x_m, y_m, d_m, e_m)
  assert int(step) == 1
  assert jnp.isfinite(m_z["loss"]) and jnp.isfinite(m_z["grad_norm"])
  ev_loss, ev_cnt = z_eval(p_z, x, y, d_m[0], e_m[0])
  assert jnp.isfinite(ev_loss) and int(ev_cnt) == x.size


def test_v4_pre_attn_first_use_kv_write():
  """Verify `kv_write_point='pre_attn'` taps Trunk KV mid-block (before Layer 1 Attn & ext_engram) with exact VJP."""
  from yam.loom_v4 import _loom_v4_trunk_fwd

  common = dict(
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      kv_write_after_exec_blocks=(0, 1, 2, 3, 6, 6),
      use_external_engram=True,
      external_engram_after_exec_block=0,
      donor_embed_dim=32,
      eos_token_id=0,
  )
  cfg_pre = LoomYAMv4Config.tiny_test(**common, kv_write_point="pre_attn")
  cfg_post = LoomYAMv4Config.tiny_test(**common, kv_write_point="post_block")

  assert loom_v4_arch_signature(cfg_pre)["kv_write_point"] == "pre_attn"
  assert loom_v4_arch_signature(cfg_post)["kv_write_point"] == "post_block"

  m_pre = LoomYAMv4Model(cfg_pre)
  x = jax.random.randint(jax.random.PRNGKey(40), (2, cfg_pre.seq_len), 1, cfg_pre.vocab_size, dtype=jnp.int32)
  y = jnp.roll(x, -1, axis=1)
  e23_a = jax.random.normal(jax.random.PRNGKey(41), (2, cfg_pre.seq_len, cfg_pre.external_engram_dim_23)) * 0.5
  e23_b = jax.random.normal(jax.random.PRNGKey(42), (2, cfg_pre.seq_len, cfg_pre.external_engram_dim_23)) * 0.5
  e2_a = jax.random.normal(jax.random.PRNGKey(43), (2, cfg_pre.seq_len, cfg_pre.external_engram_dim_2)) * 0.5
  e2_b = jax.random.normal(jax.random.PRNGKey(44), (2, cfg_pre.seq_len, cfg_pre.external_engram_dim_2)) * 0.5
  donor = jax.random.normal(jax.random.PRNGKey(45), (2, cfg_pre.seq_len, cfg_pre.donor_embed_dim)) * 0.1

  params = _jit_init(
      m_pre,
      jax.random.PRNGKey(46),
      x[:, : cfg_pre.chunk_size],
      engram_23=e23_a[:, : cfg_pre.chunk_size],
      engram_2=e2_a[:, : cfg_pre.chunk_size],
      donor_embed=donor[:, : cfg_pre.chunk_size],
  )
  # Perturb zero-init engram v23/v2 projections so ext_engram actually modifies (x, m) after B0!
  p_mut = jax.tree.map(lambda a: a, params)
  p_mut["trunk"]["ext_engram"]["w_v23"]["kernel"] = (
      jax.random.normal(jax.random.PRNGKey(47), p_mut["trunk"]["ext_engram"]["w_v23"]["kernel"].shape) * 0.2
  )

  # 1. Exact custom_vjp parity for pre_attn mode
  @jax.jit
  def _vg_pre_c(p):
    return jax.value_and_grad(
        lambda q: m_pre.apply({"params": q}, x, targets=y, engram_23=e23_a, engram_2=e2_a, donor_embed=donor, use_custom_vjp=True)
    )(p)

  @jax.jit
  def _vg_pre_r(p):
    return jax.value_and_grad(
        lambda q: m_pre.apply({"params": q}, x, targets=y, engram_23=e23_a, engram_2=e2_a, donor_embed=donor, use_custom_vjp=False)
    )(p)

  lc, gc = _vg_pre_c(p_mut)
  lr, gr = _vg_pre_r(p_mut)
  assert float(jnp.abs(lc - lr)) < 1e-5
  max_gd = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(gc), jax.tree.leaves(gr)))
  assert max_gd < 1e-4, f"pre_attn custom_vjp grad mismatch: {max_gd}"

  # 2. Mid-block causality proof on chunk 0:
  #    Changing ext_engram (which runs after B0) MUST NOT affect g0's chunk-0 KV under pre_attn,
  #    MUST affect g1's chunk-0 KV under pre_attn, and MUST affect g0's chunk-0 KV under post_block!
  w = cfg_pre.chunk_size
  m_chunks = cfg_pre.seq_len // w
  id_c = x.reshape(2, m_chunks, w).swapaxes(0, 1)
  tok_emb = p_mut["tok_emb"]["embedding"][x]
  tok_c = tok_emb.reshape(2, m_chunks, w, cfg_pre.d_model).swapaxes(0, 1)
  e23_ca = e23_a.reshape(2, m_chunks, w, cfg_pre.external_engram_dim_23).swapaxes(0, 1)
  e23_cb = e23_b.reshape(2, m_chunks, w, cfg_pre.external_engram_dim_23).swapaxes(0, 1)
  e2_ca = e2_a.reshape(2, m_chunks, w, cfg_pre.external_engram_dim_2).swapaxes(0, 1)
  e2_cb = e2_b.reshape(2, m_chunks, w, cfg_pre.external_engram_dim_2).swapaxes(0, 1)
  from yam.loom_v3 import make_doc_ids_and_positions
  doc_ids, doc_pos = make_doc_ids_and_positions(x, cfg_pre.eos_token_id)
  doc_c = doc_ids.reshape(2, m_chunks, w).swapaxes(0, 1)
  pos_c = doc_pos.reshape(2, m_chunks, w).swapaxes(0, 1)

  (_, _, kb_pre_a, vb_pre_a), _ = jax.jit(lambda e23, e2: _loom_v4_trunk_fwd(p_mut["trunk"], id_c, tok_c, e23, e2, doc_c, pos_c, doc_ids, cfg_pre))(e23_ca, e2_ca)
  (_, _, kb_pre_b, vb_pre_b), _ = jax.jit(lambda e23, e2: _loom_v4_trunk_fwd(p_mut["trunk"], id_c, tok_c, e23, e2, doc_c, pos_c, doc_ids, cfg_pre))(e23_cb, e2_cb)
  (_, _, kb_post_a, _), _ = jax.jit(lambda e23, e2: _loom_v4_trunk_fwd(p_mut["trunk"], id_c, tok_c, e23, e2, doc_c, pos_c, doc_ids, cfg_post))(e23_ca, e2_ca)
  (_, _, kb_post_b, _), _ = jax.jit(lambda e23, e2: _loom_v4_trunk_fwd(p_mut["trunk"], id_c, tok_c, e23, e2, doc_c, pos_c, doc_ids, cfg_post))(e23_cb, e2_cb)

  # Chunk 0 ([:, :, :, :w, :]): g0 is tapped BEFORE B0 Attn & BEFORE ext_engram in pre_attn!
  assert float(jnp.max(jnp.abs(kb_pre_a[:, 0, :, :w, :] - kb_pre_b[:, 0, :, :w, :]))) == 0.0
  assert float(jnp.max(jnp.abs(vb_pre_a[:, 0, :, :w, :] - vb_pre_b[:, 0, :, :w, :]))) == 0.0
  # g1 (Block 1) runs AFTER ext_engram -> must differ on chunk 0!
  assert float(jnp.max(jnp.abs(kb_pre_a[:, 1, :, :w, :] - kb_pre_b[:, 1, :, :w, :]))) > 1e-4
  # Under post_block, g0 is tapped AFTER ext_engram -> must differ on chunk 0!
  assert float(jnp.max(jnp.abs(kb_post_a[:, 0, :, :w, :] - kb_post_b[:, 0, :, :w, :]))) > 1e-4

