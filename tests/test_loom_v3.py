"""Unit & invariant tests for Loom-YAM v3 (`yam/loom_v3.py`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from yam.config import TrainConfig
from yam.loom_v3 import (
    LoomYAMv3Config,
    LoomYAMv3Model,
    count_v3_parameters,
    create_v3_train_state,
    init_coupled_v3_params,
    make_doc_ids_and_positions,
    make_v3_train_step,
)


def test_v3_doc_ids_and_positions():
  ids = jnp.array([[5, 6, 0, 7, 8, 9, 0, 10]], dtype=jnp.int32)
  doc_ids, doc_pos = make_doc_ids_and_positions(ids, eos_token_id=0)
  np.testing.assert_array_equal(np.array(doc_ids[0]), [0, 0, 0, 1, 1, 1, 1, 2])
  np.testing.assert_array_equal(np.array(doc_pos[0]), [0, 1, 2, 0, 1, 2, 3, 0])


def test_v3_attn_xsa_modes():
  from yam.loom_v3 import _apply_attn_xsa

  # 4:1 GQA: H_q=4, H_kv=1, W=3, d_h=4
  # Token 0: positive self-echo (+2*v_hat + u_perp)
  # Token 1: negative wipe-out (-2*v_hat + u_perp)
  # Token 2: zero self-value vector (NaN safety check)
  v_self = jnp.array([[[[3.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]])
  y = jnp.broadcast_to(
      jnp.array([[[[2.0, 1.5, -0.5, 0.0], [1.0, -2.0, 0.5, 0.0], [0.7, -0.3, 0.2, 0.1]]]]),
      (1, 4, 3, 4),
  )

  y_none = _apply_attn_xsa(y, v_self, "none")
  y_xsa = _apply_attn_xsa(y, v_self, "xsa")
  y_relu = _apply_attn_xsa(y, v_self, "xsa_relu")

  np.testing.assert_allclose(np.array(y_none), np.array(y), atol=1e-6)
  # Token 0 (positive echo): both xsa and xsa_relu strip the +2.0 component along e_0!
  np.testing.assert_allclose(np.array(y_xsa[0, :, 0]), np.broadcast_to([0.0, 1.5, -0.5, 0.0], (4, 4)), atol=1e-5)
  np.testing.assert_allclose(np.array(y_relu[0, :, 0]), np.broadcast_to([0.0, 1.5, -0.5, 0.0], (4, 4)), atol=1e-5)
  # Token 1 (negative wipe-out): vanilla xsa kills -2.0 along e_1, while xsa_relu preserves it!
  np.testing.assert_allclose(np.array(y_xsa[0, :, 1]), np.broadcast_to([1.0, 0.0, 0.5, 0.0], (4, 4)), atol=1e-5)
  np.testing.assert_allclose(np.array(y_relu[0, :, 1]), np.broadcast_to([1.0, -2.0, 0.5, 0.0], (4, 4)), atol=1e-5)
  # Token 2 (zero v_self): strictly finite & untouched
  assert jnp.all(jnp.isfinite(y_xsa)) and jnp.all(jnp.isfinite(y_relu))
  np.testing.assert_allclose(np.array(y_relu[0, :, 2]), np.array(y[0, :, 2]), atol=1e-5)


def test_v3_swiglu_per_branch_softcap():
  from yam.loom_v3 import SwiGLUFFNCoreV3

  assert LoomYAMv3Config.small_100m().ffn_act_cap == 8.0
  cfg_cap = LoomYAMv3Config.tiny_test(ffn_act_cap=8.0, dtype_str="float32")
  cfg_uncap = LoomYAMv3Config.tiny_test(ffn_act_cap=0.0, dtype_str="float32")
  mod_cap = SwiGLUFFNCoreV3(cfg_cap, write_m=False)
  mod_uncap = SwiGLUFFNCoreV3(cfg_uncap, write_m=False)

  x = jax.random.normal(jax.random.PRNGKey(3), (1, 4, cfg_cap.d_model), dtype=jnp.float32)
  params = mod_cap.init(jax.random.PRNGKey(4), x)["params"]
  # Crank aligned w_gate == w_up 100x to simulate worst-case SwiGLU outlier spikes without sign cancellation!
  params["w_gate"]["kernel"] = params["w_gate"]["kernel"] * 100.0
  params["w_up"]["kernel"] = params["w_gate"]["kernel"]
  params["w_down"]["kernel"] = jnp.ones_like(params["w_down"]["kernel"]) / cfg_cap.d_ff

  dx_cap, _ = mod_cap.apply({"params": params}, x)
  dx_uncap, _ = mod_uncap.apply({"params": params}, x)
  # Per-branch cap=8.0 bounds |h_gate| < 8 and |h_up| < 8 -> |silu(h_gate) * h_up| < 64.0!
  assert float(jnp.max(jnp.abs(dx_cap))) < 64.0
  assert float(jnp.max(jnp.abs(dx_uncap))) > 1000.0

  # Verify gradients remain finite under extreme pre-cap activations
  grads = jax.grad(lambda p: jnp.sum(mod_cap.apply({"params": p}, x)[0] ** 2))(params)
  for leaf in jax.tree.leaves(grads):
    assert jnp.all(jnp.isfinite(leaf))


def test_v3_forward_and_custom_vjp_gradient_parity():
  # Use K=2 loop schedule (7 exec trunk blocks + 4 YOCO Coda) for fast CPU XLA compile
  cfg = LoomYAMv3Config.tiny_test(
      eos_token_id=0,
      donor_embed_dim=32,
      trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
      kv_write_after_exec_blocks=(0, 2, 4, 5, 6, 6),
  )
  model = LoomYAMv3Model(cfg)
  rng = jax.random.PRNGKey(7)
  bsz = 2
  ids = jax.random.randint(rng, (bsz, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  # Inject an <EOS> boundary across chunks to test doc-isolated custom VJP!
  ids = ids.at[0, 10].set(0).at[1, 19].set(0)
  targets = jax.random.randint(jax.random.PRNGKey(8), (bsz, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  e23 = jax.random.normal(jax.random.PRNGKey(9), (bsz, cfg.seq_len, cfg.external_engram_dim_23))
  e2 = jax.random.normal(jax.random.PRNGKey(10), (bsz, cfg.seq_len, cfg.external_engram_dim_2))
  donor = jax.random.normal(jax.random.PRNGKey(11), (bsz, cfg.seq_len, cfg.donor_embed_dim))

  params = model.init(
      jax.random.PRNGKey(0), ids, engram_23=e23, engram_2=e2, donor_embed=donor
  )["params"]
  params = init_coupled_v3_params(params, cfg)

  @jax.jit
  def _vg_cvjp(p):
    return jax.value_and_grad(
        lambda q: model.apply(
            {"params": q}, ids, targets=targets, engram_23=e23, engram_2=e2,
            donor_embed=donor, use_custom_vjp=True,
        )
    )(p)

  @jax.jit
  def _vg_ref(p):
    return jax.value_and_grad(
        lambda q: model.apply(
            {"params": q}, ids, targets=targets, engram_23=e23, engram_2=e2,
            donor_embed=donor, use_custom_vjp=False,
        )
    )(p)

  loss_cvjp, grads_cvjp = _vg_cvjp(params)
  loss_ref, grads_ref = _vg_ref(params)

  assert jnp.isfinite(loss_cvjp)
  np.testing.assert_allclose(float(loss_cvjp), float(loss_ref), rtol=1e-5, atol=1e-5)

  max_abs = 0.0
  for g1, g2 in zip(jax.tree.leaves(grads_cvjp), jax.tree.leaves(grads_ref)):
    assert jnp.all(jnp.isfinite(g1)), "Non-finite gradient in custom VJP!"
    max_abs = max(max_abs, float(jnp.max(jnp.abs(g1 - g2))))
  assert max_abs < 1e-4, f"Custom VJP vs autodiff grad mismatch: max_abs={max_abs}"


def test_v3_exact_document_boundary_isolation():
  """Corrupting Document 0 must produce ZERO change in Document 1 logits across chunks (K=4!)."""
  cfg = LoomYAMv3Config.tiny_test(eos_token_id=0, donor_embed_dim=32)
  model = LoomYAMv3Model(cfg)
  # Pack [doc_0 (10 tok), EOS (pos 10), doc_1 (21 tok spanning chunks 1, 2, 3)]
  doc_b = jax.random.randint(jax.random.PRNGKey(101), (1, 21), 1, cfg.vocab_size, dtype=jnp.int32)
  doc_a1 = jax.random.randint(jax.random.PRNGKey(102), (1, 10), 1, cfg.vocab_size, dtype=jnp.int32)
  doc_a2 = jax.random.randint(jax.random.PRNGKey(103), (1, 10), 1, cfg.vocab_size, dtype=jnp.int32)
  eos = jnp.zeros((1, 1), dtype=jnp.int32)
  ids1 = jnp.concatenate([doc_a1, eos, doc_b], axis=1)
  ids2 = jnp.concatenate([doc_a2, eos, doc_b], axis=1)

  e23_b = jax.random.normal(jax.random.PRNGKey(104), (1, 21, cfg.external_engram_dim_23))
  e2_b = jax.random.normal(jax.random.PRNGKey(105), (1, 21, cfg.external_engram_dim_2))
  don_b = jax.random.normal(jax.random.PRNGKey(106), (1, 21, cfg.donor_embed_dim))
  e23_1 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(107), (1, 11, cfg.external_engram_dim_23)), e23_b], axis=1)
  e23_2 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(108), (1, 11, cfg.external_engram_dim_23)), e23_b], axis=1)
  e2_1 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(109), (1, 11, cfg.external_engram_dim_2)), e2_b], axis=1)
  e2_2 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(110), (1, 11, cfg.external_engram_dim_2)), e2_b], axis=1)
  don_1 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(111), (1, 11, cfg.donor_embed_dim)), don_b], axis=1)
  don_2 = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(112), (1, 11, cfg.donor_embed_dim)), don_b], axis=1)

  params = model.init(
      jax.random.PRNGKey(0), ids1, engram_23=e23_1, engram_2=e2_1, donor_embed=don_1
  )["params"]
  # Activate non-zero Engram & donor weights so conv/engram leakage would show up if buggy!
  params["donor_proj"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(201), params["donor_proj"]["kernel"].shape
  ) * 0.05
  params["trunk"]["ext_engram"]["w_v23"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(202), params["trunk"]["ext_engram"]["w_v23"]["kernel"].shape
  ) * 0.05
  params["trunk"]["ext_engram"]["w_v2"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(203), params["trunk"]["ext_engram"]["w_v2"]["kernel"].shape
  ) * 0.05
  # Non-identity 4-tap convs to stress-test cross-doc conv masking!
  for k_path in ("conv_k_loc", "conv_v_loc"):
    params["trunk"]["trunk_cores"][k_path] = (
        params["trunk"]["trunk_cores"][k_path] + 0.2
    )
  params["trunk"]["ext_engram"]["conv_engram"] = (
      params["trunk"]["ext_engram"]["conv_engram"] + 0.2
  )

  @jax.jit
  def _fwd(p, ids, e23, e2, don):
    return model.apply({"params": p}, ids, engram_23=e23, engram_2=e2, donor_embed=don)

  logits1 = _fwd(params, ids1, e23_1, e2_1, don_1)
  logits2 = _fwd(params, ids2, e23_2, e2_2, don_2)

  # Document 0 (0..9) MUST differ, Document 1 (11..31) MUST be identically isolated!
  diff_doc0 = float(jnp.max(jnp.abs(logits1[:, :10] - logits2[:, :10])))
  diff_doc1 = float(jnp.max(jnp.abs(logits1[:, 11:] - logits2[:, 11:])))
  assert diff_doc0 > 1e-2, f"Expected Doc 0 logits to differ, got {diff_doc0}"
  assert diff_doc1 < 1e-5, f"Document-Boundary Isolation leaked into Doc 1! max_diff={diff_doc1}"

  # Cross-doc loss masking: changing target at EOS slot (pos 10 -> Doc 1 first token) must NOT change loss!
  @jax.jit
  def _loss(p, ids, tgt, e23, e2, don):
    return model.apply({"params": p}, ids, targets=tgt, engram_23=e23, engram_2=e2, donor_embed=don)

  tgt1 = jnp.roll(ids1, -1, axis=1)
  tgt2 = tgt1.at[0, 10].set((tgt1[0, 10] + 17) % cfg.vocab_size)
  l1 = float(_loss(params, ids1, tgt1, e23_1, e2_1, don_1))
  l2 = float(_loss(params, ids1, tgt2, e23_1, e2_1, don_1))
  assert abs(l1 - l2) < 1e-6, f"EOS->Doc1[0] cross-doc target leaked into loss! |{l1} - {l2}|"


def test_v3_coupled_pass_init_and_small_100m_budget():
  from yam.loom_v3 import _classify_v3_param_path

  # 1. Verify coupled pass init shares w_ctrl_down across passes 1..4 of B1, B2, B3
  tiny_cfg = LoomYAMv3Config.tiny_test()
  model = LoomYAMv3Model(tiny_cfg)
  dummy = jnp.zeros((1, tiny_cfg.seq_len), dtype=jnp.int32)
  params = init_coupled_v3_params(model.init(jax.random.PRNGKey(0), dummy)["params"], tiny_cfg)
  w_down = params["trunk"]["exec_ctrls"]["attn_ports"]["w_ctrl_down"]["kernel"]
  # Physical block B1 executes at exec indices 1, 4, 7, 10
  for e in (4, 7, 10):
    np.testing.assert_array_equal(np.array(w_down[1]), np.array(w_down[e]))

  # 2. Fast eval_shape parameter & KV-cache audit of Kaggle v5e `small_100m` preset!
  cfg100 = LoomYAMv3Config.small_100m(vocab_size=16_384, tie_embeddings=False, donor_embed_dim=2048)
  m100 = LoomYAMv3Model(cfg100)
  shapes = jax.eval_shape(
      m100.init,
      jax.random.PRNGKey(0),
      jax.ShapeDtypeStruct((1, cfg100.seq_len), jnp.int32),
      engram_23=jax.ShapeDtypeStruct((1, cfg100.seq_len, cfg100.external_engram_dim_23), cfg100.dtype),
      engram_2=jax.ShapeDtypeStruct((1, cfg100.seq_len, cfg100.external_engram_dim_2), cfg100.dtype),
      donor_embed=jax.ShapeDtypeStruct((1, cfg100.seq_len, cfg100.donor_embed_dim), cfg100.dtype),
  )["params"]
  counts = count_v3_parameters(shapes)
  assert cfg100.n_physical_layers == 12
  assert cfg100.n_exec_layers == 30
  assert cfg100.loom_d_k == 16
  assert cfg100.n_kv_heads == 2
  assert cfg100.n_global_kv_heads == 1
  assert cfg100.n_global_kv_groups == 6
  assert cfg100.coda_kv_group_of_layer == (4, 4, 5, 5)
  assert cfg100.global_kv_bytes_per_token_bf16 == 3072  # 6 groups x 1 H_kv_glob x 128 x 2 x 2B
  assert 70_000_000 < counts["total"] < 140_000_000, f"Unexpected small_100m param count: {counts}"
  assert counts["exec_ctrls_per_pass"] / counts["total"] < 0.12

  # 3. Verify layout-invariant Muon vs AdamW classification (safe under nn.vmap stacking!)
  cls_map = {
      "/".join(str(getattr(p, "key", p)) for p in path): _classify_v3_param_path(path, leaf)
      for path, leaf in jax.tree_util.tree_leaves_with_path(shapes)
  }
  for must_adamw in (
      "tok_emb/embedding",
      "coda/lm_head/kernel",
      "trunk/exec_ctrls/post_mamba_x",
      "trunk/exec_ctrls/post_attn_m",
      "coda/coda_layer_0/post_attn_x",
      "trunk/trunk_cores/attn_sink",
      "coda/coda_layer_0/attn_sink",
      "trunk/trunk_cores/q_m_scale_logit",
      "trunk/glob_kv_writers/k_m_scale_logit",
      "trunk/exec_ctrls/mshift/shift_gate/bias",
      "trunk/exec_ctrls/attn_ports/static_gate_logits",
      "trunk/exec_ctrls/attn_ports/static_ports",
  ):
    assert cls_map[must_adamw] == "adamw_no_wd", f"{must_adamw} got {cls_map[must_adamw]}"
  for k_path, grp in cls_map.items():
    if grp == "muon":
      assert k_path.endswith("/kernel") and "lm_head" not in k_path, f"Non-kernel {k_path} got muon!"

  # 4. Verify coda_rope=False rejects overlapping coda_kv_group_of_layer with Trunk blocks (SWA/Global Q parity)
  try:
    LoomYAMv3Config.tiny_test(
        coda_rope=False,
        trunk_kv_group_of_block=(0, 1, 2, 3),
        coda_kv_group_of_layer=(3, 3, 5, 5),
    )
    raise AssertionError("Expected ValueError when coda_rope=False overlaps coda_kv_group_of_layer with Trunk")
  except ValueError:
    pass

  # 5. Verify coda_rope=True vs False leaves Trunk global keys g0..g3 bit-exact identical while changing g4, g5
  from yam.loom_v3 import _loom_v3_trunk_fwd

  cfg_r1 = LoomYAMv3Config.tiny_test(coda_rope=True)
  cfg_r0 = LoomYAMv3Config.tiny_test(coda_rope=False)
  ids = jax.random.randint(jax.random.PRNGKey(77), (1, cfg_r1.seq_len), 1, cfg_r1.vocab_size, dtype=jnp.int32)
  doc_ids, doc_pos = make_doc_ids_and_positions(ids, cfg_r1.eos_token_id)
  p_r1 = LoomYAMv3Model(cfg_r1).init(jax.random.PRNGKey(1), ids)["params"]
  tok_e = p_r1["tok_emb"]["embedding"][ids].astype(cfg_r1.dtype)
  w = cfg_r1.chunk_size
  m_c = cfg_r1.seq_len // w
  tok_c = tok_e.reshape(1, m_c, w, cfg_r1.d_model).swapaxes(0, 1)
  doc_c = doc_ids.reshape(1, m_c, w).swapaxes(0, 1)
  pos_c = doc_pos.reshape(1, m_c, w).swapaxes(0, 1)
  e23_c = jnp.zeros((m_c, 1, w, cfg_r1.external_engram_dim_23), dtype=cfg_r1.dtype)
  e2_c = jnp.zeros((m_c, 1, w, cfg_r1.external_engram_dim_2), dtype=cfg_r1.dtype)
  (_, _, k_buf_r1, _), _ = _loom_v3_trunk_fwd(p_r1["trunk"], tok_c, e23_c, e2_c, doc_c, pos_c, doc_ids, cfg_r1)
  (_, _, k_buf_r0, _), _ = _loom_v3_trunk_fwd(p_r1["trunk"], tok_c, e23_c, e2_c, doc_c, pos_c, doc_ids, cfg_r0)
  np.testing.assert_array_equal(np.array(k_buf_r1[:, :4]), np.array(k_buf_r0[:, :4]))
  assert float(jnp.max(jnp.abs(k_buf_r1[:, 4:] - k_buf_r0[:, 4:]))) > 1e-4


def test_v3_train_step_and_stream_stability():
  cfg = LoomYAMv3Config.tiny_test(eos_token_id=0)
  tcfg = TrainConfig(
      muon_lr=3e-3,
      adamw_lr=3e-3,
      warmup_steps=1,
      total_steps=5,
      grad_accum_steps=2,
  )
  model, tx, params, opt_state = create_v3_train_state(jax.random.PRNGKey(42), cfg, tcfg)
  step_fn = make_v3_train_step(model, tx, tcfg)

  ids = jax.random.randint(jax.random.PRNGKey(99), (4, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  ids = ids.at[:, 15].set(0)
  targets = jnp.roll(ids, -1, axis=1)
  batch = {
      "input_ids": ids,
      "targets": targets,
      "engram_23": jnp.zeros((4, cfg.seq_len, cfg.external_engram_dim_23), dtype=cfg.dtype),
      "engram_2": jnp.zeros((4, cfg.seq_len, cfg.external_engram_dim_2), dtype=cfg.dtype),
  }

  losses = []
  for _ in range(3):
    params, opt_state, metrics = step_fn(params, opt_state, batch)
    assert jnp.isfinite(metrics["loss"]) and jnp.isfinite(metrics["grad_norm"])
    losses.append(float(metrics["loss"]))
  assert losses[-1] < losses[0], f"Expected loss to decrease over 3 steps, got {losses}"


def test_v3_tpu_splash_and_mamba3_chunk_parity():
  """Verify end-to-end TPU Splash Attention (Trunk 4-slot GQA + Coda full-seq MQA + SegmentIds + sinks),
  double-remat removal, BF16 M-stream carry, and Mamba-3 C=32 vs C=64 mathematical parity."""
  from yam.loom_v3 import Mamba3MixerV3

  # 1. Standalone Mamba-3 SSD chunk_size=32 vs 64 exact parity with doc boundaries!
  cfg_m32 = LoomYAMv3Config.tiny_test(
      seq_len=128, chunk_size=128, d_model=64, head_dim=32, mamba3_headdim=32,
      mamba3_d_state=16, mamba3_mimo_rank=2, mamba3_chunk_size=32, dtype_str="float32",
  )
  cfg_m64 = LoomYAMv3Config.tiny_test(
      seq_len=128, chunk_size=128, d_model=64, head_dim=32, mamba3_headdim=32,
      mamba3_d_state=16, mamba3_mimo_rank=2, mamba3_chunk_size=64, dtype_str="float32",
  )
  m32 = Mamba3MixerV3(cfg_m32.to_mamba_yam_cfg())
  m64 = Mamba3MixerV3(cfg_m64.to_mamba_yam_cfg())
  u = jax.random.normal(jax.random.PRNGKey(11), (2, 128, 64), dtype=jnp.float32)
  docs = jnp.array([[0] * 45 + [1] * 50 + [2] * 33, [0] * 128], dtype=jnp.int32)
  prev_doc = jnp.array([0, -1], dtype=jnp.int32)
  m_params = m32.init(jax.random.PRNGKey(12), u, None, docs, prev_doc, method=Mamba3MixerV3.forward_chunk_doc)["params"]
  y32, st32 = m32.apply({"params": m_params}, u, None, docs, prev_doc, method=Mamba3MixerV3.forward_chunk_doc)
  y64, st64 = m64.apply({"params": m_params}, u, None, docs, prev_doc, method=Mamba3MixerV3.forward_chunk_doc)
  assert float(jnp.max(jnp.abs(y32 - y64))) < 1e-4, f"Mamba-3 C=32 vs C=64 mismatch: {jnp.max(jnp.abs(y32 - y64))}"
  assert float(jnp.max(jnp.abs(st32.ssm_state - st64.ssm_state))) < 1e-4

  # 2. Full-model end-to-end Splash (interpret=True) vs Naive parity at head_dim=128, W=128, T=256 (M=2 chunks)!
  shared_kw = dict(
      vocab_size=128,
      seq_len=256,
      chunk_size=128,
      d_model=128,
      d_ff=128,
      n_trunk_blocks=2,
      trunk_block_schedule=(0, 1, 1),
      n_coda_layers=2,
      n_global_kv_groups=3,
      trunk_kv_group_of_block=(0, 1),
      kv_write_after_exec_blocks=(0, 1, 2),
      coda_kv_group_of_layer=(2, 2),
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
      use_external_engram=False,
      eos_token_id=0,
      dtype_str="bfloat16",
      m_stream_dtype="bfloat16",
  )
  cfg_splash = LoomYAMv3Config(**shared_kw, attn_backend="splash", splash_interpret=True, remat_trunk_blocks="auto")
  cfg_naive = LoomYAMv3Config(**shared_kw, attn_backend="naive", remat_trunk_blocks="always")
  assert cfg_splash.trunk_uses_splash and cfg_splash.coda_uses_splash
  assert not cfg_splash.should_remat_trunk_blocks
  assert cfg_naive.should_remat_trunk_blocks

  m_splash = LoomYAMv3Model(cfg_splash)
  m_naive = LoomYAMv3Model(cfg_naive)
  ids = jax.random.randint(jax.random.PRNGKey(21), (2, 256), 1, 128, dtype=jnp.int32)
  ids = ids.at[0, 60].set(0).at[0, 160].set(0).at[1, 127].set(0)
  targets = jnp.roll(ids, -1, axis=1)
  params = m_splash.init(jax.random.PRNGKey(22), ids)["params"]

  @jax.jit
  def _vg_splash(p):
    return jax.value_and_grad(lambda q: m_splash.apply({"params": q}, ids, targets=targets))(p)

  @jax.jit
  def _vg_naive(p):
    return jax.value_and_grad(lambda q: m_naive.apply({"params": q}, ids, targets=targets))(p)

  l_s, g_s = _vg_splash(params)
  l_n, g_n = _vg_naive(params)
  assert jnp.isfinite(l_s) and abs(float(l_s) - float(l_n)) < 2e-2, f"Splash vs Naive loss diff: {l_s} vs {l_n}"

  for path, leaf_s in jax.tree_util.tree_leaves_with_path(g_s):
    assert jnp.all(jnp.isfinite(leaf_s)), f"Non-finite Splash grad at {path}"
  # Verify attention sink gradients match closely between native Splash sinks and LSE-sink reference!
  for label, gs_arr, gn_arr in [
      ("trunk_sink", g_s["trunk"]["trunk_cores"]["attn_sink"], g_n["trunk"]["trunk_cores"]["attn_sink"]),
      ("coda0_sink", g_s["coda"]["coda_layer_0"]["attn_sink"], g_n["coda"]["coda_layer_0"]["attn_sink"]),
  ]:
    rel = float(jnp.linalg.norm(gs_arr - gn_arr) / (jnp.linalg.norm(gn_arr) + 1e-6))
    assert rel < 0.05, f"Splash vs Naive {label} grad rel_err={rel:.4f}"

  # 3. Document-boundary zero-leakage under Splash Attention across chunks!
  ids_corrupt = ids.at[0, :60].set((ids[0, :60] % 120) + 1)
  logits_1 = jax.jit(lambda p, x: m_splash.apply({"params": p}, x))(params, ids)
  logits_2 = jax.jit(lambda p, x: m_splash.apply({"params": p}, x))(params, ids_corrupt)
  assert float(jnp.max(jnp.abs(logits_1[0, :60] - logits_2[0, :60]))) > 1e-2
  assert float(jnp.max(jnp.abs(logits_1[0, 61:] - logits_2[0, 61:]))) == 0.0

