"""Verification tests for Soft-MTP + KVShare MTP-1 head and single-run Kaggle A/B notebook."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from yam.config import YAMConfig
from yam.model import (
    CodaAndHead,
    MTPHead,
    YAMModel,
    _run_trunk_reference,
    _split_tn_and_chunk_inputs,
    chunked_linear_cross_entropy,
    count_parameters,
    decode_step,
    draft_mtp_step,
    eval_loss_chunked,
    init_decode_cache,
    value_and_grad_with_kv_diag,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
AB_NB_PATH = REPO_ROOT / "notebooks" / "yam_mtp_ab_kaggle_tpu_v5e8.ipynb"


def _activate_zero_init(params):
  """Make zero-initialized leaves non-zero so every path has non-trivial gradients."""
  p = jax.tree.map(lambda x: x, params)
  if "tn_gram" in p:
    p["tn_gram"]["m_v"] = 0.05 * jax.random.normal(
        jax.random.PRNGKey(11), p["tn_gram"]["m_v"].shape, dtype=jnp.float32
    )
  return p


def test_chunked_lce_with_token_mask_matches_naive():
  """Masked chunked linear+CE must match naive masked log_softmax in fwd and bwd."""
  k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(202), 4)
  h = jax.random.normal(k1, (2, 32, 64), dtype=jnp.float32)
  w = jax.random.normal(k2, (256, 64), dtype=jnp.float32) * 0.05
  targets = jax.random.randint(k3, (2, 32), 0, 256)
  # Mask out the last token (MTP-1 pattern) plus a few random tokens
  mask = (jnp.arange(32) < 31).astype(jnp.float32)[None, :] * (
      jax.random.uniform(k4, (2, 32)) > 0.1
  ).astype(jnp.float32)

  def naive_masked(h_in, w_in):
    logits = jnp.einsum("btd,vd->btv", h_in, w_in)
    lp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
    return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)

  l_ref, (dh_ref, dw_ref) = jax.value_and_grad(naive_masked, argnums=(0, 1))(h, w)
  l_chk, (dh_chk, dw_chk) = jax.value_and_grad(
      lambda hh, ww: chunked_linear_cross_entropy(hh, ww, targets, chunk_size=8, token_mask=mask),
      argnums=(0, 1),
  )(h, w)

  assert float(jnp.abs(l_ref - l_chk)) < 1e-5
  assert float(jnp.max(jnp.abs(dh_ref - dh_chk))) < 1e-5
  assert float(jnp.max(jnp.abs(dw_ref - dw_chk))) < 1e-5
  # Verify masked-out final token gets strictly zero gradient into h!
  assert float(jnp.max(jnp.abs(dh_chk[:, -1, :]))) == 0.0


def test_mtp_head_strict_causality_kvshare_and_swa():
  """Perturbing positions >= t_cut must have zero effect on MTPHead outputs at < t_cut."""
  k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.PRNGKey(7), 7)

  # 1. Default KVShare mode: drops W_K, W_V, conv_k, conv_v, k_loc_norm
  cfg_kv = YAMConfig.tiny_for_test(use_mtp=True, mtp_kv_share=True, dtype_str="float32")
  mtp_kv = MTPHead(cfg_kv)
  h = jax.random.normal(k1, (2, cfg_kv.seq_len, cfg_kv.d_model))
  e = jax.random.normal(k2, (2, cfg_kv.seq_len, cfg_kv.d_model))
  kl = jax.random.normal(k3, (2, cfg_kv.n_kv_heads, cfg_kv.seq_len, cfg_kv.head_dim))
  vl = jax.random.normal(k4, (2, cfg_kv.n_kv_heads, cfg_kv.seq_len, cfg_kv.head_dim))
  kg = jax.random.normal(k5, (2, cfg_kv.n_kv_heads, cfg_kv.seq_len, cfg_kv.head_dim))
  vg = jax.random.normal(k6, (2, cfg_kv.n_kv_heads, cfg_kv.seq_len, cfg_kv.head_dim))
  params_kv = mtp_kv.init(k7, h, e, kl, vl, kg, vg)["params"]

  attn_keys = set(params_kv["attn"].keys())
  assert {"w_q", "w_o", "w_gate", "q_norm"} == attn_keys, f"Unexpected KVShare keys: {attn_keys}"

  y1 = mtp_kv.apply({"params": params_kv}, h, e, kl, vl, kg, vg)
  t_cut = cfg_kv.seq_len // 2 + 3
  y2 = mtp_kv.apply(
      {"params": params_kv},
      h.at[:, t_cut:, :].add(5.0),
      e.at[:, t_cut:, :].add(-5.0),
      kl.at[:, :, t_cut:, :].add(3.0),
      vl.at[:, :, t_cut:, :].add(-3.0),
      kg.at[:, :, t_cut:, :].add(4.0),
      vg.at[:, :, t_cut:, :].add(-4.0),
  )
  assert float(jnp.max(jnp.abs(y1[:, :t_cut, :] - y2[:, :t_cut, :]))) < 1e-6
  assert float(jnp.max(jnp.abs(y1[:, t_cut:, :] - y2[:, t_cut:, :]))) > 1e-3

  # 2. Optional non-KVShare SWA-only fallback
  cfg_swa = YAMConfig.tiny_for_test(use_mtp=True, mtp_kv_share=False, dtype_str="float32")
  mtp_swa = MTPHead(cfg_swa)
  params_swa = mtp_swa.init(k7, h, e)["params"]
  assert "w_k_loc" in params_swa["attn"] and "w_v_loc" in params_swa["attn"]
  assert sum(x.size for x in jax.tree.leaves(params_kv)) < sum(
      x.size for x in jax.tree.leaves(params_swa)
  )

  ys1 = mtp_swa.apply({"params": params_swa}, h, e)
  ys2 = mtp_swa.apply(
      {"params": params_swa}, h.at[:, t_cut:, :].add(5.0), e.at[:, t_cut:, :].add(-5.0)
  )
  assert float(jnp.max(jnp.abs(ys1[:, :t_cut, :] - ys2[:, :t_cut, :]))) < 1e-6
  assert float(jnp.max(jnp.abs(ys1[:, t_cut:, :] - ys2[:, t_cut:, :]))) > 1e-3


def test_kvshare_mtp_decode_matches_training_exact():
  """Zero-extra-KV-cache `draft_mtp_step` must match training `MTPHead` at every token t."""
  cfg = YAMConfig.tiny_for_test(
      use_mtp=True, mtp_kv_share=True, use_soft_mtp=True, dtype_str="float32"
  )
  tokens = jax.random.randint(jax.random.PRNGKey(5), (2, cfg.seq_len), 0, cfg.vocab_size)
  targets = jax.random.randint(jax.random.PRNGKey(6), (2, cfg.seq_len), 0, cfg.vocab_size)
  params = _activate_zero_init(YAMModel(cfg).init(jax.random.PRNGKey(42), tokens)["params"])

  # 1. Training forward pass through trunk -> coda_with_last_kv -> MTPHead
  tok_c, tnk_c, tnv_c, tnk_cd, tnv_cd, emb_tbl = _split_tn_and_chunk_inputs(
      params["embed"], params["tn_gram"], tokens, cfg
  )
  all_bs, k_buf, v_buf = _run_trunk_reference(params["trunk"], tok_c, tnk_c, tnv_c, cfg)
  bs_full = all_bs.transpose(1, 2, 0, 3, 4).reshape(
      cfg.n_kv_sources, tokens.shape[0], cfg.seq_len, cfg.d_model
  )
  h_final, k_loc_last, v_loc_last = CodaAndHead(cfg, parent=None).apply(
      {"params": params["coda"]},
      bs_full,
      k_buf[:, cfg.n_write_attn_layers :],
      v_buf[:, cfg.n_write_attn_layers :],
      tnk_cd,
      tnv_cd,
      method=CodaAndHead.forward_hidden_with_last_kv,
  )
  h_mtp_train = MTPHead(cfg, parent=None).apply(
      {"params": params["mtp"]},
      h_final,
      emb_tbl[targets],
      k_loc_last,
      v_loc_last,
      k_buf[:, -1],
      v_buf[:, -1],
  )
  logits_mtp_train = jnp.einsum("btd,vd->btv", h_mtp_train, emb_tbl)

  # 2. Single-token FlashTPA decode + zero-extra-cache KVShare draft_mtp_step
  cache = init_decode_cache(tokens.shape[0], cfg.seq_len, cfg)
  draft_logits_steps = []
  for t in range(cfg.seq_len):
    _, cache, h_final_t = decode_step(
        params, tokens[:, t : t + 1], cache, cfg, return_hidden=True
    )
    mtp_logits_t = draft_mtp_step(params, h_final_t, targets[:, t : t + 1], cache, cfg)
    draft_logits_steps.append(mtp_logits_t)
  logits_mtp_decode = jnp.concatenate(draft_logits_steps, axis=1)

  max_diff = float(jnp.max(jnp.abs(logits_mtp_train - logits_mtp_decode)))
  assert max_diff < 1e-4, f"KVShare MTP train vs decode mismatch: max_diff={max_diff:.3e}"


def test_kvshare_mtp_splash_matches_einsum():
  """KVShareQueryAttention must produce identical outputs under Splash and online_einsum."""
  common = dict(
      vocab_size=128,
      seq_len=256,
      chunk_size=128,  # Matches TPU Splash NUM_LANES = 128
      d_model=128,
      n_layers=2,
      n_blocks=2,
      use_mamba3_first_layer=False,  # Minimal 1L/block Splash check
      n_heads=4,
      n_kv_heads=1,
      head_dim=128,
      rope_fraction=0.25,
      d_ff=128,
      tpa_rank_k=2,
      tpa_rank_v=2,
      use_tn_gram=False,
      use_mtp=True,
      mtp_kv_share=True,
      dtype_str="float32",
  )
  cfg_e = YAMConfig(**common, attn_backend="online_einsum")
  cfg_s = YAMConfig(**common, attn_backend="splash", splash_interpret=True)
  k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.PRNGKey(99), 7)
  h = jax.random.normal(k1, (1, cfg_e.seq_len, cfg_e.d_model))
  e = jax.random.normal(k2, (1, cfg_e.seq_len, cfg_e.d_model))
  kl = jax.random.normal(k3, (1, cfg_e.n_kv_heads, cfg_e.seq_len, cfg_e.head_dim))
  vl = jax.random.normal(k4, (1, cfg_e.n_kv_heads, cfg_e.seq_len, cfg_e.head_dim))
  kg = jax.random.normal(k5, (1, cfg_e.n_kv_heads, cfg_e.seq_len, cfg_e.head_dim))
  vg = jax.random.normal(k6, (1, cfg_e.n_kv_heads, cfg_e.seq_len, cfg_e.head_dim))

  params = MTPHead(cfg_e).init(k7, h, e, kl, vl, kg, vg)["params"]
  y_e = MTPHead(cfg_e).apply({"params": params}, h, e, kl, vl, kg, vg)
  y_s = MTPHead(cfg_s).apply({"params": params}, h, e, kl, vl, kg, vg)
  max_diff = float(jnp.max(jnp.abs(y_e - y_s)))
  assert max_diff < 1e-4, f"KVShare Splash vs einsum mismatch: max_diff={max_diff:.3e}"


def test_soft_mtp_exact_kl_gradient_recovery():
  """Soft-MTP straight-through routing must recover exact KL self-distillation gradients.

  Verifies arXiv:2610.38331v2 Theorem / Algorithm 1 on untied & tied heads:
    - Forward `ntp_loss` and `mtp_loss` are identical to hard-target MTP.
    - All trunk, coda (except lm_head), tn_gram, mtp, and input embed params receive the
      EXACT gradient of `L_ntp + lambda * KL(sg(p_ntp[t+1]) || p_mtp[t])`.
    - Shared output projection `lm_head` continues receiving cross-entropy gradients
      `d(L_ntp + lambda * L_mtp_hard) / dW`.
  """
  cfg_soft = YAMConfig.tiny_for_test(
      use_mtp=True,
      mtp_loss_weight=0.3,
      use_soft_mtp=True,
      mtp_kv_share=True,
      tie_embeddings=False,
      remat_coda_layers=True,
      dtype_str="float32",
  )
  cfg_hard = YAMConfig.tiny_for_test(
      use_mtp=True,
      mtp_loss_weight=0.3,
      use_soft_mtp=False,
      mtp_kv_share=True,
      tie_embeddings=False,
      remat_coda_layers=True,
      dtype_str="float32",
  )
  tokens = jax.random.randint(jax.random.PRNGKey(21), (2, cfg_soft.seq_len), 0, cfg_soft.vocab_size)
  targets = jax.random.randint(jax.random.PRNGKey(22), (2, cfg_soft.seq_len), 0, cfg_soft.vocab_size)
  params = _activate_zero_init(YAMModel(cfg_soft).init(jax.random.PRNGKey(42), tokens)["params"])

  loss_soft, grads_soft, kv_soft, (ntp_soft, mtp_soft) = value_and_grad_with_kv_diag(
      params, tokens, targets, cfg_soft, return_aux_losses=True
  )
  loss_hard, grads_hard, _, (ntp_hard, mtp_hard) = value_and_grad_with_kv_diag(
      params, tokens, targets, cfg_hard, return_aux_losses=True
  )

  # 1. Forward values are numerically identical (straight-through term is 0 in forward)
  assert abs(float(ntp_soft - ntp_hard)) < 1e-6
  assert abs(float(mtp_soft - mtp_hard)) < 1e-6
  assert abs(float(loss_soft - loss_hard)) < 1e-6
  assert jnp.all(jnp.isfinite(kv_soft))

  # 2. Independent explicit KL self-distillation reference (materializing full [B, T, V] logits)
  coda_mod = CodaAndHead(cfg_soft, parent=None)
  mtp_mod = MTPHead(cfg_soft, parent=None)

  def _forward_hiddens(p):
    tok_c, tnk_c, tnv_c, tnk_cd, tnv_cd, emb_tbl = _split_tn_and_chunk_inputs(
        p["embed"], p["tn_gram"], tokens, cfg_soft
    )
    all_bs, k_buf, v_buf = _run_trunk_reference(p["trunk"], tok_c, tnk_c, tnv_c, cfg_soft)
    bs_full = all_bs.transpose(1, 2, 0, 3, 4).reshape(
        cfg_soft.n_kv_sources, tokens.shape[0], cfg_soft.seq_len, cfg_soft.d_model
    )
    h_final, k_loc_last, v_loc_last = coda_mod.apply(
        {"params": p["coda"]},
        bs_full,
        k_buf[:, cfg_soft.n_write_attn_layers :],
        v_buf[:, cfg_soft.n_write_attn_layers :],
        tnk_cd,
        tnv_cd,
        method=CodaAndHead.forward_hidden_with_last_kv,
    )
    h_mtp = mtp_mod.apply(
        {"params": p["mtp"]},
        h_final,
        emb_tbl[targets],
        k_loc_last,
        v_loc_last,
        k_buf[:, -1],
        v_buf[:, -1],
    )
    w_out = p["coda"]["lm_head"]["kernel"].T  # [V, d]
    return h_final, h_mtp, w_out

  def explicit_kl_objective(p):
    h_final, h_mtp, w_out = _forward_hiddens(p)
    logits_ntp = jnp.einsum("btd,vd->btv", h_final, w_out)
    lp_ntp = jax.nn.log_softmax(logits_ntp, axis=-1)
    l_ntp = -jnp.mean(jnp.take_along_axis(lp_ntp, targets[..., None], axis=-1)[..., 0])

    # Explicit forward KL(sg(p_ntp[t+1]) || p_mtp[t]) with sg on teacher distribution & W
    p_teacher = jax.lax.stop_gradient(jax.nn.softmax(logits_ntp[:, 1:, :], axis=-1))
    logits_mtp = jnp.einsum("btd,vd->btv", h_mtp[:, :-1, :], jax.lax.stop_gradient(w_out))
    lp_mtp = jax.nn.log_softmax(logits_mtp, axis=-1)
    # Cross-entropy against soft teacher matches KL up to constant H(p_teacher)
    l_kl = -jnp.mean(jnp.sum(p_teacher * lp_mtp, axis=-1))
    return l_ntp + 0.3 * l_kl

  grads_kl_ref = jax.grad(explicit_kl_objective)(params)

  # 3. Every parameter EXCEPT lm_head must match explicit KL self-distillation to < 1e-4!
  for (path, g_ref), (_, g_soft) in zip(
      jax.tree_util.tree_leaves_with_path(grads_kl_ref),
      jax.tree_util.tree_leaves_with_path(grads_soft),
  ):
    keys = [str(getattr(k, "key", k)) for k in path]
    if "lm_head" in keys:
      # Output head W retains exact cross-entropy gradient (same as hard MTP!)
      g_hard_lm = grads_hard["coda"]["lm_head"]["kernel"]
      diff_lm = float(np.max(np.abs(np.asarray(g_hard_lm) - np.asarray(g_soft))))
      assert diff_lm < 1e-5, f"lm_head should keep CE grad, diff={diff_lm:.3e}"
    else:
      diff = float(np.max(np.abs(np.asarray(g_ref) - np.asarray(g_soft))))
      assert diff < 1e-4, f"Soft-MTP KL grad mismatch at {path}: max_diff={diff:.3e}"

  # 4. Confirm Soft-MTP actually changed MTP head gradients vs Hard-MTP (residual canceled!)
  mtp_delta = max(
      float(np.max(np.abs(np.asarray(gs) - np.asarray(gh))))
      for gs, gh in zip(jax.tree.leaves(grads_soft["mtp"]), jax.tree.leaves(grads_hard["mtp"]))
  )
  assert mtp_delta > 1e-3, f"Expected Soft-MTP to cancel residual vs Hard-MTP, got {mtp_delta}"


def test_mtp_matches_naive_autodiff_and_arm_init_parity():
  """Verify Arm A & Arm B share identical initial weights and hard-MTP exact autodiff."""
  cfg_a = YAMConfig.tiny_for_test(use_mtp=False, dtype_str="float32")
  cfg_b = YAMConfig.tiny_for_test(
      use_mtp=True,
      mtp_loss_weight=0.3,
      use_soft_mtp=False,
      mtp_kv_share=True,
      remat_coda_layers=True,
      dtype_str="float32",
  )

  tokens = jax.random.randint(jax.random.PRNGKey(1), (2, cfg_a.seq_len), 0, cfg_a.vocab_size)
  targets = jax.random.randint(jax.random.PRNGKey(2), (2, cfg_a.seq_len), 0, cfg_a.vocab_size)

  params_a = YAMModel(cfg_a).init(jax.random.PRNGKey(42), tokens)["params"]
  params_b = YAMModel(cfg_b).init(jax.random.PRNGKey(42), tokens)["params"]

  # 1. Exact shared-backbone initialization parity between Arm A and Arm B!
  assert "mtp" not in params_a and "mtp" in params_b
  for section in ("embed", "tn_gram", "trunk", "coda"):
    for (p_a, va), (_, vb) in zip(
        jax.tree_util.tree_leaves_with_path(params_a[section]),
        jax.tree_util.tree_leaves_with_path(params_b[section]),
    ):
      assert float(jnp.max(jnp.abs(va - vb))) == 0.0, f"Init mismatch on {section}.{p_a}"

  # Step-0 NTP eval parity
  ev_a = float(eval_loss_chunked(params_a, tokens, targets, cfg_a))
  ev_b = float(eval_loss_chunked(params_b, tokens, targets, cfg_b))
  assert abs(ev_a - ev_b) < 1e-6

  # Parameter breakdown records mtp_head > 0 on Arm B and 0 on Arm A
  ca = count_parameters(params_a)
  cb = count_parameters(params_b)
  assert ca["mtp_head"] == 0 and cb["mtp_head"] > 0
  assert cb["total"] - ca["total"] == cb["mtp_head"]

  # 2. Exact gradient verification vs independent naive reference implementation
  params_b = _activate_zero_init(params_b)
  loss_fast, grads_fast, kv_norms, (ntp_l, mtp_l) = value_and_grad_with_kv_diag(
      params_b, tokens, targets, cfg_b, return_aux_losses=True
  )
  assert abs(float(loss_fast - (ntp_l + 0.3 * mtp_l))) < 1e-5
  assert float(mtp_l) > 0.0 and jnp.all(jnp.isfinite(kv_norms))

  coda_mod = CodaAndHead(cfg_b, parent=None)
  mtp_mod = MTPHead(cfg_b, parent=None)

  def naive_total_loss(p):
    tok_c, tnk_c, tnv_c, tnk_cd, tnv_cd, emb_tbl = _split_tn_and_chunk_inputs(
        p["embed"], p.get("tn_gram", {}), tokens, cfg_b
    )
    all_bs, k_buf, v_buf = _run_trunk_reference(p["trunk"], tok_c, tnk_c, tnv_c, cfg_b)
    bs_full = all_bs.transpose(1, 2, 0, 3, 4).reshape(
        cfg_b.n_kv_sources, tokens.shape[0], cfg_b.seq_len, cfg_b.d_model
    )
    h_final, k_loc_last, v_loc_last = coda_mod.apply(
        {"params": p["coda"]},
        bs_full,
        k_buf[:, cfg_b.n_write_attn_layers :],
        v_buf[:, cfg_b.n_write_attn_layers :],
        tnk_cd,
        tnv_cd,
        method=CodaAndHead.forward_hidden_with_last_kv,
    )
    logits_ntp = jnp.einsum("btd,vd->btv", h_final, emb_tbl)
    lp_ntp = jax.nn.log_softmax(logits_ntp, axis=-1)
    l_ntp = -jnp.mean(jnp.take_along_axis(lp_ntp, targets[..., None], axis=-1)[..., 0])

    next_emb = emb_tbl[targets]
    h_mtp = mtp_mod.apply(
        {"params": p["mtp"]}, h_final, next_emb, k_loc_last, v_loc_last, k_buf[:, -1], v_buf[:, -1]
    )
    logits_mtp = jnp.einsum("btd,vd->btv", h_mtp, emb_tbl)
    lp_mtp = jax.nn.log_softmax(logits_mtp, axis=-1)
    mtp_tgt = targets[:, 1:]
    l_mtp = -jnp.mean(jnp.take_along_axis(lp_mtp[:, :-1, :], mtp_tgt[..., None], axis=-1)[..., 0])
    return l_ntp + 0.3 * l_mtp

  loss_ref, grads_ref = jax.value_and_grad(naive_total_loss)(params_b)
  assert abs(float(loss_ref - loss_fast)) < 1e-4
  for (path, gr), (_, gf) in zip(
      jax.tree_util.tree_leaves_with_path(grads_ref),
      jax.tree_util.tree_leaves_with_path(grads_fast),
  ):
    diff = float(np.max(np.abs(np.asarray(gr) - np.asarray(gf))))
    assert diff < 1e-4, f"MTP grad mismatch at {path}: max_diff={diff:.3e}"


def test_mtp_ab_notebook_structure_and_end_to_end_execution(tmp_path: Path):
  """Parse the generated MTP-1 A/B .ipynb, check Cell 1, and execute both arms standalone."""
  assert AB_NB_PATH.exists(), f"Missing generated A/B notebook at {AB_NB_PATH}"
  nb = json.loads(AB_NB_PATH.read_text(encoding="utf-8"))
  assert nb["nbformat"] == 4
  cells = nb["cells"]
  assert len(cells) >= 12

  first_src = "".join(cells[0]["source"])
  assert cells[0]["cell_type"] == "code"
  for key in (
      "MODEL_PRESET",
      "QUICK_TINY_TEST",
      "MTP_LOSS_WEIGHT",
      "USE_SOFT_MTP",
      "MTP_KV_SHARE",
      "MAX_ARM_MINUTES",
      "DATA_MODE",
      "DATA_MIX",
      "PREFETCH_BATCHES",
      "ENABLE_WSD_STAGE2_MIX",
      "EVAL_EVERY",
  ):
    assert key in first_src, f"Expected {key!r} in Cell 1 of A/B notebook"

  for idx, cell in enumerate(cells):
    if cell["cell_type"] == "code":
      src = "".join(cell["source"])
      assert "from yam" not in src and "import yam" not in src, (
          f"Cell {idx} still imports local `yam` package!"
      )

  out_dir = tmp_path / "ab_out"
  ns: dict = {"__name__": "__main__"}
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != REPO_ROOT.resolve()]
  try:
    for idx, cell in enumerate(cells):
      if cell["cell_type"] != "code":
        continue
      src = "".join(cell["source"])
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("TOTAL_STEPS = 4", "TOTAL_STEPS = 2")
        src = src.replace('OUT_DIR = "/kaggle/working/yam_mtp_ab"', f'OUT_DIR = "{out_dir}"')
      exec(compile(src, f"{AB_NB_PATH.name}#cell_{idx}", "exec"), ns, ns)
  finally:
    sys.path = old_sys_path

  summary = ns["ab_summary"]
  assert summary["use_soft_mtp"] is True
  assert summary["mtp_kv_share"] is True
  assert summary["step0_val_diff"] < 1e-5
  assert summary["arm_a"]["steps_done"] == 2
  assert summary["arm_b"]["steps_done"] == 2
  assert summary["arm_a"]["val_ntp_final"] > 0
  assert summary["arm_b"]["val_ntp_final"] > 0
  assert summary["arm_b"]["mtp_loss_final"] > 0
  assert summary["verdict"]
  assert (out_dir / "ab_results.json").exists()
