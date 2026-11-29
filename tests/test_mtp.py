"""Verification tests for the parallel MTP-1 head and single-run Kaggle A/B test notebook."""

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
    eval_loss_chunked,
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


def test_mtp_head_strict_causality():
  """Perturbing positions >= t_cut must have zero effect on MTPHead outputs at < t_cut."""
  cfg = YAMConfig.tiny_for_test(use_mtp=True, dtype_str="float32")
  mtp = MTPHead(cfg)
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
  h = jax.random.normal(k1, (2, cfg.seq_len, cfg.d_model))
  e = jax.random.normal(k2, (2, cfg.seq_len, cfg.d_model))
  params = mtp.init(k3, h, e)["params"]

  y1 = mtp.apply({"params": params}, h, e)
  t_cut = cfg.seq_len // 2 + 3
  h2 = h.at[:, t_cut:, :].set(h[:, t_cut:, :] + 5.0)
  e2 = e.at[:, t_cut:, :].set(e[:, t_cut:, :] - 5.0)
  y2 = mtp.apply({"params": params}, h2, e2)

  prefix_diff = float(jnp.max(jnp.abs(y1[:, :t_cut, :] - y2[:, :t_cut, :])))
  suffix_diff = float(jnp.max(jnp.abs(y1[:, t_cut:, :] - y2[:, t_cut:, :])))
  assert prefix_diff < 1e-6, f"Causal leakage in MTPHead: prefix_diff={prefix_diff}"
  assert suffix_diff > 1e-3, "Expected perturbed suffix to change MTPHead output"


def test_mtp_matches_naive_autodiff_and_arm_init_parity():
  """Verify Arm A & Arm B share identical initial weights and exact MTP-1 gradients."""
  cfg_a = YAMConfig.tiny_for_test(use_mtp=False, dtype_str="float32")
  cfg_b = YAMConfig.tiny_for_test(use_mtp=True, mtp_loss_weight=0.3, dtype_str="float32")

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
    h_final = coda_mod.apply(
        {"params": p["coda"]},
        bs_full,
        k_buf[:, cfg_b.n_write_layers :],
        v_buf[:, cfg_b.n_write_layers :],
        tnk_cd,
        tnv_cd,
        method=CodaAndHead.forward_hidden,
    )
    logits_ntp = jnp.einsum("btd,vd->btv", h_final, emb_tbl)
    lp_ntp = jax.nn.log_softmax(logits_ntp, axis=-1)
    l_ntp = -jnp.mean(jnp.take_along_axis(lp_ntp, targets[..., None], axis=-1)[..., 0])

    next_emb = emb_tbl[targets]
    h_mtp = mtp_mod.apply({"params": p["mtp"]}, h_final, next_emb)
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
      "MAX_ARM_MINUTES",
      "DATA_MODE",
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
  assert summary["step0_val_diff"] < 1e-5
  assert summary["arm_a"]["steps_done"] == 2
  assert summary["arm_b"]["steps_done"] == 2
  assert summary["arm_a"]["val_ntp_final"] > 0
  assert summary["arm_b"]["val_ntp_final"] > 0
  assert summary["arm_b"]["mtp_loss_final"] > 0
  assert summary["verdict"]
  assert (out_dir / "ab_results.json").exists()
