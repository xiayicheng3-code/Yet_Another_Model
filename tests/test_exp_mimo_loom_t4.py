"""Unit & smoke tests for `scripts/exp_mimo_loom_t4.py` (Control-less Loom + Slot-0 + Edge MIMO-FFN)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "scripts"))

torch = pytest.importorskip("torch")
import exp_mimo_loom_t4 as exp  # noqa: E402


def test_exact_iso_param_alignment_30m_default() -> None:
  """All 4 modes align total params to baseline within < 0.25% with exact 3x residual width."""
  totals = {}
  for mode in exp.VALID_MODES:
    cfg = exp.make_aligned_config(mode)
    assert cfg.total_residual_dim == 3 * cfg.d_model == 1152
    assert cfg.d_qk == 128
    assert cfg.d_slot == 96
    assert cfg.n_heads == 4 and cfg.n_kv_heads == 1
    assert cfg.d_ff % 8 == 0
    # 50% LoomPythia per-branch MWrite ratio: baseline=4/8, controlless/mimo=6/12 (K=2 -> 12/12 full rank!)
    assert cfg.ffn_m_writes == cfg.m_slots // 2
    with torch.device("meta"):
      m = exp.MimoLoomLM(cfg)
      counts = exp.count_parameters(m)
      if mode == "baseline":
        # Non-final layers have fused dual-head W_down (384 + 4*96 = 768); final layer has 384 only
        assert m.layers[0].ffn.w_down.out_features == 384 + 4 * 96
        assert m.layers[-1].ffn.w_down.out_features == 384
      else:
        assert m.layers[0].ffn.w_down.out_features == 6 * 96
    totals[mode] = counts["total"]

  base = totals["baseline"]
  assert 25_000_000 <= base <= 35_000_000
  for mode, tot in totals.items():
    rel_err = abs(tot - base) / base
    assert rel_err < 0.0025, f"{mode} param drift too large: {tot} vs {base} ({rel_err:.4%})"


@pytest.mark.parametrize("mode", exp.VALID_MODES)
def test_forward_backward_causal_and_finite(mode: str) -> None:
  """Verify forward/backward finiteness, strict causality, and MIMO cosine diagnostics."""
  torch.manual_seed(0)
  cfg = exp.make_aligned_config(
      mode,
      d_model=192,
      n_layers=2,
      d_slot=48,
      d_rope=16,
      n_heads=4,
      n_kv_heads=1,
      baseline_d_ff=256,
      vocab_size=256,
      seq_len=32,
  )
  model = exp.MimoLoomLM(cfg)
  x = torch.randint(0, cfg.vocab_size, (2, 16))
  y = torch.randint(0, cfg.vocab_size, (2, 16))

  logits, loss, cos_layers = model(x, y, record_cos=True)
  assert logits.shape == (2, 16, cfg.vocab_size)
  assert loss is not None and torch.isfinite(loss)
  loss.backward()
  for name, p in model.named_parameters():
    assert p.grad is not None, f"Missing grad for {name}"
    assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

  if cfg.mimo_k >= 2:
    assert len(cos_layers) == cfg.n_layers
    # Step-0 orthogonal static port init should keep initial cosine near 0 (not collapsed!)
    assert abs(float(np.mean(cos_layers))) < 0.35, f"Unexpectedly high init cos: {cos_layers}"
  else:
    assert cos_layers == []

  # Strict causality check: modifying future token t=10 must NOT change logits at t < 10
  model.eval()
  with torch.no_grad():
    logits_orig, _, _ = model(x)
    x_mut = x.clone()
    x_mut[:, 10:] = (x_mut[:, 10:] + 7) % cfg.vocab_size
    logits_mut, _, _ = model(x_mut)
    max_diff_prefix = (logits_orig[:, :10] - logits_mut[:, :10]).abs().max().item()
    max_diff_suffix = (logits_orig[:, 10:] - logits_mut[:, 10:]).abs().max().item()
  assert max_diff_prefix < 1e-5, f"Causal leakage detected: prefix max_diff={max_diff_prefix}"
  assert max_diff_suffix > 1e-3, "Perturbing suffix should affect suffix logits"


def test_sdpa_zero_pad_v_exact_equivalence() -> None:
  """Padding V from 96 -> 128 for Cutlass SDPA must be mathematically identical to unpadded V."""
  torch.manual_seed(1)
  q = torch.randn(2, 24, 4, 128)
  k = torch.randn(2, 24, 1, 128)
  v = torch.randn(2, 24, 1, 96)
  out_pad = exp._mqa_causal_sdpa(q, k, v, pad_v_for_sdpa=True)
  out_raw = exp._mqa_causal_sdpa(q, k, v, pad_v_for_sdpa=False)
  assert out_pad.shape == (2, 24, 4, 96)
  assert torch.allclose(out_pad, out_raw, atol=1e-5, rtol=1e-5)


def test_chunked_ce_matches_unchunked_exact() -> None:
  """Chunked LM-head cross-entropy must produce exact same loss & gradients as unchunked CE."""
  torch.manual_seed(7)
  cfg_full = exp.make_aligned_config(
      "controlless_k1", d_model=192, n_layers=2, d_slot=48, d_rope=16,
      n_heads=4, n_kv_heads=1, baseline_d_ff=256, vocab_size=256, seq_len=32,
  )
  cfg_full.ce_chunk_tokens = 0
  cfg_chunk = exp.make_aligned_config(
      "controlless_k1", d_model=192, n_layers=2, d_slot=48, d_rope=16,
      n_heads=4, n_kv_heads=1, baseline_d_ff=256, vocab_size=256, seq_len=32,
  )
  cfg_chunk.ce_chunk_tokens = 8

  m_full = exp.MimoLoomLM(cfg_full)
  m_chunk = exp.MimoLoomLM(cfg_chunk)
  m_chunk.load_state_dict(m_full.state_dict())

  x = torch.randint(0, 256, (2, 16))
  y = torch.randint(0, 256, (2, 16))
  _, loss_f, _ = m_full(x, y)
  logits_c, loss_c, _ = m_chunk(x, y)
  assert logits_c is None
  assert loss_f is not None and loss_c is not None
  assert torch.allclose(loss_f, loss_c, atol=1e-5, rtol=1e-5)

  loss_f.backward()
  loss_c.backward()
  for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
    assert n1 == n2
    assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n1}"


def test_swiglu_branch_softcap_bounds_activations() -> None:
  """CappedSwiGLUFFN with cap=8.0 keeps huge inputs finite and bounded."""
  ffn = exp.CappedSwiGLUFFN(64, 128, act_cap=8.0)
  with torch.no_grad():
    ffn.w_gate.weight.fill_(10.0)
    ffn.w_up.weight.fill_(10.0)
    ffn.w_down.weight.fill_(1.0)
    x = torch.ones(2, 8, 64) * 5.0
    out = ffn(x)
  assert torch.isfinite(out).all()
  # Each hidden neuron <= silu(8) * 8 ~ 64, sum over 128 <= 8200
  assert out.abs().max().item() < 9000.0


def test_fast_small_bpe_roundtrip_and_cache(tmp_path: Path) -> None:
  """FastSmallBPE loads `small_bpe` subset JSON and encodes deterministically."""
  lut = exp._bytes_to_unicode_lut()
  vocab = {lut[b]: b for b in range(256)}
  vocab["<|endoftext|>"] = 256
  vocab["th"] = 257
  vocab["the"] = 258
  payload = {
      "small_bpe": {
          "vocab": vocab,
          "merges": [["t", "h"], ["th", "e"]],
          "eos_token_id": 256,
      }
  }
  p = tmp_path / "subset.json"
  p.write_text(json.dumps(payload), encoding="utf-8")
  tok = exp.FastSmallBPE.from_subset_json(p)
  assert tok.vocab_size == 259
  assert tok.eos_token_id == 256
  ids1 = tok.encode("the the", add_eos=True)
  ids2 = tok.encode("the the", add_eos=True)
  assert ids1 == ids2
  assert ids1[-1] == 256
  assert 258 in ids1


def test_end_to_end_synthetic_train_and_resume(tmp_path: Path) -> None:
  """Run 3 synthetic steps of `mimo_k2`, save checkpoint, resume to step 5, verify metrics JSONL."""
  out_dir = tmp_path / "run_mimo_k2"
  args1 = exp.parse_args(
      [
          "--mode", "mimo_k2",
          "--synthetic",
          "--tiny",
          "--no-compile",
          "--max-steps", "3",
          "--ckpt-every", "3",
          "--out-dir", str(out_dir),
      ]
  )
  sum1 = exp.run_training(args1)
  assert sum1["final_step"] == 3
  assert np.isfinite(sum1["last_val_loss"])
  assert sum1["last_mimo_cos_mean"] is not None
  assert (out_dir / "latest.pt").is_file()

  args2 = exp.parse_args(
      [
          "--mode", "mimo_k2",
          "--synthetic",
          "--tiny",
          "--no-compile",
          "--max-steps", "5",
          "--ckpt-every", "5",
          "--resume", "auto",
          "--out-dir", str(out_dir),
      ]
  )
  sum2 = exp.run_training(args2)
  assert sum2["final_step"] == 5
  assert sum2["tokens_seen"] > sum1["tokens_seen"]
  lines = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text().splitlines() if ln.strip()]
  assert any(r["event"] == "eval" and r["step"] == 5 for r in lines)


@pytest.mark.parametrize(
    ("src_mode", "dst_mode"),
    [("mimo_k2", "mimo_k3"), ("mimo_k2", "mimo_k4"), ("controlless_k1", "mimo_k2")],
)
def test_upcycle_95pct_manifold_bit_exact_and_grads(tmp_path: Path, src_mode: str, dst_mode: str) -> None:
  """Verify exact 95% SVD active energy, orthonormal new ports, bit-exact step-0 parity, and DDP-safe grads."""
  torch.manual_seed(11)
  src_dir = tmp_path / f"src_{src_mode}"
  args_src = exp.parse_args(
      [
          "--mode", src_mode,
          "--synthetic", "--tiny", "--no-compile",
          "--max-steps", "2", "--ckpt-every", "2",
          "--out-dir", str(src_dir),
      ]
  )
  exp.run_training(args_src)
  src_ckpt = src_dir / "latest.pt"
  ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
  src_cfg = exp.MimoLoomConfig(**ck["cfg"])
  src_model = exp.MimoLoomLM(src_cfg).eval()
  src_model.load_state_dict(ck["model"])

  dst_cfg, dst_sd, meta = exp.upcycle_from_checkpoint(src_ckpt, dst_mode, active_energy=0.95, seed=1042, fp16_m_bmm=False)
  assert dst_cfg.d_ff == src_cfg.d_ff
  assert dst_cfg.mimo_base_k == src_cfg.mimo_k
  assert meta["src_k"] == src_cfg.mimo_k and meta["target_k"] == dst_cfg.mimo_k
  dst_model = exp.MimoLoomLM(dst_cfg).eval()
  dst_model.load_state_dict(dst_sd, strict=True)

  # 1. Exact 95% energy inside active SVD manifold & exact internal orthonormality per new branch
  n_old = src_cfg.mimo_k * src_cfg.n_vec_slots
  n_new_b = dst_cfg.mimo_k - src_cfg.mimo_k
  for li in range(dst_cfg.n_layers):
    r_all = dst_model.layers[li].ffn_read_ports.static_ports.detach().double()
    r_old = r_all[:n_old]
    r_old_n = r_old / (r_old.norm(dim=-1, keepdim=True) + 1e-12)
    _, _, vt = torch.linalg.svd(r_old_n, full_matrices=True)
    v_act = vt[:n_old]
    for b in range(n_new_b):
      rb = r_all[n_old + b * src_cfg.n_vec_slots : n_old + (b + 1) * src_cfg.n_vec_slots]
      gram = rb @ rb.T
      assert torch.allclose(gram, torch.eye(src_cfg.n_vec_slots, dtype=torch.float64), atol=1e-5)
      act_energy = (rb @ v_act.T).pow(2).sum(dim=-1)
      assert torch.allclose(act_energy, torch.full_like(act_energy, 0.95), atol=1e-4)

  # 2. Bit-exact step-0 forward parity (`alpha_new == 0.0`)
  x = torch.randint(0, src_cfg.vocab_size, (2, 16))
  y = torch.randint(0, src_cfg.vocab_size, (2, 16))
  with torch.no_grad():
    lg_src, loss_src, _ = src_model(x, y)
    lg_dst, loss_dst, cos_dst = dst_model(x, y, record_cos=True)
  assert (lg_src - lg_dst).abs().max().item() < 1e-5
  assert abs(float(loss_src.item()) - float(loss_dst.item())) < 1e-5
  assert len(cos_dst) == dst_cfg.n_layers

  # 3. DDP `find_unused_parameters=False` safety: EVERY parameter has non-None finite grad at step 0,
  # and newly zero-initialized `ffn_write_ports.static_ports[n_old_w:]` receives full-rank non-zero grad on step 1!
  dst_model.train()
  _, loss_bwd, _ = dst_model(x, y)
  loss_bwd.backward()
  n_old_w = src_cfg.mimo_k * src_cfg.ffn_m_writes
  w_new_grad_max = 0.0
  for name, p in dst_model.named_parameters():
    assert p.grad is not None, f"DDP unsafe: None grad on {name}"
    assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    if name.endswith("ffn_write_ports.static_ports"):
      assert float(p.detach()[n_old_w:].abs().max().item()) == 0.0
      w_new_grad_max = max(w_new_grad_max, float(p.grad[n_old_w:].abs().max().item()))
  assert w_new_grad_max > 0.0, "LoRA-B zero-init write ports must have immediate non-zero gradient at step 0!"

  # 4. End-to-end upcycled training smoke test (2 steps -> verify new write ports wake up cleanly!)
  up_dir = tmp_path / f"up_{src_mode}_to_{dst_mode}"
  args_up = exp.parse_args(
      [
          "--mode", dst_mode,
          "--upcycle-from", str(src_ckpt),
          "--upcycle-active-energy", "0.95",
          "--upcycle-port-lr-mult", "3.0",
          "--synthetic", "--tiny", "--no-compile",
          "--max-steps", "4", "--ckpt-every", "4",
          "--out-dir", str(up_dir),
      ]
  )
  summ = exp.run_training(args_up)
  assert summ["final_step"] == 4
  assert summ["last_upcycle_w_new_norm_mean"] is not None and summ["last_upcycle_w_new_norm_mean"] > 0.0


def test_wsd_lr_schedule_and_k3_continuation(tmp_path: Path) -> None:
  from dataclasses import asdict

  # 1. Verify WSD warmup -> constant plateau -> cosine decay
  lr_w0 = exp.get_lr(0, max_steps=1000, warmup_steps=100, base_lr=3e-4, min_lr_ratio=0.1, schedule="wsd", wsd_decay_frac=0.25)
  lr_s1 = exp.get_lr(100, max_steps=1000, warmup_steps=100, base_lr=3e-4, min_lr_ratio=0.1, schedule="wsd", wsd_decay_frac=0.25)
  lr_s2 = exp.get_lr(749, max_steps=1000, warmup_steps=100, base_lr=3e-4, min_lr_ratio=0.1, schedule="wsd", wsd_decay_frac=0.25)
  lr_mid = exp.get_lr(875, max_steps=1000, warmup_steps=100, base_lr=3e-4, min_lr_ratio=0.1, schedule="wsd", wsd_decay_frac=0.25)
  lr_end = exp.get_lr(1000, max_steps=1000, warmup_steps=100, base_lr=3e-4, min_lr_ratio=0.1, schedule="wsd", wsd_decay_frac=0.25)
  assert abs(lr_w0 - 3e-6) < 1e-9
  assert abs(lr_s1 - 3e-4) < 1e-9 and abs(lr_s2 - 3e-4) < 1e-9
  assert abs(lr_mid - 1.65e-4) < 1e-6
  assert abs(lr_end - 3e-5) < 1e-9

  # 2. Verify K=3 -> K=3 continuation preserves mimo_base_k=2 and exact weights
  cfg = exp.make_aligned_config("mimo_k3", d_model=192, n_layers=2, vocab_size=256, seq_len=32, d_slot=48, d_rope=16, baseline_d_ff=256)
  cfg.mimo_base_k = 2
  m_src = exp.MimoLoomLM(cfg)
  ckpt = tmp_path / "k3_src.pt"
  torch.save({"cfg": asdict(cfg), "step": 3052, "tokens_seen": 200_000_000, "model": m_src.state_dict()}, ckpt)
  dst_cfg, dst_sd, meta = exp.upcycle_from_checkpoint(ckpt, "mimo_k3", seed=99)
  assert dst_cfg.mimo_k == 3 and dst_cfg.mimo_base_k == 2
  assert meta["src_k"] == 3 and meta["target_k"] == 3
  m_dst = exp.MimoLoomLM(dst_cfg)
  m_dst.load_state_dict(dst_sd, strict=True)
  x = torch.randint(0, 256, (2, 16))
  with torch.no_grad():
    l1, _, _ = m_src(x, None)
    l2, _, _ = m_dst(x, None)
  assert (l1 - l2).abs().max().item() == 0.0

  # 3. Verify WSD run automatically saves BOTH pre_decay.pt (at exact decay_start step) AND latest.pt
  wsd_out = tmp_path / "wsd_run"
  exp.run_training(exp.parse_args([
      "--mode", "mimo_k2",
      "--synthetic", "--tiny",
      "--device", "cpu", "--no-fp16", "--no-compile",
      "--batch-size", "2", "--grad-accum", "1",
      "--lr-schedule", "wsd", "--warmup-steps", "1", "--wsd-decay-frac", "0.25",
      "--max-steps", "4", "--eval-every", "4", "--ckpt-every", "4",
      "--out-dir", str(wsd_out),
  ]))
  pre_decay_ckpt = wsd_out / "pre_decay.pt"
  final_ckpt = wsd_out / "latest.pt"
  assert pre_decay_ckpt.exists() and final_ckpt.exists()
  ck_pre = torch.load(pre_decay_ckpt, map_location="cpu", weights_only=False)
  ck_fin = torch.load(final_ckpt, map_location="cpu", weights_only=False)
  assert ck_pre["step"] == exp.wsd_decay_start_step(4, 1, 0.25) == 3
  assert ck_fin["step"] == 4
  wsd_summ = json.loads((wsd_out / "summary.json").read_text())
  assert wsd_summ["last_val_ppl"] is not None and wsd_summ["last_val_ppl"] > 1.0

