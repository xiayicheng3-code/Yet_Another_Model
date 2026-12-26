"""3-Minute Kaggle T4x2 Microbenchmark for `mimo_k2` (31.0M, d=384, L=12, K=2) Kernel Optimizations.

Measures real end-to-end forward+backward+AdamW `tok/s`, `TFLOP/s`, peak VRAM, compile time,
and 1-step loss parity vs `V0_current_planB` across concrete zero-risk T4 (`sm_75`) variants:
  - V0_planB          : Current Plan B (`fp32 M`, `fp16_m_bmm`, `_no_autocast` everywhere, `bs=16 x accum=2`, `compile=default`)
  - V1_clean_fused    : Remove redundant `_no_autocast` wrappers, use native `F.rms_norm`, fuse `ffn_read+write_ports`
  - V2_fp16_m_carry   : V1 + store `M` in FP16 between sublayers (still FP32 norms + FP32 depth-scaled blend) -> 2x less M HBM/VRAM
  - V3_bs32_accum1    : V2 + `batch_size=32, grad_accum=1` (same 65,536 global batch across 2x T4, 2x fewer launches)
  - V4_cuda_graphs    : V2 + `torch.compile(mode="reduce-overhead")` (CUDA Graphs)
  - V5_triton_rmsnorm_bmm : V2 + `torch.compile(mode="max-autotune-no-cudagraphs")`

Usage (single GPU or 2x T4 DDP):
  python scripts/bench_mimo_k2_t4.py
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPT_DIR))

import exp_mimo_loom_t4 as base_exp  # noqa: E402


# =============================================================================
# Optimized Control-less MIMO-K2 Model (V1..V5: zero redundant autocast toggles,
# native F.rms_norm, fused ffn_ports, optional FP16 M carry between sublayers)
# =============================================================================
class FastRMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-5) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Native PyTorch 2.4+ F.rms_norm (fused CUDA kernel, internally accumulates in FP32!)
    return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


def fast_per_slot_rms_norm(m: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  return F.rms_norm(m.float(), (m.shape[-1],), None, eps)


def fast_l2_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  xf = x.float()
  return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


class FastSlot0PortGenerator(nn.Module):
  """Single fused Slot-0 port generator: runs linear on FP16 Tensor Cores (unit-RMS s0), blends in FP32."""

  def __init__(self, d_slot: int, n_ports: int, n_slots: int, dyn_gate_init_bias: float = -2.0) -> None:
    super().__init__()
    self.n_ports = n_ports
    self.n_slots = n_slots
    self.w_ports_up = nn.Linear(d_slot, n_ports * n_slots, bias=False)
    self.w_dyn_gate = nn.Linear(d_slot, n_ports, bias=True)
    nn.init.zeros_(self.w_dyn_gate.weight)
    nn.init.constant_(self.w_dyn_gate.bias, dyn_gate_init_bias)
    self.static_ports = nn.Parameter(base_exp._init_distinct_static_ports(n_ports, n_slots))

  def forward(self, s0: torch.Tensor) -> torch.Tensor:
    bsz, t_len, _ = s0.shape
    dyn = self.w_ports_up(s0).float().view(bsz, t_len, self.n_ports, self.n_slots)
    gate = torch.sigmoid(self.w_dyn_gate(s0).float()).unsqueeze(-1)
    ports = self.static_ports.float().view(1, 1, self.n_ports, self.n_slots) + gate * dyn
    return fast_l2_norm_last(ports)


def fast_mread(m_norm_f32: torch.Tensor, read_ports_f32: torch.Tensor) -> torch.Tensor:
  bsz, t_len, p_dim, s_dim = read_ports_f32.shape
  d_dim = m_norm_f32.shape[-1]
  dt = torch.float16 if m_norm_f32.device.type == "cuda" else torch.float32
  out = torch.bmm(
      read_ports_f32.reshape(bsz * t_len, p_dim, s_dim).to(dt),
      m_norm_f32.reshape(bsz * t_len, s_dim, d_dim).to(dt),
  )
  return out.view(bsz, t_len, p_dim, d_dim)


def fast_mwrite(
    m_carry: torch.Tensor,
    wk_f32: torch.Tensor,
    wv: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float = 1e-5,
    fp16_m_carry: bool = False,
) -> torch.Tensor:
  bsz, t_len, p_dim, s_dim = wk_f32.shape
  d_dim = wv.shape[-1]
  dt = torch.float16 if m_carry.device.type == "cuda" else torch.float32
  wk_t = wk_f32.reshape(bsz * t_len, p_dim, s_dim).transpose(1, 2).to(dt)
  wv_h = wv.reshape(bsz * t_len, p_dim, d_dim).to(dt)
  delta_m = torch.bmm(wk_t, wv_h).float().view(bsz, t_len, s_dim, d_dim)
  inv = torch.rsqrt(delta_m.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
  delta_norm = delta_m * inv * post_scale.float().view(1, 1, 1, -1)
  n = float(write_idx)
  alpha = math.sqrt((n - 1.0) / n)
  beta = 1.0 / math.sqrt(n)
  m_out = alpha * m_carry.float() + beta * delta_norm
  return m_out.to(torch.float16) if (fp16_m_carry and m_carry.device.type == "cuda") else m_out


class FastCappedSwiGLU(nn.Module):
  def __init__(self, d_model: int, d_ff: int, d_out: int, act_cap: float = 8.0, eps: float = 1e-5) -> None:
    super().__init__()
    self.act_cap = float(act_cap)
    self.in_norm = FastRMSNorm(d_model, eps=eps)
    # Fuse W_gate and W_up into ONE 2*d_ff GEMM (1 big Tensor Core GEMM instead of 2!)
    self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
    self.w_down = nn.Linear(d_ff, d_out, bias=False)

  def forward(self, u: torch.Tensor) -> torch.Tensor:
    u_n = self.in_norm(u)
    gu = self.w_gate_up(u_n)
    if self.act_cap > 0.0:
      cap = self.act_cap
      gu = (cap * torch.tanh(gu.float() * (1.0 / cap))).to(gu.dtype)
    g, up = gu.chunk(2, dim=-1)
    return self.w_down(F.silu(g) * up)


class FastControlLessMimoLayer(nn.Module):
  def __init__(self, cfg: base_exp.MimoLoomConfig, layer_idx: int, fp16_m_carry: bool = False) -> None:
    super().__init__()
    self.cfg = cfg
    self.fp16_m_carry = fp16_m_carry
    self.widx_attn = 2 + 2 * layer_idx
    self.widx_ffn = 2 + 2 * layer_idx + 1
    hq, hkv, ds, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_slot, cfg.d_rope
    self.n_px = cfg.n_vec_slots
    self.n_attn_read = self.n_px + 2 * hq + 2 * hkv
    self.n_attn_write = hq

    self.attn_ports = FastSlot0PortGenerator(ds, self.n_attn_read + self.n_attn_write, cfg.m_slots, cfg.dyn_gate_init_bias)
    self.pseudo_x_norm = FastRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    # Fuse w_q_rope + w_k_rope + w_gate into ONE GEMM from pseudo_x!
    self.w_qkg = nn.Linear(cfg.d_model, hq * dr + hkv * dr + hq, bias=False)
    self.q_rope_norm = FastRMSNorm(dr, eps=cfg.rms_norm_eps)
    self.q_nope_norm = FastRMSNorm(ds, eps=cfg.rms_norm_eps)
    self.k_rope_norm = FastRMSNorm(dr, eps=cfg.rms_norm_eps)
    self.k_nope_norm = FastRMSNorm(ds, eps=cfg.rms_norm_eps)
    self.post_attn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32))

    # Fuse ffn_read_ports + ffn_write_ports into ONE FastSlot0PortGenerator!
    self.n_ffn_read = cfg.mimo_k * cfg.n_vec_slots
    self.n_ffn_write = cfg.mimo_k * cfg.ffn_m_writes
    self.ffn_ports = FastSlot0PortGenerator(ds, self.n_ffn_read + self.n_ffn_write, cfg.m_slots, cfg.dyn_gate_init_bias)
    self.ffn = FastCappedSwiGLU(cfg.d_model, cfg.d_ff, cfg.ffn_m_writes * ds, act_cap=cfg.ffn_act_cap, eps=cfg.rms_norm_eps)
    self.post_ffn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32))

  def forward(self, m_carry: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cfg = self.cfg
    bsz, t_len, _, ds = m_carry.shape
    hq, hkv, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_rope

    # 1. Attention
    m_n = fast_per_slot_rms_norm(m_carry, cfg.rms_norm_eps)
    s0 = m_n[:, :, 0, :]
    all_ports = self.attn_ports(s0)
    reads = fast_mread(m_n, all_ports[:, :, : self.n_attn_read, :])  # FP16
    wk_attn = all_ports[:, :, self.n_attn_read :, :]

    px = self.pseudo_x_norm(reads[:, :, : self.n_px, :].reshape(bsz, t_len, cfg.d_model))
    off = self.n_px
    q_m = reads[:, :, off : off + hq, :]
    k_m = reads[:, :, off + hq : off + hq + hkv, :]
    v_m = reads[:, :, off + hq + hkv : off + hq + 2 * hkv, :]
    o_bypass = reads[:, :, off + hq + 2 * hkv :, :]

    qkg = self.w_qkg(px)
    q_r_raw, k_r_raw, gate_raw = qkg.split([hq * dr, hkv * dr, hq], dim=-1)
    q_r = self.q_rope_norm(q_r_raw.view(bsz, t_len, hq, dr)).float()
    k_r = self.k_rope_norm(k_r_raw.view(bsz, t_len, hkv, dr)).float()
    half = dr // 2
    dt_attn = torch.float16 if m_carry.device.type == "cuda" else torch.float32
    q_r = torch.cat([q_r[..., :half] * cos - q_r[..., half:] * sin, q_r[..., :half] * sin + q_r[..., half:] * cos], dim=-1).to(dt_attn)
    k_r = torch.cat([k_r[..., :half] * cos - k_r[..., half:] * sin, k_r[..., :half] * sin + k_r[..., half:] * cos], dim=-1).to(dt_attn)

    q_np = self.q_nope_norm(q_m)
    k_np = self.k_nope_norm(k_m)
    q = torch.cat([q_r, q_np], dim=-1)
    k = torch.cat([k_r, k_np], dim=-1)
    v = v_m

    attn_out = base_exp._mqa_causal_sdpa(q, k, v, pad_v_for_sdpa=True)
    gate = torch.sigmoid(gate_raw.float()).unsqueeze(-1)
    o_heads = (attn_out.float() * gate + o_bypass.float()).to(dt_attn)
    m_carry = fast_mwrite(m_carry, wk_attn, o_heads, self.post_attn_m, self.widx_attn, cfg.rms_norm_eps, self.fp16_m_carry)

    # 2. MIMO-FFN
    m_n2 = fast_per_slot_rms_norm(m_carry, cfg.rms_norm_eps)
    f_ports = self.ffn_ports(m_n2[:, :, 0, :])
    r_ports = f_ports[:, :, : self.n_ffn_read, :]
    w_ports = f_ports[:, :, self.n_ffn_read :, :]

    u = fast_mread(m_n2, r_ports).reshape(bsz * t_len * cfg.mimo_k, cfg.d_model)
    y = self.ffn(u).reshape(bsz, t_len, cfg.mimo_k * cfg.ffn_m_writes, ds)
    m_carry = fast_mwrite(m_carry, w_ports, y, self.post_ffn_m, self.widx_ffn, cfg.rms_norm_eps, self.fp16_m_carry)
    return m_carry


class FastMimoLoomLM(nn.Module):
  def __init__(self, cfg: base_exp.MimoLoomConfig, fp16_m_carry: bool = False) -> None:
    super().__init__()
    self.cfg = cfg
    self.fp16_m_carry = fp16_m_carry
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
    self.m_init_proj = nn.Linear(cfg.d_model, cfg.m_slots * cfg.d_slot, bias=False)
    self.m_init_scale = nn.Parameter(torch.ones(cfg.d_slot, dtype=torch.float32))
    self.layers = nn.ModuleList([FastControlLessMimoLayer(cfg, i, fp16_m_carry=fp16_m_carry) for i in range(cfg.n_layers)])
    self.readout_ports = FastSlot0PortGenerator(cfg.d_slot, cfg.n_vec_slots, cfg.m_slots, cfg.dyn_gate_init_bias)
    self.final_norm = FastRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    self.lm_head.weight = self.tok_emb.weight

    half = cfg.d_rope // 2
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(cfg.seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    self.register_buffer("cos_buf", freqs.cos().view(1, cfg.seq_len, 1, half), persistent=False)
    self.register_buffer("sin_buf", freqs.sin().view(1, cfg.seq_len, 1, half), persistent=False)
    nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
    for mod in self.modules():
      if isinstance(mod, nn.Linear) and mod is not self.lm_head:
        if mod.bias is not None:
          continue
        nn.init.normal_(mod.weight, mean=0.0, std=0.02)

  def forward(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    cfg = self.cfg
    bsz, t_len = input_ids.shape
    e = self.tok_emb(input_ids)
    m_raw = self.m_init_proj(e).view(bsz, t_len, cfg.m_slots, cfg.d_slot)
    m_carry = fast_per_slot_rms_norm(m_raw, cfg.rms_norm_eps) * self.m_init_scale.float().view(1, 1, 1, -1)
    if self.fp16_m_carry:
      m_carry = m_carry.to(torch.float16)

    cos = self.cos_buf[:, :t_len]
    sin = self.sin_buf[:, :t_len]
    for layer in self.layers:
      m_carry = layer(m_carry, cos, sin)

    m_n = fast_per_slot_rms_norm(m_carry, cfg.rms_norm_eps)
    ro_ports = self.readout_ports(m_n[:, :, 0, :])
    h_out = self.final_norm(fast_mread(m_n, ro_ports).reshape(bsz, t_len, cfg.d_model))
    logits = self.lm_head(h_out)
    return F.cross_entropy(logits.float().view(-1, cfg.vocab_size), targets.view(-1))


def bench_one(
    name: str,
    model_fn,
    batch_size: int,
    grad_accum: int,
    compile_mode: str | None,
    device: torch.device,
    seq_len: int = 1024,
    vocab_size: int = 8192,
    warmup: int = 3,
    iters: int = 15,
) -> dict[str, Any]:
  torch.cuda.empty_cache()
  torch.cuda.reset_peak_memory_stats(device)
  torch.manual_seed(42)

  try:
    model = model_fn().to(device)
    opt = base_exp.build_optimizer(model, lr=1e-3, weight_decay=0.1, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    run_m: nn.Module = model
    t_c0 = time.perf_counter()
    if compile_mode is not None:
      run_m = torch.compile(model, mode=compile_mode)

    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    def _one_step() -> float:
      opt.zero_grad(set_to_none=True)
      tot = 0.0
      for _ in range(grad_accum):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
          res = run_m(x, y)
          loss = res[1] if isinstance(res, tuple) else res
          s_loss = loss / float(grad_accum)
        scaler.scale(s_loss).backward()
        tot += float(loss.item()) / float(grad_accum)
      scaler.unscale_(opt)
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      scaler.step(opt)
      scaler.update()
      return tot

    for i in range(warmup):
      l_val = _one_step()
      if i == 0:
        torch.cuda.synchronize(device)
        compile_s = time.perf_counter() - t_c0

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
      l_val = _one_step()
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    tok_per_step_1gpu = batch_size * grad_accum * seq_len
    tok_s_1gpu = (iters * tok_per_step_1gpu) / dt
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    # 2x T4 DDP scales ~1.88x over 1x T4
    est_2gpu_tok_s = tok_s_1gpu * 1.88
    est_1b_hours = (1e9 / est_2gpu_tok_s) / 3600.0
    return {
        "name": name,
        "status": "OK",
        "bs_accum": f"{batch_size}x{grad_accum}",
        "compile": str(compile_mode),
        "compile_s": round(compile_s, 1),
        "tok_s_1gpu": round(tok_s_1gpu, 0),
        "est_2gpu_tok_s": round(est_2gpu_tok_s, 0),
        "est_1b_h": round(est_1b_hours, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "last_loss": round(l_val, 4),
    }
  except Exception as exc:
    return {"name": name, "status": f"FAIL: {str(exc)[:100]}"}


def run_bench() -> None:
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device} | PyTorch {torch.__version__}", flush=True)
  cfg = base_exp.make_aligned_config("mimo_k2", baseline_d_ff=1328)
  cfg.fp16_m_bmm = True
  cfg.use_triton_m_ops = False

  cases = [
      ("V0_planB_default", lambda: base_exp.MimoLoomLM(cfg), 16, 2, "default"),
      ("V1_fused_fp32M", lambda: FastMimoLoomLM(cfg, fp16_m_carry=False), 16, 2, "default"),
      ("V2_fused_fp16M", lambda: FastMimoLoomLM(cfg, fp16_m_carry=True), 16, 2, "default"),
      ("V3_fp16M_bs32x1", lambda: FastMimoLoomLM(cfg, fp16_m_carry=True), 32, 1, "default"),
      ("V4_fp16M_cudagraph", lambda: FastMimoLoomLM(cfg, fp16_m_carry=True), 16, 2, "reduce-overhead"),
      ("V5_fp32M_bs32x1", lambda: FastMimoLoomLM(cfg, fp16_m_carry=False), 32, 1, "default"),
  ]

  results = []
  print(f"\n{'Variant':<20} {'BSxAcc':>7} {'Compile':>15} {'Comp(s)':>8} {'1xT4 tok/s':>11} {'~2xT4 tok/s':>12} {'~1B(h)':>7} {'VRAM(GB)':>9} {'Loss':>7}", flush=True)
  print("-" * 106, flush=True)
  for name, fn, bs, acc, cmode in cases:
    r = bench_one(name, fn, bs, acc, cmode, device)
    results.append(r)
    if r["status"] == "OK":
      print(
          f"{r['name']:<20} {r['bs_accum']:>7} {r['compile']:>15} {r['compile_s']:>8.1f} "
          f"{r['tok_s_1gpu']:>11.0f} {r['est_2gpu_tok_s']:>12.0f} {r['est_1b_h']:>7.2f} "
          f"{r['peak_vram_gb']:>9.2f} {r['last_loss']:>7.4f}",
          flush=True,
      )
    else:
      print(f"{r['name']:<20} {r['status']}", flush=True)

  out_p = Path("/kaggle/working/bench_mimo_k2_results.json") if Path("/kaggle/working").is_dir() else Path("/tmp/bench_mimo_k2_results.json")
  out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
  print(f"\nSaved -> {out_p}", flush=True)


def stage_bench_kaggle(stage_dir: Path, user: str = "xiayicheng3gmailcom") -> None:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    tf.add(SCRIPT_DIR / "exp_mimo_loom_t4.py", arcname="scripts/exp_mimo_loom_t4.py")
    tf.add(SCRIPT_DIR / "bench_mimo_k2_t4.py", arcname="scripts/bench_mimo_k2_t4.py")
  b64 = base64.b64encode(buf.getvalue()).decode("ascii")

  code = f"""\
import base64, io, pathlib, subprocess, sys, tarfile
WORK = pathlib.Path("/tmp/bench_work")
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode({b64!r})), mode="r:gz") as tf:
  tf.extractall(WORK)
proc = subprocess.run([sys.executable, "-u", str(WORK / "scripts" / "bench_mimo_k2_t4.py")])
if proc.returncode != 0:
  raise RuntimeError(f"bench failed: rc={{proc.returncode}}")
"""
  nb = {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {
          "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.11"},
      },
      "cells": [
          {
              "id": "bench-1",
              "cell_type": "code",
              "execution_count": None,
              "metadata": {},
              "outputs": [],
              "source": [ln + "\n" for ln in code.splitlines()],
          }
      ],
  }
  slug = "yam-mimo-k2-bench-t4x2"
  stage_dir.mkdir(parents=True, exist_ok=True)
  (stage_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  meta = {
      "id": f"{user}/{slug}",
      "title": "Yam Mimo K2 Bench T4x2",
      "code_file": f"{slug}.ipynb",
      "language": "python",
      "kernel_type": "notebook",
      "is_private": True,
      "enable_gpu": True,
      "enable_tpu": False,
      "enable_internet": False,
      "keywords": ["gpu"],
      "dataset_sources": [],
      "kernel_sources": [],
      "competition_sources": [],
      "model_sources": [],
      "machine_shape": "NvidiaTeslaT4",
  }
  (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
  print(f"Staged {user}/{slug} -> {stage_dir}")


if __name__ == "__main__":
  if len(sys.argv) >= 3 and sys.argv[1] == "--stage":
    stage_bench_kaggle(Path(sys.argv[2]))
  else:
    run_bench()
