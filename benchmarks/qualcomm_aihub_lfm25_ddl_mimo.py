"""Qualcomm AI Hub Real-Device Snapdragon NPU Benchmark:
Vanilla LFM2.5-270M vs. Modified LFM2.5-270M (12x256 Slot-0 Higher-Rank DDL + Post-RMSNorm + MIMO-FFN K=1,2,3)

Architecture (exact 10:6 ShortConv:GQA hybrid ratio profiled as 8L = 5 ShortConv + 3 GQA, scaled x2.0 -> 16L):
  - Full 16L active backbone: d = 1024, L = 16 (10 ShortConv L_cache=3 + 6 GQA 16:8 @ ctx=512), V = 65,536 tied emb
  - Vanilla LFM2.5-270M:  x [V, 1024], d_ff = 2880 -> 269.5M total (202.4M non-embed; 8L = 101.2M = 50.6 MB W4)
  - Modified LFM2.5-270M: M [V, 12, 256] (3d=3072), Per-256 RMSNorm, Slot-0 routing (NO pooling!),
                          Post-RMSNorm before Higher-Rank DDL write (no GDL-2 cross-layer key reuse),
                          4 slots in / 4 slots out per FFN branch, d_ff = 2816:
                            * ddl_k1: 270.3M total (203.2M non-embed, rank 4/12 DDL write)
                            * ddl_k2: 270.7M total (203.6M non-embed, rank 8/12 DDL write)
                            * ddl_k3: 271.2M total (204.0M non-embed, rank 12/12 exact full-rank DDL write)

Physics & NPU Safeguards:
  - 8L half-model = ~50.8 MB in W4 (>6x Hexagon 8 MB VTCM -> 100% real LPDDR5X DRAM streaming!).
  - 100% full-entropy incompressible normal FP16 weights (prevents HTP hardware weight compression artifacts).
  - Every tensor strictly <= 4D, all dense linears as Conv2d 1x1, GQA 16:8 grouped as [8, 2*V, 64] (zero KV repeat).
  - `--gate` runs vanilla + ddl_k2 at V=1 in w4a8 on Galaxy S26 Ultra first to prove 100% NPU residency & real GB/s.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 1024
N_SLOTS = 12
SLOT_DIM = 256
N_CHUNKS = 4          # 4 * 256 = 1024
N_Q_HEADS = 16
N_KV_HEADS = 8
D_HEAD = 64
GQA_GROUP = N_Q_HEADS // N_KV_HEADS  # 2
CONV_L_CACHE = 3
CTX_LEN = 512

D_FF_VANILLA = 2880   # 269.51M total (iso-param match to 270.3-271.2M DDL+MIMO)
D_FF_DDL = 2816       # 11 * 256 -> 270.34M (K=1), 270.75M (K=2), 271.16M (K=3)

# Exact 5:3 ShortConv:GQA hybrid pattern (x2 = exact 10 ShortConv + 6 GQA = 16L LFM2.5!)
HALF_LAYER_TYPES = ("conv", "conv", "attn", "conv", "conv", "attn", "conv", "attn")
FULL_SCALE = 2.0      # 8L profiled -> 16L full backbone

DEFAULT_DEVICES = [
    "Samsung Galaxy S26 Ultra",
    "Snapdragon X2 Elite CRD",
]
DEFAULT_VARIANTS = ["vanilla", "ddl_k1", "ddl_k2", "ddl_k3"]
DEFAULT_VS = [1, 4, 8]
DEFAULT_PRECISIONS = ["w4a8", "w4a16", "w8a8"]


def _init_incompressible(w: torch.Tensor, std: float = 0.02) -> None:
  with torch.no_grad():
    nn.init.normal_(w, mean=0.0, std=std)


def _rms_norm_c(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  """RMSNorm along channel dim=1 for [1, C, 1, W] tensors."""
  return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + eps) * w


def _rms_norm_last(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
  y = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
  return y if w is None else y * w


def _l2_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)


class ShortConvCoreQNN(nn.Module):
  """LFM2.5 double-gated LIV ShortConv (L_cache=3) in 100% NPU-native Conv2d ops."""

  def __init__(self, d_model: int = D_MODEL):
    super().__init__()
    self.in_proj = nn.Conv2d(d_model, 3 * d_model, kernel_size=1, bias=False)
    self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=(1, CONV_L_CACHE), groups=d_model, bias=False)
    self.out_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
    _init_incompressible(self.in_proj.weight)
    _init_incompressible(self.dw_conv.weight, std=0.1)
    _init_incompressible(self.out_proj.weight)

  def forward(self, x_4d: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
    # x_4d: [1, D, 1, V], conv_state: [1, D, 1, 2]
    proj = self.in_proj(x_4d)
    b_gate, c_gate, x_in = torch.split(proj, D_MODEL, dim=1)
    bx = b_gate * x_in
    seq = torch.cat([conv_state, bx], dim=3)   # [1, D, 1, V + 2]
    conv_out = self.dw_conv(seq)               # [1, D, 1, V]
    return self.out_proj(c_gate * conv_out)    # [1, D, 1, V]


class GQAAttnCoreQNN(nn.Module):
  """LFM2.5 GQA 16:8 decode attention (ctx=512) with zero-copy [8, 2*V, 64] grouping."""

  def __init__(self, d_model: int = D_MODEL):
    super().__init__()
    q_dim = N_Q_HEADS * D_HEAD
    kv_dim = N_KV_HEADS * D_HEAD
    self.qkv_proj = nn.Conv2d(d_model, q_dim + 2 * kv_dim, kernel_size=1, bias=False)
    self.o_proj = nn.Conv2d(q_dim, d_model, kernel_size=1, bias=False)
    _init_incompressible(self.qkv_proj.weight)
    _init_incompressible(self.o_proj.weight)
    self.scale = 1.0 / (D_HEAD ** 0.5)

  def forward(self, x_4d: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
    # x_4d: [1, D, 1, V]; k_cache: [8, 64, CTX_LEN - V]; v_cache: [8, CTX_LEN - V, 64]
    qkv = self.qkv_proj(x_4d)  # [1, 2048, 1, V]
    q, k_new, v_new = torch.split(qkv, [N_Q_HEADS * D_HEAD, N_KV_HEADS * D_HEAD, N_KV_HEADS * D_HEAD], dim=1)
    # q: [1, 1024, 1, V] -> [V, 8, 2, 64] -> [8, 2*V, 64] (all dynamic via -1!)
    q = q.squeeze(0).squeeze(1).transpose(0, 1).reshape(-1, N_KV_HEADS, GQA_GROUP, D_HEAD)
    q = q.permute(1, 0, 2, 3).reshape(N_KV_HEADS, -1, D_HEAD)
    k_n = k_new.squeeze(0).squeeze(1).reshape(N_KV_HEADS, D_HEAD, -1)
    v_n = v_new.squeeze(0).squeeze(1).transpose(0, 1).reshape(-1, N_KV_HEADS, D_HEAD).transpose(0, 1)
    k_full = torch.cat([k_cache, k_n], dim=2)                  # [8, 64, CTX_LEN]
    v_full = torch.cat([v_cache, v_n], dim=1)                  # [8, CTX_LEN, 64]
    scores = torch.matmul(q, k_full) * self.scale              # [8, 2*V, CTX_LEN]
    probs = F.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v_full)                          # [8, 2*V, 64]
    ctx = ctx.reshape(N_KV_HEADS, -1, GQA_GROUP, D_HEAD).permute(1, 0, 2, 3).reshape(-1, D_MODEL)
    ctx_4d = ctx.transpose(0, 1).unsqueeze(0).unsqueeze(2)     # [1, D, 1, V]
    return self.o_proj(ctx_4d)


class SwiGLUFFNCoreQNN(nn.Module):
  def __init__(self, d_model: int = D_MODEL, d_ff: int = D_FF_DDL):
    super().__init__()
    self.w_gate = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_up = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_down = nn.Conv2d(d_ff, d_model, kernel_size=1, bias=False)
    _init_incompressible(self.w_gate.weight)
    _init_incompressible(self.w_up.weight)
    _init_incompressible(self.w_down.weight)

  def forward(self, x_4d: torch.Tensor) -> torch.Tensor:
    return self.w_down(F.silu(self.w_gate(x_4d)) * self.w_up(x_4d))


class VanillaLFM25BlockQNN(nn.Module):
  def __init__(self, layer_type: str, d_ff: int = D_FF_VANILLA):
    super().__init__()
    self.layer_type = layer_type
    self.norm1_w = nn.Parameter(torch.ones(1, D_MODEL, 1, 1))
    self.norm2_w = nn.Parameter(torch.ones(1, D_MODEL, 1, 1))
    self.mixer = ShortConvCoreQNN(D_MODEL) if layer_type == "conv" else GQAAttnCoreQNN(D_MODEL)
    self.ffn = SwiGLUFFNCoreQNN(D_MODEL, d_ff)

  def forward(
      self, x_4d: torch.Tensor, conv_state: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor
  ) -> torch.Tensor:
    h = _rms_norm_c(x_4d, self.norm1_w)
    if self.layer_type == "conv":
      x_4d = x_4d + self.mixer(h, conv_state)
    else:
      x_4d = x_4d + self.mixer(h, k_cache, v_cache)
    return x_4d + self.ffn(_rms_norm_c(x_4d, self.norm2_w))


class Slot0HigherRankDDLRouterQNN(nn.Module):
  """Slot-0 router (`s0 = M_norm[:, 0, :]`, NO stream pooling!) generating:
     - `n_ports` L2-normalized MRead ports R [V, P, 12]
     - `n_ports` L2-normalized DDL write keys K [V, P, 12]
     - `n_ports` DDL erase/write gates beta in (0, 2) [V, P, 1]
  """

  def __init__(self, n_ports: int):
    super().__init__()
    self.n_ports = n_ports
    self.r_proj = nn.Linear(SLOT_DIM, n_ports * N_SLOTS, bias=False)
    self.k_proj = nn.Linear(SLOT_DIM, n_ports * N_SLOTS, bias=False)
    self.beta_proj = nn.Linear(SLOT_DIM, n_ports, bias=True)
    self.r_static = nn.Parameter(torch.randn(1, n_ports, N_SLOTS) * 0.25)
    self.k_static = nn.Parameter(torch.randn(1, n_ports, N_SLOTS) * 0.25)
    _init_incompressible(self.r_proj.weight)
    _init_incompressible(self.k_proj.weight)
    _init_incompressible(self.beta_proj.weight)
    nn.init.constant_(self.beta_proj.bias, -1.0)

  def forward(self, s0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # s0: [V, SLOT_DIM]
    r_ports = _l2_norm_last(self.r_static + self.r_proj(s0).reshape(-1, self.n_ports, N_SLOTS))
    k_keys = _l2_norm_last(self.k_static + self.k_proj(s0).reshape(-1, self.n_ports, N_SLOTS))
    beta = 2.0 * torch.sigmoid(self.beta_proj(s0)).reshape(-1, self.n_ports, 1)
    return r_ports, k_keys, beta


class DDLModifiedLFM25BlockQNN(nn.Module):
  """Modified LFM2.5 block: M [V, 12, 256] + Slot-0 routing (no pooling) +
     Post-RMSNorm before Higher-Rank DDL write + MIMO-FFN (K=1,2,3, 4 slots in/out per branch).
  """

  def __init__(self, layer_type: str, k_branches: int, d_ff: int = D_FF_DDL):
    super().__init__()
    self.layer_type = layer_type
    self.k = k_branches
    self.kn = k_branches * N_CHUNKS

    self.slot_norm1_w = nn.Parameter(torch.ones(1, 1, SLOT_DIM))
    self.post_sub_norm_w = nn.Parameter(torch.ones(1, 1, SLOT_DIM))
    self.sub_router = Slot0HigherRankDDLRouterQNN(N_CHUNKS)
    self.mixer = ShortConvCoreQNN(D_MODEL) if layer_type == "conv" else GQAAttnCoreQNN(D_MODEL)

    self.slot_norm2_w = nn.Parameter(torch.ones(1, 1, SLOT_DIM))
    self.post_ffn_norm_w = nn.Parameter(torch.ones(1, 1, SLOT_DIM))
    self.ffn_router = Slot0HigherRankDDLRouterQNN(self.kn)
    self.ffn = SwiGLUFFNCoreQNN(D_MODEL, d_ff)

  def _ddl_write(
      self, m_state: torch.Tensor, k_keys: torch.Tensor, beta: torch.Tensor, v_raw: torch.Tensor, post_w: torch.Tensor
  ) -> torch.Tensor:
    # Post-RMSNorm BEFORE Higher-Rank DDL write:
    # M <- M + K^T (beta * (RMSNorm(V_new) - K M))
    v_norm = _rms_norm_last(v_raw, post_w)                    # [V, P, 256]
    proj = torch.matmul(k_keys, m_state)                      # [V, P, 256]
    delta = beta * (v_norm - proj)                            # [V, P, 256]
    return m_state + torch.matmul(k_keys.transpose(1, 2), delta)

  def forward(
      self, m_state: torch.Tensor, conv_state: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor
  ) -> torch.Tensor:
    # m_state: [V, 12, 256]
    # 1. Token Mixer (ShortConv or GQA 16:8) with Slot-0 MRead & Rank-4 Higher-Rank DDL Write
    mn1 = _rms_norm_last(m_state, self.slot_norm1_w)
    r_sub, k_sub, beta_sub = self.sub_router(mn1[:, 0, :])
    x_sub = torch.matmul(r_sub, mn1).reshape(-1, D_MODEL).transpose(0, 1).unsqueeze(0).unsqueeze(2)
    if self.layer_type == "conv":
      y_sub = self.mixer(x_sub, conv_state)
    else:
      y_sub = self.mixer(x_sub, k_cache, v_cache)
    v_sub = y_sub.squeeze(0).squeeze(1).transpose(0, 1).reshape(-1, N_CHUNKS, SLOT_DIM)
    m_state = self._ddl_write(m_state, k_sub, beta_sub, v_sub, self.post_sub_norm_w)

    # 2. MIMO-FFN (K=1,2,3) with Slot-0 MRead & Rank-4K Higher-Rank DDL Write (4/12, 8/12, 12/12!)
    mn2 = _rms_norm_last(m_state, self.slot_norm2_w)
    r_ffn, k_ffn, beta_ffn = self.ffn_router(mn2[:, 0, :])
    # [V, 4K, 256] -> [V*K, 1024] -> [1, 1024, 1, V*K]
    u_ffn = torch.matmul(r_ffn, mn2).reshape(-1, D_MODEL).transpose(0, 1).unsqueeze(0).unsqueeze(2)
    y_ffn = self.ffn(u_ffn)                                   # [1, 1024, 1, V*K]
    v_ffn = y_ffn.squeeze(0).squeeze(1).transpose(0, 1).reshape(-1, self.kn, SLOT_DIM)
    return self._ddl_write(m_state, k_ffn, beta_ffn, v_ffn, self.post_ffn_norm_w)


class LFM25HalfBackboneQNN(nn.Module):
  """8-layer exact half-backbone (5 ShortConv + 3 GQA, scaled x2.0 -> 16L LFM2.5-270M)."""

  def __init__(self, variant: str):
    super().__init__()
    self.variant = variant
    self.layer_types = HALF_LAYER_TYPES
    if variant == "vanilla":
      self.blocks = nn.ModuleList([VanillaLFM25BlockQNN(lt, D_FF_VANILLA) for lt in self.layer_types])
    else:
      k_map = {"ddl_k1": 1, "ddl_k2": 2, "ddl_k3": 3}
      k = k_map[variant]
      self.blocks = nn.ModuleList([DDLModifiedLFM25BlockQNN(lt, k, D_FF_DDL) for lt in self.layer_types])

  def forward(
      self, state: torch.Tensor, conv_states: torch.Tensor, k_caches: torch.Tensor, v_caches: torch.Tensor
  ) -> torch.Tensor:
    # conv_states: [5, 1024, 1, 2]; k_caches: [3, 8, 64, 512]; v_caches: [3, 8, 512, 64]
    ci = 0
    ai = 0
    for blk in self.blocks:
      if blk.layer_type == "conv":
        cs = conv_states[ci : ci + 1]   # [1, 1024, 1, 2]
        state = blk(state, cs, k_caches[0], v_caches[0])
        ci += 1
      else:
        state = blk(state, conv_states[0:1], k_caches[ai], v_caches[ai])
        ai += 1
    return state


def count_params(mod: nn.Module) -> int:
  return sum(p.numel() for p in mod.parameters())


def _retry(fn: Any, label: str, max_tries: int = 8) -> Any:
  for attempt in range(max_tries):
    try:
      return fn()
    except Exception as exc:
      if attempt == max_tries - 1:
        raise
      wait = min(30, 3 * (attempt + 1))
      print(f"  [NET-RETRY {attempt+1}/{max_tries}] {label}: {type(exc).__name__} -> sleeping {wait}s", flush=True)
      time.sleep(wait)


def parse_profile_summary(profile: dict[str, Any]) -> dict[str, Any]:
  es = profile.get("execution_summary", {})
  est_us = es.get("estimated_inference_time", None)
  details = profile.get("execution_detail", [])
  unit_counts: dict[str, int] = {}
  unit_us: dict[str, float] = {}
  fallback_ops: list[str] = []
  for op in details:
    cu = str(op.get("compute_unit", "UNKNOWN"))
    et = float(op.get("execution_time", 0.0))
    unit_counts[cu] = unit_counts.get(cu, 0) + 1
    unit_us[cu] = unit_us.get(cu, 0.0) + et
    if cu != "NPU":
      fallback_ops.append(f"{op.get('type', '?')}({cu})")
  return {
      "inference_ms_8L": (float(est_us) / 1000.0) if est_us is not None else None,
      "inference_ms_16L_est": (float(est_us) / 1000.0 * FULL_SCALE) if est_us is not None else None,
      "peak_mem_bytes": es.get("estimated_inference_peak_memory", None),
      "first_load_peak_range": es.get("first_load_memory_peak_range", None),
      "compute_unit_ops": unit_counts,
      "compute_unit_ms": {k: round(v / 1000.0, 4) for k, v in unit_us.items()},
      "non_npu_ops": fallback_ops[:12],
  }


def wait_jobs_map(jobs: dict[Any, Any], tag: str) -> dict[Any, Any]:
  pending = dict(jobs)
  out: dict[Any, Any] = {}
  t_log = time.time()
  while pending:
    for k in list(pending.keys()):
      j = pending[k]
      st = _retry(j.get_status, f"{tag}.status({k})")
      if st.finished:
        del pending[k]
        if st.success:
          out[k] = _retry(j.get_target_model, f"{tag}.target({k})")
        else:
          print(f"  [{tag} WARN] failed {k}: {st.message} ({j.url})", flush=True)
    if pending:
      if time.time() - t_log > 40:
        print(f"  [{tag}] done={len(out)}/{len(jobs)} pending={len(pending)}", flush=True)
        t_log = time.time()
      time.sleep(5)
  return out


def make_example_inputs(variant: str, v_tok: int, dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, ...]:
  if variant == "vanilla":
    state = torch.randn(1, D_MODEL, 1, v_tok, dtype=dtype) * 0.2
  else:
    state = torch.randn(v_tok, N_SLOTS, SLOT_DIM, dtype=dtype) * 0.2
  conv_states = torch.randn(5, D_MODEL, 1, CONV_L_CACHE - 1, dtype=dtype) * 0.2
  k_caches = torch.randn(3, N_KV_HEADS, D_HEAD, CTX_LEN - v_tok, dtype=dtype) * 0.2
  v_caches = torch.randn(3, N_KV_HEADS, CTX_LEN - v_tok, D_HEAD, dtype=dtype) * 0.2
  return state, conv_states, k_caches, v_caches


def make_input_specs(variant: str, v_tok: int, in_dtype: str = "float16") -> dict[str, tuple[tuple[int, ...], str]]:
  state_shape = (1, D_MODEL, 1, v_tok) if variant == "vanilla" else (v_tok, N_SLOTS, SLOT_DIM)
  return {
      "state": (state_shape, in_dtype),
      "conv_states": ((5, D_MODEL, 1, CONV_L_CACHE - 1), in_dtype),
      "k_caches": ((3, N_KV_HEADS, D_HEAD, CTX_LEN - v_tok), in_dtype),
      "v_caches": ((3, N_KV_HEADS, CTX_LEN - v_tok, D_HEAD), in_dtype),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--local-verify", action="store_true", help="Verify shapes, params, and single-trace dynamic V locally")
  ap.add_argument("--gate", action="store_true", help="Fast S26 Ultra NPU residency & DRAM physics gate (vanilla + ddl_k2, V=1, w4a8)")
  ap.add_argument("--reuse-model-ids", type=str, default="", help="Comma-separated var=model_id pairs to skip re-uploading FP16 weights")
  ap.add_argument("--devices", type=str, default=",".join(DEFAULT_DEVICES))
  ap.add_argument("--variants", type=str, default=",".join(DEFAULT_VARIANTS))
  ap.add_argument("--vs", type=str, default=",".join(map(str, DEFAULT_VS)))
  ap.add_argument("--precisions", type=str, default=",".join(DEFAULT_PRECISIONS))
  ap.add_argument("--out", type=str, default=str(Path(__file__).parent / "qualcomm_aihub_lfm25_ddl_results.json"))
  args = ap.parse_args()

  variants = [x.strip() for x in args.variants.split(",") if x.strip()]
  vs = [int(x.strip()) for x in args.vs.split(",") if x.strip()]
  precs = [x.strip().lower() for x in args.precisions.split(",") if x.strip()]
  dev_names = [x.strip() for x in args.devices.split(",") if x.strip()]
  reuse_map: dict[str, str] = {}
  for kv in args.reuse_model_ids.split(","):
    if "=" in kv:
      k, v = kv.split("=", 1)
      reuse_map[k.strip()] = v.strip()

  if args.gate:
    dev_names = ["Samsung Galaxy S26 Ultra"]
    variants = ["vanilla", "ddl_k2"]
    vs = [1]
    precs = ["w4a8"]

  if args.local_verify:
    print("=== Local Shape, Param, and Single-Trace Dynamic-V FP16 Verification (8L -> x2 = 16L LFM2.5-270M) ===")
    for var in variants:
      torch.manual_seed(42)
      mod = LFM25HalfBackboneQNN(var).eval().half()
      p8 = count_params(mod)
      p16_non_emb = p8 * 2 + (0 if var == "vanilla" else D_MODEL * N_SLOTS * SLOT_DIM)
      p16_total = p16_non_emb + 65536 * D_MODEL
      # Trace ONCE at V=4, then verify it runs cleanly on V=1, 4, 8!
      ex_trace = make_example_inputs(var, 4, torch.float16)
      with torch.no_grad():
        tr = torch.jit.trace(mod, ex_trace)
        for v_tok in vs:
          ex = make_example_inputs(var, v_tok, torch.float16)
          y = tr(*ex)
          assert y.shape == ex[0].shape and torch.isfinite(y).all()
      print(f"  {var:<8} | 8L={p8/1e6:6.2f}M (W4={p8*0.5/1e6:5.1f}MB) | 16L non-emb={p16_non_emb/1e6:6.2f}M | 16L total={p16_total/1e6:6.2f}M | 1-trace dynamic V={vs} OK")
    return

  import qai_hub as hub
  from qai_hub import QuantizeDtype

  dtype_map = {
      "w4a16": (QuantizeDtype.INT4, QuantizeDtype.INT16),
      "w4a8": (QuantizeDtype.INT4, QuantizeDtype.INT8),
      "w8a8": (QuantizeDtype.INT8, QuantizeDtype.INT8),
  }
  devices = [hub.Device(n) for n in dev_names]
  ref_dev = devices[0]
  out_path = Path(args.out if not args.gate else str(Path(args.out).with_name("qualcomm_aihub_lfm25_ddl_gate.json")))
  t0 = time.time()

  results: dict[str, Any] = {
      "architecture": "LFM2.5-270M (10 ShortConv L_cache=3 + 6 GQA 16:8 @ ctx=512, d=1024)",
      "ddl_spec": "M [12x256], Per-256 RMSNorm, Slot-0 routing (no pooling), Post-RMSNorm before Higher-Rank DDL write, 4 slots in/out per FFN branch",
      "layers_profiled": len(HALF_LAYER_TYPES),
      "scale_to_16L": FULL_SCALE,
      "devices": dev_names,
      "variants": variants,
      "vs": vs,
      "precisions": precs,
      "params_8L": {},
      "uploaded_model_ids": {},
      "runs": {},
  }

  # 1. Upload ONE single FP16 TorchScript model per variant (reused across ALL V in {1, 4, 8}!)
  uploaded_fp16: dict[str, Any] = {}
  for var in variants:
    torch.manual_seed(42)
    mod = LFM25HalfBackboneQNN(var).eval().half()
    p8 = count_params(mod)
    results["params_8L"][var] = p8
    if var in reuse_map:
      up_m = _retry(lambda mid=reuse_map[var]: hub.get_model(mid), f"get_model({var})")
      print(f"  [REUSE] {var} -> model_id={up_m.model_id}", flush=True)
    else:
      ex = make_example_inputs(var, 4, torch.float16)
      with torch.no_grad():
        tr_fp16 = torch.jit.trace(mod, ex)
      print(f"  [UPLOAD] {var} SINGLE FP16 ({p8/1e6:.2f}M params = {p8*2/1e6:.1f} MB FP16)...", flush=True)
      up_m = _retry(
          lambda m=tr_fp16, n=f"lfm25_{var}_8L_dynV_fp16": hub.upload_model(m, name=n),
          f"upload({var})",
      )
      print(f"  [UPLOADED] {var} -> model_id={up_m.model_id} (save for --reuse-model-ids!)", flush=True)
    uploaded_fp16[var] = up_m
    results["uploaded_model_ids"][var] = up_m.model_id

  # 2. Submit ONNX intermediate compiles (per variant x V, float16 input_specs matching FP16 weights!)
  onnx_jobs: dict[tuple[str, int], Any] = {}
  for var, up_m in uploaded_fp16.items():
    for v_tok in vs:
      onnx_jobs[(var, v_tok)] = _retry(
          lambda m=up_m, sp=make_input_specs(var, v_tok, "float16"), n=f"lfm25_{var}_V{v_tok}_onnx": hub.submit_compile_job(
              model=m, device=ref_dev, input_specs=sp, options="--target_runtime onnx", name=n,
          ),
          f"onnx({var},V={v_tok})",
      )
  print(f"  Scheduled {len(onnx_jobs)} ONNX compiles...", flush=True)
  onnx_models = wait_jobs_map(onnx_jobs, "ONNX")

  # 3. Submit Quantize jobs (per variant x V x prec, float16 calib!)
  quant_jobs: dict[tuple[str, int, str], Any] = {}
  for (var, v_tok), om in onnx_models.items():
    rng = np.random.default_rng(100 + v_tok)
    s_shape = (1, D_MODEL, 1, v_tok) if var == "vanilla" else (v_tok, N_SLOTS, SLOT_DIM)
    calib = {
        "state": [(rng.standard_normal(s_shape) * 0.2).astype(np.float16) for _ in range(2)],
        "conv_states": [(rng.standard_normal((5, D_MODEL, 1, CONV_L_CACHE - 1)) * 0.2).astype(np.float16) for _ in range(2)],
        "k_caches": [(rng.standard_normal((3, N_KV_HEADS, D_HEAD, CTX_LEN - v_tok)) * 0.2).astype(np.float16) for _ in range(2)],
        "v_caches": [(rng.standard_normal((3, N_KV_HEADS, CTX_LEN - v_tok, D_HEAD)) * 0.2).astype(np.float16) for _ in range(2)],
    }
    for prec in precs:
      w_dt, a_dt = dtype_map[prec]
      quant_jobs[(var, v_tok, prec)] = _retry(
          lambda m=om, c=calib, wd=w_dt, ad=a_dt, n=f"lfm25_{var}_V{v_tok}_{prec}_q": hub.submit_quantize_job(
              model=m, calibration_data=c, weights_dtype=wd, activations_dtype=ad, name=n,
          ),
          f"quant({var},V={v_tok},{prec})",
      )
  print(f"  Scheduled {len(quant_jobs)} Quantize jobs...", flush=True)
  quant_models = wait_jobs_map(quant_jobs, "QUANT")

  # 4. Pipeline QNN HTP compile + real-device profile across all devices
  pending_c: dict[tuple[str, str, str, int], tuple[Any, Any]] = {}
  compile_urls: dict[tuple[str, str, str, int], str] = {}
  for dev in devices:
    dtag = dev.name.replace(" ", "_")[:14]
    for (var, v_tok, prec), qm in quant_models.items():
      key = (dev.name, prec, var, v_tok)
      sp = make_input_specs(var, v_tok, "float16")
      cj = _retry(
          lambda m=qm, d=dev, s=sp, n=f"lfm25_{dtag}_{prec}_{var}_V{v_tok}_c": hub.submit_compile_job(
              model=m, device=d, input_specs=s,
              options="--target_runtime precompiled_qnn_onnx --quantize_io --truncate_64bit_io", name=n,
          ),
          f"compile_qnn({key})",
      )
      pending_c[key] = (cj, dev)
      compile_urls[key] = cj.url

  total_jobs = len(pending_c)
  print(f"  Scheduled {total_jobs} QNN HTP compiles; pipelining real-device profiles...", flush=True)
  pending_p: dict[tuple[str, str, str, int], Any] = {}
  done: dict[tuple[str, str, str, int], dict[str, Any]] = {}

  def save_progress() -> None:
    runs: dict[str, Any] = {}
    for (dev_n, prec, var, v_tok), rec in done.items():
      p8 = results["params_8L"][var]
      b_wt = 0.5 if prec.startswith("w4") else 1.0
      row = dict(rec)
      if row.get("inference_ms_8L"):
        row["eff_gbps"] = round((p8 * b_wt / 1e9) / (row["inference_ms_8L"] / 1000.0), 2)
      runs.setdefault(dev_n, {}).setdefault(prec, {}).setdefault(var, {})[f"V{v_tok}"] = row
    results["runs"] = runs
    out_path.write_text(json.dumps(results, indent=2))

  t_log = time.time()
  while pending_c or pending_p:
    for key in list(pending_c.keys()):
      cj, dev = pending_c[key]
      st = _retry(cj.get_status, f"c_stat({key})")
      if st.finished:
        del pending_c[key]
        if not st.success:
          done[key] = {"error": f"compile_failed: {st.message}", "compile_url": compile_urls[key]}
          print(f"  [FAIL-C] {key}: {st.message}", flush=True)
          save_progress()
        else:
          dtag = dev.name.replace(" ", "_")[:14]
          tgt = _retry(cj.get_target_model, f"c_tgt({key})")
          pj = _retry(
              lambda t=tgt, d=dev, n=f"lfm25_{dtag}_{key[1]}_{key[2]}_V{key[3]}_p": hub.submit_profile_job(
                  model=t, device=d, name=n,
              ),
              f"submit_p({key})",
          )
          pending_p[key] = pj

    for key in list(pending_p.keys()):
      pj = pending_p[key]
      st = _retry(pj.get_status, f"p_stat({key})")
      if st.finished:
        del pending_p[key]
        if not st.success:
          done[key] = {"error": f"profile_failed: {st.message}", "profile_url": pj.url, "compile_url": compile_urls[key]}
          print(f"  [FAIL-P] {key}: {st.message}", flush=True)
        else:
          prof = _retry(pj.download_profile, f"dl_prof({key})")
          parsed = parse_profile_summary(prof)
          parsed["profile_url"] = pj.url
          parsed["compile_url"] = compile_urls[key]
          done[key] = parsed
          p8 = results["params_8L"][key[2]]
          b_wt = 0.5 if key[1].startswith("w4") else 1.0
          gbps = (p8 * b_wt / 1e9) / (parsed["inference_ms_8L"] / 1000.0) if parsed["inference_ms_8L"] else 0.0
          print(
              f"  [DONE {len(done)}/{total_jobs}] {key[0]:<25} | {key[1]:<5} | {key[2]:<7} | V={key[3]} | "
              f"8L={parsed['inference_ms_8L']:6.3f}ms -> 16L={parsed['inference_ms_16L_est']:6.2f}ms | "
              f"BW={gbps:5.1f}GB/s | ops={parsed['compute_unit_ops']} | non_npu={parsed['non_npu_ops']}",
              flush=True,
          )
        save_progress()

    if pending_c or pending_p:
      if time.time() - t_log > 45:
        print(f"  [...] done={len(done)}/{total_jobs} | compiling={len(pending_c)} | profiling={len(pending_p)}", flush=True)
        t_log = time.time()
      time.sleep(5)

  save_progress()
  print(f"\nALL DONE in {(time.time() - t0)/60.0:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
  main()
