"""Pure-PyTorch Kaggle T4x2 Experiment: Control-less Loom + Slot-0 Routing + Edge MIMO-FFN.

Strictly parameter-aligned, iso-d, iso-3x-residual-width ablation comparing:
  1. `baseline`       : Da Xiao LoomFormer (Control Stream `x` [d] + Matrix `M` [8 x 96], SISO K=1)
  2. `controlless_k1` : No `x`, Matrix-only `M` [12 x 96] + Per-96 RMSNorm + Slot-0 routing (SISO K=1)
  3. `mimo_k2`        : No `x`, Matrix-only `M` [12 x 96] + Per-96 RMSNorm + Slot-0 routing (MIMO K=2)
  4. `mimo_k4`        : (Optional) Same as `mimo_k2` with MIMO K=4 shared-FFN branches

Key architectural choices (Method 1 — Da Xiao exact hard-split RoPE/NoPE):
  - `d_model = 384`, `d_slot = 96`, `d_rope = 32` -> `d_qk = 128`, `d_v = 96`, `n_heads = 4`, `n_kv_heads = 1` (MQA4)
  - Total residual stream width is strictly `3 * d_model = 1152` across all arms:
      * `baseline`: `x` (384) + `M` (8 x 96 = 768) = 1152
      * `controlless_*` / `mimo_*`: `M` (12 x 96 = 1152), zero `x`
  - Attention hard-splits `Q = [RoPE(RMS32(q_rope)), RMS96(q_m)]`, `K = [RoPE(RMS32(k_rope)), RMS96(k_m)]`,
    `V = v_m` (96-dim). In `baseline`, `q_rope/k_rope/gate` come from `x`; in `controlless`/`mimo`, they
    come from a 384-dim `pseudo_x` synthesized by Slot-0 `MRead` (4 x 96).
  - SwiGLU FFN with per-branch smooth softcap (`cap * tanh(z / cap)`, default `cap = 8.0`), fused single-core:
      * `baseline` (YAM v4 fused dual-head): shared `W_gate/W_up` + `W_down_fused -> 384 + 4x96 = 768`
        (writing `4` slots into `8`-slot `M` = exact 50% LoomPythia write rank; last layer `write_m=False` outputs `384`).
      * `controlless_k1 / mimo_k2`: shared `W_gate/W_up` + `W_down -> 6x96 = 576` per branch
        (`K=1` writes `6/12 = 50%` rank matching LoomPythia; `K=2` writes `12/12 = 100%` exact full-rank `M` write!).
  - MIMO-FFN (`K >= 2`): Slot-0 routes `K` distinct 384-dim inputs (`u_0..u_{K-1}`) with mutually
    independent, orthogonally initialized per-branch Read & Write ports across a shared SwiGLU FFN,
    recording pairwise input cosine similarity `cos(u_i, u_j)` as a collapse diagnostic.
  - T4 (`sm_75`) optimized: `torch.float16` + `GradScaler`, FP32 `M`/`x` carry + Per-96 RMSNorm + Slot-0
    routing + Depth-Scaled Sandwich updates, zero-padded V (`96 -> 128`) for guaranteed fused Cutlass SDPA.
  - Data: single-source HF Parquet streaming (`karpathy/climbmix-400b-shuffle`) tokenized online with the
    pruned 8K BPE (`qwen4_subset_8k.json`), evaluated on the fixed 2M-token `val_small_ids.u16`.

Example usage:
  # Local synthetic smoke test (CPU/CUDA/MPS)
  python scripts/exp_mimo_loom_t4.py --mode mimo_k2 --synthetic --tiny --max-steps 5 --no-compile

  # Inspect exact parameter alignment table across all modes
  python scripts/exp_mimo_loom_t4.py --print-alignment

  # Full T4 run (30M, d=384, L=12, 8K vocab, single-source streaming + fixed 2M val)
  python scripts/exp_mimo_loom_t4.py --mode baseline --out-dir /kaggle/working/runs/baseline --max-hours 5.0
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
  import regex as _regex_mod

  _HAS_REGEX = True
except ImportError:
  _regex_mod = None
  _HAS_REGEX = False

try:
  from mimo_loom_triton import (
      triton_mwrite_depth_scaled as _triton_mwrite_depth_scaled,
      triton_per_slot_norm_mread as _triton_per_slot_norm_mread,
      verify_triton_kernels as _verify_triton_kernels,
  )
except ImportError:
  _triton_mwrite_depth_scaled = None
  _triton_per_slot_norm_mread = None
  _verify_triton_kernels = None


# =============================================================================
# Constants & Defaults
# =============================================================================
DEFAULT_TOKENIZER_REPO = "YichengXia/qwen4-donor-8k"
DEFAULT_SUBSET_FILE = "qwen4_subset_8k.json"
DEFAULT_VAL_FILE = "val_small_ids.u16"
DEFAULT_DATA_REPO = "karpathy/climbmix-400b-shuffle"
DEFAULT_DATA_TEXT_FIELD = "text"

VALID_MODES = ("baseline", "controlless_k1", "mimo_k2", "mimo_k3", "mimo_k4")

QWEN_PRETOKEN_PATTERN_UNICODE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
QWEN_PRETOKEN_PATTERN_STDLIB = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:(?![\r\n])[\W_])?[^\W\d_]+"
    r"|\d"
    r"| ?(?:(?!\s)[\W_])+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# =============================================================================
# Standalone Cached 8K Byte-Level BPE Tokenizer (zero JAX / donor dependency)
# =============================================================================
@lru_cache(maxsize=1)
def _bytes_to_unicode_lut() -> tuple[str, ...]:
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  m = dict(zip(bs, (chr(c) for c in cs)))
  return tuple(m[i] for i in range(256))


class FastSmallBPE:
  """Fast cached Byte-Level BPE loader for `qwen4_subset_8k.json`."""

  def __init__(
      self,
      vocab: dict[str, int],
      merges: Sequence[tuple[str, str]],
      eos_token_id: int = 256,
      pretoken_pattern: str | None = None,
      max_cache: int = 131_072,
  ) -> None:
    self.vocab = {str(k): int(v) for k, v in vocab.items()}
    self.vocab_size = max(self.vocab.values()) + 1
    self.eos_token_id = int(eos_token_id)
    self.merge_ranks: dict[tuple[str, str], int] = {}
    for rank, pair in enumerate(merges):
      a, b = str(pair[0]), str(pair[1])
      if a in self.vocab and b in self.vocab and (a + b) in self.vocab:
        self.merge_ranks[(a, b)] = rank
    if _HAS_REGEX and _regex_mod is not None:
      pat = pretoken_pattern or QWEN_PRETOKEN_PATTERN_UNICODE
      self._re = _regex_mod.compile(pat)
    else:
      pat = pretoken_pattern or QWEN_PRETOKEN_PATTERN_STDLIB
      if r"\p{" in pat or r"\P{" in pat:
        pat = QWEN_PRETOKEN_PATTERN_STDLIB
      self._re = re.compile(pat)
    self._lut = _bytes_to_unicode_lut()
    self._cache: dict[str, tuple[int, ...]] = {}
    self._max_cache = int(max_cache)

  @classmethod
  def from_subset_json(cls, path: str | Path) -> "FastSmallBPE":
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    bpe = payload["small_bpe"] if "small_bpe" in payload else payload
    return cls(
        vocab=bpe["vocab"],
        merges=[(a, b) for a, b in bpe["merges"]],
        eos_token_id=int(bpe.get("eos_token_id") if bpe.get("eos_token_id") is not None else 256),
        pretoken_pattern=payload.get("pretoken_pattern") or bpe.get("pretoken_pattern"),
    )

  def _bpe_word(self, bpe_str: str) -> tuple[int, ...]:
    n = len(bpe_str)
    if n == 0:
      return ()
    if n == 1:
      return (self.vocab[bpe_str],)
    word = list(bpe_str)
    ranks = self.merge_ranks
    vocab = self.vocab
    while len(word) > 1:
      best_rank = 1 << 60
      best_pair: tuple[str, str] | None = None
      for i in range(len(word) - 1):
        r = ranks.get((word[i], word[i + 1]))
        if r is not None and r < best_rank:
          best_rank = r
          best_pair = (word[i], word[i + 1])
      if best_pair is None:
        break
      a, b = best_pair
      merged = a + b
      new_word: list[str] = []
      i = 0
      wlen = len(word)
      while i < wlen:
        if i + 1 < wlen and word[i] == a and word[i + 1] == b:
          new_word.append(merged)
          i += 2
        else:
          new_word.append(word[i])
          i += 1
      word = new_word
    return tuple(vocab[s] for s in word)

  def encode(self, text: str, add_eos: bool = True) -> list[int]:
    out: list[int] = []
    cache = self._cache
    lut = self._lut
    max_cache = self._max_cache
    for piece in self._re.findall(text):
      ids = cache.get(piece)
      if ids is None:
        bpe_str = "".join(lut[b] for b in piece.encode("utf-8"))
        ids = self._bpe_word(bpe_str)
        if len(cache) < max_cache:
          cache[piece] = ids
      out.extend(ids)
    if add_eos:
      out.append(self.eos_token_id)
    return out


# =============================================================================
# Model Configuration & Exact Iso-Parameter Alignment Solver
# =============================================================================
@dataclass
class MimoLoomConfig:
  mode: str = "controlless_k1"  # baseline | controlless_k1 | mimo_k2 | mimo_k4
  vocab_size: int = 8192
  eos_id: int = 256
  seq_len: int = 1024

  d_model: int = 384
  n_layers: int = 12
  d_ff: int = 1328

  # Da Xiao LoomFormer Method-1 geometry: RoPE(32) || NoPE(96) -> d_qk=128, d_v=96, MQA4
  d_slot: int = 96
  d_rope: int = 32
  n_heads: int = 4
  n_kv_heads: int = 1

  # Residual stream width: strictly 3x d_model (= 1152 for d=384, 768 for d=256)
  #   baseline    : x (d_model) + M (m_slots_baseline * d_slot) = 3 * d_model -> 8 slots for d=384
  #   controlless : M (m_slots_controlless * d_slot)            = 3 * d_model -> 12 slots for d=384
  m_slots: int = 12
  ctrl_rank: int = 96  # Baseline LoomPortGenerator bottleneck rank (matches Slot-0 dim = 96!)
  dyn_gate_init_bias: float = -2.0
  baseline_m_norm: str = "per_slot"  # per_slot | frobenius

  # MIMO-FFN settings: per-branch MWrite width = 50% of M slots (baseline: 4x96 / 8; controlless: 6x96 / 12 -> K=2 full-rank 12/12!)
  mimo_k: int = 1
  mimo_base_k: int = 0  # >0 when upcycling from a K=mimo_base_k checkpoint: branches [mimo_base_k..mimo_k) use LoRA-B zero-write init (W_write_new = 0)
  ffn_m_writes: int = 6
  ffn_act_cap: float = 8.0

  # General
  rope_theta: float = 10_000.0
  tie_embeddings: bool = True
  rms_norm_eps: float = 1e-5
  pad_v_for_sdpa: bool = True  # Pad V from 96 -> 128 for guaranteed fused Cutlass SDPA on T4
  use_triton_m_ops: bool = False  # Disabled by default (full-graph torch.compile + FP16 bmm is faster on T4 sm_75)
  fp16_m_bmm: bool = True  # Use FP16 Tensor Core bmm (FP32 accum) for MRead/MWrite while keeping M/norms/routing FP32
  ce_chunk_tokens: int = 0  # Unchunked CE fits easily in T4 16GB for V=8192 (set >0 e.g. 2048 for huge vocabs)

  def __post_init__(self) -> None:
    if self.mode not in VALID_MODES:
      raise ValueError(f"Unknown mode={self.mode!r}; expected one of {VALID_MODES}")
    if self.n_heads % self.n_kv_heads != 0:
      raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
    if self.d_rope % 2 != 0:
      raise ValueError(f"d_rope ({self.d_rope}) must be even")
    if self.d_model % self.d_slot != 0:
      raise ValueError(
          f"d_model ({self.d_model}) must be divisible by d_slot ({self.d_slot}) for exact slot packing "
          f"(e.g., d=384 with d_slot=96 -> 4 slices/vector)"
      )
    if self.mode == "baseline" and self.mimo_k != 1:
      raise ValueError("baseline mode requires mimo_k == 1")
    if self.mimo_k < 1:
      raise ValueError(f"mimo_k ({self.mimo_k}) must be >= 1")
    if self.baseline_m_norm not in ("per_slot", "frobenius"):
      raise ValueError(f"Unknown baseline_m_norm={self.baseline_m_norm!r}")

  @property
  def is_baseline(self) -> bool:
    return self.mode == "baseline"

  @property
  def d_qk(self) -> int:
    return self.d_rope + self.d_slot

  @property
  def n_vec_slots(self) -> int:
    """Number of `d_slot`-dim vectors concatenated to form one `d_model`-dim vector (4 for d=384, d_slot=96)."""
    return self.d_model // self.d_slot

  @property
  def total_residual_dim(self) -> int:
    if self.is_baseline:
      return self.d_model + self.m_slots * self.d_slot
    return self.m_slots * self.d_slot


def default_mode_k(mode: str) -> int:
  if mode in ("baseline", "controlless_k1"):
    return 1
  if mode == "mimo_k2":
    return 2
  if mode == "mimo_k3":
    return 3
  if mode == "mimo_k4":
    return 4
  raise ValueError(f"Unknown mode={mode!r}")


def default_m_slots(mode: str, d_model: int, d_slot: int, resid_mult: int = 3) -> int:
  total_dim = resid_mult * d_model
  if mode == "baseline":
    rem = total_dim - d_model
    if rem <= 0 or rem % d_slot != 0:
      raise ValueError(f"Cannot divide (resid_mult-1)*d_model={rem} evenly by d_slot={d_slot}")
    return rem // d_slot
  if total_dim % d_slot != 0:
    raise ValueError(f"Cannot divide resid_mult*d_model={total_dim} evenly by d_slot={d_slot}")
  return total_dim // d_slot


# =============================================================================
# Core FP32 Math Primitives (T4-Safe Mixed Precision)
# =============================================================================
def _no_autocast(device: torch.device):
  dev_type = "cuda" if device.type == "cuda" else "cpu"
  return torch.amp.autocast(device_type=dev_type, enabled=False)


def rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  with _no_autocast(x.device):
    x_f32 = x.float()
    return x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)


def m_rms_norm(m: torch.Tensor, mode: str = "per_slot", eps: float = 1e-5) -> torch.Tensor:
  """Normalize `M [B, T, S, d_slot]` in FP32 (`per_slot` = axis=-1, `frobenius` = axis=(-2,-1))."""
  with _no_autocast(m.device):
    m_f32 = m.float()
    dims: int | tuple[int, int] = -1 if mode == "per_slot" else (-2, -1)
    return m_f32 * torch.rsqrt(m_f32.pow(2).mean(dim=dims, keepdim=True) + eps)


def l2_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  with _no_autocast(x.device):
    x_f32 = x.float()
    return x_f32 * torch.rsqrt(x_f32.pow(2).sum(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
  """FP32 RMSNorm (explicitly disables autocast) returning input dtype."""

  def __init__(self, dim: int, eps: float = 1e-5) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    with _no_autocast(x.device):
      x_f32 = x.float()
      y = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
      return (y * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
  """Precomputed RoPE cos/sin table for `d_rope` dims (FP32)."""

  def __init__(self, dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
    super().__init__()
    half = dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self._build_cache(max_seq_len)

  def _build_cache(self, seq_len: int) -> None:
    pos = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
    freqs = torch.outer(pos, self.inv_freq)  # [T, half]
    self.register_buffer("cos_cached", freqs.cos(), persistent=False)
    self.register_buffer("sin_cached", freqs.sin(), persistent=False)

  def apply(self, x: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to `x [B, T, H, d_rope]` in strict FP32, returning `x.dtype`."""
    t_len = x.shape[1]
    if t_len > self.cos_cached.shape[0]:
      self._build_cache(t_len)
    with _no_autocast(x.device):
      cos = self.cos_cached[:t_len].view(1, t_len, 1, -1)
      sin = self.sin_cached[:t_len].view(1, t_len, 1, -1)
      x_f32 = x.float()
      half = x_f32.shape[-1] // 2
      x1, x2 = x_f32[..., :half], x_f32[..., half:]
      y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
      return y.to(x.dtype)


def _init_distinct_static_ports(n_ports: int, n_slots: int) -> torch.Tensor:
  """Orthogonal / block-orthogonal static port init so multi-head & MIMO branches start distinct.

  For `n_ports <= n_slots` (e.g. MIMO K=2: 8 read ports in R^12), rows are strictly orthonormal
  (`P @ P^T = I`), guaranteeing `cos(u_0, u_1) ~ 0` at step 0! For `n_ports > n_slots`, chunks of
  `n_slots` rows are each independently QR-orthonormalized so every branch spans distinct directions.
  """
  rows: list[torch.Tensor] = []
  rem = n_ports
  while rem > 0:
    take = min(rem, n_slots)
    mat = torch.randn(n_slots, n_slots, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    rows.append(q[:take])
    rem -= take
  return torch.cat(rows, dim=0)


class BaselinePortGenerator(nn.Module):
  """Da Xiao / Loom-YAM control-stream port generator from `x_n [B, T, d_model]` -> `[B, T, P, S]` (FP32)."""

  def __init__(
      self,
      d_in: int,
      n_ports: int,
      n_slots: int,
      ctrl_rank: int,
      dyn_gate_init_bias: float = -2.0,
      eps: float = 1e-5,
  ) -> None:
    super().__init__()
    self.n_ports = n_ports
    self.n_slots = n_slots
    self.w_ctrl_down = nn.Linear(d_in, ctrl_rank, bias=False)
    self.ctrl_norm = RMSNorm(ctrl_rank, eps=eps)
    self.w_ports_up = nn.Linear(ctrl_rank, n_ports * n_slots, bias=False)
    self.w_dyn_gate = nn.Linear(ctrl_rank, n_ports, bias=True)
    nn.init.zeros_(self.w_dyn_gate.weight)
    nn.init.constant_(self.w_dyn_gate.bias, dyn_gate_init_bias)
    self.static_ports = nn.Parameter(_init_distinct_static_ports(n_ports, n_slots))

  def forward(self, x_n: torch.Tensor) -> torch.Tensor:
    bsz, t_len, _ = x_n.shape
    with _no_autocast(x_n.device):
      z = self.ctrl_norm(F.linear(x_n.float(), self.w_ctrl_down.weight.float()))
      dyn = F.linear(z, self.w_ports_up.weight.float()).view(bsz, t_len, self.n_ports, self.n_slots)
      gate = torch.sigmoid(
          F.linear(z, self.w_dyn_gate.weight.float(), self.w_dyn_gate.bias.float())
      ).unsqueeze(-1)
      ports = self.static_ports.float().view(1, 1, self.n_ports, self.n_slots) + gate * dyn
      return l2_normalize_last(ports)


class Slot0PortGenerator(nn.Module):
  """Control-less Slot-0 router reading ONLY `s0 = M_norm[..., 0, :] [B, T, d_slot]` -> `[B, T, P, S]` (FP32).

  Every port `p in 0..n_ports-1` has its own decoupled static direction and dynamic weight row
  so neither across layers nor across same-layer MIMO branches are read/write ports ever tied.
  """

  def __init__(
      self,
      d_slot: int,
      n_ports: int,
      n_slots: int,
      dyn_gate_init_bias: float = -2.0,
  ) -> None:
    super().__init__()
    self.n_ports = n_ports
    self.n_slots = n_slots
    self.w_ports_up = nn.Linear(d_slot, n_ports * n_slots, bias=False)
    self.w_dyn_gate = nn.Linear(d_slot, n_ports, bias=True)
    nn.init.zeros_(self.w_dyn_gate.weight)
    nn.init.constant_(self.w_dyn_gate.bias, dyn_gate_init_bias)
    self.static_ports = nn.Parameter(_init_distinct_static_ports(n_ports, n_slots))

  def forward(self, s0_f32: torch.Tensor) -> torch.Tensor:
    bsz, t_len, _ = s0_f32.shape
    with _no_autocast(s0_f32.device):
      s0 = s0_f32.float()
      dyn = F.linear(s0, self.w_ports_up.weight.float()).view(bsz, t_len, self.n_ports, self.n_slots)
      gate = torch.sigmoid(
          F.linear(s0, self.w_dyn_gate.weight.float(), self.w_dyn_gate.bias.float())
      ).unsqueeze(-1)
      ports = self.static_ports.float().view(1, 1, self.n_ports, self.n_slots) + gate * dyn
      return l2_normalize_last(ports)


def loom_mread(
    m_norm_f32: torch.Tensor,
    read_ports_f32: torch.Tensor,
    use_fp16_bmm: bool = False,
) -> torch.Tensor:
  """Read `[B, T, P, d_slot]` from `M_norm [B, T, S, d_slot]` using `read_ports [B, T, P, S]`.

  When `use_fp16_bmm=True` on CUDA, uses FP16 Tensor Core `torch.bmm` (hardware FP32 accumulation)
  on the already unit-RMS `M_norm` & L2-normalized `read_ports`, returning FP32 with zero graph breaks.
  """
  if use_fp16_bmm and m_norm_f32.device.type == "cuda":
    bsz, t_len, p_dim, s_dim = read_ports_f32.shape
    d_dim = m_norm_f32.shape[-1]
    out = torch.bmm(
        read_ports_f32.reshape(bsz * t_len, p_dim, s_dim).to(torch.float16),
        m_norm_f32.reshape(bsz * t_len, s_dim, d_dim).to(torch.float16),
    )
    return out.float().view(bsz, t_len, p_dim, d_dim)
  with _no_autocast(m_norm_f32.device):
    return torch.einsum("btps,btsd->btpd", read_ports_f32.float(), m_norm_f32.float())


def depth_scaled_x_update(
    x_f32: torch.Tensor,
    dx: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float = 1e-5,
) -> torch.Tensor:
  with _no_autocast(x_f32.device):
    dx_f32 = dx.float()
    dx_n = dx_f32 * torch.rsqrt(dx_f32.pow(2).mean(dim=-1, keepdim=True) + eps) * post_scale.float()
    n = float(write_idx)
    alpha = math.sqrt((n - 1.0) / n)
    beta = 1.0 / math.sqrt(n)
    return alpha * x_f32.float() + beta * dx_n


def depth_scaled_m_update(
    m_f32: torch.Tensor,
    write_keys_f32: torch.Tensor,
    write_vals: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float = 1e-5,
    use_fp16_bmm: bool = False,
) -> torch.Tensor:
  """FP32 variance-preserving Depth-Scaled Sandwich `MWrite` update (`[B, T, S, d_slot]`).

  When `use_fp16_bmm=True` on CUDA, computes `delta_m = wk^T @ wv` via FP16 Tensor Core `torch.bmm`
  (FP32 accumulation), then runs Frobenius RMSNorm + `alpha*M + beta*delta_norm` in strict FP32.
  """
  if use_fp16_bmm and m_f32.device.type == "cuda":
    bsz, t_len, p_dim, s_dim = write_keys_f32.shape
    d_dim = write_vals.shape[-1]
    wk_t = write_keys_f32.reshape(bsz * t_len, p_dim, s_dim).transpose(1, 2).to(torch.float16)
    wv_h = write_vals.reshape(bsz * t_len, p_dim, d_dim).to(torch.float16)
    delta_m = torch.bmm(wk_t, wv_h).float().view(bsz, t_len, s_dim, d_dim)
  else:
    with _no_autocast(m_f32.device):
      delta_m = torch.einsum("btps,btpd->btsd", write_keys_f32.float(), write_vals.float())
  with _no_autocast(m_f32.device):
    # Frobenius RMS over (S, d_slot) preserves relative slot sparsity while keeping ||delta_m|| = O(1) for any K!
    inv = torch.rsqrt(delta_m.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
    delta_norm = delta_m * inv * post_scale.float().view(1, 1, 1, -1)
    n = float(write_idx)
    alpha = math.sqrt((n - 1.0) / n)
    beta = 1.0 / math.sqrt(n)
    return alpha * m_f32.float() + beta * delta_norm


# =============================================================================
# Shared SwiGLU FFN with Per-Branch Smooth Softcap
# =============================================================================
class CappedSwiGLUFFN(nn.Module):
  """SwiGLU FFN with per-branch smooth softcap (`cap * tanh(z / cap)` on gate & up) and configurable `d_out`."""

  def __init__(
      self,
      d_model: int,
      d_ff: int,
      d_out: int | None = None,
      act_cap: float = 8.0,
      eps: float = 1e-5,
  ) -> None:
    super().__init__()
    self.d_out = int(d_model if d_out is None else d_out)
    self.act_cap = float(act_cap)
    self.in_norm = RMSNorm(d_model, eps=eps)
    self.w_gate = nn.Linear(d_model, d_ff, bias=False)
    self.w_up = nn.Linear(d_model, d_ff, bias=False)
    self.w_down = nn.Linear(d_ff, self.d_out, bias=False)

  def forward_pre_normed(self, u_n: torch.Tensor) -> torch.Tensor:
    g = self.w_gate(u_n)
    up = self.w_up(u_n)
    if self.act_cap > 0.0:
      cap = self.act_cap
      inv_cap = 1.0 / cap
      with _no_autocast(u_n.device):
        g = (cap * torch.tanh(g.float() * inv_cap)).to(g.dtype)
        up = (cap * torch.tanh(up.float() * inv_cap)).to(up.dtype)
    return self.w_down(F.silu(g) * up)

  def forward(self, u: torch.Tensor) -> torch.Tensor:
    return self.forward_pre_normed(self.in_norm(u))


def _mqa_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pad_v_for_sdpa: bool = True,
) -> torch.Tensor:
  """MQA4 Causal SDPA with `d_qk=128, d_v=96`.

  `q`: [B, T, H_q, d_qk], `k`: [B, T, H_kv, d_qk], `v`: [B, T, H_kv, d_v].
  Pads V's last dim with zeros (`96 -> 128`) when `pad_v_for_sdpa=True` so PyTorch dispatches
  to the fused Cutlass Memory-Efficient Attention kernel on T4 (`sm_75`) with zero accuracy loss.
  """
  bsz, t_len, h_q, d_qk = q.shape
  h_kv = k.shape[2]
  d_v = v.shape[3]

  qh = q.transpose(1, 2)  # [B, H_q, T, d_qk]
  kh = k.transpose(1, 2)  # [B, H_kv, T, d_qk]
  vh = v.transpose(1, 2)  # [B, H_kv, T, d_v]

  if h_kv != h_q:
    if h_kv == 1:
      # Zero-copy MQA broadcast (avoids 4x K/V allocation & copy!)
      kh = kh.expand(bsz, h_q, t_len, d_qk)
      vh = vh.expand(bsz, h_q, t_len, d_v)
    else:
      rep = h_q // h_kv
      kh = kh.repeat_interleave(rep, dim=1)
      vh = vh.repeat_interleave(rep, dim=1)

  if pad_v_for_sdpa and d_v < d_qk:
    vh_in = F.pad(vh, (0, d_qk - d_v))
    out_h = F.scaled_dot_product_attention(qh, kh, vh_in, is_causal=True)
    out_h = out_h[..., :d_v]
  else:
    out_h = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)

  return out_h.transpose(1, 2).contiguous()  # [B, T, H_q, d_v]


# =============================================================================
# Layer Implementations: Baseline (with x) vs. Control-less / MIMO (M-only)
# =============================================================================
class BaselineLoomLayer(nn.Module):
  """Standard Da Xiao LoomFormer layer (`x` + `M`, hard-split `RoPE(32) || NoPE(96)`, MQA4, SISO K=1)."""

  def __init__(self, cfg: MimoLoomConfig, layer_idx: int) -> None:
    super().__init__()
    self.cfg = cfg
    self.layer_idx = layer_idx
    self.write_m = layer_idx < (cfg.n_layers - 1)
    self.widx_attn = 2 + 2 * layer_idx
    self.widx_ffn = 2 + 2 * layer_idx + 1

    hq, hkv, ds, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_slot, cfg.d_rope
    self.n_attn_read = 2 * hq + 2 * hkv  # q_m(hq), k_m(hkv), v_m(hkv), o_bypass(hq)
    self.n_attn_write = hq if self.write_m else 0

    self.attn_x_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    self.attn_ports = BaselinePortGenerator(
        cfg.d_model,
        self.n_attn_read + self.n_attn_write,
        cfg.m_slots,
        cfg.ctrl_rank,
        dyn_gate_init_bias=cfg.dyn_gate_init_bias,
        eps=cfg.rms_norm_eps,
    )
    self.w_q_rope = nn.Linear(cfg.d_model, hq * dr, bias=False)
    self.w_k_rope = nn.Linear(cfg.d_model, hkv * dr, bias=False)
    self.w_gate = nn.Linear(cfg.d_model, hq, bias=False)
    self.q_rope_norm = RMSNorm(dr, eps=cfg.rms_norm_eps)
    self.q_nope_norm = RMSNorm(ds, eps=cfg.rms_norm_eps)
    self.k_rope_norm = RMSNorm(dr, eps=cfg.rms_norm_eps)
    self.k_nope_norm = RMSNorm(ds, eps=cfg.rms_norm_eps)
    self.w_o = nn.Linear(hq * ds, cfg.d_model, bias=False)
    self.post_attn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
    self.post_attn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32)) if self.write_m else None

    # FFN (YAM v4 fused dual-head): shared W_gate/W_up + W_down_fused -> d_model + ffn_m_writes * d_slot
    # On the final layer (`write_m=False`), W_down projects only to `d_model` (zero dead MWrite params).
    ffn_d_out = cfg.d_model + (cfg.ffn_m_writes * ds if self.write_m else 0)
    self.ffn = CappedSwiGLUFFN(cfg.d_model, cfg.d_ff, d_out=ffn_d_out, act_cap=cfg.ffn_act_cap, eps=cfg.rms_norm_eps)
    if self.write_m:
      self.ffn_ports = BaselinePortGenerator(
          cfg.d_model,
          cfg.ffn_m_writes,
          cfg.m_slots,
          cfg.ctrl_rank,
          dyn_gate_init_bias=cfg.dyn_gate_init_bias,
          eps=cfg.rms_norm_eps,
      )
      self.post_ffn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32))
    else:
      self.ffn_ports = None
      self.post_ffn_m = None
    self.post_ffn_x = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))

  def forward(
      self,
      x_f32: torch.Tensor,
      m_f32: torch.Tensor,
      rope: RotaryEmbedding,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    bsz, t_len, _ = x_f32.shape
    hq, hkv, ds, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_slot, cfg.d_rope

    # 1. Attention sublayer
    x_n = self.attn_x_norm(x_f32)
    m_n = m_rms_norm(m_f32, mode=cfg.baseline_m_norm, eps=cfg.rms_norm_eps)
    all_ports = self.attn_ports(x_n)  # FP32 [B, T, P, S]
    reads = loom_mread(m_n, all_ports[:, :, : self.n_attn_read, :])

    q_m = reads[:, :, :hq, :]
    k_m = reads[:, :, hq : hq + hkv, :]
    v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
    o_bypass = reads[:, :, hq + 2 * hkv :, :]

    q_r = rope.apply(self.q_rope_norm(self.w_q_rope(x_n).view(bsz, t_len, hq, dr)))
    k_r = rope.apply(self.k_rope_norm(self.w_k_rope(x_n).view(bsz, t_len, hkv, dr)))
    q_np = self.q_nope_norm(q_m.to(q_r.dtype))
    k_np = self.k_nope_norm(k_m.to(k_r.dtype))

    q = torch.cat([q_r, q_np], dim=-1)  # [B, T, H_q, 128]
    k = torch.cat([k_r, k_np], dim=-1)  # [B, T, H_kv, 128]
    v = v_m.to(q.dtype)                 # [B, T, H_kv, 96]

    attn_out = _mqa_causal_sdpa(q, k, v, pad_v_for_sdpa=cfg.pad_v_for_sdpa)
    gate = torch.sigmoid(self.w_gate(x_n).float()).unsqueeze(-1)
    o_heads = attn_out.float() * gate + o_bypass.float()  # FP32 [B, T, H_q, 96]

    dx_a = self.w_o(o_heads.to(q.dtype).reshape(bsz, t_len, hq * ds))
    x_f32 = depth_scaled_x_update(x_f32, dx_a, self.post_attn_x, self.widx_attn, cfg.rms_norm_eps)
    if self.write_m:
      assert self.post_attn_m is not None
      wk_attn = all_ports[:, :, self.n_attn_read :, :]
      m_f32 = depth_scaled_m_update(m_f32, wk_attn, o_heads, self.post_attn_m, self.widx_attn, cfg.rms_norm_eps)

    # 2. FFN sublayer (YAM v4 fused dual-head: shared gate/up, decoupled W_down_x & W_down_m)
    x_ffn_n = self.ffn.in_norm(x_f32)
    ffn_out = self.ffn.forward_pre_normed(x_ffn_n)
    dx_f = ffn_out[..., : cfg.d_model]
    x_f32 = depth_scaled_x_update(x_f32, dx_f, self.post_ffn_x, self.widx_ffn, cfg.rms_norm_eps)
    if self.write_m:
      assert self.ffn_ports is not None and self.post_ffn_m is not None
      wk_f = self.ffn_ports(x_ffn_n)
      mv_f = ffn_out[..., cfg.d_model :].view(bsz, t_len, cfg.ffn_m_writes, ds)
      m_f32 = depth_scaled_m_update(m_f32, wk_f, mv_f, self.post_ffn_m, self.widx_ffn, cfg.rms_norm_eps)

    return x_f32, m_f32


class ControlLessMimoLayer(nn.Module):
  """Control-less (`M`-only, Per-96 RMSNorm) + Slot-0 routing + MIMO-FFN (`K=1, 2, 4`) layer."""

  def __init__(self, cfg: MimoLoomConfig, layer_idx: int) -> None:
    super().__init__()
    self.cfg = cfg
    self.layer_idx = layer_idx
    self.widx_attn = 2 + 2 * layer_idx
    self.widx_ffn = 2 + 2 * layer_idx + 1

    hq, hkv, ds, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_slot, cfg.d_rope
    n_px = cfg.n_vec_slots  # 4 slots -> 384-dim pseudo_x
    self.n_px = n_px
    self.n_attn_read = n_px + 2 * hq + 2 * hkv
    self.n_attn_write = hq

    # Attention Slot-0 router (decoupled per layer)
    self.attn_ports = Slot0PortGenerator(
        ds,
        self.n_attn_read + self.n_attn_write,
        cfg.m_slots,
        dyn_gate_init_bias=cfg.dyn_gate_init_bias,
    )
    self.pseudo_x_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
    self.w_q_rope = nn.Linear(cfg.d_model, hq * dr, bias=False)
    self.w_k_rope = nn.Linear(cfg.d_model, hkv * dr, bias=False)
    self.w_gate = nn.Linear(cfg.d_model, hq, bias=False)
    self.q_rope_norm = RMSNorm(dr, eps=cfg.rms_norm_eps)
    self.q_nope_norm = RMSNorm(ds, eps=cfg.rms_norm_eps)
    self.k_rope_norm = RMSNorm(dr, eps=cfg.rms_norm_eps)
    self.k_nope_norm = RMSNorm(ds, eps=cfg.rms_norm_eps)
    self.post_attn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32))

    # MIMO-FFN Slot-0 router: K * n_vec_slots Read ports + K * ffn_m_writes Write ports (all decoupled!)
    # With `ffn_m_writes = 6` on 12-slot M: K=1 writes 6/12 (50% LoomPythia ratio), K=2 writes 12/12 (exact full rank!).
    self.n_ffn_read = cfg.mimo_k * cfg.n_vec_slots
    self.n_ffn_write = cfg.mimo_k * cfg.ffn_m_writes
    self.ffn_read_ports = Slot0PortGenerator(
        ds, self.n_ffn_read, cfg.m_slots, dyn_gate_init_bias=cfg.dyn_gate_init_bias
    )
    self.ffn_write_ports = Slot0PortGenerator(
        ds, self.n_ffn_write, cfg.m_slots, dyn_gate_init_bias=cfg.dyn_gate_init_bias
    )
    self.ffn = CappedSwiGLUFFN(
        cfg.d_model, cfg.d_ff, d_out=cfg.ffn_m_writes * ds, act_cap=cfg.ffn_act_cap, eps=cfg.rms_norm_eps
    )
    self.post_ffn_m = nn.Parameter(torch.ones(ds, dtype=torch.float32))

  def forward(
      self,
      m_f32: torch.Tensor,
      rope: RotaryEmbedding,
      record_cos: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    cfg = self.cfg
    bsz, t_len, _, ds = m_f32.shape
    hq, hkv, dr = cfg.n_heads, cfg.n_kv_heads, cfg.d_rope

    # 1. Attention sublayer (Per-96 RMSNorm + Slot-0 routing -> pseudo_x + q/k/v/o_bypass)
    use_tri = cfg.use_triton_m_ops and (_triton_per_slot_norm_mread is not None) and (m_f32.device.type == "cuda")
    if use_tri:
      s0 = rms_norm_no_weight(m_f32[:, :, 0, :], eps=cfg.rms_norm_eps)
      all_ports = self.attn_ports(s0)
      reads = _triton_per_slot_norm_mread(m_f32, all_ports[:, :, : self.n_attn_read, :], cfg.rms_norm_eps)
    else:
      m_n = m_rms_norm(m_f32, mode="per_slot", eps=cfg.rms_norm_eps)
      s0 = m_n[:, :, 0, :]  # [B, T, 96] FP32
      all_ports = self.attn_ports(s0)
      reads = loom_mread(m_n, all_ports[:, :, : self.n_attn_read, :], use_fp16_bmm=cfg.fp16_m_bmm)
    wk_attn = all_ports[:, :, self.n_attn_read :, :]

    px_raw = reads[:, :, : self.n_px, :].reshape(bsz, t_len, cfg.d_model)
    pseudo_x = self.pseudo_x_norm(px_raw)

    off = self.n_px
    q_m = reads[:, :, off : off + hq, :]
    k_m = reads[:, :, off + hq : off + hq + hkv, :]
    v_m = reads[:, :, off + hq + hkv : off + hq + 2 * hkv, :]
    o_bypass = reads[:, :, off + hq + 2 * hkv :, :]

    q_r = rope.apply(self.q_rope_norm(self.w_q_rope(pseudo_x).view(bsz, t_len, hq, dr)))
    k_r = rope.apply(self.k_rope_norm(self.w_k_rope(pseudo_x).view(bsz, t_len, hkv, dr)))
    q_np = self.q_nope_norm(q_m.to(q_r.dtype))
    k_np = self.k_nope_norm(k_m.to(k_r.dtype))

    q = torch.cat([q_r, q_np], dim=-1)  # [B, T, 4, 128]
    k = torch.cat([k_r, k_np], dim=-1)  # [B, T, 1, 128]
    v = v_m.to(q.dtype)                 # [B, T, 1, 96]

    attn_out = _mqa_causal_sdpa(q, k, v, pad_v_for_sdpa=cfg.pad_v_for_sdpa)
    gate = torch.sigmoid(self.w_gate(pseudo_x).float()).unsqueeze(-1)
    o_heads = attn_out.float() * gate + o_bypass.float()  # [B, T, 4, 96] FP32
    if use_tri and _triton_mwrite_depth_scaled is not None:
      m_f32 = _triton_mwrite_depth_scaled(m_f32, wk_attn, o_heads, self.post_attn_m, self.widx_attn, cfg.rms_norm_eps)
    else:
      m_f32 = depth_scaled_m_update(
          m_f32, wk_attn, o_heads, self.post_attn_m, self.widx_attn, cfg.rms_norm_eps, use_fp16_bmm=cfg.fp16_m_bmm
      )

    # 2. MIMO-FFN sublayer (Per-96 RMSNorm + Slot-0 -> K x 384 batched through ONE shared SwiGLU FFN)
    if use_tri:
      s0_2 = rms_norm_no_weight(m_f32[:, :, 0, :], eps=cfg.rms_norm_eps)
      r_ports = self.ffn_read_ports(s0_2)   # [B, T, K*4, S]
      w_ports = self.ffn_write_ports(s0_2)  # [B, T, K*6, S]
      u_slots = _triton_per_slot_norm_mread(m_f32, r_ports, cfg.rms_norm_eps)
    else:
      m_n2 = m_rms_norm(m_f32, mode="per_slot", eps=cfg.rms_norm_eps)
      s0_2 = m_n2[:, :, 0, :]
      r_ports = self.ffn_read_ports(s0_2)   # [B, T, K*4, S]
      w_ports = self.ffn_write_ports(s0_2)  # [B, T, K*6, S]
      u_slots = loom_mread(m_n2, r_ports, use_fp16_bmm=cfg.fp16_m_bmm)  # [B, T, K*4, 96] FP32
    u = u_slots.reshape(bsz, t_len, cfg.mimo_k, cfg.d_model)  # [B, T, K, 384]

    cos_diag: torch.Tensor | None = None
    if record_cos and cfg.mimo_k >= 2:
      with torch.no_grad():
        u_unit = F.normalize(u.float(), dim=-1, eps=1e-6)  # [B, T, K, d]
        gram = torch.einsum("btid,btjd->btij", u_unit, u_unit)  # [B, T, K, K]
        iu, ju = torch.triu_indices(cfg.mimo_k, cfg.mimo_k, offset=1, device=u.device)
        cos_diag = gram[:, :, iu, ju].mean()

    # Single batched pass through shared FFN (`[B*T*K, d_model] -> [B*T*K, ffn_m_writes * d_slot]`)
    y = self.ffn(u.reshape(bsz * t_len * cfg.mimo_k, cfg.d_model))
    y_slots = y.reshape(bsz, t_len, cfg.mimo_k * cfg.ffn_m_writes, ds)
    if use_tri and _triton_mwrite_depth_scaled is not None:
      m_f32 = _triton_mwrite_depth_scaled(m_f32, w_ports, y_slots, self.post_ffn_m, self.widx_ffn, cfg.rms_norm_eps)
    else:
      m_f32 = depth_scaled_m_update(
          m_f32, w_ports, y_slots, self.post_ffn_m, self.widx_ffn, cfg.rms_norm_eps, use_fp16_bmm=cfg.fp16_m_bmm
      )

    return m_f32, cos_diag


# =============================================================================
# Full Language Model Wrapper
# =============================================================================
class MimoLoomLM(nn.Module):
  """Unified LM supporting `baseline`, `controlless_k1`, `mimo_k2`, `mimo_k4`."""

  def __init__(self, cfg: MimoLoomConfig) -> None:
    super().__init__()
    self.cfg = cfg
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
    self.m_init_proj = nn.Linear(cfg.d_model, cfg.m_slots * cfg.d_slot, bias=False)
    self.m_init_scale = nn.Parameter(torch.ones(cfg.d_slot, dtype=torch.float32))
    self.rope = RotaryEmbedding(cfg.d_rope, max_seq_len=max(cfg.seq_len, 2048), theta=cfg.rope_theta)

    if cfg.is_baseline:
      self.layers = nn.ModuleList([BaselineLoomLayer(cfg, i) for i in range(cfg.n_layers)])
      self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
      self.readout_ports = None
    else:
      self.layers = nn.ModuleList([ControlLessMimoLayer(cfg, i) for i in range(cfg.n_layers)])
      self.readout_ports = Slot0PortGenerator(
          cfg.d_slot, cfg.n_vec_slots, cfg.m_slots, dyn_gate_init_bias=cfg.dyn_gate_init_bias
      )
      self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    if cfg.tie_embeddings:
      self.lm_head.weight = self.tok_emb.weight

    self._init_weights()

  def _init_weights(self) -> None:
    std = 0.02
    nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
    for mod in self.modules():
      if isinstance(mod, nn.Linear) and mod is not self.lm_head:
        # Preserve zero-init on dynamic port gates
        if hasattr(mod, "bias") and mod.bias is not None:
          continue
        nn.init.normal_(mod.weight, mean=0.0, std=std)
    if not self.cfg.tie_embeddings:
      nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

  def forward(
      self,
      input_ids: torch.Tensor,
      targets: torch.Tensor | None = None,
      record_cos: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor | None, list[float]]:
    cfg = self.cfg
    bsz, t_len = input_ids.shape

    e = self.tok_emb(input_ids)  # [B, T, d_model]
    m_raw = self.m_init_proj(e).view(bsz, t_len, cfg.m_slots, cfg.d_slot)
    # Initialization parity (v5 plan §1.1): Per-Slot axis=-1 RMSNorm so all slots start dense & unit-RMS!
    m_norm_mode = cfg.baseline_m_norm if cfg.is_baseline else "per_slot"
    m_f32 = m_rms_norm(m_raw, mode=m_norm_mode, eps=cfg.rms_norm_eps) * self.m_init_scale.float().view(1, 1, 1, -1)

    cos_per_layer: list[float] = []
    if cfg.is_baseline:
      x_f32 = rms_norm_no_weight(e, eps=cfg.rms_norm_eps)
      for layer in self.layers:
        x_f32, m_f32 = layer(x_f32, m_f32, self.rope)
      h_out = self.final_norm(x_f32)
    else:
      for layer in self.layers:
        m_f32, c_val = layer(m_f32, self.rope, record_cos=record_cos)
        if c_val is not None:
          cos_per_layer.append(float(c_val.item()))
      assert self.readout_ports is not None
      use_tri = cfg.use_triton_m_ops and (_triton_per_slot_norm_mread is not None) and (m_f32.device.type == "cuda")
      if use_tri:
        ro_ports = self.readout_ports(rms_norm_no_weight(m_f32[:, :, 0, :], eps=cfg.rms_norm_eps))
        h_raw = _triton_per_slot_norm_mread(m_f32, ro_ports, cfg.rms_norm_eps).reshape(bsz, t_len, cfg.d_model)
      else:
        m_n = m_rms_norm(m_f32, mode="per_slot", eps=cfg.rms_norm_eps)
        ro_ports = self.readout_ports(m_n[:, :, 0, :])
        h_raw = loom_mread(m_n, ro_ports, use_fp16_bmm=cfg.fp16_m_bmm).reshape(bsz, t_len, cfg.d_model)
      h_out = self.final_norm(h_raw)

    if targets is not None and cfg.ce_chunk_tokens > 0 and (bsz * t_len) > cfg.ce_chunk_tokens:
      # Chunked LM-head Cross-Entropy: avoids materializing [B*T, V] FP32 logits (537 MB -> 67 MB)
      h_flat = h_out.to(self.lm_head.weight.dtype).reshape(-1, cfg.d_model)
      t_flat = targets.reshape(-1)
      n_tok = h_flat.shape[0]
      loss_sum = h_flat.new_zeros((), dtype=torch.float32)
      for st in range(0, n_tok, cfg.ce_chunk_tokens):
        ed = min(n_tok, st + cfg.ce_chunk_tokens)
        lg = self.lm_head(h_flat[st:ed])
        loss_sum = loss_sum + F.cross_entropy(lg.float(), t_flat[st:ed], reduction="sum")
      return None, loss_sum / float(n_tok), cos_per_layer

    logits = self.lm_head(h_out.to(self.lm_head.weight.dtype))
    loss: torch.Tensor | None = None
    if targets is not None:
      loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), targets.view(-1))
    return logits, loss, cos_per_layer


def count_parameters(model: nn.Module) -> dict[str, int]:
  """Exact unique parameter breakdown (handles tied embeddings accurately)."""
  seen: set[int] = set()
  total = 0
  embed = 0
  routing = 0
  ffn = 0
  attn = 0
  for name, p in model.named_parameters():
    if id(p) in seen:
      continue
    seen.add(id(p))
    n = p.numel()
    total += n
    if "tok_emb" in name or "lm_head" in name:
      embed += n
    elif "ports" in name or "m_init" in name:
      routing += n
    elif ".ffn." in name:
      ffn += n
    else:
      attn += n
  return {
      "total": total,
      "non_embed": total - embed,
      "embed": embed,
      "ffn": ffn,
      "attn": attn,
      "routing": routing,
  }


def make_aligned_config(
    mode: str,
    *,
    d_model: int = 384,
    n_layers: int = 12,
    vocab_size: int = 8192,
    eos_id: int = 256,
    seq_len: int = 1024,
    d_slot: int = 96,
    d_rope: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 1,
    baseline_d_ff: int = 1328,
    baseline_ffn_writes: int | None = None,
    controlless_ffn_writes: int | None = None,
    ffn_act_cap: float = 8.0,
    tie_embeddings: bool = True,
    baseline_m_norm: str = "per_slot",
    d_ff_override: int | None = None,
    align_step: int = 8,
) -> MimoLoomConfig:
  """Build a `MimoLoomConfig` whose total parameter count is aligned to `baseline` via `d_ff` (multiples of 8).

  By default, both `baseline` (`4` writes / `8` slots) and `controlless`/`mimo` (`6` writes / `12` slots)
  use `m_slots // 2` per-branch FFN writes (50% slot rank, matching LoomPythia's `32/64` ratio; at `K=2`,
  `2 * 6 = 12/12` gives exact full-rank `M` write!).
  """
  base_m_slots = default_m_slots("baseline", d_model, d_slot)
  base_w = base_m_slots // 2 if baseline_ffn_writes is None else int(baseline_ffn_writes)
  base_cfg = MimoLoomConfig(
      mode="baseline",
      vocab_size=vocab_size,
      eos_id=eos_id,
      seq_len=seq_len,
      d_model=d_model,
      n_layers=n_layers,
      d_ff=baseline_d_ff,
      d_slot=d_slot,
      d_rope=d_rope,
      n_heads=n_heads,
      n_kv_heads=n_kv_heads,
      m_slots=base_m_slots,
      ctrl_rank=d_slot,
      baseline_m_norm=baseline_m_norm,
      mimo_k=1,
      ffn_m_writes=base_w,
      ffn_act_cap=ffn_act_cap,
      tie_embeddings=tie_embeddings,
  )
  if mode == "baseline":
    if d_ff_override is not None:
      base_cfg.d_ff = int(d_ff_override)
    return base_cfg

  m_slots = default_m_slots(mode, d_model, d_slot)
  ctrl_w = m_slots // 2 if controlless_ffn_writes is None else int(controlless_ffn_writes)
  k = default_mode_k(mode)

  if d_ff_override is not None:
    return MimoLoomConfig(
        mode=mode,
        vocab_size=vocab_size,
        eos_id=eos_id,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        d_ff=int(d_ff_override),
        d_slot=d_slot,
        d_rope=d_rope,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        m_slots=m_slots,
        ctrl_rank=d_slot,
        mimo_k=k,
        ffn_m_writes=ctrl_w,
        ffn_act_cap=ffn_act_cap,
        tie_embeddings=tie_embeddings,
    )

  # Compute exact target total params using meta tensors (zero memory / instant!)
  with torch.device("meta"):
    target_total = count_parameters(MimoLoomLM(base_cfg))["total"]

  def _params_at(cand_d_ff: int) -> int:
    c = MimoLoomConfig(
        mode=mode,
        vocab_size=vocab_size,
        eos_id=eos_id,
        seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        d_ff=cand_d_ff,
        d_slot=d_slot,
        d_rope=d_rope,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        m_slots=m_slots,
        ctrl_rank=d_slot,
        mimo_k=k,
        ffn_m_writes=ctrl_w,
        ffn_act_cap=ffn_act_cap,
        tie_embeddings=tie_embeddings,
    )
    with torch.device("meta"):
      return count_parameters(MimoLoomLM(c))["total"]

  # Linear closed-form step: adding `delta` to d_ff adds `(2*d_model + ctrl_w*d_slot) * n_layers * delta`
  p0 = _params_at(baseline_d_ff)
  slope = (2 * d_model + ctrl_w * d_slot) * n_layers
  est = baseline_d_ff + round((target_total - p0) / (slope * align_step)) * align_step
  est = max(align_step, int(est))

  best_dff = est
  best_err = abs(_params_at(est) - target_total)
  for cand in range(max(align_step, est - 6 * align_step), est + 7 * align_step, align_step):
    err = abs(_params_at(cand) - target_total)
    if err < best_err:
      best_err = err
      best_dff = cand

  return MimoLoomConfig(
      mode=mode,
      vocab_size=vocab_size,
      eos_id=eos_id,
      seq_len=seq_len,
      d_model=d_model,
      n_layers=n_layers,
      d_ff=best_dff,
      d_slot=d_slot,
      d_rope=d_rope,
      n_heads=n_heads,
      n_kv_heads=n_kv_heads,
      m_slots=m_slots,
      ctrl_rank=d_slot,
      mimo_k=k,
      ffn_m_writes=ctrl_w,
      ffn_act_cap=ffn_act_cap,
      tie_embeddings=tie_embeddings,
  )


def estimate_train_flops_per_token(cfg: MimoLoomConfig, counts: dict[str, int]) -> float:
  """Approximate forward+backward FLOPs/token (6*N_eff + attention term), accounting for MIMO K-pass FFN."""
  non_embed = counts["non_embed"]
  ffn_params = counts["ffn"]
  # In MIMO-K, FFN weights are multiplied K times per token
  eff_params = (non_embed - ffn_params) + cfg.mimo_k * ffn_params + cfg.d_model * cfg.vocab_size
  # Attention QK^T + PV: 4 * L * H_q * T * (d_qk + d_v) / 2 (causal) -> ~6 * L * H_q * T * d_qk fwd+bwd
  attn_flops = 6.0 * cfg.n_layers * cfg.n_heads * cfg.seq_len * ((cfg.d_qk + cfg.d_slot) * 0.5)
  return 6.0 * float(eff_params) + attn_flops


# =============================================================================
# Single-Source Streaming Data Loader + Fixed 2M-Token 8K Validation Set
# =============================================================================
def download_8k_assets(
    repo_id: str,
    cache_dir: Path,
    subset_file: str = DEFAULT_SUBSET_FILE,
    val_file: str = DEFAULT_VAL_FILE,
    hf_token: str | None = None,
) -> tuple[FastSmallBPE, np.memmap]:
  """Download ONLY `qwen4_subset_8k.json` (~300 KB) and `val_small_ids.u16` (4 MB)."""
  from huggingface_hub import hf_hub_download

  cache_dir.mkdir(parents=True, exist_ok=True)
  tok_path = Path(
      hf_hub_download(
          repo_id=repo_id,
          repo_type="dataset",
          filename=subset_file,
          local_dir=str(cache_dir),
          token=hf_token,
      )
  )
  val_path = Path(
      hf_hub_download(
          repo_id=repo_id,
          repo_type="dataset",
          filename=val_file,
          local_dir=str(cache_dir),
          token=hf_token,
      )
  )
  tok = FastSmallBPE.from_subset_json(tok_path)
  val_arr = np.memmap(val_path, dtype=np.uint16, mode="r")
  return tok, val_arr


def build_fixed_val_batches(
    val_arr: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_steps: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  """Build deterministic contiguous non-overlapping validation batches from `val_small_ids.u16`."""
  stride = seq_len + 1
  total_seqs = int(val_arr.size) // stride
  max_batches = min(eval_steps, total_seqs // batch_size)
  if max_batches <= 0:
    raise ValueError(f"Validation array too small ({val_arr.size} tok) for batch={batch_size}, seq={seq_len}")
  batches: list[tuple[torch.Tensor, torch.Tensor]] = []
  for b_idx in range(max_batches):
    start = b_idx * batch_size * stride
    chunk = np.asarray(val_arr[start : start + batch_size * stride], dtype=np.int64).reshape(batch_size, stride)
    x = torch.from_numpy(chunk[:, :-1].copy())
    y = torch.from_numpy(chunk[:, 1:].copy())
    batches.append((x, y))
  return batches


class SingleSourceParquetStreamer:
  """Reliable single-source HF Parquet shard-by-shard streamer + 8K BPE packer + background prefetch.

  Downloads one Parquet shard at a time into `tmp_shard_dir`, reads rows via `pyarrow.parquet`,
  tokenizes online with cached `FastSmallBPE`, packs windows with reservoir shuffling, and
  deletes consumed shard files so `/tmp` disk stays tiny and HTTP streams never time out!
  """

  def __init__(
      self,
      data_repo: str,
      tokenizer: FastSmallBPE,
      seq_len: int,
      batch_size: int,
      *,
      text_field: str = DEFAULT_DATA_TEXT_FIELD,
      seed: int = 42,
      max_doc_tokens: int = 16_384,
      shuffle_buffer: int = 256,
      prefetch_batches: int = 8,
      tmp_shard_dir: Path = Path("/tmp/mimo_loom_shards"),
      hf_token: str | None = None,
      rank: int = 0,
      world_size: int = 1,
  ) -> None:
    self.data_repo = data_repo
    self.tok = tokenizer
    self.seq_len = seq_len
    self.batch_size = batch_size
    self.text_field = text_field
    self.seed = seed
    self.max_doc_tokens = max_doc_tokens
    self.shuffle_buffer = max(shuffle_buffer, batch_size * 2)
    self.tmp_shard_dir = tmp_shard_dir
    self.hf_token = hf_token
    self.rank = int(rank)
    self.world_size = max(1, int(world_size))

    self._q: queue.Queue[tuple[torch.Tensor, torch.Tensor] | Exception] = queue.Queue(maxsize=prefetch_batches)
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._worker, daemon=True)
    self._thread.start()

  def _iter_texts(self, rng: random.Random) -> Iterator[str]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi(token=self.hf_token)
    files = [
        f
        for f in api.list_repo_files(repo_id=self.data_repo, repo_type="dataset")
        if f.endswith(".parquet") and ("train" in f.lower() or "data" in f.lower() or "/" not in f)
    ]
    if not files:
      files = [f for f in api.list_repo_files(repo_id=self.data_repo, repo_type="dataset") if f.endswith(".parquet")]
    if not files:
      raise RuntimeError(f"No .parquet files found in HF dataset repo {self.data_repo!r}")
    files = sorted(files)
    if self.world_size > 1 and len(files) >= self.world_size:
      files = files[self.rank :: self.world_size]

    self.tmp_shard_dir.mkdir(parents=True, exist_ok=True)
    epoch = 0
    while not self._stop.is_set():
      order = list(files)
      rng.shuffle(order)
      for fname in order:
        if self._stop.is_set():
          return
        local_p: Path | None = None
        for attempt in range(4):
          try:
            local_p = Path(
                hf_hub_download(
                    repo_id=self.data_repo,
                    repo_type="dataset",
                    filename=fname,
                    local_dir=str(self.tmp_shard_dir),
                    token=self.hf_token,
                )
            )
            break
          except Exception:
            if attempt == 3:
              raise
            time.sleep(2.0 * (attempt + 1))
        assert local_p is not None
        try:
          pf = pq.ParquetFile(local_p)
          col_name = self.text_field
          if col_name not in pf.schema_arrow.names:
            col_name = pf.schema_arrow.names[0]
          for rb in pf.iter_batches(batch_size=256, columns=[col_name]):
            if self._stop.is_set():
              return
            for val in rb.column(0).to_pylist():
              if isinstance(val, str) and len(val) > 16:
                yield val
        finally:
          try:
            local_p.unlink(missing_ok=True)
          except OSError:
            pass
      epoch += 1

  def _worker(self) -> None:
    try:
      rng = random.Random(self.seed)
      win = self.seq_len + 1
      tok_buf: list[int] = []
      reservoir: list[np.ndarray] = []

      for text in self._iter_texts(rng):
        if self._stop.is_set():
          return
        ids = self.tok.encode(text, add_eos=True)
        if len(ids) > self.max_doc_tokens:
          start = rng.randint(0, len(ids) - self.max_doc_tokens)
          ids = ids[start : start + self.max_doc_tokens]
        tok_buf.extend(ids)

        while len(tok_buf) >= win:
          seg = np.asarray(tok_buf[:win], dtype=np.int64)
          del tok_buf[:win]
          reservoir.append(seg)

          if len(reservoir) >= self.shuffle_buffer:
            xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
            ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
            for bi in range(self.batch_size):
              idx = rng.randrange(len(reservoir))
              chosen = reservoir[idx]
              reservoir[idx] = reservoir[-1]
              reservoir.pop()
              xs[bi] = chosen[:-1]
              ys[bi] = chosen[1:]
            self._q.put((torch.from_numpy(xs), torch.from_numpy(ys)))
    except Exception as exc:
      self._q.put(exc)

  def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
    item = self._q.get()
    if isinstance(item, Exception):
      raise item
    return item

  def close(self) -> None:
    self._stop.set()


class SyntheticBatchLoader:
  """Deterministic synthetic token loader for fast offline smoke tests."""

  def __init__(self, vocab_size: int, seq_len: int, batch_size: int, seed: int = 42) -> None:
    self.vocab_size = vocab_size
    self.seq_len = seq_len
    self.batch_size = batch_size
    self.gen = torch.Generator().manual_seed(seed)

  def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=self.gen)
    return raw[:, :-1].contiguous(), raw[:, 1:].contiguous()

  def build_val_batches(self, eval_steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    val_gen = torch.Generator().manual_seed(999_999)
    out = []
    for _ in range(eval_steps):
      raw = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=val_gen)
      out.append((raw[:, :-1].contiguous(), raw[:, 1:].contiguous()))
    return out

  def close(self) -> None:
    pass


# =============================================================================
# Optimizer & WSD / Cosine LR Schedule
# =============================================================================
def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
    port_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
  decay_params: list[nn.Parameter] = []
  no_decay_params: list[nn.Parameter] = []
  port_decay_params: list[nn.Parameter] = []
  port_no_decay_params: list[nn.Parameter] = []
  seen: set[int] = set()
  boost_ports = float(port_lr_mult) != 1.0
  for name, p in model.named_parameters():
    if not p.requires_grad or id(p) in seen:
      continue
    seen.add(id(p))
    is_ffn_port = boost_ports and ("ffn_write_ports" in name or "ffn_read_ports" in name)
    is_decay = p.ndim >= 2 and "static_ports" not in name and "tok_emb" not in name
    if is_ffn_port:
      (port_decay_params if is_decay else port_no_decay_params).append(p)
    else:
      (decay_params if is_decay else no_decay_params).append(p)
  groups: list[dict[str, Any]] = [
      {"params": decay_params, "weight_decay": weight_decay, "lr_mult": 1.0},
      {"params": no_decay_params, "weight_decay": 0.0, "lr_mult": 1.0},
  ]
  if port_decay_params:
    groups.append({"params": port_decay_params, "weight_decay": weight_decay, "lr_mult": float(port_lr_mult)})
  if port_no_decay_params:
    groups.append({"params": port_no_decay_params, "weight_decay": 0.0, "lr_mult": float(port_lr_mult)})
  use_fused = device.type == "cuda"
  try:
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
  except TypeError:
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def _sample_orthonormal(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
  """Sample a `[rows, cols]` matrix with strictly orthonormal rows (`Q @ Q^T = I_rows`, requires `rows <= cols`)."""
  assert rows <= cols
  mat = torch.randn((cols, rows), generator=gen, dtype=torch.float64)
  q, _ = torch.linalg.qr(mat, mode="reduced")  # [cols, rows]
  return q.T.contiguous()  # [rows, cols]


def _build_upcycle_read_ports(
    src_static: torch.Tensor,
    n_new_branches: int,
    n_vec_slots: int,
    active_energy: float,
    gen: torch.Generator,
) -> torch.Tensor:
  """Construct `[n_new_branches * n_vec_slots, m_slots]` new read ports with EXACT `active_energy`
  (e.g. 0.95) in the trained FFN's active manifold `V_act` and `(1 - active_energy)` in `V_null`.

  Guarantees:
    - Each new branch's `[n_vec_slots, m_slots]` block is strictly orthonormal (`R_b @ R_b^T = I`).
    - Each row has exact squared norm `active_energy` inside `V_act` and `1 - active_energy` inside `V_null`.
    - When `n_new_branches >= 2` and `n_new_branches * n_vec_slots <= rank_act` (e.g. K=2->4 on 8D active space),
      the newly added branches are also mutually orthogonal inside `V_act`!
    - Minimizes step-0 chunk-position cosine overlap against existing branches via multi-draw selection.
  """
  n_old, m_slots = src_static.shape
  src_n = src_static.to(torch.float64)
  src_n = src_n / (src_n.norm(dim=-1, keepdim=True) + 1e-12)
  _, _, vt = torch.linalg.svd(src_n, full_matrices=True)
  rank_act = min(n_old, m_slots)
  rank_null = m_slots - rank_act
  v_act = vt[:rank_act]   # [rank_act, m_slots]
  v_null = vt[rank_act:]  # [rank_null, m_slots]

  if rank_null == 0:
    rho = 1.0
  else:
    rho = float(max(0.0, min(1.0, active_energy)))
  a_scale = math.sqrt(rho)
  n_scale = math.sqrt(1.0 - rho)

  n_old_branches = n_old // n_vec_slots
  old_blocks = src_n.view(n_old_branches, n_vec_slots, m_slots)

  def _draw_candidate() -> torch.Tensor:
    # Draw mutually orthogonal active projections across new branches whenever they fit in `rank_act`
    need_rows = n_new_branches * n_vec_slots
    act_rows_list: list[torch.Tensor] = []
    rem = need_rows
    while rem > 0:
      take = min(rem, rank_act)
      act_rows_list.append(_sample_orthonormal(take, rank_act, gen))
      rem -= take
    q_act_all = torch.cat(act_rows_list, dim=0)  # [need_rows, rank_act]

    blocks: list[torch.Tensor] = []
    for b in range(n_new_branches):
      qa = q_act_all[b * n_vec_slots : (b + 1) * n_vec_slots]  # [n_vec_slots, rank_act]
      r_act = qa @ v_act  # [n_vec_slots, m_slots]
      if rank_null >= n_vec_slots and n_scale > 0.0:
        qn = _sample_orthonormal(n_vec_slots, rank_null, gen)
        r_null = qn @ v_null
        rb = a_scale * r_act + n_scale * r_null
      elif rank_null > 0 and n_scale > 0.0:
        qn = _sample_orthonormal(rank_null, n_vec_slots, gen).T
        rb = a_scale * r_act + n_scale * (qn @ v_null)
      else:
        rb = r_act
      blocks.append(rb)
    return torch.cat(blocks, dim=0)  # [need_rows, m_slots]

  # Pick the draw (out of 16) with smallest max |chunk-wise cosine| against existing branches
  best_cand = _draw_candidate()
  best_score = 1e9
  for attempt in range(16):
    cand = best_cand if attempt == 0 else _draw_candidate()
    c_blocks = cand.view(n_new_branches, n_vec_slots, m_slots)
    # Chunk-aligned inner product (the exact static contribution to cos(u_new, u_old))
    dots = torch.einsum("bpd,opd->bo", c_blocks, old_blocks).abs() / float(n_vec_slots)
    score = float(dots.max().item())
    if score < best_score:
      best_score = score
      best_cand = cand
  return best_cand.to(torch.float32)


def upcycle_from_checkpoint(
    src_ckpt_path: Path,
    target_mode: str,
    *,
    active_energy: float = 0.95,
    seed: int = 1042,
    fp16_m_bmm: bool = True,
    use_triton_m_ops: bool = False,
) -> tuple[MimoLoomConfig, dict[str, torch.Tensor], dict[str, Any]]:
  """Build an upcycled `MimoLoomConfig` + state_dict from a trained `controlless_k1` or `mimo_k2` checkpoint.

  Preserves exact `d_ff`, `d_model`, `n_layers`, `m_slots`, `ffn_m_writes` from the source checkpoint,
  expands `mimo_k` to `default_mode_k(target_mode)`, initializes new FFN read ports with exact
  `active_energy` (default `0.95`) in the trained FFN's active manifold, and zero-initializes the new
  branch's write ports (`W_write_new = 0`, LoRA-B / ControlNet style) for 100% bit-exact step-0
  function preservation with immediate full-rank step-1 gradient alignment (zero scalar-gate saddle point!).
  """
  ck = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
  src_cfg_dict = dict(ck["cfg"])
  src_sd = ck["model"]
  src_k = int(src_cfg_dict["mimo_k"])
  target_k = default_mode_k(target_mode)
  if src_cfg_dict["mode"] == "baseline" or target_mode == "baseline":
    raise ValueError("Upcycling is only supported between Control-less / MIMO modes (M-only).")
  if target_k < src_k:
    raise ValueError(f"Target K={target_k} ({target_mode}) must be >= source K={src_k} ({src_cfg_dict['mode']})")

  dst_cfg_dict = dict(src_cfg_dict)
  dst_cfg_dict["mode"] = target_mode
  dst_cfg_dict["mimo_k"] = target_k
  dst_cfg_dict["mimo_base_k"] = src_k if target_k > src_k else int(src_cfg_dict.get("mimo_base_k", 0))
  dst_cfg_dict["fp16_m_bmm"] = fp16_m_bmm
  dst_cfg_dict["use_triton_m_ops"] = use_triton_m_ops
  dst_cfg = MimoLoomConfig(**dst_cfg_dict)

  dst_model = MimoLoomLM(dst_cfg)
  dst_sd = dst_model.state_dict()

  # 1. Copy every unchanged tensor verbatim
  for name, src_t in src_sd.items():
    if name in dst_sd and dst_sd[name].shape == src_t.shape:
      dst_sd[name] = src_t.clone()

  n_new_branches = target_k - src_k
  m_slots = dst_cfg.m_slots
  n_vec = dst_cfg.n_vec_slots
  ffn_w = dst_cfg.ffn_m_writes
  gen = torch.Generator().manual_seed(int(seed) + 777)

  # 2. Expand per-layer ffn_read_ports, ffn_write_ports, and zero-init ffn_new_branch_gates
  if n_new_branches > 0:
    n_old_r = src_k * n_vec
    n_old_w = src_k * ffn_w
    n_new_w = n_new_branches * ffn_w

    for li in range(dst_cfg.n_layers):
      # FFN Read ports: exact `active_energy` in familiar SVD subspace
      r_pref = f"layers.{li}.ffn_read_ports"
      src_r_static = src_sd[f"{r_pref}.static_ports"]
      new_r_static = _build_upcycle_read_ports(src_r_static, n_new_branches, n_vec, active_energy, gen)
      dst_sd[f"{r_pref}.static_ports"] = torch.cat([src_r_static.float(), new_r_static], dim=0)

      src_r_up = src_sd[f"{r_pref}.w_ports_up.weight"]  # [n_old_r * S, d_slot]
      new_r_up = torch.zeros((n_new_branches * n_vec * m_slots, src_r_up.shape[1]), dtype=src_r_up.dtype)
      dst_sd[f"{r_pref}.w_ports_up.weight"] = torch.cat([src_r_up, new_r_up], dim=0)

      src_r_gw = src_sd[f"{r_pref}.w_dyn_gate.weight"]
      new_r_gw = torch.zeros((n_new_branches * n_vec, src_r_gw.shape[1]), dtype=src_r_gw.dtype)
      dst_sd[f"{r_pref}.w_dyn_gate.weight"] = torch.cat([src_r_gw, new_r_gw], dim=0)

      src_r_gb = src_sd[f"{r_pref}.w_dyn_gate.bias"]
      new_r_gb = torch.full((n_new_branches * n_vec,), float(dst_cfg.dyn_gate_init_bias), dtype=src_r_gb.dtype)
      dst_sd[f"{r_pref}.w_dyn_gate.bias"] = torch.cat([src_r_gb, new_r_gb], dim=0)

      # FFN Write ports: LoRA-B zero-init (`W_write_new = 0`, static + dyn) ->
      # bit-exact step-0 preservation AND immediate full-rank 6x12 gradient alignment on step 1!
      w_pref = f"layers.{li}.ffn_write_ports"
      src_w_static = src_sd[f"{w_pref}.static_ports"]
      new_w_static = torch.zeros((n_new_w, m_slots), dtype=torch.float32)
      dst_sd[f"{w_pref}.static_ports"] = torch.cat([src_w_static.float(), new_w_static], dim=0)

      src_w_up = src_sd[f"{w_pref}.w_ports_up.weight"]
      new_w_up = torch.zeros((n_new_w * m_slots, src_w_up.shape[1]), dtype=src_w_up.dtype)
      dst_sd[f"{w_pref}.w_ports_up.weight"] = torch.cat([src_w_up, new_w_up], dim=0)

      src_w_gw = src_sd[f"{w_pref}.w_dyn_gate.weight"]
      new_w_gw = torch.zeros((n_new_w, src_w_gw.shape[1]), dtype=src_w_gw.dtype)
      dst_sd[f"{w_pref}.w_dyn_gate.weight"] = torch.cat([src_w_gw, new_w_gw], dim=0)

      src_w_gb = src_sd[f"{w_pref}.w_dyn_gate.bias"]
      new_w_gb = torch.full((n_new_w,), float(dst_cfg.dyn_gate_init_bias), dtype=src_w_gb.dtype)
      dst_sd[f"{w_pref}.w_dyn_gate.bias"] = torch.cat([src_w_gb, new_w_gb], dim=0)

  meta = {
      "src_mode": src_cfg_dict["mode"],
      "src_k": src_k,
      "target_k": target_k,
      "src_step": int(ck.get("step", 0)),
      "src_tokens_seen": int(ck.get("tokens_seen", 0)),
      "active_energy": float(active_energy),
  }
  return dst_cfg, dst_sd, meta


def collect_upcycle_write_norms(model: MimoLoomLM) -> tuple[list[float], list[float]]:
  """Return per-branch Frobenius norms of newly upcycled vs base FFN write ports across all layers."""
  cfg = model.cfg
  if not (0 < cfg.mimo_base_k < cfg.mimo_k):
    return [], []
  n_old = cfg.mimo_base_k * cfg.ffn_m_writes
  new_norms: list[float] = []
  base_norms: list[float] = []
  for layer in model.layers:
    ws = layer.ffn_write_ports.static_ports.detach().float()
    for b in range(cfg.mimo_base_k):
      base_norms.append(float(ws[b * cfg.ffn_m_writes : (b + 1) * cfg.ffn_m_writes].norm().item()))
    for b in range(cfg.mimo_base_k, cfg.mimo_k):
      new_norms.append(float(ws[b * cfg.ffn_m_writes : (b + 1) * cfg.ffn_m_writes].norm().item()))
  return new_norms, base_norms


def wsd_decay_start_step(max_steps: int, warmup_steps: int, wsd_decay_frac: float = 0.25) -> int:
  """Return the exact step index where WSD cosine decay begins (0-indexed; last stable step is 1-indexed == return value)."""
  decay_steps = max(1, int(round(max_steps * float(wsd_decay_frac))))
  return max(warmup_steps, max_steps - decay_steps)


def get_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
    wsd_decay_frac: float = 0.25,
) -> float:
  if step < warmup_steps:
    return base_lr * float(step + 1) / float(max(1, warmup_steps))
  if max_steps <= warmup_steps:
    return base_lr
  if schedule == "wsd":
    decay_start = wsd_decay_start_step(max_steps, warmup_steps, wsd_decay_frac)
    if step < decay_start:
      return base_lr
    progress = min(1.0, float(step - decay_start) / float(max(1, max_steps - decay_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
  progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
  cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
  return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


# =============================================================================
# Evaluation & Checkpointing
# =============================================================================
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_amp_fp16: bool,
    record_cos: bool = True,
) -> tuple[float, list[float]]:
  model.eval()
  total_loss = 0.0
  n_batches = 0
  cos_acc: list[float] | None = None
  for x, y in val_batches:
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.float16, enabled=use_amp_fp16):
      _, loss, cos_layers = model(x, y, record_cos=(record_cos and n_batches == 0))
    assert loss is not None
    total_loss += float(loss.item())
    n_batches += 1
    if cos_layers and cos_acc is None:
      cos_acc = cos_layers
  model.train()
  return total_loss / max(1, n_batches), (cos_acc or [])


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: MimoLoomConfig,
    step: int,
    tokens_seen: int,
    elapsed_s: float,
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
  tmp = path.with_suffix(".tmp")
  torch.save(
      {
          "cfg": asdict(cfg),
          "step": step,
          "tokens_seen": tokens_seen,
          "elapsed_s": elapsed_s,
          "model": raw_model.state_dict(),
          "optimizer": optimizer.state_dict(),
          "scaler": scaler.state_dict(),
      },
      tmp,
  )
  tmp.replace(path)


def print_alignment_table(args: argparse.Namespace) -> None:
  print("\n=== Exact Iso-Parameter Alignment Table (Da Xiao Method 1: RoPE-32 || NoPE-96, MQA4, Fused FFN) ===")
  print(
      f"{'mode':<16} {'K':>2} {'M_slots':>7} {'W_M':>6} {'d_ff':>6} "
      f"{'Total':>10} {'Delta':>9} {'FFN':>10} {'Route':>8} {'GFLOP/tok':>10}"
  )
  print("-" * 98)
  base_total = None
  for mode in VALID_MODES:
    cfg = make_aligned_config(
        mode,
        d_model=args.d_model,
        n_layers=args.n_layers,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_slot=args.d_slot,
        d_rope=args.d_rope,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        baseline_d_ff=args.baseline_d_ff,
        baseline_ffn_writes=args.baseline_ffn_writes,
        controlless_ffn_writes=args.controlless_ffn_writes,
        ffn_act_cap=args.ffn_act_cap,
        tie_embeddings=not args.untied,
        baseline_m_norm=args.baseline_m_norm,
    )
    with torch.device("meta"):
      counts = count_parameters(MimoLoomLM(cfg))
    if base_total is None:
      base_total = counts["total"]
    delta_pct = 100.0 * (counts["total"] - base_total) / base_total
    gflop = estimate_train_flops_per_token(cfg, counts) / 1e9
    wm_str = f"{cfg.mimo_k * cfg.ffn_m_writes}/{cfg.m_slots}"
    print(
        f"{mode:<16} {cfg.mimo_k:>2} {cfg.m_slots:>7} {wm_str:>6} {cfg.d_ff:>6} "
        f"{counts['total']:>10,d} {delta_pct:>+8.3f}% {counts['ffn']:>10,d} {counts['routing']:>8,d} {gflop:>10.4f}"
    )


# =============================================================================
# Training Entry Point
# =============================================================================
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Control-less Loom + Slot-0 + Edge MIMO-FFN (PyTorch T4)")
  p.add_argument("--mode", choices=VALID_MODES, default="controlless_k1")
  p.add_argument("--print-alignment", action="store_true", help="Print iso-parameter table for all modes and exit")

  # Model geometry
  p.add_argument("--d-model", type=int, default=384)
  p.add_argument("--n-layers", type=int, default=12)
  p.add_argument("--d-slot", type=int, default=96)
  p.add_argument("--d-rope", type=int, default=32)
  p.add_argument("--n-heads", type=int, default=4)
  p.add_argument("--n-kv-heads", type=int, default=1)
  p.add_argument("--baseline-d-ff", type=int, default=1328)
  p.add_argument("--baseline-ffn-writes", type=int, default=None, help="FFN MWrite slots for baseline (default m_slots//2 = 4)")
  p.add_argument("--controlless-ffn-writes", type=int, default=None, help="Per-branch FFN MWrite slots for controlless/mimo (default m_slots//2 = 6)")
  p.add_argument("--d-ff-override", type=int, default=None)
  p.add_argument("--ffn-act-cap", type=float, default=8.0)
  p.add_argument("--baseline-m-norm", choices=("per_slot", "frobenius"), default="per_slot")
  p.add_argument("--vocab-size", type=int, default=8192)
  p.add_argument("--eos-id", type=int, default=256)
  p.add_argument("--untied", action="store_true", help="Disable tied tok_emb/lm_head")

  # Training & T4 budget
  p.add_argument("--seq-len", type=int, default=1024)
  p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per step")
  p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default 64*1024 = 65,536 tok/step)")
  p.add_argument("--max-steps", type=int, default=25_000)
  p.add_argument("--max-tokens", type=int, default=0, help="Stop once tokens_seen >= max_tokens (0 = unlimited)")
  p.add_argument("--max-hours", type=float, default=0.0, help="Graceful wall-clock stop in hours (0 = unlimited)")
  p.add_argument("--lr", type=float, default=1.0e-3)
  p.add_argument("--min-lr-ratio", type=float, default=0.1)
  p.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine", help="LR schedule: cosine (default) or wsd (Warmup-Stable-Decay)")
  p.add_argument("--wsd-decay-frac", type=float, default=0.25, help="Fraction of max_steps spent in final cosine decay for --lr-schedule wsd")
  p.add_argument("--warmup-steps", type=int, default=300)
  p.add_argument("--weight-decay", type=float, default=0.1)
  p.add_argument("--grad-clip", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=42)

  # Runtime / T4 precision
  p.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
  p.add_argument("--no-fp16", action="store_true", help="Disable CUDA FP16 autocast + GradScaler")
  p.add_argument("--compile", dest="use_compile", action="store_true", default=True)
  p.add_argument("--no-compile", dest="use_compile", action="store_false")
  p.add_argument("--triton-m-ops", dest="use_triton_m_ops", action="store_true", default=False, help="Enable custom Triton MRead/MWrite kernels (experimental)")
  p.add_argument("--no-triton-m-ops", dest="use_triton_m_ops", action="store_false")
  p.add_argument("--fp16-m-bmm", dest="fp16_m_bmm", action="store_true", default=True, help="Use FP16 Tensor Core bmm (FP32 accum) for MRead/MWrite while keeping M/norms/routing FP32")
  p.add_argument("--no-fp16-m-bmm", dest="fp16_m_bmm", action="store_false")

  # Data
  p.add_argument("--synthetic", action="store_true", help="Use synthetic random tokens for quick smoke tests")
  p.add_argument("--tiny", action="store_true", help="Shrink dimensions (d=192, L=2, seq=64) for instant smoke tests")
  p.add_argument("--tokenizer-repo", default=DEFAULT_TOKENIZER_REPO)
  p.add_argument("--data-repo", default=DEFAULT_DATA_REPO)
  p.add_argument("--text-field", default=DEFAULT_DATA_TEXT_FIELD)
  p.add_argument("--data-cache-dir", default="/tmp/mimo_loom_assets")
  p.add_argument("--shard-dir", default="/tmp/mimo_loom_shards")

  # Logging & Checkpoints
  p.add_argument("--out-dir", default="/tmp/mimo_loom_out")
  p.add_argument("--log-every", type=int, default=20)
  p.add_argument("--eval-every", type=int, default=250)
  p.add_argument("--eval-steps", type=int, default=32)
  p.add_argument("--eval-tokens", type=int, default=0, help="Fixed validation token budget independent of train batch_size (0 = use eval_steps * batch_size * seq_len)")
  p.add_argument("--ckpt-every", type=int, default=1000)
  p.add_argument("--resume", default=None, help="Checkpoint path to resume from (or 'auto')")
  p.add_argument("--upcycle-from", default=None, help="Source checkpoint path to upcycle K_old -> K_new (with fresh optimizer)")
  p.add_argument("--upcycle-active-energy", type=float, default=0.95, help="Energy fraction in familiar SVD active manifold for new read ports")
  p.add_argument("--upcycle-port-lr-mult", "--upcycle-gate-lr-mult", dest="upcycle_port_lr_mult", type=float, default=3.0, help="LR multiplier on FFN read/write ports during upcycling (default 3.0x)")
  return p.parse_args(argv)


def resolve_device(spec: str) -> torch.device:
  if spec != "auto":
    return torch.device(spec)
  if torch.cuda.is_available():
    return torch.device("cuda")
  if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
  if args.tiny:
    args.d_model = 192
    args.n_layers = 2
    args.d_slot = 48
    args.d_rope = 16
    args.n_heads = 4
    args.n_kv_heads = 1
    args.baseline_d_ff = 256
    args.vocab_size = 512
    args.seq_len = 64
    args.batch_size = 4
    args.grad_accum = 2
    args.eval_steps = 4
    args.log_every = 1
    args.eval_every = 2

  if args.print_alignment:
    print_alignment_table(args)
    return {}

  # Optional multi-GPU DDP via `torchrun --standalone --nproc_per_node=2`
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  rank = int(os.environ.get("RANK", "0"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  is_ddp = world_size > 1
  is_main = rank == 0

  if is_ddp:
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")
  else:
    device = resolve_device(args.device)

  # All ranks initialize identical model weights using base seed; data loaders offset by rank
  torch.manual_seed(args.seed)
  np.random.seed(args.seed + 1000 * rank)
  random.seed(args.seed + 1000 * rank)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

  use_amp_fp16 = (device.type == "cuda") and (not args.no_fp16)

  out_dir = Path(args.out_dir)
  if is_main:
    out_dir.mkdir(parents=True, exist_ok=True)
  if is_ddp:
    dist.barrier()
  metrics_path = out_dir / "metrics.jsonl"
  ckpt_path = out_dir / "latest.pt"

  # 1. Data & Tokenizer (rank 0 downloads assets once, then barrier)
  hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
  if args.synthetic:
    eff_vocab = args.vocab_size
    eff_eos = args.eos_id
    loader: Any = SyntheticBatchLoader(eff_vocab, args.seq_len, args.batch_size, seed=args.seed + 1000 * rank)
    val_batches = loader.build_val_batches(args.eval_steps) if is_main else []
  else:
    if is_main:
      download_8k_assets(args.tokenizer_repo, Path(args.data_cache_dir), hf_token=hf_token)
    if is_ddp:
      dist.barrier()
    tok, val_arr = download_8k_assets(
        args.tokenizer_repo, Path(args.data_cache_dir), hf_token=hf_token
    )
    eff_vocab = tok.vocab_size
    eff_eos = tok.eos_token_id
    eff_eval_steps = (
        max(1, (args.eval_tokens + args.batch_size * args.seq_len - 1) // (args.batch_size * args.seq_len))
        if args.eval_tokens > 0
        else args.eval_steps
    )
    val_batches = build_fixed_val_batches(val_arr, args.batch_size, args.seq_len, eff_eval_steps) if is_main else []
    loader = SingleSourceParquetStreamer(
        args.data_repo,
        tok,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        text_field=args.text_field,
        seed=args.seed + 1000 * rank,
        tmp_shard_dir=Path(args.shard_dir) / f"{args.mode}_r{rank}",
        hf_token=hf_token,
        rank=rank,
        world_size=world_size,
    )

  # 2. Build model (either resumed/upcycled from checkpoint or fresh iso-parameter aligned)
  resume_file: Path | None = None
  if args.resume == "auto" and ckpt_path.is_file():
    resume_file = ckpt_path
  elif args.resume and args.resume != "auto" and Path(args.resume).is_file():
    resume_file = Path(args.resume)

  upcycle_meta: dict[str, Any] | None = None
  upcycle_sd: dict[str, torch.Tensor] | None = None
  if resume_file is not None:
    ck_peek = torch.load(resume_file, map_location="cpu", weights_only=False)
    res_cfg_d = dict(ck_peek["cfg"])
    res_cfg_d["fp16_m_bmm"] = bool(args.fp16_m_bmm and use_amp_fp16)
    res_cfg_d["use_triton_m_ops"] = False
    cfg = MimoLoomConfig(**res_cfg_d)
    del ck_peek
  elif args.upcycle_from:
    cfg, upcycle_sd, upcycle_meta = upcycle_from_checkpoint(
        Path(args.upcycle_from),
        args.mode,
        active_energy=args.upcycle_active_energy,
        seed=args.seed,
        fp16_m_bmm=bool(args.fp16_m_bmm and use_amp_fp16),
        use_triton_m_ops=False,
    )
  else:
    cfg = make_aligned_config(
        args.mode,
        d_model=args.d_model,
        n_layers=args.n_layers,
        vocab_size=eff_vocab,
        eos_id=eff_eos,
        seq_len=args.seq_len,
        d_slot=args.d_slot,
        d_rope=args.d_rope,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        baseline_d_ff=args.baseline_d_ff,
        baseline_ffn_writes=args.baseline_ffn_writes,
        controlless_ffn_writes=args.controlless_ffn_writes,
        ffn_act_cap=args.ffn_act_cap,
        tie_embeddings=not args.untied,
        baseline_m_norm=args.baseline_m_norm,
        d_ff_override=args.d_ff_override,
    )
    cfg.fp16_m_bmm = bool(args.fp16_m_bmm and use_amp_fp16)

  # Optional custom Triton MRead/MWrite (off by default on T4 sm_75; full-graph torch.compile + fp16_m_bmm is faster)
  if (not cfg.is_baseline) and args.use_triton_m_ops and device.type == "cuda" and _verify_triton_kernels is not None:
    ok_tri, msg_tri = _verify_triton_kernels(device, s_dim=cfg.m_slots, d_dim=cfg.d_slot, p_dim=max(cfg.n_heads, cfg.mimo_k * cfg.ffn_m_writes))
    if is_ddp:
      ok_t = torch.tensor(1 if ok_tri else 0, device=device, dtype=torch.int32)
      dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
      ok_tri = bool(ok_t.item() == 1)
    cfg.use_triton_m_ops = ok_tri
    if is_main:
      print(f"  [triton] Fused MRead/MWrite self-test: {msg_tri} -> enabled={ok_tri}", flush=True)

  model = MimoLoomLM(cfg).to(device)
  if upcycle_sd is not None:
    model.load_state_dict(upcycle_sd, strict=True)
    del upcycle_sd
  counts = count_parameters(model)
  flops_per_tok = estimate_train_flops_per_token(cfg, counts)
  tok_per_step = args.batch_size * args.grad_accum * world_size * cfg.seq_len

  if is_main:
    print(f"\n=== Edge MIMO-FFN Loom Experiment [{cfg.mode}] ===", flush=True)
    if upcycle_meta is not None:
      print(
          f"  Upcycle    : {upcycle_meta['src_mode']} (K={upcycle_meta['src_k']}, step={upcycle_meta['src_step']:,d}, "
          f"tok={upcycle_meta['src_tokens_seen']/1e9:.3f}B) -> {cfg.mode} (K={cfg.mimo_k}, base_k={cfg.mimo_base_k}) | "
          f"active_energy={upcycle_meta['active_energy']:.2f} | init=zero_write (LoRA-B) | port_lr_mult={args.upcycle_port_lr_mult:.1f}x",
          flush=True,
      )
    if device.type == "cuda":
      print(
          f"  Device     : {world_size}x {torch.cuda.get_device_name(device)} | ddp={is_ddp} | "
          f"fp16_amp={use_amp_fp16} | fp16_m_bmm={cfg.fp16_m_bmm} | triton_m={cfg.use_triton_m_ops}",
          flush=True,
      )
    else:
      print(f"  Device     : {device} | fp16_amp={use_amp_fp16}", flush=True)
    print(
        f"  Arch       : d={cfg.d_model}, L={cfg.n_layers}, d_ff={cfg.d_ff}, M={cfg.m_slots}x{cfg.d_slot} "
        f"(total_resid={cfg.total_residual_dim}), MQA {cfg.n_heads}:{cfg.n_kv_heads} (RoPE {cfg.d_rope}||NoPE {cfg.d_slot}), "
        f"K={cfg.mimo_k}, FFN_MWrite={cfg.mimo_k * cfg.ffn_m_writes}/{cfg.m_slots} ({cfg.ffn_m_writes}x{cfg.d_slot}/branch), cap={cfg.ffn_act_cap}",
        flush=True,
    )
    print(
        f"  Params     : total={counts['total']:,d} ({counts['total']/1e6:.3f}M) | "
        f"embed={counts['embed']/1e6:.2f}M | ffn={counts['ffn']/1e6:.2f}M | "
        f"attn={counts['attn']/1e6:.2f}M | route={counts['routing']/1e6:.2f}M",
        flush=True,
    )
    print(
        f"  Schedule   : batch={args.batch_size} x world={world_size} x accum={args.grad_accum} x seq={cfg.seq_len} = "
        f"{tok_per_step:,d} tok/step | lr={args.lr:.2e} ({args.lr_schedule}"
        + (f", decay={args.wsd_decay_frac:.2f}" if args.lr_schedule == "wsd" else "")
        + f") | est={flops_per_tok/1e9:.4f} GFLOP/tok",
        flush=True,
    )

  eff_port_lr_mult = args.upcycle_port_lr_mult if (0 < cfg.mimo_base_k < cfg.mimo_k) else 1.0
  optimizer = build_optimizer(
      model, lr=args.lr, weight_decay=args.weight_decay, device=device, port_lr_mult=eff_port_lr_mult
  )
  scaler = torch.amp.GradScaler("cuda", enabled=use_amp_fp16)

  start_step = 0
  tokens_seen = 0
  prior_elapsed_s = 0.0

  if resume_file is not None:
    ck = torch.load(resume_file, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scaler.load_state_dict(ck["scaler"])
    start_step = int(ck["step"])
    tokens_seen = int(ck["tokens_seen"])
    prior_elapsed_s = float(ck.get("elapsed_s", 0.0))
    if is_main:
      print(f"  [resume] Loaded {resume_file} @ step={start_step}, tokens={tokens_seen:,d}", flush=True)

  ddp_model: nn.parallel.DistributedDataParallel | None = None
  base_run_model: nn.Module = model
  if is_ddp:
    ddp_model = nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], find_unused_parameters=False
    )
    base_run_model = ddp_model

  run_model: nn.Module = base_run_model
  if args.use_compile and device.type == "cuda":
    try:
      cand_model = torch.compile(base_run_model, mode="default")
      # Eagerly validate Triton forward+backward compilation on the exact training shape;
      # auto-fallback to eager if sm_75 Inductor hits any issue (never crash a headless Kaggle job!).
      dx_dummy = torch.zeros((args.batch_size, cfg.seq_len), dtype=torch.long, device=device)
      dy_dummy = torch.zeros((args.batch_size, cfg.seq_len), dtype=torch.long, device=device)
      sync_dummy = ddp_model.no_sync() if ddp_model is not None else contextlib.nullcontext()
      with sync_dummy:
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp_fp16):
          _, d_loss, _ = cand_model(dx_dummy, dy_dummy, record_cos=False)
          assert d_loss is not None
        d_loss.backward()
      model.zero_grad(set_to_none=True)
      torch.cuda.synchronize(device)
      run_model = cand_model
      if is_main:
        print("  [compile] torch.compile(mode='default') verified on exact train shape", flush=True)
    except Exception as exc:
      model.zero_grad(set_to_none=True)
      run_model = base_run_model
      if is_main:
        print(f"  [compile] Fallback to eager (compile probe failed: {exc})", flush=True)
    if is_ddp:
      dist.barrier()

  # Save static config snapshot
  if is_main:
    (out_dir / "config.json").write_text(
        json.dumps({"cfg": asdict(cfg), "params": counts, "flops_per_tok": flops_per_tok, "world_size": world_size}, indent=2) + "\n",
        encoding="utf-8",
    )

  # Step-0 baseline validation (rank 0 only)
  last_val_loss = float("nan")
  last_cos_layers: list[float] = []
  if start_step == 0 and is_main:
    v0, c0 = evaluate_model(model, val_batches, device, use_amp_fp16, record_cos=(cfg.mimo_k >= 2))
    v0_ppl = math.exp(min(v0, 20.0))
    last_val_loss, last_cos_layers = v0, c0
    c_str = f" | cos_u={float(np.mean(c0)):.4f}" if c0 else ""
    print(f"  [eval @ step      0 | tok        0] val_loss={v0:.4f} | val_ppl={v0_ppl:.2f}{c_str}", flush=True)
    with open(metrics_path, "a", encoding="utf-8") as fp:
      fp.write(
          json.dumps(
              {
                  "event": "eval",
                  "mode": cfg.mode,
                  "step": 0,
                  "tokens_seen": 0,
                  "wall_clock_s": round(prior_elapsed_s, 2),
                  "val_loss": round(v0, 5),
                  "val_ppl": round(v0_ppl, 4),
                  "mimo_cos_mean": round(float(np.mean(c0)), 5) if c0 else None,
                  "mimo_cos_per_layer": [round(x, 4) for x in c0] if c0 else None,
              }
          )
          + "\n"
      )
  if is_ddp:
    dist.barrier()

  t_start = time.perf_counter()
  t_win = t_start
  win_loss_sum = 0.0
  win_steps = 0
  last_train_loss = float("nan")
  step = start_step
  last_eval_step = start_step
  pre_decay_step = (
      wsd_decay_start_step(args.max_steps, args.warmup_steps, args.wsd_decay_frac)
      if args.lr_schedule == "wsd"
      else -1
  )

  run_model.train()
  try:
    for step in range(start_step + 1, args.max_steps + 1):
      lr = get_lr(
          step - 1,
          args.max_steps,
          args.warmup_steps,
          args.lr,
          args.min_lr_ratio,
          schedule=args.lr_schedule,
          wsd_decay_frac=args.wsd_decay_frac,
      )
      for pg in optimizer.param_groups:
        pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

      optimizer.zero_grad(set_to_none=True)
      step_loss = 0.0
      step_cos: list[float] = []
      want_cos_step = is_main and (cfg.mimo_k >= 2) and (step % args.log_every == 0)

      for micro in range(args.grad_accum):
        x_b, y_b = loader.next_batch()
        x_b = x_b.to(device, non_blocking=True)
        y_b = y_b.to(device, non_blocking=True)
        # Only run cosine diagnostic on the last micro-step of a log step when running eager single-GPU
        rec_c = want_cos_step and (micro == args.grad_accum - 1) and (run_model is model)
        sync_ctx = (
            ddp_model.no_sync()
            if (ddp_model is not None and micro < args.grad_accum - 1)
            else contextlib.nullcontext()
        )
        with sync_ctx:
          with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.float16, enabled=use_amp_fp16):
            _, loss, cos_l = run_model(x_b, y_b, record_cos=rec_c)
            assert loss is not None
            scaled_loss = loss / float(args.grad_accum)
          scaler.scale(scaled_loss).backward()
        step_loss += float(loss.item()) / float(args.grad_accum)
        if cos_l:
          step_cos = cos_l

      scaler.unscale_(optimizer)
      grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
      scaler.step(optimizer)
      scaler.update()

      if is_ddp:
        loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        step_loss = float(loss_t.item())

      tokens_seen += tok_per_step
      win_loss_sum += step_loss
      win_steps += 1
      last_train_loss = step_loss
      elapsed_s = prior_elapsed_s + (time.perf_counter() - t_start)

      if is_main and (step % args.log_every == 0 or step == args.max_steps):
        dt = max(1e-6, time.perf_counter() - t_win)
        tok_s = (win_steps * tok_per_step) / dt
        avg_loss = win_loss_sum / max(1, win_steps)
        tflops = (tok_s * flops_per_tok) / 1e12
        cos_mean = float(np.mean(step_cos)) if step_cos else None
        cos_str = f" | cos_u={cos_mean:.4f}" if cos_mean is not None else ""
        print(
            f"step {step:6d}/{args.max_steps} | tok={tokens_seen/1e6:7.2f}M | "
            f"loss={avg_loss:.4f} | lr={lr:.2e} | gnorm={grad_norm:.2f} | "
            f"tok/s={tok_s:8.0f} ({tflops:4.1f} TF/s) | t={elapsed_s/60:5.1f}m{cos_str}",
            flush=True,
        )
        with open(metrics_path, "a", encoding="utf-8") as fp:
          fp.write(
              json.dumps(
                  {
                      "event": "train",
                      "mode": cfg.mode,
                      "step": step,
                      "tokens_seen": tokens_seen,
                      "wall_clock_s": round(elapsed_s, 2),
                      "train_loss": round(avg_loss, 5),
                      "lr": lr,
                      "grad_norm": round(grad_norm, 4),
                      "tok_per_s": round(tok_s, 1),
                      "tflops": round(tflops, 2),
                      "fp16_scale": float(scaler.get_scale()) if use_amp_fp16 else 1.0,
                      "mimo_cos_mean": round(cos_mean, 5) if cos_mean is not None else None,
                  }
              )
              + "\n"
          )
        t_win = time.perf_counter()
        win_loss_sum = 0.0
        win_steps = 0

      if step % args.eval_every == 0 or step == args.max_steps:
        if is_main:
          val_loss, cos_layers = evaluate_model(
              model, val_batches, device, use_amp_fp16, record_cos=(cfg.mimo_k >= 2)
          )
          val_ppl = math.exp(min(val_loss, 20.0))
          last_val_loss, last_cos_layers = val_loss, cos_layers
          last_eval_step = step
          cos_mean = float(np.mean(cos_layers)) if cos_layers else None
          cos_str = f" | cos_u={cos_mean:.4f} (min={min(cos_layers):.3f}, max={max(cos_layers):.3f})" if cos_layers else ""
          w_new_norms, w_base_norms = collect_upcycle_write_norms(model)
          wn_str = (
              f" | w_new_norm={float(np.mean(w_new_norms)):.3f} (min={min(w_new_norms):.3f}, max={max(w_new_norms):.3f} vs base={float(np.mean(w_base_norms)):.2f})"
              if w_new_norms
              else ""
          )
          print(
              f"  [eval @ step {step:6d} | tok {tokens_seen/1e6:7.2f}M | t={elapsed_s/60:5.1f}m] "
              f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}{cos_str}{wn_str}",
              flush=True,
          )
          with open(metrics_path, "a", encoding="utf-8") as fp:
            fp.write(
                json.dumps(
                    {
                        "event": "eval",
                        "mode": cfg.mode,
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "wall_clock_s": round(elapsed_s, 2),
                        "val_loss": round(val_loss, 5),
                        "val_ppl": round(val_ppl, 4),
                        "mimo_cos_mean": round(cos_mean, 5) if cos_mean is not None else None,
                        "mimo_cos_per_layer": [round(x, 4) for x in cos_layers] if cos_layers else None,
                        "upcycle_w_new_norms": [round(x, 4) for x in w_new_norms] if w_new_norms else None,
                        "upcycle_w_base_norm_mean": round(float(np.mean(w_base_norms)), 4) if w_base_norms else None,
                    }
                )
                + "\n"
            )
        if is_ddp:
          dist.barrier()

      if is_main and pre_decay_step > 0 and step == pre_decay_step:
        pre_decay_path = out_dir / "pre_decay.pt"
        save_checkpoint(pre_decay_path, model, optimizer, scaler, cfg, step, tokens_seen, elapsed_s)
        print(f"  [ckpt] Saved WSD pre-decay checkpoint -> {pre_decay_path.name} @ step={step:,d} (tok={tokens_seen/1e6:.2f}M)", flush=True)

      if is_main and args.ckpt_every > 0 and step % args.ckpt_every == 0:
        save_checkpoint(ckpt_path, model, optimizer, scaler, cfg, step, tokens_seen, elapsed_s)

      stop_flag = 0
      if is_main:
        if args.max_tokens > 0 and tokens_seen >= args.max_tokens:
          print(f"  [stop] Reached max_tokens={args.max_tokens:,d} at step={step}", flush=True)
          stop_flag = 1
        elif args.max_hours > 0.0 and (time.perf_counter() - t_start) >= args.max_hours * 3600.0:
          print(f"  [stop] Reached max_hours={args.max_hours:.2f}h at step={step}", flush=True)
          stop_flag = 1
      if is_ddp:
        sf_t = torch.tensor(stop_flag, device=device, dtype=torch.int32)
        dist.broadcast(sf_t, src=0)
        stop_flag = int(sf_t.item())
      if stop_flag:
        break

    final_elapsed = prior_elapsed_s + (time.perf_counter() - t_start)
    summary: dict[str, Any] = {}
    if is_main:
      if step != last_eval_step:
        val_loss, cos_layers = evaluate_model(
            model, val_batches, device, use_amp_fp16, record_cos=(cfg.mimo_k >= 2)
        )
        val_ppl = math.exp(min(val_loss, 20.0))
        last_val_loss, last_cos_layers = val_loss, cos_layers
        cos_mean = float(np.mean(cos_layers)) if cos_layers else None
        cos_str = f" | cos_u={cos_mean:.4f}" if cos_mean is not None else ""
        print(
            f"  [final eval @ step {step:6d} | tok {tokens_seen/1e6:7.2f}M | t={final_elapsed/60:5.1f}m] "
            f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}{cos_str}",
            flush=True,
        )
        with open(metrics_path, "a", encoding="utf-8") as fp:
          fp.write(
              json.dumps(
                  {
                      "event": "eval",
                      "mode": cfg.mode,
                      "step": step,
                      "tokens_seen": tokens_seen,
                      "wall_clock_s": round(final_elapsed, 2),
                      "val_loss": round(val_loss, 5),
                      "val_ppl": round(val_ppl, 4),
                      "mimo_cos_mean": round(cos_mean, 5) if cos_mean is not None else None,
                      "mimo_cos_per_layer": [round(x, 4) for x in cos_layers] if cos_layers else None,
                  }
              )
              + "\n"
          )
      if args.ckpt_every > 0:
        save_checkpoint(ckpt_path, model, optimizer, scaler, cfg, step, tokens_seen, final_elapsed)
      w_new_fin, w_base_fin = collect_upcycle_write_norms(model)
      summary = {
          "mode": cfg.mode,
          "upcycle_from": upcycle_meta,
          "params_total": counts["total"],
          "d_ff": cfg.d_ff,
          "m_slots": cfg.m_slots,
          "ffn_m_writes": cfg.ffn_m_writes,
          "total_residual_dim": cfg.total_residual_dim,
          "mimo_k": cfg.mimo_k,
          "mimo_base_k": cfg.mimo_base_k,
          "world_size": world_size,
          "final_step": step,
          "tokens_seen": tokens_seen,
          "wall_clock_s": round(final_elapsed, 2),
          "last_train_loss": round(last_train_loss, 5),
          "last_val_loss": round(last_val_loss, 5),
          "last_val_ppl": round(math.exp(min(last_val_loss, 20.0)), 4) if math.isfinite(last_val_loss) else None,
          "last_mimo_cos_mean": round(float(np.mean(last_cos_layers)), 5) if last_cos_layers else None,
          "last_upcycle_w_new_norm_mean": round(float(np.mean(w_new_fin)), 5) if w_new_fin else None,
          "last_upcycle_w_base_norm_mean": round(float(np.mean(w_base_fin)), 5) if w_base_fin else None,
          "last_upcycle_w_new_norms": [round(x, 4) for x in w_new_fin] if w_new_fin else None,
      }
      (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if is_ddp:
      dist.barrier()
    return summary
  finally:
    loader.close()
    if is_ddp and dist.is_initialized():
      dist.destroy_process_group()


def main() -> None:
  args = parse_args()
  run_training(args)


if __name__ == "__main__":
  main()
