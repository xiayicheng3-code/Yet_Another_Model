"""Build the self-contained Kaggle PyTorch Causal Depth & Step-5 Probe for LoomPythia-2.8B.

Provides the full-MHA scientific control experiment alongside `yam_loom_v2_causal_depth_probe_kaggle.ipynb`:
  - Benchmarks **`Caiyun-AI/LoomPythia-2.8B`** (32-layer Full MHA LoomFormer, `d_k = 64, d = 80`,
    no Mamba, no loop, no TPA bottleneck).
  - Optionally (`COMPARE_SPLICE = True`) benchmarks **`YichengXia/LoomPythia-2.8B-Splice`**
    (same 32-layer backbone with Chunk-128 TPA Global KV) on the exact same held-out 4-domain
    single-document sequences, isolating the pure effect of the TPA bottleneck at fixed scale.

Runs on a single free Kaggle T4 / P100 / L4 GPU (~3-6 min total) and computes:
  1. Exact Forward Parity Check (`max|diff|` vs. HuggingFace `model(input_ids).logits`).
  2. Observational Step-5 Dual-Stream Geometry (directly comparable to Loom-YAM v2):
     - Full `32 x 32` `cos_dx` & `cos_dM` matrices + lag decay (`lag = 1..6`).
     - `32 x 64` `w_slot_profiles` effective rank (tests whether 64-slot Full MHA partitions
       `M` slots across depth or collapses to low rank like Loom-YAM v2's `2.20 / 18`).
     - Exact linear `MRead` causal attribution (`32 x 33`, verified `sum == 100%` through
       `_m_shift_and_norm`) measuring how much layer `l` actually reads from layer `l - 1`.
     - Per-layer State Rotation `cos(x_{l-1}, x_l)` and `cos(M_{l-1}, M_l)` (degrees).
  3. Causal Depth & Parallelization Interventions (exact tokenizer-invariant Δ BPB):
     - All 16 even-odd pairs `(L_{2k}, L_{2k+1})`: `freeze M` only, `freeze x` only, `freeze BOTH`
       (true parallel `L_{2k} || L_{2k+1}`), and `swap` (`L_{2k+1} -> L_{2k}`).
     - Depth-bucketed sweeps (Early `L00..L09`, Middle `L10..L21`, Late `L22..L31`) across
       `freeze M` / `freeze x` / `freeze BOTH` / `swap`.
     - Per-pair causal profile across all 16 pairs (`k = 0..15`), exported to PNG + JSON.

Usage:
  python scripts/build_loompythia_causal_depth_probe_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "loompythia_causal_depth_probe_kaggle.ipynb"


def _code_cell(source: str, cell_id: str) -> dict:
  return {
      "cell_type": "code",
      "id": cell_id,
      "metadata": {},
      "execution_count": None,
      "outputs": [],
      "source": source.rstrip("\n").splitlines(keepends=True),
  }


def _md_cell(source: str, cell_id: str) -> dict:
  return {
      "cell_type": "markdown",
      "id": cell_id,
      "metadata": {},
      "source": source.rstrip("\n").splitlines(keepends=True),
  }


CELL_01_CONFIG = '''\
# =============================================================================
# CELL 1: LOOMPYTHIA-2.8B CAUSAL DEPTH & STEP-5 PROBE CONFIG (Edit ONLY here!)
# =============================================================================
# Runs cleanly on a single free Kaggle T4 (16 GiB VRAM, ~4-6 min) or L4/A100 GPU.
# Compares Base Full-MHA `Caiyun-AI/LoomPythia-2.8B` vs. optional TPA `YichengXia/LoomPythia-2.8B-Splice`
# on the exact same 4 held-out domains as Loom-YAM v2 (tokenizer-invariant BPB!).

BASE_MODEL_ID = "Caiyun-AI/LoomPythia-2.8B"
SPLICE_MODEL_ID = "YichengXia/LoomPythia-2.8B-Splice"
COMPARE_SPLICE = True           # Set False to benchmark Base Full-MHA LoomPythia-2.8B only

# Precision: "auto" -> bfloat16 on Ampere+/L4/A100/H100, float16 on T4/P100 (float32 on CPU)
MODEL_DTYPE = "auto"

# Single-document held-out evaluation (zero cross-document packing!)
SEQ_LEN = 1024                  # 1024 fits comfortably in 16 GiB T4 VRAM (set 2048 on L4/A100)
EVAL_SEQS_PER_DOMAIN = 8        # 8 x 4 = 32 single-doc seqs (~32k tok) for causal BPB interventions
STEP5_SEQS_PER_DOMAIN = 2       # 2 x 4 = 8 single-doc seqs (~8k tok) for 32x32 cosines & exact MRead attr
EVAL_BATCH_SIZE = 1             # Batch=1 keeps peak T4 VRAM < 9 GiB even at T=1024-2048
MIN_SINGLE_DOC_TOKENS = 512
EVAL_SHARD_SEED = 999_999       # Matches Loom-YAM v2 held-out shards!
HF_TOKEN = None

# Per-pair causal sweep controls
RUN_PER_PAIR_SWEEP = True       # All 16 even-odd pairs (L00||L01 .. L30||L31) individually
RUN_PER_PAIR_SPLIT = False      # Set True on L4/A100 to also run M-only & x-only for every single pair
RUN_SPLICE_PER_PAIR = True      # Run per-pair sweep on Splice too when COMPARE_SPLICE=True

DATA_MIX = [
    {"name": "climbmix",   "repo": "karpathy/climbmix-400b-shuffle", "config": None,             "split": "train", "text_field": "text"},
    {"name": "code",       "repo": "codeparrot/codeparrot-clean",     "config": None,             "split": "train", "text_field": "content"},
    {"name": "finemath",   "repo": "HuggingFaceTB/finemath",          "config": "finemath-3plus", "split": "train", "text_field": "text"},
    {"name": "cosmopedia", "repo": "HuggingFaceTB/smollm-corpus",     "config": "cosmopedia-v2",  "split": "train", "text_field": "text"},
]

OUT_DIR = "/kaggle/working/loompythia_causal_depth_probe"
AUTO_INSTALL_DEPS = True
SEED = 42

print(
    f"[config] base={BASE_MODEL_ID} | compare_splice={COMPARE_SPLICE} ({SPLICE_MODEL_ID}) | "
    f"T={SEQ_LEN}, eval_seqs={EVAL_SEQS_PER_DOMAIN}/dom, step5_seqs={STEP5_SEQS_PER_DOMAIN}/dom"
)
'''


CELL_02_ENV_AND_DATA = '''\
# =============================================================================
# CELL 2: ENVIRONMENT SETUP & HELD-OUT 4-DOMAIN SINGLE-DOC DATA COLLECTOR
# =============================================================================
import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

if AUTO_INSTALL_DEPS:
  for _pkg in ("transformers", "datasets", "accelerate", "huggingface_hub", "matplotlib"):
    try:
      __import__(_pkg)
    except ImportError:
      subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
LN2 = math.log(2.0)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if MODEL_DTYPE == "auto":
  if DEVICE.type == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
  else:
    DTYPE = torch.float32
else:
  DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[MODEL_DTYPE]

print(f"[env] torch={torch.__version__} | device={DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}) | dtype={DTYPE}")

# Load tokenizer once (both Base LoomPythia-2.8B and Splice share the exact NeoX tokenizer)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, token=HF_TOKEN)
VOCAB_SIZE = len(tokenizer)

# Compute exact per-token UTF-8 byte lengths for tokenizer-invariant Bits-Per-Byte (BPB)
# Using GPT-2 / NeoX byte-level BPE decoding when available, falling back to decode() length.
def _build_token_byte_lens(tok) -> np.ndarray:
  vocab_n = max(len(tok), getattr(tok, "vocab_size", 0))
  lens = np.ones((vocab_n,), dtype=np.int32)
  # Byte-level BPE reverse table (exact even for split multi-byte UTF-8 tokens!)
  bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
  vocab = tok.get_vocab()
  special_ids = set(getattr(tok, "all_special_ids", []) or [])
  for tok_str, tid in vocab.items():
    if tid >= vocab_n:
      continue
    if tid in special_ids:
      lens[tid] = 0
    elif all(ch in char_to_byte for ch in tok_str):
      lens[tid] = len(tok_str)  # 1 BPE char == 1 exact UTF-8 byte!
    else:
      lens[tid] = max(len(tok.decode([tid]).encode("utf-8")), 1)
  return lens

TOKEN_BYTE_LENS = _build_token_byte_lens(tokenizer)


@dataclass
class PythiaDomainSplit:
  name: str
  input_ids: np.ndarray     # [N, T] int64
  targets: np.ndarray       # [N, T] int64
  valid_mask: np.ndarray    # [N, T] bool (strictly single-doc, zero cross-doc packing)
  target_bytes: np.ndarray  # [N, T] int32


def collect_single_doc_splits(n_seqs_per_domain: int) -> Dict[str, PythiaDomainSplit]:
  splits: Dict[str, PythiaDomainSplit] = {}
  max_scan = max(500, n_seqs_per_domain * 200)
  for d_idx, spec in enumerate(DATA_MIX):
    dname = spec["name"]
    t0 = time.perf_counter()
    ds = load_dataset(
        spec["repo"],
        spec["config"],
        split=spec["split"],
        streaming=True,
        token=HF_TOKEN,
    )
    ds = ds.shuffle(seed=EVAL_SHARD_SEED + d_idx * 97, buffer_size=512)
    xs, ys, vms, tbs = [], [], [], []
    scanned = 0
    for row in ds:
      scanned += 1
      txt = row.get(spec["text_field"], "")
      if not isinstance(txt, str) or len(txt) < MIN_SINGLE_DOC_TOKENS:
        if scanned >= max_scan:
          break
        continue
      ids = tokenizer.encode(txt, add_special_tokens=False)
      if len(ids) < MIN_SINGLE_DOC_TOKENS + 1:
        if scanned >= max_scan:
          break
        continue
      use_n = min(len(ids), SEQ_LEN + 1)
      n_pred = use_n - 1
      x = np.zeros((SEQ_LEN,), dtype=np.int64)
      y = np.zeros((SEQ_LEN,), dtype=np.int64)
      vm = np.zeros((SEQ_LEN,), dtype=bool)
      x[:n_pred] = ids[:n_pred]
      y[:n_pred] = ids[1:use_n]
      vm[:n_pred] = True
      tb = np.where(vm, TOKEN_BYTE_LENS[np.clip(y, 0, len(TOKEN_BYTE_LENS) - 1)], 0).astype(np.int32)
      xs.append(x); ys.append(y); vms.append(vm); tbs.append(tb)
      if len(xs) >= n_seqs_per_domain or scanned >= max_scan:
        break
    assert len(xs) > 0, f"Failed to collect any held-out single-doc sequences for {dname}"
    splits[dname] = PythiaDomainSplit(
        name=dname,
        input_ids=np.stack(xs),
        targets=np.stack(ys),
        valid_mask=np.stack(vms),
        target_bytes=np.stack(tbs),
    )
    n_vt = int(splits[dname].valid_mask.sum())
    n_vb = int(splits[dname].target_bytes.sum())
    print(
        f"[data] {dname:10s}: collected {len(xs):2d} docs ({n_vt:6d} valid tok, "
        f"{n_vb/max(n_vt,1):.3f} B/tok) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
  return splits


eval_splits = collect_single_doc_splits(EVAL_SEQS_PER_DOMAIN)
'''


CELL_03_LOOMPYTHIA_ENGINE = '''\
# =============================================================================
# CELL 3: UNIFIED LOOMPYTHIA INSTRUMENTATION & CAUSAL DEPTH ENGINE
# =============================================================================
# Works identically on BOTH:
#   - Base `Caiyun-AI/LoomPythia-2.8B` (32-layer Full MHA, strictly causal j < i)
#   - Splice `YichengXia/LoomPythia-2.8B-Splice` (32-layer Chunk-128 TPA Global KV)
# Verifies exact logit parity against HF `model(input_ids).logits` before any probe runs!


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  f = x.float()
  return (f * torch.rsqrt(f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _apply_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  a, b = x.chunk(2, dim=-1)
  return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


def _compute_logits(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
  if hasattr(model, "compute_logits"):
    return model.compute_logits(hidden)
  return model.lm_head(hidden)


def _is_splice_model(model: nn.Module) -> bool:
  return hasattr(model.model, "tpa_writer") and hasattr(model, "create_cache")


def _m_shift_and_norm_with_factors(mha: nn.Module, x_ln1: torch.Tensor, M: torch.Tensor, M_prev: torch.Tensor, shift_valid: torch.Tensor):
  """Exact `_m_shift_and_norm` returning `(M_tilde, z, inv_rms)` for 100%-exact linear MRead attribution."""
  z = torch.sigmoid(mha.W_sg(x_ln1).float()).to(M.dtype)[..., None]
  mixed = (1.0 - z) * M + z * M_prev
  M_s = torch.where(shift_valid[..., None, None], mixed, M)
  f = M_s.float()
  inv_rms = torch.rsqrt(f.pow(2).mean((-2, -1), keepdim=True) + mha.eps)
  M_tilde = (f * inv_rms).to(M.dtype)
  return M_tilde, z, inv_rms


def _m_read_with_weights(mha: nn.Module, M_tilde: torch.Tensor, arm: str, x_ln1: torch.Tensor, xr: torch.Tensor, scale: torch.Tensor):
  """Exact `_m_read` returning `(u [B,T,n,d], eff_w [B,T,n,d_k] FP32)` so `u = einsum(eff_w, M_tilde)`."""
  r = _rms_norm_unit(getattr(mha, f"W_r2_{arm}")(xr).unflatten(-1, (mha.n, -1)), mha.key_eps)
  g = (mha.key_scale * torch.sigmoid(getattr(mha, f"W_rg_{arm}")(x_ln1)))[..., None]
  g_bar = ((1.1 / mha.static_init) * torch.sigmoid(getattr(mha, f"W_rg_bar_{arm}")(x_ln1)))[..., None]
  q_bar = getattr(mha, f"q_bar_{arm}").to(M_tilde.dtype)
  w_eff = ((g * r).float() + g_bar.float() * q_bar.float()[None, None, :, :]) * scale.float()
  u = torch.einsum("btnk,btkd->btnd", w_eff, M_tilde.float()).to(x_ln1.dtype)
  return u, w_eff


def _base_layer_delta(
    layer: nn.Module,
    x_in: torch.Tensor,
    M_in: torch.Tensor,
    M_prev: torch.Tensor,
    shift_valid: torch.Tensor,
    rope: Tuple[torch.Tensor, torch.Tensor],
    allowed_mask: torch.Tensor,
    empty_row: torch.Tensor,
    return_trace: bool = False,
):
  """Run ONE Base Full-MHA LoomPythia layer, returning `(dx, dM)` + optional exact trace."""
  mha = layer.loom_mha
  x_ln1 = layer.ln_1(x_in)
  if return_trace:
    M_tilde, z_shift, inv_rms = _m_shift_and_norm_with_factors(mha, x_ln1, M_in, M_prev, shift_valid)
  else:
    M_tilde = mha._m_shift_and_norm(x_ln1, M_in, M_prev, shift_valid)
    z_shift, inv_rms = None, None

  xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")
  if return_trace:
    q_tilde, w_q = _m_read_with_weights(mha, M_tilde, "q", x_ln1, xr, mha.c_qk)
    k_tilde, w_k = _m_read_with_weights(mha, M_tilde, "k", x_ln1, xr, mha.c_qk)
    v, w_v = _m_read_with_weights(mha, M_tilde, "v", x_ln1, xr, mha.c_vo)
    o_m, w_o = _m_read_with_weights(mha, M_tilde, "o", x_ln1, xr, mha.c_vo)
  else:
    q_tilde = mha._m_read(M_tilde, "q", x_ln1, xr, mha.c_qk)
    k_tilde = mha._m_read(M_tilde, "k", x_ln1, xr, mha.c_qk)
    v = mha._m_read(M_tilde, "v", x_ln1, xr, mha.c_vo)
    o_m = mha._m_read(M_tilde, "o", x_ln1, xr, mha.c_vo)

  qr = mha.W_q(x_ln1).unflatten(-1, (mha.n, -1))
  kr = mha.W_k(x_ln1).unflatten(-1, (mha.n, -1))
  q = mha.q_norm(torch.cat((q_tilde, qr), dim=-1))
  k = mha.k_norm(torch.cat((k_tilde, kr), dim=-1))
  cos, sin = rope
  q = torch.cat((q[..., : mha.d], _apply_half_rope(q[..., mha.d :], cos, sin)), dim=-1)
  k = torch.cat((k[..., : mha.d], _apply_half_rope(k[..., mha.d :], cos, sin)), dim=-1)
  q_scaled = q / math.sqrt(mha.d + mha.r_dim)

  y = F.scaled_dot_product_attention(
      q_scaled.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed_mask, scale=1.0
  ).transpose(1, 2)
  y = y.masked_fill(empty_row[..., None, None], 0)
  o = y + o_m
  dx_attn = mha.W_o(o.flatten(-2))

  x_mid = x_in + dx_attn
  h = layer.ln_2(x_mid)
  dx_ffn = layer.ffn_x(h)
  dx_total = dx_attn + dx_ffn

  if mha.write_M:
    content_a = torch.sigmoid(mha.W_wg(x_ln1))[..., None] * _rms_norm_unit(o, mha.write_eps)
    km_a = _rms_norm_unit(
        mha.W_w2(F.gelu(mha.W_w1(x_ln1), approximate="tanh")).unflatten(-1, (mha.n, -1)),
        mha.write_eps,
    )
    dM_attn = torch.einsum("btnk,btnd->btkd", km_a, content_a)
    mem = (layer.ffn_m(h).float() / layer.ffn_divisor).to(h.dtype).unflatten(-1, (layer.n, -1))
    content_f = torch.sigmoid(layer.ffn_W_wg(h))[..., None] * mem
    km_f = _rms_norm_unit(
        layer.ffn_W_w2(F.gelu(layer.ffn_W_w1(h), approximate="tanh")).unflatten(-1, (layer.n, -1)),
        layer.write_eps,
    )
    dM_ffn = torch.einsum("btnk,btnd->btkd", km_f, content_f)
    dM_total = dM_attn + dM_ffn
  else:
    km_a = km_f = None
    dM_total = torch.zeros_like(M_in)

  if not return_trace:
    return dx_total, dM_total

  # Exact back-projection for 100%-summing linear MRead attribution
  r_bp = (
      torch.einsum("btnk,btnd->btkd", w_q, q_tilde.float())
      + torch.einsum("btnk,btnd->btkd", w_k, k_tilde.float())
      + torch.einsum("btnk,btnd->btkd", w_v, v.float())
      + torch.einsum("btnk,btnd->btkd", w_o, o_m.float())
  )
  r_sq = (
      q_tilde.float().pow(2).sum((-2, -1))
      + k_tilde.float().pow(2).sum((-2, -1))
      + v.float().pow(2).sum((-2, -1))
      + o_m.float().pow(2).sum((-2, -1))
  )
  if mha.write_M:
    w_slot_prof = km_a.float().pow(2).sum(dim=2) + km_f.float().pow(2).sum(dim=2)  # [B, T, d_k]
  else:
    w_slot_prof = torch.zeros((x_in.shape[0], x_in.shape[1], M_in.shape[2]), device=x_in.device, dtype=torch.float32)

  return dx_total, dM_total, {
      "z_shift": z_shift,
      "inv_rms": inv_rms,
      "r_bp": r_bp,
      "r_sq": r_sq,
      "w_slot_prof": w_slot_prof,
  }


@torch.inference_mode()
def forward_base_loompythia_intervention(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    par_pairs_x: Optional[set] = None,
    par_pairs_m: Optional[set] = None,
    swap_pairs: Optional[set] = None,
    return_logits: bool = False,
):
  """Run Base Full-MHA LoomPythia-2.8B with exact pairwise split-stream parallelization or swap.

  `par_pairs_x`, `par_pairs_m`, `swap_pairs` contain pair indices `k in 0..(L//2 - 1)` corresponding
  to adjacent layer pair `(2k, 2k + 1)`.
  """
  par_pairs_x = par_pairs_x or set()
  par_pairs_m = par_pairs_m or set()
  swap_pairs = swap_pairs or set()

  B, T = input_ids.shape
  device = input_ids.device
  x = model.model.embed_tokens(input_ids)
  pos = torch.arange(T, device=device)[None].expand(B, T)
  allowed = (torch.arange(T, device=device)[None, :] < torch.arange(T, device=device)[:, None])[None]
  empty_row = ~allowed.any(-1)
  allowed_mask = (allowed | empty_row[..., None])[:, None]
  shift_valid = torch.ones((B, T), dtype=torch.bool, device=device)
  shift_valid[:, 0] = False
  rope = model.model.layers[0].loom_mha.rotary.table(pos, x.dtype)
  M = model.model.embed_write(x)

  layers = model.model.layers
  n_pairs = len(layers) // 2
  for k in range(n_pairs):
    l0, l1 = 2 * k, 2 * k + 1
    if k in swap_pairs:
      # Swap execution order: run layer l1 first, then layer l0
      M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
      dx1, dM1 = _base_layer_delta(layers[l1], x, M, M_prev, shift_valid, rope, allowed_mask, empty_row)
      x = x + dx1
      M = M + dM1
      M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
      dx0, dM0 = _base_layer_delta(layers[l0], x, M, M_prev, shift_valid, rope, allowed_mask, empty_row)
      x = x + dx0
      M = M + dM0
    else:
      x_pre, M_pre = x, M
      M_prev_0 = torch.cat((M_pre[:, :1], M_pre[:, :-1]), dim=1)
      dx0, dM0 = _base_layer_delta(layers[l0], x_pre, M_pre, M_prev_0, shift_valid, rope, allowed_mask, empty_row)
      x_mid = x_pre + dx0
      M_mid = M_pre + dM0

      x_in_1 = x_pre if (k in par_pairs_x) else x_mid
      M_in_1 = M_pre if (k in par_pairs_m) else M_mid
      M_prev_1 = torch.cat((M_in_1[:, :1], M_in_1[:, :-1]), dim=1)
      dx1, dM1 = _base_layer_delta(layers[l1], x_in_1, M_in_1, M_prev_1, shift_valid, rope, allowed_mask, empty_row)
      # Preserve both layers' deltas additively (pure parallelization, NOT layer dropping!)
      x = x_mid + dx1
      M = M_mid + dM1

  hidden = model.model.norm(x)
  logits = _compute_logits(model, hidden)
  if return_logits:
    return logits
  assert targets is not None
  nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(B, T)
  return nll


@torch.inference_mode()
def forward_splice_loompythia_intervention(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
    par_pairs_x: Optional[set] = None,
    par_pairs_m: Optional[set] = None,
    swap_pairs: Optional[set] = None,
    return_logits: bool = False,
):
  """Run Splice Chunk-128 TPA LoomPythia-2.8B with exact pairwise split-stream parallelization or swap."""
  par_pairs_x = par_pairs_x or set()
  par_pairs_m = par_pairs_m or set()
  swap_pairs = swap_pairs or set()

  m = model.model
  cfg = model.config
  x_full = m.embed_tokens(input_ids)
  B, T, _ = x_full.shape
  device = x_full.device
  W = cfg.chunk_size
  n_trunk = cfg.n_trunk_layers
  n_layers = cfg.num_hidden_layers
  assert n_trunk % 2 == 0 and n_layers % 2 == 0, "Expected even trunk/total layers for pairwise sweep"

  cache = model.create_cache(store_mode="expanded", use_triton_decode=False)
  rotary = m.layers[0].loom_mha.rotary
  out_segments = []

  def _run_pair_segment(k: int, x: torch.Tensor, M: torch.Tensor, shift_valid, rope, q_positions, t0: int, max_glob_len: int):
    l0, l1 = 2 * k, 2 * k + 1
    if k in swap_pairs:
      # Swap execution order (each layer keeps its own local & global KV cache slot)
      for l_idx in (l1, l0):
        pm = cache.loom_m[l_idx]
        first = pm[:, None] if pm is not None else M[:, :1]
        M_prev = torch.cat((first, M[:, :-1]), dim=1)
        cache.loom_m[l_idx] = M[:, -1].detach()
        kg_l, vg_l, gfac_l = cache.get_global_for_layer(l_idx, max_glob_len, allow_factors_tuple=False)
        x, M, k_c, v_c = m.layers[l_idx].forward_segment(
            x=x, M=M, M_prev=M_prev, shift_valid=shift_valid, rope=rope,
            q_positions=q_positions,
            k_loc_prev=cache.local_k[l_idx], v_loc_prev=cache.local_v[l_idx],
            loc_prev_start=cache.local_pos_start[l_idx],
            k_glob=kg_l, v_glob=vg_l, global_factors=gfac_l,
        )
        cache.update_local(l_idx, k_c, v_c, t0)
      return x, M

    x_pre, M_pre = x, M
    pm0 = cache.loom_m[l0]
    first0 = pm0[:, None] if pm0 is not None else M_pre[:, :1]
    M_prev0 = torch.cat((first0, M_pre[:, :-1]), dim=1)
    cache.loom_m[l0] = M_pre[:, -1].detach()
    kg0, vg0, gfac0 = cache.get_global_for_layer(l0, max_glob_len, allow_factors_tuple=False)
    x_mid, M_mid, k0_c, v0_c = m.layers[l0].forward_segment(
        x=x_pre, M=M_pre, M_prev=M_prev0, shift_valid=shift_valid, rope=rope,
        q_positions=q_positions,
        k_loc_prev=cache.local_k[l0], v_loc_prev=cache.local_v[l0],
        loc_prev_start=cache.local_pos_start[l0],
        k_glob=kg0, v_glob=vg0, global_factors=gfac0,
    )
    cache.update_local(l0, k0_c, v0_c, t0)

    x_in_1 = x_pre if (k in par_pairs_x) else x_mid
    M_in_1 = M_pre if (k in par_pairs_m) else M_mid
    pm1 = cache.loom_m[l1]
    first1 = pm1[:, None] if pm1 is not None else M_in_1[:, :1]
    M_prev1 = torch.cat((first1, M_in_1[:, :-1]), dim=1)
    cache.loom_m[l1] = M_in_1[:, -1].detach()
    kg1, vg1, gfac1 = cache.get_global_for_layer(l1, max_glob_len, allow_factors_tuple=False)
    x_out_1, M_out_1, k1_c, v1_c = m.layers[l1].forward_segment(
        x=x_in_1, M=M_in_1, M_prev=M_prev1, shift_valid=shift_valid, rope=rope,
        q_positions=q_positions,
        k_loc_prev=cache.local_k[l1], v_loc_prev=cache.local_v[l1],
        loc_prev_start=cache.local_pos_start[l1],
        k_glob=kg1, v_glob=vg1, global_factors=gfac1,
    )
    cache.update_local(l1, k1_c, v1_c, t0)
    dx1 = x_out_1 - x_in_1
    dM1 = M_out_1 - M_in_1
    return x_mid + dx1, M_mid + dM1

  offset = 0
  while offset < T:
    seg_len = min(W, T - offset)
    t0 = offset
    t1 = t0 + seg_len
    x = x_full[:, offset:t1]
    M = m.embed_write(x)
    q_positions = torch.arange(t0, t1, device=device)
    rope = rotary.table(q_positions[None].expand(B, seg_len), x.dtype)
    shift_valid = torch.ones((B, seg_len), dtype=torch.bool, device=device)
    if t0 == 0:
      shift_valid[:, 0] = False
    max_glob_len = max(0, t1 - W)

    for k in range(n_trunk // 2):
      x, M = _run_pair_segment(k, x, M, shift_valid, rope, q_positions, t0, max_glob_len)

    a_k, b_k, a_v, b_v = m.tpa_writer.forward_factors(x, M, rope)
    cache.append_global_factors(a_k, b_k, a_v, b_v)

    for k in range(n_trunk // 2, n_layers // 2):
      x, M = _run_pair_segment(k, x, M, shift_valid, rope, q_positions, t0, max_glob_len)

    out_segments.append(x)
    cache.seq_len = t1
    cache.last_pos = torch.full((B,), t1 - 1, dtype=torch.long, device=device)
    offset += seg_len

  hidden = m.norm(torch.cat(out_segments, dim=1))
  logits = _compute_logits(model, hidden)
  if return_logits:
    return logits
  assert targets is not None
  nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(B, T)
  return nll


@torch.inference_mode()
def run_base_step5_geometry(model: nn.Module, splits: Dict[str, PythiaDomainSplit], n_seqs_per_dom: int) -> dict:
  """Observational Step-5 geometry on Base Full-MHA LoomPythia-2.8B (directly comparable to Loom-YAM v2)."""
  L = len(model.model.layers)
  d_k = model.config.d_k
  n_src = L + 1  # Init(M0) + L00..L31

  cos_dx_sum = np.zeros((L, L), dtype=np.float64)
  cos_dM_sum = np.zeros((L, L), dtype=np.float64)
  rot_x_sum = np.zeros((L,), dtype=np.float64)
  rot_m_sum = np.zeros((L,), dtype=np.float64)
  rel_dx_sum = np.zeros((L,), dtype=np.float64)
  rel_dM_sum = np.zeros((L,), dtype=np.float64)
  w_slot_sum = np.zeros((L, d_k), dtype=np.float64)
  mread_attr_sum = np.zeros((L, n_src), dtype=np.float64)
  total_tok = 0.0
  max_attr_closure_err = 0.0

  for dname, sp in splits.items():
    n_use = min(n_seqs_per_dom, sp.input_ids.shape[0])
    for s_idx in range(n_use):
      vm = sp.valid_mask[s_idx]  # [T]
      n_v = int(vm.sum())
      if n_v <= 0:
        continue
      ids_t = torch.from_numpy(sp.input_ids[s_idx : s_idx + 1]).to(DEVICE)
      vm_t = torch.from_numpy(vm).to(DEVICE)  # [T]
      B, T = ids_t.shape
      x = model.model.embed_tokens(ids_t)
      pos = torch.arange(T, device=DEVICE)[None]
      allowed = (torch.arange(T, device=DEVICE)[None, :] < torch.arange(T, device=DEVICE)[:, None])[None]
      empty_row = ~allowed.any(-1)
      allowed_mask = (allowed | empty_row[..., None])[:, None]
      shift_valid = torch.ones((B, T), dtype=torch.bool, device=DEVICE)
      shift_valid[:, 0] = False
      rope = model.model.layers[0].loom_mha.rotary.table(pos, x.dtype)
      M = model.model.embed_write(x)

      dx_list = []
      dM_sources = [M.detach()]  # source 0 = Init(M0)
      dM_layer_list = []

      for l_i, layer in enumerate(model.model.layers):
        M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
        dx_l, dM_l, tr = _base_layer_delta(
            layer, x, M, M_prev, shift_valid, rope, allowed_mask, empty_row, return_trace=True
        )
        # Exact linear MRead attribution through `_m_shift_and_norm`
        z_s, inv_r, r_bp, r_sq = tr["z_shift"], tr["inv_rms"], tr["r_bp"], tr["r_sq"].clamp_min(1e-12)
        row_sum = torch.zeros((T,), device=DEVICE, dtype=torch.float64)
        for src_j, dM_src in enumerate(dM_sources):
          dM_src_prev = torch.cat((dM_src[:, :1], dM_src[:, :-1]), dim=1)
          dM_s_mix = torch.where(shift_valid[..., None, None], (1.0 - z_s) * dM_src + z_s * dM_src_prev, dM_src)
          dM_tilde_s = dM_s_mix.float() * inv_r
          frac = (dM_tilde_s * r_bp).sum(dim=(-2, -1)) / r_sq  # [1, T]
          frac_1d = frac[0].double()
          mread_attr_sum[l_i, src_j] += float(frac_1d[vm_t].sum().item())
          row_sum += frac_1d
        err = float((row_sum[vm_t] - 1.0).abs().max().item())
        max_attr_closure_err = max(max_attr_closure_err, err)

        w_slot_sum[l_i] += tr["w_slot_prof"][0][vm_t].sum(dim=0).double().cpu().numpy()

        x_next = x + dx_l
        M_next = M + dM_l

        # State rotation & relative step norms on valid tokens
        xv0, xv1 = x[0][vm_t].float(), x_next[0][vm_t].float()
        mv0, mv1 = M[0][vm_t].float().reshape(n_v, -1), M_next[0][vm_t].float().reshape(n_v, -1)
        dxv, dMv = dx_l[0][vm_t].float(), dM_l[0][vm_t].float().reshape(n_v, -1)
        rot_x_sum[l_i] += float(F.cosine_similarity(xv0, xv1, dim=-1).sum().item())
        rot_m_sum[l_i] += float(F.cosine_similarity(mv0, mv1, dim=-1).sum().item())
        rel_dx_sum[l_i] += float((dxv.norm(dim=-1) / xv0.norm(dim=-1).clamp_min(1e-12)).sum().item())
        rel_dM_sum[l_i] += float((dMv.norm(dim=-1) / mv0.norm(dim=-1).clamp_min(1e-12)).sum().item())

        dx_list.append(F.normalize(dxv, dim=-1))
        dM_layer_list.append(F.normalize(dMv, dim=-1) if layer.loom_mha.write_M else torch.zeros_like(dMv))
        dM_sources.append(dM_l.detach())
        x, M = x_next, M_next

      # 32 x 32 layer update cosine matrices
      Ux = torch.stack(dx_list, dim=0)        # [L, N_v, D]
      Um = torch.stack(dM_layer_list, dim=0)  # [L, N_v, d_k*d]
      cos_dx_sum += torch.einsum("ind,jnd->ij", Ux, Ux).double().cpu().numpy()
      cos_dM_sum += torch.einsum("ind,jnd->ij", Um, Um).double().cpu().numpy()
      total_tok += float(n_v)

  inv_t = 1.0 / max(total_tok, 1.0)
  cos_dx = cos_dx_sum * inv_t
  cos_dM = cos_dM_sum * inv_t
  w_slot = w_slot_sum * inv_t
  mread_attr = mread_attr_sum * inv_t
  rot_x = rot_x_sum * inv_t
  rot_m = rot_m_sum * inv_t
  rel_dx = rel_dx_sum * inv_t
  rel_dM = rel_dM_sum * inv_t

  # Slot effective rank across writing layers (exclude write_M=False layers like L31)
  write_mask = [bool(layer.loom_mha.write_M) for layer in model.model.layers]
  w_active = w_slot[write_mask]
  w_norm = w_active / (np.linalg.norm(w_active, axis=1, keepdims=True) + 1e-12)
  sv = np.linalg.svd(w_norm, compute_uv=False)
  p_sv = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
  slot_erank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
  iu_w = np.triu_indices(w_norm.shape[0], k=1)
  slot_cos_mat = w_norm @ w_norm.T

  print(
      f"[step5-base] valid_tok={int(total_tok)} | max MRead closure err={max_attr_closure_err:.2e} | "
      f"adj cos_dx={np.mean([cos_dx[i,i+1] for i in range(L-1)]):+.4f}, "
      f"adj cos_dM={np.mean([cos_dM[i,i+1] for i in range(L-2)]):+.4f} | "
      f"slot_erank={slot_erank:.2f}/{int(sum(write_mask))} (mean slot cos={slot_cos_mat[iu_w].mean():.4f})"
  )
  assert max_attr_closure_err < 1e-2, f"MRead attribution closure failed: {max_attr_closure_err}"
  return {
      "valid_tokens": int(total_tok),
      "max_attr_closure_err": max_attr_closure_err,
      "write_M_mask": write_mask,
      "cos_dx_32x32": cos_dx.tolist(),
      "cos_dM_32x32": cos_dM.tolist(),
      "rel_dx_norm": rel_dx.tolist(),
      "rel_dM_norm": rel_dM.tolist(),
      "rot_cos_x": rot_x.tolist(),
      "rot_cos_m": rot_m.tolist(),
      "rot_deg_x": np.degrees(np.arccos(np.clip(rot_x, -1.0, 1.0))).tolist(),
      "rot_deg_m": np.degrees(np.arccos(np.clip(rot_m, -1.0, 1.0))).tolist(),
      "w_slot_profiles": w_slot.tolist(),
      "slot_erank": slot_erank,
      "slot_cos_mean": float(slot_cos_mat[iu_w].mean()),
      "mread_attr_32x33": mread_attr.tolist(),
  }


def build_causal_suite(n_layers: int, run_per_pair: bool, run_per_pair_split: bool) -> List[Tuple[str, str, dict]]:
  n_pairs = n_layers // 2
  all_p = set(range(n_pairs))
  early_p = set(range(0, min(5, n_pairs)))                 # L00..L09
  mid_p = set(range(min(5, n_pairs), min(11, n_pairs)))    # L10..L21
  late_p = set(range(min(11, n_pairs), n_pairs))           # L22..L31

  specs = [
      ("baseline",        "Exact serial baseline",                                  {"x": set(), "m": set(), "swap": set()}),
      ("all_par_M",       "All 16 pairs: freeze M only (x serial)",                 {"x": set(), "m": all_p, "swap": set()}),
      ("all_par_x",       "All 16 pairs: freeze x only (M serial)",                 {"x": all_p, "m": set(), "swap": set()}),
      ("all_par_both",    "All 16 pairs: freeze BOTH x & M (L2k || L2k+1)",         {"x": all_p, "m": all_p, "swap": set()}),
      ("all_swap",        "All 16 pairs: swap order L2k+1 -> L2k",                  {"x": set(), "m": set(), "swap": all_p}),
      # Depth-bucketed controls
      ("early_par_M",     "Early L00-L09: freeze M only",                           {"x": set(), "m": early_p, "swap": set()}),
      ("early_par_x",     "Early L00-L09: freeze x only",                           {"x": early_p, "m": set(), "swap": set()}),
      ("early_par_both",  "Early L00-L09: freeze BOTH",                             {"x": early_p, "m": early_p, "swap": set()}),
      ("early_swap",      "Early L00-L09: swap pairs",                              {"x": set(), "m": set(), "swap": early_p}),
      ("mid_par_M",       "Middle L10-L21: freeze M only",                          {"x": set(), "m": mid_p, "swap": set()}),
      ("mid_par_x",       "Middle L10-L21: freeze x only",                          {"x": mid_p, "m": set(), "swap": set()}),
      ("mid_par_both",    "Middle L10-L21: freeze BOTH",                            {"x": mid_p, "m": mid_p, "swap": set()}),
      ("mid_swap",        "Middle L10-L21: swap pairs",                             {"x": set(), "m": set(), "swap": mid_p}),
      ("late_par_M",      "Late L22-L31: freeze M only",                            {"x": set(), "m": late_p, "swap": set()}),
      ("late_par_x",      "Late L22-L31: freeze x only",                            {"x": late_p, "m": set(), "swap": set()}),
      ("late_par_both",   "Late L22-L31: freeze BOTH",                              {"x": late_p, "m": late_p, "swap": set()}),
      ("late_swap",       "Late L22-L31: swap pairs",                               {"x": set(), "m": set(), "swap": late_p}),
  ]
  if run_per_pair:
    for k in range(n_pairs):
      specs.append((f"pair{k:02d}_par_both", f"Pair L{2*k:02d}||L{2*k+1:02d} (BOTH)", {"x": {k}, "m": {k}, "swap": set()}))
      if run_per_pair_split:
        specs.append((f"pair{k:02d}_par_M", f"Pair L{2*k:02d}||L{2*k+1:02d} (M only)", {"x": set(), "m": {k}, "swap": set()}))
        specs.append((f"pair{k:02d}_par_x", f"Pair L{2*k:02d}||L{2*k+1:02d} (x only)", {"x": {k}, "m": set(), "swap": set()}))
  return specs


@torch.inference_mode()
def evaluate_loompythia_suite(model: nn.Module, model_tag: str, specs: List[Tuple[str, str, dict]]) -> Tuple[dict, float]:
  is_splice = _is_splice_model(model)
  fwd_fn = forward_splice_loompythia_intervention if is_splice else forward_base_loompythia_intervention

  # Exact parity self-check against HuggingFace model(input_ids).logits
  sp0 = next(iter(eval_splits.values()))
  chk_ids = torch.from_numpy(sp0.input_ids[:1, : min(256, SEQ_LEN)]).to(DEVICE)
  ref_logits = model(chk_ids, use_cache=False).logits.float()
  our_logits = fwd_fn(model, chk_ids, return_logits=True).float()
  parity_diff = float((ref_logits - our_logits).abs().max().item())
  tol = 1e-1 if DTYPE in (torch.bfloat16, torch.float16) else 1e-3
  print(f"[{model_tag} self-check] max|logits diff| vs HF forward = {parity_diff:.3e} (tol={tol:.1e})")
  assert parity_diff <= tol, f"Parity check failed for {model_tag}: diff={parity_diff}"

  results: Dict[str, dict] = {}
  t_all = time.perf_counter()
  for idx, (m_name, m_desc, cfg_m) in enumerate(specs, start=1):
    t0 = time.perf_counter()
    dom_res = {}
    for dname, sp in eval_splits.items():
      n_seq, t_len = sp.input_ids.shape
      nll_all = np.zeros((n_seq, t_len), dtype=np.float32)
      for s0 in range(0, n_seq, EVAL_BATCH_SIZE):
        s1 = min(s0 + EVAL_BATCH_SIZE, n_seq)
        ids_b = torch.from_numpy(sp.input_ids[s0:s1]).to(DEVICE)
        y_b = torch.from_numpy(sp.targets[s0:s1]).to(DEVICE)
        nll_b = fwd_fn(
            model, ids_b, targets=y_b,
            par_pairs_x=cfg_m["x"], par_pairs_m=cfg_m["m"], swap_pairs=cfg_m["swap"],
        )
        nll_all[s0:s1] = nll_b.float().cpu().numpy()
      vm = sp.valid_mask
      pos = np.arange(t_len)[None, :]
      m_lt = vm & (pos < 128)
      m_ge = vm & (pos >= 128)

      def _bpb(mask):
        bs = float(np.sum(np.where(mask, sp.target_bytes, 0)))
        return float(np.sum(np.where(mask, nll_all, 0.0))) / (bs * LN2) if bs > 0 else None

      dom_res[dname] = {
          "nats_all": float(np.sum(np.where(vm, nll_all, 0.0))) / max(float(np.sum(vm)), 1.0),
          "bpb_all": _bpb(vm),
          "bpb_lt_128": _bpb(m_lt),
          "bpb_ge_128": _bpb(m_ge),
          "valid_tokens": int(vm.sum()),
      }
    macro_bpb = float(np.mean([v["bpb_all"] for v in dom_res.values()]))
    macro_nats = float(np.mean([v["nats_all"] for v in dom_res.values()]))
    macro_lt = float(np.mean([v["bpb_lt_128"] for v in dom_res.values() if v["bpb_lt_128"] is not None]))
    macro_ge = float(np.mean([v["bpb_ge_128"] for v in dom_res.values() if v["bpb_ge_128"] is not None]))
    results[m_name] = {
        "mode": m_name,
        "description": m_desc,
        "elapsed_s": time.perf_counter() - t0,
        "domains": dom_res,
        "macro": {"nats_all": macro_nats, "bpb_all": macro_bpb, "bpb_lt_128": macro_lt, "bpb_ge_128": macro_ge},
    }
    base_b = results["baseline"]["macro"]["bpb_all"]
    d_b = macro_bpb - base_b
    eta = ((time.perf_counter() - t_all) / idx) * (len(specs) - idx)
    print(
        f"  [{model_tag} {idx:2d}/{len(specs):2d}] {m_name:16s} | BPB={macro_bpb:.4f} (Δ={d_b:+.4f}) "
        f"| <128:{macro_lt:.4f} >=128:{macro_ge:.4f} | {results[m_name]['elapsed_s']:.1f}s (ETA {eta/60:.1f}m)",
        flush=True,
    )
  return results, parity_diff
'''


CELL_04_RUN_PROBES = '''\
# =============================================================================
# CELL 4: RUN BASE FULL-MHA LOOMPYTHIA-2.8B (+ OPTIONAL SPLICE TPA COMPARISON)
# =============================================================================

print(f"\\n[load] Loading Base Full-MHA LoomPythia: {BASE_MODEL_ID} ({DTYPE})...")
t_l0 = time.perf_counter()
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE, token=HF_TOKEN
).to(DEVICE).eval()
n_layers_base = len(base_model.model.layers)
print(f"[load] Loaded Base ({n_layers_base}L, d_k={base_model.config.d_k}, d={base_model.config.head_dim if hasattr(base_model.config, 'head_dim') else base_model.model.layers[0].loom_mha.d}) in {time.perf_counter()-t_l0:.1f}s")

base_step5 = run_base_step5_geometry(base_model, eval_splits, STEP5_SEQS_PER_DOMAIN)
base_specs = build_causal_suite(n_layers_base, RUN_PER_PAIR_SWEEP, RUN_PER_PAIR_SPLIT)
base_causal, base_parity = evaluate_loompythia_suite(base_model, "base_mha", base_specs)

# Free Base model VRAM before loading Splice (safe on 16 GiB Kaggle T4!)
del base_model
gc.collect()
if DEVICE.type == "cuda":
  torch.cuda.empty_cache()

splice_causal = None
splice_parity = None
if COMPARE_SPLICE:
  print(f"\\n[load] Loading Splice TPA LoomPythia: {SPLICE_MODEL_ID} ({DTYPE})...")
  t_l1 = time.perf_counter()
  splice_model = AutoModelForCausalLM.from_pretrained(
      SPLICE_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE, token=HF_TOKEN
  ).to(DEVICE).eval()
  n_layers_splice = len(splice_model.model.layers)
  print(f"[load] Loaded Splice ({n_layers_splice}L, chunk={splice_model.config.chunk_size}, trunk={splice_model.config.n_trunk_layers}) in {time.perf_counter()-t_l1:.1f}s")
  splice_specs = build_causal_suite(n_layers_splice, RUN_SPLICE_PER_PAIR, False)
  splice_causal, splice_parity = evaluate_loompythia_suite(splice_model, "splice_tpa", splice_specs)
  del splice_model
  gc.collect()
  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
'''


CELL_05_PLOT_AND_EXPORT = '''\
# =============================================================================
# CELL 5: COMPARISON TABLES, 4-PANEL DASHBOARD & JSON EXPORT
# =============================================================================

base_bpb = base_causal["baseline"]["macro"]["bpb_all"]
splice_bpb = splice_causal["baseline"]["macro"]["bpb_all"] if splice_causal is not None else None

print("\\n=== TABLE 1: LOOMPYTHIA-2.8B CAUSAL DEPTH (BASE FULL-MHA vs SPLICE TPA) ===")
hdr = f"{'Mode':16s} | {'Base BPB':>8s} | {'Base ΔBPB':>9s}"
if splice_causal is not None:
  hdr += f" | {'Splice BPB':>10s} | {'Splice ΔBPB':>11s} | {'Diff(S-B)':>9s}"
hdr += " | Description"
print(hdr)
print("-" * len(hdr))
for k in [
    "baseline", "all_par_M", "all_par_x", "all_par_both", "all_swap",
    "early_par_M", "early_par_x", "early_par_both", "early_swap",
    "mid_par_M", "mid_par_x", "mid_par_both", "mid_swap",
    "late_par_M", "late_par_x", "late_par_both", "late_swap",
]:
  rb = base_causal[k]
  db = rb["macro"]["bpb_all"] - base_bpb
  line = f"{k:16s} | {rb['macro']['bpb_all']:8.4f} | {db:+9.4f}"
  if splice_causal is not None and k in splice_causal:
    rs = splice_causal[k]
    ds = rs["macro"]["bpb_all"] - splice_bpb
    line += f" | {rs['macro']['bpb_all']:10.4f} | {ds:+11.4f} | {ds - db:+9.4f}"
  line += f" | {rb['description']}"
  print(line)

# Extract Base observational MRead chaining for every adjacent pair (L2k -> L2k+1)
mread_32x33 = np.array(base_step5["mread_attr_32x33"])
cos_dx_32 = np.array(base_step5["cos_dx_32x32"])
cos_dM_32 = np.array(base_step5["cos_dM_32x32"])
n_pairs = len(base_step5["rot_deg_x"]) // 2

print("\\n=== TABLE 2: PER-PAIR OBSERVATIONAL (MRead & Cosine) vs CAUSAL ΔBPB ===")
print(f"{'Pair':10s} | {'L2k+1 reads L2k':>15s} | {'prior_cos':>9s} | {'cos_dx':>7s} | {'cos_dM':>7s} | {'Base ΔBPB':>9s}" + (f" | {'Splice ΔBPB':>11s}" if (splice_causal and RUN_SPLICE_PER_PAIR) else ""))
pair_base_db, pair_splice_db, pair_mread_prev = [], [], []
for k in range(n_pairs):
  l0, l1 = 2 * k, 2 * k + 1
  # Source index of layer l0 in `mread_attr_32x33` is `l0 + 1` (source 0 is Init)
  prev_read = float(mread_32x33[l1, l0 + 1])
  v0 = mread_32x33[l0, : l0 + 1]
  v1 = mread_32x33[l1, : l0 + 1]
  p_cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
  pair_mread_prev.append(100.0 * prev_read)
  pk = f"pair{k:02d}_par_both"
  db_p = (base_causal[pk]["macro"]["bpb_all"] - base_bpb) if pk in base_causal else float("nan")
  pair_base_db.append(db_p)
  row_s = f"L{l0:02d}->L{l1:02d}  | {100*prev_read:14.1f}% | {p_cos:9.4f} | {cos_dx_32[l0,l1]:+7.4f} | {cos_dM_32[l0,l1]:+7.4f} | {db_p:+9.4f}"
  if splice_causal and pk in splice_causal:
    ds_p = splice_causal[pk]["macro"]["bpb_all"] - splice_bpb
    pair_splice_db.append(ds_p)
    row_s += f" | {ds_p:+11.4f}"
  print(row_s)

png_path = Path(OUT_DIR) / "loompythia_causal_depth_dashboard.png"
try:
  import matplotlib.pyplot as plt

  # --- 4-Panel Dashboard ---
  fig, axes = plt.subplots(2, 2, figsize=(16, 11))

  # Panel 1: Split-stream all-pairs & bucketed ΔBPB (Base vs Splice)
  ax = axes[0, 0]
  p1_keys = ["all_par_M", "all_par_x", "all_par_both", "all_swap", "early_par_both", "mid_par_both", "late_par_both"]
  p1_lbls = ["All\\nM-only", "All\\nx-only", "All\\nBOTH", "All\\nSwap", "Early\\nBOTH", "Mid\\nBOTH", "Late\\nBOTH"]
  xb = np.arange(len(p1_keys))
  vb = [base_causal[k]["macro"]["bpb_all"] - base_bpb for k in p1_keys]
  if splice_causal is not None:
    vs = [splice_causal[k]["macro"]["bpb_all"] - splice_bpb for k in p1_keys]
    ax.bar(xb - 0.19, vb, width=0.38, label="Base Full-MHA", color="#2171b5")
    ax.bar(xb + 0.19, vs, width=0.38, label="Splice TPA-128", color="#e6550d")
    ax.legend(fontsize=9)
  else:
    ax.bar(xb, vb, width=0.55, color="#2171b5")
  ax.set_xticks(xb); ax.set_xticklabels(p1_lbls, fontsize=8)
  ax.axhline(0.0, color="black", lw=0.8)
  ax.set_ylabel("Δ Macro BPB")
  ax.set_title("LoomPythia-2.8B Split-Stream Parallelization & Swap")

  # Panel 2: Per-pair causal ΔBPB across all 16 pairs (L00||L01 .. L30||L31)
  ax = axes[0, 1]
  xp = np.arange(n_pairs)
  if RUN_PER_PAIR_SWEEP:
    ax.plot(xp, pair_base_db, marker="o", lw=1.8, label="Base Full-MHA ΔBPB", color="#2171b5")
    if pair_splice_db:
      ax.plot(xp, pair_splice_db, marker="s", lw=1.8, label="Splice TPA ΔBPB", color="#e6550d")
    ax.set_ylabel("Pairwise Parallelization ΔBPB (BOTH)")
    ax.legend(loc="upper left", fontsize=8)
  ax2 = ax.twinx()
  ax2.bar(xp, pair_mread_prev, alpha=0.25, color="#31a354", label="L2k+1 reads L2k on M (%)")
  ax2.set_ylabel("MRead share from L2k (%)", color="#31a354")
  ax.set_xticks(xp); ax.set_xticklabels([f"{2*k}-{2*k+1}" for k in range(n_pairs)], fontsize=7, rotation=45)
  ax.set_title("Depth Profile: Causal ΔBPB vs. Observational MRead Chaining")
  ax.grid(alpha=0.3)

  # Panel 3: 32 x 32 cos_dM heatmap (Base Full-MHA)
  ax = axes[1, 0]
  im = ax.imshow(cos_dM_32, vmin=-0.3, vmax=0.5, cmap="RdBu_r")
  ax.set_title(f"Base Full-MHA 32x32 cos(dM) | slot_erank={base_step5['slot_erank']:.2f}/31")
  ax.set_xlabel("Layer j"); ax.set_ylabel("Layer i")
  plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

  # Panel 4: Per-layer State Rotation angle (degrees) for x vs M
  ax = axes[1, 1]
  lx = np.arange(len(base_step5["rot_deg_x"]))
  ax.plot(lx, base_step5["rot_deg_x"], marker="o", ms=4, lw=1.6, label="x rotation (deg)", color="#1b9e77")
  ax.plot(lx, base_step5["rot_deg_m"], marker="s", ms=4, lw=1.6, label="M rotation (deg)", color="#d95f02")
  ax.set_xlabel("Layer"); ax.set_ylabel("State Rotation Angle [deg]")
  ax.set_title("Base Full-MHA Per-Layer State Rotation (x vs M)")
  ax.grid(alpha=0.3); ax.legend(fontsize=8)

  plt.tight_layout()
  plt.savefig(png_path, dpi=150, bbox_inches="tight")
  plt.show()
  print(f"\\n[export] Saved dashboard -> {png_path}")
except ImportError:
  print("\\n[plot] matplotlib not installed; skipping PNG dashboard.")

report = {
    "base_model_id": BASE_MODEL_ID,
    "splice_model_id": SPLICE_MODEL_ID if COMPARE_SPLICE else None,
    "dtype": str(DTYPE),
    "seq_len": int(SEQ_LEN),
    "eval_seqs_per_domain": int(EVAL_SEQS_PER_DOMAIN),
    "step5_seqs_per_domain": int(STEP5_SEQS_PER_DOMAIN),
    "parity_check": {"base_max_abs_diff": base_parity, "splice_max_abs_diff": splice_parity},
    "base_step5_geometry": base_step5,
    "base_causal": base_causal,
    "splice_causal": splice_causal,
}
json_path = Path(OUT_DIR) / "loompythia_causal_depth_report.json"
json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"[export] Saved full report -> {json_path}")
'''


def build_loompythia_causal_depth_probe_notebook() -> dict:
  cells = [
      _code_cell(CELL_01_CONFIG, "cell-01-loompythia-config"),
      _md_cell(
          "## LoomPythia-2.8B (Full MHA vs. Splice TPA) — Causal Depth & Step-5 Control Probe\n\n"
          "Standalone PyTorch Kaggle GPU notebook serving as the **Full-MHA control experiment** for "
          "`yam_loom_v2_causal_depth_probe_kaggle.ipynb`:\n"
          "1. **Base `Caiyun-AI/LoomPythia-2.8B` (32-layer Full MHA, `d_k = 64, d = 80`):** Measures `32×32` `cos_dx`/`cos_dM`, "
          "`32×64` slot effective rank, exact `100%`-summing `MRead` causal attribution through `_m_shift_and_norm`, "
          "per-layer state rotation, and **split-stream pairwise parallelization (`freeze M`, `freeze x`, `freeze BOTH`) + swaps**.\n"
          "2. **Optional `YichengXia/LoomPythia-2.8B-Splice` (`COMPARE_SPLICE = True`):** Runs the exact same causal "
          "parallelization & swap battery on the Chunk-128 TPA spliced checkpoint over identical single-doc held-out splits "
          "(`climbmix`, `code`, `finemath`, `cosmopedia`), isolating whether the TPA bottleneck changes serial depth.",
          "cell-01b-loompythia-overview",
      ),
      _code_cell(CELL_02_ENV_AND_DATA, "cell-02-env-data"),
      _code_cell(CELL_03_LOOMPYTHIA_ENGINE, "cell-03-loompythia-engine"),
      _code_cell(CELL_04_RUN_PROBES, "cell-04-run-probes"),
      _code_cell(CELL_05_PLOT_AND_EXPORT, "cell-05-plot-export"),
  ]

  return {
      "cells": cells,
      "metadata": {
          "kernelspec": {
              "display_name": "Python 3",
              "language": "python",
              "name": "python3",
          },
          "language_info": {
              "name": "python",
              "version": "3.10",
          },
      },
      "nbformat": 4,
      "nbformat_minor": 5,
  }


def main() -> None:
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  nb = build_loompythia_causal_depth_probe_notebook()
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote LoomPythia Causal Depth Probe notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
