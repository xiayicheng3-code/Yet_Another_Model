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
# Runs on EITHER:
#   - Zero-queue Kaggle CPU (auto-uses `bfloat16`, all CPU threads, Splice `expanded` 4:1 GQA,
#     and `CPU_FAST_AUTO_SCALE` -> ~12-20 min for BOTH models!)
#   - Kaggle T4 / P100 / L4 GPU (~4-6 min full 33-mode sweep!)
# Compares Base Full-MHA `Caiyun-AI/LoomPythia-2.8B` vs. TPA 4:1 GQA `YichengXia/LoomPythia-2.8B-Splice`
# on the exact same 4 held-out domains as Loom-YAM v2 (tokenizer-invariant BPB!).

BASE_MODEL_ID = "Caiyun-AI/LoomPythia-2.8B"
SPLICE_MODEL_ID = "YichengXia/LoomPythia-2.8B-Splice"
RUN_BASE_MHA = True             # Set False to benchmark Splice 4:1 GQA only
COMPARE_SPLICE = True           # Set False to benchmark Base Full-MHA only

# Splice cache mode: "expanded" (4:1 GQA across all 32L) gives maximum CPU throughput!
SPLICE_STORE_MODE = "expanded"  # "expanded" (4.00x GQA, fastest on CPU) | "partial" | "factors"
SPLICE_EXPANDED_LAYERS = 32     # 32 -> pre-expand all 32 layers into 4:1 GQA (zero per-step factor expansion)

# Precision: "auto" -> bfloat16 on CPU & Ampere+/L4/A100 (matching quickstart_cpu_demo!), float16 on T4/P100
MODEL_DTYPE = "auto"

# Single-document held-out evaluation (zero cross-document packing!)
SEQ_LEN = 1024                  # Auto-capped to 512 on CPU when CPU_FAST_AUTO_SCALE=True (still 4x Chunk-128!)
EVAL_SEQS_PER_DOMAIN = 8        # Auto-capped to 2/dom on CPU (8 docs = ~4k valid tok across 4 domains)
STEP5_SEQS_PER_DOMAIN = 2       # Auto-capped to 1/dom on CPU (4 docs = ~2k valid tok for 32x32 & MRead)
EVAL_BATCH_SIZE = 1             # Auto-raised to 2 on CPU (better BLAS GEMM efficiency within 30 GiB CPU RAM!)
MIN_SINGLE_DOC_TOKENS = 512     # Auto-capped to 256 on CPU
CPU_FAST_AUTO_SCALE = True      # Keep True for zero-queue Kaggle CPU (~12-20 min); set False for full GPU budget
EVAL_SHARD_SEED = 999_999       # Matches Loom-YAM v2 held-out shards!
HF_TOKEN = None

# Per-pair & bucket-split causal sweep controls ("auto" -> lean 8-mode suite on CPU, full 33-mode suite on GPU)
RUN_BUCKET_SPLITS = "auto"      # "auto" -> True on GPU (M/x/both/swap per depth bucket), False on CPU (BOTH only)
RUN_PER_PAIR_SWEEP = "auto"     # "auto" -> True on GPU (all 16 pairs), False on CPU
RUN_PER_PAIR_SPLIT = False      # Set True on L4/A100 to also run M-only & x-only for every single pair
RUN_SPLICE_PER_PAIR = "auto"    # "auto" -> matches RUN_PER_PAIR_SWEEP
CPU_SAMPLE_PAIRS = (0, 5, 10, 15)  # Even on CPU, optionally probe 4 anchor pairs (set () to skip for max speed)

DATA_MIX = [
    {"name": "climbmix",   "repo": "karpathy/climbmix-400b-shuffle", "config": None,             "split": "train", "text_field": "text"},
    {"name": "code",       "repo": "codeparrot/codeparrot-clean",     "config": None,             "split": "train", "text_field": "content"},
    {"name": "finemath",   "repo": "HuggingFaceTB/finemath",          "config": "finemath-3plus", "split": "train", "text_field": "text"},
    {"name": "cosmopedia", "repo": "HuggingFaceTB/smollm-corpus",     "config": "cosmopedia-v2",  "split": "train", "text_field": "text"},
]

OUT_DIR = "/kaggle/working/loompythia_causal_depth_probe"
RESUME_EXISTING = True          # Auto-reuse completed model sections from OUT_DIR/loompythia_causal_depth_report.json (or RESUME_JSON_PATH)
RESUME_JSON_PATH = None         # Optional path to a prior partial report JSON (e.g. from a Kaggle dataset / previous run)
AUTO_INSTALL_DEPS = True
SEED = 42

print(
    f"[config] base={BASE_MODEL_ID} (run={RUN_BASE_MHA}) | splice={SPLICE_MODEL_ID} "
    f"(run={COMPARE_SPLICE}, mode={SPLICE_STORE_MODE}/{SPLICE_EXPANDED_LAYERS}L) | "
    f"T={SEQ_LEN}, eval_seqs={EVAL_SEQS_PER_DOMAIN}/dom, cpu_fast={CPU_FAST_AUTO_SCALE}"
)
'''


CELL_02_ENV_AND_DATA = '''\
# =============================================================================
# CELL 2: ENVIRONMENT SETUP (CPU BF16 + GQA READY) & HELD-OUT 4-DOMAIN DATA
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
IS_CPU = DEVICE.type == "cpu"
if IS_CPU:
  _n_threads = max(1, os.cpu_count() or 4)
  torch.set_num_threads(_n_threads)

if MODEL_DTYPE == "auto":
  if not IS_CPU:
    # Require native BF16 hardware (Ampere+ sm_80); `is_bf16_supported()` returns True via emulation on T4 (sm_75)
    # and triggers cuBLAS `gemm input type at::BFloat16 and output type float` errors on T4/P100!
    _cc_major, _cc_minor = torch.cuda.get_device_capability(0)
    DTYPE = torch.bfloat16 if _cc_major >= 8 else torch.float16
  else:
    # Match `quickstart_cpu_demo.ipynb`: bfloat16 halves RAM (5.6 GB vs 11.2 GB) & boosts Xeon matmuls!
    try:
      _a = torch.ones((4, 4), dtype=torch.bfloat16)
      _ = torch.matmul(_a, _a)
      DTYPE = torch.bfloat16
    except Exception:
      DTYPE = torch.float32
else:
  DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[MODEL_DTYPE]

# Resolve effective runtime budget (CPU_FAST_AUTO_SCALE keeps zero-queue Kaggle CPU runs fast!)
EFF_SEQ_LEN = min(SEQ_LEN, 512) if (IS_CPU and CPU_FAST_AUTO_SCALE) else SEQ_LEN
EFF_MIN_DOC_TOK = min(MIN_SINGLE_DOC_TOKENS, 256) if (IS_CPU and CPU_FAST_AUTO_SCALE) else MIN_SINGLE_DOC_TOKENS
EFF_EVAL_SEQS = min(EVAL_SEQS_PER_DOMAIN, 2) if (IS_CPU and CPU_FAST_AUTO_SCALE) else EVAL_SEQS_PER_DOMAIN
EFF_STEP5_SEQS = min(STEP5_SEQS_PER_DOMAIN, 1) if (IS_CPU and CPU_FAST_AUTO_SCALE) else STEP5_SEQS_PER_DOMAIN
EFF_BATCH_SIZE = max(EVAL_BATCH_SIZE, 2) if (IS_CPU and CPU_FAST_AUTO_SCALE) else EVAL_BATCH_SIZE
EFF_BUCKET_SPLITS = (not IS_CPU) if RUN_BUCKET_SPLITS == "auto" else bool(RUN_BUCKET_SPLITS)
EFF_PER_PAIR = (not IS_CPU) if RUN_PER_PAIR_SWEEP == "auto" else bool(RUN_PER_PAIR_SWEEP)
EFF_SPLICE_PER_PAIR = EFF_PER_PAIR if RUN_SPLICE_PER_PAIR == "auto" else bool(RUN_SPLICE_PER_PAIR)
EFF_SAMPLE_PAIRS = tuple(CPU_SAMPLE_PAIRS) if (IS_CPU and not EFF_PER_PAIR) else ()

_dev_desc = f"CPU ({torch.get_num_threads()} threads)" if IS_CPU else torch.cuda.get_device_name(0)
print(
    f"[env] torch={torch.__version__} | device={_dev_desc} | dtype={DTYPE} | "
    f"eff_T={EFF_SEQ_LEN}, eval_seqs={EFF_EVAL_SEQS}/dom, step5_seqs={EFF_STEP5_SEQS}/dom, "
    f"batch={EFF_BATCH_SIZE}, per_pair={EFF_PER_PAIR} (sample_pairs={EFF_SAMPLE_PAIRS})"
)

# Load tokenizer once (both Base LoomPythia-2.8B and Splice share the exact NeoX tokenizer)
_tok_id = SPLICE_MODEL_ID if (COMPARE_SPLICE and not RUN_BASE_MHA) else BASE_MODEL_ID
tokenizer = AutoTokenizer.from_pretrained(_tok_id, trust_remote_code=True, token=HF_TOKEN)
VOCAB_SIZE = len(tokenizer)

# Compute exact per-token UTF-8 byte lengths for tokenizer-invariant Bits-Per-Byte (BPB)
def _build_token_byte_lens(tok) -> np.ndarray:
  vocab_n = max(len(tok), getattr(tok, "vocab_size", 0))
  lens = np.ones((vocab_n,), dtype=np.int32)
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
      lens[tid] = len(tok_str)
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
      if not isinstance(txt, str) or len(txt) < EFF_MIN_DOC_TOK:
        if scanned >= max_scan:
          break
        continue
      ids = tokenizer.encode(txt, add_special_tokens=False)
      if len(ids) < EFF_MIN_DOC_TOK + 1:
        if scanned >= max_scan:
          break
        continue
      use_n = min(len(ids), EFF_SEQ_LEN + 1)
      n_pred = use_n - 1
      x = np.zeros((EFF_SEQ_LEN,), dtype=np.int64)
      y = np.zeros((EFF_SEQ_LEN,), dtype=np.int64)
      vm = np.zeros((EFF_SEQ_LEN,), dtype=bool)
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


eval_splits = collect_single_doc_splits(EFF_EVAL_SEQS)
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
  """Exact `_m_read` returning `(u [B,T,n,d], eff_w [B,T,n,d_k] FP32, dyn_over_stat [B,T])`."""
  r = _rms_norm_unit(getattr(mha, f"W_r2_{arm}")(xr).unflatten(-1, (mha.n, -1)), mha.key_eps)
  g = (mha.key_scale * torch.sigmoid(getattr(mha, f"W_rg_{arm}")(x_ln1)))[..., None]
  g_bar = ((1.1 / mha.static_init) * torch.sigmoid(getattr(mha, f"W_rg_bar_{arm}")(x_ln1)))[..., None]
  q_bar = getattr(mha, f"q_bar_{arm}").to(M_tilde.dtype)
  w_dyn = (g * r).float()
  w_stat = g_bar.float() * q_bar.float()[None, None, :, :]
  w_eff = (w_dyn + w_stat) * scale.float()
  u = torch.einsum("btnk,btkd->btnd", w_eff, M_tilde.float()).to(x_ln1.dtype)
  dyn_over_stat = (w_dyn.norm(dim=-1) / w_stat.norm(dim=-1).clamp_min(1e-12)).mean(dim=-1)  # [B, T]
  return u, w_eff, dyn_over_stat


def _mread_trace_from_state(mha: nn.Module, x_ln1: torch.Tensor, M_in: torch.Tensor, M_prev: torch.Tensor, shift_valid: torch.Tensor) -> dict:
  """Compute exact linear MRead back-projection and dyn/stat port ratio from `(x_ln1, M_in, M_prev)`."""
  M_tilde, z_shift, inv_rms = _m_shift_and_norm_with_factors(mha, x_ln1, M_in, M_prev, shift_valid)
  xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")
  q_tilde, w_q, dr_q = _m_read_with_weights(mha, M_tilde, "q", x_ln1, xr, mha.c_qk)
  k_tilde, w_k, dr_k = _m_read_with_weights(mha, M_tilde, "k", x_ln1, xr, mha.c_qk)
  v, w_v, dr_v = _m_read_with_weights(mha, M_tilde, "v", x_ln1, xr, mha.c_vo)
  o_m, w_o, dr_o = _m_read_with_weights(mha, M_tilde, "o", x_ln1, xr, mha.c_vo)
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
  return {
      "M_tilde": M_tilde, "z_shift": z_shift, "inv_rms": inv_rms,
      "q_tilde": q_tilde, "k_tilde": k_tilde, "v": v, "o_m": o_m,
      "r_bp": r_bp, "r_sq": r_sq,
      "dyn_over_stat": 0.25 * (dr_q + dr_k + dr_v + dr_o),
  }


def _tpa_writer_mread_trace(tpa_writer: nn.Module, x_trunk: torch.Tensor, M_trunk: torch.Tensor) -> dict:
  """Exact linear MRead back-projection for Splice's `LoomTPAGlobalKVWriter`."""
  x_n = _rms_norm_unit(x_trunk, tpa_writer.eps)
  f = M_trunk.float()
  inv_rms = torch.rsqrt(f.pow(2).mean((-2, -1), keepdim=True) + tpa_writer.eps)
  M_n = (f * inv_rms).to(M_trunk.dtype)
  xr = F.gelu(tpa_writer.W_r1(x_n), approximate="tanh")

  def _basis_w(W_r2, W_rg, q_bar, W_rg_bar, rank):
    r = _rms_norm_unit(W_r2(xr).unflatten(-1, (rank, tpa_writer.d_k)), tpa_writer.key_eps)
    g = (tpa_writer.key_scale * torch.sigmoid(W_rg(x_n)))[..., None]
    g_bar = ((1.1 / tpa_writer.static_init) * torch.sigmoid(W_rg_bar(x_n)))[..., None]
    w_eff = (g * r).float() + g_bar.float() * q_bar.float()[None, None, :, :]
    u = torch.einsum("btrk,btkd->btrd", w_eff, M_n.float())
    return u, w_eff

  bk_sem, w_bk = _basis_w(tpa_writer.W_r2_bk, tpa_writer.W_rg_bk, tpa_writer.q_bar_bk, tpa_writer.W_rg_bar_bk, tpa_writer.R_K)
  bv, w_bv = _basis_w(tpa_writer.W_r2_bv, tpa_writer.W_rg_bv, tpa_writer.q_bar_bv, tpa_writer.W_rg_bar_bv, tpa_writer.R_V)
  r_bp = torch.einsum("btrk,btrd->btkd", w_bk, bk_sem) + torch.einsum("btrk,btrd->btkd", w_bv, bv)
  r_sq = bk_sem.pow(2).sum((-2, -1)) + bv.pow(2).sum((-2, -1))
  return {"inv_rms": inv_rms, "r_bp": r_bp, "r_sq": r_sq}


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
  """Run ONE Base Full-MHA LoomPythia layer, returning `(x_out, M_out)` + optional exact trace."""
  mha = layer.loom_mha
  x_ln1 = layer.ln_1(x_in)
  if return_trace:
    mt = _mread_trace_from_state(mha, x_ln1, M_in, M_prev, shift_valid)
    q_tilde, k_tilde, v, o_m = mt["q_tilde"], mt["k_tilde"], mt["v"], mt["o_m"]
  else:
    mt = None
    M_tilde = mha._m_shift_and_norm(x_ln1, M_in, M_prev, shift_valid)
    xr = F.gelu(mha.W_r1(x_ln1), approximate="tanh")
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
  x_out = x_mid + dx_ffn
  dx_total = x_out - x_in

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
    M_out = M_in + dM_total
  else:
    km_a = km_f = None
    dM_attn = torch.zeros_like(M_in)
    dM_ffn = torch.zeros_like(M_in)
    dM_total = torch.zeros_like(M_in)
    M_out = M_in

  if not return_trace:
    return x_out, M_out

  if mha.write_M:
    w_slot_prof = km_a.float().pow(2).sum(dim=2) + km_f.float().pow(2).sum(dim=2)  # [B, T, d_k]
  else:
    w_slot_prof = torch.zeros((x_in.shape[0], x_in.shape[1], M_in.shape[2]), device=x_in.device, dtype=torch.float32)

  return dx_total, dM_total, {
      "x_out": x_out,
      "M_out": M_out,
      "dx_attn": dx_attn,
      "dx_ffn": dx_ffn,
      "dM_attn": dM_attn,
      "dM_ffn": dM_ffn,
      "z_shift": mt["z_shift"],
      "inv_rms": mt["inv_rms"],
      "r_bp": mt["r_bp"],
      "r_sq": mt["r_sq"],
      "dyn_over_stat": mt["dyn_over_stat"],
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
      x, M = _base_layer_delta(layers[l1], x, M, M_prev, shift_valid, rope, allowed_mask, empty_row)
      M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
      x, M = _base_layer_delta(layers[l0], x, M, M_prev, shift_valid, rope, allowed_mask, empty_row)
    else:
      x_pre, M_pre = x, M
      M_prev_0 = torch.cat((M_pre[:, :1], M_pre[:, :-1]), dim=1)
      x_mid, M_mid = _base_layer_delta(layers[l0], x_pre, M_pre, M_prev_0, shift_valid, rope, allowed_mask, empty_row)

      x_in_1 = x_pre if (k in par_pairs_x) else x_mid
      M_in_1 = M_pre if (k in par_pairs_m) else M_mid
      M_prev_1 = torch.cat((M_in_1[:, :1], M_in_1[:, :-1]), dim=1)
      x_out_1, M_out_1 = _base_layer_delta(layers[l1], x_in_1, M_in_1, M_prev_1, shift_valid, rope, allowed_mask, empty_row)
      # Avoid BF16 subtract-then-re-add rounding when a stream is not frozen!
      x = (x_mid + (x_out_1 - x_in_1)) if (k in par_pairs_x) else x_out_1
      M = (M_mid + (M_out_1 - M_in_1)) if (k in par_pairs_m) else M_out_1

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

  cache = model.create_cache(
      store_mode=SPLICE_STORE_MODE,
      expanded_layers=SPLICE_EXPANDED_LAYERS,
      use_triton_decode=False,
  )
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
    # Avoid BF16 subtract-then-re-add roundoff when a stream is not frozen!
    x_next = (x_mid + (x_out_1 - x_in_1)) if (k in par_pairs_x) else x_out_1
    M_next = (M_mid + (M_out_1 - M_in_1)) if (k in par_pairs_m) else M_out_1
    return x_next, M_next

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


def _splice_layer_trace(
    layer: nn.Module,
    x_in: torch.Tensor,
    M_in: torch.Tensor,
    M_prev: torch.Tensor,
    shift_valid: torch.Tensor,
    rope: Tuple[torch.Tensor, torch.Tensor],
    q_positions: torch.Tensor,
    k_loc_prev, v_loc_prev, loc_prev_start: int,
    k_glob, v_glob,
):
  """Run ONE Splice Chunk-128 TPA layer with exact sublayer, write-slot, and MRead trace."""
  mha = layer.loom_mha
  x_ln1 = layer.ln_1(x_in)
  mt = _mread_trace_from_state(mha, x_ln1, M_in, M_prev, shift_valid)

  dx_attn, attn_write, k_curr, v_curr = mha.forward_segment(
      x_ln1, M_in, M_prev, shift_valid, rope, q_positions,
      k_loc_prev, v_loc_prev, loc_prev_start, k_glob, v_glob, global_factors=None,
  )
  x_mid = x_in + dx_attn
  h = layer.ln_2(x_mid)
  dx_ffn = layer.ffn_x(h)
  x_out = x_mid + dx_ffn
  dx_total = x_out - x_in

  if attn_write is not None:
    km_a, content_a = attn_write
    dM_attn = torch.einsum("btnk,btnd->btkd", km_a, content_a)
    mem = (layer.ffn_m(h).float() / layer.ffn_divisor).to(h.dtype).unflatten(-1, (layer.n, -1))
    content_f = torch.sigmoid(layer.ffn_W_wg(h))[..., None] * mem
    km_f = _rms_norm_unit(
        layer.ffn_W_w2(F.gelu(layer.ffn_W_w1(h), approximate="tanh")).unflatten(-1, (layer.n, -1)),
        layer.write_eps,
    )
    dM_ffn = torch.einsum("btnk,btnd->btkd", km_f, content_f)
    dM_total = dM_attn + dM_ffn
    M_out = M_in + dM_total
    w_slot_prof = km_a.float().pow(2).sum(dim=2) + km_f.float().pow(2).sum(dim=2)
  else:
    dM_attn = torch.zeros_like(M_in)
    dM_ffn = torch.zeros_like(M_in)
    dM_total = torch.zeros_like(M_in)
    M_out = M_in
    w_slot_prof = torch.zeros((x_in.shape[0], x_in.shape[1], M_in.shape[2]), device=x_in.device, dtype=torch.float32)

  return dx_total, dM_total, k_curr, v_curr, {
      "x_out": x_out, "M_out": M_out,
      "dx_attn": dx_attn, "dx_ffn": dx_ffn,
      "dM_attn": dM_attn, "dM_ffn": dM_ffn,
      "z_shift": mt["z_shift"], "inv_rms": mt["inv_rms"],
      "r_bp": mt["r_bp"], "r_sq": mt["r_sq"],
      "dyn_over_stat": mt["dyn_over_stat"],
      "w_slot_prof": w_slot_prof,
  }


@torch.inference_mode()
def run_loompythia_step5_geometry(
    model: nn.Module,
    splits: Dict[str, PythiaDomainSplit],
    n_seqs_per_dom: int,
    model_tag: str = "base_mha",
) -> dict:
  """Unified Step-5 Cosine + Dependency Probe for BOTH Base Full-MHA & Splice 4:1 GQA LoomPythia.

  Replicates Loom-YAM v2's Step-5 suite apples-to-apples:
    - 32x32 layer & 64x64 sublayer (Attn/FFN) update cosines (`cos_dx`, `cos_dM`)
    - Exact 100%-summing stream budgets (`x_final_share`, `M_trunk_share`, `M_final_share`)
    - 32x64 `w_slot_profiles` effective rank & `dyn_over_stat` port ratios
    - Exact 100%-closed linear `MRead` dependency matrix (`32x33`) + Splice `TPA_GlobalKV_Writer`
      attribution & selectivity (`TPA_Read% / M_trunk%`)
    - Per-layer state rotation (`cos(in, out)` & degrees) and relative step norms.
  """
  is_splice = _is_splice_model(model)
  m = model.model
  L = len(m.layers)
  d_k = model.config.d_k
  n_trunk = int(getattr(model.config, "n_trunk_layers", L - 4))
  n_src = L + 1  # source 0 = Init(x0/M0), sources 1..L = L00..L31

  cos_dx_sum = np.zeros((L, L), dtype=np.float64)
  cos_dM_sum = np.zeros((L, L), dtype=np.float64)
  cos_dx_sub_sum = np.zeros((2 * L, 2 * L), dtype=np.float64)
  cos_dM_sub_sum = np.zeros((2 * L, 2 * L), dtype=np.float64)
  rot_x_sum = np.zeros((L,), dtype=np.float64)
  rot_m_sum = np.zeros((L,), dtype=np.float64)
  rel_dx_sum = np.zeros((L,), dtype=np.float64)
  rel_dM_sum = np.zeros((L,), dtype=np.float64)
  dyn_stat_sum = np.zeros((L,), dtype=np.float64)
  w_slot_sum = np.zeros((L, d_k), dtype=np.float64)
  mread_attr_sum = np.zeros((L, n_src), dtype=np.float64)
  tpa_attr_sum = np.zeros((n_trunk + 1,), dtype=np.float64) if is_splice else None
  x_fin_share_sum = np.zeros((n_src,), dtype=np.float64)
  M_trk_share_sum = np.zeros((n_src,), dtype=np.float64)
  M_fin_share_sum = np.zeros((n_src,), dtype=np.float64)
  total_tok = 0.0
  max_attr_closure_err = 0.0
  max_tpa_closure_err = 0.0

  def _accum_segment_stats(
      vm_seg_t: torch.Tensor,
      x_init_s: torch.Tensor, M_init_s: torch.Tensor,
      x_fin_s: torch.Tensor, M_trk_s: torch.Tensor, M_fin_s: torch.Tensor,
      dx_layers: List[torch.Tensor], dM_layers: List[torch.Tensor],
      dx_subs: List[torch.Tensor], dM_subs: List[torch.Tensor],
  ) -> None:
    nonlocal total_tok
    v_idx = torch.nonzero(vm_seg_t, as_tuple=False).squeeze(-1)
    n_v = int(v_idx.numel())
    if n_v <= 0:
      return
    m_flat_dim = int(M_fin_s.shape[-2] * M_fin_s.shape[-1])
    stat_chunk = 128
    for c0 in range(0, n_v, stat_chunk):
      idx_c = v_idx[c0 : c0 + stat_chunk]
      idx_cpu = idx_c.cpu() if idx_c.device.type != "cpu" else idx_c
      nc = int(idx_c.numel())

      def _pick(t: torch.Tensor) -> torch.Tensor:
        i_sel = idx_cpu if t.device.type == "cpu" else idx_c
        return t[0, i_sel].to(device=DEVICE, dtype=torch.float32)

      xf = _pick(x_fin_s)
      Mt = _pick(M_trk_s).reshape(nc, m_flat_dim)
      Mf = _pick(M_fin_s).reshape(nc, m_flat_dim)
      xf_sq = xf.pow(2).sum(dim=-1).clamp_min(1e-12)
      Mt_sq = Mt.pow(2).sum(dim=-1).clamp_min(1e-12)
      Mf_sq = Mf.pow(2).sum(dim=-1).clamp_min(1e-12)

      x0_c = _pick(x_init_s)
      M0_c = _pick(M_init_s).reshape(nc, m_flat_dim)
      x_fin_share_sum[0] += float(((x0_c * xf).sum(dim=-1) / xf_sq).sum().item())
      M_fin_share_sum[0] += float(((M0_c * Mf).sum(dim=-1) / Mf_sq).sum().item())
      M_trk_share_sum[0] += float(((M0_c * Mt).sum(dim=-1) / Mt_sq).sum().item())
      del x0_c, M0_c

      for li in range(L):
        dxl = _pick(dx_layers[li])
        dMl = _pick(dM_layers[li]).reshape(nc, m_flat_dim)
        x_fin_share_sum[1 + li] += float(((dxl * xf).sum(dim=-1) / xf_sq).sum().item())
        M_fin_share_sum[1 + li] += float(((dMl * Mf).sum(dim=-1) / Mf_sq).sum().item())
        if 1 + li <= n_trunk:
          M_trk_share_sum[1 + li] += float(((dMl * Mt).sum(dim=-1) / Mt_sq).sum().item())
      del xf, Mt, Mf, xf_sq, Mt_sq, Mf_sq

      # Exact identity: einsum("ind,jnd->ij", U, U) == U.reshape(N, -1) @ U.reshape(N, -1).T (zero 3D copy!)
      Ux = torch.stack([F.normalize(_pick(dx_layers[li]), dim=-1) for li in range(L)], dim=0).reshape(L, -1)
      cos_dx_sum[:] += (Ux @ Ux.T).double().cpu().numpy()
      del Ux

      Um = torch.stack([
          F.normalize(_pick(dM_layers[li]).reshape(nc, m_flat_dim), dim=-1)
          if m.layers[li].loom_mha.write_M else torch.zeros((nc, m_flat_dim), device=DEVICE, dtype=torch.float32)
          for li in range(L)
      ], dim=0).reshape(L, -1)
      cos_dM_sum[:] += (Um @ Um.T).double().cpu().numpy()
      del Um

      Ux_s = torch.stack([F.normalize(_pick(dx_subs[si]), dim=-1) for si in range(2 * L)], dim=0).reshape(2 * L, -1)
      cos_dx_sub_sum[:] += (Ux_s @ Ux_s.T).double().cpu().numpy()
      del Ux_s

      Um_s = torch.stack([
          F.normalize(_pick(dM_subs[si]).reshape(nc, m_flat_dim), dim=-1)
          if m.layers[si // 2].loom_mha.write_M else torch.zeros((nc, m_flat_dim), device=DEVICE, dtype=torch.float32)
          for si in range(2 * L)
      ], dim=0).reshape(2 * L, -1)
      cos_dM_sub_sum[:] += (Um_s @ Um_s.T).double().cpu().numpy()
      del Um_s

      total_tok += float(nc)

  for dname, sp in splits.items():
    n_use = min(n_seqs_per_dom, sp.input_ids.shape[0])
    for s_idx in range(n_use):
      vm = sp.valid_mask[s_idx]
      active_cols = np.where(vm)[0]
      if active_cols.size == 0:
        continue
      t_use = int(active_cols[-1]) + 1
      ids_t = torch.from_numpy(sp.input_ids[s_idx : s_idx + 1, :t_use]).to(DEVICE)
      vm_full_t = torch.from_numpy(vm[:t_use]).to(DEVICE)
      B, T = ids_t.shape

      if not is_splice:
        x = m.embed_tokens(ids_t)
        pos = torch.arange(T, device=DEVICE)[None]
        allowed = (torch.arange(T, device=DEVICE)[None, :] < torch.arange(T, device=DEVICE)[:, None])[None]
        empty_row = ~allowed.any(-1)
        allowed_mask = (allowed | empty_row[..., None])[:, None]
        shift_valid = torch.ones((B, T), dtype=torch.bool, device=DEVICE)
        shift_valid[:, 0] = False
        rope = m.layers[0].loom_mha.rotary.table(pos, x.dtype)
        M = m.embed_write(x)
        x_init, M_init = x.detach().cpu(), M.detach().cpu()
        dM_sources = [M.detach()]
        dx_layers, dx_subs, dM_subs = [], [], []
        M_trunk = M

        for l_i, layer in enumerate(m.layers):
          M_prev = torch.cat((M[:, :1], M[:, :-1]), dim=1)
          dx_l, dM_l, tr = _base_layer_delta(
              layer, x, M, M_prev, shift_valid, rope, allowed_mask, empty_row, return_trace=True
          )
          z_s, inv_r, r_bp, r_sq = tr["z_shift"], tr["inv_rms"], tr["r_bp"], tr["r_sq"].clamp_min(1e-12)
          row_sum = torch.zeros((T,), device=DEVICE, dtype=torch.float64)
          for src_j, dM_src in enumerate(dM_sources):
            dM_src_prev = torch.cat((dM_src[:, :1], dM_src[:, :-1]), dim=1)
            dM_s_mix = torch.where(shift_valid[..., None, None], (1.0 - z_s) * dM_src + z_s * dM_src_prev, dM_src)
            frac_1d = ((dM_s_mix.float() * inv_r * r_bp).sum(dim=(-2, -1)) / r_sq)[0].double()
            mread_attr_sum[l_i, src_j] += float(frac_1d[vm_full_t].sum().item())
            row_sum += frac_1d
          max_attr_closure_err = max(max_attr_closure_err, float((row_sum[vm_full_t] - 1.0).abs().max().item()))
          w_slot_sum[l_i] += tr["w_slot_prof"][0][vm_full_t].sum(dim=0).double().cpu().numpy()
          dyn_stat_sum[l_i] += float(tr["dyn_over_stat"][0][vm_full_t].double().sum().item())

          x_next, M_next = tr["x_out"], tr["M_out"]
          xv0, xv1 = x[0][vm_full_t].float(), x_next[0][vm_full_t].float()
          mv0, mv1 = M[0][vm_full_t].float().flatten(1), M_next[0][vm_full_t].float().flatten(1)
          dxv, dMv = dx_l[0][vm_full_t].float(), dM_l[0][vm_full_t].float().flatten(1)
          rot_x_sum[l_i] += float(F.cosine_similarity(xv0, xv1, dim=-1).sum().item())
          rot_m_sum[l_i] += float(F.cosine_similarity(mv0, mv1, dim=-1).sum().item())
          rel_dx_sum[l_i] += float((dxv.norm(dim=-1) / xv0.norm(dim=-1).clamp_min(1e-12)).sum().item())
          rel_dM_sum[l_i] += float((dMv.norm(dim=-1) / mv0.norm(dim=-1).clamp_min(1e-12)).sum().item())

          # Offload sublayer traces to CPU so Base Step-5 uses <0.6 GiB above weights on 15GB T4!
          dx_layers.append(dx_l.detach().cpu())
          dx_subs.extend([tr["dx_attn"].detach().cpu(), tr["dx_ffn"].detach().cpu()])
          dM_subs.extend([tr["dM_attn"].detach().cpu(), tr["dM_ffn"].detach().cpu()])
          dM_sources.append(dM_l.detach())
          x, M = x_next, M_next
          if l_i == n_trunk - 1:
            M_trunk = M.detach().cpu()

        _accum_segment_stats(vm_full_t, x_init, M_init, x, M_trunk, M, dx_layers, dM_sources[1:], dx_subs, dM_subs)
        del dM_sources, dx_layers, dx_subs, dM_subs, x, M, x_init, M_init, M_trunk
        if DEVICE.type == "cuda":
          torch.cuda.empty_cache()
      else:
        # Splice Chunk-128 TPA step-5 trace (exact match with streaming cache + cross-chunk M_prev!)
        x_full = m.embed_tokens(ids_t)
        W = model.config.chunk_size
        rotary = m.layers[0].loom_mha.rotary
        cache = model.create_cache(store_mode=SPLICE_STORE_MODE, expanded_layers=SPLICE_EXPANDED_LAYERS, use_triton_decode=False)
        # Keep previous chunk's last-token `dM_s[:, -1]` per source for exact cross-chunk `_m_shift_and_norm` attribution!
        prev_src_last: List[Optional[torch.Tensor]] = [None] * n_src

        offset = 0
        while offset < T:
          seg_len = min(W, T - offset)
          t0, t1 = offset, offset + seg_len
          vm_c = vm_full_t[t0:t1]
          n_vc = int(vm_c.sum().item())
          x = x_full[:, t0:t1]
          M = m.embed_write(x)
          x_init, M_init = x, M
          q_positions = torch.arange(t0, t1, device=DEVICE)
          rope = rotary.table(q_positions[None].expand(B, seg_len), x.dtype)
          shift_valid = torch.ones((B, seg_len), dtype=torch.bool, device=DEVICE)
          if t0 == 0:
            shift_valid[:, 0] = False
          max_glob_len = max(0, t1 - W)

          dM_sources = [M.detach()]
          dx_layers, dM_layers, dx_subs, dM_subs = [], [], [], []
          M_trunk = M

          def _step_splice_layer(l_i: int, x_cur, M_cur):
            nonlocal max_attr_closure_err
            pm = cache.loom_m[l_i]
            first = pm[:, None] if pm is not None else M_cur[:, :1]
            M_prev = torch.cat((first, M_cur[:, :-1]), dim=1)
            cache.loom_m[l_i] = M_cur[:, -1].detach()
            kg_l, vg_l, _ = cache.get_global_for_layer(l_i, max_glob_len, allow_factors_tuple=False)
            dx_l, dM_l, k_c, v_c, tr = _splice_layer_trace(
                m.layers[l_i], x_cur, M_cur, M_prev, shift_valid, rope, q_positions,
                cache.local_k[l_i], cache.local_v[l_i], cache.local_pos_start[l_i], kg_l, vg_l,
            )
            cache.update_local(l_i, k_c, v_c, t0)
            if n_vc > 0:
              z_s, inv_r, r_bp, r_sq = tr["z_shift"], tr["inv_rms"], tr["r_bp"], tr["r_sq"].clamp_min(1e-12)
              row_sum = torch.zeros((seg_len,), device=DEVICE, dtype=torch.float64)
              for src_j, dM_src in enumerate(dM_sources):
                ps = prev_src_last[src_j]
                f_src = ps[:, None] if ps is not None else dM_src[:, :1]
                dM_src_prev = torch.cat((f_src, dM_src[:, :-1]), dim=1)
                dM_s_mix = torch.where(shift_valid[..., None, None], (1.0 - z_s) * dM_src + z_s * dM_src_prev, dM_src)
                frac_1d = ((dM_s_mix.float() * inv_r * r_bp).sum(dim=(-2, -1)) / r_sq)[0].double()
                mread_attr_sum[l_i, src_j] += float(frac_1d[vm_c].sum().item())
                row_sum += frac_1d
              max_attr_closure_err = max(max_attr_closure_err, float((row_sum[vm_c] - 1.0).abs().max().item()))
              w_slot_sum[l_i] += tr["w_slot_prof"][0][vm_c].sum(dim=0).double().cpu().numpy()
              dyn_stat_sum[l_i] += float(tr["dyn_over_stat"][0][vm_c].double().sum().item())
              x_n, M_n = tr["x_out"], tr["M_out"]
              xv0, xv1 = x_cur[0][vm_c].float(), x_n[0][vm_c].float()
              mv0, mv1 = M_cur[0][vm_c].float().flatten(1), M_n[0][vm_c].float().flatten(1)
              dxv, dMv = dx_l[0][vm_c].float(), dM_l[0][vm_c].float().flatten(1)
              rot_x_sum[l_i] += float(F.cosine_similarity(xv0, xv1, dim=-1).sum().item())
              rot_m_sum[l_i] += float(F.cosine_similarity(mv0, mv1, dim=-1).sum().item())
              rel_dx_sum[l_i] += float((dxv.norm(dim=-1) / xv0.norm(dim=-1).clamp_min(1e-12)).sum().item())
              rel_dM_sum[l_i] += float((dMv.norm(dim=-1) / mv0.norm(dim=-1).clamp_min(1e-12)).sum().item())
            dx_layers.append(dx_l); dM_layers.append(dM_l)
            dx_subs.extend([tr["dx_attn"], tr["dx_ffn"]])
            dM_subs.extend([tr["dM_attn"], tr["dM_ffn"]])
            dM_sources.append(dM_l.detach())
            return tr["x_out"], tr["M_out"]

          for l_i in range(n_trunk):
            x, M = _step_splice_layer(l_i, x, M)
          M_trunk = M

          # Exact TPA_GlobalKV_Writer MRead attribution!
          if n_vc > 0 and tpa_attr_sum is not None:
            tt = _tpa_writer_mread_trace(m.tpa_writer, x, M)
            tpa_sum = torch.zeros((seg_len,), device=DEVICE, dtype=torch.float64)
            t_inv, t_rbp, t_rsq = tt["inv_rms"], tt["r_bp"], tt["r_sq"].clamp_min(1e-12)
            for src_j in range(n_trunk + 1):
              frac_t = ((dM_sources[src_j].float() * t_inv * t_rbp).sum(dim=(-2, -1)) / t_rsq)[0].double()
              tpa_attr_sum[src_j] += float(frac_t[vm_c].sum().item())
              tpa_sum += frac_t
            max_tpa_closure_err = max(max_tpa_closure_err, float((tpa_sum[vm_c] - 1.0).abs().max().item()))

          a_k, b_k, a_v, b_v = m.tpa_writer.forward_factors(x, M, rope)
          cache.append_global_factors(a_k, b_k, a_v, b_v)

          for l_i in range(n_trunk, L):
            x, M = _step_splice_layer(l_i, x, M)

          for src_j in range(n_src):
            prev_src_last[src_j] = dM_sources[src_j][:, -1].detach()

          _accum_segment_stats(vm_c, x_init, M_init, x, M_trunk, M, dx_layers, dM_layers, dx_subs, dM_subs)
          cache.seq_len = t1
          cache.last_pos = torch.full((B,), t1 - 1, dtype=torch.long, device=DEVICE)
          offset += seg_len

  inv_t = 1.0 / max(total_tok, 1.0)
  cos_dx = cos_dx_sum * inv_t
  cos_dM = cos_dM_sum * inv_t
  cos_dx_sub = cos_dx_sub_sum * inv_t
  cos_dM_sub = cos_dM_sub_sum * inv_t
  w_slot = w_slot_sum * inv_t
  mread_attr = mread_attr_sum * inv_t
  rot_x = rot_x_sum * inv_t
  rot_m = rot_m_sum * inv_t
  rel_dx = rel_dx_sum * inv_t
  rel_dM = rel_dM_sum * inv_t
  dyn_stat = dyn_stat_sum * inv_t
  x_fin_share = x_fin_share_sum * inv_t
  M_trk_share = M_trk_share_sum * inv_t
  M_fin_share = M_fin_share_sum * inv_t
  tpa_attr = (tpa_attr_sum * inv_t) if tpa_attr_sum is not None else None

  write_mask = [bool(layer.loom_mha.write_M) for layer in m.layers]
  w_active = w_slot[write_mask]
  w_norm = w_active / (np.linalg.norm(w_active, axis=1, keepdims=True) + 1e-12)
  sv = np.linalg.svd(w_norm, compute_uv=False)
  p_sv = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
  slot_erank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
  iu_w = np.triu_indices(w_norm.shape[0], k=1)
  slot_cos_mat = w_norm @ w_norm.T

  # Spectral effective ranks of 32x32 cos_dx and cos_dM (active write layers)
  ev_x = np.clip(np.linalg.eigvalsh(cos_dx)[::-1], 0.0, None)
  ev_x /= max(ev_x.sum(), 1e-12)
  dx_erank = float(np.exp(-np.sum(ev_x * np.log(ev_x + 1e-12))))
  w_idx = [i for i, f in enumerate(write_mask) if f]
  ev_m = np.clip(np.linalg.eigvalsh(cos_dM[np.ix_(w_idx, w_idx)])[::-1], 0.0, None)
  ev_m /= max(ev_m.sum(), 1e-12)
  dM_erank = float(np.exp(-np.sum(ev_m * np.log(ev_m + 1e-12))))

  adj_dx = float(np.mean([cos_dx[i, i + 1] for i in range(L - 1)]))
  adj_dM = float(np.mean([cos_dM[i, i + 1] for i in range(L - 1) if write_mask[i] and write_mask[i + 1]]))
  prev1_mread = float(np.mean([mread_attr[i, i] for i in range(1, L)]))  # source i is layer (i-1)

  print(
      f"[step5-{model_tag}] valid_tok={int(total_tok)} | MRead closure err={max_attr_closure_err:.2e}"
      + (f" (TPA err={max_tpa_closure_err:.2e})" if is_splice else "")
      + f" | adj cos_dx={adj_dx:+.4f}, adj cos_dM={adj_dM:+.4f} | mean(L_i<-L_{{i-1}})={100*prev1_mread:.1f}% | "
      f"slot_erank={slot_erank:.2f}/{len(w_idx)} (slot_cos={slot_cos_mat[iu_w].mean():.3f}) | "
      f"erank(dx)={dx_erank:.1f}/{L}, erank(dM)={dM_erank:.1f}/{len(w_idx)}",
      flush=True,
  )
  assert max_attr_closure_err < 2e-2, f"MRead attribution closure failed: {max_attr_closure_err}"
  if is_splice:
    assert max_tpa_closure_err < 2e-2, f"TPA MRead closure failed: {max_tpa_closure_err}"

  return {
      "model_tag": model_tag,
      "valid_tokens": int(total_tok),
      "max_attr_closure_err": max_attr_closure_err,
      "max_tpa_closure_err": max_tpa_closure_err if is_splice else None,
      "write_M_mask": write_mask,
      "adj_cos_dx_mean": adj_dx,
      "adj_cos_dM_mean": adj_dM,
      "mean_prev1_mread": prev1_mread,
      "dx_spectral_erank": dx_erank,
      "dM_spectral_erank": dM_erank,
      "cos_dx_32x32": cos_dx.tolist(),
      "cos_dM_32x32": cos_dM.tolist(),
      "cos_dx_sub_64x64": cos_dx_sub.tolist(),
      "cos_dM_sub_64x64": cos_dM_sub.tolist(),
      "x_final_share": x_fin_share.tolist(),
      "M_trunk_share": M_trk_share.tolist(),
      "M_final_share": M_fin_share.tolist(),
      "rel_dx_norm": rel_dx.tolist(),
      "rel_dM_norm": rel_dM.tolist(),
      "dyn_over_stat": dyn_stat.tolist(),
      "rot_cos_x": rot_x.tolist(),
      "rot_cos_m": rot_m.tolist(),
      "rot_deg_x": np.degrees(np.arccos(np.clip(rot_x, -1.0, 1.0))).tolist(),
      "rot_deg_m": np.degrees(np.arccos(np.clip(rot_m, -1.0, 1.0))).tolist(),
      "w_slot_profiles": w_slot.tolist(),
      "slot_erank": slot_erank,
      "slot_cos_mean": float(slot_cos_mat[iu_w].mean()),
      "mread_attr_32x33": mread_attr.tolist(),
      "tpa_mread_attr": tpa_attr.tolist() if tpa_attr is not None else None,
  }


def run_base_step5_geometry(model: nn.Module, splits: Dict[str, PythiaDomainSplit], n_seqs_per_dom: int) -> dict:
  return run_loompythia_step5_geometry(model, splits, n_seqs_per_dom, model_tag="base_mha")


def build_causal_suite(
    n_layers: int,
    run_bucket_splits: bool,
    run_per_pair: bool,
    run_per_pair_split: bool,
    sample_pairs: Tuple[int, ...] = (),
) -> List[Tuple[str, str, dict]]:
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
  ]
  # Depth-bucketed controls (full split on GPU; BOTH-only on CPU for 3x faster zero-queue runs!)
  for b_key, b_lbl, b_set in (
      ("early", "Early L00-L09", early_p),
      ("mid",   "Middle L10-L21", mid_p),
      ("late",  "Late L22-L31", late_p),
  ):
    if run_bucket_splits:
      specs.append((f"{b_key}_par_M", f"{b_lbl}: freeze M only", {"x": set(), "m": b_set, "swap": set()}))
      specs.append((f"{b_key}_par_x", f"{b_lbl}: freeze x only", {"x": b_set, "m": set(), "swap": set()}))
    specs.append((f"{b_key}_par_both", f"{b_lbl}: freeze BOTH", {"x": b_set, "m": b_set, "swap": set()}))
    if run_bucket_splits:
      specs.append((f"{b_key}_swap", f"{b_lbl}: swap pairs", {"x": set(), "m": set(), "swap": b_set}))

  pair_list = list(range(n_pairs)) if run_per_pair else [k for k in sample_pairs if 0 <= k < n_pairs]
  for k in pair_list:
    specs.append((f"pair{k:02d}_par_both", f"Pair L{2*k:02d}||L{2*k+1:02d} (BOTH)", {"x": {k}, "m": {k}, "swap": set()}))
    if run_per_pair and run_per_pair_split:
      specs.append((f"pair{k:02d}_par_M", f"Pair L{2*k:02d}||L{2*k+1:02d} (M only)", {"x": set(), "m": {k}, "swap": set()}))
      specs.append((f"pair{k:02d}_par_x", f"Pair L{2*k:02d}||L{2*k+1:02d} (x only)", {"x": {k}, "m": set(), "swap": set()}))
  return specs


@torch.inference_mode()
def evaluate_loompythia_suite(model: nn.Module, model_tag: str, specs: List[Tuple[str, str, dict]]) -> Tuple[dict, float]:
  is_splice = _is_splice_model(model)
  fwd_fn = forward_splice_loompythia_intervention if is_splice else forward_base_loompythia_intervention

  # Exact parity self-check against HuggingFace model(input_ids).logits
  sp0 = next(iter(eval_splits.values()))
  chk_len = min(192 if IS_CPU else 256, EFF_SEQ_LEN)
  chk_ids = torch.from_numpy(sp0.input_ids[:1, :chk_len]).to(DEVICE)
  if is_splice:
    ref_cache = model.create_cache(
        store_mode=SPLICE_STORE_MODE,
        expanded_layers=SPLICE_EXPANDED_LAYERS,
        use_triton_decode=False,
    )
    ref_logits = model(chk_ids, use_cache=True, cache=ref_cache).logits.float()
  else:
    ref_logits = model(chk_ids, use_cache=False).logits.float()
  our_logits = fwd_fn(model, chk_ids, return_logits=True).float()
  chk_y = torch.from_numpy(sp0.targets[:1, :chk_len]).to(DEVICE)
  ref_nll = F.cross_entropy(ref_logits.reshape(-1, ref_logits.shape[-1]), chk_y.reshape(-1), reduction="none")
  our_nll = F.cross_entropy(our_logits.reshape(-1, our_logits.shape[-1]), chk_y.reshape(-1), reduction="none")
  parity_diff = float((ref_logits - our_logits).abs().max().item())
  mean_diff = float((ref_logits - our_logits).abs().mean().item())
  nll_diff = float((ref_nll - our_nll).abs().max().item())
  tol = 1.5e-1 if DTYPE in (torch.bfloat16, torch.float16) else 1e-3
  print(
      f"[{model_tag} self-check] T={chk_len} | max|dLogit|={parity_diff:.3e} (mean={mean_diff:.3e}), "
      f"max|dNLL|={nll_diff:.3e} (tol={tol:.1e})",
      flush=True,
  )
  assert parity_diff <= tol, f"Parity check failed for {model_tag}: max|dLogit|={parity_diff}, max|dNLL|={nll_diff}"

  results: Dict[str, dict] = {}
  t_all = time.perf_counter()
  for idx, (m_name, m_desc, cfg_m) in enumerate(specs, start=1):
    t0 = time.perf_counter()
    dom_res = {}
    for dname, sp in eval_splits.items():
      n_seq, t_len = sp.input_ids.shape
      # Length-sort sequences so trailing all-pad tokens can be trimmed cleanly per batch!
      order = np.argsort(sp.valid_mask.sum(axis=1))
      nll_all = np.zeros((n_seq, t_len), dtype=np.float32)
      for s0 in range(0, n_seq, EFF_BATCH_SIZE):
        b_idx = order[s0 : min(s0 + EFF_BATCH_SIZE, n_seq)]
        vm_b = sp.valid_mask[b_idx]
        active_cols = np.where(vm_b.any(axis=0))[0]
        if active_cols.size == 0:
          continue
        t_use = int(active_cols[-1]) + 1
        ids_b = torch.from_numpy(sp.input_ids[b_idx, :t_use]).to(DEVICE)
        y_b = torch.from_numpy(sp.targets[b_idx, :t_use]).to(DEVICE)
        nll_b = fwd_fn(
            model, ids_b, targets=y_b,
            par_pairs_x=cfg_m["x"], par_pairs_m=cfg_m["m"], swap_pairs=cfg_m["swap"],
        )
        nll_all[b_idx, :t_use] = nll_b.float().cpu().numpy()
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
# CELL 4: RUN SPLICE (4:1 GQA) & BASE (FULL MHA) STEP-5 + CAUSAL PROBES
# =============================================================================
json_path = Path(OUT_DIR) / "loompythia_causal_depth_report.json"

base_step5 = None
base_causal = None
base_parity = None
splice_step5 = None
splice_causal = None
splice_parity = None

if RESUME_EXISTING:
  resume_src = Path(RESUME_JSON_PATH) if RESUME_JSON_PATH else json_path
  if resume_src.exists():
    try:
      prev = json.loads(resume_src.read_text(encoding="utf-8"))
      same_cfg = (
          prev.get("seq_len") == int(EFF_SEQ_LEN)
          and prev.get("eval_seqs_per_domain") == int(EFF_EVAL_SEQS)
          and prev.get("step5_seqs_per_domain") == int(EFF_STEP5_SEQS)
      )
      if same_cfg:
        if COMPARE_SPLICE and prev.get("splice_model_id") == SPLICE_MODEL_ID and prev.get("splice_causal") and prev.get("splice_step5_geometry"):
          splice_step5 = prev["splice_step5_geometry"]
          splice_causal = prev["splice_causal"]
          splice_parity = (prev.get("parity_check") or {}).get("splice_max_abs_diff")
          print(f"[resume] Reusing completed Splice 4:1 GQA results ({len(splice_causal)} modes) from {resume_src}", flush=True)
        if RUN_BASE_MHA and prev.get("base_model_id") == BASE_MODEL_ID and prev.get("base_causal") and prev.get("base_step5_geometry"):
          base_step5 = prev["base_step5_geometry"]
          base_causal = prev["base_causal"]
          base_parity = (prev.get("parity_check") or {}).get("base_max_abs_diff")
          print(f"[resume] Reusing completed Base Full-MHA results ({len(base_causal)} modes) from {resume_src}", flush=True)
      else:
        print(f"[resume] Ignoring {resume_src} (eval config mismatch: prev T={prev.get('seq_len')}, seqs={prev.get('eval_seqs_per_domain')})", flush=True)
    except Exception as _e:
      print(f"[resume] Could not read {resume_src}: {_e}", flush=True)


def _save_report_snapshot(tag: str) -> None:
  snap = {
      "base_model_id": BASE_MODEL_ID if RUN_BASE_MHA else None,
      "splice_model_id": SPLICE_MODEL_ID if COMPARE_SPLICE else None,
      "splice_store_mode": SPLICE_STORE_MODE if COMPARE_SPLICE else None,
      "splice_expanded_layers": int(SPLICE_EXPANDED_LAYERS) if COMPARE_SPLICE else None,
      "device": str(DEVICE),
      "dtype": str(DTYPE),
      "seq_len": int(EFF_SEQ_LEN),
      "eval_seqs_per_domain": int(EFF_EVAL_SEQS),
      "step5_seqs_per_domain": int(EFF_STEP5_SEQS),
      "parity_check": {"base_max_abs_diff": base_parity, "splice_max_abs_diff": splice_parity},
      "base_step5_geometry": base_step5,
      "splice_step5_geometry": splice_step5,
      "base_causal": base_causal,
      "splice_causal": splice_causal,
  }
  json_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
  print(f"[checkpoint] Saved incremental report ({tag}) -> {json_path}", flush=True)


# Run Splice 4:1 GQA first on CPU (fastest throughput!) so results are secured immediately
if COMPARE_SPLICE and (splice_causal is None or splice_step5 is None):
  print(f"\\n[load] Loading Splice TPA LoomPythia ({SPLICE_STORE_MODE}/{SPLICE_EXPANDED_LAYERS}L 4:1 GQA): {SPLICE_MODEL_ID} ({DTYPE})...", flush=True)
  t_l1 = time.perf_counter()
  splice_model = AutoModelForCausalLM.from_pretrained(
      SPLICE_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE, token=HF_TOKEN
  ).to(device=DEVICE, dtype=DTYPE).eval()
  n_layers_splice = len(splice_model.model.layers)
  print(
      f"[load] Loaded Splice ({n_layers_splice}L, chunk={splice_model.config.chunk_size}, "
      f"trunk={splice_model.config.n_trunk_layers}, mode={SPLICE_STORE_MODE}) in {time.perf_counter()-t_l1:.1f}s",
      flush=True,
  )
  splice_step5 = run_loompythia_step5_geometry(splice_model, eval_splits, EFF_STEP5_SEQS, model_tag="splice_gqa")
  splice_specs = build_causal_suite(
      n_layers_splice,
      run_bucket_splits=EFF_BUCKET_SPLITS,
      run_per_pair=EFF_SPLICE_PER_PAIR,
      run_per_pair_split=False,
      sample_pairs=EFF_SAMPLE_PAIRS,
  )
  splice_causal, splice_parity = evaluate_loompythia_suite(splice_model, "splice_gqa", splice_specs)
  del splice_model
  gc.collect()
  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
  _save_report_snapshot("after_splice_gqa")

if RUN_BASE_MHA and (base_causal is None or base_step5 is None):
  print(f"\\n[load] Loading Base Full-MHA LoomPythia: {BASE_MODEL_ID} ({DTYPE})...", flush=True)
  t_l0 = time.perf_counter()
  base_model = AutoModelForCausalLM.from_pretrained(
      BASE_MODEL_ID, trust_remote_code=True, torch_dtype=DTYPE, token=HF_TOKEN
  ).to(device=DEVICE, dtype=DTYPE).eval()
  n_layers_base = len(base_model.model.layers)
  _dh_b = base_model.config.head_dim if hasattr(base_model.config, "head_dim") else base_model.model.layers[0].loom_mha.d
  print(f"[load] Loaded Base ({n_layers_base}L, d_k={base_model.config.d_k}, d={_dh_b}) in {time.perf_counter()-t_l0:.1f}s", flush=True)

  base_step5 = run_loompythia_step5_geometry(base_model, eval_splits, EFF_STEP5_SEQS, model_tag="base_mha")
  base_specs = build_causal_suite(
      n_layers_base,
      run_bucket_splits=EFF_BUCKET_SPLITS,
      run_per_pair=EFF_PER_PAIR,
      run_per_pair_split=RUN_PER_PAIR_SPLIT,
      sample_pairs=EFF_SAMPLE_PAIRS,
  )
  base_causal, base_parity = evaluate_loompythia_suite(base_model, "base_mha", base_specs)
  del base_model
  gc.collect()
  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
  _save_report_snapshot("after_base_mha")
'''


CELL_05_PLOT_AND_EXPORT = '''\
# =============================================================================
# CELL 5: STEP-5 COSINE/DEPENDENCY + CAUSAL DEPTH TABLES, DASHBOARD & EXPORT
# =============================================================================

base_bpb = base_causal["baseline"]["macro"]["bpb_all"] if base_causal is not None else None
splice_bpb = splice_causal["baseline"]["macro"]["bpb_all"] if splice_causal is not None else None
primary_causal = base_causal if base_causal is not None else splice_causal
primary_step5 = base_step5 if base_step5 is not None else splice_step5
assert primary_causal is not None, "At least one of RUN_BASE_MHA or COMPARE_SPLICE must be True!"

print("\\n=== TABLE 0: STEP-5 COSINE & MREAD DEPENDENCY SUMMARY (BASE vs SPLICE) ===")
for tag, s5 in (("Base Full-MHA", base_step5), ("Splice 4:1 GQA", splice_step5)):
  if s5 is None:
    continue
  cdx = np.array(s5["cos_dx_32x32"])
  cdm = np.array(s5["cos_dM_32x32"])
  L_s = cdx.shape[0]
  wm = s5["write_M_mask"]
  lag_str = " | ".join(
      f"lag{lg}: dx={np.mean([cdx[i,i+lg] for i in range(L_s-lg)]):+.3f}, "
      f"dM={np.mean([cdm[i,i+lg] for i in range(L_s-lg) if wm[i] and wm[i+lg]]):+.3f}"
      for lg in (1, 2, 3, 4)
  )
  print(
      f"  {tag:14s}: adj_dx={s5['adj_cos_dx_mean']:+.4f}, adj_dM={s5['adj_cos_dM_mean']:+.4f} | "
      f"mean(L_i<-L_{{i-1}})={100*s5['mean_prev1_mread']:.1f}% | "
      f"slot_erank={s5['slot_erank']:.2f}/{sum(wm)} (cos={s5['slot_cos_mean']:.3f}) | "
      f"erank(dx)={s5['dx_spectral_erank']:.1f}, erank(dM)={s5['dM_spectral_erank']:.1f}"
  )
  print(f"    Lag decay -> {lag_str}")
  if s5.get("tpa_mread_attr") is not None:
    tpa = np.array(s5["tpa_mread_attr"])
    mtrk = np.array(s5["M_trunk_share"][: len(tpa)])
    top_idx = np.argsort(tpa)[::-1][:6]
    top_str = ", ".join(
        f"{'Init' if j == 0 else f'L{j-1:02d}'}={100*tpa[j]:.1f}%({tpa[j]/max(mtrk[j],1e-6):.2f}x)"
        for j in top_idx
    )
    print(f"    TPA_GlobalKV top sources (Read% [selectivity]): {top_str}")

print("\\n=== TABLE 1: LOOMPYTHIA-2.8B CAUSAL DEPTH (BASE FULL-MHA vs SPLICE 4:1 GQA) ===")
hdr = f"{'Mode':16s}"
if base_causal is not None:
  hdr += f" | {'Base BPB':>8s} | {'Base ΔBPB':>9s}"
if splice_causal is not None:
  hdr += f" | {'Splice BPB':>10s} | {'Splice ΔBPB':>11s}"
if base_causal is not None and splice_causal is not None:
  hdr += f" | {'Diff(S-B)':>9s}"
hdr += " | Description"
print(hdr)
print("-" * len(hdr))
for k, r_prim in primary_causal.items():
  if k.startswith("pair"):
    continue
  line = f"{k:16s}"
  db = ds = None
  if base_causal is not None and k in base_causal:
    rb = base_causal[k]
    db = rb["macro"]["bpb_all"] - base_bpb
    line += f" | {rb['macro']['bpb_all']:8.4f} | {db:+9.4f}"
  if splice_causal is not None and k in splice_causal:
    rs = splice_causal[k]
    ds = rs["macro"]["bpb_all"] - splice_bpb
    line += f" | {rs['macro']['bpb_all']:10.4f} | {ds:+11.4f}"
  if db is not None and ds is not None:
    line += f" | {ds - db:+9.4f}"
  line += f" | {r_prim['description']}"
  print(line)

if primary_step5 is not None:
  mread_32x33 = np.array(primary_step5["mread_attr_32x33"])
  cos_dx_32 = np.array(primary_step5["cos_dx_32x32"])
  cos_dM_32 = np.array(primary_step5["cos_dM_32x32"])
  n_pairs = len(primary_step5["rot_deg_x"]) // 2
  s5_lbl = primary_step5["model_tag"]
  print(f"\\n=== TABLE 2: PER-PAIR OBSERVATIONAL ({s5_lbl} MRead & Cosine) vs CAUSAL ΔBPB ===")
  t2_hdr = f"{'Pair':10s} | {'L2k+1 reads L2k':>15s} | {'prior_cos':>9s} | {'cos_dx':>7s} | {'cos_dM':>7s}"
  if base_causal is not None:
    t2_hdr += f" | {'Base ΔBPB':>9s}"
  if splice_causal is not None:
    t2_hdr += f" | {'Splice ΔBPB':>11s}"
  print(t2_hdr)
  pair_base_db, pair_splice_db, pair_mread_prev = [], [], []
  for k in range(n_pairs):
    l0, l1 = 2 * k, 2 * k + 1
    prev_read = float(mread_32x33[l1, l0 + 1])
    v0 = mread_32x33[l0, : l0 + 1]
    v1 = mread_32x33[l1, : l0 + 1]
    p_cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
    pair_mread_prev.append(100.0 * prev_read)
    pk = f"pair{k:02d}_par_both"
    db_p = (base_causal[pk]["macro"]["bpb_all"] - base_bpb) if (base_causal and pk in base_causal) else float("nan")
    ds_p = (splice_causal[pk]["macro"]["bpb_all"] - splice_bpb) if (splice_causal and pk in splice_causal) else float("nan")
    pair_base_db.append(db_p)
    pair_splice_db.append(ds_p)
    row_s = f"L{l0:02d}->L{l1:02d}  | {100*prev_read:14.1f}% | {p_cos:9.4f} | {cos_dx_32[l0,l1]:+7.4f} | {cos_dM_32[l0,l1]:+7.4f}"
    if base_causal is not None:
      row_s += f" | {db_p:+9.4f}" if np.isfinite(db_p) else " |       n/a"
    if splice_causal is not None:
      row_s += f" | {ds_p:+11.4f}" if np.isfinite(ds_p) else " |         n/a"
    print(row_s)

png_path = Path(OUT_DIR) / "loompythia_causal_depth_dashboard.png"
try:
  import matplotlib.pyplot as plt

  if primary_step5 is not None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    ax_p1, ax_p2, ax_p3, ax_p4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
  else:
    fig, ax_p1 = plt.subplots(1, 1, figsize=(9, 5))
    ax_p2 = ax_p3 = ax_p4 = None

  p1_keys = [k for k in ["all_par_M", "all_par_x", "all_par_both", "all_swap", "early_par_both", "mid_par_both", "late_par_both"] if k in primary_causal]
  p1_lbls = [k.replace("_par_", "\\n").replace("_", "\\n") for k in p1_keys]
  xb = np.arange(len(p1_keys))
  if base_causal is not None and splice_causal is not None:
    vb = [base_causal[k]["macro"]["bpb_all"] - base_bpb for k in p1_keys]
    vs = [splice_causal[k]["macro"]["bpb_all"] - splice_bpb for k in p1_keys]
    ax_p1.bar(xb - 0.19, vb, width=0.38, label="Base Full-MHA", color="#2171b5")
    ax_p1.bar(xb + 0.19, vs, width=0.38, label="Splice 4:1 GQA", color="#e6550d")
    ax_p1.legend(fontsize=9)
  elif base_causal is not None:
    ax_p1.bar(xb, [base_causal[k]["macro"]["bpb_all"] - base_bpb for k in p1_keys], width=0.55, color="#2171b5")
  else:
    ax_p1.bar(xb, [splice_causal[k]["macro"]["bpb_all"] - splice_bpb for k in p1_keys], width=0.55, color="#e6550d")
  ax_p1.set_xticks(xb); ax_p1.set_xticklabels(p1_lbls, fontsize=8)
  ax_p1.axhline(0.0, color="black", lw=0.8)
  ax_p1.set_ylabel("Δ Macro BPB")
  ax_p1.set_title("LoomPythia-2.8B Split-Stream Parallelization & Swap")

  if primary_step5 is not None and ax_p2 is not None:
    xp = np.arange(n_pairs)
    b_mask = np.isfinite(pair_base_db)
    s_mask = np.isfinite(pair_splice_db)
    if np.any(b_mask):
      ax_p2.plot(xp[b_mask], np.array(pair_base_db)[b_mask], marker="o", lw=1.8, label="Base Full-MHA ΔBPB", color="#2171b5")
    if np.any(s_mask):
      ax_p2.plot(xp[s_mask], np.array(pair_splice_db)[s_mask], marker="s", lw=1.8, label="Splice 4:1 GQA ΔBPB", color="#e6550d")
    if np.any(b_mask) or np.any(s_mask):
      ax_p2.set_ylabel("Pairwise Parallelization ΔBPB (BOTH)")
      ax_p2.legend(loc="upper left", fontsize=8)
    ax2 = ax_p2.twinx()
    ax2.bar(xp, pair_mread_prev, alpha=0.25, color="#31a354", label=f"L2k+1 reads L2k on M ({primary_step5['model_tag']} %)")
    ax2.set_ylabel("MRead share from L2k (%)", color="#31a354")
    ax_p2.set_xticks(xp); ax_p2.set_xticklabels([f"{2*k}-{2*k+1}" for k in range(n_pairs)], fontsize=7, rotation=45)
    ax_p2.set_title("Depth Profile: Causal ΔBPB vs. Observational MRead Chaining")
    ax_p2.grid(alpha=0.3)

    im = ax_p3.imshow(cos_dM_32, vmin=-0.3, vmax=0.5, cmap="RdBu_r")
    n_wm = int(sum(primary_step5["write_M_mask"]))
    ax_p3.set_title(f"{primary_step5['model_tag']} 32x32 cos(dM) | slot_erank={primary_step5['slot_erank']:.2f}/{n_wm}")
    ax_p3.set_xlabel("Layer j"); ax_p3.set_ylabel("Layer i")
    plt.colorbar(im, ax=ax_p3, fraction=0.046, pad=0.04)

    lx = np.arange(len(primary_step5["rot_deg_x"]))
    ax_p4.plot(lx, primary_step5["rot_deg_x"], marker="o", ms=4, lw=1.6, label="x rotation (deg)", color="#1b9e77")
    ax_p4.plot(lx, primary_step5["rot_deg_m"], marker="s", ms=4, lw=1.6, label="M rotation (deg)", color="#d95f02")
    ax_p4.set_xlabel("Layer"); ax_p4.set_ylabel("State Rotation Angle [deg]")
    ax_p4.set_title(f"{primary_step5['model_tag']} Per-Layer State Rotation (x vs M)")
    ax_p4.grid(alpha=0.3); ax_p4.legend(fontsize=8)

  plt.tight_layout()
  plt.savefig(png_path, dpi=150, bbox_inches="tight")
  plt.show()
  print(f"\\n[export] Saved dashboard -> {png_path}")
except ImportError:
  print("\\n[plot] matplotlib not installed; skipping PNG dashboard.")

_save_report_snapshot("final")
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
