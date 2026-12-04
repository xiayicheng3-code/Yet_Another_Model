"""Build a self-contained Kaggle TPU v5e-8 Jupyter notebook from the tested `yam/` package.

Cell 1 (index 0) contains ALL hyperparameters and run settings.
Subsequent cells inline the exact tested `yam/` source modules with inter-module
`from yam.* import ...` statements stripped, followed by model inspection,
data loading (`synthetic`, memmapped `.bin`, or streaming HF + tiktoken),
ZeRO-1 training + Orbax checkpointing + Run-1 KV gradient diagnostics, and
a FlashTPA single-token decode check.

Usage:
  python scripts/build_kaggle_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_kaggle_tpu_v5e8.ipynb"


def _strip_yam_imports(src: str) -> str:
  """Remove `from yam... import ...` and `from __future__ import annotations` from module source."""
  tree = ast.parse(src)
  lines = src.splitlines()
  remove_lines: set[int] = set()

  for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom):
      mod = node.module or ""
      if mod.startswith("yam") or mod == "__future__":
        assert node.end_lineno is not None
        for ln in range(node.lineno, node.end_lineno + 1):
          remove_lines.add(ln)
    elif isinstance(node, ast.Import):
      if any(alias.name.startswith("yam") for alias in node.names):
        assert node.end_lineno is not None
        for ln in range(node.lineno, node.end_lineno + 1):
          remove_lines.add(ln)

  kept = [line for idx, line in enumerate(lines, start=1) if idx not in remove_lines]
  cleaned = "\n".join(kept)
  # Collapse excessive blank lines left by removed imports
  cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
  return cleaned


def _code_cell(source: str, cell_id: str) -> dict:
  lines = source.rstrip("\n").splitlines(keepends=True)
  if lines and not lines[-1].endswith("\n"):
    lines[-1] = lines[-1]
  return {
      "cell_type": "code",
      "id": cell_id,
      "metadata": {},
      "execution_count": None,
      "outputs": [],
      "source": lines,
  }


def _md_cell(source: str, cell_id: str) -> dict:
  lines = source.rstrip("\n").splitlines(keepends=True)
  return {
      "cell_type": "markdown",
      "id": cell_id,
      "metadata": {},
      "source": lines,
  }


CELL_0_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: ALL HYPERPARAMETERS & RUN CONFIGURATION (Edit ONLY this cell!)
# =============================================================================
# Yet Another Model (YAM): Chunk-128 Recurrent Hybrid Mamba-3 + Unified TPA-KV Transformer
#   - Block Attention Residuals (Kimi AttnRes, arXiv:2603.15031)
#   - Hybrid Mamba-3 MIMO first-layer-per-block (arXiv:2603.15569; R=4, N=64, O(1) SSM state)
#   - Unified per-token TPA KV Writer (arXiv:2501.06425; R_K=R_V=8 -> 16 Attn layers, 8.00x KV compression)
#   - Recurrent Transformer (arXiv:2604.21215) + HySparse2 (arXiv:2609.26368) Coda Block
#   - Joint Softmax (Local SWA-128 + Global <= t-128) + Partial RoPE 0.25 + Output Gate
#   - Inkling 4-tap Causal KV Conv + Tensorized Engram (TN-gram, arXiv:2606.08347)
#   - Explicit jax.shard_map ZeRO-1 + Rank-Sharded FP32 TN-gram + Chunked Cross-Entropy

# Scaling ladder preset (or set QUICK_TINY_TEST = True for a ~15s smoke check):
#   "tiny"        -> ~0.7M   (~15s CPU/TPU sanity check)
#   "small_150m"  -> ~138M   (~1.5-2h ablations on Kaggle TPU v5e-8)
#   "medium_400m" -> ~396M   (~4-6h single-session run on Kaggle TPU v5e-8)
#   "full_800m"   -> ~820M   (full target; 1-2 sessions via MAX_SESSION_MINUTES + resume)
#   "custom"      -> uses the raw values below untouched
MODEL_PRESET = "full_800m"
QUICK_TINY_TEST = False

# --- 1. Architecture (~421M dense hybrid backbone + ~399M TN-gram = ~820M total) ---
VOCAB_SIZE = 50_304             # GPT-2 (50,257) padded to multiple of 128
SEQ_LEN = 2048                  # 16 chunks of CHUNK_SIZE=128
CHUNK_SIZE = 128                # Exact sliding-window size W and parallel chunk size

D_MODEL = 1024
N_LAYERS = 24
N_BLOCKS = 8                    # 8 AttnRes blocks x 3 layers/block (1 Mamba-3 + 2 Attn per block)
DROP_LAST_BLOCK_FROM_KV = True  # Blocks 0..6 (21L) write global KV; Block 7 (3L) is parallel coda

USE_MAMBA3_FIRST_LAYER = True   # Layer 0 of each AttnRes block = Mamba-3 MIMO (arXiv:2603.15569)
MAMBA3_D_STATE = 64             # SSM state dim N (MIMO N=64 matches Mamba-2 N=128 at 2x smaller state)
MAMBA3_EXPAND = 2               # d_inner = expand * d_model
MAMBA3_HEADDIM = 64             # Per-head feature dim P (nheads = d_inner // headdim)
MAMBA3_NGROUPS = 1              # Shared B/C groups (MVA head structure)
MAMBA3_MIMO_RANK = 4            # R=4 MIMO (set 1 for SISO; same O(1) state, 4x decode arithmetic intensity)
MAMBA3_ROPE_FRACTION = 0.5      # Complex-valued state transition via data-dependent RoPE
MAMBA3_CHUNK_SIZE = 32          # SSD sub-chunk C (32 * R=4 = 128 TPU v5e MXU tile)
MAMBA3_OUTPROJ_NORM = True      # Pre-gate headwise RMSNorm (Paper Sec. 3.4 for hybrid long-context)

N_HEADS = 16                    # Query heads (GQA 4:1 -> 512 FLOPs/byte > 240 v5e ridge)
N_KV_HEADS = 4                  # Per-layer GQA KV heads
HEAD_DIM = 128                  # TPU v5e MXU / Splash Attention sweet spot
ROPE_FRACTION = 0.25            # 32 rotary dims (16 pairs) shared by SWA & TPA
ROPE_THETA = 10_000.0
KV_CONV_KERNEL = 4              # Inkling 4-tap causal depthwise KV conv
ATTN_GATE_MODE = "head"         # "head" (per-head sigmoid) or "elementwise"
D_FF = 3072                     # Dense SwiGLU intermediate dim (3x d_model)

TPA_RANK_K = 8                  # Unified global TPA key rank
TPA_RANK_V = 8                  # Unified global TPA value rank
ATTNRES_KV_NOISE_STD = 0.1      # Gentle symmetry-breaking noise (scaled by 1/sqrt(d_model))
KV_HOP_GAMMA = 1.0              # 1.0 = exact full BPTT (Run 1); try 0.85 if kv_g0/gL blows up

USE_TN_GRAM = True              # Tensorized Engram (arXiv:2606.08347)
TN_GRAM_MAX_ORDER = 5           # Suffix 2-, 3-, 4-, 5-grams
TN_GRAM_RANK = 1536             # 5 * 50,305 * 1,536 = 386.3M + 12.6M M_K/M_V = ~399M
TN_GRAM_LAYERS = (1,)           # Layer indices (0-based) receiving TN-gram memory
TN_GRAM_CONV_KERNEL = 4

USE_MTP = False                 # Optional parallel MTP-1 head after Block N-1 (see A/B notebook!)
MTP_LOSS_WEIGHT = 0.3           # Auxiliary MTP-1 loss weight when USE_MTP=True
USE_SOFT_MTP = True             # Soft-MTP KL gradient-recovery routing (arXiv:2610.38331v2)
MTP_KV_SHARE = True             # GLM-5.2 KVShare (reuses Layer L-1 local+global KV; 0 extra cache)

TIE_EMBEDDINGS = True
DTYPE = "bfloat16"              # "bfloat16" on TPU v5e-8 ("float32" for CPU debugging)
ATTN_BACKEND = "online_einsum"  # "online_einsum", "splash" (TPU Pallas), or "coda_splash" (hybrid)
USE_CUSTOM_VJP_SCAN = True      # Memory-safe O(1)-KV-buffer reverse scan (FP32 grad accum)
REMAT_CODA_LAYERS = True        # Activation checkpointing on parallel coda block

# --- 2. Training & Optimizer (Muon + AdamW + High-LR TN-gram AdamW) ---
BATCH_SIZE_PER_DEVICE = 16      # 8 chips x 16 = 128 seqs/step = 262,144 tok/step (no accum!)
GRAD_ACCUM_STEPS = 1            # Halves chunk-128 weight reads & ZeRO-1 ICI collectives per step
TOTAL_STEPS = 20_000            # ~5.24B tokens at 262k tok/step
WARMUP_STEPS = 500
DECAY_STEPS = 2_000             # WSD cosine cooldown length

MUON_LR = 1e-3                  # 2D & batched-3D hidden projection matrices
ADAMW_LR = 3e-4                 # Embeddings, norms, AttnRes pseudo-queries, conv taps
TN_GRAM_LR = 1e-3               # ~3.3x AdamW LR with 0 weight decay for sparse CP tables
MIN_LR_RATIO = 0.1
MUON_WEIGHT_DECAY = 0.01
ADAMW_WEIGHT_DECAY = 0.01
MUON_CONSISTENT_RMS = 0.2
GRAD_CLIP_NORM = 1.0
SEED = 42

# --- 3. Data Mixture (HF Hub + Kaggle Hub), Eval, Checkpointing & 9h Session Guard ---
# DATA_MODE options:
#   "mix"       -> Weighted multi-source stream mixing HF Hub + Kaggle Hub + local files/.bin
#                  with automatic WSD Stage-2 cooldown annealing & background prefetching!
#   "hf_stream" -> Single HuggingFace streaming dataset (tokenized via tiktoken gpt2)
#   "bin"       -> Single memmapped uint16/uint32 token file (e.g. pre-packed .bin on Kaggle)
#   "synthetic" -> Random tokens (zero-setup throughput & HBM benchmark)
DATA_MODE = "mix"
PREFETCH_BATCHES = 4            # Background prefetch queue (overlaps HTTP + tiktoken with TPU!)
ENABLE_WSD_STAGE2_MIX = True    # Switch to `stage2_weight` during the final DECAY_STEPS cooldown

# Edit sources/weights below for DATA_MODE = "mix" (weights auto-normalize):
# Supported `kind`: "hf" | "kaggle_files" | "kaggle_bin" | "local_files" | "local_bin" | "synthetic"
DATA_MIX = [
    {
        "name": "climbmix",
        "weight": 0.55,
        "stage2_weight": 0.15,
        "kind": "hf",
        "target": "karpathy/climbmix-400b-shuffle",
        "text_field": "text",
    },
    {
        "name": "dclm",
        "weight": 0.15,
        "stage2_weight": 0.05,
        "kind": "hf",
        "target": "HuggingFaceFW/dclm_100BT-shuffled",
        "text_field": "text",
    },
    {
        "name": "code",
        "weight": 0.10,
        "stage2_weight": 0.20,
        "kind": "hf",
        "target": "codeparrot/codeparrot-clean",
        "text_field": "content",
    },
    {
        "name": "finemath",
        "weight": 0.10,
        "stage2_weight": 0.35,
        "kind": "hf",
        "target": "HuggingFaceTB/finemath",
        "config": "finemath-3plus",
        "text_field": "text",
    },
    {
        "name": "cosmopedia",
        "weight": 0.10,
        "stage2_weight": 0.25,
        "kind": "hf",
        "target": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "text_field": "text",
    },
    # --- Example Kaggle Hub sources (uncomment to stream alongside HF Hub!) ---
    # {"name": "kaggle_bin_ds", "weight": 0.20, "stage2_weight": 0.20,
    #  "kind": "kaggle_bin", "target": "owner/your-gpt2-bin-dataset",
    #  "rel_path": "train.bin", "token_dtype": "uint16"},
    # {"name": "kaggle_pq_ds",  "weight": 0.20, "stage2_weight": 0.20,
    #  "kind": "kaggle_files", "target": "owner/your-parquet-dataset",
    #  "pattern": "**/*.parquet", "text_field": "text"},
]

# Single-source fallbacks (used when DATA_MODE is "bin" or "hf_stream")
TRAIN_BIN_PATH = "/kaggle/input/fineweb-edu-gpt2/train.bin"
VAL_BIN_PATH = None             # Optional path to validation .bin file
TOKEN_DTYPE = "uint16"          # "uint16" (GPT-2) or "uint32"

HF_DATASET_NAME = "karpathy/climbmix-400b-shuffle"
HF_DATASET_CONFIG = None
HF_DATASET_SPLIT = "train"
HF_TEXT_FIELD = "text"

LOG_EVERY = 10
EVAL_EVERY = 500                # Only runs if VAL_BIN_PATH is set
EVAL_STEPS = 10

CKPT_DIR = "/kaggle/working/checkpoints/yam_800m"
CKPT_EVERY = 1000               # Set 0 to disable periodic checkpointing
KEEP_LAST_N_CKPTS = 2           # Prune older checkpoints in CKPT_DIR (keeps /kaggle/working < 20 GiB)
SAVE_FINAL_CKPT = True          # Save final checkpoint at loop end if unsaved steps remain

# Safe checkpoint import & resume (works with mounted previous-run Kaggle datasets!):
RESUME_CKPT_PATH = None         # Optional explicit path (step dir or parent dir); overrides auto-discovery
AUTO_RESUME_LATEST = True       # Auto-select newest valid, arch-compatible checkpoint across CKPT_SEARCH_DIRS
CKPT_SEARCH_DIRS = [            # Mount prior run outputs as Kaggle Datasets under /kaggle/input/
    "/kaggle/working/checkpoints",
    "/kaggle/input",
]
LOAD_WEIGHTS_ONLY = False       # False = full Stage-1 resume; True = fresh optimizer & step=0 (Stage 2 / SFT)

# Per-session 9h guard + weekly Kaggle TPU quota guard:
MAX_SESSION_MINUTES = 480.0     # Per-session cutoff (8h before Kaggle's 9h TPU cap; None=off)
REMAINING_QUOTA_HOURS = None    # Enter remaining weekly Kaggle TPU quota in hours (e.g. 4.5 on 3rd run); None=ignore
QUOTA_SAFETY_MARGIN_HOURS = 1.0 # Stop & save this many hours before REMAINING_QUOTA_HOURS reaches 0

RUN_DECODE_SANITY_CHECK = True  # Run compact FlashTPA single-token decode check at end
AUTO_INSTALL_DEPS = True        # Auto-install missing tiktoken/datasets/kagglehub on Kaggle TPU VMs

# Apply scaling-ladder preset overrides (or QUICK_TINY_TEST)
_active_preset = "tiny" if QUICK_TINY_TEST else MODEL_PRESET
if _active_preset == "tiny":
  VOCAB_SIZE = 256
  SEQ_LEN = 32
  CHUNK_SIZE = 8
  D_MODEL = 64
  N_LAYERS = 6
  N_BLOCKS = 3
  MAMBA3_D_STATE = 16
  MAMBA3_HEADDIM = 16
  MAMBA3_CHUNK_SIZE = 4
  N_HEADS = 4
  N_KV_HEADS = 2
  HEAD_DIM = 16
  D_FF = 128
  TPA_RANK_K = 4
  TPA_RANK_V = 4
  TN_GRAM_RANK = 32
  TN_GRAM_LAYERS = (1,)
  DTYPE = "float32"
  REMAT_CODA_LAYERS = False
  BATCH_SIZE_PER_DEVICE = 2
  GRAD_ACCUM_STEPS = 1
  TOTAL_STEPS = 5
  WARMUP_STEPS = 1
  DECAY_STEPS = 1
  DATA_MODE = "synthetic"
  PREFETCH_BATCHES = 2
  LOG_EVERY = 1
  CKPT_EVERY = 0
  SAVE_FINAL_CKPT = False
  AUTO_RESUME_LATEST = False
  MAX_SESSION_MINUTES = None
  REMAINING_QUOTA_HOURS = None
elif _active_preset == "small_150m":
  D_MODEL = 512
  N_LAYERS = 12
  N_BLOCKS = 4
  N_HEADS = 8
  N_KV_HEADS = 2
  HEAD_DIM = 128
  D_FF = 1536
  TPA_RANK_K = 4
  TPA_RANK_V = 4
  TN_GRAM_RANK = 256
  TOTAL_STEPS = 8_000
  WARMUP_STEPS = 250
  DECAY_STEPS = 800
  CKPT_DIR = "/kaggle/working/checkpoints/yam_150m"
elif _active_preset == "medium_400m":
  D_MODEL = 768
  N_LAYERS = 18
  N_BLOCKS = 6
  N_HEADS = 12
  N_KV_HEADS = 4
  HEAD_DIM = 128
  D_FF = 2304
  TPA_RANK_K = 6
  TPA_RANK_V = 6
  TN_GRAM_RANK = 768
  TOTAL_STEPS = 12_000
  WARMUP_STEPS = 350
  DECAY_STEPS = 1_200
  CKPT_DIR = "/kaggle/working/checkpoints/yam_400m"
'''


CELL_ENV_AND_CONFIG = '''\
# =============================================================================
# CELL 2: Environment, TPU v5e-8 Check, Imports & Config Dataclasses
# =============================================================================
from __future__ import annotations

import glob
import gzip
import inspect
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Literal, NamedTuple, Sequence

_SESSION_START_T0 = time.perf_counter()

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import flax
import flax.linen as nn
import optax

if AUTO_INSTALL_DEPS:
  if not hasattr(optax.contrib, "muon"):
    print("Upgrading optax for optax.contrib.muon...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "optax"])
    import importlib
    importlib.reload(optax)
  _active_kinds = (
      {s["kind"] for s in DATA_MIX}
      if DATA_MODE == "mix"
      else ({"hf"} if DATA_MODE == "hf_stream" else set())
  )
  _need_mods = []
  if _active_kinds & {"hf", "kaggle_files", "local_files"}:
    _need_mods.append("tiktoken")
  if "hf" in _active_kinds:
    _need_mods.append("datasets")
  if _active_kinds & {"kaggle_files", "kaggle_bin"}:
    _need_mods.append("kagglehub")
  _missing = []
  for _mod in _need_mods:
    try:
      __import__(_mod)
    except ImportError:
      _missing.append(_mod)
  if _missing:
    print("Installing missing data packages:", _missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

assert hasattr(optax.contrib, "muon"), (
    "optax.contrib.muon not found. Set AUTO_INSTALL_DEPS = True in Cell 1 or run "
    "`!pip install -q -U optax` and restart kernel."
)

print(f"JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}")
print(f"Devices ({jax.device_count()}): {jax.devices()}")


def print_tpu_hbm(tag: str = "") -> None:
  """Print live HBM usage on device 0 when running on TPU/GPU."""
  dev = jax.devices()[0]
  if hasattr(dev, "memory_stats"):
    stats = dev.memory_stats()
    if stats:
      used = stats.get("bytes_in_use", 0) / (1024**3)
      peak = stats.get("peak_bytes_in_use", 0) / (1024**3)
      limit = stats.get("bytes_limit", 0) / (1024**3)
      prefix = f"[{tag}] " if tag else ""
      print(f"{prefix}Device 0 HBM: {used:.2f} GiB in use | {peak:.2f} GiB peak | {limit:.2f} GiB limit")


'''


CELL_CONFIG_INSTANTIATION = '''\
model_cfg = YAMConfig(
    vocab_size=VOCAB_SIZE,
    seq_len=SEQ_LEN,
    chunk_size=CHUNK_SIZE,
    d_model=D_MODEL,
    n_layers=N_LAYERS,
    n_blocks=N_BLOCKS,
    drop_last_block_from_kv=DROP_LAST_BLOCK_FROM_KV,
    use_mamba3_first_layer=USE_MAMBA3_FIRST_LAYER,
    mamba3_d_state=MAMBA3_D_STATE,
    mamba3_expand=MAMBA3_EXPAND,
    mamba3_headdim=MAMBA3_HEADDIM,
    mamba3_ngroups=MAMBA3_NGROUPS,
    mamba3_mimo_rank=MAMBA3_MIMO_RANK,
    mamba3_rope_fraction=MAMBA3_ROPE_FRACTION,
    mamba3_chunk_size=MAMBA3_CHUNK_SIZE,
    mamba3_outproj_norm=MAMBA3_OUTPROJ_NORM,
    n_heads=N_HEADS,
    n_kv_heads=N_KV_HEADS,
    head_dim=HEAD_DIM,
    rope_fraction=ROPE_FRACTION,
    rope_theta=ROPE_THETA,
    kv_conv_kernel=KV_CONV_KERNEL,
    attn_gate_mode=ATTN_GATE_MODE,
    d_ff=D_FF,
    tpa_rank_k=TPA_RANK_K,
    tpa_rank_v=TPA_RANK_V,
    attnres_kv_noise_std=ATTNRES_KV_NOISE_STD,
    kv_hop_gamma=KV_HOP_GAMMA,
    use_tn_gram=USE_TN_GRAM,
    tn_gram_max_order=TN_GRAM_MAX_ORDER,
    tn_gram_rank=TN_GRAM_RANK,
    tn_gram_layers=tuple(TN_GRAM_LAYERS),
    tn_gram_conv_kernel=TN_GRAM_CONV_KERNEL,
    use_mtp=USE_MTP,
    mtp_loss_weight=MTP_LOSS_WEIGHT,
    use_soft_mtp=USE_SOFT_MTP,
    mtp_kv_share=MTP_KV_SHARE,
    tie_embeddings=TIE_EMBEDDINGS,
    dtype_str=DTYPE,
    attn_backend=ATTN_BACKEND,
    use_custom_vjp_scan=USE_CUSTOM_VJP_SCAN,
    remat_coda_layers=REMAT_CODA_LAYERS,
)

train_cfg = TrainConfig(
    batch_size_per_device=BATCH_SIZE_PER_DEVICE,
    grad_accum_steps=GRAD_ACCUM_STEPS,
    total_steps=TOTAL_STEPS,
    warmup_steps=WARMUP_STEPS,
    decay_steps=DECAY_STEPS,
    muon_lr=MUON_LR,
    adamw_lr=ADAMW_LR,
    tn_gram_lr=TN_GRAM_LR,
    min_lr_ratio=MIN_LR_RATIO,
    muon_weight_decay=MUON_WEIGHT_DECAY,
    adamw_weight_decay=ADAMW_WEIGHT_DECAY,
    muon_consistent_rms=MUON_CONSISTENT_RMS,
    grad_clip_norm=GRAD_CLIP_NORM,
    seed=SEED,
    log_every=LOG_EVERY,
    ckpt_every=CKPT_EVERY,
    ckpt_dir=CKPT_DIR,
    keep_last_n_ckpts=KEEP_LAST_N_CKPTS,
    max_session_minutes=MAX_SESSION_MINUTES,
    remaining_quota_hours=REMAINING_QUOTA_HOURS,
    quota_safety_margin_hours=QUOTA_SAFETY_MARGIN_HOURS,
)

print("Config validated:", model_cfg)
'''


CELL_INSPECT = '''\
# =============================================================================
# CELL 9: Zero-RAM Parameter Breakdown & TPU v5e-8 HBM Budget Check
# =============================================================================
_dummy_model = YAMModel(model_cfg)
_dummy_ids = jax.ShapeDtypeStruct((1, model_cfg.seq_len), jnp.int32)
_param_shapes = jax.eval_shape(_dummy_model.init, jax.random.PRNGKey(0), _dummy_ids)["params"]
_counts = count_parameters(_param_shapes)
_hbm = estimate_hbm_bytes(
    model_cfg,
    batch_size_per_device=train_cfg.batch_size_per_device,
    n_devices=max(jax.device_count(), 1),
)

print("=== Parameter Breakdown ===")
for _k, _v in _counts.items():
  print(f"  {_k:20s}: {_v:>13,d} ({_v / 1e6:7.2f} M)")

print(f"\\n=== KV Cache & HBM Estimate ({jax.device_count()} device(s), B/dev={train_cfg.batch_size_per_device}) ===")
print(f"  Standard GQA KV cache     : {_hbm['std_gqa_floats_per_tok']:,.0f} floats/tok")
print(f"  Compact TPA KV cache      : {_hbm['tpa_kv_floats_per_tok']:,.0f} floats/tok")
print(f"  KV compression ratio      : {_hbm['kv_compression_ratio']:.2f}x")
if model_cfg.use_mamba3_first_layer:
  print(
      f"  Mamba-3 SSM state (O(1))  : {_hbm['mamba3_ssm_state_mb_per_seq']:.2f} MiB / seq "
      f"({model_cfg.n_mamba_layers} Mamba-3 + {model_cfg.n_attn_layers} Attn layers)"
  )
print(f"  Replicated compute weights: {_hbm['replicated_bf16_gib']:.2f} GiB / chip")
print(f"  Sharded FP32 master       : {_hbm['sharded_master_fp32_gib']:.2f} GiB / chip")
print(f"  Sharded FP32 opt state    : {_hbm['sharded_opt_fp32_gib']:.2f} GiB / chip")
print(f"  Sharded FP32 grad accum   : {_hbm['sharded_grad_accum_fp32_gib']:.2f} GiB / chip")
print(f"  Trunk scan FP32 grads     : {_hbm['trunk_scan_grad_fp32_gib']:.2f} GiB / chip")
print(f"  Global KV (fwd BF16+bwd32): {_hbm['global_kv_fwd_bwd_gib']:.2f} GiB / chip")
print(f"  Chunk boundary states     : {_hbm['boundary_states_gib']:.2f} GiB / chip")
print(f"  Chunked CE peak (W={model_cfg.chunk_size:<3d})   : {_hbm['chunked_ce_peak_gib']:.2f} GiB / chip")
print(f"  Total before chunk acts   : {_hbm['estimated_total_before_chunk_acts_gib']:.2f} GiB / 15.75 GiB")
'''


CELL_DATA_INIT = '''\
_stage2_start_step = (
    compute_stage2_start_step(
        train_cfg.total_steps, train_cfg.warmup_steps, train_cfg.decay_steps
    )
    if (ENABLE_WSD_STAGE2_MIX and DATA_MODE == "mix")
    else None
)

train_stream = MixedDataPipeline.from_config(
    mode=DATA_MODE,
    vocab_size=model_cfg.vocab_size,
    seq_len=model_cfg.seq_len,
    data_mix=DATA_MIX,
    bin_path=TRAIN_BIN_PATH if DATA_MODE == "bin" else None,
    token_dtype=TOKEN_DTYPE,
    hf_name=HF_DATASET_NAME,
    hf_config=HF_DATASET_CONFIG,
    hf_split=HF_DATASET_SPLIT,
    hf_text_field=HF_TEXT_FIELD,
    seed=train_cfg.seed,
    stage2_start_step=_stage2_start_step,
)
print(
    f"Train data pipeline (DATA_MODE={DATA_MODE}, prefetch={PREFETCH_BATCHES}): "
    f"{train_stream.describe()}",
    flush=True,
)

val_stream = (
    MixedDataPipeline.from_config(
        mode="bin",
        vocab_size=model_cfg.vocab_size,
        seq_len=model_cfg.seq_len,
        bin_path=VAL_BIN_PATH,
        token_dtype=TOKEN_DTYPE,
        seed=train_cfg.seed + 1,
    )
    if VAL_BIN_PATH is not None
    else None
)
'''


CELL_TRAIN_LOOP = '''\
# =============================================================================
# CELL 11: Initialize ZeRO-1 State & Run Training Loop on TPU v5e-8
# =============================================================================
session_t0 = globals().get("_SESSION_START_T0", time.perf_counter())
effective_session_minutes, session_limit_reason = compute_effective_session_minutes(
    max_session_minutes=train_cfg.max_session_minutes,
    remaining_quota_hours=train_cfg.remaining_quota_hours,
    quota_safety_margin_hours=train_cfg.quota_safety_margin_hours,
)
if effective_session_minutes is not None:
  print(
      f"[session guard] stopping cleanly after {effective_session_minutes:.1f} min "
      f"({effective_session_minutes / 60.0:.2f} h) — {session_limit_reason}",
      flush=True,
  )
else:
  print("[session guard] disabled (no per-session or weekly quota cutoff).", flush=True)

mesh = make_data_mesh()
n_devices = mesh.size
global_batch = train_cfg.batch_size_per_device * n_devices
tokens_per_step = train_cfg.grad_accum_steps * global_batch * model_cfg.seq_len
batch_sharding = NamedSharding(mesh, P(None, "data", None))
eval_batch_sharding = NamedSharding(mesh, P("data", None))

if not QUICK_TINY_TEST:
  _cache_dir = Path("/kaggle/working/.jax_cache" if Path("/kaggle/working").exists() else ".jax_cache")
  _cache_dir, _n_cached, _cache_srcs = restore_jax_compilation_cache(
      _cache_dir, search_dirs=CKPT_SEARCH_DIRS
  )
  if _n_cached > 0:
    print(
        f"[jax cache] seeded {_n_cached} cached XLA artifact(s) from "
        f"{[str(s) for s in _cache_srcs]} -> {_cache_dir}",
        flush=True,
    )

state, optimizer, state_shardings = init_train_state(model_cfg, train_cfg, mesh)
step, params, opt_state = state.step, state.params, state.opt_state

selected_ckpt = resolve_resume_checkpoint(
    resume_ckpt_path=RESUME_CKPT_PATH,
    auto_resume_latest=AUTO_RESUME_LATEST,
    search_dirs=CKPT_SEARCH_DIRS,
    ckpt_dir=train_cfg.ckpt_dir,
    model_cfg=model_cfg,
    verbose=True,
)
if selected_ckpt is not None:
  step, params, opt_state = restore_checkpoint(
      selected_ckpt.path,
      step,
      params,
      opt_state,
      load_weights_only=LOAD_WEIGHTS_ONLY,
  )
  _mode_tag = (
      "weights-only (fresh optimizer, step=0)"
      if LOAD_WEIGHTS_ONLY
      else f"full state @ step {int(step)}"
  )
  print(f"Resumed {_mode_tag} from {selected_ckpt.path}", flush=True)

print_tpu_hbm("after init")
history = {"step": [], "loss": [], "grad_norm": [], "kv_grad_ratio": [], "val_step": [], "val_loss": []}

start_step = int(step)
last_saved_step = start_step
last_loss_val: float | None = None

if effective_session_minutes is not None and effective_session_minutes <= 0.0:
  print(
      "[session guard] Effective budget is 0.0 min (remaining weekly quota <= safety margin); "
      "skipping training loop to preserve TPU quota.",
      flush=True,
  )
else:
  train_step = make_train_step(model_cfg, train_cfg, optimizer, mesh, state_shardings)
  eval_step = make_eval_step(model_cfg, mesh, state_shardings[1]) if val_stream is not None else None

  t0 = time.perf_counter()
  steps_since_t0 = 0
  stopped_by_quota = False

  with PrefetchDataLoader(
      train_stream,
      train_cfg.grad_accum_steps,
      global_batch,
      start_step=start_step,
      total_steps=train_cfg.total_steps,
      prefetch_batches=PREFETCH_BATCHES,
  ) as train_loader:
    for step_i in range(start_step + 1, train_cfg.total_steps + 1):
      x_np, y_np = train_loader.next_batch(step=step_i)
      x = jax.device_put(x_np, batch_sharding)
      y = jax.device_put(y_np, batch_sharding)

      step, params, opt_state, metrics = train_step(step, params, opt_state, x, y)
      steps_since_t0 += 1

      is_first = step_i == start_step + 1
      if is_first or step_i % train_cfg.log_every == 0 or step_i == train_cfg.total_steps:
        jax.block_until_ready(metrics["loss"])
        dt = time.perf_counter() - t0
        n_win = max(steps_since_t0, 1)
        tok_s = (tokens_per_step * n_win) / max(dt, 1e-6)
        loss_val = float(metrics["loss"])
        last_loss_val = loss_val
        gnorm_val = float(metrics["grad_norm"])
        kv_ratio = float(metrics["kv_grad_ratio"])
        kv_e = float(metrics["kv_grad_early"])
        kv_l = float(metrics["kv_grad_late"])

        history["step"].append(step_i)
        history["loss"].append(loss_val)
        history["grad_norm"].append(gnorm_val)
        history["kv_grad_ratio"].append(kv_ratio)

        suffix = " (incl. JIT)" if is_first else ""
        left_tag = ""
        if effective_session_minutes is not None:
          _, _elapsed_now = should_stop_for_session_limit(session_t0, effective_session_minutes)
          left_tag = f" | left {max(0.0, effective_session_minutes - _elapsed_now):.0f}m"
        print(
            f"step {step_i:6d}/{train_cfg.total_steps} | loss {loss_val:.4f} | "
            f"gnorm {gnorm_val:.3f} | kv_g0/gL {kv_ratio:.3f} ({kv_e:.2e}/{kv_l:.2e}) | "
            f"{tok_s:,.0f} tok/s{left_tag}{suffix}",
            flush=True,
        )
        if is_first:
          print_tpu_hbm("after step 1")
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if eval_step is not None and EVAL_EVERY > 0 and step_i % EVAL_EVERY == 0:
        val_losses = []
        for _ in range(EVAL_STEPS):
          vx_np, vy_np = val_stream.sample_batch(1, global_batch)
          vx = jax.device_put(vx_np[0], eval_batch_sharding)
          vy = jax.device_put(vy_np[0], eval_batch_sharding)
          val_losses.append(float(eval_step(params, vx, vy)))
        vloss = float(np.mean(val_losses))
        history["val_step"].append(step_i)
        history["val_loss"].append(vloss)
        print(f"  [eval @ step {step_i}] val_loss={vloss:.4f} | val_ppl={math.exp(min(vloss, 20.0)):.2f}", flush=True)
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if train_cfg.ckpt_every > 0 and step_i % train_cfg.ckpt_every == 0:
        saved = save_checkpoint(
            train_cfg.ckpt_dir,
            step_i,
            params,
            opt_state,
            model_cfg=model_cfg,
            extra_meta={"preset": _active_preset, "loss": last_loss_val, "tokens_seen": step_i * tokens_per_step},
            keep_last_n=train_cfg.keep_last_n_ckpts,
        )
        last_saved_step = step_i
        print(f"  [ckpt] saved -> {saved}", flush=True)
        t0 = time.perf_counter()
        steps_since_t0 = 0

      hit_limit, elapsed_min = should_stop_for_session_limit(session_t0, effective_session_minutes)
      if hit_limit:
        stopped_by_quota = True
        if train_cfg.ckpt_dir and last_saved_step != step_i:
          saved = save_checkpoint(
              train_cfg.ckpt_dir,
              step_i,
              params,
              opt_state,
              model_cfg=model_cfg,
              extra_meta={"preset": _active_preset, "loss": last_loss_val, "tokens_seen": step_i * tokens_per_step},
              keep_last_n=train_cfg.keep_last_n_ckpts,
          )
          last_saved_step = step_i
          print(
              f"  [session/quota cap @ {elapsed_min:.1f} min >= {effective_session_minutes:.1f} min] "
              f"auto-saved -> {saved}",
              flush=True,
          )
        print(
            f"Exiting loop cleanly ({session_limit_reason}); mount this output as a Kaggle Dataset "
            "and AUTO_RESUME_LATEST=True will pick it up automatically.",
            flush=True,
        )
        break

  if (
      not stopped_by_quota
      and SAVE_FINAL_CKPT
      and train_cfg.ckpt_dir
      and int(step) > last_saved_step
  ):
    saved = save_checkpoint(
        train_cfg.ckpt_dir,
        int(step),
        params,
        opt_state,
        model_cfg=model_cfg,
        extra_meta={"preset": _active_preset, "loss": last_loss_val, "tokens_seen": int(step) * tokens_per_step},
        keep_last_n=train_cfg.keep_last_n_ckpts,
    )
    last_saved_step = int(step)
    print(f"  [final ckpt] saved -> {saved}", flush=True)

if val_stream is not None:
  val_stream.close()

# Optional training curve plot
try:
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(12, 4))
  axes[0].plot(history["step"], history["loss"], label="train loss")
  if history["val_step"]:
    axes[0].plot(history["val_step"], history["val_loss"], "o-", label="val loss")
  axes[0].set_title("Cross-Entropy Loss")
  axes[0].set_xlabel("Step")
  axes[0].legend()
  axes[0].grid(True, alpha=0.3)

  axes[1].plot(history["step"], history["kv_grad_ratio"], color="tab:orange")
  axes[1].set_title("Run-1 Recurrence Stability: ||dKV_chunk0|| / ||dKV_chunk(M-2)||")
  axes[1].set_xlabel("Step")
  axes[1].grid(True, alpha=0.3)
  plt.tight_layout()
  plt.show()
except Exception:
  pass
'''


CELL_DECODE_CHECK = '''\
# =============================================================================
# CELL 12: Compact FlashTPA Single-Token Autoregressive Decode Sanity Check
# =============================================================================
if RUN_DECODE_SANITY_CHECK:
  # Replicate params onto device 0 for single-stream decode check
  _replicated = NamedSharding(mesh, P())
  _params_decode = jax.tree.map(
      lambda x: jax.device_put(x.astype(model_cfg.dtype) if x.size > 65_536 else x, _replicated),
      params,
  )
  _prompt_len = min(16, model_cfg.seq_len // 2)
  _gen_tokens = 16
  _prompt = jax.random.randint(jax.random.PRNGKey(123), (1, _prompt_len), 0, model_cfg.vocab_size)
  _cache = init_decode_cache(bsz=1, max_len=_prompt_len + _gen_tokens, cfg=model_cfg)
  _step_fn = jax.jit(lambda p, tok, c: decode_step(p, tok, c, model_cfg))

  _logits = None
  for _t in range(_prompt_len):
    _logits, _cache = _step_fn(_params_decode, _prompt[:, _t : _t + 1], _cache)
  jax.block_until_ready(_logits)

  _t0 = time.perf_counter()
  _generated = []
  for _ in range(_gen_tokens):
    _next = jnp.argmax(_logits[:, 0, :], axis=-1, keepdims=True).astype(jnp.int32)
    _generated.append(int(_next[0, 0]))
    _logits, _cache = _step_fn(_params_decode, _next, _cache)
  jax.block_until_ready(_logits)
  _dt = time.perf_counter() - _t0
  print(f"FlashTPA decode OK: {_gen_tokens} tokens in {_dt:.3f}s ({_gen_tokens / max(_dt, 1e-6):.1f} tok/s)")
  print("Sampled token IDs:", _generated)
'''


def build_notebook() -> dict:
  config_body = _strip_yam_imports((YAM_DIR / "config.py").read_text())
  nn_ops_body = _strip_yam_imports((YAM_DIR / "nn_ops.py").read_text())
  tn_gram_body = _strip_yam_imports((YAM_DIR / "tn_gram.py").read_text())
  tpa_kv_body = _strip_yam_imports((YAM_DIR / "tpa_kv.py").read_text())
  attention_body = _strip_yam_imports((YAM_DIR / "attention.py").read_text())
  mamba3_body = _strip_yam_imports((YAM_DIR / "mamba3.py").read_text())
  model_body = _strip_yam_imports((YAM_DIR / "model.py").read_text())
  optim_body = _strip_yam_imports((YAM_DIR / "optim.py").read_text())
  train_body = _strip_yam_imports((YAM_DIR / "train.py").read_text())
  checkpoint_body = _strip_yam_imports((YAM_DIR / "checkpoint.py").read_text())
  data_body = _strip_yam_imports((YAM_DIR / "data.py").read_text())

  cells = [
      # Literal FIRST cell: all hyperparameters!
      _code_cell(CELL_0_HYPERPARAMS, "cell-01-hyperparams"),
      _md_cell(
          "## Yet Another Model (YAM) — Self-Contained Kaggle TPU v5e-8 Notebook\n\n"
          "All hyperparameters live in **Cell 1** above. Every module below is inlined directly from `yam/`:\n"
          "1. Environment, TPU check & `YAMConfig` / `TrainConfig`\n"
          "2. Core ops (`RMSNorm`, Partial RoPE `0.25`, XLA 4-tap causal conv, `block_attn_res`)\n"
          "3. Tensorized Engram (`TN-gram`, order 5)\n"
          "4. Unified Global TPA KV Writer (`R_K = R_V = 8` → Attention layers GQA)\n"
          "5. Joint-Softmax GQA Attention (`online_einsum` + TPU Pallas `splash`) & FlashTPA Decode\n"
          "6. **Mamba-3 MIMO** (`arXiv:2603.15569`) Sequence Mixer for Layer 0 of each AttnRes block\n"
          "7. `YAMModel`, memory-safe custom VJP chunk-128 scan, parallel Coda block & `decode_step`\n"
          "8. Optimizer (`Muon` + `AdamW` + high-LR `TN-gram`), ZeRO-1 TPU sharding, Quota-aware stop & Safe Orbax checkpointing\n"
          "9. Zero-RAM parameter & HBM audit, Unified HF Hub + Kaggle Hub `DATA_MODE = \"mix\"` streaming "
          "pipeline (with WSD Stage-2 annealing & background prefetching), Training loop, and Decode sanity check",
          "cell-01b-overview",
      ),
      _code_cell(
          CELL_ENV_AND_CONFIG + "\n" + config_body + "\n\n" + CELL_CONFIG_INSTANTIATION,
          "cell-02-env-config",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 3: Core Primitives (RMSNorm, Partial RoPE, 4-tap Conv, Block AttnRes)\n"
          "# =============================================================================\n"
          + nn_ops_body,
          "cell-03-nn-ops",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 4: Tensorized Engram (TN-gram, arXiv:2606.08347)\n"
          "# =============================================================================\n"
          + tn_gram_body,
          "cell-04-tn-gram",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 5: Unified Global TPA KV Writer with AttnRes Composition\n"
          "# =============================================================================\n"
          + tpa_kv_body,
          "cell-05-tpa-kv",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6: Joint-Softmax GQA Attention (online_einsum + Splash) & FlashTPA Decode\n"
          "# =============================================================================\n"
          + attention_body,
          "cell-06-attention",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6b: Mamba-3 MIMO Sequence Mixer (arXiv:2603.15569, Layer 0 per Block)\n"
          "# =============================================================================\n"
          + mamba3_body,
          "cell-06b-mamba3",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 7: YAMModel, Memory-Safe Custom VJP Chunk-128 Scan & Decode Step\n"
          "# =============================================================================\n"
          + model_body,
          "cell-07-model",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 8: Muon+AdamW Optimizer, ZeRO-1 TPU Sharding, Quota Guard & Orbax Checkpointing\n"
          "# =============================================================================\n"
          + optim_body
          + "\n\n"
          + train_body
          + "\n\n"
          + checkpoint_body,
          "cell-08-optim-train",
      ),
      _code_cell(CELL_INSPECT, "cell-09-inspect"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 10: Unified HF Hub + Kaggle Hub Streaming Mixer & Background Prefetcher\n"
          "# =============================================================================\n"
          + data_body
          + "\n\n"
          + CELL_DATA_INIT,
          "cell-10-data",
      ),
      _code_cell(CELL_TRAIN_LOOP, "cell-11-train-loop"),
      _code_cell(CELL_DECODE_CHECK, "cell-12-decode-check"),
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
              "version": "3.12",
          },
      },
      "nbformat": 4,
      "nbformat_minor": 5,
  }


def main() -> None:
  nb = build_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote self-contained Kaggle notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
