"""Build a self-contained Kaggle TPU v5e-8 MTP-1 A/B Test Jupyter notebook from `yam/`.

Runs BOTH arms back-to-back in ONE single Kaggle TPU v5e-8 session under strictly matched
initialization, data order, and held-out NTP validation batches:
  - Arm A: Baseline YAM (pure Next-Token Prediction, `use_mtp=False`)
  - Arm B: YAM + single parallel MTP-1 head after Block N-1 (`use_mtp=True`, outside scan),
           defaulting to GLM-5.2-style `KVShare` (reusing Layer L-1 local+global KV with
           zero extra KV cache) + `Soft-MTP` (arXiv:2610.38331v2 KL gradient recovery)

Cell 1 (index 0) contains ALL A/B hyperparameters and run settings.
The final cell prints a matched-step & matched-wall-clock A/B verdict table, renders a
2x2 comparison dashboard, and saves `ab_results.json`.

Usage:
  python scripts/build_mtp_ab_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_mtp_ab_kaggle_tpu_v5e8.ipynb"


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
  cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
  return cleaned


def _code_cell(source: str, cell_id: str) -> dict:
  lines = source.rstrip("\n").splitlines(keepends=True)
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


CELL_0_AB_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: MTP-1 A/B TEST HYPERPARAMETERS (Edit ONLY this cell, then Run All!)
# =============================================================================
# Single-run apples-to-apples A/B test on Kaggle TPU v5e-8:
#   Arm A -> Baseline YAM (pure NTP, use_mtp=False)
#   Arm B -> YAM + Parallel MTP-1 head after Block N-1 (use_mtp=True, outside scan)
#            Default: KVShare (reuses Layer L-1 local+global KV) + Soft-MTP (arXiv:2610.38331v2)
#
# Both arms share:
#   - Identical initial weights on embed, tn_gram, trunk, and coda (verified at step 0!)
#   - Identical training token stream & batch order (same SEED)
#   - Identical held-out NTP validation batches (evaluated on pure NTP loss & PPL)
#   - Explicit jax.shard_map ZeRO-1 + Rank-Sharded FP32 TN-gram + Chunked Cross-Entropy

# Scaling ladder preset (default "small_150m" fits BOTH arms in ~1.5-3h on TPU v5e-8):
#   "tiny"        -> ~0.7M   (~25s CPU/TPU A/B smoke check)
#   "small_150m"  -> ~138M   (recommended Option-2 ablation rung: 4,000 steps = ~1.05B tok/arm)
#   "medium_400m" -> ~396M   (mid-scale A/B; reduce TOTAL_STEPS to fit 1 Kaggle 9h session)
#   "full_800m"   -> ~820M   (full target scale; set MAX_ARM_MINUTES <= 240 for 1 session)
#   "custom"      -> uses the raw values below untouched
MODEL_PRESET = "small_150m"
QUICK_TINY_TEST = False

# --- 1. A/B Specific Settings ---
MTP_LOSS_WEIGHT = 0.3           # Arm B auxiliary weight: total = ntp_loss + lambda * mtp_loss
USE_SOFT_MTP = True             # True = Soft-MTP KL gradient recovery (arXiv:2610.38331v2); False = hard CE
MTP_KV_SHARE = True             # True = GLM-5.2 KVShare (reuses Layer L-1 local+global KV); False = SWA-only
MAX_ARM_MINUTES = 240.0         # 4h cap per arm -> BOTH arms + report fit Kaggle's 9h limit
SAVE_FINAL_CKPTS = True         # Save final Orbax checkpoint for each arm
OUT_DIR = "/kaggle/working/yam_mtp_ab"

# --- 2. Architecture (defaults shown for full_800m; overridden below by MODEL_PRESET) ---
VOCAB_SIZE = 50_304             # GPT-2 (50,257) padded to multiple of 128
SEQ_LEN = 2048                  # 16 chunks of CHUNK_SIZE=128
CHUNK_SIZE = 128                # Exact sliding-window size W and parallel chunk size

D_MODEL = 1024
N_LAYERS = 24
N_BLOCKS = 8
DROP_LAST_BLOCK_FROM_KV = True

USE_MAMBA3_FIRST_LAYER = True   # Layer 0 of each AttnRes block = Mamba-3 MIMO (arXiv:2603.15569)
MAMBA3_D_STATE = 64             # SSM state dim N
MAMBA3_EXPAND = 2               # d_inner = expand * d_model
MAMBA3_HEADDIM = 64             # Per-head feature dim P
MAMBA3_NGROUPS = 1              # Shared B/C groups (MVA)
MAMBA3_MIMO_RANK = 4            # R=4 MIMO (set 1 for SISO)
MAMBA3_ROPE_FRACTION = 0.5      # Complex-valued state transition via data-dependent RoPE
MAMBA3_CHUNK_SIZE = 32          # SSD sub-chunk C (32 * R=4 = 128 TPU v5e MXU tile)
MAMBA3_OUTPROJ_NORM = True      # Pre-gate headwise RMSNorm for hybrid long-context stability

N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 128
ROPE_FRACTION = 0.25
ROPE_THETA = 10_000.0
KV_CONV_KERNEL = 4
ATTN_GATE_MODE = "head"
D_FF = 3072

TPA_RANK_K = 8
TPA_RANK_V = 8
ATTNRES_KV_NOISE_STD = 0.1
KV_HOP_GAMMA = 1.0              # 1.0 = exact full BPTT

USE_TN_GRAM = True
TN_GRAM_MAX_ORDER = 5
TN_GRAM_RANK = 1536
TN_GRAM_LAYERS = (1,)
TN_GRAM_CONV_KERNEL = 4

TIE_EMBEDDINGS = True
DTYPE = "bfloat16"              # "bfloat16" on TPU v5e-8 ("float32" for CPU debugging)
ATTN_BACKEND = "online_einsum"  # "online_einsum", "splash" (TPU Pallas), or "coda_splash" (hybrid)
USE_CUSTOM_VJP_SCAN = True
REMAT_CODA_LAYERS = True

# --- 3. Training & Optimizer (identical schedule & LRs for both arms) ---
BATCH_SIZE_PER_DEVICE = 16      # 8 chips x 16 = 128 seqs/step = 262,144 tok/step (no accum!)
GRAD_ACCUM_STEPS = 1            # Halves chunk-128 weight reads & ZeRO-1 ICI collectives per step
TOTAL_STEPS = 4_000             # ~1.05B tokens per arm (set 8_000 for ~2.1B tok/arm)
WARMUP_STEPS = 200
DECAY_STEPS = 400               # WSD cosine cooldown

MUON_LR = 1e-3
ADAMW_LR = 3e-4
TN_GRAM_LR = 1e-3
MIN_LR_RATIO = 0.1
MUON_WEIGHT_DECAY = 0.01
ADAMW_WEIGHT_DECAY = 0.01
MUON_CONSISTENT_RMS = 0.2
GRAD_CLIP_NORM = 1.0
SEED = 42

# --- 4. Data Mixture (HF Hub + Kaggle Hub) & Evaluation ---
# For a meaningful A/B verdict, use DATA_MODE = "mix" (default), "hf_stream", or "bin"!
# "synthetic" is only for pipeline / throughput / HBM verification (random tokens = log(V)).
# DATA_MODE options: "mix" | "hf_stream" | "bin" | "synthetic"
DATA_MODE = "mix"
PREFETCH_BATCHES = 4            # Deterministic 1-thread prefetch queue (exact Arm A/B batch parity!)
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
VAL_BIN_PATH = None             # Optional val .bin (if None, holds out EVAL_STEPS batches cleanly)
TOKEN_DTYPE = "uint16"

HF_DATASET_NAME = "karpathy/climbmix-400b-shuffle"
HF_DATASET_CONFIG = None
HF_DATASET_SPLIT = "train"
HF_TEXT_FIELD = "text"

LOG_EVERY = 20
EVAL_EVERY = 250                # Held-out NTP validation cadence (same batches for both arms)
EVAL_STEPS = 10                 # 10 batches x 64 seqs x 2048 tok = 1.31M validation tokens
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
  TOTAL_STEPS = 4
  WARMUP_STEPS = 1
  DECAY_STEPS = 1
  DATA_MODE = "synthetic"
  PREFETCH_BATCHES = 2
  LOG_EVERY = 1
  EVAL_EVERY = 2
  EVAL_STEPS = 2
  SAVE_FINAL_CKPTS = False
  MAX_ARM_MINUTES = None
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
'''


CELL_ENV_AND_CONFIG = '''\
# =============================================================================
# CELL 2: Environment, TPU v5e-8 Check, Imports & Config Dataclasses
# =============================================================================
from __future__ import annotations

import gc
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
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple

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

if str(OUT_DIR).startswith("/kaggle/working") and not Path("/kaggle/working").exists():
  OUT_DIR = str((Path.cwd() / "yam_mtp_ab").resolve())

if not QUICK_TINY_TEST:
  _jax_cache = Path(OUT_DIR) / ".jax_cache"
  _jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(_jax_cache.resolve()))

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
cfg_arm_a = YAMConfig(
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
    use_mtp=False,
    mtp_loss_weight=0.0,
    use_soft_mtp=USE_SOFT_MTP,
    mtp_kv_share=MTP_KV_SHARE,
    tie_embeddings=TIE_EMBEDDINGS,
    dtype_str=DTYPE,
    attn_backend=ATTN_BACKEND,
    use_custom_vjp_scan=USE_CUSTOM_VJP_SCAN,
    remat_coda_layers=REMAT_CODA_LAYERS,
)

cfg_arm_b = replace(
    cfg_arm_a,
    use_mtp=True,
    mtp_loss_weight=MTP_LOSS_WEIGHT,
    use_soft_mtp=USE_SOFT_MTP,
    mtp_kv_share=MTP_KV_SHARE,
)
_mtp_mode_str = (
    f"{'Soft-MTP' if USE_SOFT_MTP else 'Hard-MTP'} + "
    f"{'KVShare' if MTP_KV_SHARE else 'SWA-only'}"
)
ARM_B_LABEL = f"Arm B — YAM + {_mtp_mode_str} (lambda={MTP_LOSS_WEIGHT})"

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
    ckpt_every=0,
    ckpt_dir=OUT_DIR,
    max_session_minutes=MAX_ARM_MINUTES,
)

print(
    f"A/B Preset: {_active_preset} | Steps/arm: {TOTAL_STEPS:,} | "
    f"Arm B mode: {_mtp_mode_str} (lambda={MTP_LOSS_WEIGHT})"
)
print("Arm A (Baseline NTP):", cfg_arm_a)
print("Arm B (MTP-1)       :", cfg_arm_b)
'''


CELL_CKPT_HELPERS = '''\
# =============================================================================
# Orbax Sharded Checkpoint Helper
# =============================================================================
def save_checkpoint(ckpt_dir: str, tag: str, step: int, params: Any, opt_state: Any) -> Path:
  """Save ZeRO-1 sharded params & optimizer state with Orbax."""
  import orbax.checkpoint as ocp

  out_dir = (Path(ckpt_dir) / f"{tag}_step_{step:06d}").resolve()
  out_dir.parent.mkdir(parents=True, exist_ok=True)
  ckptr = ocp.StandardCheckpointer()
  ckptr.save(
      out_dir,
      {"step": jnp.array(step, dtype=jnp.int32), "params": params, "opt_state": opt_state},
  )
  ckptr.wait_until_finished()
  return out_dir
'''


CELL_AB_INSPECT = '''\
# =============================================================================
# CELL 9: Side-by-Side Zero-RAM Parameter & HBM Comparison (Arm A vs. Arm B)
# =============================================================================
def _audit_arm(label: str, cfg: YAMConfig):
  m = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  shapes = jax.eval_shape(m.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(shapes)
  hbm = estimate_hbm_bytes(
      cfg,
      batch_size_per_device=train_cfg.batch_size_per_device,
      n_devices=max(jax.device_count(), 1),
  )
  print(f"=== {label} ===")
  print(
      f"  Backbone: {counts['backbone_total']/1e6:7.2f}M (MTP-1 head: {counts['mtp_head']/1e6:5.2f}M) | "
      f"TN-gram: {counts['tn_gram']/1e6:7.2f}M | Total: {counts['total']/1e6:7.2f}M"
  )
  print(
      f"  Est. HBM/chip before chunk acts ({jax.device_count()} dev, B/dev={train_cfg.batch_size_per_device}): "
      f"{hbm['estimated_total_before_chunk_acts_gib']:.2f} GiB / 15.75 GiB "
      f"(KV compression: {hbm['kv_compression_ratio']:.2f}x"
      + (
          f", Mamba-3 {cfg.n_mamba_layers}M+{cfg.n_attn_layers}A, "
          f"SSM state: {hbm['mamba3_ssm_state_mb_per_seq']:.2f} MiB/seq"
          if cfg.use_mamba3_first_layer
          else ""
      )
      + ")"
  )
  return counts, hbm

_counts_a, _hbm_a = _audit_arm("Arm A — Baseline YAM (Pure NTP)", cfg_arm_a)
_counts_b, _hbm_b = _audit_arm(ARM_B_LABEL, cfg_arm_b)
print(
    f"\\nMTP-1 overhead: +{_counts_b['mtp_head']/1e6:.2f}M train-only params "
    f"(+{100.0 * _counts_b['mtp_head'] / _counts_a['backbone_total']:.2f}% of backbone; "
    f"0 extra KV cache with KVShare={MTP_KV_SHARE}, 0 extra inference params when discarded)."
)
'''


CELL_AB_DATA_INIT = '''\
mesh = make_data_mesh()
n_devices = mesh.size
global_batch = train_cfg.batch_size_per_device * n_devices
tokens_per_step = train_cfg.grad_accum_steps * global_batch * cfg_arm_a.seq_len

if DATA_MODE == "synthetic":
  print(
      "NOTE: DATA_MODE='synthetic' tests correctness/speed only (random tokens have fixed entropy "
      "log(V)). Switch to DATA_MODE='mix', 'hf_stream', or 'bin' for real perplexity A/B results!",
      flush=True,
  )

# Build a single FIXED held-out validation set shared identically by Arm A and Arm B!
_val_skip_per_source: list[int] | None = None
if VAL_BIN_PATH is not None:
  _val_pipe = MixedDataPipeline.from_config(
      mode="bin",
      vocab_size=cfg_arm_a.vocab_size,
      seq_len=cfg_arm_a.seq_len,
      bin_path=VAL_BIN_PATH,
      token_dtype=TOKEN_DTYPE,
      seed=SEED + 1000,
  )
else:
  _val_pipe = MixedDataPipeline.from_config(
      mode=DATA_MODE,
      vocab_size=cfg_arm_a.vocab_size,
      seq_len=cfg_arm_a.seq_len,
      data_mix=DATA_MIX,
      bin_path=TRAIN_BIN_PATH if DATA_MODE == "bin" else None,
      token_dtype=TOKEN_DTYPE,
      hf_name=HF_DATASET_NAME,
      hf_config=HF_DATASET_CONFIG,
      hf_split=HF_DATASET_SPLIT,
      hf_text_field=HF_TEXT_FIELD,
      seed=SEED + 1000,
  )

fixed_val_batches = []
for _ in range(EVAL_STEPS):
  vx_np, vy_np = _val_pipe.sample_batch(1, global_batch)
  fixed_val_batches.append((vx_np[0], vy_np[0]))

if VAL_BIN_PATH is None and DATA_MODE in ("mix", "hf_stream"):
  _val_skip_per_source = _val_pipe.seqs_per_source
_val_pipe.close()
del _val_pipe

_stage2_start_step = (
    compute_stage2_start_step(
        train_cfg.total_steps, train_cfg.warmup_steps, train_cfg.decay_steps
    )
    if (ENABLE_WSD_STAGE2_MIX and DATA_MODE == "mix")
    else None
)

print(
    f"Prepared fixed held-out NTP validation set: {len(fixed_val_batches)} batches x "
    f"{global_batch} seqs x {cfg_arm_a.seq_len} tok = "
    f"{len(fixed_val_batches) * global_batch * cfg_arm_a.seq_len:,} tokens"
    + (f" (skipping {_val_skip_per_source} val seqs/source on train streams)." if _val_skip_per_source else "."),
    flush=True,
)


def make_arm_train_stream() -> MixedDataPipeline:
  """Create a fresh, identically seeded training stream for each A/B arm."""
  return MixedDataPipeline.from_config(
      mode=DATA_MODE,
      vocab_size=cfg_arm_a.vocab_size,
      seq_len=cfg_arm_a.seq_len,
      data_mix=DATA_MIX,
      bin_path=TRAIN_BIN_PATH if DATA_MODE == "bin" else None,
      token_dtype=TOKEN_DTYPE,
      hf_name=HF_DATASET_NAME,
      hf_config=HF_DATASET_CONFIG,
      hf_split=HF_DATASET_SPLIT,
      hf_text_field=HF_TEXT_FIELD,
      seed=SEED,
      stage2_start_step=_stage2_start_step,
      skip_seqs_per_source=_val_skip_per_source,
  )
'''


CELL_AB_RUNNER = '''\
# =============================================================================
# CELL 11: Execute Arm A (Baseline NTP) & Arm B (NTP + MTP-1) Sequentially
# =============================================================================
def run_arm(
    arm_tag: str,
    arm_label: str,
    model_cfg: YAMConfig,
    tcfg: TrainConfig,
) -> dict[str, Any]:
  """Train one A/B arm from scratch on identical seed & data, then release TPU HBM."""
  print("\\n" + "=" * 78, flush=True)
  print(f"STARTING {arm_label}", flush=True)
  print("=" * 78, flush=True)

  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  eval_batch_sharding = NamedSharding(mesh, P("data", None))

  state, optimizer, state_shardings = init_train_state(model_cfg, tcfg, mesh)
  step, params, opt_state = state.step, state.params, state.opt_state
  print_tpu_hbm(f"{arm_tag} after init")

  train_step = make_train_step(model_cfg, tcfg, optimizer, mesh, state_shardings)
  eval_step = make_eval_step(model_cfg, mesh, state_shardings[1])

  def _eval_ntp() -> float:
    losses = []
    for vx_np, vy_np in fixed_val_batches:
      vx = jax.device_put(vx_np, eval_batch_sharding)
      vy = jax.device_put(vy_np, eval_batch_sharding)
      losses.append(float(eval_step(params, vx, vy)))
    return float(np.mean(losses))

  # Step-0 NTP validation (verifies both arms start from identical shared backbone weights!)
  val0 = _eval_ntp()
  print(f"[{arm_tag}] step      0 | val_ntp_loss {val0:.5f} | val_ppl {math.exp(min(val0, 20.0)):.2f}", flush=True)

  stream = make_arm_train_stream()
  print(
      f"[{arm_tag}] Data stream (DATA_MODE={DATA_MODE}, prefetch={PREFETCH_BATCHES}): "
      f"{stream.describe()}",
      flush=True,
  )
  hist: dict[str, list[float]] = {
      "step": [],
      "elapsed_min": [],
      "ntp_loss": [],
      "mtp_loss": [],
      "total_loss": [],
      "grad_norm": [],
      "kv_grad_ratio": [],
      "tok_s": [],
      "val_step": [0],
      "val_elapsed_min": [0.0],
      "val_ntp_loss": [val0],
  }

  arm_t0 = time.perf_counter()
  t0 = arm_t0
  steps_since_t0 = 0
  steady_tok_s: list[float] = []
  steps_done = 0

  with PrefetchDataLoader(
      stream,
      tcfg.grad_accum_steps,
      global_batch,
      start_step=0,
      total_steps=tcfg.total_steps,
      prefetch_batches=PREFETCH_BATCHES,
  ) as loader:
    for step_i in range(1, tcfg.total_steps + 1):
      x_np, y_np = loader.next_batch(step=step_i)
      x = jax.device_put(x_np, batch_sharding)
      y = jax.device_put(y_np, batch_sharding)

      step, params, opt_state, metrics = train_step(step, params, opt_state, x, y)
      steps_done = step_i
      steps_since_t0 += 1

      is_first = step_i == 1
      if is_first or step_i % tcfg.log_every == 0 or step_i == tcfg.total_steps:
        jax.block_until_ready(metrics["ntp_loss"])
        now = time.perf_counter()
        dt = now - t0
        elapsed_min = (now - arm_t0) / 60.0
        n_win = max(steps_since_t0, 1)
        tok_s = (tokens_per_step * n_win) / max(dt, 1e-6)
        if not is_first:
          steady_tok_s.append(tok_s)

        ntp_v = float(metrics["ntp_loss"])
        mtp_v = float(metrics["mtp_loss"])
        tot_v = float(metrics["loss"])
        gnorm_v = float(metrics["grad_norm"])
        kv_r = float(metrics["kv_grad_ratio"])

        hist["step"].append(step_i)
        hist["elapsed_min"].append(elapsed_min)
        hist["ntp_loss"].append(ntp_v)
        hist["mtp_loss"].append(mtp_v)
        hist["total_loss"].append(tot_v)
        hist["grad_norm"].append(gnorm_v)
        hist["kv_grad_ratio"].append(kv_r)
        hist["tok_s"].append(tok_s)

        mtp_str = f" | mtp {mtp_v:.4f}" if model_cfg.use_mtp else ""
        suffix = " (incl. JIT)" if is_first else ""
        print(
            f"[{arm_tag}] step {step_i:6d}/{tcfg.total_steps} | ntp {ntp_v:.4f}{mtp_str} | "
            f"gnorm {gnorm_v:.3f} | kv_g0/gL {kv_r:.3f} | {tok_s:,.0f} tok/s | "
            f"{elapsed_min:.2f}m{suffix}",
            flush=True,
        )
        if is_first:
          print_tpu_hbm(f"{arm_tag} after step 1")
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if EVAL_EVERY > 0 and step_i % EVAL_EVERY == 0:
        vloss = _eval_ntp()
        v_min = (time.perf_counter() - arm_t0) / 60.0
        hist["val_step"].append(step_i)
        hist["val_elapsed_min"].append(v_min)
        hist["val_ntp_loss"].append(vloss)
        print(
            f"  [{arm_tag} eval @ step {step_i}] val_ntp_loss={vloss:.4f} | "
            f"val_ppl={math.exp(min(vloss, 20.0)):.2f}",
            flush=True,
        )
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if tcfg.max_session_minutes is not None:
        elapsed_min = (time.perf_counter() - arm_t0) / 60.0
        if elapsed_min >= tcfg.max_session_minutes:
          print(
              f"[{arm_tag}] Reached MAX_ARM_MINUTES ({elapsed_min:.1f}m >= {tcfg.max_session_minutes:.1f}m) "
              f"at step {step_i}; finishing arm cleanly.",
              flush=True,
          )
          break

  # Always evaluate on the exact final step if not just evaluated
  if hist["val_step"][-1] != steps_done:
    vloss_final = _eval_ntp()
    v_min_final = (time.perf_counter() - arm_t0) / 60.0
    hist["val_step"].append(steps_done)
    hist["val_elapsed_min"].append(v_min_final)
    hist["val_ntp_loss"].append(vloss_final)
    print(
        f"  [{arm_tag} FINAL eval @ step {steps_done}] val_ntp_loss={vloss_final:.4f} | "
        f"val_ppl={math.exp(min(vloss_final, 20.0)):.2f}",
        flush=True,
    )

  total_elapsed_min = (time.perf_counter() - arm_t0) / 60.0

  ckpt_path_str = None
  if SAVE_FINAL_CKPTS:
    saved = save_checkpoint(OUT_DIR, arm_tag, steps_done, params, opt_state)
    ckpt_path_str = str(saved)
    print(f"[{arm_tag}] Saved final checkpoint -> {saved}", flush=True)

  # Explicitly free TPU HBM before starting the next arm!
  stream.close()
  del state, params, opt_state, optimizer, train_step, eval_step, stream
  gc.collect()
  jax.clear_caches()
  print_tpu_hbm(f"{arm_tag} after cleanup")

  return {
      "tag": arm_tag,
      "label": arm_label,
      "use_mtp": model_cfg.use_mtp,
      "use_soft_mtp": model_cfg.use_soft_mtp,
      "mtp_kv_share": model_cfg.mtp_kv_share,
      "mtp_loss_weight": model_cfg.mtp_loss_weight,
      "steps_done": steps_done,
      "tokens_seen": steps_done * tokens_per_step,
      "total_elapsed_min": total_elapsed_min,
      "steady_tok_s": float(np.median(steady_tok_s)) if steady_tok_s else float(hist["tok_s"][-1]),
      "val_ntp_step0": float(hist["val_ntp_loss"][0]),
      "val_ntp_final": float(hist["val_ntp_loss"][-1]),
      "val_ntp_best": float(min(hist["val_ntp_loss"])),
      "train_ntp_tail": float(np.mean(hist["ntp_loss"][-max(1, len(hist["ntp_loss"]) // 5) :])),
      "mtp_loss_final": float(hist["mtp_loss"][-1]) if hist["mtp_loss"] else 0.0,
      "kv_ratio_mean": float(np.mean(hist["kv_grad_ratio"])),
      "kv_ratio_max": float(np.max(hist["kv_grad_ratio"])),
      "ckpt_path": ckpt_path_str,
      "history": hist,
  }


res_a = run_arm("arm_a_ntp", "Arm A — Baseline YAM (Pure NTP)", cfg_arm_a, train_cfg)
res_b = run_arm("arm_b_mtp1", ARM_B_LABEL, cfg_arm_b, train_cfg)
'''


CELL_AB_REPORT = '''\
# =============================================================================
# CELL 12: A/B Verdict Table, Matched-Wall-Clock Analysis, Plots & JSON Export
# =============================================================================
def _interp_at_time(times: list[float], vals: list[float], target_t: float) -> float:
  return float(np.interp(target_t, np.asarray(times, dtype=np.float64), np.asarray(vals, dtype=np.float64)))

step0_diff = abs(res_b["val_ntp_step0"] - res_a["val_ntp_step0"])
delta_val_final = res_b["val_ntp_final"] - res_a["val_ntp_final"]
delta_val_best = res_b["val_ntp_best"] - res_a["val_ntp_best"]
ppl_a = math.exp(min(res_a["val_ntp_final"], 20.0))
ppl_b = math.exp(min(res_b["val_ntp_final"], 20.0))
delta_ppl = ppl_b - ppl_a

# Matched wall-clock comparison at the shorter arm's total elapsed time
t_common = min(res_a["total_elapsed_min"], res_b["total_elapsed_min"])
val_a_at_t = _interp_at_time(res_a["history"]["val_elapsed_min"], res_a["history"]["val_ntp_loss"], t_common)
val_b_at_t = _interp_at_time(res_b["history"]["val_elapsed_min"], res_b["history"]["val_ntp_loss"], t_common)
delta_val_wallclock = val_b_at_t - val_a_at_t

speed_overhead_pct = 100.0 * (res_a["steady_tok_s"] / max(res_b["steady_tok_s"], 1e-6) - 1.0)

# Clear decision verdict
if delta_val_final < -0.005 and delta_val_wallclock < -0.005:
  verdict = f"WIN: {_mtp_mode_str} improves NTP validation loss on BOTH matched-step AND matched-wall-clock."
elif delta_val_final < -0.005 and delta_val_wallclock >= -0.005:
  verdict = f"MIXED: {_mtp_mode_str} improves per-step NTP loss, but step-time overhead offsets it on matched-wall-clock."
elif abs(delta_val_final) <= 0.005:
  verdict = "NEUTRAL: Within noise (+/-0.005 nats) — keep pure NTP for faster Kaggle throughput."
else:
  verdict = "REGRESSION: Baseline pure NTP wins — keep MTP-1 disabled and add a post-hoc drafter later."

print("\\n" + "#" * 80)
print(f"  YAM PARALLEL MTP-1 A/B TEST RESULTS ({_mtp_mode_str})")
print("#" * 80)
print(
    f"  Preset / Data          : {_active_preset} | DATA_MODE={DATA_MODE} | "
    f"lambda={MTP_LOSS_WEIGHT} | soft={USE_SOFT_MTP} | kv_share={MTP_KV_SHARE}"
)
print(f"  Step-0 Parity Check    : |ArmB - ArmA| = {step0_diff:.2e} (should be ~0)")
print("-" * 80)
print(f"  {'Metric':32s} | {'Arm A (NTP)':>14s} | {'Arm B (MTP-1)':>14s} | {'Delta (B-A)':>12s}")
print("-" * 80)
print(f"  {'Steps completed':32s} | {res_a['steps_done']:>14,d} | {res_b['steps_done']:>14,d} | {res_b['steps_done']-res_a['steps_done']:>+12,d}")
print(f"  {'Tokens seen':32s} | {res_a['tokens_seen']:>14,d} | {res_b['tokens_seen']:>14,d} | {res_b['tokens_seen']-res_a['tokens_seen']:>+12,d}")
print(f"  {'Final val NTP loss (nats)':32s} | {res_a['val_ntp_final']:>14.4f} | {res_b['val_ntp_final']:>14.4f} | {delta_val_final:>+12.4f}")
print(f"  {'Best  val NTP loss (nats)':32s} | {res_a['val_ntp_best']:>14.4f} | {res_b['val_ntp_best']:>14.4f} | {delta_val_best:>+12.4f}")
print(f"  {'Final val NTP PPL':32s} | {ppl_a:>14.2f} | {ppl_b:>14.2f} | {delta_ppl:>+12.2f}")
print(f"  {f'Val NTP @ {t_common:.2f}m (matched time)':32s} | {val_a_at_t:>14.4f} | {val_b_at_t:>14.4f} | {delta_val_wallclock:>+12.4f}")
print(f"  {'Train NTP tail avg (last 20%)':32s} | {res_a['train_ntp_tail']:>14.4f} | {res_b['train_ntp_tail']:>14.4f} | {res_b['train_ntp_tail']-res_a['train_ntp_tail']:>+12.4f}")
print(f"  {'Steady-state throughput (tok/s)':32s} | {res_a['steady_tok_s']:>14,.0f} | {res_b['steady_tok_s']:>14,.0f} | {speed_overhead_pct:>+11.1f}% time")
print(f"  {'Total arm wall-clock (min)':32s} | {res_a['total_elapsed_min']:>14.2f} | {res_b['total_elapsed_min']:>14.2f} | {res_b['total_elapsed_min']-res_a['total_elapsed_min']:>+12.2f}")
print(f"  {'Recurrence kv_g0/gL (mean/max)':32s} | {res_a['kv_ratio_mean']:>6.2f}/{res_a['kv_ratio_max']:<7.2f} | {res_b['kv_ratio_mean']:>6.2f}/{res_b['kv_ratio_max']:<7.2f} |")
print(f"  {'Arm B final aux MTP-1 loss':32s} | {'n/a':>14s} | {res_b['mtp_loss_final']:>14.4f} |")
print("-" * 80)
print(f"  VERDICT: {verdict}")
print("#" * 80)

ab_summary = {
    "preset": _active_preset,
    "data_mode": DATA_MODE,
    "data_mix": DATA_MIX if DATA_MODE == "mix" else None,
    "prefetch_batches": PREFETCH_BATCHES,
    "mtp_loss_weight": MTP_LOSS_WEIGHT,
    "use_soft_mtp": USE_SOFT_MTP,
    "mtp_kv_share": MTP_KV_SHARE,
    "step0_val_diff": step0_diff,
    "delta_val_ntp_final": delta_val_final,
    "delta_val_ntp_best": delta_val_best,
    "delta_val_ntp_matched_wallclock": delta_val_wallclock,
    "matched_wallclock_min": t_common,
    "step_time_overhead_pct": speed_overhead_pct,
    "verdict": verdict,
    "arm_a": res_a,
    "arm_b": res_b,
}

try:
  _out_json = Path(OUT_DIR) / "ab_results.json"
  _out_json.parent.mkdir(parents=True, exist_ok=True)
  _out_json.write_text(json.dumps(ab_summary, indent=2), encoding="utf-8")
  print(f"Saved full A/B metrics -> {_out_json}")
except Exception as _e:
  print(f"Note: could not write ab_results.json ({_e})")

# 2x2 A/B Visual Dashboard
try:
  import matplotlib.pyplot as plt

  ha, hb = res_a["history"], res_b["history"]
  fig, axes = plt.subplots(2, 2, figsize=(13, 8))

  # 1. NTP Loss vs Step
  axes[0, 0].plot(ha["step"], ha["ntp_loss"], alpha=0.45, color="tab:blue", label="Arm A train NTP")
  axes[0, 0].plot(hb["step"], hb["ntp_loss"], alpha=0.45, color="tab:orange", label="Arm B train NTP")
  axes[0, 0].plot(ha["val_step"], ha["val_ntp_loss"], "o-", color="tab:blue", lw=2, label="Arm A val NTP")
  axes[0, 0].plot(hb["val_step"], hb["val_ntp_loss"], "s-", color="tab:orange", lw=2, label="Arm B val NTP")
  axes[0, 0].set_title("NTP Loss vs. Step (Lower = Better)")
  axes[0, 0].set_xlabel("Step")
  axes[0, 0].set_ylabel("Cross-Entropy (nats)")
  axes[0, 0].legend()
  axes[0, 0].grid(True, alpha=0.3)

  # 2. NTP Loss vs Wall-Clock Minutes
  axes[0, 1].plot(ha["val_elapsed_min"], ha["val_ntp_loss"], "o-", color="tab:blue", lw=2, label="Arm A val NTP")
  axes[0, 1].plot(hb["val_elapsed_min"], hb["val_ntp_loss"], "s-", color="tab:orange", lw=2, label="Arm B val NTP")
  axes[0, 1].axvline(t_common, color="gray", ls="--", alpha=0.6, label=f"Matched time ({t_common:.2f}m)")
  axes[0, 1].set_title("Compute-Efficiency: Val NTP Loss vs. Wall-Clock")
  axes[0, 1].set_xlabel("Elapsed Minutes")
  axes[0, 1].set_ylabel("Val NTP Loss (nats)")
  axes[0, 1].legend()
  axes[0, 1].grid(True, alpha=0.3)

  # 3. Recurrence Stability kv_g0/gL
  axes[1, 0].plot(ha["step"], ha["kv_grad_ratio"], color="tab:blue", label="Arm A (NTP)")
  axes[1, 0].plot(hb["step"], hb["kv_grad_ratio"], color="tab:orange", label=f"Arm B ({_mtp_mode_str})")
  axes[1, 0].set_title("Recurrence Stability: ||dKV_chunk0|| / ||dKV_chunk(M-2)||")
  axes[1, 0].set_xlabel("Step")
  axes[1, 0].set_ylabel("Gradient Norm Ratio")
  axes[1, 0].legend()
  axes[1, 0].grid(True, alpha=0.3)

  # 4. Arm B Aux MTP-1 Loss (t+2) & Throughput
  axes[1, 1].plot(hb["step"], hb["mtp_loss"], color="tab:green", lw=2, label="Arm B aux MTP-1 (t+2)")
  axes[1, 1].plot(hb["step"], hb["ntp_loss"], color="tab:orange", ls="--", alpha=0.7, label="Arm B NTP (t+1)")
  axes[1, 1].set_title(f"Arm B {_mtp_mode_str} (Overhead: {speed_overhead_pct:+.1f}% step time)")
  axes[1, 1].set_xlabel("Step")
  axes[1, 1].set_ylabel("Cross-Entropy (nats)")
  axes[1, 1].legend()
  axes[1, 1].grid(True, alpha=0.3)

  plt.tight_layout()
  plt.show()
except Exception:
  pass
'''


def build_mtp_ab_notebook() -> dict:
  config_body = _strip_yam_imports((YAM_DIR / "config.py").read_text())
  nn_ops_body = _strip_yam_imports((YAM_DIR / "nn_ops.py").read_text())
  tn_gram_body = _strip_yam_imports((YAM_DIR / "tn_gram.py").read_text())
  tpa_kv_body = _strip_yam_imports((YAM_DIR / "tpa_kv.py").read_text())
  attention_body = _strip_yam_imports((YAM_DIR / "attention.py").read_text())
  mamba3_body = _strip_yam_imports((YAM_DIR / "mamba3.py").read_text())
  model_body = _strip_yam_imports((YAM_DIR / "model.py").read_text())
  optim_body = _strip_yam_imports((YAM_DIR / "optim.py").read_text())
  train_body = _strip_yam_imports((YAM_DIR / "train.py").read_text())
  data_body = _strip_yam_imports((YAM_DIR / "data.py").read_text())

  cells = [
      # Literal FIRST cell: all A/B hyperparameters!
      _code_cell(CELL_0_AB_HYPERPARAMS, "cell-01-ab-hyperparams"),
      _md_cell(
          "## Yet Another Model (YAM) — Single-Run Parallel Soft-MTP + KVShare A/B Test (Kaggle TPU v5e-8)\n\n"
          "Hit **Run All** after editing **Cell 1** above. This self-contained notebook executes both arms "
          "back-to-back with identical shared-backbone initialization (hybrid **Mamba-3 MIMO** Layer 0 per block + "
          "Joint-Softmax GQA + Unified TPA KV), identical token batches (via the unified "
          "HF Hub + Kaggle Hub `DATA_MODE = \"mix\"` streaming pipeline with WSD Stage-2 annealing & deterministic "
          "1-thread background prefetching), and identical zero-leakage held-out NTP validation batches:\n"
          "- **Arm A:** Baseline YAM (pure Next-Token Prediction)\n"
          "- **Arm B:** YAM + single parallel **MTP-1** head attached after Block `N-1` (outside the recurrent scan), "
          "combining **GLM-5.2 KVShare** (reuses Layer `L-1`'s local SWA-128 + unified global TPA KV for full `[0, t]` "
          "context with zero extra KV cache) and **Soft-MTP** (`arXiv:2610.38331v2` straight-through KL gradient-recovery "
          "routing, both toggleable in Cell 1)\n\n"
          "At completion, **Cell 12** reports matched-step & matched-wall-clock NTP validation loss/PPL, "
          "throughput overhead, `kv_g0/gL` recurrence stability, a 2×2 plot dashboard, and `ab_results.json`.",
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
          "# CELL 6: Joint-Softmax GQA, KVShare Query Attention & FlashTPA Decode\n"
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
          "# CELL 7: YAMModel, Chunked Linear CE, Parallel MTP-1 Head & Custom VJP Scan\n"
          "# =============================================================================\n"
          + model_body,
          "cell-07-model",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 8: Muon+AdamW Optimizer, shard_map ZeRO-1, Eval & Orbax Checkpointing\n"
          "# =============================================================================\n"
          + optim_body
          + "\n\n"
          + train_body
          + "\n\n"
          + CELL_CKPT_HELPERS,
          "cell-08-optim-train",
      ),
      _code_cell(CELL_AB_INSPECT, "cell-09-ab-inspect"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 10: Unified HF Hub + Kaggle Hub Streaming Mixer & Held-Out Validation\n"
          "# =============================================================================\n"
          + data_body
          + "\n\n"
          + CELL_AB_DATA_INIT,
          "cell-10-ab-data",
      ),
      _code_cell(CELL_AB_RUNNER, "cell-11-ab-runner"),
      _code_cell(CELL_AB_REPORT, "cell-12-ab-report"),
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
  nb = build_mtp_ab_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote self-contained Kaggle MTP-1 A/B notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
