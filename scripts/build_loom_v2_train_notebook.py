"""Build the self-contained Kaggle TPU v5e-8 2-Pass Looped Loom-YAM v2 Training Notebook.

Designed to pair seamlessly with `notebooks/yam_loom_v2_cpu_prep_kaggle.ipynb`:
  - Default architecture: 2-pass vertically looped `small_150m`
    (`trunk_block_schedule = (0, 1, 2, 1, 2)` -> 12 physical / 18 effective layers,
    ~79.5M non-embed backbone / ~96.3M total incl. untied `V_out = 16,384` `lm_head` & `embed`,
    `fused_full` FFN->M, `loom_d_k = 32`, Mamba-3 MIMO `P=128`, M -> TPA-KV,
    Layer-2 two-branch External Engram).
  - Auto-discovers one or more `qwen4_donor_manifest.json` files under `/kaggle/input`
    (supporting both single-dataset and split weights + pre-tokenized `.bin` datasets).
  - Keeps frozen Qwen4 grouped-NF4 Engram (~10.13 GiB) and FP16 `embed_tokens` (~0.95 GiB)
    strictly in CPU host RAM (0 GiB TPU HBM!), streamed via a multi-threaded background CPU
    prefetcher (`LoomDonorPrefetchLoader`) overlapped with TPU v5e-8 execution.
  - Full multi-session safety stack: `.jax_cache` restore, weekly TPU quota guard,
    `LoomYAMConfig`-safe Orbax auto-resume, SVD `lm_head` warm-start, held-out val eval,
    dashboard plots, and greedy generation sanity check.

Usage:
  python scripts/build_loom_v2_train_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v2_train_kaggle_tpu_v5e8.ipynb"


def _strip_yam_imports(src: str) -> str:
  """Remove `from yam...` and `from __future__ import annotations` from inlined modules."""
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
  return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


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


CELL_01_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: LOOM-YAM v2 (2-PASS LOOPED) TRAINING CONFIG (Edit ONLY this cell!)
# =============================================================================
# 2-Pass Vertically Looped Loom-YAM v2 (`small_150m`, V_out = 16,384 pruned Qwen4
# lm_head, `fused_full` FFN -> M, native weight sharing over trunk blocks 1 & 2):
#   - Physical layers  : 12 (Blocks 0, 1, 2 in trunk + Block 3 parallel Coda)
#   - Effective layers : 18 via `TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)`
#   - Parameters       : ~79.5M non-embed backbone (~96.3M total incl. untied 16k embed & lm_head)
#                        -> Chinchilla ~1.59B tokens (6,000 steps @ 262k tok/step = 1.57B tok!)
#   - Frozen Qwen4 NF4 (g=32) Engram (~10.13 GiB) + FP16 embed_tokens (~0.95 GiB) stay in CPU host RAM (0 GiB HBM!)

# Preset:
#   "small_150m" -> 2-pass looped 12->18L (~79.5M non-embed / ~96.3M total; ~6,000-step Chinchilla run on v5e-8)
#   "full_400m"  -> 24L unlooped (~380M non-embed; multi-session TPU v5e-8)
#   "tiny"       -> ~0.8M 2-pass looped (<15s CPU/GPU/TPU smoke check)
#   "custom"     -> uses raw values below untouched
MODEL_PRESET = "small_150m"
QUICK_TINY_TEST = False

# --- 1. Architecture (2-Pass Looped Loom-YAM v2) ---
VOCAB_SIZE = 16_384             # Pruned Qwen4 BPE output vocab (auto-synced to donor manifest if mounted)
SEQ_LEN = 2048                  # 16 chunks of CHUNK_SIZE = 128
CHUNK_SIZE = 128

D_MODEL = 512
N_LAYERS = 12
N_BLOCKS = 4                    # 4 physical blocks x 3 layers (1 Mamba-3 + 2 Loom-Attn)
DROP_LAST_BLOCK_FROM_KV = True  # Blocks 0..2 write global TPA KV; Block 3 is parallel Coda
TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)  # Native weight-shared 2-pass loop (12 physical -> 18 effective layers!)

LOOM_D_K = 32                   # Matrix memory M [B, W, 32, 128] (0% TPU padding)
LOOM_CTRL_RANK = 256            # Shared per-layer control bottleneck D_r
LOOM_DYN_GATE_INIT_BIAS = -3.0
LOOM_MSHIFT_AT_BLOCK_START = True

USE_MAMBA3_FIRST_LAYER = True
MAMBA3_D_STATE = 64
MAMBA3_EXPAND = 2
MAMBA3_HEADDIM = 128            # Matches head_dim == 128 -> writes straight into M!
MAMBA3_NGROUPS = 1
MAMBA3_MIMO_RANK = 4
MAMBA3_ROPE_FRACTION = 0.5
MAMBA3_CHUNK_SIZE = 32
MAMBA3_OUTPROJ_NORM = True

N_HEADS = 8
N_KV_HEADS = 2
HEAD_DIM = 128
ROPE_FRACTION = 0.25
ROPE_THETA = 10_000.0
KV_CONV_KERNEL = 4

D_FF = 1536
FFN_M_MODE = "fused_full"       # Kronecker abandoned (17% slower on smoke run)
FFN_M_WRITES = 8
FFN_ACT_CAP = 0.0

TPA_RANK_K = 4
TPA_RANK_V = 4
KV_HOP_GAMMA = 1.0

# External Qwen4 Donor Interfaces (0 GiB HBM for frozen donor tables!)
USE_EXTERNAL_ENGRAM = True      # Layer-2 two-branch [2+3-gram] + [2-gram] noise-aware gate
EXTERNAL_ENGRAM_LAYER = 2
EXTERNAL_ENGRAM_DIM_23 = 2048   # 16 heads x 128 (auto-synced if donor manifest mounted)
EXTERNAL_ENGRAM_DIM_2 = 1024    # 8 bigram heads x 128 (auto-synced; sliced on TPU from engram_23!)
EXTERNAL_ENGRAM_M_WRITES = 4
EXTERNAL_ENGRAM_CONV_KERNEL = 4
DONOR_EMBED_DIM = 2048          # Zero-init residual adapter from CPU-gathered donor embed_tokens (0 if no donor)
TIE_EMBEDDINGS = False          # Untied so pruned 16k lm_head can use Qwen4 SVD-512 warm-start
WARMSTART_LM_HEAD_FROM_SVD = True

# Compute dtype: "auto" -> bfloat16 (TPU/Ampere+), float16 (T4x2), float32 (CPU)
DTYPE = "auto"

# --- 2. Training & Optimizer (Muon + AdamW) ---
# On TPU v5e-8 (8 chips): B/dev=8 x accum=2 = 128 seqs/step = 262,144 tok/step
#   5,000 steps = 1.31B tok | 6,000 steps = 1.57B tok (~Chinchilla for 79.5M backbone) | 7,600 steps = 2.0B tok
BATCH_PER_DEV = 8
GRAD_ACCUM = 2
TOTAL_STEPS = 6_000
WARMUP_STEPS = 200
DECAY_STEPS = 600

MUON_LR = 1.5e-3
ADAMW_LR = 4e-4
TN_GRAM_LR = 1e-3
MIN_LR_RATIO = 0.1
MUON_WEIGHT_DECAY = 0.01
ADAMW_WEIGHT_DECAY = 0.01
MUON_CONSISTENT_RMS = 0.2
GRAD_CLIP_NORM = 1.0
SEED = 42

# --- 3. Donor Dataset Discovery, Data Mode & Background CPU Prefetcher ---
# Attach the Dataset(s) exported by `yam_loom_v2_cpu_prep_kaggle.ipynb` under `/kaggle/input/`.
# Supports BOTH a single combined dataset OR split (weights dataset + pretokenized `.bin` dataset)!
DONOR_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/qwen4_donor_16k",
)
AUTO_SYNC_VOCAB_FROM_DONOR = True
PRELOAD_DONOR_TO_RAM = "auto"   # "auto" copies ~11 GiB Engram+Embed from /kaggle/input FUSE into RAM when MemAvailable >= 32 GiB

# DATA_MODE:
#   "auto"         -> uses pre-tokenized `.bin` from donor manifest if mounted, else live "mix" (or "synthetic" in tiny)
#   "pretokenized" -> flat uint16/int32 `.bin` files produced by Notebook 1
#   "mix"          -> live HF streaming + parallel two-pass OverTokenizer inside background CPU prefetcher
#   "synthetic"    -> zero-network synthetic tokens (benchmark / smoke check)
DATA_MODE = "auto"
PREFETCH_BATCHES = 4            # Background CPU queue depth (overlaps disk/stream + 4-bit dequant with TPU!)
OVERTOK_WORKERS = 4             # Thread workers for parallel OverTokenizer in live "mix" mode
GATHER_WORKERS = 0              # Thread workers for CPU donor/Engram gather+dequant (0 = auto: min(max(OVERTOK_WORKERS, 8), cpu_count))
ENABLE_WSD_STAGE2_MIX = True
HF_TOKEN = None

DATA_MIX = [
    {"name": "climbmix",   "weight": 0.55, "stage2_weight": 0.20, "repo": "karpathy/climbmix-400b-shuffle", "config": None,             "split": "train", "text_field": "text"},
    {"name": "code",       "weight": 0.20, "stage2_weight": 0.30, "repo": "codeparrot/codeparrot-clean",     "config": None,             "split": "train", "text_field": "content"},
    {"name": "finemath",   "weight": 0.15, "stage2_weight": 0.30, "repo": "HuggingFaceTB/finemath",          "config": "finemath-3plus", "split": "train", "text_field": "text"},
    {"name": "cosmopedia", "weight": 0.10, "stage2_weight": 0.20, "repo": "HuggingFaceTB/smollm-corpus",     "config": "cosmopedia-v2",  "split": "train", "text_field": "text"},
]

# --- 4. Logging, Eval, Orbax Checkpointing, Quota Guard & Generation ---
LOG_EVERY = 10
EVAL_EVERY = 250                # Runs when pre-tokenized val `.bin` is mounted
EVAL_STEPS = 10

CKPT_DIR = "/kaggle/working/checkpoints/loom_v2_loop2_16k"
CKPT_EVERY = 500                # Set 0 to disable periodic checkpointing
KEEP_LAST_N_CKPTS = 2           # Prunes older step_* dirs (keeps /kaggle/working < 20 GiB)
SAVE_FINAL_CKPT = True

RESUME_CKPT_PATH = None         # Optional explicit path; overrides auto-discovery
AUTO_RESUME_LATEST = True       # Auto-resume newest arch-compatible checkpoint across CKPT_SEARCH_DIRS
CKPT_SEARCH_DIRS = (
    "/kaggle/working/checkpoints",
    "/kaggle/input",
)
LOAD_WEIGHTS_ONLY = False       # True = fresh optimizer & step=0 (Stage-2 / SFT handoff)

MAX_SESSION_MINUTES = 480.0     # 8h safety cutoff before Kaggle's 9h TPU cap (None = off)
REMAINING_QUOTA_HOURS = None    # Enter remaining weekly Kaggle TPU quota in hours (None = ignore)
QUOTA_SAFETY_MARGIN_HOURS = 1.0 # Stop & checkpoint cleanly this many hours before weekly quota hits 0

RUN_GEN_SANITY_CHECK = True
GEN_PROMPTS = [
    "def fibonacci(n):\\n",
    "The recurrent transformer architecture ",
]
GEN_MAX_NEW_TOKENS = 32
AUTO_INSTALL_DEPS = True

# Apply scaling-ladder preset overrides
_VALID_PRESETS = ("tiny", "small_150m", "full_400m", "custom")
_active_preset = "tiny" if QUICK_TINY_TEST else MODEL_PRESET
if _active_preset not in _VALID_PRESETS:
  raise ValueError(f"Unknown MODEL_PRESET={_active_preset!r}; expected one of {_VALID_PRESETS}")
if _active_preset == "tiny":
  VOCAB_SIZE = 320
  SEQ_LEN = 32
  CHUNK_SIZE = 8
  D_MODEL = 64
  N_LAYERS = 12
  N_BLOCKS = 4
  TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)
  LOOM_D_K = 16
  LOOM_CTRL_RANK = 32
  MAMBA3_D_STATE = 16
  MAMBA3_HEADDIM = 16
  MAMBA3_CHUNK_SIZE = 4
  N_HEADS = 4
  N_KV_HEADS = 2
  HEAD_DIM = 16
  D_FF = 128
  TPA_RANK_K = 4
  TPA_RANK_V = 4
  EXTERNAL_ENGRAM_DIM_23 = 256
  EXTERNAL_ENGRAM_DIM_2 = 128
  DONOR_EMBED_DIM = 32
  BATCH_PER_DEV = 2
  GRAD_ACCUM = 1
  TOTAL_STEPS = 3
  WARMUP_STEPS = 1
  DECAY_STEPS = 1
  PREFETCH_BATCHES = 2
  OVERTOK_WORKERS = 1
  GATHER_WORKERS = 1
  LOG_EVERY = 1
  EVAL_EVERY = 2
  EVAL_STEPS = 2
  CKPT_EVERY = 0
  SAVE_FINAL_CKPT = False
  AUTO_RESUME_LATEST = False
  MAX_SESSION_MINUTES = None
  REMAINING_QUOTA_HOURS = None
  GEN_MAX_NEW_TOKENS = 8
elif _active_preset == "full_400m":
  D_MODEL = 1024
  N_LAYERS = 24
  N_BLOCKS = 8
  TRUNK_BLOCK_SCHEDULE = ()
  LOOM_D_K = 32
  LOOM_CTRL_RANK = 256
  N_HEADS = 16
  N_KV_HEADS = 4
  HEAD_DIM = 128
  D_FF = 2560
  TPA_RANK_K = 8
  TPA_RANK_V = 8
  BATCH_PER_DEV = 4
  GRAD_ACCUM = 4
  TOTAL_STEPS = 10_000
  WARMUP_STEPS = 300
  DECAY_STEPS = 1_000
  CKPT_DIR = "/kaggle/working/checkpoints/loom_v2_400m_16k"
'''


CELL_02_ENV = '''\
# =============================================================================
# CELL 2: Environment, TPU/CUDA Auto-Detection & Helper Utilities
# =============================================================================
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial
import gc
import inspect
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Literal, NamedTuple, Sequence

_SESSION_START_T0 = time.perf_counter()

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import flax
import flax.linen as nn
import optax

if not HF_TOKEN:
  HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not HF_TOKEN:
  try:
    from kaggle_secrets import UserSecretsClient
    _ksc = UserSecretsClient()
    for _secret_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "hf_token"):
      try:
        _val = _ksc.get_secret(_secret_name)
        if _val:
          HF_TOKEN = _val
          break
      except Exception:
        pass
  except Exception:
    pass
if HF_TOKEN:
  HF_TOKEN = str(HF_TOKEN).strip()
  os.environ["HF_TOKEN"] = HF_TOKEN
  os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
  print("[hf] HF_TOKEN configured (authenticated Hub requests enabled).", flush=True)
else:
  HF_TOKEN = None
  print("[hf] HF_TOKEN not set (unauthenticated Hub requests; rate limits apply).", flush=True)

if AUTO_INSTALL_DEPS and not QUICK_TINY_TEST:
  if not hasattr(optax.contrib, "muon"):
    print("Upgrading optax for optax.contrib.muon...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "optax"])
    import importlib
    importlib.reload(optax)
  _opt_mods = ["regex"]
  if DATA_MODE in ("auto", "mix"):
    _opt_mods.append("datasets")
  _missing = []
  for _m in _opt_mods:
    try:
      __import__(_m)
    except ImportError:
      _missing.append(_m)
  if _missing:
    print("Installing optional packages:", _missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

assert hasattr(optax.contrib, "muon"), (
    "optax.contrib.muon not found. Set AUTO_INSTALL_DEPS = True or upgrade optax."
)

_backend = jax.default_backend()
_devs = jax.devices()
_dev_kind = str(getattr(_devs[0], "device_kind", "")).lower()

if DTYPE == "auto":
  if _backend == "tpu":
    ACTIVE_DTYPE = "bfloat16"
  elif _backend == "gpu":
    ACTIVE_DTYPE = "float16" if ("t4" in _dev_kind or "2080" in _dev_kind or "p100" in _dev_kind) else "bfloat16"
  else:
    ACTIVE_DTYPE = "float32"
else:
  ACTIVE_DTYPE = DTYPE

if _backend == "gpu" and _active_preset == "full_400m" and BATCH_PER_DEV > 2 and ("t4" in _dev_kind):
  print(f"[T4 guard] Clamping full_400m BATCH_PER_DEV {BATCH_PER_DEV} -> 2 for 16 GB T4 VRAM", flush=True)
  BATCH_PER_DEV = 2

print(f"JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}")
print(f"Backend: {_backend} | Device kind: {_dev_kind or 'cpu'} | Count: {len(_devs)} | Dtype: {ACTIVE_DTYPE}")


def print_tpu_hbm(tag: str = "") -> None:
  dev = jax.devices()[0]
  if hasattr(dev, "memory_stats"):
    stats = dev.memory_stats()
    if stats:
      used = stats.get("bytes_in_use", 0) / (1024**3)
      peak = stats.get("peak_bytes_in_use", 0) / (1024**3)
      limit = stats.get("bytes_limit", 0) / (1024**3)
      prefix = f"[{tag}] " if tag else ""
      print(f"{prefix}Device 0 HBM: {used:.2f} GiB in use | {peak:.2f} GiB peak | {limit:.2f} GiB limit", flush=True)
'''


_PRETOK_SPLIT_SAMPLER_SRC = '''\
class _PreTokSplitSampler:
  """Sample aligned input, target and donor windows from a memmapped split."""

  def __init__(self, base_dir: Path, meta: dict[str, Any], seq_len: int, seed: int) -> None:
    n_tok = int(meta["n_tokens"])
    self.seq_len = int(seq_len)
    # A window includes the extra token for the last shifted target. Its last
    # legal start is n_tok - (seq_len + 1), inclusive.
    self.n_starts = n_tok - self.seq_len
    if self.n_starts < 1:
      raise ValueError(f"Pre-tokenized split has {n_tok} tokens; need at least {self.seq_len + 1}")
    small_dt = np.uint16 if meta.get("small_dtype", "uint16") == "uint16" else np.int32
    self.small = np.memmap(base_dir / meta["small_ids"], dtype=small_dt, mode="r", shape=(n_tok,))
    self.u0 = np.memmap(base_dir / meta["donor_u0"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u1 = np.memmap(base_dir / meta["donor_u1"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u2 = np.memmap(base_dir / meta["donor_u2"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.base_seed = int(seed)
    self.reset_for_windows(0)

  def reset_for_windows(self, count: int, *, sampling_version: int = 2) -> None:
    """Recreate the stream after `count` consumed windows, independent of prefetch/batch size."""
    if sampling_version not in (1, 2):
      raise ValueError(f"Unknown pre-tokenized sampling version: {sampling_version!r}")
    if count < 0:
      raise ValueError("Consumed window count cannot be negative")
    self.rng = np.random.default_rng(self.base_seed)
    # Bounded draws (including rejection and cached half-words) do not consume
    # one raw RNG word per window. Replay the same draw, in bounded chunks.
    while count:
      size = min(count, 65_536)
      self._draw_starts(size, sampling_version)
      count -= size

  def reset_for_step(self, start_step: int, n_seqs_per_step: int) -> None:
    self.reset_for_windows(start_step * n_seqs_per_step)

  def _draw_starts(self, n_seqs: int, sampling_version: int = 2) -> np.ndarray:
    # Only historical replay uses the old exclusive upper bound.
    high = self.n_starts if sampling_version == 2 else max(1, self.n_starts - 1)
    return self.rng.integers(0, high, size=n_seqs, dtype=np.int64)

  def sample_windows(self, n_seqs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = self._draw_starts(n_seqs)
    idx = starts[:, None] + np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
    s_win = self.small[idx].astype(np.int32, copy=False)
    idx_in = idx[:, :-1]
    return s_win[:, :-1], s_win[:, 1:], self.u2[idx_in], self.u1[idx_in], self.u0[idx_in]

  def restore_cursor(self, state, legacy_windows):
    if state is not None:
      self.rng.bit_generator.state = state
    else:
      self.reset_for_windows(legacy_windows, sampling_version=1)


def _restore_pretok_samplers(train, val, meta, start_step, tokens_seen, eval_batch, eval_every, eval_steps):
  if isinstance(train, _PreTokSplitSampler):
    if start_step and meta.get("data_mode", "pretokenized") == "pretokenized":
      train.restore_cursor(meta.get("pretok_rng"), tokens_seen // train.seq_len)
    else:
      train.reset_for_windows(0)
  if isinstance(val, _PreTokSplitSampler):
    if start_step:
      # Checkpoints without a validation cursor require the original evaluation cadence/batch size.
      old_evals = start_step // eval_every if eval_every > 0 else 0
      val.restore_cursor(meta.get("pretok_val_rng"), old_evals * max(eval_steps, 0) * eval_batch)
    else:
      val.reset_for_windows(0)


def _pretok_checkpoint_meta(train_cursor, val):
  out = {}
  if train_cursor is not None:
    out["pretok_rng"] = train_cursor  # belongs to the consumed batch, not the prefetch worker
  if isinstance(val, _PreTokSplitSampler):
    out["pretok_val_rng"] = val.rng.bit_generator.state  # evaluation is synchronous
  return out
'''


CELL_10_DONOR_AND_PREFETCH = '''\
# =============================================================================
# CELL 10: Donor Manifest Discovery, Host-RAM Mmaps & Background CPU Prefetcher
# =============================================================================
def _should_preload_donor_ram(
    meminfo_path: Path = Path("/proc/meminfo"),
    cgroup_paths: Sequence[tuple[Path, Path]] = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ),
    ),
) -> bool:
  if PRELOAD_DONOR_TO_RAM is True:
    return True
  if PRELOAD_DONOR_TO_RAM is False or QUICK_TINY_TEST:
    return False
  try:
    avail_bytes: int | None = None
    if meminfo_path.is_file():
      for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
          avail_bytes = int(line.split()[1]) * 1024
          break
    # Respect container cgroup v2/v1 caps (e.g. 30 GiB Kaggle CPU/GPU containers
    # on >32 GiB host nodes), while preloading on ~330 GiB Kaggle TPU v5e-8 VMs.
    for lim_p, cur_p in cgroup_paths:
      if lim_p.is_file():
        raw_lim = lim_p.read_text(encoding="utf-8").strip()
        if raw_lim and raw_lim != "max":
          lim_b = int(raw_lim)
          if 0 < lim_b < (1 << 50):
            cur_b = int(cur_p.read_text(encoding="utf-8").strip()) if cur_p.is_file() else 0
            cg_avail = max(0, lim_b - max(0, cur_b))
            avail_bytes = cg_avail if avail_bytes is None else min(avail_bytes, cg_avail)
    if avail_bytes is not None:
      return (avail_bytes / (1024**3)) >= 32.0
  except Exception:
    pass
  return False


class DonorArtifactBundle:
  """Auto-discovered Qwen4 donor bundle kept strictly in CPU host RAM / OS page cache (0 GiB HBM!)."""

  def __init__(self) -> None:
    self.manifests: list[tuple[Path, dict[str, Any]]] = []
    self.over_tok: OverTokenizer | None = None
    self.donor_vocab_size: int | None = None
    self.small_vocab_size: int | None = None
    self.donor_embed_mm: np.ndarray | None = None
    self.donor_embed_dim: int = 0
    self.lm_head_init_path: Path | None = None
    self.lm_head_init_shape: tuple[int, int] | None = None

    self.engram_packed_mm: np.memmap | None = None
    self.engram_scales_mm: np.ndarray | None = None
    self.engram_quant_format: str = "int4_row"
    self.engram_group_size: int = 32
    self.engram_multipliers: np.ndarray | None = None
    self.engram_head_vocabs: np.ndarray | None = None
    self.engram_head_offsets: np.ndarray | None = None
    self.engram_heads_per_ngram: int = 8
    self.engram_n_heads: int = 16
    self.engram_head_dim: int = 128

    self.pretok_dir: Path | None = None
    self.pretok_train: dict[str, Any] | None = None
    self.pretok_val: dict[str, Any] | None = None

    _cpu_n = os.cpu_count() or 8
    self.gather_workers: int = (
        int(GATHER_WORKERS)
        if int(GATHER_WORKERS) > 0
        else min(max(int(OVERTOK_WORKERS), 8), _cpu_n)
    )
    self._gather_pool: ThreadPoolExecutor | None = None

  def close(self) -> None:
    if self._gather_pool is not None:
      self._gather_pool.shutdown(wait=False)
      self._gather_pool = None

  @classmethod
  def discover(cls, search_dirs: Sequence[str | Path], max_depth: int = 8) -> "DonorArtifactBundle":
    """Scan `search_dirs` for one or more `qwen4_donor_manifest.json` files and merge them."""
    bundle = cls()
    found_paths: list[Path] = []
    seen: set[Path] = set()

    for raw_root in search_dirs:
      root = Path(raw_root).expanduser()
      if not root.exists() or not root.is_dir():
        continue
      root_res = root.resolve()
      base_depth = len(root_res.parts)
      for cur, dirnames, filenames in os.walk(root_res):
        cur_p = Path(cur)
        depth = len(cur_p.parts) - base_depth
        if "qwen4_donor_manifest.json" in filenames:
          mp = (cur_p / "qwen4_donor_manifest.json").resolve()
          if mp not in seen:
            seen.add(mp)
            found_paths.append(mp)
        if depth >= max_depth:
          dirnames[:] = []
        else:
          dirnames[:] = [
              d for d in dirnames
              if d not in {".git", ".jax_cache", "__pycache__", ".ipynb_checkpoints"} and not d.startswith(".")
          ]

    found_paths.sort()
    for mp in found_paths:
      try:
        data = json.loads(mp.read_text(encoding="utf-8"))
      except Exception as exc:
        print(f"[donor] Skipping unreadable manifest {mp}: {exc}", flush=True)
        continue
      base_dir = mp.parent
      bundle.manifests.append((mp, data))

      if bundle.donor_vocab_size is None and data.get("donor_vocab_size"):
        bundle.donor_vocab_size = int(data["donor_vocab_size"])
      if bundle.small_vocab_size is None and data.get("small_vocab_size"):
        bundle.small_vocab_size = int(data["small_vocab_size"])

      # Load OverTokenizer (once)
      if bundle.over_tok is None:
        dt_file = data.get("donor_tokenizer_file")
        st_file = data.get("subset_tokenizer_file")
        if dt_file and st_file and (base_dir / dt_file).is_file() and (base_dir / st_file).is_file():
          donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(base_dir / dt_file)
          bundle.over_tok = OverTokenizer.load_with_donor(base_dir / st_file, donor_bpe)

      # Mmap or sequentially preload donor_embed_fp16.npy (0 GiB TPU HBM!)
      de_meta = data.get("donor_embed")
      if bundle.donor_embed_mm is None and isinstance(de_meta, dict) and de_meta.get("file"):
        de_path = base_dir / de_meta["file"]
        if de_path.is_file():
          _do_ram = _should_preload_donor_ram()
          if _do_ram:
            _t_dl = time.perf_counter()
            bundle.donor_embed_mm = np.load(de_path, mmap_mode=None)
            print(
                f"[donor] Preloaded {de_path.name} ({bundle.donor_embed_mm.nbytes / (1024**3):.2f} GiB) "
                f"into host RAM in {time.perf_counter() - _t_dl:.1f}s",
                flush=True,
            )
          else:
            bundle.donor_embed_mm = np.load(de_path, mmap_mode="r")
          bundle.donor_embed_dim = int(bundle.donor_embed_mm.shape[1])

      # Record SVD lm_head warm-start path
      lm_meta = data.get("lm_head_init")
      if bundle.lm_head_init_path is None and isinstance(lm_meta, dict) and lm_meta.get("file"):
        lm_path = base_dir / lm_meta["file"]
        if lm_path.is_file():
          bundle.lm_head_init_path = lm_path
          bundle.lm_head_init_shape = tuple(int(x) for x in lm_meta["shape"])

      # Mmap or sequentially preload 4-bit Engram table + scales (0 GiB TPU HBM!)
      eg_meta = data.get("engram_4bit") or data.get("engram_int4")
      if bundle.engram_packed_mm is None and isinstance(eg_meta, dict) and eg_meta.get("packed_file"):
        pk_path = base_dir / eg_meta["packed_file"]
        sc_path = base_dir / eg_meta["scales_file"]
        if pk_path.is_file() and sc_path.is_file():
          n_rows = int(eg_meta["num_rows"])
          h_dim = int(eg_meta["head_dim"])
          _do_ram = _should_preload_donor_ram()
          if _do_ram:
            _t_eg = time.perf_counter()
            bundle.engram_packed_mm = np.fromfile(pk_path, dtype=np.uint8).reshape(n_rows, h_dim // 2)
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode=None)
            _tot_g = (bundle.engram_packed_mm.nbytes + bundle.engram_scales_mm.nbytes) / (1024**3)
            print(
                f"[donor] Preloaded {pk_path.name} + {sc_path.name} ({_tot_g:.2f} GiB) "
                f"into host RAM in {time.perf_counter() - _t_eg:.1f}s (0 FUSE random reads!)",
                flush=True,
            )
          else:
            bundle.engram_packed_mm = np.memmap(pk_path, dtype=np.uint8, mode="r", shape=(n_rows, h_dim // 2))
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode="r")
            if n_rows >= 1_000_000:
              print(
                  f"[donor] Mmapped {pk_path.name} ({n_rows:,d}x{h_dim}, "
                  f"~{n_rows * (h_dim // 2) / (1024**3):.2f} GiB; PRELOAD_DONOR_TO_RAM={PRELOAD_DONOR_TO_RAM!r})",
                  flush=True,
              )
          bundle.engram_quant_format = str(eg_meta.get("quant_format", "int4_row"))
          bundle.engram_group_size = int(eg_meta.get("group_size", 32))
          bundle.engram_multipliers = np.asarray(eg_meta["multipliers"], dtype=np.int64)
          bundle.engram_head_vocabs = np.asarray(eg_meta["head_vocabs"], dtype=np.int64)
          bundle.engram_head_offsets = np.asarray(eg_meta["head_offsets"], dtype=np.int64)
          bundle.engram_heads_per_ngram = int(eg_meta.get("heads_per_ngram", len(bundle.engram_head_vocabs) // 2))
          bundle.engram_n_heads = int(eg_meta.get("n_heads", len(bundle.engram_head_vocabs)))
          bundle.engram_head_dim = h_dim

      # Discover pre-tokenized `.bin` splits
      pt_meta = data.get("pretokenized")
      if bundle.pretok_train is None and isinstance(pt_meta, dict) and isinstance(pt_meta.get("train"), dict):
        tr = pt_meta["train"]
        if all((base_dir / tr[k]).is_file() for k in ("small_ids", "donor_u0", "donor_u1", "donor_u2")):
          bundle.pretok_dir = base_dir
          bundle.pretok_train = tr
          va = pt_meta.get("val")
          if isinstance(va, dict) and all(
              (base_dir / va[k]).is_file() for k in ("small_ids", "donor_u0", "donor_u1", "donor_u2")
          ):
            bundle.pretok_val = va

    if bundle.donor_embed_mm is not None and bundle.donor_vocab_size is not None:
      if bundle.donor_embed_mm.shape[0] < bundle.donor_vocab_size:
        raise ValueError(
            f"donor_embed_fp16 rows ({bundle.donor_embed_mm.shape[0]:,d}) < donor_vocab_size "
            f"({bundle.donor_vocab_size:,d}) — mismatched donor artifacts!"
        )

    return bundle

  @property
  def has_engram(self) -> bool:
    return self.engram_packed_mm is not None and self.engram_scales_mm is not None

  @property
  def has_donor_embed(self) -> bool:
    return self.donor_embed_mm is not None and self.donor_embed_dim > 0

  @property
  def engram_dim_23(self) -> int:
    return self.engram_n_heads * self.engram_head_dim

  @property
  def engram_dim_2(self) -> int:
    return self.engram_heads_per_ngram * self.engram_head_dim

  def gather_donor_tensors(
      self,
      u2: np.ndarray,
      u1: np.ndarray,
      u0: np.ndarray,
      want_donor_embed: bool,
      want_engram: bool,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Multi-threaded CPU gather of `(donor_embeds, engram_23)` in float16.

    Bigram `engram_2` is bit-identical to `engram_23[..., :engram_dim_2]` and is
    sliced on-device inside `LoomYAMModel.__call__` (saves ~3 GiB host RAM & 20% H2D traffic).
    """
    lead = u0.shape
    do_de = bool(want_donor_embed and self.has_donor_embed)
    do_eg = bool(want_engram and self.has_engram)
    if not do_de and not do_eg:
      return np.zeros(lead + (1,), dtype=np.float16), np.zeros(lead + (1,), dtype=np.float16)

    u0_f = np.asarray(u0, dtype=np.int64).reshape(-1)
    u1_f = np.asarray(u1, dtype=np.int64).reshape(-1)
    u2_f = np.asarray(u2, dtype=np.int64).reshape(-1)
    n_tok = int(u0_f.shape[0])

    donor_emb_f = (
        np.empty((n_tok, self.donor_embed_dim), dtype=np.float16)
        if do_de
        else np.zeros((n_tok, 1), dtype=np.float16)
    )
    e23_f = (
        np.empty((n_tok, self.engram_dim_23), dtype=np.float16)
        if do_eg
        else np.zeros((n_tok, 1), dtype=np.float16)
    )

    if do_de:
      assert self.donor_embed_mm is not None
      max_emb_id = self.donor_embed_mm.shape[0] - 1
    if do_eg:
      assert (
          self.engram_packed_mm is not None
          and self.engram_scales_mm is not None
          and self.engram_multipliers is not None
          and self.engram_head_vocabs is not None
          and self.engram_head_offsets is not None
      )

    def _fill_slice(bounds: tuple[int, int]) -> None:
      s0, s1 = bounds
      if do_de:
        idx_s = np.clip(u0_f[s0:s1], 0, max_emb_id)
        donor_emb_f[s0:s1] = self.donor_embed_mm[idx_s]
      if do_eg:
        rows_s = compute_qwen4_ple_rows(
            u2_f[s0:s1],
            u1_f[s0:s1],
            u0_f[s0:s1],
            multipliers=self.engram_multipliers,
            head_vocabs=self.engram_head_vocabs,
            head_offsets=self.engram_head_offsets,
            heads_per_ngram=self.engram_heads_per_ngram,
        )
        vals_s = gather_dequant_4bit_rows(
            self.engram_packed_mm,
            self.engram_scales_mm,
            rows_s,
            quant_format=self.engram_quant_format,
            group_size=self.engram_group_size,
            out_dtype=np.float16,
        )
        e23_f[s0:s1] = vals_s.reshape(s1 - s0, self.engram_dim_23)

    n_workers = self.gather_workers
    # Bound advanced-indexing and dequantization scratch independently of the
    # optimizer batch size (2048 tokens x 2048 FP16 features = 8 MiB/worker).
    tile = min(2048, max(1, (n_tok + n_workers - 1) // n_workers))
    slices = ((i, min(i + tile, n_tok)) for i in range(0, n_tok, tile))
    if n_workers > 1 and n_tok >= 4096:
      if self._gather_pool is None:
        self._gather_pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="loom-gather")
      list(self._gather_pool.map(_fill_slice, slices))
    else:
      for bounds in slices:
        _fill_slice(bounds)

    donor_emb = donor_emb_f.reshape(lead + (self.donor_embed_dim if do_de else 1,))
    e23 = e23_f.reshape(lead + (self.engram_dim_23 if do_eg else 1,))
    return donor_emb, e23

  def summary(self) -> str:
    if not self.manifests:
      return "No donor manifest mounted (falling back to trainable embeddings + zero Engram)"
    parts = [f"manifests={len(self.manifests)}", f"gather_workers={self.gather_workers}"]
    if self.over_tok is not None:
      parts.append(f"OverTokenizer({self.over_tok.small_bpe.vocab_size:,d}->{self.over_tok.donor_bpe.vocab_size:,d})")
    if self.has_engram:
      parts.append(
          f"{self.engram_quant_format.upper()} Engram({self.engram_packed_mm.shape[0]:,d}x{self.engram_head_dim}, "
          f"g={self.engram_group_size}, e23={self.engram_dim_23}, e2={self.engram_dim_2})"
      )
    if self.has_donor_embed:
      parts.append(f"FP16 Embed({self.donor_embed_mm.shape[0]:,d}x{self.donor_embed_dim})")
    if self.lm_head_init_path is not None:
      parts.append(f"SVD lm_head({self.lm_head_init_shape})")
    if self.pretok_train is not None:
      parts.append(f"PreTok train={self.pretok_train['n_tokens']:,d} tok")
    if self.pretok_val is not None:
      parts.append(f"val={self.pretok_val['n_tokens']:,d} tok")
    return " | ".join(parts)


donor_bundle = DonorArtifactBundle.discover(DONOR_SEARCH_DIRS)
print("[donor]", donor_bundle.summary(), flush=True)

# Sync model dimensions safely with discovered donor artifacts
_eff_vocab_size = (
    int(donor_bundle.small_vocab_size)
    if (AUTO_SYNC_VOCAB_FROM_DONOR and donor_bundle.small_vocab_size is not None)
    else int(VOCAB_SIZE)
)
_eff_donor_embed_dim = (
    int(donor_bundle.donor_embed_dim)
    if (DONOR_EMBED_DIM > 0 and donor_bundle.has_donor_embed)
    else 0
)
_eff_engram_23 = (
    int(donor_bundle.engram_dim_23)
    if (USE_EXTERNAL_ENGRAM and donor_bundle.has_engram)
    else int(EXTERNAL_ENGRAM_DIM_23)
)
_eff_engram_2 = (
    int(donor_bundle.engram_dim_2)
    if (USE_EXTERNAL_ENGRAM and donor_bundle.has_engram)
    else int(EXTERNAL_ENGRAM_DIM_2)
)
_use_donor_inputs = bool(
    (_eff_donor_embed_dim > 0 and donor_bundle.has_donor_embed)
    or (USE_EXTERNAL_ENGRAM and donor_bundle.has_engram)
)

model_cfg = LoomYAMConfig(
    vocab_size=_eff_vocab_size,
    seq_len=SEQ_LEN,
    chunk_size=CHUNK_SIZE,
    d_model=D_MODEL,
    n_layers=N_LAYERS,
    n_blocks=N_BLOCKS,
    drop_last_block_from_kv=DROP_LAST_BLOCK_FROM_KV,
    trunk_block_schedule=tuple(TRUNK_BLOCK_SCHEDULE),
    loom_d_k=LOOM_D_K,
    loom_ctrl_rank=LOOM_CTRL_RANK,
    loom_dyn_gate_init_bias=LOOM_DYN_GATE_INIT_BIAS,
    loom_mshift_at_block_start=LOOM_MSHIFT_AT_BLOCK_START,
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
    d_ff=D_FF,
    ffn_m_mode=FFN_M_MODE,
    ffn_m_writes=FFN_M_WRITES,
    ffn_act_cap=FFN_ACT_CAP,
    tpa_rank_k=TPA_RANK_K,
    tpa_rank_v=TPA_RANK_V,
    kv_hop_gamma=KV_HOP_GAMMA,
    use_external_engram=USE_EXTERNAL_ENGRAM,
    external_engram_layer=EXTERNAL_ENGRAM_LAYER,
    external_engram_dim_23=_eff_engram_23,
    external_engram_dim_2=_eff_engram_2,
    external_engram_m_writes=EXTERNAL_ENGRAM_M_WRITES,
    external_engram_conv_kernel=EXTERNAL_ENGRAM_CONV_KERNEL,
    donor_embed_dim=_eff_donor_embed_dim,
    tie_embeddings=TIE_EMBEDDINGS,
    dtype_str=ACTIVE_DTYPE,
)

train_cfg = TrainConfig(
    batch_size_per_device=BATCH_PER_DEV,
    grad_accum_steps=GRAD_ACCUM,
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

# Zero-RAM parameter count audit
_dummy_model = LoomYAMModel(model_cfg)
_dummy_ids = jax.ShapeDtypeStruct((1, model_cfg.seq_len), jnp.int32)
_param_shapes = jax.eval_shape(_dummy_model.init, jax.random.PRNGKey(0), _dummy_ids)["params"]
_counts = count_loom_parameters(_param_shapes)
print("\\n=== Loom-YAM v2 Architecture Audit ===")
print(
    f"  Physical layers : {model_cfg.n_layers} ({model_cfg.n_blocks} blocks) | "
    f"Effective layers: {model_cfg.n_exec_layers} (schedule={model_cfg.resolved_trunk_schedule})"
)
print(
    f"  Vocab: {model_cfg.vocab_size:,d} (tie={model_cfg.tie_embeddings}) | "
    f"donor_embed_dim={model_cfg.donor_embed_dim} | use_donor_inputs={_use_donor_inputs}"
)
for _k, _v in _counts.items():
  print(f"  {_k:20s}: {_v:>13,d} ({_v / 1e6:7.2f} M)")


# --- Background CPU Prefetch Loader (Pre-tokenized .bin / Live HF+OverTokenizer / Synthetic) ---
''' + _PRETOK_SPLIT_SAMPLER_SRC + '''

class _LiveOverTokStreamSampler:
  """Streams weighted HF texts with WSD Stage-2 annealing & parallel two-pass OverTokenizer."""

  def __init__(
      self,
      data_mix: Sequence[dict[str, Any]],
      over_tok: OverTokenizer | None,
      vocab_size: int,
      seq_len: int,
      seed: int,
      num_workers: int = 4,
      stage2_start_step: int | None = None,
  ) -> None:
    from datasets import load_dataset

    self.data_mix = list(data_mix)
    self.over_tok = over_tok
    self.vocab_size = int(vocab_size)
    self.seq_len = int(seq_len)
    self.num_workers = int(num_workers)
    self.stage2_start_step = stage2_start_step
    self.rng = np.random.default_rng(seed)

    w1 = np.array([float(s["weight"]) for s in self.data_mix], dtype=np.float64)
    w2 = np.array([float(s.get("stage2_weight", s["weight"])) for s in self.data_mix], dtype=np.float64)
    self.p1 = w1 / w1.sum()
    self.p2 = w2 / w2.sum()

    self._load_dataset = load_dataset
    self._iters = [self._open_src(s) for s in self.data_mix]
    self._buf_s: list[int] = []
    self._buf_u0: list[int] = []
    self._buf_u1: list[int] = []
    self._buf_u2: list[int] = []

  def _open_src(self, spec: dict[str, Any]):
    ds = self._load_dataset(
        spec["repo"],
        spec.get("config"),
        split=spec.get("split", "train"),
        streaming=True,
        token=HF_TOKEN,
    )
    return iter(ds)

  def _next_texts(self, n_docs: int, step: int) -> list[str]:
    probs = self.p2 if (self.stage2_start_step is not None and step >= self.stage2_start_step) else self.p1
    out: list[str] = []
    while len(out) < n_docs:
      si = int(self.rng.choice(len(self._iters), p=probs))
      try:
        row = next(self._iters[si])
      except StopIteration:
        self._iters[si] = self._open_src(self.data_mix[si])
        row = next(self._iters[si])
      txt = row.get(self.data_mix[si].get("text_field", "text"), "")
      if isinstance(txt, str) and txt:
        out.append(txt)
    return out

  def sample_windows(
      self, n_seqs: int, step: int = 0
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    need = n_seqs * (self.seq_len + 1)
    while len(self._buf_s) < need:
      docs = self._next_texts(64, step)
      if self.over_tok is not None:
        encs = self.over_tok.encode_batch(docs, num_workers=self.num_workers, add_eos=True)
        for e in encs:
          self._buf_s.extend(e.small_ids.tolist())
          self._buf_u0.extend(e.donor_u0.tolist())
          self._buf_u1.extend(e.donor_u1.tolist())
          self._buf_u2.extend(e.donor_u2.tolist())
      else:
        # Byte-level fallback if no donor tokenizer is mounted
        for d in docs:
          bs = list(d.encode("utf-8")) + [0]
          bs = [b % self.vocab_size for b in bs]
          self._buf_s.extend(bs)
          self._buf_u0.extend(bs)
          self._buf_u1.extend([0] + bs[:-1])
          self._buf_u2.extend([0, 0] + bs[:-2])

    s_arr = np.asarray(self._buf_s[:need], dtype=np.int32).reshape(n_seqs, self.seq_len + 1)
    u0_arr = np.asarray(self._buf_u0[:need], dtype=np.int32).reshape(n_seqs, self.seq_len + 1)
    u1_arr = np.asarray(self._buf_u1[:need], dtype=np.int32).reshape(n_seqs, self.seq_len + 1)
    u2_arr = np.asarray(self._buf_u2[:need], dtype=np.int32).reshape(n_seqs, self.seq_len + 1)
    del self._buf_s[:need], self._buf_u0[:need], self._buf_u1[:need], self._buf_u2[:need]
    return s_arr[:, :-1], s_arr[:, 1:], u2_arr[:, :-1], u1_arr[:, :-1], u0_arr[:, :-1]


class _SyntheticLoomSampler:
  """Zero-network synthetic window sampler (maps small_ids -> donor IDs if donor bundle exists)."""

  def __init__(self, vocab_size: int, seq_len: int, donor: DonorArtifactBundle, seed: int) -> None:
    self.vocab_size = int(vocab_size)
    self.seq_len = int(seq_len)
    self.s2d = donor.over_tok.small_to_donor if donor.over_tok is not None else None
    self.rng = np.random.default_rng(seed)

  def sample_windows(self, n_seqs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = self.rng.integers(0, self.vocab_size, size=(n_seqs, self.seq_len + 1), dtype=np.int32)
    x = s[:, :-1]
    y = s[:, 1:]
    u0 = self.s2d[x] if self.s2d is not None else x
    u1 = np.concatenate([np.zeros((n_seqs, 1), dtype=np.int32), u0[:, :-1]], axis=1)
    u2 = np.concatenate([np.zeros((n_seqs, 2), dtype=np.int32), u0[:, :-2]], axis=1)
    return x, y, u2, u1, u0


class LoomDonorPrefetchLoader:
  """Dedicated background CPU thread prefetching `(x, y, donor_embeds, engram_23)`.

  Completely hides `.bin` reads, live HF streaming + parallel OverTokenizer, Qwen4 PLE row
  hashing, multi-threaded 4-bit Engram gather/dequantization, and FP16 donor_embed gathers
  behind TPU steps! Bigram `engram_2` is sliced from `engram_23` directly on device.
  """

  def __init__(
      self,
      sampler: Any,
      donor: DonorArtifactBundle,
      grad_accum: int,
      global_batch: int,
      want_donor_embed: bool,
      want_engram: bool,
      use_donor_inputs: bool,
      start_step: int,
      total_steps: int,
      prefetch_batches: int = 4,
  ) -> None:
    self.sampler = sampler
    self.donor = donor
    self.grad_accum = int(grad_accum)
    self.global_batch = int(global_batch)
    self.want_donor_embed = bool(want_donor_embed)
    self.want_engram = bool(want_engram)
    self.use_donor_inputs = bool(use_donor_inputs)
    self.start_step = int(start_step)
    self.total_steps = int(total_steps)
    self.prefetch_batches = max(0, int(prefetch_batches))

    self._q: queue.Queue[Any] = queue.Queue(maxsize=max(1, self.prefetch_batches))
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self._sentinel = object()
    self.consumed_pretok_rng = None

  def _make_one_step_item(self, step_i: int):
    n_seqs = self.grad_accum * self.global_batch
    if isinstance(self.sampler, _LiveOverTokStreamSampler):
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs, step=step_i)
    else:
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs)
    cursor = self.sampler.rng.bit_generator.state if isinstance(self.sampler, _PreTokSplitSampler) else None
    seq_len = x.shape[1]
    x = x.reshape(self.grad_accum, self.global_batch, seq_len)
    y = y.reshape(self.grad_accum, self.global_batch, seq_len)
    if not self.use_donor_inputs:
      return (x, y), cursor
    u2 = u2.reshape(self.grad_accum, self.global_batch, seq_len)
    u1 = u1.reshape(self.grad_accum, self.global_batch, seq_len)
    u0 = u0.reshape(self.grad_accum, self.global_batch, seq_len)
    de, e23 = self.donor.gather_donor_tensors(
        u2, u1, u0, want_donor_embed=self.want_donor_embed, want_engram=self.want_engram
    )
    return (x, y, de, e23), cursor

  def _worker(self) -> None:
    try:
      for step_i in range(self.start_step + 1, self.total_steps + 1):
        if self._stop.is_set():
          break
        batch = self._make_one_step_item(step_i)
        while not self._stop.is_set():
          try:
            self._q.put(batch, timeout=0.2)
            break
          except queue.Full:
            continue
    except BaseException as exc:
      try:
        self._q.put(exc, timeout=1.0)
      except queue.Full:
        pass
    finally:
      try:
        self._q.put(self._sentinel, timeout=1.0)
      except queue.Full:
        pass

  def __enter__(self) -> "LoomDonorPrefetchLoader":
    if self.prefetch_batches > 0 and self.total_steps > self.start_step:
      self._thread = threading.Thread(target=self._worker, name="loom-cpu-prefetch", daemon=True)
      self._thread.start()
    return self

  def next_batch(self, step_i: int):
    if self.prefetch_batches <= 0:
      item = self._make_one_step_item(step_i)
    else:
      item = self._q.get()
    if isinstance(item, BaseException):
      raise item
    if item is self._sentinel:
      raise StopIteration("Prefetch queue exhausted early")
    batch, self.consumed_pretok_rng = item
    return batch

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self._stop.set()
    while True:
      try:
        self._q.get_nowait()
      except queue.Empty:
        break
    if self._thread is not None:
      self._thread.join(timeout=2.0)


# Resolve active DATA_MODE
if DATA_MODE == "auto":
  if donor_bundle.pretok_train is not None:
    ACTIVE_DATA_MODE = "pretokenized"
  elif QUICK_TINY_TEST:
    ACTIVE_DATA_MODE = "synthetic"
  else:
    ACTIVE_DATA_MODE = "mix"
else:
  ACTIVE_DATA_MODE = DATA_MODE

_stage2_start_step = (
    max(train_cfg.warmup_steps, train_cfg.total_steps - train_cfg.decay_steps)
    if (ENABLE_WSD_STAGE2_MIX and ACTIVE_DATA_MODE == "mix")
    else None
)

if ACTIVE_DATA_MODE == "pretokenized":
  assert donor_bundle.pretok_dir is not None and donor_bundle.pretok_train is not None, (
      "DATA_MODE='pretokenized' requires a mounted donor dataset with pretokenized train `.bin` files!"
  )
  train_sampler: Any = _PreTokSplitSampler(
      donor_bundle.pretok_dir, donor_bundle.pretok_train, model_cfg.seq_len, seed=train_cfg.seed
  )
elif ACTIVE_DATA_MODE == "mix":
  train_sampler = _LiveOverTokStreamSampler(
      DATA_MIX,
      over_tok=donor_bundle.over_tok,
      vocab_size=model_cfg.vocab_size,
      seq_len=model_cfg.seq_len,
      seed=train_cfg.seed,
      num_workers=OVERTOK_WORKERS,
      stage2_start_step=_stage2_start_step,
  )
else:
  train_sampler = _SyntheticLoomSampler(
      model_cfg.vocab_size, model_cfg.seq_len, donor_bundle, seed=train_cfg.seed
  )

val_sampler: Any = (
    _PreTokSplitSampler(
        donor_bundle.pretok_dir, donor_bundle.pretok_val, model_cfg.seq_len, seed=train_cfg.seed + 999
    )
    if (donor_bundle.pretok_dir is not None and donor_bundle.pretok_val is not None)
    else None
)

print(
    f"Active data mode: {ACTIVE_DATA_MODE} | prefetch_batches={PREFETCH_BATCHES} | "
    f"val_eval={'enabled' if val_sampler is not None else 'none'}",
    flush=True,
)
'''


CELL_11_TRAIN_LOOP = '''\
# =============================================================================
# CELL 11: ZeRO-1 Init, SVD lm_head Warm-Start, Orbax Resume & Training Loop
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
  print("[session guard] disabled.", flush=True)

mesh = make_data_mesh()
n_devices = mesh.size
global_batch = train_cfg.batch_size_per_device * n_devices
tokens_per_step = train_cfg.grad_accum_steps * global_batch * model_cfg.seq_len
batch_sharding = NamedSharding(mesh, P(None, "data", None))
donor_sharding = NamedSharding(mesh, P(None, "data", None, None))
eval_batch_sharding = NamedSharding(mesh, P("data", None))
eval_donor_sharding = NamedSharding(mesh, P("data", None, None))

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

(step, params, opt_state), optimizer, state_shardings = init_loom_train_state(model_cfg, train_cfg, mesh)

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
elif (
    WARMSTART_LM_HEAD_FROM_SVD
    and not model_cfg.tie_embeddings
    and donor_bundle.lm_head_init_path is not None
):
  _lm_svd = np.load(donor_bundle.lm_head_init_path)
  if _lm_svd.shape == (model_cfg.vocab_size, model_cfg.d_model):
    _lm_kernel = _lm_svd.T.astype(np.float32)  # [d_model, vocab_size]
    _target_sharding = state_shardings[1]["coda_and_head"]["lm_head"]["kernel"]
    _params_mut = dict(params)
    _coda_mut = dict(_params_mut["coda_and_head"])
    _lm_mut = dict(_coda_mut["lm_head"])
    _lm_mut["kernel"] = jax.device_put(jnp.asarray(_lm_kernel, dtype=jnp.float32), _target_sharding)
    _coda_mut["lm_head"] = _lm_mut
    _params_mut["coda_and_head"] = _coda_mut
    params = _params_mut
    print(f"[warm-start] Loaded SVD lm_head init {_lm_svd.shape} from {donor_bundle.lm_head_init_path.name}", flush=True)
  else:
    print(
        f"[warm-start] Skipping lm_head_init_16k.npy shape {_lm_svd.shape} != "
        f"({model_cfg.vocab_size}, {model_cfg.d_model})",
        flush=True,
    )


def make_loom_eval_step(
    cfg: LoomYAMConfig,
    mesh: Mesh,
    param_shardings: Any,
    use_donor_inputs: bool,
):
  replicated = NamedSharding(mesh, P())
  model = LoomYAMModel(cfg)
  params_in_specs = jax.tree.map(lambda _: P(), param_shardings)

  if not use_donor_inputs:
    def _eval(params_fp32, xb, yb):
      p_comp = jax.tree.map(
          lambda x: jax.lax.with_sharding_constraint(
              x.astype(jnp.float32 if x.size <= 65_536 else cfg.dtype), replicated
          ),
          params_fp32,
      )
      def _local(p, x_l, y_l):
        loss = model.apply({"params": p}, x_l, targets=y_l)
        return jax.lax.pmean(loss, "data") if mesh.size > 1 else loss
      return _run_shard_map(
          _local, mesh=mesh, in_specs=(params_in_specs, P("data", None), P("data", None)), out_specs=P()
      )(p_comp, xb, yb)
    return jax.jit(
        _eval,
        in_shardings=(param_shardings, eval_batch_sharding, eval_batch_sharding),
        out_shardings=replicated,
    )

  def _eval_donor(params_fp32, xb, yb, deb, e23b):
    p_comp = jax.tree.map(
        lambda x: jax.lax.with_sharding_constraint(
            x.astype(jnp.float32 if x.size <= 65_536 else cfg.dtype), replicated
        ),
        params_fp32,
    )
    def _local(p, x_l, y_l, de_l, e23_l):
      loss = model.apply(
          {"params": p},
          x_l,
          targets=y_l,
          engram_23=e23_l if cfg.use_external_engram else None,
          engram_2=None,
          donor_embeds=de_l if cfg.donor_embed_dim > 0 else None,
      )
      return jax.lax.pmean(loss, "data") if mesh.size > 1 else loss
    return _run_shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            params_in_specs,
            P("data", None),
            P("data", None),
            P("data", None, None),
            P("data", None, None),
        ),
        out_specs=P(),
    )(p_comp, xb, yb, deb, e23b)

  return jax.jit(
      _eval_donor,
      in_shardings=(
          param_shardings,
          eval_batch_sharding,
          eval_batch_sharding,
          eval_donor_sharding,
          eval_donor_sharding,
      ),
      out_shardings=replicated,
  )


print_tpu_hbm("after init")
history: dict[str, list[float]] = {
    "step": [],
    "tokens": [],
    "loss": [],
    "grad_norm": [],
    "tok_s": [],
    "val_step": [],
    "val_loss": [],
}

start_step = int(step)
last_saved_step = start_step
last_loss_val: float | None = None
_sampler_meta = (selected_ckpt.meta or {}) if start_step and selected_ckpt is not None else {}
_restore_pretok_samplers(
    train_sampler, val_sampler, _sampler_meta, start_step, _sampler_meta.get("tokens_seen", start_step * tokens_per_step),
    global_batch, EVAL_EVERY, EVAL_STEPS,
)

if effective_session_minutes is not None and effective_session_minutes <= 0.0:
  print(
      "[session guard] Effective budget is 0.0 min (remaining weekly quota <= safety margin); "
      "skipping training loop to preserve TPU quota.",
      flush=True,
  )
else:
  train_step = make_loom_train_step(
      model_cfg, train_cfg, optimizer, mesh, state_shardings, use_donor_inputs=_use_donor_inputs
  )
  eval_step = (
      make_loom_eval_step(model_cfg, mesh, state_shardings[1], use_donor_inputs=_use_donor_inputs)
      if val_sampler is not None
      else None
  )

  t0 = time.perf_counter()
  steps_since_t0 = 0
  stopped_by_quota = False

  with LoomDonorPrefetchLoader(
      sampler=train_sampler,
      donor=donor_bundle,
      grad_accum=train_cfg.grad_accum_steps,
      global_batch=global_batch,
      want_donor_embed=model_cfg.donor_embed_dim > 0,
      want_engram=model_cfg.use_external_engram,
      use_donor_inputs=_use_donor_inputs,
      start_step=start_step,
      total_steps=train_cfg.total_steps,
      prefetch_batches=PREFETCH_BATCHES,
  ) as loader:
    for step_i in range(start_step + 1, train_cfg.total_steps + 1):
      is_first = step_i == start_step + 1
      if is_first:
        _t_b1 = time.perf_counter()
        print(f"[train] Waiting for first prefetched batch ({ACTIVE_DATA_MODE})...", flush=True)
      batch = loader.next_batch(step_i)
      if is_first:
        print(
            f"[train] Batch 1 ready in {time.perf_counter() - _t_b1:.1f}s -> "
            f"compiling & launching XLA train_step (first step only)...",
            flush=True,
        )
      if _use_donor_inputs:
        x_np, y_np, de_np, e23_np = batch
        step, params, opt_state, metrics = train_step(
            step,
            params,
            opt_state,
            jax.device_put(x_np, batch_sharding),
            jax.device_put(y_np, batch_sharding),
            jax.device_put(de_np, donor_sharding),
            jax.device_put(e23_np, donor_sharding),
        )
      else:
        x_np, y_np = batch
        step, params, opt_state, metrics = train_step(
            step,
            params,
            opt_state,
            jax.device_put(x_np, batch_sharding),
            jax.device_put(y_np, batch_sharding),
        )
      steps_since_t0 += 1

      if is_first or step_i % train_cfg.log_every == 0 or step_i == train_cfg.total_steps:
        jax.block_until_ready(metrics["loss"])
        dt = time.perf_counter() - t0
        n_win = max(steps_since_t0, 1)
        tok_s = (tokens_per_step * n_win) / max(dt, 1e-6)
        loss_val = float(metrics["loss"])
        last_loss_val = loss_val
        gnorm_val = float(metrics["grad_norm"])

        history["step"].append(step_i)
        history["tokens"].append(step_i * tokens_per_step)
        history["loss"].append(loss_val)
        history["grad_norm"].append(gnorm_val)
        history["tok_s"].append(tok_s)

        suffix = " (incl. JIT)" if is_first else ""
        left_tag = ""
        if effective_session_minutes is not None:
          _, _elapsed_now = should_stop_for_session_limit(session_t0, effective_session_minutes)
          left_tag = f" | left {max(0.0, effective_session_minutes - _elapsed_now):.0f}m"
        print(
            f"step {step_i:6d}/{train_cfg.total_steps} | tok {step_i * tokens_per_step / 1e6:7.1f}M | "
            f"loss {loss_val:.4f} | gnorm {gnorm_val:.3f} | {tok_s:,.0f} tok/s{left_tag}{suffix}",
            flush=True,
        )
        if is_first:
          print_tpu_hbm("after step 1")
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if eval_step is not None and EVAL_EVERY > 0 and step_i % EVAL_EVERY == 0:
        val_losses = []
        for _ in range(EVAL_STEPS):
          vx, vy, vu2, vu1, vu0 = val_sampler.sample_windows(global_batch)
          if _use_donor_inputs:
            vde, ve23 = donor_bundle.gather_donor_tensors(
                vu2, vu1, vu0, want_donor_embed=model_cfg.donor_embed_dim > 0, want_engram=model_cfg.use_external_engram
            )
            vl = eval_step(
                params,
                jax.device_put(vx, eval_batch_sharding),
                jax.device_put(vy, eval_batch_sharding),
                jax.device_put(vde, eval_donor_sharding),
                jax.device_put(ve23, eval_donor_sharding),
            )
          else:
            vl = eval_step(
                params,
                jax.device_put(vx, eval_batch_sharding),
                jax.device_put(vy, eval_batch_sharding),
            )
          val_losses.append(float(vl))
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
            extra_meta={
                **_pretok_checkpoint_meta(loader.consumed_pretok_rng, val_sampler), "data_mode": ACTIVE_DATA_MODE,
                "preset": _active_preset,
                "schedule": list(model_cfg.resolved_trunk_schedule),
                "loss": last_loss_val,
                "tokens_seen": step_i * tokens_per_step,
            },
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
              extra_meta={
                  **_pretok_checkpoint_meta(loader.consumed_pretok_rng, val_sampler), "data_mode": ACTIVE_DATA_MODE,
                  "preset": _active_preset,
                  "schedule": list(model_cfg.resolved_trunk_schedule),
                  "loss": last_loss_val,
                  "tokens_seen": step_i * tokens_per_step,
              },
              keep_last_n=train_cfg.keep_last_n_ckpts,
          )
          last_saved_step = step_i
          print(
              f"  [session/quota cap @ {elapsed_min:.1f} min >= {effective_session_minutes:.1f} min] "
              f"auto-saved -> {saved}",
              flush=True,
          )
        print(
            f"Exiting cleanly ({session_limit_reason}); attach this output as a Kaggle Dataset "
            "and AUTO_RESUME_LATEST=True will resume seamlessly.",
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
        extra_meta={
            **_pretok_checkpoint_meta(loader.consumed_pretok_rng, val_sampler), "data_mode": ACTIVE_DATA_MODE,
            "preset": _active_preset,
            "schedule": list(model_cfg.resolved_trunk_schedule),
            "loss": last_loss_val,
            "tokens_seen": int(step) * tokens_per_step,
        },
        keep_last_n=train_cfg.keep_last_n_ckpts,
    )
    last_saved_step = int(step)
    print(f"  [final ckpt] saved -> {saved}", flush=True)
'''


CELL_12_PLOT_AND_GENERATE = '''\
# =============================================================================
# CELL 12: Training Dashboard Plot & Greedy Generation Sanity Check
# =============================================================================
try:
  import matplotlib.pyplot as plt

  if history["step"]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(history["step"], history["loss"], label="train loss")
    if history["val_step"]:
      axes[0, 0].plot(history["val_step"], history["val_loss"], "o-", label="val loss")
    axes[0, 0].set_title("Cross-Entropy Loss")
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history["step"], history["grad_norm"], color="tab:orange")
    axes[0, 1].set_title("Global Grad Norm")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history["step"], [t / 1e3 for t in history["tok_s"]], color="tab:green")
    axes[1, 0].set_title("Throughput (k tok/s)")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot([t / 1e6 for t in history["tokens"]], history["loss"], color="tab:purple")
    axes[1, 1].set_title("Loss vs. Tokens Seen (M)")
    axes[1, 1].set_xlabel("Tokens (M)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
except Exception:
  pass

generated_samples: list[dict[str, Any]] = []

if RUN_GEN_SANITY_CHECK:
  # Pad prefix to one chunk multiple and run full-prefix greedy decoding (uses real donor Engram if mounted!)
  _replicated = NamedSharding(mesh, P())
  _params_gen = jax.tree.map(
      lambda x: jax.device_put(x.astype(model_cfg.dtype) if x.size > 65_536 else x, _replicated),
      params,
  )
  _gen_seq_len = model_cfg.chunk_size * max(
      1, math.ceil((32 + GEN_MAX_NEW_TOKENS) / model_cfg.chunk_size)
  )
  _gen_seq_len = min(_gen_seq_len, model_cfg.seq_len)
  _gen_cfg = LoomYAMConfig(**{**model_cfg.__dict__, "seq_len": _gen_seq_len})
  _gen_model = LoomYAMModel(_gen_cfg)

  @jax.jit
  def _forward_logits(p, ids, de, e23):
    return _gen_model.apply(
        {"params": p},
        ids,
        targets=None,
        engram_23=e23 if _gen_cfg.use_external_engram else None,
        engram_2=None,
        donor_embeds=de if _gen_cfg.donor_embed_dim > 0 else None,
    )

  for _prompt in GEN_PROMPTS:
    _max_prompt = max(1, _gen_seq_len - min(GEN_MAX_NEW_TOKENS, max(1, _gen_seq_len // 2)))
    if donor_bundle.over_tok is not None:
      _st = donor_bundle.over_tok.stream_state()
      _enc0 = donor_bundle.over_tok.encode(_prompt)
      _s_ids = _enc0.small_ids.tolist()[:_max_prompt]
      _u0_l = _enc0.donor_u0.tolist()[:_max_prompt]
      _u1_l = _enc0.donor_u1.tolist()[:_max_prompt]
      _u2_l = _enc0.donor_u2.tolist()[:_max_prompt]
      # Replay prompt IDs into stream state so next generated token aligns causally
      for _sid in _s_ids:
        _st.push_small_id(_sid)
    else:
      _s_ids = [b % model_cfg.vocab_size for b in _prompt.encode("utf-8")][:_max_prompt]
      _u0_l = list(_s_ids)
      _u1_l = ([0] + _u0_l[:-1])[:len(_u0_l)]
      _u2_l = ([0, 0] + _u0_l[:-2])[:len(_u0_l)]
      _st = None

    if not _s_ids:
      _s_ids, _u0_l, _u1_l, _u2_l = [0], [0], [0], [0]

    _max_new = min(GEN_MAX_NEW_TOKENS, max(1, _gen_seq_len - len(_s_ids)))
    for _ in range(_max_new):
      cur_len = len(_s_ids)
      pad_n = _gen_seq_len - cur_len
      ids_np = np.asarray(_s_ids + [0] * pad_n, dtype=np.int32)[None, :]
      u0_np = np.asarray(_u0_l + [0] * pad_n, dtype=np.int32)[None, :]
      u1_np = np.asarray(_u1_l + [0] * pad_n, dtype=np.int32)[None, :]
      u2_np = np.asarray(_u2_l + [0] * pad_n, dtype=np.int32)[None, :]
      if _use_donor_inputs:
        de_np, e23_np = donor_bundle.gather_donor_tensors(
            u2_np,
            u1_np,
            u0_np,
            want_donor_embed=_gen_cfg.donor_embed_dim > 0,
            want_engram=_gen_cfg.use_external_engram,
        )
      else:
        de_np = np.zeros((1, _gen_seq_len, max(1, _gen_cfg.donor_embed_dim)), dtype=np.float16)
        e23_np = np.zeros((1, _gen_seq_len, _gen_cfg.external_engram_dim_23), dtype=np.float16)

      logits = _forward_logits(
          _params_gen,
          jnp.asarray(ids_np),
          jnp.asarray(de_np),
          jnp.asarray(e23_np),
      )
      next_id = int(jnp.argmax(logits[0, cur_len - 1, :]))
      _s_ids.append(next_id)
      if _st is not None:
        nu2, nu1, nu0 = _st.push_small_id(next_id)
        _u2_l.append(int(nu2))
        _u1_l.append(int(nu1))
        _u0_l.append(int(nu0))
      else:
        _u2_l.append(_u1_l[-1] if _u1_l else 0)
        _u1_l.append(_u0_l[-1] if _u0_l else 0)
        _u0_l.append(next_id)

    _decoded = (
        donor_bundle.over_tok.decode_small(_s_ids)
        if donor_bundle.over_tok is not None
        else f"<token_ids:{_s_ids[-_max_new:]}>"
    )
    generated_samples.append({"prompt": _prompt, "token_ids": _s_ids, "text": _decoded})
    print(f"\\n[gen] Prompt: {_prompt!r}\\n[gen] Output: {_decoded!r}", flush=True)

donor_bundle.close()
'''


def build_loom_v2_train_notebook() -> dict:
  config_body = _strip_yam_imports((YAM_DIR / "config.py").read_text(encoding="utf-8"))
  nn_ops_body = _strip_yam_imports((YAM_DIR / "nn_ops.py").read_text(encoding="utf-8"))
  tn_gram_body = _strip_yam_imports((YAM_DIR / "tn_gram.py").read_text(encoding="utf-8"))
  tpa_kv_body = _strip_yam_imports((YAM_DIR / "tpa_kv.py").read_text(encoding="utf-8"))
  attention_body = _strip_yam_imports((YAM_DIR / "attention.py").read_text(encoding="utf-8"))
  mamba3_body = _strip_yam_imports((YAM_DIR / "mamba3.py").read_text(encoding="utf-8"))
  model_body = _strip_yam_imports((YAM_DIR / "model.py").read_text(encoding="utf-8"))
  optim_body = _strip_yam_imports((YAM_DIR / "optim.py").read_text(encoding="utf-8"))
  train_body = _strip_yam_imports((YAM_DIR / "train.py").read_text(encoding="utf-8"))
  checkpoint_body = _strip_yam_imports((YAM_DIR / "checkpoint.py").read_text(encoding="utf-8"))
  over_tok_body = _strip_yam_imports((YAM_DIR / "over_tokenizer.py").read_text(encoding="utf-8"))
  loom_v2_body = _strip_yam_imports((YAM_DIR / "loom_v2.py").read_text(encoding="utf-8"))

  cells = [
      _code_cell(CELL_01_HYPERPARAMS, "cell-01-hyperparams"),
      _md_cell(
          "## Loom-YAM v2 — 2-Pass Vertically Looped Kaggle TPU v5e-8 Training Notebook\n\n"
          "Self-contained JAX/Flax training notebook for **2-Pass Vertically Looped Loom-YAM v2** "
          "(`small_150m`, `TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)` → **12 physical / 18 effective layers**, "
          "`~79.5M` non-embed backbone / `~96.3M` total incl. untied `V_out = 16,384` `lm_head` & `embed`, "
          "`fused_full` FFN → M, `loom_d_k = 32`):\n"
          "1. **Zero-Config Donor Handoff**: Attach the Kaggle Dataset(s) created by "
          "`yam_loom_v2_cpu_prep_kaggle.ipynb` under `/kaggle/input/`; Cell 10 auto-discovers "
          "`qwen4_donor_manifest.json` and loads grouped-NF4 Engram (`~10.13 GiB`) + FP16 `embed_tokens` "
          "in **CPU host RAM (0 GiB HBM)**.\n"
          "2. **Multi-Threaded Background CPU Prefetcher**: `LoomDonorPrefetchLoader` overlaps `.bin` / live HF "
          "streaming + parallel Over-Tokenization + bit-exact Qwen4 PLE row hashing + multi-threaded 4-bit "
          "dequantization with TPU steps (and slices bigram `engram_2` on device to avoid duplicate H2D traffic).\n"
          "3. **Full Multi-Session Safety**: `.jax_cache` persistence, weekly TPU quota guard, "
          "`LoomYAMConfig`-safe Orbax auto-resume, SVD `lm_head` warm-start, val eval, plots & greedy generation.",
          "cell-01b-overview",
      ),
      _code_cell(CELL_02_ENV + "\n" + config_body, "cell-02-env-config"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 3: Core Primitives (RMSNorm, Partial RoPE, 4-tap Conv, Block AttnRes)\n"
          "# =============================================================================\n"
          + nn_ops_body,
          "cell-03-nn-ops",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 4: Shared Infrastructure (TN-gram, TPA-KV, Joint Attention, Mamba-3 MIMO)\n"
          "# =============================================================================\n"
          + tn_gram_body
          + "\n\n"
          + tpa_kv_body
          + "\n\n"
          + attention_body
          + "\n\n"
          + mamba3_body,
          "cell-04-primitives",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 5: Chunked Linear Cross-Entropy & YAM v1 Base Reference\n"
          "# =============================================================================\n"
          + model_body,
          "cell-05-model-base",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6: Muon+AdamW Optimizer, ZeRO-1 Sharding, Quota Guard & Orbax Checkpointing\n"
          "# =============================================================================\n"
          + optim_body
          + "\n\n"
          + train_body
          + "\n\n"
          + checkpoint_body,
          "cell-06-optim-ckpt",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 7: Two-Pass OverTokenizer, Bit-Exact Qwen4 PLE Hash & INT4 Dequant\n"
          "# =============================================================================\n"
          + over_tok_body,
          "cell-07-over-tokenizer",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 8: Loom-YAM v2 (2-Pass Looped Trunk, M->TPA, Fused FFN->M, Donor Engram)\n"
          "# =============================================================================\n"
          + loom_v2_body,
          "cell-08-loom-v2",
      ),
      _code_cell(CELL_10_DONOR_AND_PREFETCH, "cell-10-donor-prefetch"),
      _code_cell(CELL_11_TRAIN_LOOP, "cell-11-train-loop"),
      _code_cell(CELL_12_PLOT_AND_GENERATE, "cell-12-plot-generate"),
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
  nb = build_loom_v2_train_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v2 TPU v5e-8 Training notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
