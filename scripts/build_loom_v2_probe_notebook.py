"""Build the self-contained Kaggle Loom-YAM v2 Checkpoint Probe & BPB Analysis Notebook.

Designed to run on a FREE Kaggle GPU (T4x2 / P100 -> 0 TPU quota!), Kaggle TPU v5e-8, or CPU
against the trained `step_006000` checkpoint (`yam2small96m`) and `qwen4-donor-16k` dataset:
  1. Auto-discovers `qwen4_donor_manifest.json` + the newest compatible Orbax checkpoint
     (`step_006000`) under `/kaggle/input` or `/kaggle/working`, restoring 8-chip ZeRO-1
     weights cleanly onto 1-device replicated memory (`bfloat16` on TPU/Ampere+, `float32`
     on T4/P100/CPU to avoid FP16 overflow on BF16-trained weights).
  2. Exact Tokenizer-Invariant Bits-Per-Byte (BPB) Report:
     - Computes exact per-token UTF-8 byte lengths from `qwen4_subset_16k.json` via
       `bpe_str_to_bytes` (zero `U+FFFD` multi-byte split inflation).
     - Calibrates Experiment 02's historical logged Stage-1 (`1.9731` nats/tok) & Stage-2
       (`1.6493` nats/tok) training tails into BPB using measured per-domain `bytes/tok`.
     - Evaluates exact single-document held-out BPB (`all`, `t < 128`, `t >= 128`, `t >= 1024`)
       across `climbmix`, `code`, `finemath`, and `cosmopedia`, plus counterfactual ablations:
       `full_2pass`, `skip_pass2_1pass` (`(0, 1, 2)` + Coda), `no_engram`, `no_donor_embed`,
       and `swa_only_no_global_kv`.
  3. Step-5-Style Dual-Stream (`dx`, `dM`) Functional Similarity & Looped-Layer Analysis:
     - Verifies exact forward parity against `LoomYAMModel.apply` and exact additive closure
       `x_final = sum(dx)`, `M_final = sum(dM)`.
     - Full `18 x 18` layer and `36 x 36` sublayer (`Mixer`, `FFN`) token-wise cosine
       similarity matrices for vector stream `dx` and matrix stream `dM` (Frobenius cosine).
     - Dedicated Pass-1 (`L03..L08`) vs. Pass-2 (`L09..L14`) same-weight comparison
       (`cos(dx_p1, dx_p2)`, `cos_F(dM_p1, dM_p2)`, norm ratios, `32`-slot write-port overlap,
       and dynamic-vs-static port ratio).
     - Exact linear `MRead` causal attribution (`sum_{s < j} A_{j <- s} == 100%`) testing
       whether Pass 2 genuinely reads Pass 1's `M` writes (serial latent reasoning) vs.
       writing parallel slots read only by TPA-KV / Coda (depth-to-width collapse in `M`).
     - Per-layer Logit-Lens BPB trajectory (`Init -> ExtEngram -> L00..L17`) and `0:d_rope`
       vs. `d_rope:d_h` `q_m / w_q_ctrl` norm ratio audit for Loom-YAM v3 planning.

Usage:
  python scripts/build_loom_v2_probe_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v2_probe_kaggle.ipynb"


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


CELL_01_CONFIG = '''\
# =============================================================================
# CELL 1: LOOM-YAM v2 CHECKPOINT PROBE & BPB REPORT CONFIG (Edit ONLY this cell!)
# =============================================================================
# Runs on a FREE Kaggle GPU (T4x2 / P100 -> 0 TPU quota!), TPU v5e-8, or CPU.
# Attach:
#   1. Your Qwen4 donor dataset (`qwen4_donor_manifest.json`) under `/kaggle/input/`
#   2. Your trained Loom-YAM v2 checkpoint dataset (`step_006000`) under `/kaggle/input/`

MODEL_PRESET = "small_150m"
QUICK_TINY_TEST = False

# --- 1. Architecture (must match the trained checkpoint; auto-synced with donor manifest) ---
VOCAB_SIZE = 16_384
SEQ_LEN = 2048
CHUNK_SIZE = 128

D_MODEL = 512
N_LAYERS = 12
N_BLOCKS = 4
DROP_LAST_BLOCK_FROM_KV = True
TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)  # 12 physical -> 18 effective layers (2-pass loop over Blocks 1 & 2)

LOOM_D_K = 32
LOOM_CTRL_RANK = 256
LOOM_DYN_GATE_INIT_BIAS = -3.0
LOOM_MSHIFT_AT_BLOCK_START = True

USE_MAMBA3_FIRST_LAYER = True
MAMBA3_D_STATE = 64
MAMBA3_EXPAND = 2
MAMBA3_HEADDIM = 128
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
FFN_M_MODE = "fused_full"
FFN_M_WRITES = 8
FFN_ACT_CAP = 0.0

TPA_RANK_K = 4
TPA_RANK_V = 4
KV_HOP_GAMMA = 1.0

USE_EXTERNAL_ENGRAM = True
EXTERNAL_ENGRAM_LAYER = 2
EXTERNAL_ENGRAM_DIM_23 = 2048
EXTERNAL_ENGRAM_DIM_2 = 1024
EXTERNAL_ENGRAM_M_WRITES = 4
EXTERNAL_ENGRAM_CONV_KERNEL = 4
DONOR_EMBED_DIM = 2048
TIE_EMBEDDINGS = False

# Probe dtype: "auto" -> bfloat16 on TPU/Ampere+, float32 on T4/P100/CPU
# (avoids float16 overflow when probing bfloat16-trained checkpoints on T4!)
PROBE_DTYPE = "auto"

# --- 2. Checkpoint & Donor Discovery ---
CKPT_PATH = None                # Optional explicit path to `.../step_006000`
CKPT_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/checkpoints",
)
ALLOW_RANDOM_INIT_FALLBACK = False  # Set True ONLY to dry-run without a mounted checkpoint

DONOR_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/qwen4_donor_16k",
)
AUTO_SYNC_VOCAB_FROM_DONOR = True
PRELOAD_DONOR_TO_RAM = "auto"   # Preloads ~11 GiB donor tables only when MemAvailable >= 32 GiB (safe on 30 GiB T4!)
GATHER_WORKERS = 0

# --- 3. Held-Out Single-Doc BPB & Step-5 Functional Similarity Probe ---
EVAL_SEQS_PER_DOMAIN = 16       # 16 x 4 = 64 single-doc seqs (~131k tok) for held-out BPB & counterfactual ablations
PROBE_SEQS_PER_DOMAIN = 4       # 4 x 4 = 16 single-doc seqs (~32.8k tok) for 18x18 & 36x36 dual-stream similarity
EVAL_BATCH_SIZE = 4
CPU_FAST_AUTO_SCALE = True      # On CPU backend, auto-cap to 8/2 seqs/domain (~15-20 min total on 4-vCPU Kaggle CPU)
MIN_SINGLE_DOC_TOKENS = 512     # Strictly single-document eval (right-padded + masked; ZERO cross-doc packing!)
EVAL_SHARD_SEED = 999_999       # Jumps to untouched HF Parquet/JSONL shards (zero overlap with shard-0 training)
HF_TOKEN = None

DATA_MIX = [
    {"name": "climbmix",   "weight": 0.55, "stage2_weight": 0.20, "repo": "karpathy/climbmix-400b-shuffle", "config": None,             "split": "train", "text_field": "text"},
    {"name": "code",       "weight": 0.20, "stage2_weight": 0.30, "repo": "codeparrot/codeparrot-clean",     "config": None,             "split": "train", "text_field": "content"},
    {"name": "finemath",   "weight": 0.15, "stage2_weight": 0.30, "repo": "HuggingFaceTB/finemath",          "config": "finemath-3plus", "split": "train", "text_field": "text"},
    {"name": "cosmopedia", "weight": 0.10, "stage2_weight": 0.20, "repo": "HuggingFaceTB/smollm-corpus",     "config": "cosmopedia-v2",  "split": "train", "text_field": "text"},
]

# Experiment 02 logged training-tail nats/tok (auto-calibrated to BPB once exact bytes/tok is measured!)
EXP02_STAGE1_TAIL_NATS = 1.9731  # steps 4900..5400 mean
EXP02_STAGE2_TAIL_NATS = 1.6493  # steps 5900..6000 mean

OUT_DIR = "/kaggle/working/loom_v2_probe"
AUTO_INSTALL_DEPS = True
SEED = 42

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
  EVAL_SEQS_PER_DOMAIN = 2
  PROBE_SEQS_PER_DOMAIN = 1
  EVAL_BATCH_SIZE = 2
  MIN_SINGLE_DOC_TOKENS = 12
  GATHER_WORKERS = 1
  ALLOW_RANDOM_INIT_FALLBACK = True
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
'''


CELL_02_ENV = '''\
# =============================================================================
# CELL 2: Environment, Safe Probe Dtype Selection & Imports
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

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import flax
import flax.linen as nn
import optax

if HF_TOKEN is None:
  HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

if AUTO_INSTALL_DEPS and not QUICK_TINY_TEST:
  _opt_mods = ["regex", "datasets", "orbax", "matplotlib"]
  _missing = []
  for _m in _opt_mods:
    try:
      __import__(_m)
    except ImportError:
      _missing.append("orbax-checkpoint" if _m == "orbax" else _m)
  if _missing:
    print("Installing optional packages:", _missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

_backend = jax.default_backend()
_devs = jax.devices()
_dev_kind = str(getattr(_devs[0], "device_kind", "")).lower()

if PROBE_DTYPE == "auto":
  if _backend == "tpu":
    ACTIVE_DTYPE = "bfloat16"
  elif _backend == "gpu":
    # Keep float32 on T4/P100/2080 so bfloat16-trained checkpoints never overflow float16 (65504)!
    ACTIVE_DTYPE = "float32" if any(k in _dev_kind for k in ("t4", "p100", "2080", "v100")) else "bfloat16"
  else:
    ACTIVE_DTYPE = "float32"
else:
  ACTIVE_DTYPE = PROBE_DTYPE

OUT_PATH = Path(OUT_DIR)
OUT_PATH.mkdir(parents=True, exist_ok=True)

if _backend == "cpu" and not QUICK_TINY_TEST and CPU_FAST_AUTO_SCALE:
  _orig_eval, _orig_probe = EVAL_SEQS_PER_DOMAIN, PROBE_SEQS_PER_DOMAIN
  EVAL_SEQS_PER_DOMAIN = min(EVAL_SEQS_PER_DOMAIN, 8)
  PROBE_SEQS_PER_DOMAIN = min(PROBE_SEQS_PER_DOMAIN, 2)
  EVAL_BATCH_SIZE = min(EVAL_BATCH_SIZE, EVAL_SEQS_PER_DOMAIN)
  if (EVAL_SEQS_PER_DOMAIN, PROBE_SEQS_PER_DOMAIN) != (_orig_eval, _orig_probe):
    print(
        f"[cpu] CPU_FAST_AUTO_SCALE active: EVAL_SEQS_PER_DOMAIN={EVAL_SEQS_PER_DOMAIN} "
        f"(was {_orig_eval}), PROBE_SEQS_PER_DOMAIN={PROBE_SEQS_PER_DOMAIN} (was {_orig_probe}). "
        "Set CPU_FAST_AUTO_SCALE = False for full GPU/TPU counts.",
        flush=True,
    )

print(f"JAX {jax.__version__} | Flax {flax.__version__}")
print(f"Backend: {_backend} | Device kind: {_dev_kind or 'cpu'} | Devices: {len(_devs)} | Probe dtype: {ACTIVE_DTYPE}")
'''


CELL_08_LOAD_DONOR_AND_CKPT = '''\
# =============================================================================
# CELL 8: Donor Bundle Discovery, Exact Token Byte LUT & Orbax Checkpoint Restore
# =============================================================================
def _should_preload_donor_ram() -> bool:
  if PRELOAD_DONOR_TO_RAM is True:
    return True
  if PRELOAD_DONOR_TO_RAM is False or QUICK_TINY_TEST:
    return False
  try:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
      if line.startswith("MemAvailable:"):
        avail_gib = int(line.split()[1]) / (1024 * 1024)
        return avail_gib >= 32.0
  except Exception:
    pass
  return False


def _sequential_gather_rows(
    arr: np.ndarray,
    sorted_unique_rows: np.ndarray,
    chunk_bytes: int = 64 * 1024 * 1024,
    label: str = "",
) -> np.ndarray:
  """Gather `sorted_unique_rows` from `arr`, streaming 64 MiB sequential chunks if `arr` is a large memmap.

  Avoids millions of random 4 KiB page faults on FUSE-mounted `/kaggle/input` datasets while keeping
  peak temporary RAM bounded to `chunk_bytes` (~64 MiB).
  """
  rows = np.asarray(sorted_unique_rows, dtype=np.int64)
  row_shape = arr.shape[1:]
  if rows.size == 0:
    return np.empty((0,) + row_shape, dtype=arr.dtype)

  if (
      not isinstance(arr, np.memmap)
      or arr.nbytes <= chunk_bytes
      or not arr.flags.c_contiguous
      or getattr(arr, "filename", None) is None
  ):
    return np.asarray(arr[rows])

  n_rows = int(arr.shape[0])
  row_bytes = (int(np.prod(row_shape)) if row_shape else 1) * int(arr.dtype.itemsize)
  rows_per_chunk = max(1, int(chunk_bytes) // max(row_bytes, 1))
  base_offset = int(getattr(arr, "offset", 0))
  out = np.empty((int(rows.size),) + row_shape, dtype=arr.dtype)

  t0 = time.perf_counter()
  bytes_read = 0
  next_log_bytes = 2 * 1024 * 1024 * 1024  # log every ~2 GiB streamed
  with open(arr.filename, "rb") as f:
    for r0 in range(0, n_rows, rows_per_chunk):
      r1 = min(r0 + rows_per_chunk, n_rows)
      i0 = int(np.searchsorted(rows, r0, side="left"))
      i1 = int(np.searchsorted(rows, r1, side="left"))
      if i0 >= i1:
        continue
      n_read = (r1 - r0) * row_bytes
      f.seek(base_offset + r0 * row_bytes)
      buf = f.read(n_read)
      if len(buf) != n_read:
        raise EOFError(f"Short read on {arr.filename}: expected {n_read} bytes, got {len(buf)}")
      chunk_arr = np.frombuffer(buf, dtype=arr.dtype).reshape((r1 - r0,) + row_shape)
      out[i0:i1] = chunk_arr[rows[i0:i1] - r0]
      bytes_read += n_read
      if label and bytes_read >= next_log_bytes:
        dt = max(time.perf_counter() - t0, 1e-6)
        print(
            f"[donor] Sequential stream {label}: {bytes_read / (1024 ** 3):.1f}/{arr.nbytes / (1024 ** 3):.1f} GiB "
            f"({bytes_read / (1024 ** 2 * dt):.0f} MiB/s, {dt:.1f}s)",
            flush=True,
        )
        next_log_bytes += 2 * 1024 * 1024 * 1024

  if label:
    dt = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[donor] Streamed {label}: {int(rows.size):,d} unique rows from {bytes_read / (1024 ** 3):.2f} GiB "
        f"in {dt:.1f}s ({bytes_read / (1024 ** 2 * dt):.0f} MiB/s)",
        flush=True,
    )
  return out


class DonorArtifactBundle:
  """Auto-discovered Qwen4 donor bundle kept strictly in CPU host RAM / OS page cache (0 GiB VRAM)."""

  def __init__(self) -> None:
    self.manifests: list[tuple[Path, dict[str, Any]]] = []
    self.over_tok: OverTokenizer | None = None
    self.donor_vocab_size: int | None = None
    self.small_vocab_size: int | None = None
    self.donor_embed_mm: np.ndarray | None = None
    self.donor_embed_dim: int = 0

    self.engram_packed_mm: np.ndarray | None = None
    self.engram_scales_mm: np.ndarray | None = None
    self.engram_quant_format: str = "int4_row"
    self.engram_group_size: int = 32
    self.engram_multipliers: np.ndarray | None = None
    self.engram_head_vocabs: np.ndarray | None = None
    self.engram_head_offsets: np.ndarray | None = None
    self.engram_heads_per_ngram: int = 8
    self.engram_n_heads: int = 16
    self.engram_head_dim: int = 128
    self.fallback_donor_dim: int = 1
    self.fallback_engram_dim: int = 1

    _cpu_n = os.cpu_count() or 4
    self.gather_workers: int = int(GATHER_WORKERS) if int(GATHER_WORKERS) > 0 else min(8, _cpu_n)
    self._gather_pool: ThreadPoolExecutor | None = None

  def close(self) -> None:
    if self._gather_pool is not None:
      self._gather_pool.shutdown(wait=False)
      self._gather_pool = None

  @classmethod
  def discover(cls, search_dirs: Sequence[str | Path], max_depth: int = 8) -> "DonorArtifactBundle":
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

      if bundle.over_tok is None:
        dt_file = data.get("donor_tokenizer_file")
        st_file = data.get("subset_tokenizer_file")
        if dt_file and st_file and (base_dir / dt_file).is_file() and (base_dir / st_file).is_file():
          donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(base_dir / dt_file)
          bundle.over_tok = OverTokenizer.load_with_donor(base_dir / st_file, donor_bpe)

      de_meta = data.get("donor_embed")
      if bundle.donor_embed_mm is None and isinstance(de_meta, dict) and de_meta.get("file"):
        de_path = base_dir / de_meta["file"]
        if de_path.is_file():
          if _should_preload_donor_ram():
            _t0 = time.perf_counter()
            bundle.donor_embed_mm = np.load(de_path, mmap_mode=None)
            print(f"[donor] Preloaded {de_path.name} into RAM in {time.perf_counter() - _t0:.1f}s", flush=True)
          else:
            bundle.donor_embed_mm = np.load(de_path, mmap_mode="r")
          bundle.donor_embed_dim = int(bundle.donor_embed_mm.shape[1])

      eg_meta = data.get("engram_4bit") or data.get("engram_int4")
      if bundle.engram_packed_mm is None and isinstance(eg_meta, dict) and eg_meta.get("packed_file"):
        pk_path = base_dir / eg_meta["packed_file"]
        sc_path = base_dir / eg_meta["scales_file"]
        if pk_path.is_file() and sc_path.is_file():
          n_rows = int(eg_meta["num_rows"])
          h_dim = int(eg_meta["head_dim"])
          if _should_preload_donor_ram():
            _t0 = time.perf_counter()
            bundle.engram_packed_mm = np.fromfile(pk_path, dtype=np.uint8).reshape(n_rows, h_dim // 2)
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode=None)
            print(f"[donor] Preloaded {pk_path.name} into RAM in {time.perf_counter() - _t0:.1f}s", flush=True)
          else:
            bundle.engram_packed_mm = np.memmap(pk_path, dtype=np.uint8, mode="r", shape=(n_rows, h_dim // 2))
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode="r")
          bundle.engram_quant_format = str(eg_meta.get("quant_format", "int4_row"))
          bundle.engram_group_size = int(eg_meta.get("group_size", 32))
          bundle.engram_multipliers = np.asarray(eg_meta["multipliers"], dtype=np.int64)
          bundle.engram_head_vocabs = np.asarray(eg_meta["head_vocabs"], dtype=np.int64)
          bundle.engram_head_offsets = np.asarray(eg_meta["head_offsets"], dtype=np.int64)
          bundle.engram_heads_per_ngram = int(eg_meta.get("heads_per_ngram", len(bundle.engram_head_vocabs) // 2))
          bundle.engram_n_heads = int(eg_meta.get("n_heads", len(bundle.engram_head_vocabs)))
          bundle.engram_head_dim = h_dim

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
    lead = u0.shape
    do_de = bool(want_donor_embed and self.has_donor_embed)
    do_eg = bool(want_engram and self.has_engram)
    de_w = self.donor_embed_dim if do_de else max(1, int(self.fallback_donor_dim))
    eg_w = self.engram_dim_23 if do_eg else max(1, int(self.fallback_engram_dim))
    if not do_de and not do_eg:
      return np.zeros(lead + (de_w,), dtype=np.float16), np.zeros(lead + (eg_w,), dtype=np.float16)

    u0_f = np.asarray(u0, dtype=np.int64).reshape(-1)
    u1_f = np.asarray(u1, dtype=np.int64).reshape(-1)
    u2_f = np.asarray(u2, dtype=np.int64).reshape(-1)
    n_tok = int(u0_f.shape[0])

    donor_emb_f = np.empty((n_tok, de_w), dtype=np.float16) if do_de else np.zeros((n_tok, de_w), dtype=np.float16)
    e23_f = np.empty((n_tok, eg_w), dtype=np.float16) if do_eg else np.zeros((n_tok, eg_w), dtype=np.float16)
    max_emb_id = (self.donor_embed_mm.shape[0] - 1) if do_de else 0

    def _fill_slice(bounds: tuple[int, int]) -> None:
      s0, s1 = bounds
      if do_de:
        donor_emb_f[s0:s1] = self.donor_embed_mm[np.clip(u0_f[s0:s1], 0, max_emb_id)]
      if do_eg:
        rows_s = compute_qwen4_ple_rows(
            u2_f[s0:s1], u1_f[s0:s1], u0_f[s0:s1],
            multipliers=self.engram_multipliers,
            head_vocabs=self.engram_head_vocabs,
            head_offsets=self.engram_head_offsets,
            heads_per_ngram=self.engram_heads_per_ngram,
        )
        vals_s = gather_dequant_4bit_rows(
            self.engram_packed_mm, self.engram_scales_mm, rows_s,
            quant_format=self.engram_quant_format,
            group_size=self.engram_group_size,
            out_dtype=np.float16,
        )
        e23_f[s0:s1] = vals_s.reshape(s1 - s0, self.engram_dim_23)

    if self.gather_workers > 1 and n_tok >= 4096:
      if self._gather_pool is None:
        self._gather_pool = ThreadPoolExecutor(max_workers=self.gather_workers, thread_name_prefix="probe-gather")
      chunk = (n_tok + self.gather_workers - 1) // self.gather_workers
      list(self._gather_pool.map(_fill_slice, [(i, min(i + chunk, n_tok)) for i in range(0, n_tok, chunk)]))
    else:
      _fill_slice((0, n_tok))

    return (
        donor_emb_f.reshape(lead + (de_w,)),
        e23_f.reshape(lead + (eg_w,)),
    )

  def pregather_eval_splits(
      self,
      splits: dict[str, Any],
      want_donor_embed: bool,
      want_engram: bool,
      chunk_bytes: int = 64 * 1024 * 1024,
  ) -> None:
    """Gather & cache float16 donor tensors for every eval split in ONE sequential pass.

    Eliminates repeated random page-fault storms across FUSE-mounted `/kaggle/input` memmaps
    when running 5 ablation modes + the Step-5 probe (caching ~512 MiB-1 GiB total in host RAM).
    """
    t0 = time.perf_counter()
    do_de = bool(want_donor_embed and self.has_donor_embed)
    do_eg = bool(want_engram and self.has_engram)
    de_w = self.donor_embed_dim if do_de else max(1, int(self.fallback_donor_dim))
    eg_w = self.engram_dim_23 if do_eg else max(1, int(self.fallback_engram_dim))

    dom_names = list(splits.keys())
    shapes = {d: splits[d].u0.shape for d in dom_names}
    tok_counts = {d: int(splits[d].u0.size) for d in dom_names}

    if do_de:
      max_emb_id = self.donor_embed_mm.shape[0] - 1
      all_u0 = np.concatenate(
          [np.clip(np.asarray(splits[d].u0, dtype=np.int64).reshape(-1), 0, max_emb_id) for d in dom_names],
          axis=0,
      )
      uniq_u0, inv_u0 = np.unique(all_u0, return_inverse=True)
      u_de = _sequential_gather_rows(
          self.donor_embed_mm, uniq_u0, chunk_bytes=chunk_bytes, label="donor_embed"
      ).astype(np.float16, copy=False)
      off = 0
      for d in dom_names:
        nt = tok_counts[d]
        splits[d].donor_embeds = u_de[inv_u0[off : off + nt]].reshape(shapes[d] + (de_w,))
        off += nt
      del all_u0, uniq_u0, inv_u0, u_de
    else:
      for d in dom_names:
        splits[d].donor_embeds = np.zeros(shapes[d] + (de_w,), dtype=np.float16)

    uniq_eg_str = "disabled"
    if do_eg:
      rows_parts = []
      for d in dom_names:
        sp = splits[d]
        rows_parts.append(
            compute_qwen4_ple_rows(
                np.asarray(sp.u2, dtype=np.int64).reshape(-1),
                np.asarray(sp.u1, dtype=np.int64).reshape(-1),
                np.asarray(sp.u0, dtype=np.int64).reshape(-1),
                multipliers=self.engram_multipliers,
                head_vocabs=self.engram_head_vocabs,
                head_offsets=self.engram_head_offsets,
                heads_per_ngram=self.engram_heads_per_ngram,
            )
        )
      all_rows = np.concatenate(rows_parts, axis=0)  # [N_all_tok, n_heads]
      del rows_parts
      n_heads = int(all_rows.shape[1])
      uniq_rows, inv_rows = np.unique(all_rows.reshape(-1), return_inverse=True)
      uniq_eg_str = f"{int(uniq_rows.size):,d}/{int(all_rows.size):,d}"
      del all_rows
      u_packed = _sequential_gather_rows(
          self.engram_packed_mm, uniq_rows, chunk_bytes=chunk_bytes, label="engram_4bit"
      )
      u_scales = _sequential_gather_rows(
          self.engram_scales_mm, uniq_rows, chunk_bytes=chunk_bytes, label="engram_scales"
      )
      u_vals = gather_dequant_4bit_rows(
          u_packed, u_scales, np.arange(int(uniq_rows.size), dtype=np.int64),
          quant_format=self.engram_quant_format,
          group_size=self.engram_group_size,
          out_dtype=np.float16,
      )
      del u_packed, u_scales, uniq_rows
      off = 0
      for d in dom_names:
        nt = tok_counts[d]
        n_idx = nt * n_heads
        splits[d].engram_23 = u_vals[inv_rows[off : off + n_idx]].reshape(shapes[d] + (eg_w,))
        off += n_idx
      del u_vals, inv_rows
    else:
      for d in dom_names:
        splits[d].engram_23 = np.zeros(shapes[d] + (eg_w,), dtype=np.float16)

    cached_mib = sum(
        int(splits[d].donor_embeds.nbytes) + int(splits[d].engram_23.nbytes) for d in dom_names
    ) / (1024 ** 2)
    print(
        f"[donor] Pre-gathered & cached all eval splits in {time.perf_counter() - t0:.1f}s "
        f"({cached_mib:.1f} MiB float16 RAM | unique engram rows={uniq_eg_str})",
        flush=True,
    )


donor_bundle = DonorArtifactBundle.discover(DONOR_SEARCH_DIRS)
print(
    f"[donor] Discovered {len(donor_bundle.manifests)} manifest(s) | "
    f"over_tok={donor_bundle.over_tok is not None} | "
    f"has_donor_embed={donor_bundle.has_donor_embed} | "
    f"has_engram={donor_bundle.has_engram}",
    flush=True,
)
_eff_vocab_size = (
    int(donor_bundle.small_vocab_size)
    if (AUTO_SYNC_VOCAB_FROM_DONOR and donor_bundle.small_vocab_size is not None)
    else int(VOCAB_SIZE)
)
# Match train builder exactly: only enable donor_embed_proj when donor embeddings are actually mounted
_eff_donor_embed_dim = (
    int(donor_bundle.donor_embed_dim)
    if (DONOR_EMBED_DIM > 0 and donor_bundle.has_donor_embed)
    else 0
)
if DONOR_EMBED_DIM > 0 and not donor_bundle.has_donor_embed:
  print(
      "[donor] WARNING: DONOR_EMBED_DIM > 0 but no donor_embed_fp16.npy was found under "
      f"{DONOR_SEARCH_DIRS}; setting effective donor_embed_dim=0 to match train builder.",
      flush=True,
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
donor_bundle.fallback_donor_dim = max(1, model_cfg.donor_embed_dim)
donor_bundle.fallback_engram_dim = max(1, model_cfg.external_engram_dim_23)

# Build exact per-token UTF-8 byte-length table (zero multi-byte U+FFFD replacement distortion!)
if donor_bundle.over_tok is not None:
  _sbpe = donor_bundle.over_tok.small_bpe
  token_byte_lens = np.zeros((model_cfg.vocab_size,), dtype=np.int32)
  for _tid, _tok in _sbpe.id_to_token.items():
    if 0 <= int(_tid) < model_cfg.vocab_size and _tok not in _sbpe.special_tokens:
      token_byte_lens[int(_tid)] = len(bpe_str_to_bytes(_tok))
  print(
      f"[tokenizer] Loaded exact byte-length LUT from qwen4_subset_16k: "
      f"vocab={model_cfg.vocab_size:,d}, mean_vocab_tok_bytes={token_byte_lens.mean():.2f}, "
      f"max_tok_bytes={int(token_byte_lens.max())}",
      flush=True,
  )
else:
  token_byte_lens = np.ones((model_cfg.vocab_size,), dtype=np.int32)
  print("[tokenizer] No donor subset tokenizer mounted; defaulting token_byte_lens = 1 byte/tok.", flush=True)

# Restore newest compatible Orbax checkpoint onto 1-device replicated memory
probe_mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
rep_sharding = NamedSharding(probe_mesh, P())
_model = LoomYAMModel(model_cfg)

ckpt_cand = resolve_resume_checkpoint(
    resume_ckpt_path=CKPT_PATH,
    auto_resume_latest=True,
    search_dirs=CKPT_SEARCH_DIRS,
    model_cfg=model_cfg,
    verbose=True,
)
if ckpt_cand is not None:
  _t_ck0 = time.perf_counter()
  # Build target pytree via jax.eval_shape (<1s) instead of full PRNG init (~85s on CPU)
  _param_shapes = jax.eval_shape(
      lambda k: _model.init(k, jnp.zeros((1, model_cfg.seq_len), dtype=jnp.int32))["params"],
      jax.random.PRNGKey(SEED),
  )
  params_fp32 = jax.tree.map(
      lambda s: jax.device_put(jnp.zeros(s.shape, dtype=s.dtype), rep_sharding),
      _param_shapes,
  )
  _, params_fp32, _ = restore_checkpoint(
      ckpt_cand.path,
      jnp.array(0, dtype=jnp.int32),
      params_fp32,
      None,
      load_weights_only=True,
  )
  restored_step = int(ckpt_cand.step)
  restored_ckpt_path = str(ckpt_cand.path)
  print(
      f"[ckpt] Restored weights from {restored_ckpt_path} (step={restored_step}) "
      f"in {time.perf_counter() - _t_ck0:.1f}s!",
      flush=True,
  )
elif ALLOW_RANDOM_INIT_FALLBACK:
  @jax.jit(out_shardings=rep_sharding)
  def _init_replicated_params(rng_key):
    return _model.init(rng_key, jnp.zeros((1, model_cfg.seq_len), dtype=jnp.int32))["params"]

  params_fp32 = _init_replicated_params(jax.random.PRNGKey(SEED))
  restored_step = 0
  restored_ckpt_path = "random_init_fallback"
  print("[ckpt] WARNING: No checkpoint found; running on freshly initialized weights (fallback enabled).", flush=True)
else:
  raise FileNotFoundError(
      f"No compatible Loom-YAM v2 Orbax checkpoint found in {CKPT_SEARCH_DIRS}. "
      "Attach your saved training output Dataset (containing `step_006000`) under `/kaggle/input/` "
      "or set `CKPT_PATH` explicitly."
  )

# Match exact training compute precision rule (small norms/ports/gates stay float32, matrices use ACTIVE_DTYPE)
params_compute = jax.tree.map(
    lambda x: jax.device_put(
        x.astype(jnp.float32 if x.size <= 65_536 else model_cfg.dtype), rep_sharding
    ),
    params_fp32,
)
param_counts = count_loom_parameters(params_fp32)
print("[params]", {k: f"{v / 1e6:.2f}M" for k, v in param_counts.items()}, flush=True)
'''


CELL_09_SINGLE_DOC_BPB_AND_ABLATIONS = '''\
# =============================================================================
# CELL 9: Single-Document Held-Out Dataset, Exact BPB Report & Counterfactuals
# =============================================================================
@dataclass
class DomainEvalSplit:
  name: str
  input_ids: np.ndarray        # [N, T] int32
  targets: np.ndarray          # [N, T] int32
  valid_mask: np.ndarray       # [N, T] bool (strictly single-doc valid positions; 0 cross-doc packing!)
  target_bytes: np.ndarray     # [N, T] int32 (exact UTF-8 byte count of each target token)
  u2: np.ndarray               # [N, T] int32
  u1: np.ndarray               # [N, T] int32
  u0: np.ndarray               # [N, T] int32
  stream_mean_doc_tokens: float
  stream_mean_doc_bytes: float
  stream_bytes_per_tok: float
  donor_embeds: np.ndarray | None = None  # [N, T, D_de] float16 (pre-gathered once!)
  engram_23: np.ndarray | None = None     # [N, T, D_eg] float16 (pre-gathered once!)


def _count_raw_doc_tokens_and_bytes(text: str) -> tuple[int, int]:
  """Exact unfiltered document `(n_small_tokens, utf8_bytes)` matching training stream packing."""
  if donor_bundle.over_tok is not None:
    s_ids = donor_bundle.over_tok.encode(text, add_eos=False).small_ids
    if s_ids.size == 0:
      return 0, 0
    return int(s_ids.shape[0]), int(np.sum(token_byte_lens[s_ids]))
  n_b = len(text.encode("utf-8"))
  return n_b, n_b


def _encode_single_doc_window(
    text: str,
    seq_len: int,
    min_tok: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
  """Encode ONE document with zero cross-doc packing; right-pad if `min_tok <= L < seq_len + 1`."""
  if donor_bundle.over_tok is not None:
    enc = donor_bundle.over_tok.encode(text, add_eos=False)
    s_ids = enc.small_ids.astype(np.int32)
    u0 = enc.donor_u0.astype(np.int32)
    u1 = enc.donor_u1.astype(np.int32)
    u2 = enc.donor_u2.astype(np.int32)
  else:
    raw_b = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32) % model_cfg.vocab_size
    s_ids = raw_b
    u0 = raw_b
    u1 = np.concatenate([np.zeros((1,), dtype=np.int32), u0[:-1]])
    u2 = np.concatenate([np.zeros((2,), dtype=np.int32), u0[:-2]])

  n_tok = int(s_ids.shape[0])
  if n_tok < min_tok + 1:
    return None

  use_n = min(n_tok, seq_len + 1)
  n_pred = use_n - 1  # number of valid (input -> target) pairs strictly inside this single document

  x = np.zeros((seq_len,), dtype=np.int32)
  y = np.zeros((seq_len,), dtype=np.int32)
  vmask = np.zeros((seq_len,), dtype=bool)
  u0_w = np.zeros((seq_len,), dtype=np.int32)
  u1_w = np.zeros((seq_len,), dtype=np.int32)
  u2_w = np.zeros((seq_len,), dtype=np.int32)

  x[:n_pred] = s_ids[:n_pred]
  y[:n_pred] = s_ids[1:use_n]
  vmask[:n_pred] = True
  u0_w[:n_pred] = u0[:n_pred]
  u1_w[:n_pred] = u1[:n_pred]
  u2_w[:n_pred] = u2[:n_pred]
  t_bytes = np.where(vmask, token_byte_lens[y], 0).astype(np.int32)
  return x, y, vmask, t_bytes, u2_w, u1_w, u0_w


def _collect_heldout_single_doc_splits(n_seqs_per_domain: int) -> dict[str, DomainEvalSplit]:
  splits: dict[str, DomainEvalSplit] = {}
  if QUICK_TINY_TEST:
    synth_templates = {
        "climbmix": "The recurrent transformer caches compact global keys across every chunk of prose. ",
        "code": "def fibonacci(n):\\n    a, b = 0, 1\\n    for _ in range(n):\\n        a, b = b, a + b\\n    return a\\n",
        "finemath": "Theorem 1. For every integer n >= 1, sum_{k=1}^n k = n * (n + 1) / 2 by induction. ",
        "cosmopedia": "Chapter 3: Matrix Memory Streams. A dual-stream neural architecture separates control from memory. ",
    }
    for d_idx, spec in enumerate(DATA_MIX):
      dname = spec["name"]
      base_txt = synth_templates.get(dname, "Synthetic evaluation document. ")
      xs, ys, vms, tbs, u2s, u1s, u0s = [], [], [], [], [], [], []
      raw_tok_sum, raw_byte_sum = 0, 0
      for i in range(n_seqs_per_domain):
        # Mix full-length docs (i even) and right-padded shorter docs (i odd) so padding, all-pad chunks & cohort masks are exercised
        if i % 2 == 1 and model_cfg.seq_len >= 24:
          target_max_tok = max(MIN_SINGLE_DOC_TOKENS + 2, model_cfg.seq_len // 2)
          doc = base_txt
          while len(doc) > MIN_SINGLE_DOC_TOKENS + 1:
            rt_try, _ = _count_raw_doc_tokens_and_bytes(doc)
            if rt_try <= target_max_tok:
              break
            doc = doc[:-1]
        else:
          doc = (base_txt * 8) + f" [domain={dname} doc={i} seed={d_idx}]"
        rt, rb = _count_raw_doc_tokens_and_bytes(doc)
        raw_tok_sum += rt
        raw_byte_sum += rb
        packed = _encode_single_doc_window(doc, model_cfg.seq_len, MIN_SINGLE_DOC_TOKENS)
        assert packed is not None
        x, y, vm, tb, u2, u1, u0 = packed
        xs.append(x); ys.append(y); vms.append(vm); tbs.append(tb)
        u2s.append(u2); u1s.append(u1); u0s.append(u0)
      n_d = max(len(xs), 1)
      splits[dname] = DomainEvalSplit(
          name=dname,
          input_ids=np.stack(xs),
          targets=np.stack(ys),
          valid_mask=np.stack(vms),
          target_bytes=np.stack(tbs),
          u2=np.stack(u2s),
          u1=np.stack(u1s),
          u0=np.stack(u0s),
          stream_mean_doc_tokens=float(raw_tok_sum) / n_d,
          stream_mean_doc_bytes=float(raw_byte_sum) / n_d,
          stream_bytes_per_tok=float(raw_byte_sum) / max(float(raw_tok_sum), 1.0),
      )
    return splits

  from datasets import load_dataset

  max_scan_docs = max(500, int(n_seqs_per_domain) * 200)
  calib_doc_cap = max(64, int(n_seqs_per_domain) * 4)

  for d_idx, spec in enumerate(DATA_MIX):
    dname = spec["name"]
    t_d0 = time.perf_counter()
    ds = load_dataset(
        spec["repo"],
        spec.get("config"),
        split=spec.get("split", "train"),
        streaming=True,
        token=HF_TOKEN,
    )
    # Strictly isolate from sequential shard-0 training by selecting the LAST shard whenever multi-shard!
    n_shards = int(getattr(ds, "n_shards", 1) or 1)
    if n_shards > 1:
      ds = ds.shard(num_shards=n_shards, index=n_shards - 1)
      shard_note = f"shard={n_shards - 1}/{n_shards} (disjoint from shard-0)"
    else:
      ds = ds.skip(5_000)
      shard_note = "single-shard (skipped first 5,000 docs)"
      print(f"[eval data] WARNING: {dname} exposes only 1 shard; skipping first 5,000 docs.", flush=True)

    ds = ds.shuffle(seed=int(EVAL_SHARD_SEED) + d_idx * 97, buffer_size=64)
    it = iter(ds)
    field = spec.get("text_field", "text")
    min_chars = int(MIN_SINGLE_DOC_TOKENS * 2.2)

    xs, ys, vms, tbs, u2s, u1s, u0s = [], [], [], [], [], [], []
    raw_tok_sum, raw_byte_sum, raw_doc_cnt = 0, 0, 0
    scanned = 0
    while (len(xs) < n_seqs_per_domain or raw_doc_cnt < min(calib_doc_cap, max_scan_docs)) and scanned < max_scan_docs:
      try:
        row = next(it)
      except StopIteration:
        print(f"[eval data] WARNING: {dname} stream exhausted after {scanned} docs ({len(xs)}/{n_seqs_per_domain} seqs).", flush=True)
        break
      scanned += 1
      txt = row.get(field, "")
      if not isinstance(txt, str) or not txt.strip():
        continue
      if raw_doc_cnt < calib_doc_cap:
        rt, rb = _count_raw_doc_tokens_and_bytes(txt)
        if rt > 0:
          raw_tok_sum += rt
          raw_byte_sum += rb
          raw_doc_cnt += 1
      if len(xs) >= n_seqs_per_domain or len(txt) < min_chars:
        continue
      packed = _encode_single_doc_window(txt, model_cfg.seq_len, MIN_SINGLE_DOC_TOKENS)
      if packed is None:
        continue
      x, y, vm, tb, u2, u1, u0 = packed
      xs.append(x); ys.append(y); vms.append(vm); tbs.append(tb)
      u2s.append(u2); u1s.append(u1); u0s.append(u0)

    if not xs:
      raise RuntimeError(
          f"Could not collect any single-doc eval sequences for domain {dname!r} "
          f"(scanned={scanned} docs, MIN_SINGLE_DOC_TOKENS={MIN_SINGLE_DOC_TOKENS})."
      )
    if len(xs) < n_seqs_per_domain:
      print(
          f"[eval data] WARNING: {dname} collected {len(xs)}/{n_seqs_per_domain} seqs within scan cap ({max_scan_docs}).",
          flush=True,
      )

    mean_tok = float(raw_tok_sum) / max(raw_doc_cnt, 1) if raw_doc_cnt > 0 else float(np.mean([int(v.sum()) for v in vms]))
    mean_byt = float(raw_byte_sum) / max(raw_doc_cnt, 1) if raw_doc_cnt > 0 else float(np.mean([int(t.sum()) for t in tbs]))
    split_obj = DomainEvalSplit(
        name=dname,
        input_ids=np.stack(xs),
        targets=np.stack(ys),
        valid_mask=np.stack(vms),
        target_bytes=np.stack(tbs),
        u2=np.stack(u2s),
        u1=np.stack(u1s),
        u0=np.stack(u0s),
        stream_mean_doc_tokens=mean_tok,
        stream_mean_doc_bytes=mean_byt,
        stream_bytes_per_tok=mean_byt / max(mean_tok, 1.0),
    )
    splits[dname] = split_obj
    n_val_tok = int(split_obj.valid_mask.sum())
    n_val_bytes = int(split_obj.target_bytes.sum())
    print(
        f"[eval data] {dname:11s}: {len(xs)} single-doc seqs ({n_val_tok:,d} tok, "
        f"eval={n_val_bytes / max(n_val_tok, 1):.3f} B/tok, stream={split_obj.stream_bytes_per_tok:.3f} B/tok "
        f"[mean_doc={mean_tok:.0f} tok], {shard_note}, scanned={scanned}, {time.perf_counter() - t_d0:.1f}s)",
        flush=True,
    )
  return splits


eval_splits = _collect_heldout_single_doc_splits(EVAL_SEQS_PER_DOMAIN)
donor_bundle.pregather_eval_splits(
    eval_splits,
    want_donor_embed=model_cfg.donor_embed_dim > 0,
    want_engram=model_cfg.use_external_engram,
)

# --- Part A: Calibrate Historical Experiment-02 Logged Training Tails to BPB ---
# Exact token-share weighting for `_LiveOverTokStreamSampler`: E[bytes/tok] = sum(w_d * E[B_d]) / sum(w_d * E[L_d])
domain_bytes_per_tok: dict[str, float] = {}
domain_stream_bytes_per_tok: dict[str, float] = {}
domain_mean_doc_tokens: dict[str, float] = {}
for _dname, _sp in eval_splits.items():
  domain_bytes_per_tok[_dname] = float(_sp.target_bytes.sum()) / max(float(_sp.valid_mask.sum()), 1.0)
  domain_stream_bytes_per_tok[_dname] = float(_sp.stream_bytes_per_tok)
  domain_mean_doc_tokens[_dname] = float(_sp.stream_mean_doc_tokens)

_w1 = np.array([float(s["weight"]) for s in DATA_MIX], dtype=np.float64)
_w1 /= _w1.sum()
_w2 = np.array([float(s.get("stage2_weight", s["weight"])) for s in DATA_MIX], dtype=np.float64)
_w2 /= _w2.sum()
_doc_tok_vec = np.array([eval_splits[s["name"]].stream_mean_doc_tokens for s in DATA_MIX], dtype=np.float64)
_doc_byt_vec = np.array([eval_splits[s["name"]].stream_mean_doc_bytes for s in DATA_MIX], dtype=np.float64)
_b_vec = np.array([domain_bytes_per_tok[s["name"]] for s in DATA_MIX], dtype=np.float64)

stage1_bytes_per_tok = float(np.sum(_w1 * _doc_byt_vec) / max(np.sum(_w1 * _doc_tok_vec), 1e-6))
stage2_bytes_per_tok = float(np.sum(_w2 * _doc_byt_vec) / max(np.sum(_w2 * _doc_tok_vec), 1e-6))
stage1_doc_weighted_bpt = float(np.sum(_w1 * _b_vec))
stage2_doc_weighted_bpt = float(np.sum(_w2 * _b_vec))
exp02_stage1_calibrated_bpb = float(EXP02_STAGE1_TAIL_NATS / (math.log(2.0) * max(stage1_bytes_per_tok, 1e-6)))
exp02_stage2_calibrated_bpb = float(EXP02_STAGE2_TAIL_NATS / (math.log(2.0) * max(stage2_bytes_per_tok, 1e-6)))

print("\\n=== Part A: Historical Experiment-02 Logged Train Tails (Token-Share Calibrated BPB) ===")
print("  Per-domain eval B/tok   :", {k: round(v, 4) for k, v in domain_bytes_per_tok.items()})
print("  Per-domain stream B/tok :", {k: round(v, 4) for k, v in domain_stream_bytes_per_tok.items()})
print("  Per-domain mean doc tok :", {k: round(v, 1) for k, v in domain_mean_doc_tokens.items()})
print(
    f"  Stage-1 tail (steps 4900..5400): {EXP02_STAGE1_TAIL_NATS:.4f} nats/tok | "
    f"token-weighted mix={stage1_bytes_per_tok:.3f} B/tok (doc-weighted={stage1_doc_weighted_bpt:.3f}) "
    f"-> ~{exp02_stage1_calibrated_bpb:.4f} BPB"
)
print(
    f"  Stage-2 tail (steps 5900..6000): {EXP02_STAGE2_TAIL_NATS:.4f} nats/tok | "
    f"token-weighted mix={stage2_bytes_per_tok:.3f} B/tok (doc-weighted={stage2_doc_weighted_bpt:.3f}) "
    f"-> ~{exp02_stage2_calibrated_bpb:.4f} BPB"
)


# --- Fused Single-Chunk Eval Kernel + Per-Layer Diagnostic Probe JIT Kernels ---
_mamba_mod = LoomMamba3Layer(model_cfg, parent=None) if model_cfg.use_mamba3_first_layer else None
_attn_mod = LoomAttentionLayer(model_cfg, parent=None)
_ffn_mod = LoomFFN(model_cfg, parent=None)
_ext_mod = ExternalEngramGate(model_cfg, parent=None) if model_cfg.use_external_engram else None
_tpa_mod = LoomTPAGlobalKVWriter(model_cfg, parent=None)


def _strictly_causal_swa_only_chunk_attn(
    q: jax.Array,
    k_loc_prev: jax.Array,
    v_loc_prev: jax.Array,
    k_loc_curr: jax.Array,
    v_loc_curr: jax.Array,
    chunk_idx: jax.Array,
    cfg: LoomYAMConfig,
) -> jax.Array:
  """Strictly causal (`s < t`, excluding `t`) Local SWA-W ONLY attention (global KV fully masked out)."""
  bsz, n_heads, w, head_dim = q.shape
  n_kv = cfg.n_kv_heads
  g = cfg.kv_groups
  scale = head_dim ** -0.5

  q_g = q.reshape(bsz, n_kv, g, w, head_dim)
  k_loc = jnp.concatenate([k_loc_prev, k_loc_curr], axis=2)  # [B, H_kv, 2W, d_h]
  v_loc = jnp.concatenate([v_loc_prev, v_loc_curr], axis=2)

  q_pos = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)[:, None]
  loc_pos = (chunk_idx - 1) * w + jnp.arange(2 * w, dtype=jnp.int32)[None, :]
  loc_mask = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))
  has_loc = jnp.any(loc_mask, axis=-1)[None, None, None, :]

  out_loc, _ = _masked_sdpa_with_lse(q_g, k_loc, v_loc, loc_mask[None, None, None, :, :], scale)
  out = jnp.where(has_loc[..., None], out_loc, 0.0)
  return out.reshape(bsz, n_heads, w, head_dim).astype(q.dtype)


def _attn_eval_body(
    lp, x_in, m_in, positions, chunk_idx, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l, disable_global_kv: bool = False
):
  if not disable_global_kv:
    return _attn_mod.apply(
        {"params": lp},
        x_in, m_in, positions, chunk_idx, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l,
        method=LoomAttentionLayer.forward_chunk,
    )
  cfg = model_cfg
  bsz, w, _ = x_in.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
  x_n = rms_norm_with_scale(x_in, lp["attn_norm"]["scale"], eps=cfg.rms_norm_eps)
  n_read = 2 * hq + 2 * hkv
  all_ports = LoomPortGenerator(
      n_ports=n_read + hq, d_k=cfg.loom_d_k, ctrl_rank=cfg.loom_ctrl_rank,
      dtype=cfg.dtype, dyn_gate_init_bias=cfg.loom_dyn_gate_init_bias,
      eps=cfg.rms_norm_eps, parent=None,
  ).apply({"params": lp["ports"]}, x_n)
  reads = loom_mread(m_in, all_ports[:, :, :n_read, :])
  write_keys = all_ports[:, :, n_read:, :]
  q = reads[:, :, :hq, :] + jnp.einsum("btd,df->btf", x_n, lp["w_q_ctrl"]["kernel"].astype(cfg.dtype)).reshape(bsz, w, hq, dh)
  k_loc = reads[:, :, hq : hq + hkv, :] + jnp.einsum("btd,df->btf", x_n, lp["w_k_ctrl"]["kernel"].astype(cfg.dtype)).reshape(bsz, w, hkv, dh)
  v_loc = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]
  gate_logits = jnp.einsum("btd,dh->bth", x_n, lp["w_gate"]["kernel"].astype(cfg.dtype))
  k_loc, next_ck = causal_conv1d_short(k_loc, lp["conv_k_loc"], ck_p)
  v_loc, next_cv = causal_conv1d_short(v_loc, lp["conv_v_loc"], cv_p)
  q = apply_partial_rope(rms_norm_with_scale(q, lp["q_norm"]["scale"], eps=cfg.rms_norm_eps), positions, cfg.rope_fraction, cfg.rope_theta)
  k_loc = apply_partial_rope(rms_norm_with_scale(k_loc, lp["k_loc_norm"]["scale"], eps=cfg.rms_norm_eps), positions, cfg.rope_fraction, cfg.rope_theta)
  q_h = jnp.swapaxes(q, 1, 2)
  kl_n = jnp.swapaxes(k_loc, 1, 2)
  vl_n = jnp.swapaxes(v_loc, 1, 2)
  attn_h = _strictly_causal_swa_only_chunk_attn(q_h, kl_p, vl_p, kl_n, vl_n, chunk_idx, cfg)
  attn_t = jnp.swapaxes(attn_h, 1, 2)
  g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
  o_heads = (attn_t.astype(jnp.float32) * g_sig + o_bypass.astype(jnp.float32)).astype(x_in.dtype)
  m_mid = loom_mwrite(m_in, write_keys, o_heads)
  x_mid = x_in + jnp.einsum("btd,df->btf", o_heads.reshape(bsz, w, hq * dh), lp["w_o"]["kernel"].astype(cfg.dtype))
  x_out, m_out = _ffn_mod.apply({"params": lp["ffn"]}, x_mid, m_mid)
  return x_out, m_out, kl_n, vl_n, next_ck, next_cv


def _trace_port_gen(port_params: Any, x_in: jax.Array, n_ports: int) -> tuple[jax.Array, jax.Array]:
  """Exact `LoomPortGenerator` forward + per-token `[B, W]` dynamic-to-static port norm ratio."""
  bsz, t_len, _ = x_in.shape
  eps = model_cfg.rms_norm_eps
  dtype = model_cfg.dtype
  ports = LoomPortGenerator(
      n_ports=n_ports,
      d_k=model_cfg.loom_d_k,
      ctrl_rank=model_cfg.loom_ctrl_rank,
      dtype=dtype,
      dyn_gate_init_bias=model_cfg.loom_dyn_gate_init_bias,
      eps=eps,
      parent=None,
  ).apply({"params": port_params}, x_in)
  z = jnp.einsum("btd,dr->btr", x_in, port_params["w_ctrl_down"]["kernel"].astype(dtype))
  z = rms_norm_with_scale(z, port_params["ctrl_norm"]["scale"], eps=eps)
  dyn_raw = jnp.einsum("btr,rk->btk", z, port_params["w_ports_up"]["kernel"].astype(dtype)).reshape(
      bsz, t_len, n_ports, model_cfg.loom_d_k
  )
  dyn_logits = (
      jnp.einsum("btr,rp->btp", z, port_params["w_dyn_gate"]["kernel"].astype(dtype)).astype(jnp.float32)
      + port_params["w_dyn_gate"]["bias"].astype(jnp.float32)
  )
  dyn_dir = _l2_normalize_last(dyn_raw, eps)
  stat_dir = _l2_normalize_last(port_params["static_ports"], eps)[None, None, :, :]
  dyn_term = jax.nn.sigmoid(dyn_logits)[..., None] * dyn_dir
  stat_term = jax.nn.sigmoid(port_params["static_gate_logits"].astype(jnp.float32))[None, None, :, None] * stat_dir
  dyn_norm = jnp.sqrt(jnp.sum(jnp.square(dyn_term), axis=-1) + 1e-12)
  stat_norm = jnp.sqrt(jnp.sum(jnp.square(stat_term), axis=-1) + 1e-12)
  # Per-token [B, W] average over ports so padding tokens can be masked out cleanly in Cell 10!
  dyn_over_stat_tok = jnp.mean(dyn_norm / stat_norm, axis=-1)
  return ports, dyn_over_stat_tok


def _trace_ffn(ffn_params: Any, x_in: jax.Array, m_in: jax.Array):
  x_out, m_out = _ffn_mod.apply({"params": ffn_params}, x_in, m_in)
  x_norm = rms_norm_with_scale(x_in, ffn_params["ffn_norm"]["scale"], eps=model_cfg.rms_norm_eps)
  wk, dyn_ratio_tok = _trace_port_gen(ffn_params["ffn_mwrite_ports"], x_norm, model_cfg.ffn_m_writes)
  return x_out, m_out, (x_out - x_in), (m_out - m_in), wk, dyn_ratio_tok


if model_cfg.use_mamba3_first_layer:
  @jax.jit
  def _jit_mamba_probe_step(lp, x_in, m_in, prev_mamba, prev_m_last):
    x_n = rms_norm_with_scale(x_in, lp["mamba_norm"]["scale"], eps=model_cfg.rms_norm_eps)
    if model_cfg.loom_mshift_at_block_start:
      m_s, next_m_last = LoomMShift(d_k=model_cfg.loom_d_k, dtype=model_cfg.dtype, parent=None).apply(
          {"params": lp["mshift"]}, m_in, x_n, prev_m_last
      )
    else:
      m_s, next_m_last = m_in, m_in[:, -1, :, :]
    y_m, next_mamba = Mamba3Mixer(model_cfg.to_mamba_yam_cfg(), parent=None).apply(
        {"params": lp["mamba"]}, x_n, prev_mamba, method=Mamba3Mixer.forward_chunk
    )
    m_heads = jnp.einsum("btd,df->btf", y_m, lp["m_head_proj"]["kernel"].astype(model_cfg.dtype)).reshape(
        x_in.shape[0], x_in.shape[1], model_cfg.mamba3_nheads, model_cfg.head_dim
    )
    wk_m, dyn_r_m = _trace_port_gen(lp["mwrite_ports"], x_n, model_cfg.mamba3_nheads)
    m_mid = loom_mwrite(m_s, wk_m, m_heads)
    dx_mix = y_m
    dM_mix = m_mid - m_in
    x_mid = x_in + y_m
    x_out, m_out, dx_ffn, dM_ffn, wk_f, dyn_r_f = _trace_ffn(lp["ffn"], x_mid, m_mid)
    w_slot_prof = jnp.sum(jnp.square(wk_m.astype(jnp.float32)), axis=2) + jnp.sum(
        jnp.square(wk_f.astype(jnp.float32)), axis=2
    )
    return (
        x_out, m_out, next_mamba, next_m_last,
        dx_mix, dx_ffn, dM_mix, dM_ffn,
        w_slot_prof, 0.5 * (dyn_r_m + dyn_r_f),
    )


@jax.jit
def _jit_attn_probe_step(lp, x_in, m_in, positions, chunk_idx, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l):
  cfg = model_cfg
  bsz, w, _ = x_in.shape
  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
  rot_d = int(dh * cfg.rope_fraction)

  x_n = rms_norm_with_scale(x_in, lp["attn_norm"]["scale"], eps=cfg.rms_norm_eps)
  n_read = 2 * hq + 2 * hkv
  all_ports, dyn_r_a = _trace_port_gen(lp["ports"], x_n, n_read + hq)
  read_ports = all_ports[:, :, :n_read, :]
  write_keys = all_ports[:, :, n_read:, :]
  reads = loom_mread(m_in, read_ports)

  q_m = reads[:, :, :hq, :]
  k_m = reads[:, :, hq : hq + hkv, :]
  v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
  o_bypass = reads[:, :, hq + 2 * hkv :, :]

  q_ctrl = jnp.einsum("btd,df->btf", x_n, lp["w_q_ctrl"]["kernel"].astype(cfg.dtype)).reshape(bsz, w, hq, dh)
  k_ctrl = jnp.einsum("btd,df->btf", x_n, lp["w_k_ctrl"]["kernel"].astype(cfg.dtype)).reshape(bsz, w, hkv, dh)

  # Per-token [B, W] mean-square stats so Cell 10 computes exact valid-token-masked RMS (zero padding bias!)
  def _ms_tok(a):
    return jnp.mean(jnp.square(a.astype(jnp.float32)), axis=(-2, -1))

  zeros_bw = jnp.zeros((bsz, w), dtype=jnp.float32)
  rope_ms_tok = jnp.stack([
      _ms_tok(q_m[..., :rot_d]) if rot_d > 0 else zeros_bw,
      _ms_tok(q_ctrl[..., :rot_d]) if rot_d > 0 else zeros_bw,
      _ms_tok(q_m[..., rot_d:]),
      _ms_tok(q_ctrl[..., rot_d:]),
      _ms_tok(k_m[..., :rot_d]) if rot_d > 0 else zeros_bw,
      _ms_tok(k_ctrl[..., :rot_d]) if rot_d > 0 else zeros_bw,
      _ms_tok(k_m[..., rot_d:]),
      _ms_tok(k_ctrl[..., rot_d:]),
  ], axis=-1)  # [B, W, 8]

  q = q_m + q_ctrl
  k_loc = k_m + k_ctrl
  v_loc = v_m
  gate_logits = jnp.einsum("btd,dh->bth", x_n, lp["w_gate"]["kernel"].astype(cfg.dtype))

  k_loc, next_ck = causal_conv1d_short(k_loc, lp["conv_k_loc"], ck_p)
  v_loc, next_cv = causal_conv1d_short(v_loc, lp["conv_v_loc"], cv_p)
  q = apply_partial_rope(rms_norm_with_scale(q, lp["q_norm"]["scale"], eps=cfg.rms_norm_eps), positions, cfg.rope_fraction, cfg.rope_theta)
  k_loc = apply_partial_rope(rms_norm_with_scale(k_loc, lp["k_loc_norm"]["scale"], eps=cfg.rms_norm_eps), positions, cfg.rope_fraction, cfg.rope_theta)

  q_h = jnp.swapaxes(q, 1, 2)
  kl_n = jnp.swapaxes(k_loc, 1, 2)
  vl_n = jnp.swapaxes(v_loc, 1, 2)
  attn_h = _strictly_causal_joint_chunk_attn(q_h, kl_p, vl_p, kl_n, vl_n, kg_l, vg_l, chunk_idx, cfg)
  attn_t = jnp.swapaxes(attn_h, 1, 2)
  g_sig = jax.nn.sigmoid(gate_logits.astype(jnp.float32))[..., None]
  o_heads = (attn_t.astype(jnp.float32) * g_sig + o_bypass.astype(jnp.float32)).astype(x_in.dtype)

  m_mid = loom_mwrite(m_in, write_keys, o_heads)
  dx_mix = jnp.einsum("btd,df->btf", o_heads.reshape(bsz, w, hq * dh), lp["w_o"]["kernel"].astype(cfg.dtype))
  dM_mix = m_mid - m_in
  x_mid = x_in + dx_mix
  x_out, m_out, dx_ffn, dM_ffn, wk_f, dyn_r_f = _trace_ffn(lp["ffn"], x_mid, m_mid)
  w_slot_prof = jnp.sum(jnp.square(write_keys.astype(jnp.float32)), axis=2) + jnp.sum(
      jnp.square(wk_f.astype(jnp.float32)), axis=2
  )
  # Back-projection G_j = einsum("bwpk,bwpd->bwkd", read_ports, reads) for O(1) exact MRead attribution!
  read_backproj = jnp.einsum(
      "bwpk,bwpd->bwkd", read_ports.astype(jnp.float32), reads.astype(jnp.float32)
  )
  read_sq_norm = jnp.sum(jnp.square(reads.astype(jnp.float32)), axis=(-2, -1))  # [B, W]
  return (
      x_out, m_out, kl_n, vl_n, next_ck, next_cv,
      dx_mix, dx_ffn, dM_mix, dM_ffn,
      read_backproj, read_sq_norm, w_slot_prof, 0.5 * (dyn_r_a + dyn_r_f), rope_ms_tok,
  )


if model_cfg.use_external_engram:
  @jax.jit
  def _jit_ext_engram_probe_step(ep, x_in, m_in, e23_c, e2_c, prev_ec):
    x_out, m_out, next_ec = _ext_mod.apply({"params": ep}, x_in, m_in, e23_c, e2_c, prev_ec)
    return x_out, m_out, next_ec, (x_out - x_in), (m_out - m_in)


@jax.jit
def _jit_tpa_probe_step(tp, x_in, m_in, positions, prev_cbk, prev_cbv):
  (a_k, b_k, a_v, b_v), (next_cbk, next_cbv) = _tpa_mod.apply(
      {"params": tp}, x_in, m_in, positions, prev_cbk, prev_cbv
  )
  nk, nv = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
  x_n = rms_norm_with_scale(x_in, tp["tpa_x_norm"]["scale"], eps=model_cfg.rms_norm_eps)
  b_ports, dyn_r_tpa = _trace_port_gen(tp["tpa_b_mread"], x_n, model_cfg.tpa_rank_k + model_cfg.tpa_rank_v)
  b_reads = loom_mread(m_in, b_ports)
  tpa_backproj = jnp.einsum("bwpk,bwpd->bwkd", b_ports.astype(jnp.float32), b_reads.astype(jnp.float32))
  tpa_sq_norm = jnp.sum(jnp.square(b_reads.astype(jnp.float32)), axis=(-2, -1))
  return nk, nv, next_cbk, next_cbv, tpa_backproj, tpa_sq_norm, dyn_r_tpa


@partial(jax.jit, static_argnames=("use_de",))
def _jit_embed_and_m0(p_comp, ids_c, de_c, use_de: bool):
  tok_e = p_comp["embed"]["embedding"][ids_c].astype(model_cfg.dtype)
  if model_cfg.donor_embed_dim > 0 and use_de:
    de_n = rms_norm_with_scale(de_c.astype(model_cfg.dtype), p_comp["donor_embed_norm"]["scale"], eps=model_cfg.rms_norm_eps)
    tok_e = tok_e + jnp.einsum("bwd,df->bwf", de_n, p_comp["donor_embed_proj"]["kernel"].astype(model_cfg.dtype))
  m0 = jnp.einsum("bwd,df->bwf", tok_e, p_comp["trunk"]["m_init_proj"]["kernel"].astype(model_cfg.dtype)).reshape(
      ids_c.shape[0], ids_c.shape[1], model_cfg.loom_d_k, model_cfg.head_dim
  )
  return tok_e, m0


@jax.jit
def _jit_token_nll_from_x(p_comp, x_c, targets_c):
  h_n = rms_norm_with_scale(x_c, p_comp["coda_and_head"]["final_norm"]["scale"], eps=model_cfg.rms_norm_eps)
  if model_cfg.tie_embeddings:
    lm_w = p_comp["embed"]["embedding"]
  else:
    lm_w = p_comp["coda_and_head"]["lm_head"]["kernel"].T
  logits = jnp.einsum("bwd,vd->bwv", h_n.astype(jnp.float32), lm_w.astype(jnp.float32))
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  return -jnp.take_along_axis(log_probs, targets_c[..., None], axis=-1)[..., 0]


def _slice_idx(tree, idx: int):
  return jax.tree.map(lambda a: a[idx], tree)


@partial(jax.jit, static_argnames=("mode",), donate_argnums=(1,))
def _jit_eval_one_chunk(p_comp, state, ids_c, y_c, de_c, e23_c, c_arr, mode: str):
  """Fused single-chunk eval kernel (embed + all 18 layers + TPA + coda + LM head in 1 XLA call)."""
  bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms = state
  cfg = model_cfg
  bsz, w = ids_c.shape
  s0 = c_arr * w
  positions = s0 + jnp.arange(w, dtype=jnp.int32)

  sched = cfg.resolved_trunk_schedule
  lpb = cfg.layers_per_block
  attn_lpb = cfg.attn_layers_per_block
  n_ea = cfg.n_exec_write_attn_layers

  use_de = (mode != "no_donor_embed") and (cfg.donor_embed_dim > 0)
  use_eg = (mode != "no_engram") and cfg.use_external_engram and (cfg.external_engram_layer < cfg.n_exec_write_layers)
  skip_pass2 = mode == "skip_pass2_1pass"
  disable_global_kv = mode == "swa_only_no_global_kv"

  seen_phys: set[int] = set()
  eb_is_repeat: list[bool] = []
  for pb in sched:
    eb_is_repeat.append(pb in seen_phys)
    seen_phys.add(pb)

  e2_c = (
      e23_c[..., : cfg.external_engram_dim_2]
      if e23_c.shape[-1] >= cfg.external_engram_dim_2
      else jnp.zeros((bsz, w, cfg.external_engram_dim_2), dtype=cfg.dtype)
  )

  tok_e = p_comp["embed"]["embedding"][ids_c].astype(cfg.dtype)
  if use_de:
    de_n = rms_norm_with_scale(de_c.astype(cfg.dtype), p_comp["donor_embed_norm"]["scale"], eps=cfg.rms_norm_eps)
    tok_e = tok_e + jnp.einsum("bwd,df->bwf", de_n, p_comp["donor_embed_proj"]["kernel"].astype(cfg.dtype))
  x_c = tok_e
  m_c = jnp.einsum(
      "bwd,df->bwf", tok_e, p_comp["trunk"]["m_init_proj"]["kernel"].astype(cfg.dtype)
  ).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim)

  trunk_p = p_comp["trunk"]
  coda_p = p_comp["coda_and_head"]

  next_ec = bnd.prev_engram_conv
  next_kl_list, next_vl_list, next_ck_list, next_cv_list = [], [], [], []
  next_mamba_list, next_ms_list = [], []

  for eb, phys_b in enumerate(sched):
    bypass_blk = skip_pass2 and eb_is_repeat[eb]
    if cfg.use_mamba3_first_layer:
      l_m = eb * lpb
      if use_eg and l_m == cfg.external_engram_layer and not bypass_blk:
        x_c, m_c, next_ec = _ext_mod.apply({"params": trunk_p["ext_engram"]}, x_c, m_c, e23_c, e2_c, next_ec)
      m_prev_eb = jax.tree.map(lambda a: a[:, eb], bnd.prev_mamba)
      ms_prev_eb = bnd.prev_m_shift[:, eb]
      if bypass_blk:
        next_mamba_list.append(m_prev_eb)
        next_ms_list.append(ms_prev_eb)
      else:
        x_c, m_c, nm, nms = _mamba_mod.apply(
            {"params": _slice_idx(trunk_p["mamba_layers"], phys_b)},
            x_c, m_c, m_prev_eb, ms_prev_eb,
            method=LoomMamba3Layer.forward_chunk,
        )
        next_mamba_list.append(nm)
        next_ms_list.append(nms)

    for a_i in range(attn_lpb):
      ea_idx = eb * attn_lpb + a_i
      phys_a = phys_b * attn_lpb + a_i
      l_a = eb * lpb + (1 if cfg.use_mamba3_first_layer else 0) + a_i
      if use_eg and l_a == cfg.external_engram_layer and not bypass_blk:
        x_c, m_c, next_ec = _ext_mod.apply({"params": trunk_p["ext_engram"]}, x_c, m_c, e23_c, e2_c, next_ec)
      if bypass_blk:
        next_kl_list.append(bnd.prev_loc_k[:, ea_idx])
        next_vl_list.append(bnd.prev_loc_v[:, ea_idx])
        next_ck_list.append(bnd.prev_conv_k[:, ea_idx])
        next_cv_list.append(bnd.prev_conv_v[:, ea_idx])
      else:
        x_c, m_c, kl_n, vl_n, ck_n, cv_n = _attn_eval_body(
            _slice_idx(trunk_p["attn_layers"], phys_a),
            x_c, m_c, positions, c_arr,
            bnd.prev_loc_k[:, ea_idx], bnd.prev_loc_v[:, ea_idx],
            bnd.prev_conv_k[:, ea_idx], bnd.prev_conv_v[:, ea_idx],
            k_buf[:, ea_idx], v_buf[:, ea_idx],
            disable_global_kv=disable_global_kv,
        )
        next_kl_list.append(kl_n)
        next_vl_list.append(vl_n)
        next_ck_list.append(ck_n)
        next_cv_list.append(cv_n)

  if not disable_global_kv:
    (a_k, b_k, a_v, b_v), (next_cbk, next_cbv) = _tpa_mod.apply(
        {"params": trunk_p["tpa_kv"]}, x_c, m_c, positions, bnd.prev_glob_conv_bk, bnd.prev_glob_conv_bv
    )
    nk, nv = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
    k_buf = jax.lax.dynamic_update_slice(k_buf, nk, (0, 0, 0, s0, 0))
    v_buf = jax.lax.dynamic_update_slice(v_buf, nv, (0, 0, 0, s0, 0))
  else:
    next_cbk, next_cbv = bnd.prev_glob_conv_bk, bnd.prev_glob_conv_bv

  bnd = LoomTrunkBoundary(
      prev_loc_k=jnp.stack(next_kl_list, axis=1),
      prev_loc_v=jnp.stack(next_vl_list, axis=1),
      prev_conv_k=jnp.stack(next_ck_list, axis=1),
      prev_conv_v=jnp.stack(next_cv_list, axis=1),
      prev_glob_conv_bk=next_cbk,
      prev_glob_conv_bv=next_cbv,
      prev_mamba=jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *next_mamba_list) if next_mamba_list else bnd.prev_mamba,
      prev_m_shift=jnp.stack(next_ms_list, axis=1) if next_ms_list else bnd.prev_m_shift,
      prev_engram_conv=next_ec,
  )

  if cfg.n_coda_layers > 0:
    c_kl_n, c_vl_n, c_ck_n, c_cv_n, c_m_n, c_ms_n = [], [], [], [], [], []
    for cb in range(cfg.n_coda_blocks):
      if cfg.use_mamba3_first_layer:
        cm_prev = jax.tree.map(lambda a: a[:, cb], coda_m)
        cms_prev = coda_ms[:, cb]
        x_c, m_c, nm_c, nms_c = _mamba_mod.apply(
            {"params": _slice_idx(coda_p["mamba_layers"], cb)},
            x_c, m_c, cm_prev, cms_prev,
            method=LoomMamba3Layer.forward_chunk,
        )
        c_m_n.append(nm_c)
        c_ms_n.append(nms_c)
      for a_i in range(attn_lpb):
        ca_idx = cb * attn_lpb + a_i
        x_c, m_c, kl_n, vl_n, ck_n, cv_n = _attn_eval_body(
            _slice_idx(coda_p["attn_layers"], ca_idx),
            x_c, m_c, positions, c_arr,
            coda_kl[:, ca_idx], coda_vl[:, ca_idx], coda_ck[:, ca_idx], coda_cv[:, ca_idx],
            k_buf[:, n_ea + ca_idx], v_buf[:, n_ea + ca_idx],
            disable_global_kv=disable_global_kv,
        )
        c_kl_n.append(kl_n); c_vl_n.append(vl_n); c_ck_n.append(ck_n); c_cv_n.append(cv_n)
    coda_kl = jnp.stack(c_kl_n, axis=1)
    coda_vl = jnp.stack(c_vl_n, axis=1)
    coda_ck = jnp.stack(c_ck_n, axis=1)
    coda_cv = jnp.stack(c_cv_n, axis=1)
    if c_m_n:
      coda_m = jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *c_m_n)
      coda_ms = jnp.stack(c_ms_n, axis=1)

  h_n = rms_norm_with_scale(x_c, coda_p["final_norm"]["scale"], eps=cfg.rms_norm_eps)
  lm_w = p_comp["embed"]["embedding"] if cfg.tie_embeddings else coda_p["lm_head"]["kernel"].T
  logits = jnp.einsum("bwd,vd->bwv", h_n.astype(jnp.float32), lm_w.astype(jnp.float32))
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  t_nll = -jnp.take_along_axis(log_probs, y_c[..., None], axis=-1)[..., 0]
  return (bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms), t_nll


def run_chunked_forward_eval(
    ids_np: np.ndarray,
    targets_np: np.ndarray,
    de_np: np.ndarray,
    e23_np: np.ndarray,
    mode: str = "full_2pass",
    valid_mask_np: np.ndarray | None = None,
) -> np.ndarray:
  """Execute fused chunk-by-chunk forward pass under `mode`, returning per-token `nll [B, T]`."""
  cfg = model_cfg
  bsz, seq_len = ids_np.shape
  w = cfg.chunk_size
  m_chunks = seq_len // w
  n_ca = cfg.n_coda_attn_layers
  cp = cfg.kv_conv_kernel - 1

  state = (
      make_zero_loom_boundary(bsz, cfg),
      jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype),
      jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=cfg.dtype),
      jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=cfg.dtype),
      jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=cfg.dtype),
      jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype),
      jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype),
      make_zero_mamba3_state(bsz, cfg.n_coda_mamba_layers, cfg.to_mamba_yam_cfg()),
      jnp.zeros((bsz, cfg.n_coda_blocks, cfg.loom_d_k, cfg.head_dim), dtype=cfg.dtype),
  )

  nll_out = np.zeros((bsz, seq_len), dtype=np.float64)
  for c in range(m_chunks):
    s0, s1 = c * w, (c + 1) * w
    # Strictly causal: once every sequence in the batch is past its last valid token, trailing pad chunks are skipped!
    if valid_mask_np is not None and not np.any(valid_mask_np[:, s0:]):
      break
    ids_c = jax.device_put(ids_np[:, s0:s1], rep_sharding)
    y_c = jax.device_put(targets_np[:, s0:s1], rep_sharding)
    de_c = jax.device_put(de_np[:, s0:s1], rep_sharding)
    e23_c = jax.device_put(e23_np[:, s0:s1], rep_sharding)
    state, t_nll = _jit_eval_one_chunk(
        params_compute, state, ids_c, y_c, de_c, e23_c, jnp.array(c, dtype=jnp.int32), mode
    )
    nll_out[:, s0:s1] = np.asarray(t_nll, dtype=np.float64)
  return nll_out


# Self-check: verify fused chunked eval runner matches JIT-compiled `LoomYAMModel.apply` (<5e-3)!
_t_sc0 = time.perf_counter()
_chk_sp = next(iter(eval_splits.values()))
_chk_de = _chk_sp.donor_embeds[:1]
_chk_e23 = _chk_sp.engram_23[:1]
_nll_tr = run_chunked_forward_eval(
    _chk_sp.input_ids[:1], _chk_sp.targets[:1], _chk_de, _chk_e23, mode="full_2pass", valid_mask_np=None
)

@jax.jit
def _jit_ref_apply(p_comp, ids_1, tgt_1, e23_1, de_1):
  return _model.apply(
      {"params": p_comp},
      ids_1,
      targets=tgt_1,
      engram_23=e23_1 if (model_cfg.use_external_engram and donor_bundle.has_engram) else None,
      engram_2=None,
      donor_embeds=de_1 if (model_cfg.donor_embed_dim > 0 and donor_bundle.has_donor_embed) else None,
  )

_ref_loss = float(
    _jit_ref_apply(
        params_compute,
        jax.device_put(_chk_sp.input_ids[:1], rep_sharding),
        jax.device_put(_chk_sp.targets[:1], rep_sharding),
        jax.device_put(_chk_e23, rep_sharding),
        jax.device_put(_chk_de, rep_sharding),
    )
)
_tr_loss_unmasked = float(np.mean(_nll_tr[0]))
_chk_vm = _chk_sp.valid_mask[0]
_tr_loss_valid = float(np.mean(_nll_tr[0][_chk_vm])) if np.any(_chk_vm) else float("nan")
_parity_err = abs(_tr_loss_unmasked - _ref_loss)
print(
    f"[self-check] Tracer vs LoomYAMModel.apply mean NLL ({time.perf_counter() - _t_sc0:.1f}s): "
    f"tracer={_tr_loss_unmasked:.6f}, ref={_ref_loss:.6f}, |diff|={_parity_err:.2e} "
    f"| valid-only NLL={_tr_loss_valid:.4f} ({int(_chk_vm.sum())}/{model_cfg.seq_len} tok)",
    flush=True,
)
assert _parity_err < 5e-3, f"Tracer parity drift too large: {_parity_err}"


def evaluate_bpb_mode(mode: str) -> dict[str, Any]:
  t_m0 = time.perf_counter()
  per_dom: dict[str, dict[str, Any]] = {}
  pos_idx = np.arange(model_cfg.seq_len)[None, :]
  w = model_cfg.chunk_size
  far_cut = max(w, model_cfg.seq_len // 2)
  n_doms = len(eval_splits)

  for d_i, (dname, sp) in enumerate(eval_splits.items(), start=1):
    t_d0 = time.perf_counter()
    n_seqs = sp.input_ids.shape[0]
    # Sort descending by valid doc length so shorter right-padded docs batch together and early-exit!
    order = np.argsort(-sp.valid_mask.sum(axis=1), kind="stable")
    nll = np.zeros((n_seqs, model_cfg.seq_len), dtype=np.float64)
    active_chunks_run = 0
    for b0 in range(0, n_seqs, EVAL_BATCH_SIZE):
      idx_b = order[b0 : min(b0 + EVAL_BATCH_SIZE, n_seqs)]
      vm_b = sp.valid_mask[idx_b]
      nll_b = run_chunked_forward_eval(
          sp.input_ids[idx_b],
          sp.targets[idx_b],
          sp.donor_embeds[idx_b],
          sp.engram_23[idx_b],
          mode=mode,
          valid_mask_np=vm_b,
      )
      nll[idx_b] = nll_b
      last_valid = int(np.max(np.where(vm_b.any(axis=0))[0])) + 1 if vm_b.any() else 0
      active_chunks_run += (last_valid + w - 1) // w
    dt_d = max(time.perf_counter() - t_d0, 1e-6)
    print(
        f"  [BPB {mode}] ({d_i}/{n_doms}) {dname:11s}: {n_seqs} seqs in {dt_d:.1f}s "
        f"({int(sp.valid_mask.sum()) / dt_d:.0f} valid tok/s, {active_chunks_run} active batch-chunks)",
        flush=True,
    )

    def _agg(mask: np.ndarray) -> tuple[float, float]:
      tot_tok = float(mask.sum())
      if tot_tok <= 0:
        return float("nan"), float("nan")
      tot_nats = float(np.sum(np.where(mask, nll, 0.0)))
      tot_bytes = float(np.sum(np.where(mask, sp.target_bytes, 0)))
      nats_per_tok = tot_nats / tot_tok
      bpb = tot_nats / (math.log(2.0) * max(tot_bytes, 1.0))
      return nats_per_tok, bpb

    vm = sp.valid_mask
    n_all, bpb_all = _agg(vm)
    _, bpb_loc = _agg(vm & (pos_idx < w))
    _, bpb_glob = _agg(vm & (pos_idx >= w))
    # Matched long-doc cohort (docs with >= far_cut + 1 valid tokens) eliminates doc-length selection bias!
    long_doc_rows = np.any(vm & (pos_idx >= far_cut), axis=1, keepdims=True)
    vm_long = vm & long_doc_rows
    _, bpb_loc_matched = _agg(vm_long & (pos_idx < w))
    _, bpb_glob_matched = _agg(vm_long & (pos_idx >= w))
    _, bpb_far = _agg(vm_long & (pos_idx >= far_cut))
    per_dom[dname] = {
        "nats_all": n_all,
        "bpb_all": bpb_all,
        "bpb_lt_w": bpb_loc,
        "bpb_ge_w": bpb_glob,
        "bpb_lt_w_matched": bpb_loc_matched,
        "bpb_ge_w_matched": bpb_glob_matched,
        "bpb_far": bpb_far,
        "n_docs": int(n_seqs),
        "n_far_docs": int(np.sum(long_doc_rows)),
        "bytes_per_tok": domain_bytes_per_tok[dname],
        "valid_tokens": int(vm.sum()),
    }

  macro_keys = ("nats_all", "bpb_all", "bpb_lt_w", "bpb_ge_w", "bpb_lt_w_matched", "bpb_ge_w_matched", "bpb_far")
  macro: dict[str, float] = {}
  for k in macro_keys:
    vals = [per_dom[d][k] for d in per_dom if np.isfinite(per_dom[d][k])]
    macro[k] = float(np.mean(vals)) if vals else float("nan")
  return {"mode": mode, "elapsed_s": time.perf_counter() - t_m0, "domains": per_dom, "macro": macro}


ABLATION_MODES = [
    "full_2pass",
    "skip_pass2_1pass",
    "no_engram",
    "no_donor_embed",
    "swa_only_no_global_kv",
]
bpb_ablation_results: dict[str, dict[str, Any]] = {}
for _mode in ABLATION_MODES:
  _res = evaluate_bpb_mode(_mode)
  bpb_ablation_results[_mode] = _res
  _m = _res["macro"]
  print(
      f"[BPB {_mode:22s} ({_res['elapsed_s']:.1f}s)] 4-Dom Macro BPB={_m['bpb_all']:.4f} "
      f"(nats/tok={_m['nats_all']:.4f}) | <{model_cfg.chunk_size}={_m['bpb_lt_w']:.4f} | "
      f">={model_cfg.chunk_size}={_m['bpb_ge_w']:.4f} | matched(<{model_cfg.chunk_size}={_m['bpb_lt_w_matched']:.4f} "
      f"-> >={max(model_cfg.chunk_size, model_cfg.seq_len // 2)}={_m['bpb_far']:.4f})",
      flush=True,
  )

print("\\n=== Part B: Per-Domain Exact Single-Doc Held-Out BPB (`full_2pass`) ===")
for _dname, _d in bpb_ablation_results["full_2pass"]["domains"].items():
  print(
      f"  {_dname:11s} | BPB={_d['bpb_all']:.4f} (nats/tok={_d['nats_all']:.4f}, B/tok={_d['bytes_per_tok']:.3f}) | "
      f"<{model_cfg.chunk_size}={_d['bpb_lt_w']:.4f} | >={model_cfg.chunk_size}={_d['bpb_ge_w']:.4f} | "
      f"long-cohort ({_d['n_far_docs']}/{_d['n_docs']} docs): <{model_cfg.chunk_size}={_d['bpb_lt_w_matched']:.4f} "
      f"-> far={_d['bpb_far']:.4f}",
      flush=True,
  )
'''


CELL_10_STEP5_SIMILARITY_PROBE = '''\
# =============================================================================
# CELL 10: Step-5 Dual-Stream (`dx`, `dM`) Functional Similarity & Looped-Layer Probe
# =============================================================================
def _build_layer_catalog(cfg: LoomYAMConfig) -> list[dict[str, Any]]:
  sched = cfg.resolved_trunk_schedule
  attn_lpb = cfg.attn_layers_per_block
  has_any_loop = any(sched.count(b) > 1 for b in sched)
  seen_counts: dict[int, int] = {}
  catalog: list[dict[str, Any]] = []
  l_idx = 0
  for eb, pb in enumerate(sched):
    pass_num = seen_counts.get(pb, 0) + 1
    seen_counts[pb] = pass_num
    if sched.count(pb) > 1:
      stage = f"loop_pass{pass_num}"
    elif pb == 0 and has_any_loop:
      stage = "prelude"
    else:
      stage = "trunk"
    if cfg.use_mamba3_first_layer:
      catalog.append({
          "l": l_idx, "stage": stage, "phys_block": pb, "pass_num": pass_num,
          "kind": "mamba", "phys_sub_idx": pb,
          "label": f"L{l_idx:02d}({stage}.B{pb}.Mamba)",
      })
      l_idx += 1
    for a_i in range(attn_lpb):
      catalog.append({
          "l": l_idx, "stage": stage, "phys_block": pb, "pass_num": pass_num,
          "kind": "attn", "phys_sub_idx": pb * attn_lpb + a_i,
          "label": f"L{l_idx:02d}({stage}.B{pb}.Attn{a_i})",
      })
      l_idx += 1
  for cb in range(cfg.n_coda_blocks):
    pb_c = cfg.n_write_blocks + cb
    if cfg.use_mamba3_first_layer:
      catalog.append({
          "l": l_idx, "stage": "coda", "phys_block": pb_c, "pass_num": 1,
          "kind": "mamba", "phys_sub_idx": cb,
          "label": f"L{l_idx:02d}(coda.B{pb_c}.Mamba)",
      })
      l_idx += 1
    for a_i in range(attn_lpb):
      catalog.append({
          "l": l_idx, "stage": "coda", "phys_block": pb_c, "pass_num": 1,
          "kind": "attn", "phys_sub_idx": cb * attn_lpb + a_i,
          "label": f"L{l_idx:02d}(coda.B{pb_c}.Attn{a_i})",
      })
      l_idx += 1
  return catalog


layer_catalog = _build_layer_catalog(model_cfg)
n_exec_L = len(layer_catalog)
assert n_exec_L == model_cfg.n_exec_layers

# Identify looped physical-layer pairs (Pass 1 vs Pass 2 sharing identical weights!)
loop_pairs: list[tuple[int, int]] = []
for _i in range(n_exec_L):
  for _j in range(_i + 1, n_exec_L):
    _ci, _cj = layer_catalog[_i], layer_catalog[_j]
    if (
        _ci["stage"] != "coda"
        and _cj["stage"] != "coda"
        and _ci["phys_block"] == _cj["phys_block"]
        and _ci["kind"] == _cj["kind"]
        and _ci["phys_sub_idx"] == _cj["phys_sub_idx"]
        and _ci["pass_num"] == 1
        and _cj["pass_num"] == 2
    ):
      loop_pairs.append((_i, _j))

# Chronological additive stream stage ordering (places ExtEngram at its exact execution point!)
_has_eg_stage = model_cfg.use_external_engram and (model_cfg.external_engram_layer < model_cfg.n_exec_write_layers)
stage_catalog: list[dict[str, Any]] = [
    {"kind": "init", "l": None, "stage": "init", "label": "Init(x0/M0)", "short": "Init"}
]
for _c in layer_catalog:
  if _has_eg_stage and _c["l"] == model_cfg.external_engram_layer:
    stage_catalog.append({
        "kind": "engram",
        "l": None,
        "stage": "engram",
        "label": f"ExtEngram(@L{_c['l']:02d})",
        "short": "Eng",
    })
  stage_catalog.append({
      "kind": _c["kind"],
      "l": _c["l"],
      "stage": _c["stage"],
      "label": _c["label"],
      "short": f"L{_c['l']:02d}",
  })

source_labels = [s["label"] for s in stage_catalog]
source_short_labels = [s["short"] for s in stage_catalog]
n_sources = len(stage_catalog)
layer_to_source_idx = {int(s["l"]): idx for idx, s in enumerate(stage_catalog) if s["l"] is not None}
engram_source_idx = next((idx for idx, s in enumerate(stage_catalog) if s["kind"] == "engram"), None)
layer_source_indices = [layer_to_source_idx[l] for l in range(n_exec_L)]


def run_step5_functional_similarity_probe() -> dict[str, Any]:
  cfg = model_cfg
  w = cfg.chunk_size
  m_chunks = cfg.seq_len // w
  sched = cfg.resolved_trunk_schedule
  attn_lpb = cfg.attn_layers_per_block
  n_ea = cfg.n_exec_write_attn_layers
  n_ca = cfg.n_coda_attn_layers
  has_eg = _has_eg_stage
  n_trunk_src = (layer_to_source_idx[cfg.n_exec_write_layers - 1] + 1) if cfg.n_exec_write_layers > 0 else 1

  trunk_p = params_compute["trunk"]
  coda_p = params_compute["coda_and_head"]
  trunk_mamba_p = [_slice_idx(trunk_p["mamba_layers"], b) for b in range(cfg.n_write_blocks)] if cfg.use_mamba3_first_layer else []
  trunk_attn_p = [_slice_idx(trunk_p["attn_layers"], i) for i in range(cfg.n_write_attn_layers)]
  coda_mamba_p = [_slice_idx(coda_p["mamba_layers"], b) for b in range(cfg.n_coda_blocks)] if (cfg.n_coda_layers > 0 and cfg.use_mamba3_first_layer) else []
  coda_attn_p = [_slice_idx(coda_p["attn_layers"], i) for i in range(n_ca)] if cfg.n_coda_layers > 0 else []

  # Accumulators (strictly weighted by valid single-doc token mask — ZERO padding tokens!)
  total_valid_tok = 0.0
  total_valid_bytes = 0.0

  cos_dx_layer_sum = np.zeros((n_exec_L, n_exec_L), dtype=np.float64)
  cos_dM_layer_sum = np.zeros((n_exec_L, n_exec_L), dtype=np.float64)
  cos_dx_sub_sum = np.zeros((2 * n_exec_L, 2 * n_exec_L), dtype=np.float64)
  cos_dM_sub_sum = np.zeros((2 * n_exec_L, 2 * n_exec_L), dtype=np.float64)

  rel_dx_norm_sum = np.zeros((n_exec_L,), dtype=np.float64)
  rel_dM_norm_sum = np.zeros((n_exec_L,), dtype=np.float64)
  abs_dx_norm_sum = np.zeros((n_sources,), dtype=np.float64)
  abs_dM_norm_sum = np.zeros((n_sources,), dtype=np.float64)

  # Exact 100%-summing final stream contribution shares: <Delta_s, S_final> / ||S_final||^2
  x_final_share_sum = np.zeros((n_sources,), dtype=np.float64)
  M_trunk_share_sum = np.zeros((n_sources,), dtype=np.float64)
  M_final_share_sum = np.zeros((n_sources,), dtype=np.float64)

  # Per-domain Logit-lens nats & bytes so headline Logit-lens BPB is 4-domain MACRO-averaged (matching Cell 9!)
  logit_lens_nats_by_dom: dict[str, np.ndarray] = {
      dname: np.zeros((n_sources,), dtype=np.float64) for dname in eval_splits
  }
  probe_bytes_by_dom: dict[str, float] = {dname: 0.0 for dname in eval_splits}

  # Port dynamics & 32-slot write profile per execution layer (strictly valid-token masked!)
  w_slot_vecs_sum = np.zeros((n_exec_L, cfg.loom_d_k), dtype=np.float64)
  w_slot_pair_cos_sum = np.zeros((len(loop_pairs),), dtype=np.float64)
  in_x_pair_cos_sum = np.zeros((len(loop_pairs),), dtype=np.float64)
  in_M_pair_cos_sum = np.zeros((len(loop_pairs),), dtype=np.float64)
  dyn_over_stat_tok_sum = np.zeros((n_exec_L,), dtype=np.float64)

  # Exact causal MRead attribution: reader r in [attn layers + TPA writer] <- source s in [0..n_sources-1]
  attn_layer_indices = [c["l"] for c in layer_catalog if c["kind"] == "attn"]
  reader_labels = [layer_catalog[l]["label"] for l in attn_layer_indices] + ["TPA_GlobalKV_Writer"]
  tpa_reader_idx = len(reader_labels) - 1
  attn_l_to_reader = {l: r_i for r_i, l in enumerate(attn_layer_indices)}
  mread_attr_sum = np.zeros((len(reader_labels), n_sources), dtype=np.float64)
  rope_ms_tok_sum = np.zeros((len(attn_layer_indices), 8), dtype=np.float64)

  max_x_closure_err = 0.0
  max_M_closure_err = 0.0
  max_rel_x_closure_err = 0.0
  max_rel_M_closure_err = 0.0

  n_doms = len(eval_splits)
  for d_i, (dname, sp) in enumerate(eval_splits.items(), start=1):
    t_pd0 = time.perf_counter()
    n_probe = min(PROBE_SEQS_PER_DOMAIN, sp.input_ids.shape[0])
    dom_nats = logit_lens_nats_by_dom[dname]
    for b0 in range(0, n_probe, EVAL_BATCH_SIZE):
      b1 = min(b0 + EVAL_BATCH_SIZE, n_probe)
      bsz = b1 - b0
      ids_b = sp.input_ids[b0:b1]
      y_b = sp.targets[b0:b1]
      vm_b = sp.valid_mask[b0:b1]
      tb_b = sp.target_bytes[b0:b1]
      de_b = sp.donor_embeds[b0:b1]
      e23_b = sp.engram_23[b0:b1]

      bnd = make_zero_loom_boundary(bsz, cfg)
      k_buf = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim), dtype=cfg.dtype)
      v_buf = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim), dtype=cfg.dtype)
      cp = cfg.kv_conv_kernel - 1
      coda_kl = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=cfg.dtype)
      coda_vl = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, w, cfg.head_dim), dtype=cfg.dtype)
      coda_ck = jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype)
      coda_cv = jnp.zeros((bsz, n_ca, cp, cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype)
      coda_m = make_zero_mamba3_state(bsz, cfg.n_coda_mamba_layers, cfg.to_mamba_yam_cfg())
      coda_ms = jnp.zeros((bsz, cfg.n_coda_blocks, cfg.loom_d_k, cfg.head_dim), dtype=cfg.dtype)

      for c in range(m_chunks):
        s0, s1 = c * w, (c + 1) * w
        if not np.any(vm_b[:, s0:]):
          break
        vm_c = vm_b[:, s0:s1]
        n_v = float(vm_c.sum())
        c_arr = jnp.array(c, dtype=jnp.int32)
        positions = c_arr * w + jnp.arange(w, dtype=jnp.int32)

        ids_c = jax.device_put(ids_b[:, s0:s1], rep_sharding)
        y_c = jax.device_put(y_b[:, s0:s1], rep_sharding)
        de_c = jax.device_put(de_b[:, s0:s1], rep_sharding)
        e23_c = jax.device_put(e23_b[:, s0:s1], rep_sharding)
        e2_c = e23_c[..., : cfg.external_engram_dim_2] if e23_c.shape[-1] >= cfg.external_engram_dim_2 else jnp.zeros((bsz, w, cfg.external_engram_dim_2), dtype=cfg.dtype)

        x_c, m_c = _jit_embed_and_m0(params_compute, ids_c, de_c, cfg.donor_embed_dim > 0)
        dx_sources: list[np.ndarray] = [np.zeros((bsz, w, cfg.d_model), dtype=np.float32) for _ in range(n_sources)]
        dM_sources: list[np.ndarray] = [np.zeros((bsz, w, cfg.loom_d_k, cfg.head_dim), dtype=np.float32) for _ in range(n_sources)]
        dx_sources[0] = np.asarray(x_c, dtype=np.float32)
        dM_sources[0] = np.asarray(m_c, dtype=np.float32)

        if n_v > 0:
          nll_0 = _jit_token_nll_from_x(params_compute, x_c, y_c)
          dom_nats[0] += float(np.sum(np.where(vm_c, np.asarray(nll_0, dtype=np.float64), 0.0)))

        dx_sub_list: list[np.ndarray] = []
        dM_sub_list: list[np.ndarray] = []
        x_in_layers: list[np.ndarray] = []
        M_in_layers: list[np.ndarray] = []
        w_slot_layers: list[np.ndarray] = []

        next_ec = bnd.prev_engram_conv
        next_kl_list, next_vl_list, next_ck_list, next_cv_list = [], [], [], []
        next_mamba_list, next_ms_list = [], []
        l_cur = 0

        for eb, phys_b in enumerate(sched):
          if cfg.use_mamba3_first_layer:
            if has_eg and l_cur == cfg.external_engram_layer:
              assert engram_source_idx is not None
              x_c, m_c, next_ec, dxe, dMe = _jit_ext_engram_probe_step(trunk_p["ext_engram"], x_c, m_c, e23_c, e2_c, next_ec)
              dx_sources[engram_source_idx] = np.asarray(dxe, dtype=np.float32)
              dM_sources[engram_source_idx] = np.asarray(dMe, dtype=np.float32)
              if n_v > 0:
                nll_e = _jit_token_nll_from_x(params_compute, x_c, y_c)
                dom_nats[engram_source_idx] += float(np.sum(np.where(vm_c, np.asarray(nll_e, dtype=np.float64), 0.0)))

            x_in_layers.append(np.asarray(x_c, dtype=np.float32))
            M_in_layers.append(np.asarray(m_c, dtype=np.float32))

            m_prev_eb = jax.tree.map(lambda a: a[:, eb], bnd.prev_mamba)
            ms_prev_eb = bnd.prev_m_shift[:, eb]
            x_c, m_c, nm, nms, dx_m, dx_f, dM_m, dM_f, wsp, dr_tok = _jit_mamba_probe_step(
                trunk_mamba_p[phys_b], x_c, m_c, m_prev_eb, ms_prev_eb
            )
            next_mamba_list.append(nm); next_ms_list.append(nms)

            s_cur = layer_to_source_idx[l_cur]
            dx_m_np, dx_f_np = np.asarray(dx_m, dtype=np.float32), np.asarray(dx_f, dtype=np.float32)
            dM_m_np, dM_f_np = np.asarray(dM_m, dtype=np.float32), np.asarray(dM_f, dtype=np.float32)
            dx_sub_list.extend([dx_m_np, dx_f_np])
            dM_sub_list.extend([dM_m_np, dM_f_np])
            dx_sources[s_cur] = dx_m_np + dx_f_np
            dM_sources[s_cur] = dM_m_np + dM_f_np
            w_slot_layers.append(np.asarray(wsp, dtype=np.float32))
            if n_v > 0:
              dyn_over_stat_tok_sum[l_cur] += float(np.sum(np.where(vm_c, np.asarray(dr_tok, dtype=np.float64), 0.0)))
              nll_l = _jit_token_nll_from_x(params_compute, x_c, y_c)
              dom_nats[s_cur] += float(np.sum(np.where(vm_c, np.asarray(nll_l, dtype=np.float64), 0.0)))
            l_cur += 1

          for a_i in range(attn_lpb):
            ea_idx = eb * attn_lpb + a_i
            phys_a = phys_b * attn_lpb + a_i
            if has_eg and l_cur == cfg.external_engram_layer:
              assert engram_source_idx is not None
              x_c, m_c, next_ec, dxe, dMe = _jit_ext_engram_probe_step(trunk_p["ext_engram"], x_c, m_c, e23_c, e2_c, next_ec)
              dx_sources[engram_source_idx] = np.asarray(dxe, dtype=np.float32)
              dM_sources[engram_source_idx] = np.asarray(dMe, dtype=np.float32)
              if n_v > 0:
                nll_e = _jit_token_nll_from_x(params_compute, x_c, y_c)
                dom_nats[engram_source_idx] += float(np.sum(np.where(vm_c, np.asarray(nll_e, dtype=np.float64), 0.0)))

            x_in_layers.append(np.asarray(x_c, dtype=np.float32))
            M_in_layers.append(np.asarray(m_c, dtype=np.float32))

            (
                x_c, m_c, kl_n, vl_n, ck_n, cv_n,
                dx_m, dx_f, dM_m, dM_f,
                r_bp, r_sq, wsp, dr_tok, r_ms_tok,
            ) = _jit_attn_probe_step(
                trunk_attn_p[phys_a], x_c, m_c, positions, c_arr,
                bnd.prev_loc_k[:, ea_idx], bnd.prev_loc_v[:, ea_idx],
                bnd.prev_conv_k[:, ea_idx], bnd.prev_conv_v[:, ea_idx],
                k_buf[:, ea_idx], v_buf[:, ea_idx],
            )
            next_kl_list.append(kl_n); next_vl_list.append(vl_n)
            next_ck_list.append(ck_n); next_cv_list.append(cv_n)

            # Exact causal MRead attribution + valid-token-masked RoPE/port stats
            s_cur = layer_to_source_idx[l_cur]
            r_idx = attn_l_to_reader[l_cur]
            if n_v > 0:
              r_ms_np = np.asarray(r_ms_tok, dtype=np.float64)  # [B, W, 8]
              rope_ms_tok_sum[r_idx] += np.sum(r_ms_np[vm_c], axis=0)
              dyn_over_stat_tok_sum[l_cur] += float(np.sum(np.where(vm_c, np.asarray(dr_tok, dtype=np.float64), 0.0)))
              r_bp_np = np.asarray(r_bp, dtype=np.float32)
              r_sq_np = np.maximum(np.asarray(r_sq, dtype=np.float64), 1e-12)
              for s_i in range(s_cur):
                dots = np.sum(dM_sources[s_i] * r_bp_np, axis=(-2, -1), dtype=np.float64)
                mread_attr_sum[r_idx, s_i] += float(np.sum(np.where(vm_c, dots / r_sq_np, 0.0)))

            dx_m_np, dx_f_np = np.asarray(dx_m, dtype=np.float32), np.asarray(dx_f, dtype=np.float32)
            dM_m_np, dM_f_np = np.asarray(dM_m, dtype=np.float32), np.asarray(dM_f, dtype=np.float32)
            dx_sub_list.extend([dx_m_np, dx_f_np])
            dM_sub_list.extend([dM_m_np, dM_f_np])
            dx_sources[s_cur] = dx_m_np + dx_f_np
            dM_sources[s_cur] = dM_m_np + dM_f_np
            w_slot_layers.append(np.asarray(wsp, dtype=np.float32))

            if n_v > 0:
              nll_l = _jit_token_nll_from_x(params_compute, x_c, y_c)
              dom_nats[s_cur] += float(np.sum(np.where(vm_c, np.asarray(nll_l, dtype=np.float64), 0.0)))
            l_cur += 1

        # Trunk exit -> TPA Global KV Writer (capture M_trunk = m_c and exact TPA MRead attribution!)
        M_trunk_np = np.asarray(m_c, dtype=np.float32)
        nk, nv, next_cbk, next_cbv, tpa_bp, tpa_sq, _ = _jit_tpa_probe_step(
            trunk_p["tpa_kv"], x_c, m_c, positions, bnd.prev_glob_conv_bk, bnd.prev_glob_conv_bv
        )
        if n_v > 0:
          tpa_bp_np = np.asarray(tpa_bp, dtype=np.float32)
          tpa_sq_np = np.maximum(np.asarray(tpa_sq, dtype=np.float64), 1e-12)
          for s_i in range(n_trunk_src):
            dots = np.sum(dM_sources[s_i] * tpa_bp_np, axis=(-2, -1), dtype=np.float64)
            mread_attr_sum[tpa_reader_idx, s_i] += float(np.sum(np.where(vm_c, dots / tpa_sq_np, 0.0)))

        k_buf = jax.lax.dynamic_update_slice(k_buf, nk, (0, 0, 0, s0, 0))
        v_buf = jax.lax.dynamic_update_slice(v_buf, nv, (0, 0, 0, s0, 0))
        bnd = LoomTrunkBoundary(
            prev_loc_k=jnp.stack(next_kl_list, axis=1),
            prev_loc_v=jnp.stack(next_vl_list, axis=1),
            prev_conv_k=jnp.stack(next_ck_list, axis=1),
            prev_conv_v=jnp.stack(next_cv_list, axis=1),
            prev_glob_conv_bk=next_cbk,
            prev_glob_conv_bv=next_cbv,
            prev_mamba=jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *next_mamba_list) if next_mamba_list else bnd.prev_mamba,
            prev_m_shift=jnp.stack(next_ms_list, axis=1) if next_ms_list else bnd.prev_m_shift,
            prev_engram_conv=next_ec,
        )

        # Coda layers
        if cfg.n_coda_layers > 0:
          c_kl_n, c_vl_n, c_ck_n, c_cv_n, c_m_n, c_ms_n = [], [], [], [], [], []
          for cb in range(cfg.n_coda_blocks):
            if cfg.use_mamba3_first_layer:
              x_in_layers.append(np.asarray(x_c, dtype=np.float32))
              M_in_layers.append(np.asarray(m_c, dtype=np.float32))
              cm_prev = jax.tree.map(lambda a: a[:, cb], coda_m)
              cms_prev = coda_ms[:, cb]
              x_c, m_c, nm_c, nms_c, dx_m, dx_f, dM_m, dM_f, wsp, dr_tok = _jit_mamba_probe_step(
                  coda_mamba_p[cb], x_c, m_c, cm_prev, cms_prev
              )
              c_m_n.append(nm_c); c_ms_n.append(nms_c)
              s_cur = layer_to_source_idx[l_cur]
              dx_m_np, dx_f_np = np.asarray(dx_m, dtype=np.float32), np.asarray(dx_f, dtype=np.float32)
              dM_m_np, dM_f_np = np.asarray(dM_m, dtype=np.float32), np.asarray(dM_f, dtype=np.float32)
              dx_sub_list.extend([dx_m_np, dx_f_np]); dM_sub_list.extend([dM_m_np, dM_f_np])
              dx_sources[s_cur] = dx_m_np + dx_f_np
              dM_sources[s_cur] = dM_m_np + dM_f_np
              w_slot_layers.append(np.asarray(wsp, dtype=np.float32))
              if n_v > 0:
                dyn_over_stat_tok_sum[l_cur] += float(np.sum(np.where(vm_c, np.asarray(dr_tok, dtype=np.float64), 0.0)))
                nll_l = _jit_token_nll_from_x(params_compute, x_c, y_c)
                dom_nats[s_cur] += float(np.sum(np.where(vm_c, np.asarray(nll_l, dtype=np.float64), 0.0)))
              l_cur += 1

            for a_i in range(attn_lpb):
              ca_idx = cb * attn_lpb + a_i
              x_in_layers.append(np.asarray(x_c, dtype=np.float32))
              M_in_layers.append(np.asarray(m_c, dtype=np.float32))
              (
                  x_c, m_c, kl_n, vl_n, ck_n, cv_n,
                  dx_m, dx_f, dM_m, dM_f,
                  r_bp, r_sq, wsp, dr_tok, r_ms_tok,
              ) = _jit_attn_probe_step(
                  coda_attn_p[ca_idx], x_c, m_c, positions, c_arr,
                  coda_kl[:, ca_idx], coda_vl[:, ca_idx], coda_ck[:, ca_idx], coda_cv[:, ca_idx],
                  k_buf[:, n_ea + ca_idx], v_buf[:, n_ea + ca_idx],
              )
              c_kl_n.append(kl_n); c_vl_n.append(vl_n); c_ck_n.append(ck_n); c_cv_n.append(cv_n)
              s_cur = layer_to_source_idx[l_cur]
              r_idx = attn_l_to_reader[l_cur]
              if n_v > 0:
                r_ms_np = np.asarray(r_ms_tok, dtype=np.float64)
                rope_ms_tok_sum[r_idx] += np.sum(r_ms_np[vm_c], axis=0)
                dyn_over_stat_tok_sum[l_cur] += float(np.sum(np.where(vm_c, np.asarray(dr_tok, dtype=np.float64), 0.0)))
                r_bp_np = np.asarray(r_bp, dtype=np.float32)
                r_sq_np = np.maximum(np.asarray(r_sq, dtype=np.float64), 1e-12)
                for s_i in range(s_cur):
                  dots = np.sum(dM_sources[s_i] * r_bp_np, axis=(-2, -1), dtype=np.float64)
                  mread_attr_sum[r_idx, s_i] += float(np.sum(np.where(vm_c, dots / r_sq_np, 0.0)))
              dx_m_np, dx_f_np = np.asarray(dx_m, dtype=np.float32), np.asarray(dx_f, dtype=np.float32)
              dM_m_np, dM_f_np = np.asarray(dM_m, dtype=np.float32), np.asarray(dM_f, dtype=np.float32)
              dx_sub_list.extend([dx_m_np, dx_f_np]); dM_sub_list.extend([dM_m_np, dM_f_np])
              dx_sources[s_cur] = dx_m_np + dx_f_np
              dM_sources[s_cur] = dM_m_np + dM_f_np
              w_slot_layers.append(np.asarray(wsp, dtype=np.float32))
              if n_v > 0:
                nll_l = _jit_token_nll_from_x(params_compute, x_c, y_c)
                dom_nats[s_cur] += float(np.sum(np.where(vm_c, np.asarray(nll_l, dtype=np.float64), 0.0)))
              l_cur += 1

          coda_kl = jnp.stack(c_kl_n, axis=1); coda_vl = jnp.stack(c_vl_n, axis=1)
          coda_ck = jnp.stack(c_ck_n, axis=1); coda_cv = jnp.stack(c_cv_n, axis=1)
          if c_m_n:
            coda_m = jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *c_m_n)
            coda_ms = jnp.stack(c_ms_n, axis=1)

        if n_v <= 0:
          continue

        chunk_bytes = float(np.sum(np.where(vm_c, tb_b[:, s0:s1], 0)))
        total_valid_tok += n_v
        total_valid_bytes += chunk_bytes
        probe_bytes_by_dom[dname] += chunk_bytes

        x_fin_np = np.asarray(x_c, dtype=np.float32)
        M_fin_np = np.asarray(m_c, dtype=np.float32)
        dx_src_arr = np.stack(dx_sources, axis=0)  # [n_sources, B, W, D]
        dM_src_arr = np.stack(dM_sources, axis=0)  # [n_sources, B, W, d_k, d_h]

        # Mask flattened valid tokens [N_valid, ...] for exact token-wise statistics & dtype-safe closure check
        dx_valid = dx_src_arr[:, vm_c]                   # [n_sources, N_v, D]
        dM_valid = dM_src_arr[:, vm_c].reshape(n_sources, -1, cfg.loom_d_k * cfg.head_dim)
        xf_valid = x_fin_np[vm_c]                        # [N_v, D]
        Mt_valid = M_trunk_np[vm_c].reshape(-1, cfg.loom_d_k * cfg.head_dim)
        Mf_valid = M_fin_np[vm_c].reshape(-1, cfg.loom_d_k * cfg.head_dim)

        x_diff = xf_valid - np.sum(dx_valid, axis=0)
        M_diff = Mf_valid - np.sum(dM_valid, axis=0)
        max_x_closure_err = max(max_x_closure_err, float(np.max(np.abs(x_diff))))
        max_M_closure_err = max(max_M_closure_err, float(np.max(np.abs(M_diff))))
        max_rel_x_closure_err = max(
            max_rel_x_closure_err,
            float(np.max(np.linalg.norm(x_diff, axis=-1) / np.maximum(np.linalg.norm(xf_valid, axis=-1), 1e-6))),
        )
        max_rel_M_closure_err = max(
            max_rel_M_closure_err,
            float(np.max(np.linalg.norm(M_diff, axis=-1) / np.maximum(np.linalg.norm(Mf_valid, axis=-1), 1e-6))),
        )

        abs_dx_norm_sum += np.sum(np.linalg.norm(dx_valid, axis=-1), axis=-1)
        abs_dM_norm_sum += np.sum(np.linalg.norm(dM_valid, axis=-1), axis=-1)

        xf_sq = np.maximum(np.sum(np.square(xf_valid, dtype=np.float64), axis=-1), 1e-12)
        Mt_sq = np.maximum(np.sum(np.square(Mt_valid, dtype=np.float64), axis=-1), 1e-12)
        Mf_sq = np.maximum(np.sum(np.square(Mf_valid, dtype=np.float64), axis=-1), 1e-12)
        x_final_share_sum += np.sum(np.sum(dx_valid * xf_valid[None, :, :], axis=-1, dtype=np.float64) / xf_sq[None, :], axis=-1)
        M_trunk_share_sum[:n_trunk_src] += np.sum(
            np.sum(dM_valid[:n_trunk_src] * Mt_valid[None, :, :], axis=-1, dtype=np.float64) / Mt_sq[None, :], axis=-1
        )
        M_final_share_sum += np.sum(np.sum(dM_valid * Mf_valid[None, :, :], axis=-1, dtype=np.float64) / Mf_sq[None, :], axis=-1)

        # 18 x 18 full-layer token-wise cosine matrices
        dx_L = dx_valid[layer_source_indices]  # [18, N_v, D]
        dM_L = dM_valid[layer_source_indices]  # [18, N_v, d_k * d_h]
        ux_L = dx_L / np.maximum(np.linalg.norm(dx_L, axis=-1, keepdims=True), 1e-12)
        uM_L = dM_L / np.maximum(np.linalg.norm(dM_L, axis=-1, keepdims=True), 1e-12)
        cos_dx_layer_sum += np.einsum("ind,jnd->ij", ux_L, ux_L, optimize=True)
        cos_dM_layer_sum += np.einsum("ind,jnd->ij", uM_L, uM_L, optimize=True)

        # 36 x 36 sublayer (Mixer, FFN) token-wise cosine matrices
        dx_S = np.stack(dx_sub_list, axis=0)[:, vm_c]
        dM_S = np.stack(dM_sub_list, axis=0)[:, vm_c].reshape(2 * n_exec_L, -1, cfg.loom_d_k * cfg.head_dim)
        ux_S = dx_S / np.maximum(np.linalg.norm(dx_S, axis=-1, keepdims=True), 1e-12)
        uM_S = dM_S / np.maximum(np.linalg.norm(dM_S, axis=-1, keepdims=True), 1e-12)
        cos_dx_sub_sum += np.einsum("ind,jnd->ij", ux_S, ux_S, optimize=True)
        cos_dM_sub_sum += np.einsum("ind,jnd->ij", uM_S, uM_S, optimize=True)

        # Relative step norms ||dx_l|| / ||x_in_l|| and ||dM_l||_F / ||M_in_l||_F
        xin_L = np.stack(x_in_layers, axis=0)[:, vm_c]
        Min_L = np.stack(M_in_layers, axis=0)[:, vm_c].reshape(n_exec_L, -1, cfg.loom_d_k * cfg.head_dim)
        rel_dx_norm_sum += np.sum(
            np.linalg.norm(dx_L, axis=-1) / np.maximum(np.linalg.norm(xin_L, axis=-1), 1e-12), axis=-1
        )
        rel_dM_norm_sum += np.sum(
            np.linalg.norm(dM_L, axis=-1) / np.maximum(np.linalg.norm(Min_L, axis=-1), 1e-12), axis=-1
        )

        # 32-slot write profiles & looped-pair input/slot cosines
        wsp_L = np.stack(w_slot_layers, axis=0)[:, vm_c]  # [18, N_v, d_k]
        w_slot_vecs_sum += np.sum(wsp_L, axis=1)
        for p_idx, (li, lj) in enumerate(loop_pairs):
          wi = wsp_L[li] / np.maximum(np.linalg.norm(wsp_L[li], axis=-1, keepdims=True), 1e-12)
          wj = wsp_L[lj] / np.maximum(np.linalg.norm(wsp_L[lj], axis=-1, keepdims=True), 1e-12)
          w_slot_pair_cos_sum[p_idx] += float(np.sum(wi * wj))

          xi_u = xin_L[li] / np.maximum(np.linalg.norm(xin_L[li], axis=-1, keepdims=True), 1e-12)
          xj_u = xin_L[lj] / np.maximum(np.linalg.norm(xin_L[lj], axis=-1, keepdims=True), 1e-12)
          in_x_pair_cos_sum[p_idx] += float(np.sum(xi_u * xj_u))

          Mi_u = Min_L[li] / np.maximum(np.linalg.norm(Min_L[li], axis=-1, keepdims=True), 1e-12)
          Mj_u = Min_L[lj] / np.maximum(np.linalg.norm(Min_L[lj], axis=-1, keepdims=True), 1e-12)
          in_M_pair_cos_sum[p_idx] += float(np.sum(Mi_u * Mj_u))

    print(
        f"  [Step-5 probe] ({d_i}/{n_doms}) {dname:11s}: {n_probe} seqs in {time.perf_counter() - t_pd0:.1f}s "
        f"(cum valid_tokens={int(total_valid_tok):,d})",
        flush=True,
    )

  inv_tok = 1.0 / max(total_valid_tok, 1.0)
  # Macro-averaged Logit-Lens BPB (matches Cell 9 4-domain macro headline) + micro-averaged reference
  logit_lens_bpb_by_dom = {
      dname: (logit_lens_nats_by_dom[dname] / (math.log(2.0) * max(probe_bytes_by_dom[dname], 1.0)))
      for dname in eval_splits
      if probe_bytes_by_dom[dname] > 0.0
  }
  logit_lens_bpb_macro = (
      np.mean(np.stack(list(logit_lens_bpb_by_dom.values()), axis=0), axis=0)
      if logit_lens_bpb_by_dom
      else np.full((n_sources,), float("nan"), dtype=np.float64)
  )
  logit_lens_nats_micro = sum(logit_lens_nats_by_dom.values())
  logit_lens_bpb_micro = logit_lens_nats_micro / (math.log(2.0) * max(total_valid_bytes, 1.0))

  # Exact valid-token-masked global RMS for RoPE vs NoPE MRead / Ctrl slices
  rope_rms = np.sqrt(np.maximum(rope_ms_tok_sum * inv_tok, 0.0) + 1e-12)

  return {
      "valid_tokens": int(total_valid_tok),
      "valid_bytes": int(total_valid_bytes),
      "max_x_closure_err": max_x_closure_err,
      "max_M_closure_err": max_M_closure_err,
      "max_rel_x_closure_err": max_rel_x_closure_err,
      "max_rel_M_closure_err": max_rel_M_closure_err,
      "cos_dx_layer": cos_dx_layer_sum * inv_tok,
      "cos_dM_layer": cos_dM_layer_sum * inv_tok,
      "cos_dx_sub": cos_dx_sub_sum * inv_tok,
      "cos_dM_sub": cos_dM_sub_sum * inv_tok,
      "rel_dx_norm": rel_dx_norm_sum * inv_tok,
      "rel_dM_norm": rel_dM_norm_sum * inv_tok,
      "abs_dx_norm": abs_dx_norm_sum * inv_tok,
      "abs_dM_norm": abs_dM_norm_sum * inv_tok,
      "x_final_share": x_final_share_sum * inv_tok,
      "M_trunk_share": M_trunk_share_sum * inv_tok,
      "M_final_share": M_final_share_sum * inv_tok,
      "logit_lens_bpb": logit_lens_bpb_macro,
      "logit_lens_bpb_micro": logit_lens_bpb_micro,
      "logit_lens_bpb_by_domain": {k: v.tolist() for k, v in logit_lens_bpb_by_dom.items()},
      "w_slot_vecs": w_slot_vecs_sum * inv_tok,
      "w_slot_pair_cos": w_slot_pair_cos_sum * inv_tok,
      "in_x_pair_cos": in_x_pair_cos_sum * inv_tok,
      "in_M_pair_cos": in_M_pair_cos_sum * inv_tok,
      "dyn_over_stat": dyn_over_stat_tok_sum * inv_tok,
      "reader_labels": reader_labels,
      "mread_attr": mread_attr_sum * inv_tok,
      "rope_stats": rope_rms,
  }


t_pr0 = time.perf_counter()
probe_stats = run_step5_functional_similarity_probe()
_rel_closure_tol = 2e-2 if ACTIVE_DTYPE == "bfloat16" else 1e-3
print(
    f"[probe] Completed Step-5 dual-stream probe over {probe_stats['valid_tokens']:,d} tokens "
    f"in {time.perf_counter() - t_pr0:.1f}s | additive closure rel err: "
    f"x={probe_stats['max_rel_x_closure_err']:.2e} (abs={probe_stats['max_x_closure_err']:.2e}), "
    f"M={probe_stats['max_rel_M_closure_err']:.2e} (abs={probe_stats['max_M_closure_err']:.2e})",
    flush=True,
)
assert (
    probe_stats["max_rel_x_closure_err"] < _rel_closure_tol
    and probe_stats["max_rel_M_closure_err"] < _rel_closure_tol
), (
    f"Additive stream closure relative error exceeded {_rel_closure_tol} ({ACTIVE_DTYPE}): "
    f"x={probe_stats['max_rel_x_closure_err']:.3e}, M={probe_stats['max_rel_M_closure_err']:.3e}"
)

# --- Table 1: Chronological Per-Source Stream Budget, Step Sizes, Adjacent Cosine & Macro Logit-Lens BPB ---
print("\\n=== Table 1: Chronological Stream Contributions, Adjacent Cosine & Macro Logit-Lens BPB ===")
print(
    f"{'Stage / Layer':28s} | {'x_fin %':>7s} | {'M_tpa %':>7s} | {'M_fin %':>7s} | "
    f"{'||dx||/|x|':>10s} | {'||dM||/|M|':>10s} | {'cos_adj(x)':>10s} | {'cos_adj(M)':>10s} | {'Lens BPB':>8s}"
)
print("-" * 118)
for _s, _st in enumerate(stage_catalog):
  _xf_pct = 100.0 * probe_stats["x_final_share"][_s]
  _mt_pct = 100.0 * probe_stats["M_trunk_share"][_s]
  _mf_pct = 100.0 * probe_stats["M_final_share"][_s]
  _ll_bpb = probe_stats["logit_lens_bpb"][_s]
  if _st["l"] is None:
    print(
        f"{source_labels[_s]:28s} | {_xf_pct:6.2f}% | {_mt_pct:6.2f}% | {_mf_pct:6.2f}% | "
        f"{'n/a':>10s} | {'n/a':>10s} | {'n/a':>10s} | {'n/a':>10s} | {_ll_bpb:8.4f}"
    )
  else:
    _l = int(_st["l"])
    _rdx = probe_stats["rel_dx_norm"][_l]
    _rdM = probe_stats["rel_dM_norm"][_l]
    _cadj_x = f"{probe_stats['cos_dx_layer'][_l - 1, _l]:+.4f}" if _l > 0 else "   n/a  "
    _cadj_M = f"{probe_stats['cos_dM_layer'][_l - 1, _l]:+.4f}" if _l > 0 else "   n/a  "
    print(
        f"{source_labels[_s]:28s} | {_xf_pct:6.2f}% | {_mt_pct:6.2f}% | {_mf_pct:6.2f}% | "
        f"{_rdx:10.4f} | {_rdM:10.4f} | {_cadj_x:>10s} | {_cadj_M:>10s} | {_ll_bpb:8.4f}"
    )
print("-" * 118)
print(
    f"{'SUM CHECK':28s} | {100.0 * np.sum(probe_stats['x_final_share']):6.2f}% | "
    f"{100.0 * np.sum(probe_stats['M_trunk_share']):6.2f}% | {100.0 * np.sum(probe_stats['M_final_share']):6.2f}% |"
)

# --- Table 2: Looped Same-Weight Pass-1 vs Pass-2 Deep Dive ---
if loop_pairs:
  print("\\n=== Table 2: Looped Physical Layers — Pass 1 vs. Pass 2 Functional Similarity ===")
  print(
      f"{'Looped Pair (Same Weights)':28s} | {'cos(dx)':>8s} | {'dx_mix':>8s} | {'dx_ffn':>8s} | "
      f"{'cos(dM)':>8s} | {'dM_mix':>8s} | {'dM_ffn':>8s} | {'|dx2/1|':>7s} | {'|dM2/1|':>7s} | "
      f"{'cos(x_in)':>9s} | {'cos(M_in)':>9s} | {'slot_cos':>8s}"
  )
  print("-" * 144)
  for _pi, (_li, _lj) in enumerate(loop_pairs):
    _pair_name = f"L{_li:02d}<->L{_lj:02d} (B{layer_catalog[_li]['phys_block']}.{layer_catalog[_li]['kind']})"
    _cdx = probe_stats["cos_dx_layer"][_li, _lj]
    _cdx_m = probe_stats["cos_dx_sub"][2 * _li, 2 * _lj]
    _cdx_f = probe_stats["cos_dx_sub"][2 * _li + 1, 2 * _lj + 1]
    _cdM = probe_stats["cos_dM_layer"][_li, _lj]
    _cdM_m = probe_stats["cos_dM_sub"][2 * _li, 2 * _lj]
    _cdM_f = probe_stats["cos_dM_sub"][2 * _li + 1, 2 * _lj + 1]
    _si, _sj = layer_to_source_idx[_li], layer_to_source_idx[_lj]
    _rx = probe_stats["abs_dx_norm"][_sj] / max(probe_stats["abs_dx_norm"][_si], 1e-12)
    _rM = probe_stats["abs_dM_norm"][_sj] / max(probe_stats["abs_dM_norm"][_si], 1e-12)
    print(
        f"{_pair_name:28s} | {_cdx:+8.4f} | {_cdx_m:+8.4f} | {_cdx_f:+8.4f} | "
        f"{_cdM:+8.4f} | {_cdM_m:+8.4f} | {_cdM_f:+8.4f} | {_rx:7.3f} | {_rM:7.3f} | "
        f"{probe_stats['in_x_pair_cos'][_pi]:+9.4f} | {probe_stats['in_M_pair_cos'][_pi]:+9.4f} | "
        f"{probe_stats['w_slot_pair_cos'][_pi]:+8.4f}"
    )

# --- Table 3: Grouped Causal MRead Attribution (Does Pass 2 Read Pass 1's M Writes?) ---
def _stage_source_indices(stage_name: str) -> list[int]:
  return [idx for idx, s in enumerate(stage_catalog) if s["stage"] == stage_name]

_candidate_groups = [
    ("Init_M0", _stage_source_indices("init")),
    ("ExtEngram", _stage_source_indices("engram")),
    ("Prelude", _stage_source_indices("prelude")),
    ("Trunk", _stage_source_indices("trunk")),
    ("Loop_Pass1", _stage_source_indices("loop_pass1")),
    ("Loop_Pass2", _stage_source_indices("loop_pass2")),
    ("Coda", _stage_source_indices("coda")),
]
_src_groups = [(gn, idxs) for gn, idxs in _candidate_groups if idxs]

print("\\n=== Table 3: Exact Causal `MRead` Source Attribution (Row Sum == 100%) ===")
_hdr = " | ".join(f"{gn:>10s}" for gn, _ in _src_groups)
print(f"{'Reader Module':26s} | {_hdr} | {'Row Sum':>8s}")
print("-" * (39 + 13 * len(_src_groups)))
grouped_mread_attr: dict[str, dict[str, float]] = {}
for _ri, _rname in enumerate(probe_stats["reader_labels"]):
  _row_vals = {}
  _cells = []
  _rsum = 0.0
  for _gn, _gidxs in _src_groups:
    _val = float(np.sum(probe_stats["mread_attr"][_ri, _gidxs])) if _gidxs else 0.0
    _row_vals[_gn] = _val
    _rsum += _val
    _cells.append(f"{100.0 * _val:9.2f}%")
  grouped_mread_attr[_rname] = _row_vals
  print(f"{_rname:26s} | " + " | ".join(_cells) + f" | {100.0 * _rsum:7.2f}%")

# --- Table 4: RoPE vs NoPE Pre-Norm MRead/Control Ratio (v3 Pre-Add Scaler Diagnostic, Masked Valid Tokens) ---
print("\\n=== Table 4: Attention Pre-Norm RMS Ratio `RMS(MRead) / RMS(Ctrl)` on RoPE vs. NoPE Slices ===")
print(f"{'Attention Layer':26s} | {'Q RoPE M/x':>10s} | {'Q NoPE M/x':>10s} | {'K RoPE M/x':>10s} | {'K NoPE M/x':>10s} | {'Port dyn/stat':>13s}")
print("-" * 96)
_attn_ls = [c["l"] for c in layer_catalog if c["kind"] == "attn"]
for _ri, _al in enumerate(_attn_ls):
  _rs = probe_stats["rope_stats"][_ri]
  _qr = _rs[0] / max(_rs[1], 1e-12)
  _qn = _rs[2] / max(_rs[3], 1e-12)
  _kr = _rs[4] / max(_rs[5], 1e-12)
  _kn = _rs[6] / max(_rs[7], 1e-12)
  print(
      f"{layer_catalog[_al]['label']:26s} | {_qr:10.3f} | {_qn:10.3f} | {_kr:10.3f} | {_kn:10.3f} | "
      f"{probe_stats['dyn_over_stat'][_al]:13.3f}"
  )
'''


CELL_11_PLOT_AND_EXPORT = '''\
# =============================================================================
# CELL 11: 2x3 Visual Diagnostic Dashboard, Automated Verdict & Strict JSON Export
# =============================================================================
def _sanitize_json(obj: Any) -> Any:
  """Recursively convert numpy types and replace non-finite floats (NaN/Inf) with None for RFC-8259 JSON."""
  if isinstance(obj, dict):
    return {str(k): _sanitize_json(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [_sanitize_json(v) for v in obj]
  if isinstance(obj, np.ndarray):
    return _sanitize_json(obj.tolist())
  if isinstance(obj, (np.bool_, bool)):
    return bool(obj)
  if isinstance(obj, (np.integer, int)):
    return int(obj)
  if isinstance(obj, (np.floating, float)):
    val = float(obj)
    return val if math.isfinite(val) else None
  return obj


_full_bpb = bpb_ablation_results["full_2pass"]["macro"]["bpb_all"]
_1pass_bpb = bpb_ablation_results["skip_pass2_1pass"]["macro"]["bpb_all"]
_no_eg_bpb = bpb_ablation_results["no_engram"]["macro"]["bpb_all"]
_no_de_bpb = bpb_ablation_results["no_donor_embed"]["macro"]["bpb_all"]
_swa_bpb = bpb_ablation_results["swa_only_no_global_kv"]["macro"]["bpb_all"]

_adj_dx_mean = float(np.mean([probe_stats["cos_dx_layer"][i, i + 1] for i in range(n_exec_L - 1)]))
_adj_dM_mean = float(np.mean([probe_stats["cos_dM_layer"][i, i + 1] for i in range(n_exec_L - 1)]))
_loop_dx_mean = float(np.mean([probe_stats["cos_dx_layer"][i, j] for i, j in loop_pairs])) if loop_pairs else float("nan")
_loop_dM_mean = float(np.mean([probe_stats["cos_dM_layer"][i, j] for i, j in loop_pairs])) if loop_pairs else float("nan")

_p2_readers = [r for r in probe_stats["reader_labels"] if "loop_pass2" in r]
_p2_from_p1 = float(np.mean([grouped_mread_attr[r].get("Loop_Pass1", 0.0) for r in _p2_readers])) if _p2_readers else 0.0
_tpa_from_p1 = grouped_mread_attr["TPA_GlobalKV_Writer"].get("Loop_Pass1", 0.0)
_tpa_from_p2 = grouped_mread_attr["TPA_GlobalKV_Writer"].get("Loop_Pass2", 0.0)

print("\\n================ AUTOMATED STEP-5 & BPB DIAGNOSTIC SUMMARY ================")
print(f"1. Exact Held-Out 4-Domain Macro BPB (`full_2pass`): {_full_bpb:.4f} BPB")
print(f"   - Pass-2 Loop gain (`skip_pass2_1pass - full_2pass`): {_1pass_bpb - _full_bpb:+.4f} BPB (1-pass={_1pass_bpb:.4f})")
print(f"   - External Engram gain (`no_engram - full_2pass`)   : {_no_eg_bpb - _full_bpb:+.4f} BPB (no_engram={_no_eg_bpb:.4f})")
print(f"   - Donor Embed gain (`no_donor_embed - full_2pass`)  : {_no_de_bpb - _full_bpb:+.4f} BPB (no_donor={_no_de_bpb:.4f})")
print(f"   - Global TPA-KV gain (`swa_only - full_2pass`)      : {_swa_bpb - _full_bpb:+.4f} BPB (swa_only={_swa_bpb:.4f})")
print(f"2. Step-5 Adjacent-Layer Cosine: mean cos(dx_l, dx_{{l+1}}) = {_adj_dx_mean:+.4f} | mean cos_F(dM_l, dM_{{l+1}}) = {_adj_dM_mean:+.4f}")
if loop_pairs:
  print(f"3. Looped Pass-1 vs Pass-2 Same-Weight Cosine: mean cos(dx_p1, dx_p2) = {_loop_dx_mean:+.4f} | mean cos_F(dM_p1, dM_p2) = {_loop_dM_mean:+.4f}")
  print(
      f"4. Serial vs. Parallel Matrix Circuit: Pass-2 Attn MRead draws {100.0 * _p2_from_p1:.1f}% from Pass-1 M-writes; "
      f"TPA-KV Writer draws {100.0 * _tpa_from_p1:.1f}% from Pass-1 and {100.0 * _tpa_from_p2:.1f}% from Pass-2."
  )
print("===========================================================================")

try:
  import matplotlib.pyplot as plt
except ImportError as exc:
  plt = None
  print(f"[plot] matplotlib unavailable ({exc}); skipping dashboard PNG.", flush=True)

if plt is not None:
  fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
  short_lbls = [f"L{c['l']:02d}" for c in layer_catalog]

  # Panel 1: 18x18 Vector Stream dx Cosine Heatmap
  im0 = axes[0, 0].imshow(probe_stats["cos_dx_layer"], vmin=-0.6, vmax=1.0, cmap="RdBu_r")
  axes[0, 0].set_title("Vector Stream cos(dx_i, dx_j)")
  axes[0, 0].set_xticks(range(n_exec_L)); axes[0, 0].set_xticklabels(short_lbls, rotation=90, fontsize=7)
  axes[0, 0].set_yticks(range(n_exec_L)); axes[0, 0].set_yticklabels(short_lbls, fontsize=7)
  for li, lj in loop_pairs:
    axes[0, 0].plot(lj, li, "ko", markersize=4)
    axes[0, 0].plot(li, lj, "ko", markersize=4)
  fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

  # Panel 2: 18x18 Matrix Stream dM Frobenius Cosine Heatmap
  im1 = axes[0, 1].imshow(probe_stats["cos_dM_layer"], vmin=-0.6, vmax=1.0, cmap="RdBu_r")
  axes[0, 1].set_title("Matrix Stream Frobenius cos(dM_i, dM_j)")
  axes[0, 1].set_xticks(range(n_exec_L)); axes[0, 1].set_xticklabels(short_lbls, rotation=90, fontsize=7)
  axes[0, 1].set_yticks(range(n_exec_L)); axes[0, 1].set_yticklabels(short_lbls, fontsize=7)
  for li, lj in loop_pairs:
    axes[0, 1].plot(lj, li, "ko", markersize=4)
    axes[0, 1].plot(li, lj, "ko", markersize=4)
  fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

  # Panel 3: Exact Causal MRead Source Attribution Stacked Bars
  r_names_short = [r.split("(")[-1].rstrip(")") if "(" in r else "TPA_KV" for r in probe_stats["reader_labels"]]
  bottom = np.zeros((len(r_names_short),), dtype=np.float64)
  for gn, _ in _src_groups:
    vals = np.array([100.0 * grouped_mread_attr[r][gn] for r in probe_stats["reader_labels"]])
    axes[0, 2].bar(range(len(r_names_short)), vals, bottom=bottom, label=gn)
    bottom += vals
  axes[0, 2].set_title("Exact Causal MRead Source Attribution (%)")
  axes[0, 2].set_xticks(range(len(r_names_short)))
  axes[0, 2].set_xticklabels(r_names_short, rotation=60, ha="right", fontsize=7)
  axes[0, 2].legend(fontsize=7, loc="upper left")
  axes[0, 2].grid(True, axis="y", alpha=0.3)

  # Panel 4: Final Stream Additive Contribution Shares (%)
  x_pos = np.arange(n_sources)
  src_short = source_short_labels
  axes[1, 0].bar(x_pos - 0.18, 100.0 * probe_stats["x_final_share"], width=0.36, label="x_final share %")
  axes[1, 0].bar(x_pos + 0.18, 100.0 * probe_stats["M_trunk_share"], width=0.36, label="M_trunk (TPA) share %")
  axes[1, 0].set_title("Net Contribution to Final x & M_trunk (%)")
  axes[1, 0].set_xticks(x_pos); axes[1, 0].set_xticklabels(src_short, rotation=90, fontsize=7)
  axes[1, 0].legend(fontsize=8)
  axes[1, 0].grid(True, alpha=0.3)

  # Panel 5: Per-Layer Macro Logit-Lens BPB Trajectory (Chronological)
  axes[1, 1].plot(x_pos, probe_stats["logit_lens_bpb"], "o-", color="tab:purple")
  axes[1, 1].set_title("Chronological Macro Logit-Lens BPB Trajectory")
  axes[1, 1].set_xticks(x_pos); axes[1, 1].set_xticklabels(src_short, rotation=90, fontsize=7)
  axes[1, 1].set_ylabel("Bits Per Byte (BPB)")
  axes[1, 1].grid(True, alpha=0.3)

  # Panel 6: Held-Out Macro BPB Counterfactual Ablations
  ab_names = ["Full 2-Pass", "1-Pass (Skip P2)", "No Engram", "No DonorEmb", "SWA-Only"]
  ab_vals = [_full_bpb, _1pass_bpb, _no_eg_bpb, _no_de_bpb, _swa_bpb]
  bars = axes[1, 2].bar(range(len(ab_names)), ab_vals, color=["tab:blue", "tab:orange", "tab:red", "tab:cyan", "tab:gray"])
  axes[1, 2].set_title("Held-Out 4-Domain Macro BPB Counterfactuals")
  axes[1, 2].set_xticks(range(len(ab_names)))
  axes[1, 2].set_xticklabels(ab_names, rotation=25, ha="right", fontsize=8)
  axes[1, 2].set_ylabel("BPB (lower is better)")
  for bar, v in zip(bars, ab_vals):
    axes[1, 2].text(bar.get_x() + bar.get_width() / 2.0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
  axes[1, 2].grid(True, axis="y", alpha=0.3)

  plt.tight_layout()
  plot_path = OUT_PATH / "loom_v2_probe_dashboard.png"
  plt.savefig(plot_path, dpi=160)
  plt.show()
  plt.close(fig)
  print(f"[saved] Dashboard plot -> {plot_path}", flush=True)

probe_report = {
    "restored_step": restored_step,
    "restored_ckpt_path": restored_ckpt_path,
    "probe_dtype": ACTIVE_DTYPE,
    "param_counts": param_counts,
    "tokenizer_bytes_per_tok": domain_bytes_per_tok,
    "stream_bytes_per_tok": domain_stream_bytes_per_tok,
    "stream_mean_doc_tokens": domain_mean_doc_tokens,
    "exp02_historical_calibrated_bpb": {
        "stage1_tail_nats": EXP02_STAGE1_TAIL_NATS,
        "stage1_mix_bytes_per_tok": stage1_bytes_per_tok,
        "stage1_doc_weighted_bytes_per_tok": stage1_doc_weighted_bpt,
        "stage1_calibrated_bpb": exp02_stage1_calibrated_bpb,
        "stage2_tail_nats": EXP02_STAGE2_TAIL_NATS,
        "stage2_mix_bytes_per_tok": stage2_bytes_per_tok,
        "stage2_doc_weighted_bytes_per_tok": stage2_doc_weighted_bpt,
        "stage2_calibrated_bpb": exp02_stage2_calibrated_bpb,
    },
    "heldout_bpb_ablations": bpb_ablation_results,
    "layer_catalog": layer_catalog,
    "stage_catalog": stage_catalog,
    "source_labels": source_labels,
    "loop_pairs": [
        {
            "pass1_layer": li,
            "pass2_layer": lj,
            "label": f"{layer_catalog[li]['label']}<->{layer_catalog[lj]['label']}",
            "cos_dx": float(probe_stats["cos_dx_layer"][li, lj]),
            "cos_dx_mix": float(probe_stats["cos_dx_sub"][2 * li, 2 * lj]),
            "cos_dx_ffn": float(probe_stats["cos_dx_sub"][2 * li + 1, 2 * lj + 1]),
            "cos_dM": float(probe_stats["cos_dM_layer"][li, lj]),
            "cos_dM_mix": float(probe_stats["cos_dM_sub"][2 * li, 2 * lj]),
            "cos_dM_ffn": float(probe_stats["cos_dM_sub"][2 * li + 1, 2 * lj + 1]),
            "dx_norm_ratio_p2_over_p1": float(
                probe_stats["abs_dx_norm"][layer_to_source_idx[lj]]
                / max(probe_stats["abs_dx_norm"][layer_to_source_idx[li]], 1e-12)
            ),
            "dM_norm_ratio_p2_over_p1": float(
                probe_stats["abs_dM_norm"][layer_to_source_idx[lj]]
                / max(probe_stats["abs_dM_norm"][layer_to_source_idx[li]], 1e-12)
            ),
            "cos_x_in": float(probe_stats["in_x_pair_cos"][pi]),
            "cos_M_in": float(probe_stats["in_M_pair_cos"][pi]),
            "write_slot_cos": float(probe_stats["w_slot_pair_cos"][pi]),
        }
        for pi, (li, lj) in enumerate(loop_pairs)
    ],
    "step5_similarity": {
        "valid_tokens": probe_stats["valid_tokens"],
        "valid_bytes": probe_stats["valid_bytes"],
        "max_x_closure_err": probe_stats["max_x_closure_err"],
        "max_M_closure_err": probe_stats["max_M_closure_err"],
        "max_rel_x_closure_err": probe_stats["max_rel_x_closure_err"],
        "max_rel_M_closure_err": probe_stats["max_rel_M_closure_err"],
        "adjacent_dx_cos_mean": _adj_dx_mean,
        "adjacent_dM_cos_mean": _adj_dM_mean,
        "loop_pair_dx_cos_mean": _loop_dx_mean,
        "loop_pair_dM_cos_mean": _loop_dM_mean,
        "cos_dx_layer_18x18": probe_stats["cos_dx_layer"].tolist(),
        "cos_dM_layer_18x18": probe_stats["cos_dM_layer"].tolist(),
        "cos_dx_sub_36x36": probe_stats["cos_dx_sub"].tolist(),
        "cos_dM_sub_36x36": probe_stats["cos_dM_sub"].tolist(),
        "rel_dx_norm": probe_stats["rel_dx_norm"].tolist(),
        "rel_dM_norm": probe_stats["rel_dM_norm"].tolist(),
        "x_final_share": probe_stats["x_final_share"].tolist(),
        "M_trunk_share": probe_stats["M_trunk_share"].tolist(),
        "M_final_share": probe_stats["M_final_share"].tolist(),
        "logit_lens_bpb": probe_stats["logit_lens_bpb"].tolist(),
        "logit_lens_bpb_micro": probe_stats["logit_lens_bpb_micro"].tolist(),
        "logit_lens_bpb_by_domain": probe_stats["logit_lens_bpb_by_domain"],
        "dyn_over_stat_ports": probe_stats["dyn_over_stat"].tolist(),
        "w_slot_profiles": probe_stats["w_slot_vecs"].tolist(),
        "reader_labels": probe_stats["reader_labels"],
        "mread_attr_full": probe_stats["mread_attr"].tolist(),
        "mread_attr_grouped": grouped_mread_attr,
        "rope_vs_nope_rms": probe_stats["rope_stats"].tolist(),
    },
}

report_json_path = OUT_PATH / "loom_v2_probe_report.json"
report_json_path.write_text(
    json.dumps(_sanitize_json(probe_report), indent=2, allow_nan=False) + "\\n",
    encoding="utf-8",
)
donor_bundle.close()
print(f"[saved] Full probe report JSON -> {report_json_path}", flush=True)
'''


def build_loom_v2_probe_notebook() -> dict:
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
      _code_cell(CELL_01_CONFIG, "cell-01-probe-config"),
      _md_cell(
          "## Loom-YAM v2 — Step-5 Dual-Stream Functional Similarity & Exact BPB Probe Notebook\n\n"
          "Self-contained mechanistic & Bits-Per-Byte (BPB) evaluation notebook for **2-Pass Vertically Looped Loom-YAM v2** "
          "(`step_006000`). Runs in **~3–5 minutes on a free Kaggle GPU (T4×2 / P100 — 0 TPU quota used)**, TPU v5e-8, or CPU:\n"
          "1. **Attach Two Kaggle Datasets**: (a) your `qwen4-donor-16k` dataset (`qwen4_donor_manifest.json`) and "
          "(b) your saved training run output containing `step_006000`. Cell 8 auto-discovers both and restores the "
          "8-chip ZeRO-1 Orbax checkpoint onto replicated device memory.\n"
          "2. **Exact Single-Document Held-Out BPB + Counterfactuals**: Cell 9 measures exact per-token UTF-8 byte lengths "
          "from `qwen4_subset_16k.json`, calibrates Experiment 02's historical logged Stage-1/Stage-2 train losses to BPB, "
          "and evaluates strictly single-document held-out BPB (`all`, `<128`, `>=128`, `>=1024`) across all 4 domains plus "
          "`full_2pass` vs. `skip_pass2_1pass` vs. `no_engram` vs. `no_donor_embed` vs. `swa_only_no_global_kv`.\n"
          "3. **Step-5 Dual-Stream (`Δx`, `ΔM`) Similarity & Looped-Layer Circuit Probe**: Cell 10 computes full `18×18` "
          "(layer) and `36×36` (Mixer/FFN) cosine matrices for `Δx` and Frobenius `ΔM`, Pass-1 vs. Pass-2 same-weight "
          "alignment, exact linear `MRead` source attribution (`sum == 100%`), per-layer Logit-Lens BPB, and RoPE/NoPE "
          "`MRead`/`Ctrl` RMS ratios, exporting `loom_v2_probe_dashboard.png` and `loom_v2_probe_report.json`.",
          "cell-01b-probe-overview",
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
          "# CELL 5: Chunked Linear Cross-Entropy &Orbax Checkpoint Restore\n"
          "# =============================================================================\n"
          + model_body
          + "\n\n"
          + optim_body
          + "\n\n"
          + train_body
          + "\n\n"
          + checkpoint_body,
          "cell-05-model-ckpt",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6: Two-Pass OverTokenizer, Bit-Exact Qwen4 PLE Hash & 4-Bit Dequant\n"
          "# =============================================================================\n"
          + over_tok_body,
          "cell-06-over-tokenizer",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 7: Loom-YAM v2 Dual-Stream Architecture\n"
          "# =============================================================================\n"
          + loom_v2_body,
          "cell-07-loom-v2",
      ),
      _code_cell(CELL_08_LOAD_DONOR_AND_CKPT, "cell-08-load-donor-ckpt"),
      _code_cell(CELL_09_SINGLE_DOC_BPB_AND_ABLATIONS, "cell-09-bpb-ablations"),
      _code_cell(CELL_10_STEP5_SIMILARITY_PROBE, "cell-10-step5-similarity"),
      _code_cell(CELL_11_PLOT_AND_EXPORT, "cell-11-plot-export"),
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
  nb = build_loom_v2_probe_notebook()
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v2 Probe & BPB notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
