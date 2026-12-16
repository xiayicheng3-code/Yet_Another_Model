"""Generate a self-contained Kaggle GPU (T4/P100/L4) or CPU Attention-Sink Probe notebook
for the pretrained Chunkwise-Recurrent Loom-YAM v3 checkpoints on Hugging Face.

Answers decisively whether Loom-YAM v3 needs `attn_sink`:
  1. Inspects learned `attn_sink`, actual `LSE(t)`, and `sink_weight = sigmoid(s_h - LSE)`
     across position bands (`t<16`, `16-256`, `256-1K`, `1K-2K`).
  2. Measures implicit Doc-Start / Token-0 attention mass (`P(doc_pos == 0)`) per layer & head
     and Loom output gate `sigmoid(w_gate)` to test whether Loom `w_gate + o_bypass` already
     eliminates BOS attention sinks.
  3. Runs zero-shot loss & T=2048 Passkey ablation (`learned` vs `sink_off=-1e9` vs `sink=+4.0`)
     using CPU-mmap low-VRAM Qwen4 NF4 donor tables (safe on 15 GiB Kaggle T4 & CPU!).
"""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_v3_sink_probe_kaggle.ipynb"


def _code_cell(src: str) -> dict:
  lines = src.lstrip("\n").splitlines(keepends=True)
  return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": lines,
  }


def _md_cell(src: str) -> dict:
  lines = src.lstrip("\n").splitlines(keepends=True)
  return {
      "cell_type": "markdown",
      "metadata": {},
      "source": lines,
  }


CELL_00_TITLE = r"""
# Loom-YAM v3 Attention-Sink Diagnostic Probe (Kaggle GPU T4/P100/L4 or CPU)

Zero-retraining diagnostic on your pretrained **`Chunkwise-Recurrent-Transformer-76M`** (`post_loop` & `control`) checkpoints to determine whether **`attn_sink`** is:
1. **Unnecessary** (Loom `w_gate + o_bypass` already suppresses BOS / doc-start sinks, and `sink_off` doesn't hurt loss),
2. **LR-Starved** (heads dump `>25%–50%` attention onto `doc_pos == 0`, while `attn_sink ≈ +0.15..+0.40` couldn't climb to `LSE ≈ 6–8` in 1,250 steps at `lr=5e-4`), or
3. **Actively Useful** (`sink_off` degrades held-out loss or passkey retrieval).

**Hardware Safety:**
* Uses `torch.float32` on **CPU / Kaggle T4 (cc 7.5) / P100 (cc 6.0)** so it never hits T4's `BFloat16` GEMM crash; automatically uses `torch.bfloat16` on Ampere+ (`cc >= 8.0`).
* Keeps the `10.88 GB` Qwen4 NF4 donor table **mmap'd on CPU** (if mounted under `/kaggle/input`), moving only tiny `[B, T, 2048]` slices to GPU (`< 1.5 GB` peak VRAM!).
"""


CELL_01_CONFIG = r'''
# =============================================================================
# CELL 1: PROBE CONFIG (Edit ONLY this cell!)
# =============================================================================
HF_REPO = "YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B"
CODE_REPO = "https://github.com/xiayicheng3-code/Chunkwise_Recurrent_Transformer.git"

ARMS = ("post_loop", "control")       # Set to ("post_loop",) for a 2x faster single-arm check
SEQ_LEN = 2048                        # Must be a multiple of 256 (2048 = training length)
BATCH_SIZE = 1                        # 1 is safest on CPU & T4 15GB; use 2-4 on L4/A100
N_EVAL_WINDOWS = 16                   # 16 windows = 32K tokens (~30s on T4, ~3m on CPU); bump to 64 on GPU
N_PASSKEY = 16                        # T=2048 5-digit passkey probes (learned vs sink_off); 0 to skip

# Sink ablation modes:
#   - "learned"       : checkpoint's trained attn_sink
#   - "sink_off"      : -1e9 (exact standard softmax, zero sink)
#   - "sink_strong_4" : +4.0 diagnostic (tests if stronger sink helps or hurts!)
SINK_MODES = ("learned", "sink_off", "sink_strong_4")

# Auto-discover mounted Qwen4 donor tables (mmap'd on CPU -> zero VRAM/RAM OOM!)
DONOR_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/qwen4_donor_16k",
    ".",
)
# If donor dataset is NOT mounted, stream a few real docs from HF for zero-donor fallback
FALLBACK_HF_DATASET = "karpathy/climbmix-400b-shuffle"

FORCE_DEVICE = "auto"                 # "auto" | "cuda" | "cpu"
SEED = 42
OUT_DIR = "/kaggle/working" if __import__("pathlib").Path("/kaggle/working").exists() else "."
'''


CELL_02_SETUP = r'''
# =============================================================================
# CELL 2: Environment Setup, Code Checkout & Checkpoint Download
# =============================================================================
import os
import subprocess
import sys
from pathlib import Path

# Pure eager PyTorch (zero Triton dependency -> runs identically on T4, P100, L4, and CPU!)
os.environ["YAM_FAST"] = "0"
os.environ["YAM_FAST_ATTN"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Optional Kaggle HF_TOKEN secret
for _sec in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
  if os.environ.get(_sec):
    os.environ["HF_TOKEN"] = os.environ[_sec]
    break
else:
  try:
    from kaggle_secrets import UserSecretsClient
    _usc = UserSecretsClient()
    for _sec in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
      try:
        _tok = _usc.get_secret(_sec)
        if _tok:
          os.environ["HF_TOKEN"] = _tok
          os.environ["HUGGING_FACE_HUB_TOKEN"] = _tok
          break
      except Exception:
        pass
  except Exception:
    pass

# Ensure safetensors & huggingface_hub are installed
for pkg in ("safetensors", "huggingface_hub"):
  try:
    __import__(pkg)
  except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from huggingface_hub import hf_hub_download

if FORCE_DEVICE == "auto":
  DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
  DEVICE = torch.device(FORCE_DEVICE)

if DEVICE.type == "cuda":
  CC = torch.cuda.get_device_capability(DEVICE)
  COMPUTE_DTYPE = torch.bfloat16 if CC[0] >= 8 else torch.float32
  GPU_NAME = torch.cuda.get_device_name(DEVICE)
else:
  CC = (0, 0)
  COMPUTE_DTYPE = torch.float32
  GPU_NAME = "CPU"

print(
    f"[env] PyTorch {torch.__version__} | device={DEVICE} ({GPU_NAME}, cc={CC[0]}.{CC[1]}) | "
    f"compute_dtype={COMPUTE_DTYPE}",
    flush=True,
)

WORK_DIR = Path(OUT_DIR)
WORK_DIR.mkdir(parents=True, exist_ok=True)
CRT_DIR = WORK_DIR / "crt_repo"
if not (CRT_DIR / "yam_v3_cuda" / "model.py").exists():
  subprocess.check_call(["git", "clone", "--depth", "1", CODE_REPO, str(CRT_DIR)])
if str(CRT_DIR) not in sys.path:
  sys.path.insert(0, str(CRT_DIR))

from yam_v3_cuda.model import (
    LoomYAMv3CUDAConfig,
    LoomYAMv3CUDAModel,
    Mamba3State,
    _NEG_INF,
    apply_attn_xsa,
    apply_partial_rope,
    causal_conv1d_short_doc,
    depth_scaled_m_update,
    depth_scaled_x_update,
    make_doc_ids_and_positions,
    normalized_mread,
)
from yam_v3_cuda.over_tokenizer import (
    ByteLevelBPE,
    OverTokenizer,
    _NF4_CODEBOOK,
    _UE5M3_LUT_F32,
)

# Download checkpoints + tokenizer from HF
CKPT_PATHS = {}
for arm in ARMS:
  cfg_p = Path(hf_hub_download(repo_id=HF_REPO, filename=f"{arm}/config.json"))
  w_p = Path(hf_hub_download(repo_id=HF_REPO, filename=f"{arm}/model.safetensors"))
  CKPT_PATHS[arm] = (cfg_p, w_p)
  print(f"[hf] {arm:10s} -> {w_p}", flush=True)

TOK_PATH = Path(hf_hub_download(repo_id=HF_REPO, filename="tokenizer/qwen4_subset_16k.json"))
_tok_raw = __import__("json").loads(TOK_PATH.read_text(encoding="utf-8"))
TOKENIZER = ByteLevelBPE.from_dict(_tok_raw["small_bpe"] if "small_bpe" in _tok_raw else _tok_raw)
try:
  import regex as _re_mod
  _PRETOK_RE = _re_mod.compile(TOKENIZER.pretoken_pattern) if TOKENIZER.pretoken_pattern else _re_mod.compile(r"\s+|\S+")
except Exception:
  import re as _re_mod
  _PRETOK_RE = _re_mod.compile(r"\s+|\S+")


def encode_text(text: str) -> list[int]:
  ids: list[int] = []
  for m in _PRETOK_RE.finditer(text):
    ids.extend(TOKENIZER.encode_pretoken(m.group(0)))
  return ids


print(f"[hf] tokenizer  -> {TOK_PATH} (vocab={TOKENIZER.vocab_size}, eos={TOKENIZER.eos_token_id})", flush=True)
'''


CELL_03_DATA_AND_DONOR = r'''
# =============================================================================
# CELL 3: Low-VRAM CPU-Mmap Donor Tables & Held-Out Evaluation Windows
# =============================================================================
import json
import numpy as np


class CPUMmapDonorTables:
  """Zero-VRAM-overhead Qwen4 NF4_g32 Engram + FP16 embed gatherer (safe on Kaggle T4 & CPU!)."""

  def __init__(self, donor_dir: Path):
    self.donor_dir = Path(donor_dir)
    self.manifest = json.loads((self.donor_dir / "qwen4_donor_manifest.json").read_text())
    self.eos_id = int(self.manifest["small_eos_id"])
    self.vocab_size = int(self.manifest["small_vocab_size"])

    eng = self.manifest["engram_int4"]
    self.n_rows = int(eng["num_rows"])
    self.head_dim = int(eng["head_dim"])
    self.group_size = int(eng["group_size"])
    self.n_groups = self.head_dim // self.group_size
    self.m0, self.m1, self.m2 = (int(m) for m in eng["multipliers"])
    self.head_vocabs = np.asarray(eng["head_vocabs"], dtype=np.int64)
    self.head_offsets = np.asarray(eng["head_offsets"], dtype=np.int64)
    self.is_trigram = np.asarray([False] * 8 + [True] * 8, dtype=np.bool_)

    # 256-entry NF4 unpack LUT [256, 2] & UE5M3 scale LUT [256]
    lo = _NF4_CODEBOOK[np.arange(256, dtype=np.int32) & 0x0F]
    hi = _NF4_CODEBOOK[(np.arange(256, dtype=np.int32) >> 4) & 0x0F]
    self.nf4_lut = np.stack([lo, hi], axis=-1).astype(np.float32)
    self.scale_lut = _UE5M3_LUT_F32.astype(np.float32)

    self.packed = np.memmap(
        self.donor_dir / eng["packed_file"],
        mode="r",
        dtype=np.uint8,
        shape=(self.n_rows, self.head_dim // 2),
    )
    self.scales = np.load(self.donor_dir / eng["scales_file"], mmap_mode="r")
    self.embed = np.load(self.donor_dir / self.manifest["donor_embed"]["file"], mmap_mode="r")
    print(f"[donor] Mounted CPU-mmap Qwen4 NF4 tables from {self.donor_dir}", flush=True)

  def gather_batch(
      self, u0: np.ndarray, u1: np.ndarray, u2: np.ndarray, device: torch.device, dtype: torch.dtype
  ) -> tuple[torch.Tensor, torch.Tensor]:
    u0_i = u0.astype(np.int64)
    u1_i = u1.astype(np.int64)
    u2_i = u2.astype(np.int64)
    donor_embed = np.asarray(self.embed[u0_i], dtype=np.float32)

    h2 = (u0_i[..., None] * self.m0) ^ (u1_i[..., None] * self.m1)
    h3 = h2 ^ (u2_i[..., None] * self.m2)
    h_all = np.where(self.is_trigram, h3, h2)
    row_ids = np.remainder(h_all, self.head_vocabs) + self.head_offsets  # [B, T, 16]

    raw = np.asarray(self.packed[row_ids], dtype=np.int64)   # [B, T, 16, 64]
    sc_u8 = np.asarray(self.scales[row_ids], dtype=np.int64) # [B, T, 16, 4]
    vals = self.nf4_lut[raw].reshape(u0.shape + (16, self.n_groups, self.group_size))
    sc = self.scale_lut[sc_u8][..., None]
    engram_23 = (vals * sc).reshape(u0.shape + (16 * self.head_dim,))

    return (
        torch.from_numpy(donor_embed).to(device=device, dtype=dtype),
        torch.from_numpy(engram_23).to(device=device, dtype=dtype),
    )


def discover_donor_dir(search_dirs) -> Path | None:
  for root in search_dirs:
    p = Path(root)
    if not p.exists():
      continue
    if (p / "qwen4_donor_manifest.json").exists():
      return p
    for m in sorted(p.rglob("qwen4_donor_manifest.json")):
      return m.parent
  return None


DONOR_DIR = discover_donor_dir(DONOR_SEARCH_DIRS)
DONOR_TABLES = CPUMmapDonorTables(DONOR_DIR) if DONOR_DIR is not None else None


def _load_donor_bpe(donor_tables: CPUMmapDonorTables | None) -> ByteLevelBPE | None:
  """Load Qwen4's full donor BPE (identical across all 16K subsets!) for live OverTokenizer encoding."""
  if donor_tables is not None:
    d = donor_tables.donor_dir
    for cand in (
        donor_tables.manifest.get("donor_tokenizer_file"),
        "donor_tokenizer.json",
        "tokenizer.json",
    ):
      if cand and (d / cand).exists():
        return ByteLevelBPE.from_hf_tokenizer_json(d / cand)
  # Download Qwen4 donor tokenizer.json directly from HF if not bundled in donor_dir
  donor_repo = (
      donor_tables.manifest.get("donor_repo")
      if donor_tables is not None
      else "Qwen/Qwen4-35B-A3B-FP8"
  ) or "Qwen/Qwen4-35B-A3B-FP8"
  try:
    p = Path(hf_hub_download(repo_id=donor_repo, filename="tokenizer.json"))
    return ByteLevelBPE.from_hf_tokenizer_json(p)
  except Exception as e:
    print(f"[donor] Could not fetch Qwen4 donor tokenizer.json from {donor_repo}: {e}", flush=True)
    return None


def _donor_pretok_matches_checkpoint_tokenizer(donor_tables: CPUMmapDonorTables) -> bool:
  """Verify the mounted donor dataset's 16K small_bpe matches the HF checkpoint's 16K tokenizer bit-for-bit."""
  sub_rel = donor_tables.manifest.get("small_tokenizer_file") or donor_tables.manifest.get("subset_tokenizer_file")
  cand_paths = []
  if sub_rel:
    cand_paths.append(donor_tables.donor_dir / sub_rel)
  cand_paths.append(donor_tables.donor_dir / "qwen4_subset_16k.json")
  for cp in cand_paths:
    if cp.exists():
      mounted_raw = json.loads(cp.read_text(encoding="utf-8"))
      mounted_bpe = mounted_raw["small_bpe"] if "small_bpe" in mounted_raw else mounted_raw
      ckpt_bpe = _tok_raw["small_bpe"] if "small_bpe" in _tok_raw else _tok_raw
      return mounted_bpe.get("vocab") == ckpt_bpe.get("vocab")
  return False


OVER_TOK = None
if DONOR_TABLES is not None:
  _donor_bpe = _load_donor_bpe(DONOR_TABLES)
  if _donor_bpe is not None:
    OVER_TOK = OverTokenizer.load_with_donor(TOK_PATH, _donor_bpe)
    print(
        f"[donor] Built OverTokenizer pairing checkpoint 16K vocab ({OVER_TOK.small_bpe.vocab_size}) "
        f"with Qwen4 donor BPE ({_donor_bpe.vocab_size})",
        flush=True,
    )


def _iter_real_docs(target_chars: int = 300_000):
  try:
    from datasets import load_dataset
    ds = load_dataset(FALLBACK_HF_DATASET, split="train", streaming=True)
    got = 0
    for ex in ds:
      txt = ex.get("text") or ""
      if len(txt) < 400:
        continue
      yield txt
      got += len(txt)
      if got >= target_chars:
        return
  except Exception as e:
    print(f"[data] HF stream unavailable ({e}); using built-in synthetic prose fallback.", flush=True)
    base_txt = (
        "In a chunkwise recurrent transformer, local sliding-window attention captures fine-grained "
        "syntactic patterns within each 256-token window while multi-query global caches carry "
        "compressed semantic representations across chunk boundaries. "
    ) * 40
    for _ in range(32):
      yield base_txt


def build_eval_batches(n_windows: int, seq_len: int, eos_id: int = 256):
  """Load `n_windows` held-out sequences guaranteed to match the checkpoint's EXACT 16K tokenizer."""
  target_toks = n_windows * seq_len + 1

  # Case 1: Mounted donor dataset has matching 16K tokenizer AND pretokenized val split
  _pretok = (DONOR_TABLES.manifest.get("pretokenized") or {}) if DONOR_TABLES is not None else {}
  if (
      DONOR_TABLES is not None
      and "val" in _pretok
      and _donor_pretok_matches_checkpoint_tokenizer(DONOR_TABLES)
  ):
    meta = _pretok["val"]
    n_tok = int(meta["n_tokens"])
    s_dtype = np.uint16 if meta.get("small_dtype") == "uint16" else np.int32
    small = np.memmap(DONOR_TABLES.donor_dir / meta["small_ids"], mode="r", dtype=s_dtype, shape=(n_tok,))
    u0 = np.memmap(DONOR_TABLES.donor_dir / meta["donor_u0"], mode="r", dtype=np.int32, shape=(n_tok,))
    u1 = np.memmap(DONOR_TABLES.donor_dir / meta["donor_u1"], mode="r", dtype=np.int32, shape=(n_tok,))
    u2 = np.memmap(DONOR_TABLES.donor_dir / meta["donor_u2"], mode="r", dtype=np.int32, shape=(n_tok,))
    max_w = (n_tok - 1) // seq_len
    n_use = min(n_windows, max_w)
    stride = max(1, max_w // max(1, n_use))
    xs, ys, u0s, u1s, u2s = [], [], [], [], []
    for k in range(n_use):
      s0 = (k * stride) * seq_len
      xs.append(np.asarray(small[s0 : s0 + seq_len], dtype=np.int64))
      ys.append(np.asarray(small[s0 + 1 : s0 + seq_len + 1], dtype=np.int64))
      u0s.append(np.asarray(u0[s0 : s0 + seq_len], dtype=np.int32))
      u1s.append(np.asarray(u1[s0 : s0 + seq_len], dtype=np.int32))
      u2s.append(np.asarray(u2[s0 : s0 + seq_len], dtype=np.int32))
    print(f"[data] Loaded {n_use} pretokenized val windows (EXACT 16K tokenizer match + Qwen4 donor tables!)", flush=True)
    return {"has_donor": True, "x": np.stack(xs), "y": np.stack(ys), "u0": np.stack(u0s), "u1": np.stack(u1s), "u2": np.stack(u2s)}

  # Case 2: Mounted donor tables exist, but old/missing pretokenized 16K split -> re-tokenize live with OVER_TOK!
  if DONOR_TABLES is not None and OVER_TOK is not None:
    print(
        "[data] Mounted donor tables use a DIFFERENT 16K tokenizer than these checkpoints!\n"
        "       Ignoring old pretokenized small_ids -> re-tokenizing real text live with checkpoint's\n"
        "       EXACT 16K OverTokenizer while reusing the mounted frozen Qwen4 NF4/embed donor tables!",
        flush=True,
    )
    s_buf, u0_buf, u1_buf, u2_buf = [], [], [], []
    got = 0
    for txt in _iter_real_docs(target_chars=target_toks * 6):
      enc = OVER_TOK.encode(txt, add_eos=True)
      s_buf.append(enc.small_ids)
      u0_buf.append(enc.donor_u0)
      u1_buf.append(enc.donor_u1)
      u2_buf.append(enc.donor_u2)
      got += len(enc.small_ids)
      if got >= target_toks:
        break
    s_arr = np.concatenate(s_buf)[:target_toks].astype(np.int64)
    u0_arr = np.concatenate(u0_buf)[:target_toks - 1].astype(np.int32)
    u1_arr = np.concatenate(u1_buf)[:target_toks - 1].astype(np.int32)
    u2_arr = np.concatenate(u2_buf)[:target_toks - 1].astype(np.int32)
    print(f"[data] Re-tokenized {len(s_arr):,d} tokens with EXACT checkpoint 16K OverTokenizer + REAL Qwen4 donor!", flush=True)
    return {
        "has_donor": True,
        "x": s_arr[:-1].reshape(n_windows, seq_len),
        "y": s_arr[1:].reshape(n_windows, seq_len),
        "u0": u0_arr.reshape(n_windows, seq_len),
        "u1": u1_arr.reshape(n_windows, seq_len),
        "u2": u2_arr.reshape(n_windows, seq_len),
    }

  # Case 3: No donor tables mounted -> zero-donor fallback using checkpoint's EXACT 16K tokenizer
  print(
      "[data] WARNING: qwen4_donor_16k not mounted -> using ZERO-DONOR fallback with checkpoint's exact 16K tokenizer.\n"
      "       Mount your qwen4_donor_16k dataset (even with an older 16K vocab!) to auto-enable real Qwen4 Engram + donor embed!",
      flush=True,
  )
  toks = []
  for txt in _iter_real_docs(target_chars=target_toks * 6):
    toks.extend(encode_text(txt))
    toks.append(eos_id)
    if len(toks) >= target_toks:
      break
  arr = np.asarray(toks[:target_toks], dtype=np.int64)
  return {
      "has_donor": False,
      "x": arr[:-1].reshape(n_windows, seq_len),
      "y": arr[1:].reshape(n_windows, seq_len),
      "u0": None, "u1": None, "u2": None,
  }


EVAL_DATA = build_eval_batches(N_EVAL_WINDOWS, SEQ_LEN, eos_id=TOKENIZER.eos_token_id or 256)
'''


CELL_04_INSTRUMENTED_PROBE = r'''
# =============================================================================
# CELL 4: T4/CPU-Safe Instrumented Forward & Exact Sink / BOS-Mass Telemetry
# =============================================================================
import math
from collections import defaultdict
import torch.nn.functional as F
from safetensors.torch import load_file


BANDS = (
    ("t<16", 1, 16),
    ("16-256", 16, 256),
    ("256-1K", 256, 1024),
    ("1K-2K", 1024, 2048),
)


class SinkTelemetryTracker:
  """Accumulates exact per-layer LSE, sink_weight, Doc-Start BOS mass, and Loom w_gate stats."""

  def __init__(self):
    self.stats = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    self.head_bos_long = defaultdict(lambda: [None, None])  # layer -> [sum_per_head, count_per_head]

  def _add(self, layer: str, key: str, vals: torch.Tensor, mask: torch.Tensor):
    m = mask.bool()
    cnt = int(m.sum().item())
    if cnt == 0:
      return
    s = float(vals.float()[m].sum().item())
    acc = self.stats[layer][key]
    acc[0] += s
    acc[1] += cnt

  def record_gate(self, layer: str, g_sig: torch.Tensor):
    # g_sig: [B, T_or_W, H_q]
    acc = self.stats[layer]["w_gate"]
    acc[0] += float(g_sig.float().sum().item())
    acc[1] += int(g_sig.numel())

  def record_attn(
      self,
      layer: str,
      lse: torch.Tensor,           # [B, H_q, Q] fp32
      sink_weight: torch.Tensor,   # [B, H_q, Q] fp32 = sigmoid(s_h - lse)
      raw_bos_prob: torch.Tensor,  # [B, H_q, Q] fp32 = raw softmax mass on doc_pos==0
      post_bos_prob: torch.Tensor, # [B, H_q, Q] fp32 = (1 - sink_weight) * raw_bos_prob
      doc_pos_q: torch.Tensor,     # [B, Q] int32
      has_any: torch.Tensor,       # [B, 1, Q] bool
  ):
    bsz, hq, q_len = lse.shape
    dp = doc_pos_q.unsqueeze(1).expand(bsz, hq, q_len)
    valid = has_any.expand(bsz, hq, q_len)

    for bname, lo, hi in BANDS:
      bm = valid & (dp >= lo) & (dp < hi)
      self._add(layer, f"lse:{bname}", lse, bm)
      self._add(layer, f"sink_w:{bname}", sink_weight, bm)
      self._add(layer, f"raw_bos:{bname}", raw_bos_prob, bm)
      self._add(layer, f"post_bos:{bname}", post_bos_prob, bm)

    # Track per-head BOS mass on long positions (doc_pos >= 256) to catch dedicated sink heads!
    bm_long = valid & (dp >= 256)
    if bm_long.any():
      h_sum = (raw_bos_prob.float() * bm_long.float()).sum(dim=(0, 2)).cpu().numpy()
      h_cnt = bm_long.float().sum(dim=(0, 2)).cpu().numpy()
      cur = self.head_bos_long[layer]
      if cur[0] is None:
        cur[0], cur[1] = h_sum, h_cnt
      else:
        cur[0] += h_sum
        cur[1] += h_cnt

  def mean(self, layer: str, key: str) -> float:
    s, c = self.stats[layer][key]
    return s / c if c > 0 else float("nan")

  def max_head_bos_long(self, layer: str) -> float:
    cur = self.head_bos_long[layer]
    if cur[0] is None:
      return float("nan")
    means = np.where(cur[1] > 0, cur[0] / np.maximum(cur[1], 1.0), 0.0)
    return float(means.max())


def _sdpa_with_lse_and_doc0(
    q: torch.Tensor,       # [B, H_kv, g, Q, d_h]
    k: torch.Tensor,       # [B, H_kv, K, d_h]
    v: torch.Tensor,       # [B, H_kv, K, d_h]
    mask: torch.Tensor,    # [B, 1, 1, Q, K] bool
    doc0_k_mask: torch.Tensor | None,  # [B, 1, 1, Q, K] bool (True where key is query's doc_pos==0!)
    scale: float,
):
  """Exact FP32-accum SDPA returning `(out_f32, lse_f32, doc0_mass_f32)` (safe on T4 & CPU!)."""
  bsz, hkv, g, q_len, dh = q.shape
  k_len = k.shape[2]
  dtype = q.dtype
  q_2d = q.reshape(bsz * hkv, g * q_len, dh)
  k_t = k.transpose(-1, -2).reshape(bsz * hkv, dh, k_len)
  v_2d = v.reshape(bsz * hkv, k_len, dh)

  logits = (torch.bmm(q_2d, k_t).float() * scale).view(bsz, hkv, g, q_len, k_len)
  logits = logits.masked_fill(~mask, _NEG_INF)
  lse = torch.logsumexp(logits, dim=-1)  # [B, H_kv, g, Q]
  probs = torch.softmax(logits, dim=-1)
  probs = probs.masked_fill(~mask, 0.0)
  out = torch.bmm(probs.to(dtype).reshape(bsz * hkv, g * q_len, k_len), v_2d).float()
  if doc0_k_mask is not None:
    doc0_mass = (probs * doc0_k_mask.float()).sum(dim=-1)  # [B, H_kv, g, Q]
  else:
    doc0_mass = torch.zeros_like(lse)
  return out.view(bsz, hkv, g, q_len, dh), lse, doc0_mass


def _joint_chunk_attn_instrumented(
    q, k_loc_prev, v_loc_prev, k_loc_curr, v_loc_curr,
    k_glob_active, v_glob_active,
    doc_ids_c, doc_pos_c, prev_loc_doc, prev_loc_pos, doc_glob_active, pos_glob_active,
    chunk_idx, attn_sink, cfg, layer_name, tracker,
):
  bsz, n_heads, w, dh = q.shape
  scale = dh ** -0.5

  q_loc = q.view(bsz, cfg.n_kv_heads, cfg.kv_groups, w, dh)
  k_loc = torch.cat([k_loc_prev, k_loc_curr], dim=2)
  v_loc = torch.cat([v_loc_prev, v_loc_curr], dim=2)
  loc_doc = torch.cat([prev_loc_doc, doc_ids_c], dim=1)
  loc_dpos = torch.cat([prev_loc_pos, doc_pos_c], dim=1)

  q_pos = chunk_idx * w + torch.arange(w, device=q.device, dtype=torch.int32).unsqueeze(1)
  loc_pos = (chunk_idx - 1) * w + torch.arange(2 * w, device=q.device, dtype=torch.int32).unsqueeze(0)
  loc_causal = (loc_pos >= 0) & (loc_pos < q_pos) & (loc_pos >= (q_pos - w + 1))
  loc_same = doc_ids_c.unsqueeze(-1) == loc_doc.unsqueeze(1)
  loc_mask = loc_causal.unsqueeze(0) & loc_same
  has_loc = loc_mask.any(dim=-1).unsqueeze(1)  # [B, 1, W]
  loc_doc0 = loc_mask & (loc_dpos.unsqueeze(1) == 0)

  out_loc_g, lse_loc_g, bos_loc_g = _sdpa_with_lse_and_doc0(
      q_loc, k_loc, v_loc,
      loc_mask.view(bsz, 1, 1, w, 2 * w),
      loc_doc0.view(bsz, 1, 1, w, 2 * w) if tracker is not None else None,
      scale,
  )
  out_loc = out_loc_g.view(bsz, n_heads, w, dh)
  lse_loc = lse_loc_g.view(bsz, n_heads, w)
  bos_loc = bos_loc_g.view(bsz, n_heads, w)

  sink_v = attn_sink.float().view(1, n_heads, 1)
  if chunk_idx == 0 or k_glob_active is None:
    sink_scale = torch.sigmoid(lse_loc - sink_v)
    if tracker is not None:
      sink_w = torch.sigmoid(sink_v - lse_loc)
      tracker.record_attn(layer_name, lse_loc, sink_w, bos_loc, bos_loc * sink_scale, doc_pos_c, has_loc)
    out = torch.where(has_loc.unsqueeze(-1), out_loc * sink_scale.unsqueeze(-1), torch.zeros_like(out_loc))
    return out.to(q.dtype)

  q_glob = q.view(bsz, cfg.n_global_kv_heads, cfg.global_kv_groups, w, dh)
  t_act = k_glob_active.shape[2]
  glob_pos = torch.arange(t_act, device=q.device, dtype=torch.int32).unsqueeze(0)
  glob_causal = glob_pos <= (q_pos - w)
  glob_same = doc_ids_c.unsqueeze(-1) == doc_glob_active.unsqueeze(1)
  glob_mask = glob_causal.unsqueeze(0) & glob_same
  has_glob = glob_mask.any(dim=-1).unsqueeze(1)
  glob_doc0 = glob_mask & (pos_glob_active.unsqueeze(1) == 0)

  out_glob_g, lse_glob_g, bos_glob_g = _sdpa_with_lse_and_doc0(
      q_glob, k_glob_active, v_glob_active,
      glob_mask.view(bsz, 1, 1, w, t_act),
      glob_doc0.view(bsz, 1, 1, w, t_act) if tracker is not None else None,
      scale,
  )
  out_glob = out_glob_g.view(bsz, n_heads, w, dh)
  lse_glob = lse_glob_g.view(bsz, n_heads, w)
  bos_glob = bos_glob_g.view(bsz, n_heads, w)

  lse_loc_eff = torch.where(has_loc, lse_loc, torch.full_like(lse_loc, _NEG_INF))
  lse_glob_eff = torch.where(has_glob, lse_glob, torch.full_like(lse_glob, _NEG_INF))
  m_max = torch.maximum(lse_loc_eff, lse_glob_eff)
  w_loc = torch.where(has_loc, torch.exp(lse_loc_eff - m_max), torch.zeros_like(lse_loc))
  w_glob = torch.where(has_glob, torch.exp(lse_glob_eff - m_max), torch.zeros_like(lse_glob))
  denom = torch.clamp_min(w_loc + w_glob, 1e-30)
  out = (w_loc.unsqueeze(-1) * out_loc + w_glob.unsqueeze(-1) * out_glob) / denom.unsqueeze(-1)
  lse_joint = m_max + torch.log(denom)
  sink_scale = torch.sigmoid(lse_joint - sink_v)
  has_any = has_loc | has_glob

  if tracker is not None:
    raw_bos = (w_loc * bos_loc + w_glob * bos_glob) / denom
    sink_w = torch.sigmoid(sink_v - lse_joint)
    tracker.record_attn(layer_name, lse_joint, sink_w, raw_bos, raw_bos * sink_scale, doc_pos_c, has_any)

  out = torch.where(has_any.unsqueeze(-1), out * sink_scale.unsqueeze(-1), torch.zeros_like(out))
  return out.to(q.dtype)


@torch.no_grad()
def forward_v3_probe(
    model: LoomYAMv3CUDAModel,
    input_ids: torch.Tensor,
    engram_23: torch.Tensor | None,
    donor_embed: torch.Tensor | None,
    compute_dtype: torch.dtype,
    sink_mode: str = "learned",
    tracker: SinkTelemetryTracker | None = None,
):
  """Exact LoomYAMv3CUDAModel forward in `compute_dtype` (T4/P100/CPU safe!) with sink override + telemetry."""
  cfg = model.cfg
  bsz, seq_len = input_ids.shape
  w = cfg.chunk_size
  m_chunks = seq_len // w
  device = input_ids.device
  dtype = compute_dtype
  eps = cfg.rms_norm_eps

  def _get_sink(param: torch.Tensor) -> torch.Tensor:
    if sink_mode == "learned":
      return param
    if sink_mode == "sink_off":
      return torch.full_like(param, -1e9)
    if sink_mode == "sink_strong_4":
      return torch.full_like(param, 4.0)
    raise ValueError(f"Unknown sink_mode={sink_mode!r}")

  doc_ids, doc_pos = make_doc_ids_and_positions(input_ids, cfg.eos_token_id)

  tok_emb = model.tok_emb(input_ids).to(dtype)
  if cfg.donor_embed_dim > 0 and donor_embed is not None:
    tok_emb = tok_emb + model.donor_proj(model.donor_norm(donor_embed.to(dtype)))

  has_ext = cfg.use_external_engram and (engram_23 is not None)
  if has_ext:
    e23_all = engram_23.to(dtype)
    e2_all = e23_all[..., : cfg.external_engram_dim_2]
  else:
    e23_all = e2_all = None

  n_eb = cfg.n_exec_trunk_blocks
  n_g = cfg.n_global_kv_groups
  k_pad = max(cfg.kv_conv_kernel - 1, 0)
  e_pad = max(cfg.external_engram_conv_kernel - 1, 0)

  prev_loc_k = [torch.zeros((bsz, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
  prev_loc_v = [torch.zeros((bsz, cfg.n_kv_heads, w, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
  prev_ck = [torch.zeros((bsz, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
  prev_cv = [torch.zeros((bsz, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_eb)]
  prev_gck = [torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_g)]
  prev_gcv = [torch.zeros((bsz, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dtype, device=device) for _ in range(n_g)]
  prev_mamba = [
      Mamba3State(
          ssm_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_d_state, cfg.mamba3_headdim), dtype=torch.float32, device=device),
          angle_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_num_rope_angles), dtype=torch.float32, device=device),
          k_state=torch.zeros((bsz, cfg.mamba3_mimo_rank, cfg.mamba3_nheads, cfg.mamba3_d_state), dtype=dtype, device=device),
          v_state=torch.zeros((bsz, cfg.mamba3_nheads, cfg.mamba3_headdim), dtype=dtype, device=device),
      )
      for _ in range(n_eb)
  ]
  prev_m_shift = [torch.zeros((bsz, cfg.loom_d_k, cfg.head_dim), dtype=torch.float32, device=device) for _ in range(n_eb)]
  prev_eng_conv = torch.zeros((bsz, e_pad, cfg.d_model), dtype=dtype, device=device)
  prev_loc_doc = torch.full((bsz, w), -1, dtype=torch.int32, device=device)
  prev_loc_pos = torch.full((bsz, w), -1, dtype=torch.int32, device=device)

  k_glob_chunks = [[] for _ in range(n_g)]
  v_glob_chunks = [[] for _ in range(n_g)]
  x_chunks_out, m_chunks_out = [], []

  hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
  for c in range(m_chunks):
    s0, s1 = c * w, (c + 1) * w
    tok_c = tok_emb[:, s0:s1]
    doc_c = doc_ids[:, s0:s1]
    pos_c = doc_pos[:, s0:s1]

    prev_doc_id = prev_loc_doc[:, -1]
    prev_conv_doc = prev_loc_doc[:, -k_pad:] if k_pad > 0 else prev_loc_doc[:, :0]
    prev_eng_doc = prev_loc_doc[:, -e_pad:] if e_pad > 0 else prev_loc_doc[:, :0]

    x_c = model.emb_norm(tok_c).float()
    m_raw = model.m_init_proj(tok_c).view(bsz, w, cfg.loom_d_k, dh).float()
    m_c = m_raw * torch.rsqrt(m_raw.square().mean(dim=(-2, -1), keepdim=True) + eps) * model.m_init_scale.view(1, 1, 1, dh)

    if c > 0:
      k_act = [torch.cat(k_glob_chunks[g], dim=2) for g in range(n_g)]
      v_act = [torch.cat(v_glob_chunks[g], dim=2) for g in range(n_g)]
      doc_act = doc_ids[:, :s0]
      pos_act = doc_pos[:, :s0]
    else:
      k_act = [None] * n_g
      v_act = [None] * n_g
      doc_act = pos_act = None

    x_taps = [None] * n_g
    m_taps = [None] * n_g

    for e_idx in range(n_eb):
      phys_b = cfg.trunk_block_schedule[e_idx]
      kv_g = cfg.trunk_kv_group_of_block[phys_b]
      w_start = 2 + 4 * e_idx
      core = model.trunk_cores[phys_b]
      ctrl = model.exec_ctrls[e_idx]
      lname = f"E{e_idx}(B{phys_b})"

      # Layer 0: MShift + Mamba-3 + FFN
      x_n0 = core.mamba_norm(x_c.to(dtype))
      if cfg.loom_mshift_at_block_start:
        m_c, next_m_last = ctrl.mshift(m_c, x_n0, prev_m_shift[e_idx], doc_c, prev_doc_id)
      else:
        next_m_last = m_c[:, -1]
      y_mamba, next_mamba = core.mamba.forward_chunk_doc(x_n0, prev_mamba[e_idx], doc_c, prev_doc_id)
      m_heads = core.m_head_proj(y_mamba).view(bsz, w, cfg.mamba3_nheads, dh)
      wk_m = ctrl.mamba_ports(x_n0)
      x_c = depth_scaled_x_update(x_c, y_mamba, ctrl.post_mamba_x, w_start, eps)
      m_c = depth_scaled_m_update(m_c, wk_m, m_heads, ctrl.post_mamba_m, w_start, eps)

      dx_mf, mv_mf = core.mamba_ffn(x_c, dtype)
      wk_mf = ctrl.mamba_ffn_ports(x_c.to(dtype))
      x_c = depth_scaled_x_update(x_c, dx_mf, ctrl.post_mffn_x, w_start + 1, eps)
      m_c = depth_scaled_m_update(m_c, wk_mf, mv_mf, ctrl.post_mffn_m, w_start + 1, eps)

      # Layer 1: Instrumented Loom-Attn + XSA+ + FFN
      x_n1 = core.attn_norm(x_c.to(dtype))
      all_ports = ctrl.attn_ports(x_n1)
      n_read = 2 * hq + 2 * hkv
      reads = normalized_mread(m_c, all_ports[:, :, :n_read, :], dtype, eps)
      write_keys = all_ports[:, :, n_read:, :]
      q_m, k_m, v_m, o_bypass = (
          reads[:, :, :hq, :],
          reads[:, :, hq : hq + hkv, :],
          reads[:, :, hq + hkv : hq + 2 * hkv, :],
          reads[:, :, hq + 2 * hkv :, :],
      )
      g_q = (2.0 * torch.sigmoid(core.q_m_scale_logit)).to(dtype).view(1, 1, hq, dh)
      g_k = (2.0 * torch.sigmoid(core.k_m_scale_logit)).to(dtype).view(1, 1, hkv, dh)
      q = g_q * q_m + core.w_q_ctrl(x_n1).view(bsz, w, hq, dh)
      k_loc = g_k * k_m + core.w_k_ctrl(x_n1).view(bsz, w, hkv, dh)
      v_loc = v_m
      gate_logits = core.w_gate(x_n1)

      k_loc, next_ck = causal_conv1d_short_doc(k_loc, core.conv_k_loc, prev_ck[e_idx], doc_c, prev_conv_doc)
      v_loc, next_cv = causal_conv1d_short_doc(v_loc, core.conv_v_loc, prev_cv[e_idx], doc_c, prev_conv_doc)
      q = apply_partial_rope(core.q_norm(q), pos_c, cfg.rope_fraction, cfg.rope_theta)
      k_loc = apply_partial_rope(core.k_loc_norm(k_loc), pos_c, cfg.rope_fraction, cfg.rope_theta)

      q_h, k_loc_h, v_loc_h = q.transpose(1, 2), k_loc.transpose(1, 2), v_loc.transpose(1, 2)
      attn_h = _joint_chunk_attn_instrumented(
          q_h, prev_loc_k[e_idx], prev_loc_v[e_idx], k_loc_h, v_loc_h,
          k_act[kv_g], v_act[kv_g],
          doc_c, pos_c, prev_loc_doc, prev_loc_pos, doc_act, pos_act,
          c, _get_sink(core.attn_sink), cfg, lname, tracker,
      )
      attn_h = apply_attn_xsa(attn_h, v_loc_h, cfg.attn_xsa_mode, eps)
      g_sig = torch.sigmoid(gate_logits.float())
      if tracker is not None:
        tracker.record_gate(lname, g_sig)
      o_heads = (attn_h.transpose(1, 2).float() * g_sig.unsqueeze(-1) + o_bypass.float()).to(dtype)

      dx_a = core.w_o(o_heads.reshape(bsz, w, hq * dh))
      x_c = depth_scaled_x_update(x_c, dx_a, ctrl.post_attn_x, w_start + 2, eps)
      m_c = depth_scaled_m_update(m_c, write_keys, o_heads, ctrl.post_attn_m, w_start + 2, eps)

      dx_af, mv_af = core.attn_ffn(x_c, dtype)
      wk_af = ctrl.attn_ffn_ports(x_c.to(dtype))
      x_c = depth_scaled_x_update(x_c, dx_af, ctrl.post_affn_x, w_start + 3, eps)
      m_c = depth_scaled_m_update(m_c, wk_af, mv_af, ctrl.post_affn_m, w_start + 3, eps)

      prev_mamba[e_idx], prev_m_shift[e_idx] = next_mamba, next_m_last
      prev_loc_k[e_idx], prev_loc_v[e_idx] = k_loc_h, v_loc_h
      prev_ck[e_idx], prev_cv[e_idx] = next_ck, next_cv

      if has_ext and e_idx == cfg.external_engram_after_exec_block:
        x_c, m_c, prev_eng_conv = model.ext_engram(
            x_c, m_c, e23_all[:, s0:s1], e2_all[:, s0:s1], prev_eng_conv, doc_c, prev_eng_doc, dtype
        )
      for g in range(n_g):
        if cfg.kv_write_after_exec_blocks[g] == e_idx:
          x_taps[g], m_taps[g] = x_c, m_c

    for g in range(n_g):
      nk_g, nv_g, ngck, ngcv = model.glob_kv_writers[g](
          x_taps[g], m_taps[g], pos_c, doc_c, prev_gck[g], prev_gcv[g], prev_conv_doc, dtype
      )
      k_glob_chunks[g].append(nk_g)
      v_glob_chunks[g].append(nv_g)
      prev_gck[g], prev_gcv[g] = ngck, ngcv

    x_chunks_out.append(x_c)
    m_chunks_out.append(m_c)
    prev_loc_doc = doc_c
    prev_loc_pos = pos_c

  # --- 4-Layer Pure YOCO Global Cross-Attention Coda (Instrumented) ---
  x_full = torch.cat(x_chunks_out, dim=1)
  m_full = torch.cat(m_chunks_out, dim=1)
  k_glob_full = [torch.cat(k_glob_chunks[g], dim=2) for g in range(n_g)]
  v_glob_full = [torch.cat(v_glob_chunks[g], dim=2) for g in range(n_g)]

  base_write_idx = 2 + 4 * n_eb
  hkv_g, g_glob = cfg.n_global_kv_heads, cfg.global_kv_groups
  for i, cl in enumerate(model.coda_layers):
    g_i = cfg.coda_kv_group_of_layer[i]
    wi = base_write_idx + 2 * i
    lname = f"C{i}(g{g_i})"
    k_glob, v_glob = k_glob_full[g_i], v_glob_full[g_i]

    x_n = cl.attn_norm(x_full.to(dtype))
    all_ports = cl.coda_ports(x_n)
    n_read = 2 * hq
    reads = normalized_mread(m_full, all_ports[:, :, :n_read, :], dtype, eps)
    q_m, o_bypass = reads[:, :, :hq, :], reads[:, :, hq:, :]
    g_q = (2.0 * torch.sigmoid(cl.q_m_scale_logit)).to(dtype).view(1, 1, hq, dh)
    q = g_q * q_m + cl.w_q_ctrl(x_n).view(bsz, seq_len, hq, dh)
    q = cl.q_norm(q)
    if cfg.coda_rope:
      q = apply_partial_rope(q, doc_pos, cfg.rope_fraction, cfg.rope_theta)

    q_g = q.transpose(1, 2).view(bsz, hkv_g, g_glob, seq_len, dh)
    k_pos = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0)
    scale = dh ** -0.5
    sink_v = _get_sink(cl.attn_sink).float().view(1, hq, 1)
    q_blk = min(256, seq_len)
    out_parts = []
    for s0 in range(0, seq_len, q_blk):
      s1 = min(s0 + q_blk, seq_len)
      q_pos_b = torch.arange(s0, s1, device=device, dtype=torch.int32).unsqueeze(1)
      k_end = max(s1, 1)
      causal = k_pos[:, :k_end] < q_pos_b
      same = doc_ids[:, s0:s1].unsqueeze(-1) == doc_ids[:, :k_end].unsqueeze(1)
      mask_b = causal.unsqueeze(0) & same
      has_any = mask_b.any(dim=-1).unsqueeze(1)  # [B, 1, Q]
      doc0_b = mask_b & (doc_pos[:, :k_end].unsqueeze(1) == 0)

      o_b, lse_b, bos_b = _sdpa_with_lse_and_doc0(
          q_g[:, :, :, s0:s1, :], k_glob[:, :, :k_end, :], v_glob[:, :, :k_end, :],
          mask_b.view(bsz, 1, 1, s1 - s0, k_end),
          doc0_b.view(bsz, 1, 1, s1 - s0, k_end) if tracker is not None else None,
          scale,
      )
      o_b = o_b.view(bsz, hq, s1 - s0, dh)
      lse_b = lse_b.view(bsz, hq, s1 - s0)
      bos_b = bos_b.view(bsz, hq, s1 - s0)
      sink_s = torch.sigmoid(lse_b - sink_v)
      if tracker is not None:
        sink_w = torch.sigmoid(sink_v - lse_b)
        tracker.record_attn(lname, lse_b, sink_w, bos_b, bos_b * sink_s, doc_pos[:, s0:s1], has_any)
      o_b = torch.where(has_any.unsqueeze(-1), o_b * sink_s.unsqueeze(-1), torch.zeros_like(o_b))
      out_parts.append(o_b)

    out_h = torch.cat(out_parts, dim=2)
    out_h = apply_attn_xsa(out_h, v_glob, cfg.attn_xsa_mode, eps)
    g_sig = torch.sigmoid(cl.w_gate(x_n).float())
    if tracker is not None:
      tracker.record_gate(lname, g_sig)
    o_heads = (out_h.transpose(1, 2).float() * g_sig.unsqueeze(-1) + o_bypass.float()).to(dtype)

    dx_a = cl.w_o(o_heads.reshape(bsz, seq_len, hq * dh))
    x_full = depth_scaled_x_update(x_full, dx_a, cl.post_attn_x, wi, eps)
    if cl.write_m:
      m_full = depth_scaled_m_update(m_full, all_ports[:, :, n_read:, :], o_heads, cl.post_attn_m, wi, eps)

    dx_f, mv_f = cl.coda_ffn(x_full, dtype)
    x_full = depth_scaled_x_update(x_full, dx_f, cl.post_ffn_x, wi + 1, eps)
    if cl.write_m and mv_f is not None:
      wk_f = cl.coda_ffn_ports(x_full.to(dtype))
      m_full = depth_scaled_m_update(m_full, wk_f, mv_f, cl.post_ffn_m, wi + 1, eps)

  hidden = model.final_norm(x_full.to(dtype))
  lm_w = (model.tok_emb.weight if cfg.tie_embeddings else model.lm_head.weight).to(dtype)
  logits = F.linear(hidden, lm_w).float()
  return logits, doc_ids, doc_pos


def load_arm_model(arm: str) -> LoomYAMv3CUDAModel:
  cfg_p, w_p = CKPT_PATHS[arm]
  raw_cfg = json.loads(cfg_p.read_text())
  valid_fields = set(LoomYAMv3CUDAConfig.__dataclass_fields__.keys())
  kw = {k: v for k, v in raw_cfg.items() if k in valid_fields}
  for tk in ("trunk_block_schedule", "trunk_kv_group_of_block", "kv_write_after_exec_blocks", "coda_kv_group_of_layer"):
    if tk in kw and isinstance(kw[tk], list):
      kw[tk] = tuple(kw[tk])
  cfg = LoomYAMv3CUDAConfig(**kw)
  model = LoomYAMv3CUDAModel(cfg)
  sd = load_file(str(w_p), device="cpu")
  missing, unexpected = model.load_state_dict(sd, strict=True)
  assert not missing and not unexpected, f"State dict mismatch: {missing=} {unexpected=}"
  model.eval().to(device=DEVICE, dtype=COMPUTE_DTYPE)
  # Keep attn_sink & LayerNorm/Sandwich scales in FP32 matching training precision
  for name, p in model.named_parameters():
    if "attn_sink" in name:
      p.data = p.data.float()
  return model
'''


CELL_05_RUN_PROBE = r'''
# =============================================================================
# CELL 5: Run Full Attention-Sink Probe, Zero-Shot Ablation & Passkey Check
# =============================================================================
import time

REPORT_LINES = []


def log(line: str = ""):
  print(line, flush=True)
  REPORT_LINES.append(line)


@torch.no_grad()
def eval_arm_mode(model: LoomYAMv3CUDAModel, sink_mode: str, collect_telemetry: bool = False):
  tracker = SinkTelemetryTracker() if collect_telemetry else None
  eos_id = model.cfg.eos_token_id
  x_all, y_all = EVAL_DATA["x"], EVAL_DATA["y"]
  n_win = x_all.shape[0]

  band_defs = [
      ("all", 0, SEQ_LEN),
      ("t<16", 0, 16),
      ("16-256", 16, 256),
      ("256-1K", 256, 1024),
      ("1K-2K", 1024, 2048),
  ]
  sums = {k: 0.0 for k, _, _ in band_defs}
  cnts = {k: 0 for k, _, _ in band_defs}

  for i0 in range(0, n_win, BATCH_SIZE):
    i1 = min(i0 + BATCH_SIZE, n_win)
    xb = torch.from_numpy(x_all[i0:i1]).to(device=DEVICE, dtype=torch.long)
    yb = torch.from_numpy(y_all[i0:i1]).to(device=DEVICE, dtype=torch.long)
    if EVAL_DATA["has_donor"] and DONOR_TABLES is not None:
      donor_e, eng23 = DONOR_TABLES.gather_batch(
          EVAL_DATA["u0"][i0:i1], EVAL_DATA["u1"][i0:i1], EVAL_DATA["u2"][i0:i1], DEVICE, COMPUTE_DTYPE
      )
    else:
      donor_e = eng23 = None

    logits, _, doc_pos = forward_v3_probe(
        model, xb, eng23, donor_e, COMPUTE_DTYPE, sink_mode=sink_mode, tracker=tracker
    )
    tok_loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), yb.view(-1), reduction="none").view_as(yb)
    valid = (xb != eos_id) if eos_id is not None else torch.ones_like(xb, dtype=torch.bool)
    for bname, lo, hi in band_defs:
      m = valid & (doc_pos >= lo) & (doc_pos < hi)
      c = int(m.sum().item())
      if c > 0:
        sums[bname] += float(tok_loss[m].sum().item())
        cnts[bname] += c

  losses = {k: (sums[k] / cnts[k] if cnts[k] > 0 else float("nan")) for k in sums}
  return losses, tracker


@torch.no_grad()
def eval_passkey_sink(model: LoomYAMv3CUDAModel, sink_mode: str, n_probes: int):
  if n_probes <= 0:
    return None
  rng = np.random.default_rng(SEED + 123)
  use_donor = (DONOR_TABLES is not None) and (OVER_TOK is not None)
  filler = (
      "The meadow stretches across the valley under a pale sky while distant clouds drift slowly "
      "over the quiet ridge. "
  )
  n_correct = 0
  nlls = []

  for p_i in range(n_probes):
    code = f"{int(rng.integers(10000, 99999))}"
    needle = f"The secret passkey is {code}. Remember this passkey. "
    query = "What is the secret passkey? The secret passkey is "
    # Build exact single-document text with needle in chunk 0 and query+code at the tail of SEQ_LEN
    n_pre = 1 + (p_i % 3)
    pre_txt = filler * n_pre + needle
    tail_txt = query + code

    if use_donor:
      enc_pre = OVER_TOK.encode(pre_txt, add_eos=False)
      enc_q = OVER_TOK.encode(query, add_eos=False)
      enc_c = OVER_TOK.encode(code, add_eos=False)
      enc_f = OVER_TOK.encode(filler * 160, add_eos=False)
      need_mid = SEQ_LEN - len(enc_pre.small_ids) - len(enc_q.small_ids) - len(enc_c.small_ids)
      full_txt = pre_txt + (filler * (max(1, need_mid // 15) + 4))
      enc_body = OVER_TOK.encode(full_txt, add_eos=False)
      body_len = SEQ_LEN - len(enc_q.small_ids) - len(enc_c.small_ids)
      s_ids = np.concatenate([enc_body.small_ids[:body_len], enc_q.small_ids, enc_c.small_ids])[:SEQ_LEN]
      u0 = np.concatenate([enc_body.donor_u0[:body_len], enc_q.donor_u0, enc_c.donor_u0])[:SEQ_LEN]
      u1 = np.concatenate([enc_body.donor_u1[:body_len], enc_q.donor_u1, enc_c.donor_u1])[:SEQ_LEN]
      u2 = np.concatenate([enc_body.donor_u2[:body_len], enc_q.donor_u2, enc_c.donor_u2])[:SEQ_LEN]
      start_ans = body_len + len(enc_q.small_ids)
      ans_len = len(enc_c.small_ids)
      donor_e, eng23 = DONOR_TABLES.gather_batch(u0[None, :], u1[None, :], u2[None, :], DEVICE, COMPUTE_DTYPE)
      xb = torch.from_numpy(s_ids.astype(np.int64))[None, :].to(DEVICE)
    else:
      filler_ids = encode_text(filler)
      needle_ids = encode_text(needle)
      query_ids = encode_text(query)
      code_ids = encode_text(code)
      prefix = filler_ids[: (20 + (p_i * 7) % 60)] + needle_ids
      need_fill = SEQ_LEN - len(prefix) - len(query_ids) - len(code_ids)
      mid = (filler_ids * (need_fill // len(filler_ids) + 2))[:need_fill]
      seq = (prefix + mid + query_ids + code_ids)[:SEQ_LEN]
      start_ans = len(prefix) + len(mid) + len(query_ids)
      ans_len = len(code_ids)
      donor_e = eng23 = None
      xb = torch.tensor([seq], dtype=torch.long, device=DEVICE)

    logits, _, _ = forward_v3_probe(model, xb, eng23, donor_e, COMPUTE_DTYPE, sink_mode=sink_mode, tracker=None)
    pred_logits = logits[0, start_ans - 1 : start_ans - 1 + ans_len]
    target_ids = xb[0, start_ans : start_ans + ans_len]
    nll = float(F.cross_entropy(pred_logits, target_ids).item())
    pred_ids = pred_logits.argmax(dim=-1)
    nlls.append(nll)
    if torch.equal(pred_ids, target_ids):
      n_correct += 1

  return {"acc": n_correct / n_probes, "nll": float(np.mean(nlls)), "n": n_probes, "has_donor": use_donor}


ALL_RESULTS = {
    "device": f"{DEVICE} ({GPU_NAME}, cc={CC[0]}.{CC[1]})",
    "compute_dtype": str(COMPUTE_DTYPE),
    "has_donor": bool(EVAL_DATA["has_donor"]),
    "n_eval_windows": int(EVAL_DATA["x"].shape[0]),
    "seq_len": int(SEQ_LEN),
    "arms": {},
}

log("=" * 92)
log(f"LOOM-YAM v3 ATTENTION-SINK DIAGNOSTIC PROBE | device={ALL_RESULTS['device']} | donor={EVAL_DATA['has_donor']}")
log("=" * 92)

for arm in ARMS:
  t0 = time.perf_counter()
  log(f"\n>>> ARM: {arm} <<<")
  model = load_arm_model(arm)

  # 1) Learned attn_sink parameter summary
  sink_params = {}
  for idx, core in enumerate(model.trunk_cores):
    v = core.attn_sink.detach().cpu().float().numpy()
    sink_params[f"B{idx}"] = {"mean": float(v.mean()), "max": float(v.max()), "min": float(v.min()), "vals": [round(float(x), 3) for x in v]}
  for idx, cl in enumerate(model.coda_layers):
    v = cl.attn_sink.detach().cpu().float().numpy()
    sink_params[f"C{idx}"] = {"mean": float(v.mean()), "max": float(v.max()), "min": float(v.min()), "vals": [round(float(x), 3) for x in v]}

  # 2) Run sink ablation modes (collect detailed attention telemetry on 'learned')
  mode_losses = {}
  tracker = None
  for mode in SINK_MODES:
    losses, tr = eval_arm_mode(model, sink_mode=mode, collect_telemetry=(mode == "learned"))
    mode_losses[mode] = losses
    if tr is not None:
      tracker = tr

  # 3) Passkey ablation (learned vs sink_off)
  pk_res = {}
  if N_PASSKEY > 0:
    for mode in ("learned", "sink_off"):
      if mode in SINK_MODES:
        pk_res[mode] = eval_passkey_sink(model, mode, N_PASSKEY)

  # Print Table 1: Per-layer LSE, sink_weight, BOS (doc_pos==0) attention mass, and Loom w_gate
  layers = [f"E{e}(B{model.cfg.trunk_block_schedule[e]})" for e in range(model.cfg.n_exec_trunk_blocks)] + [
      f"C{i}(g{model.cfg.coda_kv_group_of_layer[i]})" for i in range(model.cfg.n_coda_layers)
  ]
  log("\n[1] Per-Layer Telemetry (learned mode): LSE, Sink Mass, Implicit Doc-Start (BOS) Mass & Loom w_gate")
  log(
      f"  {'Layer':10s} | {'LSE<16':>6s} {'LSE1K+':>6s} | {'Sink<16':>7s} {'Sink1K+':>7s} | "
      f"{'BOS_16-256':>10s} {'BOS_1K+':>8s} {'MaxHdBOS1K+':>11s} | {'w_gate':>6s}"
  )
  log("  " + "-" * 86)
  layer_table = {}
  max_bos_overall = 0.0
  max_sink_long_overall = 0.0
  for lname in layers:
    lse_s = tracker.mean(lname, "lse:t<16")
    lse_l = tracker.mean(lname, "lse:1K-2K")
    sw_s = tracker.mean(lname, "sink_w:t<16")
    sw_l = tracker.mean(lname, "sink_w:1K-2K")
    bos_m = tracker.mean(lname, "raw_bos:16-256")
    bos_l = tracker.mean(lname, "raw_bos:1K-2K")
    bos_mh = tracker.max_head_bos_long(lname)
    wg = tracker.mean(lname, "w_gate")
    if not math.isnan(bos_mh):
      max_bos_overall = max(max_bos_overall, bos_mh)
    if not math.isnan(sw_l):
      max_sink_long_overall = max(max_sink_long_overall, sw_l)
    layer_table[lname] = {
        "lse_lt16": lse_s, "lse_1k_2k": lse_l,
        "sink_w_lt16": sw_s, "sink_w_1k_2k": sw_l,
        "bos_16_256": bos_m, "bos_1k_2k": bos_l, "max_head_bos_long": bos_mh,
        "w_gate": wg,
    }
    log(
        f"  {lname:10s} | {lse_s:6.2f} {lse_l:6.2f} | {100*sw_s:6.2f}% {100*sw_l:6.2f}% | "
        f"{100*bos_m:9.2f}% {100*bos_l:7.2f}% {100*bos_mh:10.2f}% | {wg:6.3f}"
    )

  # Print Table 2: Zero-shot loss ablation
  log("\n[2] Zero-Shot Sink Ablation Loss (nats; delta in millinats vs 'learned')")
  log(f"  {'Mode':15s} | {'all':>8s} {'t<16':>8s} {'16-256':>8s} {'256-1K':>8s} {'1K-2K':>8s} | {'d_all(mn)':>9s} {'d_t<16(mn)':>10s} {'d_1K+(mn)':>9s}")
  log("  " + "-" * 96)
  base = mode_losses["learned"]
  for mode in SINK_MODES:
    L = mode_losses[mode]
    da = 1000.0 * (L["all"] - base["all"])
    ds = 1000.0 * (L["t<16"] - base["t<16"])
    dl = 1000.0 * (L["1K-2K"] - base["1K-2K"])
    log(
        f"  {mode:15s} | {L['all']:8.4f} {L['t<16']:8.4f} {L['16-256']:8.4f} {L['256-1K']:8.4f} {L['1K-2K']:8.4f} | "
        f"{da:+9.2f} {ds:+10.2f} {dl:+9.2f}"
    )

  if pk_res:
    log("\n[3] T=2048 5-Digit Passkey Probe (zero-donor consistency check)")
    for mode, r in pk_res.items():
      log(f"  {mode:15s}: acc={100*r['acc']:5.1f}% ({int(round(r['acc']*r['n']))}/{r['n']}) | nll={r['nll']:.4f}")

  # Automated Diagnosis
  d_off_all = abs(mode_losses["sink_off"]["all"] - base["all"]) if "sink_off" in mode_losses else 0.0
  d_off_lt16 = mode_losses["sink_off"]["t<16"] - base["t<16"] if "sink_off" in mode_losses else 0.0
  if max_bos_overall >= 0.25 and max_sink_long_overall < 0.03:
    verdict = (
        f"LR-STARVED SINK: peak head dumps {100*max_bos_overall:.1f}% attention onto doc_pos==0 at t>=256, "
        f"while learned attn_sink only absorbs {100*max_sink_long_overall:.2f}% (raise sink LR 10-20x or init +3..+5)."
    )
  elif max_bos_overall < 0.15 and d_off_all < 0.002:
    verdict = (
        f"SINK NOT NEEDED: peak doc_pos==0 BOS mass is only {100*max_bos_overall:.1f}% (Loom w_gate+o_bypass already "
        f"handles no-op!) and turning sink OFF changes overall loss by only {1000*d_off_all:.2f} mnats (t<16: {1000*d_off_lt16:+.2f} mnats)."
    )
  else:
    verdict = (
        f"MIXED / ACTIVE SINK: peak doc0 BOS mass={100*max_bos_overall:.1f}%, long sink_w={100*max_sink_long_overall:.2f}%, "
        f"sink_off d_all={1000*d_off_all:.2f} mnats, d_t<16={1000*d_off_lt16:+.2f} mnats."
    )
  log(f"\n[VERDICT {arm}] {verdict} (elapsed {time.perf_counter()-t0:.1f}s)")

  ALL_RESULTS["arms"][arm] = {
      "sink_params": sink_params,
      "layer_telemetry": layer_table,
      "mode_losses": mode_losses,
      "passkey": pk_res,
      "verdict": verdict,
  }
  del model
  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

report_path = WORK_DIR / "v3_sink_probe_report.txt"
json_path = WORK_DIR / "v3_sink_probe_results.json"
report_path.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
json_path.write_text(json.dumps(ALL_RESULTS, indent=2) + "\n", encoding="utf-8")
print(f"\nSaved report -> {report_path}\nSaved JSON   -> {json_path}", flush=True)
'''


def build_v3_sink_probe_notebook() -> dict:
  cells = [
      _md_cell(CELL_00_TITLE),
      _code_cell(CELL_01_CONFIG),
      _code_cell(CELL_02_SETUP),
      _code_cell(CELL_03_DATA_AND_DONOR),
      _code_cell(CELL_04_INSTRUMENTED_PROBE),
      _code_cell(CELL_05_RUN_PROBE),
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
              "version": "3.12.0",
          },
      },
      "nbformat": 4,
      "nbformat_minor": 5,
  }


def main() -> None:
  nb = build_v3_sink_probe_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v3 Attention-Sink Probe notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
