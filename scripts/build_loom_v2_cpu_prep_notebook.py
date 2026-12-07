"""Build the self-contained Kaggle CPU Prep & Prefetch Artifact Builder for Loom-YAM v2.

Runs on a FREE Kaggle CPU session (0 TPU / 0 GPU quota used!) to prepare and package
all frozen Qwen4-35B-A3B donor artifacts for the TPU v5e-8 Loom-YAM v2 Training Notebook:
  1. Pruned lossless V_out = 16,384 BPE output subset (`qwen4_subset_16k.json`) + full
     donor tokenizer (`donor_tokenizer.json`) for two-pass Over-Tokenization.
  2. Grouped 4-bit NF4 (g=32) + 1-byte UE5M3 scales Layer-2 Qwen4 PLE/Engram table
     (~10.13 GiB total: `engram_int4.bin` uint8[N, 64] + `engram_scales.npy` uint8[N, 4]),
     streamed one safetensors shard at a time so disk stays well under Kaggle's 20 GiB cap.
  3. FP16 donor `embed_tokens` (~0.95 GiB: `donor_embed_fp16.npy` float16[248320, 2048])
     + optional SVD-512 warm-start for the pruned 16k `lm_head` (`lm_head_init_16k.npy`).
  4. Optional parallel two-pass pre-tokenization of a web/code/math corpus into flat
     memmapped `.bin` files (`small_ids` uint16 + `donor_u0/u1/u2` int32) for zero-overhead
     TPU feeding.
  5. Unified `qwen4_donor_manifest.json` auto-discovered by Notebook 2 under `/kaggle/input/`.

Usage:
  python scripts/build_loom_v2_cpu_prep_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v2_cpu_prep_kaggle.ipynb"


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
# CELL 1: LOOM-YAM v2 CPU PREP & PREFETCH ARTIFACT BUILDER (Edit ONLY here!)
# =============================================================================
# Run this notebook on a FREE Kaggle CPU machine (0 TPU/GPU quota used!).
# Save the output directory as a Kaggle Dataset (e.g. `qwen4-donor-16k`), then
# attach it to `yam_loom_v2_train_kaggle_tpu_v5e8.ipynb` — the TPU training
# notebook will auto-discover `qwen4_donor_manifest.json` under `/kaggle/input/`.

# --- 1. Donor Model & Pruned Output Vocabulary ---
DONOR_REPO = "Qwen/Qwen4-35B-A3B-FP8"  # Also supports BF16 "Qwen/Qwen4-35B-A3B"
HF_TOKEN = None                         # Optional; auto-reads env HF_TOKEN if None

TARGET_VOCAB_SIZE = 16_384              # Pruned lossless BPE output vocab for lm_head
ASCII_ONLY = True                       # Focus 16k merges on English/code/math (still 100% lossless via 256 byte fallback)
PRUNE_SAMPLE_DOCS = 2_000               # Sample docs for empirical frequency pruning (0 = use donor BPE merge order)

# --- 2. Artifact Toggles (Watch Kaggle's 20 GiB /kaggle/working cap!) ---
# Typical sizes for Qwen4-35B-A3B:
#   - EXTRACT_QWEN4_ENGRAM_INT4 = True  -> ~10.13 GiB (160M x 128 grouped g=32 NF4 + 1-byte UE5M3 scales!)
#                                          (supports "nf4_g32" [recommended], "fp4_g32", "mxfp4_g32", "int4_row")
#   - EXTRACT_QWEN4_EMBED       = True  -> ~0.95 GiB  (248,320 x 2,048 FP16 embed_tokens)
#   - COMPUTE_SVD_LM_HEAD_DIM   = 512   -> ~0.03 GiB  (16,384 x 512 SVD warm-start for small_150m lm_head; 0 = skip)
#   - PRETOKENIZE_CORPUS        = False -> ~14 bytes/tok (e.g. 400M tok = ~5.22 GiB alongside above = ~16.36 GiB,
#                                          OR run a second CPU job with EXTRACT_*=False to pack 1.3B tok = ~17 GiB!)
EXTRACT_QWEN4_ENGRAM_INT4 = True
ENGRAM_QUANT_FORMAT = "nf4_g32"         # "nf4_g32" (best accuracy, 10.13 GiB) | "fp4_g32" | "mxfp4_g32" | "int4_row"
ENGRAM_GROUP_SIZE = 32                  # Group size for grouped 4-bit formats (32 -> 4 scales/row on D=128)
EXTRACT_QWEN4_EMBED = True
COMPUTE_SVD_LM_HEAD_DIM = 512           # Matches Loom-YAM v2 small_150m d_model=512 (set 0 to disable)
PLE_LAYER_HINT = "layers.1.ple"         # Qwen4 Layer-2 (0-based layer 1) PLE/Engram table

# --- 3. Optional Parallel Over-Tokenized Corpus Pre-Packing (.bin) ---
PRETOKENIZE_CORPUS = False
PRETOKENIZE_TARGET_TOKENS = 400_000_000 # 400M train tokens (~5.2 GiB) fits alongside Qwen4 artifacts (~16.4 GiB total)
PRETOKENIZE_VAL_TOKENS = 2_000_000      # 2M held-out val tokens (~28 MB)
PRETOKENIZE_WORKERS = 4
PRETOKENIZE_BATCH_DOCS = 256
CORPUS_MIX = [
    {"name": "climbmix", "weight": 0.60, "repo": "karpathy/climbmix-400b-shuffle", "config": None, "split": "train", "text_field": "text"},
    {"name": "code",     "weight": 0.20, "repo": "codeparrot/codeparrot-clean",     "config": None, "split": "train", "text_field": "content"},
    {"name": "finemath", "weight": 0.20, "repo": "HuggingFaceTB/finemath",        "config": "finemath-3plus", "split": "train", "text_field": "text"},
]

# --- 4. Paths & Smoke-Test Mode ---
OUT_DIR = "/kaggle/working/qwen4_donor_16k"
TEMP_SHARD_DIR = "/tmp/qwen4_shard_cache"  # Stores 1 shard at a time and deletes immediately after extraction
SEED = 42
AUTO_INSTALL_DEPS = True

# Set QUICK_TINY_TEST = True for a <5s offline end-to-end smoke check (no HF download or extra packages needed)
QUICK_TINY_TEST = False

if QUICK_TINY_TEST:
  TARGET_VOCAB_SIZE = 320
  ASCII_ONLY = True
  PRUNE_SAMPLE_DOCS = 0
  EXTRACT_QWEN4_ENGRAM_INT4 = True
  EXTRACT_QWEN4_EMBED = True
  COMPUTE_SVD_LM_HEAD_DIM = 64
  PRETOKENIZE_CORPUS = True
  PRETOKENIZE_TARGET_TOKENS = 8_192
  PRETOKENIZE_VAL_TOKENS = 1_024
  PRETOKENIZE_WORKERS = 2
  PRETOKENIZE_BATCH_DOCS = 16
'''


CELL_02_ENV = '''\
# =============================================================================
# CELL 2: Environment, Optional Dependency Auto-Install & Disk Budget Check
# =============================================================================
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

if HF_TOKEN is None:
  HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

if AUTO_INSTALL_DEPS and not QUICK_TINY_TEST:
  _need = ["huggingface_hub", "safetensors", "regex"]
  if PRETOKENIZE_CORPUS or PRUNE_SAMPLE_DOCS > 0:
    _need.append("datasets")
  _missing = []
  for _mod in _need:
    try:
      __import__(_mod)
    except ImportError:
      _missing.append(_mod)
  if _missing:
    print("Installing missing CPU prep packages:", _missing, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

OUT_PATH = Path(OUT_DIR).expanduser().resolve()
OUT_PATH.mkdir(parents=True, exist_ok=True)
TMP_PATH = Path(TEMP_SHARD_DIR).expanduser().resolve()
TMP_PATH.mkdir(parents=True, exist_ok=True)

# Estimate projected disk footprint so users know upfront whether it fits Kaggle's 20 GiB cap
_est_gib = 0.02  # tokenizer JSONs + manifest
if not QUICK_TINY_TEST:
  if EXTRACT_QWEN4_ENGRAM_INT4:
    _ple_data_bytes = 160_003_584 * 64
    _ple_scale_bytes = (
        160_003_584 * 2
        if ENGRAM_QUANT_FORMAT == "int4_row"
        else 160_003_584 * (128 // max(1, min(ENGRAM_GROUP_SIZE, 128)))
    )
    _est_gib += (_ple_data_bytes + _ple_scale_bytes) / (1024**3)
  if EXTRACT_QWEN4_EMBED:
    _est_gib += (248_320 * 2048 * 2) / (1024**3)  # ~0.95 GiB
  if COMPUTE_SVD_LM_HEAD_DIM > 0:
    _est_gib += (TARGET_VOCAB_SIZE * COMPUTE_SVD_LM_HEAD_DIM * 4) / (1024**3)
  if PRETOKENIZE_CORPUS:
    _bytes_per_tok = 2 + 12  # uint16 small_ids + 3 x int32 donor_u0/u1/u2
    _est_gib += ((PRETOKENIZE_TARGET_TOKENS + PRETOKENIZE_VAL_TOKENS) * _bytes_per_tok) / (1024**3)

print(f"Output directory  : {OUT_PATH}")
print(f"Temp shard cache  : {TMP_PATH}")
print(f"Engram format     : {ENGRAM_QUANT_FORMAT} (group_size={ENGRAM_GROUP_SIZE})")
print(f"Quick tiny test   : {QUICK_TINY_TEST}")
print(f"Projected artifact size: {_est_gib:.2f} GiB (Kaggle /kaggle/working cap ~ 20.0 GiB)")
if _est_gib > 19.0:
  print(
      "[WARNING] Projected size exceeds 19 GiB! Consider splitting Qwen4 weight extraction "
      "and corpus pre-tokenization into two separate CPU prep runs / Kaggle Datasets.",
      flush=True,
  )
'''


CELL_04_DONOR_PREP = '''\
# =============================================================================
# CELL 4: Donor Tokenizer Download & Lossless Pruned V_out Subset Builder
# =============================================================================
def _build_synthetic_tiny_donor(out_dir: Path, seed: int = 42) -> tuple[Path, dict[str, Any]]:
  """Build an offline synthetic Qwen4-like donor (tokenizer + weights + PLE table) for smoke testing."""
  rng = np.random.default_rng(seed)
  vocab: dict[str, int] = {_B2U_LUT[b]: b for b in range(256)}
  merges: list[tuple[str, str]] = []

  def _add_word_merges(word: str) -> None:
    syms = list(bytes_to_bpe_str(word.encode("utf-8")))
    while len(syms) > 1:
      pair = (syms[0], syms[1])
      merged = pair[0] + pair[1]
      if merged not in vocab:
        vocab[merged] = len(vocab)
        merges.append(pair)
      syms = [merged] + syms[2:]

  seed_words = [
      " the", " and", " for", " with", " that", " this", " from", " into",
      " model", " token", " layer", " memory", " matrix", " attention", " engram",
      " def", " return", " import", " class", " self", " range", " float", " int",
      " loom", " block", " chunk", " loop", " neural", " training", " gradient",
      " python", " numpy", " tensor", " weight", " linear", " vector", " prefix",
      " stream", " buffer", " kernel", " shard", " vocab", " scale", " compute",
  ]
  for w in seed_words:
    _add_word_merges(w)
    if len(vocab) >= 510:
      break

  # Pad up to 511 symbols + 1 EOS token (id = 511)
  while len(vocab) < 511:
    idx = len(vocab)
    a = _B2U_LUT[ord("a") + (idx % 26)]
    b = _B2U_LUT[ord("0") + ((idx // 26) % 10)]
    m = a + b
    if m not in vocab:
      vocab[m] = idx
      merges.append((a, b))
    else:
      # Fallback unique merge from existing single bytes
      a2 = _B2U_LUT[65 + (idx % 26)]
      b2 = _B2U_LUT[97 + ((idx // 26) % 26)]
      m2 = a2 + b2
      if m2 not in vocab:
        vocab[m2] = idx
        merges.append((a2, b2))
      else:
        break

  eos_id = max(vocab.values()) + 1
  vocab["<|endoftext|>"] = eos_id
  donor_vocab_size = eos_id + 1

  hf_tok_json = {
      "version": "1.0",
      "added_tokens": [
          {"id": eos_id, "content": "<|endoftext|>", "special": True},
      ],
      "pre_tokenizer": {
          "type": "Sequence",
          "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": QWEN_PRETOKEN_PATTERN_STDLIB}},
              {"type": "ByteLevel", "add_prefix_space": False},
          ],
      },
      "model": {
          "type": "BPE",
          "vocab": vocab,
          "merges": [f"{a} {b}" for a, b in merges],
      },
  }
  tok_path = out_dir / "donor_tokenizer.json"
  tok_path.write_text(json.dumps(hf_tok_json), encoding="utf-8")

  # Tiny synthetic donor weights matching tiny Loom-YAM v2 dimensions
  donor_embed_dim = 32
  ple_head_dim = 16
  n_heads = 16
  heads_per_ngram = 8
  head_vocabs, head_offsets, total_ple_rows = qwen4_build_head_vocabs_and_offsets(
      base=256, n_heads=n_heads, divisible_by=16
  )
  multipliers = qwen4_build_multipliers(
      vocab_size=donor_vocab_size, ngram_size=3, ple_layer_index=0, seed=1234
  )
  synth_weights = {
      "embed_tokens": rng.normal(0.0, 0.05, size=(donor_vocab_size, donor_embed_dim)).astype(np.float32),
      "lm_head": rng.normal(0.0, 0.05, size=(donor_vocab_size, donor_embed_dim)).astype(np.float32),
      "ple_table": rng.normal(0.0, 0.25, size=(total_ple_rows, ple_head_dim)).astype(np.float32),
      "multipliers": multipliers,
      "head_vocabs": head_vocabs,
      "head_offsets": head_offsets,
      "heads_per_ngram": heads_per_ngram,
      "ple_head_dim": ple_head_dim,
  }
  return tok_path, synth_weights


def _iter_corpus_texts(
    corpus_mix: Sequence[dict[str, Any]],
    seed: int = 42,
    quick_tiny: bool = False,
) -> Iterator[str]:
  """Yield UTF-8 training documents from synthetic generator (tiny) or weighted HF streams."""
  if quick_tiny:
    templates = [
        "def loom_step(x, m): return x + m.mean() # attention memory loop",
        "The recurrent transformer caches compact global keys across every chunk.",
        "for layer in range(12): memory = update_matrix(memory, token, weight)",
        "Two-pass over-tokenization aligns a small output vocab with donor engrams.",
        "class MatrixStream: def __init__(self, d_k=32): self.scale = 1.0 / d_k",
        "Gradient checkpoints keep TPU memory usage flat while looping trunk blocks.",
    ]
    idx = 0
    while True:
      a = templates[idx % len(templates)]
      b = templates[(idx * 3 + 1) % len(templates)]
      c = templates[(idx * 7 + 2) % len(templates)]
      yield f"{a}\\n{b}\\n{c} (doc={idx})\\n"
      idx += 1

  from datasets import load_dataset

  rng = np.random.default_rng(seed)
  weights = np.array([float(s["weight"]) for s in corpus_mix], dtype=np.float64)
  weights /= weights.sum()
  iters = []
  fields = []
  for s in corpus_mix:
    ds = load_dataset(
        s["repo"],
        s.get("config"),
        split=s.get("split", "train"),
        streaming=True,
        token=HF_TOKEN,
    )
    iters.append(iter(ds))
    fields.append(s.get("text_field", "text"))

  while True:
    src_i = int(rng.choice(len(iters), p=weights))
    try:
      row = next(iters[src_i])
    except Exception:
      time.sleep(1.0)
      s = corpus_mix[src_i]
      ds = load_dataset(
          s["repo"],
          s.get("config"),
          split=s.get("split", "train"),
          streaming=True,
          token=HF_TOKEN,
      )
      iters[src_i] = iter(ds)
      row = next(iters[src_i])
    text = row.get(fields[src_i], "")
    if isinstance(text, str) and text:
      yield text


def _download_donor_tokenizer_json(repo_id: str, out_json: Path, tmp_dir: Path, token: str | None) -> Path:
  """Download HF `tokenizer.json` (trying root, `tokenizer-compat/`, or `vocab.json`+`merges.txt`)."""
  from huggingface_hub import hf_hub_download

  last_err: Exception | None = None

  # 1. Try standard `tokenizer.json` and Qwen4's `tokenizer-compat/tokenizer.json`
  for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
    try:
      local_p = hf_hub_download(repo_id, rel, token=token, local_dir=str(tmp_dir))
      payload = json.loads(Path(local_p).read_text(encoding="utf-8"))
      # Ensure merges are present if a compat JSON omitted them alongside merges.txt
      model_obj = payload.get("model", {})
      if not model_obj.get("merges"):
        prefix = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
        try:
          mp = hf_hub_download(repo_id, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
          lines = [ln.strip() for ln in Path(mp).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
          model_obj["merges"] = lines
          payload["model"] = model_obj
        except Exception:
          pass
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"Downloaded donor tokenizer from {repo_id}/{rel}", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
      continue

  # 2. Fallback: assemble standard HF tokenizer.json from vocab.json + merges.txt
  for prefix in ("", "tokenizer-compat/"):
    try:
      vp = hf_hub_download(repo_id, prefix + "vocab.json", token=token, local_dir=str(tmp_dir))
      mp = hf_hub_download(repo_id, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
      vocab = json.loads(Path(vp).read_text(encoding="utf-8"))
      merges = [
          ln.strip()
          for ln in Path(mp).read_text(encoding="utf-8").splitlines()
          if ln.strip() and not ln.startswith("#")
      ]
      added_tokens = []
      try:
        tcp = hf_hub_download(repo_id, prefix + "tokenizer_config.json", token=token, local_dir=str(tmp_dir))
        tcfg = json.loads(Path(tcp).read_text(encoding="utf-8"))
        for tid_str, info in (tcfg.get("added_tokens_decoder") or {}).items():
          added_tokens.append({
              "id": int(tid_str),
              "content": str(info["content"]),
              "special": bool(info.get("special", True)),
          })
      except Exception:
        pass
      payload = {
          "version": "1.0",
          "added_tokens": added_tokens,
          "pre_tokenizer": {
              "type": "Sequence",
              "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": QWEN_PRETOKEN_PATTERN_UNICODE}},
                  {"type": "ByteLevel", "add_prefix_space": False},
              ],
          },
          "model": {"type": "BPE", "vocab": vocab, "merges": merges},
      }
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"Assembled donor_tokenizer.json from {repo_id}/{prefix}(vocab.json + merges.txt)", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
      continue

  raise FileNotFoundError(
      f"Could not find tokenizer.json, tokenizer-compat/tokenizer.json, or vocab.json+merges.txt in {repo_id} "
      f"(last error: {last_err!r})"
  )


t_tok0 = time.perf_counter()
_synth_donor_weights: dict[str, Any] | None = None
_donor_config: dict[str, Any] = {}
_weight_map: dict[str, str] = {}

if QUICK_TINY_TEST:
  donor_tok_path, _synth_donor_weights = _build_synthetic_tiny_donor(OUT_PATH, seed=SEED)
  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tok_path)
  sample_texts_for_prune = None
  print(f"[tiny] Synthesized donor BPE: vocab={donor_bpe.vocab_size}, eos={donor_bpe.eos_token_id}")
else:
  from huggingface_hub import hf_hub_download

  print(f"Downloading config.json, donor tokenizer, and shard index from {DONOR_REPO}...", flush=True)
  _cfg_file = hf_hub_download(DONOR_REPO, "config.json", token=HF_TOKEN, local_dir=str(TMP_PATH))
  _donor_config = json.loads(Path(_cfg_file).read_text(encoding="utf-8"))

  donor_tok_path = _download_donor_tokenizer_json(
      DONOR_REPO, OUT_PATH / "donor_tokenizer.json", TMP_PATH, token=HF_TOKEN
  )

  try:
    _idx_file = hf_hub_download(
        DONOR_REPO, "model.safetensors.index.json", token=HF_TOKEN, local_dir=str(TMP_PATH)
    )
    _weight_map = json.loads(Path(_idx_file).read_text(encoding="utf-8")).get("weight_map", {})
  except Exception as exc:
    print(f"Note: no model.safetensors.index.json found ({exc}); checking single model.safetensors", flush=True)
    _weight_map = {}

  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tok_path)
  print(
      f"Loaded donor BPE: vocab={donor_bpe.vocab_size:,d}, merges={len(donor_bpe.merges):,d}, "
      f"eos={donor_bpe.eos_token_id}, pad={donor_bpe.pad_token_id}",
      flush=True,
  )

  sample_texts_for_prune = None
  if PRUNE_SAMPLE_DOCS > 0:
    print(f"Sampling {PRUNE_SAMPLE_DOCS:,d} documents from CORPUS_MIX for frequency-guided 16k pruning...", flush=True)
    _doc_iter = _iter_corpus_texts(CORPUS_MIX, seed=SEED, quick_tiny=False)
    sample_texts_for_prune = [next(_doc_iter) for _ in range(PRUNE_SAMPLE_DOCS)]

small_bpe, small_to_donor = prune_bpe_vocab(
    donor_bpe=donor_bpe,
    target_vocab_size=TARGET_VOCAB_SIZE,
    sample_texts=sample_texts_for_prune,
    ascii_only=ASCII_ONLY,
)
over_tok = OverTokenizer(small_bpe=small_bpe, donor_bpe=donor_bpe, small_to_donor=small_to_donor)
subset_tok_path = over_tok.save_subset(OUT_PATH / "qwen4_subset_16k.json")

print(
    f"Built pruned OverTokenizer: V_out={over_tok.small_bpe.vocab_size:,d} -> V_donor={over_tok.donor_bpe.vocab_size:,d} "
    f"({time.perf_counter() - t_tok0:.1f}s) -> {subset_tok_path.name}",
    flush=True,
)
'''


CELL_05_EXTRACT_WEIGHTS = '''\
# =============================================================================
# CELL 5: Stream Qwen4 Shards -> INT4 Engram + FP16 Embeds + SVD lm_head Init
# =============================================================================
def _dequant_fp8_tensor(
    w_f32: np.ndarray,
    scale_inv: np.ndarray | None,
    block_size: tuple[int, int] | None = None,
) -> np.ndarray:
  """Apply scalar, per-row, or 2D blockwise FP8 scale (`weight_scale` / `weight_scale_inv`) to `w_f32`."""
  if scale_inv is None:
    return w_f32
  sc = np.asarray(scale_inv, dtype=np.float32)
  if sc.ndim == 0 or sc.size == 1:
    return w_f32 * float(sc.reshape(-1)[0])
  if sc.ndim == 1 and sc.shape[0] == w_f32.shape[0]:
    return w_f32 * sc[:, None]
  if sc.ndim == 2 and w_f32.ndim == 2:
    if block_size is not None and len(block_size) == 2 and block_size[0] > 0 and block_size[1] > 0:
      r_rep, c_rep = int(block_size[0]), int(block_size[1])
    else:
      r_rep = max(1, (w_f32.shape[0] + sc.shape[0] - 1) // sc.shape[0])
      c_rep = max(1, (w_f32.shape[1] + sc.shape[1] - 1) // sc.shape[1])
    sc_full = np.repeat(np.repeat(sc, r_rep, axis=0), c_rep, axis=1)[: w_f32.shape[0], : w_f32.shape[1]]
    return w_f32 * sc_full
  return w_f32 * sc


def _load_tensor_f32_from_handle(
    handle: Any,
    key: str,
    available_keys: set[str],
    use_torch: bool,
    global_fp8_scale: float | None = None,
    fp8_block_size: tuple[int, int] | None = None,
) -> np.ndarray:
  """Read a tensor from an open safetensors handle (BF16/FP8/FP16/FP32 -> float32 numpy)."""
  t = handle.get_tensor(key)
  is_fp8 = "float8" in str(getattr(t, "dtype", "")).lower()
  arr = t.float().cpu().numpy() if use_torch else np.asarray(t, dtype=np.float32)
  scaled = False
  for suffix in ("_scale_inv", ".weight_scale_inv", "_scale", ".weight_scale"):
    cand = (key + suffix) if suffix.startswith("_") else (key.rsplit(".", 1)[0] + suffix)
    if cand in available_keys and cand != key:
      sc_t = handle.get_tensor(cand)
      sc_arr = sc_t.float().cpu().numpy() if use_torch else np.asarray(sc_t, dtype=np.float32)
      arr = _dequant_fp8_tensor(arr, sc_arr, block_size=fp8_block_size)
      scaled = True
      break
  if not scaled and is_fp8 and global_fp8_scale is not None:
    arr = arr * float(global_fp8_scale)
  return arr


def _load_tensor_i64_from_handle(handle: Any, key: str, use_torch: bool) -> np.ndarray:
  t = handle.get_tensor(key)
  return t.long().cpu().numpy().astype(np.int64) if use_torch else np.asarray(t, dtype=np.int64)


def _compute_svd_lm_head_init(lm_head_f32: np.ndarray, small_to_donor_idx: np.ndarray, out_dim: int) -> np.ndarray:
  """Project sliced donor `lm_head[small_to_donor]` to `[V_out, out_dim]` via fast Gram eigendecomp."""
  w_sub = np.asarray(lm_head_f32[small_to_donor_idx], dtype=np.float32)  # [V_out, D_donor]
  d_donor = w_sub.shape[1]
  if out_dim <= d_donor:
    # Fast [D_donor, D_donor] symmetric eigendecomp (<0.5s for D_donor=2048!)
    gram = (w_sub.T @ w_sub).astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(gram)
    top_v = eigvecs[:, -out_dim:][:, ::-1].astype(np.float32)
    proj = w_sub @ top_v
  else:
    proj = np.zeros((w_sub.shape[0], out_dim), dtype=np.float32)
    proj[:, :d_donor] = w_sub
  # Rescale to safe standard LM head init RMS (~0.02) so step-0 cross-entropy starts smoothly
  rms = float(np.sqrt(np.mean(np.square(proj)) + 1e-12))
  if rms > 0.0:
    proj = proj * (0.02 / rms)
  return proj.astype(np.float32)


donor_embed_meta: dict[str, Any] | None = None
lm_head_init_meta: dict[str, Any] | None = None
engram_int4_meta: dict[str, Any] | None = None

if QUICK_TINY_TEST:
  assert _synth_donor_weights is not None
  if EXTRACT_QWEN4_EMBED:
    emb_fp16 = _synth_donor_weights["embed_tokens"].astype(np.float16)
    np.save(OUT_PATH / "donor_embed_fp16.npy", emb_fp16)
    donor_embed_meta = {
        "file": "donor_embed_fp16.npy",
        "shape": list(emb_fp16.shape),
        "dtype": "float16",
    }
  if COMPUTE_SVD_LM_HEAD_DIM > 0:
    lm_init = _compute_svd_lm_head_init(
        _synth_donor_weights["lm_head"], over_tok.small_to_donor, COMPUTE_SVD_LM_HEAD_DIM
    )
    np.save(OUT_PATH / "lm_head_init_16k.npy", lm_init)
    lm_head_init_meta = {
        "file": "lm_head_init_16k.npy",
        "shape": list(lm_init.shape),
        "dtype": "float32",
    }
  if EXTRACT_QWEN4_ENGRAM_INT4:
    ple_f32 = _synth_donor_weights["ple_table"]
    eff_g = min(int(ENGRAM_GROUP_SIZE), int(ple_f32.shape[1]))
    packed, scales = pack_rows_4bit(ple_f32, quant_format=ENGRAM_QUANT_FORMAT, group_size=eff_g)
    mm = np.memmap(OUT_PATH / "engram_int4.bin", dtype=np.uint8, mode="w+", shape=packed.shape)
    mm[:] = packed
    mm.flush()
    del mm
    np.save(OUT_PATH / "engram_scales.npy", scales)
    engram_int4_meta = {
        "packed_file": "engram_int4.bin",
        "scales_file": "engram_scales.npy",
        "quant_format": str(ENGRAM_QUANT_FORMAT),
        "group_size": int(eff_g),
        "num_rows": int(ple_f32.shape[0]),
        "head_dim": int(ple_f32.shape[1]),
        "heads_per_ngram": int(_synth_donor_weights["heads_per_ngram"]),
        "n_heads": int(len(_synth_donor_weights["head_vocabs"])),
        "multipliers": _synth_donor_weights["multipliers"].tolist(),
        "head_vocabs": _synth_donor_weights["head_vocabs"].tolist(),
        "head_offsets": _synth_donor_weights["head_offsets"].tolist(),
    }
  print(f"[tiny] Wrote synthetic donor_embed_fp16.npy, lm_head_init_16k.npy, and {ENGRAM_QUANT_FORMAT} engram_int4.bin!", flush=True)

else:
  from huggingface_hub import hf_hub_download
  try:
    import torch  # noqa: F401
    from safetensors import safe_open
    _ST_FW = "pt"
    _USE_TORCH = True
  except ImportError:
    from safetensors import safe_open
    _ST_FW = "numpy"
    _USE_TORCH = False

  # 1. Discover exact tensor keys in `weight_map`
  _embed_key = next((k for k in _weight_map if k.endswith("embed_tokens.weight")), None)
  _lm_head_key = next((k for k in _weight_map if k.endswith("lm_head.weight")), None)

  # Find PLE shard keys (matching PLE_LAYER_HINT first, then any `.ple.` layer)
  _ple_shard_re = re.compile(r"ngram_embedding\\.shard_(\\d+)\\.weight$")
  _ple_keys = [k for k in _weight_map if PLE_LAYER_HINT in k and _ple_shard_re.search(k)]
  if not _ple_keys:
    _ple_keys = [k for k in _weight_map if ".ple." in k and _ple_shard_re.search(k)]
  _ple_keys.sort(key=lambda k: int(_ple_shard_re.search(k).group(1)))

  # Fallback for unsharded PLE table
  _ple_single_key = None
  if not _ple_keys:
    _ple_single_key = next(
        (k for k in _weight_map if PLE_LAYER_HINT in k and k.endswith("ngram_embedding.weight")),
        None,
    )

  # Hash metadata buffer keys & shared global FP8 PLE weight_scale (Qwen4-35B-A3B-FP8!)
  _ple_prefix = ""
  if _ple_keys:
    _ple_prefix = _ple_keys[0].split("ngram_embedding.")[0]
  elif _ple_single_key:
    _ple_prefix = _ple_single_key.split("ngram_embedding.")[0]
  _mult_key = next((k for k in _weight_map if k.startswith(_ple_prefix) and "multipliers" in k), None) if _ple_prefix else None
  _hvoc_key = next((k for k in _weight_map if k.startswith(_ple_prefix) and "heads_vocab_sizes" in k), None) if _ple_prefix else None
  _hoff_key = next((k for k in _weight_map if k.startswith(_ple_prefix) and "heads_offsets" in k), None) if _ple_prefix else None
  _ple_global_scale_key = (
      next(
          (
              k
              for k in _weight_map
              if k.startswith(_ple_prefix)
              and (k.endswith("ngram_embedding.weight_scale") or k.endswith("ngram_embedding.weight_scale_inv"))
          ),
          None,
      )
      if _ple_prefix
      else None
  )

  print(
      f"Discovered keys: embed={_embed_key} | lm_head={_lm_head_key} | "
      f"PLE shards={len(_ple_keys) if _ple_keys else (1 if _ple_single_key else 0)} | "
      f"PLE global scale={_ple_global_scale_key}",
      flush=True,
  )

  # Group PLE shards by safetensors file upfront so we avoid double-downloading the scale shard
  _ple_all_keys = _ple_keys if _ple_keys else ([_ple_single_key] if _ple_single_key else [])
  _ple_by_file: dict[str, list[tuple[int, str]]] = {}
  for _ord_idx, _k in enumerate(_ple_all_keys):
    _ple_by_file.setdefault(_weight_map[_k], []).append((_ord_idx, _k))

  # 2. Extract embed_tokens, lm_head, and any metadata not inside a PLE shard file
  _embed_lm_shards: dict[str, list[str]] = {}
  if EXTRACT_QWEN4_EMBED and _embed_key:
    _embed_lm_shards.setdefault(_weight_map[_embed_key], []).append(_embed_key)
  if COMPUTE_SVD_LM_HEAD_DIM > 0:
    _target_lm = _lm_head_key or _embed_key
    if _target_lm:
      _embed_lm_shards.setdefault(_weight_map[_target_lm], []).append(_target_lm)
  for _meta_k in (_mult_key, _hvoc_key, _hoff_key, _ple_global_scale_key):
    if _meta_k and _meta_k in _weight_map:
      _sf = _weight_map[_meta_k]
      # If this metadata key lives inside a PLE shard we're about to download anyway, read it there!
      if not (EXTRACT_QWEN4_ENGRAM_INT4 and _sf in _ple_by_file):
        _embed_lm_shards.setdefault(_sf, []).append(_meta_k)

  _qcfg = _donor_config.get("quantization_config") or _donor_config.get("text_config", {}).get("quantization_config") or {}
  _raw_bs = _qcfg.get("weight_block_size")
  _fp8_block_size = (int(_raw_bs[0]), int(_raw_bs[1])) if isinstance(_raw_bs, (list, tuple)) and len(_raw_bs) == 2 else None

  _ckpt_mult = None
  _ckpt_hvoc = None
  _ckpt_hoff = None
  _ple_global_scale: float | None = None

  for _shard_name, _keys_in_shard in _embed_lm_shards.items():
    _t0 = time.perf_counter()
    print(f"Downloading shard {_shard_name} for {_keys_in_shard}...", flush=True)
    _local_shard = hf_hub_download(DONOR_REPO, _shard_name, token=HF_TOKEN, local_dir=str(TMP_PATH))
    try:
      with safe_open(_local_shard, framework=_ST_FW, device="cpu") as _f:
        _avail = set(_f.keys())
        if EXTRACT_QWEN4_EMBED and _embed_key in _keys_in_shard:
          _emb_f32 = _load_tensor_f32_from_handle(_f, _embed_key, _avail, _USE_TORCH, fp8_block_size=_fp8_block_size)
          _emb_fp16 = _emb_f32.astype(np.float16)
          np.save(OUT_PATH / "donor_embed_fp16.npy", _emb_fp16)
          donor_embed_meta = {
              "file": "donor_embed_fp16.npy",
              "shape": list(_emb_fp16.shape),
              "dtype": "float16",
          }
          print(f"  Saved donor_embed_fp16.npy {_emb_fp16.shape} ({time.perf_counter() - _t0:.1f}s)", flush=True)
          del _emb_f32, _emb_fp16
        if COMPUTE_SVD_LM_HEAD_DIM > 0:
          _target_lm = _lm_head_key or _embed_key
          if _target_lm in _keys_in_shard:
            _lm_f32 = _load_tensor_f32_from_handle(_f, _target_lm, _avail, _USE_TORCH, fp8_block_size=_fp8_block_size)
            _lm_init = _compute_svd_lm_head_init(_lm_f32, over_tok.small_to_donor, COMPUTE_SVD_LM_HEAD_DIM)
            np.save(OUT_PATH / "lm_head_init_16k.npy", _lm_init)
            lm_head_init_meta = {
                "file": "lm_head_init_16k.npy",
                "shape": list(_lm_init.shape),
                "dtype": "float32",
            }
            print(f"  Saved SVD lm_head_init_16k.npy {_lm_init.shape}", flush=True)
            del _lm_f32, _lm_init
        if _mult_key and _mult_key in _keys_in_shard:
          _ckpt_mult = _load_tensor_i64_from_handle(_f, _mult_key, _USE_TORCH)
        if _hvoc_key and _hvoc_key in _keys_in_shard:
          _ckpt_hvoc = _load_tensor_i64_from_handle(_f, _hvoc_key, _USE_TORCH)
        if _hoff_key and _hoff_key in _keys_in_shard:
          _ckpt_hoff = _load_tensor_i64_from_handle(_f, _hoff_key, _USE_TORCH)
        if _ple_global_scale_key and _ple_global_scale_key in _keys_in_shard:
          _sc_arr = _load_tensor_f32_from_handle(_f, _ple_global_scale_key, _avail, _USE_TORCH, fp8_block_size=_fp8_block_size)
          _ple_global_scale = float(_sc_arr.reshape(-1)[0])
          print(f"  Loaded global FP8 PLE scale = {_ple_global_scale:.8f}", flush=True)
    finally:
      if os.path.exists(_local_shard):
        os.remove(_local_shard)
      gc.collect()

  # 3. Stream PLE/Engram shards one shard file at a time -> grouped 4-bit (default: NF4 g=32 + UE5M3)
  if EXTRACT_QWEN4_ENGRAM_INT4 and _ple_all_keys:
    # Process the file containing `_ple_global_scale_key` FIRST so every FP8 shard gets scaled,
    # while buffering out-of-order shards in `_deferred` so disk writes happen in strict shard order
    # `0..N-1` with a running `_row_cursor` (safe for ragged / unequal shard row counts!).
    _ple_file_order = list(_ple_by_file.keys())
    if _ple_global_scale_key and _ple_global_scale_key in _weight_map:
      _scale_file = _weight_map[_ple_global_scale_key]
      if _scale_file in _ple_file_order:
        _ple_file_order.remove(_scale_file)
        _ple_file_order.insert(0, _scale_file)

    _ple_head_dim: int | None = None
    _eff_group: int | None = None
    _next_ord = 0
    _row_cursor = 0
    _deferred: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    _scales_chunks: list[np.ndarray] = []
    _shards_done = 0
    _t_ple0 = time.perf_counter()

    with open(OUT_PATH / "engram_int4.bin", "wb") as _f_bin:
      for _file_idx, _shard_file in enumerate(_ple_file_order, start=1):
        _ord_keys = _ple_by_file[_shard_file]
        _local_shard = hf_hub_download(DONOR_REPO, _shard_file, token=HF_TOKEN, local_dir=str(TMP_PATH))
        try:
          with safe_open(_local_shard, framework=_ST_FW, device="cpu") as _f:
            _avail = set(_f.keys())
            if _ple_global_scale is None and _ple_global_scale_key and _ple_global_scale_key in _avail:
              _sc_arr = _load_tensor_f32_from_handle(_f, _ple_global_scale_key, _avail, _USE_TORCH, fp8_block_size=_fp8_block_size)
              _ple_global_scale = float(_sc_arr.reshape(-1)[0])
              print(f"  [PLE] Loaded global FP8 scale = {_ple_global_scale:.8f} from {_shard_file}", flush=True)
            if _ckpt_mult is None and _mult_key and _mult_key in _avail:
              _ckpt_mult = _load_tensor_i64_from_handle(_f, _mult_key, _USE_TORCH)
            if _ckpt_hvoc is None and _hvoc_key and _hvoc_key in _avail:
              _ckpt_hvoc = _load_tensor_i64_from_handle(_f, _hvoc_key, _USE_TORCH)
            if _ckpt_hoff is None and _hoff_key and _hoff_key in _avail:
              _ckpt_hoff = _load_tensor_i64_from_handle(_f, _hoff_key, _USE_TORCH)

            for _ord_idx, _k in _ord_keys:
              _w_f32 = _load_tensor_f32_from_handle(
                  _f,
                  _k,
                  _avail,
                  _USE_TORCH,
                  global_fp8_scale=_ple_global_scale,
                  fp8_block_size=_fp8_block_size,
              )
              if _ple_head_dim is None:
                _ple_head_dim = int(_w_f32.shape[1])
                _eff_group = min(int(ENGRAM_GROUP_SIZE), _ple_head_dim)
                _s0_rms = float(np.sqrt(np.mean(np.square(_w_f32[:4096]))))
                print(
                    f"Streaming {ENGRAM_QUANT_FORMAT} (g={_eff_group}) Engram table "
                    f"(head_dim={_ple_head_dim}, shards={len(_ple_all_keys)}) | sample RMS={_s0_rms:.4f}...",
                    flush=True,
                )
              elif int(_w_f32.shape[1]) != _ple_head_dim:
                raise ValueError(f"PLE shard {_k} head_dim={_w_f32.shape[1]} != expected {_ple_head_dim}")

              _packed_chunk, _scales_chunk = pack_rows_4bit(
                  _w_f32, quant_format=ENGRAM_QUANT_FORMAT, group_size=_eff_group
              )
              _deferred[_ord_idx] = (_packed_chunk, _scales_chunk)
              while _next_ord in _deferred:
                _p_w, _s_w = _deferred.pop(_next_ord)
                _f_bin.write(np.ascontiguousarray(_p_w).tobytes())
                _scales_chunks.append(_s_w)
                _row_cursor += int(_p_w.shape[0])
                _next_ord += 1
              _shards_done += 1
              del _w_f32, _packed_chunk, _scales_chunk
        finally:
          if os.path.exists(_local_shard):
            os.remove(_local_shard)
          gc.collect()

        if _file_idx % 2 == 0 or _file_idx == len(_ple_file_order):
          _el = time.perf_counter() - _t_ple0
          print(
              f"  [PLE {ENGRAM_QUANT_FORMAT}] file {_file_idx}/{len(_ple_file_order)} | "
              f"shards {_shards_done}/{len(_ple_all_keys)} | rows={_row_cursor:,d} | {_el:.1f}s elapsed",
              flush=True,
          )

    assert not _deferred and _next_ord == len(_ple_all_keys), (
        f"Incomplete PLE shard assembly: wrote {_next_ord}/{len(_ple_all_keys)}, deferred={sorted(_deferred)}"
    )

    # Build/verify exact Qwen4 hash metadata using padded config vocab_size (248,320)
    _cfg_vocab_size = int(
        _donor_config.get("text_config", _donor_config).get("vocab_size", donor_bpe.vocab_size)
    )
    _ref_mult = qwen4_build_multipliers(vocab_size=_cfg_vocab_size, ngram_size=3, ple_layer_index=0, seed=1234)
    _ref_hvoc, _ref_hoff, _ref_total_rows = qwen4_build_head_vocabs_and_offsets(
        base=10_000_000, n_heads=16, divisible_by=512
    )
    _mult = _ckpt_mult if _ckpt_mult is not None else _ref_mult
    _hvoc = _ckpt_hvoc if _ckpt_hvoc is not None else _ref_hvoc
    _hoff = _ckpt_hoff if _ckpt_hoff is not None else _ref_hoff
    if _ckpt_mult is not None and not np.array_equal(_ckpt_mult, _ref_mult):
      print(
          f"[WARNING] Checkpoint multipliers {_ckpt_mult.tolist()} differ from Qwen4 formula ref "
          f"{_ref_mult.tolist()} — using checkpoint values!",
          flush=True,
      )

    _min_required_rows = int(np.max(_hoff + _hvoc))
    if _row_cursor < _min_required_rows:
      raise ValueError(
          f"Assembled PLE table has {_row_cursor:,d} rows, fewer than required {_min_required_rows:,d} "
          f"for head_offsets + head_vocabs!"
      )
    if _ckpt_hvoc is None and _row_cursor != _ref_total_rows:
      raise ValueError(
          f"Assembled PLE rows {_row_cursor:,d} != expected Qwen4 ref {_ref_total_rows:,d} "
          f"(and checkpoint had no heads_vocab_sizes buffer)."
      )

    if _ple_head_dim is not None and _scales_chunks:
      _scales_all = np.concatenate(_scales_chunks, axis=0)
      assert _scales_all.shape[0] == _row_cursor, (
          f"Scales rows {_scales_all.shape[0]} != packed rows {_row_cursor}"
      )
      np.save(OUT_PATH / "engram_scales.npy", _scales_all)
      del _scales_chunks, _scales_all
      engram_int4_meta = {
          "packed_file": "engram_int4.bin",
          "scales_file": "engram_scales.npy",
          "quant_format": str(ENGRAM_QUANT_FORMAT),
          "group_size": int(_eff_group),
          "num_rows": int(_row_cursor),
          "head_dim": int(_ple_head_dim),
          "heads_per_ngram": int(len(_hvoc) // 2),
          "n_heads": int(len(_hvoc)),
          "multipliers": _mult.tolist(),
          "head_vocabs": _hvoc.tolist(),
          "head_offsets": _hoff.tolist(),
      }
      print(
          f"Finished {ENGRAM_QUANT_FORMAT} (g={_eff_group}) Engram extraction "
          f"({_row_cursor:,d} x {_ple_head_dim}, "
          f"{(_row_cursor * (_ple_head_dim // 2)) / (1024**3):.2f} GiB packed)!",
          flush=True,
      )
'''


CELL_06_PRETOKENIZE = '''\
# =============================================================================
# CELL 6: Optional Parallel Two-Pass Corpus Pre-Tokenization (.bin)
# =============================================================================
pretokenized_meta: dict[str, Any] | None = None

if PRETOKENIZE_CORPUS:
  assert over_tok.small_bpe.vocab_size <= 65_535, (
      f"small_vocab_size={over_tok.small_bpe.vocab_size} exceeds uint16 max (65535)"
  )

  def _pack_split(split_name: str, target_tokens: int, doc_iter: Iterator[str]) -> dict[str, Any]:
    f_small = OUT_PATH / f"{split_name}_small_ids.u16"
    f_u0 = OUT_PATH / f"{split_name}_donor_u0.i32"
    f_u1 = OUT_PATH / f"{split_name}_donor_u1.i32"
    f_u2 = OUT_PATH / f"{split_name}_donor_u2.i32"
    written = 0
    t0 = time.perf_counter()
    with (
        open(f_small, "wb") as fp_s,
        open(f_u0, "wb") as fp_0,
        open(f_u1, "wb") as fp_1,
        open(f_u2, "wb") as fp_2,
    ):
      while written < target_tokens:
        batch_texts = [next(doc_iter) for _ in range(PRETOKENIZE_BATCH_DOCS)]
        encoded = over_tok.encode_batch(batch_texts, num_workers=PRETOKENIZE_WORKERS, add_eos=True)
        if not encoded:
          continue
        s_cat = np.concatenate([e.small_ids for e in encoded]).astype(np.uint16, copy=False)
        u0_cat = np.concatenate([e.donor_u0 for e in encoded]).astype(np.int32, copy=False)
        u1_cat = np.concatenate([e.donor_u1 for e in encoded]).astype(np.int32, copy=False)
        u2_cat = np.concatenate([e.donor_u2 for e in encoded]).astype(np.int32, copy=False)

        rem = target_tokens - written
        if s_cat.size > rem:
          s_cat = s_cat[:rem]
          u0_cat = u0_cat[:rem]
          u1_cat = u1_cat[:rem]
          u2_cat = u2_cat[:rem]

        fp_s.write(s_cat.tobytes())
        fp_0.write(u0_cat.tobytes())
        fp_1.write(u1_cat.tobytes())
        fp_2.write(u2_cat.tobytes())
        written += int(s_cat.size)

        if written == target_tokens or (written % max(target_tokens // 10, 1) < s_cat.size):
          dt = max(time.perf_counter() - t0, 1e-6)
          print(
              f"  [{split_name}] {written:,d}/{target_tokens:,d} tok ({written / dt:,.0f} tok/s) | "
              f"word-cache={len(over_tok._chunk_cache):,d}",
              flush=True,
          )
    return {
        "n_tokens": int(written),
        "small_ids": f_small.name,
        "donor_u0": f_u0.name,
        "donor_u1": f_u1.name,
        "donor_u2": f_u2.name,
        "small_dtype": "uint16",
    }

  _stream_iter = _iter_corpus_texts(CORPUS_MIX, seed=SEED + 100, quick_tiny=QUICK_TINY_TEST)
  _val_meta = _pack_split("val", PRETOKENIZE_VAL_TOKENS, _stream_iter) if PRETOKENIZE_VAL_TOKENS > 0 else None
  _train_meta = _pack_split("train", PRETOKENIZE_TARGET_TOKENS, _stream_iter)
  pretokenized_meta = {"train": _train_meta, "val": _val_meta}
else:
  print("PRETOKENIZE_CORPUS = False -> skipping flat .bin packing (Notebook 2 will stream live + parallel OverTokenizer).", flush=True)
'''


CELL_07_MANIFEST_AND_VERIFY = '''\
# =============================================================================
# CELL 7: Emit qwen4_donor_manifest.json & Self-Verification Audit
# =============================================================================
manifest = {
    "format_version": 1,
    "donor_repo": "synthetic-tiny" if QUICK_TINY_TEST else DONOR_REPO,
    "donor_vocab_size": int(over_tok.donor_bpe.vocab_size),
    "small_vocab_size": int(over_tok.small_bpe.vocab_size),
    "donor_eos_id": int(over_tok.donor_eos_id) if over_tok.donor_eos_id is not None else 0,
    "small_eos_id": int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0,
    "donor_tokenizer_file": "donor_tokenizer.json",
    "subset_tokenizer_file": "qwen4_subset_16k.json",
    "donor_embed": donor_embed_meta,
    "lm_head_init": lm_head_init_meta,
    "engram_int4": engram_int4_meta,
    "pretokenized": pretokenized_meta,
}

manifest_path = OUT_PATH / "qwen4_donor_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")

# --- Self-verification reload check ---
_reloaded_donor = ByteLevelBPE.from_hf_tokenizer_json(OUT_PATH / manifest["donor_tokenizer_file"])
_reloaded_ot = OverTokenizer.load_with_donor(OUT_PATH / manifest["subset_tokenizer_file"], _reloaded_donor)
_probe_text = "def loom_v2(x): return x + 42  # English + code + café ✓"
_enc = _reloaded_ot.encode(_probe_text)
_dec = _reloaded_ot.decode_small(_enc.small_ids.tolist())
assert _dec == _probe_text, f"Roundtrip mismatch: {_dec!r} != {_probe_text!r}"

_verify_summary: dict[str, Any] = {
    "roundtrip_ok": True,
    "probe_small_tokens": int(_enc.small_ids.size),
}

if engram_int4_meta is not None:
  _rows = compute_qwen4_ple_rows(
      _enc.donor_u2,
      _enc.donor_u1,
      _enc.donor_u0,
      multipliers=np.asarray(engram_int4_meta["multipliers"], dtype=np.int64),
      head_vocabs=np.asarray(engram_int4_meta["head_vocabs"], dtype=np.int64),
      head_offsets=np.asarray(engram_int4_meta["head_offsets"], dtype=np.int64),
      heads_per_ngram=int(engram_int4_meta["heads_per_ngram"]),
  )
  _mm = np.memmap(
      OUT_PATH / engram_int4_meta["packed_file"],
      dtype=np.uint8,
      mode="r",
      shape=(int(engram_int4_meta["num_rows"]), int(engram_int4_meta["head_dim"]) // 2),
  )
  _sc = np.load(OUT_PATH / engram_int4_meta["scales_file"], mmap_mode="r")
  _gathered = gather_dequant_4bit_rows(
      _mm,
      _sc,
      _rows,
      quant_format=str(engram_int4_meta.get("quant_format", "int4_row")),
      group_size=int(engram_int4_meta.get("group_size", 32)),
      out_dtype=np.float32,
  )
  assert np.all(np.isfinite(_gathered)), "Non-finite values in 4-bit Engram lookup!"
  _verify_summary["engram_quant_format"] = engram_int4_meta.get("quant_format", "int4_row")
  _verify_summary["engram_lookup_shape"] = list(_gathered.shape)
  _verify_summary["engram_rms"] = float(np.sqrt(np.mean(np.square(_gathered))))
  del _mm, _sc

if donor_embed_meta is not None:
  _de = np.load(OUT_PATH / donor_embed_meta["file"], mmap_mode="r")
  _de_sample = _de[_enc.donor_u0].astype(np.float32)
  assert np.all(np.isfinite(_de_sample)), "Non-finite values in donor_embed_fp16.npy!"
  _verify_summary["donor_embed_shape"] = list(_de.shape)
  del _de

_total_bytes = sum(p.stat().st_size for p in OUT_PATH.rglob("*") if p.is_file())
_verify_summary["total_artifact_gib"] = round(_total_bytes / (1024**3), 4)

print("\\n=== Loom-YAM v2 Donor Artifact Prep Complete ===")
print(f"Manifest : {manifest_path}")
for _p in sorted(OUT_PATH.iterdir()):
  if _p.is_file():
    print(f"  {_p.name:30s} : {_p.stat().st_size / (1024**2):8.2f} MiB")
print(f"Total size: {_total_bytes / (1024**3):.3f} GiB")
print("Verification:", _verify_summary)
print(
    "\\nNext step: Click 'Save Version' -> Create a Kaggle Dataset from this output "
    "(e.g. `qwen4-donor-16k`), then attach it to `yam_loom_v2_train_kaggle_tpu_v5e8.ipynb`!"
)
'''


def build_loom_v2_cpu_prep_notebook() -> dict:
  over_tok_body = _strip_yam_imports((YAM_DIR / "over_tokenizer.py").read_text(encoding="utf-8"))

  cells = [
      _code_cell(CELL_01_CONFIG, "cell-01-config"),
      _md_cell(
          "## Loom-YAM v2 — Free Kaggle CPU Donor Prep & Prefetch Artifact Builder\n\n"
          "Run this notebook on a **free Kaggle CPU** VM (**0 TPU / 0 GPU quota**) to build and package "
          "everything needed by `yam_loom_v2_train_kaggle_tpu_v5e8.ipynb`:\n"
          "1. **Pruned `V_out = 16,384` lossless BPE subset** (`qwen4_subset_16k.json`) paired with Qwen4's 248k donor BPE (`donor_tokenizer.json`)\n"
          "2. **Grouped `g=32` NF4 (+ 1-byte UE5M3 scale) Layer-2 Qwen4 PLE/Engram table** (`engram_int4.bin` + `engram_scales.npy`, ~10.13 GiB; also supports `fp4_g32`, `mxfp4_g32`, `int4_row`) streamed one shard at a time so disk stays under 20 GiB\n"
          "3. **FP16 donor `embed_tokens`** (`donor_embed_fp16.npy`, ~0.95 GiB) + **SVD-512 `lm_head` warm-start** (`lm_head_init_16k.npy`)\n"
          "4. **Optional parallel two-pass pre-tokenized `.bin` corpus** (`small_ids` `uint16` + `donor_u0/u1/u2` `int32`)\n"
          "5. **`qwen4_donor_manifest.json`** for zero-config auto-discovery on Kaggle TPU v5e-8.",
          "cell-01b-overview",
      ),
      _code_cell(CELL_02_ENV, "cell-02-env"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 3: Two-Pass OverTokenizer, Bit-Exact Qwen4 PLE Hash & INT4 Pack/Dequant\n"
          "# =============================================================================\n"
          + over_tok_body,
          "cell-03-over-tokenizer",
      ),
      _code_cell(CELL_04_DONOR_PREP, "cell-04-donor-prep"),
      _code_cell(CELL_05_EXTRACT_WEIGHTS, "cell-05-extract-weights"),
      _code_cell(CELL_06_PRETOKENIZE, "cell-06-pretokenize"),
      _code_cell(CELL_07_MANIFEST_AND_VERIFY, "cell-07-manifest-verify"),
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
  nb = build_loom_v2_cpu_prep_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v2 CPU Prep notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
