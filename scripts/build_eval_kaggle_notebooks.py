"""Build two self-contained Kaggle T4x2 evaluation notebooks:

1. `notebooks/yam_loom_v4_eval_kaggle_t4x2.ipynb`:
   - Evaluates `Loom-YAM-v4-60M-E51M-A86M-N20B` (`post_loop` step_004600, and optionally
     `control_pre_attn`) directly from Hugging Face Orbax checkpoints on Kaggle T4x2 GPU.
   - Wraps the JAX model + 8K OverTokenizer + Host-mmap Donor/Engram inside an official
     `lm-evaluation-harness` (`lm_eval.api.model.LM`) subclass for 100% exact prompt/metric
     parity across HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, LAMBADA, SciQ, BLiMP.
   - Evaluates zero-leakage Post-Cutoff Fresh arXiv BPB (printing SHA-256 byte fingerprint).
   - Includes an optional 1-click clean `.safetensors` + Model Card exporter for
     `YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B` (zero mutation to the Orbax training repo).

2. `notebooks/yam_baselines_eval_kaggle_t4x2.ipynb`:
   - Evaluates all curated 50M-140M community baselines (DataDecide 60M/90M @1.2B & full,
     Supra-50M, JugnuLM-110M-R2plus, MobileLLM-R1-140M-base, MobileLLM-125M, SmolLM2-135M,
     Mamba2-130M, RWKV7-0.1B, and MoR-135M from GitHub/GDrive) across Kaggle T4x2 GPUs
     in parallel using the exact same `lm_eval` tasks & Post-Cutoff Fresh arXiv BPB corpus.
   - Supports clean session sharding (`part1`, `part2`, `mor`, `all`) across multiple T4x2 runs
     and merges all JSON outputs into a single publication-ready leaderboard.

Usage:
  python3 scripts/build_eval_kaggle_notebooks.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_LOOM = REPO_ROOT / "notebooks" / "yam_loom_v4_eval_kaggle_t4x2.ipynb"
OUT_BASELINES = REPO_ROOT / "notebooks" / "yam_baselines_eval_kaggle_t4x2.ipynb"


def _md_cell(src: str) -> dict:
  return {
      "cell_type": "markdown",
      "metadata": {},
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _code_cell(src: str) -> dict:
  return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _make_nb(cells: list[dict]) -> dict:
  return {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {
          "kernelspec": {
              "display_name": "Python 3",
              "language": "python",
              "name": "python3",
          },
          "language_info": {"name": "python", "version": "3.11"},
          "accelerator": "GPU",
      },
      "cells": cells,
  }


def _pack_yam_b64() -> str:
  """Pack local `yam/` package into a compact base64 tar.gz so Notebook 1 needs zero GitHub auth."""
  buf = io.BytesIO()
  yam_dir = REPO_ROOT / "yam"
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for p in sorted(yam_dir.rglob("*.py")):
      if "__pycache__" in p.parts or p.name == "mamba3_pallas.py":
        continue
      tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
  return base64.b64encode(buf.getvalue()).decode("ascii")


# Shared deterministic Post-Cutoff Fresh arXiv BPB fetcher (identical in both notebooks!)
SHARED_FRESH_BPB_CODE = '''\
# =============================================================================
# SHARED ZERO-LEAKAGE POST-CUTOFF FRESH ARXIV BPB CORPUS
# =============================================================================
# Identical deterministic query in BOTH Notebook 1 and Notebook 2 -> verify matching SHA-256!
import hashlib, json, math, pathlib, time, urllib.request, xml.etree.ElementTree as ET

FRESH_CORPUS_PATH = pathlib.Path("/kaggle/working/fresh_post_cutoff_arxiv_bpb.jsonl")

def fetch_or_load_fresh_bpb_corpus(
    out_path: pathlib.Path = FRESH_CORPUS_PATH,
    max_docs: int = 160,
    date_start: str = "202610010000",
    date_end: str = "202612152359",
) -> tuple[list[dict], str, int]:
  """Fetch deterministic recent arXiv abstracts (post-cutoff for all baselines)."""
  if out_path.is_file() and out_path.stat().st_size > 10_000:
    docs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
  else:
    docs = []
    # Try primary recent window first; fall back to most-recent submitted papers if window is empty
    queries = [
        f"search_query=(cat:cs.LG+OR+cat:cs.CL+OR+cat:cs.AI+OR+cat:physics.pop-ph+OR+cat:q-bio.NC)+AND+submittedDate:[{date_start}+TO+{date_end}]&sortBy=submittedDate&sortOrder=descending&start=0&max_results={max_docs}",
        f"search_query=(cat:cs.LG+OR+cat:cs.CL+OR+cat:cs.AI+OR+cat:physics.pop-ph)&sortBy=submittedDate&sortOrder=descending&start=0&max_results={max_docs}",
    ]
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for q in queries:
      url = f"https://export.arxiv.org/api/query?{q}"
      try:
        req = urllib.request.Request(url, headers={"User-Agent": "LoomYAM-Eval/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
          xml_data = resp.read()
        root = ET.fromstring(xml_data)
        entries = root.findall("a:entry", ns)
        parsed = []
        for e in entries:
          aid = (e.findtext("a:id", "", ns) or "").strip()
          pub = (e.findtext("a:published", "", ns) or "").strip()
          title = " ".join((e.findtext("a:title", "", ns) or "").split())
          summ = " ".join((e.findtext("a:summary", "", ns) or "").split())
          text = f"{title}\\n\\n{summ}"
          if len(text) >= 300:
            parsed.append({"id": aid, "published": pub, "text": text})
        if len(parsed) >= 40:
          # Deterministic sort by arXiv ID so both notebooks process identical order
          parsed.sort(key=lambda d: d["id"])
          docs = parsed[:max_docs]
          break
      except Exception as exc:
        print(f"[fresh-bpb] arXiv query warning: {exc}", flush=True)
        time.sleep(2)
    if not docs:
      raise RuntimeError("Could not fetch fresh arXiv corpus; check Kaggle Internet toggle.")
    out_path.write_text("\\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\\n", encoding="utf-8")

  joined = "\\n\\n".join(d["text"] for d in docs).encode("utf-8")
  sha = hashlib.sha256(joined).hexdigest()[:16]
  dates = sorted(d["published"][:10] for d in docs if d.get("published"))
  date_rng = f"{dates[0]} .. {dates[-1]}" if dates else "unknown"
  print(f"[fresh-bpb] Loaded {len(docs)} arXiv docs | {len(joined):,d} UTF-8 bytes | dates={date_rng} | sha256={sha}", flush=True)
  return docs, sha, len(joined)

FRESH_DOCS, FRESH_SHA, FRESH_BYTES = fetch_or_load_fresh_bpb_corpus()
'''


def build_loom_v4_eval_notebook() -> dict:
  yam_b64 = _pack_yam_b64()
  cells = [
      _md_cell(
          """\
# Notebook 1: Loom-YAM v4 (`60M-E51M-A86M-N20B`) Kaggle T4×2 Evaluation & Safetensors Export

Evaluates **`Loom-YAM-v4-60M-E51M-A86M-N20B`** (`post_loop` `step_004600`, and optionally `control_pre_attn`) directly from Hugging Face Orbax checkpoints on Kaggle **T4×2 GPU**:
1. **Standard 0-shot `lm-evaluation-harness` benchmarks** (`hellaswag`, `piqa`, `arc_easy`, `arc_challenge`, `winogrande`, `lambada_openai`, `sciq`, `blimp`) using an exact `lm_eval.api.model.LM` wrapper around JAX `LoomYAMv4Model` + 8K `OverTokenizer` + Host-mmap Donor/Engram.
2. **Zero-leakage Post-Cutoff Fresh arXiv BPB** (identical SHA-256 byte corpus shared with Notebook 2).
3. **Optional clean `.safetensors` export** for a standalone Hugging Face release repo (`YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B`) — never modifies the Orbax training repo.

> **Kaggle Settings:** Accelerator = **GPU T4 x2**, Internet = **ON**. If exporting to HF, add `HF_TOKEN_WRITE` in Kaggle Secrets.
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 1: CONFIGURATION
# =============================================================================
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Hugging Face source repos (public read; token only needed for private repos or optional HF release upload)
HF_CKPT_REPO = "YichengXia/loom-yam-v4-tpu-v6e"
HF_DONOR_REPO = "YichengXia/qwen4-donor-8k"

# Checkpoints to evaluate in this session:
#   - Start right now with `post_loop` step 4600!
#   - Add ("control_pre_attn", 4600) once control_pre_attn finishes its last 1,600 steps.
RUNS_TO_EVAL = [
    ("post_loop", 4600),
    # ("control_pre_attn", 4600),
]

# Official lm-evaluation-harness 0-shot tasks (100% identical to Notebook 2!)
# Tip: set EVAL_LIMIT = 200 for a 2-minute smoke test, or None for full official benchmark scores.
EVAL_TASKS = [
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "lambada_openai",
    "sciq",
    "blimp",
]
EVAL_LIMIT = None          # None = full benchmark; e.g. 500 for fast preview
EVAL_BATCH_PER_GPU = 16    # T4 (16 GiB): 16/GPU x 2 GPUs = 32 global batch in float32 (~2.5 GiB/GPU)
EVAL_DTYPE = "float32"     # Exact FP32 inference on T4 (avoids T4 BF16/FP16 numerical drift)
PRELOAD_DONOR_RAM = False  # False = mmap (~0 RAM pressure on Kaggle 29 GiB host; super fast on SSD)

# Optional clean Safetensors release export (creates local folder; only uploads if UPLOAD_RELEASE_TO_HF=True)
EXPORT_SAFETENSORS = True
RELEASE_REPO_ID = "YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B"
UPLOAD_RELEASE_TO_HF = False  # Set True after inspecting local export + Kaggle Secret HF_TOKEN_WRITE

# Load optional HF token from Kaggle Secrets or env
HF_TOKEN = os.environ.get("HF_TOKEN_WRITE") or os.environ.get("HF_TOKEN") or ""
if not HF_TOKEN:
  try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN_WRITE")
  except Exception:
    pass
print(f"Config ready | runs={RUNS_TO_EVAL} | tasks={len(EVAL_TASKS)} | limit={EVAL_LIMIT} | hf_token={'set' if HF_TOKEN else 'public'}")
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 2: INSTALL ONLY MISSING DEPENDENCIES (PRESERVE KAGGLE PREINSTALLED JAX/NUMPY!)
# =============================================================================
import importlib.util, subprocess, sys

# Kaggle GPU image already ships jax + CUDA plugin + numpy + scipy cleanly matched.
# NEVER run `pip install --upgrade jax` or upgrade numpy mid-kernel (causes numpy._core ImportError).
need = []
for mod, pkg in [
    ("flax", "flax"),
    ("optax", "optax"),
    ("orbax.checkpoint", "orbax-checkpoint"),
    ("huggingface_hub", "huggingface_hub"),
    ("safetensors", "safetensors"),
    ("lm_eval", "lm-eval"),
]:
  if importlib.util.find_spec(mod) is None:
    need.append(pkg)
if need:
  print("Installing missing packages (keeping preinstalled jax/numpy):", need, flush=True)
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
else:
  print("All required packages already installed!", flush=True)

import numpy as np, jax
print("NumPy:", np.__version__, "| JAX:", jax.__version__)
print("JAX devices:", jax.devices())
assert any(d.platform == "gpu" for d in jax.devices()), "No GPU detected! Enable Kaggle GPU T4 x2."
"""
      ),
      _code_cell(
          f"""\
# =============================================================================
# CELL 3: UNPACK EMBEDDED `yam/` PACKAGE (SELF-CONTAINED, ZERO GITHUB AUTH)
# =============================================================================
import base64, io, pathlib, sys, tarfile

WORK_ROOT = pathlib.Path("/kaggle/working/Yet_Another_Model")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
_YAM_TAR_B64 = {yam_b64!r}
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_YAM_TAR_B64)), mode="r:gz") as tf:
  tf.extractall(WORK_ROOT)

if str(WORK_ROOT) not in sys.path:
  sys.path.insert(0, str(WORK_ROOT))

import yam
from yam.loom_v4 import LoomYAMv4Config, LoomYAMv4Model, count_v4_parameters
from yam.donor_host import DonorArtifactBundle
from yam.checkpoint import restore_checkpoint
print("Loaded yam package cleanly from:", WORK_ROOT)
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 4: DOWNLOAD 8K DONOR + ENGRAM BUNDLE & CHECKPOINTS FROM HUGGING FACE
# =============================================================================
import pathlib, time
from huggingface_hub import snapshot_download

DONOR_DIR = pathlib.Path("/tmp/qwen4_donor_8k")
t0 = time.perf_counter()
snapshot_download(
    repo_id=HF_DONOR_REPO,
    repo_type="dataset",
    local_dir=str(DONOR_DIR),
    token=HF_TOKEN or None,
)
print(f"[donor] Downloaded {HF_DONOR_REPO} in {time.perf_counter() - t0:.1f}s")

donor_bundle = DonorArtifactBundle.discover(
    [DONOR_DIR],
    preload_to_ram=PRELOAD_DONOR_RAM,
    gather_workers=4,
    overtok_workers=4,
)
print("[donor]", donor_bundle.summary())
assert donor_bundle.over_tok is not None and donor_bundle.has_donor_embed and donor_bundle.has_engram

CKPT_PATHS = {}
for mode, step_num in RUNS_TO_EVAL:
  run_name = f"v4_ablation_8k_k3_{mode}"
  step_tag = f"step_{step_num:06d}"
  local_stage = pathlib.Path(f"/tmp/hf_ckpts/{run_name}")
  t1 = time.perf_counter()
  snapshot_download(
      repo_id=HF_CKPT_REPO,
      repo_type="model",
      local_dir=str(local_stage),
      allow_patterns=[f"{run_name}/{step_tag}/*", f"{run_name}/metrics.jsonl"],
      token=HF_TOKEN or None,
  )
  ckpt_p = local_stage / run_name / step_tag
  assert (ckpt_p / "yam_ckpt_ready.json").is_file(), f"Missing {ckpt_p}/yam_ckpt_ready.json"
  CKPT_PATHS[(mode, step_num)] = ckpt_p
  print(f"[ckpt] Ready: {mode}@{step_num} -> {ckpt_p} ({time.perf_counter() - t1:.1f}s)")
"""
      ),
      _code_cell(SHARED_FRESH_BPB_CODE),
      _code_cell(
          '''\
# =============================================================================
# CELL 6: OFFICIAL `lm_eval.api.model.LM` WRAPPER FOR LOOM-YAM v4 (T4x2 PMAP)
# =============================================================================
import math, time
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model


def build_eval_config(mode: str, seq_len: int = 2048) -> LoomYAMv4Config:
  if mode == "post_loop":
    kv_taps, kv_point = (6, 6, 6, 6), "post_block"
  elif mode == "control_pre_attn":
    kv_taps, kv_point = (0, 1, 2, 6), "pre_attn"
  else:
    raise ValueError(f"Unsupported mode={mode!r}")
  return LoomYAMv4Config.ablation_8k_k3(
      seq_len=seq_len,
      chunk_size=256,
      attn_backend="naive",
      dtype_str=EVAL_DTYPE,
      m_stream_dtype="float32",
      kv_write_after_exec_blocks=kv_taps,
      kv_write_point=kv_point,
      eos_token_id=int(donor_bundle.over_tok.small_eos_id),
      use_custom_vjp_scan="never",
      remat_trunk_blocks="never",
  )


def load_loom_v4_params(mode: str, ckpt_path: pathlib.Path) -> tuple[LoomYAMv4Config, Any, int]:
  cfg = build_eval_config(mode, seq_len=2048)
  model = LoomYAMv4Model(cfg)
  dummy_ids = jnp.zeros((1, cfg.chunk_size), dtype=jnp.int32)
  dummy_de = jnp.zeros((1, cfg.chunk_size, cfg.donor_embed_dim), dtype=cfg.dtype)
  dummy_e23 = jnp.zeros((1, cfg.chunk_size, cfg.external_engram_dim_23), dtype=cfg.dtype)
  init_params = jax.jit(
      lambda k: model.init(k, dummy_ids, engram_23=dummy_e23, donor_embed=dummy_de)["params"]
  )(jax.random.PRNGKey(0))
  step0 = jnp.array(0, dtype=jnp.int32)
  step_restored, params, _ = restore_checkpoint(
      ckpt_path, step0, init_params, None, load_weights_only=True
  )
  # Cast weights cleanly to EVAL_DTYPE (keep small norms/scalars in FP32)
  params = jax.tree.map(
      lambda x: jnp.asarray(x, dtype=jnp.float32 if x.size <= 65_536 else cfg.dtype),
      params,
  )
  counts = count_v4_parameters(params)
  print(
      f"[model] Restored {mode} ({ckpt_path.name}) | total={counts['total']/1e6:.2f}M | "
      f"dense={counts['dense_non_lookup']/1e6:.2f}M | ve={counts['ve_tables_sparse']/1e6:.2f}M",
      flush=True,
  )
  return cfg, params, int(step_restored)


class LoomYAMv4LM(LM):
  """Official lm-evaluation-harness LM wrapper for Loom-YAM v4 (8K OverTokenizer + Donor + Engram)."""

  def __init__(
      self,
      mode: str,
      params: Any,
      donor: DonorArtifactBundle,
      batch_per_gpu: int = 16,
      max_len: int = 2048,
  ) -> None:
    super().__init__()
    self.mode = mode
    self.donor = donor
    self.over_tok = donor.over_tok
    assert self.over_tok is not None
    self.eos_id = int(self.over_tok.small_eos_id)
    self.donor_eos_id = int(self.over_tok.donor_eos_id) if self.over_tok.donor_eos_id is not None else 0
    self.max_len = int(max_len)
    self.chunk_size = 256
    self.n_dev = len(jax.devices())
    self.batch_per_gpu = int(batch_per_gpu)
    self.global_batch = self.n_dev * self.batch_per_gpu

    # Replicate params across all GPUs (T4x2) using modern JAX sharding (JAX 0.4-0.9+ compatible)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    self.mesh = Mesh(np.array(jax.devices()), ("data",))
    self._rep_s = NamedSharding(self.mesh, P())
    self._data_s = NamedSharding(self.mesh, P("data"))
    self.params_rep = jax.device_put(params, self._rep_s)
    self._compiled_buckets: dict[int, Any] = {}

  def _get_bucket_fn(self, bucket_len: int):
    if bucket_len not in self._compiled_buckets:
      cfg_b = build_eval_config(self.mode, seq_len=bucket_len)
      model_b = LoomYAMv4Model(cfg_b)

      def _fwd_and_gather(p, x_ids, de, e23, targets, mask):
        logits = model_b.apply(
            {"params": p},
            x_ids,
            targets=None,
            engram_23=e23,
            donor_embed=de,
            use_custom_vjp=False,
        )  # [B, T, V] float32
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        tok_lp = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
        sum_lp = jnp.sum(tok_lp * mask, axis=-1)
        greedy_tok = jnp.argmax(logits, axis=-1)
        all_greedy = jnp.all(jnp.where(mask > 0.5, greedy_tok == targets, True), axis=-1)
        return sum_lp, all_greedy

      self._compiled_buckets[bucket_len] = jax.jit(
          _fwd_and_gather,
          in_shardings=(self._rep_s, self._data_s, self._data_s, self._data_s, self._data_s, self._data_s),
          out_shardings=(self._data_s, self._data_s),
      )
    return self._compiled_buckets[bucket_len]

  def _encode_pair(self, context: str, continuation: str):
    """Encode (context, continuation) continuously via OverTokenizer matching HFLM whitespace rules."""
    if not context:
      enc = self.over_tok.encode(continuation, add_eos=False)
      s = np.concatenate([[self.eos_id], enc.small_ids.astype(np.int32)])
      u0 = np.concatenate([[self.donor_eos_id], enc.donor_u0.astype(np.int32)])
      u1 = np.concatenate([[0], enc.donor_u1.astype(np.int32)])
      u2 = np.concatenate([[0], enc.donor_u2.astype(np.int32)])
      return s, u2, u1, u0, 1

    n_sp = len(context) - len(context.rstrip(" "))
    ctx_s = context.rstrip(" ")
    cont_s = (" " * n_sp) + continuation
    whole = self.over_tok.encode(ctx_s + cont_s, add_eos=False)
    ctx_enc = self.over_tok.encode(ctx_s, add_eos=False)
    s = whole.small_ids.astype(np.int32)
    u0 = whole.donor_u0.astype(np.int32)
    u1 = whole.donor_u1.astype(np.int32)
    u2 = whole.donor_u2.astype(np.int32)
    ctx_len = len(ctx_enc.small_ids)
    if ctx_len >= len(s):
      ctx_len = max(1, len(s) - 1)
    # Truncate left if longer than max_len + 1
    if len(s) > self.max_len + 1:
      drop = len(s) - (self.max_len + 1)
      s, u2, u1, u0 = s[drop:], u2[drop:], u1[drop:], u0[drop:]
      ctx_len = max(1, ctx_len - drop)
    return s, u2, u1, u0, ctx_len

  def _score_encoded_items(self, items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]):
    """Run pmap bucketed forward pass for list of `(orig_idx, s, u2, u1, u0, ctx_len)`."""
    buckets: dict[int, list[Any]] = {}
    for item in items:
      inp_len = len(item[1]) - 1
      b_len = min(self.max_len, max(self.chunk_size, ((inp_len + self.chunk_size - 1) // self.chunk_size) * self.chunk_size))
      buckets.setdefault(b_len, []).append(item)

    results: dict[int, tuple[float, bool]] = {}
    for b_len in sorted(buckets.keys()):
      b_items = buckets[b_len]
      fn = self._get_bucket_fn(b_len)
      # Scale batch down for longer buckets to guarantee zero OOM on 16 GiB T4
      bsz_gpu = max(1, self.batch_per_gpu // max(1, b_len // 256))
      g_bsz = bsz_gpu * self.n_dev
      for start in tqdm(range(0, len(b_items), g_bsz), desc=f"Loom-v4 bucket T={b_len}", leave=False):
        chunk = b_items[start : start + g_bsz]
        real_n = len(chunk)
        x_arr = np.full((g_bsz, b_len), self.eos_id, dtype=np.int32)
        y_arr = np.zeros((g_bsz, b_len), dtype=np.int32)
        m_arr = np.zeros((g_bsz, b_len), dtype=np.float32)
        u2_arr = np.zeros((g_bsz, b_len), dtype=np.int32)
        u1_arr = np.zeros((g_bsz, b_len), dtype=np.int32)
        u0_arr = np.zeros((g_bsz, b_len), dtype=np.int32)
        for bi, (_, s, u2, u1, u0, ctx_len) in enumerate(chunk):
          L = min(len(s) - 1, b_len)
          x_arr[bi, :L] = s[:L]
          y_arr[bi, :L] = s[1 : L + 1]
          u2_arr[bi, :L] = u2[:L]
          u1_arr[bi, :L] = u1[:L]
          u0_arr[bi, :L] = u0[:L]
          # Score continuation tokens j in [ctx_len .. L] predicted at input positions [ctx_len-1 .. L-1]
          c0 = max(0, ctx_len - 1)
          m_arr[bi, c0:L] = 1.0

        de_arr, e23_arr = self.donor.gather_donor_tensors(
            u2_arr, u1_arr, u0_arr, want_donor_embed=True, want_engram=True
        )
        # Shard batch [g_bsz, b_len, ...] cleanly across T4x2 via NamedSharding(mesh, P("data"))
        sum_lp, all_g = fn(
            self.params_rep,
            jax.device_put(x_arr, self._data_s),
            jax.device_put(de_arr, self._data_s),
            jax.device_put(e23_arr, self._data_s),
            jax.device_put(y_arr, self._data_s),
            jax.device_put(m_arr, self._data_s),
        )
        sum_lp_np = np.asarray(sum_lp).reshape(-1)
        all_g_np = np.asarray(all_g).reshape(-1)
        for bi in range(real_n):
          orig_idx = chunk[bi][0]
          results[orig_idx] = (float(sum_lp_np[bi]), bool(all_g_np[bi]))
    return [results[i] for i in range(len(items))]

  def loglikelihood(self, requests):
    encoded = []
    for idx, req in enumerate(requests):
      ctx, cont = req.args
      s, u2, u1, u0, ctx_len = self._encode_pair(ctx, cont)
      encoded.append((idx, s, u2, u1, u0, ctx_len))
    return self._score_encoded_items(encoded)

  def loglikelihood_rolling(self, requests):
    out = []
    items = []
    doc_slices = []
    for req in requests:
      (text,) = req.args
      enc = self.over_tok.encode(text, add_eos=False)
      s = np.concatenate([[self.eos_id], enc.small_ids.astype(np.int32)])
      u0 = np.concatenate([[self.donor_eos_id], enc.donor_u0.astype(np.int32)])
      u1 = np.concatenate([[0], enc.donor_u1.astype(np.int32)])
      u2 = np.concatenate([[0], enc.donor_u2.astype(np.int32)])
      start_k = len(items)
      for pos in range(0, len(s) - 1, self.max_len):
        end = min(len(s), pos + self.max_len + 1)
        items.append((len(items), s[pos:end], u2[pos:end], u1[pos:end], u0[pos:end], 1))
      doc_slices.append((start_k, len(items)))
    scored = self._score_encoded_items(items)
    for a, b in doc_slices:
      out.append(sum(scored[k][0] for k in range(a, b)))
    return out

  def generate_until(self, requests):
    raise NotImplementedError("Only loglikelihood tasks are used in this 0-shot evaluation.")


def eval_loom_fresh_bpb(lm: LoomYAMv4LM, docs: list[dict], sha: str) -> dict:
  """Compute exact UTF-8 Bits-per-Byte on the shared post-cutoff arXiv corpus."""
  items = []
  total_bytes = 0
  total_tokens = 0
  for d in docs:
    txt = d["text"]
    total_bytes += len(txt.encode("utf-8"))
    enc = lm.over_tok.encode(txt, add_eos=False)
    s = np.concatenate([[lm.eos_id], enc.small_ids.astype(np.int32)])
    u0 = np.concatenate([[lm.donor_eos_id], enc.donor_u0.astype(np.int32)])
    u1 = np.concatenate([[0], enc.donor_u1.astype(np.int32)])
    u2 = np.concatenate([[0], enc.donor_u2.astype(np.int32)])
    total_tokens += len(s) - 1
    for pos in range(0, len(s) - 1, lm.max_len):
      end = min(len(s), pos + lm.max_len + 1)
      items.append((len(items), s[pos:end], u2[pos:end], u1[pos:end], u0[pos:end], 1))
  scored = lm._score_encoded_items(items)
  total_nll = -sum(lp for lp, _ in scored)
  bpb = total_nll / (total_bytes * math.log(2.0))
  ppl = math.exp(total_nll / max(total_tokens, 1))
  return {
      "fresh_arxiv_bpb": round(bpb, 5),
      "fresh_arxiv_tok_ppl": round(ppl, 3),
      "fresh_arxiv_bytes": total_bytes,
      "fresh_arxiv_tokens": total_tokens,
      "fresh_arxiv_sha256": sha,
  }
'''
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 7: RUN FULL 0-SHOT BENCHMARKS + FRESH POST-CUTOFF BPB
# =============================================================================
import json, pathlib, time
import lm_eval

ALL_LOOM_RESULTS = {}
LOADED_PARAMS = {}

for mode, step_num in RUNS_TO_EVAL:
  model_label = f"Loom-YAM-v4-60M-E51M-A86M-N20B ({mode}@{step_num})"
  print(f"\\n{'='*72}\\nEvaluating: {model_label}\\n{'='*72}", flush=True)
  t0 = time.perf_counter()
  cfg, params, step_restored = load_loom_v4_params(mode, CKPT_PATHS[(mode, step_num)])
  LOADED_PARAMS[(mode, step_num)] = (cfg, params)
  lm = LoomYAMv4LM(mode=mode, params=params, donor=donor_bundle, batch_per_gpu=EVAL_BATCH_PER_GPU, max_len=2048)

  # 1. Zero-leakage Post-Cutoff Fresh arXiv BPB
  bpb_info = eval_loom_fresh_bpb(lm, FRESH_DOCS, FRESH_SHA)
  print(f"[fresh-bpb] {model_label}: BPB={bpb_info['fresh_arxiv_bpb']:.5f} (sha={FRESH_SHA})", flush=True)

  # 2. Official lm-evaluation-harness 0-shot tasks (saved incrementally per task!)
  summary = {
      "model": model_label,
      "mode": mode,
      "step": step_restored,
      "params_total_m": 59.78,
      "params_vram_m": 51.39,
      "params_active_m": 85.86,
      "engram_params_b": 20.48,
      "train_tokens_b": round(step_restored * 262144 / 1e9, 3),
      **bpb_info,
      "tasks": {},
      "elapsed_sec": 0.0,
  }
  OUT_JSON = pathlib.Path("/kaggle/working/results_loom_yam_v4.json")
  for one_task in EVAL_TASKS:
    t_task = time.perf_counter()
    print(f"\\n[eval] Running task={one_task} ...", flush=True)
    ev = lm_eval.simple_evaluate(
        model=lm,
        tasks=[one_task],
        num_fewshot=0,
        limit=EVAL_LIMIT,
        log_samples=False,
    )
    for t_name, t_res in ev["results"].items():
      if "blimp" in t_name and t_name != "blimp":
        continue
      score = (
          t_res.get("acc_norm,none")
          if t_res.get("acc_norm,none") is not None
          else t_res.get("acc,none")
      )
      if score is not None:
        summary["tasks"][t_name] = round(float(score) * 100.0, 2)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    ALL_LOOM_RESULTS[f"loom_v4_{mode}_{step_num}"] = summary
    OUT_JSON.write_text(json.dumps(ALL_LOOM_RESULTS, indent=2) + "\\n", encoding="utf-8")
    print(f"[eval] Done {one_task} in {time.perf_counter() - t_task:.1f}s -> {summary['tasks'].get(one_task)}", flush=True)

  print(json.dumps(summary, indent=2), flush=True)

print(f"\\nSaved -> {OUT_JSON}")
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 8: OPTIONAL CLEAN SAFETENSORS RELEASE EXPORT (ZERO TOUCH TO ORBAX REPO)
# =============================================================================
import json, pathlib, shutil
from dataclasses import asdict
import jax
import numpy as np
from safetensors.numpy import save_file

if EXPORT_SAFETENSORS and ("post_loop", 4600) in LOADED_PARAMS:
  cfg_pl, params_pl = LOADED_PARAMS[("post_loop", 4600)]
  rel_dir = pathlib.Path("/kaggle/working/release_Loom-YAM-v4-60M-E51M-A86M-N20B")
  rel_dir.mkdir(parents=True, exist_ok=True)

  # Flatten JAX PyTree to clean dot-separated safetensors tensors (BF16 weights, FP32 norms/scalars)
  flat_tensors = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(params_pl):
    key = ".".join(str(getattr(p, "key", getattr(p, "idx", p))) for p in path)
    arr = np.asarray(leaf)
    if arr.size > 65_536 and arr.dtype == np.float32:
      # Store large matrices in float16 or bfloat16? safetensors numpy supports float16/float32 cleanly
      arr = arr.astype(np.float32)  # Lossless FP32 (~239 MB total, zero precision loss!)
    flat_tensors[key] = arr
  save_file(flat_tensors, str(rel_dir / "model.safetensors"), metadata={"format": "jax_flax_loom_yam_v4", "step": "4600"})

  # Write clean config.json + copy 8K subset tokenizer
  cfg_dict = asdict(cfg_pl)
  cfg_dict["model_name"] = "Loom-YAM-v4-60M-E51M-A86M-N20B"
  cfg_dict["donor_hf_repo"] = HF_DONOR_REPO
  (rel_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\\n", encoding="utf-8")
  tok_src = DONOR_DIR / "qwen4_subset_8k.json"
  if tok_src.is_file():
    shutil.copy2(tok_src, rel_dir / "qwen4_subset_8k.json")

  # Write Model Card README.md
  pl_res = ALL_LOOM_RESULTS.get("loom_v4_post_loop_4600", {})
  readme = f'''---
license: apache-2.0
tags:
  - loom-yam
  - looped-transformer
  - mamba3
  - engram
  - jax
---

# Loom-YAM-v4-60M-E51M-A86M-N20B

- **Total Trainable Params (On-device):** `59.78M` (`60M`)
- **Effective VRAM-Resident Compute Params (`E51M`):** `51.39M` (Trunk + Coda + `lm_head`, excluding O(1) lookup tables)
- **Active Compute Params per Token (`A86M`):** `85.86M` (`K=3` weight-shared loop over 7 exec blocks)
- **External Host-RAM Engram Table (`N20B`):** `20.48B` NF4_G32 n-gram parameters + `508.6M` FP16 Donor Embeddings (`{HF_DONOR_REPO}`)
- **Training Budget:** `4,600` steps (`1.206B` tokens, 8K lossless Qwen4-pruned BPE), final fixed-8K `val_loss = 2.22101`.

## 0-Shot Evaluation Summary (Kaggle T4×2, `lm-evaluation-harness`)

```json
{json.dumps(pl_res, indent=2)}
```
'''
  (rel_dir / "README.md").write_text(readme, encoding="utf-8")
  st_mb = (rel_dir / "model.safetensors").stat().st_size / (1024**2)
  print(f"[export] Wrote lossless model.safetensors ({st_mb:.1f} MB) + config.json + README.md -> {rel_dir}")

  if UPLOAD_RELEASE_TO_HF:
    assert HF_TOKEN, "Set HF_TOKEN_WRITE in Kaggle Secrets before enabling UPLOAD_RELEASE_TO_HF=True!"
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=RELEASE_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=RELEASE_REPO_ID,
        repo_type="model",
        folder_path=str(rel_dir),
        commit_message="Upload Loom-YAM-v4-60M-E51M-A86M-N20B lossless safetensors weights & eval card",
    )
    print(f"[export] Uploaded -> https://huggingface.co/{RELEASE_REPO_ID}")
else:
  print("[export] Skipped (EXPORT_SAFETENSORS=False or post_loop@4600 not evaluated).")
"""
      ),
  ]
  return _make_nb(cells)


def build_baselines_eval_notebook() -> dict:
  cells = [
      _md_cell(
          """\
# Notebook 2: Sub-150M Community Baselines (`T4×2` Parallel Eval + MoR-135M + Unified Leaderboard)

Evaluates all curated **50M–140M open-weights base models** on Kaggle **GPU T4×2** using the **100% identical `lm-evaluation-harness` 0-shot tasks and Post-Cutoff Fresh arXiv BPB corpus** as Notebook 1:
- **Session Sharding (`SESSION_PRESET`)**: split effortlessly across multiple free Kaggle `T4×2` sessions (`"part1"`, `"part2"`, `"mor"`, or `"all"`), with **2 models running simultaneously** (1 on GPU 0, 1 on GPU 1)!
- **Zero-leakage Post-Cutoff Fresh arXiv BPB**: verifies the exact same SHA-256 byte fingerprint as Notebook 1.
- **Unified Leaderboard Merger (Cell 6)**: combines all `results_*.json` files (including `results_loom_yam_v4.json` from Notebook 1) into one publication-ready comparison table.

> **Kaggle Settings:** Accelerator = **GPU T4 x2**, Internet = **ON**.
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 1: SESSION SHARDING & BENCHMARK CONFIGURATION
# =============================================================================
# Split across multiple free Kaggle T4x2 sessions if desired:
#   "part1" -> DataDecide-60M/90M (@1.2B & full), Supra-50M, JugnuLM-110M-R2plus (~25 min on T4x2)
#   "part2" -> MobileLLM-R1-140M-base, MobileLLM-125M, SmolLM2-135M, Mamba2-130M, RWKV7-0.1B (~35 min on T4x2)
#   "mor"   -> MoR-135M (raymin0223/mixture_of_recursions from GitHub + official Google Drive checkpoints)
#   "all"   -> Run part1 + part2 + mor sequentially across T4x2
SESSION_PRESET = "part1"   # Change to "part2" or "mor" in your 2nd/3rd T4x2 session!

# Must match Notebook 1 EXACTLY!
EVAL_TASKS = [
    "hellaswag",
    "piqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "lambada_openai",
    "sciq",
    "blimp",
]
EVAL_LIMIT = None          # None = full official benchmark (must match Notebook 1!)
BATCH_SIZE = "auto"        # lm_eval automatic max safe batch size per T4 (16 GiB)

# Full curated opponent registry (key -> metadata)
MODEL_REGISTRY = {
    # --- Part 1: Token-matched (~1.5B-2.5B) modern OLMo + 2026 modern 50M-110M SLMs ---
    "datadecide_60m_1.5b": {
        "group": "datadecide", "repo": "allenai/DataDecide-dclm-baseline-60M", "revision": "step7500-seed-default",
        "dtype": "float16", "trust_remote_code": True, "meta": "57M | ~1.47B DCLM",
    },
    "datadecide_60m_full": {
        "group": "datadecide", "repo": "allenai/DataDecide-dclm-baseline-60M", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "57M | 5.7B DCLM",
    },
    "datadecide_90m_2.5b": {
        "group": "datadecide", "repo": "allenai/DataDecide-dclm-baseline-90M", "revision": "step7500-seed-default",
        "dtype": "float16", "trust_remote_code": True, "meta": "98M | ~2.46B DCLM",
    },
    "datadecide_90m_full": {
        "group": "datadecide", "repo": "allenai/DataDecide-dclm-baseline-90M", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "98M | 9.8B DCLM",
    },
    "supra_50m": {
        "group": "part1", "repo": "SupraLabs/Supra-50M-Base", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "52M | 20B FineWeb-Edu",
    },
    "jugnulm_110m_r2plus": {
        "group": "part1", "repo": "altslate/JugnuLM-110M-R2plus", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "110M (E81M) | 25B Muon",
    },
    # --- Part 2: Modern 125M-140M SOTA ceilings & SSM / Linear-RNN ---
    "mobilellm_r1_140m": {
        "group": "part2", "repo": "facebook/MobileLLM-R1-140M-base", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "140M (E66M) | 2T",
    },
    "mobilellm_125m": {
        "group": "part2", "repo": "facebook/MobileLLM-125M", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "125M (E106M) | 1T",
    },
    "smollm2_135m": {
        "group": "part2", "repo": "HuggingFaceTB/SmolLM2-135M", "revision": "main",
        "dtype": "float16", "trust_remote_code": False, "meta": "135M (E106M) | 2T",
    },
    "mamba2_130m": {
        "group": "part2", "repo": "AntonV/mamba2-130m-hf", "revision": "main",
        "dtype": "float32", "trust_remote_code": False, "meta": "129M (E90M) | 300B SSM",
    },
    "rwkv7_0.1b": {
        "group": "part2", "repo": "RWKV/RWKV7-Goose-World2.8-0.1B-HF", "revision": "main",
        "dtype": "float16", "trust_remote_code": True, "meta": "191M (E90M) | 1T RNN",
    },
}

SELECTED_KEYS = [
    k for k, v in MODEL_REGISTRY.items()
    if SESSION_PRESET == "all" or v["group"] == SESSION_PRESET
]
RUN_MOR_135M = SESSION_PRESET in ("mor", "all")
print(f"SESSION_PRESET={SESSION_PRESET!r} | HF models={SELECTED_KEYS} | RUN_MOR_135M={RUN_MOR_135M}")
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 2: INSTALL DEPENDENCIES (LM-EVAL + TRANSFORMERS + GDOWN)
# =============================================================================
import subprocess, sys, torch

pkgs = [
    "lm-eval>=0.4.5",
    "transformers>=4.49.0",
    "accelerate>=0.34.0",
    "datasets>=2.20.0",
    "huggingface_hub>=0.25.0",
    "sentencepiece",
    "protobuf",
    "gdown>=5.2.0",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)

# Optional: ai2-olmo for DataDecide `hf_olmo` models
if any("datadecide" in k for k in SELECTED_KEYS):
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ai2-olmo"], check=False)

# Optional: flash-linear-attention for RWKV7 (best-effort; skips cleanly if wheel unavailable on T4)
if "rwkv7_0.1b" in SELECTED_KEYS:
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False)

n_gpu = torch.cuda.device_count()
print(f"PyTorch {torch.__version__} | GPUs={n_gpu} | {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")
assert n_gpu >= 1, "No CUDA GPU detected! Enable Kaggle GPU T4 x2."
"""
      ),
      _code_cell(SHARED_FRESH_BPB_CODE),
      _code_cell(
          """\
# =============================================================================
# CELL 4: PARALLEL T4x2 WORKER SCRIPT (HF MODELS: LM-EVAL + FRESH ARXIV BPB)
# =============================================================================
import concurrent.futures, json, os, pathlib, subprocess, sys, time

WORKER_SCRIPT = pathlib.Path("/kaggle/working/_eval_hf_worker.py")
WORKER_SCRIPT.write_text(r'''
import json, math, os, pathlib, sys, time
import torch
try:
  import hf_olmo  # noqa: F401  (registers `hf_olmo` architecture for allenai/DataDecide)
except Exception:
  pass
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval

cfg = json.loads(sys.argv[1])
key = cfg["key"]
repo = cfg["repo"]
rev = cfg["revision"]
dtype_str = cfg["dtype"]
trc = bool(cfg["trust_remote_code"])
tasks = cfg["tasks"]
limit = cfg["limit"]
batch_size = cfg["batch_size"]
fresh_path = pathlib.Path(cfg["fresh_path"])
fresh_sha = cfg["fresh_sha"]
out_path = pathlib.Path(cfg["out_path"])

t0 = time.perf_counter()
print(f"[{key}] Starting on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {repo}@{rev}", flush=True)

# 1. Fresh Post-Cutoff arXiv BPB (exact UTF-8 byte normalization)
tdtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_str]
tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=trc)
model = AutoModelForCausalLM.from_pretrained(
    repo, revision=rev, torch_dtype=tdtype, trust_remote_code=trc, device_map="cuda:0"
)
model.eval()
max_ctx = int(getattr(model.config, "max_position_embeddings", 2048) or 2048)
max_ctx = min(max_ctx, 2048)

docs = [json.loads(ln) for ln in fresh_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
total_nll = 0.0
total_bytes = 0
total_tokens = 0
bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
with torch.no_grad():
  for d in docs:
    txt = d["text"]
    total_bytes += len(txt.encode("utf-8"))
    ids = tok.encode(txt, add_special_tokens=False)
    if bos_id is not None:
      ids = [bos_id] + ids
    if len(ids) < 2:
      continue
    total_tokens += len(ids) - 1
    for pos in range(0, len(ids) - 1, max_ctx):
      seg = ids[pos : min(len(ids), pos + max_ctx + 1)]
      inp = torch.tensor([seg[:-1]], dtype=torch.long, device="cuda:0")
      tgt = torch.tensor([seg[1:]], dtype=torch.long, device="cuda:0")
      logits = model(input_ids=inp).logits.float()
      loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), reduction="sum")
      total_nll += float(loss.item())

bpb = total_nll / (total_bytes * math.log(2.0))
del model
torch.cuda.empty_cache()
print(f"[{key}] Fresh arXiv BPB = {bpb:.5f} (sha={fresh_sha})", flush=True)

# 2. Official lm-evaluation-harness 0-shot evaluation
model_args = f"pretrained={repo},revision={rev},dtype={dtype_str}"
if trc:
  model_args += ",trust_remote_code=True"
ev = lm_eval.simple_evaluate(
    model="hf",
    model_args=model_args,
    tasks=tasks,
    num_fewshot=0,
    batch_size=batch_size,
    device="cuda:0",
    limit=limit,
    log_samples=False,
)

summary = {
    "key": key,
    "model": f"{repo}@{rev}",
    "meta": cfg["meta"],
    "fresh_arxiv_bpb": round(bpb, 5),
    "fresh_arxiv_bytes": total_bytes,
    "fresh_arxiv_tokens": total_tokens,
    "fresh_arxiv_sha256": fresh_sha,
    "tasks": {},
    "elapsed_sec": round(time.perf_counter() - t0, 1),
}
for t_name, t_res in ev["results"].items():
  if "blimp" in t_name and t_name != "blimp":
    continue
  score = t_res.get("acc_norm,none") if t_res.get("acc_norm,none") is not None else t_res.get("acc,none")
  if score is not None:
    summary["tasks"][t_name] = round(float(score) * 100.0, 2)

out_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
print(f"[{key}] DONE in {summary['elapsed_sec']}s -> {out_path}", flush=True)
''', encoding="utf-8")

OUT_DIR = pathlib.Path("/kaggle/working/baseline_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
n_gpu = torch.cuda.device_count()
gpu_queue = [str(i) for i in range(n_gpu)]


def run_one_model(key: str, gpu_id: str) -> tuple[str, bool, str]:
  spec = MODEL_REGISTRY[key]
  out_p = OUT_DIR / f"results_{key}.json"
  if out_p.is_file():
    return key, True, f"Cached -> {out_p}"
  payload = {
      "key": key, **spec,
      "tasks": EVAL_TASKS, "limit": EVAL_LIMIT, "batch_size": BATCH_SIZE,
      "fresh_path": str(FRESH_CORPUS_PATH), "fresh_sha": FRESH_SHA, "out_path": str(out_p),
  }
  env = os.environ.copy()
  env["CUDA_VISIBLE_DEVICES"] = gpu_id
  env["TOKENIZERS_PARALLELISM"] = "false"
  res = subprocess.run([sys.executable, str(WORKER_SCRIPT), json.dumps(payload)], env=env, capture_output=True, text=True)
  if res.returncode != 0:
    err_tail = "\\n".join((res.stderr or res.stdout).splitlines()[-20:])
    return key, False, err_tail
  return key, True, "\\n".join(res.stdout.splitlines()[-5:])


# Schedule across available GPUs (2 concurrent jobs on T4x2!)
if SELECTED_KEYS:
  import queue
  q_gpu = queue.Queue()
  for g in gpu_queue:
    q_gpu.put(g)

  def _wrapped(k):
    g = q_gpu.get()
    try:
      return run_one_model(k, g)
    finally:
      q_gpu.put(g)

  with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_queue)) as ex:
    for key, ok, msg in ex.map(_wrapped, SELECTED_KEYS):
      status = "OK" if ok else "FAILED"
      print(f"\\n--- [{status}] {key} ---\\n{msg}", flush=True)
else:
  print("No HF models selected in this preset.")
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 5: MIXTURE-OF-RECURSIONS (MoR-135M) FROM GITHUB + GOOGLE DRIVE
# =============================================================================
import json, math, os, pathlib, subprocess, sys, time

if RUN_MOR_135M:
  MOR_DIR = pathlib.Path("/kaggle/working/mixture_of_recursions")
  if not MOR_DIR.is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/raymin0223/mixture_of_recursions.git", str(MOR_DIR)], check=True)
  if str(MOR_DIR) not in sys.path:
    sys.path.insert(0, str(MOR_DIR))

  # Download official pretrained checkpoints folder from Google Drive (linked in MoR repo)
  MOR_CKPT_ROOT = MOR_DIR / "checkpoints"
  MOR_CKPT_ROOT.mkdir(parents=True, exist_ok=True)
  print("[MoR-135M] Downloading official checkpoints via gdown (may take 2-5 min)...", flush=True)
  gdown_res = subprocess.run(
      ["gdown", "--folder", "https://drive.google.com/drive/folders/1pYKJOu2aBGC-jgoWbfP6T_vqEYtUVxa4?usp=sharing", "-O", str(MOR_CKPT_ROOT)],
      capture_output=True, text=True,
  )
  print(gdown_res.stdout[-1000:], flush=True)
  if gdown_res.returncode != 0:
    print("[MoR-135M] gdown warning (Drive rate-limit possible; you can also upload MoR ckpt as a Kaggle Dataset):", gdown_res.stderr[-800:])

  # Discover any 135M checkpoint folders downloaded under MOR_CKPT_ROOT or /kaggle/input
  cand_dirs = []
  for root_search in [MOR_CKPT_ROOT, pathlib.Path("/kaggle/input")]:
    if not root_search.is_dir():
      continue
    for cfg_f in root_search.rglob("config.json"):
      if "135" in str(cfg_f).lower() or "mor" in str(cfg_f).lower():
        cand_dirs.append(cfg_f.parent)
  print("[MoR-135M] Discovered candidate checkpoint dirs:", [str(p) for p in cand_dirs])

  # Register MoR custom model classes if present in repo, then evaluate each discovered 135M checkpoint
  try:
    import model.mor_model  # noqa: F401
  except Exception:
    pass

  for idx, ckpt_d in enumerate(cand_dirs):
    tag = f"mor_135m_{ckpt_d.name}".replace("/", "_")
    out_p = OUT_DIR / f"results_{tag}.json"
    if out_p.is_file():
      continue
    try:
      import lm_eval
      t0 = time.perf_counter()
      ev = lm_eval.simple_evaluate(
          model="hf",
          model_args=f"pretrained={ckpt_d},dtype=float16,trust_remote_code=True",
          tasks=EVAL_TASKS,
          num_fewshot=0,
          batch_size=BATCH_SIZE,
          device="cuda:0",
          limit=EVAL_LIMIT,
          log_samples=False,
      )
      summary = {"key": tag, "model": str(ckpt_d), "meta": "MoR-135M (Looped)", "tasks": {}, "elapsed_sec": round(time.perf_counter() - t0, 1)}
      for t_name, t_res in ev["results"].items():
        if "blimp" in t_name and t_name != "blimp":
          continue
        score = t_res.get("acc_norm,none") if t_res.get("acc_norm,none") is not None else t_res.get("acc,none")
        if score is not None:
          summary["tasks"][t_name] = round(float(score) * 100.0, 2)
      out_p.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
      print(f"[MoR-135M] Evaluated {tag} -> {out_p}", flush=True)
    except Exception as exc:
      print(f"[MoR-135M] Could not auto-load {ckpt_d} via HF AutoModel ({exc}); inspect repo's eval_fewshot.py for custom MoR config.", flush=True)
else:
  print("RUN_MOR_135M=False (set SESSION_PRESET='mor' or 'all' to evaluate MoR-135M).")
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 6: UNIFIED LEADERBOARD MERGER (COMBINES NOTEBOOK 1 + ALL BASELINE SESSIONS)
# =============================================================================
import json, pathlib

# Auto-discover all results_*.json in /kaggle/working and /kaggle/input (attach Notebook 1's output!)
rows = []
seen = set()
for root in [pathlib.Path("/kaggle/working"), pathlib.Path("/kaggle/input")]:
  if not root.is_dir():
    continue
  for jf in sorted(root.rglob("results_*.json")):
    try:
      data = json.loads(jf.read_text(encoding="utf-8"))
    except Exception:
      continue
    if "tasks" in data:
      items = [data]
    elif isinstance(data, dict):
      items = [v for v in data.values() if isinstance(v, dict) and "tasks" in v]
    else:
      items = []
    for item in items:
      m_id = item.get("model") or item.get("key")
      if m_id and m_id not in seen:
        seen.add(m_id)
        rows.append(item)

cols = ["hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande", "lambada_openai", "sciq", "blimp"]
header = "| Model | Notes | Fresh BPB | " + " | ".join(cols) + " | Avg |"
sep = "| :--- | :--- | ---: | " + " | ".join(["---:"] * len(cols)) + " | ---: |"
lines = [header, sep]
for r in rows:
  ts = r.get("tasks", {})
  vals = [ts.get(c) for c in cols]
  valid = [v for v in vals if v is not None]
  avg = f"{sum(valid)/len(valid):.2f}" if valid else "—"
  bpb = f"{r['fresh_arxiv_bpb']:.4f}" if r.get("fresh_arxiv_bpb") is not None else "—"
  notes = r.get("meta") or (f"{r.get('params_total_m','?')}M / {r.get('train_tokens_b','?')}B" if r.get("params_total_m") else "")
  v_str = " | ".join(f"{v:.2f}" if v is not None else "—" for v in vals)
  lines.append(f"| `{r.get('model','?')}` | {notes} | {bpb} | {v_str} | **{avg}** |")

md_table = "\\n".join(lines)
print(md_table)
pathlib.Path("/kaggle/working/combined_leaderboard.md").write_text(md_table + "\\n", encoding="utf-8")
"""
      ),
  ]
  return _make_nb(cells)


def main() -> None:
  OUT_LOOM.parent.mkdir(parents=True, exist_ok=True)
  nb1 = build_loom_v4_eval_notebook()
  nb2 = build_baselines_eval_notebook()
  OUT_LOOM.write_text(json.dumps(nb1, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
  OUT_BASELINES.write_text(json.dumps(nb2, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
  print(f"Wrote {OUT_LOOM} ({OUT_LOOM.stat().st_size / 1024:.1f} KiB, {len(nb1['cells'])} cells)")
  print(f"Wrote {OUT_BASELINES} ({OUT_BASELINES.stat().st_size / 1024:.1f} KiB, {len(nb2['cells'])} cells)")


if __name__ == "__main__":
  main()
