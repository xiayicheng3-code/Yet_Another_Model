"""Build the self-contained Kaggle Loom-YAM v2 Causal Depth & Parallelization Probe Notebook.

Kept strictly separate from `yam_loom_v2_probe_kaggle.ipynb` for clean experiment bookkeeping.
Directly tests the "deep serial composition vs. wider parallel effective layer" hypothesis on
a trained Loom-YAM v2 checkpoint (`step_006000`) via exact causal interventions:
  1. Split-Stream `Attn0 || Attn1` Parallelization (all blocks + per-block):
     - `freeze_M`: `Attn1` sees pre-`Attn0` matrix stream `M` (live `x`) -> isolates `M`-stream chaining.
     - `freeze_x`: `Attn1` sees pre-`Attn0` control stream `x` (live `M`) -> tests hidden `x`-stream chaining.
     - `freeze_both`: true parallel `Attn0 || Attn1` (both read pre-`Attn0` `(x, M)`, sum deltas).
  2. Positive Control — `Mamba || Attn0` Parallelization (`freeze_M`, `freeze_x`, `freeze_both`):
     - Tests whether `Mamba -> Attn0` breaks much harder than `Attn0 -> Attn1`, causally verifying
       the observational `mread_attr_full` prediction.
  3. Adjacent Order Commutativity — `Attn0 <-> Attn1` Swap (all blocks + optional per-block):
     - Executes `Attn1` before `Attn0` (each with its own KV cache) to test commutativity.
  4. Per-Layer State Rotation (`cos(x_{l-1}, x_l)`, `cos(M_{l-1}, M_l)` & degrees) across all 18 layers.

Uses a single dynamic-mask XLA compilation for all parallelization modes (zero recompiles across
20+ counterfactuals) plus one `lax.cond` compilation for swaps, and reuses the fast sequential
64 MiB FUSE pre-gather + float16 RAM cache from `build_loom_v2_probe_notebook.py`.

Usage:
  python scripts/build_loom_v2_causal_depth_probe_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

from build_loom_v2_probe_notebook import (
    CELL_02_ENV,
    CELL_08_LOAD_DONOR_AND_CKPT,
    CELL_09_SINGLE_DOC_BPB_AND_ABLATIONS,
    YAM_DIR,
    _code_cell,
    _md_cell,
    _strip_yam_imports,
)

_SINGLE_DOC_COLLECTOR_SRC = (
    CELL_09_SINGLE_DOC_BPB_AND_ABLATIONS.split("\neval_splits = _collect_heldout_single_doc_splits", 1)[0]
    .split("# =============================================================================\n", 2)[-1]
    .strip()
)


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v2_causal_depth_probe_kaggle.ipynb"


CELL_01_CONFIG = '''\
# =============================================================================
# CELL 1: LOOM-YAM v2 CAUSAL DEPTH & PARALLELIZATION PROBE CONFIG (Edit ONLY here!)
# =============================================================================
# Standalone bookkeeping notebook (keeps `yam_loom_v2_probe_kaggle.ipynb` untouched).
# Runs on a FREE Kaggle GPU (T4x2 / P100 -> ~3-5 min), TPU v5e-8, or Kaggle CPU (~15-25 min).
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
TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)  # 12 physical -> 18 executed layers across 6 blocks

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

PROBE_DTYPE = "auto"

# --- 2. Checkpoint & Donor Discovery ---
CKPT_PATH = None
CKPT_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/checkpoints",
)
ALLOW_RANDOM_INIT_FALLBACK = False

DONOR_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/qwen4_donor_16k",
)
AUTO_SYNC_VOCAB_FROM_DONOR = True
PRELOAD_DONOR_TO_RAM = "auto"
GATHER_WORKERS = 0

# --- 3. Causal Depth Probe Sampling & Suite Controls ---
EVAL_SEQS_PER_DOMAIN = 8        # 8 x 4 = 32 single-doc seqs on GPU/TPU
PROBE_SEQS_PER_DOMAIN = 4       # Used for per-layer state-rotation cosines
EVAL_BATCH_SIZE = 4
CPU_FAST_AUTO_SCALE = True      # On CPU, auto-scale to 4/2 seqs/domain (~16 seqs, ~20k valid tok -> ~20 min)
RUN_PER_BLOCK_SPLIT_STREAMS = "auto"  # "auto" -> True on GPU/TPU, False on CPU (still runs all-blocks M/x/both + per-block both!)
RUN_PER_BLOCK_SWAPS = "auto"          # "auto" -> True on GPU/TPU, False on CPU (still runs all-blocks Attn0<->Attn1 swap!)
MIN_SINGLE_DOC_TOKENS = 512
EVAL_SHARD_SEED = 999_999       # Matches `yam_loom_v2_probe_kaggle.ipynb` held-out shards!
HF_TOKEN = None

DATA_MIX = [
    {"name": "climbmix",   "weight": 0.55, "stage2_weight": 0.20, "repo": "karpathy/climbmix-400b-shuffle", "config": None,             "split": "train", "text_field": "text"},
    {"name": "code",       "weight": 0.20, "stage2_weight": 0.30, "repo": "codeparrot/codeparrot-clean",     "config": None,             "split": "train", "text_field": "content"},
    {"name": "finemath",   "weight": 0.15, "stage2_weight": 0.30, "repo": "HuggingFaceTB/finemath",          "config": "finemath-3plus", "split": "train", "text_field": "text"},
    {"name": "cosmopedia", "weight": 0.10, "stage2_weight": 0.20, "repo": "HuggingFaceTB/smollm-corpus",     "config": "cosmopedia-v2",  "split": "train", "text_field": "text"},
]

OUT_DIR = "/kaggle/working/loom_v2_causal_depth_probe"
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
  RUN_PER_BLOCK_SPLIT_STREAMS = True
  RUN_PER_BLOCK_SWAPS = True
elif _active_preset == "full_400m":
  D_MODEL = 1024
  N_LAYERS = 12
  N_BLOCKS = 4
  LOOM_D_K = 32
  LOOM_CTRL_RANK = 512
  MAMBA3_D_STATE = 64
  MAMBA3_HEADDIM = 128
  N_HEADS = 16
  N_KV_HEADS = 4
  HEAD_DIM = 128
  D_FF = 3072
  TPA_RANK_K = 8
  TPA_RANK_V = 8
  EVAL_BATCH_SIZE = 2

print(
    f"[causal-depth-config] preset={_active_preset} | D={D_MODEL}, L_phys={N_LAYERS}, "
    f"sched={TRUNK_BLOCK_SCHEDULE}, d_k={LOOM_D_K}, d_h={HEAD_DIM}, T={SEQ_LEN}, W={CHUNK_SIZE} | "
    f"eval_seqs={EVAL_SEQS_PER_DOMAIN}/dom, batch={EVAL_BATCH_SIZE}"
)
'''


CELL_09_CAUSAL_DEPTH_PROBE = '''\
# =============================================================================
# CELL 9: CAUSAL DEPTH & PARALLELIZATION ENGINE (Split-Stream & Swap Counterfactuals)
# =============================================================================
# Every intervention runs through a SINGLE compiled dynamic-mask XLA chunk kernel
# (zero recompiles across 20+ parallelization modes!) + one `lax.cond` swap kernel.
# Exact parity against `LoomYAMModel.apply` is verified before any counterfactual runs.

import math
import time
from functools import partial
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
LN2 = math.log(2.0)

_is_cpu_backend = jax.default_backend() == "cpu"
_eff_eval_seqs = min(EVAL_SEQS_PER_DOMAIN, 4) if (CPU_FAST_AUTO_SCALE and _is_cpu_backend and not QUICK_TINY_TEST) else EVAL_SEQS_PER_DOMAIN
_eff_probe_seqs = min(PROBE_SEQS_PER_DOMAIN, 2) if (CPU_FAST_AUTO_SCALE and _is_cpu_backend and not QUICK_TINY_TEST) else PROBE_SEQS_PER_DOMAIN
_run_per_block_split = (not _is_cpu_backend) if RUN_PER_BLOCK_SPLIT_STREAMS == "auto" else bool(RUN_PER_BLOCK_SPLIT_STREAMS)
_run_per_block_swaps = (not _is_cpu_backend) if RUN_PER_BLOCK_SWAPS == "auto" else bool(RUN_PER_BLOCK_SWAPS)

print(
    f"[causal-depth] backend={jax.default_backend()} | eval_seqs={_eff_eval_seqs}/dom, "
    f"state_rot_seqs={_eff_probe_seqs}/dom | per_block_split={_run_per_block_split}, "
    f"per_block_swaps={_run_per_block_swaps}"
)

# Collect held-out single-doc splits and pre-gather donor embeddings once (sequential FUSE streaming!)
eval_splits = _collect_heldout_single_doc_splits(_eff_eval_seqs)
donor_bundle.pregather_eval_splits(
    eval_splits,
    want_donor_embed=model_cfg.donor_embed_dim > 0,
    want_engram=model_cfg.use_external_engram,
)

# --- Block & layer catalog ---
_sched = model_cfg.resolved_trunk_schedule
_lpb = model_cfg.layers_per_block
_attn_lpb = model_cfg.attn_layers_per_block
_n_exec_blocks = len(_sched) + model_cfg.n_coda_blocks
assert _attn_lpb == 2, f"Causal depth probe expects 2 Attn layers per block, got {_attn_lpb}"

BLOCK_LABELS: list[str] = []
_seen_pb: set[int] = set()
for _eb, _pb in enumerate(_sched):
  if _pb == 0:
    BLOCK_LABELS.append(f"B{_eb}(prelude.B0)")
  elif _pb in _seen_pb:
    BLOCK_LABELS.append(f"B{_eb}(p2.B{_pb})")
  else:
    BLOCK_LABELS.append(f"B{_eb}(p1.B{_pb})")
  _seen_pb.add(_pb)
for _cb in range(model_cfg.n_coda_blocks):
  BLOCK_LABELS.append(f"B{len(_sched) + _cb}(coda.B{model_cfg.n_write_blocks + _cb})")

LAYER_LABELS: list[str] = []
for _b_idx, _b_lbl in enumerate(BLOCK_LABELS):
  if model_cfg.use_mamba3_first_layer:
    LAYER_LABELS.append(f"L{len(LAYER_LABELS):02d}({_b_lbl}.Mamba)")
  for _ai in range(_attn_lpb):
    LAYER_LABELS.append(f"L{len(LAYER_LABELS):02d}({_b_lbl}.Attn{_ai})")

print("[causal-depth] Execution blocks:", BLOCK_LABELS)

# --- Reusable Flax module handles ---
_mamba_mod = LoomMamba3Layer(model_cfg, parent=None) if model_cfg.use_mamba3_first_layer else None
_attn_mod = LoomAttentionLayer(model_cfg, parent=None)
_tpa_mod = LoomTPAGlobalKVWriter(model_cfg, parent=None)
_ext_mod = ExternalEngramGate(model_cfg, parent=None) if model_cfg.use_external_engram else None


def _slice_idx(tree, idx: int):
  return jax.tree.map(lambda a: a[idx], tree)


def _attn_forward(lp, x_in, m_in, positions, c_arr, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l):
  return _attn_mod.apply(
      {"params": lp},
      x_in, m_in, positions, c_arr,
      kl_p, vl_p, ck_p, cv_p, kg_l, vg_l,
      method=LoomAttentionLayer.forward_chunk,
  )


def _run_block_parallel(
    x_c, m_c,
    mamba_p, attn0_p, attn1_p,
    m_prev, ms_prev,
    kl0_p, vl0_p, ck0_p, cv0_p, kg0_l, vg0_l,
    kl1_p, vl1_p, ck1_p, cv1_p, kg1_l, vg1_l,
    positions, c_arr,
    par_ma0_x_b, par_ma0_m_b, par_a01_x_b, par_a01_m_b,
    ext_p=None, e23_c=None, e2_c=None, ec_prev=None,
    eng_at_mamba: bool = False,
    eng_at_a0: bool = False,
    eng_at_a1: bool = False,
):
  """Run one 3-layer block with dynamic split-stream parallelization masks.

  Mathematical semantics (preserving total additive deltas, NOT dropping layers!):
    - If `par_ma0_x_b` (or `_m_b`) is True: `Attn0` reads pre-Mamba `x` (or `M`), then
      `Attn0`'s delta `(dx_0, dM_0)` is added to the post-Mamba stream `(x_post_m, M_post_m)`.
    - If `par_a01_x_b` (or `_m_b`) is True: `Attn1` reads `(x_cur - dx_0)` (or `M_cur - dM_0`),
      preserving any `ExternalEngram` delta that ran between `Attn0` and `Attn1`, then
      `Attn1`'s delta `(dx_1, dM_1)` is added back onto `(x_cur, M_cur)`.
    - When all 4 masks are False, this is algebraically and numerically identical to baseline.
  """
  next_ec = ec_prev

  # 1. Mamba-3 layer
  if eng_at_mamba and ext_p is not None:
    x_c, m_c, next_ec = _ext_mod.apply({"params": ext_p}, x_c, m_c, e23_c, e2_c, next_ec)
  x_pre_m, m_pre_m = x_c, m_c
  if mamba_p is not None:
    x_post_m, m_post_m, nm, nms = _mamba_mod.apply(
        {"params": mamba_p}, x_c, m_c, m_prev, ms_prev, method=LoomMamba3Layer.forward_chunk
    )
    dx_m = x_post_m - x_pre_m
    dM_m = m_post_m - m_pre_m
    x_c, m_c = x_post_m, m_post_m
  else:
    nm, nms = m_prev, ms_prev
    dx_m = jnp.zeros_like(x_c)
    dM_m = jnp.zeros_like(m_c)

  # 2. Attn0 layer
  if eng_at_a0 and ext_p is not None:
    x_c, m_c, next_ec = _ext_mod.apply({"params": ext_p}, x_c, m_c, e23_c, e2_c, next_ec)
  x_in_a0 = jnp.where(par_ma0_x_b, x_c - dx_m, x_c)
  m_in_a0 = jnp.where(par_ma0_m_b, m_c - dM_m, m_c)
  x_out_a0, m_out_a0, kl0_n, vl0_n, ck0_n, cv0_n = _attn_forward(
      attn0_p, x_in_a0, m_in_a0, positions, c_arr, kl0_p, vl0_p, ck0_p, cv0_p, kg0_l, vg0_l
  )
  dx_0 = x_out_a0 - x_in_a0
  dM_0 = m_out_a0 - m_in_a0
  x_c = x_c + dx_0
  m_c = m_c + dM_0

  # 3. Attn1 layer
  if eng_at_a1 and ext_p is not None:
    x_c, m_c, next_ec = _ext_mod.apply({"params": ext_p}, x_c, m_c, e23_c, e2_c, next_ec)
  x_in_a1 = jnp.where(par_a01_x_b, x_c - dx_0, x_c)
  m_in_a1 = jnp.where(par_a01_m_b, m_c - dM_0, m_c)
  x_out_a1, m_out_a1, kl1_n, vl1_n, ck1_n, cv1_n = _attn_forward(
      attn1_p, x_in_a1, m_in_a1, positions, c_arr, kl1_p, vl1_p, ck1_p, cv1_p, kg1_l, vg1_l
  )
  dx_1 = x_out_a1 - x_in_a1
  dM_1 = m_out_a1 - m_in_a1
  x_c = x_c + dx_1
  m_c = m_c + dM_1

  return x_c, m_c, nm, nms, kl0_n, vl0_n, ck0_n, cv0_n, kl1_n, vl1_n, ck1_n, cv1_n, next_ec


def _run_block_swap(
    x_c, m_c,
    mamba_p, attn0_p, attn1_p,
    m_prev, ms_prev,
    kl0_p, vl0_p, ck0_p, cv0_p, kg0_l, vg0_l,
    kl1_p, vl1_p, ck1_p, cv1_p, kg1_l, vg1_l,
    positions, c_arr,
    swap_a01_b,
    ext_p=None, e23_c=None, e2_c=None, ec_prev=None,
    eng_at_mamba: bool = False,
    eng_at_a0: bool = False,
    eng_at_a1: bool = False,
):
  """Run one 3-layer block, optionally swapping execution order `Attn1 -> Attn0` via `lax.cond`."""
  next_ec = ec_prev
  if eng_at_mamba and ext_p is not None:
    x_c, m_c, next_ec = _ext_mod.apply({"params": ext_p}, x_c, m_c, e23_c, e2_c, next_ec)
  if mamba_p is not None:
    x_c, m_c, nm, nms = _mamba_mod.apply(
        {"params": mamba_p}, x_c, m_c, m_prev, ms_prev, method=LoomMamba3Layer.forward_chunk
    )
  else:
    nm, nms = m_prev, ms_prev

  if eng_at_a0 and ext_p is not None:
    x_c, m_c, next_ec = _ext_mod.apply({"params": ext_p}, x_c, m_c, e23_c, e2_c, next_ec)

  def _normal(op):
    xc, mc, ec = op
    xc, mc, kl0_n, vl0_n, ck0_n, cv0_n = _attn_forward(
        attn0_p, xc, mc, positions, c_arr, kl0_p, vl0_p, ck0_p, cv0_p, kg0_l, vg0_l
    )
    if eng_at_a1 and ext_p is not None:
      xc, mc, ec = _ext_mod.apply({"params": ext_p}, xc, mc, e23_c, e2_c, ec)
    xc, mc, kl1_n, vl1_n, ck1_n, cv1_n = _attn_forward(
        attn1_p, xc, mc, positions, c_arr, kl1_p, vl1_p, ck1_p, cv1_p, kg1_l, vg1_l
    )
    return xc, mc, kl0_n, vl0_n, ck0_n, cv0_n, kl1_n, vl1_n, ck1_n, cv1_n, ec

  def _swapped(op):
    xc, mc, ec = op
    # Run Attn1 first (using Attn1's own weights & KV cache), then Attn0!
    xc, mc, kl1_n, vl1_n, ck1_n, cv1_n = _attn_forward(
        attn1_p, xc, mc, positions, c_arr, kl1_p, vl1_p, ck1_p, cv1_p, kg1_l, vg1_l
    )
    if eng_at_a1 and ext_p is not None:
      xc, mc, ec = _ext_mod.apply({"params": ext_p}, xc, mc, e23_c, e2_c, ec)
    xc, mc, kl0_n, vl0_n, ck0_n, cv0_n = _attn_forward(
        attn0_p, xc, mc, positions, c_arr, kl0_p, vl0_p, ck0_p, cv0_p, kg0_l, vg0_l
    )
    return xc, mc, kl0_n, vl0_n, ck0_n, cv0_n, kl1_n, vl1_n, ck1_n, cv1_n, ec

  x_c, m_c, kl0_n, vl0_n, ck0_n, cv0_n, kl1_n, vl1_n, ck1_n, cv1_n, next_ec = jax.lax.cond(
      swap_a01_b, _swapped, _normal, (x_c, m_c, next_ec)
  )
  return x_c, m_c, nm, nms, kl0_n, vl0_n, ck0_n, cv0_n, kl1_n, vl1_n, ck1_n, cv1_n, next_ec


def _embed_chunk(p_comp, ids_c, de_c):
  cfg = model_cfg
  bsz, w = ids_c.shape
  tok_e = p_comp["embed"]["embedding"][ids_c].astype(cfg.dtype)
  if cfg.donor_embed_dim > 0:
    de_n = rms_norm_with_scale(de_c.astype(cfg.dtype), p_comp["donor_embed_norm"]["scale"], eps=cfg.rms_norm_eps)
    tok_e = tok_e + jnp.einsum("bwd,df->bwf", de_n, p_comp["donor_embed_proj"]["kernel"].astype(cfg.dtype))
  m_c = jnp.einsum(
      "bwd,df->bwf", tok_e, p_comp["trunk"]["m_init_proj"]["kernel"].astype(cfg.dtype)
  ).reshape(bsz, w, cfg.loom_d_k, cfg.head_dim)
  return tok_e, m_c


def _head_nll(p_comp, x_c, y_c):
  cfg = model_cfg
  coda_p = p_comp["coda_and_head"]
  h_n = rms_norm_with_scale(x_c, coda_p["final_norm"]["scale"], eps=cfg.rms_norm_eps)
  lm_w = p_comp["embed"]["embedding"] if cfg.tie_embeddings else coda_p["lm_head"]["kernel"].T
  logits = jnp.einsum("bwd,vd->bwv", h_n.astype(jnp.float32), lm_w.astype(jnp.float32))
  log_probs = jax.nn.log_softmax(logits, axis=-1)
  return -jnp.take_along_axis(log_probs, y_c[..., None], axis=-1)[..., 0]


def _make_causal_chunk_fn(is_swap: bool):
  @partial(jax.jit, donate_argnums=(1,))
  def _jit_chunk(p_comp, state, ids_c, y_c, de_c, e23_c, c_arr, masks):
    bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms = state
    cfg = model_cfg
    bsz, w = ids_c.shape
    s0 = c_arr * w
    positions = s0 + jnp.arange(w, dtype=jnp.int32)
    sched = cfg.resolved_trunk_schedule
    lpb = cfg.layers_per_block
    attn_lpb = cfg.attn_layers_per_block
    n_ea = cfg.n_exec_write_attn_layers
    use_eg = cfg.use_external_engram and (cfg.external_engram_layer < cfg.n_exec_write_layers)

    e2_c = (
        e23_c[..., : cfg.external_engram_dim_2]
        if e23_c.shape[-1] >= cfg.external_engram_dim_2
        else jnp.zeros((bsz, w, cfg.external_engram_dim_2), dtype=cfg.dtype)
    )
    x_c, m_c = _embed_chunk(p_comp, ids_c, de_c)
    trunk_p = p_comp["trunk"]
    coda_p = p_comp["coda_and_head"]
    ext_p = trunk_p["ext_engram"] if use_eg else None

    next_ec = bnd.prev_engram_conv
    next_kl, next_vl, next_ck, next_cv = [], [], [], []
    next_m, next_ms = [], []

    for eb, phys_b in enumerate(sched):
      mamba_p = _slice_idx(trunk_p["mamba_layers"], phys_b) if cfg.use_mamba3_first_layer else None
      m_prev_eb = jax.tree.map(lambda a: a[:, eb], bnd.prev_mamba) if cfg.use_mamba3_first_layer else None
      ms_prev_eb = bnd.prev_m_shift[:, eb] if cfg.use_mamba3_first_layer else None
      ea0, ea1 = eb * attn_lpb, eb * attn_lpb + 1
      pa0, pa1 = phys_b * attn_lpb, phys_b * attn_lpb + 1
      l_m = eb * lpb
      l_a0 = l_m + (1 if cfg.use_mamba3_first_layer else 0)
      l_a1 = l_a0 + 1

      if not is_swap:
        par_ma0_x, par_ma0_m, par_a01_x, par_a01_m = masks
        x_c, m_c, nm, nms, kl0, vl0, ck0, cv0, kl1, vl1, ck1, cv1, next_ec = _run_block_parallel(
            x_c, m_c,
            mamba_p, _slice_idx(trunk_p["attn_layers"], pa0), _slice_idx(trunk_p["attn_layers"], pa1),
            m_prev_eb, ms_prev_eb,
            bnd.prev_loc_k[:, ea0], bnd.prev_loc_v[:, ea0], bnd.prev_conv_k[:, ea0], bnd.prev_conv_v[:, ea0], k_buf[:, ea0], v_buf[:, ea0],
            bnd.prev_loc_k[:, ea1], bnd.prev_loc_v[:, ea1], bnd.prev_conv_k[:, ea1], bnd.prev_conv_v[:, ea1], k_buf[:, ea1], v_buf[:, ea1],
            positions, c_arr,
            par_ma0_x[eb], par_ma0_m[eb], par_a01_x[eb], par_a01_m[eb],
            ext_p=ext_p, e23_c=e23_c, e2_c=e2_c, ec_prev=next_ec,
            eng_at_mamba=(use_eg and cfg.use_mamba3_first_layer and l_m == cfg.external_engram_layer),
            eng_at_a0=(use_eg and l_a0 == cfg.external_engram_layer),
            eng_at_a1=(use_eg and l_a1 == cfg.external_engram_layer),
        )
      else:
        swap_mask = masks
        x_c, m_c, nm, nms, kl0, vl0, ck0, cv0, kl1, vl1, ck1, cv1, next_ec = _run_block_swap(
            x_c, m_c,
            mamba_p, _slice_idx(trunk_p["attn_layers"], pa0), _slice_idx(trunk_p["attn_layers"], pa1),
            m_prev_eb, ms_prev_eb,
            bnd.prev_loc_k[:, ea0], bnd.prev_loc_v[:, ea0], bnd.prev_conv_k[:, ea0], bnd.prev_conv_v[:, ea0], k_buf[:, ea0], v_buf[:, ea0],
            bnd.prev_loc_k[:, ea1], bnd.prev_loc_v[:, ea1], bnd.prev_conv_k[:, ea1], bnd.prev_conv_v[:, ea1], k_buf[:, ea1], v_buf[:, ea1],
            positions, c_arr,
            swap_mask[eb],
            ext_p=ext_p, e23_c=e23_c, e2_c=e2_c, ec_prev=next_ec,
            eng_at_mamba=(use_eg and cfg.use_mamba3_first_layer and l_m == cfg.external_engram_layer),
            eng_at_a0=(use_eg and l_a0 == cfg.external_engram_layer),
            eng_at_a1=(use_eg and l_a1 == cfg.external_engram_layer),
        )
      if cfg.use_mamba3_first_layer:
        next_m.append(nm); next_ms.append(nms)
      next_kl.extend([kl0, kl1]); next_vl.extend([vl0, vl1])
      next_ck.extend([ck0, ck1]); next_cv.extend([cv0, cv1])

    (a_k, b_k, a_v, b_v), (next_cbk, next_cbv) = _tpa_mod.apply(
        {"params": trunk_p["tpa_kv"]}, x_c, m_c, positions, bnd.prev_glob_conv_bk, bnd.prev_glob_conv_bv
    )
    nk, nv = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
    k_buf = jax.lax.dynamic_update_slice(k_buf, nk, (0, 0, 0, s0, 0))
    v_buf = jax.lax.dynamic_update_slice(v_buf, nv, (0, 0, 0, s0, 0))

    bnd = LoomTrunkBoundary(
        prev_loc_k=jnp.stack(next_kl, axis=1),
        prev_loc_v=jnp.stack(next_vl, axis=1),
        prev_conv_k=jnp.stack(next_ck, axis=1),
        prev_conv_v=jnp.stack(next_cv, axis=1),
        prev_glob_conv_bk=next_cbk,
        prev_glob_conv_bv=next_cbv,
        prev_mamba=jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *next_m) if next_m else bnd.prev_mamba,
        prev_m_shift=jnp.stack(next_ms, axis=1) if next_ms else bnd.prev_m_shift,
        prev_engram_conv=next_ec,
    )

    if cfg.n_coda_layers > 0:
      c_kl, c_vl, c_ck, c_cv, c_m, c_ms = [], [], [], [], [], []
      for cb in range(cfg.n_coda_blocks):
        b_idx = len(sched) + cb
        cm_p = _slice_idx(coda_p["mamba_layers"], cb) if cfg.use_mamba3_first_layer else None
        cm_prev = jax.tree.map(lambda a: a[:, cb], coda_m) if cfg.use_mamba3_first_layer else None
        cms_prev = coda_ms[:, cb] if cfg.use_mamba3_first_layer else None
        ca0, ca1 = cb * attn_lpb, cb * attn_lpb + 1
        if not is_swap:
          par_ma0_x, par_ma0_m, par_a01_x, par_a01_m = masks
          x_c, m_c, nm_c, nms_c, kl0, vl0, ck0, cv0, kl1, vl1, ck1, cv1, _ = _run_block_parallel(
              x_c, m_c,
              cm_p, _slice_idx(coda_p["attn_layers"], ca0), _slice_idx(coda_p["attn_layers"], ca1),
              cm_prev, cms_prev,
              coda_kl[:, ca0], coda_vl[:, ca0], coda_ck[:, ca0], coda_cv[:, ca0], k_buf[:, n_ea + ca0], v_buf[:, n_ea + ca0],
              coda_kl[:, ca1], coda_vl[:, ca1], coda_ck[:, ca1], coda_cv[:, ca1], k_buf[:, n_ea + ca1], v_buf[:, n_ea + ca1],
              positions, c_arr,
              par_ma0_x[b_idx], par_ma0_m[b_idx], par_a01_x[b_idx], par_a01_m[b_idx],
          )
        else:
          swap_mask = masks
          x_c, m_c, nm_c, nms_c, kl0, vl0, ck0, cv0, kl1, vl1, ck1, cv1, _ = _run_block_swap(
              x_c, m_c,
              cm_p, _slice_idx(coda_p["attn_layers"], ca0), _slice_idx(coda_p["attn_layers"], ca1),
              cm_prev, cms_prev,
              coda_kl[:, ca0], coda_vl[:, ca0], coda_ck[:, ca0], coda_cv[:, ca0], k_buf[:, n_ea + ca0], v_buf[:, n_ea + ca0],
              coda_kl[:, ca1], coda_vl[:, ca1], coda_ck[:, ca1], coda_cv[:, ca1], k_buf[:, n_ea + ca1], v_buf[:, n_ea + ca1],
              positions, c_arr,
              swap_mask[b_idx],
          )
        if cfg.use_mamba3_first_layer:
          c_m.append(nm_c); c_ms.append(nms_c)
        c_kl.extend([kl0, kl1]); c_vl.extend([vl0, vl1])
        c_ck.extend([ck0, ck1]); c_cv.extend([cv0, cv1])
      coda_kl = jnp.stack(c_kl, axis=1); coda_vl = jnp.stack(c_vl, axis=1)
      coda_ck = jnp.stack(c_ck, axis=1); coda_cv = jnp.stack(c_cv, axis=1)
      if c_m:
        coda_m = jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *c_m)
        coda_ms = jnp.stack(c_ms, axis=1)

    t_nll = _head_nll(p_comp, x_c, y_c)
    return (bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms), t_nll

  return _jit_chunk


_jit_parallel_chunk = _make_causal_chunk_fn(is_swap=False)
_jit_swap_chunk = _make_causal_chunk_fn(is_swap=True)


def _init_chunk_state(bsz: int):
  cfg = model_cfg
  bnd = make_zero_loom_boundary(bsz, cfg)
  k_buf = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim), dtype=cfg.dtype)
  v_buf = jnp.zeros((bsz, cfg.n_exec_attn_layers, cfg.n_kv_heads, cfg.seq_len, cfg.head_dim), dtype=cfg.dtype)
  n_ca = cfg.n_coda_attn_layers
  coda_kl = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=cfg.dtype)
  coda_vl = jnp.zeros((bsz, n_ca, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=cfg.dtype)
  coda_ck = jnp.zeros((bsz, n_ca, max(cfg.kv_conv_kernel - 1, 0), cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype)
  coda_cv = jnp.zeros((bsz, n_ca, max(cfg.kv_conv_kernel - 1, 0), cfg.n_kv_heads, cfg.head_dim), dtype=cfg.dtype)
  if cfg.n_coda_layers > 0 and cfg.use_mamba3_first_layer:
    coda_m = make_zero_mamba3_state(bsz, cfg.n_coda_mamba_layers, cfg.to_mamba_yam_cfg())
    coda_ms = jnp.zeros((bsz, cfg.n_coda_blocks, cfg.loom_d_k, cfg.head_dim), dtype=cfg.dtype)
  else:
    coda_m = None
    coda_ms = None
  return (bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms)


def run_causal_forward(
    ids_np: np.ndarray,
    targets_np: np.ndarray,
    de_np: np.ndarray,
    e23_np: np.ndarray,
    spec: dict,
    valid_mask_np: np.ndarray | None = None,
) -> np.ndarray:
  cfg = model_cfg
  bsz, t_len = ids_np.shape
  w = cfg.chunk_size
  n_chunks = t_len // w
  state = _init_chunk_state(bsz)
  is_swap = spec["kind"] == "swap"
  if is_swap:
    masks = jnp.asarray(spec["swap_a01"], dtype=jnp.bool_)
    step_fn = _jit_swap_chunk
  else:
    masks = (
        jnp.asarray(spec["par_ma0_x"], dtype=jnp.bool_),
        jnp.asarray(spec["par_ma0_m"], dtype=jnp.bool_),
        jnp.asarray(spec["par_a01_x"], dtype=jnp.bool_),
        jnp.asarray(spec["par_a01_m"], dtype=jnp.bool_),
    )
    step_fn = _jit_parallel_chunk

  nll_out = np.zeros((bsz, t_len), dtype=np.float32)
  for c in range(n_chunks):
    s0, s1 = c * w, (c + 1) * w
    if valid_mask_np is not None and not np.any(valid_mask_np[:, s0:]):
      break
    state, t_nll = step_fn(
        params_compute, state,
        jnp.asarray(ids_np[:, s0:s1], dtype=jnp.int32),
        jnp.asarray(targets_np[:, s0:s1], dtype=jnp.int32),
        jnp.asarray(de_np[:, s0:s1], dtype=cfg.dtype),
        jnp.asarray(e23_np[:, s0:s1], dtype=cfg.dtype),
        jnp.int32(c),
        masks,
    )
    nll_out[:, s0:s1] = np.asarray(t_nll, dtype=np.float32)
  return nll_out


# --- Exact Parity Self-Check against LoomYAMModel.apply ---
_first_split = next(iter(eval_splits.values()))
_chk_n = min(2, _first_split.input_ids.shape[0])
_chk_ids = _first_split.input_ids[:_chk_n]
_chk_y = _first_split.targets[:_chk_n]
_chk_vm = _first_split.valid_mask[:_chk_n]
_chk_de = _first_split.donor_embeds[:_chk_n]
_chk_e23 = _first_split.engram_23[:_chk_n]


@jax.jit
def _jit_ref_nll(p_comp, ids_a, y_a, de_a, e23_a):
  logits = LoomYAMModel(model_cfg).apply(
      {"params": p_comp},
      ids_a,
      targets=None,
      engram_23=e23_a if model_cfg.use_external_engram else None,
      engram_2=(e23_a[..., : model_cfg.external_engram_dim_2] if model_cfg.use_external_engram else None),
      donor_embeds=(de_a if model_cfg.donor_embed_dim > 0 else None),
  )
  lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  return -jnp.take_along_axis(lp, y_a[..., None], axis=-1)[..., 0]


_ref_nll = np.asarray(
    _jit_ref_nll(
        params_compute,
        jnp.asarray(_chk_ids, dtype=jnp.int32),
        jnp.asarray(_chk_y, dtype=jnp.int32),
        jnp.asarray(_chk_de, dtype=model_cfg.dtype),
        jnp.asarray(_chk_e23, dtype=model_cfg.dtype),
    ),
    dtype=np.float32,
)
_z = [False] * _n_exec_blocks
_par0_nll = run_causal_forward(
    _chk_ids, _chk_y, _chk_de, _chk_e23,
    {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _z, "par_a01_m": _z},
    valid_mask_np=_chk_vm,
)
_swp0_nll = run_causal_forward(
    _chk_ids, _chk_y, _chk_de, _chk_e23,
    {"kind": "swap", "swap_a01": _z},
    valid_mask_np=_chk_vm,
)
_par_diff = float(np.max(np.abs(_ref_nll[_chk_vm] - _par0_nll[_chk_vm])))
_swp_diff = float(np.max(np.abs(_ref_nll[_chk_vm] - _swp0_nll[_chk_vm])))
_tol = 5e-2 if model_cfg.dtype == jnp.bfloat16 else 5e-4
print(f"[self-check] Causal engine parity vs LoomYAMModel.apply: parallel_id={_par_diff:.3e}, swap_id={_swp_diff:.3e} (tol={_tol:.1e})")
assert _par_diff <= _tol and _swp_diff <= _tol, f"Parity mismatch: par={_par_diff}, swp={_swp_diff}"


# --- Build Counterfactual Mode Suite ---
def _mask_all(val: bool) -> list[bool]:
  return [val] * _n_exec_blocks


def _mask_one(b: int) -> list[bool]:
  m = [False] * _n_exec_blocks
  m[b] = True
  return m


INTERVENTION_SPECS: list[tuple[str, str, dict]] = [
    ("baseline", "Exact serial baseline", {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _z, "par_a01_m": _z}),
    # 1. All-blocks split-stream Attn0 || Attn1
    ("all_a01_par_M",    "All blocks: Attn0||Attn1 (freeze M only, x serial)",    {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _z, "par_a01_m": _mask_all(True)}),
    ("all_a01_par_x",    "All blocks: Attn0||Attn1 (freeze x only, M serial)",    {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _mask_all(True), "par_a01_m": _z}),
    ("all_a01_par_both", "All blocks: Attn0||Attn1 (freeze BOTH x & M)",          {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _mask_all(True), "par_a01_m": _mask_all(True)}),
    # 2. Positive Control: All-blocks split-stream Mamba || Attn0
    ("all_ma0_par_M",    "Control all blocks: Mamba||Attn0 (freeze M only)",      {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _mask_all(True), "par_a01_x": _z, "par_a01_m": _z}),
    ("all_ma0_par_x",    "Control all blocks: Mamba||Attn0 (freeze x only)",      {"kind": "parallel", "par_ma0_x": _mask_all(True), "par_ma0_m": _z, "par_a01_x": _z, "par_a01_m": _z}),
    ("all_ma0_par_both", "Control all blocks: Mamba||Attn0 (freeze BOTH x & M)",  {"kind": "parallel", "par_ma0_x": _mask_all(True), "par_ma0_m": _mask_all(True), "par_a01_x": _z, "par_a01_m": _z}),
    # 3. Commutativity: All-blocks Attn0 <-> Attn1 Swap
    ("all_a01_swap",     "All blocks: Swap execution order Attn1 -> Attn0",       {"kind": "swap", "swap_a01": _mask_all(True)}),
]

# 4. Per-block interventions (identifies WHICH blocks collapsed to wide layers!)
for _b in range(_n_exec_blocks):
  _bl = BLOCK_LABELS[_b]
  INTERVENTION_SPECS.append((
      f"blk{_b}_a01_par_both", f"{_bl}: Attn0||Attn1 (BOTH)",
      {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _mask_one(_b), "par_a01_m": _mask_one(_b)},
  ))
  if _run_per_block_split:
    INTERVENTION_SPECS.append((
        f"blk{_b}_a01_par_M", f"{_bl}: Attn0||Attn1 (M only)",
        {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _z, "par_a01_m": _mask_one(_b)},
    ))
    INTERVENTION_SPECS.append((
        f"blk{_b}_a01_par_x", f"{_bl}: Attn0||Attn1 (x only)",
        {"kind": "parallel", "par_ma0_x": _z, "par_ma0_m": _z, "par_a01_x": _mask_one(_b), "par_a01_m": _z},
    ))
  INTERVENTION_SPECS.append((
      f"blk{_b}_ma0_par_both", f"{_bl}: Mamba||Attn0 (BOTH control)",
      {"kind": "parallel", "par_ma0_x": _mask_one(_b), "par_ma0_m": _mask_one(_b), "par_a01_x": _z, "par_a01_m": _z},
  ))
  if _run_per_block_swaps:
    INTERVENTION_SPECS.append((
        f"blk{_b}_a01_swap", f"{_bl}: Swap Attn1 -> Attn0",
        {"kind": "swap", "swap_a01": _mask_one(_b)},
    ))


def evaluate_intervention(mode_name: str, spec: dict) -> dict:
  t0 = time.perf_counter()
  w = model_cfg.chunk_size
  dom_res: dict[str, dict] = {}
  for dname, sp in eval_splits.items():
    n_seq, t_len = sp.input_ids.shape
    order = np.argsort(sp.valid_mask.sum(axis=1))
    nll_all = np.zeros((n_seq, t_len), dtype=np.float32)
    for start in range(0, n_seq, EVAL_BATCH_SIZE):
      idx = order[start : min(start + EVAL_BATCH_SIZE, n_seq)]
      nll_all[idx] = run_causal_forward(
          sp.input_ids[idx], sp.targets[idx],
          sp.donor_embeds[idx], sp.engram_23[idx],
          spec, valid_mask_np=sp.valid_mask[idx],
      )
    pos = np.arange(t_len)[None, :]
    m_all = sp.valid_mask
    m_lt = m_all & (pos < w)
    m_ge = m_all & (pos >= w)

    def _bpb(mask):
      b_sum = float(np.sum(np.where(mask, sp.target_bytes, 0)))
      if b_sum <= 0:
        return None
      return float(np.sum(np.where(mask, nll_all, 0.0))) / (b_sum * LN2)

    nats_all = float(np.sum(np.where(m_all, nll_all, 0.0))) / max(float(np.sum(m_all)), 1.0)
    dom_res[dname] = {
        "nats_all": nats_all,
        "bpb_all": _bpb(m_all),
        "bpb_lt_w": _bpb(m_lt),
        "bpb_ge_w": _bpb(m_ge),
        "valid_tokens": int(np.sum(m_all)),
    }
  macro_bpb = float(np.mean([v["bpb_all"] for v in dom_res.values()]))
  macro_nats = float(np.mean([v["nats_all"] for v in dom_res.values()]))
  macro_lt = float(np.mean([v["bpb_lt_w"] for v in dom_res.values() if v["bpb_lt_w"] is not None]))
  macro_ge = float(np.mean([v["bpb_ge_w"] for v in dom_res.values() if v["bpb_ge_w"] is not None]))
  return {
      "mode": mode_name,
      "elapsed_s": time.perf_counter() - t0,
      "domains": dom_res,
      "macro": {
          "nats_all": macro_nats,
          "bpb_all": macro_bpb,
          "bpb_lt_w": macro_lt,
          "bpb_ge_w": macro_ge,
      },
  }


causal_results: dict[str, dict] = {}
t_suite0 = time.perf_counter()
n_modes = len(INTERVENTION_SPECS)
print(f"\\n[causal-depth] Running {n_modes} counterfactual modes across {len(eval_splits)} domains...")
for m_i, (m_name, m_desc, m_spec) in enumerate(INTERVENTION_SPECS, start=1):
  res = evaluate_intervention(m_name, m_spec)
  res["description"] = m_desc
  causal_results[m_name] = res
  base_bpb = causal_results["baseline"]["macro"]["bpb_all"]
  d_bpb = res["macro"]["bpb_all"] - base_bpb
  elapsed_tot = time.perf_counter() - t_suite0
  eta = (elapsed_tot / m_i) * (n_modes - m_i)
  print(
      f"  [{m_i:2d}/{n_modes:2d}] {m_name:20s} | BPB={res['macro']['bpb_all']:.4f} (dBPB={d_bpb:+.4f}) "
      f"| <W:{res['macro']['bpb_lt_w']:.4f} >=W:{res['macro']['bpb_ge_w']:.4f} "
      f"| {res['elapsed_s']:.1f}s (ETA {eta/60:.1f}m)",
      flush=True,
  )


# --- Per-Layer State Rotation Diagnostics: cos(x_{l-1}, x_l) and cos(M_{l-1}, M_l) ---
@partial(jax.jit, donate_argnums=(1,))
def _jit_state_rotation_chunk(p_comp, state, ids_c, de_c, e23_c, c_arr):
  bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms = state
  cfg = model_cfg
  bsz, w = ids_c.shape
  s0 = c_arr * w
  positions = s0 + jnp.arange(w, dtype=jnp.int32)
  sched = cfg.resolved_trunk_schedule
  lpb = cfg.layers_per_block
  attn_lpb = cfg.attn_layers_per_block
  n_ea = cfg.n_exec_write_attn_layers
  use_eg = cfg.use_external_engram and (cfg.external_engram_layer < cfg.n_exec_write_layers)

  e2_c = (
      e23_c[..., : cfg.external_engram_dim_2]
      if e23_c.shape[-1] >= cfg.external_engram_dim_2
      else jnp.zeros((bsz, w, cfg.external_engram_dim_2), dtype=cfg.dtype)
  )
  x_c, m_c = _embed_chunk(p_comp, ids_c, de_c)
  trunk_p, coda_p = p_comp["trunk"], p_comp["coda_and_head"]
  next_ec = bnd.prev_engram_conv
  next_kl, next_vl, next_ck, next_cv, next_m, next_ms = [], [], [], [], [], []
  cos_x_list, cos_m_list = [], []

  def _cos_vec(a, b):
    af, bf = a.astype(jnp.float32), b.astype(jnp.float32)
    return jnp.sum(af * bf, axis=-1) / (jnp.linalg.norm(af, axis=-1) * jnp.linalg.norm(bf, axis=-1) + 1e-12)

  def _cos_mat(a, b):
    af = a.astype(jnp.float32).reshape(bsz, w, -1)
    bf = b.astype(jnp.float32).reshape(bsz, w, -1)
    return jnp.sum(af * bf, axis=-1) / (jnp.linalg.norm(af, axis=-1) * jnp.linalg.norm(bf, axis=-1) + 1e-12)

  for eb, phys_b in enumerate(sched):
    if cfg.use_mamba3_first_layer:
      l_m = eb * lpb
      if use_eg and l_m == cfg.external_engram_layer:
        x_c, m_c, next_ec = _ext_mod.apply({"params": trunk_p["ext_engram"]}, x_c, m_c, e23_c, e2_c, next_ec)
      xp, mp = x_c, m_c
      x_c, m_c, nm, nms = _mamba_mod.apply(
          {"params": _slice_idx(trunk_p["mamba_layers"], phys_b)},
          x_c, m_c, jax.tree.map(lambda a: a[:, eb], bnd.prev_mamba), bnd.prev_m_shift[:, eb],
          method=LoomMamba3Layer.forward_chunk,
      )
      cos_x_list.append(_cos_vec(xp, x_c)); cos_m_list.append(_cos_mat(mp, m_c))
      next_m.append(nm); next_ms.append(nms)
    for a_i in range(attn_lpb):
      ea_idx = eb * attn_lpb + a_i
      phys_a = phys_b * attn_lpb + a_i
      l_a = eb * lpb + (1 if cfg.use_mamba3_first_layer else 0) + a_i
      if use_eg and l_a == cfg.external_engram_layer:
        x_c, m_c, next_ec = _ext_mod.apply({"params": trunk_p["ext_engram"]}, x_c, m_c, e23_c, e2_c, next_ec)
      xp, mp = x_c, m_c
      x_c, m_c, kl_n, vl_n, ck_n, cv_n = _attn_forward(
          _slice_idx(trunk_p["attn_layers"], phys_a), x_c, m_c, positions, c_arr,
          bnd.prev_loc_k[:, ea_idx], bnd.prev_loc_v[:, ea_idx], bnd.prev_conv_k[:, ea_idx], bnd.prev_conv_v[:, ea_idx],
          k_buf[:, ea_idx], v_buf[:, ea_idx],
      )
      cos_x_list.append(_cos_vec(xp, x_c)); cos_m_list.append(_cos_mat(mp, m_c))
      next_kl.append(kl_n); next_vl.append(vl_n); next_ck.append(ck_n); next_cv.append(cv_n)

  (a_k, b_k, a_v, b_v), (next_cbk, next_cbv) = _tpa_mod.apply(
      {"params": trunk_p["tpa_kv"]}, x_c, m_c, positions, bnd.prev_glob_conv_bk, bnd.prev_glob_conv_bv
  )
  nk, nv = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)
  k_buf = jax.lax.dynamic_update_slice(k_buf, nk, (0, 0, 0, s0, 0))
  v_buf = jax.lax.dynamic_update_slice(v_buf, nv, (0, 0, 0, s0, 0))
  bnd = LoomTrunkBoundary(
      prev_loc_k=jnp.stack(next_kl, axis=1), prev_loc_v=jnp.stack(next_vl, axis=1),
      prev_conv_k=jnp.stack(next_ck, axis=1), prev_conv_v=jnp.stack(next_cv, axis=1),
      prev_glob_conv_bk=next_cbk, prev_glob_conv_bv=next_cbv,
      prev_mamba=jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *next_m) if next_m else bnd.prev_mamba,
      prev_m_shift=jnp.stack(next_ms, axis=1) if next_ms else bnd.prev_m_shift,
      prev_engram_conv=next_ec,
  )
  if cfg.n_coda_layers > 0:
    c_kl, c_vl, c_ck, c_cv, c_m, c_ms = [], [], [], [], [], []
    for cb in range(cfg.n_coda_blocks):
      if cfg.use_mamba3_first_layer:
        xp, mp = x_c, m_c
        x_c, m_c, nm_c, nms_c = _mamba_mod.apply(
            {"params": _slice_idx(coda_p["mamba_layers"], cb)},
            x_c, m_c, jax.tree.map(lambda a: a[:, cb], coda_m), coda_ms[:, cb],
            method=LoomMamba3Layer.forward_chunk,
        )
        cos_x_list.append(_cos_vec(xp, x_c)); cos_m_list.append(_cos_mat(mp, m_c))
        c_m.append(nm_c); c_ms.append(nms_c)
      for a_i in range(attn_lpb):
        ca_idx = cb * attn_lpb + a_i
        xp, mp = x_c, m_c
        x_c, m_c, kl_n, vl_n, ck_n, cv_n = _attn_forward(
            _slice_idx(coda_p["attn_layers"], ca_idx), x_c, m_c, positions, c_arr,
            coda_kl[:, ca_idx], coda_vl[:, ca_idx], coda_ck[:, ca_idx], coda_cv[:, ca_idx],
            k_buf[:, n_ea + ca_idx], v_buf[:, n_ea + ca_idx],
        )
        cos_x_list.append(_cos_vec(xp, x_c)); cos_m_list.append(_cos_mat(mp, m_c))
        c_kl.append(kl_n); c_vl.append(vl_n); c_ck.append(ck_n); c_cv.append(cv_n)
    coda_kl = jnp.stack(c_kl, axis=1); coda_vl = jnp.stack(c_vl, axis=1)
    coda_ck = jnp.stack(c_ck, axis=1); coda_cv = jnp.stack(c_cv, axis=1)
    if c_m:
      coda_m = jax.tree.map(lambda *xs: jnp.stack(xs, axis=1), *c_m)
      coda_ms = jnp.stack(c_ms, axis=1)

  return (bnd, k_buf, v_buf, coda_kl, coda_vl, coda_ck, coda_cv, coda_m, coda_ms), jnp.stack(cos_x_list, axis=0), jnp.stack(cos_m_list, axis=0)


n_exec_L = len(LAYER_LABELS)
rot_x_sum = np.zeros((n_exec_L,), dtype=np.float64)
rot_m_sum = np.zeros((n_exec_L,), dtype=np.float64)
rot_tok = 0.0
for dname, sp in eval_splits.items():
  n_use = min(_eff_probe_seqs, sp.input_ids.shape[0])
  w = model_cfg.chunk_size
  n_chunks = sp.input_ids.shape[1] // w
  state = _init_chunk_state(n_use)
  vm = sp.valid_mask[:n_use]
  for c in range(n_chunks):
    s0, s1 = c * w, (c + 1) * w
    if not np.any(vm[:, s0:]):
      break
    state, cx, cm = _jit_state_rotation_chunk(
        params_compute, state,
        jnp.asarray(sp.input_ids[:n_use, s0:s1], dtype=jnp.int32),
        jnp.asarray(sp.donor_embeds[:n_use, s0:s1], dtype=model_cfg.dtype),
        jnp.asarray(sp.engram_23[:n_use, s0:s1], dtype=model_cfg.dtype),
        jnp.int32(c),
    )
    vm_c = vm[:, s0:s1]
    n_v = float(np.sum(vm_c))
    if n_v > 0:
      rot_x_sum += np.sum(np.asarray(cx, dtype=np.float64)[:, vm_c], axis=-1)
      rot_m_sum += np.sum(np.asarray(cm, dtype=np.float64)[:, vm_c], axis=-1)
      rot_tok += n_v

state_rot_cos_x = rot_x_sum / max(rot_tok, 1.0)
state_rot_cos_m = rot_m_sum / max(rot_tok, 1.0)
state_rot_deg_x = np.degrees(np.arccos(np.clip(state_rot_cos_x, -1.0, 1.0)))
state_rot_deg_m = np.degrees(np.arccos(np.clip(state_rot_cos_m, -1.0, 1.0)))

print("\\n=== Per-Layer State Rotation cos(state_in, state_out) ===")
print(f"{'Layer':28s} | {'cos(x_in,x_out)':>15s} ({'deg':>5s}) | {'cos(M_in,M_out)':>15s} ({'deg':>5s})")
for i, lbl in enumerate(LAYER_LABELS):
  print(f"{lbl:28s} | {state_rot_cos_x[i]:15.4f} ({state_rot_deg_x[i]:5.1f}°) | {state_rot_cos_m[i]:15.4f} ({state_rot_deg_m[i]:5.1f}°)")
'''


CELL_10_PLOT_AND_EXPORT = '''\
# =============================================================================
# CELL 10: CAUSAL DEPTH SUMMARY TABLES, DASHBOARD PLOT & JSON EXPORT
# =============================================================================
import json
from pathlib import Path
import numpy as np

base_bpb = causal_results["baseline"]["macro"]["bpb_all"]

print("\\n=== TABLE 1: ALL-BLOCKS SPLIT-STREAM PARALLELIZATION & SWAP (Macro 4-Domain Δ BPB) ===")
print(f"{'Mode':20s} | {'Macro BPB':>9s} | {'Δ BPB':>8s} | {'climb':>7s} | {'code':>7s} | {'math':>7s} | {'cosmo':>7s} | Description")
print("-" * 116)
_headline_keys = [
    "baseline",
    "all_a01_par_M", "all_a01_par_x", "all_a01_par_both",
    "all_ma0_par_M", "all_ma0_par_x", "all_ma0_par_both",
    "all_a01_swap",
]
for k in _headline_keys:
  r = causal_results[k]
  doms = r["domains"]
  db = r["macro"]["bpb_all"] - base_bpb
  print(
      f"{k:20s} | {r['macro']['bpb_all']:9.4f} | {db:+8.4f} | "
      f"{doms['climbmix']['bpb_all']-causal_results['baseline']['domains']['climbmix']['bpb_all']:+7.4f} | "
      f"{doms['code']['bpb_all']-causal_results['baseline']['domains']['code']['bpb_all']:+7.4f} | "
      f"{doms['finemath']['bpb_all']-causal_results['baseline']['domains']['finemath']['bpb_all']:+7.4f} | "
      f"{doms['cosmopedia']['bpb_all']-causal_results['baseline']['domains']['cosmopedia']['bpb_all']:+7.4f} | "
      f"{r['description']}"
  )

print("\\n=== TABLE 2: PER-BLOCK CAUSAL SERIALITY (Attn0||Attn1 vs Mamba||Attn0 Control) ===")
print(f"{'Block':20s} | {'ΔBPB Attn0||Attn1':>17s} | {'ΔBPB Mamba||Attn0':>17s} | {'Ratio (M->A)/(A->A)':>19s} | {'Swap ΔBPB':>10s}")
print("-" * 96)
blk_a01_both, blk_ma0_both, blk_swap = [], [], []
for b in range(_n_exec_blocks):
  da = causal_results[f"blk{b}_a01_par_both"]["macro"]["bpb_all"] - base_bpb
  dm = causal_results[f"blk{b}_ma0_par_both"]["macro"]["bpb_all"] - base_bpb
  blk_a01_both.append(da)
  blk_ma0_both.append(dm)
  sw_k = f"blk{b}_a01_swap"
  dsw = (causal_results[sw_k]["macro"]["bpb_all"] - base_bpb) if sw_k in causal_results else float("nan")
  blk_swap.append(dsw)
  ratio = dm / max(abs(da), 1e-6)
  sw_str = f"{dsw:+10.4f}" if np.isfinite(dsw) else "       n/a"
  print(f"{BLOCK_LABELS[b]:20s} | {da:+17.4f} | {dm:+17.4f} | {ratio:18.2f}x | {sw_str}")

png_path = Path(OUT_DIR) / "loom_v2_causal_depth_dashboard.png"
try:
  import matplotlib.pyplot as plt

  # --- 3-Panel Diagnostic Figure ---
  fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

  # Panel 1: All-blocks split-stream comparison (Attn0||Attn1 vs Mamba||Attn0 vs Swap)
  ax = axes[0]
  labels_p1 = ["Attn0||Attn1\\n(M only)", "Attn0||Attn1\\n(x only)", "Attn0||Attn1\\n(BOTH)",
               "Mamba||Attn0\\n(M only)", "Mamba||Attn0\\n(x only)", "Mamba||Attn0\\n(BOTH)", "Attn0<->Attn1\\nSwap"]
  keys_p1 = ["all_a01_par_M", "all_a01_par_x", "all_a01_par_both",
             "all_ma0_par_M", "all_ma0_par_x", "all_ma0_par_both", "all_a01_swap"]
  vals_p1 = [causal_results[k]["macro"]["bpb_all"] - base_bpb for k in keys_p1]
  cols_p1 = ["#6baed6", "#3182bd", "#08519c", "#fdae6b", "#fd8d3c", "#d94801", "#756bb1"]
  bars = ax.bar(range(len(vals_p1)), vals_p1, color=cols_p1)
  ax.set_xticks(range(len(vals_p1)))
  ax.set_xticklabels(labels_p1, fontsize=8)
  ax.axhline(0.0, color="black", lw=0.8)
  ax.set_ylabel("Δ Macro BPB (higher = stronger serial dependence)")
  ax.set_title("All-Blocks Split-Stream Causal Seriality")
  for bar, v in zip(bars, vals_p1):
    ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.3f}", ha="center", va="bottom", fontsize=8)

  # Panel 2: Per-block Attn0||Attn1 vs Mamba||Attn0
  ax = axes[1]
  x_b = np.arange(_n_exec_blocks)
  w_b = 0.36
  ax.bar(x_b - w_b / 2, blk_a01_both, width=w_b, label="Attn0 || Attn1 (both)", color="#2171b5")
  ax.bar(x_b + w_b / 2, blk_ma0_both, width=w_b, label="Mamba || Attn0 (control)", color="#e6550d")
  ax.set_xticks(x_b)
  ax.set_xticklabels([lbl.replace("(", "\\n(") for lbl in BLOCK_LABELS], fontsize=8)
  ax.axhline(0.0, color="black", lw=0.8)
  ax.set_ylabel("Δ Macro BPB")
  ax.set_title("Per-Block: Stacked Attn vs Mamba->Attn")
  ax.legend(fontsize=8)

  # Panel 3: Per-layer state rotation angle (degrees) for x vs M
  ax = axes[2]
  lx = np.arange(n_exec_L)
  ax.plot(lx, state_rot_deg_x, marker="o", lw=1.8, label="x rotation (deg)", color="#1b9e77")
  ax.plot(lx, state_rot_deg_m, marker="s", lw=1.8, label="M rotation (deg)", color="#d95f02")
  ax.set_xticks(lx)
  ax.set_xticklabels([f"L{i:02d}" for i in range(n_exec_L)], fontsize=7, rotation=45)
  ax.set_ylabel("State Rotation Angle arccos(cos(in, out)) [deg]")
  ax.set_title("Per-Layer State Rotation (x vs M)")
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8)

  plt.tight_layout()
  plt.savefig(png_path, dpi=150, bbox_inches="tight")
  plt.show()
  print(f"\\n[export] Saved dashboard -> {png_path}")
except ImportError:
  print("\\n[plot] matplotlib not installed; skipping PNG dashboard.")

report = {
    "restored_step": int(restored_step),
    "restored_ckpt_path": str(restored_ckpt_path),
    "probe_dtype": str(model_cfg.dtype),
    "eval_seqs_per_domain": int(_eff_eval_seqs),
    "block_labels": BLOCK_LABELS,
    "layer_labels": LAYER_LABELS,
    "parity_check": {"parallel_id_max_abs_diff": _par_diff, "swap_id_max_abs_diff": _swp_diff},
    "causal_interventions": causal_results,
    "state_rotation": {
        "cos_x": state_rot_cos_x.tolist(),
        "cos_m": state_rot_cos_m.tolist(),
        "deg_x": state_rot_deg_x.tolist(),
        "deg_m": state_rot_deg_m.tolist(),
    },
}
json_path = Path(OUT_DIR) / "loom_v2_causal_depth_report.json"
json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"[export] Saved full report -> {json_path}")
'''


def build_loom_v2_causal_depth_probe_notebook() -> dict:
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
      _code_cell(CELL_01_CONFIG, "cell-01-causal-config"),
      _md_cell(
          "## Loom-YAM v2 — Causal Depth & Layer-Parallelization Probe\n\n"
          "Dedicated bookkeeping notebook (kept separate from `yam_loom_v2_probe_kaggle.ipynb`) testing whether "
          "stacked layers in **Loom-YAM v2** (`step_006000`) perform true **serial depth composition** or collapse "
          "into **wider parallel effective layers**:\n"
          "1. **Split-Stream `Attn0 || Attn1` Parallelization (`freeze M`, `freeze x`, `freeze BOTH`):** "
          "Isolates causal serial dependence through `M` vs. hidden chaining through `x` without dropping any layer's delta.\n"
          "2. **Positive Control (`Mamba || Attn0`):** Directly tests the observational `mread_attr_full` prediction that "
          "`Mamba -> Attn0` is far more serially coupled than `Attn0 -> Attn1`.\n"
          "3. **Order Commutativity (`Attn0 <-> Attn1` Swap) & Per-Layer State Rotation (`cos(state_in, state_out)`):** "
          "Measures commutativity and geometric rotation angle per layer across all 18 executed layers.",
          "cell-01b-causal-overview",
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
          "# CELL 5: Chunked Linear Cross-Entropy & Orbax Checkpoint Restore\n"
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
      _code_cell(_SINGLE_DOC_COLLECTOR_SRC + "\n\n" + CELL_09_CAUSAL_DEPTH_PROBE, "cell-09-causal-depth-probe"),
      _code_cell(CELL_10_PLOT_AND_EXPORT, "cell-10-plot-export"),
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
  nb = build_loom_v2_causal_depth_probe_notebook()
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v2 Causal Depth Probe notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
