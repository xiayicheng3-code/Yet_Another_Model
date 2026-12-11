"""Build the self-contained Kaggle TPU v5e-8 Loom-YAM v3 Training Notebook.

Architecture (default `small_100m` Kaggle TPU v5e-8 toy run):
  - 2-Layer Hybrid Trunk Blocks (`1 Mamba-3 + 1 Loom-Attn`, 50/50 split):
      * Prologue `B0` -> `ExternalEngramGate(@L02)` -> Looped Core `(B1, B2, B3) x K=4`
      * Pure YOCO Coda: `4` pure Global Cross-Attn layers (`B4, B5`, no Mamba-3, no local KV)
      * 12 physical layers -> **30 effective layers**!
  - Per-Pass Control Matrix (`loom_ctrl_rank = 128`, 1x v5e MXU tile) + Execution-Indexed
    Depth-Scaled Sandwich Norms (`FP32` `x` & `M` streams), initialized coupled to Pass 0
    per MiMiMo (`arXiv:2612.13385`).
  - Decoupled Local SWA-256 GQA (`H_kv = 2`) + 6-Group Global MQA (`H_kv_glob = 1` -> `3.00 KiB/tok` BF16,
    zero TPA, `2.0x` lower decode KV bandwidth!):
      * `g0..g3` (tapped at `exec_blk = 0, 3, 6, 9`): 1 dedicated MQA global cache per Trunk block `B0..B3`
      * `g4, g5` (both tapped at Trunk exit `exec_blk = 12`): tied 2-layer YOCO Coda groups (`(4, 4, 5, 5)`)
    Trunk layers keep per-pass local SWA-256 GQA (`chunk_size = 256`, `M = 8` chunks at `T = 2048`).
  - Exact 4-Point Document-Boundary Isolation (`eos_token_id` -> `doc_ids` + per-doc RoPE +
    Mamba-3 SSD/phase reset + `LoomMShift`/4-tap conv reset).
  - Section-6 Data Recipe & Sampler Hygiene: high-quality long raw-text mix (`FinePDFs-Edu`,
    `ClimbMix`, `StackV2-Edu`, `FineMath-4plus`, `Project Gutenberg`) + per-doc token cap +
    packed-window reservoir shuffle buffer + rolling `train_metrics.jsonl` inside `CKPT_DIR`.
  - Zero-config Qwen4 donor handoff (`qwen4_donor_manifest.json` under `/kaggle/input`),
    CPU-host NF4 Engram + FP16 `embed_tokens` (`0 GiB HBM`), SVD `lm_head` warm-start,
    `.jax_cache` persistence, Orbax `loom_yam_v3` auto-resume, and weekly TPU quota guard.

Usage:
  python scripts/build_loom_v3_train_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from scripts.build_loom_v2_train_notebook import (
    CELL_02_ENV,
    CELL_10_DONOR_AND_PREFETCH as _V2_CELL_10,
    _code_cell,
    _md_cell,
    _strip_yam_imports,
)

YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v3_train_kaggle_tpu_v5e8.ipynb"

_DONOR_BUNDLE_SRC = _V2_CELL_10.split("donor_bundle = DonorArtifactBundle.discover(")[0].rstrip()


CELL_01_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: LOOM-YAM v3 (K=4 LOOPED, 6-GROUP GLOBAL MQA + SWA GQA, YOCO CODA) CONFIG
# =============================================================================
# Toy-scale Kaggle TPU v5e-8 configuration (~90M params, 12 physical / 30 effective layers):
#   - 2-layer Trunk Blocks (1 Mamba-3 + 1 Loom-Attn): B0 Prologue -> Engram@L02 -> (B1,B2,B3) x 4
#   - 4 pure YOCO Global Cross-Attn Coda layers (B4, B5 — zero Mamba-3, zero local KV!)
#   - Decoupled Local SWA-256 GQA (`N_KV_HEADS=2`) + 6-Group Global MQA (`N_GLOBAL_KV_HEADS=1`, NO TPA!):
#       g0..g3 (tapped at exec 0,3,6,9) -> dedicated MQA cache per Trunk block B0..B3
#       g4, g5 (both tapped at Trunk exit exec 12) -> tied 2-layer YOCO Coda groups (4,4,5,5)
#       Exact same 3.00 KiB/tok BF16 (1.50 KiB/tok FP8) RAM at 2.0x lower long-context decode bandwidth!
#   - Matrix memory `LOOM_D_K=16` (4x d_model, exact vanilla LoomPythia d_k/H_q=2.0!) + per-pass untied
#     control matrices (`loom_ctrl_rank=128`, MiMiMo coupled init) + Depth-Scaled Sandwich Norm (FP32 x & M)
#     + Pre-MRead RMSNorm + 2*sigmoid RoPE scaler + Exact LSE Sink + One-sided ReLU XSA+
#   - Exact 4-Point Document-Boundary Isolation + Window Shuffle Buffer + Per-Doc Cap!

MODEL_PRESET = "small_100m"     # "small_100m" | "tiny" | "custom"
QUICK_TINY_TEST = False

# --- 1. Architecture (Loom-YAM v3) ---
VOCAB_SIZE = 16_384             # Pruned Qwen4 BPE output vocab (auto-synced to donor manifest if mounted)
SEQ_LEN = 2048                  # 8 chunks of CHUNK_SIZE = 256 (or 4 chunks of 512)
CHUNK_SIZE = 256

D_MODEL = 512
D_FF = 1792                     # 14 x 128 (0% TPU v5e padding; puts capacity in SwiGLU neurons instead of extra FFN_M_WRITES)

N_TRUNK_BLOCKS = 4              # B0 Prologue + B1, B2, B3 Looped Core (2 layers/block: Mamba-3 + Attn)
TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)  # K=4 loops -> 26 trunk + 4 Coda = 30 eff. layers!
N_CODA_LAYERS = 4               # 4 pure YOCO Global Cross-Attn layers (B4, B5)

# 6-Group Global MQA (H_kv_glob=1, NO TPA!): 3.00 KiB/tok BF16 (1.50 KiB/tok FP8), 2x faster decode!
N_GLOBAL_KV_GROUPS = 6
TRUNK_KV_GROUP_OF_BLOCK = (0, 1, 2, 3)
KV_WRITE_AFTER_EXEC_BLOCKS = (0, 3, 6, 9, 12, 12)  # Tap B0..B3 at Pass 0/1/2/3 + tied Coda groups g4,g5 at Trunk exit
CODA_KV_GROUP_OF_LAYER = (4, 4, 5, 5)              # Tied 2-layer YOCO Coda groups: (Coda0,1)->g4, (Coda2,3)->g5

LOOM_D_K = 16                   # Matrix memory M [B, W, 16, 128] FP32 (4x d_model; exact vanilla d_k/H_q=2.0)
LOOM_CTRL_RANK = 128            # Per-pass untied control bottleneck (exact 1x v5e MXU tile!)
LOOM_DYN_GATE_INIT_BIAS = -2.0
LOOM_MSHIFT_AT_BLOCK_START = True
COUPLE_LOOP_PASS_INIT = True    # MiMiMo from-scratch rule: couple Pass 1..K exec_ctrls to Pass 0 init!

MAMBA3_D_STATE = 64
MAMBA3_EXPAND = 2
MAMBA3_HEADDIM = 128
MAMBA3_NGROUPS = 1
MAMBA3_MIMO_RANK = 4
MAMBA3_ROPE_FRACTION = 0.5
MAMBA3_CHUNK_SIZE = 32
MAMBA3_OUTPROJ_NORM = True

N_HEADS = 8
N_KV_HEADS = 2                  # Local SWA-256 GQA-2 (constant O(256) cache -> free local syntax/copying)
N_GLOBAL_KV_HEADS = 1           # Global MQA-1 x 6 groups -> 3.00 KiB/tok BF16 (1.50 KiB/tok FP8) & 2x faster decode!
HEAD_DIM = 128
ROPE_FRACTION = 0.25
ROPE_THETA = 10_000.0
CODA_ROPE = True                # Trunk SWA & g0..g3 ALWAYS match 25% partial RoPE; toggle False for NoPE on YOCO Coda (g4,g5) only
ATTN_XSA_MODE = "xsa_relu"      # "none" | "xsa" (vanilla XSA) | "xsa_relu" (one-sided ReLU XSA+ preserving -v wipe-out)
KV_CONV_KERNEL = 4
KV_HOP_GAMMA = 1.0

FFN_M_WRITES = 4
FFN_ACT_CAP = 0.0

# External Qwen4 Donor Interfaces (fires ONCE right after Prologue B0 -> Layer 2!)
USE_EXTERNAL_ENGRAM = True
EXTERNAL_ENGRAM_AFTER_EXEC_BLOCK = 0
EXTERNAL_ENGRAM_DIM_23 = 2048
EXTERNAL_ENGRAM_DIM_2 = 1024
EXTERNAL_ENGRAM_M_WRITES = 4
EXTERNAL_ENGRAM_CONV_KERNEL = 4
DONOR_EMBED_DIM = 2048
TIE_EMBEDDINGS = False          # Untied so pruned 16k lm_head can use Qwen4 SVD-512 warm-start
WARMSTART_LM_HEAD_FROM_SVD = True

# 4-Point Document-Boundary Isolation (resets attention, RoPE, Mamba-3 SSM/phase, MShift & convs on <EOS>)
ENABLE_DOC_BOUNDARY_ISOLATION = True

DTYPE = "auto"

# --- 2. Training & Optimizer (Muon + AdamW) ---
# On TPU v5e-8 (8 chips): B/dev=4 x accum=4 = 128 seqs/step = 262,144 tok/step
# Use scripts/profile_loom_v3_step.py to check the compile-time per-chip buffer budget.
BATCH_PER_DEV = 4
GRAD_ACCUM = 4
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

# --- 3. Donor Discovery, Section-6 High-Quality Long Data Mix & Sampler Hygiene ---
DONOR_SEARCH_DIRS = (
    "/kaggle/input",
    "/kaggle/working/qwen4_donor_16k",
)
AUTO_SYNC_VOCAB_FROM_DONOR = True
PRELOAD_DONOR_TO_RAM = False    # Mmap the tables; opt into eager copies only with enough host RAM.

DATA_MODE = "auto"              # "auto" -> pretokenized if mounted else live "mix" (or "synthetic" in tiny)
PREFETCH_BATCHES = 2            # Queue compact token IDs; expand donor features only for the current step.
OVERTOK_WORKERS = 4
GATHER_WORKERS = 0
ENABLE_WSD_STAGE2_MIX = True
MAX_DOC_TOKENS = 16_384         # Cap giant boilerplate/minified files (random slice) to eliminate v2 loss spikes!
WINDOW_SHUFFLE_BUFFER = 512     # Reservoir shuffle buffer across packed windows before batching
HF_TOKEN = None

# Section-6 High-Quality + Long Raw-Text Small-Model Mix (replaces short cosmopedia & noisy codeparrot-clean!)
DATA_MIX = [
    {"name": "finepdfs_edu", "weight": 0.30, "stage2_weight": 0.35, "repo": "HuggingFaceFW/finepdfs_edu_100BT-shuffled", "config": None,             "split": "train", "text_field": "text"},
    {"name": "climbmix",     "weight": 0.25, "stage2_weight": 0.15, "repo": "karpathy/climbmix-400b-shuffle",            "config": None,             "split": "train", "text_field": "text"},
    {"name": "stackv2_edu",  "weight": 0.25, "stage2_weight": 0.25, "repo": "common-pile/stackv2_edu_filtered",          "config": None,             "split": "train", "text_field": "text"},
    {"name": "finemath",     "weight": 0.15, "stage2_weight": 0.20, "repo": "HuggingFaceTB/finemath",                    "config": "finemath-4plus", "split": "train", "text_field": "text"},
    {"name": "gutenberg",    "weight": 0.05, "stage2_weight": 0.05, "repo": "common-pile/project_gutenberg_filtered",    "config": None,             "split": "train", "text_field": "text"},
]

# --- 4. Logging, Rolling JSONL Metrics, Orbax Checkpointing, Quota Guard & Generation ---
LOG_EVERY = 10
EVAL_EVERY = 250
EVAL_STEPS = 10

CKPT_DIR = "/kaggle/working/checkpoints/loom_v3_k4_6mqa_16k"
CKPT_EVERY = 500
KEEP_LAST_N_CKPTS = 2
SAVE_FINAL_CKPT = True

RESUME_CKPT_PATH = None
AUTO_RESUME_LATEST = True
CKPT_SEARCH_DIRS = (
    "/kaggle/working/checkpoints",
    "/kaggle/input",
)
LOAD_WEIGHTS_ONLY = False

MAX_SESSION_MINUTES = 480.0
REMAINING_QUOTA_HOURS = None
QUOTA_SAFETY_MARGIN_HOURS = 1.0

RUN_GEN_SANITY_CHECK = True
GEN_PROMPTS = [
    "def fibonacci(n):\\n",
    "The recurrent transformer architecture ",
]
GEN_MAX_NEW_TOKENS = 32
AUTO_INSTALL_DEPS = True

# Apply scaling-ladder preset overrides
_VALID_PRESETS = ("tiny", "small_100m", "custom")
_active_preset = "tiny" if QUICK_TINY_TEST else MODEL_PRESET
if _active_preset not in _VALID_PRESETS:
  raise ValueError(f"Unknown MODEL_PRESET={_active_preset!r}; expected one of {_VALID_PRESETS}")
if _active_preset == "tiny":
  VOCAB_SIZE = 320
  SEQ_LEN = 32
  CHUNK_SIZE = 8
  D_MODEL = 64
  D_FF = 128
  LOOM_D_K = 8
  LOOM_CTRL_RANK = 32
  MAMBA3_D_STATE = 16
  MAMBA3_HEADDIM = 16
  MAMBA3_CHUNK_SIZE = 4
  N_HEADS = 4
  N_KV_HEADS = 2
  N_GLOBAL_KV_HEADS = 1
  HEAD_DIM = 16
  FFN_M_WRITES = 2
  EXTERNAL_ENGRAM_DIM_23 = 64
  EXTERNAL_ENGRAM_DIM_2 = 32
  EXTERNAL_ENGRAM_M_WRITES = 2
  DONOR_EMBED_DIM = 32
  BATCH_PER_DEV = 2
  GRAD_ACCUM = 1
  TOTAL_STEPS = 3
  WARMUP_STEPS = 1
  DECAY_STEPS = 1
  PREFETCH_BATCHES = 2
  OVERTOK_WORKERS = 1
  GATHER_WORKERS = 1
  WINDOW_SHUFFLE_BUFFER = 8
  LOG_EVERY = 1
  EVAL_EVERY = 2
  EVAL_STEPS = 2
  CKPT_EVERY = 0
  SAVE_FINAL_CKPT = False
  AUTO_RESUME_LATEST = False
  MAX_SESSION_MINUTES = None
  REMAINING_QUOTA_HOURS = None
  GEN_MAX_NEW_TOKENS = 8
'''


CELL_10_V3_DONOR_AND_PREFETCH = _DONOR_BUNDLE_SRC + '''


donor_bundle = DonorArtifactBundle.discover(DONOR_SEARCH_DIRS)
print("[donor]", donor_bundle.summary(), flush=True)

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
_eff_use_external_engram = bool(USE_EXTERNAL_ENGRAM and (donor_bundle.has_engram or not _use_donor_inputs))

# Resolve EOS token ID for 4-point Document-Boundary Isolation
if ENABLE_DOC_BOUNDARY_ISOLATION:
  if donor_bundle.over_tok is not None and donor_bundle.over_tok.small_eos_id is not None:
    _eff_eos_id: int | None = int(donor_bundle.over_tok.small_eos_id)
  else:
    _eff_eos_id = 0
else:
  _eff_eos_id = None

model_cfg = LoomYAMv3Config(
    vocab_size=_eff_vocab_size,
    seq_len=SEQ_LEN,
    chunk_size=CHUNK_SIZE,
    d_model=D_MODEL,
    d_ff=D_FF,
    n_trunk_blocks=N_TRUNK_BLOCKS,
    trunk_block_schedule=tuple(TRUNK_BLOCK_SCHEDULE),
    n_coda_layers=N_CODA_LAYERS,
    n_global_kv_groups=N_GLOBAL_KV_GROUPS,
    trunk_kv_group_of_block=tuple(TRUNK_KV_GROUP_OF_BLOCK),
    kv_write_after_exec_blocks=tuple(KV_WRITE_AFTER_EXEC_BLOCKS),
    coda_kv_group_of_layer=tuple(CODA_KV_GROUP_OF_LAYER),
    loom_d_k=LOOM_D_K,
    loom_ctrl_rank=LOOM_CTRL_RANK,
    loom_dyn_gate_init_bias=LOOM_DYN_GATE_INIT_BIAS,
    loom_mshift_at_block_start=LOOM_MSHIFT_AT_BLOCK_START,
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
    n_global_kv_heads=N_GLOBAL_KV_HEADS,
    head_dim=HEAD_DIM,
    rope_fraction=ROPE_FRACTION,
    rope_theta=ROPE_THETA,
    coda_rope=CODA_ROPE,
    attn_xsa_mode=ATTN_XSA_MODE,
    kv_conv_kernel=KV_CONV_KERNEL,
    kv_hop_gamma=KV_HOP_GAMMA,
    ffn_m_writes=FFN_M_WRITES,
    ffn_act_cap=FFN_ACT_CAP,
    use_external_engram=_eff_use_external_engram,
    external_engram_after_exec_block=EXTERNAL_ENGRAM_AFTER_EXEC_BLOCK,
    external_engram_dim_23=_eff_engram_23,
    external_engram_dim_2=_eff_engram_2,
    external_engram_m_writes=EXTERNAL_ENGRAM_M_WRITES,
    external_engram_conv_kernel=EXTERNAL_ENGRAM_CONV_KERNEL,
    donor_embed_dim=_eff_donor_embed_dim,
    eos_token_id=_eff_eos_id,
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

# Zero-RAM parameter & KV-cache audit
_dummy_model = LoomYAMv3Model(model_cfg)
_dummy_ids = jax.ShapeDtypeStruct((1, model_cfg.seq_len), jnp.int32)
_param_shapes = jax.eval_shape(_dummy_model.init, jax.random.PRNGKey(0), _dummy_ids)["params"]
_counts = count_v3_parameters(_param_shapes)
print("\\n=== Loom-YAM v3 Architecture Audit ===")
print(
    f"  Physical layers : {model_cfg.n_physical_layers} ({model_cfg.n_trunk_blocks}x2 trunk + {model_cfg.n_coda_layers} YOCO Coda) | "
    f"Effective layers: {model_cfg.n_exec_layers} (schedule={model_cfg.trunk_block_schedule})"
)
print(
    f"  Global MQA KV   : {model_cfg.n_global_kv_groups} groups x H_kv_glob={model_cfg.n_global_kv_heads} x d={model_cfg.head_dim} "
    f"-> {model_cfg.global_kv_bytes_per_token_bf16 / 1024:.2f} KiB/tok BF16 ({model_cfg.global_kv_bytes_per_token_bf16 / 2048:.2f} KiB/tok FP8) | "
    f"Local SWA GQA H_kv={model_cfg.n_kv_heads} | M=({model_cfg.loom_d_k}x{model_cfg.head_dim})"
)
print(
    f"  Chunk/Attn cfg  : chunk={model_cfg.chunk_size} ({model_cfg.n_chunks} chunks) | "
    f"coda_groups={model_cfg.coda_kv_group_of_layer} | xsa={model_cfg.attn_xsa_mode} | coda_rope={model_cfg.coda_rope}"
)
print(
    f"  Vocab: {model_cfg.vocab_size:,d} (tie={model_cfg.tie_embeddings}) | "
    f"doc_isolation_eos={model_cfg.eos_token_id} | donor_embed_dim={model_cfg.donor_embed_dim} | use_donor={_use_donor_inputs}"
)
for _k, _v in _counts.items():
  print(f"  {_k:22s}: {_v:>13,d} ({_v / 1e6:7.2f} M)")


# --- Background CPU Prefetch Loader with Per-Doc Cap & Window Reservoir Shuffle Buffer ---
class _SessionLimitReached(Exception):
  """Raised when the session/quota guard fires while waiting on data prefetch."""


class _PreTokSplitSampler:
  """Zero-copy memmapped sampler for pre-tokenized `(small_ids.u16, donor_u0/u1/u2.i32)` files."""

  def __init__(self, base_dir: Path, meta: dict[str, Any], seq_len: int, seed: int) -> None:
    n_tok = int(meta["n_tokens"])
    small_dt = np.uint16 if meta.get("small_dtype", "uint16") == "uint16" else np.int32
    self.small = np.memmap(base_dir / meta["small_ids"], dtype=small_dt, mode="r", shape=(n_tok,))
    self.u0 = np.memmap(base_dir / meta["donor_u0"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u1 = np.memmap(base_dir / meta["donor_u1"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u2 = np.memmap(base_dir / meta["donor_u2"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.seq_len = int(seq_len)
    self.max_start = n_tok - (self.seq_len + 1)
    if self.max_start <= 0:
      raise ValueError(f"Pre-tokenized split has {n_tok} tokens <= seq_len+1 ({self.seq_len + 1})")
    self.base_seed = int(seed)
    self.rng = np.random.default_rng(self.base_seed)

  def reset_for_step(self, start_step: int, n_seqs_per_step: int) -> None:
    """Fast-forward RNG to exact step `start_step` so resumed windows match an uninterrupted run."""
    self.rng = np.random.default_rng(self.base_seed)
    n_seqs = int(n_seqs_per_step)
    if start_step > 0 and n_seqs > 0:
      for _ in range(int(start_step)):
        self.rng.integers(0, self.max_start, size=n_seqs, dtype=np.int64)

  def sample_windows(self, n_seqs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts = self.rng.integers(0, self.max_start, size=n_seqs, dtype=np.int64)
    offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
    idx = starts[:, None] + offsets
    s_win = self.small[idx].astype(np.int32, copy=False)
    idx_in = idx[:, :-1]
    return s_win[:, :-1], s_win[:, 1:], self.u2[idx_in], self.u1[idx_in], self.u0[idx_in]


class _LiveOverTokStreamSamplerV3:
  """Streams weighted HF texts with per-doc token cap & packed-window reservoir shuffle buffer."""

  def __init__(
      self,
      data_mix: Sequence[dict[str, Any]],
      over_tok: OverTokenizer | None,
      vocab_size: int,
      seq_len: int,
      seed: int,
      num_workers: int = 4,
      stage2_start_step: int | None = None,
      max_doc_tokens: int = 16_384,
      shuffle_buffer_windows: int = 512,
      stream_seed_offset: int = 0,
      split_role: str = "all",
      val_hash_mod: int = 32,
  ) -> None:
    import datasets as _hf_datasets
    import zlib

    self.data_mix = list(data_mix)
    self.over_tok = over_tok
    self.vocab_size = int(vocab_size)
    self.seq_len = int(seq_len)
    self.num_workers = int(num_workers)
    self.stage2_start_step = stage2_start_step
    self.max_doc_tokens = int(max_doc_tokens)
    self.shuffle_buffer_windows = max(1, int(shuffle_buffer_windows))
    self.base_seed = int(seed)
    self._stream_seed_offset = int(stream_seed_offset)
    self.split_role = str(split_role)  # "train" | "val" | "all"
    self.val_hash_mod = max(2, int(val_hash_mod))
    self._crc32 = zlib.crc32
    self.rng = np.random.default_rng(self.base_seed + self._stream_seed_offset)

    w1 = np.array([float(s["weight"]) for s in self.data_mix], dtype=np.float64)
    w2 = np.array([float(s.get("stage2_weight", s["weight"])) for s in self.data_mix], dtype=np.float64)
    self.p1 = w1 / w1.sum()
    self.p2 = w2 / w2.sum()

    self._load_dataset = _hf_datasets.load_dataset
    self._Features = getattr(_hf_datasets, "Features", None)
    self._Value = getattr(_hf_datasets, "Value", None)
    self._direct_parquet: list[bool] = [False] * len(self.data_mix)
    self._iters: list[Any] | None = None  # Opened lazily after resume step is resolved
    self._buf_s: list[int] = []
    self._buf_u0: list[int] = []
    self._buf_u1: list[int] = []
    self._buf_u2: list[int] = []
    self._win_pool: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

  def _doc_is_val(self, raw_txt: str) -> bool:
    """Deterministic content hash on the unsliced document prefix so train & val are 100% disjoint."""
    return (self._crc32(raw_txt[:512].encode("utf-8", "ignore")) % self.val_hash_mod) == 0

  def reset_for_step(self, start_step: int, n_seqs_per_step: int = 0) -> None:
    """Re-seed RNG and shard shuffle order on resume so streams do not replay step 1."""
    del n_seqs_per_step
    self._stream_seed_offset = int(start_step) * 1_000_003
    self.rng = np.random.default_rng(self.base_seed + self._stream_seed_offset)
    self._iters = None
    self._buf_s.clear(); self._buf_u0.clear(); self._buf_u1.clear(); self._buf_u2.clear()
    self._win_pool.clear()

  def _open_src(self, spec: dict[str, Any], src_idx: int, force_direct_parquet: bool = False):
    repo = spec["repo"]
    cfg_name = spec.get("config")
    split = spec.get("split", "train")
    tf = spec.get("text_field", "text")
    only_text_feats = (
        self._Features({tf: self._Value("string")})
        if (self._Features is not None and self._Value is not None)
        else None
    )

    if force_direct_parquet:
      # Bypass stale dataset-card YAML completely by reading hub parquet shards directly!
      pat = f"hf://datasets/{repo}/{cfg_name}/**/*.parquet" if cfg_name else f"hf://datasets/{repo}/**/*.parquet"
      ds = self._load_dataset(
          "parquet",
          data_files=pat,
          split="train",
          streaming=True,
          token=HF_TOKEN,
          columns=[tf],
          features=only_text_feats,
      )
    else:
      try:
        # Project ONLY text_field: avoids stale-YAML metadata CastErrors & cuts HTTP bandwidth!
        extra_kw: dict[str, Any] = {"columns": [tf]}
        if only_text_feats is not None:
          extra_kw["features"] = only_text_feats
        ds = self._load_dataset(
            repo,
            cfg_name,
            split=split,
            streaming=True,
            token=HF_TOKEN,
            **extra_kw,
        )
      except (TypeError, ValueError):
        # Non-parquet builders (e.g. JSONL) may not accept columns=/features=; fall back cleanly.
        ds = self._load_dataset(
            repo,
            cfg_name,
            split=split,
            streaming=True,
            token=HF_TOKEN,
        )

    if self._stream_seed_offset != 0:
      ds = ds.shuffle(seed=self.base_seed + self._stream_seed_offset + src_idx * 97, buffer_size=1024)
    return iter(ds)

  def _ensure_iters(self) -> None:
    if self._iters is None:
      self._iters = [
          self._open_src(s, i, force_direct_parquet=self._direct_parquet[i])
          for i, s in enumerate(self.data_mix)
      ]

  def _next_texts(self, n_docs: int, step: int) -> list[str]:
    self._ensure_iters()
    assert self._iters is not None
    probs = self.p2 if (self.stage2_start_step is not None and step >= self.stage2_start_step) else self.p1
    out: list[str] = []
    while len(out) < n_docs:
      si = int(self.rng.choice(len(self._iters), p=probs))
      try:
        row = next(self._iters[si])
      except StopIteration:
        self._iters[si] = self._open_src(
            self.data_mix[si], si, force_direct_parquet=self._direct_parquet[si]
        )
        row = next(self._iters[si])
      except Exception as exc:
        if "CastError" in type(exc).__name__ and not self._direct_parquet[si]:
          print(
              f"[data] Schema CastError on {self.data_mix[si]['repo']}; switching to direct parquet streaming.",
              flush=True,
          )
          self._direct_parquet[si] = True
          self._iters[si] = self._open_src(self.data_mix[si], si, force_direct_parquet=True)
          row = next(self._iters[si])
        else:
          raise
      txt = row.get(self.data_mix[si].get("text_field", "text"), "")
      if isinstance(txt, str) and txt:
        # Partition BEFORE char_cap slicing so an entire document stays 100% in train OR 100% in val!
        if self.split_role == "train" and self._doc_is_val(txt):
          continue
        if self.split_role == "val" and not self._doc_is_val(txt):
          continue
        # Rough character pre-cap (~6 chars/tok) prevents pathological multi-MB single docs from stalling workers
        char_cap = self.max_doc_tokens * 6
        if len(txt) > char_cap:
          off = int(self.rng.integers(0, len(txt) - char_cap + 1))
          txt = txt[off : off + char_cap]
        out.append(txt)
    return out

  def _refill_windows(self, target_windows: int, step: int) -> None:
    win_len = self.seq_len + 1
    while len(self._win_pool) < target_windows:
      while len(self._buf_s) < win_len:
        docs = self._next_texts(48, step)
        if self.over_tok is not None:
          encs = self.over_tok.encode_batch(docs, num_workers=self.num_workers, add_eos=True)
          s2d = getattr(self.over_tok, "small_to_donor", None)
          for e in encs:
            s_l = e.small_ids.tolist()
            u0_l = e.donor_u0.tolist()
            u1_l = e.donor_u1.tolist()
            u2_l = e.donor_u2.tolist()
            if len(s_l) > self.max_doc_tokens:
              off = int(self.rng.integers(0, len(s_l) - self.max_doc_tokens + 1))
              s_l = s_l[off : off + self.max_doc_tokens]
              u0_l = u0_l[off : off + self.max_doc_tokens]
              u1_l = u1_l[off : off + self.max_doc_tokens]
              u2_l = u2_l[off : off + self.max_doc_tokens]
              if self.over_tok.small_eos_id is not None and s_l[-1] != self.over_tok.small_eos_id:
                eos_s = int(self.over_tok.small_eos_id)
                s_l[-1] = eos_s
                if s2d is not None and 0 <= eos_s < len(s2d):
                  u0_l[-1] = int(s2d[eos_s])
            self._buf_s.extend(s_l)
            self._buf_u0.extend(u0_l)
            self._buf_u1.extend(u1_l)
            self._buf_u2.extend(u2_l)
        else:
          for d in docs:
            bs = [b % self.vocab_size for b in d.encode("utf-8")[: self.max_doc_tokens - 1]] + [0]
            self._buf_s.extend(bs)
            self._buf_u0.extend(bs)
            self._buf_u1.extend([0] + bs[:-1])
            self._buf_u2.extend([0, 0] + bs[:-2])
      n_ready = len(self._buf_s) // win_len
      take = n_ready * win_len
      s_blk = np.asarray(self._buf_s[:take], dtype=np.int32).reshape(n_ready, win_len)
      u0_blk = np.asarray(self._buf_u0[:take], dtype=np.int32).reshape(n_ready, win_len)
      u1_blk = np.asarray(self._buf_u1[:take], dtype=np.int32).reshape(n_ready, win_len)
      u2_blk = np.asarray(self._buf_u2[:take], dtype=np.int32).reshape(n_ready, win_len)
      del self._buf_s[:take], self._buf_u0[:take], self._buf_u1[:take], self._buf_u2[:take]
      for i in range(n_ready):
        self._win_pool.append((s_blk[i], u2_blk[i], u1_blk[i], u0_blk[i]))

  def sample_windows(
      self, n_seqs: int, step: int = 0
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    self._refill_windows(max(self.shuffle_buffer_windows, n_seqs), step)
    s_out, u2_out, u1_out, u0_out = [], [], [], []
    for _ in range(n_seqs):
      idx = int(self.rng.integers(0, len(self._win_pool)))
      # O(1) swap-pop from reservoir shuffle buffer
      self._win_pool[idx], self._win_pool[-1] = self._win_pool[-1], self._win_pool[idx]
      sw, u2w, u1w, u0w = self._win_pool.pop()
      s_out.append(sw); u2_out.append(u2w); u1_out.append(u1w); u0_out.append(u0w)
    s_arr = np.stack(s_out, axis=0)
    u2_arr = np.stack(u2_out, axis=0)
    u1_arr = np.stack(u1_out, axis=0)
    u0_arr = np.stack(u0_out, axis=0)
    return s_arr[:, :-1], s_arr[:, 1:], u2_arr[:, :-1], u1_arr[:, :-1], u0_arr[:, :-1]


class _CachedLiveValSampler:
  """Lazily caches a fixed hash-disjoint held-out validation set (crc32 % 32 == 0) from live streams."""

  def __init__(
      self,
      data_mix: Sequence[dict[str, Any]],
      over_tok: OverTokenizer | None,
      vocab_size: int,
      seq_len: int,
      seed: int,
      eval_steps: int,
      num_workers: int = 4,
      max_doc_tokens: int = 16_384,
      val_hash_mod: int = 32,
  ) -> None:
    self._inner = _LiveOverTokStreamSamplerV3(
        data_mix=data_mix,
        over_tok=over_tok,
        vocab_size=vocab_size,
        seq_len=seq_len,
        seed=seed,
        num_workers=num_workers,
        stage2_start_step=None,
        max_doc_tokens=max_doc_tokens,
        shuffle_buffer_windows=64,
        stream_seed_offset=99_991,
        split_role="val",
        val_hash_mod=val_hash_mod,
    )
    self._eval_steps = max(1, int(eval_steps))
    self._cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    self._cursor = 0

  def sample_windows(self, n_seqs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(self._cache) < self._eval_steps:
      batch = self._inner.sample_windows(n_seqs, step=0)
      self._cache.append(batch)
      return batch
    batch = self._cache[self._cursor % len(self._cache)]
    self._cursor += 1
    return batch


class _SyntheticLoomSampler:
  def __init__(self, vocab_size: int, seq_len: int, donor: DonorArtifactBundle, seed: int) -> None:
    self.vocab_size = int(vocab_size)
    self.seq_len = int(seq_len)
    self.s2d = donor.over_tok.small_to_donor if donor.over_tok is not None else None
    self.base_seed = int(seed)
    self.rng = np.random.default_rng(self.base_seed)

  def reset_for_step(self, start_step: int, n_seqs_per_step: int = 0) -> None:
    del n_seqs_per_step
    self.rng = np.random.default_rng(self.base_seed + int(start_step) * 1_000_003)

  def sample_windows(self, n_seqs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = self.rng.integers(0, self.vocab_size, size=(n_seqs, self.seq_len + 1), dtype=np.int32)
    x = s[:, :-1]
    y = s[:, 1:]
    u0 = self.s2d[x] if self.s2d is not None else x
    u1 = np.concatenate([np.zeros((n_seqs, 1), dtype=np.int32), u0[:, :-1]], axis=1)
    u2 = np.concatenate([np.zeros((n_seqs, 2), dtype=np.int32), u0[:, :-2]], axis=1)
    return x, y, u2, u1, u0


class LoomDonorPrefetchLoader:
  def __init__(
      self, sampler: Any, donor: DonorArtifactBundle, grad_accum: int, global_batch: int,
      want_donor_embed: bool, want_engram: bool, use_donor_inputs: bool,
      start_step: int, total_steps: int, prefetch_batches: int = 2,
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
    self._done = threading.Event()
    self._error: BaseException | None = None
    self._thread: threading.Thread | None = None
    self._sentinel = object()

  def _sample_ids(self, step_i: int):
    n_seqs = self.grad_accum * self.global_batch
    if isinstance(self.sampler, _LiveOverTokStreamSamplerV3):
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs, step=step_i)
    else:
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs)
    seq_len = x.shape[1]
    x = x.reshape(self.grad_accum, self.global_batch, seq_len)
    y = y.reshape(self.grad_accum, self.global_batch, seq_len)
    if not self.use_donor_inputs:
      return (x, y)
    u2 = u2.reshape(self.grad_accum, self.global_batch, seq_len)
    u1 = u1.reshape(self.grad_accum, self.global_batch, seq_len)
    u0 = u0.reshape(self.grad_accum, self.global_batch, seq_len)
    return (x, y, u2, u1, u0)

  def _materialize(self, ids):
    if not self.use_donor_inputs:
      return ids
    x, y, u2, u1, u0 = ids
    de, e23 = self.donor.gather_donor_tensors(
        u2, u1, u0, want_donor_embed=self.want_donor_embed, want_engram=self.want_engram
    )
    return (x, y, de, e23)

  def _worker(self) -> None:
    try:
      for step_i in range(self.start_step + 1, self.total_steps + 1):
        if self._stop.is_set():
          break
        batch = self._sample_ids(step_i)
        while not self._stop.is_set():
          try:
            self._q.put(batch, timeout=0.2)
            break
          except queue.Full:
            continue
    except BaseException as exc:
      self._error = exc
      try:
        self._q.put(exc, timeout=0.5)
      except queue.Full:
        pass
    finally:
      self._done.set()
      try:
        self._q.put(self._sentinel, timeout=0.5)
      except queue.Full:
        pass

  def __enter__(self) -> "LoomDonorPrefetchLoader":
    if self.prefetch_batches > 0 and self.total_steps > self.start_step:
      self._thread = threading.Thread(target=self._worker, name="loom-v3-prefetch", daemon=True)
      self._thread.start()
    return self

  def next_batch(
      self,
      step_i: int,
      session_t0: float | None = None,
      effective_session_minutes: float | None = None,
  ):
    if self.prefetch_batches <= 0:
      return self._materialize(self._sample_ids(step_i))
    while True:
      try:
        item = self._q.get(timeout=0.5)
      except queue.Empty:
        if self._error is not None:
          raise self._error
        if self._done.is_set() or (self._thread is not None and not self._thread.is_alive()):
          raise RuntimeError("Prefetch worker exited unexpectedly with empty queue")
        if session_t0 is not None and effective_session_minutes is not None:
          hit_lim, _ = should_stop_for_session_limit(session_t0, effective_session_minutes)
          if hit_lim:
            raise _SessionLimitReached("Session/quota cap reached while waiting for data batch")
        continue
      if isinstance(item, BaseException):
        raise item
      if item is self._sentinel:
        if self._error is not None:
          raise self._error
        raise StopIteration("Prefetch queue exhausted early")
      return self._materialize(item)

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self._stop.set()
    while True:
      try:
        self._q.get_nowait()
      except queue.Empty:
        break
    if self._thread is not None:
      self._thread.join(timeout=2.0)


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

_use_live_hash_val = bool(
    ACTIVE_DATA_MODE == "mix"
    and not (donor_bundle.pretok_dir is not None and donor_bundle.pretok_val is not None)
    and EVAL_EVERY > 0
    and EVAL_STEPS > 0
)

if ACTIVE_DATA_MODE == "pretokenized":
  assert donor_bundle.pretok_dir is not None and donor_bundle.pretok_train is not None
  train_sampler: Any = _PreTokSplitSampler(
      donor_bundle.pretok_dir, donor_bundle.pretok_train, model_cfg.seq_len, seed=train_cfg.seed
  )
elif ACTIVE_DATA_MODE == "mix":
  train_sampler = _LiveOverTokStreamSamplerV3(
      DATA_MIX,
      over_tok=donor_bundle.over_tok,
      vocab_size=model_cfg.vocab_size,
      seq_len=model_cfg.seq_len,
      seed=train_cfg.seed,
      num_workers=OVERTOK_WORKERS,
      stage2_start_step=_stage2_start_step,
      max_doc_tokens=MAX_DOC_TOKENS,
      shuffle_buffer_windows=WINDOW_SHUFFLE_BUFFER,
      split_role="train" if _use_live_hash_val else "all",
  )
else:
  train_sampler = _SyntheticLoomSampler(
      model_cfg.vocab_size, model_cfg.seq_len, donor_bundle, seed=train_cfg.seed
  )

if donor_bundle.pretok_dir is not None and donor_bundle.pretok_val is not None:
  val_sampler: Any = _PreTokSplitSampler(
      donor_bundle.pretok_dir, donor_bundle.pretok_val, model_cfg.seq_len, seed=train_cfg.seed + 999
  )
  _val_mode = "pretokenized"
elif _use_live_hash_val:
  val_sampler = _CachedLiveValSampler(
      DATA_MIX,
      over_tok=donor_bundle.over_tok,
      vocab_size=model_cfg.vocab_size,
      seq_len=model_cfg.seq_len,
      seed=train_cfg.seed + 99_991,
      eval_steps=EVAL_STEPS,
      num_workers=OVERTOK_WORKERS,
      max_doc_tokens=MAX_DOC_TOKENS,
  )
  _val_mode = "cached_live_hash_disjoint(1/32)"
else:
  val_sampler = None
  _val_mode = "none"

print(
    f"Active data mode: {ACTIVE_DATA_MODE} | shuffle_buf={WINDOW_SHUFFLE_BUFFER} | "
    f"max_doc_tok={MAX_DOC_TOKENS} | prefetch={PREFETCH_BATCHES} | val={_val_mode}",
    flush=True,
)
'''


CELL_11_V3_TRAIN_LOOP = '''\
# =============================================================================
# CELL 11: ZeRO-1 Init (MiMiMo Coupled Passes), SVD lm_head, Orbax Resume & Train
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
    print(f"[jax cache] seeded {_n_cached} cached XLA artifact(s) -> {_cache_dir}", flush=True)

(step, params, opt_state), optimizer, state_shardings = init_loom_v3_train_state(
    model_cfg, train_cfg, mesh, couple_passes=COUPLE_LOOP_PASS_INIT
)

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
      selected_ckpt.path, step, params, opt_state, load_weights_only=LOAD_WEIGHTS_ONLY
  )
  print(
      f"Resumed {'weights-only (step=0)' if LOAD_WEIGHTS_ONLY else f'full state @ step {int(step)}'} "
      f"from {selected_ckpt.path}",
      flush=True,
  )
elif (
    WARMSTART_LM_HEAD_FROM_SVD
    and not model_cfg.tie_embeddings
    and donor_bundle.lm_head_init_path is not None
):
  _lm_svd = np.load(donor_bundle.lm_head_init_path)
  if _lm_svd.shape == (model_cfg.vocab_size, model_cfg.d_model):
    _lm_kernel = _lm_svd.T.astype(np.float32)  # [d_model, vocab_size]
    _target_sharding = state_shardings[1]["coda"]["lm_head"]["kernel"]
    _params_mut = dict(params)
    _coda_mut = dict(_params_mut["coda"])
    _lm_mut = dict(_coda_mut["lm_head"])
    _lm_mut["kernel"] = jax.device_put(jnp.asarray(_lm_kernel, dtype=jnp.float32), _target_sharding)
    _coda_mut["lm_head"] = _lm_mut
    _params_mut["coda"] = _coda_mut
    params = _params_mut
    print(f"[warm-start] Loaded SVD lm_head init {_lm_svd.shape} from {donor_bundle.lm_head_init_path.name}", flush=True)
  else:
    print(
        f"[warm-start] Skipping lm_head_init shape {_lm_svd.shape} != ({model_cfg.vocab_size}, {model_cfg.d_model})",
        flush=True,
    )


def make_loom_v3_eval_step(cfg: LoomYAMv3Config, mesh: Mesh, param_shardings: Any, use_donor_inputs: bool):
  replicated = NamedSharding(mesh, P())
  model = LoomYAMv3Model(cfg)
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
        _eval, in_shardings=(param_shardings, eval_batch_sharding, eval_batch_sharding), out_shardings=replicated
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
          {"params": p}, x_l, targets=y_l,
          engram_23=e23_l if cfg.use_external_engram else None,
          engram_2=None,
          donor_embed=de_l if cfg.donor_embed_dim > 0 else None,
      )
      return jax.lax.pmean(loss, "data") if mesh.size > 1 else loss
    return _run_shard_map(
        _local,
        mesh=mesh,
        in_specs=(params_in_specs, P("data", None), P("data", None), P("data", None, None), P("data", None, None)),
        out_specs=P(),
    )(p_comp, xb, yb, deb, e23b)

  return jax.jit(
      _eval_donor,
      in_shardings=(param_shardings, eval_batch_sharding, eval_batch_sharding, eval_donor_sharding, eval_donor_sharding),
      out_shardings=replicated,
  )


print_tpu_hbm("after init")
history: dict[str, list[float]] = {
    "step": [], "tokens": [], "loss": [], "grad_norm": [], "tok_s": [], "val_step": [], "val_loss": [],
}
metrics_jsonl_path = Path(train_cfg.ckpt_dir) / "train_metrics.jsonl" if train_cfg.ckpt_dir else None
if metrics_jsonl_path is not None:
  metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

start_step = int(step)
last_saved_step = start_step
last_loss_val: float | None = None

if hasattr(train_sampler, "reset_for_step"):
  train_sampler.reset_for_step(start_step, n_seqs_per_step=train_cfg.grad_accum_steps * global_batch)
  if start_step > 0:
    print(f"[data] Advanced/re-seeded {ACTIVE_DATA_MODE} train_sampler for resumed step {start_step}", flush=True)

if effective_session_minutes is not None and effective_session_minutes <= 0.0:
  print("[session guard] Effective budget is 0.0 min; skipping training loop.", flush=True)
else:
  train_step = make_loom_v3_train_step(
      model_cfg, train_cfg, optimizer, mesh, state_shardings, use_donor_inputs=_use_donor_inputs
  )
  eval_step = (
      make_loom_v3_eval_step(model_cfg, mesh, state_shardings[1], use_donor_inputs=_use_donor_inputs)
      if val_sampler is not None else None
  )

  t0 = time.perf_counter()
  steps_since_t0 = 0
  win_losses: list[float] = []
  win_gnorms: list[float] = []
  stopped_by_quota = False

  with LoomDonorPrefetchLoader(
      sampler=train_sampler, donor=donor_bundle, grad_accum=train_cfg.grad_accum_steps,
      global_batch=global_batch, want_donor_embed=model_cfg.donor_embed_dim > 0,
      want_engram=model_cfg.use_external_engram, use_donor_inputs=_use_donor_inputs,
      start_step=start_step, total_steps=train_cfg.total_steps, prefetch_batches=PREFETCH_BATCHES,
  ) as loader:
    for step_i in range(start_step + 1, train_cfg.total_steps + 1):
      is_first = step_i == start_step + 1
      if is_first:
        _t_b1 = time.perf_counter()
        print(f"[train] Waiting for first prefetched batch ({ACTIVE_DATA_MODE})...", flush=True)
      try:
        batch = loader.next_batch(
            step_i, session_t0=session_t0, effective_session_minutes=effective_session_minutes
        )
      except _SessionLimitReached as _lim_exc:
        stopped_by_quota = True
        cur_step = int(step)
        print(f"  [session/quota cap] {_lim_exc}", flush=True)
        if train_cfg.ckpt_dir and cur_step > last_saved_step:
          saved = save_checkpoint(
              train_cfg.ckpt_dir, cur_step, params, opt_state, model_cfg=model_cfg,
              extra_meta={
                  "preset": _active_preset, "schedule": list(model_cfg.trunk_block_schedule),
                  "loss": last_loss_val, "tokens_seen": cur_step * tokens_per_step,
              },
              keep_last_n=train_cfg.keep_last_n_ckpts,
          )
          last_saved_step = cur_step
          print(f"  [session/quota cap] auto-saved -> {saved}", flush=True)
        break
      if is_first:
        print(
            f"[train] Batch 1 ready in {time.perf_counter() - _t_b1:.1f}s -> compiling XLA train_step...",
            flush=True,
        )
      if _use_donor_inputs:
        x_np, y_np, de_np, e23_np = batch
        step, params, opt_state, metrics = train_step(
            step, params, opt_state,
            jax.device_put(x_np, batch_sharding), jax.device_put(y_np, batch_sharding),
            jax.device_put(de_np, donor_sharding), jax.device_put(e23_np, donor_sharding),
        )
        del de_np, e23_np
      else:
        x_np, y_np = batch
        step, params, opt_state, metrics = train_step(
            step, params, opt_state,
            jax.device_put(x_np, batch_sharding), jax.device_put(y_np, batch_sharding),
        )
      del batch, x_np, y_np
      steps_since_t0 += 1
      lv_now = float(metrics["loss"])
      gn_now = float(metrics["grad_norm"])
      win_losses.append(lv_now)
      win_gnorms.append(gn_now)
      last_loss_val = lv_now

      if is_first or step_i % train_cfg.log_every == 0 or step_i == train_cfg.total_steps:
        dt = time.perf_counter() - t0
        n_win = max(steps_since_t0, 1)
        tok_s = (tokens_per_step * n_win) / max(dt, 1e-6)
        l_mean = float(np.mean(win_losses))
        l_min = float(np.min(win_losses))
        l_max = float(np.max(win_losses))
        g_mean = float(np.mean(win_gnorms))
        g_max = float(np.max(win_gnorms))

        history["step"].append(step_i)
        history["tokens"].append(step_i * tokens_per_step)
        history["loss"].append(l_mean)
        history["grad_norm"].append(g_mean)
        history["tok_s"].append(tok_s)

        if metrics_jsonl_path is not None:
          rec = {
              "step": step_i, "tokens": step_i * tokens_per_step,
              "loss_last": lv_now, "loss_mean": l_mean, "loss_min": l_min, "loss_max": l_max,
              "grad_norm_mean": g_mean, "grad_norm_max": g_max, "tok_s": tok_s,
          }
          with metrics_jsonl_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\\n")

        suffix = " (incl. JIT)" if is_first else ""
        left_tag = ""
        if effective_session_minutes is not None:
          _, _elapsed_now = should_stop_for_session_limit(session_t0, effective_session_minutes)
          left_tag = f" | left {max(0.0, effective_session_minutes - _elapsed_now):.0f}m"
        print(
            f"step {step_i:6d}/{train_cfg.total_steps} | tok {step_i * tokens_per_step / 1e6:7.1f}M | "
            f"loss {l_mean:.4f} [{l_min:.3f},{l_max:.3f}] | gnorm {g_mean:.3f} (max {g_max:.2f}) | "
            f"{tok_s:,.0f} tok/s{left_tag}{suffix}",
            flush=True,
        )
        if is_first:
          print_tpu_hbm("after step 1")
        t0 = time.perf_counter()
        steps_since_t0 = 0
        win_losses.clear()
        win_gnorms.clear()

      if eval_step is not None and EVAL_EVERY > 0 and step_i % EVAL_EVERY == 0:
        val_losses = []
        for _ in range(EVAL_STEPS):
          vx, vy, vu2, vu1, vu0 = val_sampler.sample_windows(global_batch)
          if _use_donor_inputs:
            vde, ve23 = donor_bundle.gather_donor_tensors(
                vu2, vu1, vu0, want_donor_embed=model_cfg.donor_embed_dim > 0, want_engram=model_cfg.use_external_engram
            )
            vl = eval_step(
                params, jax.device_put(vx, eval_batch_sharding), jax.device_put(vy, eval_batch_sharding),
                jax.device_put(vde, eval_donor_sharding), jax.device_put(ve23, eval_donor_sharding),
            )
          else:
            vl = eval_step(params, jax.device_put(vx, eval_batch_sharding), jax.device_put(vy, eval_batch_sharding))
          val_losses.append(float(vl))
        vloss = float(np.mean(val_losses))
        history["val_step"].append(step_i)
        history["val_loss"].append(vloss)
        print(f"  [eval @ step {step_i}] val_loss={vloss:.4f} | val_ppl={math.exp(min(vloss, 20.0)):.2f}", flush=True)
        t0 = time.perf_counter()
        steps_since_t0 = 0

      if train_cfg.ckpt_every > 0 and step_i % train_cfg.ckpt_every == 0:
        saved = save_checkpoint(
            train_cfg.ckpt_dir, step_i, params, opt_state, model_cfg=model_cfg,
            extra_meta={
                "preset": _active_preset, "schedule": list(model_cfg.trunk_block_schedule),
                "loss": last_loss_val, "tokens_seen": step_i * tokens_per_step,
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
              train_cfg.ckpt_dir, step_i, params, opt_state, model_cfg=model_cfg,
              extra_meta={
                  "preset": _active_preset, "schedule": list(model_cfg.trunk_block_schedule),
                  "loss": last_loss_val, "tokens_seen": step_i * tokens_per_step,
              },
              keep_last_n=train_cfg.keep_last_n_ckpts,
          )
          last_saved_step = step_i
          print(f"  [session/quota cap @ {elapsed_min:.1f} min] auto-saved -> {saved}", flush=True)
        break

  if not stopped_by_quota and SAVE_FINAL_CKPT and train_cfg.ckpt_dir and int(step) > last_saved_step:
    saved = save_checkpoint(
        train_cfg.ckpt_dir, int(step), params, opt_state, model_cfg=model_cfg,
        extra_meta={
            "preset": _active_preset, "schedule": list(model_cfg.trunk_block_schedule),
            "loss": last_loss_val, "tokens_seen": int(step) * tokens_per_step,
        },
        keep_last_n=train_cfg.keep_last_n_ckpts,
    )
    print(f"  [final ckpt] saved -> {saved}", flush=True)
'''


CELL_12_V3_PLOT_AND_GENERATE = '''\
# =============================================================================
# CELL 12: Training Dashboard Plot & Greedy Generation Sanity Check (v3)
# =============================================================================
try:
  import matplotlib.pyplot as plt

  if history["step"]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(history["step"], history["loss"], label="train loss (window mean)")
    if history["val_step"]:
      axes[0, 0].plot(history["val_step"], history["val_loss"], "o-", label="val loss")
    axes[0, 0].set_title("Loom-YAM v3 Cross-Entropy Loss")
    axes[0, 0].set_xlabel("Step"); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history["step"], history["grad_norm"], color="tab:orange")
    axes[0, 1].set_title("Global Grad Norm"); axes[0, 1].set_xlabel("Step"); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history["step"], [t / 1e3 for t in history["tok_s"]], color="tab:green")
    axes[1, 0].set_title("Throughput (k tok/s)"); axes[1, 0].set_xlabel("Step"); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot([t / 1e6 for t in history["tokens"]], history["loss"], color="tab:purple")
    axes[1, 1].set_title("Loss vs. Tokens Seen (M)"); axes[1, 1].set_xlabel("Tokens (M)"); axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
except Exception:
  pass

generated_samples: list[dict[str, Any]] = []

if RUN_GEN_SANITY_CHECK:
  _replicated = NamedSharding(mesh, P())
  _params_gen = jax.tree.map(
      lambda x: jax.device_put(x.astype(model_cfg.dtype) if x.size > 65_536 else x, _replicated),
      params,
  )
  _gen_seq_len = model_cfg.chunk_size * max(
      1, math.ceil((32 + GEN_MAX_NEW_TOKENS) / model_cfg.chunk_size)
  )
  _gen_seq_len = min(_gen_seq_len, model_cfg.seq_len)
  _gen_cfg = LoomYAMv3Config(**{**model_cfg.__dict__, "seq_len": _gen_seq_len})
  _gen_model = LoomYAMv3Model(_gen_cfg)

  @jax.jit
  def _forward_logits(p, ids, de, e23):
    return _gen_model.apply(
        {"params": p}, ids, targets=None,
        engram_23=e23 if _gen_cfg.use_external_engram else None,
        engram_2=None,
        donor_embed=de if _gen_cfg.donor_embed_dim > 0 else None,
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
            u2_np, u1_np, u0_np,
            want_donor_embed=_gen_cfg.donor_embed_dim > 0,
            want_engram=_gen_cfg.use_external_engram,
        )
      else:
        de_np = np.zeros((1, _gen_seq_len, max(1, _gen_cfg.donor_embed_dim)), dtype=np.float16)
        e23_np = np.zeros((1, _gen_seq_len, _gen_cfg.external_engram_dim_23), dtype=np.float16)

      logits = _forward_logits(
          _params_gen, jnp.asarray(ids_np), jnp.asarray(de_np), jnp.asarray(e23_np)
      )
      next_id = int(jnp.argmax(logits[0, cur_len - 1, :]))
      _s_ids.append(next_id)
      if _st is not None:
        nu2, nu1, nu0 = _st.push_small_id(next_id)
        _u2_l.append(int(nu2)); _u1_l.append(int(nu1)); _u0_l.append(int(nu0))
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


def build_loom_v3_train_notebook() -> dict:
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
  loom_v3_body = _strip_yam_imports((YAM_DIR / "loom_v3.py").read_text(encoding="utf-8"))

  cells = [
      _code_cell(CELL_01_HYPERPARAMS, "cell-01-hyperparams"),
      _md_cell(
          "## Loom-YAM v3 — Kaggle TPU v5e-8 Training Notebook (`K=4`, 6-Group Global MQA + SWA GQA, YOCO Coda)\n\n"
          "Self-contained JAX/Flax training notebook for **Loom-YAM v3** (`small_100m`, "
          "`TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)` → **12 physical / 30 effective layers**):\n"
          "1. **2-Layer Serial Trunk Blocks (`1 Mamba-3 + 1 Loom-Attn`) + 4 Pure YOCO Global Cross-Attn Coda Layers:** "
          "Eliminates v2's parallel-collapsed `Attn0 -> Attn1` trunk pairs and enables 100% parallel Coda & prefill early-exit.\n"
          "2. **Decoupled Local SWA-256 GQA (`H_kv = 2`) + 6-Group Global MQA (`H_kv_glob = 1` -> `3.00 KiB/tok` BF16, Zero TPA) + `LOOM_D_K = 16`:** "
          "`g0..g3` (tapped at `exec_blk = 0, 3, 6, 9`) give each physical Trunk block `B0..B3` its own MQA global cache; "
          "`g4, g5` (both tapped at Trunk exit `exec_blk = 12`) form tied 2-layer YOCO Coda groups `(4, 4, 5, 5)` — "
          "cutting long-context decode KV reads in half (`2.0x` faster decode at equal `3.00 KiB/tok` RAM) while keeping local SWA GQA-2 free. "
          "Per-pass `loom_ctrl_rank = 128` routing is coupled to Pass 0 at init per MiMiMo (`arXiv:2612.13385`).\n"
          "3. **Depth-Scaled Sandwich Norm (FP32 `x` & `M`) + Pre-`MRead` RMSNorm + `2*sigmoid` RoPE Scaler + Exact LSE Sink + ReLU XSA+:** "
          "Prevents Pass-2..4 norm blowup, late-layer overwrite, and redundant positive self-echo.\n"
          "4. **4-Point Document-Boundary Isolation & Section-6 Long Data Hygiene:** "
          "Exact `<EOS>` reset across attention, RoPE, Mamba-3 SSM/phase, `LoomMShift`, and 4-tap convs + "
          "`MAX_DOC_TOKENS` cap + reservoir window shuffle buffer + rolling `train_metrics.jsonl`.",
          "cell-01b-overview",
      ),
      _code_cell(CELL_02_ENV + "\n" + config_body, "cell-02-env-config"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 3: Core Primitives (RMSNorm, Partial RoPE, Doc-Isolated 4-tap Conv)\n"
          "# =============================================================================\n"
          + nn_ops_body,
          "cell-03-nn-ops",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 4: Shared Infrastructure (TN-gram, TPA-KV, Joint Attention, Doc-Isolated Mamba-3)\n"
          "# =============================================================================\n"
          + tn_gram_body + "\n\n" + tpa_kv_body + "\n\n" + attention_body + "\n\n" + mamba3_body,
          "cell-04-primitives",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 5: Chunked Linear Cross-Entropy & YAM Base Reference\n"
          "# =============================================================================\n"
          + model_body,
          "cell-05-model-base",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6: Muon+AdamW Optimizer, ZeRO-1 Sharding, Quota Guard & Orbax v3 Checkpointing\n"
          "# =============================================================================\n"
          + optim_body + "\n\n" + train_body + "\n\n" + checkpoint_body,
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
          "# CELL 8: Loom Shared Primitives (`LoomPortGenerator`, `loom_mread`) & Loom-YAM v3\n"
          "# =============================================================================\n"
          + loom_v2_body + "\n\n" + loom_v3_body,
          "cell-08-loom-v3",
      ),
      _code_cell(CELL_10_V3_DONOR_AND_PREFETCH, "cell-10-donor-prefetch"),
      _code_cell(CELL_11_V3_TRAIN_LOOP, "cell-11-train-loop"),
      _code_cell(CELL_12_V3_PLOT_AND_GENERATE, "cell-12-plot-generate"),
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
  nb = build_loom_v3_train_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v3 TPU v5e-8 Training notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
