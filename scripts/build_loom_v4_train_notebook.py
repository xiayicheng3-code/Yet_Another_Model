"""Build the self-contained Kaggle TPU v5e-8 Loom-YAM v4 Training Notebook.

Architecture (default `small_100m` Kaggle TPU v5e-8 run — ~91M dense + 12.6M sparse VE = ~103.5M total):
  1. Sinkless Attention (Zero `attn_sink` anywhere):
     Empirically validated by Kaggle `lse-sink-test` (<1.0% peak single-head BOS mass across
     all 88 head-layers; `sink_off` slightly beat `sink_on` on every band). Uses exact
     `(doc_pos > 0)` zero-masking for strictly-causal (`s < t`) document starts.
  2. Per-Layer Gated Value Embeddings (`ve_tables [6, V, 128]` = 12.58M sparse @ 16K vocab):
     Separate 128-dim table per physical Trunk block `g0..g3` (shared between local SWA `V_loc`
     via tiny `128->256` head adapter + per-pass zero-init gate, and global MQA `V_glob` via
     direct zero-init gate) plus dedicated tables `g4, g5` for tied YOCO Coda groups.
  3. Pure Post-Loop 6-Group Global MQA (`KV_WRITE_AFTER_EXEC_BLOCKS = (12, 12, 12, 12, 12, 12)`):
     Zero internal tap buffer in the trunk scan carry; every group taps from Trunk exit.
  4. Zero Python `for` Loops in YOCO Coda (`LoomV4YOCOCoda`):
     Coda layers stacked via `nn.vmap` and scanned with `jax.lax.scan` (1 compiled XLA Coda graph).
  5. TPU v5e-8 Roofline Defaults:
     Native Pallas Splash Attention (`sinks=None` + `(doc_pos > 0)`), no double-remat under Splash,
     BF16 `M` carry, per-branch smooth SwiGLU softcap (`8.0`), Mamba-3 `chunk_size=64`, and
     stabilized Muon weight decay (`MUON_WEIGHT_DECAY = 0.05`).

Usage:
  python scripts/build_loom_v4_train_notebook.py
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
    _code_cell,
    _md_cell,
    _strip_yam_imports,
)
from scripts.build_loom_v3_train_notebook import (
    CELL_10_V3_DONOR_AND_PREFETCH,
    CELL_11_V3_TRAIN_LOOP,
    CELL_12_V3_PLOT_AND_GENERATE,
    _DONOR_BUNDLE_SRC,
)

YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v4_train_kaggle_tpu_v5e8.ipynb"

_PREFETCH_AND_SAMPLERS_SRC = (
    "# --- Background CPU Prefetch Loader with Per-Doc Cap & Window Reservoir Shuffle Buffer ---\n"
    + CELL_10_V3_DONOR_AND_PREFETCH.split(
        "# --- Background CPU Prefetch Loader with Per-Doc Cap & Window Reservoir Shuffle Buffer ---\n", 1
    )[1]
)


CELL_01_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: LOOM-YAM v4 (SINKLESS, PER-LAYER GATED VE, PURE POST-LOOP, SCAN CODA)
# =============================================================================
# Kaggle TPU v5e-8 configuration (~91M dense + 12.6M sparse VE = ~103.5M total, 12 physical / 30 eff. layers):
#   - Zero `attn_sink` anywhere (empirically validated by Kaggle `lse-sink-test`) + exact `(doc_pos > 0)` mask
#   - Per-Layer Gated Value Embeddings (`ve_tables [6, V, 128]`): g0..g3 shared between each Trunk block's
#     short-context `V_loc` & long-context `V_glob`, plus g4..g5 for tied YOCO Coda groups!
#   - Pure Post-Loop 6-Group Global MQA (`(12, 12, 12, 12, 12, 12)` -> zero trunk tap buffer in scan carry!)
#   - Scan-compiled YOCO Coda (zero Python `for` loops -> 1 XLA Coda graph instead of 4!)
#   - TPU v5e-8 defaults: Pallas Splash Attention, no double-remat, BF16 M carry, SwiGLU softcap=8.0,
#     Mamba-3 chunk=64, and stabilized Muon WD=0.05.

MODEL_PRESET = "small_100m"     # "small_100m" | "tiny" | "custom"
QUICK_TINY_TEST = False

# --- 1. Architecture (Loom-YAM v4) ---
VOCAB_SIZE = 16_384             # Pruned Qwen4 BPE output vocab (auto-synced to donor manifest if mounted)
SEQ_LEN = 2048                  # 8 chunks of CHUNK_SIZE = 256
CHUNK_SIZE = 256

D_MODEL = 512
D_FF = 1792                     # 14 x 128 (0% TPU v5e MXU padding)

N_TRUNK_BLOCKS = 4              # B0 Prologue + B1, B2, B3 Looped Core (2 layers/block: Mamba-3 + Attn)
TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)  # K=4 loops -> 26 trunk + 4 Coda = 30 eff. layers!
N_CODA_LAYERS = 4               # 4 pure YOCO Global Cross-Attn layers (scan-compiled, zero Python loops!)

# Pure Post-Loop 6-Group Global MQA (3.00 KiB/tok BF16 / 1.50 KiB/tok FP8; zero trunk tap buffer!)
N_GLOBAL_KV_GROUPS = 6
TRUNK_KV_GROUP_OF_BLOCK = (0, 1, 2, 3)
KV_WRITE_AFTER_EXEC_BLOCKS = (12, 12, 12, 12, 12, 12)  # Pure Post-Loop: all 6 groups tap at Trunk exit!
KV_WRITE_POINT = "post_block"                          # "post_block" | "pre_attn" (mid-block first-use control)
CODA_KV_GROUP_OF_LAYER = (4, 4, 5, 5)                  # Tied 2-layer YOCO Coda groups: (Coda0,1)->g4, (Coda2,3)->g5

# Per-layer Gated Value Embeddings (`[6, vocab_size, 128]`, shared across V_loc & V_glob!)
USE_VALUE_EMBEDDINGS = True

LOOM_D_K = 16                   # Matrix memory M [B, W, 16, 128] (4x d_model; exact vanilla d_k/H_q=2.0)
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
MAMBA3_CHUNK_SIZE = 64          # Halves Mamba-3 inner scan steps (8->4) & aligns CR=256 to TPU 128x128 MXU!
MAMBA3_OUTPROJ_NORM = True

N_HEADS = 8
N_KV_HEADS = 2                  # Local SWA-256 GQA-2 (constant O(256) cache -> free local syntax/copying)
N_GLOBAL_KV_HEADS = 1           # Global MQA-1 x 6 groups -> 3.00 KiB/tok BF16 (1.50 KiB/tok FP8) & 2x faster decode!
HEAD_DIM = 128
ROPE_FRACTION = 0.25
ROPE_THETA = 10_000.0
CODA_ROPE = True                # Trunk SWA & g0..g3 ALWAYS match 25% partial RoPE; toggle False for NoPE on Coda only
ATTN_XSA_MODE = "xsa_relu"      # "none" | "xsa" | "xsa_relu" (one-sided ReLU XSA+ preserving -v wipe-out)
ATTN_BACKEND = "auto"           # "auto" -> Sinkless Pallas Splash Attention on TPU, else "naive"
SPLASH_BLOCK_SIZE = 128         # TPU v5e 128x128 MXU tile size for Splash Attention
REMAT_TRUNK_BLOCKS = "auto"     # "auto" -> False under Splash (kills 5x->4x double-remat!), True under naive
M_STREAM_DTYPE = "auto"         # "auto" -> BF16 carry on TPU (halves Loom M HBM traffic while norms/adds stay FP32)
KV_CONV_KERNEL = 4
KV_HOP_GAMMA = 1.0

FFN_M_WRITES = 4
FFN_ACT_CAP = 8.0               # Per-branch smooth SwiGLU softcap `cap*tanh(z/cap)` on gate & up (|h|<64, BF16/FP8-safe!)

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

# --- 2. Training & Optimizer (Muon WD=0.05 + AdamW no-WD for VE/embeds/gates/norms) ---
# On TPU v5e-8 (8 chips): B/dev=4 x accum=4 = 128 seqs/step = 262,144 tok/step
BATCH_PER_DEV = 4
GRAD_ACCUM = 4
TOTAL_STEPS = 6_000
WARMUP_STEPS = 200
DECAY_STEPS = 600

MUON_LR = 1.5e-3
ADAMW_LR = 4e-4
TN_GRAM_LR = 1e-3
MIN_LR_RATIO = 0.1
MUON_WEIGHT_DECAY = 0.05        # v4 stability upgrade (prevents WSD plateau cubic SwiGLU blowup!)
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
PRELOAD_DONOR_TO_RAM = "auto"   # "auto" sequentially preloads ~11 GiB Engram+Embed from /kaggle/input FUSE into RAM when avail >= 32 GiB

DATA_MODE = "auto"              # "auto" -> pretokenized if mounted else live "mix" (or "synthetic" in tiny)
PREFETCH_BATCHES = 2            # Queue compact token IDs; expand donor features only for the current step.
OVERTOK_WORKERS = 4
GATHER_WORKERS = 0
ENABLE_WSD_STAGE2_MIX = True
MAX_DOC_TOKENS = 16_384         # Cap giant boilerplate/minified files (random slice) to eliminate loss spikes!
WINDOW_SHUFFLE_BUFFER = 512     # Reservoir shuffle buffer across packed windows before batching
HF_TOKEN = None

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

CKPT_DIR = "/kaggle/working/checkpoints/loom_v4_k4_ve_sinkless_16k"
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


CELL_10_V4_DONOR_AND_PREFETCH = _DONOR_BUNDLE_SRC + '''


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

model_cfg = LoomYAMv4Config(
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
    kv_write_point=KV_WRITE_POINT,
    coda_kv_group_of_layer=tuple(CODA_KV_GROUP_OF_LAYER),
    use_value_embeddings=USE_VALUE_EMBEDDINGS,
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
    attn_backend=ATTN_BACKEND,
    splash_block_size=SPLASH_BLOCK_SIZE,
    remat_trunk_blocks=REMAT_TRUNK_BLOCKS,
    m_stream_dtype=M_STREAM_DTYPE,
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
_dummy_model = LoomYAMv4Model(model_cfg)
_dummy_ids = jax.ShapeDtypeStruct((1, model_cfg.chunk_size), jnp.int32)
_param_shapes = jax.eval_shape(_dummy_model.init, jax.random.PRNGKey(0), _dummy_ids)["params"]
_counts = count_v4_parameters(_param_shapes)
print("\\n=== Loom-YAM v4 Architecture Audit (Sinkless + Gated VE + Scan Coda) ===")
print(
    f"  Physical layers : {model_cfg.n_physical_layers} ({model_cfg.n_trunk_blocks}x2 trunk + {model_cfg.n_coda_layers} Scan YOCO Coda) | "
    f"Effective layers: {model_cfg.n_exec_layers} (schedule={model_cfg.trunk_block_schedule})"
)
print(
    f"  Global MQA KV   : {model_cfg.n_global_kv_groups} groups x H_kv_glob={model_cfg.n_global_kv_heads} x d={model_cfg.head_dim} "
    f"-> {model_cfg.global_kv_bytes_per_token_bf16 / 1024:.2f} KiB/tok BF16 ({model_cfg.global_kv_bytes_per_token_bf16 / 2048:.2f} KiB/tok FP8) | "
    f"taps={model_cfg.kv_write_after_exec_blocks}"
)
print(
    f"  v4 Upgrades     : sinkless=True | value_embeddings={model_cfg.use_value_embeddings} | "
    f"xsa={model_cfg.attn_xsa_mode} | coda_rope={model_cfg.coda_rope} | "
    f"ffn_act_cap={model_cfg.ffn_act_cap} | muon_wd={train_cfg.muon_weight_decay}"
)
print(
    f"  TPU Exec cfg    : trunk_splash={model_cfg.trunk_uses_splash} | coda_splash={model_cfg.coda_uses_splash} | "
    f"remat_trunk_blocks={model_cfg.should_remat_trunk_blocks} | m_dtype={model_cfg.m_dtype} | "
    f"mamba3_chunk={model_cfg.mamba3_chunk_size}"
)
print(
    f"  Vocab: {model_cfg.vocab_size:,d} (tie={model_cfg.tie_embeddings}) | "
    f"doc_isolation_eos={model_cfg.eos_token_id} | donor_embed_dim={model_cfg.donor_embed_dim} | use_donor={_use_donor_inputs}"
)
for _k, _v in _counts.items():
  print(f"  {_k:22s}: {_v:>13,d} ({_v / 1e6:7.2f} M)")


''' + _PREFETCH_AND_SAMPLERS_SRC


CELL_11_V4_TRAIN_LOOP = (
    CELL_11_V3_TRAIN_LOOP
    .replace("init_loom_v3_train_state", "init_loom_v4_train_state")
    .replace("make_loom_v3_train_step", "make_loom_v4_train_step")
    .replace("make_loom_v3_eval_step", "make_loom_v4_eval_step")
    .replace("v3_window_loss", "v4_window_loss")
)

CELL_12_V4_PLOT_AND_GENERATE = (
    CELL_12_V3_PLOT_AND_GENERATE
    .replace("(v3)", "(v4)")
    .replace("Loom-YAM v3", "Loom-YAM v4")
    .replace("LoomYAMv3Config", "LoomYAMv4Config")
    .replace("LoomYAMv3Model", "LoomYAMv4Model")
)


def build_loom_v4_train_notebook() -> dict:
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
  loom_v4_body = _strip_yam_imports((YAM_DIR / "loom_v4.py").read_text(encoding="utf-8"))

  cells = [
      _code_cell(CELL_01_HYPERPARAMS, "cell-01-hyperparams"),
      _md_cell(
          "## Loom-YAM v4 — Kaggle TPU v5e-8 Training Notebook (Sinkless, Per-Layer Gated VE, Pure Post-Loop MQA, Scan Coda)\n\n"
          "Self-contained JAX/Flax training notebook for **Loom-YAM v4** (`small_100m`, "
          "`TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3)` → **12 physical / 30 effective layers**):\n"
          "1. **Zero `attn_sink` Anywhere:** Empirically validated by Kaggle `lse-sink-test` (<1.0% peak BOS mass across all 88 head-layers). "
          "Uses an exact `(doc_pos > 0)` zero-mask for strictly-causal (`s < t`) document starts.\n"
          "2. **Per-Layer Gated Value Embeddings (`ve_tables [6, V, 128]`):** `g0..g3` are shared between each physical Trunk block's "
          "short-context `V_loc` (via `128->256` head adapter + per-pass zero-init gate) and long-context `V_glob` (direct + zero-init gate); "
          "`g4, g5` serve the two tied YOCO Coda groups.\n"
          "3. **Pure Post-Loop 6-Group Global MQA (`(12, 12, 12, 12, 12, 12)`):** Zero trunk scan tap buffer; every global group taps at Trunk exit.\n"
          "4. **Scan-Compiled YOCO Coda (Zero Python `for` Loops):** Coda layers stacked via `nn.vmap` and scanned with `jax.lax.scan` "
          "(1 compiled XLA Coda graph instead of 4).\n"
          "5. **TPU v5e-8 Efficiency & Stability:** Native Pallas Splash Attention, no double-remat under Splash, BF16 `M` carry, "
          "per-branch SwiGLU softcap (`8.0`), Mamba-3 `chunk_size = 64`, and `MUON_WEIGHT_DECAY = 0.05`.",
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
          "# CELL 6: Muon+AdamW Optimizer, ZeRO-1 Sharding, Quota Guard & Orbax v4 Checkpointing\n"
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
          "# CELL 8: Loom Shared Primitives & Loom-YAM v4 (Sinkless, Gated VE, Scan Coda)\n"
          "# =============================================================================\n"
          + loom_v2_body + "\n\n" + loom_v3_body + "\n\n" + loom_v4_body,
          "cell-08-loom-v4",
      ),
      _code_cell(CELL_10_V4_DONOR_AND_PREFETCH, "cell-10-donor-prefetch"),
      _code_cell(CELL_11_V4_TRAIN_LOOP, "cell-11-train-loop"),
      _code_cell(CELL_12_V4_PLOT_AND_GENERATE, "cell-12-plot-generate"),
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
  nb = build_loom_v4_train_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v4 TPU v5e-8 Training notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
