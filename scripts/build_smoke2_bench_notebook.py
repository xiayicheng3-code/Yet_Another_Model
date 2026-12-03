"""Build a self-contained Kaggle TPU v5e-8 Smoke Run #2 Backend & Batch Benchmark notebook.

Compares attention backends (`online_einsum`, `splash`, `coda_splash`) and microbatching
(`B/dev=8 x grad_accum=2` vs. `B/dev=16 x grad_accum=1`, matched `262,144` tok/step) on
the updated hybrid Mamba-3 MIMO + Attention-only TPA KV + O(1)-depth `lax.scan` architecture.

Cell 1 (index 0) contains ALL benchmark settings. Each case runs on identical seed and
identical per-step token sequences, verifying loss parity across all backends while measuring:
  - Step-1 XLA JIT compile time (s)
  - Steady-state step latency (ms, median & p90) and throughput (tok/s)
  - Speedup vs. baseline (`online_einsum`, `B/dev=8 x 2`)
  - Exact XLA compiled HBM footprint (`memory_analysis()`) + live Device-0 HBM
  - Single-token FlashTPA + Mamba-3 MIMO autoregressive decode throughput

Usage:
  python scripts/build_smoke2_bench_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_smoke2_backend_bench_tpu_v5e8.ipynb"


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


CELL_0_SMOKE2_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: SMOKE RUN #2 — BACKEND & BATCH BENCHMARK (Edit ONLY this cell!)
# =============================================================================
# Benchmarks the updated hybrid YAM architecture (Mamba-3 MIMO Layer 0 per block +
# Attention-only Unified TPA KV + O(1)-depth jax.lax.scan) on Kaggle TPU v5e-8:
#   1. online_einsum  @ B/dev=8,  grad_accum=2  (previous baseline: 262,144 tok/step)
#   2. online_einsum  @ B/dev=16, grad_accum=1  (zero-accum speedup: 262,144 tok/step)
#   3. splash         @ B/dev=16, grad_accum=1  (full TPU Pallas Splash trunk + coda)
#   4. coda_splash    @ B/dev=16, grad_accum=1  (zero-copy einsum trunk + Pallas Splash coda)
#
# All cases share identical initial weights and identical per-step token sequences,
# verifying numerical parity while measuring JIT compile time, steady tok/s, and HBM.

# Preset to benchmark ("small_150m" recommended first; also supports "medium_400m", "full_800m")
MODEL_PRESET = "small_150m"
QUICK_TINY_TEST = False         # True = fast CPU smoke verification of all 4 cases

# --- 1. Benchmark Schedule ---
WARMUP_BENCH_STEPS = 2          # Step 1 compiles + runs; step 2 warms XLA pipeline
TIMED_STEPS = 20                # Number of steady-state timed steps per case
USE_MTP = False                 # Set True to also benchmark Soft-MTP + KVShare overhead
MTP_LOSS_WEIGHT = 0.3
USE_SOFT_MTP = True
MTP_KV_SHARE = True
RUN_DECODE_BENCH = True         # Also benchmark FlashTPA + Mamba-3 single-token decode
DECODE_PROMPT_LEN = 128
DECODE_GEN_TOKENS = 64
OUT_DIR = "/kaggle/working/yam_smoke2_bench"

# Cases to benchmark sequentially (all default to matched 16 seqs/chip/step = 262,144 tok/step on v5e-8)
BENCH_CASES = [
    {
        "name": "einsum_b8x2",
        "attn_backend": "online_einsum",
        "batch_per_dev": 8,
        "grad_accum": 2,
        "use_mamba3": True,
    },
    {
        "name": "einsum_b16x1",
        "attn_backend": "online_einsum",
        "batch_per_dev": 16,
        "grad_accum": 1,
        "use_mamba3": True,
    },
    {
        "name": "splash_b16x1",
        "attn_backend": "splash",
        "batch_per_dev": 16,
        "grad_accum": 1,
        "use_mamba3": True,
    },
    {
        "name": "coda_splash_b16x1",
        "attn_backend": "coda_splash",
        "batch_per_dev": 16,
        "grad_accum": 1,
        "use_mamba3": True,
    },
    # Optional: uncomment to compare pure-Attention (no Mamba-3) throughput in the same run!
    # {
    #     "name": "einsum_b16x1_no_mamba3",
    #     "attn_backend": "online_einsum",
    #     "batch_per_dev": 16,
    #     "grad_accum": 1,
    #     "use_mamba3": False,
    # },
]

# --- 2. Architecture (defaults shown for full_800m; overridden below by MODEL_PRESET) ---
VOCAB_SIZE = 50_304             # GPT-2 (50,257) padded to multiple of 128
SEQ_LEN = 2048                  # 16 chunks of CHUNK_SIZE=128
CHUNK_SIZE = 128                # Exact sliding-window size W and TPU Splash tile size

D_MODEL = 1024
N_LAYERS = 24
N_BLOCKS = 8
DROP_LAST_BLOCK_FROM_KV = True

MAMBA3_D_STATE = 64             # Mamba-3 MIMO state dim N (arXiv:2603.15569)
MAMBA3_EXPAND = 2               # d_inner = expand * d_model
MAMBA3_HEADDIM = 64             # Per-head feature dim P
MAMBA3_NGROUPS = 1              # Shared B/C groups (MVA)
MAMBA3_MIMO_RANK = 4            # R=4 MIMO (set 1 for SISO)
MAMBA3_ROPE_FRACTION = 0.5      # Complex-valued state transition via data-dependent RoPE
MAMBA3_CHUNK_SIZE = 32          # SSD sub-chunk C (32 * R=4 = 128 TPU v5e MXU tile)
MAMBA3_OUTPROJ_NORM = True      # Pre-gate headwise RMSNorm (Paper Sec. 3.4)

N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 128                  # Required multiple of 128 for TPU Pallas Splash
ROPE_FRACTION = 0.25
ROPE_THETA = 10_000.0
KV_CONV_KERNEL = 4
ATTN_GATE_MODE = "head"
D_FF = 3072

TPA_RANK_K = 8
TPA_RANK_V = 8
ATTNRES_KV_NOISE_STD = 0.1
KV_HOP_GAMMA = 1.0

USE_TN_GRAM = True
TN_GRAM_MAX_ORDER = 5
TN_GRAM_RANK = 1536
TN_GRAM_LAYERS = (1,)
TN_GRAM_CONV_KERNEL = 4

TIE_EMBEDDINGS = True
DTYPE = "bfloat16"
USE_CUSTOM_VJP_SCAN = True
REMAT_CODA_LAYERS = True

# --- 3. Optimizer Hyperparameters (held identical across all benchmark cases) ---
MUON_LR = 1e-3
ADAMW_LR = 3e-4
TN_GRAM_LR = 1e-3
MIN_LR_RATIO = 0.1
MUON_WEIGHT_DECAY = 0.01
ADAMW_WEIGHT_DECAY = 0.01
MUON_CONSISTENT_RMS = 0.2
GRAD_CLIP_NORM = 1.0
SEED = 42
AUTO_INSTALL_DEPS = True

# Apply scaling-ladder preset overrides (or QUICK_TINY_TEST)
_active_preset = "tiny" if QUICK_TINY_TEST else MODEL_PRESET
if _active_preset == "tiny":
  # Minimal TPU-Splash-compatible geometry (chunk_size=128, head_dim=128) for CPU smoke test
  VOCAB_SIZE = 256
  SEQ_LEN = 256
  CHUNK_SIZE = 128
  D_MODEL = 128
  N_LAYERS = 4
  N_BLOCKS = 2                  # 2 layers/block -> 1M+1A trunk, 1M+1A coda
  MAMBA3_D_STATE = 16
  MAMBA3_HEADDIM = 32           # 8 heads
  MAMBA3_CHUNK_SIZE = 32
  N_HEADS = 4
  N_KV_HEADS = 1
  HEAD_DIM = 128
  D_FF = 128
  TPA_RANK_K = 2
  TPA_RANK_V = 2
  USE_TN_GRAM = False
  TN_GRAM_RANK = 32
  TN_GRAM_LAYERS = ()
  DTYPE = "float32"
  REMAT_CODA_LAYERS = False
  WARMUP_BENCH_STEPS = 1
  TIMED_STEPS = 1
  DECODE_PROMPT_LEN = 8
  DECODE_GEN_TOKENS = 8
  BENCH_CASES = [
      {"name": "einsum_b1x2", "attn_backend": "online_einsum", "batch_per_dev": 1, "grad_accum": 2, "use_mamba3": True},
      {"name": "einsum_b2x1", "attn_backend": "online_einsum", "batch_per_dev": 2, "grad_accum": 1, "use_mamba3": True},
      {"name": "splash_b2x1", "attn_backend": "splash", "batch_per_dev": 2, "grad_accum": 1, "use_mamba3": True},
      {"name": "coda_splash_b2x1", "attn_backend": "coda_splash", "batch_per_dev": 2, "grad_accum": 1, "use_mamba3": True},
  ]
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
import inspect
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import flax
import flax.linen as nn
import optax

if AUTO_INSTALL_DEPS and not hasattr(optax.contrib, "muon"):
  print("Upgrading optax for optax.contrib.muon...", flush=True)
  subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "optax"])
  import importlib
  importlib.reload(optax)

assert hasattr(optax.contrib, "muon"), (
    "optax.contrib.muon not found. Set AUTO_INSTALL_DEPS = True in Cell 1 or upgrade optax."
)

if str(OUT_DIR).startswith("/kaggle/working") and not Path("/kaggle/working").exists():
  OUT_DIR = str((Path.cwd() / "yam_smoke2_bench").resolve())

# Do NOT enable persistent compilation cache during Smoke Run #2 so measured compile times
# accurately reflect fresh cold-start XLA compilation for each backend!
IS_CPU_BACKEND = jax.default_backend() == "cpu"
print(f"JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}")
print(f"Backend: {jax.default_backend()} | Devices ({jax.device_count()}): {jax.devices()}")


def get_device0_hbm_gib() -> tuple[float, float, float]:
  """Return `(in_use_gib, peak_gib, limit_gib)` on device 0 (0s on CPU)."""
  dev = jax.devices()[0]
  if hasattr(dev, "memory_stats"):
    stats = dev.memory_stats()
    if stats:
      gib = 1024**3
      return (
          stats.get("bytes_in_use", 0) / gib,
          stats.get("peak_bytes_in_use", 0) / gib,
          stats.get("bytes_limit", 0) / gib,
      )
  return 0.0, 0.0, 0.0


def get_compiled_hbm_gib(compiled_fn) -> dict[str, float]:
  """Extract exact per-executable HBM footprint from XLA `memory_analysis()`."""
  gib = 1024**3
  try:
    ma = compiled_fn.memory_analysis()
    if ma is None:
      return {}
    temp_b = getattr(ma, "temp_size_in_bytes", 0)
    arg_b = getattr(ma, "argument_size_in_bytes", 0)
    out_b = getattr(ma, "output_size_in_bytes", 0)
    alias_b = getattr(ma, "alias_size_in_bytes", 0)
    code_b = getattr(ma, "generated_code_size_in_bytes", 0)
    # Peak memory = live inputs + non-aliased outputs + temporary workspace + code
    peak_b = arg_b + max(out_b - alias_b, 0) + temp_b + code_b
    return {
        "xla_temp_gib": temp_b / gib,
        "xla_arg_gib": arg_b / gib,
        "xla_peak_gib": peak_b / gib,
    }
  except Exception:
    return {}


'''


CELL_CONFIG_FACTORY = '''\
def make_case_configs(case: dict[str, Any]) -> tuple[YAMConfig, TrainConfig]:
  """Build `(YAMConfig, TrainConfig)` for one Smoke Run #2 benchmark case."""
  total_bench_steps = WARMUP_BENCH_STEPS + TIMED_STEPS
  mcfg = YAMConfig(
      vocab_size=VOCAB_SIZE,
      seq_len=SEQ_LEN,
      chunk_size=CHUNK_SIZE,
      d_model=D_MODEL,
      n_layers=N_LAYERS,
      n_blocks=N_BLOCKS,
      drop_last_block_from_kv=DROP_LAST_BLOCK_FROM_KV,
      use_mamba3_first_layer=bool(case.get("use_mamba3", True)),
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
      mtp_loss_weight=MTP_LOSS_WEIGHT if USE_MTP else 0.0,
      use_soft_mtp=USE_SOFT_MTP,
      mtp_kv_share=MTP_KV_SHARE,
      tie_embeddings=TIE_EMBEDDINGS,
      dtype_str=DTYPE,
      attn_backend=case["attn_backend"],
      splash_interpret=IS_CPU_BACKEND,
      use_custom_vjp_scan=USE_CUSTOM_VJP_SCAN,
      remat_coda_layers=REMAT_CODA_LAYERS,
  )
  tcfg = TrainConfig(
      batch_size_per_device=int(case["batch_per_dev"]),
      grad_accum_steps=int(case["grad_accum"]),
      total_steps=max(total_bench_steps + 10, 100),
      warmup_steps=min(10, max(total_bench_steps, 1)),
      decay_steps=0,
      muon_lr=MUON_LR,
      adamw_lr=ADAMW_LR,
      tn_gram_lr=TN_GRAM_LR,
      min_lr_ratio=MIN_LR_RATIO,
      muon_weight_decay=MUON_WEIGHT_DECAY,
      adamw_weight_decay=ADAMW_WEIGHT_DECAY,
      muon_consistent_rms=MUON_CONSISTENT_RMS,
      grad_clip_norm=GRAD_CLIP_NORM,
      seed=SEED,
      log_every=1,
      ckpt_every=0,
      ckpt_dir=OUT_DIR,
      max_session_minutes=None,
  )
  return mcfg, tcfg


_ref_mcfg, _ref_tcfg = make_case_configs(BENCH_CASES[0])
print(
    f"Smoke Run #2 Preset: {_active_preset} | Cases: {[c['name'] for c in BENCH_CASES]} | "
    f"Mamba-3={_ref_mcfg.n_mamba_layers}M+{_ref_mcfg.n_attn_layers}A | MTP={USE_MTP}"
)
'''


CELL_SMOKE2_AUDIT = '''\
# =============================================================================
# CELL 9: Zero-RAM Parameter & Pre-Activation HBM Audit Across Benchmark Cases
# =============================================================================
mesh = make_data_mesh()
n_devices = mesh.size

_dummy_m = YAMModel(_ref_mcfg)
_dummy_ids = jax.ShapeDtypeStruct((1, _ref_mcfg.seq_len), jnp.int32)
_shapes = jax.eval_shape(_dummy_m.init, jax.random.PRNGKey(0), _dummy_ids)["params"]
_counts = count_parameters(_shapes)

print(
    f"=== YAM Hybrid ({_active_preset}): {_ref_mcfg.n_mamba_layers} Mamba-3 MIMO (R={_ref_mcfg.mamba3_mimo_rank}, "
    f"N={_ref_mcfg.mamba3_d_state}) + {_ref_mcfg.n_attn_layers} Joint-GQA Attn ==="
)
for _k, _v in _counts.items():
  print(f"  {_k:20s}: {_v:>13,d} ({_v / 1e6:7.2f} M)")

print("\\n=== Estimated HBM by Batch Size (before transient chunk activations) ===")
_seen_b = set()
for _case in BENCH_CASES:
  _b = int(_case["batch_per_dev"])
  _ga = int(_case["grad_accum"])
  if (_b, _ga, bool(_case.get("use_mamba3", True))) in _seen_b:
    continue
  _seen_b.add((_b, _ga, bool(_case.get("use_mamba3", True))))
  _mc, _ = make_case_configs(_case)
  _h = estimate_hbm_bytes(_mc, batch_size_per_device=_b, n_devices=n_devices)
  _eff_tok = _b * _ga * n_devices * _mc.seq_len
  print(
      f"  B/dev={_b:2d} x accum={_ga} ({_eff_tok:>7,d} tok/step, mamba3={_mc.use_mamba3_first_layer}): "
      f"est={_h['estimated_total_before_chunk_acts_gib']:.2f} / 15.75 GiB "
      f"(KV_ratio={_h['kv_compression_ratio']:.2f}x, SSM={_h['mamba3_ssm_state_mb_per_seq']:.2f} MiB/seq)"
  )
'''


CELL_SMOKE2_BENCH = '''\
# =============================================================================
# CELL 10: Run Backend & Microbatch Benchmark Suite (Identical Data & Seed)
# =============================================================================
# Pre-generate deterministic synthetic token steps so B/dev=8 x accum=2 and
# B/dev=16 x accum=1 process the EXACT same global sequences at every step!
_total_steps_bench = WARMUP_BENCH_STEPS + TIMED_STEPS
_max_seqs_per_step = max(int(c["batch_per_dev"]) * int(c["grad_accum"]) * n_devices for c in BENCH_CASES)
_rng_data = np.random.default_rng(SEED + 777)
_bench_tokens = [
    _rng_data.integers(0, VOCAB_SIZE, size=(_max_seqs_per_step, SEQ_LEN + 1), dtype=np.int32)
    for _ in range(_total_steps_bench)
]
print(
    f"Prepared {_total_steps_bench} shared synthetic steps ({WARMUP_BENCH_STEPS} warmup + "
    f"{TIMED_STEPS} timed) x up to {_max_seqs_per_step} seqs/step.",
    flush=True,
)


def run_bench_case(case: dict[str, Any]) -> dict[str, Any]:
  """Compile, warm up, time, and audit HBM for a single benchmark configuration."""
  name = case["name"]
  mcfg, tcfg = make_case_configs(case)
  b_dev = tcfg.batch_size_per_device
  g_acc = tcfg.grad_accum_steps
  g_batch = b_dev * n_devices
  seqs_per_step = g_acc * g_batch
  tok_per_step = seqs_per_step * mcfg.seq_len

  print("\\n" + "=" * 78, flush=True)
  print(
      f"CASE: {name} | backend={mcfg.attn_backend} | B/dev={b_dev} x accum={g_acc} "
      f"({tok_per_step:,d} tok/step) | mamba3={mcfg.use_mamba3_first_layer}",
      flush=True,
  )
  print("=" * 78, flush=True)

  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  state, optimizer, state_shardings = init_train_state(mcfg, tcfg, mesh)
  step, params, opt_state = state.step, state.params, state.opt_state
  train_step = make_train_step(mcfg, tcfg, optimizer, mesh, state_shardings)

  # Pre-shard step-0 batch to explicitly measure cold XLA lower+compile time & HBM
  def _make_xy(step_idx: int):
    arr = _bench_tokens[step_idx][:seqs_per_step]
    x_np = arr[:, :-1].reshape(g_acc, g_batch, mcfg.seq_len)
    y_np = arr[:, 1:].reshape(g_acc, g_batch, mcfg.seq_len)
    return jax.device_put(x_np, batch_sharding), jax.device_put(y_np, batch_sharding)

  x0, y0 = _make_xy(0)
  t_comp0 = time.perf_counter()
  lowered = train_step.lower(step, params, opt_state, x0, y0)
  hlo_lines = len(lowered.as_text().splitlines())
  compiled = lowered.compile()
  compile_s = time.perf_counter() - t_comp0
  xla_mem = get_compiled_hbm_gib(compiled)
  print(
      f"  [compile] {compile_s:.2f}s | StableHLO={hlo_lines:,d} lines"
      + (
          f" | XLA peak={xla_mem['xla_peak_gib']:.2f} GiB (temp={xla_mem['xla_temp_gib']:.2f} GiB)"
          if xla_mem
          else ""
      ),
      flush=True,
  )

  step_times_s: list[float] = []
  losses: list[float] = []
  kv_ratios: list[float] = []
  gnorms: list[float] = []

  for i in range(_total_steps_bench):
    xi, yi = (x0, y0) if i == 0 else _make_xy(i)
    jax.block_until_ready(xi)
    t_s0 = time.perf_counter()
    step, params, opt_state, metrics = compiled(step, params, opt_state, xi, yi)
    jax.block_until_ready(metrics["loss"])
    dt_s = time.perf_counter() - t_s0

    l_val = float(metrics["loss"])
    gn_val = float(metrics["grad_norm"])
    kv_val = float(metrics["kv_grad_ratio"])
    losses.append(l_val)
    gnorms.append(gn_val)
    kv_ratios.append(kv_val)
    if i >= WARMUP_BENCH_STEPS:
      step_times_s.append(dt_s)
    if i == 0 or i == WARMUP_BENCH_STEPS or i == _total_steps_bench - 1:
      tag = "warmup" if i < WARMUP_BENCH_STEPS else "timed "
      print(
          f"  [{tag} step {i+1:2d}/{_total_steps_bench}] {dt_s*1e3:7.1f} ms | "
          f"{tok_per_step / max(dt_s, 1e-6):>10,.0f} tok/s | loss {l_val:.5f} | "
          f"gnorm {gn_val:.3f} | kv_g0/gL {kv_val:.2f}",
          flush=True,
      )

  in_use_gib, peak_gib, limit_gib = get_device0_hbm_gib()
  med_s = float(np.median(step_times_s))
  p90_s = float(np.percentile(step_times_s, 90))
  steady_tok_s = tok_per_step / max(med_s, 1e-6)
  print(
      f"  => Steady median: {med_s*1e3:.1f} ms (p90 {p90_s*1e3:.1f} ms) | "
      f"{steady_tok_s:,.0f} tok/s | Device0 HBM in_use={in_use_gib:.2f} GiB (running peak={peak_gib:.2f}/{limit_gib:.2f} GiB)",
      flush=True,
  )

  # Cleanly release TPU HBM & compiled executable before next case
  del state, params, opt_state, optimizer, train_step, lowered, compiled, x0, y0
  gc.collect()
  jax.clear_caches()

  return {
      "name": name,
      "status": "ok",
      "attn_backend": mcfg.attn_backend,
      "batch_per_dev": b_dev,
      "grad_accum": g_acc,
      "use_mamba3": mcfg.use_mamba3_first_layer,
      "tok_per_step": tok_per_step,
      "hlo_lines": hlo_lines,
      "compile_s": compile_s,
      "median_step_ms": med_s * 1e3,
      "p90_step_ms": p90_s * 1e3,
      "steady_tok_s": steady_tok_s,
      "step1_loss": losses[0],
      "final_loss": losses[-1],
      "final_gnorm": gnorms[-1],
      "kv_ratio_last": kv_ratios[-1],
      "xla_peak_gib": xla_mem.get("xla_peak_gib", 0.0),
      "xla_temp_gib": xla_mem.get("xla_temp_gib", 0.0),
      "live_in_use_gib": in_use_gib,
      "live_peak_gib": peak_gib,
  }


def run_bench_case_safe(case: dict[str, Any]) -> dict[str, Any]:
  """Run a single benchmark case without letting an OOM abort remaining backend cases."""
  try:
    return run_bench_case(case)
  except Exception as exc:
    msg = str(exc).splitlines()[0][:200]
    print(f"  [FAILED] {case['name']}: {type(exc).__name__}: {msg}", flush=True)
    gc.collect()
    jax.clear_caches()
    return {
        "name": case["name"],
        "status": "error",
        "error": f"{type(exc).__name__}: {msg}",
        "attn_backend": case["attn_backend"],
        "batch_per_dev": int(case["batch_per_dev"]),
        "grad_accum": int(case["grad_accum"]),
        "use_mamba3": bool(case.get("use_mamba3", USE_MAMBA3_FIRST_LAYER)),
        "tok_per_step": 0,
        "hlo_lines": 0,
        "compile_s": 0.0,
        "median_step_ms": 0.0,
        "p90_step_ms": 0.0,
        "steady_tok_s": 0.0,
        "step1_loss": float("nan"),
        "final_loss": float("nan"),
        "final_gnorm": float("nan"),
        "kv_ratio_last": float("nan"),
        "xla_peak_gib": 0.0,
        "xla_temp_gib": 0.0,
        "live_in_use_gib": 0.0,
        "live_peak_gib": 0.0,
    }


bench_results = [run_bench_case_safe(c) for c in BENCH_CASES]
'''


CELL_SMOKE2_DECODE_AND_REPORT = '''\
# =============================================================================
# CELL 11: FlashTPA + Mamba-3 Decode Bench, Summary Table, Plots & JSON Export
# =============================================================================
decode_summary: dict[str, Any] = {}
if RUN_DECODE_BENCH:
  _dcfg, _ = make_case_configs(BENCH_CASES[0])
  _dmodel = YAMModel(_dcfg)
  _dummy_tok = jnp.zeros((1, _dcfg.seq_len), dtype=jnp.int32)
  _dparams = _dmodel.init(jax.random.PRNGKey(SEED), _dummy_tok)["params"]
  _replicated = NamedSharding(mesh, P())
  _dparams = jax.tree.map(
      lambda x: jax.device_put(x.astype(_dcfg.dtype) if x.size > 65_536 else x, _replicated),
      _dparams,
  )
  _prompt = jax.random.randint(
      jax.random.PRNGKey(123), (1, DECODE_PROMPT_LEN), 0, _dcfg.vocab_size
  )
  _cache = init_decode_cache(bsz=1, max_len=DECODE_PROMPT_LEN + DECODE_GEN_TOKENS, cfg=_dcfg)
  _dec_fn = jax.jit(lambda p, tok, c: decode_step(p, tok, c, _dcfg))

  _t_dc0 = time.perf_counter()
  _logits, _cache = _dec_fn(_dparams, _prompt[:, 0:1], _cache)
  jax.block_until_ready(_logits)
  _dec_compile_s = time.perf_counter() - _t_dc0

  for _t in range(1, DECODE_PROMPT_LEN):
    _logits, _cache = _dec_fn(_dparams, _prompt[:, _t : _t + 1], _cache)
  jax.block_until_ready(_logits)

  _t_gen0 = time.perf_counter()
  _gen_ids = []
  for _ in range(DECODE_GEN_TOKENS):
    _nxt = jnp.argmax(_logits[:, 0, :], axis=-1, keepdims=True).astype(jnp.int32)
    _gen_ids.append(int(_nxt[0, 0]))
    _logits, _cache = _dec_fn(_dparams, _nxt, _cache)
  jax.block_until_ready(_logits)
  _gen_dt = time.perf_counter() - _t_gen0
  _dec_tok_s = DECODE_GEN_TOKENS / max(_gen_dt, 1e-6)
  decode_summary = {
      "prompt_len": DECODE_PROMPT_LEN,
      "gen_tokens": DECODE_GEN_TOKENS,
      "compile_s": _dec_compile_s,
      "decode_tok_s": _dec_tok_s,
      "ms_per_tok": 1e3 * _gen_dt / max(DECODE_GEN_TOKENS, 1),
  }
  print(
      f"\\n[Decode] FlashTPA + Mamba-3 MIMO (B=1): {_dec_tok_s:.1f} tok/s "
      f"({decode_summary['ms_per_tok']:.2f} ms/tok, JIT {_dec_compile_s:.2f}s)",
      flush=True,
  )
  del _dparams, _cache, _dec_fn
  gc.collect()

# --- Summary Table ---
ok_results = [r for r in bench_results if r.get("status") == "ok"]
base = ok_results[0] if ok_results else None
print("\\n" + "#" * 102)
print(f"  SMOKE RUN #2 — YAM HYBRID MAMBA-3 BACKEND & BATCH BENCHMARK ({_active_preset}, {n_devices} dev)")
print("#" * 102)
print(
    f"  {'Case':20s} | {'Backend':13s} | {'B x GA':7s} | {'Compile':>8s} | {'Step ms':>8s} | "
    f"{'Steady tok/s':>12s} | {'Speedup':>8s} | {'XLA HBM':>8s} | {'dLoss1':>8s}"
)
print("-" * 102)
for r in bench_results:
  if r.get("status") != "ok":
    print(
        f"  {r['name']:20s} | {r['attn_backend']:13s} | {r['batch_per_dev']:>2d} x {r['grad_accum']:<2d} | "
        f"FAILED ({r.get('error', 'error')[:50]})"
    )
    continue
  sp = r["steady_tok_s"] / max(base["steady_tok_s"], 1e-6)
  dl1 = abs(r["step1_loss"] - base["step1_loss"])
  hbm_str = f"{r['xla_peak_gib']:5.2f} GiB" if r["xla_peak_gib"] > 0 else "   n/a  "
  print(
      f"  {r['name']:20s} | {r['attn_backend']:13s} | {r['batch_per_dev']:>2d} x {r['grad_accum']:<2d} | "
      f"{r['compile_s']:>6.1f} s | {r['median_step_ms']:>6.1f}ms | {r['steady_tok_s']:>12,.0f} | "
      f"{sp:>7.2f}x | {hbm_str:>8s} | {dl1:>8.2e}"
  )
print("-" * 102)
if ok_results:
  best = max(ok_results, key=lambda r: r["steady_tok_s"])
  print(
      f"  WINNER: {best['name']} ({best['attn_backend']}, B/dev={best['batch_per_dev']} x {best['grad_accum']}) -> "
      f"{best['steady_tok_s']:,.0f} tok/s ({best['steady_tok_s'] / max(base['steady_tok_s'], 1e-6):.2f}x vs {base['name']})"
  )
else:
  print("  NO CASES SUCCEEDED — inspect errors above.")
print("#" * 102)

smoke2_report = {
    "preset": _active_preset,
    "n_devices": n_devices,
    "use_mtp": USE_MTP,
    "cases": bench_results,
    "decode": decode_summary,
}
try:
  _out_json = Path(OUT_DIR) / "smoke2_bench_results.json"
  _out_json.parent.mkdir(parents=True, exist_ok=True)
  _out_json.write_text(json.dumps(smoke2_report, indent=2), encoding="utf-8")
  print(f"Saved Smoke Run #2 report -> {_out_json}")
except Exception as _e:
  print(f"Note: could not write smoke2_bench_results.json ({_e})")

try:
  import matplotlib.pyplot as plt

  names = [r["name"] for r in ok_results]
  toks = [r["steady_tok_s"] / 1e3 for r in ok_results]
  comps = [r["compile_s"] for r in ok_results]
  hbms = [r["xla_peak_gib"] for r in ok_results]

  fig, axes = plt.subplots(1, 3, figsize=(15, 4))
  axes[0].bar(names, toks, color="tab:blue")
  axes[0].set_title("Steady-State Throughput (k tok/s)")
  axes[0].tick_params(axis="x", rotation=20)
  axes[0].grid(axis="y", alpha=0.3)

  axes[1].bar(names, comps, color="tab:orange")
  axes[1].set_title("Cold XLA Compile Time (s)")
  axes[1].tick_params(axis="x", rotation=20)
  axes[1].grid(axis="y", alpha=0.3)

  axes[2].bar(names, hbms, color="tab:green")
  axes[2].set_title("XLA Peak HBM per Chip (GiB)")
  axes[2].tick_params(axis="x", rotation=20)
  axes[2].grid(axis="y", alpha=0.3)

  plt.tight_layout()
  plt.show()
except Exception:
  pass
'''


def build_smoke2_notebook() -> dict:
  config_body = _strip_yam_imports((YAM_DIR / "config.py").read_text())
  nn_ops_body = _strip_yam_imports((YAM_DIR / "nn_ops.py").read_text())
  tn_gram_body = _strip_yam_imports((YAM_DIR / "tn_gram.py").read_text())
  tpa_kv_body = _strip_yam_imports((YAM_DIR / "tpa_kv.py").read_text())
  attention_body = _strip_yam_imports((YAM_DIR / "attention.py").read_text())
  mamba3_body = _strip_yam_imports((YAM_DIR / "mamba3.py").read_text())
  model_body = _strip_yam_imports((YAM_DIR / "model.py").read_text())
  optim_body = _strip_yam_imports((YAM_DIR / "optim.py").read_text())
  train_body = _strip_yam_imports((YAM_DIR / "train.py").read_text())

  cells = [
      _code_cell(CELL_0_SMOKE2_HYPERPARAMS, "cell-01-smoke2-hyperparams"),
      _md_cell(
          "## Yet Another Model (YAM) — Smoke Run #2: Mamba-3 Hybrid Backend & Batch Benchmark (TPU v5e-8)\n\n"
          "Hit **Run All** after editing **Cell 1** above. Benchmarks the updated **hybrid Mamba-3 MIMO** "
          "(Layer 0 per block) + **Attention-only Unified TPA KV** + **O(1)-depth `lax.scan`** architecture across:\n"
          "1. `online_einsum` @ `B/dev = 8, grad_accum = 2` (previous baseline)\n"
          "2. `online_einsum` @ `B/dev = 16, grad_accum = 1` (zero-accum speedup, matched `262,144` tok/step)\n"
          "3. `splash` @ `B/dev = 16, grad_accum = 1` (full TPU Pallas Splash in trunk + coda)\n"
          "4. `coda_splash` @ `B/dev = 16, grad_accum = 1` (zero-copy `online_einsum` trunk + Pallas Splash coda)\n\n"
          "Every case runs on identical seed and identical token sequences, reporting cold XLA compile time, "
          "steady-state `tok/s`, XLA peak HBM (`memory_analysis()`), step-1 loss parity, and single-token "
          "FlashTPA + Mamba-3 decode speed.",
          "cell-01b-overview",
      ),
      _code_cell(
          CELL_ENV_AND_CONFIG + "\n" + config_body + "\n\n" + CELL_CONFIG_FACTORY,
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
          "# CELL 5: Unified Global TPA KV Writer (Attention Layers Only)\n"
          "# =============================================================================\n"
          + tpa_kv_body,
          "cell-05-tpa-kv",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 6: Joint-Softmax GQA (`online_einsum`, `splash`, `coda_splash`) & FlashTPA\n"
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
          "# CELL 7: YAMModel, O(1)-Depth Block Scan, Custom VJP & FlashTPA Decode\n"
          "# =============================================================================\n"
          + model_body,
          "cell-07-model",
      ),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 8: Muon+AdamW Optimizer & Explicit shard_map ZeRO-1 Harness\n"
          "# =============================================================================\n"
          + optim_body
          + "\n\n"
          + train_body,
          "cell-08-optim-train",
      ),
      _code_cell(CELL_SMOKE2_AUDIT, "cell-09-smoke2-audit"),
      _code_cell(CELL_SMOKE2_BENCH, "cell-10-smoke2-bench"),
      _code_cell(CELL_SMOKE2_DECODE_AND_REPORT, "cell-11-smoke2-report"),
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
  nb = build_smoke2_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote self-contained Smoke Run #2 benchmark notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
