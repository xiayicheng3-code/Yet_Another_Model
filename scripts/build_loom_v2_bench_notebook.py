"""Build the self-contained Loom-YAM v2 Kernel & Throughput Smoke Benchmark notebook.

Runs unmodified on:
  - Kaggle TPU v5e-8 (`bfloat16`, 8 x 16 GB HBM)
  - Kaggle CUDA T4x2 (`float16` auto-detected on Turing, 2 x 16 GB VRAM)
  - Local CPU (`float32`, QUICK_TINY_TEST = True)

Compares:
  1. `yam_v1_baseline`    : YAM v1 (Block AttnRes + Mamba-3 P=64 + TPA-KV)
  2. `loom_v2_dk32_fused` : Loom-YAM v2 (d_k=32, shared D_r, Mamba-3 P=128, M->TPA, fused FFN->M + 2-branch Engram gate)
  3. `loom_v2_dk64_fused` : Loom-YAM v2 (d_k=64 matrix memory slots)
  4. `loom_v2_dk32_kron`  : Loom-YAM v2 (d_k=32, rank-8 Kronecker FFN->M + soft-capped SwiGLU)

Usage:
  python scripts/build_loom_v2_bench_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_DIR = REPO_ROOT / "yam"
OUT_PATH = REPO_ROOT / "notebooks" / "yam_loom_v2_bench_tpu_v5e8.ipynb"


def _strip_yam_imports(src: str) -> str:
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


CELL_0_HYPERPARAMS = '''\
# =============================================================================
# CELL 1: LOOM-YAM v2 KERNEL & THROUGHPUT BENCHMARK CONFIG (Edit ONLY here!)
# =============================================================================
# Compares YAM v1 (Block AttnRes) vs. Loom-YAM v2 (Dual-Stream M [d_k, 128],
# shared D_r control bottleneck, strictly causal LoomMHA + o_bypass, Mamba-3 P=128,
# M -> TPAGlobalKVWriter, fused vs. Kronecker FFN -> M, and 2-branch noise-aware
# External Engram gate) on Kaggle TPU v5e-8 OR Kaggle CUDA T4x2!

# Preset:
#   "tiny"       -> ~1M   (~20s CPU/GPU/TPU sanity check)
#   "small_150m" -> ~120M (fast TPU v5e-8 / T4x2 kernel & HBM comparison)
#   "full_400m"  -> ~380M non-embed target backbone (TPU v5e-8)
MODEL_PRESET = "small_150m"
QUICK_TINY_TEST = False

# Compute dtype:
#   "auto"     -> "bfloat16" on TPU / Ampere+ GPU, "float16" on Turing T4 GPU, "float32" on CPU
#   or explicit "bfloat16" / "float16" / "float32"
DTYPE = "auto"

# Batch & benchmark steps:
# On TPU v5e-8 (8 chips): B/dev=8 x accum=1 = 64 seqs/step (or B/dev=16 x 1 = 128 seqs/step)
# On CUDA T4x2 (2 GPUs):  auto-clamped to B/dev=2 if BATCH_PER_DEV > 4 and backend == "gpu"
BATCH_PER_DEV = 8
GRAD_ACCUM = 1
WARMUP_BENCH_STEPS = 2
TIMED_STEPS = 10

# Cases to benchmark back-to-back (identical seed & synthetic token batches):
BENCH_CASES = [
    {"name": "yam_v1_baseline",    "arch": "yam_v1"},
    {"name": "loom_v2_dk32_fused", "arch": "loom_v2", "loom_d_k": 32, "ffn_m_mode": "fused_full", "ffn_act_cap": 0.0},
    {"name": "loom_v2_dk64_fused", "arch": "loom_v2", "loom_d_k": 64, "ffn_m_mode": "fused_full", "ffn_act_cap": 0.0},
    {"name": "loom_v2_dk32_kron",  "arch": "loom_v2", "loom_d_k": 32, "ffn_m_mode": "kronecker",  "ffn_act_cap": 30.0},
]

# Shared model & optimizer settings
USE_EXTERNAL_ENGRAM = True      # Exercises Layer-2 two-branch [2+3-gram] + [2-gram] noise-aware gate
MUON_LR = 1e-3
ADAMW_LR = 3e-4
TN_GRAM_LR = 1e-3
SEED = 42
OUT_DIR = "/kaggle/working/loom_v2_bench"
AUTO_INSTALL_DEPS = True

_active_preset = "tiny" if QUICK_TINY_TEST else MODEL_PRESET
if _active_preset == "tiny":
  BATCH_PER_DEV = 2
  GRAD_ACCUM = 1
  WARMUP_BENCH_STEPS = 1
  TIMED_STEPS = 2
  BENCH_CASES = [
      {"name": "yam_v1_baseline",    "arch": "yam_v1"},
      {"name": "loom_v2_dk16_fused", "arch": "loom_v2", "loom_d_k": 16, "ffn_m_mode": "fused_full", "ffn_act_cap": 0.0},
      {"name": "loom_v2_dk16_kron",  "arch": "loom_v2", "loom_d_k": 16, "ffn_m_mode": "kronecker",  "ffn_act_cap": 30.0},
  ]
'''


CELL_ENV = '''\
# =============================================================================
# CELL 2: Environment, TPU/CUDA Auto-Detection & Helpers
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
from dataclasses import dataclass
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

if AUTO_INSTALL_DEPS and not hasattr(optax.contrib, "muon"):
  print("Upgrading optax for optax.contrib.muon...", flush=True)
  subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "optax"])
  import importlib
  importlib.reload(optax)

_backend = jax.default_backend()
_devs = jax.devices()
_dev_kind = str(getattr(_devs[0], "device_kind", "")).lower()

if DTYPE == "auto":
  if _backend == "tpu":
    ACTIVE_DTYPE = "bfloat16"
  elif _backend == "gpu":
    # Turing T4 lacks native BF16 Tensor Cores -> use float16; Ampere/Hopper/Blackwell use bfloat16
    ACTIVE_DTYPE = "float16" if ("t4" in _dev_kind or "2080" in _dev_kind or "p100" in _dev_kind) else "bfloat16"
  else:
    ACTIVE_DTYPE = "float32"
else:
  ACTIVE_DTYPE = DTYPE

if _backend == "gpu" and not QUICK_TINY_TEST and BATCH_PER_DEV > 4 and ("t4" in _dev_kind):
  print(f"[T4 guard] Clamping BATCH_PER_DEV {BATCH_PER_DEV} -> 2 for 16 GB T4 VRAM", flush=True)
  BATCH_PER_DEV = 2

if not QUICK_TINY_TEST:
  _jax_cache = Path("/kaggle/working/.jax_cache" if Path("/kaggle/working").exists() else ".jax_cache")
  _jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(_jax_cache.resolve()))

print(f"JAX {jax.__version__} | Flax {flax.__version__} | Optax {optax.__version__}")
print(f"Backend: {_backend} | Device kind: {_dev_kind or 'cpu'} | Count: {len(_devs)} | Dtype: {ACTIVE_DTYPE}")


def get_compiled_hbm_gib(compiled_fn) -> dict[str, float]:
  try:
    ma = compiled_fn.memory_analysis()
    if ma is None:
      return {}
    temp = float(getattr(ma, "temp_size_in_bytes", 0)) / (1024**3)
    args = float(getattr(ma, "argument_size_in_bytes", 0)) / (1024**3)
    outs = float(getattr(ma, "output_size_in_bytes", 0)) / (1024**3)
    alias = float(getattr(ma, "alias_size_in_bytes", 0)) / (1024**3)
    peak = temp + args + outs - alias
    return {"xla_peak_gib": peak, "xla_temp_gib": temp}
  except Exception:
    return {}
'''


CELL_BENCH_RUNNER = '''\
# =============================================================================
# CELL 10: Run Loom-YAM v2 vs. YAM v1 Kernel & Throughput Benchmark Suite
# =============================================================================
mesh = make_data_mesh()
n_devices = mesh.size
global_batch = BATCH_PER_DEV * n_devices
seqs_per_step = GRAD_ACCUM * global_batch

if _active_preset == "tiny":
  _ref_vocab, _ref_seq = 256, 32
elif _active_preset == "small_150m":
  _ref_vocab, _ref_seq = 50_304, 2048
else:
  _ref_vocab, _ref_seq = 32_768, 2048

_total_steps_bench = WARMUP_BENCH_STEPS + TIMED_STEPS
_rng_data = np.random.default_rng(SEED + 777)
_bench_tokens = [
    _rng_data.integers(0, _ref_vocab, size=(seqs_per_step, _ref_seq + 1), dtype=np.int32)
    for _ in range(_total_steps_bench)
]
print(
    f"Prepared {_total_steps_bench} shared synthetic steps ({WARMUP_BENCH_STEPS} warmup + {TIMED_STEPS} timed) "
    f"x {seqs_per_step} seqs/step x seq_len={_ref_seq} ({seqs_per_step * _ref_seq:,d} tok/step).",
    flush=True,
)


def _make_train_cfg() -> TrainConfig:
  return TrainConfig(
      batch_size_per_device=BATCH_PER_DEV,
      grad_accum_steps=GRAD_ACCUM,
      total_steps=_total_steps_bench + 10,
      warmup_steps=1,
      decay_steps=1,
      muon_lr=MUON_LR,
      adamw_lr=ADAMW_LR,
      tn_gram_lr=TN_GRAM_LR,
      seed=SEED,
  )


def run_bench_case(case: dict[str, Any]) -> dict[str, Any]:
  name = case["name"]
  arch = case["arch"]
  tcfg = _make_train_cfg()
  batch_sharding = NamedSharding(mesh, P(None, "data", None))

  print("\\n" + "=" * 82, flush=True)
  print(f"CASE: {name} | arch={arch} | preset={_active_preset} | dtype={ACTIVE_DTYPE}", flush=True)
  print("=" * 82, flush=True)

  if arch == "yam_v1":
    v1_dtype = "float32" if ACTIVE_DTYPE == "float32" else "bfloat16"
    if _active_preset == "tiny":
      mcfg = YAMConfig.tiny_for_test(use_tn_gram=False, dtype_str=v1_dtype)
    elif _active_preset == "small_150m":
      mcfg = YAMConfig.small_150m(use_tn_gram=False, dtype_str=v1_dtype)
    else:
      mcfg = YAMConfig.default_800m(vocab_size=_ref_vocab, use_tn_gram=False, dtype_str=v1_dtype)
    st, opt, sh = init_train_state(mcfg, tcfg, mesh)
    step, params, opt_state = st.step, st.params, st.opt_state
    p_counts = count_parameters(params)
    non_embed_m = (p_counts["total"] - p_counts["embed"]) / 1e6
    total_m = p_counts["total"] / 1e6
    train_step = make_train_step(mcfg, tcfg, opt, mesh, sh)
  else:
    overrides = dict(
        loom_d_k=int(case["loom_d_k"]),
        ffn_m_mode=case["ffn_m_mode"],
        ffn_act_cap=float(case.get("ffn_act_cap", 0.0)),
        use_external_engram=USE_EXTERNAL_ENGRAM,
        dtype_str=ACTIVE_DTYPE,
    )
    if _active_preset == "tiny":
      mcfg = LoomYAMConfig.tiny_for_test(**overrides)
    elif _active_preset == "small_150m":
      mcfg = LoomYAMConfig.small_150m(**overrides)
    else:
      mcfg = LoomYAMConfig.full_400m(**overrides)
    (step, params, opt_state), opt, sh = init_loom_train_state(mcfg, tcfg, mesh)
    p_counts = count_loom_parameters(params)
    non_embed_m = p_counts["non_embed"] / 1e6
    total_m = p_counts["total"] / 1e6
    train_step = make_loom_train_step(mcfg, tcfg, opt, mesh, sh)

  print(f"  [params] non_embed={non_embed_m:.2f}M | total={total_m:.2f}M", flush=True)
  tok_per_step = seqs_per_step * mcfg.seq_len

  def _make_xy(idx: int):
    arr = _bench_tokens[idx]
    x_np = arr[:, :-1].reshape(GRAD_ACCUM, global_batch, mcfg.seq_len)
    y_np = arr[:, 1:].reshape(GRAD_ACCUM, global_batch, mcfg.seq_len)
    return jax.device_put(x_np, batch_sharding), jax.device_put(y_np, batch_sharding)

  x0, y0 = _make_xy(0)
  t_c0 = time.perf_counter()
  lowered = train_step.lower(step, params, opt_state, x0, y0)
  hlo_lines = len(lowered.as_text().splitlines())
  compiled = lowered.compile()
  compile_s = time.perf_counter() - t_c0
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
    losses.append(l_val)
    gnorms.append(gn_val)
    if i >= WARMUP_BENCH_STEPS:
      step_times_s.append(dt_s)
    if i == 0 or i == WARMUP_BENCH_STEPS or i == _total_steps_bench - 1:
      tag = "warmup" if i < WARMUP_BENCH_STEPS else "timed "
      print(
          f"  [{tag} step {i+1:2d}/{_total_steps_bench}] {dt_s*1e3:7.1f} ms | "
          f"{tok_per_step / max(dt_s, 1e-6):>10,.0f} tok/s | loss {l_val:.4f} | gnorm {gn_val:.3f}",
          flush=True,
      )

  med_s = float(np.median(step_times_s))
  p90_s = float(np.percentile(step_times_s, 90))
  steady_tok_s = tok_per_step / max(med_s, 1e-6)
  print(f"  => Steady median: {med_s*1e3:.1f} ms (p90 {p90_s*1e3:.1f} ms) | {steady_tok_s:,.0f} tok/s", flush=True)

  del params, opt_state, opt, train_step, lowered, compiled, x0, y0
  gc.collect()
  jax.clear_caches()

  return {
      "name": name,
      "status": "ok",
      "arch": arch,
      "non_embed_m": non_embed_m,
      "total_m": total_m,
      "hlo_lines": hlo_lines,
      "compile_s": compile_s,
      "median_step_ms": med_s * 1e3,
      "p90_step_ms": p90_s * 1e3,
      "steady_tok_s": steady_tok_s,
      "step1_loss": losses[0],
      "final_loss": losses[-1],
      "final_gnorm": gnorms[-1],
      "xla_peak_gib": xla_mem.get("xla_peak_gib", 0.0),
      "xla_temp_gib": xla_mem.get("xla_temp_gib", 0.0),
  }


def run_bench_case_safe(case: dict[str, Any]) -> dict[str, Any]:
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
        "arch": case["arch"],
        "non_embed_m": 0.0,
        "total_m": 0.0,
        "hlo_lines": 0,
        "compile_s": 0.0,
        "median_step_ms": 0.0,
        "p90_step_ms": 0.0,
        "steady_tok_s": 0.0,
        "step1_loss": float("nan"),
        "final_loss": float("nan"),
        "final_gnorm": float("nan"),
        "xla_peak_gib": 0.0,
        "xla_temp_gib": 0.0,
    }


bench_results = [run_bench_case_safe(c) for c in BENCH_CASES]
'''


CELL_REPORT = '''\
# =============================================================================
# CELL 11: Summary Table, Plots & JSON Export
# =============================================================================
ok_results = [r for r in bench_results if r.get("status") == "ok"]
base = ok_results[0] if ok_results else None

print("\\n" + "#" * 106)
print(f"  LOOM-YAM v2 KERNEL & THROUGHPUT BENCHMARK ({_active_preset}, {_backend} x {n_devices}, {ACTIVE_DTYPE})")
print("#" * 106)
print(
    f"  {'Case':20s} | {'NonEmb':>7s} | {'Compile':>8s} | {'Step ms':>8s} | "
    f"{'Steady tok/s':>12s} | {'Rel Spd':>7s} | {'XLA HBM':>8s} | {'Loss1':>7s}"
)
print("-" * 106)
for r in bench_results:
  if r.get("status") != "ok":
    print(f"  {r['name']:20s} | FAILED ({r.get('error', 'error')[:65]})")
    continue
  rel = r["steady_tok_s"] / max(base["steady_tok_s"], 1e-6)
  hbm = f"{r['xla_peak_gib']:5.2f} GiB" if r["xla_peak_gib"] > 0 else "   n/a  "
  print(
      f"  {r['name']:20s} | {r['non_embed_m']:6.1f}M | {r['compile_s']:>6.1f} s | "
      f"{r['median_step_ms']:>6.1f}ms | {r['steady_tok_s']:>12,.0f} | {rel:>6.2f}x | "
      f"{hbm:>8s} | {r['step1_loss']:>7.3f}"
  )
print("#" * 106)

report = {
    "preset": _active_preset,
    "backend": _backend,
    "n_devices": n_devices,
    "dtype": ACTIVE_DTYPE,
    "cases": bench_results,
}
try:
  out_json = Path(OUT_DIR) / "loom_v2_bench_results.json"
  out_json.parent.mkdir(parents=True, exist_ok=True)
  out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
  print(f"Saved report -> {out_json}")
except Exception as _e:
  print(f"Note: could not write report ({_e})")

try:
  import matplotlib.pyplot as plt

  names = [r["name"] for r in ok_results]
  toks = [r["steady_tok_s"] / 1e3 for r in ok_results]
  comps = [r["compile_s"] for r in ok_results]
  hbms = [r["xla_peak_gib"] for r in ok_results]

  fig, axes = plt.subplots(1, 3, figsize=(15, 4))
  axes[0].bar(names, toks, color="tab:blue")
  axes[0].set_title("Steady Throughput (k tok/s)")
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


def build_loom_v2_notebook() -> dict:
  config_body = _strip_yam_imports((YAM_DIR / "config.py").read_text())
  nn_ops_body = _strip_yam_imports((YAM_DIR / "nn_ops.py").read_text())
  tn_gram_body = _strip_yam_imports((YAM_DIR / "tn_gram.py").read_text())
  tpa_kv_body = _strip_yam_imports((YAM_DIR / "tpa_kv.py").read_text())
  attention_body = _strip_yam_imports((YAM_DIR / "attention.py").read_text())
  mamba3_body = _strip_yam_imports((YAM_DIR / "mamba3.py").read_text())
  model_body = _strip_yam_imports((YAM_DIR / "model.py").read_text())
  optim_body = _strip_yam_imports((YAM_DIR / "optim.py").read_text())
  train_body = _strip_yam_imports((YAM_DIR / "train.py").read_text())
  loom_v2_body = _strip_yam_imports((YAM_DIR / "loom_v2.py").read_text())

  cells = [
      _code_cell(CELL_0_HYPERPARAMS, "cell-01-hyperparams"),
      _md_cell(
          "## Loom-YAM v2 — Kernel & Throughput Smoke Benchmark (TPU v5e-8 & CUDA T4×2)\n\n"
          "Self-contained JAX/Flax benchmark comparing **YAM v1** (Block AttnRes) against **Loom-YAM v2**:\n"
          "- Dual-stream matrix memory `M [B, W, d_k, 128]` (`0%` TPU `T(8,128)` padding)\n"
          "- Shared `D_r` control bottleneck + fused port GEMM\n"
          "- Strictly causal (`s < t`) Joint-Softmax LoomMHA + per-head `o_bypass`\n"
          "- Mamba-3 MIMO (`P = 128`) writing heads directly into `M`\n"
          "- `M → TPAGlobalKVWriter` (8× global KV compression)\n"
          "- `fused_full` vs. rank-8 `kronecker` `FFN → M` + soft-capped SwiGLU\n"
          "- Layer-2 two-branch (`[2+3-gram]` + `[2-gram]`) noise-aware External Engram gate (`x` + `M`)",
          "cell-01b-overview",
      ),
      _code_cell(CELL_ENV + "\n" + config_body, "cell-02-env-config"),
      _code_cell(nn_ops_body, "cell-03-nn-ops"),
      _code_cell(tn_gram_body, "cell-04-tn-gram"),
      _code_cell(tpa_kv_body, "cell-05-tpa-kv"),
      _code_cell(attention_body, "cell-06-attention"),
      _code_cell(mamba3_body, "cell-06b-mamba3"),
      _code_cell(model_body, "cell-07-yam-v1"),
      _code_cell(optim_body + "\n\n" + train_body, "cell-08-optim-train"),
      _code_cell(
          "# =============================================================================\n"
          "# CELL 9: Loom-YAM v2 Architecture & ZeRO-1 Step (yam/loom_v2.py)\n"
          "# =============================================================================\n"
          + loom_v2_body,
          "cell-09-loom-v2",
      ),
      _code_cell(CELL_BENCH_RUNNER, "cell-10-bench-runner"),
      _code_cell(CELL_REPORT, "cell-11-report"),
  ]

  return {
      "cells": cells,
      "metadata": {
          "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.12"},
      },
      "nbformat": 4,
      "nbformat_minor": 5,
  }


def main() -> None:
  nb = build_loom_v2_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
  print(f"Wrote Loom-YAM v2 benchmark notebook ({len(nb['cells'])} cells) -> {OUT_PATH}")


if __name__ == "__main__":
  main()
