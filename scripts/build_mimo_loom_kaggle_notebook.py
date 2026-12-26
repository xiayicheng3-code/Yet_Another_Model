"""Build a self-contained Kaggle T4x2 notebook for the 3-arm Edge MIMO-FFN Loom ablation:
  1. `baseline`       : Da Xiao LoomFormer (Control Stream `x` + `M` [8x96], RoPE-32 || NoPE-96, MQA4, SISO K=1)
  2. `controlless_k1` : No `x`, `M`-only [12x96] + Per-96 RMSNorm + Slot-0 routing (SISO K=1)
  3. `mimo_k2`        : No `x`, `M`-only [12x96] + Per-96 RMSNorm + Slot-0 routing + MIMO-FFN (K=2)
  (Optional 4th arm `mimo_k4` can be enabled in parallel with `mimo_k2` on GPU 1 at zero extra wall-clock!)

Default `RUN_PLAN = "all3_one_session"` runs all 3 experiments in ONE 12h Kaggle T4x2 session:
  - Stage 1 (parallel, ~5.2h): GPU 0 -> `baseline`, GPU 1 -> `controlless_k1`
  - Stage 2 (~5.4h):           GPU 0 -> `mimo_k2` (and optionally GPU 1 -> `mimo_k4` if `INCLUDE_MIMO_K4=True`)
Or set `RUN_PLAN = "pair1_full_10h"` / `"pair2_full_10h"` to split across 2 full 10h sessions.

Usage:
  python scripts/build_mimo_loom_kaggle_notebook.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_mimo_loom_t4x2.ipynb"


def _code_cell(src: str) -> dict:
  return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _md_cell(src: str) -> dict:
  return {
      "cell_type": "markdown",
      "metadata": {},
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _pack_script_b64() -> str:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    tf.add(REPO_ROOT / "scripts" / "exp_mimo_loom_t4.py", arcname="scripts/exp_mimo_loom_t4.py")
    tf.add(REPO_ROOT / "scripts" / "mimo_loom_triton.py", arcname="scripts/mimo_loom_triton.py")
  return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook() -> dict:
  b64 = _pack_script_b64()

  cell0 = """\
# Edge MIMO-FFN + Control-less Loom (Slot-0 Routing) — Kaggle T4×2 Ablation

Strictly iso-parameter (`~30M`, `d=384`, `L=12`, `3×` residual width `1152`), Da Xiao exact `RoPE(32) || NoPE(96)` + `MQA4` + branch-capped SwiGLU (`cap=8.0`), single-source streaming (`karpathy/climbmix-400b-shuffle`, 8K BPE) + fixed 2M-token `val_small_ids.u16`.

- **`baseline`**: Control stream `x` (`384`) + `M` (`8 × 96 = 768`), YAM-v4 fused `W_down -> 384 + 4×96` (`4/8 = 50%` write rank), SISO `K=1`
- **`controlless_k1`**: No `x`, `M`-only (`12 × 96 = 1152`) + Per-96 RMSNorm + Slot-0 routing, fused `W_down -> 6×96` (`6/12 = 50%` write rank), SISO `K=1`
- **`mimo_k2`**: No `x`, `M`-only (`12 × 96 = 1152`) + Per-96 RMSNorm + Slot-0 routing + shared-FFN MIMO `K=2` (`2 × 6 = 12/12` exact full-rank `M` write!)
- *(Optional)* **`mimo_k4`**: Enable `INCLUDE_MIMO_K4 = True` to utilize idle GPU 1 during Stage 2 for free!
"""

  cell1 = """\
# =============================================================================
# CELL 1: EXPERIMENT CONFIG & LIGHTWEIGHT DEPENDENCY CHECK
# =============================================================================
import importlib.util, subprocess, sys

# --- Schedule & Budget ---
#   "all3_one_session" : Stage 1 (GPU0=baseline, GPU1=controlless_k1) -> Stage 2 (GPU0=mimo_k2 [, GPU1=mimo_k4])
#   "pair1_full_10h"   : GPU0=baseline, GPU1=controlless_k1 (full 10h budget)
#   "pair2_full_10h"   : GPU0=mimo_k2 [, GPU1=mimo_k4] (full 10h budget)
#   "smoke_3min"       : 30-step synthetic smoke test on all 3 arms to verify T4 FP16 + compile
RUN_PLAN = "all3_one_session"
INCLUDE_MIMO_K4 = False          # Set True to also run `mimo_k4` on idle GPU 1 during Stage 2!

# Model & Training Hyperparameters (30M sweet spot: d=384, L=12, MQA4, RoPE-32 || NoPE-96)
D_MODEL = 384
N_LAYERS = 12
D_SLOT = 96
D_ROPE = 32
N_HEADS = 4
N_KV_HEADS = 1
BASELINE_D_FF = 1328
FFN_ACT_CAP = 8.0

SEQ_LEN = 1024
BATCH_SIZE = 16                  # Micro-batch per T4 (VRAM < 8 GB / 16 GB)
GRAD_ACCUM = 4                   # 65,536 tok/step
LR = 1.0e-3
WARMUP_STEPS = 300
MAX_STEPS = 30_000               # ~1.97B tok cap (actual stop governed by STAGE_HOURS / MAX_TOKENS)
MAX_TOKENS = 0                   # Optional hard token cap (e.g. 1_200_000_000 for strict iso-token)
STAGE1_HOURS = 5.2               # Used in "all3_one_session"
STAGE2_HOURS = 5.4               # Used in "all3_one_session"
FULL_PAIR_HOURS = 10.0           # Used in "pair1_full_10h" / "pair2_full_10h"

USE_COMPILE = True               # torch.compile(mode="default") on T4
DATA_REPO = "karpathy/climbmix-400b-shuffle"
TOKENIZER_REPO = "YichengXia/qwen4-donor-8k"
OUT_ROOT = "/kaggle/working/mimo_loom_runs"
SEED = 42

# Install only missing lightweight packages (never upgrade numpy/torch!)
def _has(m: str) -> bool:
  try:
    return importlib.util.find_spec(m) is not None
  except ModuleNotFoundError:
    return False

need = [pkg for mod, pkg in [
    ("huggingface_hub", "huggingface_hub"),
    ("pyarrow", "pyarrow"),
    ("regex", "regex"),
] if not _has(mod)]
if need:
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *need], check=True)

import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
  print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
"""

  cell2 = """\
# =============================================================================
# CELL 2: UNPACK SCRIPT, PRINT EXACT ISO-PARAM TABLE & PREFETCH 8K ASSETS
# =============================================================================
import base64, io, os, pathlib, subprocess, sys, tarfile, time

WORK = pathlib.Path("/tmp/mimo_loom_work")
WORK.mkdir(parents=True, exist_ok=True)
_B64 = __SCRIPT_B64__
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_B64)), mode="r:gz") as tf:
  tf.extractall(WORK)

SCRIPT = WORK / "scripts" / "exp_mimo_loom_t4.py"
ASSET_DIR = pathlib.Path("/tmp/mimo_loom_assets")
ASSET_DIR.mkdir(parents=True, exist_ok=True)

# 1. Print exact parameter alignment table across all modes
subprocess.run(
    [
        sys.executable, str(SCRIPT), "--print-alignment",
        "--d-model", str(D_MODEL), "--n-layers", str(N_LAYERS),
        "--d-slot", str(D_SLOT), "--d-rope", str(D_ROPE),
        "--n-heads", str(N_HEADS), "--n-kv-heads", str(N_KV_HEADS),
        "--baseline-d-ff", str(BASELINE_D_FF), "--ffn-act-cap", str(FFN_ACT_CAP),
        "--seq-len", str(SEQ_LEN),
    ],
    check=True,
)

# 2. Download tiny 8K tokenizer (~300 KB) + fixed 2M-token val set (4 MB) ONCE before spawning GPUs
if RUN_PLAN != "smoke_3min":
  from huggingface_hub import hf_hub_download
  t0 = time.perf_counter()
  for fname in ("qwen4_subset_8k.json", "val_small_ids.u16"):
    p = hf_hub_download(repo_id=TOKENIZER_REPO, repo_type="dataset", filename=fname, local_dir=str(ASSET_DIR))
    print(f"Downloaded {fname} -> {p} ({pathlib.Path(p).stat().st_size / 1e6:.2f} MB)", flush=True)
  print(f"8K assets ready in {time.perf_counter() - t0:.1f}s", flush=True)
""".replace("__SCRIPT_B64__", repr(b64))

  cell3 = """\
# =============================================================================
# CELL 3: LAUNCH T4×2 PARALLEL TRAINING RUNS
# =============================================================================
import concurrent.futures, os, pathlib, subprocess, sys, time

pathlib.Path(OUT_ROOT).mkdir(parents=True, exist_ok=True)

def run_arm(mode: str, gpu_id: str, max_hours: float, smoke: bool = False):
  out_dir = pathlib.Path(OUT_ROOT) / mode
  cmd = [
      sys.executable, "-u", str(SCRIPT),
      "--mode", mode,
      "--d-model", str(D_MODEL),
      "--n-layers", str(N_LAYERS),
      "--d-slot", str(D_SLOT),
      "--d-rope", str(D_ROPE),
      "--n-heads", str(N_HEADS),
      "--n-kv-heads", str(N_KV_HEADS),
      "--baseline-d-ff", str(BASELINE_D_FF),
      "--ffn-act-cap", str(FFN_ACT_CAP),
      "--seq-len", str(SEQ_LEN),
      "--batch-size", str(BATCH_SIZE),
      "--grad-accum", str(GRAD_ACCUM),
      "--lr", str(LR),
      "--warmup-steps", str(WARMUP_STEPS),
      "--max-steps", str(30 if smoke else MAX_STEPS),
      "--max-tokens", str(0 if smoke else MAX_TOKENS),
      "--max-hours", str(0.0 if smoke else max_hours),
      "--seed", str(SEED),
      "--tokenizer-repo", TOKENIZER_REPO,
      "--data-repo", DATA_REPO,
      "--data-cache-dir", str(ASSET_DIR),
      "--shard-dir", "/tmp/mimo_loom_shards",
      "--out-dir", str(out_dir),
      "--log-every", str(5 if smoke else 25),
      "--eval-every", str(15 if smoke else 250),
      "--eval-steps", str(4 if smoke else 32),
      "--ckpt-every", str(30 if smoke else 1000),
      "--resume", "auto",
  ]
  if not USE_COMPILE:
    cmd.append("--no-compile")
  if smoke:
    cmd.append("--synthetic")

  env = os.environ.copy()
  env["CUDA_VISIBLE_DEVICES"] = gpu_id
  env["HF_HOME"] = "/tmp/hf_cache"
  env["PYTHONUNBUFFERED"] = "1"
  env["TOKENIZERS_PARALLELISM"] = "false"

  t0 = time.perf_counter()
  log_file = out_dir / "train.log"
  out_dir.mkdir(parents=True, exist_ok=True)
  with open(log_file, "w", encoding="utf-8") as lf:
    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
  elapsed = time.perf_counter() - t0
  tail = "\\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
  return mode, gpu_id, proc.returncode, elapsed, tail

def run_stage(stage_name: str, jobs: list[tuple[str, str, float, bool]]):
  print(f"\\n================ {stage_name} ================", flush=True)
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
    futs = [ex.submit(run_arm, *j) for j in jobs]
    for fut in concurrent.futures.as_completed(futs):
      mode, gid, rc, dt, tail = fut.result()
      print(f"\\n--- [{mode} | GPU {gid} | rc={rc} | {dt/60:.1f}m] ---", flush=True)
      print(tail, flush=True)
      if rc != 0:
        raise RuntimeError(f"Arm {mode} on GPU {gid} failed with rc={rc}")

n_gpus = torch.cuda.device_count()
g1 = "1" if n_gpus >= 2 else "0"

if RUN_PLAN == "smoke_3min":
  run_stage("SMOKE Stage 1 (baseline vs controlless_k1)", [
      ("baseline", "0", 0.0, True),
      ("controlless_k1", g1, 0.0, True),
  ])
  s2 = [("mimo_k2", "0", 0.0, True)]
  if INCLUDE_MIMO_K4:
    s2.append(("mimo_k4", g1, 0.0, True))
  run_stage("SMOKE Stage 2 (mimo_k2)", s2)
elif RUN_PLAN == "all3_one_session":
  run_stage(f"STAGE 1 ({STAGE1_HOURS:.1f}h): baseline (GPU0) vs controlless_k1 (GPU{g1})", [
      ("baseline", "0", STAGE1_HOURS, False),
      ("controlless_k1", g1, STAGE1_HOURS, False),
  ])
  s2 = [("mimo_k2", "0", STAGE2_HOURS, False)]
  if INCLUDE_MIMO_K4 and n_gpus >= 2:
    s2.append(("mimo_k4", "1", STAGE2_HOURS, False))
  run_stage(f"STAGE 2 ({STAGE2_HOURS:.1f}h): " + " & ".join(j[0] for j in s2), s2)
elif RUN_PLAN == "pair1_full_10h":
  run_stage(f"PAIR 1 ({FULL_PAIR_HOURS:.1f}h): baseline vs controlless_k1", [
      ("baseline", "0", FULL_PAIR_HOURS, False),
      ("controlless_k1", g1, FULL_PAIR_HOURS, False),
  ])
elif RUN_PLAN == "pair2_full_10h":
  s2 = [("mimo_k2", "0", FULL_PAIR_HOURS, False)]
  if INCLUDE_MIMO_K4 and n_gpus >= 2:
    s2.append(("mimo_k4", "1", FULL_PAIR_HOURS, False))
  run_stage(f"PAIR 2 ({FULL_PAIR_HOURS:.1f}h): " + " & ".join(j[0] for j in s2), s2)
else:
  raise ValueError(f"Unknown RUN_PLAN={RUN_PLAN!r}")
"""

  cell4 = """\
# =============================================================================
# CELL 4: COMPARE VAL LOSS (ISO-TOKEN & ISO-WALL-CLOCK) + COS(u_i, u_j) CURVES
# =============================================================================
import json, pathlib
import numpy as np

root = pathlib.Path(OUT_ROOT)
modes = [m for m in ("baseline", "controlless_k1", "mimo_k2", "mimo_k4") if (root / m / "metrics.jsonl").is_file()]

print(f"{'mode':<16} {'params':>10} {'d_ff':>5} {'tokens(M)':>10} {'time(m)':>8} {'tok/s':>9} {'val_loss':>9} {'cos_u':>8}")
print("-" * 86)

eval_series = {}
for m in modes:
  rows = [json.loads(ln) for ln in (root / m / "metrics.jsonl").read_text().splitlines() if ln.strip()]
  summ = json.loads((root / m / "summary.json").read_text()) if (root / m / "summary.json").is_file() else {}
  tr = [r for r in rows if r.get("event") == "train"]
  ev = [r for r in rows if r.get("event") == "eval"]
  eval_series[m] = ev
  med_tps = float(np.median([r["tok_per_s"] for r in tr])) if tr else 0.0
  cos_s = f"{summ['last_mimo_cos_mean']:.4f}" if summ.get("last_mimo_cos_mean") is not None else "   -    "
  print(
      f"{m:<16} {summ.get('params_total', 0):>10,d} {summ.get('d_ff', 0):>5d} "
      f"{summ.get('tokens_seen', 0)/1e6:>10.1f} {summ.get('wall_clock_s', 0)/60:>8.1f} "
      f"{med_tps:>9.0f} {summ.get('last_val_loss', float('nan')):>9.4f} {cos_s:>8}"
  )

# Interpolated val_loss at matched token milestones (Edge MIMO-FFN free-compute view)
def _interp(xs, ys, target):
  if len(xs) < 2 or target < xs[0] or target > xs[-1]:
    return None
  return float(np.interp(target, xs, ys))

print("\\n--- Iso-Token Val Loss (Edge Bandwidth-Bound Decode View) ---")
max_common_tok = min((ev[-1]["tokens_seen"] for ev in eval_series.values() if ev), default=0)
milestones_m = [t for t in (50, 100, 250, 500, 750, 1000, 1500) if t * 1e6 <= max_common_tok]
if max_common_tok > 0 and not milestones_m:
  milestones_m = [round(max_common_tok / 1e6, 2)]
hdr = f"{'mode':<16}" + "".join(f" {f'{t}M':>9}" for t in milestones_m)
print(hdr)
for m in modes:
  ev = eval_series[m]
  xs = [r["tokens_seen"] for r in ev]
  ys = [r["val_loss"] for r in ev]
  vals = [_interp(xs, ys, t * 1e6) for t in milestones_m]
  print(f"{m:<16}" + "".join(f" {v:>9.4f}" if v is not None else f" {'-':>9}" for v in vals))

# Save comparison plots if matplotlib is available
try:
  import matplotlib.pyplot as plt
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
  for m in modes:
    ev = eval_series[m]
    toks = [r["tokens_seen"] / 1e6 for r in ev if r["step"] > 0]
    mins = [r["wall_clock_s"] / 60.0 for r in ev if r["step"] > 0]
    vl = [r["val_loss"] for r in ev if r["step"] > 0]
    axes[0].plot(toks, vl, marker="o", ms=3, label=m)
    axes[1].plot(mins, vl, marker="o", ms=3, label=m)
    cos_pts = [(r["tokens_seen"] / 1e6, r["mimo_cos_mean"]) for r in ev if r.get("mimo_cos_mean") is not None]
    if cos_pts:
      axes[2].plot([p[0] for p in cos_pts], [p[1] for p in cos_pts], marker="o", ms=3, label=m)
  axes[0].set_xlabel("Tokens Seen (M)"); axes[0].set_ylabel("Val Loss"); axes[0].set_title("Iso-Token Val Loss (Edge MIMO View)"); axes[0].legend(); axes[0].grid(alpha=0.3)
  axes[1].set_xlabel("Wall-Clock (min)"); axes[1].set_ylabel("Val Loss"); axes[1].set_title("Iso-Wall-Clock Val Loss (Train View)"); axes[1].legend(); axes[1].grid(alpha=0.3)
  axes[2].set_xlabel("Tokens Seen (M)"); axes[2].set_ylabel("Mean cos(u_i, u_j)"); axes[2].set_title("MIMO Input Diversity Diagnostic"); axes[2].legend(); axes[2].grid(alpha=0.3)
  fig.tight_layout()
  plot_path = root / "comparison_curves.png"
  fig.savefig(plot_path, dpi=150)
  plt.show()
  print(f"Saved plot -> {plot_path}")
except Exception as exc:
  print(f"[plot skipped: {exc}]")
"""

  cells = [
      _md_cell(cell0),
      _code_cell(cell1),
      _code_cell(cell2),
      _code_cell(cell3),
      _code_cell(cell4),
  ]
  return {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {
          "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.11"},
      },
      "cells": cells,
  }


def main() -> None:
  nb = build_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
  main()
