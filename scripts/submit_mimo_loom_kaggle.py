"""Build and stage a self-contained single-arm Kaggle T4x2 (2x T4 DDP) kernel for `exp_mimo_loom_t4.py`.

Generates `<stage_dir>/<slug>.ipynb` + `<stage_dir>/kernel-metadata.json` ready for:
  kaggle kernels push -p <stage_dir>

All 3 arms (`baseline`, `controlless_k1`, `mimo_k2`) train to the EXACT SAME token budget
(default 1.0B tokens = 15,259 steps x 65,536 tok/step across 2x T4 DDP, completing the full
cosine LR schedule cleanly in ~2–3.5h per run on Kaggle T4x2, well under the 12h limit!).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_USER = "xiayicheng3gmailcom"


def _code_cell(src: str, cell_id: str) -> dict:
  return {
      "id": cell_id,
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _pack_script_b64() -> str:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    tf.add(REPO_ROOT / "scripts" / "exp_mimo_loom_t4.py", arcname="scripts/exp_mimo_loom_t4.py")
    tf.add(REPO_ROOT / "scripts" / "mimo_loom_triton.py", arcname="scripts/mimo_loom_triton.py")
  return base64.b64encode(buf.getvalue()).decode("ascii")


def build_single_arm_notebook(
    mode: str,
    *,
    max_tokens: int = 1_000_000_000,
    max_hours: float = 10.5,
    batch_size: int = 16,
    seq_len: int = 1024,
    global_batch_seqs: int = 64,
    lr: float = 1.0e-3,
    warmup_steps: int = 300,
    baseline_d_ff: int = 1328,
    eval_every: int = 250,
    ckpt_every: int = 2000,
    seed: int = 42,
) -> dict:
  b64 = _pack_script_b64()
  tok_per_step = global_batch_seqs * seq_len
  max_steps = (max_tokens + tok_per_step - 1) // tok_per_step

  cell1 = f"""\
# =============================================================================
# CELL 1: ENVIRONMENT SETUP & CONFIG [{mode}] (2x T4 DDP, 1.0B tok iso-token)
# =============================================================================
import importlib.util, subprocess, sys

MODE = {mode!r}
MAX_TOKENS = {max_tokens}
MAX_STEPS = {max_steps}
MAX_HOURS = {max_hours}
BATCH_SIZE = {batch_size}
GLOBAL_BATCH_SEQS = {global_batch_seqs}
SEQ_LEN = {seq_len}
LR = {lr}
WARMUP_STEPS = {warmup_steps}
BASELINE_D_FF = {baseline_d_ff}
EVAL_EVERY = {eval_every}
CKPT_EVERY = {ckpt_every}
SEED = {seed}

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
n_gpus = torch.cuda.device_count()
print("PyTorch:", torch.__version__, "| GPUs:", n_gpus, flush=True)
for i in range(n_gpus):
  print(f"  GPU {{i}}: {{torch.cuda.get_device_name(i)}}", flush=True)
"""

  cell2 = """\
# =============================================================================
# CELL 2: UNPACK SCRIPT, VERIFY ISO-PARAM ALIGNMENT & DOWNLOAD 8K ASSETS
# =============================================================================
import base64, io, pathlib, subprocess, sys, tarfile, time
from huggingface_hub import hf_hub_download

WORK = pathlib.Path("/tmp/mimo_loom_work")
WORK.mkdir(parents=True, exist_ok=True)
_B64 = __SCRIPT_B64__
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_B64)), mode="r:gz") as tf:
  tf.extractall(WORK)

SCRIPT = WORK / "scripts" / "exp_mimo_loom_t4.py"
ASSET_DIR = pathlib.Path("/tmp/mimo_loom_assets")
ASSET_DIR.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(SCRIPT), "--print-alignment", "--baseline-d-ff", str(BASELINE_D_FF)], check=True)

t0 = time.perf_counter()
for fname in ("qwen4_subset_8k.json", "val_small_ids.u16"):
  p = hf_hub_download(repo_id="YichengXia/qwen4-donor-8k", repo_type="dataset", filename=fname, local_dir=str(ASSET_DIR))
  print(f"Ready: {fname} ({pathlib.Path(p).stat().st_size / 1e6:.2f} MB)", flush=True)
print(f"8K assets ready in {time.perf_counter() - t0:.1f}s", flush=True)
""".replace("__SCRIPT_B64__", repr(b64))

  cell3 = """\
# =============================================================================
# CELL 3: LAUNCH 2x T4 DDP TRAINING & PRINT FINAL SUMMARY
# =============================================================================
import json, os, pathlib, subprocess, sys, torch

OUT_DIR = pathlib.Path(f"/kaggle/working/mimo_loom_{MODE}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

n_gpus = max(1, torch.cuda.device_count())
grad_accum = max(1, GLOBAL_BATCH_SEQS // (BATCH_SIZE * n_gpus))
print(f"Launching MODE={MODE} on {n_gpus} GPU(s): batch={BATCH_SIZE} x world={n_gpus} x accum={grad_accum} = {BATCH_SIZE*n_gpus*grad_accum*SEQ_LEN:,d} tok/step", flush=True)

script_args = [
    "--mode", MODE,
    "--d-model", "384",
    "--n-layers", "12",
    "--d-slot", "96",
    "--d-rope", "32",
    "--n-heads", "4",
    "--n-kv-heads", "1",
    "--baseline-d-ff", str(BASELINE_D_FF),
    "--ffn-act-cap", "8.0",
    "--seq-len", str(SEQ_LEN),
    "--batch-size", str(BATCH_SIZE),
    "--grad-accum", str(grad_accum),
    "--lr", str(LR),
    "--warmup-steps", str(WARMUP_STEPS),
    "--max-steps", str(MAX_STEPS),
    "--max-tokens", str(MAX_TOKENS),
    "--max-hours", str(MAX_HOURS),
    "--seed", str(SEED),
    "--tokenizer-repo", "YichengXia/qwen4-donor-8k",
    "--data-repo", "karpathy/climbmix-400b-shuffle",
    "--data-cache-dir", str(ASSET_DIR),
    "--shard-dir", "/tmp/mimo_loom_shards",
    "--out-dir", str(OUT_DIR),
    "--log-every", "50",
    "--eval-every", str(EVAL_EVERY),
    "--eval-steps", "32",
    "--ckpt-every", str(CKPT_EVERY),
    "--no-triton-m-ops",
    "--fp16-m-bmm",
    "--resume", "auto",
]

if n_gpus >= 2:
  cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}", str(SCRIPT), *script_args]
else:
  cmd = [sys.executable, "-u", str(SCRIPT), *script_args]

env = os.environ.copy()
env["HF_HOME"] = "/tmp/hf_cache"
env["PYTHONUNBUFFERED"] = "1"
env["NCCL_IB_DISABLE"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"

proc = subprocess.run(cmd, env=env)
if proc.returncode != 0:
  raise RuntimeError(f"Training failed with exit code {proc.returncode}")

summ = json.loads((OUT_DIR / "summary.json").read_text())
print("\\n=== FINAL SUMMARY ===")
print(json.dumps(summ, indent=2))
"""

  return {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {
          "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.11"},
      },
      "cells": [_code_cell(cell1, "cell-1"), _code_cell(cell2, "cell-2"), _code_cell(cell3, "cell-3")],
  }


def stage_kernel(
    mode: str,
    stage_dir: Path,
    *,
    user: str = DEFAULT_USER,
    max_tokens: int = 1_000_000_000,
    max_hours: float = 10.5,
) -> Path:
  slug_mode = mode.replace("_", "-")
  slug = f"yam-mimo-loom-{slug_mode}-t4x2"
  title = f"Yam Mimo Loom {mode.replace('_', ' ').title()} T4x2"
  nb_name = f"{slug}.ipynb"

  stage_dir.mkdir(parents=True, exist_ok=True)
  nb = build_single_arm_notebook(mode, max_tokens=max_tokens, max_hours=max_hours)
  (stage_dir / nb_name).write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

  meta = {
      "id": f"{user}/{slug}",
      "title": title,
      "code_file": nb_name,
      "language": "python",
      "kernel_type": "notebook",
      "is_private": True,
      "enable_gpu": True,
      "enable_tpu": False,
      "enable_internet": True,
      "keywords": ["gpu"],
      "dataset_sources": [],
      "kernel_sources": [],
      "competition_sources": [],
      "model_sources": [],
      "machine_shape": "NvidiaTeslaT4",
  }
  (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
  print(f"Staged {user}/{slug} -> {stage_dir}")
  return stage_dir


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=("baseline", "controlless_k1", "mimo_k2", "mimo_k4"), required=True)
  ap.add_argument("--stage-dir", required=True)
  ap.add_argument("--max-tokens", type=int, default=1_000_000_000)
  ap.add_argument("--max-hours", type=float, default=10.5)
  args = ap.parse_args()
  stage_kernel(args.mode, Path(args.stage_dir), max_tokens=args.max_tokens, max_hours=args.max_hours)


if __name__ == "__main__":
  main()
