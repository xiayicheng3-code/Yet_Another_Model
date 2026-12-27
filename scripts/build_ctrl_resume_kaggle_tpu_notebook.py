"""Build a self-contained Kaggle TPU v5e-8 notebook resuming `control_pre_attn` from `step_003100` -> `4600`.

Key guarantees:
  1. Exact global batch parity with Colab v6e-1 (`8 chips x batch_per_dev=4 x grad_accum=4 = 128 seqs = 262,144 tok/step`).
  2. Exact fixed-8K validation parity (`4 eval_steps x 32 seqs = 128 seqs = 262,144 val tok`, identical to 16x8 on v6e-1!).
  3. 1-chip -> 8-chip ZeRO-1 Orbax reshard-restore directly from HF `YichengXia/loom-yam-v4-tpu-v6e` (`step_003100`).
  4. Zero `/kaggle/working/` bloat: 11 GiB `qwen4-donor-8k` and intermediate checkpoints stay in `/tmp/`;
     uploads to HF automatically if Kaggle Secret `HF_TOKEN_WRITE` is attached, and copies ONLY final
     `metrics.jsonl` (~45 KB) + `step_004600/` (~450 MB) to `/kaggle/working/ctrl_resume_out/`.

Usage:
  python3 scripts/build_ctrl_resume_kaggle_tpu_notebook.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_ctrl_resume_kaggle_tpu_v5e8.ipynb"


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


def _pack_repo_b64() -> str:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for p in sorted((REPO_ROOT / "yam").rglob("*.py")):
      if "__pycache__" in p.parts or p.name == "mamba3_pallas.py":
        continue
      tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
    tf.add(REPO_ROOT / "scripts" / "colab_v4_train_tpu_v6e.py", arcname="scripts/colab_v4_train_tpu_v6e.py")
  return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook() -> dict:
  repo_b64 = _pack_repo_b64()

  cell2 = """\
# =============================================================================
# CELL 2: UNPACK `yam/` + RUN `control_pre_attn` RESUME (3100 -> 4600) ON TPU v5e-8
# =============================================================================
import base64, io, json, os, pathlib, shutil, subprocess, sys, tarfile, time

WORK_REPO = pathlib.Path("/tmp/Yet_Another_Model")
WORK_REPO.mkdir(parents=True, exist_ok=True)
_REPO_B64 = __REPO_B64__
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_REPO_B64)), mode="r:gz") as tf:
  tf.extractall(WORK_REPO)

# Detect TPU device count AND whether Pallas Splash is supported by this VM's libtpu
# (Kaggle's older Jun-2025 libtpu triggers Pallas age-check RuntimeError -> clean fallback to pure-XLA naive!)
probe_code = '''
import jax, jax.numpy as jnp
devs = jax.devices()
pallas_ok = False
pallas_err = ""
try:
  from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel, splash_attention_mask
  q = jnp.zeros((1, 128, 128), dtype=jnp.bfloat16)
  k = jnp.zeros((128, 128), dtype=jnp.bfloat16)
  m = splash_attention_mask.CausalMask((128, 128))
  fn = jax.jit(splash_attention_kernel.make_splash_mqa_single_device(m))
  _ = fn(q, k, k).block_until_ready()
  pallas_ok = True
except Exception as e:
  pallas_err = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
print(f"{len(devs)}|{devs[0].platform}|{devs[0].device_kind}|{int(pallas_ok)}|{pallas_err}")
'''
probe = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=True)
probe_line = [l for l in probe.stdout.strip().splitlines() if "|" in l][-1]
n_dev_s, plat, dev_kind, pallas_ok_s, pallas_err = probe_line.split("|", 4)
n_dev = int(n_dev_s)
pallas_ok = bool(int(pallas_ok_s))
attn_backend = "splash" if pallas_ok else "naive"
print(f"[tpu probe] {n_dev}x {plat} ({dev_kind}) | pallas_splash={pallas_ok} ({pallas_err or 'OK'}) -> attn_backend={attn_backend}", flush=True)
assert n_dev >= 1

# Exact 128-seq (262,144 tok/step) global batch & 128-seq fixed-8K val parity!
if n_dev == 8:
  b_per_dev, g_accum, ev_steps, splash_bs = 4, 4, 4, 128
elif n_dev == 4:
  b_per_dev, g_accum, ev_steps, splash_bs = 4, 8, 8, 128
else:
  b_per_dev, g_accum, ev_steps, splash_bs = 8, 16, 16, 256
print(f"[config] n_dev={n_dev} -> batch_per_dev={b_per_dev}, grad_accum={g_accum} (global={n_dev*b_per_dev*g_accum} seqs), eval_steps={ev_steps}, splash_bs={splash_bs}", flush=True)

# Optional HF write token from Kaggle Secrets (public reads work without token; uploads if attached!)
hf_tok = os.environ.get("HF_TOKEN_WRITE", "").strip()
if not hf_tok:
  try:
    from kaggle_secrets import UserSecretsClient
    hf_tok = UserSecretsClient().get_secret("HF_TOKEN_WRITE").strip()
  except Exception:
    hf_tok = ""
print("[hf] HF_TOKEN_WRITE:", "attached (auto-upload ON)" if hf_tok else "not attached (local /kaggle/working save only)", flush=True)

env = os.environ.copy()
env["PYTHONPATH"] = str(WORK_REPO)
env["PYTHONUNBUFFERED"] = "1"
if hf_tok:
  env["HF_TOKEN_WRITE"] = hf_tok

cmd = [
    sys.executable, "-u", str(WORK_REPO / "scripts" / "colab_v4_train_tpu_v6e.py"),
    "--action", "train",
    "--preset", "ablation_8k_k3",
    "--mode", "control_pre_attn",
    "--use-donor",
    "--donor-hf-repo", "YichengXia/qwen4-donor-8k",
    "--donor-dir", "/tmp/qwen4_donor_8k",
    "--preload-donor", "auto",
    "--hf-ckpt-repo", "YichengXia/loom-yam-v4-tpu-v6e",
    "--work-dir", "/tmp/loom_v4_runs",
    "--data-mode", "live",
    "--overtok-workers", "16",
    "--gather-workers", "16",
    "--attn-backend", attn_backend,
    "--splash-block-size", str(splash_bs),
    "--remat", "always",
    "--batch-per-dev", str(b_per_dev),
    "--grad-accum", str(g_accum),
    "--eval-steps", str(ev_steps),
    "--total-steps", "4600",
    "--eval-every", "250",
    "--ckpt-every", "250",
    "--keep-last-n-ckpts", "2",
    "--min-resume-step", "3100",
    "--max-minutes", "480",
]
if not hf_tok:
  cmd.append("--no-hf-upload")

t0 = time.perf_counter()
proc = subprocess.Popen(cmd, cwd=str(WORK_REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
  print(line, end="", flush=True)
rc = proc.wait()
elapsed_m = (time.perf_counter() - t0) / 60.0
print(f"\\n[train] Subprocess exited rc={rc} after {elapsed_m:.1f} min", flush=True)
assert rc == 0, f"Training failed with rc={rc}"
""".replace("__REPO_B64__", repr(repo_b64))

  cells = [
      _md_cell(
          """\
# Loom-YAM v4 Ablation Resume: `control_pre_attn` (`step 3,100 → 4,600`) on Kaggle TPU v5e-8

Resumes the final `1,500` steps (`~393M` tokens) of `v4_ablation_8k_k3_control_pre_attn` directly from Hugging Face (`YichengXia/loom-yam-v4-tpu-v6e`, `step_003100`) to complete the paired 4,600-step (`1.206B` tok) A/B ablation against `post_loop`.

- **Exact Global Batch Parity**: `8 chips × 4 seqs/chip × 4 grad_accum = 128 seqs/step = 262,144 tok/step`
- **Exact Val Parity**: `4 eval_steps × 32 seqs = 128` deterministic fixed-8K val sequences (`262,144` tok)
- **Zero `/kaggle/working/` Bloat**: 11 GiB `qwen4-donor-8k` & intermediate runs stay in `/tmp/`; only `metrics.jsonl` (~45 KB), `summary.json`, and final `step_004600/` (~450 MB) are staged to `/kaggle/working/ctrl_resume_out/`.
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 1: INSTALL ONLY MISSING LIGHTWEIGHT PACKAGES (PRESERVE PREINSTALLED JAX/TPU!)
# =============================================================================
import importlib.util, subprocess, sys

def _has(m: str) -> bool:
  try:
    return importlib.util.find_spec(m) is not None
  except ModuleNotFoundError:
    return False

need = [
    pkg for mod, pkg in [
        ("flax", "flax"),
        ("optax", "optax"),
        ("orbax.checkpoint", "orbax-checkpoint"),
        ("huggingface_hub", "huggingface_hub"),
        ("datasets", "datasets"),
        ("regex", "regex"),
    ]
    if not _has(mod)
]
if need:
  print("Installing missing packages:", need, flush=True)
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *need], check=True)
else:
  print("All required packages already installed!", flush=True)
"""
      ),
      _code_cell(cell2),
      _code_cell(
          """\
# =============================================================================
# CELL 3: STAGE TINY METRICS + FINAL step_004600 TO /kaggle/working/ctrl_resume_out/
# =============================================================================
import json, pathlib, shutil

RUN_DIR = pathlib.Path("/tmp/loom_v4_runs/v4_ablation_8k_k3_control_pre_attn")
OUT_DIR = pathlib.Path("/kaggle/working/ctrl_resume_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

metrics_src = RUN_DIR / "metrics.jsonl"
assert metrics_src.is_file(), f"Missing {metrics_src}"
shutil.copy2(metrics_src, OUT_DIR / "metrics.jsonl")

lines = [json.loads(l) for l in metrics_src.read_text(encoding="utf-8").splitlines() if l.strip()]
evals = [r for r in lines if "val_loss" in r]
trains = [r for r in lines if "train_loss" in r]
summary = {
    "run_name": "v4_ablation_8k_k3_control_pre_attn",
    "max_train_step": max((r["step"] for r in trains), default=0),
    "evals": evals,
    "final_train": trains[-1] if trains else None,
}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")

# Copy ONLY final step_004600 checkpoint (~450 MB) if present
final_ckpt = RUN_DIR / "checkpoints" / "step_004600"
if final_ckpt.is_dir():
  dst_ckpt = OUT_DIR / "step_004600"
  if dst_ckpt.exists():
    shutil.rmtree(dst_ckpt)
  shutil.copytree(final_ckpt, dst_ckpt)
  print(f"[stage] Copied final checkpoint -> {dst_ckpt}", flush=True)

print("[summary] Final control_pre_attn eval curve:", flush=True)
for r in evals:
  print(f"  step {r['step']:4d}: val_loss={r['val_loss']:.5f}", flush=True)
"""
      ),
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
