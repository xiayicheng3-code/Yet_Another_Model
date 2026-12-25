"""Build a self-contained Kaggle T4x2 notebook comparing:
  - GPU 0: `Chunkwise-Recurrent-Transformer-76M` (Loom-YAM v3 `post_loop`, NO VE, 164M tok, YaRN+mscale)
  - GPU 1 (parallel!): `Loom-YAM-v4-60M` causal VE knockouts (`VE_CODA_OFF`, `VE_ALL_OFF`)
on the EXACT SAME deterministic `seed=2026` 8K NIAH + MQAR + Verbatim Copy benchmark suite!

All large downloads go to `/tmp/`; only tiny JSON score tables (~8 KB) go to `/kaggle/working/v3_ve_results/`.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_v3_ve_ablation_kaggle_t4x2.ipynb"


def _code_cell(src: str) -> dict:
  return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _pack_bundle_b64() -> str:
  buf = io.BytesIO()
  rel_dir = REPO_ROOT / "release" / "loom_yam_v4"
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for fn in ("config.json", "donor_runtime.py", "modeling_loom_yam_v4.py", "over_tokenizer.py"):
      tf.add(rel_dir / fn, arcname=f"release/loom_yam_v4/{fn}")
    tf.add(REPO_ROOT / "scripts" / "eval_v3_and_ve_ablation.py", arcname="scripts/eval_v3_and_ve_ablation.py")
  return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook() -> dict:
  b64 = _pack_bundle_b64()

  cell2 = """\
# =============================================================================
# CELL 2: UNPACK CODE, DOWNLOAD DONOR TO /tmp, RUN GPU0 (v3 NO-VE) & GPU1 (v4 VE-KNOCKOUT) IN PARALLEL!
# =============================================================================
import base64, concurrent.futures, io, json, os, pathlib, subprocess, sys, tarfile, time
from huggingface_hub import snapshot_download

WORK = pathlib.Path("/tmp/v3_ve_work")
WORK.mkdir(parents=True, exist_ok=True)
_B64 = __BUNDLE_B64__
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_B64)), mode="r:gz") as tf:
  tf.extractall(WORK)

# Point ROOT inside eval_v3_and_ve_ablation.py to /tmp/v3_ve_work
ep = WORK / "scripts" / "eval_v3_and_ve_ablation.py"
ep.write_text(ep.read_text(encoding="utf-8").replace('Path("/content/v3_ve_work")', 'Path("/tmp/v3_ve_work")'), encoding="utf-8")

# Download Qwen4 donor once to /tmp before spawning both GPU workers
t0 = time.perf_counter()
snapshot_download("YichengXia/qwen4-donor-8k", repo_type="dataset", local_dir="/tmp/qwen4_donor_8k")
print(f"Downloaded qwen4-donor-8k to /tmp in {time.perf_counter()-t0:.1f}s", flush=True)

OUT_DIR = pathlib.Path("/kaggle/working/v3_ve_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUNNER = pathlib.Path("/tmp/_run_one_part.py")
RUNNER.write_text(r'''
import json, pathlib, sys
sys.path.insert(0, "/tmp/v3_ve_work/scripts")
sys.path.insert(0, "/tmp/v3_ve_work/release/loom_yam_v4")
import eval_v3_and_ve_ablation as ev
from donor_runtime import DiskDonorRuntime

part = sys.argv[1]
out_path = pathlib.Path(sys.argv[2])
suite = ev.build_suite()
donor = DiskDonorRuntime.from_pretrained("YichengXia/qwen4-donor-8k", local_dir="/tmp/qwen4_donor_8k", preload_to_ram=False)

if part == "v3_post_loop":
  res = ev.eval_v3_arm("post_loop", suite, donor)
elif part == "v4_ve_knockouts":
  res = {
      "v4_ve_coda_off": ev.eval_v4_ve_knockout("VE_CODA_OFF", zero_coda_only=True, zero_all=False, suite=suite, donor=donor),
      "v4_ve_all_off": ev.eval_v4_ve_knockout("VE_ALL_OFF", zero_coda_only=False, zero_all=True, suite=suite, donor=donor),
  }
else:
  raise ValueError(part)

out_path.write_text(json.dumps(res, indent=2) + "\\n", encoding="utf-8")
print(f"[{part}] SAVED -> {out_path}", flush=True)
''', encoding="utf-8")

def launch(part: str, gpu_id: str, out_file: str):
  env = os.environ.copy()
  env["CUDA_VISIBLE_DEVICES"] = gpu_id
  env["HF_HOME"] = "/tmp/hf_cache"
  env["PYTHONUNBUFFERED"] = "1"
  res = subprocess.run([sys.executable, "-u", str(RUNNER), part, out_file], env=env, capture_output=True, text=True)
  return part, res.returncode, res.stdout, res.stderr

jobs = [
    ("v3_post_loop", "0", str(OUT_DIR / "results_v3_post_loop.json")),
    ("v4_ve_knockouts", "1", str(OUT_DIR / "results_v4_ve_knockouts.json")),
]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  futs = [ex.submit(launch, *j) for j in jobs]
  for fut in concurrent.futures.as_completed(futs):
    part, rc, out_s, err_s = fut.result()
    print(f"\\n========== [{part}] rc={rc} ==========", flush=True)
    print("\\n".join(out_s.splitlines()[-35:]), flush=True)
    if rc != 0:
      print("STDERR:\\n" + "\\n".join(err_s.splitlines()[-30:]), flush=True)
      raise RuntimeError(f"{part} failed with rc={rc}")
""".replace("__BUNDLE_B64__", repr(b64))

  cells = [
      _code_cell(
          """\
# =============================================================================
# CELL 1: INSTALL ONLY MISSING LIGHTWEIGHT PACKAGES (ZERO NUMPY UPGRADE!)
# =============================================================================
import importlib.util, subprocess, sys

def _has(m: str) -> bool:
  try:
    return importlib.util.find_spec(m) is not None
  except ModuleNotFoundError:
    return False

need = [pkg for mod, pkg in [("safetensors", "safetensors"), ("huggingface_hub", "huggingface_hub"), ("regex", "regex")] if not _has(mod)]
if need:
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *need], check=True)
import torch
print("PyTorch:", torch.__version__, "| GPUs:", torch.cuda.device_count(), flush=True)
"""
      ),
      _code_cell(cell2),
      _code_cell(
          """\
# =============================================================================
# CELL 3: COMBINE & PRINT ATTRIBUTION SUMMARY
# =============================================================================
import json, pathlib

OUT_DIR = pathlib.Path("/kaggle/working/v3_ve_results")
v3 = json.loads((OUT_DIR / "results_v3_post_loop.json").read_text())
v4k = json.loads((OUT_DIR / "results_v4_ve_knockouts.json").read_text())
combined = {"v3_post_loop": v3, **v4k}
(OUT_DIR / "v3_ve_ablation.json").write_text(json.dumps(combined, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(combined, indent=2))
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
