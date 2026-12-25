"""Verify the self-contained Kaggle TPU v5e-8 notebook structure and full cell-by-cell execution."""

from __future__ import annotations

import json
from pathlib import Path
import sys


import importlib.util

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "yam_kaggle_tpu_v5e8.ipynb"


def _load_builder(script_name: str):
  path = REPO_ROOT / "scripts" / script_name
  spec = importlib.util.spec_from_file_location(f"_nb_builder_{path.stem}", path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_committed_notebooks_match_builders():
  """Every committed standalone .ipynb must stay in sync with its scripts/build_*.py generator."""
  pairs = [
      ("build_kaggle_notebook.py", "build_notebook", "yam_kaggle_tpu_v5e8.ipynb"),
      ("build_mtp_ab_notebook.py", "build_mtp_ab_notebook", "yam_mtp_ab_kaggle_tpu_v5e8.ipynb"),
      ("build_smoke2_bench_notebook.py", "build_smoke2_notebook", "yam_smoke2_backend_bench_tpu_v5e8.ipynb"),
      ("build_loom_v2_bench_notebook.py", "build_loom_v2_notebook", "yam_loom_v2_bench_tpu_v5e8.ipynb"),
      ("build_loom_v2_cpu_prep_notebook.py", "build_loom_v2_cpu_prep_notebook", "yam_loom_v2_cpu_prep_kaggle.ipynb"),
      ("build_loom_v2_train_notebook.py", "build_loom_v2_train_notebook", "yam_loom_v2_train_kaggle_tpu_v5e8.ipynb"),
      ("build_loom_v2_probe_notebook.py", "build_loom_v2_probe_notebook", "yam_loom_v2_probe_kaggle.ipynb"),
      ("build_loom_v2_causal_depth_probe_notebook.py", "build_loom_v2_causal_depth_probe_notebook", "yam_loom_v2_causal_depth_probe_kaggle.ipynb"),
      ("build_loompythia_causal_depth_probe_notebook.py", "build_loompythia_causal_depth_probe_notebook", "loompythia_causal_depth_probe_kaggle.ipynb"),
      ("build_loom_v3_train_notebook.py", "build_loom_v3_train_notebook", "yam_loom_v3_train_kaggle_tpu_v5e8.ipynb"),
      ("build_loom_v4_train_notebook.py", "build_loom_v4_train_notebook", "yam_loom_v4_train_kaggle_tpu_v5e8.ipynb"),
      ("build_v3_sink_probe_notebook.py", "build_v3_sink_probe_notebook", "yam_v3_sink_probe_kaggle.ipynb"),
  ]
  for script_name, fn_name, nb_name in pairs:
    mod = _load_builder(script_name)
    expected = json.dumps(getattr(mod, fn_name)(), indent=2) + "\n"
    actual = (REPO_ROOT / "notebooks" / nb_name).read_text(encoding="utf-8")
    assert actual == expected, (
        f"Committed notebook {nb_name} is out of sync with scripts/{script_name}; "
        f"run `python scripts/{script_name}` to regenerate it."
    )


def test_kaggle_notebook_structure_and_end_to_end_execution():
  """Parse the generated .ipynb, validate Cell 1 config, and execute every cell standalone."""
  assert NB_PATH.exists(), f"Missing generated notebook at {NB_PATH}"
  nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

  assert nb["nbformat"] == 4
  cells = nb["cells"]
  assert len(cells) >= 10

  # Verify the very first cell is a code cell configuring all hyperparameters
  first_cell = cells[0]
  assert first_cell["cell_type"] == "code"
  first_src = "".join(first_cell["source"])
  for key in (
      "MODEL_PRESET",
      "QUICK_TINY_TEST",
      "VOCAB_SIZE = 50_304",
      "SEQ_LEN = 2048",
      "CHUNK_SIZE = 128",
      "USE_MAMBA3_FIRST_LAYER = True",
      "MAMBA3_MIMO_RANK = 4",
      "TPA_RANK_K = 8",
      "TPA_RANK_V = 8",
      "TN_GRAM_RANK = 1536",
      "MUON_LR",
      "DATA_MODE",
      "DATA_MIX",
      "PREFETCH_BATCHES",
      "ENABLE_WSD_STAGE2_MIX",
      "MAX_SESSION_MINUTES",
      "REMAINING_QUOTA_HOURS",
      "QUOTA_SAFETY_MARGIN_HOURS",
      "AUTO_RESUME_LATEST",
      "CKPT_SEARCH_DIRS",
      "KEEP_LAST_N_CKPTS",
      "LOAD_WEIGHTS_ONLY",
  ):
    assert key in first_src, f"Expected {key!r} in Cell 1 hyperparameter block"

  # Ensure no cell depends on importing the local `yam` package (truly self-contained!)
  for idx, cell in enumerate(cells):
    if cell["cell_type"] == "code":
      src = "".join(cell["source"])
      assert "from yam" not in src and "import yam" not in src, (
          f"Cell {idx} still imports local `yam` package!"
      )

  # Execute EVERY code cell in a fresh standalone namespace (with QUICK_TINY_TEST=True, 2 steps)
  # Temporarily verify it runs even with repo root removed from sys.path!
  ns: dict = {"__name__": "__main__"}
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != REPO_ROOT.resolve()]
  try:
    for idx, cell in enumerate(cells):
      if cell["cell_type"] != "code":
        continue
      src = "".join(cell["source"])
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("TOTAL_STEPS = 5", "TOTAL_STEPS = 2")
      exec(compile(src, f"{NB_PATH.name}#cell_{idx}", "exec"), ns, ns)
  finally:
    sys.path = old_sys_path

  # Verify training ran, produced finite loss & KV grad ratio, and decode sanity check succeeded
  assert len(ns["history"]["loss"]) == 2
  assert all(v == v and v > 0 for v in ns["history"]["loss"])
  assert all(v > 0 for v in ns["history"]["kv_grad_ratio"])
  assert len(ns["_generated"]) == 16


def test_smoke2_backend_bench_notebook_end_to_end(tmp_path):
  """Execute Smoke Run #2 benchmark notebook standalone (einsum 1x2, einsum 2x1, splash, coda_splash)."""
  smoke2_path = REPO_ROOT / "notebooks" / "yam_smoke2_backend_bench_tpu_v5e8.ipynb"
  assert smoke2_path.exists(), f"Missing Smoke Run #2 notebook at {smoke2_path}"
  nb = json.loads(smoke2_path.read_text(encoding="utf-8"))
  cells = nb["cells"]
  assert cells[0]["cell_type"] == "code"

  first_src = "".join(cells[0]["source"])
  for key in ("BENCH_CASES", "splash", "coda_splash", "online_einsum", "MAMBA3_MIMO_RANK"):
    assert key in first_src, f"Expected {key!r} in Smoke Run #2 Cell 1"

  for idx, cell in enumerate(cells):
    if cell["cell_type"] == "code":
      src = "".join(cell["source"])
      assert "from yam" not in src and "import yam" not in src, (
          f"Smoke2 cell {idx} still imports local `yam` package!"
      )

  ns: dict = {"__name__": "__main__"}
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != REPO_ROOT.resolve()]
  try:
    for idx, cell in enumerate(cells):
      if cell["cell_type"] != "code":
        continue
      src = "".join(cell["source"])
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace('OUT_DIR = "/kaggle/working/yam_smoke2_bench"', f'OUT_DIR = "{tmp_path}"')
      exec(compile(src, f"{smoke2_path.name}#cell_{idx}", "exec"), ns, ns)
  finally:
    sys.path = old_sys_path

  results = ns["bench_results"]
  assert len(results) == 4
  assert {r["attn_backend"] for r in results} == {"online_einsum", "splash", "coda_splash"}
  base_l1 = results[0]["step1_loss"]
  base_lf = results[0]["final_loss"]
  for r in results:
    assert r["steady_tok_s"] > 0.0
    assert abs(r["step1_loss"] - base_l1) < 1e-3, f"Step-1 loss mismatch on {r['name']}: {r['step1_loss']} vs {base_l1}"
    assert abs(r["final_loss"] - base_lf) < 1e-3, f"Final loss mismatch on {r['name']}: {r['final_loss']} vs {base_lf}"
  assert ns["decode_summary"]["decode_tok_s"] > 0.0
  assert (tmp_path / "smoke2_bench_results.json").exists()
