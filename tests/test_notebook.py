"""Verify the self-contained Kaggle TPU v5e-8 notebook structure and full cell-by-cell execution."""

from __future__ import annotations

import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "yam_kaggle_tpu_v5e8.ipynb"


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
