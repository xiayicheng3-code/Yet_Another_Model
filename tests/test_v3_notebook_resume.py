"""Exercise the actual standalone v3 notebook across a save and a fresh kernel."""

import json
from pathlib import Path

import numpy as np


def test_v3_pretokenized_resume_with_changed_batch(tmp_path):
  nb = Path(__file__).resolve().parents[1] / "notebooks" / "yam_loom_v3_train_kaggle_tpu_v5e8.ipynb"
  cells = json.loads(nb.read_text())["cells"]
  split = {"n_tokens": 25}
  ids = np.arange(25) % 6  # includes EOS; input at EOS must not contribute to loss
  for field in ("small_ids", "donor_u0", "donor_u1", "donor_u2"):
    split[field] = field
    ids.astype(np.uint16 if field == "small_ids" else np.int32).tofile(tmp_path / field)
  np.save(tmp_path / "de.npy", np.ones((8, 16), dtype=np.float16))
  (tmp_path / "qwen4_donor_manifest.json").write_text(json.dumps({
      "small_vocab_size": 8, "donor_vocab_size": 8, "donor_embed": {"file": "de.npy"},
      "pretokenized": {"train": split, "val": split},
  }))
  ckpts = tmp_path / "checkpoints"
  for total, batch in ((1, 1), (2, 2)):
    ns = {"__name__": "__main__"}
    for cell in cells:
      if cell["cell_type"] != "code":
        continue
      src = "".join(cell["source"])
      if cell["id"] == "cell-01-hyperparams":
        exec(src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True"), ns)
        ns.update(AUTO_INSTALL_DEPS=False, DONOR_SEARCH_DIRS=[str(tmp_path)],
                  CKPT_DIR=str(ckpts), CKPT_SEARCH_DIRS=[str(ckpts)],
                  AUTO_RESUME_LATEST=True, SAVE_FINAL_CKPT=True, TOTAL_STEPS=total,
                  BATCH_PER_DEV=batch, GRAD_ACCUM=1, LOG_EVERY=1, EVAL_EVERY=1, EVAL_STEPS=1,
                  SEQ_LEN=8, CHUNK_SIZE=4, TRUNK_BLOCK_SCHEDULE=(0,), N_TRUNK_BLOCKS=1,
                  N_GLOBAL_KV_GROUPS=1, TRUNK_KV_GROUP_OF_BLOCK=(0,), KV_WRITE_AFTER_EXEC_BLOCKS=(0,),
                  N_CODA_LAYERS=1, CODA_KV_GROUP_OF_LAYER=(0,), RUN_GEN_SANITY_CHECK=False)
      else:
        exec(compile(src, cell["id"], "exec"), ns)
    assert ns["ACTIVE_DATA_MODE"] == "pretokenized"
    assert ns["history"]["step"] == [total]
    assert ns["history"]["val_step"] == [total]
    assert np.isfinite(ns["history"]["loss"] + ns["history"]["val_loss"]).all()
    ndev = ns["n_devices"]
    expected_tokens = (8 if total == 1 else 24) * ndev
    assert ns["history"]["tokens"] == [expected_tokens]
    meta = json.loads((ckpts / f"step_{total:06d}" / "yam_ckpt_ready.json").read_text())
    assert meta["tokens_seen"] == expected_tokens
    assert meta["pretok_rng"] and meta["pretok_val_rng"]
