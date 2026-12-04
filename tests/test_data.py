"""Unit tests for the unified HF Hub + Kaggle Hub streaming mixer (`yam/data.py`)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from yam.data import (
    DEFAULT_DATA_MIX,
    BinMemmapSource,
    MixedDataPipeline,
    PrefetchDataLoader,
    compute_stage2_start_step,
)
from yam.optim import make_wsd_schedule


def _make_digit_encoder(offset: int):
  """Deterministic tokenizer encoding space-separated ints -> [offset + int(tok)]."""

  def encode(text: str) -> list[int]:
    return [offset + int(tok) for tok in text.split()]

  return encode


def _int_encode(text: str) -> list[int]:
  return [int(tok) for tok in text.split()]


def test_default_data_mix_valid_and_stage2_alignment():
  assert len(DEFAULT_DATA_MIX) == 5
  w1_sum = sum(s["weight"] for s in DEFAULT_DATA_MIX)
  w2_sum = sum(s["stage2_weight"] for s in DEFAULT_DATA_MIX)
  assert abs(w1_sum - 1.0) < 1e-9
  assert abs(w2_sum - 1.0) < 1e-9
  for spec in DEFAULT_DATA_MIX:
    assert spec["kind"] == "hf"
    assert spec["target"]
    assert spec["text_field"]

  # Exact alignment with WSD schedule cooldown onset
  assert compute_stage2_start_step(20_000, 500, 2_000) == 18_001
  assert compute_stage2_start_step(4_000, 200, 400) == 3_601
  assert compute_stage2_start_step(4, 1, 1) == 4
  assert compute_stage2_start_step(100, 10, 0) is None

  # Verify the step right before stage2_start_step is still at peak LR,
  # and stage2_start_step (Optax 0-indexed step = stage2_start_step - 1) enters cooldown.
  import jax.numpy as jnp

  sched = make_wsd_schedule(1e-3, total_steps=100, warmup_steps=10, decay_steps=20)
  s2 = compute_stage2_start_step(100, 10, 20)
  assert s2 == 81
  assert abs(float(sched(jnp.asarray(s2 - 2))) - 1e-3) < 1e-7  # step 80 -> plateau
  assert float(sched(jnp.asarray(s2))) < 1e-3  # step 82 -> strictly decaying


def test_mixed_pipeline_combines_hf_kaggle_and_local_sources(tmp_path: Path, monkeypatch):
  """Mix HF + Kaggle files (JSONL/gz + Parquet) + Kaggle .bin + local TXT/gz + local .bin together."""
  seq_len = 8

  # 1. Mock `datasets.load_dataset` for kind="hf" (tokens in [100, 199])
  hf_rows = [{"body": " ".join(str(100 + ((i * 7 + j) % 90)) for j in range(12))} for i in range(6)]
  hf_rows.insert(2, {"body": "   "})  # empty whitespace row must be skipped

  fake_datasets = types.ModuleType("datasets")

  def _fake_load_dataset(target, config=None, split="train", streaming=True, **kwargs):
    assert streaming is True
    assert target == "fake-org/fake-hf"
    return list(hf_rows)

  fake_datasets.load_dataset = _fake_load_dataset
  monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

  # 2. Kaggle Hub files directory: JSONL + JSONL.gz (tokens in [200, 299])
  kg_files_dir = tmp_path / "kaggle_files_mount"
  kg_files_dir.mkdir()
  with open(kg_files_dir / "part_0.jsonl", "w", encoding="utf-8") as f:
    f.write("\n")  # blank line
    f.write(json.dumps({"text": ""}) + "\n")  # empty text
    f.write(json.dumps({"text": " ".join(str(200 + j) for j in range(15))}) + "\n")
  with gzip.open(kg_files_dir / "part_1.jsonl.gz", "wt", encoding="utf-8") as f:
    f.write(json.dumps({"text": " ".join(str(220 + j) for j in range(15))}) + "\n")

  # 3. Kaggle Hub multi-shard `.bin` directory (uint16 tokens in [300, 399])
  kg_bin_dir = tmp_path / "kaggle_bin_mount"
  kg_bin_dir.mkdir()
  np.arange(300, 340, dtype=np.uint16).tofile(kg_bin_dir / "shard_0.bin")
  np.arange(340, 390, dtype=np.uint16).tofile(kg_bin_dir / "shard_1.bin")

  # Mock `kagglehub.dataset_download`
  fake_kagglehub = types.ModuleType("kagglehub")

  def _fake_download(handle: str, path: str | None = None):
    if handle == "owner/kg-files":
      return str(kg_files_dir if path is None else kg_files_dir / path)
    if handle == "owner/kg-bins":
      return str(kg_bin_dir if path is None else kg_bin_dir / path)
    raise AssertionError(f"Unexpected kagglehub handle: {handle}")

  fake_kagglehub.dataset_download = _fake_download
  monkeypatch.setitem(sys.modules, "kagglehub", fake_kagglehub)

  # 4. Local TXT + TXT.gz files (tokens in [400, 499])
  local_txt_dir = tmp_path / "local_txt"
  local_txt_dir.mkdir()
  (local_txt_dir / "doc0.txt").write_text(" ".join(str(400 + j) for j in range(14)), encoding="utf-8")
  with gzip.open(local_txt_dir / "doc1.txt.gz", "wt", encoding="utf-8") as f:
    f.write(" ".join(str(420 + j) for j in range(14)))

  # 5. Local uint32 `.bin` with exact minimum length `seq_len + 1` (tokens in [500, 508])
  local_bin_path = tmp_path / "exact_min.bin"
  np.arange(500, 500 + seq_len + 1, dtype=np.uint32).tofile(local_bin_path)

  specs = [
      {"name": "hf_src", "weight": 0.25, "kind": "hf", "target": "fake-org/fake-hf", "text_field": "body"},
      {
          "name": "kg_jsonl",
          "weight": 0.20,
          "kind": "kaggle_files",
          "target": "owner/kg-files",
          "pattern": "part_*",
          "file_fmt": "jsonl",
          "text_field": "text",
      },
      {
          "name": "kg_bin",
          "weight": 0.20,
          "kind": "kaggle_bin",
          "target": "owner/kg-bins",
          "rel_path": "shard_*.bin",
          "token_dtype": "uint16",
      },
      {
          "name": "loc_txt",
          "weight": 0.20,
          "kind": "local_files",
          "target": str(local_txt_dir),
          "pattern": "doc*",
          "file_fmt": "text",
      },
      {
          "name": "loc_bin",
          "weight": 0.15,
          "kind": "local_bin",
          "target": str(local_bin_path),
          "token_dtype": "uint32",
      },
  ]

  # Optional: if pyarrow is installed, also verify Parquet streaming via kaggle_files!
  try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_file = kg_files_dir / "part_pq.parquet"
    tbl = pa.table({"text": [" ".join(str(600 + j) for j in range(15)), "   "]})
    pq.write_table(tbl, pq_file)
    specs.append(
        {
            "name": "kg_parquet",
            "weight": 0.15,
            "kind": "kaggle_files",
            "target": "owner/kg-files",
            "file_path": "part_pq.parquet",
            "text_field": "text",
        }
    )
  except ImportError:
    pass

  pipe = MixedDataPipeline(
      specs,
      seq_len=seq_len,
      vocab_size=1024,
      seed=7,
      custom_encode=_int_encode,
      eot_token=999,
  )

  # Pull 40 batches (320 sequences total) — far larger than finite files, verifying auto-looping!
  for step_i in range(1, 41):
    x, y = pipe.sample_batch(grad_accum=2, global_batch=4, step=step_i)
    assert x.shape == (2, 4, seq_len)
    assert y.shape == (2, 4, seq_len)
    assert x.dtype == np.int32 and y.dtype == np.int32
    assert np.array_equal(x[:, :, 1:], y[:, :, :-1])

  # Every single source must have been sampled and looped cleanly
  counts = pipe.seqs_per_source
  assert sum(counts) == 40 * 2 * 4
  assert all(c > 10 for c in counts), f"Expected all sources sampled, got {counts}"
  desc = pipe.describe()
  for spec in specs:
    assert spec["name"] in desc


def test_bin_source_rejects_undersized_shard(tmp_path: Path):
  tiny = tmp_path / "too_small.bin"
  np.arange(8, dtype=np.uint16).tofile(tiny)
  with pytest.raises(ValueError, match="too small"):
    BinMemmapSource(str(tiny), seq_len=8, token_dtype="uint16")


def test_wsd_stage2_weight_switch_exact_step(tmp_path: Path):
  """Verify sampling switches from weight -> stage2_weight at the exact stage2_start_step."""
  seq_len = 6
  bin_a = tmp_path / "a.bin"
  bin_b = tmp_path / "b.bin"
  np.full((64,), 11, dtype=np.uint16).tofile(bin_a)
  np.full((64,), 22, dtype=np.uint16).tofile(bin_b)

  specs = [
      {"name": "stage1_only", "weight": 1.0, "stage2_weight": 0.0, "kind": "local_bin", "target": str(bin_a)},
      {"name": "stage2_only", "weight": 0.0, "stage2_weight": 1.0, "kind": "local_bin", "target": str(bin_b)},
  ]
  pipe = MixedDataPipeline(specs, seq_len=seq_len, seed=123, stage2_start_step=4)
  assert pipe.has_stage2_shift is True
  assert "->" in pipe.describe()

  for step_i in (1, 2, 3):
    x, y = pipe.sample_batch(grad_accum=2, global_batch=2, step=step_i)
    assert np.all(x == 11) and np.all(y == 11)
  assert pipe.seqs_per_source == [12, 0]

  for step_i in (4, 5, 6):
    x, y = pipe.sample_batch(grad_accum=2, global_batch=2, step=step_i)
    assert np.all(x == 22) and np.all(y == 22)
  assert pipe.seqs_per_source == [12, 12]


def test_prefetch_loader_bit_for_bit_determinism_eof_and_errors(tmp_path: Path):
  """PrefetchDataLoader must match synchronous sampling bit-for-bit, handle EOF, close, and errors."""
  seq_len = 8
  bin_a = tmp_path / "a.bin"
  bin_b = tmp_path / "b.bin"
  np.arange(100, 300, dtype=np.uint16).tofile(bin_a)
  np.arange(400, 600, dtype=np.uint16).tofile(bin_b)
  specs = [
      {"name": "a", "weight": 0.8, "stage2_weight": 0.2, "kind": "local_bin", "target": str(bin_a)},
      {"name": "b", "weight": 0.2, "stage2_weight": 0.8, "kind": "local_bin", "target": str(bin_b)},
  ]

  p_sync = MixedDataPipeline(specs, seq_len=seq_len, seed=99, stage2_start_step=5)
  p_pref = MixedDataPipeline(specs, seq_len=seq_len, seed=99, stage2_start_step=5)
  p_zero = MixedDataPipeline(specs, seq_len=seq_len, seed=99, stage2_start_step=5)

  with (
      PrefetchDataLoader(p_pref, grad_accum=2, global_batch=3, total_steps=8, prefetch_batches=4) as l_pref,
      PrefetchDataLoader(p_zero, grad_accum=2, global_batch=3, total_steps=8, prefetch_batches=0) as l_zero,
  ):
    for step_i in range(1, 9):
      xs, ys = p_sync.sample_batch(2, 3, step=step_i)
      xp, yp = l_pref.next_batch(step=step_i)
      xz, yz = l_zero.next_batch(step=step_i)
      assert np.array_equal(xs, xp) and np.array_equal(ys, yp)
      assert np.array_equal(xs, xz) and np.array_equal(ys, yz)

    # Calling past total_steps raises StopIteration cleanly (no deadlock!)
    with pytest.raises(StopIteration):
      l_pref.next_batch()
    with pytest.raises(StopIteration):
      l_zero.next_batch()

  # Early close exits worker thread cleanly without hanging
  p_early = MixedDataPipeline(specs, seq_len=seq_len, seed=99)
  loader_early = PrefetchDataLoader(p_early, grad_accum=1, global_batch=2, total_steps=500, prefetch_batches=3)
  _ = loader_early.next_batch(step=1)
  worker_ref = loader_early._thread
  loader_early.close()
  assert worker_ref is not None and not worker_ref.is_alive()

  # Exception inside producer thread propagates to main thread
  class _FailingPipe:
    def sample_batch(self, grad_accum, global_batch, step=None):
      raise RuntimeError("simulated HF network error")

  with PrefetchDataLoader(_FailingPipe(), grad_accum=1, global_batch=1, prefetch_batches=2) as l_err:  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="simulated HF network error"):
      l_err.next_batch(step=1)


def test_zero_leakage_skip_seqs_and_ab_arm_parity(tmp_path: Path):
  """Skipping validation sequences ensures zero leakage & bit-for-bit Arm A vs Arm B parity."""
  seq_len = 4
  # JSON array file with unique sequential token IDs so any overlap is immediately detectable!
  json_a = tmp_path / "src_a.json"
  json_b = tmp_path / "src_b.json"
  json_a.write_text(
      json.dumps([{"text": " ".join(str(1000 + i * 5 + j) for j in range(5))} for i in range(40)]),
      encoding="utf-8",
  )
  json_b.write_text(
      json.dumps([{"text": " ".join(str(5000 + i * 5 + j) for j in range(5))} for i in range(40)]),
      encoding="utf-8",
  )

  specs = [
      {"name": "a", "weight": 0.6, "kind": "local_files", "target": str(json_a), "file_fmt": "json"},
      {"name": "b", "weight": 0.4, "kind": "local_files", "target": str(json_b), "file_fmt": "json"},
  ]

  # 1. Draw held-out validation batches and record seqs consumed per source
  val_pipe = MixedDataPipeline(specs, seq_len=seq_len, seed=1042, custom_encode=_int_encode, eot_token=0)
  val_seqs: set[tuple[int, ...]] = set()
  for _ in range(3):
    vx, _ = val_pipe.sample_batch(grad_accum=1, global_batch=4)
    for row in vx[0]:
      val_seqs.add(tuple(int(t) for t in row))
  val_skip = val_pipe.seqs_per_source
  assert sum(val_skip) == 12

  # 2. Create Arm A and Arm B streams skipping exact validation sequences
  arm_a = MixedDataPipeline(
      specs, seq_len=seq_len, seed=42, skip_seqs_per_source=val_skip, custom_encode=_int_encode, eot_token=0
  )
  arm_b = MixedDataPipeline(
      specs, seq_len=seq_len, seed=42, skip_seqs_per_source=val_skip, custom_encode=_int_encode, eot_token=0
  )

  with (
      PrefetchDataLoader(arm_a, grad_accum=1, global_batch=4, total_steps=5, prefetch_batches=3) as la,
      PrefetchDataLoader(arm_b, grad_accum=1, global_batch=4, total_steps=5, prefetch_batches=3) as lb,
  ):
    for step_i in range(1, 6):
      xa, ya = la.next_batch(step=step_i)
      xb, yb = lb.next_batch(step=step_i)
      # Exact Arm A vs Arm B batch parity!
      assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
      # Zero validation leakage!
      for row in xa[0]:
        assert tuple(int(t) for t in row) not in val_seqs
