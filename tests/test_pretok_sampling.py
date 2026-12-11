"""Exercise the actual standalone sampler source emitted by both donor train builders."""

from __future__ import annotations

import ast
import json
import queue
import threading

import numpy as np
import pytest

from scripts.build_loom_v2_train_notebook import CELL_10_DONOR_AND_PREFETCH
from scripts.build_loom_v3_train_notebook import CELL_10_V3_DONOR_AND_PREFETCH


@pytest.fixture(scope="module", params=[
    pytest.param(CELL_10_DONOR_AND_PREFETCH, id="loom-v2"),
    pytest.param(CELL_10_V3_DONOR_AND_PREFETCH, id="loom-v3"),
])
def sampler_api(request):
  # Skip unrelated TPU initialization and live dataset discovery in the same cell.
  names = {"_PreTokSplitSampler", "_restore_pretok_samplers", "_pretok_checkpoint_meta", "LoomDonorPrefetchLoader",
           "_LiveOverTokStreamSampler", "_LiveOverTokStreamSamplerV3"}
  nodes = [n for n in ast.parse(request.param).body if getattr(n, "name", "") in names]
  ns = {"np": np, "queue": queue, "threading": threading}
  exec(compile(ast.Module(body=nodes, type_ignores=[]), "<notebook sampler>", "exec"), ns)
  return ns


@pytest.fixture
def sampler_class(sampler_api):
  return sampler_api["_PreTokSplitSampler"]


def _write_split(path, n_tokens, small_dtype=np.uint16):
  meta = {"n_tokens": n_tokens, "small_dtype": np.dtype(small_dtype).name}
  for key, offset in [("small_ids", 0), ("donor_u0", 10), ("donor_u1", 20), ("donor_u2", 30)]:
    meta[key] = f"{key}.bin"
    dtype = small_dtype if key == "small_ids" else np.int32
    np.arange(offset, offset + n_tokens, dtype=dtype).tofile(path / meta[key])
  return meta


@pytest.mark.parametrize("small_dtype", [np.uint16, np.int32])
def test_exact_length(sampler_class, tmp_path, small_dtype):
  sampler = sampler_class(tmp_path, _write_split(tmp_path, 5, small_dtype), seq_len=4, seed=3)
  x, y, u2, u1, u0 = sampler.sample_windows(3)
  for actual, offset in [(x, 0), (y, 1), (u2, 30), (u1, 20), (u0, 10)]:
    assert actual.dtype == np.int32
    np.testing.assert_array_equal(actual, np.tile(np.arange(4) + offset, (3, 1)))


def test_final_offset_reaches_last_target(sampler_class, tmp_path):
  sampler = sampler_class(tmp_path, _write_split(tmp_path, 6), seq_len=4, seed=0)
  x, y, u2, u1, u0 = sampler.sample_windows(16)
  assert set(x[:, 0]) == {0, 1}
  assert np.max(y[:, -1]) == 5
  for actual, offset in [(y, 1), (u2, 30), (u1, 20), (u0, 10)]:
    np.testing.assert_array_equal(actual, x + offset)


@pytest.mark.parametrize("n_tokens", [0, 4])
def test_split_too_short(sampler_class, tmp_path, n_tokens):
  with pytest.raises(ValueError, match=rf"{n_tokens} tokens; need at least 5"):
    sampler_class(tmp_path, _write_split(tmp_path, n_tokens), seq_len=4, seed=4)


def test_resume_matches_uninterrupted_across_batch_sizes(sampler_class, tmp_path):
  meta = _write_split(tmp_path, 41)
  running = sampler_class(tmp_path, meta, seq_len=4, seed=37)
  resumed = sampler_class(tmp_path, meta, seq_len=4, seed=37)
  batch_sizes = [32_767, 32_767, 5]  # cross a replay chunk and leave a cached half-word
  for size in batch_sizes:
    running.sample_windows(size)
  resumed.sample_windows(20)  # discard any stale/prefetched data on reset
  resumed.reset_for_windows(sum(batch_sizes))
  for size in [1, 7, 4]:
    for uninterrupted, restarted in zip(running.sample_windows(size), resumed.sample_windows(size), strict=True):
      np.testing.assert_array_equal(uninterrupted, restarted)


def test_legacy_replay_restores_state_then_unlocks_final_offset(sampler_api, sampler_class, tmp_path):
  seed, n_tok, seq_len, step, batch = 43, 6, 4, 17, 3
  rng = np.random.default_rng(seed)
  # Old high=1 and new high=2 consume different numbers of RNG words.
  for _ in range(step):
    rng.integers(0, n_tok - seq_len - 1, size=batch, dtype=np.int64)
  sampler = sampler_class(tmp_path, _write_split(tmp_path, n_tok), seq_len=seq_len, seed=seed)
  sampler_api["_restore_pretok_samplers"](sampler, None, {}, step, step * batch * seq_len, 1, 0, 0)
  assert sampler.rng.bit_generator.state == rng.bit_generator.state
  expected_starts = rng.integers(0, n_tok - seq_len, size=48, dtype=np.int64)
  np.testing.assert_array_equal(sampler.sample_windows(48)[0][:, 0], expected_starts)


def test_fresh_or_weights_only_reset_ignores_old_cursor(sampler_api, sampler_class, tmp_path):
  split = _write_split(tmp_path, 47)
  train = sampler_class(tmp_path, split, seq_len=4, seed=3)
  val = sampler_class(tmp_path, split, seq_len=4, seed=4)
  first_train, first_val = train.sample_windows(3), val.sample_windows(3)
  checkpoint = sampler_api["_pretok_checkpoint_meta"](train.rng.bit_generator.state, val)
  sampler_api["_restore_pretok_samplers"](train, val, checkpoint, 0, 0, 3, 1, 1)
  for actual, expected in zip(train.sample_windows(3) + val.sample_windows(3), first_train + first_val, strict=True):
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("prefetch", [0, 2])
def test_checkpoint_continues_committed_train_and_val_windows(sampler_api, sampler_class, tmp_path, prefetch):
  split = _write_split(tmp_path, 47)
  ahead = threading.Event()

  class TrainSampler(sampler_class):
    batches = 0

    def sample_windows(self, n_seqs):
      result = super().sample_windows(n_seqs)
      self.batches += 1
      if self.batches == 3:
        ahead.set()
      return result

  train = TrainSampler(tmp_path, split, seq_len=4, seed=37)
  val = sampler_class(tmp_path, split, seq_len=4, seed=999)
  loader = sampler_api["LoomDonorPrefetchLoader"](train, None, 1, 3, False, False, False, 0, 4, prefetch)
  with loader:
    loader.next_batch(1)
    if prefetch:
      assert ahead.wait(5)
    val.sample_windows(7)
    checkpoint = sampler_api["_pretok_checkpoint_meta"](loader.consumed_pretok_rng, val)
    checkpoint = json.loads(json.dumps(checkpoint))
    expected_x = np.concatenate([loader.next_batch(i)[0][0] for i in [2, 3]])
    expected_val = val.sample_windows(5)

  restored_train = sampler_class(tmp_path, split, seq_len=4, seed=37)
  restored_val = sampler_class(tmp_path, split, seq_len=4, seed=999)
  # Different batch size/eval cadence do not change the saved position (including half-words).
  sampler_api["_restore_pretok_samplers"](restored_train, restored_val, checkpoint, 1, 12, 6, 10, 2)
  np.testing.assert_array_equal(restored_train.sample_windows(6)[0], expected_x)
  for actual, expected in zip(restored_val.sample_windows(5), expected_val, strict=True):
    np.testing.assert_array_equal(actual, expected)
