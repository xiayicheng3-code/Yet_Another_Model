"""Memory regressions in the standalone notebook input pipeline (no real donor needed)."""

import ast
from concurrent.futures import ThreadPoolExecutor
import os
import queue
import threading

import numpy as np
import pytest

from scripts.build_loom_v3_train_notebook import (
    CELL_01_HYPERPARAMS as V3_CELL_01_HYPERPARAMS,
    CELL_10_V3_DONOR_AND_PREFETCH,
)
from scripts.build_loom_v4_train_notebook import (
    CELL_01_HYPERPARAMS as V4_CELL_01_HYPERPARAMS,
)


def _classes(**overrides):
  names = {"DonorArtifactBundle", "LoomDonorPrefetchLoader", "_LiveOverTokStreamSamplerV3",
           "_CachedLiveValSampler", "_PreTokSplitSampler"}
  nodes = [node for node in ast.parse(CELL_10_V3_DONOR_AND_PREFETCH).body
           if isinstance(node, ast.ClassDef) and node.name in names]
  ns = dict(np=np, queue=queue, threading=threading, os=os, ThreadPoolExecutor=ThreadPoolExecutor, **overrides)
  exec("from __future__ import annotations\n" + "\n".join(ast.unparse(node) for node in nodes), ns)
  return ns


def test_filled_validation_cache_releases_live_sampler():
  ns = _classes()

  class Live:
    def __init__(self, **kwargs):
      self.calls = 0

    def sample_windows(self, n_seqs, step):
      self.calls += 1
      return (np.full(n_seqs, self.calls),) * 5

  ns["_LiveOverTokStreamSamplerV3"] = Live
  val = ns["_CachedLiveValSampler"]([], None, 4, 8, 1, eval_steps=2)
  first = val.sample_windows(2)
  assert val._inner is not None
  second = val.sample_windows(2)
  assert val._inner is None
  assert val.sample_windows(2) is first and val.sample_windows(2) is second


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("use_donor", [True, False])
def test_prefetch_only_expands_consumed_batches(depth, use_donor):
  calls = []

  class Donor:
    def gather_donor_tensors(self, u2, u1, u0, **kwargs):
      calls.append(threading.current_thread())
      return u1[..., None], u2[..., None]

  class Sampler:
    step = 0

    def sample_windows(self, n):
      self.step += 1
      return tuple(np.full((n, 3), 10*self.step + i) for i in range(5))

  loader = _classes()["LoomDonorPrefetchLoader"](Sampler(), Donor(), 2, 4, True, True, use_donor, 0, 8, depth)
  with loader:
    for step in (1, 2, 3):
      result = loader.next_batch(step)
      assert result[0].shape == (2, 4, 3)
      assert (result[0] == 10*step).all()
      assert (result[1] == 10*step + 1).all()
      if use_donor:
        assert (result[2] == 10*step + 3).all() and (result[3] == 10*step + 2).all()
      else:
        assert len(result) == 2
  assert calls == ([threading.current_thread()] * 3 if use_donor else [])


@pytest.mark.parametrize("workers", [1, 3])
def test_donor_dequant_scratch_is_tiled_and_gather_order_preserved(workers):
  sizes = []

  def rows(u2, u1, u0, **kwargs):
    sizes.append(u0.size)
    return u0

  ns = _classes(GATHER_WORKERS=workers, compute_qwen4_ple_rows=rows,
                gather_dequant_4bit_rows=lambda table, scales, idx, **kw: table[idx])
  b = ns["DonorArtifactBundle"]()
  b.engram_n_heads = b.engram_heads_per_ngram = 1
  b.engram_head_dim = b.donor_embed_dim = 2
  b.donor_embed_mm = np.arange(32, dtype=np.float16).reshape(16, 2)
  b.engram_packed_mm = b.donor_embed_mm + 1
  b.engram_scales_mm = b.engram_multipliers = b.engram_head_vocabs = b.engram_head_offsets = np.ones(1)
  ids = (np.arange(2*3073) % 16).reshape(2, 3073)
  try:
    de, eg = b.gather_donor_tensors(ids, ids, ids, True, True)
    np.testing.assert_array_equal(de, b.donor_embed_mm[ids])
    np.testing.assert_array_equal(eg, b.engram_packed_mm[ids])
    assert sum(sizes) == ids.size and max(sizes) <= 2048
  finally:
    b.close()


def test_preload_donor_to_ram_defaults_to_auto_and_respects_cgroup(tmp_path):
  from pathlib import Path
  from typing import Sequence

  # Both v3 and v4 Kaggle TPU notebooks must default to "auto" so ~330 GiB TPU v5e-8
  # VMs sequentially preload the ~11 GiB donor tables instead of random-reading /kaggle/input FUSE.
  assert 'PRELOAD_DONOR_TO_RAM = "auto"' in V3_CELL_01_HYPERPARAMS
  assert 'PRELOAD_DONOR_TO_RAM = "auto"' in V4_CELL_01_HYPERPARAMS

  fn_nodes = [
      node for node in ast.parse(CELL_10_V3_DONOR_AND_PREFETCH).body
      if isinstance(node, ast.FunctionDef) and node.name == "_should_preload_donor_ram"
  ]
  assert len(fn_nodes) == 1
  fn_src = "from __future__ import annotations\n" + ast.unparse(fn_nodes[0])

  meminfo = tmp_path / "meminfo"
  cg_max = tmp_path / "memory.max"
  cg_cur = tmp_path / "memory.current"

  def _eval(preload_setting, mem_avail_gib: float, cgroup_max_str: str | None, cgroup_cur_gib: float = 2.0) -> bool:
    meminfo.write_text(f"MemTotal:       350000000 kB\nMemAvailable:   {int(mem_avail_gib * 1024 * 1024)} kB\n")
    if cgroup_max_str is None:
      cg_max.unlink(missing_ok=True)
      cg_cur.unlink(missing_ok=True)
    else:
      cg_max.write_text(cgroup_max_str + "\n")
      cg_cur.write_text(f"{int(cgroup_cur_gib * (1024**3))}\n")
    ns = dict(Path=Path, Sequence=Sequence, PRELOAD_DONOR_TO_RAM=preload_setting, QUICK_TINY_TEST=False)
    exec(fn_src, ns)
    return ns["_should_preload_donor_ram"](meminfo_path=meminfo, cgroup_paths=((cg_max, cg_cur),))

  # 1. Kaggle TPU v5e-8 (~320 GiB available, cgroup "max") -> preloads into host RAM
  assert _eval("auto", 320.0, "max") is True
  # 2. Kaggle 30 GiB CPU/GPU container running on a 320 GiB host node -> respects cgroup cap and mmaps
  assert _eval("auto", 320.0, str(30 * (1024**3)), cgroup_cur_gib=2.0) is False
  # 3. Kaggle TPU container with 128 GiB cgroup cap -> preloads into host RAM
  assert _eval("auto", 320.0, str(128 * (1024**3)), cgroup_cur_gib=4.0) is True
  # 4. Explicit True / False overrides always win
  assert _eval(True, 8.0, str(16 * (1024**3))) is True
  assert _eval(False, 320.0, "max") is False
