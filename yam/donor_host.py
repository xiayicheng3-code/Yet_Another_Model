"""Host-RAM Qwen4 Donor Embedding / 4-bit External Engram tables and Async CPU Prefetch Loader.

Keeps frozen Qwen4 donor tables (~0.95 GiB FP16 `donor_embed` + ~10.13 GiB NF4/UE5M3
External Engram) strictly in CPU host RAM (0 GiB TPU HBM) and overlaps multi-threaded
OverTokenizer streaming + 4-bit Engram gather/dequant with TPU training steps.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Sequence
import zlib

import numpy as np

from yam.over_tokenizer import (
    ByteLevelBPE,
    OverTokenizer,
    compute_qwen4_ple_rows,
    gather_dequant_4bit_rows,
)


DEFAULT_DATA_MIX: list[dict[str, Any]] = [
    {"name": "finepdfs_edu", "weight": 0.30, "stage2_weight": 0.35, "repo": "HuggingFaceFW/finepdfs_edu_100BT-shuffled", "config": None,             "split": "train", "text_field": "text"},
    {"name": "climbmix",     "weight": 0.25, "stage2_weight": 0.15, "repo": "karpathy/climbmix-400b-shuffle",            "config": None,             "split": "train", "text_field": "text"},
    {"name": "stackv2_edu",  "weight": 0.25, "stage2_weight": 0.25, "repo": "common-pile/stackv2_edu_filtered",          "config": None,             "split": "train", "text_field": "text"},
    {"name": "finemath",     "weight": 0.15, "stage2_weight": 0.20, "repo": "HuggingFaceTB/finemath",                    "config": "finemath-4plus", "split": "train", "text_field": "text"},
    {"name": "gutenberg",    "weight": 0.05, "stage2_weight": 0.05, "repo": "common-pile/project_gutenberg_filtered",    "config": None,             "split": "train", "text_field": "text"},
]


def available_host_ram_gib(
    meminfo_path: Path = Path("/proc/meminfo"),
    cgroup_paths: tuple[tuple[Path, Path], ...] = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ),
    ),
) -> float | None:
  """Return cgroup-aware available host RAM in GiB (or None if unavailable)."""
  try:
    avail_bytes: int | None = None
    if meminfo_path.is_file():
      for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
          avail_bytes = int(line.split()[1]) * 1024
          break
    for lim_p, cur_p in cgroup_paths:
      if lim_p.is_file():
        raw_lim = lim_p.read_text(encoding="utf-8").strip()
        if raw_lim and raw_lim != "max":
          lim_b = int(raw_lim)
          if 0 < lim_b < (1 << 50):
            cur_b = int(cur_p.read_text(encoding="utf-8").strip()) if cur_p.is_file() else 0
            cg_avail = max(0, lim_b - max(0, cur_b))
            avail_bytes = cg_avail if avail_bytes is None else min(avail_bytes, cg_avail)
    if avail_bytes is not None:
      return avail_bytes / (1024**3)
  except Exception:
    pass
  return None


def should_preload_donor_ram(mode: str | bool = "auto", min_gib: float = 28.0) -> bool:
  if mode is True or str(mode).lower() == "true":
    return True
  if mode is False or str(mode).lower() == "false":
    return False
  avail = available_host_ram_gib()
  return avail is not None and avail >= min_gib


def doc_is_val(raw_txt: str, val_hash_mod: int = 32) -> bool:
  """Deterministic content hash on the unsliced document prefix so train & val are 100% disjoint."""
  return (zlib.crc32(raw_txt[:512].encode("utf-8", "ignore")) % max(2, int(val_hash_mod))) == 0


class DonorArtifactBundle:
  """Auto-discovered Qwen4 donor bundle kept strictly in CPU host RAM / OS page cache (0 GiB HBM!)."""

  def __init__(self, gather_workers: int = 0, overtok_workers: int = 4) -> None:
    self.manifests: list[tuple[Path, dict[str, Any]]] = []
    self.over_tok: OverTokenizer | None = None
    self.donor_vocab_size: int | None = None
    self.small_vocab_size: int | None = None
    self.donor_embed_mm: np.ndarray | None = None
    self.donor_embed_dim: int = 0
    self.lm_head_init_path: Path | None = None
    self.lm_head_init_shape: tuple[int, int] | None = None

    self.engram_packed_mm: np.ndarray | None = None
    self.engram_scales_mm: np.ndarray | None = None
    self.engram_quant_format: str = "int4_row"
    self.engram_group_size: int = 32
    self.engram_multipliers: np.ndarray | None = None
    self.engram_head_vocabs: np.ndarray | None = None
    self.engram_head_offsets: np.ndarray | None = None
    self.engram_heads_per_ngram: int = 8
    self.engram_n_heads: int = 16
    self.engram_head_dim: int = 128

    self.pretok_dir: Path | None = None
    self.pretok_train: dict[str, Any] | None = None
    self.pretok_val: dict[str, Any] | None = None

    cpu_n = os.cpu_count() or 8
    self.gather_workers: int = (
        int(gather_workers)
        if int(gather_workers) > 0
        else min(max(int(overtok_workers), 8), cpu_n)
    )
    self._gather_pool: ThreadPoolExecutor | None = None

  def close(self) -> None:
    if self._gather_pool is not None:
      self._gather_pool.shutdown(wait=False)
      self._gather_pool = None

  @classmethod
  def discover(
      cls,
      search_dirs: Sequence[str | Path],
      *,
      preload_to_ram: str | bool = "auto",
      gather_workers: int = 0,
      overtok_workers: int = 4,
      max_depth: int = 6,
  ) -> "DonorArtifactBundle":
    """Scan `search_dirs` for `qwen4_donor_manifest.json` files and load/preload host tables."""
    bundle = cls(gather_workers=gather_workers, overtok_workers=overtok_workers)
    found_paths: list[Path] = []
    seen: set[Path] = set()

    for raw_root in search_dirs:
      root = Path(raw_root).expanduser()
      if not root.exists() or not root.is_dir():
        continue
      root_res = root.resolve()
      base_depth = len(root_res.parts)
      for cur, dirnames, filenames in os.walk(root_res):
        cur_p = Path(cur)
        depth = len(cur_p.parts) - base_depth
        if "qwen4_donor_manifest.json" in filenames:
          mp = (cur_p / "qwen4_donor_manifest.json").resolve()
          if mp not in seen:
            seen.add(mp)
            found_paths.append(mp)
        if depth >= max_depth:
          dirnames[:] = []
        else:
          dirnames[:] = [
              d for d in dirnames
              if d not in {".git", ".jax_cache", "__pycache__", ".ipynb_checkpoints"} and not d.startswith(".")
          ]

    found_paths.sort()
    do_ram = should_preload_donor_ram(preload_to_ram)
    for mp in found_paths:
      try:
        data = json.loads(mp.read_text(encoding="utf-8"))
      except Exception as exc:
        print(f"[donor] Skipping unreadable manifest {mp}: {exc}", flush=True)
        continue
      base_dir = mp.parent
      bundle.manifests.append((mp, data))

      if bundle.donor_vocab_size is None and data.get("donor_vocab_size"):
        bundle.donor_vocab_size = int(data["donor_vocab_size"])
      if bundle.small_vocab_size is None and data.get("small_vocab_size"):
        bundle.small_vocab_size = int(data["small_vocab_size"])

      # Load OverTokenizer (once)
      if bundle.over_tok is None:
        dt_file = data.get("donor_tokenizer_file")
        st_file = data.get("subset_tokenizer_file")
        if dt_file and st_file and (base_dir / dt_file).is_file() and (base_dir / st_file).is_file():
          donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(base_dir / dt_file)
          bundle.over_tok = OverTokenizer.load_with_donor(base_dir / st_file, donor_bpe)

      # Preload or mmap donor_embed_fp16.npy (0 GiB TPU HBM!)
      de_meta = data.get("donor_embed")
      if bundle.donor_embed_mm is None and isinstance(de_meta, dict) and de_meta.get("file"):
        de_path = base_dir / de_meta["file"]
        if de_path.is_file():
          if do_ram:
            t0 = time.perf_counter()
            bundle.donor_embed_mm = np.load(de_path, mmap_mode=None)
            print(
                f"[donor] Preloaded {de_path.name} ({bundle.donor_embed_mm.nbytes / (1024**3):.2f} GiB) "
                f"into host RAM in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
          else:
            bundle.donor_embed_mm = np.load(de_path, mmap_mode="r")
          bundle.donor_embed_dim = int(bundle.donor_embed_mm.shape[1])

      # Record SVD lm_head warm-start path
      lm_meta = data.get("lm_head_init")
      if bundle.lm_head_init_path is None and isinstance(lm_meta, dict) and lm_meta.get("file"):
        lm_path = base_dir / lm_meta["file"]
        if lm_path.is_file():
          bundle.lm_head_init_path = lm_path
          bundle.lm_head_init_shape = tuple(int(x) for x in lm_meta["shape"])

      # Preload or mmap 4-bit Engram table + scales (0 GiB TPU HBM!)
      eg_meta = data.get("engram_4bit") or data.get("engram_int4")
      if bundle.engram_packed_mm is None and isinstance(eg_meta, dict) and eg_meta.get("packed_file"):
        pk_path = base_dir / eg_meta["packed_file"]
        sc_path = base_dir / eg_meta["scales_file"]
        if pk_path.is_file() and sc_path.is_file():
          n_rows = int(eg_meta["num_rows"])
          h_dim = int(eg_meta["head_dim"])
          if do_ram:
            t0 = time.perf_counter()
            bundle.engram_packed_mm = np.fromfile(pk_path, dtype=np.uint8).reshape(n_rows, h_dim // 2)
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode=None)
            tot_g = (bundle.engram_packed_mm.nbytes + bundle.engram_scales_mm.nbytes) / (1024**3)
            print(
                f"[donor] Preloaded {pk_path.name} + {sc_path.name} ({tot_g:.2f} GiB) "
                f"into host RAM in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
          else:
            bundle.engram_packed_mm = np.memmap(pk_path, dtype=np.uint8, mode="r", shape=(n_rows, h_dim // 2))
            bundle.engram_scales_mm = np.load(sc_path, mmap_mode="r")
            print(
                f"[donor] Mmapped {pk_path.name} ({n_rows:,d}x{h_dim}, "
                f"~{n_rows * (h_dim // 2) / (1024**3):.2f} GiB; preload={preload_to_ram!r})",
                flush=True,
            )
          bundle.engram_quant_format = str(eg_meta.get("quant_format", "int4_row"))
          bundle.engram_group_size = int(eg_meta.get("group_size", 32))
          bundle.engram_multipliers = np.asarray(eg_meta["multipliers"], dtype=np.int64)
          bundle.engram_head_vocabs = np.asarray(eg_meta["head_vocabs"], dtype=np.int64)
          bundle.engram_head_offsets = np.asarray(eg_meta["head_offsets"], dtype=np.int64)
          bundle.engram_heads_per_ngram = int(eg_meta.get("heads_per_ngram", len(bundle.engram_head_vocabs) // 2))
          bundle.engram_n_heads = int(eg_meta.get("n_heads", len(bundle.engram_head_vocabs)))
          bundle.engram_head_dim = h_dim

      # Discover pre-tokenized splits (train and/or fixed val)
      pt_meta = data.get("pretokenized")
      if isinstance(pt_meta, dict):
        tr = pt_meta.get("train")
        if (
            bundle.pretok_train is None
            and isinstance(tr, dict)
            and all((base_dir / tr[k]).is_file() for k in ("small_ids", "donor_u0", "donor_u1", "donor_u2"))
        ):
          bundle.pretok_dir = base_dir
          bundle.pretok_train = tr
        va = pt_meta.get("val")
        if (
            bundle.pretok_val is None
            and isinstance(va, dict)
            and all((base_dir / va[k]).is_file() for k in ("small_ids", "donor_u0", "donor_u1", "donor_u2"))
        ):
          if bundle.pretok_dir is None:
            bundle.pretok_dir = base_dir
          bundle.pretok_val = va

    if bundle.donor_embed_mm is not None and bundle.donor_vocab_size is not None:
      if bundle.donor_embed_mm.shape[0] < bundle.donor_vocab_size:
        raise ValueError(
            f"donor_embed_fp16 rows ({bundle.donor_embed_mm.shape[0]:,d}) < donor_vocab_size "
            f"({bundle.donor_vocab_size:,d}) — mismatched donor artifacts!"
        )
    return bundle

  @property
  def has_engram(self) -> bool:
    return self.engram_packed_mm is not None and self.engram_scales_mm is not None

  @property
  def has_donor_embed(self) -> bool:
    return self.donor_embed_mm is not None and self.donor_embed_dim > 0

  @property
  def engram_dim_23(self) -> int:
    return self.engram_n_heads * self.engram_head_dim

  @property
  def engram_dim_2(self) -> int:
    return self.engram_heads_per_ngram * self.engram_head_dim

  def gather_donor_tensors(
      self,
      u2: np.ndarray,
      u1: np.ndarray,
      u0: np.ndarray,
      want_donor_embed: bool,
      want_engram: bool,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Multi-threaded CPU gather of `(donor_embeds, engram_23)` in float16.

    Bigram `engram_2` is bit-identical to `engram_23[..., :engram_dim_2]` and is
    sliced on-device inside `LoomYAMv4Model.__call__`.
    """
    lead = u0.shape
    do_de = bool(want_donor_embed and self.has_donor_embed)
    do_eg = bool(want_engram and self.has_engram)
    if not do_de and not do_eg:
      return np.zeros(lead + (1,), dtype=np.float16), np.zeros(lead + (1,), dtype=np.float16)

    u0_f = np.asarray(u0, dtype=np.int64).reshape(-1)
    u1_f = np.asarray(u1, dtype=np.int64).reshape(-1)
    u2_f = np.asarray(u2, dtype=np.int64).reshape(-1)
    n_tok = int(u0_f.shape[0])

    donor_emb_f = (
        np.empty((n_tok, self.donor_embed_dim), dtype=np.float16)
        if do_de
        else np.zeros((n_tok, 1), dtype=np.float16)
    )
    e23_f = (
        np.empty((n_tok, self.engram_dim_23), dtype=np.float16)
        if do_eg
        else np.zeros((n_tok, 1), dtype=np.float16)
    )

    if do_de:
      assert self.donor_embed_mm is not None
      max_emb_id = self.donor_embed_mm.shape[0] - 1
    if do_eg:
      assert (
          self.engram_packed_mm is not None
          and self.engram_scales_mm is not None
          and self.engram_multipliers is not None
          and self.engram_head_vocabs is not None
          and self.engram_head_offsets is not None
      )

    def _fill_slice(bounds: tuple[int, int]) -> None:
      s0, s1 = bounds
      if do_de:
        idx_s = np.clip(u0_f[s0:s1], 0, max_emb_id)
        donor_emb_f[s0:s1] = self.donor_embed_mm[idx_s]
      if do_eg:
        rows_s = compute_qwen4_ple_rows(
            u2_f[s0:s1],
            u1_f[s0:s1],
            u0_f[s0:s1],
            multipliers=self.engram_multipliers,
            head_vocabs=self.engram_head_vocabs,
            head_offsets=self.engram_head_offsets,
            heads_per_ngram=self.engram_heads_per_ngram,
        )
        vals_s = gather_dequant_4bit_rows(
            self.engram_packed_mm,
            self.engram_scales_mm,
            rows_s,
            quant_format=self.engram_quant_format,
            group_size=self.engram_group_size,
            out_dtype=np.float16,
        )
        e23_f[s0:s1] = vals_s.reshape(s1 - s0, self.engram_dim_23)

    n_workers = self.gather_workers
    tile = min(2048, max(1, (n_tok + n_workers - 1) // n_workers))
    slices = ((i, min(i + tile, n_tok)) for i in range(0, n_tok, tile))
    if n_workers > 1 and n_tok >= 4096:
      if self._gather_pool is None:
        self._gather_pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="loom-gather")
      list(self._gather_pool.map(_fill_slice, slices))
    else:
      for bounds in slices:
        _fill_slice(bounds)

    donor_emb = donor_emb_f.reshape(lead + (self.donor_embed_dim if do_de else 1,))
    e23 = e23_f.reshape(lead + (self.engram_dim_23 if do_eg else 1,))
    return donor_emb, e23

  def summary(self) -> str:
    if not self.manifests:
      return "No donor manifest mounted (trainable embeddings + zero Engram)"
    parts = [f"manifests={len(self.manifests)}", f"gather_workers={self.gather_workers}"]
    if self.over_tok is not None:
      parts.append(f"OverTokenizer({self.over_tok.small_bpe.vocab_size:,d}->{self.over_tok.donor_bpe.vocab_size:,d})")
    if self.has_engram:
      assert self.engram_packed_mm is not None
      parts.append(
          f"{self.engram_quant_format.upper()} Engram({self.engram_packed_mm.shape[0]:,d}x{self.engram_head_dim}, "
          f"g={self.engram_group_size}, e23={self.engram_dim_23}, e2={self.engram_dim_2})"
      )
    if self.has_donor_embed:
      assert self.donor_embed_mm is not None
      parts.append(f"FP16 Embed({self.donor_embed_mm.shape[0]:,d}x{self.donor_embed_dim})")
    if self.lm_head_init_path is not None:
      parts.append(f"SVD lm_head({self.lm_head_init_shape})")
    if self.pretok_train is not None:
      parts.append(f"PreTok train={self.pretok_train['n_tokens']:,d} tok")
    if self.pretok_val is not None:
      parts.append(f"PreTok val={self.pretok_val['n_tokens']:,d} tok")
    return " | ".join(parts)


class PreTokSplitSampler:
  """Zero-overhead memmap sampler for pre-tokenized `.u16`/`.i32` splits (train or fixed val)."""

  def __init__(self, base_dir: Path, meta: dict[str, Any], seq_len: int, seed: int) -> None:
    self.seq_len = int(seq_len)
    n_tok = int(meta["n_tokens"])
    small_dtype = np.uint16 if str(meta.get("small_dtype", "uint16")) == "uint16" else np.int32
    self.small = np.memmap(base_dir / meta["small_ids"], dtype=small_dtype, mode="r", shape=(n_tok,))
    self.u0 = np.memmap(base_dir / meta["donor_u0"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u1 = np.memmap(base_dir / meta["donor_u1"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.u2 = np.memmap(base_dir / meta["donor_u2"], dtype=np.int32, mode="r", shape=(n_tok,))
    self.n_tokens = n_tok
    self.base_seed = int(seed)
    self.rng = np.random.default_rng(self.base_seed)

  def reset_for_step(self, start_step: int, n_seqs_per_step: int = 0) -> None:
    del n_seqs_per_step
    self.rng = np.random.default_rng(self.base_seed + int(start_step) * 1_000_003)

  def sample_windows(
      self, n_seqs: int
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    win = self.seq_len + 1
    max_off = self.n_tokens - win
    if max_off <= 0:
      raise ValueError(f"PreTok split too short ({self.n_tokens}) for seq_len={self.seq_len}")
    offs = self.rng.integers(0, max_off, size=n_seqs)
    x = np.empty((n_seqs, self.seq_len), dtype=np.int32)
    y = np.empty((n_seqs, self.seq_len), dtype=np.int32)
    u2 = np.empty((n_seqs, self.seq_len), dtype=np.int32)
    u1 = np.empty((n_seqs, self.seq_len), dtype=np.int32)
    u0 = np.empty((n_seqs, self.seq_len), dtype=np.int32)
    for i, o in enumerate(offs):
      oi = int(o)
      seg = self.small[oi : oi + win].astype(np.int32)
      x[i] = seg[:-1]
      y[i] = seg[1:]
      u2[i] = self.u2[oi : oi + self.seq_len]
      u1[i] = self.u1[oi : oi + self.seq_len]
      u0[i] = self.u0[oi : oi + self.seq_len]
    return x, y, u2, u1, u0

  def deterministic_eval_batches(
      self, global_batch: int, n_steps: int
  ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Non-overlapping deterministic windows for paired A/B validation."""
    win = self.seq_len + 1
    max_wins = (self.n_tokens - 1) // self.seq_len
    out = []
    idx = 0
    for _ in range(n_steps):
      x = np.empty((global_batch, self.seq_len), dtype=np.int32)
      y = np.empty((global_batch, self.seq_len), dtype=np.int32)
      u2 = np.empty((global_batch, self.seq_len), dtype=np.int32)
      u1 = np.empty((global_batch, self.seq_len), dtype=np.int32)
      u0 = np.empty((global_batch, self.seq_len), dtype=np.int32)
      for b in range(global_batch):
        off = (idx % max_wins) * self.seq_len
        seg = self.small[off : off + win].astype(np.int32)
        x[b] = seg[:-1]
        y[b] = seg[1:]
        u2[b] = self.u2[off : off + self.seq_len]
        u1[b] = self.u1[off : off + self.seq_len]
        u0[b] = self.u0[off : off + self.seq_len]
        idx += 1
      out.append((x, y, u2, u1, u0))
    return out


class LiveOverTokStreamSampler:
  """Streams weighted HF texts with per-doc token cap, OverTokenizer & window reservoir shuffle."""

  def __init__(
      self,
      data_mix: Sequence[dict[str, Any]],
      over_tok: OverTokenizer,
      vocab_size: int,
      seq_len: int,
      seed: int,
      *,
      hf_token: str | None = None,
      num_workers: int = 8,
      stage2_start_step: int | None = None,
      max_doc_tokens: int = 16_384,
      shuffle_buffer_windows: int = 512,
      stream_seed_offset: int = 0,
      split_role: str = "train",
      val_hash_mod: int = 32,
  ) -> None:
    import datasets as _hf_datasets

    self.data_mix = list(data_mix)
    self.over_tok = over_tok
    self.vocab_size = int(vocab_size)
    self.seq_len = int(seq_len)
    self.hf_token = hf_token
    self.num_workers = int(num_workers)
    self.stage2_start_step = stage2_start_step
    self.max_doc_tokens = int(max_doc_tokens)
    self.shuffle_buffer_windows = max(1, int(shuffle_buffer_windows))
    self.base_seed = int(seed)
    self._stream_seed_offset = int(stream_seed_offset)
    self.split_role = str(split_role)
    self.val_hash_mod = max(2, int(val_hash_mod))
    self.rng = np.random.default_rng(self.base_seed + self._stream_seed_offset)

    w1 = np.array([float(s["weight"]) for s in self.data_mix], dtype=np.float64)
    w2 = np.array([float(s.get("stage2_weight", s["weight"])) for s in self.data_mix], dtype=np.float64)
    self.p1 = w1 / w1.sum()
    self.p2 = w2 / w2.sum()

    self._load_dataset = _hf_datasets.load_dataset
    self._Features = getattr(_hf_datasets, "Features", None)
    self._Value = getattr(_hf_datasets, "Value", None)
    # Direct parquet avoids dataset-card CastErrors on finepdfs_edu / climbmix / finemath
    self._direct_parquet: list[bool] = [
        s["name"] in ("finepdfs_edu", "climbmix", "finemath") for s in self.data_mix
    ]
    self._reopen_counts: list[int] = [0] * len(self.data_mix)
    self._iters: list[Any] | None = None
    self._buf_s: list[int] = []
    self._buf_u0: list[int] = []
    self._buf_u1: list[int] = []
    self._buf_u2: list[int] = []
    self._win_pool: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    self._batches_emitted: int = 0

  def reset_for_step(self, start_step: int, n_seqs_per_step: int = 0) -> None:
    del n_seqs_per_step
    self._stream_seed_offset = int(start_step) * 1_000_003
    self.rng = np.random.default_rng(self.base_seed + self._stream_seed_offset)
    self._iters = None
    self._reopen_counts = [0] * len(self.data_mix)
    self._buf_s.clear()
    self._buf_u0.clear()
    self._buf_u1.clear()
    self._buf_u2.clear()
    self._win_pool.clear()
    self._batches_emitted = 0

  def _open_src(self, spec: dict[str, Any], src_idx: int, force_direct_parquet: bool = False):
    repo = spec["repo"]
    cfg_name = spec.get("config")
    split = spec.get("split", "train")
    tf = spec.get("text_field", "text")
    reopen_k = self._reopen_counts[src_idx]
    self._reopen_counts[src_idx] += 1
    src_seed = self.base_seed + self._stream_seed_offset + src_idx * 97 + reopen_k * 1009

    if force_direct_parquet:
      from huggingface_hub import HfApi

      api = HfApi(token=self.hf_token)
      files = [f for f in api.list_repo_files(repo_id=repo, repo_type="dataset") if f.endswith(".parquet")]
      if cfg_name:
        cfg_files = [f for f in files if cfg_name in f]
        if cfg_files:
          files = cfg_files
      rng_f = np.random.default_rng(src_seed)
      rng_f.shuffle(files)
      data_files = [f"hf://datasets/{repo}/{f}" for f in files[:64]]
      ds = self._load_dataset(
          "parquet", data_files=data_files, split="train", streaming=True, token=self.hf_token, columns=[tf]
      )
    else:
      try:
        ds = self._load_dataset(
            repo, cfg_name, split=split, streaming=True, token=self.hf_token, columns=[tf]
        )
      except (TypeError, ValueError):
        ds = self._load_dataset(repo, cfg_name, split=split, streaming=True, token=self.hf_token)
      if self._stream_seed_offset != 0 or reopen_k > 0:
        ds = ds.shuffle(seed=src_seed, buffer_size=1024)
    return iter(ds)

  def _ensure_iters(self) -> None:
    if self._iters is None:
      iters = []
      for i, s in enumerate(self.data_mix):
        t0 = time.perf_counter()
        print(f"[data:{self.split_role}] opening {s['name']} ({s['repo']})...", flush=True)
        it = self._open_src(s, i, force_direct_parquet=self._direct_parquet[i])
        print(f"[data:{self.split_role}] opened {s['name']} in {time.perf_counter() - t0:.1f}s", flush=True)
        iters.append(it)
      self._iters = iters

  def _next_texts(self, n_docs: int, step: int) -> list[str]:
    self._ensure_iters()
    assert self._iters is not None
    probs = self.p2 if (self.stage2_start_step is not None and step >= self.stage2_start_step) else self.p1
    out: list[str] = []
    char_cap = self.max_doc_tokens * 6
    while len(out) < n_docs:
      si = int(self.rng.choice(len(self._iters), p=probs))
      try:
        row = next(self._iters[si])
      except StopIteration:
        self._iters[si] = self._open_src(
            self.data_mix[si], si, force_direct_parquet=self._direct_parquet[si]
        )
        row = next(self._iters[si])
      except Exception as exc:
        if "CastError" in type(exc).__name__ and not self._direct_parquet[si]:
          print(f"[data] CastError on {self.data_mix[si]['repo']}; falling back to direct parquet.", flush=True)
          self._direct_parquet[si] = True
          self._iters[si] = self._open_src(self.data_mix[si], si, force_direct_parquet=True)
          row = next(self._iters[si])
        else:
          raise
      txt = row.get(self.data_mix[si].get("text_field", "text"), "")
      if not isinstance(txt, str) or not txt:
        continue
      is_v = doc_is_val(txt, self.val_hash_mod)
      if self.split_role == "train" and is_v:
        continue
      if self.split_role == "val" and not is_v:
        continue
      if len(txt) > char_cap:
        off = int(self.rng.integers(0, len(txt) - char_cap + 1))
        txt = txt[off : off + char_cap]
      out.append(txt)
    return out

  def _refill_windows(self, target_windows: int, step: int, log_progress: bool = False) -> None:
    win_len = self.seq_len + 1
    t0 = time.perf_counter()
    last_log = t0
    s2d = getattr(self.over_tok, "small_to_donor", None)
    eos_s = int(self.over_tok.small_eos_id) if self.over_tok.small_eos_id is not None else None
    while len(self._win_pool) < target_windows:
      while len(self._buf_s) < win_len:
        docs = self._next_texts(64, step)
        encs = self.over_tok.encode_batch(docs, num_workers=self.num_workers, add_eos=True)
        for e in encs:
          s_l = e.small_ids.tolist()
          u0_l = e.donor_u0.tolist()
          u1_l = e.donor_u1.tolist()
          u2_l = e.donor_u2.tolist()
          if len(s_l) > self.max_doc_tokens:
            off = int(self.rng.integers(0, len(s_l) - self.max_doc_tokens + 1))
            s_l = s_l[off : off + self.max_doc_tokens]
            u0_l = u0_l[off : off + self.max_doc_tokens]
            u1_l = u1_l[off : off + self.max_doc_tokens]
            u2_l = u2_l[off : off + self.max_doc_tokens]
            if eos_s is not None and s_l[-1] != eos_s:
              s_l[-1] = eos_s
              if s2d is not None and 0 <= eos_s < len(s2d):
                u0_l[-1] = int(s2d[eos_s])
          self._buf_s.extend(s_l)
          self._buf_u0.extend(u0_l)
          self._buf_u1.extend(u1_l)
          self._buf_u2.extend(u2_l)
      n_ready = len(self._buf_s) // win_len
      take = n_ready * win_len
      s_blk = np.asarray(self._buf_s[:take], dtype=np.int32).reshape(n_ready, win_len)
      u0_blk = np.asarray(self._buf_u0[:take], dtype=np.int32).reshape(n_ready, win_len)
      u1_blk = np.asarray(self._buf_u1[:take], dtype=np.int32).reshape(n_ready, win_len)
      u2_blk = np.asarray(self._buf_u2[:take], dtype=np.int32).reshape(n_ready, win_len)
      del self._buf_s[:take], self._buf_u0[:take], self._buf_u1[:take], self._buf_u2[:take]
      for i in range(n_ready):
        self._win_pool.append((s_blk[i], u2_blk[i], u1_blk[i], u0_blk[i]))
      if log_progress:
        now = time.perf_counter()
        if (now - last_log) >= 10.0 or len(self._win_pool) >= target_windows:
          print(
              f"[data:{self.split_role}] batch-1 warmup: {len(self._win_pool)}/{target_windows} windows "
              f"({now - t0:.1f}s)",
              flush=True,
          )
          last_log = now

  def sample_windows(
      self, n_seqs: int, step: int = 0
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Emit Batch 1 immediately so TPU compiles while reservoir fills asynchronously.
    target = n_seqs if self._batches_emitted == 0 else max(self.shuffle_buffer_windows, n_seqs)
    self._refill_windows(target, step, log_progress=(self._batches_emitted == 0))
    self._batches_emitted += 1
    s_out, u2_out, u1_out, u0_out = [], [], [], []
    for _ in range(n_seqs):
      idx = int(self.rng.integers(0, len(self._win_pool)))
      self._win_pool[idx], self._win_pool[-1] = self._win_pool[-1], self._win_pool[idx]
      sw, u2w, u1w, u0w = self._win_pool.pop()
      s_out.append(sw)
      u2_out.append(u2w)
      u1_out.append(u1w)
      u0_out.append(u0w)
    s_arr = np.stack(s_out, axis=0)
    u2_arr = np.stack(u2_out, axis=0)
    u1_arr = np.stack(u1_out, axis=0)
    u0_arr = np.stack(u0_out, axis=0)
    return s_arr[:, :-1], s_arr[:, 1:], u2_arr[:, :-1], u1_arr[:, :-1], u0_arr[:, :-1]


class LoomDonorPrefetchLoader:
  """Background CPU producer overlapping tokenization AND optional donor/engram gather with TPU steps."""

  def __init__(
      self,
      sampler: Any,
      donor: DonorArtifactBundle,
      grad_accum: int,
      global_batch: int,
      want_donor_embed: bool,
      want_engram: bool,
      use_donor_inputs: bool,
      start_step: int,
      total_steps: int,
      prefetch_batches: int = 2,
      async_gather: str | bool = "auto",
  ) -> None:
    self.sampler = sampler
    self.donor = donor
    self.grad_accum = int(grad_accum)
    self.global_batch = int(global_batch)
    self.want_donor_embed = bool(want_donor_embed)
    self.want_engram = bool(want_engram)
    self.use_donor_inputs = bool(use_donor_inputs)
    self.start_step = int(start_step)
    self.total_steps = int(total_steps)
    self.prefetch_batches = max(0, int(prefetch_batches))

    if async_gather is True or str(async_gather).lower() == "true":
      self.async_gather = True
    elif async_gather is False or str(async_gather).lower() == "false":
      self.async_gather = False
    else:
      avail = available_host_ram_gib()
      # Materializing 2 queued batches of 262k tok x 4096 fp16 takes ~4 GiB RAM -> safe if >= 48 GiB
      self.async_gather = bool(self.use_donor_inputs and avail is not None and avail >= 48.0)

    self._q: queue.Queue[Any] = queue.Queue(maxsize=max(1, self.prefetch_batches))
    self._stop = threading.Event()
    self._done = threading.Event()
    self._error: BaseException | None = None
    self._thread: threading.Thread | None = None
    self._sentinel = object()
    self._logged_first = False

  def _sample_ids(self, step_i: int):
    n_seqs = self.grad_accum * self.global_batch
    if isinstance(self.sampler, LiveOverTokStreamSampler):
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs, step=step_i)
    else:
      x, y, u2, u1, u0 = self.sampler.sample_windows(n_seqs)
    seq_len = x.shape[1]
    x = x.reshape(self.grad_accum, self.global_batch, seq_len)
    y = y.reshape(self.grad_accum, self.global_batch, seq_len)
    if not self.use_donor_inputs:
      return (x, y)
    u2 = u2.reshape(self.grad_accum, self.global_batch, seq_len)
    u1 = u1.reshape(self.grad_accum, self.global_batch, seq_len)
    u0 = u0.reshape(self.grad_accum, self.global_batch, seq_len)
    return (x, y, u2, u1, u0)

  def _materialize(self, ids):
    if not self.use_donor_inputs:
      return ids
    x, y, u2, u1, u0 = ids
    log_first = not self._logged_first
    if log_first:
      self._logged_first = True
      t0 = time.perf_counter()
      print(
          f"[data] Batch 1 token IDs ready ({u0.size:,d} tokens) -> gathering donor+engram "
          f"(async_gather={self.async_gather})...",
          flush=True,
      )
    de, e23 = self.donor.gather_donor_tensors(
        u2, u1, u0, want_donor_embed=self.want_donor_embed, want_engram=self.want_engram
    )
    if log_first:
      print(f"[data] Batch 1 donor+engram gathered in {time.perf_counter() - t0:.2f}s", flush=True)
    return (x, y, de, e23)

  def _worker(self) -> None:
    try:
      for step_i in range(self.start_step + 1, self.total_steps + 1):
        if self._stop.is_set():
          break
        ids = self._sample_ids(step_i)
        payload = self._materialize(ids) if self.async_gather else ids
        while not self._stop.is_set():
          try:
            self._q.put(payload, timeout=0.2)
            break
          except queue.Full:
            continue
    except BaseException as exc:
      self._error = exc
      try:
        self._q.put(exc, timeout=0.5)
      except queue.Full:
        pass
    finally:
      self._done.set()
      try:
        self._q.put(self._sentinel, timeout=0.5)
      except queue.Full:
        pass

  def __enter__(self) -> "LoomDonorPrefetchLoader":
    if self.prefetch_batches > 0 and self.total_steps > self.start_step:
      self._thread = threading.Thread(target=self._worker, name="loom-v4-prefetch", daemon=True)
      self._thread.start()
    return self

  def next_batch(self, step_i: int):
    if self.prefetch_batches <= 0:
      return self._materialize(self._sample_ids(step_i))
    while True:
      try:
        item = self._q.get(timeout=0.5)
      except queue.Empty:
        if self._error is not None:
          raise self._error
        if self._done.is_set() or (self._thread is not None and not self._thread.is_alive()):
          raise RuntimeError("Prefetch worker exited unexpectedly with empty queue")
        continue
      if isinstance(item, BaseException):
        raise item
      if item is self._sentinel:
        if self._error is not None:
          raise self._error
        raise StopIteration("Prefetch queue exhausted early")
      return item if self.async_gather else self._materialize(item)

  def __exit__(self, exc_type, exc_val, exc_tb) -> None:
    self._stop.set()
    while True:
      try:
        self._q.get_nowait()
      except queue.Empty:
        break
    if self._thread is not None:
      self._thread.join(timeout=2.0)


def apply_svd_lm_head_warmstart(params: Any, donor: DonorArtifactBundle, model_cfg: Any) -> Any:
  """Copy SVD-projected Qwen4 `lm_head` warm-start into `params['coda']['lm_head']['kernel']`."""
  if model_cfg.tie_embeddings or donor.lm_head_init_path is None:
    return params
  import jax
  import jax.numpy as jnp

  lm_init = np.load(donor.lm_head_init_path).astype(np.float32)  # [V_out, d_model]
  coda = params.get("coda", {})
  if "lm_head" not in coda or "kernel" not in coda["lm_head"]:
    return params
  cur_k = coda["lm_head"]["kernel"]  # [d_model, V_out]
  expected = (model_cfg.vocab_size, model_cfg.d_model)
  if tuple(lm_init.shape) != expected:
    print(f"[warmstart] Skipping lm_head_init shape {lm_init.shape} != expected {expected}", flush=True)
    return params
  sharding = getattr(cur_k, "sharding", None)
  new_k = jnp.asarray(lm_init.T, dtype=cur_k.dtype)
  if sharding is not None:
    new_k = jax.device_put(new_k, sharding)
  new_params = dict(params)
  new_coda = dict(coda)
  new_lm = dict(coda["lm_head"])
  new_lm["kernel"] = new_k
  new_coda["lm_head"] = new_lm
  new_params["coda"] = new_coda
  print(f"[warmstart] Loaded SVD lm_head warm-start from {donor.lm_head_init_path.name} {lm_init.shape}", flush=True)
  return new_params
