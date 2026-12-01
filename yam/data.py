"""Unified HF Hub + Kaggle Hub streaming data mixer with WSD Stage-2 annealing and prefetching.

Supports mixing any combination of:
  - `"hf"`           : True HTTP streaming from HuggingFace Hub (`datasets.load_dataset(..., streaming=True)`)
  - `"kaggle_files"` : Lazy streaming over Parquet / JSONL / TXT / CSV files mounted via `kagglehub`
  - `"kaggle_bin"`   : Zero-copy `np.memmap` over pre-tokenized `.bin` shard(s) mounted via `kagglehub`
  - `"local_files"`  : Lazy streaming over local Parquet / JSONL / TXT / CSV files (e.g. `/kaggle/input/...`)
  - `"local_bin"`    : Zero-copy `np.memmap` over local `.bin` shard(s)
  - `"synthetic"`    : Deterministic random token stream (for fast throughput / HBM / smoke checks)

All sources expose the same `[seq_len + 1]` token-sequence interface so a single deterministic
weighted mixer can combine remote HF Parquet streams with local/Kaggle `.bin` files, switch
seamlessly to Stage-2 WSD cooldown weights during the final `decay_steps`, and overlap HTTP +
CPU tokenization with TPU v5e-8 execution via a deterministic background prefetcher thread.
"""

from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path
import queue
import threading
from typing import Any, Callable

import numpy as np


# Verified ungated open pretraining mixture (direct text columns, ready for HF streaming):
# Stage-1 broad pretraining -> Stage-2 WSD cooldown annealing (final `decay_steps`).
DEFAULT_DATA_MIX: list[dict[str, Any]] = [
    {
        "name": "climbmix",
        "weight": 0.55,
        "stage2_weight": 0.15,
        "kind": "hf",
        "target": "karpathy/climbmix-400b-shuffle",
        "text_field": "text",
    },
    {
        "name": "dclm",
        "weight": 0.15,
        "stage2_weight": 0.05,
        "kind": "hf",
        "target": "HuggingFaceFW/dclm_100BT-shuffled",
        "text_field": "text",
    },
    {
        "name": "code",
        "weight": 0.10,
        "stage2_weight": 0.20,
        "kind": "hf",
        "target": "codeparrot/codeparrot-clean",
        "text_field": "content",
    },
    {
        "name": "finemath",
        "weight": 0.10,
        "stage2_weight": 0.35,
        "kind": "hf",
        "target": "HuggingFaceTB/finemath",
        "config": "finemath-3plus",
        "text_field": "text",
    },
    {
        "name": "cosmopedia",
        "weight": 0.10,
        "stage2_weight": 0.25,
        "kind": "hf",
        "target": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "text_field": "text",
    },
]


def _resolve_kaggle_or_local_root(target: str, file_path: str | None = None) -> Path:
  """Resolve a local path directly or mount/download a Kaggle Hub dataset via `kagglehub`."""
  local = Path(target)
  if local.exists():
    return local / file_path if (file_path and local.is_dir()) else local

  import kagglehub

  if file_path is not None:
    resolved = kagglehub.dataset_download(target, path=file_path)
  else:
    resolved = kagglehub.dataset_download(target)
  return Path(resolved)


def _expand_files(root: Path, pattern: str) -> list[str]:
  """Expand a file, directory + glob pattern, or direct glob pattern into sorted file paths."""
  if root.is_file():
    return [str(root)]
  if root.is_dir():
    matches = sorted(glob.glob(str(root / pattern), recursive=True))
    files = [m for m in matches if Path(m).is_file()]
    if files:
      return files
    raise FileNotFoundError(f"No files matched pattern {pattern!r} under {root}")
  # Fallback: `root` itself may contain glob wildcards
  matches = sorted(glob.glob(str(root), recursive=True))
  files = [m for m in matches if Path(m).is_file()]
  if files:
    return files
  raise FileNotFoundError(f"No files found for path/pattern {root}")


def _infer_file_fmt(path_str: str) -> str:
  p = Path(path_str)
  suffixes = [s.lower() for s in p.suffixes]
  if suffixes and suffixes[-1] == ".gz":
    suffixes = suffixes[:-1]
  ext = suffixes[-1] if suffixes else ""
  if ext in (".parquet", ".pq"):
    return "parquet"
  if ext in (".jsonl", ".ndjson", ".json"):
    return "json"
  if ext == ".csv":
    return "csv"
  return "text"


def _open_text_maybe_gz(fp: str):
  if fp.lower().endswith(".gz"):
    return gzip.open(fp, "rt", encoding="utf-8", errors="ignore")
  return open(fp, "r", encoding="utf-8", errors="ignore")


def _iter_local_text_rows(files: list[str], file_fmt: str | None, text_field: str):
  """Lazily yield text strings from local/Kaggle Parquet, JSONL/JSON, TXT, or CSV files."""
  fmt = (file_fmt or _infer_file_fmt(files[0])).lower()

  if fmt == "parquet":
    try:
      import pyarrow.parquet as pq

      for fp in files:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=1024, columns=[text_field]):
          for val in batch.column(0).to_pylist():
            if isinstance(val, str) and val.strip():
              yield val
      return
    except ImportError:
      pass
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=files, split="train", streaming=True)
    for row in ds:
      val = row.get(text_field)
      if isinstance(val, str) and val.strip():
        yield val
    return

  if fmt in ("json", "jsonl"):
    for fp in files:
      with _open_text_maybe_gz(fp) as f:
        first_nonspace = ""
        for line in f:
          stripped = line.strip()
          if not stripped:
            continue
          if not first_nonspace:
            first_nonspace = stripped[0]
          if first_nonspace == "[":
            # Full JSON array file: rewind and parse once
            f.seek(0)
            arr = json.load(f)
            if isinstance(arr, list):
              for row in arr:
                val = row.get(text_field) if isinstance(row, dict) else row
                if isinstance(val, str) and val.strip():
                  yield val
            break
          row = json.loads(stripped)
          val = row.get(text_field) if isinstance(row, dict) else row
          if isinstance(val, str) and val.strip():
            yield val
    return

  if fmt == "text":
    for fp in files:
      with _open_text_maybe_gz(fp) as f:
        text = f.read()
      if text.strip():
        yield text
    return

  from datasets import load_dataset

  ds = load_dataset(fmt, data_files=files, split="train", streaming=True)
  for row in ds:
    val = row.get(text_field)
    if isinstance(val, str) and val.strip():
      yield val


class SyntheticTokenSource:
  """Deterministic random token source for zero-network benchmarking and tests."""

  def __init__(self, vocab_size: int, seq_len: int, seed: int = 42, name: str = "synthetic"):
    self.name = name
    self.vocab_size = vocab_size
    self.seq_len = seq_len
    self.rng = np.random.default_rng(seed)
    self.seqs_emitted = 0

  def next_seq(self) -> np.ndarray:
    self.seqs_emitted += 1
    return self.rng.integers(0, self.vocab_size, size=(self.seq_len + 1,), dtype=np.int32)

  def skip_seqs(self, n: int) -> None:
    for _ in range(n):
      self.next_seq()

  def close(self) -> None:
    pass


class BinMemmapSource:
  """Zero-copy memmap sampler over one or more `.bin` token shards (local or Kaggle Hub)."""

  def __init__(
      self,
      target: str,
      seq_len: int,
      *,
      use_kaggle: bool = False,
      rel_path: str | None = None,
      file_path: str | None = None,
      token_dtype: str = "uint16",
      seed: int = 42,
      name: str = "bin",
  ):
    self.name = name
    self.seq_len = seq_len
    self.rng = np.random.default_rng(seed)
    self.seqs_emitted = 0

    root = _resolve_kaggle_or_local_root(target, file_path=file_path) if use_kaggle else Path(target)
    if rel_path is not None:
      files = _expand_files(root, rel_path)
    elif root.is_file():
      files = [str(root)]
    else:
      files = _expand_files(root, "**/*.bin")

    dt = np.uint16 if token_dtype == "uint16" else np.uint32
    self.shards = [np.memmap(fp, dtype=dt, mode="r") for fp in files]
    self.valid_lengths = np.asarray(
        [max(len(s) - seq_len, 0) for s in self.shards], dtype=np.float64
    )
    if float(np.sum(self.valid_lengths)) <= 0.0:
      raise ValueError(f"Binary shard(s) {files} are too small for seq_len={seq_len}")
    self.shard_probs = self.valid_lengths / np.sum(self.valid_lengths)
    self.total_tokens = int(sum(len(s) for s in self.shards))

  def next_seq(self) -> np.ndarray:
    idx = 0 if len(self.shards) == 1 else int(self.rng.choice(len(self.shards), p=self.shard_probs))
    shard = self.shards[idx]
    max_start = len(shard) - self.seq_len
    start = int(self.rng.integers(0, max_start))
    self.seqs_emitted += 1
    return shard[start : start + self.seq_len + 1].astype(np.int32)

  def skip_seqs(self, n: int) -> None:
    for _ in range(n):
      self.next_seq()

  def close(self) -> None:
    self.shards.clear()


class TextStreamSource:
  """Lazy streaming text -> packed `[seq_len + 1]` token source (HF Hub, Kaggle Hub, or local)."""

  def __init__(
      self,
      kind: str,
      target: str,
      seq_len: int,
      *,
      name: str = "text_stream",
      config: str | None = None,
      split: str = "train",
      text_field: str = "text",
      pattern: str = "**/*.parquet",
      file_fmt: str | None = None,
      file_path: str | None = None,
      shuffle_buffer: int = 0,
      tokenizer_name: str = "gpt2",
      custom_encode: Callable[[str], list[int]] | None = None,
      eot_token: int | None = None,
      seed: int = 42,
  ):
    self.name = name
    self.kind = kind
    self.target = target
    self.seq_len = seq_len
    self.config = config
    self.split = split
    self.text_field = text_field
    self.pattern = pattern
    self.file_fmt = file_fmt
    self.file_path = file_path
    self.shuffle_buffer = shuffle_buffer
    self.seed = seed
    self.seqs_emitted = 0
    self._epoch = 0
    self._tok_buf: list[int] = []

    if custom_encode is not None:
      self._encode = custom_encode
      self._eot = 0 if eot_token is None else eot_token
    else:
      import tiktoken

      enc = tiktoken.get_encoding(tokenizer_name)
      self._encode = enc.encode_ordinary
      self._eot = enc.eot_token if eot_token is None else eot_token

    if kind == "hf":
      self._files: list[str] = []
    elif kind == "kaggle_files":
      root = _resolve_kaggle_or_local_root(target, file_path=file_path)
      self._files = _expand_files(root, pattern)
    elif kind == "local_files":
      self._files = _expand_files(Path(target), pattern)
    else:
      raise ValueError(f"Unsupported TextStreamSource kind: {kind!r}")

    self._row_iter = self._make_row_iter()

  def _make_row_iter(self):
    if self.kind == "hf":
      from datasets import load_dataset

      ds = load_dataset(self.target, self.config, split=self.split, streaming=True)
      if self.shuffle_buffer > 0:
        ds = ds.shuffle(seed=self.seed + self._epoch, buffer_size=self.shuffle_buffer)
      for row in ds:
        val = row.get(self.text_field)
        if isinstance(val, str) and val.strip():
          yield val
    else:
      yield from _iter_local_text_rows(self._files, self.file_fmt, self.text_field)

  def _next_text(self) -> str:
    if self._row_iter is None:
      self._row_iter = self._make_row_iter()
    try:
      return next(self._row_iter)
    except StopIteration:
      self._epoch += 1
      self._row_iter = self._make_row_iter()
      try:
        return next(self._row_iter)
      except StopIteration as exc:
        raise RuntimeError(
            f"Data source {self.name!r} ({self.kind}:{self.target}) yielded zero non-empty documents "
            f"for text_field={self.text_field!r}."
        ) from exc

  def next_seq(self) -> np.ndarray:
    need = self.seq_len + 1
    while len(self._tok_buf) < need:
      text = self._next_text()
      ids = self._encode(text)
      if ids:
        self._tok_buf.extend(ids)
        self._tok_buf.append(self._eot)
    seq = np.asarray(self._tok_buf[:need], dtype=np.int32)
    del self._tok_buf[: self.seq_len]
    self.seqs_emitted += 1
    return seq

  def skip_seqs(self, n: int) -> None:
    for _ in range(n):
      self.next_seq()

  def close(self) -> None:
    if self._row_iter is not None:
      close_gen = getattr(self._row_iter, "close", None)
      if callable(close_gen):
        close_gen()
      self._row_iter = None
    self._tok_buf.clear()


def _normalize_weights(weights: list[float]) -> np.ndarray:
  arr = np.asarray(weights, dtype=np.float64)
  if np.any(arr < 0.0) or float(np.sum(arr)) <= 0.0:
    raise ValueError(f"Mixture weights must be non-negative with positive sum, got {weights}")
  return arr / np.sum(arr)


def compute_stage2_start_step(total_steps: int, warmup_steps: int, decay_steps: int) -> int | None:
  """Return the 1-indexed training step where WSD Stage-2 cooldown begins (matching `make_wsd_schedule`)."""
  if decay_steps <= 0 or total_steps <= 0:
    return None
  warmup = min(warmup_steps, max(total_steps - 1, 1))
  decay = min(decay_steps, max(total_steps - warmup, 0))
  if decay <= 0:
    return None
  return total_steps - decay + 1


class MixedDataPipeline:
  """Deterministic weighted mixer across HF Hub, Kaggle Hub, local files, `.bin`, and synthetic.

  Supports two-stage WSD cooldown annealing: once `step >= stage2_start_step`, sampling
  automatically switches from `weight` to `stage2_weight` (zero restarts, zero recompilation).
  """

  def __init__(
      self,
      source_specs: list[dict[str, Any]],
      seq_len: int,
      vocab_size: int = 50_304,
      *,
      seed: int = 42,
      stage2_start_step: int | None = None,
      skip_seqs_per_source: list[int] | None = None,
      tokenizer_name: str = "gpt2",
      custom_encode: Callable[[str], list[int]] | None = None,
      eot_token: int | None = None,
  ):
    if not source_specs:
      raise ValueError("source_specs must be non-empty")

    self.seq_len = seq_len
    self.vocab_size = vocab_size
    self.seed = seed
    self.stage2_start_step = stage2_start_step
    self.rng = np.random.default_rng(seed)
    self._announced_stage2 = False

    w1: list[float] = []
    w2: list[float] = []
    self.sources: list[Any] = []
    self.source_names: list[str] = []

    for idx, spec in enumerate(source_specs):
      kind = spec["kind"]
      name = spec.get("name", f"{kind}_{idx}")
      weight1 = float(spec.get("weight", 1.0))
      weight2 = float(spec.get("stage2_weight", weight1))
      src_seed = seed + 97 * (idx + 1)

      if kind == "synthetic":
        src = SyntheticTokenSource(vocab_size=vocab_size, seq_len=seq_len, seed=src_seed, name=name)
      elif kind in ("kaggle_bin", "local_bin"):
        src = BinMemmapSource(
            target=spec["target"],
            seq_len=seq_len,
            use_kaggle=(kind == "kaggle_bin"),
            rel_path=spec.get("rel_path"),
            file_path=spec.get("file_path"),
            token_dtype=spec.get("token_dtype", "uint16"),
            seed=src_seed,
            name=name,
        )
      elif kind in ("hf", "kaggle_files", "local_files"):
        src = TextStreamSource(
            kind=kind,
            target=spec["target"],
            seq_len=seq_len,
            name=name,
            config=spec.get("config"),
            split=spec.get("split", "train"),
            text_field=spec.get("text_field", "text"),
            pattern=spec.get("pattern", "**/*.parquet"),
            file_fmt=spec.get("file_fmt"),
            file_path=spec.get("file_path"),
            shuffle_buffer=int(spec.get("shuffle_buffer", 0)),
            tokenizer_name=spec.get("tokenizer_name", tokenizer_name),
            custom_encode=custom_encode,
            eot_token=eot_token,
            seed=src_seed,
        )
      else:
        raise ValueError(
            f"Unknown source kind {kind!r}; expected one of "
            "('hf', 'kaggle_files', 'kaggle_bin', 'local_files', 'local_bin', 'synthetic')"
        )

      if skip_seqs_per_source is not None and idx < len(skip_seqs_per_source):
        src.skip_seqs(int(skip_seqs_per_source[idx]))

      self.sources.append(src)
      self.source_names.append(name)
      w1.append(weight1)
      w2.append(weight2)

    self.stage1_probs = _normalize_weights(w1)
    self.stage2_probs = _normalize_weights(w2)
    self.has_stage2_shift = (
        stage2_start_step is not None
        and float(np.max(np.abs(self.stage1_probs - self.stage2_probs))) > 1e-6
    )

  @property
  def seqs_per_source(self) -> list[int]:
    return [int(src.seqs_emitted) for src in self.sources]

  def active_probs(self, step: int | None = None) -> np.ndarray:
    if (
        self.has_stage2_shift
        and step is not None
        and self.stage2_start_step is not None
        and step >= self.stage2_start_step
    ):
      return self.stage2_probs
    return self.stage1_probs

  def describe(self) -> str:
    parts = [
        f"{name}:{p1*100:.1f}%"
        + (f"->{p2*100:.1f}%" if self.has_stage2_shift else "")
        for name, p1, p2 in zip(self.source_names, self.stage1_probs, self.stage2_probs)
    ]
    stage_note = (
        f" (WSD Stage-2 shift @ step {self.stage2_start_step})" if self.has_stage2_shift else ""
    )
    return ", ".join(parts) + stage_note

  def sample_batch(
      self,
      grad_accum: int,
      global_batch: int,
      step: int | None = None,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Sample one deterministic `(x, y)` batch of shape `[grad_accum, global_batch, seq_len]`."""
    probs = self.active_probs(step)
    if (
        self.has_stage2_shift
        and not self._announced_stage2
        and step is not None
        and self.stage2_start_step is not None
        and step >= self.stage2_start_step
    ):
      self._announced_stage2 = True
      summary = ", ".join(f"{n}:{p*100:.1f}%" for n, p in zip(self.source_names, probs))
      print(f"  [data] Switched to WSD Stage-2 annealing mix @ step {step}: {summary}", flush=True)

    total = grad_accum * global_batch
    if len(self.sources) == 1:
      seqs = [self.sources[0].next_seq() for _ in range(total)]
    else:
      chosen = self.rng.choice(len(self.sources), size=total, p=probs)
      seqs = [self.sources[int(i)].next_seq() for i in chosen]

    arr = np.stack(seqs, axis=0)  # [total, seq_len + 1]
    x = arr[:, :-1].reshape(grad_accum, global_batch, self.seq_len)
    y = arr[:, 1:].reshape(grad_accum, global_batch, self.seq_len)
    return x, y

  def close(self) -> None:
    """Release open streaming iterators / memmaps cleanly before interpreter shutdown."""
    for src in self.sources:
      close_fn = getattr(src, "close", None)
      if callable(close_fn):
        close_fn()

  @classmethod
  def from_config(
      cls,
      mode: str,
      vocab_size: int,
      seq_len: int,
      *,
      data_mix: list[dict[str, Any]] | None = None,
      bin_path: str | None = None,
      token_dtype: str = "uint16",
      hf_name: str = "karpathy/climbmix-400b-shuffle",
      hf_config: str | None = None,
      hf_split: str = "train",
      hf_text_field: str = "text",
      seed: int = 42,
      stage2_start_step: int | None = None,
      skip_seqs_per_source: list[int] | None = None,
      custom_encode: Callable[[str], list[int]] | None = None,
      eot_token: int | None = None,
  ) -> "MixedDataPipeline":
    """Convenience constructor supporting `synthetic`, `bin`, `hf_stream`, and `mix` modes."""
    if mode == "synthetic":
      specs = [{"name": "synthetic", "weight": 1.0, "kind": "synthetic"}]
    elif mode == "bin":
      if not bin_path:
        raise ValueError("bin_path is required when DATA_MODE='bin'")
      specs = [
          {
              "name": "local_bin",
              "weight": 1.0,
              "kind": "local_bin",
              "target": bin_path,
              "token_dtype": token_dtype,
          }
      ]
    elif mode == "hf_stream":
      specs = [
          {
              "name": hf_name.split("/")[-1],
              "weight": 1.0,
              "kind": "hf",
              "target": hf_name,
              "config": hf_config,
              "split": hf_split,
              "text_field": hf_text_field,
          }
      ]
    elif mode == "mix":
      specs = data_mix if data_mix is not None else DEFAULT_DATA_MIX
    else:
      raise ValueError(
          f"Unknown DATA_MODE {mode!r}; choose from 'mix', 'hf_stream', 'bin', 'synthetic'"
      )

    return cls(
        specs,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=seed,
        stage2_start_step=stage2_start_step,
        skip_seqs_per_source=skip_seqs_per_source,
        custom_encode=custom_encode,
        eot_token=eot_token,
    )


class PrefetchDataLoader:
  """Deterministic 1-thread background prefetcher overlapping I/O & tokenization with TPU compute.

  Because a single producer thread calls `pipeline.sample_batch(..., step=step_i)` sequentially,
  the emitted batch sequence is bit-for-bit identical to synchronous execution while keeping
  TPU v5e-8 chips fed without HTTP/CPU stalls.
  """

  def __init__(
      self,
      pipeline: MixedDataPipeline,
      grad_accum: int,
      global_batch: int,
      *,
      start_step: int = 0,
      total_steps: int | None = None,
      prefetch_batches: int = 4,
  ):
    self.pipeline = pipeline
    self.grad_accum = grad_accum
    self.global_batch = global_batch
    self.start_step = start_step
    self.total_steps = total_steps
    self.prefetch_batches = int(prefetch_batches)
    self._cur_step = start_step
    self._queue: queue.Queue | None = None
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

    if self.prefetch_batches > 0:
      self._queue = queue.Queue(maxsize=self.prefetch_batches)
      self._thread = threading.Thread(target=self._worker, name="yam-prefetch", daemon=True)
      self._thread.start()

  def _worker(self) -> None:
    assert self._queue is not None
    step_i = self.start_step + 1
    try:
      while not self._stop.is_set():
        if self.total_steps is not None and step_i > self.total_steps:
          while not self._stop.is_set():
            try:
              self._queue.put(("eof", step_i, None), timeout=0.1)
              break
            except queue.Full:
              continue
          break
        batch = self.pipeline.sample_batch(self.grad_accum, self.global_batch, step=step_i)
        while not self._stop.is_set():
          try:
            self._queue.put(("ok", step_i, batch), timeout=0.1)
            break
          except queue.Full:
            continue
        step_i += 1
    except BaseException as exc:  # noqa: BLE001
      while not self._stop.is_set():
        try:
          self._queue.put(("err", step_i, exc), timeout=0.1)
          break
        except queue.Full:
          continue

  def next_batch(self, step: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if self._queue is None:
      self._cur_step = (self._cur_step + 1) if step is None else step
      if self.total_steps is not None and self._cur_step > self.total_steps:
        raise StopIteration(f"PrefetchDataLoader exhausted after total_steps={self.total_steps}")
      return self.pipeline.sample_batch(self.grad_accum, self.global_batch, step=self._cur_step)

    status, step_i, payload = self._queue.get()
    if status == "err":
      raise payload
    if status == "eof":
      raise StopIteration(f"PrefetchDataLoader exhausted after total_steps={self.total_steps}")
    if step is not None and step_i != step:
      raise RuntimeError(f"PrefetchDataLoader step desync: expected {step}, got {step_i}")
    return payload

  def close(self) -> None:
    self._stop.set()
    if self._queue is not None:
      try:
        while True:
          self._queue.get_nowait()
      except queue.Empty:
        pass
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None
    close_fn = getattr(self.pipeline, "close", None)
    if callable(close_fn):
      close_fn()

  def __enter__(self) -> "PrefetchDataLoader":
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()
