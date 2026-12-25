"""Zero-JAX Disk-Backed (`mmap`) Donor Embedding & 4-bit NF4 External Engram Runtime for Loom-YAM v4.

Keeps frozen Qwen4 donor tables (~0.95 GiB FP16 `donor_embed` + ~10.1 GiB NF4_G32
External Engram) on disk via OS `mmap` by default (`preload_to_ram=False`: 0 GiB GPU VRAM
and tiny RAM RSS via demand paging) and provides both batch encoding (`encode`) and O(1)
streaming token lookup (`stream_push_and_gather`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from over_tokenizer import (
    ByteLevelBPE,
    OverTokenizer,
    OverTokenizerStreamState,
    compute_qwen4_ple_rows,
    gather_dequant_4bit_rows,
)


class DiskDonorRuntime:
  """Lightweight disk-backed (`mmap`) donor runtime (0 GiB GPU VRAM, minimal RAM RSS)."""

  def __init__(self, donor_dir: str | Path, preload_to_ram: bool = False) -> None:
    self.donor_dir = Path(donor_dir).expanduser().resolve()
    manifest_p = self.donor_dir / "qwen4_donor_manifest.json"
    if not manifest_p.is_file():
      raise FileNotFoundError(f"Missing {manifest_p}")
    self.manifest: dict[str, Any] = json.loads(manifest_p.read_text(encoding="utf-8"))

    donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(
        self.donor_dir / self.manifest["donor_tokenizer_file"]
    )
    self.over_tok = OverTokenizer.load_with_donor(
        self.donor_dir / self.manifest["subset_tokenizer_file"], donor_bpe
    )
    self.eos_token_id: int = int(self.over_tok.small_eos_id or 256)

    # Donor embedding (~0.95 GiB FP16)
    de_meta = self.manifest.get("donor_embed") or {}
    de_path = self.donor_dir / de_meta["file"]
    self.donor_embed_mm: np.ndarray = np.load(de_path, mmap_mode=None if preload_to_ram else "r")
    self.donor_embed_dim: int = int(self.donor_embed_mm.shape[1])

    # 4-bit NF4_G32 External Engram (~10.1 GiB packed + scales)
    eg_meta = self.manifest.get("engram_4bit") or self.manifest.get("engram_int4") or {}
    n_rows = int(eg_meta["num_rows"])
    h_dim = int(eg_meta["head_dim"])
    pk_path = self.donor_dir / eg_meta["packed_file"]
    sc_path = self.donor_dir / eg_meta["scales_file"]
    if preload_to_ram:
      self.engram_packed_mm = np.fromfile(pk_path, dtype=np.uint8).reshape(n_rows, h_dim // 2)
      self.engram_scales_mm = np.load(sc_path, mmap_mode=None)
    else:
      self.engram_packed_mm = np.memmap(pk_path, dtype=np.uint8, mode="r", shape=(n_rows, h_dim // 2))
      self.engram_scales_mm = np.load(sc_path, mmap_mode="r")

    self.engram_quant_format: str = str(eg_meta.get("quant_format", "nf4_g32"))
    self.engram_group_size: int = int(eg_meta.get("group_size", 32))
    self.engram_multipliers = np.asarray(eg_meta["multipliers"], dtype=np.int64)
    self.engram_head_vocabs = np.asarray(eg_meta["head_vocabs"], dtype=np.int64)
    self.engram_head_offsets = np.asarray(eg_meta["head_offsets"], dtype=np.int64)
    self.engram_heads_per_ngram: int = int(eg_meta.get("heads_per_ngram", 8))
    self.engram_n_heads: int = int(eg_meta.get("n_heads", 16))
    self.engram_head_dim: int = h_dim

  @classmethod
  def from_pretrained(
      cls,
      repo_id: str = "YichengXia/qwen4-donor-8k",
      local_dir: str | Path | None = None,
      preload_to_ram: bool = False,
  ) -> "DiskDonorRuntime":
    p = Path(repo_id)
    if p.is_dir() and (p / "qwen4_donor_manifest.json").is_file():
      return cls(p, preload_to_ram=preload_to_ram)
    from huggingface_hub import snapshot_download

    dl_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir) if local_dir is not None else None,
    )
    return cls(dl_dir, preload_to_ram=preload_to_ram)

  def gather_tensors(
      self,
      u2: np.ndarray,
      u1: np.ndarray,
      u0: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Gather `(donor_embed [..., 2048], engram_23 [..., 2048])` in FP32 from Host RAM."""
    u0_i = np.asarray(u0, dtype=np.int64)
    u1_i = np.asarray(u1, dtype=np.int64)
    u2_i = np.asarray(u2, dtype=np.int64)
    orig_shape = u0_i.shape

    v_lim = self.donor_embed_mm.shape[0]
    u0_safe = np.clip(u0_i.reshape(-1), 0, v_lim - 1)
    de = np.asarray(self.donor_embed_mm[u0_safe], dtype=np.float32).reshape(*orig_shape, self.donor_embed_dim)

    rows = compute_qwen4_ple_rows(
        u2_i.reshape(-1),
        u1_i.reshape(-1),
        u0_i.reshape(-1),
        multipliers=self.engram_multipliers,
        head_vocabs=self.engram_head_vocabs,
        head_offsets=self.engram_head_offsets,
        heads_per_ngram=self.engram_heads_per_ngram,
    )
    # rows: [N, n_heads] -> flatten -> dequant -> [N, n_heads * head_dim]
    e23 = gather_dequant_4bit_rows(
        self.engram_packed_mm,
        self.engram_scales_mm,
        rows.reshape(-1),
        quant_format=self.engram_quant_format,
        group_size=self.engram_group_size,
        out_dtype=np.float32,
    ).reshape(*orig_shape, self.engram_n_heads * self.engram_head_dim)
    return de, e23

  def encode(self, text: str, add_eos: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode raw text -> `(small_ids [T], donor_embed [T, 2048], engram_23 [T, 2048])`."""
    seq = self.over_tok.encode(text, add_eos=add_eos)
    de, e23 = self.gather_tensors(seq.donor_u2, seq.donor_u1, seq.donor_u0)
    return seq.small_ids.astype(np.int64), de, e23

  def new_stream_state(self, prompt_small_ids: np.ndarray | list[int] | None = None) -> OverTokenizerStreamState:
    st = OverTokenizerStreamState(self.over_tok)
    if prompt_small_ids is not None:
      for tid in prompt_small_ids:
        st.push_small_id(int(tid))
    return st

  def stream_push_and_gather(
      self, state: OverTokenizerStreamState, small_id: int
  ) -> tuple[np.ndarray, np.ndarray]:
    """Push 1 generated `small_id` into streaming state -> `(donor_embed [1, 2048], engram_23 [1, 2048])`."""
    u2, u1, u0 = state.push_small_id(int(small_id))
    return self.gather_tensors(
        np.array([u2], dtype=np.int64),
        np.array([u1], dtype=np.int64),
        np.array([u0], dtype=np.int64),
    )

  def decode(self, ids: list[int] | np.ndarray, skip_special_tokens: bool = True) -> str:
    return self.over_tok.small_bpe.decode_ids([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


# Backward-compatible alias
HostDonorRuntime = DiskDonorRuntime
