"""Tests for yam/over_tokenizer.py (two-pass word-chunk-aligned Over-Tokenizer + BPE pruner)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from yam.over_tokenizer import (
    ByteLevelBPE,
    OverTokenizer,
    bytes_to_bpe_str,
    compute_engram_hashes,
    prune_bpe_vocab,
)


def _make_synthetic_donor_bpe() -> ByteLevelBPE:
  """Build a small realistic Byte-Level BPE with English, code, and CJK merges."""
  vocab: dict[str, int] = {}
  # All 256 base bytes
  for b in range(256):
    sym = bytes_to_bpe_str(bytes([b]))
    vocab[sym] = b

  def _b(s: str) -> str:
    return bytes_to_bpe_str(s.encode("utf-8"))

  # Ordered merges building multi-level words:
  # "The", " Trans", "former", " Transformer", " works", " model", "你好"
  raw_merges = [
      ("T", "h"),
      ("Th", "e"),
      (" ", "T"),
      (" T", "r"),
      (" Tr", "a"),
      (" Tra", "n"),
      (" Tran", "s"),
      ("f", "o"),
      ("fo", "r"),
      ("for", "m"),
      ("form", "e"),
      ("forme", "r"),
      (" Trans", "former"),  # Full donor word (will be pruned out of small_bpe!)
      (" ", "w"),
      (" w", "o"),
      (" wo", "r"),
      (" wor", "k"),
      (" work", "s"),
      (" ", "m"),
      (" m", "o"),
      (" mo", "d"),
      (" mod", "e"),
      (" mode", "l"),
      ("d", "o"),
      ("do", "n"),
      ("'", "t"),
  ]
  merges: list[tuple[str, str]] = []
  next_id = 256
  for a_s, b_s in raw_merges:
    a, b = _b(a_s), _b(b_s)
    ab = a + b
    if ab not in vocab:
      vocab[ab] = next_id
      next_id += 1
    merges.append((a, b))

  # Add a non-ASCII (CJK) merge so we can test `ascii_only=True` pruning
  cjk_bytes = "你好".encode("utf-8")
  cur = bytes_to_bpe_str(cjk_bytes[:1])
  for i in range(1, len(cjk_bytes)):
    nxt = bytes_to_bpe_str(cjk_bytes[i : i + 1])
    ab = cur + nxt
    if ab not in vocab:
      vocab[ab] = next_id
      next_id += 1
    merges.append((cur, nxt))
    cur = ab

  eos_id = next_id
  pad_id = next_id + 1
  specials = {"<|endoftext|>": eos_id, "<|pad|>": pad_id}
  return ByteLevelBPE(
      vocab=vocab,
      merges=merges,
      special_tokens=specials,
      eos_token_id=eos_id,
      pad_token_id=pad_id,
  )


def _make_over_tokenizer(target_vocab_size: int = 281, ascii_only: bool = True) -> OverTokenizer:
  donor = _make_synthetic_donor_bpe()
  # Make "The", " Trans", "former", " works", " model" frequent, but NOT " Transformer"
  # so small_bpe splits " Transformer" -> [" Trans", "former"] while donor keeps it as 1 token!
  samples = [
      "The works model The works model The works model don't",
      " Trans former Trans former Trans former",
      "你好 你好 你好",
  ]
  small_bpe, small_to_donor = prune_bpe_vocab(
      donor,
      target_vocab_size=target_vocab_size,
      sample_texts=samples,
      ascii_only=ascii_only,
  )
  return OverTokenizer(small_bpe=small_bpe, donor_bpe=donor, small_to_donor=small_to_donor)


def test_word_chunk_alignment_and_midword_to_fullword_upgrade():
  """Verify mid-word splits get causal prefix donor tokens and finish on the EXACT merged donor word."""
  tok = _make_over_tokenizer(target_vocab_size=281, ascii_only=True)
  donor = tok.donor_bpe

  # Confirm setup: donor encodes " Transformer" as 1 token, small_bpe splits it into 2+ pieces!
  d_full_transformer = donor.encode_pretoken(" Transformer")
  assert len(d_full_transformer) == 1
  s_transformer = tok.small_bpe.encode_pretoken(" Transformer")
  assert len(s_transformer) >= 2

  text = "The Transformer works."
  seq = tok.encode(text)
  assert tok.decode_small(seq.small_ids) == text

  d_the = donor.encode_pretoken("The")[0]
  d_trans = donor.encode_pretoken(" Trans")[0]
  d_transformer = d_full_transformer[0]
  d_works = donor.encode_pretoken(" works")[0]
  d_dot = donor.encode_pretoken(".")[0]
  pad = tok.donor_pad_id

  # Find indices of each piece cleanly
  # Piece 0: "The"
  assert seq.donor_u0[0] == d_the
  assert seq.donor_u1[0] == pad
  assert seq.donor_u2[0] == pad

  # Piece 1: " Trans" (mid-word, strictly causal -> NO peeking at "former"!)
  assert seq.donor_u0[1] == d_trans
  assert seq.donor_u1[1] == d_the
  assert seq.donor_u2[1] == pad

  # End of " Transformer" word chunk: upgrades to FULL merged donor token (" Transformer")!
  end_tf = len(s_transformer)
  assert seq.donor_u0[end_tf] == d_transformer
  assert seq.donor_u1[end_tf] == d_the
  assert seq.donor_u2[end_tf] == pad

  # Next word chunk " works": exact donor trigram (The, Transformer, works)!
  assert seq.donor_u0[end_tf + 1] == d_works
  assert seq.donor_u1[end_tf + 1] == d_transformer
  assert seq.donor_u2[end_tf + 1] == d_the

  # Final punctuation ".": exact donor trigram (Transformer, works, .)
  assert seq.donor_u0[end_tf + 2] == d_dot
  assert seq.donor_u1[end_tf + 2] == d_works
  assert seq.donor_u2[end_tf + 2] == d_transformer


def test_lossless_roundtrip_and_ascii_pruning_fallback():
  """ascii_only=True drops CJK merges from V_out while keeping 100% lossless UTF-8 byte fallback."""
  tok = _make_over_tokenizer(target_vocab_size=281, ascii_only=True)
  # CJK token must not be merged in small_bpe (falls back to 6 raw UTF-8 bytes)
  assert len(tok.small_bpe.encode_pretoken("你好")) == 6
  assert len(tok.donor_bpe.encode_pretoken("你好")) == 1

  tricky = "The Transformer don't fail on 你好 🚀 — code:\ndef loom_v2(x_1): return __init__ + 1\n"
  seq = tok.encode(tricky)
  assert tok.decode_small(seq.small_ids) == tricky
  assert seq.small_ids.shape == seq.donor_u0.shape == seq.donor_u1.shape == seq.donor_u2.shape
  assert int(np.max(seq.small_ids)) < tok.small_bpe.vocab_size
  assert int(np.max(seq.donor_u0)) < tok.donor_bpe.vocab_size


def test_strict_causality_no_future_peeking():
  """Mutating text after a word chunk must not change any earlier small or donor token IDs."""
  tok = _make_over_tokenizer()
  seq_a = tok.encode("The Transformer works on model")
  seq_b = tok.encode("The Transformer fails completely!!!")
  # Prefix "The Transformer" has identical length and identical u0/u1/u2!
  n_pref = len(tok.encode("The Transformer").small_ids)
  assert np.array_equal(seq_a.small_ids[:n_pref], seq_b.small_ids[:n_pref])
  assert np.array_equal(seq_a.donor_u0[:n_pref], seq_b.donor_u0[:n_pref])
  assert np.array_equal(seq_a.donor_u1[:n_pref], seq_b.donor_u1[:n_pref])
  assert np.array_equal(seq_a.donor_u2[:n_pref], seq_b.donor_u2[:n_pref])


def test_streaming_decode_exact_equivalence():
  """Single-token OverTokenizerStreamState must match full-sequence encode() bit-for-bit."""
  tok = _make_over_tokenizer()
  samples = [
      "The Transformer works.",
      "The Transformer model don't stop on 你好!",
      "def f(x):\n  return x + 42\n",
  ]
  for text in samples:
    seq = tok.encode(text, add_eos=True)
    st = tok.stream_state()
    got_u2, got_u1, got_u0 = [], [], []
    for sid in seq.small_ids:
      u2, u1, u0 = st.push_small_id(int(sid))
      got_u2.append(u2)
      got_u1.append(u1)
      got_u0.append(u0)
    assert np.array_equal(np.array(got_u0, dtype=np.int32), seq.donor_u0), f"u0 mismatch on {text!r}"
    assert np.array_equal(np.array(got_u1, dtype=np.int32), seq.donor_u1), f"u1 mismatch on {text!r}"
    assert np.array_equal(np.array(got_u2, dtype=np.int32), seq.donor_u2), f"u2 mismatch on {text!r}"


def test_parallel_batch_and_hf_json_save_load(tmp_path: Path):
  """Verify HF tokenizer.json loading (string & list merges), save/load subset, and parallel batching."""
  donor = _make_synthetic_donor_bpe()
  hf_payload = {
      "version": "1.0",
      "added_tokens": [
          {"id": donor.eos_token_id, "content": "<|endoftext|>", "special": True},
          {"id": donor.pad_token_id, "content": "<|pad|>", "special": True},
      ],
      "pre_tokenizer": {
          "type": "Sequence",
          "pretokenizers": [
              {
                  "type": "Split",
                  "pattern": {"Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"},
              }
          ],
      },
      "model": {
          "type": "BPE",
          "vocab": {k: v for k, v in donor.vocab.items() if k not in donor.special_tokens},
          # Mix both HF v0.20+ list merges and legacy string merges
          "merges": [
              [a, b] if idx % 2 == 0 else f"{a} {b}"
              for idx, (a, b) in enumerate(donor.merges)
          ],
      },
  }
  hf_path = tmp_path / "tokenizer.json"
  hf_path.write_text(json.dumps(hf_payload), encoding="utf-8")

  tok = OverTokenizer.from_hf_donor(
      hf_path,
      target_vocab_size=281,
      sample_texts=["The works model don't", " Trans former"],
      ascii_only=True,
  )
  subset_path = tok.save_subset(tmp_path / "small_16k.json")
  reloaded = OverTokenizer.load_with_donor(subset_path, ByteLevelBPE.from_hf_tokenizer_json(hf_path))

  # Verify small_to_donor maps every small token back to the exact same symbol in donor_bpe
  for sid in range(reloaded.small_bpe.vocab_size):
    did = int(reloaded.small_to_donor[sid])
    assert reloaded.small_bpe.id_to_token[sid] == reloaded.donor_bpe.id_to_token[did]

  texts = [f"The Transformer works on model {i}." for i in range(20)]
  seq_single = [reloaded.encode(t) for t in texts]
  tok_fresh = OverTokenizer.load_with_donor(subset_path, ByteLevelBPE.from_hf_tokenizer_json(hf_path))
  seq_par = tok_fresh.encode_batch(texts, num_workers=4)

  assert len(tok_fresh._chunk_cache) > 0
  for a, b in zip(seq_single, seq_par):
    assert np.array_equal(a.small_ids, b.small_ids)
    assert np.array_equal(a.donor_u0, b.donor_u0)
    assert np.array_equal(a.donor_u1, b.donor_u1)
    assert np.array_equal(a.donor_u2, b.donor_u2)


def test_compute_engram_hashes_shapes_and_bounds():
  tok = _make_over_tokenizer()
  seq = tok.encode("The Transformer works on model.")
  h2, h3 = compute_engram_hashes(
      seq.donor_u2, seq.donor_u1, seq.donor_u0, n_heads_2=8, n_heads_3=8, table_size=10_000_000
  )
  t_len = len(seq.small_ids)
  assert h2.shape == (t_len, 8) and h2.dtype == np.int32
  assert h3.shape == (t_len, 8) and h3.dtype == np.int32
  assert int(h2.min()) >= 0 and int(h2.max()) < 10_000_000
  assert int(h3.min()) >= 0 and int(h3.max()) < 10_000_000
  # Different tokens should produce different hashes
  assert not np.array_equal(h2[0], h2[1])
  assert not np.array_equal(h3[1], h3[2])
  import pytest
  with pytest.raises(ValueError):
    compute_engram_hashes(seq.donor_u2, seq.donor_u1, seq.donor_u0, n_heads_2=9, n_heads_3=8)
  with pytest.raises(ValueError):
    compute_engram_hashes(seq.donor_u2, seq.donor_u1, seq.donor_u0, n_heads_2=8, n_heads_3=9)


def test_qwen4_ple_hash_and_int4_roundtrip():
  """Verify bit-exact Qwen4-35B-A3B PLE hash constants, row offsets, and INT4 pack/dequant."""
  from yam.over_tokenizer import (
      compute_qwen4_ple_rows,
      gather_dequant_int4_rows,
      pack_rows_int4,
      qwen4_build_head_vocabs_and_offsets,
      qwen4_build_multipliers,
  )

  # 1. Bit-exact splitmix64 odd multipliers for Qwen4-35B-A3B (vocab=248320, layer=0, seed=1234)
  mult = qwen4_build_multipliers(vocab_size=248_320, ngram_size=3, ple_layer_index=0, seed=1234)
  assert mult.tolist() == [23703573157769, 20109073645365, 8052911324071]

  # 2. Exact Qwen4 16-head prime vocab sizes, offsets, and 128/512-padded row counts
  hv, ho, padded_total = qwen4_build_head_vocabs_and_offsets(
      base=10_000_000, n_heads=16, divisible_by=128
  )
  assert hv.shape == (16,) and ho.shape == (16,)
  assert int(hv[0]) == 10_000_019
  assert int(ho[0]) == 0
  assert int(hv.sum()) == 160_003_086
  assert padded_total == 160_003_200
  _, _, padded_512 = qwen4_build_head_vocabs_and_offsets(
      base=10_000_000, n_heads=16, divisible_by=512
  )
  assert padded_512 == 160_003_584

  # 3. Row index bounds, bigram invariance to u2, trigram sensitivity to u2
  u0 = np.array([10, 42, 248_044], dtype=np.int32)
  u1 = np.array([248_044, 10, 42], dtype=np.int32)
  u2_a = np.array([248_044, 248_044, 10], dtype=np.int32)
  u2_b = np.array([248_044, 999, 10], dtype=np.int32)
  rows_a = compute_qwen4_ple_rows(u2_a, u1, u0, mult, hv, ho, heads_per_ngram=8)
  rows_b = compute_qwen4_ple_rows(u2_b, u1, u0, mult, hv, ho, heads_per_ngram=8)
  assert rows_a.shape == (3, 16) and rows_a.dtype == np.int64
  assert int(rows_a.min()) >= 0 and int(rows_a.max()) < padded_total
  # Position 1 changed u2 -> bigram heads (0..7) unchanged, trigram heads (8..15) changed
  assert np.array_equal(rows_a[1, :8], rows_b[1, :8])
  assert not np.array_equal(rows_a[1, 8:], rows_b[1, 8:])

  # 4. Symmetric per-row INT4 pack + gather/dequantize accuracy & zero-row safety
  rng = np.random.default_rng(7)
  table = rng.normal(0.0, 0.5, size=(64, 128)).astype(np.float32)
  table[0] = 0.0  # Zero-row edge case
  packed, scales = pack_rows_int4(table)
  assert packed.shape == (64, 64) and packed.dtype == np.uint8
  assert scales.shape == (64,) and scales.dtype == np.float16

  idx = np.array([[0, 3, 17], [63, 1, 5]], dtype=np.int64)
  recon = gather_dequant_int4_rows(packed, scales, idx, out_dtype=np.float32)
  assert recon.shape == (2, 3, 128)
  assert np.all(recon[0, 0] == 0.0)
  ref = table[idx]
  rel_rms = float(np.sqrt(np.mean(np.square(recon - ref))) / np.sqrt(np.mean(np.square(ref))))
  assert rel_rms < 0.15, f"INT4 relative RMS error too high: {rel_rms:.4f}"


def test_grouped_4bit_nf4_fp4_mxfp4_formats():
  """Verify grouped NF4/FP4-E2M1/MXFP4 packing, L1-cache LUT dequant, zero-row safety, and accuracy."""
  from yam.over_tokenizer import gather_dequant_4bit_rows, pack_rows_4bit

  rng = np.random.default_rng(123)
  table_heavy = (rng.standard_t(df=4, size=(256, 128)) * 0.2).astype(np.float32)
  table_heavy[0] = 0.0  # All-zero row edge case
  table_heavy[1, :32] = 0.0  # Single zero group edge case
  idx = np.arange(256, dtype=np.int64).reshape(16, 16)

  errors: dict[str, float] = {}
  for fmt in ("nf4_g32", "fp4_g32", "mxfp4_g32", "int4_row"):
    packed, scales = pack_rows_4bit(table_heavy, quant_format=fmt, group_size=32)
    assert packed.shape == (256, 64) and packed.dtype == np.uint8
    if fmt == "int4_row":
      assert scales.shape == (256,) and scales.dtype == np.float16
    else:
      assert scales.shape == (256, 4) and scales.dtype == np.uint8

    recon_f16 = gather_dequant_4bit_rows(
        packed, scales, idx, quant_format=fmt, group_size=32, out_dtype=np.float16
    )
    recon_f32 = gather_dequant_4bit_rows(
        packed, scales, idx, quant_format=fmt, group_size=32, out_dtype=np.float32
    )
    assert recon_f16.shape == (16, 16, 128) and recon_f16.dtype == np.float16
    assert recon_f32.shape == (16, 16, 128) and recon_f32.dtype == np.float32
    assert np.all(recon_f16[0, 0] == 0.0) and np.all(recon_f16[0, 1, :32] == 0.0)
    assert np.all(np.isfinite(recon_f16)) and np.all(np.isfinite(recon_f32))
    assert float(np.max(np.abs(recon_f16.astype(np.float32) - recon_f32))) < 5e-3

    ref = table_heavy[idx]
    errors[fmt] = float(np.sqrt(np.mean(np.square(recon_f32 - ref))) / np.sqrt(np.mean(np.square(ref))))

  # Grouped NF4 with 1-byte UE5M3 scale must clearly beat both MXFP4 (E8M0) and per-row INT4
  assert errors["nf4_g32"] < 0.11, f"NF4 g=32 RMSE too high: {errors}"
  assert errors["nf4_g32"] < errors["mxfp4_g32"], f"Expected NF4 < MXFP4, got {errors}"
  assert errors["nf4_g32"] < errors["int4_row"], f"Expected NF4 < INT4, got {errors}"


def test_over_tokenizer_huge_unbroken_string_is_linear_and_stream_exact():
  """Oversized unbroken strings (e.g. base64/hex/PDF blobs) must not hit O(L^3) blowup and must match stream_state."""
  import time
  from yam.over_tokenizer import ByteLevelBPE, OverTokenizer, _B2U_LUT

  vocab = {_B2U_LUT[b]: b for b in range(256)}
  merges = []
  for i in range(26):
    a, b = _B2U_LUT[97 + i], _B2U_LUT[97 + (i + 1) % 26]
    if (a + b) not in vocab:
      vocab[a + b] = len(vocab)
      merges.append((a, b))
  bpe = ByteLevelBPE(vocab=vocab, merges=merges)
  ot = OverTokenizer(bpe, bpe, np.arange(bpe.vocab_size, dtype=np.int32), max_pretoken_chars=64)

  # 10,000-char unbroken ASCII token (would hang for minutes under uncapped O(L^3) BPE!)
  blob = ("abcdefghijklmnopqrstuvwxyz" * 400)[:10_000]
  t0 = time.perf_counter()
  enc = ot.encode(blob)
  dt = time.perf_counter() - t0
  assert dt < 1.0, f"10k-char unbroken string took {dt:.2f}s (expected < 1.0s)"
  assert ot.decode_small(enc.small_ids) == blob

  # Exact causal streaming parity across a >64-char unbroken chunk boundary
  short_blob = "prefix " + ("abcdefghijklmnopqrstuvwxyz" * 8)[:180] + " suffix"
  enc2 = ot.encode(short_blob)
  st = ot.stream_state()
  got_u2, got_u1, got_u0 = [], [], []
  for sid in enc2.small_ids.tolist():
    u2, u1, u0 = st.push_small_id(sid)
    got_u2.append(u2); got_u1.append(u1); got_u0.append(u0)
  np.testing.assert_array_equal(np.asarray(got_u0), enc2.donor_u0)
  np.testing.assert_array_equal(np.asarray(got_u1), enc2.donor_u1)
  np.testing.assert_array_equal(np.asarray(got_u2), enc2.donor_u2)
