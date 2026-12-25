"""Step 0: Build & Upload the Qwen4 8K Donor + 4-bit External Engram Bundle to Hugging Face.

Streams `Qwen/Qwen4-35B-A3B-FP8` safetensors shards one at a time (deleting each shard
immediately after extraction so peak disk stays ~16 GiB) and produces:
  1. `donor_tokenizer.json` + lossless pruned `qwen4_subset_8k.json` (V_out = 8,192)
  2. `donor_embed_fp16.npy` (`float16[248320, 2048]`, ~0.95 GiB)
  3. `lm_head_init_8k.npy` (`float32[8192, 512]`, SVD-512 warm-start)
  4. `engram_int4.bin` + `engram_scales.npy` (NF4 g=32 + UE5M3, ~10.13 GiB)
  5. Fixed 2M-token held-out validation split (`val_small_ids.u16`, `val_donor_u0..u2.i32`)
     using the exact `doc_is_val` hash predicate (`crc32 % 32 == 0`) so train & val are disjoint.
  6. `qwen4_donor_manifest.json`

Uploads the complete bundle to `YichengXia/qwen4-donor-8k` (or `--hf-repo`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

for _cand in (Path(__file__).resolve().parent.parent, Path("/content/Yet_Another_Model")):
  if (_cand / "yam").is_dir() and str(_cand) not in sys.path:
    sys.path.insert(0, str(_cand))

from yam.donor_host import DEFAULT_DATA_MIX, doc_is_val
from yam.over_tokenizer import (
    ByteLevelBPE,
    OverTokenizer,
    QWEN_PRETOKEN_PATTERN_UNICODE,
    compute_qwen4_ple_rows,
    gather_dequant_4bit_rows,
    pack_rows_4bit,
    prune_bpe_vocab,
    qwen4_build_head_vocabs_and_offsets,
    qwen4_build_multipliers,
)

DEFAULT_DONOR_REPO = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_TARGET_HF_REPO = "YichengXia/qwen4-donor-8k"


def _resolve_hf_token(cli_token: str | None) -> str:
  if cli_token:
    return cli_token
  for env_k in ("HF_TOKEN_WRITE", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
    v = os.environ.get(env_k)
    if v and v.strip():
      return v.strip().strip("\"'")
  for p in (Path(".env"), Path("/content/.env"), Path("/content/Yet_Another_Model/.env")):
    if p.is_file():
      for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("HF_TOKEN_WRITE="):
          return line.split("=", 1)[1].strip().strip("\"'")
  raise RuntimeError("No Hugging Face write token found (set HF_TOKEN_WRITE or HF_TOKEN).")


def _download_donor_tokenizer_json(repo_id: str, out_json: Path, tmp_dir: Path, token: str | None) -> Path:
  from huggingface_hub import hf_hub_download

  last_err: Exception | None = None
  for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
    try:
      local_p = hf_hub_download(repo_id, rel, token=token, local_dir=str(tmp_dir))
      payload = json.loads(Path(local_p).read_text(encoding="utf-8"))
      model_obj = payload.get("model", {})
      if not model_obj.get("merges"):
        prefix = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
        try:
          mp = hf_hub_download(repo_id, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
          lines = [
              ln.strip()
              for ln in Path(mp).read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.startswith("#")
          ]
          model_obj["merges"] = lines
          payload["model"] = model_obj
        except Exception:
          pass
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"[prep8k] Downloaded donor tokenizer from {repo_id}/{rel}", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
  for prefix in ("", "tokenizer-compat/"):
    try:
      vp = hf_hub_download(repo_id, prefix + "vocab.json", token=token, local_dir=str(tmp_dir))
      mp = hf_hub_download(repo_id, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
      vocab = json.loads(Path(vp).read_text(encoding="utf-8"))
      merges = [
          ln.strip()
          for ln in Path(mp).read_text(encoding="utf-8").splitlines()
          if ln.strip() and not ln.startswith("#")
      ]
      added_tokens = []
      try:
        tcp = hf_hub_download(repo_id, prefix + "tokenizer_config.json", token=token, local_dir=str(tmp_dir))
        tcfg = json.loads(Path(tcp).read_text(encoding="utf-8"))
        for tid_str, info in (tcfg.get("added_tokens_decoder") or {}).items():
          added_tokens.append({
              "id": int(tid_str),
              "content": str(info["content"]),
              "special": bool(info.get("special", True)),
          })
      except Exception:
        pass
      payload = {
          "version": "1.0",
          "added_tokens": added_tokens,
          "pre_tokenizer": {
              "type": "Sequence",
              "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": QWEN_PRETOKEN_PATTERN_UNICODE}},
                  {"type": "ByteLevel", "add_prefix_space": False},
              ],
          },
          "model": {"type": "BPE", "vocab": vocab, "merges": merges},
      }
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"[prep8k] Assembled donor tokenizer from {repo_id}/{prefix}vocab.json+merges.txt", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
  raise RuntimeError(f"Could not download donor tokenizer from {repo_id}: {last_err}")


def _dequant_fp8_tensor(
    w_f32: np.ndarray,
    scale_inv: np.ndarray | None,
    block_size: tuple[int, int] | None = None,
) -> np.ndarray:
  if scale_inv is None:
    return w_f32
  sc = np.asarray(scale_inv, dtype=np.float32)
  if sc.ndim == 0 or sc.size == 1:
    return w_f32 * float(sc.reshape(-1)[0])
  if sc.ndim == 1 and sc.shape[0] == w_f32.shape[0]:
    return w_f32 * sc[:, None]
  if sc.ndim == 2 and w_f32.ndim == 2:
    if block_size is not None and len(block_size) == 2 and block_size[0] > 0 and block_size[1] > 0:
      r_rep, c_rep = int(block_size[0]), int(block_size[1])
    else:
      r_rep = max(1, (w_f32.shape[0] + sc.shape[0] - 1) // sc.shape[0])
      c_rep = max(1, (w_f32.shape[1] + sc.shape[1] - 1) // sc.shape[1])
    sc_full = np.repeat(np.repeat(sc, r_rep, axis=0), c_rep, axis=1)[: w_f32.shape[0], : w_f32.shape[1]]
    return w_f32 * sc_full
  return w_f32 * sc


def _load_tensor_f32(
    handle: Any,
    key: str,
    available_keys: set[str],
    use_torch: bool,
    global_fp8_scale: float | None = None,
    fp8_block_size: tuple[int, int] | None = None,
) -> np.ndarray:
  t = handle.get_tensor(key)
  is_fp8 = "float8" in str(getattr(t, "dtype", "")).lower()
  arr = t.float().cpu().numpy() if use_torch else np.asarray(t, dtype=np.float32)
  scaled = False
  for suffix in ("_scale_inv", ".weight_scale_inv", "_scale", ".weight_scale"):
    cand = (key + suffix) if suffix.startswith("_") else (key.rsplit(".", 1)[0] + suffix)
    if cand in available_keys and cand != key:
      sc_t = handle.get_tensor(cand)
      sc_arr = sc_t.float().cpu().numpy() if use_torch else np.asarray(sc_t, dtype=np.float32)
      arr = _dequant_fp8_tensor(arr, sc_arr, block_size=fp8_block_size)
      scaled = True
      break
  if not scaled and is_fp8 and global_fp8_scale is not None:
    arr = arr * float(global_fp8_scale)
  return arr


def _load_tensor_i64(handle: Any, key: str, use_torch: bool) -> np.ndarray:
  t = handle.get_tensor(key)
  return t.long().cpu().numpy().astype(np.int64) if use_torch else np.asarray(t, dtype=np.int64)


def _compute_svd_lm_head_init(lm_head_f32: np.ndarray, small_to_donor_idx: np.ndarray, out_dim: int) -> np.ndarray:
  w_sub = np.asarray(lm_head_f32[small_to_donor_idx], dtype=np.float32)
  d_donor = w_sub.shape[1]
  if out_dim <= d_donor:
    gram = (w_sub.T @ w_sub).astype(np.float64)
    _, eigvecs = np.linalg.eigh(gram)
    top_v = eigvecs[:, -out_dim:][:, ::-1].astype(np.float32)
    proj = w_sub @ top_v
  else:
    proj = np.zeros((w_sub.shape[0], out_dim), dtype=np.float32)
    proj[:, :d_donor] = w_sub
  rms = float(np.sqrt(np.mean(np.square(proj)) + 1e-12))
  if rms > 0.0:
    proj = proj * (0.02 / rms)
  return proj.astype(np.float32)


def _open_mix_streams(seed: int, token: str | None):
  from datasets import load_dataset
  from huggingface_hub import HfApi

  api = HfApi(token=token)
  iters = []
  for idx, src in enumerate(DEFAULT_DATA_MIX):
    repo = src["repo"]
    cfg = src.get("config")
    tf = src.get("text_field", "text")
    direct = src["name"] in ("finepdfs_edu", "climbmix", "finemath")
    if direct:
      files = [f for f in api.list_repo_files(repo_id=repo, repo_type="dataset") if f.endswith(".parquet")]
      if cfg:
        cf = [f for f in files if cfg in f]
        if cf:
          files = cf
      rng_f = np.random.default_rng(seed + idx * 97)
      rng_f.shuffle(files)
      ds = load_dataset(
          "parquet",
          data_files=[f"hf://datasets/{repo}/{f}" for f in files[:16]],
          split="train",
          streaming=True,
          token=token,
          columns=[tf],
      )
    else:
      try:
        ds = load_dataset(repo, cfg, split=src.get("split", "train"), streaming=True, token=token, columns=[tf])
      except (TypeError, ValueError):
        ds = load_dataset(repo, cfg, split=src.get("split", "train"), streaming=True, token=token)
    iters.append(iter(ds))
  return iters


def _sample_docs(n_docs: int, split_role: str, seed: int, token: str | None, max_chars: int = 98_304) -> list[str]:
  iters = _open_mix_streams(seed, token)
  w = np.array([float(s["weight"]) for s in DEFAULT_DATA_MIX], dtype=np.float64)
  probs = w / w.sum()
  rng = np.random.default_rng(seed)
  out: list[str] = []
  while len(out) < n_docs:
    si = int(rng.choice(len(iters), p=probs))
    src = DEFAULT_DATA_MIX[si]
    try:
      row = next(iters[si])
    except StopIteration:
      iters = _open_mix_streams(seed + len(out) + 17, token)
      row = next(iters[si])
    txt = row.get(src.get("text_field", "text"), "")
    if not isinstance(txt, str) or not txt:
      continue
    is_v = doc_is_val(txt, val_hash_mod=32)
    if split_role == "train" and is_v:
      continue
    if split_role == "val" and not is_v:
      continue
    if len(txt) > max_chars:
      off = int(rng.integers(0, len(txt) - max_chars + 1))
      txt = txt[off : off + max_chars]
    out.append(txt)
  return out


def _pack_fixed_val(
    out_dir: Path,
    over_tok: OverTokenizer,
    target_tokens: int,
    seed: int,
    token: str | None,
    workers: int,
    max_doc_tokens: int = 16_384,
) -> dict[str, Any]:
  f_small = out_dir / "val_small_ids.u16"
  f_u0 = out_dir / "val_donor_u0.i32"
  f_u1 = out_dir / "val_donor_u1.i32"
  f_u2 = out_dir / "val_donor_u2.i32"

  iters = _open_mix_streams(seed + 77_777, token)
  w = np.array([float(s["weight"]) for s in DEFAULT_DATA_MIX], dtype=np.float64)
  probs = w / w.sum()
  rng = np.random.default_rng(seed + 77_777)
  eos_s = int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0
  s2d = over_tok.small_to_donor

  written = 0
  n_docs = 0
  t0 = time.perf_counter()
  with (
      open(f_small, "wb") as fp_s,
      open(f_u0, "wb") as fp_0,
      open(f_u1, "wb") as fp_1,
      open(f_u2, "wb") as fp_2,
  ):
    while written < target_tokens:
      docs: list[str] = []
      while len(docs) < 32:
        si = int(rng.choice(len(iters), p=probs))
        src = DEFAULT_DATA_MIX[si]
        try:
          row = next(iters[si])
        except StopIteration:
          iters = _open_mix_streams(seed + 77_777 + written, token)
          row = next(iters[si])
        txt = row.get(src.get("text_field", "text"), "")
        if not isinstance(txt, str) or not txt:
          continue
        if not doc_is_val(txt, val_hash_mod=32):
          continue
        if len(txt) > max_doc_tokens * 6:
          off = int(rng.integers(0, len(txt) - max_doc_tokens * 6 + 1))
          txt = txt[off : off + max_doc_tokens * 6]
        docs.append(txt)
      encs = over_tok.encode_batch(docs, num_workers=workers, add_eos=True)
      s_p, u0_p, u1_p, u2_p = [], [], [], []
      for e in encs:
        sa, u0a, u1a, u2a = e.small_ids, e.donor_u0, e.donor_u1, e.donor_u2
        if sa.size > max_doc_tokens:
          off = int(rng.integers(0, sa.size - max_doc_tokens + 1))
          sa = sa[off : off + max_doc_tokens].copy()
          u0a = u0a[off : off + max_doc_tokens].copy()
          u1a = u1a[off : off + max_doc_tokens].copy()
          u2a = u2a[off : off + max_doc_tokens].copy()
          if sa[-1] != eos_s:
            sa[-1] = eos_s
            if 0 <= eos_s < len(s2d):
              u0a[-1] = int(s2d[eos_s])
        s_p.append(sa)
        u0_p.append(u0a)
        u1_p.append(u1a)
        u2_p.append(u2a)
        n_docs += 1
      s_cat = np.concatenate(s_p).astype(np.uint16, copy=False)
      u0_cat = np.concatenate(u0_p).astype(np.int32, copy=False)
      u1_cat = np.concatenate(u1_p).astype(np.int32, copy=False)
      u2_cat = np.concatenate(u2_p).astype(np.int32, copy=False)
      rem = target_tokens - written
      if s_cat.size > rem:
        s_cat, u0_cat, u1_cat, u2_cat = s_cat[:rem], u0_cat[:rem], u1_cat[:rem], u2_cat[:rem]
      fp_s.write(s_cat.tobytes())
      fp_0.write(u0_cat.tobytes())
      fp_1.write(u1_cat.tobytes())
      fp_2.write(u2_cat.tobytes())
      written += int(s_cat.size)
      print(
          f"  [val-8k] {written:,d}/{target_tokens:,d} tok ({written / max(time.perf_counter() - t0, 1e-6):,.0f} tok/s)",
          flush=True,
      )
  return {
      "n_tokens": int(written),
      "n_docs": int(n_docs),
      "small_ids": f_small.name,
      "donor_u0": f_u0.name,
      "donor_u1": f_u1.name,
      "donor_u2": f_u2.name,
      "small_dtype": "uint16",
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="Build & upload Qwen4 8K Donor + 4-bit Engram bundle to HF.")
  ap.add_argument("--donor-repo", default=DEFAULT_DONOR_REPO)
  ap.add_argument("--hf-repo", default=DEFAULT_TARGET_HF_REPO)
  ap.add_argument("--out-dir", default="/content/qwen4_donor_8k")
  ap.add_argument("--tmp-dir", default="/content/_tmp_qwen4_shards")
  ap.add_argument("--target-vocab", type=int, default=8192)
  ap.add_argument("--prune-sample-docs", type=int, default=2000)
  ap.add_argument("--svd-lm-head-dim", type=int, default=512)
  ap.add_argument("--engram-quant", default="nf4_g32", choices=("nf4_g32", "fp4_g32", "mxfp4_g32", "int4_row"))
  ap.add_argument("--engram-group-size", type=int, default=32)
  ap.add_argument("--ple-layer-hint", default="layers.0.ple")
  ap.add_argument("--val-tokens", type=int, default=2_000_000)
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--hf-token", default=None)
  ap.add_argument("--no-upload", action="store_true")
  args = ap.parse_args()

  token = _resolve_hf_token(args.hf_token)
  out_dir = Path(args.out_dir)
  tmp_dir = Path(args.tmp_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  tmp_dir.mkdir(parents=True, exist_ok=True)

  from huggingface_hub import HfApi, hf_hub_download

  api = HfApi(token=token)

  # 1. Download donor tokenizer + config + index
  donor_tok_path = out_dir / "donor_tokenizer.json"
  if not donor_tok_path.is_file():
    _download_donor_tokenizer_json(args.donor_repo, donor_tok_path, tmp_dir / "tok", token)
    shutil.rmtree(tmp_dir / "tok", ignore_errors=True)

  cfg_local = hf_hub_download(args.donor_repo, "config.json", token=token, local_dir=str(tmp_dir))
  donor_config = json.loads(Path(cfg_local).read_text(encoding="utf-8"))
  idx_local = hf_hub_download(args.donor_repo, "model.safetensors.index.json", token=token, local_dir=str(tmp_dir))
  weight_map: dict[str, str] = json.loads(Path(idx_local).read_text(encoding="utf-8"))["weight_map"]

  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tok_path)
  print(f"[prep8k] Loaded donor BPE: vocab={donor_bpe.vocab_size:,d}, eos={donor_bpe.eos_token_id}", flush=True)

  # 2. Frequency-guided pruning -> qwen4_subset_8k.json
  subset_fname = f"qwen4_subset_{args.target_vocab // 1024}k.json"
  subset_path = out_dir / subset_fname
  if subset_path.is_file():
    over_tok = OverTokenizer.load_with_donor(subset_path, donor_bpe)
    print(f"[prep8k] Reused existing {subset_path.name} (V_out={over_tok.small_bpe.vocab_size:,d})", flush=True)
  else:
    t0 = time.perf_counter()
    print(f"[prep8k] Sampling {args.prune_sample_docs} train docs for frequency-guided {args.target_vocab}-vocab pruning...", flush=True)
    sample_texts = _sample_docs(args.prune_sample_docs, "train", args.seed, token, max_chars=8192)
    small_bpe, small_to_donor = prune_bpe_vocab(
        donor_bpe=donor_bpe,
        target_vocab_size=args.target_vocab,
        sample_texts=sample_texts,
        ascii_only=False,
    )
    over_tok = OverTokenizer(small_bpe=small_bpe, donor_bpe=donor_bpe, small_to_donor=small_to_donor)
    over_tok.save_subset(subset_path)
    print(
        f"[prep8k] Built {subset_path.name}: V_out={over_tok.small_bpe.vocab_size:,d} "
        f"(small_eos={over_tok.small_eos_id}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

  probe = "def loom_v4(x): return x + 42  # English + code + café ✓"
  enc_p = over_tok.encode(probe)
  assert over_tok.decode_small(enc_p.small_ids.tolist()) == probe, "OverTokenizer 8K roundtrip failed!"
  print("[prep8k] OverTokenizer 8K lossless roundtrip verified.", flush=True)

  # 3. Extract donor_embed_fp16.npy, lm_head_init_8k.npy, and NF4/UE5M3 engram_int4.bin
  try:
    import torch  # noqa: F401
    from safetensors import safe_open
    st_fw, use_torch = "pt", True
  except ImportError:
    from safetensors import safe_open
    st_fw, use_torch = "numpy", False

  embed_key = next((k for k in weight_map if k.endswith("embed_tokens.weight")), None)
  lm_head_key = next((k for k in weight_map if k.endswith("lm_head.weight")), None)

  ple_shard_re = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
  ple_keys = [k for k in weight_map if args.ple_layer_hint in k and ple_shard_re.search(k)]
  if not ple_keys:
    ple_keys = [k for k in weight_map if ".ple." in k and ple_shard_re.search(k)]
  ple_keys.sort(key=lambda k: int(ple_shard_re.search(k).group(1)))
  ple_single_key = (
      None
      if ple_keys
      else next((k for k in weight_map if args.ple_layer_hint in k and k.endswith("ngram_embedding.weight")), None)
  )
  ple_all_keys = ple_keys if ple_keys else ([ple_single_key] if ple_single_key else [])
  ple_prefix = ple_all_keys[0].split("ngram_embedding.")[0] if ple_all_keys else ""

  mult_key = next((k for k in weight_map if k.startswith(ple_prefix) and "multipliers" in k), None) if ple_prefix else None
  hvoc_key = next((k for k in weight_map if k.startswith(ple_prefix) and "heads_vocab_sizes" in k), None) if ple_prefix else None
  hoff_key = next((k for k in weight_map if k.startswith(ple_prefix) and "heads_offsets" in k), None) if ple_prefix else None
  ple_scale_key = (
      next(
          (
              k for k in weight_map
              if k.startswith(ple_prefix)
              and (k.endswith("ngram_embedding.weight_scale") or k.endswith("ngram_embedding.weight_scale_inv"))
          ),
          None,
      )
      if ple_prefix
      else None
  )
  print(
      f"[prep8k] Qwen4 keys: embed={embed_key} | lm_head={lm_head_key} | "
      f"PLE shards={len(ple_all_keys)} | PLE scale={ple_scale_key}",
      flush=True,
  )

  qcfg = donor_config.get("quantization_config") or donor_config.get("text_config", {}).get("quantization_config") or {}
  raw_bs = qcfg.get("weight_block_size")
  fp8_block_size = (int(raw_bs[0]), int(raw_bs[1])) if isinstance(raw_bs, (list, tuple)) and len(raw_bs) == 2 else None

  ple_by_file: dict[str, list[tuple[int, str]]] = {}
  for ord_idx, k in enumerate(ple_all_keys):
    ple_by_file.setdefault(weight_map[k], []).append((ord_idx, k))

  embed_lm_shards: dict[str, list[str]] = {}
  de_path = out_dir / "donor_embed_fp16.npy"
  lm_head_fname = f"lm_head_init_{args.target_vocab // 1024}k.npy"
  lm_path = out_dir / lm_head_fname
  donor_embed_meta: dict[str, Any] | None = None
  lm_head_init_meta: dict[str, Any] | None = None

  if de_path.is_file():
    _de_mm = np.load(de_path, mmap_mode="r")
    donor_embed_meta = {"file": de_path.name, "shape": list(_de_mm.shape), "dtype": str(_de_mm.dtype)}
    print(f"[prep8k] Reused existing {de_path.name} {_de_mm.shape}", flush=True)
    del _de_mm
  elif embed_key:
    embed_lm_shards.setdefault(weight_map[embed_key], []).append(embed_key)

  target_lm = lm_head_key or embed_key
  if args.svd_lm_head_dim > 0:
    if lm_path.is_file():
      _lm_mm = np.load(lm_path, mmap_mode="r")
      lm_head_init_meta = {"file": lm_path.name, "shape": list(_lm_mm.shape), "dtype": str(_lm_mm.dtype)}
      print(f"[prep8k] Reused existing {lm_path.name} {_lm_mm.shape}", flush=True)
      del _lm_mm
    elif target_lm:
      embed_lm_shards.setdefault(weight_map[target_lm], []).append(target_lm)
  for mk in (mult_key, hvoc_key, hoff_key, ple_scale_key):
    if mk and mk in weight_map and weight_map[mk] not in ple_by_file:
      embed_lm_shards.setdefault(weight_map[mk], []).append(mk)

  ckpt_mult = ckpt_hvoc = ckpt_hoff = None
  ple_global_scale: float | None = None

  for shard_name, keys_in_shard in embed_lm_shards.items():
    t0 = time.perf_counter()
    print(f"[prep8k] Downloading {shard_name} for {keys_in_shard}...", flush=True)
    local_shard = hf_hub_download(args.donor_repo, shard_name, token=token, local_dir=str(tmp_dir))
    try:
      with safe_open(local_shard, framework=st_fw, device="cpu") as f:
        avail = set(f.keys())
        if embed_key in keys_in_shard:
          emb_f32 = _load_tensor_f32(f, embed_key, avail, use_torch, fp8_block_size=fp8_block_size)
          emb_fp16 = emb_f32.astype(np.float16)
          np.save(out_dir / "donor_embed_fp16.npy", emb_fp16)
          donor_embed_meta = {"file": "donor_embed_fp16.npy", "shape": list(emb_fp16.shape), "dtype": "float16"}
          print(f"  Saved donor_embed_fp16.npy {emb_fp16.shape} ({time.perf_counter() - t0:.1f}s)", flush=True)
          del emb_f32, emb_fp16
        if args.svd_lm_head_dim > 0 and target_lm in keys_in_shard:
          lm_f32 = _load_tensor_f32(f, target_lm, avail, use_torch, fp8_block_size=fp8_block_size)
          lm_init = _compute_svd_lm_head_init(lm_f32, over_tok.small_to_donor, args.svd_lm_head_dim)
          np.save(out_dir / lm_head_fname, lm_init)
          lm_head_init_meta = {"file": lm_head_fname, "shape": list(lm_init.shape), "dtype": "float32"}
          print(f"  Saved SVD {lm_head_fname} {lm_init.shape}", flush=True)
          del lm_f32, lm_init
        if mult_key and mult_key in keys_in_shard:
          ckpt_mult = _load_tensor_i64(f, mult_key, use_torch)
        if hvoc_key and hvoc_key in keys_in_shard:
          ckpt_hvoc = _load_tensor_i64(f, hvoc_key, use_torch)
        if hoff_key and hoff_key in keys_in_shard:
          ckpt_hoff = _load_tensor_i64(f, hoff_key, use_torch)
        if ple_scale_key and ple_scale_key in keys_in_shard:
          sc_arr = _load_tensor_f32(f, ple_scale_key, avail, use_torch, fp8_block_size=fp8_block_size)
          ple_global_scale = float(sc_arr.reshape(-1)[0])
          print(f"  Loaded global FP8 PLE scale = {ple_global_scale:.8f}", flush=True)
    finally:
      if os.path.exists(local_shard):
        os.remove(local_shard)
      gc.collect()

  engram_meta: dict[str, Any] | None = None
  if ple_all_keys:
    ple_file_order = list(ple_by_file.keys())
    if ple_scale_key and ple_scale_key in weight_map:
      sf = weight_map[ple_scale_key]
      if sf in ple_file_order:
        ple_file_order.remove(sf)
        ple_file_order.insert(0, sf)

    ple_head_dim: int | None = None
    eff_group: int | None = None
    next_ord = 0
    row_cursor = 0
    deferred: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    scales_chunks: list[np.ndarray] = []
    shards_done = 0
    t_ple0 = time.perf_counter()

    with open(out_dir / "engram_int4.bin", "wb") as f_bin:
      for f_idx, shard_file in enumerate(ple_file_order, start=1):
        ord_keys = ple_by_file[shard_file]
        local_shard = hf_hub_download(args.donor_repo, shard_file, token=token, local_dir=str(tmp_dir))
        try:
          with safe_open(local_shard, framework=st_fw, device="cpu") as f:
            avail = set(f.keys())
            if ple_global_scale is None and ple_scale_key and ple_scale_key in avail:
              sc_arr = _load_tensor_f32(f, ple_scale_key, avail, use_torch, fp8_block_size=fp8_block_size)
              ple_global_scale = float(sc_arr.reshape(-1)[0])
              print(f"  [PLE] Loaded global FP8 scale = {ple_global_scale:.8f} from {shard_file}", flush=True)
            if ckpt_mult is None and mult_key and mult_key in avail:
              ckpt_mult = _load_tensor_i64(f, mult_key, use_torch)
            if ckpt_hvoc is None and hvoc_key and hvoc_key in avail:
              ckpt_hvoc = _load_tensor_i64(f, hvoc_key, use_torch)
            if ckpt_hoff is None and hoff_key and hoff_key in avail:
              ckpt_hoff = _load_tensor_i64(f, hoff_key, use_torch)

            for ord_idx, k in ord_keys:
              w_f32 = _load_tensor_f32(
                  f, k, avail, use_torch, global_fp8_scale=ple_global_scale, fp8_block_size=fp8_block_size
              )
              if ple_head_dim is None:
                ple_head_dim = int(w_f32.shape[1])
                eff_group = min(int(args.engram_group_size), ple_head_dim)
                s0_rms = float(np.sqrt(np.mean(np.square(w_f32[:4096]))))
                print(
                    f"[prep8k] Streaming {args.engram_quant} (g={eff_group}) Engram "
                    f"(head_dim={ple_head_dim}, shards={len(ple_all_keys)}, sample_rms={s0_rms:.4f})...",
                    flush=True,
                )
              p_chk, s_chk = pack_rows_4bit(w_f32, quant_format=args.engram_quant, group_size=eff_group)
              deferred[ord_idx] = (p_chk, s_chk)
              while next_ord in deferred:
                pw, sw = deferred.pop(next_ord)
                f_bin.write(np.ascontiguousarray(pw).tobytes())
                scales_chunks.append(sw)
                row_cursor += int(pw.shape[0])
                next_ord += 1
              shards_done += 1
              del w_f32, p_chk, s_chk
        finally:
          if os.path.exists(local_shard):
            os.remove(local_shard)
          gc.collect()

        if f_idx % 2 == 0 or f_idx == len(ple_file_order):
          print(
              f"  [PLE] file {f_idx}/{len(ple_file_order)} | shards {shards_done}/{len(ple_all_keys)} | "
              f"rows={row_cursor:,d} | {time.perf_counter() - t_ple0:.1f}s",
              flush=True,
          )

    assert not deferred and next_ord == len(ple_all_keys), "Incomplete PLE shard assembly!"
    cfg_vocab_size = int(donor_config.get("text_config", donor_config).get("vocab_size", donor_bpe.vocab_size))
    ref_mult = qwen4_build_multipliers(vocab_size=cfg_vocab_size, ngram_size=3, ple_layer_index=0, seed=1234)
    ref_hvoc, ref_hoff, _ = qwen4_build_head_vocabs_and_offsets(base=10_000_000, n_heads=16, divisible_by=512)
    mult = ckpt_mult if ckpt_mult is not None else ref_mult
    hvoc = ckpt_hvoc if ckpt_hvoc is not None else ref_hvoc
    hoff = ckpt_hoff if ckpt_hoff is not None else ref_hoff
    scales_all = np.concatenate(scales_chunks, axis=0)
    np.save(out_dir / "engram_scales.npy", scales_all)
    del scales_chunks, scales_all
    engram_meta = {
        "packed_file": "engram_int4.bin",
        "scales_file": "engram_scales.npy",
        "quant_format": str(args.engram_quant),
        "group_size": int(eff_group),
        "num_rows": int(row_cursor),
        "head_dim": int(ple_head_dim),
        "heads_per_ngram": int(len(hvoc) // 2),
        "n_heads": int(len(hvoc)),
        "multipliers": mult.tolist(),
        "head_vocabs": hvoc.tolist(),
        "head_offsets": hoff.tolist(),
    }
    # Sanity-verify 1 Engram lookup
    mm_pk = np.memmap(out_dir / "engram_int4.bin", dtype=np.uint8, mode="r", shape=(row_cursor, ple_head_dim // 2))
    mm_sc = np.load(out_dir / "engram_scales.npy", mmap_mode="r")
    rows_p = compute_qwen4_ple_rows(
        enc_p.donor_u2, enc_p.donor_u1, enc_p.donor_u0,
        multipliers=mult, head_vocabs=hvoc, head_offsets=hoff, heads_per_ngram=len(hvoc) // 2,
    )
    vals_p = gather_dequant_4bit_rows(
        mm_pk, mm_sc, rows_p, quant_format=args.engram_quant, group_size=eff_group, out_dtype=np.float16
    )
    assert np.all(np.isfinite(vals_p)), "Non-finite Engram values!"
    print(f"[prep8k] Verified Engram lookup: shape={vals_p.shape}, rms={float(np.sqrt(np.mean(vals_p.astype(np.float32)**2))):.4f}", flush=True)
    del mm_pk, mm_sc

  # 4. Pack fixed 2M-token held-out validation split (disjoint from live train via doc_is_val crc32 % 32 == 0)
  val_meta = None
  if args.val_tokens > 0:
    print(f"[prep8k] Packing fixed {args.val_tokens:,d}-token 8K held-out val split...", flush=True)
    val_meta = _pack_fixed_val(out_dir, over_tok, args.val_tokens, args.seed, token, args.workers)

  manifest = {
      "format_version": 2,
      "donor_repo": args.donor_repo,
      "donor_vocab_size": int(donor_bpe.vocab_size),
      "small_vocab_size": int(over_tok.small_bpe.vocab_size),
      "donor_eos_id": int(over_tok.donor_eos_id) if over_tok.donor_eos_id is not None else 0,
      "small_eos_id": int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0,
      "donor_tokenizer_file": "donor_tokenizer.json",
      "subset_tokenizer_file": subset_fname,
      "donor_embed": donor_embed_meta,
      "lm_head_init": lm_head_init_meta,
      "engram_4bit": engram_meta,
      "pretokenized": {"val": val_meta} if val_meta is not None else None,
  }
  m_path = out_dir / "qwen4_donor_manifest.json"
  m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  print(f"[prep8k] Wrote manifest -> {m_path}", flush=True)
  shutil.rmtree(tmp_dir, ignore_errors=True)

  if not args.no_upload:
    api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True, private=False)
    print(f"[prep8k] Uploading {out_dir} -> hf://datasets/{args.hf_repo} ...", flush=True)
    t_up = time.perf_counter()
    api.upload_folder(
        repo_id=args.hf_repo,
        repo_type="dataset",
        folder_path=str(out_dir),
        commit_message=f"Upload Qwen4 8K donor + NF4 Engram + 2M val bundle",
    )
    print(f"[prep8k] Upload complete in {time.perf_counter() - t_up:.1f}s -> https://huggingface.co/datasets/{args.hf_repo}", flush=True)


if __name__ == "__main__":
  main()
