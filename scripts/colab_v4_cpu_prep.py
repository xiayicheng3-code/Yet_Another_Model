"""Step 0: Colab CPU Data Preparation & Hugging Face Uploader for Loom-YAM v4.

Prepares tokenizer + pretokenized two-pass OverTokenizer shards (`small_ids.u16` +
`donor_u0/u1/u2.i32`) from the 5-source Section-6 DATA_MIX and uploads them to a
Hugging Face dataset repo (default: `YichengXia/loom-yam-v4-data`).

Usage (local or via `colab exec -s <cpu-session> -f scripts/colab_v4_cpu_prep.py`):
  python scripts/colab_v4_cpu_prep.py \
      --hf-repo YichengXia/loom-yam-v4-data \
      --train-tokens 25000000 \
      --val-tokens 2000000 \
      --shard-idx 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

# Ensure repo root is importable (works both locally and in /content/Yet_Another_Model)
for _cand in (Path(__file__).resolve().parent.parent, Path("/content/Yet_Another_Model")):
  if (_cand / "yam").is_dir() and str(_cand) not in sys.path:
    sys.path.insert(0, str(_cand))

from yam.over_tokenizer import ByteLevelBPE, OverTokenizer, QWEN_PRETOKEN_PATTERN_UNICODE

DEFAULT_DONOR_REPO = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_SUBSET_REPO = "YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B"
DEFAULT_SUBSET_FILE = "tokenizer/qwen4_subset_16k.json"
DEFAULT_HF_DATA_REPO = "YichengXia/loom-yam-v4-data"

DATA_MIX = [
    {"name": "finepdfs_edu", "weight": 0.30, "repo": "HuggingFaceFW/finepdfs_edu_100BT-shuffled", "config": None,             "split": "train", "text_field": "text"},
    {"name": "climbmix",     "weight": 0.25, "repo": "karpathy/climbmix-400b-shuffle",            "config": None,             "split": "train", "text_field": "text"},
    {"name": "stackv2_edu",  "weight": 0.25, "repo": "common-pile/stackv2_edu_filtered",          "config": None,             "split": "train", "text_field": "text"},
    {"name": "finemath",     "weight": 0.15, "repo": "HuggingFaceTB/finemath",                    "config": "finemath-4plus", "split": "train", "text_field": "text"},
    {"name": "gutenberg",    "weight": 0.05, "repo": "common-pile/project_gutenberg_filtered",    "config": None,             "split": "train", "text_field": "text"},
]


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


def _doc_is_val(text: str, val_mod: int = 20) -> bool:
  h = hashlib.blake2b(text[:2048].encode("utf-8", errors="ignore"), digest_size=8).digest()
  return (int.from_bytes(h, "little") % val_mod) == 0


def _open_hf_stream(src: dict[str, Any], seed: int, token: str, direct_parquet: bool = False):
  from datasets import load_dataset

  repo = src["repo"]
  cfg = src.get("config")
  split = src.get("split", "train")
  text_field = src.get("text_field", "text")

  if direct_parquet:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = [f for f in api.list_repo_files(repo_id=repo, repo_type="dataset") if f.endswith(".parquet")]
    if cfg:
      cfg_files = [f for f in files if cfg in f]
      if cfg_files:
        files = cfg_files
    rng_f = np.random.default_rng(seed)
    rng_f.shuffle(files)
    data_files = [f"hf://datasets/{repo}/{f}" for f in files[:16]]
    ds = load_dataset(
        "parquet", data_files=data_files, split="train", streaming=True, token=token, columns=[text_field]
    )
  else:
    try:
      ds = load_dataset(repo, cfg, split=split, streaming=True, token=token, columns=[text_field])
    except (TypeError, ValueError):
      ds = load_dataset(repo, cfg, split=split, streaming=True, token=token)
  return iter(ds)


class _MixedDocIterator:
  def __init__(
      self,
      data_mix: list[dict[str, Any]],
      split_role: str,
      seed: int,
      token: str,
      max_doc_tokens: int = 16_384,
  ):
    self.data_mix = data_mix
    self.split_role = split_role
    self.seed = seed
    self.token = token
    self.max_doc_tokens = max_doc_tokens
    self.rng = np.random.default_rng(seed)
    w = np.array([float(s["weight"]) for s in data_mix], dtype=np.float64)
    self.probs = w / w.sum()
    self.direct_parquet = [s["name"] in ("finepdfs_edu", "climbmix", "finemath") for s in data_mix]
    self.reopen_counts = [0] * len(data_mix)
    self.iters = [self._open(i) for i in range(len(data_mix))]

  def _open(self, idx: int):
    src = self.data_mix[idx]
    t0 = time.perf_counter()
    reopen_k = self.reopen_counts[idx]
    self.reopen_counts[idx] += 1
    print(f"[prep:{self.split_role}] opening {src['name']} ({src['repo']})...", flush=True)
    it = _open_hf_stream(
        src, self.seed + idx * 97 + reopen_k * 1009, self.token, direct_parquet=self.direct_parquet[idx]
    )
    print(f"[prep:{self.split_role}] opened {src['name']} in {time.perf_counter() - t0:.1f}s", flush=True)
    return it

  def next_batch(self, n_docs: int) -> list[str]:
    out: list[str] = []
    char_cap = self.max_doc_tokens * 6
    while len(out) < n_docs:
      si = int(self.rng.choice(len(self.iters), p=self.probs))
      src = self.data_mix[si]
      try:
        row = next(self.iters[si])
      except StopIteration:
        self.iters[si] = self._open(si)
        row = next(self.iters[si])
      except Exception as exc:
        if "CastError" in type(exc).__name__ and not self.direct_parquet[si]:
          print(f"[prep] CastError on {src['repo']}, falling back to direct parquet.", flush=True)
          self.direct_parquet[si] = True
          self.iters[si] = self._open(si)
          row = next(self.iters[si])
        else:
          raise
      txt = row.get(src.get("text_field", "text"), "")
      if not isinstance(txt, str) or not txt:
        continue
      is_v = _doc_is_val(txt)
      if self.split_role == "train" and is_v:
        continue
      if self.split_role == "val" and not is_v:
        continue
      if len(txt) > char_cap:
        off = int(self.rng.integers(0, len(txt) - char_cap + 1))
        txt = txt[off : off + char_cap]
      out.append(txt)
    return out


def _pack_split(
    out_dir: Path,
    prefix: str,
    target_tokens: int,
    doc_iter: _MixedDocIterator,
    over_tok: OverTokenizer,
    num_workers: int,
    batch_docs: int,
    max_doc_tokens: int,
) -> dict[str, Any]:
  f_small = out_dir / f"{prefix}_small_ids.u16"
  f_u0 = out_dir / f"{prefix}_donor_u0.i32"
  f_u1 = out_dir / f"{prefix}_donor_u1.i32"
  f_u2 = out_dir / f"{prefix}_donor_u2.i32"

  written = 0
  n_docs = 0
  n_eos = 0
  t0 = time.perf_counter()
  last_log_t = t0
  rng = np.random.default_rng(doc_iter.seed + 777)
  eos_s = int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0
  s2d = getattr(over_tok, "small_to_donor", None)

  with (
      open(f_small, "wb") as fp_s,
      open(f_u0, "wb") as fp_0,
      open(f_u1, "wb") as fp_1,
      open(f_u2, "wb") as fp_2,
  ):
    while written < target_tokens:
      docs = doc_iter.next_batch(batch_docs)
      encs = over_tok.encode_batch(docs, num_workers=num_workers, add_eos=True)
      if not encs:
        continue
      s_parts, u0_parts, u1_parts, u2_parts = [], [], [], []
      for e in encs:
        s_a = e.small_ids
        u0_a = e.donor_u0
        u1_a = e.donor_u1
        u2_a = e.donor_u2
        if s_a.size > max_doc_tokens:
          off = int(rng.integers(0, s_a.size - max_doc_tokens + 1))
          s_a = s_a[off : off + max_doc_tokens].copy()
          u0_a = u0_a[off : off + max_doc_tokens].copy()
          u1_a = u1_a[off : off + max_doc_tokens].copy()
          u2_a = u2_a[off : off + max_doc_tokens].copy()
          if s_a[-1] != eos_s:
            s_a[-1] = eos_s
            if s2d is not None and 0 <= eos_s < len(s2d):
              u0_a[-1] = int(s2d[eos_s])
        s_parts.append(s_a)
        u0_parts.append(u0_a)
        u1_parts.append(u1_a)
        u2_parts.append(u2_a)
        n_docs += 1

      s_cat = np.concatenate(s_parts).astype(np.uint16, copy=False)
      u0_cat = np.concatenate(u0_parts).astype(np.int32, copy=False)
      u1_cat = np.concatenate(u1_parts).astype(np.int32, copy=False)
      u2_cat = np.concatenate(u2_parts).astype(np.int32, copy=False)

      rem = target_tokens - written
      if s_cat.size > rem:
        s_cat = s_cat[:rem]
        u0_cat = u0_cat[:rem]
        u1_cat = u1_cat[:rem]
        u2_cat = u2_cat[:rem]

      fp_s.write(s_cat.tobytes())
      fp_0.write(u0_cat.tobytes())
      fp_1.write(u1_cat.tobytes())
      fp_2.write(u2_cat.tobytes())
      written += int(s_cat.size)
      n_eos += int(np.sum(s_cat == eos_s))

      now_t = time.perf_counter()
      if written == target_tokens or (now_t - last_log_t >= 10.0) or (written % max(target_tokens // 5, 1) < s_cat.size):
        dt = max(now_t - t0, 1e-6)
        last_log_t = now_t
        print(
            f"  [{prefix}] {written:,d}/{target_tokens:,d} tok ({written / dt:,.0f} tok/s) | "
            f"docs={n_docs:,d} | eos={n_eos:,d}",
            flush=True,
        )

  return {
      "prefix": prefix,
      "n_tokens": int(written),
      "n_docs": int(n_docs),
      "n_eos": int(n_eos),
      "small_ids": f_small.name,
      "donor_u0": f_u0.name,
      "donor_u1": f_u1.name,
      "donor_u2": f_u2.name,
      "small_dtype": "uint16",
  }


def _download_donor_tokenizer_json(repo_id: str, out_json: Path, tmp_dir: Path, token: str | None) -> Path:
  """Download HF `tokenizer.json` (trying root, `tokenizer-compat/`, or `vocab.json`+`merges.txt`)."""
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
          lines = [ln.strip() for ln in Path(mp).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
          model_obj["merges"] = lines
          payload["model"] = model_obj
        except Exception:
          pass
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"[prep] Downloaded donor tokenizer from {repo_id}/{rel}", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
      continue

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
      print(f"[prep] Assembled donor tokenizer from {repo_id}/{prefix}vocab.json+merges.txt", flush=True)
      return out_json
    except Exception as exc:
      last_err = exc
      continue
  raise RuntimeError(f"Could not download donor tokenizer from {repo_id}: {last_err}")


def main() -> None:
  ap = argparse.ArgumentParser(description="Prepare Step-0 Loom-YAM v4 pretokenized shards and upload to HF.")
  ap.add_argument("--hf-repo", default=DEFAULT_HF_DATA_REPO, help="Target HF dataset repo ID")
  ap.add_argument("--out-dir", default="/content/loom_v4_step0_data", help="Local output dir")
  ap.add_argument("--train-tokens", type=int, default=25_000_000, help="Tokens per train shard")
  ap.add_argument("--val-tokens", type=int, default=2_000_000, help="Val split tokens (0 to skip)")
  ap.add_argument("--shard-idx", type=int, default=0, help="Train shard index")
  ap.add_argument("--workers", type=int, default=4, help="OverTokenizer worker threads")
  ap.add_argument("--batch-docs", type=int, default=128, help="Docs per encode_batch")
  ap.add_argument("--max-doc-tokens", type=int, default=16_384, help="Per-document token cap")
  ap.add_argument("--seed", type=int, default=42, help="Base RNG seed")
  ap.add_argument("--hf-token", default=None, help="Optional HF write token")
  ap.add_argument("--no-upload", action="store_true", help="Skip HF upload")
  args = ap.parse_args()

  token = _resolve_hf_token(args.hf_token)
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  from huggingface_hub import HfApi, hf_hub_download

  api = HfApi(token=token)
  print(f"[prep] Downloading donor tokenizer from {DEFAULT_DONOR_REPO} ...", flush=True)
  import shutil
  donor_tok_dst = out_dir / "donor_tokenizer.json"
  _download_donor_tokenizer_json(DEFAULT_DONOR_REPO, donor_tok_dst, out_dir / "_tmp_tok", token)
  shutil.rmtree(out_dir / "_tmp_tok", ignore_errors=True)

  print(f"[prep] Downloading pruned 16k subset tokenizer from {DEFAULT_SUBSET_REPO} ...", flush=True)
  subset_tok_src = Path(hf_hub_download(repo_id=DEFAULT_SUBSET_REPO, filename=DEFAULT_SUBSET_FILE, token=token))
  subset_tok_dst = out_dir / "qwen4_subset_16k.json"
  subset_tok_dst.write_bytes(subset_tok_src.read_bytes())

  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tok_dst)
  over_tok = OverTokenizer.load_with_donor(subset_tok_dst, donor_bpe)
  probe = "def loom_v4(x): return x + 42  # English + code + café ✓"
  enc = over_tok.encode(probe)
  assert over_tok.decode_small(enc.small_ids.tolist()) == probe, "OverTokenizer roundtrip failed!"
  print(
      f"[prep] OverTokenizer verified: donor_vocab={donor_bpe.vocab_size:,d}, "
      f"small_vocab={over_tok.small_bpe.vocab_size:,d}, small_eos_id={over_tok.small_eos_id}",
      flush=True,
  )

  # Load existing manifest if updating an existing HF dataset repo
  manifest_path = out_dir / "manifest.json"
  manifest: dict[str, Any] = {
      "format_version": 1,
      "donor_repo": DEFAULT_DONOR_REPO,
      "donor_vocab_size": int(donor_bpe.vocab_size),
      "small_vocab_size": int(over_tok.small_bpe.vocab_size),
      "donor_eos_id": int(over_tok.donor_eos_id) if over_tok.donor_eos_id is not None else 0,
      "small_eos_id": int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0,
      "donor_tokenizer_file": "donor_tokenizer.json",
      "subset_tokenizer_file": "qwen4_subset_16k.json",
      "data_mix": DATA_MIX,
      "train_shards": [],
      "val": None,
  }
  try:
    prev_m = Path(hf_hub_download(repo_id=args.hf_repo, repo_type="dataset", filename="manifest.json", token=token))
    prev_data = json.loads(prev_m.read_text(encoding="utf-8"))
    if isinstance(prev_data, dict):
      manifest["train_shards"] = list(prev_data.get("train_shards", []))
      manifest["val"] = prev_data.get("val")
  except Exception:
    pass

  if args.val_tokens > 0 and manifest["val"] is None:
    val_iter = _MixedDocIterator(DATA_MIX, "val", args.seed + 10_000, token, args.max_doc_tokens)
    manifest["val"] = _pack_split(
        out_dir, "val", args.val_tokens, val_iter, over_tok, args.workers, min(args.batch_docs, 16), args.max_doc_tokens
    )

  shard_prefix = f"train_shard_{args.shard_idx:04d}"
  train_iter = _MixedDocIterator(
      DATA_MIX, "train", args.seed + args.shard_idx * 1_000, token, args.max_doc_tokens
  )
  shard_meta = _pack_split(
      out_dir, shard_prefix, args.train_tokens, train_iter, over_tok, args.workers, args.batch_docs, args.max_doc_tokens
  )
  manifest["train_shards"] = [s for s in manifest["train_shards"] if s.get("prefix") != shard_prefix]
  manifest["train_shards"].append(shard_meta)
  manifest["train_shards"].sort(key=lambda s: s["prefix"])
  manifest["total_train_tokens"] = sum(int(s["n_tokens"]) for s in manifest["train_shards"])

  manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  print(f"[prep] Wrote manifest -> {manifest_path} (total_train_tokens={manifest['total_train_tokens']:,d})", flush=True)

  if not args.no_upload:
    api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True, private=False)
    print(f"[prep] Uploading {out_dir} -> hf://datasets/{args.hf_repo} ...", flush=True)
    t_up = time.perf_counter()
    api.upload_folder(
        repo_id=args.hf_repo,
        repo_type="dataset",
        folder_path=str(out_dir),
        commit_message=f"Step 0 prep: upload {shard_prefix} ({args.train_tokens:,d} tok)",
    )
    print(f"[prep] Uploaded to https://huggingface.co/datasets/{args.hf_repo} in {time.perf_counter() - t_up:.1f}s", flush=True)


if __name__ == "__main__":
  main()
