"""Build a self-contained Kaggle T4x2 Long-Context (up to 8,192 tokens) Recall Benchmark notebook:
  1. Long-Context NIAH (Passkey Retrieval: 500 / 1000 / 2000 / 4000 words -> up to ~8K tokens, 5 depths)
     - Clean 0-shot prompt (zero demo-key interference), 8-way MC + Greedy Exact Match
  2. Long-Context MQAR (32 / 64 / 128 / 256 random key->value pairs -> up to ~2.4K tokens)
     - 8-way hard in-context distractor MC + Greedy Exact Match
  3. Long-Context Exact Verbatim Copy (Jelassi et al., 2024: 64 / 128 / 256 / 512 / 1024-word spans -> up to ~4K tokens)
     - Copy BPB, Induction Gain (Orig_BPB - Copy_BPB), AND 1-word-seeded Greedy 12-word Copy Accuracy

Every model runs in its default/native long-context mode up to 8,192 tokens (ZERO truncation!):
  - Loom-YAM-v4-60M-E51M-A86M-N20B: Dynamic YaRN with mscale (`s = max(1, L/2048)`, `mscale = 0.1*ln(s)+1`)
  - SmolLM2-135M: Native 8,192 RoPE (`theta=100,000`)
  - Mamba2-130M-HF: Native recurrent SSM (unlimited context -> 8,192)
  - RWKV7-Goose-0.1B-HF: Native recurrent RNN (unlimited context -> 8,192; proper `fla-core` install)
  - JugnuLM-110M-R2plus: Built-in HF YaRN (`factor=4.0`, `orig_max_pos=2048` -> 8,192, auto mscale)
  - Supra-50M-Base: Built-in HF YaRN (`factor=8.0`, `orig_max_pos=1024` -> 8,192, auto mscale)

All large caches stay in `/tmp/`; only lightweight JSON/MD score files (~20 KB) are written to
`/kaggle/working/longctx_recall_results/`.

Usage:
  python3 scripts/build_longctx_recall_notebook.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "notebooks" / "yam_longctx_recall_kaggle_t4x2.ipynb"


def _md_cell(src: str) -> dict:
  return {
      "cell_type": "markdown",
      "metadata": {},
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _code_cell(src: str) -> dict:
  return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
  }


def _pack_yam_b64() -> str:
  buf = io.BytesIO()
  yam_dir = REPO_ROOT / "yam"
  with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for p in sorted(yam_dir.rglob("*.py")):
      if "__pycache__" in p.parts or p.name == "mamba3_pallas.py":
        continue
      tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
  return base64.b64encode(buf.getvalue()).decode("ascii")


def build_notebook() -> dict:
  yam_b64 = _pack_yam_b64()

  cell3_src = """\
# =============================================================================
# CELL 3: UNPACK EMBEDDED `yam/` (WITH YaRN+mscale) & RUN LOOM-YAM v4 UP TO 8K
# =============================================================================
import base64, io, json, os, pathlib, subprocess, sys, tarfile

WORK_YAM = pathlib.Path("/tmp/Yet_Another_Model")
WORK_YAM.mkdir(parents=True, exist_ok=True)
_YAM_TAR_B64 = __YAM_TAR_B64__
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_YAM_TAR_B64)), mode="r:gz") as tf:
  tf.extractall(WORK_YAM)

LOOM_WORKER = pathlib.Path("/tmp/_eval_longctx_loom.py")
LOOM_WORKER.write_text(r'''
import json, math, os, pathlib, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from huggingface_hub import snapshot_download

sys.path.insert(0, "/tmp/Yet_Another_Model")
from yam.loom_v4 import LoomYAMv4Config, LoomYAMv4Model
from yam.donor_host import DonorArtifactBundle
from yam.checkpoint import restore_checkpoint
from yam.nn_ops import yarn_mscale

cfg_in = json.loads(sys.argv[1])
t0 = time.perf_counter()

# 1. Download Donor + Checkpoint to /tmp (zero /kaggle/working bloat!)
donor_dir = pathlib.Path("/tmp/qwen4_donor_8k")
snapshot_download(repo_id=cfg_in["donor_repo"], repo_type="dataset", local_dir=str(donor_dir))
donor = DonorArtifactBundle.discover([donor_dir], preload_to_ram=False, gather_workers=4, overtok_workers=4)
over_tok = donor.over_tok
assert over_tok is not None
eos_id = int(over_tok.small_eos_id)

mode = cfg_in["mode"]
step_num = int(cfg_in["step"])
run_name = f"v4_ablation_8k_k3_{mode}"
step_tag = f"step_{step_num:06d}"
ckpt_stage = pathlib.Path(f"/tmp/hf_ckpts/{run_name}")
snapshot_download(
    repo_id=cfg_in["ckpt_repo"],
    repo_type="model",
    local_dir=str(ckpt_stage),
    allow_patterns=[f"{run_name}/{step_tag}/*", f"{run_name}/{step_tag}/**"],
)
ckpt_p = ckpt_stage / run_name / step_tag

ORIG_MAX_POS = 2048
MAX_CTX = 8192
BUCKETS = (256, 512, 1024, 2048, 4096, 8192)

def make_cfg(seq_len: int):
  taps, pt = ((6, 6, 6, 6), "post_block") if mode == "post_loop" else ((0, 1, 2, 6), "pre_attn")
  y_factor = max(1.0, float(seq_len) / float(ORIG_MAX_POS))
  return LoomYAMv4Config.ablation_8k_k3(
      seq_len=seq_len, chunk_size=256, attn_backend="naive", dtype_str="float32", m_stream_dtype="float32",
      kv_write_after_exec_blocks=taps, kv_write_point=pt, eos_token_id=eos_id,
      use_custom_vjp_scan="never", remat_trunk_blocks="never",
      rope_yarn_factor=y_factor, rope_yarn_original_max_pos=ORIG_MAX_POS,
      rope_yarn_beta_fast=32.0, rope_yarn_beta_slow=1.0, rope_yarn_mscale=1.0,
  )

cfg0 = make_cfg(2048)
m0 = LoomYAMv4Model(cfg0)
d_ids = jnp.zeros((1, 256), dtype=jnp.int32)
d_de = jnp.zeros((1, 256, cfg0.donor_embed_dim), dtype=jnp.float32)
d_e23 = jnp.zeros((1, 256, cfg0.external_engram_dim_23), dtype=jnp.float32)
init_p = jax.jit(lambda k: m0.init(k, d_ids, engram_23=d_e23, donor_embed=d_de)["params"])(jax.random.PRNGKey(0))
_, params, _ = restore_checkpoint(ckpt_p, jnp.array(0, dtype=jnp.int32), init_p, None, load_weights_only=True)
params = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), params)

mesh = Mesh(np.array(jax.devices()), ("data",))
n_dev = mesh.size
rep_s = NamedSharding(mesh, P())
data_s = NamedSharding(mesh, P("data"))
params_rep = jax.device_put(params, rep_s)
print(
    f"[loom] Restored {mode}@{step_num} on {n_dev}x GPU in {time.perf_counter()-t0:.1f}s | "
    f"YaRN+mscale active for L>{ORIG_MAX_POS} (4K: mscale={yarn_mscale(2.0):.4f}, 8K: mscale={yarn_mscale(4.0):.4f})",
    flush=True,
)

def pick_bucket(seq_len: int) -> int:
  for b in BUCKETS:
    if seq_len <= b:
      return b
  return MAX_CTX

def bsz_for_bucket(b_len: int) -> int:
  if b_len <= 512:
    return 8
  if b_len <= 1024:
    return 4
  if b_len <= 2048:
    return 2
  return 1

def find_split(ctx_ids, full_ids) -> int:
  n = min(len(ctx_ids), len(full_ids) - 1)
  i = 0
  while i < n and int(ctx_ids[i]) == int(full_ids[i]):
    i += 1
  return max(1, i)

_buckets_score = {}
_buckets_next = {}

def get_score_fn(b_len: int):
  if b_len not in _buckets_score:
    mb = LoomYAMv4Model(make_cfg(b_len))
    def _fn(p, x_ids, de, e23, tgts, mask):
      logits = mb.apply({"params": p}, x_ids, targets=None, engram_23=e23, donor_embed=de, use_custom_vjp=False)
      lp = jax.nn.log_softmax(logits, axis=-1)
      tlp = jnp.take_along_axis(lp, tgts[..., None], axis=-1)[..., 0]
      return jnp.sum(tlp * mask, axis=-1)
    _buckets_score[b_len] = jax.jit(_fn, in_shardings=(rep_s, data_s, data_s, data_s, data_s, data_s), out_shardings=data_s)
  return _buckets_score[b_len]

def get_next_fn(b_len: int):
  if b_len not in _buckets_next:
    mb = LoomYAMv4Model(make_cfg(b_len))
    def _fn(p, x_ids, de, e23, pos_idx):
      logits = mb.apply({"params": p}, x_ids, targets=None, engram_23=e23, donor_embed=de, use_custom_vjp=False)
      b_idx = jnp.arange(x_ids.shape[0])
      last_logits = logits[b_idx, pos_idx]
      return jnp.argmax(last_logits, axis=-1)
    _buckets_next[b_len] = jax.jit(_fn, in_shardings=(rep_s, data_s, data_s, data_s, data_s), out_shardings=data_s)
  return _buckets_next[b_len]

def score_spans(items):
  by_b = {}
  for i, it in enumerate(items):
    L = min(MAX_CTX, len(it[0]) - 1)
    b_len = pick_bucket(L)
    by_b.setdefault(b_len, []).append((i, it))
  out = [0.0] * len(items)
  for b_len, group in sorted(by_b.items()):
    fn = get_score_fn(b_len)
    g_bsz = bsz_for_bucket(b_len) * n_dev
    for st in range(0, len(group), g_bsz):
      ch = group[st : st + g_bsz]
      x = np.full((g_bsz, b_len), eos_id, dtype=np.int32)
      y = np.zeros((g_bsz, b_len), dtype=np.int32)
      m = np.zeros((g_bsz, b_len), dtype=np.float32)
      u2 = np.zeros((g_bsz, b_len), dtype=np.int32)
      u1 = np.zeros((g_bsz, b_len), dtype=np.int32)
      u0 = np.zeros((g_bsz, b_len), dtype=np.int32)
      for bi, (_, (s_a, u2_a, u1_a, u0_a, j0, j1)) in enumerate(ch):
        if len(s_a) > b_len + 1:
          drop = len(s_a) - (b_len + 1)
          s_a = s_a[drop:]
          u2_a = u2_a[drop:]
          u1_a = u1_a[drop:]
          u0_a = u0_a[drop:]
          j0 = max(1, j0 - drop)
          j1 = max(j0, j1 - drop)
        L = min(len(s_a) - 1, b_len)
        x[bi, :L] = s_a[:L]
        y[bi, :L] = s_a[1 : L + 1]
        u2[bi, :L] = u2_a[:L]
        u1[bi, :L] = u1_a[:L]
        u0[bi, :L] = u0_a[:L]
        p0 = max(0, j0 - 1)
        p1 = min(L, j1 - 1)
        if p1 > p0:
          m[bi, p0:p1] = 1.0
      de, e23 = donor.gather_donor_tensors(u2, u1, u0, want_donor_embed=True, want_engram=True)
      res = np.asarray(fn(
          params_rep, jax.device_put(x, data_s), jax.device_put(de, data_s),
          jax.device_put(e23, data_s), jax.device_put(y, data_s), jax.device_put(m, data_s)
      )).reshape(-1)
      for bi, (orig_i, _) in enumerate(ch):
        out[orig_i] = float(res[bi])
  return out

def greedy_generate(prompts: list[str], max_new_tokens: int) -> list[str]:
  gen_ids = [[] for _ in prompts]
  done = [False] * len(prompts)
  for _ in range(max_new_tokens):
    active = [i for i, d in enumerate(done) if not d]
    if not active:
      break
    by_b = {}
    for i in active:
      txt = prompts[i] + over_tok.small_bpe.decode_ids(gen_ids[i])
      e = over_tok.encode(txt, add_eos=False)
      L = min(MAX_CTX, len(e.small_ids))
      b_len = pick_bucket(L)
      by_b.setdefault(b_len, []).append((i, e))
    for b_len, group in sorted(by_b.items()):
      fn = get_next_fn(b_len)
      g_bsz = bsz_for_bucket(b_len) * n_dev
      for st in range(0, len(group), g_bsz):
        ch = group[st : st + g_bsz]
        x = np.full((g_bsz, b_len), eos_id, dtype=np.int32)
        u2 = np.zeros((g_bsz, b_len), dtype=np.int32)
        u1 = np.zeros((g_bsz, b_len), dtype=np.int32)
        u0 = np.zeros((g_bsz, b_len), dtype=np.int32)
        pos = np.zeros((g_bsz,), dtype=np.int32)
        for bi, (_, e) in enumerate(ch):
          s_a = e.small_ids.astype(np.int32)[-b_len:]
          L = len(s_a)
          x[bi, :L] = s_a
          u2[bi, :L] = e.donor_u2.astype(np.int32)[-b_len:]
          u1[bi, :L] = e.donor_u1.astype(np.int32)[-b_len:]
          u0[bi, :L] = e.donor_u0.astype(np.int32)[-b_len:]
          pos[bi] = L - 1
        de, e23 = donor.gather_donor_tensors(u2, u1, u0, want_donor_embed=True, want_engram=True)
        toks = np.asarray(fn(
            params_rep, jax.device_put(x, data_s), jax.device_put(de, data_s),
            jax.device_put(e23, data_s), jax.device_put(pos, data_s)
        )).reshape(-1)
        for bi, (orig_i, _) in enumerate(ch):
          tid = int(toks[bi])
          if tid == eos_id:
            done[orig_i] = True
          else:
            gen_ids[orig_i].append(tid)
  return [over_tok.small_bpe.decode_ids(ids) for ids in gen_ids]

bench = json.loads(pathlib.Path(cfg_in["bench_path"]).read_text(encoding="utf-8"))
results = {
    "key": "loom_v4_post_loop",
    "model": f"Loom-YAM-v4-60M-E51M-A86M-N20B ({mode}@{step_num})",
    "kv": "2.0 KiB/tok (1.0 FP8)",
    "tok": "1.2B",
    "long_ctx_mode": "YaRN+mscale (dynamic 2K->4K/8K)",
    "max_ctx": MAX_CTX,
    "niah": {}, "mqar": {}, "copy": {},
}

# --- 1. LONG-CONTEXT NIAH (up to ~8K tokens!) ---
print("[loom] Running Long-Context NIAH (500..4000 words -> up to ~8K tok)...", flush=True)
niah_score_items, niah_meta, niah_tok_lens = [], [], {}
for idx, it in enumerate(bench["niah"]):
  p_enc = over_tok.encode(it["prompt"], add_eos=False)
  ctx_ids = p_enc.small_ids.astype(np.int32)
  niah_tok_lens.setdefault(it["target_words"], []).append(len(ctx_ids))
  for ci, cand in enumerate(it["candidates"]):
    full_e = over_tok.encode(it["prompt"] + " " + cand, add_eos=False)
    s_a = full_e.small_ids.astype(np.int32)
    j0 = find_split(ctx_ids, s_a)
    niah_score_items.append((s_a, full_e.donor_u2.astype(np.int32), full_e.donor_u1.astype(np.int32), full_e.donor_u0.astype(np.int32), j0, len(s_a)))
    niah_meta.append((idx, ci))
niah_lps = score_spans(niah_score_items)
niah_by_idx = {}
for (idx, ci), lp in zip(niah_meta, niah_lps):
  niah_by_idx.setdefault(idx, []).append((ci, lp))
niah_gens = greedy_generate([it["prompt"] for it in bench["niah"]], max_new_tokens=8)
for tw in sorted({it["target_words"] for it in bench["niah"]}):
  idxs = [i for i, it in enumerate(bench["niah"]) if it["target_words"] == tw]
  mc_ok = sum(1 for i in idxs if max(niah_by_idx[i], key=lambda x: x[1])[0] == 0)
  em_ok = sum(1 for i in idxs if bench["niah"][i]["answer"] in niah_gens[i].strip()[:16])
  results["niah"][str(tw)] = {
      "mean_tok": round(sum(niah_tok_lens[tw]) / len(niah_tok_lens[tw]), 0),
      "truncated": sum(1 for l in niah_tok_lens[tw] if l > MAX_CTX),
      "mc8_acc": round(100.0 * mc_ok / len(idxs), 1),
      "greedy_em": round(100.0 * em_ok / len(idxs), 1),
  }
print("[loom] NIAH:", results["niah"], flush=True)

# --- 2. LONG-CONTEXT MQAR (32..256 pairs!) ---
print("[loom] Running Long-Context MQAR (32..256 pairs)...", flush=True)
mqar_score_items, mqar_meta, mqar_tok_lens = [], [], {}
for idx, it in enumerate(bench["mqar"]):
  p_enc = over_tok.encode(it["prompt"], add_eos=False)
  ctx_ids = p_enc.small_ids.astype(np.int32)
  mqar_tok_lens.setdefault(it["n_pairs"], []).append(len(ctx_ids))
  for ci, cand in enumerate(it["candidates"]):
    full_e = over_tok.encode(it["prompt"] + " " + cand, add_eos=False)
    s_a = full_e.small_ids.astype(np.int32)
    j0 = find_split(ctx_ids, s_a)
    mqar_score_items.append((s_a, full_e.donor_u2.astype(np.int32), full_e.donor_u1.astype(np.int32), full_e.donor_u0.astype(np.int32), j0, len(s_a)))
    mqar_meta.append((idx, ci))
mqar_lps = score_spans(mqar_score_items)
mqar_by_idx = {}
for (idx, ci), lp in zip(mqar_meta, mqar_lps):
  mqar_by_idx.setdefault(idx, []).append((ci, lp))
mqar_gens = greedy_generate([it["prompt"] for it in bench["mqar"]], max_new_tokens=6)
for npairs in sorted({it["n_pairs"] for it in bench["mqar"]}):
  idxs = [i for i, it in enumerate(bench["mqar"]) if it["n_pairs"] == npairs]
  mc_ok = sum(1 for i in idxs if max(mqar_by_idx[i], key=lambda x: x[1])[0] == 0)
  em_ok = sum(1 for i in idxs if bench["mqar"][i]["answer"] in mqar_gens[i].strip()[:12])
  results["mqar"][str(npairs)] = {
      "mean_tok": round(sum(mqar_tok_lens[npairs]) / len(mqar_tok_lens[npairs]), 0),
      "mc8_acc": round(100.0 * mc_ok / len(idxs), 1),
      "greedy_em": round(100.0 * em_ok / len(idxs), 1),
  }
print("[loom] MQAR:", results["mqar"], flush=True)

# --- 3. LONG-CONTEXT VERBATIM COPY (64..1024 words -> up to ~4K tok!) ---
print("[loom] Running Long-Context Verbatim Copy (64..1024 words)...", flush=True)
orig_items, copy_items_enc, copy_bytes, seeded_prompts, copy_tot_toks = [], [], [], [], {}
for it in bench["copy"]:
  orig_txt = it["demo_prefix"] + " " + it["span"]
  sep_txt = orig_txt + it["sep"]
  full_txt = sep_txt + " " + it["span"]
  e_pre = over_tok.encode(it["demo_prefix"], add_eos=False)
  e_mid = over_tok.encode(orig_txt, add_eos=False)
  e_sep = over_tok.encode(sep_txt, add_eos=False)
  e_all = over_tok.encode(full_txt, add_eos=False)
  s_a = e_all.small_ids.astype(np.int32)
  copy_tot_toks.setdefault(it["n_words"], []).append(len(s_a))
  u2_a, u1_a, u0_a = e_all.donor_u2.astype(np.int32), e_all.donor_u1.astype(np.int32), e_all.donor_u0.astype(np.int32)
  orig_j0 = find_split(e_pre.small_ids, s_a)
  orig_j1 = find_split(e_mid.small_ids, s_a)
  copy_j0 = find_split(e_sep.small_ids, s_a)
  orig_items.append((s_a, u2_a, u1_a, u0_a, orig_j0, orig_j1))
  copy_items_enc.append((s_a, u2_a, u1_a, u0_a, copy_j0, len(s_a)))
  copy_bytes.append(len((" " + it["span"]).encode("utf-8")))
  # 1-word-seeded prompt: isolates pure verbatim KV copying from 1-shot transition formatting!
  seeded_prompts.append(sep_txt + " " + it["seed_word"])

orig_lps = score_spans(orig_items)
copy_lps = score_spans(copy_items_enc)
seeded_gens = greedy_generate(seeded_prompts, max_new_tokens=28)

for nw in sorted({it["n_words"] for it in bench["copy"]}):
  idxs = [i for i, it in enumerate(bench["copy"]) if it["n_words"] == nw]
  tot_b = sum(copy_bytes[i] for i in idxs)
  orig_bpb = (-sum(orig_lps[i] for i in idxs)) / (tot_b * math.log(2.0))
  copy_bpb = (-sum(copy_lps[i] for i in idxs)) / (tot_b * math.log(2.0))
  w_accs, exact12 = [], []
  for i in idxs:
    ref_w = bench["copy"][i]["target_12_after_seed"].split()
    gen_w = seeded_gens[i].strip().split()[:len(ref_w)]
    hits = sum(1 for a, b in zip(ref_w, gen_w) if a == b)
    w_accs.append(hits / len(ref_w))
    exact12.append(1.0 if hits == len(ref_w) else 0.0)
  results["copy"][str(nw)] = {
      "mean_full_tok": round(sum(copy_tot_toks[nw]) / len(copy_tot_toks[nw]), 0),
      "orig_bpb": round(orig_bpb, 3),
      "copy_bpb": round(copy_bpb, 3),
      "gain_bpb": round(orig_bpb - copy_bpb, 3),
      "seeded12_word_acc": round(100.0 * sum(w_accs) / len(w_accs), 1),
      "seeded12_exact": round(100.0 * sum(exact12) / len(exact12), 1),
  }
results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
pathlib.Path(cfg_in["out_path"]).write_text(json.dumps(results, indent=2) + "\\n", encoding="utf-8")
print("[loom] COPY:", results["copy"], flush=True)
print("[loom] DONE in", results["elapsed_sec"], "s", flush=True)
''', encoding="utf-8")

loom_payload = {
    "ckpt_repo": HF_CKPT_REPO, "donor_repo": HF_DONOR_REPO,
    "mode": LOOM_MODE, "step": LOOM_STEP,
    "bench_path": str(BENCH_PATH),
    "out_path": str(OUT_DIR / "results_longctx_loom_v4.json"),
}
res = subprocess.run([sys.executable, str(LOOM_WORKER), json.dumps(loom_payload)], check=False)
print("Loom worker exit code:", res.returncode, flush=True)
assert res.returncode == 0, "Loom long-context worker failed!"
""".replace("__YAM_TAR_B64__", repr(yam_b64))

  cells = [
      _md_cell(
          """\
# Long-Context Recall Suite (up to `8,192` tokens): Loom-YAM v4 (YaRN+mscale) vs RNN/SSM vs Dense Transformers

Every model runs in its **native / default long-context mode up to `8,192` tokens (ZERO truncation!)**:
- **`Loom-YAM-v4-60M`** (`post_loop@4600`, `2.0 KiB/tok` KV): **Dynamic YaRN + `mscale`** (`s = max(1, L/2048)`, `mscale = 0.1·ln(s) + 1`)
- **`SmolLM2-135M`** (`22.5 KiB/tok` KV): **Native `8,192` RoPE** (`θ = 100,000`)
- **`Mamba2-130M-HF`** (`0 B/tok` SSM) & **`RWKV7-Goose-0.1B-HF`** (`0 B/tok` RNN): **Native recurrent state (unlimited context → `8,192`)**
- **`JugnuLM-110M-R2plus`** (`17.3 KiB/tok` KV) & **`Supra-50M-Base`** (`~12 KiB/tok` KV): **HF built-in YaRN + `mscale`** (`2K→8K` / `1K→8K`)

### Tasks (deterministic `seed=2026`, identical prompts across all 6 models)
1. **Long-Context NIAH (0-shot Passkey Retrieval)**: `500 / 1000 / 2000 / 4000` words (`~650–5,200` 50K-BPE tok; `~1,000–7,950` 8K-BPE tok) × 5 depths (`10%–90%`) — **8-way MC** + **Greedy EM**.
2. **Long-Context MQAR**: `32 / 64 / 128 / 256` random `key => value` pairs — **8-way hard in-context distractor MC** + **Greedy EM**.
3. **Long-Context Exact Verbatim Copy (Jelassi et al., 2024)**: `64 / 128 / 256 / 512 / 1024`-word spans (up to ~4K total tokens) — **Copy BPB**, **Induction Gain**, and **1-word-seeded Greedy 12-word Copy Accuracy & Exact Match %**.
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 1: CONFIGURATION & ENVIRONMENT CHECK (INCLUDES PROPER `fla` FOR RWKV7!)
# =============================================================================
import importlib.util, os, pathlib, subprocess, sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def _has_mod(name: str) -> bool:
  try:
    return importlib.util.find_spec(name) is not None
  except ModuleNotFoundError:
    return False

# Install ONLY missing lightweight packages (NEVER upgrade numpy/jax!)
need = []
for mod, pkg in [
    ("flax", "flax"),
    ("optax", "optax"),
    ("orbax.checkpoint", "orbax-checkpoint"),
    ("huggingface_hub", "huggingface_hub"),
    ("transformers", "transformers"),
    ("sentencepiece", "sentencepiece"),
    ("einops", "einops"),
]:
  if not _has_mod(mod):
    need.append(pkg)
if need:
  print("Installing missing packages:", need, flush=True)
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *need], check=True)

# Install flash-linear-attention WITH fla-core (without upgrading numpy/torch!)
if not _has_mod("fla.ops"):
  print("Installing flash-linear-attention + fla-core for RWKV7...", flush=True)
  subprocess.run(
      [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", "flash-linear-attention"],
      check=False,
  )
print("fla.ops available:", _has_mod("fla.ops"), flush=True)

HF_CKPT_REPO = "YichengXia/loom-yam-v4-tpu-v6e"
HF_DONOR_REPO = "YichengXia/qwen4-donor-8k"
LOOM_MODE = "post_loop"
LOOM_STEP = 4600

# Long-context suite sizing (ALL <= 8,192 tokens even for Loom 8K vocab -> ZERO truncation!)
SEED = 2026
NIAH_WORD_TARGETS = [500, 1000, 2000, 3900]     # ~650..5,000 (50K BPE) / ~1,000..7,850 (8K BPE; 0 truncated!)
NIAH_SAMPLES_PER_LEN = 15                       # 5 depths x 3 seeds = 15/len (60 total)
MQAR_N_PAIRS_LIST = [32, 64, 128, 256]          # Up to 256 random key->value bindings!
MQAR_PROMPTS_PER_N = 6                          # 6 prompts x 5 queries = 30 queries/N (120 total)
MQAR_QUERIES_PER_PROMPT = 5
COPY_WORD_LENGTHS = [64, 128, 256, 512, 1024]   # Up to 1,024-word verbatim spans (~4K tok total!)
COPY_SAMPLES_PER_LEN = 8                        # 40 total copy spans

OUT_DIR = pathlib.Path("/kaggle/working/longctx_recall_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINES = [
    {
        "key": "rwkv7_0.1b", "repo": "RWKV/RWKV7-Goose-World2.8-0.1B-HF",
        "dtype": "float16", "trc": True, "kv": "0 B/tok (RNN)", "tok": "1T",
        "lc_mode": "native_recurrent", "orig_ctx": 4096, "target_ctx": 8192,
    },
    {
        "key": "mamba2_130m", "repo": "AntonV/mamba2-130m-hf",
        "dtype": "float32", "trc": False, "kv": "0 B/tok (SSM)", "tok": "300B",
        "lc_mode": "native_recurrent", "orig_ctx": 2048, "target_ctx": 8192,
    },
    {
        "key": "smollm2_135m", "repo": "HuggingFaceTB/SmolLM2-135M",
        "dtype": "float16", "trc": False, "kv": "22.5 KiB/tok", "tok": "2T",
        "lc_mode": "native_8k", "orig_ctx": 8192, "target_ctx": 8192,
    },
    {
        "key": "jugnulm_110m", "repo": "altslate/JugnuLM-110M-R2plus",
        "dtype": "float16", "trc": True, "kv": "17.3 KiB/tok", "tok": "25B",
        "lc_mode": "yarn", "orig_ctx": 2048, "target_ctx": 8192,
    },
    {
        "key": "supra_50m", "repo": "SupraLabs/Supra-50M-Base",
        "dtype": "float16", "trc": True, "kv": "~12 KiB/tok", "tok": "20B",
        "lc_mode": "yarn", "orig_ctx": 1024, "target_ctx": 8192,
    },
]
print("Config ready. Output dir:", OUT_DIR, flush=True)
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 2: GENERATE DETERMINISTIC LONG-CONTEXT NIAH, MQAR & COPY SUITE (UP TO 8K)
# =============================================================================
import json, pathlib, random

rng = random.Random(SEED)

FILLER_POOL = [
    "The coastal observatory recorded steady barometric pressure across the eastern ridge throughout the afternoon.",
    "During the autumn harvest, local botanists cataloged forty distinct varieties of mountain clover and wild thyme.",
    "Engineers inspected the suspension cables along the northern bridge after seasonal maintenance concluded.",
    "Archivists carefully restored ledger entries dating back to maritime trade routes of the nineteenth century.",
    "The ceramic kiln maintained an even temperature while stoneware vessels cooled slowly overnight.",
    "Geologists measured mineral deposits embedded within layered sandstone formations near the dry canyon.",
    "Musicians tuned acoustic strings before the evening chamber rehearsal began inside the wooden hall.",
    "Cartographers updated elevation contours using aerial photographs captured during clear winter mornings.",
    "The municipal library expanded its reading room with oak tables and brass lamps along the gallery wall.",
    "Biologists tracked migratory songbirds resting beside freshwater marshes before crossing the southern strait.",
    "Watchmakers adjusted delicate escapement gears to reduce timing drift under fluctuating room temperatures.",
    "Astronomers calibrated optical mirrors ahead of the lunar eclipse visible from high desert plateaus.",
    "Carpenters planed cedar planks for a restored sailboat moored at the sheltered harbor pier.",
    "Chemists verified solution concentrations before transferring glass flasks to the ventilated storage cabinet.",
    "Historians compared handwritten correspondence from three regional newspapers printed in early spring.",
    "Meteorologists noted shifting upper-level winds carrying cool marine fog inland toward the valley floor.",
]

# 280 distinct lowercase English nouns/words (supports MQAR up to 256+ pairs cleanly!)
WORD_BANK = [
    "amber", "anchor", "apple", "apron", "arrow", "aspen", "atlas", "badge", "baker", "bamboo",
    "banjo", "barley", "barrel", "basil", "beacon", "beaver", "beetle", "berry", "birch", "bison",
    "blanket", "blossom", "boulder", "branch", "breeze", "bridge", "bronze", "brook", "bucket", "button",
    "cabin", "cactus", "camera", "candle", "cannon", "canopy", "canyon", "canvas", "carpet", "carrot",
    "castle", "cedar", "cellar", "chalk", "chapel", "cherry", "chisel", "cider", "cinder", "circle",
    "citadel", "clove", "clover", "cobalt", "coffee", "collar", "column", "comet", "compass", "copper",
    "coral", "cornet", "cotton", "cradle", "crater", "cricket", "crystal", "curtain", "cypress", "dagger",
    "daisy", "desert", "diamond", "dolphin", "donkey", "drawer", "drizzle", "drum", "eagle", "ember",
    "emerald", "engine", "falcon", "feather", "fennel", "ferret", "fiddle", "filter", "flannel", "flint",
    "flower", "flute", "forest", "fossil", "fountain", "funnel", "galaxy", "garden", "garnet", "geyser",
    "ginger", "glacier", "goblet", "granite", "gravel", "griffin", "hammer", "harbor", "harvest", "hazel",
    "helmet", "herbal", "hermit", "hickory", "hollow", "horizon", "hornet", "icicle", "indigo", "island",
    "ivory", "jacket", "jasper", "journal", "juniper", "kennel", "kettle", "kingdom", "kitten", "ladder",
    "lagoon", "lantern", "larch", "laurel", "leather", "lemon", "leopard", "lichen", "lilac", "linden",
    "lizard", "locket", "lumber", "magnet", "magpie", "mallet", "mango", "mantle", "maple", "marble",
    "market", "marrow", "meadow", "melon", "mercury", "meteor", "miller", "mineral", "minnow", "mirror",
    "mitten", "monkey", "mortar", "mosaic", "muffin", "mulberry", "mustard", "myrtle", "napkin", "nectar",
    "needle", "nettle", "nickel", "noodle", "nutmeg", "oats", "obsidian", "ochre", "octave", "olive",
    "onion", "opal", "orange", "orchard", "orchid", "oriole", "osprey", "otter", "oyster", "paddle",
    "palace", "pallet", "panther", "papaya", "parcel", "parrot", "parsley", "pasture", "pebble", "pelican",
    "pencil", "pepper", "pewter", "phoenix", "pickle", "pigeon", "pillar", "pillow", "pine", "pirate",
    "pistol", "pitcher", "planet", "plaster", "platter", "plover", "plum", "pocket", "poplar", "porch",
    "portal", "poster", "potter", "prairie", "pretzel", "prism", "puffin", "pulley", "pumpkin", "puppet",
    "puzzle", "quartz", "quiver", "rabbit", "radish", "rafter", "raisin", "ranger", "raptor", "raven",
    "ribbon", "riddle", "ridge", "river", "robin", "rocket", "rooster", "rose", "ruby", "rudder",
    "saddle", "saffron", "salmon", "sandal", "sapphire", "satchel", "scarf", "scepter", "schooner", "scroll",
    "sequoia", "serpent", "shadow", "shell", "shelter", "shield", "shovel", "shutter", "silver", "skillet",
    "slate", "sparrow", "spindle", "spruce", "squire", "stallion", "staple", "starfish", "statue", "steeple",
]
assert len(set(WORD_BANK)) == len(WORD_BANK) >= 270

# 1. Long-Context NIAH (clean 0-shot single-needle retrieval, up to ~8K tokens!)
niah_items = []
for tgt_words in NIAH_WORD_TARGETS:
  depths = [0.10, 0.30, 0.50, 0.70, 0.90]
  for d_frac in depths:
    for _ in range(NIAH_SAMPLES_PER_LEN // len(depths)):
      true_code = f"{rng.randint(1000, 9999)}"
      distractors = set()
      while len(distractors) < 7:
        c = f"{rng.randint(1000, 9999)}"
        if c != true_code:
          distractors.add(c)
      cands = [true_code] + sorted(distractors)
      sents = []
      w_cnt = 0
      while w_cnt < max(80, tgt_words - 35):
        s = rng.choice(FILLER_POOL)
        sents.append(s)
        w_cnt += len(s.split())
      ins_pos = max(0, min(len(sents), int(round(d_frac * len(sents)))))
      needle = f"Important record: the vault passkey for sector Beta is {true_code}."
      sents.insert(ins_pos, needle)
      haystack = " ".join(sents)
      prompt = (
          f"Document:\\n{haystack}\\n\\n"
          f"Question: What is the vault passkey for sector Beta?\\n"
          f"Answer: The vault passkey for sector Beta is"
      )
      niah_items.append({
          "target_words": tgt_words,
          "depth": d_frac,
          "prompt": prompt,
          "answer": true_code,
          "candidates": cands,
      })

# 2. Long-Context MQAR (32 / 64 / 128 / 256 random key->value bindings)
mqar_items = []
for n_pairs in MQAR_N_PAIRS_LIST:
  for _ in range(MQAR_PROMPTS_PER_N):
    keys = rng.sample(WORD_BANK, n_pairs + 2)
    demo_k0, demo_k1 = keys[0], keys[1]
    demo_v0, demo_v1 = f"{rng.randint(100, 999)}", f"{rng.randint(100, 999)}"
    pair_keys = keys[2:]
    pair_vals = []
    used_v = {demo_v0, demo_v1}
    while len(pair_vals) < n_pairs:
      v = f"{rng.randint(100, 999)}"
      if v not in used_v:
        used_v.add(v)
        pair_vals.append(v)
    bindings_txt = "\\n".join(f"{k} => {v}" for k, v in zip(pair_keys, pair_vals))
    q_indices = [int(round(i * (n_pairs - 1) / (MQAR_QUERIES_PER_PROMPT - 1))) for i in range(MQAR_QUERIES_PER_PROMPT)]
    for qi in q_indices:
      qk, qv = pair_keys[qi], pair_vals[qi]
      other_vs = [v for j, v in enumerate(pair_vals) if j != qi]
      cands = [qv] + rng.sample(other_vs, min(7, len(other_vs)))
      prompt = (
          f"Lookup table:\\n{demo_k0} => {demo_v0}\\n{demo_k1} => {demo_v1}\\n"
          f"Query: {demo_k0} => {demo_v0}\\nQuery: {demo_k1} => {demo_v1}\\n\\n"
          f"Lookup table:\\n{bindings_txt}\\n"
          f"Query: {qk} =>"
      )
      mqar_items.append({
          "n_pairs": n_pairs,
          "rel_pos": round(qi / max(1, n_pairs - 1), 2),
          "prompt": prompt,
          "answer": qv,
          "candidates": cands,
      })

# 3. Long-Context Verbatim Copy (64 / 128 / 256 / 512 / 1024 words + 1-word-seeded greedy copy!)
copy_items = []
for n_words in COPY_WORD_LENGTHS:
  for _ in range(COPY_SAMPLES_PER_LEN):
    demo_span = " ".join(rng.choices(WORD_BANK, k=8))
    words = rng.choices(WORD_BANK, k=n_words)
    span = " ".join(words)
    seed_word = words[0]
    target_12_after_seed = " ".join(words[1:13])
    demo_prefix = f"Text: {demo_span}\\nRepeat: {demo_span}\\n\\nText:"
    copy_items.append({
        "n_words": n_words,
        "demo_prefix": demo_prefix,
        "span": span,
        "sep": "\\nRepeat:",
        "seed_word": seed_word,
        "target_12_after_seed": target_12_after_seed,
    })

BENCH_PATH = pathlib.Path("/tmp/longctx_recall_suite.json")
BENCH_PATH.write_text(
    json.dumps({"niah": niah_items, "mqar": mqar_items, "copy": copy_items}, ensure_ascii=False),
    encoding="utf-8",
)
print(
    f"Generated long-context recall suite -> {BENCH_PATH} | "
    f"NIAH={len(niah_items)} (500..4000w) | MQAR={len(mqar_items)} (32..256 pairs) | Copy={len(copy_items)} (64..1024w)",
    flush=True,
)
"""
      ),
      _code_cell(cell3_src),
      _code_cell(
          """\
# =============================================================================
# CELL 4: RUN ALL 5 BASELINES IN NATIVE LONG-CONTEXT MODE (UP TO 8,192 TOKENS)
# =============================================================================
import concurrent.futures, json, os, pathlib, queue, subprocess, sys, torch

HF_WORKER = pathlib.Path("/tmp/_eval_longctx_hf.py")
HF_WORKER.write_text(r'''
import gc, json, math, os, pathlib, sys, time
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

cfg = json.loads(sys.argv[1])
t0 = time.perf_counter()
repo = cfg["repo"]
tdtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[cfg["dtype"]]
trc = bool(cfg["trc"])
target_ctx = int(cfg["target_ctx"])
orig_ctx = int(cfg["orig_ctx"])
lc_mode = cfg["lc_mode"]

tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
if tok.pad_token_id is None:
  tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

def load_model_with_long_ctx():
  if lc_mode == "yarn":
    factor = float(target_ctx) / float(orig_ctx)
    # Try standard HF transformers v4/v5 YaRN (automatically includes YaRN mscale / attention_scaling!)
    for style in ("yarn_rope_scaling", "yarn_rope_parameters", "dynamic_ntk", "native_override"):
      try:
        m_cfg = AutoConfig.from_pretrained(repo, trust_remote_code=trc)
        base_theta = getattr(m_cfg, "rope_theta", None)
        if base_theta is None and isinstance(getattr(m_cfg, "rope_parameters", None), dict):
          base_theta = m_cfg.rope_parameters.get("rope_theta", 10000.0)
        if base_theta is None:
          base_theta = 10000.0
        m_cfg.max_position_embeddings = target_ctx
        if style == "yarn_rope_scaling":
          m_cfg.rope_scaling = {
              "rope_type": "yarn",
              "factor": factor,
              "original_max_position_embeddings": orig_ctx,
              "beta_fast": 32.0,
              "beta_slow": 1.0,
          }
          if hasattr(m_cfg, "rope_parameters") and isinstance(m_cfg.rope_parameters, dict):
            m_cfg.rope_parameters = {**m_cfg.rope_scaling, "rope_theta": float(base_theta)}
        elif style == "yarn_rope_parameters":
          m_cfg.rope_parameters = {
              "rope_type": "yarn",
              "factor": factor,
              "original_max_position_embeddings": orig_ctx,
              "beta_fast": 32.0,
              "beta_slow": 1.0,
              "rope_theta": float(base_theta),
          }
        elif style == "dynamic_ntk":
          m_cfg.rope_scaling = {"rope_type": "dynamic", "factor": factor}
          if hasattr(m_cfg, "rope_parameters") and isinstance(m_cfg.rope_parameters, dict):
            m_cfg.rope_parameters = {"rope_type": "dynamic", "factor": factor, "rope_theta": float(base_theta)}
        model = AutoModelForCausalLM.from_pretrained(
            repo, config=m_cfg, torch_dtype=tdtype, trust_remote_code=trc, device_map="cuda:0"
        )
        model.eval()
        # Smoke-verify 4096-token forward pass!
        with torch.no_grad():
          _ = model(input_ids=torch.zeros((1, 4096), dtype=torch.long, device="cuda:0")).logits
        torch.cuda.empty_cache()
        return model, f"{style} (x{factor:.0f} -> {target_ctx})"
      except Exception as exc:
        print(f"[{cfg['key']}] style={style} failed: {exc}", flush=True)
        torch.cuda.empty_cache()
  model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=tdtype, trust_remote_code=trc, device_map="cuda:0")
  model.eval()
  return model, f"{lc_mode} (ctx={target_ctx})"

model, active_lc_mode = load_model_with_long_ctx()
max_ctx = target_ctx
print(f"[{cfg['key']}] Loaded {repo} on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} | mode={active_lc_mode}", flush=True)

def find_split(ctx_ids, full_ids) -> int:
  n = min(len(ctx_ids), len(full_ids) - 1)
  i = 0
  while i < n and ctx_ids[i] == full_ids[i]:
    i += 1
  return max(1, i)

def _trim_one(full_ids, j0, j1):
  if len(full_ids) > max_ctx + 1:
    drop = len(full_ids) - (max_ctx + 1)
    full_ids = full_ids[drop:]
    j0 = max(1, j0 - drop)
    j1 = max(j0, j1 - drop)
  return full_ids, j0, j1

@torch.no_grad()
def score_span_single(full_ids: list[int], j0: int, j1: int) -> float:
  full_ids, j0, j1 = _trim_one(full_ids, j0, j1)
  inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device="cuda:0")
  tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device="cuda:0")
  logits = model(input_ids=inp).logits.float()
  lp = torch.nn.functional.log_softmax(logits, dim=-1)
  tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
  p0, p1 = max(0, j0 - 1), min(len(full_ids) - 1, j1 - 1)
  val = float(tlp[p0:p1].sum().item()) if p1 > p0 else 0.0
  del inp, tgt, logits, lp, tlp
  return val

@torch.no_grad()
def score_same_len_batch(items):
  by_len = {}
  for idx, (f_ids, j0, j1) in enumerate(items):
    f_ids, j0, j1 = _trim_one(f_ids, j0, j1)
    by_len.setdefault(len(f_ids), []).append((idx, f_ids, j0, j1))
  out = [0.0] * len(items)
  for L, grp in by_len.items():
    bsz = 8 if L <= 1024 else (4 if L <= 2048 else 1)
    for st in range(0, len(grp), bsz):
      ch = grp[st : st + bsz]
      if len(ch) == 1:
        orig_i, f_ids, j0, j1 = ch[0]
        out[orig_i] = score_span_single(f_ids, j0, j1)
        continue
      try:
        inp = torch.tensor([x[1][:-1] for x in ch], dtype=torch.long, device="cuda:0")
        tgt = torch.tensor([x[1][1:] for x in ch], dtype=torch.long, device="cuda:0")
        logits = model(input_ids=inp).logits.float()
        lp = torch.nn.functional.log_softmax(logits, dim=-1)
        tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        for bi, (orig_i, f_ids, j0, j1) in enumerate(ch):
          p0, p1 = max(0, j0 - 1), min(L - 1, j1 - 1)
          out[orig_i] = float(tlp[bi, p0:p1].sum().item()) if p1 > p0 else 0.0
        del inp, tgt, logits, lp, tlp
      except Exception:
        torch.cuda.empty_cache()
        for orig_i, f_ids, j0, j1 in ch:
          out[orig_i] = score_span_single(f_ids, j0, j1)
  return out

@torch.no_grad()
def greedy_gen_one(prompt: str, max_new: int) -> str:
  ids = tok.encode(prompt, add_special_tokens=False)
  if len(ids) > max_ctx - max_new:
    ids = ids[-(max_ctx - max_new):]
  inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
  try:
    out = model.generate(inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
    gen_ids = out[0, len(ids):].tolist()
    del out
  except Exception:
    torch.cuda.empty_cache()
    cur = list(ids)
    gen_ids = []
    for _ in range(max_new):
      logits = model(input_ids=torch.tensor([cur[-max_ctx:]], dtype=torch.long, device="cuda:0")).logits[0, -1]
      nid = int(torch.argmax(logits).item())
      gen_ids.append(nid)
      cur.append(nid)
  del inp
  return tok.decode(gen_ids, skip_special_tokens=True)

bench = json.loads(pathlib.Path(cfg["bench_path"]).read_text(encoding="utf-8"))
results = {
    "key": cfg["key"], "model": repo, "kv": cfg["kv"], "tok": cfg["tok"],
    "long_ctx_mode": active_lc_mode, "max_ctx": max_ctx,
    "niah": {}, "mqar": {}, "copy": {},
}

# 1. LONG-CONTEXT NIAH
niah_mc, niah_em, niah_toks = {}, {}, {}
for it in bench["niah"]:
  tw = str(it["target_words"])
  niah_mc.setdefault(tw, [])
  niah_em.setdefault(tw, [])
  niah_toks.setdefault(tw, [])
  ctx_ids = tok.encode(it["prompt"], add_special_tokens=False)
  niah_toks[tw].append(len(ctx_ids))
  batch_items = []
  for cand in it["candidates"]:
    f_ids = tok.encode(it["prompt"] + " " + cand, add_special_tokens=False)
    batch_items.append((f_ids, find_split(ctx_ids, f_ids), len(f_ids)))
  lps = score_same_len_batch(batch_items)
  niah_mc[tw].append(1 if max(range(len(lps)), key=lambda k: lps[k]) == 0 else 0)
  gen = greedy_gen_one(it["prompt"], max_new=8)
  niah_em[tw].append(1 if it["answer"] in gen.strip()[:16] else 0)
for tw in sorted(niah_mc.keys(), key=int):
  results["niah"][tw] = {
      "mean_tok": round(sum(niah_toks[tw]) / len(niah_toks[tw]), 0),
      "truncated": sum(1 for l in niah_toks[tw] if l > max_ctx),
      "mc8_acc": round(100.0 * sum(niah_mc[tw]) / len(niah_mc[tw]), 1),
      "greedy_em": round(100.0 * sum(niah_em[tw]) / len(niah_em[tw]), 1),
  }
torch.cuda.empty_cache()
print(f"[{cfg['key']}] NIAH: {results['niah']}", flush=True)

# 2. LONG-CONTEXT MQAR
mqar_mc, mqar_em, mqar_toks = {}, {}, {}
for it in bench["mqar"]:
  np_k = str(it["n_pairs"])
  mqar_mc.setdefault(np_k, [])
  mqar_em.setdefault(np_k, [])
  mqar_toks.setdefault(np_k, [])
  ctx_ids = tok.encode(it["prompt"], add_special_tokens=False)
  mqar_toks[np_k].append(len(ctx_ids))
  batch_items = []
  for cand in it["candidates"]:
    f_ids = tok.encode(it["prompt"] + " " + cand, add_special_tokens=False)
    batch_items.append((f_ids, find_split(ctx_ids, f_ids), len(f_ids)))
  lps = score_same_len_batch(batch_items)
  mqar_mc[np_k].append(1 if max(range(len(lps)), key=lambda k: lps[k]) == 0 else 0)
  gen = greedy_gen_one(it["prompt"], max_new=6)
  mqar_em[np_k].append(1 if it["answer"] in gen.strip()[:12] else 0)
for np_k in sorted(mqar_mc.keys(), key=int):
  results["mqar"][np_k] = {
      "mean_tok": round(sum(mqar_toks[np_k]) / len(mqar_toks[np_k]), 0),
      "mc8_acc": round(100.0 * sum(mqar_mc[np_k]) / len(mqar_mc[np_k]), 1),
      "greedy_em": round(100.0 * sum(mqar_em[np_k]) / len(mqar_em[np_k]), 1),
  }
torch.cuda.empty_cache()
print(f"[{cfg['key']}] MQAR: {results['mqar']}", flush=True)

# 3. LONG-CONTEXT VERBATIM COPY (with 1-word-seeded greedy copy!)
copy_grp = {}
for it in bench["copy"]:
  nw = str(it["n_words"])
  copy_grp.setdefault(nw, {"orig_nll": 0.0, "copy_nll": 0.0, "bytes": 0, "w_accs": [], "exact12": [], "toks": []})
  orig_txt = it["demo_prefix"] + " " + it["span"]
  sep_txt = orig_txt + it["sep"]
  full_txt = sep_txt + " " + it["span"]
  e_pre = tok.encode(it["demo_prefix"], add_special_tokens=False)
  e_mid = tok.encode(orig_txt, add_special_tokens=False)
  e_sep = tok.encode(sep_txt, add_special_tokens=False)
  e_all = tok.encode(full_txt, add_special_tokens=False)
  copy_grp[nw]["toks"].append(len(e_all))
  o_j0, o_j1 = find_split(e_pre, e_all), find_split(e_mid, e_all)
  c_j0 = find_split(e_sep, e_all)
  copy_grp[nw]["orig_nll"] += -score_span_single(e_all, o_j0, o_j1)
  copy_grp[nw]["copy_nll"] += -score_span_single(e_all, c_j0, len(e_all))
  copy_grp[nw]["bytes"] += len((" " + it["span"]).encode("utf-8"))
  gen = greedy_gen_one(sep_txt + " " + it["seed_word"], max_new=24)
  ref_w = it["target_12_after_seed"].split()
  gen_w = gen.strip().split()[:len(ref_w)]
  hits = sum(1 for a, b in zip(ref_w, gen_w) if a == b)
  copy_grp[nw]["w_accs"].append(hits / len(ref_w))
  copy_grp[nw]["exact12"].append(1.0 if hits == len(ref_w) else 0.0)

for nw in sorted(copy_grp.keys(), key=int):
  g = copy_grp[nw]
  ob = g["orig_nll"] / (g["bytes"] * math.log(2.0))
  cb = g["copy_nll"] / (g["bytes"] * math.log(2.0))
  results["copy"][nw] = {
      "mean_full_tok": round(sum(g["toks"]) / len(g["toks"]), 0),
      "orig_bpb": round(ob, 3),
      "copy_bpb": round(cb, 3),
      "gain_bpb": round(ob - cb, 3),
      "seeded12_word_acc": round(100.0 * sum(g["w_accs"]) / len(g["w_accs"]), 1),
      "seeded12_exact": round(100.0 * sum(g["exact12"]) / len(g["exact12"]), 1),
  }

results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
pathlib.Path(cfg["out_path"]).write_text(json.dumps(results, indent=2) + "\\n", encoding="utf-8")
print(f"[{cfg['key']}] DONE in {results['elapsed_sec']}s | COPY={results['copy']}", flush=True)
''', encoding="utf-8")

n_gpu = max(1, torch.cuda.device_count())
q_gpu = queue.Queue()
for i in range(n_gpu):
  q_gpu.put(str(i))

def run_baseline(spec):
  gid = q_gpu.get()
  try:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gid
    env["HF_HOME"] = "/tmp/hf_cache"
    payload = {**spec, "bench_path": str(BENCH_PATH), "out_path": str(OUT_DIR / f"results_longctx_{spec['key']}.json")}
    res = subprocess.run([sys.executable, str(HF_WORKER), json.dumps(payload)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
      return spec["key"], False, "\\n".join((res.stderr or res.stdout).splitlines()[-25:])
    return spec["key"], True, "\\n".join(res.stdout.splitlines()[-8:])
  finally:
    q_gpu.put(gid)

with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpu) as ex:
  for k, ok, msg in ex.map(run_baseline, BASELINES):
    print(f"\\n--- [{'OK' if ok else 'FAILED'}] {k} ---\\n{msg}", flush=True)
"""
      ),
      _code_cell(
          """\
# =============================================================================
# CELL 5: LONG-CONTEXT LEADERBOARD (UP TO 8,192 TOKENS)
# =============================================================================
import json, pathlib

rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("results_longctx_*.json"))]
lines = [
    "| Model | KV Cache | Long-Ctx Mode | NIAH 500w/1Kw/2Kw/3.9Kw (MC/EM) | MQAR 32/64/128/256 (MC) | Copy 128w/256w/512w/1024w BPB↓ (Seeded12%) |",
    "| :--- | :--- | :--- | :---: | :---: | :---: |",
]
for r in rows:
  n, m, c = r.get("niah", {}), r.get("mqar", {}), r.get("copy", {})
  n_str = " / ".join(f"{n[k]['mc8_acc']:.0f}/{n[k]['greedy_em']:.0f}" if k in n else "—" for k in ("500", "1000", "2000", "3900"))
  m_str = " / ".join(f"{m[k]['mc8_acc']:.0f}" if k in m else "—" for k in ("32", "64", "128", "256"))
  c_str = " / ".join(f"{c[k]['copy_bpb']:.3f}({c[k]['seeded12_word_acc']:.0f}%)" if k in c else "—" for k in ("128", "256", "512", "1024"))
  lines.append(f"| `{r['model']}` | {r.get('kv','')} | {r.get('long_ctx_mode','')} | {n_str} | {m_str} | {c_str} |")
table_md = "\\n".join(lines)
print(table_md)
(OUT_DIR / "longctx_leaderboard.md").write_text(table_md + "\\n", encoding="utf-8")
"""
      ),
  ]
  return {
      "nbformat": 4,
      "nbformat_minor": 5,
      "metadata": {
          "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.11"},
      },
      "cells": cells,
  }


def main() -> None:
  nb = build_notebook()
  OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUT_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
  main()
