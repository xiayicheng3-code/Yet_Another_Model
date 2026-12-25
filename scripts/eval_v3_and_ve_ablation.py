#!/usr/bin/env python3
"""Fast, progress-streaming evaluation of:
  1. `Chunkwise-Recurrent-Transformer-76M` (Loom-YAM v3 `post_loop`, NO VE, 164M tok) with YaRN+mscale
  2. `Loom-YAM-v4-60M` mechanistic VE knockouts (`VE_CODA_OFF` & `VE_ALL_OFF`)
on the EXACT SAME deterministic seed=2026 8K Long-Context NIAH + MQAR + Verbatim Copy suite!

Key speedups (~20x faster on T4):
  - Caches `(de, e23)` for every prompt prefix (gathers NF4 Engram from disk ONCE per prompt,
    not 8x across MC candidates or 26x across greedy decode steps!).
  - Uses T4 FP16 autocast for v3 GEMMs (norms/Mamba3/softmax remain FP32 inside v3 model.py).
  - Streams progress after every single length bucket.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

ROOT = Path("/content/v3_ve_work")
sys.path.insert(0, str(ROOT / "release" / "loom_yam_v4"))
from over_tokenizer import ByteLevelBPE, OverTokenizer, OverTokenizerStreamState
from donor_runtime import DiskDonorRuntime
from modeling_loom_yam_v4 import LoomYAMv4ForCausalLM, compute_rope_inv_freq, yarn_mscale


def build_suite() -> dict:
  rng = random.Random(2026)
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
  niah_items = []
  for tgt_words in [500, 1000, 2000, 3900]:
    for d_frac in [0.10, 0.30, 0.50, 0.70, 0.90]:
      for _ in range(3):
        true_code = f"{rng.randint(1000, 9999)}"
        distractors = set()
        while len(distractors) < 7:
          c = f"{rng.randint(1000, 9999)}"
          if c != true_code:
            distractors.add(c)
        cands = [true_code] + sorted(distractors)
        sents, w_cnt = [], 0
        while w_cnt < max(80, tgt_words - 35):
          s = rng.choice(FILLER_POOL)
          sents.append(s)
          w_cnt += len(s.split())
        ins_pos = max(0, min(len(sents), int(round(d_frac * len(sents)))))
        sents.insert(ins_pos, f"Important record: the vault passkey for sector Beta is {true_code}.")
        prompt = (
            f"Document:\n{' '.join(sents)}\n\n"
            f"Question: What is the vault passkey for sector Beta?\n"
            f"Answer: The vault passkey for sector Beta is"
        )
        niah_items.append({"target_words": tgt_words, "depth": d_frac, "prompt": prompt, "answer": true_code, "candidates": cands})

  mqar_items = []
  for n_pairs in [32, 64, 128, 256]:
    for _ in range(6):
      keys = rng.sample(WORD_BANK, n_pairs + 2)
      dk0, dk1 = keys[0], keys[1]
      dv0, dv1 = f"{rng.randint(100, 999)}", f"{rng.randint(100, 999)}"
      p_keys, p_vals, used_v = keys[2:], [], {dv0, dv1}
      while len(p_vals) < n_pairs:
        v = f"{rng.randint(100, 999)}"
        if v not in used_v:
          used_v.add(v)
          p_vals.append(v)
      btxt = "\n".join(f"{k} => {v}" for k, v in zip(p_keys, p_vals))
      for qi in [int(round(i * (n_pairs - 1) / 4)) for i in range(5)]:
        qk, qv = p_keys[qi], p_vals[qi]
        other_vs = [v for j, v in enumerate(p_vals) if j != qi]
        cands = [qv] + rng.sample(other_vs, min(7, len(other_vs)))
        prompt = (
            f"Lookup table:\n{dk0} => {dv0}\n{dk1} => {dv1}\n"
            f"Query: {dk0} => {dv0}\nQuery: {dk1} => {dv1}\n\n"
            f"Lookup table:\n{btxt}\n"
            f"Query: {qk} =>"
        )
        mqar_items.append({"n_pairs": n_pairs, "prompt": prompt, "answer": qv, "candidates": cands})

  copy_items = []
  for n_words in [64, 128, 256, 512, 1024]:
    for _ in range(8):
      demo_span = " ".join(rng.choices(WORD_BANK, k=8))
      words = rng.choices(WORD_BANK, k=n_words)
      span = " ".join(words)
      copy_items.append({
          "n_words": n_words,
          "demo_prefix": f"Text: {demo_span}\nRepeat: {demo_span}\n\nText:",
          "span": span,
          "sep": "\nRepeat:",
          "seed_word": words[0],
          "target_12_after_seed": " ".join(words[1:13]),
      })
  return {"niah": niah_items, "mqar": mqar_items, "copy": copy_items}


def find_split(ctx_ids, full_ids) -> int:
  n = min(len(ctx_ids), len(full_ids) - 1)
  i = 0
  while i < n and int(ctx_ids[i]) == int(full_ids[i]):
    i += 1
  return max(1, i)


def eval_v3_arm(arm: str, suite: dict, donor_8k: DiskDonorRuntime) -> dict:
  t0 = time.perf_counter()
  v3_repo = Path("/tmp/Chunkwise_Recurrent_Transformer")
  if not v3_repo.is_dir():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/xiayicheng3-code/Chunkwise_Recurrent_Transformer.git", str(v3_repo)], check=True)
  if str(v3_repo) not in sys.path:
    sys.path.insert(0, str(v3_repo))

  import yam_v3_cuda.model as v3m

  hf_v3 = "YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B"
  cfg_p = hf_hub_download(hf_v3, f"{arm}/config.json")
  sf_p = hf_hub_download(hf_v3, f"{arm}/model.safetensors")
  tok16_p = hf_hub_download(hf_v3, "tokenizer/qwen4_subset_16k.json")

  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_8k.donor_dir / donor_8k.manifest["donor_tokenizer_file"])
  over_tok_16k = OverTokenizer.load_with_donor(tok16_p, donor_bpe)
  eos_id = int(over_tok_16k.small_eos_id or 256)

  raw_cfg = json.loads(Path(cfg_p).read_text())
  valid_f = set(v3m.LoomYAMv3CUDAConfig.__dataclass_fields__.keys())
  cfg_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw_cfg.items() if k in valid_f}
  cfg_kw["grad_checkpoint_blocks"] = False
  v3_cfg = v3m.LoomYAMv3CUDAConfig(**cfg_kw)
  model = v3m.LoomYAMv3CUDAModel(v3_cfg).cuda().float()
  sd = load_file(sf_p)
  missing, _ = model.load_state_dict(sd, strict=False)
  assert len(missing) == 0, f"Missing keys: {missing[:5]}"
  model.eval()
  print(f"[v3-{arm}] Loaded cleanly in {time.perf_counter()-t0:.1f}s", flush=True)

  _cur_yarn_factor = [1.0]

  def _yarn_partial_rope(x, positions, rope_fraction=0.25, theta=10_000.0):
    yf = _cur_yarn_factor[0]
    head_dim = x.shape[-1]
    rot_dim = int(head_dim * rope_fraction)
    if rot_dim == 0:
      return x * yarn_mscale(yf, 1.0)
    half = rot_dim // 2
    inv_freq = compute_rope_inv_freq(rot_dim, theta=theta, yarn_factor=yf, orig_max_pos=2048, beta_fast=32.0, beta_slow=1.0, device=x.device)
    angles = positions.float().unsqueeze(-1) * inv_freq
    while angles.ndim < x.ndim:
      angles = angles.unsqueeze(-2)
    cos, sin = torch.cos(angles), torch.sin(angles)
    x_rot = x[..., :rot_dim].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    y_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
    out = y_rot if rot_dim == head_dim else torch.cat([y_rot, x[..., rot_dim:]], dim=-1)
    ms = yarn_mscale(yf, 1.0)
    return out * ms if ms != 1.0 else out

  v3m.apply_partial_rope = _yarn_partial_rope

  def encode_16k(txt: str):
    seq = over_tok_16k.encode(txt, add_eos=False)
    de, e23 = donor_8k.gather_tensors(seq.donor_u2, seq.donor_u1, seq.donor_u0)
    return seq.small_ids.astype(np.int64), de, e23

  @torch.no_grad()
  def forward_batch_padded(ids_list, de_list, e23_list) -> torch.Tensor:
    B = len(ids_list)
    max_L = max(len(a) for a in ids_list)
    p_len = max(256, ((max_L + 255) // 256) * 256)
    _cur_yarn_factor[0] = max(1.0, float(p_len) / 2048.0)
    model.cfg = v3m.LoomYAMv3CUDAConfig(**{**cfg_kw, "seq_len": p_len})
    x = np.full((B, p_len), eos_id, dtype=np.int64)
    de = np.zeros((B, p_len, 2048), dtype=np.float32)
    e23 = np.zeros((B, p_len, 2048), dtype=np.float32)
    for bi in range(B):
      L = len(ids_list[bi])
      x[bi, :L] = ids_list[bi]
      de[bi, :L] = de_list[bi]
      e23[bi, :L] = e23_list[bi]
    with torch.amp.autocast("cuda", dtype=torch.float16):
      logits = model(
          torch.from_numpy(x).cuda(),
          targets=None,
          engram_23=torch.from_numpy(e23).cuda(),
          donor_embed=torch.from_numpy(de).cuda(),
      )
    return logits.float()  # [B, p_len, V]

  @torch.no_grad()
  def greedy_gen_cached(prompt: str, max_new: int) -> str:
    # Gather prompt NF4 Engram ONCE, then stream 1 token at a time!
    p_ids, p_de, p_e23 = encode_16k(prompt)
    st = OverTokenizerStreamState(over_tok_16k)
    for tid in p_ids:
      st.push_small_id(int(tid))
    ids_cur = list(p_ids)
    de_parts = [p_de]
    e23_parts = [p_e23]
    gen_ids = []
    for _ in range(max_new):
      de_all = np.concatenate(de_parts, axis=0)
      e23_all = np.concatenate(e23_parts, axis=0)
      logits = forward_batch_padded([np.asarray(ids_cur, dtype=np.int64)], [de_all], [e23_all])
      nid = int(torch.argmax(logits[0, len(ids_cur) - 1]).item())
      if nid == eos_id:
        break
      gen_ids.append(nid)
      ids_cur.append(nid)
      u2, u1, u0 = st.push_small_id(nid)
      d1, e1 = donor_8k.gather_tensors(np.array([u2]), np.array([u1]), np.array([u0]))
      de_parts.append(d1)
      e23_parts.append(e1)
    return over_tok_16k.small_bpe.decode_ids(gen_ids)

  @torch.no_grad()
  def score_cands_cached(prompt: str, cands: list[str]) -> list[float]:
    # Gather prompt prefix ONCE, gather only the 2-4 suffix tokens per candidate!
    p_seq = over_tok_16k.encode(prompt, add_eos=False)
    p_ids = p_seq.small_ids.astype(np.int64)
    p_de, p_e23 = donor_8k.gather_tensors(p_seq.donor_u2, p_seq.donor_u1, p_seq.donor_u0)
    ids_b, de_b, e23_b, splits, lens = [], [], [], [], []
    for c in cands:
      f_seq = over_tok_16k.encode(prompt + " " + c, add_eos=False)
      f_ids = f_seq.small_ids.astype(np.int64)
      j0 = find_split(p_ids, f_ids)
      # Only gather suffix tokens [j0:] from disk!
      s_de, s_e23 = donor_8k.gather_tensors(f_seq.donor_u2[j0:], f_seq.donor_u1[j0:], f_seq.donor_u0[j0:])
      f_de = np.concatenate([p_de[:j0], s_de], axis=0)
      f_e23 = np.concatenate([p_e23[:j0], s_e23], axis=0)
      ids_b.append(f_ids[:-1]); de_b.append(f_de[:-1]); e23_b.append(f_e23[:-1])
      splits.append((j0, f_ids[1:]))
      lens.append(len(f_ids) - 1)
    # Run in mini-batches (4 for <=1536, 1 for >1536)
    bsz = 4 if max(lens) <= 1536 else 1
    out = []
    for s0 in range(0, len(cands), bsz):
      logits = forward_batch_padded(ids_b[s0 : s0 + bsz], de_b[s0 : s0 + bsz], e23_b[s0 : s0 + bsz])
      for bi in range(logits.shape[0]):
        idx = s0 + bi
        L = lens[idx]
        j0, tgt_np = splits[idx]
        lp = torch.log_softmax(logits[bi, :L], dim=-1)
        tgt = torch.from_numpy(tgt_np).cuda()
        tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        p0 = max(0, j0 - 1)
        out.append(float(tlp[p0:].sum().item()))
      del logits
    return out

  res = {
      "model": f"Chunkwise-Recurrent-76M (v3 {arm}, NO VE, 164M tok)",
      "kv": "3.0 KiB/tok (1.5 FP8)",
      "tok": "164M",
      "long_ctx_mode": "YaRN+mscale (dynamic 2K->8K)",
      "copy": {}, "niah": {}, "mqar": {},
  }

  # 1. VERBATIM COPY (all 40 spans for exact Copy BPB + seeded greedy!)
  for nw in [64, 128, 256, 512, 1024]:
    t_b = time.perf_counter()
    items = [it for it in suite["copy"] if it["n_words"] == nw]
    orig_nll, copy_nll, tot_b, w_accs, exact12, toks = 0.0, 0.0, 0, [], [], []
    for it in items:
      orig_txt = it["demo_prefix"] + " " + it["span"]
      sep_txt = orig_txt + it["sep"]
      full_txt = sep_txt + " " + it["span"]
      e_pre = over_tok_16k.encode(it["demo_prefix"], add_eos=False).small_ids
      e_mid = over_tok_16k.encode(orig_txt, add_eos=False).small_ids
      e_sep = over_tok_16k.encode(sep_txt, add_eos=False).small_ids
      ids_all, de_all, e23_all = encode_16k(full_txt)
      toks.append(len(ids_all))
      logits = forward_batch_padded([ids_all[:-1]], [de_all[:-1]], [e23_all[:-1]])[0, : len(ids_all) - 1]
      lp = torch.log_softmax(logits, dim=-1)
      tgt = torch.from_numpy(ids_all[1:]).cuda()
      tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
      o0, o1, c0 = find_split(e_pre, ids_all), find_split(e_mid, ids_all), find_split(e_sep, ids_all)
      orig_nll += float(-tlp[max(0, o0 - 1) : min(len(ids_all) - 1, o1 - 1)].sum().item())
      copy_nll += float(-tlp[max(0, c0 - 1) :].sum().item())
      tot_b += len((" " + it["span"]).encode("utf-8"))
      del logits, lp, tlp
      gen = greedy_gen_cached(sep_txt + " " + it["seed_word"], max_new=22)
      ref_w = it["target_12_after_seed"].split()
      gen_w = gen.strip().split()[:len(ref_w)]
      hits = sum(1 for a, b in zip(ref_w, gen_w) if a == b)
      w_accs.append(hits / len(ref_w))
      exact12.append(1.0 if hits == len(ref_w) else 0.0)
    ob = orig_nll / (tot_b * math.log(2.0))
    cb = copy_nll / (tot_b * math.log(2.0))
    res["copy"][str(nw)] = {
        "mean_full_tok": round(sum(toks) / len(toks), 0),
        "orig_bpb": round(ob, 3), "copy_bpb": round(cb, 3), "gain_bpb": round(ob - cb, 3),
        "seeded12_word_acc": round(100.0 * sum(w_accs) / len(w_accs), 1),
        "seeded12_exact": round(100.0 * sum(exact12) / len(exact12), 1),
    }
    print(f"[v3-{arm}] Copy-{nw}w ({time.perf_counter()-t_b:.1f}s): {res['copy'][str(nw)]}", flush=True)

  # 2. NIAH (500..3900w -> 0-shot MC8 + Greedy EM)
  for tw in [500, 1000, 2000, 3900]:
    t_b = time.perf_counter()
    items = [it for it in suite["niah"] if it["target_words"] == tw]
    mc_ok, em_ok, toks = 0, 0, []
    for it in items:
      toks.append(len(over_tok_16k.encode(it["prompt"], add_eos=False).small_ids))
      lps = score_cands_cached(it["prompt"], it["candidates"])
      if max(range(len(lps)), key=lambda k: lps[k]) == 0:
        mc_ok += 1
      gen = greedy_gen_cached(it["prompt"], max_new=6)
      if it["answer"] in gen.strip()[:16]:
        em_ok += 1
    res["niah"][str(tw)] = {
        "mean_tok": round(sum(toks) / len(toks), 0),
        "mc8_acc": round(100.0 * mc_ok / len(items), 1),
        "greedy_em": round(100.0 * em_ok / len(items), 1),
    }
    print(f"[v3-{arm}] NIAH-{tw}w ({time.perf_counter()-t_b:.1f}s): {res['niah'][str(tw)]}", flush=True)

  # 3. MQAR (32..256 pairs)
  for npairs in [32, 64, 128, 256]:
    t_b = time.perf_counter()
    items = [it for it in suite["mqar"] if it["n_pairs"] == npairs]
    mc_ok, em_ok, toks = 0, 0, []
    for it in items:
      toks.append(len(over_tok_16k.encode(it["prompt"], add_eos=False).small_ids))
      lps = score_cands_cached(it["prompt"], it["candidates"])
      if max(range(len(lps)), key=lambda k: lps[k]) == 0:
        mc_ok += 1
      gen = greedy_gen_cached(it["prompt"], max_new=5)
      if it["answer"] in gen.strip()[:12]:
        em_ok += 1
    res["mqar"][str(npairs)] = {
        "mean_tok": round(sum(toks) / len(toks), 0),
        "mc8_acc": round(100.0 * mc_ok / len(items), 1),
        "greedy_em": round(100.0 * em_ok / len(items), 1),
    }
    print(f"[v3-{arm}] MQAR-{npairs} ({time.perf_counter()-t_b:.1f}s): {res['mqar'][str(npairs)]}", flush=True)

  res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
  del model
  torch.cuda.empty_cache()
  return res


def eval_v4_ve_knockout(mode_name: str, zero_coda_only: bool, zero_all: bool, suite: dict, donor: DiskDonorRuntime) -> dict:
  t0 = time.perf_counter()
  model = LoomYAMv4ForCausalLM.from_pretrained("YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B", device="cuda", dtype="float16")
  model.w["trunk.ve_tables"] = model.w["trunk.ve_tables"].clone()
  if zero_all:
    model.w["trunk.ve_tables"].zero_()
  elif zero_coda_only:
    model.w["trunk.ve_tables"][3].zero_()

  out_copy = {}
  for nw in [64, 128, 256, 512, 1024]:
    t_b = time.perf_counter()
    items = [it for it in suite["copy"] if it["n_words"] == nw]
    orig_nll, copy_nll, tot_b, w_accs = 0.0, 0.0, 0, []
    for it in items:
      orig_txt = it["demo_prefix"] + " " + it["span"]
      sep_txt = orig_txt + it["sep"]
      full_txt = sep_txt + " " + it["span"]
      e_pre = donor.over_tok.encode(it["demo_prefix"], add_eos=False).small_ids
      e_mid = donor.over_tok.encode(orig_txt, add_eos=False).small_ids
      e_sep = donor.over_tok.encode(sep_txt, add_eos=False).small_ids
      s_ids, de, e23 = donor.encode(full_txt, add_eos=False)
      ctx = max(2048, ((len(s_ids) + 255) // 256) * 256)
      cache = model.init_cache(1, max_seq_len=ctx)
      logits = model.prefill(
          torch.from_numpy(s_ids[:-1]).unsqueeze(0), cache,
          donor_embed=torch.from_numpy(de[:-1]).unsqueeze(0),
          engram_23=torch.from_numpy(e23[:-1]).unsqueeze(0),
      )[0]
      lp = torch.log_softmax(logits, dim=-1)
      tgt = torch.from_numpy(s_ids[1:]).cuda()
      tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
      o0, o1, c0 = find_split(e_pre, s_ids), find_split(e_mid, s_ids), find_split(e_sep, s_ids)
      orig_nll += float(-tlp[max(0, o0 - 1) : min(len(s_ids) - 1, o1 - 1)].sum().item())
      copy_nll += float(-tlp[max(0, c0 - 1) :].sum().item())
      tot_b += len((" " + it["span"]).encode("utf-8"))
      gen_txt, _ = model.generate(sep_txt + " " + it["seed_word"], donor=donor, max_new_tokens=28, max_context=ctx)
      ref_w = it["target_12_after_seed"].split()
      gen_w = gen_txt.strip().split()[:len(ref_w)]
      w_accs.append(sum(1 for a, b in zip(ref_w, gen_w) if a == b) / len(ref_w))
    ob = orig_nll / (tot_b * math.log(2.0))
    cb = copy_nll / (tot_b * math.log(2.0))
    out_copy[str(nw)] = {"orig_bpb": round(ob, 3), "copy_bpb": round(cb, 3), "gain_bpb": round(ob - cb, 3), "seeded12_word_acc": round(100.0 * sum(w_accs) / len(w_accs), 1)}
    print(f"[v4-{mode_name}] Copy-{nw}w ({time.perf_counter()-t_b:.1f}s): {out_copy[str(nw)]}", flush=True)

  niah_3900 = [it for it in suite["niah"] if it["target_words"] == 3900]
  em_ok = 0
  for it in niah_3900:
    gen_txt, _ = model.generate(it["prompt"], donor=donor, max_new_tokens=8, max_context=8192)
    if it["answer"] in gen_txt.strip()[:16]:
      em_ok += 1
  res = {
      "model": f"Loom-YAM-v4-60M ({mode_name})",
      "copy": out_copy,
      "niah_3900w_greedy_em": round(100.0 * em_ok / len(niah_3900), 1),
      "elapsed_sec": round(time.perf_counter() - t0, 1),
  }
  print(f"[v4-{mode_name}] NIAH-3900w EM={res['niah_3900w_greedy_em']}% ({res['elapsed_sec']}s)", flush=True)
  del model
  torch.cuda.empty_cache()
  return res


def main() -> None:
  suite = build_suite()
  donor = DiskDonorRuntime.from_pretrained("YichengXia/qwen4-donor-8k", local_dir="/tmp/qwen4_donor_8k", preload_to_ram=False)
  out = {}
  out["v3_post_loop"] = eval_v3_arm("post_loop", suite, donor)
  out["v4_ve_coda_off"] = eval_v4_ve_knockout("VE_CODA_OFF", zero_coda_only=True, zero_all=False, suite=suite, donor=donor)
  out["v4_ve_all_off"] = eval_v4_ve_knockout("VE_ALL_OFF", zero_coda_only=False, zero_all=True, suite=suite, donor=donor)
  Path("/content/v3_ve_ablation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
  print("=== ALL DONE ===", flush=True)


if __name__ == "__main__":
  main()
