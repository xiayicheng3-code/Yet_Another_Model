#!/usr/bin/env python3
"""Export `post_loop@4600` Orbax -> `model.safetensors`, verify exact JAX<->PyTorch & prefill<->decode parity,
benchmark CPU & GPU local runtime with Host-RAM Donor/Engram, render Pareto charts, and publish to HF!

Designed to run on a Colab GPU (T4) or Kaggle GPU VM where JAX + PyTorch + matplotlib are available.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Install any missing lightweight packages (never upgrade numpy!)
import importlib.util

def _has(m: str) -> bool:
  try:
    return importlib.util.find_spec(m) is not None
  except ModuleNotFoundError:
    return False

need = []
for mod, pkg in [
    ("flax", "flax"),
    ("optax", "optax"),
    ("orbax.checkpoint", "orbax-checkpoint"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"),
    ("regex", "regex"),
    ("matplotlib", "matplotlib"),
]:
  if not _has(mod):
    need.append(pkg)
if need:
  print("[setup] Installing:", need, flush=True)
  subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *need], check=True)

import numpy as np
import jax
import jax.numpy as jnp
import torch
from safetensors.torch import save_file
from huggingface_hub import HfApi, snapshot_download

ROOT = Path("/content/release_work")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "release" / "loom_yam_v4"))

from yam.loom_v4 import LoomYAMv4Config as JaxCfg, LoomYAMv4Model as JaxModel
from yam.checkpoint import restore_checkpoint
from modeling_loom_yam_v4 import LoomYAMv4Config as PtCfg, LoomYAMv4ForCausalLM as PtModel
from donor_runtime import HostDonorRuntime

HF_CKPT_REPO = "YichengXia/loom-yam-v4-tpu-v6e"
HF_DONOR_REPO = "YichengXia/qwen4-donor-8k"
HF_RELEASE_REPO = "YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B"
RUN_NAME = "v4_ablation_8k_k3_post_loop"
STEP_TAG = "step_004600"
RELEASE_DIR = ROOT / "release" / "loom_yam_v4"

FP32_KEEP_SUBSTRINGS = (
    "norm", "scale", "bias", "logit", "conv_", "dt_bias", "d_skip",
    "mimo_", "static_ports", "post_", "m_init_scale",
)


def flatten_pytree(tree, prefix=""):
  out = {}
  if isinstance(tree, dict):
    for k, v in tree.items():
      nk = f"{prefix}.{k}" if prefix else str(k)
      out.update(flatten_pytree(v, nk))
  else:
    out[prefix] = np.asarray(tree)
  return out


def make_jax_cfg(seq_len: int, yarn_factor: float = 1.0) -> JaxCfg:
  return JaxCfg.ablation_8k_k3(
      seq_len=seq_len,
      chunk_size=256,
      attn_backend="naive",
      dtype_str="float32",
      m_stream_dtype="float32",
      kv_write_after_exec_blocks=(6, 6, 6, 6),
      kv_write_point="post_block",
      eos_token_id=256,
      use_custom_vjp_scan="never",
      remat_trunk_blocks="never",
      rope_yarn_factor=yarn_factor,
      rope_yarn_original_max_pos=2048,
      rope_yarn_beta_fast=32.0,
      rope_yarn_beta_slow=1.0,
      rope_yarn_mscale=1.0,
  )


def main() -> None:
  t0 = time.perf_counter()
  token = os.environ.get("HF_TOKEN_WRITE", "").strip()
  publish = os.environ.get("PUBLISH_TO_HF", "0") == "1"

  # 1. Download Orbax checkpoint post_loop@4600
  ckpt_stage = Path("/tmp/hf_ckpt_stage")
  print(f"[1/6] Downloading {HF_CKPT_REPO} {RUN_NAME}/{STEP_TAG}...", flush=True)
  snapshot_download(
      repo_id=HF_CKPT_REPO,
      repo_type="model",
      local_dir=str(ckpt_stage),
      allow_patterns=[f"{RUN_NAME}/{STEP_TAG}/*", f"{RUN_NAME}/{STEP_TAG}/**"],
  )
  ckpt_p = ckpt_stage / RUN_NAME / STEP_TAG

  cfg_j = make_jax_cfg(512, yarn_factor=1.0)
  m_j = JaxModel(cfg_j)
  d_ids = jnp.zeros((1, 256), dtype=jnp.int32)
  d_de = jnp.zeros((1, 256, cfg_j.donor_embed_dim), dtype=jnp.float32)
  d_e23 = jnp.zeros((1, 256, cfg_j.external_engram_dim_23), dtype=jnp.float32)
  init_p = jax.jit(lambda k: m_j.init(k, d_ids, engram_23=d_e23, donor_embed=d_de)["params"])(jax.random.PRNGKey(0))
  _, params_j, _ = restore_checkpoint(ckpt_p, jnp.array(0, dtype=jnp.int32), init_p, None, load_weights_only=True)
  params_j = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), params_j)
  flat_np = flatten_pytree(params_j)
  tot_params = sum(a.size for a in flat_np.values())
  print(f"[1/6] Restored {len(flat_np)} tensors ({tot_params:,d} params) in {time.perf_counter()-t0:.1f}s", flush=True)

  # 2. Save FP32 test safetensors AND release BF16+FP32-norm model.safetensors
  fp32_tensors = {k: torch.from_numpy(v.astype(np.float32).copy()) for k, v in flat_np.items()}
  rel_tensors = {}
  for k, v in flat_np.items():
    t = torch.from_numpy(v.astype(np.float32).copy())
    keep_fp32 = any(s in k for s in FP32_KEEP_SUBSTRINGS) or t.ndim <= 1
    rel_tensors[k] = t if keep_fp32 else t.to(torch.bfloat16)

  rel_sf_path = RELEASE_DIR / "model.safetensors"
  save_file(
      rel_tensors,
      str(rel_sf_path),
      metadata={
          "format": "loom_yam_v4_safetensors",
          "model_name": "Loom-YAM-v4-60M-E51M-A86M-N20B",
          "step": "4600",
          "tokens_seen": "1205862400",
          "donor_repo": HF_DONOR_REPO,
      },
  )
  sf_mb = rel_sf_path.stat().st_size / (1024 * 1024)
  print(f"[2/6] Saved {rel_sf_path} ({sf_mb:.1f} MiB, {len(rel_tensors)} tensors)", flush=True)

  # 3. Exact Numerical Parity Verification: JAX vs PyTorch (512 tok crossing chunk=256, YaRN 4K, & Streaming Decode!)
  print("[3/6] Running numerical parity tests (JAX <-> PyTorch & Prefill <-> O(1) Decode)...", flush=True)
  rng = np.random.default_rng(42)
  # Avoid eos_token_id=256 so single-doc causal matches!
  ids_np = rng.integers(10, 250, size=(1, 512), dtype=np.int32)
  de_np = rng.standard_normal((1, 512, 2048)).astype(np.float32) * 0.2
  e23_np = rng.standard_normal((1, 512, 2048)).astype(np.float32) * 0.2

  # 3a. JAX FP32 vs PyTorch FP32 (T=512, s=1.0)
  logits_j_512 = np.asarray(
      jax.jit(lambda x, de, e23: m_j.apply({"params": params_j}, x, targets=None, engram_23=e23, donor_embed=de, use_custom_vjp=False))(
          jnp.asarray(ids_np), jnp.asarray(de_np), jnp.asarray(e23_np)
      )
  )
  pt_cfg = PtCfg.from_json(RELEASE_DIR / "config.json")
  dev_str = "cuda" if torch.cuda.is_available() else "cpu"
  m_pt_f32 = PtModel(pt_cfg, fp32_tensors).to_device_and_dtype(dev_str, torch.float32)
  cache_512 = m_pt_f32.init_cache(batch_size=1, max_seq_len=2048)
  logits_pt_512 = m_pt_f32.prefill(
      torch.from_numpy(ids_np.astype(np.int64)),
      cache_512,
      donor_embed=torch.from_numpy(de_np),
      engram_23=torch.from_numpy(e23_np),
  ).cpu().numpy()
  diff_512 = float(np.max(np.abs(logits_j_512 - logits_pt_512)))
  mean_diff_512 = float(np.mean(np.abs(logits_j_512 - logits_pt_512)))
  print(f"  [parity 3a] JAX vs PyTorch FP32 (T=512, crosses chunk=256): max_abs={diff_512:.6f}, mean_abs={mean_diff_512:.6f}", flush=True)
  if diff_512 >= 5e-3:
    per_t = np.max(np.abs(logits_j_512[0] - logits_pt_512[0]), axis=-1)
    for ti in [0, 1, 2, 3, 4, 10, 63, 64, 128, 255, 256, 257, 300, 511]:
      print(f"    t={ti:3d}: max_diff={per_t[ti]:.6f}", flush=True)
    # Also compare JAX trunk_fwd outputs vs PyTorch cache.k_glob!
    from yam.loom_v4 import _loom_v4_trunk_fwd, make_doc_ids_and_positions
    doc_ids, doc_pos = make_doc_ids_and_positions(jnp.asarray(ids_np), 256)
    tok_emb_j = jnp.take(params_j["tok_emb"]["embedding"], jnp.asarray(ids_np), axis=0)
    from yam.nn_ops import rms_norm_with_scale
    de_n_j = rms_norm_with_scale(jnp.asarray(de_np), params_j["donor_norm"]["scale"], 1e-6)
    tok_emb_j = tok_emb_j + de_n_j @ params_j["donor_proj"]["kernel"]
    id_c = jnp.asarray(ids_np).reshape(1, 2, 256).swapaxes(0, 1)
    tok_c = tok_emb_j.reshape(1, 2, 256, 512).swapaxes(0, 1)
    e23_c = jnp.asarray(e23_np).reshape(1, 2, 256, 2048).swapaxes(0, 1)
    e2_c = jnp.asarray(e23_np[..., :1024]).reshape(1, 2, 256, 1024).swapaxes(0, 1)
    dc_c = doc_ids.reshape(1, 2, 256).swapaxes(0, 1)
    dp_c = doc_pos.reshape(1, 2, 256).swapaxes(0, 1)
    (xc_j, mc_j, kb_j, vb_j), _ = _loom_v4_trunk_fwd(params_j["trunk"], id_c, tok_c, e23_c, e2_c, dc_c, dp_c, doc_ids, cfg_j)
    kb_pt = cache_512.k_glob[:, :, :, :512, :].cpu().numpy()
    vb_pt = cache_512.v_glob[:, :, :, :512, :].cpu().numpy()
    print("    k_glob max diff [t=0..511]:", float(np.max(np.abs(np.asarray(kb_j) - kb_pt))), flush=True)
    print("    k_glob max diff at t=0:", float(np.max(np.abs(np.asarray(kb_j)[:, :, :, 0] - kb_pt[:, :, :, 0]))), flush=True)
    print("    k_glob max diff at t=1:", float(np.max(np.abs(np.asarray(kb_j)[:, :, :, 1] - kb_pt[:, :, :, 1]))), flush=True)
    print("    k_glob max diff at t=255:", float(np.max(np.abs(np.asarray(kb_j)[:, :, :, 255] - kb_pt[:, :, :, 255]))), flush=True)
    print("    k_glob max diff at t=256:", float(np.max(np.abs(np.asarray(kb_j)[:, :, :, 256] - kb_pt[:, :, :, 256]))), flush=True)
  assert diff_512 < 5e-3, f"JAX vs PyTorch FP32 mismatch: {diff_512}"

  # 3b. YaRN+mscale Parity (s=2.0 -> 4096 context)
  cfg_j_yarn = make_jax_cfg(512, yarn_factor=2.0)
  m_j_yarn = JaxModel(cfg_j_yarn)
  logits_j_yarn = np.asarray(
      jax.jit(lambda x, de, e23: m_j_yarn.apply({"params": params_j}, x, targets=None, engram_23=e23, donor_embed=de, use_custom_vjp=False))(
          jnp.asarray(ids_np), jnp.asarray(de_np), jnp.asarray(e23_np)
      )
  )
  cache_yarn = m_pt_f32.init_cache(batch_size=1, max_seq_len=4096)
  logits_pt_yarn = m_pt_f32.prefill(
      torch.from_numpy(ids_np.astype(np.int64)),
      cache_yarn,
      donor_embed=torch.from_numpy(de_np),
      engram_23=torch.from_numpy(e23_np),
  ).cpu().numpy()
  diff_yarn = float(np.max(np.abs(logits_j_yarn - logits_pt_yarn)))
  print(f"  [parity 3b] JAX vs PyTorch YaRN+mscale (s=2.0, T=512): max_abs={diff_yarn:.6f}", flush=True)
  assert diff_yarn < 5e-3, f"YaRN parity mismatch: {diff_yarn}"

  # 3c. Parallel Prefill vs Token-by-Token O(1) Streaming Decode Parity (crossing chunk=256 boundary!)
  cache_stream = m_pt_f32.init_cache(batch_size=1, max_seq_len=2048)
  _ = m_pt_f32.prefill(
      torch.from_numpy(ids_np[:, :252].astype(np.int64)),
      cache_stream,
      donor_embed=torch.from_numpy(de_np[:, :252]),
      engram_23=torch.from_numpy(e23_np[:, :252]),
  )
  step_outs = []
  for t_i in range(252, 268):
    out_1 = m_pt_f32.forward_with_cache(
        torch.from_numpy(ids_np[:, t_i : t_i + 1].astype(np.int64)),
        cache_stream,
        donor_embed=torch.from_numpy(de_np[:, t_i : t_i + 1]),
        engram_23=torch.from_numpy(e23_np[:, t_i : t_i + 1]),
    )
    step_outs.append(out_1.cpu().numpy())
  logits_stream = np.concatenate(step_outs, axis=1)
  diff_stream = float(np.max(np.abs(logits_stream - logits_pt_512[:, 252:268])))
  print(f"  [parity 3c] Parallel Prefill vs O(1) Token Decode (t=252..267 across W=256): max_abs={diff_stream:.6f}", flush=True)
  assert diff_stream < 1e-3, f"Streaming decode mismatch: {diff_stream}"

  # 3d. BF16-exported safetensors reload sanity check
  m_pt_rel = PtModel.from_pretrained(RELEASE_DIR, device=dev_str, dtype="float32")
  cache_rel = m_pt_rel.init_cache(batch_size=1, max_seq_len=2048)
  logits_rel = m_pt_rel.prefill(
      torch.from_numpy(ids_np.astype(np.int64)),
      cache_rel,
      donor_embed=torch.from_numpy(de_np),
      engram_23=torch.from_numpy(e23_np),
  ).cpu().numpy()
  diff_bf16 = float(np.max(np.abs(logits_rel - logits_pt_512)))
  top1_match = float(np.mean(np.argmax(logits_rel, axis=-1) == np.argmax(logits_pt_512, axis=-1))) * 100.0
  print(f"  [parity 3d] BF16 safetensors vs FP32 JAX: max_abs={diff_bf16:.4f}, top-1 agreement={top1_match:.2f}%", flush=True)

  # Free JAX memory before donor + PyTorch benchmarks
  del params_j, init_p, m_j, m_j_yarn, fp32_tensors, m_pt_f32, m_pt_rel
  if torch.cuda.is_available():
    torch.cuda.empty_cache()

  # 4. Real End-to-End CPU & GPU Local Runtime Benchmarks with Host-RAM Donor/Engram
  print("[4/6] Downloading Host-RAM Donor/Engram & benchmarking CPU + GPU runtimes...", flush=True)
  donor_dir = Path("/tmp/qwen4_donor_8k")
  donor = HostDonorRuntime.from_pretrained(HF_DONOR_REPO, local_dir=donor_dir, preload_to_ram=False)
  test_prompt = (
      "Document:\nThe coastal observatory recorded steady pressure across the ridge. "
      "Important record: the vault passkey for sector Beta is 7394. "
      "Engineers inspected the northern bridge cables after maintenance.\n\n"
      "Question: What is the vault passkey for sector Beta?\n"
      "Answer: The vault passkey for sector Beta is"
  )
  prose_prompt = "In modern computer architecture, separating memory bandwidth from compute density allows"

  bench_stats = {}
  # CPU benchmark (FP32)
  m_cpu = PtModel.from_pretrained(RELEASE_DIR, device="cpu", dtype="float32")
  # Warmup 4 tokens
  _, _ = m_cpu.generate(test_prompt, donor=donor, max_new_tokens=4)
  out_niah_cpu, st_niah_cpu = m_cpu.generate(test_prompt, donor=donor, max_new_tokens=16, kv_dtype=torch.bfloat16)
  out_prose_cpu, st_prose_cpu = m_cpu.generate(prose_prompt, donor=donor, max_new_tokens=48, kv_dtype=torch.bfloat16)
  print("  [CPU] NIAH output:", repr(out_niah_cpu[:60]), "| stats:", st_niah_cpu, flush=True)
  print("  [CPU] Prose output:", repr(out_prose_cpu[:120]), "| stats:", st_prose_cpu, flush=True)
  assert "7394" in out_niah_cpu[:20], f"CPU NIAH smoke check missed 7394: {out_niah_cpu!r}"
  bench_stats["cpu_fp32"] = st_prose_cpu
  del m_cpu

  # GPU benchmark (CUDA)
  if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_dt = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    m_gpu = PtModel.from_pretrained(RELEASE_DIR, device="cuda", dtype=gpu_dt)
    _, _ = m_gpu.generate(test_prompt, donor=donor, max_new_tokens=4, kv_dtype=torch.bfloat16 if gpu_dt == "bfloat16" else torch.float16)
    torch.cuda.synchronize()
    out_niah_gpu, st_niah_gpu = m_gpu.generate(test_prompt, donor=donor, max_new_tokens=16, kv_dtype=torch.float16)
    torch.cuda.synchronize()
    out_prose_gpu, st_prose_gpu = m_gpu.generate(prose_prompt, donor=donor, max_new_tokens=64, kv_dtype=torch.float16)
    torch.cuda.synchronize()
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    st_prose_gpu["gpu_name"] = gpu_name
    st_prose_gpu["peak_vram_mb"] = round(vram_mb, 1)
    print(f"  [GPU {gpu_name} ({gpu_dt})] NIAH output:", repr(out_niah_gpu[:60]), flush=True)
    print(f"  [GPU {gpu_name} ({gpu_dt})] Prose output:", repr(out_prose_gpu[:120]), "| stats:", st_prose_gpu, flush=True)
    assert "7394" in out_niah_gpu[:20], f"GPU NIAH smoke check missed 7394: {out_niah_gpu!r}"
    bench_stats["gpu"] = st_prose_gpu
    del m_gpu

  # 5. Generate 3 crisp 300-DPI Pareto Frontier & Scaling Charts
  print("[5/6] Generating Pareto Frontier & Long-Context Scaling charts...", flush=True)
  subprocess.run(
      [sys.executable, str(ROOT / "scripts" / "make_release_charts.py"), "--out-dir", str(RELEASE_DIR / "assets")],
      check=True,
  )

  # Fill verified runtime benchmark & parity table into README.md
  cpu_s = bench_stats["cpu_fp32"]
  gpu_s = bench_stats.get("gpu")
  rt_lines = [
      "## Verified Local Runtime Benchmarks & Numerical Parity",
      "",
      "- **JAX ↔ PyTorch FP32 Prefill Parity** (`T=512`, crossing chunk `W=256`): `max_abs_diff = " + f"{diff_512:.2e}` (`mean_abs = {mean_diff_512:.2e}`)",
      "- **JAX ↔ PyTorch YaRN + `mscale` Parity** (`s=2.0 → 4096`): `max_abs_diff = " + f"{diff_yarn:.2e}`",
      "- **Parallel Prefill ↔ O(1) Streaming Decode Parity** (`t=252..267` across `W=256`): `max_abs_diff = " + f"{diff_stream:.2e}`",
      "- **BF16 `model.safetensors` (`" + f"{sf_mb:.1f} MiB`) Top-1 Token Agreement vs FP32**: `" + f"{top1_match:.2f}%`",
      "",
      "| Runtime Device | Precision | Engram Residency | Prefill (`tok/s`) | O(1) Decode (`tok/s`) | Global KV (`KiB/tok`) | Peak GPU VRAM |",
      "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
      f"| **CPU** | `float32` | Disk (`mmap`) | `{cpu_s['prefill_tok_s']}` | `{cpu_s['decode_tok_s']}` | `{cpu_s['kv_kib_per_tok']}` | `0 MiB` |",
  ]
  if gpu_s:
    rt_lines.append(
        f"| **{gpu_s['gpu_name']}** | `{gpu_s['dtype'].replace('torch.', '')}` | Disk (`mmap`) | `{gpu_s['prefill_tok_s']}` | `{gpu_s['decode_tok_s']}` | `{gpu_s['kv_kib_per_tok']}` | **`{gpu_s['peak_vram_mb']} MiB`** |"
    )
  rt_md = "\n".join(rt_lines) + "\n"
  readme_p = RELEASE_DIR / "README.md"
  readme_p.write_text(readme_p.read_text(encoding="utf-8").replace("__RUNTIME_BENCHMARK_SECTION__", rt_md), encoding="utf-8")

  summary = {
      "safetensors_mb": round(sf_mb, 2),
      "total_params": int(tot_params),
      "parity_jax_pt_f32_max": diff_512,
      "parity_yarn_4k_max": diff_yarn,
      "parity_stream_decode_max": diff_stream,
      "bf16_top1_agreement_pct": round(top1_match, 2),
      "bench_stats": bench_stats,
  }
  (RELEASE_DIR / "release_verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  print("[5/6] Verification summary:", json.dumps(summary, indent=2), flush=True)

  # 6. Publish to Hugging Face!
  if publish:
    if not token:
      raise RuntimeError("PUBLISH_TO_HF=1 requires HF_TOKEN_WRITE!")
    print(f"[6/6] Publishing complete standalone release -> https://huggingface.co/{HF_RELEASE_REPO} ...", flush=True)
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_RELEASE_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=HF_RELEASE_REPO,
        repo_type="model",
        folder_path=str(RELEASE_DIR),
        ignore_patterns=["__pycache__/*", "*.pyc", "release_verification.json"],
        commit_message="Release Loom-YAM-v4-60M-E51M-A86M-N20B: safetensors, CPU/GPU PyTorch runtime, YaRN+mscale, Pareto charts & benchmarks",
    )
    print(f"[6/6] PUBLISHED -> https://huggingface.co/{HF_RELEASE_REPO} !", flush=True)
  else:
    print("[6/6] PUBLISH_TO_HF=0 (dry run complete).", flush=True)


if __name__ == "__main__":
  main()
