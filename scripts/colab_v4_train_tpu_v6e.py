"""Colab TPU v6e Training, Ablation, Kernel Verification & MFU Benchmark for Loom-YAM v4.

Supports:
  1. `--action test`  : Full unit tests + real TPU v6e Splash Attention vs Naive parity check
                        for BOTH `post_loop` and `control_pre_attn` (mid-block first-use KV write).
  2. `--action bench` : Sweeps `splash_block_size` (128 vs 256) and `batch_per_dev` (4, 8, 16, 32)
                        on TPU v6e-1 and reports step time, tok/s, and exact MFU% (918 TFLOP/s BF16 peak).
  3. `--action train` : Runs training for `--mode post_loop` or `--mode control_pre_attn`,
                        reads pretokenized shards from Hugging Face (`--hf-data-repo`),
                        saves Orbax checkpoints locally and syncs them + JSONL metrics to
                        Hugging Face (`--hf-ckpt-repo`), with automatic resume from HF.

Usage:
  python scripts/colab_v4_train_tpu_v6e.py --action test
  python scripts/colab_v4_train_tpu_v6e.py --action bench --mode post_loop
  python scripts/colab_v4_train_tpu_v6e.py --action train --mode post_loop --total-steps 6000
  python scripts/colab_v4_train_tpu_v6e.py --action train --mode control_pre_attn --total-steps 6000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

for _cand in (Path(__file__).resolve().parent.parent, Path("/content/Yet_Another_Model")):
  if (_cand / "yam").is_dir() and str(_cand) not in sys.path:
    sys.path.insert(0, str(_cand))

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from yam.checkpoint import (
    resolve_resume_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from yam.config import TrainConfig
from yam.donor_host import (
    DEFAULT_DATA_MIX,
    DonorArtifactBundle,
    LiveOverTokStreamSampler,
    LoomDonorPrefetchLoader,
    PreTokSplitSampler,
    apply_svd_lm_head_warmstart,
    available_host_ram_gib,
)
from yam.loom_v4 import (
    LoomYAMv4Config,
    LoomYAMv4Model,
    count_v4_parameters,
    init_loom_v4_train_state,
    loom_v4_arch_signature,
    make_loom_v4_eval_step,
    make_loom_v4_train_step,
    v4_window_loss,
)

# Hardware peak BF16 FLOP/s per chip (TPU v6e Trillium = 918 TFLOP/s, TPU v5e = 197 TFLOP/s)
TPU_PEAK_BF16_TFLOPS = {
    "v6e": 918.0,
    "v5e": 197.0,
}

DEFAULT_HF_DATA_REPO = "YichengXia/loom-yam-v4-data"
DEFAULT_HF_DONOR_REPO = "YichengXia/qwen4-donor-8k"
DEFAULT_HF_CKPT_REPO = "YichengXia/loom-yam-v4-tpu-v6e"


def _resolve_hf_token(cli_token: str | None) -> str | None:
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
  return None


def _detect_tpu_peak_tflops() -> tuple[str, float]:
  devs = jax.devices()
  kind = str(getattr(devs[0], "device_kind", "")).lower()
  if "v6" in kind or "trillium" in kind:
    return kind, TPU_PEAK_BF16_TFLOPS["v6e"] * len(devs)
  if "v5" in kind:
    return kind, TPU_PEAK_BF16_TFLOPS["v5e"] * len(devs)
  return kind or jax.default_backend(), TPU_PEAK_BF16_TFLOPS["v6e"] * len(devs)


def estimate_v4_step_flops_per_token(cfg: LoomYAMv4Config, param_shapes: dict[str, Any]) -> float:
  """Approximate 6*N_eff + attention FLOPs/token for Loom-YAM v4 (accounts for K-looped weight-tied trunk)."""
  counts = count_v4_parameters(param_shapes)
  # Physical trunk_cores are executed n_exec_trunk_blocks / n_trunk_blocks times on average:
  # B0 runs 1x, B1..B3 run K=4x -> exact multiplier across trunk_cores
  trunk_core_per_block = counts["trunk_cores_tied"] / max(cfg.n_trunk_blocks, 1)
  eff_trunk_dense = trunk_core_per_block * cfg.n_exec_trunk_blocks
  # Non-tied dense params executed 1x per token:
  # exec_ctrls_per_pass (each slice runs 1x), glob_kv_writers (1x), ext_engram (1x), coda_layers (1x), lm_head (1x)
  non_tied_eff = (
      counts["exec_ctrls_per_pass"]
      + counts["glob_kv_writers"]
      + counts["ext_engram"]
      + counts["coda_layers"]
      + counts["lm_head"]
      + counts["donor_embed_proj"]
  )
  n_eff = eff_trunk_dense + non_tied_eff
  # Standard 6 * N_eff (fwd 2N + bwd 4N) + exact attention score/value FLOPs (fwd+bwd = 3x fwd):
  # Each of n_exec_trunk_blocks attends over avg ~seq_len/2 causal keys; each Coda layer attends over seq_len/2 causal keys
  n_attn_layers = cfg.n_exec_trunk_blocks + cfg.n_coda_layers
  attn_flops_per_tok = 6.0 * n_attn_layers * cfg.n_heads * cfg.head_dim * (cfg.seq_len / 2.0)
  return 6.0 * n_eff + attn_flops_per_tok


def build_v4_config(
    mode: str,
    *,
    preset: str = "ablation_8k_k3",
    vocab_size: int | None = None,
    seq_len: int = 2048,
    chunk_size: int = 256,
    attn_backend: str = "auto",
    splash_block_size: int = 256,
    remat_trunk_blocks: str = "always",
    remat_mamba3_subchunks: bool = False,
    use_mamba3_pallas: bool = False,
    use_external_engram: bool = True,
    donor_embed_dim: int = 2048,
    eos_token_id: int | None = 0,
) -> LoomYAMv4Config:
  if preset == "ablation_8k_k3":
    if mode == "post_loop":
      kv_taps = (6, 6, 6, 6)
      kv_point = "post_block"
    elif mode == "control_pre_attn":
      kv_taps = (0, 1, 2, 6)
      kv_point = "pre_attn"
    elif mode == "control_post_block":
      kv_taps = (0, 1, 2, 6)
      kv_point = "post_block"
    else:
      raise ValueError(f"Unknown --mode={mode!r}; expected post_loop | control_pre_attn | control_post_block")
    return LoomYAMv4Config.ablation_8k_k3(
        vocab_size=8_192 if vocab_size is None else vocab_size,
        seq_len=seq_len,
        chunk_size=chunk_size,
        kv_write_after_exec_blocks=kv_taps,
        kv_write_point=kv_point,
        use_external_engram=use_external_engram,
        donor_embed_dim=donor_embed_dim,
        eos_token_id=eos_token_id,
        attn_backend=attn_backend,
        splash_block_size=splash_block_size,
        remat_trunk_blocks=remat_trunk_blocks,
        remat_mamba3_subchunks=remat_mamba3_subchunks,
        use_mamba3_pallas=use_mamba3_pallas,
        m_stream_dtype="auto",
        dtype_str="bfloat16",
    )

  if preset == "small_100m":
    if mode == "post_loop":
      kv_taps = (12, 12, 12, 12, 12, 12)
      kv_point = "post_block"
    elif mode == "control_pre_attn":
      kv_taps = (0, 1, 2, 3, 12, 12)
      kv_point = "pre_attn"
    elif mode == "control_post_block":
      kv_taps = (0, 1, 2, 3, 12, 12)
      kv_point = "post_block"
    else:
      raise ValueError(f"Unknown --mode={mode!r}; expected post_loop | control_pre_attn | control_post_block")
    return LoomYAMv4Config.small_100m(
        vocab_size=16_384 if vocab_size is None else vocab_size,
        seq_len=seq_len,
        chunk_size=chunk_size,
        kv_write_after_exec_blocks=kv_taps,
        kv_write_point=kv_point,
        use_external_engram=use_external_engram,
        donor_embed_dim=donor_embed_dim,
        eos_token_id=eos_token_id,
        attn_backend=attn_backend,
        splash_block_size=splash_block_size,
        remat_trunk_blocks=remat_trunk_blocks,
        remat_mamba3_subchunks=remat_mamba3_subchunks,
        use_mamba3_pallas=use_mamba3_pallas,
        m_stream_dtype="auto",
        dtype_str="bfloat16",
    )
  raise ValueError(f"Unknown --preset={preset!r}; expected ablation_8k_k3 | small_100m")


# =============================================================================
# Action 1: TPU Kernel Correctness Verification (Splash vs Naive + pre_attn)
# =============================================================================
def run_kernel_verification() -> None:
  print("=== [1/2] Running Loom-YAM v4 TPU Kernel Correctness Check ===", flush=True)
  dev_kind, peak_tf = _detect_tpu_peak_tflops()
  print(f"Backend: {jax.default_backend()} | Devices: {len(jax.devices())} ({dev_kind}) | Peak BF16: {peak_tf:.1f} TFLOP/s", flush=True)

  for mode, kv_taps, kv_point in [
      ("post_loop", (6, 6, 6, 6, 6, 6), "post_block"),
      ("control_pre_attn", (0, 1, 2, 3, 6, 6), "pre_attn"),
  ]:
    for bs in (128, 256):
      common = dict(
          vocab_size=1024,
          seq_len=512,
          chunk_size=256,
          d_model=256,
          d_ff=512,
          n_trunk_blocks=4,
          trunk_block_schedule=(0, 1, 2, 3, 1, 2, 3),
          n_coda_layers=2,
          n_global_kv_groups=6,
          trunk_kv_group_of_block=(0, 1, 2, 3),
          kv_write_after_exec_blocks=kv_taps,
          kv_write_point=kv_point,
          coda_kv_group_of_layer=(4, 5),
          use_value_embeddings=True,
          loom_d_k=16,
          loom_ctrl_rank=128,
          mamba3_d_state=64,
          mamba3_expand=2,
          mamba3_headdim=128,
          mamba3_mimo_rank=4,
          mamba3_chunk_size=64,
          n_heads=8,
          n_kv_heads=2,
          n_global_kv_heads=1,
          head_dim=128,
          ffn_m_writes=4,
          ffn_act_cap=8.0,
          use_external_engram=False,
          donor_embed_dim=0,
          eos_token_id=0,
          splash_block_size=bs,
          dtype_str="bfloat16",
      )
      cfg_sp = LoomYAMv4Config(**common, attn_backend="splash")
      cfg_nv = LoomYAMv4Config(**common, attn_backend="naive")
      m_sp = LoomYAMv4Model(cfg_sp)
      m_nv = LoomYAMv4Model(cfg_nv)

      x_a = jax.random.randint(jax.random.PRNGKey(101), (2, 512), 1, 1024, dtype=jnp.int32)
      x_a = x_a.at[0, 263].set(0).at[1, 120].set(0)
      y = jnp.roll(x_a, -1, axis=1)
      params = jax.jit(lambda k, xi: m_sp.init(k, xi)["params"])(jax.random.PRNGKey(102), x_a[:, :256])

      l_sp, g_sp = jax.jit(jax.value_and_grad(lambda p: m_sp.apply({"params": p}, x_a, targets=y)))(params)
      l_nv, g_nv = jax.jit(jax.value_and_grad(lambda p: m_nv.apply({"params": p}, x_a, targets=y)))(params)
      loss_diff = float(jnp.abs(l_sp - l_nv))
      all_finite = all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_sp))

      # Exact doc-boundary isolation under Splash
      x_b = x_a.at[0, :263].set(jax.random.randint(jax.random.PRNGKey(103), (263,), 1, 1024, dtype=jnp.int32))
      log_a = jax.jit(lambda p, xi: m_sp.apply({"params": p}, xi))(params, x_a)
      log_b = jax.jit(lambda p, xi: m_sp.apply({"params": p}, xi))(params, x_b)
      doc_leak = float(jnp.max(jnp.abs(log_a[0, 264:, :] - log_b[0, 264:, :])))

      print(
          f"  [PASS] mode={mode:16s} splash_bs={bs} | loss_sp={float(l_sp):.5f} loss_nv={float(l_nv):.5f} "
          f"| diff={loss_diff:.2e} | finite_grads={all_finite} | doc_leak={doc_leak:.1e}",
          flush=True,
      )
      assert all_finite, f"Non-finite grads for {mode} bs={bs}"
      assert loss_diff < 2e-2, f"Splash vs Naive mismatch ({loss_diff}) for {mode} bs={bs}"
      assert doc_leak < 1e-2, f"Doc boundary leak ({doc_leak}) for {mode} bs={bs}"

  print("=== TPU Kernel Verification Complete: ALL PASSED ===", flush=True)


# =============================================================================
# Action 2: TPU v6e MFU & Throughput Sweep
# =============================================================================
def run_mfu_benchmark(args: argparse.Namespace) -> None:
  dev_kind, peak_tflops = _detect_tpu_peak_tflops()
  jax_cache = Path(args.work_dir) / ".jax_cache"
  jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(jax_cache))
  mesh = Mesh(np.array(jax.devices()), ("data",))
  n_dev = mesh.size
  print(
      f"=== Loom-YAM v4 TPU v6e MFU Benchmark (mode={args.mode}, devices={n_dev}x {dev_kind}, "
      f"peak={peak_tflops:.1f} TFLOP/s BF16) ===",
      flush=True,
  )

  sweep = [
      (128, 4, 1, "auto"),
      (256, 4, 1, "auto"),
      (128, 8, 1, "auto"),
      (256, 8, 1, "auto"),
      (256, 16, 1, "auto"),
      (256, 32, 1, "auto"),
      (256, 16, 2, "auto"),
      (256, 16, 1, "always"),
      (256, 32, 1, "always"),
  ]

  results = []
  for bs, b_dev, g_acc, remat in sweep:
    try:
      cfg = build_v4_config(
          args.mode,
          preset=args.preset,
          splash_block_size=bs,
          remat_trunk_blocks=remat,
          use_external_engram=False,
          donor_embed_dim=0,
      )
      tcfg = TrainConfig(
          batch_size_per_device=b_dev,
          grad_accum_steps=g_acc,
          total_steps=100,
          warmup_steps=10,
          decay_steps=10,
          muon_weight_decay=0.05,
      )
      (step, params, opt_state), tx, shardings = init_loom_v4_train_state(cfg, tcfg, mesh)
      flops_per_tok = estimate_v4_step_flops_per_token(cfg, params)
      train_step = make_loom_v4_train_step(cfg, tcfg, tx, mesh, shardings, use_donor_inputs=False)

      xb = jax.random.randint(
          jax.random.PRNGKey(7), (g_acc, n_dev * b_dev, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32
      )
      yb = jnp.roll(xb, -1, axis=-1)

      # Warmup + compile
      t_c0 = time.perf_counter()
      step, params, opt_state, m = train_step(step, params, opt_state, xb, yb)
      jax.block_until_ready(m["loss"])
      compile_s = time.perf_counter() - t_c0

      # Measure 5 steady steps
      n_bench = 5
      t0 = time.perf_counter()
      for _ in range(n_bench):
        step, params, opt_state, m = train_step(step, params, opt_state, xb, yb)
      jax.block_until_ready(m["loss"])
      dt = (time.perf_counter() - t0) / n_bench

      tok_per_step = g_acc * n_dev * b_dev * cfg.seq_len
      tok_s = tok_per_step / dt
      achieved_tflops = (tok_s * flops_per_tok) / 1e12
      mfu_pct = 100.0 * achieved_tflops / peak_tflops
      row = dict(
          splash_bs=bs, batch_per_dev=b_dev, grad_accum=g_acc, remat=remat,
          compile_s=round(compile_s, 1), step_ms=round(dt * 1e3, 1),
          tok_s=int(tok_s), tflops=round(achieved_tflops, 1), mfu_pct=round(mfu_pct, 2),
      )
      results.append(row)
      print(
          f"  bs={bs:3d} B={b_dev:2d} acc={g_acc} remat={remat:6s} | "
          f"compile={compile_s:5.1f}s | {dt * 1e3:6.1f} ms/step | {tok_s:8,.0f} tok/s | "
          f"{achieved_tflops:5.1f} TFLOP/s | MFU={mfu_pct:5.2f}%",
          flush=True,
      )
      del step, params, opt_state, train_step, xb, yb
    except Exception as exc:
      print(f"  bs={bs:3d} B={b_dev:2d} acc={g_acc} remat={remat:6s} | FAILED: {type(exc).__name__}: {str(exc)[:140]}", flush=True)

  if results:
    best = max(results, key=lambda r: r["mfu_pct"])
    print(f"\n>>> BEST CONFIG: {best}", flush=True)


# =============================================================================
# Action 3: Pretokenized HF Dataset Loader + Training Loop + HF Checkpoint Sync
# =============================================================================
class PretokenizedHFDataset:
  """Zero-overhead memmap dataset downloaded from Hugging Face dataset repo."""

  def __init__(self, hf_repo: str, cache_dir: Path, token: str | None, seq_len: int):
    from huggingface_hub import hf_hub_download

    self.hf_repo = hf_repo
    self.cache_dir = cache_dir
    self.cache_dir.mkdir(parents=True, exist_ok=True)
    self.seq_len = seq_len

    m_path = Path(hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename="manifest.json", token=token, local_dir=str(cache_dir)))
    self.manifest = json.loads(m_path.read_text(encoding="utf-8"))
    self.vocab_size = int(self.manifest["small_vocab_size"])
    self.eos_id = int(self.manifest.get("small_eos_id", 0))

    self.train_arrays: list[np.memmap] = []
    for sh in self.manifest["train_shards"]:
      p = Path(hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=sh["small_ids"], token=token, local_dir=str(cache_dir)))
      arr = np.memmap(p, dtype=np.uint16, mode="r", shape=(int(sh["n_tokens"]),))
      self.train_arrays.append(arr)
    self.train_lengths = [int(a.size) for a in self.train_arrays]

    self.val_array: np.memmap | None = None
    if self.manifest.get("val"):
      vp = Path(hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=self.manifest["val"]["small_ids"], token=token, local_dir=str(cache_dir)))
      self.val_array = np.memmap(vp, dtype=np.uint16, mode="r", shape=(int(self.manifest["val"]["n_tokens"]),))

    print(
        f"[data] Loaded HF dataset {hf_repo}: {len(self.train_arrays)} train shard(s) "
        f"({sum(self.train_lengths):,d} tok), val={self.val_array.size if self.val_array is not None else 0:,d} tok, "
        f"vocab={self.vocab_size}, eos={self.eos_id}",
        flush=True,
    )

  def sample_train_batch(self, rng: np.random.Generator, grad_accum: int, global_batch: int) -> tuple[np.ndarray, np.ndarray]:
    n_seq = grad_accum * global_batch
    win = self.seq_len + 1
    x = np.empty((n_seq, self.seq_len), dtype=np.int32)
    y = np.empty((n_seq, self.seq_len), dtype=np.int32)
    weights = np.array(self.train_lengths, dtype=np.float64)
    probs = weights / weights.sum()
    shard_ids = rng.choice(len(self.train_arrays), size=n_seq, p=probs)
    for i, si in enumerate(shard_ids):
      arr = self.train_arrays[int(si)]
      off = int(rng.integers(0, arr.size - win))
      seg = arr[off : off + win].astype(np.int32)
      x[i] = seg[:-1]
      y[i] = seg[1:]
    return x.reshape(grad_accum, global_batch, self.seq_len), y.reshape(grad_accum, global_batch, self.seq_len)

  def iter_val_batches(self, global_batch: int, n_steps: int) -> list[tuple[np.ndarray, np.ndarray]]:
    assert self.val_array is not None
    win = self.seq_len + 1
    max_wins = (self.val_array.size - 1) // self.seq_len
    out = []
    idx = 0
    for _ in range(n_steps):
      x = np.empty((global_batch, self.seq_len), dtype=np.int32)
      y = np.empty((global_batch, self.seq_len), dtype=np.int32)
      for b in range(global_batch):
        off = (idx % max_wins) * self.seq_len
        seg = self.val_array[off : off + win].astype(np.int32)
        x[b] = seg[:-1]
        y[b] = seg[1:]
        idx += 1
      out.append((x, y))
    return out


def _sync_ckpt_to_hf(
    ckpt_path: Path,
    metrics_path: Path,
    hf_ckpt_repo: str,
    run_name: str,
    step: int,
    token: str | None,
) -> None:
  if not token or not hf_ckpt_repo:
    return
  from huggingface_hub import HfApi

  api = HfApi(token=token)
  api.create_repo(repo_id=hf_ckpt_repo, repo_type="model", exist_ok=True, private=False)
  t0 = time.perf_counter()
  api.upload_folder(
      repo_id=hf_ckpt_repo,
      repo_type="model",
      folder_path=str(ckpt_path),
      path_in_repo=f"{run_name}/{ckpt_path.name}",
      commit_message=f"[{run_name}] save Orbax checkpoint step {step}",
  )
  if metrics_path.is_file():
    api.upload_file(
        repo_id=hf_ckpt_repo,
        repo_type="model",
        path_or_fileobj=str(metrics_path),
        path_in_repo=f"{run_name}/metrics.jsonl",
        commit_message=f"[{run_name}] update metrics.jsonl @ step {step}",
    )
  print(f"[hf-ckpt] Uploaded {run_name}/{ckpt_path.name} -> https://huggingface.co/{hf_ckpt_repo} ({time.perf_counter() - t0:.1f}s)", flush=True)


def _download_latest_ckpt_from_hf(
    hf_ckpt_repo: str,
    run_name: str,
    local_ckpt_dir: Path,
    metrics_path: Path,
    token: str | None,
) -> None:
  if not hf_ckpt_repo:
    return
  from huggingface_hub import HfApi, hf_hub_download, snapshot_download

  tok = token or None
  api = HfApi(token=tok)
  try:
    files = api.list_repo_files(repo_id=hf_ckpt_repo, repo_type="model")
  except Exception as exc:
    print(f"[hf-resume] Warning: failed to list {hf_ckpt_repo}: {exc}", flush=True)
    return

  # Restore historical metrics.jsonl if missing locally so future uploads append instead of overwriting.
  metrics_remote = f"{run_name}/metrics.jsonl"
  if (not metrics_path.is_file()) and (metrics_remote in files):
    try:
      dl_m = Path(
          hf_hub_download(repo_id=hf_ckpt_repo, repo_type="model", filename=metrics_remote, token=tok)
      )
      metrics_path.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(dl_m, metrics_path)
      print(f"[hf-resume] Restored {metrics_remote} -> {metrics_path}", flush=True)
    except Exception as exc:
      print(f"[hf-resume] Warning: failed to restore {metrics_remote}: {exc}", flush=True)

  prefix = f"{run_name}/step_"
  step_dirs = sorted({f.split("/", 2)[1] for f in files if f.startswith(prefix) and len(f.split("/")) >= 3})
  if not step_dirs:
    return
  latest = step_dirs[-1]
  target = local_ckpt_dir / latest
  if (target / "yam_ckpt_ready.json").is_file():
    return
  print(f"[hf-resume] Downloading {run_name}/{latest} from {hf_ckpt_repo} -> {target} ...", flush=True)
  stage_dir = local_ckpt_dir.parent / "_hf_stage"
  shutil.rmtree(stage_dir, ignore_errors=True)
  try:
    snapshot_download(
        repo_id=hf_ckpt_repo,
        repo_type="model",
        allow_patterns=[f"{run_name}/{latest}/*", f"{run_name}/{latest}/**"],
        local_dir=str(stage_dir),
        token=tok,
    )
    src = stage_dir / run_name / latest
    if src.is_dir():
      shutil.rmtree(target, ignore_errors=True)
      local_ckpt_dir.mkdir(parents=True, exist_ok=True)
      shutil.move(str(src), str(target))
  finally:
    shutil.rmtree(stage_dir, ignore_errors=True)


def _ensure_donor_bundle(args: argparse.Namespace, token: str | None) -> DonorArtifactBundle:
  donor_dir = Path(args.donor_dir)
  manifest_f = donor_dir / "qwen4_donor_manifest.json"
  if not manifest_f.is_file() and args.donor_hf_repo:
    from huggingface_hub import snapshot_download

    donor_dir.mkdir(parents=True, exist_ok=True)
    print(f"[donor] Downloading {args.donor_hf_repo} -> {donor_dir} ...", flush=True)
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=args.donor_hf_repo,
        repo_type="dataset",
        local_dir=str(donor_dir),
        token=token,
    )
    print(f"[donor] Downloaded donor bundle in {time.perf_counter() - t0:.1f}s", flush=True)

  bundle = DonorArtifactBundle.discover(
      [donor_dir],
      preload_to_ram=args.preload_donor,
      gather_workers=args.gather_workers,
      overtok_workers=args.overtok_workers,
  )
  print(f"[donor] {bundle.summary()}", flush=True)
  return bundle


def run_training(args: argparse.Namespace) -> None:
  token = _resolve_hf_token(args.hf_token)
  run_name = args.run_name or f"v4_{args.preset}_{args.mode}"
  work_dir = Path(args.work_dir) / run_name
  ckpt_dir = work_dir / "checkpoints"
  data_cache = Path(args.work_dir) / "data_cache"
  metrics_path = work_dir / "metrics.jsonl"
  ckpt_dir.mkdir(parents=True, exist_ok=True)

  # Persistent JAX compilation cache
  jax_cache = Path(args.work_dir) / ".jax_cache"
  jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(jax_cache))

  avail_ram = available_host_ram_gib()
  print(f"[sys] Host CPUs={os.cpu_count()} | Avail RAM={avail_ram:.1f} GiB" if avail_ram else f"[sys] Host CPUs={os.cpu_count()}", flush=True)

  donor_bundle: DonorArtifactBundle | None = None
  pretok_hf_ds: PretokenizedHFDataset | None = None
  use_donor_inputs = False

  if args.use_donor:
    donor_bundle = _ensure_donor_bundle(args, token)
    if donor_bundle.over_tok is None:
      raise RuntimeError(f"Donor bundle in {args.donor_dir} missing OverTokenizer (qwen4_donor_manifest.json)!")
    eff_vocab = int(donor_bundle.small_vocab_size or donor_bundle.over_tok.small_bpe.vocab_size)
    eff_eos = int(donor_bundle.over_tok.small_eos_id) if donor_bundle.over_tok.small_eos_id is not None else 0
    eff_donor_dim = int(donor_bundle.donor_embed_dim) if donor_bundle.has_donor_embed else 0
    eff_use_engram = bool(donor_bundle.has_engram)
    use_donor_inputs = bool(eff_donor_dim > 0 or eff_use_engram)
  else:
    pretok_hf_ds = PretokenizedHFDataset(args.hf_data_repo, data_cache, token, seq_len=args.seq_len)
    eff_vocab = pretok_hf_ds.vocab_size
    eff_eos = pretok_hf_ds.eos_id
    eff_donor_dim = 0
    eff_use_engram = False
    use_donor_inputs = False

  cfg = build_v4_config(
      args.mode,
      preset=args.preset,
      vocab_size=eff_vocab,
      seq_len=args.seq_len,
      chunk_size=args.chunk_size,
      attn_backend=args.attn_backend,
      splash_block_size=args.splash_block_size,
      remat_trunk_blocks=args.remat,
      remat_mamba3_subchunks=args.remat_mamba3_subchunks,
      use_mamba3_pallas=args.use_mamba3_pallas,
      use_external_engram=eff_use_engram,
      donor_embed_dim=eff_donor_dim,
      eos_token_id=eff_eos,
  )
  tcfg = TrainConfig(
      batch_size_per_device=args.batch_per_dev,
      grad_accum_steps=args.grad_accum,
      total_steps=args.total_steps,
      warmup_steps=args.warmup_steps,
      decay_steps=args.decay_steps,
      muon_lr=args.muon_lr,
      adamw_lr=args.adamw_lr,
      muon_weight_decay=0.05,
      grad_clip_norm=1.0,
      seed=args.seed,
      log_every=args.log_every,
      ckpt_every=args.ckpt_every,
      ckpt_dir=str(ckpt_dir),
      keep_last_n_ckpts=args.keep_last_n_ckpts,
  )

  mesh = Mesh(np.array(jax.devices()), ("data",))
  dev_kind, peak_tflops = _detect_tpu_peak_tflops()
  (step, params, opt_state), tx, shardings = init_loom_v4_train_state(cfg, tcfg, mesh)
  counts = count_v4_parameters(params)
  flops_per_tok = estimate_v4_step_flops_per_token(cfg, params)

  print(f"\n=== Loom-YAM v4 Colab TPU Training: {run_name} ===", flush=True)
  print(f"  Preset / Device : {args.preset} | {mesh.size}x {dev_kind} (peak {peak_tflops:.1f} TFLOP/s BF16)", flush=True)
  print(f"  Mode / KV taps  : {args.mode} | taps={cfg.kv_write_after_exec_blocks} | point={cfg.kv_write_point}", flush=True)
  print(f"  Splash / Remat  : splash_bs={cfg.splash_block_size} | remat={cfg.remat_trunk_blocks} | cvjp={cfg.should_use_custom_vjp_scan}", flush=True)
  print(f"  Donor / Engram  : use_donor={use_donor_inputs} | donor_dim={cfg.donor_embed_dim} | ext_engram={cfg.use_external_engram} | vocab={cfg.vocab_size:,d} | eos={cfg.eos_token_id}", flush=True)
  print(f"  Batch           : B/dev={args.batch_per_dev} x dev={mesh.size} x accum={args.grad_accum} = {args.batch_per_dev * mesh.size * args.grad_accum} seqs ({args.batch_per_dev * mesh.size * args.grad_accum * cfg.seq_len:,d} tok/step)", flush=True)
  print(f"  Params          : total={counts['total']/1e6:.2f}M | dense={counts['dense_non_lookup']/1e6:.2f}M | ve_sparse={counts['ve_tables_sparse']/1e6:.2f}M", flush=True)
  print(f"  Arch signature  : {json.dumps(loom_v4_arch_signature(cfg))}", flush=True)

  resumed = False
  if args.auto_resume:
    _download_latest_ckpt_from_hf(args.hf_ckpt_repo, run_name, ckpt_dir, metrics_path, token)
    cand = resolve_resume_checkpoint(
        auto_resume_latest=True, search_dirs=[ckpt_dir], ckpt_dir=ckpt_dir, model_cfg=cfg, verbose=True
    )
    if cand is not None:
      step, params, opt_state = restore_checkpoint(cand.path, step, params, opt_state)
      resumed = True
      print(f"[resume] Restored step={int(step)} from {cand.path}", flush=True)

  if args.min_resume_step > 0 and int(step) < args.min_resume_step:
    raise RuntimeError(
        f"Expected resume step >= {args.min_resume_step}, got step={int(step)} (refusing to restart from scratch!)"
    )

  if (not resumed) and args.warmstart_lm_head and donor_bundle is not None:
    params = apply_svd_lm_head_warmstart(params, donor_bundle, cfg)

  train_step = make_loom_v4_train_step(cfg, tcfg, tx, mesh, shardings, use_donor_inputs=use_donor_inputs)
  eval_step = make_loom_v4_eval_step(cfg, mesh, shardings[1], use_donor_inputs=use_donor_inputs)

  start_step = int(step)
  global_batch = mesh.size * args.batch_per_dev
  tok_per_step = args.grad_accum * global_batch * cfg.seq_len

  # Build fixed deterministic val batches (paired A/B evaluation across post_loop & control_pre_attn!)
  val_id_batches: list[Any] = []
  if donor_bundle is not None and donor_bundle.pretok_dir is not None and donor_bundle.pretok_val is not None:
    val_sampler = PreTokSplitSampler(donor_bundle.pretok_dir, donor_bundle.pretok_val, cfg.seq_len, seed=args.seed + 999)
    val_id_batches = val_sampler.deterministic_eval_batches(global_batch, args.eval_steps)
    print(f"[val] Loaded fixed {len(val_id_batches)}x{global_batch} deterministic 8K val batches ({len(val_id_batches)*global_batch*cfg.seq_len:,d} tok)", flush=True)
  elif pretok_hf_ds is not None and pretok_hf_ds.val_array is not None:
    val_id_batches = pretok_hf_ds.iter_val_batches(global_batch, args.eval_steps)

  def _run_eval(cur_step: int, cur_params: Any) -> None:
    if not val_id_batches:
      return
    ev_pairs = []
    for vb in val_id_batches:
      if use_donor_inputs:
        vx, vy, vu2, vu1, vu0 = vb
        assert donor_bundle is not None
        vde, ve23 = donor_bundle.gather_donor_tensors(
            vu2, vu1, vu0, want_donor_embed=(cfg.donor_embed_dim > 0), want_engram=cfg.use_external_engram
        )
        vl, vc = eval_step(cur_params, vx, vy, vde, ve23)
      else:
        vx, vy = vb[0], vb[1]
        vl, vc = eval_step(cur_params, vx, vy)
      ev_pairs.append((float(vl), int(vc)))
    val_loss, val_toks = v4_window_loss(ev_pairs)
    print(f"  [eval @ step {cur_step:6d}] val_loss={val_loss:.4f} ({val_toks:,d} tok)", flush=True)
    with open(metrics_path, "a", encoding="utf-8") as fp:
      fp.write(json.dumps({"step": cur_step, "val_loss": round(val_loss, 5), "mode": args.mode, "preset": args.preset}) + "\n")

  win_losses: list[tuple[Any, Any]] = []
  data_wait_s = 0.0
  t_session0 = time.perf_counter()
  t_win = t_session0

  if args.use_donor:
    assert donor_bundle is not None and donor_bundle.over_tok is not None
    stage2_start = max(args.warmup_steps, args.total_steps - args.decay_steps)
    if args.data_mode == "pretok" and donor_bundle.pretok_dir is not None and donor_bundle.pretok_train is not None:
      train_sampler: Any = PreTokSplitSampler(donor_bundle.pretok_dir, donor_bundle.pretok_train, cfg.seq_len, seed=args.seed)
    else:
      train_sampler = LiveOverTokStreamSampler(
          DEFAULT_DATA_MIX,
          over_tok=donor_bundle.over_tok,
          vocab_size=cfg.vocab_size,
          seq_len=cfg.seq_len,
          seed=args.seed,
          hf_token=token,
          num_workers=args.overtok_workers,
          stage2_start_step=stage2_start,
          max_doc_tokens=16_384,
          shuffle_buffer_windows=args.shuffle_buffer_windows,
          split_role="train",
      )
    if start_step > 0:
      train_sampler.reset_for_step(start_step)

    loader = LoomDonorPrefetchLoader(
        sampler=train_sampler,
        donor=donor_bundle,
        grad_accum=args.grad_accum,
        global_batch=global_batch,
        want_donor_embed=(cfg.donor_embed_dim > 0),
        want_engram=cfg.use_external_engram,
        use_donor_inputs=use_donor_inputs,
        start_step=start_step,
        total_steps=args.total_steps,
        prefetch_batches=args.prefetch_batches,
        async_gather=args.async_gather,
    )
    print(
        f"[data] Live OverTokenizer prefetch ready: prefetch_batches={args.prefetch_batches} | "
        f"async_gather={loader.async_gather} | overtok_workers={args.overtok_workers} | gather_workers={donor_bundle.gather_workers}",
        flush=True,
    )
    try:
      with loader:
        for cur_step in range(start_step + 1, args.total_steps + 1):
          td0 = time.perf_counter()
          batch = loader.next_batch(cur_step)
          data_wait_s += time.perf_counter() - td0
          if use_donor_inputs:
            xb, yb, deb, e23b = batch
            step, params, opt_state, m = train_step(step, params, opt_state, xb, yb, deb, e23b)
          else:
            xb, yb = batch
            step, params, opt_state, m = train_step(step, params, opt_state, xb, yb)
          win_losses.append((m["loss"], m["valid_tokens"]))

          hit_time_cap = (
              args.max_minutes > 0 and ((time.perf_counter() - t_session0) / 60.0 >= args.max_minutes)
          )
          is_last = (cur_step == args.total_steps) or hit_time_cap

          if cur_step % args.log_every == 0 or cur_step == start_step + 1 or is_last:
            host_pairs = [(float(l), int(c)) for l, c in win_losses]
            dt = max(time.perf_counter() - t_win, 1e-6)
            n_steps_win = len(host_pairs)
            mean_loss, _ = v4_window_loss(host_pairs)
            tok_s = (n_steps_win * tok_per_step) / dt
            mfu_pct = 100.0 * (tok_s * flops_per_tok / 1e12) / peak_tflops
            gnorm = float(m["grad_norm"])
            avg_wait_ms = (data_wait_s / max(n_steps_win, 1)) * 1e3
            rec = {
                "step": cur_step,
                "tokens_seen": cur_step * tok_per_step,
                "train_loss": round(mean_loss, 5),
                "grad_norm": round(gnorm, 4),
                "tok_s": int(tok_s),
                "mfu_pct": round(mfu_pct, 2),
                "data_wait_ms": round(avg_wait_ms, 1),
                "mode": args.mode,
                "preset": args.preset,
            }
            print(
                f"step {cur_step:6d}/{args.total_steps} ({cur_step * tok_per_step / 1e6:6.1f}M tok) | "
                f"loss={mean_loss:.4f} | gnorm={gnorm:.3f} | {tok_s:8,.0f} tok/s | "
                f"MFU={mfu_pct:5.2f}% | data_wait={avg_wait_ms:5.1f}ms",
                flush=True,
            )
            with open(metrics_path, "a", encoding="utf-8") as fp:
              fp.write(json.dumps(rec) + "\n")
            win_losses.clear()
            data_wait_s = 0.0
            t_win = time.perf_counter()

          if val_id_batches and (cur_step % args.eval_every == 0 or is_last):
            _run_eval(cur_step, params)
            t_win = time.perf_counter()

          if args.ckpt_every > 0 and (cur_step % args.ckpt_every == 0 or is_last):
            saved = save_checkpoint(
                ckpt_dir, cur_step, params, opt_state, model_cfg=cfg,
                extra_meta={"mode": args.mode, "preset": args.preset, "run_name": run_name},
                keep_last_n=args.keep_last_n_ckpts,
            )
            print(f"[ckpt] Saved Orbax checkpoint -> {saved}", flush=True)
            if not args.no_hf_upload:
              _sync_ckpt_to_hf(saved, metrics_path, args.hf_ckpt_repo, run_name, cur_step, token)
            t_win = time.perf_counter()

          if hit_time_cap:
            elapsed_m = (time.perf_counter() - t_session0) / 60.0
            print(f"[session-cap] Reached {elapsed_m:.1f}m >= --max-minutes {args.max_minutes:.1f}m at step {cur_step}. Exiting cleanly.", flush=True)
            break
    finally:
      donor_bundle.close()
    return

  # Legacy no-donor pretokenized path
  assert pretok_hf_ds is not None
  rng = np.random.default_rng(args.seed + start_step * 31)
  for cur_step in range(start_step + 1, args.total_steps + 1):
    xb, yb = pretok_hf_ds.sample_train_batch(rng, args.grad_accum, global_batch)
    step, params, opt_state, m = train_step(step, params, opt_state, xb, yb)
    win_losses.append((m["loss"], m["valid_tokens"]))

    hit_time_cap = (
        args.max_minutes > 0 and ((time.perf_counter() - t_session0) / 60.0 >= args.max_minutes)
    )
    is_last = (cur_step == args.total_steps) or hit_time_cap

    if cur_step % args.log_every == 0 or cur_step == start_step + 1 or is_last:
      host_pairs = [(float(l), int(c)) for l, c in win_losses]
      dt = max(time.perf_counter() - t_win, 1e-6)
      n_steps_win = len(host_pairs)
      mean_loss, _ = v4_window_loss(host_pairs)
      tok_s = (n_steps_win * tok_per_step) / dt
      mfu_pct = 100.0 * (tok_s * flops_per_tok / 1e12) / peak_tflops
      gnorm = float(m["grad_norm"])
      rec = {
          "step": cur_step,
          "train_loss": round(mean_loss, 5),
          "grad_norm": round(gnorm, 4),
          "tok_s": int(tok_s),
          "mfu_pct": round(mfu_pct, 2),
          "mode": args.mode,
          "preset": args.preset,
      }
      print(
          f"step {cur_step:6d}/{args.total_steps} | loss={mean_loss:.4f} | gnorm={gnorm:.3f} "
          f"| {tok_s:8,.0f} tok/s | MFU={mfu_pct:5.2f}%",
          flush=True,
      )
      with open(metrics_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec) + "\n")
      win_losses.clear()
      t_win = time.perf_counter()

    if val_id_batches and (cur_step % args.eval_every == 0 or is_last):
      _run_eval(cur_step, params)
      t_win = time.perf_counter()

    if args.ckpt_every > 0 and (cur_step % args.ckpt_every == 0 or is_last):
      saved = save_checkpoint(
          ckpt_dir, cur_step, params, opt_state, model_cfg=cfg,
          extra_meta={"mode": args.mode, "preset": args.preset, "run_name": run_name},
          keep_last_n=args.keep_last_n_ckpts,
      )
      print(f"[ckpt] Saved Orbax checkpoint -> {saved}", flush=True)
      if not args.no_hf_upload:
        _sync_ckpt_to_hf(saved, metrics_path, args.hf_ckpt_repo, run_name, cur_step, token)
      t_win = time.perf_counter()

    if hit_time_cap:
      elapsed_m = (time.perf_counter() - t_session0) / 60.0
      print(f"[session-cap] Reached {elapsed_m:.1f}m >= --max-minutes {args.max_minutes:.1f}m at step {cur_step}. Exiting cleanly.", flush=True)
      break


# =============================================================================
# Action 4: Component-Level TPU v6e Performance Breakdown Profiler
# =============================================================================
def _time_jitted(fn, *args, n_warmup: int = 2, n_iters: int = 6) -> float:
  for _ in range(n_warmup):
    out = fn(*args)
    jax.block_until_ready(out)
  t0 = time.perf_counter()
  for _ in range(n_iters):
    out = fn(*args)
  jax.block_until_ready(out)
  return (time.perf_counter() - t0) * 1e3 / n_iters


def run_profile_breakdown(args: argparse.Namespace) -> None:
  from yam.loom_v3 import Mamba3MixerV3, SwiGLUFFNCoreV3, make_doc_ids_and_positions
  from yam.loom_v4 import (
      LoomV4YOCOCoda,
      _apply_trunk_block_v4,
      _sinkless_joint_chunk_attn_v4,
      make_zero_v4_trunk_boundary,
  )

  dev_kind, peak_tflops = _detect_tpu_peak_tflops()
  jax_cache = Path(args.work_dir) / ".jax_cache"
  jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(jax_cache))
  mesh = Mesh(np.array(jax.devices()), ("data",))
  b = args.batch_per_dev
  cfg = build_v4_config(
      args.mode,
      preset=args.preset,
      seq_len=args.seq_len,
      chunk_size=args.chunk_size,
      attn_backend=args.attn_backend,
      splash_block_size=args.splash_block_size,
      remat_trunk_blocks=args.remat,
      remat_mamba3_subchunks=args.remat_mamba3_subchunks,
      use_mamba3_pallas=args.use_mamba3_pallas,
      use_external_engram=False,
      donor_embed_dim=0,
  )
  w = cfg.chunk_size
  m_chunks = cfg.n_chunks
  n_eb = cfg.n_exec_trunk_blocks
  n_calls = m_chunks * n_eb
  print(
      f"=== Loom-YAM v4 TPU Component Breakdown (B={b}, T={cfg.seq_len}, W={w}, "
      f"m_chunks={m_chunks}, n_exec_blocks={n_eb}, total_block_calls={n_calls}, "
      f"remat={cfg.remat_trunk_blocks}, splash_bs={cfg.splash_block_size}, dev={dev_kind}) ===",
      flush=True,
  )

  model = LoomYAMv4Model(cfg)
  xb = jax.random.randint(jax.random.PRNGKey(1), (b, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32)
  yb = jnp.roll(xb, -1, axis=-1)
  params_f32 = jax.jit(lambda k, xi: model.init(k, xi)["params"])(jax.random.PRNGKey(2), xb[:, :w])
  params = jax.tree.map(lambda x: x.astype(jnp.float32 if x.size <= 65_536 else cfg.dtype), params_f32)

  # 1. Full train_step (with Muon/AdamW)
  tcfg = TrainConfig(
      batch_size_per_device=b, grad_accum_steps=1, total_steps=100, warmup_steps=10, decay_steps=10, muon_weight_decay=0.05
  )
  (step, p_tr, opt_tr), tx, shardings = init_loom_v4_train_state(cfg, tcfg, mesh)
  train_step = make_loom_v4_train_step(cfg, tcfg, tx, mesh, shardings, use_donor_inputs=False)
  xb_g = xb[None, ...]
  yb_g = yb[None, ...]
  for _ in range(2):
    step, p_tr, opt_tr, m_tr = train_step(step, p_tr, opt_tr, xb_g, yb_g)
    jax.block_until_ready(m_tr["loss"])
  t0 = time.perf_counter()
  for _ in range(5):
    step, p_tr, opt_tr, m_tr = train_step(step, p_tr, opt_tr, xb_g, yb_g)
  jax.block_until_ready(m_tr["loss"])
  ms_train_step = (time.perf_counter() - t0) * 1e3 / 5
  del step, p_tr, opt_tr, train_step
  print(f"  [1] Full train_step (FWD+BWD+Muon/AdamW)       : {ms_train_step:7.2f} ms ({b*cfg.seq_len/(ms_train_step/1e3):,.0f} tok/s)", flush=True)

  # 2. Model FWD vs FWD+BWD (custom_vjp=True vs False)
  fwd_fn = jax.jit(lambda p, x, y: model.apply({"params": p}, x, targets=y, use_custom_vjp=True))
  vg_cvjp = jax.jit(jax.value_and_grad(lambda p, x, y: model.apply({"params": p}, x, targets=y, use_custom_vjp=True)))
  ms_fwd = _time_jitted(fwd_fn, params, xb, yb)
  ms_cvjp = _time_jitted(vg_cvjp, params, xb, yb)
  print(f"  [2] Model FWD only (custom_vjp=True)           : {ms_fwd:7.2f} ms", flush=True)
  print(f"  [3] Model FWD+BWD (custom_vjp=True, no opt)    : {ms_cvjp:7.2f} ms (opt overhead ≈ {ms_train_step - ms_cvjp:+.1f} ms)", flush=True)
  try:
    vg_raw = jax.jit(jax.value_and_grad(lambda p, x, y: model.apply({"params": p}, x, targets=y, use_custom_vjp=False)))
    ms_raw = _time_jitted(vg_raw, params, xb, yb)
    print(f"  [4] Model FWD+BWD (custom_vjp=False, raw scan) : {ms_raw:7.2f} ms (delta vs custom_vjp: {ms_raw - ms_cvjp:+.1f} ms)", flush=True)
  except Exception as exc:
    print(f"  [4] Model FWD+BWD (custom_vjp=False)           : FAILED ({type(exc).__name__}: {str(exc)[:100]})", flush=True)

  # 3. Coda + lm_head loss isolation
  from yam.loom_v3 import chunked_linear_cross_entropy
  coda = LoomV4YOCOCoda(cfg)
  coda_p = params["coda"]
  x_coda = jnp.zeros((m_chunks, b, w, cfg.d_model), dtype=jnp.float32)
  m_coda = jnp.zeros((m_chunks, b, w, cfg.loom_d_k, cfg.head_dim), dtype=cfg.m_dtype)
  k_glob = jnp.zeros((b, cfg.n_global_kv_groups, cfg.n_global_kv_heads, cfg.seq_len, cfg.head_dim), dtype=cfg.dtype)
  v_glob = jnp.zeros_like(k_glob)
  doc_ids, doc_pos = make_doc_ids_and_positions(xb, cfg.eos_token_id)
  doc_chunks = doc_ids.reshape(b, m_chunks, w).swapaxes(0, 1)
  pos_chunks = doc_pos.reshape(b, m_chunks, w).swapaxes(0, 1)
  loss_mask = (xb != cfg.eos_token_id).astype(jnp.float32)

  def _coda_loss(cp):
    h = coda.apply({"params": cp}, x_coda, m_coda, k_glob, v_glob, doc_chunks, pos_chunks, doc_ids)
    lm_w = cp["lm_head"]["kernel"].T
    return chunked_linear_cross_entropy(h, lm_w, yb, chunk_size=w, token_mask=loss_mask)

  ms_coda_f = _time_jitted(jax.jit(_coda_loss), coda_p)
  ms_coda_fb = _time_jitted(jax.jit(jax.value_and_grad(_coda_loss)), coda_p)
  print(f"  [5] Coda (4L) + lm_head CE loss                : FWD={ms_coda_f:6.2f} ms | FWD+BWD={ms_coda_fb:6.2f} ms", flush=True)

  # 4. Single Trunk Block (_apply_trunk_block_v4) x 104
  trunk_p = params["trunk"]
  cp0 = jax.tree.map(lambda a: a[0], trunk_p["trunk_cores"])
  ctrl0 = jax.tree.map(lambda a: a[0], trunk_p["exec_ctrls"])
  bnd = make_zero_v4_trunk_boundary(b, cfg)
  x_f32 = jnp.zeros((b, w, cfg.d_model), dtype=jnp.float32)
  m_s = jnp.zeros((b, w, cfg.loom_d_k, cfg.head_dim), dtype=cfg.m_dtype)
  ve_b = jnp.zeros((b, w, cfg.head_dim), dtype=cfg.dtype)
  doc_c = doc_ids[:, :w]
  pos_c = doc_pos[:, :w]
  prev_doc = jnp.zeros((b,), dtype=jnp.int32)
  prev_conv_doc = jnp.zeros((b, max(cfg.kv_conv_kernel - 1, 1)), dtype=jnp.int32)
  kg0 = k_glob[:, 0]
  vg0 = v_glob[:, 0]
  mp0 = jax.tree.map(lambda a: a[:, 0], bnd.prev_mamba)

  def _blk_loss(cp, ctrl, x_in, m_in):
    xo, mo, *_ = _apply_trunk_block_v4(
        cp, ctrl, x_in, m_in, ve_b, doc_c, pos_c, prev_doc, prev_conv_doc,
        bnd.prev_loc_doc, jnp.array(4, dtype=jnp.int32), jnp.array(2, dtype=jnp.int32),
        mp0, bnd.prev_m_shift[:, 0], bnd.prev_loc_k[:, 0], bnd.prev_loc_v[:, 0],
        bnd.prev_conv_k[:, 0], bnd.prev_conv_v[:, 0], kg0, vg0, doc_ids, cfg,
    )
    return jnp.mean(xo) + jnp.mean(mo.astype(jnp.float32))

  ms_blk_f = _time_jitted(jax.jit(_blk_loss), cp0, ctrl0, x_f32, m_s)
  ms_blk_fb = _time_jitted(jax.jit(jax.value_and_grad(_blk_loss, argnums=(0, 1, 2, 3))), cp0, ctrl0, x_f32, m_s)
  print(f"  [6] 1x TrunkBlock (x{n_calls:3d} = full seq)          : FWD={ms_blk_f:5.2f} ms ({ms_blk_f*n_calls:6.1f} ms) | FWD+BWD={ms_blk_fb:5.2f} ms ({ms_blk_fb*n_calls:6.1f} ms)", flush=True)

  # 5. Inside TrunkBlock: Mamba3, Splash Attn, SwiGLU-M FFN
  mamba_mod = Mamba3MixerV3(cfg.to_mamba_yam_cfg())
  u_m = jnp.zeros((b, w, cfg.d_model), dtype=cfg.dtype)
  def _mamba_l(mp, u):
    y, _ = mamba_mod.apply({"params": mp}, u, mp0, doc_c, prev_doc, method=Mamba3MixerV3.forward_chunk_doc)
    return jnp.mean(y.astype(jnp.float32))
  ms_m_f = _time_jitted(jax.jit(_mamba_l), cp0["mamba"], u_m)
  ms_m_fb = _time_jitted(jax.jit(jax.value_and_grad(_mamba_l, argnums=(0, 1))), cp0["mamba"], u_m)
  print(f"      ├─ Mamba3MixerV3 (x{n_calls:3d})                 : FWD={ms_m_f:5.2f} ms ({ms_m_f*n_calls:6.1f} ms) | FWD+BWD={ms_m_fb:5.2f} ms ({ms_m_fb*n_calls:6.1f} ms)", flush=True)

  q_a = jnp.zeros((b, cfg.n_heads, w, cfg.head_dim), dtype=cfg.dtype)
  kl_a = jnp.zeros((b, cfg.n_kv_heads, w, cfg.head_dim), dtype=cfg.dtype)
  vl_a = jnp.zeros_like(kl_a)
  def _attn_l(q, kl, vl, kg, vg):
    o = _sinkless_joint_chunk_attn_v4(
        q, bnd.prev_loc_k[:, 0], bnd.prev_loc_v[:, 0], kl, vl,
        kg, vg, doc_c, pos_c, bnd.prev_loc_doc, doc_ids, jnp.array(4, dtype=jnp.int32), cfg,
    )
    return jnp.mean(o.astype(jnp.float32))
  ms_a_f = _time_jitted(jax.jit(_attn_l), q_a, kl_a, vl_a, kg0, vg0)
  ms_a_fb = _time_jitted(jax.jit(jax.value_and_grad(_attn_l, argnums=(0, 1, 2, 3, 4))), q_a, kl_a, vl_a, kg0, vg0)
  print(f"      ├─ Trunk Splash Attn (x{n_calls:3d})             : FWD={ms_a_f:5.2f} ms ({ms_a_f*n_calls:6.1f} ms) | FWD+BWD={ms_a_fb:5.2f} ms ({ms_a_fb*n_calls:6.1f} ms)", flush=True)

  ffn_mod = SwiGLUFFNCoreV3(cfg, write_m=True)
  def _ffn_l(fp, u):
    dx, mv = ffn_mod.apply({"params": fp}, u)
    return jnp.mean(dx.astype(jnp.float32)) + jnp.mean(mv.astype(jnp.float32))
  ms_ffn_f = _time_jitted(jax.jit(_ffn_l), cp0["mamba_ffn"], x_f32)
  ms_ffn_fb = _time_jitted(jax.jit(jax.value_and_grad(_ffn_l, argnums=(0, 1))), cp0["mamba_ffn"], x_f32)
  print(f"      ├─ 2x SwiGLU-M FFN (x{n_calls:3d})               : FWD={2*ms_ffn_f:5.2f} ms ({2*ms_ffn_f*n_calls:6.1f} ms) | FWD+BWD={2*ms_ffn_fb:5.2f} ms ({2*ms_ffn_fb*n_calls:6.1f} ms)", flush=True)

  rem_f = ms_blk_f - ms_m_f - ms_a_f - 2 * ms_ffn_f
  rem_fb = ms_blk_fb - ms_m_fb - ms_a_fb - 2 * ms_ffn_fb
  print(f"      └─ Residual (m_stream/MRead/proj/XSA)    : FWD={rem_f:5.2f} ms ({rem_f*n_calls:6.1f} ms) | FWD+BWD={rem_fb:5.2f} ms ({rem_fb*n_calls:6.1f} ms)", flush=True)

  # 6. Check custom_vjp=False with remat="never" vs "selective", and chunk_size=512
  for r_mode in ("never", "selective"):
    for use_cv in (False, True):
      try:
        cfg_t = build_v4_config(
            args.mode, seq_len=args.seq_len, chunk_size=cfg.chunk_size, splash_block_size=args.splash_block_size,
            remat_trunk_blocks=r_mode, use_external_engram=False, donor_embed_dim=0,
        )
        m_t = LoomYAMv4Model(cfg_t)
        vg_t = jax.jit(jax.value_and_grad(lambda p, x, y: m_t.apply({"params": p}, x, targets=y, use_custom_vjp=use_cv)))
        ms_t = _time_jitted(vg_t, params, xb, yb)
        print(f"  [7] remat={r_mode:9s} custom_vjp={str(use_cv):5s}        : {ms_t:7.2f} ms ({b*cfg.seq_len/(ms_t/1e3):,.0f} tok/s)", flush=True)
      except Exception as exc:
        print(f"  [7] remat={r_mode:9s} custom_vjp={str(use_cv):5s}        : FAILED ({type(exc).__name__}: {str(exc)[:80]})", flush=True)

  if cfg.chunk_size == 256 and cfg.seq_len % 512 == 0:
    try:
      cfg512 = build_v4_config(
          args.mode, seq_len=args.seq_len, chunk_size=512, splash_block_size=args.splash_block_size,
          remat_trunk_blocks=args.remat, use_external_engram=False, donor_embed_dim=0,
      )
      m512 = LoomYAMv4Model(cfg512)
      vg512 = jax.jit(jax.value_and_grad(lambda p, x, y: m512.apply({"params": p}, x, targets=y, use_custom_vjp=False)))
      ms_512 = _time_jitted(vg512, params, xb, yb)
      print(f"  [8] chunk_size=512 (4 chk, custom_vjp=False)   : {ms_512:7.2f} ms (vs W=256: {ms_cvjp/ms_512:.2f}x)", flush=True)
    except Exception as exc:
      print(f"  [8] chunk_size=512                             : FAILED ({type(exc).__name__}: {str(exc)[:100]})", flush=True)

  print("=== Breakdown Complete ===", flush=True)


def run_pick_batch(args: argparse.Namespace) -> None:
  """Sweep B in (8, 16, 32) on the exact preset+donor graph and save fastest non-OOM (B, grad_accum)."""
  dev_kind, peak_tflops = _detect_tpu_peak_tflops()
  jax_cache = Path(args.work_dir) / ".jax_cache"
  jax_cache.mkdir(parents=True, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", str(jax_cache))
  mesh = Mesh(np.array(jax.devices()), ("data",))
  n_dev = mesh.size
  target_seqs = args.target_global_seqs
  use_donor = bool(args.use_donor)
  print(
      f"=== Picking Max-Throughput Batch (preset={args.preset}, mode={args.mode}, "
      f"use_donor={use_donor}, target_seqs={target_seqs}, dev={n_dev}x {dev_kind}) ===",
      flush=True,
  )

  candidates = [b for b in (8, 16, 32) if (target_seqs % (n_dev * b) == 0)]
  if not candidates:
    candidates = [args.batch_per_dev]

  results = []
  for b_dev in candidates:
    try:
      cfg = build_v4_config(
          args.mode,
          preset=args.preset,
          seq_len=args.seq_len,
          chunk_size=args.chunk_size,
          splash_block_size=args.splash_block_size,
          remat_trunk_blocks=args.remat,
          use_external_engram=use_donor,
          donor_embed_dim=2048 if use_donor else 0,
      )
      tcfg = TrainConfig(
          batch_size_per_device=b_dev,
          grad_accum_steps=1,
          total_steps=100,
          warmup_steps=10,
          decay_steps=10,
          muon_weight_decay=0.05,
      )
      (step, params, opt_state), tx, shardings = init_loom_v4_train_state(cfg, tcfg, mesh)
      flops_per_tok = estimate_v4_step_flops_per_token(cfg, params)
      train_step = make_loom_v4_train_step(cfg, tcfg, tx, mesh, shardings, use_donor_inputs=use_donor)

      xb = jax.random.randint(
          jax.random.PRNGKey(7), (1, n_dev * b_dev, cfg.seq_len), 1, cfg.vocab_size, dtype=jnp.int32
      )
      yb = jnp.roll(xb, -1, axis=-1)
      if use_donor:
        deb = jnp.zeros((1, n_dev * b_dev, cfg.seq_len, cfg.donor_embed_dim), dtype=jnp.float16)
        e23b = jnp.zeros((1, n_dev * b_dev, cfg.seq_len, cfg.external_engram_dim_23), dtype=jnp.float16)
        step_args = (xb, yb, deb, e23b)
      else:
        step_args = (xb, yb)

      t_c0 = time.perf_counter()
      for _ in range(2):
        step, params, opt_state, m = train_step(step, params, opt_state, *step_args)
        jax.block_until_ready(m["loss"])
      compile_s = time.perf_counter() - t_c0

      n_bench = 5
      t0 = time.perf_counter()
      for _ in range(n_bench):
        step, params, opt_state, m = train_step(step, params, opt_state, *step_args)
      jax.block_until_ready(m["loss"])
      dt = (time.perf_counter() - t0) / n_bench

      tok_s = (n_dev * b_dev * cfg.seq_len) / dt
      mfu_pct = 100.0 * (tok_s * flops_per_tok / 1e12) / peak_tflops
      g_acc = max(1, target_seqs // (n_dev * b_dev))
      row = dict(
          batch_per_dev=b_dev,
          grad_accum=g_acc,
          compile_s=round(compile_s, 1),
          step_ms=round(dt * 1e3, 1),
          tok_s=int(tok_s),
          mfu_pct=round(mfu_pct, 2),
      )
      results.append(row)
      print(
          f"  B={b_dev:2d} (accum={g_acc:2d}) | compile={compile_s:5.1f}s | "
          f"{dt * 1e3:6.1f} ms/mb | {tok_s:8,.0f} tok/s | MFU={mfu_pct:5.2f}%",
          flush=True,
      )
      del step, params, opt_state, train_step, step_args, xb, yb
    except Exception as exc:
      print(f"  B={b_dev:2d} | FAILED: {type(exc).__name__}: {str(exc)[:140]}", flush=True)

  if not results:
    best = dict(batch_per_dev=4, grad_accum=max(1, target_seqs // (n_dev * 4)), tok_s=0, mfu_pct=0.0)
  else:
    best = max(results, key=lambda r: r["tok_s"])
  out_p = Path(args.best_batch_out)
  out_p.parent.mkdir(parents=True, exist_ok=True)
  out_p.write_text(json.dumps({"best": best, "results": results}, indent=2) + "\n", encoding="utf-8")
  print(f"\n>>> SELECTED MAX-THROUGHPUT BATCH: {best} -> {out_p}", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser(description="Colab TPU Loom-YAM v4 Train / Ablation / Bench / Verify / Profile.")
  ap.add_argument("--action", choices=("test", "bench", "train", "profile", "pick-batch"), default="train")
  ap.add_argument("--target-global-seqs", type=int, default=128, help="Target global seqs/step (128x2048=262k tok)")
  ap.add_argument("--best-batch-out", default="/content/best_batch.json")
  ap.add_argument("--preset", choices=("ablation_8k_k3", "small_100m"), default="ablation_8k_k3")
  ap.add_argument("--mode", choices=("post_loop", "control_pre_attn", "control_post_block"), default="post_loop")
  ap.add_argument("--run-name", default=None)
  ap.add_argument("--use-donor", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--donor-hf-repo", default=DEFAULT_HF_DONOR_REPO)
  ap.add_argument("--donor-dir", default="/content/qwen4_donor_8k")
  ap.add_argument("--preload-donor", default="auto", choices=("auto", "true", "false"))
  ap.add_argument("--warmstart-lm-head", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--data-mode", choices=("live", "pretok"), default="live")
  ap.add_argument("--prefetch-batches", type=int, default=2)
  ap.add_argument("--async-gather", default="auto", choices=("auto", "true", "false"))
  ap.add_argument("--overtok-workers", type=int, default=8)
  ap.add_argument("--gather-workers", type=int, default=0)
  ap.add_argument("--shuffle-buffer-windows", type=int, default=512)
  ap.add_argument("--hf-data-repo", default=DEFAULT_HF_DATA_REPO)
  ap.add_argument("--hf-ckpt-repo", default=DEFAULT_HF_CKPT_REPO)
  ap.add_argument("--hf-token", default=None)
  ap.add_argument("--work-dir", default="/content/loom_v4_runs")
  ap.add_argument("--seq-len", type=int, default=2048)
  ap.add_argument("--chunk-size", type=int, default=256)
  ap.add_argument("--attn-backend", choices=("auto", "splash", "naive"), default="auto")
  ap.add_argument("--splash-block-size", type=int, default=256)
  ap.add_argument("--remat", choices=("auto", "always", "never", "selective"), default="always")
  ap.add_argument("--remat-mamba3-subchunks", action="store_true")
  ap.add_argument("--use-mamba3-pallas", action="store_true")
  ap.add_argument("--batch-per-dev", type=int, default=8)
  ap.add_argument("--grad-accum", type=int, default=16)
  ap.add_argument("--total-steps", type=int, default=4600, help="4600 x 262k tok/step = 1.206B tok (~20x 59.7M params)")
  ap.add_argument("--warmup-steps", type=int, default=200)
  ap.add_argument("--decay-steps", type=int, default=460)
  ap.add_argument("--muon-lr", type=float, default=1.5e-3)
  ap.add_argument("--adamw-lr", type=float, default=4e-4)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--log-every", type=int, default=10)
  ap.add_argument("--eval-every", type=int, default=250)
  ap.add_argument("--eval-steps", type=int, default=16)
  ap.add_argument("--ckpt-every", type=int, default=500)
  ap.add_argument("--keep-last-n-ckpts", type=int, default=2)
  ap.add_argument("--max-minutes", type=float, default=0.0, help="Graceful stop + save after N minutes (0=disabled)")
  ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
  ap.add_argument("--min-resume-step", type=int, default=0, help="Fail fast if restored step < N (guards against silent step-0 restarts)")
  ap.add_argument("--no-hf-upload", action="store_true")
  args = ap.parse_args()

  if args.action == "test":
    run_kernel_verification()
  elif args.action == "bench":
    run_mfu_benchmark(args)
  elif args.action == "profile":
    run_profile_breakdown(args)
  elif args.action == "pick-batch":
    run_pick_batch(args)
  else:
    run_training(args)
    # Bypass Python/libtpu/ThreadPoolExecutor atexit futex deadlocks after final HF upload completes.
    print("[done] Training finished cleanly; exiting process.", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
  main()
