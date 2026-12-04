"""Kaggle TPU v5e-8 training entrypoint for Yet Another Model (YAM).

Supports:
  - Memmapped uint16/uint32 binary token files (standard GPT-2 / FineWeb `.bin` format)
  - Synthetic token mode (`--synthetic`) for throughput benchmarking & smoke runs
  - Automatic Orbax checkpointing & Run-1 KV gradient stability diagnostics
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from yam.checkpoint import (
    compute_effective_session_minutes,
    resolve_resume_checkpoint,
    restore_checkpoint,
    restore_jax_compilation_cache,
    save_checkpoint,
    should_stop_for_session_limit,
)
from yam.config import TrainConfig, YAMConfig
from yam.model import count_parameters
from yam.train import init_train_state, make_data_mesh, make_train_step


class TokenStream:
  """Simple zero-copy memmapped token stream or synthetic random token generator."""

  def __init__(
      self,
      data_path: str | None,
      vocab_size: int,
      seq_len: int,
      token_dtype: str = "uint16",
      seed: int = 0,
  ):
    self.vocab_size = vocab_size
    self.seq_len = seq_len
    self.rng = np.random.default_rng(seed)
    if data_path is None:
      self.tokens = None
    else:
      dt = np.uint16 if token_dtype == "uint16" else np.uint32
      self.tokens = np.memmap(data_path, dtype=dt, mode="r")
      if len(self.tokens) <= seq_len + 1:
        raise ValueError(f"Token file too small: {len(self.tokens)} <= {seq_len + 1}")

  def sample_batch(self, grad_accum: int, global_batch: int) -> tuple[np.ndarray, np.ndarray]:
    total = grad_accum * global_batch
    if self.tokens is None:
      arr = self.rng.integers(0, self.vocab_size, size=(total, self.seq_len + 1), dtype=np.int32)
    else:
      max_start = len(self.tokens) - self.seq_len - 1
      starts = self.rng.integers(0, max_start, size=(total,))
      arr = np.stack([self.tokens[s : s + self.seq_len + 1] for s in starts], axis=0).astype(
          np.int32
      )
    x = arr[:, :-1].reshape(grad_accum, global_batch, self.seq_len)
    y = arr[:, 1:].reshape(grad_accum, global_batch, self.seq_len)
    return x, y


def main() -> None:
  session_t0 = time.perf_counter()

  parser = argparse.ArgumentParser(description="Train YAM on Kaggle TPU v5e-8 (or CPU smoke test)")
  parser.add_argument(
      "--preset",
      choices=["tiny", "small_150m", "150m", "medium_400m", "400m", "full_800m", "800m"],
      default="800m",
  )
  parser.add_argument("--data-bin", type=str, default=None, help="Path to memmapped token .bin file")
  parser.add_argument("--token-dtype", choices=["uint16", "uint32"], default="uint16")
  parser.add_argument(
      "--attn-backend", choices=["online_einsum", "splash", "coda_splash"], default="online_einsum"
  )
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument("--batch-per-device", type=int, default=16)
  parser.add_argument("--grad-accum", type=int, default=1)
  parser.add_argument("--kv-hop-gamma", type=float, default=1.0)
  parser.add_argument("--log-every", type=int, default=10)
  parser.add_argument("--ckpt-dir", type=str, default=None)
  parser.add_argument("--keep-last-n-ckpts", type=int, default=2)
  parser.add_argument("--resume-ckpt", type=str, default=None)
  parser.add_argument(
      "--auto-resume",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Auto-select newest compatible checkpoint across --ckpt-search-dirs and --ckpt-dir",
  )
  parser.add_argument(
      "--ckpt-search-dirs",
      type=str,
      nargs="*",
      default=["/kaggle/working/checkpoints", "/kaggle/input"],
      help="Directories (e.g. mounted Kaggle datasets) searched for newest compatible checkpoint",
  )
  parser.add_argument(
      "--load-weights-only",
      action="store_true",
      help="Restore only model params (fresh optimizer & step=0) for Stage-2 mid-training / SFT",
  )
  parser.add_argument(
      "--max-session-minutes",
      type=float,
      default=480.0,
      help="Graceful auto-checkpoint cutoff before Kaggle's 9h limit (<=0 disables)",
  )
  parser.add_argument(
      "--remaining-quota-hours",
      type=float,
      default=None,
      help="Remaining weekly Kaggle TPU quota in hours (stops safety-margin hours before 0)",
  )
  parser.add_argument(
      "--quota-safety-margin-hours",
      type=float,
      default=1.0,
      help="Safety margin in hours before --remaining-quota-hours runs out (default: 1.0h)",
  )
  args = parser.parse_args()

  mesh = make_data_mesh()
  n_devices = mesh.size
  print(f"JAX devices ({n_devices}): {jax.devices()}")

  model_cfg = YAMConfig.from_preset(
      args.preset, attn_backend=args.attn_backend, kv_hop_gamma=args.kv_hop_gamma
  )
  train_cfg = TrainConfig(
      batch_size_per_device=args.batch_per_device,
      grad_accum_steps=args.grad_accum,
      total_steps=args.steps,
      log_every=args.log_every,
      ckpt_dir=args.ckpt_dir or f"checkpoints/yam_{args.preset}",
      keep_last_n_ckpts=args.keep_last_n_ckpts,
      max_session_minutes=args.max_session_minutes if args.max_session_minutes > 0 else None,
      remaining_quota_hours=args.remaining_quota_hours,
      quota_safety_margin_hours=args.quota_safety_margin_hours,
  )

  effective_limit_min, limit_reason = compute_effective_session_minutes(
      max_session_minutes=train_cfg.max_session_minutes,
      remaining_quota_hours=train_cfg.remaining_quota_hours,
      quota_safety_margin_hours=train_cfg.quota_safety_margin_hours,
  )
  if effective_limit_min is not None:
    print(
        f"[session guard] will stop cleanly after {effective_limit_min:.1f} min "
        f"({effective_limit_min / 60.0:.2f} h) — {limit_reason}",
        flush=True,
    )
    if effective_limit_min <= 0.0:
      print(
          "[session guard] Effective budget is 0.0 min; exiting before init/compile to protect weekly TPU quota.",
          flush=True,
      )
      return

  cache_root = Path("/kaggle/working/.jax_cache" if Path("/kaggle/working").exists() else ".jax_cache")
  cache_dir, n_cached, cache_srcs = restore_jax_compilation_cache(
      cache_root, search_dirs=args.ckpt_search_dirs
  )
  if n_cached > 0:
    print(
        f"[jax cache] seeded {n_cached} cached XLA artifact(s) from "
        f"{[str(s) for s in cache_srcs]} -> {cache_dir}",
        flush=True,
    )

  state, optimizer, state_shardings = init_train_state(model_cfg, train_cfg, mesh)
  step, params, opt_state = state.step, state.params, state.opt_state

  selected_ckpt = resolve_resume_checkpoint(
      resume_ckpt_path=args.resume_ckpt,
      auto_resume_latest=args.auto_resume,
      search_dirs=args.ckpt_search_dirs,
      ckpt_dir=args.ckpt_dir,
      model_cfg=model_cfg,
      verbose=True,
  )
  if selected_ckpt is not None:
    step, params, opt_state = restore_checkpoint(
        selected_ckpt.path,
        step,
        params,
        opt_state,
        load_weights_only=args.load_weights_only,
    )
    mode_tag = "weights-only (fresh optimizer, step=0)" if args.load_weights_only else f"full state @ step {int(step)}"
    print(f"Resumed {mode_tag} from {selected_ckpt.path}", flush=True)

  counts = count_parameters(params)
  print(
      f"Initialized YAM ({args.preset}): backbone={counts['backbone_total']/1e6:.2f}M, "
      f"tn_gram={counts['tn_gram']/1e6:.2f}M, total={counts['total']/1e6:.2f}M"
  )

  train_step = make_train_step(model_cfg, train_cfg, optimizer, mesh, state_shardings)
  global_batch = train_cfg.batch_size_per_device * n_devices
  tokens_per_step = train_cfg.grad_accum_steps * global_batch * model_cfg.seq_len
  batch_sharding = NamedSharding(mesh, P(None, "data", None))

  stream = TokenStream(
      args.data_bin,
      vocab_size=model_cfg.vocab_size,
      seq_len=model_cfg.seq_len,
      token_dtype=args.token_dtype,
      seed=train_cfg.seed,
  )

  start_step = int(step)
  t0 = time.perf_counter()

  for i in range(start_step + 1, args.steps + 1):
    x_np, y_np = stream.sample_batch(train_cfg.grad_accum_steps, global_batch)
    x = jax.device_put(x_np, batch_sharding)
    y = jax.device_put(y_np, batch_sharding)
    step, params, opt_state, metrics = train_step(step, params, opt_state, x, y)

    is_first = i == start_step + 1
    if is_first or i % args.log_every == 0 or i == args.steps:
      jax.block_until_ready(metrics["loss"])
      dt = time.perf_counter() - t0
      n_steps_window = 1 if is_first else (args.log_every if i % args.log_every == 0 else i % args.log_every)
      tok_s = (tokens_per_step * n_steps_window) / max(dt, 1e-6)
      suffix = " (incl. JIT)" if is_first else ""
      print(
          f"step {int(step):5d} | loss {float(metrics['loss']):.4f} | "
          f"gnorm {float(metrics['grad_norm']):.3f} | "
          f"kv_g0/gL {float(metrics['kv_grad_ratio']):.3f} "
          f"({float(metrics['kv_grad_early']):.2e}/{float(metrics['kv_grad_late']):.2e}) | "
          f"{tok_s:,.0f} tok/s{suffix}",
          flush=True,
      )
      t0 = time.perf_counter()

    hit_limit, elapsed_min = should_stop_for_session_limit(session_t0, effective_limit_min)
    if hit_limit:
      print(
          f"Reached session/quota limit ({elapsed_min:.1f} min >= {effective_limit_min:.1f} min; "
          f"{limit_reason}) at step {int(step)}; saving checkpoint and exiting cleanly.",
          flush=True,
      )
      break

  if args.ckpt_dir and int(step) > start_step:
    out_dir = save_checkpoint(
        args.ckpt_dir,
        int(step),
        params,
        opt_state,
        model_cfg=model_cfg,
        extra_meta={"preset": args.preset},
        keep_last_n=train_cfg.keep_last_n_ckpts,
    )
    print(f"Saved checkpoint to {out_dir}")


if __name__ == "__main__":
  main()
