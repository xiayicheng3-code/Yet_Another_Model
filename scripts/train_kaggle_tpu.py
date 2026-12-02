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
  parser.add_argument("--resume-ckpt", type=str, default=None)
  parser.add_argument(
      "--max-session-minutes",
      type=float,
      default=480.0,
      help="Graceful auto-checkpoint cutoff before Kaggle's 9h limit (<=0 disables)",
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
      max_session_minutes=args.max_session_minutes if args.max_session_minutes > 0 else None,
  )

  state, optimizer, state_shardings = init_train_state(model_cfg, train_cfg, mesh)
  step, params, opt_state = state.step, state.params, state.opt_state

  if args.resume_ckpt:
    import orbax.checkpoint as ocp

    ckptr = ocp.StandardCheckpointer()
    restored = ckptr.restore(
        Path(args.resume_ckpt).resolve(),
        target={"step": step, "params": params, "opt_state": opt_state},
    )
    step, params, opt_state = restored["step"], restored["params"], restored["opt_state"]
    print(f"Resumed from {args.resume_ckpt} at step {int(step)}")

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
  session_t0 = time.perf_counter()
  t0 = session_t0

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

    if train_cfg.max_session_minutes is not None:
      elapsed_min = (time.perf_counter() - session_t0) / 60.0
      if elapsed_min >= train_cfg.max_session_minutes:
        print(
            f"Reached session limit ({elapsed_min:.1f} min >= {train_cfg.max_session_minutes:.1f} min) "
            f"at step {int(step)}; saving checkpoint and exiting cleanly.",
            flush=True,
        )
        break

  if args.ckpt_dir:
    import orbax.checkpoint as ocp

    ckpt_path = Path(args.ckpt_dir).resolve()
    ckpt_path.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.StandardCheckpointer()
    out_dir = ckpt_path / f"step_{int(step):06d}"
    checkpointer.save(out_dir, {"step": step, "params": params, "opt_state": opt_state})
    checkpointer.wait_until_finished()
    print(f"Saved checkpoint to {out_dir}")


if __name__ == "__main__":
  main()
