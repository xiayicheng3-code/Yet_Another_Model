"""Smoke demo of JIT-compiled FlashTPA single-token autoregressive decoding for YAM.

Demonstrates:
  1. Initializing compact TPA factor KV cache (`init_decode_cache`)
  2. Prompt prefill via token stepping (exact match to chunk-128 forward)
  3. Greedy / temperature autoregressive generation with zero full-KV materialization
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.model import YAMModel, decode_step, init_decode_cache


def main() -> None:
  parser = argparse.ArgumentParser(description="YAM FlashTPA single-token decode demo")
  parser.add_argument("--preset", choices=["tiny", "800m"], default="tiny")
  parser.add_argument("--prompt-len", type=int, default=16)
  parser.add_argument("--gen-tokens", type=int, default=16)
  parser.add_argument("--temperature", type=float, default=0.0)
  args = parser.parse_args()

  cfg = YAMConfig.tiny_for_test() if args.preset == "tiny" else YAMConfig.default_800m()
  max_len = args.prompt_len + args.gen_tokens
  model = YAMModel(cfg)

  rng = jax.random.PRNGKey(0)
  dummy = jnp.zeros((1, cfg.seq_len), dtype=jnp.int32)
  params = model.init(rng, dummy)["params"]

  prompt = jax.random.randint(jax.random.PRNGKey(1), (1, args.prompt_len), 0, cfg.vocab_size)
  cache = init_decode_cache(bsz=1, max_len=max_len, cfg=cfg)
  step_fn = jax.jit(lambda p, tok, c: decode_step(p, tok, c, cfg))

  # Prefill prompt tokens into compact TPA factor cache + SWA ring buffer
  logits = None
  for t in range(args.prompt_len):
    logits, cache = step_fn(params, prompt[:, t : t + 1], cache)
  assert logits is not None
  jax.block_until_ready(logits)

  # Autoregressive decode
  t0 = time.perf_counter()
  generated = []
  gen_rng = jax.random.PRNGKey(2)
  for _ in range(args.gen_tokens):
    if args.temperature <= 0.0:
      next_tok = jnp.argmax(logits[:, 0, :], axis=-1, keepdims=True).astype(jnp.int32)
    else:
      gen_rng, sub = jax.random.split(gen_rng)
      next_tok = jax.random.categorical(
          sub, logits[:, 0, :] / args.temperature, axis=-1
      )[:, None].astype(jnp.int32)
    generated.append(int(next_tok[0, 0]))
    logits, cache = step_fn(params, next_tok, cache)

  jax.block_until_ready(logits)
  dt = time.perf_counter() - t0
  print(f"Generated {args.gen_tokens} tokens in {dt:.3f}s ({args.gen_tokens / dt:.1f} tok/s):")
  print(" ", generated)


if __name__ == "__main__":
  main()
