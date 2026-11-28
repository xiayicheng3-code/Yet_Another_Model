"""Inspect parameter counts, KV compression ratio, and TPU v5e-8 HBM budget (0 RAM via eval_shape)."""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.model import YAMModel, count_parameters, estimate_hbm_bytes


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--preset", choices=["800m", "tiny"], default="800m")
  parser.add_argument("--batch-per-chip", type=int, default=8)
  parser.add_argument("--n-devices", type=int, default=8)
  args = parser.parse_args()

  cfg = YAMConfig.default_800m() if args.preset == "800m" else YAMConfig.tiny_for_test()
  model = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  param_shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(param_shapes)
  hbm = estimate_hbm_bytes(cfg, batch_size_per_device=args.batch_per_chip, n_devices=args.n_devices)

  print(f"=== YAM ({args.preset}) Configuration ===")
  print(
      f"  V={cfg.vocab_size:,}, T={cfg.seq_len}, W={cfg.chunk_size} ({cfg.n_chunks} chunks), "
      f"d={cfg.d_model}, L={cfg.n_layers} ({cfg.n_blocks} blocks x {cfg.layers_per_block}L; "
      f"{cfg.n_write_layers}L trunk + {cfg.n_coda_layers}L coda)"
  )
  print(
      f"  GQA {cfg.n_heads}/{cfg.n_kv_heads} (d_h={cfg.head_dim}, partial RoPE={cfg.rope_fraction}), "
      f"TPA R_K={cfg.tpa_rank_k}, R_V={cfg.tpa_rank_v}, "
      f"TN-gram N={cfg.tn_gram_max_order}, R={cfg.tn_gram_rank} @ layers {cfg.tn_gram_layers}"
  )
  print("\n=== Parameter Breakdown ===")
  for k, v in counts.items():
    print(f"  {k:20s}: {v:>13,d} ({v / 1e6:7.2f} M)")

  print(f"\n=== KV Cache & TPU v5e-{args.n_devices} HBM Estimate (B/chip={args.batch_per_chip}) ===")
  print(f"  Standard GQA-4 KV cache : {hbm['std_gqa_floats_per_tok']:,.0f} floats/tok")
  print(f"  Compact TPA KV cache    : {hbm['tpa_kv_floats_per_tok']:,.0f} floats/tok")
  print(f"  KV compression ratio    : {hbm['kv_compression_ratio']:.2f}x")
  print(f"  Replicated BF16 weights : {hbm['replicated_bf16_gib']:.2f} GiB / chip")
  print(f"  Sharded FP32 master     : {hbm['sharded_master_fp32_gib']:.2f} GiB / chip")
  print(f"  Sharded FP32 opt state  : {hbm['sharded_opt_fp32_gib']:.2f} GiB / chip")
  print(f"  Static HBM total        : {hbm['static_total_gib']:.2f} GiB / chip")
  print(f"  Global KV (fwd + bwd)   : {hbm['global_kv_fwd_bwd_gib']:.2f} GiB / chip")
  print(f"  Chunk boundary states   : {hbm['boundary_states_gib']:.2f} GiB / chip")
  print(
      f"  Total before chunk acts : {hbm['estimated_total_before_chunk_acts_gib']:.2f} GiB / 15.75 GiB"
  )


if __name__ == "__main__":
  main()
