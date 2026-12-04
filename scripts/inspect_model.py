"""Inspect parameter counts, KV compression ratio, and TPU v5e-8 HBM budget (0 RAM via eval_shape)."""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.model import YAMModel, count_parameters, estimate_hbm_bytes


def _inspect_one(preset: str, batch_per_chip: int, n_devices: int) -> None:
  cfg = YAMConfig.from_preset(preset)
  model = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  param_shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(param_shapes)
  hbm = estimate_hbm_bytes(cfg, batch_size_per_device=batch_per_chip, n_devices=n_devices)

  print(f"=== YAM ({preset}) Configuration ===")
  print(
      f"  V={cfg.vocab_size:,}, T={cfg.seq_len}, W={cfg.chunk_size} ({cfg.n_chunks} chunks), "
      f"d={cfg.d_model}, L={cfg.n_layers} ({cfg.n_blocks} blocks x {cfg.layers_per_block}L; "
      f"{cfg.n_write_layers}L trunk + {cfg.n_coda_layers}L coda; "
      f"{cfg.n_mamba_layers} Mamba-3 + {cfg.n_attn_layers} Attn)"
  )
  if cfg.use_mamba3_first_layer:
    print(
        f"  Mamba-3 MIMO R={cfg.mamba3_mimo_rank}, N={cfg.mamba3_d_state}, "
        f"H={cfg.mamba3_nheads}xP={cfg.mamba3_headdim} (sub-chunk C={cfg.mamba3_effective_chunk_size}, "
        f"outproj_norm={cfg.mamba3_outproj_norm})"
    )
  print(
      f"  GQA {cfg.n_heads}/{cfg.n_kv_heads} (d_h={cfg.head_dim}, partial RoPE={cfg.rope_fraction}), "
      f"TPA R_K={cfg.tpa_rank_k}, R_V={cfg.tpa_rank_v} ({cfg.n_attn_layers} attn layers), "
      f"TN-gram N={cfg.tn_gram_max_order}, R={cfg.tn_gram_rank} @ layers {cfg.tn_gram_layers}"
  )
  print("\n=== Parameter Breakdown ===")
  for k, v in counts.items():
    print(f"  {k:20s}: {v:>13,d} ({v / 1e6:7.2f} M)")

  print(f"\n=== KV Cache & TPU v5e-{n_devices} HBM Estimate (B/chip={batch_per_chip}) ===")
  print(f"  Standard GQA KV cache     : {hbm['std_gqa_floats_per_tok']:,.0f} floats/tok")
  print(f"  Compact TPA KV cache      : {hbm['tpa_kv_floats_per_tok']:,.0f} floats/tok")
  print(f"  KV compression ratio      : {hbm['kv_compression_ratio']:.2f}x")
  if cfg.use_mamba3_first_layer:
    print(
        f"  Mamba-3 SSM state (O(1))  : {hbm['mamba3_ssm_state_mb_per_seq']:.2f} MiB / seq "
        f"({cfg.n_mamba_layers} layers)"
    )
  print(f"  Replicated compute weights: {hbm['replicated_bf16_gib']:.2f} GiB / chip")
  print(f"  Sharded FP32 master       : {hbm['sharded_master_fp32_gib']:.2f} GiB / chip")
  print(f"  Sharded FP32 opt state    : {hbm['sharded_opt_fp32_gib']:.2f} GiB / chip")
  print(f"  Sharded FP32 grad accum   : {hbm['sharded_grad_accum_fp32_gib']:.2f} GiB / chip")
  print(f"  Trunk scan FP32 grads     : {hbm['trunk_scan_grad_fp32_gib']:.2f} GiB / chip")
  print(f"  Global KV (fwd BF16+bwd32): {hbm['global_kv_fwd_bwd_gib']:.2f} GiB / chip")
  print(f"  Chunk boundary states     : {hbm['boundary_states_gib']:.2f} GiB / chip")
  print(f"  Chunked CE peak (W={cfg.chunk_size:<3d})   : {hbm['chunked_ce_peak_gib']:.2f} GiB / chip")
  print(
      f"  Total before chunk acts   : {hbm['estimated_total_before_chunk_acts_gib']:.2f} GiB / 15.75 GiB"
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--preset",
      choices=["tiny", "small_150m", "150m", "medium_400m", "400m", "full_800m", "800m"],
      default="800m",
  )
  parser.add_argument("--all", action="store_true", help="Inspect the entire scaling ladder")
  parser.add_argument("--batch-per-chip", type=int, default=8)
  parser.add_argument("--n-devices", type=int, default=8)
  args = parser.parse_args()

  presets = ["small_150m", "medium_400m", "full_800m"] if args.all else [args.preset]
  for i, p in enumerate(presets):
    if i > 0:
      print("\n" + "-" * 72 + "\n")
    _inspect_one(p, args.batch_per_chip, args.n_devices)


if __name__ == "__main__":
  main()
