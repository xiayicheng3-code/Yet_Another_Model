"""Compile the 16k donor-enabled Kaggle train step without allocating its inputs.

Run with the notebook's JAX/Flax/Optax versions and matching jax[tpu]:
  JAX_PLATFORMS=cpu python -m scripts.profile_loom_v3_step
The compiler plan is per chip, not a measurement of runtime or host memory.
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.topologies import get_topology_desc
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from yam.config import TrainConfig
from yam.loom_v3 import LoomYAMv3Config, LoomYAMv3Model, build_v3_optimizer, make_loom_v3_train_step
from yam.train import make_zero1_sharding_for_tree


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--batch-per-device", type=int, default=4)
  parser.add_argument("--grad-accum", type=int, default=4)
  parser.add_argument("--attn-backend", type=str, default="splash", choices=("auto", "splash", "naive"))
  parser.add_argument("--remat-trunk-blocks", type=str, default="auto", choices=("auto", "always", "never"))
  parser.add_argument("--m-stream-dtype", type=str, default="auto", choices=("auto", "float32", "bfloat16"))
  args = parser.parse_args()
  cfg = LoomYAMv3Config.small_100m(
      vocab_size=16_384, donor_embed_dim=2048, eos_token_id=256, tie_embeddings=False,
      attn_backend=args.attn_backend,
      remat_trunk_blocks=args.remat_trunk_blocks,
      m_stream_dtype=args.m_stream_dtype,
  )
  train = TrainConfig(
      batch_size_per_device=args.batch_per_device, grad_accum_steps=args.grad_accum,
      total_steps=6000, warmup_steps=200, decay_steps=600, muon_lr=1.5e-3, adamw_lr=4e-4,
  )
  mesh = Mesh(np.array(get_topology_desc("v5e:2x4").devices), ("data",))
  shape = jax.ShapeDtypeStruct
  tokens = shape((1, cfg.seq_len), jnp.int32)
  params = jax.eval_shape(LoomYAMv3Model(cfg).init, jax.random.PRNGKey(0), tokens)["params"]
  tx = build_v3_optimizer(params, train)
  opt_state = jax.eval_shape(tx.init, params)
  shardings = (
      NamedSharding(mesh, P()), make_zero1_sharding_for_tree(params, mesh),
      make_zero1_sharding_for_tree(opt_state, mesh),
  )
  step_fn = make_loom_v3_train_step(cfg, train, tx, mesh, shardings, use_donor_inputs=True)
  prefix = (args.grad_accum, mesh.size * args.batch_per_device, cfg.seq_len)
  ids = shape(prefix, jnp.int32, sharding=NamedSharding(mesh, P(None, "data", None)))

  def donor(width):
    return shape((*prefix, width), jnp.float16, sharding=NamedSharding(mesh, P(None, "data", None, None)))

  def place(tree, sharding):
    return jax.tree.map(lambda x, s: shape(x.shape, x.dtype, sharding=s), tree, sharding)

  compiled = step_fn.lower(
      shape((), jnp.int32, sharding=shardings[0]), place(params, shardings[1]), place(opt_state, shardings[2]),
      ids, ids, donor(cfg.donor_embed_dim), donor(cfg.external_engram_dim_23),
  ).compile()
  stats = compiled.memory_analysis()
  total = stats.argument_size_in_bytes + stats.output_size_in_bytes - stats.alias_size_in_bytes + stats.temp_size_in_bytes
  print(f"v5e-8 B/chip={args.batch_per_device} accum={args.grad_accum} T={cfg.seq_len}: "
        f"temporaries {stats.temp_size_in_bytes / 2**30:.2f} GiB/chip, total buffers {total / 2**30:.2f} GiB/chip")


if __name__ == "__main__":
  main()
