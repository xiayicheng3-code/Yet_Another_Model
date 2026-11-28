"""ZeRO-1 sharded JAX training harness for Kaggle TPU v5e-8 (8 x 16 GB HBM).

Why ZeRO-1 instead of ZeRO-3 (FSDP)?
  In a chunk-128 recurrent trunk with M=16 chunks (T=2048), ZeRO-3 would all-gather
  every layer's weights 16x per forward+backward step. With ZeRO-1:
    - FP32 master weights + FP32 optimizer states are sharded across the 8 chips (~1.05 GB/chip).
    - At the start of each step, weights are cast to BF16 and all-gathered ONCE (~1.61 GB/chip).
    - Inside the entire 16-chunk forward & backward pass, weights are 100% replicated ->
      ZERO cross-chip communication inside the chunk scan!
    - Gradients are reduce-scattered ONCE at the end of the step for sharded optimizer update.

Also logs the Run-1 recurrence stability diagnostic:
  `kv_grad_ratio = ||d_KV_chunk_0||_2 / ||d_KV_chunk_{M-2}||_2`
at zero extra compute cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from yam.config import TrainConfig, YAMConfig
from yam.model import YAMModel, value_and_grad_with_kv_diag
from yam.optim import build_optimizer


def make_data_mesh() -> Mesh:
  """Create a 1D data-parallel mesh over all visible JAX devices (8 TPU chips or 1 CPU)."""
  devices = np.array(jax.devices())
  return Mesh(devices, ("data",))


def make_zero1_sharding_for_tree(tree: Any, mesh: Mesh) -> Any:
  """Shard each tensor along its largest axis divisible by `n_devices` (else replicated)."""
  n_devices = mesh.size

  def _spec(x):
    if not hasattr(x, "shape") or len(x.shape) == 0 or n_devices == 1:
      return NamedSharding(mesh, P())
    # Pick the largest dimension divisible by n_devices for balanced ZeRO-1 sharding.
    best_axis = -1
    best_size = 0
    for axis, dim in enumerate(x.shape):
      if dim % n_devices == 0 and dim > best_size:
        best_axis = axis
        best_size = dim
    if best_axis < 0:
      return NamedSharding(mesh, P())
    spec = [None] * len(x.shape)
    spec[best_axis] = "data"
    return NamedSharding(mesh, P(*spec))

  return jax.tree.map(_spec, tree)


@dataclass
class TrainState:
  """Sharded ZeRO-1 training state."""

  step: jax.Array
  params: Any  # FP32 master parameters (ZeRO-1 sharded across 'data')
  opt_state: Any  # FP32 optimizer state (ZeRO-1 sharded across 'data')


def init_train_state(
    model_cfg: YAMConfig,
    train_cfg: TrainConfig,
    mesh: Mesh,
) -> tuple[TrainState, optax.GradientTransformation, Any]:
  """Initialize FP32 master params + optimizer state with ZeRO-1 sharding."""
  model = YAMModel(model_cfg)
  rng = jax.random.PRNGKey(train_cfg.seed)
  dummy_ids = jnp.zeros((1, model_cfg.seq_len), dtype=jnp.int32)

  # Infer parameter shapes first so we can shard directly via jit(out_shardings=...).
  param_shapes = jax.eval_shape(model.init, rng, dummy_ids)["params"]
  optimizer = build_optimizer(param_shapes, train_cfg)
  opt_shapes = jax.eval_shape(optimizer.init, param_shapes)

  param_shardings = make_zero1_sharding_for_tree(param_shapes, mesh)
  opt_shardings = make_zero1_sharding_for_tree(opt_shapes, mesh)
  step_sharding = NamedSharding(mesh, P())

  @jax.jit(out_shardings=(step_sharding, param_shardings, opt_shardings))
  def _init(key):
    p = model.init(key, dummy_ids)["params"]
    o = optimizer.init(p)
    return jnp.array(0, dtype=jnp.int32), p, o

  step, params, opt_state = _init(rng)
  state = TrainState(step=step, params=params, opt_state=opt_state)
  return state, optimizer, (step_sharding, param_shardings, opt_shardings)


def make_train_step(
    model_cfg: YAMConfig,
    train_cfg: TrainConfig,
    optimizer: optax.GradientTransformation,
    mesh: Mesh,
    state_shardings: tuple[Any, Any, Any],
):
  """Compile a ZeRO-1 sharded training step supporting gradient accumulation & KV diagnostics.

  Input batch shape:
    `input_ids`: `[grad_accum_steps, global_batch, seq_len]` (sharded on axis 1 across 'data')
    `targets`:   `[grad_accum_steps, global_batch, seq_len]` (sharded on axis 1 across 'data')
  """
  step_sharding, param_shardings, opt_shardings = state_shardings
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P(None, "data", None))

  def _step(
      step: jax.Array,
      params_fp32: Any,
      opt_state: Any,
      input_ids: jax.Array,
      targets: jax.Array,
  ):
    # 1. ZeRO-1 single all-gather into replicated compute dtype ONCE before chunk scan!
    #    Keep small parameters (norms, AttnRes pseudo-queries, 4-tap conv taps, log_scales)
    #    in FP32 for precision while casting large matrices/tables to BF16.
    params_compute = jax.tree.map(
        lambda x: jax.lax.with_sharding_constraint(
            x.astype(model_cfg.dtype) if x.size > 65_536 else x.astype(jnp.float32),
            replicated,
        ),
        params_fp32,
    )

    n_micro = input_ids.shape[0]

    def micro_body(carry, xs):
      loss_acc, grad_acc, kv_gnorm_acc = carry
      mb_in, mb_tgt = xs
      loss_i, grad_i, kv_gnorms_i = value_and_grad_with_kv_diag(
          params_compute, mb_in, mb_tgt, model_cfg
      )
      grad_i_f32 = jax.tree.map(lambda g: g.astype(jnp.float32), grad_i)
      return (
          loss_acc + loss_i,
          jax.tree.map(jnp.add, grad_acc, grad_i_f32),
          kv_gnorm_acc + kv_gnorms_i,
      ), None

    zero_grads = jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), params_compute)
    init_carry = (
        jnp.array(0.0, dtype=jnp.float32),
        zero_grads,
        jnp.zeros((model_cfg.n_chunks,), dtype=jnp.float32),
    )

    if n_micro == 1:
      loss_sum, grad_sum, kv_gnorm_sum = micro_body(init_carry, (input_ids[0], targets[0]))[0]
    else:
      (loss_sum, grad_sum, kv_gnorm_sum), _ = jax.lax.scan(
          micro_body, init_carry, (input_ids, targets)
      )

    inv_micro = 1.0 / float(n_micro)
    loss = loss_sum * inv_micro
    grads_f32 = jax.tree.map(lambda g: g * inv_micro, grad_sum)
    kv_gnorms = kv_gnorm_sum * inv_micro

    # Re-shard gradients to ZeRO-1 layout (XLA lowers this to a single reduce-scatter!).
    grads_sharded = jax.tree.map(
        lambda g, s: jax.lax.with_sharding_constraint(g, s), grads_f32, param_shardings
    )
    norm_fn = getattr(getattr(optax, "tree", None), "norm", optax.global_norm)
    grad_norm = norm_fn(grads_sharded)

    updates, new_opt_state = optimizer.update(grads_sharded, opt_state, params_fp32)
    new_params = optax.apply_updates(params_fp32, updates)

    # Recurrence stability diagnostic: ratio of earliest chunk (0) to last active chunk (M-2).
    late_idx = max(model_cfg.n_chunks - 2, 0)
    kv_early = kv_gnorms[0]
    kv_late = kv_gnorms[late_idx]
    kv_ratio = kv_early / (kv_late + 1e-12)

    metrics = {
        "loss": loss,
        "grad_norm": grad_norm,
        "kv_grad_early": kv_early,
        "kv_grad_late": kv_late,
        "kv_grad_ratio": kv_ratio,
    }
    return step + 1, new_params, new_opt_state, metrics

  return jax.jit(
      _step,
      in_shardings=(step_sharding, param_shardings, opt_shardings, batch_sharding, batch_sharding),
      out_shardings=(step_sharding, param_shardings, opt_shardings, replicated),
      donate_argnums=(1, 2),
  )
