"""Explicit shard_map ZeRO-1 training & evaluation harness for Kaggle TPU v5e-8 (8 x 16 GB HBM).

Why explicit `jax.shard_map` ZeRO-1 instead of implicit GSPMD or ZeRO-3 (FSDP)?
  1. Guarantees by construction that each chip ONLY processes its local microbatch
     `[B_per_device, T]` (impossible for XLA GSPMD to all-gather the input batch or
     emit gradient all-reduces inside the 16-chunk reverse scan!).
  2. Single BF16 all-gather ONCE before the microbatch loop -> ZERO cross-chip
     weight communication inside the 16-chunk forward & backward scan.
  3. Rank-sharded FP32 TN-gram (`factors [5, V+1, R/8]`): keeps the 386M-param CP
     table sharded in FP32 (~0.19 GiB/chip), never replicating it and guaranteeing
     exact FP32 scatter-add backward on frequent tokens.
  4. FP32 embedding table (`embed [V, d]`, ~0.20 GiB) + chunked linear cross-entropy
     (~0.41 GiB peak vs ~9.9 GiB naive) + FP32 16-chunk reverse-scan gradient
     accumulation + per-microbatch `psum_scatter` into ZeRO-1 sharded FP32 grad
     accumulators (~0.38 GiB/chip instead of 3.23 GiB/chip replicated).

Also logs the Run-1 recurrence stability diagnostic:
  `kv_grad_ratio = ||d_KV_chunk_0||_2 / ||d_KV_chunk_{M-2}||_2`
at zero extra compute cost.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from yam.config import TrainConfig, YAMConfig
from yam.model import YAMModel, eval_loss_chunked, value_and_grad_with_kv_diag
from yam.optim import build_optimizer


def _run_shard_map(fn, mesh: Mesh, in_specs: Any, out_specs: Any):
  """Version-safe wrapper around `jax.shard_map` (JAX >= 0.8) and legacy experimental API."""
  smap = getattr(jax, "shard_map", None)
  if smap is None:
    from jax.experimental.shard_map import shard_map as smap  # type: ignore[no-redef]
  sig = inspect.signature(smap).parameters
  kwargs: dict[str, Any] = {"mesh": mesh, "in_specs": in_specs, "out_specs": out_specs}
  if "check_vma" in sig:
    kwargs["check_vma"] = False
  elif "check_rep" in sig:
    kwargs["check_rep"] = False
  return smap(fn, **kwargs)


def make_data_mesh() -> Mesh:
  """Create a 1D data-parallel mesh over all visible JAX devices (8 TPU chips or 1 CPU)."""
  devices = np.array(jax.devices())
  return Mesh(devices, ("data",))


def _path_keys(path: tuple[Any, ...]) -> list[str]:
  return [str(getattr(k, "key", k)) for k in path]


def make_zero1_sharding_for_tree(tree: Any, mesh: Mesh) -> Any:
  """Shard each tensor along its largest axis divisible by `n_devices` (else replicated).

  Explicitly keeps `tn_gram.factors` sharded along axis 2 (`rank`) whenever divisible
  by `n_devices`, enabling rank-sharded FP32 TN-gram lookup & scatter-add.
  """
  n_devices = mesh.size

  def _spec(path, x):
    if not hasattr(x, "shape") or len(x.shape) == 0 or n_devices == 1:
      return NamedSharding(mesh, P())
    keys = _path_keys(path)
    # Pin `tn_gram.factors` [n_order, V+1, rank] to axis 2 (rank) for rank-sharded FP32 mode.
    if len(keys) >= 2 and keys[-2] == "tn_gram" and keys[-1] == "factors" and len(x.shape) == 3:
      if x.shape[2] % n_devices == 0:
        return NamedSharding(mesh, P(None, None, "data"))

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

  return jax.tree_util.tree_map_with_path(_spec, tree)


def _use_rank_sharded_tngram(model_cfg: YAMConfig, n_devices: int) -> bool:
  return (
      model_cfg.use_tn_gram
      and len(model_cfg.tn_gram_layers) > 0
      and n_devices > 1
      and (model_cfg.tn_gram_rank % n_devices == 0)
  )


def _prepare_compute_params(
    params_fp32: Any,
    model_cfg: YAMConfig,
    mesh: Mesh,
    tn_rank_sharded: bool,
) -> tuple[Any, Any]:
  """Prepare per-step compute params and matching `shard_map` input PartitionSpecs.

  - `tn_gram.factors` (when `tn_rank_sharded`): stays FP32 sharded `P(None, None, "data")`.
  - `embed.embedding`, `tn_gram.factors` (unsharded), and small params (`<= 65,536`):
    stay FP32 replicated so embedding/TN-gram scatter-add backward never runs in BF16.
  - All other large projection matrices: cast to `model_cfg.dtype` (BF16) and all-gathered ONCE.
  """
  replicated = NamedSharding(mesh, P())
  tn_factor_sharding = NamedSharding(mesh, P(None, None, "data"))

  def _cast_and_constrain(path, x):
    keys = _path_keys(path)
    leaf_name = keys[-1]
    is_tn_factors = len(keys) >= 2 and keys[-2] == "tn_gram" and keys[-1] == "factors"
    is_embed = len(keys) >= 2 and keys[-2] == "embed" and keys[-1] == "embedding"
    is_fp32_param = (
        leaf_name.endswith("_res_q")
        or leaf_name == "scale"
        or leaf_name.startswith("conv_")
        or leaf_name.startswith("norm_")
        or leaf_name.endswith("_norm_scale")
        or leaf_name
        in (
            "w_ak",
            "w_bk",
            "w_av",
            "w_bv",
            "ak_head_gain",
            "order_absorb",
            "log_scales",
            "dt_bias",
            "d_skip",
            "b_bias",
            "c_bias",
            "mimo_x",
            "mimo_z",
            "mimo_o",
        )
    )
    if tn_rank_sharded and is_tn_factors:
      return jax.lax.with_sharding_constraint(x.astype(jnp.float32), tn_factor_sharding)
    if is_embed or is_tn_factors or is_fp32_param or x.size <= 65_536:
      return jax.lax.with_sharding_constraint(x.astype(jnp.float32), replicated)
    return jax.lax.with_sharding_constraint(x.astype(model_cfg.dtype), replicated)

  def _in_spec(path, _x):
    keys = _path_keys(path)
    is_tn_factors = len(keys) >= 2 and keys[-2] == "tn_gram" and keys[-1] == "factors"
    if tn_rank_sharded and is_tn_factors:
      return P(None, None, "data")
    return P()

  params_compute = jax.tree_util.tree_map_with_path(_cast_and_constrain, params_fp32)
  params_in_specs = jax.tree_util.tree_map_with_path(_in_spec, params_fp32)
  return params_compute, params_in_specs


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
  """Compile an explicit `shard_map` ZeRO-1 training step with sharded FP32 grad accum.

  Input batch shape:
    `input_ids`: `[grad_accum_steps, global_batch, seq_len]` (sharded on axis 1 across 'data')
    `targets`:   `[grad_accum_steps, global_batch, seq_len]` (sharded on axis 1 across 'data')
  """
  step_sharding, param_shardings, opt_shardings = state_shardings
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P(None, "data", None))
  n_devices = mesh.size
  tn_rank_sharded = _use_rank_sharded_tngram(model_cfg, n_devices)

  grad_out_specs = jax.tree.map(lambda s: s.spec, param_shardings)

  def _grad_mode(path, _s):
    keys = _path_keys(path)
    if tn_rank_sharded and len(keys) >= 1 and keys[0] == "tn_gram":
      if len(keys) >= 2 and keys[-1] == "factors":
        return "sharded_tn_factor"
      return "sum_only_tn"
    return "mean"

  grad_modes = jax.tree_util.tree_map_with_path(_grad_mode, param_shardings)

  def _reduce_scatter_leaf(g: jax.Array, pspec: P, mode: str) -> jax.Array:
    g_f32 = g.astype(jnp.float32)
    if n_devices == 1 or mode == "sharded_tn_factor":
      return g_f32

    spec_tuple = tuple(pspec)
    if "data" in spec_tuple:
      scatter_axis = spec_tuple.index("data")
      out = jax.lax.psum_scatter(g_f32, "data", scatter_dimension=scatter_axis, tiled=True)
      return out if mode == "sum_only_tn" else out / float(n_devices)

    # Small unsharded leaves (norms, AttnRes pseudo-queries, conv taps, log_scales)
    out = jax.lax.psum(g_f32, "data")
    return out if mode == "sum_only_tn" else out / float(n_devices)

  def _step(
      step: jax.Array,
      params_fp32: Any,
      opt_state: Any,
      input_ids: jax.Array,
      targets: jax.Array,
  ):
    # 1. Single BF16/FP32 weight all-gather ONCE before shard_map (tn_gram.factors stays sharded!).
    params_compute, params_in_specs = _prepare_compute_params(
        params_fp32, model_cfg, mesh, tn_rank_sharded
    )

    n_micro = input_ids.shape[0]

    # 2. Explicit shard_map: each chip sees ONLY [grad_accum, B_per_device, seq_len].
    def _local_step(p_local, x_local, y_local):
      def _one_micro(mb_in, mb_tgt):
        loss_i, grad_i, kv_gsq_i, (ntp_i, mtp_i) = value_and_grad_with_kv_diag(
            p_local,
            mb_in,
            mb_tgt,
            model_cfg,
            tn_rank_axis_name="data" if tn_rank_sharded else None,
            tn_rank_axis_size=n_devices if tn_rank_sharded else 1,
            return_kv_grad_sq_sums=True,
            return_aux_losses=True,
        )
        if n_devices > 1:
          loss_i = jax.lax.pmean(loss_i, "data")
          ntp_i = jax.lax.pmean(ntp_i, "data")
          mtp_i = jax.lax.pmean(mtp_i, "data")
          # Global ||dL/dKV||^2 = sum_chips ||d(L_chip)/dKV / n_devices||^2
          kv_gsq_i = jax.lax.psum(kv_gsq_i, "data") / float(n_devices * n_devices)
        kv_gnorm_i = jnp.sqrt(kv_gsq_i + 1e-30)
        # Immediately reduce-scatter into ZeRO-1 sharded FP32 slice (~0.38 GiB/chip)!
        grad_sharded_i = jax.tree.map(_reduce_scatter_leaf, grad_i, grad_out_specs, grad_modes)
        return loss_i, ntp_i, mtp_i, grad_sharded_i, kv_gnorm_i

      if n_micro == 1:
        return _one_micro(x_local[0], y_local[0])

      def micro_body(carry, xs):
        loss_acc, ntp_acc, mtp_acc, grad_acc, kv_acc = carry
        mb_in, mb_tgt = xs
        loss_i, ntp_i, mtp_i, grad_sharded_i, kv_gnorm_i = _one_micro(mb_in, mb_tgt)
        return (
            loss_acc + loss_i,
            ntp_acc + ntp_i,
            mtp_acc + mtp_i,
            jax.tree.map(jnp.add, grad_acc, grad_sharded_i),
            kv_acc + kv_gnorm_i,
        ), None

      # Allocate ONLY the 1/8th ZeRO-1 sharded FP32 accumulator (~0.38 GiB/chip, not 3.23 GiB!).
      def _zero_sharded_leaf(leaf, pspec, mode):
        shape = list(leaf.shape)
        spec_tuple = tuple(pspec)
        if n_devices > 1 and mode != "sharded_tn_factor" and "data" in spec_tuple:
          ax = spec_tuple.index("data")
          shape[ax] //= n_devices
        return jnp.zeros(tuple(shape), dtype=jnp.float32)

      zero_sharded_grads = jax.tree.map(_zero_sharded_leaf, p_local, grad_out_specs, grad_modes)
      init_carry = (
          jnp.array(0.0, dtype=jnp.float32),
          jnp.array(0.0, dtype=jnp.float32),
          jnp.array(0.0, dtype=jnp.float32),
          zero_sharded_grads,
          jnp.zeros((model_cfg.n_chunks,), dtype=jnp.float32),
      )
      (loss_sum, ntp_sum, mtp_sum, grad_sum, kv_sum), _ = jax.lax.scan(
          micro_body, init_carry, (x_local, y_local)
      )
      inv_micro = 1.0 / float(n_micro)
      return (
          loss_sum * inv_micro,
          ntp_sum * inv_micro,
          mtp_sum * inv_micro,
          jax.tree.map(lambda g: g * inv_micro, grad_sum),
          kv_sum * inv_micro,
      )

    smap_fn = _run_shard_map(
        _local_step,
        mesh=mesh,
        in_specs=(params_in_specs, P(None, "data", None), P(None, "data", None)),
        out_specs=(P(), P(), P(), grad_out_specs, P()),
    )
    loss, ntp_loss, mtp_loss, grads_sharded, kv_gnorms = smap_fn(params_compute, input_ids, targets)

    # 3. Sharded ZeRO-1 optimizer step (Muon + AdamW + high-LR TN-gram AdamW).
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
        "ntp_loss": ntp_loss,
        "mtp_loss": mtp_loss,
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


def make_eval_step(
    model_cfg: YAMConfig,
    mesh: Mesh,
    param_shardings: Any,
):
  """Compiled `shard_map` validation step using chunked cross-entropy (no `[B, T, V]` OOM)."""
  replicated = NamedSharding(mesh, P())
  batch_sharding = NamedSharding(mesh, P("data", None))
  n_devices = mesh.size
  tn_rank_sharded = _use_rank_sharded_tngram(model_cfg, n_devices)

  def _eval(params_fp32, input_ids, targets):
    params_compute, params_in_specs = _prepare_compute_params(
        params_fp32, model_cfg, mesh, tn_rank_sharded
    )

    def _local_eval(p_local, x_local, y_local):
      loss_local = eval_loss_chunked(
          p_local,
          x_local,
          y_local,
          model_cfg,
          tn_rank_axis_name="data" if tn_rank_sharded else None,
      )
      return jax.lax.pmean(loss_local, "data") if n_devices > 1 else loss_local

    smap_eval = _run_shard_map(
        _local_eval,
        mesh=mesh,
        in_specs=(params_in_specs, P("data", None), P("data", None)),
        out_specs=P(),
    )
    return smap_eval(params_compute, input_ids, targets)

  return jax.jit(
      _eval,
      in_shardings=(param_shardings, batch_sharding, batch_sharding),
      out_shardings=replicated,
  )
