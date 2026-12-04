"""Optimizer and learning-rate schedules for YAM (Muon + AdamW + high-LR TN-gram AdamW)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from yam.config import TrainConfig


def make_wsd_schedule(
    peak_lr: float,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.1,
) -> optax.Schedule:
  """Warmup-Stable-Decay (WSD) schedule (linear warmup, flat plateau, cosine cooldown)."""
  warmup = min(warmup_steps, max(total_steps - 1, 1))
  decay = min(decay_steps, max(total_steps - warmup, 0))
  stable = max(total_steps - warmup - decay, 0)

  min_lr = peak_lr * min_lr_ratio

  def schedule(step: jax.Array) -> jax.Array:
    s = step.astype(jnp.float32)
    # 1. Linear warmup [0, warmup)
    warm_lr = peak_lr * jnp.minimum(s + 1.0, float(warmup)) / float(max(warmup, 1))
    # 2. Stable [warmup, warmup + stable)
    stable_lr = jnp.asarray(peak_lr, dtype=jnp.float32)
    # 3. Cosine decay [warmup + stable, total_steps]
    decay_progress = jnp.clip((s - float(warmup + stable)) / float(max(decay, 1)), 0.0, 1.0)
    cos_lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + jnp.cos(jnp.pi * decay_progress))

    lr = jnp.where(s < float(warmup), warm_lr, stable_lr)
    if decay > 0:
      lr = jnp.where(s >= float(warmup + stable), cos_lr, lr)
    return lr

  return schedule


def _classify_param_path(path: tuple[Any, ...], leaf: jax.Array) -> str:
  """Partition parameters into 4 optimizer groups by tree path & shape."""
  keys = [str(getattr(k, "key", k)) for k in path]
  leaf_name = keys[-1]

  # 1. Sparse TN-gram CP tables & order parameters -> high-LR AdamW, zero weight decay
  if "tn_gram" in keys and leaf_name in ("factors", "order_absorb", "log_scales"):
    return "adamw_tngram"

  # 2. Embeddings & tied LM head -> AdamW with no weight decay
  if "embed" in keys or "lm_head" in keys:
    return "adamw_no_wd"

  # 3. 1D/tiny parameters: norms, AttnRes pseudo-queries, conv taps, scalar/Mamba-3 gains -> AdamW no WD
  if (
      leaf.ndim < 2
      or leaf_name.startswith("conv_")
      or leaf_name.startswith("norm_")
      or leaf_name.endswith("_norm_scale")
      or leaf_name.endswith("_res_q")
      or leaf_name
      in (
          "w_ak",
          "w_bk",
          "w_av",
          "w_bv",
          "ak_head_gain",
          "scale",
          "dt_bias",
          "d_skip",
          "b_bias",
          "c_bias",
          "mimo_x",
          "mimo_z",
          "mimo_o",
      )
  ):
    return "adamw_no_wd"

  # 4. 2D / batched-2D weight matrices (Dense kernels, TPA proj_*, TN-gram m_k/m_v) -> Muon
  if leaf.ndim in (2, 3):
    return "muon"

  return "adamw_wd"


def _muon_dim_numbers(params: Any) -> Any:
  """Provide MuonDimensionNumbers for 2D and batched-3D matrices (safe with MaskedNode)."""
  dn_cls = getattr(optax.contrib, "MuonDimensionNumbers", None)
  if dn_cls is None:
    return None

  def _spec(leaf):
    if not hasattr(leaf, "ndim"):
      return None
    if leaf.ndim == 2:
      return dn_cls(reduction_axis=0, output_axis=1)
    if leaf.ndim == 3:
      # Batched projections: [R, d_model, out] or [n_inject, concat_dim, d_model]
      return dn_cls(reduction_axis=1, output_axis=2)
    return None

  return jax.tree.map(_spec, params)


def build_optimizer(params: Any, train_cfg: TrainConfig) -> optax.GradientTransformation:
  """Create multi-transform optimizer: Muon (2D/3D matrices) + AdamW + high-LR TN-gram AdamW."""
  muon_sched = make_wsd_schedule(
      peak_lr=train_cfg.muon_lr,
      total_steps=train_cfg.total_steps,
      warmup_steps=train_cfg.warmup_steps,
      decay_steps=train_cfg.decay_steps,
      min_lr_ratio=train_cfg.min_lr_ratio,
  )
  adamw_sched = make_wsd_schedule(
      peak_lr=train_cfg.adamw_lr,
      total_steps=train_cfg.total_steps,
      warmup_steps=train_cfg.warmup_steps,
      decay_steps=train_cfg.decay_steps,
      min_lr_ratio=train_cfg.min_lr_ratio,
  )
  tngram_sched = make_wsd_schedule(
      peak_lr=train_cfg.tn_gram_lr,
      total_steps=train_cfg.total_steps,
      warmup_steps=train_cfg.warmup_steps,
      decay_steps=train_cfg.decay_steps,
      min_lr_ratio=train_cfg.min_lr_ratio,
  )

  labels = jax.tree_util.tree_map_with_path(_classify_param_path, params)

  import inspect

  muon_fn = optax.contrib.muon
  muon_sig = inspect.signature(muon_fn).parameters
  muon_kwargs: dict[str, Any] = {
      "learning_rate": muon_sched,
      "weight_decay": train_cfg.muon_weight_decay,
  }
  if "consistent_rms" in muon_sig:
    muon_kwargs["consistent_rms"] = train_cfg.muon_consistent_rms
  if "muon_weight_dimension_numbers" in muon_sig:
    muon_kwargs["muon_weight_dimension_numbers"] = _muon_dim_numbers

  transforms = {
      "muon": muon_fn(**muon_kwargs),
      "adamw_wd": optax.adamw(
          learning_rate=adamw_sched,
          b1=0.9,
          b2=0.95,
          eps=1e-8,
          weight_decay=train_cfg.adamw_weight_decay,
      ),
      "adamw_no_wd": optax.adamw(
          learning_rate=adamw_sched,
          b1=0.9,
          b2=0.95,
          eps=1e-8,
          weight_decay=0.0,
      ),
      "adamw_tngram": optax.adamw(
          learning_rate=tngram_sched,
          b1=0.9,
          b2=0.95,
          eps=1e-8,
          weight_decay=0.0,
      ),
  }

  return optax.chain(
      optax.clip_by_global_norm(train_cfg.grad_clip_norm),
      optax.multi_transform(transforms, labels),
  )
