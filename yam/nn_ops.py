"""Core neural primitives: RMSNorm, Partial RoPE, XLA 4-tap Causal Conv, Block AttnRes."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


def rms_norm_no_weight(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Parameter-free RMSNorm computed in float32, returning input dtype."""
  x_f32 = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  return (x_f32 * inv_rms).astype(x.dtype)


def rms_norm_with_scale(x: jax.Array, scale: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Functional RMSNorm with learnable scale computed in float32."""
  x_f32 = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
  return (x_f32 * inv_rms * scale.astype(jnp.float32)).astype(x.dtype)


class RMSNorm(nn.Module):
  """Learnable RMSNorm module (scale initialized to ones)."""

  eps: float = 1e-6

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    scale = self.param("scale", nn.initializers.ones, (x.shape[-1],), jnp.float32)
    return rms_norm_with_scale(x, scale, eps=self.eps)


def apply_partial_rope(
    x: jax.Array,
    positions: jax.Array,
    rope_fraction: float = 0.25,
    theta: float = 10_000.0,
) -> jax.Array:
  """Apply Rotary Position Embedding to the first `rope_fraction` of the last dim.

  Args:
    x: Tensor of shape `[B, T, ..., head_dim]` (time axis MUST be axis 1).
    positions: Global integer positions of shape `[T]` or `[B, T]`.
    rope_fraction: Fraction of `head_dim` to rotate (e.g. 0.25 -> 32 of 128 dims).
    theta: RoPE base frequency.

  Returns:
    Tensor of the same shape and dtype as `x`.
  """
  head_dim = x.shape[-1]
  rot_dim = int(head_dim * rope_fraction)
  if rot_dim == 0:
    return x
  if rot_dim % 2 != 0:
    raise ValueError(f"rot_dim ({rot_dim}) must be even")

  half_rot = rot_dim // 2
  inv_freq = 1.0 / (theta ** (jnp.arange(0, half_rot, dtype=jnp.float32) / half_rot))

  pos_f32 = positions.astype(jnp.float32)
  if pos_f32.ndim == 1:
    # [1, T, ..., half_rot]
    angles = pos_f32[:, None] * inv_freq[None, :]  # [T, half_rot]
    bcast_shape = (1, x.shape[1]) + (1,) * (x.ndim - 3) + (half_rot,)
    angles = angles.reshape(bcast_shape)
  elif pos_f32.ndim == 2:
    # [B, T, ..., half_rot]
    angles = pos_f32[:, :, None] * inv_freq[None, None, :]
    bcast_shape = (x.shape[0], x.shape[1]) + (1,) * (x.ndim - 3) + (half_rot,)
    angles = angles.reshape(bcast_shape)
  else:
    raise ValueError(f"positions must be 1D or 2D, got shape {positions.shape}")

  cos = jnp.cos(angles)
  sin = jnp.sin(angles)

  x_rot = x[..., :rot_dim].astype(jnp.float32)
  x1 = x_rot[..., :half_rot]
  x2 = x_rot[..., half_rot:]
  y1 = x1 * cos - x2 * sin
  y2 = x1 * sin + x2 * cos
  y_rot = jnp.concatenate([y1, y2], axis=-1).astype(x.dtype)

  if rot_dim == head_dim:
    return y_rot
  return jnp.concatenate([y_rot, x[..., rot_dim:]], axis=-1)


def identity_conv_init(key: jax.Array, shape: tuple[int, ...], dtype=jnp.float32) -> jax.Array:
  """Initialize a K-tap causal conv kernel as `[1, 0, ..., 0]` (exact identity at step 0)."""
  del key
  w = jnp.zeros(shape, dtype=dtype)
  return w.at[0].set(1.0)


def causal_conv1d_short(
    x: jax.Array,
    weight: jax.Array,
    prev_state: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Short K-tap depthwise causal convolution unrolled for XLA fusion.

  Weight convention: `weight[0]` multiplies `x[t]`, `weight[1]` multiplies `x[t-1]`,
  ..., `weight[K-1]` multiplies `x[t-(K-1)]`.

  Args:
    x: Input tensor of shape `[B, T, *feature_dims]`.
    weight: Kernel of shape `[K, *feature_dims]`.
    prev_state: Optional chronological history `[B, K-1, *feature_dims]` containing
      `[x[t0-(K-1)], ..., x[t0-1]]`. Defaults to zeros if None.

  Returns:
    Tuple `(y, next_state)`:
      - `y`: Convolved output `[B, T, *feature_dims]`.
      - `next_state`: Last `K-1` pre-conv inputs `[B, K-1, *feature_dims]` in
        chronological order for the next chunk / decode step.
  """
  k = weight.shape[0]
  if k == 1:
    y = x * weight[0][None, None, ...].astype(x.dtype)
    empty_state = jnp.zeros((x.shape[0], 0) + x.shape[2:], dtype=x.dtype)
    return y, empty_state

  pad_len = k - 1
  if prev_state is None:
    prev_state = jnp.zeros((x.shape[0], pad_len) + x.shape[2:], dtype=x.dtype)
  else:
    prev_state = prev_state.astype(x.dtype)

  buf = jnp.concatenate([prev_state, x], axis=1)  # [B, T + K - 1, *feat]
  t_len = x.shape[1]

  w_cast = weight.astype(x.dtype)
  # Tap 0 is current token (offset pad_len), tap j is shifted left by j.
  acc = buf[:, pad_len : pad_len + t_len] * w_cast[0][None, None, ...]
  for tap in range(1, k):
    start = pad_len - tap
    acc = acc + buf[:, start : start + t_len] * w_cast[tap][None, None, ...]

  next_state = buf[:, -pad_len:]
  return acc, next_state


_ATTN_RES_NEG_INF = -1e30


def block_attn_res(
    sources: list[jax.Array] | jax.Array,
    pseudo_query: jax.Array,
    eps: float = 1e-6,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
  """Block Attention Residuals (Kimi, arXiv:2603.15031).

  Computes content-dependent softmax depth mixing over `sources` using
  parameter-free RMSNorm on the keys and a learned pseudo-query vector.

  Args:
    sources: Either a list of `N_src` tensors `[B, T, d]` or a stacked tensor
      `[N_src, B, T, d]`.
    pseudo_query: Learned pseudo-query vector `[d]` (zero-initialized for backbone).
    eps: RMSNorm epsilon.
    valid_mask: Optional boolean mask `[N_src]` over uniform padded `sources`
      (`True` = active block/partial state, `False` = unused padding slot).
      Guarantees exact mathematical & gradient equivalence to variable-length `sources`.

  Returns:
    Depth-mixed hidden state `[B, T, d]`.
  """
  if isinstance(sources, (list, tuple)):
    if len(sources) == 1 and valid_mask is None:
      return sources[0]
    v = jnp.stack(sources, axis=0)  # [N_src, B, T, d]
  else:
    v = sources
    if v.shape[0] == 1 and valid_mask is None:
      return v[0]

  orig_dtype = v.dtype
  v_f32 = v.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(v_f32), axis=-1, keepdims=True) + eps)
  k_f32 = v_f32 * inv_rms  # parameter-free RMSNorm keys
  logits = jnp.einsum("d,nbtd->nbt", pseudo_query.astype(jnp.float32), k_f32)
  if valid_mask is not None:
    mask_3d = valid_mask[:, None, None]
    logits = jnp.where(mask_3d, logits, _ATTN_RES_NEG_INF)
    weights = jax.nn.softmax(logits, axis=0)
    weights = jnp.where(mask_3d, weights, 0.0)
  else:
    weights = jax.nn.softmax(logits, axis=0)
  out = jnp.einsum("nbt,nbtd->btd", weights, v_f32)
  return out.astype(orig_dtype)
