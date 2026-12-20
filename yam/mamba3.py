"""Mamba-3 Sequence Mixer (Lahoti, Dao, Gu et al., arXiv:2603.15569) in pure JAX/Flax.

Implements all three Mamba-3 innovations plus hybrid architectural refinements, designed for
hardware-efficient TPU v5e MXU matmuls and bit-exact chunked-training == single-token-decode
equivalence:
  1. Exponential-Trapezoidal Discretization (Proposition 1, Eq. 5-7):
       H_t = alpha_t * H_{t-1} + beta_t * U_{t-1} + gamma_t * U_t
     where alpha_t = exp(dt_t * A_t), beta_t = (1 - lam_t) * dt_t * alpha_t,
     gamma_t = lam_t * dt_t, and A_t = -max(heavy_tail(dd_A_t), A_floor) for WSD stability.
     Replaces the external short causal conv when combined with learned headwise B/C biases.
  2. Complex-Valued State Transition via Data-Dependent RoPE (Propositions 2-4, Eq. 8-11):
     Cumulative per-head phase theta_t = theta_{t-1} + dt_t * angles_t rotates the first
     `rope_fraction` of `B` and `C` by `R(-theta_t)`, enabling rotational state tracking
     with pure real-valued MXU operations.
  3. Multi-Input, Multi-Output (MIMO, Section 3.3):
     Expands B, C to rank R (`[R, H, N]`) and scales per-head x, z, y with lightweight
     `[H, R, P]` vectors (`mimo_x`, `mimo_z`, `mimo_o`), converting rank-1 outer-product
     state updates into rank-R matrix multiplications on the SAME `[H, N, P]` SSM state
     (R=1 reduces cleanly to SISO).
  4. Hybrid Pre-Gate Headwise RMSNorm (Section 3.4, Table 2):
     `RMSNorm_P(y_r) * silu(z_r)` stabilizes long-context retrieval when interleaved with
     Joint-Softmax GQA Attention layers.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from yam.config import YAMConfig
from yam.nn_ops import rms_norm_with_scale


class Mamba3State(NamedTuple):
  """Fixed-size recurrent state carried across chunks or single-token decode steps.

  Leading batch/layer axes depend on context:
    - Single layer: `ssm_state [B, H, N, P]`, `angle_state [B, H, S_rot]`,
      `k_state [B, R, H, N]`, `v_state [B, H, P]`.
    - Stacked across `M` Mamba-3 layers: `[B, M, ...]` (or `[M, B, ...]` inside scans).
  """

  ssm_state: jax.Array    # float32 hidden state H_{t-1}
  angle_state: jax.Array  # float32 cumulative rotary phase theta_{t-1}
  k_state: jax.Array      # compute dtype rotated K_{t-1} (for trapezoidal step)
  v_state: jax.Array      # compute dtype unscaled x_{t-1} (for trapezoidal step)


def make_zero_mamba3_state(
    bsz: int,
    n_mamba_layers: int,
    cfg: YAMConfig,
) -> Mamba3State:
  """Allocate zero-initialized stacked `Mamba3State` of shape `[B, n_mamba_layers, ...]`."""
  h = cfg.mamba3_nheads
  n = cfg.mamba3_d_state
  p = cfg.mamba3_headdim
  r = cfg.mamba3_mimo_rank
  s_rot = cfg.mamba3_num_rope_angles
  dtype = cfg.dtype
  return Mamba3State(
      ssm_state=jnp.zeros((bsz, n_mamba_layers, h, n, p), dtype=jnp.float32),
      angle_state=jnp.zeros((bsz, n_mamba_layers, h, s_rot), dtype=jnp.float32),
      k_state=jnp.zeros((bsz, n_mamba_layers, r, h, n), dtype=dtype),
      v_state=jnp.zeros((bsz, n_mamba_layers, h, p), dtype=dtype),
  )


def heavy_tail_activation(x: jax.Array) -> jax.Array:
  """Positive smooth heavy-tail activation for data-dependent A (official `mamba3.py`).

  f(x) = 1 + x          if x >= 0
       = 1 / (1 - x)    if x < 0

  Improves stability during WSD training and at higher learning rates.
  """
  neg = jnp.minimum(x, 0.0)
  pos = jnp.maximum(x, 0.0)
  return pos + jnp.reciprocal(1.0 - neg)


def _make_dt_bias_init(dt_min: float, dt_max: float, dt_init_floor: float):
  """Initialize `dt_bias` so `softplus(dt_bias)` is log-uniform in `[dt_min, dt_max]`."""
  log_min = math.log(dt_min)
  log_max = math.log(dt_max)

  def _init(key: jax.Array, shape: tuple[int, ...], dtype=jnp.float32) -> jax.Array:
    u = jax.random.uniform(key, shape, dtype=jnp.float32)
    dt = jnp.exp(u * (log_max - log_min) + log_min)
    dt = jnp.maximum(dt, dt_init_floor)
    # Inverse softplus: log(exp(dt) - 1) = dt + log(-expm1(-dt))
    inv_sp = dt + jnp.log(-jnp.expm1(-dt))
    return inv_sp.astype(dtype)

  return _init


def _apply_mamba3_rope(u: jax.Array, theta: jax.Array) -> jax.Array:
  """Apply data-dependent `R(-theta) = R(theta)^T` to the first `2 * S_rot` entries of `u`.

  Args:
    u: `[B, T, R, H, N]` (or `[B, R, H, N]` when single-step).
    theta: `[B, T, H, S_rot]` (or `[B, H, S_rot]`) cumulative phase angles in FP32.

  Returns:
    Rotated tensor with the same shape and dtype as `u`.
  """
  s_rot = theta.shape[-1]
  rot_dim = 2 * s_rot
  cos = jnp.cos(theta)
  sin = jnp.sin(theta)
  # Insert rank broadcast dim right before head dim H.
  cos = jnp.expand_dims(cos, axis=-3)
  sin = jnp.expand_dims(sin, axis=-3)

  u_rot = u[..., :rot_dim].astype(jnp.float32)
  u1 = u_rot[..., :s_rot]
  u2 = u_rot[..., s_rot:]
  # R(-theta): [cos, sin; -sin, cos] so (R(-theta_t) C)^T (R(-theta_s) B) = C^T R(theta_t - theta_s) B
  y1 = u1 * cos + u2 * sin
  y2 = -u1 * sin + u2 * cos
  y_rot = jnp.concatenate([y1, y2], axis=-1).astype(u.dtype)
  if rot_dim == u.shape[-1]:
    return y_rot
  return jnp.concatenate([y_rot, u[..., rot_dim:]], axis=-1)


def _mamba3_ssd_subchunk(
    h_prev: jax.Array,
    k_prev: jax.Array,
    v_prev: jax.Array,
    q_c: jax.Array,
    k_c: jax.Array,
    v_c: jax.Array,
    adt_c: jax.Array,
    dt_c: jax.Array,
    lam_c: jax.Array,
    d_skip: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  """Exact TPU-MXU parallel SSD evaluation of one Mamba-3 sub-chunk of length `C`.

  Mathematically identical to unrolling:
    H_t = alpha_t * H_{t-1} + beta_t * U_{t-1} + gamma_t * U_t
    Y_{t,r} = Q_{t,r}^T H_t + D * V_{t,r}
  where `U_t = sum_r K_{t,r} V_{t,r}^T`, `alpha_t = exp(adt_t)`,
  `beta_t = (1 - lam_t) * dt_t * alpha_t`, `gamma_t = lam_t * dt_t`.

  Args:
    h_prev: `[B, H, N, P]` FP32 SSM state entering the sub-chunk.
    k_prev: `[B, R, H, N]` rotated K from the token immediately preceding the sub-chunk.
    v_prev: `[B, R, H, P]` MIMO-scaled V from the token immediately preceding the sub-chunk.
    q_c, k_c: `[B, C, R, H, N]` rotated Q (=C), K (=B) in compute dtype.
    v_c: `[B, C, R, H, P]` MIMO-scaled V (=x * mimo_x) in compute dtype.
    adt_c, dt_c, lam_c: `[B, C, H]` FP32 discretization scalars.
    d_skip: `[H]` FP32 skip gain.

  Returns:
    `(y_c [B, C, R, H, P] FP32, (h_new, k_last, v_last))`.
  """
  bsz, c_len, r_rank, n_heads, n_state = q_c.shape
  p_dim = v_c.shape[-1]
  cr = c_len * r_rank  # 32 * 4 = 128 -> exact TPU v5e MXU / T(8, 128) tile!

  # 1. Fold t=0 trapezoidal boundary term into H_tilde:
  #    alpha_0 * H_{-1} + beta_0 * U_{-1} = alpha_0 * (H_{-1} + (1 - lam_0) * dt_0 * U_{-1})
  b0_scale = (1.0 - lam_c[:, 0, :]) * dt_c[:, 0, :]  # [B, H] FP32
  u_prev = jnp.einsum("brhn,brhp->bhnp", k_prev, v_prev, preferred_element_type=jnp.float32)
  h_tilde = h_prev + b0_scale[:, :, None, None] * u_prev  # [B, H, N, P] FP32

  # 2. Exact FP32 exponential-trapezoidal mask L [B, H, C, C]:
  #    L[t, t] = gamma_t
  #    L[t, s] = exp(cs_t - cs_s) * (gamma_s + (1 - lam_{s+1}) * dt_{s+1})  for t > s
  #    L[t, s] = 0                                                          for t < s
  cs = jnp.cumsum(adt_c, axis=1).swapaxes(1, 2)  # [B, H, C] FP32 (<= 0)
  diff = cs[:, :, :, None] - cs[:, :, None, :]  # [B, H, C, C] (<= 0 on lower triangle)

  tril_strict = jnp.tril(jnp.ones((c_len, c_len), dtype=jnp.bool_), k=-1)[None, None, :, :]
  eye_c = jnp.eye(c_len, dtype=jnp.bool_)[None, None, :, :]
  exp_diff = jnp.where(tril_strict, jnp.exp(jnp.where(tril_strict, diff, 0.0)), 0.0)

  gamma = (lam_c * dt_c).swapaxes(1, 2)  # [B, H, C]
  if c_len > 1:
    next_beta_unexp = ((1.0 - lam_c[:, 1:, :]) * dt_c[:, 1:, :]).swapaxes(1, 2)
    w_off = gamma + jnp.concatenate(
        [next_beta_unexp, jnp.zeros((bsz, n_heads, 1), dtype=jnp.float32)], axis=2
    )
  else:
    w_off = gamma
  mask_l = exp_diff * w_off[:, :, None, :] + jnp.where(eye_c, gamma[:, :, :, None], 0.0)

  # 3. Flatten (C, R) -> CR as minor-most axis for exact TPU T(8, 128) zero-padding tiling!
  #    Previously 6D [B, H, C=32, R=4, C=32, R=4] suffered 4.0x TPU padding expansion.
  q_m = jnp.transpose(q_c, (0, 3, 4, 1, 2)).reshape(bsz, n_heads, n_state, cr)  # [B, H, N, CR]
  k_m = jnp.transpose(k_c, (0, 3, 4, 1, 2)).reshape(bsz, n_heads, n_state, cr)  # [B, H, N, CR]
  v_m = jnp.transpose(v_c, (0, 3, 4, 1, 2)).reshape(bsz, n_heads, p_dim, cr)  # [B, H, P, CR]

  # Intra-chunk quadratic matmul: exact 128x128 MXU tile per (B, H) at C=32, R=4
  g_qk = jnp.einsum("bhnq,bhnk->bhqk", q_m, k_m, preferred_element_type=jnp.float32)  # [B, H, CR, CR]
  if r_rank > 1:
    mask_cr = jnp.repeat(jnp.repeat(mask_l, r_rank, axis=2), r_rank, axis=3)
  else:
    mask_cr = mask_l
  g_masked = (g_qk * mask_cr).astype(v_c.dtype)  # [B, H, CR, CR]
  y_intra_m = jnp.einsum("bhqk,bhpk->bhpq", g_masked, v_m, preferred_element_type=jnp.float32)

  # 4. Inter-chunk contribution from H_tilde
  exp_cs = jnp.exp(cs)  # [B, H, C] FP32 in (0, 1]
  exp_cs_cr = jnp.repeat(exp_cs, r_rank, axis=2) if r_rank > 1 else exp_cs  # [B, H, CR]
  qh_m = jnp.einsum("bhnq,bhnp->bhpq", q_m, h_tilde.astype(q_c.dtype), preferred_element_type=jnp.float32)
  y_inter_m = exp_cs_cr[:, :, None, :] * qh_m

  # 5. Residual skip D * V_c -> restore [B, C, R, H, P]
  y_m = y_intra_m + y_inter_m + d_skip[None, :, None, None] * v_m.astype(jnp.float32)
  y_c = jnp.transpose(y_m.reshape(bsz, n_heads, p_dim, c_len, r_rank), (0, 3, 4, 1, 2))

  # 6. End-of-subchunk state update using the last row of L
  l_last = mask_l[:, :, -1, :]  # [B, H, C] FP32
  l_last_cr = jnp.repeat(l_last, r_rank, axis=2) if r_rank > 1 else l_last  # [B, H, CR]
  k_weighted_m = (k_m.astype(jnp.float32) * l_last_cr[:, :, None, :]).astype(k_c.dtype)
  h_chunk = jnp.einsum("bhnk,bhpk->bhnp", k_weighted_m, v_m, preferred_element_type=jnp.float32)
  h_new = exp_cs[:, :, -1][:, :, None, None] * h_tilde + h_chunk

  return y_c, (h_new, k_c[:, -1], v_c[:, -1])


class Mamba3Mixer(nn.Module):
  """Mamba-3 MIMO/SISO sequence mixer (exponential-trapezoidal + complex RoPE + MIMO).

  Supports three mathematically identical execution paths:
    1. `forward_chunk`: Chunk-W execution inside YAM's recurrent trunk, carrying `Mamba3State`.
    2. `forward_full_seq`: Parallel sub-chunked `[B, T]` execution inside YAM's coda block.
    3. `forward_decode_step`: O(1)-state single-token autoregressive decode step.
  """

  cfg: YAMConfig

  def setup(self) -> None:
    d_model = self.cfg.d_model
    d_inner = self.cfg.mamba3_d_inner
    d_state = self.cfg.mamba3_d_state
    headdim = self.cfg.mamba3_headdim
    nheads = self.cfg.mamba3_nheads
    ngroups = self.cfg.mamba3_ngroups
    mimo_rank = self.cfg.mamba3_mimo_rank
    num_rope_angles = self.cfg.mamba3_num_rope_angles
    dtype = self.cfg.dtype

    # Single fused input projection matching official `state-spaces/mamba/modules/mamba3.py`:
    # [z, x, B, C, dd_dt, dd_A, trap, angles]
    d_in_proj = (
        2 * d_inner
        + 2 * d_state * ngroups * mimo_rank
        + 3 * nheads
        + num_rope_angles
    )
    self.in_proj = nn.Dense(
        d_in_proj, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="in_proj"
    )

    self.dt_bias = self.param(
        "dt_bias",
        _make_dt_bias_init(
            self.cfg.mamba3_dt_min, self.cfg.mamba3_dt_max, self.cfg.mamba3_dt_init_floor
        ),
        (nheads,),
        jnp.float32,
    )

    # Head-specific channelwise B/C biases initialized to 1.0 (added after BCNorm, before RoPE)
    self.b_bias = self.param(
        "b_bias", nn.initializers.ones, (nheads, mimo_rank, d_state), jnp.float32
    )
    self.c_bias = self.param(
        "c_bias", nn.initializers.ones, (nheads, mimo_rank, d_state), jnp.float32
    )

    # B/C RMSNorm (QK-Norm analog)
    self.b_norm_scale = self.param("b_norm_scale", nn.initializers.ones, (d_state,), jnp.float32)
    self.c_norm_scale = self.param("c_norm_scale", nn.initializers.ones, (d_state,), jnp.float32)

    # Lightweight MIMO elementwise rank-expansion / reduction vectors
    if mimo_rank > 1:
      inv_r = 1.0 / float(mimo_rank)
      self.mimo_x = self.param(
          "mimo_x",
          nn.initializers.constant(inv_r),
          (nheads, mimo_rank, headdim),
          jnp.float32,
      )
      self.mimo_z = self.param(
          "mimo_z",
          nn.initializers.ones,
          (nheads, mimo_rank, headdim),
          jnp.float32,
      )
      self.mimo_o = self.param(
          "mimo_o",
          nn.initializers.constant(inv_r),
          (nheads, mimo_rank, headdim),
          jnp.float32,
      )

    # Skip connection D (initialized to 1.0)
    self.d_skip = self.param("d_skip", nn.initializers.ones, (nheads,), jnp.float32)

    # Hybrid pre-gate headwise RMSNorm (crucial for long-context retrieval in hybrids)
    if self.cfg.mamba3_outproj_norm:
      self.out_norm_scale = self.param(
          "out_norm_scale", nn.initializers.ones, (nheads, headdim), jnp.float32
      )

    self.out_proj = nn.Dense(
        d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="out_proj"
    )

  def _split_and_preprocess(self, u: jax.Array):
    """Project `u [B, T, d_model]` and prepare `(z, x, B_bar, C_bar, adt, dt, lam, angles)`."""
    bsz, seq_len, _ = u.shape
    d_inner = self.cfg.mamba3_d_inner
    d_state = self.cfg.mamba3_d_state
    headdim = self.cfg.mamba3_headdim
    nheads = self.cfg.mamba3_nheads
    ngroups = self.cfg.mamba3_ngroups
    mimo_rank = self.cfg.mamba3_mimo_rank
    num_rope = self.cfg.mamba3_num_rope_angles
    bc_dim = d_state * ngroups * mimo_rank

    proj = self.in_proj(u)
    i0 = d_inner
    i1 = i0 + d_inner
    i2 = i1 + bc_dim
    i3 = i2 + bc_dim
    i4 = i3 + nheads
    i5 = i4 + nheads
    i6 = i5 + nheads

    z = proj[..., :i0].reshape(bsz, seq_len, nheads, headdim)
    x = proj[..., i0:i1].reshape(bsz, seq_len, nheads, headdim)
    b_raw = proj[..., i1:i2].reshape(bsz, seq_len, mimo_rank, ngroups, d_state)
    c_raw = proj[..., i2:i3].reshape(bsz, seq_len, mimo_rank, ngroups, d_state)
    dd_dt = proj[..., i3:i4]
    dd_a = proj[..., i4:i5]
    trap_raw = proj[..., i5:i6]
    angles_raw = proj[..., i6 : i6 + num_rope].astype(jnp.float32)

    # Discretization scalars strictly in FP32
    a_val = -jnp.maximum(heavy_tail_activation(dd_a.astype(jnp.float32)), self.cfg.mamba3_a_floor)
    dt = jax.nn.softplus(dd_dt.astype(jnp.float32) + self.dt_bias[None, None, :])
    adt = a_val * dt
    lam = jax.nn.sigmoid(trap_raw.astype(jnp.float32))

    # B/C RMSNorm -> broadcast G -> H -> add head-specific biases
    b_norm = rms_norm_with_scale(b_raw, self.b_norm_scale, eps=1e-5)
    c_norm = rms_norm_with_scale(c_raw, self.c_norm_scale, eps=1e-5)
    if ngroups < nheads:
      rep = nheads // ngroups
      b_norm = jnp.repeat(b_norm, rep, axis=3)
      c_norm = jnp.repeat(c_norm, rep, axis=3)

    b_bias_bcast = jnp.swapaxes(self.b_bias, 0, 1)[None, None, ...].astype(b_norm.dtype)
    c_bias_bcast = jnp.swapaxes(self.c_bias, 0, 1)[None, None, ...].astype(c_norm.dtype)
    b_bar = b_norm + b_bias_bcast  # [B, T, R, H, N]
    c_bar = c_norm + c_bias_bcast  # [B, T, R, H, N]

    return z, x, b_bar, c_bar, adt, dt, lam, angles_raw

  def _expand_v_mimo(self, x: jax.Array) -> jax.Array:
    """Expand `x [..., H, P]` -> `V [..., R, H, P]` via lightweight `mimo_x`."""
    if self.cfg.mamba3_mimo_rank > 1:
      mx = jnp.swapaxes(self.mimo_x.astype(x.dtype), 0, 1)  # [R, H, P]
      if x.ndim == 4:  # [B, T, H, P]
        return x[:, :, None, :, :] * mx[None, None, :, :, :]
      # [B, H, P]
      return x[:, None, :, :] * mx[None, :, :, :]
    return jnp.expand_dims(x, axis=-3)

  def _postprocess_and_out_proj(self, y_r: jax.Array, z: jax.Array) -> jax.Array:
    """Apply pre-gate headwise RMSNorm + SiLU gate + MIMO reduction + `out_proj`.

    Args:
      y_r: `[B, T, R, H, P]` SSM+skip output (compute dtype or FP32).
      z: `[B, T, H, P]` gate pre-activation.
    """
    bsz, seq_len, _, nheads, headdim = y_r.shape
    dtype = z.dtype
    y_in = y_r.astype(dtype)
    if self.cfg.mamba3_mimo_rank > 1:
      z_r = jnp.einsum("bthp,hrp->btrhp", z, self.mimo_z.astype(dtype))
    else:
      z_r = z[:, :, None, :, :]

    if self.cfg.mamba3_outproj_norm:
      y_norm = rms_norm_with_scale(
          y_in, self.out_norm_scale[None, None, None, :, :], eps=1e-5
      )
      y_gated = y_norm * jax.nn.silu(z_r)
    else:
      y_gated = y_in * jax.nn.silu(z_r)

    if self.cfg.mamba3_mimo_rank > 1:
      y_merged = jnp.einsum(
          "btrhp,hrp->bthp",
          y_gated,
          self.mimo_o.astype(dtype),
          preferred_element_type=jnp.float32,
      ).astype(dtype)
    else:
      y_merged = y_gated[:, :, 0, :, :].astype(dtype)

    return self.out_proj(y_merged.reshape(bsz, seq_len, nheads * headdim))

  def init_mixer_params(self, u_dummy: jax.Array) -> jax.Array:
    """Lightweight 1-token parameter initializer for `nn.vmap` layer stacking."""
    z, x, b_bar, c_bar, adt, dt, lam, angles_raw = self._split_and_preprocess(u_dummy)
    v_r = self._expand_v_mimo(x)
    # Touch every parameter so Flax initializes all leaves without running a full scan
    y_dummy = (
        v_r.astype(jnp.float32) * self.d_skip[None, None, None, :, None]
        + 0.0 * jnp.sum(b_bar + c_bar, axis=-1, keepdims=True).astype(jnp.float32)
        + 0.0 * (adt + dt + lam)[:, :, None, :, None]
        + 0.0 * jnp.sum(angles_raw, axis=-1)[:, :, None, None, None]
    )
    return self._postprocess_and_out_proj(y_dummy, z)

  def forward_chunk(
      self,
      u: jax.Array,
      prev_state: Mamba3State | None = None,
  ) -> tuple[jax.Array, Mamba3State]:
    """Run exact sub-chunked parallel Mamba-3 SSD over `u [B, T_seg, d_model]`.

    Args:
      u: Input activations `[B, T_seg, d_model]` (`T_seg` divisible by effective sub-chunk `C`).
      prev_state: Optional entering `Mamba3State` from previous chunk (zeros if None).

    Returns:
      `(out [B, T_seg, d_model], next_state)`.
    """
    bsz, seq_len, _ = u.shape
    h = self.cfg.mamba3_nheads
    n = self.cfg.mamba3_d_state
    p = self.cfg.mamba3_headdim
    r = self.cfg.mamba3_mimo_rank
    s_rot = self.cfg.mamba3_num_rope_angles
    dtype = u.dtype

    if prev_state is None:
      h_prev = jnp.zeros((bsz, h, n, p), dtype=jnp.float32)
      angle_prev = jnp.zeros((bsz, h, s_rot), dtype=jnp.float32)
      k_prev = jnp.zeros((bsz, r, h, n), dtype=dtype)
      v_prev_raw = jnp.zeros((bsz, h, p), dtype=dtype)
    else:
      h_prev = prev_state.ssm_state.astype(jnp.float32)
      angle_prev = prev_state.angle_state.astype(jnp.float32)
      k_prev = prev_state.k_state.astype(dtype)
      v_prev_raw = prev_state.v_state.astype(dtype)

    z, x, b_bar, c_bar, adt, dt, lam, angles_raw = self._split_and_preprocess(u)

    # Cumulative per-head data-dependent RoPE phase across the segment
    dtheta = dt[..., None] * angles_raw[:, :, None, :]  # [B, T_seg, H, S_rot] FP32
    theta = angle_prev[:, None, :, :] + jnp.cumsum(dtheta, axis=1)
    next_angle = theta[:, -1, :, :]

    k_all = _apply_mamba3_rope(b_bar, theta)  # [B, T_seg, R, H, N]
    q_all = _apply_mamba3_rope(c_bar, theta)  # [B, T_seg, R, H, N]
    v_all = self._expand_v_mimo(x)  # [B, T_seg, R, H, P]
    v_prev = self._expand_v_mimo(v_prev_raw)  # [B, R, H, P]

    c_sub = math.gcd(seq_len, self.cfg.mamba3_chunk_size)
    n_sub = seq_len // c_sub

    if n_sub == 1:
      y_all, (h_final, _, _) = _mamba3_ssd_subchunk(
          h_prev, k_prev, v_prev, q_all, k_all, v_all, adt, dt, lam, self.d_skip
      )
    else:
      q_sub = q_all.reshape(bsz, n_sub, c_sub, r, h, n).swapaxes(0, 1)
      k_sub = k_all.reshape(bsz, n_sub, c_sub, r, h, n).swapaxes(0, 1)
      v_sub = v_all.reshape(bsz, n_sub, c_sub, r, h, p).swapaxes(0, 1)
      adt_sub = adt.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)
      dt_sub = dt.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)
      lam_sub = lam.reshape(bsz, n_sub, c_sub, h).swapaxes(0, 1)

      def _sub_body(carry, xs):
        hp, kp, vp = carry
        qc, kc, vc, adtc, dtc, lamc = xs
        yc, next_carry = _mamba3_ssd_subchunk(
            hp, kp, vp, qc, kc, vc, adtc, dtc, lamc, self.d_skip
        )
        return next_carry, yc

      _scan_body = (
          jax.checkpoint(_sub_body, prevent_cse=False)
          if self.cfg.remat_mamba3_subchunks
          else _sub_body
      )
      (h_final, _, _), y_sub = jax.lax.scan(
          _scan_body,
          (h_prev, k_prev, v_prev),
          (q_sub, k_sub, v_sub, adt_sub, dt_sub, lam_sub),
      )
      y_all = y_sub.swapaxes(0, 1).reshape(bsz, seq_len, r, h, p)

    out = self._postprocess_and_out_proj(y_all, z)
    next_state = Mamba3State(
        ssm_state=h_final,
        angle_state=next_angle,
        k_state=k_all[:, -1],
        v_state=x[:, -1],
    )
    return out, next_state

  def forward_full_seq(self, u: jax.Array) -> jax.Array:
    """Memory-safe macro-chunked `[B, T]` Mamba-3 forward (used by the Coda block).

    Splits long sequences (`T = 2048`) into macro-chunks (default 256 tokens -> 8 macro-chunks
    x 8 inner sub-chunks of 32) and checkpoints at the macro-chunk level when
    `cfg.remat_coda_layers=True`, preventing 3-level nested remat while keeping HBM bounded.
    """
    bsz, seq_len, d_model = u.shape
    target_macro = max(self.cfg.chunk_size, 256)
    if seq_len > target_macro and seq_len % target_macro == 0:
      macro_len = target_macro
    elif seq_len > self.cfg.chunk_size and seq_len % self.cfg.chunk_size == 0:
      macro_len = self.cfg.chunk_size
    else:
      macro_len = seq_len

    if self.is_initializing() or seq_len <= macro_len:
      out, _ = self.forward_chunk(u, prev_state=None)
      return out

    n_macro = seq_len // macro_len
    u_chunks = u.reshape(bsz, n_macro, macro_len, d_model).swapaxes(0, 1)  # [M, B, macro, d]
    h = self.cfg.mamba3_nheads
    n = self.cfg.mamba3_d_state
    p = self.cfg.mamba3_headdim
    r = self.cfg.mamba3_mimo_rank
    s_rot = self.cfg.mamba3_num_rope_angles
    init_state = Mamba3State(
        ssm_state=jnp.zeros((bsz, h, n, p), dtype=jnp.float32),
        angle_state=jnp.zeros((bsz, h, s_rot), dtype=jnp.float32),
        k_state=jnp.zeros((bsz, r, h, n), dtype=u.dtype),
        v_state=jnp.zeros((bsz, h, p), dtype=u.dtype),
    )
    mixer_eval = Mamba3Mixer(self.cfg, parent=None)
    params_self = self.variables["params"]

    def _macro_step(carry_state: Mamba3State, u_c: jax.Array):
      out_c, next_state = mixer_eval.apply(
          {"params": params_self}, u_c, carry_state, method=Mamba3Mixer.forward_chunk
      )
      return next_state, out_c

    _macro_fn = (
        jax.checkpoint(_macro_step, prevent_cse=False)
        if self.cfg.remat_coda_layers
        else _macro_step
    )
    _, out_chunks = jax.lax.scan(_macro_fn, init_state, u_chunks)
    return out_chunks.swapaxes(0, 1).reshape(bsz, seq_len, d_model)

  def forward_decode_step(
      self,
      u_t: jax.Array,
      prev_state: Mamba3State,
  ) -> tuple[jax.Array, Mamba3State]:
    """Single-token O(1)-state autoregressive Mamba-3 MIMO/SISO decode step.

    Args:
      u_t: `[B, 1, d_model]` single token input.
      prev_state: `Mamba3State` from step `t - 1`.

    Returns:
      `(out_t [B, 1, d_model], next_state)`.
    """
    z, x, b_bar, c_bar, adt, dt, lam, angles_raw = self._split_and_preprocess(u_t)

    # Single-step scalars (squeeze T=1)
    adt_t = adt[:, 0, :]  # [B, H] FP32
    dt_t = dt[:, 0, :]
    lam_t = lam[:, 0, :]
    alpha_t = jnp.exp(adt_t)
    gamma_t = lam_t * dt_t
    beta_t = (1.0 - lam_t) * dt_t * alpha_t

    dtheta_t = dt_t[..., None] * angles_raw[:, 0, None, :]  # [B, H, S_rot]
    theta_t = prev_state.angle_state.astype(jnp.float32) + dtheta_t

    k_t = _apply_mamba3_rope(b_bar[:, 0], theta_t)  # [B, R, H, N]
    q_t = _apply_mamba3_rope(c_bar[:, 0], theta_t)  # [B, R, H, N]
    x_t = x[:, 0]  # [B, H, P]
    v_t = self._expand_v_mimo(x_t)  # [B, R, H, P]
    v_prev = self._expand_v_mimo(prev_state.v_state.astype(x_t.dtype))  # [B, R, H, P]

    # Rank-R matrix-product state update on fixed [B, H, N, P] SSM state (R x arithmetic intensity!)
    u_prev = jnp.einsum(
        "brhn,brhp->bhnp",
        prev_state.k_state.astype(k_t.dtype),
        v_prev,
        preferred_element_type=jnp.float32,
    )
    u_curr = jnp.einsum("brhn,brhp->bhnp", k_t, v_t, preferred_element_type=jnp.float32)
    h_t = (
        alpha_t[:, :, None, None] * prev_state.ssm_state.astype(jnp.float32)
        + beta_t[:, :, None, None] * u_prev
        + gamma_t[:, :, None, None] * u_curr
    )

    # Output read + D skip
    y_t = (
        jnp.einsum("brhn,bhnp->brhp", q_t, h_t.astype(q_t.dtype), preferred_element_type=jnp.float32)
        + self.d_skip[None, None, :, None] * v_t.astype(jnp.float32)
    )
    out_t = self._postprocess_and_out_proj(y_t[:, None, ...], z)
    next_state = Mamba3State(
        ssm_state=h_t,
        angle_state=theta_t,
        k_state=k_t,
        v_state=x_t,
    )
    return out_t, next_state

  def __call__(self, *args, **kwargs):
    return self.forward_chunk(*args, **kwargs)
