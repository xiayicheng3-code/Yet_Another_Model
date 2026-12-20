"""Pallas TPU (Mosaic) fused Mamba-3 SSD sub-chunk kernel with exact `custom_vjp`.

Fuses the entire intra-chunk + inter-chunk + chunk-state SSD computation for a sub-chunk
`(C=64, R=4, RC=256, N=64, P=128)` inside TPU VMEM (~650 KB per `(b, h)` program), so the
`[B, H, RC, RC]` (`[B, 8, 256, 256]`) quadratic Gram matrix `g_qk` and masked matrix `g_masked`
NEVER touch HBM in either forward or backward!
"""

from __future__ import annotations

from functools import partial

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def _ssd_fwd_pallas_impl(
    q_m: jax.Array,         # [B, H, N, RC] bf16
    k_m: jax.Array,         # [B, H, N, RC] bf16
    v_m: jax.Array,         # [B, H, P, RC] bf16
    h_tilde: jax.Array,     # [B, H, N, P]  f32
    mask_l_pk: jax.Array,   # [B, H, C*C//128, 128] f32
    aux: jax.Array,         # [B, H, 8, RC] f32 (row 0 = exp_cs_rc, row 1 = d_skip bcast)
    *,
    c_len: int,
    r_rank: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  bsz, n_heads, n_state, rc = q_m.shape
  p_dim = v_m.shape[2]
  m_rows = (c_len * c_len) // 128

  def kernel(q_ref, k_ref, v_ref, ht_ref, ml_ref, aux_ref, y_ref, hc_ref):
    q = q_ref[...]                                          # [N, RC] bf16
    k = k_ref[...]                                          # [N, RC] bf16
    v = v_ref[...]                                          # [P, RC] bf16
    ht = ht_ref[...]                                        # [N, P]  f32
    mask_l = ml_ref[...].reshape((c_len, c_len))            # [C, C]  f32
    aux_v = aux_ref[...]                                    # [8, RC] f32
    exp_cs_rc = aux_v[0:1, :]                               # [1, RC] f32
    d_skip_v = aux_v[1:2, :]                                # [1, RC] f32

    mask_rc = jnp.tile(mask_l, (r_rank, r_rank)) if r_rank > 1 else mask_l
    g_qk = lax.dot_general(
        q, k, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [RC, RC] f32
    g_masked = (g_qk * mask_rc).astype(v.dtype)             # [RC, RC] bf16
    y_intra = lax.dot_general(
        v, g_masked, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [P, RC] f32
    qh = lax.dot_general(
        ht.astype(q.dtype), q, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [P, RC] f32
    y_m = y_intra + exp_cs_rc * qh + d_skip_v * v.astype(jnp.float32)
    y_ref[...] = y_m.astype(v.dtype)

    l_last = mask_l[c_len - 1 : c_len, :]                   # [1, C]  f32
    l_last_rc = jnp.tile(l_last, (1, r_rank)) if r_rank > 1 else l_last
    k_w = (k.astype(jnp.float32) * l_last_rc).astype(k.dtype)
    h_chunk = lax.dot_general(
        k_w, v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, P]  f32
    hc_ref[...] = h_chunk

  idx2 = lambda b, h: (b, h, 0, 0)
  return pl.pallas_call(
      kernel,
      out_shape=(
          jax.ShapeDtypeStruct((bsz, n_heads, p_dim, rc), v_m.dtype),
          jax.ShapeDtypeStruct((bsz, n_heads, n_state, p_dim), jnp.float32),
      ),
      grid=(bsz, n_heads),
      in_specs=[
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, p_dim, rc), idx2),
          pl.BlockSpec((None, None, n_state, p_dim), idx2),
          pl.BlockSpec((None, None, m_rows, 128), idx2),
          pl.BlockSpec((None, None, 8, rc), idx2),
      ],
      out_specs=(
          pl.BlockSpec((None, None, p_dim, rc), idx2),
          pl.BlockSpec((None, None, n_state, p_dim), idx2),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel"),
      ),
      interpret=interpret,
  )(q_m, k_m, v_m, h_tilde, mask_l_pk, aux)


def _ssd_bwd_pallas_impl(
    q_m: jax.Array,
    k_m: jax.Array,
    v_m: jax.Array,
    h_tilde: jax.Array,
    mask_l_pk: jax.Array,
    aux: jax.Array,
    dy_m: jax.Array,        # [B, H, P, RC] bf16
    dh_chunk: jax.Array,    # [B, H, N, P]  f32
    *,
    c_len: int,
    r_rank: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  bsz, n_heads, n_state, rc = q_m.shape
  p_dim = v_m.shape[2]
  m_rows = (c_len * c_len) // 128

  def kernel(
      q_ref, k_ref, v_ref, ht_ref, ml_ref, aux_ref, dy_ref, dhc_ref,
      dq_ref, dk_ref, dv_ref, dht_ref, dml_ref, daux_ref,
  ):
    q = q_ref[...]                                          # [N, RC] bf16
    k = k_ref[...]                                          # [N, RC] bf16
    v = v_ref[...]                                          # [P, RC] bf16
    ht = ht_ref[...]                                        # [N, P]  f32
    mask_l = ml_ref[...].reshape((c_len, c_len))            # [C, C]  f32
    aux_v = aux_ref[...]                                    # [8, RC] f32
    exp_cs_rc = aux_v[0:1, :]                               # [1, RC] f32
    d_skip_v = aux_v[1:2, :]                                # [1, RC] f32
    dy = dy_ref[...].astype(jnp.float32)                    # [P, RC] f32
    dhc = dhc_ref[...]                                      # [N, P]  f32

    # Recompute g_qk and g_masked purely in VMEM (zero HBM traffic!)
    mask_rc = jnp.tile(mask_l, (r_rank, r_rank)) if r_rank > 1 else mask_l
    g_qk = lax.dot_general(
        q, k, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [RC, RC] f32
    g_masked = (g_qk * mask_rc).astype(v.dtype)             # [RC, RC] bf16

    dy_bf = dy.astype(v.dtype)
    dg_masked = lax.dot_general(
        dy_bf, v, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [RC, RC] f32
    dv_intra = lax.dot_general(
        dy_bf, g_masked, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [P, RC] f32

    dg_qk = (dg_masked * mask_rc).astype(q.dtype)           # [RC, RC] bf16
    dmask_rc = dg_masked * g_qk                             # [RC, RC] f32
    if r_rank > 1:
      dmask_l = sum(
          dmask_rc[i * c_len : (i + 1) * c_len, j * c_len : (j + 1) * c_len]
          for i in range(r_rank)
          for j in range(r_rank)
      )                                                     # [C, C]  f32
    else:
      dmask_l = dmask_rc

    dq_intra = lax.dot_general(
        k, dg_qk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, RC] f32
    dk_intra = lax.dot_general(
        q, dg_qk, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, RC] f32

    # Inter-chunk y_inter = exp_cs_rc * (ht^T @ q) + d_skip * v
    dy_exp = (dy * exp_cs_rc).astype(q.dtype)               # [P, RC] bf16
    dq_inter = lax.dot_general(
        ht.astype(q.dtype), dy_exp, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, RC] f32
    dht = lax.dot_general(
        q, dy_exp, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, P]  f32
    qh = lax.dot_general(
        ht.astype(q.dtype), q, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [P, RC] f32
    dexp_cs_rc = jnp.sum(dy * qh, axis=0, keepdims=True)    # [1, RC] f32
    dd_skip_v = jnp.sum(dy * v.astype(jnp.float32), axis=0, keepdims=True)
    dv_skip = dy * d_skip_v

    # Chunk-state h_chunk = k_w @ v^T
    l_last = mask_l[c_len - 1 : c_len, :]                   # [1, C]  f32
    l_last_rc = jnp.tile(l_last, (1, r_rank)) if r_rank > 1 else l_last
    k_w = (k.astype(jnp.float32) * l_last_rc).astype(k.dtype)
    dhc_bf = dhc.astype(v.dtype)
    dk_w = lax.dot_general(
        dhc_bf, v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [N, RC] f32
    dv_hc = lax.dot_general(
        dhc_bf, k_w, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )                                                       # [P, RC] f32
    dk_hc = dk_w * l_last_rc
    dl_last_rc = jnp.sum(dk_w * k.astype(jnp.float32), axis=0, keepdims=True)  # [1, RC] f32
    if r_rank > 1:
      dl_last = sum(
          dl_last_rc[:, i * c_len : (i + 1) * c_len] for i in range(r_rank)
      )                                                     # [1, C] f32
    else:
      dl_last = dl_last_rc
    last_row_mask = (jnp.arange(c_len, dtype=jnp.int32) == (c_len - 1))[:, None]
    dmask_l = dmask_l + jnp.where(last_row_mask, dl_last, 0.0)

    dq_ref[...] = (dq_intra + dq_inter).astype(q.dtype)
    dk_ref[...] = (dk_intra + dk_hc).astype(k.dtype)
    dv_ref[...] = (dv_intra + dv_skip + dv_hc).astype(v.dtype)
    dht_ref[...] = dht
    dml_ref[...] = dmask_l.reshape((m_rows, 128))
    daux_out = jnp.concatenate(
        [dexp_cs_rc, dd_skip_v, jnp.zeros((6, rc), dtype=jnp.float32)], axis=0
    )
    daux_ref[...] = daux_out

  idx2 = lambda b, h: (b, h, 0, 0)
  return pl.pallas_call(
      kernel,
      out_shape=(
          jax.ShapeDtypeStruct((bsz, n_heads, n_state, rc), q_m.dtype),
          jax.ShapeDtypeStruct((bsz, n_heads, n_state, rc), k_m.dtype),
          jax.ShapeDtypeStruct((bsz, n_heads, p_dim, rc), v_m.dtype),
          jax.ShapeDtypeStruct((bsz, n_heads, n_state, p_dim), jnp.float32),
          jax.ShapeDtypeStruct((bsz, n_heads, m_rows, 128), jnp.float32),
          jax.ShapeDtypeStruct((bsz, n_heads, 8, rc), jnp.float32),
      ),
      grid=(bsz, n_heads),
      in_specs=[
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, p_dim, rc), idx2),
          pl.BlockSpec((None, None, n_state, p_dim), idx2),
          pl.BlockSpec((None, None, m_rows, 128), idx2),
          pl.BlockSpec((None, None, 8, rc), idx2),
          pl.BlockSpec((None, None, p_dim, rc), idx2),
          pl.BlockSpec((None, None, n_state, p_dim), idx2),
      ],
      out_specs=(
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, n_state, rc), idx2),
          pl.BlockSpec((None, None, p_dim, rc), idx2),
          pl.BlockSpec((None, None, n_state, p_dim), idx2),
          pl.BlockSpec((None, None, m_rows, 128), idx2),
          pl.BlockSpec((None, None, 8, rc), idx2),
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel"),
      ),
      interpret=interpret,
  )(q_m, k_m, v_m, h_tilde, mask_l_pk, aux, dy_m, dh_chunk)


@partial(jax.custom_vjp, nondiff_argnames=("c_len", "r_rank", "interpret"))
def mamba3_ssd_subchunk_pallas(
    q_m: jax.Array,
    k_m: jax.Array,
    v_m: jax.Array,
    h_tilde: jax.Array,
    mask_l_pk: jax.Array,
    aux: jax.Array,
    c_len: int = 64,
    r_rank: int = 4,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  return _ssd_fwd_pallas_impl(
      q_m, k_m, v_m, h_tilde, mask_l_pk, aux,
      c_len=c_len, r_rank=r_rank, interpret=interpret,
  )


def _ssd_fwd_rule(q_m, k_m, v_m, h_tilde, mask_l_pk, aux, c_len, r_rank, interpret):
  out = _ssd_fwd_pallas_impl(
      q_m, k_m, v_m, h_tilde, mask_l_pk, aux,
      c_len=c_len, r_rank=r_rank, interpret=interpret,
  )
  return out, (q_m, k_m, v_m, h_tilde, mask_l_pk, aux)


def _ssd_bwd_rule(c_len, r_rank, interpret, res, g):
  q_m, k_m, v_m, h_tilde, mask_l_pk, aux = res
  dy_m, dh_chunk = g
  return _ssd_bwd_pallas_impl(
      q_m, k_m, v_m, h_tilde, mask_l_pk, aux,
      dy_m.astype(v_m.dtype), dh_chunk.astype(jnp.float32),
      c_len=c_len, r_rank=r_rank, interpret=interpret,
  )


mamba3_ssd_subchunk_pallas.defvjp(_ssd_fwd_rule, _ssd_bwd_rule)


def can_use_mamba3_pallas(
    c_len: int, r_rank: int, n_state: int, p_dim: int
) -> bool:
  """Return True when shapes satisfy Mosaic TPU `(8, 128)` VMEM alignment."""
  rc = c_len * r_rank
  return (
      jax.default_backend() == "tpu"
      and (c_len * c_len) % 1024 == 0
      and rc % 128 == 0
      and n_state % 8 == 0
      and p_dim % 128 == 0
  )
