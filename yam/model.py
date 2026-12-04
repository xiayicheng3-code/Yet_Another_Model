"""Yet Another Model (YAM): Full Flax Linen Model, Memory-Safe Custom VJP Scan, and FlashTPA Decode.

Architecture summary:
  1. Pre-scan parallel TN-gram (Tensorized Engram) lookup & absorbed K/V projection
     over `[B, T]`.
  2. Chunk-W (W=128) recurrent trunk over AttnRes blocks `0 .. N-2`:
     - Each block runs Block AttnRes -> (optional TN-gram gate) -> Sequence Mixer -> SwiGLU FFN:
       when `use_mamba3_first_layer=True` (default), layer 0 of each block is a Mamba-3 MIMO
       SSM mixer (arXiv:2603.15569) with O(1) recurrent state, and the remaining layers are
       Joint-Softmax GQA (Local SWA-128 + Global `<= t-128`).
     - At the end of block `N-2`, the Unified Global TPA KV Writer composes each
       rank factor `(A_K, B_K, A_V, B_V)` via varying AttnRes mixtures over the
       completed block states and appends the chunk's global KV (Attention layers only)
       into a single pre-allocated buffer.
     - Wrapped in a memory-safe `jax.custom_vjp` reverse scan so backward never
       duplicates the `[B, L_attn, H_kv, T, d_h]` global KV buffer M times in HBM.
  3. Parallel Coda block (block `N-1`): dropped from the global KV writer so it sits
     outside the recurrent cycle and executes in ONE fully parallel `[B, T]` pass
     (ending on an Attention layer so KVShare MTP-1 reuses Layer `L-1` KV).
  4. Final Block AttnRes + RMSNorm + tied LM head.
  5. Exact single-token autoregressive decoding (`init_decode_cache` + `decode_step`)
     using compact FlashTPA factor-space KV caching (8.00x smaller per-token KV than
     full-attention GQA-4 at 800M) plus fixed O(1) Mamba-3 SSM states.
"""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from yam.attention import KVShareQueryAttention, YAMAttention
from yam.config import YAMConfig
from yam.mamba3 import Mamba3Mixer, Mamba3State, make_zero_mamba3_state
from yam.nn_ops import RMSNorm, block_attn_res
from yam.tn_gram import TNGramGate, TNGramMemory
from yam.tpa_kv import TPAGlobalKVWriter, expand_tpa_factors_to_gqa


class TrunkBoundaryState(NamedTuple):
  """Fixed-size boundary state carried between consecutive W-token chunks."""

  prev_loc_k: jax.Array  # [B, n_write_attn_layers, H_kv, W, d_h]
  prev_loc_v: jax.Array  # [B, n_write_attn_layers, H_kv, W, d_h]
  prev_conv_k: jax.Array  # [B, n_write_attn_layers, K-1, H_kv, d_h]
  prev_conv_v: jax.Array  # [B, n_write_attn_layers, K-1, H_kv, d_h]
  prev_glob_conv_bk: jax.Array  # [B, K-1, R_K, d_h]
  prev_glob_conv_bv: jax.Array  # [B, K-1, R_V, d_h]
  prev_tn_conv: jax.Array  # [B, n_tn_trunk, K-1, d_model]
  prev_mamba: Mamba3State  # [B, n_write_mamba_layers, ...] Mamba-3 recurrent states


class DecodeCache(NamedTuple):
  """Compact autoregressive decode state using factorized TPA global KV + SWA ring + Mamba-3."""

  cur_pos: jax.Array  # scalar int32
  # Compact global TPA KV factors (attention layers only!)
  a_k_cache: jax.Array  # [B, max_len, R_K, n_attn_layers, H_kv]
  b_k_cache: jax.Array  # [B, max_len, R_K, d_h]
  a_v_cache: jax.Array  # [B, max_len, R_V, n_attn_layers, H_kv]
  b_v_cache: jax.Array  # [B, max_len, R_V, d_h]
  # Fixed-size SWA-W local ring buffer for attention layers
  k_loc_ring: jax.Array  # [B, n_attn_layers, H_kv, W, d_h]
  v_loc_ring: jax.Array  # [B, n_attn_layers, H_kv, W, d_h]
  loc_ring_pos: jax.Array  # [W] int32 (-1 = empty)
  # 3-token Inkling causal conv states
  conv_k_loc: jax.Array  # [B, n_attn_layers, K-1, H_kv, d_h]
  conv_v_loc: jax.Array  # [B, n_attn_layers, K-1, H_kv, d_h]
  conv_bk: jax.Array  # [B, K-1, R_K, d_h]
  conv_bv: jax.Array  # [B, K-1, R_V, d_h]
  # TN-gram sliding token history & 3-token conv state
  tn_token_hist: jax.Array  # [B, N-1] int32
  tn_conv: jax.Array  # [B, n_tn_total, K-1, d_model]
  # Fixed O(1) Mamba-3 SSM states for first-layer-of-each-block Mamba-3 layers
  mamba_state: Mamba3State  # [B, n_mamba_layers, ...]


class SwiGLUFFN(nn.Module):
  """Dense SwiGLU feed-forward sublayer."""

  cfg: YAMConfig

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    dtype = self.cfg.dtype
    w_gate = nn.Dense(self.cfg.d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_gate")
    w_up = nn.Dense(self.cfg.d_ff, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_up")
    w_down = nn.Dense(self.cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="w_down")
    return w_down(jax.nn.silu(w_gate(x)) * w_up(x))


def _trunk_tn_indices(cfg: YAMConfig) -> tuple[int, ...]:
  if not cfg.use_tn_gram:
    return ()
  return tuple(l_idx for l_idx in cfg.tn_gram_layers if l_idx < cfg.n_write_layers)


def _coda_tn_indices(cfg: YAMConfig) -> tuple[int, ...]:
  if not cfg.use_tn_gram:
    return ()
  return tuple(l_idx for l_idx in cfg.tn_gram_layers if l_idx >= cfg.n_write_layers)


def _make_tn_schedule(
    layer_start: int,
    n_layers_group: int,
    tn_indices: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
  """Build per-layer `(has_tn [N], tn_slot [N])` arrays for a scanned layer group."""
  tn_map = {l_idx: slot for slot, l_idx in enumerate(tn_indices)}
  has_tn = [((layer_start + i) in tn_map) for i in range(n_layers_group)]
  tn_slot = [tn_map.get(layer_start + i, 0) for i in range(n_layers_group)]
  return jnp.asarray(has_tn, dtype=jnp.bool_), jnp.asarray(tn_slot, dtype=jnp.int32)


def _reshape_attn_by_block(arr: jax.Array, n_blocks: int, attn_lpb: int) -> jax.Array:
  """Move attention-layer axis 1 to front and group by block: `[B, n_attn, ...] -> [n_blocks, attn_lpb, B, ...]`."""
  swapped = jnp.swapaxes(arr, 0, 1)
  return swapped.reshape((n_blocks, attn_lpb) + swapped.shape[1:])


def _block_slot_and_masks(
    l_global: jax.Array,
    lpb: int,
    max_sources: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Compute `(cur_slot, is_block_start, pre_mask, mlp_mask)` for uniform `blocks_buf`.

  Layout of `blocks_buf` (`[max_sources, B, T_seg, d_model]`):
    - Slot `0`: token embeddings `b_0`.
    - Slot `b + 1` (`b = l_global // lpb`): holds the in-progress `partial_block` while
      Block `b` is executing (`rem = l_global % lpb`), and seamlessly becomes the completed
      block state `b_{b+1}` once `rem == lpb - 1` finishes.
  """
  b = l_global // lpb
  rem = l_global % lpb
  is_block_start = rem == 0
  cur_slot = b + 1
  n_pre = b + 1 + jnp.where(is_block_start, 0, 1)
  n_mlp = b + 2
  src_idx = jnp.arange(max_sources, dtype=jnp.int32)
  pre_mask = src_idx < n_pre
  mlp_mask = src_idx < n_mlp
  return cur_slot, is_block_start, pre_mask, mlp_mask


def _apply_optional_tn_gate(
    cfg: YAMConfig,
    h_attn: jax.Array,
    partial: jax.Array,
    has_tn_l: jax.Array | None,
    tn_slot_l: jax.Array | None,
    tn_gates_params: Any,
    tn_k_group: jax.Array | None,
    tn_v_group: jax.Array | None,
    tn_conv: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Conditionally apply `TNGramGate` inside `jax.lax.scan` with zero wasted FLOPs on non-TN layers."""
  if has_tn_l is None or tn_gates_params is None:
    return h_attn, partial, tn_conv
  assert tn_slot_l is not None and tn_k_group is not None and tn_v_group is not None

  def _do_tn(operands):
    h_in, p_in, tnc_in = operands
    k_l = tn_k_group[tn_slot_l]
    v_l = tn_v_group[tn_slot_l]
    prev_c = None if tnc_in is None else tnc_in[:, tn_slot_l]
    w_l = jax.tree.map(lambda w: w[tn_slot_l], tn_gates_params)
    delta, next_c = TNGramGate(cfg, parent=None).apply(
        {"params": w_l}, h_in, k_l, v_l, prev_c
    )
    tnc_out = None if tnc_in is None else tnc_in.at[:, tn_slot_l].set(next_c)
    return h_in + delta, p_in + delta, tnc_out

  return jax.lax.cond(has_tn_l, _do_tn, lambda operands: operands, (h_attn, partial, tn_conv))


class YAMLayer(nn.Module):
  """Single homogeneous Transformer layer (Block AttnRes + Joint-GQA + SwiGLU).

  Executed via `jax.lax.scan` over uniform padded `blocks_buf` (`[max_sources, B, T_seg, d]`)
  with layer weights stacked along axis `0` so XLA compiles ONE reusable layer body instead
  of unrolling all `L` layers in forward, backward, and Muon Newton-Schulz.
  """

  cfg: YAMConfig

  def setup(self) -> None:
    d_model = self.cfg.d_model
    # Zero-initialized pseudo-queries per Kimi AttnRes paper (uniform average at init)
    self.attn_res_q = self.param("attn_res_q", nn.initializers.zeros, (d_model,), jnp.float32)
    self.mlp_res_q = self.param("mlp_res_q", nn.initializers.zeros, (d_model,), jnp.float32)
    self.attn_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    self.attn = YAMAttention(self.cfg)
    self.mlp_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    self.mlp = SwiGLUFFN(self.cfg)

  def init_layer_params(self, x_dummy: jax.Array) -> jax.Array:
    """Lightweight 1-token parameter initializer for `nn.vmap` layer stacking."""
    pos_dummy = jnp.zeros((x_dummy.shape[1],), dtype=jnp.int32)
    h = self.attn_norm(x_dummy)
    _, _, v_loc, gate_logits, _, _ = self.attn._project_qkv_and_gate(h, pos_dummy)
    dummy_attn = jnp.repeat(v_loc, self.cfg.kv_groups, axis=1)
    y = self.attn._apply_gate_and_out_proj(dummy_attn, gate_logits)
    m = self.mlp(self.mlp_norm(y))
    return m + self.attn_res_q.astype(m.dtype) + self.mlp_res_q.astype(m.dtype)

  def _pre_attn_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    cur_slot, is_block_start, pre_mask, mlp_mask = _block_slot_and_masks(
        l_global, self.cfg.layers_per_block, blocks_buf.shape[0]
    )
    h_attn = block_attn_res(
        blocks_buf, self.attn_res_q, eps=self.cfg.rms_norm_eps, valid_mask=pre_mask
    )
    partial = jnp.where(is_block_start, jnp.zeros_like(h_attn), blocks_buf[cur_slot])
    h_attn, partial, tn_conv = _apply_optional_tn_gate(
        self.cfg,
        h_attn,
        partial,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    return h_attn, partial, cur_slot, mlp_mask, tn_conv

  def _post_attn_mlp_buf(
      self,
      blocks_buf: jax.Array,
      partial: jax.Array,
      attn_out: jax.Array,
      cur_slot: jax.Array,
      mlp_mask: jax.Array,
  ) -> jax.Array:
    partial = partial + attn_out
    blocks_buf = blocks_buf.at[cur_slot].set(partial)
    h_mlp = block_attn_res(
        blocks_buf, self.mlp_res_q, eps=self.cfg.rms_norm_eps, valid_mask=mlp_mask
    )
    mlp_out = self.mlp(self.mlp_norm(h_mlp))
    partial = partial + mlp_out
    return blocks_buf.at[cur_slot].set(partial)

  def forward_chunk_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      positions: jax.Array,
      chunk_idx: jax.Array,
      k_loc_prev: jax.Array,
      v_loc_prev: jax.Array,
      prev_conv_k: jax.Array,
      prev_conv_v: jax.Array,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array, jax.Array]:
    h_attn, partial, cur_slot, mlp_mask, next_tn_conv = self._pre_attn_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    attn_out, k_loc_curr, v_loc_curr, next_conv_k, next_conv_v = self.attn.forward_chunk(
        self.attn_norm(h_attn),
        positions=positions,
        chunk_idx=chunk_idx,
        k_loc_prev=k_loc_prev,
        v_loc_prev=v_loc_prev,
        prev_conv_k=prev_conv_k,
        prev_conv_v=prev_conv_v,
        k_glob_buf=k_glob_buf,
        v_glob_buf=v_glob_buf,
    )
    blocks_buf = self._post_attn_mlp_buf(blocks_buf, partial, attn_out, cur_slot, mlp_mask)
    return blocks_buf, next_tn_conv, k_loc_curr, v_loc_curr, next_conv_k, next_conv_v

  def forward_full_seq_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      positions: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
  ) -> jax.Array:
    h_attn, partial, cur_slot, mlp_mask, _ = self._pre_attn_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        None,
    )
    attn_out = self.attn.forward_full_seq(
        self.attn_norm(h_attn), positions=positions, k_glob=k_glob, v_glob=v_glob
    )
    return self._post_attn_mlp_buf(blocks_buf, partial, attn_out, cur_slot, mlp_mask)

  def forward_full_seq_with_kv_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      positions: jax.Array,
      k_glob: jax.Array,
      v_glob: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full-sequence forward over uniform `blocks_buf`, also returning `(k_loc, v_loc)`."""
    h_attn, partial, cur_slot, mlp_mask, _ = self._pre_attn_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        None,
    )
    attn_out, k_loc, v_loc = self.attn.forward_full_seq_with_kv(
        self.attn_norm(h_attn), positions=positions, k_glob=k_glob, v_glob=v_glob
    )
    blocks_buf = self._post_attn_mlp_buf(blocks_buf, partial, attn_out, cur_slot, mlp_mask)
    return blocks_buf, k_loc, v_loc

  def forward_decode_step_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      cur_pos: jax.Array,
      k_loc_ring: jax.Array,
      v_loc_ring: jax.Array,
      loc_ring_pos: jax.Array,
      prev_conv_k: jax.Array,
      prev_conv_v: jax.Array,
      a_k_cache_l: jax.Array,
      b_k_cache: jax.Array,
      a_v_cache_l: jax.Array,
      b_v_cache: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array, jax.Array]:
    h_attn, partial, cur_slot, mlp_mask, next_tn_conv = self._pre_attn_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    attn_out, k_loc_ring, v_loc_ring, _, next_conv_k, next_conv_v = (
        self.attn.forward_decode_step(
            self.attn_norm(h_attn),
            cur_pos=cur_pos,
            k_loc_ring=k_loc_ring,
            v_loc_ring=v_loc_ring,
            loc_ring_pos=loc_ring_pos,
            prev_conv_k=prev_conv_k,
            prev_conv_v=prev_conv_v,
            a_k_cache_l=a_k_cache_l,
            b_k_cache=b_k_cache,
            a_v_cache_l=a_v_cache_l,
            b_v_cache=b_v_cache,
        )
    )
    blocks_buf = self._post_attn_mlp_buf(blocks_buf, partial, attn_out, cur_slot, mlp_mask)
    return blocks_buf, next_tn_conv, k_loc_ring, v_loc_ring, next_conv_k, next_conv_v

  def __call__(self, *args, **kwargs):
    return self.forward_chunk_buf(*args, **kwargs)


class YAMMamba3Layer(nn.Module):
  """Single homogeneous hybrid Mamba-3 layer (Block AttnRes + Mamba-3 MIMO + SwiGLU).

  Replaces layer 0 of each AttnRes block when `cfg.use_mamba3_first_layer=True`.
  Uses the exact same uniform padded `blocks_buf` Block AttnRes contract as `YAMLayer`
  so XLA compiles ONE reusable Mamba-3 body + ONE reusable Attention body across all
  blocks (O(1)-depth StableHLO).
  """

  cfg: YAMConfig

  def setup(self) -> None:
    d_model = self.cfg.d_model
    self.attn_res_q = self.param("attn_res_q", nn.initializers.zeros, (d_model,), jnp.float32)
    self.mlp_res_q = self.param("mlp_res_q", nn.initializers.zeros, (d_model,), jnp.float32)
    self.attn_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    self.mixer = Mamba3Mixer(self.cfg)
    self.mlp_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    self.mlp = SwiGLUFFN(self.cfg)

  def init_layer_params(self, x_dummy: jax.Array) -> jax.Array:
    """Lightweight 1-token parameter initializer for `nn.vmap` layer stacking."""
    h = self.attn_norm(x_dummy)
    y = self.mixer.init_mixer_params(h)
    m = self.mlp(self.mlp_norm(y))
    return m + self.attn_res_q.astype(m.dtype) + self.mlp_res_q.astype(m.dtype)

  def _pre_mixer_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    cur_slot, is_block_start, pre_mask, mlp_mask = _block_slot_and_masks(
        l_global, self.cfg.layers_per_block, blocks_buf.shape[0]
    )
    h_mixer = block_attn_res(
        blocks_buf, self.attn_res_q, eps=self.cfg.rms_norm_eps, valid_mask=pre_mask
    )
    partial = jnp.where(is_block_start, jnp.zeros_like(h_mixer), blocks_buf[cur_slot])
    h_mixer, partial, tn_conv = _apply_optional_tn_gate(
        self.cfg,
        h_mixer,
        partial,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    return h_mixer, partial, cur_slot, mlp_mask, tn_conv

  def _post_mixer_mlp_buf(
      self,
      blocks_buf: jax.Array,
      partial: jax.Array,
      mixer_out: jax.Array,
      cur_slot: jax.Array,
      mlp_mask: jax.Array,
  ) -> jax.Array:
    partial = partial + mixer_out
    blocks_buf = blocks_buf.at[cur_slot].set(partial)
    h_mlp = block_attn_res(
        blocks_buf, self.mlp_res_q, eps=self.cfg.rms_norm_eps, valid_mask=mlp_mask
    )
    mlp_out = self.mlp(self.mlp_norm(h_mlp))
    partial = partial + mlp_out
    return blocks_buf.at[cur_slot].set(partial)

  def forward_chunk_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      prev_mamba_state: Mamba3State,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, Mamba3State]:
    h_mixer, partial, cur_slot, mlp_mask, next_tn_conv = self._pre_mixer_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    mixer_out, next_mamba = self.mixer.forward_chunk(self.attn_norm(h_mixer), prev_mamba_state)
    blocks_buf = self._post_mixer_mlp_buf(blocks_buf, partial, mixer_out, cur_slot, mlp_mask)
    return blocks_buf, next_tn_conv, next_mamba

  def forward_full_seq_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
  ) -> jax.Array:
    h_mixer, partial, cur_slot, mlp_mask, _ = self._pre_mixer_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        None,
    )
    mixer_out = self.mixer.forward_full_seq(self.attn_norm(h_mixer))
    return self._post_mixer_mlp_buf(blocks_buf, partial, mixer_out, cur_slot, mlp_mask)

  def forward_decode_step_buf(
      self,
      blocks_buf: jax.Array,
      l_global: jax.Array,
      prev_mamba_state: Mamba3State,
      has_tn_l: jax.Array | None = None,
      tn_slot_l: jax.Array | None = None,
      tn_gates_params: Any = None,
      tn_k_group: jax.Array | None = None,
      tn_v_group: jax.Array | None = None,
      tn_conv: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None, Mamba3State]:
    h_mixer, partial, cur_slot, mlp_mask, next_tn_conv = self._pre_mixer_buf(
        blocks_buf,
        l_global,
        has_tn_l,
        tn_slot_l,
        tn_gates_params,
        tn_k_group,
        tn_v_group,
        tn_conv,
    )
    mixer_out, next_mamba = self.mixer.forward_decode_step(
        self.attn_norm(h_mixer), prev_mamba_state
    )
    blocks_buf = self._post_mixer_mlp_buf(blocks_buf, partial, mixer_out, cur_slot, mlp_mask)
    return blocks_buf, next_tn_conv, next_mamba

  def __call__(self, *args, **kwargs):
    return self.forward_chunk_buf(*args, **kwargs)


class RecurrentTrunkStep(nn.Module):
  """Executes blocks `0 .. n_write_blocks-1` via `jax.lax.scan` and writes global TPA KV."""

  cfg: YAMConfig

  def setup(self) -> None:
    if self.cfg.use_mamba3_first_layer:
      vmap_mamba_cls = nn.vmap(
          YAMMamba3Layer,
          variable_axes={"params": 0},
          split_rngs={"params": True},
          in_axes=0,
          out_axes=0,
          methods=["init_layer_params"],
      )
      self.mamba_layers_vmap = vmap_mamba_cls(self.cfg, name="mamba_layers")
    vmap_layer_cls = nn.vmap(
        YAMLayer,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=0,
        out_axes=0,
        methods=["init_layer_params"],
    )
    self.layers_vmap = vmap_layer_cls(self.cfg, name="layers")
    if len(_trunk_tn_indices(self.cfg)) > 0:
      vmap_tn_cls = nn.vmap(
          TNGramGate,
          variable_axes={"params": 0},
          split_rngs={"params": True},
          in_axes=0,
          out_axes=0,
      )
      self.tn_gates_vmap = vmap_tn_cls(self.cfg, name="tn_gates")
    self.tpa_kv = TPAGlobalKVWriter(self.cfg, name="tpa_kv")

  def __call__(
      self,
      tok_emb_c: jax.Array,
      tn_k_c: jax.Array,
      tn_v_c: jax.Array,
      boundary: TrunkBoundaryState,
      k_glob_buf: jax.Array,
      v_glob_buf: jax.Array,
      chunk_idx: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, TrunkBoundaryState]:
    """Run one chunk `c` through blocks `0 .. n_write_blocks-1` + Global TPA KV Writer.

    Args:
      tok_emb_c: `[B, W, d_model]`
      tn_k_c, tn_v_c: `[n_tn_trunk, B, W, d_model]`
      boundary: `TrunkBoundaryState` from chunk `c - 1` (zeros for chunk 0)
      k_glob_buf, v_glob_buf: `[B, n_attn_layers, H_kv, T, d_h]`
      chunk_idx: Scalar int32 `c`

    Returns:
      `(write_block_states, new_k_glob, new_v_glob, next_boundary)` where:
        - `write_block_states`: `[n_kv_sources, B, W, d_model]`
        - `new_k_glob, new_v_glob`: `[B, n_attn_layers, H_kv, W, d_h]`
        - `next_boundary`: `TrunkBoundaryState` for chunk `c + 1`
    """
    n_wl = self.cfg.n_write_layers
    n_wa = self.cfg.n_write_attn_layers
    n_wm = self.cfg.n_write_mamba_layers
    trunk_tn_idx = _trunk_tn_indices(self.cfg)
    n_tn_trunk = len(trunk_tn_idx)
    dtype = self.cfg.dtype

    if self.is_initializing():
      if self.cfg.use_mamba3_first_layer:
        _ = self.mamba_layers_vmap.init_layer_params(
            jnp.zeros((n_wm, 1, 1, self.cfg.d_model), dtype=dtype)
        )
      _ = self.layers_vmap.init_layer_params(
          jnp.zeros((n_wa, 1, 1, self.cfg.d_model), dtype=dtype)
      )
      if n_tn_trunk > 0:
        z_tn = jnp.zeros((n_tn_trunk, 1, 1, self.cfg.d_model), dtype=dtype)
        _ = self.tn_gates_vmap(z_tn, z_tn, z_tn)

    layer_params = self.variables["params"]["layers"]
    tn_gates_params = self.variables["params"]["tn_gates"] if n_tn_trunk > 0 else None

    bsz, w, d_model = tok_emb_c.shape
    positions = chunk_idx * w + jnp.arange(w, dtype=jnp.int32)
    blocks_buf0 = (
        jnp.zeros((self.cfg.n_kv_sources, bsz, w, d_model), dtype=tok_emb_c.dtype)
        .at[0]
        .set(tok_emb_c)
    )

    tn_k_arg = tn_k_c if n_tn_trunk > 0 else None
    tn_v_arg = tn_v_c if n_tn_trunk > 0 else None
    layer_eval = YAMLayer(self.cfg, parent=None)

    def _trunk_attn_body(carry, xs):
      blocks_buf, tn_conv = carry
      l_idx, lp, kl_p, vl_p, ck_p, cv_p, kg_l, vg_l, has_tn_l, tn_slot_l = xs
      blocks_buf, tn_conv, kl_c, vl_c, n_ck, n_cv = layer_eval.apply(
          {"params": lp},
          blocks_buf,
          l_idx,
          positions,
          chunk_idx,
          kl_p,
          vl_p,
          ck_p,
          cv_p,
          kg_l,
          vg_l,
          has_tn_l,
          tn_slot_l,
          tn_gates_params,
          tn_k_arg,
          tn_v_arg,
          tn_conv,
          method=YAMLayer.forward_chunk_buf,
      )
      return (blocks_buf, tn_conv), (kl_c, vl_c, n_ck, n_cv)

    if self.cfg.use_mamba3_first_layer:
      n_wb = self.cfg.n_write_blocks
      lpb = self.cfg.layers_per_block
      attn_lpb = self.cfg.attn_layers_per_block
      mamba_params = self.variables["params"]["mamba_layers"]
      mamba_eval = YAMMamba3Layer(self.cfg, parent=None)

      l_all = jnp.arange(n_wl, dtype=jnp.int32).reshape(n_wb, lpb)
      l_mamba_xs = l_all[:, 0]
      l_attn_xs = l_all[:, 1:]

      if n_tn_trunk > 0:
        has_tn_all, tn_slot_all = _make_tn_schedule(0, n_wl, trunk_tn_idx)
        has_tn_all = has_tn_all.reshape(n_wb, lpb)
        tn_slot_all = tn_slot_all.reshape(n_wb, lpb)
        has_tn_mamba, tn_slot_mamba = has_tn_all[:, 0], tn_slot_all[:, 0]
        has_tn_attn, tn_slot_attn = has_tn_all[:, 1:], tn_slot_all[:, 1:]
      else:
        has_tn_mamba = tn_slot_mamba = has_tn_attn = tn_slot_attn = None

      layer_params_blk = jax.tree.map(
          lambda arr: arr.reshape((n_wb, attn_lpb) + arr.shape[1:]), layer_params
      )
      kl_prev_blk = _reshape_attn_by_block(boundary.prev_loc_k, n_wb, attn_lpb)
      vl_prev_blk = _reshape_attn_by_block(boundary.prev_loc_v, n_wb, attn_lpb)
      ck_prev_blk = _reshape_attn_by_block(boundary.prev_conv_k, n_wb, attn_lpb)
      cv_prev_blk = _reshape_attn_by_block(boundary.prev_conv_v, n_wb, attn_lpb)
      kg_blk = _reshape_attn_by_block(k_glob_buf[:, :n_wa], n_wb, attn_lpb)
      vg_blk = _reshape_attn_by_block(v_glob_buf[:, :n_wa], n_wb, attn_lpb)
      mamba_prev_xs = jax.tree.map(lambda arr: jnp.swapaxes(arr, 0, 1), boundary.prev_mamba)

      def _trunk_block_body(carry, block_xs):
        blocks_buf, tn_conv = carry
        (
            l_m,
            mp,
            m_prev,
            ht_m,
            ts_m,
            l_a,
            lp_a,
            kl_a,
            vl_a,
            ck_a,
            cv_a,
            kg_a,
            vg_a,
            ht_a,
            ts_a,
        ) = block_xs
        blocks_buf, tn_conv, m_next = mamba_eval.apply(
            {"params": mp},
            blocks_buf,
            l_m,
            m_prev,
            ht_m,
            ts_m,
            tn_gates_params,
            tn_k_arg,
            tn_v_arg,
            tn_conv,
            method=YAMMamba3Layer.forward_chunk_buf,
        )
        (blocks_buf, tn_conv), attn_outs = jax.lax.scan(
            _trunk_attn_body,
            (blocks_buf, tn_conv),
            (l_a, lp_a, kl_a, vl_a, ck_a, cv_a, kg_a, vg_a, ht_a, ts_a),
        )
        return (blocks_buf, tn_conv), (m_next, attn_outs)

      block_scan_xs = (
          l_mamba_xs,
          mamba_params,
          mamba_prev_xs,
          has_tn_mamba,
          tn_slot_mamba,
          l_attn_xs,
          layer_params_blk,
          kl_prev_blk,
          vl_prev_blk,
          ck_prev_blk,
          cv_prev_blk,
          kg_blk,
          vg_blk,
          has_tn_attn,
          tn_slot_attn,
      )
      (write_block_states, next_tn_conv), (mamba_out_xs, (kl_b, vl_b, ck_b, cv_b)) = jax.lax.scan(
          _trunk_block_body, (blocks_buf0, boundary.prev_tn_conv), block_scan_xs
      )
      kl_out = kl_b.reshape((n_wa,) + kl_b.shape[2:])
      vl_out = vl_b.reshape((n_wa,) + vl_b.shape[2:])
      ck_out = ck_b.reshape((n_wa,) + ck_b.shape[2:])
      cv_out = cv_b.reshape((n_wa,) + cv_b.shape[2:])
      next_mamba = jax.tree.map(lambda arr: jnp.swapaxes(arr, 0, 1), mamba_out_xs)
    else:
      l_indices = jnp.arange(n_wl, dtype=jnp.int32)
      kl_prev_xs = jnp.swapaxes(boundary.prev_loc_k, 0, 1)
      vl_prev_xs = jnp.swapaxes(boundary.prev_loc_v, 0, 1)
      ck_prev_xs = jnp.swapaxes(boundary.prev_conv_k, 0, 1)
      cv_prev_xs = jnp.swapaxes(boundary.prev_conv_v, 0, 1)
      kg_xs = jnp.swapaxes(k_glob_buf[:, :n_wa], 0, 1)
      vg_xs = jnp.swapaxes(v_glob_buf[:, :n_wa], 0, 1)
      has_tn_xs, tn_slot_xs = (
          _make_tn_schedule(0, n_wl, trunk_tn_idx) if n_tn_trunk > 0 else (None, None)
      )
      scan_xs = (
          l_indices,
          layer_params,
          kl_prev_xs,
          vl_prev_xs,
          ck_prev_xs,
          cv_prev_xs,
          kg_xs,
          vg_xs,
          has_tn_xs,
          tn_slot_xs,
      )
      (write_block_states, next_tn_conv), (kl_out, vl_out, ck_out, cv_out) = jax.lax.scan(
          _trunk_attn_body, (blocks_buf0, boundary.prev_tn_conv), scan_xs
      )
      next_mamba = boundary.prev_mamba

    # Compose unified TPA KV factors from completed block states and expand to per-attention-layer GQA
    (a_k, b_k, a_v, b_v), (next_glob_conv_bk, next_glob_conv_bv) = self.tpa_kv(
        write_block_states,
        positions=positions,
        prev_conv_bk=boundary.prev_glob_conv_bk,
        prev_conv_bv=boundary.prev_glob_conv_bv,
    )
    new_k_glob, new_v_glob = expand_tpa_factors_to_gqa(a_k, b_k, a_v, b_v)

    # Optional exponential hop damping (1.0 = exact full BPTT for Run 1)
    if self.cfg.kv_hop_gamma < 1.0:
      gamma = self.cfg.kv_hop_gamma
      new_k_glob = gamma * new_k_glob + (1.0 - gamma) * jax.lax.stop_gradient(new_k_glob)
      new_v_glob = gamma * new_v_glob + (1.0 - gamma) * jax.lax.stop_gradient(new_v_glob)

    next_boundary = TrunkBoundaryState(
        prev_loc_k=jnp.swapaxes(kl_out, 0, 1),
        prev_loc_v=jnp.swapaxes(vl_out, 0, 1),
        prev_conv_k=jnp.swapaxes(ck_out, 0, 1),
        prev_conv_v=jnp.swapaxes(cv_out, 0, 1),
        prev_glob_conv_bk=next_glob_conv_bk,
        prev_glob_conv_bv=next_glob_conv_bv,
        prev_tn_conv=next_tn_conv,
        prev_mamba=next_mamba,
    )
    return write_block_states, new_k_glob, new_v_glob, next_boundary


def make_zero_trunk_boundary(bsz: int, cfg: YAMConfig) -> TrunkBoundaryState:
  """Allocate zero-initialized boundary state entering chunk 0."""
  dtype = cfg.dtype
  n_wa = cfg.n_write_attn_layers
  n_wm = cfg.n_write_mamba_layers
  n_tn_trunk = len(_trunk_tn_indices(cfg))
  conv_pad = cfg.kv_conv_kernel - 1
  tn_conv_pad = cfg.tn_gram_conv_kernel - 1
  return TrunkBoundaryState(
      prev_loc_k=jnp.zeros((bsz, n_wa, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_loc_v=jnp.zeros((bsz, n_wa, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype),
      prev_conv_k=jnp.zeros((bsz, n_wa, conv_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_conv_v=jnp.zeros((bsz, n_wa, conv_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      prev_glob_conv_bk=jnp.zeros((bsz, conv_pad, cfg.tpa_rank_k, cfg.head_dim), dtype=dtype),
      prev_glob_conv_bv=jnp.zeros((bsz, conv_pad, cfg.tpa_rank_v, cfg.head_dim), dtype=dtype),
      prev_tn_conv=jnp.zeros((bsz, n_tn_trunk, tn_conv_pad, cfg.d_model), dtype=dtype),
      prev_mamba=make_zero_mamba3_state(bsz, n_wm, cfg),
  )


def _run_trunk_reference(
    trunk_params: Any,
    tok_emb_chunks: jax.Array,
    tn_k_chunks: jax.Array,
    tn_v_chunks: jax.Array,
    cfg: YAMConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Plain Python-unrolled reference trunk scan (used for autodiff unit tests)."""
  trunk_step = RecurrentTrunkStep(cfg, parent=None)
  m_chunks, bsz = tok_emb_chunks.shape[0], tok_emb_chunks.shape[1]
  w = cfg.chunk_size
  seq_len = m_chunks * w
  dtype = cfg.dtype

  k_buf = jnp.zeros((bsz, cfg.n_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  v_buf = jnp.zeros((bsz, cfg.n_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  boundary = make_zero_trunk_boundary(bsz, cfg)

  all_block_states = []
  for c in range(m_chunks):
    chunk_idx = jnp.array(c, dtype=jnp.int32)
    bs_c, new_k, new_v, boundary = trunk_step.apply(
        {"params": trunk_params},
        tok_emb_chunks[c],
        tn_k_chunks[c],
        tn_v_chunks[c],
        boundary,
        k_buf,
        v_buf,
        chunk_idx,
    )
    k_buf = jax.lax.dynamic_update_slice(k_buf, new_k, (0, 0, 0, c * w, 0))
    v_buf = jax.lax.dynamic_update_slice(v_buf, new_v, (0, 0, 0, c * w, 0))
    all_block_states.append(bs_c)

  return jnp.stack(all_block_states, axis=0), k_buf, v_buf


def _trunk_scan_fwd_impl(
    trunk_params: Any,
    tok_emb_chunks: jax.Array,
    tn_k_chunks: jax.Array,
    tn_v_chunks: jax.Array,
    cfg: YAMConfig,
):
  """Forward pass of the memory-safe custom VJP chunk-128 scan.

  Stores ONLY ONE `[B, n_attn_layers, H_kv, T, d_h]` global KV buffer (never M copies!) plus
  per-chunk entry boundary states.
  """
  trunk_step = RecurrentTrunkStep(cfg, parent=None)
  m_chunks, bsz = tok_emb_chunks.shape[0], tok_emb_chunks.shape[1]
  w = cfg.chunk_size
  seq_len = m_chunks * w
  dtype = cfg.dtype

  k_buf0 = jnp.zeros((bsz, cfg.n_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  v_buf0 = jnp.zeros((bsz, cfg.n_attn_layers, cfg.n_kv_heads, seq_len, cfg.head_dim), dtype=dtype)
  boundary0 = make_zero_trunk_boundary(bsz, cfg)

  def scan_body(carry, xs):
    k_buf, v_buf, boundary = carry
    c, tok_c, tnk_c, tnv_c = xs
    bs_c, new_k, new_v, next_boundary = trunk_step.apply(
        {"params": trunk_params},
        tok_c,
        tnk_c,
        tnv_c,
        boundary,
        k_buf,
        v_buf,
        c,
    )
    k_buf = jax.lax.dynamic_update_slice(k_buf, new_k, (0, 0, 0, c * w, 0))
    v_buf = jax.lax.dynamic_update_slice(v_buf, new_v, (0, 0, 0, c * w, 0))
    return (k_buf, v_buf, next_boundary), (bs_c, boundary)

  xs = (jnp.arange(m_chunks, dtype=jnp.int32), tok_emb_chunks, tn_k_chunks, tn_v_chunks)
  (k_buf, v_buf, _), (all_block_states, all_boundary_in) = jax.lax.scan(
      scan_body, (k_buf0, v_buf0, boundary0), xs
  )
  outputs = (all_block_states, k_buf, v_buf)
  residuals = (trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, all_boundary_in, k_buf, v_buf)
  return outputs, residuals


def _trunk_scan_bwd_impl(
    cfg: YAMConfig,
    residuals,
    cotangents,
    return_kv_grad_norms: bool = False,
    return_kv_grad_sq_sums: bool = False,
    keep_fp32_param_grads: bool = False,
):
  """Reverse-scan backward pass with O(1) global KV buffers and FP32 gradient accumulation.

  Because chunk `c` only reads `K_glob[:, :, :, < c*W, :]`, gradients emitted into
  `K_glob` from chunk `c` only touch chunks `< c`. Therefore, scanning backward from
  `c = M-1` down to `0` guarantees `d_k_acc` at slice `c` holds the complete sum of
  gradients from all later chunks AND the coda block before differentiating chunk `c`.

  Both `d_params` and `d_k_acc`/`d_v_acc` are accumulated in FP32 across all `M` chunks
  to prevent BF16 swamping over 16 chunk additions.
  """
  trunk_step = RecurrentTrunkStep(cfg, parent=None)
  trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, all_boundary_in, k_buf, v_buf = residuals
  d_all_block_states, d_k_init, d_v_init = cotangents

  m_chunks, bsz = tok_emb_chunks.shape[0], tok_emb_chunks.shape[1]
  w = cfg.chunk_size

  # Always accumulate 16-chunk gradients in FP32 (even when trunk_params are BF16).
  d_params0 = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float32), trunk_params)
  d_k_acc0 = d_k_init.astype(jnp.float32)
  d_v_acc0 = d_v_init.astype(jnp.float32)
  d_next_boundary0 = make_zero_trunk_boundary(bsz, cfg)

  def rev_body(carry, xs):
    d_params, d_k_acc, d_v_acc, d_next_boundary = carry
    c, tok_c, tnk_c, tnv_c, boundary_c, d_bs_c = xs

    d_new_k_c_f32 = jax.lax.dynamic_slice(
        d_k_acc, (0, 0, 0, c * w, 0), (bsz, cfg.n_attn_layers, cfg.n_kv_heads, w, cfg.head_dim)
    )
    d_new_v_c_f32 = jax.lax.dynamic_slice(
        d_v_acc, (0, 0, 0, c * w, 0), (bsz, cfg.n_attn_layers, cfg.n_kv_heads, w, cfg.head_dim)
    )

    kv_gsq_c = jnp.sum(jnp.square(d_new_k_c_f32)) + jnp.sum(jnp.square(d_new_v_c_f32))

    d_new_k_c = d_new_k_c_f32.astype(k_buf.dtype)
    d_new_v_c = d_new_v_c_f32.astype(v_buf.dtype)

    def single_chunk(p, tok, tnk, tnv, bnd, kb, vb):
      return trunk_step.apply({"params": p}, tok, tnk, tnv, bnd, kb, vb, c)

    _, vjp_fn = jax.vjp(
        single_chunk, trunk_params, tok_c, tnk_c, tnv_c, boundary_c, k_buf, v_buf
    )
    dp_c, d_tok_c, d_tnk_c, d_tnv_c, d_bnd_c, d_k_from_c, d_v_from_c = vjp_fn(
        (d_bs_c, d_new_k_c, d_new_v_c, d_next_boundary)
    )

    d_params = jax.tree.map(lambda acc, g: acc + g.astype(jnp.float32), d_params, dp_c)
    d_k_acc = d_k_acc + d_k_from_c.astype(jnp.float32)
    d_v_acc = d_v_acc + d_v_from_c.astype(jnp.float32)
    return (d_params, d_k_acc, d_v_acc, d_bnd_c), (d_tok_c, d_tnk_c, d_tnv_c, kv_gsq_c)

  xs = (
      jnp.arange(m_chunks, dtype=jnp.int32),
      tok_emb_chunks,
      tn_k_chunks,
      tn_v_chunks,
      all_boundary_in,
      d_all_block_states,
  )
  (d_params, _, _, _), (d_tok_chunks, d_tnk_chunks, d_tnv_chunks, kv_gsqs) = jax.lax.scan(
      rev_body, (d_params0, d_k_acc0, d_v_acc0, d_next_boundary0), xs, reverse=True
  )
  if not keep_fp32_param_grads:
    d_params = jax.tree.map(lambda g, p: g.astype(p.dtype), d_params, trunk_params)

  grads_out = (d_params, d_tok_chunks, d_tnk_chunks, d_tnv_chunks)
  if return_kv_grad_sq_sums:
    return grads_out, kv_gsqs
  if return_kv_grad_norms:
    return grads_out, jnp.sqrt(kv_gsqs + 1e-30)
  return grads_out


@partial(jax.custom_vjp, nondiff_argnames=("cfg",))
def _run_trunk_custom_vjp(
    trunk_params: Any,
    tok_emb_chunks: jax.Array,
    tn_k_chunks: jax.Array,
    tn_v_chunks: jax.Array,
    cfg: YAMConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  outputs, _ = _trunk_scan_fwd_impl(trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, cfg)
  return outputs


def _run_trunk_custom_vjp_fwd(trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, cfg):
  return _trunk_scan_fwd_impl(trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, cfg)


def _run_trunk_custom_vjp_bwd(cfg, residuals, cotangents):
  return _trunk_scan_bwd_impl(
      cfg, residuals, cotangents, return_kv_grad_norms=False, keep_fp32_param_grads=False
  )


_run_trunk_custom_vjp.defvjp(_run_trunk_custom_vjp_fwd, _run_trunk_custom_vjp_bwd)


@partial(jax.custom_vjp, nondiff_argnames=("chunk_size",))
def _chunked_lce_core(
    h_final: jax.Array,
    lm_weight: jax.Array,
    targets: jax.Array,
    token_mask: jax.Array,
    chunk_size: int = 128,
) -> jax.Array:
  """Core custom-VJP chunked linear + cross-entropy with FP32 `token_mask [B, T]`."""
  bsz, seq_len, d_model = h_final.shape
  w = chunk_size if (chunk_size > 0 and seq_len % chunk_size == 0) else seq_len
  m_chunks = seq_len // w

  h_chunks = h_final.reshape(bsz, m_chunks, w, d_model).swapaxes(0, 1)  # [M, B, W, d]
  t_chunks = targets.reshape(bsz, m_chunks, w).swapaxes(0, 1)  # [M, B, W]
  m_chunks_arr = token_mask.astype(jnp.float32).reshape(bsz, m_chunks, w).swapaxes(0, 1)
  lm_w_compute = lm_weight.astype(h_final.dtype)

  def fwd_body(loss_acc, xs):
    h_c, t_c, m_c = xs
    logits_c = jnp.einsum(
        "bwd,vd->bwv", h_c, lm_w_compute, preferred_element_type=jnp.float32
    )
    lse = jax.scipy.special.logsumexp(logits_c, axis=-1)
    tgt_logit = jnp.take_along_axis(logits_c, t_c[..., None], axis=-1)[..., 0]
    return loss_acc + jnp.sum((lse - tgt_logit) * m_c), None

  loss_sum, _ = jax.lax.scan(
      fwd_body, jnp.array(0.0, dtype=jnp.float32), (h_chunks, t_chunks, m_chunks_arr)
  )
  denom = jnp.maximum(jnp.sum(m_chunks_arr), 1.0)
  return loss_sum / denom


def _chunked_lce_fwd(h_final, lm_weight, targets, token_mask, chunk_size):
  loss = _chunked_lce_core(h_final, lm_weight, targets, token_mask, chunk_size)
  return loss, (h_final, lm_weight, targets, token_mask)


def _chunked_lce_bwd(chunk_size, residuals, g_loss):
  h_final, lm_weight, targets, token_mask = residuals
  bsz, seq_len, d_model = h_final.shape
  w = chunk_size if (chunk_size > 0 and seq_len % chunk_size == 0) else seq_len
  m_chunks = seq_len // w

  h_chunks = h_final.reshape(bsz, m_chunks, w, d_model).swapaxes(0, 1)
  t_chunks = targets.reshape(bsz, m_chunks, w).swapaxes(0, 1)
  m_chunks_arr = token_mask.astype(jnp.float32).reshape(bsz, m_chunks, w).swapaxes(0, 1)
  lm_w_compute = lm_weight.astype(h_final.dtype)
  denom = jnp.maximum(jnp.sum(m_chunks_arr), 1.0)
  scale = g_loss.astype(jnp.float32) / denom

  b_idx = jnp.arange(bsz)[:, None]
  w_idx = jnp.arange(w)[None, :]

  def bwd_body(d_lm_acc, xs):
    h_c, t_c, m_c = xs
    logits_c = jnp.einsum(
        "bwd,vd->bwv", h_c, lm_w_compute, preferred_element_type=jnp.float32
    )
    probs_c = jax.nn.softmax(logits_c, axis=-1)
    # Subtract 1 at target positions in-place without allocating a full one-hot buffer.
    d_unscaled = probs_c.at[b_idx, w_idx, t_c].add(-1.0) * m_c[..., None]
    d_mat = d_unscaled.astype(h_c.dtype)

    d_h_c = (
        jnp.einsum("bwv,vd->bwd", d_mat, lm_w_compute, preferred_element_type=jnp.float32) * scale
    ).astype(h_c.dtype)
    d_lm_c = (
        jnp.einsum("bwv,bwd->vd", d_mat, h_c, preferred_element_type=jnp.float32) * scale
    )
    return d_lm_acc + d_lm_c, d_h_c

  d_lm0 = jnp.zeros(lm_weight.shape, dtype=jnp.float32)
  d_lm_f32, d_h_chunks = jax.lax.scan(bwd_body, d_lm0, (h_chunks, t_chunks, m_chunks_arr))
  d_h = d_h_chunks.swapaxes(0, 1).reshape(bsz, seq_len, d_model)
  return d_h, d_lm_f32.astype(lm_weight.dtype), None, jnp.zeros_like(token_mask)


_chunked_lce_core.defvjp(_chunked_lce_fwd, _chunked_lce_bwd)


def chunked_linear_cross_entropy(
    h_final: jax.Array,
    lm_weight: jax.Array,
    targets: jax.Array,
    chunk_size: int = 128,
    token_mask: jax.Array | None = None,
) -> jax.Array:
  """Memory-efficient exact fused linear + cross-entropy loss over token chunks.

  Never materializes the full FP32 `[B, T, V]` logits tensor (which would consume
  3.3 GB for logits + 3.3–6.6 GB for log_softmax/grad at B=8, T=2048, V=50304).
  Instead scans over chunks of `chunk_size` tokens (~206 MB transient) and accumulates
  `d_lm_weight` in FP32.

  Args:
    h_final: Final normalized hidden states `[B, T, d_model]`.
    lm_weight: Output projection weight `[V, d_model]` (e.g. tied `embed_table`).
    targets: Integer target token IDs `[B, T]`.
    chunk_size: Token chunk size `W` (falls back to `T` if `T % W != 0`).
    token_mask: Optional `[B, T]` float32 mask (`1.0` = active, `0.0` = ignored,
      e.g. to mask the trailing `t = T-1` slot in MTP-1).

  Returns:
    Scalar FP32 mean cross-entropy loss over unmasked tokens.
  """
  if token_mask is None:
    mask_arr = jnp.ones(targets.shape, dtype=jnp.float32)
  else:
    mask_arr = jnp.broadcast_to(token_mask.astype(jnp.float32), targets.shape)
  return _chunked_lce_core(h_final, lm_weight, targets, mask_arr, chunk_size)


class CodaAndHead(nn.Module):
  """Parallel coda block (block N-1, outside recurrent cycle) + Final AttnRes + LM head."""

  cfg: YAMConfig

  def setup(self) -> None:
    if self.cfg.n_coda_layers > 0:
      if self.cfg.use_mamba3_first_layer:
        vmap_mamba_cls = nn.vmap(
            YAMMamba3Layer,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=0,
            out_axes=0,
            methods=["init_layer_params"],
        )
        self.mamba_layers_vmap = vmap_mamba_cls(self.cfg, name="mamba_layers")
      vmap_layer_cls = nn.vmap(
          YAMLayer,
          variable_axes={"params": 0},
          split_rngs={"params": True},
          in_axes=0,
          out_axes=0,
          methods=["init_layer_params"],
      )
      self.layers_vmap = vmap_layer_cls(self.cfg, name="layers")
      if len(_coda_tn_indices(self.cfg)) > 0:
        vmap_tn_cls = nn.vmap(
            TNGramGate,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=0,
            out_axes=0,
        )
        self.tn_gates_vmap = vmap_tn_cls(self.cfg, name="tn_gates")
    self.final_attn_res_q = self.param(
        "final_attn_res_q", nn.initializers.zeros, (self.cfg.d_model,), jnp.float32
    )
    self.final_norm = RMSNorm(eps=self.cfg.rms_norm_eps)
    if not self.cfg.tie_embeddings:
      self.lm_head = nn.Dense(
          self.cfg.vocab_size,
          use_bias=False,
          dtype=self.cfg.dtype,
          param_dtype=jnp.float32,
          name="lm_head",
      )

  def _run_coda_hidden(
      self,
      block_states_full: jax.Array,
      k_glob_coda: jax.Array,
      v_glob_coda: jax.Array,
      tn_k_coda: jax.Array,
      tn_v_coda: jax.Array,
      capture_last_kv: bool = False,
  ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    n_coda = self.cfg.n_coda_layers
    if n_coda == 0:
      h_final = block_attn_res(block_states_full, self.final_attn_res_q, eps=self.cfg.rms_norm_eps)
      return self.final_norm(h_final), None, None

    n_coda_attn = self.cfg.n_coda_attn_layers
    n_coda_mamba = self.cfg.n_coda_mamba_layers
    coda_tn_idx = _coda_tn_indices(self.cfg)
    n_tn_coda = len(coda_tn_idx)
    dtype = self.cfg.dtype

    if self.is_initializing():
      if self.cfg.use_mamba3_first_layer:
        _ = self.mamba_layers_vmap.init_layer_params(
            jnp.zeros((n_coda_mamba, 1, 1, self.cfg.d_model), dtype=dtype)
        )
      _ = self.layers_vmap.init_layer_params(
          jnp.zeros((n_coda_attn, 1, 1, self.cfg.d_model), dtype=dtype)
      )
      if n_tn_coda > 0:
        z_tn = jnp.zeros((n_tn_coda, 1, 1, self.cfg.d_model), dtype=dtype)
        _ = self.tn_gates_vmap(z_tn, z_tn, z_tn)

    layer_params = self.variables["params"]["layers"]
    tn_gates_params = self.variables["params"]["tn_gates"] if n_tn_coda > 0 else None

    lpb = self.cfg.layers_per_block
    n_coda_blocks = self.cfg.n_coda_blocks
    _, bsz, seq_len, d_model = block_states_full.shape
    pad_blocks = jnp.zeros((n_coda_blocks, bsz, seq_len, d_model), dtype=block_states_full.dtype)
    coda_blocks_buf = jnp.concatenate([block_states_full, pad_blocks], axis=0)

    positions = jnp.arange(seq_len, dtype=jnp.int32)
    layer_eval = YAMLayer(self.cfg, parent=None)
    tn_k_arg = tn_k_coda if n_tn_coda > 0 else None
    tn_v_arg = tn_v_coda if n_tn_coda > 0 else None

    def _coda_attn_step(blocks_buf, xs):
      l_glob, lp, kg_l, vg_l, has_tn_l, tn_slot_l = xs
      blocks_buf = layer_eval.apply(
          {"params": lp},
          blocks_buf,
          l_glob,
          positions,
          kg_l,
          vg_l,
          has_tn_l,
          tn_slot_l,
          tn_gates_params,
          tn_k_arg,
          tn_v_arg,
          method=YAMLayer.forward_full_seq_buf,
      )
      return blocks_buf, None

    def _coda_attn_step_with_kv(carry, xs):
      blocks_buf, _, _ = carry
      l_glob, lp, kg_l, vg_l, has_tn_l, tn_slot_l = xs
      blocks_buf, k_loc, v_loc = layer_eval.apply(
          {"params": lp},
          blocks_buf,
          l_glob,
          positions,
          kg_l,
          vg_l,
          has_tn_l,
          tn_slot_l,
          tn_gates_params,
          tn_k_arg,
          tn_v_arg,
          method=YAMLayer.forward_full_seq_with_kv_buf,
      )
      return (blocks_buf, k_loc, v_loc), None

    if self.cfg.remat_coda_layers:
      _coda_attn_step = jax.checkpoint(_coda_attn_step, prevent_cse=False)
      _coda_attn_step_with_kv = jax.checkpoint(_coda_attn_step_with_kv, prevent_cse=False)

    k_loc_last: jax.Array | None = None
    v_loc_last: jax.Array | None = None

    if self.cfg.use_mamba3_first_layer:
      attn_lpb = self.cfg.attn_layers_per_block
      mamba_params = self.variables["params"]["mamba_layers"]
      mamba_eval = YAMMamba3Layer(self.cfg, parent=None)

      l_all = (self.cfg.n_write_layers + jnp.arange(n_coda, dtype=jnp.int32)).reshape(
          n_coda_blocks, lpb
      )
      l_mamba_xs = l_all[:, 0]
      l_attn_xs = l_all[:, 1:]

      if n_tn_coda > 0:
        has_tn_all, tn_slot_all = _make_tn_schedule(self.cfg.n_write_layers, n_coda, coda_tn_idx)
        has_tn_all = has_tn_all.reshape(n_coda_blocks, lpb)
        tn_slot_all = tn_slot_all.reshape(n_coda_blocks, lpb)
        has_tn_mamba, tn_slot_mamba = has_tn_all[:, 0], tn_slot_all[:, 0]
        has_tn_attn, tn_slot_attn = has_tn_all[:, 1:], tn_slot_all[:, 1:]
      else:
        has_tn_mamba = tn_slot_mamba = has_tn_attn = tn_slot_attn = None

      layer_params_blk = jax.tree.map(
          lambda arr: arr.reshape((n_coda_blocks, attn_lpb) + arr.shape[1:]), layer_params
      )
      kg_blk = _reshape_attn_by_block(k_glob_coda, n_coda_blocks, attn_lpb)
      vg_blk = _reshape_attn_by_block(v_glob_coda, n_coda_blocks, attn_lpb)

      def _coda_mamba_step(blocks_buf, m_xs):
        l_m, mp, ht_m, ts_m = m_xs
        return mamba_eval.apply(
            {"params": mp},
            blocks_buf,
            l_m,
            ht_m,
            ts_m,
            tn_gates_params,
            tn_k_arg,
            tn_v_arg,
            method=YAMMamba3Layer.forward_full_seq_buf,
        )

      if self.cfg.remat_coda_layers and seq_len <= self.cfg.chunk_size:
        _coda_mamba_step = jax.checkpoint(_coda_mamba_step, prevent_cse=False)

      block_xs = (
          l_mamba_xs,
          mamba_params,
          has_tn_mamba,
          tn_slot_mamba,
          l_attn_xs,
          layer_params_blk,
          kg_blk,
          vg_blk,
          has_tn_attn,
          tn_slot_attn,
      )
      if not capture_last_kv:
        def _coda_block_step(blocks_buf, b_xs):
          l_m, mp, ht_m, ts_m, l_a, lp_a, kg_a, vg_a, ht_a, ts_a = b_xs
          blocks_buf = _coda_mamba_step(blocks_buf, (l_m, mp, ht_m, ts_m))
          blocks_buf, _ = jax.lax.scan(
              _coda_attn_step, blocks_buf, (l_a, lp_a, kg_a, vg_a, ht_a, ts_a)
          )
          return blocks_buf, None

        coda_blocks_buf, _ = jax.lax.scan(_coda_block_step, coda_blocks_buf, block_xs)
      else:
        def _coda_block_step_with_kv(carry, b_xs):
          blocks_buf, k_loc_prev, v_loc_prev = carry
          l_m, mp, ht_m, ts_m, l_a, lp_a, kg_a, vg_a, ht_a, ts_a = b_xs
          blocks_buf = _coda_mamba_step(blocks_buf, (l_m, mp, ht_m, ts_m))
          (blocks_buf, k_loc_c, v_loc_c), _ = jax.lax.scan(
              _coda_attn_step_with_kv,
              (blocks_buf, k_loc_prev, v_loc_prev),
              (l_a, lp_a, kg_a, vg_a, ht_a, ts_a),
          )
          return (blocks_buf, k_loc_c, v_loc_c), None

        kv_zero = jnp.zeros(
            (bsz, self.cfg.n_kv_heads, seq_len, self.cfg.head_dim), dtype=block_states_full.dtype
        )
        (coda_blocks_buf, k_loc_last, v_loc_last), _ = jax.lax.scan(
            _coda_block_step_with_kv, (coda_blocks_buf, kv_zero, kv_zero), block_xs
        )
    else:
      l_globals = self.cfg.n_write_layers + jnp.arange(n_coda, dtype=jnp.int32)
      kg_xs = jnp.swapaxes(k_glob_coda, 0, 1)
      vg_xs = jnp.swapaxes(v_glob_coda, 0, 1)
      has_tn_xs, tn_slot_xs = (
          _make_tn_schedule(self.cfg.n_write_layers, n_coda, coda_tn_idx)
          if n_tn_coda > 0
          else (None, None)
      )
      scan_xs = (l_globals, layer_params, kg_xs, vg_xs, has_tn_xs, tn_slot_xs)
      if not capture_last_kv:
        coda_blocks_buf, _ = jax.lax.scan(_coda_attn_step, coda_blocks_buf, scan_xs)
      else:
        kv_zero = jnp.zeros(
            (bsz, self.cfg.n_kv_heads, seq_len, self.cfg.head_dim), dtype=block_states_full.dtype
        )
        (coda_blocks_buf, k_loc_last, v_loc_last), _ = jax.lax.scan(
            _coda_attn_step_with_kv, (coda_blocks_buf, kv_zero, kv_zero), scan_xs
        )

    h_final = block_attn_res(coda_blocks_buf, self.final_attn_res_q, eps=self.cfg.rms_norm_eps)
    return self.final_norm(h_final), k_loc_last, v_loc_last

  def forward_hidden(
      self,
      block_states_full: jax.Array,
      k_glob_coda: jax.Array,
      v_glob_coda: jax.Array,
      tn_k_coda: jax.Array,
      tn_v_coda: jax.Array,
  ) -> jax.Array:
    """Run parallel coda block + final AttnRes + final RMSNorm -> `h_final [B, T, d_model]`."""
    h_final, _, _ = self._run_coda_hidden(
        block_states_full,
        k_glob_coda,
        v_glob_coda,
        tn_k_coda,
        tn_v_coda,
        capture_last_kv=False,
    )
    return h_final

  def forward_hidden_with_last_kv(
      self,
      block_states_full: jax.Array,
      k_glob_coda: jax.Array,
      v_glob_coda: jax.Array,
      tn_k_coda: jax.Array,
      tn_v_coda: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run parallel coda block + final AttnRes -> `(h_final, k_loc_last, v_loc_last)` for KVShare."""
    h_final, k_loc_last, v_loc_last = self._run_coda_hidden(
        block_states_full,
        k_glob_coda,
        v_glob_coda,
        tn_k_coda,
        tn_v_coda,
        capture_last_kv=True,
    )
    assert k_loc_last is not None and v_loc_last is not None
    return h_final, k_loc_last, v_loc_last

  def __call__(
      self,
      block_states_full: jax.Array,
      k_glob_coda: jax.Array,
      v_glob_coda: jax.Array,
      tn_k_coda: jax.Array,
      tn_v_coda: jax.Array,
      embed_table: jax.Array,
  ) -> jax.Array:
    """Run parallel coda block + final AttnRes + LM head over `[B, T]` -> FP32 `logits`."""
    h_final = self.forward_hidden(
        block_states_full, k_glob_coda, v_glob_coda, tn_k_coda, tn_v_coda
    )
    if self.cfg.tie_embeddings:
      logits = jnp.einsum(
          "btd,vd->btv",
          h_final,
          embed_table.astype(h_final.dtype),
          preferred_element_type=jnp.float32,
      )
    else:
      logits = self.lm_head(h_final).astype(jnp.float32)
    return logits


class MTPHead(nn.Module):
  """Single parallel MTP-1 head attached after Block N-1 (outside the recurrent scan).

  Follows DeepSeek-V3's causal MTP fusion + GLM-5.2-style KVShare (`mtp_kv_share=True`):
    1. RMSNorm(`h_final[t]`) concatenated with RMSNorm(`embed(x_{t+1})`) -> linear `2d -> d`.
    2. When `mtp_kv_share=True` (default): `KVShareQueryAttention` projects ONLY queries
       (at `positions = t + 1` matching `x_{t+1}`'s frame) + per-head sigmoid gate + `W_O`,
       reusing Layer `L-1`'s already-computed local SWA-W KV `[t-W+1, t]` and unified
       global TPA KV `[0, t-W]` via exact joint softmax (full `[0, t]` context, supports
       both `online_einsum` and TPU Pallas `splash`, zero extra KV cache at decode).
       When `mtp_kv_share=False`: falls back to an independent causal SWA-W GQA block.
    3. SwiGLU FFN + `out_norm`, feeding the shared output LM head (`chunked_linear_cross_entropy`)
       predicting `x_{t+2}` for `t = 0 .. T - 2` (strictly causal, detachable at inference).
  """

  cfg: YAMConfig

  def setup(self) -> None:
    dtype = self.cfg.dtype
    eps = self.cfg.rms_norm_eps
    self.h_norm = RMSNorm(eps=eps, name="h_norm")
    self.emb_norm = RMSNorm(eps=eps, name="emb_norm")
    self.proj_fuse = nn.Dense(
        self.cfg.d_model, use_bias=False, dtype=dtype, param_dtype=jnp.float32, name="proj_fuse"
    )
    self.attn_norm = RMSNorm(eps=eps, name="attn_norm")
    if self.cfg.mtp_kv_share:
      self.attn = KVShareQueryAttention(self.cfg, name="attn")
    else:
      self.attn = YAMAttention(self.cfg, name="attn")
    self.mlp_norm = RMSNorm(eps=eps, name="mlp_norm")
    self.mlp = SwiGLUFFN(self.cfg, name="mlp")
    self.out_norm = RMSNorm(eps=eps, name="out_norm")

  def __call__(
      self,
      h_final: jax.Array,
      next_tok_emb: jax.Array,
      k_loc_last: jax.Array | None = None,
      v_loc_last: jax.Array | None = None,
      k_glob_last: jax.Array | None = None,
      v_glob_last: jax.Array | None = None,
  ) -> jax.Array:
    """Map `(h_final [B, T, d], next_tok_emb [B, T, d], optional shared KV)` -> `h_mtp [B, T, d]`."""
    seq_len = h_final.shape[1]
    fused = jnp.concatenate([self.h_norm(h_final), self.emb_norm(next_tok_emb)], axis=-1)
    x = self.proj_fuse(fused)
    if self.cfg.mtp_kv_share:
      assert (
          k_loc_last is not None
          and v_loc_last is not None
          and k_glob_last is not None
          and v_glob_last is not None
      ), "KVShare MTPHead requires (k_loc_last, v_loc_last, k_glob_last, v_glob_last)"
      # Query at index t represents position t+1 (fusing h_final[t] and embed(x_{t+1})),
      # attending over Layer L-1 keys at s <= t with exact 1-step relative RoPE geometry.
      q_positions = jnp.arange(seq_len, dtype=jnp.int32) + 1
      attn_out = self.attn.forward_full_seq(
          self.attn_norm(x),
          q_positions=q_positions,
          k_loc=k_loc_last,
          v_loc=v_loc_last,
          k_glob=k_glob_last,
          v_glob=v_glob_last,
      )
    else:
      positions = jnp.arange(seq_len, dtype=jnp.int32)
      attn_out = self.attn.forward_full_seq_swa_only(self.attn_norm(x), positions)
    x = x + attn_out
    x = x + self.mlp(self.mlp_norm(x))
    return self.out_norm(x)

  def forward_decode_step(
      self,
      h_final_t: jax.Array,
      next_tok_emb_t: jax.Array,
      cur_pos: jax.Array,
      cache: DecodeCache,
  ) -> jax.Array:
    """Single-token KVShare MTP-1 draft step reusing Layer L-1's existing `DecodeCache`.

    Args:
      h_final_t: Final normalized backbone state `[B, 1, d_model]` at token position `cur_pos`.
      next_tok_emb_t: Embedding `[B, 1, d_model]` of sampled token `x_{cur_pos + 1}`.
      cur_pos: Scalar int32 position `t` whose KV was just written into `cache`
        (i.e. `next_cache.cur_pos - 1`).
      cache: Backbone `DecodeCache` containing Layer `L-1`'s SWA ring and TPA factors.
    """
    assert self.cfg.mtp_kv_share, "forward_decode_step requires mtp_kv_share=True"
    fused = jnp.concatenate([self.h_norm(h_final_t), self.emb_norm(next_tok_emb_t)], axis=-1)
    x = self.proj_fuse(fused)
    last_l = self.cfg.n_attn_layers - 1
    attn_out = self.attn.forward_decode_step(
        self.attn_norm(x),
        q_pos=cur_pos + 1,
        cur_pos=cur_pos,
        k_loc_ring=cache.k_loc_ring[:, last_l],
        v_loc_ring=cache.v_loc_ring[:, last_l],
        loc_ring_pos=cache.loc_ring_pos,
        a_k_cache_l=cache.a_k_cache[:, :, :, last_l, :],
        b_k_cache=cache.b_k_cache,
        a_v_cache_l=cache.a_v_cache[:, :, :, last_l, :],
        b_v_cache=cache.b_v_cache,
    )
    x = x + attn_out
    x = x + self.mlp(self.mlp_norm(x))
    return self.out_norm(x)


class YAMModel(nn.Module):
  """Top-level Yet Another Model (YAM) Flax Linen module."""

  cfg: YAMConfig

  def setup(self) -> None:
    self.embed = nn.Embed(
        num_embeddings=self.cfg.vocab_size,
        features=self.cfg.d_model,
        dtype=self.cfg.dtype,
        param_dtype=jnp.float32,
        embedding_init=nn.initializers.normal(stddev=0.02),
        name="embed",
    )
    if self.cfg.use_tn_gram and len(self.cfg.tn_gram_layers) > 0:
      self.tn_gram = TNGramMemory(self.cfg, name="tn_gram")
    self.trunk = RecurrentTrunkStep(self.cfg, name="trunk")
    self.coda = CodaAndHead(self.cfg, name="coda")
    if self.cfg.use_mtp:
      mtp_cls = nn.remat(MTPHead) if self.cfg.remat_coda_layers else MTPHead
      self.mtp = mtp_cls(self.cfg, name="mtp")

  def _precompute_inputs(
      self, input_ids: jax.Array
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute token embeddings and pre-scan TN-gram K/V split by trunk vs coda."""
    bsz, seq_len = input_ids.shape
    if self.is_initializing():
      tok_emb = self.embed(input_ids)  # Creates embed/embedding param
    else:
      # Gather from FP32 table before casting to BF16 so backward scatter-add stays FP32!
      tok_emb = self.variables["params"]["embed"]["embedding"][input_ids].astype(self.cfg.dtype)
    dtype = self.cfg.dtype

    n_tn_trunk = len(_trunk_tn_indices(self.cfg))
    n_tn_coda = len(_coda_tn_indices(self.cfg))

    if self.cfg.use_tn_gram and len(self.cfg.tn_gram_layers) > 0:
      k_all, v_all, _ = self.tn_gram(input_ids)  # [n_inject, B, T, d_model]
      trunk_slots = [i for i, l in enumerate(self.cfg.tn_gram_layers) if l < self.cfg.n_write_layers]
      coda_slots = [i for i, l in enumerate(self.cfg.tn_gram_layers) if l >= self.cfg.n_write_layers]
      tn_k_trunk = (
          jnp.stack([k_all[i] for i in trunk_slots], axis=0)
          if trunk_slots
          else jnp.zeros((0, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      )
      tn_v_trunk = (
          jnp.stack([v_all[i] for i in trunk_slots], axis=0)
          if trunk_slots
          else jnp.zeros((0, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      )
      tn_k_coda = (
          jnp.stack([k_all[i] for i in coda_slots], axis=0)
          if coda_slots
          else jnp.zeros((0, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      )
      tn_v_coda = (
          jnp.stack([v_all[i] for i in coda_slots], axis=0)
          if coda_slots
          else jnp.zeros((0, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      )
    else:
      tn_k_trunk = jnp.zeros((n_tn_trunk, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      tn_v_trunk = jnp.zeros((n_tn_trunk, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      tn_k_coda = jnp.zeros((n_tn_coda, bsz, seq_len, self.cfg.d_model), dtype=dtype)
      tn_v_coda = jnp.zeros((n_tn_coda, bsz, seq_len, self.cfg.d_model), dtype=dtype)

    return tok_emb, tn_k_trunk, tn_v_trunk, tn_k_coda, tn_v_coda

  def __call__(self, input_ids: jax.Array) -> jax.Array:
    """Forward pass mapping `input_ids [B, T]` -> FP32 `logits [B, T, V]`."""
    bsz, seq_len = input_ids.shape
    w = self.cfg.chunk_size
    if seq_len % w != 0:
      raise ValueError(f"seq_len ({seq_len}) must be divisible by chunk_size ({w})")
    m_chunks = seq_len // w

    tok_emb, tn_k_trunk, tn_v_trunk, tn_k_coda, tn_v_coda = self._precompute_inputs(input_ids)

    # Reshape trunk inputs into chunks [M, B, W, d] and [M, n_tn_trunk, B, W, d]
    tok_emb_chunks = tok_emb.reshape(bsz, m_chunks, w, self.cfg.d_model).swapaxes(0, 1)
    n_tn_trunk = tn_k_trunk.shape[0]
    tn_k_chunks = tn_k_trunk.reshape(n_tn_trunk, bsz, m_chunks, w, self.cfg.d_model).transpose(
        2, 0, 1, 3, 4
    )
    tn_v_chunks = tn_v_trunk.reshape(n_tn_trunk, bsz, m_chunks, w, self.cfg.d_model).transpose(
        2, 0, 1, 3, 4
    )

    if self.is_initializing():
      # Initialize trunk parameters in a single lightweight chunk pass (0 scan overhead!).
      k_buf0 = jnp.zeros(
          (bsz, self.cfg.n_attn_layers, self.cfg.n_kv_heads, seq_len, self.cfg.head_dim),
          dtype=self.cfg.dtype,
      )
      v_buf0 = jnp.zeros_like(k_buf0)
      bnd0 = make_zero_trunk_boundary(bsz, self.cfg)
      bs_0, _, _, _ = self.trunk(
          tok_emb_chunks[0],
          tn_k_chunks[0],
          tn_v_chunks[0],
          bnd0,
          k_buf0,
          v_buf0,
          jnp.array(0, dtype=jnp.int32),
      )
      block_states_full = jnp.repeat(bs_0, m_chunks, axis=2)  # [N_src, B, T, d]
      k_buf, v_buf = k_buf0, v_buf0
    else:
      trunk_params = self.variables["params"]["trunk"]
      if self.cfg.use_custom_vjp_scan:
        all_bs, k_buf, v_buf = _run_trunk_custom_vjp(
            trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, self.cfg
        )
      else:
        all_bs, k_buf, v_buf = _run_trunk_reference(
            trunk_params, tok_emb_chunks, tn_k_chunks, tn_v_chunks, self.cfg
        )
      # [M, N_src, B, W, d] -> [N_src, B, T, d]
      block_states_full = all_bs.transpose(1, 2, 0, 3, 4).reshape(
          self.cfg.n_kv_sources, bsz, seq_len, self.cfg.d_model
      )

    k_glob_coda = k_buf[:, self.cfg.n_write_attn_layers :]
    v_glob_coda = v_buf[:, self.cfg.n_write_attn_layers :]
    embed_table = self.variables["params"]["embed"]["embedding"]

    logits = self.coda(
        block_states_full,
        k_glob_coda,
        v_glob_coda,
        tn_k_coda,
        tn_v_coda,
        embed_table,
    )
    if self.is_initializing() and self.cfg.use_mtp:
      # Initialize MTPHead parameters cleanly without affecting embed/trunk/coda PRNG keys.
      if self.cfg.mtp_kv_share:
        dummy_kv = jnp.zeros(
            (bsz, self.cfg.n_kv_heads, seq_len, self.cfg.head_dim), dtype=self.cfg.dtype
        )
        _ = self.mtp(tok_emb, tok_emb, dummy_kv, dummy_kv, dummy_kv, dummy_kv)
      else:
        _ = self.mtp(tok_emb, tok_emb)
    return logits


def _split_tn_and_chunk_inputs(
    p_embed: Any,
    p_tn: Any,
    input_ids: jax.Array,
    cfg: YAMConfig,
    tn_rank_axis_name: str | None = None,
):
  """Run FP32-scatter-safe embedding lookup and (optionally rank-sharded) TN-gram precompute."""
  bsz, seq_len = input_ids.shape
  w = cfg.chunk_size
  m_chunks = seq_len // w
  dtype = cfg.dtype

  # Gather from FP32 embedding table first, then cast activation to compute dtype ->
  # guarantees FP32 scatter-add in backward!
  embed_table = p_embed["embedding"]
  tok_emb = embed_table[input_ids].astype(dtype)

  if cfg.use_tn_gram and len(cfg.tn_gram_layers) > 0:
    tn_mod = TNGramMemory(cfg, parent=None)

    def _run_tn(ptn):
      k_a, v_a, _ = tn_mod.apply({"params": ptn}, input_ids, rank_axis_name=tn_rank_axis_name)
      return k_a, v_a

    # Checkpoint rank-sharded TN-gram so transient [B_global, T, R_local] buffers are
    # freed before the trunk scan and recomputed cleanly during pre_vjp.
    if tn_rank_axis_name is not None:
      k_all, v_all = jax.checkpoint(_run_tn)(p_tn)
    else:
      k_all, v_all = _run_tn(p_tn)

    trunk_slots = [i for i, l in enumerate(cfg.tn_gram_layers) if l < cfg.n_write_layers]
    coda_slots = [i for i, l in enumerate(cfg.tn_gram_layers) if l >= cfg.n_write_layers]
    tn_k_trunk = (
        jnp.stack([k_all[i] for i in trunk_slots], axis=0)
        if trunk_slots
        else jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    )
    tn_v_trunk = (
        jnp.stack([v_all[i] for i in trunk_slots], axis=0)
        if trunk_slots
        else jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    )
    tn_k_coda = (
        jnp.stack([k_all[i] for i in coda_slots], axis=0)
        if coda_slots
        else jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    )
    tn_v_coda = (
        jnp.stack([v_all[i] for i in coda_slots], axis=0)
        if coda_slots
        else jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    )
  else:
    tn_k_trunk = jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    tn_v_trunk = jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    tn_k_coda = jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)
    tn_v_coda = jnp.zeros((0, bsz, seq_len, cfg.d_model), dtype=dtype)

  tok_emb_chunks = tok_emb.reshape(bsz, m_chunks, w, cfg.d_model).swapaxes(0, 1)
  n_tn_trunk = tn_k_trunk.shape[0]
  tn_k_chunks = tn_k_trunk.reshape(n_tn_trunk, bsz, m_chunks, w, cfg.d_model).transpose(
      2, 0, 1, 3, 4
  )
  tn_v_chunks = tn_v_trunk.reshape(n_tn_trunk, bsz, m_chunks, w, cfg.d_model).transpose(
      2, 0, 1, 3, 4
  )
  return tok_emb_chunks, tn_k_chunks, tn_v_chunks, tn_k_coda, tn_v_coda, embed_table


def eval_loss_chunked(
    params: Any,
    input_ids: jax.Array,
    targets: jax.Array,
    cfg: YAMConfig,
    tn_rank_axis_name: str | None = None,
) -> jax.Array:
  """Memory-safe forward-only NTP cross-entropy loss using chunked LM head (no `[B, T, V]` OOM)."""
  bsz, seq_len = input_ids.shape
  coda_mod = CodaAndHead(cfg, parent=None)

  tok_emb_chunks, tn_k_chunks, tn_v_chunks, tn_k_coda, tn_v_coda, embed_table = (
      _split_tn_and_chunk_inputs(
          params["embed"], params.get("tn_gram", {}), input_ids, cfg, tn_rank_axis_name
      )
  )
  (all_bs, k_buf, v_buf), _ = _trunk_scan_fwd_impl(
      params["trunk"], tok_emb_chunks, tn_k_chunks, tn_v_chunks, cfg
  )
  block_states_full = all_bs.transpose(1, 2, 0, 3, 4).reshape(
      cfg.n_kv_sources, bsz, seq_len, cfg.d_model
  )
  h_final = coda_mod.apply(
      {"params": params["coda"]},
      block_states_full,
      k_buf[:, cfg.n_write_attn_layers :],
      v_buf[:, cfg.n_write_attn_layers :],
      tn_k_coda,
      tn_v_coda,
      method=CodaAndHead.forward_hidden,
  )
  lm_weight = embed_table if cfg.tie_embeddings else params["coda"]["lm_head"]["kernel"].T
  return chunked_linear_cross_entropy(h_final, lm_weight, targets, chunk_size=cfg.chunk_size)


def value_and_grad_with_kv_diag(
    params: Any,
    input_ids: jax.Array,
    targets: jax.Array,
    cfg: YAMConfig,
    tn_rank_axis_name: str | None = None,
    tn_rank_axis_size: int = 1,
    return_kv_grad_sq_sums: bool = False,
    return_aux_losses: bool = False,
):
  """Single-pass loss + exact FP32-accumulated gradients + per-chunk KV grad diagnostics `[M]`.

  Uses:
    - Chunked linear cross-entropy (`chunked_linear_cross_entropy`) so `[B, T, V]` logits
      are never materialized in HBM (~0.4 GiB peak vs ~9.9 GiB naive).
    - Optional parallel MTP-1 head (`cfg.use_mtp=True`) attached after Block N-1, supporting
      GLM-5.2-style `KVShare` (`cfg.mtp_kv_share=True`, reusing Layer `L-1` local+global KV)
      and `Soft-MTP` (`cfg.use_soft_mtp=True`, arXiv:2610.38331v2 straight-through KL gradient
      recovery) while keeping NTP & MTP losses separately logged.
    - FP32 gradient accumulation across all `M` chunks in `_trunk_scan_bwd_impl`.
    - FP32 scatter-add for both `embed` and (when rank-sharded) `tn_gram.factors`.
  """
  bsz, seq_len = input_ids.shape
  coda_mod = CodaAndHead(cfg, parent=None)
  mtp_cls = nn.remat(MTPHead) if cfg.remat_coda_layers else MTPHead
  mtp_mod = mtp_cls(cfg, parent=None) if cfg.use_mtp else None

  def pre_stage(p_embed, p_tn):
    return _split_tn_and_chunk_inputs(p_embed, p_tn, input_ids, cfg, tn_rank_axis_name)

  p_embed = params["embed"]
  p_tn = params.get("tn_gram", {})
  p_trunk = params["trunk"]
  p_coda = params["coda"]
  p_mtp = params.get("mtp", {})

  (tok_emb_chunks, tn_k_chunks, tn_v_chunks, tn_k_coda, tn_v_coda, embed_table), pre_vjp = jax.vjp(
      pre_stage, p_embed, p_tn
  )

  (all_bs, k_buf, v_buf), trunk_res = _trunk_scan_fwd_impl(
      p_trunk, tok_emb_chunks, tn_k_chunks, tn_v_chunks, cfg
  )

  def post_stage(p_c, p_m, all_bs_in, k_in, v_in, tnk_coda_in, tnv_coda_in, emb_tbl):
    block_states_full = all_bs_in.transpose(1, 2, 0, 3, 4).reshape(
        cfg.n_kv_sources, bsz, seq_len, cfg.d_model
    )
    k_glob_coda = k_in[:, cfg.n_write_attn_layers :]
    v_glob_coda = v_in[:, cfg.n_write_attn_layers :]
    if mtp_mod is not None and cfg.mtp_kv_share:
      h_final, k_loc_last, v_loc_last = coda_mod.apply(
          {"params": p_c},
          block_states_full,
          k_glob_coda,
          v_glob_coda,
          tnk_coda_in,
          tnv_coda_in,
          method=CodaAndHead.forward_hidden_with_last_kv,
      )
    else:
      h_final = coda_mod.apply(
          {"params": p_c},
          block_states_full,
          k_glob_coda,
          v_glob_coda,
          tnk_coda_in,
          tnv_coda_in,
          method=CodaAndHead.forward_hidden,
      )
      k_loc_last = v_loc_last = None

    lm_weight = emb_tbl if cfg.tie_embeddings else p_c["lm_head"]["kernel"].T

    if mtp_mod is not None:
      next_tok_emb = emb_tbl[targets].astype(cfg.dtype)
      if cfg.mtp_kv_share:
        h_mtp = mtp_mod.apply(
            {"params": p_m},
            h_final,
            next_tok_emb,
            k_loc_last,
            v_loc_last,
            k_glob_coda[:, -1],
            v_glob_coda[:, -1],
        )
      else:
        h_mtp = mtp_mod.apply({"params": p_m}, h_final, next_tok_emb)

      mtp_targets = jnp.concatenate([targets[:, 1:], jnp.zeros_like(targets[:, :1])], axis=1)
      mtp_mask = (jnp.arange(seq_len) < (seq_len - 1)).astype(jnp.float32)[None, :]
      mtp_loss = chunked_linear_cross_entropy(
          h_mtp, lm_weight, mtp_targets, chunk_size=cfg.chunk_size, token_mask=mtp_mask
      )

      if cfg.use_soft_mtp and cfg.mtp_loss_weight > 0.0 and seq_len > 1:
        # Soft-MTP KL gradient-recovery trick (arXiv:2610.38331v2):
        # Numerically 0 in forward (NTP loss & NTP path gradients are untouched).
        # In backward, cancels the noisy one-hot target residual in dL/dh_mtp,
        # backpropagating pure forward-KL self-distillation (p_mtp[t] - sg(p_ntp[t+1]))
        # into the MTP head and shared trunk while keeping cross-entropy on lm_weight.
        alpha = jnp.asarray(
            cfg.mtp_loss_weight * float(seq_len) / float(seq_len - 1), dtype=jnp.float32
        )
        h_mtp_f32 = h_mtp[:, :-1, :].astype(jnp.float32)
        st_zero = (-alpha * (h_mtp_f32 - jax.lax.stop_gradient(h_mtp_f32))).astype(h_final.dtype)
        h_ntp_for_ce = h_final.at[:, 1:, :].add(st_zero)
      else:
        h_ntp_for_ce = h_final

      ntp_loss = chunked_linear_cross_entropy(
          h_ntp_for_ce, lm_weight, targets, chunk_size=cfg.chunk_size
      )
      total_loss = ntp_loss + jnp.asarray(cfg.mtp_loss_weight, dtype=jnp.float32) * mtp_loss
    else:
      ntp_loss = chunked_linear_cross_entropy(
          h_final, lm_weight, targets, chunk_size=cfg.chunk_size
      )
      mtp_loss = jnp.array(0.0, dtype=jnp.float32)
      total_loss = ntp_loss

    return total_loss, (ntp_loss, mtp_loss)

  loss, post_vjp, (ntp_loss, mtp_loss) = jax.vjp(
      post_stage,
      p_coda,
      p_mtp,
      all_bs,
      k_buf,
      v_buf,
      tn_k_coda,
      tn_v_coda,
      embed_table,
      has_aux=True,
  )
  loss_scale = 1024.0 if cfg.dtype == jnp.float16 else 1.0
  d_coda, d_mtp, d_all_bs, d_k_buf, d_v_buf, d_tnk_coda, d_tnv_coda, d_emb_tbl = post_vjp(
      jnp.asarray(loss_scale, dtype=jnp.float32)
  )

  (d_trunk, d_tok_chunks, d_tnk_chunks, d_tnv_chunks), kv_diag = _trunk_scan_bwd_impl(
      cfg,
      trunk_res,
      (d_all_bs, d_k_buf, d_v_buf),
      return_kv_grad_norms=not return_kv_grad_sq_sums,
      return_kv_grad_sq_sums=return_kv_grad_sq_sums,
      keep_fp32_param_grads=True,
  )

  if tn_rank_axis_name is not None and tn_rank_axis_size > 1:
    # Rank-sharded TN-gram all-gathers the full batch in backward, so dividing the
    # incoming TN-gram cotangents by `tn_rank_axis_size` produces the EXACT global
    # mean gradient directly on each chip's local FP32 `factors` shard.
    inv_n = jnp.asarray(1.0 / float(tn_rank_axis_size), dtype=d_tnk_chunks.dtype)
    d_tnk_chunks = d_tnk_chunks * inv_n
    d_tnv_chunks = d_tnv_chunks * inv_n
    d_tnk_coda = d_tnk_coda * inv_n
    d_tnv_coda = d_tnv_coda * inv_n

  d_embed, d_tn = pre_vjp(
      (d_tok_chunks, d_tnk_chunks, d_tnv_chunks, d_tnk_coda, d_tnv_coda, d_emb_tbl)
  )

  grads = {"embed": d_embed, "trunk": d_trunk, "coda": d_coda}
  if "tn_gram" in params:
    grads["tn_gram"] = d_tn
  if "mtp" in params:
    grads["mtp"] = d_mtp
  if loss_scale != 1.0:
    inv_ls = jnp.asarray(1.0 / loss_scale, dtype=jnp.float32)
    grads = jax.tree.map(lambda g: g.astype(jnp.float32) * inv_ls, grads)
    kv_inv = (1.0 / (loss_scale * loss_scale)) if return_kv_grad_sq_sums else (1.0 / loss_scale)
    kv_diag = kv_diag.astype(jnp.float32) * jnp.asarray(kv_inv, dtype=jnp.float32)
  if return_aux_losses:
    return loss, grads, kv_diag, (ntp_loss, mtp_loss)
  return loss, grads, kv_diag


def init_decode_cache(bsz: int, max_len: int, cfg: YAMConfig) -> DecodeCache:
  """Initialize compact FlashTPA + Mamba-3 autoregressive decode cache."""
  dtype = cfg.dtype
  n_al = cfg.n_attn_layers
  n_ml = cfg.n_mamba_layers
  conv_pad = cfg.kv_conv_kernel - 1
  tn_conv_pad = cfg.tn_gram_conv_kernel - 1
  n_tn_total = len(cfg.tn_gram_layers) if cfg.use_tn_gram else 0
  return DecodeCache(
      cur_pos=jnp.array(0, dtype=jnp.int32),
      a_k_cache=jnp.zeros((bsz, max_len, cfg.tpa_rank_k, n_al, cfg.n_kv_heads), dtype=dtype),
      b_k_cache=jnp.zeros((bsz, max_len, cfg.tpa_rank_k, cfg.head_dim), dtype=dtype),
      a_v_cache=jnp.zeros((bsz, max_len, cfg.tpa_rank_v, n_al, cfg.n_kv_heads), dtype=dtype),
      b_v_cache=jnp.zeros((bsz, max_len, cfg.tpa_rank_v, cfg.head_dim), dtype=dtype),
      k_loc_ring=jnp.zeros(
          (bsz, n_al, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype
      ),
      v_loc_ring=jnp.zeros(
          (bsz, n_al, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dtype
      ),
      loc_ring_pos=jnp.full((cfg.chunk_size,), -1, dtype=jnp.int32),
      conv_k_loc=jnp.zeros((bsz, n_al, conv_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      conv_v_loc=jnp.zeros((bsz, n_al, conv_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dtype),
      conv_bk=jnp.zeros((bsz, conv_pad, cfg.tpa_rank_k, cfg.head_dim), dtype=dtype),
      conv_bv=jnp.zeros((bsz, conv_pad, cfg.tpa_rank_v, cfg.head_dim), dtype=dtype),
      tn_token_hist=jnp.full((bsz, cfg.tn_gram_max_order - 1), cfg.vocab_size, dtype=jnp.int32),
      tn_conv=jnp.zeros((bsz, n_tn_total, tn_conv_pad, cfg.d_model), dtype=dtype),
      mamba_state=make_zero_mamba3_state(bsz, n_ml, cfg),
  )


def _scan_decode_layer_group(
    cfg: YAMConfig,
    layer_params: Any,
    mamba_layer_params: Any,
    tn_gates_params: Any,
    layer_start: int,
    n_group: int,
    n_blocks_grp: int,
    tn_indices: tuple[int, ...],
    blocks_buf: jax.Array,
    cur_pos: jax.Array,
    k_loc_ring_grp: jax.Array,
    v_loc_ring_grp: jax.Array,
    loc_ring_pos_in: jax.Array,
    conv_k_grp: jax.Array,
    conv_v_grp: jax.Array,
    a_k_grp: jax.Array,
    b_k_cache: jax.Array,
    a_v_grp: jax.Array,
    b_v_cache: jax.Array,
    mamba_state_grp: Mamba3State,
    tn_k_grp: jax.Array | None,
    tn_v_grp: jax.Array | None,
    tn_conv_grp: jax.Array | None,
):
  """Scan single-token FlashTPA + Mamba-3 decode over a layer group (`trunk` or `coda`)."""
  n_tn = len(tn_indices)
  layer_eval = YAMLayer(cfg, parent=None)
  tn_gates_arg = tn_gates_params if n_tn > 0 else None
  tn_k_arg = tn_k_grp if n_tn > 0 else None
  tn_v_arg = tn_v_grp if n_tn > 0 else None

  def _attn_body(carry, xs):
    b_buf, tnc = carry
    l_glob, lp, kl_r, vl_r, ck_p, cv_p, ak_l, av_l, has_tn_l, tn_slot_l = xs
    b_buf, tnc, kl_r_out, vl_r_out, ck_out, cv_out = layer_eval.apply(
        {"params": lp},
        b_buf,
        l_glob,
        cur_pos,
        kl_r,
        vl_r,
        loc_ring_pos_in,
        ck_p,
        cv_p,
        ak_l,
        b_k_cache,
        av_l,
        b_v_cache,
        has_tn_l,
        tn_slot_l,
        tn_gates_arg,
        tn_k_arg,
        tn_v_arg,
        tnc,
        method=YAMLayer.forward_decode_step_buf,
    )
    return (b_buf, tnc), (kl_r_out, vl_r_out, ck_out, cv_out)

  if cfg.use_mamba3_first_layer:
    n_b = n_blocks_grp
    lpb = cfg.layers_per_block
    attn_lpb = cfg.attn_layers_per_block
    n_a = n_b * attn_lpb
    mamba_eval = YAMMamba3Layer(cfg, parent=None)

    l_all = (layer_start + jnp.arange(n_group, dtype=jnp.int32)).reshape(n_b, lpb)
    l_mamba_xs = l_all[:, 0]
    l_attn_xs = l_all[:, 1:]

    if n_tn > 0:
      has_tn_all, tn_slot_all = _make_tn_schedule(layer_start, n_group, tn_indices)
      has_tn_all = has_tn_all.reshape(n_b, lpb)
      tn_slot_all = tn_slot_all.reshape(n_b, lpb)
      has_tn_mamba, tn_slot_mamba = has_tn_all[:, 0], tn_slot_all[:, 0]
      has_tn_attn, tn_slot_attn = has_tn_all[:, 1:], tn_slot_all[:, 1:]
    else:
      has_tn_mamba = tn_slot_mamba = has_tn_attn = tn_slot_attn = None

    layer_params_blk = jax.tree.map(
        lambda arr: arr.reshape((n_b, attn_lpb) + arr.shape[1:]), layer_params
    )
    kl_r_blk = _reshape_attn_by_block(k_loc_ring_grp, n_b, attn_lpb)
    vl_r_blk = _reshape_attn_by_block(v_loc_ring_grp, n_b, attn_lpb)
    ck_blk = _reshape_attn_by_block(conv_k_grp, n_b, attn_lpb)
    cv_blk = _reshape_attn_by_block(conv_v_grp, n_b, attn_lpb)
    ak_moved = jnp.moveaxis(a_k_grp, 3, 0)
    av_moved = jnp.moveaxis(a_v_grp, 3, 0)
    ak_blk = ak_moved.reshape((n_b, attn_lpb) + ak_moved.shape[1:])
    av_blk = av_moved.reshape((n_b, attn_lpb) + av_moved.shape[1:])
    mamba_prev_xs = jax.tree.map(lambda arr: jnp.swapaxes(arr, 0, 1), mamba_state_grp)

    def _block_body(carry, b_xs):
      b_buf, tnc = carry
      (
          l_m,
          mp,
          m_prev,
          ht_m,
          ts_m,
          l_a,
          lp_a,
          kl_a,
          vl_a,
          ck_a,
          cv_a,
          ak_a,
          av_a,
          ht_a,
          ts_a,
      ) = b_xs
      b_buf, tnc, m_next = mamba_eval.apply(
          {"params": mp},
          b_buf,
          l_m,
          m_prev,
          ht_m,
          ts_m,
          tn_gates_arg,
          tn_k_arg,
          tn_v_arg,
          tnc,
          method=YAMMamba3Layer.forward_decode_step_buf,
      )
      (b_buf, tnc), attn_outs = jax.lax.scan(
          _attn_body,
          (b_buf, tnc),
          (l_a, lp_a, kl_a, vl_a, ck_a, cv_a, ak_a, av_a, ht_a, ts_a),
      )
      return (b_buf, tnc), (m_next, attn_outs)

    block_scan_xs = (
        l_mamba_xs,
        mamba_layer_params,
        mamba_prev_xs,
        has_tn_mamba,
        tn_slot_mamba,
        l_attn_xs,
        layer_params_blk,
        kl_r_blk,
        vl_r_blk,
        ck_blk,
        cv_blk,
        ak_blk,
        av_blk,
        has_tn_attn,
        tn_slot_attn,
    )
    (blocks_out, tn_conv_out), (mamba_out_xs, (kl_b, vl_b, ck_b, cv_b)) = jax.lax.scan(
        _block_body, (blocks_buf, tn_conv_grp), block_scan_xs
    )
    kl_out = kl_b.reshape((n_a,) + kl_b.shape[2:])
    vl_out = vl_b.reshape((n_a,) + vl_b.shape[2:])
    ck_out = ck_b.reshape((n_a,) + ck_b.shape[2:])
    cv_out = cv_b.reshape((n_a,) + cv_b.shape[2:])
    mamba_out = jax.tree.map(lambda arr: jnp.swapaxes(arr, 0, 1), mamba_out_xs)
  else:
    l_globals = layer_start + jnp.arange(n_group, dtype=jnp.int32)
    has_tn_xs, tn_slot_xs = (
        _make_tn_schedule(layer_start, n_group, tn_indices) if n_tn > 0 else (None, None)
    )
    scan_xs = (
        l_globals,
        layer_params,
        jnp.swapaxes(k_loc_ring_grp, 0, 1),
        jnp.swapaxes(v_loc_ring_grp, 0, 1),
        jnp.swapaxes(conv_k_grp, 0, 1),
        jnp.swapaxes(conv_v_grp, 0, 1),
        jnp.moveaxis(a_k_grp, 3, 0),
        jnp.moveaxis(a_v_grp, 3, 0),
        has_tn_xs,
        tn_slot_xs,
    )
    (blocks_out, tn_conv_out), (kl_out, vl_out, ck_out, cv_out) = jax.lax.scan(
        _attn_body, (blocks_buf, tn_conv_grp), scan_xs
    )
    mamba_out = mamba_state_grp

  return (
      blocks_out,
      tn_conv_out,
      jnp.swapaxes(kl_out, 0, 1),
      jnp.swapaxes(vl_out, 0, 1),
      jnp.swapaxes(ck_out, 0, 1),
      jnp.swapaxes(cv_out, 0, 1),
      mamba_out,
  )


def decode_step(
    params: Any,
    token_id: jax.Array,
    cache: DecodeCache,
    cfg: YAMConfig,
    return_hidden: bool = False,
):
  """Single-token autoregressive forward pass with compact FlashTPA + Mamba-3 cache.

  Mathematically identical to the chunk-128 training forward pass at every token `t`.

  Args:
    params: YAM parameter pytree (`model.init(...)["params"]`).
    token_id: Current token IDs `[B, 1]` (int32).
    cache: `DecodeCache` at position `cur_pos`.
    cfg: `YAMConfig`.
    return_hidden: If True, also returns final normalized `h_final [B, 1, d_model]`
      for optional zero-extra-cache `draft_mtp_step`.

  Returns:
    `(logits [B, 1, V] float32, updated_cache)` (or `(logits, updated_cache, h_final)`
    when `return_hidden=True`).
  """
  bsz = token_id.shape[0]
  cur_pos = cache.cur_pos
  embed_table = params["embed"]["embedding"]
  tok_emb = embed_table[token_id].astype(cfg.dtype)  # [B, 1, d_model]

  # 1. Single-token TN-gram lookup & split into trunk vs. coda slots
  trunk_tn_idx = _trunk_tn_indices(cfg)
  coda_tn_idx = _coda_tn_indices(cfg)
  trunk_slots: list[int] = []
  coda_slots: list[int] = []
  if cfg.use_tn_gram and len(cfg.tn_gram_layers) > 0:
    k_tn_all, v_tn_all, next_tn_hist = TNGramMemory(cfg, parent=None).apply(
        {"params": params["tn_gram"]}, token_id, prev_token_ids=cache.tn_token_hist
    )
    trunk_slots = [i for i, l in enumerate(cfg.tn_gram_layers) if l < cfg.n_write_layers]
    coda_slots = [i for i, l in enumerate(cfg.tn_gram_layers) if l >= cfg.n_write_layers]
    tn_k_trunk = jnp.stack([k_tn_all[i] for i in trunk_slots], axis=0) if trunk_slots else None
    tn_v_trunk = jnp.stack([v_tn_all[i] for i in trunk_slots], axis=0) if trunk_slots else None
    tn_conv_trunk = (
        jnp.stack([cache.tn_conv[:, i] for i in trunk_slots], axis=1) if trunk_slots else None
    )
    tn_k_coda = jnp.stack([k_tn_all[i] for i in coda_slots], axis=0) if coda_slots else None
    tn_v_coda = jnp.stack([v_tn_all[i] for i in coda_slots], axis=0) if coda_slots else None
    tn_conv_coda = (
        jnp.stack([cache.tn_conv[:, i] for i in coda_slots], axis=1) if coda_slots else None
    )
  else:
    tn_k_trunk = tn_v_trunk = tn_conv_trunk = None
    tn_k_coda = tn_v_coda = tn_conv_coda = None
    next_tn_hist = cache.tn_token_hist

  n_wl = cfg.n_write_layers
  n_wa = cfg.n_write_attn_layers
  n_wm = cfg.n_write_mamba_layers
  n_coda = cfg.n_coda_layers
  blocks_buf0 = (
      jnp.zeros((cfg.n_kv_sources, bsz, 1, cfg.d_model), dtype=cfg.dtype).at[0].set(tok_emb)
  )
  mamba_trunk_in = jax.tree.map(lambda arr: arr[:, :n_wm], cache.mamba_state)

  # 2. Recurrent trunk layers (blocks 0 .. n_write_blocks - 1) via lax.scan
  (
      write_block_states,
      tn_conv_trunk_out,
      kl_trunk,
      vl_trunk,
      ck_trunk,
      cv_trunk,
      mamba_trunk_out,
  ) = _scan_decode_layer_group(
      cfg=cfg,
      layer_params=params["trunk"]["layers"],
      mamba_layer_params=params["trunk"].get("mamba_layers"),
      tn_gates_params=params["trunk"].get("tn_gates"),
      layer_start=0,
      n_group=n_wl,
      n_blocks_grp=cfg.n_write_blocks,
      tn_indices=trunk_tn_idx,
      blocks_buf=blocks_buf0,
      cur_pos=cur_pos,
      k_loc_ring_grp=cache.k_loc_ring[:, :n_wa],
      v_loc_ring_grp=cache.v_loc_ring[:, :n_wa],
      loc_ring_pos_in=cache.loc_ring_pos,
      conv_k_grp=cache.conv_k_loc[:, :n_wa],
      conv_v_grp=cache.conv_v_loc[:, :n_wa],
      a_k_grp=cache.a_k_cache[:, :, :, :n_wa, :],
      b_k_cache=cache.b_k_cache,
      a_v_grp=cache.a_v_cache[:, :, :, :n_wa, :],
      b_v_cache=cache.b_v_cache,
      mamba_state_grp=mamba_trunk_in,
      tn_k_grp=tn_k_trunk,
      tn_v_grp=tn_v_trunk,
      tn_conv_grp=tn_conv_trunk,
  )

  # 3. Write compact TPA global KV factors for token `cur_pos` (Attention layers only)
  (a_k_t, b_k_t, a_v_t, b_v_t), (next_conv_bk, next_conv_bv) = TPAGlobalKVWriter(
      cfg, parent=None
  ).apply(
      {"params": params["trunk"]["tpa_kv"]},
      write_block_states,
      positions=cur_pos[None],
      prev_conv_bk=cache.conv_bk,
      prev_conv_bv=cache.conv_bv,
  )
  a_k_cache = cache.a_k_cache.at[:, cur_pos].set(a_k_t[:, 0])
  b_k_cache = cache.b_k_cache.at[:, cur_pos].set(b_k_t[:, 0])
  a_v_cache = cache.a_v_cache.at[:, cur_pos].set(a_v_t[:, 0])
  b_v_cache = cache.b_v_cache.at[:, cur_pos].set(b_v_t[:, 0])

  # 4. Coda layers (block N-1; global attention masks `s <= cur_pos - W`, so writing
  #    `cur_pos` above cannot leak into token `cur_pos`.)
  if n_coda > 0:
    n_coda_blocks = cfg.n_coda_blocks
    pad_blocks = jnp.zeros((n_coda_blocks, bsz, 1, cfg.d_model), dtype=cfg.dtype)
    coda_blocks_in = jnp.concatenate([write_block_states, pad_blocks], axis=0)
    mamba_coda_in = jax.tree.map(lambda arr: arr[:, n_wm:], cache.mamba_state)
    (
        all_blocks_buf,
        tn_conv_coda_out,
        kl_coda,
        vl_coda,
        ck_coda,
        cv_coda,
        mamba_coda_out,
    ) = _scan_decode_layer_group(
        cfg=cfg,
        layer_params=params["coda"]["layers"],
        mamba_layer_params=params["coda"].get("mamba_layers"),
        tn_gates_params=params["coda"].get("tn_gates"),
        layer_start=n_wl,
        n_group=n_coda,
        n_blocks_grp=n_coda_blocks,
        tn_indices=coda_tn_idx,
        blocks_buf=coda_blocks_in,
        cur_pos=cur_pos,
        k_loc_ring_grp=cache.k_loc_ring[:, n_wa:],
        v_loc_ring_grp=cache.v_loc_ring[:, n_wa:],
        loc_ring_pos_in=cache.loc_ring_pos,
        conv_k_grp=cache.conv_k_loc[:, n_wa:],
        conv_v_grp=cache.conv_v_loc[:, n_wa:],
        a_k_grp=a_k_cache[:, :, :, n_wa:, :],
        b_k_cache=b_k_cache,
        a_v_grp=a_v_cache[:, :, :, n_wa:, :],
        b_v_cache=b_v_cache,
        mamba_state_grp=mamba_coda_in,
        tn_k_grp=tn_k_coda,
        tn_v_grp=tn_v_coda,
        tn_conv_grp=tn_conv_coda,
    )
    k_loc_ring = jnp.concatenate([kl_trunk, kl_coda], axis=1)
    v_loc_ring = jnp.concatenate([vl_trunk, vl_coda], axis=1)
    conv_k_loc = jnp.concatenate([ck_trunk, ck_coda], axis=1)
    conv_v_loc = jnp.concatenate([cv_trunk, cv_coda], axis=1)
    mamba_state_out = jax.tree.map(
        lambda a, b: jnp.concatenate([a, b], axis=1), mamba_trunk_out, mamba_coda_out
    )
  else:
    all_blocks_buf = write_block_states
    tn_conv_coda_out = None
    k_loc_ring = kl_trunk
    v_loc_ring = vl_trunk
    conv_k_loc = ck_trunk
    conv_v_loc = cv_trunk
    mamba_state_out = mamba_trunk_out

  loc_ring_pos_out = cache.loc_ring_pos.at[cur_pos % cfg.chunk_size].set(cur_pos)

  tn_conv = cache.tn_conv
  if trunk_slots and tn_conv_trunk_out is not None:
    for local_i, global_slot in enumerate(trunk_slots):
      tn_conv = tn_conv.at[:, global_slot].set(tn_conv_trunk_out[:, local_i])
  if coda_slots and tn_conv_coda_out is not None:
    for local_i, global_slot in enumerate(coda_slots):
      tn_conv = tn_conv.at[:, global_slot].set(tn_conv_coda_out[:, local_i])

  # 5. Final AttnRes + RMSNorm + LM head
  h_final = block_attn_res(all_blocks_buf, params["coda"]["final_attn_res_q"], eps=cfg.rms_norm_eps)
  h_final = RMSNorm(eps=cfg.rms_norm_eps, parent=None).apply(
      {"params": params["coda"]["final_norm"]}, h_final
  )
  if cfg.tie_embeddings:
    logits = jnp.einsum(
        "btd,vd->btv",
        h_final,
        embed_table.astype(h_final.dtype),
        preferred_element_type=jnp.float32,
    )
  else:
    logits = nn.Dense(cfg.vocab_size, use_bias=False, parent=None).apply(
        {"params": params["coda"]["lm_head"]}, h_final
    ).astype(jnp.float32)

  next_cache = DecodeCache(
      cur_pos=cur_pos + 1,
      a_k_cache=a_k_cache,
      b_k_cache=b_k_cache,
      a_v_cache=a_v_cache,
      b_v_cache=b_v_cache,
      k_loc_ring=k_loc_ring,
      v_loc_ring=v_loc_ring,
      loc_ring_pos=loc_ring_pos_out,
      conv_k_loc=conv_k_loc,
      conv_v_loc=conv_v_loc,
      conv_bk=next_conv_bk,
      conv_bv=next_conv_bv,
      tn_token_hist=next_tn_hist,
      tn_conv=tn_conv,
      mamba_state=mamba_state_out,
  )
  if return_hidden:
    return logits, next_cache, h_final
  return logits, next_cache


def draft_mtp_step(
    params: Any,
    h_final_t: jax.Array,
    next_token_id: jax.Array,
    cache_after_t: DecodeCache,
    cfg: YAMConfig,
) -> jax.Array:
  """Draft token `x_{t+2}` logits using KVShare MTP-1 with ZERO extra KV cache.

  Mathematically identical to training `MTPHead` at position `t`, reusing Layer `L-1`'s
  already-written SWA-W ring and compact FlashTPA global KV factors in `cache_after_t`.

  Args:
    params: YAM parameter pytree containing `"mtp"`.
    h_final_t: Normalized backbone hidden state `[B, 1, d_model]` from `decode_step(..., return_hidden=True)`.
    next_token_id: Sampled token ID `x_{t+1}` of shape `[B, 1]` (int32).
    cache_after_t: `DecodeCache` returned by `decode_step` for token `t` (`cur_pos == t + 1`).
    cfg: `YAMConfig` with `use_mtp=True` and `mtp_kv_share=True`.

  Returns:
    FP32 draft logits `[B, 1, V]` predicting `x_{t+2}`.
  """
  assert cfg.use_mtp and cfg.mtp_kv_share, "draft_mtp_step requires use_mtp=True and mtp_kv_share=True"
  embed_table = params["embed"]["embedding"]
  next_tok_emb = embed_table[next_token_id].astype(cfg.dtype)
  pos_t = cache_after_t.cur_pos - 1
  h_mtp_t = MTPHead(cfg, parent=None).apply(
      {"params": params["mtp"]},
      h_final_t,
      next_tok_emb,
      pos_t,
      cache_after_t,
      method=MTPHead.forward_decode_step,
  )
  if cfg.tie_embeddings:
    return jnp.einsum(
        "btd,vd->btv",
        h_mtp_t,
        embed_table.astype(h_mtp_t.dtype),
        preferred_element_type=jnp.float32,
    )
  return nn.Dense(cfg.vocab_size, use_bias=False, parent=None).apply(
      {"params": params["coda"]["lm_head"]}, h_mtp_t
  ).astype(jnp.float32)


def count_parameters(params: Any) -> dict[str, int]:
  """Break down parameter counts by architectural component."""

  def _sum(tree) -> int:
    return int(sum(int(x.size) for x in jax.tree.leaves(tree)))

  counts: dict[str, int] = {}
  counts["embed"] = _sum(params["embed"])
  counts["tn_gram"] = _sum(params.get("tn_gram", {}))
  counts["tpa_kv"] = _sum(params["trunk"]["tpa_kv"])

  trunk_layers = {k: v for k, v in params["trunk"].items() if k != "tpa_kv"}
  counts["trunk_layers"] = _sum(trunk_layers)
  counts["coda_and_head"] = _sum(params["coda"])
  counts["mtp_head"] = _sum(params.get("mtp", {}))
  counts["backbone_total"] = (
      counts["embed"]
      + counts["tpa_kv"]
      + counts["trunk_layers"]
      + counts["coda_and_head"]
      + counts["mtp_head"]
  )
  counts["total"] = counts["backbone_total"] + counts["tn_gram"]
  return counts


def estimate_hbm_bytes(
    cfg: YAMConfig,
    batch_size_per_device: int = 8,
    n_devices: int = 8,
) -> dict[str, float]:
  """Estimate per-chip HBM usage (GiB) on TPU v5e-8 under shard_map ZeRO-1 (Muon + AdamW)."""
  model = YAMModel(cfg)
  dummy = jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
  shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)["params"]
  counts = count_parameters(shapes)

  total_p = counts["total"]
  tn_p = counts["tn_gram"]
  emb_p = counts["embed"]
  trunk_p = counts["trunk_layers"] + counts["tpa_kv"]
  matrix_p = total_p - tn_p - emb_p

  # When n_devices > 1 and tn_gram_rank % n_devices == 0, `tn_gram.factors` stays sharded
  # in FP32 (never replicated!), while `embed` stays FP32 replicated for FP32 scatter-add.
  tn_factors_p = (
      int(shapes["tn_gram"]["factors"].size)
      if ("tn_gram" in shapes and "factors" in shapes["tn_gram"])
      else 0
  )
  tn_rank_sharded = (
      cfg.use_tn_gram and n_devices > 1 and tn_factors_p > 0 and (cfg.tn_gram_rank % n_devices == 0)
  )
  replicated_bf16_p = total_p - emb_p - (tn_factors_p if tn_rank_sharded else 0)
  replicated_compute = replicated_bf16_p * 2 + emb_p * 4

  sharded_master_fp32 = (total_p * 4) / n_devices
  # AdamW = 2 FP32 moments (8 B/p) on TN-gram + embeddings; Muon = 1 FP32 momentum (4 B/p) on matrices
  sharded_opt_fp32 = ((tn_p + emb_p) * 8 + matrix_p * 4) / n_devices
  # ZeRO-1 sharded FP32 gradient accumulator (reduced-scattered per microbatch, not replicated!)
  sharded_grad_accum_fp32 = (total_p * 4) / n_devices
  # FP32 trunk reverse-scan gradient accumulator (only trunk params, ~312M at 800M scale)
  trunk_scan_grad_fp32 = trunk_p * 4

  # Single materialized global KV buffer (Attention layers only): fwd BF16 (2 B) + bwd FP32 (4 B)
  glob_kv_elems = (
      batch_size_per_device * cfg.n_attn_layers * cfg.n_kv_heads * cfg.seq_len * cfg.head_dim * 2
  )
  glob_kv_fwd_bwd = glob_kv_elems * (2 + 4)

  # Saved per-chunk entry boundary states (Attention K_loc/V_loc BF16 + Mamba-3 SSM FP32 states)
  attn_boundary_buf = (
      batch_size_per_device
      * cfg.n_write_attn_layers
      * cfg.n_kv_heads
      * cfg.seq_len
      * cfg.head_dim
      * 2
      * 2
  )
  if cfg.use_mamba3_first_layer:
    mamba_bytes_per_layer = (
        cfg.mamba3_nheads * cfg.mamba3_d_state * cfg.mamba3_headdim * 4
        + cfg.mamba3_nheads * cfg.mamba3_num_rope_angles * 4
        + cfg.mamba3_mimo_rank * cfg.mamba3_nheads * cfg.mamba3_d_state * 2
        + cfg.mamba3_nheads * cfg.mamba3_headdim * 2
    )
  else:
    mamba_bytes_per_layer = 0
  mamba_boundary_buf = (
      batch_size_per_device * cfg.n_chunks * cfg.n_write_mamba_layers * mamba_bytes_per_layer
  )
  boundary_buf = attn_boundary_buf + mamba_boundary_buf

  # Chunked linear cross-entropy peak (~2x chunk logits FP32: logits + softmax probs)
  chunked_ce_peak = 2 * batch_size_per_device * cfg.chunk_size * cfg.vocab_size * 4

  # Compact inference TPA KV cache per token (Attention layers only) vs full-attention GQA-4
  tpa_kv_floats = (cfg.tpa_rank_k + cfg.tpa_rank_v) * (
      cfg.n_attn_layers * cfg.n_kv_heads + cfg.head_dim
  )
  std_gqa_floats = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim
  mamba_decode_state_mb = (cfg.n_mamba_layers * mamba_bytes_per_layer) / (1024**2)

  static_total = replicated_compute + sharded_master_fp32 + sharded_opt_fp32
  total_before_chunk_acts = (
      static_total
      + sharded_grad_accum_fp32
      + trunk_scan_grad_fp32
      + glob_kv_fwd_bwd
      + boundary_buf
      + chunked_ce_peak
  )

  gib = 1024**3
  return {
      "replicated_bf16_gib": replicated_compute / gib,
      "sharded_master_fp32_gib": sharded_master_fp32 / gib,
      "sharded_opt_fp32_gib": sharded_opt_fp32 / gib,
      "sharded_grad_accum_fp32_gib": sharded_grad_accum_fp32 / gib,
      "trunk_scan_grad_fp32_gib": trunk_scan_grad_fp32 / gib,
      "static_total_gib": static_total / gib,
      "global_kv_fwd_bwd_gib": glob_kv_fwd_bwd / gib,
      "boundary_states_gib": boundary_buf / gib,
      "chunked_ce_peak_gib": chunked_ce_peak / gib,
      "estimated_total_before_chunk_acts_gib": total_before_chunk_acts / gib,
      "tpa_kv_floats_per_tok": float(tpa_kv_floats),
      "std_gqa_floats_per_tok": float(std_gqa_floats),
      "kv_compression_ratio": float(std_gqa_floats / tpa_kv_floats),
      "mamba3_ssm_state_mb_per_seq": float(mamba_decode_state_mb),
  }
