"""Unit tests for Mamba-3 MIMO & SISO sequence mixer (`yam/mamba3.py`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from yam.config import YAMConfig
from yam.mamba3 import Mamba3Mixer, Mamba3State, make_zero_mamba3_state


@pytest.mark.parametrize("mimo_rank", [1, 4])
@pytest.mark.parametrize("outproj_norm", [True, False])
def test_mamba3_chunked_matches_single_token_decode_and_streaming(
    mimo_rank: int, outproj_norm: bool
):
  """Full-seq SSD == chunk-W streaming SSD == single-token decode (MIMO & SISO)."""
  cfg = YAMConfig.tiny_for_test(
      mamba3_mimo_rank=mimo_rank,
      mamba3_outproj_norm=outproj_norm,
      mamba3_chunk_size=4,
      dtype_str="float32",
  )
  mixer = Mamba3Mixer(cfg)
  bsz, seq_len = 2, 24  # 3 chunks of 8 = 6 sub-chunks of 4
  k_init, k_u = jax.random.split(jax.random.PRNGKey(10 + mimo_rank), 2)
  u = jax.random.normal(k_u, (bsz, seq_len, cfg.d_model), dtype=jnp.float32)

  params = mixer.init(k_init, u, method=Mamba3Mixer.forward_full_seq)["params"]

  # 1. Full-sequence parallel SSD (6 sub-chunks of C=4)
  y_full, st_full = mixer.apply({"params": params}, u, None, method=Mamba3Mixer.forward_chunk)

  # 2. Chunk-8 streaming (3 chunks of W=8 carrying Mamba3State across boundaries)
  st_stream = jax.tree.map(lambda x: x[:, 0], make_zero_mamba3_state(bsz, 1, cfg))
  y_chunks = []
  for c in range(3):
    yc, st_stream = mixer.apply(
        {"params": params},
        u[:, c * 8 : (c + 1) * 8],
        st_stream,
        method=Mamba3Mixer.forward_chunk,
    )
    y_chunks.append(yc)
  y_stream = jnp.concatenate(y_chunks, axis=1)

  # 3. Single-token O(1)-state autoregressive decode
  st_dec = jax.tree.map(lambda x: x[:, 0], make_zero_mamba3_state(bsz, 1, cfg))
  step_fn = jax.jit(
      lambda p, ut, st: mixer.apply({"params": p}, ut, st, method=Mamba3Mixer.forward_decode_step)
  )
  y_steps = []
  for t in range(seq_len):
    yt, st_dec = step_fn(params, u[:, t : t + 1], st_dec)
    y_steps.append(yt)
  y_decode = jnp.concatenate(y_steps, axis=1)

  assert float(jnp.max(jnp.abs(y_full - y_stream))) < 1e-5
  assert float(jnp.max(jnp.abs(y_full - y_decode))) < 2e-5
  assert float(jnp.max(jnp.abs(st_full.ssm_state - st_dec.ssm_state))) < 2e-5
  assert float(jnp.max(jnp.abs(st_full.angle_state - st_dec.angle_state))) < 1e-5
  assert float(jnp.max(jnp.abs(st_full.k_state - st_dec.k_state))) < 1e-5
  assert float(jnp.max(jnp.abs(st_full.v_state - st_dec.v_state))) < 1e-5


@pytest.mark.parametrize("mimo_rank", [1, 4])
def test_mamba3_exact_causality_and_gradients(mimo_rank: int):
  """Verify strict causality and finite, non-zero gradients on every Mamba-3 parameter leaf."""
  cfg = YAMConfig.tiny_for_test(
      mamba3_mimo_rank=mimo_rank,
      mamba3_chunk_size=4,
      dtype_str="float32",
  )
  mixer = Mamba3Mixer(cfg)
  bsz, seq_len = 2, 16
  k_init, k_u = jax.random.split(jax.random.PRNGKey(70 + mimo_rank), 2)
  u = jax.random.normal(k_u, (bsz, seq_len, cfg.d_model), dtype=jnp.float32)
  params = mixer.init(k_init, u[:, :1], method=Mamba3Mixer.init_mixer_params)["params"]

  y_a = mixer.apply({"params": params}, u, method=Mamba3Mixer.forward_full_seq)
  for cut in (1, 3, 4, 5, 8, 12):
    u_b = u.at[:, cut:, :].add(2.5)
    y_b = mixer.apply({"params": params}, u_b, method=Mamba3Mixer.forward_full_seq)
    assert float(jnp.max(jnp.abs(y_a[:, :cut] - y_b[:, :cut]))) == 0.0
    assert float(jnp.max(jnp.abs(y_a[:, cut:] - y_b[:, cut:]))) > 1e-3

  # Verify chunked SSD gradients match step-by-step decode autodiff on EVERY leaf!
  def loss_chunked(p):
    y = mixer.apply({"params": p}, u, method=Mamba3Mixer.forward_full_seq)
    return jnp.mean(jnp.square(y))

  def loss_sequential(p):
    st = jax.tree.map(lambda x: x[:, 0], make_zero_mamba3_state(bsz, 1, cfg))
    ys = []
    for t in range(seq_len):
      yt, st = mixer.apply({"params": p}, u[:, t : t + 1], st, method=Mamba3Mixer.forward_decode_step)
      ys.append(yt)
    return jnp.mean(jnp.square(jnp.concatenate(ys, axis=1)))

  l_chk, g_chk = jax.value_and_grad(loss_chunked)(params)
  l_seq, g_seq = jax.value_and_grad(loss_sequential)(params)
  assert abs(float(l_chk - l_seq)) < 1e-5
  for (path, gc), (_, gs) in zip(
      jax.tree_util.tree_leaves_with_path(g_chk),
      jax.tree_util.tree_leaves_with_path(g_seq),
  ):
    assert jnp.all(jnp.isfinite(gc)), f"Non-finite grad at {path}"
    gnorm = float(jnp.linalg.norm(gs))
    assert gnorm > 0.0, f"Zero grad at {path}"
    rel = float(jnp.linalg.norm(gc - gs)) / (gnorm + 1e-6)
    assert rel < 1e-4, f"SSD vs decode grad mismatch at {path}: rel={rel}"
