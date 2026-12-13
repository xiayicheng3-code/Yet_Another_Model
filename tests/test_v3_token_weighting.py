"""V3 train/eval reductions must match one CE over the concatenated valid tokens."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import optax
import pytest

from yam import loom_v3 as v3
from yam.config import TrainConfig
from yam.model import chunked_linear_cross_entropy
from yam.train import make_data_mesh, make_zero1_sharding_for_tree


def _hidden(bias, x, donor=None, engram=None):
  feature = jnp.broadcast_to(bias, x.shape)
  if donor is not None:
    feature = feature + donor[..., 0]
  if engram is not None:
    feature = feature + engram[..., 0]
  return jnp.stack((0.5 * x, feature), axis=-1)


class _TinyLM:
  """Exercise the actual chunked CE/VJP without compiling a recurrent trunk."""

  def __init__(self, cfg):
    self.cfg = cfg

  def apply(self, variables, x, *, targets, engram_23=None, engram_2=None, donor_embed=None):
    params = variables["params"]
    w = params["w"]
    assert w.dtype == (self.cfg.dtype if w.size > 65_536 else jnp.float32)
    h = _hidden(params["bias"], x, donor_embed, engram_23).astype(self.cfg.dtype)
    mask = None if self.cfg.eos_token_id is None else x != self.cfg.eos_token_id
    return chunked_linear_cross_entropy(h, w[:, :2], targets, chunk_size=4, token_mask=mask)


def _examples(case, mixed_precision=False):
  # Three steps/microbatches with valid counts (0, 4), (2, 1), (0, 0) on two chips.
  x = np.array([[[0, 0, 0, 0], [1, 1, 1, 1]],
                [[3, 0, 2, 0], [0, 2, 0, 0]],
                [[0, 0, 0, 0], [0, 0, 0, 0]]], dtype=np.int32)
  if case == "empty":
    x.fill(0)
  elif case == "no_eos":
    x[x == 0] = 3
  # Some *targets* equal EOS at valid positions and must still count.
  y = np.array([[[1, 2, 3, 0], [0, 0, 0, 0]],
                [[1, 0, 3, 1], [1, 1, 2, 3]],
                [[0, 0, 0, 0], [2, 2, 2, 2]]], dtype=np.int32)
  w = np.array([[-0.8, 0.2], [0.8, -1.0], [0.25, 0.25], [0.0, 0.9]], dtype=np.float32)
  if mixed_precision:
    # Trigger the real FP16 compute-param cast; enough tokens that backpropagating
    # a loss *sum* times 1024 (instead of the local mean times 1024) overflows it.
    w = np.pad(w, ((0, 0), (0, 16383)))
    x, y = np.tile(x, (1, 1, 128)), np.tile(y, (1, 1, 128))
  return {"bias": np.float32(0.35), "w": w}, x, y


def _reference(params, x, y, eos, donor=None, engram=None):
  """Dense FP32 CE and one SGD update; no per-device/microbatch reductions."""
  x, y = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
  donor = None if donor is None else donor.reshape(*x.shape, 1)
  engram = None if engram is None else engram.reshape(*x.shape, 1)
  mask = np.ones_like(x, dtype=bool) if eos is None else x != eos
  count = int(mask.sum())

  def loss_fn(p):
    logits = _hidden(p["bias"], x, donor, engram) @ p["w"][:, :2].T
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return jnp.sum(ce * mask) / max(count, 1)

  loss, grads = jax.value_and_grad(loss_fn)(params)
  updated = jax.tree.map(lambda p, g: p - g, params, grads)
  return float(loss), count, float(optax.global_norm(grads)), updated


def _check_update(metrics, new_params, reference, tol=2e-6):
  loss, count, norm, updated = reference
  assert int(metrics["valid_tokens"]) == count
  np.testing.assert_allclose(metrics["loss"], loss, atol=tol)
  np.testing.assert_allclose(metrics["grad_norm"], norm, atol=tol)
  for k in updated:
    np.testing.assert_allclose(new_params[k], updated[k], atol=tol, err_msg=k)


@pytest.mark.parametrize("accum", [1, 3])
@pytest.mark.parametrize("eos,case", [(0, "uneven"), (0, "empty"), (0, "no_eos"), (None, "uneven")])
def test_single_device_accum_matches_concatenated(eos, case, accum):
  cfg = v3.LoomYAMv3Config.tiny_test(eos_token_id=eos, dtype_str="float32")
  params, x, y = _examples(case)
  tx = optax.sgd(1.0)
  step = v3.make_v3_train_step(_TinyLM(cfg), tx, TrainConfig(grad_accum_steps=accum))
  batch = {"input_ids": x.reshape(-1, 4), "targets": y.reshape(-1, 4)}
  new_params, _, metrics = step(params, tx.init(params), batch)
  _check_update(metrics, new_params, _reference(params, x, y, eos))


def _check_shards(mesh, eos, case, accum, with_donor=False, mixed_precision=False):
  params, x, y = _examples(case, mixed_precision)
  donor = (0.25 * x[..., None]).astype(np.float32) if with_donor else None
  engram = (0.10 * y[..., None]).astype(np.float32) if with_donor else None
  cfg = v3.LoomYAMv3Config.tiny_test(
      eos_token_id=eos, dtype_str="float16" if mixed_precision else "float32",
      use_external_engram=with_donor, donor_embed_dim=int(with_donor),
  )
  tx = optax.sgd(1.0)
  tol = 2e-3 if mixed_precision else 2e-6
  ref = _reference(params, x, y, eos, donor, engram)
  ps = make_zero1_sharding_for_tree(params, mesh)
  assert "data" in ps["w"].spec and ps["bias"].spec == P()
  p = jax.tree.map(jax.device_put, params, ps)
  state = tx.init(p)
  shardings = (NamedSharding(mesh, P()), ps, jax.tree.map(lambda _: NamedSharding(mesh, P()), state))

  eval_step = v3.make_loom_v3_eval_step(cfg, mesh, ps, use_donor_inputs=with_donor)
  batches = (x, y, donor, engram) if with_donor else (x, y)
  losses = []
  for i, batch in enumerate(zip(*batches)):
    loss, count = eval_step(p, *batch)
    losses.append((float(loss), int(count)))
    ref_loss, ref_count, _, _ = _reference(params, x[i], y[i], eos, *batch[2:])
    assert int(count) == ref_count
    np.testing.assert_allclose(loss, ref_loss, atol=tol)
  window_mean, window_count = v3.v3_window_loss(losses)
  assert window_count == ref[1]
  np.testing.assert_allclose(window_mean, ref[0], atol=tol)

  train_step = v3.make_loom_v3_train_step(cfg, TrainConfig(grad_accum_steps=accum), tx, mesh,
                                          shardings, use_donor_inputs=with_donor)
  train_batch = [a.reshape(accum, -1, *a.shape[2:]) for a in batches]
  _, new_params, _, metrics = train_step(0, p, state, *train_batch)
  _check_update(metrics, new_params, ref, tol)


def test_two_chip_train_updates_eval_and_windows():
  # JAX device count must be set before backend initialization in a fresh process.
  root = str(Path(__file__).resolve().parents[1])
  env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2",
             PYTHONPATH=os.pathsep.join((root, os.environ.get("PYTHONPATH", ""))))
  env["XLA_FLAGS"] = env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
  proc = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
  assert proc.returncode == 0, proc.stdout + proc.stderr


if __name__ == "__main__":
  mesh = make_data_mesh()
  assert mesh.size == 2
  with patch.object(v3, "LoomYAMv3Model", _TinyLM):
    _check_shards(mesh, 0, "uneven", 1)
    _check_shards(mesh, 0, "uneven", 3, with_donor=True)
    _check_shards(mesh, None, "uneven", 3)
    _check_shards(mesh, 0, "empty", 3)
    _check_shards(mesh, 0, "uneven", 3, mixed_precision=True)
