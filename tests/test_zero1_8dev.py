"""Subprocess test verifying 8-device ZeRO-1 sharding + Muon/AdamW on simulated 8-chip host."""

from __future__ import annotations

import os
import subprocess
import sys


_SCRIPT = """
import jax
import jax.numpy as jnp
from yam.config import TrainConfig, YAMConfig
from yam.train import init_train_state, make_data_mesh, make_train_step

assert len(jax.devices()) == 8, f"Expected 8 simulated devices, got {len(jax.devices())}"

cfg = YAMConfig.tiny_for_test(dtype_str="bfloat16")
tcfg = TrainConfig(
    batch_size_per_device=1,
    grad_accum_steps=2,
    total_steps=10,
    warmup_steps=2,
    decay_steps=2,
)
mesh = make_data_mesh()
state, optimizer, shardings = init_train_state(cfg, tcfg, mesh)

# Verify large parameters are actually sharded 8-way under ZeRO-1
embed_shard = state.params["embed"]["embedding"].addressable_shards[0].data.shape
tn_shard = state.params["tn_gram"]["factors"].addressable_shards[0].data.shape
assert embed_shard[0] == cfg.vocab_size // 8, f"Unexpected embed shard: {embed_shard}"
assert tn_shard[-1] == cfg.tn_gram_rank // 8, f"Unexpected TN-gram shard: {tn_shard}"

train_step = make_train_step(cfg, tcfg, optimizer, mesh, shardings)
seq = jax.random.randint(
    jax.random.PRNGKey(0),
    (tcfg.grad_accum_steps, 8, cfg.seq_len + 1),
    0,
    cfg.vocab_size,
)
step, params, opt_state, metrics = train_step(
    state.step, state.params, state.opt_state, seq[:, :, :-1], seq[:, :, 1:]
)
assert int(step) == 1
assert jnp.isfinite(metrics["loss"])
assert jnp.isfinite(metrics["grad_norm"])
assert float(metrics["kv_grad_ratio"]) > 0.0
print("8-device ZeRO-1 BF16 step OK:", {k: float(v) for k, v in metrics.items()})
"""


def test_zero1_eight_device_bf16_sharding():
  """Simulate 8 TPU chips via XLA host device count and run a full BF16 ZeRO-1 step."""
  from pathlib import Path

  repo_root = str(Path(__file__).resolve().parent.parent)
  env = dict(os.environ)
  xla_flags = env.get("XLA_FLAGS", "")
  env["XLA_FLAGS"] = f"{xla_flags} --xla_force_host_platform_device_count=8".strip()
  env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
  proc = subprocess.run(
      [sys.executable, "-c", _SCRIPT],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  assert proc.returncode == 0, f"8-device test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
