"""Subprocess test verifying 8-device shard_map ZeRO-1: exact gradients, HLO collectives, and BF16 step."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


_SCRIPT = """
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import optax

from yam.config import TrainConfig, YAMConfig
from yam.model import value_and_grad_with_kv_diag
from yam.train import init_train_state, make_data_mesh, make_eval_step, make_train_step

assert len(jax.devices()) == 8, f"Expected 8 simulated devices, got {len(jax.devices())}"
mesh = make_data_mesh()

# ---------------------------------------------------------------------------
# 1. Exact 1-device vs 8-device shard_map gradient equivalence (all leaves!)
# ---------------------------------------------------------------------------
cfg_f32 = YAMConfig.tiny_for_test(
    d_model=64, d_ff=128, n_heads=8, n_kv_heads=2, head_dim=8, vocab_size=256, dtype_str="float32"
)
tcfg = TrainConfig(batch_size_per_device=1, grad_accum_steps=2, total_steps=10, warmup_steps=2, decay_steps=2)
state_f32, _, shardings_f32 = init_train_state(cfg_f32, tcfg, mesh)

# Activate zero-init M_V so gradients flow into every TN-gram parameter (factors, order_absorb, log_scales, m_k, m_v).
p_host = jax.tree.map(lambda x: np.asarray(x).copy(), state_f32.params)
p_host["tn_gram"]["m_v"] = np.random.default_rng(99).normal(
    0.0, 0.05, size=p_host["tn_gram"]["m_v"].shape
).astype(np.float32)
params_ref = jax.tree.map(jnp.asarray, p_host)
params_sh = jax.tree.map(lambda x, s: jax.device_put(x, s), p_host, shardings_f32[1])

x_np = np.random.default_rng(7).integers(0, cfg_f32.vocab_size, size=(2, 8, cfg_f32.seq_len), dtype=np.int32)
y_np = np.random.default_rng(8).integers(0, cfg_f32.vocab_size, size=(2, 8, cfg_f32.seq_len), dtype=np.int32)

l0, g0, kv0 = value_and_grad_with_kv_diag(params_ref, jnp.asarray(x_np[0]), jnp.asarray(y_np[0]), cfg_f32)
l1, g1, kv1 = value_and_grad_with_kv_diag(params_ref, jnp.asarray(x_np[1]), jnp.asarray(y_np[1]), cfg_f32)
loss_ref = 0.5 * (float(l0) + float(l1))
kv_ref = 0.5 * (np.asarray(kv0) + np.asarray(kv1))
grad_ref = jax.tree.map(lambda a, b: 0.5 * (np.asarray(a) + np.asarray(b)), g0, g1)

eval_fn = make_eval_step(cfg_f32, mesh, shardings_f32[1])
eval_loss = float(
    eval_fn(
        params_sh,
        jax.device_put(x_np[0], NamedSharding(mesh, P("data", None))),
        jax.device_put(y_np[0], NamedSharding(mesh, P("data", None))),
    )
)
assert abs(float(l0) - eval_loss) < 1e-5

sgd_opt = optax.sgd(1.0)
sgd_state = sgd_opt.init(params_sh)
sgd_shardings = (shardings_f32[0], shardings_f32[1], jax.tree.map(lambda _: NamedSharding(mesh, P()), sgd_state))
step_sgd = make_train_step(cfg_f32, tcfg, sgd_opt, mesh, sgd_shardings)
bs = NamedSharding(mesh, P(None, "data", None))
x_sh = jax.device_put(x_np, bs)
y_sh = jax.device_put(y_np, bs)
_, p1, _, m_f32 = step_sgd(state_f32.step, params_sh, sgd_state, x_sh, y_sh)

grad_8dev = jax.tree.map(lambda a, b: a - np.asarray(b), p_host, p1)
ref_leaves = jax.tree_util.tree_leaves_with_path(grad_ref)
g8_leaves = jax.tree.leaves(grad_8dev)
assert len(ref_leaves) == len(g8_leaves)
for (path, gr), g8 in zip(ref_leaves, g8_leaves):
  key = ".".join(str(getattr(k, "key", k)) for k in path)
  diff = float(np.max(np.abs(gr - g8)))
  assert diff < 1e-4, f"1-dev vs 8-dev grad mismatch on {key}: max_diff={diff:.3e}"

assert abs(loss_ref - float(m_f32["loss"])) < 1e-5
assert abs(float(kv_ref[0]) - float(m_f32["kv_grad_early"])) < 1e-4
assert abs(float(kv_ref[-2]) - float(m_f32["kv_grad_late"])) < 1e-4
print("1-dev vs 8-dev exact gradient + eval match OK across", len(ref_leaves), "leaves!")

# ---------------------------------------------------------------------------
# 2. BF16 ZeRO-1 + Muon/AdamW step & XLA HLO collective audit
# ---------------------------------------------------------------------------
cfg_bf = YAMConfig.tiny_for_test(
    d_model=64, d_ff=128, n_heads=8, n_kv_heads=2, head_dim=8, vocab_size=256, dtype_str="bfloat16"
)
state_bf, optimizer_bf, shardings_bf = init_train_state(cfg_bf, tcfg, mesh)

embed_shard = state_bf.params["embed"]["embedding"].addressable_shards[0].data.shape
tn_shard = state_bf.params["tn_gram"]["factors"].addressable_shards[0].data.shape
assert embed_shard[0] == cfg_bf.vocab_size // 8, f"Unexpected embed shard: {embed_shard}"
assert tn_shard[-1] == cfg_bf.tn_gram_rank // 8, f"Unexpected TN-gram shard: {tn_shard}"

train_step_bf = make_train_step(cfg_bf, tcfg, optimizer_bf, mesh, shardings_bf)
hlo = train_step_bf.lower(state_bf.step, state_bf.params, state_bf.opt_state, x_sh, y_sh).compile().as_text()

rs_lines = [l.strip() for l in hlo.splitlines() if " = " in l and " reduce-scatter(" in l]
trunk_ar = [l.strip() for l in hlo.splitlines() if " = " in l and " all-reduce(" in l and "RecurrentTrunkStep" in l]
factors_ag = [l.strip() for l in hlo.splitlines() if " = " in l and " all-gather(" in l and "factors" in l]
non_tn_s32_ag = [
    l.strip()
    for l in hlo.splitlines()
    if " = " in l and " all-gather(" in l and "s32[" in l and "TNGramMemory" not in l
]
assert len(rs_lines) > 0, "Expected ZeRO-1 reduce-scatter collectives in compiled HLO!"
assert len(trunk_ar) == 0, f"Unexpected all-reduce inside trunk scan: {trunk_ar[:3]}"
assert len(factors_ag) == 0, f"Unexpected all-gather of rank-sharded tn_gram.factors: {factors_ag[:3]}"
assert len(non_tn_s32_ag) == 0, f"Unexpected batch s32 all-gather outside TNGramMemory: {non_tn_s32_ag[:3]}"

step, params, opt_state, metrics = train_step_bf(
    state_bf.step, state_bf.params, state_bf.opt_state, x_sh, y_sh
)
assert int(step) == 1
assert jnp.isfinite(metrics["loss"])
assert jnp.isfinite(metrics["grad_norm"])
assert float(metrics["kv_grad_ratio"]) > 0.0
print(
    f"8-device BF16 HLO audit OK (reduce-scatter={len(rs_lines)}, trunk_ar=0, factors_ag=0):",
    {k: float(v) for k, v in metrics.items()},
)
"""


def test_zero1_eight_device_bf16_sharding():
  """Simulate 8 TPU chips via XLA host device count and verify exact gradients, HLO, and BF16 step."""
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
