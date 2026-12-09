"""Tests for Loom-YAM v2 (dual-stream M, Kronecker/fused FFN, External Engram, benchmark notebook)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from yam.config import TrainConfig, YAMConfig
from yam.loom_v2 import (
    LoomYAMConfig,
    LoomYAMModel,
    count_loom_parameters,
    init_loom_train_state,
    make_loom_train_step,
)
from yam.train import init_train_state, make_train_step

REPO_ROOT = Path(__file__).resolve().parents[1]
LOOM_V2_NOTEBOOK = REPO_ROOT / "notebooks" / "yam_loom_v2_bench_tpu_v5e8.ipynb"


@pytest.mark.parametrize("ffn_m_mode", ["fused_full", "kronecker"])
def test_loom_v2_strict_causality(ffn_m_mode: str):
  """Mutating input_ids and external engrams at t >= cut must not affect logits at t < cut."""
  cfg = LoomYAMConfig.tiny_for_test(
      ffn_m_mode=ffn_m_mode,
      ffn_act_cap=30.0 if ffn_m_mode == "kronecker" else 0.0,
  )
  model = LoomYAMModel(cfg)
  rng = jax.random.PRNGKey(42)

  bsz = 2
  ids_a = jax.random.randint(rng, (bsz, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  e23_a = jax.random.normal(jax.random.PRNGKey(1), (bsz, cfg.seq_len, cfg.external_engram_dim_23))
  e2_a = jax.random.normal(jax.random.PRNGKey(2), (bsz, cfg.seq_len, cfg.external_engram_dim_2))

  variables = model.init(rng, ids_a, None, e23_a, e2_a)
  # Non-zero W_v23 and W_v2 so ExternalEngramGate is active during causality test!
  params = variables["params"]
  engram_branch = params["trunk"]["ext_engram"]
  engram_branch["w_v23"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(3), engram_branch["w_v23"]["kernel"].shape
  ) * 0.05
  engram_branch["w_v2"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(4), engram_branch["w_v2"]["kernel"].shape
  ) * 0.05

  # Cut inside the 2nd chunk (t = 11) so both intra-chunk and cross-chunk causality are tested.
  cut = cfg.chunk_size + 3
  ids_b = ids_a.at[:, cut:].set((ids_a[:, cut:] + 17) % cfg.vocab_size)
  e23_b = e23_a.at[:, cut:, :].set(e23_a[:, cut:, :] + 2.5)
  e2_b = e2_a.at[:, cut:, :].set(e2_a[:, cut:, :] - 2.5)

  logits_a = model.apply({"params": params}, ids_a, None, e23_a, e2_a)
  logits_b = model.apply({"params": params}, ids_b, None, e23_b, e2_b)

  max_diff_prefix = float(jnp.max(jnp.abs(logits_a[:, :cut, :] - logits_b[:, :cut, :])))
  max_diff_suffix = float(jnp.max(jnp.abs(logits_a[:, cut:, :] - logits_b[:, cut:, :])))

  assert np.isfinite(max_diff_prefix)
  assert max_diff_prefix < 1e-5, f"{ffn_m_mode} causality leak at t < {cut}: {max_diff_prefix}"
  assert max_diff_suffix > 1e-3, f"{ffn_m_mode} suffix should change after mutation"


def test_external_engram_step0_identity_and_grad_flow():
  """Step-0 zero-init gives exact identity under arbitrary Engram inputs, and gradients flow."""
  cfg = LoomYAMConfig.tiny_for_test(ffn_m_mode="fused_full")
  model = LoomYAMModel(cfg)
  rng = jax.random.PRNGKey(7)

  bsz = 2
  ids = jax.random.randint(rng, (bsz, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  targets = jnp.roll(ids, -1, axis=1)
  e23_zero = jnp.zeros((bsz, cfg.seq_len, cfg.external_engram_dim_23), dtype=jnp.float32)
  e2_zero = jnp.zeros((bsz, cfg.seq_len, cfg.external_engram_dim_2), dtype=jnp.float32)
  e23_rand = jax.random.normal(jax.random.PRNGKey(8), e23_zero.shape) * 3.0
  e2_rand = jax.random.normal(jax.random.PRNGKey(9), e2_zero.shape) * 3.0

  params = model.init(rng, ids, None, e23_zero, e2_zero)["params"]

  loss_zero = float(model.apply({"params": params}, ids, targets, e23_zero, e2_zero))
  loss_rand = float(model.apply({"params": params}, ids, targets, e23_rand, e2_rand))
  assert abs(loss_zero - loss_rand) < 1e-6, f"Step-0 identity violated: {loss_zero} vs {loss_rand}"

  def _loss_fn(p):
    return model.apply({"params": p}, ids, targets, e23_rand, e2_rand)

  loss0, grads0 = jax.value_and_grad(_loss_fn)(params)
  assert np.isfinite(float(loss0))
  eg_grads0 = grads0["trunk"]["ext_engram"]
  g_v23_norm = float(jnp.linalg.norm(eg_grads0["w_v23"]["kernel"]))
  g_v2_norm = float(jnp.linalg.norm(eg_grads0["w_v2"]["kernel"]))
  assert np.isfinite(g_v23_norm) and g_v23_norm > 0.0, "w_v23 received zero gradient at step 0"
  assert np.isfinite(g_v2_norm) and g_v2_norm > 0.0, "w_v2 received zero gradient at step 0"

  # Take one SGD step so delta becomes non-zero, then verify delta_to_m & gates get gradients too.
  params1 = jax.tree.map(lambda p, g: p - 1e-2 * g, params, grads0)
  loss1, grads1 = jax.value_and_grad(_loss_fn)(params1)
  assert np.isfinite(float(loss1))
  eg_grads1 = grads1["trunk"]["ext_engram"]
  g_dtm_norm = float(jnp.linalg.norm(eg_grads1["delta_to_m"]["kernel"]))
  assert np.isfinite(g_dtm_norm) and g_dtm_norm > 0.0, "delta_to_m received zero gradient at step 1"


@pytest.mark.parametrize("ffn_m_mode", ["fused_full", "kronecker"])
def test_loom_v2_zero1_train_steps(ffn_m_mode: str):
  """Verify ZeRO-1 init + 2 Muon/AdamW training steps produce finite loss and gradients."""
  cfg = LoomYAMConfig.tiny_for_test(
      ffn_m_mode=ffn_m_mode,
      ffn_act_cap=30.0 if ffn_m_mode == "kronecker" else 0.0,
  )
  train_cfg = TrainConfig(
      batch_size_per_device=2,
      grad_accum_steps=1,
      total_steps=4,
      warmup_steps=1,
      muon_lr=1e-3,
      adamw_lr=1e-3,
  )
  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  state, optimizer, shardings = init_loom_train_state(cfg, train_cfg, mesh)
  counts = count_loom_parameters(state[1])
  assert counts["non_embed"] > 0 and counts["total"] > counts["non_embed"]

  train_step = make_loom_train_step(cfg, train_cfg, optimizer, mesh, shardings)
  rng = jax.random.PRNGKey(123)
  ids = jax.random.randint(rng, (1, 2, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  targets = jnp.roll(ids, -1, axis=-1)

  step, params, opt_state = state
  losses = []
  for _ in range(2):
    step, params, opt_state, metrics = train_step(step, params, opt_state, ids, targets)
    loss_v = float(metrics["loss"])
    gnorm_v = float(metrics["grad_norm"])
    assert np.isfinite(loss_v) and loss_v > 0.0
    assert np.isfinite(gnorm_v) and gnorm_v > 0.0
    losses.append(loss_v)
  assert int(step) == 2


def test_float16_t4_path_loom_and_yam_v1():
  """Verify native float16 (Turing T4 path) runs without scan-carry dtype promotion on v2 & v1."""
  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  train_cfg = TrainConfig(
      batch_size_per_device=2,
      grad_accum_steps=1,
      total_steps=4,
      warmup_steps=1,
      muon_lr=1e-3,
      adamw_lr=1e-3,
  )

  # 1. Loom-YAM v2 in float16 (previously promoted float16 + bfloat16 -> float32 in Mamba-3!)
  lcfg = LoomYAMConfig.tiny_for_test(dtype_str="float16", ffn_m_mode="fused_full")
  assert lcfg.to_mamba_yam_cfg().dtype == jnp.float16
  lstate, lopt, lsh = init_loom_train_state(lcfg, train_cfg, mesh)
  lstep_fn = make_loom_train_step(lcfg, train_cfg, lopt, mesh, lsh)
  ids = jax.random.randint(jax.random.PRNGKey(31), (1, 2, lcfg.seq_len), 0, lcfg.vocab_size, dtype=jnp.int32)
  targets = jnp.roll(ids, -1, axis=-1)
  step, params, opt_state = lstate
  step, params, opt_state, lmetrics = lstep_fn(step, params, opt_state, ids, targets)
  assert np.isfinite(float(lmetrics["loss"])) and float(lmetrics["loss"]) > 0.0
  assert np.isfinite(float(lmetrics["grad_norm"])) and float(lmetrics["grad_norm"]) > 0.0

  # 2. YAM v1 baseline in float16
  vcfg = YAMConfig.tiny_for_test(use_tn_gram=False, dtype_str="float16")
  assert vcfg.dtype == jnp.float16
  vstate, vopt, vsh = init_train_state(vcfg, train_cfg, mesh)
  vstep_fn = make_train_step(vcfg, train_cfg, vopt, mesh, vsh)
  vstep, vparams, vopt_state, vmetrics = vstep_fn(
      vstate.step, vstate.params, vstate.opt_state, ids, targets
  )
  assert np.isfinite(float(vmetrics["loss"])) and float(vmetrics["loss"]) > 0.0
  assert np.isfinite(float(vmetrics["grad_norm"])) and float(vmetrics["grad_norm"]) > 0.0


def test_fp16_production_denom_no_underflow():
  """Prove FP16 loss scaling prevents _chunked_lce_bwd seed underflow at production denom=32768."""
  from yam.model import chunked_linear_cross_entropy

  # Simulate B*T = 32768 scale by placing a large denominator via token_mask (32768 total weight)
  bsz, seq_len, d_model, vocab = 2, 32, 64, 256
  rng = jax.random.PRNGKey(99)
  h_f32 = jax.random.normal(rng, (bsz, seq_len, d_model), dtype=jnp.float32) * 0.5
  w_f32 = jax.random.normal(jax.random.PRNGKey(100), (vocab, d_model), dtype=jnp.float32) * 0.02
  targets = jax.random.randint(jax.random.PRNGKey(101), (bsz, seq_len), 0, vocab, dtype=jnp.int32)
  # Mask sum = 32768.0 (identical scale = 1/32768 to B=16, T=2048), while each active token has weight 1
  # by scaling g_loss directly via 1/512 on 64 tokens -> effective scale = 1/32768 = 3.05e-5!
  loss_scale_fp16 = 1024.0
  prod_factor = jnp.asarray(64.0 / 32768.0, dtype=jnp.float32)

  def _ref_f32(h):
    return chunked_linear_cross_entropy(h, w_f32, targets, chunk_size=8) * prod_factor

  def _scaled_fp16(h):
    return (
        chunked_linear_cross_entropy(h, w_f32, targets, chunk_size=8)
        * prod_factor
        * jnp.asarray(loss_scale_fp16, dtype=jnp.float32)
    )

  g_ref = jax.grad(_ref_f32)(h_f32)
  g_fp16 = jax.grad(_scaled_fp16)(h_f32.astype(jnp.float16)).astype(jnp.float32) / loss_scale_fp16

  rel_err = float(jnp.linalg.norm(g_fp16 - g_ref) / (jnp.linalg.norm(g_ref) + 1e-12))
  assert np.isfinite(rel_err) and rel_err < 2e-2, f"FP16 scaled grad drifted: rel_err={rel_err}"


def test_full_seq_swa_non_divisible_seq_len():
  """full_seq_swa_attention must handle seq_len < W and seq_len % W != 0 cleanly."""
  from yam.attention import full_seq_swa_attention

  cfg = YAMConfig.tiny_for_test(chunk_size=8)
  for seq_len in (5, 13):
    q = jax.random.normal(jax.random.PRNGKey(1), (2, cfg.n_heads, seq_len, cfg.head_dim))
    k = jax.random.normal(jax.random.PRNGKey(2), (2, cfg.n_kv_heads, seq_len, cfg.head_dim))
    v = jax.random.normal(jax.random.PRNGKey(3), (2, cfg.n_kv_heads, seq_len, cfg.head_dim))
    out = full_seq_swa_attention(q, k, v, cfg)
    assert out.shape == q.shape and bool(jnp.all(jnp.isfinite(out)))


def test_loom_v2_weight_shared_vertical_loop():
  """Verify 2-pass weight-shared loop `(0, 1, 2, 1, 2)`: ~0 extra params, strict causality, finite grads."""
  # 1. Confirm small_150m physical vs effective depth & zero extra block weights
  base_150m = LoomYAMConfig.small_150m()
  loop_150m = LoomYAMConfig.small_150m(trunk_block_schedule=(0, 1, 2, 1, 2))
  assert loop_150m.n_layers == 12 and loop_150m.n_exec_layers == 18
  dummy_150 = jnp.zeros((1, base_150m.seq_len), dtype=jnp.int32)
  p_base = count_loom_parameters(jax.eval_shape(LoomYAMModel(base_150m).init, jax.random.PRNGKey(0), dummy_150)["params"])
  p_loop = count_loom_parameters(jax.eval_shape(LoomYAMModel(loop_150m).init, jax.random.PRNGKey(0), dummy_150)["params"])
  # Only extra params are the extra TPA A_K/A_V routing rows (~65.5k params vs ~65.5M!)
  assert abs(p_loop["non_embed"] - p_base["non_embed"]) < 100_000

  # Incomplete trunk_block_schedule coverage must fail fast (no dead/unexecuted blocks)
  import pytest
  with pytest.raises(ValueError, match="visit every physical write block"):
    LoomYAMConfig.tiny_for_test(n_layers=8, n_blocks=4, trunk_block_schedule=(0, 1))

  # Effective looped external_engram_layer in [n_write_layers, n_exec_write_layers) must create ext_engram
  loop_ext_cfg = LoomYAMConfig.tiny_for_test(
      n_layers=8,
      n_blocks=4,
      trunk_block_schedule=(0, 1, 2, 1, 2),  # n_write_layers=6, n_exec_write_layers=10
      use_external_engram=True,
      external_engram_layer=7,
  )
  loop_ext_shapes = jax.eval_shape(
      LoomYAMModel(loop_ext_cfg).init, jax.random.PRNGKey(0), jnp.zeros((1, loop_ext_cfg.seq_len), dtype=jnp.int32)
  )["params"]
  assert "ext_engram" in loop_ext_shapes["trunk"]

  # 2. Tiny 4-block (0=Prelude, 1-2=Shared Core x2, 3=Coda) causality + training step
  cfg = LoomYAMConfig.tiny_for_test(
      n_layers=8,
      n_blocks=4,
      trunk_block_schedule=(0, 1, 2, 1, 2),
      ffn_m_mode="fused_full",
  )
  assert cfg.n_layers == 8 and cfg.n_exec_layers == 12
  model = LoomYAMModel(cfg)
  rng = jax.random.PRNGKey(55)
  ids_a = jax.random.randint(rng, (2, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  params = model.init(rng, ids_a)["params"]

  cut = cfg.chunk_size + 3
  ids_b = ids_a.at[:, cut:].set((ids_a[:, cut:] + 11) % cfg.vocab_size)
  logits_a = model.apply({"params": params}, ids_a)
  logits_b = model.apply({"params": params}, ids_b)
  assert float(jnp.max(jnp.abs(logits_a[:, :cut, :] - logits_b[:, :cut, :]))) < 1e-5
  assert float(jnp.max(jnp.abs(logits_a[:, cut:, :] - logits_b[:, cut:, :]))) > 1e-3

  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  tcfg = TrainConfig(batch_size_per_device=2, grad_accum_steps=1, total_steps=4, warmup_steps=1)
  state, opt, sh = init_loom_train_state(cfg, tcfg, mesh)
  step_fn = make_loom_train_step(cfg, tcfg, opt, mesh, sh)
  targets = jnp.roll(ids_a, -1, axis=-1)
  step, params, opt_state, metrics = step_fn(state[0], state[1], state[2], ids_a[None, ...], targets[None, ...])
  assert int(step) == 1
  assert np.isfinite(float(metrics["loss"])) and float(metrics["loss"]) > 0.0
  assert np.isfinite(float(metrics["grad_norm"])) and float(metrics["grad_norm"]) > 0.0


def test_loom_v2_bench_notebook_standalone_execution(tmp_path: Path):
  """Parse and execute the self-contained Loom-YAM v2 benchmark notebook in QUICK_TINY_TEST mode."""
  assert LOOM_V2_NOTEBOOK.exists(), f"Missing generated notebook: {LOOM_V2_NOTEBOOK}"
  nb = json.loads(LOOM_V2_NOTEBOOK.read_text(encoding="utf-8"))
  code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
  assert len(code_cells) >= 8

  for idx, src in enumerate(code_cells):
    for line in src.splitlines():
      stripped = line.strip()
      assert not stripped.startswith("from yam"), f"Cell {idx} imports yam: {stripped}"
      assert not stripped.startswith("import yam"), f"Cell {idx} imports yam: {stripped}"

  ns: dict = {}
  for idx, src in enumerate(code_cells):
    if "QUICK_TINY_TEST =" in src:
      src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
      src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
      src = src.replace('OUT_DIR = "/kaggle/working/loom_v2_bench"', f'OUT_DIR = "{tmp_path}"')
    exec(compile(src, f"<loom_v2_nb_cell_{idx}>", "exec"), ns)

  results = ns.get("bench_results")
  assert isinstance(results, list) and len(results) == 3, f"Expected 3 tiny results, got {results}"
  expected_names = {"yam_v1_baseline", "loom_v2_dk16_fused", "loom_v2_dk16_kron"}
  assert {r["name"] for r in results} == expected_names
  for r in results:
    assert r["status"] == "ok", f"Case {r['name']} failed: {r}"
    assert np.isfinite(r["step1_loss"]) and r["step1_loss"] > 0.0
    assert np.isfinite(r["steady_tok_s"]) and r["steady_tok_s"] > 0.0
  report_path = tmp_path / "loom_v2_bench_results.json"
  assert report_path.exists()
  report = json.loads(report_path.read_text(encoding="utf-8"))
  assert len(report["cases"]) == 3


def test_loom_v2_donor_inputs_train_step():
  """Verify donor_embed_dim residual adapter, use_donor_inputs=True step, and LoomYAMConfig arch_signature."""
  from yam.checkpoint import arch_signature, compare_arch_signatures

  cfg = LoomYAMConfig.tiny_for_test(
      n_layers=8,
      n_blocks=4,
      trunk_block_schedule=(0, 1, 2, 1, 2),
      donor_embed_dim=16,
      use_external_engram=True,
      external_engram_dim_23=64,
      external_engram_dim_2=32,
      tie_embeddings=False,
  )
  # Check checkpoint arch_signature isolates trunk_block_schedule specifically
  sig_a = arch_signature(cfg)
  cfg_same_unlooped = LoomYAMConfig(**{**cfg.__dict__, "trunk_block_schedule": ()})
  sig_b = arch_signature(cfg_same_unlooped)
  assert sig_a["arch"] == "loom_yam_v2"
  assert sig_a["trunk_block_schedule"] == [0, 1, 2, 1, 2]
  diffs = compare_arch_signatures(sig_a, sig_b)
  assert len(diffs) == 1 and diffs[0].startswith("trunk_block_schedule"), f"Unexpected sig diffs: {diffs}"

  model = LoomYAMModel(cfg)
  rng = jax.random.PRNGKey(19)
  ids = jax.random.randint(rng, (2, cfg.seq_len), 0, cfg.vocab_size, dtype=jnp.int32)
  params = model.init(rng, ids)["params"]

  # Untied count_loom_parameters excludes both embed and lm_head from non_embed
  p_counts = count_loom_parameters(params)
  assert "lm_head" in p_counts and p_counts["lm_head"] == cfg.vocab_size * cfg.d_model
  assert p_counts["non_embed"] == p_counts["total"] - p_counts["embed"] - p_counts["lm_head"]

  # Zero-init step-0 identity for donor_embed_proj & ext_engram
  de = jax.random.normal(jax.random.PRNGKey(20), (2, cfg.seq_len, cfg.donor_embed_dim))
  e23 = jax.random.normal(jax.random.PRNGKey(21), (2, cfg.seq_len, cfg.external_engram_dim_23))
  e2_prefix = e23[..., : cfg.external_engram_dim_2]
  logits_no_donor = model.apply({"params": params}, ids)
  logits_with_donor = model.apply({"params": params}, ids, engram_23=e23, engram_2=None, donor_embeds=de)
  assert float(jnp.max(jnp.abs(logits_no_donor - logits_with_donor))) < 1e-5

  # Full ZeRO-1 donor-input training step (7 args; engram_2 sliced on device from engram_23)
  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  tcfg = TrainConfig(batch_size_per_device=2, grad_accum_steps=1, total_steps=4, warmup_steps=1)
  state, opt, sh = init_loom_train_state(cfg, tcfg, mesh)
  step_fn = make_loom_train_step(cfg, tcfg, opt, mesh, sh, use_donor_inputs=True)
  targets = jnp.roll(ids, -1, axis=-1)
  step, new_params, _, metrics = step_fn(
      state[0],
      state[1],
      state[2],
      ids[None, ...],
      targets[None, ...],
      de.astype(jnp.float16)[None, ...],
      e23.astype(jnp.float16)[None, ...],
  )
  assert int(step) == 1
  assert np.isfinite(float(metrics["loss"])) and float(metrics["loss"]) > 0.0
  assert float(jnp.max(jnp.abs(new_params["donor_embed_proj"]["kernel"]))) > 0.0

  # Verify on-device engram_2 auto-slicing matches explicit e23[..., :dim_2] with trained non-zero weights
  logits_auto = model.apply({"params": new_params}, ids, engram_23=e23, engram_2=None, donor_embeds=de)
  logits_explicit = model.apply({"params": new_params}, ids, engram_23=e23, engram_2=e2_prefix, donor_embeds=de)
  assert float(jnp.max(jnp.abs(logits_auto - logits_explicit))) == 0.0


def test_loom_v2_cpu_prep_and_train_notebooks_end_to_end(tmp_path: Path):
  """Full standalone handoff: Notebook 1 (CPU Prep) -> manifest/INT4/.bin -> Notebook 2 (2-pass Looped Train)."""
  import sys

  repo_root = Path(__file__).resolve().parent.parent
  prep_nb_path = repo_root / "notebooks" / "yam_loom_v2_cpu_prep_kaggle.ipynb"
  train_nb_path = repo_root / "notebooks" / "yam_loom_v2_train_kaggle_tpu_v5e8.ipynb"
  assert prep_nb_path.exists() and train_nb_path.exists()

  donor_out = tmp_path / "qwen4_donor_tiny"
  tmp_cache = tmp_path / "shard_cache"
  ckpt_out = tmp_path / "ckpts"

  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != repo_root.resolve()]
  try:
    # 1. Execute Notebook 1 (CPU Prep) standalone in QUICK_TINY_TEST mode
    prep_nb = json.loads(prep_nb_path.read_text(encoding="utf-8"))
    prep_cells = ["".join(c["source"]) for c in prep_nb["cells"] if c["cell_type"] == "code"]
    for idx, src in enumerate(prep_cells):
      assert "from yam" not in src and "import yam" not in src, f"Prep cell {idx} imports yam!"

    ns_prep: dict = {"__name__": "__main__"}
    for idx, src in enumerate(prep_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src = src.replace('OUT_DIR = "/kaggle/working/qwen4_donor_16k"', f'OUT_DIR = "{donor_out}"')
        src = src.replace('TEMP_SHARD_DIR = "/tmp/qwen4_shard_cache"', f'TEMP_SHARD_DIR = "{tmp_cache}"')
      exec(compile(src, f"{prep_nb_path.name}#cell_{idx}", "exec"), ns_prep, ns_prep)

    manifest_path = donor_out / "qwen4_donor_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["engram_int4"] is not None
    assert manifest["donor_embed"] is not None
    assert manifest["lm_head_init"] is not None
    assert manifest["pretokenized"]["train"]["n_tokens"] == 8192
    assert manifest["pretokenized"]["val"]["n_tokens"] == 1024

    # 2. Execute Notebook 2 (2-Pass Looped TPU Training) pointed at Notebook 1's output!
    train_nb = json.loads(train_nb_path.read_text(encoding="utf-8"))
    train_cells = ["".join(c["source"]) for c in train_nb["cells"] if c["cell_type"] == "code"]
    for idx, src in enumerate(train_cells):
      assert "from yam" not in src and "import yam" not in src, f"Train cell {idx} imports yam!"

    ns_train: dict = {"__name__": "__main__"}
    for idx, src in enumerate(train_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src = src.replace(
            'DONOR_SEARCH_DIRS = (\n    "/kaggle/input",\n    "/kaggle/working/qwen4_donor_16k",\n)',
            f'DONOR_SEARCH_DIRS = ("{donor_out}",)',
        )
        src = src.replace(
            'CKPT_DIR = "/kaggle/working/checkpoints/loom_v2_loop2_16k"',
            f'CKPT_DIR = "{ckpt_out}"',
        )
        src = src.replace("TOTAL_STEPS = 3", "TOTAL_STEPS = 2")
      exec(compile(src, f"{train_nb_path.name}#cell_{idx}", "exec"), ns_train, ns_train)

    assert ns_train["ACTIVE_DATA_MODE"] == "pretokenized"
    assert ns_train["_use_donor_inputs"] is True
    assert ns_train["model_cfg"].resolved_trunk_schedule == (0, 1, 2, 1, 2)
    assert ns_train["model_cfg"].vocab_size == manifest["small_vocab_size"]
    assert ns_train["model_cfg"].donor_embed_dim == 32
    assert len(ns_train["history"]["loss"]) == 2
    assert all(np.isfinite(v) and v > 0 for v in ns_train["history"]["loss"])
    assert len(ns_train["history"]["val_loss"]) >= 1
    assert all(np.isfinite(v) and v > 0 for v in ns_train["history"]["val_loss"])
    assert len(ns_train["generated_samples"]) == 2
    assert all(len(s["token_ids"]) > 1 for s in ns_train["generated_samples"])
  finally:
    sys.path = old_sys_path


def test_loom_v2_probe_notebook_end_to_end(tmp_path: Path):
  """Full standalone execution of Notebook 3 (Step-5 Dual-Stream Similarity & Exact BPB Probe)."""
  import sys
  import flax
  from yam.checkpoint import save_checkpoint

  repo_root = Path(__file__).resolve().parent.parent
  prep_nb_path = repo_root / "notebooks" / "yam_loom_v2_cpu_prep_kaggle.ipynb"
  probe_nb_path = repo_root / "notebooks" / "yam_loom_v2_probe_kaggle.ipynb"
  assert prep_nb_path.exists() and probe_nb_path.exists()

  kaggle_input = tmp_path / "kaggle_input"
  # Simulate deep Kaggle dataset mounts (depth 5 for donor, depth 6 for checkpoint!)
  donor_out = kaggle_input / "datasets" / "alice" / "qwen4-donor-16k" / "artifacts" / "v1"
  tmp_cache = tmp_path / "shard_cache"
  ckpt_out = kaggle_input / "datasets" / "alice" / "yam2small96m-base" / "checkpoints" / "loom_v2_loop2_16k"
  probe_out = tmp_path / "probe_out"

  # 1. Build a real synthetic Qwen4 donor bundle via Notebook 1 (CPU Prep)
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != repo_root.resolve()]
  try:
    prep_nb = json.loads(prep_nb_path.read_text(encoding="utf-8"))
    prep_cells = ["".join(c["source"]) for c in prep_nb["cells"] if c["cell_type"] == "code"]
    ns_prep: dict = {"__name__": "__main__"}
    for idx, src in enumerate(prep_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src = src.replace('OUT_DIR = "/kaggle/working/qwen4_donor_16k"', f'OUT_DIR = "{donor_out}"')
        src = src.replace('TEMP_SHARD_DIR = "/tmp/qwen4_shard_cache"', f'TEMP_SHARD_DIR = "{tmp_cache}"')
        src += "\nPRETOKENIZE_CORPUS = False\n"
      exec(compile(src, f"{prep_nb_path.name}#cell_{idx}", "exec"), ns_prep, ns_prep)
  finally:
    sys.path = old_sys_path

  manifest = json.loads((donor_out / "qwen4_donor_manifest.json").read_text(encoding="utf-8"))
  eg_meta = manifest["engram_int4"]
  eg_dim_23 = int(eg_meta["n_heads"]) * int(eg_meta["head_dim"])
  eg_dim_2 = int(eg_meta["heads_per_ngram"]) * int(eg_meta["head_dim"])
  de_dim = int(manifest["donor_embed"]["shape"][1])

  # 2. Initialize ZeRO-1 train state, activate zero-init donor/engram adapters, and save real Orbax checkpoint
  cfg = LoomYAMConfig(
      vocab_size=int(manifest["small_vocab_size"]),
      seq_len=32,
      chunk_size=8,
      d_model=64,
      n_layers=12,
      n_blocks=4,
      drop_last_block_from_kv=True,
      trunk_block_schedule=(0, 1, 2, 1, 2),
      loom_d_k=16,
      loom_ctrl_rank=32,
      use_mamba3_first_layer=True,
      mamba3_d_state=16,
      mamba3_headdim=16,
      mamba3_chunk_size=4,
      n_heads=4,
      n_kv_heads=2,
      head_dim=16,
      d_ff=128,
      tpa_rank_k=4,
      tpa_rank_v=4,
      use_external_engram=True,
      external_engram_layer=2,
      external_engram_dim_23=eg_dim_23,
      external_engram_dim_2=eg_dim_2,
      donor_embed_dim=de_dim,
      tie_embeddings=False,
      dtype_str="float32",
  )
  mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
  tcfg = TrainConfig(batch_size_per_device=2, grad_accum_steps=1, total_steps=4, warmup_steps=1)
  state, _, _ = init_loom_train_state(cfg, tcfg, mesh)
  trained_params = flax.core.unfreeze(state[1])
  trained_params["donor_embed_proj"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(100), trained_params["donor_embed_proj"]["kernel"].shape, dtype=jnp.float32
  ) * 0.05
  trained_params["trunk"]["ext_engram"]["w_v23"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(101), trained_params["trunk"]["ext_engram"]["w_v23"]["kernel"].shape, dtype=jnp.float32
  ) * 0.05
  trained_params["trunk"]["ext_engram"]["w_v2"]["kernel"] = jax.random.normal(
      jax.random.PRNGKey(102), trained_params["trunk"]["ext_engram"]["w_v2"]["kernel"].shape, dtype=jnp.float32
  ) * 0.05
  save_checkpoint(ckpt_out, 3, trained_params, state[2], model_cfg=cfg)

  # 3. Execute Notebook 3 (Probe & BPB) standalone pointed ONLY at top-level `kaggle_input`!
  # Use PROBE_SEQS_PER_DOMAIN = 2 so the probe sees both full-length and right-padded docs (with all-pad trailing chunks!)
  probe_nb = json.loads(probe_nb_path.read_text(encoding="utf-8"))
  probe_cells = ["".join(c["source"]) for c in probe_nb["cells"] if c["cell_type"] == "code"]
  for idx, src in enumerate(probe_cells):
    assert "from yam" not in src and "import yam" not in src, f"Probe cell {idx} imports yam!"

  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != repo_root.resolve()]
  try:
    ns_probe: dict = {"__name__": "__main__"}
    for idx, src in enumerate(probe_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src += (
            f'\nDONOR_SEARCH_DIRS = ("{kaggle_input}",)\n'
            f'CKPT_SEARCH_DIRS = ("{kaggle_input}",)\n'
            f'OUT_DIR = "{probe_out}"\n'
            "PROBE_SEQS_PER_DOMAIN = 2\n"
            "ALLOW_RANDOM_INIT_FALLBACK = False\n"
        )
      exec(compile(src, f"{probe_nb_path.name}#cell_{idx}", "exec"), ns_probe, ns_probe)
  finally:
    sys.path = old_sys_path

  # Verify unmounted-donor fallback widths on an empty bundle
  empty_bundle = ns_probe["DonorArtifactBundle"]()
  empty_bundle.fallback_donor_dim = cfg.donor_embed_dim
  empty_bundle.fallback_engram_dim = cfg.external_engram_dim_23
  z_u = np.zeros((2, cfg.seq_len), dtype=np.int32)
  fb_de, fb_e23 = empty_bundle.gather_donor_tensors(z_u, z_u, z_u, True, True)
  assert fb_de.shape == (2, cfg.seq_len, cfg.donor_embed_dim)
  assert fb_e23.shape == (2, cfg.seq_len, cfg.external_engram_dim_23)

  # Verify donor_embed_fp16 vs donor_vocab_size consistency guard raises on truncated embeds
  bad_donor_dir = tmp_path / "bad_donor"
  bad_donor_dir.mkdir()
  np.save(bad_donor_dir / "donor_embed_fp16.npy", np.zeros((4, de_dim), dtype=np.float16))
  (bad_donor_dir / "qwen4_donor_manifest.json").write_text(
      json.dumps({"donor_vocab_size": 512, "donor_embed": {"file": "donor_embed_fp16.npy"}}),
      encoding="utf-8",
  )
  with pytest.raises(ValueError, match="donor_embed_fp16 rows"):
    ns_probe["DonorArtifactBundle"].discover([bad_donor_dir])

  # Verify unlooped schedule labels trunk blocks as "trunk" (never "loop_pass1")
  unlooped_cfg = ns_probe["LoomYAMConfig"](
      vocab_size=cfg.vocab_size, seq_len=32, chunk_size=8, d_model=64,
      n_layers=12, n_blocks=4, drop_last_block_from_kv=True, trunk_block_schedule=(),
      loom_d_k=16, loom_ctrl_rank=32, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=128,
      mamba3_d_state=16, mamba3_headdim=16, mamba3_chunk_size=4,
  )
  unlooped_cat = ns_probe["_build_layer_catalog"](unlooped_cfg)
  assert all(c["stage"] == "trunk" for c in unlooped_cat[:9])
  assert all(c["stage"] == "coda" for c in unlooped_cat[9:])

  # Verify strict JSON sanitization removes bare NaN/Inf
  sanitized_str = json.dumps(
      ns_probe["_sanitize_json"]({"a": float("nan"), "b": [float("inf"), 1.5]}),
      allow_nan=False,
  )
  assert json.loads(sanitized_str) == {"a": None, "b": [None, 1.5]}

  # Verify right-padding was genuinely exercised (doc 0 full, doc 1 short -> trailing all-pad chunks!)
  for sp in ns_probe["eval_splits"].values():
    assert sp.valid_mask[0].all()
    assert not sp.valid_mask[1, 16:].any()

  import importlib.util

  report_path = probe_out / "loom_v2_probe_report.json"
  plot_path = probe_out / "loom_v2_probe_dashboard.png"
  assert report_path.is_file()
  if importlib.util.find_spec("matplotlib") is not None:
    assert plot_path.is_file()

  raw_report_txt = report_path.read_text(encoding="utf-8")
  assert "NaN" not in raw_report_txt and "Infinity" not in raw_report_txt
  report = json.loads(raw_report_txt)
  assert report["restored_step"] == 3
  assert np.any(ns_probe["token_byte_lens"] > 1)

  # All 5 single-doc BPB ablation modes finite & positive, with active counterfactual deltas
  abl = report["heldout_bpb_ablations"]
  for mode in ("full_2pass", "skip_pass2_1pass", "no_engram", "no_donor_embed", "swa_only_no_global_kv"):
    bpb_val = abl[mode]["macro"]["bpb_all"]
    assert np.isfinite(bpb_val) and bpb_val > 0.0
  assert abl["full_2pass"]["macro"]["bpb_all"] != abl["skip_pass2_1pass"]["macro"]["bpb_all"]
  assert abl["full_2pass"]["macro"]["bpb_all"] != abl["no_engram"]["macro"]["bpb_all"]
  assert abl["full_2pass"]["macro"]["bpb_all"] != abl["no_donor_embed"]["macro"]["bpb_all"]
  # Exact masking invariant for swa_only_no_global_kv: <W is identical (no global KV exists yet), >=W strictly differs!
  assert abs(abl["full_2pass"]["macro"]["bpb_lt_w"] - abl["swa_only_no_global_kv"]["macro"]["bpb_lt_w"]) < 1e-6
  assert abl["full_2pass"]["macro"]["bpb_ge_w"] != abl["swa_only_no_global_kv"]["macro"]["bpb_ge_w"]
  assert abl["full_2pass"]["macro"]["bpb_all"] != abl["swa_only_no_global_kv"]["macro"]["bpb_all"]

  # Matched long-doc cohort check (1 of 2 docs reaches far_cut = 16)
  for d_info in abl["full_2pass"]["domains"].values():
    assert d_info["n_docs"] == 2 and d_info["n_far_docs"] == 1
    assert np.isfinite(d_info["bpb_lt_w_matched"]) and np.isfinite(d_info["bpb_far"])

  # Step-5 dual-stream closure, 18x18 / 36x36 cosine matrices, 6 looped pairs, and 100%-summing MRead attribution
  assert len(report["loop_pairs"]) == 6
  s5 = report["step5_similarity"]
  assert s5["max_rel_x_closure_err"] < 1e-3
  assert s5["max_rel_M_closure_err"] < 1e-3
  assert abs(sum(s5["x_final_share"]) - 1.0) < 1e-3
  assert abs(sum(s5["M_trunk_share"]) - 1.0) < 1e-3
  assert abs(sum(s5["M_final_share"]) - 1.0) < 1e-3

  cos_dx = np.asarray(s5["cos_dx_layer_18x18"])
  cos_dM = np.asarray(s5["cos_dM_layer_18x18"])
  assert cos_dx.shape == (18, 18) and np.allclose(np.diag(cos_dx), 1.0, atol=1e-4)
  assert cos_dM.shape == (18, 18) and np.allclose(np.diag(cos_dM), 1.0, atol=1e-4)
  assert np.asarray(s5["cos_dx_sub_36x36"]).shape == (36, 36)
  assert np.asarray(s5["cos_dM_sub_36x36"]).shape == (36, 36)

  mread_rows = np.asarray(s5["mread_attr_full"])
  assert np.allclose(np.sum(mread_rows, axis=1), 1.0, atol=1e-3)
  # Final macro Logit-Lens BPB must match full_2pass macro BPB identically (same 2 seqs/domain!)
  assert len(s5["logit_lens_bpb"]) == 20
  assert all(np.isfinite(v) and v > 0.0 for v in s5["logit_lens_bpb"])
  assert abs(s5["logit_lens_bpb"][-1] - abl["full_2pass"]["macro"]["bpb_all"]) < 1e-4
  assert all(np.isfinite(v) and v > 0.0 for v in s5["dyn_over_stat_ports"])
  assert np.all(np.isfinite(np.asarray(s5["rope_vs_nope_rms"])))

  # 3b. Verify sequential memmap streaming gather matches direct indexing on BOTH raw binary & .npy memmaps (offset>0)
  seq_gather = ns_probe["_sequential_gather_rows"]
  raw_mm_path = tmp_path / "test_raw_stream.bin"
  raw_data = np.arange(64 * 16, dtype=np.uint8).reshape(64, 16)
  raw_data.tofile(raw_mm_path)
  raw_mm = np.memmap(raw_mm_path, dtype=np.uint8, mode="r", shape=(64, 16))
  q_rows = np.array([0, 3, 17, 18, 41, 63], dtype=np.int64)
  assert np.array_equal(seq_gather(raw_mm, q_rows, chunk_bytes=128), raw_data[q_rows])

  npy_mm_path = tmp_path / "test_npy_stream.npy"
  npy_data = np.linspace(-2.0, 2.0, 64 * 8, dtype=np.float16).reshape(64, 8)
  np.save(npy_mm_path, npy_data)
  npy_mm = np.load(npy_mm_path, mmap_mode="r")
  assert npy_mm.offset > 0
  assert np.array_equal(seq_gather(npy_mm, q_rows, chunk_bytes=128), npy_data[q_rows])

  # Verify pre-gathered cached donor tensors match on-the-fly gather_donor_tensors bit-for-bit
  sp0 = next(iter(ns_probe["eval_splits"].values()))
  de_ref, e23_ref = ns_probe["donor_bundle"].gather_donor_tensors(
      sp0.u2, sp0.u1, sp0.u0, want_donor_embed=True, want_engram=True
  )
  assert np.array_equal(sp0.donor_embeds, de_ref)
  assert np.array_equal(sp0.engram_23, e23_ref)

  # Verify early-exit on trailing all-pad chunks matches full-chunk eval on valid positions
  nll_full_short = ns_probe["run_chunked_forward_eval"](
      sp0.input_ids[1:2], sp0.targets[1:2], sp0.donor_embeds[1:2], sp0.engram_23[1:2],
      mode="full_2pass", valid_mask_np=None,
  )
  nll_early_short = ns_probe["run_chunked_forward_eval"](
      sp0.input_ids[1:2], sp0.targets[1:2], sp0.donor_embeds[1:2], sp0.engram_23[1:2],
      mode="full_2pass", valid_mask_np=sp0.valid_mask[1:2],
  )
  vm_short = sp0.valid_mask[1:2]
  assert np.allclose(nll_early_short[vm_short], nll_full_short[vm_short], atol=1e-6)
  assert np.all(nll_early_short[:, 16:] == 0.0)

  # 4. Also verify bfloat16 probe mode passes the relative closure assertion cleanly
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != repo_root.resolve()]
  try:
    ns_bf16: dict = {"__name__": "__main__"}
    bf16_out = tmp_path / "probe_out_bf16"
    for idx, src in enumerate(probe_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src += (
            f'\nDONOR_SEARCH_DIRS = ("{kaggle_input}",)\n'
            f'CKPT_SEARCH_DIRS = ("{kaggle_input}",)\n'
            f'OUT_DIR = "{bf16_out}"\n'
            'PROBE_DTYPE = "bfloat16"\n'
            "EVAL_SEQS_PER_DOMAIN = 1\n"
            "PROBE_SEQS_PER_DOMAIN = 1\n"
            "EVAL_BATCH_SIZE = 1\n"
            "ALLOW_RANDOM_INIT_FALLBACK = False\n"
        )
      if "ABLATION_MODES = [" in src:
        # Run only `full_2pass` in the bf16 smoke pass to keep CPU test runtime fast
        src = src.replace(
            'ABLATION_MODES = [\n    "full_2pass",\n    "skip_pass2_1pass",\n    "no_engram",\n    "no_donor_embed",\n    "swa_only_no_global_kv",\n]',
            'ABLATION_MODES = ["full_2pass"]',
        )
      if "# CELL 11:" in src:
        # Skip Cell 11 summary (which expects all 5 ablation keys) since we only ran full_2pass here
        continue
      exec(compile(src, f"{probe_nb_path.name}#bf16_cell_{idx}", "exec"), ns_bf16, ns_bf16)
  finally:
    sys.path = old_sys_path

  assert ns_bf16["ACTIVE_DTYPE"] == "bfloat16"
  assert ns_bf16["probe_stats"]["max_rel_x_closure_err"] < 2e-2
  assert ns_bf16["probe_stats"]["max_rel_M_closure_err"] < 2e-2


def test_loom_v2_causal_depth_probe_notebook_end_to_end(tmp_path):
  """Execute `yam_loom_v2_causal_depth_probe_kaggle.ipynb` standalone end-to-end on tiny preset."""
  import json
  import sys
  from pathlib import Path

  repo_root = Path(__file__).resolve().parent.parent
  nb_path = repo_root / "notebooks" / "yam_loom_v2_causal_depth_probe_kaggle.ipynb"
  assert nb_path.exists(), f"Missing generated causal depth probe notebook at {nb_path}"

  nb = json.loads(nb_path.read_text(encoding="utf-8"))
  code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
  assert len(code_cells) == 10
  for idx, src in enumerate(code_cells):
    assert "from yam" not in src and "import yam" not in src, f"Cell {idx} imports yam!"

  out_dir = tmp_path / "causal_depth_out"
  old_sys_path = list(sys.path)
  sys.path = [p for p in sys.path if Path(p or ".").resolve() != repo_root.resolve()]
  try:
    ns: dict = {"__name__": "__main__"}
    for idx, src in enumerate(code_cells):
      if idx == 0:
        src = src.replace("QUICK_TINY_TEST = False", "QUICK_TINY_TEST = True")
        src = src.replace("AUTO_INSTALL_DEPS = True", "AUTO_INSTALL_DEPS = False")
        src += (
            f'\nDONOR_SEARCH_DIRS = ("{tmp_path / "empty_donor"}",)\n'
            f'CKPT_SEARCH_DIRS = ("{tmp_path / "empty_ckpt"}",)\n'
            f'OUT_DIR = "{out_dir}"\n'
            "RUN_PER_BLOCK_SPLIT_STREAMS = False\n"
            "RUN_PER_BLOCK_SWAPS = False\n"
        )
      exec(compile(src, f"{nb_path.name}#cell_{idx}", "exec"), ns, ns)
  finally:
    sys.path = old_sys_path

  # Verify exact parity against LoomYAMModel.apply for both dynamic parallel and swap kernels
  assert ns["_par_diff"] <= 5e-4, f"Parallel identity parity drift: {ns['_par_diff']}"
  assert ns["_swp_diff"] <= 5e-4, f"Swap identity parity drift: {ns['_swp_diff']}"

  res = ns["causal_results"]
  base_bpb = res["baseline"]["macro"]["bpb_all"]
  assert np.isfinite(base_bpb) and base_bpb > 0.0
  for k in (
      "all_a01_par_M", "all_a01_par_x", "all_a01_par_both",
      "all_ma0_par_M", "all_ma0_par_x", "all_ma0_par_both",
      "all_a01_swap", "blk0_a01_par_both", "blk5_ma0_par_both",
  ):
    assert k in res, f"Missing intervention mode {k}"
    assert np.isfinite(res[k]["macro"]["bpb_all"])

  # Verify interventions are genuine non-no-op counterfactuals on non-trivial weights
  assert abs(res["all_a01_par_both"]["macro"]["bpb_all"] - base_bpb) > 1e-6
  assert abs(res["all_ma0_par_both"]["macro"]["bpb_all"] - base_bpb) > 1e-6
  assert abs(res["all_a01_swap"]["macro"]["bpb_all"] - base_bpb) > 1e-6

  # Verify state rotation & exported artifacts
  assert len(ns["state_rot_cos_x"]) == 18
  assert len(ns["state_rot_cos_m"]) == 18
  assert np.all((ns["state_rot_cos_x"] >= -1.0001) & (ns["state_rot_cos_x"] <= 1.0001))
  assert np.all((ns["state_rot_cos_m"] >= -1.0001) & (ns["state_rot_cos_m"] <= 1.0001))
  import importlib.util
  if importlib.util.find_spec("matplotlib") is not None:
    assert (out_dir / "loom_v2_causal_depth_dashboard.png").exists()
  report = json.loads((out_dir / "loom_v2_causal_depth_report.json").read_text(encoding="utf-8"))
  assert report["parity_check"]["parallel_id_max_abs_diff"] <= 5e-4
  assert report["parity_check"]["swap_id_max_abs_diff"] <= 5e-4


def test_loompythia_causal_depth_probe_notebook_structure():
  """Validate standalone PyTorch LoomPythia-2.8B causal depth probe notebook syntax & keys."""
  import ast
  import json
  from pathlib import Path

  repo_root = Path(__file__).resolve().parent.parent
  nb_path = repo_root / "notebooks" / "loompythia_causal_depth_probe_kaggle.ipynb"
  assert nb_path.exists(), f"Missing generated LoomPythia probe notebook at {nb_path}"

  nb = json.loads(nb_path.read_text(encoding="utf-8"))
  code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
  assert len(code_cells) == 5
  for idx, src in enumerate(code_cells):
    ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")
    assert "from yam" not in src and "import yam" not in src

  cfg_src = code_cells[0]
  for key in (
      'BASE_MODEL_ID = "Caiyun-AI/LoomPythia-2.8B"',
      'SPLICE_MODEL_ID = "YichengXia/LoomPythia-2.8B-Splice"',
      "COMPARE_SPLICE = True",
      "EVAL_SEQS_PER_DOMAIN",
      "STEP5_SEQS_PER_DOMAIN",
      "RUN_PER_PAIR_SWEEP",
  ):
    assert key in cfg_src, f"Missing {key!r} in LoomPythia probe Cell 1"

  eng_src = code_cells[2]
  for sym in (
      "def forward_base_loompythia_intervention",
      "def forward_splice_loompythia_intervention",
      "def run_base_step5_geometry",
      "def build_causal_suite",
      "def evaluate_loompythia_suite",
  ):
    assert sym in eng_src, f"Missing {sym!r} in LoomPythia probe Cell 3"




