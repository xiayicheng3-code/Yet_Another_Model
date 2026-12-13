"""Tests for quota-aware session guards and safe multi-dataset Orbax checkpoint discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import time

import jax
import jax.numpy as jnp
import pytest

from yam.checkpoint import (
    CKPT_META_FILENAME,
    arch_signature,
    compute_effective_session_minutes,
    discover_checkpoints,
    is_valid_orbax_ckpt_dir,
    prune_old_checkpoints,
    resolve_resume_checkpoint,
    restore_checkpoint,
    restore_selected_checkpoint,
    save_checkpoint,
    should_stop_for_session_limit,
)
from yam.config import TrainConfig, YAMConfig
from yam.train import init_train_state, make_data_mesh


def test_quota_aware_session_minutes_cases():
  # 1. Third run of the week: 4.5h remaining, 1h safety margin -> 3.5h = 210 min (< 480 min cap)
  eff, reason = compute_effective_session_minutes(
      max_session_minutes=480.0,
      remaining_quota_hours=4.5,
      quota_safety_margin_hours=1.0,
  )
  assert eff == pytest.approx(210.0)
  assert "weekly TPU quota" in reason

  # 2. First run of the week: 20h remaining, 1h margin -> capped by 8h (480 min) session limit
  eff, reason = compute_effective_session_minutes(
      max_session_minutes=480.0,
      remaining_quota_hours=20.0,
      quota_safety_margin_hours=1.0,
  )
  assert eff == pytest.approx(480.0)
  assert "per-session cap" in reason

  # 3. Remaining quota <= safety margin -> 0.0 min (safe immediate exit before compiling)
  eff, _ = compute_effective_session_minutes(
      max_session_minutes=480.0,
      remaining_quota_hours=0.75,
      quota_safety_margin_hours=1.0,
  )
  assert eff == 0.0

  # 4. No remaining quota specified -> falls back to per-session cap
  eff, reason = compute_effective_session_minutes(
      max_session_minutes=480.0,
      remaining_quota_hours=None,
  )
  assert eff == pytest.approx(480.0)
  assert "not set" in reason

  # 5. Per-session cap disabled, weekly quota active
  eff, _ = compute_effective_session_minutes(
      max_session_minutes=None,
      remaining_quota_hours=3.0,
      quota_safety_margin_hours=1.0,
  )
  assert eff == pytest.approx(120.0)

  # 6. Both disabled
  eff, reason = compute_effective_session_minutes(
      max_session_minutes=None,
      remaining_quota_hours=None,
  )
  assert eff is None
  assert reason == "disabled"

  # 7. Negative safety margin rejected
  with pytest.raises(ValueError):
    compute_effective_session_minutes(480.0, 5.0, -0.5)


def test_should_stop_for_session_limit():
  t0 = 1000.0
  hit, elapsed = should_stop_for_session_limit(t0, 60.0, now=t0 + 59.0 * 60.0)
  assert not hit
  assert elapsed == pytest.approx(59.0)

  hit, elapsed = should_stop_for_session_limit(t0, 60.0, now=t0 + 60.5 * 60.0)
  assert hit
  assert elapsed == pytest.approx(60.5)

  hit, _ = should_stop_for_session_limit(t0, None, now=t0 + 99999.0)
  assert not hit


def _make_orbax_dir(
    path: Path,
    step: int,
    model_cfg: YAMConfig,
    saved_at_unix: float | None = None,
) -> Path:
  ckpt = save_checkpoint(
      path.parent, step, {"w": jnp.arange(4)}, (), model_cfg=model_cfg,
      extra_meta={"saved_at_unix": saved_at_unix} if saved_at_unix else None, keep_last_n=0,
  )
  if path != ckpt:
    ckpt.rename(path)  # flattened Kaggle mount
  return path


def test_discover_picks_newest_step_across_multiple_mounted_kaggle_datasets(tmp_path):
  cfg_800m = YAMConfig.default_800m()
  cfg_150m = YAMConfig.small_150m()

  kaggle_input = tmp_path / "kaggle_input"
  working = tmp_path / "kaggle_working" / "checkpoints"

  # Dataset 1 (older run, step 4000) — deliberately give it a NEWER filesystem mtime!
  ds1_ckpt = _make_orbax_dir(
      kaggle_input / "yam-run-1" / "checkpoints" / "yam_800m" / "step_004000",
      step=4000,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_000_000.0,
  )
  # Dataset 2 (newer run, step 8500) — older mtime to prove we sort by step, NOT mtime
  ds2_ckpt = _make_orbax_dir(
      kaggle_input / "yam-run-2" / "yam_800m" / "step_008500",
      step=8500,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_100_000.0,
  )
  # Dataset 3 (flattened Kaggle dataset at dataset root, step 12000 — newest!)
  ds3_flat = _make_orbax_dir(
      kaggle_input / "yam-run-3-flattened",
      step=12000,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_200_000.0,
  )
  # Dataset 4 (incompatible 150m checkpoint with HUGE step 99999 — must be skipped!)
  _make_orbax_dir(
      kaggle_input / "yam-150m-ablation" / "step_099999",
      step=99999,
      model_cfg=cfg_150m,
      saved_at_unix=1_700_300_000.0,
  )
  # Incomplete Orbax temp directory with huge step 50000 — must be ignored!
  bad_tmp = working / "yam_800m" / "step_050000.orbax-checkpoint-tmp-123"
  bad_tmp.mkdir(parents=True, exist_ok=True)
  (bad_tmp / "_METADATA").write_text("{}", encoding="utf-8")
  assert not is_valid_orbax_ckpt_dir(bad_tmp)

  # Empty stray folder matching step_* — must be ignored!
  (working / "yam_800m" / "step_060000").mkdir(parents=True, exist_ok=True)

  # Bump mtime of older ds1_ckpt to the future to ensure step takes priority over mount mtime
  future_ts = time.time() + 86_400
  os.utime(ds1_ckpt, (future_ts, future_ts))

  compatible, incompatible = discover_checkpoints(
      [working, kaggle_input], model_cfg=cfg_800m
  )
  assert [c.step for c in compatible] == [12000, 8500, 4000]
  assert compatible[0].path == ds3_flat.resolve()
  assert compatible[1].path == ds2_ckpt.resolve()
  assert compatible[2].path == ds1_ckpt.resolve()
  assert len(incompatible) == 1
  assert incompatible[0].step == 99999

  selected = resolve_resume_checkpoint(
      resume_ckpt_path=None,
      auto_resume_latest=True,
      search_dirs=[kaggle_input],
      ckpt_dir=working,
      model_cfg=cfg_800m,
      verbose=True,
  )
  assert selected is not None
  assert selected.path == ds3_flat.resolve()
  assert selected.step == 12000

  # Deep Kaggle mount layout (depth 6 under /kaggle/input):
  # /kaggle/input/datasets/<user>/<slug>/checkpoints/<run>/step_015000
  deep_ckpt = _make_orbax_dir(
      kaggle_input / "datasets" / "alice" / "yam2small96m-base" / "checkpoints" / "loom_v2_loop2_16k" / "step_015000",
      step=15000,
      model_cfg=cfg_800m,
      saved_at_unix=4000.0,
  )
  selected_deep = resolve_resume_checkpoint(
      resume_ckpt_path=None,
      auto_resume_latest=True,
      search_dirs=[kaggle_input],
      ckpt_dir=working,
      model_cfg=cfg_800m,
      verbose=False,
  )
  assert selected_deep is not None
  assert selected_deep.path == deep_ckpt.resolve()
  assert selected_deep.step == 15000


def test_arch_signature_allows_seq_len_and_backend_changes():
  # Stage 2/3 long-context extension or backend switch (online_einsum -> coda_splash) stays compatible
  cfg_stage1 = YAMConfig.default_800m(seq_len=2048, attn_backend="online_einsum", rope_theta=10_000.0)
  cfg_stage3 = YAMConfig.default_800m(seq_len=8192, attn_backend="coda_splash", rope_theta=500_000.0)
  assert arch_signature(cfg_stage1) == arch_signature(cfg_stage3)


def test_explicit_resume_rejects_missing_or_incompatible(tmp_path):
  cfg_800m = YAMConfig.default_800m()
  cfg_150m = YAMConfig.small_150m()

  with pytest.raises(FileNotFoundError):
    resolve_resume_checkpoint(
        resume_ckpt_path=tmp_path / "does_not_exist",
        model_cfg=cfg_800m,
    )

  wrong_ckpt = _make_orbax_dir(
      tmp_path / "step_001000",
      step=1000,
      model_cfg=cfg_150m,
  )
  with pytest.raises(ValueError, match="incompatible"):
    resolve_resume_checkpoint(
        resume_ckpt_path=wrong_ckpt,
        model_cfg=cfg_800m,
    )


def test_discovery_skips_incomplete_foreign_and_stale_checkpoints(tmp_path):
  import orbax.checkpoint as ocp

  cfg = YAMConfig.tiny_for_test()
  good = _make_orbax_dir(tmp_path / "step_000002", 2, cfg)
  # Genuine tree metadata but no array store. Neither a commit marker nor a
  # ready file left over from an older save should make this selectable.
  for step, marker_files in ((31, ()), (32, ("commit_success.txt", CKPT_META_FILENAME))):
    bad = tmp_path / f"step_{step:06d}"
    bad.mkdir()
    shutil.copyfile(good / "_METADATA", bad / "_METADATA")
    for name in marker_files:
      (bad / name).write_text(json.dumps({"step": step, "arch_signature": arch_signature(cfg)}))
    assert not is_valid_orbax_ckpt_dir(bad)
    with pytest.raises(FileNotFoundError):
      resolve_resume_checkpoint(bad, model_cfg=cfg)

  # A high step in the sidecar (including a flattened mount with no dirname
  # to check against) cannot outrank the real serialized step.
  flat = tmp_path / "stale-flat"
  shutil.copytree(good, flat)
  marker = flat / CKPT_META_FILENAME
  marker.write_text(json.dumps({**json.loads(marker.read_text()), "step": 8000}))
  with pytest.raises(FileNotFoundError):
    resolve_resume_checkpoint(flat, model_cfg=cfg)
  # Incompressible values exceed the OCDBT inline-value limit, so these
  # leaves really do reference data under the writer's directory.
  truncated = save_checkpoint(tmp_path, 33, {"w": jax.random.normal(jax.random.key(42), (8192,))},
                              (), model_cfg=cfg, keep_last_n=0)
  shutil.rmtree(truncated / "ocdbt.process_0")
  assert not is_valid_orbax_ckpt_dir(truncated)

  # A different project's *valid* Orbax directory with a plausible name.
  foreign = tmp_path / "step_000100"
  with ocp.StandardCheckpointer() as ckptr:
    ckptr.save(foreign, {"model": jnp.ones(2)})
    ckptr.wait_until_finished()
  assert not is_valid_orbax_ckpt_dir(foreign)
  for args in ({"search_dirs": [tmp_path]}, {"resume_ckpt_path": tmp_path}):
    assert resolve_resume_checkpoint(**args, model_cfg=cfg).path == good


def test_unsigned_legacy_checkpoint_requires_exact_path_for_model_match(tmp_path):
  import orbax.checkpoint as ocp

  cfg = YAMConfig.tiny_for_test()
  good = _make_orbax_dir(tmp_path / "step_000002", 2, cfg)
  # Exercise the older standalone per-array Zarr layout as well as today's
  # default OCDBT layout. This is a genuine checkpoint, just not signed.
  legacy = tmp_path / "step_000045"
  params = {"weights": jnp.arange(4)}
  with ocp.StandardCheckpointer(use_ocdbt=False) as ckptr:
    ckptr.save(legacy, {"step": jnp.array(45), "params": params, "opt_state": ()})
    ckptr.wait_until_finished()
  assert is_valid_orbax_ckpt_dir(legacy)
  assert resolve_resume_checkpoint(search_dirs=[tmp_path], model_cfg=cfg).path == good
  assert resolve_resume_checkpoint(tmp_path, model_cfg=cfg).path == good
  selected = resolve_resume_checkpoint(legacy, model_cfg=cfg)
  assert selected.arch_compatible is None and selected.step == 45
  step, restored, _ = restore_checkpoint(selected.path, jnp.array(0), params, ())
  assert int(step) == 45 and jnp.array_equal(restored["weights"], params["weights"])


def test_real_v3_pre_angle_signature_matches_kernel_not_default(tmp_path):
  from yam.loom_v3 import LoomYAMv3Config, LoomYAMv3Model

  default = LoomYAMv3Config.tiny_test()
  nondefault = LoomYAMv3Config.tiny_test(mamba3_rope_fraction=1.0)
  assert arch_signature(default)["mamba3_num_rope_angles"] == 4
  assert arch_signature(nondefault)["mamba3_num_rope_angles"] == 8
  # Same number of rotary pairs still gives the same architecture fingerprint.
  assert arch_signature(LoomYAMv3Config.tiny_test(mamba3_rope_fraction=0.55)) == arch_signature(default)

  for step, cfg in ((5, nondefault), (6, default)):
    # Real Linen parameter tree (including the leading vmap axis), without
    # compiling expensive random initialization merely to exercise storage.
    shapes = jax.eval_shape(
        LoomYAMv3Model(cfg).init, jax.random.key(0), jax.ShapeDtypeStruct((1, cfg.seq_len), jnp.int32)
    )["params"]
    params = jax.tree.map(lambda s: jnp.full(s.shape, step, s.dtype), shapes)
    # When run with multiple devices, make the stored write_shape differ
    # from the global kernel shape that the compatibility check must use.
    if jax.local_device_count() >= 2:
      mesh = jax.sharding.Mesh(jax.local_devices()[:2], ("data",))
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
      proj = params["trunk"]["trunk_cores"]["mamba"]["in_proj"]
      proj["kernel"] = jax.device_put(proj["kernel"], sharding)
    path = save_checkpoint(tmp_path, step, params, (), model_cfg=cfg)
    if step == 5:
      lower, target = path, params
    else:
      higher = path
    assert resolve_resume_checkpoint(path, model_cfg=cfg).arch_compatible
    marker = path / CKPT_META_FILENAME
    meta = json.loads(marker.read_text())
    del meta["arch_signature"]["mamba3_num_rope_angles"]  # simulate real pre-fix v3 output
    marker.write_text(json.dumps(meta))

  selected = resolve_resume_checkpoint(search_dirs=[tmp_path], model_cfg=nondefault)
  assert selected.arch_compatible and selected.path == lower
  step, restored, _ = restore_checkpoint(lower, jnp.array(0), target, ())
  assert int(step) == 5 and all(jnp.array_equal(x, y) for x, y in zip(
      jax.tree.leaves(restored), jax.tree.leaves(target), strict=True))
  assert resolve_resume_checkpoint(tmp_path, model_cfg=default).path == higher
  with pytest.raises(ValueError, match="mamba3_num_rope_angles"):
    resolve_resume_checkpoint(higher, model_cfg=nondefault)
  # A copied current sidecar cannot mask an incompatible kernel either.
  marker = higher / CKPT_META_FILENAME
  marker.write_text(json.dumps({"step": 6, "arch_signature": arch_signature(nondefault)}))
  assert resolve_resume_checkpoint(tmp_path, model_cfg=nondefault).path == lower
  # Deleting a sidecar doesn't make positively incompatible shapes eligible
  # for manual restore. Unknown but matching shapes can be migrated by path.
  marker.unlink()
  assert resolve_resume_checkpoint(higher, model_cfg=default).arch_compatible is None
  with pytest.raises(ValueError, match="mamba3_num_rope_angles"):
    resolve_resume_checkpoint(higher, model_cfg=nondefault)


def test_weights_only_propagates_restore_errors_instead_of_retrying_full(tmp_path, monkeypatch):
  import orbax.checkpoint as ocp

  def fail_partial(*args, **kwargs):
    raise TypeError("incompatible array")

  monkeypatch.setattr(ocp.Checkpointer, "restore", fail_partial)
  monkeypatch.setattr(ocp.StandardCheckpointer, "restore", lambda *a, **k: pytest.fail("unexpected full restore"))
  with pytest.raises(TypeError, match="incompatible array"):
    restore_checkpoint(tmp_path, jnp.array(0), {"w": jnp.ones(2)}, (), load_weights_only=True)


def test_missing_ocdbt_chunk_falls_back_only_for_automatic_restore(tmp_path):
  cfg = YAMConfig.tiny_for_test()
  params = {"w": jax.random.normal(jax.random.key(42), (8192,))}
  good = save_checkpoint(tmp_path, 11, params, (), model_cfg=cfg)
  bad = save_checkpoint(tmp_path, 12, params, (), model_cfg=cfg)
  # Leave the index, ready marker, step, and per-process directory intact.
  # Only reading the actual parameter can detect this lost indirect value.
  blobs = (bad / "ocdbt.process_0" / "d").iterdir()
  max(blobs, key=lambda p: p.stat().st_size).unlink()
  selected = resolve_resume_checkpoint(tmp_path, model_cfg=cfg)
  assert selected.path == bad
  args = (selected, jnp.array(0), params, ())
  with pytest.raises(Exception, match="(array index|NOT_FOUND|Truncated)"):
    restore_selected_checkpoint(*args, load_weights_only=False, model_cfg=cfg)
  actual, (step, p, _) = restore_selected_checkpoint(
      *args, load_weights_only=False, model_cfg=cfg, fallback_dirs=[tmp_path],
  )
  assert actual.path == good and int(step) == 11 and jnp.array_equal(p["w"], params["w"])


def test_real_orbax_save_prune_readonly_restore_and_weights_only(tmp_path):
  """End-to-end Orbax test: save 3 steps with keep_last_n=2, chmod read-only, full + weights-only restore."""
  mesh = make_data_mesh()
  model_cfg = YAMConfig.tiny_for_test()
  train_cfg = TrainConfig(
      batch_size_per_device=2,
      grad_accum_steps=1,
      total_steps=10,
      warmup_steps=1,
      decay_steps=1,
      ckpt_dir=str(tmp_path / "run1"),
      keep_last_n_ckpts=2,
  )
  state, _, _ = init_train_state(model_cfg, train_cfg, mesh)

  # Save steps 1, 2, 3 with keep_last_n=2 -> step 1 should be pruned, steps 2 & 3 kept
  p1 = save_checkpoint(train_cfg.ckpt_dir, 1, state.params, state.opt_state, model_cfg=model_cfg, keep_last_n=2)
  p2 = save_checkpoint(train_cfg.ckpt_dir, 2, state.params, state.opt_state, model_cfg=model_cfg, keep_last_n=2)

  # Mutate params slightly before saving step 3 so we can verify restored values come from step 3
  params_step3 = jax.tree.map(lambda x: x + 0.25, state.params)
  p3 = save_checkpoint(
      train_cfg.ckpt_dir,
      3,
      params_step3,
      state.opt_state,
      model_cfg=model_cfg,
      extra_meta={"loss": 4.2},
      keep_last_n=2,
  )

  assert not p1.exists()
  assert p2.exists()
  assert p3.exists()
  assert (p3 / CKPT_META_FILENAME).is_file()

  # Simulate read-only mounted Kaggle Dataset (`chmod 555` on dir & `444` on files)
  def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    for cur_root, dirs, files in os.walk(root, topdown=False):
      for f in files:
        os.chmod(Path(cur_root) / f, file_mode)
      for d in dirs:
        os.chmod(Path(cur_root) / d, dir_mode)
    os.chmod(root, dir_mode)

  _chmod_tree(p3, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP, stat.S_IRUSR | stat.S_IRGRP)
  try:
    selected = resolve_resume_checkpoint(
        auto_resume_latest=True,
        search_dirs=[tmp_path / "run1"],
        model_cfg=model_cfg,
        verbose=False,
    )
    assert selected is not None
    assert selected.step == 3
    assert selected.path == p3.resolve()

    # 1. Full restore from read-only mounted checkpoint
    fresh_state, _, _ = init_train_state(model_cfg, train_cfg, mesh)
    r_step, r_params, _ = restore_checkpoint(
        selected.path,
        fresh_state.step,
        fresh_state.params,
        fresh_state.opt_state,
        load_weights_only=False,
    )
    assert int(r_step) == 3
    for a, b in zip(jax.tree.leaves(r_params), jax.tree.leaves(params_step3)):
      assert jnp.allclose(a, b)

    # 2. Weights-only restore (Stage-2 / SFT handoff): params restored, step stays 0!
    fresh_state2, _, _ = init_train_state(model_cfg, train_cfg, mesh)
    w_step, w_params, _ = restore_checkpoint(
        selected.path,
        fresh_state2.step,
        fresh_state2.params,
        fresh_state2.opt_state,
        load_weights_only=True,
    )
    assert int(w_step) == 0
    for a, b in zip(jax.tree.leaves(w_params), jax.tree.leaves(params_step3)):
      assert jnp.allclose(a, b)
  finally:
    # Restore write permissions so pytest can clean up tmp_path
    _chmod_tree(p3, 0o755, 0o644)


def test_prune_old_checkpoints_never_touches_outside_or_protected(tmp_path):
  ckpt_dir = tmp_path / "working_ckpts"
  for s in (100, 200, 300, 400):
    (ckpt_dir / f"step_{s:06d}").mkdir(parents=True)
  removed = prune_old_checkpoints(ckpt_dir, keep_last_n=2, protect_path=ckpt_dir / "step_000100")
  # step_000400 and step_000300 kept by keep_last_n=2; step_000100 protected; only step_000200 removed
  assert [p.name for p in removed] == ["step_000200"]
  assert (ckpt_dir / "step_000400").exists()
  assert (ckpt_dir / "step_000300").exists()
  assert (ckpt_dir / "step_000100").exists()


def test_restore_jax_compilation_cache_from_mounted_input(tmp_path):
  from yam.checkpoint import restore_jax_compilation_cache

  # Simulate Kaggle mounted dataset with .jax_cache from a prior session
  mounted_cache = tmp_path / "kaggle_input" / "run1_output" / ".jax_cache"
  mounted_cache.mkdir(parents=True)
  (mounted_cache / "xla_entry_1").write_bytes(b"compiled_hlo_v1")
  (mounted_cache / "sub").mkdir()
  (mounted_cache / "sub" / "xla_entry_2").write_bytes(b"compiled_hlo_v2")

  # Simulate writable /kaggle/working/.jax_cache with one pre-existing file
  working_cache = tmp_path / "working" / ".jax_cache"
  working_cache.mkdir(parents=True)
  (working_cache / "xla_entry_1").write_bytes(b"existing_newer")

  dst, copied, srcs = restore_jax_compilation_cache(
      working_cache,
      search_dirs=[tmp_path / "kaggle_input"],
      configure_jax=False,
  )
  assert dst == working_cache.resolve()
  assert copied == 1  # Only missing xla_entry_2 copied; existing xla_entry_1 preserved
  assert srcs == [mounted_cache.resolve()]
  assert (working_cache / "xla_entry_1").read_bytes() == b"existing_newer"
  assert (working_cache / "sub" / "xla_entry_2").read_bytes() == b"compiled_hlo_v2"


def test_config_validations():
  with pytest.raises(ValueError, match="mamba3_chunk_size"):
    YAMConfig.tiny_for_test(chunk_size=8, mamba3_chunk_size=6)
  with pytest.raises(ValueError, match="mamba3_chunk_size"):
    YAMConfig.tiny_for_test(chunk_size=8, mamba3_chunk_size=16)
  with pytest.raises(ValueError, match="keep_last_n_ckpts"):
    TrainConfig(keep_last_n_ckpts=-1)
  with pytest.raises(ValueError, match="max_session_minutes"):
    TrainConfig(max_session_minutes=0.0)
  with pytest.raises(ValueError, match="remaining_quota_hours"):
    TrainConfig(remaining_quota_hours=-0.5)
  with pytest.raises(ValueError, match="quota_safety_margin_hours"):
    TrainConfig(quota_safety_margin_hours=-1.0)


def test_discover_kaggle_notebook_output_mount_depth_6(tmp_path):
  """Kaggle mounts attached notebook outputs under /kaggle/input/notebooks/<user>/<slug>/... (depth 6)."""
  cfg = YAMConfig.small_150m()
  kaggle_input = tmp_path / "kaggle" / "input"
  nb_ckpt = _make_orbax_dir(
      kaggle_input / "notebooks" / "xiayicheng3gmailcom" / "yam2small96m" / "checkpoints" / "loom_v2_loop2_16k" / "step_006000",
      step=6000,
      model_cfg=cfg,
  )
  selected = resolve_resume_checkpoint(
      auto_resume_latest=True,
      search_dirs=[kaggle_input],
      model_cfg=cfg,
      verbose=False,
  )
  assert selected is not None
  assert selected.step == 6000
  assert selected.path == nb_ckpt.resolve()

