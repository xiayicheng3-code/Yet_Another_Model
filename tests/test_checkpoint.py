"""Tests for quota-aware session guards and safe multi-dataset Orbax checkpoint discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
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


def _make_fake_orbax_dir(
    path: Path,
    step: int | None,
    model_cfg: YAMConfig | None = None,
    saved_at_unix: float | None = None,
    write_ready_meta: bool = True,
) -> Path:
  path.mkdir(parents=True, exist_ok=True)
  (path / "_METADATA").write_text("{}", encoding="utf-8")
  (path / "commit_success.txt").write_text("ok\n", encoding="utf-8")
  if write_ready_meta:
    meta = {
        "step": step if step is not None else 0,
        "saved_at_unix": saved_at_unix if saved_at_unix is not None else time.time(),
    }
    if model_cfg is not None:
      meta["arch_signature"] = arch_signature(model_cfg)
    (path / CKPT_META_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
  return path


def test_discover_picks_newest_step_across_multiple_mounted_kaggle_datasets(tmp_path):
  cfg_800m = YAMConfig.default_800m()
  cfg_150m = YAMConfig.small_150m()

  kaggle_input = tmp_path / "kaggle_input"
  working = tmp_path / "kaggle_working" / "checkpoints"

  # Dataset 1 (older run, step 4000) — deliberately give it a NEWER filesystem mtime!
  ds1_ckpt = _make_fake_orbax_dir(
      kaggle_input / "yam-run-1" / "checkpoints" / "yam_800m" / "step_004000",
      step=4000,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_000_000.0,
  )
  # Dataset 2 (newer run, step 8500) — older mtime to prove we sort by step, NOT mtime
  ds2_ckpt = _make_fake_orbax_dir(
      kaggle_input / "yam-run-2" / "yam_800m" / "step_008500",
      step=8500,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_100_000.0,
  )
  # Dataset 3 (flattened Kaggle dataset at dataset root, step 12000 — newest!)
  ds3_flat = _make_fake_orbax_dir(
      kaggle_input / "yam-run-3-flattened",
      step=12000,
      model_cfg=cfg_800m,
      saved_at_unix=1_700_200_000.0,
  )
  # Dataset 4 (incompatible 150m checkpoint with HUGE step 99999 — must be skipped!)
  _make_fake_orbax_dir(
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
  deep_ckpt = _make_fake_orbax_dir(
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

  wrong_ckpt = _make_fake_orbax_dir(
      tmp_path / "step_001000",
      step=1000,
      model_cfg=cfg_150m,
  )
  with pytest.raises(ValueError, match="incompatible"):
    resolve_resume_checkpoint(
        resume_ckpt_path=wrong_ckpt,
        model_cfg=cfg_800m,
    )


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
  nb_ckpt = _make_fake_orbax_dir(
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

