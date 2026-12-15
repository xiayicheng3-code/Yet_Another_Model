import jax.numpy as jnp
import pytest

from yam.checkpoint import resolve_resume_checkpoint, restore_selected_checkpoint, save_checkpoint
from yam.config import YAMConfig


def test_auto_restore_skips_unrestorable_optimizer_but_explicit_path_does_not(tmp_path):
  cfg = YAMConfig.tiny_for_test()
  p = {"w": jnp.arange(4)}
  opt = {"m": jnp.ones(4)}
  good = save_checkpoint(tmp_path, 3, p, opt, model_cfg=cfg)
  save_checkpoint(tmp_path, 4, p, {"different_optimizer": jnp.zeros(4)}, model_cfg=cfg)
  newest = resolve_resume_checkpoint(search_dirs=[tmp_path], model_cfg=cfg)
  assert newest.step == 4
  args = (newest, jnp.array(0), p, opt)
  with pytest.raises((ValueError, KeyError)):
    restore_selected_checkpoint(*args, load_weights_only=False, model_cfg=cfg)

  selected, (s, _, restored_opt) = restore_selected_checkpoint(
      *args, load_weights_only=False, model_cfg=cfg, fallback_dirs=[tmp_path],
  )
  assert selected.path == good and int(s) == 3
  assert jnp.array_equal(restored_opt["m"], opt["m"])
