"""Quota-aware session guards and safe Orbax checkpoint discovery / save / restore.

Designed for multi-week Kaggle TPU v5e-8 training runs where:
  1. Weekly TPU quota can expire earlier than Kaggle's 9h per-session limit (e.g.
     the 3rd run of a week). `compute_effective_session_minutes` stops training cleanly
     `quota_safety_margin_hours` (default 1.0h) before remaining quota hits zero.
  2. Previous runs are mounted as read-only Kaggle Datasets under `/kaggle/input/...`
     (potentially several datasets mounted at once). `resolve_resume_checkpoint`
     safely validates Orbax completeness + model architecture compatibility and
     automatically selects the newest checkpoint by training step (not filesystem mtime).
  3. `/kaggle/working` has a ~20 GiB disk cap, so `save_checkpoint` atomically writes
     a completion metadata marker (`yam_ckpt_ready.json`) and prunes older siblings
     in `ckpt_dir` after the new checkpoint finishes committing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp

from yam.config import YAMConfig


CKPT_META_FILENAME = "yam_ckpt_ready.json"
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_SKIP_WALK_DIRS = frozenset({".git", ".jax_cache", "__pycache__", ".ipynb_checkpoints"})


def compute_effective_session_minutes(
    max_session_minutes: float | None = 480.0,
    remaining_quota_hours: float | None = None,
    quota_safety_margin_hours: float = 1.0,
) -> tuple[float | None, str]:
  """Combine per-session cap (Kaggle 9h limit) with remaining weekly TPU quota.

  Args:
    max_session_minutes: Per-session cap in minutes (e.g. 480 = 8h). None or <=0 disables.
    remaining_quota_hours: Remaining weekly Kaggle TPU quota in hours. None ignores quota.
    quota_safety_margin_hours: Stop this many hours before remaining quota reaches 0.

  Returns:
    `(effective_minutes, reason_str)` where `effective_minutes` is `None` if both caps
    are disabled, `0.0` if remaining quota is already at/below the safety margin, or the
    strict minimum of per-session and weekly-quota budgets in minutes.
  """
  if quota_safety_margin_hours < 0:
    raise ValueError(
        f"quota_safety_margin_hours must be >= 0, got {quota_safety_margin_hours}"
    )

  session_cap = (
      float(max_session_minutes)
      if (max_session_minutes is not None and max_session_minutes > 0)
      else None
  )

  if remaining_quota_hours is not None:
    rem_h = float(remaining_quota_hours)
    margin_h = float(quota_safety_margin_hours)
    quota_cap_min = max(0.0, (rem_h - margin_h) * 60.0)
    if session_cap is None or quota_cap_min <= session_cap:
      reason = (
          f"weekly TPU quota ({rem_h:.2f}h remaining - {margin_h:.2f}h safety margin "
          f"= {quota_cap_min / 60.0:.2f}h"
          + (f"; per-session cap={session_cap / 60.0:.2f}h)" if session_cap is not None else ")")
      )
      return quota_cap_min, reason
    reason = (
        f"per-session cap ({session_cap / 60.0:.2f}h; weekly quota allows "
        f"{quota_cap_min / 60.0:.2f}h after {margin_h:.2f}h margin)"
    )
    return session_cap, reason

  if session_cap is not None:
    return (
        session_cap,
        f"per-session cap ({session_cap / 60.0:.2f}h; remaining weekly quota not set)",
    )
  return None, "disabled"


def should_stop_for_session_limit(
    session_t0: float,
    effective_limit_minutes: float | None,
    now: float | None = None,
) -> tuple[bool, float]:
  """Check whether elapsed wall-clock minutes have reached `effective_limit_minutes`."""
  cur = time.perf_counter() if now is None else now
  elapsed_min = max(0.0, (cur - session_t0) / 60.0)
  if effective_limit_minutes is None:
    return False, elapsed_min
  return elapsed_min >= effective_limit_minutes, elapsed_min


def arch_signature(model_cfg: Any) -> dict[str, Any]:
  """Shape-defining architecture fingerprint for safe checkpoint compatibility checks.

  Supports YAM v1 and Loom-YAM v2/v3.
  Deliberately excludes runtime/stage knobs (`seq_len`, `chunk_size`, `attn_backend`,
  `dtype_str`, `rope_theta`, `kv_hop_gamma`, `remat_coda_layers`) so checkpoints can
  be resumed cleanly across backend changes or long-context extension stages.
  """
  if hasattr(model_cfg, "use_value_embeddings"):
    from yam.loom_v4 import loom_v4_arch_signature
    return loom_v4_arch_signature(model_cfg)
  if hasattr(model_cfg, "n_global_kv_groups"):
    from yam.loom_v3 import loom_v3_arch_signature
    return loom_v3_arch_signature(model_cfg)
  if hasattr(model_cfg, "loom_d_k"):
    return {
        "arch": "loom_yam_v2",
        "vocab_size": int(model_cfg.vocab_size),
        "d_model": int(model_cfg.d_model),
        "n_layers": int(model_cfg.n_layers),
        "n_blocks": int(model_cfg.n_blocks),
        "drop_last_block_from_kv": bool(model_cfg.drop_last_block_from_kv),
        "trunk_block_schedule": [int(x) for x in model_cfg.resolved_trunk_schedule],
        "loom_d_k": int(model_cfg.loom_d_k),
        "loom_ctrl_rank": int(model_cfg.loom_ctrl_rank),
        "loom_mshift_at_block_start": bool(model_cfg.loom_mshift_at_block_start),
        "use_mamba3_first_layer": bool(model_cfg.use_mamba3_first_layer),
        "mamba3_d_state": int(model_cfg.mamba3_d_state),
        "mamba3_expand": int(model_cfg.mamba3_expand),
        "mamba3_headdim": int(model_cfg.mamba3_headdim),
        "mamba3_ngroups": int(model_cfg.mamba3_ngroups),
        "mamba3_mimo_rank": int(model_cfg.mamba3_mimo_rank),
        "mamba3_outproj_norm": bool(model_cfg.mamba3_outproj_norm),
        "n_heads": int(model_cfg.n_heads),
        "n_kv_heads": int(model_cfg.n_kv_heads),
        "head_dim": int(model_cfg.head_dim),
        "kv_conv_kernel": int(model_cfg.kv_conv_kernel),
        "d_ff": int(model_cfg.d_ff),
        "ffn_m_mode": str(model_cfg.ffn_m_mode),
        "ffn_m_writes": int(model_cfg.ffn_m_writes),
        "ffn_kron_rank": int(model_cfg.ffn_kron_rank),
        "tpa_rank_k": int(model_cfg.tpa_rank_k),
        "tpa_rank_v": int(model_cfg.tpa_rank_v),
        "use_external_engram": bool(model_cfg.use_external_engram),
        "external_engram_layer": int(model_cfg.external_engram_layer),
        "external_engram_dim_23": int(model_cfg.external_engram_dim_23),
        "external_engram_dim_2": int(model_cfg.external_engram_dim_2),
        "external_engram_m_writes": int(model_cfg.external_engram_m_writes),
        "external_engram_conv_kernel": int(model_cfg.external_engram_conv_kernel),
        "donor_embed_dim": int(model_cfg.donor_embed_dim),
        "tie_embeddings": bool(model_cfg.tie_embeddings),
    }
  return {
      "vocab_size": int(model_cfg.vocab_size),
      "d_model": int(model_cfg.d_model),
      "n_layers": int(model_cfg.n_layers),
      "n_blocks": int(model_cfg.n_blocks),
      "drop_last_block_from_kv": bool(model_cfg.drop_last_block_from_kv),
      "use_mamba3_first_layer": bool(model_cfg.use_mamba3_first_layer),
      "mamba3_d_state": int(model_cfg.mamba3_d_state),
      "mamba3_expand": int(model_cfg.mamba3_expand),
      "mamba3_headdim": int(model_cfg.mamba3_headdim),
      "mamba3_ngroups": int(model_cfg.mamba3_ngroups),
      "mamba3_mimo_rank": int(model_cfg.mamba3_mimo_rank),
      "mamba3_outproj_norm": bool(model_cfg.mamba3_outproj_norm),
      "n_heads": int(model_cfg.n_heads),
      "n_kv_heads": int(model_cfg.n_kv_heads),
      "head_dim": int(model_cfg.head_dim),
      "kv_conv_kernel": int(model_cfg.kv_conv_kernel),
      "attn_gate_mode": str(model_cfg.attn_gate_mode),
      "d_ff": int(model_cfg.d_ff),
      "tpa_rank_k": int(model_cfg.tpa_rank_k),
      "tpa_rank_v": int(model_cfg.tpa_rank_v),
      "use_tn_gram": bool(model_cfg.use_tn_gram),
      "tn_gram_max_order": int(model_cfg.tn_gram_max_order),
      "tn_gram_rank": int(model_cfg.tn_gram_rank),
      "tn_gram_layers": [int(x) for x in model_cfg.tn_gram_layers],
      "tn_gram_conv_kernel": int(model_cfg.tn_gram_conv_kernel),
      "use_mtp": bool(model_cfg.use_mtp),
      "mtp_kv_share": bool(model_cfg.mtp_kv_share),
      "tie_embeddings": bool(model_cfg.tie_embeddings),
  }


def compare_arch_signatures(
    saved_sig: dict[str, Any], current_sig: dict[str, Any]
) -> list[str]:
  """Return human-readable field mismatches between saved and current architecture signatures."""
  diffs: list[str] = []
  for key in sorted(set(saved_sig) | set(current_sig)):
    sv = saved_sig.get(key)
    cv = current_sig.get(key)
    if sv != cv:
      diffs.append(f"{key}: ckpt={sv!r} vs cur={cv!r}")
  return diffs


def _is_temp_or_hidden_name(name: str) -> bool:
  return (
      name.startswith(".")
      or ".orbax-checkpoint-tmp" in name
      or name.endswith(".tmp")
      or name in _SKIP_WALK_DIRS
  )


def _read_orbax_state(path: Path) -> tuple[int, dict] | None:
  """Probe a YAM StandardCheckpoint without loading params/optimizer into RAM.

  `_METADATA` describes the tree, not the arrays. Open the backing store to
  validate its array metadata and read the scalar step (also catches stale
  sidecars on flattened mounts). This is not a checksum of every chunk.
  """
  if _is_temp_or_hidden_name(path.name) or not (path / "_METADATA").is_file():
    return None
  ocdbt = (path / "manifest.ocdbt").is_file()
  if not ocdbt and not (path / "step").is_dir():
    return None

  import orbax.checkpoint as ocp
  import tensorstore as ts

  path = path.resolve()
  try:
    # Modern Orbax merges per-process OCDBT indices at the root. The merged
    # index can still describe every shape after a mount loses its data files.
    if ocdbt:
      for writer in (path / "array_metadatas").glob("process_*"):
        data_dir = path / f"ocdbt.{writer.name}" / "d"
        if not data_dir.is_dir() or not any(data_dir.iterdir()):
          return None
    with ocp.StandardCheckpointer() as ckptr:
      metadata = ckptr.metadata(path)
    item = getattr(metadata, "item_metadata", metadata)  # older Orbax returns the tree directly
    tree = getattr(item, "tree", item)
    if not isinstance(tree, dict) or set(tree) != {"step", "params", "opt_state"}:
      return None
    if not isinstance(tree["params"], dict) or not jax.tree.leaves(tree["params"]):
      return None
    if tree["step"].shape != () or not jnp.issubdtype(tree["step"].dtype, jnp.integer):
      return None
    store = {"driver": "file", "path": str(path)}
    if ocdbt:
      store = {"driver": "ocdbt", "base": store}
    array = ts.open({
        "driver": "zarr3" if getattr(item, "use_zarr3", False) else "zarr",
        "kvstore": store, "path": "step", "fill_missing_data_reads": False,
    }, open=True, read=True).result()
    step = int(array.read().result().item())
    return (step, tree["params"]) if step >= 0 else None
  except (OSError, ValueError, TypeError, KeyError, AttributeError):
    # Partial copies, malformed Orbax metadata, or foreign trees.
    return None


def is_valid_orbax_ckpt_dir(path: Path) -> bool:
  """Whether this directory contains a readable YAM training-state index and step."""
  return _read_orbax_state(path) is not None


def _read_ckpt_meta(ckpt_dir: Path) -> dict[str, Any] | None:
  meta_path = ckpt_dir / CKPT_META_FILENAME
  if not meta_path.is_file():
    return None
  try:
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None
  except (OSError, ValueError):
    return None


def _check_architecture(
    model_cfg: Any, saved_sig: Any, params: dict,
) -> tuple[bool | None, str]:
  """Compare signatures, including v3 checkpoints written before the angle count."""
  current_sig = arch_signature(model_cfg)
  if saved_sig is not None and not isinstance(saved_sig, dict):
    return False, "invalid architecture signature"
  if current_sig.get("arch") == "loom_yam_v3" and (
      saved_sig is None or saved_sig.get("arch") == "loom_yam_v3"
  ):
    # Pre-angle v3 signatures exist for *both* rotary fractions. Validate the
    # global vmapped kernel shape (write_shape may be only one device's shard).
    mamba = model_cfg.to_mamba_yam_cfg()
    width_without_angles = (
        2 * mamba.mamba3_d_inner
        + 2 * mamba.mamba3_d_state * mamba.mamba3_ngroups * mamba.mamba3_mimo_rank
        + 3 * mamba.mamba3_nheads
    )
    expected = (model_cfg.n_trunk_blocks, mamba.d_model, width_without_angles + mamba.mamba3_num_rope_angles)
    try:
      shape = params["trunk"]["trunk_cores"]["mamba"]["in_proj"]["kernel"].shape
    except (KeyError, TypeError, AttributeError):
      shape = None
    if shape != expected:
      return False, f"Mamba in_proj kernel (mamba3_num_rope_angles): ckpt={shape} vs cur={expected}"
    if saved_sig is not None and "mamba3_num_rope_angles" not in saved_sig:
      saved_sig = {**saved_sig, "mamba3_num_rope_angles": shape[-1] - width_without_angles}
  if saved_sig is None:
    return None, "no architecture signature; use the exact checkpoint path for a manual restore"
  diffs = compare_arch_signatures(saved_sig, current_sig)
  return not diffs, "; ".join(diffs[:4]) + (" ..." if len(diffs) > 4 else "")


@dataclass(frozen=True)
class CheckpointCandidate:
  """Validated checkpoint discovered on disk (local working dir or mounted Kaggle dataset)."""

  path: Path
  step: int
  saved_at_unix: float
  mtime: float
  has_ready_meta: bool
  meta: dict[str, Any] | None
  arch_compatible: bool | None
  mismatch_summary: str = ""

  def sort_key(self) -> tuple[int, float, int, float]:
    """Newest-first ordering key: step -> recorded UTC save time -> ready marker -> mtime."""
    return (self.step, self.saved_at_unix, int(self.has_ready_meta), self.mtime)

  def format_timestamp(self) -> str:
    ts = self.saved_at_unix if self.saved_at_unix > 0 else self.mtime
    if ts <= 0:
      return "unknown-time"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _build_candidate(
    ckpt_dir: Path,
    model_cfg: YAMConfig | None,
    allow_unnamed: bool = False,
) -> CheckpointCandidate | None:
  name_match = _STEP_DIR_RE.fullmatch(ckpt_dir.name)
  has_marker = (ckpt_dir / CKPT_META_FILENAME).exists()
  if not (name_match or has_marker or allow_unnamed):
    return None
  state = _read_orbax_state(ckpt_dir)
  if state is None:
    return None
  step, param_metadata = state
  if name_match and step != int(name_match.group(1)):
    return None
  meta = _read_ckpt_meta(ckpt_dir)
  if has_marker and (meta is None or type(meta.get("step")) is not int or meta["step"] != step):
    return None
  saved_at_unix = meta.get("saved_at_unix", 0.0) if meta else 0.0
  if not isinstance(saved_at_unix, (int, float)) or not (0 <= saved_at_unix < 253402300800):  # year 10000
    saved_at_unix = 0.0  # invalid timestamp; don't affect ordering or datetime formatting
  try:
    mtime = float(ckpt_dir.stat().st_mtime)
  except OSError:
    mtime = 0.0

  arch_compatible: bool | None = None
  mismatch_summary = ""
  if model_cfg is not None:
    arch_compatible, mismatch_summary = _check_architecture(
        model_cfg, (meta or {}).get("arch_signature"), param_metadata
    )

  return CheckpointCandidate(
      path=ckpt_dir.resolve(),
      step=step,
      saved_at_unix=saved_at_unix,
      mtime=mtime,
      has_ready_meta=meta is not None,
      meta=meta,
      arch_compatible=arch_compatible,
      mismatch_summary=mismatch_summary,
  )


def discover_checkpoints(
    search_dirs: Sequence[str | Path],
    model_cfg: YAMConfig | None = None,
    max_depth: int = 8,
) -> tuple[list[CheckpointCandidate], list[CheckpointCandidate]]:
  """Recursively find all valid Orbax checkpoints under `search_dirs`.

  Handles both nested `.../step_012000` folders and flattened Kaggle Datasets where
  `yam_ckpt_ready.json` + Orbax files sit directly inside `/kaggle/input/<slug>/`.

  Returns:
    `(compatible, incompatible)` lists, each sorted newest-first by `CheckpointCandidate.sort_key`.
  """
  compatible: list[CheckpointCandidate] = []
  incompatible: list[CheckpointCandidate] = []
  seen_ckpts: set[Path] = set()
  visited_dirs: set[Path] = set()

  def _walk(cur: Path, depth: int) -> None:
    try:
      resolved = cur.resolve()
    except OSError:
      return
    if resolved in visited_dirs or not resolved.is_dir():
      return
    visited_dirs.add(resolved)

    # Check if this directory itself is a valid checkpoint (do not recurse inside Orbax payloads)
    cand = _build_candidate(resolved, model_cfg=model_cfg, allow_unnamed=False)
    if cand is not None:
      if cand.path not in seen_ckpts:
        seen_ckpts.add(cand.path)
        if model_cfg is not None and cand.arch_compatible is not True:
          incompatible.append(cand)
        else:
          compatible.append(cand)
      return

    if depth >= max_depth or (resolved / "_METADATA").is_file():
      return

    try:
      entries = sorted(resolved.iterdir(), key=lambda p: p.name)
    except OSError:
      return

    for child in entries:
      if _is_temp_or_hidden_name(child.name):
        continue
      if child.is_dir():
        _walk(child, depth + 1)

  for raw_root in search_dirs:
    if not raw_root:
      continue
    root = Path(raw_root)
    if root.is_dir():
      _walk(root, 0)

  compatible.sort(key=lambda c: c.sort_key(), reverse=True)
  incompatible.sort(key=lambda c: c.sort_key(), reverse=True)
  return compatible, incompatible


def resolve_resume_checkpoint(
    resume_ckpt_path: str | Path | None = None,
    auto_resume_latest: bool = True,
    search_dirs: Sequence[str | Path] = (),
    ckpt_dir: str | Path | None = None,
    model_cfg: YAMConfig | None = None,
    verbose: bool = True,
) -> CheckpointCandidate | None:
  """Safely choose which checkpoint to resume from (explicit path or newest mounted dataset).

  Rules:
    1. If `resume_ckpt_path` is provided:
       - If it points directly to a valid Orbax checkpoint, validate architecture match
         (raising ValueError on mismatch) and return it.
       - An unsigned legacy checkpoint may be restored by exact path; only the
         caller knows architectural choices that aren't encoded in parameter shapes.
       - If it points to a parent folder containing `step_*` checkpoints, select the
         newest compatible one inside it.
       - If missing or invalid, raise FileNotFoundError (fail loud on typos).
    2. Else if `auto_resume_latest` is True:
       - Scan all `search_dirs` + `ckpt_dir`, skip incomplete/temp/incompatible checkpoints,
         print a clear candidate table, and select the newest compatible checkpoint by
         `(step, saved_at_unix, has_ready_meta, mtime)`.
    3. Else: return None (fresh start from step 0).
  """
  if resume_ckpt_path is not None and str(resume_ckpt_path).strip():
    explicit = Path(resume_ckpt_path)
    if not explicit.exists():
      raise FileNotFoundError(f"Explicit RESUME_CKPT_PATH does not exist: {explicit}")

    direct = _build_candidate(explicit, model_cfg=model_cfg, allow_unnamed=True)
    if direct is not None:
      if direct.arch_compatible is False:
        raise ValueError(
            f"Checkpoint {direct.path} is incompatible with current YAMConfig: "
            f"{direct.mismatch_summary}"
        )
      if verbose:
        print(
            f"[ckpt resume] Using explicit checkpoint step={direct.step} "
            f"({direct.format_timestamp()}) -> {direct.path}"
            + (" (architecture unverified)" if direct.arch_compatible is None else ""),
            flush=True,
        )
      return direct

    if (_STEP_DIR_RE.fullmatch(explicit.name) or (explicit / "_METADATA").exists()
        or (explicit / CKPT_META_FILENAME).exists()):
      raise FileNotFoundError(f"Incomplete or invalid Orbax checkpoint at RESUME_CKPT_PATH={explicit}")
    compatible, incompatible = discover_checkpoints([explicit], model_cfg=model_cfg)
    if not compatible:
      msg = f"No compatible Orbax checkpoints found under RESUME_CKPT_PATH={explicit}"
      if incompatible:
        msg += f" ({len(incompatible)} incompatible checkpoint(s) skipped: {incompatible[0].mismatch_summary})"
      raise FileNotFoundError(msg)
    selected = compatible[0]
    if verbose:
      print(
          f"[ckpt resume] Selected newest checkpoint under {explicit}: "
          f"step={selected.step} ({selected.format_timestamp()}) -> {selected.path}",
          flush=True,
      )
    return selected

  if not auto_resume_latest:
    if verbose:
      print("[ckpt discovery] AUTO_RESUME_LATEST=False; starting fresh from step 0.", flush=True)
    return None

  roots: list[str | Path] = list(search_dirs)
  if ckpt_dir is not None and str(ckpt_dir).strip():
    roots.append(ckpt_dir)

  compatible, incompatible = discover_checkpoints(roots, model_cfg=model_cfg)
  if verbose:
    if incompatible:
      print(
          f"[ckpt discovery] Skipped {len(incompatible)} incompatible or unverified checkpoint(s):",
          flush=True,
      )
      for cand in incompatible[:5]:
        print(
            f"    SKIP step={cand.step:6d} | {cand.path} ({cand.mismatch_summary})",
            flush=True,
        )
    if not compatible:
      print(
          f"[ckpt discovery] No prior checkpoints found in {[str(r) for r in roots]}; "
          "starting fresh from step 0.",
          flush=True,
      )
      return None
    print(
        f"[ckpt discovery] Found {len(compatible)} valid compatible checkpoint(s) (newest first):",
        flush=True,
    )
    for idx, cand in enumerate(compatible[:10]):
      marker = "* SELECTED" if idx == 0 else "          "
      tag = "verified" if cand.has_ready_meta else "legacy"
      print(
          f"  {marker} step={cand.step:6d} | {cand.format_timestamp()} | {tag:8s} | {cand.path}",
          flush=True,
      )
  return compatible[0] if compatible else None


def prune_old_checkpoints(
    ckpt_dir: str | Path,
    keep_last_n: int = 2,
    protect_path: Path | None = None,
) -> list[Path]:
  """Remove oldest `step_*` subdirectories inside `ckpt_dir` beyond `keep_last_n`.

  Strictly operates on direct `step_*` children of the writable `ckpt_dir` only,
  never touching mounted `/kaggle/input` datasets or `protect_path`.
  """
  if keep_last_n is None or keep_last_n <= 0:
    return []
  root = Path(ckpt_dir).resolve()
  if not root.is_dir():
    return []

  protected = protect_path.resolve() if protect_path is not None else None
  step_dirs: list[tuple[int, Path]] = []
  for child in root.iterdir():
    if not child.is_dir() or _is_temp_or_hidden_name(child.name):
      continue
    m = _STEP_DIR_RE.match(child.name)
    if m is not None:
      step_dirs.append((int(m.group(1)), child.resolve()))

  step_dirs.sort(key=lambda pair: pair[0], reverse=True)
  removed: list[Path] = []
  for _, path in step_dirs[keep_last_n:]:
    if protected is not None and path == protected:
      continue
    shutil.rmtree(path, ignore_errors=True)
    removed.append(path)
  return removed


def save_checkpoint(
    ckpt_dir: str | Path,
    step: int,
    params: Any,
    opt_state: Any,
    model_cfg: YAMConfig | None = None,
    extra_meta: dict[str, Any] | None = None,
    keep_last_n: int = 2,
) -> Path:
  """Save ZeRO-1 sharded params & optimizer state with Orbax + atomic ready marker.

  Writes `yam_ckpt_ready.json` only after `wait_until_finished()` succeeds, then prunes
  older checkpoints in `ckpt_dir` to keep Kaggle `/kaggle/working` under its 20 GiB cap.
  """
  import orbax.checkpoint as ocp

  out_dir = (Path(ckpt_dir) / f"step_{int(step):06d}").resolve()
  out_dir.parent.mkdir(parents=True, exist_ok=True)
  with ocp.StandardCheckpointer() as ckptr:
    ckptr.save(
        out_dir,
        {
            "step": jnp.array(int(step), dtype=jnp.int32),
            "params": params,
            "opt_state": opt_state,
        },
        force=True,
    )
    ckptr.wait_until_finished()

  now_unix = time.time()
  meta: dict[str, Any] = {
      "step": int(step),
      "saved_at_unix": now_unix,
      "saved_at_utc": datetime.fromtimestamp(now_unix, tz=timezone.utc).isoformat(),
  }
  if model_cfg is not None:
    meta["arch_signature"] = arch_signature(model_cfg)
  if extra_meta:
    meta.update(extra_meta)

  meta_path = out_dir / CKPT_META_FILENAME
  tmp_path = out_dir / f".{CKPT_META_FILENAME}.tmp"
  tmp_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  os.replace(tmp_path, meta_path)

  if keep_last_n is not None and keep_last_n > 0:
    prune_old_checkpoints(out_dir.parent, keep_last_n=keep_last_n, protect_path=out_dir)

  return out_dir


def restore_checkpoint(
    ckpt_path: str | Path,
    step: jax.Array,
    params: Any,
    opt_state: Any,
    load_weights_only: bool = False,
) -> tuple[jax.Array, Any, Any]:
  """Restore ZeRO-1 sharded checkpoint directly into target shardings via Orbax.

  Args:
    ckpt_path: Path to a validated Orbax checkpoint directory (may be read-only!).
    step: Target step scalar array (used for sharding/dtype and kept at 0 when weights-only).
    params: Target params pytree with target ZeRO-1 shardings.
    opt_state: Target optimizer state pytree with target ZeRO-1 shardings.
    load_weights_only: If True, restore ONLY `params` (for Stage-2 mid-training / SFT
      with a fresh optimizer and `step = 0`).
  """
  import orbax.checkpoint as ocp

  resolved = Path(ckpt_path).resolve()
  if load_weights_only:
    # Decide by API support, not by catching errors from the restore itself:
    # a corrupt/incompatible checkpoint must not silently trigger a full read.
    if "partial_restore" in inspect.signature(ocp.args.PyTreeRestore).parameters:
      target_params = {"params": params}
      args = ocp.args.PyTreeRestore(
          item=target_params,
          restore_args=ocp.checkpoint_utils.construct_restore_args(target_params),
          partial_restore=True,
      )
      with ocp.Checkpointer(ocp.PyTreeCheckpointHandler()) as pck:
        restored = pck.restore(resolved, args=args)
      return step, restored["params"], opt_state
    print(
        "[checkpoint] Warning: Orbax partial_restore unavailable; "
        "falling back to full restore (requires matching opt_state).",
        flush=True,
    )
  target = {"step": step, "params": params, "opt_state": opt_state}
  with ocp.StandardCheckpointer() as ckptr:
    restored = ckptr.restore(resolved, target=target)
  if load_weights_only:
    return step, restored["params"], opt_state
  return restored["step"], restored["params"], restored["opt_state"]


def restore_selected_checkpoint(
    selected: CheckpointCandidate, step: jax.Array, params: Any, opt_state: Any, *,
    load_weights_only: bool, model_cfg: Any, fallback_dirs: Sequence[str | Path] = (),
) -> tuple[CheckpointCandidate, tuple[jax.Array, Any, Any]]:
  """For auto-resume only, try the next compatible state if reading this one fails.

  Index/shape validation during discovery cannot prove every optimizer or weight
  chunk is readable. Never replace an explicitly requested path, or silently
  start from scratch after a failed restore.
  """
  def read(candidate):
    return restore_checkpoint(candidate.path, step, params, opt_state, load_weights_only=load_weights_only)

  def is_read_error(exc):
    errors = (OSError, ValueError, KeyError)
    # Orbax 0.12 wraps TensorStore chunk/decompression errors in a bare
    # Exception, chaining the original storage error. Do not retry arbitrary
    # runtime errors (e.g. resource exhaustion or programmer errors).
    return isinstance(exc, errors) or (type(exc) is Exception and isinstance(exc.__cause__, errors))

  try:
    return selected, read(selected)
  except Exception as exc:
    if not fallback_dirs or not is_read_error(exc):
      raise
    print(f"[resume] Could not restore {selected.path}: {exc}", flush=True)
    last_error = exc
  compatible, _ = discover_checkpoints(fallback_dirs, model_cfg=model_cfg)
  for candidate in compatible:
    if candidate.path == selected.path:
      continue
    try:
      return candidate, read(candidate)
    except Exception as exc:
      if not is_read_error(exc):
        raise
      print(f"[resume] Could not restore {candidate.path}: {exc}", flush=True)
      last_error = exc
  raise ValueError("Auto-resume found checkpoints but could not restore any compatible state") from last_error


def restore_jax_compilation_cache(
    cache_dir: str | Path,
    search_dirs: Sequence[str | Path] = ("/kaggle/input",),
    max_depth: int = 8,
    configure_jax: bool = True,
) -> tuple[Path, int, list[Path]]:
  """Seed a writable JAX persistent compilation cache from read-only mounted datasets.

  On Kaggle TPU v5e-8, `/kaggle/working/.jax_cache` is wiped between sessions unless saved as a
  Dataset and mounted under `/kaggle/input/...`. This helper scans `search_dirs` (depth <=
  `max_depth`) for `.jax_cache` / `jax_cache` directories, copies missing entries into the
  writable `cache_dir`, and optionally configures `jax_compilation_cache_dir`.

  Returns:
    `(resolved_cache_dir, copied_file_count, matched_source_dirs)`.
  """
  dst = Path(cache_dir).expanduser().resolve()
  dst.mkdir(parents=True, exist_ok=True)
  cache_names = frozenset({".jax_cache", "jax_cache"})

  sources: list[Path] = []
  seen_sources: set[Path] = {dst}

  for raw_root in search_dirs:
    root = Path(raw_root).expanduser()
    if not root.exists() or not root.is_dir():
      continue
    root_resolved = root.resolve()
    base_depth = len(root_resolved.parts)
    for cur, dirnames, _ in os.walk(root_resolved):
      cur_path = Path(cur)
      depth = len(cur_path.parts) - base_depth
      if cur_path.name in cache_names:
        if cur_path not in seen_sources:
          seen_sources.add(cur_path)
          sources.append(cur_path)
        dirnames[:] = []
        continue
      if depth >= max_depth:
        dirnames[:] = []
        continue
      # Prune unrelated hidden/build dirs, but always allow `.jax_cache`!
      dirnames[:] = [
          d
          for d in dirnames
          if d in cache_names or (d not in {".git", "__pycache__", ".ipynb_checkpoints"} and not d.startswith("."))
      ]

  copied = 0
  for src in sources:
    for entry in src.rglob("*"):
      if not entry.is_file():
        continue
      rel = entry.relative_to(src)
      target = dst / rel
      if target.exists():
        continue
      target.parent.mkdir(parents=True, exist_ok=True)
      try:
        shutil.copy2(entry, target)
        copied += 1
      except OSError:
        pass

  if configure_jax:
    jax.config.update("jax_compilation_cache_dir", str(dst))

  return dst, copied, sources
