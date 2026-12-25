"""Resilient Colab TPU (v6e1 / v5e1) runner for Loom-YAM v4 8K Donor+Engram ablations.

Key reliability features:
  - Runs training as a detached `nohup` process on the Colab VM so local Wi-Fi blips or
    Colab Jupyter WebSocket drops NEVER interrupt or kill the running TPU training job.
  - Polls remote status/log via short `colab exec` calls every 60s.
  - Saves & syncs Orbax checkpoints + `metrics.jsonl` to HF every `--ckpt-every` (default 250) steps.
  - If the TPU VM itself is preempted, automatically re-allocates and resumes from HF until
    every requested mode reaches `--total-steps`.
  - Cleanly terminates the Colab TPU session when all runs complete (zero idle billing).

Usage:
  python3 scripts/colab_v4_tpu_retry.py --tpu v6e1 --then-train both --total-steps 4600 --no-pick-batch --skip-test
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time


REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_env() -> dict[str, str]:
  env = os.environ.copy()
  try:
    import certifi
    env.setdefault("SSL_CERT_FILE", certifi.where())
  except ImportError:
    env.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
  env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "180")
  env_file = REPO_ROOT / ".env"
  if env_file.is_file():
    for line in env_file.read_text(encoding="utf-8").splitlines():
      s = line.strip()
      if s and not s.startswith("#") and "=" in s:
        k, v = s.split("=", 1)
        env.setdefault(k.strip(), v.strip().strip("\"'"))
  return env


def _pack_repo(tar_path: Path) -> None:
  with tarfile.open(tar_path, "w:gz") as tf:
    for rel in (
        "yam",
        "scripts/colab_v4_cpu_prep.py",
        "scripts/colab_v4_prepare_donor_8k.py",
        "scripts/colab_v4_train_tpu_v6e.py",
        "tests/test_loom_v4.py",
    ):
      p = REPO_ROOT / rel
      if p.exists():
        tf.add(p, arcname=rel)


def _cleanup_orphan_sessions(env: dict[str, str]) -> None:
  res = subprocess.run(["colab", "sessions"], env=env, capture_output=True, text=True)
  for line in (res.stdout or "").splitlines():
    m = re.match(r"^\[\?\]\s+(\S+)", line.strip())
    if m:
      ep = m.group(1)
      print(f"[cleanup] Stopping orphaned remote session {ep}...", flush=True)
      subprocess.run(["colab", "stop", "-s", ep], env=env, capture_output=True, text=True)


def _run_remote(session: str, code: str, env: dict[str, str], timeout: int = 120, capture: bool = False) -> subprocess.CompletedProcess:
  cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
  if env.get("HF_TOKEN_WRITE"):
    cmd += ["--env", f"HF_TOKEN_WRITE={env['HF_TOKEN_WRITE']}"]
  return subprocess.run(cmd, input=code, text=True, env=env, capture_output=capture)


def _hf_completed_step(hf_ckpt_repo: str, run_name: str, token: str | None) -> int:
  """Check highest synced checkpoint step for `run_name` on Hugging Face."""
  if not token or not hf_ckpt_repo:
    return 0
  try:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=hf_ckpt_repo, repo_type="model")
    prefix = f"{run_name}/step_"
    steps = []
    for f in files:
      if f.startswith(prefix) and f.endswith("/yam_ckpt_ready.json"):
        m = re.search(r"/step_(\d+)/", f)
        if m:
          steps.append(int(m.group(1)))
    return max(steps) if steps else 0
  except Exception:
    return 0


def _allocate_tpu(session: str, tpu_candidates: tuple[str, ...], interval: int, max_attempts: int, env: dict[str, str]) -> str | None:
  for attempt in range(1, max_attempts + 1):
    _cleanup_orphan_sessions(env)
    for cand_tpu in tpu_candidates:
      ts = datetime.now().strftime("%H:%M:%S")
      print(f"[{ts}] Attempt {attempt}/{max_attempts}: allocating Colab TPU {cand_tpu} (session={session})...", flush=True)
      res = subprocess.run(
          ["colab", "new", "-s", session, "--tpu", cand_tpu],
          env=env,
          capture_output=True,
          text=True,
      )
      if res.returncode == 0:
        print(f"[{ts}] SUCCESS! Allocated {cand_tpu} -> session '{session}'", flush=True)
        return cand_tpu
      err_msg = (res.stderr or res.stdout or "").strip().splitlines()
      short_err = err_msg[-1] if err_msg else f"exit={res.returncode}"
      print(f"[{ts}] Failed ({cand_tpu}): {short_err}", flush=True)
    if attempt < max_attempts:
      print(f"[{datetime.now().strftime('%H:%M:%S')}] Sleeping {interval}s before next retry...", flush=True)
      time.sleep(interval)
  return None


def _run_detached_train(
    session: str,
    mode: str,
    preset: str,
    donor_hf_repo: str,
    hf_ckpt_repo: str,
    b_dev: int,
    g_acc: int,
    total_steps: int,
    ckpt_every: int,
    eval_every: int,
    max_minutes: int,
    poll_sec: int,
    env: dict[str, str],
) -> tuple[bool, bool]:
  """Launch training detached via nohup on the Colab VM and stream logs via short polls.

  Returns `(completed_cleanly, vm_alive)`.
  """
  log_file = f"/content/train_{mode}.log"
  pid_file = f"/content/train_{mode}.pid"
  rc_file = f"/content/train_{mode}.rc"
  sh_file = f"/content/run_{mode}.sh"
  hf_tok = env.get("HF_TOKEN_WRITE", "")

  # Note: HF token is written to a 0600 env file on the ephemeral VM only (never printed to logs).
  launch_code = f"""\
import os, pathlib, subprocess, json
b_dev, g_acc = {b_dev}, {g_acc}
bp = pathlib.Path("/content/best_batch.json")
if bp.is_file():
  best = json.loads(bp.read_text()).get("best", {{}})
  if best.get("batch_per_dev") and best.get("grad_accum"):
    b_dev, g_acc = int(best["batch_per_dev"]), int(best["grad_accum"])

env_p = pathlib.Path("/content/.hf_env")
env_p.write_text("export HF_TOKEN_WRITE=" + repr({hf_tok!r}) + "\\n")
os.chmod(env_p, 0o600)

sh = f'''#!/usr/bin/env bash
set -uo pipefail
source /content/.hf_env
cd /content/Yet_Another_Model
export PYTHONPATH=/content/Yet_Another_Model
export PYTHONUNBUFFERED=1
python3 -u /content/Yet_Another_Model/scripts/colab_v4_train_tpu_v6e.py \\
  --action train \\
  --preset {preset} \\
  --mode {mode} \\
  --use-donor \\
  --donor-hf-repo {donor_hf_repo} \\
  --hf-ckpt-repo {hf_ckpt_repo} \\
  --data-mode live \\
  --overtok-workers 16 \\
  --gather-workers 16 \\
  --batch-per-dev {{b_dev}} \\
  --grad-accum {{g_acc}} \\
  --total-steps {total_steps} \\
  --eval-every {eval_every} \\
  --ckpt-every {ckpt_every} \\
  --max-minutes {max_minutes}
echo $? > {rc_file}
'''
pathlib.Path({sh_file!r}).write_text(sh)
os.chmod({sh_file!r}, 0o700)
for p in ({log_file!r}, {rc_file!r}, {pid_file!r}):
  if os.path.exists(p):
    os.remove(p)
proc = subprocess.Popen(
    ["nohup", "bash", {sh_file!r}],
    stdout=open({log_file!r}, "wb"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
pathlib.Path({pid_file!r}).write_text(str(proc.pid))
print(f"[detached] Started {mode} pid={{proc.pid}} B={{b_dev}}x{{g_acc}} -> {log_file}", flush=True)
"""
  res = _run_remote(session, launch_code, env, timeout=120, capture=False)
  if res.returncode != 0:
    print(f"[detached] Failed to launch {mode} (rc={res.returncode}).", flush=True)
    return False, False

  offset = 0
  consecutive_poll_errs = 0
  while True:
    time.sleep(poll_sec)
    poll_code = f"""\
import json, os, pathlib
log_p = pathlib.Path({log_file!r})
rc_p = pathlib.Path({rc_file!r})
pid_p = pathlib.Path({pid_file!r})
off = {offset}
chunk = ""
new_off = off
if log_p.is_file():
  data = log_p.read_bytes()
  new_off = len(data)
  if new_off > off:
    chunk = data[off:new_off].decode("utf-8", errors="replace")
alive = False
if pid_p.is_file():
  try:
    pid = int(pid_p.read_text().strip())
    os.kill(pid, 0)
    alive = True
  except Exception:
    alive = False
rc = int(rc_p.read_text().strip()) if rc_p.is_file() else None
print("POLL_JSON:" + json.dumps({{"off": new_off, "alive": alive, "rc": rc, "chunk": chunk}}))
"""
    p_res = _run_remote(session, poll_code, env, timeout=60, capture=True)
    if p_res.returncode != 0:
      consecutive_poll_errs += 1
      ts = datetime.now().strftime("%H:%M:%S")
      print(f"[{ts}] [poll] transient error #{consecutive_poll_errs} (training still runs detached on VM)...", flush=True)
      if consecutive_poll_errs >= 5:
        print(f"[{ts}] [poll] 5 consecutive poll failures — assuming VM disconnected/preempted.", flush=True)
        return False, False
      continue

    consecutive_poll_errs = 0
    payload = None
    for ln in (p_res.stdout or "").splitlines():
      if ln.startswith("POLL_JSON:"):
        try:
          payload = json.loads(ln[len("POLL_JSON:"):])
        except Exception:
          pass
    if payload is None:
      continue
    offset = int(payload["off"])
    if payload["chunk"]:
      print(payload["chunk"], end="", flush=True)
    if payload["rc"] is not None:
      rc_val = int(payload["rc"])
      print(f"\n[detached] {mode} exited with rc={rc_val}.", flush=True)
      return rc_val == 0, True
    if not payload["alive"]:
      print(f"\n[detached] {mode} process no longer alive without rc file.", flush=True)
      return False, True


def main() -> None:
  ap = argparse.ArgumentParser(description="Resilient detached Colab TPU runner for v4 8K Donor+Engram ablations.")
  ap.add_argument("--session", default="v4-ablation")
  ap.add_argument("--tpu", default="v6e1", choices=("auto", "v6e1", "v5e1"))
  ap.add_argument("--preset", default="ablation_8k_k3", choices=("ablation_8k_k3", "small_100m"))
  ap.add_argument("--donor-hf-repo", default="YichengXia/qwen4-donor-8k")
  ap.add_argument("--hf-ckpt-repo", default="YichengXia/loom-yam-v4-tpu-v6e")
  ap.add_argument("--interval", type=int, default=180, help="Seconds between allocation retries (default: 180s)")
  ap.add_argument("--max-attempts", type=int, default=60, help="Max allocation attempts per VM cycle")
  ap.add_argument("--max-vm-cycles", type=int, default=6, help="Max VM re-allocations for auto-resume across preemptions")
  ap.add_argument("--keep-alive", action="store_true", help="Keep TPU session alive after completion")
  ap.add_argument("--skip-test", action="store_true", help="Skip TPU kernel parity check before training")
  ap.add_argument("--pick-batch", action=argparse.BooleanOptionalAction, default=False, help="Sweep B=(8,16,32) first")
  ap.add_argument("--then-train", default="both", choices=("none", "post_loop", "control_pre_attn", "both"))
  ap.add_argument("--total-steps", type=int, default=4600)
  ap.add_argument("--eval-every", type=int, default=250)
  ap.add_argument("--ckpt-every", type=int, default=250)
  ap.add_argument("--poll-sec", type=int, default=60, help="Seconds between detached log polls")
  ap.add_argument("--max-minutes", type=int, default=660, help="Per-run graceful cap in minutes (default: 11h)")
  args = ap.parse_args()

  env = _build_env()
  token = env.get("HF_TOKEN_WRITE")
  tpu_candidates = ("v6e1", "v5e1") if args.tpu == "auto" else (args.tpu,)
  modes = (
      ("post_loop", "control_pre_attn")
      if args.then_train == "both"
      else (() if args.then_train == "none" else (args.then_train,))
  )

  for cycle in range(1, args.max_vm_cycles + 1):
    # Check which modes still need steps on HF
    pending_modes = []
    for mode in modes:
      run_name = f"v4_{args.preset}_{mode}"
      done_step = _hf_completed_step(args.hf_ckpt_repo, run_name, token)
      print(f"[cycle {cycle}] HF progress for {run_name}: step {done_step}/{args.total_steps}", flush=True)
      if done_step < args.total_steps:
        pending_modes.append(mode)

    if modes and not pending_modes:
      print("\n=== ALL REQUESTED ABLATION RUNS COMPLETED! ===", flush=True)
      return

    allocated_tpu = _allocate_tpu(args.session, tpu_candidates, args.interval, args.max_attempts, env)
    if allocated_tpu is None:
      print(f"Exhausted {args.max_attempts} attempts without allocating TPU {tpu_candidates}.", file=sys.stderr)
      sys.exit(1)

    b_dev = 8 if allocated_tpu == "v6e1" else 4
    g_acc = 16 if allocated_tpu == "v6e1" else 32

    try:
      tar_path = Path("/tmp/yam_repo.tar.gz")
      _pack_repo(tar_path)
      subprocess.run(
          ["colab", "upload", "-s", args.session, str(tar_path), "/content/yam_repo.tar.gz"],
          env=env,
          check=True,
      )
      unpack_code = """\
import pathlib, subprocess
pathlib.Path("/content/Yet_Another_Model").mkdir(exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/yam_repo.tar.gz", "-C", "/content/Yet_Another_Model"], check=True)
print("[setup] Unpacked Yet_Another_Model cleanly (keeping Jupyter kernel TPU-free).", flush=True)
"""
      res = _run_remote(args.session, unpack_code, env, timeout=180)
      if res.returncode != 0:
        continue

      if not args.skip_test and cycle == 1:
        test_code = """\
import runpy, sys
sys.argv = ["/content/Yet_Another_Model/scripts/colab_v4_train_tpu_v6e.py", "--action", "test"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        print("\n=== Running TPU Kernel Correctness Verification ===", flush=True)
        if _run_remote(args.session, test_code, env, timeout=600).returncode != 0:
          sys.exit(1)

      if args.pick_batch:
        pick_code = f"""\
import runpy, sys
sys.argv = [
    "/content/Yet_Another_Model/scripts/colab_v4_train_tpu_v6e.py",
    "--action", "pick-batch",
    "--preset", {args.preset!r},
    "--mode", "post_loop",
    "--use-donor",
    "--best-batch-out", "/content/best_batch.json",
]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        print("\n=== Sweeping Max-Throughput Batch Size (B=8, 16, 32) ===", flush=True)
        _run_remote(args.session, pick_code, env, timeout=900)

      for mode in pending_modes:
        print(
            f"\n=== Launching Detached Training ({args.preset} / {mode} on {allocated_tpu}, "
            f"B={b_dev}x{g_acc}, ckpt_every={args.ckpt_every}, steps={args.total_steps}) ===",
            flush=True,
        )
        ok, vm_alive = _run_detached_train(
            session=args.session,
            mode=mode,
            preset=args.preset,
            donor_hf_repo=args.donor_hf_repo,
            hf_ckpt_repo=args.hf_ckpt_repo,
            b_dev=b_dev,
            g_acc=g_acc,
            total_steps=args.total_steps,
            ckpt_every=args.ckpt_every,
            eval_every=args.eval_every,
            max_minutes=args.max_minutes,
            poll_sec=args.poll_sec,
            env=env,
        )
        if not vm_alive:
          print(f"[cycle {cycle}] VM disconnected during {mode}; will re-allocate & auto-resume from HF.", flush=True)
          break
        if not ok:
          print(f"[cycle {cycle}] {mode} exited non-zero on live VM; stopping.", file=sys.stderr)
          sys.exit(1)
    finally:
      if not args.keep_alive:
        print(f"\n[cleanup] Stopping session '{args.session}' to avoid idle TPU billing...", flush=True)
        subprocess.run(["colab", "stop", "-s", args.session], env=env)
        _cleanup_orphan_sessions(env)

  print("Reached --max-vm-cycles before all runs completed.", file=sys.stderr)
  sys.exit(1)


if __name__ == "__main__":
  main()
