"""Auto-retry Colab TPU (v6e1 / v5e1) allocator -> runs Loom-YAM v4 8K Donor+Engram ablation once allocated.

Usage:
  # Retry v6e1/v5e1 every 180s and immediately start post_loop 1.2B-token ablation (4600 steps):
  python3 scripts/colab_v4_tpu_retry.py --tpu auto --interval 180 --max-attempts 40 --then-train post_loop --total-steps 4600

  # Run control_pre_attn right after:
  python3 scripts/colab_v4_tpu_retry.py --tpu auto --interval 180 --max-attempts 40 --then-train control_pre_attn --total-steps 4600
"""

from __future__ import annotations

import argparse
from datetime import datetime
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


def _run_remote(session: str, code: str, env: dict[str, str], timeout: int = 600) -> int:
  cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
  if env.get("HF_TOKEN_WRITE"):
    cmd += ["--env", f"HF_TOKEN_WRITE={env['HF_TOKEN_WRITE']}"]
  proc = subprocess.run(cmd, input=code, text=True, env=env)
  return proc.returncode


def main() -> None:
  ap = argparse.ArgumentParser(description="Retry Colab TPU allocation and run v4 8K Donor+Engram ablation.")
  ap.add_argument("--session", default="v4-ablation")
  ap.add_argument("--tpu", default="auto", choices=("auto", "v6e1", "v5e1"))
  ap.add_argument("--preset", default="ablation_8k_k3", choices=("ablation_8k_k3", "small_100m"))
  ap.add_argument("--donor-hf-repo", default="YichengXia/qwen4-donor-8k")
  ap.add_argument("--interval", type=int, default=180, help="Seconds between retries (default: 180s)")
  ap.add_argument("--max-attempts", type=int, default=40, help="Max allocation attempts")
  ap.add_argument("--keep-alive", action="store_true", help="Keep TPU session alive after completion")
  ap.add_argument("--skip-test", action="store_true", help="Skip TPU kernel parity check before training")
  ap.add_argument("--pick-batch", action=argparse.BooleanOptionalAction, default=True, help="Sweep B=(8,16,32) to pick max-throughput batch")
  ap.add_argument("--then-train", default="both", choices=("none", "post_loop", "control_pre_attn", "both"))
  ap.add_argument("--total-steps", type=int, default=4600)
  ap.add_argument("--train-timeout", type=int, default=36000, help="Remote train exec timeout per run in seconds (default: 10h)")
  args = ap.parse_args()

  env = _build_env()
  tpu_candidates = ("v6e1", "v5e1") if args.tpu == "auto" else (args.tpu,)
  allocated_tpu: str | None = None

  for attempt in range(1, args.max_attempts + 1):
    _cleanup_orphan_sessions(env)
    for cand_tpu in tpu_candidates:
      ts = datetime.now().strftime("%H:%M:%S")
      print(f"[{ts}] Attempt {attempt}/{args.max_attempts}: allocating Colab TPU {cand_tpu} (session={args.session})...", flush=True)
      res = subprocess.run(
          ["colab", "new", "-s", args.session, "--tpu", cand_tpu],
          env=env,
          capture_output=True,
          text=True,
      )
      if res.returncode == 0:
        print(f"[{ts}] SUCCESS! Allocated {cand_tpu} -> session '{args.session}'", flush=True)
        allocated_tpu = cand_tpu
        break
      err_msg = (res.stderr or res.stdout or "").strip().splitlines()
      short_err = err_msg[-1] if err_msg else f"exit={res.returncode}"
      print(f"[{ts}] Failed ({cand_tpu}): {short_err}", flush=True)
    if allocated_tpu is not None:
      break
    if attempt < args.max_attempts:
      print(f"[{datetime.now().strftime('%H:%M:%S')}] Sleeping {args.interval}s before next retry...", flush=True)
      time.sleep(args.interval)

  if allocated_tpu is None:
    print(f"Exhausted {args.max_attempts} attempts without allocating TPU {tpu_candidates}.", file=sys.stderr)
    sys.exit(1)

  # Match exact 262,144 tok/step across both v6e-1 (32 GiB) and v5e-1 (16 GiB)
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
import os, pathlib, subprocess, sys
pathlib.Path("/content/Yet_Another_Model").mkdir(exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/yam_repo.tar.gz", "-C", "/content/Yet_Another_Model"], check=True)
os.chdir("/content/Yet_Another_Model")
sys.path.insert(0, "/content/Yet_Another_Model")
import yam
print("[setup] Unpacked Yet_Another_Model cleanly.", flush=True)
"""
    rc = _run_remote(args.session, unpack_code, env, timeout=180)
    if rc != 0:
      sys.exit(rc)

    if not args.skip_test:
      test_code = """\
import runpy, sys
sys.argv = ["/content/Yet_Another_Model/scripts/colab_v4_train_tpu_v6e.py", "--action", "test"]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
      print("\n=== Running TPU Kernel Correctness Verification ===", flush=True)
      rc = _run_remote(args.session, test_code, env, timeout=600)
      if rc != 0:
        sys.exit(rc)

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
      rc = _run_remote(args.session, pick_code, env, timeout=900)
      if rc != 0:
        print("[warn] pick-batch failed; falling back to default batch size.", flush=True)

    if args.then_train != "none":
      modes = ("post_loop", "control_pre_attn") if args.then_train == "both" else (args.then_train,)
      max_min = max(15, args.train_timeout // 60 - 15)
      for mode in modes:
        train_code = f"""\
import json, pathlib, runpy, sys
b_dev, g_acc = {b_dev}, {g_acc}
bp = pathlib.Path("/content/best_batch.json")
if bp.is_file():
  best = json.loads(bp.read_text()).get("best", {{}})
  if best.get("batch_per_dev") and best.get("grad_accum"):
    b_dev, g_acc = int(best["batch_per_dev"]), int(best["grad_accum"])
print(f"[runner] Using B/dev={{b_dev}}, grad_accum={{g_acc}} ({{b_dev*g_acc*2048:,d}} tok/step)", flush=True)
sys.argv = [
    "/content/Yet_Another_Model/scripts/colab_v4_train_tpu_v6e.py",
    "--action", "train",
    "--preset", {args.preset!r},
    "--mode", {mode!r},
    "--use-donor",
    "--donor-hf-repo", {args.donor_hf_repo!r},
    "--data-mode", "live",
    "--batch-per-dev", str(b_dev),
    "--grad-accum", str(g_acc),
    "--total-steps", {str(args.total_steps)!r},
    "--max-minutes", {str(max_min)!r},
]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        print(
            f"\n=== Launching Training ({args.preset} / {mode} on {allocated_tpu}, steps={args.total_steps}) ===",
            flush=True,
        )
        rc = _run_remote(args.session, train_code, env, timeout=args.train_timeout)
        if rc != 0:
          sys.exit(rc)
  finally:
    if not args.keep_alive:
      print(f"\n[cleanup] Stopping session '{args.session}' to avoid idle TPU billing...", flush=True)
      subprocess.run(["colab", "stop", "-s", args.session], env=env)
      _cleanup_orphan_sessions(env)


if __name__ == "__main__":
  main()
