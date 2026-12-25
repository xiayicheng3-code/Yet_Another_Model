#!/usr/bin/env python3
"""Simple local CPU / CUDA / Apple Silicon MPS CLI for Loom-YAM-v4-60M-E51M-A86M-N20B.

Examples:
  python generate.py --prompt "The capital of France is"
  python generate.py --prompt "Document: ... Answer:" --max-context 8192 --device cuda --dtype bfloat16
  python generate.py --prompt "Once upon a time" --device cpu --max-new-tokens 128 --temperature 0.7
"""

from __future__ import annotations

import argparse
from pathlib import Path

from donor_runtime import DiskDonorRuntime
from modeling_loom_yam_v4 import LoomYAMv4ForCausalLM


def main() -> None:
  ap = argparse.ArgumentParser(description="Run Loom-YAM v4 locally on CPU, CUDA, or Apple MPS.")
  ap.add_argument("--model", default=str(Path(__file__).resolve().parent), help="Local folder or HF model repo ID.")
  ap.add_argument("--donor", default="YichengXia/qwen4-donor-8k", help="Local donor folder or HF dataset repo ID.")
  ap.add_argument("--preload-donor", action="store_true", help="Optionally preload ~11 GiB donor tables into RAM (default: disk-backed mmap).")
  ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
  ap.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--max-new-tokens", type=int, default=96)
  ap.add_argument("--max-context", type=int, default=None, help="Set 4096 or 8192 to activate YaRN + mscale.")
  ap.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding.")
  ap.add_argument("--top-p", type=float, default=0.9)
  args = ap.parse_args()

  print(f"[load] Loading Loom-YAM v4 from {args.model} (device={args.device}, dtype={args.dtype})...", flush=True)
  model = LoomYAMv4ForCausalLM.from_pretrained(args.model, device=args.device, dtype=args.dtype)
  print(f"[load] Mounting disk-backed (mmap) Donor/Engram from {args.donor} (preload_to_ram={args.preload_donor})...", flush=True)
  donor = DiskDonorRuntime.from_pretrained(args.donor, preload_to_ram=args.preload_donor)

  out, stats = model.generate(
      args.prompt,
      donor=donor,
      max_new_tokens=args.max_new_tokens,
      max_context=args.max_context,
      temperature=args.temperature,
      top_p=args.top_p,
  )
  print("\n=== PROMPT ===\n" + args.prompt)
  print("\n=== OUTPUT ===\n" + out)
  print("\n=== STATS ===", stats)


if __name__ == "__main__":
  main()
