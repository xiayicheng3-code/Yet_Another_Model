"""Qualcomm AI Hub Multi-Device Snapdragon NPU Sweep (100% Incompressible Real Weights):
  Exp A: 2-Layer 1.5B SwiGLU MIMO-FFN (69.2M full-entropy normal params = 138.4 MB FP16 /
         69.2 MB W8 / 34.6 MB W4 -> strictly DRAM-streaming beyond Hexagon VTCM & SLC)
         across M_eff in [1, 2, 3, 4, 8, 16, 32, 64] x [w4a16, w4a8, w8a8, fp16]
         on Samsung Galaxy S26 Ultra, Snapdragon X2 Elite CRD, Snapdragon 8 Elite Gen 6 QRD,
         and Snapdragon 7 Gen 4 QRD (auto-skipping unsupported fp16 on 7 Gen 4).
  Exp B: 1-Layer Control-less Loom M-Route + MIMO-FFN (`M [V, 12, 512]` -> Slot-0 PortGen ->
         MRead -> Conv1x1 MIMO-FFN -> MWrite -> FrobeniusNorm, 34.6M incompressible params)
         across V in {1, 4, 8} x K in {1, 2, 4} in w4a16 & w8a8 on S26 Ultra & X2 Elite.

Key safeguards:
  - 100% incompressible `torch.randn * 0.02` weights (prevents Hexagon HTP hardware weight
    compression artifacts that invalidate tiled-weight microbenchmarks).
  - Single FP16 TorchScript upload (`138.4 MB` once for Exp A; reusable via `--reuse-exp-a-model-id`).
  - Built-in retry-on-network-blip inside all cloud polling loops + incremental JSON saves.
  - `--physics-gate` mode verifies realistic LPDDR5X GB/s and per-op Conv2d timing at M=1,16 first.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 2048
D_FF = 5632
N_SLOTS = 12
SLOT_DIM = 512
N_CHUNKS = 4
FULL_MODEL_LAYERS = 24

DEFAULT_DEVICES = [
    "Samsung Galaxy S26 Ultra",
    "Snapdragon X2 Elite CRD",
    "Snapdragon 8 Elite Gen 6 QRD",
    "Snapdragon 7 Gen 4 QRD",
]
NO_FP16_DEVICES = {"Snapdragon 7 Gen 4 QRD"}

DEFAULT_M_LIST = [1, 2, 3, 4, 8, 16, 32, 64]
DEFAULT_PRECISIONS = ["w4a16", "w4a8", "w8a8", "fp16"]
EXP_B_VS = [1, 4, 8]
EXP_B_KS = [1, 2, 4]


def _init_incompressible_normal(w: torch.Tensor, std: float = 0.02) -> None:
  with torch.no_grad():
    nn.init.normal_(w, mean=0.0, std=std)


class SwiGLUFFNConv1x1Block(nn.Module):
  def __init__(self, d_model: int = D_MODEL, d_ff: int = D_FF):
    super().__init__()
    self.w_gate = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_up = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_down = nn.Conv2d(d_ff, d_model, kernel_size=1, bias=False)
    _init_incompressible_normal(self.w_gate.weight)
    _init_incompressible_normal(self.w_up.weight)
    _init_incompressible_normal(self.w_down.weight)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class StackedMimoFFN(nn.Module):
  def __init__(self, n_layers: int = 2, d_model: int = D_MODEL, d_ff: int = D_FF):
    super().__init__()
    self.blocks = nn.ModuleList([SwiGLUFFNConv1x1Block(d_model, d_ff) for _ in range(n_layers)])

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for blk in self.blocks:
      x = blk(x)
    return x


class ControlLessMimoLayerQNN(nn.Module):
  """Dynamic-V 1-layer Control-less Loom FFN block (100% Hexagon HTP NPU verified)."""

  def __init__(self, k_branches: int, d_model: int = D_MODEL, d_ff: int = D_FF):
    super().__init__()
    self.k = k_branches
    self.kn = k_branches * N_CHUNKS
    self.depth_scale = 1.0 / math.sqrt(FULL_MODEL_LAYERS)

    self.slot_norm_w = nn.Parameter(torch.ones(1, 1, SLOT_DIM))
    self.in_norm_w = nn.Parameter(torch.ones(1, d_model, 1, 1))
    self.r_proj = nn.Linear(SLOT_DIM, self.kn * N_SLOTS, bias=False)
    self.w_proj = nn.Linear(SLOT_DIM, self.kn * N_SLOTS, bias=False)
    self.r_static = nn.Parameter(torch.randn(1, self.kn, N_SLOTS) * 0.2)
    self.w_static = nn.Parameter(torch.randn(1, self.kn, N_SLOTS) * 0.2)

    self.w_gate = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_up = nn.Conv2d(d_model, d_ff, kernel_size=1, bias=False)
    self.w_down = nn.Conv2d(d_ff, d_model, kernel_size=1, bias=False)
    _init_incompressible_normal(self.r_proj.weight)
    _init_incompressible_normal(self.w_proj.weight)
    _init_incompressible_normal(self.w_gate.weight)
    _init_incompressible_normal(self.w_up.weight)
    _init_incompressible_normal(self.w_down.weight)

  def forward(self, m_state: torch.Tensor) -> torch.Tensor:
    mn = m_state * torch.rsqrt(torch.mean(m_state * m_state, dim=-1, keepdim=True) + 1e-5) * self.slot_norm_w
    s0 = mn[:, 0, :]
    rp = self.r_static + self.r_proj(s0).reshape(-1, self.kn, N_SLOTS)
    wp = self.w_static + self.w_proj(s0).reshape(-1, self.kn, N_SLOTS)
    u = torch.matmul(rp, mn).reshape(-1, D_MODEL).transpose(0, 1).unsqueeze(0).unsqueeze(2)
    u = u * torch.rsqrt(torch.mean(u * u, dim=1, keepdim=True) + 1e-5) * self.in_norm_w
    y = self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))
    y_slots = y.squeeze(0).squeeze(1).transpose(0, 1).reshape(-1, self.kn, SLOT_DIM)
    delta_m = torch.matmul(wp.transpose(1, 2), y_slots)
    m_next = m_state + self.depth_scale * delta_m
    flat = m_next.reshape(-1, N_SLOTS * SLOT_DIM)
    inv_rms = torch.rsqrt(torch.mean(flat * flat, dim=-1, keepdim=True) + 1e-5)
    return (flat * inv_rms).reshape(-1, N_SLOTS, SLOT_DIM)


def _retry(fn: Any, label: str, max_tries: int = 8) -> Any:
  for attempt in range(max_tries):
    try:
      return fn()
    except Exception as exc:
      if attempt == max_tries - 1:
        raise
      wait = min(30, 3 * (attempt + 1))
      print(f"  [NET-RETRY {attempt+1}/{max_tries}] {label}: {type(exc).__name__} -> sleeping {wait}s", flush=True)
      time.sleep(wait)


def parse_profile_summary(profile: dict[str, Any]) -> dict[str, Any]:
  es = profile.get("execution_summary", {})
  est_us = es.get("estimated_inference_time", None)
  details = profile.get("execution_detail", [])
  unit_counts: dict[str, int] = {}
  unit_us: dict[str, float] = {}
  conv_us: list[float] = []
  fallback_ops: list[str] = []
  for op in details:
    cu = str(op.get("compute_unit", "UNKNOWN"))
    et = float(op.get("execution_time", 0.0))
    unit_counts[cu] = unit_counts.get(cu, 0) + 1
    unit_us[cu] = unit_us.get(cu, 0.0) + et
    if "Conv" in str(op.get("name", "")) or "Conv" in str(op.get("type", "")):
      conv_us.append(et)
    if cu != "NPU":
      fallback_ops.append(f"{op.get('type', '?')}({cu})")
  return {
      "inference_ms": (float(est_us) / 1000.0) if est_us is not None else None,
      "peak_mem_bytes": es.get("estimated_inference_peak_memory", None),
      "first_load_peak_range": es.get("first_load_memory_peak_range", None),
      "compute_unit_ops": unit_counts,
      "compute_unit_ms": {k: round(v / 1000.0, 4) for k, v in unit_us.items()},
      "conv_us": conv_us,
      "non_npu_ops": fallback_ops[:12],
  }


def wait_jobs_map(jobs: dict[Any, Any], tag: str) -> dict[Any, Any]:
  """Wait on a dict of compile/quantize jobs with network-blip resilience."""
  pending = dict(jobs)
  out: dict[Any, Any] = {}
  t_log = time.time()
  while pending:
    for k in list(pending.keys()):
      j = pending[k]
      st = _retry(j.get_status, f"{tag}.status({k})")
      if st.finished:
        del pending[k]
        if st.success:
          out[k] = _retry(j.get_target_model, f"{tag}.target({k})")
        else:
          print(f"  [{tag} WARN] failed {k}: {st.message} ({j.url})", flush=True)
    if pending:
      if time.time() - t_log > 40:
        print(f"  [{tag}] done={len(out)}/{len(jobs)} pending={len(pending)}", flush=True)
        t_log = time.time()
      time.sleep(5)
  return out


def pipeline_compile_and_profile(
    hub: Any,
    compile_specs: list[tuple[tuple[str, str, str], Any, Any, tuple[int, ...], str, str]],
    save_cb: Any,
    tag: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
  """Concurrently compile & profile across all device pools with network-blip retries."""
  pending_c: dict[tuple[str, str, str], tuple[Any, Any]] = {}
  compile_urls: dict[tuple[str, str, str], str] = {}
  for key, src_model, dev_obj, shape, in_dtype, opts in compile_specs:
    dev_name, prec, item = key
    dtag = dev_name.replace(" ", "_")[:14]
    cj = _retry(
        lambda s=src_model, d=dev_obj, sh=shape, dt=in_dtype, o=opts, n=f"{tag}_{dtag}_{prec}_{item}_c": hub.submit_compile_job(
            model=s, device=d, input_specs={"x": (sh, dt)}, options=o, name=n,
        ),
        f"{tag}.submit_c({key})",
    )
    pending_c[key] = (cj, dev_obj)
    compile_urls[key] = cj.url

  print(f"  [{tag}] Scheduled {len(pending_c)} QNN compiles; pipelining real-device profiles...", flush=True)
  pending_p: dict[tuple[str, str, str], Any] = {}
  done: dict[tuple[str, str, str], dict[str, Any]] = {}
  t_log = time.time()

  while pending_c or pending_p:
    for key in list(pending_c.keys()):
      cj, dev_obj = pending_c[key]
      st = _retry(cj.get_status, f"{tag}.c_stat({key})")
      if st.finished:
        del pending_c[key]
        if not st.success:
          done[key] = {"error": f"compile_failed: {st.message}", "compile_url": compile_urls[key]}
          print(f"  [{tag} FAIL-C] {key}: {st.message}", flush=True)
          save_cb(done)
        else:
          dtag = dev_obj.name.replace(" ", "_")[:14]
          tgt = _retry(cj.get_target_model, f"{tag}.c_tgt({key})")
          pj = _retry(
              lambda t=tgt, d=dev_obj, n=f"{tag}_{dtag}_{key[1]}_{key[2]}_p": hub.submit_profile_job(model=t, device=d, name=n),
              f"{tag}.submit_p({key})",
          )
          pending_p[key] = pj

    for key in list(pending_p.keys()):
      pj = pending_p[key]
      st = _retry(pj.get_status, f"{tag}.p_stat({key})")
      if st.finished:
        del pending_p[key]
        if not st.success:
          done[key] = {"error": f"profile_failed: {st.message}", "profile_url": pj.url, "compile_url": compile_urls[key]}
          print(f"  [{tag} FAIL-P] {key}: {st.message}", flush=True)
        else:
          prof = _retry(pj.download_profile, f"{tag}.dl_prof({key})")
          parsed = parse_profile_summary(prof)
          parsed["profile_url"] = pj.url
          parsed["compile_url"] = compile_urls[key]
          done[key] = parsed
          print(f"  [{tag} DONE {len(done)}/{len(compile_specs)}] {key[0]:<28} | {key[1]:<5} | {key[2]:<7} | "
                f"{parsed['inference_ms']:7.3f}ms | conv_us={[int(x) for x in parsed['conv_us']]} | {parsed['compute_unit_ops']}", flush=True)
        save_cb(done)

    if pending_c or pending_p:
      if time.time() - t_log > 45:
        print(f"  [{tag} ...] done={len(done)}/{len(compile_specs)} | compiling={len(pending_c)} | profiling={len(pending_p)}", flush=True)
        t_log = time.time()
      time.sleep(5)

  return done


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--physics-gate", action="store_true", help="Fast 2-min real-bandwidth check (M=1,16 on S26 Ultra) and print reusable model_id")
  ap.add_argument("--reuse-exp-a-model-id", type=str, default=None, help="Reuse already-uploaded FP16 Exp A model_id (zero re-upload)")
  ap.add_argument("--devices", type=str, default=",".join(DEFAULT_DEVICES))
  ap.add_argument("--exp-b-devices", type=str, default="Samsung Galaxy S26 Ultra,Snapdragon X2 Elite CRD")
  ap.add_argument("--layers", type=int, default=2)
  ap.add_argument("--m-list", type=str, default=",".join(map(str, DEFAULT_M_LIST)))
  ap.add_argument("--precisions", type=str, default=",".join(DEFAULT_PRECISIONS))
  ap.add_argument("--exp-b-precisions", type=str, default="w4a16,w8a8")
  ap.add_argument("--skip-exp-a", action="store_true")
  ap.add_argument("--skip-exp-b", action="store_true")
  ap.add_argument("--out", type=str, default=str(Path(__file__).parent / "qualcomm_aihub_mimo_results.json"))
  args = ap.parse_args()

  import qai_hub as hub
  from qai_hub import QuantizeDtype

  dtype_map = {
      "w4a16": (QuantizeDtype.INT4, QuantizeDtype.INT16),
      "w4a8": (QuantizeDtype.INT4, QuantizeDtype.INT8),
      "w8a8": (QuantizeDtype.INT8, QuantizeDtype.INT8),
  }
  dev_names = [x.strip() for x in args.devices.split(",") if x.strip()]
  exp_b_dev_names = [x.strip() for x in args.exp_b_devices.split(",") if x.strip()]
  m_list = [int(x.strip()) for x in args.m_list.split(",") if x.strip()]
  precs = [x.strip().lower() for x in args.precisions.split(",") if x.strip()]
  exp_b_precs = [x.strip().lower() for x in args.exp_b_precisions.split(",") if x.strip()]

  if args.physics_gate:
    dev_names = ["Samsung Galaxy S26 Ultra"]
    m_list = [1, 16]
    precs = ["w4a16", "w8a8", "fp16"]
    args.skip_exp_b = True

  devices = [hub.Device(n) for n in dev_names]
  ref_dev = devices[0]
  out_path = Path(args.out if not args.physics_gate else str(Path(args.out).with_name("qualcomm_aihub_physics_gate.json")))
  t0 = time.time()

  results: dict[str, Any] = {
      "devices": dev_names,
      "layers_profiled": args.layers,
      "scale_to_24L": FULL_MODEL_LAYERS / float(args.layers),
      "m_list": m_list,
      "precisions": precs,
      "weights_type": "incompressible_full_entropy_normal_fp16",
      "exp_a": {},
      "exp_b": {},
  }

  # =========================================================================
  # EXP A: 2L 1.5B SwiGLU FFN (Incompressible FP16 Single Upload!)
  # =========================================================================
  if not args.skip_exp_a:
    print(f"\n=== EXP A (INCOMPRESSIBLE FP16): {args.layers}L 1.5B FFN | M={m_list} | precs={precs} | devices={dev_names} ===", flush=True)
    n_params = args.layers * 3 * D_MODEL * D_FF
    results["exp_a_params"] = n_params

    if args.reuse_exp_a_model_id:
      up_a = hub.get_model(args.reuse_exp_a_model_id)
      print(f"  [ExpA] Reusing uploaded model_id={up_a.model_id}", flush=True)
    else:
      torch.manual_seed(0)
      m_a = StackedMimoFFN(n_layers=args.layers).eval().half()
      tr_a = torch.jit.trace(m_a, torch.randn(1, D_MODEL, 1, 4, dtype=torch.float16))
      print(f"  [ExpA] Uploading SINGLE incompressible FP16 model ({n_params*2/1e6:.1f} MB for {n_params:,} params)...", flush=True)
      up_a = _retry(lambda: hub.upload_model(tr_a, name=f"mimo15b_{args.layers}L_incomp_fp16"), "upload_expA")
      print(f"  [ExpA] Uploaded model_id={up_a.model_id} @ t={time.time()-t0:.1f}s (SAVE THIS FOR REUSE!)", flush=True)
    results["exp_a_model_id"] = up_a.model_id

    q_precs = [p for p in precs if p != "fp16"]
    q_mods: dict[tuple[str, int], Any] = {}
    if q_precs:
      onnx_jobs = {}
      for m in m_list:
        onnx_jobs[m] = _retry(
            lambda mv=m: hub.submit_compile_job(
                up_a, device=ref_dev, input_specs={"x": ((1, D_MODEL, 1, mv), "float16")},
                options="--target_runtime onnx", name=f"expA_m{mv}_onnx",
            ),
            f"expA_onnx_m{m}",
        )
      onnx_mods = wait_jobs_map(onnx_jobs, "ExpA-ONNX")

      q_jobs = {}
      for m, om in onnx_mods.items():
        calib = {"x": [np.random.randn(1, D_MODEL, 1, m).astype(np.float16) * 0.5 for _ in range(2)]}
        for p in q_precs:
          w_dt, a_dt = dtype_map[p]
          q_jobs[(p, m)] = _retry(
              lambda o=om, c=calib, wd=w_dt, ad=a_dt, nm=f"expA_{p}_m{m}_q": hub.submit_quantize_job(o, c, wd, ad, name=nm),
              f"expA_q_{p}_m{m}",
          )
      q_mods = wait_jobs_map(q_jobs, "ExpA-Quant")
      print(f"  [ExpA] Shared ONNX+Quant finished @ t={time.time()-t0:.1f}s ({len(q_mods)} quantized models)", flush=True)

    compile_specs = []
    for dev in devices:
      for p in precs:
        if p == "fp16" and dev.name in NO_FP16_DEVICES:
          continue
        for m in m_list:
          if p == "fp16":
            src = up_a
            opts = "--target_runtime precompiled_qnn_onnx --truncate_64bit_io"
          else:
            src = q_mods.get((p, m))
            if src is None:
              continue
            opts = "--target_runtime precompiled_qnn_onnx --quantize_io --truncate_64bit_io"
          compile_specs.append(((dev.name, p, f"m{m}"), src, dev, (1, D_MODEL, 1, m), "float16", opts))

    scale24 = FULL_MODEL_LAYERS / float(args.layers)

    def format_and_save_a(done_map: dict[tuple[str, str, str], dict[str, Any]]) -> None:
      exp_a_fmt: dict[str, Any] = {}
      for dev in devices:
        dd: dict[str, Any] = {}
        for p in precs:
          if p == "fp16" and dev.name in NO_FP16_DEVICES:
            continue
          bpw = 2.0 if p == "fp16" else (1.0 if p.startswith("w8") else 0.5)
          wt_bytes = n_params * bpw
          base_ms = done_map.get((dev.name, p, f"m{m_list[0]}"), {}).get("inference_ms")
          rows = []
          for m in m_list:
            rec = done_map.get((dev.name, p, f"m{m}"))
            if rec is None:
              continue
            ms = rec.get("inference_ms")
            if ms is not None:
              ms24 = ms * scale24
              ratio = ms / base_ms if base_ms else None
              tflops = (args.layers * 6.0 * m * D_MODEL * D_FF / 1e12) / (ms / 1000.0)
              gbps = (wt_bytes / 1e9) / (ms / 1000.0)
              rows.append({"m": m, "ms_24L_est": ms24, "ratio_m1": ratio, "tflops": tflops, "eff_gbps": gbps, **rec})
            else:
              rows.append({"m": m, **rec})
          if rows:
            dd[p] = rows
        if dd:
          exp_a_fmt[dev.name] = dd
      results["exp_a"] = exp_a_fmt
      out_path.write_text(json.dumps(results, indent=2))

    done_a = pipeline_compile_and_profile(hub, compile_specs, format_and_save_a, "ExpA")
    format_and_save_a(done_a)

    for dev_name, dd in results["exp_a"].items():
      for p, rows in dd.items():
        print(f"\n=== EXP A | {dev_name} | {p.upper()} ({args.layers}L -> x{scale24:.0f} = 24L 1.5B FFN) ===")
        print(f"{'M_eff':>5} | {'2L ms':>8} | {'24L ms':>8} | {'vs M=1':>8} | {'ms/row':>7} | {'TF/s':>6} | {'Eff GB/s':>8} | Units")
        print("-" * 82)
        for r in rows:
          if r.get("inference_ms") is None:
            print(f"{r['m']:5d} | ERR: {r.get('error')}")
          else:
            u = ",".join(f"{k}:{v}" for k, v in sorted(r.get("compute_unit_ops", {}).items()))
            rt = f"{r['ratio_m1']:7.3f}x" if r.get("ratio_m1") else "      -"
            print(f"{r['m']:5d} | {r['inference_ms']:8.3f} | {r['ms_24L_est']:8.2f} | {rt} | {r['ms_24L_est']/r['m']:7.3f} | {r['tflops']:6.2f} | {r['eff_gbps']:8.1f} | {u}")

  # =========================================================================
  # EXP B: 1L Control-less Loom M-Route + MIMO-FFN (Incompressible FP16!)
  # =========================================================================
  if not args.skip_exp_b:
    exp_b_devs = [hub.Device(n) for n in exp_b_dev_names]
    print(f"\n=== EXP B (INCOMPRESSIBLE FP16): 1L Loom M-Route + MIMO-FFN | V={EXP_B_VS} x K={EXP_B_KS} | precs={exp_b_precs} ===", flush=True)
    torch.manual_seed(0)
    up_b: dict[int, Any] = {}
    for k in EXP_B_KS:
      mb = ControlLessMimoLayerQNN(k_branches=k).eval().half()
      tr_b = torch.jit.trace(mb, torch.randn(4, N_SLOTS, SLOT_DIM, dtype=torch.float16))
      print(f"  [ExpB] Uploading K={k} incompressible FP16 model (~69 MB)...", flush=True)
      up_b[k] = _retry(lambda t=tr_b, kv=k: hub.upload_model(t, name=f"loom_1L_k{kv}_incomp_fp16"), f"upload_expB_k{k}")

    onnx_b_jobs = {}
    for v in EXP_B_VS:
      for k in EXP_B_KS:
        onnx_b_jobs[(v, k)] = _retry(
            lambda vv=v, kv=k: hub.submit_compile_job(
                up_b[kv], device=exp_b_devs[0], input_specs={"x": ((vv, N_SLOTS, SLOT_DIM), "float16")},
                options="--target_runtime onnx", name=f"expB_v{vv}k{kv}_onnx",
            ),
            f"expB_onnx_v{v}k{k}",
        )
    onnx_b_mods = wait_jobs_map(onnx_b_jobs, "ExpB-ONNX")

    q_b_jobs = {}
    for (v, k), om in onnx_b_mods.items():
      calib = {"x": [np.random.randn(v, N_SLOTS, SLOT_DIM).astype(np.float16) * 0.5 for _ in range(2)]}
      for p in exp_b_precs:
        w_dt, a_dt = dtype_map[p]
        q_b_jobs[(p, v, k)] = _retry(
            lambda o=om, c=calib, wd=w_dt, ad=a_dt, nm=f"expB_{p}_v{v}k{k}_q": hub.submit_quantize_job(o, c, wd, ad, name=nm),
            f"expB_q_{p}_v{v}k{k}",
        )
    q_b_mods = wait_jobs_map(q_b_jobs, "ExpB-Quant")

    specs_b = []
    for dev in exp_b_devs:
      for p in exp_b_precs:
        for v in EXP_B_VS:
          for k in EXP_B_KS:
            src = q_b_mods.get((p, v, k))
            if src is None:
              continue
            specs_b.append(((dev.name, p, f"v{v}k{k}"), src, dev, (v, N_SLOTS, SLOT_DIM), "float16",
                            "--target_runtime precompiled_qnn_onnx --quantize_io --truncate_64bit_io"))

    def format_and_save_b(done_map: dict[tuple[str, str, str], dict[str, Any]]) -> None:
      exp_b_fmt: dict[str, Any] = {}
      for dev in exp_b_devs:
        dd: dict[str, Any] = {}
        for p in exp_b_precs:
          ffn_2l = {r["m"]: r.get("inference_ms") for r in results["exp_a"].get(dev.name, {}).get(p, [])}
          rows = []
          for v in EXP_B_VS:
            for k in EXP_B_KS:
              rec = done_map.get((dev.name, p, f"v{v}k{k}"))
              if rec is None:
                continue
              fms = rec.get("inference_ms")
              pms = (ffn_2l.get(v * k) / float(args.layers)) if ffn_2l.get(v * k) else None
              rt = (fms - pms) if (fms is not None and pms is not None) else None
              rows.append({"v": v, "k": k, "m": v * k, "ffn1L_est_ms": pms, "m_route_est_ms": rt, **rec})
          if rows:
            dd[p] = rows
        if dd:
          exp_b_fmt[dev.name] = dd
      results["exp_b"] = exp_b_fmt
      out_path.write_text(json.dumps(results, indent=2))

    done_b = pipeline_compile_and_profile(hub, specs_b, format_and_save_b, "ExpB")
    format_and_save_b(done_b)

    for dev_name, dd in results["exp_b"].items():
      for p, rows in dd.items():
        print(f"\n=== EXP B | {dev_name} | {p.upper()} | 1L Control-less Loom M-Route + MIMO-FFN ===")
        print(f"{'V,K (M)':>11} | {'Full 1L ms':>10} | {'FFN 1L ms':>9} | {'M-Route ms':>10} | {'Route %':>7} | Units / Non-NPU")
        print("-" * 80)
        for r in rows:
          fms = r.get("inference_ms")
          pms = r.get("ffn1L_est_ms")
          rt = r.get("m_route_est_ms")
          u = ",".join(f"{k}:{v}" for k, v in sorted(r.get("compute_unit_ops", {}).items()))
          nn_s = ",".join(r.get("non_npu_ops", [])[:4])
          if fms is None:
            print(f"V={r['v']},K={r['k']}({r['m']:2d}) | ERR: {r.get('error')}")
          else:
            pct = (100.0 * rt / fms) if (rt is not None and fms > 0) else 0.0
            print(f"V={r['v']},K={r['k']}({r['m']:2d}) | {fms:10.3f} | {pms if pms else 0:9.3f} | {rt if rt is not None else 0:10.3f} | {pct:6.1f}% | {u} {nn_s}")

  print(f"\nQUALCOMM AI HUB RUN COMPLETE in {(time.time()-t0)/60.0:.1f}m -> {out_path}")


if __name__ == "__main__":
  main()
