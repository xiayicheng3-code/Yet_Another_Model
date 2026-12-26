"""Fused Strict-FP32 Triton Kernels for Control-less Loom (`PerSlotRMSNorm + MRead` & `MWrite + DepthScaledUpdate`).

Designed specifically for NVIDIA T4 (`sm_75`) & H100/B200 with `S = 12` slots x `D = 96` (or `128`) dims:
  1. `fused_per_slot_norm_mread(m_f32, ports_f32, eps)`:
       Computes `M_n = PerSlotRMSNorm(M)` and `out = einsum("btps,btsd->btpd", ports, M_n)` in ONE
       SRAM-resident pass without materializing `M_n [B, T, S, D]` in HBM (neither forward nor backward!).
       Avoids `tl.dot` (which requires M,N,K >= 16 on sm_75) by unrolling over `S` (`constexpr`).
  2. `fused_mwrite_depth_scaled(m_f32, wk_f32, wv_f32, post_scale_f32, alpha, beta, eps)`:
       Computes `delta_m = einsum("btps,btpd->btsd", wk, wv)`, Frobenius RMSNorm over `(S, D)`,
       per-dim `post_scale`, and `alpha * M + beta * delta_norm` in ONE SRAM-resident pass without
       materializing `delta_m` or `delta_norm` in HBM (recomputes `delta_m` in registers during backward!).

Both kernels stay 100% strict FP32 internally (exact mathematical parity with PyTorch reference!) and
include a fast startup `verify_triton_kernels(device)` self-test checking forward + backward gradients
against eager PyTorch before enabling them on a headless Kaggle run.
"""

from __future__ import annotations

import math
import torch

try:
  import triton
  import triton.language as tl

  _HAS_TRITON = True
except ImportError:
  triton = None  # type: ignore[assignment]
  tl = None  # type: ignore[assignment]
  _HAS_TRITON = False


def has_triton() -> bool:
  return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:

  @triton.jit
  def _norm_mread_fwd_kernel(
      M_ptr,
      P_ptr,
      Out_ptr,
      InvRms_ptr,
      N,
      S: tl.constexpr,
      P: tl.constexpr,
      D: tl.constexpr,
      BLOCK_D: tl.constexpr,
      eps,
  ):
    """One program per token `t`: loads M[t, S, D] once, normalizes per-slot, writes Out[t, P, D] + InvRms[t, S]."""
    t = tl.program_id(0)
    if t >= N:
      return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    # First pass: compute and store inv_rms[t, s], accumulate Out[t, p, :] across s
    # Loop over p in blocks of 1? Better: iterate p outer or s outer.
    # For P <= 18, S = 12, D = 96: load M_n[s, d] inside s-loop? Wait: Triton can't index dynamic 2D reg array
    # by scalar without mask; instead load M[t, s, d] in 2D tile [BLOCK_S, BLOCK_D]!
    offs_s = tl.arange(0, 16)
    s_mask = offs_s < S
    m_ptrs = M_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    m_tile = tl.load(m_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    # Per-slot RMSNorm along D
    sq = tl.sum(m_tile * m_tile, axis=1) / D  # [16]
    inv_rms = tl.rsqrt(sq + eps)              # [16]
    tl.store(InvRms_ptr + t * S + offs_s, inv_rms, mask=s_mask)
    m_norm = m_tile * inv_rms[:, None]        # [16, BLOCK_D]

    # Compute each output port p = 0..P-1 right from SRAM/register `m_norm`
    p_base = P_ptr + t * (P * S)
    o_base = Out_ptr + t * (P * D)
    for p in tl.static_range(P):
      w_p = tl.load(p_base + p * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)  # [16]
      out_p = tl.sum(m_norm * w_p[:, None], axis=0)                                   # [BLOCK_D]
      tl.store(o_base + p * D + offs_d, out_p, mask=d_mask)

  @triton.jit
  def _norm_mread_bwd_kernel(
      M_ptr,
      P_ptr,
      InvRms_ptr,
      GO_ptr,
      GM_ptr,
      GP_ptr,
      N,
      S: tl.constexpr,
      P: tl.constexpr,
      D: tl.constexpr,
      BLOCK_D: tl.constexpr,
  ):
    """Fused backward for `PerSlotRMSNorm + MRead`: 1 program per token `t`, zero saved `M_n`."""
    t = tl.program_id(0)
    if t >= N:
      return
    offs_s = tl.arange(0, 16)
    s_mask = offs_s < S
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    m_ptrs = M_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    m_tile = tl.load(m_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    inv_rms = tl.load(InvRms_ptr + t * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)
    m_norm = m_tile * inv_rms[:, None]  # [16, BLOCK_D]

    gm_norm = tl.zeros((16, BLOCK_D), dtype=tl.float32)
    p_base = P_ptr + t * (P * S)
    go_base = GO_ptr + t * (P * D)
    gp_base = GP_ptr + t * (P * S)

    for p in tl.static_range(P):
      go_p = tl.load(go_base + p * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)  # [BLOCK_D]
      w_p = tl.load(p_base + p * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)    # [16]
      # grad_ports[t, p, s] = sum_d go_p[d] * m_norm[s, d]
      gp_p = tl.sum(m_norm * go_p[None, :], axis=1)                                    # [16]
      tl.store(gp_base + p * S + offs_s, gp_p, mask=s_mask)
      # grad_m_norm[s, d] += w_p[s] * go_p[d]
      gm_norm += w_p[:, None] * go_p[None, :]

    # Exact Per-Slot RMSNorm backward: grad_M = inv_rms * (gm_norm - m_norm * mean_d(gm_norm * m_norm))
    dot = tl.sum(gm_norm * m_norm, axis=1) / D  # [16]
    gm = inv_rms[:, None] * (gm_norm - m_norm * dot[:, None])
    gm_ptrs = GM_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    tl.store(gm_ptrs, gm, mask=s_mask[:, None] & d_mask[None, :])

  @triton.jit
  def _mwrite_depth_scaled_fwd_kernel(
      M_ptr,
      WK_ptr,
      WV_ptr,
      Scale_ptr,
      Out_ptr,
      InvRms_ptr,
      N,
      S: tl.constexpr,
      P: tl.constexpr,
      D: tl.constexpr,
      BLOCK_D: tl.constexpr,
      alpha,
      beta,
      eps,
  ):
    """Fused `MWrite + FrobeniusRMSNorm + PostScale + DepthScaledUpdate` in ONE SRAM pass per token."""
    t = tl.program_id(0)
    if t >= N:
      return
    offs_s = tl.arange(0, 16)
    s_mask = offs_s < S
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    delta_m = tl.zeros((16, BLOCK_D), dtype=tl.float32)
    wk_base = WK_ptr + t * (P * S)
    wv_base = WV_ptr + t * (P * D)
    for p in tl.static_range(P):
      wk_p = tl.load(wk_base + p * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)
      wv_p = tl.load(wv_base + p * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
      delta_m += wk_p[:, None] * wv_p[None, :]

    # Frobenius RMS over (S, D)
    sq_sum = tl.sum(delta_m * delta_m)
    inv_rms = tl.rsqrt(sq_sum / (S * D) + eps)
    tl.store(InvRms_ptr + t, inv_rms)

    scale = tl.load(Scale_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    m_ptrs = M_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    m_in = tl.load(m_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    m_out = alpha * m_in + beta * (delta_m * inv_rms) * scale[None, :]
    out_ptrs = Out_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    tl.store(out_ptrs, m_out, mask=s_mask[:, None] & d_mask[None, :])

  @triton.jit
  def _mwrite_depth_scaled_bwd_kernel(
      WK_ptr,
      WV_ptr,
      Scale_ptr,
      InvRms_ptr,
      GO_ptr,
      GWK_ptr,
      GWV_ptr,
      GScaleTok_ptr,
      N,
      S: tl.constexpr,
      P: tl.constexpr,
      D: tl.constexpr,
      BLOCK_D: tl.constexpr,
      beta,
  ):
    """Fused backward for `MWrite + DepthScaledUpdate`: recomputes `delta_m` in registers, zero saved `delta_m`."""
    t = tl.program_id(0)
    if t >= N:
      return
    offs_s = tl.arange(0, 16)
    s_mask = offs_s < S
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    delta_m = tl.zeros((16, BLOCK_D), dtype=tl.float32)
    wk_base = WK_ptr + t * (P * S)
    wv_base = WV_ptr + t * (P * D)
    for p in tl.static_range(P):
      wk_p = tl.load(wk_base + p * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)
      wv_p = tl.load(wv_base + p * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
      delta_m += wk_p[:, None] * wv_p[None, :]

    inv_rms = tl.load(InvRms_ptr + t).to(tl.float32)
    d_hat = delta_m * inv_rms  # [16, BLOCK_D]

    scale = tl.load(Scale_ptr + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    go_ptrs = GO_ptr + t * (S * D) + offs_s[:, None] * D + offs_d[None, :]
    go = tl.load(go_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    # Per-token contribution to grad_post_scale[d] = sum_s (beta * go[s, d] * d_hat[s, d])
    gs_tok = tl.sum(beta * go * d_hat, axis=0)  # [BLOCK_D]
    tl.store(GScaleTok_ptr + t * D + offs_d, gs_tok, mask=d_mask)

    # Frobenius RMSNorm backward on delta_m
    g_dhat = beta * go * scale[None, :]
    dot = tl.sum(g_dhat * d_hat) / (S * D)
    g_delta = inv_rms * (g_dhat - d_hat * dot)  # [16, BLOCK_D]
    # Mask padding slots/dims explicitly so dot products stay exact
    g_delta = tl.where(s_mask[:, None] & d_mask[None, :], g_delta, 0.0)

    gwk_base = GWK_ptr + t * (P * S)
    gwv_base = GWV_ptr + t * (P * D)
    for p in tl.static_range(P):
      wk_p = tl.load(wk_base + p * S + offs_s, mask=s_mask, other=0.0).to(tl.float32)
      wv_p = tl.load(wv_base + p * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
      gwk_p = tl.sum(g_delta * wv_p[None, :], axis=1)  # [16]
      gwv_p = tl.sum(g_delta * wk_p[:, None], axis=0)  # [BLOCK_D]
      tl.store(gwk_base + p * S + offs_s, gwk_p, mask=s_mask)
      tl.store(gwv_base + p * D + offs_d, gwv_p, mask=d_mask)


class _FusedNormMReadFn(torch.autograd.Function):
  @staticmethod
  def forward(ctx, m_f32: torch.Tensor, ports_f32: torch.Tensor, eps: float):
    bsz, t_len, s_dim, d_dim = m_f32.shape
    p_dim = ports_f32.shape[2]
    n_tok = bsz * t_len
    m_c = m_f32.float().contiguous()
    p_c = ports_f32.float().contiguous()
    out = torch.empty((bsz, t_len, p_dim, d_dim), device=m_c.device, dtype=torch.float32)
    inv_rms = torch.empty((n_tok, s_dim), device=m_c.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(d_dim)
    _norm_mread_fwd_kernel[(n_tok,)](
        m_c, p_c, out, inv_rms, n_tok,
        S=s_dim, P=p_dim, D=d_dim, BLOCK_D=block_d, eps=eps,
        num_warps=4,
    )
    ctx.save_for_backward(m_c, p_c, inv_rms)
    ctx.dims = (s_dim, p_dim, d_dim, block_d)
    return out

  @staticmethod
  def backward(ctx, grad_out: torch.Tensor):
    m_c, p_c, inv_rms = ctx.saved_tensors
    s_dim, p_dim, d_dim, block_d = ctx.dims
    bsz, t_len = m_c.shape[0], m_c.shape[1]
    n_tok = bsz * t_len
    go_c = grad_out.float().contiguous()
    gm = torch.empty_like(m_c)
    gp = torch.empty_like(p_c)
    _norm_mread_bwd_kernel[(n_tok,)](
        m_c, p_c, inv_rms, go_c, gm, gp, n_tok,
        S=s_dim, P=p_dim, D=d_dim, BLOCK_D=block_d,
        num_warps=4,
    )
    return gm, gp, None


class _FusedMWriteDepthScaledFn(torch.autograd.Function):
  @staticmethod
  def forward(
      ctx,
      m_f32: torch.Tensor,
      wk_f32: torch.Tensor,
      wv_f32: torch.Tensor,
      post_scale: torch.Tensor,
      write_idx: int,
      eps: float,
  ):
    bsz, t_len, s_dim, d_dim = m_f32.shape
    p_dim = wk_f32.shape[2]
    n_tok = bsz * t_len
    n_val = float(write_idx)
    alpha = math.sqrt((n_val - 1.0) / n_val)
    beta = 1.0 / math.sqrt(n_val)

    m_c = m_f32.float().contiguous()
    wk_c = wk_f32.float().contiguous()
    wv_c = wv_f32.float().contiguous()
    sc_c = post_scale.float().contiguous()
    out = torch.empty_like(m_c)
    inv_rms = torch.empty((n_tok,), device=m_c.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(d_dim)

    _mwrite_depth_scaled_fwd_kernel[(n_tok,)](
        m_c, wk_c, wv_c, sc_c, out, inv_rms, n_tok,
        S=s_dim, P=p_dim, D=d_dim, BLOCK_D=block_d,
        alpha=alpha, beta=beta, eps=eps,
        num_warps=4,
    )
    ctx.save_for_backward(wk_c, wv_c, sc_c, inv_rms)
    ctx.dims = (bsz, t_len, s_dim, p_dim, d_dim, block_d, alpha, beta)
    return out

  @staticmethod
  def backward(ctx, grad_out: torch.Tensor):
    wk_c, wv_c, sc_c, inv_rms = ctx.saved_tensors
    bsz, t_len, s_dim, p_dim, d_dim, block_d, alpha, beta = ctx.dims
    n_tok = bsz * t_len
    go_c = grad_out.float().contiguous()

    gm = go_c * alpha
    gwk = torch.empty_like(wk_c)
    gwv = torch.empty_like(wv_c)
    gsc_tok = torch.empty((n_tok, d_dim), device=go_c.device, dtype=torch.float32)

    _mwrite_depth_scaled_bwd_kernel[(n_tok,)](
        wk_c, wv_c, sc_c, inv_rms, go_c, gwk, gwv, gsc_tok, n_tok,
        S=s_dim, P=p_dim, D=d_dim, BLOCK_D=block_d, beta=beta,
        num_warps=4,
    )
    gsc = gsc_tok.sum(dim=0)
    return gm, gwk, gwv, gsc, None, None


_compiler_disable = getattr(getattr(torch, "compiler", None), "disable", lambda fn: fn)


@_compiler_disable
def triton_per_slot_norm_mread(m_f32: torch.Tensor, ports_f32: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  return _FusedNormMReadFn.apply(m_f32, ports_f32, eps)


@_compiler_disable
def triton_mwrite_depth_scaled(
    m_f32: torch.Tensor,
    wk_f32: torch.Tensor,
    wv_f32: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float = 1e-5,
) -> torch.Tensor:
  return _FusedMWriteDepthScaledFn.apply(m_f32, wk_f32, wv_f32, post_scale, write_idx, eps)


def verify_triton_kernels(device: torch.device, s_dim: int = 12, d_dim: int = 96, p_dim: int = 12) -> tuple[bool, str]:
  """Fast (<20ms) exactness check of Triton fwd+bwd against PyTorch reference before training."""
  if not has_triton() or device.type != "cuda" or s_dim > 16 or d_dim > 128:
    return False, f"unsupported (has_triton={_HAS_TRITON}, device={device}, S={s_dim}, D={d_dim})"
  try:
    torch.manual_seed(123)
    m0 = torch.randn(2, 8, s_dim, d_dim, device=device, dtype=torch.float32, requires_grad=True)
    p0 = torch.randn(2, 8, p_dim, s_dim, device=device, dtype=torch.float32, requires_grad=True)
    m1 = m0.detach().clone().requires_grad_(True)
    p1 = p0.detach().clone().requires_grad_(True)

    # 1. Verify Norm + MRead
    m_n_ref = m0 * torch.rsqrt(m0.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    y_ref = torch.einsum("btps,btsd->btpd", p0, m_n_ref)
    y_tri = triton_per_slot_norm_mread(m1, p1, 1e-5)
    g = torch.randn_like(y_ref)
    (y_ref * g).sum().backward()
    (y_tri * g).sum().backward()

    err_r_fwd = (y_ref - y_tri).abs().max().item()
    err_r_gm = (m0.grad - m1.grad).abs().max().item()
    err_r_gp = (p0.grad - p1.grad).abs().max().item()

    # 2. Verify MWrite + DepthScaledUpdate
    mw0 = torch.randn(2, 8, s_dim, d_dim, device=device, dtype=torch.float32, requires_grad=True)
    wk0 = torch.randn(2, 8, p_dim, s_dim, device=device, dtype=torch.float32, requires_grad=True)
    wv0 = torch.randn(2, 8, p_dim, d_dim, device=device, dtype=torch.float32, requires_grad=True)
    sc0 = torch.randn(d_dim, device=device, dtype=torch.float32, requires_grad=True)
    mw1 = mw0.detach().clone().requires_grad_(True)
    wk1 = wk0.detach().clone().requires_grad_(True)
    wv1 = wv0.detach().clone().requires_grad_(True)
    sc1 = sc0.detach().clone().requires_grad_(True)

    dm_ref = torch.einsum("btps,btpd->btsd", wk0, wv0)
    inv_ref = torch.rsqrt(dm_ref.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-5)
    alpha = math.sqrt(4.0 / 5.0)
    beta = 1.0 / math.sqrt(5.0)
    out_ref = alpha * mw0 + beta * dm_ref * inv_ref * sc0.view(1, 1, 1, -1)
    out_tri = triton_mwrite_depth_scaled(mw1, wk1, wv1, sc1, 5, 1e-5)
    gw = torch.randn_like(out_ref)
    (out_ref * gw).sum().backward()
    (out_tri * gw).sum().backward()

    err_w_fwd = (out_ref - out_tri).abs().max().item()
    err_w_gm = (mw0.grad - mw1.grad).abs().max().item()
    err_w_gwk = (wk0.grad - wk1.grad).abs().max().item()
    err_w_gwv = (wv0.grad - wv1.grad).abs().max().item()
    err_w_gsc = (sc0.grad - sc1.grad).abs().max().item()

    max_err = max(err_r_fwd, err_r_gm, err_r_gp, err_w_fwd, err_w_gm, err_w_gwk, err_w_gwv, err_w_gsc)
    if not math.isfinite(max_err) or max_err > 1e-3:
      return False, f"parity error too high: max_err={max_err:.2e}"
    return True, f"PASS (max_err={max_err:.2e})"
  except Exception as exc:
    return False, f"exception: {exc}"
