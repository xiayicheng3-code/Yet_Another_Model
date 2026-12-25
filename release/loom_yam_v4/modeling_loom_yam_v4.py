"""Standalone Pure-PyTorch CPU / CUDA / MPS Runtime for Loom-YAM v4 (60M-E51M-A86M-N20B).

Zero JAX / Flax / Orbax dependencies. Supports:
  - Exact parallel prefill (`forward` / `prefill`) with YaRN + `mscale` long-context extrapolation
  - Exact O(1)-per-step autoregressive decoding (`step` / `generate`) with 2.0 KiB/tok global KV cache,
    rolling SWA-256 local KV ring buffers, and O(1) Mamba-3 MIMO recurrent states
  - Host-RAM OS-mmapped Qwen4 Donor Embedding + NF4_G32 External Engram (0 GiB GPU VRAM!)
  - Native execution on CPU (`float32`/`bfloat16`), NVIDIA CUDA (`bfloat16`/`float32`), and Apple MPS (`float32`/`float16`)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class LoomYAMv4Config:
  vocab_size: int = 8192
  eos_token_id: int = 256
  seq_len: int = 2048
  chunk_size: int = 256
  d_model: int = 512
  d_ff: int = 1280
  n_trunk_blocks: int = 3
  trunk_block_schedule: tuple[int, ...] = (0, 1, 2, 1, 2, 1, 2)
  n_coda_layers: int = 3
  n_global_kv_groups: int = 4
  trunk_kv_group_of_block: tuple[int, ...] = (0, 1, 2)
  kv_write_after_exec_blocks: tuple[int, ...] = (6, 6, 6, 6)
  kv_write_point: str = "post_block"
  coda_kv_group_of_layer: tuple[int, ...] = (3, 3, 3)
  use_value_embeddings: bool = True
  loom_d_k: int = 16
  loom_ctrl_rank: int = 128
  loom_dyn_gate_init_bias: float = -2.0
  loom_mshift_at_block_start: bool = True
  mamba3_d_state: int = 64
  mamba3_expand: int = 2
  mamba3_headdim: int = 128
  mamba3_ngroups: int = 1
  mamba3_mimo_rank: int = 4
  mamba3_rope_fraction: float = 0.5
  mamba3_a_floor: float = 1e-4
  mamba3_outproj_norm: bool = True
  n_heads: int = 8
  n_kv_heads: int = 2
  n_global_kv_heads: int = 1
  head_dim: int = 128
  rope_fraction: float = 0.25
  rope_theta: float = 10000.0
  rope_yarn_original_max_pos: int = 2048
  rope_yarn_beta_fast: float = 32.0
  rope_yarn_beta_slow: float = 1.0
  rope_yarn_mscale: float = 1.0
  coda_rope: bool = True
  attn_xsa_mode: str = "xsa_relu"
  kv_conv_kernel: int = 4
  ffn_m_writes: int = 4
  ffn_act_cap: float = 8.0
  use_external_engram: bool = True
  external_engram_after_exec_block: int = 0
  external_engram_dim_23: int = 2048
  external_engram_dim_2: int = 1024
  external_engram_m_writes: int = 4
  external_engram_conv_kernel: int = 4
  donor_embed_dim: int = 2048
  tie_embeddings: bool = False
  rms_norm_eps: float = 1e-6
  donor_hf_repo: str = "YichengXia/qwen4-donor-8k"

  @property
  def n_exec_trunk_blocks(self) -> int:
    return len(self.trunk_block_schedule)

  @property
  def mamba3_d_inner(self) -> int:
    return self.d_model * self.mamba3_expand

  @property
  def mamba3_nheads(self) -> int:
    return self.mamba3_d_inner // self.mamba3_headdim

  @property
  def mamba3_num_rope_angles(self) -> int:
    rot = int(self.mamba3_d_state * self.mamba3_rope_fraction)
    return (rot // 2)

  @classmethod
  def from_json(cls, path: str | Path) -> "LoomYAMv4Config":
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    valid = set(cls.__dataclass_fields__.keys())
    kwargs = {}
    for k, v in raw.items():
      if k not in valid:
        continue
      if isinstance(v, list):
        v = tuple(v)
      kwargs[k] = v
    return cls(**kwargs)


# =============================================================================
# Core Math Primitives (exact parity with JAX `yam/nn_ops.py` & `yam/loom_v4.py`)
# =============================================================================
def _rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f32 = x.float()
  inv = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (x_f32 * inv * scale.float()).to(x.dtype)


def _rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f32 = x.float()
  inv = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
  return x_f32 * inv


def _m_frob_norm(m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  m_f32 = m.float()
  inv = torch.rsqrt(m_f32.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
  return m_f32 * inv


def _l2_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f32 = x.float()
  return x_f32 * torch.rsqrt(x_f32.pow(2).sum(dim=-1, keepdim=True) + eps)


def _heavy_tail(x: torch.Tensor) -> torch.Tensor:
  return torch.clamp(x, min=0.0) + torch.reciprocal(1.0 - torch.clamp(x, max=0.0))


def yarn_mscale(scale: float, mscale: float = 1.0) -> float:
  if scale <= 1.0:
    return 1.0
  return 0.1 * float(mscale) * math.log(float(scale)) + 1.0


def compute_rope_inv_freq(
    rot_dim: int,
    theta: float = 10000.0,
    yarn_factor: float = 1.0,
    orig_max_pos: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
  half_rot = rot_dim // 2
  idx = torch.arange(0, half_rot, dtype=torch.float32, device=device)
  base_inv = 1.0 / (theta ** (idx / half_rot))
  if yarn_factor <= 1.0:
    return base_inv

  def _find_dim(num_rot: float) -> float:
    return (rot_dim * math.log(orig_max_pos / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(theta))

  low = max(math.floor(_find_dim(beta_fast)), 0)
  high = min(math.ceil(_find_dim(beta_slow)), half_rot - 1)
  if low == high:
    high = high + 1e-3
  ramp = torch.clamp((idx - low) / (high - low), 0.0, 1.0)
  extrap = 1.0 - ramp
  return (base_inv / float(yarn_factor)) * (1.0 - extrap) + base_inv * extrap


def apply_partial_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_fraction: float,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
  """Apply Partial RoPE to `x [B, T, ..., head_dim]` with `positions [B, T]` or `[T]`."""
  head_dim = x.shape[-1]
  rot_dim = int(head_dim * rope_fraction)
  if rot_dim == 0:
    return x
  half_rot = rot_dim // 2
  pos_f32 = positions.float()
  if pos_f32.ndim == 1:
    angles = pos_f32[:, None] * inv_freq[None, :]
    bcast = (1, x.shape[1]) + (1,) * (x.ndim - 3) + (half_rot,)
    angles = angles.view(bcast)
  else:
    angles = pos_f32[:, :, None] * inv_freq[None, None, :]
    bcast = (x.shape[0], x.shape[1]) + (1,) * (x.ndim - 3) + (half_rot,)
    angles = angles.view(bcast)
  cos = torch.cos(angles)
  sin = torch.sin(angles)
  x_rot = x[..., :rot_dim].float()
  x1, x2 = x_rot[..., :half_rot], x_rot[..., half_rot:]
  y_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
  if rot_dim == head_dim:
    return y_rot
  return torch.cat([y_rot, x[..., rot_dim:]], dim=-1)


def apply_mamba3_rope(u: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
  """Apply data-dependent `R(-theta)` to `u [B, ..., R, H, N]` with `theta [B, ..., H, S_rot]`."""
  s_rot = theta.shape[-1]
  rot_dim = 2 * s_rot
  cos = torch.cos(theta).unsqueeze(-3)
  sin = torch.sin(theta).unsqueeze(-3)
  u_rot = u[..., :rot_dim].float()
  u1, u2 = u_rot[..., :s_rot], u_rot[..., s_rot:]
  y_rot = torch.cat([u1 * cos + u2 * sin, -u1 * sin + u2 * cos], dim=-1).to(u.dtype)
  if rot_dim == u.shape[-1]:
    return y_rot
  return torch.cat([y_rot, u[..., rot_dim:]], dim=-1)


def _depth_scaled_x_update(
    x_f32: torch.Tensor, dx: torch.Tensor, post_scale: torch.Tensor, write_idx: int, eps: float
) -> torch.Tensor:
  n = float(write_idx)
  alpha = math.sqrt((n - 1.0) / n)
  beta = 1.0 / math.sqrt(n)
  return alpha * x_f32.float() + beta * _rms_norm(dx.float(), post_scale, eps)


def _depth_scaled_m_update(
    m_f32: torch.Tensor,
    write_keys: torch.Tensor,
    write_vals: torch.Tensor,
    post_scale: torch.Tensor,
    write_idx: int,
    eps: float,
) -> torch.Tensor:
  delta_m = torch.einsum("bthk,bthd->btkd", write_keys.float(), write_vals.float())
  inv = torch.rsqrt(delta_m.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
  delta_norm = delta_m * inv * post_scale.float().view(1, 1, 1, -1)
  n = float(write_idx)
  alpha = math.sqrt((n - 1.0) / n)
  beta = 1.0 / math.sqrt(n)
  return alpha * m_f32.float() + beta * delta_norm


def _apply_xsa(
    attn_h: torch.Tensor, v_self_h: torch.Tensor, mode: str = "xsa_relu", eps: float = 1e-6
) -> torch.Tensor:
  if mode == "none":
    return attn_h
  bsz, hq, t_len, dh = attn_h.shape
  hkv = v_self_h.shape[1]
  g = hq // hkv
  y_g = attn_h.float().view(bsz, hkv, g, t_len, dh)
  v_f32 = v_self_h.float()
  v_hat = (v_f32 * torch.rsqrt(v_f32.pow(2).sum(dim=-1, keepdim=True) + eps)).unsqueeze(2)
  dot = (y_g * v_hat).sum(dim=-1, keepdim=True)
  coeff = F.relu(dot) if mode == "xsa_relu" else dot
  return (y_g - coeff * v_hat).reshape(bsz, hq, t_len, dh).to(attn_h.dtype)


def _causal_conv1d_short(
    x: torch.Tensor,
    weight: torch.Tensor,
    prev_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Unrolled causal K-tap depthwise conv on `x [B, T, *feat]`, `weight [K, *feat]`."""
  k = weight.shape[0]
  bsz, t_len = x.shape[0], x.shape[1]
  feat_shape = x.shape[2:]
  if prev_state is None:
    prev = torch.zeros((bsz, k - 1, *feat_shape), dtype=x.dtype, device=x.device)
  else:
    prev = prev_state.to(dtype=x.dtype, device=x.device)
  buf = torch.cat([prev, x], dim=1)  # [B, K-1+T, *feat]
  out = torch.zeros_like(x, dtype=torch.float32)
  w_f32 = weight.float()
  for tap in range(k):
    st = (k - 1) - tap
    out = out + buf[:, st : st + t_len].float() * w_f32[tap].unsqueeze(0).unsqueeze(0)
  next_state = buf[:, t_len:]  # [B, K-1, *feat]
  return out.to(x.dtype), next_state


def _dense(x: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
  """Flax-layout linear (`kernel` has shape `[in_dim, out_dim]`)."""
  y = torch.matmul(x, kernel.to(x.dtype))
  if bias is not None:
    y = y + bias.to(y.dtype)
  return y


# =============================================================================
# O(1)-Write Autoregressive Cache (2.0 KiB/tok Global KV + Fixed SWA & SSM)
# =============================================================================
@dataclass
class LoomYAMv4Cache:
  max_seq_len: int
  cur_len: int
  yarn_factor: float
  # Global MQA KV cache: [B, G=4, H_g=1, max_seq_len, d_h=128] -> 2.0 KiB/tok (BF16)!
  k_glob: torch.Tensor
  v_glob: torch.Tensor
  # Rolling SWA-256 local KV per exec block: [B, n_eb=7, H_kv=2, W=256, d_h=128] (fixed 1.75 MiB!)
  loc_k: torch.Tensor
  loc_v: torch.Tensor
  loc_pos: torch.Tensor  # [B, W] stored global positions (or -1 if empty)
  # 4-tap causal conv states
  conv_k: torch.Tensor       # [B, n_eb, 3, H_kv, d_h]
  conv_v: torch.Tensor       # [B, n_eb, 3, H_kv, d_h]
  glob_conv_k: torch.Tensor  # [B, G, 3, H_g, d_h]
  glob_conv_v: torch.Tensor  # [B, G, 3, H_g, d_h]
  engram_conv: torch.Tensor  # [B, 3, d_model]
  # MShift previous-token M state: [B, n_eb, d_k, d_h]
  prev_m_shift: torch.Tensor
  # Mamba-3 MIMO recurrent states (fixed O(1) size per exec block!)
  ssm_state: torch.Tensor    # [B, n_eb, H_m, N, P] FP32
  angle_state: torch.Tensor  # [B, n_eb, H_m, S_rot] FP32
  k_state: torch.Tensor      # [B, n_eb, R, H_m, N]
  v_state: torch.Tensor      # [B, n_eb, H_m, P]

  def global_kv_bytes_used(self) -> int:
    b_per = self.k_glob.element_size()
    # 2 (K+V) * B * G * H_g * cur_len * d_h * b_per
    return 2 * self.k_glob.shape[0] * self.k_glob.shape[1] * self.k_glob.shape[2] * self.cur_len * self.k_glob.shape[4] * b_per


# =============================================================================
# Standalone Loom-YAM v4 Model (PyTorch CPU / CUDA / MPS)
# =============================================================================
class LoomYAMv4ForCausalLM(nn.Module):
  """Exact pure-PyTorch inference runtime for Loom-YAM v4 (60M-E51M-A86M-N20B)."""

  def __init__(self, cfg: LoomYAMv4Config, weights: dict[str, torch.Tensor]) -> None:
    super().__init__()
    self.cfg = cfg
    self.w: dict[str, torch.Tensor] = {}
    for k, v in weights.items():
      self.w[k] = v

  def to_device_and_dtype(self, device: torch.device | str, dtype: torch.dtype) -> "LoomYAMv4ForCausalLM":
    dev = torch.device(device)
    fp32_substrings = (
        "norm", "scale", "bias", "logit", "conv_", "dt_bias", "d_skip",
        "mimo_", "static_ports", "post_", "m_init_scale",
    )
    new_w = {}
    for k, v in self.w.items():
      keep_fp32 = any(s in k for s in fp32_substrings)
      target_dt = torch.float32 if (keep_fp32 or dtype == torch.float32) else dtype
      new_w[k] = v.to(device=dev, dtype=target_dt)
    self.w = new_w
    self._device = dev
    self._dtype = dtype
    return self

  @classmethod
  def from_pretrained(
      cls,
      repo_or_dir: str | Path = "YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B",
      device: str = "auto",
      dtype: str = "auto",
  ) -> "LoomYAMv4ForCausalLM":
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "model.safetensors").is_file():
      local_dir = p
    else:
      from huggingface_hub import snapshot_download

      local_dir = Path(
          snapshot_download(
              repo_id=str(repo_or_dir),
              repo_type="model",
              allow_patterns=["config.json", "model.safetensors"],
          )
      )
    cfg = LoomYAMv4Config.from_json(local_dir / "config.json")
    weights = load_file(str(local_dir / "model.safetensors"))

    if device == "auto":
      if torch.cuda.is_available():
        device = "cuda"
      elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
      else:
        device = "cpu"
    if dtype == "auto":
      if device == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
      else:
        dt = torch.float32
    else:
      dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]

    model = cls(cfg, weights)
    return model.to_device_and_dtype(device, dt)

  def _rope_params(self, yarn_factor: float) -> tuple[torch.Tensor, float]:
    rot_dim = int(self.cfg.head_dim * self.cfg.rope_fraction)
    inv_freq = compute_rope_inv_freq(
        rot_dim,
        theta=self.cfg.rope_theta,
        yarn_factor=yarn_factor,
        orig_max_pos=self.cfg.rope_yarn_original_max_pos,
        beta_fast=self.cfg.rope_yarn_beta_fast,
        beta_slow=self.cfg.rope_yarn_beta_slow,
        device=self._device,
    )
    ms = yarn_mscale(yarn_factor, self.cfg.rope_yarn_mscale)
    attn_scale = (ms * ms) * (self.cfg.head_dim ** -0.5)
    return inv_freq, attn_scale

  def init_cache(
      self,
      batch_size: int = 1,
      max_seq_len: int = 2048,
      kv_dtype: torch.dtype | None = None,
  ) -> LoomYAMv4Cache:
    cfg = self.cfg
    dev = self._device
    dt = self._dtype
    kv_dt = kv_dtype if kv_dtype is not None else dt
    n_eb = cfg.n_exec_trunk_blocks
    n_g = cfg.n_global_kv_groups
    k_pad = max(cfg.kv_conv_kernel - 1, 0)
    e_pad = max(cfg.external_engram_conv_kernel - 1, 0)
    yf = max(1.0, float(max_seq_len) / float(cfg.rope_yarn_original_max_pos))
    return LoomYAMv4Cache(
        max_seq_len=max_seq_len,
        cur_len=0,
        yarn_factor=yf,
        k_glob=torch.zeros((batch_size, n_g, cfg.n_global_kv_heads, max_seq_len, cfg.head_dim), dtype=kv_dt, device=dev),
        v_glob=torch.zeros((batch_size, n_g, cfg.n_global_kv_heads, max_seq_len, cfg.head_dim), dtype=kv_dt, device=dev),
        loc_k=torch.zeros((batch_size, n_eb, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dt, device=dev),
        loc_v=torch.zeros((batch_size, n_eb, cfg.n_kv_heads, cfg.chunk_size, cfg.head_dim), dtype=dt, device=dev),
        loc_pos=torch.full((batch_size, cfg.chunk_size), -1, dtype=torch.long, device=dev),
        conv_k=torch.zeros((batch_size, n_eb, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dt, device=dev),
        conv_v=torch.zeros((batch_size, n_eb, k_pad, cfg.n_kv_heads, cfg.head_dim), dtype=dt, device=dev),
        glob_conv_k=torch.zeros((batch_size, n_g, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dt, device=dev),
        glob_conv_v=torch.zeros((batch_size, n_g, k_pad, cfg.n_global_kv_heads, cfg.head_dim), dtype=dt, device=dev),
        engram_conv=torch.zeros((batch_size, e_pad, cfg.d_model), dtype=dt, device=dev),
        prev_m_shift=torch.zeros((batch_size, n_eb, cfg.loom_d_k, cfg.head_dim), dtype=torch.float32, device=dev),
        ssm_state=torch.zeros((batch_size, n_eb, cfg.mamba3_nheads, cfg.mamba3_d_state, cfg.mamba3_headdim), dtype=torch.float32, device=dev),
        angle_state=torch.zeros((batch_size, n_eb, cfg.mamba3_nheads, cfg.mamba3_num_rope_angles), dtype=torch.float32, device=dev),
        k_state=torch.zeros((batch_size, n_eb, cfg.mamba3_mimo_rank, cfg.mamba3_nheads, cfg.mamba3_d_state), dtype=dt, device=dev),
        v_state=torch.zeros((batch_size, n_eb, cfg.mamba3_nheads, cfg.mamba3_headdim), dtype=dt, device=dev),
    )

  def _eval_ports(self, x: torch.Tensor, prefix: str, idx: int | None) -> torch.Tensor:
    w = self.w
    get = (lambda k: w[f"{prefix}.{k}"][idx]) if idx is not None else (lambda k: w[f"{prefix}.{k}"])
    bsz, t_len, _ = x.shape
    z = _dense(x, get("w_ctrl_down.kernel"))
    z = _rms_norm(z, get("ctrl_norm.scale"), self.cfg.rms_norm_eps)
    dyn_raw = _dense(z, get("w_ports_up.kernel")).view(bsz, t_len, -1, self.cfg.loom_d_k)
    dyn_gate = torch.sigmoid(_dense(z, get("w_dyn_gate.kernel"), get("w_dyn_gate.bias")).float()).unsqueeze(-1)
    dyn_dir = _l2_normalize_last(dyn_raw, self.cfg.rms_norm_eps)
    static_dir = _l2_normalize_last(get("static_ports"), self.cfg.rms_norm_eps).view(1, 1, -1, self.cfg.loom_d_k)
    static_gate = torch.sigmoid(get("static_gate_logits").float()).view(1, 1, -1, 1)
    return (dyn_gate * dyn_dir + static_gate * static_dir).to(x.dtype)

  def _eval_ffn(self, x_f32: torch.Tensor, prefix: str, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    w = self.w
    x_n = _rms_norm(x_f32.to(self._dtype), w[f"{prefix}.ffn_norm.scale"][idx], cfg.rms_norm_eps)
    h_gate = _dense(x_n, w[f"{prefix}.w_gate.kernel"][idx])
    h_up = _dense(x_n, w[f"{prefix}.w_up.kernel"][idx])
    if cfg.ffn_act_cap > 0.0:
      cap = cfg.ffn_act_cap
      h_gate = (cap * torch.tanh(h_gate.float() / cap)).to(self._dtype)
      h_up = (cap * torch.tanh(h_up.float() / cap)).to(self._dtype)
    h = F.silu(h_gate) * h_up
    fused = _dense(h, w[f"{prefix}.w_down_fused.kernel"][idx])
    bsz, t_len, _ = x_f32.shape
    dx = fused[..., : cfg.d_model]
    m_vals = fused[..., cfg.d_model :].view(bsz, t_len, cfg.ffn_m_writes, cfg.head_dim)
    return dx, m_vals

  def _eval_mamba3_seq(
      self,
      u: torch.Tensor,
      phys_b: int,
      h_prev: torch.Tensor,
      angle_prev: torch.Tensor,
      k_prev: torch.Tensor,
      v_prev_raw: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Mamba-3 MIMO forward for arbitrary sequence length `T >= 1` (single-doc causal)."""
    cfg = self.cfg
    w = self.w
    p = "trunk.trunk_cores.mamba"
    bsz, t_len, _ = u.shape
    d_inner = cfg.mamba3_d_inner
    n = cfg.mamba3_d_state
    dh = cfg.mamba3_headdim
    nh = cfg.mamba3_nheads
    ng = cfg.mamba3_ngroups
    r = cfg.mamba3_mimo_rank
    s_rot = cfg.mamba3_num_rope_angles
    bc_dim = n * ng * r

    proj = _dense(u, w[f"{p}.in_proj.kernel"][phys_b])
    i0 = d_inner
    i1 = i0 + d_inner
    i2 = i1 + bc_dim
    i3 = i2 + bc_dim
    i4 = i3 + nh
    i5 = i4 + nh
    i6 = i5 + nh

    z = proj[..., :i0].view(bsz, t_len, nh, dh)
    x = proj[..., i0:i1].view(bsz, t_len, nh, dh)
    b_raw = proj[..., i1:i2].view(bsz, t_len, r, ng, n)
    c_raw = proj[..., i2:i3].view(bsz, t_len, r, ng, n)
    dd_dt = proj[..., i3:i4].float()
    dd_a = proj[..., i4:i5].float()
    trap_raw = proj[..., i5:i6].float()
    angles_raw = proj[..., i6 : i6 + s_rot].float()

    a_val = -torch.clamp(_heavy_tail(dd_a), min=cfg.mamba3_a_floor)
    dt = F.softplus(dd_dt + w[f"{p}.dt_bias"][phys_b].float().view(1, 1, nh))
    adt = a_val * dt
    lam = torch.sigmoid(trap_raw)

    b_norm = _rms_norm(b_raw, w[f"{p}.b_norm_scale"][phys_b], eps=1e-5)
    c_norm = _rms_norm(c_raw, w[f"{p}.c_norm_scale"][phys_b], eps=1e-5)
    if ng < nh:
      rep = nh // ng
      b_norm = b_norm.repeat_interleave(rep, dim=3)
      c_norm = c_norm.repeat_interleave(rep, dim=3)

    b_bias = w[f"{p}.b_bias"][phys_b].transpose(0, 1).view(1, 1, r, nh, n).to(b_norm.dtype)
    c_bias = w[f"{p}.c_bias"][phys_b].transpose(0, 1).view(1, 1, r, nh, n).to(c_norm.dtype)
    b_bar = b_norm + b_bias
    c_bar = c_norm + c_bias

    # Cumulative rotary phase
    dtheta = dt.unsqueeze(-1) * angles_raw.unsqueeze(-2)  # [B, T, H, S_rot]
    theta = torch.cumsum(dtheta, dim=1) + angle_prev.float().unsqueeze(1)
    next_angle = theta[:, -1]

    k_all = apply_mamba3_rope(b_bar, theta)  # [B, T, R, H, N]
    q_all = apply_mamba3_rope(c_bar, theta)

    mimo_x = w[f"{p}.mimo_x"][phys_b].transpose(0, 1).to(x.dtype)  # [R, H, P]
    v_all = x.unsqueeze(2) * mimo_x.view(1, 1, r, nh, dh)         # [B, T, R, H, P]
    v_prev = v_prev_raw.to(x.dtype).unsqueeze(1) * mimo_x.unsqueeze(0)  # [B, R, H, P]

    alpha = torch.exp(adt)                # [B, T, H]
    gamma = lam * dt
    beta = (1.0 - lam) * dt * alpha
    d_skip = w[f"{p}.d_skip"][phys_b].float().view(1, 1, nh, 1)

    # Exact rank-R recurrence (fast for both T=1 decode & T<=8K prefill!)
    h_cur = h_prev.float()
    k_p = k_prev.to(k_all.dtype)
    v_p = v_prev
    ys = []
    for t in range(t_len):
      k_t = k_all[:, t]
      v_t = v_all[:, t]
      q_t = q_all[:, t]
      u_prev = torch.einsum("brhn,brhp->bhnp", k_p.float(), v_p.float())
      u_curr = torch.einsum("brhn,brhp->bhnp", k_t.float(), v_t.float())
      a_t = alpha[:, t].view(bsz, nh, 1, 1)
      b_t = beta[:, t].view(bsz, nh, 1, 1)
      g_t = gamma[:, t].view(bsz, nh, 1, 1)
      h_cur = a_t * h_cur + b_t * u_prev + g_t * u_curr
      y_t = torch.einsum("brhn,bhnp->brhp", q_t.float(), h_cur) + d_skip * v_t.float()
      ys.append(y_t.to(u.dtype))
      k_p = k_t
      v_p = v_t
    y_r = torch.stack(ys, dim=1)  # [B, T, R, H, P]

    # Postprocess + MIMO reduction + out_proj
    z_r = torch.einsum("bthp,hrp->btrhp", z, w[f"{p}.mimo_z"][phys_b].to(z.dtype))
    if cfg.mamba3_outproj_norm:
      y_n = _rms_norm(y_r, w[f"{p}.out_norm_scale"][phys_b].view(1, 1, 1, nh, dh), eps=1e-5)
      y_g = y_n * F.silu(z_r)
    else:
      y_g = y_r * F.silu(z_r)
    y_m = torch.einsum("btrhp,hrp->bthp", y_g.float(), w[f"{p}.mimo_o"][phys_b].float()).to(u.dtype)
    out = _dense(y_m.reshape(bsz, t_len, d_inner), w[f"{p}.out_proj.kernel"][phys_b])
    return out, h_cur, next_angle, k_all[:, -1], x[:, -1]

  def _eval_ext_engram(
      self,
      x_f32: torch.Tensor,
      m_f32: torch.Tensor,
      engram_23: torch.Tensor,
      prev_conv: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = self.cfg
    w = self.w
    p = "trunk.ext_engram"
    dt = self._dtype
    eps = cfg.rms_norm_eps
    e23 = engram_23.to(device=self._device, dtype=dt)
    e2 = e23[..., : cfg.external_engram_dim_2]

    x_n = _rms_norm(x_f32.to(dt), w[f"{p}.x_norm.scale"], eps).float()
    e23_n = _rms_norm(e23, w[f"{p}.e23_norm.scale"], eps)
    e2_n = _rms_norm(e2, w[f"{p}.e2_norm.scale"], eps)

    k23 = _dense(e23_n, w[f"{p}.w_k23.kernel"])
    v23 = _dense(e23_n, w[f"{p}.w_v23.kernel"])
    g23 = torch.sigmoid((x_n * _rms_norm_no_weight(k23, eps)).sum(dim=-1, keepdim=True) / math.sqrt(cfg.d_model))

    k2 = _dense(e2_n, w[f"{p}.w_k2.kernel"])
    v2 = _dense(e2_n, w[f"{p}.w_v2.kernel"])
    g2 = torch.sigmoid((x_n * _rms_norm_no_weight(k2, eps)).sum(dim=-1, keepdim=True) / math.sqrt(cfg.d_model))

    v_clean = (g23 * v23.float() + g2 * v2.float()).to(dt)
    conv_out, next_conv = _causal_conv1d_short(v_clean, w[f"{p}.conv_engram"], prev_conv)
    delta = F.silu(conv_out.float())
    x_out = x_f32.float() + delta

    if cfg.external_engram_m_writes > 0:
      bsz, t_len, _ = x_f32.shape
      m_vals = _dense(delta.to(dt), w[f"{p}.delta_to_m.kernel"]).view(
          bsz, t_len, cfg.external_engram_m_writes, cfg.head_dim
      )
      m_keys = self._eval_ports(x_out.to(dt), f"{p}.engram_mwrite_ports", None)
      dm = torch.einsum("bthk,bthd->btkd", m_keys.float(), m_vals.float())
      m_out = m_f32.float() + dm
    else:
      m_out = m_f32
    return x_out, m_out, next_conv

  @torch.no_grad()
  def forward_with_cache(
      self,
      input_ids: torch.Tensor,
      cache: LoomYAMv4Cache,
      donor_embed: torch.Tensor | None = None,
      engram_23: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Process `T >= 1` tokens (prefill OR single-token decode), updating `cache` in-place.

    Mathematically identical between multi-token prefill and 1-token-at-a-time streaming decode!
    Returns `logits [B, T, vocab_size]` in FP32.
    """
    cfg = self.cfg
    w = self.w
    dt = self._dtype
    dev = self._device
    eps = cfg.rms_norm_eps
    bsz, t_len = input_ids.shape
    if t_len > cfg.chunk_size:
      return self.prefill(input_ids, cache, donor_embed=donor_embed, engram_23=engram_23)
    start_pos = cache.cur_len
    if start_pos + t_len > cache.max_seq_len:
      raise ValueError(f"Sequence length {start_pos + t_len} exceeds cache.max_seq_len={cache.max_seq_len}")

    input_ids = input_ids.to(device=dev, dtype=torch.long)
    positions = torch.arange(start_pos, start_pos + t_len, dtype=torch.long, device=dev)  # [T]
    inv_freq, attn_scale = self._rope_params(cache.yarn_factor)

    # 1. Token embedding + optional Donor Embedding
    tok_emb = F.embedding(input_ids, w["tok_emb.embedding"].to(dt))
    if cfg.donor_embed_dim > 0 and donor_embed is not None:
      de = donor_embed.to(device=dev, dtype=dt)
      tok_emb = tok_emb + _dense(_rms_norm(de, w["donor_norm.scale"], eps), w["donor_proj.kernel"])

    # Write n = 1 initial x & M streams
    x_f32 = _rms_norm(tok_emb, w["trunk.emb_norm.scale"], eps).float()
    m_raw = _dense(tok_emb, w["trunk.m_init_proj.kernel"]).view(bsz, t_len, cfg.loom_d_k, cfg.head_dim).float()
    m_stream = _m_frob_norm(m_raw, eps) * w["trunk.m_init_scale"].float().view(1, 1, 1, -1)

    # Per-group Value Embeddings: [G, B, T, d_h]
    ve_all = w["trunk.ve_tables"][:, input_ids].to(dt) if cfg.use_value_embeddings else None

    if cfg.use_external_engram and engram_23 is None:
      engram_23 = torch.zeros((bsz, t_len, cfg.external_engram_dim_23), dtype=dt, device=dev)

    # 2. Trunk execution across 7 looped exec blocks (0, 1, 2, 1, 2, 1, 2)
    hq, hkv, dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    W = cfg.chunk_size
    g_loc = hq // hkv
    g_glob = hq // cfg.n_global_kv_heads

    for e_idx, phys_b in enumerate(cfg.trunk_block_schedule):
      kv_g = cfg.trunk_kv_group_of_block[phys_b]
      w_start = 2 + 4 * e_idx

      # Layer 0: MShift + Mamba-3 MIMO + FFN
      x_n0 = _rms_norm(x_f32.to(dt), w["trunk.trunk_cores.mamba_norm.scale"][phys_b], eps)
      if cfg.loom_mshift_at_block_start:
        prev_ms = cache.prev_m_shift[:, e_idx].unsqueeze(1)  # [B, 1, d_k, d_h]
        m_shifted = torch.cat([prev_ms, m_stream[:, :-1]], dim=1) if t_len > 1 else prev_ms
        gate = torch.sigmoid(
            _dense(
                x_n0,
                w["trunk.exec_ctrls.mshift.shift_gate.kernel"][e_idx],
                w["trunk.exec_ctrls.mshift.shift_gate.bias"][e_idx],
            ).float()
        )
        next_ms = m_stream[:, -1].clone()
        m_stream = m_stream + gate.unsqueeze(-1) * m_shifted
        cache.prev_m_shift[:, e_idx] = next_ms

      y_mamba, h_n, ang_n, ks_n, vs_n = self._eval_mamba3_seq(
          x_n0, phys_b,
          cache.ssm_state[:, e_idx], cache.angle_state[:, e_idx],
          cache.k_state[:, e_idx], cache.v_state[:, e_idx],
      )
      cache.ssm_state[:, e_idx] = h_n
      cache.angle_state[:, e_idx] = ang_n
      cache.k_state[:, e_idx] = ks_n
      cache.v_state[:, e_idx] = vs_n

      m_heads = _dense(y_mamba, w["trunk.trunk_cores.m_head_proj.kernel"][phys_b]).view(
          bsz, t_len, cfg.mamba3_nheads, dh
      )
      wk_m = self._eval_ports(x_n0, "trunk.exec_ctrls.mamba_ports", e_idx)
      x_f32 = _depth_scaled_x_update(x_f32, y_mamba, w["trunk.exec_ctrls.post_mamba_x"][e_idx], w_start, eps)
      m_stream = _depth_scaled_m_update(m_stream, wk_m, m_heads, w["trunk.exec_ctrls.post_mamba_m"][e_idx], w_start, eps)

      dx_mf, mv_mf = self._eval_ffn(x_f32, "trunk.trunk_cores.mamba_ffn", phys_b)
      wk_mf = self._eval_ports(x_f32.to(dt), "trunk.exec_ctrls.mamba_ffn_ports", e_idx)
      x_f32 = _depth_scaled_x_update(x_f32, dx_mf, w["trunk.exec_ctrls.post_mffn_x"][e_idx], w_start + 1, eps)
      m_stream = _depth_scaled_m_update(m_stream, wk_mf, mv_mf, w["trunk.exec_ctrls.post_mffn_m"][e_idx], w_start + 1, eps)

      # Layer 1: Sinkless Joint-Softmax (SWA-256 Local + Global MQA) + VE + XSA+ + FFN
      x_n1 = _rms_norm(x_f32.to(dt), w["trunk.trunk_cores.attn_norm.scale"][phys_b], eps)
      all_ports = self._eval_ports(x_n1, "trunk.exec_ctrls.attn_ports", e_idx)
      n_read = 2 * hq + 2 * hkv
      m_read_in = _m_frob_norm(m_stream, eps).to(dt)
      reads = torch.einsum("btpk,btkd->btpd", all_ports[:, :, :n_read, :].float(), m_read_in.float()).to(dt)
      write_keys = all_ports[:, :, n_read:, :]

      q_m = reads[:, :, :hq, :]
      k_m = reads[:, :, hq : hq + hkv, :]
      v_m = reads[:, :, hq + hkv : hq + 2 * hkv, :]
      o_bypass = reads[:, :, hq + 2 * hkv :, :]

      g_q = (2.0 * torch.sigmoid(w["trunk.trunk_cores.q_m_scale_logit"][phys_b].float())).to(dt).view(1, 1, hq, dh)
      g_k = (2.0 * torch.sigmoid(w["trunk.trunk_cores.k_m_scale_logit"][phys_b].float())).to(dt).view(1, 1, hkv, dh)
      q = g_q * q_m + _dense(x_n1, w["trunk.trunk_cores.w_q_ctrl.kernel"][phys_b]).view(bsz, t_len, hq, dh)
      k_loc = g_k * k_m + _dense(x_n1, w["trunk.trunk_cores.w_k_ctrl.kernel"][phys_b]).view(bsz, t_len, hkv, dh)
      v_loc = v_m
      if cfg.use_value_embeddings and ve_all is not None:
        ve_loc = _dense(ve_all[kv_g], w["trunk.trunk_cores.w_ve_loc.kernel"][phys_b]).view(bsz, t_len, hkv, dh)
        g_ve = (2.0 * torch.sigmoid(_dense(x_n1, w["trunk.exec_ctrls.w_ve_gate_loc.kernel"][e_idx]).float())).unsqueeze(-1)
        v_loc = (v_loc.float() + g_ve * ve_loc.float()).to(dt)

      gate_logits = _dense(x_n1, w["trunk.trunk_cores.w_gate.kernel"][phys_b])

      k_loc, n_ck = _causal_conv1d_short(k_loc, w["trunk.trunk_cores.conv_k_loc"][phys_b], cache.conv_k[:, e_idx])
      v_loc, n_cv = _causal_conv1d_short(v_loc, w["trunk.trunk_cores.conv_v_loc"][phys_b], cache.conv_v[:, e_idx])
      cache.conv_k[:, e_idx] = n_ck
      cache.conv_v[:, e_idx] = n_cv

      q = apply_partial_rope(_rms_norm(q, w["trunk.trunk_cores.q_norm.scale"][phys_b], eps), positions, cfg.rope_fraction, inv_freq)
      k_loc = apply_partial_rope(_rms_norm(k_loc, w["trunk.trunk_cores.k_loc_norm.scale"][phys_b], eps), positions, cfg.rope_fraction, inv_freq)

      q_h = q.transpose(1, 2)        # [B, H_q, T, d_h]
      k_loc_h = k_loc.transpose(1, 2)  # [B, H_kv, T, d_h]
      v_loc_h = v_loc.transpose(1, 2)

      # Combine rolling local history (up to W tokens) + current T tokens
      prev_valid = cache.loc_pos[0] >= 0
      n_prev_loc = int(prev_valid.sum().item())
      if n_prev_loc > 0:
        prev_k_v = cache.loc_k[:, e_idx, :, -n_prev_loc:, :]
        prev_v_v = cache.loc_v[:, e_idx, :, -n_prev_loc:, :]
        prev_p_v = cache.loc_pos[0, -n_prev_loc:]
        k_loc_cat = torch.cat([prev_k_v, k_loc_h], dim=2)
        v_loc_cat = torch.cat([prev_v_v, v_loc_h], dim=2)
        p_loc_cat = torch.cat([prev_p_v, positions], dim=0)
      else:
        k_loc_cat, v_loc_cat, p_loc_cat = k_loc_h, v_loc_h, positions

      # Update rolling local KV ring buffer (keep last <= W tokens)
      keep_n = min(W, k_loc_cat.shape[2])
      cache.loc_k[:, e_idx, :, -keep_n:, :] = k_loc_cat[:, :, -keep_n:, :]
      cache.loc_v[:, e_idx, :, -keep_n:, :] = v_loc_cat[:, :, -keep_n:, :]

      # Exact Joint Softmax over Local SWA-256 (`t-W < s < t`) + Global MQA (`0 <= s <= t-W`)
      # Note: Global keys up to `start_pos + t_len - W` are ALREADY committed when t_len <= W!
      # For prefill with t_len > W, we call `forward_with_cache` in chunks of <= W (exact!).
      n_glob_avail = max(0, min(start_pos, start_pos + t_len - W))
      # Exact FP32 joint attention matching `_sinkless_joint_chunk_attn_v4`
      q_f32 = q_h.float()
      k_loc_exp = k_loc_cat.repeat_interleave(g_loc, dim=1).float()
      v_loc_exp = v_loc_cat.repeat_interleave(g_loc, dim=1).float()
      loc_scores = torch.matmul(q_f32, k_loc_exp.transpose(-2, -1)) * attn_scale
      loc_mask = (p_loc_cat[None, :] < positions[:, None]) & (p_loc_cat[None, :] >= (positions[:, None] - W + 1))

      if n_glob_avail > 0:
        k_g_exp = cache.k_glob[:, kv_g, :, :n_glob_avail, :].repeat_interleave(g_glob, dim=1).float()
        v_g_exp = cache.v_glob[:, kv_g, :, :n_glob_avail, :].repeat_interleave(g_glob, dim=1).float()
        g_pos = torch.arange(n_glob_avail, dtype=torch.long, device=dev)
        glob_scores = torch.matmul(q_f32, k_g_exp.transpose(-2, -1)) * attn_scale
        glob_mask = g_pos[None, :] <= (positions[:, None] - W)
        all_scores = torch.cat([glob_scores, loc_scores], dim=-1)
        all_mask = torch.cat([glob_mask, loc_mask], dim=-1)
        all_v = torch.cat([v_g_exp, v_loc_exp], dim=2)
      else:
        all_scores = loc_scores
        all_mask = loc_mask
        all_v = v_loc_exp

      has_any = all_mask.any(dim=-1)  # [T]
      masked_scores = all_scores.masked_fill(~all_mask[None, None, :, :], -1e30)
      probs = torch.softmax(masked_scores, dim=-1)
      probs = probs * has_any[None, None, :, None].float()
      attn_h = torch.matmul(probs, all_v)  # [B, H_q, T, d_h] FP32

      attn_h = _apply_xsa(attn_h, v_loc_h, cfg.attn_xsa_mode, eps)
      attn_t = attn_h.transpose(1, 2)
      g_sig = torch.sigmoid(gate_logits.float()).unsqueeze(-1)
      o_heads = (attn_t * g_sig + o_bypass.float()).to(dt)

      dx_a = _dense(o_heads.reshape(bsz, t_len, hq * dh), w["trunk.trunk_cores.w_o.kernel"][phys_b])
      x_f32 = _depth_scaled_x_update(x_f32, dx_a, w["trunk.exec_ctrls.post_attn_x"][e_idx], w_start + 2, eps)
      m_stream = _depth_scaled_m_update(m_stream, write_keys, o_heads, w["trunk.exec_ctrls.post_attn_m"][e_idx], w_start + 2, eps)

      dx_af, mv_af = self._eval_ffn(x_f32, "trunk.trunk_cores.attn_ffn", phys_b)
      wk_af = self._eval_ports(x_f32.to(dt), "trunk.exec_ctrls.attn_ffn_ports", e_idx)
      x_f32 = _depth_scaled_x_update(x_f32, dx_af, w["trunk.exec_ctrls.post_affn_x"][e_idx], w_start + 3, eps)
      m_stream = _depth_scaled_m_update(m_stream, wk_af, mv_af, w["trunk.exec_ctrls.post_affn_m"][e_idx], w_start + 3, eps)

      if cfg.use_external_engram and e_idx == cfg.external_engram_after_exec_block:
        x_f32, m_stream, n_ec = self._eval_ext_engram(x_f32, m_stream, engram_23, cache.engram_conv)
        cache.engram_conv = n_ec

    # Update shared rolling local positions once after all exec blocks
    if n_prev_loc > 0:
      p_loc_new = torch.cat([cache.loc_pos[0, -n_prev_loc:], positions], dim=0)
    else:
      p_loc_new = positions
    keep_p = min(W, p_loc_new.shape[0])
    cache.loc_pos[:, -keep_p:] = p_loc_new[-keep_p:].unsqueeze(0)

    # 3. Post-Loop Global MQA KV Writer (writes all G=4 groups -> 2.0 KiB/tok!)
    x_tap = x_f32.to(dt)
    m_tap_n = _m_frob_norm(m_stream, eps).to(dt)
    coda_grps = set(cfg.coda_kv_group_of_layer)
    h_g = cfg.n_global_kv_heads
    for g_idx in range(cfg.n_global_kv_groups):
      x_gn = _rms_norm(x_tap, w["trunk.glob_kv_writers.kv_x_norm.scale"][g_idx], eps)
      ports_g = self._eval_ports(x_gn, "trunk.glob_kv_writers.kv_mread_ports", g_idx)
      reads_g = torch.einsum("btpk,btkd->btpd", ports_g.float(), m_tap_n.float()).to(dt)
      k_gm = reads_g[:, :, :h_g, :]
      v_gm = reads_g[:, :, h_g:, :]
      gk_g = (2.0 * torch.sigmoid(w["trunk.glob_kv_writers.k_m_scale_logit"][g_idx].float())).to(dt).view(1, 1, h_g, dh)
      k_raw = gk_g * k_gm + _dense(x_gn, w["trunk.glob_kv_writers.w_k_ctrl.kernel"][g_idx]).view(bsz, t_len, h_g, dh)
      v_raw = v_gm + _dense(x_gn, w["trunk.glob_kv_writers.w_v_ctrl.kernel"][g_idx]).view(bsz, t_len, h_g, dh)
      if cfg.use_value_embeddings and ve_all is not None:
        ve_g = ve_all[g_idx].unsqueeze(2)  # [B, T, 1, d_h]
        g_veg = (2.0 * torch.sigmoid(_dense(x_gn, w["trunk.glob_kv_writers.w_ve_gate_glob.kernel"][g_idx]).float())).unsqueeze(-1)
        v_raw = (v_raw.float() + g_veg * ve_g.float()).to(dt)
      k_raw, n_gck = _causal_conv1d_short(k_raw, w["trunk.glob_kv_writers.conv_k_glob"][g_idx], cache.glob_conv_k[:, g_idx])
      v_raw, n_gcv = _causal_conv1d_short(v_raw, w["trunk.glob_kv_writers.conv_v_glob"][g_idx], cache.glob_conv_v[:, g_idx])
      cache.glob_conv_k[:, g_idx] = n_gck
      cache.glob_conv_v[:, g_idx] = n_gcv
      k_normed = _rms_norm(k_raw, w["trunk.glob_kv_writers.k_glob_norm.scale"][g_idx], eps)
      if (g_idx not in coda_grps) or cfg.coda_rope:
        k_out = apply_partial_rope(k_normed, positions, cfg.rope_fraction, inv_freq)
      else:
        k_out = k_normed
      cache.k_glob[:, g_idx, :, start_pos : start_pos + t_len, :] = k_out.transpose(1, 2).to(cache.k_glob.dtype)
      cache.v_glob[:, g_idx, :, start_pos : start_pos + t_len, :] = v_raw.transpose(1, 2).to(cache.v_glob.dtype)

    cache.cur_len = start_pos + t_len
    total_len = cache.cur_len

    # 4. Pure YOCO Global Cross-Attention Coda (3 layers sharing group g=3!)
    base_widx = 2 + 4 * cfg.n_exec_trunk_blocks
    coda_pos = torch.arange(total_len, dtype=torch.long, device=dev)
    coda_mask = coda_pos[None, :] < positions[:, None]  # strictly causal `s < t`
    coda_has = coda_mask.any(dim=-1)

    for l_idx in range(cfg.n_coda_layers):
      g_i = cfg.coda_kv_group_of_layer[l_idx]
      wi = base_widx + 2 * l_idx
      x_cn = _rms_norm(x_f32.to(dt), w["coda.coda_layers.attn_norm.scale"][l_idx], eps)
      all_cp = self._eval_ports(x_cn, "coda.coda_layers.coda_ports", l_idx)
      n_read_c = 2 * hq
      m_cr = _m_frob_norm(m_stream, eps).to(dt)
      reads_c = torch.einsum("btpk,btkd->btpd", all_cp[:, :, :n_read_c, :].float(), m_cr.float()).to(dt)
      q_cm, o_cbyp = reads_c[:, :, :hq, :], reads_c[:, :, hq:, :]
      gq_c = (2.0 * torch.sigmoid(w["coda.coda_layers.q_m_scale_logit"][l_idx].float())).to(dt).view(1, 1, hq, dh)
      q_c = gq_c * q_cm + _dense(x_cn, w["coda.coda_layers.w_q_ctrl.kernel"][l_idx]).view(bsz, t_len, hq, dh)
      q_c = _rms_norm(q_c, w["coda.coda_layers.q_norm.scale"][l_idx], eps)
      if cfg.coda_rope:
        q_c = apply_partial_rope(q_c, positions, cfg.rope_fraction, inv_freq)

      q_ch = q_c.transpose(1, 2).float()
      k_cg = cache.k_glob[:, g_i, :, :total_len, :].repeat_interleave(g_glob, dim=1).float()
      v_cg = cache.v_glob[:, g_i, :, :total_len, :].repeat_interleave(g_glob, dim=1).float()
      scores_c = torch.matmul(q_ch, k_cg.transpose(-2, -1)) * attn_scale
      scores_c = scores_c.masked_fill(~coda_mask[None, None, :, :], -1e30)
      probs_c = torch.softmax(scores_c, dim=-1) * coda_has[None, None, :, None].float()
      out_ch = torch.matmul(probs_c, v_cg)

      v_self = cache.v_glob[:, g_i, :, start_pos : start_pos + t_len, :]
      out_ch = _apply_xsa(out_ch, v_self, cfg.attn_xsa_mode, eps)
      gl_c = _dense(x_cn, w["coda.coda_layers.w_gate.kernel"][l_idx])
      o_ch = (out_ch.transpose(1, 2) * torch.sigmoid(gl_c.float()).unsqueeze(-1) + o_cbyp.float()).to(dt)
      dx_ca = _dense(o_ch.reshape(bsz, t_len, hq * dh), w["coda.coda_layers.w_o.kernel"][l_idx])
      x_f32 = _depth_scaled_x_update(x_f32, dx_ca, w["coda.coda_layers.post_attn_x"][l_idx], wi, eps)
      m_stream = _depth_scaled_m_update(m_stream, all_cp[:, :, n_read_c:, :], o_ch, w["coda.coda_layers.post_attn_m"][l_idx], wi, eps)

      dx_cf, mv_cf = self._eval_ffn(x_f32, "coda.coda_layers.coda_ffn", l_idx)
      x_f32 = _depth_scaled_x_update(x_f32, dx_cf, w["coda.coda_layers.post_ffn_x"][l_idx], wi + 1, eps)
      wk_cf = self._eval_ports(x_f32.to(dt), "coda.coda_layers.coda_ffn_ports", l_idx)
      m_stream = _depth_scaled_m_update(m_stream, wk_cf, mv_cf, w["coda.coda_layers.post_ffn_m"][l_idx], wi + 1, eps)

    # 5. Final RMSNorm + LM Head -> FP32 logits
    hidden = _rms_norm(x_f32.to(dt), w["coda.final_norm.scale"], eps)
    lm_k = w["tok_emb.embedding"].T if cfg.tie_embeddings else w["coda.lm_head.kernel"]
    return _dense(hidden.float(), lm_k.float())

  @torch.no_grad()
  def prefill(
      self,
      input_ids: torch.Tensor,
      cache: LoomYAMv4Cache,
      donor_embed: torch.Tensor | None = None,
      engram_23: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Chunk-exact prefill (`<= chunk_size=256` tokens per step) matching training bit-for-bit."""
    w = self.cfg.chunk_size
    t_tot = input_ids.shape[1]
    logits_chunks = []
    for st in range(0, t_tot, w):
      ed = min(st + w, t_tot)
      de_c = donor_embed[:, st:ed] if donor_embed is not None else None
      e23_c = engram_23[:, st:ed] if engram_23 is not None else None
      logits_chunks.append(self.forward_with_cache(input_ids[:, st:ed], cache, donor_embed=de_c, engram_23=e23_c))
    return torch.cat(logits_chunks, dim=1)

  @torch.no_grad()
  def generate(
      self,
      prompt: str,
      donor: Any | None = None,
      max_new_tokens: int = 128,
      max_context: int | None = None,
      temperature: float = 0.0,
      top_p: float = 0.9,
      kv_dtype: torch.dtype | None = None,
      stop_on_eos: bool = True,
  ) -> tuple[str, dict[str, Any]]:
    """End-to-end streaming generation with Host-RAM Donor/Engram + YaRN+mscale."""
    import time

    if donor is None:
      raise ValueError("Pass a `HostDonorRuntime` instance to `generate(...)` for OverTokenizer + Donor/Engram.")
    t0 = time.perf_counter()
    s_ids_np, de_np, e23_np = donor.encode(prompt, add_eos=False)
    prompt_len = len(s_ids_np)
    tot_needed = prompt_len + max_new_tokens + 4
    ctx_cap = max_context if max_context is not None else max(2048, ((tot_needed + 255) // 256) * 256)

    cache = self.init_cache(batch_size=1, max_seq_len=ctx_cap, kv_dtype=kv_dtype)
    inp = torch.from_numpy(s_ids_np).unsqueeze(0)
    de_t = torch.from_numpy(de_np).unsqueeze(0)
    e23_t = torch.from_numpy(e23_np).unsqueeze(0)

    logits = self.prefill(inp, cache, donor_embed=de_t, engram_23=e23_t)
    t_prefill = time.perf_counter() - t0

    stream_st = donor.new_stream_state(s_ids_np)
    gen_ids: list[int] = []
    t_dec0 = time.perf_counter()

    next_logits = logits[0, -1]
    for _ in range(max_new_tokens):
      if temperature <= 0.0:
        next_id = int(torch.argmax(next_logits).item())
      else:
        probs = torch.softmax(next_logits / float(temperature), dim=-1)
        if top_p < 1.0:
          sorted_p, sorted_i = torch.sort(probs, descending=True)
          cdf = torch.cumsum(sorted_p, dim=-1)
          sorted_p[cdf - sorted_p > top_p] = 0.0
          sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
          next_id = int(sorted_i[torch.multinomial(sorted_p, 1)].item())
        else:
          next_id = int(torch.multinomial(probs, 1).item())
      if stop_on_eos and next_id == self.cfg.eos_token_id:
        break
      gen_ids.append(next_id)
      de_1, e23_1 = donor.stream_push_and_gather(stream_st, next_id)
      step_logits = self.forward_with_cache(
          torch.tensor([[next_id]], dtype=torch.long),
          cache,
          donor_embed=torch.from_numpy(de_1).unsqueeze(0),
          engram_23=torch.from_numpy(e23_1).unsqueeze(0),
      )
      next_logits = step_logits[0, -1]

    t_dec = time.perf_counter() - t_dec0
    text_out = donor.decode(gen_ids, skip_special_tokens=True)
    stats = {
        "device": str(self._device),
        "dtype": str(self._dtype),
        "prompt_tokens": prompt_len,
        "generated_tokens": len(gen_ids),
        "yarn_factor": cache.yarn_factor,
        "prefill_sec": round(t_prefill, 3),
        "prefill_tok_s": round(prompt_len / max(t_prefill, 1e-6), 1),
        "decode_sec": round(t_dec, 3),
        "decode_tok_s": round(len(gen_ids) / max(t_dec, 1e-6), 1),
        "global_kv_kib": round(cache.global_kv_bytes_used() / 1024.0, 2),
        "kv_kib_per_tok": round(cache.global_kv_bytes_used() / (1024.0 * max(1, cache.cur_len)), 2),
    }
    return text_out, stats
