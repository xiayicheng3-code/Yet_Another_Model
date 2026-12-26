"""End-to-End 1.35B Control-less Loom + MIMO-FFN Decode Benchmark on Apple M4 GPU.

Measures REAL full-model decode latency (24 layers: Control-less M-stream [V, 12, 512],
Slot-0 PortGen, MRead/MWrite, Frobenius RMSNorm, GQA 4:1 Attention with RoPE-32 + in-place
KV cache + causal SDPA, Fused Best-of-Breed MIMO-FFN, and 65K lm_head) across:
  - Dynamic verification lengths: V in [1, 2, 3, 4, 5, 6, 8]  (gamma = 0, 1, 2, 3, 4, 5, 7)
  - MIMO branch counts:           K in [1, 2, 3, 4]           (M_eff = V * K in 1..32)
  - Precisions:                   FP16, INT8 (q8_g64 W8A16), INT4 (q4_g64 W4A16)
  - Context lengths:              ctx = 512 (full V x K grid) & ctx = 4096 (KV-cache check)
  - Subsystem breakdown:          Attn+KV vs M-Routing vs MIMO-FFN vs lm_head

Strict best-of-breed kernel dispatch per M_eff (no handicapped K=1!), interleaved across K
at every V to eliminate Apple Silicon DVFS/thermal drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Model geometry: exact match to our 1.5B FFN sweep (L=24, d=2048, d_ff=5632)
NL = 24
D_MODEL = 2048
D_FF = 5632
N_SLOTS = 12
SLOT_DIM = 512      # 12 * 512 = 6144 = 3 * d_model; 4 chunks of 512 = 2048
N_CHUNKS = 4
N_Q_HEADS = 16
N_KV_HEADS = 4      # 4:1 GQA
HEAD_DIM = 128      # 32 RoPE + 96 NoPE (Da Xiao Method 1)
ROPE_DIMS = 32
VOCAB = 65536
MAX_CTX = 4200

V_LIST = [1, 2, 3, 4, 5, 6, 8]
K_LIST = [1, 2, 3, 4]

_HEADER = "#include <metal_simdgroup_matrix>\n"

# =============================================================================
# 1. Custom Metal Kernels (FP16 IL-f4 / SGMM, INT8 Q8-SGMM, INT4 Q4-256 / Q4-SGMM)
# =============================================================================
_FP16_IL_GU_SRC = r"""
    const uint sg_id = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row = sg_id;
    if (row >= N_OUT) return;
    float4 ag[K], au[K];
    for (int k = 0; k < K; ++k) { ag[k] = float4(0.0f); au[k] = float4(0.0f); }
    const device half* wg_b = w_gu + (row * 2) * D_IN;
    const device half* wu_b = wg_b + D_IN;
    for (uint col = lane * 8; col < D_IN; col += 256) {
        float4 wg0 = float4(*reinterpret_cast<const device half4*>(wg_b + col));
        float4 wg1 = float4(*reinterpret_cast<const device half4*>(wg_b + col + 4));
        float4 wu0 = float4(*reinterpret_cast<const device half4*>(wu_b + col));
        float4 wu1 = float4(*reinterpret_cast<const device half4*>(wu_b + col + 4));
        for (int k = 0; k < K; ++k) {
            const device half* xp = x + k * D_IN + col;
            float4 x0 = float4(*reinterpret_cast<const device half4*>(xp));
            float4 x1 = float4(*reinterpret_cast<const device half4*>(xp + 4));
            ag[k] = fma(wg0, x0, ag[k]); ag[k] = fma(wg1, x1, ag[k]);
            au[k] = fma(wu0, x0, au[k]); au[k] = fma(wu1, x1, au[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        float gv = simd_sum(ag[k].x + ag[k].y + ag[k].z + ag[k].w);
        float uv = simd_sum(au[k].x + au[k].y + au[k].z + au[k].w);
        if (lane == 0) out[k * N_OUT + row] = half((gv / (1.0f + exp(-gv))) * uv);
    }
"""

_FP16_IL_DN_SRC = r"""
    const uint sg_id = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row_base = sg_id * ROWS_PER_SG;
    if (row_base >= N_OUT) return;
    float4 acc[K][ROWS_PER_SG];
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < ROWS_PER_SG; ++r) acc[k][r] = float4(0.0f);
    for (uint col = lane * 8; col < D_IN; col += 256) {
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const uint row = row_base + r;
            if (row < N_OUT) {
                const device half* wp = w + row * D_IN + col;
                float4 w0 = float4(*reinterpret_cast<const device half4*>(wp));
                float4 w1 = float4(*reinterpret_cast<const device half4*>(wp + 4));
                for (int k = 0; k < K; ++k) {
                    const device half* xp = x + k * D_IN + col;
                    float4 x0 = float4(*reinterpret_cast<const device half4*>(xp));
                    float4 x1 = float4(*reinterpret_cast<const device half4*>(xp + 4));
                    acc[k][r] = fma(w0, x0, acc[k][r]);
                    acc[k][r] = fma(w1, x1, acc[k][r]);
                }
            }
        }
    }
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        const uint row = row_base + r;
        if (row < N_OUT) {
            for (int k = 0; k < K; ++k) {
                float s = simd_sum(acc[k][r].x + acc[k][r].y + acc[k][r].z + acc[k][r].w);
                if (lane == 0) out[k * N_OUT + row] = half(s);
            }
        }
    }
"""

_FP16_SGMM_GU_SRC = r"""
    constexpr uint BK = 32;
    constexpr uint STRIDE = BK + 8;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + 2 * BN) * STRIDE;
    constexpr uint EPI_HALFS = 4 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sWg = sX + BM * STRIDE;
    threadgroup half* sWu = sWg + BN * STRIDE;

    simdgroup_matrix<float, 8, 8> ag[TM][TN], au[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            ag[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 3, lk = (idx & 7) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        for (uint idx = tid; idx < BN * (BK / 4); idx += 128) {
            uint ln = idx >> 3, lk = (idx & 7) << 2, gn = n_base + ln;
            half4 vg = (gn < N_OUT) ? *reinterpret_cast<const device half4*>(wg + gn * D_IN + k_base + lk) : half4(0.0h);
            half4 vu = (gn < N_OUT) ? *reinterpret_cast<const device half4*>(wu + gn * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sWg + ln * STRIDE + lk) = vg;
            *reinterpret_cast<threadgroup half4*>(sWu + ln * STRIDE + lk) = vu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mBg, mBu;
                simdgroup_load(mBg, sWg + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(mBu, sWu + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) {
                    simdgroup_multiply_accumulate(ag[im][in], mA[im], mBg, ag[im][in]);
                    simdgroup_multiply_accumulate(au[im][in], mA[im], mBu, au[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sMem);
    threadgroup float* sU = sG + BM * BN;
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(ag[im][in], sG + off, BN);
            simdgroup_store(au[im][in], sU + off, BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            float gv = sG[idx], uv = sU[idx];
            out[gm * N_OUT + gn] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
"""

_FP16_SGMM_DN_SRC = r"""
    constexpr uint BK = 32;
    constexpr uint STRIDE = BK + 8;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + BN) * STRIDE;
    constexpr uint EPI_HALFS = 2 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sW = sX + BM * STRIDE;

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 3, lk = (idx & 7) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        for (uint idx = tid; idx < BN * (BK / 4); idx += 128) {
            uint ln = idx >> 3, lk = (idx & 7) << 2, gn = n_base + ln;
            half4 vw = (gn < N_OUT) ? *reinterpret_cast<const device half4*>(w + gn * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sW + ln * STRIDE + lk) = vw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mB;
                simdgroup_load(mB, sW + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) simdgroup_multiply_accumulate(acc[im][in], mA[im], mB, acc[im][in]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sMem);
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            simdgroup_store(acc[im][in], sO + (sg_m_off + im * 8) * BN + (sg_n_off + in * 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) out[gm * N_OUT + gn] = half(sO[idx]);
    }
"""

# INT8 (q8_g64) Flash-Dequant BK=64 + simdgroup_matrix Fused W_gu+SiLU & W_down
# Each uint32 packs 4 uint8 weights -> uint4 = 16 weights = 1/4 of a group of 64!
_Q8_SGMM_GU_SRC = r"""
    constexpr uint BK = 64;
    constexpr uint STRIDE = BK + 8;
    constexpr uint PACK4_STRIDE = D_IN / 16;   // uint4 = 16 bytes = 16 uint8 weights
    constexpr uint GRP_STRIDE = D_IN / 64;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + 2 * BN) * STRIDE;
    constexpr uint EPI_HALFS = 4 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sWg = sX + BM * STRIDE;
    threadgroup half* sWu = sWg + BN * STRIDE;

    simdgroup_matrix<float, 8, 8> ag[TM][TN], au[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            ag[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);
    const device uchar4* wg_b4 = reinterpret_cast<const device uchar4*>(wg_q);
    const device uchar4* wu_b4 = reinterpret_cast<const device uchar4*>(wu_q);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 4, lk = (idx & 15) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2, lc = (idx & 3) << 4, gn = n_base + ln;
            if (gn < N_OUT) {
                uint p4 = (gn * D_IN + k_base + lc) >> 2;
                uint gi = gn * GRP_STRIDE + gcol;
                half sg_v = wg_s[gi], bg_v = wg_b[gi];
                threadgroup half* dg = sWg + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dg +  0) = half4(wg_b4[p4 + 0]) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg +  4) = half4(wg_b4[p4 + 1]) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg +  8) = half4(wg_b4[p4 + 2]) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg + 12) = half4(wg_b4[p4 + 3]) * sg_v + bg_v;

                half su_v = wu_s[gi], bu_v = wu_b[gi];
                threadgroup half* du = sWu + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(du +  0) = half4(wu_b4[p4 + 0]) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du +  4) = half4(wu_b4[p4 + 1]) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du +  8) = half4(wu_b4[p4 + 2]) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du + 12) = half4(wu_b4[p4 + 3]) * su_v + bu_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mBg, mBu;
                simdgroup_load(mBg, sWg + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(mBu, sWu + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) {
                    simdgroup_multiply_accumulate(ag[im][in], mA[im], mBg, ag[im][in]);
                    simdgroup_multiply_accumulate(au[im][in], mA[im], mBu, au[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sMem);
    threadgroup float* sU = sG + BM * BN;
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(ag[im][in], sG + off, BN);
            simdgroup_store(au[im][in], sU + off, BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            float gv = sG[idx], uv = sU[idx];
            out[gm * N_OUT + gn] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
"""

_Q8_SGMM_DN_SRC = r"""
    constexpr uint BK = 64;
    constexpr uint STRIDE = BK + 8;
    constexpr uint GRP_STRIDE = D_IN / 64;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + BN) * STRIDE;
    constexpr uint EPI_HALFS = 2 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sW = sX + BM * STRIDE;

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);
    const device uchar4* w_b4 = reinterpret_cast<const device uchar4*>(w_q);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 4, lk = (idx & 15) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2, lc = (idx & 3) << 4, gn = n_base + ln;
            if (gn < N_OUT) {
                uint p4 = (gn * D_IN + k_base + lc) >> 2;
                uint gi = gn * GRP_STRIDE + gcol;
                half sc = w_s[gi], bi = w_b[gi];
                threadgroup half* dst = sW + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dst +  0) = half4(w_b4[p4 + 0]) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst +  4) = half4(w_b4[p4 + 1]) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst +  8) = half4(w_b4[p4 + 2]) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst + 12) = half4(w_b4[p4 + 3]) * sc + bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mB;
                simdgroup_load(mB, sW + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) simdgroup_multiply_accumulate(acc[im][in], mA[im], mB, acc[im][in]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sMem);
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            simdgroup_store(acc[im][in], sO + (sg_m_off + im * 8) * BN + (sg_n_off + in * 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) out[gm * N_OUT + gn] = half(sO[idx]);
    }
"""

_Q4_256_GU_SRC = r"""
    constexpr uint TILE_K = 256;
    constexpr uint PACK_STRIDE = D_IN / 8;
    constexpr uint GRP_STRIDE = D_IN / 64;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint tid_in_tg = thread_position_in_threadgroup.x;
    const uint sg_in_tg = tid_in_tg >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row_base = (tg_id * 4 + sg_in_tg) * ROWS_PER_SG;
    threadgroup half sx[K * TILE_K];
    float acc_g[K][ROWS_PER_SG], acc_u[K][ROWS_PER_SG];
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < ROWS_PER_SG; ++r) { acc_g[k][r] = 0.0f; acc_u[k][r] = 0.0f; }

    for (uint c_base = 0; c_base < D_IN; c_base += TILE_K) {
        for (int k = 0; k < K; ++k) {
            const uint cl = tid_in_tg * 2;
            *reinterpret_cast<threadgroup half2*>(sx + k * TILE_K + cl) =
                *reinterpret_cast<const device half2*>(x + k * D_IN + c_base + cl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = c_base + lane * 8, pcol = col >> 3, gcol = col >> 6;
        half4 x_lo[K], x_hi[K];
        for (int k = 0; k < K; ++k) {
            const threadgroup half* sxk = sx + k * TILE_K + lane * 8;
            x_lo[k] = *reinterpret_cast<const threadgroup half4*>(sxk);
            x_hi[k] = *reinterpret_cast<const threadgroup half4*>(sxk + 4);
        }
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const uint row = row_base + r;
            if (row < N_OUT) {
                uint wgp = wg_q[row * PACK_STRIDE + pcol];
                half sg = wg_s[row * GRP_STRIDE + gcol], bg = wg_b[row * GRP_STRIDE + gcol];
                half4 wg0 = half4(half(wgp & 0xFu), half((wgp >> 4) & 0xFu), half((wgp >> 8) & 0xFu), half((wgp >> 12) & 0xFu)) * sg + bg;
                half4 wg1 = half4(half((wgp >> 16) & 0xFu), half((wgp >> 20) & 0xFu), half((wgp >> 24) & 0xFu), half((wgp >> 28) & 0xFu)) * sg + bg;
                uint wup = wu_q[row * PACK_STRIDE + pcol];
                half su = wu_s[row * GRP_STRIDE + gcol], bu = wu_b[row * GRP_STRIDE + gcol];
                half4 wu0 = half4(half(wup & 0xFu), half((wup >> 4) & 0xFu), half((wup >> 8) & 0xFu), half((wup >> 12) & 0xFu)) * su + bu;
                half4 wu1 = half4(half((wup >> 16) & 0xFu), half((wup >> 20) & 0xFu), half((wup >> 24) & 0xFu), half((wup >> 28) & 0xFu)) * su + bu;
                for (int k = 0; k < K; ++k) {
                    half4 pg = fma(wg1, x_hi[k], wg0 * x_lo[k]);
                    acc_g[k][r] += float(pg.x) + float(pg.y) + float(pg.z) + float(pg.w);
                    half4 pu = fma(wu1, x_hi[k], wu0 * x_lo[k]);
                    acc_u[k][r] += float(pu.x) + float(pu.y) + float(pu.z) + float(pu.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        const uint row = row_base + r;
        if (row < N_OUT) {
            for (int k = 0; k < K; ++k) {
                float gv = simd_sum(acc_g[k][r]), uv = simd_sum(acc_u[k][r]);
                if (lane == 0) out[k * N_OUT + row] = half((gv / (1.0f + exp(-gv))) * uv);
            }
        }
    }
"""

_Q4_256_DN_SRC = r"""
    constexpr uint TILE_K = 256;
    constexpr uint PACK_STRIDE = D_IN / 8;
    constexpr uint GRP_STRIDE = D_IN / 64;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint tid_in_tg = thread_position_in_threadgroup.x;
    const uint sg_in_tg = tid_in_tg >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row_base = (tg_id * 4 + sg_in_tg) * ROWS_PER_SG;
    threadgroup half sx[K * TILE_K];
    float acc[K][ROWS_PER_SG];
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < ROWS_PER_SG; ++r) acc[k][r] = 0.0f;

    for (uint c_base = 0; c_base < D_IN; c_base += TILE_K) {
        for (int k = 0; k < K; ++k) {
            const uint cl = tid_in_tg * 2;
            *reinterpret_cast<threadgroup half2*>(sx + k * TILE_K + cl) =
                *reinterpret_cast<const device half2*>(x + k * D_IN + c_base + cl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = c_base + lane * 8, pcol = col >> 3, gcol = col >> 6;
        half4 x_lo[K], x_hi[K];
        for (int k = 0; k < K; ++k) {
            const threadgroup half* sxk = sx + k * TILE_K + lane * 8;
            x_lo[k] = *reinterpret_cast<const threadgroup half4*>(sxk);
            x_hi[k] = *reinterpret_cast<const threadgroup half4*>(sxk + 4);
        }
        for (int r = 0; r < ROWS_PER_SG; ++r) {
            const uint row = row_base + r;
            if (row < N_OUT) {
                uint wp = w_q[row * PACK_STRIDE + pcol];
                half sc = w_s[row * GRP_STRIDE + gcol], bi = w_b[row * GRP_STRIDE + gcol];
                half4 w0 = half4(half(wp & 0xFu), half((wp >> 4) & 0xFu), half((wp >> 8) & 0xFu), half((wp >> 12) & 0xFu)) * sc + bi;
                half4 w1 = half4(half((wp >> 16) & 0xFu), half((wp >> 20) & 0xFu), half((wp >> 24) & 0xFu), half((wp >> 28) & 0xFu)) * sc + bi;
                for (int k = 0; k < K; ++k) {
                    half4 p = fma(w1, x_hi[k], w0 * x_lo[k]);
                    acc[k][r] += float(p.x) + float(p.y) + float(p.z) + float(p.w);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        const uint row = row_base + r;
        if (row < N_OUT) {
            for (int k = 0; k < K; ++k) {
                float s = simd_sum(acc[k][r]);
                if (lane == 0) out[k * N_OUT + row] = half(s);
            }
        }
    }
"""

_Q4_SGMM_GU_SRC = r"""
    constexpr uint BK = 64;
    constexpr uint STRIDE = BK + 8;
    constexpr uint PACK2_STRIDE = D_IN / 16;
    constexpr uint GRP_STRIDE = D_IN / 64;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + 2 * BN) * STRIDE;
    constexpr uint EPI_HALFS = 4 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sWg = sX + BM * STRIDE;
    threadgroup half* sWu = sWg + BN * STRIDE;

    simdgroup_matrix<float, 8, 8> ag[TM][TN], au[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            ag[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);
    const device uint2* wg_q2 = reinterpret_cast<const device uint2*>(wg_q);
    const device uint2* wu_q2 = reinterpret_cast<const device uint2*>(wu_q);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 4, lk = (idx & 15) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2, lc = (idx & 3) << 4, gn = n_base + ln;
            if (gn < N_OUT) {
                uint p2 = gn * PACK2_STRIDE + ((k_base + lc) >> 4);
                uint gi = gn * GRP_STRIDE + gcol;
                uint2 wgp = wg_q2[p2]; half sg_v = wg_s[gi], bg_v = wg_b[gi];
                uint gx = wgp.x, gy = wgp.y;
                threadgroup half* dg = sWg + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dg +  0) = half4(half(gx & 0xFu), half((gx >> 4) & 0xFu), half((gx >> 8) & 0xFu), half((gx >> 12) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg +  4) = half4(half((gx >> 16) & 0xFu), half((gx >> 20) & 0xFu), half((gx >> 24) & 0xFu), half((gx >> 28) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg +  8) = half4(half(gy & 0xFu), half((gy >> 4) & 0xFu), half((gy >> 8) & 0xFu), half((gy >> 12) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dg + 12) = half4(half((gy >> 16) & 0xFu), half((gy >> 20) & 0xFu), half((gy >> 24) & 0xFu), half((gy >> 28) & 0xFu)) * sg_v + bg_v;

                uint2 wup = wu_q2[p2]; half su_v = wu_s[gi], bu_v = wu_b[gi];
                uint ux = wup.x, uy = wup.y;
                threadgroup half* du = sWu + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(du +  0) = half4(half(ux & 0xFu), half((ux >> 4) & 0xFu), half((ux >> 8) & 0xFu), half((ux >> 12) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du +  4) = half4(half((ux >> 16) & 0xFu), half((ux >> 20) & 0xFu), half((ux >> 24) & 0xFu), half((ux >> 28) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du +  8) = half4(half(uy & 0xFu), half((uy >> 4) & 0xFu), half((uy >> 8) & 0xFu), half((uy >> 12) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(du + 12) = half4(half((uy >> 16) & 0xFu), half((uy >> 20) & 0xFu), half((uy >> 24) & 0xFu), half((uy >> 28) & 0xFu)) * su_v + bu_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mBg, mBu;
                simdgroup_load(mBg, sWg + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(mBu, sWu + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) {
                    simdgroup_multiply_accumulate(ag[im][in], mA[im], mBg, ag[im][in]);
                    simdgroup_multiply_accumulate(au[im][in], mA[im], mBu, au[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sMem);
    threadgroup float* sU = sG + BM * BN;
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(ag[im][in], sG + off, BN);
            simdgroup_store(au[im][in], sU + off, BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            float gv = sG[idx], uv = sU[idx];
            out[gm * N_OUT + gn] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
"""

_Q4_SGMM_DN_SRC = r"""
    constexpr uint BK = 64;
    constexpr uint STRIDE = BK + 8;
    constexpr uint PACK2_STRIDE = D_IN / 16;
    constexpr uint GRP_STRIDE = D_IN / 64;
    constexpr uint TM = (BM / SG_M) / 8;
    constexpr uint TN = (BN / SG_N) / 8;
    const uint tg_n = threadgroup_position_in_grid.x;
    const uint tg_m = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint sg_m = sg / SG_N;
    const uint sg_n = sg % SG_N;
    const uint m_base = tg_m * BM;
    const uint n_base = tg_n * BN;

    constexpr uint LOOP_HALFS = (BM + BN) * STRIDE;
    constexpr uint EPI_HALFS = 2 * BM * BN;
    constexpr uint SMEM_HALFS = (LOOP_HALFS > EPI_HALFS) ? LOOP_HALFS : EPI_HALFS;
    threadgroup half sMem[SMEM_HALFS];
    threadgroup half* sX = sMem;
    threadgroup half* sW = sX + BM * STRIDE;

    simdgroup_matrix<float, 8, 8> acc[TM][TN];
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);
    const device uint2* w_q2 = reinterpret_cast<const device uint2*>(w_q);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 4, lk = (idx & 15) << 2, gm = m_base + lm;
            half4 v = (gm < M_REAL) ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2, lc = (idx & 3) << 4, gn = n_base + ln;
            if (gn < N_OUT) {
                uint p2 = gn * PACK2_STRIDE + ((k_base + lc) >> 4);
                uint gi = gn * GRP_STRIDE + gcol;
                uint2 wp = w_q2[p2]; half sc = w_s[gi], bi = w_b[gi];
                uint wx = wp.x, wy = wp.y;
                threadgroup half* dst = sW + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dst +  0) = half4(half(wx & 0xFu), half((wx >> 4) & 0xFu), half((wx >> 8) & 0xFu), half((wx >> 12) & 0xFu)) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst +  4) = half4(half((wx >> 16) & 0xFu), half((wx >> 20) & 0xFu), half((wx >> 24) & 0xFu), half((wx >> 28) & 0xFu)) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst +  8) = half4(half(wy & 0xFu), half((wy >> 4) & 0xFu), half((wy >> 8) & 0xFu), half((wy >> 12) & 0xFu)) * sc + bi;
                *reinterpret_cast<threadgroup half4*>(dst + 12) = half4(half((wy >> 16) & 0xFu), half((wy >> 20) & 0xFu), half((wy >> 24) & 0xFu), half((wy >> 28) & 0xFu)) * sc + bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mB;
                simdgroup_load(mB, sW + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) simdgroup_multiply_accumulate(acc[im][in], mA[im], mB, acc[im][in]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sMem);
    for (uint im = 0; im < TM; ++im)
        for (uint in = 0; in < TN; ++in)
            simdgroup_store(acc[im][in], sO + (sg_m_off + im * 8) * BN + (sg_n_off + in * 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN, ln = idx % BN, gm = m_base + lm, gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) out[gm * N_OUT + gn] = half(sO[idx]);
    }
"""

_K_FP16_IL_GU = mx.fast.metal_kernel(name="e2e_fp16_il_gu", input_names=["x", "w_gu"], output_names=["out"], source=_FP16_IL_GU_SRC)
_K_FP16_IL_DN = mx.fast.metal_kernel(name="e2e_fp16_il_dn", input_names=["x", "w"], output_names=["out"], source=_FP16_IL_DN_SRC)
_K_FP16_SG_GU = mx.fast.metal_kernel(name="e2e_fp16_sg_gu", input_names=["x", "wg", "wu"], output_names=["out"], source=_FP16_SGMM_GU_SRC, header=_HEADER)
_K_FP16_SG_DN = mx.fast.metal_kernel(name="e2e_fp16_sg_dn", input_names=["x", "w"], output_names=["out"], source=_FP16_SGMM_DN_SRC, header=_HEADER)
_K_Q8_SG_GU = mx.fast.metal_kernel(name="e2e_q8_sg_gu", input_names=["x", "wg_q", "wg_s", "wg_b", "wu_q", "wu_s", "wu_b"], output_names=["out"], source=_Q8_SGMM_GU_SRC, header=_HEADER)
_K_Q8_SG_DN = mx.fast.metal_kernel(name="e2e_q8_sg_dn", input_names=["x", "w_q", "w_s", "w_b"], output_names=["out"], source=_Q8_SGMM_DN_SRC, header=_HEADER)
_K_Q4_256_GU = mx.fast.metal_kernel(name="e2e_q4_256_gu", input_names=["x", "wg_q", "wg_s", "wg_b", "wu_q", "wu_s", "wu_b"], output_names=["out"], source=_Q4_256_GU_SRC)
_K_Q4_256_DN = mx.fast.metal_kernel(name="e2e_q4_256_dn", input_names=["x", "w_q", "w_s", "w_b"], output_names=["out"], source=_Q4_256_DN_SRC)
_K_Q4_SG_GU = mx.fast.metal_kernel(name="e2e_q4_sg_gu", input_names=["x", "wg_q", "wg_s", "wg_b", "wu_q", "wu_s", "wu_b"], output_names=["out"], source=_Q4_SGMM_GU_SRC, header=_HEADER)
_K_Q4_SG_DN = mx.fast.metal_kernel(name="e2e_q4_sg_dn", input_names=["x", "w_q", "w_s", "w_b"], output_names=["out"], source=_Q4_SGMM_DN_SRC, header=_HEADER)


def _tile_for(m_eff: int, quant: bool) -> tuple[int, int, int, int]:
  if m_eff <= 8:
    return (8, 32, 1, 4) if quant else (8, 64, 1, 4)
  if m_eff <= 16:
    return (16, 32, 2, 2)
  # For M = 18, 20, 24: BM=8 (3 tiles, 0 wasted rows!) avoids BM=32 padding spike
  if m_eff <= 24:
    return (8, 32, 1, 4) if quant else (8, 64, 1, 4)
  return (32, 32, 2, 2)


# =============================================================================
# 2. Helpers: Control-less Loom M-Stream Ops & Quantized Linear
# =============================================================================
def _per_slot_rmsnorm(m_state: mx.array, w: mx.array) -> mx.array:
  # m_state: [V, N_SLOTS, SLOT_DIM]
  return mx.fast.rms_norm(m_state, w, 1e-5)


def _frob_rmsnorm(m_state: mx.array) -> mx.array:
  # Frobenius RMSNorm across [N_SLOTS, SLOT_DIM] per token
  v = m_state.shape[0]
  flat = m_state.reshape(v, N_SLOTS * SLOT_DIM)
  return mx.fast.rms_norm(flat, None, 1e-5).reshape(v, N_SLOTS, SLOT_DIM)


def _slot0_ports(s0: mx.array, w_port: mx.array, static_p: mx.array, out_chunks: int) -> mx.array:
  # s0: [V, SLOT_DIM], w_port: [out_chunks * N_SLOTS, SLOT_DIM]
  v = s0.shape[0]
  dyn = (s0 @ w_port.T).reshape(v, out_chunks, N_SLOTS)
  return static_p[None, :, :] + dyn


def _lin(x: mx.array, w: Any, precision: str) -> mx.array:
  if precision == "fp16":
    return x @ w.T
  bits = 8 if precision == "int8" else 4
  return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=64, bits=bits)


def _lin_fast(x: mx.array, w: Any, precision: str, use_stock_q8: bool = False) -> mx.array:
  """Best-of-breed linear layer (removes Stock MLX M=2..16 BM=32 cliff for Attn & lm_head too!)."""
  m_eff, d_in = x.shape
  if precision == "fp16":
    n_out = w.shape[0]
    if m_eff == 1:
      return x @ w.T
    if m_eff <= 4:
      tot = (((n_out // 2) * 32 + 127) // 128) * 128
      return _K_FP16_IL_DN(
          inputs=[x, w], template=[("K", m_eff), ("D_IN", d_in), ("N_OUT", n_out), ("ROWS_PER_SG", 2)],
          grid=(tot, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m_eff, n_out)], output_dtypes=[mx.float16],
      )[0]
    bm, bn, sgm, sgn = _tile_for(m_eff, quant=False)
    gm = (m_eff + bm - 1) // bm
    return _K_FP16_SG_DN(
        inputs=[x, w],
        template=[("M_REAL", m_eff), ("D_IN", d_in), ("N_OUT", n_out), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((n_out + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m_eff, n_out)], output_dtypes=[mx.float16],
    )[0]

  n_out = w[0].shape[0]
  if precision == "int8":
    if m_eff <= 2 or use_stock_q8:
      return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=64, bits=8)
    bm, bn, sgm, sgn = _tile_for(m_eff, quant=True)
    gm = (m_eff + bm - 1) // bm
    return _K_Q8_SG_DN(
        inputs=[x, w[0], w[1], w[2]],
        template=[("M_REAL", m_eff), ("D_IN", d_in), ("N_OUT", n_out), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((n_out + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m_eff, n_out)], output_dtypes=[mx.float16],
    )[0]

  # INT4
  if m_eff <= 2 or m_eff >= 32:
    return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=64, bits=4)
  if m_eff <= 4:
    rps = 4
    return _K_Q4_256_DN(
        inputs=[x, w[0], w[1], w[2]],
        template=[("K", m_eff), ("D_IN", d_in), ("N_OUT", n_out), ("ROWS_PER_SG", rps)],
        grid=(((n_out + 4 * rps - 1) // (4 * rps)) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m_eff, n_out)], output_dtypes=[mx.float16],
    )[0]
  bm, bn, sgm, sgn = _tile_for(m_eff, quant=True)
  gm = (m_eff + bm - 1) // bm
  return _K_Q4_SG_DN(
      inputs=[x, w[0], w[1], w[2]],
      template=[("M_REAL", m_eff), ("D_IN", d_in), ("N_OUT", n_out), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
      grid=(((n_out + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
      output_shapes=[(m_eff, n_out)], output_dtypes=[mx.float16],
  )[0]


# =============================================================================
# 3. Full 24-Layer Control-less Loom + MIMO-FFN Model Container
# =============================================================================
class ControlLessMimo15B:
  def __init__(self, precision: str):
    assert precision in ("fp16", "int8", "int4")
    self.precision = precision
    self.bits = 0 if precision == "fp16" else (8 if precision == "int8" else 4)
    mx.random.seed(42)

    def mk_w(out_d: int, in_d: int, scale: float = 0.02):
      w = mx.random.normal((out_d, in_d), dtype=mx.float16) * scale
      if precision == "fp16":
        return w
      return mx.quantize(w, group_size=64, bits=self.bits)

    self.layers: list[dict[str, Any]] = []
    self.ffn_bytes = 0
    self.attn_bytes = 0
    self.route_bytes = 0

    for _ in range(NL):
      # Attention weights (GQA 4:1: Q 2048, K 512, V 512 -> fused QKV [3072, 2048]; O [2048, 2048])
      w_qkv = mk_w((N_Q_HEADS + 2 * N_KV_HEADS) * HEAD_DIM, D_MODEL)
      w_o = mk_w(D_MODEL, D_MODEL)

      # FFN weights (exact same dims as isolated sweep: d_ff=5632, d=2048)
      wg_f = mx.random.normal((D_FF, D_MODEL), dtype=mx.float16) * 0.02
      wu_f = mx.random.normal((D_FF, D_MODEL), dtype=mx.float16) * 0.02
      wd_f = mx.random.normal((D_MODEL, D_FF), dtype=mx.float16) * 0.02
      if precision == "fp16":
        w_g, w_u, w_d = wg_f, wu_f, wd_f
        w_gu_cat = mx.concatenate([wg_f, wu_f], axis=0)
        w_gu_il = mx.stack([wg_f, wu_f], axis=1).reshape(D_FF * 2, D_MODEL)
      else:
        w_g = mx.quantize(wg_f, group_size=64, bits=self.bits)
        w_u = mx.quantize(wu_f, group_size=64, bits=self.bits)
        w_d = mx.quantize(wd_f, group_size=64, bits=self.bits)
        w_gu_cat = mx.quantize(mx.concatenate([wg_f, wu_f], axis=0), group_size=64, bits=self.bits)
        w_gu_il = None
      del wg_f, wu_f, wd_f

      # Slot-0 Routing weights (kept in FP16 for fast matmul; max K=4 pre-allocated, sliced per K)
      r_attn_w = mx.random.normal((N_CHUNKS * N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.02
      r_attn_s = mx.random.normal((N_CHUNKS, N_SLOTS), dtype=mx.float16) * 0.2
      w_attn_w = mx.random.normal((N_CHUNKS * N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.02
      w_attn_s = mx.random.normal((N_CHUNKS, N_SLOTS), dtype=mx.float16) * 0.2

      r_ffn_w = mx.random.normal((4 * N_CHUNKS * N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.02
      r_ffn_s = mx.random.normal((4 * N_CHUNKS, N_SLOTS), dtype=mx.float16) * 0.2
      w_ffn_w = mx.random.normal((4 * N_CHUNKS * N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.02
      w_ffn_s = mx.random.normal((4 * N_CHUNKS, N_SLOTS), dtype=mx.float16) * 0.2

      norm_a = mx.ones((SLOT_DIM,), dtype=mx.float16)
      norm_f = mx.ones((SLOT_DIM,), dtype=mx.float16)
      norm_in = mx.ones((D_MODEL,), dtype=mx.float16)

      layer = {
          "w_qkv": w_qkv, "w_o": w_o,
          "w_g": w_g, "w_u": w_u, "w_d": w_d, "w_gu_cat": w_gu_cat, "w_gu_il": w_gu_il,
          "r_attn_w": r_attn_w, "r_attn_s": r_attn_s, "w_attn_w": w_attn_w, "w_attn_s": w_attn_s,
          "r_ffn_w": r_ffn_w, "r_ffn_s": r_ffn_s, "w_ffn_w": w_ffn_w, "w_ffn_s": w_ffn_s,
          "norm_a": norm_a, "norm_f": norm_f, "norm_in": norm_in,
      }
      self.layers.append(layer)

      def nb(x):
        return x.nbytes if isinstance(x, mx.array) else sum(t.nbytes for t in x)
      self.ffn_bytes += nb(w_g) + nb(w_u) + nb(w_d)
      self.attn_bytes += nb(w_qkv) + nb(w_o)
      self.route_bytes += sum(nb(layer[k]) for k in ("r_attn_w", "r_attn_s", "w_attn_w", "w_attn_s", "r_ffn_w", "r_ffn_s", "w_ffn_w", "w_ffn_s"))

    self.final_r_s = mx.random.normal((N_CHUNKS, N_SLOTS), dtype=mx.float16) * 0.2
    self.final_norm = mx.ones((D_MODEL,), dtype=mx.float16)
    self.lm_head = mk_w(VOCAB, D_MODEL)
    self.lm_head_bytes = self.lm_head.nbytes if isinstance(self.lm_head, mx.array) else sum(t.nbytes for t in self.lm_head)

    # Pre-allocated KV caches for all 24 layers: [1, N_KV_HEADS, MAX_CTX, HEAD_DIM]
    self.k_cache = [mx.zeros((1, N_KV_HEADS, MAX_CTX, HEAD_DIM), dtype=mx.float16) for _ in range(NL)]
    self.v_cache = [mx.zeros((1, N_KV_HEADS, MAX_CTX, HEAD_DIM), dtype=mx.float16) for _ in range(NL)]
    mx.eval(self.layers, self.final_r_s, self.final_norm, self.lm_head, self.k_cache, self.v_cache)

  def ffn_forward(self, x: mx.array, layer: dict[str, Any], force_stock: bool = False) -> mx.array:
    m_eff = x.shape[0]
    p = self.precision
    if force_stock or (p == "fp16" and m_eff == 1) or (p == "int4" and m_eff <= 2) or (p == "int8" and m_eff <= 2):
      g, u = mx.split(_lin(x, layer["w_gu_cat"], p), 2, axis=-1)
      return _lin(nn.silu(g) * u, layer["w_d"], p)

    if p == "fp16":
      if m_eff <= 4:
        tot_gu = ((D_FF * 32 + 127) // 128) * 128
        tot_dn = (((D_MODEL // 2) * 32 + 127) // 128) * 128
        act = _K_FP16_IL_GU(
            inputs=[x, layer["w_gu_il"]], template=[("K", m_eff), ("D_IN", D_MODEL), ("N_OUT", D_FF)],
            grid=(tot_gu, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m_eff, D_FF)], output_dtypes=[mx.float16],
        )[0]
        return _K_FP16_IL_DN(
            inputs=[act, layer["w_d"]], template=[("K", m_eff), ("D_IN", D_FF), ("N_OUT", D_MODEL), ("ROWS_PER_SG", 2)],
            grid=(tot_dn, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m_eff, D_MODEL)], output_dtypes=[mx.float16],
        )[0]
      bm, bn, sgm, sgn = _tile_for(m_eff, quant=False)
      gm = (m_eff + bm - 1) // bm
      act = _K_FP16_SG_GU(
          inputs=[x, layer["w_g"], layer["w_u"]],
          template=[("M_REAL", m_eff), ("D_IN", D_MODEL), ("N_OUT", D_FF), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
          grid=(((D_FF + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_FF)], output_dtypes=[mx.float16],
      )[0]
      return _K_FP16_SG_DN(
          inputs=[act, layer["w_d"]],
          template=[("M_REAL", m_eff), ("D_IN", D_FF), ("N_OUT", D_MODEL), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
          grid=(((D_MODEL + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_MODEL)], output_dtypes=[mx.float16],
      )[0]

    if p == "int8":
      if m_eff >= 24:
        g, u = mx.split(_lin(x, layer["w_gu_cat"], "int8"), 2, axis=-1)
        return _lin(nn.silu(g) * u, layer["w_d"], "int8")
      bm, bn, sgm, sgn = _tile_for(m_eff, quant=True)
      gm = (m_eff + bm - 1) // bm
      wg, wu, wd = layer["w_g"], layer["w_u"], layer["w_d"]
      act = _K_Q8_SG_GU(
          inputs=[x, wg[0], wg[1], wg[2], wu[0], wu[1], wu[2]],
          template=[("M_REAL", m_eff), ("D_IN", D_MODEL), ("N_OUT", D_FF), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
          grid=(((D_FF + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_FF)], output_dtypes=[mx.float16],
      )[0]
      return _K_Q8_SG_DN(
          inputs=[act, wd[0], wd[1], wd[2]],
          template=[("M_REAL", m_eff), ("D_IN", D_FF), ("N_OUT", D_MODEL), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
          grid=(((D_MODEL + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_MODEL)], output_dtypes=[mx.float16],
      )[0]

    # INT4
    wg, wu, wd = layer["w_g"], layer["w_u"], layer["w_d"]
    if m_eff <= 4:
      rps = 4
      act = _K_Q4_256_GU(
          inputs=[x, wg[0], wg[1], wg[2], wu[0], wu[1], wu[2]],
          template=[("K", m_eff), ("D_IN", D_MODEL), ("N_OUT", D_FF), ("ROWS_PER_SG", rps)],
          grid=(((D_FF + 4 * rps - 1) // (4 * rps)) * 128, 1, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_FF)], output_dtypes=[mx.float16],
      )[0]
      return _K_Q4_256_DN(
          inputs=[act, wd[0], wd[1], wd[2]],
          template=[("K", m_eff), ("D_IN", D_FF), ("N_OUT", D_MODEL), ("ROWS_PER_SG", rps)],
          grid=(((D_MODEL + 4 * rps - 1) // (4 * rps)) * 128, 1, 1), threadgroup=(128, 1, 1),
          output_shapes=[(m_eff, D_MODEL)], output_dtypes=[mx.float16],
      )[0]
    if m_eff >= 32:
      g, u = mx.split(_lin(x, layer["w_gu_cat"], "int4"), 2, axis=-1)
      return _lin(nn.silu(g) * u, wd, "int4")
    bm, bn, sgm, sgn = _tile_for(m_eff, quant=True)
    gm = (m_eff + bm - 1) // bm
    act = _K_Q4_SG_GU(
        inputs=[x, wg[0], wg[1], wg[2], wu[0], wu[1], wu[2]],
        template=[("M_REAL", m_eff), ("D_IN", D_MODEL), ("N_OUT", D_FF), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((D_FF + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m_eff, D_FF)], output_dtypes=[mx.float16],
    )[0]
    return _K_Q4_SG_DN(
        inputs=[act, wd[0], wd[1], wd[2]],
        template=[("M_REAL", m_eff), ("D_IN", D_FF), ("N_OUT", D_MODEL), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((D_MODEL + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m_eff, D_MODEL)], output_dtypes=[mx.float16],
    )[0]

  def forward_e2e(self, m_in: mx.array, pos: int, k_branches: int, force_stock_ffn: bool = False) -> mx.array:
    """Full 24-layer Control-less Loom + MIMO-FFN decode/verify pass for V tokens at KV offset `pos`."""
    v = m_in.shape[0]
    m_state = m_in
    scale = 1.0 / math.sqrt(HEAD_DIM)
    depth_s = mx.array(1.0 / math.sqrt(NL), dtype=mx.float16)
    mask = "causal" if v > 1 else None
    kv_end = pos + v
    kn_chunks = k_branches * N_CHUNKS
    kn_rows = kn_chunks * N_SLOTS

    for i, ly in enumerate(self.layers):
      # --- A. Attention block (strictly V tokens, independent of K!) ---
      m_norm = _per_slot_rmsnorm(m_state, ly["norm_a"])
      s0 = m_norm[:, 0, :]
      ra = _slot0_ports(s0, ly["r_attn_w"], ly["r_attn_s"], N_CHUNKS)    # [V, 4, 12]
      wa = _slot0_ports(s0, ly["w_attn_w"], ly["w_attn_s"], N_CHUNKS)    # [V, 4, 12]
      u_a = (ra @ m_norm).reshape(v, D_MODEL)                            # [V, 2048]

      lin_fn = (lambda a, b: _lin(a, b, self.precision)) if force_stock_ffn else (lambda a, b: _lin_fast(a, b, self.precision))
      qkv = lin_fn(u_a, ly["w_qkv"])                                     # [V, 3072]
      q = qkv[:, :D_MODEL].reshape(1, v, N_Q_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
      k_new = qkv[:, D_MODEL : D_MODEL + N_KV_HEADS * HEAD_DIM].reshape(1, v, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
      v_new = qkv[:, D_MODEL + N_KV_HEADS * HEAD_DIM :].reshape(1, v, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

      # Partial RoPE (Da Xiao Method 1: 32 RoPE || 96 NoPE)
      q = mx.fast.rope(q, dims=ROPE_DIMS, traditional=False, base=10000.0, scale=1.0, offset=pos)
      k_new = mx.fast.rope(k_new, dims=ROPE_DIMS, traditional=False, base=10000.0, scale=1.0, offset=pos)

      self.k_cache[i][:, :, pos:kv_end, :] = k_new
      self.v_cache[i][:, :, pos:kv_end, :] = v_new
      k_ctx = self.k_cache[i][:, :, :kv_end, :]
      v_ctx = self.v_cache[i][:, :, :kv_end, :]

      attn_out = mx.fast.scaled_dot_product_attention(q, k_ctx, v_ctx, scale=scale, mask=mask)
      attn_out = attn_out.transpose(0, 2, 1, 3).reshape(v, D_MODEL)
      o_a = lin_fn(attn_out, ly["w_o"]).reshape(v, N_CHUNKS, SLOT_DIM)

      m_state = _frob_rmsnorm(m_state + depth_s * (wa.transpose(0, 2, 1) @ o_a))

      # --- B. MIMO-FFN block (M_eff = V * K!) ---
      m_norm = _per_slot_rmsnorm(m_state, ly["norm_f"])
      s0 = m_norm[:, 0, :]
      rf = _slot0_ports(s0, ly["r_ffn_w"][:kn_rows], ly["r_ffn_s"][:kn_chunks], kn_chunks)   # [V, K*4, 12]
      wf = _slot0_ports(s0, ly["w_ffn_w"][:kn_rows], ly["w_ffn_s"][:kn_chunks], kn_chunks)   # [V, K*4, 12]
      u_f = (rf @ m_norm).reshape(v * k_branches, D_MODEL)                                   # [V*K, 2048]
      u_f = mx.fast.rms_norm(u_f, ly["norm_in"], 1e-5)

      y_f = self.ffn_forward(u_f, ly, force_stock=force_stock_ffn)                           # [V*K, 2048]
      y_slots = y_f.reshape(v, kn_chunks, SLOT_DIM)
      m_state = _frob_rmsnorm(m_state + depth_s * (wf.transpose(0, 2, 1) @ y_slots))

    # --- C. Final MRead + lm_head (V tokens ONLY!) ---
    h_out = (self.final_r_s[None, :, :] @ m_state).reshape(v, D_MODEL)
    h_out = mx.fast.rms_norm(h_out, self.final_norm, 1e-5)
    return _lin(h_out, self.lm_head, self.precision) if force_stock_ffn else _lin_fast(h_out, self.lm_head, self.precision)

  def breakdown_step(self, v: int, pos: int, k_branches: int, iters: int = 6) -> dict[str, float]:
    """Measure isolated 24-layer Attention+KV, M-Routing, MIMO-FFN, and lm_head times."""
    m_in = mx.random.normal((v, N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.1
    u_a_in = mx.random.normal((v, D_MODEL), dtype=mx.float16) * 0.1
    u_f_in = mx.random.normal((v * k_branches, D_MODEL), dtype=mx.float16) * 0.1
    o_a_in = mx.random.normal((v, N_CHUNKS, SLOT_DIM), dtype=mx.float16) * 0.1
    y_f_in = mx.random.normal((v, k_branches * N_CHUNKS, SLOT_DIM), dtype=mx.float16) * 0.1
    mx.eval(m_in, u_a_in, u_f_in, o_a_in, y_f_in)

    scale = 1.0 / math.sqrt(HEAD_DIM)
    depth_s = mx.array(1.0 / math.sqrt(NL), dtype=mx.float16)
    mask = "causal" if v > 1 else None
    kv_end = pos + v
    kn_chunks = k_branches * N_CHUNKS
    kn_rows = kn_chunks * N_SLOTS

    def run_attn():
      h = u_a_in
      for i, ly in enumerate(self.layers):
        qkv = _lin_fast(h, ly["w_qkv"], self.precision)
        q = qkv[:, :D_MODEL].reshape(1, v, N_Q_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k_new = qkv[:, D_MODEL : D_MODEL + N_KV_HEADS * HEAD_DIM].reshape(1, v, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v_new = qkv[:, D_MODEL + N_KV_HEADS * HEAD_DIM :].reshape(1, v, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dims=ROPE_DIMS, traditional=False, base=10000.0, scale=1.0, offset=pos)
        k_new = mx.fast.rope(k_new, dims=ROPE_DIMS, traditional=False, base=10000.0, scale=1.0, offset=pos)
        self.k_cache[i][:, :, pos:kv_end, :] = k_new
        self.v_cache[i][:, :, pos:kv_end, :] = v_new
        out = mx.fast.scaled_dot_product_attention(q, self.k_cache[i][:, :, :kv_end, :], self.v_cache[i][:, :, :kv_end, :], scale=scale, mask=mask)
        h = _lin_fast(out.transpose(0, 2, 1, 3).reshape(v, D_MODEL), ly["w_o"], self.precision)
      return h

    def run_route():
      ms = m_in
      acc = mx.zeros((1,), dtype=mx.float16)
      for ly in self.layers:
        mn = _per_slot_rmsnorm(ms, ly["norm_a"])
        s0 = mn[:, 0, :]
        ra = _slot0_ports(s0, ly["r_attn_w"], ly["r_attn_s"], N_CHUNKS)
        wa = _slot0_ports(s0, ly["w_attn_w"], ly["w_attn_s"], N_CHUNKS)
        ua = (ra @ mn).reshape(v, D_MODEL)
        ms = _frob_rmsnorm(ms + depth_s * (wa.transpose(0, 2, 1) @ o_a_in))
        mn = _per_slot_rmsnorm(ms, ly["norm_f"])
        s0 = mn[:, 0, :]
        rf = _slot0_ports(s0, ly["r_ffn_w"][:kn_rows], ly["r_ffn_s"][:kn_chunks], kn_chunks)
        wf = _slot0_ports(s0, ly["w_ffn_w"][:kn_rows], ly["w_ffn_s"][:kn_chunks], kn_chunks)
        uf = mx.fast.rms_norm((rf @ mn).reshape(v * k_branches, D_MODEL), ly["norm_in"], 1e-5)
        ms = _frob_rmsnorm(ms + depth_s * (wf.transpose(0, 2, 1) @ y_f_in))
        acc = acc + ua[0, 0] + uf[0, 0]
      return ms, acc

    def run_ffn():
      h = u_f_in
      for ly in self.layers:
        h = h + self.ffn_forward(h, ly)
      return h

    def run_head():
      h_out = (self.final_r_s[None, :, :] @ m_in).reshape(v, D_MODEL)
      h_out = mx.fast.rms_norm(h_out, self.final_norm, 1e-5)
      return _lin_fast(h_out, self.lm_head, self.precision)

    parts = [("attn", run_attn), ("route", run_route), ("ffn", run_ffn), ("head", run_head)]
    for _, fn in parts:
      for _ in range(2):
        mx.eval(fn())
    mx.synchronize()
    out: dict[str, float] = {}
    for name, fn in parts:
      t0 = time.perf_counter()
      for _ in range(iters):
        mx.eval(fn())
      mx.synchronize()
      out[name] = (time.perf_counter() - t0) / iters * 1000.0
    return out


# =============================================================================
# 4. Numerical Parity Check (Including Q8-SGMM & Causal E2E Forward!)
# =============================================================================
def verify_e2e_and_q8() -> None:
  mx.random.seed(99)
  d, dff = 512, 1024
  wg = mx.random.normal((dff, d), dtype=mx.float16) * 0.05
  wu = mx.random.normal((dff, d), dtype=mx.float16) * 0.05
  wd = mx.random.normal((d, dff), dtype=mx.float16) * 0.05
  wg8 = mx.quantize(wg, group_size=64, bits=8)
  wu8 = mx.quantize(wu, group_size=64, bits=8)
  wd8 = mx.quantize(wd, group_size=64, bits=8)
  mx.eval(wg8, wu8, wd8)

  for m in [1, 3, 5, 8, 12, 16, 24, 32]:
    x = mx.random.normal((m, d), dtype=mx.float16)
    ref = mx.quantized_matmul(
        nn.silu(mx.quantized_matmul(x, *wg8, transpose=True, group_size=64, bits=8))
        * mx.quantized_matmul(x, *wu8, transpose=True, group_size=64, bits=8),
        *wd8, transpose=True, group_size=64, bits=8,
    )
    bm, bn, sgm, sgn = _tile_for(m, quant=True)
    gm = (m + bm - 1) // bm
    act = _K_Q8_SG_GU(
        inputs=[x, wg8[0], wg8[1], wg8[2], wu8[0], wu8[1], wu8[2]],
        template=[("M_REAL", m), ("D_IN", d), ("N_OUT", dff), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((dff + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m, dff)], output_dtypes=[mx.float16],
    )[0]
    got = _K_Q8_SG_DN(
        inputs=[act, wd8[0], wd8[1], wd8[2]],
        template=[("M_REAL", m), ("D_IN", dff), ("N_OUT", d), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
        grid=(((d + bn - 1) // bn) * 128, gm, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m, d)], output_dtypes=[mx.float16],
    )[0]
    mx.eval(ref, got)
    err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert err < 2e-2, f"Q8-SGMM mismatch at M={m}: {err}"
  print("Verified Q8-SGMM fused SwiGLU across M = 1..32 (max err < 2e-2)!")


def bench_k_interleaved(model: ControlLessMimo15B, v: int, pos: int, iters: int, rounds: int = 3) -> dict[int, float]:
  m_in = mx.random.normal((v, N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.1
  mx.eval(m_in)
  for k in K_LIST:
    for _ in range(2):
      mx.eval(model.forward_e2e(m_in, pos, k))
  mx.synchronize()
  samples: dict[int, list[float]] = {k: [] for k in K_LIST}
  for _ in range(rounds):
    for k in K_LIST:
      mx.synchronize()
      t0 = time.perf_counter()
      for _ in range(iters):
        mx.eval(model.forward_e2e(m_in, pos, k))
      mx.synchronize()
      samples[k].append((time.perf_counter() - t0) / iters * 1000.0)
  return {k: float(np.median(vals)) for k, vals in samples.items()}


def run_all() -> None:
  verify_e2e_and_q8()
  all_res: dict[str, Any] = {}

  for prec, iters_512, iters_4k in [("fp16", 5, 4), ("int8", 6, 5), ("int4", 7, 5)]:
    model = ControlLessMimo15B(prec)
    # Single-layer FFN + linear parity check (exact < 1e-2) + 24-layer E2E check
    u_chk = mx.random.normal((6, D_MODEL), dtype=mx.float16) * 0.5
    f_cus = model.ffn_forward(u_chk, model.layers[0], force_stock=False)
    f_ref = model.ffn_forward(u_chk, model.layers[0], force_stock=True)
    l_cus = _lin_fast(u_chk[:3], model.layers[0]["w_qkv"], prec)
    l_ref = _lin(u_chk[:3], model.layers[0]["w_qkv"], prec)
    m_chk = mx.random.normal((3, N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.1
    y_cus = model.forward_e2e(m_chk, 64, 2, force_stock_ffn=False)
    y_ref = model.forward_e2e(m_chk, 64, 2, force_stock_ffn=True)
    mx.eval(f_cus, f_ref, l_cus, l_ref, y_cus, y_ref)
    f_err = float(mx.max(mx.abs(f_cus.astype(mx.float32) - f_ref.astype(mx.float32))).item())
    l_err = float(mx.max(mx.abs(l_cus.astype(mx.float32) - l_ref.astype(mx.float32))).item())
    rel = float(mx.max(mx.abs(y_cus.astype(mx.float32) - y_ref.astype(mx.float32))).item()) / max(1.0, float(mx.max(mx.abs(y_ref.astype(mx.float32))).item()))
    assert f_err < 2e-2 and l_err < 2e-2 and rel < 5e-2, f"Parity fail {prec}: ffn={f_err}, lin={l_err}, e2e_rel={rel}"

    tot_mb = (model.ffn_bytes + model.attn_bytes + model.route_bytes + model.lm_head_bytes) / (1024 * 1024)
    print(f"\n===================================================================================================")
    print(f"1.35B Control-less Loom + MIMO-FFN E2E Decode [{prec.upper()}] | Weights={tot_mb:.1f} MB "
          f"(FFN {model.ffn_bytes/1048576:.0f} + Attn {model.attn_bytes/1048576:.0f} + Head {model.lm_head_bytes/1048576:.0f} + Route {model.route_bytes/1048576:.0f} MB) | E2E parity rel={rel:.2e}")
    print(f"===================================================================================================")

    # Check if Q8-SGMM beats Stock Q8 at M=3..32 (print 1-line check)
    if prec == "int8":
      m_in4 = mx.random.normal((2, N_SLOTS, SLOT_DIM), dtype=mx.float16) * 0.1
      mx.eval(m_in4)
      for _ in range(2):
        mx.eval(model.forward_e2e(m_in4, 512, 2, force_stock_ffn=False))
        mx.eval(model.forward_e2e(m_in4, 512, 2, force_stock_ffn=True))
      mx.synchronize()
      t0 = time.perf_counter()
      for _ in range(4): mx.eval(model.forward_e2e(m_in4, 512, 2, force_stock_ffn=False))
      mx.synchronize(); tc = (time.perf_counter() - t0) / 4 * 1000
      t0 = time.perf_counter()
      for _ in range(4): mx.eval(model.forward_e2e(m_in4, 512, 2, force_stock_ffn=True))
      mx.synchronize(); ts = (time.perf_counter() - t0) / 4 * 1000
      print(f"  [INT8 sanity @ V=2,K=2 (M=4): Q8-SGMM E2E={tc:.2f}ms vs Stock Q8 E2E={ts:.2f}ms]")

    # --- 1. Full V in [1, 2, 3, 4, 5, 6, 8] x K in [1, 2, 3, 4] at ctx=512 ---
    print(f"\n  [ctx = 512] End-to-End 24-Layer Decode Latency (ms) & Ratio vs (V=1, K=1):")
    print(f"  {'V (γ)':>7} | {'K=1 ms':>12} | {'K=2 ms (vs K1)':>16} | {'K=3 ms (vs K1)':>16} | {'K=4 ms (vs K1)':>16}")
    print("  " + "-" * 79)
    grid_512: dict[str, Any] = {}
    base_v1k1 = None
    for v in V_LIST:
      med = bench_k_interleaved(model, v=v, pos=512, iters=iters_512, rounds=5)
      if v == 1:
        base_v1k1 = med[1]
      grid_512[str(v)] = {str(k): med[k] for k in K_LIST}
      c1 = f"{med[1]:5.2f} ({med[1]/base_v1k1:4.2f}x)"
      c2 = f"{med[2]:5.2f} ({med[2]/med[1]:4.2f}x)"
      c3 = f"{med[3]:5.2f} ({med[3]/med[1]:4.2f}x)"
      c4 = f"{med[4]:5.2f} ({med[4]/med[1]:4.2f}x)"
      print(f"  {v:2d} (γ={v-1}) | {c1:>12} | {c2:>16} | {c3:>16} | {c4:>16}")

    # --- 2. Longer Context KV-Cache Check: ctx = 4096 ---
    print(f"\n  [ctx = 4096] End-to-End 24-Layer Decode Latency (ms) & Ratio vs K=1:")
    print(f"  {'V (γ)':>7} | {'K=1 ms':>12} | {'K=2 ms (vs K1)':>16} | {'K=3 ms (vs K1)':>16} | {'K=4 ms (vs K1)':>16}")
    print("  " + "-" * 79)
    grid_4k: dict[str, Any] = {}
    base_4k = None
    for v in [1, 3, 4, 6, 8]:
      med = bench_k_interleaved(model, v=v, pos=4096, iters=iters_4k, rounds=4)
      if v == 1:
        base_4k = med[1]
      grid_4k[str(v)] = {str(k): med[k] for k in K_LIST}
      c1 = f"{med[1]:5.2f} ({med[1]/base_4k:4.2f}x)"
      c2 = f"{med[2]:5.2f} ({med[2]/med[1]:4.2f}x)"
      c3 = f"{med[3]:5.2f} ({med[3]/med[1]:4.2f}x)"
      c4 = f"{med[4]:5.2f} ({med[4]/med[1]:4.2f}x)"
      print(f"  {v:2d} (γ={v-1}) | {c1:>12} | {c2:>16} | {c3:>16} | {c4:>16}")

    # --- 3. Subsystem Breakdown (ctx=512, key V x K points) ---
    print(f"\n  [Subsystem Breakdown @ ctx = 512] (ms and % of sum):")
    print(f"  {'Config':>14} | {'Attn+KV':>12} | {'M-Route':>12} | {'MIMO-FFN':>13} | {'lm_head':>11} | {'Sum ms':>8}")
    print("  " + "-" * 83)
    bd_res: dict[str, Any] = {}
    for v, k in [(1, 1), (1, 2), (3, 1), (3, 2), (4, 2), (6, 2), (8, 1), (8, 2), (8, 4)]:
      bd = model.breakdown_step(v=v, pos=512, k_branches=k, iters=5)
      s = bd["attn"] + bd["route"] + bd["ffn"] + bd["head"]
      tag = f"V={v},K={k} (M={v*k})"
      bd_res[tag] = bd
      print(f"  {tag:>14} | {bd['attn']:5.2f} ({100*bd['attn']/s:4.1f}%) | {bd['route']:5.2f} ({100*bd['route']/s:4.1f}%) | "
            f"{bd['ffn']:6.2f} ({100*bd['ffn']/s:4.1f}%) | {bd['head']:4.2f} ({100*bd['head']/s:4.1f}%) | {s:8.2f}")

    all_res[prec] = {"ctx512": grid_512, "ctx4096": grid_4k, "breakdown": bd_res}
    del model
    mx.clear_cache()

  out_p = Path(__file__).parent / "bench_e2e_1_5b_m4_results.json"
  out_p.write_text(json.dumps(all_res, indent=2))
  print(f"\nSaved full E2E results to {out_p}")


if __name__ == "__main__":
  run_all()
