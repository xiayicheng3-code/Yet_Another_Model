"""Apple M4 Metal GPU Dynamic Verification Sweep: M_eff = 1 .. 64 (FP16 & INT4 q4_g64).

Compares across M_eff in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]:
  FP16 (350M & 1.5B, 24 layers):
    1. Stock MLX (`@mx.compile` fused W_gu cat + split + SiLU * u + W_down)
    2. IL-f4 vector kernel (M_eff <= 4 only; our low-M champion)
    3. SGMM-Fused (custom `simdgroup_matrix<half, 8, 8>` fused `W_gu + SiLU` & `W_down`
       with adaptive `BM in {8, 16, 32}`, zero `[M, 2*d_ff]` intermediate traffic in L2!)
  INT4 q4_g64 (350M & 1.5B, 24 layers):
    1. Stock MLX `quantized_matmul` (`@mx.compile`)
    2. Q4-256 vector kernel (M_eff <= 4 only)
    3. Q4-SGMM-Fused (custom Flash-Dequant `BK=64` + `simdgroup_matrix<half, 8, 8>` fused
       `W_gu + SiLU` & `W_down` with adaptive `BM in {8, 16, 32}`)

Strict best-of-column, DVFS-controlled interleaved 5-round medians.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

M_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]

_METAL_SGMM_HEADER = "#include <metal_simdgroup_matrix>\n"

# =============================================================================
# 1. FP16 Low-M Vector Champion (IL-f4, M_eff = 1..4)
# =============================================================================
_FP16_IL_GU_F4_SRC = r"""
    const uint sg_id = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row = sg_id;
    if (row >= N_OUT) return;

    float4 acc_g[K];
    float4 acc_u[K];
    for (int k = 0; k < K; ++k) {
        acc_g[k] = float4(0.0f);
        acc_u[k] = float4(0.0f);
    }

    const device half* wg_base = w_gu + (row * 2) * D_IN;
    const device half* wu_base = wg_base + D_IN;

    for (uint col = lane * 8; col < D_IN; col += 256) {
        float4 wg0 = float4(*reinterpret_cast<const device half4*>(wg_base + col));
        float4 wg1 = float4(*reinterpret_cast<const device half4*>(wg_base + col + 4));
        float4 wu0 = float4(*reinterpret_cast<const device half4*>(wu_base + col));
        float4 wu1 = float4(*reinterpret_cast<const device half4*>(wu_base + col + 4));
        for (int k = 0; k < K; ++k) {
            const device half* xp = x + k * D_IN + col;
            float4 x0 = float4(*reinterpret_cast<const device half4*>(xp));
            float4 x1 = float4(*reinterpret_cast<const device half4*>(xp + 4));
            acc_g[k] = fma(wg0, x0, acc_g[k]);
            acc_g[k] = fma(wg1, x1, acc_g[k]);
            acc_u[k] = fma(wu0, x0, acc_u[k]);
            acc_u[k] = fma(wu1, x1, acc_u[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        float gv = simd_sum(acc_g[k].x + acc_g[k].y + acc_g[k].z + acc_g[k].w);
        float uv = simd_sum(acc_u[k].x + acc_u[k].y + acc_u[k].z + acc_u[k].w);
        if (lane == 0) {
            out[k * N_OUT + row] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
"""

_FP16_DN_F4_SRC = r"""
    const uint sg_id = thread_position_in_grid.x >> 5;
    const uint lane = thread_index_in_simdgroup;
    const uint row_base = sg_id * ROWS_PER_SG;
    if (row_base >= N_OUT) return;

    float4 acc[K][ROWS_PER_SG];
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < ROWS_PER_SG; ++r)
            acc[k][r] = float4(0.0f);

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

# =============================================================================
# 2. FP16 Adaptive BM={8,16,32} simdgroup_matrix Fused W_gu+SiLU & W_down
#    Threadgroup: 128 threads = 4 SIMD groups (SG_M x SG_N = 4).
#    BK = 32, padded stride = 40 to avoid bank conflicts.
# =============================================================================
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

    simdgroup_matrix<float, 8, 8> ag[TM][TN];
    simdgroup_matrix<float, 8, 8> au[TM][TN];
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            ag[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 3;
            uint lk = (idx & 7) << 2;
            uint gm = m_base + lm;
            half4 v = (gm < M_REAL)
                ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        for (uint idx = tid; idx < BN * (BK / 4); idx += 128) {
            uint ln = idx >> 3;
            uint lk = (idx & 7) << 2;
            uint gn = n_base + ln;
            half4 vg = (gn < N_OUT)
                ? *reinterpret_cast<const device half4*>(wg + gn * D_IN + k_base + lk)
                : half4(0.0h);
            half4 vu = (gn < N_OUT)
                ? *reinterpret_cast<const device half4*>(wu + gn * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sWg + ln * STRIDE + lk) = vg;
            *reinterpret_cast<threadgroup half4*>(sWu + ln * STRIDE + lk) = vu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) {
                simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            }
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

    // Epilogue: fuse SiLU(G) * U inside threadgroup SRAM -> write [M, N_OUT] once!
    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sMem);
    threadgroup float* sU = sG + BM * BN;
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(ag[im][in], sG + off, BN);
            simdgroup_store(au[im][in], sU + off, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            float gv = sG[idx];
            float uv = sU[idx];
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
            uint lm = idx >> 3;
            uint lk = (idx & 7) << 2;
            uint gm = m_base + lm;
            half4 v = (gm < M_REAL)
                ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        for (uint idx = tid; idx < BN * (BK / 4); idx += 128) {
            uint ln = idx >> 3;
            uint lk = (idx & 7) << 2;
            uint gn = n_base + ln;
            half4 vw = (gn < N_OUT)
                ? *reinterpret_cast<const device half4*>(w + gn * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sW + ln * STRIDE + lk) = vw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) {
                simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            }
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mB;
                simdgroup_load(mB, sW + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) {
                    simdgroup_multiply_accumulate(acc[im][in], mA[im], mB, acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sMem);
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(acc[im][in], sO + off, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            out[gm * N_OUT + gn] = half(sO[idx]);
        }
    }
"""

# =============================================================================
# 3. INT4 (q4_g64) Low-M Vector Kernel (Q4-256, M_eff = 1..4)
# =============================================================================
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

    float acc_g[K][ROWS_PER_SG];
    float acc_u[K][ROWS_PER_SG];
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < ROWS_PER_SG; ++r) { acc_g[k][r] = 0.0f; acc_u[k][r] = 0.0f; }

    for (uint c_base = 0; c_base < D_IN; c_base += TILE_K) {
        for (int k = 0; k < K; ++k) {
            const uint cl = tid_in_tg * 2;
            *reinterpret_cast<threadgroup half2*>(sx + k * TILE_K + cl) =
                *reinterpret_cast<const device half2*>(x + k * D_IN + c_base + cl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = c_base + lane * 8;
        const uint pcol = col >> 3;
        const uint gcol = col >> 6;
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
                half sg = wg_s[row * GRP_STRIDE + gcol];
                half bg = wg_b[row * GRP_STRIDE + gcol];
                half4 wg0 = half4(half(wgp & 0xFu), half((wgp >> 4) & 0xFu), half((wgp >> 8) & 0xFu), half((wgp >> 12) & 0xFu)) * sg + bg;
                half4 wg1 = half4(half((wgp >> 16) & 0xFu), half((wgp >> 20) & 0xFu), half((wgp >> 24) & 0xFu), half((wgp >> 28) & 0xFu)) * sg + bg;

                uint wup = wu_q[row * PACK_STRIDE + pcol];
                half su = wu_s[row * GRP_STRIDE + gcol];
                half bu = wu_b[row * GRP_STRIDE + gcol];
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
                float gv = simd_sum(acc_g[k][r]);
                float uv = simd_sum(acc_u[k][r]);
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

        const uint col = c_base + lane * 8;
        const uint pcol = col >> 3;
        const uint gcol = col >> 6;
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
                half sc = w_s[row * GRP_STRIDE + gcol];
                half bi = w_b[row * GRP_STRIDE + gcol];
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

# =============================================================================
# 4. INT4 Flash-Dequant (BK=64 == group_size) + simdgroup_matrix Fused W_gu+SiLU & W_down!
#    Every thread dequantizes uint2 (16 nibbles = 1/4 of a group of 64) straight into
#    threadgroup SRAM sW[BN][64], amortized over BM={8,16,32} rows via hardware 8x8x8 MMA!
# =============================================================================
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

    simdgroup_matrix<float, 8, 8> ag[TM][TN];
    simdgroup_matrix<float, 8, 8> au[TM][TN];
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            ag[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m_off = sg_m * (TM * 8);
    const uint sg_n_off = sg_n * (TN * 8);

    const device uint2* wg_q2 = reinterpret_cast<const device uint2*>(wg_q);
    const device uint2* wu_q2 = reinterpret_cast<const device uint2*>(wu_q);

    for (uint k_base = 0; k_base < D_IN; k_base += BK) {
        for (uint idx = tid; idx < BM * (BK / 4); idx += 128) {
            uint lm = idx >> 4;
            uint lk = (idx & 15) << 2;
            uint gm = m_base + lm;
            half4 v = (gm < M_REAL)
                ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        // 4 threads per row (each handles 16 weights = uint2) -> BN * 4 total tasks
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2;
            uint lc = (idx & 3) << 4;
            uint gn = n_base + ln;
            if (gn < N_OUT) {
                uint p2 = gn * PACK2_STRIDE + ((k_base + lc) >> 4);
                uint gi = gn * GRP_STRIDE + gcol;

                uint2 wgp = wg_q2[p2];
                half sg_v = wg_s[gi];
                half bg_v = wg_b[gi];
                uint gx = wgp.x, gy = wgp.y;
                threadgroup half* dst_g = sWg + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dst_g +  0) = half4(half(gx & 0xFu), half((gx >> 4) & 0xFu), half((gx >> 8) & 0xFu), half((gx >> 12) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dst_g +  4) = half4(half((gx >> 16) & 0xFu), half((gx >> 20) & 0xFu), half((gx >> 24) & 0xFu), half((gx >> 28) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dst_g +  8) = half4(half(gy & 0xFu), half((gy >> 4) & 0xFu), half((gy >> 8) & 0xFu), half((gy >> 12) & 0xFu)) * sg_v + bg_v;
                *reinterpret_cast<threadgroup half4*>(dst_g + 12) = half4(half((gy >> 16) & 0xFu), half((gy >> 20) & 0xFu), half((gy >> 24) & 0xFu), half((gy >> 28) & 0xFu)) * sg_v + bg_v;

                uint2 wup = wu_q2[p2];
                half su_v = wu_s[gi];
                half bu_v = wu_b[gi];
                uint ux = wup.x, uy = wup.y;
                threadgroup half* dst_u = sWu + ln * STRIDE + lc;
                *reinterpret_cast<threadgroup half4*>(dst_u +  0) = half4(half(ux & 0xFu), half((ux >> 4) & 0xFu), half((ux >> 8) & 0xFu), half((ux >> 12) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(dst_u +  4) = half4(half((ux >> 16) & 0xFu), half((ux >> 20) & 0xFu), half((ux >> 24) & 0xFu), half((ux >> 28) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(dst_u +  8) = half4(half(uy & 0xFu), half((uy >> 4) & 0xFu), half((uy >> 8) & 0xFu), half((uy >> 12) & 0xFu)) * su_v + bu_v;
                *reinterpret_cast<threadgroup half4*>(dst_u + 12) = half4(half((uy >> 16) & 0xFu), half((uy >> 20) & 0xFu), half((uy >> 24) & 0xFu), half((uy >> 28) & 0xFu)) * su_v + bu_v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> mA[TM];
            for (uint im = 0; im < TM; ++im) {
                simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            }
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
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(ag[im][in], sG + off, BN);
            simdgroup_store(au[im][in], sU + off, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            float gv = sG[idx];
            float uv = sU[idx];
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
            uint lm = idx >> 4;
            uint lk = (idx & 15) << 2;
            uint gm = m_base + lm;
            half4 v = (gm < M_REAL)
                ? *reinterpret_cast<const device half4*>(x + gm * D_IN + k_base + lk)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sX + lm * STRIDE + lk) = v;
        }
        const uint gcol = k_base >> 6;
        for (uint idx = tid; idx < BN * 4; idx += 128) {
            uint ln = idx >> 2;
            uint lc = (idx & 3) << 4;
            uint gn = n_base + ln;
            if (gn < N_OUT) {
                uint p2 = gn * PACK2_STRIDE + ((k_base + lc) >> 4);
                uint gi = gn * GRP_STRIDE + gcol;
                uint2 wp = w_q2[p2];
                half sc = w_s[gi];
                half bi = w_b[gi];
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
            for (uint im = 0; im < TM; ++im) {
                simdgroup_load(mA[im], sX + (sg_m_off + im * 8) * STRIDE + kk, STRIDE);
            }
            for (uint in = 0; in < TN; ++in) {
                simdgroup_matrix<half, 8, 8> mB;
                simdgroup_load(mB, sW + (sg_n_off + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint im = 0; im < TM; ++im) {
                    simdgroup_multiply_accumulate(acc[im][in], mA[im], mB, acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sMem);
    for (uint im = 0; im < TM; ++im) {
        for (uint in = 0; in < TN; ++in) {
            uint off = (sg_m_off + im * 8) * BN + (sg_n_off + in * 8);
            simdgroup_store(acc[im][in], sO + off, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = m_base + lm;
        uint gn = n_base + ln;
        if (gm < M_REAL && gn < N_OUT) {
            out[gm * N_OUT + gn] = half(sO[idx]);
        }
    }
"""

_K_FP16_IL_GU = mx.fast.metal_kernel(name="sw_fp16_il_gu", input_names=["x", "w_gu"], output_names=["out"], source=_FP16_IL_GU_F4_SRC)
_K_FP16_IL_DN = mx.fast.metal_kernel(name="sw_fp16_il_dn", input_names=["x", "w"], output_names=["out"], source=_FP16_DN_F4_SRC)

_K_FP16_SGMM_GU = mx.fast.metal_kernel(
    name="sw_fp16_sgmm_gu", input_names=["x", "wg", "wu"], output_names=["out"],
    source=_FP16_SGMM_GU_SRC, header=_METAL_SGMM_HEADER,
)
_K_FP16_SGMM_DN = mx.fast.metal_kernel(
    name="sw_fp16_sgmm_dn", input_names=["x", "w"], output_names=["out"],
    source=_FP16_SGMM_DN_SRC, header=_METAL_SGMM_HEADER,
)

_K_Q4_256_GU = mx.fast.metal_kernel(
    name="sw_q4_256_gu", input_names=["x", "wg_q", "wg_s", "wg_b", "wu_q", "wu_s", "wu_b"],
    output_names=["out"], source=_Q4_256_GU_SRC,
)
_K_Q4_256_DN = mx.fast.metal_kernel(
    name="sw_q4_256_dn", input_names=["x", "w_q", "w_s", "w_b"],
    output_names=["out"], source=_Q4_256_DN_SRC,
)

_K_Q4_SGMM_GU = mx.fast.metal_kernel(
    name="sw_q4_sgmm_gu", input_names=["x", "wg_q", "wg_s", "wg_b", "wu_q", "wu_s", "wu_b"],
    output_names=["out"], source=_Q4_SGMM_GU_SRC, header=_METAL_SGMM_HEADER,
)
_K_Q4_SGMM_DN = mx.fast.metal_kernel(
    name="sw_q4_sgmm_dn", input_names=["x", "w_q", "w_s", "w_b"],
    output_names=["out"], source=_Q4_SGMM_DN_SRC, header=_METAL_SGMM_HEADER,
)


def pick_sgmm_tile(m_eff: int, is_q4: bool = False) -> tuple[int, int, int, int]:
  """Return (BM, BN, SG_M, SG_N) with SG_M * SG_N == 4."""
  if m_eff <= 8:
    # BM=8, BN=64 (1x4 SGs): 4x more weight rows per sX load, tiny SRAM (<=9KB)
    return (8, 64, 1, 4) if not is_q4 else (8, 32, 1, 4)
  if m_eff <= 16:
    return (16, 32, 2, 2)
  return (32, 32, 2, 2)


def fp16_sgmm_ffn(x: mx.array, wg: mx.array, wu: mx.array, wd: mx.array, tile: tuple[int, int, int, int]) -> mx.array:
  m_real, d_in = x.shape
  dff = wg.shape[0]
  bm, bn, sgm, sgn = tile
  gm = (m_real + bm - 1) // bm
  gn_gu = (dff + bn - 1) // bn
  gn_dn = (d_in + bn - 1) // bn
  act = _K_FP16_SGMM_GU(
      inputs=[x, wg, wu],
      template=[("M_REAL", m_real), ("D_IN", d_in), ("N_OUT", dff), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
      grid=(gn_gu * 128, gm, 1),
      threadgroup=(128, 1, 1),
      output_shapes=[(m_real, dff)],
      output_dtypes=[mx.float16],
  )[0]
  return _K_FP16_SGMM_DN(
      inputs=[act, wd],
      template=[("M_REAL", m_real), ("D_IN", dff), ("N_OUT", d_in), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
      grid=(gn_dn * 128, gm, 1),
      threadgroup=(128, 1, 1),
      output_shapes=[(m_real, d_in)],
      output_dtypes=[mx.float16],
  )[0]


def q4_sgmm_ffn(x: mx.array, wg_q: tuple, wu_q: tuple, wd_q: tuple, dff: int, tile: tuple[int, int, int, int]) -> mx.array:
  m_real, d_in = x.shape
  bm, bn, sgm, sgn = tile
  gm = (m_real + bm - 1) // bm
  gn_gu = (dff + bn - 1) // bn
  gn_dn = (d_in + bn - 1) // bn
  act = _K_Q4_SGMM_GU(
      inputs=[x, wg_q[0], wg_q[1], wg_q[2], wu_q[0], wu_q[1], wu_q[2]],
      template=[("M_REAL", m_real), ("D_IN", d_in), ("N_OUT", dff), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
      grid=(gn_gu * 128, gm, 1),
      threadgroup=(128, 1, 1),
      output_shapes=[(m_real, dff)],
      output_dtypes=[mx.float16],
  )[0]
  return _K_Q4_SGMM_DN(
      inputs=[act, wd_q[0], wd_q[1], wd_q[2]],
      template=[("M_REAL", m_real), ("D_IN", dff), ("N_OUT", d_in), ("BM", bm), ("BN", bn), ("SG_M", sgm), ("SG_N", sgn)],
      grid=(gn_dn * 128, gm, 1),
      threadgroup=(128, 1, 1),
      output_shapes=[(m_real, d_in)],
      output_dtypes=[mx.float16],
  )[0]


def verify_all() -> None:
  mx.random.seed(123)
  d, dff = 512, 1024
  wg = mx.random.normal((dff, d), dtype=mx.float16) * 0.05
  wu = mx.random.normal((dff, d), dtype=mx.float16) * 0.05
  wd = mx.random.normal((d, dff), dtype=mx.float16) * 0.05
  wg_q = mx.quantize(wg, group_size=64, bits=4)
  wu_q = mx.quantize(wu, group_size=64, bits=4)
  wd_q = mx.quantize(wd, group_size=64, bits=4)
  mx.eval(wg, wu, wd, wg_q, wu_q, wd_q)

  for m in [1, 3, 6, 8, 12, 16, 24, 32, 48, 64]:
    x = mx.random.normal((m, d), dtype=mx.float16)
    ref_fp16 = (nn.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
    got_fp16 = fp16_sgmm_ffn(x, wg, wu, wd, pick_sgmm_tile(m, is_q4=False))
    ref_q4 = mx.quantized_matmul(
        nn.silu(mx.quantized_matmul(x, *wg_q, transpose=True, group_size=64, bits=4))
        * mx.quantized_matmul(x, *wu_q, transpose=True, group_size=64, bits=4),
        *wd_q, transpose=True, group_size=64, bits=4,
    )
    got_q4 = q4_sgmm_ffn(x, wg_q, wu_q, wd_q, dff, pick_sgmm_tile(m, is_q4=True))
    mx.eval(ref_fp16, got_fp16, ref_q4, got_q4)
    d_fp16 = float(mx.max(mx.abs(ref_fp16.astype(mx.float32) - got_fp16.astype(mx.float32))).item())
    d_q4 = float(mx.max(mx.abs(ref_q4.astype(mx.float32) - got_q4.astype(mx.float32))).item())
    assert d_fp16 < 2e-2, f"FP16 SGMM mismatch at M={m}: {d_fp16}"
    assert d_q4 < 2e-2, f"Q4 SGMM mismatch at M={m}: {d_q4}"
  print("Verified FP16 & INT4 simdgroup_matrix Fused SwiGLU kernels across M_eff = 1..64!")


def bench_interleaved(entries: list[tuple[str, Any, mx.array]], iters: int, rounds: int = 5) -> dict[str, float]:
  for _, fn, x in entries:
    for _ in range(2):
      mx.eval(fn(x))
  mx.synchronize()
  samples: dict[str, list[float]] = {n: [] for n, _, _ in entries}
  for _ in range(rounds):
    for n, fn, x in entries:
      mx.synchronize()
      t0 = time.perf_counter()
      for _ in range(iters):
        mx.eval(fn(x))
      mx.synchronize()
      samples[n].append((time.perf_counter() - t0) / iters * 1000.0)
  return {n: float(np.median(v)) for n, v in samples.items()}


def run_sweep() -> None:
  results: dict[str, Any] = {}

  # ---------------------------------------------------------------------------
  # 1. FP16 Sweep: 350M & 1.5B
  # ---------------------------------------------------------------------------
  for tag, nl, d, dff, iters in [
      ("350M_FP16", 24, 1024, 4096, 10),
      ("1.5B_FP16", 24, 2048, 5632, 6),
  ]:
    mx.random.seed(0)
    w_g = [mx.random.normal((dff, d), dtype=mx.float16) * 0.02 for _ in range(nl)]
    w_u = [mx.random.normal((dff, d), dtype=mx.float16) * 0.02 for _ in range(nl)]
    wgu_cat = [mx.concatenate([g, u], axis=0) for g, u in zip(w_g, w_u)]
    wgu_il = [mx.stack([g, u], axis=1).reshape(dff * 2, d) for g, u in zip(w_g, w_u)]
    w_dn = [mx.random.normal((d, dff), dtype=mx.float16) * 0.02 for _ in range(nl)]
    xs = {m: mx.random.normal((m, d), dtype=mx.float16) for m in M_LIST}
    mx.eval(w_g, w_u, wgu_cat, wgu_il, w_dn, xs)
    tot_b = sum(a.nbytes for a in wgu_cat) + sum(a.nbytes for a in w_dn)

    def make_stock():
      @mx.compile
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for gu, dn in zip(wgu_cat, w_dn):
          g, u = mx.split(h @ gu.T, 2, axis=-1)
          h = h + ((nn.silu(g) * u) @ dn.T)
        return h
      return fn

    def make_ilf4(m_val: int):
      tot_gu = ((dff * 32 + 127) // 128) * 128
      tot_dn = (((d // 2) * 32 + 127) // 128) * 128
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for gu, dn in zip(wgu_il, w_dn):
          act = _K_FP16_IL_GU(
              inputs=[h, gu], template=[("K", m_val), ("D_IN", d), ("N_OUT", dff)],
              grid=(tot_gu, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(m_val, dff)], output_dtypes=[mx.float16],
          )[0]
          h = h + _K_FP16_IL_DN(
              inputs=[act, dn], template=[("K", m_val), ("D_IN", dff), ("N_OUT", d), ("ROWS_PER_SG", 2)],
              grid=(tot_dn, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(m_val, d)], output_dtypes=[mx.float16],
          )[0]
        return h
      return fn

    def make_sgmm(m_val: int):
      tile = pick_sgmm_tile(m_val, is_q4=False)
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for wg, wu, dn in zip(w_g, w_u, w_dn):
          h = h + fp16_sgmm_ffn(h, wg, wu, dn, tile)
        return h
      return fn

    stock_fn = make_stock()
    entries = []
    for m in M_LIST:
      entries.append((f"stock|{m}", stock_fn, xs[m]))
      if m <= 4:
        entries.append((f"vec|{m}", make_ilf4(m), xs[m]))
      entries.append((f"sgmm|{m}", make_sgmm(m), xs[m]))

    med = bench_interleaved(entries, iters=iters, rounds=5)
    print(f"\n=== {tag} (L={nl}, d={d}, dff={dff} | FFN Weights = {tot_b/(1024*1024):.1f} MB) ===")
    print(f"{'M_eff':>5} | {'Stock ms':>9} | {'IL-f4 ms':>9} | {'SGMM ms':>9} | {'BEST ms':>8} | {'Best/M=1':>8} | {'ms/row':>7} | {'TF/s':>6} | {'Eff GB/s':>8} | {'Winner'}")
    print("-" * 104)
    best_m1 = min(med["stock|1"], med["vec|1"], med["sgmm|1"])
    rows = []
    for m in M_LIST:
      t_st = med[f"stock|{m}"]
      t_vc = med.get(f"vec|{m}", float("inf"))
      t_sg = med[f"sgmm|{m}"]
      cands = [("Stock", t_st), ("SGMM", t_sg)]
      if m <= 4:
        cands.append(("IL-f4", t_vc))
      win, t_best = min(cands, key=lambda kv: kv[1])
      flops = nl * 6.0 * m * d * dff
      tflops = (flops / 1e12) / (t_best / 1000.0)
      gbps = (tot_b / 1e9) / (t_best / 1000.0)
      vc_str = f"{t_vc:9.2f}" if m <= 4 else f"{'-':>9}"
      print(f"{m:5d} | {t_st:9.2f} | {vc_str} | {t_sg:9.2f} | {t_best:8.2f} | {t_best/best_m1:7.3f}x | {t_best/m:7.3f} | {tflops:6.2f} | {gbps:8.1f} | {win}")
      rows.append({
          "m": m, "stock_ms": t_st, "vec_ms": None if m > 4 else t_vc,
          "sgmm_ms": t_sg, "best_ms": t_best, "ratio_m1": t_best / best_m1,
          "tflops": tflops, "eff_gbps": gbps, "winner": win,
      })
    results[tag] = rows
    del w_g, w_u, wgu_cat, wgu_il, w_dn, xs
    mx.clear_cache()

  # ---------------------------------------------------------------------------
  # 2. INT4 (q4_g64) Sweep: 350M & 1.5B
  # ---------------------------------------------------------------------------
  for tag, nl, d, dff, iters in [
      ("350M_INT4", 24, 1024, 4096, 12),
      ("1.5B_INT4", 24, 2048, 5632, 8),
  ]:
    mx.random.seed(0)
    wg_f = [mx.random.normal((dff, d), dtype=mx.float16) * 0.02 for _ in range(nl)]
    wu_f = [mx.random.normal((dff, d), dtype=mx.float16) * 0.02 for _ in range(nl)]
    wd_f = [mx.random.normal((d, dff), dtype=mx.float16) * 0.02 for _ in range(nl)]
    wgu_q = [mx.quantize(mx.concatenate([g, u], axis=0), group_size=64, bits=4) for g, u in zip(wg_f, wu_f)]
    wg_q = [mx.quantize(g, group_size=64, bits=4) for g in wg_f]
    wu_q = [mx.quantize(u, group_size=64, bits=4) for u in wu_f]
    wd_q = [mx.quantize(w, group_size=64, bits=4) for w in wd_f]
    del wg_f, wu_f, wd_f
    xs = {m: mx.random.normal((m, d), dtype=mx.float16) for m in M_LIST}
    mx.eval(wgu_q, wg_q, wu_q, wd_q, xs)
    tot_b = sum(sum(t.nbytes for t in q) for q in wgu_q) + sum(sum(t.nbytes for t in q) for q in wd_q)

    def make_q4_stock():
      @mx.compile
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for (w1, s1, b1), (w2, s2, b2) in zip(wgu_q, wd_q):
          g, u = mx.split(mx.quantized_matmul(h, w1, s1, b1, transpose=True, group_size=64, bits=4), 2, axis=-1)
          h = h + mx.quantized_matmul(nn.silu(g) * u, w2, s2, b2, transpose=True, group_size=64, bits=4)
        return h
      return fn

    def make_q4_vec(m_val: int):
      rps = 4
      n_gu = (dff + 4 * rps - 1) // (4 * rps)
      n_dn = (d + 4 * rps - 1) // (4 * rps)
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for gq, uq, dq in zip(wg_q, wu_q, wd_q):
          act = _K_Q4_256_GU(
              inputs=[h, gq[0], gq[1], gq[2], uq[0], uq[1], uq[2]],
              template=[("K", m_val), ("D_IN", d), ("N_OUT", dff), ("ROWS_PER_SG", rps)],
              grid=(n_gu * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(m_val, dff)], output_dtypes=[mx.float16],
          )[0]
          h = h + _K_Q4_256_DN(
              inputs=[act, dq[0], dq[1], dq[2]],
              template=[("K", m_val), ("D_IN", dff), ("N_OUT", d), ("ROWS_PER_SG", rps)],
              grid=(n_dn * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(m_val, d)], output_dtypes=[mx.float16],
          )[0]
        return h
      return fn

    def make_q4_sgmm(m_val: int):
      tile = pick_sgmm_tile(m_val, is_q4=True)
      def fn(x_in: mx.array) -> mx.array:
        h = x_in
        for gq, uq, dq in zip(wg_q, wu_q, wd_q):
          h = h + q4_sgmm_ffn(h, gq, uq, dq, dff, tile)
        return h
      return fn

    stock_fn = make_q4_stock()
    entries = []
    for m in M_LIST:
      entries.append((f"stock|{m}", stock_fn, xs[m]))
      if m <= 4:
        entries.append((f"vec|{m}", make_q4_vec(m), xs[m]))
      entries.append((f"sgmm|{m}", make_q4_sgmm(m), xs[m]))

    med = bench_interleaved(entries, iters=iters, rounds=5)
    print(f"\n=== {tag} (L={nl}, d={d}, dff={dff} | Q4 FFN Weights = {tot_b/(1024*1024):.1f} MB) ===")
    print(f"{'M_eff':>5} | {'Stock ms':>9} | {'Q4-256 ms':>9} | {'Q4-SGMM':>9} | {'BEST ms':>8} | {'Best/M=1':>8} | {'ms/row':>7} | {'TF/s':>6} | {'Eff GB/s':>8} | {'Winner'}")
    print("-" * 104)
    best_m1 = min(med["stock|1"], med["vec|1"], med["sgmm|1"])
    rows = []
    for m in M_LIST:
      t_st = med[f"stock|{m}"]
      t_vc = med.get(f"vec|{m}", float("inf"))
      t_sg = med[f"sgmm|{m}"]
      cands = [("Stock", t_st), ("Q4-SGMM", t_sg)]
      if m <= 4:
        cands.append(("Q4-256", t_vc))
      win, t_best = min(cands, key=lambda kv: kv[1])
      flops = nl * 6.0 * m * d * dff
      tflops = (flops / 1e12) / (t_best / 1000.0)
      gbps = (tot_b / 1e9) / (t_best / 1000.0)
      vc_str = f"{t_vc:9.2f}" if m <= 4 else f"{'-':>9}"
      print(f"{m:5d} | {t_st:9.2f} | {vc_str} | {t_sg:9.2f} | {t_best:8.2f} | {t_best/best_m1:7.3f}x | {t_best/m:7.3f} | {tflops:6.2f} | {gbps:8.1f} | {win}")
      rows.append({
          "m": m, "stock_ms": t_st, "vec_ms": None if m > 4 else t_vc,
          "sgmm_ms": t_sg, "best_ms": t_best, "ratio_m1": t_best / best_m1,
          "tflops": tflops, "eff_gbps": gbps, "winner": win,
      })
    results[tag] = rows
    del wgu_q, wg_q, wu_q, wd_q, xs
    mx.clear_cache()

  out_json = Path(__file__).parent / "sweep_m_eff_m4_results.json"
  out_json.write_text(json.dumps(results, indent=2))
  print(f"\nSaved full JSON results to {out_json}")


if __name__ == "__main__":
  verify_all()
  run_sweep()
