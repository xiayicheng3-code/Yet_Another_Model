# Loom-YAM v2 Architecture Brainstorm (Post-Finals Notes)

> **Status:** Design notes only — **YAM v1** (Block AttnRes + Hybrid Mamba-3 MIMO + Unified TPA-KV + TN-gram) remains frozen for the 3–4 week Kaggle TPU v5e-8 training run.
> **Reference:** *Rewirable Circuits in Transformers with Loom Attention* ([arXiv:2611.30634](https://arxiv.org/abs/2611.30634), `Caiyun-AI/LoomFormer`).

---

## 1. Why LoomFormer + YAM Is a Strong Structural Match

1. **Chunk-128 trunk solves Loom’s activation HBM bottleneck for free:**
   - In a full-sequence Transformer (`T = 4K–8K`), carrying a per-token matrix stream $M \in \mathbb{R}^{B \times T \times d_k \times d_h}$ across all layers blows up HBM during backward.
   - Inside YAM’s `RecurrentTrunkStep`, every layer only processes **`W = 128` tokens at a time**, and `_trunk_scan_bwd_impl` recomputes one chunk at a time.
   - At `B/dev = 16, W = 128, d_k = 32, d_h = 128`, `M` is only **`16 MiB` total/chip** (`32 MiB` at `d_k = 64`), replacing Block AttnRes’s `blocks_buf [8, B, W, d]` (`32 MiB`).
   - `M` is strictly per-token (**zero KV-cache growth** with sequence length). Across chunk boundaries, only `MShift` carries a 1-token state `[B, d_k, 128]` (`128 KiB/seq`).

2. **`M` plugs directly into `TPAGlobalKVWriter` (Long-Context Synergy):**
   - `M_t` has shape `[d_k, 128]` — the **exact same `128`-dim head space** as YAM’s global TPA factors `B_K [R_K, 128]` and `B_V [R_V, 128]`.
   - `TPAGlobalKVWriter` can read `B_K, B_V` straight from `M_t` via `MRead(x_t, M_t)` while `x_t` generates `A_K, A_V`, preserving **8.00× KV compression** while letting un-merged individual head outputs enter the global long-context KV cache.

3. **Unifying Mamba-3 MIMO (`P = 128`) with Attention & `M`:**
   - Changing Mamba-3 from `(H = 32, P = 64)` to **`(H = 16, P = 128)`** keeps the **exact same O(1) SSM state size** (`16 × 64 × 128 == 32 × 64 × 64 = 4.17 MiB/seq`), eliminates `P=64` TPU padding, and lets all `16` Mamba-3 heads write `128`-dim outputs directly into `M` via `MWrite`.

---

## 2. Target TPU-Friendly Dimensions (~380–400M Non-Embedding Backbone)

TPU v5e HBM stores tensors in **`T(8, 128)` tiles** over the two minor-most axes (`axis = -1` padded to `128`, `axis = -2` padded to `8`), and the MXU is **`128 × 128`**.

| Component | Vanilla LoomFormer | Proposed **Loom-YAM v2** | TPU v5e Rationale |
|---|---|---|---|
| Control stream `x` (`d_model`) | `D` | `1024` (`8 × 128`) | Exact MXU tiles |
| Layers / Blocks | Dense MHA | `24L` (`8 × 3`: `8` Mamba-3 + `16` Attn) | Same O(1)-depth block scan |
| Head / `M` width (`d_h`) | `64` or `128` | **`128`** (Attn, Mamba-3 `P`, `M`, TPA) | **0% lane padding** everywhere |
| Matrix slots (`d_k`) | `2n` | **`32`** (fast) or **`64`** (high capacity) | `[B, W, 32/64, 128]` = exact `T(8, 128)` tiles |
| GQA heads (`H_q / H_kv`) | MHA (`n / n`) | **`16 / 4`** (4:1 GQA) | Fewer K/V read ports (`16Q + 4K + 4V` vs `48`) |
| Horizontal Attention & `o_bypass` | Strictly causal (`s < t`) + `o_i^m` | Keep strictly causal + `o_i^m` (`o_i = Attn_{s<t} + o_i^m`) | Decouples past-token `v_i` from same-token `M_t → x_t` bridge; avoids `q_t · k_t` RoPE self-bias |
| `MShift` | Every layer (`24×`) | Block starts (`8×`) | 3× less `M` HBM traffic |
| Coda block (`T = 2048`) | Full-seq | Macro-chunked `W = 128` under `jax.checkpoint` | Prevents `T=2048` `M` OOM (same fix as Coda Mamba-3) |

---

## 3. Control-Flow Low-Rank Bottleneck (`D_r`) — Cleaning Up Messy Shapes

**Problem in vanilla LoomFormer:**
- Vanilla LoomFormer sets $D_r = n \cdot d_k / 2 = n^2$ (e.g., messy non-128 widths like `144`, `400`, `576` when `n` isn’t a power of 2) and runs **separate tiny down/up projections** for each port group (`q_read`, `k_read`, `v_read`, `o_bypass`, `k_write_mha`, `k_write_ffn`), causing poor MXU utilization and lots of small kernel launches.

**TPU-clean fix (One Shared Bottleneck + One Fused Port GEMM per Layer):**
1. Project `x` **once** per attention layer into a single `128`-aligned control latent:
   $$z_{\text{ctrl}} = \text{RMSNorm}(x W_{\text{ctrl\_down}}), \quad W_{\text{ctrl\_down}} \in \mathbb{R}^{1024 \times D_r}, \quad D_r \in \{256, 512\}$$
2. Expand $z_{\text{ctrl}}$ in **one fused GEMM** to all port vectors for the layer:
   - Total ports per Attn layer: `16 (Q) + 4 (K_loc) + 4 (V_loc) + 16 (o_bypass) + 16 (MWrite) = 56` ports.
   - At `d_k = 32`: `56 × 32 = 1792` (`14 × 128`, **0% padding**).
   - At `d_k = 64`: `56 × 64 = 3584` (`28 × 128`, **0% padding**).
   - Scalar gates: `56` scalars → pad/slice to `64` or fuse into a `[D_r, 64]` head (negligible).
3. **Parameter cost** at `D_r = 256, d_k = 32`:
   - `1024 × 256 + 256 × 1792 = 0.72M` / layer × `16` Attn layers = **`11.5M` total** (`~2.9%` of 400M backbone) in **2 clean MXU GEMMs** instead of 10–12 tiny projections.
4. **Batched `MRead` / `MWrite`:**
   - One batched read `jnp.einsum("bwpk,bwkd->bwpd", q_ports, M)` (`40` ports) and one batched write `jnp.einsum("bwhk,bwhd->bwkd", k_write, o_heads)` (`16` heads).
   - If even pure-XLA `M` traffic is >12%, Caiyun-AI’s open-sourced `jax/loomformer/loom_pallas.py` TPU Pallas kernels can be adapted directly.

---

## 4. `FFN → M` Bridge & Parameter-Saving Options

Mamba-3’s SSM state primarily injects *previous-token* (`0..t-1`) context, so a strong *current-token* nonlinear `FFN → M` path still matters.

- **Vanilla LoomFormer reference:** Uses a `2 : 1` FFN split (`FFN_x : FFN_M`), spending **~22% of the non-embedding backbone** (`~90M` at 400M scale) on `FFN_M`.
- **Single Fused SwiGLU (`W_down` split):** Run one `128`-aligned SwiGLU (`d_ff = 2560–3584`) and project `W_down` to `d_model + n_write * 128` (`1024 + 8×128 = 2048`, `16 × 128` tiles) — eliminates the narrow second FFN and double `x` read, at the same ~22% ratio (and LoomMHA already frees **~50M** params by dropping full dense `W_q, W_k, W_v`!).
- **Structured / Kronecker `W_down_M` (exploiting `M`’s `[n_write, 128]` subspace structure):**
  - Reshape `h [B*W, d_ff]` (`d_ff = 2560 = 20 × 128`) → `[B*W, G=20, 128]`.
  - A rank-`r` Kronecker sum $\sum_r A_r \otimes B_r$ (`B_r [128, 128]` MXU matmul + tiny `A_r [8, 20]` VPU group mix — **0% padding** because minor-most dim stays `128`!) costs only **`~3.1M` total** across 24L at `r = 8`, vs. `~88M` dense.
  - Alternatively, **grouped block-diagonal `W_down_M`** (`8` independent `[320, 128]` blocks = `~7.8M` total) gives each `M` slot dedicated SwiGLU neurons via one batched `dot_general`.
  - **Capped activations** (e.g. soft-capped SwiGLU like Inkling 2) remove activation outliers without needing an input Hadamard; **VPU butterfly adds (`a+b, a-b`) + group-axis shuffle** (outside the `128` lane axis) can cheaply replace post-mix Hadamards.
- **Over-Tokenized / Smaller Unembedding (`lm_head`):**
  - YAM already has the large input side (`399M` sparse `TN-gram`). Pairing it with a smaller output vocab (`V_out = 16,384–32,768`) or a factorized unembedding (`1024 → 512 → 50,304`) saves **`25M–35M` params** and cuts `chunked_linear_cross_entropy` FLOPs/HBM by **35–65%**.

---

## 5. Recommended Next Step (Post-Finals)

Rather than an apples-to-oranges full ablation with `TN-gram` changing simultaneously, start with a **2-hour Kaggle TPU v5e-8 kernel + throughput smoke bench** (like Smoke Run #2):
1. Benchmark pure-XLA fused `MRead`/`MWrite` + shared `D_r=256` control bottleneck at `d_k = 32` vs. `d_k = 64` inside `RecurrentTrunkStep` (`W = 128`) to measure exact compile time, XLA peak HBM, and `tok/s` tax vs. YAM v1.
2. Run a short matched-compute `small_150m` (no `TN-gram`) needle-in-a-haystack / long-context loss check comparing Block AttnRes vs. Loom-YAM (`M → TPAGlobalKVWriter`).
