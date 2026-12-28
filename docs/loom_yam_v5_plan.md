# Loom-YAM v5 Architecture & Hardware Co-Design Plan

> **Status:** Draft v2 (Upfront architecture & systems optimization before Modal compute grant application).
> **Core Thesis:** Pair **1-pass exact Chunkwise Recurrence** with **warp-aligned Per-128 `M` normalization**, **CUDA/TPU fused kernels**, and a **cheap staged chunk-shrinking → 2-pass micro-block annealing schedule** — achieving deep latent feedback at `~1.0×` pretraining FLOPs, high GPU L2 / TPU MXU utilization, and native speculative-decoding compatibility, while keeping key architectural axes (RoPE/`M` split, Mamba-3 role, WhiteMatter routing, OLT) as clean grant-gated ablations.

---

## 0. Design Motivation & Lessons Carried Forward from v2–v4

1. **Compiler & Memory Hygiene First (Verified on v4):**
   * v4's `nn.vmap + jax.lax.scan` YOCO Coda + Pure Post-Loop MQA `(12, 12, 12, 12, 12, 12)` + total `attn_sink` removal cut the StableHLO graph from **94,240 lines (9.0 MiB)** → **32,483 lines (3.1 MiB)** (`~2.9×` smaller, `O(1)` in chunk count `M`).
   * On CUDA (1× RTX PRO 6000 Blackwell), chunkwise Loom (`W = 256`) already ran **+4.8% faster** (`42.0K–44.3K tok/s`) than the unchunked control thanks to an `8×` smaller L2 working set for `M`.
2. **Remaining Bottlenecks & Open Questions for v5:**
   * **Cross-Slot Frobenius `M` Reduction:** `_m_frobenius_rms_norm` reduces over all `16 × 128 = 2048` elements (`axis=(-2, -1)`), blocking slot-tiled kernel fusion and risking loud-slot rank collapse across `K = 4` loops.
   * **Missing CUDA FlashAttention / Triton Path in JAX Repo:** `yam/loom_v4.py` falls back to `naive` $O(N^2)$ attention + forced double-remat on GPU.
   * **Fixed Large Chunk (`W = 256`) Limits Fine-Grained Feedback & Speculative Decoding:** Recent work (*Block Recurrent Full-Bandwidth Transformer*, Dec 2026) converges on block-level latent feedback for native speculative decoding, but pays 2–3× Jacobi passes over the full sequence. Loom-YAM can achieve the same endpoint far cheaper via **staged chunk shrinking + final-stage macro-chunk 2-pass annealing**.
   * **Unverified Architectural Degrees of Freedom (Keep Open for Grant Ablations):**
     * Whether hard-splitting `RoPE(x, 32) || NoPE(M, 96)` beats v4's full-width `w_q_ctrl / w_k_ctrl + g_q/g_k` soft scaling;
     * Whether Mamba-3 MIMO stays in the v5 backbone (and how it should interface with `M`), vs. a cleaner pure-Attention / local-mixer CUDA-friendly trunk.

---

## 1. P0 Core Hardware–Architecture Co-Design (Locked-In Direction)

### 1.1 Per-128 (Per-Slot) `M` RMSNorm (`axis=-1`)
Replaces whole-matrix Frobenius RMS (`axis=(-2, -1)` over `16 × 128 = 2048` elements) with independent per-slot RMSNorm over each `128`-dim row of `M [B, W, d_k, 128]`:

$$\tilde{M}_{b,t,k,:} = \frac{M_{b,t,k,:}}{\sqrt{\frac{1}{128}\sum_{j=0}^{127} M_{b,t,k,j}^2 + \varepsilon}}, \qquad \varepsilon = 10^{-5}$$

* **Initialization parity:** Apply the same `axis=-1` RMSNorm at `m_init_proj(tok_emb_c)` so all `16` slots start dense and unit-RMS at step 0 (preventing empty-slot noise amplification).
* **Algorithmic rationale:** Prevents 1–2 dominant high-norm slots (e.g., `ExternalEngram` or early loop writes) from crushing the other 14 slots under a shared denominator, preserving effective rank across `K = 4` loops and giving each slot clean, localized soft-overwrite dynamics.
* **Hardware rationale:** `128` elements map to **1 CUDA warp** (32 threads × 4 elems, single warp-shuffle reduction, zero SMEM) and **1 TPU 128-lane vector register**, unlocking slot-tiled fused `MRead`/`MWrite` Triton & Pallas kernels with zero cross-slot synchronization barrier.

### 1.2 First-Class CUDA / GPU Backend (Parity with TPU SplashAttention)
Removes the v4 `naive` fallback on GPU so the exact same v5 model runs at high MFU on Modal H100/B200 and RTX PRO 6000 Blackwell:

1. **YOCO Coda Global Cross-Attention:** Native `jax.nn.dot_product_attention(..., implementation="cudnn")` (JAX) / FlashAttention-2/3 or `FlexAttention` (PyTorch CUDA) — drop-in compatible because `attn_sink` is completely removed.
2. **Trunk Joint-Softmax Attention (Pure MQA: Local `n_kv_heads=1` + Global `n_global_kv_heads=1`):**
   * **Replace v4's Local GQA-2 + Global MQA-1 mix with Pure MQA (`1 + 1`)** across both Trunk local SWA and global cross-chunk KV (matching YOCO Coda's MQA-1 and 1-head `ve_tables`):
     * **Smooth block-shrinking & annealing:** Removes the KV head-count cliff (`2 → 1` heads) at the chunk boundary `W`, so shrinking `W` from `W_base → W_min → 1–5` tokens only shifts the shallow-local vs. post-loop-deep KV handoff without changing KV head geometry or leaving a 2nd local KV head stranded at micro-block sizes.
     * **2× lower Trunk KV HBM traffic & simpler kernel:** Eliminates v4's `jnp.repeat(k_glob_buf, 2, axis=1)` / `jnp.repeat(v_glob_buf, 2, axis=1)` global KV duplication inside Joint-Softmax, cutting concatenated `k_all / v_all` memory traffic by **2×** on both TPU SplashAttention and CUDA Triton/`FlexAttention`.
   * Custom `FlexAttention` / Triton block-mask kernel supporting:
     * Arbitrary macro-chunk sizes (`W ∈ {256, 128, 64, 32, ...}`) — the exact operating `W` is chosen empirically after benchmarking **both training and inference (prefill + speculative decode) fused kernels**;
     * Nested random micro-block masks (`1–5` tokens) inside each macro-chunk in Stage 3.
3. **Fused `MRead` / `MWrite` + Per-128 RMSNorm + BF16 `M` Carry:** Keep the chunked `[B, W, 16, 128]` matrix stream resident in L2 cache, avoiding intermediate `m_read_in` HBM round-trips.

### 1.3 Staged Chunk-Shrinking Curriculum → Final Micro-Block 2-Pass Annealing
Bridges 1-pass chunkwise pretraining efficiency with *Block Recurrent Full-Bandwidth Transformer* (`doi:10.83249/n61d-w517`) speculative-decoding compatibility. Paired with **Pure MQA (`1 + 1`)** so shrinking `W` avoids a GQA-2 → MQA-1 head-count discontinuity. The base macro-chunk size `W_base` is **not hardcoded to `256`** — it may start at `256`, `128`, or even smaller (`64`/`32`) depending on Phase-1 **dual-kernel (training + inference) throughput & L2 profiling**:

| Stage | Token Share | Macro-Chunk `W` | Intra-Chunk Passes | Feedback Mask | FLOPs Multiplier | Goal |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **Stage 1: Bulk Pretrain** | `0% → 80%` | `W_base` (`256`, `128`, or smaller — kernel-selected) | `1` (exact) | Fixed chunk `W_base` | **`1.00×`** | Peak Tensor Core / MXU + L2 throughput at densest free feedback |
| **Stage 2: Chunk Shrink** | `80% → 92%` | `W_base/2 → W_min` (e.g., `128 → 64 → 32`) | `1` (exact) | Fixed smaller chunk | **`1.00×`** | Higher deep-to-shallow feedback frequency at 0 Jacobi tax |
| **Stage 3: Micro-Block Anneal / SFT** | `92% → 100%` | `W_min` (e.g., `64` or `32`) | `2` (per macro-chunk) | Random micro-blocks `p ~ U(0, 0.5)`, max `5` tok + `±0.02` jitter + prefix mixin | **`~2.0×`** (last 8% only) | Native 1-pass exact speculative verification (`γ = 4` drafts) |

* **Total Training Compute Overhead:** `0.92 × 1.0 + 0.08 × 2.0 = 1.08×` FLOPs (**+8% total compute** vs. +30–50% for full-sequence multi-pass FBT/Block FBT), while retaining exact 1-pass cross-macro-chunk recurrence and unlocking `1.6–2.9×` speculative decode speedup with Soft-MTP / EAGLE-3 drafters.
* **Hardware Selection Rule:** Pick the smallest `W_base` that stays near peak training + prefill/decode kernel efficiency (e.g., on TPU SplashAttention `W >= 128` aligns to `128×128` MXU tiles; on CUDA H100/B200 with `FlexAttention`/Triton, `W = 128` or `64` may already saturate Tensor Cores with a `2×–4×` smaller L2 working set).

### 1.4 Per-Branch Smooth SwiGLU Softcap (Inherited from v3/v4, `SiTU-GLU` Generalization)
Explicitly carries forward v3/v4's **per-branch pre-multiply softcap** (`ffn_act_cap = 8.0`) on every SwiGLU FFN layer (and supports asymmetric `(β_gate, β_up)` bounds as in Kimi K3's **SiTU-GLU**):

$$h(g, u) = \operatorname{SiLU}\!\Big(\beta_1 \tanh\!\big(\tfrac{g}{\beta_1}\big)\Big) \cdot \Big(\beta_2 \tanh\!\big(\tfrac{u}{\beta_2}\big)\Big), \qquad \text{default } \beta_1 = \beta_2 = 8.0 \ (\text{bound } 64)$$

* **Why pre-multiply per-branch:** Bounding both `g` and `u` *before* multiplication prevents outlier spikes and FP16/BF16/FP8/MXFP8/W4A8 intermediate overflow while remaining locally identical to standard SwiGLU near `0`.
* **Optional Asymmetric Tuning:** Can tighten to asymmetric **SiTU-GLU** ratios (e.g., `β₁ = 4, β₂ = 7` or Kimi K3's `4 / 25`, using $\sigma(g)$ directly) as a zero-overhead drop-in hyperparameter if low-bit activation quantization (`MXFP8` / `W4A8`) benefits from a tighter gate ceiling.

### 1.5 Zero-Centered RMSNorm & SSMax (Scalable-Softmax) for Global Attention
Two near-zero-cost stability and length-extrapolation upgrades carried into every v5 run:

* **Zero-Centered RMSNorm (`1 + w`, `w_init = 0`):** Parameterizes all learned RMSNorm gains (Per-128 `M` norms, QK-Norm, FFN `in_norm`, and post-branch scales) as $(1 + w) \odot \operatorname{RMSNorm}(x)$ with $w$ initialized to $0$. This lets standard AdamW weight decay pull gains gently toward identity `1.0` instead of shrinking toward `0.0`, preventing norm-gain drift and outlier blow-up across `K = 4` loops and improving FP8/INT8 quantization.
* **SSMax (Scalable-Softmax, `arXiv:2501.19399`) on Global Attention:** Scales attention logits by $s_h \log(n_t)$ (with a learnable per-head scalar $s_h$ and causal attended length $n_t = t + 1$) to eliminate attention fading on long contexts (`4K → 32K+`), directly complementing v5's global NoPE / YaRN extrapolation in the YOCO Coda and global cross-chunk KV streams.
  * **Zero-Kernel-Change Implementation:** Pre-multiply queries by $s_h \log(t + 1)$ (clamped at $t \ge 1$) before SDPA — 100% drop-in compatible with TPU SplashAttention, cuDNN SDPA, FlashAttention-2/3, and `FlexAttention` with no custom softmax kernel needed.

---

## 2. Grant-Gated Architecture Ablations (Deliberately Unlocked Until Credits Arrive)

None of the items below are locked into v5 upfront — each has a clear hypothesis, a zero-cost pre-check on existing v4 checkpoints where possible, and a short A/B ablation planned once Modal compute arrives:

### 2.1 Control vs. Content `RoPE` Hard Split (`RoPE(x, 32) || NoPE(M, 96)`) vs. v4 Soft Overlap
* **Question:** Does Da Xiao's hard separation (cutting `w_q_ctrl` / `w_k_ctrl` by **75%**, from `128` dims down to `r_dim = 32` RoPE-only, with `MRead` exclusively supplying the unrotated `96`-dim NoPE slice, separately RMS-normalized before concatenation back to `128`) beat v4's full-width `g_q * q_m + w_q_ctrl(x_n)` at matched FLOPs/params?
* **Pre-Grant Zero-Cost Probe:** Inspect `2 * sigmoid(q_m_scale_logit)` and `k_m_scale_logit` on the trained `Loom-YAM-v4` HF checkpoint (`0:32` RoPE slice vs. `32:128` NoPE slice) to see whether the model already suppresses `M` on `0:32`.
* **Tradeoff to Test:** Frees **~4.2M physical / ~7.8M loop-effective dense params** and eliminates RoPE gradient conflict on `M[..., 0:32]` (likely helping YaRN long-context extrapolation), at the cost of removing the direct `x → Q_nope / K_nope` shortcut.

### 2.2 Mamba-3 Role & Interface (Open — Re-Evaluate Carefully)
* **Questions to Resolve:**
  1. **Keep vs. Simplify:** Does Mamba-3 MIMO pay for its extra custom-kernel / scan / recurrent-state complexity on CUDA H100/B200, or does a cleaner pure-Attention / simpler local-mixer trunk (e.g., SWA + `SWGDN`-style `W=4` pseudo-query local attention) beat it on iso-wall-clock Pareto?
  2. **Interface with `M`:** If Mamba-3 stays, keep `dt / decay A / complex phase theta` driven by Control Stream `x` by default (matching v4's stable baseline), while treating whether Mamba-3 reads data payload — or even control signals — from Per-128-normalized `M` as an empirical ablation rather than a hard constraint.

### 2.3 Zero-Iteration Signed Cross-Layer KV Source Mixer (WhiteMatter-Style)
* **Question:** Does mixing the **4 loop-pass exit states** (`h_pass0..3`, 4 vectors/token) via a tiny signed dynamic router (separate K-NoPE and V routers) into the 6 global MQA KV channels (`g0..g5`) outperform v4's Pure Post-Loop `(12, 12, 12, 12, 12, 12)` at zero extra passes and zero extra KV cache bytes?
* **Retained Baseline:** Keep v4's per-layer gated Value Embeddings (`ve_tables`, `6 × [V, 128]`) as the lexical anchor for verbatim retrieval.

### 2.4 Looped-Depth Anti-Echo Guardrails (OLT + OmegaLoop) — Dual-Scalar Parameterization
* **Pre-Grant Zero-Cost Probe:** Measure consecutive-pass update cosine similarity `cos(d_t, d_{t-1})` across Pass `0→1→2→3` on the trained `Loom-YAM-v4` checkpoint for `Mamba-3`, `Attn`, and `FFN` (testing whether Loom's multi-slot `M` + untied `exec_ctrls` already suppress OLT's `0.86` echo pathology).
* **Low-Budget Default (Subsumes None / One-Sided / Two-Sided OLT in One Run):** Instead of burning separate ablation runs, parameterize parallel-component removal with **two bounded learnable scalars** $\alpha_+, \alpha_- = \sigma(\text{logit}_+), \sigma(\text{logit}_-) \in (0, 1)$ per shared branch/pass inside `_depth_scaled_x_update`:
  $$c = \langle d, \hat{x} \rangle, \qquad d_{\text{eff}} = d - \Big(\alpha_+ \operatorname{ReLU}(c) - \alpha_- \operatorname{ReLU}(-c)\Big)\,\hat{x}$$
  * $(\alpha_+, \alpha_-) = (0, 0)$ → **Standard residual (no OLT)**;
  * $(\alpha_+, \alpha_-) = (1, 0)$ → **One-sided OLT** (blocks `+x` self-reinforcement while preserving `-x` erasure);
  * $(\alpha_+, \alpha_-) = (1, 1)$ → **Full two-sided OLT** (exact orthogonal projection $d - c\hat{x}$ as in `arXiv:2612.24410`).
  * Symmetric init `logit_+ = logit_- = 0.0` ($\alpha_+ = \alpha_- = 0.5$, peak sigmoid slope, zero prior bias), `<100` scalar params total, `<0.08%` FLOPs, while keeping cross-loop residual paths ungated per OmegaLoop Table 5. Inspecting the trained $(\alpha_+, \alpha_-)$ values doubles as a free mechanistic diagnostic.
* **Larger-Grant Ablation:** Only run a dedicated fixed-corner A/B (`(0,0)` vs. `(1,0)` vs. `(1,1)` vs. learnable) if the Modal Builders grant provides extra headroom.

---

## 3. P2 Optional Representation Upgrade (Fixed 16K Output Vocab)

Following *Tokenizer Myths and Where To Find Them* (`arXiv:2611.04215`), keep the **16,384 output vocab fixed** so every BPB / NLL comparison remains strictly apples-to-apples without tokenizer-rendering bias:

* **Foldable Token-Spelling Side Encoder (Downward Character/Byte Signal):**
  * Complements existing "upward" coarse input features (`OverTokenizer` + `ExternalEngram@L02` + `ve_tables`).
  * Map each of the 16,384 token IDs offline to a `[16384, 16]` `uint8` UTF-8 byte table; during training, pass unique/active token bytes through a tiny shared 1D-CNN / 2-layer MLP to produce `E_spell` added to `tok_emb`.
  * **Zero inference cost:** After training, fold `E_spell` directly into the static `tok_emb` matrix (`E_final = E_tok + E_spell`).
* **Lightweight BPE-Dropout (`p = 0.03–0.05`):** Pure CPU-side stochastic merge dropout on the 16K target stream while keeping coarse `OverTokenizer` / `Engram` hashes aligned to canonical pretokens (zero graph change).

---

## 4. Explicitly Rejected / Deferred Features (Anti-Bloat Guardrails)

To keep compiler complexity low and Modal compute focused:
* **No `attn_sink`:** Permanently removed (empirically proven dead `<1%` mass on v3/v4).
* **No U-Net cross-trunk skips or extra `33.5M` `M`-table lookups:** Redundant with `M` + `ExternalEngram@L02` and hurts L2 residency.
* **No whole-sequence 4-pass Cyclic Gauss–Seidel or 3-pass-from-step-0 Jacobi training:** Strictly inferior compute efficiency compared to 1-pass chunkwise + Stage-3 micro-block annealing.
* **No extreme vocab changes (byte-level or 256K+ SuperBPE):** Avoids confounding BPB comparisons and preserves `16K` softmax/VE efficiency.

* **Deferred / Watchlist — Edge MIMO-FFN Inference (`Polyphase` + `OmegaLoop SRP`):** On memory-bandwidth-bound low-batch/edge decode, loading `W_ffn` once and multiplying `[K, d]` instead of `[1, d]` converts free compute under the hardware ridge point into quality. Both Polyphase's elliptical phase shift (`±a, ±b` + `log-mean-prob` MO) and OmegaLoop SRP's shifted-loop batching are ways to synthesize non-collapsing Multi-Input (`MI`) streams for FFN; because Loom-YAM's YOCO Coda is KV-cache-free, a gated `K=2` Polyphase Coda is a clean future post-v5 / edge extension once Phase 1–3 core milestones are proven.

---

## 5. Modal Execution & Compute Budget Plan (Pre-Application Blueprint)

Designed for a clean, single-shot **Modal for Builders** (`$1,000–$5,000` credits) or staged **GPU MODE Microgrant** (`$250–$500` credits) execution with zero mentor iteration required:

### Infrastructure & Stability Rules (Modal Serverless GPUs)
* **Storage:** Keep Qwen4 Donor tables (`donor_embed_fp16` + 4-bit `Engram`) and compact `uint16` pretokenized shards (`~3.14 GiB` per `1.57B` tokens) on **Modal Volume + local NVMe `/tmp` preload into Host RAM** (`PRELOAD_DONOR_TO_RAM = True`) — zero network FUSE stalls.
* **Checkpointing:** Auto-save every `500` steps to Modal Volume + async mirror to Hugging Face Hub (`KEEP_LAST_N_CKPTS = 2`, ~1.3 GiB each).
* **Profiling:** Run `ncu` (Nsight Compute) on dedicated 1× H100 / B200 container to capture exact **L2 hit rate, DRAM bytes/token, SM/Tensor Core MFU, and roofline placement**.

### Staged Experimental Milestones & Estimated Budget

| Phase | Workload & Hardware | Est. GPU-Hours | Est. Modal Cost | Concrete Deliverable |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1: Kernel & L2 Profile** | Nsight Compute L2/DRAM audit + **train & inference dual-kernel sweep over `W ∈ {256, 128, 64, 32}`** with fused Triton/FlexAttention `MRead`/`MWrite` (Per-128 RMS + BF16 `M`) vs. unchunked Loom & ButterflyRes (1× H100/B200) | ~10 h | ~$40–$60 | Roofline + L2 residency proof + selected `W_base` + open-source Triton kernel |
| **Phase 2: Grant-Gated Ablations & Iso-Wall-Clock Pareto (`~100M–200M`)** | Short A/B ablations (RoPE/`M` split, Mamba-3 vs. pure-Attn, WhiteMatter; OLT via dual-scalar `α₊, α₋` or fixed-corner A/B if budget allows) + 3-way matched wall-clock runs: **Vanilla Transformer** vs. **Block FBT** vs. **Loom-YAM v5** | ~40–60 h | ~$180–$300 | Ablation verdicts + Loss/BPB vs. Wall-Clock & Throughput Pareto curves + GSM8K/Passkey/YaRN probes |
| **Phase 3: Staged Chunk-Shrink + Micro-Block Anneal** | Take Phase-2 v5 `W_base` checkpoint → Stage 2 (`W_base → W_min`, 1-pass) → Stage 3 (`W_min`, 2-pass random micro-blocks) + Soft-MTP `γ=4` drafter eval | ~15–25 h | ~$70–$130 | Empirical KL-vs-speedup curve proving 1-pass pretrain → speculative decode transfer |
| **Phase 4 (If Modal Builders `$1K–$5K`):** | Scale-up **Loom-YAM v5 (`350M–500M` or `100M` overtrained to `10B–20B` tok)** on 4×–8× H100/B200 + public weights & full technical report | ~200–400 h | ~$900–$2,000 | Public HF weights, interactive profiling report, NextTransformer submission |

* **Minimum Viable Budget (GPU MODE Microgrant, `$250–$500`):** Covers **Phases 1 + 2 (100M) + 3** cleanly in 2–3 weeks.
* **Full Scale-Up Budget (Modal for Builders, `$1,500–$2,500`):** Covers **Phases 1–4** with full public benchmark suite and open weights.

---

## 6. Key References
* **LoomFormer:** Da Xiao et al., *"Rewirable Circuits in Transformers with Loom Attention"*, [arXiv:2611.30634](https://arxiv.org/abs/2611.30634)
* **Block Recurrent Full-Bandwidth Transformer (Block FBT):** Max Yu, Zheyang Xiong, Xi Wang, [alphaXiv:2612.block-recurrent-full-bandwidth-transformer](https://www.alphaxiv.org/abs/2612.block-recurrent-full-bandwidth-transformer) (`doi:10.83249/n61d-w517`)
* **Attention Latent Feedback (ALF):** Xuyuan Xiong, Siyu Chen, et al., *"Attention Latent Feedback"*, [arXiv:2611.31154](https://arxiv.org/abs/2611.31154) *(per-token deeper-to-shallow depth-softmax feedback + top-layer input injection; more distinct from chunkwise/block-recurrent feedback than Block FBT)*
* **WhiteMatter:** Wenbo Zhang, Xiang Ren, *"All-to-All Cross-Layer Connections via KV Source Mixing"*, [arXiv:2608.18486](https://arxiv.org/abs/2608.18486)
* **Orthogonal Looped Transformer (OLT):** Zijie Yu, Teng Long, Yue Song, [arXiv:2612.24410](https://arxiv.org/abs/2612.24410)
* **OmegaLoop:** Jingbo Zhou et al. (Baidu), *"Towards Scalable Deep Looping in Language Models"*, [arXiv:2612.35519](https://arxiv.org/abs/2612.35519)
* **Polyphase Looped Language Models:** Zekun Wang et al., *"Polyphase Looped Language Models"*, [arXiv:2612.39608](https://arxiv.org/abs/2612.39608)
* **SWGDN:** Yuchen Song, Bufan Xue, Yangbin Chen, *"Improving Gated Delta Networks with Sliding-Window Attention"*, [arXiv:2611.33257](https://arxiv.org/abs/2611.33257)
* **Deep Delta Learning (DDL):** Yifan Zhang, Yifeng Liu, Mengdi Wang, Quanquan Gu, *"Deep Delta Learning"*, [arXiv:2601.00417](https://arxiv.org/abs/2601.00417) *(depth-wise delta-rule residual updates on expanded matrix state `X_l ∈ R^{d × d_v}` via Compress–Process–Rewrite)*
* **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2):** Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi, *"Gated and Higher-Rank Delta Learning"*, [arXiv:2612.38228](https://arxiv.org/abs/2612.38228) *(weighted-ridge carry gate `γ_l = 1 - η_l λ_l` + rank-`≤r` Gram-corrected depth updates over recent key–value windows)*
* **Scalable-Softmax (SSMax):** Ken M. Nakanishi, *"Scalable-Softmax Is Superior for Attention"*, [arXiv:2501.19399](https://arxiv.org/abs/2501.19399)
* **Tokenizer Myths:** Rylan Schaeffer, Sanmi Koyejo, *"Tokenizer Myths and Where To Find Them"*, [arXiv:2611.04215](https://arxiv.org/abs/2611.04215)
