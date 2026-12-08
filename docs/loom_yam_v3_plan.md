# Loom-YAM v3 Architecture & TPU v6e Planning Notes

Target platform for the next iteration: **GCP TPU v6e (Trillium)** (`256 × 256` MXU, 918 TFLOPS BF16, 1,640 GB/s HBM, 32 GiB HBM per chip, ~560 FLOP/byte ridge point — 2.3× higher than v5e's ~240 FLOP/byte).

---

## 1. Pre-Add Bounded Per-Channel `MRead` Scaler for Partial RoPE

### Problem in v2
In [`LoomAttentionLayer.forward_chunk`](../yam/loom_v2.py), `q_m` and `k_m` (full `head_dim`-wide reads from the matrix residual stream `M`) are added directly to the control-stream residuals before QK-norm and Partial RoPE:

```python
q = q_m + self.w_q_ctrl(x_n).reshape(bsz, w, hq, dh)
k_loc = k_m + self.w_k_ctrl(x_n).reshape(bsz, w, hkv, dh)
q = apply_partial_rope(self.q_norm(q), positions, cfg.rope_fraction, cfg.rope_theta)
k_loc = apply_partial_rope(self.k_loc_norm(k_loc), positions, cfg.rope_fraction, cfg.rope_theta)
```

Because `q_norm` and `k_loc_norm` sit **after** the addition, `q_norm.scale[0:d_rope]` scales `q_m` and `w_q_ctrl(x_n)` together — the model cannot suppress `M`'s contribution on the RoPE channels (`0:d_rope`) without also suppressing `w_q_ctrl` / `w_k_ctrl`. As a result, `M`'s first `d_rope` coordinates are pulled simultaneously by rotated `Q`/`K` gradients and unrotated `V` / `o_bypass` / `FFN` / `Mamba-3` semantic gradients.

### Empirical Evidence from `step_006000` Probe (`96.3M` Loom-YAM v2)
Inspecting the raw 8-column pre-norm RMS breakdown (`rope_vs_nope_rms`) across all 12 attention layers revealed two critical facts:
1. **`MRead` is nearly uniform across RoPE vs. NoPE (`0.975×` for `Q`, `0.978×` for `K`), while `Ctrl` boosts RoPE (`1.41×` for `Q`, `1.75×` for `K`, up to `2.08×` at `L17`):** `W_q_ctrl` and `W_k_ctrl` actively allocate extra capacity to the rotated `0:32` coordinates relative to `32:128`.
2. **The dominant failure mode is unnormalized `||M||` growth across depth:** Because `x_n = RMSNorm(x)` is normalized while `M` is not, `Q_ctrl` (`3.5–4.4`) and `K_ctrl` (`4.4–7.2`) stay flat from `L01 → L17`, whereas `Q_MRead` grows **5.3×** (`4.64 → 24.56`) and `K_MRead` grows **10.5×** (`2.74 → 28.69`). By `L13–L17`, unnormalized `MRead` swamps `Ctrl` by ~16× in variance even on the RoPE slice.

Therefore, **stabilizing `||M||` via Depth-Scaled Sandwich Norm (Section 2 below) is the primary fix**, with the pre-add `2 * sigmoid(logit)` scaler as a lightweight companion if we still want per-channel RoPE/NoPE decoupling without forcing `W_q_ctrl`/`W_k_ctrl` to shout over `M`.

### Planned v3 Design
Insert a learnable, bounded, per-channel pre-add scaler on `q_m` and `k_m` **before** the `+`:

```python
# Shape: (H_q, head_dim) and (H_kv, head_dim), initialized to zeros -> exact 1.0 at step 0
g_q = 2.0 * jax.nn.sigmoid(self.param("q_m_scale_logit", nn.initializers.zeros, (hq, dh), jnp.float32))
g_k = 2.0 * jax.nn.sigmoid(self.param("k_m_scale_logit", nn.initializers.zeros, (hkv, dh), jnp.float32))

q = g_q.astype(dtype) * q_m + self.w_q_ctrl(x_n).reshape(bsz, w, hq, dh)
k_loc = g_k.astype(dtype) * k_m + self.w_k_ctrl(x_n).reshape(bsz, w, hkv, dh)
```

Why **`2.0 * sigmoid(logit)` initialized at `logit = 0.0`**:
- **Step-0 identity (`g = 1.0`):** Preserves the ability for RoPE channels to carry position-modulated semantic features from `M` (e.g., induction heads and distance-sensitive semantic matching).
- **Zero cold-start gradient damping:** Unlike `sigmoid(logit)` initialized near `1.0` (e.g. `logit = 3.0 → σ' ≈ 0.045`), `2 * sigmoid(0)` sits at its **peak slope (`0.5`)** right at step 0, so channels where `M` and RoPE conflict can smoothly dial `g[h, 0:d_rope] → 0` and let `w_q_ctrl` / `w_k_ctrl` compose the RoPE dimensions purely from `x`.
- **Bounded & sign-clean:** Strictly positive in `(0, 2)` (no sign flips, no explosion; `RMSNorm` immediately after the `+` normalizes overall scale).
- **Zero tiny kernels / zero HBM overhead:** Pure elementwise op that XLA fuses directly into the `+` and `q_norm`/`k_loc_norm` VMEM epilogue, keeping a single full-width `Q@K^T` matmul.

### Global TPA-KV Counterpart (`LoomTPAGlobalKVWriter`)
In v2, `b_k` is read solely from `M` (no control-stream residual before `bk_norm_scale` + `apply_partial_rope`). Two clean ablations for v3:
1. **Local RoPE + Global NoPE (preferred first test):** Drop `apply_partial_rope` from global `b_k` (and global `q`), keeping all `head_dim` columns of `M` 100% unrotated for global TPA retrieval while Mamba-3 (`mamba3_rope_fraction = 0.5`), 4-tap convs, `MShift`, and local SWA handle relative position. Also improves long-context length extrapolation.
2. **Global Pre-Add Scaler + Control Residual:** Add `g_bk = 2.0 * sigmoid(logit_bk)` (init `logit = 0.0`) + `w_bk_ctrl(x_n)` onto `b_k` before `bk_norm_scale` + `apply_partial_rope`.

---

## 2. Depth-Scaled Sandwich Norm & FP32 Dual-Stream (`x` and `M`) Stabilization

### Empirical Motivation (`step_006000` Probe)
1. **Unnormalized `M` scale explosion:** Without normalization on `M` writes/reads, `Q_MRead` RMS grows **5.3×** (`4.64 → 24.56`) and `K_MRead` RMS grows **10.5×** (`2.74 → 28.69`) from `L01 → L17`, drowning out `RMSNorm(x)`-fed `Ctrl` projections (`4.4 → 7.2`) in Pass 2 and Coda.
2. **Late-layer overwrite on `x`:** In v2, the final 3 Coda layers supply **76.5% of `x_final`** (`L17` alone supplies **46.3%** with `||dx_17|| / ||x_16|| = 0.971`), while BF16 residual accumulation drift required a `2e-2` relative closure tolerance in the probe.
3. **Looped Pass-2 norm inflation:** Pass-2 updates had **1.4×–2.4× larger norm** than Pass-1 updates (`|dM2/1| = 1.97–2.42` on `B1`/`B2` Mamba & Attn), amplifying `||M||` exponentially across passes.

### Planned v3 Design (Adapted from Quark-150M's Variance-Preserving Sandwich Residual)
Keep both residual streams (`x [B, W, D]` and `M [B, W, d_k, d_h]`) in **`float32`** even when matmul weights run in `bfloat16`, and wrap every sublayer (Mixer and FFN) in a **pre-norm + post-norm sandwich** with exact depth-indexed variance-preserving updates:

1. **Vector Stream `x` (execution write index $n = 2, 3, \dots, 2 L_{\text{exec}} + 1$, with normed embedding as write $n = 1$):**
   $$x_n = \sqrt{\frac{n - 1}{n}}\, x_{n-1} + \frac{1}{\sqrt{n}}\, \operatorname{RMSNorm}_{\text{post}}(h_n)$$
   - `norm_emb.weight`, `post_mix.weight`, and `post_mlp.weight` initialized to $L_{\text{exec}}^{-1/2}$ (matching Quark's `QuarkDecoderLayer` init).
   - **Critical detail for looped blocks:** Index $n$ by **chronological execution step**, NOT physical layer ID — so Pass 2 (`L09–L14`) automatically receives smaller, variance-preserving refinement weights ($1/\sqrt{n}$) using the exact same shared layer weights!
   - When `ExternalEngramGate` injects at layer 2, either count it as a dedicated write step $n$ or apply a gated post-norm residual so `||x||` stays unit-scale.

2. **Matrix Stream `M` (`[B, W, d_k, d_h]`):**
   - Apply the same execution-indexed depth scaling on every `MWrite` (Mamba-3, Attention, FFN, and External Engram):
     $$M_n = \sqrt{\frac{n - 1}{n}}\, M_{n-1} + \frac{1}{\sqrt{n}}\, \operatorname{RMSNorm}_{\text{head\_dim}}(\Delta M_n)$$
     where `RMSNorm` normalizes each `M` slot's `head_dim` vector (or the `(d_k, d_h)` matrix Frobenius RMS, initialized to $L_{\text{exec}}^{-1/2}$).
   - **Pre-`MRead` normalization (optional / complementary):** Normalize `M_in` per slot along `head_dim` (or Frobenius RMS) before `loom_mread` so `Q_MRead` and `K_MRead` are guaranteed to stay `O(1)` at every layer — directly matching `x_n = RMSNorm(x)` feeding `W_q_ctrl` / `W_k_ctrl`.
   - **Interaction with `LoomMShift`:** Since `M` remains `O(1)` at every block boundary, `LoomMShift`'s gated shift `M + gate * M_shifted` won't suffer depth-dependent magnitude drift between Pass 1 and Pass 2.

### Expected Payoffs
- **Eliminates the 10× `MRead / Ctrl` depth drift:** `Q_MRead`, `K_MRead`, `Q_ctrl`, and `K_ctrl` stay comparable across all 18 layers (`L01 → L17`).
- **Prevents late-layer `x` overwrite & Pass-2 norm blowup:** Keeps residual variance constant across depth and looped passes, improving gradient flow into Pass 1 and early trunk layers.
- **Zero BF16 stream drift:** Keeping `x` and `M` in FP32 while weights/GEMMs stay in BF16 costs negligible FLOPs on TPU v6e (elementwise VMEM fusion) and prevents quantization drift across deep looped chains.
- **Probe compatibility note:** With depth scaling $\alpha_n = \sqrt{(n-1)/n}$, the exact closed-form telescoping contribution of write $k$ to final state $x_N$ is simply weighted by $\prod_{j=k+1}^{N} \alpha_j = \sqrt{k / N}$ — preserving exact Step-5 additive decomposition!

---

## 3. TPU v6e Geometry: `HEAD_DIM = 256` with Separate K & V (No K=V Tying)

- **Avoid K/V-shared Partial-RoPE MQA (`d_v = 192`):**
  - Tying `V = K_nope` forces `V` (and/or `M` width) to `192`, which is not a multiple of `128` or `256` — XLA pads `192 → 256`, wasting ~25% of MXU FLOPs and VMEM/HBM bandwidth across every `M` op.
  - K (low-rank routing) and V (high-rank semantic content) have distinct geometry; YAM's TPA-KV already compresses global K and V independently (`tpa_rank_k`, `tpa_rank_v`) without tying them.
- **Avoid a separate decoupled `64`-dim RoPE matmul:**
  - Running `q_rope @ k_rope^T` as a separate `[g·W, 64] @ [64, T]` einsum pads `64 → 256` on v6e's `256 × 256` MXU (75% wasted MXU cycles) and risks materializing a second `[B, H, W, T]` FP32 score tensor in HBM unless fused in Pallas. Concatenating `256 + 64 = 320` pads `320 → 512`.
- **Clean v6e sweet spot:**
  - **`HEAD_DIM = 256` + `ROPE_FRACTION = 0.25`** (64 RoPE / 192 NoPE) with **separate K and V** and the pre-add `2 * sigmoid(logit)` scaler above: fills **100%** of v6e's `256 × 256` MXU in a single `Q@K^T` and `P@V` with zero padding on `M [B, W, d_k, 256]`.
  - **`N_KV_HEADS = 1` (separate-KV MQA) or `2` (GQA):** `(H_kv = 1, d_h = 256)` uses the exact same KV cache bytes/token as v2's `(H_kv = 2, d_h = 128)`, keeps K and V completely separate, and doubles query reuse per KV head to clear v6e's ~560 FLOP/byte ridge point.
  - **`LOOM_D_K`:** `d_k = 16` at `head_dim = 256` matches v2's `4,096` floats/token `M` footprint (`32 × 128`), or `d_k = 32` fits comfortably in v6e's 32 GiB HBM for 2× wider matrix memory.
  - **Donor compatibility:** `ExternalEngramGate` projects Qwen4's 2048-dim PLE vector into `m_writes × head_dim`, so existing Kaggle donor datasets carry over unmodified.

---

## 4. Chunk Size & Scan HBM Bandwidth (`CHUNK_SIZE = 256`)

At `T = 2048`, v2's `CHUNK_SIZE = 128` executes `M = T / W = 16` sequential trunk chunks, multiplying three HBM-heavy terms by `16×`:
1. Global KV buffer re-reads (`k_glob_buf` + `v_glob_buf`) in forward and backward recomputation.
2. FP32 `dka`/`dva` gradient accumulation (`dka = dka + dk_c`) in `_loom_trunk_bwd` (read + write of the full FP32 global KV gradient buffer on every chunk).
3. Trunk weight reloads per chunk.

Moving to **`CHUNK_SIZE = 256` (`M = 8`)** on v6e (32 GiB HBM):
- Cuts all three chunk-multiplied HBM costs by **2×**.
- Doubles the uncompressed local SWA window from `128` → `256` tokens before falling back to rank-`R` global TPA KV.
- Keeps per-chunk `M` and attention score buffers well within v6e's 32 GiB HBM budget.

---

## 5. Additional v3 Profiling & Probe-Driven Ablation Backlog

- **Per-pass `static_ports` (or per-pass port bias) on looped blocks:** The `step_006000` probe showed `slot_cos = +0.904..+0.939` between Pass 1 and Pass 2 because both passes share identical `static_ports` (`dyn/stat ≈ 0.77–0.88`). Adding tiny per-pass `static_ports` (`<0.05%` params) lets Pass 1 and Pass 2 write into distinct `M` registers.
- **Exact LSE attention sink (from Quark):** Multiply attention output by `sigmoid(lse - sink)` (1 learned scalar per head, zero kernel changes) — exact zero-value softmax sink giving every head a clean "no-op / absorb excess mass" outlet across looped passes.
- **Selective one-sided `XSA+` on `x` (and looped FFN updates):** The `step_006000` probe showed `M` is already orthogonal across adjacent layers (`cos_adj(M) = +0.0015`), while `x` has moderate Step-style redundancy (`cos_adj(x) = +0.2542`, peaking at `+0.30..+0.55` in `L00–L05` and Coda) and looped FFNs show `cos = +0.35..+0.63`. Test `XSA+` (`softplus` before dot product so negative components aren't stripped) selectively on `x` rather than blindly on `M`.
- **Tiny-kernel profiling on v6e:** Verify XLA fusion of `loom_mread` / `loom_mwrite` and check whether small output projections (`w_dyn_gate`, `w_gate`) should be fused into adjacent GEMMs.
- **Global attention kernel:** Check whether Pallas `splash_attention` (once on fresh GCP v6e `libtpu`) or dynamic prefix-length chunking eliminates wasted compute on zero-masked future slots of `k_glob_buf`.
- **Competitive / matrix-conditioned routing (optional ablation):** Evaluate whether adding lightweight competitive routing across `M` slots or `M`-conditioned gating improves over purely `x`-conditioned `LoomPortGenerator`.
- **North Star long-range binding eval:** Add quote-attribution and multi-hop state-tracking synthetic checks (Quark-150M's 0% failure mode) alongside BPB so v3 ablations measure long-context binding directly.

---

## 6. Long-Context Stage (32k–256k+): YASA Tied Indexer vs. DSA vs. Dense TPA-KV

- **Not for short-context pretraining (`2k–8k`):** YASA (Aleph Alpha Bienenelfe 1.1) selects `2,184` tokens (`8` sinks + `2,048` selected + `128` recent) from a `16,384`-token coarse pool; its own prefill speedup is `1.0×` at 16k and only pays off at `64k–1M` (and per-query irregular `topk` + gather is unfavorable on TPU XLA without a custom Pallas kernel).
- **How YASA's tied indexer works:** Zero new indexer weights, zero separate indexer cache, and zero auxiliary KL loss — it reuses KV head 0 + its GQA query group directly via `mean_h ReLU(q_h · k_j)` (coarse 16-token mean-pooled blocks → fine token selection), trained via continued pretraining (805B tokens + long-context stage + NVFP4 KV QAT).
- **Key risks to watch with YASA's no-KL tied selection:**
  1. **Missed-token blind spot:** Because `topk` is non-differentiable, gradients only flow through *selected* tokens — there is no direct gradient pushing head 0 to score a missed token higher when another KV group needed it.
  2. **Head-0 overload:** Group-0 Q/K must simultaneously optimize its own softmax attention *and* global recall for all other KV groups (Aleph Alpha still saw a `-1.5` EN / `-1.7` DE base-model drop even after 805B tokens of continued pretraining, plus RULER dips at 32k/64k/256k–1M).
- **Recommended path for Loom-YAM:**
  1. **Pretrain dense** at `2k–8k` — YAM's unified **TPA-KV** (`R_K, R_V` shared across all layers) + **Mamba-3** + **parallel Coda** already gives huge KV-cache and decode-bandwidth compression with **100% exact dense recall** and zero top-k blind spots.
  2. Only evaluate sparse attention in a future `64k+` extension stage, comparing:
     - **Tied indexer** (cleaner in Loom-YAM if `N_KV_HEADS = 1` MQA, since all Q heads already share head-0 keys — reducing cross-group mismatch, optionally paired with a lightweight KL recall loss during adaptation), vs.
     - **DSA-style co-trained low-rank indexer with KL distillation** (higher implementation complexity, but directly supervises recall across all heads).

