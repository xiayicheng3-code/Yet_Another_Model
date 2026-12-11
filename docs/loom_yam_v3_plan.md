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

- **Per-pass `static_ports` + pre-`MRead` RMSNorm on looped blocks:** The `step_006000` probe showed `slot_cos = +0.904..+0.939` between Pass 1 and Pass 2 with weak dynamic routing (`dyn/stat ≈ 0.77–0.88`, vs. **`2.91–3.69`** in healthy 2.8B LoomPythia). Normalizing `M` before `MRead` (matching LoomPythia's `_m_shift_and_norm`) and adding tiny per-pass `static_ports` (`<0.05%` params, initialized **identically** or with a zero-initialized Pass-2 delta per MiMiMo's from-scratch coupling rule in Section 9) lets Pass 1 and Pass 2 address distinct `M` registers without breaking shared-weight regularization.
- **Exact LSE attention sink (from Quark):** Multiply attention output by `sigmoid(lse - sink)` (1 learned scalar per head, zero kernel changes) — exact zero-value softmax sink giving every head a clean "no-op / absorb excess mass" outlet across looped passes.
- **Selective one-sided `XSA+` on `x` (and looped FFN updates):** The `step_006000` probe showed `M` is already orthogonal across adjacent layers (`cos_adj(M) = +0.0015`, though note this masks opposite-sign `Mamba→Attn0` negative vs. `Attn0→Attn1` positive transitions), while `x` has moderate Step-style redundancy (`cos_adj(x) = +0.2542`, peaking at `+0.30..+0.55` in `L00–L05` and Coda) and looped FFNs show `cos = +0.35..+0.63`. Test `XSA+` (`softplus` before dot product so negative components aren't stripped) selectively on `x` rather than blindly on `M`.
- **Tiny-kernel profiling on v6e:** Verify XLA fusion of `loom_mread` / `loom_mwrite` and check whether small output projections (`w_dyn_gate`, `w_gate`) should be fused into adjacent GEMMs.
- **Global attention kernel:** Check whether Pallas `splash_attention` (once on fresh GCP v6e `libtpu`) or dynamic prefix-length chunking eliminates wasted compute on zero-masked future slots of `k_glob_buf`.
- **Competitive / matrix-conditioned routing (optional ablation):** Evaluate whether adding lightweight competitive routing across `M` slots or `M`-conditioned gating improves over purely `x`-conditioned `LoomPortGenerator`.
- **North Star long-range binding eval:** Add quote-attribution and multi-hop state-tracking synthetic checks (Quark-150M's 0% failure mode) alongside BPB so v3 ablations measure long-context binding directly.

---

## 6. Data Recipe, Sampler Hygiene, & Document-Boundary Isolation

### Empirical Motivation (v2 `step_006000` Probe & Training Audit)
1. **Short-document & low-dependency bias in "high-quality" mixes:** In the `step_006000` probe (`loom_v2_probe_report.txt`), `climbmix` averaged only **600 tokens/doc** (`0/8` eval docs reached 1,024 tokens) and `cosmopedia` averaged **846 tokens/doc** (`2/8` reached 1,024). Removing Global TPA-KV (`swa_only_no_global_kv`) barely hurt `cosmopedia` (**`+0.0370` BPB**, and its `<128` BPB of `0.6120` was *easier* than its `>=128` BPB of `0.7162` due to synthetic intro templates), compared to **`+0.1869` BPB** on `code` (mean 2,089 tok) and **`+0.1723` BPB** on `finemath` (mean 1,427 tok).
2. **Unmasked EOS packing actively trains the model to forget:** Both v2 ([`LoomAttentionLayer.forward_chunk`](../yam/loom_v2.py)) and naive continued-pretraining pipelines pack short documents with `<EOS>` without masking cross-document attention or resetting recurrent state. Attending across `<EOS>` into an unrelated previous document *increases* loss, actively pushing Mamba-3 decay rates to forget faster and suppressing global retrieval — especially damaging during low-LR WSD annealing / continued pretraining.
3. **Unshuffled sequential giant-document packing caused v2 loss spikes:** In the `step_006000` training run, `_LiveOverTokStreamSampler` packed streams sequentially with no per-document token cap and no window shuffle buffer, allowing single giant `codeparrot-clean` boilerplate or minified files to dominate an entire 262k-token step (`loss = 0.0000` at step 4030, `loss = 3.7200` at step 4840).

### High-Quality + Long Raw-Text HuggingFace Datasets (Small-Model Cherry-Pick)
Because Loom-YAM (`100M–400M`) trains on `2B–50B` tokens rather than trillions, we can exclusively select **raw-text** (tokenizer-agnostic, compatible with Qwen4 Over-Tokenizer), high-quality, genuinely long open datasets:
- **Educational Long-Form Prose & STEM:** `HuggingFaceFW/finepdfs-edu` (`eng_Latn` or `HuggingFaceFW/finepdfs_edu_100BT-shuffled`) — ~136B English tokens of globally deduplicated educational PDFs scored by Qwen3-235B (~5,000 tok avg; ~390k docs in `32k–262k+`; includes `token_count` for on-the-fly `>= 2048` length filtering).
- **Long-Context Mid-Training & Extension Mix:** `allenai/dolma3_longmino_mix-50B-1025` (and `allenai/dolma3_longmino_pool`, ODC-By) — battle-tested on small hybrid models (`Olmicro-275M` 4:1 Gated DeltaNet + NoPE Attn to 64k), combining `8k–64k` scientific PDFs (`LC-s2pdf`), synthetic long-doc PDFs (`REX`/`CWE`), and high-quality mid-training replay. *(Note: `princeton-nlp/prolong-data-64K/512K` are pre-tokenized for Llama-3 in MDS format and not drop-in for YAM.)*
- **Clean Long Code (replaces `codeparrot-clean`):** `common-pile/stackv2_edu_filtered` (~255 GB UTF-8, ~70M docs) — educational-classifier filtered Stack v2 with raw text directly on HF (no SWHID S3 downloads needed); optionally concatenate same-repository files into `4k–32k` repo-level sequences.
- **Long Scientific Papers & Math:** `common-pile/peS2o_filtered` and `common-pile/arxiv_papers_filtered` (or `EleutherAI/proof-pile-2` `arxiv` + `algebraic-stack`, `4k–20k` tok dense symbol/proof back-references), paired with `HuggingFaceTB/finemath` (`finemath-4plus`).
- **Long-Range Narrative / Entity Tracking:** `common-pile/project_gutenberg_filtered` (`50k–150k` tok cleaned public-domain books / PG19; keep at `~5–8%` so archaic prose does not skew style).

**Proposed v3 Small-Model Mix:**
- **Stage 1 (Pretrain, `2k–8k`):** `FinePDFs-Edu` (30%) + `climbmix` (25%, general web/short sharpness) + `stackv2_edu_filtered` (25%) + `finemath-4plus` & `peS2o/arxiv` (15%) + `project_gutenberg_filtered` (5%).
- **Stage 2 (WSD Anneal / Mid-train, `4k–32k+`):** Shift toward `Dolma 3 Longmino` / `FinePDFs-Edu (>= 4k)` + repo-concatenated `stackv2_edu_filtered` + `finemath-4plus`, while keeping `20–30%` high-quality short replay (per ProLong & OLMo 3) so short-context BPB does not regress.

### Document-Boundary Isolation in Loom-YAM
Derive `doc_ids [B, T]` (`int32`) from `<EOS>` boundaries (`is_new_doc = shift_right(x == eos_id)`, `doc_ids = cumsum(is_new_doc)`) and isolate packed documents cleanly in 4 places with zero extra matmuls:
1. **Local SWA & Global TPA-KV attention masks:** Maintain a tiny `doc_glob_buf [B, M, W]` (`int32`) alongside `k_glob_buf`; AND `loc_mask` with `doc_q == doc_loc` and `glob_mask` with `doc_q == doc_glob`.
2. **Per-document RoPE positions:** Reset `positions` to `0` at every `is_new_doc` boundary so every packed document starts at `pos = 0`, matching single-document inference.
3. **Mamba-3 SSM & 4-tap short convolutions:** Gate the SSM transition (`a_t`) and short-conv shift states by `~is_new_doc[t]` (pure elementwise mask — zero control-flow branching on TPU).
4. **`LoomMShift`:** Zero the 1-token shifted `M_{t-1}` whenever `is_new_doc[t]` is true so previous-document matrix memory never bleeds across `<EOS>`.

### Sampler Hygiene & Regression Gates
- **Window shuffle buffer + per-doc cap:** Maintain a packed-window reservoir shuffle buffer (e.g. `1,024` windows) and cap/subsample pathological single-document runs in `_LiveOverTokStreamSampler` so no single file can dominate a training step; persist rolling `train_metrics.jsonl` (`loss_mean/min/max`, `grad_norm_mean/max`) inside `CKPT_DIR`.
- **Far-token eval gate:** Always track `bpb_far` (`>= 1024` / `>= 4096`), `Δ swa_only`, and synthetic binding probes across Stage 1 → Stage 2 so any short-doc data regression is caught immediately.

---

## 7. Long-Context Stage (32k–256k+): YASA Tied Indexer vs. DSA vs. Dense TPA-KV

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

---

## 8. Causal Depth & "Hub Blackboard" Findings (LoomPythia-2.8B Base vs. Splice vs. Loom-YAM v2)

Controlled split-stream causal parallelization (`par_x`, `par_M`, `par_both`, `swap`) and unified Step-5 geometry probes (`0.0` baseline parity error, `2.9e-4` MRead closure error) across **`Caiyun-AI/LoomPythia-2.8B` (Base Full-MHA)**, **`YichengXia/LoomPythia-2.8B-Splice` (Chunk-128 TPA 4:1 GQA)**, and **Loom-YAM v2 (`96.3M`, `step_006000`)** settled how Loom architectures actually use depth:

| Metric (`T = 1024`, 4 held-out domains) | **Base Full-MHA (32L)** | **Splice 4:1 GQA (32L)** | **Loom-YAM v2 (18L)** |
|---|---:|---:|---:|
| **Baseline Macro BPB** (`>=128`) | `0.5793` (`0.5536`) | `0.5583` (`0.5403`) | `0.7693` |
| **Write-slot `slot_erank`** (`slot_cos`) | `1.46 / 31` (`0.925`) | `1.45 / 31` (`0.925`) | `2.20 / 18` (`0.820`) |
| **Content `erank(dM)` / `erank(dx)`** | `30.5 / 31` / `25.5 / 32` | `30.4 / 31` / `25.9 / 32` | orthogonal / full |
| **`dyn / stat` port ratio** | **`2.91 – 3.69`** | **`2.85 – 3.43`** | **`0.77 – 0.88`** |
| **Early pair (`L00\|\|L01` / `B0 Mamba\|\|A0`) ΔBPB** | `+0.4706` | `+0.2811` | `+0.0743` |
| **Middle trunk adjacent pairs (`L14–L27` / trunk `A0\|\|A1`)** | **`+0.0010 .. +0.0031`** | **`+0.0008 .. +0.0024`** | **`+0.0021 .. +0.0035`** |
| **Final Coda pair (`L30\|\|L31` / `L16\|\|L17`) ΔBPB** | **`+0.0261`** | **`+0.0315`** | **`+0.0825`** |
| **`all_par_x` vs. `all_par_M` ΔBPB** | `+0.7331` vs. `+0.1272` (`5.8×`) | `+0.6310` vs. `+0.0884` (`7.1×`) | `3.25×` stronger on `x` |
| **Coda share of `x_final`** (last layer) | **`31.0%`** (`L31 = 11.0%`) | **`27.1%`** (`L31 = 8.9%`) | **`76.5%`** (`L17 = 46.3%`) |

### Key Mechanistic Insights
1. **U-shaped seriality & `slot_erank ≈ 1.5` are inherent to LoomFormer, NOT a TPA artifact:** Base Full-MHA and Splice 4:1 GQA are virtually identical across all 32 layers (`slot_erank = 1.46` vs. `1.45`, and 14 consecutive mid/upper layers `L14–L27` cost only `+0.001–0.003` BPB when pairwise-parallelized).
2. **`M` functions as a "Hub Blackboard," not a 1-hop baton:**
   - Early layers (`L00–L13`) run a tight serial pipeline (`lag-1 MRead = 39.7%`, `early_par_x = +0.630`) to populate hub features peaking at **`L11–L13` and `L17–L18`**.
   - Middle/upper layers (`L14–L27`) read in parallel from those `L11–L18` hubs (`L22`/`L26` lag-1 drops to `4.8%–6.2%`, while `L12/L13/L17/L18` remain top sources) and write mutually orthogonal updates (`erank(dM) = 30.5/31`). Across pairs `1..14`, `corr(pair ΔBPB, lag-1 MRead) = +0.983`.
   - Coda (`L28–L31`) pivots back to serial logit readout (`L31` lag-1 jumps to `19.2%`, `late_swap = +0.236`).
3. **`TPA_GlobalKV_Writer` independently concentrates on the mid-trunk hubs:** Splice's global KV writer draws **`67.4%`** of its signal from `L10–L21` (`L12 = 14.5% @ 2.28×`, `L18 = 13.3% @ 1.93×`), `18.9%` from `L00–L09` (`2.36×` selectivity), and actively suppresses `L22–L27` (`13.1%` from `31.2%` of `M_trunk` = **`0.42×`**).
4. **The two real health gaps in Loom-YAM v2 vs. 2.8B LoomPythia:**
   - **Residual overwrite (`76.5%` vs. `31.0%` Coda `x_final` share):** Fixed by **Depth-Scaled Sandwich Norm (Section 2)**.
   - **4× weaker dynamic routing (`dyn/stat = 0.77–0.88` vs. `2.91–3.69`):** Fixed by **pre-`MRead` RMSNorm** + **per-pass `static_ports` (Section 5)**.
5. **Trunk block layout ablation for v3:** Since `Mamba → Attn` is strongly serial (`2.0×–13.5×` harder to parallelize in Loom-YAM v2) while `Attn0 → Attn1` in mid-trunk behaves as parallel blackboard readers/writers, ablate:
   - **`1 Mamba : 1 Attn`** in the looped trunk (spending depth on genuine seriality while keeping Coda deeper for readout), vs.
   - **Explicit parallel `Attn0 || Attn1`** (or wider single `Attn`) in mid-trunk blocks.

---

## 9. Looped Scaling & Global KV Architecture Rules (MiMiMo & Grouped TPA vs. GQA+CLA)

### Looped Scaling Rules (from MiMiMo `arXiv:2612.13385` & Universal YOCO `arXiv:2604.01220`)
1. **Whole-block Cycle loop `(0, 1, 2, 1, 2)` strictly beats Layer loop (`1, 1, 2, 2`):** Validated across SFT, continued pretraining, and from-scratch at up to 708.9B scale (`22.7%` vs. `38.9%` DeepSWE).
2. **Loop the trunk (self-decoder) upstream of global KV write; keep Coda (cross-decoder) unlooped:**
   - Looping *before* global KV generation writes Pass-2 refined representations into the global KV cache for all future tokens, while keeping global KV size constant.
   - Looping the cross-decoder/Coda gives diminishing returns (Universal YOCO Table 5), doubles bandwidth-bound global KV reads, and mixes latent refinement with final logit readout (`L16→L17` / `L30→L31`).
3. **From-scratch vs. pretrained-retrofit weight-untying rule:**
   - **Pretrained retrofit (e.g. looping `LoomPythia-2.8B`):** MiMiMo's **expert-tied loop** (`+0.74%` params — tie heavy FFNs/experts, untie Pass-2 attention + routers + norms + residual-mixing initialized from the same pretrained layer) matches `+38%`-param Depth Upcycling.
   - **From-scratch pretraining (Loom-YAM v3):** Full-shared **Model Loop** beat expert-tied by `-0.016` val loss because independent random inits weaken structural regularization. Therefore, in from-scratch v3, **keep all heavy matmuls (Mamba, Attn, FFN) tied** and untie **only lightweight routing/norm knobs (`<0.1%` params)** — execution-indexed Sandwich Norms (`1/√n`) and per-pass `static_ports` initialized identically (or zero-delta) so Pass 1 and Pass 2 start coupled.
4. **Structural self-regularization on repeated high-quality data:** MiMiMo shows weight-tied looping prevents memorization under multi-epoch training (`+0.014` higher train loss yet `-0.072` / `11%` lower val loss on 8-epoch data, while unshared depth overfits badly). This pairs directly with our cherry-picked long-context Stage-2 datasets (Section 6), allowing safe multi-epoch training on scarce high-quality sources.

### Global KV-Cache Byte Law: Dynamic TPA vs. Grouped TPA vs. Native GQA + CLA
For a rank-$R$ factorized KV cache across $L$ layers with $H_{\text{kv}}$ KV groups, $G$ layer groups (total basis $B_{\text{tot}} = G \cdot R$), and head width $d = d_{qk} + d_v$:
$$\text{Bytes/tok (BF16)} = 2\,d\,B_{\text{tot}} + 4\,\frac{L\,H_{\text{kv}}}{G}\,B_{\text{tot}}$$
- **When $L \cdot H_{\text{kv}} \gg d$ (LoomPythia-Splice: `32 × 8 = 256` vs. `d_avg = 90`):** Dynamic mixing coefficients `(a_k, a_v)` consume **`74.0%`** (`16.4 / 22.1 KB/tok`) of the `factors` cache. Splitting into $G = 2$ groups (`R = 12`, e.g., mid-trunk + end-trunk) gives `1.5×` more basis vectors (`24` vs. `16`) at *lower* cache (`20.9 KB/tok`) and `25%` less decode work; and at $R = H_{\text{kv}}$, setting `a = I` collapses cleanly into **plain GQA + Cross-Layer Attention (CLA)** (`4`-block CLA = `11.5 KB/tok` / `32×`; `8`-block CLA = `23.0 KB/tok` / `16×` with `4×` more basis vectors and 100% native FlashAttention/SDPA).
- **When $L \cdot H_{\text{kv}} \ll d$ (Loom-YAM v3: `18 × 1 = 18` vs. `d_h = 256`):** Dynamic `a_k, a_v` is tiny (`<10%` of the cache), so TPA remains memory-efficient.
- **Required v3 iso-KV-byte ablation:** Before locking in v3's global KV mechanism, compare **Unified TPA-KV** vs. **2-group TPA-KV** vs. **native `H_kv = 1` MQA + YOCO/CLA cross-layer sharing** (with optional static MLA-absorbable per-layer `W_Q` adaptation) at **exact equal KV bytes/token** on `bpb_ge_128`, `bpb_far`, and TPU v6e decode tok/s.

---

## 10. Locked Loom-YAM v3 Toy-Scale Decisions (`yam/loom_v3.py`)

- **Attention Exclusive Self-Attention (`attn_xsa_mode`):** Supports all three modes (`"none"`, `"xsa"`, `"xsa_relu"`) on both Trunk Loom-Attn (against `v_loc`) and YOCO Coda (against token $t$'s own assigned Coda global value in `v_glob`), **defaulting to `"xsa_relu"`** in Loom-YAM v3:
  $$y_t^{\text{XSA+}} = y_t - \operatorname{ReLU}(\langle y_t, \hat{v}_t \rangle)\,\hat{v}_t$$
  Because attention weights $\alpha_{t,s} \ge 0$, the sign of $\langle y_t, \hat{v}_t \rangle$ is strictly basis-invariant under any orthogonal transform or sign flip of $W_V / W_O$. One-sided `"xsa_relu"` strips redundant positive self-echo (already carried by `o_bypass`) while preserving negative $-v_t$ cancellation / wipe-out across `K = 4` looped passes, at zero extra parameters and zero KV cost.
- **Matrix Memory Width (`LOOM_D_K = 16`):** Reduced from `32` (`8× d_model`) to `16` (`16 × 128 = 2,048 = 4× d_model`), matching vanilla LoomPythia-2.8B's exact slots-per-head ratio (`d_k / n_heads = 2.0`), halving FP32 `M` HBM/VPU traffic (`16 → 8 MiB/chunk`), and tightening attention/FFN port specialization.
- **Decoupled Local SWA GQA (`H_kv = 2`) + 6-Group Global MQA (`H_kv_glob = 1`) & Matched RoPE:**
  - **Local SWA-256 (Causal Trunk):** Keeps `4:1` GQA (`N_HEADS = 8`, `N_KV_HEADS = 2`, constant `O(256)` cache) so local syntax/copying information flows freely inside the trunk.
  - **Global KV (6-Group MQA, zero TPA):** `N_GLOBAL_KV_GROUPS = 6`, `N_GLOBAL_KV_HEADS = 1` → exact same **`3.00 KiB/tok` BF16 / `1.50 KiB/tok` FP8** RAM as `3 × GQA-2`, while cutting long-context decode global KV reads in **exact half** (`17` vs `34` head-reads/tok = `8.5` vs `17.0 KiB/tok`):
    - `g0..g3` (`trunk_kv_group_of_block = (0, 1, 2, 3)`, tapped at `exec_blk = 0, 3, 6, 9`): 1 dedicated MQA global cache per physical Trunk block `B0..B3`.
    - `g4, g5` (both tapped at Trunk exit `exec_blk = 12`): tied 2-layer YOCO Coda groups (`coda_kv_group_of_layer = (4, 4, 5, 5)`, i.e. `Coda_0,1 → g4` and `Coda_2,3 → g5`), keeping Coda 100% YOCO-parallel.
  - **Matched RoPE:** Trunk `Q`, `K_loc`, and `g0..g3` are always RoPE-matched (`25%` partial RoPE / `75%` NoPE); only YOCO Coda (`g4, g5` + Coda `Q`) toggles via `coda_rope` (default `True`).
- **FFN Orthogonalization (`XSA+` on FFN):** Deferred until after training and probing Toy Run 1.

---

## 11. Related Work & Research Lineage: Chunkwise Recurrent Global KV

Loom-YAM's **Chunkwise Recurrent Global KV** (intra-chunk parallel `SWA-256 (GQA-2)` + `Mamba-3` + `Loom` matrix memory `M`, cross-chunk deep-to-shallow multi-group `MQA-1` global KV taps `g0..g3` merged via Joint-Softmax, exact chunk-checkpointed `custom_vjp` BPTT, and 100% parallel YOCO Coda `g4, g5`) sits at the intersection of four distinct literature branches:

### 11.1 Deep-to-Shallow (Top-Down) Cross-Layer KV Feedback
*Exposing deeper past-token representations to shallower layers of future tokens.*

| Paper | Year / arXiv | Core Mechanism | Difference from Loom-YAM v3 |
|---|---|---|---|
| **Feedback Transformer** (Fan et al.) | 2020/21 · `2002.09402` | Every layer attends to a weighted sum of all layers (or top layer) of past tokens. | Strictly $O(T)$ token-sequential training — unscalable. |
| **Block-Recurrent Transformers (§4.4 Block Feedback)** (Hutchins et al.) | 2022 · `2203.07852` | Chunk-parallel SWA (`W = 512`) + all layers cross-attend to recurrent block states from prior chunks. | Compresses prior chunks into a fixed-size state bank rather than exact per-token global KV. |
| **Layer-Condensed KV Cache (LCKV)** (Wu & Tu) | 2024 · `2405.10637` | Condensed layers read KV from the top layer (+ shallow warmup layers with same-depth KV). | Uses **Jacobi iteration** for approximate parallel training (extra full passes + train–inference mismatch). |
| **WhiteMatter** | Aug/Sep 2026 · `2608.18486` | Token-adaptive router mixes all $L$ layer states into $k$ KV channels (`-7.7%` PPL full-cache, `-5.9%` half-cache). | Upgrades Jacobi to **Cyclic Gauss–Seidel** (strided groups) — still an approximate multi-pass solver with higher prefill cost. |
| **Full-Bandwidth Transformer** & **Recurrent Looped Transformer (RLT)** (Zhang et al.) | Aug–Oct 2026 · `2608.08888`, `2610.07591` | Feeds top-layer state back into future steps; RLT pairs a causal encoder + recurrent decoder (per-layer SWA + global KV) and ablates **chunked feedback**. | Feeds back a single latent vector rather than multi-group per-token global KV taps; evaluates tiny 4-token chunks on algorithmic tasks. |

### 11.2 Feedforward Cross-Layer KV Sharing & Causal Encoder–Decoder (CED) Asymmetry
*Shrinking KV across layers and enabling decoder prefill bypass — strictly bottom-up (no deep-to-shallow feedback).*

| Paper | Year / arXiv | Core Mechanism | Relation to Loom-YAM v3 |
|---|---|---|---|
| **Cross-Layer Attention (CLA)** (Brandon et al.) | 2024 · `2405.12981` | Adjacent layers share a single KV projection. | Direct ancestor of v3's tied 2-layer YOCO Coda groups `(4, 4, 5, 5)`. |
| **You Only Cache Once (YOCO)** (Sun et al.) | 2024 · `2405.05254` | Constant-memory Self-Decoder writes 1 global KV read by Cross-Decoder layers (prefill early-exit). | Direct ancestor of v3's 4-layer pure YOCO Coda (`g4, g5`). |
| **FusedKV / FusedKV-Lite** (Lin et al.) | ICLR 2026 · `2512.03870` | Reconstructs top-half KV from bottom/middle layers (`-50%` KV, lower PPL than vanilla). | Strictly feedforward: shallow layers cannot read deeper past-token KV. |
| **Causal Encoder–Decoder (CED)** (DeepSeek-V4.1-Flash, formalized in Looped CED) | 2026 · `2611.13378` | Per-layer bounded SWA + sparse encoder global KV sources merged via **one unified Joint-Softmax**; decoder shares boundary KV. | Exact structural counterpart of v3's Joint-Softmax (`_strictly_causal_joint_chunk_attn_v3`), except strictly feedforward (no chunkwise deep-to-shallow feedback). |

### 11.3 Looped / Recurrent-Depth Models with Shared KV Caches
*Scaling computational depth $K\times$ without multiplying resident KV cache by $K$.*

| Paper | Year / arXiv | Core Mechanism | Relation to Loom-YAM v3 |
|---|---|---|---|
| **Universal YOCO (YOCO-U)** (Sun et al.) | Apr 2026 · `2604.01220` | Places weight-tied recursion in the Self-Decoder *upstream* of the single global KV write. | Directly motivates looping the trunk upstream of the unlooped YOCO Coda. |
| **LSTM-Style Looped Transformers with Shared KV Caches** | Oct 2026 · `2610.33360` | Prologue–tied-core–epilogue (`P + 1 + E` caches) trained with a 2-pass KV-consistency loss (`CE_1 + CE_2`). | Requires 2-pass approximate training due to token-level shared donor KV. |
| **Looping Deeper Without Growing the KV Cache (Looped CED)** | Nov 2026 · `2611.13378` | Proves recurrence belongs in the **encoder** (refining global KV) and stochastic depth induces a fixed point making last-round KV sharing lossless (`36.8×` less KV, `3.6×` throughput on 552B MoE). | Validates v3's trunk-loop + YOCO-coda split; stochastic loop depth is a clean future ablation if we want variable-$K$ test-time unrolling. |
| **Mixture-of-Loops Transformer (MoLT)** (Zhu et al., ByteDance Seed & HUST) | Nov 2026 · `2611.34923` | `MoLA` uses prior-loop KVs as cross-loop memory for parallel cross-layer recurrence at 400B-token scale. | Cross-loop KV reuse without chunkwise deep-to-shallow feedback across distant chunks. |

### 11.4 Chunkwise / Segment Recurrence & Sequence-Axis KV Compression
- **Transformer-XL** (Dai et al., 2019 · `1901.02860`) — segment-level KV carry (stop-grad lookback).
- **Recurrent Memory Transformer (RMT)** (Bulatov et al., 2022 · `2207.06881`) — full BPTT across chunks via memory tokens.
- **Key-Value Means (KVM)** (May 2026 · `2605.09877`) & **Kwai Summary Attention (KSA)** (EMNLP 2026) — chunk-parallel local SWA + compressed/summary distant KV.

### 11.5 Positioning Summary
- **Feedback Transformer (`2002.09402`)** achieves exact deep-to-shallow KV feedback but pays $O(T)$ token-sequential training.
- **LCKV (`2405.10637`)** and **WhiteMatter (`2608.18486`)** restore parallel training via iterative solvers (Jacobi / Cyclic Gauss–Seidel), paying multi-pass compute and train–inference mismatch.
- **YOCO (`2405.05254`)**, **YOCO-U (`2604.01220`)**, and **Looped CED (`2611.13378`)** keep exact parallel training and minimal KV, but remain strictly feedforward (shallow trunk layers cannot read deeper past-token KV).
- **Loom-YAM v3** unifies all three with **zero solver approximation**: within each $W = 256$ chunk, all layers run fully parallel via local `SWA-256 (GQA-2)` + `Mamba-3` + `Loom` matrix memory `M`; across chunks ($c \to c+1$), deep/mid-trunk passes write exact multi-group `MQA-1` global KV taps (`g0..g3`) readable by all shallower trunk layers on future chunks via Joint-Softmax, trained with **exact chunk-checkpointed BPTT (`custom_vjp`)** and zero train–inference mismatch, topped by a 100% parallel **YOCO Coda (`g4, g5`)**.

