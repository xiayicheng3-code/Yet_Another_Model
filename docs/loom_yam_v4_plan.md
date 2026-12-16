# Loom-YAM v4 Architecture & Efficiency Roadmap

> **Status:** Planning (deferred until v3 training efficiency is verified and Toy Run 1 completes).
> **Guiding Principle:** Fix training throughput & MFU **first** before adding new architectural degrees of freedom; avoid over-engineering for small-model artifacts (e.g., skip U-Net skips that hurt L2 residency when Loom's `M` stream already serves as a learned multi-scale bus).

---

## 0. Priority Zero: Training Efficiency Before v4 Features

### 0.1 TPU v5e-8 Stack (`Yet_Another_Model`, landed in `512a6ba`)
Already implemented on `Antigravity` (awaiting Kaggle TPU throughput verification):
1. **Pallas Splash Attention** for both Trunk (unified 4-slot strictly-causal Joint-Softmax GQA with native `SegmentIds` doc isolation + native `sinks`) and YOCO Coda (single full-sequence parallel strictly-causal MQA pass, removing the 8-chunk Coda loop & remat).
2. **Eliminated double-remat** (`REMAT_TRUNK_BLOCKS="auto"` → `False` under Splash: `5× → 4×` trunk compute).
3. **BF16 Loom `M` carry + sparse KV tap buffer** (`M_STREAM_DTYPE="auto"`, FP32 sandwich updates/norms, `lax.cond` sparse tap writes).
4. **Mamba-3 SSD TPU alignment** (`mamba3_chunk_size=64`, zero-copy MIMO broadcasting, 1-pass `cumsum` + 1D `cummax` resettable phase scan).
5. **Next TPU check once verified:** test `BATCH_PER_DEV = 8, GRAD_ACCUM = 2` (same 262K global batch, 2× matmul token batch per chunk) if per-chip HBM has headroom.

### 0.2 CUDA / Blackwell Stack (`Chunkwise_Recurrent_Transformer`, `yam_v3_cuda`)
Measured baseline on 1× RTX PRO 6000 Blackwell (`B = 64, T = 2048`): **`42,007–44,276 tok/s`** (`4.8%` faster than native `M = 1` Control thanks to `8×` smaller L2 working set!).
Next high-leverage speedups to target before scaling up:
1. **BF16 `M`-stream carry** (FP32 accumulation/norm inside fused Triton `MWrite`/`MRead`) → cuts chunked `M` working set `134 MB → 67 MB` in L2 and cuts VRAM.
2. **Blackwell native FP8 / MXFP8 GEMMs** (`1,006 TFLOP/s` vs `503 TFLOP/s` BF16) on heavy FFN / projection GEMMs (safe with our default per-branch SwiGLU softcap `ffn_act_cap = 8.0`).
3. **Relax per-block activation checkpointing** where `96 GB` VRAM allows (currently `67.6 GB` peak at `B = 64`).

---

## 1. Locked-In v4 Architectural Upgrade: Per-Layer Gated Value Embeddings (Shared Across Local SWA & Global MQA)

### Motivation (From `Chunkwise_Recurrent_Transformer` `K = 2` A/B + YaRN Eval)
* **Post-Loop Global MQA `(6,6,6,6,6,6)` beat Control `(0,1,2,3,6,6)`** on long-range LM with an exact null negative control on `t < 256` (`p = 0.454`):
  * `t ≥ 256`: `-1.71 mnats` (`p = 0.0215`)
  * `t ≥ 1024`: `-2.93 mnats` (`p = 0.00196`)
  * `2K–4K` YaRN `s = 2`: **`-7.8 mnats`**
* **However**, verbatim 5-digit passkey retrieval showed softer NLL (`0.309` vs `0.227` at `T = 2048`, tied `84.4%` acc) and slightly higher sensitivity under zero-shot `2×–4×` extrapolation (`81%` vs `94%` at `4K` with `full-mscale`, `n = 16`).
* **Root cause (`K` vs `V` split):**
  * **Keys `K`** benefit from deep Post-Loop semantics (*"what role does this token play?"*).
  * **Values `V`** benefit from crisp, uncorrupted lexical token identity (*"the exact literal digit/identifier stored here"*).
* Injecting fresh token-level lexical signal **into `V` only** (following ResFormer `2410.17897` and `modded-nanogpt` / `nanochat` Value Embeddings) keeps Pure Post-Loop intact (no hybrid tap buffers, no U-Net L2 pressure, zero extra KV cache bytes) and is proven to scale cleanly from `100M` to multi-billion parameters.

### Exact v4 Specification
1. **Per-layer separate embedding tables, shared between each layer's short-context (`V_loc`) and long-context (`V_glob`) parts:**
   * Each physical Trunk block `b ∈ {0, 1, 2, 3}` owns one dedicated Value Embedding table `E_val_trunk[b]` (sparse lookup by `input_ids`, **0 extra matmul FLOPs**, **0 extra KV cache RAM**).
     * Shared between block `b`'s local SWA value `V_loc` (`H_kv = 2`) and block `b`'s global MQA value `V_glob` (`g_b`, `H_glob_kv = 1`).
     * Shape option: `Embed(vocab_size, head_dim)` (`128`-dim, `2.1M` sparse params/block → `8.4M` across `B0..B3`), broadcast (or tiny `128 → 2·128` linear head split) for `V_loc` and fed directly into `V_glob`.
   * YOCO Coda global KV groups (`g4, g5`) each own one dedicated `Embed(vocab_size, head_dim)` table (`2 × 2.1M = 4.2M` sparse params) feeding `V_glob` of `g4` and `g5`.
   * Total added sparse parameters at `V = 16,384`: **`12.6M` sparse lookup params** (0 decode FLOP overhead; 1 table lookup per generated token).
2. **Lightweight input-dependent per-head gating:**
   * Separate tiny linear gate on `V_loc` and `V_glob` from normalized `x_n`:
     $$g_{\text{ve}} = 2\,\sigma\!\big(W_{\text{ve\_gate}}(x_n)\big) \in (0, 2)^{H_{\text{kv}}}$$
   * Costs only `512–1,024` params per `V` branch; enables:
     * **Token selectivity:** opens on rare digits/entities/identifiers, closes on stopwords/punctuation/summary tokens.
     * **Loop-pass selectivity:** in weight-tied trunk blocks (`B1..B3` across `K` passes), `x_n` naturally varies by pass so early passes can inject stronger lexical `V` while deeper passes attenuate it.
   * **Init:** `W_ve_gate` zero-initialized (`g_ve = 1.0` at peak sigmoid slope) paired with small normal `E_val` (`std = 0.02`), or negative bias `-2.0` if `E_val` is unit-RMS, so step-0 `V` variance is undisturbed.
3. **Placement (before 4-tap `conv_v`):**
   * Add `g_ve * ve` right before identity-init 4-tap `conv_v`:
     $$V_{\text{raw}} = V_m + W_{v,\text{ctrl}}(x_n) + g_{\text{ve}} \odot E_{\text{val}}[\text{tok\_id}]$$
   * Starts as exact single-token lexical value injection at step 0 (`conv_v = [1, 0, 0, 0]`) while allowing `conv_v` to learn short multi-token lexical payloads (multi-digit passkeys, subwords).

---

## 2. Locked-In v4 Simplification: Remove `attn_sink` Totally

* **Evidence Notebook:** [Kaggle `lse-sink-test`](https://www.kaggle.com/code/xiayicheng3gmailcom/lse-sink-test) (generated by [`scripts/build_v3_sink_probe_notebook.py`](file:///home/antigravity/xiayicheng3-code/Yet_Another_Model/scripts/build_v3_sink_probe_notebook.py), run on pretrained `post_loop` and `control` 76M checkpoints with real `qwen4_donor_16k` NF4 Engram + FP16 donor tables and exact HF 16K `OverTokenizer`).
* **Measured Findings (Identical Across Both `post_loop` and `control`):**
  * **Zero BOS / doc-start attention sink anywhere in all 88 head-layers (`E0..E6` + `C0..C3`):**
    * Trunk `doc_pos == 0` mass at `1K–2K`: `0.02% – 0.05%` (peak head `0.26%`).
    * Coda `doc_pos == 0` mass at `1K–2K`: `0.13% – 0.28%` (peak head **`0.88%`** in `post_loop`, **`0.99%`** in `control` — vs. `30%–80%` in standard sinkless Transformers!).
  * **Loom's `w_gate * attn + o_bypass` (+ `xsa_relu`) already performs the no-op suppression role:** mean `sigmoid(w_gate)` stays well-calibrated at **`0.25 – 0.56`** across every layer, directly confirming the LoomFormer paper's zero-sink claim on our own trained weights.
  * **Learned `attn_sink` was inactive at long context and slightly net-negative when zero-shot ablated:**
    * Sink weight at `1K–2K`: `0.01% – 0.09%` (`LSE ≈ 7.3–9.9` vs. `attn_sink ≈ +0.15..+0.40`).
    * Zero-shot **`sink_off (-1e9)`** *improved* loss slightly on every band: `all` **`-0.05` / `-0.06` mnats**, `1K–2K` **`-0.34` / `-0.16` mnats**, Passkey `100%` tied (`0.0623` / `0.2593`).
    * Forcing **`sink_strong (+4.0)`** actively *degraded* loss (`+1.08` / `+1.50` mnats overall; **`+14.0` / `+15.9` mnats worse** on `t < 16`).
* **v4 Implementation Rule:**
  * **Remove `attn_sink` completely** from Trunk and YOCO Coda attention layers, optimizer parameter groups, and all Triton / Pallas kernels (enabling drop-in standard FlashAttention-2/3 / cuDNN SDPA / standard Splash Attention with zero custom `sinks`/`dsinks` plumbing).
  * Retain only the standard strictly-causal (`s < t`) `has_any` zero-output guard on `doc_pos == 0` (the first token of each document, which has zero preceding keys).

---

## 3. Other v4 Candidates (To Confirm After v3 Run & Diagnostics)

1. **Pure Post-Loop KV Tap Schedule:** `(12, 12, 12, 12, 12, 12)` at `K = 4` (or `(6, 6, 6, 6, 6, 6)` at `K = 2`) once Per-Layer Gated Value Embeddings handle verbatim lexical payload in `V` — eliminates the internal trunk tap buffer completely!
2. **SWA-Safe Long-Context YaRN + LogN Scaling:**
   * Apply YaRN frequency scaling **only to Global MQA RoPE**, keeping Local SWA-256 unscaled at `s = 1` (prevents `0–256` local distortion from compounding across chunks under zero-shot YaRN).
   * Keep attention temperature scaling (`mscale` / LogN) active on global attention to prevent `75%` NoPE softmax dilution at `2×–4×` context length.
3. **Stabilized WSD + Muon Defaults:**
   * Per-branch smooth SwiGLU softcap `ffn_act_cap = 8.0` (already enabled in v3 `7d85431`).
   * Higher Muon weight decay (`muon_wd = 0.05` vs `0.01`) to prevent WSD plateau FFN norm drift (validated on `yam_v3_cuda`).
4. **Deferred / Probe-Gated Ideas (Do Not Add Unless v3 Probes Show Need):**
   * **Zero-init fast-LR signed pass gates** (`TG-TG-TG-TG-TG-TG/gated-loops`): only test if v3 causal-depth / cosine probes show Pass 2–4 echo.
   * **Split-Horizon Contractive-RoPE** (`Ledger`): only test if long-context global MQA shows attention saturation beyond `8K–32K`.
   * **Explicitly Rejected:** U-Net cross-trunk skip connections (redundant with Loom `M`, adds L2/VRAM pressure), separate Matrix-Stream `M` lookup tables (`33.5M` params, redundant with `m_init_proj` + `ExternalEngram@L02`), and learned `attn_sink` (empirically disproven by `lse-sink-test` above).

