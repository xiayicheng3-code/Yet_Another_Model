# Yet Another Model (YAM)

A JAX/Flax Linen implementation of a **Chunk-128 Recurrent Hybrid Mamba-3 + Unified TPA-KV Transformer** with **Block Attention Residuals**, **Inkling 4-tap Causal KV Convolutions**, and **Tensorized Engram (TN-gram)**, engineered for **Kaggle TPU v5e-8** (`8 × 16 GB HBM`).

---

## Architecture Overview

Full preset (`YAMConfig.default_800m()`): **~421M dense hybrid backbone + ~399M TN-gram (~820M total)**, GPT-2 padded vocab (`V = 50,304`), context length `T = 2048` (`16 × 128`-token chunks).

1. **Hybrid Mamba-3 MIMO First-Layer-Per-Block (`1/3` SSM + `2/3` Attention)** ([Mamba-3](https://arxiv.org/abs/2603.15569))
   - By default (`use_mamba3_first_layer = True`, toggleable for A/B ablations), Layer `0` of every AttnRes block (`8` of `24` layers at 800M) runs a pure-JAX **Mamba-3 MIMO** sequence mixer (`R = 4`, `N = 64`, `H = 32`, `P = 64`, sub-chunk `C = 32` so `C × R = 128` fills TPU v5e MXU tiles), incorporating all three Mamba-3 innovations:
     - **Exponential-Trapezoidal Discretization** (with WSD-stable `heavy_tail_activation` for data-dependent `A_t` and headwise B/C biases, eliminating the external short conv).
     - **Complex-Valued State Transition via Data-Dependent RoPE** (cumulative per-head rotary phase on `50%` of `d_state`).
     - **MIMO Rank-`R` Updates** on the fixed `[H, N, P]` SSM state (`4×` decode arithmetic intensity at the same O(1) state size as SISO; `mamba3_mimo_rank = 1` recovers SISO).
     - **Hybrid Pre-Gate Headwise RMSNorm** (`mamba3_outproj_norm = True`, per Mamba-3 Section 3.4 Table 2 for long-context retrieval stability in hybrids).
   - Skipping KV cache on the `1/3` Mamba-3 layers cuts per-token global `A_K`/`A_V` factors, materialized training global KV HBM, and local SWA-128 rings by **33%**, reducing total per-token TPA KV cache by **14.3%** (`3,584 → 3,072` floats/tok; **8.00× smaller** than 24-layer GQA-4) while adding only **4.17 MiB/seq** of fixed O(1) SSM state across all 8 Mamba-3 layers.
2. **Exact Sliding Cutoff (`W = 128`) & Chunk-128 Parallel Recurrence** ([The Recurrent Transformer](https://arxiv.org/abs/2604.21215), [HySparse2](https://arxiv.org/abs/2609.26368))
   - Every Attention layer (`16` of `24` layers at 800M) combines two strictly disjoint causal views in a **single Joint Softmax** (with QK-Norm + per-head sigmoid output gate + Partial RoPE `0.25`):
     - **Local SWA-128** (`[t - 127, t]`): standard layer-local GQA (`16Q / 4KV`, `head_dim = 128`) with [Inkling](https://thinkingmachines.ai/news/introducing-inkling/)-style 4-tap causal KV conv.
     - **Global Recurrent TPA KV** (`[0, t - 128]`): unified per-token KV written *after* Block 6 completes.
   - Because global attention stops at `t - 128`, every 128-token chunk `[cW, (c+1)W - 1]` reads global KVs **only from strictly earlier chunks `0..c-1`**, enabling exact chunk-128 parallel training and prefill with zero approximation and zero train/decode mismatch.
3. **Block Attention Residuals ([Kimi AttnRes](https://arxiv.org/abs/2603.15031), [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/)) + Cross-Layer Source-Mixed Unified [TPA](https://arxiv.org/abs/2501.06425) KV Writer (cf. [WhiteMatter](https://arxiv.org/abs/2608.18486))**
   - `24` layers grouped into `8` AttnRes blocks (`3` layers/block = `1` Mamba-3 + `2` Joint-Softmax GQA).
   - Blocks `0..6` (`21` layers = `7` Mamba-3 + `14` Attn) form the recurrent trunk; their `8` completed states `[b_0 (emb), b_1, ..., b_7]` feed the **Unified Global TPA KV Writer** (`R_K = R_V = 8`), giving shallow and deep attention layers distinct content-dependent mixtures over all past-token depths (as independently explored via cyclic Gauss–Seidel iteration in [WhiteMatter](https://arxiv.org/abs/2608.18486), here resolved *without* multi-pass iteration via the `W = 128` sliding cutoff).
   - Inspired by Inkling 2 Small's fine-grained AttnRes design, each TPA rank factor (`A_K, B_K, A_V, B_V`) uses its own AttnRes depth mixture (gentle symmetry-breaking noise scaled by `1 / sqrt(d_model)`), pre-projection `RMSNorm`, 4-tap causal conv on `B_K/B_V` before `RMSNorm` + Partial RoPE `0.25`, and factor-level key normalization.
   - Expands to per-attention-layer GQA (`16 × 4 = 64` virtual heads) for compute-bound TPU training (`512 FLOPs/byte > 240` v5e ridge point), while autoregressive inference caches only the compact TPA factors (**8.00× smaller than 24-layer GQA-4**).
4. **Parallel Coda Block (Block 7)** (inspired by [HySparse2](https://arxiv.org/abs/2609.26368))
   - Dropped from the global KV writer, so layers `21..23` (`1` Mamba-3 + `2` Attn) sit outside the recurrent cycle and execute in a **single parallel `[B, T]` pass** during training, ending on Attention Layer `L - 1` so `KVShare` MTP-1 works unmodified.
5. **Tensorized Engram ([TN-gram](https://arxiv.org/abs/2606.08347))**
   - Order-5 CP-factorized suffix n-gram memory (`R_TN = 1,536`, `5 × 50,305 × 1,536 = 386.3M` + absorbed `M_K/M_V = 12.6M`), computed in FP32 to avoid 5-way BF16 Hadamard underflow and zero-initialized on `M_V`.
   - Runs **once in parallel over `[B, T]` before the chunk-128 scan**; under 8-chip `shard_map` ZeRO-1, the `386M` `factors` table stays **rank-sharded in FP32** (`~0.19 GiB/chip`), avoiding replication and guaranteeing exact FP32 backward scatter-add on frequent tokens.
6. **TPU v5e-8 Memory & Numerics Design**
   - Explicit **`jax.shard_map` ZeRO-1**: each chip strictly executes only its local microbatch `[B_per_device, T]` with zero cross-chip collectives inside the 16-chunk scan, followed by per-microbatch `psum_scatter` into a sharded FP32 gradient accumulator (`~0.38 GiB/chip` vs `3.28 GiB/chip` replicated).
   - **Chunked Linear Cross-Entropy (`W = 128`)**: never materializes the full FP32 `[B, T, V]` logits tensor (`~0.38 GiB` peak vs `~6.6–9.9 GiB` naive).
   - **FP32 Gradient Accumulation**: 16-chunk reverse-scan parameter & KV gradients, LM-head gradients, embedding scatter-add, and rank-sharded TN-gram scatter-add all accumulate in FP32.
   - **O(1)-Depth `jax.lax.scan` Block Compilation**: Homogeneous trunk, coda, and `decode_step` blocks stack Mamba-3 and Attention weights along axis `0` and scan over a fixed-shape padded `blocks_buf` using masked `block_attn_res(..., valid_mask=...)` (with sparse `TNGramGate` dispatch via `jax.lax.cond`). XLA compiles **one** reusable Mamba-3 body + **one** reusable Attention body and **batched 3D Muon Newton–Schulz** ops regardless of model depth (`12L` and `24L` produce identical-size HLO), slashing JIT compile time on Kaggle TPU v5e-8.

---

## Scaling Ladder (Kaggle 9-Hour Session Friendly)

| Preset | Backbone | TN-gram | Total | Layers (Blocks) | `d_model` | `R_K/R_V` | `R_TN` | Suggested Kaggle TPU v5e-8 Run |
|---|---|---|---|---|---|---|---|---|
| `tiny` | ~0.6M | ~0.1M | ~0.7M | 6 (3×2: 3M+3A) | 64 | 4 / 4 | 32 | ~15s smoke check |
| `small_150m` | ~73M | ~65M | ~138M | 12 (4×3: 4M+8A) | 512 | 4 / 4 | 256 | Fast ablations (~1.5–2h for ~2B tokens) |
| `medium_400m` | ~198M | ~198M | ~396M | 18 (6×3: 6M+12A) | 768 | 6 / 6 | 768 | Single-session pretrain (~4–6h, fits 9h cap) |
| `full_800m` | ~421M | ~399M | ~820M | 24 (8×3: 8M+16A) | 1024 | 8 / 8 | 1536 | 1–2 sessions via `MAX_SESSION_MINUTES = 480` + Orbax resume |

---

## Repository Layout

- `yam/config.py` — `YAMConfig` scaling ladder (`tiny_for_test`, `small_150m`, `medium_400m`, `default_800m`, `from_preset`) and `TrainConfig`
- `yam/nn_ops.py` — `RMSNorm`, Partial RoPE (`0.25`), XLA-unrolled 4-tap causal conv, `block_attn_res`
- `yam/tn_gram.py` — `TNGramMemory` (pre-scan CP lookup + rank-sharded FP32 mode + absorbed K/V) and `TNGramGate`
- `yam/tpa_kv.py` — `TPAGlobalKVWriter` and `expand_tpa_factors_to_gqa`
- `yam/attention.py` — Joint-Softmax GQA (`online_einsum`, TPU Pallas static-mask + `SegmentIds` `splash`, and hybrid `coda_splash` backends), `KVShareQueryAttention` (MTP-1 KV reuse), and factor-space FlashTPA `decode_step_tpa_joint_attention`
- `yam/mamba3.py` — `Mamba3Mixer`, `Mamba3State`, exact TPU-MXU sub-chunked exponential-trapezoidal SSD (`_mamba3_ssd_subchunk`), data-dependent complex RoPE, MIMO rank-`R` updates, and single-token O(1) decode
- `yam/model.py` — `YAMModel`, `YAMMamba3Layer`, `YAMLayer`, `chunked_linear_cross_entropy`, FP32-accumulating `jax.custom_vjp` chunk-128 reverse scan, parallel Coda block, parallel `MTPHead` (`KVShare` + `Soft-MTP`), `value_and_grad_with_kv_diag`, `eval_loss_chunked`, and exact `init_decode_cache` / `decode_step` / `draft_mtp_step`
- `yam/optim.py` — `optax.multi_transform`: Muon (2D & batched-3D matrices) + AdamW + high-LR zero-WD AdamW for TN-gram tables with WSD schedule
- `yam/train.py` — Explicit `jax.shard_map` ZeRO-1 training & evaluation harness for TPU v5e-8 (rank-sharded FP32 TN-gram, sharded FP32 grad accumulator, Run-1 `kv_grad_ratio` stability metric)
- `yam/checkpoint.py` — Quota-aware session guard (`compute_effective_session_minutes`), safe newest-checkpoint auto-discovery across mounted Kaggle Datasets (`resolve_resume_checkpoint` with architecture compatibility checks), atomic `yam_ckpt_ready.json` metadata, `/kaggle/working` disk pruning (`keep_last_n_ckpts`), and optional `load_weights_only` Stage-2/SFT handoff
- `yam/data.py` — Unified HF Hub + Kaggle Hub streaming mixer (`MixedDataPipeline`, `DEFAULT_DATA_MIX`, `PrefetchDataLoader`, `compute_stage2_start_step`) mixing `"hf"`, `"kaggle_files"`, `"kaggle_bin"`, `"local_files"`, `"local_bin"`, and `"synthetic"` with WSD Stage-2 cooldown annealing and deterministic 1-thread background prefetching
- `yam/loom_v2.py` — Experimental **Loom-YAM v2** prototype (LoomFormer dual-stream `M [B, W, d_k, 128]` with shared `D_r` bottleneck, strictly causal `LoomMHA + o_bypass`, Mamba-3 `P=128 -> M`, `M -> TPAGlobalKVWriter`, `fused_full` vs. rank-`r` Kronecker `FFN -> M`, and Layer-2 two-branch noise-aware External Engram gate)
- `yam/over_tokenizer.py` — Two-pass word-chunk-aligned **Over-Tokenizer** (`ByteLevelBPE`, lossless transitive-closed `prune_bpe_vocab` for `16k`/`32k` clean `V_out` subsets of Qwen4-35B-A3B, parallel word-chunk-cached `OverTokenizer`, exact causal `OverTokenizerStreamState`, and `compute_engram_hashes`)
- `docs/loom_yam_v2_brainstorm.md` — Architecture, two-pass Over-Tokenizer, & Qwen4-35B-A3B frozen INT4 donor Engram design notes for Loom-YAM v2
- `docs/loom_yam_v3_plan.md` — Loom-YAM v3 design roadmap (learned pre-add `MRead` scalers for Partial RoPE, TPU v6e `HEAD_DIM = 256` separate-KV geometry, `CHUNK_SIZE = 256`, and YASA tied-indexer trade-offs)
- `notebooks/yam_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 training notebook** (Cell 1 configures all hyperparameters & `DATA_MIX`; zero external repo imports required)
- `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 Soft-MTP + KVShare A/B Test notebook** (runs Arm A Baseline NTP vs. Arm B NTP + parallel Soft-MTP / KVShare MTP-1 back-to-back in one session with identical init/data/eval)
- `notebooks/yam_smoke2_backend_bench_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 Smoke Run #2 Backend & Batch Benchmark notebook** (compares `online_einsum` at `B/dev=8×2` vs. `B/dev=16×1`, `splash`, and `coda_splash` on the updated hybrid Mamba-3 MIMO architecture, plus FlashTPA+Mamba-3 decode speed)
- `notebooks/yam_loom_v2_bench_tpu_v5e8.ipynb` — **Self-contained Loom-YAM v2 Kernel & Throughput Smoke Benchmark notebook** (runs unmodified on **Kaggle TPU v5e-8** `bfloat16` and **Kaggle CUDA T4×2** `float16`, comparing `yam_v1_baseline` vs. `loom_v2_dk32_fused`, `loom_v2_dk64_fused`, and `loom_v2_dk32_kron`)
- `notebooks/yam_loom_v2_cpu_prep_kaggle.ipynb` — **Self-contained Free Kaggle CPU Donor Prep & Prefetch Artifact Builder** (**0 TPU/GPU quota**; prunes Qwen4-35B-A3B BPE to lossless `V_out = 16,384`, streams Layer-2 PLE/Engram shards one at a time to grouped `g=32` NF4 + UE5M3 scales `~10.13 GiB`, extracts FP16 `embed_tokens` + SVD-512 `lm_head` warm-start, optionally pre-tokenizes flat `.bin` files, and writes `qwen4_donor_manifest.json`)
- `notebooks/yam_loom_v2_train_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 2-Pass Vertically Looped Loom-YAM v2 Training Notebook** (`small_150m`, `TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)` → 12 physical / 18 effective layers, `~79.5M` non-embed backbone / `~96.3M` total incl. untied `V_out = 16,384` `lm_head` & `embed`, `fused_full`, auto-discovers `qwen4_donor_manifest.json` under `/kaggle/input/`, keeps NF4 Engram + FP16 embeds in CPU host RAM = 0 GiB HBM, overlaps data + multi-threaded 4-bit dequant via `LoomDonorPrefetchLoader` and slices bigram `engram_2` on device)
- `notebooks/yam_loom_v2_probe_kaggle.ipynb` — **Self-contained Free Kaggle GPU (T4×2 / P100 = 0 TPU quota) / TPU / CPU Step-5 Dual-Stream Functional Similarity & Exact BPB Probe Notebook** (restores 8-chip ZeRO-1 Orbax checkpoints onto 1-device memory, computes exact single-document held-out BPB + counterfactual ablations `full_2pass` / `skip_pass2_1pass` / `no_engram` / `no_donor_embed` / `swa_only_no_global_kv`, full `18×18` & `36×36` `Δx` and Frobenius `ΔM` cosine matrices, Pass-1 vs. Pass-2 looped circuit alignment, `100%`-summing causal `MRead` attribution, chronological Logit-Lens BPB, and RoPE/NoPE `MRead`/`Ctrl` RMS ratios)
- `scripts/build_kaggle_notebook.py` — Rebuilds `notebooks/yam_kaggle_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_mtp_ab_notebook.py` — Rebuilds `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_smoke2_bench_notebook.py` — Rebuilds `notebooks/yam_smoke2_backend_bench_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_loom_v2_bench_notebook.py` — Rebuilds `notebooks/yam_loom_v2_bench_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_loom_v2_cpu_prep_notebook.py` — Rebuilds `notebooks/yam_loom_v2_cpu_prep_kaggle.ipynb` directly from `yam/`
- `scripts/build_loom_v2_train_notebook.py` — Rebuilds `notebooks/yam_loom_v2_train_kaggle_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_loom_v2_probe_notebook.py` — Rebuilds `notebooks/yam_loom_v2_probe_kaggle.ipynb` directly from `yam/`
- `scripts/inspect_model.py` — Zero-RAM parameter breakdown & TPU v5e-8 HBM estimator across the full scaling ladder
- `scripts/train_kaggle_tpu.py` — Ready-to-run Kaggle TPU v5e-8 CLI training script with quota-aware stop & safe auto-resume checkpointing
- `scripts/generate_demo.py` — JIT-compiled FlashTPA single-token autoregressive decoding demo
- `tests/` — Mamba-3 MIMO/SISO SSD vs. single-token decode & autodiff (`test_mamba3.py`), quota-aware stop & multi-dataset Orbax checkpoint discovery (`test_checkpoint.py`), two-pass Over-Tokenizer, bit-exact Qwen4 PLE hashing & 4-bit pack/dequant (`test_over_tokenizer.py`), Loom-YAM v2 causality, weight-shared vertical looping, donor-input training step, & full CPU Prep → TPU Training → Step-5 Probe end-to-end notebook handoff (`test_loom_v2.py`), causality, FlashTPA single-token decode equivalence (backbone + zero-cache KVShare MTP-1), custom VJP vs. exact autodiff, chunked cross-entropy, Soft-MTP KL gradient recovery & KVShare A/B notebook, Splash vs. einsum, 8-device `shard_map` HLO & exact gradient equivalence, BF16 FP32-accumulation precision, unified HF/Kaggle streaming mixer & WSD Stage-2 prefetching (`test_data.py`), and builder-sync + standalone execution tests for all seven Kaggle notebooks
- `experiments/` — Logged Kaggle TPU v5e-8 ablation & pretraining runs ([`mtp_ab_small_150m_20261201/`](experiments/mtp_ab_small_150m_20261201/README.md), [`loom_v2_loop2_96m_20261206/`](experiments/loom_v2_loop2_96m_20261206/README.md))

---

## Quick Start

### 1. Run directly on Kaggle TPU v5e-8 (Single-Notebook Workflows)
- **Loom-YAM v3 training:** Import [the v3 training notebook](notebooks/yam_loom_v3_train_kaggle_tpu_v5e8.ipynb) on a TPU v5e-8 and attach your donor dataset and any previous checkpoint. The default 2,048-token run uses 4 sequences per chip × 4 accumulation steps (262,144 tokens per update). It recomputes trunk-block intermediates in backpropagation, memory-maps donor tables, and prefetches token IDs rather than expanded donor features. To inspect the compiler’s per-chip buffer estimate without a TPU, use `JAX_PLATFORMS=cpu python -m scripts.profile_loom_v3_step` with matching `jax[tpu]` installed.
  - Full resume restores cumulative tokens. New pretokenized checkpoints also restore the next train and validation windows, even if the batch size changes. Older checkpoints without cursors reconstruct train sampling assuming the original sequence length, and validation sampling assuming the original evaluation cadence and batch size. Live streaming re-seeds on resume; it does not promise identical input order.
- **Loom-YAM v2 2-Pass Looped workflow (Free CPU Prep → TPU v5e-8 Train → Free GPU Step-5 & BPB Probe):**
  1. Upload `notebooks/yam_loom_v2_cpu_prep_kaggle.ipynb` to a **free Kaggle CPU** session (**0 TPU/GPU quota**), run it to build `qwen4_subset_16k.json` + grouped-NF4 Layer-2 Qwen4 Engram (`~10.13 GiB`) + FP16 `embed_tokens` + SVD-512 `lm_head` warm-start (plus optional pre-tokenized `.bin` shards), and save the output as a Kaggle Dataset (e.g. `qwen4-donor-16k`).
  2. Attach that Dataset to `notebooks/yam_loom_v2_train_kaggle_tpu_v5e8.ipynb` on **Kaggle TPU v5e-8** (`MODEL_PRESET = "small_150m"`, `TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)`, `V_out = 16,384`, `BATCH_PER_DEV = 8`, `GRAD_ACCUM = 2`, `TOTAL_STEPS = 6_000` ≈ `1.57B` tokens, ~Chinchilla for the `79.5M` backbone) and hit **Run All**. `qwen4_donor_manifest.json` is auto-discovered under `/kaggle/input/`, with all donor tables kept in CPU host RAM (`0 GiB` HBM) and prefetched across threads in the background.
  3. Attach both `qwen4-donor-16k` and your saved training checkpoint Dataset (`step_006000`) to `notebooks/yam_loom_v2_probe_kaggle.ipynb` on a **free Kaggle T4 GPU (0 TPU quota)** and hit **Run All** (~3–5 min) to generate the exact single-document held-out BPB report, counterfactual ablations, Step-5 dual-stream (`Δx`, `ΔM`) similarity matrices, looped Pass-1 vs. Pass-2 `MRead` causal attribution, `loom_v2_probe_dashboard.png`, and `loom_v2_probe_report.json`.
- **Main YAM v1 pretraining notebook:** Upload `notebooks/yam_kaggle_tpu_v5e8.ipynb` to Kaggle, select **TPU v5e-8**, and edit only **Cell 1** to choose `MODEL_PRESET` (`"tiny"`, `"small_150m"`, `"medium_400m"`, or `"full_800m"`), Mamba-3 hybrid controls (`USE_MAMBA3_FIRST_LAYER`, `MAMBA3_MIMO_RANK`, `MAMBA3_D_STATE`), optional `USE_MTP` (`USE_SOFT_MTP`, `MTP_KV_SHARE`), optimizer, data (`DATA_MODE = "mix"` by default, or `"hf_stream"`, `"bin"`, `"synthetic"`), and Orbax checkpointing settings.
- **Smoke Run #2 backend & batch benchmark notebook:** Upload `notebooks/yam_smoke2_backend_bench_tpu_v5e8.ipynb` to Kaggle, select **TPU v5e-8**, and hit **Run All** to benchmark `online_einsum` (`B/dev=8×2` vs. `16×1`), `splash`, and `coda_splash` on the hybrid Mamba-3 MIMO architecture with exact step-1 loss parity, cold compile time, steady `tok/s`, XLA peak HBM, and single-token decode speed.
- **Unified HF Hub + Kaggle Hub `DATA_MODE = "mix"` streaming:** Both training notebooks default to `DATA_MODE = "mix"` with `PREFETCH_BATCHES = 4` (deterministic 1-thread background prefetch queue overlapping HTTP + `tiktoken` with TPU execution) and `ENABLE_WSD_STAGE2_MIX = True` (automatically shifts sampling weights from Stage-1 broad pretraining to Stage-2 math/code/synthetic annealing during the final `DECAY_STEPS` WSD cooldown). Edit `DATA_MIX` in Cell 1 to combine any mix of ungated HuggingFace Hub streams (`"hf"` — default: `karpathy/climbmix-400b-shuffle`, `HuggingFaceFW/dclm_100BT-shuffled`, `codeparrot/codeparrot-clean`, `HuggingFaceTB/finemath/finemath-3plus`, `HuggingFaceTB/smollm-corpus/cosmopedia-v2`) with Kaggle Hub datasets (`"kaggle_bin"` zero-copy `np.memmap` or `"kaggle_files"` lazy Parquet/JSONL/TXT streaming via `kagglehub.dataset_download`).
- **Single-run Soft-MTP + KVShare A/B test notebook:** Upload `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` to Kaggle, select **TPU v5e-8**, edit **Cell 1** (`MODEL_PRESET = "small_150m"`, `MTP_LOSS_WEIGHT = 0.3`, `USE_SOFT_MTP = True`, `MTP_KV_SHARE = True`, `DATA_MODE = "mix"` / `"hf_stream"` / `"bin"`), and hit **Run All**. Both Arm A (Baseline NTP) and Arm B (NTP + parallel MTP-1 reusing Layer `L-1`'s local+global KV with Soft-MTP KL gradient-recovery routing) run sequentially on identical initial shared weights, identical token batches, and identical zero-leakage held-out NTP validation batches, ending with a matched-step & matched-wall-clock verdict table, 2×2 plot dashboard, and `ab_results.json`.
- Set `QUICK_TINY_TEST = True` in Cell 1 for a fast (~15–25s) sanity check before scaling up.
- **Multi-week Kaggle quota guard & auto-resume:** Set `REMAINING_QUOTA_HOURS` (e.g. `4.5` on the 3rd run of a week) alongside `MAX_SESSION_MINUTES = 480` and `QUOTA_SAFETY_MARGIN_HOURS = 1.0` — training automatically stops & saves one hour before weekly quota expires (or at 8h, whichever comes first). Mount previous run outputs as Kaggle Datasets under `/kaggle/input/`: with `AUTO_RESUME_LATEST = True`, YAM safely skips incomplete/temp/incompatible checkpoints and resumes from the newest valid step (`KEEP_LAST_N_CKPTS = 2` keeps `/kaggle/working` under 20 GiB; flip `LOAD_WEIGHTS_ONLY = True` for fresh-optimizer Stage-2 mid-training / SFT handoffs).
- If you modify anything inside `yam/`, regenerate all seven standalone notebooks with:
```bash
python scripts/build_kaggle_notebook.py
python scripts/build_mtp_ab_notebook.py
python scripts/build_smoke2_bench_notebook.py
python scripts/build_loom_v2_bench_notebook.py
python scripts/build_loom_v2_cpu_prep_notebook.py
python scripts/build_loom_v2_train_notebook.py
python scripts/build_loom_v2_probe_notebook.py
```

### 2. Inspect scaling ladder & TPU v5e-8 HBM budget (CLI)
```bash
PYTHONPATH=. python scripts/inspect_model.py --all --batch-per-chip 16
```

### 3. Run verification test suite
```bash
pytest -v
```

### 4. Launch training via CLI script
```bash
# Fast ablation ladder rung (small_150m, B/dev=16 x grad_accum=1 = 262,144 tok/step)
PYTHONPATH=. python scripts/train_kaggle_tpu.py \
  --preset small_150m \
  --steps 200 \
  --batch-per-device 16 \
  --grad-accum 1 \
  --attn-backend online_einsum

# Full 800M on memmapped uint16 token stream (e.g., FineWeb GPT-2 .bin)
PYTHONPATH=. python scripts/train_kaggle_tpu.py \
  --preset full_800m \
  --data-bin /kaggle/input/fineweb/train.bin \
  --token-dtype uint16 \
  --steps 20000 \
  --max-session-minutes 480 \
  --ckpt-dir checkpoints/yam_800m
```

Monitor `kv_g0/gL` (`||d_KV_chunk_0|| / ||d_KV_chunk_{M-2}||`) in the logs during Run 1. If early-chunk gradients ever grow disproportionately, enable exponential hop damping without changing the forward pass via `KV_HOP_GAMMA = 0.85` (Cell 1) or `--kv-hop-gamma 0.85`.

---

## Related Repositories

- **GitHub (JAX/TPU v1–v4 & Standalone Runtime):** [`xiayicheng3-code/Yet_Another_Model`](https://github.com/xiayicheng3-code/Yet_Another_Model)
- **GitHub (PyTorch/CUDA + Triton v3 K=2 A/B):** [`xiayicheng3-code/Chunkwise_Recurrent_Transformer`](https://github.com/xiayicheng3-code/Chunkwise_Recurrent_Transformer)
- **GitHub (Splice Series · 2.8B TPA-KV Surgery):** [`xiayicheng3-code/LoomPythia-2.8B-Splice`](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice)
- **Hugging Face Models:** [`Loom-YAM-v4-60M-E51M-A86M-N20B`](https://huggingface.co/YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B) | [`loom-yam-v4-tpu-v6e`](https://huggingface.co/YichengXia/loom-yam-v4-tpu-v6e) | [`Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B`](https://huggingface.co/YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B) | [`LoomPythia-2.8B-Splice`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice)
- **Hugging Face Datasets:** [`qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k) | [`loom-yam-v4-data`](https://huggingface.co/datasets/YichengXia/loom-yam-v4-data)

## References

### Architecture & Implemented Components
- **LoomFormer (Dual-Stream Vector/Matrix Memory & Loom Attention):** Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *"Rewirable Circuits in Transformers with Loom Attention"*, 2026 ([arXiv:2611.30634](https://arxiv.org/abs/2611.30634))
- **Mamba-3 (Exponential-Trapezoidal SSD, Complex RoPE State & MIMO):** Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, Albert Gu, *"Mamba-3: Improved Sequence Modeling using State Space Principles"*, 2026 ([arXiv:2603.15569](https://arxiv.org/abs/2603.15569))
- **You Only Cache Once (YOCO Coda):** Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, Furu Wei, *"You Only Cache Once: Decoder-Decoder Architectures for Language Models"*, NeurIPS 2024 ([arXiv:2405.05254](https://arxiv.org/abs/2405.05254))
- **Cross-Layer Attention (CLA — Tied Coda KV Groups):** William Brandon et al., *"Reducing Transformer Key-Value Cache Size with Cross-Layer Attention"*, 2024 ([arXiv:2405.12981](https://arxiv.org/abs/2405.12981))
- **Value Embeddings (ResFormer & Modded-NanoGPT):** Zhanchao Zhou et al., *"Value Residual Learning For Alleviating Attention Concentration In Transformers"*, 2024 ([arXiv:2410.17897](https://arxiv.org/abs/2410.17897)); Keller Jordan et al., [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)
- **YaRN (Context Window Extension & `mscale`):** Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole, *"YaRN: Efficient Context Window Extension of Large Language Models"*, ICLR 2024 ([arXiv:2309.00071](https://arxiv.org/abs/2309.00071))
- **Exclusive Self Attention (XSA — Basis of One-Sided ReLU XSA+):** Shuangfei Zhai, *"Exclusive Self Attention"*, 2026 ([arXiv:2603.09078](https://arxiv.org/abs/2603.09078))
- **Engram (Conditional Memory via Scalable N-Gram Lookup):** Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, et al. (DeepSeek-AI & Peking University), *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"*, 2026 ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372))
- **Qwen4-35B-A3B (Donor Embeddings & Layer-2 PLE Engram Table):** Qwen Team, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) / [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- **Over-Tokenized Transformer (Decoupled Input/Output Vocabularies):** Hongzhi Huang, Defa Zhu, Banggu Wu, Yutao Zeng, Qiyang Min, Xun Zhou, *"Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling"*, ICML 2025 ([arXiv:2501.16975](https://arxiv.org/abs/2501.16975))
- **Quark-150M (FP32 Depth-Scaled Sandwich Residual & LSE Attention Sink):** [`empero-ai/Quark-150M-128K-Base`](https://huggingface.co/empero-ai/Quark-150M-128K-Base)
- **Attention Sinks (StreamingLLM):** Guangxuan Xiao et al., *"Efficient Streaming Language Models with Attention Sinks"*, ICLR 2024 ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453))
- **Inkling & Inkling 2 Small (Causal Short KV Convolution & Fine-Grained Block AttnRes):** Thinking Machines Lab, *"Inkling: Our Open-Weights Model"* ([blog](https://thinkingmachines.ai/news/introducing-inkling/), [Hugging Face](https://huggingface.co/thinkingmachines/Inkling)) & *"Introducing Inkling 2 Small"* ([blog](https://thinkingmachines.ai/news/inkling-2-small/), [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small))

### Related Work: Chunkwise-Recurrent, Deep-to-Shallow, TPA & Looped KV Architectures
- **Feedback Transformer:** Angela Fan et al., *"Addressing Some Limitations of Transformers with Feedback Memory"*, 2020 ([arXiv:2002.09402](https://arxiv.org/abs/2002.09402))
- **Block-Recurrent Transformers (§4.4 Block Feedback):** DeLesley Hutchins et al., *"Block-Recurrent Transformers"*, NeurIPS 2022 ([arXiv:2203.07852](https://arxiv.org/abs/2203.07852))
- **Layer-Condensed KV Cache (LCKV):** Haoyi Wu, Kewei Tu, *"Layer-Condensed KV Cache for Efficient Inference of Large Language Models"*, 2024 ([arXiv:2405.10637](https://arxiv.org/abs/2405.10637))
- **Tensor Product Attention (TPA):** Yifan Zhang, Yifeng Liu, et al., *"Tensor Product Attention Is All You Need"*, NeurIPS 2025 ([arXiv:2501.06425](https://arxiv.org/abs/2501.06425))
- **Deep Delta Learning (DDL):** Yifan Zhang, Yifeng Liu, Mengdi Wang, Quanquan Gu, *"Deep Delta Learning"*, 2026 ([arXiv:2601.00417](https://arxiv.org/abs/2601.00417)) — replaces additive Transformer residuals with depth-wise rank-1 delta-rule updates over an expanded matrix state `X_l ∈ R^{d × d_v}` via Compress–Process–Rewrite
- **Block Attention Residuals (Kimi AttnRes):** Kimi Team (Moonshot AI), *"Attention Residuals"*, 2026 ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031))
- **Universal YOCO (YOCO-U):** Yutao Sun, Li Dong, Tianzhu Ye, Shaohan Huang, Jianyong Wang, Furu Wei, *"Universal YOCO for Efficient Depth Scaling"*, 2026 ([arXiv:2604.01220](https://arxiv.org/abs/2604.01220))
- **The Recurrent Transformer:** Costin-Andrei Oncescu et al., *"The Recurrent Transformer: Greater Effective Depth and Efficient Decoding"*, 2026 ([arXiv:2604.21215](https://arxiv.org/abs/2604.21215))
- **Tensorized Engram (TN-gram):** Zhou et al., *"Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs"*, 2026 ([arXiv:2606.08347](https://arxiv.org/abs/2606.08347))
- **Full-Bandwidth Transformer:** Xi Wang, Ziyang Cai, Zheng Zhan, et al., *"Full-Bandwidth Transformer"*, 2026 ([arXiv:2608.08888](https://arxiv.org/abs/2608.08888))
- **WhiteMatter (Cross-Layer KV Source Mixing):** Wenbo Zhang, Xiang Ren, *"WhiteMatter: All-to-All Cross-Layer Connections via KV Source Mixing"*, 2026 ([arXiv:2608.18486](https://arxiv.org/abs/2608.18486))
- **HySparse & HySparse2:** Xiaomi MiMo Team (Gao, Wei et al.), *"HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing"*, 2026 ([arXiv:2602.03560](https://arxiv.org/abs/2602.03560), [arXiv:2609.26368](https://arxiv.org/abs/2609.26368))
- **Recurrent Looped Transformer (RLT):** Yifan Zhang, Jichen Feng, Shihan Qin, et al., *"Recurrent Looped Transformer"*, 2026 ([arXiv:2610.07591](https://arxiv.org/abs/2610.07591))
- **LSTM-Style Looped Transformers with Shared KV Caches:** Andreas Kirsch, *"LSTM-Style Looped Transformers with Shared KV Caches"*, 2026 ([arXiv:2610.33360](https://arxiv.org/abs/2610.33360))
- **Soft-MTP (KL Gradient-Recovery Routing for MTP):** Jayden Teoh, *"Multi-Token Prediction Done Right"*, 2026 ([arXiv:2610.38331](https://arxiv.org/abs/2610.38331))
- **Looped Causal Encoder-Decoder (Looped CED):** Jiaqi Leng, Minshen Zhang, Zhaofeng Sun, Yu-Yang Qian, Peng Zhao, Hao Zhang, *"Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder-Decoders"*, 2026 ([arXiv:2611.13378](https://arxiv.org/abs/2611.13378))
- **Attention Latent Feedback (ALF):** Xuyuan Xiong, Siyu Chen, et al., *"Attention Latent Feedback"*, 2026 ([arXiv:2611.31154](https://arxiv.org/abs/2611.31154)) — feeds previous-token deeper-layer representations into current-token shallow sublayers via learned depth-softmax mixing + top-layer input injection (single-pass at decode, unrolled during training)
- **Mixture-of-Loops Transformer (MoLT):** Lianghui Zhu, Shijie Wang, Xinggang Wang, et al., *"Mixture-of-Loops Transformer"*, 2026 ([arXiv:2611.34923](https://arxiv.org/abs/2611.34923))
- **TALA (Token-Anchored Latent Attention):** Dehong Zheng, Tong Zhu, Yunkai Chai, et al., *"Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents"*, 2026 ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694))
- **MiMiMo (Scaling Looped Language Models):** Xiaomi MiMo Team, *"Scaling Looped Language Models: Regularization and Efficiency in Depth"*, 2026 ([arXiv:2612.13385](https://arxiv.org/abs/2612.13385))
- **GLM-5.2 (MTP KVShare):** Z.ai, *"GLM-5.2: Built for Long-Horizon Tasks"* ([blog](https://z.ai/blog/glm-5.2))
- **Block Recurrent Full-Bandwidth Transformer (Block FBT):** Max Yu, Zheyang Xiong, Xi Wang, *"Block Recurrent Full-Bandwidth Transformer"*, 2026 ([alphaXiv:2612.block-recurrent-full-bandwidth-transformer](https://www.alphaxiv.org/abs/2612.block-recurrent-full-bandwidth-transformer), DOI: `10.83249/n61d-w517`)
- **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2):** Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi, *"Gated and Higher-Rank Delta Learning"*, 2026 ([arXiv:2612.38228](https://arxiv.org/abs/2612.38228)) — extends DDL with weighted-ridge carry gating (`γ_l = 1 - η_l λ_l`) and rank-`≤r` Gram-corrected updates jointly revising recent key–value associations across depth

### Optimization, Kernels, Quantization, Evaluation & Data
- **Muon Optimizer (Newton-Schulz Orthogonalization & Consistent RMS Scaling):** Keller Jordan et al., *"Muon: An optimizer for hidden layers in neural networks"*, 2024 ([blog](https://kellerjordan.github.io/posts/muon/)); Jingyuan Liu et al. (Moonshot AI), *"Muon is Scalable for LLM Training"*, 2025 ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982))
- **Warmup-Stable-Decay (WSD) Schedule:** Shengding Hu et al., *"MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies"*, 2024 ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395))
- **FlashAttention-2 (Tiled Online-Softmax Attention):** Tri Dao, *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*, ICLR 2024 ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
- **NF4 Quantization (QLoRA):** Tim Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"*, NeurIPS 2023 ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314))
- **Passkey Retrieval Probe (Landmark Attention):** Amirkeivan Mohtashami, Martin Jaggi, *"Landmark Attention: Random-Access Infinite Context Length for Transformers"*, NeurIPS 2023 ([arXiv:2305.16300](https://arxiv.org/abs/2305.16300))
- **Exact Verbatim Copy Benchmark:** Samy Jelassi, David Brandfonbrener, Sham M. Kakade, Eran Malach, *"Repeat After Me: Transformers are Better than State Space Models at Copying"*, ICML 2024 ([arXiv:2402.01032](https://arxiv.org/abs/2402.01032))
- **Multi-Query Associative Recall (MQAR / Zoology):** Simran Arora, Sabri Eyuboglu, Aman Timalsina, Isys Johnson, Michael Poli, James Zou, Atri Rudra, Christopher Ré, *"Zoology: Measuring and Improving Recall in Efficient Language Models"*, ICLR 2024 ([arXiv:2312.04927](https://arxiv.org/abs/2312.04927))
- **LM Evaluation Harness:** Leo Gao et al., EleutherAI [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness)
- **Section-6 Pretraining Datasets:** **FinePDFs** ([HuggingFaceFW blog](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog)); **ClimbMix** — Shizhe Diao et al., *"Nemotron-CLIMB: CLustering-based Iterative Data Mixture Bootstrapping for Language Model Pre-training"*, 2025 ([arXiv:2504.13161](https://arxiv.org/abs/2504.13161)); **The Common Pile v0.1** (`stackv2_edu_filtered`, `project_gutenberg_filtered`) — Nikhil Kandpal et al., 2025 ([arXiv:2506.05209](https://arxiv.org/abs/2506.05209)); **FineMath** — Loubna Ben Allal et al., *"SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model"*, 2025 ([arXiv:2502.02737](https://arxiv.org/abs/2502.02737))

## Acknowledgements

- **Open-Weights Donors & Reference Architectures:** We thank the **Qwen Team** for releasing [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (donor tokenizer, embeddings, and Layer-2 PLE/Engram table); **Caiyun-AI** for releasing [`Caiyun-AI/LoomPythia-2.8B`](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) and *LoomFormer*; and the authors of **Mamba-3**, **YOCO**, **DeepSeek Engram**, **ResFormer / Modded-NanoGPT**, **YaRN**, **Quark-150M**, **Thinking Machines Lab (Inkling)**, **SmolLM2**, **RWKV-7**, **Mamba-2**, **JugnuLM**, and **Supra** for open weights and research.
- **Open Datasets & Evaluation Tooling:** We thank **HuggingFaceFW** (FinePDFs), **NVIDIA Nemotron & Andrej Karpathy** (ClimbMix), **The Common Pile v0.1** (`stackv2_edu_filtered`, `project_gutenberg_filtered`), **HuggingFaceTB** (FineMath), and **EleutherAI** (`lm-evaluation-harness`).
- **Frameworks & Compute:** Built with **JAX / Flax / Optax / Orbax / Pallas** and **PyTorch / Triton / Safetensors**, with training, ablations, and open-benchmark evaluations run on **Google Colab** (TPU v6e-1 & GPU) and **Kaggle** (TPU v5e-8 & T4×2).
