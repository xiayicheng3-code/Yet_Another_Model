# Yet Another Model (YAM)

A JAX/Flax Linen implementation of a **Chunk-128 Recurrent Unified TPA-KV Transformer** with **Block Attention Residuals**, **Inkling 4-tap Causal KV Convolutions**, and **Tensorized Engram (TN-gram)**, engineered for **Kaggle TPU v5e-8** (`8 × 16 GB HBM`).

---

## Architecture Overview

Full preset (`YAMConfig.default_800m()`): **~408M dense SwiGLU backbone + ~399M TN-gram (~807M total)**, GPT-2 padded vocab (`V = 50,304`), context length `T = 2048` (`16 × 128`-token chunks).

1. **Exact Sliding Cutoff (`W = 128`) & Chunk-128 Parallel Recurrence** ([The Recurrent Transformer](https://arxiv.org/abs/2604.21215), [HySparse2](https://arxiv.org/abs/2609.26368))
   - Every layer combines two strictly disjoint causal views in a **single Joint Softmax** (with QK-Norm + per-head sigmoid output gate + Partial RoPE `0.25`):
     - **Local SWA-128** (`[t - 127, t]`): standard layer-local GQA (`16Q / 4KV`, `head_dim = 128`) with [Inkling](https://thinkingmachines.ai/news/introducing-inkling/)-style 4-tap causal KV conv.
     - **Global Recurrent TPA KV** (`[0, t - 128]`): unified per-token KV written *after* Block 6 completes.
   - Because global attention stops at `t - 128`, every 128-token chunk `[cW, (c+1)W - 1]` reads global KVs **only from strictly earlier chunks `0..c-1`**, enabling exact chunk-128 parallel training and prefill with zero approximation and zero train/decode mismatch.
2. **Block Attention Residuals ([Kimi AttnRes](https://arxiv.org/abs/2603.15031), [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/)) + Cross-Layer Source-Mixed Unified [TPA](https://arxiv.org/abs/2501.06425) KV Writer (cf. [WhiteMatter](https://arxiv.org/abs/2608.18486))**
   - `24` layers grouped into `8` AttnRes blocks (`3` layers/block).
   - Blocks `0..6` (`21` layers) form the recurrent trunk; their `8` completed states `[b_0 (emb), b_1, ..., b_7]` feed the **Unified Global TPA KV Writer** (`R_K = R_V = 8`), giving shallow and deep layers distinct content-dependent mixtures over all past-token depths (as independently explored via cyclic Gauss–Seidel iteration in [WhiteMatter](https://arxiv.org/abs/2608.18486), here resolved *without* multi-pass iteration via the `W = 128` sliding cutoff).
   - Inspired by Inkling 2 Small's fine-grained AttnRes design, each TPA rank factor (`A_K, B_K, A_V, B_V`) uses its own AttnRes depth mixture (gentle symmetry-breaking noise scaled by `1 / sqrt(d_model)`), pre-projection `RMSNorm`, 4-tap causal conv on `B_K/B_V` before `RMSNorm` + Partial RoPE `0.25`, and factor-level key normalization.
   - Expands to per-layer GQA (`24 × 4 = 96` virtual heads) for compute-bound TPU training (`512 FLOPs/byte > 240` v5e ridge point), while autoregressive inference caches only the compact TPA factors (**6.86× smaller than GQA-4**).
3. **Parallel Coda Block (Block 7)** (inspired by [HySparse2](https://arxiv.org/abs/2609.26368))
   - Dropped from the global KV writer, so layers `21..23` sit outside the recurrent cycle and execute in a **single parallel `[B, T]` pass** during training.
4. **Tensorized Engram ([TN-gram](https://arxiv.org/abs/2606.08347))**
   - Order-5 CP-factorized suffix n-gram memory (`R_TN = 1,536`, `5 × 50,305 × 1,536 = 386.3M` + absorbed `M_K/M_V = 12.6M`), computed in FP32 to avoid 5-way BF16 Hadamard underflow and zero-initialized on `M_V`.
   - Runs **once in parallel over `[B, T]` before the chunk-128 scan**; under 8-chip `shard_map` ZeRO-1, the `386M` `factors` table stays **rank-sharded in FP32** (`~0.19 GiB/chip`), avoiding replication and guaranteeing exact FP32 backward scatter-add on frequent tokens.
5. **TPU v5e-8 Memory & Numerics Design**
   - Explicit **`jax.shard_map` ZeRO-1**: each chip strictly executes only its local microbatch `[B_per_device, T]` with zero cross-chip collectives inside the 16-chunk scan, followed by per-microbatch `psum_scatter` into a sharded FP32 gradient accumulator (`~0.38 GiB/chip` vs `3.23 GiB/chip` replicated).
   - **Chunked Linear Cross-Entropy (`W = 128`)**: never materializes the full FP32 `[B, T, V]` logits tensor (`~0.41 GiB` peak vs `~6.6–9.9 GiB` naive).
   - **FP32 Gradient Accumulation**: 16-chunk reverse-scan parameter & KV gradients, LM-head gradients, embedding scatter-add, and rank-sharded TN-gram scatter-add all accumulate in FP32.
   - **O(1)-Depth `jax.lax.scan` Layer Compilation**: Homogeneous trunk, coda, and `decode_step` layers stack weights along axis `0` and scan over a fixed-shape padded `blocks_buf` using masked `block_attn_res(..., valid_mask=...)` (with sparse `TNGramGate` dispatch via `jax.lax.cond`). XLA compiles **one** reusable layer body and **batched 3D Muon Newton–Schulz** ops regardless of model depth (`12L` and `24L` produce identical-size HLO), slashing JIT compile time on Kaggle TPU v5e-8.

---

## Scaling Ladder (Kaggle 9-Hour Session Friendly)

| Preset | Backbone | TN-gram | Total | Layers (Blocks) | `d_model` | `R_K/R_V` | `R_TN` | Suggested Kaggle TPU v5e-8 Run |
|---|---|---|---|---|---|---|---|---|
| `tiny` | ~0.6M | ~0.1M | ~0.7M | 6 (3×2) | 64 | 4 / 4 | 32 | ~15s smoke check |
| `small_150m` | ~71M | ~65M | ~136M | 12 (4×3) | 512 | 4 / 4 | 256 | Fast ablations (~1.5–2h for ~2B tokens) |
| `medium_400m` | ~193M | ~198M | ~391M | 18 (6×3) | 768 | 6 / 6 | 768 | Single-session pretrain (~4–6h, fits 9h cap) |
| `full_800m` | ~408M | ~399M | ~807M | 24 (8×3) | 1024 | 8 / 8 | 1536 | 1–2 sessions via `MAX_SESSION_MINUTES = 480` + Orbax resume |

---

## Repository Layout

- `yam/config.py` — `YAMConfig` scaling ladder (`tiny_for_test`, `small_150m`, `medium_400m`, `default_800m`, `from_preset`) and `TrainConfig`
- `yam/nn_ops.py` — `RMSNorm`, Partial RoPE (`0.25`), XLA-unrolled 4-tap causal conv, `block_attn_res`
- `yam/tn_gram.py` — `TNGramMemory` (pre-scan CP lookup + rank-sharded FP32 mode + absorbed K/V) and `TNGramGate`
- `yam/tpa_kv.py` — `TPAGlobalKVWriter` and `expand_tpa_factors_to_gqa`
- `yam/attention.py` — Joint-Softmax GQA (`online_einsum` and TPU Pallas static-mask + `SegmentIds` `splash` backends), `KVShareQueryAttention` (MTP-1 KV reuse), and factor-space FlashTPA `decode_step_tpa_joint_attention`
- `yam/model.py` — `YAMModel`, `chunked_linear_cross_entropy`, FP32-accumulating `jax.custom_vjp` chunk-128 reverse scan, parallel Coda block, parallel `MTPHead` (`KVShare` + `Soft-MTP`), `value_and_grad_with_kv_diag`, `eval_loss_chunked`, and exact `init_decode_cache` / `decode_step` / `draft_mtp_step`
- `yam/optim.py` — `optax.multi_transform`: Muon (2D & batched-3D matrices) + AdamW + high-LR zero-WD AdamW for TN-gram tables with WSD schedule
- `yam/train.py` — Explicit `jax.shard_map` ZeRO-1 training & evaluation harness for TPU v5e-8 (rank-sharded FP32 TN-gram, sharded FP32 grad accumulator, Run-1 `kv_grad_ratio` stability metric)
- `yam/data.py` — Unified HF Hub + Kaggle Hub streaming mixer (`MixedDataPipeline`, `DEFAULT_DATA_MIX`, `PrefetchDataLoader`, `compute_stage2_start_step`) mixing `"hf"`, `"kaggle_files"`, `"kaggle_bin"`, `"local_files"`, `"local_bin"`, and `"synthetic"` with WSD Stage-2 cooldown annealing and deterministic 1-thread background prefetching
- `notebooks/yam_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 training notebook** (Cell 1 configures all hyperparameters & `DATA_MIX`; zero external repo imports required)
- `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 Soft-MTP + KVShare A/B Test notebook** (runs Arm A Baseline NTP vs. Arm B NTP + parallel Soft-MTP / KVShare MTP-1 back-to-back in one session with identical init/data/eval)
- `scripts/build_kaggle_notebook.py` — Rebuilds `notebooks/yam_kaggle_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/build_mtp_ab_notebook.py` — Rebuilds `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` directly from `yam/`
- `scripts/inspect_model.py` — Zero-RAM parameter breakdown & TPU v5e-8 HBM estimator across the full scaling ladder
- `scripts/train_kaggle_tpu.py` — Ready-to-run Kaggle TPU v5e-8 CLI training script with resume & session-limit checkpointing
- `scripts/generate_demo.py` — JIT-compiled FlashTPA single-token autoregressive decoding demo
- `tests/` — Causality, FlashTPA single-token decode equivalence (backbone + zero-cache KVShare MTP-1), custom VJP vs. exact autodiff, chunked cross-entropy, Soft-MTP KL gradient recovery & KVShare A/B notebook, Splash vs. einsum, 8-device `shard_map` HLO & exact gradient equivalence, BF16 FP32-accumulation precision, unified HF/Kaggle streaming mixer & WSD Stage-2 prefetching (`test_data.py`), and standalone notebook execution tests
- `experiments/` — Logged Kaggle TPU v5e-8 ablation runs & analysis reports (starting with [`mtp_ab_small_150m_20261201/`](experiments/mtp_ab_small_150m_20261201/README.md))

---

## Quick Start

### 1. Run directly on Kaggle TPU v5e-8 (Single-Notebook Workflows)
- **Main pretraining notebook:** Upload `notebooks/yam_kaggle_tpu_v5e8.ipynb` to Kaggle, select **TPU v5e-8**, and edit only **Cell 1** to choose `MODEL_PRESET` (`"tiny"`, `"small_150m"`, `"medium_400m"`, or `"full_800m"`), optional `USE_MTP` (`USE_SOFT_MTP`, `MTP_KV_SHARE`), optimizer, data (`DATA_MODE = "mix"` by default, or `"hf_stream"`, `"bin"`, `"synthetic"`), and Orbax checkpointing settings.
- **Unified HF Hub + Kaggle Hub `DATA_MODE = "mix"` streaming:** Both notebooks default to `DATA_MODE = "mix"` with `PREFETCH_BATCHES = 4` (deterministic 1-thread background prefetch queue overlapping HTTP + `tiktoken` with TPU execution) and `ENABLE_WSD_STAGE2_MIX = True` (automatically shifts sampling weights from Stage-1 broad pretraining to Stage-2 math/code/synthetic annealing during the final `DECAY_STEPS` WSD cooldown). Edit `DATA_MIX` in Cell 1 to combine any mix of ungated HuggingFace Hub streams (`"hf"` — default: `karpathy/climbmix-400b-shuffle`, `HuggingFaceFW/dclm_100BT-shuffled`, `codeparrot/codeparrot-clean`, `HuggingFaceTB/finemath/finemath-3plus`, `HuggingFaceTB/smollm-corpus/cosmopedia-v2`) with Kaggle Hub datasets (`"kaggle_bin"` zero-copy `np.memmap` or `"kaggle_files"` lazy Parquet/JSONL/TXT streaming via `kagglehub.dataset_download`).
- **Single-run Soft-MTP + KVShare A/B test notebook:** Upload `notebooks/yam_mtp_ab_kaggle_tpu_v5e8.ipynb` to Kaggle, select **TPU v5e-8**, edit **Cell 1** (`MODEL_PRESET = "small_150m"`, `MTP_LOSS_WEIGHT = 0.3`, `USE_SOFT_MTP = True`, `MTP_KV_SHARE = True`, `DATA_MODE = "mix"` / `"hf_stream"` / `"bin"`), and hit **Run All**. Both Arm A (Baseline NTP) and Arm B (NTP + parallel MTP-1 reusing Layer `L-1`'s local+global KV with Soft-MTP KL gradient-recovery routing) run sequentially on identical initial shared weights, identical token batches, and identical zero-leakage held-out NTP validation batches, ending with a matched-step & matched-wall-clock verdict table, 2×2 plot dashboard, and `ab_results.json`.
- Set `QUICK_TINY_TEST = True` in Cell 1 for a fast (~15–25s) sanity check before scaling up.
- `MAX_SESSION_MINUTES = 480` (or `MAX_ARM_MINUTES = 240` in the A/B notebook) automatically saves Orbax checkpoints and exits cleanly before Kaggle's 9-hour TPU session cutoff.
- If you modify anything inside `yam/`, regenerate both standalone notebooks with:
```bash
python scripts/build_kaggle_notebook.py
python scripts/build_mtp_ab_notebook.py
```

### 2. Inspect scaling ladder & TPU v5e-8 HBM budget (CLI)
```bash
PYTHONPATH=. python scripts/inspect_model.py --all --batch-per-chip 8
```

### 3. Run verification test suite
```bash
pytest -v
```

### 4. Launch training via CLI script
```bash
# Fast ablation ladder rung (small_150m)
PYTHONPATH=. python scripts/train_kaggle_tpu.py \
  --preset small_150m \
  --steps 200 \
  --batch-per-device 8 \
  --grad-accum 2 \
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

## References

- **Tensor Product Attention (TPA):** Yifan Zhang, Yifeng Liu, et al., *"Tensor Product Attention Is All You Need"*, [arXiv:2501.06425](https://arxiv.org/abs/2501.06425)
- **Block Attention Residuals (Kimi AttnRes):** Kimi Team (Moonshot AI), *"Attention Residuals"*, [arXiv:2603.15031](https://arxiv.org/abs/2603.15031)
- **Recurrent Transformer:** Costin-Andrei Oncescu et al., *"The Recurrent Transformer: Greater Effective Depth and Efficient Decoding"*, [arXiv:2604.21215](https://arxiv.org/abs/2604.21215)
- **Tensorized Engram (TN-gram):** Zhou et al., *"Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs"*, [arXiv:2606.08347](https://arxiv.org/abs/2606.08347)
- **WhiteMatter (Cross-Layer KV Source Mixing):** Wenbo Zhang, Xiang Ren, *"WhiteMatter: All-to-All Cross-Layer Connections via KV Source Mixing"*, [arXiv:2608.18486](https://arxiv.org/abs/2608.18486)
- **HySparse2:** Xiaomi MiMo Team, *"HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing"*, [arXiv:2609.26368](https://arxiv.org/abs/2609.26368)
- **Inkling (Causal Short KV Convolution):** Thinking Machines Lab, *"Inkling: Our Open-Weights Model"* ([blog](https://thinkingmachines.ai/news/introducing-inkling/), [Hugging Face](https://huggingface.co/thinkingmachines/Inkling))
- **Inkling 2 Small (Fine-Grained Block AttnRes, Gated Attention & KV Convs):** Thinking Machines Lab, *"Introducing Inkling 2 Small"* ([blog](https://thinkingmachines.ai/news/inkling-2-small/), [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small))
- **Soft-MTP (KL Gradient-Recovery Routing for MTP):** Jayden Teoh, *"Multi-Token Prediction Done Right"*, [arXiv:2610.38331](https://arxiv.org/abs/2610.38331)
- **GLM-5.2 (MTP KVShare):** Z.ai, *"GLM-5.2: Built for Long-Horizon Tasks"* ([blog](https://z.ai/blog/glm-5.2))
