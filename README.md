# Yet Another Model (YAM)

A JAX/Flax Linen implementation of a **Chunk-128 Recurrent Unified TPA-KV Transformer** with **Block Attention Residuals**, **Inkling 4-tap Causal KV Convolutions**, and **Tensorized Engram (TN-gram)**, engineered for **Kaggle TPU v5e-8** (`8 × 16 GB HBM`).

---

## Architecture Overview

Default preset (`YAMConfig.default_800m()`): **~408M dense SwiGLU backbone + ~399M TN-gram (~807M total)**, GPT-2 padded vocab (`V = 50,304`), context length `T = 2048` (`16 × 128`-token chunks).

1. **Exact Sliding Cutoff (`W = 128`) & Chunk-128 Parallel Recurrence**
   - Every layer combines two strictly disjoint causal views in a **single Joint Softmax** (with QK-Norm + per-head sigmoid output gate + Partial RoPE `0.25`):
     - **Local SWA-128** (`[t - 127, t]`): standard layer-local GQA (`16Q / 4KV`, `head_dim = 128`) with Inkling 4-tap causal KV conv.
     - **Global Recurrent TPA KV** (`[0, t - 128]`): unified per-token KV written *after* Block 6 completes.
   - Because global attention stops at `t - 128`, every 128-token chunk `[cW, (c+1)W - 1]` reads global KVs **only from strictly earlier chunks `0..c-1`**, enabling exact chunk-128 parallel training and prefill with zero approximation and zero train/decode mismatch.
2. **Block Attention Residuals (Kimi, arXiv:2603.15031) + Unified TPA KV Writer**
   - `24` layers grouped into `8` AttnRes blocks (`3` layers/block).
   - Blocks `0..6` (`21` layers) form the recurrent trunk; their `8` completed states `[b_0 (emb), b_1, ..., b_7]` feed the **Unified Global TPA KV Writer** (`R_K = R_V = 8`).
   - Each TPA rank factor (`A_K, B_K, A_V, B_V`) uses a distinct AttnRes depth mixture (gentle symmetry-breaking noise scaled by `1 / sqrt(d_model)`), pre-projection `RMSNorm`, 4-tap causal conv on `B_K/B_V` before `RMSNorm` + Partial RoPE `0.25`, and factor-level key normalization.
   - Expands to per-layer GQA (`24 × 4 = 96` virtual heads) for compute-bound TPU training (`512 FLOPs/byte > 240` v5e ridge point), while autoregressive inference caches only the compact TPA factors (**6.86× smaller than GQA-4**).
3. **Parallel Coda Block (Block 7)**
   - Dropped from the global KV writer (inspired by HySparse2), so layers `21..23` sit outside the recurrent cycle and execute in a **single parallel `[B, T]` pass** during training.
4. **Tensorized Engram (`TN-gram`, arXiv:2606.08347)**
   - Order-5 CP-factorized suffix n-gram memory (`R_TN = 1,536`, `5 × 50,305 × 1,536 = 386.3M` + absorbed `M_K/M_V = 12.6M`), computed in FP32 to avoid 5-way BF16 Hadamard underflow and zero-initialized on `M_V`.
   - Runs **once in parallel over `[B, T]` before the chunk-128 scan**; injection layers only apply a cheap scalar context gate + 4-tap depthwise conv inside the scan.

---

## Repository Layout

- `yam/config.py` — `YAMConfig` (`default_800m`, `tiny_for_test`) and `TrainConfig`
- `yam/nn_ops.py` — `RMSNorm`, Partial RoPE (`0.25`), XLA-unrolled 4-tap causal conv, `block_attn_res`
- `yam/tn_gram.py` — `TNGramMemory` (pre-scan CP lookup + absorbed K/V) and `TNGramGate`
- `yam/tpa_kv.py` — `TPAGlobalKVWriter` and `expand_tpa_factors_to_gqa`
- `yam/attention.py` — Joint-Softmax GQA (`online_einsum` and TPU Pallas static-mask + `SegmentIds` `splash` backends) + factor-space FlashTPA `decode_step_tpa_joint_attention`
- `yam/model.py` — `YAMModel`, memory-safe `jax.custom_vjp` chunk-128 reverse scan (no `M×` global KV duplication in HBM), `value_and_grad_with_kv_diag`, and exact `init_decode_cache` / `decode_step`
- `yam/optim.py` — `optax.multi_transform`: Muon (2D & batched-3D matrices) + AdamW + high-LR zero-WD AdamW for TN-gram tables with WSD schedule
- `yam/train.py` — ZeRO-1 sharded TPU v5e-8 training harness (single BF16 all-gather before scan, zero cross-chip comms inside chunk loop, Run-1 `kv_grad_ratio` stability metric)
- `notebooks/yam_kaggle_tpu_v5e8.ipynb` — **Self-contained Kaggle TPU v5e-8 notebook** (Cell 1 configures all hyperparameters; zero external repo imports required)
- `scripts/build_kaggle_notebook.py` — Rebuilds `notebooks/yam_kaggle_tpu_v5e8.ipynb` directly from the tested `yam/` modules
- `scripts/inspect_model.py` — Zero-RAM parameter breakdown & TPU v5e-8 HBM estimator
- `scripts/train_kaggle_tpu.py` — Ready-to-run Kaggle TPU v5e-8 training script
- `scripts/generate_demo.py` — JIT-compiled FlashTPA single-token autoregressive decoding demo
- `tests/` — Causality, FlashTPA single-token decode equivalence, custom VJP vs. exact autodiff, Splash vs. einsum, 800M audit, 1- & 8-device ZeRO-1 Muon smoke tests, and standalone notebook execution test

---

## Quick Start

### 1. Run directly on Kaggle TPU v5e-8 (Single-Notebook Workflow)
Upload `notebooks/yam_kaggle_tpu_v5e8.ipynb` to Kaggle, select **TPU VM v3-8 / TPU v5e-8** accelerator, and edit only **Cell 1** to configure all architecture, optimizer, data (`"synthetic"`, memmapped `"bin"`, or `"hf_stream"`), and Orbax checkpointing hyperparameters.

- Set `QUICK_TINY_TEST = True` in Cell 1 for a fast (~15s) sanity check before launching the full 807M run.
- If you modify anything inside `yam/`, regenerate the standalone notebook with:
```bash
python scripts/build_kaggle_notebook.py
```

### 2. Inspect parameter breakdown & TPU v5e-8 HBM budget (CLI)
```bash
PYTHONPATH=. python scripts/inspect_model.py --preset 800m --batch-per-chip 8
```

### 3. Run verification test suite
```bash
pytest -v
```

### 4. Launch training via CLI script
```bash
# Synthetic benchmark / smoke test (default online_einsum or --attn-backend splash)
PYTHONPATH=. python scripts/train_kaggle_tpu.py \
  --preset 800m \
  --steps 200 \
  --batch-per-device 8 \
  --grad-accum 2 \
  --attn-backend online_einsum

# Real memmapped uint16 token stream (e.g., FineWeb GPT-2 .bin)
PYTHONPATH=. python scripts/train_kaggle_tpu.py \
  --preset 800m \
  --data-bin /kaggle/input/fineweb/train.bin \
  --token-dtype uint16 \
  --steps 20000 \
  --ckpt-dir checkpoints/yam_800m
```

Monitor `kv_g0/gL` (`||d_KV_chunk_0|| / ||d_KV_chunk_{M-2}||`) in the logs during Run 1. If early-chunk gradients ever grow disproportionately, enable exponential hop damping without changing the forward pass via `KV_HOP_GAMMA = 0.85` (Cell 1) or `--kv-hop-gamma 0.85`.
