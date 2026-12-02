# Experiment 01: Parallel `Soft-MTP + KVShare` MTP-1 A/B Test (`small_150m`, TPU v5e-8)

- **Date:** 2026-12-01
- **Raw Kaggle Log:** [kaggle_tpu_v5e8.log](./kaggle_tpu_v5e8.log)
- **Archived Notebook Snapshot (frozen @ `2e2cc10`):** [yam_mtp_ab_kaggle_tpu_v5e8.ipynb](./yam_mtp_ab_kaggle_tpu_v5e8.ipynb) *(exact pre-`lax.scan` / pre-Mamba-3 notebook that produced this run & its Orbax checkpoints; will not be modified by future rebuilds)*
- **Hardware & Stack:** Kaggle Cloud TPU **v5e-8** (`8 × 15.75 GiB` HBM), `JAX 0.11.0 | Flax 0.12.8 | Optax 0.2.9`, `bfloat16` compute + `shard_map` ZeRO-1 + rank-sharded FP32 `TN-gram`
- **Model Preset:** `small_150m` (`12` layers = `4` blocks × `3` layers, `d_model = 512`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 128`, `d_ff = 1536`, `R_K = R_V = 4`, `TN-gram` order `5` / `R_TN = 256` at layer `1`, `seq_len = 2048`, `chunk_size = 128`)
  - **Arm A (Baseline Pure NTP):** `70.54M` backbone + `65.44M` TN-gram = **`135.98M` total** (`use_mtp = False`)
  - **Arm B (`Soft-MTP + KVShare`, $\lambda = 0.3$):** `74.48M` backbone (`+3.94M` parallel MTP-1 head after Block 3) + `65.44M` TN-gram = **`139.92M` total** (`0` extra KV cache; `0` extra inference params if discarded, or zero-cache speculative `t+2` drafter if kept)
- **Data & Schedule:** `DATA_MODE = "mix"` (`PREFETCH_BATCHES = 4`), `4,000` steps/arm × `262,144` tok/step = **`1.049B` tokens/arm** (`WSD` warmup `200`, cosine decay `400` with Stage-2 math/code annealing switch at step `3601`), zero-leakage held-out validation set of **`1.31M` tokens** (`[356, 94, 65, 65, 60]` val seqs skipped per source on both arms).

---

## 1. Headline Verdict Table

| Metric | Arm A (Baseline NTP) | Arm B (`Soft-MTP + KVShare`) | Delta (`B - A`) |
|---|---:|---:|---:|
| **Step-0 Val NTP Loss (Parity Check)** | `10.92762` | `10.92762` | **`0.00e+00`** |
| **Steps / Tokens Completed** | `4,000` (`1.05B`) | `4,000` (`1.05B`) | `+0` |
| **Final Held-Out Val NTP Loss (nats)** | `2.8708` | **`2.8586`** | **`-0.0122`** |
| **Final Held-Out Val NTP Perplexity** | `17.65` | **`17.44`** | **`-0.21`** |
| **Train NTP Tail Avg (last 20%)** | `2.8119` | **`2.7996`** | **`-0.0123`** |
| **Arm B Final Aux MTP-1 Loss ($t+2$)** | `n/a` | `2.6435` | — |
| **Val NTP @ Matched Wall-Clock (`109.50m`)** | **`2.8708`** | `2.9561` | `+0.0853` |
| **Steady-State Throughput (`tok/s`)** | **`248,021`** | `203,589` | `+21.8%` step time |
| **Peak Device-0 HBM Used / Limit** | **`0.55 GiB` / `15.75 GiB`** | **`0.58 GiB` / `15.75 GiB`** | `+0.03 GiB` |
| **Recurrence `kv_g0/gL` (mean / max)** | `5.84` / `228.09` (step 1) | `6.18` / `227.82` (step 1) | Stable (`~2.5–4.0` steady) |

**Automated Notebook Verdict:** `MIXED` — `Soft-MTP + KVShare` consistently improves per-token/per-step NTP validation loss (`-0.0122` nats / `-0.21` PPL at `1.05B` tokens), while its `+21.8%` step-time overhead at the small `136M` scale offsets the gain on matched wall-clock time.

---

## 2. Held-Out NTP Validation Trajectory (`1.31M` Fixed Val Tokens)

| Step | Tokens Seen | Arm A Val Loss | Arm A PPL | Arm B Val Loss | Arm B PPL | $\Delta$ Val Loss (`B - A`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0` | `10.9276` | `55693.75` | `10.9276` | `55693.75` | `0.0000` |
| `250` | `65.5M` | `5.4627` | `235.74` | `5.4516` | `233.12` | `-0.0111` |
| `500` | `131.1M` | `4.4440` | `85.12` | `4.4091` | `82.20` | `-0.0349` |
| `750` | `196.6M` | `3.7325` | `41.79` | `3.7672` | `43.26` | `+0.0347` |
| `1000` | `262.1M` | `3.4486` | `31.46` | `3.4408` | `31.21` | `-0.0078` |
| `1250` | `327.7M` | `3.3013` | `27.15` | `3.2956` | `26.99` | `-0.0057` |
| `1500` | `393.2M` | `3.2075` | `24.72` | `3.1980` | `24.48` | `-0.0095` |
| `1750` | `458.8M` | `3.1439` | `23.19` | `3.1327` | `22.94` | `-0.0112` |
| `2000` | `524.3M` | `3.0959` | `22.11` | `3.0846` | `21.86` | `-0.0113` |
| `2250` | `589.8M` | `3.0572` | `21.27` | `3.0457` | `21.03` | `-0.0115` |
| `2500` | `655.4M` | `3.0222` | `20.54` | `3.0088` | `20.26` | `-0.0134` |
| `2750` | `720.9M` | `2.9959` | `20.00` | `2.9810` | `19.71` | `-0.0149` |
| `3000` | `786.4M` | `2.9665` | `19.42` | `2.9536` | `19.17` | `-0.0129` |
| `3250` | `852.0M` | `2.9461` | `19.03` | `2.9326` | `18.78` | `-0.0135` |
| `3500` | `917.5M` | `2.9250` | `18.63` | `2.9134` | `18.42` | `-0.0116` |
| `3750` | `983.0M` | `2.9156` | `18.46` | `2.9024` | `18.22` | `-0.0132` |
| `4000` | `1048.6M` | `2.8708` | `17.65` | **`2.8586`** | **`17.44`** | **`-0.0122`** |

---

## 3. Key Architectural & Systems Takeaways

1. **Extreme TPU v5e-8 HBM Headroom (`0.55–0.58 GiB / 15.75 GiB`):**
   - `shard_map` ZeRO-1 + rank-sharded FP32 `TN-gram` + `custom_vjp` chunk-128 scan + chunked linear cross-entropy used **under `0.6 GiB` peak HBM per chip** at `B/dev = 8, T = 2048` (`< 4%` of chip memory), confirming huge HBM margin for `medium_400m` and `full_800m` (and allowing `B/dev = 16` if desired).
2. **Full-BPTT Chunk-128 KV Recurrence Is Completely Stable (`KV_HOP_GAMMA = 1.0`):**
   - After step-1 random init (`kv_g0/gL ≈ 228`), `||dKV_chunk0|| / ||dKV_chunk(M-2)||` rapidly settled to **`~2.5–3.8`** with smooth gradient norms (`0.16–0.35`) and zero loss spikes across all `4,000` steps — exponential hop damping (`< 1.0`) is unnecessary.
3. **Why `Soft-MTP` Cost `+21.8%` Step Time at `small_150m` (and Shrinks at `800M`):**
   - At `d_model = 512, L = 12`, the `V = 50,304` vocabulary projection (`lm_head`) accounts for a disproportionately large share of total step FLOPs, and `Soft-MTP` evaluates chunked `V = 50,304` logits on both the NTP teacher and MTP-1 student. At `full_800m` (`L = 24, d_model = 1024`), backbone FLOPs grow `~8×` while vocab-head FLOPs only grow `2×`, cutting relative MTP step-time overhead roughly in half (`~8–10%`) — while still providing a zero-KV-cache speculative `t+2` drafter (`draft_mtp_step`) for inference!
4. **Systems Notes Observed in Log (for Next Run):**
   - **XLA JIT compilation time (`~39m` Arm A / `~45m` Arm B on Step 1):** Trunk layers (`9` layers in `RecurrentTrunkStep`) currently unroll with growing `blocks` lists inside `_trunk_scan_bwd`; padding `blocks` to fixed `[max_blocks, B, W, d]` + `jax.lax.scan` over uniform blocks (or enabling persistent `jax.compilation_cache`) can cut TPU compile time dramatically.
   - **Unified `DATA_MODE = "mix"` + `PrefetchDataLoader(4)` had zero I/O stalls:** Steady-state throughput stayed pinned at `248,021 ± 50 tok/s` across all `4,000` live HF-streamed steps, including across the seamless WSD Stage-2 mixture switch at step `3601`.
