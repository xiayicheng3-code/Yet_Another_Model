# Experiment 02: 2-Pass Vertically Looped Loom-YAM v2 (`96.3M` Total / `79.5M` Backbone, TPU v5e-8)

- **Date:** 2026-12-06
- **Codebase Commit:** `9552689` (PR #3)
- **Raw Metrics JSON:** [metrics.json](./metrics.json)
- **Training Dashboard:** [training_dashboard.png](./training_dashboard.png)
- **Hardware & Stack:** Kaggle Cloud TPU **v5e-8** (`8 × 15.75 GiB` HBM), `JAX 0.11.0 | Flax 0.12.8 | Optax 0.2.9`, `bfloat16` compute + `shard_map` ZeRO-1
- **Model Config (`small_150m` + 2-pass loop + Qwen4 donor interfaces):**
  - **Depth:** `12` physical layers (`4` blocks × `3` layers: `1` Mamba-3 MIMO `P=128` + `2` Loom-Attn) → **`18` effective layers** via `TRUNK_BLOCK_SCHEDULE = (0, 1, 2, 1, 2)` (`DROP_LAST_BLOCK_FROM_KV = True`, Block 3 parallel Coda)
  - **Width & Memory:** `d_model = 512`, `loom_d_k = 32`, `loom_ctrl_rank = 256`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 128`, `d_ff = 1536`, `ffn_m_mode = "fused_full"` (`ffn_m_writes = 8`), `tpa_rank_k = tpa_rank_v = 4`, `seq_len = 2048`, `chunk_size = 128`
  - **Parameters:** `60.34M` trunk + `18.12M` coda + `1.05M` donor adapter = **`79.51M` non-embed backbone**; `+ 8.39M` input `embed` + `8.39M` untied `16,384` `lm_head` (SVD-512 warm-started) = **`96.29M` total**
  - **Frozen Donor Tables (CPU Host RAM, `0 GiB` TPU HBM):** Qwen4-35B-A3B Layer-2 PLE/Engram quantized to grouped `NF4_G32` + UE5M3 scales (`160,003,584 × 128`, `10.13 GiB`, preloaded in `75.6s`) + FP16 `embed_tokens` (`248,320 × 2048`, `0.95 GiB`, preloaded in `5.2s`), streamed with `gather_workers = 8` and on-device `engram_2` prefix slicing.
- **Data & Schedule:** `DATA_MODE = "mix"` (`PREFETCH_BATCHES = 4`, live HF streaming + parallel two-pass `OverTokenizer(16,384 -> 248,077)`), `6,000` steps × `262,144` tok/step (`B/dev = 8 × GRAD_ACCUM = 2`) = **`1.573B` tokens** (~Chinchilla for `79.5M` backbone), WSD warmup `200`, Stage-2 math/code/cosmopedia cooldown `600` (steps `5401..6000`).

![Loom-YAM v2 6,000-step TPU v5e-8 training dashboard](./training_dashboard.png)

---

## 1. Headline Results

| Metric | Measured Value |
|---|---:|
| **Steps / Tokens Completed** | **`6,000 / 6,000`** (`1.573B` tokens, 1 session) |
| **Total Wall-Clock** | **`~7.0 h`** (`60 min` remaining on 8h cap) |
| **Donor Table Host-RAM Preload** | `5.2s` (`0.95 GiB` embed) + `75.6s` (`10.13 GiB` NF4 Engram) |
| **Batch-1 CPU Gather Ready** | `10.0s` (cold HF stream + OverTokenizer + gather) |
| **Step-1 Cold XLA Compile + Exec** | `~59.0 min` (`74 tok/s` logged on step 1) |
| **Steady-State Throughput (`steps > 1`)** | **`73,659 tok/s`** median (`p10 = 73,475`, `p90 = 73,826`) |
| **Steady-State Step Time** | **`3.56 s/step`** (`262,144 tok/step`) |
| **Device-0 HBM (after step 1)** | `0.32 GiB` in use / `0.57 GiB` peak / `15.75 GiB` limit |
| **Step-1 Train Loss** | `9.8550` (`ln(16,384) = 9.704`) |
| **Stage-1 Tail Mean Loss (steps `4900–5400`)** | **`1.9731`** |
| **Stage-2 Cooldown Tail Mean Loss (steps `5900–6000`)** | **`1.6493`** (final step `6000`: `1.6719`) |
| **Max Grad Norm (after step `100`)** | `3.085` (typical steady range `0.09–0.18`; zero NaNs) |

---

## 2. Training Trajectory

| Step | Tokens Seen | Step Loss | 5-Pt Rolling Avg | Grad Norm | Throughput (`tok/s`) |
|---:|---:|---:|---:|---:|---:|
| `1` | `0.3M` | `9.8550` | `9.8550` | `285.301` | `74` *(incl. JIT)* |
| `10` | `2.6M` | `8.3720` | `9.1135` | `283.972` | `73,658` |
| `100` | `26.2M` | `5.2313` | `5.5101` | `2.400` | `73,643` |
| `500` | `131.1M` | `2.8381` | `2.7905` | `0.234` | `72,689` |
| `1000` | `262.1M` | `2.1968` | `2.3465` | `0.135` | `73,553` |
| `2000` | `524.3M` | `2.3081` | `2.1744` | `0.170` | `73,679` |
| `3000` | `786.4M` | `2.2375` | `2.0937` | `0.114` | `73,712` |
| `4000` | `1048.6M` | `2.0053` | `1.9536` | `0.108` | `73,591` |
| `5000` | `1310.7M` | `1.9981` | `2.0446` | `0.119` | `73,820` |
| `5400` | `1415.6M` | `1.8598` | `1.9306` | `0.116` | `73,639` |
| `5700` | `1494.2M` | `2.0465` | `1.7206` | `0.183` | `73,781` |
| `6000` | `1572.9M` | `1.6719` | `1.6064` | `0.093` | `73,757` |

---

## 3. Greedy Generation Sanity Check (`step_006000`)

- **Prompt:** `'def fibonacci(n):\n'`
  ```python
  def fibonacci(n):
      """
      Return the fibonacci sequence of the given number n.

      Args:
          n (int): The number of elements in
  ```
- **Prompt:** `'The recurrent transformer architecture '`
  > `The recurrent transformer architecture – the recurrent transformer – is a type of transformer that is used in the field of electrical engineering. It is a type of transformer`

---

## 4. Key Systems & Modeling Takeaways (for v3 / TPU v6e)

1. **Multi-threaded CPU donor prefetch + host-RAM preload eliminated all I/O stalls:** Preloading the `11.08 GiB` frozen Qwen4 donor tables sequentially into TPU host RAM (`~81s` total), running `gather_workers = 8`, and slicing `engram_2` on device kept throughput pinned at `73,659 ± 175 tok/s` across all `6,000` live-streamed steps.
2. **HLO deduplication kept cold compile under Kaggle's 75m TPU idle limit:** Cutting `36.2%` of the StableHLO graph (`67,842 → 43,253` lines) brought Step-1 cold compile to `~59 min` (versus timing out at `> 75 min` previously). Persisting `.jax_cache` and reducing nested `scan` / `custom_vjp` / `cond` compile complexity remains a top priority for v3.
3. **Huge HBM headroom for `CHUNK_SIZE = 256`:** Device-0 reported `0.57 GiB` peak / `15.75 GiB` limit after step 1, leaving plenty of room on v5e (and 32 GiB v6e) to double `CHUNK_SIZE` (`128 → 256`) and halve global-KV / `dka`/`dva` scan HBM traffic.
4. **Add a fixed held-out validation split in live `"mix"` mode:** This run ran with `val_eval = none`, so Stage-2's `1.97 → 1.65` drop combines LR cooldown with the Stage-2 data-mix shift toward `code`/`finemath`/`cosmopedia`. Adding a fixed held-out val set will cleanly isolate future v2 vs. v3 architectural gains.
