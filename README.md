# Yet Another Model (Loom-YAM)

**Loom-YAM** is an open research series exploring **Chunkwise-Recurrent Hybrid Transformers** with ultra-compact global KV caches, weight-tied vertical looping, gated lexical Value Embeddings, and disk-backed external conditional memory (Engram).

The flagship architecture in this repository is **Loom-YAM v4** (`yam/loom_v4.py` for JAX/TPU training; `release/loom_yam_v4/` for standalone pure-PyTorch CPU/CUDA/MPS inference), alongside earlier v1–v3 research prototypes (`yam/model.py`, `yam/loom_v2.py`, `yam/loom_v3.py`) and the next-generation [v5 roadmap](docs/loom_yam_v5_plan.md).

---

## Trained Open-Weight Models in This Series

| Model (Hugging Face) | Architecture / Gen | Params (`Total / VRAM / Active / Engram`) | Global KV (BF16) | Pretraining Budget | Headline Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **[`Loom-YAM-v4-60M-E51M-A86M-N20B`](https://huggingface.co/YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B)** | **Loom-YAM v4** (`K=3`, Mamba-3 MIMO + Sinkless Joint-Softmax + Gated VE + YOCO Coda + YaRN) | `60M / E51M / A86M / N20B` | **`2.0 KiB/tok`** *(1.0 FP8)* | `1.2B` tok *(TPU v6e-1)* | **100% NIAH out to `7,958` tok (`4×` YaRN)**; **Copy-1024 BPB `0.013` / `88.5%` greedy** (34× lower than 2T `SmolLM2-135M`); standalone PyTorch runtime (`0 GiB` VRAM `mmap` Engram) |
| **[`Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B`](https://huggingface.co/YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B)** | **Loom-YAM v3** (`K=2`, Control vs. Post-Loop MQA A/B, no VE, PyTorch/CUDA + Triton) | `76M / E68M / A103M / N20B` | `3.0 KiB/tok` *(1.5 FP8)* | `164M` tok / arm *(Blackwell)* | Paired `t`-test: Post-Loop beats First-Need Control on `t ≥ 256` (`p=0.0215`) & `t ≥ 1024` (`p=0.00196`) with null `t < 256` (`p=0.454`); **`+4.8%` faster** than non-chunked `M=1` at `B=64` |
| **[`LoomPythia-2.8B-Splice`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice)** | **Splice Series** (Chunk-128 Block-Recurrent Unified **TPA-KV** surgery on `Caiyun-AI/LoomPythia-2.8B`) | `2.800B` | `22.1 KB/tok` *(16.65× smaller)* | `30M` tok CPT *(1× H100)* | **`98.8%`** 4-domain long-range loss recovery, **`98.6%`** 0-shot retention across 8 `lm-eval` benchmarks, `1.56×–1.76×` faster fused Triton SRAM decode |

**Companion Hugging Face Assets:**
- **Frozen Donor Engram & 8K Over-Tokenizer:** [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k)
- **Orbax TPU Training Checkpoints & Logs (`post_loop` & `control_pre_attn`):** [`YichengXia/loom-yam-v4-tpu-v6e`](https://huggingface.co/YichengXia/loom-yam-v4-tpu-v6e)
- **16K Pretokenized Smoke Dataset:** [`YichengXia/loom-yam-v4-data`](https://huggingface.co/datasets/YichengXia/loom-yam-v4-data)

---

## Loom-YAM v4 Architecture Overview

Loom-YAM v4 replaces the earlier v1/v2 Tensor Product Attention (TPA) and Tensorized Engram (TN-gram) prototypes with a cleaner, compiler-friendly **Pure Post-Loop Global MQA + Per-Layer Gated Value Embedding** design (`ablation_8k_k3`: `59.78M` trainable / `E51M` VRAM / `A86M` active FLOP-equivalent params; `small_100m`: `~100M` scale):

1. **Chunkwise-Recurrent Dual-Stream Loom Trunk (`W = 256`, Weight-Tied `K = 3` / `K = 4` Looping)**
   - Maintains LoomFormer's dual state per token: a control vector `x ∈ ℝ^{d_model}` (`512`) and a compact matrix memory `M ∈ ℝ^{d_k × 128}` (`d_k = 16`, `4× d_model`), updated with **FP32 depth-scaled sandwich residuals** and **BF16 `M`-stream carry** across `W = 256` chunks with exact 4-point `<EOS>` document isolation.
   - `ablation_8k_k3` executes `Prologue B0 → ExternalEngram@L02 → (B1, B2) × K=3` (`3` physical / `7` executed trunk blocks) followed by a `3`-layer shared-KV YOCO Coda (`10` effective blocks total).

2. **Hybrid Mamba-3 MIMO + Sinkless Joint-Softmax Attention**
   - Every trunk block pairs a **Mamba-3 MIMO** state-space mixer (`R = 4`, `N = 64`, `P = 128`, sub-chunk `C = 64` for TPU MXU alignment; exponential-trapezoidal discretization + complex RoPE state + `mamba3_outproj_norm`) with **Sinkless Joint-Softmax Attention**.
   - Attention jointly attends over strictly disjoint **Local SWA-256** (`2` KV heads, `d_h = 128`, 4-tap causal KV convs) and **Global Cross-Chunk MQA** (`1` KV head, `s < chunk_start`) with **Partial RoPE (25% RoPE / 75% NoPE)**, QK-Norm, and one-sided **ReLU XSA+**.
   - **Zero Attention Sinks:** Based on our Kaggle [`lse-sink-test`](docs/loom_yam_v4_plan.md#2-locked-in-v4-simplification-remove-attn_sink-totally) diagnostic probe showing Loom's gated output bypass naturally eliminates BOS sinks (`<0.9%` peak doc-start mass across all 88 head-layers), v4 removes learned `attn_sink` entirely—unlocking drop-in standard Pallas Splash Attention / FlashAttention / SDPA.

3. **Pure Post-Loop Global MQA + Scan-Compiled YOCO Coda (`2.0 KiB/tok` BF16 / `1.0 KiB/tok` FP8)**
   - All `4` global MQA groups (`g0..g2` for trunk blocks `B0..B2`; `g3` shared across all `3` YOCO Coda layers) are written **once at the post-loop trunk exit** (`kv_write_after_exec_blocks = (6, 6, 6, 6)`).
   - Eliminating internal trunk KV tap buffers + `nn.vmap/lax.scan` Coda compilation cuts the StableHLO graph by **`2.9×`** (`94K → 32K` lines) and requires only **`16 MiB` of Global KV cache at `8,192` tokens** (`11.2×` smaller than `SmolLM2-135M`).

4. **Per-Layer Gated Value Embeddings (Shared Across `V_loc` & `V_glob`)**
   - Each KV group owns a sparse lookup table `E_val[g] ∈ ℝ^{V_out × 128}` modulated by a tiny input-dependent per-head gate $g_{\text{ve}} = 2\sigma(W_{\text{ve}}(x_n)) \in (0, 2)$ and added right before the 4-tap `conv_v`.
   - Solves the key/value tension of deep post-loop KV writing: **Keys `K`** carry deep post-loop semantics while **Values `V`** retain crisp lexical token identity—at **0 extra KV cache bytes** and **0 extra matmul FLOPs**.

5. **Native YaRN + `mscale` Long-Context Extrapolation**
   - Built directly into both JAX ([`yam/nn_ops.py`](yam/nn_ops.py), [`yam/loom_v4.py`](yam/loom_v4.py)) and PyTorch ([`release/loom_yam_v4/modeling_loom_yam_v4.py`](release/loom_yam_v4/modeling_loom_yam_v4.py)) with backward-compatible default `rope_yarn_factor = 1.0`.
   - Scales `2,048` native context to `4,096 / 8,192+` zero-shot via YaRN frequency interpolation ($\beta_{\text{fast}} = 32, \beta_{\text{slow}} = 1$) and temperature compensation $\sqrt{1/t} = 0.1\ln s + 1$ across all 4 RoPE sites and Trunk/Coda softmax scales.

6. **8K Over-Tokenizer + Disk-Backed (`mmap`) Qwen4 NF4 External Engram (`N20B`)**
   - Uses a lossless transitive-closed `8,192`-vocab byte-level BPE subset aligned to `Qwen/Qwen4-35B-A3B-FP8` (`248,077` donor vocab) via our two-pass word-chunk-aligned [`OverTokenizer`](yam/over_tokenizer.py).
   - Frozen Layer-2 2/3-gram Engram (`160M × 128`, `NF4_g32`, ~10.13 GiB) + FP16 Donor Embedding (`0.95 GiB`) live in [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k): preloaded into host CPU RAM during TPU training (`0 GiB` HBM) and **disk-backed via `mmap` by default** during local inference (`0 GiB` GPU VRAM, tiny RAM RSS).

---

## Verified Benchmarks (`Loom-YAM-v4-60M` vs. Open Small-LM Baselines)

![KV-Cache Pareto Frontier](release/loom_yam_v4/assets/pareto_kv_frontier.png)

![Long-Context Scaling Curves](release/loom_yam_v4/assets/longctx_scaling_curves.png)

### 1. Long-Context Recall Up to `8,192` Tokens (Zero Truncation, Native Long-Context Mode)

All models evaluated on identical deterministic prompts (`seed=2026`): `Loom-YAM-v4-60M` & `v3` use dynamic **YaRN+`mscale`** (`2K→8K`), `SmolLM2-135M` uses native `8K` RoPE, `RWKV7` & `Mamba2` use native recurrent state, and `JugnuLM` & `Supra` use HF YaRN+`mscale`.

| Model | Global KV (BF16) | Train Tok | NIAH 3900w (MC/EM) | Max Tested Tok | MQAR-256 (MC/EM) | **Copy-512 BPB↓ (W%)** | **Copy-1024 BPB↓ (W%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Loom-YAM-v4-60M`** *(YaRN+mscale)* | **`2.0 KiB/tok`** | **1.2B** | **100 / 100** | **`7,958`** | **70.0 / 26.7** *(2nd)* | **0.015 (88%)** | **0.013 (89%)** |
| `Chunkwise-Recurrent-76M` *(v3, no VE)* | `3.0 KiB/tok` | 164M | **100 / 100** | `6,171` | 50.0 / 23.3 | 0.241 (57%) | 0.294 (48%) |
| `SmolLM2-135M` *(native 8K)* | `22.5 KiB/tok` *(11.2×)* | 2T *(1667×)* | **100 / 100** | `4,673` | **90.0 / 40.0** | 0.288 (56%) | 0.443 (27%) |
| `RWKV7-Goose-0.1B` *(RNN)* | `0 B/tok` | 1T *(833×)* | **100 / 100** | `5,003` | 60.0 / 10.0 | 0.677 (8%) | 1.048 (4%) |
| `Mamba2-130M-HF` *(SSM)* | `0 B/tok` | 300B *(250×)* | 100 / 86.7 | `5,003` | 56.7 / 10.0 | 0.676 (21%) | 1.233 (12%) |
| `JugnuLM-110M-R2plus` *(YaRN ×4)* | `17.3 KiB/tok` *(8.6×)* | 25B *(21×)* | **100 / 100** | `4,673` | 56.7 / 20.0 | 0.989 (22%) | 1.250 (34%) |
| `Supra-50M-Base` *(YaRN ×8)* | `~12 KiB/tok` *(6×)* | 20B *(17×)* | 100 / 20.0 | `4,936` | 26.7 / 10.0 | 1.246 (6%) | 1.501 (5%) |

### 2. Paired `post_loop` vs. `control_pre_attn` A/B Ablation (`4,600` Steps = `1.206B` Tokens)

FLOPs- and parameter-matched (`59.78M` params, identical init & `ablation_8k_k3` config) comparison of **Pure Post-Loop Global MQA** (`kv_write_after_exec_blocks=(6,6,6,6), kv_write_point="post_block"`) vs. **First-Use Pre-Attn Global MQA** (`(0,1,2,6), "pre_attn"`) evaluated on the fixed held-out 8K validation split (`262,144` tokens; full logs & Orbax checkpoints in [`YichengXia/loom-yam-v4-tpu-v6e`](https://huggingface.co/YichengXia/loom-yam-v4-tpu-v6e)):

| Step | Tokens | `post_loop` Val Loss | `control_pre_attn` Val Loss | Δ (`Post − Ctrl`) | Segment |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `500` | `131.1M` | **`2.82745`** | `2.84501` | **`-17.56` mnats** | Identical stream (TPU v6e-1) |
| `1,000` | `262.1M` | **`2.54728`** | `2.55375` | **`-6.47` mnats** | Identical stream (TPU v6e-1) |
| `2,000` | `524.3M` | **`2.40035`** | `2.40627` | **`-5.92` mnats** | Identical stream (TPU v6e-1) |
| **`3,000`** | **`786.4M`** | **`2.32707`** | `2.33524` | **`-8.17` mnats** | **Strictly identical stream (`12/12` wins)** |
| `4,000` | `1,048.6M` | **`2.29042`** | `2.29635` | `-5.93` mnats | Post-resume tail\* |
| `4,500` | `1,179.6M` | **`2.22977`** | `2.24113` | `-11.36` mnats | WSD cooldown\* |
| **`4,600`** | **`1,205.9M`** | **`2.22101`** | `2.23296` | **`-11.95` mnats** | **Final (`19/19` wins; PPL `9.217` vs `9.327`)** |

> \* `post_loop` also ran `+1.16%` faster on TPU v6e-1 (`38,409` vs `37,970 tok/s`) by eliminating mid-block KV tap buffers. Note that `control_pre_attn` resumed after step `3,000`/`3,100` (with a live HF stream reset), whereas steps `1–3,000` (`786.4M` tokens) are 100% identical-stream and already show `12/12` wins (`-8.17` mnats at step `3,000`).

### 3. Causal Value-Embedding Attribution (`v3` No-VE vs. `v4` VE Knockout)

To isolate how much of `Loom-YAM-v4`'s verbatim copy advantage comes from the base chunkwise-recurrent Loom architecture vs. v4's Per-Layer Gated Value Embeddings ([`scripts/eval_v3_and_ve_ablation.py`](scripts/eval_v3_and_ve_ablation.py)):

| Configuration | Copy-64 BPB↓ (W%) | Copy-256 BPB↓ (W%) | Copy-1024 BPB↓ (W%) | NIAH 3900w EM | Mechanism Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Loom-YAM-v4-60M` (Full)** | **0.042 (81%)** | **0.022 (91%)** | **0.013 (89%)** | **100.0%** | Full baseline (`g0..g2` Trunk VE + `g3` Coda VE) |
| **`Loom-YAM-v4-60M` (`VE_CODA_OFF`)** | 0.043 (81%) | 0.023 (91%) | **0.013 (89%)** | **100.0%** | **Zero drop** — verbatim copy circuit lives in looped Trunk VE (`g0..g2`), not Coda (`g3`) |
| **`Loom-YAM-v4-60M` (`VE_ALL_OFF`)** | 0.379 (23%) | 0.390 (33%) | 0.500 (24%) | **100.0%** | Copy degrades `38×` while NIAH stays `100%` — NIAH uses base NoPE+YaRN attention |
| `Chunkwise-Recurrent-76M` *(v3, trained w/o VE, 164M tok)* | 0.108 (70%) | 0.175 (65%) | 0.294 (48%) | **100.0%** | Base Loom-YAM alone already beats 2T `SmolLM2-135M` (`0.443 / 27%`) on Copy-1024; Trunk VE multiplies it `22.6×` further |

### 4. General LM Benchmarks (`lm-evaluation-harness` + Post-Cutoff Fresh arXiv BPB)

![General LM Token Efficiency](release/loom_yam_v4/assets/token_efficiency_general.png)

| Model | Params (VRAM) | Train Tok | Fresh arXiv BPB ↓ | HellaSwag | PIQA | ARC-E | ARC-C | WinoGrande | **LAMBADA** | **SciQ** | BLiMP | **Avg-8** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RWKV7-Goose-0.1B` | 191M (E90M) | 1T | 1.1446 | 41.85 | 66.59 | 54.67 | 28.50 | 52.33 | 49.85 | 80.60 | 82.75 | 57.14 |
| `SmolLM2-135M` | 135M (E106M) | 2T | 1.1385 | 43.08 | 68.44 | 58.59 | 29.61 | 52.72 | 42.85 | 78.20 | 79.10 | 56.57 |
| `JugnuLM-110M-R2plus` | 110M (E81M) | 25B | 1.1990 | 36.74 | 65.23 | 48.06 | 26.88 | 51.30 | 33.69 | 72.80 | 81.44 | 52.02 |
| `Mamba2-130M-HF` | 129M (E90M) | 300B | 1.1450 | 35.27 | 63.98 | 42.05 | 24.15 | 52.57 | 43.97 | 71.00 | 83.19 | 52.02 |
| `Supra-50M-Base` | 52M | 20B | 1.2929 | 31.80 | 62.24 | 46.09 | 25.00 | 51.38 | 25.93 | 68.10 | 76.50 | 48.38 |
| **`Loom-YAM-v4-60M`** | **60M (E51M / A86M)** | **1.2B** | **1.2911** | 29.65 | 58.43 | 38.64 | 22.44 | 50.83 | **34.68** | **72.80** | 76.06 | **47.94** |

### 5. Standalone PyTorch Runtime Verification & Numerical Parity

- **JAX ↔ PyTorch FP32 Prefill Parity** (`T=512`, crossing `W=256`): `max_abs = 2.86e-5` (`mean_abs = 2.45e-6`)
- **JAX ↔ PyTorch YaRN + `mscale` Parity** (`s=2.0 → 4096`): `max_abs = 3.24e-5`
- **Parallel Prefill ↔ O(1) Streaming Decode Parity** (`t=252..267` across `W=256`): `max_abs = 1.72e-5`
- **BF16 `model.safetensors` (`114.3 MiB`) Top-1 Token Agreement vs. FP32:** `99.61%`
- **Real Local Runtime (Disk `mmap` Engram):** CPU FP32 `0 MiB` VRAM (`2.0 KiB/tok` KV); Tesla T4 BF16 `106.3 tok/s` prefill / `8.0 tok/s` O(1) decode at **`670.8 MiB` peak VRAM**.

---

## Quickstart

### 1. Run `Loom-YAM-v4-60M` Locally in Pure PyTorch (CPU / CUDA / MPS — Zero JAX)

```bash
cd release/loom_yam_v4
pip install -r requirements.txt

# Downloads model.safetensors (~120 MB) & demand-pages qwen4-donor-8k via mmap (0 GiB VRAM)
python generate.py --prompt "The capital of France is" --max-new-tokens 96 --device auto

# Zero-shot 8K context with YaRN + mscale
python generate.py --prompt "Document: ... Question: ... Answer:" --max-context 8192 --device cuda --dtype bfloat16
```

```python
from release.loom_yam_v4.donor_runtime import DiskDonorRuntime
from release.loom_yam_v4.modeling_loom_yam_v4 import LoomYAMv4ForCausalLM

model = LoomYAMv4ForCausalLM.from_pretrained("YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B", device="auto", dtype="auto")
donor = DiskDonorRuntime.from_pretrained("YichengXia/qwen4-donor-8k", preload_to_ram=False)

text, stats = model.generate("The vault passkey for sector Beta is", donor=donor, max_new_tokens=64, max_context=4096)
print(text, stats)
```

### 2. Train, Verify, or Benchmark Loom-YAM v4 on TPU (`JAX/Flax`)

```bash
# Kernel verification (Splash vs. Naive parity for post_loop & control_pre_attn)
PYTHONPATH=. python scripts/colab_v4_train_tpu_v6e.py --action test

# Train Loom-YAM v4 (ablation_8k_k3, 4,600 steps = 1.206B tok, live 8K OverTokenizer + Qwen4 NF4 Engram)
PYTHONPATH=. python scripts/colab_v4_train_tpu_v6e.py \
  --action train --preset ablation_8k_k3 --mode post_loop \
  --use-donor --donor-hf-repo YichengXia/qwen4-donor-8k \
  --batch-per-dev 8 --grad-accum 16 --total-steps 4600

# Export Orbax checkpoint to standalone PyTorch safetensors & run parity suite
PYTHONPATH=. python scripts/export_and_verify_release.py
```

### 3. Run Unit Test Suite

```bash
pytest -v
```

---

## Repository Layout

### Flagship Loom-YAM v4 & Standalone PyTorch Release
- `yam/loom_v4.py` — **Loom-YAM v4** JAX/Flax model, Sinkless Joint-Softmax Pallas Splash & Naive attention, Per-Layer Gated VE, Pure Post-Loop MQA, scan-compiled YOCO Coda, YaRN+`mscale`, and ZeRO-1 `shard_map` trainer
- `yam/mamba3.py` — Pure-JAX **Mamba-3 MIMO** mixer (exponential-trapezoidal SSD, complex RoPE state, TPU MXU-aligned `C=64` subchunks, O(1) decode)
- `yam/nn_ops.py` — `RMSNorm`, Partial RoPE + **YaRN (`mscale`)**, XLA-unrolled 4-tap causal convs, `block_attn_res`
- `yam/over_tokenizer.py` — Two-pass word-chunk-aligned `OverTokenizer`, lossless `8k`/`16k` Qwen4 BPE pruning, causal stream state, and Qwen4 PLE/Engram hashing
- `yam/donor_host.py` — `DonorArtifactBundle`, multi-threaded `NF4_g32` Engram gather, `LoomDonorPrefetchLoader`, and SVD `lm_head` warm-start
- `yam/checkpoint.py`, `yam/optim.py`, `yam/data.py`, `yam/config.py` — Orbax OCDBT checkpointing & auto-resume, batched Muon + AdamW WSD optimizer, and unified HF/Kaggle streaming mixer
- `release/loom_yam_v4/` — Standalone **pure-PyTorch** CPU/CUDA/MPS runtime (`modeling_loom_yam_v4.py`, `donor_runtime.py`, `over_tokenizer.py`, `generate.py`, `config.json`, `requirements.txt`, `README.md`, and release benchmark charts in `assets/`)

### Training, Evaluation & Export Scripts + Kaggle Notebooks
- `scripts/colab_v4_train_tpu_v6e.py` — Unified v4 TPU verifier, MFU benchmarker, live-streaming trainer, and HF checkpoint syncer
- `scripts/colab_v4_prepare_donor_8k.py`, `scripts/colab_v4_cpu_prep.py`, `scripts/colab_v4_tpu_retry.py` — Donor bundle builder (`qwen4-donor-8k`), pretokenizer, and Colab TPU allocator
- `scripts/export_and_verify_release.py`, `scripts/make_release_charts.py` — Orbax → BF16 `safetensors` exporter, JAX↔PyTorch parity verifier, and 300-DPI chart generator
- `scripts/eval_v3_and_ve_ablation.py` — v3 (No-VE) & v4 Causal VE-knockout attribution evaluator
- `scripts/build_*_notebook.py` & `notebooks/` — Self-contained Kaggle TPU v5e-8 & GPU `T4×2` notebooks for v4 training/resume (`yam_loom_v4_train_kaggle_tpu_v5e8.ipynb`, `yam_ctrl_resume_kaggle_tpu_v5e8.ipynb`), general LM evals (`yam_loom_v4_eval_kaggle_t4x2.ipynb`, `yam_baselines_eval_kaggle_t4x2.ipynb`), 2K/8K recall suites (`yam_recall_niah_copy_kaggle_t4x2.ipynb`, `yam_longctx_recall_kaggle_t4x2.ipynb`), and VE attribution (`yam_v3_ve_ablation_kaggle_t4x2.ipynb`)

### Design Docs & Series Evolution (v1 → v5)
- `docs/loom_yam_v5_plan.md` — **Loom-YAM v5** roadmap (per-128 slot `M` RMSNorm, native CUDA Flash/Triton parity, Pure MQA `1+1`, staged chunk-shrinking)
- `docs/loom_yam_v4_plan.md` — **Loom-YAM v4** design rationale (Per-Layer Gated VE + `lse-sink-test` removal of `attn_sink`)
- `docs/loom_yam_v3_plan.md` & `docs/loom_yam_v2_brainstorm.md` — Historical v2/v3 design notes
- `experiments/` — Logged ablation runs (`mtp_ab_small_150m_20261201/`, `loom_v2_loop2_96m_20261206/`, `mimo_loom_t4/`)
- **Legacy v1–v3 JAX Modules** (retained for reproducibility & unit tests):
  - `yam/model.py`, `yam/tpa_kv.py`, `yam/tn_gram.py`, `yam/attention.py`, `yam/train.py` — **YAM v1** prototype (Chunk-128 Recurrent Hybrid Mamba-3 + Unified **TPA-KV** + Block AttnRes + Tensorized Engram **TN-gram** + Soft-MTP/KVShare)
  - `yam/loom_v2.py` — **Loom-YAM v2** prototype (LoomFormer dual-stream `M` + TPA Global KV + Qwen4 External Engram)
  - `yam/loom_v3.py` — **Loom-YAM v3** prototype (6-group Global MQA + LSE Attention Sink + YOCO Coda, ported to native PyTorch/CUDA + Triton in [`Chunkwise_Recurrent_Transformer`](https://github.com/xiayicheng3-code/Chunkwise_Recurrent_Transformer))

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
- **Mixture-of-Loops Transformer (MoLT):** Lianghui Zhu, Shijie Wang, Xinggang Wang, et al., *"Mixture-of-Loops Transformer"*, 2026 ([arXiv:2611.34923](https://arxiv.org/abs/2611.34923))
- **TALA (Token-Anchored Latent Attention):** Dehong Zheng, Tong Zhu, Yunkai Chai, et al., *"Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents"*, 2026 ([arXiv:2611.39694](https://arxiv.org/abs/2611.39694))
- **MiMiMo (Scaling Looped Language Models):** Xiaomi MiMo Team, *"Scaling Looped Language Models: Regularization and Efficiency in Depth"*, 2026 ([arXiv:2612.13385](https://arxiv.org/abs/2612.13385))
- **GLM-5.2 (MTP KVShare):** Z.ai, *"GLM-5.2: Built for Long-Horizon Tasks"* ([blog](https://z.ai/blog/glm-5.2))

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
