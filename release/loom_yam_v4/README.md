---
license: apache-2.0
language:
- en
library_name: custom
tags:
- loom-yam
- hybrid-architecture
- mamba3
- yoco
- yarn
- engram
- low-kv-cache
- pytorch
- text-generation
datasets:
- HuggingFaceFW/finepdfs_edu_100BT-shuffled
- karpathy/climbmix-400b-shuffle
- common-pile/stackv2_edu_filtered
- HuggingFaceTB/finemath
- common-pile/project_gutenberg_filtered
---

# Loom-YAM-v4-60M-E51M-A86M-N20B

**Loom-YAM v4** is a compact, low-VRAM **Chunkwise-Recurrent Hybrid Transformer** combining a weight-tied looped **Mamba-3 MIMO + Sinkless Joint-Softmax Attention** Trunk, **Per-Layer Gated Value Embeddings**, a shared-KV **YOCO Global Cross-Attention Coda**, **Partial RoPE (25% RoPE / 75% NoPE) + YaRN (`mscale`)**, and a **disk-backed (`mmap`) NF4 External Engram** table (`0 GiB` GPU VRAM, tiny RAM footprint).

Trained on only **1.2B tokens** (`4,600` steps on a single TPU v6e-1), it achieves **100% 0-shot NIAH Passkey Retrieval out to `7,958` tokens (`4×` YaRN extrapolation)** and establishes a new **low-VRAM KV-cache Pareto frontier** for exact long-range verbatim recall (`Copy-1024 BPB = 0.013`, **34× lower than 2T-token SmolLM2-135M** at **11.2× smaller KV cache**, and **81×–95× lower than 1T-token RWKV7-0.1B / 300B-token Mamba2-130M**).


- **Source Code (JAX/TPU Training & PyTorch Runtime):** [`xiayicheng3-code/Yet_Another_Model`](https://github.com/xiayicheng3-code/Yet_Another_Model)
- **External Disk-Backed Engram Asset:** [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k)
- **Training Checkpoints (Orbax TPU v6e):** [`YichengXia/loom-yam-v4-tpu-v6e`](https://huggingface.co/YichengXia/loom-yam-v4-tpu-v6e)
- **Sibling Projects:** [`Chunkwise_Recurrent_Transformer`](https://github.com/xiayicheng3-code/Chunkwise_Recurrent_Transformer) ([`HF 76M v3`](https://huggingface.co/YichengXia/Chunkwise-Recurrent-Transformer-76M-E68M-A103M-N20B)) | [`LoomPythia-2.8B-Splice`](https://github.com/xiayicheng3-code/LoomPythia-2.8B-Splice) ([`HF 2.8B`](https://huggingface.co/YichengXia/LoomPythia-2.8B-Splice))

---

## Naming & Architecture Spec (`60M-E51M-A86M-N20B`)

| Metric | Value | Definition |
| :--- | :---: | :--- |
| **Total On-Device Trainable (`60M`)** | **`59.78M`** | All trainable parameters stored in `model.safetensors` (~120 MB BF16) |
| **Effective VRAM-Resident Compute (`E51M`)** | **`51.39M`** | Trunk + Coda + `lm_head` parameters active in VRAM (excluding O(1) lookup tables) |
| **Active Compute per Token (`A86M`)** | **`85.86M`** | Effective FLOP-equivalent parameters per token across `K = 3` looped Trunk blocks (`7` exec blocks + `3` YOCO Coda layers) |
| **External Disk-Backed Engram (`N20B`)** | **`20.48B`** | Frozen Qwen4-derived NF4_G32 2/3-gram Engram table (~10.1 GiB) + FP16 Donor Embedding (`508.6M`, ~0.95 GiB), **disk-backed via `mmap` by default** (`0 GiB` GPU VRAM, demand-paged from SSD with tiny RAM RSS; optional `--preload-donor` for RAM pinning) via [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k) |
| **Global KV Cache Footprint** | **`2.0 KiB/tok`** *(BF16)* / **`1.0 KiB/tok`** *(FP8)* | `4` shared Global MQA (`n_kv_heads = 1`, `d_h = 128`) groups (`16 MiB` total at `8,192` tokens!) + fixed O(1) SWA-256 & Mamba-3 states |
| **Default Long-Context Mode** | **YaRN + `mscale`** | `2,048` native → `4,096 / 8,192+` zero-shot extrapolation ($\sqrt{1/t} = 0.1\ln s + 1$, $\beta_{\text{fast}}=32, \beta_{\text{slow}}=1$) |
| **Vocabulary** | **`8,192`** | Lossless byte-level Qwen4-aligned Over-Tokenizer |
| **Pretraining Budget** | **`1.206B` tokens** | `4,600` steps × `262,144` tok/step (FinePDFs-Edu 30%, ClimbMix 25%, Stack-v2-Edu 25%, FineMath-4+ 15%, Gutenberg 5%) |

---

## Low-VRAM KV-Cache Pareto Frontier & Long-Context Benchmarks (Up to `8,192` Tokens)

![KV-Cache Pareto Frontier](assets/pareto_kv_frontier.png)

![Long-Context Scaling Curves](assets/longctx_scaling_curves.png)

Every baseline below was evaluated on **identical deterministic prompts (`seed=2026`, zero truncation up to `8,192` tokens)** in its native/default long-context mode:
- **Loom-YAM-v4-60M**: Dynamic **YaRN + `mscale`** (`2K → 4K/8K`)
- **SmolLM2-135M**: Native `8,192` RoPE ($\theta=100{,}000$)
- **RWKV7-0.1B** & **Mamba2-130M**: Native recurrent state (unlimited context → `8,192`)
- **JugnuLM-110M-R2plus** & **Supra-50M-Base**: HF built-in **YaRN + `mscale`** (`2K→8K` / `1K→8K`)

### 1. Exact Verbatim Copy (Jelassi et al., 2024 — `64 → 1,024` Words, up to `5,204` Tokens)
Reports teacher-forced **Copy BPB (↓)** and **1-word-seeded Greedy 12-word Copy Accuracy % (↑)**:

| Model | KV Cache (BF16) | Train Tok | Copy-64 BPB↓ (W%) | Copy-128 BPB↓ (W%) | Copy-256 BPB↓ (W%) | **Copy-512 BPB↓ (W%)** | **Copy-1024 BPB↓ (W%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Loom-YAM-v4-60M`** *(YaRN+mscale)* | **`2.0 KiB/tok`** (`1.0` FP8) | **1.2B** | 0.042 (81%) | **0.017** (90%) | **0.022** (91%) | **0.015 (88%)** | **0.013 (89%)** |
| `SmolLM2-135M` *(native 8K)* | `22.5 KiB/tok` *(11.2×)* | 2T *(1667×)* | 0.060 (77%) | 0.120 (91%) | 0.196 (100%) | 0.288 (56%) | 0.443 (27%) |
| `RWKV7-Goose-0.1B` *(RNN)* | `0 B/tok` | 1T *(833×)* | 0.049 (99%) | 0.124 (20%) | 0.344 (28%) | 0.677 (8%) | 1.048 (4%) |
| `Mamba2-130M-HF` *(SSM)* | `0 B/tok` | 300B *(250×)* | **0.024 (100%)** | 0.062 (85%) | 0.209 (56%) | 0.676 (21%) | 1.233 (12%) |
| `JugnuLM-110M-R2plus` *(YaRN ×4)* | `17.3 KiB/tok` *(8.6×)* | 25B *(21×)* | 0.220 (74%) | 0.380 (46%) | 0.585 (35%) | 0.989 (22%) | 1.250 (34%) |
| `Supra-50M-Base` *(YaRN ×8)* | `~12 KiB/tok` *(6×)* | 20B *(17×)* | 0.577 (32%) | 0.742 (14%) | 1.012 (22%) | 1.246 (6%) | 1.501 (5%) |

### 2. Multi-Query Associative Recall (`MQAR`: `32 → 256` Random `key => value` Pairs)
Reports **8-way hard in-context distractor MC / Greedy EM %** (random chance = `12.5%`):

| Model | KV Cache | Train Tok | MQAR-32 | MQAR-64 | MQAR-128 | **MQAR-256** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-135M` | `22.5 KiB/tok` | 2T | **96.7 / 63.3** | **86.7 / 53.3** | **86.7 / 36.7** | **90.0 / 40.0** |
| **`Loom-YAM-v4-60M`** | **`2.0 KiB/tok`** | **1.2B** | 53.3 / 23.3 | 43.3 / 26.7 | 56.7 / 23.3 | **70.0 / 26.7** *(2nd overall!)* |
| `RWKV7-Goose-0.1B` | `0 B/tok` | 1T | 86.7 / 43.3 | 73.3 / 36.7 | 60.0 / 10.0 | 60.0 / 10.0 |
| `Mamba2-130M-HF` | `0 B/tok` | 300B | 86.7 / 43.3 | 66.7 / 23.3 | 53.3 / 10.0 | 56.7 / 10.0 |
| `JugnuLM-110M-R2plus` | `17.3 KiB/tok` | 25B | 80.0 / 33.3 | 53.3 / 36.7 | 73.3 / 40.0 | 56.7 / 20.0 |
| `Supra-50M-Base` | `~12 KiB/tok` | 20B | 40.0 / 23.3 | 26.7 / 0.0 | 20.0 / 10.0 | 26.7 / 10.0 |

### 3. Needle-in-a-Haystack (`NIAH`: 0-Shot Passkey Retrieval, 5 Depths `10%–90%`, 0 Truncation)

| Model | Long-Ctx Mode | 500w (MC/EM) | 1000w (MC/EM) | 2000w (MC/EM) | **3900w (MC/EM)** | Max Tested Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Loom-YAM-v4-60M`** | **YaRN + `mscale` (`4×`)** | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | **`7,958`** |
| `SmolLM2-135M` | Native `8K` RoPE | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | `4,673` |
| `RWKV7-Goose-0.1B` | Native RNN | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | `5,003` |
| `JugnuLM-110M-R2plus` | HF YaRN (`4×`) | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | `4,673` |
| `Mamba2-130M-HF` | Native SSM | 100 / 93.3 | **100 / 100** | **100 / 100** | 100 / 86.7 | `5,003` |
| `Supra-50M-Base` | HF YaRN (`8×`) | 100 / 0.0 | 100 / 0.0 | 100 / 0.0 | 100 / 20.0 | `4,936` |

---

## General LM Benchmarks (`lm-evaluation-harness` + Post-Cutoff Fresh arXiv BPB)

![General LM Token Efficiency](assets/token_efficiency_general.png)

| Model | Params (VRAM) | Train Tok | Fresh arXiv BPB ↓ | HellaSwag | PIQA | ARC-E | ARC-C | WinoGrande | **LAMBADA** | **SciQ** | BLiMP | **Avg-8** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RWKV7-Goose-0.1B` | 191M (E90M) | 1T | 1.1446 | 41.85 | 66.59 | 54.67 | 28.50 | 52.33 | 49.85 | 80.60 | 82.75 | 57.14 |
| `SmolLM2-135M` | 135M (E106M) | 2T | 1.1385 | 43.08 | 68.44 | 58.59 | 29.61 | 52.72 | 42.85 | 78.20 | 79.10 | 56.57 |
| `JugnuLM-110M-R2plus` | 110M (E81M) | 25B | 1.1990 | 36.74 | 65.23 | 48.06 | 26.88 | 51.30 | 33.69 | 72.80 | 81.44 | 52.02 |
| `Mamba2-130M-HF` | 129M (E90M) | 300B | 1.1450 | 35.27 | 63.98 | 42.05 | 24.15 | 52.57 | 43.97 | 71.00 | 83.19 | 52.02 |
| `Supra-50M-Base` | 52M | 20B | 1.2929 | 31.80 | 62.24 | 46.09 | 25.00 | 51.38 | 25.93 | 68.10 | 76.50 | 48.38 |
| **`Loom-YAM-v4-60M`** | **60M (E51M / A86M)** | **1.2B** | **1.2911**\* | 29.65 | 58.43 | 38.64 | 22.44 | 50.83 | **34.68** | **72.80** | 76.06 | **47.94** |

> \* Evaluated on the exact same post-cutoff fresh arXiv byte stream (`sha256=c0b49312e6bf1ad9`): with only **1.2B tokens**, Loom-YAM v4 outperforms 20B-token `Supra-50M` (`1.2911` vs `1.2929` BPB), outperforms 25B-token `JugnuLM-110M` on **LAMBADA** (`34.68` vs `33.69`), and ties `JugnuLM-110M` while beating 300B-token `Mamba2-130M` on **SciQ** (`72.80` vs `71.00`).

---

## Quickstart: Standalone Local PyTorch Runtime (CPU, NVIDIA CUDA, & Apple Silicon MPS)

Zero JAX / Flax dependencies! Clone or download this repo and run locally on **CPU**, **CUDA GPU**, or **Apple Silicon MPS** with **disk-backed (`mmap`) Engram streaming by default** (`0 GiB` GPU VRAM and minimal RAM residency, like a true 60M small model):

```bash
git clone https://huggingface.co/YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B
cd Loom-YAM-v4-60M-E51M-A86M-N20B
pip install -r requirements.txt

# Auto-selects CUDA / MPS / CPU, downloads model.safetensors (~120 MB) & demand-pages qwen4-donor-8k from disk (mmap)
python generate.py --prompt "The capital of France is" --max-new-tokens 96 --device auto

# Long-context 8K generation with YaRN + mscale
python generate.py --prompt "Document: ... Question: ... Answer:" --max-context 8192 --device cuda --dtype bfloat16
```

### Python API
```python
from donor_runtime import DiskDonorRuntime
from modeling_loom_yam_v4 import LoomYAMv4ForCausalLM

model = LoomYAMv4ForCausalLM.from_pretrained(
    "YichengXia/Loom-YAM-v4-60M-E51M-A86M-N20B",
    device="auto",   # "cuda", "mps", or "cpu"
    dtype="auto",    # bfloat16 on CUDA, float32 on CPU/MPS
)
# Disk-backed by default (preload_to_ram=False -> 0 GiB VRAM, demand-paged from SSD!)
donor = DiskDonorRuntime.from_pretrained("YichengXia/qwen4-donor-8k", preload_to_ram=False)

text, stats = model.generate(
    "The vault passkey for sector Beta is",
    donor=donor,
    max_new_tokens=64,
    max_context=4096,  # Automatically enables YaRN + mscale (s=2.0)
)
print(text)
print(stats)
```

## Verified Local Runtime Benchmarks & Numerical Parity

- **JAX ↔ PyTorch FP32 Prefill Parity** (`T=512`, crossing chunk `W=256`): `max_abs_diff = 2.86e-05` (`mean_abs = 2.45e-06`)
- **JAX ↔ PyTorch YaRN + `mscale` Parity** (`s=2.0 → 4096`): `max_abs_diff = 3.24e-05`
- **Parallel Prefill ↔ O(1) Streaming Decode Parity** (`t=252..267` across `W=256`): `max_abs_diff = 1.72e-05`
- **BF16 `model.safetensors` (`114.3 MiB`) Top-1 Token Agreement vs FP32**: `99.61%`

| Runtime Device | Precision | Engram Residency | Prefill (`tok/s`) | O(1) Decode (`tok/s`) | Global KV (`KiB/tok`) | Peak GPU VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CPU** | `float32` | Disk (`mmap`) | `16.3` | `7.6` | `2.0` | `0 MiB` |
| **Tesla T4** | `bfloat16` | Disk (`mmap`) | `106.3` | `8.0` | `2.0` | **`670.8 MiB`** |


## Limitations & Responsible Use
- **Base Pretrained Model**: Trained solely on 1.2B tokens of web/educational/code/math text without SFT/RLHF; best used for research, completion, and long-context memory benchmarking.
- **Disk-Backed Engram Asset**: Full accuracy uses the external disk-backed (`mmap`) table [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k) (~11 GiB on SSD, `0 GiB` GPU VRAM, demand-paged on-the-fly with minimal RAM residency; pass `--preload-donor` only if you want to pin it in RAM).
- **License**: Apache 2.0.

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
