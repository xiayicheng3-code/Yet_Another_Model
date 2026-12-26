# Edge MIMO-FFN + Control-less Loom T4×2 Ablation (`31.0M` / `1.0B` tokens)

Standalone public demo repo: [xiayicheng3-code/controlless-loom](https://github.com/xiayicheng3-code/controlless-loom)

![3-Arm Comparison](comparison_3arm.svg)

| Mode | Params | Residual Width | `d_ff` | FFN `MWrite` | `GFLOP/tok` | 2×T4 Time | Final Train | **Final Val Loss** | Δ vs. `baseline` | Final `cos(u₀, u₁)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 30,989,328 | `1152` (`384+8×96`) | 1328 | `4/8` | `0.2190` | 4.88h | 2.6911 | `3.1072` | — | — |
| `controlless_k1` | 30,979,492 | `1152` (`12×96`) | 1624 | `6/12` | `0.2189` | 5.27h | 2.6835 | **`3.0983`** | **`-0.0089`** | — |
| `mimo_k2` | 31,001,788 | `1152` (`12×96`) | 1616 | `12/12` | `0.3754` | 7.67h | **2.6518** | **`3.0772`** | **`-0.0301`** | **`0.0729`** |

- Runner script: [`scripts/exp_mimo_loom_t4.py`](../../scripts/exp_mimo_loom_t4.py)
- Single-arm Kaggle T4×2 DDP stager: [`scripts/submit_mimo_loom_kaggle.py`](../../scripts/submit_mimo_loom_kaggle.py)
- T4 kernel microbenchmark (`V0_planB_default` won at 23.1K tok/s/GPU): [`bench_mimo_k2_results.json`](bench_mimo_k2_results.json)
- Tests: [`tests/test_exp_mimo_loom_t4.py`](../../tests/test_exp_mimo_loom_t4.py) (10/10 passed)
