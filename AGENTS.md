# Workspace Agent Rules (`Yet_Another_Model`)

## 1. Checkpointing Under WSD Learning-Rate Schedules
- **WSD Runs Only (Warmup-Stable-Decay):** Whenever training uses a WSD schedule, **always save two persistent checkpoints**:
  1. **`pre_decay.pt`** — saved at the exact final stable-plateau step immediately before LR decay begins (enabling zero-reheat continuation or alternative decay/upcycling branches).
  2. **`latest.pt` (final)** — saved after decay completes at the end of the run.
- **Other LR Schedules:** This dual-checkpoint rule applies **only to WSD**; for cosine, linear, or other learning-rate schedules, checkpoint strategy remains open to discussion per experiment.

## 2. Benchmarking & Compute Discipline
- **Qualcomm AI Hub:** Default to a **single target device** (e.g., `Samsung Galaxy S26 Ultra`) and minimal targeted precisions rather than multi-device sweeps, to be respectful of shared device-farm queues. Always use **100% full-entropy incompressible weights** (never tiled/low-entropy blocks) and verify realistic DRAM bandwidth physics to avoid Hexagon HTP weight-compression or VTCM-caching artifacts.
- **Kaggle Scheduling:** Submit at most **one GPU job at a time** sequentially, and never cancel, overwrite, or modify unrelated TPU jobs or TPU scripts.

## 3. Public Documentation & Ethics
- Never publish or cite unpublished third-party remarks or internal results in any `README.md`, documentation, or commit unless explicitly instructed by the user.
