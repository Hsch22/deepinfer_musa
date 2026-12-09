# First-Principles MP31 (`MTT S5000`) Inference Playbook & Hardware Lessons

Every optimization in `deepinfer_musa` was derived from hardware profiling, negative controls, and live root-cause analysis on **Moore Threads MTT S5000 (`mp_31`, 60 MPs, 80 GiB HBM3e, 1.6 TB/s, 8×400G RoCEv2)**. This document summarizes the transferable engineering lessons for anyone deploying MXFP4 MoE or PD-disaggregated models on domestic GPUs.

---

## Lesson 1: Unlocking Native MP31 TCE `FP4 × FP8` via Lossless E8M0 Row Factorization

**Problem**: On MTT S5000, calling `musa_fused_moe_gemv` per token accounts for **60.2%** of a `bs=8` decode step (`353.4 ms`), while naive Triton `E2M1 -> BF16` dequantization in Prefill wastes HBM bandwidth materializing BF16 weights every step. Meanwhile, directly feeding raw OCP MXFP4 `UE8M0` scales into `mate.gemm.{masked,ragged}_moe_gemm_mixed_dtype(..., mixed_dtype="fp4fp8", backend="mubin")` produces severe accuracy degradation when block exponents fall below `122`.

**Root Cause**: MP31's hardware `e4m3e2m1` TCE instruction internally converts `E2M1 × residual_e8m0` into `FP8 E4M3` before tensor-core MMA. That internal conversion is lossless **only** inside the exponent window **`[122, 133]`** (`span <= 11`). Real MXFP4 checkpoints sit globally below `122` (DeepSeek-V4.1-Flash: `[118, 124]`, max row span `<= 4`; Amazon-FMR/Ergo: `[97, 126]`, max row span `<= 11` across 15.7M rows), yet satisfy `row_max - row_min <= 11`.

**Solution (`deepinfer_musa.quant.factor_e8m0_scales`)**: Factor each output row once at load time:
- `shift = 133 - row_max`
- `residual_e8m0 = clamp(scale_e8m0 + shift, 122, 133)`
- `epilogue_fp32 = 2 ** (-shift)`

**Empirical Result**: `cos = 0.999018` (`finite=True`, MUSA Graph bit-exact `max_abs_diff = 0.0`), **2.91×–29.51×** Decode speedup (`T=6..96`), **1.64×–2.24×** Prefill speedup (`T=2048..8192`) with zero offline weight repacking.

---

## Lesson 2: FP8 E4M3FN `0x7F` NaN Guard on Dynamic Activation Quantization

In FP8 `E4M3FN`, the maximum finite value is `448.0` and bit pattern `0x7F` encodes **NaN**. Computing `scale = absmax / 448.0` leaves zero rounding margin for FP32->FP8 round-to-nearest overflow. Scaling by **`FP8_E4M3_SAFE_MAX = 440.0`** and clamping `x / scale` to **`[-448.0, 448.0]`** eliminates NaN bursts completely with negligible dynamic-range loss (`< 1.8%`).

---

## Lesson 3: Why `MUSA_USERQ=1` Deadlocks Multi-Stream Prefill (and `MUSA_USERQ=auto` Fixes It)

**Symptom**: Under long-context Prefill with HiCache async backup + Mooncake RoCE GDR, all 8 ranks occasionally froze: `py-spy --native` showed every rank stuck in Layer 0's first DtoH sync (`mudnnNonzero -> muMemcpyDtoHAsync_v2 -> sched_yield`), with 7 GPUs spinning at 100% and 1 GPU idle at 0%.

**Root Cause**: Four concurrent attention preparation streams fanning out `record_event`/`wait_event`, combined with HiCache D2H backup streams and Mooncake GDR under `MUSA_USERQ=1`, triggered a driver user-queue synchronization deadlock.

**Fix (`resolve_musa_userq`)**: Disable `MUSA_USERQ` on **Prefill** workers (`0`) while retaining `MUSA_USERQ=1` on **Decode** workers (`1`). Verified zero hangs across full `O3b` + `O4` 1P:1D and 1P:2D suites.

---

## Lesson 4: Negative Control (`O1c`) — Why Aggressive Chunked Prefill + LPM Hurts S5000

A common NVIDIA-era heuristic (`--chunked-prefill-size 2048 --schedule-policy lpm`) was tested as explicit negative control **`O1c`** on MTT S5000:
- `S2 c=8` TTFT P50 regressed `5,695 → 8,196 ms` (**-30.5%**), ITL max regressed `3,285 → 9,643 ms` (**-66%**), Agg TPS dropped `40.65 → 34.65 tok/s` (**-14.8%**).
- `S4 16K×4` Wall Time regressed `37.7 → 48.2 s` (**-21.9%**).

**Takeaway**: On S5000, splitting 16K prefills into tiny 2K chunks multiplies MoE/Triton kernel launches and causes head-of-line stalls. Use **PD disaggregation over Mooncake RoCEv2** (284–295 GB/s aggregate 8-rail) instead of aggressive co-located chunking.

---

## Lesson 5: Eliminating Hidden Single-MP Fallbacks (`O3b` P0 Flags) & SWA Bounded Replay

Hardware profiling of `bs=8` steps revealed two hidden compute sinks outside MoE:
1. **MHC Single-MP FP32 SGEMM fallback** (`25.1%` / `147.5 ms` of a step) → eliminated via `SGLANG_OPT_MUSA_MHC_MIX_DOT=1` + `SGLANG_MUSA_MHC_COMBINE_NORM=1`.
2. **Dense FP8 Linear & SWA full-context Prefill waste** → eliminated via `SGLANG_MUSA_FP8_LINEAR_OPT=1`, `MATE_{DECODE,DENSE}_BLOCK128=1`, and `--enable-decoder-swa-bounded-replay` (skipping non-tail tokens on SWA layers during Prefill, cutting >64K Cold R1 TTFT from `2,976 → 2,290 ms`).

---

## Lesson 6: Host CPU Contention & Anti-Reward-Hacking Evaluation

1. **Engram Host-Table Sensitivity**: Models using pinned host-DRAM embedding/Engram tables (e.g., DeepSeek-V4.1-Flash) are sensitive to host CPU saturation. Co-located CPU-heavy workloads (`load avg > 150`) degraded Decode step time from `45.9 ms` to `80.8 ms` even when GPUs were 100% dedicated. Always monitor host CPU load and pin NUMA-shared Engram tables (`SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=numa_shared`).
2. **Frozen Judge (`FrozenJudge`)**: Lock your benchmark script (`chmod 444`, SHA-256 recorded in every JSON artifact) and enforce Gate 1 deterministic text + vision checks alongside S1–S4 serving metrics so speedups can never mask silent accuracy or thinking-loop regressions.
