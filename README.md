# `deepinfer_musa` — General MXFP4 TCE MoE & PD-Disaggregated Inference Stack for MTT S5000

<p align="center">
  <img src="https://img.shields.io/badge/Hardware-MTT%20S5000%20(mp__31%20%C2%B7%2060%20MPs%20%C2%B7%2080%20GiB)-5B8DB8" alt="MTT S5000">
  <img src="https://img.shields.io/badge/Stack-MUSA%205.2%2B%20%C2%B7%20SGLang%20%C2%B7%20MATE%20%C2%B7%20Mooncake-757DA8" alt="Stack">
  <img src="https://img.shields.io/badge/FP4%C3%97FP8%20TCE-2.91%C3%97--29.51%C3%97%20Decode-A45A78" alt="TCE Speedup">
  <img src="https://img.shields.io/badge/DeepSeek--V4.1--Flash-81.8%20tok%2Fs%20%C2%B7%20187.3%20c%3D8-6E9B82" alt="DSV4.1">
  <img src="https://img.shields.io/badge/License-Apache--2.0-363B40" alt="License">
</p>

**`deepinfer_musa`** is a general, model-agnostic **MXFP4 (`E2M1` + `UE8M0`) Tensor-Core MoE & Prefill-Decode Disaggregated Serving** framework engineered for **Moore Threads MTT S5000 (`mp_31`, 60 MPs, 80 GiB HBM3e, 8×400G RoCEv2)**, validated end-to-end on **DeepSeek-V4.1-Flash** (`476 GB`, `1P:1D` & `1P:2D`, `8–24 GPUs`).

Rather than shipping brittle, checkpoint-specific deployment scripts, `deepinfer_musa` distills every first-principles hardware breakthrough into reusable Python primitives, fail-closed cluster guards, and a SHA-256 frozen serving judge:

- **Layer 1 (`deepinfer_musa.quant`)**: Universal **Lossless E8M0 Row Factorization** (`factor_e8m0_scales`, `audit_e8m0_scales`) mapping arbitrary OCP MXFP4 checkpoints into MP31 TCE's `[122, 133]` lossless hardware exponent window (`span <= 11`, zero offline repacking, zero nibble swizzling) + FP8 `E4M3FN` `0x7F` NaN activation guard (`440.0` / `[-448, 448]`).
- **Layer 2 (`deepinfer_musa.moe`)**: Unified **MP31 TCE `FP4×FP8` MUBIN MoE Runner** (`FP4FP8MubinMoERunner`) supporting **both** gated SwiGLU (`DeepSeek-V4`) and non-gated ReLU² (`Ergo`) MoE models, with MUSA-Graph static workspace pooling (`MaskedWorkspacePool` + `counts.clamp_` guard) and 256-aligned Ragged Prefill TCE.
- **Layer 3 (`deepinfer_musa.disagg`)**: **Role-Aware PD-Disaggregation Guardrails** (`resolve_musa_userq`, `build_worker_env`, `validate_disagg_config`) solving MTT S5000's multi-stream Prefill `MUSA_USERQ=1` deadlock (`P=0, D=1`), enabling P0 MHC/FP8/Dense Block128 fusions + SWA Bounded Replay + Mooncake RoCEv2 + L2 DRAM / L3 NVMe HiCache, and warning against empirically disproven traps (`O1c` chunked-2K + LPM regression).
- **Layer 4 (`deepinfer_musa.eval`)**: **Frozen Anti-Reward-Hacking Inference Judge (`FrozenJudge`)** — SHA-256 locked OpenAI SSE harness combining deterministic Text (`12/12`) + Vision (`3/3`) Gate 1 checks with S1–S4 serving benchmarks and RoCE `ack_to` telemetry.

<p align="center">
  <img src="assets/architecture_overview.png" alt="DeepInfer-MUSA 4-Layer Architecture" width="100%">
</p>

---

## Empirical Hardware Benchmarks (`DeepSeek-V4.1-Flash` on MTT S5000)

All end-to-end serving numbers below were measured against an immutable frozen judge (`chmod 444`, SHA-256 recorded in every [`benchmarks/*.json`](benchmarks/)) on 8–24× MTT S5000 (`MUSA 5.2.0-server` host driver, `8×400 Gb/s RoCEv2`, `SGLang v0.5.20-musa5.3.0-beta`). Every accepted stage passed **12/12 text + 3/3 PNG vision** correctness with **`Δlocal_ack_timeout_err == 0`** across all compute RoCE rails.

<p align="center">
  <img src="assets/ablation_waterfall.png" alt="DeepSeek-V4.1-Flash End-to-End Ablation Waterfall" width="100%">
</p>

### 1. Full Ablation Trajectory (`B0 → O1a → O1b → O1c [Neg] → O3a → O3b → O4`)

| Stage | Configuration | Gate 1 (Text / Vision) | S1 TTFT P50 / Decode | S2 `c=8` TTFT / ITL Max / Agg TPS | S3 `>64K` R1 → R2 TTFT (Speedup) | S4 `16K×4` Wall / TTFT / ITL Max / Agg TPS |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **B0** | Baseline single-node 8×S5000 | `12/12` / `3/3` | `9,907.6 ms` / `17.71 tok/s` | `75.6 s` / `32.5 s` / `19.08` | `40.7 s → 40.5 s` (`1.01×`) | `310.0 s` / `273.4 s` / `184.0 s` / `1.65` |
| **O1a** | MUSA FastPath + DSpark + NUMA Engram | `12/12` / `3/3` | `10,639.9 ms` / `31.20 tok/s` | `84.1 s` / `31.7 s` / `16.21` | `40.3 s → 40.3 s` (`1.01×`) | `3/4` (1 timeout) / `198.3 s` / `183.4 s` / `1.21` |
| **O1b** | O1a + Triton E2M1→BF16 GEMM + HiCache L2/L3 SSD | `12/12` / `3/3` | `866.0 ms` / `30.77 tok/s` | `5.70 s` / `3.28 s` / `40.65` | `2,960 → 911 ms` (`3.22×`) | `37.7 s` / `16.7 s` / `12.6 s` / `13.59` |
| **O1c** *(Neg)* | O1b + `--chunked-prefill-size 2048 --schedule-policy lpm` | `12/12` / `3/3` | `862.2 ms` / `31.97 tok/s` | `8.20 s` / `9.64 s` / `34.65` | `4,201 → 913 ms` (`4.54×`) | `48.2 s` / `25.4 s` / `22.8 s` / `10.62` |
| **O3a** | 2-node `1P:1D` Mooncake RoCEv2 PD + HiCache SSD | `12/12` / `3/3` | `850.3 ms` / `31.09 tok/s` | `3.75 s` / `1.10 s` / `36.20` | `2,976 → 909 ms` (`3.25×`) | `19.7 s` / `2.88 s` / `490.6 ms` / `26.01` |
| **O3b** | O3a + P0 MUSA Fusions + SWA Replay + `MUSA_USERQ=auto` (`P=0`) | `12/12` / `3/3` | `812.9 ms` / `26.98 tok/s` | `3.76 s` / `642.3 ms` / `59.65` | `2,290 → 888 ms` (`2.55×`) | `17.4 s` / `11.4 s` / `176.5 ms` / `29.44` |
| **O4 (1P:1D)** | **O3b + Native MP31 TCE `FP4×FP8` MUBIN MoE** | **`12/12` / `3/3`** | **`494.1 ms` / `81.82 tok/s`** | **`3.51 s` / `105.0 ms` / `170.14`** | **`1,362 → 339.7 ms` (`4.02×`)** | **`5.38 s` / `1.04 s` / `98.0 ms` / `95.20`** |
| **O4 (1P:2D)** | **3-node `1P:2D` (`power_of_two`, `bs=12/20`, `deepseek-v41` parser)** | **`12/12` / `3/3`** | **`472.3 ms` / `70.54 tok/s`** *(non-think peak `102.6`)* | **`1.88 s` / `717.7 ms` / `187.30`** | **`1,353 → 331.9 ms` (`4.21×`)** | `13.8 s` *(cold)* / `10.7 s` / **`88.4 ms`** / `37.21` |

**Headline Speedups (`O4` vs `B0` Baseline)**:
- **S1 Single-User**: TTFT P50 **20.05×** (`9,907.6 → 494.1 ms`), Decode **4.62×** (`17.71 → 81.82 tok/s`, TPOT `56.48 → 12.22 ms`; `1P:2D` non-thinking peak **102.62 tok/s**).
- **S2 `c=8` Concurrency**: Worst-case stall ITL max **310.0×** (`32.5 s → 105.0 ms`), Agg TPS **8.92×** (`1P:1D`: `170.14 tok/s`) / **9.82×** (`1P:2D`: `187.30 tok/s`).
- **S3 `>64K` SSD Prefix Recall**: Round-2 TTFT **119.1×–122.0×** (`40.5 s → 331.9–339.7 ms`).
- **S4 `16K×4` Long Context**: Warm SSD Wall **57.6×** (`310.0 → 5.38 s`), Agg TPS **57.7×** (`1.65 → 95.20 tok/s`); Cold PD ITL max **2,090×** (`184.0 s → 88.1 ms`).

### 2. Standalone MP31 TCE `FP4×FP8` MoE & Mooncake RoCEv2 Microbenchmarks

<p align="center">
  <img src="assets/fp4fp8_mubin_microbench.png" alt="MP31 TCE FP4xFP8 MoE & Mooncake RDMA Microbenchmark" width="100%">
</p>

Real Layer-0 MXFP4 weights on MTT S5000 (`benchmarks/O4_fp4fp8_mubin_microbench.json`, `cos = 0.999018–0.999107`, MUSA Graph replay vs eager `max_abs_diff = 0.0`, `zero_active max_abs_diff = 0.0`):
- **Decode MUSA Graph (`masked_moe_gemm_mixed_dtype`)** vs `musa_fused_moe_gemv`: `T=6` **2.91×** (`2.674 → 0.920 ms`), `T=12` **5.08×** (`5.238 → 1.032 ms`), `T=24` **7.82×** (`10.383 → 1.327 ms`), `T=48` **15.04×** (`20.617 → 1.371 ms`), `T=96` **29.51×** (`41.143 → 1.394 ms`).
- **Prefill Ragged (`ragged_moe_gemm_mixed_dtype`)** vs `O1b` BF16 dequant: `T=2048` **2.24×** (`12.991 → 5.792 ms`), `T=8192` **1.64×** (`26.393 → 16.069 ms`).
- **Mooncake Cross-Node RoCEv2 (`benchmarks/O2_mooncake_rdma.json`)**: `16 MB` `36.93 GB/s/rail` (**`295.5 GB/s`** 8-rail), `256 MB` `35.51 GB/s/rail` (**`284.0 GB/s`** 8-rail), `Δack_to = 0`, bit-exact SHA parity.

---

## Six Transferable MP31 (`MTT S5000`) Engineering Lessons

Read the full first-principles writeup in [`docs/mp31_inference_lessons.md`](docs/mp31_inference_lessons.md):

1. **Lossless E8M0 `[122, 133]` Factorization**: Why raw OCP MXFP4 exponents degrade on MP31 TCE and how 1-time per-row `shift = 133 - row_max` makes it 100% lossless (`span <= 11`).
2. **FP8 `E4M3FN` `0x7F` NaN Guard**: Always scale activations by `max(|x|/440.0, 1e-12)` and clamp to `[-448, 448]`.
3. **Role-Aware `MUSA_USERQ=auto` (`P=0, D=1`)**: Prevents intermittent 4-stream Prefill `mudnnNonzero -> sched_yield` deadlocks while keeping fast user-queue Decode.
4. **Negative Control `O1c`**: Why `--chunked-prefill-size 2048 --schedule-policy lpm` regresses S5000 by `15%–22%` — use Mooncake PD disaggregation instead.
5. **Hidden Single-MP Sinks (`O3b` P0 Flags)**: Eliminates 25.1% MHC FP32 fallback and skips non-tail SWA Prefill tokens via `--enable-decoder-swa-bounded-replay`.
6. **Host CPU Contention & Anti-Reward-Hacking Evaluation**: Pin NUMA-shared Engram tables (`numa_shared`) and lock your evaluation harness (`FrozenJudge`).

---

## Quick Start

### 1. Install & Run Offline Unit Tests (No GPU Required)

```bash
pip install -e .
python3 -m unittest discover -s tests/unit -v
```

### 2. Audit Any MXFP4 Checkpoint & Factor Scales in 5 Lines

```python
import torch
from deepinfer_musa.quant import audit_e8m0_scales, factor_e8m0_scales

# scales_u8: shape [E, N, K // 32], dtype uint8 or float8_e8m0fnu
audit = audit_e8m0_scales(scales_u8)
assert audit["lossless"], f"Rows exceeding MP31 TCE span 11: {audit}"
res_u8, epi_fp32 = factor_e8m0_scales(scales_u8)
```

### 3. Run Standalone MP31 TCE `FP4×FP8` Microbench on MTT S5000

```bash
python3 scripts/bench_fp4fp8_mubin_moe.py --experts 32 --hidden 4096 --inter 1536 --activation silu
```

### 4. Launch 1P:2D Disaggregated Serving & Run Frozen Judge

```bash
DEEPINFER_IMAGE=<your-sglang-musa-image> \
DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash \
PREFILL_NODE=node0 DECODE_NODES="node1 node2" \
bash recipes/deepseek_v41_flash/launch_pd_cluster.sh

python3 scripts/run_frozen_judge.py \
  --url http://127.0.0.1:30000/v1 --model deepseek-v4-1-flash --out results/judge.json
```

---

## Tested Platform, Limitations & Companion Stack

- **Verified Platform**: 1–3 nodes × 8× Moore Threads **MTT S5000 (`mp_31`, 60 MPs, 80 GiB HBM3e)**, MUSA host driver `5.2.0-server`, `8×400 Gb/s` RoCEv2, SGLang `v0.5.20` (`musa5.3.0-beta` container) + `mate` TCE MUBIN + Mooncake RDMA.
- **Scope & Companion Libraries**:
  - `deepinfer_musa` focuses on **MXFP4 TCE MoE execution, Mooncake PD disaggregation, and frozen serving evaluation** (flagship: DeepSeek-V4.1-Flash).
  - For **16-GPU adaptive TP AllReduce, native MP31 C++ WMMA Router / FP64-RoPE kernels, Hybrid-SWA FA3 fixes, and 4 KiB `O_DIRECT` NVMe prefix-cache slabs**, see our companion library [`specserve_musa`](https://github.com/Hsch22/specserve_musa) (flagship: Amazon-FMR/Ergo 1.1T + DSpark).
  - For **multi-node distributed training communication** (MT2 Pull_V2, Zero-MP ACE/CE, >2 GiB ZeRO-3, GDAKI GIN), see [`commx_musa`](https://github.com/Hsch22/commx_musa).

## License

Licensed under the [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party non-redistribution terms.
