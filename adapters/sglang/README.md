# SGLang-MUSA Integration Guide

`deepinfer_musa` is intentionally structured as a **standalone, reusable library** rather than a full-file fork of SGLang. This lets you adopt individual components cleanly across SGLang-MUSA versions without carrying brittle 1,500-line patch files.

## 1. Wiring `FP4FP8MubinMoERunner` into SGLang's MoE Runner

In SGLang's Triton MoE runner (`sglang/srt/layers/moe/moe_runner/triton.py`), route MXFP4 weights (`w13_weight.dtype == torch.int8`, `block_shape == [32, 32]`) to `deepinfer_musa.moe.FP4FP8MubinMoERunner`:

```python
from deepinfer_musa.moe import FP4FP8MubinMoERunner, MoEActivation, can_use_fp4fp8_mubin

_RUNNER = FP4FP8MubinMoERunner(
    activation=MoEActivation.SILU_GATED,   # or MoEActivation.RELU2_NONGATED
    decode_min_tokens=2,
    decode_max_tokens=256,
    prefill_min_tokens=256,
)

# Inside your MUSA MoE dispatch hook:
if can_use_fp4fp8_mubin(hidden_states.shape[1], w13_weight, w2_weight, w13_scale, w2_scale):
    if num_tokens >= 256 and not torch.musa.is_current_stream_capturing():
        return _RUNNER.forward_ragged_prefill(
            hidden_states, topk_weights, topk_ids,
            w13_weight, w13_scale, w2_weight, w2_scale,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
        )
    if 2 <= num_tokens <= 256:
        return _RUNNER.forward_masked_decode(
            hidden_states, topk_weights, topk_ids,
            w13_weight, w13_scale, w2_weight, w2_scale,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
        )
```

> **Tip (`T == 1`)**: For single-token unspeculated decode (`M == 1`), `musa_fused_moe_gemv` remains competitive with `masked_moe_gemm_mixed_dtype`; with speculative decoding (e.g., DSpark `block_size=5`, so `T >= 6` tokens per verify step), `forward_masked_decode` immediately delivers **2.91×–29.51×** speedup.

## 2. Applying Role-Aware PD-Disaggregation Guardrails

Use `deepinfer_musa.disagg` programmatically or invoke `recipes/deepseek_v41_flash/launch_pd_cluster.sh`:

```python
from deepinfer_musa.disagg import DisaggRole, WorkerProfile, build_worker_env, build_sglang_worker_command

prefill = WorkerProfile(model_path="/models/DeepSeek-V4.1-Flash", role=DisaggRole.PREFILL, port=30011)
decode  = WorkerProfile(model_path="/models/DeepSeek-V4.1-Flash", role=DisaggRole.DECODE,  port=30002)

assert "MUSA_USERQ" not in build_worker_env(prefill)  # P=0 prevents multi-stream Prefill deadlock
assert build_worker_env(decode)["MUSA_USERQ"] == "1"  # D=1 accelerates MUSA Graph Decode
```
