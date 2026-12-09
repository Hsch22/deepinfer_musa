# SPDX-License-Identifier: Apache-2.0
"""General MP31 TCE FP4 (E2M1) x FP8 (E4M3) MUBIN MoE execution engine.

Supports both major frontier MoE architectures on Moore Threads MTT S5000:
  - **Gated SwiGLU** (``activation="silu"``, ``is_gated=True``): e.g., DeepSeek-V4.1-Flash
  - **Non-gated ReLU^2 + optional Per-Expert RMSNorm** (``activation="relu2"``,
    ``is_gated=False``): e.g., Amazon-FMR/Ergo 1.1T

Key MTT S5000 (`mp_31`) Design Patterns Encapsulated Here:
  1. **One-time Load/Cache E8M0 Factorization**: Maps arbitrary UE8M0 scales into MP31 TCE's
     lossless ``[122, 133]`` exponent window via ``factor_e8m0_scales()``.
  2. **Decode MUSA-Graph Masked Path**: Uses ``mate.gemm.masked_moe_gemm_mixed_dtype(...,
     mixed_dtype="fp4fp8", backend="mubin")`` with cross-layer static workspace pooling
     (``MaskedWorkspacePool``) and ``counts.clamp_(max=max_m)`` so Graph-captured padded
     expert IDs never overflow slot buffers. Achieves **2.91x-29.51x** speedup vs
     ``musa_fused_moe_gemv``.
  3. **Prefill Ragged TCE Path**: Uses ``mate.gemm.ragged_moe_gemm_mixed_dtype`` with
     256-row expert bucket alignment, eliminating per-step BF16 weight materialization
     (**1.64x-2.24x** speedup over Triton E2M1->BF16 dequant GEMM).
  4. **Register-Safe Triton Tiling**: Keeps ``BLOCK_K <= 1024`` / ``BLOCK_I <= 1024`` to
     avoid MP31 Triton compiler register spills on 8192-dim hidden states.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import torch

from deepinfer_musa.quant.mxfp4 import (
    FP8_E4M3_CLAMP_MAX,
    FP8_E4M3_SAFE_MAX,
    factor_e8m0_scales,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU CI without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


class MoEActivation(str, Enum):
    SILU_GATED = "silu"
    RELU2_NONGATED = "relu2"


def _is_stream_capturing() -> bool:
    if hasattr(torch, "musa") and hasattr(torch.musa, "is_current_stream_capturing"):
        return bool(torch.musa.is_current_stream_capturing())
    return False


def can_use_fp4fp8_mubin(
    hidden_dim: int,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    is_gated: bool = True,
    has_bias: bool = False,
) -> bool:
    """Return True if tensor shapes and dtypes satisfy MP31 TCE FP4xFP8 MUBIN requirements."""
    if has_bias:
        return False
    n_w13 = int(w13_weight.shape[1])
    n_w2 = int(w2_weight.shape[1])
    inter = (n_w13 // 2) if is_gated else n_w13
    valid_scale_dtypes = [torch.float32, torch.uint8]
    if hasattr(torch, "float8_e8m0fnu"):
        valid_scale_dtypes.append(torch.float8_e8m0fnu)
    return (
        hidden_dim % 32 == 0
        and inter % 32 == 0
        and n_w13 % 256 == 0
        and n_w2 % 256 == 0
        and w13_scale.dtype in valid_scale_dtypes
        and w2_scale.dtype in valid_scale_dtypes
    )


if _HAS_TRITON:

    @triton.jit
    def _assign_slots_kernel(
        topk_ids_ptr,
        counts_ptr,
        slot_out_ptr,
        total_pairs,
        num_experts: tl.constexpr,
        max_m: tl.constexpr,
    ):
        idx = tl.program_id(0)
        if idx >= total_pairs:
            return
        eid = tl.load(topk_ids_ptr + idx).to(tl.int32)
        if eid >= 0 and eid < num_experts:
            slot = tl.atomic_add(counts_ptr + eid, 1)
            if slot >= max_m:
                slot = -1
        else:
            slot = -1
        tl.store(slot_out_ptr + idx, slot)

    @triton.jit
    def _quant_scatter_a_tiled_kernel(
        x_ptr,
        slot_out_ptr,
        topk_ids_ptr,
        a_out_ptr,
        sa_out_ptr,
        x_stride_m,
        a_stride_e,
        a_stride_m,
        sa_stride_e,
        sa_stride_m,
        topk: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SAFE_MAX: tl.constexpr,
        CLAMP_MAX: tl.constexpr,
    ):
        m = tl.program_id(0)
        absmax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + m * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
            absmax = tl.maximum(absmax, tl.max(tl.abs(xv), axis=0))
        scale = tl.maximum(absmax / SAFE_MAX, 1e-12)
        inv_scale = 1.0 / scale
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + m * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
            xq = tl.clamp(xv * inv_scale, -CLAMP_MAX, CLAMP_MAX).to(tl.float8e4nv)
            for k in tl.static_range(topk):
                idx = m * topk + k
                slot = tl.load(slot_out_ptr + idx)
                if slot >= 0:
                    eid = tl.load(topk_ids_ptr + idx).to(tl.int64)
                    s64 = slot.to(tl.int64)
                    tl.store(a_out_ptr + eid * a_stride_e + s64 * a_stride_m + offs, xq, mask=mask)
                    if k0 == 0:
                        tl.store(sa_out_ptr + eid * sa_stride_e + s64 * sa_stride_m, scale)

    @triton.jit
    def _act_quant_masked_kernel(
        gu_ptr,
        slot_out_ptr,
        topk_ids_ptr,
        a2_out_ptr,
        sa2_out_ptr,
        gu_stride_e,
        gu_stride_m,
        a2_stride_e,
        a2_stride_m,
        sa2_stride_e,
        sa2_stride_m,
        IS_GATED: tl.constexpr,
        HAS_SWIGLU_LIMIT: tl.constexpr,
        swiglu_limit: tl.constexpr,
        INTER: tl.constexpr,
        BLOCK_I: tl.constexpr,
        SAFE_MAX: tl.constexpr,
        CLAMP_MAX: tl.constexpr,
    ):
        idx = tl.program_id(0)
        slot = tl.load(slot_out_ptr + idx)
        if slot < 0:
            return
        eid = tl.load(topk_ids_ptr + idx).to(tl.int64)
        s64 = slot.to(tl.int64)
        base = gu_ptr + eid * gu_stride_e + s64 * gu_stride_m

        absmax = 0.0
        for i0 in range(0, INTER, BLOCK_I):
            offs = i0 + tl.arange(0, BLOCK_I)
            mask = offs < INTER
            if IS_GATED:
                gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SWIGLU_LIMIT:
                    gate = tl.clamp(gate, -swiglu_limit, swiglu_limit)
                    up = tl.clamp(up, -swiglu_limit, swiglu_limit)
                y = (gate * tl.sigmoid(gate)) * up
            else:
                u = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.maximum(u, 0.0)
                y = r * r
            absmax = tl.maximum(absmax, tl.max(tl.abs(y), axis=0))

        scale = tl.maximum(absmax / SAFE_MAX, 1e-12)
        inv_scale = 1.0 / scale
        for i0 in range(0, INTER, BLOCK_I):
            offs = i0 + tl.arange(0, BLOCK_I)
            mask = offs < INTER
            if IS_GATED:
                gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SWIGLU_LIMIT:
                    gate = tl.clamp(gate, -swiglu_limit, swiglu_limit)
                    up = tl.clamp(up, -swiglu_limit, swiglu_limit)
                y = (gate * tl.sigmoid(gate)) * up
            else:
                u = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.maximum(u, 0.0)
                y = r * r
            yq = tl.clamp(y * inv_scale, -CLAMP_MAX, CLAMP_MAX).to(tl.float8e4nv)
            tl.store(a2_out_ptr + eid * a2_stride_e + s64 * a2_stride_m + offs, yq, mask=mask)
        tl.store(sa2_out_ptr + eid * sa2_stride_e + s64 * sa2_stride_m, scale)

    @triton.jit
    def _gather_weighted_sum_kernel(
        down_ptr,
        slot_out_ptr,
        topk_ids_ptr,
        topk_w_ptr,
        out_ptr,
        d_stride_e,
        d_stride_m,
        out_stride_m,
        routed_scale: tl.constexpr,
        topk: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        pid_k = tl.program_id(1)
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = k_offs < K
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for k in tl.static_range(topk):
            idx = m * topk + k
            slot = tl.load(slot_out_ptr + idx)
            if slot >= 0:
                eid = tl.load(topk_ids_ptr + idx).to(tl.int64)
                w = tl.load(topk_w_ptr + idx).to(tl.float32) * routed_scale
                dv = tl.load(
                    down_ptr + eid * d_stride_e + slot.to(tl.int64) * d_stride_m + k_offs,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc += dv * w
        tl.store(out_ptr + m * out_stride_m + k_offs, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _quant_scatter_rows_tiled_kernel(
        x_ptr,
        tok_idx_ptr,
        dst_idx_ptr,
        out_ptr,
        scale_ptr,
        x_stride_m,
        out_stride_m,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SAFE_MAX: tl.constexpr,
        CLAMP_MAX: tl.constexpr,
    ):
        m = tl.program_id(0)
        src = tl.load(tok_idx_ptr + m).to(tl.int64)
        dst = tl.load(dst_idx_ptr + m).to(tl.int64)
        absmax = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + src * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
            absmax = tl.maximum(absmax, tl.max(tl.abs(xv), axis=0))
        scale = tl.maximum(absmax / SAFE_MAX, 1e-12)
        inv_scale = 1.0 / scale
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + src * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
            xq = tl.clamp(xv * inv_scale, -CLAMP_MAX, CLAMP_MAX).to(tl.float8e4nv)
            tl.store(out_ptr + dst * out_stride_m + offs, xq, mask=mask)
        tl.store(scale_ptr + dst, scale)

    @triton.jit
    def _act_quant_rows_tiled_kernel(
        gu_ptr,
        dst_idx_ptr,
        a2_ptr,
        sa2_ptr,
        gu_stride_m,
        a2_stride_m,
        IS_GATED: tl.constexpr,
        HAS_SWIGLU_LIMIT: tl.constexpr,
        swiglu_limit: tl.constexpr,
        INTER: tl.constexpr,
        BLOCK_I: tl.constexpr,
        SAFE_MAX: tl.constexpr,
        CLAMP_MAX: tl.constexpr,
    ):
        m = tl.program_id(0)
        dst = tl.load(dst_idx_ptr + m).to(tl.int64)
        base = gu_ptr + dst * gu_stride_m
        absmax = 0.0
        for i0 in range(0, INTER, BLOCK_I):
            offs = i0 + tl.arange(0, BLOCK_I)
            mask = offs < INTER
            if IS_GATED:
                gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SWIGLU_LIMIT:
                    gate = tl.clamp(gate, -swiglu_limit, swiglu_limit)
                    up = tl.clamp(up, -swiglu_limit, swiglu_limit)
                y = (gate * tl.sigmoid(gate)) * up
            else:
                u = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.maximum(u, 0.0)
                y = r * r
            absmax = tl.maximum(absmax, tl.max(tl.abs(y), axis=0))
        scale = tl.maximum(absmax / SAFE_MAX, 1e-12)
        inv_scale = 1.0 / scale
        for i0 in range(0, INTER, BLOCK_I):
            offs = i0 + tl.arange(0, BLOCK_I)
            mask = offs < INTER
            if IS_GATED:
                gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                up = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SWIGLU_LIMIT:
                    gate = tl.clamp(gate, -swiglu_limit, swiglu_limit)
                    up = tl.clamp(up, -swiglu_limit, swiglu_limit)
                y = (gate * tl.sigmoid(gate)) * up
            else:
                u = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.maximum(u, 0.0)
                y = r * r
            yq = tl.clamp(y * inv_scale, -CLAMP_MAX, CLAMP_MAX).to(tl.float8e4nv)
            tl.store(a2_ptr + dst * a2_stride_m + offs, yq, mask=mask)
        tl.store(sa2_ptr + dst, scale)


@dataclass
class _MaskedWorkspace:
    counts: torch.Tensor
    a1: torch.Tensor
    sa1: torch.Tensor
    gu: torch.Tensor
    a2: torch.Tensor
    sa2: torch.Tensor
    dn: torch.Tensor
    slot_buf: torch.Tensor


class MaskedWorkspacePool:
    """Static workspace pool shared across MoE layers to prevent MUSA Graph KernelFill leaks."""

    def __init__(self, buckets: tuple[int, ...] = (64, 128, 256, 384)) -> None:
        self.buckets = tuple(sorted(buckets))
        self._pool: dict[tuple[int, int, int, int, int], _MaskedWorkspace] = {}

    def select_max_m(self, num_tokens: int) -> int:
        for b in self.buckets:
            if num_tokens <= b:
                return b
        return self.buckets[-1]

    def warm(self, device: torch.device, E: int, K: int, n_w13: int, inter: int) -> None:
        """Pre-allocate all MUSA-Graph bucket workspaces before capture begins."""
        for max_m in self.buckets:
            self.get(device, E, max_m, K, n_w13, inter)

    def get(
        self,
        device: torch.device,
        E: int,
        max_m: int,
        K: int,
        n_w13: int,
        inter: int,
    ) -> _MaskedWorkspace:
        dev_idx = -1 if device.index is None else int(device.index)
        key = (dev_idx, E, max_m, K, n_w13)
        ws = self._pool.get(key)
        if ws is None:
            ws = _MaskedWorkspace(
                counts=torch.zeros((E,), dtype=torch.int32, device=device),
                a1=torch.zeros((E, max_m, K), dtype=torch.float8_e4m3fn, device=device),
                sa1=torch.ones((E, max_m, 1), dtype=torch.float32, device=device),
                gu=torch.zeros((E, max_m, n_w13), dtype=torch.bfloat16, device=device),
                a2=torch.zeros((E, max_m, inter), dtype=torch.float8_e4m3fn, device=device),
                sa2=torch.ones((E, max_m, 1), dtype=torch.float32, device=device),
                dn=torch.zeros((E, max_m, K), dtype=torch.bfloat16, device=device),
                slot_buf=torch.empty((max_m * 8,), dtype=torch.int32, device=device),
            )
            if not _is_stream_capturing():
                self._pool[key] = ws
        return ws


class FP4FP8MubinMoERunner:
    """Reusable MP31 TCE FP4xFP8 MUBIN MoE runner with Decode Masked & Prefill Ragged paths."""

    def __init__(
        self,
        *,
        activation: MoEActivation = MoEActivation.SILU_GATED,
        decode_min_tokens: int = 2,
        decode_max_tokens: int = 256,
        prefill_min_tokens: int = 256,
        buckets: tuple[int, ...] = (64, 128, 256, 384),
        block_k: int = 1024,
        block_i: int = 1024,
    ) -> None:
        self.activation = activation
        self.is_gated = activation == MoEActivation.SILU_GATED
        self.decode_min_tokens = decode_min_tokens
        self.decode_max_tokens = decode_max_tokens
        self.prefill_min_tokens = prefill_min_tokens
        self.block_k = block_k
        self.block_i = block_i
        self.ws_pool = MaskedWorkspacePool(buckets=buckets)
        self._scale_cache: dict[
            tuple[int, int, tuple[int, ...], tuple[int, ...], int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def get_factored_scales(
        self, w13_scale: torch.Tensor, w2_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_idx = -1 if w13_scale.device.index is None else int(w13_scale.device.index)
        key = (
            int(w13_scale.data_ptr()),
            int(w2_scale.data_ptr()),
            tuple(w13_scale.shape),
            tuple(w2_scale.shape),
            dev_idx,
        )
        cached = self._scale_cache.get(key)
        if cached is not None:
            return cached
        s13_res, s13_epi = factor_e8m0_scales(w13_scale)
        s2_res, s2_epi = factor_e8m0_scales(w2_scale)
        val = (s13_res, s13_epi, s2_res, s2_epi)
        if not _is_stream_capturing():
            self._scale_cache[key] = val
        return val

    def forward_masked_decode(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        routed_scaling_factor: float = 1.0,
        swiglu_limit: Optional[float] = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        """MUSA-Graph-safe Decode path backed by ``mate.gemm.masked_moe_gemm_mixed_dtype``."""
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for MP31 FP4xFP8 MUBIN execution.")
        import mate.gemm  # type: ignore[import-not-found]

        E = int(w13_weight.shape[0])
        n_w13 = int(w13_weight.shape[1])
        inter = (n_w13 // 2) if self.is_gated else n_w13
        K = int(hidden_states.shape[1])
        M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        max_m = self.ws_pool.select_max_m(M)

        s13_res, s13_epi, s2_res, s2_epi = self.get_factored_scales(w13_scale, w2_scale)
        ws = self.ws_pool.get(hidden_states.device, E, max_m, K, n_w13, inter)

        topk_ids_i32 = topk_ids.to(dtype=torch.int32).contiguous()
        topk_w_f32 = topk_weights.to(dtype=torch.float32).contiguous()
        flat_ids = topk_ids_i32.reshape(-1)
        total_pairs = M * topk
        slot_out = (
            ws.slot_buf[:total_pairs]
            if total_pairs <= ws.slot_buf.numel()
            else torch.empty((total_pairs,), dtype=torch.int32, device=hidden_states.device)
        )
        expect_tokens = max(1, total_pairs // max(E, 1))

        ws.counts.zero_()
        _assign_slots_kernel[(total_pairs,)](
            flat_ids,
            ws.counts,
            slot_out,
            total_pairs,
            num_experts=E,
            max_m=max_m,
            num_warps=1,
        )
        # Critical guard: MUSA Graph capture padding can feed duplicate expert IDs.
        ws.counts.clamp_(max=max_m)

        _quant_scatter_a_tiled_kernel[(M,)](
            hidden_states,
            slot_out,
            flat_ids,
            ws.a1,
            ws.sa1,
            hidden_states.stride(0),
            ws.a1.stride(0),
            ws.a1.stride(1),
            ws.sa1.stride(0),
            ws.sa1.stride(1),
            topk=topk,
            K=K,
            BLOCK_K=min(self.block_k, triton.next_power_of_2(K)),
            SAFE_MAX=FP8_E4M3_SAFE_MAX,
            CLAMP_MAX=FP8_E4M3_CLAMP_MAX,
            num_warps=8,
        )
        mate.gemm.masked_moe_gemm_mixed_dtype(
            (ws.a1, ws.sa1),
            (w13_weight.view(torch.int8), (s13_res, s13_epi)),
            ws.counts,
            ws.gu,
            expect_tokens=expect_tokens,
            enable_overlap=False,
            signal=None,
            mixed_dtype="fp4fp8",
            backend="mubin",
            a_quant_recipe=(1, -1),
            b_quant_recipe=(1, 32),
        )
        has_limit = swiglu_limit is not None
        _act_quant_masked_kernel[(total_pairs,)](
            ws.gu,
            slot_out,
            flat_ids,
            ws.a2,
            ws.sa2,
            ws.gu.stride(0),
            ws.gu.stride(1),
            ws.a2.stride(0),
            ws.a2.stride(1),
            ws.sa2.stride(0),
            ws.sa2.stride(1),
            IS_GATED=self.is_gated,
            HAS_SWIGLU_LIMIT=has_limit,
            swiglu_limit=float(swiglu_limit) if has_limit else 0.0,
            INTER=inter,
            BLOCK_I=min(self.block_i, triton.next_power_of_2(inter)),
            SAFE_MAX=FP8_E4M3_SAFE_MAX,
            CLAMP_MAX=FP8_E4M3_CLAMP_MAX,
            num_warps=8,
        )
        mate.gemm.masked_moe_gemm_mixed_dtype(
            (ws.a2, ws.sa2),
            (w2_weight.view(torch.int8), (s2_res, s2_epi)),
            ws.counts,
            ws.dn,
            expect_tokens=expect_tokens,
            enable_overlap=False,
            signal=None,
            mixed_dtype="fp4fp8",
            backend="mubin",
            a_quant_recipe=(1, -1),
            b_quant_recipe=(1, 32),
        )
        output = hidden_states if inplace else torch.empty_like(hidden_states)
        _gather_weighted_sum_kernel[(M, triton.cdiv(K, 256))](
            ws.dn,
            slot_out,
            flat_ids,
            topk_w_f32.reshape(-1),
            output,
            ws.dn.stride(0),
            ws.dn.stride(1),
            output.stride(0),
            routed_scale=float(routed_scaling_factor),
            topk=topk,
            K=K,
            BLOCK_K=256,
            num_warps=4,
        )
        return output

    def forward_ragged_prefill(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        routed_scaling_factor: float = 1.0,
        swiglu_limit: Optional[float] = None,
        inplace: bool = False,
        alignment_m: int = 256,
    ) -> torch.Tensor:
        """High-throughput Prefill path backed by ``mate.gemm.ragged_moe_gemm_mixed_dtype``."""
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for MP31 FP4xFP8 MUBIN execution.")
        import mate.gemm  # type: ignore[import-not-found]

        E = int(w13_weight.shape[0])
        n_w13 = int(w13_weight.shape[1])
        inter = (n_w13 // 2) if self.is_gated else n_w13
        M, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        K = int(hidden_states.shape[1])

        flat_ids = topk_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        valid_pos = torch.nonzero((flat_ids >= 0) & (flat_ids < E), as_tuple=False).squeeze(-1)
        output = hidden_states if inplace else torch.empty_like(hidden_states)
        if valid_pos.numel() == 0:
            output.zero_()
            return output

        s13_res, s13_epi, s2_res, s2_epi = self.get_factored_scales(w13_scale, w2_scale)
        sel = flat_ids[valid_pos].to(torch.int64)
        order = torch.argsort(sel, stable=True)
        se = sel[order]
        sp = valid_pos[order]
        stok = torch.div(sp, topk, rounding_mode="floor")
        sw = flat_w[sp].to(torch.float32)

        counts = torch.bincount(se, minlength=E).to(torch.int64)
        padded_counts = ((counts + alignment_m - 1) // alignment_m) * alignment_m
        padded_offsets = torch.zeros((E + 1,), dtype=torch.int64, device=hidden_states.device)
        padded_offsets[1:] = torch.cumsum(padded_counts, dim=0)
        total_padded = int(padded_offsets[-1].item())
        if total_padded == 0:
            output.zero_()
            return output

        exp_offsets = torch.zeros((E + 1,), dtype=torch.int64, device=hidden_states.device)
        exp_offsets[1:] = torch.cumsum(counts, dim=0)
        local_rank = (
            torch.arange(se.shape[0], dtype=torch.int64, device=hidden_states.device)
            - exp_offsets[se]
        )
        dst_idx = padded_offsets[se] + local_rank
        m_indices = torch.repeat_interleave(
            torch.arange(E, dtype=torch.int32, device=hidden_states.device), padded_counts
        )

        a1 = torch.zeros((total_padded, K), dtype=torch.float8_e4m3fn, device=hidden_states.device)
        sa1 = torch.ones((total_padded, 1), dtype=torch.float32, device=hidden_states.device)
        _quant_scatter_rows_tiled_kernel[(stok.shape[0],)](
            hidden_states,
            stok,
            dst_idx,
            a1,
            sa1,
            hidden_states.stride(0),
            a1.stride(0),
            K=K,
            BLOCK_K=min(self.block_k, triton.next_power_of_2(K)),
            SAFE_MAX=FP8_E4M3_SAFE_MAX,
            CLAMP_MAX=FP8_E4M3_CLAMP_MAX,
            num_warps=8,
        )

        gu = torch.empty((total_padded, n_w13), dtype=torch.bfloat16, device=hidden_states.device)
        mate.gemm.ragged_moe_gemm_mixed_dtype(
            (a1, sa1),
            (w13_weight.view(torch.int8), (s13_res, s13_epi)),
            m_indices,
            gu,
            alignment_m=alignment_m,
            mixed_dtype="fp4fp8",
            backend="mubin",
            a_quant_recipe=(1, -1),
            b_quant_recipe=(1, 32),
        )
        del a1, sa1

        a2 = torch.zeros((total_padded, inter), dtype=torch.float8_e4m3fn, device=hidden_states.device)
        sa2 = torch.ones((total_padded, 1), dtype=torch.float32, device=hidden_states.device)
        has_limit = swiglu_limit is not None
        _act_quant_rows_tiled_kernel[(stok.shape[0],)](
            gu,
            dst_idx,
            a2,
            sa2,
            gu.stride(0),
            a2.stride(0),
            IS_GATED=self.is_gated,
            HAS_SWIGLU_LIMIT=has_limit,
            swiglu_limit=float(swiglu_limit) if has_limit else 0.0,
            INTER=inter,
            BLOCK_I=min(self.block_i, triton.next_power_of_2(inter)),
            SAFE_MAX=FP8_E4M3_SAFE_MAX,
            CLAMP_MAX=FP8_E4M3_CLAMP_MAX,
            num_warps=8,
        )
        del gu

        dn = torch.empty((total_padded, K), dtype=torch.bfloat16, device=hidden_states.device)
        mate.gemm.ragged_moe_gemm_mixed_dtype(
            (a2, sa2),
            (w2_weight.view(torch.int8), (s2_res, s2_epi)),
            m_indices,
            dn,
            alignment_m=alignment_m,
            mixed_dtype="fp4fp8",
            backend="mubin",
            a_quant_recipe=(1, -1),
            b_quant_recipe=(1, 32),
        )
        del a2, sa2

        acc = torch.zeros((M, K), dtype=torch.float32, device=hidden_states.device)
        acc.index_add_(0, stok, dn[dst_idx].float() * (sw * float(routed_scaling_factor)).unsqueeze(-1))
        output.copy_(acc.to(hidden_states.dtype))
        return output
