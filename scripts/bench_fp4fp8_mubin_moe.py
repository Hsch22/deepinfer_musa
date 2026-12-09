#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone MP31 TCE FP4xFP8 MUBIN MoE parity & latency microbenchmark.

Runs on synthetic MXFP4 weights (no checkpoint required) or real safetensors
weights on an MTT S5000 (mp_31) node with ``torch_musa`` + ``mate``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from deepinfer_musa.moe import FP4FP8MubinMoERunner, MoEActivation
from deepinfer_musa.quant import audit_e8m0_scales, dequantize_e2m1_ref, factor_e8m0_scales


def make_synthetic_mxfp4_moe(
    E: int, K: int, inter: int, *, is_gated: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic OCP MXFP4 MoE weights with scales in [118, 124] (span <= 6)."""
    n_w13 = inter * 2 if is_gated else inter
    g = torch.Generator(device="cpu").manual_seed(42)
    w13_u8 = torch.randint(0, 256, (E, n_w13, K // 2), dtype=torch.uint8, generator=g).to(device)
    s13_u8 = torch.randint(118, 125, (E, n_w13, K // 32), dtype=torch.uint8, generator=g).to(device)
    w2_u8 = torch.randint(0, 256, (E, K, inter // 2), dtype=torch.uint8, generator=g).to(device)
    s2_u8 = torch.randint(118, 125, (E, K, inter // 32), dtype=torch.uint8, generator=g).to(device)
    return w13_u8, s13_u8, w2_u8, s2_u8


def ref_bf16_moe(
    x: torch.Tensor,
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    *,
    is_gated: bool = True,
    routed_scale: float = 1.0,
) -> torch.Tensor:
    M, K = x.shape
    E = w13_u8.shape[0]
    inter = (w13_u8.shape[1] // 2) if is_gated else w13_u8.shape[1]
    out = torch.zeros((M, K), dtype=torch.float32, device=x.device)
    for e in range(E):
        mask = topk_ids == e
        if not bool(mask.any().item()):
            continue
        tok_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        w13_f = dequantize_e2m1_ref(w13_u8[e], s13_u8[e], out_dtype=torch.bfloat16)
        w2_f = dequantize_e2m1_ref(w2_u8[e], s2_u8[e], out_dtype=torch.bfloat16)
        h = x[tok_idx] @ w13_f.t()
        if is_gated:
            g, u = h[:, :inter].float(), h[:, inter:].float()
            act = (F.silu(g) * u).to(torch.bfloat16)
        else:
            act = F.relu(h.float()).square().to(torch.bfloat16)
        y = (act @ w2_f.t()).float() * (topk_w[tok_idx, k_idx].float() * routed_scale).unsqueeze(-1)
        out.index_add_(0, tok_idx, y)
    return out.to(x.dtype)


def bench_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    times = []
    for _ in range(iters):
        s = torch.musa.Event(enable_timing=True)
        e = torch.musa.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.musa.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return round(times[len(times) // 2], 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=1536)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--activation", choices=["silu", "relu2"], default="silu")
    ap.add_argument("--tokens", type=int, nargs="+", default=[6, 12, 24, 48, 96])
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    import torch_musa  # noqa: F401

    dev = torch.device("musa:0")
    is_gated = args.activation == "silu"
    w13_u8, s13_u8, w2_u8, s2_u8 = make_synthetic_mxfp4_moe(
        args.experts, args.hidden, args.inter, is_gated=is_gated, device=dev
    )
    audit = audit_e8m0_scales(s13_u8)
    assert audit["lossless"], f"Scale audit failed: {audit}"
    s13_res, s13_epi = factor_e8m0_scales(s13_u8)
    assert int(s13_res.min().item()) >= 122 and int(s13_res.max().item()) <= 133

    runner = FP4FP8MubinMoERunner(
        activation=MoEActivation.SILU_GATED if is_gated else MoEActivation.RELU2_NONGATED
    )
    report: dict = {"scale_audit": audit, "results": {}}
    for M in args.tokens:
        x = torch.randn((M, args.hidden), dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.randint(0, args.experts, (M, args.topk), dtype=torch.int32, device=dev)
        weights = torch.softmax(torch.randn((M, args.topk), dtype=torch.float32, device=dev), dim=-1)
        ref = ref_bf16_moe(x, weights, ids, w13_u8, s13_u8, w2_u8, s2_u8, is_gated=is_gated)
        cand = runner.forward_masked_decode(x, weights, ids, w13_u8, s13_u8, w2_u8, s2_u8)
        cos = float(F.cosine_similarity(ref.float().flatten(), cand.float().flatten(), dim=0).item())
        p50 = bench_ms(lambda: runner.forward_masked_decode(x, weights, ids, w13_u8, s13_u8, w2_u8, s2_u8))
        report["results"][str(M)] = {"cos_vs_ref": round(cos, 6), "p50_ms": p50, "finite": bool(torch.isfinite(cand).all().item())}
        print(f"T={M:4d} | cos={cos:.6f} | p50={p50:.3f} ms | finite={report['results'][str(M)]['finite']}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
