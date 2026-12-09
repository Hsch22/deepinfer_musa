#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate publication-grade figures for deepinfer_musa from archived benchmarks/*.json."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Muted academic editorial palette (academic-figures standard)
C_BASE = "#9AA6B2"
C_BLUE = "#5B8DB8"
C_INDIGO = "#757DA8"
C_PLUM = "#A45A78"
C_HERO_TEXT = "#7A2E4D"
C_SAGE = "#6E9B82"
C_TERRA = "#C28C75"
C_DARK = "#363B40"
C_MUTED = "#687078"
C_GRID = "#E7E9EC"
C_SPINE = "#C5C9CE"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": C_DARK,
        "text.color": C_DARK,
        "xtick.color": C_DARK,
        "ytick.color": C_DARK,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
    }
)


def style_minimal_ax(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.75, linestyle="-")


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_c=C_DARK, lw=1.0, title_fs=9.3, body_fs=7.9):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 1.55, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_c, zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 3.65, body, ha="center", va="top",
                fontsize=body_fs, color=C_DARK, linespacing=1.35, zorder=3)


def ortho_arrow(ax, pts, color=C_MUTED, lw=1.35):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, solid_capstyle="round", zorder=4)
    ax.annotate(
        "", xy=pts[-1], xytext=pts[-2],
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=5,
    )


def build_architecture_figure(o4_1p1d: dict, micro: dict, rdma: dict) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 66)
    ax.axis("off")

    ax.text(60, 64.2, "DeepInfer-MUSA Architecture — General MXFP4 TCE MoE & PD-Disaggregated Serving (MTT S5000)",
            ha="center", va="top", fontsize=12.6, fontweight="bold", color=C_DARK)
    ax.text(60, 61.2, "Reusable 4-Layer Inference Stack (mp_31, 60 MPs, 80 GiB HBM3e, 8x400G RoCEv2) · Validated on DeepSeek-V4.1-Flash",
            ha="center", va="top", fontsize=9.0, color=C_MUTED)

    # Layer 4 (Top): Frozen Evaluation & Router Plane
    top = mpatches.FancyBboxPatch((2.5, 48.2), 115.0, 10.6, boxstyle="round,pad=0.35,rounding_size=1.4",
                                  facecolor="#F2F6FA", edgecolor=C_BLUE, linewidth=1.1, zorder=1)
    ax.add_patch(top)
    ax.text(4.5, 57.6, "Layer 4 · PD Router & Anti-Reward-Hacking Frozen Evaluation Plane",
            ha="left", va="top", fontsize=9.6, fontweight="bold", color=C_BLUE, zorder=2)

    draw_box(ax, 4.5, 49.4, 34.5, 5.8, "PD Router (cache_aware + power_of_two)",
             "1P:1D / 1P:2D OpenAI SSE · reasoning_effort & token cap", "#FFFFFF", C_BLUE, C_DARK, 0.85, 8.6, 7.6)
    draw_box(ax, 42.5, 49.4, 34.5, 5.8, "FrozenJudge (SHA-256 Locked)",
             "Gate 1: 12 Text + 3 PNG Vision · S1-S4 serving suite", "#FFFFFF", C_BLUE, C_DARK, 0.85, 8.6, 7.6)
    draw_box(ax, 80.5, 49.4, 35.0, 5.8, "Hardware Telemetry & Fail-Closed Audit",
             "VRAM + Host RAM + RoCE ack_to == 0 across all rails", "#FFFFFF", C_BLUE, C_DARK, 0.85, 8.6, 7.6)

    # Middle Left: Layer 1 Quantization & Layer 2 TCE MoE
    mid_l = mpatches.FancyBboxPatch((2.5, 17.8), 55.5, 26.8, boxstyle="round,pad=0.35,rounding_size=1.4",
                                    facecolor="#FAF3F6", edgecolor=C_PLUM, linewidth=1.1, zorder=1)
    ax.add_patch(mid_l)
    ax.text(4.5, 43.3, "Layers 1 & 2 · MXFP4 Scale Factorization & MP31 TCE MoE",
            ha="left", va="top", fontsize=9.6, fontweight="bold", color=C_HERO_TEXT, zorder=2)

    draw_box(ax, 4.5, 31.4, 51.5, 9.6, "Layer 1 · Lossless E8M0 Row Factorization (quant/mxfp4.py)",
             "Maps arbitrary OCP MXFP4 UE8M0 scales into MP31 TCE [122, 133] lossless window\n"
             "shift = 133 - row_max  |  res_u8 in [122, 133]  |  epi_fp32 = 2^(-shift)\n"
             "FP8 E4M3FN activation guard: scale = max(|x|/440, 1e-12), clamp [-448, 448] (0 NaN)",
             "#FFFFFF", C_PLUM, C_HERO_TEXT, 0.9, 8.8, 7.6)

    max_dec_spd = micro["decode_bench"]["96"]["speedup_graph_vs_gemv"]
    pref_spd = micro["prefill_bench"]["2048"]["speedup"]
    draw_box(ax, 4.5, 19.2, 24.8, 10.6, "Decode Masked TCE (MUSA Graph)",
             f"mate masked_moe_gemm_mixed_dtype\nStatic MaskedWorkspacePool +\ncounts.clamp_(max=max_m)\n2.91x-{max_dec_spd:.2f}x vs moe_gemv",
             "#FFFFFF", C_PLUM, C_HERO_TEXT, 0.9, 8.4, 7.5)
    draw_box(ax, 31.2, 19.2, 24.8, 10.6, "Prefill Ragged TCE (256-align)",
             f"mate ragged_moe_gemm_mixed_dtype\nGated SiLU & Non-Gated ReLU^2\nZero BF16 weight materialization\n{pref_spd:.2f}x (2K) / 1.64x (8K) vs O1b",
             "#FFFFFF", C_PLUM, C_HERO_TEXT, 0.9, 8.4, 7.5)

    # Middle Right: Layer 3 PD-Disaggregation & Guardrails
    mid_r = mpatches.FancyBboxPatch((62.0, 17.8), 55.5, 26.8, boxstyle="round,pad=0.35,rounding_size=1.4",
                                    facecolor="#F3F8F5", edgecolor=C_SAGE, linewidth=1.1, zorder=1)
    ax.add_patch(mid_r)
    ax.text(64.0, 43.3, "Layer 3 · Disaggregated P/D Pool & MUSA Guardrails",
            ha="left", va="top", fontsize=9.6, fontweight="bold", color="#3A634C", zorder=2)

    draw_box(ax, 64.0, 31.4, 25.0, 9.8, "Prefill Node (MUSA_USERQ=0)",
             "Fixes multi-stream mudnnNonzero\ndeadlock (HiCache + GDR)\nSWA Bounded Replay +\nMATE_DENSE_BLOCK128",
             "#FFFFFF", C_SAGE, "#3A634C", 0.9, 8.2, 7.1)
    draw_box(ax, 90.5, 31.4, 25.0, 9.8, "Decode Pool 1..N (USERQ=1)",
             "DSpark Speculative Graph\n(bs=1..20) + FP8 Linear Opt\nMATE_DECODE_BLOCK128 +\nMHC Mix-Dot / Combine-Norm",
             "#FFFFFF", C_SAGE, "#3A634C", 0.9, 8.2, 7.1)

    peak_rdma = max(r["est_8rail_GB_s"] for r in rdma["results"])
    draw_box(ax, 64.0, 19.2, 51.5, 10.6, "Mooncake RoCEv2 KV Transfer & L2 DRAM / L3 NVMe HiCache",
             f"8x400G RoCEv2: {peak_rdma:.1f} GB/s est. 8-rail (delta ack_to = 0) | MCCL_LOCAL_REGISTER=0\n"
             "L2 Host DRAM + L3 NVMe page_first HiCache: >64K recall 40.7 s -> 339.7 ms (119.1x)\n"
             "Auto --runtime=mthreads /dev/mtgpu.0 probe + runc fallback & NUMA Engram",
             "#FFFFFF", C_SAGE, "#3A634C", 0.9, 8.4, 7.1)

    # Bottom: Hardware Substrate
    bot = mpatches.FancyBboxPatch((2.5, 2.6), 115.0, 11.4, boxstyle="round,pad=0.35,rounding_size=1.4",
                                  facecolor="#FAF6F0", edgecolor=C_TERRA, linewidth=1.1, zorder=1)
    ax.add_patch(bot)
    ax.text(4.5, 12.8, "Hardware Substrate · Moore Threads MTT S5000 (mp_31 · 60 MPs · 80 GiB HBM3e · 1.6 TB/s · 8x400G RoCEv2)",
            ha="left", va="top", fontsize=9.3, fontweight="bold", color="#7A4E38", zorder=2)

    s1_dec = o4_1p1d["s1_single"]["official_invocation_3"]["single_decode_tps_mean"]
    s2_tps = o4_1p1d["s2_staggered_c8"]["agg_output_tps"]
    s4_tps = o4_1p1d["s4_long_16k_c4"]["agg_output_tps"]
    draw_box(ax, 4.5, 3.8, 35.5, 6.4, "Verified Flagship: DeepSeek-V4.1-Flash",
             f"S1 {s1_dec:.1f} tok/s (4.62x) · S2 c=8 {s2_tps:.1f} tok/s (8.92x)\nS4 16Kx4 {s4_tps:.1f} tok/s (57.7x) · 12/12 Text + 3/3 Vision",
             "#FFFFFF", C_TERRA, "#7A4E38", 0.85, 8.4, 7.5)
    draw_box(ax, 42.2, 3.8, 35.5, 6.4, "General Model-Agnostic Primitives",
             "Any OCP MXFP4 MoE (SiLU / ReLU^2) + SGLang-MUSA\nDirect Python API + zero full-file SGLang fork bloat",
             "#FFFFFF", C_TERRA, "#7A4E38", 0.85, 8.4, 7.5)
    draw_box(ax, 79.9, 3.8, 35.6, 6.4, "Validated Negative Controls Included",
             "O1c (--chunked-prefill 2048 + lpm): -15% to -22% loss\nPrefill MUSA_USERQ=1 hang & CPU load contention audits",
             "#FFFFFF", C_TERRA, "#7A4E38", 0.85, 8.4, 7.5)

    # Strictly orthogonal connectors
    ortho_arrow(ax, [(30.2, 48.2), (30.2, 44.6)], C_BLUE)
    ortho_arrow(ax, [(89.7, 48.2), (89.7, 44.6)], C_BLUE)
    ortho_arrow(ax, [(58.0, 31.2), (62.0, 31.2)], C_PLUM)
    ortho_arrow(ax, [(30.2, 17.8), (30.2, 14.0)], C_PLUM)
    ortho_arrow(ax, [(89.7, 17.8), (89.7, 14.0)], C_SAGE)

    out = ASSETS_DIR / "architecture_overview.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


def build_ablation_waterfall_figure(runs: dict[str, dict]) -> None:
    stages = [
        ("B0\nBase", "B0_baseline.json", C_BASE),
        ("O1a\nFast+DS", "O1a_musafast_dspark.json", C_BLUE),
        ("O1b\n+FP4+SSD", "O1b_fp4gemm_dspark_hicache_ssd.json", C_BLUE),
        ("O1c\nNegCtrl", "O1c_chunked2k_lpm_neg_control.json", C_TERRA),
        ("O3a\n1P:1D", "O3a_pd_mooncake.json", C_INDIGO),
        ("O3b\n+P0+SWA", "O3b_pd_p0_swa.json", C_SAGE),
        ("O4\n1P:1D", "O4_pd_1p1d_fp4fp8_mubin.json", C_PLUM),
        ("O4\n1P:2D", "O4_pd_1p2d_fp4fp8_mubin.json", C_HERO_TEXT),
    ]
    labels = [s[0] for s in stages]
    colors = [s[2] for s in stages]
    x = np.arange(len(stages))

    s1_dec = [runs[s[1]]["s1_single"]["official_invocation_3"]["single_decode_tps_mean"] for s in stages]
    s2_tps = [runs[s[1]]["s2_staggered_c8"]["agg_output_tps"] for s in stages]
    s2_itl = [runs[s[1]]["s2_staggered_c8"]["itl_max_ms"] for s in stages]
    s3_r2 = [runs[s[1]]["s3_prefix_gt64k"]["round2_replay"]["ttft_p50_ms"] for s in stages]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), gridspec_kw={"hspace": 0.38, "wspace": 0.24})

    # (a) S1 Single-User Decode Throughput
    ax = axes[0, 0]
    style_minimal_ax(ax, "y")
    bars = ax.bar(x, s1_dec, width=0.58, color=colors)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for i, (b, v) in enumerate(zip(bars, s1_dec)):
        is_hero = i == 6
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold" if is_hero else "normal",
                color=C_HERO_TEXT if is_hero else C_DARK)
    ax.text(0.02, 0.98, "O4 1P:1D: 81.8 tok/s (4.62x vs B0; 1P:2D non-think peak 102.6)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Decode Speed (tok/s)")
    ax.set_title("(a) S1 Single-User Decode Throughput ↑", loc="left", fontweight="bold", pad=8)

    # (b) S2 c=8 Staggered Mixed Aggregate Throughput
    ax = axes[0, 1]
    style_minimal_ax(ax, "y")
    bars = ax.bar(x, s2_tps, width=0.58, color=colors)
    ax.set_ylim(0, 235)
    ax.set_yticks([0, 50, 100, 150, 200])
    for i, (b, v) in enumerate(zip(bars, s2_tps)):
        is_hero = i in (6, 7)
        ax.text(b.get_x() + b.get_width() / 2, v + 4.5, f"{v:.1f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold" if is_hero else "normal",
                color=C_HERO_TEXT if is_hero else C_DARK)
    ax.text(0.02, 0.98, "O4 1P:2D: 187.3 tok/s (9.82x vs B0) · O1c neg-control drops -14.8%",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Aggregate Output (tok/s)")
    ax.set_title("(b) S2 Concurrency c=8 Aggregate Throughput ↑", loc="left", fontweight="bold", pad=8)

    # (c) S2 Worst-Case Stall ITL max (log scale)
    ax = axes[1, 0]
    style_minimal_ax(ax, "y")
    bars = ax.bar(x, s2_itl, width=0.58, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(50, 140000)
    for i, (b, v) in enumerate(zip(bars, s2_itl)):
        is_hero = i == 6
        lbl = f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}ms"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, lbl, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold" if is_hero else "normal",
                color=C_HERO_TEXT if is_hero else C_DARK)
    ax.text(0.02, 0.98, "O4 1P:1D ITL max: 32.5 s -> 105 ms (310x stall elimination)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2, alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Max ITL Stall (ms, log scale)")
    ax.set_title("(c) S2 c=8 Worst-Case Stall ITL Max ↓", loc="left", fontweight="bold", pad=8)

    # (d) S3 >64K Multi-Turn SSD Prefix Recall TTFT P50 (log scale)
    ax = axes[1, 1]
    style_minimal_ax(ax, "y")
    bars = ax.bar(x, s3_r2, width=0.58, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(150, 180000)
    for i, (b, v) in enumerate(zip(bars, s3_r2)):
        is_hero = i in (6, 7)
        lbl = f"{v/1000:.1f}s" if v >= 1000 else f"{v:.0f}ms"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, lbl, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold" if is_hero else "normal",
                color=C_HERO_TEXT if is_hero else C_DARK)
    ax.text(0.02, 0.98, "O4 1P:2D >64K R2 TTFT: 40.5 s -> 332 ms (122x vs B0, 4.21x vs R1)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2, alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Round-2 TTFT P50 (ms, log scale)")
    ax.set_title("(d) S3 >64K Multi-Turn HiCache SSD Recall TTFT ↓", loc="left", fontweight="bold", pad=8)

    fig.suptitle("DeepSeek-V4.1-Flash End-to-End Ablation on MTT S5000 (Frozen Judge, 12/12 Text + 3/3 Vision)",
                 fontsize=11.8, fontweight="bold", y=0.98)
    out = ASSETS_DIR / "ablation_waterfall.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


def build_microbench_figure(micro: dict, rdma: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"wspace": 0.28})

    # (a) Decode Masked FP4xFP8 MUBIN vs musa_fused_moe_gemv
    ax = axes[0]
    style_minimal_ax(ax, "y")
    ts = ["6", "12", "24", "48", "96"]
    gemv_ms = [micro["decode_bench"][t]["gemv"]["p50_ms"] for t in ts]
    mubin_ms = [micro["decode_bench"][t]["masked_mubin_graph"]["p50_ms"] for t in ts]
    spds = [micro["decode_bench"][t]["speedup_graph_vs_gemv"] for t in ts]
    x = np.arange(len(ts))
    w = 0.36
    b1 = ax.bar(x - w / 2, gemv_ms, width=w, color=C_BASE, label="musa_fused_moe_gemv")
    b2 = ax.bar(x + w / 2, mubin_ms, width=w, color=C_PLUM, label="FP4xFP8 MUBIN (Graph)")
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40])
    for i, (bar, v, sp) in enumerate(zip(b2, mubin_ms, spds)):
        dx = 0.08 if i == 0 else 0.02
        dy = 1.6 if i == 0 else 1.1
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, v + dy, f"{v:.2f}\n({sp:.1f}x)",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_HERO_TEXT,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.6, alpha=0.88))
    for i, (bar, v) in enumerate(zip(b1, gemv_ms)):
        dx = -0.06 if i == 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, v + 0.9, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.2, color=C_MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}" for t in ts])
    ax.set_ylabel("Layer Latency P50 (ms)")
    ax.set_title("(a) Decode Masked FP4xFP8 TCE ↓", loc="left", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    # (b) Prefill Ragged FP4xFP8 MUBIN vs O1b BF16 Dequant
    ax = axes[1]
    style_minimal_ax(ax, "y")
    pts = ["2048", "8192"]
    o1b_ms = [micro["prefill_bench"][t]["o1b_dequant_per_expert"]["p50_ms"] for t in pts]
    rag_ms = [micro["prefill_bench"][t]["ragged_mubin"]["p50_ms"] for t in pts]
    pspds = [micro["prefill_bench"][t]["speedup"] for t in pts]
    xp = np.arange(len(pts))
    w2 = 0.32
    pb1 = ax.bar(xp - w2 / 2, o1b_ms, width=w2, color=C_BLUE, label="O1b Triton E2M1->BF16")
    pb2 = ax.bar(xp + w2 / 2, rag_ms, width=w2, color=C_PLUM, label="Ragged FP4xFP8 MUBIN")
    ax.set_ylim(0, 34)
    ax.set_yticks([0, 8, 16, 24, 32])
    for bar, v in zip(pb1, o1b_ms):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.2f} ms", ha="center", va="bottom", fontsize=7.8, color=C_DARK)
    for bar, v, sp in zip(pb2, rag_ms, pspds):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.2f} ms\n({sp:.2f}x)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_HERO_TEXT)
    ax.set_xticks(xp)
    ax.set_xticklabels(["T=2048", "T=8192"])
    ax.set_ylabel("Layer Latency P50 (ms)")
    ax.set_title("(b) Prefill Ragged FP4xFP8 TCE ↓", loc="left", fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    # (c) Mooncake Cross-Node RoCEv2 KV Transfer Bandwidth
    ax = axes[2]
    style_minimal_ax(ax, "y")
    sizes = [f"{r['size_mb']} MB" for r in rdma["results"]]
    bw_1r = [r["bw_GB_s"] for r in rdma["results"]]
    bw_8r = [r["est_8rail_GB_s"] for r in rdma["results"]]
    xr = np.arange(len(sizes))
    bars = ax.bar(xr, bw_8r, width=0.50, color=[C_BLUE, C_PLUM, C_INDIGO, C_SAGE])
    ax.set_ylim(0, 360)
    ax.set_yticks([0, 75, 150, 225, 300])
    for i, (bar, v8, v1) in enumerate(zip(bars, bw_8r, bw_1r)):
        ax.text(bar.get_x() + bar.get_width() / 2, v8 + 7, f"{v8:.0f} GB/s\n({v1:.1f}/rail)",
                ha="center", va="bottom", fontsize=7.4,
                fontweight="bold" if i == 1 else "normal",
                color=C_HERO_TEXT if i == 1 else C_DARK)
    ax.text(0.02, 0.98, "delta RoCE ack_to = 0 · bit-exact SHA parity",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=C_MUTED)
    ax.set_xticks(xr)
    ax.set_xticklabels(sizes)
    ax.set_ylabel("Aggregate 8-Rail Bandwidth (GB/s)")
    ax.set_title("(c) Mooncake Cross-Node RoCEv2 KV ↑", loc="left", fontweight="bold", pad=8)

    out = ASSETS_DIR / "fp4fp8_mubin_microbench.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    runs = {
        p.name: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(BENCH_DIR.glob("*.json"))
    }
    build_architecture_figure(
        runs["O4_pd_1p1d_fp4fp8_mubin.json"],
        runs["O4_fp4fp8_mubin_microbench.json"],
        runs["O2_mooncake_rdma.json"],
    )
    build_ablation_waterfall_figure(runs)
    build_microbench_figure(
        runs["O4_fp4fp8_mubin_microbench.json"],
        runs["O2_mooncake_rdma.json"],
    )


if __name__ == "__main__":
    main()
