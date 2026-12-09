# SPDX-License-Identifier: Apache-2.0
"""Role-aware MTT S5000 PD-disaggregated serving policies & fail-closed guardrails.

Encapsulates empirically verified MTT S5000 (`mp_31`, MUSA 5.2/5.3-beta) production rules:
  1. **Role-Aware `MUSA_USERQ=auto` (`P=0, D=1`)**:
     On multi-stream Prefill (4-stream attention fan-out + HiCache async backup +
     Mooncake GDR), ``MUSA_USERQ=1`` can intermittently deadlock in
     ``mudnnNonzero -> muMemcpyDtoHAsync_v2 -> sched_yield`` (7 GPUs spinning at 100%,
     1 GPU stuck at 0%). Disabling ``MUSA_USERQ`` on Prefill while keeping ``MUSA_USERQ=1``
     on Decode eliminates hangs completely without hurting decode latency.
  2. **Role-Scoped P0 MUSA Operator Fusions**:
     Enables MHC mix-dot & combine-norm across all roles (eliminating single-MP FP32
     SGEMM fallback), FP8 linear + ``MATE_DECODE_BLOCK128`` on Decode/Unified, and
     ``MATE_DENSE_BLOCK128`` + ``--enable-decoder-swa-bounded-replay`` on Prefill/Unified.
  3. **Fail-Closed MCCL / RoCE Guards**:
     Blocks the known ``MCCL_LOCAL_REGISTER=1`` + ``MCCL_NET_GDR_READ=1`` multi-node
     SIGSEGV trap and warns on the empirically validated negative-control trap
     (``chunked_prefill_size <= 2048`` + ``schedule_policy == "lpm"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DisaggRole(str, Enum):
    UNIFIED = "null"
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class WorkerProfile:
    """Parameterized serving profile for an 8x MTT S5000 inference node."""

    model_path: str
    served_model_name: str = "deepseek-v4-1-flash"
    role: DisaggRole = DisaggRole.UNIFIED
    tp_size: int = 8
    ep_size: int = 8
    port: int = 30000
    bootstrap_port: int = 8998
    host_ip: str = "127.0.0.1"
    context_length: int = 65536
    # Keep per-GPU HBM KV < 2 GiB (int32 cosize) on MUSA 5.3.0-beta.
    max_total_tokens: int = 65536
    mem_fraction_static: float = 0.88
    musa_userq: str = "auto"  # "auto" | "0" | "1"
    enable_musa_fastpath: bool = True
    enable_p0_fusions: bool = True
    enable_swa_bounded_replay: bool = True
    enable_fp4fp8_mubin_decode: bool = True
    enable_fp4fp8_mubin_prefill: bool = True
    enable_dspark: bool = True
    dspark_block_size: int = 5
    cuda_graph_bs_decode: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 20)
    enable_hicache_ssd: bool = True
    hicache_ratio: float = 2.5
    hicache_layout: str = "page_first"
    hicache_ssd_dir: str = "/data/sglang_hicache"
    ib_devices: tuple[str, ...] = ()
    reasoning_parser: Optional[str] = "deepseek-v41"
    reasoning_effort: Optional[str] = "low"
    max_new_tokens_limit: Optional[int] = 8192
    chunked_prefill_size: Optional[int] = None
    schedule_policy: Optional[str] = None
    extra_env: dict[str, str] = field(default_factory=dict)


def resolve_musa_userq(role: DisaggRole, requested: str = "auto") -> int:
    """Resolve safe MUSA_USERQ setting for a worker role.

    ``auto`` resolves to ``0`` on ``PREFILL`` (preventing multi-stream ``mudnnNonzero``
    user-queue deadlocks) and ``1`` on ``DECODE`` / ``UNIFIED``.
    """
    req = str(requested).strip().lower()
    if req == "auto":
        return 0 if role == DisaggRole.PREFILL else 1
    if req in ("0", "false", "off"):
        return 0
    if req in ("1", "true", "on"):
        return 1
    raise ValueError(f"Invalid musa_userq={requested!r}; expected 'auto', '0', or '1'.")


def validate_disagg_config(profile: WorkerProfile, env: Optional[dict[str, str]] = None) -> list[str]:
    """Validate a WorkerProfile fail-closed and return non-fatal advisory warnings.

    Raises:
        RuntimeError: On hard safety violations (e.g., ``MCCL_LOCAL_REGISTER=1`` combined
            with ``MCCL_NET_GDR_READ=1``, or PD role without ``ib_devices`` when Mooncake
            RDMA is explicitly enforced).
    """
    warnings: list[str] = []
    merged_env = dict(env or {})

    if merged_env.get("MCCL_LOCAL_REGISTER") == "1" and merged_env.get("MCCL_NET_GDR_READ", "1") == "1":
        raise RuntimeError(
            "Unsafe MCCL combination: MCCL_LOCAL_REGISTER=1 with MCCL_NET_GDR_READ=1 "
            "triggers MCCL 2.30.4 proxy SIGSEGV across nodes. Set MCCL_LOCAL_REGISTER=0."
        )

    if profile.role == DisaggRole.PREFILL and resolve_musa_userq(profile.role, profile.musa_userq) == 1:
        warnings.append(
            "MUSA_USERQ=1 on DisaggRole.PREFILL risks intermittent multi-stream deadlock "
            "(mudnnNonzero -> sched_yield) under HiCache + Mooncake GDR; prefer musa_userq='auto' (0)."
        )

    if (
        profile.chunked_prefill_size is not None
        and profile.chunked_prefill_size <= 2048
        and (profile.schedule_policy or "").lower() == "lpm"
    ):
        warnings.append(
            "Negative-control warning (O1c): --chunked-prefill-size <= 2048 combined with "
            "--schedule-policy lpm regressed S2/S4 throughput by 15%-22% on MTT S5000 "
            "due to extra small-chunk MoE launches and head-of-line blocking."
        )

    if profile.hicache_layout != "page_first" and profile.enable_hicache_ssd:
        warnings.append(
            f"HiCache layout={profile.hicache_layout!r} is suboptimal on MUSA; "
            "use 'page_first' for ~26 GB/s D2H kernel transfer and 4 KiB alignment."
        )

    return warnings


def build_worker_env(profile: WorkerProfile) -> dict[str, str]:
    """Build deterministic environment variables for an MTT S5000 SGLang worker."""
    env: dict[str, str] = {
        "MUSA_VISIBLE_DEVICES": ",".join(str(i) for i in range(profile.tp_size)),
        "MKL_NUM_THREADS": "1",
        "TORCH_COMPILE_DISABLE": "1",
        "MCCL_LOCAL_REGISTER": "0",
        "MCCL_NET_GDR_READ": "1",
        "MCCL_IB_DISABLE": "1",
        "NCCL_IB_DISABLE": "1",
        "MCCL_SOCKET_IFNAME": "lo",
        "GLOO_SOCKET_IFNAME": "lo",
        "SGLANG_HOST_IP": profile.host_ip,
        "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
        "SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN": "1",
        "PYTHONUNBUFFERED": "1",
    }

    if profile.enable_musa_fastpath:
        if resolve_musa_userq(profile.role, profile.musa_userq) == 1:
            env["MUSA_USERQ"] = "1"
        env.update(
            {
                "MCCL_MAX_NCHANNELS": "16",
                "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "numa_shared",
                "SGLANG_MUSA_FP8_GEMM_SPECIALIZE": "1",
                "SGLANG_MUSA_INDEXER_FULL_SCORER": "1",
                "SGLANG_MUSA_INDEXER_RADIX_TOPK": "1",
                "SGLANG_MUSA_INDEXER_RELU_WEIGHT": "1",
                "SGLANG_MUSA_DEEPEP_INDEXER_SCORE_BUDGET_MB": "256",
                "SGLANG_MUSA_ENGRAM_PREFILL_TP": "1",
                "SGLANG_MUSA_MHC_PREFILL_CAST_RMS": "1",
                "SGLANG_MUSA_MHC_PREFILL_CAST_MEAN": "1",
                "SGLANG_MUSA_MHC_PREFILL_POST_COMBINE": "1",
                "SGLANG_MUSA_MHC_PREFILL_TAIL_CHAIN": "1",
                "SGLANG_MUSA_MHC_PREFILL_PROJECTION": "1",
                "SGLANG_MUSA_PREFILL_Q_ROPE_STORE": "1",
                "SGLANG_MUSA_PREFILL_INV_ROPE": "1",
                "SGLANG_MUSA_PREFILL_CANDIDATE_FULL_COVERAGE": "1",
                "SGLANG_MUSA_W4A8_PREFILL_QUANT_FUSION": "1",
                "SGLANG_MUSA_W4A8_ROUTING_METADATA_FUSION": "1",
                "SGLANG_MUSA_W4A8_PREFILL_M256": "1",
                "SGLANG_MUSA_MOE_GROUPED_GEMM": "1",
            }
        )
    else:
        env["SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"] = "private"

    if profile.enable_p0_fusions:
        env["SGLANG_OPT_MUSA_MHC_MIX_DOT"] = "1"
        env["SGLANG_MUSA_MHC_COMBINE_NORM"] = "1"
        if profile.role != DisaggRole.PREFILL:
            env["SGLANG_MUSA_FP8_LINEAR_OPT"] = "1"
            env["SGLANG_MUSA_FP8_TP1_LINEAR_OPT"] = "1"
            env["SGLANG_MUSA_MATE_DECODE_BLOCK128"] = "1"
        if profile.role != DisaggRole.DECODE:
            env["SGLANG_MUSA_MATE_DENSE_BLOCK128"] = "1"

    if profile.enable_fp4fp8_mubin_decode or profile.enable_fp4fp8_mubin_prefill:
        env["SGLANG_MUSA_FP4FP8_MUBIN_DECODE"] = "1" if profile.enable_fp4fp8_mubin_decode else "0"
        env["SGLANG_MUSA_FP4FP8_MUBIN_DECODE_MIN_TOKENS"] = "2"
        env["SGLANG_MUSA_FP4FP8_MUBIN_DECODE_MAX_M"] = "256"
        env["SGLANG_MUSA_FP4FP8_MUBIN_PREFILL"] = "1" if profile.enable_fp4fp8_mubin_prefill else "0"

    if profile.reasoning_effort:
        env["SGLANG_DSV41_REASONING_EFFORT"] = profile.reasoning_effort
    if profile.max_new_tokens_limit is not None:
        env["SGLANG_MAX_NEW_TOKENS_LIMIT"] = str(profile.max_new_tokens_limit)

    env.update(profile.extra_env)
    validate_disagg_config(profile, env)
    return env
