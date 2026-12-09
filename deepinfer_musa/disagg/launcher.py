# SPDX-License-Identifier: Apache-2.0
"""Programmatic command builders for SGLang-MUSA PD-disaggregated clusters (1P:1D / 1P:2D)."""

from __future__ import annotations

import json
from typing import Sequence

from deepinfer_musa.disagg.policy import DisaggRole, WorkerProfile


def build_sglang_worker_command(
    profile: WorkerProfile,
    *,
    api_key: str = "YOUR_API_KEY",
    attention_backend: str = "dsv4",
    disagg_ib_device_str: str = "",
) -> list[str]:
    """Generate the canonical ``python3 -m sglang.launch_server`` argument list."""
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        profile.model_path,
        "--served-model-name",
        profile.served_model_name,
        "--trust-remote-code",
        "--device",
        "musa",
        "--tp-size",
        str(profile.tp_size),
        "--ep-size",
        str(profile.ep_size),
        "--attention-backend",
        attention_backend,
        "--moe-runner-backend",
        "triton",
        "--mem-fraction-static",
        str(profile.mem_fraction_static),
        "--context-length",
        str(profile.context_length),
        "--max-total-tokens",
        str(profile.max_total_tokens),
        "--watchdog-timeout",
        "1800",
        "--host",
        "0.0.0.0",
        "--port",
        str(profile.port),
        "--api-key",
        api_key,
    ]

    if profile.enable_dspark:
        cmd += [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-dspark-block-size",
            str(profile.dspark_block_size),
            "--cuda-graph-bs-decode",
            *[str(b) for b in profile.cuda_graph_bs_decode],
        ]
    else:
        cmd += ["--cuda-graph-max-bs-decode", "32"]

    if profile.enable_swa_bounded_replay and profile.role != DisaggRole.DECODE:
        cmd.append("--enable-decoder-swa-bounded-replay")

    if profile.enable_hicache_ssd and profile.role != DisaggRole.DECODE:
        cmd += [
            "--enable-hierarchical-cache",
            "--hicache-ratio",
            str(profile.hicache_ratio),
            "--hicache-mem-layout",
            profile.hicache_layout,
            "--hicache-storage-backend",
            "file",
            "--hicache-storage-backend-extra-config",
            json.dumps({"file_path": profile.hicache_ssd_dir}),
        ]

    if profile.role != DisaggRole.UNIFIED:
        cmd += [
            "--disaggregation-mode",
            profile.role.value,
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(profile.bootstrap_port),
        ]
        ib_str = disagg_ib_device_str or ",".join(profile.ib_devices)
        if ib_str:
            cmd += ["--disaggregation-ib-device", ib_str]

    if profile.reasoning_parser:
        cmd += ["--reasoning-parser", profile.reasoning_parser]
    if profile.reasoning_effort:
        cmd += [
            "--default-chat-template-kwargs",
            json.dumps({"thinking": True, "reasoning_effort": profile.reasoning_effort}),
        ]

    return cmd


def build_router_command(
    prefill_endpoints: Sequence[tuple[str, int]],
    decode_endpoints: Sequence[str],
    *,
    host: str = "0.0.0.0",
    port: int = 30000,
    prefill_policy: str = "cache_aware",
    decode_policy: str = "power_of_two",
) -> list[str]:
    """Generate the SGLang mini-lb / PD router command for 1P:1D or 1P:ND topologies."""
    if not prefill_endpoints or not decode_endpoints:
        raise ValueError("Both prefill_endpoints and decode_endpoints must be non-empty.")
    cmd = [
        "python3",
        "-m",
        "sglang_router.launch_router",
        "--pd-disaggregation",
        "--host",
        host,
        "--port",
        str(port),
        "--prefill-policy",
        prefill_policy,
        "--decode-policy",
        decode_policy,
    ]
    for url, bport in prefill_endpoints:
        cmd += ["--prefill", url, str(bport)]
    for url in decode_endpoints:
        cmd += ["--decode", url]
    return cmd
