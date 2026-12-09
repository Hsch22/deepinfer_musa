#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sanitized Mooncake RoCEv2 cross-node KV RDMA bandwidth & ack_to audit script."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


def read_ack_timeout(ib_dev: str) -> int:
    p = Path(f"/sys/class/infiniband/{ib_dev}/ports/1/hw_counters/local_ack_timeout_err")
    return int(p.read_text(encoding="utf-8").strip()) if p.exists() else -1


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Mooncake RoCEv2 cross-node RDMA transfer on MTT S5000")
    ap.add_argument("--role", choices=["server", "client"], required=True)
    ap.add_argument("--local-ip", required=True)
    ap.add_argument("--peer-ip", default="")
    ap.add_argument("--ib-dev", default="mlx5_0")
    ap.add_argument("--sizes-mb", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from mooncake.engine import TransferEngine  # type: ignore[import-not-found]
    import torch
    import torch_musa  # noqa: F401

    engine = TransferEngine()
    rc = engine.initialize(args.local_ip, "P2PHANDSHAKE", "rdma", args.ib_dev)
    if rc != 0:
        raise RuntimeError(f"TransferEngine.initialize failed rc={rc}")

    ack_before = read_ack_timeout(args.ib_dev)
    max_bytes = max(args.sizes_mb) * 1024 * 1024
    buf = torch.empty((max_bytes,), dtype=torch.uint8, device="musa:0")
    if engine.register_memory(buf.data_ptr(), max_bytes) != 0:
        raise RuntimeError("register_memory failed")

    if args.role == "server":
        print(f"[mooncake-server] Ready on {args.local_ip} dev={args.ib_dev} ptr={hex(buf.data_ptr())}", flush=True)
        while True:
            time.sleep(10)

    results = []
    for sz_mb in args.sizes_mb:
        nbytes = sz_mb * 1024 * 1024
        src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="musa:0")
        buf[:nbytes].copy_(src)
        torch.musa.synchronize()
        times = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            ret = engine.transfer_sync_write(args.peer_ip, buf.data_ptr(), buf.data_ptr(), nbytes)
            if ret != 0:
                raise RuntimeError(f"transfer_sync_write failed rc={ret}")
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        p50 = times[len(times) // 2]
        bw = (nbytes / 1e9) / (p50 / 1000.0)
        results.append(
            {
                "size_mb": sz_mb,
                "sha16": hashlib.sha256(src[:4096].cpu().numpy().tobytes()).hexdigest()[:16],
                "p50_ms": round(p50, 3),
                "bw_GB_s": round(bw, 2),
                "est_8rail_GB_s": round(bw * 8.0, 2),
            }
        )
        print(f"size={sz_mb:4d} MB | p50={p50:6.3f} ms | 1-rail={bw:5.2f} GB/s | est 8-rail={bw*8:6.2f} GB/s")

    ack_after = read_ack_timeout(args.ib_dev)
    report = {
        "protocol": "rdma",
        "ib_dev": args.ib_dev,
        "ack_to_before": ack_before,
        "ack_to_after": ack_after,
        "delta_ack_to": (ack_after - ack_before) if ack_before >= 0 and ack_after >= 0 else -1,
        "results": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
