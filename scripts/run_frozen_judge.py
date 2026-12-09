#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI wrapper around deepinfer_musa.eval.FrozenJudge for OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from deepinfer_musa.eval import FrozenJudge, sample_host_hw


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen Anti-Reward-Hacking Inference Judge")
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--scenarios", nargs="+", default=["gate1", "s1", "s2", "s4"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    judge = FrozenJudge(args.url, args.api_key, args.model)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "tag": args.tag,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_sha256": sha,
        "url": args.url,
        "hw_before": sample_host_hw(),
    }
    if "gate1" in args.scenarios:
        report["gate1_correctness"] = judge.run_gate1_correctness(skip_vision=args.skip_vision)
    if "s1" in args.scenarios:
        report["s1_single"] = judge.run_s1_single()
    if "s2" in args.scenarios:
        report["s2_staggered_c8"] = judge.run_s2_staggered_pd()
    if "s4" in args.scenarios:
        report["s4_long_16k_c4"] = judge.run_s4_long_context()
    report["hw_after"] = sample_host_hw()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[FrozenJudge] Saved report to {out_path}")


if __name__ == "__main__":
    main()
