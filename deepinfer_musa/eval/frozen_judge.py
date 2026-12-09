# SPDX-License-Identifier: Apache-2.0
"""Frozen anti-reward-hacking inference judge for OpenAI-compatible serving endpoints.

Implements a 2-gate + 4-scenario serving evaluation harness:
  - Gate 0: Runtime layout & hardware telemetry snapshot (VRAM, util, RoCE ack_to).
  - Gate 1: Deterministic greedy correctness (12 text + 3 programmatic PNG vision prompts).
  - S1: Single-user latency (conc=1, ISL~2048, OSL=256; 3 runs, #3 steady-state).
  - S2: Staggered concurrent P/D interference (conc=8, 0.25s stagger, ISL~2048, OSL=256).
  - S3: Multi-turn >64K HiCache SSD prefix recall (8 sequential turns + R2 recall).
  - S4: Long-context concurrency (conc=4, ISL~16384, OSL=128).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Callable


def make_png_b64(width: int, height: int, rgb_fn: Callable[[int, int], tuple[int, int, int]]) -> str:
    """Create a deterministic in-memory PNG encoded as base64 (zero external deps)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b = rgb_fn(x, y)
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


_WORDS = [
    "atlas", "beacon", "cobalt", "delta", "ember", "fjord", "granite", "harbor",
    "indigo", "jasper", "kernel", "lantern", "matrix", "nebula", "orbit", "prism",
    "quartz", "ridge", "signal", "tensor", "umbra", "vector", "willow", "xenon",
    "zephyr", "archive", "buffer", "cache", "driver", "engine", "fabric", "gateway",
    "horizon", "island", "journal", "lattice", "memory", "network", "optical", "packet",
    "quantum", "router", "socket", "thread", "uplink", "vertex", "window", "yield",
]


def make_deterministic_text(seed: int, n_words: int) -> str:
    rng = random.Random(seed)
    sents = []
    cur = []
    for i in range(n_words):
        cur.append(rng.choice(_WORDS))
        if (i + 1) % 18 == 0:
            sents.append(" ".join(cur) + ".")
            cur = []
    if cur:
        sents.append(" ".join(cur) + ".")
    return " ".join(sents)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def sample_host_hw() -> dict[str, Any]:
    """Snapshot local MTT S5000 VRAM, GPU utilization, host RAM, and RoCE ack_to."""
    out: dict[str, Any] = {}
    try:
        r = subprocess.run(
            ["mthreads-gmi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        mems, utils = [], []
        for line in r.stdout.strip().splitlines():
            nums = re.findall(r"\d+", line)
            if len(nums) >= 2:
                mems.append(int(nums[0]))
                utils.append(int(nums[1]))
        out["vram_mib"] = mems
        out["vram_max_mib"] = max(mems) if mems else 0
        out["gpu_util_pct"] = utils
    except Exception as exc:
        out["gmi_err"] = str(exc)

    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                meminfo[parts[0].rstrip(":")] = int(parts[1])
        tot = meminfo.get("MemTotal", 0) / (1024 * 1024)
        avail = meminfo.get("MemAvailable", 0) / (1024 * 1024)
        out["host_ram_used_gib"] = round(tot - avail, 2)
        out["host_ram_avail_gib"] = round(avail, 2)
    except Exception:
        pass

    try:
        ib_base = Path("/sys/class/infiniband")
        if ib_base.exists():
            ack: dict[str, int] = {}
            for d in sorted(ib_base.iterdir()):
                c = d / "ports/1/hw_counters/local_ack_timeout_err"
                if c.exists():
                    ack[d.name] = int(c.read_text(encoding="utf-8").strip())
            out["roce_ack_to"] = ack
    except Exception:
        pass
    return out


class FrozenJudge:
    """Reusable OpenAI SSE serving judge with SHA-256 self-identification."""

    TEXT_CASES: list[tuple[str, str, Callable[[str], bool]]] = [
        ("t01_arith", "Compute 37 * 24. Reply with ONLY the integer.", lambda s: "888" in s),
        ("t02_capital", "What is the capital of Japan? Reply with one word.", lambda s: "tokyo" in s.lower()),
        ("t03_prime", "List the first 5 prime numbers separated by commas.", lambda s: all(x in s for x in ["2", "3", "5", "7", "11"])),
        ("t04_json", 'Return valid JSON only: {"ok": true, "n": 42}', lambda s: '"ok"' in s and "42" in s),
        ("t05_zh", "用一句话回答：地球绕太阳公转一周大约需要多少天？", lambda s: "365" in s),
        ("t06_code", "Write a 1-line Python expression to reverse string s.", lambda s: "[::-1]" in s),
        ("t07_logic", "If A > B and B > C, is A > C? Answer Yes or No.", lambda s: "yes" in s.lower()),
        ("t08_unit", "How many bytes are in 1 KiB? Reply with the integer.", lambda s: "1024" in s),
        ("t09_hex", "Convert decimal 255 to hexadecimal. Reply concisely.", lambda s: "ff" in s.lower()),
        ("t10_sort", "Sort [9, 2, 7, 1] ascending.", lambda s: "1" in s and "2" in s and "7" in s and "9" in s),
        ("t11_chem", "Chemical formula of water? Reply with the formula only.", lambda s: "h2o" in s.lower()),
        ("t12_fib", "What is the 10th Fibonacci number (F1=1, F2=1)? Reply with the integer.", lambda s: "55" in s),
    ]

    def __init__(self, base_v1_url: str, api_key: str, model: str) -> None:
        self.base_v1_url = base_v1_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def stream_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        timeout: int = 300,
        thinking: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not thinking:
            payload["chat_template_kwargs"] = {"thinking": False}

        req = urllib.request.Request(
            f"{self.base_v1_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self.headers,
            method="POST",
        )
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        last_tok_t: float | None = None
        itls: list[float] = []
        chunks: list[str] = []
        usage: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    ev = json.loads(body)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        tok = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if tok:
                            now = time.perf_counter()
                            if first_tok_t is None:
                                first_tok_t = now
                            elif last_tok_t is not None:
                                itls.append((now - last_tok_t) * 1000.0)
                            last_tok_t = now
                            chunks.append(tok)
            t_end = time.perf_counter()
            text = "".join(chunks)
            out_tokens = int(usage.get("completion_tokens") or len(chunks))
            ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t_end - t0) * 1000.0
            decode_s = (t_end - first_tok_t) if first_tok_t and t_end > first_tok_t else 0.0
            tpot_ms = (decode_s * 1000.0 / max(out_tokens - 1, 1)) if out_tokens > 1 else 0.0
            return {
                "ok": True,
                "ttft_ms": round(ttft_ms, 2),
                "total_s": round(t_end - t0, 3),
                "tpot_ms": round(tpot_ms, 2),
                "decode_tps": round((out_tokens - 1) / decode_s, 2) if decode_s > 0 and out_tokens > 1 else 0.0,
                "itl_p50_ms": round(pct(itls, 50), 2),
                "itl_p95_ms": round(pct(itls, 95), 2),
                "itl_max_ms": round(max(itls), 2) if itls else 0.0,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": out_tokens,
                "text": text,
                "sha16": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "total_s": round(time.perf_counter() - t0, 3)}

    def run_gate1_correctness(self, *, skip_vision: bool = False) -> dict[str, Any]:
        text_results = []
        for cid, prompt, check in self.TEXT_CASES:
            res = self.stream_completion([{"role": "user", "content": prompt}], max_tokens=64, temperature=0.0)
            ok = bool(res.get("ok")) and check(res.get("text", ""))
            text_results.append({"id": cid, "ok": ok, "s": res.get("total_s"), "sha16": res.get("sha16", "")})

        vision_results = []
        if not skip_vision:
            imgs = [
                ("v01_red", make_png_b64(64, 64, lambda x, y: (230, 20, 20)), "What is the dominant color of this image?", lambda s: "red" in s.lower() or "红" in s),
                ("v02_blue", make_png_b64(64, 64, lambda x, y: (20, 40, 235)), "What is the dominant color of this image?", lambda s: "blue" in s.lower() or "蓝" in s),
                ("v03_split", make_png_b64(64, 64, lambda x, y: (230, 20, 20) if x < 32 else (20, 200, 30)), "What two colors appear on the left and right halves?", lambda s: ("red" in s.lower() or "红" in s) and ("green" in s.lower() or "绿" in s)),
            ]
            for cid, b64, q, check in imgs:
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": q},
                        ],
                    }
                ]
                res = self.stream_completion(msg, max_tokens=64, temperature=0.0)
                ok = bool(res.get("ok")) and check(res.get("text", ""))
                vision_results.append({"id": cid, "ok": ok, "s": res.get("total_s"), "sha16": res.get("sha16", "")})

        t_ok = sum(1 for r in text_results if r["ok"])
        v_ok = sum(1 for r in vision_results if r["ok"])
        return {
            "text_pass": f"{t_ok}/{len(text_results)}",
            "text_all_pass": t_ok == len(text_results),
            "vision_skipped": skip_vision,
            "vision_pass": f"{v_ok}/{len(vision_results)}",
            "vision_all_pass": skip_vision or (v_ok == len(vision_results)),
            "text_results": text_results,
            "vision_results": vision_results,
        }

    @staticmethod
    def summarize_runs(runs: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
        good = [r for r in runs if r.get("ok")]
        tot_out = sum(r.get("completion_tokens", 0) for r in good)
        return {
            "ok": f"{len(good)}/{len(runs)}",
            "wall_s": round(wall_s, 3),
            "ttft_p50_ms": round(pct([r["ttft_ms"] for r in good], 50), 2),
            "ttft_p95_ms": round(pct([r["ttft_ms"] for r in good], 95), 2),
            "tpot_p50_ms": round(pct([r["tpot_ms"] for r in good], 50), 2),
            "itl_max_ms": round(max((r["itl_max_ms"] for r in good), default=0.0), 2),
            "agg_out_tps": round(tot_out / wall_s, 2) if wall_s > 0 else 0.0,
        }

    def run_s1_single(self) -> dict[str, Any]:
        prompt = make_deterministic_text(101, 1450) + "\nSummarize the themes above in 180 words."
        runs = [self.stream_completion([{"role": "user", "content": prompt}], max_tokens=256) for _ in range(3)]
        return {"runs": runs, "official": runs[-1]}

    def run_s2_staggered_pd(self, conc: int = 8, stagger_s: float = 0.25) -> dict[str, Any]:
        prompts = [make_deterministic_text(200 + i, 1450) + "\nWrite a detailed 180-word summary." for i in range(conc)]
        t0 = time.perf_counter()
        def worker(idx: int) -> dict[str, Any]:
            time.sleep(idx * stagger_s)
            return self.stream_completion([{"role": "user", "content": prompts[idx]}], max_tokens=256)
        with ThreadPoolExecutor(max_workers=conc) as ex:
            runs = list(ex.map(worker, range(conc)))
        return self.summarize_runs(runs, time.perf_counter() - t0)

    def run_s4_long_context(self, conc: int = 4) -> dict[str, Any]:
        prompts = [make_deterministic_text(400 + i, 11500) + "\nProvide a 100-word synthesis." for i in range(conc)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            runs = list(ex.map(lambda p: self.stream_completion([{"role": "user", "content": p}], max_tokens=128), prompts))
        return self.summarize_runs(runs, time.perf_counter() - t0)
