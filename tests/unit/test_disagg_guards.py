# SPDX-License-Identifier: Apache-2.0
"""Offline unit & negative-control tests for PD disaggregation guards, scripts, and JSONs."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unittest

from deepinfer_musa.disagg import (
    DisaggRole,
    WorkerProfile,
    build_router_command,
    build_sglang_worker_command,
    build_worker_env,
    resolve_musa_userq,
    validate_disagg_config,
)
from deepinfer_musa.eval import make_deterministic_text, make_png_b64

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestDisaggPoliciesAndGuards(unittest.TestCase):
    def test_musa_userq_auto_prevents_prefill_deadlock(self) -> None:
        self.assertEqual(resolve_musa_userq(DisaggRole.PREFILL, "auto"), 0)
        self.assertEqual(resolve_musa_userq(DisaggRole.DECODE, "auto"), 1)
        self.assertEqual(resolve_musa_userq(DisaggRole.UNIFIED, "auto"), 1)
        with self.assertRaises(ValueError):
            resolve_musa_userq(DisaggRole.DECODE, "invalid")

    def test_role_scoped_env_and_p0_fusions(self) -> None:
        p = WorkerProfile(model_path="/models/dsv41", role=DisaggRole.PREFILL, port=30011)
        d = WorkerProfile(model_path="/models/dsv41", role=DisaggRole.DECODE, port=30002)
        env_p = build_worker_env(p)
        env_d = build_worker_env(d)

        self.assertNotIn("MUSA_USERQ", env_p)
        self.assertEqual(env_d.get("MUSA_USERQ"), "1")
        self.assertEqual(env_p["MCCL_LOCAL_REGISTER"], "0")
        self.assertEqual(env_p["SGLANG_MUSA_MATE_DENSE_BLOCK128"], "1")
        self.assertNotIn("SGLANG_MUSA_MATE_DECODE_BLOCK128", env_p)
        self.assertEqual(env_d["SGLANG_MUSA_MATE_DECODE_BLOCK128"], "1")
        self.assertNotIn("SGLANG_MUSA_MATE_DENSE_BLOCK128", env_d)

    def test_fail_closed_mccl_local_register_guard(self) -> None:
        bad = WorkerProfile(
            model_path="/models/dsv41",
            role=DisaggRole.DECODE,
            extra_env={"MCCL_LOCAL_REGISTER": "1", "MCCL_NET_GDR_READ": "1"},
        )
        with self.assertRaises(RuntimeError):
            build_worker_env(bad)

    def test_o1c_negative_control_warning(self) -> None:
        neg = WorkerProfile(
            model_path="/models/dsv41",
            role=DisaggRole.UNIFIED,
            chunked_prefill_size=2048,
            schedule_policy="lpm",
        )
        warnings = validate_disagg_config(neg)
        self.assertTrue(any("O1c" in w for w in warnings))

    def test_worker_and_router_command_builders(self) -> None:
        p = WorkerProfile(
            model_path="/models/dsv41",
            role=DisaggRole.PREFILL,
            port=30011,
            ib_devices=("mlx5_0", "mlx5_1"),
        )
        cmd = build_sglang_worker_command(p)
        self.assertIn("--disaggregation-mode", cmd)
        self.assertIn("prefill", cmd)
        self.assertIn("--enable-decoder-swa-bounded-replay", cmd)
        self.assertIn("mlx5_0,mlx5_1", cmd)

        rcmd = build_router_command(
            [("http://10.0.0.1:30011", 8998)],
            ["http://10.0.0.2:30002", "http://10.0.0.3:30002"],
        )
        self.assertIn("--pd-disaggregation", rcmd)
        self.assertIn("power_of_two", rcmd)

    def test_frozen_judge_helpers_deterministic(self) -> None:
        t1 = make_deterministic_text(101, 40)
        t2 = make_deterministic_text(101, 40)
        self.assertEqual(t1, t2)
        png = make_png_b64(16, 16, lambda x, y: (200, 10, 10))
        self.assertTrue(len(png) > 40)

    def test_benchmarks_and_scripts_integrity(self) -> None:
        bdir = REPO_ROOT / "benchmarks"
        jsons = sorted(p for p in bdir.glob("*.json") if not p.name.startswith("."))
        self.assertGreaterEqual(len(jsons), 10)
        for jf in jsons:
            data = json.loads(jf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

        for sh in sorted((REPO_ROOT / "recipes").rglob("*.sh")):
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{sh}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
