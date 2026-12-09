# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for OCP MXFP4 lossless E8M0 scale factorization and FP8 safe-clamp."""

from __future__ import annotations

import unittest

import torch

from deepinfer_musa.quant import (
    FP8_E4M3_CLAMP_MAX,
    MP31_TCE_E8M0_MAX,
    MP31_TCE_E8M0_MIN,
    audit_e8m0_scales,
    dequantize_e2m1_ref,
    factor_e8m0_scales,
    quantize_activations_fp8_safe,
    reconstruct_e8m0_scales,
)


class TestMXFP4Factorization(unittest.TestCase):
    def test_lossless_roundtrip_deep_low_exponents(self) -> None:
        # Realistic Ergo/DSV4.1 range: globally below 122, per-row span <= 11
        g = torch.Generator().manual_seed(7)
        row_bases = torch.randint(97, 116, (4, 64, 1), dtype=torch.int32, generator=g)
        offsets = torch.randint(0, 12, (4, 64, 32), dtype=torch.int32, generator=g)
        scales_u8 = (row_bases + offsets).to(torch.uint8)

        audit = audit_e8m0_scales(scales_u8)
        self.assertTrue(audit["lossless"])
        self.assertEqual(audit["overflow_rows"], 0)
        self.assertLessEqual(audit["max_row_span"], 11)

        res_u8, epi_fp32 = factor_e8m0_scales(scales_u8)
        self.assertGreaterEqual(int(res_u8.min().item()), MP31_TCE_E8M0_MIN)
        self.assertLessEqual(int(res_u8.max().item()), MP31_TCE_E8M0_MAX)

        orig_f32 = torch.pow(2.0, scales_u8.float() - 127.0)
        recon_f32 = reconstruct_e8m0_scales(res_u8, epi_fp32)
        self.assertEqual(float((orig_f32 - recon_f32).abs().max().item()), 0.0)

    def test_fp32_power_of_two_scale_input_matches_u8(self) -> None:
        scales_u8 = torch.tensor([[118, 120, 122, 124], [105, 110, 115, 116]], dtype=torch.uint8)
        scales_f32 = torch.pow(2.0, scales_u8.float() - 127.0)
        res_a, epi_a = factor_e8m0_scales(scales_u8)
        res_b, epi_b = factor_e8m0_scales(scales_f32)
        self.assertTrue(torch.equal(res_a, res_b))
        self.assertTrue(torch.equal(epi_a, epi_b))

    def test_zero_row_and_overflow_audit(self) -> None:
        # Row 0: all zeros; Row 1: span = 12 (overflows [122, 133])
        scales_u8 = torch.tensor([[0, 0, 0, 0], [110, 115, 120, 122]], dtype=torch.uint8)
        audit = audit_e8m0_scales(scales_u8)
        self.assertFalse(audit["lossless"])
        self.assertEqual(audit["overflow_rows"], 1)
        self.assertEqual(audit["zeros"], 4)

        res_u8, epi_fp32 = factor_e8m0_scales(scales_u8)
        self.assertEqual(float(epi_fp32[0].item()), 0.0)
        self.assertTrue(bool((res_u8[0] == 127).all().item()))

    def test_e2m1_low_nibble_even_convention(self) -> None:
        # Low nibble = 0x2 (+1.0), high nibble = 0xE (-4.0); scale = 128 (2^1 = 2.0)
        packed = torch.full((1, 16), 0xE2, dtype=torch.uint8)
        scale = torch.full((1, 1), 128, dtype=torch.uint8)
        deq = dequantize_e2m1_ref(packed, scale)
        self.assertEqual(tuple(deq.shape), (1, 32))
        self.assertTrue(bool((deq[0, 0::2] == 2.0).all().item()))
        self.assertTrue(bool((deq[0, 1::2] == -8.0).all().item()))

    def test_fp8_safe_activation_quantization_no_nan(self) -> None:
        x = torch.tensor([[0.0, 1e-9, -1e4, 1e4], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        xq, scale = quantize_activations_fp8_safe(x)
        self.assertTrue(bool(torch.isfinite(xq.float()).all().item()))
        self.assertLessEqual(float(xq.float().abs().max().item()), FP8_E4M3_CLAMP_MAX)
        self.assertTrue(bool((scale > 0).all().item()))


if __name__ == "__main__":
    unittest.main()
