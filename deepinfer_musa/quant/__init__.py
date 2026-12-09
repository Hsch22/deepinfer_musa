# SPDX-License-Identifier: Apache-2.0
"""MXFP4 (E2M1 + UE8M0) quantization math and MP31 TCE scale factorization."""

from deepinfer_musa.quant.mxfp4 import (
    FP8_E4M3_CLAMP_MAX,
    FP8_E4M3_SAFE_MAX,
    MP31_TCE_E8M0_MAX,
    MP31_TCE_E8M0_MAX_SPAN,
    MP31_TCE_E8M0_MIN,
    audit_e8m0_scales,
    dequantize_e2m1_ref,
    factor_e8m0_scales,
    quantize_activations_fp8_safe,
    reconstruct_e8m0_scales,
)

__all__ = [
    "MP31_TCE_E8M0_MIN",
    "MP31_TCE_E8M0_MAX",
    "MP31_TCE_E8M0_MAX_SPAN",
    "FP8_E4M3_SAFE_MAX",
    "FP8_E4M3_CLAMP_MAX",
    "factor_e8m0_scales",
    "reconstruct_e8m0_scales",
    "audit_e8m0_scales",
    "dequantize_e2m1_ref",
    "quantize_activations_fp8_safe",
]
