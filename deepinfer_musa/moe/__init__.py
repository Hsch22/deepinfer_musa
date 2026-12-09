# SPDX-License-Identifier: Apache-2.0
"""General MP31 TCE FP4xFP8 MUBIN MoE runner for gated (SiLU) and non-gated (ReLU^2) MoE."""

from deepinfer_musa.moe.fp4fp8_mubin import (
    FP4FP8MubinMoERunner,
    MaskedWorkspacePool,
    MoEActivation,
    can_use_fp4fp8_mubin,
)

__all__ = [
    "MoEActivation",
    "MaskedWorkspacePool",
    "FP4FP8MubinMoERunner",
    "can_use_fp4fp8_mubin",
]
