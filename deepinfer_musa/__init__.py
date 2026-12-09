# SPDX-License-Identifier: Apache-2.0
"""deepinfer_musa: General MXFP4 TCE MoE & PD-Disaggregated Inference Framework for MTT S5000."""

from __future__ import annotations

from deepinfer_musa.disagg.policy import (
    DisaggRole,
    WorkerProfile,
    build_worker_env,
    resolve_musa_userq,
    validate_disagg_config,
)
from deepinfer_musa.quant.mxfp4 import (
    FP8_E4M3_CLAMP_MAX,
    FP8_E4M3_SAFE_MAX,
    MP31_TCE_E8M0_MAX,
    MP31_TCE_E8M0_MAX_SPAN,
    MP31_TCE_E8M0_MIN,
    audit_e8m0_scales,
    dequantize_e2m1_ref,
    factor_e8m0_scales,
    reconstruct_e8m0_scales,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "MP31_TCE_E8M0_MIN",
    "MP31_TCE_E8M0_MAX",
    "MP31_TCE_E8M0_MAX_SPAN",
    "FP8_E4M3_SAFE_MAX",
    "FP8_E4M3_CLAMP_MAX",
    "factor_e8m0_scales",
    "reconstruct_e8m0_scales",
    "audit_e8m0_scales",
    "dequantize_e2m1_ref",
    "DisaggRole",
    "WorkerProfile",
    "resolve_musa_userq",
    "build_worker_env",
    "validate_disagg_config",
]
