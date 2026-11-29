"""
fleet-invariant-ops
===================

Hardware-agnostic, bit-exact batch- and fleet-invariant GPU operators,
F2 reduction-schedule verification, and canonical NVLink/RDMA collectives.

100% drop-in compatible with `thinking-machines-lab/batch_invariant_ops`:

    from fleet_invariant_ops import set_batch_invariant_mode
    with set_batch_invariant_mode(True):
        out = model(x)
"""

from __future__ import annotations

import importlib
from typing import Any

from .attention import (
    CANONICAL_ATTENTION_BLOCK_SIZE,
    BatchInvariantFlashDecodeWorkspace,
    flashdecode_gqa_bi_forward,
    get_batch_invariant_attention_block_size,
)
from .ops import (
    CANONICAL_BK,
    batch_invariant_addmm,
    batch_invariant_bmm,
    batch_invariant_fused_add_rmsnorm,
    batch_invariant_linear,
    batch_invariant_log_softmax,
    batch_invariant_mean,
    batch_invariant_mm,
    batch_invariant_rmsnorm,
    batch_invariant_softmax,
    batch_invariant_swiglu,
    build_coset_schedule,
    canonical_slab_plan,
    disable_batch_invariant_mode,
    discover_silicon_atom_cosets,
    enable_batch_invariant_mode,
    filter_coset_configs,
    init_fleet_invariant_ops,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)

__version__ = "0.1.0"

_LAZY_SUBMODULES = frozenset({"verify", "collectives", "moe", "hybrid", "vllm_backend"})

_LAZY_SYMBOL_TO_MODULE: dict[str, str] = {
    "batch_invariant_grouped_moe_swiglu": "moe",
    "patch_hf_moe_modules": "moe",
    "unpatch_hf_moe_modules": "moe",
    "batch_invariant_attn_res": "hybrid",
    "batch_invariant_causal_conv1d": "hybrid",
    "batch_invariant_gated_deltanet": "hybrid",
    "batch_invariant_hf_attention_forward": "hybrid",
    "batch_invariant_rmsnorm_fast": "hybrid",
    "patch_hf_hybrid_modules": "hybrid",
    "unpatch_hf_hybrid_modules": "hybrid",
    "disable_vllm_fleet_invariant_mode": "vllm_backend",
    "enable_vllm_fleet_invariant_mode": "vllm_backend",
    "fleet_packed_paged_attention_forward": "vllm_backend",
    "vllm_fleet_invariant_mode": "vllm_backend",
    "warmup_vllm_gemm_cache": "vllm_backend",
    "warmup_vllm_gemm_cache_from_model": "vllm_backend",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve and cache optional submodules and model/serving entry points."""
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    mod_name = _LAZY_SYMBOL_TO_MODULE.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANONICAL_ATTENTION_BLOCK_SIZE",
    "CANONICAL_BK",
    "BatchInvariantFlashDecodeWorkspace",
    "__version__",
    "batch_invariant_addmm",
    "batch_invariant_attn_res",
    "batch_invariant_bmm",
    "batch_invariant_causal_conv1d",
    "batch_invariant_fused_add_rmsnorm",
    "batch_invariant_gated_deltanet",
    "batch_invariant_grouped_moe_swiglu",
    "batch_invariant_hf_attention_forward",
    "batch_invariant_linear",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_mm",
    "batch_invariant_rmsnorm",
    "batch_invariant_rmsnorm_fast",
    "batch_invariant_softmax",
    "batch_invariant_swiglu",
    "build_coset_schedule",
    "canonical_slab_plan",
    "collectives",
    "disable_batch_invariant_mode",
    "disable_vllm_fleet_invariant_mode",
    "discover_silicon_atom_cosets",
    "enable_batch_invariant_mode",
    "enable_vllm_fleet_invariant_mode",
    "filter_coset_configs",
    "flashdecode_gqa_bi_forward",
    "fleet_packed_paged_attention_forward",
    "get_batch_invariant_attention_block_size",
    "hybrid",
    "init_fleet_invariant_ops",
    "is_batch_invariant_mode_enabled",
    "moe",
    "patch_hf_hybrid_modules",
    "patch_hf_moe_modules",
    "set_batch_invariant_mode",
    "unpatch_hf_hybrid_modules",
    "unpatch_hf_moe_modules",
    "verify",
    "vllm_backend",
    "vllm_fleet_invariant_mode",
    "warmup_vllm_gemm_cache",
    "warmup_vllm_gemm_cache_from_model",
]
