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

_LAZY_SUBMODULES = frozenset(
    {
        "asymmetric_general",
        "collectives",
        "hybrid",
        "mla",
        "moe",
        "strahler_gemm",
        "swa",
        "verify",
        "vllm_backend",
    }
)

_LAZY_SYMBOL_TO_MODULE: dict[str, str] = {
    "batch_invariant_grouped_moe_swiglu": "moe",
    "patch_hf_moe_modules": "moe",
    "unpatch_hf_moe_modules": "moe",
    "batch_invariant_attn_res": "hybrid",
    "batch_invariant_causal_conv1d": "hybrid",
    "batch_invariant_gated_deltanet": "hybrid",
    "batch_invariant_hf_attention_forward": "hybrid",
    "patch_hf_hybrid_modules": "hybrid",
    "unpatch_hf_hybrid_modules": "hybrid",
    "disable_vllm_fleet_invariant_mode": "vllm_backend",
    "enable_vllm_fleet_invariant_mode": "vllm_backend",
    "fleet_packed_paged_attention_forward": "vllm_backend",
    "vllm_fleet_invariant_mode": "vllm_backend",
    "warmup_vllm_gemm_cache": "vllm_backend",
    "warmup_vllm_gemm_cache_from_model": "vllm_backend",
    # Track A: Asymmetric MLA + L2 Split-KV + MoE Top-k Replay Tape
    "CANONICAL_MLA_PAGE_SIZE": "mla",
    "CANONICAL_MLA_SPLIT_SIZE": "mla",
    "AsymmetricMLAFn": "mla",
    "MLAPrimalCacheTape": "mla",
    "MoETopKReplayTape": "mla",
    "asymmetric_linear": "mla",
    "asymmetric_log_softmax": "mla",
    "asymmetric_mla_attention": "mla",
    "can_use_flash_mla_cuda": "mla",
    "get_mla_dispatch_plan": "mla",
    "load_flash_mla_extension": "mla",
    "mla_absorbed_forward": "mla",
    # Track B: Block-MMA Ring SWA + Two-Sweep 32K Chunked Trainer
    "SWA_BLOCK_N": "swa",
    "SWARingKVCache": "swa",
    "SWAStackModel": "swa",
    "SWATransformerBlock": "swa",
    "TwoSweepChunkedSWATrainer": "swa",
    "TwoSweepStats": "swa",
    "swa_forward": "swa",
    "swa_ring_num_pages": "swa",
    # Track C: Streaming Horton-Strahler S=16 CUDA/PTX Butterfly GEMM & SwapAB F2 Probe
    "compute_strahler_slab_spec": "strahler_gemm",
    "load_strahler_extension": "strahler_gemm",
    "run_swapab_f2_repair_probe": "strahler_gemm",
    "strahler_butterfly_linear": "strahler_gemm",
    "strahler_butterfly_mm": "strahler_gemm",
    # Track D: General Class III/IV Dual-Factorization (GDN/SSD, ControlTape, LoRA, Verifiable Audit)
    "AsymmetricAdaptiveLoopBlock": "asymmetric_general",
    "AsymmetricGatedDeltaNetFn": "asymmetric_general",
    "AsymmetricLoRALinearFn": "asymmetric_general",
    "AsymmetricMamba2SSDFn": "asymmetric_general",
    "AsymmetricMoEBlock": "asymmetric_general",
    "AsymmetricSparseAttentionBlock": "asymmetric_general",
    "AuditDisputeReport": "asymmetric_general",
    "DeterministicControlTape": "asymmetric_general",
    "MerkleCommitmentTree": "asymmetric_general",
    "OptimisticInferenceAuditor": "asymmetric_general",
    "asymmetric_checkpoint": "asymmetric_general",
    "asymmetric_gated_deltanet": "asymmetric_general",
    "asymmetric_lora_linear": "asymmetric_general",
    "asymmetric_mamba2_ssd": "asymmetric_general",
    "canonical_gated_deltanet_chunk_snap": "asymmetric_general",
    "canonical_mamba2_ssd_chunk_snap": "asymmetric_general",
    "compute_layer_commitment": "asymmetric_general",
    "gdn_wy_parallel_backward": "asymmetric_general",
    "gdn_wy_parallel_forward_unconstrained": "asymmetric_general",
    "gpu_row_sha256": "asymmetric_general",
    "gpu_tree_sha256_commit": "asymmetric_general",
    "mamba2_ssd_parallel_backward": "asymmetric_general",
    "row_digests_to_bytes": "asymmetric_general",
    "triton_seq_gated_deltanet_backward": "asymmetric_general",
    "two_sweep_chunked_gated_deltanet": "asymmetric_general",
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
    "CANONICAL_MLA_PAGE_SIZE",
    "CANONICAL_MLA_SPLIT_SIZE",
    "SWA_BLOCK_N",
    "AsymmetricAdaptiveLoopBlock",
    "AsymmetricGatedDeltaNetFn",
    "AsymmetricLoRALinearFn",
    "AsymmetricMLAFn",
    "AsymmetricMamba2SSDFn",
    "AsymmetricMoEBlock",
    "AsymmetricSparseAttentionBlock",
    "AuditDisputeReport",
    "BatchInvariantFlashDecodeWorkspace",
    "DeterministicControlTape",
    "MLAPrimalCacheTape",
    "MerkleCommitmentTree",
    "MoETopKReplayTape",
    "OptimisticInferenceAuditor",
    "SWARingKVCache",
    "SWAStackModel",
    "SWATransformerBlock",
    "TwoSweepChunkedSWATrainer",
    "TwoSweepStats",
    "__version__",
    "asymmetric_checkpoint",
    "asymmetric_gated_deltanet",
    "asymmetric_general",
    "asymmetric_linear",
    "asymmetric_log_softmax",
    "asymmetric_lora_linear",
    "asymmetric_mamba2_ssd",
    "asymmetric_mla_attention",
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
    "batch_invariant_softmax",
    "batch_invariant_swiglu",
    "build_coset_schedule",
    "can_use_flash_mla_cuda",
    "canonical_gated_deltanet_chunk_snap",
    "canonical_mamba2_ssd_chunk_snap",
    "canonical_slab_plan",
    "collectives",
    "compute_layer_commitment",
    "compute_strahler_slab_spec",
    "disable_batch_invariant_mode",
    "disable_vllm_fleet_invariant_mode",
    "discover_silicon_atom_cosets",
    "enable_batch_invariant_mode",
    "enable_vllm_fleet_invariant_mode",
    "filter_coset_configs",
    "flashdecode_gqa_bi_forward",
    "fleet_packed_paged_attention_forward",
    "gdn_wy_parallel_backward",
    "gdn_wy_parallel_forward_unconstrained",
    "get_batch_invariant_attention_block_size",
    "get_mla_dispatch_plan",
    "gpu_row_sha256",
    "gpu_tree_sha256_commit",
    "hybrid",
    "init_fleet_invariant_ops",
    "is_batch_invariant_mode_enabled",
    "load_flash_mla_extension",
    "load_strahler_extension",
    "mamba2_ssd_parallel_backward",
    "mla",
    "mla_absorbed_forward",
    "moe",
    "patch_hf_hybrid_modules",
    "patch_hf_moe_modules",
    "row_digests_to_bytes",
    "run_swapab_f2_repair_probe",
    "set_batch_invariant_mode",
    "strahler_butterfly_linear",
    "strahler_butterfly_mm",
    "strahler_gemm",
    "swa",
    "swa_forward",
    "swa_ring_num_pages",
    "triton_seq_gated_deltanet_backward",
    "two_sweep_chunked_gated_deltanet",
    "unpatch_hf_hybrid_modules",
    "unpatch_hf_moe_modules",
    "verify",
    "vllm_backend",
    "vllm_fleet_invariant_mode",
    "warmup_vllm_gemm_cache",
    "warmup_vllm_gemm_cache_from_model",
]
