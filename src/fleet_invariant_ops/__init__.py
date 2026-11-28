"""
fleet-invariant-ops
===================

Hardware-agnostic, bit-exact batch- and fleet-invariant GPU operators,
F2 reduction-schedule verification, and canonical NVLink collectives.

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
    batch_invariant_linear,
    batch_invariant_log_softmax,
    batch_invariant_mean,
    batch_invariant_mm,
    batch_invariant_rmsnorm,
    build_coset_schedule,
    canonical_slab_plan,
    disable_batch_invariant_mode,
    discover_silicon_atom_cosets,
    enable_batch_invariant_mode,
    filter_coset_configs,
    filter_v5_configs,
    init_fleet_invariant_ops,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
    set_fleet_invariant_mode,
)

__version__ = "0.5.2"


def __getattr__(name: str) -> Any:
    """Lazily expose `verify` and `collectives` subpackages on attribute access."""
    if name in ("verify", "collectives"):
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANONICAL_ATTENTION_BLOCK_SIZE",
    "CANONICAL_BK",
    "BatchInvariantFlashDecodeWorkspace",
    "__version__",
    "batch_invariant_addmm",
    "batch_invariant_bmm",
    "batch_invariant_linear",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_mm",
    "batch_invariant_rmsnorm",
    "build_coset_schedule",
    "canonical_slab_plan",
    "collectives",
    "disable_batch_invariant_mode",
    "discover_silicon_atom_cosets",
    "enable_batch_invariant_mode",
    "filter_coset_configs",
    "filter_v5_configs",
    "flashdecode_gqa_bi_forward",
    "get_batch_invariant_attention_block_size",
    "init_fleet_invariant_ops",
    "is_batch_invariant_mode_enabled",
    # 100% drop-in TML compatibility API
    "set_batch_invariant_mode",
    # Fleet-invariant extensions & direct operators
    "set_fleet_invariant_mode",
    # Subpackages
    "verify",
]
