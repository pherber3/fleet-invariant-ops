"""
TP-Invariant Canonical Collectives & Parallel Transformer Layers
================================================================

Bit-exact Tensor-Parallelism (`TP in {1, 2, 4, 8, 16}`) collectives and
`nn.Module` layers whose global floating-point reduction tree is algebraically
invariant to the degree of tensor parallelism:

- :mod:`.canonical_allreduce`: ``DistributedLinearLayout`` (``AGL_d(F2)`` extended
  with a ``Rank`` hardware axis), canonical slab butterfly folds, and
  ``torch.distributed`` canonical binary butterfly AllReduce
  (``recursive_doubling``, ``rabenseifner``, ``allgather_bfly``).
- :mod:`.nvlink_oneshot_ipc`: Zero-copy intra-node NVLink 1-shot CUDA-IPC
  canonical butterfly AllReduce (backed by ``csrc/nvlink_oneshot_bfly.cu`` with
  fixed-grid lockstep epoch safety across mixed-size barrierless streams).
- :mod:`.tp_layers`: ``ColumnParallelLinear``, ``RowParallelLinear``,
  ``CanonicalRMSNorm``, and ``CanonicalTPTransformerBlock`` with both CUDA and
  bit-exact CPU fallback paths.
"""

from .canonical_allreduce import (
    CANONICAL_BK,
    HAS_TRITON,
    DistributedLinearLayout,
    canonical_butterfly_fold_slabs,
    canonical_fadd_rn_fp32,
    canonical_nvlink_butterfly_allreduce_fp32,
    make_distributed_tp_schedule,
)
from .nvlink_oneshot_ipc import (
    CUDA_SRC,
    CUDA_SRC_PATH,
    MAX_BLOCKS,
    MAX_ONESHOT_BYTES,
    ONESHOT_CROSSOVER_BYTES,
    NVLinkOneShotButterfly,
    compile_oneshot_library,
)
from .tp_layers import (
    CanonicalRMSNorm,
    CanonicalTPTransformerBlock,
    ColumnParallelLinear,
    RowParallelLinear,
)

__all__ = [
    "CANONICAL_BK",
    "CUDA_SRC",
    "CUDA_SRC_PATH",
    "CanonicalRMSNorm",
    "CanonicalTPTransformerBlock",
    "ColumnParallelLinear",
    "DistributedLinearLayout",
    "HAS_TRITON",
    "MAX_BLOCKS",
    "MAX_ONESHOT_BYTES",
    "NVLinkOneShotButterfly",
    "ONESHOT_CROSSOVER_BYTES",
    "RowParallelLinear",
    "canonical_butterfly_fold_slabs",
    "canonical_fadd_rn_fp32",
    "canonical_nvlink_butterfly_allreduce_fp32",
    "compile_oneshot_library",
    "make_distributed_tp_schedule",
]
