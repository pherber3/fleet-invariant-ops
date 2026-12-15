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

from ..slab_plan import CANONICAL_BK
from .canonical_allreduce import (
    HAS_TRITON,
    DistributedLinearLayout,
    canonical_butterfly_fold_slabs,
    canonical_fadd_rn_fp32,
    canonical_nvlink_butterfly_allreduce_fp32,
    make_distributed_tp_schedule,
)
from .cudagraph_tp_decode import (
    CUDAGraphTPQwen3Engine,
    LoRAAdapterParam,
    Qwen3EngineConfig,
    build_canonical_rope_tables,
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
from .rdma_5d_parallel import (
    ContextParallelPageLSE,
    ExpertParallelCanonicalCombine,
    HierarchicalNodeRDMAButterfly,
    make_hierarchical_nvlink_rdma_schedule,
    run_pipeline_parallel_stages,
)
from .tp_layers import (
    CanonicalRMSNorm,
    CanonicalTPTransformerBlock,
    ColumnParallelLinear,
    RowParallelLinear,
    tp_slab_butterfly_linear,
)

__all__ = [
    "CANONICAL_BK",
    "CUDA_SRC",
    "CUDA_SRC_PATH",
    "HAS_TRITON",
    "MAX_BLOCKS",
    "MAX_ONESHOT_BYTES",
    "ONESHOT_CROSSOVER_BYTES",
    "CUDAGraphTPQwen3Engine",
    "CanonicalRMSNorm",
    "CanonicalTPTransformerBlock",
    "ColumnParallelLinear",
    "ContextParallelPageLSE",
    "DistributedLinearLayout",
    "ExpertParallelCanonicalCombine",
    "HierarchicalNodeRDMAButterfly",
    "LoRAAdapterParam",
    "NVLinkOneShotButterfly",
    "Qwen3EngineConfig",
    "RowParallelLinear",
    "build_canonical_rope_tables",
    "canonical_butterfly_fold_slabs",
    "canonical_fadd_rn_fp32",
    "canonical_nvlink_butterfly_allreduce_fp32",
    "compile_oneshot_library",
    "make_distributed_tp_schedule",
    "make_hierarchical_nvlink_rdma_schedule",
    "run_pipeline_parallel_stages",
    "tp_slab_butterfly_linear",
]
