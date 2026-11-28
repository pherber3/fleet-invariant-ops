"""
TP-Invariant Parallel Linear & Transformer Block Modules
========================================================

Provides clean ``torch.nn.Module`` building blocks for Tensor-Parallel LLM
inference & RL rollout/training whose outputs are **0.0 ULP bit-identical**
across ``TP in {1, 2, 4, 8, 16}`` and batch sizes:

- :class:`ColumnParallelLinear`: shards output features across TP ranks (never
  splits the reduction dimension ``K``).
- :class:`RowParallelLinear`: splits ``K`` into ``n_slabs_global`` canonical
  independent slabs (``n_local = n_slabs_global // tp_size``), folds locally
  via depth-``log2(n_local)`` binary butterfly in FP32, and finishes across
  ranks via :class:`NVLinkOneShotButterfly` or
  :func:`canonical_nvlink_butterfly_allreduce_fp32`.
- :class:`CanonicalRMSNorm`: row-local FP32 RMSNorm (batch-invariant).
- :class:`CanonicalTPTransformerBlock`: full pre-norm attention + SwiGLU FFN
  block supporting ``TP = 1..16`` on CUDA (via ``fleet_invariant_ops.ops`` when
  available) AND bit-exact deterministic CPU execution for fast local testing.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .canonical_allreduce import (
    CANONICAL_BK,
    canonical_butterfly_fold_slabs,
    canonical_nvlink_butterfly_allreduce_fp32,
)
from .nvlink_oneshot_ipc import NVLinkOneShotButterfly


def _try_get_cuda_ops():
    """Import ``fleet_invariant_ops.ops`` lazily when executing on CUDA."""
    try:
        from .. import ops as fio_ops

        return fio_ops
    except Exception:
        return None


def _exact_slab_matmul_fp32(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """
    Compute ``n_local_slabs`` independent canonical K-slabs of ``a @ w_nk.t()``
    in FP32, returning shape ``(n_local_slabs, M, N)``.

    On CUDA, dispatches each slab to ``fleet_invariant_ops.ops.batch_invariant_mm``
    when available (fixed-BK single-accumulator GEMM inside
    ``AtomClass_0_8cea8979b119``). On CPU, accumulates each fixed-``block_k`` tile
    in strict deterministic order inside FP32 so ``TP=1 == TP=2 == TP=4 == TP=8``
    is bit-for-bit identical without a GPU.
    """
    M, K_shard = a.shape
    N, K2 = w_nk.shape
    assert K_shard == K2, f"Shape mismatch: a={a.shape}, w_nk={w_nk.shape}"
    assert K_shard % n_local_slabs == 0, f"K_shard={K_shard} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_shard // n_local_slabs

    fio_ops = _try_get_cuda_ops() if a.is_cuda else None
    slabs = torch.empty((n_local_slabs, M, N), device=a.device, dtype=torch.float32)

    if fio_ops is not None and hasattr(fio_ops, "batch_invariant_mm"):
        wt = w_nk.t()
        for s in range(n_local_slabs):
            lo = s * k_slab
            hi = lo + k_slab
            slabs[s] = fio_ops.batch_invariant_mm(a[:, lo:hi], wt[lo:hi, :]).float()
        return slabs

    # Bit-exact CPU / fallback slab-reset accumulation (chunked by fixed `bk`
    # so slab boundaries and per-element accumulation order match exactly across TP).
    a_f32 = a.float()
    w_f32 = w_nk.float()
    bk = min(block_k, k_slab)
    for s in range(n_local_slabs):
        lo = s * k_slab
        hi = lo + k_slab
        acc = torch.zeros((M, N), device=a.device, dtype=torch.float32)
        for k0 in range(lo, hi, bk):
            k1 = min(k0 + bk, hi)
            # Fixed-order inner tile dot (strictly independent of M / batch size!)
            for kk in range(k0, k1):
                acc = acc + a_f32[:, kk : kk + 1] * w_f32[:, kk : kk + 1].t()
        slabs[s] = acc
    return slabs


class CanonicalRMSNorm(nn.Module):
    """Batch-invariant and TP-invariant FP32 RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            fio_ops = _try_get_cuda_ops()
            if fio_ops is not None and hasattr(fio_ops, "batch_invariant_rmsnorm"):
                return fio_ops.batch_invariant_rmsnorm(x, self.weight, eps=self.eps)
        x_f32 = x.float()
        w_f32 = self.weight.float()
        # Strict row-wise FP32 sum (batch-independent)
        sq_sum = (x_f32 * x_f32).sum(dim=-1, keepdim=True)
        inv_rms = 1.0 / torch.sqrt(sq_sum / float(self.dim) + self.eps)
        return (x_f32 * inv_rms * w_f32).to(x.dtype)


class ColumnParallelLinear(nn.Module):
    """
    Column-Parallel Linear layer (``Y_r = X @ W_r^T``).

    ``in_features`` (reduction dimension ``K``) is NEVER split across TP ranks,
    so every rank computes the exact same K-reduction as ``TP = 1``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_size: int = 1,
        rank: int = 0,
        bias: bool = False,
        block_k: int = CANONICAL_BK,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert out_features % tp_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.tp_size = tp_size
        self.rank = rank
        self.out_features_per_partition = out_features // tp_size
        self.block_k = block_k
        self.weight = nn.Parameter(torch.empty((self.out_features_per_partition, in_features), dtype=dtype))
        self.bias = (
            nn.Parameter(torch.zeros((self.out_features_per_partition,), dtype=dtype)) if bias else None
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))

    @torch.no_grad()
    def load_from_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: Optional[torch.Tensor] = None,
    ) -> None:
        assert full_weight.shape == (self.out_features, self.in_features)
        lo = self.rank * self.out_features_per_partition
        hi = lo + self.out_features_per_partition
        self.weight.copy_(full_weight[lo:hi, :])
        if self.bias is not None and full_bias is not None:
            self.bias.copy_(full_bias[lo:hi])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, self.in_features)
        slabs = _exact_slab_matmul_fp32(x2, self.weight, n_local_slabs=1, block_k=self.block_k)
        out = slabs[0]
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x.dtype).view(*orig_shape[:-1], self.out_features_per_partition)


class RowParallelLinear(nn.Module):
    """
    TP-Invariant Row-Parallel Linear layer (``Y = AllReduce_bfly(X_r @ W_r^T)``).

    Splits ``in_features`` globally into ``n_slabs_global`` canonical K-slabs
    (``n_local = n_slabs_global // tp_size``), folds locally via depth-``log2(n_local)``
    FP32 binary butterfly, and completes the remaining ``log2(tp_size)`` tree
    levels across ranks via :class:`NVLinkOneShotButterfly` or
    :func:`canonical_nvlink_butterfly_allreduce_fp32`.

    Guarantees **0.0 ULP** bitwise equality across ``TP in {1, 2, 4, 8, ...}``
    dividing ``n_slabs_global``!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_size: int = 1,
        rank: int = 0,
        n_slabs_global: int = 8,
        bias: bool = False,
        block_k: int = CANONICAL_BK,
        group: Optional[dist.ProcessGroup] = None,
        oneshot: Optional[NVLinkOneShotButterfly] = None,
        collective_algo: Literal["auto", "recursive_doubling", "rabenseifner", "allgather_bfly"] = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert in_features % tp_size == 0
        assert n_slabs_global % tp_size == 0
        assert (n_slabs_global & (n_slabs_global - 1)) == 0
        assert (in_features // tp_size) % (n_slabs_global // tp_size) == 0

        self.in_features = in_features
        self.out_features = out_features
        self.tp_size = tp_size
        self.rank = rank
        self.in_features_per_partition = in_features // tp_size
        self.n_slabs_global = n_slabs_global
        self.n_local_slabs = n_slabs_global // tp_size
        self.block_k = block_k
        self.group = group
        self.oneshot = oneshot
        self.collective_algo = collective_algo

        self.weight = nn.Parameter(torch.empty((out_features, self.in_features_per_partition), dtype=dtype))
        self.bias = nn.Parameter(torch.zeros((out_features,), dtype=dtype)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))

    @torch.no_grad()
    def load_from_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: Optional[torch.Tensor] = None,
    ) -> None:
        assert full_weight.shape == (self.out_features, self.in_features)
        lo = self.rank * self.in_features_per_partition
        hi = lo + self.in_features_per_partition
        self.weight.copy_(full_weight[:, lo:hi])
        if self.bias is not None and full_bias is not None:
            self.bias.copy_(full_bias)

    def forward_local_partial_fp32(self, x_shard: torch.Tensor) -> torch.Tensor:
        """Compute local canonical butterfly-folded FP32 partial before inter-rank AllReduce."""
        orig_shape = x_shard.shape
        x2 = x_shard.contiguous().view(-1, self.in_features_per_partition)
        slabs = _exact_slab_matmul_fp32(
            x2,
            self.weight,
            n_local_slabs=self.n_local_slabs,
            block_k=self.block_k,
        )
        folded = canonical_butterfly_fold_slabs(slabs, out_dtype=torch.float32)
        return folded.view(*orig_shape[:-1], self.out_features)

    def forward(
        self,
        x_shard: torch.Tensor,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        partial_f32 = self.forward_local_partial_fp32(x_shard)
        if skip_allreduce or self.tp_size == 1:
            out_f32 = partial_f32
        elif self.oneshot is not None:
            out = self.oneshot.allreduce(partial_f32, out_dtype=torch.float32)
            out_f32 = out
        else:
            out_f32 = canonical_nvlink_butterfly_allreduce_fp32(
                partial_f32, group=self.group, algo=self.collective_algo
            )
        if self.bias is not None:
            out_f32 = out_f32 + self.bias.float()
        return out_f32.to(x_shard.dtype)


class CanonicalTPTransformerBlock(nn.Module):
    """
    TP-Invariant Pre-Norm Transformer Block (GQA Causal Self-Attention + SwiGLU MLP).

    When ``skip_allreduce=True`` is passed, returns local FP32 partials for the
    attention output projection and FFN down projection (useful for single-process
    simulated multi-shard parity testing on CPU).
    """

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        n_heads: int,
        n_kv_heads: int,
        tp_size: int = 1,
        rank: int = 0,
        n_slabs_global: int = 8,
        eps: float = 1e-6,
        block_k: int = CANONICAL_BK,
        group: Optional[dist.ProcessGroup] = None,
        oneshot: Optional[NVLinkOneShotButterfly] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert dim % n_heads == 0
        assert n_heads % tp_size == 0 and n_kv_heads % tp_size == 0
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.tp_size = tp_size
        self.rank = rank
        self.n_heads_local = n_heads // tp_size
        self.n_kv_heads_local = n_kv_heads // tp_size
        self.gqa_ratio = self.n_heads_local // self.n_kv_heads_local

        self.norm1 = CanonicalRMSNorm(dim, eps=eps, dtype=dtype)
        self.wq = ColumnParallelLinear(dim, dim, tp_size=tp_size, rank=rank, block_k=block_k, dtype=dtype)
        self.wk = ColumnParallelLinear(
            dim, n_kv_heads * self.head_dim, tp_size=tp_size, rank=rank, block_k=block_k, dtype=dtype
        )
        self.wv = ColumnParallelLinear(
            dim, n_kv_heads * self.head_dim, tp_size=tp_size, rank=rank, block_k=block_k, dtype=dtype
        )
        self.wo = RowParallelLinear(
            dim,
            dim,
            tp_size=tp_size,
            rank=rank,
            n_slabs_global=n_slabs_global,
            block_k=block_k,
            group=group,
            oneshot=oneshot,
            dtype=dtype,
        )

        self.norm2 = CanonicalRMSNorm(dim, eps=eps, dtype=dtype)
        self.wgate = ColumnParallelLinear(dim, ffn_dim, tp_size=tp_size, rank=rank, block_k=block_k, dtype=dtype)
        self.wup = ColumnParallelLinear(dim, ffn_dim, tp_size=tp_size, rank=rank, block_k=block_k, dtype=dtype)
        self.wdown = RowParallelLinear(
            ffn_dim,
            dim,
            tp_size=tp_size,
            rank=rank,
            n_slabs_global=n_slabs_global,
            block_k=block_k,
            group=group,
            oneshot=oneshot,
            dtype=dtype,
        )

    @torch.no_grad()
    def load_from_full_state(self, state: dict[str, torch.Tensor]) -> None:
        self.norm1.weight.copy_(state["norm1"])
        self.wq.load_from_full_weight(state["wq"])
        self.wk.load_from_full_weight(state["wk"])
        self.wv.load_from_full_weight(state["wv"])
        self.wo.load_from_full_weight(state["wo"])
        self.norm2.weight.copy_(state["norm2"])
        self.wgate.load_from_full_weight(state["wgate"])
        self.wup.load_from_full_weight(state["wup"])
        self.wdown.load_from_full_weight(state["wdown"])

    def _canonical_causal_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """
        Strict per-query, per-head causal attention in FP32 (independent of batch size
        and TP rank since attention heads are completely uncoupled across shards).
        """
        B, T, H_q, D_h = q.shape
        qf = q.float()
        kf = k.float()
        vf = v.float()
        scale = 1.0 / math.sqrt(D_h)
        out = torch.empty_like(qf)

        for b in range(B):
            for h in range(H_q):
                h_kv = h // self.gqa_ratio
                for t in range(T):
                    q_vec = qf[b, t, h]  # [D_h]
                    k_ctx = kf[b, : t + 1, h_kv]  # [t+1, D_h]
                    v_ctx = vf[b, : t + 1, h_kv]  # [t+1, D_h]
                    scores = (k_ctx * q_vec[None, :]).sum(dim=-1) * scale
                    m = scores.max()
                    p = torch.exp(scores - m)
                    l = p.sum()
                    out[b, t, h] = (p[:, None] * v_ctx).sum(dim=0) / l
        return out.to(q.dtype)

    def forward_attention_partial_fp32(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_heads_local, self.head_dim)
        k = self.wk(h).view(B, T, self.n_kv_heads_local, self.head_dim)
        v = self.wv(h).view(B, T, self.n_kv_heads_local, self.head_dim)
        attn = self._canonical_causal_attention(q, k, v).reshape(B, T, self.n_heads_local * self.head_dim)
        return self.wo.forward_local_partial_fp32(attn)

    def forward_ffn_partial_fp32(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x)
        gate = self.wgate(h).float()
        up = self.wup(h).float()
        act = (F.silu(gate) * up).to(x.dtype)
        return self.wdown.forward_local_partial_fp32(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o_part = self.forward_attention_partial_fp32(x)
        if self.tp_size > 1:
            if self.wo.oneshot is not None:
                o_full = self.wo.oneshot.allreduce(o_part, out_dtype=x.dtype)
            else:
                o_full = canonical_nvlink_butterfly_allreduce_fp32(
                    o_part, group=self.wo.group, algo=self.wo.collective_algo
                ).to(x.dtype)
        else:
            o_full = o_part.to(x.dtype)
        x = x + o_full

        d_part = self.forward_ffn_partial_fp32(x)
        if self.tp_size > 1:
            if self.wdown.oneshot is not None:
                d_full = self.wdown.oneshot.allreduce(d_part, out_dtype=x.dtype)
            else:
                d_full = canonical_nvlink_butterfly_allreduce_fp32(
                    d_part, group=self.wdown.group, algo=self.wdown.collective_algo
                ).to(x.dtype)
        else:
            d_full = d_part.to(x.dtype)
        return x + d_full
