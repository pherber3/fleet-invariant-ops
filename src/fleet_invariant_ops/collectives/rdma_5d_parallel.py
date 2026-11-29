"""
5D Parallelism (`DP`, `PP`, `CP`, `TP`, `EP`) & Multi-Node RDMA Collectives
============================================================================

Extends intra-node ``NVLinkOneShotButterfly`` across physical node boundaries and
across all five LLM parallelism axes:

1. :class:`HierarchicalNodeRDMAButterfly`: 2-tier rail-aligned collective combining
   intra-node CUDA-IPC ``NVLinkOneShotButterfly`` (or intra-node butterfly reduce-scatter)
   with inter-node rail-aligned RDMA ``batch_isend_irecv`` (`(node, rail_g) <-> (node ^ 2^d, rail_g)`)
   and IEEE-754 ``add.rn.f32`` folding. Cuts inter-node RDMA traffic by ``gpus_per_node``
   relative to full-buffer exchange while preserving bitwise ``1 GPU == 1 Node == N Nodes`` parity.
2. :func:`make_hierarchical_nvlink_rdma_schedule`: Exact ``F2`` flag-algebra schedule over
   ``Iter_K x NVLink_Rank x RDMA_Node`` proving ``< 2 us`` algebraic equivalence across
   arbitrary ``(n_nodes, gpus_per_node)`` factorizations of ``n_slabs``.
3. :class:`ContextParallelPageLSE`: ``CP``-invariant distributed attention over fixed
   ``PAGE_KV`` pages (eliminating Ring-Attention chunk-boundary and ring-order drift).
4. :class:`ExpertParallelCanonicalCombine`: ``EP``-invariant ``All-to-All`` MoE dispatch
   and canonical ``router_slot`` IEEE ``.rn`` binary-tree combine (eliminating ``DeepEP``
   source-rank grouping and ``atomicAdd`` arrival-order drift across intra- and inter-node ``EP``).
5. :func:`run_pipeline_parallel_stages`: ``PP``-invariant microbatched stage execution over
   ``isend`` / ``irecv``.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..gemm import HAS_TRITON
from ..ops import batch_invariant_linear
from ..verify.f2_flag_algebra import (
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
)
from .canonical_allreduce import (
    canonical_butterfly_fold_slabs,
    canonical_fadd_rn_fp32,
)
from .nvlink_oneshot_ipc import MAX_ONESHOT_BYTES, NVLinkOneShotButterfly

if HAS_TRITON:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _fadd_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fsub_rn(a, b):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fmul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fdiv_rn(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _cp_page_stats_rn_kernel(
        q_ptr, k_ptr, v_ptr, m_out_ptr, l_out_ptr, acc_out_ptr,
        page_ids_ptr, seq_len, sm_scale,
        stride_qb, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_mb, stride_mh, stride_mp,
        stride_ab, stride_ah, stride_ap,
        GQA_RATIO: tl.constexpr, HEAD_DIM: tl.constexpr, PAGE_KV: tl.constexpr, BLOCK_KV: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_q = tl.program_id(1)
        p_loc = tl.program_id(2)
        p_glob = tl.load(page_ids_ptr + p_loc)
        h_kv = h_q // GQA_RATIO

        offs_d = tl.arange(0, HEAD_DIM)
        offs_kv = tl.arange(0, BLOCK_KV)
        q_vec = tl.load(q_ptr + b_idx * stride_qb + h_q * stride_qh + offs_d).to(tl.float32)

        page_start = p_glob * PAGE_KV
        page_end = tl.minimum(page_start + PAGE_KV, seq_len)

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.full((HEAD_DIM,), -0.0, dtype=tl.float32)

        n_sub = PAGE_KV // BLOCK_KV
        k_base = k_ptr + b_idx * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b_idx * stride_vb + h_kv * stride_vh

        for si in range(n_sub):
            t_idx = page_start + si * BLOCK_KV + offs_kv
            mask_t = t_idx < page_end
            kt = tl.load(k_base + t_idx[:, None] * stride_kt + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            vt = tl.load(v_base + t_idx[:, None] * stride_vt + offs_d[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
            scores = tl.where(mask_t, _fmul_rn(tl.sum(_fmul_rn(kt, q_vec[None, :]), axis=1), sm_scale), -float("inf"))
            m_blk = tl.max(scores, axis=0)
            has_valid = m_blk > -float("inf")
            m_new = tl.where(has_valid, tl.maximum(m_i, m_blk), m_i)
            alpha = tl.where(has_valid, tl.where(m_i == -float("inf"), 0.0, libdevice.exp(_fsub_rn(m_i, m_new))), 1.0)
            p = tl.where(mask_t, libdevice.exp(_fsub_rn(scores, m_new)), 0.0)
            l_i = _fadd_rn(_fmul_rn(l_i, alpha), tl.sum(p, axis=0))
            acc = _fadd_rn(_fmul_rn(acc, alpha), tl.sum(_fmul_rn(p[:, None], vt), axis=0))
            m_i = m_new

        tl.store(m_out_ptr + b_idx * stride_mb + h_q * stride_mh + p_loc * stride_mp, m_i)
        tl.store(l_out_ptr + b_idx * stride_mb + h_q * stride_mh + p_loc * stride_mp, l_i)
        tl.store(acc_out_ptr + b_idx * stride_ab + h_q * stride_ah + p_loc * stride_ap + offs_d, acc)

    @triton.jit
    def _cp_page_merge_rn_kernel(
        m_ptr, l_ptr, acc_ptr, out_ptr,
        n_pages,
        stride_mb, stride_mh, stride_mp,
        stride_ab, stride_ah, stride_ap,
        stride_ob, stride_oh,
        HEAD_DIM: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_q = tl.program_id(1)
        offs_d = tl.arange(0, HEAD_DIM)

        m_run = tl.full((), -float("inf"), dtype=tl.float32)
        l_run = tl.full((), 0.0, dtype=tl.float32)
        acc_run = tl.full((HEAD_DIM,), -0.0, dtype=tl.float32)

        for p in range(n_pages):
            mp = tl.load(m_ptr + b_idx * stride_mb + h_q * stride_mh + p * stride_mp)
            lp = tl.load(l_ptr + b_idx * stride_mb + h_q * stride_mh + p * stride_mp)
            ap = tl.load(acc_ptr + b_idx * stride_ab + h_q * stride_ah + p * stride_ap + offs_d)
            valid = lp > 0.0
            m_new = tl.where(valid, tl.maximum(m_run, mp), m_run)
            a_old = tl.where(valid, tl.where(m_run == -float("inf"), 0.0, libdevice.exp(_fsub_rn(m_run, m_new))), 1.0)
            a_new = tl.where(valid, libdevice.exp(_fsub_rn(mp, m_new)), 0.0)
            l_run = _fadd_rn(_fmul_rn(l_run, a_old), _fmul_rn(lp, a_new))
            acc_run = _fadd_rn(_fmul_rn(acc_run, a_old), _fmul_rn(ap, a_new))
            m_run = m_new

        out_v = _fdiv_rn(acc_run, l_run).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + b_idx * stride_ob + h_q * stride_oh + offs_d, out_v)

    @triton.jit
    def _moe_slot_tree_combine_rn_kernel(
        slot_buf_ptr, out_ptr, M, D,
        stride_sm, stride_sk, stride_om,
        TOP_K: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m_idx = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        base = slot_buf_ptr + m_idx * stride_sm + offs_d

        if TOP_K == 8:
            v0 = tl.load(base + 0 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v1 = tl.load(base + 1 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v2 = tl.load(base + 2 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v3 = tl.load(base + 3 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v4 = tl.load(base + 4 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v5 = tl.load(base + 5 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v6 = tl.load(base + 6 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v7 = tl.load(base + 7 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            res = _fadd_rn(
                _fadd_rn(_fadd_rn(v0, v1), _fadd_rn(v2, v3)),
                _fadd_rn(_fadd_rn(v4, v5), _fadd_rn(v6, v7)),
            )
        elif TOP_K == 4:
            v0 = tl.load(base + 0 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v1 = tl.load(base + 1 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v2 = tl.load(base + 2 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            v3 = tl.load(base + 3 * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
            res = _fadd_rn(_fadd_rn(v0, v1), _fadd_rn(v2, v3))
        else:
            res = tl.full((BLOCK_D,), -0.0, dtype=tl.float32)
            for k_i in range(TOP_K):
                vk = tl.load(base + k_i * stride_sk, mask=mask_d, other=0.0).to(tl.float32)
                res = _fadd_rn(res, vk)

        tl.store(out_ptr + m_idx * stride_om + offs_d, res.to(out_ptr.dtype.element_ty), mask=mask_d)


# ==============================================================================
# 1. Multi-Node F2 Flag Algebra Schedule (`Iter_K x NVLink_Rank x RDMA_Node`)
# ==============================================================================

def make_hierarchical_nvlink_rdma_schedule(
    n_nodes: int,
    gpus_per_node: int,
    n_slabs: int = 16,
    mode: Literal["hierarchical_butterfly", "stock_nccl_tree_ring"] = "hierarchical_butterfly",
) -> TypedReductionSchedule:
    """
    Build the exact ``F2`` reduction schedule over ``Iter_K x NVLink_Rank x RDMA_Node``:
      - ``d_local = log2(n_slabs / (n_nodes * gpus_per_node))`` intra-GPU K-slab bits,
      - ``d_nvlink = log2(gpus_per_node)`` intra-node NVLink bits,
      - ``d_rdma = log2(n_nodes)`` inter-node RDMA rail bits.

    Under ``hierarchical_butterfly``, all three adjacent ``Butterfly`` stages coalesce
    into a single ``d_total``-dimensional complete flag, proving ``< 2 us`` algebraic
    equivalence across ``1 GPU == 1 Node x 4 GPUs == 2 Nodes x 4 GPUs == 2 Nodes x 8 GPUs``.
    """
    world = n_nodes * gpus_per_node
    if n_nodes <= 0 or (n_nodes & (n_nodes - 1)) != 0:
        raise ValueError(f"n_nodes={n_nodes} must be a power of 2")
    if gpus_per_node <= 0 or (gpus_per_node & (gpus_per_node - 1)) != 0:
        raise ValueError(f"gpus_per_node={gpus_per_node} must be a power of 2")
    if world > n_slabs or (n_slabs & (n_slabs - 1)) != 0:
        raise ValueError(f"world={world} must divide power-of-2 n_slabs={n_slabs}")

    d_total = n_slabs.bit_length() - 1
    d_rdma = n_nodes.bit_length() - 1
    d_nvlink = gpus_per_node.bit_length() - 1
    d_local = d_total - d_nvlink - d_rdma

    lay = LinearLayout(
        hw_dims={"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": d_total},
        d_out=0,
        d_red=d_total,
        L_out_cols=(0,) * d_total,
        L_red_cols=tuple(1 << i for i in range(d_total)),
    )

    stages: list[ReductionStage] = []
    if mode == "hierarchical_butterfly":
        if d_local > 0:
            stages.append(ReductionStage("Butterfly", tuple(1 << i for i in range(d_local))))
        if d_nvlink > 0:
            stages.append(ReductionStage("Butterfly", tuple(1 << (d_local + i) for i in range(d_nvlink))))
        if d_rdma > 0:
            stages.append(
                ReductionStage("Butterfly", tuple(1 << (d_local + d_nvlink + i) for i in range(d_rdma)))
            )
    else:
        if d_local > 0:
            stages.append(ReductionStage("Comb", tuple(1 << i for i in range(d_local))))
        if d_nvlink > 0:
            stages.append(ReductionStage("Comb", tuple(1 << (d_local + i) for i in range(d_nvlink))))
        if d_rdma > 0:
            stages.append(ReductionStage("Comb", tuple(1 << (d_local + d_nvlink + i) for i in range(d_rdma))))

    return TypedReductionSchedule(layout=lay, stages=tuple(stages))


# ==============================================================================
# 2. 2-Tier Rail-Aligned NVLink + Inter-Node RDMA Butterfly Collective
# ==============================================================================

class HierarchicalNodeRDMAButterfly:
    """
    Two-tier fleet- and topology-invariant collective across ``N_nodes x G_local`` GPUs:
      - **Tier 1 (Intra-node NVLink):** Uses zero-copy CUDA-IPC ``NVLinkOneShotButterfly``
        across the ``G_local`` GPUs inside each node when CUDA IPC P2P is available (or
        intra-node subgroup Rabenseifner butterfly on CPU/non-IPC), producing the exact
        per-node ``FP32`` sum and slicing local rail ``g``'s ``1 / G_local`` shard.
      - **Tier 2 (Inter-node Rail-Aligned RDMA):** Exchanges only rail ``g``'s ``1 / G_local``
        ``FP32`` shard directly with ``(node ^ 2^d, rail_g)`` via ``dist.batch_isend_irecv``
        over InfiniBand / RoCE / EFA, folding ``(low_node, high_node)`` with ``add.rn.f32``.
      - **Tier 3 (Intra-node All-Gather):** Rounds rail ``g``'s final ``FP32`` shard to
        ``out_dtype`` (e.g. ``BF16``, halving gather bytes) and ``all_gather``s across the
        intra-node NVLink subgroup.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        gpus_per_node: int,
        world_group: dist.ProcessGroup | None = None,
        use_nvlink_ipc: bool = True,
        oneshot_buf_bytes: int = MAX_ONESHOT_BYTES,
    ) -> None:
        if world_size % gpus_per_node != 0:
            raise ValueError(f"world_size={world_size} must be divisible by gpus_per_node={gpus_per_node}")
        n_nodes = world_size // gpus_per_node
        if (n_nodes & (n_nodes - 1)) != 0 or (gpus_per_node & (gpus_per_node - 1)) != 0:
            raise ValueError(f"n_nodes={n_nodes} and gpus_per_node={gpus_per_node} must be powers of 2")

        self.rank = rank
        self.world_size = world_size
        self.gpus_per_node = gpus_per_node
        self.n_nodes = n_nodes
        self.node_id = rank // gpus_per_node
        self.local_rank = rank % gpus_per_node
        self.world_group = world_group if world_group is not None else dist.group.WORLD

        # Build intra-node subgroups (when n_nodes == 1, world_group is already the intra-node group!)
        self.intra_node_group: dist.ProcessGroup | None = None
        if gpus_per_node > 1:
            if n_nodes == 1:
                self.intra_node_group = self.world_group
            else:
                for nid in range(n_nodes):
                    ranks_n = list(range(nid * gpus_per_node, (nid + 1) * gpus_per_node))
                    grp = dist.new_group(ranks=ranks_n)
                    if nid == self.node_id:
                        self.intra_node_group = grp

        self.oneshot: NVLinkOneShotButterfly | None = None
        if use_nvlink_ipc and gpus_per_node > 1 and torch.cuda.is_available():
            try:
                os_cand = NVLinkOneShotButterfly(
                    rank=self.local_rank,
                    tp_size=gpus_per_node,
                    group=self.intra_node_group,
                    buf_bytes=oneshot_buf_bytes,
                )
                if os_cand.p2p_ready:
                    self.oneshot = os_cand
                else:
                    os_cand.close()
            except Exception:
                self.oneshot = None

    @property
    def nvlink_ipc_active(self) -> bool:
        return self.oneshot is not None and self.oneshot.p2p_ready

    def allreduce(self, partial_fp32: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """
        Fold ``partial_fp32`` across ``(local_rank, node_id)`` in the exact depth-``log2(world_size)``
        binary butterfly tree and cast once at the root to ``out_dtype``.
        """
        orig_shape = partial_fp32.shape
        flat = partial_fp32.contiguous().to(torch.float32).view(-1)
        numel = flat.numel()

        if self.world_size == 1:
            return flat.to(out_dtype).view(orig_shape)

        # Fast single-node path: pure 1-shot/2-shot NVLink IPC!
        if self.n_nodes == 1 and self.oneshot is not None:
            return self.oneshot.allreduce(partial_fp32, out_dtype=out_dtype)

        # Pad numel to a multiple of `gpus_per_node` for even rail sharding
        rem = numel % self.gpus_per_node
        pad = (self.gpus_per_node - rem) if rem != 0 else 0
        work = F.pad(flat, (0, pad), value=-0.0) if pad > 0 else flat
        chunk = work.numel() // self.gpus_per_node
        s_lo = self.local_rank * chunk
        s_hi = s_lo + chunk

        # Tier 1: Intra-node NVLink fold -> extract this GPU rail's 1/G_local FP32 slice
        if self.gpus_per_node == 1:
            rail_slice = work.clone()
        elif self.oneshot is not None:
            node_sum = self.oneshot.allreduce(work, out_dtype=torch.float32)
            rail_slice = node_sum[s_lo:s_hi].contiguous()
        else:
            # Exact ascending-bit intra-node butterfly fallback when CUDA-IPC is disabled (e.g. CPU tests)
            cur = work.clone()
            for d in range(self.gpus_per_node.bit_length() - 1):
                peer_global = self.node_id * self.gpus_per_node + (self.local_rank ^ (1 << d))
                recv_b = torch.empty_like(cur)
                ops = [
                    dist.P2POp(dist.isend, cur.contiguous(), peer_global, group=self.world_group),
                    dist.P2POp(dist.irecv, recv_b, peer_global, group=self.world_group),
                ]
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
                if self.local_rank < (self.local_rank ^ (1 << d)):
                    cur = canonical_fadd_rn_fp32(cur, recv_b)
                else:
                    cur = canonical_fadd_rn_fp32(recv_b, cur)
            rail_slice = cur[s_lo:s_hi].contiguous()

        # Tier 2: Inter-node rail-aligned RDMA butterfly (`(node, local_rank) <-> (node ^ 2^d, local_rank)`)
        d_nodes = self.n_nodes.bit_length() - 1
        for d in range(d_nodes):
            peer_node = self.node_id ^ (1 << d)
            peer_global = peer_node * self.gpus_per_node + self.local_rank
            recv_slice = torch.empty_like(rail_slice)
            ops = [
                dist.P2POp(dist.isend, rail_slice.contiguous(), peer_global, group=self.world_group),
                dist.P2POp(dist.irecv, recv_slice, peer_global, group=self.world_group),
            ]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            if self.node_id < peer_node:
                rail_slice = canonical_fadd_rn_fp32(rail_slice, recv_slice)
            else:
                rail_slice = canonical_fadd_rn_fp32(recv_slice, rail_slice)

        rail_out = rail_slice.to(out_dtype).contiguous()

        # Tier 3: Intra-node All-Gather over NVLink subgroup
        if self.gpus_per_node == 1:
            full_out = rail_out
        else:
            assert self.intra_node_group is not None
            full_out = torch.empty((work.numel(),), device=partial_fp32.device, dtype=out_dtype)
            dist.all_gather_into_tensor(full_out, rail_out, group=self.intra_node_group)

        return full_out[:numel].view(orig_shape)

    def close(self) -> None:
        if self.oneshot is not None:
            self.oneshot.close()
            self.oneshot = None


# ==============================================================================
# 3. Context Parallelism (`CP`): Fixed-Page Distributed Online-Softmax Merge
# ==============================================================================

class ContextParallelPageLSE:
    """
    ``CP``-invariant distributed attention (`CP in {1, 2, 4, 8, 16}`):
    Partitions the KV sequence into fixed ``page_kv``-token pages (independent of ``CP``
    world size), computes exact IEEE ``.rn`` per-page ``(m, l, acc)`` summaries on the
    rank owning each page, gathers the compact ``(m, l, acc)`` page summaries across the
    ``CP`` group, and merges pages ``0 .. N_pages - 1`` in canonical ascending page order.
    """

    def __init__(self, page_kv: int = 256, block_kv: int = 32) -> None:
        if page_kv % block_kv != 0:
            raise ValueError(f"page_kv={page_kv} must be a multiple of block_kv={block_kv}")
        self.page_kv = page_kv
        self.block_kv = block_kv

    def forward_local_pages(
        self,
        q: torch.Tensor,          # [B, H_q, D]
        k_local: torch.Tensor,    # [B, T_local, H_kv, D] (concatenation of this rank's assigned pages)
        v_local: torch.Tensor,    # [B, T_local, H_kv, D]
        local_page_ids: list[int],
        total_seq_len: int,
        sm_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H_q, D = q.shape
        H_kv = k_local.shape[2]
        gqa = H_q // H_kv
        scale = float(1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
        n_loc = len(local_page_ids)

        if n_loc == 0:
            return (
                torch.full((B, H_q, 0), -float("inf"), device=q.device, dtype=torch.float32),
                torch.zeros((B, H_q, 0), device=q.device, dtype=torch.float32),
                torch.zeros((B, H_q, 0, D), device=q.device, dtype=torch.float32),
            )

        if HAS_TRITON and q.is_cuda:
            qc = q.contiguous()
            kc = k_local.contiguous()
            vc = v_local.contiguous()
            m_out = torch.empty((B, H_q, n_loc), device=q.device, dtype=torch.float32)
            l_out = torch.empty((B, H_q, n_loc), device=q.device, dtype=torch.float32)
            acc_out = torch.empty((B, H_q, n_loc, D), device=q.device, dtype=torch.float32)
            # Local k_local stores pages `0 .. n_loc - 1` contiguously; compute effective local length per page
            pids_local = torch.arange(n_loc, device=q.device, dtype=torch.int32)
            # Effective local_seq_len accounts for a partial final global page if present
            last_glob = local_page_ids[-1]
            valid_in_last = min(self.page_kv, max(0, total_seq_len - last_glob * self.page_kv))
            eff_local_len = (n_loc - 1) * self.page_kv + valid_in_last
            _cp_page_stats_rn_kernel[(B, H_q, n_loc)](
                qc, kc, vc, m_out, l_out, acc_out,
                pids_local, eff_local_len, scale,
                qc.stride(0), qc.stride(1),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                m_out.stride(0), m_out.stride(1), m_out.stride(2),
                acc_out.stride(0), acc_out.stride(1), acc_out.stride(2),
                GQA_RATIO=gqa, HEAD_DIM=D, PAGE_KV=self.page_kv, BLOCK_KV=self.block_kv,
                num_warps=4,
            )
            return m_out, l_out, acc_out

        # Exact CPU / non-Triton reference matching BLOCK_KV online softmax
        m_out = torch.full((B, H_q, n_loc), -float("inf"), device=q.device, dtype=torch.float32)
        l_out = torch.zeros((B, H_q, n_loc), device=q.device, dtype=torch.float32)
        acc_out = torch.zeros((B, H_q, n_loc, D), device=q.device, dtype=torch.float32)
        qf = q.float()
        for pi, p_glob in enumerate(local_page_ids):
            valid_len = min(self.page_kv, max(0, total_seq_len - p_glob * self.page_kv))
            if valid_len <= 0:
                continue
            kp = k_local[:, pi * self.page_kv : pi * self.page_kv + valid_len].float().repeat_interleave(gqa, dim=2)
            vp = v_local[:, pi * self.page_kv : pi * self.page_kv + valid_len].float().repeat_interleave(gqa, dim=2)
            m_i = torch.full((B, H_q), -float("inf"), device=q.device, dtype=torch.float32)
            l_i = torch.zeros((B, H_q), device=q.device, dtype=torch.float32)
            acc_i = torch.zeros((B, H_q, D), device=q.device, dtype=torch.float32)
            for s0 in range(0, valid_len, self.block_kv):
                s1 = min(s0 + self.block_kv, valid_len)
                sc = (kp[:, s0:s1] * qf[:, None, :, :]).sum(dim=-1).permute(0, 2, 1) * scale  # [B, H_q, blk]
                m_blk = sc.max(dim=-1).values
                m_new = torch.maximum(m_i, m_blk)
                alpha = torch.where(m_i == -float("inf"), torch.zeros_like(m_i), torch.exp(m_i - m_new))
                p = torch.exp(sc - m_new[..., None])
                l_i = l_i * alpha + p.sum(dim=-1)
                vt = vp[:, s0:s1].permute(0, 2, 1, 3)  # [B, H_q, blk, D]
                acc_i = acc_i * alpha[..., None] + (p[..., None] * vt).sum(dim=2)
                m_i = m_new
            m_out[:, :, pi] = m_i
            l_out[:, :, pi] = l_i
            acc_out[:, :, pi, :] = acc_i
        return m_out, l_out, acc_out

    def forward_distributed(
        self,
        q: torch.Tensor,          # [B, H_q, D]
        k_full_or_shard: torch.Tensor,
        v_full_or_shard: torch.Tensor,
        local_page_ids: list[int],
        n_total_pages: int,
        total_seq_len: int,
        cp_group: dist.ProcessGroup | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_dt = q.dtype if out_dtype is None else out_dtype
        B, H_q, D = q.shape
        m_loc, l_loc, acc_loc = self.forward_local_pages(
            q, k_full_or_shard, v_full_or_shard, local_page_ids, total_seq_len
        )

        cp_world = (
            dist.get_world_size(cp_group)
            if (dist.is_initialized() and cp_group is not None and cp_group != dist.GroupMember.NON_GROUP_MEMBER)
            else 1
        )
        if cp_world == 1:
            m_all, l_all, acc_all = m_loc, l_loc, acc_loc
        else:
            # Pack `(m, l, acc)` + `page_id` into one compact tensor `[max_pages_per_rank, B, H_q, D + 3]` and all_gather!
            max_pages_per_rank = (n_total_pages + cp_world - 1) // cp_world
            pack_loc = torch.full((max_pages_per_rank, B, H_q, D + 3), -1.0, device=q.device, dtype=torch.float32)
            for idx_p, pid in enumerate(local_page_ids):
                pack_loc[idx_p, :, :, 0] = float(pid)
                pack_loc[idx_p, :, :, 1] = m_loc[:, :, idx_p]
                pack_loc[idx_p, :, :, 2] = l_loc[:, :, idx_p]
                pack_loc[idx_p, :, :, 3:] = acc_loc[:, :, idx_p, :]
            gathered = torch.empty((cp_world * max_pages_per_rank, B, H_q, D + 3), device=q.device, dtype=torch.float32)
            dist.all_gather_into_tensor(gathered, pack_loc.contiguous(), group=cp_group)

            m_all = torch.full((B, H_q, n_total_pages), -float("inf"), device=q.device, dtype=torch.float32)
            l_all = torch.zeros((B, H_q, n_total_pages), device=q.device, dtype=torch.float32)
            acc_all = torch.zeros((B, H_q, n_total_pages, D), device=q.device, dtype=torch.float32)
            pids_host = gathered[:, 0, 0, 0].cpu().tolist()
            for slot_i, pid_f in enumerate(pids_host):
                pid = round(pid_f)
                if 0 <= pid < n_total_pages:
                    m_all[:, :, pid] = gathered[slot_i, :, :, 1]
                    l_all[:, :, pid] = gathered[slot_i, :, :, 2]
                    acc_all[:, :, pid, :] = gathered[slot_i, :, :, 3:]

        if HAS_TRITON and q.is_cuda:
            out = torch.empty((B, H_q, D), device=q.device, dtype=out_dt)
            _cp_page_merge_rn_kernel[(B, H_q)](
                m_all, l_all, acc_all, out,
                n_total_pages,
                m_all.stride(0), m_all.stride(1), m_all.stride(2),
                acc_all.stride(0), acc_all.stride(1), acc_all.stride(2),
                out.stride(0), out.stride(1),
                HEAD_DIM=D, num_warps=4,
            )
            return out

        m_run = torch.full((B, H_q), -float("inf"), device=q.device, dtype=torch.float32)
        l_run = torch.zeros((B, H_q), device=q.device, dtype=torch.float32)
        acc_run = torch.zeros((B, H_q, D), device=q.device, dtype=torch.float32)
        for p in range(n_total_pages):
            mp = m_all[:, :, p]
            lp = l_all[:, :, p]
            ap = acc_all[:, :, p, :]
            valid = lp > 0.0
            m_new = torch.where(valid, torch.maximum(m_run, mp), m_run)
            a_old = torch.where(valid, torch.where(m_run == -float("inf"), torch.zeros_like(m_run), torch.exp(m_run - m_new)), torch.ones_like(m_run))
            a_new = torch.where(valid, torch.exp(mp - m_new), torch.zeros_like(mp))
            l_run = l_run * a_old + lp * a_new
            acc_run = acc_run * a_old[..., None] + ap * a_new[..., None]
            m_run = m_new
        return (acc_run / l_run[..., None]).to(out_dt)


# ==============================================================================
# 4. Expert Parallelism (`EP`): All-to-All Dispatch + Canonical Slot Tree Combine
# ==============================================================================

class ExpertParallelCanonicalCombine:
    """
    ``EP``-invariant Mixture-of-Experts execution (`EP in {1, 2, 4, 8, 16}` across NVLink & RDMA):
      1. Canonicalizes selected ``(top_k_indices, top_k_weights)`` by sorting strictly in
         **ascending ``expert_id``** order (`router_slot = 0 .. k - 1`) before dispatch.
      2. Dispatches tokens + ``(token_idx, router_slot, expert_id, weight)`` via
         ``dist.all_to_all_single`` to the rank owning ``expert_id``.
      3. Evaluates each local expert using row-invariant ``batch_invariant_linear`` (so
         co-passenger traffic from other ``DP``/``EP`` ranks never alters expert numerics).
      4. Returns weighted expert outputs via ``dist.all_to_all_single``, scatters each vector
         into its unique ``[M_local, k, D]`` ``router_slot`` (zero ``atomicAdd``!), and folds
         ``0 .. k - 1`` via an IEEE ``.rn`` binary tree.
    """

    def __init__(self, num_experts: int, top_k: int) -> None:
        self.num_experts = num_experts
        self.top_k = top_k

    def forward_ep(
        self,
        hidden_states: torch.Tensor,          # [M_local, D]
        top_k_indices: torch.Tensor,          # [M_local, k]
        top_k_weights: torch.Tensor,          # [M_local, k] (float32)
        local_gate_up_proj: torch.Tensor,     # [E_local, 2 * I, D]
        local_down_proj: torch.Tensor,        # [E_local, D, I]
        ep_rank: int = 0,
        ep_world: int = 1,
        ep_group: dist.ProcessGroup | None = None,
        expert_rank_map: torch.Tensor | None = None,  # Optional custom expert -> rank placement `[num_experts]`
    ) -> torch.Tensor:
        M_loc, D = hidden_states.shape
        k = self.top_k
        dev = hidden_states.device
        out_dt = hidden_states.dtype

        # Step 1: Canonicalize router slots in ascending `expert_id` order!
        sort_pos = top_k_indices.argsort(dim=-1)
        canon_ids = top_k_indices.gather(-1, sort_pos)
        canon_wts = top_k_weights.float().gather(-1, sort_pos)

        experts_per_rank = self.num_experts // ep_world
        if expert_rank_map is None:
            dest_ranks = torch.div(canon_ids, experts_per_rank, rounding_mode="floor")
            local_eids = canon_ids % experts_per_rank
        else:
            # Custom / load-balanced placement map `[num_experts] -> (rank, local_eid)`
            dest_ranks = expert_rank_map[canon_ids, 0]
            local_eids = expert_rank_map[canon_ids, 1]

        if ep_world == 1:
            slot_buf = torch.zeros((M_loc, k, D), device=dev, dtype=torch.float32)
            for e_loc in range(experts_per_rank):
                tok_i, slot_j = torch.where(local_eids == e_loc)
                if tok_i.numel() == 0:
                    continue
                x_e = hidden_states[tok_i]
                gu = batch_invariant_linear(x_e, local_gate_up_proj[e_loc])
                g, u = gu.chunk(2, dim=-1)
                act = (F.silu(g.float()) * u.float()).to(out_dt)
                y_e = batch_invariant_linear(act, local_down_proj[e_loc])
                slot_buf[tok_i, slot_j] = y_e.float() * canon_wts[tok_i, slot_j, None]
            return self._fold_slots(slot_buf, out_dt)

        # Multi-GPU / Multi-Node All-to-All dispatch
        flat_dest = dest_ranks.reshape(-1)
        flat_tok = torch.arange(M_loc, device=dev, dtype=torch.int64)[:, None].expand(M_loc, k).reshape(-1)
        flat_slot = torch.arange(k, device=dev, dtype=torch.int64)[None, :].expand(M_loc, k).reshape(-1)
        flat_leid = local_eids.reshape(-1).to(torch.int64)
        flat_wt = canon_wts.reshape(-1)

        order = torch.argsort(flat_dest, stable=True)
        sorted_dest = flat_dest[order]
        send_counts = torch.bincount(sorted_dest, minlength=ep_world).to(torch.int64)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=ep_group)

        s_splits = send_counts.cpu().tolist()
        r_splits = recv_counts.cpu().tolist()
        tot_recv = int(sum(r_splits))

        send_x = hidden_states[flat_tok[order]].contiguous()
        flat_eid = flat_leid[order].contiguous()
        recv_x = torch.empty((tot_recv, D), device=dev, dtype=out_dt)
        recv_eid = torch.empty((tot_recv,), device=dev, dtype=torch.int64)

        dist.all_to_all_single(recv_x, send_x, output_split_sizes=r_splits, input_split_sizes=s_splits, group=ep_group)
        dist.all_to_all_single(recv_eid, flat_eid, output_split_sizes=r_splits, input_split_sizes=s_splits, group=ep_group)

        # Evaluate local experts via row-invariant coset GEMM
        recv_y = torch.empty_like(recv_x)
        for e_loc in range(local_gate_up_proj.shape[0]):
            idx_e = torch.where(recv_eid == e_loc)[0]
            if idx_e.numel() == 0:
                continue
            gu = batch_invariant_linear(recv_x[idx_e], local_gate_up_proj[e_loc])
            g, u = gu.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(out_dt)
            recv_y[idx_e] = batch_invariant_linear(act, local_down_proj[e_loc])

        # Return expert outputs to origin ranks via inverse All-to-All
        ret_y = torch.empty_like(send_x)
        dist.all_to_all_single(ret_y, recv_y, output_split_sizes=s_splits, input_split_sizes=r_splits, group=ep_group)

        # Scatter into unique `(tok_idx, router_slot)` — zero collisions, zero atomicAdd!
        slot_buf = torch.zeros((M_loc, k, D), device=dev, dtype=torch.float32)
        orig_tok = flat_tok[order]
        orig_slot = flat_slot[order]
        slot_buf[orig_tok, orig_slot] = ret_y.float() * flat_wt[order, None]
        return self._fold_slots(slot_buf, out_dt)

    def _fold_slots(self, slot_buf: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        M_loc, k, D = slot_buf.shape
        if HAS_TRITON and slot_buf.is_cuda:
            out = torch.empty((M_loc, D), device=slot_buf.device, dtype=out_dtype)
            sc = slot_buf.contiguous()
            _moe_slot_tree_combine_rn_kernel[(M_loc, triton.cdiv(D, 256))](
                sc, out, M_loc, D, sc.stride(0), sc.stride(1), out.stride(0), TOP_K=k, BLOCK_D=256, num_warps=4
            )
            return out
        # CPU exact binary butterfly over `k` when `k` is power of 2
        if (k & (k - 1)) == 0:
            slabs = slot_buf.permute(1, 0, 2).contiguous()  # [k, M, D]
            return canonical_butterfly_fold_slabs(slabs, out_dtype=out_dtype)
        acc = slot_buf[:, 0].clone()
        for j in range(1, k):
            acc = canonical_fadd_rn_fp32(acc, slot_buf[:, j])
        return acc.to(out_dtype)


# ==============================================================================
# 5. Pipeline Parallelism (`PP`): Microbatch-Invariant Stage Runner
# ==============================================================================

def run_pipeline_parallel_stages(
    x_full: torch.Tensor | None,
    local_layers: list[tuple[torch.Tensor, torch.Tensor]],
    pp_rank: int,
    pp_world: int,
    microbatch_size: int,
    batch_size: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    pp_group: dist.ProcessGroup | None = None,
) -> torch.Tensor | None:
    """
    Execute a ``PP`` stage over ``microbatch_size`` slices using ``batch_invariant_linear``
    and P2P ``isend`` / ``irecv``. Guarantees ``PP = 1 == PP = 2 == PP = 4`` across all
    microbatch sizes ``1 .. batch_size``.
    """
    out_chunks: list[torch.Tensor] = []
    for mb0 in range(0, batch_size, microbatch_size):
        mb_len = min(microbatch_size, batch_size - mb0)
        if pp_rank == 0:
            assert x_full is not None
            h = x_full[mb0 : mb0 + mb_len].contiguous()
        else:
            h = torch.empty((mb_len, hidden_dim), device=device, dtype=dtype)
            req = dist.irecv(h, src=pp_rank - 1, group=pp_group)
            req.wait()

        for w_up, w_down in local_layers:
            gu = batch_invariant_linear(h, w_up)
            g, u = gu.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(dtype)
            h = h + batch_invariant_linear(act, w_down)

        if pp_rank < pp_world - 1:
            sreq = dist.isend(h.contiguous(), dst=pp_rank + 1, group=pp_group)
            sreq.wait()
        else:
            out_chunks.append(h)

    if pp_rank == pp_world - 1:
        return torch.cat(out_chunks, dim=0)
    return None


__all__ = [
    "ContextParallelPageLSE",
    "ExpertParallelCanonicalCombine",
    "HierarchicalNodeRDMAButterfly",
    "make_hierarchical_nvlink_rdma_schedule",
    "run_pipeline_parallel_stages",
]
