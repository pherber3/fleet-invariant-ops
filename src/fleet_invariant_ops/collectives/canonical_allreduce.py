"""
TP-Invariant Canonical Collectives & Distributed F2 Flag Algebra (`TP = 1..16`)
===============================================================================

Extends :class:`fleet_invariant_ops.verify.LinearLayout` with a multi-GPU ``Rank``
axis and provides bit-exact ``torch.distributed`` canonical binary butterfly
AllReduce primitives (``recursive_doubling``, ``rabenseifner``, ``allgather_bfly``)
plus canonical FP32 ``.rn`` slab-folding operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import torch
import torch.distributed as dist

from ..verify.f2_flag_algebra import (
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
)


HW_LEVELS_DIST: tuple[str, ...] = ("Reg", "Thr", "Wrp", "CTA_K", "Iter_K", "Rank")


@dataclass(frozen=True)
class DistributedLinearLayout:
    """
    Exact F2-linear layout over H_dist = Reg x Thr x Wrp x CTA_K x Iter_K x Rank.
    Lowers cleanly to `f2_flag_algebra.LinearLayout` (packing `Rank` bits above `Iter_K`
    in the `Iter_K` hardware slot while tracking explicit `rank_bit_range`) so the exact
    same `<2 us` `check_schedule_equivalence` decision procedure governs multi-GPU collectives!
    """

    hw_dims: dict[str, int]
    d_out: int
    d_red: int
    L_out_cols: tuple[int, ...]
    L_red_cols: tuple[int, ...]
    affine_red_offset: int = 0
    rank_offset: int = field(init=False)

    def __post_init__(self) -> None:
        pos = 0
        for lvl in HW_LEVELS_DIST:
            if lvl == "Rank":
                object.__setattr__(self, "rank_offset", pos)
            pos += int(self.hw_dims.get(lvl, 0))
        if len(self.L_out_cols) != pos or len(self.L_red_cols) != pos:
            raise ValueError(f"Expected {pos} columns for {self.hw_dims}")

    def to_base_layout(self) -> LinearLayout:
        """Pack (Iter_K, Rank) into the outer hardware slot of `f2_flag_algebra.LinearLayout`."""
        base_dims = {
            "Reg": int(self.hw_dims.get("Reg", 0)),
            "Thr": int(self.hw_dims.get("Thr", 0)),
            "Wrp": int(self.hw_dims.get("Wrp", 0)),
            "CTA_K": int(self.hw_dims.get("CTA_K", 0)),
            "Iter_K": int(self.hw_dims.get("Iter_K", 0)) + int(self.hw_dims.get("Rank", 0)),
        }
        return LinearLayout(
            hw_dims=base_dims,
            d_out=self.d_out,
            d_red=self.d_red,
            L_out_cols=self.L_out_cols,
            L_red_cols=self.L_red_cols,
            affine_red_offset=self.affine_red_offset,
        )


def make_distributed_tp_schedule(
    tp: int,
    n_slabs: int = 16,
    mode: Literal["chunk_reset_butterfly", "standard_ring_comb"] = "chunk_reset_butterfly",
    rank_xor_perm: int = 0,
    rank_borel_cols: Sequence[int] | None = None,
) -> TypedReductionSchedule:
    """
    Build the exact algebraic `TypedReductionSchedule` for a `TP`-way RowParallelLinear + AllReduce
    over `n_slabs = 16` canonical K-slabs (`d_total = 4`):
      - `d_Rank = log2(TP)` bits live on the `Rank` hardware axis (`TP in {1, 2, 4, 8, 16}`),
      - `d_local = log2(n_slabs) - d_Rank` bits live on the intra-rank `Iter_K` axis.

    Under `chunk_reset_butterfly`:
      - Intra-rank slab reduction (`Iter_K`) is `Butterfly` over low slab bits `0 .. d_local - 1`,
      - Inter-rank AllReduce (`Rank`) is `Butterfly` (Rabenseifner / NVLS tree) over high slab bits
        `d_local .. 3`.
      - Because adjacent `Butterfly` stages coalesce into ONE `d = 4` complete flag `e_0 < e_1 < e_2 < e_3`,
        ALL `TP in {1, 2, 4, 8, 16}` AND ALL Borel/XOR rank relabelings prove algebraically equivalent!

    Under `standard_ring_comb`:
      - Intra-rank accumulation is `Comb` (sequential tiles across `K / TP`) and inter-rank NCCL Ring
        AllReduce is `Comb` over `Rank` bits (`Stab = {I} x {0}`), breaking equivalence both under
        rank permutations and across `TP` changes!
    """
    if tp <= 0 or (tp & (tp - 1)) != 0 or tp > n_slabs:
        raise ValueError(f"TP={tp} must be a power of 2 <= n_slabs={n_slabs}")
    d_total = n_slabs.bit_length() - 1
    d_rank = tp.bit_length() - 1
    d_local = d_total - d_rank

    local_cols = [1 << i for i in range(d_local)]
    if rank_borel_cols is not None:
        rank_cols = [c << d_local for c in rank_borel_cols]
    else:
        rank_cols = [1 << (d_local + i) for i in range(d_rank)]

    dlay = DistributedLinearLayout(
        hw_dims={"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": d_local, "Rank": d_rank},
        d_out=0,
        d_red=d_total,
        L_out_cols=(0,) * d_total,
        L_red_cols=tuple(local_cols + rank_cols),
        affine_red_offset=(rank_xor_perm << d_local),
    )
    base_lay = dlay.to_base_layout()

    stages: list[ReductionStage] = []
    if mode == "chunk_reset_butterfly":
        if d_local > 0:
            stages.append(ReductionStage("Butterfly", tuple(1 << i for i in range(d_local))))
        if d_rank > 0:
            stages.append(ReductionStage("Butterfly", tuple(1 << (d_local + i) for i in range(d_rank))))
    elif mode == "standard_ring_comb":
        # Two distinct Comb stages when TP > 1 (intra-rank local sum Comb, then inter-rank Ring Comb),
        # which does NOT coalesce with TP=1 single-Comb (parenthesization changes at rank boundaries!)
        if d_local > 0:
            stages.append(ReductionStage("Comb", tuple(1 << i for i in range(d_local))))
        if d_rank > 0:
            stages.append(ReductionStage("Comb", tuple(1 << (d_local + i) for i in range(d_rank))))
    else:
        raise ValueError(f"Unknown mode {mode}")

    return TypedReductionSchedule(
        layout=base_lay,
        stages=stages,
        name=f"{mode}_TP{tp}_xor{rank_xor_perm}",
    )


CANONICAL_BK: int = 64

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fadd_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fadd_rn_vec_kernel(a_ptr, b_ptr, out_ptr, n_elems, BLOCK_E: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < n_elems
        a = tl.load(a_ptr + offs, mask=mask, other=0.0)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, _fadd_rn(a, b), mask=mask)

    @triton.jit
    def _bfly_fold_slabs_kernel(
        ws_ptr,
        out_ptr,
        n_elems,
        stride_s,
        N_SLABS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < n_elems

        if N_SLABS == 2:
            s0 = tl.load(ws_ptr + 0 * stride_s + offs, mask=mask, other=0.0)
            s1 = tl.load(ws_ptr + 1 * stride_s + offs, mask=mask, other=0.0)
            res = _fadd_rn(s0, s1)
        elif N_SLABS == 4:
            s0 = tl.load(ws_ptr + 0 * stride_s + offs, mask=mask, other=0.0)
            s1 = tl.load(ws_ptr + 1 * stride_s + offs, mask=mask, other=0.0)
            s2 = tl.load(ws_ptr + 2 * stride_s + offs, mask=mask, other=0.0)
            s3 = tl.load(ws_ptr + 3 * stride_s + offs, mask=mask, other=0.0)
            res = _fadd_rn(_fadd_rn(s0, s1), _fadd_rn(s2, s3))
        elif N_SLABS == 8:
            s0 = tl.load(ws_ptr + 0 * stride_s + offs, mask=mask, other=0.0)
            s1 = tl.load(ws_ptr + 1 * stride_s + offs, mask=mask, other=0.0)
            s2 = tl.load(ws_ptr + 2 * stride_s + offs, mask=mask, other=0.0)
            s3 = tl.load(ws_ptr + 3 * stride_s + offs, mask=mask, other=0.0)
            s4 = tl.load(ws_ptr + 4 * stride_s + offs, mask=mask, other=0.0)
            s5 = tl.load(ws_ptr + 5 * stride_s + offs, mask=mask, other=0.0)
            s6 = tl.load(ws_ptr + 6 * stride_s + offs, mask=mask, other=0.0)
            s7 = tl.load(ws_ptr + 7 * stride_s + offs, mask=mask, other=0.0)
            q0 = _fadd_rn(_fadd_rn(s0, s1), _fadd_rn(s2, s3))
            q1 = _fadd_rn(_fadd_rn(s4, s5), _fadd_rn(s6, s7))
            res = _fadd_rn(q0, q1)
        else:
            res = tl.load(ws_ptr + offs, mask=mask, other=0.0)

        if OUT_IS_BF16:
            tl.store(out_ptr + offs, res.to(tl.bfloat16), mask=mask)
        else:
            tl.store(out_ptr + offs, res, mask=mask)


def canonical_fadd_rn_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact elementwise IEEE-754 ``add.rn.f32(a, b)`` with CUDA Triton & CPU paths."""
    assert a.dtype == torch.float32 and b.dtype == torch.float32 and a.shape == b.shape
    if a.numel() == 0:
        return out if out is not None else torch.empty_like(a)
    if HAS_TRITON and a.is_cuda and not (a.requires_grad or b.requires_grad):
        if out is None:
            out = torch.empty_like(a)
        n = a.numel()
        block_e = 1024
        _fadd_rn_vec_kernel[(triton.cdiv(n, block_e),)](
            a.contiguous().view(-1),
            b.contiguous().view(-1),
            out.view(-1),
            n,
            BLOCK_E=block_e,
        )
        return out
    if out is not None and not (a.requires_grad or b.requires_grad or out.requires_grad):
        torch.add(a, b, out=out)
        return out
    res = a + b
    if out is not None:
        out.copy_(res)
        return out
    return res


def canonical_butterfly_fold_slabs(
    slabs_fp32: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fold ``(N_slabs, *trailing)`` FP32 slabs via the canonical depth-log2(N_slabs) butterfly tree."""
    assert slabs_fp32.dtype == torch.float32
    n_slabs = slabs_fp32.shape[0]
    assert n_slabs >= 1 and (n_slabs & (n_slabs - 1)) == 0, f"n_slabs={n_slabs} must be power of 2"
    trailing = slabs_fp32.shape[1:]

    if n_slabs == 1:
        res = slabs_fp32[0]
        return res.to(out_dtype) if out_dtype != torch.float32 else res.clone()

    if (
        HAS_TRITON
        and slabs_fp32.is_cuda
        and not slabs_fp32.requires_grad
        and n_slabs in (2, 4, 8)
        and out_dtype in (torch.float32, torch.bfloat16)
    ):
        ws = slabs_fp32.contiguous()
        n_elems = int(ws[0].numel())
        out = torch.empty(trailing, device=ws.device, dtype=out_dtype)
        block_e = 1024
        _bfly_fold_slabs_kernel[(triton.cdiv(n_elems, block_e),)](
            ws,
            out.view(-1),
            n_elems,
            ws.stride(0),
            N_SLABS=n_slabs,
            BLOCK_E=block_e,
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
        )
        return out

    cur = slabs_fp32
    while cur.shape[0] > 1:
        cur = torch.stack(
            [canonical_fadd_rn_fp32(cur[i], cur[i + 1]) for i in range(0, cur.shape[0], 2)],
            dim=0,
        )
    res = cur[0]
    return res.to(out_dtype) if out_dtype != torch.float32 else res


def canonical_nvlink_butterfly_allreduce_fp32(
    partial: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    algo: Literal["auto", "recursive_doubling", "rabenseifner", "allgather_bfly"] = "auto",
) -> torch.Tensor:
    """
    Bit-exact binary butterfly AllReduce over ``torch.distributed`` for ANY power-of-2
    world size ``TP in {1, 2, 4, 8, 16, ...}``.
    """
    tp = dist.get_world_size(group)
    if tp == 1:
        return partial
    rank = dist.get_rank(group)
    assert (tp & (tp - 1)) == 0, f"TP={tp} must be a power of 2"
    assert partial.dtype == torch.float32 and partial.is_contiguous()

    n_elems = partial.numel()
    if algo == "auto":
        if n_elems * 4 > 2 * 1024 * 1024 and n_elems % tp == 0:
            algo = "rabenseifner"
        else:
            algo = "recursive_doubling"

    if algo == "allgather_bfly":
        gathered = torch.empty((tp, n_elems), device=partial.device, dtype=torch.float32)
        dist.all_gather_into_tensor(gathered, partial.view(-1), group=group)
        return canonical_butterfly_fold_slabs(gathered, out_dtype=torch.float32).view_as(partial)

    if algo == "recursive_doubling":
        cur = partial.clone()
        peer_buf = torch.empty_like(cur)
        step = 1
        while step < tp:
            peer = rank ^ step
            ops = [
                dist.P2POp(dist.isend, cur, peer, group=group),
                dist.P2POp(dist.irecv, peer_buf, peer, group=group),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            canonical_fadd_rn_fp32(cur, peer_buf, out=cur)
            step <<= 1
        return cur

    if algo == "rabenseifner":
        assert n_elems % tp == 0, f"rabenseifner requires numel ({n_elems}) divisible by TP ({tp})"
        flat = partial.view(-1).clone()
        lo = 0
        hi = n_elems
        history: list[tuple[int, int, int, int, int]] = []
        step = 1
        while step < tp:
            peer = rank ^ step
            mid = (lo + hi) // 2
            if (rank & step) == 0:
                keep_lo, keep_hi = lo, mid
                send_lo, send_hi = mid, hi
            else:
                send_lo, send_hi = lo, mid
                keep_lo, keep_hi = mid, hi
            recv_buf = torch.empty((keep_hi - keep_lo,), device=partial.device, dtype=torch.float32)
            ops = [
                dist.P2POp(dist.isend, flat[send_lo:send_hi], peer, group=group),
                dist.P2POp(dist.irecv, recv_buf, peer, group=group),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            canonical_fadd_rn_fp32(flat[keep_lo:keep_hi], recv_buf, out=flat[keep_lo:keep_hi])
            history.append((peer, send_lo, send_hi, keep_lo, keep_hi))
            lo, hi = keep_lo, keep_hi
            step <<= 1

        for peer, recv_lo, recv_hi, send_lo, send_hi in reversed(history):
            ops = [
                dist.P2POp(dist.isend, flat[send_lo:send_hi], peer, group=group),
                dist.P2POp(dist.irecv, flat[recv_lo:recv_hi], peer, group=group),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
        return flat.view_as(partial)

    raise ValueError(f"Unknown collective algo={algo!r}")
