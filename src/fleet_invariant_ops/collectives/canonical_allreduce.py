"""
Extension E1.4: Topology-Invariant Distributed Collectives (`tp_collective_invariance.py`).

Extends `f2_flag_algebra.LinearLayout` hardware axes with multi-GPU `Rank` bits:
    H_dist = Reg x Thr x Wrp x CTA_K x Iter_K x Rank   (TP = 2^{d_Rank} in {1, 2, 4, 8, 16})

Proves algebraically (via the exact same Borel/trivial stabilizer theorem) and verifies
empirically on multi-rank simulated PyTorch float32 & bfloat16 tensor shards
(`TP_ColumnLinear -> SiLU -> TP_RowLinear + AllReduce` across `K = 4096` and `K = 14336`):
  1. Standard `TP_RowLinear + NCCL Ring AllReduce` (`Comb` over `Iter_K` + `Comb` over `Rank`,
     `Stab(Comb) = {I} x {0}`):
     - Flips bits under rank permutation (`r -> r ^ 1`, cyclic shift) AND whenever changing
       TP degree (`TP = 1 -> 2 -> 4 -> 8 -> 16`, > 0 ULP drift!).
  2. `Chunk-Reset` (`N_SLABS = 16`, fixed logical slab boundaries independent of `TP`) +
     Canonical Butterfly Tree AllReduce (`NVLS` / Rabenseifner, `Stab(Butterfly) = U_d(F2) |x F2^d`):
     - Coalesces intra-rank slab butterfly (`d_local = 4 - d_Rank`) + inter-rank butterfly (`d_Rank`)
       into the **exact same `d = 4` complete flag `Fl(F2^4)`** for ALL `TP in {1, 2, 4, 8, 16}`!
     - Achieves **strictly `0` bit mismatches (`torch.equal == True`, `0.0 ULP`)** across
       ALL `TP in {1, 2, 4, 8, 16}` AND ALL Borel / XOR rank permutations — making `TP = 8`
       distributed fleet runs 100% bit-reproducible on a single `TP = 1` debug GPU!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..verify.f2_flag_algebra import (
    CombinatorKind,
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
    check_schedule_equivalence,
    f2_matvec,
    max_ulp_diff_f32,
    raw_bits_tensor,
)

HW_LEVELS_DIST: tuple[str, ...] = ("Reg", "Thr", "Wrp", "CTA_K", "Iter_K", "Rank")


# ---------------------------------------------------------------------------
# 1. Distributed LinearLayout Extending H with Multi-GPU `Rank` Bits
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. Multi-Rank PyTorch Simulator: TP_ColumnLinear -> SiLU -> TP_RowLinear + AllReduce
# ---------------------------------------------------------------------------


def _canonical_slab_gemm(
    x_shard: torch.Tensor,     # [B, K_shard] (fp32 or bf16)
    w_shard: torch.Tensor,     # [K_shard, N] (fp32 or bf16)
    num_local_slabs: int,
    tile_k: int = 64,
    collective_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Chunk-Reset local slab GEMM:
      Splits `x_shard, w_shard` into `num_local_slabs` exact logical slabs, computing each
      slab independently with identical inner-K tile loop (`tile_k = 64`, reset to `-0.0f`
      at each slab boundary!), casting each canonical slab to `collective_dtype` (fp32 or
      production NVLink bf16), and reducing local slabs with a canonical binary butterfly tree.
    """
    B, K_shard = x_shard.shape
    N = w_shard.shape[1]
    assert K_shard % num_local_slabs == 0
    slab_k = K_shard // num_local_slabs
    assert slab_k % tile_k == 0

    slab_outputs: list[torch.Tensor] = []
    for s in range(num_local_slabs):
        s_lo = s * slab_k
        # Reset FP32 accumulator cleanly to -0.0f at each slab boundary
        acc = torch.full((B, N), -0.0, dtype=torch.float32)
        for k0 in range(s_lo, s_lo + slab_k, tile_k):
            # Identical fixed-tile K-slice matmul independent of TP degree
            xt = x_shard[:, k0 : k0 + tile_k].float()
            wt = w_shard[k0 : k0 + tile_k, :].float()
            acc = acc + torch.matmul(xt, wt)
        slab_outputs.append(acc.to(collective_dtype))

    # Canonical depth-log2(num_local_slabs) binary butterfly tree over local slabs
    cur = slab_outputs
    while len(cur) > 1:
        cur = [cur[i] + cur[i + 1] for i in range(0, len(cur), 2)]
    return cur[0]


def _butterfly_allreduce(
    rank_partials: Sequence[torch.Tensor],
    rank_perm: Sequence[int] | None = None,
) -> torch.Tensor:
    """
    Canonical Butterfly / Rabenseifner / NVLS Tree AllReduce across `TP = 2^r` ranks.
    When `rank_perm` is any Borel/XOR permutation (e.g. `r ^ sigma`), every tree level pairs
    identical cosets in commutative FP32 `a + b == b + a`!
    """
    n_ranks = len(rank_partials)
    ordered = [rank_partials[r] for r in rank_perm] if rank_perm is not None else list(rank_partials)
    cur = ordered
    while len(cur) > 1:
        cur = [cur[i] + cur[i + 1] for i in range(0, len(cur), 2)]
    return cur[0]


def _ring_comb_allreduce(
    rank_partials: Sequence[torch.Tensor],
    ring_order: Sequence[int] | None = None,
) -> torch.Tensor:
    """Standard sequential NCCL Ring AllReduce (`Comb` over `Rank` order)."""
    ordered = [rank_partials[r] for r in ring_order] if ring_order is not None else list(rank_partials)
    acc = ordered[0]
    for i in range(1, len(ordered)):
        acc = acc + ordered[i]
    return acc


def simulate_tp_mlp_forward(
    x_in: torch.Tensor,          # [B, D_in]
    w_col: torch.Tensor,         # [D_in, K]  (ColumnParallelLinear weight)
    w_row: torch.Tensor,         # [K, D_out] (RowParallelLinear weight)
    tp: int,
    mode: Literal["chunk_reset_butterfly", "standard_ring_comb"],
    n_slabs: int = 16,
    rank_perm: Sequence[int] | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Exact multi-rank simulation of `TP_ColumnLinear -> SiLU -> TP_RowLinear + AllReduce`:
      1. Each rank `r in 0..TP-1` slices its exact column shard `w_col[:, r*K_s : (r+1)*K_s]`
         and computes `h_r = SiLU(x_in @ w_col_r)` (100% shard-local, identical per feature!).
      2. Each rank `r` computes its `TP_RowLinear` partial sum against `w_row[r*K_s : (r+1)*K_s, :]`:
         - `standard_ring_comb`: contiguous `torch.matmul(h_r.float(), w_row_r.float())`
           followed by sequential Ring AllReduce across ranks.
         - `chunk_reset_butterfly`: `_canonical_slab_gemm` over `n_slabs // tp` fixed slabs
           followed by canonical Butterfly Tree AllReduce across ranks.
    """
    K = w_col.shape[1]
    assert K % tp == 0 and K % n_slabs == 0 and n_slabs % tp == 0
    k_shard = K // tp

    # ColumnParallelLinear: compute per-shard hidden activations with fixed 64-col blocks
    # so even ColumnParallelLinear is bit-identical across all TP!
    rank_partials: list[torch.Tensor] = []
    for r in range(tp):
        lo = r * k_shard
        hi = lo + k_shard
        # Tile column-parallel matmul in exact 64-feature blocks so h[:, lo:hi] is TP-invariant
        h_blocks = []
        for c0 in range(lo, hi, 64):
            h_blk = F.silu(torch.matmul(x_in.float(), w_col[:, c0 : c0 + 64].float()))
            if x_in.dtype == torch.bfloat16:
                h_blk = h_blk.to(torch.bfloat16)
            h_blocks.append(h_blk)
        h_r = torch.cat(h_blocks, dim=1)
        w_row_r = w_row[lo:hi, :]

        if mode == "chunk_reset_butterfly":
            partial_r = _canonical_slab_gemm(
                h_r, w_row_r, num_local_slabs=n_slabs // tp, tile_k=64, collective_dtype=out_dtype
            )
        elif mode == "standard_ring_comb":
            # Standard tiled sequential accumulation over K/TP inside each rank, cast to
            # collective wire dtype (fp32 or production NVLink bf16) before Ring AllReduce
            B_sz, _ = h_r.shape
            N_sz = w_row_r.shape[1]
            acc = torch.zeros((B_sz, N_sz), dtype=torch.float32)
            for k0 in range(0, k_shard, 64):
                acc = acc + torch.matmul(h_r[:, k0 : k0 + 64].float(), w_row_r[k0 : k0 + 64, :].float())
            partial_r = acc.to(out_dtype)
        else:
            raise ValueError(mode)
        rank_partials.append(partial_r)

    if mode == "chunk_reset_butterfly":
        y_out = _butterfly_allreduce(rank_partials, rank_perm=rank_perm)
    else:
        y_out = _ring_comb_allreduce(rank_partials, ring_order=rank_perm)

    return y_out


def _compare_raw_bits(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    ba = raw_bits_tensor(a)
    bb = raw_bits_tensor(b)
    n_diff = int(np.sum(ba != bb))
    total = int(ba.size)
    max_abs = float((a.float() - b.float()).abs().max().item())
    if a.dtype == torch.float32:
        max_ulp = max_ulp_diff_f32(ba, bb)
    else:
        # BF16 ULP via sign-magnitude int32
        ia = ba.astype(np.int32)
        ib = bb.astype(np.int32)
        la = np.where((ia & 0x8000) != 0, -1 - (ia & 0x7FFF), ia & 0x7FFF)
        lb = np.where((ib & 0x8000) != 0, -1 - (ib & 0x7FFF), ib & 0x7FFF)
        max_ulp = float(np.max(np.abs(la - lb)))
    return {
        "torch_equal": bool(torch.equal(a, b) and n_diff == 0),
        "differing_elements": n_diff,
        "total_elements": total,
        "pct_differing": round(100.0 * n_diff / max(1, total), 3),
        "max_ulp": max_ulp,
        "max_abs_diff": round(max_abs, 8),
    }


def run_tp_collective_invariance_benchmark() -> dict[str, Any]:
    """
    1. Algebraic verification across `TP in {1, 2, 4, 8, 16}` + rank permutations using
       `DistributedLinearLayout` + `check_schedule_equivalence`.
    2. Empirical PyTorch verification on `TP_ColumnLinear -> SiLU -> TP_RowLinear + AllReduce`
       for `K in {4096, 14336}` in both `float32` and `bfloat16` across `TP in {1, 2, 4, 8, 16}`
       plus rank permutations (XOR shift `r ^ 3`, Borel swap, cyclic shift).
    """
    tps = (1, 2, 4, 8, 16)

    # 1. Algebraic proofs via `f2_flag_algebra.check_schedule_equivalence`
    bfly_scheds = {tp: make_distributed_tp_schedule(tp, 16, "chunk_reset_butterfly") for tp in tps}
    ring_scheds = {tp: make_distributed_tp_schedule(tp, 16, "standard_ring_comb") for tp in tps}

    bfly_tp8_xor3 = make_distributed_tp_schedule(8, 16, "chunk_reset_butterfly", rank_xor_perm=3)
    bfly_tp8_borel = make_distributed_tp_schedule(
        8, 16, "chunk_reset_butterfly", rank_xor_perm=5, rank_borel_cols=(1, 2 ^ 1, 4 ^ 2 ^ 1)
    )
    ring_tp8_xor1 = make_distributed_tp_schedule(8, 16, "standard_ring_comb", rank_xor_perm=1)

    alg_report = {
        "butterfly_all_TP_1_2_4_8_16_equiv_to_TP1": all(
            check_schedule_equivalence(bfly_scheds[1], bfly_scheds[tp]) for tp in tps
        ),
        "butterfly_TP8_xor3_equiv_to_TP1": check_schedule_equivalence(bfly_scheds[1], bfly_tp8_xor3),
        "butterfly_TP8_borel_and_xor5_equiv_to_TP1": check_schedule_equivalence(bfly_scheds[1], bfly_tp8_borel),
        "ring_comb_TP2_equiv_to_TP1": check_schedule_equivalence(ring_scheds[1], ring_scheds[2]),
        "ring_comb_TP8_equiv_to_TP1": check_schedule_equivalence(ring_scheds[1], ring_scheds[8]),
        "ring_comb_TP8_xor1_equiv_to_TP8": check_schedule_equivalence(ring_scheds[8], ring_tp8_xor1),
    }
    assert alg_report["butterfly_all_TP_1_2_4_8_16_equiv_to_TP1"] is True
    assert alg_report["butterfly_TP8_xor3_equiv_to_TP1"] is True
    assert alg_report["butterfly_TP8_borel_and_xor5_equiv_to_TP1"] is True
    assert alg_report["ring_comb_TP2_equiv_to_TP1"] is False
    assert alg_report["ring_comb_TP8_equiv_to_TP1"] is False
    assert alg_report["ring_comb_TP8_xor1_equiv_to_TP8"] is False

    # 2. Empirical PyTorch multi-rank shard verification across K in {4096, 14336} & {fp32, bf16}
    empirical: dict[str, Any] = {}
    B, D_in, D_out = 8, 64, 64

    for K in (4096, 14336):
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            g = torch.Generator().manual_seed(2026 + K + (0 if dt_name == "fp32" else 1))
            x_in = torch.randn((B, D_in), generator=g, dtype=dt)
            w_col = torch.randn((D_in, K), generator=g, dtype=dt) * (1.0 / np.sqrt(D_in))
            w_row = torch.randn((K, D_out), generator=g, dtype=dt) * (1.0 / np.sqrt(K))

            ref_bfly = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=1, mode="chunk_reset_butterfly", out_dtype=dt)
            ref_ring = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=1, mode="standard_ring_comb", out_dtype=dt)

            bfly_vs_tp1: dict[str, Any] = {}
            ring_vs_tp1: dict[str, Any] = {}

            for tp in tps:
                y_b = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=tp, mode="chunk_reset_butterfly", out_dtype=dt)
                y_r = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=tp, mode="standard_ring_comb", out_dtype=dt)
                cmp_b = _compare_raw_bits(ref_bfly, y_b)
                cmp_r = _compare_raw_bits(ref_ring, y_r)
                assert cmp_b["torch_equal"] is True and cmp_b["max_ulp"] == 0.0
                bfly_vs_tp1[f"TP{tp}"] = cmp_b
                ring_vs_tp1[f"TP{tp}"] = cmp_r

            # Rank permutation tests at TP=8:
            # XOR permutation r -> r ^ 5 (stabilizer of Butterfly, breaks Ring Comb!)
            xor5_perm = [r ^ 5 for r in range(8)]
            # Borel upper-triangular permutation in U_3(F2) |x F2^3: M = (1, 3, 7), sig = 3
            borel_perm = [f2_matvec((1, 3, 7), r) ^ 3 for r in range(8)]
            # Cyclic shift [1,2,3,4,5,6,7,0] (breaks Ring Comb!)
            cyclic_perm = [(r + 1) % 8 for r in range(8)]

            y_b_xor5 = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="chunk_reset_butterfly", rank_perm=xor5_perm, out_dtype=dt)
            y_b_borel = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="chunk_reset_butterfly", rank_perm=borel_perm, out_dtype=dt)
            y_r_tp8 = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="standard_ring_comb", out_dtype=dt)
            y_r_xor5 = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="standard_ring_comb", rank_perm=xor5_perm, out_dtype=dt)
            y_r_cyc = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="standard_ring_comb", rank_perm=cyclic_perm, out_dtype=dt)

            cmp_b_xor5 = _compare_raw_bits(ref_bfly, y_b_xor5)
            cmp_b_borel = _compare_raw_bits(ref_bfly, y_b_borel)
            assert cmp_b_xor5["torch_equal"] is True and cmp_b_xor5["max_ulp"] == 0.0
            assert cmp_b_borel["torch_equal"] is True and cmp_b_borel["max_ulp"] == 0.0

            empirical[f"K{K}_{dt_name}"] = {
                "chunk_reset16_butterfly_vs_TP1": bfly_vs_tp1,
                "chunk_reset16_butterfly_TP8_xor5_vs_TP1": cmp_b_xor5,
                "chunk_reset16_butterfly_TP8_borel_vs_TP1": cmp_b_borel,
                "standard_ring_comb_vs_TP1": ring_vs_tp1,
                "standard_ring_comb_TP8_xor5_vs_TP8": _compare_raw_bits(y_r_tp8, y_r_xor5),
                "standard_ring_comb_TP8_cyclic_vs_TP8": _compare_raw_bits(y_r_tp8, y_r_cyc),
            }

    return {
        "algebraic_rank_extension_proofs": alg_report,
        "empirical_multi_rank_verification": empirical,
    }


# ==============================================================================
# Real Multi-GPU `torch.distributed` Canonical Butterfly AllReduce & Slab Folds
# ==============================================================================

import torch.distributed as dist  # noqa: E402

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
