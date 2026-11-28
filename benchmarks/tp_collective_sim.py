"""
Multi-Rank TP Collective Invariance Simulation & Verification Benchmark
=======================================================================

Simulates RowParallel + ColumnParallel MLP forward passes across ``TP in {1, 2, 4, 8, 16}``
(FP32 & BF16, ``K in {4096, 14336}``) plus Borel/XOR rank permutations, verifying
algebraic equivalence via :func:`fleet_invariant_ops.collectives.make_distributed_tp_schedule`
and empirical ``0.0 ULP`` bit-identity vs standard Ring/Comb collectives.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from fleet_invariant_ops.collectives import make_distributed_tp_schedule
from fleet_invariant_ops.verify import (
    check_schedule_equivalence,
    f2_matvec,
    max_ulp_diff_f32,
)
from fleet_invariant_ops.verify.f2_flag_algebra import raw_bits_tensor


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


if __name__ == "__main__":
    print(json.dumps(run_tp_collective_invariance_benchmark(), indent=2))
