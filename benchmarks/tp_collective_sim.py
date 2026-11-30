#!/usr/bin/env python3
"""
Multi-Rank TP Collective Invariance Simulation & Verification Benchmark
=======================================================================

Executes real :class:`ColumnParallelLinear`, :func:`batch_invariant_swiglu`, and
:class:`RowParallelLinear` forward passes across ``TP in {1, 2, 4, 8, 16}``
(FP32 & BF16, ``K in {4096, 14336}``) plus Borel/XOR rank permutations, verifying
algebraic equivalence via :func:`fleet_invariant_ops.collectives.make_distributed_tp_schedule`
and empirical ``0.0 ULP`` bit-identity vs standard Ring/Comb collectives.

Usage:
    python benchmarks/tp_collective_sim.py --quick
    python benchmarks/tp_collective_sim.py --out tp_sim_results.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from fleet_invariant_ops import batch_invariant_swiglu
from fleet_invariant_ops.collectives import (
    ColumnParallelLinear,
    RowParallelLinear,
    canonical_butterfly_fold_slabs,
    make_distributed_tp_schedule,
)
from fleet_invariant_ops.verify import (
    check_schedule_equivalence,
    f2_matvec,
    max_ulp_diff_f32,
)
from fleet_invariant_ops.verify.f2_flag_algebra import raw_bits_tensor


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


@torch.no_grad()
def simulate_tp_mlp_forward(
    x_in: torch.Tensor,          # [B, D_in]
    w_col: torch.Tensor,         # [2 * K, D_in] (stacked gate_proj & up_proj weights)
    w_row: torch.Tensor,         # [D_out, K]    (down_proj weight)
    tp: int,
    mode: Literal["chunk_reset_butterfly", "standard_ring_comb"],
    n_slabs: int = 16,
    rank_perm: Sequence[int] | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Multi-rank execution of `ColumnParallelLinear (gate, up) -> batch_invariant_swiglu -> RowParallelLinear`:
      1. Each rank `r in 0..TP-1` instantiates `ColumnParallelLinear` for `gate_proj` and `up_proj`
         and evaluates `h_r = batch_invariant_swiglu(cat([gate_r, up_r]))`.
      2. Each rank `r` instantiates `RowParallelLinear`:
         - `chunk_reset_butterfly`: `n_slabs_global=n_slabs` (`n_slabs // tp` local slabs)
           folded across ranks via `canonical_butterfly_fold_slabs`.
         - `standard_ring_comb`: `n_slabs_global=tp` (`1` contiguous local shard per rank)
           reduced sequentially across ranks via Ring `Comb`.
    """
    D_in = x_in.shape[1]
    assert w_col.shape[1] == D_in and w_col.shape[0] % 2 == 0
    K = w_col.shape[0] // 2
    D_out = w_row.shape[0]
    assert w_row.shape == (D_out, K)
    assert K % tp == 0 and K % n_slabs == 0 and n_slabs % tp == 0

    w_gate = w_col[:K]
    w_up = w_col[K:]
    eff_slabs_global = n_slabs if mode == "chunk_reset_butterfly" else tp

    rank_partials: list[torch.Tensor] = []
    for r in range(tp):
        gate_proj = ColumnParallelLinear(D_in, K, tp_size=tp, rank=r, bias=False, dtype=x_in.dtype).to(x_in.device)
        up_proj = ColumnParallelLinear(D_in, K, tp_size=tp, rank=r, bias=False, dtype=x_in.dtype).to(x_in.device)
        down_proj = RowParallelLinear(
            K, D_out, tp_size=tp, rank=r, n_slabs_global=eff_slabs_global, bias=False, dtype=x_in.dtype
        ).to(x_in.device)
        gate_proj.load_from_full_weight(w_gate)
        up_proj.load_from_full_weight(w_up)
        down_proj.load_from_full_weight(w_row)

        h_r = batch_invariant_swiglu(torch.cat([gate_proj(x_in), up_proj(x_in)], dim=-1))
        if mode == "chunk_reset_butterfly":
            if tp == 1 and rank_perm is None and out_dtype == x_in.dtype:
                return down_proj(h_r)
            rank_partials.append(down_proj.forward_local_partial_fp32(h_r))
        elif mode == "standard_ring_comb":
            rank_partials.append(down_proj.forward_local_partial_fp32(h_r).to(out_dtype))
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    if mode == "chunk_reset_butterfly":
        ordered = [rank_partials[r] for r in rank_perm] if rank_perm is not None else rank_partials
        return canonical_butterfly_fold_slabs(torch.stack(ordered, dim=0), out_dtype=out_dtype)
    return _ring_comb_allreduce(rank_partials, ring_order=rank_perm)


def _compare_raw_bits(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    ba = raw_bits_tensor(a)
    bb = raw_bits_tensor(b)
    n_diff = int(np.sum(ba != bb))
    total = int(ba.size)
    max_abs = float((a.float() - b.float()).abs().max().item())
    if a.dtype == torch.float32:
        max_ulp = max_ulp_diff_f32(ba, bb)
    else:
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


def run_tp_collective_invariance_benchmark(*, quick: bool = False) -> dict[str, Any]:
    """
    1. Algebraic verification across `TP in {1, 2, 4, 8, 16}` + rank permutations using
       `DistributedLinearLayout` + `check_schedule_equivalence`.
    2. Empirical PyTorch verification on `ColumnParallelLinear -> batch_invariant_swiglu -> RowParallelLinear`
       across `TP in {1, 2, 4, 8, 16}` plus rank permutations (XOR shift `r ^ 5`, Borel swap, cyclic shift).
    """
    tps = (1, 2, 4, 8, 16)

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

    empirical: dict[str, Any] = {}
    B, D_in, D_out = (4, 32, 32) if quick else (8, 64, 64)
    k_sizes = (256,) if quick else (4096, 14336)

    for K in k_sizes:
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            g = torch.Generator().manual_seed(2026 + K + (0 if dt_name == "fp32" else 1))
            x_in = torch.randn((B, D_in), generator=g, dtype=dt)
            w_col = torch.randn((2 * K, D_in), generator=g, dtype=dt) * (1.0 / np.sqrt(D_in))
            w_row = torch.randn((D_out, K), generator=g, dtype=dt) * (1.0 / np.sqrt(K))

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

            xor5_perm = [r ^ 5 for r in range(8)]
            borel_perm = [f2_matvec((1, 3, 7), r) ^ 3 for r in range(8)]
            cyclic_perm = [(r + 1) % 8 for r in range(8)]

            y_b_xor5 = simulate_tp_mlp_forward(
                x_in, w_col, w_row, tp=8, mode="chunk_reset_butterfly", rank_perm=xor5_perm, out_dtype=dt
            )
            y_b_borel = simulate_tp_mlp_forward(
                x_in, w_col, w_row, tp=8, mode="chunk_reset_butterfly", rank_perm=borel_perm, out_dtype=dt
            )
            y_r_tp8 = simulate_tp_mlp_forward(x_in, w_col, w_row, tp=8, mode="standard_ring_comb", out_dtype=dt)
            y_r_xor5 = simulate_tp_mlp_forward(
                x_in, w_col, w_row, tp=8, mode="standard_ring_comb", rank_perm=xor5_perm, out_dtype=dt
            )
            y_r_cyc = simulate_tp_mlp_forward(
                x_in, w_col, w_row, tp=8, mode="standard_ring_comb", rank_perm=cyclic_perm, out_dtype=dt
            )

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-rank TP collective invariance benchmark.")
    parser.add_argument("--out", type=str, default="", help="Optional JSON path to save benchmark output.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke sweep on compact hidden size.")
    args = parser.parse_args()

    report = run_tp_collective_invariance_benchmark(quick=args.quick)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Saved benchmark report to {args.out}")


if __name__ == "__main__":
    main()
