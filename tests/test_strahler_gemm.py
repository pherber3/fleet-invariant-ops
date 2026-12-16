"""
End-to-end behavioral tests for the Streaming Horton-Strahler (`ctz(s + 1)`)
`S = 16` FP32 Butterfly GEMM and `SwapAB` F2-repair probe (`strahler_gemm.py`).

Tests observable public contracts only (following `test-behavior`):
  - Exact 0-ULP (`SHA-256` bitwise) parity against `tp_layers.tp_slab_butterfly_linear`
  - Exact 0-ULP TP-sharding invariance across `TP in {1, 2, 4, 8, 16}`
  - Exact 0-ULP batch-size invariance (`B=1` vs batched slices)
  - Non-multiple-of-256 and arbitrary `K` support (`K in {1152, 4096, 4128, 12288}` + odd `K`)
  - Both TN (`strahler_butterfly_linear`) and NN (`strahler_butterfly_mm`) + bias + FP32/BF16 outputs
  - `SwapAB` F2 repair: unrepaired non-Borel reduction flips vs 0 flips with Alg. 1 repair
"""

from __future__ import annotations

import hashlib

import pytest
import torch

from fleet_invariant_ops.collectives import (
    canonical_butterfly_fold_slabs,
    tp_slab_butterfly_linear,
)
from fleet_invariant_ops.strahler_gemm import (
    run_swapab_f2_repair_probe,
    strahler_butterfly_linear,
    strahler_butterfly_mm,
)


def _sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    raw = arr.view(torch.uint16).numpy() if arr.element_size() == 2 else arr.view(torch.uint32).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    va = a.detach().cpu().contiguous()
    vb = b.detach().cpu().contiguous()
    view_dt = torch.uint16 if va.element_size() == 2 else torch.uint32
    return bool(torch.equal(va.view(view_dt), vb.view(view_dt)))


@pytest.mark.parametrize("K", [1152, 4096, 4128, 12288])
def test_e2e_strahler_matches_tp_layers_and_all_tp_shards(K: int) -> None:
    """
    End-to-end verification that `strahler_butterfly_linear` matches `tp_layers.py`
    bit-for-bit (`0` ULP, identical `SHA-256`) across `TP in {1, 2, 4, 8, 16}` shard
    emulation, across `K in {1152, 4096, 4128, 12288}`, for both `BF16` and `FP32`
    outputs, with and without bias, and matches `strahler_butterfly_mm`.
    """
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    M = 16 if dev.type == "cuda" else 3
    N = 128 if dev.type == "cuda" else 16

    gen = torch.Generator(device="cpu").manual_seed(20261216 + K)
    a = torch.randn((M, K), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(dev)
    w_nk = (torch.randn((N, K), generator=gen, dtype=torch.float32) * (K**-0.5)).to(torch.bfloat16).to(dev)
    bias = (torch.randn((N,), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16).to(dev)

    # 1. Exact SHA-256 parity vs tp_layers.py reference (TP = 1, S_local = 16)
    ref_bf16 = tp_slab_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16)
    got_bf16 = strahler_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16)
    assert _sha256_tensor(got_bf16) == _sha256_tensor(ref_bf16)
    assert _bit_equal(got_bf16, ref_bf16)

    # 2. NN (`strahler_butterfly_mm`) bit-identical to TN (`strahler_butterfly_linear`)
    got_mm = strahler_butterfly_mm(a, w_nk.t().contiguous(), n_local_slabs=16, out_dtype=torch.bfloat16)
    assert _bit_equal(got_mm, ref_bf16)

    # 3. FP32 output & bias parity vs tp_layers.py
    ref_fp32 = tp_slab_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.float32, bias=bias)
    got_fp32 = strahler_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.float32, bias=bias)
    assert _bit_equal(got_fp32, ref_fp32)

    ref_bias = tp_slab_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16, bias=bias)
    got_bias = strahler_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16, bias=bias)
    assert _bit_equal(got_bias, ref_bias)

    # 4. Exact TP shard-emulation parity across TP in {1, 2, 4, 8, 16}
    for tp_size in (1, 2, 4, 8, 16):
        s_local = 16 // tp_size
        k_shard = K // tp_size
        partials = [
            strahler_butterfly_linear(
                a[:, r * k_shard : (r + 1) * k_shard].contiguous(),
                w_nk[:, r * k_shard : (r + 1) * k_shard].contiguous(),
                n_local_slabs=s_local,
                out_dtype=torch.float32,
            )
            for r in range(tp_size)
        ]
        folded = canonical_butterfly_fold_slabs(torch.stack(partials, dim=0), out_dtype=torch.bfloat16)
        assert _sha256_tensor(folded) == _sha256_tensor(ref_bf16), f"TP={tp_size} K={K} mismatch"

    # 5. Batch-size invariance: B=1 solo row 0 matches batched row 0 bit-for-bit
    solo0 = strahler_butterfly_linear(a[:1].contiguous(), w_nk, n_local_slabs=16, out_dtype=torch.bfloat16)
    assert _bit_equal(solo0[0], got_bf16[0])


def test_e2e_strahler_arbitrary_k_empty_slabs_and_tail_masking() -> None:
    """
    Verify arbitrary K values not divisible by 16 or 64 (including K < 16*64 with
    empty trailing slabs) execute cleanly, remain batch-invariant, and agree with
    FP64 ground truth to BF16 precision.
    """
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    for K in (17, 130, 300):
        gen = torch.Generator(device="cpu").manual_seed(999 + K)
        a = torch.randn((5, K), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(dev)
        w_nk = (torch.randn((32, K), generator=gen, dtype=torch.float32) * (K**-0.5)).to(torch.bfloat16).to(dev)

        out_full = strahler_butterfly_linear(a, w_nk, n_local_slabs=16, out_dtype=torch.bfloat16)
        out_row0 = strahler_butterfly_linear(a[:1].contiguous(), w_nk, n_local_slabs=16, out_dtype=torch.bfloat16)
        assert _bit_equal(out_full[0], out_row0[0])

        ref_fp64 = (a.double() @ w_nk.t().double()).float()
        rmse = torch.sqrt(((out_full.float() - ref_fp64) ** 2).mean()).item()
        assert rmse < 0.01, f"K={K} unexpected RMSE={rmse}"


def test_e2e_swapab_f2_repair_eliminates_row_sum_flips() -> None:
    """
    Verify that SwapAB (`M=64, N=16`) native unrepaired reduction exhibits substantial
    FP32 bit flips (~26% on exp scores l_p, ~65% on signed raw scores S^T), while
    Algorithm 1's single `laneMask=4` XOR repair eliminates them completely (`0` flips).
    """
    for apply_exp, sm_scale, min_pct in ((True, 0.125, 20.0), (False, 1.0, 40.0)):
        res = run_swapab_f2_repair_probe(num_trials=250, apply_exp=apply_exp, sm_scale=sm_scale, seed=20261216)
        assert res["total_row_sums"] == 250 * 16
        assert res["unrepaired_flips"] > 0
        assert res["unrepaired_flip_pct"] > min_pct
        assert res["repaired_flips"] == 0
        assert res["repaired_flip_pct"] == 0.0
