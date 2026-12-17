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
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import get_test_device


def _sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    raw = arr.view(torch.uint16).numpy() if arr.element_size() == 2 else arr.view(torch.uint32).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


@pytest.mark.parametrize("K", [1152, 4096, 4128, 12288])
def test_e2e_strahler_matches_tp_layers_and_all_tp_shards(K: int) -> None:
    """
    End-to-end verification that `strahler_butterfly_linear` matches `tp_layers.py`
    bit-for-bit (`0` ULP, identical `SHA-256`) across `TP in {1, 2, 4, 8, 16}` shard
    emulation, across `K in {1152, 4096, 4128, 12288}`, for both `BF16` and `FP32`
    outputs, with and without bias, and matches `strahler_butterfly_mm`.
    """
    dev = get_test_device()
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
    dev = get_test_device()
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


@pytest.mark.parametrize("n_local_slabs", [1, 4, 16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_e2e_strahler_autograd_forward_parity_and_cublas_backward(
    n_local_slabs: int, out_dtype: torch.dtype
) -> None:
    """
    Verify `strahler_butterfly_linear`, `strahler_butterfly_mm`, `RowParallelLinear`, and
    `ColumnParallelLinear` preserve 0-ULP primal parity under `requires_grad=True` while
    differentiating via a single custom `autograd.Function` saving only `(a, b)` (`2` tensors,
    independent of `n_local_slabs`, never unrolling `O(n_local_slabs)` Python-loop graphs).
    """
    from fleet_invariant_ops.collectives import ColumnParallelLinear, RowParallelLinear
    from tests._helpers import cosine_sim as _cosine

    dev = get_test_device()
    M, K, N = 12, 256, 48
    gen = torch.Generator(device="cpu").manual_seed(20261217 + n_local_slabs)
    a_base = (torch.randn((M, K), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    w_base = (torch.randn((N, K), generator=gen) * (K**-0.5)).to(torch.bfloat16).to(dev)
    b_base = (torch.randn((N,), generator=gen) * 0.1).to(torch.bfloat16).to(dev)
    g_out = torch.randn((M, N), generator=gen).to(out_dtype).to(dev)

    # Exact FP64 oracle
    a64 = a_base.double().detach().requires_grad_(True)
    w64 = w_base.double().detach().requires_grad_(True)
    b64 = b_base.double().detach().requires_grad_(True)
    y64 = a64 @ w64.t() + b64
    (y64 * g_out.double()).sum().backward()

    # 1. strahler_butterfly_linear autograd (exact 2 saved tensors regardless of n_local_slabs!)
    with torch.no_grad():
        ref_lin = strahler_butterfly_linear(a_base, w_base, n_local_slabs=n_local_slabs, out_dtype=out_dtype, bias=b_base)

    a_g = a_base.clone().requires_grad_(True)
    w_g = w_base.clone().requires_grad_(True)
    b_g = b_base.clone().requires_grad_(True)
    saved_lin_count = 0

    def _count_saved_lin(t: torch.Tensor) -> torch.Tensor:
        nonlocal saved_lin_count
        saved_lin_count += 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(_count_saved_lin, lambda t: t):
        y_lin = strahler_butterfly_linear(a_g, w_g, n_local_slabs=n_local_slabs, out_dtype=out_dtype, bias=b_g)
    assert saved_lin_count == 2, f"Expected 2 saved tensors (no O(S) loop unroll), got {saved_lin_count}"
    assert _bit_equal(y_lin.detach(), ref_lin)
    (y_lin.float() * g_out.float()).sum().backward()

    assert a_g.grad is not None and w_g.grad is not None and b_g.grad is not None
    assert _cosine(a_g.grad, a64.grad) > 0.9999
    assert _cosine(w_g.grad, w64.grad) > 0.9999
    assert _cosine(b_g.grad, b64.grad) > 0.9999

    # 2. strahler_butterfly_mm autograd
    a_m = a_base.clone().requires_grad_(True)
    bkn_m = w_base.t().contiguous().clone().requires_grad_(True)
    bias_m = b_base.clone().requires_grad_(True)
    y_mm = strahler_butterfly_mm(a_m, bkn_m, n_local_slabs=n_local_slabs, out_dtype=out_dtype, bias=bias_m)
    assert _bit_equal(y_mm.detach(), ref_lin)
    (y_mm.float() * g_out.float()).sum().backward()
    assert a_m.grad is not None and bkn_m.grad is not None and bias_m.grad is not None
    assert _cosine(a_m.grad, a64.grad) > 0.9999
    assert _cosine(bkn_m.grad, w64.grad.t()) > 0.9999
    assert _cosine(bias_m.grad, b64.grad) > 0.9999

    # 3. RowParallelLinear (TP=1 and TP=4 skip_allreduce=True) & ColumnParallelLinear autograd
    if out_dtype == torch.bfloat16:
        row_tp1 = RowParallelLinear(
            K, N, tp_size=1, rank=0, n_slabs_global=n_local_slabs, bias=True, dtype=torch.bfloat16
        ).to(dev)
        with torch.no_grad():
            row_tp1.load_from_full_weight(w_base, b_base)
            ref_row = row_tp1(a_base)
        x_r = a_base.clone().requires_grad_(True)
        saved_row_count = 0

        def _count_saved_row(t: torch.Tensor) -> torch.Tensor:
            nonlocal saved_row_count
            saved_row_count += 1
            return t

        with torch.autograd.graph.saved_tensors_hooks(_count_saved_row, lambda t: t):
            y_r = row_tp1(x_r)
        assert saved_row_count == 2
        assert _bit_equal(y_r.detach(), ref_row)
        (y_r.float() * g_out.float()).sum().backward()
        assert x_r.grad is not None and row_tp1.weight.grad is not None and row_tp1.bias is not None and row_tp1.bias.grad is not None
        assert _cosine(x_r.grad, a64.grad) > 0.9999
        assert _cosine(row_tp1.weight.grad, w64.grad) > 0.9999
        assert _cosine(row_tp1.bias.grad, b64.grad) > 0.9999

        if n_local_slabs >= 4:
            row_tp4 = RowParallelLinear(
                K, N, tp_size=4, rank=1, n_slabs_global=n_local_slabs, bias=True, dtype=torch.bfloat16
            ).to(dev)
            with torch.no_grad():
                row_tp4.load_from_full_weight(w_base, b_base)
            k_sh = K // 4
            x_sh = a_base[:, k_sh : 2 * k_sh].contiguous().clone().requires_grad_(True)
            with torch.no_grad():
                ref_sh = row_tp4(x_sh.detach(), skip_allreduce=True)
            y_sh = row_tp4(x_sh, skip_allreduce=True)
            assert _bit_equal(y_sh.detach(), ref_sh)
            (y_sh.float() * g_out.float()).sum().backward()
            assert _cosine(x_sh.grad, a64.grad[:, k_sh : 2 * k_sh]) > 0.9999
            assert _cosine(row_tp4.weight.grad, w64.grad[:, k_sh : 2 * k_sh]) > 0.9999

        col = ColumnParallelLinear(K, N, tp_size=2, rank=0, bias=True, dtype=torch.bfloat16).to(dev)
        with torch.no_grad():
            col.load_from_full_weight(w_base, b_base)
        x_c = a_base.clone().requires_grad_(True)
        y_c = col(x_c)
        g_half = g_out[:, : N // 2]
        (y_c.float() * g_half.float()).sum().backward()
        assert x_c.grad is not None and col.weight.grad is not None
        assert _cosine(col.weight.grad, w64.grad[: N // 2]) > 0.9999
