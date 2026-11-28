"""Adversarial practicality tests: autograd, mixed dtypes, zero-copy W.T, CUDAGraph, multi-stream, and GQA edge cases."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn.functional as F

import fleet_invariant_ops as fio
from fleet_invariant_ops import (
    BatchInvariantFlashDecodeWorkspace,
    flashdecode_gqa_bi_forward,
    set_batch_invariant_mode,
)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16))
    return torch.equal(a.contiguous().view(torch.uint32), b.contiguous().view(torch.uint32))


def _device() -> torch.device:
    return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")


def test_lazy_import_does_not_eagerly_load_verify() -> None:
    """Importing `fleet_invariant_ops` must not eagerly import `verify.f2_flag_algebra`."""
    import os
    import subprocess
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, fleet_invariant_ops; "
        "assert 'fleet_invariant_ops.verify.f2_flag_algebra' not in sys.modules, "
        "'verify.f2_flag_algebra was eagerly imported!'"
    )
    pr = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert pr.returncode == 0, pr.stderr


def test_autograd_linear_rmsnorm_bmm_bit_invariant_grad_x() -> None:
    """`loss.backward()` inside `set_batch_invariant_mode(True)` must work and yield bit-exact `grad_x[:1]`."""
    dev = _device()
    torch.manual_seed(123)
    B_full, K, N = 17, 128, 96
    x_data = torch.randn((B_full, K), dtype=torch.bfloat16, device=dev)
    w_lin = torch.randn((N, K), dtype=torch.bfloat16, device=dev)
    b_lin = torch.randn((N,), dtype=torch.bfloat16, device=dev)
    w_rms = torch.randn((N,), dtype=torch.bfloat16, device=dev)
    g_out = torch.randn((B_full, N), dtype=torch.bfloat16, device=dev)

    # Also test 3D F.linear and torch.bmm
    b1_data = torch.randn((B_full, 4, 64), dtype=torch.bfloat16, device=dev)
    b2_data = torch.randn((B_full, 64, 32), dtype=torch.bfloat16, device=dev)
    g_bmm = torch.randn((B_full, 4, 32), dtype=torch.bfloat16, device=dev)

    with set_batch_invariant_mode(True):
        # 1. F.linear + F.rms_norm backward at B=17 vs B=1
        x_full = x_data.clone().requires_grad_(True)
        w1 = w_lin.clone().requires_grad_(True)
        b1 = b_lin.clone().requires_grad_(True)
        wr = w_rms.clone().requires_grad_(True)
        y_full = F.linear(x_full, w1, b1)
        if hasattr(F, "rms_norm"):
            y_full = F.rms_norm(y_full, (N,), wr, 1e-6)
        else:
            y_full = fio.batch_invariant_rmsnorm(y_full, (N,), wr, 1e-6)
        (y_full * g_out).sum().backward()

        x_solo = x_data[:1].clone().requires_grad_(True)
        w1_s = w_lin.clone().requires_grad_(True)
        b1_s = b_lin.clone().requires_grad_(True)
        wr_s = w_rms.clone().requires_grad_(True)
        y_solo = F.linear(x_solo, w1_s, b1_s)
        if hasattr(F, "rms_norm"):
            y_solo = F.rms_norm(y_solo, (N,), wr_s, 1e-6)
        else:
            y_solo = fio.batch_invariant_rmsnorm(y_solo, (N,), wr_s, 1e-6)
        (y_solo * g_out[:1]).sum().backward()

        assert x_full.grad is not None and x_solo.grad is not None
        assert w1.grad is not None and b1.grad is not None and wr.grad is not None
        assert _bit_equal(y_full[:1], y_solo)
        assert _bit_equal(x_full.grad[:1], x_solo.grad)

        # 2. 3D F.linear backward
        x3_data = torch.randn((B_full, 3, K), dtype=torch.bfloat16, device=dev)
        g3 = torch.randn((B_full, 3, N), dtype=torch.bfloat16, device=dev)
        x3_full = x3_data.clone().requires_grad_(True)
        x3_solo = x3_data[:1].clone().requires_grad_(True)
        (F.linear(x3_full, w_lin, b_lin) * g3).sum().backward()
        (F.linear(x3_solo, w_lin, b_lin) * g3[:1]).sum().backward()
        assert x3_full.grad is not None and x3_solo.grad is not None
        assert _bit_equal(x3_full.grad[:1], x3_solo.grad)

        # 3. torch.bmm forward & backward
        b1_f = b1_data.clone().requires_grad_(True)
        b2_f = b2_data.clone().requires_grad_(True)
        yb_f = torch.bmm(b1_f, b2_f)
        (yb_f * g_bmm).sum().backward()

        b1_s = b1_data[:1].clone().requires_grad_(True)
        b2_s = b2_data[:1].clone().requires_grad_(True)
        yb_s = torch.bmm(b1_s, b2_s)
        (yb_s * g_bmm[:1]).sum().backward()

        assert b1_f.grad is not None and b2_f.grad is not None
        assert b1_s.grad is not None and b2_s.grad is not None
        assert _bit_equal(yb_f[:1], yb_s)
        assert _bit_equal(b1_f.grad[:1], b1_s.grad)
        assert _bit_equal(b2_f.grad[:1], b2_s.grad)

    # Numeric sanity of RMSNorm backward against native PyTorch FP32
    x_ref = x_data[:, :N].float().clone().requires_grad_(True)
    w_ref = w_rms.float().clone().requires_grad_(True)
    g_ref = torch.randn_like(x_ref)
    inv_rms = torch.rsqrt((x_ref * x_ref).mean(dim=-1, keepdim=True) + 1e-6)
    (x_ref * inv_rms * w_ref * g_ref).sum().backward()

    x_bi = x_data[:, :N].float().clone().requires_grad_(True)
    w_bi = w_rms.float().clone().requires_grad_(True)
    (fio.batch_invariant_rmsnorm(x_bi, (N,), w_bi, 1e-6) * g_ref).sum().backward()
    assert torch.allclose(x_bi.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_bi.grad, w_ref.grad, atol=1e-4, rtol=1e-4)


def test_mixed_dtypes_bf16_fp16_fp32_parity_and_device() -> None:
    """BF16, FP16, and FP32 GEMM + reductions must stay on device with 0 bit flips across B=1..64."""
    dev = _device()
    torch.manual_seed(99)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        x = torch.randn((64, 128), dtype=dt, device=dev)
        w = torch.randn((96, 128), dtype=dt, device=dev)
        b = torch.randn((96,), dtype=dt, device=dev)
        w_rms = torch.randn((96,), dtype=dt, device=dev)
        with set_batch_invariant_mode(True):
            y64 = F.linear(x, w, b)
            y1 = F.linear(x[:1], w, b)
            y17 = F.linear(x[:17], w, b)
            assert y64.device == dev and y64.dtype == dt
            assert _bit_equal(y64[:1], y1)
            assert _bit_equal(y17[:1], y1)

            lsm64 = F.log_softmax(y64, dim=-1)
            lsm1 = F.log_softmax(y1, dim=-1)
            assert lsm64.device == dev and lsm64.dtype == dt
            assert _bit_equal(lsm64[:1], lsm1)

            m64 = torch.mean(y64, dim=-1)
            m1 = torch.mean(y1, dim=-1)
            assert m64.device == dev and m64.dtype == dt
            assert _bit_equal(m64[:1], m1)

            r64 = fio.batch_invariant_rmsnorm(y64, (96,), w_rms, 1e-6)
            r1 = fio.batch_invariant_rmsnorm(y1, (96,), w_rms, 1e-6)
            assert r64.device == dev and r64.dtype == dt
            assert _bit_equal(r64[:1], r1)


def test_zero_copy_transposed_mm_matches_linear_bit_exact() -> None:
    """`torch.mm(x, w.t())` must recognize the transposed view zero-copy and match `F.linear(x, w)` bit-for-bit."""
    dev = _device()
    torch.manual_seed(77)
    x = torch.randn((64, 192), dtype=torch.bfloat16, device=dev)
    w = torch.randn((128, 192), dtype=torch.bfloat16, device=dev)

    with set_batch_invariant_mode(True):
        y_mm = torch.mm(x, w.t())
        y_lin = F.linear(x, w)
        y_mm_solo = torch.mm(x[:1], w.t())
        assert _bit_equal(y_mm, y_lin)
        assert _bit_equal(y_mm[:1], y_mm_solo)

        bias_1d = torch.randn((128,), dtype=torch.bfloat16, device=dev)
        y_addmm = torch.addmm(bias_1d, x, w.t())
        y_lin_b = F.linear(x, w, bias_1d)
        assert _bit_equal(y_addmm, y_lin_b)
        assert _bit_equal(y_addmm[:1], torch.addmm(bias_1d, x[:1], w.t()))

        bias_2d = torch.randn((64, 128), dtype=torch.bfloat16, device=dev)
        y_addmm_2d = torch.addmm(bias_2d, x, w.t())
        y_addmm_2d_solo = torch.addmm(bias_2d[:1], x[:1], w.t())
        assert _bit_equal(y_addmm_2d[:1], y_addmm_2d_solo)


def test_attention_non_pow2_dh_nsplits_and_mqa_g32() -> None:
    """`attention.py` must handle D_h=96, N_SPLITS=3, and MQA G=32 with 0 bit flips between S=1 and S=6."""
    dev = _device()
    torch.manual_seed(55)
    H_kv, G, D_h, n_splits = 1, 32, 96, 3
    T_cap = 384  # 6 pages of 64
    q_s6 = torch.randn((1, H_kv * G, 6, D_h), dtype=torch.bfloat16, device=dev)
    k = torch.randn((1, H_kv, T_cap, D_h), dtype=torch.bfloat16, device=dev)
    v = torch.randn((1, H_kv, T_cap, D_h), dtype=torch.bfloat16, device=dev)
    q_pos_s6 = torch.tensor([320, 321, 322, 323, 324, 325], dtype=torch.int64, device=dev)

    ws6 = BatchInvariantFlashDecodeWorkspace(
        H_kv, G, 6, D_h, n_splits=n_splits, n_pages_pref=4, device=dev, alloc_page_lse=True
    )
    ws1 = BatchInvariantFlashDecodeWorkspace(
        H_kv, G, 1, D_h, n_splits=n_splits, n_pages_pref=4, device=dev, alloc_page_lse=True
    )
    assert ws6.block_m == 16 and ws6.num_g_chunks == 2 and ws6.block_d == 128 and ws6.block_sp == 4

    out6, plse6 = flashdecode_gqa_bi_forward(q_s6, k, v, q_pos_s6, ws6, export_pagelse=True)
    assert out6.shape == (1, H_kv * G, 6, D_h)
    assert plse6 is not None and plse6.shape == (6, 4)

    for s in range(6):
        # Verify BOTH a dedicated S=1 workspace AND dynamic 1 <= S <= ws.S single-workspace reuse!
        out1, plse1 = flashdecode_gqa_bi_forward(
            q_s6[:, :, s:s + 1, :].contiguous(), k, v, q_pos_s6[s:s + 1], ws1, export_pagelse=True
        )
        out1_reuse, plse1_reuse = flashdecode_gqa_bi_forward(
            q_s6[:, :, s:s + 1, :].contiguous(), k, v, q_pos_s6[s:s + 1], ws6, export_pagelse=True
        )
        assert _bit_equal(out1[:, :, 0, :], out6[:, :, s, :])
        assert _bit_equal(out1_reuse[:, :, 0, :], out6[:, :, s, :])
        assert plse1 is not None and _bit_equal(plse1[0], plse6[s])
        assert plse1_reuse is not None and _bit_equal(plse1_reuse[0], plse6[s])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph & multi-stream tests")
def test_cuda_graph_cold_capture_unseen_shapes() -> None:
    """Cold `torch.cuda.CUDAGraph` capture on unseen shapes must never raise `cudaErrorStreamCaptureUnsupported`."""
    dev = torch.device("cuda")
    torch.manual_seed(314)
    # Unseen shapes covering both N_SLABS==1 (TMA/LDG) and N_SLABS>=2 (SplitKSerial / 2stg_tma)
    x1 = torch.randn((96, 1024), dtype=torch.bfloat16, device=dev)
    w1 = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev)
    x2 = torch.randn((17, 2048), dtype=torch.bfloat16, device=dev)
    w2 = torch.randn((256, 2048), dtype=torch.bfloat16, device=dev)

    with set_batch_invariant_mode(True):
        # Capture on a non-default stream without any prior warmup on these exact shapes
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y1 = F.linear(x1, w1)
                y2 = F.linear(x2, w2)
            g.replay()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        ref1 = F.linear(x1[:1], w1)
        ref2 = F.linear(x2[:1], w2)
        assert _bit_equal(y1[:1], ref1)
        assert _bit_equal(y2[:1], ref2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-stream concurrency test")
def test_concurrent_two_stream_splitk_and_2stg_tma() -> None:
    """Concurrent 2-stream `SplitKSerial` and `2stg_tma` launches must exhibit 0 cross-stream corruption."""
    dev = torch.device("cuda")
    torch.manual_seed(271)
    # Stream A & B shapes: small-M SplitKSerial (M=16, K=4096, N=512 -> N_SLABS=8)
    # and medium-M 2stg_tma (M=256, K=4096, N=512 -> N_SLABS=8)
    xa1 = torch.randn((16, 4096), dtype=torch.bfloat16, device=dev)
    xb1 = torch.randn((16, 4096), dtype=torch.bfloat16, device=dev)
    wa = torch.randn((512, 4096), dtype=torch.bfloat16, device=dev)
    wb = torch.randn((512, 4096), dtype=torch.bfloat16, device=dev)

    xa2 = torch.randn((256, 4096), dtype=torch.bfloat16, device=dev)
    xb2 = torch.randn((256, 4096), dtype=torch.bfloat16, device=dev)

    with set_batch_invariant_mode(True):
        ref_a1 = F.linear(xa1, wa).clone()
        ref_b1 = F.linear(xb1, wb).clone()
        ref_a2 = F.linear(xa2, wa).clone()
        ref_b2 = F.linear(xb2, wb).clone()
        torch.cuda.synchronize(dev)

        s1 = torch.cuda.Stream(device=dev)
        s2 = torch.cuda.Stream(device=dev)
        for _ in range(12):
            with torch.cuda.stream(s1):
                oa1 = F.linear(xa1, wa)
                oa2 = F.linear(xa2, wa)
            with torch.cuda.stream(s2):
                ob1 = F.linear(xb1, wb)
                ob2 = F.linear(xb2, wb)
            torch.cuda.synchronize(dev)
            assert _bit_equal(oa1, ref_a1)
            assert _bit_equal(ob1, ref_b1)
            assert _bit_equal(oa2, ref_a2)
            assert _bit_equal(ob2, ref_b2)
