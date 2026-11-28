"""Drop-in TML `set_batch_invariant_mode` & operator parity tests (CPU & CUDA)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import fleet_invariant_ops as fio
from fleet_invariant_ops import (
    BatchInvariantFlashDecodeWorkspace,
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    flashdecode_gqa_bi_forward,
    get_batch_invariant_attention_block_size,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
    set_fleet_invariant_mode,
)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.bfloat16:
        return torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16))
    return torch.equal(a.contiguous().view(torch.uint32), b.contiguous().view(torch.uint32))


def test_mode_lifecycle_and_nesting() -> None:
    assert not is_batch_invariant_mode_enabled()
    assert get_batch_invariant_attention_block_size() == 64

    with set_batch_invariant_mode(True):
        assert is_batch_invariant_mode_enabled()
        with set_fleet_invariant_mode(False):
            assert not is_batch_invariant_mode_enabled()
        assert is_batch_invariant_mode_enabled()
    assert not is_batch_invariant_mode_enabled()

    enable_batch_invariant_mode()
    assert is_batch_invariant_mode_enabled()
    disable_batch_invariant_mode()
    assert not is_batch_invariant_mode_enabled()


def test_drop_in_mm_addmm_and_nd_linear() -> None:
    torch.manual_seed(42)
    a = torch.randn((9, 136), dtype=torch.bfloat16)
    b = torch.randn((136, 48), dtype=torch.bfloat16)
    w = torch.randn((48, 136), dtype=torch.bfloat16)
    bias = torch.randn((48,), dtype=torch.bfloat16)
    x3d = torch.randn((5, 3, 136), dtype=torch.bfloat16)

    with set_batch_invariant_mode(True):
        # Exact TML contract: (a[:1] @ b) == (a @ b)[:1] across arbitrary batch sizes!
        y_mm_full = torch.mm(a, b)
        for idx in (0, 4, 8):
            y_mm_solo = torch.mm(a[idx:idx + 1], b)
            assert _bit_equal(y_mm_solo[0], y_mm_full[idx])

        y_addmm_full = torch.addmm(bias, a, b)
        for idx in (0, 4, 8):
            y_addmm_solo = torch.addmm(bias, a[idx:idx + 1], b)
            assert _bit_equal(y_addmm_solo[0], y_addmm_full[idx])

        # 2D & 3D F.linear (with and without bias)
        y_lin2d_full = F.linear(a, w, bias)
        assert _bit_equal(F.linear(a[:1], w, bias)[0], y_lin2d_full[0])
        assert _bit_equal(F.linear(a[7:8], w, bias)[0], y_lin2d_full[7])

        y_lin3d_full = F.linear(x3d, w, bias)
        assert y_lin3d_full.shape == (5, 3, 48)
        assert _bit_equal(F.linear(x3d[:1], w, bias)[0], y_lin3d_full[0])
        assert _bit_equal(F.linear(x3d[4:5], w, bias)[0], y_lin3d_full[4])

        # Numeric accuracy sanity check against FP32 reference
        ref = (a.float() @ w.float().t() + bias.float()).to(torch.bfloat16)
        assert (y_lin2d_full.float() - ref.float()).abs().max().item() < 0.25


def test_drop_in_reductions_log_softmax_mean_rmsnorm() -> None:
    torch.manual_seed(7)
    x = torch.randn((7, 256), dtype=torch.bfloat16)
    w_rms = torch.randn((256,), dtype=torch.bfloat16)

    with set_batch_invariant_mode(True):
        lsm_full = F.log_softmax(x, dim=-1)
        mean_full = torch.mean(x, dim=-1)
        mean_kd = torch.mean(x, dim=-1, keepdim=True)
        for idx in (0, 3, 6):
            assert _bit_equal(F.log_softmax(x[idx:idx + 1], dim=-1)[0], lsm_full[idx])
            assert _bit_equal(torch.mean(x[idx:idx + 1], dim=-1)[0], mean_full[idx])
            assert _bit_equal(torch.mean(x[idx:idx + 1], dim=-1, keepdim=True)[0], mean_kd[idx])

        if hasattr(F, "rms_norm"):
            rms_full = F.rms_norm(x, (256,), w_rms, 1e-6)
            for idx in (0, 3, 6):
                assert _bit_equal(F.rms_norm(x[idx:idx + 1], (256,), w_rms, 1e-6)[0], rms_full[idx])

        # Direct shorthand API parity too
        rms_direct = fio.batch_invariant_rmsnorm(x, w_rms, 1e-6)
        assert _bit_equal(fio.batch_invariant_rmsnorm(x[3:4], w_rms, 1e-6)[0], rms_direct[3])


def test_batch_invariant_flashdecode_s1_vs_s6() -> None:
    torch.manual_seed(11)
    H_kv, G, D_h = 2, 4, 64
    T_cap = 256  # 4 pages of 64
    q_s6 = torch.randn((1, H_kv * G, 6, D_h), dtype=torch.bfloat16)
    k = torch.randn((1, H_kv, T_cap, D_h), dtype=torch.bfloat16)
    v = torch.randn((1, H_kv, T_cap, D_h), dtype=torch.bfloat16)
    q_pos_s6 = torch.tensor([192, 193, 194, 195, 196, 197], dtype=torch.int64)

    ws6 = BatchInvariantFlashDecodeWorkspace(H_kv, G, 6, D_h, n_splits=2, n_pages_pref=3, device="cpu", alloc_page_lse=True)
    ws1 = BatchInvariantFlashDecodeWorkspace(H_kv, G, 1, D_h, n_splits=2, n_pages_pref=3, device="cpu", alloc_page_lse=True)

    out6, plse6 = flashdecode_gqa_bi_forward(q_s6, k, v, q_pos_s6, ws6, export_pagelse=True)
    assert plse6 is not None and plse6.shape == (6, 3)

    for s in range(6):
        out1, plse1 = flashdecode_gqa_bi_forward(
            q_s6[:, :, s:s + 1, :].contiguous(), k, v, q_pos_s6[s:s + 1], ws1, export_pagelse=True
        )
        assert _bit_equal(out1[:, :, 0, :], out6[:, :, s, :])
        assert plse1 is not None and _bit_equal(plse1[0], plse6[s])
