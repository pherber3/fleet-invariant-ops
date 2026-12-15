"""End-to-end behavioral tests for `fleet_invariant_ops` operators, autograd, FlashDecode, and GPU streams."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import fleet_invariant_ops as fio
from fleet_invariant_ops import (
    BatchInvariantFlashDecodeWorkspace,
    batch_invariant_addmm,
    batch_invariant_bmm,
    batch_invariant_fused_add_rmsnorm,
    batch_invariant_linear,
    batch_invariant_mm,
    batch_invariant_rmsnorm,
    batch_invariant_softmax,
    batch_invariant_swiglu,
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    flashdecode_gqa_bi_forward,
    get_batch_invariant_attention_block_size,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import get_test_device as _device


class _MiniTransformerBlock(nn.Module):
    """End-to-end Transformer + LM-head module exercising RMSNorm, Linear, W.T mm/addmm, bmm, and log_softmax."""

    def __init__(self, dim: int, ffn_dim: int, n_heads: int, vocab_size: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1_w = nn.Parameter(torch.ones(dim, dtype=dtype, device=device) + 0.05 * torch.randn(dim, dtype=dtype, device=device))
        self.qkv = nn.Linear(dim, 3 * dim, bias=True, dtype=dtype, device=device)
        self.o_weight = nn.Parameter(torch.randn(dim, dim, dtype=dtype, device=device) * 0.05)
        self.o_bias = nn.Parameter(torch.randn(dim, dtype=dtype, device=device) * 0.02)
        self.norm2_w = nn.Parameter(torch.ones(dim, dtype=dtype, device=device) + 0.05 * torch.randn(dim, dtype=dtype, device=device))
        # Non-aligned / wide->narrow FFN dimensions to exercise multi-slab and tail-masked K reductions
        self.gate_up = nn.Linear(dim, 2 * ffn_dim, bias=False, dtype=dtype, device=device)
        self.down = nn.Linear(ffn_dim, dim, bias=False, dtype=dtype, device=device)
        self.lm_head = nn.Linear(dim, vocab_size, bias=True, dtype=dtype, device=device)

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), w, 1e-6)
        return fio.batch_invariant_rmsnorm(x, (self.dim,), w, 1e-6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self._rmsnorm(x, self.norm1_w)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q_bh = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2).reshape(B * self.n_heads, T, self.head_dim)
        k_bh = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2).reshape(B * self.n_heads, T, self.head_dim)
        v_bh = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2).reshape(B * self.n_heads, T, self.head_dim)

        scores = torch.bmm(q_bh, k_bh.transpose(1, 2)) * (1.0 / math.sqrt(self.head_dim))
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~causal[None, :, :], -1.0e4)
        probs = F.log_softmax(scores, dim=-1).exp().to(x.dtype)
        attn_out = torch.bmm(probs, v_bh).view(B, self.n_heads, T, self.head_dim).transpose(1, 2).reshape(B * T, D)

        # Zero-copy transposed `addmm(bias, attn_out, o_weight.t())` must match `F.linear` bit-for-bit
        proj = torch.addmm(self.o_bias, attn_out, self.o_weight.t()).view(B, T, D)
        x = x + proj

        h2 = self._rmsnorm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        ffn_act = (F.silu(gate.float()) * up.float()).to(x.dtype)
        x = x + self.down(ffn_act)

        logits = self.lm_head(x)
        log_probs = F.log_softmax(logits.reshape(B * T, -1), dim=-1).view(B, T, -1)
        seq_means = torch.mean(log_probs, dim=-1)
        return log_probs, seq_means


def test_mode_lifecycle_nested_scoping_and_exception_recovery() -> None:
    assert not is_batch_invariant_mode_enabled()
    assert get_batch_invariant_attention_block_size() == 64

    with set_batch_invariant_mode(True):
        assert is_batch_invariant_mode_enabled()
        with set_batch_invariant_mode(False):
            assert not is_batch_invariant_mode_enabled()
        assert is_batch_invariant_mode_enabled()
    assert not is_batch_invariant_mode_enabled()

    with pytest.raises(RuntimeError), set_batch_invariant_mode(True):
        assert is_batch_invariant_mode_enabled()
        raise RuntimeError("boom")
    assert not is_batch_invariant_mode_enabled()

    enable_batch_invariant_mode()
    assert is_batch_invariant_mode_enabled()
    disable_batch_invariant_mode()
    assert not is_batch_invariant_mode_enabled()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_e2e_transformer_forward_and_backward_batch_invariance(dtype: torch.dtype) -> None:
    """End-to-end Transformer block forward + backward and boundary GEMM/mean cases must be 0-bit invariant."""
    dev = _device()
    torch.manual_seed(2026)
    B_max, T, D, FFN, H, V = 64, 4, 136, 200, 4, 96
    block = _MiniTransformerBlock(D, FFN, H, V, dtype=dtype, device=dev)
    x_all = torch.randn((B_max, T, D), dtype=dtype, device=dev) * 0.2
    grad_lp = torch.randn((B_max, T, V), dtype=dtype, device=dev) * 0.1

    with set_batch_invariant_mode(True):
        # Full batch B=64 forward + backward
        block.zero_grad(set_to_none=True)
        x_b64 = x_all.clone().requires_grad_(True)
        lp_64, mean_64 = block(x_b64)
        assert lp_64.device == dev and lp_64.dtype == dtype
        assert mean_64.device == dev and mean_64.dtype == dtype
        (lp_64 * grad_lp).sum().backward()
        assert x_b64.grad is not None
        grad_b64_req0 = x_b64.grad[:1].detach().clone()

        # Verify B=1 solo, B=3 odd, and B=17 prime produce bit-identical forward & backward for request 0
        for b_sub in (1, 3, 17):
            block.zero_grad(set_to_none=True)
            x_sub = x_all[:b_sub].clone().requires_grad_(True)
            lp_sub, mean_sub = block(x_sub)
            (lp_sub * grad_lp[:b_sub]).sum().backward()
            assert x_sub.grad is not None
            assert _bit_equal(lp_sub[:1], lp_64[:1])
            assert _bit_equal(mean_sub[:1], mean_64[:1])
            assert _bit_equal(x_sub.grad[:1], grad_b64_req0)

        # Verify zero-copy `torch.mm(x, w.t())` and `torch.addmm` equal `F.linear(x, w, b)` bit-for-bit
        # including non-aligned K=4128 and narrow N=96
        a_na = torch.randn((19, 4128), dtype=dtype, device=dev) * 0.05
        w_na = torch.randn((96, 4128), dtype=dtype, device=dev) * 0.05
        b_na = torch.randn((96,), dtype=dtype, device=dev) * 0.02
        y_lin = F.linear(a_na, w_na, b_na)
        y_addmm = torch.addmm(b_na, a_na, w_na.t())
        y_mm = torch.mm(a_na, w_na.t())
        assert _bit_equal(y_lin, y_addmm)
        assert _bit_equal(y_mm[:1], torch.mm(a_na[:1], w_na.t()))
        assert _bit_equal(y_lin[18:19], F.linear(a_na[18:19], w_na, b_na))

        # Numerical sanity against exact FP32 reference
        ref_f32 = a_na.float() @ w_na.float().t() + b_na.float()
        tol = 5e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
        assert torch.allclose(y_lin.float(), ref_f32, atol=tol, rtol=tol)

        # Scalar `x.mean()` (ATen `dim=[]`) returns a true 0D scalar under mode
        m_scalar = torch.arange(32, dtype=dtype, device=dev).mean()
        assert m_scalar.ndim == 0
        assert abs(float(m_scalar.item()) - 15.5) < (1e-6 if dtype == torch.float32 else 1e-2)

    # Boundary K=0 GEMM (+0.0 & bias broadcast) and mixed FP32 bias on reduced-precision GEMMs
    a_k0 = torch.empty((5, 0), dtype=dtype, device=dev)
    b_k0 = torch.empty((0, 12), dtype=dtype, device=dev)
    w_k0 = torch.empty((12, 0), dtype=dtype, device=dev)
    bias_same = torch.randn((12,), dtype=dtype, device=dev)
    bias_f32 = torch.randn((12,), dtype=torch.float32, device=dev)

    assert _bit_equal(batch_invariant_mm(a_k0, b_k0), torch.zeros((5, 12), dtype=dtype, device=dev))
    assert _bit_equal(batch_invariant_mm(a_k0, b_k0, bias=bias_same), bias_same.unsqueeze(0).expand(5, 12).contiguous())
    assert _bit_equal(batch_invariant_addmm(bias_same, a_k0, b_k0), bias_same.unsqueeze(0).expand(5, 12).contiguous())
    assert _bit_equal(
        batch_invariant_mm(a_k0, b_k0, bias=bias_f32),
        bias_f32.to(dtype).unsqueeze(0).expand(5, 12).contiguous(),
    )
    assert _bit_equal(
        batch_invariant_bmm(torch.empty((3, 4, 0), dtype=dtype, device=dev), torch.empty((3, 0, 7), dtype=dtype, device=dev)),
        torch.zeros((3, 4, 7), dtype=dtype, device=dev),
    )
    with set_batch_invariant_mode(True):
        assert _bit_equal(torch.mm(a_k0, b_k0), torch.zeros((5, 12), dtype=dtype, device=dev))
        assert _bit_equal(F.linear(a_k0, w_k0, bias_same), bias_same.unsqueeze(0).expand(5, 12).contiguous())
        assert _bit_equal(torch.addmm(bias_same, a_k0, b_k0), bias_same.unsqueeze(0).expand(5, 12).contiguous())

    x_mix = torch.randn((19, 256), dtype=dtype, device=dev) * 0.2
    w_mix = torch.randn((128, 256), dtype=dtype, device=dev) * 0.2
    b_same_mix = torch.randn((128,), dtype=dtype, device=dev) * 0.5
    b_fp32_mix = torch.randn((128,), dtype=torch.float32, device=dev) * 1.5

    # Warm same-dtype fused-bias path first, then verify mixed FP32 bias preserves 0-bit parity
    _ = batch_invariant_linear(x_mix, w_mix, b_same_mix)
    _ = batch_invariant_linear(x_mix, w_mix, b_same_mix)
    y_mixed_19 = batch_invariant_linear(x_mix, w_mix, b_fp32_mix)
    y_mixed_1 = batch_invariant_linear(x_mix[:1], w_mix, b_fp32_mix)
    assert y_mixed_19.dtype == dtype
    assert _bit_equal(y_mixed_1, y_mixed_19[:1])
    assert _bit_equal(batch_invariant_mm(x_mix, w_mix.t(), bias=b_fp32_mix), y_mixed_19)
    ref_mixed = (x_mix.float() @ w_mix.float().t() + b_fp32_mix).to(dtype)
    mix_tol = 3e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
    assert torch.allclose(y_mixed_19.float(), ref_mixed.float(), atol=mix_tol, rtol=mix_tol)


@pytest.mark.parametrize(
    ("h_kv", "g_group", "d_h", "n_splits"),
    [
        (2, 4, 64, 1),   # Single-split `DIRECT_OUT` Stage-1 fast writeback + Page-LSE path
        (2, 4, 64, 2),   # Standard GQA
        (1, 32, 96, 3),  # High-fanout MQA (G=32 > 16) + non-pow2 D_h=96 + odd n_splits=3
    ],
)
def test_e2e_flashdecode_gqa_s1_vs_s6_and_numerical_reference(
    h_kv: int, g_group: int, d_h: int, n_splits: int
) -> None:
    """`flashdecode_gqa_bi_forward` must match S=1 == S=6, unpadded T_cap, strided `out=`, and exact SDPA."""
    dev = _device()
    torch.manual_seed(55)
    h_q = h_kv * g_group
    t_cap = 384  # 6 pages of 64
    q_s6 = torch.randn((1, h_q, 6, d_h), dtype=torch.bfloat16, device=dev) * 0.3
    k = torch.randn((1, h_kv, t_cap, d_h), dtype=torch.bfloat16, device=dev) * 0.3
    v = torch.randn((1, h_kv, t_cap, d_h), dtype=torch.bfloat16, device=dev) * 0.3
    q_pos_s6 = torch.arange(320, 326, dtype=torch.int64, device=dev)

    ws6 = BatchInvariantFlashDecodeWorkspace(
        h_kv, g_group, 6, d_h, n_splits=n_splits, n_pages_pref=4, device=dev, alloc_page_lse=True
    )
    ws1 = BatchInvariantFlashDecodeWorkspace(
        h_kv, g_group, 1, d_h, n_splits=n_splits, n_pages_pref=4, device=dev, alloc_page_lse=True
    )

    out6, plse6 = flashdecode_gqa_bi_forward(q_s6, k, v, q_pos_s6, ws6, export_pagelse=True)
    out6_direct, plse6_none = flashdecode_gqa_bi_forward(q_s6, k, v, q_pos_s6, ws6, export_pagelse=False)
    assert plse6_none is None
    assert _bit_equal(out6_direct, out6)
    assert out6.shape == (1, h_q, 6, d_h)
    assert plse6 is not None and plse6.shape == (6, 4)

    for s in range(6):
        q_1 = q_s6[:, :, s : s + 1, :].contiguous()
        pos_1 = q_pos_s6[s : s + 1]
        out1, plse1 = flashdecode_gqa_bi_forward(q_1, k, v, pos_1, ws1, export_pagelse=True)
        out1_direct, _ = flashdecode_gqa_bi_forward(q_1, k, v, pos_1, ws1, export_pagelse=False)
        out1_reuse, plse1_reuse = flashdecode_gqa_bi_forward(q_1, k, v, pos_1, ws6, export_pagelse=True)
        assert _bit_equal(out1[:, :, 0, :], out6[:, :, s, :])
        assert _bit_equal(out1_direct[:, :, 0, :], out6[:, :, s, :])
        assert _bit_equal(out1_reuse[:, :, 0, :], out6[:, :, s, :])
        assert plse1 is not None and _bit_equal(plse1[0], plse6[s])
        assert plse1_reuse is not None and _bit_equal(plse1_reuse[0], plse6[s])

        # Independent FP32 causal attention reference check
        end_kv = int(pos_1.item()) + 1
        k_exp = k[0, :, :end_kv, :].float().repeat_interleave(g_group, dim=0)
        v_exp = v[0, :, :end_kv, :].float().repeat_interleave(g_group, dim=0)
        q_f = q_1[0, :, 0, :].float()
        scores = (q_f[:, None, :] * k_exp).sum(dim=-1) / math.sqrt(d_h)
        ref_out = (torch.softmax(scores, dim=-1)[:, :, None] * v_exp).sum(dim=1)
        assert torch.allclose(out6[0, :, s, :].float(), ref_out, atol=2e-2, rtol=2e-2)

    # Unpadded T_cap = 145 (non-multiple of 64) vs zero-padded T_cap = 192 + non-contiguous `out=` view
    t_unpadded, t_padded, s_view = 145, 192, 5
    q_unp = (torch.randn((1, h_q, s_view, d_h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    k_145 = (torch.randn((1, h_kv, t_unpadded, d_h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    v_145 = (torch.randn((1, h_kv, t_unpadded, d_h), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    k_192 = torch.zeros((1, h_kv, t_padded, d_h), dtype=torch.bfloat16, device=dev)
    v_192 = torch.zeros((1, h_kv, t_padded, d_h), dtype=torch.bfloat16, device=dev)
    k_192[:, :, :t_unpadded, :] = k_145
    v_192[:, :, :t_unpadded, :] = v_145
    q_pos_unp = torch.tensor([0, 63, 64, 128, 144], dtype=torch.int64, device=dev)
    ws_unp = BatchInvariantFlashDecodeWorkspace(
        h_kv, g_group, s_view, d_h, n_splits=n_splits, n_pages_pref=3, device=dev, alloc_page_lse=True
    )
    ws_slim = BatchInvariantFlashDecodeWorkspace(
        h_kv, g_group, s_view, d_h, n_splits=n_splits, n_pages_pref=1, device=dev, alloc_page_lse=False
    )

    out_145, plse_145 = flashdecode_gqa_bi_forward(q_unp, k_145, v_145, q_pos_unp, ws_unp, export_pagelse=True)
    out_192, plse_192 = flashdecode_gqa_bi_forward(q_unp, k_192, v_192, q_pos_unp, ws_unp, export_pagelse=True)
    assert torch.equal(out_145.contiguous().view(torch.uint16), out_192.contiguous().view(torch.uint16))
    assert plse_145 is not None and plse_192 is not None and _bit_equal(plse_145, plse_192)

    attn_out = torch.empty((1, s_view, h_q, d_h), dtype=torch.bfloat16, device=dev)
    out_view = attn_out.transpose(1, 2)
    assert not out_view.is_contiguous()
    ret_view, plse_none2 = flashdecode_gqa_bi_forward(
        q_unp, k_145, v_145, q_pos_unp, ws_slim, export_pagelse=False, out=out_view
    )
    assert plse_none2 is None
    assert ret_view.data_ptr() == attn_out.data_ptr()
    assert torch.equal(attn_out.view(torch.uint16), out_192.transpose(1, 2).contiguous().view(torch.uint16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph & multi-stream E2E test")
def test_e2e_cuda_graph_cold_capture_and_multistream_isolation() -> None:
    """Cold & warmed `CUDAGraph` capture and concurrent 2-stream execution must preserve 0-bit parity."""
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    torch.manual_seed(314)
    x_wide = torch.randn((96, 1024), dtype=torch.bfloat16, device=dev)
    w_wide = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev)
    x_nar_a = torch.randn((17, 4096), dtype=torch.bfloat16, device=dev)
    x_nar_b = torch.randn((256, 4096), dtype=torch.bfloat16, device=dev)
    w_nar_a = torch.randn((512, 4096), dtype=torch.bfloat16, device=dev)
    w_nar_b = torch.randn((512, 4096), dtype=torch.bfloat16, device=dev)

    with set_batch_invariant_mode(True):
        # 1. Cold CUDAGraph capture on a non-default stream without prior warmup
        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y_wide = F.linear(x_wide, w_wide)
                y_nar = F.linear(x_nar_a, w_nar_a)
            graph.replay()
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        torch.cuda.synchronize(dev)

        assert _bit_equal(y_wide[:1], F.linear(x_wide[:1], w_wide))
        assert _bit_equal(y_nar[:1], F.linear(x_nar_a[:1], w_nar_a))

        # 2. Warmed autotuned GEMM followed by CUDAGraph capture & replay preserves 0-bit parity
        x_warm = torch.randn((1, 2304), dtype=torch.bfloat16, device=dev)
        w_warm = torch.randn((2304, 2304), dtype=torch.bfloat16, device=dev)
        y_warm_ref = F.linear(x_warm, w_warm)
        torch.cuda.synchronize(dev)

        warm_stream = torch.cuda.Stream(device=dev)
        warm_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(warm_stream):
            warm_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(warm_graph):
                y_warm_cg = F.linear(x_warm, w_warm)
            warm_graph.replay()
        torch.cuda.current_stream(dev).wait_stream(warm_stream)
        torch.cuda.synchronize(dev)
        assert _bit_equal(y_warm_cg, y_warm_ref)

        # 3. Concurrent 2-stream execution across SplitKSerial and 2-stage TMA shapes
        ref_a1 = F.linear(x_nar_a, w_nar_a).clone()
        ref_a2 = F.linear(x_nar_b, w_nar_a).clone()
        ref_b1 = F.linear(x_nar_a, w_nar_b).clone()
        ref_b2 = F.linear(x_nar_b, w_nar_b).clone()
        torch.cuda.synchronize(dev)

        s1 = torch.cuda.Stream(device=dev)
        s2 = torch.cuda.Stream(device=dev)
        for _ in range(10):
            with torch.cuda.stream(s1):
                oa1 = F.linear(x_nar_a, w_nar_a)
                oa2 = F.linear(x_nar_b, w_nar_a)
            with torch.cuda.stream(s2):
                ob1 = F.linear(x_nar_a, w_nar_b)
                ob2 = F.linear(x_nar_b, w_nar_b)
            torch.cuda.synchronize(dev)
            assert _bit_equal(oa1, ref_a1) and _bit_equal(oa2, ref_a2)
            assert _bit_equal(ob1, ref_b1) and _bit_equal(ob2, ref_b2)


def test_rmsnorm_invariance_across_hidden_widths() -> None:
    """Verify `batch_invariant_rmsnorm` & `batch_invariant_fused_add_rmsnorm` forward + backward (`B=1 == B=16`) across `D in (64, 128, 512, 33000)`, plus chunked `softmax`."""
    dev = _device()
    torch.manual_seed(202613)
    B = 16

    for D in (64, 128, 512, 33000):
        x = (torch.randn((B, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
        res = (torch.randn((B, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
        w = (1.0 + 0.1 * torch.randn((D,), dtype=torch.bfloat16, device=dev)).contiguous()
        dy = (torch.randn((B, D), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()

        # 1. Forward batch invariance (`B=1 == B=16`), warm repeat, unweighted path, CPU parity, and FP32 accuracy
        y_16 = batch_invariant_rmsnorm(x, (D,), w, 1e-6)
        y_16_rep = batch_invariant_rmsnorm(x, (D,), w, 1e-6)
        y_1 = batch_invariant_rmsnorm(x[:1], (D,), w, 1e-6)
        y_cpu = batch_invariant_rmsnorm(x.cpu(), (D,), w.cpu(), 1e-6)
        assert _bit_equal(y_16, y_16_rep)
        assert _bit_equal(y_1, y_16[:1])
        assert _bit_equal(y_16.cpu(), y_cpu)

        y_uw_16 = batch_invariant_rmsnorm(x, (D,), None, 1e-6)
        y_uw_1 = batch_invariant_rmsnorm(x[:1], (D,), None, 1e-6)
        assert _bit_equal(y_uw_1, y_uw_16[:1])

        xf = x.float()
        ref_y = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
        assert torch.allclose(y_16.float(), ref_y.float(), atol=2e-2, rtol=1e-2)

        # 2. Backward batch invariance (`B=1 == B=16`) and analytical FP32 accuracy across all hidden widths
        x_g16 = x.clone().requires_grad_(True)
        w_g16 = w.clone().requires_grad_(True)
        out_g16 = batch_invariant_rmsnorm(x_g16, (D,), w_g16, 1e-6)
        assert _bit_equal(out_g16.detach(), y_16)
        (out_g16 * dy).sum().backward()
        assert x_g16.grad is not None and w_g16.grad is not None
        assert torch.isfinite(w_g16.grad).all()

        x_g1 = x[:1].clone().requires_grad_(True)
        w_g1 = w.clone().requires_grad_(True)
        out_g1 = batch_invariant_rmsnorm(x_g1, (D,), w_g1, 1e-6)
        (out_g1 * dy[:1]).sum().backward()
        assert x_g1.grad is not None and _bit_equal(x_g1.grad, x_g16.grad[:1])

        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().float().requires_grad_(True)
        y_ref = x_ref * torch.rsqrt((x_ref * x_ref).mean(dim=-1, keepdim=True) + 1e-6) * w_ref
        (y_ref * dy.float()).sum().backward()
        assert x_ref.grad is not None and w_ref.grad is not None
        assert torch.allclose(x_g16.grad.float(), x_ref.grad, atol=3e-2, rtol=3e-2)
        assert torch.allclose(w_g16.grad.float(), w_ref.grad, atol=8e-2, rtol=5e-2)

        # 3. Fused residual-add + RMSNorm (`B=1 == B=16`, step equivalence, and 3D unweighted shape)
        fn_out, fn_res = batch_invariant_fused_add_rmsnorm(x, res, w, 1e-6)
        fn_out2, fn_res2 = batch_invariant_fused_add_rmsnorm(x, res, w, 1e-6)
        fn_out_1, fn_res_1 = batch_invariant_fused_add_rmsnorm(x[:1], res[:1], w, 1e-6)
        expected_res = (x.float() + res.float()).to(res.dtype)
        expected_out = batch_invariant_rmsnorm(expected_res, (D,), w, 1e-6)
        assert _bit_equal(fn_out, fn_out2) and _bit_equal(fn_res, fn_res2)
        assert _bit_equal(fn_res, expected_res)
        assert _bit_equal(fn_out, expected_out)
        assert _bit_equal(fn_out_1, fn_out[:1]) and _bit_equal(fn_res_1, fn_res[:1])

    out_nw_16, res_nw_16 = batch_invariant_fused_add_rmsnorm(
        x[:, :128].view(4, 4, 128), res[:, :128].view(4, 4, 128), None, 1e-6
    )
    out_nw_1, res_nw_1 = batch_invariant_fused_add_rmsnorm(
        x[:1, :128].view(1, 1, 128), res[:1, :128].view(1, 1, 128), None, 1e-6
    )
    assert _bit_equal(out_nw_16[0, 0], out_nw_1[0, 0]) and _bit_equal(res_nw_16[0, 0], res_nw_1[0, 0])

    # 4. Autograd backward batch invariance on `batch_invariant_fused_add_rmsnorm`
    D_ag = 256
    x_ag = (torch.randn((11, D_ag), dtype=torch.float32, device=dev) * 0.3).requires_grad_(True)
    r_ag = (torch.randn((11, D_ag), dtype=torch.float32, device=dev) * 0.3).requires_grad_(True)
    w_ag = (1.0 + 0.05 * torch.randn((D_ag,), dtype=torch.float32, device=dev)).requires_grad_(True)
    go_ag = torch.randn((11, D_ag), dtype=torch.float32, device=dev) * 0.2
    gr_ag = torch.randn((11, D_ag), dtype=torch.float32, device=dev) * 0.1

    out_ag, res_ag = batch_invariant_fused_add_rmsnorm(x_ag, r_ag, w_ag, 1e-6)
    ((out_ag * go_ag) + (res_ag * gr_ag)).sum().backward()
    assert x_ag.grad is not None and r_ag.grad is not None and w_ag.grad is not None

    x_ag1 = x_ag.detach()[:1].clone().requires_grad_(True)
    r_ag1 = r_ag.detach()[:1].clone().requires_grad_(True)
    w_ag1 = w_ag.detach().clone().requires_grad_(True)
    out_ag1, res_ag1 = batch_invariant_fused_add_rmsnorm(x_ag1, r_ag1, w_ag1, 1e-6)
    ((out_ag1 * go_ag[:1]) + (res_ag1 * gr_ag[:1])).sum().backward()
    assert _bit_equal(out_ag1, out_ag[:1]) and _bit_equal(res_ag1, res_ag[:1])
    assert x_ag1.grad is not None and _bit_equal(x_ag1.grad, x_ag.grad[:1])
    assert r_ag1.grad is not None and _bit_equal(r_ag1.grad, r_ag.grad[:1])

    # 5. Single-writeback `batch_invariant_softmax` (`half_to_float=True`, single-pass and chunked `V > 32768`)
    for V_sm in (257, 33000):
        logits = torch.randn((5, V_sm), dtype=torch.bfloat16, device=dev)
        p_all = batch_invariant_softmax(logits, dim=-1, half_to_float=True)
        p_one = batch_invariant_softmax(logits[:1], dim=-1, half_to_float=True)
        assert p_all.dtype == torch.float32
        assert _bit_equal(p_one, p_all[:1])
        assert torch.allclose(p_all.sum(dim=-1), torch.ones((5,), device=dev), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_batch_invariant_swiglu_invariance_out_buf_and_autograd(dtype: torch.dtype) -> None:
    """
    Verify `batch_invariant_swiglu`:
      1. `B = 1` vs `B = 17` 0-bit batch invariance (plus `c_direct` repeat launch & CPU == GPU parity).
      2. Pre-allocated `out=` buffer writes in-place with 0 bit flips.
      3. `requires_grad=True` matches `no_grad` forward to 0 bits and computes 0-bit batch-invariant
         analytical FP32 backward gradients.
    """
    dev = _device()
    torch.manual_seed(202614)
    B, I_dim = 17, 192
    x = (torch.randn((B, 2 * I_dim), dtype=dtype, device=dev) * 0.4).contiguous()
    dy = (torch.randn((B, I_dim), dtype=dtype, device=dev) * 0.25).contiguous()

    # 1. No-grad forward invariance + `c_direct` warm repeat + CPU parity (`<= 1` transcendental exp ULP)
    y_17 = batch_invariant_swiglu(x)
    y_17_repeat = batch_invariant_swiglu(x)
    y_1 = batch_invariant_swiglu(x[:1])
    y_cpu = batch_invariant_swiglu(x.cpu())
    assert y_17.shape == (B, I_dim) and y_17.dtype == dtype
    assert _bit_equal(y_17, y_17_repeat)
    assert _bit_equal(y_1, y_17[:1])
    if not x.is_cuda:
        assert _bit_equal(y_17, y_cpu)
    else:
        cpu_tol = 1e-6 if dtype == torch.float32 else (2e-3 if dtype == torch.float16 else 2e-2)
        assert torch.allclose(y_17.cpu().float(), y_cpu.float(), atol=cpu_tol, rtol=cpu_tol)

    # 2. Pre-allocated `out=` buffer (CUDAGraph-safe in-place write)
    out_buf = torch.empty((B, I_dim), dtype=dtype, device=dev)
    ret = batch_invariant_swiglu(x, out=out_buf)
    assert ret.data_ptr() == out_buf.data_ptr()
    assert _bit_equal(out_buf, y_17)

    # 3. Autograd `requires_grad=True` 0-bit forward + 0-bit batch-invariant analytical FP32 backward
    x_17 = x.clone().requires_grad_(True)
    y_grad_17 = batch_invariant_swiglu(x_17)
    assert _bit_equal(y_grad_17.detach(), y_17)
    (y_grad_17 * dy).sum().backward()
    assert x_17.grad is not None and torch.isfinite(x_17.grad).all()

    x_1 = x[:1].clone().requires_grad_(True)
    y_grad_1 = batch_invariant_swiglu(x_1)
    (y_grad_1 * dy[:1]).sum().backward()
    assert x_1.grad is not None
    assert _bit_equal(y_grad_1.detach(), y_1)
    assert _bit_equal(x_1.grad, x_17.grad[:1])

    # Analytical FP32 reference check
    x_ref = x.detach().float().requires_grad_(True)
    g_ref, u_ref = x_ref[:, :I_dim], x_ref[:, I_dim:]
    y_ref = F.silu(g_ref) * u_ref
    (y_ref * dy.float()).sum().backward()
    assert x_ref.grad is not None
    tol = 3e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-5
    assert torch.allclose(x_17.grad.float(), x_ref.grad, atol=tol, rtol=tol)


def test_readme_quickstart_executes_verbatim() -> None:
    """Compile and execute the Python quickstart snippet from `README.md`."""
    from fleet_invariant_ops.vllm_backend import disable_vllm_fleet_invariant_mode

    readme_path = Path(__file__).resolve().parent.parent / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S)
    assert len(blocks) >= 1, "Expected at least one Python quickstart snippet in README.md"
    try:
        for idx, code in enumerate(blocks):
            ns: dict[str, object] = {}
            exec(compile(code, f"README.md#quickstart-{idx}", "exec"), ns)
    finally:
        disable_vllm_fleet_invariant_mode()
