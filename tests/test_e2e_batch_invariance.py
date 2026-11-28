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
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    flashdecode_gqa_bi_forward,
    get_batch_invariant_attention_block_size,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16))
    return torch.equal(a.contiguous().view(torch.uint32), b.contiguous().view(torch.uint32))


def _device() -> torch.device:
    return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")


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
    """End-to-end Transformer block forward + backward must be 0-bit identical across B=1, 3, 17, 64."""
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


@pytest.mark.parametrize(
    ("h_kv", "g_group", "d_h", "n_splits"),
    [
        (2, 4, 64, 2),   # Standard GQA
        (1, 32, 96, 3),  # High-fanout MQA (G=32 > 16) + non-pow2 D_h=96 + odd n_splits=3
    ],
)
def test_e2e_flashdecode_gqa_s1_vs_s6_and_numerical_reference(
    h_kv: int, g_group: int, d_h: int, n_splits: int
) -> None:
    """`flashdecode_gqa_bi_forward` must match S=1 == S=6 to 0 ULP (outputs + Page-LSE) and match exact SDPA."""
    dev = _device()
    torch.manual_seed(55)
    t_cap = 384  # 6 pages of 64
    q_s6 = torch.randn((1, h_kv * g_group, 6, d_h), dtype=torch.bfloat16, device=dev) * 0.3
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
    assert out6.shape == (1, h_kv * g_group, 6, d_h)
    assert plse6 is not None and plse6.shape == (6, 4)

    for s in range(6):
        q_1 = q_s6[:, :, s : s + 1, :].contiguous()
        pos_1 = q_pos_s6[s : s + 1]
        out1, plse1 = flashdecode_gqa_bi_forward(q_1, k, v, pos_1, ws1, export_pagelse=True)
        out1_reuse, plse1_reuse = flashdecode_gqa_bi_forward(q_1, k, v, pos_1, ws6, export_pagelse=True)
        assert _bit_equal(out1[:, :, 0, :], out6[:, :, s, :])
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph & multi-stream E2E test")
def test_e2e_cuda_graph_cold_capture_and_multistream_isolation() -> None:
    """Cold `CUDAGraph` capture on unseen shapes and concurrent 2-stream execution must preserve 0-bit parity."""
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

        # 2. Concurrent 2-stream execution across SplitKSerial and 2-stage TMA shapes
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


def test_readme_quickstart_executes_verbatim() -> None:
    """Compile and execute the Python quickstart snippet from `README.md`."""
    readme_path = Path(__file__).resolve().parent.parent / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S)
    assert len(blocks) >= 1, "Expected at least one Python quickstart snippet in README.md"
    for idx, code in enumerate(blocks):
        ns: dict[str, object] = {}
        exec(compile(code, f"README.md#quickstart-{idx}", "exec"), ns)
