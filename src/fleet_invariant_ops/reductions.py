"""
Batch- & Fleet-Invariant Reduction Operators (`reductions.py`).

Provides zero-loss, bit-exact row-independent GPU Triton kernels (Layer-2 `.rn` sealed
via `_prim_rn`) and `.cpu()`-safe canonical CPU fallbacks for:
  - `batch_invariant_log_softmax` & single-writeback `batch_invariant_softmax` (`BF16`, `FP16`, `FP32`)
  - `batch_invariant_mean` (`BF16`, `FP16`, `FP32`)
  - `batch_invariant_rmsnorm` (`BF16`, `FP16`, `FP32`) unified onto a single hardware-independent
    `sizePerThread == 1` `.rn` canonical tree for ALL `D >= 1` (`CPU == H100 == B200` to 0 ULP,
    and `D = 128` matching `[64]+[64]` QK-norm to 0 bits!), with `c_direct` fast launch and full
    autograd support via `_BatchInvariantRMSNormFn`
  - `batch_invariant_fused_add_rmsnorm` (`BF16`, `FP16`, `FP32`) with `c_direct` fast launch,
    differentiable autograd fallback, and exact 0-ULP CPU fallback
  - `batch_invariant_swiglu` (`BF16`, `FP16`, `FP32`) Layer-2 `.rn` `silu(gate) * up` with
    `c_direct` fast launch, exact 0-bit autograd forward + analytical FP32 backward, and CPU fallback.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ._prim_rn import HAS_TRITON, _next_pow2
from .gemm import (
    _cache_fast_launcher,
    _get_dev_meta,
    _get_raw_stream,
    _int_spec,
    _is_stream_capturing,
    _try_fast_launch,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import (
        _exp_f32,
        _fadd_rn,
        _fdiv_rn,
        _fmul_rn,
        _fsqrt_rn,
        _fsub_rn,
        _log_f32,
    )


def _as_row_contig_2d(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Reshape `x` to `(rows, cols)` with unit inner stride, avoiding copies when already row-contiguous."""
    if x.ndim == 2 and x.shape == (rows, cols) and (cols <= 1 or x.stride(1) == 1):
        return x
    if x.is_contiguous():
        return x.reshape(rows, cols)
    v = x.reshape(rows, cols)
    return v if (cols <= 1 or v.stride(1) == 1) else v.contiguous()


def _as_contig_1d(w: torch.Tensor, cols: int) -> torch.Tensor:
    """Reshape `w` to contiguous `(cols,)` without copying when already 1D contiguous."""
    if w.ndim == 1 and w.shape[0] == cols and (cols <= 1 or w.stride(0) == 1):
        return w
    return w.reshape(cols) if w.is_contiguous() else w.reshape(cols).contiguous()


def _rmsnorm_chunk_params(d: int) -> tuple[int, int, int]:
    """
    Canonical `sizePerThread == 1` `(CHUNK_W, num_warps, N_CHUNKS)` schedule for ALL `D >= 1`:
      - `D <= 256`: `CHUNK_W = _next_pow2(D, min_val=32)`, `num_warps = CHUNK_W // 32`, `N_CHUNKS = 1`
        (at `D = 128`, `nw = 4` evaluates `((bfly32(0..31)+bfly32(32..63))+(bfly32(64..95)+bfly32(96..127)))`,
        matching `[64]+[64]` QK-norm to 0 bits).
      - `D > 256`: `CHUNK_W = 256`, `num_warps = 8`, `N_CHUNKS = (D + 255) // 256`.
    """
    if d <= 256:
        chunk_w = _next_pow2(d, min_val=32)
        return chunk_w, chunk_w // 32, 1
    return 256, 8, (d + 255) // 256


# ==============================================================================
# 1. Exact Row-Independent `.cpu()`-Safe Canonical CPU Fallbacks
# ==============================================================================


def _cpu_bfly_sum_1d(vec_f32: np.ndarray, pad_width: int) -> np.float32:
    """Pairwise `.rn` FP32 binary-butterfly sum of a 1D vector padded with `-0.0f` to `pad_width`."""
    cur = np.full((pad_width,), -0.0, dtype=np.float32)
    n = vec_f32.shape[0]
    if n > 0:
        cur[:n] = vec_f32
    while cur.shape[0] > 1:
        cur = np.add(cur[0::2], cur[1::2], dtype=np.float32)
    return np.float32(cur[0])


def _cpu_rmsnorm_chunk_bfly_sum(vals_2d: np.ndarray, chunk_w: int, n_chunks: int) -> np.ndarray:
    """
    Exact row-independent `CHUNK_W`-strided accumulation + contiguous pairwise binary-butterfly
    FP32 reduction matching `tl.reduce(acc, axis=0, combine_fn=_fadd_rn)` bit-for-bit.
    """
    b_rows, d_cols = vals_2d.shape
    acc = np.full((b_rows, chunk_w), -0.0, dtype=np.float32)
    for c in range(n_chunks):
        c0 = c * chunk_w
        c1 = min(c0 + chunk_w, d_cols)
        valid_len = c1 - c0
        if valid_len == chunk_w:
            acc = np.add(acc, vals_2d[:, c0:c1], dtype=np.float32)
        else:
            pad = np.full((b_rows, chunk_w), -0.0, dtype=np.float32)
            if valid_len > 0:
                pad[:, :valid_len] = vals_2d[:, c0:c1]
            acc = np.add(acc, pad, dtype=np.float32)
    # Match Triton `ReduceOpToLLVM` (`sizePerThread == 1`): intra-warp `shfl.sync.bfly`
    # halves 32 lanes from stride 16 down to 1, followed by Warp-0 SMEM halving from `nw // 2` down to 1.
    nw = chunk_w // 32
    w = acc.reshape(b_rows, nw, 32)
    half = 16
    while half >= 1:
        w = np.add(w[:, :, :half], w[:, :, half:], dtype=np.float32)
        half >>= 1
    ws = w[:, :, 0]
    half = nw >> 1
    while half >= 1:
        ws = np.add(ws[:, :half], ws[:, half:], dtype=np.float32)
        half >>= 1
    return ws[:, 0]


def _cpu_canonical_log_softmax(
    x_2d: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    out_exp: bool = False,
) -> torch.Tensor:
    """Strictly row-independent canonical chunked `log_softmax` / `softmax` on CPU (non-recursive)."""
    orig_device = x_2d.device
    B, V = x_2d.shape
    if B == 0 or V == 0:
        return torch.empty((B, V), dtype=out_dtype, device=orig_device)

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    out_np = np.empty((B, V), dtype=np.float32)
    chunk = 16384
    block_v = _next_pow2(V, min_val=1) if V <= 32768 else chunk

    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            m = np.max(row)
            e_vec = np.exp(np.subtract(row, m, dtype=np.float32), dtype=np.float32)
            l_sum = _cpu_bfly_sum_1d(e_vec, block_v)
            lse = np.add(m, np.log(l_sum, dtype=np.float32), dtype=np.float32)
        else:
            m_acc = np.float32(-np.inf)
            l_acc = np.float32(0.0)
            for c0 in range(0, V, chunk):
                sl = row[c0 : min(c0 + chunk, V)]
                m_c = np.max(sl)
                e_c = np.exp(np.subtract(sl, m_c, dtype=np.float32), dtype=np.float32)
                l_c = _cpu_bfly_sum_1d(e_c, chunk)
                if c0 == 0:
                    m_acc, l_acc = m_c, l_c
                else:
                    m_new = np.maximum(m_acc, m_c)
                    t1 = np.multiply(
                        l_acc,
                        np.exp(np.subtract(m_acc, m_new, dtype=np.float32), dtype=np.float32),
                        dtype=np.float32,
                    )
                    t2 = np.multiply(
                        l_c,
                        np.exp(np.subtract(m_c, m_new, dtype=np.float32), dtype=np.float32),
                        dtype=np.float32,
                    )
                    l_acc = np.add(t1, t2, dtype=np.float32)
                    m_acc = m_new
            lse = np.add(m_acc, np.log(l_acc, dtype=np.float32), dtype=np.float32)
        shifted = np.subtract(row, lse, dtype=np.float32)
        out_np[r] = np.exp(shifted, dtype=np.float32) if out_exp else shifted
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=orig_device)


def _cpu_canonical_mean(x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical chunked `mean` on CPU (non-recursive)."""
    orig_device = x_2d.device
    B, V = x_2d.shape
    if B == 0:
        return torch.empty((0,), dtype=out_dtype, device=orig_device)
    if V == 0:
        return torch.full((B,), float("nan"), dtype=out_dtype, device=orig_device)

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    out_np = np.empty((B,), dtype=np.float32)
    chunk = 16384
    block_v = _next_pow2(V, min_val=1) if V <= 32768 else chunk
    v_f32 = np.float32(V)

    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            s = _cpu_bfly_sum_1d(row, block_v)
        else:
            s = np.float32(-0.0)
            for c0 in range(0, V, chunk):
                sl = row[c0 : min(c0 + chunk, V)]
                s = np.add(s, _cpu_bfly_sum_1d(sl, chunk), dtype=np.float32)
        out_np[r] = np.divide(s, v_f32, dtype=np.float32)
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=orig_device)


def _cpu_canonical_rmsnorm(
    x_2d: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """
    Strictly row-independent canonical RMSNorm on CPU evaluating the EXACT `CHUNK_W`-strided +
    binary-butterfly IEEE-754 `.rn` FP32 reduction tree (`CPU == H100 == B200` to 0 ULP).
    """
    orig_device = x_2d.device
    orig_dtype = x_2d.dtype
    B, D = x_2d.shape
    if B == 0 or D == 0:
        return torch.empty((B, D), dtype=orig_dtype, device=orig_device)

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = weight.detach().cpu().to(torch.float32).contiguous().numpy() if weight is not None else None
    chunk_w, _, n_chunks = _rmsnorm_chunk_params(D)

    sq = np.multiply(x_np, x_np, dtype=np.float32)
    sq_sum = _cpu_rmsnorm_chunk_bfly_sum(sq, chunk_w, n_chunks)
    mean_sq = np.divide(sq_sum, np.float32(D), dtype=np.float32)
    rms = np.sqrt(np.add(mean_sq, np.float32(eps), dtype=np.float32), dtype=np.float32)
    inv_rms = np.divide(np.float32(1.0), rms, dtype=np.float32)

    y = np.multiply(x_np, inv_rms[:, None], dtype=np.float32)
    if w_np is not None:
        y = np.multiply(y, w_np[None, :], dtype=np.float32)
    return torch.from_numpy(y).to(dtype=orig_dtype, device=orig_device)


def _cpu_canonical_rmsnorm_backward(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Strictly row-independent canonical `.rn` RMSNorm backward on CPU (`CPU == H100 == B200`)."""
    orig_device = x_2d.device
    B, D = x_2d.shape
    if B == 0 or D == 0:
        dx_empty = torch.empty_like(x_2d) if need_dx else None
        dw_empty = (
            torch.zeros((D,), dtype=weight.dtype, device=weight.device)
            if (need_dw and weight is not None)
            else None
        )
        return dx_empty, dw_empty

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    dy_np = dy_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = weight.detach().cpu().to(torch.float32).contiguous().numpy() if weight is not None else None
    chunk_w, _, n_chunks = _rmsnorm_chunk_params(D)
    d_f32 = np.float32(D)

    sq = np.multiply(x_np, x_np, dtype=np.float32)
    sq_sum = _cpu_rmsnorm_chunk_bfly_sum(sq, chunk_w, n_chunks)
    mean_sq = np.divide(sq_sum, d_f32, dtype=np.float32)
    rms = np.sqrt(np.add(mean_sq, np.float32(eps), dtype=np.float32), dtype=np.float32)
    inv_rms = np.divide(np.float32(1.0), rms, dtype=np.float32)

    dx_np: np.ndarray | None = None
    if need_dx:
        u_np = np.multiply(dy_np, w_np[None, :], dtype=np.float32) if w_np is not None else dy_np
        ux = np.multiply(u_np, x_np, dtype=np.float32)
        dot_sum = _cpu_rmsnorm_chunk_bfly_sum(ux, chunk_w, n_chunks)
        dot_mean = np.divide(dot_sum, d_f32, dtype=np.float32)
        inv_rms3 = np.multiply(
            np.multiply(inv_rms, inv_rms, dtype=np.float32), inv_rms, dtype=np.float32
        )
        scale_x = np.multiply(inv_rms3, dot_mean, dtype=np.float32)
        dx_np = np.subtract(
            np.multiply(u_np, inv_rms[:, None], dtype=np.float32),
            np.multiply(x_np, scale_x[:, None], dtype=np.float32),
            dtype=np.float32,
        )

    dw_np: np.ndarray | None = None
    if need_dw and w_np is not None:
        dw_np = np.zeros((D,), dtype=np.float32)
        prod_dw = np.multiply(
            np.multiply(dy_np, x_np, dtype=np.float32), inv_rms[:, None], dtype=np.float32
        )
        for r in range(B):
            dw_np = np.add(dw_np, prod_dw[r], dtype=np.float32)

    dx = torch.from_numpy(dx_np).to(dtype=x_2d.dtype, device=orig_device) if dx_np is not None else None
    dw = (
        torch.from_numpy(dw_np).to(dtype=weight.dtype, device=weight.device)
        if (dw_np is not None and weight is not None)
        else None
    )
    return dx, dw


def _cpu_canonical_fused_add_rmsnorm(
    x_2d: torch.Tensor,
    residual_2d: torch.Tensor,
    weight_1d: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly row-independent canonical `.rn` `fused_add_rmsnorm` on CPU (`CPU == H100 == B200`)."""
    orig_device = x_2d.device
    B, D = x_2d.shape
    if B == 0 or D == 0:
        return torch.empty_like(x_2d), torch.empty_like(residual_2d)

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    r_np = residual_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    h_f32 = np.add(x_np, r_np, dtype=np.float32)
    res_out_cpu = torch.from_numpy(h_f32).to(dtype=residual_2d.dtype)
    w_cpu = weight_1d.detach().cpu() if weight_1d is not None else None
    out_cpu = _cpu_canonical_rmsnorm(res_out_cpu, w_cpu, eps).to(dtype=x_2d.dtype)
    return out_cpu.to(device=orig_device), res_out_cpu.to(device=orig_device)


def _cpu_canonical_swiglu(gu_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical `.rn` SwiGLU (`(g * (1 / (1 + exp(-g)))) * u`) on CPU."""
    orig_device = gu_2d.device
    B, two_d = gu_2d.shape
    d_half = two_d // 2
    if B == 0 or d_half == 0:
        return torch.empty((B, d_half), dtype=out_dtype, device=orig_device)
    gu_np = gu_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    g = gu_np[:, :d_half]
    u = gu_np[:, d_half:]
    denom = np.add(np.float32(1.0), np.exp(np.negative(g, dtype=np.float32), dtype=np.float32), dtype=np.float32)
    sig = np.divide(np.float32(1.0), denom, dtype=np.float32)
    act = np.multiply(np.multiply(g, sig, dtype=np.float32), u, dtype=np.float32)
    return torch.from_numpy(act).to(dtype=out_dtype, device=orig_device)


# ==============================================================================
# 2. Layer-2 `.rn`-Sealed Triton GPU Reduction Kernels
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _lsm_single_pass_kernel(
        x_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        n_cols,
        BLOCK_V: tl.constexpr,
        OUT_EXP: tl.constexpr = False,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * (stride_xm + z64) + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        e = tl.where(mask, _exp_f32(_fsub_rn(x, m)), -0.0)
        l_sum = tl.reduce(e, axis=0, combine_fn=_fadd_rn)
        lse = _fadd_rn(m, _log_f32(l_sum))
        shifted = _fsub_rn(x, lse)
        if OUT_EXP:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
            y = _exp_f32(shifted)
        else:
            y = shifted
        tl.store(out_ptr + row * (stride_om + z64) + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_chunk_stats_kernel(
        x_ptr,
        m_buf_ptr,
        l_buf_ptr,
        stride_xm,
        n_cols,
        N_CHUNKS: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        CHUNKS_PER_CTA: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        row_base = x_ptr + row * (stride_xm + z64)
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(
                    row_base + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last"
                ).to(tl.float32)
                m_c = tl.max(x, axis=0)
                e_c = tl.where(mask, _exp_f32(_fsub_rn(x, m_c)), -0.0)
                l_c = tl.reduce(e_c, axis=0, combine_fn=_fadd_rn)
                idx = row * N_CHUNKS + c
                tl.store(m_buf_ptr + idx, m_c)
                tl.store(l_buf_ptr + idx, l_c)

    @triton.jit
    def _lsm_merge_write_kernel(
        x_ptr,
        m_buf_ptr,
        l_buf_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        n_cols,
        N_CHUNKS: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        CHUNKS_PER_CTA: tl.constexpr,
        OUT_EXP: tl.constexpr = False,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        m_acc = tl.load(m_buf_ptr + row * N_CHUNKS + 0)
        l_acc = tl.load(l_buf_ptr + row * N_CHUNKS + 0)
        for c in range(1, N_CHUNKS):
            m_c = tl.load(m_buf_ptr + row * N_CHUNKS + c)
            l_c = tl.load(l_buf_ptr + row * N_CHUNKS + c)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(
                _fmul_rn(l_acc, _exp_f32(_fsub_rn(m_acc, m_new))),
                _fmul_rn(l_c, _exp_f32(_fsub_rn(m_c, m_new))),
            )
            m_acc = m_new
        lse = _fadd_rn(m_acc, _log_f32(l_acc))
        row_in = x_ptr + row * (stride_xm + z64)
        row_out = out_ptr + row * (stride_om + z64)
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
                shifted = _fsub_rn(x, lse)
                if OUT_EXP:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                    y = _exp_f32(shifted)
                else:
                    y = shifted
                tl.store(row_out + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_single_cta_kernel(
        x_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        n_cols,
        N_CHUNKS: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        OUT_EXP: tl.constexpr = False,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * (stride_xm + z64)
        row_out = out_ptr + row * (stride_om + z64)
        offs0 = tl.arange(0, CHUNK_SIZE)
        mask0 = offs0 < n_cols
        x0 = tl.load(
            row_in + offs0, mask=mask0, other=-float("inf"), eviction_policy="evict_last"
        ).to(tl.float32)
        m_acc = tl.max(x0, axis=0)
        e0 = tl.where(mask0, _exp_f32(_fsub_rn(x0, m_acc)), -0.0)
        l_acc = tl.reduce(e0, axis=0, combine_fn=_fadd_rn)
        for c in range(1, N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(
                row_in + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last"
            ).to(tl.float32)
            m_c = tl.max(x, axis=0)
            e_c = tl.where(mask, _exp_f32(_fsub_rn(x, m_c)), -0.0)
            l_c = tl.reduce(e_c, axis=0, combine_fn=_fadd_rn)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(
                _fmul_rn(l_acc, _exp_f32(_fsub_rn(m_acc, m_new))),
                _fmul_rn(l_c, _exp_f32(_fsub_rn(m_c, m_new))),
            )
            m_acc = m_new
        lse = _fadd_rn(m_acc, _log_f32(l_acc))
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
            shifted = _fsub_rn(x, lse)
            if OUT_EXP:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                y = _exp_f32(shifted)
            else:
                y = shifted
            tl.store(row_out + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mean_single_pass_kernel(x_ptr, out_ptr, stride_xm, n_cols, BLOCK_V: tl.constexpr):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * (stride_xm + z64) + offs, mask=mask, other=-0.0).to(tl.float32)
        s = tl.reduce(tl.where(mask, x, -0.0), axis=0, combine_fn=_fadd_rn)
        mean_val = _fdiv_rn(s, (n_cols + z64).to(tl.float32))
        tl.store(out_ptr + row, mean_val.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _mean_chunked_kernel(
        x_ptr, out_ptr, stride_xm, n_cols, N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * (stride_xm + z64)
        acc = tl.full((), -0.0, dtype=tl.float32)
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=-0.0).to(tl.float32)
            chunk_s = tl.reduce(tl.where(mask, x, -0.0), axis=0, combine_fn=_fadd_rn)
            acc = _fadd_rn(acc, chunk_s)
        mean_val = _fdiv_rn(acc, (n_cols + z64).to(tl.float32))
        tl.store(out_ptr + row, mean_val.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _rms_p1(
        row_x, lane, n_cols, acc,
        C_IDX: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        if C_IDX < N_CHUNKS:
            offs = C_IDX * CHUNK_W + lane
            if N_EXACT:
                x = tl.load(row_x + offs).to(tl.float32)
                acc = _fadd_rn(acc, _fmul_rn(x, x))
            else:
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, tl.where(mask, _fmul_rn(x, x), -0.0))
            return x, acc
        return acc, acc

    @triton.jit
    def _load_w_chunk(
        w_ptr, lane, n_cols, dummy,
        C_IDX: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        if HAS_WEIGHT:  # noqa: SIM102 — Triton AST requires separate constexpr guard
            if C_IDX < N_CHUNKS:
                offs = C_IDX * CHUNK_W + lane
                if N_EXACT:
                    return tl.load(w_ptr + offs, eviction_policy="evict_last").to(tl.float32)
                mask = offs < n_cols
                return tl.load(w_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        return dummy

    @triton.jit
    def _load_w_quad(
        w_ptr, lane, n_cols, dummy,
        B_C: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        w0 = _load_w_chunk(w_ptr, lane, n_cols, dummy, B_C + 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        w1 = _load_w_chunk(w_ptr, lane, n_cols, dummy, B_C + 1, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        w2 = _load_w_chunk(w_ptr, lane, n_cols, dummy, B_C + 2, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        w3 = _load_w_chunk(w_ptr, lane, n_cols, dummy, B_C + 3, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        return w0, w1, w2, w3

    @triton.jit
    def _rms_store_p2(
        row_o, lane, n_cols, x, w, inv_rms,
        C_IDX: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        if C_IDX < N_CHUNKS:
            offs = C_IDX * CHUNK_W + lane
            y = _fmul_rn(x, inv_rms)
            if HAS_WEIGHT:
                y = _fmul_rn(y, w)
            if N_EXACT:
                tl.store(row_o + offs, y.to(row_o.dtype.element_ty))
            else:
                tl.store(row_o + offs, y.to(row_o.dtype.element_ty), mask=offs < n_cols)

    @triton.jit
    def _rms_quad_p1(
        row_x, lane, n_cols, acc,
        B_C: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        x0, acc = _rms_p1(row_x, lane, n_cols, acc, B_C + 0, CHUNK_W, N_CHUNKS, N_EXACT)
        x1, acc = _rms_p1(row_x, lane, n_cols, acc, B_C + 1, CHUNK_W, N_CHUNKS, N_EXACT)
        x2, acc = _rms_p1(row_x, lane, n_cols, acc, B_C + 2, CHUNK_W, N_CHUNKS, N_EXACT)
        x3, acc = _rms_p1(row_x, lane, n_cols, acc, B_C + 3, CHUNK_W, N_CHUNKS, N_EXACT)
        return x0, x1, x2, x3, acc

    @triton.jit
    def _rms_quad_p2(
        row_o, w_ptr, lane, n_cols, x0, x1, x2, x3, inv_rms,
        B_C: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        w0, w1, w2, w3 = _load_w_quad(w_ptr, lane, n_cols, x0, B_C, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _rms_store_p2(row_o, lane, n_cols, x0, w0, inv_rms, B_C + 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _rms_store_p2(row_o, lane, n_cols, x1, w1, inv_rms, B_C + 1, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _rms_store_p2(row_o, lane, n_cols, x2, w2, inv_rms, B_C + 2, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _rms_store_p2(row_o, lane, n_cols, x3, w3, inv_rms, B_C + 3, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)

    @triton.jit
    def _fused_load_p1(
        row_x, row_r, res_dtype, lane, n_cols, acc,
        C_IDX: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        if C_IDX < N_CHUNKS:
            offs = C_IDX * CHUNK_W + lane
            if N_EXACT:
                x = tl.load(row_x + offs).to(tl.float32)
                r = tl.load(row_r + offs).to(tl.float32)
                h_cast = _fadd_rn(x, r).to(res_dtype)
                h = h_cast.to(tl.float32)
                acc = _fadd_rn(acc, _fmul_rn(h, h))
            else:
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.load(row_r + offs, mask=mask, other=0.0).to(tl.float32)
                h_cast = _fadd_rn(x, r).to(res_dtype)
                h = h_cast.to(tl.float32)
                acc = _fadd_rn(acc, tl.where(mask, _fmul_rn(h, h), -0.0))
            return h_cast, acc
        return acc.to(res_dtype), acc

    @triton.jit
    def _fused_load_quad_p1(
        row_x, row_r, res_dtype, lane, n_cols, acc,
        B_C: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        h0, acc = _fused_load_p1(row_x, row_r, res_dtype, lane, n_cols, acc, B_C + 0, CHUNK_W, N_CHUNKS, N_EXACT)
        h1, acc = _fused_load_p1(row_x, row_r, res_dtype, lane, n_cols, acc, B_C + 1, CHUNK_W, N_CHUNKS, N_EXACT)
        h2, acc = _fused_load_p1(row_x, row_r, res_dtype, lane, n_cols, acc, B_C + 2, CHUNK_W, N_CHUNKS, N_EXACT)
        h3, acc = _fused_load_p1(row_x, row_r, res_dtype, lane, n_cols, acc, B_C + 3, CHUNK_W, N_CHUNKS, N_EXACT)
        return h0, h1, h2, h3, acc

    @triton.jit
    def _fused_store_p2(
        row_ro, row_o, lane, n_cols, h_cast, w, inv_rms,
        C_IDX: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        if C_IDX < N_CHUNKS:
            offs = C_IDX * CHUNK_W + lane
            y = _fmul_rn(h_cast.to(tl.float32), inv_rms)
            if HAS_WEIGHT:
                y = _fmul_rn(y, w)
            if N_EXACT:
                tl.store(row_ro + offs, h_cast)
                tl.store(row_o + offs, y.to(row_o.dtype.element_ty))
            else:
                mask = offs < n_cols
                tl.store(row_ro + offs, h_cast, mask=mask)
                tl.store(row_o + offs, y.to(row_o.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_store_quad_p2(
        row_ro, row_o, lane, n_cols,
        h0, h1, h2, h3, w0, w1, w2, w3, inv_rms,
        B_C: tl.constexpr, CHUNK_W: tl.constexpr, N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, N_EXACT: tl.constexpr,
    ):
        _fused_store_p2(row_ro, row_o, lane, n_cols, h0, w0, inv_rms, B_C + 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _fused_store_p2(row_ro, row_o, lane, n_cols, h1, w1, inv_rms, B_C + 1, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _fused_store_p2(row_ro, row_o, lane, n_cols, h2, w2, inv_rms, B_C + 2, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        _fused_store_p2(row_ro, row_o, lane, n_cols, h3, w3, inv_rms, B_C + 3, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)

    @triton.jit
    def _rmsnorm_row_body(
        row_x,
        w_ptr,
        row_o,
        n_cols,
        eps,
        CHUNK_W: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        N_EXACT: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        lane = tl.arange(0, CHUNK_W)
        n_cols_f32 = (n_cols + z64).to(tl.float32)

        if N_CHUNKS == 1:
            if N_EXACT:
                x = tl.load(row_x + lane).to(tl.float32)
                acc = _fmul_rn(x, x)
                if HAS_WEIGHT:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                    w = tl.load(w_ptr + lane).to(tl.float32)
                else:
                    w = acc
                sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
                mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
                inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
                y = _fmul_rn(x, inv_rms)
                if HAS_WEIGHT:
                    y = _fmul_rn(y, w)
                tl.store(row_o + lane, y.to(row_o.dtype.element_ty))
            else:
                mask = lane < n_cols
                x = tl.load(row_x + lane, mask=mask, other=0.0).to(tl.float32)
                acc = tl.where(mask, _fmul_rn(x, x), -0.0)
                if HAS_WEIGHT:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                    w = tl.load(w_ptr + lane, mask=mask, other=0.0).to(tl.float32)
                else:
                    w = acc
                sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
                mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
                inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
                y = _fmul_rn(x, inv_rms)
                if HAS_WEIGHT:
                    y = _fmul_rn(y, w)
                tl.store(row_o + lane, y.to(row_o.dtype.element_ty), mask=mask)
        elif N_CHUNKS <= 20:
            acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            q0_0, q0_1, q0_2, q0_3, acc = _rms_quad_p1(row_x, lane, n_cols, acc, 0, CHUNK_W, N_CHUNKS, N_EXACT)
            q1_0, q1_1, q1_2, q1_3, acc = _rms_quad_p1(row_x, lane, n_cols, acc, 4, CHUNK_W, N_CHUNKS, N_EXACT)
            q2_0, q2_1, q2_2, q2_3, acc = _rms_quad_p1(row_x, lane, n_cols, acc, 8, CHUNK_W, N_CHUNKS, N_EXACT)
            q3_0, q3_1, q3_2, q3_3, acc = _rms_quad_p1(row_x, lane, n_cols, acc, 12, CHUNK_W, N_CHUNKS, N_EXACT)
            q4_0, q4_1, q4_2, q4_3, acc = _rms_quad_p1(row_x, lane, n_cols, acc, 16, CHUNK_W, N_CHUNKS, N_EXACT)
            sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            _rms_quad_p2(row_o, w_ptr, lane, n_cols, q0_0, q0_1, q0_2, q0_3, inv_rms, 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _rms_quad_p2(row_o, w_ptr, lane, n_cols, q1_0, q1_1, q1_2, q1_3, inv_rms, 4, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _rms_quad_p2(row_o, w_ptr, lane, n_cols, q2_0, q2_1, q2_2, q2_3, inv_rms, 8, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _rms_quad_p2(row_o, w_ptr, lane, n_cols, q3_0, q3_1, q3_2, q3_3, inv_rms, 12, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _rms_quad_p2(row_o, w_ptr, lane, n_cols, q4_0, q4_1, q4_2, q4_3, inv_rms, 16, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        else:
            acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, tl.where(mask, _fmul_rn(x, x), -0.0))
            sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                y = _fmul_rn(x, inv_rms)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    y = _fmul_rn(y, w)
                tl.store(row_o + offs, y.to(row_o.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_xb0,
        stride_xb1,
        stride_om,
        n_b1,
        n_cols,
        eps,
        CHUNK_W: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        N_EXACT: tl.constexpr,
    ):
        """
        Unified canonical `sizePerThread == 1` IEEE-754 `.rn` RMSNorm for ALL `D >= 1`.
        `CHUNK_W == num_warps * 32` guarantees `sizePerThread == 1` across `sm_80..sm_100`.
        Supports 2D `(B, D)` (`n_b1 = 1`), zero-copy strided 3D `(B0, B1, D)` head views,
        and single-read register-resident execution for `D <= 5120` (`N_CHUNKS <= 20`).
        """
        z64 = tl.zeros((), dtype=tl.int64)
        b0 = tl.program_id(0).to(tl.int64)
        b1 = tl.program_id(1).to(tl.int64)
        row_x = x_ptr + b0 * (stride_xb0 + z64) + b1 * (stride_xb1 + z64)
        row_o = out_ptr + (b0 * (n_b1 + z64) + b1) * (stride_om + z64)
        _rmsnorm_row_body(row_x, w_ptr, row_o, n_cols, eps, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)

    @triton.jit
    def _fused_qk_rmsnorm_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        q_out_ptr,
        k_out_ptr,
        stride_qkvm,
        head_dim,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        CHUNK_W: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        N_EXACT: tl.constexpr,
    ):
        """
        Single-launch canonical `.rn` Q+K per-head RMSNorm over packed `qkv` (`[..., q_size + 2 * kv_size]`).
        CTA `(tok, h)` normalizes `q` head `h` when `h < H_Q` or `k` head `h - H_Q` when `h >= H_Q`
        into contiguous `(q_out, k_out)` with 0-bit parity vs separate `batch_invariant_rmsnorm` calls.
        """
        z64 = tl.zeros((), dtype=tl.int64)
        tok = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        hd64 = head_dim + z64
        row_x = qkv_ptr + tok * (stride_qkvm + z64) + h * hd64
        if h < H_Q:
            row_o = q_out_ptr + (tok * H_Q + h) * hd64
            _rmsnorm_row_body(row_x, qw_ptr, row_o, head_dim, eps, CHUNK_W, N_CHUNKS, True, N_EXACT)
        else:
            kh = h - H_Q
            row_o = k_out_ptr + (tok * H_KV + kh) * hd64
            _rmsnorm_row_body(row_x, kw_ptr, row_o, head_dim, eps, CHUNK_W, N_CHUNKS, True, N_EXACT)

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        res_out_ptr,
        stride_xm,
        stride_rm,
        stride_om,
        stride_rom,
        n_cols,
        eps,
        CHUNK_W: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        N_EXACT: tl.constexpr,
    ):
        """
        Unified canonical `sizePerThread == 1` IEEE-754 `.rn` fused residual-add + RMSNorm.
        Matches `updated_res = cast(_fadd_rn(x, res)); batch_invariant_rmsnorm(updated_res, w, eps)`
        bit-for-bit across all batch sizes and `CPU == H100 == B200`. Hoists all `(x, res, w)` loads
        strictly ahead of all `(res_out, out)` stores for `D <= 5120` (`N_CHUNKS <= 20`), eliminating
        in-place `res_out == res` / `out == x` store-to-load aliasing serialization.
        """
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        row_x = x_ptr + row * (stride_xm + z64)
        row_r = res_ptr + row * (stride_rm + z64)
        row_o = out_ptr + row * (stride_om + z64)
        row_ro = res_out_ptr + row * (stride_rom + z64)
        lane = tl.arange(0, CHUNK_W)
        n_cols_f32 = (n_cols + z64).to(tl.float32)
        res_dt = res_out_ptr.dtype.element_ty

        if N_CHUNKS == 1:
            if N_EXACT:
                x = tl.load(row_x + lane).to(tl.float32)
                r = tl.load(row_r + lane).to(tl.float32)
                if HAS_WEIGHT:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                    w = tl.load(w_ptr + lane).to(tl.float32)
                else:
                    w = x
                h_cast = _fadd_rn(x, r).to(res_dt)
                h = h_cast.to(tl.float32)
                acc = _fmul_rn(h, h)
                sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
                mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
                inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
                y = _fmul_rn(h, inv_rms)
                if HAS_WEIGHT:
                    y = _fmul_rn(y, w)
                tl.store(row_ro + lane, h_cast)
                tl.store(row_o + lane, y.to(out_ptr.dtype.element_ty))
            else:
                mask = lane < n_cols
                x = tl.load(row_x + lane, mask=mask, other=0.0).to(tl.float32)
                r = tl.load(row_r + lane, mask=mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                    w = tl.load(w_ptr + lane, mask=mask, other=0.0).to(tl.float32)
                else:
                    w = x
                h_cast = _fadd_rn(x, r).to(res_dt)
                h = h_cast.to(tl.float32)
                acc = tl.where(mask, _fmul_rn(h, h), -0.0)
                sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
                mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
                inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
                y = _fmul_rn(h, inv_rms)
                if HAS_WEIGHT:
                    y = _fmul_rn(y, w)
                tl.store(row_ro + lane, h_cast, mask=mask)
                tl.store(row_o + lane, y.to(out_ptr.dtype.element_ty), mask=mask)
        elif N_CHUNKS <= 20:
            acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            h0_0, h0_1, h0_2, h0_3, acc = _fused_load_quad_p1(row_x, row_r, res_dt, lane, n_cols, acc, 0, CHUNK_W, N_CHUNKS, N_EXACT)
            h1_0, h1_1, h1_2, h1_3, acc = _fused_load_quad_p1(row_x, row_r, res_dt, lane, n_cols, acc, 4, CHUNK_W, N_CHUNKS, N_EXACT)
            h2_0, h2_1, h2_2, h2_3, acc = _fused_load_quad_p1(row_x, row_r, res_dt, lane, n_cols, acc, 8, CHUNK_W, N_CHUNKS, N_EXACT)
            h3_0, h3_1, h3_2, h3_3, acc = _fused_load_quad_p1(row_x, row_r, res_dt, lane, n_cols, acc, 12, CHUNK_W, N_CHUNKS, N_EXACT)
            h4_0, h4_1, h4_2, h4_3, acc = _fused_load_quad_p1(row_x, row_r, res_dt, lane, n_cols, acc, 16, CHUNK_W, N_CHUNKS, N_EXACT)
            sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            w0_0, w0_1, w0_2, w0_3 = _load_w_quad(w_ptr, lane, n_cols, acc, 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            w1_0, w1_1, w1_2, w1_3 = _load_w_quad(w_ptr, lane, n_cols, acc, 4, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            w2_0, w2_1, w2_2, w2_3 = _load_w_quad(w_ptr, lane, n_cols, acc, 8, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            w3_0, w3_1, w3_2, w3_3 = _load_w_quad(w_ptr, lane, n_cols, acc, 12, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            w4_0, w4_1, w4_2, w4_3 = _load_w_quad(w_ptr, lane, n_cols, acc, 16, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _fused_store_quad_p2(row_ro, row_o, lane, n_cols, h0_0, h0_1, h0_2, h0_3, w0_0, w0_1, w0_2, w0_3, inv_rms, 0, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _fused_store_quad_p2(row_ro, row_o, lane, n_cols, h1_0, h1_1, h1_2, h1_3, w1_0, w1_1, w1_2, w1_3, inv_rms, 4, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _fused_store_quad_p2(row_ro, row_o, lane, n_cols, h2_0, h2_1, h2_2, h2_3, w2_0, w2_1, w2_2, w2_3, inv_rms, 8, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _fused_store_quad_p2(row_ro, row_o, lane, n_cols, h3_0, h3_1, h3_2, h3_3, w3_0, w3_1, w3_2, w3_3, inv_rms, 12, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
            _fused_store_quad_p2(row_ro, row_o, lane, n_cols, h4_0, h4_1, h4_2, h4_3, w4_0, w4_1, w4_2, w4_3, inv_rms, 16, CHUNK_W, N_CHUNKS, HAS_WEIGHT, N_EXACT)
        else:
            acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                r = tl.load(row_r + offs, mask=mask, other=0.0).to(tl.float32)
                h_cast = _fadd_rn(x, r).to(res_dt)
                tl.store(row_ro + offs, h_cast, mask=mask, cache_modifier=".wb")
                h = h_cast.to(tl.float32)
                acc = _fadd_rn(acc, tl.where(mask, _fmul_rn(h, h), -0.0))
            sq_sum = tl.reduce(acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                h = tl.load(row_ro + offs, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
                y = _fmul_rn(h, inv_rms)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    y = _fmul_rn(y, w)
                tl.store(row_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_backward_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        dx_ptr,
        inv_rms_ptr,
        stride_dym,
        stride_xm,
        stride_dxm,
        n_cols,
        eps,
        CHUNK_W: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
    ):
        """Unified canonical `sizePerThread == 1` IEEE-754 `.rn` RMSNorm backward kernel."""
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        row_x = x_ptr + row * (stride_xm + z64)
        row_dy = dy_ptr + row * (stride_dym + z64)
        row_dx = dx_ptr + row * (stride_dxm + z64)
        lane = tl.arange(0, CHUNK_W)
        n_cols_f32 = (n_cols + z64).to(tl.float32)

        if N_CHUNKS == 1:
            mask = lane < n_cols
            x = tl.load(row_x + lane, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(row_dy + lane, mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                w = tl.load(w_ptr + lane, mask=mask, other=0.0).to(tl.float32)
                u = _fmul_rn(dy, w)
            else:
                u = dy
            sq_acc = tl.where(mask, _fmul_rn(x, x), -0.0)
            dot_acc = tl.where(mask, _fmul_rn(u, x), -0.0)
            sq_sum = tl.reduce(sq_acc, axis=0, combine_fn=_fadd_rn)
            dot_sum = tl.reduce(dot_acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            tl.store(inv_rms_ptr + row, inv_rms)
            dot_mean = _fdiv_rn(dot_sum, n_cols_f32)
            inv_rms3 = _fmul_rn(_fmul_rn(inv_rms, inv_rms), inv_rms)
            scale_x = _fmul_rn(inv_rms3, dot_mean)
            dx = _fsub_rn(_fmul_rn(u, inv_rms), _fmul_rn(x, scale_x))
            tl.store(row_dx + lane, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        else:
            sq_acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            dot_acc = tl.full([CHUNK_W], -0.0, dtype=tl.float32)
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(row_dy + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    u = _fmul_rn(dy, w)
                else:
                    u = dy
                sq_acc = _fadd_rn(sq_acc, tl.where(mask, _fmul_rn(x, x), -0.0))
                dot_acc = _fadd_rn(dot_acc, tl.where(mask, _fmul_rn(u, x), -0.0))
            sq_sum = tl.reduce(sq_acc, axis=0, combine_fn=_fadd_rn)
            dot_sum = tl.reduce(dot_acc, axis=0, combine_fn=_fadd_rn)
            mean_sq = _fdiv_rn(sq_sum, n_cols_f32)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            tl.store(inv_rms_ptr + row, inv_rms)
            dot_mean = _fdiv_rn(dot_sum, n_cols_f32)
            inv_rms3 = _fmul_rn(_fmul_rn(inv_rms, inv_rms), inv_rms)
            scale_x = _fmul_rn(inv_rms3, dot_mean)
            for c in range(N_CHUNKS):
                offs = c * CHUNK_W + lane
                mask = offs < n_cols
                x = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(row_dy + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    u = _fmul_rn(dy, w)
                else:
                    u = dy
                dx = _fsub_rn(_fmul_rn(u, inv_rms), _fmul_rn(x, scale_x))
                tl.store(row_dx + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_rn_kernel(
        gu_ptr,
        out_ptr,
        stride_gum,
        stride_om,
        d_half,
        BLOCK_I: tl.constexpr,
    ):
        """Layer-2 `.rn` SwiGLU (`(g * (1 / (1 + exp(-g)))) * u`) across `sm_80..sm_100`."""
        z64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        offs = blk * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        mask = offs < d_half
        row_gu = gu_ptr + row * (stride_gum + z64)
        g = tl.load(row_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row_gu + d_half + offs, mask=mask, other=0.0).to(tl.float32)
        sig = _fdiv_rn(1.0, _fadd_rn(1.0, _exp_f32(-g)))
        act = _fmul_rn(_fmul_rn(g, sig), u)
        tl.store(out_ptr + row * (stride_om + z64) + offs, act.to(out_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. `c_direct` Fast Dispatch, Public Operators & Autograd RMSNorm / SwiGLU
# ==============================================================================

_RED_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


def _launch_rmsnorm_cuda(
    x_in: torch.Tensor,
    w_1d: torch.Tensor | None,
    out_buf: torch.Tensor,
    b0: int,
    b1: int,
    sxb0: int,
    sxb1: int,
    so: int,
    D: int,
    eps_val: float,
) -> None:
    chunk_w, nw, n_chunks = _rmsnorm_chunk_params(D)
    n_exact = bool(D == n_chunks * chunk_w)
    has_w = w_1d is not None
    w_arg = w_1d if has_w else x_in
    assert w_arg is not None
    dev_idx = x_in.device.index if x_in.device.index is not None else torch.cuda.current_device()
    stream_id = _get_raw_stream(dev_idx)
    aligned = ((x_in.data_ptr() | w_arg.data_ptr() | out_buf.data_ptr()) & 15) == 0
    ck_key = (
        "rmsnorm",
        dev_idx,
        x_in.dtype,
        w_arg.dtype,
        out_buf.dtype,
        _int_spec(sxb0),
        _int_spec(sxb1),
        _int_spec(so),
        _int_spec(b1),
        _int_spec(D),
        chunk_w,
        n_chunks,
        has_w,
        n_exact,
        nw,
    )
    args_tuple = (x_in, w_arg, out_buf, sxb0, sxb1, so, b1, D, eps_val, chunk_w, n_chunks, has_w, n_exact)
    if _try_fast_launch(_RED_CK_CACHE, ck_key, b0, b1, 1, stream_id, aligned, args_tuple):
        return

    ck = _rmsnorm_kernel[(b0, b1)](
        x_in,
        w_arg,
        out_buf,
        sxb0,
        sxb1,
        so,
        b1,
        D,
        eps_val,
        CHUNK_W=chunk_w,
        N_CHUNKS=n_chunks,
        HAS_WEIGHT=has_w,
        N_EXACT=n_exact,
        num_warps=nw,
    )
    _cache_fast_launcher(_RED_CK_CACHE, ck_key, ck, _is_stream_capturing(), aligned=aligned)


def _rmsnorm_forward_2d(x_2d: torch.Tensor, w_1d: torch.Tensor | None, eps_val: float) -> torch.Tensor:
    B, D = x_2d.shape
    if not x_2d.is_cuda or not HAS_TRITON:
        return _cpu_canonical_rmsnorm(x_2d, w_1d, eps_val)
    out_2d = torch.empty((B, D), dtype=x_2d.dtype, device=x_2d.device)
    if B == 0 or D == 0:
        return out_2d
    _launch_rmsnorm_cuda(x_2d, w_1d, out_2d, B, 1, x_2d.stride(0), 0, out_2d.stride(0), D, eps_val)
    return out_2d


class _BatchInvariantRMSNormFn(torch.autograd.Function):
    """Autograd wrapper for `batch_invariant_rmsnorm` preserving bit-exact batch-invariant `grad_x`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor | None,
        D: int,
        eps_val: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = _as_row_contig_2d(x.detach(), math.prod(orig_shape[:-1]), D)
        w_1d = _as_contig_1d(w.detach(), D) if w is not None else None
        out_2d = _rmsnorm_forward_2d(x_2d, w_1d, eps_val)
        ctx.save_for_backward(x_2d, w_1d)
        ctx.orig_shape = orig_shape
        ctx.w_shape = w.shape if w is not None else None
        ctx.D = D
        ctx.eps_val = eps_val
        return out_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_1d = ctx.saved_tensors
        D = ctx.D
        eps_val = ctx.eps_val
        need_dx = ctx.needs_input_grad[0]
        need_dw = (w_1d is not None) and ctx.needs_input_grad[1]
        dy_2d = grad_output.detach().reshape(x_2d.shape[0], D).contiguous()

        if not x_2d.is_cuda or not HAS_TRITON:
            dx_2d, dw_1d = _cpu_canonical_rmsnorm_backward(
                dy_2d, x_2d, w_1d, eps_val, need_dx, need_dw
            )
        else:
            B = x_2d.shape[0]
            dx_2d = torch.empty_like(x_2d)
            inv_rms = torch.empty((B,), device=x_2d.device, dtype=torch.float32)
            if B > 0 and D > 0:
                chunk_w, nw, n_chunks = _rmsnorm_chunk_params(D)
                _rmsnorm_backward_dx_kernel[(B,)](
                    dy_2d,
                    x_2d,
                    w_1d if w_1d is not None else x_2d,
                    dx_2d,
                    inv_rms,
                    dy_2d.stride(0),
                    x_2d.stride(0),
                    dx_2d.stride(0),
                    D,
                    eps_val,
                    CHUNK_W=chunk_w,
                    N_CHUNKS=n_chunks,
                    HAS_WEIGHT=(w_1d is not None),
                    num_warps=nw,
                )
            if not need_dx:
                dx_2d = None
            dw_1d = None
            if need_dw and w_1d is not None:
                dw_1d = (dy_2d.float() * x_2d.float() * inv_rms[:, None]).sum(dim=0).to(w_1d.dtype)

        grad_x = dx_2d.reshape(ctx.orig_shape) if dx_2d is not None else None
        grad_w = dw_1d.reshape(ctx.w_shape) if (dw_1d is not None and ctx.w_shape is not None) else None
        return grad_x, grad_w, None, None


def _log_or_prob_softmax(
    x: torch.Tensor,
    dim: int = -1,
    half_to_float: bool = False,
    *,
    out_exp: bool = False,
) -> torch.Tensor:
    ndim = x.ndim
    norm_dim = dim if dim >= 0 else ndim + dim
    transposed = norm_dim != ndim - 1
    work = x.movedim(norm_dim, -1).contiguous() if transposed else x.contiguous()
    orig_shape = work.shape
    V = orig_shape[-1]
    x_2d = work.reshape(math.prod(orig_shape[:-1]), V)
    out_dtype = torch.float32 if half_to_float else x.dtype

    if not x.is_cuda or not HAS_TRITON:
        out_2d = _cpu_canonical_log_softmax(x_2d, out_dtype=out_dtype, out_exp=out_exp)
    else:
        B = x_2d.shape[0]
        out_2d = torch.empty((B, V), device=x.device, dtype=out_dtype)
        if B > 0 and V > 0:
            if V <= 32768:
                block_v = triton.next_power_of_2(V)
                nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
                _lsm_single_pass_kernel[(B,)](
                    x_2d,
                    out_2d,
                    x_2d.stride(0),
                    out_2d.stride(0),
                    V,
                    BLOCK_V=block_v,
                    OUT_EXP=out_exp,
                    num_warps=nw,
                )
            else:
                chunk_size = 16384
                n_chunks = (V + chunk_size - 1) // chunk_size
                cc_major, num_sms = _get_dev_meta(x.device)
                # Both paths compute the exact same CHUNK_SIZE=16384, num_warps=16 `.rn` butterfly +
                # sequential `_fadd_rn`/`_fmul_rn` merge (0 bit flips across all B and H100 == B200).
                if cc_major >= 100:
                    split_thresh = (num_sms * 3) // 2
                elif n_chunks <= 8:
                    split_thresh = (num_sms * 7) // 8
                else:
                    split_thresh = (num_sms * 5) // 4
                if B < split_thresh:
                    m_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                    l_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                    cpc = 2 if n_chunks >= 8 else 1
                    n_blks = (n_chunks + cpc - 1) // cpc
                    _lsm_chunk_stats_kernel[(B, n_blks)](
                        x_2d,
                        m_buf,
                        l_buf,
                        x_2d.stride(0),
                        V,
                        N_CHUNKS=n_chunks,
                        CHUNK_SIZE=chunk_size,
                        CHUNKS_PER_CTA=cpc,
                        num_warps=16,
                    )
                    _lsm_merge_write_kernel[(B, n_blks)](
                        x_2d,
                        m_buf,
                        l_buf,
                        out_2d,
                        x_2d.stride(0),
                        out_2d.stride(0),
                        V,
                        N_CHUNKS=n_chunks,
                        CHUNK_SIZE=chunk_size,
                        CHUNKS_PER_CTA=cpc,
                        OUT_EXP=out_exp,
                        num_warps=16,
                    )
                else:
                    _lsm_single_cta_kernel[(B,)](
                        x_2d,
                        out_2d,
                        x_2d.stride(0),
                        out_2d.stride(0),
                        V,
                        N_CHUNKS=n_chunks,
                        CHUNK_SIZE=chunk_size,
                        OUT_EXP=out_exp,
                        num_warps=16,
                    )

    out = out_2d.reshape(orig_shape)
    return out.movedim(-1, norm_dim) if transposed else out


def batch_invariant_log_softmax(
    x: torch.Tensor, dim: int = -1, half_to_float: bool = False
) -> torch.Tensor:
    """Batch- and fleet-invariant `log_softmax(x, dim=dim)` with Layer-2 `.rn` butterfly / chunked reduction."""
    return _log_or_prob_softmax(x, dim=dim, half_to_float=half_to_float, out_exp=False)


def batch_invariant_softmax(
    x: torch.Tensor, dim: int = -1, half_to_float: bool = False
) -> torch.Tensor:
    """
    Batch- and fleet-invariant `softmax(x, dim=dim)` computed directly in one writeback
    (`OUT_EXP=True`, zero intermediate `[B, V]` FP32 allocation).
    """
    return _log_or_prob_softmax(x, dim=dim, half_to_float=half_to_float, out_exp=True)


def batch_invariant_mean(
    x: torch.Tensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Batch- and fleet-invariant `torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)`."""
    out_dtype = dtype if dtype is not None else x.dtype
    if dim is None or (not isinstance(dim, int) and len(dim) == 0):
        dims = list(range(x.ndim))
    elif isinstance(dim, int):
        dims = [dim if dim >= 0 else x.ndim + dim]
    else:
        dims = sorted({(d if d >= 0 else x.ndim + d) for d in dim})

    keep_dims = [d for d in range(x.ndim) if d not in dims]
    perm = keep_dims + dims
    work = x.permute(perm).contiguous()
    keep_shape = [x.shape[d] for d in keep_dims]
    V = 1
    for d in dims:
        V *= x.shape[d]
    B = 1
    for s in keep_shape:
        B *= s
    x_2d = work.reshape(B, V)

    if not x.is_cuda or not HAS_TRITON or V == 0:
        out_1d = _cpu_canonical_mean(x_2d, out_dtype=out_dtype)
    else:
        out_1d = torch.empty((B,), device=x.device, dtype=out_dtype)
        if B > 0:
            if V <= 32768:
                block_v = triton.next_power_of_2(V)
                nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
                _mean_single_pass_kernel[(B,)](
                    x_2d, out_1d, x_2d.stride(0), V, BLOCK_V=block_v, num_warps=nw
                )
            else:
                chunk_size = 16384
                n_chunks = (V + chunk_size - 1) // chunk_size
                _mean_chunked_kernel[(B,)](
                    x_2d,
                    out_1d,
                    x_2d.stride(0),
                    V,
                    N_CHUNKS=n_chunks,
                    CHUNK_SIZE=chunk_size,
                    num_warps=16,
                )

    if keepdim:
        full_shape = [1 if d in dims else x.shape[d] for d in range(x.ndim)]
        return out_1d.reshape(full_shape)
    return out_1d.reshape(keep_shape)


def batch_invariant_rmsnorm(
    x: torch.Tensor,
    normalized_shape_or_weight: Sequence[int] | int | torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    """
    Batch- and fleet-invariant `F.rms_norm` unified onto a single `sizePerThread == 1` `.rn`
    canonical tree for ALL `D >= 1`, with `c_direct` fast launch and full autograd support.

    Accepts BOTH standard `F.rms_norm(x, normalized_shape, weight=None, eps=None)` AND
    shorthand `batch_invariant_rmsnorm(x, weight, eps=1e-6)` signatures.
    """
    if isinstance(normalized_shape_or_weight, torch.Tensor):
        w = normalized_shape_or_weight
        eps_val = (
            float(weight)
            if isinstance(weight, (float, int))
            else (1e-6 if eps is None else float(eps))
        )
        norm_shape = (w.shape[0],)
    else:
        norm_shape = (
            (int(normalized_shape_or_weight),)
            if isinstance(normalized_shape_or_weight, int)
            else tuple(int(s) for s in normalized_shape_or_weight)
        )
        w = weight
        eps_val = float(torch.finfo(x.dtype).eps) if eps is None else float(eps)

    D = 1
    for s in norm_shape:
        D *= s

    if torch.is_grad_enabled() and (x.requires_grad or (w is not None and w.requires_grad)):
        return _BatchInvariantRMSNormFn.apply(x, w, D, eps_val)

    w_1d = _as_contig_1d(w, D) if w is not None else None
    orig_shape = x.shape
    if len(norm_shape) == 1:
        if x.ndim == 2 and (D <= 1 or x.stride(1) == 1):
            return _rmsnorm_forward_2d(x, w_1d, eps_val)
        if x.is_cuda and HAS_TRITON and x.ndim == 3 and orig_shape[1] <= 65535 and (D <= 1 or x.stride(2) == 1):
            b0, b1, _ = orig_shape
            out_3d = torch.empty((b0, b1, D), dtype=x.dtype, device=x.device)
            if b0 > 0 and b1 > 0 and D > 0:
                _launch_rmsnorm_cuda(
                    x, w_1d, out_3d, b0, b1, x.stride(0), x.stride(1), D, D, eps_val
                )
            return out_3d

    n_rows = math.prod(orig_shape[: len(orig_shape) - len(norm_shape)])
    x_2d = _as_row_contig_2d(x, n_rows, D)
    return _rmsnorm_forward_2d(x_2d, w_1d, eps_val).reshape(orig_shape)


def batch_invariant_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batch- and fleet-invariant fused residual-add + RMSNorm (`(normed_out, updated_residual)`).

    Computes `updated_residual = cast_to_residual_dtype(_fadd_rn(x, residual))` and normalizes
    `updated_residual.float()` via the unified `sizePerThread == 1` `CHUNK_W` `.rn` tree
    (`CPU == H100 == B200` to 0 ULP), with `c_direct` zero-overhead launch, optional zero-alloc
    in-place `out` / `residual_out` buffers (`out=x, residual_out=residual`), and differentiable
    autograd fallback when `requires_grad=True`.
    """
    assert x.shape == residual.shape, f"Shape mismatch: x={tuple(x.shape)} vs residual={tuple(residual.shape)}"
    orig_shape = x.shape
    D = orig_shape[-1]
    eps_val = float(eps)

    if torch.is_grad_enabled() and (
        x.requires_grad
        or residual.requires_grad
        or (weight is not None and weight.requires_grad)
    ):
        updated_residual = (x.to(torch.float32) + residual.to(torch.float32)).to(residual.dtype)
        h_for_norm = updated_residual if updated_residual.dtype == x.dtype else updated_residual.to(x.dtype)
        normed_out = batch_invariant_rmsnorm(h_for_norm, (D,), weight, eps_val)
        return normed_out, updated_residual

    is_2d_row_contig = (
        x.ndim == 2
        and (D <= 1 or (x.stride(1) == 1 and residual.stride(1) == 1))
    )
    if is_2d_row_contig:
        x_2d = x
        r_2d = residual
    else:
        n_rows = math.prod(orig_shape[:-1])
        x_2d = _as_row_contig_2d(x, n_rows, D)
        r_2d = _as_row_contig_2d(residual, n_rows, D)
    w_1d = _as_contig_1d(weight, D) if weight is not None else None

    if not x.is_cuda or not HAS_TRITON:
        out_2d, res_out_2d = _cpu_canonical_fused_add_rmsnorm(x_2d, r_2d, w_1d, eps_val)
        res_pair = (out_2d, res_out_2d) if is_2d_row_contig else (out_2d.reshape(orig_shape), res_out_2d.reshape(orig_shape))
        if residual_out is not None:
            residual_out.copy_(res_pair[1])
        if out is not None:
            out.copy_(res_pair[0])
        return (out if out is not None else res_pair[0]), (residual_out if residual_out is not None else res_pair[1])

    B = x_2d.shape[0]
    use_in_out = (
        out is not None
        and out.shape == orig_shape
        and out.dtype == x_2d.dtype
        and out.device == x_2d.device
        and out.is_contiguous()
    )
    use_in_res = (
        residual_out is not None
        and residual_out.shape == orig_shape
        and residual_out.dtype == r_2d.dtype
        and residual_out.device == r_2d.device
        and residual_out.is_contiguous()
    )
    if use_in_out:
        assert out is not None
        out_2d = out if out.ndim == 2 else out.view(B, D)
    else:
        out_2d = torch.empty((B, D), dtype=x_2d.dtype, device=x_2d.device)
    if use_in_res:
        assert residual_out is not None
        res_out_2d = residual_out if residual_out.ndim == 2 else residual_out.view(B, D)
    else:
        res_out_2d = torch.empty((B, D), dtype=r_2d.dtype, device=r_2d.device)
    if B > 0 and D > 0:
        chunk_w, nw, n_chunks = _rmsnorm_chunk_params(D)
        n_exact = bool(D == n_chunks * chunk_w)
        has_w = w_1d is not None
        w_arg = w_1d if has_w else x_2d
        assert w_arg is not None
        sx = x_2d.stride(0)
        sr = r_2d.stride(0)
        so = out_2d.stride(0)
        sro = res_out_2d.stride(0)
        dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
        stream_id = _get_raw_stream(dev_idx)
        aligned = (
            (
                x_2d.data_ptr()
                | r_2d.data_ptr()
                | w_arg.data_ptr()
                | out_2d.data_ptr()
                | res_out_2d.data_ptr()
            )
            & 15
        ) == 0
        ck_key = (
            "fused_add_rmsnorm",
            dev_idx,
            x_2d.dtype,
            r_2d.dtype,
            w_arg.dtype,
            out_2d.dtype,
            res_out_2d.dtype,
            _int_spec(sx),
            _int_spec(sr),
            _int_spec(so),
            _int_spec(sro),
            _int_spec(D),
            chunk_w,
            n_chunks,
            has_w,
            n_exact,
            nw,
        )
        args_tuple = (
            x_2d,
            r_2d,
            w_arg,
            out_2d,
            res_out_2d,
            sx,
            sr,
            so,
            sro,
            D,
            eps_val,
            chunk_w,
            n_chunks,
            has_w,
            n_exact,
        )
        if not _try_fast_launch(_RED_CK_CACHE, ck_key, B, 1, 1, stream_id, aligned, args_tuple):
            ck = _fused_add_rmsnorm_kernel[(B,)](
                x_2d,
                r_2d,
                w_arg,
                out_2d,
                res_out_2d,
                sx,
                sr,
                so,
                sro,
                D,
                eps_val,
                CHUNK_W=chunk_w,
                N_CHUNKS=n_chunks,
                HAS_WEIGHT=has_w,
                N_EXACT=n_exact,
                num_warps=nw,
            )
            _cache_fast_launcher(_RED_CK_CACHE, ck_key, ck, _is_stream_capturing(), aligned=aligned)

    ret_o = out if use_in_out else (out_2d if is_2d_row_contig else out_2d.reshape(orig_shape))
    ret_r = residual_out if use_in_res else (res_out_2d if is_2d_row_contig else res_out_2d.reshape(orig_shape))
    assert ret_o is not None and ret_r is not None
    return ret_o, ret_r


def batch_invariant_fused_qk_rmsnorm(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single-launch canonical `.rn` per-head Q+K RMSNorm over packed `qkv` (`[..., >= q_size + kv_size]`).

    Returns contiguous `(q_out, k_out)` of shapes `(*qkv.shape[:-1], q_size)` and
    `(*qkv.shape[:-1], kv_size)` matching two separate `batch_invariant_rmsnorm` calls to 0 bits.
    """
    head_dim = int(q_weight.numel())
    q_sz = int(q_size)
    kv_sz = int(kv_size)
    assert k_weight.numel() == head_dim, f"k_weight={k_weight.numel()} != q_weight={head_dim}"
    assert head_dim > 0 and q_sz % head_dim == 0 and kv_sz % head_dim == 0
    assert qkv.shape[-1] >= q_sz + kv_sz
    eps_val = float(eps)
    prefix = qkv.shape[:-1]
    h_q = q_sz // head_dim
    h_kv = kv_sz // head_dim

    if (
        not qkv.is_cuda
        or not HAS_TRITON
        or (h_q + h_kv) > 65535
        or (torch.is_grad_enabled() and (qkv.requires_grad or q_weight.requires_grad or k_weight.requires_grad))
    ):
        q_raw = qkv[..., :q_sz].reshape(*prefix, h_q, head_dim)
        k_raw = qkv[..., q_sz : q_sz + kv_sz].reshape(*prefix, h_kv, head_dim)
        q_normed = batch_invariant_rmsnorm(q_raw, (head_dim,), q_weight, eps_val).reshape(*prefix, q_sz)
        k_normed = batch_invariant_rmsnorm(k_raw, (head_dim,), k_weight, eps_val).reshape(*prefix, kv_sz)
        return q_normed.contiguous(), k_normed.contiguous()

    n_rows = math.prod(prefix)
    total_cols = qkv.shape[-1]
    qkv_2d = _as_row_contig_2d(qkv, n_rows, total_cols)
    qw_1d = _as_contig_1d(q_weight, head_dim)
    kw_1d = _as_contig_1d(k_weight, head_dim)
    q_out_2d = torch.empty((n_rows, q_sz), dtype=qkv.dtype, device=qkv.device)
    k_out_2d = torch.empty((n_rows, kv_sz), dtype=qkv.dtype, device=qkv.device)

    if n_rows > 0 and (h_q + h_kv) > 0:
        chunk_w, nw, n_chunks = _rmsnorm_chunk_params(head_dim)
        n_exact = bool(head_dim == n_chunks * chunk_w)
        sqkv = qkv_2d.stride(0)
        dev_idx = qkv_2d.device.index if qkv_2d.device.index is not None else torch.cuda.current_device()
        stream_id = _get_raw_stream(dev_idx)
        aligned = (
            (
                qkv_2d.data_ptr()
                | qw_1d.data_ptr()
                | kw_1d.data_ptr()
                | q_out_2d.data_ptr()
                | k_out_2d.data_ptr()
            )
            & 15
        ) == 0
        ck_key = (
            "fused_qk_rmsnorm",
            dev_idx,
            qkv_2d.dtype,
            qw_1d.dtype,
            kw_1d.dtype,
            _int_spec(sqkv),
            _int_spec(head_dim),
            h_q,
            h_kv,
            chunk_w,
            n_chunks,
            n_exact,
            nw,
        )
        args_tuple = (
            qkv_2d,
            qw_1d,
            kw_1d,
            q_out_2d,
            k_out_2d,
            sqkv,
            head_dim,
            eps_val,
            h_q,
            h_kv,
            chunk_w,
            n_chunks,
            n_exact,
        )
        if not _try_fast_launch(_RED_CK_CACHE, ck_key, n_rows, h_q + h_kv, 1, stream_id, aligned, args_tuple):
            ck = _fused_qk_rmsnorm_kernel[(n_rows, h_q + h_kv)](
                qkv_2d,
                qw_1d,
                kw_1d,
                q_out_2d,
                k_out_2d,
                sqkv,
                head_dim,
                eps_val,
                H_Q=h_q,
                H_KV=h_kv,
                CHUNK_W=chunk_w,
                N_CHUNKS=n_chunks,
                N_EXACT=n_exact,
                num_warps=nw,
            )
            _cache_fast_launcher(_RED_CK_CACHE, ck_key, ck, _is_stream_capturing(), aligned=aligned)

    if len(prefix) == 1:
        return q_out_2d, k_out_2d
    return q_out_2d.view(*prefix, q_sz), k_out_2d.view(*prefix, kv_sz)


def _swiglu_forward_2d(
    gu_2d: torch.Tensor,
    target_dtype: torch.dtype,
    out_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    B, two_d = gu_2d.shape
    d_half = two_d // 2
    if not gu_2d.is_cuda or not HAS_TRITON:
        res = _cpu_canonical_swiglu(gu_2d, target_dtype)
        if out_2d is not None:
            out_2d.copy_(res)
            return out_2d
        return res

    if out_2d is None:
        out_2d = torch.empty((B, d_half), dtype=target_dtype, device=gu_2d.device)
    if B == 0 or d_half == 0:
        return out_2d

    block_i = 1024 if d_half >= 1024 else _next_pow2(d_half, min_val=16)
    g1 = (d_half + block_i - 1) // block_i
    sgu = gu_2d.stride(0)
    so = out_2d.stride(0)
    dev_idx = gu_2d.device.index if gu_2d.device.index is not None else torch.cuda.current_device()
    stream_id = _get_raw_stream(dev_idx)
    aligned = ((gu_2d.data_ptr() | out_2d.data_ptr()) & 15) == 0
    ck_key = (
        "swiglu",
        dev_idx,
        gu_2d.dtype,
        out_2d.dtype,
        _int_spec(sgu),
        _int_spec(so),
        _int_spec(d_half),
        block_i,
    )
    args_tuple = (gu_2d, out_2d, sgu, so, d_half, block_i)
    if not _try_fast_launch(_RED_CK_CACHE, ck_key, B, g1, 1, stream_id, aligned, args_tuple):
        ck = _swiglu_rn_kernel[(B, g1)](
            gu_2d,
            out_2d,
            sgu,
            so,
            d_half,
            BLOCK_I=block_i,
            num_warps=4,
        )
        _cache_fast_launcher(_RED_CK_CACHE, ck_key, ck, _is_stream_capturing(), aligned=aligned)
    return out_2d


class _BatchInvariantSwiGLUFn(torch.autograd.Function):
    """Autograd wrapper for `batch_invariant_swiglu` preserving 0-bit Layer-2 `.rn` forward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        two_d = orig_shape[-1]
        d_half = two_d // 2
        gu_2d = _as_row_contig_2d(x.detach(), math.prod(orig_shape[:-1]), two_d)
        out_2d = _swiglu_forward_2d(gu_2d, target_dtype)
        ctx.save_for_backward(x.detach())
        return out_2d.reshape(*orig_shape[:-1], d_half)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        d_half = gate_up.shape[-1] // 2
        g = gate_up[..., :d_half].float()
        u = gate_up[..., d_half:].float()
        dy = grad_out.detach().float()
        sig = torch.sigmoid(g)
        du = dy * (g * sig)
        dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))
        return torch.cat([dg.to(gate_up.dtype), du.to(gate_up.dtype)], dim=-1), None


def batch_invariant_swiglu(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Batch- and cross-chip fleet-invariant SwiGLU (`silu(x[..., :D]) * x[..., D:]`) using
    Layer-2 `.rn` `libdevice.exp` + `add.rn` + `div.rn` + `mul.rn` (`CPU == H100 == B200`).
    """
    orig_shape = x.shape
    two_d = orig_shape[-1]
    assert two_d % 2 == 0, f"Last dim of SwiGLU input must be even, got {two_d}"
    d_half = two_d // 2
    out_shape = (*orig_shape[:-1], d_half)
    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)

    if torch.is_grad_enabled() and x.requires_grad:
        res = _BatchInvariantSwiGLUFn.apply(x, target_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    n_rows = math.prod(orig_shape[:-1])
    gu_2d = _as_row_contig_2d(x, n_rows, two_d)
    if out is not None:
        if out.is_contiguous() and out.numel() == n_rows * d_half:
            _swiglu_forward_2d(gu_2d, target_dtype, out_2d=out.view(n_rows, d_half))
            return out
        tmp = _swiglu_forward_2d(gu_2d, target_dtype).reshape(out_shape)
        out.copy_(tmp)
        return out
    return _swiglu_forward_2d(gu_2d, target_dtype).reshape(out_shape)


__all__ = [
    "batch_invariant_fused_add_rmsnorm",
    "batch_invariant_fused_qk_rmsnorm",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_rmsnorm",
    "batch_invariant_softmax",
    "batch_invariant_swiglu",
]
