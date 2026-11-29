"""
Batch- & Fleet-Invariant Reduction Operators (`reductions.py`).

Provides zero-loss, bit-exact row-independent GPU Triton kernels and `.cpu()`-safe
canonical CPU fallbacks for:
  - `batch_invariant_log_softmax` (`BF16`, `FP16`, `FP32`)
  - `batch_invariant_mean` (`BF16`, `FP16`, `FP32`)
  - `batch_invariant_rmsnorm` (`BF16`, `FP16`, `FP32`) with full autograd support via
    `_BatchInvariantRMSNormFn` (strictly row-independent bit-invariant `grad_x`!).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from .gemm import HAS_TRITON, _get_dev_meta

if HAS_TRITON:
    import triton
    import triton.language as tl

    from .gemm import _fadd_rn, _fmul_rn


# ==============================================================================
# 1. Exact Row-Independent `.cpu()`-Safe Canonical CPU Fallbacks
# ==============================================================================

def _cpu_canonical_log_softmax(x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical chunked log_softmax on CPU (non-recursive)."""
    orig_device = x_2d.device
    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    B, V = x_np.shape
    out_np = np.empty((B, V), dtype=np.float32)
    chunk = 16384
    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            m = np.max(row)
            l_sum = np.sum(np.exp(row - m), dtype=np.float32)
            lse = np.float32(m + np.log(l_sum))
        else:
            m_acc = np.float32(-np.inf)
            l_acc = np.float32(0.0)
            for c0 in range(0, V, chunk):
                sl = row[c0:min(c0 + chunk, V)]
                m_c = np.max(sl)
                l_c = np.sum(np.exp(sl - m_c), dtype=np.float32)
                if c0 == 0:
                    m_acc, l_acc = m_c, l_c
                else:
                    m_new = np.maximum(m_acc, m_c)
                    l_acc = np.float32(
                        l_acc * np.exp(m_acc - m_new) + l_c * np.exp(m_c - m_new)
                    )
                    m_acc = m_new
            lse = np.float32(m_acc + np.log(l_acc))
        out_np[r] = row - lse
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=orig_device)


def _cpu_canonical_mean(x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical chunked mean on CPU (non-recursive)."""
    orig_device = x_2d.device
    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    B, V = x_np.shape
    out_np = np.empty((B,), dtype=np.float32)
    chunk = 16384
    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            s = np.sum(row, dtype=np.float32)
        else:
            s = np.float32(-0.0)
            for c0 in range(0, V, chunk):
                s = np.float32(s + np.sum(row[c0:min(c0 + chunk, V)], dtype=np.float32))
        out_np[r] = np.float32(s / np.float32(V))
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=orig_device)


def _cpu_canonical_rmsnorm(
    x_2d: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """Strictly row-independent canonical RMSNorm on CPU (non-recursive)."""
    orig_device = x_2d.device
    orig_dtype = x_2d.dtype
    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = weight.detach().cpu().to(torch.float32).contiguous().numpy() if weight is not None else None
    B, D = x_np.shape
    out_np = np.empty((B, D), dtype=np.float32)
    for r in range(B):
        row = x_np[r]
        sq_sum = np.sum(row * row, dtype=np.float32)
        inv_rms = np.float32(1.0 / math.sqrt(float(sq_sum) / D + eps))
        y = row * inv_rms
        if w_np is not None:
            y = y * w_np
        out_np[r] = y
    return torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)


def _cpu_canonical_rmsnorm_backward(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Strictly row-independent RMSNorm backward on CPU (non-recursive)."""
    orig_device = x_2d.device
    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    dy_np = dy_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = weight.detach().cpu().to(torch.float32).contiguous().numpy() if weight is not None else None
    B, D = x_np.shape
    dx_np = np.empty((B, D), dtype=np.float32) if need_dx else None
    dw_np = np.zeros((D,), dtype=np.float32) if (need_dw and w_np is not None) else None

    for r in range(B):
        row_x = x_np[r]
        row_dy = dy_np[r]
        sq_sum = np.sum(row_x * row_x, dtype=np.float32)
        inv_rms = np.float32(1.0 / math.sqrt(float(sq_sum) / D + eps))
        if dx_np is not None:
            u = row_dy * w_np if w_np is not None else row_dy
            dot = np.float32(np.sum(u * row_x, dtype=np.float32) / np.float32(D))
            dx_np[r] = u * inv_rms - row_x * (inv_rms * inv_rms * inv_rms) * dot
        if dw_np is not None:
            dw_np = np.add(dw_np, row_dy * row_x * inv_rms, dtype=np.float32)

    dx = torch.from_numpy(dx_np).to(dtype=x_2d.dtype, device=orig_device) if dx_np is not None else None
    dw = (
        torch.from_numpy(dw_np).to(dtype=weight.dtype, device=weight.device)
        if (dw_np is not None and weight is not None)
        else None
    )
    return dx, dw


# ==============================================================================
# 2. Triton GPU Reduction Kernels
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _lsm_single_pass_kernel(x_ptr, out_ptr, stride_xm, stride_om, n_cols, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        l_sum = tl.sum(tl.where(mask, tl.exp(x - m), -0.0), axis=0)
        lse = m + tl.log(l_sum)
        tl.store(out_ptr + row * stride_om + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_chunk_stats_kernel(
        x_ptr, m_buf_ptr, l_buf_ptr, stride_xm, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr, CHUNKS_PER_CTA: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        row_base = x_ptr + row * stride_xm
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_base + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
                m_c = tl.max(x, axis=0)
                l_c = tl.sum(tl.where(mask, tl.exp(x - m_c), -0.0), axis=0)
                idx = row * N_CHUNKS + c
                tl.store(m_buf_ptr + idx, m_c)
                tl.store(l_buf_ptr + idx, l_c)

    @triton.jit
    def _lsm_merge_write_kernel(
        x_ptr, m_buf_ptr, l_buf_ptr, out_ptr, stride_xm, stride_om, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr, CHUNKS_PER_CTA: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        m_acc = tl.load(m_buf_ptr + row * N_CHUNKS + 0)
        l_acc = tl.load(l_buf_ptr + row * N_CHUNKS + 0)
        for c in range(1, N_CHUNKS):
            m_c = tl.load(m_buf_ptr + row * N_CHUNKS + c)
            l_c = tl.load(l_buf_ptr + row * N_CHUNKS + c)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(_fmul_rn(l_acc, tl.exp(m_acc - m_new)), _fmul_rn(l_c, tl.exp(m_c - m_new)))
            m_acc = m_new
        lse = m_acc + tl.log(l_acc)
        row_in = x_ptr + row * stride_xm
        row_out = out_ptr + row * stride_om
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(row_out + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_single_cta_kernel(
        x_ptr, out_ptr, stride_xm, stride_om, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * stride_xm
        row_out = out_ptr + row * stride_om
        offs0 = tl.arange(0, CHUNK_SIZE)
        mask0 = offs0 < n_cols
        x0 = tl.load(row_in + offs0, mask=mask0, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
        m_acc = tl.max(x0, axis=0)
        l_acc = tl.sum(tl.where(mask0, tl.exp(x0 - m_acc), -0.0), axis=0)
        for c in range(1, N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
            m_c = tl.max(x, axis=0)
            l_c = tl.sum(tl.where(mask, tl.exp(x - m_c), -0.0), axis=0)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(_fmul_rn(l_acc, tl.exp(m_acc - m_new)), _fmul_rn(l_c, tl.exp(m_c - m_new)))
            m_acc = m_new
        lse = m_acc + tl.log(l_acc)
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_out + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mean_single_pass_kernel(x_ptr, out_ptr, stride_xm, n_cols, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        s = tl.sum(tl.where(mask, x, -0.0), axis=0)
        tl.store(out_ptr + row, (s / n_cols).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _mean_chunked_kernel(x_ptr, out_ptr, stride_xm, n_cols, N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * stride_xm
        acc = tl.full((), -0.0, dtype=tl.float32)
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=-0.0).to(tl.float32)
            acc = _fadd_rn(acc, tl.sum(tl.where(mask, x, -0.0), axis=0))
        tl.store(out_ptr + row, (acc / n_cols).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _rmsnorm_single_pass_kernel(
        x_ptr, w_ptr, out_ptr, stride_xm, stride_om, n_cols, eps,
        BLOCK_V: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        sq_sum = tl.sum(tl.where(mask, x * x, -0.0), axis=0)
        inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
        y = x * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(out_ptr + row * stride_om + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_backward_dx_kernel(
        dy_ptr, x_ptr, w_ptr, dx_ptr, inv_rms_ptr,
        stride_dym, stride_xm, stride_dxm, n_cols, eps,
        BLOCK_V: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dym + offs, mask=mask, other=-0.0).to(tl.float32)
        sq_sum = tl.sum(tl.where(mask, x * x, -0.0), axis=0)
        inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
        tl.store(inv_rms_ptr + row, inv_rms)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            u = dy * w
        else:
            u = dy
        dot_mean = tl.sum(tl.where(mask, u * x, -0.0), axis=0) / n_cols
        dx = u * inv_rms - x * (inv_rms * inv_rms * inv_rms) * dot_mean
        tl.store(dx_ptr + row * stride_dxm + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. Public Batch-Invariant Reduction Operators & Autograd RMSNorm
# ==============================================================================

def _rmsnorm_forward_2d(x_2d: torch.Tensor, w_1d: torch.Tensor | None, eps_val: float) -> torch.Tensor:
    D = x_2d.shape[1]
    if not x_2d.is_cuda or not HAS_TRITON or D > 32768:
        return _cpu_canonical_rmsnorm(x_2d, w_1d, eps_val)
    B = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    if B == 0:
        return out_2d
    block_v = triton.next_power_of_2(D)
    nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
    _rmsnorm_single_pass_kernel[(B,)](
        x_2d, w_1d if w_1d is not None else x_2d, out_2d,
        x_2d.stride(0), out_2d.stride(0), D, eps_val,
        BLOCK_V=block_v, HAS_WEIGHT=(w_1d is not None), num_warps=nw,
    )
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
        x_2d = x.detach().reshape(-1, D).contiguous()
        w_1d = w.detach().reshape(D).contiguous() if w is not None else None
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
        dy_2d = grad_output.detach().reshape(-1, D).contiguous()

        if not x_2d.is_cuda or not HAS_TRITON or D > 32768:
            dx_2d, dw_1d = _cpu_canonical_rmsnorm_backward(dy_2d, x_2d, w_1d, eps_val, need_dx, need_dw)
        else:
            B = x_2d.shape[0]
            dx_2d = torch.empty_like(x_2d)
            inv_rms = torch.empty((B,), device=x_2d.device, dtype=torch.float32)
            if B > 0:
                block_v = triton.next_power_of_2(D)
                nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
                _rmsnorm_backward_dx_kernel[(B,)](
                    dy_2d, x_2d, w_1d if w_1d is not None else x_2d, dx_2d, inv_rms,
                    dy_2d.stride(0), x_2d.stride(0), dx_2d.stride(0), D, eps_val,
                    BLOCK_V=block_v, HAS_WEIGHT=(w_1d is not None), num_warps=nw,
                )
            if not need_dx:
                dx_2d = None
            dw_1d = None
            if need_dw and w_1d is not None:
                dw_1d = (dy_2d.float() * x_2d.float() * inv_rms[:, None]).sum(dim=0).to(w_1d.dtype)

        grad_x = dx_2d.reshape(ctx.orig_shape) if dx_2d is not None else None
        grad_w = dw_1d.reshape(ctx.w_shape) if (dw_1d is not None and ctx.w_shape is not None) else None
        return grad_x, grad_w, None, None


def batch_invariant_log_softmax(
    x: torch.Tensor, dim: int = -1, half_to_float: bool = False
) -> torch.Tensor:
    """Batch- and fleet-invariant `log_softmax(x, dim=dim)` with fixed butterfly / chunked reduction."""
    ndim = x.ndim
    norm_dim = dim if dim >= 0 else ndim + dim
    transposed = norm_dim != ndim - 1
    work = x.movedim(norm_dim, -1).contiguous() if transposed else x.contiguous()
    orig_shape = work.shape
    V = orig_shape[-1]
    x_2d = work.reshape(-1, V)
    out_dtype = torch.float32 if half_to_float else x.dtype

    if not x.is_cuda or not HAS_TRITON:
        out_2d = _cpu_canonical_log_softmax(x_2d, out_dtype=out_dtype)
    else:
        B = x_2d.shape[0]
        out_2d = torch.empty((B, V), device=x.device, dtype=out_dtype)
        if B > 0:
            if V <= 32768:
                block_v = triton.next_power_of_2(V)
                nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
                _lsm_single_pass_kernel[(B,)](x_2d, out_2d, x_2d.stride(0), out_2d.stride(0), V, BLOCK_V=block_v, num_warps=nw)
            else:
                chunk_size = 16384
                n_chunks = (V + chunk_size - 1) // chunk_size
                _, num_sms = _get_dev_meta(x.device)
                if B < 2 * num_sms:
                    m_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                    l_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                    cpc = 2 if n_chunks >= 8 else 1
                    n_blks = (n_chunks + cpc - 1) // cpc
                    _lsm_chunk_stats_kernel[(B, n_blks)](
                        x_2d, m_buf, l_buf, x_2d.stride(0), V,
                        N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, CHUNKS_PER_CTA=cpc, num_warps=16,
                    )
                    _lsm_merge_write_kernel[(B, n_blks)](
                        x_2d, m_buf, l_buf, out_2d, x_2d.stride(0), out_2d.stride(0), V,
                        N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, CHUNKS_PER_CTA=cpc, num_warps=16,
                    )
                else:
                    _lsm_single_cta_kernel[(B,)](
                        x_2d, out_2d, x_2d.stride(0), out_2d.stride(0), V,
                        N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, num_warps=16,
                    )

    out = out_2d.reshape(orig_shape)
    return out.movedim(-1, norm_dim) if transposed else out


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

    if not x.is_cuda or not HAS_TRITON:
        out_1d = _cpu_canonical_mean(x_2d, out_dtype=out_dtype)
    else:
        out_1d = torch.empty((B,), device=x.device, dtype=out_dtype)
        if B > 0:
            if V <= 32768:
                block_v = triton.next_power_of_2(V)
                nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
                _mean_single_pass_kernel[(B,)](x_2d, out_1d, x_2d.stride(0), V, BLOCK_V=block_v, num_warps=nw)
            else:
                chunk_size = 16384
                n_chunks = (V + chunk_size - 1) // chunk_size
                _mean_chunked_kernel[(B,)](
                    x_2d, out_1d, x_2d.stride(0), V, N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, num_warps=16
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
    Batch- and fleet-invariant `F.rms_norm` with full autograd support.

    Accepts BOTH standard `F.rms_norm(x, normalized_shape, weight=None, eps=None)` AND
    shorthand `batch_invariant_rmsnorm(x, weight, eps=1e-6)` signatures.
    """
    if isinstance(normalized_shape_or_weight, torch.Tensor):
        w = normalized_shape_or_weight
        eps_val = float(weight) if isinstance(weight, (float, int)) else (1e-6 if eps is None else float(eps))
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

    orig_shape = x.shape
    x_2d = x.reshape(-1, D).contiguous()
    w_1d = w.reshape(D).contiguous() if w is not None else None
    return _rmsnorm_forward_2d(x_2d, w_1d, eps_val).reshape(orig_shape)


def batch_invariant_softmax(
    x: torch.Tensor, dim: int = -1, half_to_float: bool = False
) -> torch.Tensor:
    """Batch- and fleet-invariant `softmax(x, dim=dim)` via FP32 canonical `log_softmax`."""
    out_dtype = torch.float32 if half_to_float else x.dtype
    lsm_f32 = batch_invariant_log_softmax(x, dim=dim, half_to_float=True)
    return torch.exp(lsm_f32).to(out_dtype)


__all__ = [
    "_BatchInvariantRMSNormFn",
    "_cpu_canonical_log_softmax",
    "_cpu_canonical_mean",
    "_cpu_canonical_rmsnorm",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_rmsnorm",
    "batch_invariant_softmax",
]
