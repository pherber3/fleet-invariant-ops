"""
Public Batch- & Fleet-Invariant Operators & `torch.library` Mode API (`ops.py`).

Provides:
  - Public operators: `batch_invariant_mm`, `batch_invariant_bmm`, `batch_invariant_addmm`,
    `batch_invariant_linear`, `batch_invariant_log_softmax`, `batch_invariant_softmax`,
    `batch_invariant_mean`, `batch_invariant_rmsnorm`, `batch_invariant_fused_add_rmsnorm`,
    `batch_invariant_swiglu`.
  - 100% drop-in `thinking-machines-lab/batch_invariant_ops` `torch.library` mode API:
    `set_batch_invariant_mode`, `enable_batch_invariant_mode`, `disable_batch_invariant_mode`,
    `is_batch_invariant_mode_enabled` (preserving native PyTorch autograd and `.out` overloads
    across `F.linear`, `torch.mm`, `torch.addmm`, `torch.bmm`, `F.log_softmax`, `F.softmax`,
    `torch.mean`, and `F.rms_norm`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from .gemm import (
    HAS_HOST_TMA,
    HAS_TRITON,
    _cpu_canonical_gemm,
    _gpu_canonical_bmm,
    _unified_gemm_dispatch,
    discover_silicon_atom_cosets,
    init_fleet_invariant_ops,
)
from .reductions import (
    batch_invariant_fused_add_rmsnorm,
    batch_invariant_log_softmax,
    batch_invariant_mean,
    batch_invariant_rmsnorm,
    batch_invariant_softmax,
    batch_invariant_swiglu,
)
from .slab_plan import (
    CANONICAL_BK,
    build_coset_schedule,
    canonical_slab_plan,
    filter_coset_configs,
    make_adversarial_probe_tensors,
)

# ==============================================================================
# 1. Public Matrix Multiplication & Linear Operators
# ==============================================================================


def batch_invariant_mm(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Batch- and fleet-invariant matrix multiplication `a @ b (+ bias)` (`b: [K, N]`)."""
    return _unified_gemm_dispatch(a, b, b_transposed=False, bias=bias)


def batch_invariant_bmm(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Batch- and fleet-invariant batched matrix multiplication `[B, M, K] @ [B, K, N]`.

    Each batch slice `i` executes the identical `(K, N)` canonical slab plan independently,
    ensuring bit-exact invariance across `B` (both forward and native PyTorch backward).
    """
    assert b1.ndim == 3 and b2.ndim == 3, f"expected 3D tensors, got {b1.ndim}D and {b2.ndim}D"
    B, M, K = b1.shape
    B2, K2, N = b2.shape
    assert B == B2 and K == K2, f"incompatible bmm shapes {tuple(b1.shape)} vs {tuple(b2.shape)}"
    if b1.is_cuda and HAS_TRITON and b1.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return _gpu_canonical_bmm(b1, b2)
    out = torch.empty((B, M, N), device=b1.device, dtype=b1.dtype)
    for i in range(B):
        _unified_gemm_dispatch(b1[i], b2[i], b_transposed=False, out=out[i])
    return out


def batch_invariant_addmm(
    bias: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1,
    alpha: float = 1,
) -> torch.Tensor:
    """Batch- and fleet-invariant `beta * bias + alpha * (mat1 @ mat2)`."""
    a_val = float(alpha)
    b_val = float(beta)
    if a_val == 1.0 and b_val == 1.0:
        return _unified_gemm_dispatch(mat1, mat2, b_transposed=False, bias=bias)
    if not mat1.is_cuda or not HAS_TRITON or mat1.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        b_trans = False
        m2 = mat2
        if not m2.is_contiguous() and m2.ndim == 2 and m2.t().is_contiguous():
            m2 = m2.t()
            b_trans = True
        return _cpu_canonical_gemm(mat1, m2, b_transposed=b_trans, bias=bias, alpha=a_val, beta=b_val)
    mm_out = _unified_gemm_dispatch(mat1, mat2, b_transposed=False, bias=None).to(torch.float32)
    if a_val != 1.0:
        mm_out = mm_out * a_val
    b_f32 = bias.to(torch.float32)
    if b_val != 1.0:
        b_f32 = b_f32 * b_val
    return (mm_out + b_f32).to(mat1.dtype)


def _mm_out(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    return _unified_gemm_dispatch(a, b, b_transposed=False, out=out)


def _addmm_out(
    bias: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1,
    alpha: float = 1,
    out: torch.Tensor,
) -> torch.Tensor:
    if float(alpha) == 1.0 and float(beta) == 1.0:
        return _unified_gemm_dispatch(mat1, mat2, b_transposed=False, bias=bias, out=out)
    res = batch_invariant_addmm(bias, mat1, mat2, beta=beta, alpha=alpha)
    out.copy_(res)
    return out


def _bmm_out(b1: torch.Tensor, b2: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    res = batch_invariant_bmm(b1, b2)
    out.copy_(res)
    return out


class _BatchInvariantLinearFn(torch.autograd.Function):
    """Autograd wrapper when `batch_invariant_linear` is called directly outside mode with `requires_grad=True`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        N = weight.shape[0]
        x_2d = x.detach().reshape(math.prod(orig_shape[:-1]), K).contiguous()
        w_c = weight.detach().contiguous()
        b_c = bias.detach().contiguous() if bias is not None else None
        out_2d = _unified_gemm_dispatch(x_2d, w_c, b_transposed=True, bias=b_c)
        ctx.save_for_backward(x_2d, w_c)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        return out_2d.reshape(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_c = ctx.saved_tensors
        N = w_c.shape[0]
        dy_2d = grad_output.detach().reshape(math.prod(ctx.orig_shape[:-1]), N).contiguous()
        grad_x = (
            _unified_gemm_dispatch(dy_2d, w_c, b_transposed=False).reshape(ctx.orig_shape)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_w = (
            _unified_gemm_dispatch(dy_2d.t(), x_2d, b_transposed=False)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_b = (
            dy_2d.float().sum(dim=0).to(grad_output.dtype)
            if (ctx.has_bias and ctx.needs_input_grad[2])
            else None
        )
        return grad_x, grad_w, grad_b


def batch_invariant_linear(
    input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Batch- and fleet-invariant `F.linear(input, weight, bias)` supporting arbitrary ND activations & autograd."""
    if is_batch_invariant_mode_enabled():
        return F.linear(input, weight, bias)
    if torch.is_grad_enabled() and (
        input.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return _BatchInvariantLinearFn.apply(input, weight, bias)
    orig_shape = input.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = input.reshape(math.prod(orig_shape[:-1]), K).contiguous()
    w_contig = weight.contiguous()
    b_contig = bias.contiguous() if bias is not None else None
    out_2d = _unified_gemm_dispatch(x_2d, w_contig, b_transposed=True, bias=b_contig)
    return out_2d.reshape(*orig_shape[:-1], N)


# ==============================================================================
# 2. Drop-In TML `torch.library` Mode API (`set_batch_invariant_mode`)
# ==============================================================================

_MODE_LOCK = threading.RLock()
_MODE_ENABLED: bool = False
_ATEN_LIB: torch.library.Library | None = None


def _lib_impl(lib: torch.library.Library, op_name: str, fn: Any, dispatch_key: str) -> None:
    """Register `lib.impl` cleanly across PyTorch < 2.12 and >= 2.12 (`allow_override=True`)."""
    try:
        lib.impl(op_name, fn, dispatch_key, allow_override=True)
    except TypeError:
        lib.impl(op_name, fn, dispatch_key)


def is_batch_invariant_mode_enabled() -> bool:
    """Return True iff batch-invariant `aten` operator overrides are currently active."""
    return _MODE_ENABLED


def enable_batch_invariant_mode() -> None:
    """
    Register batch- and fleet-invariant `aten` kernels globally via `torch.library`.

    Hooks `mm`, `mm.out`, `addmm`, `addmm.out`, `bmm`, `bmm.out`, `_log_softmax`,
    `_softmax`, and `mean.dim` on `CUDA` and `CPU` so PyTorch's native C++ `F.linear`
    decomposition, `torch.compile` `.out` lowering, and full autograd (`loss.backward()`)
    are preserved cleanly. `rms_norm` is hooked on `CompositeImplicitAutograd`.
    """
    global _MODE_ENABLED, _ATEN_LIB
    with _MODE_LOCK:
        if _MODE_ENABLED:
            return
        lib = torch.library.Library("aten", "IMPL")
        ops_table: tuple[tuple[str, Any], ...] = (
            ("mm", batch_invariant_mm),
            ("mm.out", _mm_out),
            ("addmm", batch_invariant_addmm),
            ("addmm.out", _addmm_out),
            ("bmm", batch_invariant_bmm),
            ("bmm.out", _bmm_out),
            ("_log_softmax", batch_invariant_log_softmax),
            ("_softmax", batch_invariant_softmax),
            ("mean.dim", batch_invariant_mean),
        )
        for key in ("CUDA", "CPU"):
            for op_name, fn in ops_table:
                _lib_impl(lib, op_name, fn, key)

        if hasattr(torch.ops.aten, "rms_norm"):
            _lib_impl(lib, "rms_norm", batch_invariant_rmsnorm, "CompositeImplicitAutograd")

        _ATEN_LIB = lib
        _MODE_ENABLED = True


def disable_batch_invariant_mode() -> None:
    """Restore stock PyTorch `aten` implementations."""
    global _MODE_ENABLED, _ATEN_LIB
    with _MODE_LOCK:
        if not _MODE_ENABLED:
            return
        if _ATEN_LIB is not None:
            _ATEN_LIB._destroy()
            _ATEN_LIB = None
        _MODE_ENABLED = False


@contextmanager
def set_batch_invariant_mode(enabled: bool = True) -> Iterator[None]:
    """
    Context manager matching `thinking-machines-lab/batch_invariant_ops.set_batch_invariant_mode`.

    Example:
        >>> from fleet_invariant_ops import set_batch_invariant_mode
        >>> with set_batch_invariant_mode(True):
        ...     y = torch.nn.functional.linear(x, weight, bias)
    """
    prev = is_batch_invariant_mode_enabled()
    if enabled:
        enable_batch_invariant_mode()
    else:
        disable_batch_invariant_mode()
    try:
        yield
    finally:
        if prev:
            enable_batch_invariant_mode()
        else:
            disable_batch_invariant_mode()


__all__ = [
    "CANONICAL_BK",
    "HAS_HOST_TMA",
    "HAS_TRITON",
    "batch_invariant_addmm",
    "batch_invariant_bmm",
    "batch_invariant_fused_add_rmsnorm",
    "batch_invariant_linear",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_mm",
    "batch_invariant_rmsnorm",
    "batch_invariant_softmax",
    "batch_invariant_swiglu",
    "build_coset_schedule",
    "canonical_slab_plan",
    "disable_batch_invariant_mode",
    "discover_silicon_atom_cosets",
    "enable_batch_invariant_mode",
    "filter_coset_configs",
    "init_fleet_invariant_ops",
    "is_batch_invariant_mode_enabled",
    "make_adversarial_probe_tensors",
    "set_batch_invariant_mode",
]
