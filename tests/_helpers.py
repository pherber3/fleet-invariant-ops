"""Shared test utilities for bit-exactness assertions and device selection."""

from __future__ import annotations

import torch


def bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True iff ``a`` and ``b`` share identical shape, dtype, and IEEE bit patterns."""
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16))
    if a.dtype == torch.float64:
        return torch.equal(a.contiguous().view(torch.uint64), b.contiguous().view(torch.uint64))
    return torch.equal(a.contiguous().view(torch.uint32), b.contiguous().view(torch.uint32))


def bit_flips(a: torch.Tensor, b: torch.Tensor) -> int:
    """Count elementwise raw IEEE bit mismatches between ``a`` and ``b``."""
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype in (torch.bfloat16, torch.float16):
        view_dt = torch.uint16
    elif a.dtype == torch.float64:
        view_dt = torch.int64
    else:
        view_dt = torch.int32
    return int((a.contiguous().view(view_dt) != b.contiguous().view(view_dt)).sum().item())


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute exact FP64 flattened cosine similarity between ``a`` and ``b``."""
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def get_test_device() -> torch.device:
    """Return the current CUDA device when available, else CPU."""
    return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
