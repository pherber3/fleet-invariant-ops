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


def get_test_device() -> torch.device:
    """Return the current CUDA device when available, else CPU."""
    return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
