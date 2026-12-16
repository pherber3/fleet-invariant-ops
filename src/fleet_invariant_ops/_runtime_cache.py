"""Shared internal runtime caches, stream-safe workspaces, and pooled async PCIe offload."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._prim_rn import _next_pow2
from .gemm import _get_raw_stream

_DUMMY_F32_CACHE: dict[int, torch.Tensor] = {}
_Q_POS_INT32_CACHE: dict[int, torch.Tensor] = {}
_OFFLOAD_STREAMS: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}


def resolve_cuda_dev_idx(device: torch.device) -> int:
    """Return integer device index for ``device`` (``-1`` for CPU)."""
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


def bfly_row_sum_64(x: torch.Tensor) -> torch.Tensor:
    """Exact CPU pairwise binary-butterfly sum along the last axis (`(2i, 2i+1)` per level)."""
    cur = x
    while cur.shape[-1] > 1:
        cur = cur[..., 0::2] + cur[..., 1::2]
    return cur[..., 0]


def get_dummy_f32(dev_idx: int, device: torch.device, capturing: bool) -> torch.Tensor:
    """Return a 1-element `float32` placeholder tensor on `device` without mutating caches during capture."""
    buf = _DUMMY_F32_CACHE.get(dev_idx)
    if buf is None:
        buf = torch.empty((1,), dtype=torch.float32, device=device)
        if not capturing:
            _DUMMY_F32_CACHE[dev_idx] = buf
    return buf


def get_q_pos_int32_slice(
    device: torch.device,
    start: int,
    end: int,
    *,
    capturing: bool = False,
) -> torch.Tensor:
    """Return a contiguous `int32` range `[start, end)` from a grow-only per-device buffer."""
    if end <= start:
        return torch.empty((0,), dtype=torch.int32, device=device)
    dev_idx = resolve_cuda_dev_idx(device)
    buf = _Q_POS_INT32_CACHE.get(dev_idx)
    if buf is None or end > int(buf.shape[0]):
        if capturing:
            return torch.arange(start, end, dtype=torch.int32, device=device)
        cap = _next_pow2(max(end, 4096), min_val=4096)
        buf = torch.arange(0, cap, dtype=torch.int32, device=device)
        _Q_POS_INT32_CACHE[dev_idx] = buf
    return buf[start:end]


def get_stream_f32_workspace(
    cache: dict[tuple[int, int], torch.Tensor],
    device: torch.device,
    total_elems: int,
    *,
    capturing: bool = False,
) -> torch.Tensor:
    """Return a contiguous 1D `float32` slice of length `total_elems` keyed by `(dev_idx, raw_stream)`."""
    needed = max(total_elems, 1)
    if capturing or device.type != "cuda":
        return torch.empty((needed,), dtype=torch.float32, device=device)
    dev_idx = resolve_cuda_dev_idx(device)
    key = (dev_idx, _get_raw_stream(dev_idx))
    buf = cache.get(key)
    if buf is None or int(buf.numel()) < needed:
        buf = torch.empty((needed,), dtype=torch.float32, device=device)
        cache[key] = buf
    return buf[:needed]


def get_offload_streams(dev_idx: int) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    """Return dedicated `(d2h_stream, h2d_stream)` pair for `dev_idx`."""
    pair = _OFFLOAD_STREAMS.get(dev_idx)
    if pair is None:
        with torch.cuda.device(dev_idx):
            pair = (torch.cuda.Stream(), torch.cuda.Stream())
        _OFFLOAD_STREAMS[dev_idx] = pair
    return pair


class PinnedHostOffloadPool:
    """
    Key-indexed reusable pinned-DRAM host buffer pool with dual-stream (`d2h_stream`, `h2d_stream`)
    async DMA and bidirectional `record_stream` caching-allocator lifetime safety.
    """

    def __init__(self) -> None:
        self._pool: dict[int | str, list[torch.Tensor]] = {}

    def _get_host_buffers(self, key: int | str, tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        cached = self._pool.get(key)
        if (
            cached is not None
            and len(cached) == len(tensors)
            and all(h.shape == t.shape and h.dtype == t.dtype for h, t in zip(cached, tensors, strict=True))
        ):
            return cached
        fresh = [torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True) for t in tensors]
        self._pool[key] = fresh
        return fresh

    def async_offload(
        self,
        key: int | str,
        tensors: Sequence[torch.Tensor],
    ) -> tuple[list[torch.Tensor], torch.cuda.Event, torch.device]:
        """Asynchronously D2H-copy `tensors` into reusable pinned host buffers for `key`."""
        dev = tensors[0].device
        dev_idx = resolve_cuda_dev_idx(dev)
        d2h_stream, _ = get_offload_streams(dev_idx)
        cur_stream = torch.cuda.current_stream(dev)
        d2h_stream.wait_stream(cur_stream)
        host_bufs = self._get_host_buffers(key, tensors)
        with torch.cuda.stream(d2h_stream):
            for h_buf, g_ten in zip(host_bufs, tensors, strict=True):
                g_ten.record_stream(d2h_stream)
                h_buf.copy_(g_ten, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(d2h_stream)
        return host_bufs, ev, dev

    @staticmethod
    def async_restore(
        host_bufs: Sequence[torch.Tensor],
        done_ev: torch.cuda.Event,
        device: torch.device,
    ) -> list[torch.Tensor]:
        """Asynchronously H2D-restore `host_bufs` onto `device` via dedicated `h2d_stream`."""
        dev_idx = resolve_cuda_dev_idx(device)
        _, h2d_stream = get_offload_streams(dev_idx)
        cur_stream = torch.cuda.current_stream(device)
        h2d_stream.wait_event(done_ev)
        with torch.cuda.stream(h2d_stream):
            gpu_tensors = [h.to(device=device, non_blocking=True) for h in host_bufs]
        cur_stream.wait_stream(h2d_stream)
        for g_ten in gpu_tensors:
            g_ten.record_stream(cur_stream)
        return gpu_tensors

    def clear_pool(self) -> None:
        self._pool.clear()
