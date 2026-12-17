"""Shared internal runtime caches, stream-safe workspaces, and pooled async PCIe offload."""

from __future__ import annotations

import weakref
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


def select_dc_chunking(d_c: int, *, max_dc: int = 512) -> tuple[int, int]:
    """Select `(n_chunks, block_dc_chunk)` for latent dim `d_c` so every MMA tile satisfies `N <= 128`."""
    if d_c <= 64:
        return 1, _next_pow2(d_c, min_val=16)
    if d_c <= 128:
        return 1, 128
    if d_c <= max_dc and d_c % 128 == 0:
        return d_c // 128, 128
    if d_c <= 256:
        return 2, 128
    if d_c <= 512:
        return 4, 128
    raise ValueError(f"Unsupported latent dimension d_c={d_c} (max supported: {max_dc})")


def cublas_linear_backward(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    needs_x: bool,
    needs_w: bool,
    needs_bias: bool,
    bias_dtype: torch.dtype | None,
    b_transposed: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Shared unconstrained cuBLAS backward for linear (`Y = X @ W^T + b`) and matmul (`Y = X @ B + b`)."""
    n_out = weight.shape[0] if b_transposed else weight.shape[1]
    k_in = weight.shape[1] if b_transposed else weight.shape[0]
    dy_2d = grad_out.reshape(-1, n_out)
    go_x: torch.Tensor | None = None

    if needs_x:
        go_x = dy_2d if dy_2d.dtype == x.dtype else dy_2d.to(x.dtype)
        w_for_dx = weight if b_transposed else weight.t()
        if w_for_dx.dtype != go_x.dtype:
            w_for_dx = w_for_dx.to(go_x.dtype)
        grad_x = torch.matmul(go_x, w_for_dx).view(x.shape)
    else:
        grad_x = None

    if needs_w:
        if go_x is not None and weight.dtype == x.dtype:
            go_w = go_x
        else:
            go_w = dy_2d if dy_2d.dtype == weight.dtype else dy_2d.to(weight.dtype)
        x_2d = x.reshape(-1, k_in)
        x_for_dw = x_2d if x_2d.dtype == go_w.dtype else x_2d.to(go_w.dtype)
        grad_w = torch.matmul(go_w.t(), x_for_dw) if b_transposed else torch.matmul(x_for_dw.t(), go_w)
    else:
        grad_w = None

    grad_bias = dy_2d.float().sum(dim=0).to(bias_dtype) if needs_bias and bias_dtype is not None else None

    return grad_x, grad_w, grad_bias


class _OffloadSlot:
    """One pinned-DRAM host buffer tuple tracked for H2D-before-D2H reuse safety."""

    __slots__ = ("buffers", "finalizer", "h2d_done_ev", "in_use", "lease_id")

    def __init__(self, buffers: list[torch.Tensor]) -> None:
        self.buffers = buffers
        self.in_use: bool = False
        self.h2d_done_ev: torch.cuda.Event | None = None
        self.finalizer: weakref.finalize | None = None
        self.lease_id: int = 0


def _release_slot_on_gc(slot: _OffloadSlot, lease_id: int) -> None:
    if slot.in_use and slot.lease_id == lease_id:
        slot.in_use = False
        slot.finalizer = None


_INFLIGHT_OFFLOAD_SLOTS: weakref.WeakKeyDictionary[torch.cuda.Event, _OffloadSlot] = weakref.WeakKeyDictionary()


class PinnedHostOffloadPool:
    """
    Key-indexed reusable pinned-DRAM host buffer pool with dual-stream (`d2h_stream`, `h2d_stream`)
    async DMA, bidirectional `record_stream` caching-allocator lifetime safety, and H2D-completion
    event barriers before host buffer reuse.
    """

    def __init__(self) -> None:
        self._pool: dict[int | str, list[_OffloadSlot]] = {}

    def _acquire_slot(
        self,
        key: int | str,
        tensors: Sequence[torch.Tensor],
        d2h_stream: torch.cuda.Stream,
    ) -> _OffloadSlot:
        slots = self._pool.setdefault(key, [])
        for slot in slots:
            if (
                not slot.in_use
                and len(slot.buffers) == len(tensors)
                and all(
                    h.shape == t.shape and h.dtype == t.dtype
                    for h, t in zip(slot.buffers, tensors, strict=True)
                )
            ):
                if slot.h2d_done_ev is not None:
                    d2h_stream.wait_event(slot.h2d_done_ev)
                    slot.h2d_done_ev = None
                slot.in_use = True
                return slot
        # Prune idle mismatched slots whose H2D readback has already completed
        slots[:] = [
            s
            for s in slots
            if s.in_use or (s.h2d_done_ev is not None and not s.h2d_done_ev.query())
        ]
        fresh = [torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True) for t in tensors]
        slot = _OffloadSlot(fresh)
        slot.in_use = True
        slots.append(slot)
        return slot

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
        slot = self._acquire_slot(key, tensors, d2h_stream)
        host_bufs = slot.buffers
        with torch.cuda.stream(d2h_stream):
            for h_buf, g_ten in zip(host_bufs, tensors, strict=True):
                g_ten.record_stream(d2h_stream)
                h_buf.copy_(g_ten, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(d2h_stream)
        slot.lease_id += 1
        _INFLIGHT_OFFLOAD_SLOTS[ev] = slot
        slot.finalizer = weakref.finalize(ev, _release_slot_on_gc, slot, slot.lease_id)
        return host_bufs, ev, dev

    @staticmethod
    def async_restore(
        host_bufs: Sequence[torch.Tensor],
        done_ev: torch.cuda.Event,
        device: torch.device,
        *,
        release: bool = True,
    ) -> list[torch.Tensor]:
        """Asynchronously H2D-restore `host_bufs` onto `device` via dedicated `h2d_stream`."""
        dev_idx = resolve_cuda_dev_idx(device)
        _, h2d_stream = get_offload_streams(dev_idx)
        cur_stream = torch.cuda.current_stream(device)
        h2d_stream.wait_event(done_ev)
        with torch.cuda.stream(h2d_stream):
            gpu_tensors = [h.to(device=device, non_blocking=True) for h in host_bufs]
            h2d_done_ev = torch.cuda.Event()
            h2d_done_ev.record(h2d_stream)
        slot = _INFLIGHT_OFFLOAD_SLOTS.pop(done_ev, None) if release else _INFLIGHT_OFFLOAD_SLOTS.get(done_ev)
        if slot is not None:
            slot.h2d_done_ev = h2d_done_ev
            if release:
                if slot.finalizer is not None:
                    slot.finalizer.detach()
                    slot.finalizer = None
                slot.in_use = False
        cur_stream.wait_stream(h2d_stream)
        for g_ten in gpu_tensors:
            g_ten.record_stream(cur_stream)
        return gpu_tensors

    def clear_pool(self) -> None:
        for slots in self._pool.values():
            for slot in slots:
                if slot.finalizer is not None:
                    slot.finalizer.detach()
                    slot.finalizer = None
                slot.in_use = False
        self._pool.clear()
