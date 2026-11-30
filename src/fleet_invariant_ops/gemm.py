"""
Batch- & Fleet-Invariant GPU GEMM Kernels & Dispatch (`gemm.py`).

Implements:
  - Import-time silicon MMA atom partitioner (`discover_silicon_atom_cosets`)
  - Atomic-compile Blackwell `sm_100a` `tcgen05_continuous_slabfold.cu` loader
  - All 5 zero-spill GPU GEMM paths (`BF16`, `FP16`, and IEEE `FP32` on CUDA):
      1. Persistent Warp-Specialized Host-TMA `SlabFold-SK1` (`N_SLABS == 1`)
      2. Blackwell `sm_100a` Continuous-TMA `tcgen05.mma` `SlabFold` (`BF16`)
      3. Hopper `sm_90` Single-Loop Continuous `WS=False` TMA `SlabFold`
      4. 2-Stage Pure-TMA Split-K (`N_SLABS >= 2`, stream-ordered workspace)
      5. Single-Launch GPU-Fenced L2-Semaphore `SplitKSerial` (stream-keyed semaphore,
         post-read semaphore release, IEEE FP32 support via `input_precision="ieee"`)
  - Zero-copy transposed 2D view (`b.t()`) recognition for TMA / `tcgen05` TN fast paths
  - CUDAGraph capture-safe `_autotune_cached(...)` helper
  - `.cpu()`-safe row-independent NumPy FP32 canonical CPU fallback
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .slab_plan import (
    CANONICAL_BK,
    canonical_slab_plan,
    filter_coset_configs,
    make_adversarial_probe_tensors,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]
    HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
    HAS_HOST_TMA = True
except Exception:
    TensorDescriptor = None  # type: ignore[assignment]
    HAS_HOST_TMA = False


# ==============================================================================
# 1. Exact Row-Independent CPU Reference Fallback (Non-Recursive, `.cpu()`-Safe)
# ==============================================================================

def _cpu_canonical_gemm(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    b_transposed: bool,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Strictly row-independent canonical slab-folded GEMM on CPU using NumPy FP32 so it
    NEVER re-enters `aten::mm` / `aten::addmm` / `aten::linear` and is 100% bit-invariant
    across all batch sizes `M`.
    """
    orig_dtype = a.dtype
    orig_device = a.device
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    n_slabs, slab_tiles = canonical_slab_plan(K, N, CANONICAL_BK)
    k_tiles = (K + CANONICAL_BK - 1) // CANONICAL_BK

    a_np = a.detach().cpu().to(torch.float32).contiguous().numpy()
    b_np = (
        np.ascontiguousarray(b_raw.detach().cpu().to(torch.float32).contiguous().numpy().T)
        if b_transposed
        else b_raw.detach().cpu().to(torch.float32).contiguous().numpy()
    )
    bias_np = bias.detach().cpu().to(torch.float32).contiguous().numpy() if bias is not None else None
    out_np = np.empty((M, N), dtype=np.float32)

    for m in range(M):
        row_a = a_np[m]
        if K == 0:
            total = np.zeros((N,), dtype=np.float32)
        else:
            total = np.full((N,), -0.0, dtype=np.float32)
            for s in range(n_slabs):
                ki0 = s * slab_tiles
                ki1 = min(ki0 + slab_tiles, k_tiles)
                if ki0 >= k_tiles:
                    break
                slab = np.full((N,), -0.0, dtype=np.float32)
                for ki in range(ki0, ki1):
                    k0 = ki * CANONICAL_BK
                    k1 = min(k0 + CANONICAL_BK, K)
                    tile_dot = np.sum(row_a[k0:k1, None] * b_np[k0:k1, :], axis=0, dtype=np.float32)
                    slab = np.add(slab, tile_dot, dtype=np.float32)
                total = np.add(total, slab, dtype=np.float32)
        if alpha != 1.0:
            total = np.multiply(total, np.float32(alpha), dtype=np.float32)
        if bias_np is not None:
            b_row = bias_np[m] if bias_np.ndim == 2 and bias_np.shape[0] == M else (
                bias_np[0] if bias_np.ndim == 2 else bias_np
            )
            if beta != 1.0:
                b_row = np.multiply(b_row, np.float32(beta), dtype=np.float32)
            total = np.add(total, b_row, dtype=np.float32)
        out_np[m] = total

    res = torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ==============================================================================
# 2. Triton Inline-ASM Primitives & Zero-Spill GPU GEMM Kernels
# ==============================================================================

if HAS_TRITON:
    from ._prim_rn import _fadd_rn as _fadd_rn
    from ._prim_rn import _fmul_rn as _fmul_rn

    @triton.jit
    def _gpu_fence_dep(x):
        return tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.b32 $0, $1;", "=r,r", args=[x],
            dtype=tl.int32, is_pure=False, pack=1,
        )

    @triton.jit
    def _atom_probe_dot_kernel(
        a_ptr, b_ptr, c_ptr,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        acc = tl.dot(a, b, tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32))
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)

    @triton.jit
    def _atom_probe_host_tma_kernel(
        a_desc, b_desc, c_ptr, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        a = a_desc.load([0, 0])
        b = b_desc.load([0, 0])
        acc = tl.dot(a, b, tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32))
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)

    @triton.jit
    def _persistent_tma_slabfold_kernel(
        a_desc, b_desc, c_desc, bias_ptr,
        M, N, K,
        N_SLABS: tl.constexpr,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        FLATTEN: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        EPILOGUE_SUBTILE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
    ):
        start_pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n
        out_dtype = tl.float16 if OUT_IS_FP16 else tl.bfloat16

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=FLATTEN):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            if N_SLABS == 1:
                acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(0, k_tiles, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    if B_TRANSPOSED:
                        b = b_desc.load([offs_bn, offs_k])
                        acc = tl.dot(a, b.T, acc)
                    else:
                        b = b_desc.load([offs_k, offs_bn])
                        acc = tl.dot(a, b, acc)
            else:
                acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for s in range(N_SLABS):
                    ki_start = s * SLAB_TILES
                    ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                    slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                    for ki in tl.range(ki_start, ki_end, warp_specialize=WARP_SPECIALIZE):
                        offs_k = ki * BLOCK_K
                        a = a_desc.load([offs_am, offs_k])
                        if B_TRANSPOSED:
                            b = b_desc.load([offs_bn, offs_k])
                            slab_acc = tl.dot(a, b.T, slab_acc)
                        else:
                            b = b_desc.load([offs_k, offs_bn])
                            slab_acc = tl.dot(a, b, slab_acc)
                    acc = _fadd_rn(acc, slab_acc)

            if HAS_BIAS:
                offs_n = offs_bn + tl.arange(0, BLOCK_N)
                bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, bias[None, :])

            if EPILOGUE_SUBTILE:
                acc_r = tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2))
                acc_r = tl.permute(acc_r, (0, 2, 1))
                acc0, acc1 = tl.split(acc_r)
                c_desc.store([offs_am, offs_bn], acc0.to(out_dtype))
                c_desc.store([offs_am, offs_bn + BLOCK_N // 2], acc1.to(out_dtype))
            else:
                c_desc.store([offs_am, offs_bn], acc.to(out_dtype))

    @triton.jit
    def _persistent_tma_l2_slabfold_kernel(
        a_desc, b_desc, c_desc, scratch_ptr, bias_ptr,
        M, N, K,
        N_SLABS: tl.constexpr,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
    ):
        """
        Single-accumulator `128x256` persistent Host-TMA SlabFold kernel for `N_SLABS >= 2`.
        Stages running FP32 slab totals in a per-CTA coherent L1/L2 scratch slice (`NUM_SMS * 128 KiB`,
        fitting inside L2) so only one `(BLOCK_M, BLOCK_N)` accumulator is live during `wgmma`.
        """
        start_pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n
        out_dtype = tl.float16 if OUT_IS_FP16 else tl.bfloat16
        half_n: tl.constexpr = BLOCK_N // 2
        sub_elems: tl.constexpr = BLOCK_M * half_n
        r_offs = tl.arange(0, BLOCK_M)[:, None] * half_n + tl.arange(0, half_n)[None, :]
        sc0_ptrs = scratch_ptr + start_pid.to(tl.int64) * (2 * sub_elems) + r_offs
        sc1_ptrs = sc0_ptrs + sub_elems

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=False):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m
            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            for s in range(N_SLABS):
                ki_start = s * SLAB_TILES
                ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(ki_start, ki_end, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    if B_TRANSPOSED:
                        b = b_desc.load([offs_bn, offs_k])
                        slab_acc = tl.dot(a, b.T, slab_acc)
                    else:
                        b = b_desc.load([offs_k, offs_bn])
                        slab_acc = tl.dot(a, b, slab_acc)

                s0, s1 = tl.split(tl.permute(tl.reshape(slab_acc, (BLOCK_M, 2, half_n)), (0, 2, 1)))
                if s == 0:
                    tl.store(sc0_ptrs, s0)
                    tl.store(sc1_ptrs, s1)
                elif s < N_SLABS - 1:
                    tl.store(sc0_ptrs, _fadd_rn(tl.load(sc0_ptrs), s0))
                    tl.store(sc1_ptrs, _fadd_rn(tl.load(sc1_ptrs), s1))
                else:
                    o0 = _fadd_rn(tl.load(sc0_ptrs), s0)
                    o1 = _fadd_rn(tl.load(sc1_ptrs), s1)
                    if HAS_BIAS:
                        n0 = offs_bn + tl.arange(0, half_n)
                        b0 = tl.load(bias_ptr + n0, mask=n0 < N, other=0.0).to(tl.float32)
                        o0 = _fadd_rn(o0, b0[None, :])
                        n1 = offs_bn + half_n + tl.arange(0, half_n)
                        b1 = tl.load(bias_ptr + n1, mask=n1 < N, other=0.0).to(tl.float32)
                        o1 = _fadd_rn(o1, b1[None, :])
                    c_desc.store([offs_am, offs_bn], o0.to(out_dtype))
                    c_desc.store([offs_am, offs_bn + half_n], o1.to(out_dtype))

    @triton.jit
    def _cont_tma_ws0_kernel(
        a_desc, b_desc, c_desc, bias_ptr,
        M, N, K,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
    ):
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n
        out_dtype = tl.float16 if OUT_IS_FP16 else tl.bfloat16

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=False):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m
            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
            slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
            for ki in tl.range(0, k_tiles, warp_specialize=WARP_SPECIALIZE):
                offs_k = ki * BLOCK_K
                a = a_desc.load([offs_am, offs_k])
                if B_TRANSPOSED:
                    b = b_desc.load([offs_bn, offs_k])
                    slab_acc = tl.dot(a, b.T, slab_acc)
                else:
                    b = b_desc.load([offs_k, offs_bn])
                    slab_acc = tl.dot(a, b, slab_acc)
                if ((ki + 1) % SLAB_TILES == 0) or (ki == k_tiles - 1):
                    acc = _fadd_rn(acc, slab_acc)
                    slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)

            if HAS_BIAS:
                offs_n = offs_bn + tl.arange(0, BLOCK_N)
                bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, bias[None, :])
            c_desc.store([offs_am, offs_bn], acc.to(out_dtype))

    @triton.jit
    def _tma_splitk_stage1_kernel(
        a_desc, b_desc, ws_desc,
        M, M_pad, N, K,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        s = tl.program_id(1)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_mn % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        offs_am = pid_m * BLOCK_M
        offs_bn = pid_n * BLOCK_N
        ki_start = s * SLAB_TILES
        ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)

        acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for ki in tl.range(ki_start, ki_end, warp_specialize=WARP_SPECIALIZE):
            offs_k = ki * BLOCK_K
            a = a_desc.load([offs_am, offs_k])
            if B_TRANSPOSED:
                b = b_desc.load([offs_bn, offs_k])
                acc = tl.dot(a, b.T, acc)
            else:
                b = b_desc.load([offs_k, offs_bn])
                acc = tl.dot(a, b, acc)
        ws_desc.store([s * M_pad + offs_am, offs_bn], acc)

    @triton.jit
    def _tma_splitk_stage2_reduce_kernel(
        ws_ptr, bias_ptr, c_ptr,
        M, M_pad, N,
        N_SLABS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        m_i64 = M + z64
        n_i64 = N + z64
        m_pad_i64 = M_pad + z64
        total_mn = m_i64 * n_i64
        mask = offs < total_mn
        row = offs // n_i64
        col = offs - row * n_i64
        ws_off = row * n_i64 + col
        slab_stride = m_pad_i64 * n_i64

        acc = tl.load(ws_ptr + ws_off, mask=mask, other=-0.0)
        for s in range(1, N_SLABS):
            acc = _fadd_rn(acc, tl.load(ws_ptr + (s + z64) * slab_stride + ws_off, mask=mask, other=-0.0))
        if HAS_BIAS:
            b = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, b)
        tl.store(c_ptr + offs, acc.to(c_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _compute_slab_ldg(
        a_ptr, b_ptr,
        offs_m, mask_m, offs_bn, offs_k,
        K, stride_am, stride_ak, stride_bk, stride_bn,
        ki_start, ki_end,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        EVICT_B: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        full_k_tiles = K // BLOCK_K
        ki_full_end = tl.minimum(ki_end, full_k_tiles)
        offs_am = offs_m[:, None].to(tl.int64)
        offs_bn_64 = offs_bn[None, :].to(tl.int64)
        k_start_64 = (ki_start + z64) * BLOCK_K
        s_am = stride_am + z64
        s_ak = stride_ak + z64
        s_bk = stride_bk + z64
        s_bn = stride_bn + z64
        a_ptrs = a_ptr + offs_am * s_am + (k_start_64 + offs_k[None, :].to(tl.int64)) * s_ak
        b_ptrs = b_ptr + (k_start_64 + offs_k[:, None].to(tl.int64)) * s_bk + offs_bn_64 * s_bn
        step_a = BLOCK_K * s_ak
        step_b = BLOCK_K * s_bk

        acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for _ in range(ki_start, ki_full_end):
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            if EVICT_B:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                b = tl.load(b_ptrs, eviction_policy="evict_first")
            else:
                b = tl.load(b_ptrs)
            if USE_IEEE_FP32:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += step_a
            b_ptrs += step_b

        if ki_end > full_k_tiles:  # noqa: SIM102 — Triton AST disallows Python `and` on runtime scalars
            if ki_start <= full_k_tiles:
                k_rem = K - full_k_tiles * BLOCK_K
                if k_rem > 0:
                    k_mask = offs_k < k_rem
                    a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                    if USE_IEEE_FP32:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                        acc = tl.dot(a, b, acc, input_precision="ieee")
                    else:
                        acc = tl.dot(a, b, acc)
        return acc

    @triton.jit
    def _splitk_serial_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr, ws_ptr, sem_ptr,
        M, N, K,
        N_SLABS, SLAB_TILES,
        M_bucket, N_bucket, K_bucket, N_SLABS_KEY,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        stride_ws_s, stride_ws_m, stride_ws_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVICT_B: tl.constexpr,
        B_K_CONTIG: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        z64 = tl.zeros((), dtype=tl.int64)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_mn % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_bn = offs_n % N
        offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        if not B_K_CONTIG:  # noqa: SIM102 — Triton AST requires separate constexpr guard
            if N % BLOCK_N == 0:
                offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_N), BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]
        k_tiles = tl.cdiv(K, BLOCK_K)
        offs_am = offs_m[:, None].to(tl.int64)
        offs_cn = offs_n[None, :].to(tl.int64)
        s_cm = stride_cm + z64
        s_cn = stride_cn + z64

        if SPLIT_K == 1:
            ki_end0 = tl.minimum(SLAB_TILES, k_tiles)
            total_acc = _compute_slab_ldg(
                a_ptr, b_ptr, offs_m, mask_m, offs_bn, offs_k,
                K, stride_am, stride_ak, stride_bk, stride_bn,
                0, ki_end0, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B, USE_IEEE_FP32,
            )
            for s in range(1, N_SLABS):
                ki_start = s * SLAB_TILES
                ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                if ki_start < k_tiles:
                    slab_acc = _compute_slab_ldg(
                        a_ptr, b_ptr, offs_m, mask_m, offs_bn, offs_k,
                        K, stride_am, stride_ak, stride_bk, stride_bn,
                        ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B, USE_IEEE_FP32,
                    )
                    total_acc = _fadd_rn(total_acc, slab_acc)
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_n.to(tl.int64), mask=mask_n, other=0.0).to(tl.float32)
                total_acc = _fadd_rn(total_acc, bias[None, :])
            tl.store(
                c_ptr + offs_am * s_cm + offs_cn * s_cn,
                total_acc.to(c_ptr.dtype.element_ty), mask=mask_out,
            )
        else:
            s_ws_s = stride_ws_s + z64
            s_ws_m = stride_ws_m + z64
            s_ws_n = stride_ws_n + z64
            ws_mn_off = offs_am * s_ws_m + offs_cn * s_ws_n
            slabs_per_cta = tl.cdiv(N_SLABS, SPLIT_K)
            s_start = pid_k * slabs_per_cta
            s_end = tl.minimum(s_start + slabs_per_cta, N_SLABS)
            for s in range(s_start, s_end):
                ki_start = s * SLAB_TILES
                ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                if ki_start < k_tiles:
                    slab_acc = _compute_slab_ldg(
                        a_ptr, b_ptr, offs_m, mask_m, offs_bn, offs_k,
                        K, stride_am, stride_ak, stride_bk, stride_bn,
                        ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B, USE_IEEE_FP32,
                    )
                    ws_ptrs = ws_ptr + (s + z64) * s_ws_s + ws_mn_off
                    tl.store(ws_ptrs, slab_acc, mask=mask_out, cache_modifier=".cg")

            tl.debug_barrier()
            tile_id = _gpu_fence_dep(pid_m * num_pid_n + pid_n).to(tl.int64)
            old_count = tl.atomic_add(sem_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
            tl.debug_barrier()

            if old_count == SPLIT_K - 1:
                s0 = _gpu_fence_dep(0).to(tl.int64)
                ws0 = ws_ptr + s0 * s_ws_s + ws_mn_off
                total_acc = tl.load(ws0, mask=mask_out, other=-0.0, cache_modifier=".cg")
                for s in range(1, N_SLABS):
                    ws_ptrs = ws_ptr + ((s + z64) + s0) * s_ws_s + ws_mn_off
                    ps = tl.load(ws_ptrs, mask=mask_out, other=-0.0, cache_modifier=".cg")
                    total_acc = _fadd_rn(total_acc, ps)
                # Reset semaphore strictly AFTER all workspace slab reads complete
                tl.debug_barrier()
                tl.atomic_xchg(sem_ptr + tile_id, 0, sem="release", scope="gpu")
                if HAS_BIAS:
                    bias = tl.load(bias_ptr + offs_n.to(tl.int64), mask=mask_n, other=0.0).to(tl.float32)
                    total_acc = _fadd_rn(total_acc, bias[None, :])
                tl.store(
                    c_ptr + offs_am * s_cm + offs_cn * s_cn,
                    total_acc.to(c_ptr.dtype.element_ty), mask=mask_out,
                )

    @triton.jit
    def _bmm_slabfold_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        N_SLABS, SLAB_TILES,
        stride_ab, stride_am, stride_ak,
        stride_bb, stride_bk, stride_bn,
        stride_cb, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        """Single-launch 3D batched canonical slab-folded `bmm` (`[Batch, M, K] @ [Batch, K, N]`)."""
        pid_mn = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_bn = offs_n % N
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]
        k_tiles = tl.cdiv(K, BLOCK_K)

        a_batch = a_ptr + pid_b * (stride_ab + z64)
        b_batch = b_ptr + pid_b * (stride_bb + z64)
        c_batch = c_ptr + pid_b * (stride_cb + z64)

        ki_end0 = tl.minimum(SLAB_TILES, k_tiles)
        total_acc = _compute_slab_ldg(
            a_batch, b_batch, offs_m, mask_m, offs_bn, offs_k,
            K, stride_am, stride_ak, stride_bk, stride_bn,
            0, ki_end0, BLOCK_M, BLOCK_N, BLOCK_K, 0, USE_IEEE_FP32,
        )
        for s in range(1, N_SLABS):
            ki_start = s * SLAB_TILES
            ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
            if ki_start < k_tiles:
                slab_acc = _compute_slab_ldg(
                    a_batch, b_batch, offs_m, mask_m, offs_bn, offs_k,
                    K, stride_am, stride_ak, stride_bk, stride_bn,
                    ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, 0, USE_IEEE_FP32,
                )
                total_acc = _fadd_rn(total_acc, slab_acc)

        tl.store(
            c_batch + offs_m[:, None].to(tl.int64) * (stride_cm + z64) + offs_n[None, :].to(tl.int64) * (stride_cn + z64),
            total_acc.to(c_ptr.dtype.element_ty), mask=mask_out,
        )


_BMM_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


def _int_spec(v: int) -> int:
    return 1 if v == 1 else (16 if (v & 15) == 0 else 0)


def _get_slab_plan(K: int, N: int) -> tuple[int, int]:
    """Return cached `(n_slabs, slab_tiles)` for `(K, N, CANONICAL_BK)`."""
    plan = _SLAB_PLAN_CACHE.get((K, N))
    if plan is None:
        plan = canonical_slab_plan(K, N, CANONICAL_BK)
        _SLAB_PLAN_CACHE[(K, N)] = plan
    return plan


def _gpu_canonical_bmm(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Single-launch GPU canonical `bmm` across arbitrary batch count `B` (`0` Python loop overhead)."""
    B, M, K = b1.shape
    N = b2.shape[2]
    out = torch.empty((B, M, N), device=b1.device, dtype=b1.dtype)
    if B == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        return out.zero_()
    n_slabs, slab_tiles = _get_slab_plan(K, N)
    use_ieee = b1.dtype is torch.float32
    bm = 16
    bn = 64
    ns = 2 if use_ieee else 3
    g0 = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)

    s10, s11, s12 = b1.stride()
    s20, s21, s22 = b2.stride()
    so0, so1, so2 = out.stride()

    all_aligned = ((b1.data_ptr() | b2.data_ptr() | out.data_ptr()) & 15) == 0
    if all_aligned and _can_use_fast_launch():
        dev_idx = b1.device.index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        stream_id = _get_raw_stream(dev_idx)
        ck_key = (
            dev_idx, b1.dtype,
            _int_spec(M), _int_spec(N), _int_spec(K),
            _int_spec(n_slabs), _int_spec(slab_tiles),
            _int_spec(s10), _int_spec(s11), _int_spec(s12),
            _int_spec(s20), _int_spec(s21), _int_spec(s22),
            _int_spec(so0), _int_spec(so1), _int_spec(so2),
            use_ieee,
        )
        args_tuple = (
            b1, b2, out,
            M, N, K, n_slabs, slab_tiles,
            s10, s11, s12, s20, s21, s22, so0, so1, so2,
            bm, bn, CANONICAL_BK, use_ieee,
        )
        if _try_fast_launch(_BMM_CK_CACHE, ck_key, g0, B, 1, stream_id, True, args_tuple):
            return out

        ck = _bmm_slabfold_kernel[(g0, B)](
            b1, b2, out,
            M, N, K, n_slabs, slab_tiles,
            s10, s11, s12, s20, s21, s22, so0, so1, so2,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
            USE_IEEE_FP32=use_ieee,
            num_warps=4, num_stages=ns,
        )
        _cache_fast_launcher(_BMM_CK_CACHE, ck_key, ck, _is_stream_capturing())
        return out

    _bmm_slabfold_kernel[(g0, B)](
        b1, b2, out,
        M, N, K, n_slabs, slab_tiles,
        s10, s11, s12, s20, s21, s22, so0, so1, so2,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
        USE_IEEE_FP32=use_ieee,
        num_warps=4, num_stages=ns,
    )
    return out


# ==============================================================================
# 3. Silicon Atom Partitioner, Blackwell tcgen05 Loader & Unified Dispatch
# ==============================================================================

_ATOM_CACHE: dict[str, dict[str, Any]] = {}
_DEV_INFO_BY_IDX: dict[int, tuple[int, int, str]] = {}
_SLAB_PLAN_CACHE: dict[tuple[int, int], tuple[int, int]] = {}
_SEM_BUF: dict[tuple[int, int], torch.Tensor] = {}
_L2_SLAB_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_DUMMY_SK1_BUF: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_TUNED_SPLITK: dict[int, Any] = {}
_TUNED_LDG_SK1 = None
_TUNED_SPLITK_FP32: dict[int, Any] = {}
_TUNED_LDG_SK1_FP32 = None
_TMA_BEST_CACHE: dict[tuple[int, int, int, int, bool, bool, int, int], tuple[str, Any]] = {}
_LARGE_NARROW_BEST: dict[tuple[int, int, int, int, bool, bool, int, int], tuple[str, Any]] = {}
_INIT_META: dict[str, Any] = {}
_TCGEN05_LIB: ctypes.CDLL | None = None
_TCGEN05_META: dict[str, Any] = {"available": False}

_IS_CAPTURING_FN = getattr(torch.cuda, "is_current_stream_capturing", None)
_GET_RAW_STREAM_FN = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
_TRITON_RUNTIME_KNOBS = getattr(getattr(triton, "knobs", None), "runtime", None) if HAS_TRITON else None
_TRITON_ENTER_CALLS = getattr(getattr(_TRITON_RUNTIME_KNOBS, "launch_enter_hook", None), "calls", None)
_TRITON_EXIT_CALLS = getattr(getattr(_TRITON_RUNTIME_KNOBS, "launch_exit_hook", None), "calls", None)


def _is_stream_capturing() -> bool:
    if _IS_CAPTURING_FN is None or not torch.cuda.is_available():
        return False
    return bool(_IS_CAPTURING_FN())


def _get_raw_stream(dev_idx: int) -> int:
    if _GET_RAW_STREAM_FN is not None:
        return int(_GET_RAW_STREAM_FN(dev_idx))
    return int(torch.cuda.current_stream(dev_idx).cuda_stream)


def _get_dev_info_by_idx(dev_idx: int) -> tuple[int, int, str]:
    info = _DEV_INFO_BY_IDX.get(dev_idx)
    if info is None:
        dev = torch.device("cuda", dev_idx)
        props = torch.cuda.get_device_properties(dev)
        cc_key = f"{props.name}_sm{props.major}{props.minor}"
        info = (props.major * 10 + props.minor, int(props.multi_processor_count), cc_key)
        _DEV_INFO_BY_IDX[dev_idx] = info
    return info


def _get_dev_info(device: torch.device | str) -> tuple[int, int, str]:
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
        return _get_dev_info_by_idx(device.index)
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return _get_dev_info_by_idx(idx)


def _get_dev_meta(device: torch.device) -> tuple[int, int]:
    sm_num, num_sms, _ = _get_dev_info(device)
    return sm_num, num_sms


def _get_atom_filter(device: torch.device) -> tuple[str | None, dict[tuple[int, int, int, int, bool], str]]:
    _, _, cc_key = _get_dev_info(device)
    probe = _ATOM_CACHE.get(cc_key)
    if probe is None:
        return None, {}
    return probe["dominant_atom_class"], probe["atom_class_by_key"]


def _m_bucket(M: int) -> int:
    if M <= 1:
        return 1
    if M <= 4:
        return 4
    if M <= 16:
        return 16
    if M <= 32:
        return 32
    if M <= 64:
        return 64
    if M <= 128:
        return 128
    if M <= 192:
        return 192
    if M <= 256:
        return 256
    if M <= 512:
        return 512
    if M <= 1024:
        return 1024
    if M <= 2048:
        return 2048
    return 4096


def _autotune_cached(
    cache: dict[Any, Any],
    key: Any,
    cands: Sequence[Any],
    run_fn: Callable[[Any], None],
    device: torch.device,
    fallback: Any,
) -> Any:
    """
    CUDAGraph-safe kernel autotuner.

    During `torch.cuda.CUDAGraph` capture (`is_current_stream_capturing() == True`),
    NEVER records `cuda.Event`s or calls `torch.cuda.synchronize()` — deterministically
    returns the first valid zero-spill candidate.
    """
    best = cache.get(key)
    if best is not None:
        return best

    if _is_stream_capturing():
        return cands[0] if cands else fallback

    best_ms = float("inf")
    best_cfg = cands[0] if cands else fallback
    for cand in cands:
        try:
            for _ in range(3):
                run_fn(cand)
            torch.cuda.synchronize(device)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(6):
                run_fn(cand)
            e1.record()
            torch.cuda.synchronize(device)
            ms = e0.elapsed_time(e1) / 6.0
            if ms < best_ms:
                best_ms = ms
                best_cfg = cand
        except Exception:
            continue
    cache[key] = best_cfg
    return best_cfg


def discover_silicon_atom_cosets(
    device: torch.device | str = "cuda", force_reprobe: bool = False
) -> dict[str, Any]:
    """Probe active GPU silicon to partition LDG & Host-TMA MMA tiles into exact bit-equivalent atom classes."""
    if not HAS_TRITON or not torch.cuda.is_available() or str(device) == "cpu":
        return {
            "device": "cpu_fallback",
            "probe_time_ms": 0.0,
            "num_probed_configs": 0,
            "num_atom_classes": 1,
            "dominant_atom_class": "CPU_REF_ATOM",
            "atom_class_by_key": {},
            "class_members": {"CPU_REF_ATOM": []},
        }

    dev = torch.device(device)
    props = torch.cuda.get_device_properties(dev)
    cc_key = f"{props.name}_sm{props.major}{props.minor}"
    if not force_reprobe and cc_key in _ATOM_CACHE:
        return _ATOM_CACHE[cc_key]

    if _is_stream_capturing():
        return {
            "device": props.name,
            "compute_capability": f"sm_{props.major}{props.minor}",
            "has_host_tma": (props.major * 10 + props.minor >= 90) and HAS_HOST_TMA,
            "probe_time_ms": 0.0,
            "num_probed_configs": 0,
            "num_atom_classes": 1,
            "dominant_atom_class": None,
            "atom_class_by_key": {},
            "class_members": {},
            "deferred_due_to_cuda_graph_capture": True,
        }

    if hasattr(triton, "set_allocator"):
        triton.set_allocator(lambda sz, al, st: torch.empty(sz, device=dev, dtype=torch.int8))

    a_full, b_full = make_adversarial_probe_tensors(dev)
    sm_num = props.major * 10 + props.minor
    use_host_tma = (sm_num >= 90) and HAS_HOST_TMA

    probe_specs: list[tuple[int, int, int, int, bool]] = [
        (16, 16, 64, 4, False),
        (16, 32, 64, 4, False),
        (16, 64, 64, 4, False),
        (16, 128, 64, 4, False),
        (32, 32, 64, 4, False),
        (32, 64, 64, 4, False),
        (32, 128, 64, 4, False),
        (64, 64, 64, 4, False),
        (64, 128, 64, 4, False),
        (64, 128, 64, 8, False),
        (128, 64, 64, 4, False),
        (128, 128, 64, 8, False),
        (128, 256, 64, 8, False),
        (256, 128, 64, 8, False),
    ]
    if use_host_tma:
        probe_specs.extend([
            (64, 64, 64, 4, True),
            (64, 128, 64, 4, True),
            (64, 128, 64, 8, True),
            (64, 256, 64, 8, True),
            (128, 64, 64, 4, True),
            (128, 64, 64, 8, True),
            (256, 64, 64, 8, True),
            (128, 128, 64, 4, True),
            (128, 128, 64, 8, True),
            (128, 256, 64, 4, True),
            (128, 256, 64, 8, True),
            (256, 128, 64, 8, True),
        ])

    c_scratch = torch.empty((256, 256), device=dev, dtype=torch.float32)
    compiled_ok: list[tuple[int, int, int, int, bool]] = []
    for bm, bn, bk, nw, tma_f in probe_specs:
        c_out = c_scratch[:bm, :bn]
        try:
            if tma_f:
                ad = TensorDescriptor.from_tensor(a_full, [bm, bk])
                bd = TensorDescriptor.from_tensor(b_full, [bk, bn])
                _atom_probe_host_tma_kernel[(1,)](
                    ad, bd, c_out, c_out.stride(0), c_out.stride(1),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
                )
            else:
                _atom_probe_dot_kernel[(1,)](
                    a_full[:bm], b_full[:, :bn], c_out,
                    a_full.stride(0), a_full.stride(1), b_full.stride(0), b_full.stride(1),
                    c_out.stride(0), c_out.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
                )
            torch.cuda.synchronize(dev)
            compiled_ok.append((bm, bn, bk, nw, tma_f))
        except Exception:
            continue

    pre_descs = [
        (TensorDescriptor.from_tensor(a_full, [bm, bk]), TensorDescriptor.from_tensor(b_full, [bk, bn]))
        if tma_f
        else None
        for bm, bn, bk, nw, tma_f in compiled_ok
    ]

    slices_gpu = torch.empty((len(compiled_ok), 16, 16), device=dev, dtype=torch.float32)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for idx, (bm, bn, bk, nw, tma_f) in enumerate(compiled_ok):
        c_out = c_scratch[:bm, :bn]
        if tma_f:
            ad, bd = pre_descs[idx]  # type: ignore[misc]
            _atom_probe_host_tma_kernel[(1,)](
                ad, bd, c_out, c_out.stride(0), c_out.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
            )
        else:
            _atom_probe_dot_kernel[(1,)](
                a_full[:bm], b_full[:, :bn], c_out,
                a_full.stride(0), a_full.stride(1), b_full.stride(0), b_full.stride(1),
                c_out.stride(0), c_out.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
            )
        slices_gpu[idx].copy_(c_out[:16, :16])
    slices_cpu = slices_gpu.view(torch.uint32).cpu().numpy()

    sig_to_class: dict[str, str] = {}
    atom_class_by_key: dict[tuple[int, int, int, int, bool], str] = {}
    class_members: dict[str, list[str]] = {}
    for idx, (bm, bn, bk, nw, tma_f) in enumerate(compiled_ok):
        sig = hashlib.sha256(slices_cpu[idx].tobytes()).hexdigest()[:12]
        if sig not in sig_to_class:
            cls_name = f"AtomClass_{len(sig_to_class)}_{sig}"
            sig_to_class[sig] = cls_name
            class_members[cls_name] = []
        cls_name = sig_to_class[sig]
        atom_class_by_key[(bm, bn, bk, nw, tma_f)] = cls_name
        class_members[cls_name].append(f"BM{bm}_BN{bn}_BK{bk}_W{nw}_{'TMA' if tma_f else 'LDG'}")
    probe_ms = (time.perf_counter() - t0) * 1e3

    dominant = atom_class_by_key.get(
        (128, 256, 64, 8, True) if use_host_tma else (128, 128, 64, 8, False),
        max(class_members.keys(), key=lambda k: len(class_members[k])),
    )
    res = {
        "device": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "has_host_tma": use_host_tma,
        "probe_time_ms": round(probe_ms, 3),
        "num_probed_configs": len(compiled_ok),
        "num_atom_classes": len(class_members),
        "dominant_atom_class": dominant,
        "atom_class_by_key": atom_class_by_key,
        "class_members": class_members,
    }
    _ATOM_CACHE[cc_key] = res
    return res


def _load_tcgen05_extension(sm_num: int) -> dict[str, Any]:
    """Lazily compile (atomic PID temp `.so` + `os.replace`) & load `tcgen05_continuous_slabfold.cu` on `sm_100a`."""
    global _TCGEN05_LIB, _TCGEN05_META
    if _TCGEN05_META.get("checked", False):
        return _TCGEN05_META
    _TCGEN05_META = {"checked": True, "available": False}
    if sm_num != 100:
        _TCGEN05_META["reason"] = f"sm_{sm_num} != sm_100"
        return _TCGEN05_META

    cu_src = Path(__file__).resolve().parent / "csrc" / "tcgen05_continuous_slabfold.cu"
    nvcc = shutil.which("nvcc")
    if not cu_src.exists() or nvcc is None:
        _TCGEN05_META["reason"] = f"missing csrc={cu_src.exists()} or nvcc={nvcc is not None}"
        return _TCGEN05_META

    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"libfleet_tcgen05_slabfold_{src_hash}.so"
    ptxas_stderr = ""
    if not so_path.exists():
        tmp_so = Path(tempfile.gettempdir()) / f"libfleet_tcgen05_slabfold_{src_hash}.{os.getpid()}.tmp.so"
        cmd = [
            nvcc, "-O3", "-std=c++17", "-arch=sm_100a",
            "--ptxas-options=-v", "--shared", "-Xcompiler", "-fPIC",
            str(cu_src), "-o", str(tmp_so), "-lcuda",
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        if pr.returncode != 0:
            with contextlib.suppress(OSError):
                tmp_so.unlink(missing_ok=True)
            _TCGEN05_META["error"] = pr.stderr[:1200]
            return _TCGEN05_META
        os.replace(tmp_so, so_path)
        ptxas_stderr = pr.stderr

    lib = ctypes.CDLL(str(so_path))
    lib.tcgen05_slabfold_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.tcgen05_slabfold_bf16.restype = ctypes.c_int
    _TCGEN05_LIB = lib

    spill_lines = [line.strip() for line in ptxas_stderr.splitlines() if "spill" in line or "Used " in line]
    zero_spills = all(
        "0 bytes spill stores, 0 bytes spill loads" in line
        for line in ptxas_stderr.splitlines()
        if "spill stores" in line
    )
    _TCGEN05_META = {
        "checked": True,
        "available": True,
        "so_path": str(so_path),
        "all_zero_spills": zero_spills,
        "ptxas_summary": spill_lines[:24],
    }
    return _TCGEN05_META


def _install_safe_autotune_guard() -> None:
    if not HAS_TRITON:
        return
    import triton.runtime.autotuner as _at
    if getattr(_at.Autotuner, "_fleet_safe_wrapped", False):
        return
    _orig = _at.Autotuner._bench

    def _safe(self, *args, **kwargs):
        try:
            return _orig(self, *args, **kwargs)
        except RuntimeError as exc:
            s = str(exc)
            if any(k in s for k in ("PassManager", "out of resource", "OutOfResources", "PTXAS")):
                return [float("inf"), float("inf"), float("inf")]
            raise

    _at.Autotuner._bench = _safe
    _at.Autotuner._fleet_safe_wrapped = True


def init_fleet_invariant_ops(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Initialize silicon atom coset partitioner, F2-filtered autotuners, and optional `sm_100a` extension."""
    global _TUNED_LDG_SK1, _TUNED_LDG_SK1_FP32, _INIT_META
    if not HAS_TRITON or not torch.cuda.is_available() or str(device) == "cpu":
        return {"silicon_probe": discover_silicon_atom_cosets("cpu"), "tcgen05_extension": {"available": False}}
    if _TUNED_LDG_SK1 is not None and _INIT_META:
        return _INIT_META
    if _is_stream_capturing():
        return {"deferred_due_to_cuda_graph_capture": True, "tcgen05_extension": _TCGEN05_META}

    _install_safe_autotune_guard()
    probe = discover_silicon_atom_cosets(device)
    dom_atom = probe["dominant_atom_class"]
    atom_map = probe["atom_class_by_key"]
    sm_num, _ = _get_dev_meta(torch.device(device))

    ldg_raw = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=8, num_stages=3),
    ]
    ldg_valid, ldg_meta = filter_coset_configs(
        ldg_raw, n_slabs_cap=1, allowed_atom_class=dom_atom, atom_class_by_key=atom_map
    )
    _TUNED_LDG_SK1 = triton.autotune(
        configs=ldg_valid,
        key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS", "USE_IEEE_FP32"],
    )(_splitk_serial_kernel)

    fp32_ldg_configs = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=2),
    ]
    _TUNED_LDG_SK1_FP32 = triton.autotune(
        configs=fp32_ldg_configs,
        key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS"],
    )(_splitk_serial_kernel)

    sk_metas: dict[str, Any] = {}
    for cap in (2, 4, 8, 16):
        raw_sk = [
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 0}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 0}, num_warps=4, num_stages=3),
        ]
        if cap >= 4:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 0}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 0}, num_warps=8, num_stages=3),
            ])
        if cap >= 8:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 0}, num_warps=4, num_stages=3),
            ])
        if cap >= 16:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            ])
        valid_sk, sk_meta = filter_coset_configs(
            raw_sk, n_slabs_cap=cap, allowed_atom_class=dom_atom, atom_class_by_key=atom_map
        )
        _TUNED_SPLITK[cap] = triton.autotune(
            configs=valid_sk,
            key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS", "USE_IEEE_FP32"],
        )(_splitk_serial_kernel)
        sk_metas[f"cap_{cap}"] = sk_meta

        fp32_sk = [
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": min(4, cap), "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=2),
        ]
        _TUNED_SPLITK_FP32[cap] = triton.autotune(
            configs=fp32_sk,
            key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS"],
        )(_splitk_serial_kernel)

    _INIT_META = {
        "silicon_probe": {k: v for k, v in probe.items() if k != "atom_class_by_key"},
        "ldg_filter": ldg_meta,
        "splitk_filters": sk_metas,
        "tcgen05_extension": _load_tcgen05_extension(sm_num),
    }
    return _INIT_META


_WS_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_FAST_TUNER_BEST: dict[tuple[Any, ...], tuple[int, int, int, int, int, int, int, int]] = {}
_SPLITK_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_TMA_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
# Ultra-fast single-dict dispatch cache for warmed LDG/SplitK shapes
_GEMM_FAST_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


def _extract_cfg_tuple(cfg: Any) -> tuple[int, int, int, int, int, int, int, int]:
    """Extract immutable `(BM, BN, BK, SPLIT_K, GROUP_M, EVICT_B, num_warps, num_stages)` once."""
    kw = cfg.kwargs
    return (
        int(kw["BLOCK_M"]),
        int(kw["BLOCK_N"]),
        int(kw["BLOCK_K"]),
        int(kw["SPLIT_K"]),
        int(kw["GROUP_M"]),
        int(kw["EVICT_B"]),
        int(getattr(cfg, "num_warps", 4)),
        int(getattr(cfg, "num_stages", 3)),
    )


def _make_fast_launcher(ck: Any) -> tuple[Any, ...] | None:
    """Build a zero-overhead direct C launcher tuple from a compiled Triton `CompiledKernel`."""
    if ck is None:
        return None
    fn = getattr(ck, "function", None)
    packed_meta = getattr(ck, "packed_metadata", None)
    if fn is None or packed_meta is None:
        return None
    runner = getattr(ck, "_run", None)
    if (
        runner is not None
        and hasattr(runner, "launch")
        and hasattr(runner, "arg_annotations")
        and hasattr(runner, "kernel_signature")
        and getattr(runner, "global_scratch_size", 1) == 0
        and getattr(runner, "profile_scratch_size", 1) == 0
        and not getattr(runner, "gsan_enabled", False)
        and not getattr(getattr(ck, "metadata", None), "tensordesc_meta", None)
    ):
        return (
            "c_direct",
            runner.launch,
            fn,
            bool(getattr(runner, "launch_cooperative_grid", False)),
            bool(getattr(runner, "launch_pdl", False)),
            packed_meta,
            runner.arg_annotations,
            runner.kernel_signature,
        )
    run_fn = getattr(ck, "run", None)
    if run_fn is not None:
        return ("ck_run", run_fn, fn, packed_meta)
    return None


def _can_use_fast_launch() -> bool:
    rt = _TRITON_RUNTIME_KNOBS
    if rt is None:
        return True
    if _TRITON_ENTER_CALLS is not None and _TRITON_EXIT_CALLS is not None:
        return (not _TRITON_ENTER_CALLS) and (not _TRITON_EXIT_CALLS) and (not rt.debug)
    enter_h = getattr(rt, "launch_enter_hook", None)
    exit_h = getattr(rt, "launch_exit_hook", None)
    return (
        not bool(getattr(enter_h, "calls", enter_h))
        and not bool(getattr(exit_h, "calls", exit_h))
        and not bool(getattr(rt, "debug", False))
    )


def _launch_fast_entry(
    launcher: tuple[Any, ...],
    g0: int,
    g1: int,
    g2: int,
    stream_id: int,
    args_tuple: tuple[Any, ...],
) -> None:
    """Invoke a pre-built `c_direct` or `ck_run` launcher tuple on `(g0, g1, g2)`."""
    if launcher[0] == "c_direct":
        launcher[1](
            g0, g1, g2, stream_id, launcher[2], launcher[3], launcher[4],
            launcher[5], None, None, None, None, None, launcher[6], launcher[7],
            args_tuple,
        )
    else:
        launcher[1](
            g0, g1, g2, stream_id, launcher[2], launcher[3], None, None, None,
            *args_tuple,
        )


def _try_fast_launch(
    cache: dict[tuple[Any, ...], tuple[Any, ...]],
    ck_key: tuple[Any, ...],
    g0: int,
    g1: int,
    g2: int,
    stream_id: int,
    aligned: bool,
    args_tuple: tuple[Any, ...],
) -> bool:
    """Closure-free O(1) `c_direct` fast launch check; returns `True` if launched from `cache`."""
    if not aligned or not _can_use_fast_launch():
        return False
    launcher = cache.get(ck_key)
    if launcher is None:
        return False
    _launch_fast_entry(launcher, g0, g1, g2, stream_id, args_tuple)
    return True


def _cache_fast_launcher(
    cache: dict[tuple[Any, ...], tuple[Any, ...]],
    ck_key: tuple[Any, ...],
    ck: Any,
    capturing: bool,
    *,
    aligned: bool = True,
) -> tuple[Any, ...] | None:
    """Populate `cache[ck_key]` from compiled Triton `ck` when 16B-aligned and not capturing."""
    if not aligned or capturing or not _can_use_fast_launch():
        return None
    fast_l = _make_fast_launcher(ck)
    if fast_l is not None:
        cache[ck_key] = fast_l
    return fast_l


def _get_splitk_ws_flat(
    dev_idx: int, device: torch.device, stream_id: int, need: int, capturing: bool
) -> torch.Tensor:
    """Return a flat FP32 split-K workspace buffer (`>= need` elems) without view allocations."""
    need_safe = need if need > 1 else 1
    if capturing:
        return torch.empty((need_safe,), device=device, dtype=torch.float32)
    key = (dev_idx, stream_id)
    buf = _WS_SCRATCH.get(key)
    if buf is None or buf.numel() < need_safe:
        buf = torch.empty((max(need_safe, 6 * 1024 * 1024),), device=device, dtype=torch.float32)
        _WS_SCRATCH[key] = buf
    return buf


def _get_stream_sem_fast(
    dev_idx: int, device: torch.device, stream_id: int, max_tiles: int, capturing: bool
) -> torch.Tensor:
    """
    Return a zero-initialized per-(device, stream) semaphore buffer.
    During CUDAGraph capture, allocates directly on the capture stream without caching
    into the global dict so graph-private memory is never leaked outside the graph.
    """
    need = max_tiles if max_tiles > 1 else 1
    if capturing:
        return torch.zeros((need,), device=device, dtype=torch.int32)
    key = (dev_idx, stream_id)
    sem = _SEM_BUF.get(key)
    if sem is None or sem.numel() < need:
        sem = torch.zeros((max(need, 65536),), device=device, dtype=torch.int32)
        _SEM_BUF[key] = sem
    return sem


def _call_tcgen05(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    c: torch.Tensor,
    bias: torch.Tensor | None,
    n_slabs: int,
    slab_tiles: int,
    num_sms: int,
    mode: int,
    b_transposed: bool,
    dev_idx: int | None = None,
) -> None:
    assert _TCGEN05_LIB is not None
    if dev_idx is None:
        dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    stream = _get_raw_stream(dev_idx)
    ctx = torch.cuda.device(dev_idx) if torch.cuda.current_device() != dev_idx else contextlib.nullcontext()
    with ctx:
        rc = _TCGEN05_LIB.tcgen05_slabfold_bf16(
            a.data_ptr(), b_raw.data_ptr(), c.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            a.shape[0], c.shape[1], a.shape[1],
            n_slabs, slab_tiles, num_sms,
            mode, int(b_transposed), int(bias is not None), dev_idx, stream,
        )
    if rc != 0:
        raise RuntimeError(f"tcgen05_slabfold_bf16 failed rc={rc}")


def _get_l2_slab_scratch(device: torch.device, n_elems: int) -> torch.Tensor:
    """Return a per-(device, stream) FP32 L2 scratch buffer (`NUM_SMS * 128 * 256` floats)."""
    need = n_elems if n_elems > 1 else 1
    if _is_stream_capturing():
        return torch.empty((need,), device=device, dtype=torch.float32)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = _get_raw_stream(dev_idx)
    key = (dev_idx, stream_id)
    buf = _L2_SLAB_SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), device=device, dtype=torch.float32)
        _L2_SLAB_SCRATCH[key] = buf
    return buf


def _get_dummy_sk1_bufs(dev_idx: int, device: torch.device, capturing: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached dummy `(ws_fp32, sem_i32)` pointers for `SPLIT_K == 1` (never read or written)."""
    pair = _DUMMY_SK1_BUF.get(dev_idx)
    if pair is not None:
        return pair
    ws = torch.empty((1,), device=device, dtype=torch.float32)
    sem = torch.empty((1,), device=device, dtype=torch.int32)
    if not capturing:
        _DUMMY_SK1_BUF[dev_idx] = (ws, sem)
    return ws, sem


def _run_tma_n1(
    a: torch.Tensor, b_raw: torch.Tensor, c: torch.Tensor, bias: torch.Tensor | None,
    slab_tiles: int, b_transposed: bool, num_sms: int, sm_num: int, dev_idx: int | None = None,
) -> None:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    has_bias = bias is not None
    out_is_fp16 = (a.dtype == torch.float16)
    if dev_idx is None:
        dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    key = (_m_bucket(M), N, K, 1, b_transposed, has_bias, int(out_is_fp16), dev_idx)
    bias_arg = bias if bias is not None else c
    aligned = ((a.data_ptr() | b_raw.data_ptr() | c.data_ptr() | bias_arg.data_ptr()) & 15) == 0
    shape_spec = (
        _int_spec(M), _int_spec(N), _int_spec(K),
        _int_spec(a.stride(0)), _int_spec(b_raw.stride(0)), _int_spec(c.stride(0)),
    )

    def _exec(choice: tuple[str, Any]) -> None:
        kind, cfg = choice
        if kind == "tcgen05":
            _call_tcgen05(a, b_raw, c, bias, 1, slab_tiles, num_sms, int(cfg), b_transposed, dev_idx)
            return
        bm, bn, nw, ns, ws_f, epi = cfg
        ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
        bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
        cd = TensorDescriptor.from_tensor(c, [bm, bn // 2] if epi else [bm, bn])
        g0 = min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn))
        stream_id = _get_raw_stream(dev_idx)
        ck_key = (
            "tma_slab", dev_idx, a.dtype, cfg, 1, slab_tiles, num_sms,
            b_transposed, has_bias, int(out_is_fp16), shape_spec,
        )
        args_tuple = (
            ad, bd, cd, bias_arg,
            M, N, K,
            1, slab_tiles, bm, bn, CANONICAL_BK, 8, num_sms,
            ws_f, ws_f, epi, b_transposed, has_bias, out_is_fp16,
        )
        if _try_fast_launch(_TMA_CK_CACHE, ck_key, g0, 1, 1, stream_id, aligned, args_tuple):
            return
        capturing = _is_stream_capturing()
        ck = _persistent_tma_slabfold_kernel[(g0,)](
            ad, bd, cd, bias_arg, M, N, K,
            N_SLABS=1, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
            GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f, WARP_SPECIALIZE=ws_f,
            EPILOGUE_SUBTILE=epi, B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
            OUT_IS_FP16=out_is_fp16, num_warps=nw, num_stages=ns,
        )
        if ws_f and not capturing and getattr(ck, "n_spills", 0) > 0:
            raise RuntimeError("tma_slab spills")
        _cache_fast_launcher(_TMA_CK_CACHE, ck_key, ck, capturing, aligned=aligned)

    hit = _TMA_BEST_CACHE.get(key)
    if hit is not None:
        _exec(hit)
        return

    cands: list[tuple[str, Any]] = []
    if (not out_is_fp16) and _TCGEN05_LIB is not None and sm_num == 100 and N >= 128:
        if N >= 256:
            cands.append(("tcgen05", 3))
        cands.append(("tcgen05", 4))
        cands.append(("tcgen05", 0))
        if N >= 256:
            cands.append(("tcgen05", 2))

    raw_cands: list[tuple[int, int, int, int, bool, bool]] = [
        (128, 256, 8, 3, True, True),
        (128, 256, 8, 4, True, True),
        (256, 128, 8, 4, True, True),
        (256, 128, 8, 3, True, True),
        (128, 128, 8, 4, True, True),
        (128, 128, 8, 4, True, False),
        (256, 128, 8, 3, True, False),
        (64, 256, 8, 4, True, True),
        (64, 128, 8, 4, True, False),
        (64, 128, 4, 4, True, False),
        (64, 64, 4, 4, True, False),
        (128, 64, 4, 4, False, False),
    ]
    if sm_num >= 100:
        raw_cands = [
            (128, 256, 4, 4, True, True),
            (128, 128, 4, 4, True, False),
            (128, 256, 4, 3, True, True),
            *raw_cands,
        ]

    dom, amap = _get_atom_filter(a.device)
    cands.extend(
        ("triton", cfg)
        for cfg in raw_cands
        if (dom is None or amap.get((cfg[0], cfg[1], CANONICAL_BK, cfg[2], True)) == dom)
        and not (N < cfg[1] and cfg[1] > 64)
    )
    fallback: tuple[str, Any] = ("triton", (128, 64, 4, 4, False, False))
    best = _autotune_cached(_TMA_BEST_CACHE, key, cands, _exec, a.device, fallback)
    _exec(best)


def _run_large_narrow_tma(
    a: torch.Tensor, b_raw: torch.Tensor, c: torch.Tensor, bias: torch.Tensor | None,
    n_slabs: int, slab_tiles: int, b_transposed: bool, num_sms: int, sm_num: int, dev_idx: int | None = None,
) -> None:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    has_bias = bias is not None
    out_is_fp16 = (a.dtype == torch.float16)
    if dev_idx is None:
        dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    key = (_m_bucket(M), N, K, n_slabs, b_transposed, has_bias, int(out_is_fp16), dev_idx)
    bias_arg = bias if bias is not None else c
    base_aligned = ((a.data_ptr() | b_raw.data_ptr() | c.data_ptr() | bias_arg.data_ptr()) & 15) == 0
    shape_spec = (
        _int_spec(M), _int_spec(N), _int_spec(K),
        _int_spec(a.stride(0)), _int_spec(b_raw.stride(0)), _int_spec(c.stride(0)),
    )

    def _run_choice(choice: tuple[str, Any]) -> None:
        kind, cfg = choice
        if kind == "tcgen05":
            _call_tcgen05(a, b_raw, c, bias, n_slabs, slab_tiles, num_sms, int(cfg), b_transposed, dev_idx)
        elif kind == "l2_subtile":
            bm, bn, nw, ns, ws_f = cfg
            scratch = _get_l2_slab_scratch(a.device, num_sms * bm * bn)
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            cd = TensorDescriptor.from_tensor(c, [bm, bn // 2])
            g0 = min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn))
            stream_id = _get_raw_stream(dev_idx)
            aligned = base_aligned and ((scratch.data_ptr() & 15) == 0)
            ck_key = (
                "tma_l2", dev_idx, a.dtype, cfg, n_slabs, slab_tiles, num_sms,
                b_transposed, has_bias, int(out_is_fp16), shape_spec,
            )
            args_tuple = (
                ad, bd, cd, scratch, bias_arg,
                M, N, K,
                n_slabs, slab_tiles, bm, bn, CANONICAL_BK, 8, num_sms,
                ws_f, b_transposed, has_bias, out_is_fp16,
            )
            if not _try_fast_launch(_TMA_CK_CACHE, ck_key, g0, 1, 1, stream_id, aligned, args_tuple):
                capturing = _is_stream_capturing()
                ck = _persistent_tma_l2_slabfold_kernel[(g0,)](
                    ad, bd, cd, scratch, bias_arg,
                    M, N, K, N_SLABS=n_slabs, SLAB_TILES=slab_tiles,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                    GROUP_M=8, NUM_SMS=num_sms, WARP_SPECIALIZE=ws_f,
                    B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                    OUT_IS_FP16=out_is_fp16, num_warps=nw, num_stages=ns,
                )
                if ws_f and not capturing and getattr(ck, "n_spills", 0) > 0:
                    raise RuntimeError("tma_l2 spills")
                _cache_fast_launcher(_TMA_CK_CACHE, ck_key, ck, capturing, aligned=aligned)
        elif kind == "tma_2stg":
            bm, bn, nw, ns, ws_f = cfg
            m_pad = ((M + bm - 1) // bm) * bm
            stream_id = _get_raw_stream(dev_idx)
            capturing = _is_stream_capturing()
            ws_need = n_slabs * m_pad * N
            ws = _get_splitk_ws_flat(dev_idx, a.device, stream_id, ws_need, capturing)[:ws_need].view(
                n_slabs * m_pad, N
            )
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            wsd = TensorDescriptor.from_tensor(ws, [bm, bn])
            g1_0 = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
            aligned = base_aligned and ((ws.data_ptr() & 15) == 0)
            s1_key = (
                "tma_s1", dev_idx, a.dtype, cfg, n_slabs, slab_tiles,
                b_transposed, _int_spec(m_pad), shape_spec,
            )
            s1_args = (
                ad, bd, wsd,
                M, m_pad, N, K,
                slab_tiles, bm, bn, CANONICAL_BK, 8, ws_f, b_transposed,
            )
            if not _try_fast_launch(_TMA_CK_CACHE, s1_key, g1_0, n_slabs, 1, stream_id, aligned, s1_args):
                ck1 = _tma_splitk_stage1_kernel[(g1_0, n_slabs)](
                    ad, bd, wsd, M, m_pad, N, K,
                    SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                    GROUP_M=8, WARP_SPECIALIZE=ws_f, B_TRANSPOSED=b_transposed,
                    num_warps=nw, num_stages=ns,
                )
                if ws_f and not capturing and getattr(ck1, "n_spills", 0) > 0:
                    raise RuntimeError("tma_s1 spills")
                _cache_fast_launcher(_TMA_CK_CACHE, s1_key, ck1, capturing, aligned=aligned)
            g2_0 = (M * N + 1023) // 1024
            s2_key = (
                "tma_s2", dev_idx, c.dtype, n_slabs, has_bias,
                _int_spec(M), _int_spec(m_pad), _int_spec(N),
            )
            s2_args = (ws, bias_arg, c, M, m_pad, N, n_slabs, 1024, has_bias)
            if not _try_fast_launch(_TMA_CK_CACHE, s2_key, g2_0, 1, 1, stream_id, aligned, s2_args):
                ck2 = _tma_splitk_stage2_reduce_kernel[(g2_0,)](
                    ws, bias_arg, c,
                    M, m_pad, N, N_SLABS=n_slabs, BLOCK_E=1024, HAS_BIAS=has_bias, num_warps=8,
                )
                _cache_fast_launcher(_TMA_CK_CACHE, s2_key, ck2, capturing, aligned=aligned)
        elif kind == "cont_ws0":
            bm, bn, nw, ns, ws_f = cfg
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            cd = TensorDescriptor.from_tensor(c, [bm, bn])
            g0 = min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn))
            stream_id = _get_raw_stream(dev_idx)
            ck_key = (
                "tma_ws0", dev_idx, a.dtype, cfg, slab_tiles, num_sms,
                b_transposed, has_bias, int(out_is_fp16), shape_spec,
            )
            args_tuple = (
                ad, bd, cd, bias_arg,
                M, N, K,
                slab_tiles, bm, bn, CANONICAL_BK, 8, num_sms,
                ws_f, b_transposed, has_bias, out_is_fp16,
            )
            if not _try_fast_launch(_TMA_CK_CACHE, ck_key, g0, 1, 1, stream_id, base_aligned, args_tuple):
                capturing = _is_stream_capturing()
                ck = _cont_tma_ws0_kernel[(g0,)](
                    ad, bd, cd, bias_arg,
                    M, N, K, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                    GROUP_M=8, NUM_SMS=num_sms, WARP_SPECIALIZE=ws_f, B_TRANSPOSED=b_transposed,
                    HAS_BIAS=has_bias, OUT_IS_FP16=out_is_fp16, num_warps=nw, num_stages=ns,
                )
                if ws_f and not capturing and getattr(ck, "n_spills", 0) > 0:
                    raise RuntimeError("cont_ws0 spills")
                _cache_fast_launcher(_TMA_CK_CACHE, ck_key, ck, capturing, aligned=base_aligned)
        else:
            bm, bn, nw, ns, ws_f = cfg
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            cd = TensorDescriptor.from_tensor(c, [bm, bn])
            g0 = min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn))
            stream_id = _get_raw_stream(dev_idx)
            ck_key = (
                "tma_slab", dev_idx, a.dtype, (bm, bn, nw, ns, ws_f, False), n_slabs, slab_tiles, num_sms,
                b_transposed, has_bias, int(out_is_fp16), shape_spec,
            )
            args_tuple = (
                ad, bd, cd, bias_arg,
                M, N, K,
                n_slabs, slab_tiles, bm, bn, CANONICAL_BK, 8, num_sms,
                ws_f, ws_f, False, b_transposed, has_bias, out_is_fp16,
            )
            if not _try_fast_launch(_TMA_CK_CACHE, ck_key, g0, 1, 1, stream_id, base_aligned, args_tuple):
                capturing = _is_stream_capturing()
                ck = _persistent_tma_slabfold_kernel[(g0,)](
                    ad, bd, cd, bias_arg,
                    M, N, K, N_SLABS=n_slabs, SLAB_TILES=slab_tiles,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                    GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f,
                    WARP_SPECIALIZE=ws_f, EPILOGUE_SUBTILE=False,
                    B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                    OUT_IS_FP16=out_is_fp16, num_warps=nw, num_stages=ns,
                )
                if ws_f and not capturing and getattr(ck, "n_spills", 0) > 0:
                    raise RuntimeError("outer spills")
                _cache_fast_launcher(_TMA_CK_CACHE, ck_key, ck, capturing, aligned=base_aligned)

    hit = _LARGE_NARROW_BEST.get(key)
    if hit is not None:
        _run_choice(hit)
        return

    dom, amap = _get_atom_filter(a.device)

    pool: list[tuple[str, Any]] = []
    tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
    if (not out_is_fp16) and _TCGEN05_LIB is not None and sm_num == 100 and N >= 128:
        pool.append(("tcgen05", 0))
        pool.append(("tcgen05", 1))
        if N >= 256:
            pool.append(("tcgen05", 2))

    if N >= 128 and N % 16 == 0:
        l2_cands: list[tuple[int, int, int, int, bool]] = []
        if N >= 256:
            if sm_num >= 100:
                l2_cands.append((128, 256, 4, 3, True))
            l2_cands.extend([(128, 256, 8, 4, True), (128, 256, 8, 3, True), (64, 256, 8, 3, True)])
        l2_cands.extend([
            (128, 128, 8, 4, True),
            (256, 128, 8, 3, True),
            (64, 128, 8, 4, True),
            (64, 128, 4, 4, True),
        ])
        for bm, bn, nw, ns, ws_f in l2_cands:
            if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
                pool.append(("l2_subtile", (bm, bn, nw, ns, ws_f)))

    ws_2stg_bytes = n_slabs * ((M + 127) // 128) * 128 * N * 4
    if tiles_128 < 2 * num_sms and ws_2stg_bytes <= 64 * 1024 * 1024:
        stg_cands = [
            (128, 128, 8, 4, True),
            (64, 128, 4, 4, True),
            (64, 128, 8, 4, True),
            (64, 64, 4, 4, True),
            (64, 128, 8, 4, False),
            (128, 64, 4, 4, False),
            (128, 256, 8, 3, True),
        ]
        if sm_num >= 100:
            stg_cands.insert(0, (128, 128, 4, 4, True))
        for bm, bn, nw, ns, ws_f in stg_cands:
            if N < bn and bn > 64:
                continue
            if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
                pool.append(("tma_2stg", (bm, bn, nw, ns, ws_f)))

    for bm, bn, nw, ns, ws_f in [
        (64, 128, 8, 4, True),
        (128, 64, 8, 4, True),
        (128, 128, 8, 4, False),
        (128, 64, 4, 4, False),
        (64, 128, 4, 4, False),
        (64, 128, 8, 4, False),
        (256, 64, 8, 3, False),
    ]:
        if N < bn and bn > 64:
            continue
        if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
            pool.append(("cont_ws0", (bm, bn, nw, ns, ws_f)))

    for bm, bn, nw, ns, ws_f in [
        (128, 128, 8, 4, True),
        (128, 128, 8, 4, False),
        (64, 128, 8, 4, False),
        (64, 128, 4, 4, False),
        (128, 64, 4, 4, False),
        (64, 256, 8, 3, True),
    ]:
        if N < bn and bn > 64:
            continue
        if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
            pool.append(("outer", (bm, bn, nw, ns, ws_f)))

    fallback: tuple[str, Any] = ("outer", (128, 64, 4, 4, False))
    best = _autotune_cached(_LARGE_NARROW_BEST, key, pool, _run_choice, a.device, fallback)
    _run_choice(best)


def _launch_splitk_cfg(
    a: torch.Tensor,
    b_ptr: torch.Tensor,
    c: torch.Tensor,
    fused_bias: torch.Tensor | None,
    ws: torch.Tensor,
    sem: torch.Tensor,
    M: int,
    N: int,
    K: int,
    n_slabs: int,
    slab_tiles: int,
    m_b: int,
    n_b: int,
    k_b: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
    b_k_contig: bool,
    use_ieee_fp32: bool,
    cfg: tuple[int, int, int, int, int, int, int, int],
    dev_idx: int,
    stream_id: int,
    capturing: bool,
) -> None:
    """Launch `_splitk_serial_kernel` using a pre-extracted config tuple + direct compiled-kernel cache."""
    bm, bn, bk, sk, gm, evict_b, nw, ns = cfg
    g0 = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
    has_b = fused_bias is not None
    bias_arg = fused_bias if has_b else c
    if sk > 1:
        ws_s = M * N
        ws_m = N
        ws_n = 1
        mn_sp = _int_spec(ws_s)
    else:
        ws_s = 0
        ws_m = 0
        ws_n = 0
        mn_sp = 0

    all_aligned = (
        (a.data_ptr() | b_ptr.data_ptr() | c.data_ptr() | bias_arg.data_ptr() | ws.data_ptr() | sem.data_ptr()) & 15
    ) == 0
    ck_key = (
        dev_idx, a.dtype, cfg, N, K, n_slabs, slab_tiles, m_b, _int_spec(M), mn_sp, b_k_contig, has_b, use_ieee_fp32
    )
    args_tuple = (
        a, b_ptr, c, bias_arg, ws, sem,
        M, N, K, n_slabs, slab_tiles,
        m_b, n_b, k_b, n_slabs,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        ws_s, ws_m, ws_n,
        bm, bn, bk, sk, gm, evict_b, b_k_contig, has_b, use_ieee_fp32,
    )
    if _try_fast_launch(_SPLITK_CK_CACHE, ck_key, g0, sk, 1, stream_id, all_aligned, args_tuple):
        return

    ck = _splitk_serial_kernel[(g0, sk)](
        a, b_ptr, c, bias_arg, ws, sem,
        M, N, K, n_slabs, slab_tiles,
        m_b, n_b, k_b, n_slabs,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        ws_s, ws_m, ws_n,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        SPLIT_K=sk, GROUP_M=gm, EVICT_B=evict_b,
        B_K_CONTIG=b_k_contig, HAS_BIAS=has_b, USE_IEEE_FP32=use_ieee_fp32,
        num_warps=nw, num_stages=ns,
    )
    fast_l = _cache_fast_launcher(_SPLITK_CK_CACHE, ck_key, ck, capturing, aligned=all_aligned)
    if fast_l is not None:
        max_tiles = ((M + 15) >> 4) * ((N + 15) >> 4)
        _GEMM_FAST_CACHE[(M, N, K, a.dtype, b_k_contig, has_b, dev_idx)] = (
            fast_l, cfg, n_slabs, slab_tiles, m_b, n_b, k_b, g0, sk, max_tiles, ws_s, ws_m, ws_n, use_ieee_fp32,
        )


def _default_splitk_cfg(M: int, N: int, split_k: int, use_ieee_fp32: bool) -> tuple[int, int, int, int, int, int, int, int]:
    """Return a guaranteed zero-spill canonical tile tuple for cold / capture-safe direct launches."""
    bm = 16 if M <= 32 else 64
    if split_k > 1 or use_ieee_fp32:
        bn = 64 if N >= 64 else 32
    elif N <= 512:
        bn = 16 if M <= 16 else 32
    elif N <= 2048:
        bn = 32 if M <= 16 else 64
    elif N <= 8192:
        bn = 64
    else:
        bn = 128
    ns = 2 if use_ieee_fp32 else 3
    return (bm, bn, CANONICAL_BK, split_k, 4 if split_k == 1 else 1, 1, 4, ns)


def _alloc_gemm_out(
    a: torch.Tensor,
    M: int,
    N: int,
    post_bias: torch.Tensor | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if (
        post_bias is None
        and out is not None
        and out.is_contiguous()
        and out.shape == (M, N)
        and out.dtype == a.dtype
        and out.device == a.device
    ):
        return out
    return torch.empty((M, N), device=a.device, dtype=a.dtype)


def _finalize_gemm_out(
    res_c: torch.Tensor,
    post_bias: torch.Tensor | None,
    out: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if post_bias is not None:
        res_c = (res_c.to(torch.float32) + post_bias.to(torch.float32)).to(out_dtype)
    if out is not None and res_c is not out:
        out.copy_(res_c)
        return out
    return res_c


def _unified_gemm_dispatch(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    b_transposed: bool,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not a.is_cuda or not HAS_TRITON or a.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        if not b_raw.is_contiguous() and b_raw.ndim == 2:
            bs0, bs1 = b_raw.stride()
            if bs0 == 1 and (bs1 == b_raw.shape[0] or b_raw.shape[1] <= 1):
                b_raw = b_raw.t()
                b_transposed = not b_transposed
        return _cpu_canonical_gemm(a, b_raw, b_transposed=b_transposed, bias=bias, out=out)

    M, K = a.shape
    # Zero-copy stride inspection: avoid temporary `.t()` tensor views on the decode hot path.
    # For LDG/SplitK kernels we pass `b_ptr` with explicit `(stride_bk, stride_bn)` directly.
    b_is_contig = b_raw.is_contiguous()
    if b_transposed:
        N = b_raw.shape[0]
        if b_raw.shape[1] != K:
            raise AssertionError(f"incompatible GEMM shapes {tuple(a.shape)} and transposed {tuple(b_raw.shape)}")
        if not b_is_contig:
            bs0, bs1 = b_raw.stride()
            if bs0 == 1 and (bs1 == N or K <= 1):
                # `[N, K]` column-major == contiguous `[K, N]`
                b_raw = b_raw.t()
                b_transposed = False
                b_k_contig = False
                stride_bk, stride_bn = N, 1
            else:
                b_raw = b_raw.contiguous()
                b_k_contig = True
                stride_bk, stride_bn = 1, K
        else:
            b_k_contig = True
            stride_bk, stride_bn = 1, K
        b_needs_t_for_tma = False
    else:
        N = b_raw.shape[1]
        if b_raw.shape[0] != K:
            raise AssertionError(f"incompatible GEMM shapes {tuple(a.shape)} and {tuple(b_raw.shape)}")
        if b_is_contig:
            b_k_contig = False
            stride_bk, stride_bn = N, 1
            b_needs_t_for_tma = False
        else:
            bs0, bs1 = b_raw.stride()
            if bs0 == 1 and (bs1 == K or N <= 1):
                # Transposed 2D view (`weight.t()`, shape `[K, N]`, strides `(1, K)`):
                # LDG/SplitK reads `b_raw` directly with `(1, K)` (0 `.t()` allocs);
                # TMA/tcgen05 lazily calls `b_raw.t()` only when `M >= 64`.
                b_k_contig = True
                stride_bk, stride_bn = 1, K if N <= 1 else bs1
                b_needs_t_for_tma = True
            else:
                b_raw = b_raw.contiguous()
                b_k_contig = False
                stride_bk, stride_bn = N, 1
                b_needs_t_for_tma = False

    if not a.is_contiguous():
        a = a.contiguous()

    # Only same-dtype 1D [N] bias fuses inside the GPU GEMM epilogue; mixed-dtype or 2D/scalar biases add after GEMM
    fused_bias: torch.Tensor | None = None
    post_bias: torch.Tensor | None = None
    if bias is not None:
        if bias.ndim == 1 and bias.numel() == N and bias.dtype == a.dtype:
            fused_bias = bias if bias.is_contiguous() else bias.contiguous()
        else:
            post_bias = bias

    capturing = bool(_IS_CAPTURING_FN()) if _IS_CAPTURING_FN is not None else False
    dev_idx = a.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()

    # Single-dict zero-overhead fast path for warmed LDG/SplitK shapes (also CUDAGraph-safe!)
    has_b = fused_bias is not None
    fast_entry = _GEMM_FAST_CACHE.get((M, N, K, a.dtype, b_k_contig, has_b, dev_idx))
    if fast_entry is not None and M > 0 and N > 0 and K > 0 and _can_use_fast_launch():
        c = _alloc_gemm_out(a, M, N, post_bias, out)
        bias_arg = fused_bias if has_b else c
        fast_l, cfg, n_slabs, slab_tiles, m_b, n_b, k_b, g0, sk, max_tiles, ws_s, ws_m, ws_n, use_ieee_fp32 = fast_entry
        stream_id = _get_raw_stream(dev_idx)
        if sk > 1:
            ws = _get_splitk_ws_flat(dev_idx, a.device, stream_id, n_slabs * M * N, capturing)
            sem = _get_stream_sem_fast(dev_idx, a.device, stream_id, max_tiles, capturing)
        else:
            ws, sem = _get_dummy_sk1_bufs(dev_idx, a.device, capturing)
        if ((a.data_ptr() | b_raw.data_ptr() | c.data_ptr() | bias_arg.data_ptr() | ws.data_ptr() | sem.data_ptr()) & 15) == 0:
            bm, bn, bk, _, gm, evict_b, _, _ = cfg
            _launch_fast_entry(
                fast_l, g0, sk, 1, stream_id,
                (
                    a, b_raw, c, bias_arg, ws, sem,
                    M, N, K, n_slabs, slab_tiles,
                    m_b, n_b, k_b, n_slabs,
                    K, 1, stride_bk, stride_bn, N, 1,
                    ws_s, ws_m, ws_n,
                    bm, bn, bk, sk, gm, evict_b, b_k_contig, has_b, use_ieee_fp32,
                ),
            )
            return _finalize_gemm_out(c, post_bias, out, a.dtype)

    if _TUNED_LDG_SK1 is None and not capturing:
        init_fleet_invariant_ops(a.device)

    c = _alloc_gemm_out(a, M, N, post_bias, out)
    if M == 0 or N == 0:
        return _finalize_gemm_out(c, post_bias, out, a.dtype)
    if K == 0:
        c.zero_()
        eff_bias = post_bias if post_bias is not None else fused_bias
        return _finalize_gemm_out(c, eff_bias, out, a.dtype)

    n_slabs, slab_tiles = _get_slab_plan(K, N)
    sm_num, num_sms, _ = _get_dev_info_by_idx(dev_idx)
    use_ieee_fp32 = a.dtype is torch.float32
    # Skip multi-candidate autotuning when weight footprint < 2M elements (< 4 MiB in BF16/FP16;
    # already launch-floor bound in L2, saving minutes of cold compilation while preserving 0-bit coset parity).
    small_matrix = (N * K) < 2_097_152

    tma_aligned = (
        (not small_matrix)
        and (M >= 32)
        and (N >= 64)
        and (not use_ieee_fp32)
        and (sm_num >= 90)
        and HAS_HOST_TMA
        and ((K & 7) == 0)
        and ((N & 7) == 0)
        and (((a.data_ptr() | b_raw.data_ptr() | c.data_ptr()) & 15) == 0)
    )

    if n_slabs == 1:
        if tma_aligned:
            b_tma = b_raw.t() if b_needs_t_for_tma else b_raw
            _run_tma_n1(a, b_tma, c, fused_bias, slab_tiles, b_k_contig, num_sms, sm_num, dev_idx)
            return _finalize_gemm_out(c, post_bias, out, a.dtype)
    else:
        if tma_aligned:
            b_tma = b_raw.t() if b_needs_t_for_tma else b_raw
            _run_large_narrow_tma(a, b_tma, c, fused_bias, n_slabs, slab_tiles, b_k_contig, num_sms, sm_num, dev_idx)
            return _finalize_gemm_out(c, post_bias, out, a.dtype)

        est_tiles_128 = ((M + 127) >> 7) * ((N + 127) >> 7)
        ws_bytes = n_slabs * M * N * 4
        if est_tiles_128 < 2 * num_sms and ws_bytes <= 24 * 1024 * 1024:
            cap = 2 if n_slabs <= 2 else (4 if n_slabs <= 4 else (8 if n_slabs <= 8 else 16))
            m_b = _m_bucket(M)
            n_b = (N + 63) >> 6
            k_b = (K + 63) >> 6
            has_b = fused_bias is not None
            fast_k = ("sk", cap, m_b, n_b, k_b, n_slabs, b_k_contig, has_b, use_ieee_fp32, a.dtype, dev_idx)
            stream_id = _get_raw_stream(dev_idx)

            # Check already-autotuned config BEFORE falling back to `_default_splitk_cfg` during CUDAGraph capture!
            best_cfg = _FAST_TUNER_BEST.get(fast_k)
            if best_cfg is not None:
                if best_cfg[3] > 1:
                    max_tiles = ((M + 15) >> 4) * ((N + 15) >> 4)
                    ws = _get_splitk_ws_flat(dev_idx, a.device, stream_id, n_slabs * M * N, capturing)
                    sem = _get_stream_sem_fast(dev_idx, a.device, stream_id, max_tiles, capturing)
                else:
                    ws, sem = _get_dummy_sk1_bufs(dev_idx, a.device, capturing)
                _launch_splitk_cfg(
                    a, b_raw, c, fused_bias, ws, sem,
                    M, N, K, n_slabs, slab_tiles,
                    m_b, n_b, k_b,
                    K, 1, stride_bk, stride_bn, N, 1,
                    b_k_contig, use_ieee_fp32, best_cfg, dev_idx, stream_id, capturing,
                )
                return _finalize_gemm_out(c, post_bias, out, a.dtype)

            tuner = _TUNED_SPLITK_FP32.get(cap) if use_ieee_fp32 else _TUNED_SPLITK.get(cap)
            max_tiles = ((M + 15) >> 4) * ((N + 15) >> 4)
            ws = _get_splitk_ws_flat(dev_idx, a.device, stream_id, n_slabs * M * N, capturing)
            sem = _get_stream_sem_fast(dev_idx, a.device, stream_id, max_tiles, capturing)
            if capturing or tuner is None or small_matrix:
                direct_cfg = _default_splitk_cfg(M, N, min(4, n_slabs), use_ieee_fp32)
                if not capturing:
                    _FAST_TUNER_BEST[fast_k] = direct_cfg
                _launch_splitk_cfg(
                    a, b_raw, c, fused_bias, ws, sem,
                    M, N, K, n_slabs, slab_tiles,
                    m_b, n_b, k_b,
                    K, 1, stride_bk, stride_bn, N, 1,
                    b_k_contig, use_ieee_fp32, direct_cfg, dev_idx, stream_id, capturing,
                )
                return _finalize_gemm_out(c, post_bias, out, a.dtype)

            def _grid_sk(meta: dict[str, Any]) -> tuple[int, int]:
                return (
                    ((M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"]) * ((N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
                    meta["SPLIT_K"],
                )

            tuner[_grid_sk](
                a, b_raw, c, fused_bias if has_b else c, ws, sem,
                M, N, K, n_slabs, slab_tiles,
                m_b, n_b, k_b, n_slabs,
                K, 1, stride_bk, stride_bn, N, 1,
                M * N, N, 1,
                B_K_CONTIG=b_k_contig, HAS_BIAS=has_b, USE_IEEE_FP32=use_ieee_fp32,
            )
            if getattr(tuner, "best_config", None) is not None:
                _FAST_TUNER_BEST[fast_k] = _extract_cfg_tuple(tuner.best_config)
            return _finalize_gemm_out(c, post_bias, out, a.dtype)

    # Universal LDG SlabFold-SK1 fallback (sm < 90, FP32, or small-M N_SLABS=1)
    dummy_ws, dummy_sem = _get_dummy_sk1_bufs(dev_idx, a.device, capturing)
    m_b = _m_bucket(M)
    n_b = (N + 63) >> 6
    k_b = (K + 63) >> 6
    has_b = fused_bias is not None
    fast_k = ("ldg", m_b, n_b, k_b, n_slabs, b_k_contig, has_b, use_ieee_fp32, a.dtype, dev_idx)
    stream_id = _get_raw_stream(dev_idx)

    # Check already-autotuned config BEFORE falling back to `_default_splitk_cfg` during CUDAGraph capture!
    best_cfg = _FAST_TUNER_BEST.get(fast_k)
    if best_cfg is not None:
        _launch_splitk_cfg(
            a, b_raw, c, fused_bias, dummy_ws, dummy_sem,
            M, N, K, n_slabs, slab_tiles,
            m_b, n_b, k_b,
            K, 1, stride_bk, stride_bn, N, 1,
            b_k_contig, use_ieee_fp32, best_cfg, dev_idx, stream_id, capturing,
        )
        return _finalize_gemm_out(c, post_bias, out, a.dtype)

    tuner = _TUNED_LDG_SK1_FP32 if use_ieee_fp32 else _TUNED_LDG_SK1
    if capturing or tuner is None or small_matrix:
        direct_cfg = _default_splitk_cfg(M, N, 1, use_ieee_fp32)
        if not capturing:
            _FAST_TUNER_BEST[fast_k] = direct_cfg
        _launch_splitk_cfg(
            a, b_raw, c, fused_bias, dummy_ws, dummy_sem,
            M, N, K, n_slabs, slab_tiles,
            m_b, n_b, k_b,
            K, 1, stride_bk, stride_bn, N, 1,
            b_k_contig, use_ieee_fp32, direct_cfg, dev_idx, stream_id, capturing,
        )
        return _finalize_gemm_out(c, post_bias, out, a.dtype)

    def _grid_ldg(meta: dict[str, Any]) -> tuple[int, int]:
        return (
            ((M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"]) * ((N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
            1,
        )

    tuner[_grid_ldg](
        a, b_raw, c, fused_bias if has_b else c, dummy_ws, dummy_sem,
        M, N, K, n_slabs, slab_tiles,
        m_b, n_b, k_b, n_slabs,
        K, 1, stride_bk, stride_bn, N, 1,
        0, 0, 0,
        B_K_CONTIG=b_k_contig, HAS_BIAS=has_b, USE_IEEE_FP32=use_ieee_fp32,
    )
    if getattr(tuner, "best_config", None) is not None:
        _FAST_TUNER_BEST[fast_k] = _extract_cfg_tuple(tuner.best_config)
    return _finalize_gemm_out(c, post_bias, out, a.dtype)


__all__ = [
    "HAS_HOST_TMA",
    "HAS_TRITON",
    "discover_silicon_atom_cosets",
    "init_fleet_invariant_ops",
]
