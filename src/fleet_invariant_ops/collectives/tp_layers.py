"""
TP-Invariant Parallel Linear & Transformer Block Modules
========================================================

Provides clean ``torch.nn.Module`` building blocks for Tensor-Parallel LLM
inference & RL rollout/training whose outputs are **0.0 ULP bit-identical**
across ``TP in {1, 2, 4, 8, 16}`` and batch sizes:

- :class:`ColumnParallelLinear`: shards output features across TP ranks (never
  splits the reduction dimension ``K``).
- :class:`RowParallelLinear`: splits ``K`` into ``n_slabs_global`` canonical
  independent slabs (``n_local = n_slabs_global // tp_size``), folds locally
  via depth-``log2(n_local)`` binary butterfly in FP32, and finishes across
  ranks via :class:`NVLinkOneShotButterfly` or
  :func:`canonical_nvlink_butterfly_allreduce_fp32`.
- :class:`CanonicalRMSNorm`: row-local FP32 RMSNorm (batch-invariant).
- :class:`CanonicalTPTransformerBlock`: full pre-norm attention + SwiGLU FFN
  block supporting ``TP = 1..16`` on CUDA (via fused Triton/Host-TMA slab
  kernels) AND bit-exact deterministic CPU execution for fast local testing.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .._prim_rn import HAS_TRITON, _next_pow2
from .._runtime_cache import cublas_linear_backward
from ..gemm import HAS_HOST_TMA, _get_dev_meta, _is_stream_capturing
from .canonical_allreduce import (
    CANONICAL_BK,
    canonical_butterfly_fold_slabs,
    canonical_nvlink_butterfly_allreduce_fp32,
)
from .nvlink_oneshot_ipc import NVLinkOneShotButterfly

if HAS_TRITON:
    import triton
    import triton.language as tl

    from .._prim_rn import _exp_f32, _fadd_rn, _fdiv_rn, _fmul_rn, _fsub_rn
    from ..gemm import TensorDescriptor

    @triton.jit
    def _tp_slab_gemm_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        bias_ptr,
        M,
        N,
        K_slab,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVICT_B: tl.constexpr,
        B_K_CONTIG: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0: fp32, 1: bf16, 2: fp16
    ):
        """Fused 2D `(tile_mn, slab_id)` canonical K-slab GEMM with zero input copies."""
        pid_mn = tl.program_id(0)
        pid_s = tl.program_id(1)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_mn % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        offs_m_i32 = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n_i32 = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_am_i32 = offs_m_i32 % M
        offs_bn_i32 = offs_n_i32 % N
        offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        if not B_K_CONTIG:  # noqa: SIM102 — Triton AST requires separate constexpr guard
            if N % BLOCK_N == 0:
                offs_bn_i32 = tl.max_contiguous(tl.multiple_of(offs_bn_i32, BLOCK_N), BLOCK_N)

        offs_m = offs_m_i32.to(tl.int64)
        offs_n = offs_n_i32.to(tl.int64)
        offs_am = offs_am_i32.to(tl.int64)
        offs_bn = offs_bn_i32.to(tl.int64)
        k_base = (pid_s * K_slab).to(tl.int64)
        offs_k64 = offs_k.to(tl.int64)
        full_kt = K_slab // BLOCK_K
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + (k_base + offs_k64)[None, :] * stride_ak
        b_ptrs = b_ptr + (k_base + offs_k64)[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for _ in range(full_kt):
            a = tl.load(a_ptrs)
            if EVICT_B:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                b = tl.load(b_ptrs, eviction_policy="evict_first")
            else:
                b = tl.load(b_ptrs)
            if USE_IEEE_FP32:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        k_rem = K_slab - full_kt * BLOCK_K
        if k_rem > 0:
            k_mask = offs_k < k_rem
            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            if USE_IEEE_FP32:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, bias[None, :])

        out_ptrs = out_ptr + pid_s.to(tl.int64) * stride_os + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        if OUT_MODE == 1:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=mask)
        elif OUT_MODE == 2:
            tl.store(out_ptrs, acc.to(tl.float16), mask=mask)
        else:
            tl.store(out_ptrs, acc, mask=mask)

    @triton.jit
    def _tma_slab_dot(
        a_desc,
        b_desc,
        offs_am,
        offs_bn,
        s_idx,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        sa = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for ki in range(s_idx * SLAB_TILES, (s_idx + 1) * SLAB_TILES):
            offs_k = ki * BLOCK_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            sa = tl.dot(a, b.T, sa)
        return sa

    @triton.jit
    def _tp_tma_bfly_gemm_kernel(
        a_desc,
        b_desc,
        c_desc,
        bias_ptr,
        M,
        N,
        SLAB_TILES: tl.constexpr,
        N_LOCAL_SLABS: tl.constexpr,  # 1, 2, 4, 8, or 16
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        EPILOGUE_SUBTILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0: fp32, 1: bf16, 2: fp16
    ):
        """
        Persistent Host-TMA slab GEMM with in-register IEEE `.rn` binary butterfly fold
        for `N_LOCAL_SLABS in (1, 2, 4, 8, 16)`.
        Eliminates all `(N_LOCAL_SLABS, M, N)` workspace HBM traffic at large `M`.
        """
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=WARP_SPECIALIZE):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            if N_LOCAL_SLABS == 1:
                res = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(0, SLAB_TILES, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    b = b_desc.load([offs_bn, offs_k])
                    res = tl.dot(a, b.T, res)
            elif N_LOCAL_SLABS == 2:
                s0 = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(0, SLAB_TILES, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    b = b_desc.load([offs_bn, offs_k])
                    s0 = tl.dot(a, b.T, s0)
                s1 = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(SLAB_TILES, 2 * SLAB_TILES, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    b = b_desc.load([offs_bn, offs_k])
                    s1 = tl.dot(a, b.T, s1)
                res = _fadd_rn(s0, s1)
            elif N_LOCAL_SLABS == 4:
                res = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for pair in range(2):
                    pr = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                    for sub in range(2):
                        sa = _tma_slab_dot(
                            a_desc, b_desc, offs_am, offs_bn, pair * 2 + sub, SLAB_TILES, BLOCK_M, BLOCK_N, BLOCK_K
                        )
                        pr = _fadd_rn(pr, sa)
                    res = _fadd_rn(res, pr)
            elif N_LOCAL_SLABS == 8:
                res = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for half in range(2):
                    qh = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                    for pair in range(2):
                        pr = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                        for sub in range(2):
                            sa = _tma_slab_dot(
                                a_desc,
                                b_desc,
                                offs_am,
                                offs_bn,
                                half * 4 + pair * 2 + sub,
                                SLAB_TILES,
                                BLOCK_M,
                                BLOCK_N,
                                BLOCK_K,
                            )
                            pr = _fadd_rn(pr, sa)
                        qh = _fadd_rn(qh, pr)
                    res = _fadd_rn(res, qh)
            else:
                res = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for oct_i in range(2):
                    oh = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                    for half in range(2):
                        qh = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                        for pair in range(2):
                            pr = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                            for sub in range(2):
                                sa = _tma_slab_dot(
                                    a_desc,
                                    b_desc,
                                    offs_am,
                                    offs_bn,
                                    oct_i * 8 + half * 4 + pair * 2 + sub,
                                    SLAB_TILES,
                                    BLOCK_M,
                                    BLOCK_N,
                                    BLOCK_K,
                                )
                                pr = _fadd_rn(pr, sa)
                            qh = _fadd_rn(qh, pr)
                        oh = _fadd_rn(oh, qh)
                    res = _fadd_rn(res, oh)

            if HAS_BIAS:
                offs_n = offs_bn + tl.arange(0, BLOCK_N)
                bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
                res = _fadd_rn(res, bias[None, :])

            if EPILOGUE_SUBTILE:
                acc_r = tl.reshape(res, (BLOCK_M, 2, BLOCK_N // 2))
                acc_r = tl.permute(acc_r, (0, 2, 1))
                acc0, acc1 = tl.split(acc_r)
                if OUT_MODE == 1:
                    c_desc.store([offs_am, offs_bn], acc0.to(tl.bfloat16))
                    c_desc.store([offs_am, offs_bn + BLOCK_N // 2], acc1.to(tl.bfloat16))
                elif OUT_MODE == 2:
                    c_desc.store([offs_am, offs_bn], acc0.to(tl.float16))
                    c_desc.store([offs_am, offs_bn + BLOCK_N // 2], acc1.to(tl.float16))
                else:
                    c_desc.store([offs_am, offs_bn], acc0)
                    c_desc.store([offs_am, offs_bn + BLOCK_N // 2], acc1)
            elif OUT_MODE == 1:
                c_desc.store([offs_am, offs_bn], res.to(tl.bfloat16))
            elif OUT_MODE == 2:
                c_desc.store([offs_am, offs_bn], res.to(tl.float16))
            else:
                c_desc.store([offs_am, offs_bn], res)

    @triton.jit
    def _tp_causal_attn_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        T_q,
        T_kv,
        pos_start,
        gqa_ratio,
        sm_scale,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        BLOCK_KV: tl.constexpr,
        BLOCK_D: tl.constexpr,
        D_H: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0: fp32, 1: bf16, 2: fp16
    ):
        """Per-(batch, head, query_pos) exact FP32 online-softmax causal GQA kernel."""
        pid_bh = tl.program_id(0).to(tl.int64)
        t_q = tl.program_id(1).to(tl.int64)
        h_q = tl.program_id(2).to(tl.int64)
        b_idx = pid_bh
        h_kv = h_q // gqa_ratio

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_H
        q_ptrs = q_ptr + b_idx * stride_qb + t_q * stride_qt + h_q * stride_qh + d_offs * stride_qd
        q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)

        max_pos = pos_start + t_q
        m_i = tl.full((), -1.0e30, dtype=tl.float32)
        l_i = tl.full((), 0.0, dtype=tl.float32)
        acc = tl.full([BLOCK_D], -0.0, dtype=tl.float32)

        kv_offs = tl.arange(0, BLOCK_KV)
        for k0 in range(0, T_kv, BLOCK_KV):
            if k0 <= max_pos:
                k_idx = k0 + kv_offs
                k_valid = k_idx <= tl.minimum(max_pos, T_kv - 1)
                kv_mask = k_valid[:, None] & d_mask[None, :]
                k_idx64 = k_idx.to(tl.int64)
                k_ptrs = k_ptr + b_idx * stride_kb + k_idx64[:, None] * stride_kt + h_kv * stride_kh + d_offs[None, :] * stride_kd
                v_ptrs = v_ptr + b_idx * stride_vb + k_idx64[:, None] * stride_vt + h_kv * stride_vh + d_offs[None, :] * stride_vd
                k_tile = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
                v_tile = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

                kq_prod = tl.where(kv_mask, _fmul_rn(k_tile, q_vec[None, :]), -0.0)
                kq_dot = tl.reduce(kq_prod, axis=1, combine_fn=_fadd_rn)
                scores = _fmul_rn(kq_dot, sm_scale)
                scores = tl.where(k_valid, scores, -1.0e30)
                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = _exp_f32(_fsub_rn(m_i, m_new))
                p = tl.where(k_valid, _exp_f32(_fsub_rn(scores, m_new)), 0.0)
                p_sum = tl.reduce(tl.where(k_valid, p, -0.0), axis=0, combine_fn=_fadd_rn)
                l_i = _fadd_rn(_fmul_rn(l_i, alpha), p_sum)
                pv_prod = tl.where(kv_mask, _fmul_rn(p[:, None], v_tile), -0.0)
                pv_sum = tl.reduce(pv_prod, axis=0, combine_fn=_fadd_rn)
                acc = _fadd_rn(_fmul_rn(acc, alpha), pv_sum)
                m_i = m_new

        out_vec = _fdiv_rn(acc, tl.maximum(l_i, 1.0e-30))
        o_ptrs = out_ptr + b_idx * stride_ob + t_q * stride_ot + h_q * stride_oh + d_offs * stride_od
        if OUT_MODE == 1:
            tl.store(o_ptrs, out_vec.to(tl.bfloat16), mask=d_mask)
        elif OUT_MODE == 2:
            tl.store(o_ptrs, out_vec.to(tl.float16), mask=d_mask)
        else:
            tl.store(o_ptrs, out_vec, mask=d_mask)


def _try_get_cuda_ops():
    """Import ``fleet_invariant_ops.ops`` lazily when executing on CUDA."""
    try:
        from .. import ops as fio_ops

        return fio_ops
    except Exception:
        return None


def _select_tp_ldg_tile(M: int, N: int, use_ieee_fp32: bool) -> tuple[int, int, int, int, int]:
    """Select `(BM, BN, num_warps, num_stages, evict_b)` strictly inside `AtomClass_0`."""
    if use_ieee_fp32:
        bm = 16 if M <= 32 else 64
        bn = 32 if N <= 512 else 64
        return bm, bn, 4, 2, 1 if M <= 32 else 0
    if M <= 16:
        if N <= 512:
            return 16, 16, 4, 3, 1
        if N <= 2048:
            return 16, 32, 4, 4, 1
        if N <= 8192:
            return 16, 64, 4, 4, 1
        return 16, 128, 4, 3, 1
    if M <= 32:
        if N <= 1024:
            return 32, 32, 4, 4, 1
        return 32, 64, 4, 4, 1
    if M <= 64:
        return (64, 64, 4, 3, 0) if N <= 1024 else (64, 128, 4, 4, 0)
    return (128, 128, 8, 3, 0) if N <= 4096 else (128, 256, 8, 3, 0)


def _dtype_out_mode(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    return 0


def _tp_slab_butterfly_linear_nograd(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    M, K_shard = a.shape
    N, K2 = w_nk.shape
    assert K_shard == K2, f"Shape mismatch: a={a.shape}, w_nk={w_nk.shape}"
    assert K_shard % n_local_slabs == 0, f"K_shard={K_shard} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_shard // n_local_slabs

    if M == 0 or N == 0:
        return torch.empty((M, N), device=a.device, dtype=out_dtype)

    can_gpu_fast = HAS_TRITON and a.is_cuda and a.dtype in (torch.bfloat16, torch.float16, torch.float32)
    if can_gpu_fast:
        fio_ops = _try_get_cuda_ops()
        if fio_ops is not None and not _is_stream_capturing():
            fio_ops.init_fleet_invariant_ops(a.device)

        sm_num, num_sms = _get_dev_meta(a.device)
        use_ieee_fp32 = a.dtype == torch.float32
        out_mode = _dtype_out_mode(out_dtype)
        has_bias = bias is not None

        tma_ok = (
            (not use_ieee_fp32)
            and sm_num >= 90
            and HAS_HOST_TMA
            and a.is_contiguous()
            and w_nk.is_contiguous()
            and (k_slab % block_k == 0)
            and (K_shard % 8 == 0)
            and (N % 8 == 0)
            and M >= 64
            and N >= 128
            and n_local_slabs in (1, 2, 4, 8, 16)
        )
        if tma_ok:
            out = torch.empty((M, N), device=a.device, dtype=out_dtype)
            if ((a.data_ptr() | w_nk.data_ptr() | out.data_ptr()) & 15) == 0:
                slab_tiles = k_slab // block_k
                if n_local_slabs == 16:
                    bm, bn, nw, ns, epi, ws_flag = 64, 64, 4, 3, False, False
                else:
                    bm = 128
                    bn = 256 if (n_local_slabs == 1 and N >= 256) else (64 if (sm_num >= 100 and n_local_slabs >= 8) else 128)
                    nw = 8
                    epi = n_local_slabs == 1 and bn == 256 and (N % 256 == 0)
                    ws_flag = n_local_slabs <= 2
                    ns = 3 if bn == 256 else 4
                ad = TensorDescriptor.from_tensor(a, [bm, block_k])
                bd = TensorDescriptor.from_tensor(w_nk, [bn, block_k])
                cd = TensorDescriptor.from_tensor(out, [bm, bn // 2] if epi else [bm, bn])
                grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
                _tp_tma_bfly_gemm_kernel[grid](
                    ad,
                    bd,
                    cd,
                    bias if bias is not None else out,
                    M,
                    N,
                    SLAB_TILES=slab_tiles,
                    N_LOCAL_SLABS=n_local_slabs,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_K=block_k,
                    GROUP_M=8,
                    NUM_SMS=num_sms,
                    WARP_SPECIALIZE=ws_flag,
                    EPILOGUE_SUBTILE=epi,
                    HAS_BIAS=has_bias,
                    OUT_MODE=out_mode,
                    num_warps=nw,
                    num_stages=ns,
                )
                return out

        bm, bn, nw, ns, evict_b = _select_tp_ldg_tile(M, N, use_ieee_fp32)
        b_view = w_nk.t()
        b_k_contig = w_nk.is_contiguous()
        grid_2d = (((M + bm - 1) // bm) * ((N + bn - 1) // bn), n_local_slabs)

        if n_local_slabs == 1:
            out = torch.empty((M, N), device=a.device, dtype=out_dtype)
            _tp_slab_gemm_kernel[grid_2d](
                a,
                b_view,
                out,
                bias if bias is not None else out,
                M,
                N,
                k_slab,
                a.stride(0),
                a.stride(1),
                b_view.stride(0),
                b_view.stride(1),
                0,
                out.stride(0),
                out.stride(1),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=block_k,
                GROUP_M=4,
                EVICT_B=evict_b,
                B_K_CONTIG=b_k_contig,
                HAS_BIAS=has_bias,
                USE_IEEE_FP32=use_ieee_fp32,
                OUT_MODE=out_mode,
                num_warps=nw,
                num_stages=ns,
            )
            return out

        ws = torch.empty((n_local_slabs, M, N), device=a.device, dtype=torch.float32)
        _tp_slab_gemm_kernel[grid_2d](
            a,
            b_view,
            ws,
            ws,
            M,
            N,
            k_slab,
            a.stride(0),
            a.stride(1),
            b_view.stride(0),
            b_view.stride(1),
            ws.stride(0),
            ws.stride(1),
            ws.stride(2),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=block_k,
            GROUP_M=4,
            EVICT_B=evict_b,
            B_K_CONTIG=b_k_contig,
            HAS_BIAS=False,
            USE_IEEE_FP32=use_ieee_fp32,
            OUT_MODE=0,
            num_warps=nw,
            num_stages=ns,
        )
        return canonical_butterfly_fold_slabs(ws, out_dtype=out_dtype, bias=bias)

    # Deterministic CPU reference fallback
    slabs = _exact_slab_matmul_fp32(a, w_nk, n_local_slabs=n_local_slabs, block_k=block_k)
    return canonical_butterfly_fold_slabs(slabs, out_dtype=out_dtype, bias=bias)


class _TPSlabButterflyLinearFn(torch.autograd.Function):
    """Asymmetric autograd wrapper: fast Triton/reference butterfly primal + unconstrained cuBLAS backward."""

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        w_nk: torch.Tensor,
        bias: torch.Tensor | None,
        n_local_slabs: int,
        out_dtype: torch.dtype,
        block_k: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = _tp_slab_butterfly_linear_nograd(
                a,
                w_nk,
                n_local_slabs=n_local_slabs,
                out_dtype=out_dtype,
                bias=bias,
                block_k=block_k,
            )
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(a, w_nk)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, w_nk = ctx.saved_tensors
        grad_a, grad_w, grad_bias = cublas_linear_backward(
            grad_out,
            a,
            w_nk,
            needs_x=ctx.needs_input_grad[0],
            needs_w=ctx.needs_input_grad[1],
            needs_bias=ctx.needs_input_grad[2],
            bias_dtype=ctx.bias_dtype,
        )
        return grad_a, grad_w, grad_bias, None, None, None


def tp_slab_butterfly_linear(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    out_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """
    Compute `n_local_slabs` canonical K-slabs of `a @ w_nk.t()` and fold via the
    depth-`log2(n_local_slabs)` IEEE `.rn` binary butterfly tree into `out_dtype`.

    On CUDA, executes in 1 launch (Host-TMA persistent butterfly for `M >= 64`, or
    `n_local_slabs == 1` LDG) or 1 2D slab launch + 1 L2 butterfly fold (`M < 64`,
    `n_local_slabs > 1`), with zero input slicing copies. When gradients are enabled,
    differentiates via unconstrained cuBLAS `torch.matmul` without Python-loop fallback.
    """
    eff_out = a.dtype if out_dtype is None else out_dtype
    if torch.is_grad_enabled() and (
        a.requires_grad or w_nk.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return _TPSlabButterflyLinearFn.apply(a, w_nk, bias, n_local_slabs, eff_out, block_k)
    return _tp_slab_butterfly_linear_nograd(
        a,
        w_nk,
        n_local_slabs=n_local_slabs,
        out_dtype=eff_out,
        bias=bias,
        block_k=block_k,
    )


def _tp_slab_bfly_gemm(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    out_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """
    Dispatch TP-invariant butterfly GEMMs to the Hopper/Blackwell Strahler CUDA
    extension when available (0-ULP bitwise parity with ``tp_slab_butterfly_linear``,
    with fast custom cuBLAS autograd backward), keeping ``tp_slab_butterfly_linear``
    itself on the explicit Triton/reference path.
    """
    eff_out = a.dtype if out_dtype is None else out_dtype
    if (
        a.is_cuda
        and a.dtype == torch.bfloat16
        and w_nk.dtype == torch.bfloat16
        and eff_out in (torch.bfloat16, torch.float32)
        and (bias is None or (bias.is_cuda and bias.dtype == torch.bfloat16))
        and block_k == CANONICAL_BK
        and n_local_slabs in (1, 2, 4, 8, 16)
    ):
        from ..strahler_gemm import load_strahler_extension, strahler_butterfly_linear

        if load_strahler_extension(a.device).get("available", False):
            return strahler_butterfly_linear(
                a,
                w_nk,
                n_local_slabs=n_local_slabs,
                out_dtype=eff_out,
                bias=bias,
                block_k=block_k,
            )
    return tp_slab_butterfly_linear(
        a,
        w_nk,
        n_local_slabs=n_local_slabs,
        out_dtype=eff_out,
        bias=bias,
        block_k=block_k,
    )


def _exact_slab_matmul_fp32(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """
    Compute ``n_local_slabs`` independent canonical K-slabs of ``a @ w_nk.t()``
    in FP32, returning shape ``(n_local_slabs, M, N)``.
    """
    M, K_shard = a.shape
    N, K2 = w_nk.shape
    assert K_shard == K2, f"Shape mismatch: a={a.shape}, w_nk={w_nk.shape}"
    assert K_shard % n_local_slabs == 0, f"K_shard={K_shard} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_shard // n_local_slabs

    if (
        HAS_TRITON
        and a.is_cuda
        and a.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not (a.requires_grad or w_nk.requires_grad)
    ):
        use_ieee_fp32 = a.dtype == torch.float32
        bm, bn, nw, ns, evict_b = _select_tp_ldg_tile(M, N, use_ieee_fp32)
        b_view = w_nk.t()
        slabs = torch.empty((n_local_slabs, M, N), device=a.device, dtype=torch.float32)
        grid_2d = (((M + bm - 1) // bm) * ((N + bn - 1) // bn), n_local_slabs)
        _tp_slab_gemm_kernel[grid_2d](
            a,
            b_view,
            slabs,
            slabs,
            M,
            N,
            k_slab,
            a.stride(0),
            a.stride(1),
            b_view.stride(0),
            b_view.stride(1),
            slabs.stride(0),
            slabs.stride(1),
            slabs.stride(2),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=block_k,
            GROUP_M=4,
            EVICT_B=evict_b,
            B_K_CONTIG=w_nk.is_contiguous(),
            HAS_BIAS=False,
            USE_IEEE_FP32=use_ieee_fp32,
            OUT_MODE=0,
            num_warps=nw,
            num_stages=ns,
        )
        return slabs

    a_f32 = a.float()
    w_f32 = w_nk.float()
    bk = min(block_k, k_slab)
    slabs = torch.empty((n_local_slabs, M, N), device=a.device, dtype=torch.float32)
    for s in range(n_local_slabs):
        lo = s * k_slab
        hi = lo + k_slab
        acc = torch.zeros((M, N), device=a.device, dtype=torch.float32)
        for k0 in range(lo, hi, bk):
            k1 = min(k0 + bk, hi)
            for kk in range(k0, k1):
                acc = acc + a_f32[:, kk : kk + 1] * w_f32[:, kk : kk + 1].t()
        slabs[s] = acc
    return slabs


class CanonicalRMSNorm(nn.Module):
    """Batch-invariant and TP-invariant FP32 RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            fio_ops = _try_get_cuda_ops()
            if fio_ops is not None and hasattr(fio_ops, "batch_invariant_rmsnorm"):
                return fio_ops.batch_invariant_rmsnorm(x, self.weight, eps=self.eps)
        x_f32 = x.float()
        w_f32 = self.weight.float()
        sq_sum = (x_f32 * x_f32).sum(dim=-1, keepdim=True)
        inv_rms = 1.0 / torch.sqrt(sq_sum / float(self.dim) + self.eps)
        return (x_f32 * inv_rms * w_f32).to(x.dtype)


class _CopyToModelParallelRegionFn(torch.autograd.Function):
    """Megatron-style `f`: identity forward, unconstrained `dist.all_reduce` backward across TP ranks."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_in = grad_out.clone()
        dist.all_reduce(grad_in, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_in, None


class _ReduceFromModelParallelRegionFn(torch.autograd.Function):
    """Megatron-style `g`: canonical butterfly AllReduce forward, identity backward across TP ranks."""

    @staticmethod
    def forward(
        ctx,
        partial_f32: torch.Tensor,
        oneshot: NVLinkOneShotButterfly | None,
        group: dist.ProcessGroup | None,
        algo: Literal["auto", "recursive_doubling", "rabenseifner", "allgather_bfly"],
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        del ctx
        with torch.no_grad():
            if oneshot is not None:
                return oneshot.allreduce(partial_f32, out_dtype=out_dtype)
            return canonical_nvlink_butterfly_allreduce_fp32(partial_f32, group=group, algo=algo).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        del ctx
        return grad_out.to(torch.float32), None, None, None, None


class _RowParallelLinearFn(torch.autograd.Function):
    """
    Asymmetric autograd for `RowParallelLinear`:
      - Forward runs bit-exact Strahler/Triton butterfly local partial + canonical butterfly
        AllReduce (`KL = 0` primal across `TP in {1, 2, 4, 8, 16}`).
      - Backward computes `dX_shard = dY @ W_r`, `dW_r = dY^T @ X_shard`, and `dBias = sum(dY)`
        via unconstrained cuBLAS `torch.matmul` (the exact adjoint of `AllReduce(sum)` is identity).
    """

    @staticmethod
    def forward(
        ctx,
        x_shard: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        module: RowParallelLinear,
        skip_allreduce: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            partial_f32 = module.forward_local_partial_fp32(x_shard)
            out = module.reduce_partial(partial_f32, out_dtype=x_shard.dtype, skip_allreduce=skip_allreduce)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(x_shard, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_shard, weight = ctx.saved_tensors
        grad_x, grad_w, grad_bias = cublas_linear_backward(
            grad_out,
            x_shard,
            weight,
            needs_x=ctx.needs_input_grad[0],
            needs_w=ctx.needs_input_grad[1],
            needs_bias=ctx.needs_input_grad[2],
            bias_dtype=ctx.bias_dtype,
        )
        return grad_x, grad_w, grad_bias, None, None


class ColumnParallelLinear(nn.Module):
    """
    Column-Parallel Linear layer (``Y_r = X @ W_r^T``).

    ``in_features`` (reduction dimension ``K``) is NEVER split across TP ranks,
    so every rank computes the exact same K-reduction as ``TP = 1``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_size: int = 1,
        rank: int = 0,
        bias: bool = False,
        block_k: int = CANONICAL_BK,
        group: dist.ProcessGroup | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert out_features % tp_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.tp_size = tp_size
        self.rank = rank
        self.out_features_per_partition = out_features // tp_size
        self.block_k = block_k
        self.group = group
        self.weight = nn.Parameter(torch.empty((self.out_features_per_partition, in_features), dtype=dtype))
        self.bias = (
            nn.Parameter(torch.zeros((self.out_features_per_partition,), dtype=dtype)) if bias else None
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))

    @torch.no_grad()
    def load_from_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    ) -> None:
        assert full_weight.shape == (self.out_features, self.in_features)
        lo = self.rank * self.out_features_per_partition
        hi = lo + self.out_features_per_partition
        self.weight.copy_(full_weight[lo:hi, :])
        if self.bias is not None and full_bias is not None:
            self.bias.copy_(full_bias[lo:hi])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.tp_size > 1
            and torch.is_grad_enabled()
            and x.requires_grad
            and dist.is_available()
            and dist.is_initialized()
        ):
            x = _CopyToModelParallelRegionFn.apply(x, self.group)
        orig_shape = x.shape
        x2 = x.contiguous().view(-1, self.in_features)
        out = _tp_slab_bfly_gemm(
            x2,
            self.weight,
            n_local_slabs=1,
            out_dtype=x.dtype,
            bias=self.bias,
            block_k=self.block_k,
        )
        return out.view(*orig_shape[:-1], self.out_features_per_partition)


class RowParallelLinear(nn.Module):
    """
    TP-Invariant Row-Parallel Linear layer (``Y = AllReduce_bfly(X_r @ W_r^T)``).

    Splits ``in_features`` globally into ``n_slabs_global`` canonical K-slabs
    (``n_local = n_slabs_global // tp_size``), folds locally via depth-``log2(n_local)``
    FP32 binary butterfly, and completes the remaining ``log2(tp_size)`` tree
    levels across ranks via :class:`NVLinkOneShotButterfly` or
    :func:`canonical_nvlink_butterfly_allreduce_fp32`.

    Guarantees **0.0 ULP** bitwise equality across ``TP in {1, 2, 4, 8, ...}``
    dividing ``n_slabs_global``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_size: int = 1,
        rank: int = 0,
        n_slabs_global: int = 8,
        bias: bool = False,
        block_k: int = CANONICAL_BK,
        group: dist.ProcessGroup | None = None,
        oneshot: NVLinkOneShotButterfly | None = None,
        collective_algo: Literal["auto", "recursive_doubling", "rabenseifner", "allgather_bfly"] = "auto",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert in_features % tp_size == 0
        assert n_slabs_global % tp_size == 0
        assert (n_slabs_global & (n_slabs_global - 1)) == 0
        assert (in_features // tp_size) % (n_slabs_global // tp_size) == 0

        self.in_features = in_features
        self.out_features = out_features
        self.tp_size = tp_size
        self.rank = rank
        self.in_features_per_partition = in_features // tp_size
        self.n_slabs_global = n_slabs_global
        self.n_local_slabs = n_slabs_global // tp_size
        self.block_k = block_k
        self.group = group
        self.oneshot = oneshot
        self.collective_algo = collective_algo

        self.weight = nn.Parameter(torch.empty((out_features, self.in_features_per_partition), dtype=dtype))
        self.bias = nn.Parameter(torch.zeros((out_features,), dtype=dtype)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))

    @torch.no_grad()
    def load_from_full_weight(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    ) -> None:
        assert full_weight.shape == (self.out_features, self.in_features)
        lo = self.rank * self.in_features_per_partition
        hi = lo + self.in_features_per_partition
        self.weight.copy_(full_weight[:, lo:hi])
        if self.bias is not None and full_bias is not None:
            self.bias.copy_(full_bias)

    def forward_local_partial_fp32(self, x_shard: torch.Tensor) -> torch.Tensor:
        """Compute local canonical butterfly-folded FP32 partial before inter-rank AllReduce."""
        orig_shape = x_shard.shape
        x2 = x_shard.contiguous().view(-1, self.in_features_per_partition)
        folded = _tp_slab_bfly_gemm(
            x2,
            self.weight,
            n_local_slabs=self.n_local_slabs,
            out_dtype=torch.float32,
            bias=None,
            block_k=self.block_k,
        )
        return folded.view(*orig_shape[:-1], self.out_features)

    def reduce_partial(
        self,
        partial_f32: torch.Tensor,
        out_dtype: torch.dtype,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        """Complete inter-rank butterfly AllReduce (if ``tp_size > 1``) + optional bias + cast."""
        if skip_allreduce or self.tp_size == 1:
            out_f32 = partial_f32
        elif torch.is_grad_enabled() and partial_f32.requires_grad:
            target_dt = out_dtype if self.bias is None else torch.float32
            reduced = _ReduceFromModelParallelRegionFn.apply(
                partial_f32, self.oneshot, self.group, self.collective_algo, target_dt
            )
            if self.bias is None:
                return reduced
            out_f32 = reduced
        elif self.oneshot is not None:
            if self.bias is None:
                return self.oneshot.allreduce(partial_f32, out_dtype=out_dtype)
            out_f32 = self.oneshot.allreduce(partial_f32, out_dtype=torch.float32)
        else:
            out_f32 = canonical_nvlink_butterfly_allreduce_fp32(
                partial_f32, group=self.group, algo=self.collective_algo
            )
        if self.bias is not None:
            out_f32 = out_f32 + self.bias.float()
        return out_f32.to(out_dtype)

    def forward(
        self,
        x_shard: torch.Tensor,
        skip_allreduce: bool = False,
    ) -> torch.Tensor:
        if (skip_allreduce is False) and (self.tp_size == 1):
            orig_shape = x_shard.shape
            x2 = x_shard.contiguous().view(-1, self.in_features_per_partition)
            out = _tp_slab_bfly_gemm(
                x2,
                self.weight,
                n_local_slabs=self.n_local_slabs,
                out_dtype=x_shard.dtype,
                bias=self.bias,
                block_k=self.block_k,
            )
            return out.view(*orig_shape[:-1], self.out_features)
        if torch.is_grad_enabled() and (
            x_shard.requires_grad
            or self.weight.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        ):
            return _RowParallelLinearFn.apply(x_shard, self.weight, self.bias, self, skip_allreduce)
        partial_f32 = self.forward_local_partial_fp32(x_shard)
        return self.reduce_partial(partial_f32, out_dtype=x_shard.dtype, skip_allreduce=skip_allreduce)


class CanonicalTPTransformerBlock(nn.Module):
    """
    TP-Invariant Pre-Norm Transformer Block (GQA Causal Self-Attention + SwiGLU MLP).

    When ``skip_allreduce=True`` is passed, returns local FP32 partials for the
    attention output projection and FFN down projection (useful for single-process
    simulated multi-shard parity testing on CPU).
    """

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        n_heads: int,
        n_kv_heads: int,
        tp_size: int = 1,
        rank: int = 0,
        n_slabs_global: int = 8,
        eps: float = 1e-6,
        block_k: int = CANONICAL_BK,
        group: dist.ProcessGroup | None = None,
        oneshot: NVLinkOneShotButterfly | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        assert dim % n_heads == 0
        assert n_heads % tp_size == 0 and n_kv_heads % tp_size == 0
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.tp_size = tp_size
        self.rank = rank
        self.n_heads_local = n_heads // tp_size
        self.n_kv_heads_local = n_kv_heads // tp_size
        self.gqa_ratio = self.n_heads_local // self.n_kv_heads_local

        self.norm1 = CanonicalRMSNorm(dim, eps=eps, dtype=dtype)
        self.wq = ColumnParallelLinear(dim, dim, tp_size=tp_size, rank=rank, block_k=block_k, group=group, dtype=dtype)
        self.wk = ColumnParallelLinear(
            dim, n_kv_heads * self.head_dim, tp_size=tp_size, rank=rank, block_k=block_k, group=group, dtype=dtype
        )
        self.wv = ColumnParallelLinear(
            dim, n_kv_heads * self.head_dim, tp_size=tp_size, rank=rank, block_k=block_k, group=group, dtype=dtype
        )
        self.wo = RowParallelLinear(
            dim,
            dim,
            tp_size=tp_size,
            rank=rank,
            n_slabs_global=n_slabs_global,
            block_k=block_k,
            group=group,
            oneshot=oneshot,
            dtype=dtype,
        )

        self.norm2 = CanonicalRMSNorm(dim, eps=eps, dtype=dtype)
        self.wgate = ColumnParallelLinear(
            dim, ffn_dim, tp_size=tp_size, rank=rank, block_k=block_k, group=group, dtype=dtype
        )
        self.wup = ColumnParallelLinear(
            dim, ffn_dim, tp_size=tp_size, rank=rank, block_k=block_k, group=group, dtype=dtype
        )
        self.wdown = RowParallelLinear(
            ffn_dim,
            dim,
            tp_size=tp_size,
            rank=rank,
            n_slabs_global=n_slabs_global,
            block_k=block_k,
            group=group,
            oneshot=oneshot,
            dtype=dtype,
        )

    @torch.no_grad()
    def load_from_full_state(self, state: dict[str, torch.Tensor]) -> None:
        self.norm1.weight.copy_(state["norm1"])
        self.wq.load_from_full_weight(state["wq"])
        self.wk.load_from_full_weight(state["wk"])
        self.wv.load_from_full_weight(state["wv"])
        self.wo.load_from_full_weight(state["wo"])
        self.norm2.weight.copy_(state["norm2"])
        self.wgate.load_from_full_weight(state["wgate"])
        self.wup.load_from_full_weight(state["wup"])
        self.wdown.load_from_full_weight(state["wdown"])

    def _canonical_causal_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos_start: int = 0,
    ) -> torch.Tensor:
        """
        Strict per-query, per-head causal attention in FP32 (independent of batch size
        and TP rank since attention heads are completely uncoupled across shards).
        """
        B, T_q, H_q, D_h = q.shape
        T_kv = k.shape[1]
        scale = 1.0 / math.sqrt(D_h)

        if HAS_TRITON and q.is_cuda and not (q.requires_grad or k.requires_grad or v.requires_grad):
            out = torch.empty_like(q)
            block_d = _next_pow2(D_h, min_val=16)
            _tp_causal_attn_kernel[(B, T_q, H_q)](
                q,
                k,
                v,
                out,
                T_q,
                T_kv,
                pos_start,
                self.gqa_ratio,
                scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                BLOCK_KV=32,
                BLOCK_D=block_d,
                D_H=D_h,
                OUT_MODE=_dtype_out_mode(q.dtype),
                num_warps=4,
            )
            return out

        qf = q.float()
        kf = k.float()
        vf = v.float()
        out_cpu = torch.empty_like(qf)

        for b in range(B):
            for h in range(H_q):
                h_kv = h // self.gqa_ratio
                for t in range(T_q):
                    end_pos = min(T_kv, pos_start + t + 1)
                    q_vec = qf[b, t, h]
                    k_ctx = kf[b, :end_pos, h_kv]
                    v_ctx = vf[b, :end_pos, h_kv]
                    scores = (k_ctx * q_vec[None, :]).sum(dim=-1) * scale
                    m = scores.max()
                    p = torch.exp(scores - m)
                    l_sum = p.sum()
                    out_cpu[b, t, h] = (p[:, None] * v_ctx).sum(dim=0) / l_sum
        return out_cpu.to(q.dtype)

    def forward_attention_partial_fp32(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_heads_local, self.head_dim)
        k = self.wk(h).view(B, T, self.n_kv_heads_local, self.head_dim)
        v = self.wv(h).view(B, T, self.n_kv_heads_local, self.head_dim)
        attn = self._canonical_causal_attention(q, k, v).reshape(B, T, self.n_heads_local * self.head_dim)
        return self.wo.forward_local_partial_fp32(attn)

    def forward_ffn_partial_fp32(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x)
        gate = self.wgate(h).float()
        up = self.wup(h).float()
        act = (F.silu(gate) * up).to(x.dtype)
        return self.wdown.forward_local_partial_fp32(act)

    def forward(self, x: torch.Tensor, skip_allreduce: bool = False) -> torch.Tensor:
        if (skip_allreduce is False) and (self.tp_size == 1):
            B, T, _ = x.shape
            h = self.norm1(x)
            q = self.wq(h).view(B, T, self.n_heads_local, self.head_dim)
            k = self.wk(h).view(B, T, self.n_kv_heads_local, self.head_dim)
            v = self.wv(h).view(B, T, self.n_kv_heads_local, self.head_dim)
            attn = self._canonical_causal_attention(q, k, v).reshape(B, T, self.n_heads_local * self.head_dim)
            x = x + self.wo(attn)
            h2 = self.norm2(x)
            gate = self.wgate(h2).float()
            up = self.wup(h2).float()
            act = (F.silu(gate) * up).to(x.dtype)
            return x + self.wdown(act)

        o_part = self.forward_attention_partial_fp32(x)
        x = x + self.wo.reduce_partial(o_part, out_dtype=x.dtype, skip_allreduce=skip_allreduce)
        d_part = self.forward_ffn_partial_fp32(x)
        return x + self.wdown.reduce_partial(d_part, out_dtype=x.dtype, skip_allreduce=skip_allreduce)
