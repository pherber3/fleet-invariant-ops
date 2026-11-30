"""
CUDAGraph-Captured TP-Invariant Qwen3 Rollout Decode & Cross-Fleet RL Parity Engine
===================================================================================

Provides :class:`CUDAGraphTPQwen3Engine` for bit-exact disaggregated cross-fleet RLVR
between ``2x H100 (TP=2)`` CUDA-Graph autoregressive decode and ``1x B200 (TP=1)``
batched prefill LoRA training (``0`` FP32 bit flips, ``KL === 0.0``, ``IS === 1.0``):

- **Merged ColumnParallel GEMMs** (`[W_q_shard; W_k_shard; W_v_shard]` and
  `[W_gate_shard; W_up_shard]`): fixed `n_slabs` independent of `TP` and batch
  size `M`, cutting GEMM launches per layer from 7 to 4 while preserving bitwise
  `TP = 1 == TP = 2 == TP = 4` parity.
- **16-Slab RowParallel Butterfly GEMMs** (`o_proj`, `down_proj`): exact 16-leaf
  IEEE `.rn` FP32 binary butterfly tree split across intra-rank slabs
  (`16 // tp_size`) and inter-rank :class:`NVLinkOneShotButterfly` P2P IPC.
- **Fused QKV-Norm-RoPE-Scatter & Batched BI-FlashDecode**: identical Triton PTX
  and `page_size = 64` causal online-softmax tree across `T = 1` CUDA-Graph decode
  and `T = S_full` batched prefill (with full autograd support for LoRA training).
- **Unmerged-Exact CUDAGraph LoRA** (``lora_mode="unmerged_exact"``, default; optional
  ``lora_mode="folded_ste"``): evaluates canonical K-slab FP32 ``h = X @ A^T`` and
  sequential-``r`` ``.rn`` FP32 ``scale * (h @ B^T)`` added directly to the FP32 base
  projection output before BF16 rounding. Eliminates the BF16 weight-folding dead-zone
  at small RL learning rates (``|lora_B| = 1e-6``), preserves exact analytical LoRA
  autograd with zero STE, requires zero ``CUDAGraph`` recaptures across RL steps via
  in-place static buffer updates, and maintains 0-bit ``TP=2 == TP=1`` parity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .._prim_rn import HAS_TRITON, _next_pow2
from ..attention import CANONICAL_ATTENTION_BLOCK_SIZE
from ..gemm import (
    HAS_HOST_TMA,
    _get_dev_meta,
    _is_stream_capturing,
    init_fleet_invariant_ops,
)
from ..reductions import (
    batch_invariant_log_softmax,
    batch_invariant_rmsnorm,
    batch_invariant_swiglu,
)
from ..slab_plan import CANONICAL_BK
from .canonical_allreduce import (
    canonical_butterfly_fold_slabs,
    canonical_nvlink_butterfly_allreduce_fp32,
)
from .nvlink_oneshot_ipc import NVLinkOneShotButterfly
from .tp_layers import _dtype_out_mode

if HAS_TRITON:
    import triton
    import triton.language as tl

    from .._prim_rn import (
        _exp_f32,
        _fadd_rn,
        _fdiv_rn,
        _fmul_rn,
        _fsqrt_rn,
        _fsub_rn,
        _log_f32,
        _reduce_sum_axis1_rn,
    )
    from ..gemm import TensorDescriptor
    from .tp_layers import _tp_slab_gemm_kernel, _tp_tma_bfly_gemm_kernel


# ==============================================================================
# 1. Canonical Bit-Exact Triton Kernels (Decode CUDAGraph == Prefill Autograd)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _qk_norm_rope_pair_rn(
        row_ptr,
        norm_w_ptr,
        cos_row_ptr,
        sin_row_ptr,
        half_offs,
        h_mask,
        eps,
        D_H: tl.constexpr,
        HALF_D: tl.constexpr,
        HAS_QK_NORM: tl.constexpr,
        OUT_MODE: tl.constexpr,
    ):
        x0 = tl.load(row_ptr + half_offs, mask=h_mask, other=0.0).to(tl.float32)
        x1 = tl.load(row_ptr + HALF_D + half_offs, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_QK_NORM:
            d_h_f32 = tl.full((), D_H, dtype=tl.float32)
            sq0 = tl.reduce(tl.where(h_mask, _fmul_rn(x0, x0), -0.0), axis=0, combine_fn=_fadd_rn)
            sq1 = tl.reduce(tl.where(h_mask, _fmul_rn(x1, x1), -0.0), axis=0, combine_fn=_fadd_rn)
            inv = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(_fdiv_rn(_fadd_rn(sq0, sq1), d_h_f32), eps)))
            w0 = tl.load(norm_w_ptr + half_offs, mask=h_mask, other=0.0).to(tl.float32)
            w1 = tl.load(norm_w_ptr + HALF_D + half_offs, mask=h_mask, other=0.0).to(tl.float32)
            y0_raw = _fmul_rn(_fmul_rn(x0, inv), w0)
            y1_raw = _fmul_rn(_fmul_rn(x1, inv), w1)
            if OUT_MODE == 1:
                y0 = y0_raw.to(tl.bfloat16).to(tl.float32)
                y1 = y1_raw.to(tl.bfloat16).to(tl.float32)
            elif OUT_MODE == 2:
                y0 = y0_raw.to(tl.float16).to(tl.float32)
                y1 = y1_raw.to(tl.float16).to(tl.float32)
            else:
                y0 = y0_raw
                y1 = y1_raw
        else:
            y0 = x0
            y1 = x1
        c = tl.load(cos_row_ptr + half_offs, mask=h_mask, other=1.0).to(tl.float32)
        s = tl.load(sin_row_ptr + half_offs, mask=h_mask, other=0.0).to(tl.float32)
        r0 = _fsub_rn(_fmul_rn(y0, c), _fmul_rn(y1, s))
        r1 = _fadd_rn(_fmul_rn(y1, c), _fmul_rn(y0, s))
        return r0, r1

    @triton.jit
    def _store_rope_pair_out_mode(
        dst_base,
        half_offs,
        stride_d,
        r0,
        r1,
        h_mask,
        HALF_D: tl.constexpr,
        OUT_MODE: tl.constexpr,
    ):
        if OUT_MODE == 1:
            tl.store(dst_base + half_offs * stride_d, r0.to(tl.bfloat16), mask=h_mask)
            tl.store(dst_base + (HALF_D + half_offs) * stride_d, r1.to(tl.bfloat16), mask=h_mask)
        elif OUT_MODE == 2:
            tl.store(dst_base + half_offs * stride_d, r0.to(tl.float16), mask=h_mask)
            tl.store(dst_base + (HALF_D + half_offs) * stride_d, r1.to(tl.float16), mask=h_mask)
        else:
            tl.store(dst_base + half_offs * stride_d, r0, mask=h_mask)
            tl.store(dst_base + (HALF_D + half_offs) * stride_d, r1, mask=h_mask)

    @triton.jit
    def _cg_qkv_norm_rope_scatter_kernel(
        qkv_ptr,          # [B * T, (H_q + 2 * H_kv) * D_H]
        q_norm_w_ptr,     # [D_H]
        k_norm_w_ptr,     # [D_H]
        cos_ptr,          # [max_seq_len, HALF_D]
        sin_ptr,          # [max_seq_len, HALF_D]
        pos_base_ptr,     # [B] int32 (cache slot for t=0)
        kv_start_ptr,     # [B] int32 (first non-pad token slot for RoPE offset)
        q_out_ptr,        # [B, H_kv, T, G, D_H]
        k_out_ptr,        # [B, H_kv, T_cap, D_H]
        v_out_ptr,        # [B, H_kv, T_cap, D_H]
        stride_qkv_m,
        stride_cos_p,
        stride_qb, stride_qh, stride_qt, stride_qg, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        T,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G_LEN: tl.constexpr,
        D_H: tl.constexpr,
        HALF_D: tl.constexpr,
        HALF_BLOCK: tl.constexpr,
        HAS_QK_NORM: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0: fp32, 1: bf16, 2: fp16
    ):
        """
        Fused QKV slice + exact head RMSNorm + exact `.rn` RoPE + KV-cache scatter.
        Identical PTX across `T = 1` CUDAGraph decode and `T = S_full` batched prefill.
        """
        b = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        h_tot = tl.program_id(2)

        row_ptr = qkv_ptr + (b * T + t) * stride_qkv_m
        half_offs = tl.arange(0, HALF_BLOCK)
        h_mask = half_offs < HALF_D

        pos_b = tl.load(pos_base_ptr + b).to(tl.int64) + t
        kv_start_b = tl.load(kv_start_ptr + b).to(tl.int64)
        rope_pos = tl.maximum(pos_b - kv_start_b, 0)
        cos_row_ptr = cos_ptr + rope_pos * stride_cos_p
        sin_row_ptr = sin_ptr + rope_pos * stride_cos_p

        if h_tot < H_Q:
            r0, r1 = _qk_norm_rope_pair_rn(
                row_ptr + h_tot * D_H,
                q_norm_w_ptr,
                cos_row_ptr,
                sin_row_ptr,
                half_offs,
                h_mask,
                eps,
                D_H,
                HALF_D,
                HAS_QK_NORM,
                OUT_MODE,
            )
            h_kv = h_tot // G_LEN
            g_idx = h_tot % G_LEN
            q_base = q_out_ptr + b * stride_qb + h_kv * stride_qh + t * stride_qt + g_idx * stride_qg
            _store_rope_pair_out_mode(q_base, half_offs, stride_qd, r0, r1, h_mask, HALF_D, OUT_MODE)
        elif h_tot < H_Q + H_KV:
            h_kv = h_tot - H_Q
            r0, r1 = _qk_norm_rope_pair_rn(
                row_ptr + (H_Q + h_kv) * D_H,
                k_norm_w_ptr,
                cos_row_ptr,
                sin_row_ptr,
                half_offs,
                h_mask,
                eps,
                D_H,
                HALF_D,
                HAS_QK_NORM,
                OUT_MODE,
            )
            k_base = k_out_ptr + b * stride_kb + h_kv * stride_kh + pos_b * stride_kt
            _store_rope_pair_out_mode(k_base, half_offs, stride_kd, r0, r1, h_mask, HALF_D, OUT_MODE)
        else:
            h_kv = h_tot - H_Q - H_KV
            col_base = (H_Q + H_KV + h_kv) * D_H
            v0 = tl.load(row_ptr + col_base + half_offs, mask=h_mask, other=0.0)
            v1 = tl.load(row_ptr + col_base + HALF_D + half_offs, mask=h_mask, other=0.0)
            v_base = v_out_ptr + b * stride_vb + h_kv * stride_vh + pos_b * stride_vt
            tl.store(v_base + half_offs * stride_vd, v0, mask=h_mask)
            tl.store(v_base + (HALF_D + half_offs) * stride_vd, v1, mask=h_mask)

    @triton.jit
    def _cg_batched_bi_flashdecode_kernel(
        Q_ptr,            # [B, H_kv, S, G, D_h]
        K_ptr,            # [B, H_kv, T_cap, D_h]
        V_ptr,            # [B, H_kv, T_cap, D_h]
        Q_pos_base_ptr,   # [B] int32 (causal pos for slot s=0)
        KV_start_ptr,     # [B] int32 (first non-pad token index for left-padding)
        Out_ptr,          # [B, S, H_kv, G, D_h]
        LSE_ptr,          # [B, H_kv, G, S] fp32 (written iff SAVE_LSE)
        stride_qb, stride_qh, stride_qs, stride_qg, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ob, stride_os, stride_oh, stride_og, stride_od,
        stride_lb, stride_lh, stride_lg, stride_ls,
        sm_scale,
        H_KV: tl.constexpr,
        N_PAGES_TOT: tl.constexpr,
        G_LEN: tl.constexpr,
        NUM_G_CHUNKS: tl.constexpr,
        BLOCK_M: tl.constexpr,   # Fixed 16 across S=1 decode and S>1 prefill
        BLOCK_N: tl.constexpr,   # Fixed 64 page size
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0: fp32, 1: bf16, 2: fp16
    ):
        """
        Batched single-launch BI-FlashDecode (`BLOCK_M = 16`, `BLOCK_N = 64` page size).
        Strictly 0-bit identical between `S = 1` CUDAGraph decode and `S = T_full` prefill.
        """
        pid_bh = tl.program_id(0).to(tl.int64)
        b_idx = pid_bh // H_KV
        h_idx = pid_bh % H_KV

        pid2 = tl.program_id(1)
        s_idx = pid2 // NUM_G_CHUNKS
        g_chunk = pid2 % NUM_G_CHUNKS

        g_offs = g_chunk * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        n_offs = tl.arange(0, BLOCK_N)
        g_mask = g_offs < G_LEN
        d_mask = d_offs < D_H
        gd_mask = g_mask[:, None] & d_mask[None, :]
        kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]

        q_ptrs = (
            Q_ptr
            + b_idx * stride_qb
            + h_idx * stride_qh
            + s_idx * stride_qs
            + g_offs[:, None] * stride_qg
            + d_offs[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=gd_mask, other=0.0)
        q_pos = tl.load(Q_pos_base_ptr + b_idx) + s_idx
        kv_start = tl.load(KV_start_ptr + b_idx)

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + b_idx * stride_kb + h_idx * stride_kh
        v_base = V_ptr + b_idx * stride_vb + h_idx * stride_vh

        for p in range(N_PAGES_TOT):
            t0 = p * BLOCK_N
            if (t0 <= q_pos) and (t0 + BLOCK_N > kv_start):
                k_pos = t0 + n_offs
                k_ptrs = k_base + k_pos[:, None] * stride_kt + d_offs[None, :] * stride_kd
                v_ptrs = v_base + k_pos[:, None] * stride_vt + d_offs[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
                causal = (k_pos[None, :] <= q_pos) & (k_pos[None, :] >= kv_start) & g_mask[:, None]
                qk = tl.where(causal, qk, -1.0e30)

                m_p = tl.max(qk, axis=1)
                p_valid = m_p > -1.0e20
                m_p_safe = tl.where(p_valid, m_p, 0.0)
                p_exp = tl.where(causal, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
                l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

                m_new = tl.maximum(m_i, m_p)
                alpha = tl.where(m_new > -1.0e20, _exp_f32(_fsub_rn(m_i, m_new)), 0.0)
                beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p, m_new)), 0.0)
                l_new = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                if OUT_MODE == 1:
                    p_scaled = _fmul_rn(p_exp, beta[:, None]).to(tl.bfloat16)
                elif OUT_MODE == 2:
                    p_scaled = _fmul_rn(p_exp, beta[:, None]).to(tl.float16)
                else:
                    p_scaled = _fmul_rn(p_exp, beta[:, None])
                acc = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))
                m_i = m_new
                l_i = l_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
        out_tile = _fmul_rn(acc, inv_l[:, None])

        o_ptrs = (
            Out_ptr
            + b_idx * stride_ob
            + s_idx * stride_os
            + h_idx * stride_oh
            + g_offs[:, None] * stride_og
            + d_offs[None, :] * stride_od
        )
        if OUT_MODE == 1:
            tl.store(o_ptrs, out_tile.to(tl.bfloat16), mask=gd_mask)
        elif OUT_MODE == 2:
            tl.store(o_ptrs, out_tile.to(tl.float16), mask=gd_mask)
        else:
            tl.store(o_ptrs, out_tile, mask=gd_mask)

        if SAVE_LSE:
            lse_val = tl.where(has_any, _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))), -1.0e30)
            l_ptrs = LSE_ptr + b_idx * stride_lb + h_idx * stride_lh + g_offs * stride_lg + s_idx * stride_ls
            tl.store(l_ptrs, lse_val, mask=g_mask)

    @triton.jit
    def _cg_lora_one_slab_rn(
        x_ptr,
        a_ptr,
        m_offs,
        m_mask,
        r_idx,
        s_idx,
        K_slab,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Exact IEEE `.rn` FP32 K-slab reduction `sum_{k in slab s} x[m, k] * A[r, k]`."""
        k_start = s_idx * K_slab
        n_kt = tl.cdiv(K_slab, BLOCK_K)
        acc = tl.full((BLOCK_M,), -0.0, dtype=tl.float32)
        for kt in range(n_kt):
            k_rel = kt * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_rel < K_slab
            k_glob = (k_start + k_rel).to(tl.int64)
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_glob[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            a_vec = tl.load(
                a_ptr + r_idx * stride_ar + k_glob * stride_ak,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(k_mask[None, :], _fmul_rn(x_tile, a_vec[None, :]), -0.0)
            tile_sum = _reduce_sum_axis1_rn(prod, BLOCK_M, BLOCK_K)
            acc = _fadd_rn(acc, tile_sum)
        return acc

    @triton.jit
    def _lora_pair_rn(
        x_ptr,
        a_ptr,
        m_offs,
        m_mask,
        r_idx,
        base_s: tl.constexpr,
        K_slab,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        s0 = _cg_lora_one_slab_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 0, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        s1 = _cg_lora_one_slab_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 1, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        return _fadd_rn(s0, s1)

    @triton.jit
    def _lora_quad_rn(
        x_ptr,
        a_ptr,
        m_offs,
        m_mask,
        r_idx,
        base_s: tl.constexpr,
        K_slab,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        p0 = _lora_pair_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 0, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        p1 = _lora_pair_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 2, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        return _fadd_rn(p0, p1)

    @triton.jit
    def _lora_oct_rn(
        x_ptr,
        a_ptr,
        m_offs,
        m_mask,
        r_idx,
        base_s: tl.constexpr,
        K_slab,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        q0 = _lora_quad_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 0, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        q1 = _lora_quad_rn(
            x_ptr, a_ptr, m_offs, m_mask, r_idx, base_s + 4, K_slab,
            stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
        )
        return _fadd_rn(q0, q1)

    @triton.jit
    def _cg_lora_k_bfly_rn_kernel(
        x_ptr,
        a_ptr,
        out_ptr,
        M,
        K_slab,
        stride_xm,
        stride_xk,
        stride_ar,
        stride_ak,
        stride_om,
        stride_or,
        N_LOCAL_SLABS: tl.constexpr,  # 1, 2, 4, 8, or 16
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Single-launch zero-workspace canonical K-slab butterfly reduction for unmerged-exact
        LoRA `h = x.float() @ lora_A.T` (`[M, R_tot]` FP32).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        r_idx = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M

        if N_LOCAL_SLABS == 1:
            res = _cg_lora_one_slab_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 0, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
        elif N_LOCAL_SLABS == 2:
            res = _lora_pair_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 0, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
        elif N_LOCAL_SLABS == 4:
            res = _lora_quad_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 0, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
        elif N_LOCAL_SLABS == 8:
            res = _lora_oct_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 0, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
        else:
            oct0 = _lora_oct_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 0, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
            oct1 = _lora_oct_rn(
                x_ptr, a_ptr, m_offs, m_mask, r_idx, 8, K_slab,
                stride_xm, stride_xk, stride_ar, stride_ak, BLOCK_M, BLOCK_K,
            )
            res = _fadd_rn(oct0, oct1)

        tl.store(out_ptr + m_offs * stride_om + r_idx * stride_or, res, mask=m_mask)

    @triton.jit
    def _cg_lora_up_add_cast_kernel(
        y_base_ptr,     # [M, N_tot] fp32
        h_ptr,          # [M, n_subs * R_MAX] fp32
        b_ptr,          # [N_tot, R_MAX] fp32
        sub_id_ptr,     # [N_tot] int32 (-1 if inactive, else 0..2)
        scale_ptr,      # [N_tot] fp32
        out_ptr,        # [M, N_tot] out_dtype
        M,
        N_tot,
        stride_ym,
        stride_yn,
        stride_hm,
        stride_hr,
        stride_bn,
        stride_br,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        R_MAX: tl.constexpr,
        OUT_MODE: tl.constexpr,
    ):
        """
        Fused sequential-`r` `.rn` LoRA up-projection + `_fadd_rn` onto FP32 base output
        before BF16 cast (`bf16(_fadd_rn(y_base_fp32, scale * (h @ B.T)))`).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = m_offs < M
        n_mask = n_offs < N_tot
        mn_mask = m_mask[:, None] & n_mask[None, :]

        base_v = tl.load(
            y_base_ptr + m_offs[:, None] * stride_ym + n_offs[None, :] * stride_yn,
            mask=mn_mask,
            other=0.0,
        )
        sub_ids = tl.load(sub_id_ptr + n_offs, mask=n_mask, other=-1)
        scales = tl.load(scale_ptr + n_offs, mask=n_mask, other=0.0)
        active_n = (sub_ids >= 0) & n_mask

        if tl.max(sub_ids, axis=0) >= 0:
            safe_sub = tl.maximum(sub_ids, 0).to(tl.int64)
            acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
            for r in range(R_MAX):
                h_cols = safe_sub * R_MAX + r
                h_vals = tl.load(
                    h_ptr + m_offs[:, None] * stride_hm + h_cols[None, :] * stride_hr,
                    mask=m_mask[:, None] & active_n[None, :],
                    other=0.0,
                )
                b_vals = tl.load(
                    b_ptr + n_offs * stride_bn + r * stride_br,
                    mask=active_n,
                    other=0.0,
                )
                acc = _fadd_rn(acc, _fmul_rn(h_vals, b_vals[None, :]))
            delta = _fmul_rn(acc, scales[None, :])
            eff = tl.where((delta == 0.0) | (~active_n[None, :]), base_v, _fadd_rn(base_v, delta))
        else:
            eff = base_v

        o_ptrs = out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on
        if OUT_MODE == 1:
            tl.store(o_ptrs, eff.to(tl.bfloat16), mask=mn_mask)
        elif OUT_MODE == 2:
            tl.store(o_ptrs, eff.to(tl.float16), mask=mn_mask)
        else:
            tl.store(o_ptrs, eff, mask=mn_mask)

    @triton.jit
    def _cg_lora_fold_weight_kernel(
        base_ptr,
        b_ptr,
        a_ptr,
        out_ptr,
        N,
        K,
        scale,
        stride_bn, stride_bk,
        stride_ln, stride_lr,
        stride_ar, stride_ak,
        stride_on, stride_ok,
        RANK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        OUT_MODE: tl.constexpr,
    ):
        """
        Bit-exact cross-chip & cross-TP LoRA weight folding:
        `W_eff[n, k] = cast(W_base[n, k] + scale * sum_{r=0}^{RANK-1} B[n, r] * A[r, k])`.
        Sequential `.rn` FP32 accumulation over `r` guarantees identical bits on CPU, H100, and B200.
        """
        n_idx = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1)
        k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        base_v = tl.load(base_ptr + n_idx * stride_bn + k_offs * stride_bk, mask=k_mask, other=0.0).to(tl.float32)
        acc = tl.full([BLOCK_K], -0.0, dtype=tl.float32)
        for r in range(RANK):
            b_val = tl.load(b_ptr + n_idx * stride_ln + r * stride_lr).to(tl.float32)
            a_vec = tl.load(a_ptr + r * stride_ar + k_offs * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, _fmul_rn(b_val, a_vec))
        eff = _fadd_rn(base_v, _fmul_rn(acc, scale))

        o_ptrs = out_ptr + n_idx * stride_on + k_offs * stride_ok
        if OUT_MODE == 1:
            tl.store(o_ptrs, eff.to(tl.bfloat16), mask=k_mask)
        elif OUT_MODE == 2:
            tl.store(o_ptrs, eff.to(tl.float16), mask=k_mask)
        else:
            tl.store(o_ptrs, eff, mask=k_mask)


# ==============================================================================
# 2. Core Bit-Exact Operations & Autograd Functions
# ==============================================================================


def _cpu_bfly_gemm(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """Strictly row- and column-independent FP32 slab butterfly GEMM on CPU."""
    M, K_shard = a.shape
    N, K2 = w_nk.shape
    assert K_shard == K2, f"K mismatch: {K_shard} vs {K2}"
    assert K_shard % n_local_slabs == 0, f"K_shard={K_shard} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_shard // n_local_slabs
    orig_device = a.device

    a_np = a.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = w_nk.detach().cpu().to(torch.float32).contiguous().numpy()
    slabs_np = np.empty((n_local_slabs, M, N), dtype=np.float32)

    for s in range(n_local_slabs):
        lo = s * k_slab
        hi = lo + k_slab
        for m in range(M):
            row_a = a_np[m]
            acc = np.full((N,), -0.0, dtype=np.float32)
            for k0 in range(lo, hi, block_k):
                k1 = min(k0 + block_k, hi)
                tile_dot = np.sum(row_a[k0:k1][None, :] * w_np[:, k0:k1], axis=1, dtype=np.float32)
                acc = np.add(acc, tile_dot, dtype=np.float32)
            slabs_np[s, m] = acc

    slabs_t = torch.from_numpy(slabs_np).to(device=orig_device)
    return canonical_butterfly_fold_slabs(
        slabs_t,
        out_dtype=out_dtype,
        bias=bias.detach() if bias is not None else None,
    )


def _select_cg_ldg_tile(M: int, N: int, n_local_slabs: int, use_ieee_fp32: bool) -> tuple[int, int, int, int, int]:
    """Select high-occupancy `(BM, BN, num_warps, num_stages, evict_b)` strictly inside `AtomClass_0`."""
    if use_ieee_fp32:
        bm = 16 if M <= 32 else 64
        bn = 32 if N <= 512 else 64
        return bm, bn, 4, 2, 1 if M <= 64 else 0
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
        # At M=64 decode, keep >=192 CTAs across H100's 132 SMs for full HBM saturation
        if N <= 4096:
            return 64, 64, 4, 4, 1
        return 64, 128, 4, 4, 1
    if M <= 128:
        return (64, 64, 4, 4, 1) if (N <= 4096 and n_local_slabs <= 2) else (64, 128, 4, 4, 1)
    return (128, 128, 8, 3, 0) if N <= 4096 else (128, 256, 8, 3, 0)


def _bfly_gemm(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
    out: torch.Tensor | None = None,
    ws_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Execute canonical K-slab butterfly GEMM `a @ w_nk.T` (`out_dtype`).

    - At `M >= 256` on Hopper/Blackwell (`sm >= 90`): zero-workspace persistent Host-TMA
      in-register butterfly fold (`N_LOCAL_SLABS in {1, 2, 4, 8, 16}`).
    - At `M < 256` (e.g. `M = 64` CUDAGraph decode): high-occupancy 2D-grid LDG slab
      GEMM + single-launch L2 butterfly fold (0 spills, full SM saturation).
    - On CPU: bit-exact row/column-independent FP32 reference.
    """
    M, K_shard = a.shape
    N, K2 = w_nk.shape
    assert K_shard == K2, f"Shape mismatch: a={a.shape}, w_nk={w_nk.shape}"
    assert K_shard % n_local_slabs == 0, f"K_shard={K_shard} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_shard // n_local_slabs

    if M == 0 or N == 0:
        return out if out is not None else torch.empty((M, N), device=a.device, dtype=out_dtype)

    if not a.is_cuda or not HAS_TRITON or a.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        res_cpu = _cpu_bfly_gemm(a, w_nk, n_local_slabs=n_local_slabs, out_dtype=out_dtype, bias=bias, block_k=block_k)
        if out is not None:
            out.copy_(res_cpu)
            return out
        return res_cpu

    if not a.is_contiguous():
        a = a.contiguous()
    if not w_nk.is_contiguous():
        w_nk = w_nk.contiguous()

    sm_num, num_sms = _get_dev_meta(a.device)
    use_ieee_fp32 = a.dtype == torch.float32
    out_mode = _dtype_out_mode(out_dtype)
    has_bias = bias is not None

    # Use persistent Host-TMA butterfly for large-M prefill (M >= 256) or huge-N lm_head (M >= 64, N >= 32768)
    tma_ok = (
        (not use_ieee_fp32)
        and sm_num >= 90
        and HAS_HOST_TMA
        and (k_slab % block_k == 0)
        and (K_shard % 8 == 0)
        and (N % 8 == 0)
        and (M >= 256 or (M >= 64 and N >= 32768 and n_local_slabs == 1))
        and N >= 128
        and n_local_slabs in (1, 2, 4, 8, 16)
    )
    if tma_ok:
        c_out = out if (out is not None and out.is_contiguous() and out.shape == (M, N) and out.dtype == out_dtype) else torch.empty((M, N), device=a.device, dtype=out_dtype)
        if ((a.data_ptr() | w_nk.data_ptr() | c_out.data_ptr()) & 15) == 0:
            slab_tiles = k_slab // block_k
            if n_local_slabs == 16:
                bm, bn, nw, ns, epi, ws_flag = 64, 64, 4, 3, False, False
            elif n_local_slabs == 8:
                bm = 128
                bn = 64 if sm_num >= 100 else 128
                nw = 4 if sm_num >= 100 else 8
                ns = 4
                epi, ws_flag = False, False
            elif n_local_slabs == 4:
                bm, bn = 128, 128
                nw = 4 if sm_num >= 100 else 8
                ns = 4
                epi, ws_flag = False, False
            elif n_local_slabs == 2:
                bm, bn = 128, 128
                nw = 4 if sm_num >= 100 else 8
                ns = 4
                epi, ws_flag = False, True
            else:
                bm = 64 if M <= 64 else 128
                bn = 256 if (M > 64 and N >= 256) else 128
                nw = 4 if (bm == 64 or sm_num >= 100) else 8
                ns = 3 if bn == 256 else 4
                epi = bn == 256 and (N % 256 == 0)
                ws_flag = True

            ad = TensorDescriptor.from_tensor(a, [bm, block_k])
            bd = TensorDescriptor.from_tensor(w_nk, [bn, block_k])
            cd = TensorDescriptor.from_tensor(c_out, [bm, bn // 2] if epi else [bm, bn])
            grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
            _tp_tma_bfly_gemm_kernel[grid](
                ad,
                bd,
                cd,
                bias if bias is not None else c_out,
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
            if out is not None and c_out is not out:
                out.copy_(c_out)
                return out
            return c_out

    bm, bn, nw, ns, evict_b = _select_cg_ldg_tile(M, N, n_local_slabs, use_ieee_fp32)
    b_view = w_nk.t()
    b_k_contig = w_nk.is_contiguous()
    grid_2d = (((M + bm - 1) // bm) * ((N + bn - 1) // bn), n_local_slabs)

    if n_local_slabs == 1:
        c_out = out if (out is not None and out.shape == (M, N) and out.dtype == out_dtype) else torch.empty((M, N), device=a.device, dtype=out_dtype)
        _tp_slab_gemm_kernel[grid_2d](
            a,
            b_view,
            c_out,
            bias if bias is not None else c_out,
            M,
            N,
            k_slab,
            a.stride(0),
            a.stride(1),
            b_view.stride(0),
            b_view.stride(1),
            0,
            c_out.stride(0),
            c_out.stride(1),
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
        return c_out

    need_ws = n_local_slabs * M * N
    if ws_buf is not None and ws_buf.dtype == torch.float32 and ws_buf.numel() >= need_ws:
        ws = ws_buf[:need_ws].view(n_local_slabs, M, N)
    else:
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
    return canonical_butterfly_fold_slabs(
        ws,
        out_dtype=out_dtype,
        bias=bias.detach() if bias is not None else None,
        out=out,
    )


def _lora_fold_weight_inplace(
    base_w: torch.Tensor,
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """
    Bit-exact in-place LoRA folding: `out = cast(base_w + scale * (lora_b @ lora_a))`.
    Produces identical bits on CPU, H100 (TP-sharded), and B200 (TP=1).
    """
    N, K = base_w.shape
    r_b = lora_b.shape[1]
    assert lora_b.shape == (N, r_b) and lora_a.shape == (r_b, K) and out.shape == (N, K)

    if base_w.is_cuda and HAS_TRITON and base_w.dtype in (torch.bfloat16, torch.float16, torch.float32):
        base_c = base_w.contiguous()
        b_c = lora_b.contiguous()
        a_c = lora_a.contiguous()
        block_k = 256 if K >= 256 else _next_pow2(K, min_val=16)
        grid = (N, (K + block_k - 1) // block_k)
        _cg_lora_fold_weight_kernel[grid](
            base_c,
            b_c,
            a_c,
            out,
            N,
            K,
            float(scale),
            base_c.stride(0),
            base_c.stride(1),
            b_c.stride(0),
            b_c.stride(1),
            a_c.stride(0),
            a_c.stride(1),
            out.stride(0),
            out.stride(1),
            RANK=r_b,
            BLOCK_K=block_k,
            OUT_MODE=_dtype_out_mode(out.dtype),
            num_warps=4,
        )
        return out

    # Exact sequential-r FP32 CPU fallback matching Triton `_fadd_rn`/`_fmul_rn`
    base_f = base_w.detach().cpu().to(torch.float32).numpy()
    b_f = lora_b.detach().cpu().to(torch.float32).numpy()
    a_f = lora_a.detach().cpu().to(torch.float32).numpy()
    acc = np.full((N, K), -0.0, dtype=np.float32)
    for r in range(r_b):
        prod = np.multiply(b_f[:, r : r + 1], a_f[r : r + 1, :], dtype=np.float32)
        acc = np.add(acc, prod, dtype=np.float32)
    eff = np.add(base_f, np.multiply(acc, np.float32(scale), dtype=np.float32), dtype=np.float32)
    out.copy_(torch.from_numpy(eff).to(dtype=out.dtype, device=out.device))
    return out


class _CanonicalBflyLinearFn(torch.autograd.Function):
    """
    Autograd-enabled canonical butterfly linear layer with optional merged-slice LoRA.

    Forward uses the exact folded BF16 `w_eff` (0 bit flips vs CUDAGraph TP decode);
    backward computes exact analytical gradients `(dX, dA_i, dB_i)` without
    materializing full `[N, K]` weight gradients.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_eff: torch.Tensor,
        bias: torch.Tensor | None,
        n_local_slabs: int,
        block_k: int,
        lora_meta: tuple[tuple[int, int, float], ...],
        *lora_tensors: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.detach().reshape(-1, orig_shape[-1]).contiguous()
        out_2d = _bfly_gemm(
            x_2d,
            w_eff.detach(),
            n_local_slabs=n_local_slabs,
            out_dtype=x.dtype,
            bias=bias.detach() if bias is not None else None,
            block_k=block_k,
        )
        ctx.save_for_backward(x_2d, w_eff.detach(), *lora_tensors)
        ctx.orig_shape = orig_shape
        ctx.lora_meta = lora_meta
        return out_2d.reshape(*orig_shape[:-1], w_eff.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d = saved[0]
        w_eff = saved[1]
        lora_tensors = saved[2:]
        N = w_eff.shape[0]
        dy_2d = grad_output.detach().reshape(-1, N).contiguous()

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(dy_2d, w_eff).reshape(ctx.orig_shape)

        lora_grads: list[torch.Tensor | None] = [None] * len(lora_tensors)
        if lora_tensors:
            x_f = x_2d.float()
            for idx, (row_lo, row_hi, scale) in enumerate(ctx.lora_meta):
                a_t = lora_tensors[2 * idx]
                b_t = lora_tensors[2 * idx + 1]
                need_a = ctx.needs_input_grad[6 + 2 * idx]
                need_b = ctx.needs_input_grad[6 + 2 * idx + 1]
                if not (need_a or need_b):
                    continue
                dy_sl = dy_2d[:, row_lo:row_hi].float()
                if need_b:
                    xa = x_f @ a_t.detach().float().t()  # [M, r]
                    lora_grads[2 * idx + 1] = (scale * (dy_sl.t() @ xa)).to(b_t.dtype)
                if need_a:
                    dyb = dy_sl @ b_t.detach().float()  # [M, r]
                    lora_grads[2 * idx] = (scale * (dyb.t() @ x_f)).to(a_t.dtype)

        return (grad_x, None, None, None, None, None, *lora_grads)


def _lora_tile_bk(k_slab: int) -> int:
    """Canonical power-of-2 tile width in `{8, 16, 32, 64}` determined solely by `k_slab`."""
    if k_slab >= 64:
        return 64
    if k_slab >= 32:
        return 32
    if k_slab >= 16:
        return 16
    return 8


def _cpu_lora_k_bfly_fp32(
    x_2d: torch.Tensor,
    a_fp32: torch.Tensor,
    n_local_slabs: int,
) -> torch.Tensor:
    """Bit-exact CPU reference for `_cg_lora_k_bfly_rn_kernel` (`[M, R_tot]` FP32)."""
    M, K_local = x_2d.shape
    R_tot, K2 = a_fp32.shape
    assert K_local == K2, f"LoRA K mismatch: {K_local} vs {K2}"
    assert K_local % n_local_slabs == 0, f"K_local={K_local} not divisible by n_local_slabs={n_local_slabs}"
    k_slab = K_local // n_local_slabs
    bk = _lora_tile_bk(k_slab)
    orig_device = x_2d.device

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    a_np = a_fp32.detach().cpu().to(torch.float32).contiguous().numpy()
    slabs_np = np.empty((n_local_slabs, M, R_tot), dtype=np.float32)

    for s in range(n_local_slabs):
        s_lo = s * k_slab
        s_hi = s_lo + k_slab
        acc = np.full((M, R_tot), -0.0, dtype=np.float32)
        for k0 in range(s_lo, s_hi, bk):
            k1 = min(k0 + bk, s_hi)
            cur_len = k1 - k0
            prod = np.multiply(x_np[:, None, k0:k1], a_np[None, :, k0:k1], dtype=np.float32)
            if cur_len < bk:
                pad = np.full((M, R_tot, bk - cur_len), -0.0, dtype=np.float32)
                prod = np.concatenate([prod, pad], axis=2)
            step_w = bk
            while step_w > 1:
                prod = np.add(prod[:, :, 0::2], prod[:, :, 1::2], dtype=np.float32)
                step_w >>= 1
            acc = np.add(acc, prod[:, :, 0], dtype=np.float32)
        slabs_np[s] = acc

    slabs_t = torch.from_numpy(slabs_np).to(device=orig_device)
    return canonical_butterfly_fold_slabs(slabs_t, out_dtype=torch.float32)


def _lora_k_bfly_fp32(
    x_2d: torch.Tensor,
    a_fp32: torch.Tensor,
    n_local_slabs: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute canonical K-slab butterfly `h = x_2d.float() @ a_fp32.T` (`[M, R_tot]` FP32)."""
    M, K_local = x_2d.shape
    R_tot, K2 = a_fp32.shape
    assert K_local == K2 and K_local % n_local_slabs == 0
    if M == 0 or R_tot == 0:
        return out if out is not None else torch.empty((M, R_tot), device=x_2d.device, dtype=torch.float32)

    if (
        not x_2d.is_cuda
        or not HAS_TRITON
        or x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or n_local_slabs not in (1, 2, 4, 8, 16)
    ):
        res_cpu = _cpu_lora_k_bfly_fp32(x_2d, a_fp32, n_local_slabs=n_local_slabs)
        if out is not None:
            out.copy_(res_cpu)
            return out
        return res_cpu

    xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    ac = a_fp32 if (a_fp32.is_contiguous() and a_fp32.dtype == torch.float32) else a_fp32.to(torch.float32).contiguous()
    h_out = (
        out
        if (out is not None and out.ndim == 2 and out.shape == (M, R_tot) and out.dtype == torch.float32)
        else torch.empty((M, R_tot), device=xc.device, dtype=torch.float32)
    )
    k_slab = K_local // n_local_slabs
    bk = _lora_tile_bk(k_slab)
    bm = 16 if M <= 64 else 64
    _cg_lora_k_bfly_rn_kernel[(triton.cdiv(M, bm), R_tot)](
        xc,
        ac,
        h_out,
        M,
        k_slab,
        xc.stride(0),
        xc.stride(1),
        ac.stride(0),
        ac.stride(1),
        h_out.stride(0),
        h_out.stride(1),
        N_LOCAL_SLABS=n_local_slabs,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=4,
    )
    if out is not None and h_out is not out:
        out.copy_(h_out)
        return out
    return h_out


def _lora_up_add_cast(
    y_base_fp32: torch.Tensor,
    h_fp32: torch.Tensor,
    b_group: torch.Tensor,
    sub_id_vec: torch.Tensor,
    scale_vec: torch.Tensor,
    sub_ranges: tuple[tuple[int, int], ...],
    r_max: int,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute `cast(_fadd_rn(y_base_fp32, scale * sequential_r_rn(h_fp32, b_group)))`.
    Matches bit-for-bit across CPU, H100, and B200 and across `TP in {1, 2, 4}`.
    """
    M, N_tot = y_base_fp32.shape
    if M == 0 or N_tot == 0:
        return out if out is not None else torch.empty((M, N_tot), device=y_base_fp32.device, dtype=out_dtype)

    if y_base_fp32.is_cuda and HAS_TRITON and out_dtype in (torch.bfloat16, torch.float16, torch.float32):
        yc = y_base_fp32 if y_base_fp32.ndim == 2 else y_base_fp32.contiguous()
        hc = h_fp32 if h_fp32.ndim == 2 else h_fp32.contiguous()
        c_out = (
            out
            if (out is not None and out.ndim == 2 and out.shape == (M, N_tot) and out.dtype == out_dtype)
            else torch.empty((M, N_tot), device=yc.device, dtype=out_dtype)
        )
        bm = 16 if M <= 64 else 64
        bn = 64
        _cg_lora_up_add_cast_kernel[(triton.cdiv(M, bm), triton.cdiv(N_tot, bn))](
            yc,
            hc,
            b_group,
            sub_id_vec,
            scale_vec,
            c_out,
            M,
            N_tot,
            yc.stride(0),
            yc.stride(1),
            hc.stride(0),
            hc.stride(1),
            b_group.stride(0),
            b_group.stride(1),
            c_out.stride(0),
            c_out.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            R_MAX=r_max,
            OUT_MODE=_dtype_out_mode(out_dtype),
            num_warps=4,
        )
        if out is not None and c_out is not out:
            out.copy_(c_out)
            return out
        return c_out

    base_np = y_base_fp32.detach().cpu().to(torch.float32).contiguous().numpy().copy()
    h_np = h_fp32.detach().cpu().to(torch.float32).contiguous().numpy()
    b_np = b_group.detach().cpu().to(torch.float32).contiguous().numpy()
    scale_np = scale_vec.detach().cpu().to(torch.float32).contiguous().numpy()

    for sub_idx, (r0, r1) in enumerate(sub_ranges):
        acc = np.full((M, r1 - r0), -0.0, dtype=np.float32)
        b_sl = b_np[r0:r1]
        h_off = sub_idx * r_max
        for r in range(r_max):
            prod = np.multiply(h_np[:, h_off + r : h_off + r + 1], b_sl[None, :, r], dtype=np.float32)
            acc = np.add(acc, prod, dtype=np.float32)
        sc = np.float32(scale_np[r0])
        delta = np.multiply(acc, sc, dtype=np.float32)
        cur = base_np[:, r0:r1]
        base_np[:, r0:r1] = np.where(delta == 0.0, cur, np.add(cur, delta, dtype=np.float32))

    res_t = torch.from_numpy(base_np).to(dtype=out_dtype, device=y_base_fp32.device)
    if out is not None:
        out.copy_(res_t)
        return out
    return res_t


@dataclass
class _UnmergedGroupLoRABuffer:
    """Static pre-allocated FP32 LoRA buffers for one `(layer_idx, group_name)` inside CUDAGraph."""

    group_name: str
    is_row: bool
    r_max: int
    sub_projs: tuple[str, ...]
    sub_ranges: tuple[tuple[int, int], ...]
    a_cat: torch.Tensor
    b_group: torch.Tensor
    sub_id_vec: torch.Tensor
    scale_vec: torch.Tensor


class _UnmergedExactBflyLinearFn(torch.autograd.Function):
    """
    Autograd-enabled unmerged-exact canonical butterfly linear with zero STE.

    Forward evaluates `cast(_fadd_rn(y_base_fp32, scale * (h_fp32 @ B.T)))`, matching
    `TP = 2` CUDAGraph decode to 0 bits; backward computes exact analytical FP32 gradients
    `(dX, dA_i, dB_i)` using the exact unquantized `lora_A` and `lora_B` tensors.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        n_local_slabs: int,
        block_k: int,
        buf: _UnmergedGroupLoRABuffer,
        lora_meta: tuple[tuple[int, int, int, int, float], ...],
        *lora_tensors: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.detach().reshape(-1, orig_shape[-1]).contiguous()
        y_base_fp32 = _bfly_gemm(
            x_2d,
            base_w.detach(),
            n_local_slabs=n_local_slabs,
            out_dtype=torch.float32,
            block_k=block_k,
        )
        h_fp32 = _lora_k_bfly_fp32(x_2d, buf.a_cat, n_local_slabs=n_local_slabs)
        out_2d = _lora_up_add_cast(
            y_base_fp32,
            h_fp32,
            buf.b_group,
            buf.sub_id_vec,
            buf.scale_vec,
            buf.sub_ranges,
            buf.r_max,
            out_dtype=x.dtype,
        )
        ctx.save_for_backward(x_2d, base_w.detach(), h_fp32, *lora_tensors)
        ctx.orig_shape = orig_shape
        ctx.r_max = buf.r_max
        ctx.lora_meta = lora_meta
        return out_2d.reshape(*orig_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d = saved[0]
        base_w = saved[1]
        h_fp32 = saved[2]
        lora_tensors = saved[3:]
        N_tot = base_w.shape[0]
        dy_2d = grad_output.detach().reshape(-1, N_tot).contiguous()
        dy_f = dy_2d.float()
        x_f = x_2d.float()

        need_dx = ctx.needs_input_grad[0]
        grad_x_f: torch.Tensor | None = torch.mm(dy_2d, base_w).float() if need_dx else None

        lora_grads: list[torch.Tensor | None] = [None] * len(lora_tensors)
        for idx, (sub_idx, row_lo, row_hi, rank_i, scale) in enumerate(ctx.lora_meta):
            a_t = lora_tensors[2 * idx]
            b_t = lora_tensors[2 * idx + 1]
            need_a = ctx.needs_input_grad[6 + 2 * idx]
            need_b = ctx.needs_input_grad[6 + 2 * idx + 1]
            dy_sl = dy_f[:, row_lo:row_hi]
            if need_b:
                h_sub = h_fp32[:, sub_idx * ctx.r_max : sub_idx * ctx.r_max + rank_i]
                lora_grads[2 * idx + 1] = (scale * (dy_sl.t() @ h_sub)).to(b_t.dtype)
            if need_a or need_dx:
                dy_b = dy_sl @ b_t.detach().float()
                if need_a:
                    lora_grads[2 * idx] = (scale * (dy_b.t() @ x_f)).to(a_t.dtype)
                if need_dx and grad_x_f is not None:
                    grad_x_f = grad_x_f + scale * (dy_b @ a_t.detach().float())

        grad_x = grad_x_f.to(x_2d.dtype).reshape(ctx.orig_shape) if grad_x_f is not None else None
        return (grad_x, None, None, None, None, None, *lora_grads)


def _qkv_norm_rope_scatter_cpu(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_base: torch.Tensor,
    kv_start: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    """Bit-exact CPU reference for fused QKV slice + head RMSNorm + RoPE + KV scatter."""
    B, T, _ = qkv.shape
    g = h_q // h_kv
    half_d = head_dim // 2
    dtype = qkv.dtype
    q_out = torch.empty((B, h_kv, T, g, head_dim), dtype=dtype, device=qkv.device)

    pos_list = [int(p) for p in pos_base.detach().cpu().tolist()]
    start_list = [int(s) for s in kv_start.detach().cpu().tolist()]
    q_w = q_norm_w.detach().float() if q_norm_w is not None else None
    k_w = k_norm_w.detach().float() if k_norm_w is not None else None
    cos_f = cos_table.detach().float()
    sin_f = sin_table.detach().float()

    def _norm_rope(vec: torch.Tensor, w: torch.Tensor | None, rp: int) -> torch.Tensor:
        x0 = vec[:half_d].float()
        x1 = vec[half_d:].float()
        if w is not None:
            sq = (x0 * x0).sum() + (x1 * x1).sum()
            inv = 1.0 / torch.sqrt(sq / float(head_dim) + eps)
            y0 = (x0 * inv * w[:half_d]).to(dtype).float()
            y1 = (x1 * inv * w[half_d:]).to(dtype).float()
        else:
            y0, y1 = x0, x1
        c = cos_f[rp]
        s = sin_f[rp]
        r0 = (y0 * c - y1 * s).to(dtype)
        r1 = (y1 * c + y0 * s).to(dtype)
        return torch.cat([r0, r1], dim=-1)

    for b in range(B):
        p0 = pos_list[b]
        st = start_list[b]
        for t in range(T):
            pos = p0 + t
            rp = max(pos - st, 0)
            row = qkv[b, t]
            for h in range(h_q):
                sl = row[h * head_dim : (h + 1) * head_dim]
                q_out[b, h // g, t, h % g] = _norm_rope(sl, q_w, rp)
            for hk in range(h_kv):
                k_sl = row[(h_q + hk) * head_dim : (h_q + hk + 1) * head_dim]
                k_out[b, hk, pos] = _norm_rope(k_sl, k_w, rp)
                v_sl = row[(h_q + h_kv + hk) * head_dim : (h_q + h_kv + hk + 1) * head_dim]
                v_out[b, hk, pos] = v_sl
    return q_out


def _qkv_norm_rope_scatter_fwd(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_base: torch.Tensor,
    kv_start: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
    q_out: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, _ = qkv.shape
    g = h_q // h_kv
    if not qkv.is_cuda or not HAS_TRITON:
        q_res = _qkv_norm_rope_scatter_cpu(
            qkv, q_norm_w, k_norm_w, cos_table, sin_table, pos_base, kv_start, k_out, v_out, h_q, h_kv, head_dim, eps
        )
        if q_out is not None:
            q_out.copy_(q_res)
            return q_out
        return q_res

    qkv_2d = qkv.reshape(B * T, -1).contiguous()
    if q_out is None:
        q_out = torch.empty((B, h_kv, T, g, head_dim), dtype=qkv.dtype, device=qkv.device)
    half_d = head_dim // 2
    half_block = _next_pow2(half_d, min_val=16)
    has_qk_norm = (q_norm_w is not None) and (k_norm_w is not None)
    _cg_qkv_norm_rope_scatter_kernel[(B, T, h_q + 2 * h_kv)](
        qkv_2d,
        q_norm_w if q_norm_w is not None else qkv_2d,
        k_norm_w if k_norm_w is not None else qkv_2d,
        cos_table,
        sin_table,
        pos_base,
        kv_start,
        q_out,
        k_out,
        v_out,
        qkv_2d.stride(0),
        cos_table.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        q_out.stride(3),
        q_out.stride(4),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        k_out.stride(3),
        v_out.stride(0),
        v_out.stride(1),
        v_out.stride(2),
        v_out.stride(3),
        T,
        eps,
        H_Q=h_q,
        H_KV=h_kv,
        G_LEN=g,
        D_H=head_dim,
        HALF_D=half_d,
        HALF_BLOCK=half_block,
        HAS_QK_NORM=has_qk_norm,
        OUT_MODE=_dtype_out_mode(qkv.dtype),
        num_warps=max(1, half_block // 32),
    )
    return q_out


class _CanonicalQKVNormRoPEFn(torch.autograd.Function):
    """Autograd wrapper for prefill QKV split + head RMSNorm + RoPE (exact backward for `dqkv`)."""

    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        pos_base: torch.Tensor,
        kv_start: torch.Tensor,
        t_cap: int,
        h_q: int,
        h_kv: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _T, _ = qkv.shape
        k_buf = torch.zeros((B, h_kv, t_cap, head_dim), dtype=qkv.dtype, device=qkv.device)
        v_buf = torch.zeros((B, h_kv, t_cap, head_dim), dtype=qkv.dtype, device=qkv.device)
        q_out = _qkv_norm_rope_scatter_fwd(
            qkv.detach(),
            q_norm_w.detach() if q_norm_w is not None else None,
            k_norm_w.detach() if k_norm_w is not None else None,
            cos_table,
            sin_table,
            pos_base,
            kv_start,
            k_buf,
            v_buf,
            h_q,
            h_kv,
            head_dim,
            eps,
        )
        ctx.save_for_backward(
            qkv.detach(),
            q_norm_w.detach() if q_norm_w is not None else torch.empty(0, device=qkv.device),
            k_norm_w.detach() if k_norm_w is not None else torch.empty(0, device=qkv.device),
            cos_table,
            sin_table,
            pos_base,
            kv_start,
        )
        ctx.has_norm = q_norm_w is not None and k_norm_w is not None
        ctx.h_q = h_q
        ctx.h_kv = h_kv
        ctx.head_dim = head_dim
        ctx.eps = eps
        return q_out, k_buf, v_buf

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_buf: torch.Tensor, dv_buf: torch.Tensor):
        qkv, q_w, k_w, cos_table, sin_table, pos_base, kv_start = ctx.saved_tensors
        B, T, _ = qkv.shape
        h_q, h_kv, head_dim = ctx.h_q, ctx.h_kv, ctx.head_dim
        half_d = head_dim // 2

        t_arange = torch.arange(T, device=qkv.device, dtype=torch.int64)[None, :]
        rope_pos = (pos_base.long()[:, None] + t_arange - kv_start.long()[:, None]).clamp_min(0)
        cos = cos_table[rope_pos].float()  # [B, T, half_d]
        sin = sin_table[rope_pos].float()  # [B, T, half_d]

        def _inv_rope_norm_bwd(d_rot: torch.Tensor, x_raw: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
            # d_rot, x_raw: [B, T, H, D_h]
            dr0 = d_rot[..., :half_d].float()
            dr1 = d_rot[..., half_d:].float()
            c = cos[:, :, None, :]
            s = sin[:, :, None, :]
            # Transpose of [[c, -s], [s, c]] is [[c, s], [-s, c]]
            dy0 = dr0 * c + dr1 * s
            dy1 = -dr0 * s + dr1 * c
            dy = torch.cat([dy0, dy1], dim=-1)
            if w is None:
                return dy.to(qkv.dtype)
            xf = x_raw.float()
            wf = w.float()
            inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + ctx.eps)
            u = dy * wf
            dot_mean = (u * xf).mean(dim=-1, keepdim=True)
            dx = u * inv - xf * (inv * inv * inv) * dot_mean
            return dx.to(qkv.dtype)

        # dq_out: [B, H_kv, T, G, D_h] -> [B, T, H_q, D_h]
        dq_bthd = dq_out.permute(0, 2, 1, 3, 4).reshape(B, T, h_q, head_dim)
        # dk_buf, dv_buf: [B, H_kv, T_cap, D_h] -> slice [:, :, :T, :] -> [B, T, H_kv, D_h]
        dk_bthd = dk_buf[:, :, :T, :].transpose(1, 2).contiguous()
        dv_bthd = dv_buf[:, :, :T, :].transpose(1, 2).contiguous()

        q_raw = qkv[:, :, : h_q * head_dim].view(B, T, h_q, head_dim)
        k_raw = qkv[:, :, h_q * head_dim : (h_q + h_kv) * head_dim].view(B, T, h_kv, head_dim)

        dq_in = _inv_rope_norm_bwd(dq_bthd, q_raw, q_w if ctx.has_norm else None).reshape(B, T, h_q * head_dim)
        dk_in = _inv_rope_norm_bwd(dk_bthd, k_raw, k_w if ctx.has_norm else None).reshape(B, T, h_kv * head_dim)
        dv_in = dv_bthd.reshape(B, T, h_kv * head_dim).to(qkv.dtype)
        dqkv = torch.cat([dq_in, dk_in, dv_in], dim=-1)
        return (dqkv, None, None, None, None, None, None, None, None, None, None, None)


def _batched_bi_flashdecode_cpu(
    q: torch.Tensor,       # [B, H_kv, S, G, D_h]
    k: torch.Tensor,       # [B, H_kv, T_cap, D_h]
    v: torch.Tensor,       # [B, H_kv, T_cap, D_h]
    q_pos_base: torch.Tensor,
    kv_start: torch.Tensor,
    page_size: int,
    save_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bit-exact per-(b, h_kv, s) page-size causal online-softmax attention reference on CPU."""
    B, H_kv, S, G, D_h = q.shape
    T_cap = k.shape[2]
    assert T_cap % page_size == 0
    n_pages = T_cap // page_size
    sm_scale = 1.0 / math.sqrt(D_h)
    dtype = q.dtype

    qf = q.detach().cpu().float()
    kf = k.detach().cpu().float()
    vf = v.detach().cpu().float()
    pos_list = [int(x) for x in q_pos_base.detach().cpu().tolist()]
    start_list = [int(x) for x in kv_start.detach().cpu().tolist()]

    out_buf = torch.empty((B, S, H_kv, G, D_h), dtype=dtype)
    lse_buf = torch.full((B, H_kv, G, S), -1.0e30, dtype=torch.float32) if save_lse else None

    for b in range(B):
        p0_base = pos_list[b]
        st = start_list[b]
        for h in range(H_kv):
            for s in range(S):
                qp = p0_base + s
                q_hs = qf[b, h, s]  # [G, D_h]
                m_i = torch.full((G,), -1.0e30, dtype=torch.float32)
                l_i = torch.zeros((G,), dtype=torch.float32)
                acc = torch.zeros((G, D_h), dtype=torch.float32)
                for p in range(n_pages):
                    t0 = p * page_size
                    if t0 <= qp and t0 + page_size > st:
                        k_p = kf[b, h, t0 : t0 + page_size]
                        v_p = vf[b, h, t0 : t0 + page_size]
                        k_pos = torch.arange(t0, t0 + page_size)
                        causal = (k_pos[None, :] <= qp) & (k_pos[None, :] >= st)
                        qk = (q_hs @ k_p.t()) * sm_scale
                        qk = torch.where(causal, qk, torch.tensor(-1.0e30))
                        m_p = qk.max(dim=1).values
                        p_valid = m_p > -1.0e20
                        m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
                        p_exp = torch.where(causal, torch.exp(qk - m_p_safe[:, None]), torch.zeros_like(qk))
                        l_p = p_exp.sum(dim=1)
                        m_new = torch.maximum(m_i, m_p)
                        alpha = torch.where(m_new > -1.0e20, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                        beta = torch.where(p_valid, torch.exp(m_p - m_new), torch.zeros_like(m_p))
                        l_i = l_i * alpha + l_p * beta
                        p_scaled = (p_exp * beta[:, None]).to(dtype).float()
                        acc = acc * alpha[:, None] + p_scaled @ v_p
                        m_i = m_new
                has_any = l_i > 0.0
                inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                out_buf[b, s, h] = (acc * inv_l[:, None]).to(dtype)
                if lse_buf is not None:
                    lse_buf[b, h, :, s] = torch.where(
                        has_any, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.tensor(-1.0e30)
                    )

    out_dev = out_buf.to(q.device)
    lse_dev = lse_buf.to(q.device) if lse_buf is not None else None
    return out_dev, lse_dev


def _batched_bi_flashdecode_fwd(
    q: torch.Tensor,          # [B, H_kv, S, G, D_h]
    k: torch.Tensor,          # [B, H_kv, T_cap, D_h]
    v: torch.Tensor,          # [B, H_kv, T_cap, D_h]
    q_pos_base: torch.Tensor, # [B] int32
    kv_start: torch.Tensor,   # [B] int32
    page_size: int = CANONICAL_ATTENTION_BLOCK_SIZE,
    save_lse: bool = False,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, H_kv, S, G, D_h = q.shape
    T_cap = k.shape[2]
    assert T_cap % page_size == 0, f"T_cap={T_cap} must be divisible by page_size={page_size}"

    if not q.is_cuda or not HAS_TRITON:
        o_cpu, lse_cpu = _batched_bi_flashdecode_cpu(q, k, v, q_pos_base, kv_start, page_size, save_lse=save_lse)
        if out is not None:
            out.copy_(o_cpu)
            return out, lse_cpu
        return o_cpu, lse_cpu

    if out is None:
        out = torch.empty((B, S, H_kv, G, D_h), dtype=q.dtype, device=q.device)
    lse = (
        torch.empty((B, H_kv, G, S), dtype=torch.float32, device=q.device)
        if save_lse
        else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=q.device)
    )
    block_m = 16
    num_g_chunks = (G + block_m - 1) // block_m
    block_d = _next_pow2(D_h, min_val=16)
    n_pages_tot = T_cap // page_size
    sm_scale = 1.0 / math.sqrt(D_h)

    _cg_batched_bi_flashdecode_kernel[(B * H_kv, S * num_g_chunks)](
        q,
        k,
        v,
        q_pos_base,
        kv_start,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        q.stride(4),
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
        out.stride(4),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        lse.stride(3),
        sm_scale,
        H_KV=H_kv,
        N_PAGES_TOT=n_pages_tot,
        G_LEN=G,
        NUM_G_CHUNKS=num_g_chunks,
        BLOCK_M=block_m,
        BLOCK_N=page_size,
        D_H=D_h,
        BLOCK_D=block_d,
        SAVE_LSE=save_lse,
        OUT_MODE=_dtype_out_mode(q.dtype),
        num_warps=4,
    )
    return out, (lse if save_lse else None)


class _CanonicalBatchedFlashDecodeFn(torch.autograd.Function):
    """Autograd wrapper for batched BI-FlashDecode (0-bit forward, exact causal backward)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_pos_base: torch.Tensor,
        kv_start: torch.Tensor,
        page_size: int,
    ) -> torch.Tensor:
        out, lse = _batched_bi_flashdecode_fwd(
            q.detach(), k.detach(), v.detach(), q_pos_base, kv_start, page_size=page_size, save_lse=True
        )
        assert lse is not None
        ctx.save_for_backward(q.detach(), k.detach(), v.detach(), out.detach(), lse, q_pos_base, kv_start)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse, q_pos_base, kv_start = ctx.saved_tensors
        B, _H_kv, S, _G, D_h = q.shape
        sm_scale = 1.0 / math.sqrt(D_h)

        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        # Chunk over B so attention backward stays low-memory even at B=64, S=256+
        chunk_b = min(B, 16)
        s_idx = torch.arange(S, device=q.device, dtype=torch.int64)[None, :, None]
        k_idx = torch.arange(S, device=q.device, dtype=torch.int64)[None, None, :]

        for b0 in range(0, B, chunk_b):
            b1 = min(b0 + chunk_b, B)
            q_c = q[b0:b1].permute(0, 1, 3, 2, 4).float()
            k_c = k[b0:b1, :, :S, :].unsqueeze(2).float()
            v_c = v[b0:b1, :, :S, :].unsqueeze(2).float()
            o_c = out[b0:b1].permute(0, 2, 3, 1, 4).float()
            do_c = grad_out[b0:b1].permute(0, 2, 3, 1, 4).float()
            lse_c = lse[b0:b1].unsqueeze(-1)

            q_pos = q_pos_base[b0:b1].long()[:, None, None] + s_idx
            st = kv_start[b0:b1].long()[:, None, None]
            causal = (k_idx <= q_pos) & (k_idx >= st)

            scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * sm_scale
            scores = scores.masked_fill(~causal[:, None, None, :, :], -1.0e30)
            p = torch.where(causal[:, None, None, :, :], torch.exp(scores - lse_c), torch.zeros_like(scores))

            d_vec = (do_c * o_c).sum(dim=-1, keepdim=True)
            dp = torch.matmul(do_c, v_c.transpose(-1, -2))
            ds = p * (dp - d_vec)

            dq_c = torch.matmul(ds, k_c) * sm_scale
            dk_c = (torch.matmul(ds.transpose(-1, -2), q_c) * sm_scale).sum(dim=2)
            dv_c = torch.matmul(p.transpose(-1, -2), do_c).sum(dim=2)

            dq[b0:b1] = dq_c.permute(0, 1, 3, 2, 4).to(q.dtype)
            dk[b0:b1, :, :S, :] = dk_c.to(k.dtype)
            dv[b0:b1, :, :S, :] = dv_c.to(v.dtype)

        return dq, dk, dv, None, None, None


class _CanonicalLogSoftmaxFn(torch.autograd.Function):
    """Autograd wrapper for `batch_invariant_log_softmax(..., dim=-1, half_to_float=True)`."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
        lsm = batch_invariant_log_softmax(logits.detach(), dim=-1, half_to_float=True)
        ctx.save_for_backward(lsm)
        ctx.in_dtype = logits.dtype
        return lsm

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (lsm,) = ctx.saved_tensors
        dy = grad_out.detach().float()
        grad_sum = dy.sum(dim=-1, keepdim=True)
        dx = dy - torch.exp(lsm) * grad_sum
        return dx.to(ctx.in_dtype)


# ==============================================================================
# 3. Configuration & Trainable LoRA Container
# ==============================================================================


@dataclass(frozen=True)
class Qwen3EngineConfig:
    """Architecture configuration for :class:`CUDAGraphTPQwen3Engine`."""

    num_hidden_layers: int = 36
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    has_qk_norm: bool = True
    lora_mode: Literal["unmerged_exact", "folded_ste"] = "unmerged_exact"
    lora_rank: int = 0
    lora_alpha: float = 32.0
    lora_layers: tuple[int, ...] | None = None
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    @classmethod
    def from_hf_config(
        cls,
        cfg: Any,
        *,
        lora_mode: Literal["unmerged_exact", "folded_ste"] = "unmerged_exact",
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_layers: Sequence[int] | None = None,
        lora_target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ) -> Qwen3EngineConfig:
        hidden_size = int(cfg.hidden_size)
        n_heads = int(cfg.num_attention_heads)
        head_dim = int(getattr(cfg, "head_dim", hidden_size // n_heads))
        rope_theta = getattr(cfg, "rope_theta", None)
        if rope_theta is None:
            rope_params = getattr(cfg, "rope_parameters", None)
            if isinstance(rope_params, dict) and "rope_theta" in rope_params:
                rope_theta = rope_params["rope_theta"]
            else:
                rope_theta = 1000000.0
        return cls(
            num_hidden_layers=int(cfg.num_hidden_layers),
            hidden_size=hidden_size,
            intermediate_size=int(cfg.intermediate_size),
            num_attention_heads=n_heads,
            num_key_value_heads=int(cfg.num_key_value_heads),
            head_dim=head_dim,
            vocab_size=int(cfg.vocab_size),
            rms_norm_eps=float(getattr(cfg, "rms_norm_eps", 1e-6)),
            rope_theta=float(rope_theta),
            has_qk_norm=True,
            lora_mode=lora_mode,
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            lora_layers=tuple(lora_layers) if lora_layers is not None else None,
            lora_target_modules=tuple(lora_target_modules),
        )


def build_canonical_rope_tables(
    max_seq_len: int,
    head_dim: int,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device | str,
    inv_freq: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build exact FP64-derived `(cos_table, sin_table)` of shape `[max_seq_len, head_dim // 2]`
    on CPU before transferring to `device`, guaranteeing 100% bit-identical RoPE tables
    across H100, B200, and CPU.
    """
    if inv_freq is not None:
        inv_f64 = inv_freq.detach().cpu().to(torch.float64)
    else:
        idx = torch.arange(0, head_dim, 2, dtype=torch.float64)
        inv_f64 = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))
    positions = torch.arange(max_seq_len, dtype=torch.float64)
    freqs = torch.outer(positions, inv_f64)
    cos_t = torch.cos(freqs).to(dtype).to(device).contiguous()
    sin_t = torch.sin(freqs).to(dtype).to(device).contiguous()
    return cos_t, sin_t


class LoRAAdapterParam(nn.Module):
    """Trainable rank-`r` LoRA adapter `(lora_A: [r, K], lora_B: [N, r])`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)

        a_init = torch.empty((rank, in_features), dtype=torch.float32)
        a_init.normal_(mean=0.0, std=1.0 / math.sqrt(in_features), generator=generator)
        self.lora_A = nn.Parameter(a_init.to(dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), dtype=dtype, device=device))


# ==============================================================================
# 4. CUDAGraphTPQwen3Engine
# ==============================================================================


class CUDAGraphTPQwen3Engine(nn.Module):
    """
    CUDAGraph-captured TP-invariant Qwen3 decode + cross-fleet RLVR parity engine.

    Supports:
      - `TP in {1, 2, 4}` sharded decode (`2x H100 TP=2` or `4x H100 TP=4`) captured
        into ONE `torch.cuda.CUDAGraph` covering all 36 layers + `lm_head` + `log_softmax`.
      - Zero-overhead in-place LoRA weight folding (`apply_lora_deltas_inplace`).
      - Bit-identical `TP = 1` batched prefill (`forward_prefill_tp1`) with full autograd
        support for LoRA training on `1x B200`.
    """

    VALID_LORA_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    _GROUP_CANONICAL_PROJS: ClassVar[dict[str, tuple[str, ...]]] = {
        "qkv": ("q_proj", "k_proj", "v_proj"),
        "o": ("o_proj",),
        "gate_up": ("gate_proj", "up_proj"),
        "down": ("down_proj",),
    }

    def __init__(
        self,
        config: Qwen3EngineConfig,
        full_state_dict: dict[str, torch.Tensor],
        *,
        tp_size: int = 1,
        rank: int = 0,
        group: dist.ProcessGroup | None = None,
        oneshot: NVLinkOneShotButterfly | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        max_batch_size: int = 64,
        max_seq_len: int = 512,
        n_slabs_col: int = 4,
        n_slabs_mlp: int = 2,
        n_slabs_row: int = 16,
        block_k: int = CANONICAL_BK,
        page_size: int = CANONICAL_ATTENTION_BLOCK_SIZE,
        inv_freq: torch.Tensor | None = None,
        lora_mode: Literal["unmerged_exact", "folded_ste"] | None = None,
    ) -> None:
        super().__init__()
        eff_lora_mode = config.lora_mode if lora_mode is None else lora_mode
        if eff_lora_mode not in ("unmerged_exact", "folded_ste"):
            raise ValueError(f"lora_mode must be 'unmerged_exact' or 'folded_ste', got {eff_lora_mode!r}")
        assert tp_size in (1, 2, 4), f"tp_size={tp_size} must be in (1, 2, 4)"
        assert 0 <= rank < tp_size
        assert config.num_attention_heads % tp_size == 0
        assert config.num_key_value_heads % tp_size == 0
        assert config.intermediate_size % tp_size == 0
        assert n_slabs_row % tp_size == 0 and (n_slabs_row & (n_slabs_row - 1)) == 0
        assert (n_slabs_col & (n_slabs_col - 1)) == 0 and (n_slabs_mlp & (n_slabs_mlp - 1)) == 0
        assert max_seq_len % page_size == 0, f"max_seq_len={max_seq_len} must be a multiple of page_size={page_size}"

        self.config = config
        self.lora_mode: Literal["unmerged_exact", "folded_ste"] = eff_lora_mode
        self.tp_size = tp_size
        self.rank = rank
        self.group = group
        self.oneshot = oneshot
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.block_k = block_k
        self.page_size = page_size

        self.n_layers = config.num_hidden_layers
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.vocab_size = config.vocab_size
        self.rms_norm_eps = config.rms_norm_eps
        self.has_qk_norm = config.has_qk_norm

        self.n_heads_local = self.n_heads // tp_size
        self.n_kv_heads_local = self.n_kv_heads // tp_size
        self.gqa_ratio = self.n_heads_local // self.n_kv_heads_local
        self.q_dim_local = self.n_heads_local * self.head_dim
        self.kv_dim_local = self.n_kv_heads_local * self.head_dim
        self.i_local = self.intermediate_size // tp_size

        self.n_slabs_col = n_slabs_col
        self.n_slabs_mlp = n_slabs_mlp
        self.n_slabs_row = n_slabs_row
        self.n_local_slabs_row = n_slabs_row // tp_size

        assert self.hidden_size % self.n_slabs_col == 0
        assert self.hidden_size % self.n_slabs_mlp == 0
        assert self.q_dim_local % self.n_local_slabs_row == 0
        assert self.i_local % self.n_local_slabs_row == 0

        if self.device.type == "cuda" and not _is_stream_capturing():
            init_fleet_invariant_ops(self.device)

        # RoPE tables computed identically in FP64 on CPU
        cos_t, sin_t = build_canonical_rope_tables(
            max_seq_len=max_seq_len,
            head_dim=self.head_dim,
            rope_theta=config.rope_theta,
            dtype=dtype,
            device=self.device,
            inv_freq=inv_freq,
        )
        self.register_buffer("cos_table", cos_t, persistent=False)
        self.register_buffer("sin_table", sin_t, persistent=False)

        # Replicated embedding, final norm, and lm_head
        self.register_buffer(
            "embed_weight",
            full_state_dict["model.embed_tokens.weight"].detach().to(device=self.device, dtype=dtype).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "final_norm_weight",
            full_state_dict["model.norm.weight"].detach().to(device=self.device, dtype=dtype).contiguous(),
            persistent=False,
        )
        lm_w = full_state_dict.get("lm_head.weight", full_state_dict["model.embed_tokens.weight"])
        self.register_buffer(
            "lm_head_weight",
            lm_w.detach().to(device=self.device, dtype=dtype).contiguous(),
            persistent=False,
        )

        # Sharded per-layer static weights (mutated in-place by LoRA folding; pointers never change!)
        self.in_norms: list[torch.Tensor] = []
        self.post_norms: list[torch.Tensor] = []
        self.q_norms: list[torch.Tensor | None] = []
        self.k_norms: list[torch.Tensor | None] = []
        self.w_qkv: list[torch.Tensor] = []
        self.w_o: list[torch.Tensor] = []
        self.w_gate_up: list[torch.Tensor] = []
        self.w_down: list[torch.Tensor] = []

        q_lo = rank * self.q_dim_local
        q_hi = q_lo + self.q_dim_local
        kv_lo = rank * self.kv_dim_local
        kv_hi = kv_lo + self.kv_dim_local
        i_lo = rank * self.i_local
        i_hi = i_lo + self.i_local

        for layer_idx in range(self.n_layers):
            p = f"model.layers.{layer_idx}"
            self.in_norms.append(
                full_state_dict[f"{p}.input_layernorm.weight"].detach().to(device=self.device, dtype=dtype).contiguous()
            )
            self.post_norms.append(
                full_state_dict[f"{p}.post_attention_layernorm.weight"]
                .detach()
                .to(device=self.device, dtype=dtype)
                .contiguous()
            )
            if self.has_qk_norm and f"{p}.self_attn.q_norm.weight" in full_state_dict:
                self.q_norms.append(
                    full_state_dict[f"{p}.self_attn.q_norm.weight"]
                    .detach()
                    .to(device=self.device, dtype=dtype)
                    .contiguous()
                )
                self.k_norms.append(
                    full_state_dict[f"{p}.self_attn.k_norm.weight"]
                    .detach()
                    .to(device=self.device, dtype=dtype)
                    .contiguous()
                )
            else:
                self.q_norms.append(None)
                self.k_norms.append(None)

            wq = full_state_dict[f"{p}.self_attn.q_proj.weight"][q_lo:q_hi, :]
            wk = full_state_dict[f"{p}.self_attn.k_proj.weight"][kv_lo:kv_hi, :]
            wv = full_state_dict[f"{p}.self_attn.v_proj.weight"][kv_lo:kv_hi, :]
            self.w_qkv.append(torch.cat([wq, wk, wv], dim=0).detach().to(device=self.device, dtype=dtype).contiguous())

            wo = full_state_dict[f"{p}.self_attn.o_proj.weight"][:, q_lo:q_hi]
            self.w_o.append(wo.detach().to(device=self.device, dtype=dtype).contiguous())

            wgate = full_state_dict[f"{p}.mlp.gate_proj.weight"][i_lo:i_hi, :]
            wup = full_state_dict[f"{p}.mlp.up_proj.weight"][i_lo:i_hi, :]
            self.w_gate_up.append(
                torch.cat([wgate, wup], dim=0).detach().to(device=self.device, dtype=dtype).contiguous()
            )

            wdown = full_state_dict[f"{p}.mlp.down_proj.weight"][:, i_lo:i_hi]
            self.w_down.append(wdown.detach().to(device=self.device, dtype=dtype).contiguous())

        # Base-weight snapshots (lazily cached ONLY for `folded_ste`-touched layers to save VRAM)
        self._base_w_cache: dict[tuple[int, str], torch.Tensor] = {}

        # Static pre-allocated FP32 LoRA group buffers for `lora_mode="unmerged_exact"`
        self._unmerged_lora_groups: dict[tuple[int, str], _UnmergedGroupLoRABuffer] = {}
        self._lora_topology_dirty: bool = False

        # Optional trainable LoRA modules (for TP=1 B200 learner)
        self.lora_adapters = nn.ModuleDict()

        # Static KV cache for decode (`[n_layers, max_batch_size, H_kv_local, max_seq_len, D_h]`)
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

        # Captured CUDAGraph state
        self._decode_graph: torch.cuda.CUDAGraph | None = None
        self._graph_batch_size: int = 0
        self._graph_return_log_probs: bool = True
        self._static_input_ids: torch.Tensor | None = None
        self._static_pos_ids: torch.Tensor | None = None
        self._static_kv_start: torch.Tensor | None = None
        self._static_output: torch.Tensor | None = None
        self._static_slab_ws: torch.Tensor | None = None
        self._static_ar_out: torch.Tensor | None = None
        self._static_lora_y_fp32: torch.Tensor | None = None
        self._static_lora_h_local: torch.Tensor | None = None
        self._static_row_pack_in: torch.Tensor | None = None
        self._static_row_pack_out: torch.Tensor | None = None
        self._row_pack_cache: dict[tuple[int, str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        if self.lora_mode == "unmerged_exact" and config.lora_rank > 0:
            layers_init = config.lora_layers if config.lora_layers is not None else tuple(range(self.n_layers))
            self.init_lora_buffers(
                layer_indices=layers_init,
                target_modules=config.lora_target_modules,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
            )

    @classmethod
    def from_hf_model(
        cls,
        hf_model: nn.Module,
        *,
        tp_size: int = 1,
        rank: int = 0,
        group: dist.ProcessGroup | None = None,
        oneshot: NVLinkOneShotButterfly | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_batch_size: int = 64,
        max_seq_len: int = 512,
        n_slabs_col: int = 4,
        n_slabs_mlp: int = 2,
        n_slabs_row: int = 16,
        block_k: int = CANONICAL_BK,
        page_size: int = CANONICAL_ATTENTION_BLOCK_SIZE,
        lora_mode: Literal["unmerged_exact", "folded_ste"] = "unmerged_exact",
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_layers: Sequence[int] | None = None,
        lora_target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ) -> CUDAGraphTPQwen3Engine:
        """Wrap any HuggingFace ``Qwen3ForCausalLM`` into a TP-sharded CUDAGraph engine."""
        cfg = Qwen3EngineConfig.from_hf_config(
            hf_model.config,
            lora_mode=lora_mode,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_layers=lora_layers,
            lora_target_modules=lora_target_modules,
        )
        inv_freq: torch.Tensor | None = None
        rotary = getattr(getattr(hf_model, "model", None), "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq"):
            inv_freq = rotary.inv_freq
        if device is None:
            device = next(hf_model.parameters()).device
        sd = {k: v.detach() for k, v in hf_model.state_dict().items()}
        return cls(
            config=cfg,
            full_state_dict=sd,
            tp_size=tp_size,
            rank=rank,
            group=group,
            oneshot=oneshot,
            device=device,
            dtype=dtype,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            n_slabs_col=n_slabs_col,
            n_slabs_mlp=n_slabs_mlp,
            n_slabs_row=n_slabs_row,
            block_k=block_k,
            page_size=page_size,
            inv_freq=inv_freq,
            lora_mode=lora_mode,
        )

    def ensure_kv_cache(self, batch_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate (or reuse) static `[n_layers, B_max, H_kv_local, max_seq_len, D_h]` KV cache."""
        b_need = self.max_batch_size if batch_size is None else max(batch_size, self.max_batch_size)
        if self.k_cache is None or self.v_cache is None or self.k_cache.shape[1] < b_need:
            self.max_batch_size = b_need
            shape = (self.n_layers, b_need, self.n_kv_heads_local, self.max_seq_len, self.head_dim)
            self.k_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.v_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)
        return self.k_cache, self.v_cache

    def _get_base_weight_buffer(self, layer_idx: int, group_name: str) -> torch.Tensor:
        """Lazily snapshot immutable base weight shard for LoRA-touched layers."""
        key = (layer_idx, group_name)
        buf = self._base_w_cache.get(key)
        if buf is None:
            target = self._weight_tensor_for_group(layer_idx, group_name)
            buf = target.detach().clone()
            self._base_w_cache[key] = buf
        return buf

    def _weight_tensor_for_group(self, layer_idx: int, group_name: str) -> torch.Tensor:
        if group_name == "qkv":
            return self.w_qkv[layer_idx]
        if group_name == "o":
            return self.w_o[layer_idx]
        if group_name == "gate_up":
            return self.w_gate_up[layer_idx]
        if group_name == "down":
            return self.w_down[layer_idx]
        raise ValueError(f"Unknown weight group {group_name!r}")

    def _proj_to_group_and_slice(self, proj_name: str) -> tuple[str, int, int, bool]:
        """Return `(group_name, row_lo, row_hi, is_row_parallel)` in local TP shard coordinates."""
        if proj_name == "q_proj":
            return "qkv", 0, self.q_dim_local, False
        if proj_name == "k_proj":
            return "qkv", self.q_dim_local, self.q_dim_local + self.kv_dim_local, False
        if proj_name == "v_proj":
            return "qkv", self.q_dim_local + self.kv_dim_local, self.q_dim_local + 2 * self.kv_dim_local, False
        if proj_name == "o_proj":
            return "o", 0, self.hidden_size, True
        if proj_name == "gate_proj":
            return "gate_up", 0, self.i_local, False
        if proj_name == "up_proj":
            return "gate_up", self.i_local, 2 * self.i_local, False
        if proj_name == "down_proj":
            return "down", 0, self.hidden_size, True
        raise ValueError(f"Unsupported LoRA projection {proj_name!r}")

    @staticmethod
    def _lora_key(layer_idx: int, proj_name: str) -> str:
        return f"L{layer_idx}__{proj_name}"

    @staticmethod
    def _parse_lora_raw_key(raw_key: str) -> tuple[int, str]:
        if "__" in raw_key and raw_key.startswith("L"):
            l_str, proj = raw_key[1:].split("__", 1)
            return int(l_str), proj
        if raw_key.startswith("layers."):
            parts = raw_key.split(".")
            return int(parts[1]), parts[-1]
        raise ValueError(f"Unrecognized LoRA key {raw_key!r}")

    def _normalize_lora_state(
        self, lora_state: dict[str, Any]
    ) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float | None]]:
        """Normalize either nested (`export_lora_state`) or flat (`export_compact_lora_deltas`) dicts."""
        if not lora_state:
            return {}
        first_val = next(iter(lora_state.values()))
        if isinstance(first_val, dict):
            parsed: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float | None]] = {}
            for raw_key, entry in lora_state.items():
                layer_idx, proj = self._parse_lora_raw_key(raw_key)
                sc = float(entry["scale"]) if "scale" in entry else None
                parsed[(layer_idx, proj)] = (entry["lora_A"], entry["lora_B"], sc)
            return parsed

        grouped: dict[str, dict[str, torch.Tensor]] = {}
        for raw_key, ten in lora_state.items():
            if not isinstance(ten, torch.Tensor):
                raise TypeError(f"Expected Tensor value for compact LoRA key {raw_key!r}, got {type(ten)}")
            if raw_key.endswith(".lora_A"):
                prefix, field = raw_key[: -len(".lora_A")], "lora_A"
            elif raw_key.endswith(".lora_B"):
                prefix, field = raw_key[: -len(".lora_B")], "lora_B"
            elif raw_key.endswith(".scale"):
                prefix, field = raw_key[: -len(".scale")], "scale"
            else:
                raise ValueError(f"Unrecognized compact LoRA key {raw_key!r}")
            grouped.setdefault(prefix, {})[field] = ten

        parsed = {}
        for prefix, fields in grouped.items():
            layer_idx, proj = self._parse_lora_raw_key(prefix)
            sc_t = fields.get("scale")
            sc = float(sc_t.detach().cpu().item()) if sc_t is not None else None
            parsed[(layer_idx, proj)] = (fields["lora_A"], fields["lora_B"], sc)
        return parsed

    def _alloc_unmerged_group_buffer(
        self,
        layer_idx: int,
        group_name: str,
        sub_projs: tuple[str, ...],
        r_max: int,
        default_scale: float,
    ) -> _UnmergedGroupLoRABuffer:
        w_grp = self._weight_tensor_for_group(layer_idx, group_name)
        n_tot, k_local = w_grp.shape
        _, _, _, is_row = self._proj_to_group_and_slice(sub_projs[0])
        sub_ranges = tuple(
            (self._proj_to_group_and_slice(p)[1], self._proj_to_group_and_slice(p)[2]) for p in sub_projs
        )
        a_cat = torch.zeros((len(sub_projs) * r_max, k_local), dtype=torch.float32, device=self.device)
        b_group = torch.zeros((n_tot, r_max), dtype=torch.float32, device=self.device)
        sub_id_vec = torch.full((n_tot,), -1, dtype=torch.int32, device=self.device)
        scale_vec = torch.zeros((n_tot,), dtype=torch.float32, device=self.device)
        for s_idx, (r0, r1) in enumerate(sub_ranges):
            sub_id_vec[r0:r1] = s_idx
            scale_vec[r0:r1] = default_scale
        return _UnmergedGroupLoRABuffer(
            group_name=group_name,
            is_row=is_row,
            r_max=r_max,
            sub_projs=sub_projs,
            sub_ranges=sub_ranges,
            a_cat=a_cat,
            b_group=b_group,
            sub_id_vec=sub_id_vec,
            scale_vec=scale_vec,
        )

    @torch.no_grad()
    def init_lora_buffers(
        self,
        layer_indices: Sequence[int] | range,
        target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        """
        Pre-allocate static FP32 LoRA group buffers on this rank so `capture_decode_graph`
        records the active LoRA kernels upfront (`0` CUDAGraph recaptures across RL steps).
        """
        assert rank > 0, f"rank={rank} must be > 0"
        scale = float(alpha) / float(rank)
        by_group: dict[tuple[int, str], list[str]] = {}
        for l_idx in layer_indices:
            for proj in target_modules:
                assert proj in self.VALID_LORA_PROJS, f"Invalid LoRA projection {proj!r}"
                grp, _, _, _ = self._proj_to_group_and_slice(proj)
                by_group.setdefault((int(l_idx), grp), []).append(proj)

        for (l_idx, grp), req_projs in by_group.items():
            canon_order = tuple(p for p in self._GROUP_CANONICAL_PROJS[grp] if p in req_projs)
            self._unmerged_lora_groups[(l_idx, grp)] = self._alloc_unmerged_group_buffer(
                l_idx, grp, canon_order, rank, scale
            )
            if self._decode_graph is not None:
                self._lora_topology_dirty = True

    def _upsert_unmerged_group_inplace(
        self,
        layer_idx: int,
        group_name: str,
        proj_updates: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]],
        already_local: bool = False,
    ) -> _UnmergedGroupLoRABuffer:
        """
        Update static FP32 LoRA group buffers in-place (preserving `data_ptr()` when topology
        already matches, or allocating once on initial registration).
        """
        w_grp = self._weight_tensor_for_group(layer_idx, group_name)
        _, k_local = w_grp.shape
        existing = self._unmerged_lora_groups.get((layer_idx, group_name))

        incoming_max_r = max(a_t.shape[0] for a_t, _, _ in proj_updates.values())
        can_reuse = (
            existing is not None
            and incoming_max_r <= existing.r_max
            and all(p in existing.sub_projs for p in proj_updates)
        )

        if not can_reuse:
            prev_projs = set(existing.sub_projs) if existing is not None else set()
            merged_projs = tuple(
                p for p in self._GROUP_CANONICAL_PROJS[group_name] if (p in prev_projs or p in proj_updates)
            )
            r_max = max(incoming_max_r, existing.r_max if existing is not None else 0)
            new_buf = self._alloc_unmerged_group_buffer(layer_idx, group_name, merged_projs, r_max, 1.0)

            if existing is not None:
                for old_idx, old_p in enumerate(existing.sub_projs):
                    new_idx = merged_projs.index(old_p)
                    r0, r1 = new_buf.sub_ranges[new_idx]
                    new_buf.a_cat[new_idx * r_max : new_idx * r_max + existing.r_max].copy_(
                        existing.a_cat[old_idx * existing.r_max : (old_idx + 1) * existing.r_max]
                    )
                    new_buf.b_group[r0:r1, : existing.r_max].copy_(existing.b_group[r0:r1, : existing.r_max])
                    new_buf.scale_vec[r0:r1].copy_(existing.scale_vec[r0:r1])

            existing = new_buf
            self._unmerged_lora_groups[(layer_idx, group_name)] = existing
            if self._decode_graph is not None:
                self._lora_topology_dirty = True

        assert existing is not None
        r_max = existing.r_max
        for proj, (a_raw, b_raw, scale_opt) in proj_updates.items():
            s_idx = existing.sub_projs.index(proj)
            r0, r1 = existing.sub_ranges[s_idx]
            a_f = a_raw.detach().to(device=self.device, dtype=torch.float32)
            b_f = b_raw.detach().to(device=self.device, dtype=torch.float32)
            if already_local or self.tp_size == 1:
                a_loc = a_f
                b_loc = b_f
            elif existing.is_row:
                k_lo = self.rank * k_local
                a_loc = a_f[:, k_lo : k_lo + k_local]
                b_loc = b_f
            else:
                n_sub_loc = r1 - r0
                n_lo = self.rank * n_sub_loc
                a_loc = a_f
                b_loc = b_f[n_lo : n_lo + n_sub_loc, :]

            r_cur = a_loc.shape[0]
            h_lo = s_idx * r_max
            if r_cur < r_max:
                existing.a_cat[h_lo + r_cur : h_lo + r_max].zero_()
                existing.b_group[r0:r1, r_cur:r_max].zero_()
            existing.a_cat[h_lo : h_lo + r_cur].copy_(a_loc)
            existing.b_group[r0:r1, :r_cur].copy_(b_loc)
            if scale_opt is not None:
                existing.scale_vec[r0:r1].fill_(float(scale_opt))

        return existing

    @torch.no_grad()
    def _sync_attached_lora_to_static_buffers(self) -> None:
        """Keep `_unmerged_lora_groups` synchronized with attached `self.lora_adapters` on TP=1."""
        if self.lora_mode != "unmerged_exact" or len(self.lora_adapters) == 0:
            return
        by_group: dict[tuple[int, str], dict[str, tuple[torch.Tensor, torch.Tensor, float | None]]] = {}
        for key, mod in self.lora_adapters.items():
            assert isinstance(mod, LoRAAdapterParam)
            layer_idx, proj = self._parse_lora_raw_key(key)
            grp, _, _, _ = self._proj_to_group_and_slice(proj)
            by_group.setdefault((layer_idx, grp), {})[proj] = (mod.lora_A, mod.lora_B, mod.scale)
        for (l_idx, grp), upd in by_group.items():
            self._upsert_unmerged_group_inplace(l_idx, grp, upd, already_local=True)

    def attach_lora_adapters(
        self,
        layer_indices: list[int] | range,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        rank: int = 16,
        alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.float32,
        seed: int = 42,
    ) -> list[nn.Parameter]:
        """
        Attach trainable LoRA adapters (typically on `TP = 1` B200 learner).
        In `lora_mode="unmerged_exact"`, pre-allocates static FP32 LoRA group buffers;
        in `lora_mode="folded_ste"`, snapshots base weights for in-place BF16 folding.
        """
        assert self.tp_size == 1, "attach_lora_adapters is intended for TP=1 learner"
        gen = torch.Generator(device="cpu").manual_seed(seed)
        params: list[nn.Parameter] = []
        for l_idx in layer_indices:
            for proj in target_modules:
                assert proj in self.VALID_LORA_PROJS, f"Invalid LoRA projection {proj!r}"
                grp, r0, r1, is_row = self._proj_to_group_and_slice(proj)
                if self.lora_mode == "folded_ste":
                    self._get_base_weight_buffer(l_idx, grp)
                out_f = r1 - r0
                in_f = (self.q_dim_local if proj == "o_proj" else self.i_local) if is_row else self.hidden_size
                mod = LoRAAdapterParam(
                    in_features=in_f,
                    out_features=out_f,
                    rank=rank,
                    alpha=alpha,
                    dtype=lora_dtype,
                    device=self.device,
                    generator=gen,
                )
                self.lora_adapters[self._lora_key(l_idx, proj)] = mod
                params.extend([mod.lora_A, mod.lora_B])
        if self.lora_mode == "unmerged_exact":
            self._sync_attached_lora_to_static_buffers()
        return params

    @torch.no_grad()
    def export_lora_state(self, to_cpu: bool = True) -> dict[str, dict[str, Any]]:
        """Export attached LoRA parameters as a nested dict for cross-fleet sync."""
        out: dict[str, dict[str, Any]] = {}
        for key, mod in self.lora_adapters.items():
            assert isinstance(mod, LoRAAdapterParam)
            a_t = mod.lora_A.detach().cpu() if to_cpu else mod.lora_A.detach().clone()
            b_t = mod.lora_B.detach().cpu() if to_cpu else mod.lora_B.detach().clone()
            out[key] = {"lora_A": a_t, "lora_B": b_t, "scale": mod.scale}
        return out

    @torch.no_grad()
    def export_compact_lora_deltas(
        self,
        only_nonzero: bool = True,
        to_cpu: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Export flat `dict[str, torch.Tensor]` containing only active layers' `(lora_A, lora_B, scale)`
        tensors (`~2.5 MB < 4 MB` for 12-layer Qwen3-8B LoRA, avoiding Modal >4 MB S3 spill).
        """
        if not self.lora_adapters:
            return {}
        items = list(self.lora_adapters.items())
        mods: list[LoRAAdapterParam] = []
        for _, mod in items:
            assert isinstance(mod, LoRAAdapterParam)
            mods.append(mod)

        if only_nonzero:
            max_vals = torch.stack([m.lora_B.detach().float().abs().amax() for m in mods]).cpu().tolist()
            keep_flags = [v != 0.0 for v in max_vals]
        else:
            keep_flags = [True] * len(mods)

        out: dict[str, torch.Tensor] = {}
        for (key, mod), keep in zip(items, keep_flags, strict=True):
            if not keep:
                continue
            a_t = mod.lora_A.detach().cpu() if to_cpu else mod.lora_A.detach().clone()
            b_t = mod.lora_B.detach().cpu() if to_cpu else mod.lora_B.detach().clone()
            out[f"{key}.lora_A"] = a_t
            out[f"{key}.lora_B"] = b_t
            out[f"{key}.scale"] = torch.tensor(mod.scale, dtype=torch.float32)
        return out

    @torch.no_grad()
    def apply_lora_deltas_inplace(self, lora_state: dict[str, Any]) -> None:
        """
        Zero-recapture in-place LoRA update for static `CUDAGraph` buffers.

        Accepts either :meth:`export_lora_state` nested dicts or
        :meth:`export_compact_lora_deltas` flat `dict[str, Tensor]` payloads:
          - In ``lora_mode="unmerged_exact"``, copies sharded `lora_A`/`lora_B` directly
            into static FP32 LoRA buffers (`< 0.1 ms`, zero BF16 dead-zone, 0 recaptures).
          - In ``lora_mode="folded_ste"``, folds `bf16(W_base + scale * B @ A)` in-place
            into static weight buffers.
        """
        parsed = self._normalize_lora_state(lora_state)
        if not parsed:
            return

        if self.lora_mode == "unmerged_exact":
            by_group: dict[tuple[int, str], dict[str, tuple[torch.Tensor, torch.Tensor, float | None]]] = {}
            for (layer_idx, proj), entry in parsed.items():
                grp, _, _, _ = self._proj_to_group_and_slice(proj)
                by_group.setdefault((layer_idx, grp), {})[proj] = entry
            for (layer_idx, grp), upd in by_group.items():
                self._upsert_unmerged_group_inplace(layer_idx, grp, upd, already_local=False)
            return

        for (layer_idx, proj), (a_raw, b_raw, scale_opt) in parsed.items():
            grp, r0, r1, is_row = self._proj_to_group_and_slice(proj)
            base_w = self._get_base_weight_buffer(layer_idx, grp)
            eff_w = self._weight_tensor_for_group(layer_idx, grp)

            a_full = a_raw.detach().to(device=self.device, dtype=torch.float32)
            b_full = b_raw.detach().to(device=self.device, dtype=torch.float32)
            scale = float(scale_opt) if scale_opt is not None else 1.0

            if is_row:
                k_local = eff_w.shape[1]
                k_lo = self.rank * k_local
                k_hi = k_lo + k_local
                a_shard = a_full[:, k_lo:k_hi].contiguous()
                _lora_fold_weight_inplace(base_w, b_full, a_shard, scale, out=eff_w)
            else:
                n_local = r1 - r0
                n_lo = self.rank * n_local
                n_hi = n_lo + n_local
                b_shard = b_full[n_lo:n_hi, :].contiguous()
                _lora_fold_weight_inplace(base_w[r0:r1], b_shard, a_full, scale, out=eff_w[r0:r1])

    @torch.no_grad()
    def reset_lora_weights_inplace(self) -> None:
        """Restore all LoRA state back to zero delta / base weights in-place without invalidating CUDAGraphs."""
        for (layer_idx, grp), base_w in self._base_w_cache.items():
            self._weight_tensor_for_group(layer_idx, grp).copy_(base_w)
        for buf in self._unmerged_lora_groups.values():
            buf.b_group.zero_()

    def _forward_col_proj_nograd(
        self,
        x_2d: torch.Tensor,
        layer_idx: int,
        group_name: str,
        n_slabs: int,
        ws_buf: torch.Tensor | None = None,
        use_static_ws: bool = False,
    ) -> torch.Tensor:
        """Merged ColumnParallel (`qkv`, `gate_up`) forward with optional unmerged-exact FP32 LoRA."""
        w_nk = self._weight_tensor_for_group(layer_idx, group_name)
        buf = self._unmerged_lora_groups.get((layer_idx, group_name)) if self.lora_mode == "unmerged_exact" else None
        if buf is None:
            return _bfly_gemm(
                x_2d,
                w_nk,
                n_local_slabs=n_slabs,
                out_dtype=self.dtype,
                block_k=self.block_k,
                ws_buf=ws_buf,
            )

        M = x_2d.shape[0]
        N_tot = w_nk.shape[0]
        R_tot = buf.a_cat.shape[0]
        y_fp32_out = (
            self._static_lora_y_fp32[: M * N_tot].view(M, N_tot)
            if (use_static_ws and self._static_lora_y_fp32 is not None and self._static_lora_y_fp32.numel() >= M * N_tot)
            else None
        )
        h_out = (
            self._static_lora_h_local[: M * R_tot].view(M, R_tot)
            if (use_static_ws and self._static_lora_h_local is not None and self._static_lora_h_local.numel() >= M * R_tot)
            else None
        )
        y_base_fp32 = _bfly_gemm(
            x_2d,
            w_nk,
            n_local_slabs=n_slabs,
            out_dtype=torch.float32,
            block_k=self.block_k,
            out=y_fp32_out,
            ws_buf=ws_buf,
        )
        h_fp32 = _lora_k_bfly_fp32(x_2d, buf.a_cat, n_local_slabs=n_slabs, out=h_out)
        return _lora_up_add_cast(
            y_base_fp32,
            h_fp32,
            buf.b_group,
            buf.sub_id_vec,
            buf.scale_vec,
            buf.sub_ranges,
            buf.r_max,
            out_dtype=self.dtype,
        )

    def _get_row_pack_buffers(
        self,
        layer_idx: int,
        group_name: str,
        M: int,
        cols: int,
        use_static_ws: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CUDAGraph-safe static FP32 `[M, D + R_tot]` pack/output buffers for fused RowParallel AllReduce."""
        need = M * cols
        if (
            use_static_ws
            and self._static_row_pack_in is not None
            and self._static_row_pack_out is not None
            and self._static_row_pack_in.numel() >= need
            and self._static_row_pack_out.numel() >= need
        ):
            return self._static_row_pack_in[:need].view(M, cols), self._static_row_pack_out[:need].view(M, cols)
        key = (layer_idx, group_name, M, cols)
        pair = self._row_pack_cache.get(key)
        if pair is None:
            pair = (
                torch.empty((M, cols), dtype=torch.float32, device=self.device),
                torch.empty((M, cols), dtype=torch.float32, device=self.device),
            )
            self._row_pack_cache[key] = pair
        return pair

    def _row_parallel_local_partials_nograd(
        self,
        x_2d: torch.Tensor,
        layer_idx: int,
        group_name: str,
        ws_buf: torch.Tensor | None = None,
        use_static_ws: bool = False,
        base_out: torch.Tensor | None = None,
        h_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute local FP32 K-slab partials `(base_partial_fp32, lora_h_local_fp32)` for RowParallel."""
        w_nk = self._weight_tensor_for_group(layer_idx, group_name)
        buf = self._unmerged_lora_groups.get((layer_idx, group_name)) if self.lora_mode == "unmerged_exact" else None
        M = x_2d.shape[0]
        D = w_nk.shape[0]
        if base_out is None and use_static_ws and self._static_lora_y_fp32 is not None and self._static_lora_y_fp32.numel() >= M * D:
            base_out = self._static_lora_y_fp32[: M * D].view(M, D)
        base_part = _bfly_gemm(
            x_2d,
            w_nk,
            n_local_slabs=self.n_local_slabs_row,
            out_dtype=torch.float32,
            block_k=self.block_k,
            out=base_out,
            ws_buf=ws_buf,
        )
        if buf is None or buf.a_cat.shape[0] == 0:
            return base_part, None
        R_tot = buf.a_cat.shape[0]
        if h_out is None and use_static_ws and self._static_lora_h_local is not None and self._static_lora_h_local.numel() >= M * R_tot:
            h_out = self._static_lora_h_local[: M * R_tot].view(M, R_tot)
        h_local = _lora_k_bfly_fp32(x_2d, buf.a_cat, n_local_slabs=self.n_local_slabs_row, out=h_out)
        return base_part, h_local

    def _finish_row_parallel_from_reduced_nograd(
        self,
        y_base_fp32: torch.Tensor,
        h_global_fp32: torch.Tensor | None,
        layer_idx: int,
        group_name: str,
        out_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply optional unmerged-exact FP32 LoRA up-projection onto reduced `y_base_fp32` and cast."""
        buf = self._unmerged_lora_groups.get((layer_idx, group_name)) if self.lora_mode == "unmerged_exact" else None
        if buf is None or h_global_fp32 is None:
            res = y_base_fp32.to(out_dtype)
            if out is not None:
                out.copy_(res)
                return out
            return res
        return _lora_up_add_cast(
            y_base_fp32,
            h_global_fp32,
            buf.b_group,
            buf.sub_id_vec,
            buf.scale_vec,
            buf.sub_ranges,
            buf.r_max,
            out_dtype=out_dtype,
            out=out,
        )

    def _row_parallel_linear_nograd(
        self,
        x_2d: torch.Tensor,
        w_nk: torch.Tensor,
        ar_out: torch.Tensor | None = None,
        ws_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """RowParallel 16-slab butterfly GEMM + NVLink One-Shot AllReduce (`no_grad` / CUDAGraph)."""
        if self.tp_size == 1:
            return _bfly_gemm(
                x_2d,
                w_nk,
                n_local_slabs=self.n_local_slabs_row,
                out_dtype=x_2d.dtype,
                block_k=self.block_k,
                out=ar_out,
                ws_buf=ws_buf,
            )

        partial_f32 = _bfly_gemm(
            x_2d,
            w_nk,
            n_local_slabs=self.n_local_slabs_row,
            out_dtype=torch.float32,
            block_k=self.block_k,
            ws_buf=ws_buf,
        )
        if self.oneshot is not None:
            return self.oneshot.allreduce(partial_f32, out_dtype=x_2d.dtype, out=ar_out)
        res = canonical_nvlink_butterfly_allreduce_fp32(partial_f32, group=self.group).to(x_2d.dtype)
        if ar_out is not None:
            ar_out.copy_(res)
            return ar_out
        return res

    def _forward_row_proj_nograd(
        self,
        x_2d: torch.Tensor,
        layer_idx: int,
        group_name: str,
        ar_out: torch.Tensor | None = None,
        ws_buf: torch.Tensor | None = None,
        use_static_ws: bool = False,
    ) -> torch.Tensor:
        """RowParallel (`o`, `down`) forward with fused single-barrier `[D + R_tot]` LoRA AllReduce."""
        w_nk = self._weight_tensor_for_group(layer_idx, group_name)
        buf = self._unmerged_lora_groups.get((layer_idx, group_name)) if self.lora_mode == "unmerged_exact" else None
        if buf is None or buf.a_cat.shape[0] == 0:
            return self._row_parallel_linear_nograd(x_2d, w_nk, ar_out=ar_out, ws_buf=ws_buf)

        if self.tp_size == 1:
            y_base_fp32, h_fp32 = self._row_parallel_local_partials_nograd(
                x_2d, layer_idx, group_name, ws_buf=ws_buf, use_static_ws=use_static_ws
            )
            return self._finish_row_parallel_from_reduced_nograd(
                y_base_fp32, h_fp32, layer_idx, group_name, out_dtype=x_2d.dtype, out=ar_out
            )

        # Pack `[partial_f32, h_local]` into one static `[M, D + R_tot]` FP32 buffer so each
        # RowParallel layer executes ONE cross-GPU butterfly AllReduce instead of two!
        M = x_2d.shape[0]
        D = w_nk.shape[0]
        R_tot = buf.a_cat.shape[0]
        pack_in, pack_out = self._get_row_pack_buffers(layer_idx, group_name, M, D + R_tot, use_static_ws)
        base_slice = pack_in[:, :D] if M == 1 else None
        partial_f32, _ = self._row_parallel_local_partials_nograd(
            x_2d,
            layer_idx,
            group_name,
            ws_buf=ws_buf,
            use_static_ws=use_static_ws,
            base_out=base_slice,
            h_out=pack_in[:, D:],
        )
        if base_slice is None:
            pack_in[:, :D].copy_(partial_f32)

        if self.oneshot is not None:
            reduced = self.oneshot.allreduce(pack_in, out_dtype=torch.float32, out=pack_out)
        else:
            reduced = canonical_nvlink_butterfly_allreduce_fp32(pack_in, group=self.group)

        return self._finish_row_parallel_from_reduced_nograd(
            reduced[:, :D], reduced[:, D:], layer_idx, group_name, out_dtype=x_2d.dtype, out=ar_out
        )

    @torch.no_grad()
    def _forward_layers_with_cache(
        self,
        input_ids: torch.Tensor,
        pos_base: torch.Tensor,
        kv_start: torch.Tensor,
        return_log_probs: bool = True,
        last_token_only: bool = False,
        use_static_ws: bool = False,
        compute_logits: bool = True,
        _skip_lora_sync: bool = False,
    ) -> torch.Tensor | None:
        """Shared canonical forward for both `prefill_kv_cache` (`T >= 1`) and `decode_step` (`T = 1`)."""
        if not _skip_lora_sync and not use_static_ws and not _is_stream_capturing():
            self._sync_attached_lora_to_static_buffers()
        B, T = input_ids.shape
        k_cache, v_cache = self.ensure_kv_cache(B)
        x = F.embedding(input_ids, self.embed_weight)  # [B, T, D]
        ws_buf = self._static_slab_ws if use_static_ws else None
        ar_out = self._static_ar_out if (use_static_ws and T == 1) else None

        for layer_idx in range(self.n_layers):
            # 1. Pre-attention RMSNorm + merged ColumnParallel QKV (+ optional unmerged FP32 LoRA)
            h = batch_invariant_rmsnorm(x, self.in_norms[layer_idx], eps=self.rms_norm_eps)
            qkv = self._forward_col_proj_nograd(
                h.reshape(B * T, self.hidden_size),
                layer_idx,
                "qkv",
                self.n_slabs_col,
                ws_buf=ws_buf,
                use_static_ws=use_static_ws,
            ).view(B, T, -1)

            # 2. Fused QKV slice + head q_norm/k_norm + exact RoPE + KV-cache scatter
            q_rot = _qkv_norm_rope_scatter_fwd(
                qkv,
                self.q_norms[layer_idx],
                self.k_norms[layer_idx],
                self.cos_table,
                self.sin_table,
                pos_base,
                kv_start,
                k_cache[layer_idx, :B],
                v_cache[layer_idx, :B],
                self.n_heads_local,
                self.n_kv_heads_local,
                self.head_dim,
                self.rms_norm_eps,
            )

            # 3. Batched BI-FlashDecode (`page_size = 64`, `BLOCK_M = 16`)
            attn_out, _ = _batched_bi_flashdecode_fwd(
                q_rot,
                k_cache[layer_idx, :B],
                v_cache[layer_idx, :B],
                pos_base,
                kv_start,
                page_size=self.page_size,
                save_lse=False,
            )

            # 4. RowParallel `o_proj` (16-slab butterfly + NVLink One-Shot AllReduce) + residual
            o_proj = self._forward_row_proj_nograd(
                attn_out.reshape(B * T, self.q_dim_local),
                layer_idx,
                "o",
                ar_out=ar_out,
                ws_buf=ws_buf,
                use_static_ws=use_static_ws,
            ).view(B, T, self.hidden_size)
            x = x + o_proj

            # 5. Post-attention RMSNorm + merged ColumnParallel GateUp + fused SwiGLU
            h2 = batch_invariant_rmsnorm(x, self.post_norms[layer_idx], eps=self.rms_norm_eps)
            gate_up = self._forward_col_proj_nograd(
                h2.reshape(B * T, self.hidden_size),
                layer_idx,
                "gate_up",
                self.n_slabs_mlp,
                ws_buf=ws_buf,
                use_static_ws=use_static_ws,
            ).view(B, T, 2 * self.i_local)
            act = batch_invariant_swiglu(gate_up)

            # 6. RowParallel `down_proj` (16-slab butterfly + NVLink One-Shot AllReduce) + residual
            down = self._forward_row_proj_nograd(
                act.reshape(B * T, self.i_local),
                layer_idx,
                "down",
                ar_out=ar_out,
                ws_buf=ws_buf,
                use_static_ws=use_static_ws,
            ).view(B, T, self.hidden_size)
            x = x + down

        if not compute_logits:
            return None

        if last_token_only:
            x = x[:, -1:, :]
        x_norm = batch_invariant_rmsnorm(x, self.final_norm_weight, eps=self.rms_norm_eps)
        M_out = x_norm.shape[0] * x_norm.shape[1]
        logits = _bfly_gemm(
            x_norm.reshape(M_out, self.hidden_size),
            self.lm_head_weight,
            n_local_slabs=1,
            out_dtype=self.dtype,
            block_k=self.block_k,
        ).view(x_norm.shape[0], x_norm.shape[1], self.vocab_size)

        if return_log_probs:
            return batch_invariant_log_softmax(logits, dim=-1, half_to_float=True)
        return logits

    @staticmethod
    def _kv_start_from_attention_mask(
        attention_mask: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute left-padding start indices `kv_start_pos [B]` (`int32`) from `attention_mask`."""
        if attention_mask is None:
            return torch.zeros((batch_size,), dtype=torch.int32, device=device)
        if attention_mask.shape[1] > 1 and bool((attention_mask[:, :-1] > attention_mask[:, 1:]).any()):
            raise ValueError("attention_mask must be left-padded (leading 0s followed by 1s)")
        # Left-padded mask: leading 0s followed by 1s; first 1 index == number of leading 0s
        return (attention_mask == 0).sum(dim=1).to(dtype=torch.int32, device=device)

    @torch.no_grad()
    def prefill_kv_cache(
        self,
        prompt_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_log_probs: bool = True,
        compute_logits: bool = False,
        *,
        _skip_lora_sync: bool = False,
    ) -> torch.Tensor | None:
        """Populate static KV cache for `prompt_ids [B, L]` using canonical kernels."""
        B, L = prompt_ids.shape
        assert L <= self.max_seq_len
        pos_base = torch.zeros((B,), dtype=torch.int32, device=self.device)
        kv_start = self._kv_start_from_attention_mask(attention_mask, B, self.device)
        return self._forward_layers_with_cache(
            prompt_ids,
            pos_base,
            kv_start,
            return_log_probs=return_log_probs,
            last_token_only=True,
            compute_logits=compute_logits,
            _skip_lora_sync=_skip_lora_sync,
        )

    @torch.no_grad()
    def decode_step_eager(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_start_pos: torch.Tensor | None = None,
        return_log_probs: bool = True,
        *,
        _skip_lora_sync: bool = False,
    ) -> torch.Tensor:
        """Run a single `T = 1` decode step eagerly (returns `[B, V]` logits or FP32 log_probs)."""
        B = input_ids.shape[0]
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(1)
        if kv_start_pos is None:
            kv_start_pos = torch.zeros((B,), dtype=torch.int32, device=self.device)
        out = self._forward_layers_with_cache(
            input_ids,
            pos_ids.to(torch.int32),
            kv_start_pos.to(torch.int32),
            return_log_probs=return_log_probs,
            _skip_lora_sync=_skip_lora_sync,
        )
        assert out is not None
        return out[:, 0, :]

    @torch.no_grad()
    def capture_decode_graph(
        self,
        batch_size: int,
        return_log_probs: bool = True,
        warmup_steps: int = 2,
        *,
        _skip_lora_sync: bool = False,
    ) -> None:
        """
        Capture the ENTIRE 36-layer `T = 1` TP decode step (`input_ids [B, 1] -> [B, V]`)
        into ONE ``torch.cuda.CUDAGraph``.
        """
        assert self.device.type == "cuda", "capture_decode_graph requires a CUDA device"
        if not _skip_lora_sync:
            self._sync_attached_lora_to_static_buffers()
        self.ensure_kv_cache(batch_size)
        assert self.k_cache is not None and self.v_cache is not None
        k0_bak = self.k_cache[:, :batch_size, :, :1, :].clone()
        v0_bak = self.v_cache[:, :batch_size, :, :1, :].clone()
        self._graph_batch_size = batch_size
        self._graph_return_log_probs = return_log_probs

        self._static_input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        self._static_pos_ids = torch.zeros((batch_size,), dtype=torch.int32, device=self.device)
        self._static_kv_start = torch.zeros((batch_size,), dtype=torch.int32, device=self.device)

        # Static L2-sized FP32 slab workspace shared across all layers inside the graph
        max_ws_elems = max(
            self.n_slabs_col * batch_size * (self.q_dim_local + 2 * self.kv_dim_local),
            self.n_slabs_mlp * batch_size * (2 * self.i_local),
            self.n_local_slabs_row * batch_size * self.hidden_size,
        )
        self._static_slab_ws = torch.empty((max_ws_elems,), dtype=torch.float32, device=self.device)
        self._static_ar_out = torch.empty((batch_size, self.hidden_size), dtype=self.dtype, device=self.device)

        max_n_tot = max(self.q_dim_local + 2 * self.kv_dim_local, 2 * self.i_local, self.hidden_size)
        max_r_tot = max([b.a_cat.shape[0] for b in self._unmerged_lora_groups.values()] + [96])
        self._static_lora_y_fp32 = torch.empty((batch_size * max_n_tot,), dtype=torch.float32, device=self.device)
        self._static_lora_h_local = torch.empty((batch_size * max_r_tot,), dtype=torch.float32, device=self.device)
        if self.tp_size > 1:
            pack_elems = batch_size * (self.hidden_size + max_r_tot)
            self._static_row_pack_in = torch.empty((pack_elems,), dtype=torch.float32, device=self.device)
            self._static_row_pack_out = torch.empty((pack_elems,), dtype=torch.float32, device=self.device)

        # Warmup eager runs compile all Triton kernels and keep TP ranks in lockstep
        for _ in range(warmup_steps):
            _ = self._forward_layers_with_cache(
                self._static_input_ids,
                self._static_pos_ids,
                self._static_kv_start,
                return_log_probs=return_log_probs,
                use_static_ws=True,
            )
        torch.cuda.synchronize(self.device)
        if self.tp_size > 1 and dist.is_initialized():
            dist.barrier(group=self.group)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_3d = self._forward_layers_with_cache(
                self._static_input_ids,
                self._static_pos_ids,
                self._static_kv_start,
                return_log_probs=return_log_probs,
                use_static_ws=True,
            )
            assert out_3d is not None
            self._static_output = out_3d[:, 0, :]

        self.k_cache[:, :batch_size, :, :1, :].copy_(k0_bak)
        self.v_cache[:, :batch_size, :, :1, :].copy_(v0_bak)
        torch.cuda.synchronize(self.device)
        if self.tp_size > 1 and dist.is_initialized():
            dist.barrier(group=self.group)
        self._decode_graph = graph
        self._lora_topology_dirty = False

    @torch.no_grad()
    def decode_step_captured(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_start_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replay the captured 36-layer TP `CUDAGraph` after in-place static buffer updates."""
        assert self._decode_graph is not None
        if self._lora_topology_dirty:
            self.capture_decode_graph(
                batch_size=self._graph_batch_size, return_log_probs=self._graph_return_log_probs
            )
        assert self._static_input_ids is not None
        assert self._static_pos_ids is not None
        assert self._static_kv_start is not None
        assert self._static_output is not None

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(1)
        assert input_ids.shape == (self._graph_batch_size, 1)
        self._static_input_ids.copy_(input_ids)
        self._static_pos_ids.copy_(pos_ids)
        if kv_start_pos is not None:
            self._static_kv_start.copy_(kv_start_pos)
        else:
            self._static_kv_start.zero_()
        self._decode_graph.replay()
        return self._static_output

    @torch.no_grad()
    def generate_rollouts(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        attention_mask: torch.Tensor | None = None,
        uniform_samples: torch.Tensor | None = None,
        seed: int = 2026,
        use_cudagraph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate `max_new_tokens` rollouts with zero per-token host syncs.

        Prefills `prompt_ids[:, :-1]` into KV cache and runs `max_new_tokens` `T = 1`
        decode steps (all captured inside ONE `CUDAGraph` when `use_cudagraph=True`),
        returning `(full_ids [B, L + max_new_tokens], gen_ids [B, max_new_tokens],
        gen_log_probs [B, max_new_tokens] fp32)`.
        """
        self._sync_attached_lora_to_static_buffers()
        B, L = prompt_ids.shape
        assert L >= 1 and L + max_new_tokens <= self.max_seq_len
        prompt_dev = prompt_ids.to(device=self.device, dtype=torch.long)
        kv_start = self._kv_start_from_attention_mask(attention_mask, B, self.device)

        if (
            use_cudagraph
            and self.device.type == "cuda"
            and (
                self._decode_graph is None
                or self._graph_batch_size != B
                or not self._graph_return_log_probs
                or self._lora_topology_dirty
            )
        ):
            self.capture_decode_graph(batch_size=B, return_log_probs=True, _skip_lora_sync=True)

        # Prefill prompt prefix [0 .. L-2] so all `max_new_tokens` outputs come from T=1 decode
        if L > 1:
            self.prefill_kv_cache(
                prompt_dev[:, :-1],
                attention_mask=attention_mask[:, :-1] if attention_mask is not None else None,
                compute_logits=False,
                _skip_lora_sync=True,
            )

        if temperature > 0.0:
            if uniform_samples is None:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                u_all = torch.rand((max_new_tokens, B), generator=gen, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
                u_dev = u_all.to(self.device)
            else:
                u_dev = uniform_samples.to(device=self.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        else:
            u_dev = None

        # Precompute GPU position table so decode loop does zero host->device syncs
        pos_table = torch.arange(L - 1, L - 1 + max_new_tokens, dtype=torch.int32, device=self.device)
        pos_table_2d = pos_table[:, None].expand(max_new_tokens, B).contiguous()

        cur_ids = prompt_dev[:, -1:].contiguous()
        gen_ids = torch.empty((B, max_new_tokens), dtype=torch.long, device=self.device)
        gen_log_probs = torch.empty((B, max_new_tokens), dtype=torch.float32, device=self.device)

        use_graph_now = use_cudagraph and self.device.type == "cuda" and self._decode_graph is not None
        if use_graph_now:
            assert self._static_kv_start is not None
            self._static_kv_start.copy_(kv_start)

        for step in range(max_new_tokens):
            if use_graph_now:
                assert self._static_input_ids is not None
                assert self._static_pos_ids is not None
                assert self._static_output is not None
                self._static_input_ids.copy_(cur_ids)
                self._static_pos_ids.copy_(pos_table_2d[step])
                self._decode_graph.replay()  # type: ignore[union-attr]
                log_probs = self._static_output
            else:
                log_probs = self.decode_step_eager(
                    cur_ids, pos_table_2d[step], kv_start_pos=kv_start, return_log_probs=True, _skip_lora_sync=True
                )

            if temperature <= 0.0 or u_dev is None:
                next_tok = torch.argmax(log_probs, dim=-1)
            else:
                if temperature == 1.0:
                    probs = torch.exp(log_probs)
                else:
                    probs = torch.softmax(log_probs / float(temperature), dim=-1)
                cdf = torch.cumsum(probs, dim=-1)
                u_scaled = (u_dev[step] * cdf[:, -1]).unsqueeze(-1)
                next_tok = torch.searchsorted(cdf, u_scaled).squeeze(-1).clamp(0, self.vocab_size - 1)

            chosen_lp = log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            gen_ids[:, step] = next_tok
            gen_log_probs[:, step] = chosen_lp
            cur_ids = next_tok.unsqueeze(1)

        full_ids = torch.cat([prompt_dev, gen_ids], dim=1)
        return full_ids, gen_ids, gen_log_probs

    def _prefill_linear_with_lora(
        self,
        x: torch.Tensor,
        layer_idx: int,
        group_name: str,
        proj_names: tuple[str, ...] | None = None,
        n_local_slabs: int = 1,
    ) -> torch.Tensor:
        """
        Execute canonical butterfly linear for `forward_prefill_tp1`:
          - In `lora_mode="unmerged_exact"`, evaluates exact canonical K-slab FP32 LoRA
            with full standard analytical autograd (`_UnmergedExactBflyLinearFn`, zero STE).
          - In `lora_mode="folded_ste"`, folds BF16 `W_eff` via `_CanonicalBflyLinearFn`.
        """
        if proj_names is None:
            proj_names = self._GROUP_CANONICAL_PROJS[group_name]
        eff_w = self._weight_tensor_for_group(layer_idx, group_name)
        orig_shape = x.shape

        if self.lora_mode == "unmerged_exact":
            active_mods: list[tuple[str, int, int, LoRAAdapterParam]] = []
            proj_upd: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]] = {}
            lora_tensors: list[torch.Tensor] = []
            for proj in proj_names:
                key = self._lora_key(layer_idx, proj)
                if key in self.lora_adapters:
                    mod = self.lora_adapters[key]
                    assert isinstance(mod, LoRAAdapterParam)
                    _, r0, r1, _ = self._proj_to_group_and_slice(proj)
                    active_mods.append((proj, r0, r1, mod))
                    proj_upd[proj] = (mod.lora_A, mod.lora_B, mod.scale)
                    lora_tensors.extend([mod.lora_A, mod.lora_B])

            target_buf = self._unmerged_lora_groups.get((layer_idx, group_name))
            if active_mods:
                with torch.no_grad():
                    target_buf = self._upsert_unmerged_group_inplace(
                        layer_idx, group_name, proj_upd, already_local=True
                    )
                if torch.is_grad_enabled() and (x.requires_grad or any(t.requires_grad for t in lora_tensors)):
                    unmerged_meta = tuple(
                        (target_buf.sub_projs.index(proj), r0, r1, mod.rank, mod.scale)
                        for proj, r0, r1, mod in active_mods
                    )
                    return _UnmergedExactBflyLinearFn.apply(
                        x, eff_w, n_local_slabs, self.block_k, target_buf, unmerged_meta, *lora_tensors
                    )

            if target_buf is not None:
                x_2d = x.detach().reshape(-1, orig_shape[-1]).contiguous()
                y_base_fp32 = _bfly_gemm(
                    x_2d, eff_w, n_local_slabs=n_local_slabs, out_dtype=torch.float32, block_k=self.block_k
                )
                h_fp32 = _lora_k_bfly_fp32(x_2d, target_buf.a_cat, n_local_slabs=n_local_slabs)
                out_2d = _lora_up_add_cast(
                    y_base_fp32,
                    h_fp32,
                    target_buf.b_group,
                    target_buf.sub_id_vec,
                    target_buf.scale_vec,
                    target_buf.sub_ranges,
                    target_buf.r_max,
                    out_dtype=x.dtype,
                )
                return out_2d.reshape(*orig_shape[:-1], eff_w.shape[0])

            lora_meta: list[tuple[int, int, float]] = []
            lora_tensors = []
        else:
            lora_meta = []
            lora_tensors = []
            for proj in proj_names:
                key = self._lora_key(layer_idx, proj)
                if key in self.lora_adapters:
                    mod = self.lora_adapters[key]
                    assert isinstance(mod, LoRAAdapterParam)
                    _, r0, r1, is_row = self._proj_to_group_and_slice(proj)
                    base_w = self._get_base_weight_buffer(layer_idx, group_name)
                    with torch.no_grad():
                        if is_row:
                            _lora_fold_weight_inplace(base_w, mod.lora_B.detach(), mod.lora_A.detach(), mod.scale, out=eff_w)
                        else:
                            _lora_fold_weight_inplace(
                                base_w[r0:r1], mod.lora_B.detach(), mod.lora_A.detach(), mod.scale, out=eff_w[r0:r1]
                            )
                    lora_meta.append((r0, r1, mod.scale))
                    lora_tensors.extend([mod.lora_A, mod.lora_B])

        if torch.is_grad_enabled() and (x.requires_grad or any(t.requires_grad for t in lora_tensors)):
            return _CanonicalBflyLinearFn.apply(
                x, eff_w, None, n_local_slabs, self.block_k, tuple(lora_meta), *lora_tensors
            )

        out_2d = _bfly_gemm(
            x.reshape(-1, orig_shape[-1]).contiguous(),
            eff_w,
            n_local_slabs=n_local_slabs,
            out_dtype=x.dtype,
            block_k=self.block_k,
        )
        return out_2d.reshape(*orig_shape[:-1], eff_w.shape[0])

    def forward_prefill_tp1(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        return_log_probs: bool = True,
        logit_slice: slice | None = None,
    ) -> torch.Tensor:
        """
        Bit-exact `TP = 1` batched prefill forward WITH autograd support for LoRA training.

        Uses the exact same `n_slabs_col`, `n_slabs_mlp`, `n_slabs_row` (16-slab butterfly),
        `q_norm`/`k_norm`, RoPE, `page_size = 64` BI-FlashDecode attention tree, fused SwiGLU,
        and `batch_invariant_log_softmax` as `2x H100 TP=2` `CUDAGraph` decode, guaranteeing
        `0` bit flips, `KL === 0.0`, and `IS === 1.0` across H100 and B200.
        """
        assert self.tp_size == 1, "forward_prefill_tp1 requires tp_size == 1"
        B, S = input_ids.shape
        assert S <= self.max_seq_len
        t_cap = ((S + self.page_size - 1) // self.page_size) * self.page_size

        ids_dev = input_ids.to(device=self.device, dtype=torch.long)
        pos_base = torch.zeros((B,), dtype=torch.int32, device=self.device)
        kv_start = self._kv_start_from_attention_mask(attention_mask, B, self.device)

        x = F.embedding(ids_dev, self.embed_weight)  # [B, S, D]
        kv_shape = (B, self.n_kv_heads_local, t_cap, self.head_dim)
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if not torch.is_grad_enabled():
            shared_kv = (
                torch.empty(kv_shape, dtype=self.dtype, device=self.device),
                torch.empty(kv_shape, dtype=self.dtype, device=self.device),
            )

        for layer_idx in range(self.n_layers):
            h = batch_invariant_rmsnorm(x, self.in_norms[layer_idx], eps=self.rms_norm_eps)
            qkv = self._prefill_linear_with_lora(h, layer_idx, "qkv", n_local_slabs=self.n_slabs_col)

            if torch.is_grad_enabled() and qkv.requires_grad:
                q_rot, k_buf, v_buf = _CanonicalQKVNormRoPEFn.apply(
                    qkv,
                    self.q_norms[layer_idx],
                    self.k_norms[layer_idx],
                    self.cos_table,
                    self.sin_table,
                    pos_base,
                    kv_start,
                    t_cap,
                    self.n_heads_local,
                    self.n_kv_heads_local,
                    self.head_dim,
                    self.rms_norm_eps,
                )
                attn_out = _CanonicalBatchedFlashDecodeFn.apply(
                    q_rot, k_buf, v_buf, pos_base, kv_start, self.page_size
                )
            else:
                if shared_kv is not None:
                    k_buf, v_buf = shared_kv
                    k_buf.zero_()
                    v_buf.zero_()
                else:
                    k_buf = torch.zeros(kv_shape, dtype=self.dtype, device=self.device)
                    v_buf = torch.zeros(kv_shape, dtype=self.dtype, device=self.device)
                q_rot = _qkv_norm_rope_scatter_fwd(
                    qkv,
                    self.q_norms[layer_idx],
                    self.k_norms[layer_idx],
                    self.cos_table,
                    self.sin_table,
                    pos_base,
                    kv_start,
                    k_buf,
                    v_buf,
                    self.n_heads_local,
                    self.n_kv_heads_local,
                    self.head_dim,
                    self.rms_norm_eps,
                )
                attn_out, _ = _batched_bi_flashdecode_fwd(
                    q_rot, k_buf, v_buf, pos_base, kv_start, page_size=self.page_size, save_lse=False
                )

            o_proj = self._prefill_linear_with_lora(
                attn_out.reshape(B, S, self.q_dim_local),
                layer_idx,
                "o",
                n_local_slabs=self.n_local_slabs_row,
            )
            x = x + o_proj

            h2 = batch_invariant_rmsnorm(x, self.post_norms[layer_idx], eps=self.rms_norm_eps)
            gate_up = self._prefill_linear_with_lora(h2, layer_idx, "gate_up", n_local_slabs=self.n_slabs_mlp)
            act = batch_invariant_swiglu(gate_up)

            down = self._prefill_linear_with_lora(act, layer_idx, "down", n_local_slabs=self.n_local_slabs_row)
            x = x + down

        if logit_slice is not None:
            x = x[:, logit_slice, :]

        x_norm = batch_invariant_rmsnorm(x, self.final_norm_weight, eps=self.rms_norm_eps)
        if torch.is_grad_enabled() and x_norm.requires_grad:
            logits = _CanonicalBflyLinearFn.apply(
                x_norm, self.lm_head_weight, None, 1, self.block_k, ()
            )
        else:
            logits = _bfly_gemm(
                x_norm.reshape(-1, self.hidden_size).contiguous(),
                self.lm_head_weight,
                n_local_slabs=1,
                out_dtype=self.dtype,
                block_k=self.block_k,
            ).view(x_norm.shape[0], x_norm.shape[1], self.vocab_size)

        if not return_log_probs:
            return logits
        if torch.is_grad_enabled() and logits.requires_grad:
            return _CanonicalLogSoftmaxFn.apply(logits)
        return batch_invariant_log_softmax(logits, dim=-1, half_to_float=True)


__all__ = [
    "CUDAGraphTPQwen3Engine",
    "LoRAAdapterParam",
    "Qwen3EngineConfig",
    "build_canonical_rope_tables",
]
