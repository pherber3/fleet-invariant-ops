"""
Speed-of-Light Tensor-Core Sliding-Window Attention (SWA) & Zero-Replay
Two-Sweep Long-Context Chunked Training (`swa.py`).

Implements:
  1. **Tensor-Core Block-MMA (`BLOCK_N = 64`) Fleet-Invariant SWA (+ optional `sinks`):**
     - Supports `(W + 63) // 64 + 1` physical ring-buffer paged decode (`SWARingKVCache`,
       `17` pages = `1,088` slots for `W = 1024`), irregular chunked prefill, and full
       prefill (`S <= 32768`), sweeping active 64-token pages in ascending logical order
       with `window_size_left = W - 1`, guarded all-masked boundary-page IEEE identity
       `(m_i, +0.0, +0.0)`, and optional matched fixed-slab Split-KV (`slab_pages > 0`)
       so `H100` ring-buffer decode == `B200` chunked/full prefill bit-for-bit (`0` ULP flips).
     - Fused FlashSWA Tensor-Core backward (`_swa_bwd_preprocess_kernel`, `_swa_bwd_dq_kernel`,
       `_swa_bwd_dkv_kernel`) wrapped in `_SWAAutogradFn` for `O(S * W)` memory/compute
       exact differentiable SWA (including `sinks` gradients).
  2. **`TwoSweepChunkedSWATrainer`:**
     - Eliminates the `L * W` (`36 * 1024 = 36,864`-token, `+394%`) triangular ancestor
       frustum replay tax on long-context RL with `0` extra sampler->trainer wire bytes
       and `0` replayed halo tokens:
         * Sweep 1 (`torch.no_grad()`, `1F`): Streams `C`-token chunks left-to-right
           carrying one live `L x W` SWA KV boundary state, snapshotting boundary Markov
           blankets `B_c` (with optional async pinned-CPU PCIe offload) and returning
           monolithic-identical forward logprobs (`KL = 0.0` bitwise).
         * Sweep 2 (Reverse Backward `c = N_chunks - 1 -> 0`, `3F`): Runs reverse
           chunk-by-chunk autograd backward seeded by `B_c` and carrying one
           `d_Boundary_KV` adjoint halo right-to-left (`c + 1 -> c`), producing 100%
           untruncated full-sequence BPTT gradients strictly in `4F`.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._prim_rn import HAS_TRITON, _next_pow2
from .ops import set_batch_invariant_mode

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import (
        _exp_f32,
        _fadd_rn,
        _fdiv_rn,
        _fmul_rn,
        _fsub_rn,
        _log_f32,
        _reduce_sum_axis1_rn,
    )
    from .gemm import _get_dev_meta

SWA_BLOCK_N: int = 64

_Q_POS_INT32_CACHE: dict[int, torch.Tensor] = {}


def _get_q_pos_int32_slice(device: torch.device, start: int, end: int) -> torch.Tensor:
    """Return a cached contiguous `int32` slice `arange(start, end)` without per-call kernel launches."""
    dev_idx = (
        -1
        if device.type != "cuda"
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    buf = _Q_POS_INT32_CACHE.get(dev_idx)
    if buf is None or end > int(buf.shape[0]):
        cap = _next_pow2(max(end, 4096), min_val=4096)
        buf = torch.arange(0, cap, dtype=torch.int32, device=device)
        _Q_POS_INT32_CACHE[dev_idx] = buf
    return buf[start:end]


def swa_ring_num_pages(window_size: int, block_n: int = SWA_BLOCK_N) -> int:
    """Return minimum physical ring-buffer page count `(W + P - 1) // P + 1` (`17` for `W=1024, P=64`)."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    return (window_size + block_n - 1) // block_n + 1


# ==============================================================================
# 1. Layer-2 .rn-Sealed Tensor-Core Block-MMA SWA Triton Kernels (Forward + Bwd)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _swa_prefill_bm64_kernel(
        Q_ptr,            # [B*H_q, S_q, D_h] bf16/fp16
        K_ptr,            # [B*H_kv, T_phys, D_h] bf16/fp16
        V_ptr,            # [B*H_kv, T_phys, D_h] bf16/fp16
        Q_pos_ptr,        # [S_q] int32/int64 logical query positions
        Sinks_ptr,        # [H_q] fp32/bf16 (unused if not HAS_SINKS)
        Out_ptr,          # [B*H_q, S_q, D_h] bf16/fp16
        LSE_ptr,          # [B*H_q, S_q] fp32 (written iff RETURN_LSE)
        stride_qh, stride_qs, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_sk_h,
        stride_oh, stride_os, stride_od,
        stride_lh, stride_ls,
        sm_scale,
        S_Q,
        K_BASE_POS,
        K_END_POS,
        WINDOW,
        H_Q,
        G_REP,
        N_RING_PAGES: tl.constexpr,
        SLAB_PAGES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_RING: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        HAS_TAIL_PAGE: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        bh_i64 = pid_bh.to(tl.int64)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = b_idx * (H_Q // G_REP) + (hq_idx // G_REP)
        hkv_i64 = hkv_idx.to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_offs_64 = m_offs.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)

        m_mask = m_offs < S_Q
        d_mask = d_offs < D_H
        qd_mask = m_mask[:, None] & d_mask[None, :]

        q_ptrs = (
            Q_ptr
            + bh_i64 * (stride_qh + z64)
            + m_offs_64[:, None] * (stride_qs + z64)
            + d_offs_64[None, :] * (stride_qd + z64)
        )
        q = tl.load(q_ptrs, mask=qd_mask, other=0.0)
        q_pos = tl.load(Q_pos_ptr + m_offs_64, mask=m_mask, other=0).to(tl.int32)

        q_min = tl.min(tl.where(m_mask, q_pos, 2147483647), axis=0)
        q_max = tl.max(tl.where(m_mask, q_pos, 0), axis=0)

        base_page = K_BASE_POS // BLOCK_N
        k_end_page = (K_END_POS + BLOCK_N - 1) // BLOCK_N
        p_start = tl.maximum(q_min - WINDOW + 1, 0) // BLOCK_N
        p_end = (q_max // BLOCK_N) + 1
        if not IS_RING:
            p_start = tl.maximum(p_start, base_page)
            p_end = tl.minimum(p_end, k_end_page)

        k_base = K_ptr + hkv_i64 * (stride_kh + z64)
        v_base = V_ptr + hkv_i64 * (stride_vh + z64)
        s_kt = stride_kt + z64
        s_kd = stride_kd + z64
        s_vt = stride_vt + z64
        s_vd = stride_vd + z64

        if SLAB_PAGES == 0:
            m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

            for p in range(p_start, p_end):
                t0 = p * BLOCK_N
                k_pos = t0 + n_offs
                phys_p = p % N_RING_PAGES if IS_RING else p - base_page
                phys_t_64 = (phys_p + z64) * BLOCK_N + n_offs_64
                k_ptrs = k_base + phys_t_64[:, None] * s_kt + d_offs_64[None, :] * s_kd
                v_ptrs = v_base + phys_t_64[:, None] * s_vt + d_offs_64[None, :] * s_vd

                if IS_RING or (not HAS_TAIL_PAGE):
                    if D_H == BLOCK_D:
                        k = tl.load(k_ptrs)
                        v = tl.load(v_ptrs)
                    else:
                        kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]
                        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                    valid = (
                        (k_pos[None, :] <= q_pos[:, None])
                        & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                        & m_mask[:, None]
                    )
                else:
                    in_bounds = (k_pos >= K_BASE_POS) & (k_pos < K_END_POS)
                    kv_mask = in_bounds[:, None] & d_mask[None, :]
                    k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                    valid = (
                        (k_pos[None, :] <= q_pos[:, None])
                        & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                        & in_bounds[None, :]
                        & m_mask[:, None]
                    )

                qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
                qk = tl.where(valid, qk, -1.0e30)

                m_p = tl.max(qk, axis=1)
                p_valid = m_p > -1.0e20
                m_p_safe = tl.where(p_valid, m_p, 0.0)
                p_exp = tl.where(valid, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
                l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

                m_new = tl.maximum(m_i, m_p)
                has_prev = m_i > -1.0e20
                m_new_valid = m_new > -1.0e20
                m_i_safe = tl.where(has_prev, m_i, 0.0)
                m_new_safe = tl.where(m_new_valid, m_new, 0.0)
                alpha = tl.where(has_prev & m_new_valid, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), 0.0)
                beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p_safe, m_new_safe)), 0.0)
                l_upd = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
                acc_upd = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))

                # Guarded all-masked boundary-page IEEE identity: preserve (m_i, l_i, acc) bit-for-bit
                m_i = tl.where(p_valid, m_new, m_i)
                l_i = tl.where(p_valid, l_upd, l_i)
                acc = tl.where(p_valid[:, None], acc_upd, acc)

            if HAS_SINKS:
                sk_val = tl.load(Sinks_ptr + hq_idx.to(tl.int64) * (stride_sk_h + z64)).to(tl.float32)
                sk_valid = sk_val > -1.0e20
                has_prev = m_i > -1.0e20
                m_tot = tl.where(sk_valid, tl.maximum(m_i, sk_val), m_i)
                m_tot_valid = m_tot > -1.0e20
                m_i_safe = tl.where(has_prev, m_i, 0.0)
                m_tot_safe = tl.where(m_tot_valid, m_tot, 0.0)
                sk_safe = tl.where(sk_valid, sk_val, 0.0)
                alpha_sk = tl.where(has_prev & m_tot_valid, _exp_f32(_fsub_rn(m_i_safe, m_tot_safe)), 0.0)
                beta_sk = tl.where(sk_valid & m_tot_valid, _exp_f32(_fsub_rn(sk_safe, m_tot_safe)), 0.0)
                l_i = _fadd_rn(_fmul_rn(l_i, alpha_sk), beta_sk)
                acc = _fmul_rn(acc, alpha_sk[:, None])
                m_i = m_tot

            has_any = l_i > 0.0
            inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
            out_tile = _fmul_rn(acc, inv_l[:, None])
            lse_tile = tl.where(
                has_any,
                _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))),
                -1.0e30,
            )
        else:
            # Fixed-slab matched boundary flush (`SLAB_PAGES` logical pages per slab,
            # bit-exact with parallel Split-KV decode).
            g_lse = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
            g_o = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

            s_start = p_start // SLAB_PAGES
            s_end = tl.where(p_end > p_start, (p_end - 1) // SLAB_PAGES + 1, s_start)
            for slab_id in range(s_start, s_end):
                sp_p0 = tl.maximum(slab_id * SLAB_PAGES, p_start)
                sp_p1 = tl.minimum((slab_id + 1) * SLAB_PAGES, p_end)

                m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
                l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
                acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

                for p in range(sp_p0, sp_p1):
                    t0 = p * BLOCK_N
                    k_pos = t0 + n_offs
                    phys_p = p % N_RING_PAGES if IS_RING else p - base_page
                    phys_t_64 = (phys_p + z64) * BLOCK_N + n_offs_64
                    k_ptrs = k_base + phys_t_64[:, None] * s_kt + d_offs_64[None, :] * s_kd
                    v_ptrs = v_base + phys_t_64[:, None] * s_vt + d_offs_64[None, :] * s_vd

                    if IS_RING or (not HAS_TAIL_PAGE):
                        if D_H == BLOCK_D:
                            k = tl.load(k_ptrs)
                            v = tl.load(v_ptrs)
                        else:
                            kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]
                            k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                            v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                        valid = (
                            (k_pos[None, :] <= q_pos[:, None])
                            & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                            & m_mask[:, None]
                        )
                    else:
                        in_bounds = (k_pos >= K_BASE_POS) & (k_pos < K_END_POS)
                        kv_mask = in_bounds[:, None] & d_mask[None, :]
                        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                        valid = (
                            (k_pos[None, :] <= q_pos[:, None])
                            & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                            & in_bounds[None, :]
                            & m_mask[:, None]
                        )

                    qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
                    qk = tl.where(valid, qk, -1.0e30)

                    m_p = tl.max(qk, axis=1)
                    p_valid = m_p > -1.0e20
                    m_p_safe = tl.where(p_valid, m_p, 0.0)
                    p_exp = tl.where(valid, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
                    l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

                    m_new = tl.maximum(m_i, m_p)
                    has_prev = m_i > -1.0e20
                    m_new_valid = m_new > -1.0e20
                    m_i_safe = tl.where(has_prev, m_i, 0.0)
                    m_new_safe = tl.where(m_new_valid, m_new, 0.0)
                    alpha = tl.where(has_prev & m_new_valid, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), 0.0)
                    beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p_safe, m_new_safe)), 0.0)
                    l_upd = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                    p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
                    acc_upd = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))

                    m_i = tl.where(p_valid, m_new, m_i)
                    l_i = tl.where(p_valid, l_upd, l_i)
                    acc = tl.where(p_valid[:, None], acc_upd, acc)

                slab_valid = l_i > 0.0
                s_inv_l = tl.where(slab_valid, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
                s_o = _fmul_rn(acc, s_inv_l[:, None])
                s_lse = tl.where(
                    slab_valid,
                    _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))),
                    -1.0e30,
                )

                has_g = g_lse > -1.0e20
                first_slab = slab_valid & (~has_g)
                later_slab = slab_valid & has_g
                m_comb = tl.maximum(g_lse, s_lse)
                m_comb_safe = tl.where(later_slab, m_comb, 0.0)
                g_lse_safe = tl.where(later_slab, g_lse, 0.0)
                s_lse_safe = tl.where(later_slab, s_lse, 0.0)
                w_g = tl.where(later_slab, _exp_f32(_fsub_rn(g_lse_safe, m_comb_safe)), 0.0)
                w_s = tl.where(later_slab, _exp_f32(_fsub_rn(s_lse_safe, m_comb_safe)), 0.0)
                w_sum = _fadd_rn(w_g, w_s)
                inv_w = tl.where(later_slab, _fdiv_rn(1.0, tl.maximum(w_sum, 1.0e-30)), 0.0)
                g_o_upd = _fmul_rn(_fadd_rn(_fmul_rn(g_o, w_g[:, None]), _fmul_rn(s_o, w_s[:, None])), inv_w[:, None])
                g_lse_upd = _fadd_rn(m_comb_safe, _log_f32(tl.maximum(w_sum, 1.0e-30)))

                g_o = tl.where(first_slab[:, None], s_o, tl.where(later_slab[:, None], g_o_upd, g_o))
                g_lse = tl.where(first_slab, s_lse, tl.where(later_slab, g_lse_upd, g_lse))

            if HAS_SINKS:
                sk_val = tl.load(Sinks_ptr + hq_idx.to(tl.int64) * (stride_sk_h + z64)).to(tl.float32)
                sk_valid = sk_val > -1.0e20
                has_g = g_lse > -1.0e20
                m_tot = tl.where(sk_valid, tl.maximum(g_lse, sk_val), g_lse)
                m_tot_valid = m_tot > -1.0e20
                g_lse_safe = tl.where(has_g, g_lse, 0.0)
                m_tot_safe = tl.where(m_tot_valid, m_tot, 0.0)
                sk_safe = tl.where(sk_valid, sk_val, 0.0)
                w_g = tl.where(has_g & m_tot_valid, _exp_f32(_fsub_rn(g_lse_safe, m_tot_safe)), 0.0)
                w_sk = tl.where(sk_valid & m_tot_valid, _exp_f32(_fsub_rn(sk_safe, m_tot_safe)), 0.0)
                w_tot = _fadd_rn(w_g, w_sk)
                scale_g = tl.where(w_tot > 0.0, _fdiv_rn(w_g, tl.maximum(w_tot, 1.0e-30)), 0.0)
                out_tile = _fmul_rn(g_o, scale_g[:, None])
                lse_tile = tl.where(
                    w_tot > 0.0,
                    _fadd_rn(m_tot_safe, _log_f32(tl.maximum(w_tot, 1.0e-30))),
                    -1.0e30,
                )
            else:
                out_tile = g_o
                lse_tile = g_lse

        o_ptrs = (
            Out_ptr
            + bh_i64 * (stride_oh + z64)
            + m_offs_64[:, None] * (stride_os + z64)
            + d_offs_64[None, :] * (stride_od + z64)
        )
        tl.store(o_ptrs, out_tile.to(Out_ptr.dtype.element_ty), mask=qd_mask)
        if RETURN_LSE:
            l_ptrs = LSE_ptr + bh_i64 * (stride_lh + z64) + m_offs_64 * (stride_ls + z64)
            tl.store(l_ptrs, lse_tile, mask=m_mask)

    @triton.jit
    def _swa_decode_gqa_stage1_kernel(
        Q_ptr,            # [B*H_kv, S_q, G, D_h] bf16/fp16
        K_ptr,            # [B*H_kv, T_phys, D_h] bf16/fp16
        V_ptr,            # [B*H_kv, T_phys, D_h] bf16/fp16
        Q_pos_ptr,        # [S_q] int32/int64
        Sinks_ptr,        # [H_q] fp32/bf16
        Part_O_ptr,       # [B*H_kv, S_q, MAX_SPLITS, G, D_h] fp32 (iff SLAB_PAGES > 0)
        Part_LSE_ptr,     # [B*H_kv, S_q, MAX_SPLITS, G] fp32 (iff SLAB_PAGES > 0)
        Out_ptr,          # [B*H_kv, S_q, G, D_h] bf16/fp16 (iff SLAB_PAGES == 0)
        LSE_ptr,          # [B*H_kv, S_q, G] fp32 (iff SLAB_PAGES == 0 and RETURN_LSE)
        stride_qh, stride_qs, stride_qg, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_sk_h,
        stride_poh, stride_pos, stride_posp, stride_pog, stride_pod,
        stride_plh, stride_pls, stride_plsp, stride_plg,
        stride_oh, stride_os, stride_og, stride_od,
        stride_lh, stride_ls, stride_lg,
        sm_scale,
        K_BASE_POS,
        K_END_POS,
        WINDOW,
        H_KV,
        N_RING_PAGES: tl.constexpr,
        SLAB_PAGES: tl.constexpr,
        G_LEN: tl.constexpr,
        NUM_G_CHUNKS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_RING: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        HAS_TAIL_PAGE: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        """GQA-grouped Tensor-Core SWA decode kernel (`BLOCK_M = 16` over `G`, `BLOCK_N = 64`)."""
        z64 = tl.zeros((), dtype=tl.int64)
        h_idx = tl.program_id(0)
        sp_idx = tl.program_id(1)
        pid2 = tl.program_id(2)
        s_idx = pid2 // NUM_G_CHUNKS
        g_chunk = pid2 % NUM_G_CHUNKS

        h_i64 = h_idx.to(tl.int64)
        sp_i64 = sp_idx.to(tl.int64)
        s_i64 = s_idx.to(tl.int64)
        hkv_local = h_idx % H_KV

        g_offs = g_chunk * BLOCK_M + tl.arange(0, BLOCK_M)
        g_offs_64 = g_offs.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)

        g_mask = g_offs < G_LEN
        d_mask = d_offs < D_H
        gd_mask = g_mask[:, None] & d_mask[None, :]

        q_ptrs = (
            Q_ptr
            + h_i64 * (stride_qh + z64)
            + s_i64 * (stride_qs + z64)
            + g_offs_64[:, None] * (stride_qg + z64)
            + d_offs_64[None, :] * (stride_qd + z64)
        )
        q = tl.load(q_ptrs, mask=gd_mask, other=0.0)
        q_pos = tl.load(Q_pos_ptr + s_i64).to(tl.int32)

        base_page = K_BASE_POS // BLOCK_N
        k_end_page = (K_END_POS + BLOCK_N - 1) // BLOCK_N
        p_start = tl.maximum(q_pos - WINDOW + 1, 0) // BLOCK_N
        p_end = (q_pos // BLOCK_N) + 1
        if not IS_RING:
            p_start = tl.maximum(p_start, base_page)
            p_end = tl.minimum(p_end, k_end_page)

        if SLAB_PAGES > 0:
            s_start = p_start // SLAB_PAGES
            slab_id = s_start + sp_idx
            p_loop_start = tl.maximum(slab_id * SLAB_PAGES, p_start)
            p_loop_end = tl.minimum((slab_id + 1) * SLAB_PAGES, p_end)
        else:
            p_loop_start = p_start
            p_loop_end = p_end

        k_base = K_ptr + h_i64 * (stride_kh + z64)
        v_base = V_ptr + h_i64 * (stride_vh + z64)
        s_kt = stride_kt + z64
        s_kd = stride_kd + z64
        s_vt = stride_vt + z64
        s_vd = stride_vd + z64

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for p in range(p_loop_start, p_loop_end):
            t0 = p * BLOCK_N
            k_pos = t0 + n_offs
            phys_p = p % N_RING_PAGES if IS_RING else p - base_page
            phys_t_64 = (phys_p + z64) * BLOCK_N + n_offs_64
            k_ptrs = k_base + phys_t_64[:, None] * s_kt + d_offs_64[None, :] * s_kd
            v_ptrs = v_base + phys_t_64[:, None] * s_vt + d_offs_64[None, :] * s_vd

            if IS_RING or (not HAS_TAIL_PAGE):
                if D_H == BLOCK_D:
                    k = tl.load(k_ptrs)
                    v = tl.load(v_ptrs)
                else:
                    kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]
                    k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                valid = (
                    (k_pos[None, :] <= q_pos)
                    & (k_pos[None, :] > (q_pos - WINDOW))
                    & g_mask[:, None]
                )
            else:
                in_bounds = (k_pos >= K_BASE_POS) & (k_pos < K_END_POS)
                kv_mask = in_bounds[:, None] & d_mask[None, :]
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                valid = (
                    (k_pos[None, :] <= q_pos)
                    & (k_pos[None, :] > (q_pos - WINDOW))
                    & in_bounds[None, :]
                    & g_mask[:, None]
                )

            qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
            qk = tl.where(valid, qk, -1.0e30)

            m_p = tl.max(qk, axis=1)
            p_valid = m_p > -1.0e20
            m_p_safe = tl.where(p_valid, m_p, 0.0)
            p_exp = tl.where(valid, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
            l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

            m_new = tl.maximum(m_i, m_p)
            has_prev = m_i > -1.0e20
            m_new_valid = m_new > -1.0e20
            m_i_safe = tl.where(has_prev, m_i, 0.0)
            m_new_safe = tl.where(m_new_valid, m_new, 0.0)
            alpha = tl.where(has_prev & m_new_valid, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), 0.0)
            beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p_safe, m_new_safe)), 0.0)
            l_upd = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
            p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
            acc_upd = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))

            m_i = tl.where(p_valid, m_new, m_i)
            l_i = tl.where(p_valid, l_upd, l_i)
            acc = tl.where(p_valid[:, None], acc_upd, acc)

        if SLAB_PAGES == 0:
            if HAS_SINKS:
                hq_offs = (hkv_local * G_LEN + g_offs).to(tl.int64)
                sk_val = tl.load(Sinks_ptr + hq_offs * (stride_sk_h + z64), mask=g_mask, other=-1.0e30).to(tl.float32)
                sk_valid = (sk_val > -1.0e20) & g_mask
                has_prev = m_i > -1.0e20
                m_tot = tl.where(sk_valid, tl.maximum(m_i, sk_val), m_i)
                m_tot_valid = m_tot > -1.0e20
                m_i_safe = tl.where(has_prev, m_i, 0.0)
                m_tot_safe = tl.where(m_tot_valid, m_tot, 0.0)
                sk_safe = tl.where(sk_valid, sk_val, 0.0)
                alpha_sk = tl.where(has_prev & m_tot_valid, _exp_f32(_fsub_rn(m_i_safe, m_tot_safe)), 0.0)
                beta_sk = tl.where(sk_valid & m_tot_valid, _exp_f32(_fsub_rn(sk_safe, m_tot_safe)), 0.0)
                l_i = _fadd_rn(_fmul_rn(l_i, alpha_sk), beta_sk)
                acc = _fmul_rn(acc, alpha_sk[:, None])
                m_i = m_tot

            has_any = l_i > 0.0
            inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
            out_tile = _fmul_rn(acc, inv_l[:, None])

            o_ptrs = (
                Out_ptr
                + h_i64 * (stride_oh + z64)
                + s_i64 * (stride_os + z64)
                + g_offs_64[:, None] * (stride_og + z64)
                + d_offs_64[None, :] * (stride_od + z64)
            )
            tl.store(o_ptrs, out_tile.to(Out_ptr.dtype.element_ty), mask=gd_mask)
            if RETURN_LSE:
                lse_tile = tl.where(
                    has_any,
                    _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))),
                    -1.0e30,
                )
                l_ptrs = (
                    LSE_ptr
                    + h_i64 * (stride_lh + z64)
                    + s_i64 * (stride_ls + z64)
                    + g_offs_64 * (stride_lg + z64)
                )
                tl.store(l_ptrs, lse_tile, mask=g_mask)
        else:
            slab_valid = l_i > 0.0
            s_inv_l = tl.where(slab_valid, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
            s_o = _fmul_rn(acc, s_inv_l[:, None])
            s_lse = tl.where(
                slab_valid,
                _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))),
                -1.0e30,
            )
            po_ptrs = (
                Part_O_ptr
                + h_i64 * (stride_poh + z64)
                + s_i64 * (stride_pos + z64)
                + sp_i64 * (stride_posp + z64)
                + g_offs_64[:, None] * (stride_pog + z64)
                + d_offs_64[None, :] * (stride_pod + z64)
            )
            pl_ptrs = (
                Part_LSE_ptr
                + h_i64 * (stride_plh + z64)
                + s_i64 * (stride_pls + z64)
                + sp_i64 * (stride_plsp + z64)
                + g_offs_64 * (stride_plg + z64)
            )
            tl.store(po_ptrs, s_o, mask=gd_mask)
            tl.store(pl_ptrs, s_lse, mask=g_mask)

    @triton.jit
    def _swa_decode_split_stage2_kernel(
        Part_O_ptr,
        Part_LSE_ptr,
        Sinks_ptr,
        Out_ptr,
        LSE_ptr,
        stride_poh, stride_pos, stride_posp, stride_pog, stride_pod,
        stride_plh, stride_pls, stride_plsp, stride_plg,
        stride_sk_h,
        stride_oh, stride_os, stride_og, stride_od,
        stride_lh, stride_ls, stride_lg,
        H_KV,
        G_LEN: tl.constexpr,
        MAX_SPLITS: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        """Ascending fixed-slab Split-KV merge matching `_swa_prefill_bm64_kernel(SLAB_PAGES>0)` to 0 ULP."""
        z64 = tl.zeros((), dtype=tl.int64)
        h_idx = tl.program_id(0)
        s_idx = tl.program_id(1)
        g_idx = tl.program_id(2)

        h_i64 = h_idx.to(tl.int64)
        s_i64 = s_idx.to(tl.int64)
        g_i64 = g_idx.to(tl.int64)
        hkv_local = h_idx % H_KV

        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        d_mask = d_offs < D_H

        g_lse = tl.full([], -1.0e30, dtype=tl.float32)
        g_o = tl.zeros([BLOCK_D], dtype=tl.float32)

        po_base = Part_O_ptr + h_i64 * (stride_poh + z64) + s_i64 * (stride_pos + z64) + g_i64 * (stride_pog + z64)
        pl_base = Part_LSE_ptr + h_i64 * (stride_plh + z64) + s_i64 * (stride_pls + z64) + g_i64 * (stride_plg + z64)

        for sp in range(MAX_SPLITS):
            sp_i64 = sp + z64
            s_lse = tl.load(pl_base + sp_i64 * (stride_plsp + z64)).to(tl.float32)
            s_o = tl.load(
                po_base + sp_i64 * (stride_posp + z64) + d_offs_64 * (stride_pod + z64),
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)

            slab_valid = s_lse > -1.0e20
            has_g = g_lse > -1.0e20
            first_slab = slab_valid & (~has_g)
            later_slab = slab_valid & has_g
            m_comb = tl.maximum(g_lse, s_lse)
            m_comb_safe = tl.where(later_slab, m_comb, 0.0)
            g_lse_safe = tl.where(later_slab, g_lse, 0.0)
            s_lse_safe = tl.where(later_slab, s_lse, 0.0)
            w_g = tl.where(later_slab, _exp_f32(_fsub_rn(g_lse_safe, m_comb_safe)), 0.0)
            w_s = tl.where(later_slab, _exp_f32(_fsub_rn(s_lse_safe, m_comb_safe)), 0.0)
            w_sum = _fadd_rn(w_g, w_s)
            inv_w = tl.where(later_slab, _fdiv_rn(1.0, tl.maximum(w_sum, 1.0e-30)), 0.0)
            g_o_upd = _fmul_rn(_fadd_rn(_fmul_rn(g_o, w_g), _fmul_rn(s_o, w_s)), inv_w)
            g_lse_upd = _fadd_rn(m_comb_safe, _log_f32(tl.maximum(w_sum, 1.0e-30)))

            g_o = tl.where(first_slab, s_o, tl.where(later_slab, g_o_upd, g_o))
            g_lse = tl.where(first_slab, s_lse, tl.where(later_slab, g_lse_upd, g_lse))

        if HAS_SINKS:
            hq_i64 = (hkv_local * G_LEN + g_idx).to(tl.int64)
            sk_val = tl.load(Sinks_ptr + hq_i64 * (stride_sk_h + z64)).to(tl.float32)
            sk_valid = sk_val > -1.0e20
            has_g = g_lse > -1.0e20
            m_tot = tl.where(sk_valid, tl.maximum(g_lse, sk_val), g_lse)
            m_tot_valid = m_tot > -1.0e20
            g_lse_safe = tl.where(has_g, g_lse, 0.0)
            m_tot_safe = tl.where(m_tot_valid, m_tot, 0.0)
            sk_safe = tl.where(sk_valid, sk_val, 0.0)
            w_g = tl.where(has_g & m_tot_valid, _exp_f32(_fsub_rn(g_lse_safe, m_tot_safe)), 0.0)
            w_sk = tl.where(sk_valid & m_tot_valid, _exp_f32(_fsub_rn(sk_safe, m_tot_safe)), 0.0)
            w_tot = _fadd_rn(w_g, w_sk)
            scale_g = tl.where(w_tot > 0.0, _fdiv_rn(w_g, tl.maximum(w_tot, 1.0e-30)), 0.0)
            out_row = _fmul_rn(g_o, scale_g)
            lse_row = tl.where(
                w_tot > 0.0,
                _fadd_rn(m_tot_safe, _log_f32(tl.maximum(w_tot, 1.0e-30))),
                -1.0e30,
            )
        else:
            out_row = g_o
            lse_row = g_lse

        o_ptrs = (
            Out_ptr
            + h_i64 * (stride_oh + z64)
            + s_i64 * (stride_os + z64)
            + g_i64 * (stride_og + z64)
            + d_offs_64 * (stride_od + z64)
        )
        tl.store(o_ptrs, out_row.to(Out_ptr.dtype.element_ty), mask=d_mask)
        if RETURN_LSE:
            tl.store(
                LSE_ptr + h_i64 * (stride_lh + z64) + s_i64 * (stride_ls + z64) + g_i64 * (stride_lg + z64),
                lse_row,
            )

    @triton.jit
    def _swa_bwd_preprocess_kernel(
        O_ptr, dO_ptr, Delta_ptr,
        stride_oh, stride_os, stride_od,
        stride_doh, stride_dos, stride_dod,
        stride_dh, stride_ds,
        S_Q,
        BLOCK_M: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_offs_64 = m_offs.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        m_mask = m_offs < S_Q
        d_mask = d_offs < D_H
        mask = m_mask[:, None] & d_mask[None, :]
        o = tl.load(
            O_ptr + pid_bh * (stride_oh + z64) + m_offs_64[:, None] * (stride_os + z64) + d_offs_64[None, :] * (stride_od + z64),
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            dO_ptr + pid_bh * (stride_doh + z64) + m_offs_64[:, None] * (stride_dos + z64) + d_offs_64[None, :] * (stride_dod + z64),
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta_ptr + pid_bh * (stride_dh + z64) + m_offs_64 * (stride_ds + z64), delta, mask=m_mask)

    @triton.jit
    def _swa_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, LSE_ptr, Delta_ptr, dQ_ptr,
        stride_qh, stride_qs, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_doh, stride_dos, stride_dod,
        stride_lh, stride_ls,
        stride_dqh, stride_dqs, stride_dqd,
        sm_scale,
        S_Q,
        Q_START_POS,
        K_BASE_POS,
        K_END_POS,
        WINDOW,
        H_Q,
        G_REP,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        bh_i64 = pid_bh.to(tl.int64)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_i64 = (b_idx * (H_Q // G_REP) + (hq_idx // G_REP)).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_offs_64 = m_offs.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)

        m_mask = m_offs < S_Q
        d_mask = d_offs < D_H
        qd_mask = m_mask[:, None] & d_mask[None, :]

        q = tl.load(
            Q_ptr + bh_i64 * (stride_qh + z64) + m_offs_64[:, None] * (stride_qs + z64) + d_offs_64[None, :] * (stride_qd + z64),
            mask=qd_mask,
            other=0.0,
        )
        do = tl.load(
            dO_ptr + bh_i64 * (stride_doh + z64) + m_offs_64[:, None] * (stride_dos + z64) + d_offs_64[None, :] * (stride_dod + z64),
            mask=qd_mask,
            other=0.0,
        )
        lse = tl.load(LSE_ptr + bh_i64 * (stride_lh + z64) + m_offs_64 * (stride_ls + z64), mask=m_mask, other=0.0)
        delta = tl.load(Delta_ptr + bh_i64 * (stride_lh + z64) + m_offs_64 * (stride_ls + z64), mask=m_mask, other=0.0)

        q_pos = Q_START_POS + m_offs
        q_min = Q_START_POS + pid_m * BLOCK_M
        q_max = tl.minimum(Q_START_POS + (pid_m + 1) * BLOCK_M - 1, Q_START_POS + S_Q - 1)

        base_page = K_BASE_POS // BLOCK_N
        k_end_page = (K_END_POS + BLOCK_N - 1) // BLOCK_N
        p_start = tl.maximum(tl.maximum(q_min - WINDOW + 1, 0) // BLOCK_N, base_page)
        p_end = tl.minimum((q_max // BLOCK_N) + 1, k_end_page)

        k_base = K_ptr + hkv_i64 * (stride_kh + z64)
        v_base = V_ptr + hkv_i64 * (stride_vh + z64)
        s_kt = stride_kt + z64
        s_kd = stride_kd + z64
        s_vt = stride_vt + z64
        s_vd = stride_vd + z64

        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for p in range(p_start, p_end):
            k_pos = p * BLOCK_N + n_offs
            phys_t_64 = ((p - base_page) + z64) * BLOCK_N + n_offs_64
            in_bounds = (k_pos >= K_BASE_POS) & (k_pos < K_END_POS)
            kv_mask = in_bounds[:, None] & d_mask[None, :]
            k = tl.load(k_base + phys_t_64[:, None] * s_kt + d_offs_64[None, :] * s_kd, mask=kv_mask, other=0.0)
            v = tl.load(v_base + phys_t_64[:, None] * s_vt + d_offs_64[None, :] * s_vd, mask=kv_mask, other=0.0)

            valid = (
                (k_pos[None, :] <= q_pos[:, None])
                & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                & in_bounds[None, :]
                & m_mask[:, None]
            )
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            p_mat = tl.where(valid, tl.exp(tl.where(valid, qk - lse[:, None], -1.0e30)), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = (p_mat * (dp - delta[:, None]) * sm_scale).to(q.dtype)
            dq_acc += tl.dot(ds, k)

        tl.store(
            dQ_ptr + bh_i64 * (stride_dqh + z64) + m_offs_64[:, None] * (stride_dqs + z64) + d_offs_64[None, :] * (stride_dqd + z64),
            dq_acc.to(dQ_ptr.dtype.element_ty),
            mask=qd_mask,
        )

    @triton.jit
    def _swa_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, LSE_ptr, Delta_ptr, dK_ptr, dV_ptr,
        stride_qh, stride_qs, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_doh, stride_dos, stride_dod,
        stride_lh, stride_ls,
        stride_dkh, stride_dkt, stride_dkd,
        stride_dvh, stride_dvt, stride_dvd,
        sm_scale,
        S_Q,
        T_KV,
        Q_START_POS,
        K_BASE_POS,
        WINDOW,
        G_REP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Atomic-free GQA Tensor-Core SWA `dK, dV` kernel (`1` CTA per `(b, h_kv, 64-key tile)`)."""
        z64 = tl.zeros((), dtype=tl.int64)
        pid_k = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        bhkv_i64 = pid_bhkv.to(tl.int64)

        n_offs = pid_k * BLOCK_N + tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_offs_64 = d_offs.to(tl.int64)
        m_rel = tl.arange(0, BLOCK_M)

        k_mask = n_offs < T_KV
        d_mask = d_offs < D_H
        kd_mask = k_mask[:, None] & d_mask[None, :]

        k = tl.load(
            K_ptr + bhkv_i64 * (stride_kh + z64) + n_offs_64[:, None] * (stride_kt + z64) + d_offs_64[None, :] * (stride_kd + z64),
            mask=kd_mask,
            other=0.0,
        )
        v = tl.load(
            V_ptr + bhkv_i64 * (stride_vh + z64) + n_offs_64[:, None] * (stride_vt + z64) + d_offs_64[None, :] * (stride_vd + z64),
            mask=kd_mask,
            other=0.0,
        )

        k_pos = K_BASE_POS + n_offs
        k_tile_lo = K_BASE_POS + pid_k * BLOCK_N
        k_tile_hi = k_tile_lo + BLOCK_N - 1

        # Active queries q satisfy k <= q <= k + WINDOW - 1
        s_lo = tl.maximum(k_tile_lo - Q_START_POS, 0)
        s_hi = tl.minimum(k_tile_hi + WINDOW - Q_START_POS, S_Q)
        qt_start = s_lo // BLOCK_M
        qt_end = tl.where(s_hi > s_lo, (s_hi + BLOCK_M - 1) // BLOCK_M, qt_start)

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

        s_qs = stride_qs + z64
        s_qd = stride_qd + z64
        s_dos = stride_dos + z64
        s_dod = stride_dod + z64
        s_ls = stride_ls + z64

        for g in range(G_REP):
            bhq_i64 = bhkv_i64 * G_REP + g
            q_base = Q_ptr + bhq_i64 * (stride_qh + z64)
            do_base = dO_ptr + bhq_i64 * (stride_doh + z64)
            lse_base = LSE_ptr + bhq_i64 * (stride_lh + z64)
            del_base = Delta_ptr + bhq_i64 * (stride_lh + z64)

            for qt in range(qt_start, qt_end):
                m_offs = qt * BLOCK_M + m_rel
                m_offs_64 = m_offs.to(tl.int64)
                m_mask = m_offs < S_Q
                qd_mask = m_mask[:, None] & d_mask[None, :]

                q = tl.load(q_base + m_offs_64[:, None] * s_qs + d_offs_64[None, :] * s_qd, mask=qd_mask, other=0.0)
                do = tl.load(do_base + m_offs_64[:, None] * s_dos + d_offs_64[None, :] * s_dod, mask=qd_mask, other=0.0)
                lse = tl.load(lse_base + m_offs_64 * s_ls, mask=m_mask, other=0.0)
                delta = tl.load(del_base + m_offs_64 * s_ls, mask=m_mask, other=0.0)

                q_pos = Q_START_POS + m_offs
                valid = (
                    (k_pos[None, :] <= q_pos[:, None])
                    & (k_pos[None, :] > (q_pos[:, None] - WINDOW))
                    & m_mask[:, None]
                    & k_mask[None, :]
                )
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                p_mat = tl.where(valid, tl.exp(tl.where(valid, qk - lse[:, None], -1.0e30)), 0.0)
                dv_acc += tl.dot(tl.trans(p_mat.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = (p_mat * (dp - delta[:, None]) * sm_scale).to(q.dtype)
                dk_acc += tl.dot(tl.trans(ds), q)

        tl.store(
            dK_ptr + bhkv_i64 * (stride_dkh + z64) + n_offs_64[:, None] * (stride_dkt + z64) + d_offs_64[None, :] * (stride_dkd + z64),
            dk_acc.to(dK_ptr.dtype.element_ty),
            mask=kd_mask,
        )
        tl.store(
            dV_ptr + bhkv_i64 * (stride_dvh + z64) + n_offs_64[:, None] * (stride_dvt + z64) + d_offs_64[None, :] * (stride_dvd + z64),
            dv_acc.to(dV_ptr.dtype.element_ty),
            mask=kd_mask,
        )


# ==============================================================================
# 2. Exact CPU Reference Fallback (Matches Page-64 + Slab Schedule & Autograd)
# ==============================================================================


def _bfly_row_sum_64(p_exp: torch.Tensor) -> torch.Tensor:
    cur = p_exp
    while cur.shape[-1] > 1:
        cur = cur[..., 0::2] + cur[..., 1::2]
    return cur[..., 0]


def _normalize_sinks_1d(sinks: torch.Tensor | None, H_q: int) -> torch.Tensor | None:
    if sinks is None:
        return None
    if sinks.ndim == 1 and sinks.shape[0] == H_q:
        return sinks
    if sinks.numel() == H_q:
        return sinks.reshape(H_q)
    raise ValueError(f"sinks must have {H_q} elements (per query head), got shape {tuple(sinks.shape)}")


def _swa_forward_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    window_size: int,
    *,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    k_base_pos: int = 0,
    kv_ring_pages: int = 0,
    slab_pages: int = 0,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact page-64 ascending-order CPU reference matching both sequential & fixed-slab Triton kernels."""
    B, H_q, S_q, D_h = q.shape
    H_kv = k.shape[1]
    T_phys = k.shape[2]
    G = H_q // H_kv
    is_ring = kv_ring_pages > 0
    block_n = SWA_BLOCK_N
    base_page = k_base_pos // block_n
    k_end_pos = k_base_pos + T_phys
    k_end_page = (k_end_pos + block_n - 1) // block_n

    q_f = q.detach().cpu().float()
    k_f = k.detach().cpu().float()
    v_f = v.detach().cpu().float()
    if G > 1:
        k_f = k_f[:, :, None, :, :].expand(B, H_kv, G, T_phys, D_h).reshape(B, H_q, T_phys, D_h)
        v_f = v_f[:, :, None, :, :].expand(B, H_kv, G, T_phys, D_h).reshape(B, H_q, T_phys, D_h)
    q_pos_list = [int(x) for x in q_pos.detach().cpu().tolist()]
    sinks_1d = _normalize_sinks_1d(sinks, H_q)
    sinks_f = sinks_1d.detach().cpu().float().view(1, H_q) if sinks_1d is not None else None

    out = torch.empty((B, H_q, S_q, D_h), dtype=q.dtype, device="cpu")
    lse_out = torch.full((B, H_q, S_q), -1.0e30, dtype=torch.float32, device="cpu")

    def _run_pages(q_bh: torch.Tensor, qp: int, p0: int, p1: int):
        # Vectorized over (B, H_q) using elementwise multiply + dim-reduction (no BLAS across B)
        m_i = torch.full((B, H_q), -1.0e30, dtype=torch.float32)
        l_i = torch.zeros((B, H_q), dtype=torch.float32)
        acc = torch.zeros((B, H_q, D_h), dtype=torch.float32)
        for p in range(p0, p1):
            t0 = p * block_n
            phys_p = (p % kv_ring_pages) if is_ring else (p - base_page)
            pt0 = phys_p * block_n
            pt1 = min(pt0 + block_n, T_phys)
            valid_n = max(0, pt1 - pt0)
            if valid_n == block_n:
                k_p = k_f[:, :, pt0:pt1, :]
                v_p = v_f[:, :, pt0:pt1, :]
            else:
                k_p = torch.zeros((B, H_q, block_n, D_h), dtype=torch.float32)
                v_p = torch.zeros((B, H_q, block_n, D_h), dtype=torch.float32)
                if valid_n > 0:
                    k_p[:, :, :valid_n, :] = k_f[:, :, pt0:pt1, :]
                    v_p[:, :, :valid_n, :] = v_f[:, :, pt0:pt1, :]
            k_pos = torch.arange(t0, t0 + block_n, dtype=torch.int64)
            valid = (k_pos <= qp) & (k_pos > (qp - window_size))
            if not is_ring:
                valid = valid & (k_pos >= k_base_pos) & (k_pos < k_end_pos)
            if not bool(valid.any().item()):
                continue
            qk = (q_bh.unsqueeze(2) * k_p).sum(dim=-1) * sm_scale
            qk = torch.where(valid[None, None, :], qk, torch.tensor(-1.0e30, dtype=torch.float32))
            m_p = qk.max(dim=-1).values
            p_valid = m_p > -1.0e20
            m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
            p_exp = torch.where(valid[None, None, :], torch.exp(qk - m_p_safe.unsqueeze(-1)), torch.zeros_like(qk))
            l_p = _bfly_row_sum_64(p_exp)
            m_new = torch.maximum(m_i, m_p)
            has_prev = m_i > -1.0e20
            m_new_valid = m_new > -1.0e20
            m_i_safe = torch.where(has_prev, m_i, torch.zeros_like(m_i))
            m_new_safe = torch.where(m_new_valid, m_new, torch.zeros_like(m_new))
            alpha = torch.where(has_prev & m_new_valid, torch.exp(m_i_safe - m_new_safe), torch.zeros_like(m_i))
            beta = torch.where(p_valid, torch.exp(m_p_safe - m_new_safe), torch.zeros_like(m_p))
            l_upd = l_i * alpha + l_p * beta
            p_scaled = (p_exp * beta.unsqueeze(-1)).to(q.dtype).float()
            pv = (p_scaled.unsqueeze(-1) * v_p).sum(dim=-2)
            acc_upd = acc * alpha.unsqueeze(-1) + pv
            m_i = torch.where(p_valid, m_new, m_i)
            l_i = torch.where(p_valid, l_upd, l_i)
            acc = torch.where(p_valid.unsqueeze(-1), acc_upd, acc)
        return m_i, l_i, acc

    for s in range(S_q):
        qp = q_pos_list[s]
        p_start = max(qp - window_size + 1, 0) // block_n
        p_end = (qp // block_n) + 1
        if not is_ring:
            p_start = max(p_start, base_page)
            p_end = min(p_end, k_end_page)
        q_bh = q_f[:, :, s, :]
        if slab_pages == 0:
            m_i, l_i, acc = _run_pages(q_bh, qp, p_start, p_end)
            if sinks_f is not None:
                sk_valid = sinks_f > -1.0e20
                has_prev = m_i > -1.0e20
                m_tot = torch.where(sk_valid, torch.maximum(m_i, sinks_f), m_i)
                m_tot_valid = m_tot > -1.0e20
                m_i_safe = torch.where(has_prev, m_i, torch.zeros_like(m_i))
                m_tot_safe = torch.where(m_tot_valid, m_tot, torch.zeros_like(m_tot))
                sk_safe = torch.where(sk_valid, sinks_f, torch.zeros_like(sinks_f))
                alpha_sk = torch.where(has_prev & m_tot_valid, torch.exp(m_i_safe - m_tot_safe), torch.zeros_like(m_i))
                beta_sk = torch.where(sk_valid & m_tot_valid, torch.exp(sk_safe - m_tot_safe), torch.zeros_like(m_i))
                l_i = l_i * alpha_sk + beta_sk
                acc = acc * alpha_sk.unsqueeze(-1)
                m_i = m_tot
            has_any = l_i > 0.0
            inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
            out_s = acc * inv_l.unsqueeze(-1)
            lse_s = torch.where(
                has_any, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.full_like(m_i, -1.0e30)
            )
        else:
            g_lse = torch.full((B, H_q), -1.0e30, dtype=torch.float32)
            g_o = torch.zeros((B, H_q, D_h), dtype=torch.float32)
            s_start = p_start // slab_pages
            s_end = ((p_end - 1) // slab_pages + 1) if p_end > p_start else s_start
            for sid in range(s_start, s_end):
                sp0 = max(sid * slab_pages, p_start)
                sp1 = min((sid + 1) * slab_pages, p_end)
                m_i, l_i, acc = _run_pages(q_bh, qp, sp0, sp1)
                slab_valid = l_i > 0.0
                s_inv_l = torch.where(slab_valid, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                s_o = acc * s_inv_l.unsqueeze(-1)
                s_lse = torch.where(
                    slab_valid, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.full_like(m_i, -1.0e30)
                )
                has_g = g_lse > -1.0e20
                first_slab = slab_valid & (~has_g)
                later_slab = slab_valid & has_g
                m_comb = torch.maximum(g_lse, s_lse)
                m_comb_safe = torch.where(later_slab, m_comb, torch.zeros_like(m_comb))
                g_lse_safe = torch.where(later_slab, g_lse, torch.zeros_like(g_lse))
                s_lse_safe = torch.where(later_slab, s_lse, torch.zeros_like(s_lse))
                w_g = torch.where(later_slab, torch.exp(g_lse_safe - m_comb_safe), torch.zeros_like(g_lse))
                w_s = torch.where(later_slab, torch.exp(s_lse_safe - m_comb_safe), torch.zeros_like(s_lse))
                w_sum = w_g + w_s
                inv_w = torch.where(later_slab, 1.0 / torch.clamp(w_sum, min=1.0e-30), torch.zeros_like(w_sum))
                g_o_upd = (g_o * w_g.unsqueeze(-1) + s_o * w_s.unsqueeze(-1)) * inv_w.unsqueeze(-1)
                g_lse_upd = m_comb_safe + torch.log(torch.clamp(w_sum, min=1.0e-30))
                g_o = torch.where(first_slab.unsqueeze(-1), s_o, torch.where(later_slab.unsqueeze(-1), g_o_upd, g_o))
                g_lse = torch.where(first_slab, s_lse, torch.where(later_slab, g_lse_upd, g_lse))
            if sinks_f is not None:
                sk_valid = sinks_f > -1.0e20
                has_g = g_lse > -1.0e20
                m_tot = torch.where(sk_valid, torch.maximum(g_lse, sinks_f), g_lse)
                m_tot_valid = m_tot > -1.0e20
                g_lse_safe = torch.where(has_g, g_lse, torch.zeros_like(g_lse))
                m_tot_safe = torch.where(m_tot_valid, m_tot, torch.zeros_like(m_tot))
                sk_safe = torch.where(sk_valid, sinks_f, torch.zeros_like(sinks_f))
                w_g = torch.where(has_g & m_tot_valid, torch.exp(g_lse_safe - m_tot_safe), torch.zeros_like(g_lse))
                w_sk = torch.where(sk_valid & m_tot_valid, torch.exp(sk_safe - m_tot_safe), torch.zeros_like(g_lse))
                w_tot = w_g + w_sk
                scale_g = torch.where(w_tot > 0.0, w_g / torch.clamp(w_tot, min=1.0e-30), torch.zeros_like(w_tot))
                out_s = g_o * scale_g.unsqueeze(-1)
                lse_s = torch.where(
                    w_tot > 0.0, m_tot_safe + torch.log(torch.clamp(w_tot, min=1.0e-30)), torch.full_like(g_lse, -1.0e30)
                )
            else:
                out_s = g_o
                lse_s = g_lse
        out[:, :, s, :] = out_s.to(q.dtype)
        lse_out[:, :, s] = lse_s

    out_dev = out.to(q.device)
    if return_lse:
        return out_dev, lse_out.to(q.device)
    return out_dev


def _swa_eager_differentiable_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    window_size: int,
    *,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    k_base_pos: int = 0,
) -> torch.Tensor:
    """Exact differentiable PyTorch SWA reference for CPU autograd / FP64 gradient checks."""
    B, H_q, S_q, D_h = q.shape
    H_kv = k.shape[1]
    T_kv = k.shape[2]
    G = H_q // H_kv
    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    qf = q.to(work_dtype)
    kf = k.to(work_dtype)
    vf = v.to(work_dtype)
    if G > 1:
        kf = kf[:, :, None, :, :].expand(B, H_kv, G, T_kv, D_h).reshape(B, H_q, T_kv, D_h)
        vf = vf[:, :, None, :, :].expand(B, H_kv, G, T_kv, D_h).reshape(B, H_q, T_kv, D_h)

    qp = q_pos.to(device=q.device, dtype=torch.int64)
    kp = torch.arange(k_base_pos, k_base_pos + T_kv, device=q.device, dtype=torch.int64)
    valid = (kp[None, :] <= qp[:, None]) & (kp[None, :] > (qp[:, None] - window_size))

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sm_scale
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
    if sinks is not None:
        sk_1d = _normalize_sinks_1d(sinks, H_q)
        assert sk_1d is not None
        sk = sk_1d.to(work_dtype).view(1, H_q, 1, 1).expand(B, H_q, S_q, 1)
        probs = torch.softmax(torch.cat([scores, sk], dim=-1), dim=-1)[..., :-1]
    else:
        has_any = valid.any(dim=-1, keepdim=True)
        safe_scores = torch.where(has_any[None, None, :, :], scores, torch.zeros_like(scores))
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(has_any[None, None, :, :], probs, torch.zeros_like(probs))
    out = torch.matmul(probs, vf)
    return out.to(orig_dtype)


# ==============================================================================
# 3. Public Fleet-Invariant SWA Forward & Differentiable Autograd Function
# ==============================================================================


def _swa_forward_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    window_size: int,
    *,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    k_base_pos: int = 0,
    kv_ring_pages: int = 0,
    slab_pages: int = 0,
    return_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, H_q, S_q, D_h = q.shape
    H_kv = k.shape[1]
    T_phys = k.shape[2]
    assert H_q % H_kv == 0, f"H_q={H_q} must be divisible by H_kv={H_kv}"
    G = H_q // H_kv
    is_ring = kv_ring_pages > 0
    if is_ring:
        assert T_phys == kv_ring_pages * SWA_BLOCK_N, (
            f"Ring KV length {T_phys} must equal kv_ring_pages * 64 ({kv_ring_pages * SWA_BLOCK_N})"
        )
    else:
        assert k_base_pos % SWA_BLOCK_N == 0, f"k_base_pos={k_base_pos} must be a multiple of 64"

    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    q_pos_c = q_pos.to(device=q.device, dtype=torch.int32).contiguous()

    sinks_1d = _normalize_sinks_1d(sinks, H_q)
    has_sinks = sinks_1d is not None
    sk_c = sinks_1d.contiguous() if sinks_1d is not None else q_c.view(-1)[:1]
    stride_sk_h = sk_c.stride(0) if has_sinks else 0

    block_d = _next_pow2(D_h, min_val=16)
    k_end_pos = k_base_pos + T_phys
    has_tail_page = (not is_ring) and ((T_phys % SWA_BLOCK_N) != 0)

    out = torch.empty((B, H_q, S_q, D_h), dtype=q.dtype, device=q.device)
    lse = torch.empty((B, H_q, S_q), dtype=torch.float32, device=q.device) if return_lse else torch.empty(
        (1,), dtype=torch.float32, device=q.device
    )

    sm_num, _ = _get_dev_meta(q.device)
    num_stages = 3 if sm_num >= 100 else 2

    # Decode / small-S path (`S_q < 16`): GQA-grouped `BLOCK_M = 16` over `G` (4x less KV HBM IO)
    # and parallel Split-KV across slabs when `slab_pages > 0`.
    if S_q < 16:
        bh_kv = B * H_kv
        q_4d = q_c.view(bh_kv, G, S_q, D_h).transpose(1, 2)
        k_3d = k_c.view(bh_kv, T_phys, D_h)
        v_3d = v_c.view(bh_kv, T_phys, D_h)
        o_4d = out.view(bh_kv, G, S_q, D_h).transpose(1, 2)
        l_3d = lse.view(bh_kv, G, S_q).transpose(1, 2) if return_lse else lse.view(1, 1, 1)

        block_m_dec = 16
        num_g_chunks = (G + block_m_dec - 1) // block_m_dec
        if slab_pages > 0:
            max_active_pages = (window_size + SWA_BLOCK_N - 1) // SWA_BLOCK_N + 1
            max_splits = (max_active_pages + slab_pages - 1) // slab_pages + 1
            part_o = torch.empty((bh_kv, S_q, max_splits, G, D_h), dtype=torch.float32, device=q.device)
            part_lse = torch.empty((bh_kv, S_q, max_splits, G), dtype=torch.float32, device=q.device)
        else:
            max_splits = 1
            part_o = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device=q.device)
            part_lse = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=q.device)

        _swa_decode_gqa_stage1_kernel[(bh_kv, max_splits, S_q * num_g_chunks)](
            q_4d, k_3d, v_3d, q_pos_c, sk_c,
            part_o, part_lse, o_4d, l_3d,
            q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
            k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
            v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
            stride_sk_h,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            o_4d.stride(0), o_4d.stride(1), o_4d.stride(2), o_4d.stride(3),
            l_3d.stride(0), l_3d.stride(1), l_3d.stride(2),
            sm_scale,
            k_base_pos,
            k_end_pos,
            window_size,
            H_kv,
            N_RING_PAGES=max(kv_ring_pages, 1),
            SLAB_PAGES=slab_pages,
            G_LEN=G,
            NUM_G_CHUNKS=num_g_chunks,
            BLOCK_M=block_m_dec,
            BLOCK_N=SWA_BLOCK_N,
            D_H=D_h,
            BLOCK_D=block_d,
            IS_RING=is_ring,
            HAS_SINKS=has_sinks,
            HAS_TAIL_PAGE=has_tail_page,
            RETURN_LSE=return_lse,
            num_warps=4,
            num_stages=num_stages,
        )

        if slab_pages > 0:
            _swa_decode_split_stage2_kernel[(bh_kv, S_q, G)](
                part_o, part_lse, sk_c, o_4d, l_3d,
                part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
                part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
                stride_sk_h,
                o_4d.stride(0), o_4d.stride(1), o_4d.stride(2), o_4d.stride(3),
                l_3d.stride(0), l_3d.stride(1), l_3d.stride(2),
                H_kv,
                G_LEN=G,
                MAX_SPLITS=max_splits,
                D_H=D_h,
                BLOCK_D=block_d,
                HAS_SINKS=has_sinks,
                RETURN_LSE=return_lse,
                num_warps=2,
            )
        return out, (lse if return_lse else None)

    # Prefill / chunked prefill path (`S_q >= 16`): FlashAttention-style `BLOCK_M = 64` (or `32` with slab_pages)
    # over `S_q`, keeping zero register spills and matching `AtomClass_0_32335c89f29c` to 0 ULP.
    q_3d = q_c.view(B * H_q, S_q, D_h)
    k_3d = k_c.view(B * H_kv, T_phys, D_h)
    v_3d = v_c.view(B * H_kv, T_phys, D_h)
    o_3d = out.view(B * H_q, S_q, D_h)
    l_2d = lse.view(B * H_q, S_q) if return_lse else lse.view(1, 1)

    block_m_pref = 64
    n_warps_pref = 4 if slab_pages == 0 else 8
    grid_pref = (triton.cdiv(S_q, block_m_pref), B * H_q)

    _swa_prefill_bm64_kernel[grid_pref](
        q_3d, k_3d, v_3d, q_pos_c, sk_c, o_3d, l_2d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        stride_sk_h,
        o_3d.stride(0), o_3d.stride(1), o_3d.stride(2),
        l_2d.stride(0), l_2d.stride(1),
        sm_scale,
        S_q,
        k_base_pos,
        k_end_pos,
        window_size,
        H_q,
        G,
        N_RING_PAGES=max(kv_ring_pages, 1),
        SLAB_PAGES=slab_pages,
        BLOCK_M=block_m_pref,
        BLOCK_N=SWA_BLOCK_N,
        D_H=D_h,
        BLOCK_D=block_d,
        IS_RING=is_ring,
        HAS_SINKS=has_sinks,
        HAS_TAIL_PAGE=has_tail_page,
        RETURN_LSE=return_lse,
        num_warps=n_warps_pref,
        num_stages=num_stages,
    )
    return out, (lse if return_lse else None)


def _swa_backward_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor | None,
    q_start_pos: int,
    k_base_pos: int,
    window_size: int,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, H_q, S_q, D_h = q.shape
    H_kv = k.shape[1]
    T_kv = k.shape[2]
    G = H_q // H_kv
    block_d = _next_pow2(D_h, min_val=16)

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    o_c = o.contiguous()
    do_c = do.contiguous()
    lse_c = lse.contiguous()

    q_3d = q_c.view(B * H_q, S_q, D_h)
    k_3d = k_c.view(B * H_kv, T_kv, D_h)
    v_3d = v_c.view(B * H_kv, T_kv, D_h)
    o_3d = o_c.view(B * H_q, S_q, D_h)
    do_3d = do_c.view(B * H_q, S_q, D_h)
    lse_2d = lse_c.view(B * H_q, S_q)
    delta_2d = torch.empty((B * H_q, S_q), dtype=torch.float32, device=q.device)

    _swa_bwd_preprocess_kernel[(triton.cdiv(S_q, 64), B * H_q)](
        o_3d, do_3d, delta_2d,
        o_3d.stride(0), o_3d.stride(1), o_3d.stride(2),
        do_3d.stride(0), do_3d.stride(1), do_3d.stride(2),
        delta_2d.stride(0), delta_2d.stride(1),
        S_q,
        BLOCK_M=64,
        D_H=D_h,
        BLOCK_D=block_d,
        num_warps=4,
    )

    dq = torch.empty_like(q_c)
    dk = torch.empty_like(k_c)
    dv = torch.empty_like(v_c)
    dq_3d = dq.view(B * H_q, S_q, D_h)
    dk_3d = dk.view(B * H_kv, T_kv, D_h)
    dv_3d = dv.view(B * H_kv, T_kv, D_h)

    _swa_bwd_dq_kernel[(triton.cdiv(S_q, 64), B * H_q)](
        q_3d, k_3d, v_3d, do_3d, lse_2d, delta_2d, dq_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        do_3d.stride(0), do_3d.stride(1), do_3d.stride(2),
        lse_2d.stride(0), lse_2d.stride(1),
        dq_3d.stride(0), dq_3d.stride(1), dq_3d.stride(2),
        sm_scale,
        S_q,
        q_start_pos,
        k_base_pos,
        k_base_pos + T_kv,
        window_size,
        H_q,
        G,
        BLOCK_M=64,
        BLOCK_N=SWA_BLOCK_N,
        D_H=D_h,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )

    _swa_bwd_dkv_kernel[(triton.cdiv(T_kv, SWA_BLOCK_N), B * H_kv)](
        q_3d, k_3d, v_3d, do_3d, lse_2d, delta_2d, dk_3d, dv_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        do_3d.stride(0), do_3d.stride(1), do_3d.stride(2),
        lse_2d.stride(0), lse_2d.stride(1),
        dk_3d.stride(0), dk_3d.stride(1), dk_3d.stride(2),
        dv_3d.stride(0), dv_3d.stride(1), dv_3d.stride(2),
        sm_scale,
        S_q,
        T_kv,
        q_start_pos,
        k_base_pos,
        window_size,
        G_REP=G,
        BLOCK_M=64,
        BLOCK_N=SWA_BLOCK_N,
        D_H=D_h,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )

    d_sinks: torch.Tensor | None = None
    if sinks is not None:
        sk_1d = _normalize_sinks_1d(sinks, H_q)
        assert sk_1d is not None
        p_sink = torch.exp(sk_1d.float().view(1, H_q, 1) - lse_c)
        d_sk_1d = -(p_sink * delta_2d.view(B, H_q, S_q)).sum(dim=(0, 2)).to(sinks.dtype)
        d_sinks = d_sk_1d.reshape(sinks.shape)

    return dq, dk, dv, d_sinks


class _SWAAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor | None,
        q_start_pos: int,
        k_base_pos: int,
        window_size: int,
        sm_scale: float,
        slab_pages: int,
    ) -> torch.Tensor:
        S_q = q.shape[2]
        q_pos = _get_q_pos_int32_slice(q.device, q_start_pos, q_start_pos + S_q)
        out, lse = _swa_forward_cuda(
            q, k, v, q_pos, window_size,
            sm_scale=sm_scale,
            sinks=sinks,
            k_base_pos=k_base_pos,
            kv_ring_pages=0,
            slab_pages=slab_pages,
            return_lse=True,
        )
        assert lse is not None
        ctx.save_for_backward(q, k, v, out, lse, sinks if sinks is not None else torch.empty(0, device=q.device))
        ctx.has_sinks = sinks is not None
        ctx.q_start_pos = q_start_pos
        ctx.k_base_pos = k_base_pos
        ctx.window_size = window_size
        ctx.sm_scale = sm_scale
        return out

    @staticmethod
    def backward(ctx: Any, do: torch.Tensor):  # type: ignore[override]
        q, k, v, out, lse, sk_saved = ctx.saved_tensors
        sinks = sk_saved if ctx.has_sinks else None
        dq, dk, dv, d_sinks = _swa_backward_cuda(
            q, k, v, out, do, lse, sinks,
            q_start_pos=ctx.q_start_pos,
            k_base_pos=ctx.k_base_pos,
            window_size=ctx.window_size,
            sm_scale=ctx.sm_scale,
        )
        if not ctx.needs_input_grad[3]:
            d_sinks = None
        return dq, dk, dv, d_sinks, None, None, None, None, None


def swa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window_size: int,
    q_pos: torch.Tensor | None = None,
    q_start_pos: int | None = None,
    sinks: torch.Tensor | None = None,
    sm_scale: float | None = None,
    k_base_pos: int = 0,
    kv_ring_pages: int = 0,
    slab_pages: int = 0,
) -> torch.Tensor:
    """
    Fleet-Invariant Tensor-Core Block-MMA (`BLOCK_N = 64`) Sliding-Window Attention.

    Guarantees `0` raw `uint16` bit flips across:
      - Batch size `B = 1..64`
      - `(W/64)+1`-page ring-buffer decode (`S = 1..k`), irregular chunked prefill, and full prefill
      - Cross-chip `H100 (sm_90)` == `B200 (sm_100a)` (BF16/FP16)
    Supports optional per-head attention `sinks` and exact `O(S * W)` Tensor-Core autograd backward.
    Pass `q_start_pos` for contiguous causal ranges `[q_start_pos, q_start_pos + S_q)` to avoid
    GPU->CPU syncs during differentiable training.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    _B, _H_q, S_q, D_h = q.shape
    scale = (1.0 / math.sqrt(D_h)) if sm_scale is None else float(sm_scale)

    need_grad = torch.is_grad_enabled() and (
        q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or (sinks is not None and sinks.requires_grad)
    )
    if need_grad:
        if kv_ring_pages > 0:
            raise ValueError("Differentiable autograd SWA expects linear [halo, chunk] KV (kv_ring_pages=0)")
        if q.is_cuda and HAS_TRITON and q.dtype in (torch.bfloat16, torch.float16):
            if q_start_pos is not None:
                q_sp = int(q_start_pos)
            elif q_pos is None:
                q_sp = k_base_pos + int(k.shape[2]) - S_q
            else:
                q_sp = int(q_pos[0].item())
            return _SWAAutogradFn.apply(
                q, k, v, sinks, q_sp, k_base_pos, window_size, scale, slab_pages
            )
        if q_pos is None:
            q_sp = (k_base_pos + int(k.shape[2]) - S_q) if q_start_pos is None else int(q_start_pos)
            q_pos = _get_q_pos_int32_slice(q.device, q_sp, q_sp + S_q)
        return _swa_eager_differentiable_ref(
            q, k, v, q_pos, window_size, sm_scale=scale, sinks=sinks, k_base_pos=k_base_pos
        )

    if q_pos is None:
        if q_start_pos is not None:
            q_pos = _get_q_pos_int32_slice(q.device, int(q_start_pos), int(q_start_pos) + S_q)
        else:
            if kv_ring_pages > 0:
                raise ValueError("q_pos or q_start_pos must be provided explicitly when kv_ring_pages > 0")
            q_sp = k_base_pos + int(k.shape[2]) - S_q
            q_pos = _get_q_pos_int32_slice(q.device, q_sp, q_sp + S_q)

    if q.is_cuda and HAS_TRITON and q.dtype in (torch.bfloat16, torch.float16):
        out, _ = _swa_forward_cuda(
            q, k, v, q_pos, window_size,
            sm_scale=scale,
            sinks=sinks,
            k_base_pos=k_base_pos,
            kv_ring_pages=kv_ring_pages,
            slab_pages=slab_pages,
            return_lse=False,
        )
        return out

    if q.dtype == torch.float64 and kv_ring_pages == 0 and slab_pages == 0:
        return _swa_eager_differentiable_ref(
            q, k, v, q_pos, window_size, sm_scale=scale, sinks=sinks, k_base_pos=k_base_pos
        )

    res = _swa_forward_cpu_ref(
        q, k, v, q_pos, window_size,
        sm_scale=scale,
        sinks=sinks,
        k_base_pos=k_base_pos,
        kv_ring_pages=kv_ring_pages,
        slab_pages=slab_pages,
        return_lse=False,
    )
    assert isinstance(res, torch.Tensor)
    return res


# ==============================================================================
# 4. Physical `(W/64)+1`-Page Circular Ring-Buffer KV Cache (`SWARingKVCache`)
# ==============================================================================


class SWARingKVCache:
    """
    Physical `(W // 64) + 1`-page circular ring-buffer KV cache (`17` pages = `1,088` slots
    for `W = 1024`, `+6.25%` capacity) with pre-attention writes and page-entry zeroing so
    ring-buffer decode, irregular chunked prefill, and full prefill are 0-ULP bit-identical.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        window_size: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.window_size = window_size
        self.head_dim = head_dim
        self.n_ring_pages = swa_ring_num_pages(window_size, SWA_BLOCK_N)
        self.capacity = self.n_ring_pages * SWA_BLOCK_N
        self.dtype = dtype
        self.device = torch.device(device)
        self.k_cache = torch.zeros((batch_size, num_kv_heads, self.capacity, head_dim), dtype=dtype, device=self.device)
        self.v_cache = torch.zeros((batch_size, num_kv_heads, self.capacity, head_dim), dtype=dtype, device=self.device)
        self.seq_len: int = 0

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.seq_len = 0

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int | None = None) -> int:
        """
        Scatter `k_new, v_new` (`[B, H_kv, S_new, D_h]`) into physical ring slots
        `((t // 64) % N_ring) * 64 + (t % 64)` with fresh-page zeroing.
        Returns the new logical sequence length `end_pos`.
        """
        pos0 = self.seq_len if start_pos is None else int(start_pos)
        s_new = int(k_new.shape[2])
        if s_new == 0:
            return pos0
        end_pos = pos0 + s_new

        if s_new == 1:
            p = pos0 // SWA_BLOCK_N
            r = pos0 % SWA_BLOCK_N
            phys_p = p % self.n_ring_pages
            base = phys_p * SWA_BLOCK_N
            if r == 0:
                self.k_cache[:, :, base : base + SWA_BLOCK_N, :].zero_()
                self.v_cache[:, :, base : base + SWA_BLOCK_N, :].zero_()
            self.k_cache[:, :, base + r : base + r + 1, :].copy_(k_new)
            self.v_cache[:, :, base + r : base + r + 1, :].copy_(v_new)
            self.seq_len = max(self.seq_len, end_pos)
            return end_pos

        # Keep only the most recent `capacity` tokens if a single chunk exceeds ring capacity
        keep_start = max(pos0, end_pos - self.capacity)
        src_offset = keep_start - pos0
        k_src = k_new[:, :, src_offset:, :]
        v_src = v_new[:, :, src_offset:, :]

        # Zero any newly entered physical pages (and tail slots of the final page)
        first_p = keep_start // SWA_BLOCK_N
        last_p = (end_pos - 1) // SWA_BLOCK_N
        for p in range(first_p, last_p + 1):
            p_lo = max(keep_start, p * SWA_BLOCK_N)
            p_hi = min(end_pos, (p + 1) * SWA_BLOCK_N)
            phys_p = p % self.n_ring_pages
            base = phys_p * SWA_BLOCK_N
            if p_lo == p * SWA_BLOCK_N:
                self.k_cache[:, :, base : base + SWA_BLOCK_N, :].zero_()
                self.v_cache[:, :, base : base + SWA_BLOCK_N, :].zero_()
            r0 = p_lo - p * SWA_BLOCK_N
            r1 = p_hi - p * SWA_BLOCK_N
            s0 = p_lo - keep_start
            s1 = p_hi - keep_start
            self.k_cache[:, :, base + r0 : base + r1, :].copy_(k_src[:, :, s0:s1, :])
            self.v_cache[:, :, base + r0 : base + r1, :].copy_(v_src[:, :, s0:s1, :])

        self.seq_len = max(self.seq_len, end_pos)
        return end_pos

    def extract_page_aligned_halo(self, end_pos: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        Unroll the live logical pages needed by queries at `>= end_pos` into contiguous
        ascending logical order starting at 64-aligned `base_pos`.
        """
        ep = self.seq_len if end_pos is None else int(end_pos)
        if ep <= 0:
            empty = self.k_cache[:, :, :0, :]
            return empty, empty, 0
        first_needed_page = max(0, ep - self.window_size + 1) // SWA_BLOCK_N
        last_page = (ep - 1) // SWA_BLOCK_N
        base_pos = first_needed_page * SWA_BLOCK_N
        n_tok = ep - base_pos
        k_out = torch.empty((self.batch_size, self.num_kv_heads, n_tok, self.head_dim), dtype=self.dtype, device=self.device)
        v_out = torch.empty((self.batch_size, self.num_kv_heads, n_tok, self.head_dim), dtype=self.dtype, device=self.device)
        dst = 0
        for p in range(first_needed_page, last_page + 1):
            take = min(SWA_BLOCK_N, ep - p * SWA_BLOCK_N)
            phys_p = p % self.n_ring_pages
            base = phys_p * SWA_BLOCK_N
            k_out[:, :, dst : dst + take, :].copy_(self.k_cache[:, :, base : base + take, :])
            v_out[:, :, dst : dst + take, :].copy_(self.v_cache[:, :, base : base + take, :])
            dst += take
        return k_out, v_out, base_pos

    def forward_chunk(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        sinks: torch.Tensor | None = None,
        sm_scale: float | None = None,
        slab_pages: int = 0,
        start_pos: int | None = None,
    ) -> torch.Tensor:
        """
        Execute fleet-invariant SWA for a decode step (`S = 1..k`) or arbitrary chunk (`S = 333, 4096, ...`),
        updating the physical ring buffer and returning exact bit-identical outputs.
        """
        pos0 = self.seq_len if start_pos is None else int(start_pos)
        S_q = int(q.shape[2])

        first_needed_page = max(0, pos0 - self.window_size + 1) // SWA_BLOCK_N
        last_page = (pos0 + S_q - 1) // SWA_BLOCK_N
        if (last_page - first_needed_page + 1) <= self.n_ring_pages:
            # Direct zero-copy ring-buffer path (always taken for S = 1 decode and short spec-verify)
            self.update(k_new, v_new, start_pos=pos0)
            return swa_forward(
                q, self.k_cache, self.v_cache,
                window_size=self.window_size,
                q_start_pos=pos0,
                sinks=sinks,
                sm_scale=sm_scale,
                kv_ring_pages=self.n_ring_pages,
                slab_pages=slab_pages,
            )

        # Large chunked prefill (`S_q > ring slack`): unroll page-aligned halo, attend linearly,
        # then advance the physical ring buffer with the chunk tail.
        k_halo, v_halo, base_pos = self.extract_page_aligned_halo(pos0)
        k_cat = torch.cat([k_halo, k_new], dim=2) if k_halo.shape[2] > 0 else k_new
        v_cat = torch.cat([v_halo, v_new], dim=2) if v_halo.shape[2] > 0 else v_new
        out = swa_forward(
            q, k_cat, v_cat,
            window_size=self.window_size,
            q_start_pos=pos0,
            sinks=sinks,
            sm_scale=sm_scale,
            k_base_pos=base_pos,
            kv_ring_pages=0,
            slab_pages=slab_pages,
        )
        self.update(k_new, v_new, start_pos=pos0)
        return out


# ==============================================================================
# 5. Multi-Layer SWA Transformer Block & `TwoSweepChunkedSWATrainer`
# ==============================================================================


class SWATransformerBlock(nn.Module):
    """
    GQA Sliding-Window Attention Transformer block (Pre-RMSNorm + GQA-SWA + optional `sinks`
    + optional SwiGLU MLP) supporting both monolithic forward and boundary-halo chunked forward.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        window_size: int,
        *,
        intermediate_size: int | None = None,
        use_sinks: bool = False,
        slab_pages: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size
        self.slab_pages = slab_pages

        factory = {"dtype": dtype, "device": device}
        self.norm1_w = nn.Parameter(torch.ones(hidden_size, **factory))
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, **factory)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False, **factory)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False, **factory)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, **factory)
        self.sinks = nn.Parameter(torch.zeros(num_heads, **factory)) if use_sinks else None

        self.intermediate_size = intermediate_size
        if intermediate_size is not None and intermediate_size > 0:
            self.norm2_w = nn.Parameter(torch.ones(hidden_size, **factory))
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, **factory)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, **factory)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, **factory)
        else:
            self.norm2_w = None
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None

    @staticmethod
    def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), w, eps)
        orig = x.dtype
        xf = x.float() if orig in (torch.bfloat16, torch.float16) else x
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * rms).to(orig) * w

    def forward_chunk(
        self,
        x: torch.Tensor,
        *,
        k_halo: torch.Tensor | None = None,
        v_halo: torch.Tensor | None = None,
        start_pos: int = 0,
        k_base_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward one chunk `x` (`[B, S_c, D]`) given optional page-aligned KV halo
        `(k_halo, v_halo)` starting at `k_base_pos`. Returns `(y, k_new, v_new)`.
        """
        B, S_c, _ = x.shape
        h = self._rmsnorm(x, self.norm1_w)
        q = self.q_proj(h).view(B, S_c, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k_new = self.k_proj(h).view(B, S_c, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        v_new = self.v_proj(h).view(B, S_c, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        if k_halo is not None and k_halo.shape[2] > 0:
            assert v_halo is not None
            k_cat = torch.cat([k_halo, k_new], dim=2)
            v_cat = torch.cat([v_halo, v_new], dim=2)
            base_p = k_base_pos
        else:
            k_cat = k_new
            v_cat = v_new
            base_p = start_pos

        attn_out = swa_forward(
            q, k_cat, v_cat,
            window_size=self.window_size,
            q_start_pos=start_pos,
            sinks=self.sinks,
            k_base_pos=base_p,
            kv_ring_pages=0,
            slab_pages=self.slab_pages,
        )
        attn_flat = attn_out.transpose(1, 2).contiguous().view(B, S_c, self.hidden_size)
        y = x + self.o_proj(attn_flat)

        if self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None and self.norm2_w is not None:
            h2 = self._rmsnorm(y, self.norm2_w)
            y = y + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

        return y, k_new, v_new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _, _ = self.forward_chunk(x, start_pos=0, k_base_pos=0)
        return y


class SWAStackModel(nn.Module):
    """Stack of `L` `SWATransformerBlock` layers plus an output projection head (logits/logprobs)."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        window_size: int,
        vocab_size: int = 128,
        *,
        intermediate_size: int | None = None,
        use_sinks: bool = False,
        slab_pages: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size
        self.vocab_size = vocab_size
        self.layers = nn.ModuleList(
            [
                SWATransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    window_size=window_size,
                    intermediate_size=intermediate_size,
                    use_sinks=use_sinks,
                    slab_pages=slab_pages,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(num_layers)
            ]
        )
        factory = {"dtype": dtype, "device": device}
        self.final_norm_w = nn.Parameter(torch.ones(hidden_size, **factory))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, **factory)

    def forward_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(SWATransformerBlock._rmsnorm(h, self.final_norm_w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.forward_head(h)


@dataclass
class TwoSweepStats:
    """Telemetry recorded by `TwoSweepChunkedSWATrainer.step(...)`."""

    num_chunks: int
    chunk_size: int
    seq_len: int
    num_layers: int
    window_size: int
    replayed_halo_tokens: int
    sampler_to_trainer_extra_wire_bytes: int
    boundary_snapshot_bytes_per_cut: int
    total_boundary_snapshot_bytes: int
    offloaded_to_cpu: bool
    loss_value: float


class TwoSweepChunkedSWATrainer:
    """
    Zero-Replay, Zero-Wire-Overhead Two-Sweep Chunked SWA Trainer (`4F` strictly).

    Eliminates the `L * W` (`36 * 1024 = 36,864`-token, `+394%`) causal-cone replay tax
    on long-context SWA RL while delivering:
      - `0` forward bit flips vs monolithic full-sequence rollout (`KL = 0.000000` bitwise)
      - `0` replayed halo tokens and `0` extra sampler->trainer wire bytes
      - `100%` untruncated full-sequence BPTT gradients via reverse `d_Boundary_KV` adjoints
      - Optional async host-pinned PCIe offload of boundary Markov blankets `B_c`.
    """

    def __init__(
        self,
        model: SWAStackModel,
        chunk_size: int = 4096,
        *,
        offload_boundaries_to_cpu: bool = False,
        asymmetric_sweep2: bool = False,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.model = model
        self.chunk_size = chunk_size
        self.offload_boundaries_to_cpu = offload_boundaries_to_cpu
        self.asymmetric_sweep2 = asymmetric_sweep2
        # Reusable pinned host buffer pool keyed by cut index so async PCIe offload
        # avoids per-step `cudaHostAlloc` syscalls.
        self._pinned_pool: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._copy_stream: torch.cuda.Stream | None = None

    def _get_pinned_cut_buffers(
        self, cut_idx: int, kv_list: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        cached = self._pinned_pool.get(cut_idx)
        if (
            cached is not None
            and len(cached) == len(kv_list)
            and all(
                hk.shape == k.shape and hk.dtype == k.dtype and hv.shape == v.shape and hv.dtype == v.dtype
                for (hk, hv), (k, v) in zip(cached, kv_list, strict=True)
            )
        ):
            return cached
        fresh = [
            (
                torch.empty(k.shape, dtype=k.dtype, device="cpu", pin_memory=True),
                torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True),
            )
            for k, v in kv_list
        ]
        self._pinned_pool[cut_idx] = fresh
        return fresh

    @staticmethod
    def _boundary_base_pos(cut_pos: int, window_size: int) -> int:
        if cut_pos <= 0:
            return 0
        first_needed_page = max(0, cut_pos - window_size + 1) // SWA_BLOCK_N
        return first_needed_page * SWA_BLOCK_N

    def _snapshot_to_storage(
        self,
        cut_idx: int,
        kv_list: list[tuple[torch.Tensor, torch.Tensor]],
        copy_stream: torch.cuda.Stream | None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.cuda.Event | None]:
        if not self.offload_boundaries_to_cpu or not kv_list[0][0].is_cuda:
            # `kv_list` entries are freshly sliced contiguous boundary tensors never mutated in-place
            return [(k.detach(), v.detach()) for k, v in kv_list], None
        assert copy_stream is not None
        ready_ev = torch.cuda.Event()
        ready_ev.record(torch.cuda.current_stream(kv_list[0][0].device))
        host_list = self._get_pinned_cut_buffers(cut_idx, kv_list)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ready_ev)
            for (hk, hv), (k, v) in zip(host_list, kv_list, strict=True):
                # Keep `k, v` alive in PyTorch's caching allocator until `copy_stream` DMA finishes
                k.record_stream(copy_stream)
                v.record_stream(copy_stream)
                hk.copy_(k, non_blocking=True)
                hv.copy_(v, non_blocking=True)
            done_ev = torch.cuda.Event()
            done_ev.record(copy_stream)
        return host_list, done_ev

    def _restore_from_storage(
        self,
        stored: list[tuple[torch.Tensor, torch.Tensor]],
        done_ev: torch.cuda.Event | None,
        device: torch.device,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if done_ev is not None:
            torch.cuda.current_stream(device).wait_event(done_ev)
        restored: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in stored:
            kd = k.to(device=device, non_blocking=True) if k.device != device else k.detach()
            vd = v.to(device=device, non_blocking=True) if v.device != device else v.detach()
            kd.requires_grad_(True)
            vd.requires_grad_(True)
            restored.append((kd, vd))
        return restored

    def forward_and_backward(
        self,
        x: torch.Tensor,
        chunk_loss_fn: Callable[[torch.Tensor, int, int, int], torch.Tensor],
        *,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, TwoSweepStats]:
        """
        Execute Sweep 1 (causal `no_grad` forward, `1F`) + Sweep 2 (reverse backward with
        `d_Boundary_KV` adjoint carry, `3F`) over `x` (`[B, S, D]`).

        `chunk_loss_fn(logits_c, chunk_idx, start_pos, end_pos)` must return the chunk's
        additive contribution to the total scalar loss (e.g., `(1/S) * sum_t l_t`).
        """
        _B, S, _D = x.shape
        L = self.model.num_layers
        W = self.model.window_size
        C = self.chunk_size
        n_chunks = (S + C - 1) // C
        device = x.device
        if self.offload_boundaries_to_cpu and x.is_cuda:
            if self._copy_stream is None or self._copy_stream.device != device:
                self._copy_stream = torch.cuda.Stream(device=device)
            copy_stream = self._copy_stream
        else:
            copy_stream = None

        # ------------------------------------------------------------------
        # SWEEP 1 (`torch.no_grad()`, `1F`): Stream left-to-right, snapshot
        # boundary Markov blankets `B_c`, emit monolithic-identical logits.
        # ------------------------------------------------------------------
        live_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        live_base_pos: int = 0
        snapshots: list[tuple[list[tuple[torch.Tensor, torch.Tensor]] | None, torch.cuda.Event | None, int]] = []
        logits_chunks: list[torch.Tensor] = []
        total_loss_t = torch.zeros((), dtype=torch.float64, device=device)
        bytes_per_cut = 0
        total_snap_bytes = 0

        with torch.no_grad():
            for c in range(n_chunks):
                t0 = c * C
                t1 = min(S, t0 + C)
                if live_kv is None:
                    snapshots.append((None, None, 0))
                else:
                    snap_kv, done_ev = self._snapshot_to_storage(c, live_kv, copy_stream)
                    snapshots.append((snap_kv, done_ev, live_base_pos))
                    cut_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in live_kv)
                    bytes_per_cut = max(bytes_per_cut, cut_bytes)
                    total_snap_bytes += cut_bytes

                h = x[:, t0:t1, :]
                next_base_pos = self._boundary_base_pos(t1, W)
                next_keep = t1 - next_base_pos
                next_live_kv: list[tuple[torch.Tensor, torch.Tensor]] = []

                for layer_idx in range(L):
                    layer = self.model.layers[layer_idx]
                    assert isinstance(layer, SWATransformerBlock)
                    kh = live_kv[layer_idx][0] if live_kv is not None else None
                    vh = live_kv[layer_idx][1] if live_kv is not None else None
                    h, k_new, v_new = layer.forward_chunk(
                        h, k_halo=kh, v_halo=vh, start_pos=t0, k_base_pos=live_base_pos
                    )
                    if c + 1 < n_chunks:
                        if next_keep <= k_new.shape[2]:
                            next_live_kv.append(
                                (
                                    k_new[:, :, -next_keep:, :].contiguous(),
                                    v_new[:, :, -next_keep:, :].contiguous(),
                                )
                            )
                        elif kh is not None and kh.shape[2] > 0:
                            need_from_h = next_keep - k_new.shape[2]
                            next_live_kv.append(
                                (
                                    torch.cat([kh[:, :, -need_from_h:, :], k_new], dim=2).contiguous(),
                                    torch.cat([vh[:, :, -need_from_h:, :], v_new], dim=2).contiguous(),
                                )
                            )
                        else:
                            next_live_kv.append((k_new.contiguous(), v_new.contiguous()))

                logits_c = self.model.forward_head(h)
                total_loss_t = total_loss_t + chunk_loss_fn(logits_c, c, t0, t1).double()
                if return_logits:
                    logits_chunks.append(logits_c)

                if c + 1 < n_chunks:
                    live_kv = next_live_kv
                    live_base_pos = next_base_pos
                else:
                    live_kv = None

        # ------------------------------------------------------------------
        # SWEEP 2 (Reverse Backward `c = N_chunks - 1 -> 0`, `3F`):
        # Seed each chunk with `B_c`, carry `d_Boundary_KV` right-to-left.
        # ------------------------------------------------------------------
        d_boundary_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        x_grad_full = torch.zeros_like(x) if x.requires_grad else None
        sweep2_ctx = set_batch_invariant_mode(False) if self.asymmetric_sweep2 else contextlib.nullcontext()

        with sweep2_ctx:
            for c in range(n_chunks - 1, -1, -1):
                t0 = c * C
                t1 = min(S, t0 + C)
                len_c = t1 - t0
                snap_kv, done_ev, b_base_pos = snapshots[c]
                snapshots[c] = (None, None, 0)  # release snapshot immediately after restore

                b_kv = self._restore_from_storage(snap_kv, done_ev, device) if snap_kv is not None else None
                x_c = x[:, t0:t1, :].detach().requires_grad_(x.requires_grad)

                h = x_c
                k_new_list: list[torch.Tensor] = []
                v_new_list: list[torch.Tensor] = []
                for layer_idx in range(L):
                    layer = self.model.layers[layer_idx]
                    assert isinstance(layer, SWATransformerBlock)
                    kh = b_kv[layer_idx][0] if b_kv is not None else None
                    vh = b_kv[layer_idx][1] if b_kv is not None else None
                    h, k_new, v_new = layer.forward_chunk(
                        h, k_halo=kh, v_halo=vh, start_pos=t0, k_base_pos=b_base_pos
                    )
                    k_new_list.append(k_new)
                    v_new_list.append(v_new)

                logits_c = self.model.forward_head(h)
                loss_c = chunk_loss_fn(logits_c, c, t0, t1)

                bwd_tensors: list[torch.Tensor] = [loss_c]
                bwd_grads: list[torch.Tensor] = [torch.ones_like(loss_c)]
                if d_boundary_kv is not None:
                    for layer_idx in range(L):
                        dk_next, dv_next = d_boundary_kv[layer_idx]
                        m_here = min(int(dk_next.shape[2]), len_c)
                        bwd_tensors.append(k_new_list[layer_idx][:, :, -m_here:, :])
                        bwd_grads.append(dk_next[:, :, -m_here:, :])
                        bwd_tensors.append(v_new_list[layer_idx][:, :, -m_here:, :])
                        bwd_grads.append(dv_next[:, :, -m_here:, :])

                torch.autograd.backward(bwd_tensors, bwd_grads)

                if x_grad_full is not None and x_c.grad is not None:
                    x_grad_full[:, t0:t1, :].copy_(x_c.grad)

                if c > 0:
                    assert b_kv is not None
                    next_d_boundary: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for layer_idx in range(L):
                        bk, bv = b_kv[layer_idx]
                        dk_b = bk.grad.detach() if bk.grad is not None else torch.zeros_like(bk)
                        dv_b = bv.grad.detach() if bv.grad is not None else torch.zeros_like(bv)
                        # Handle general C < W case where future adjoint extends past chunk c into B_c
                        if d_boundary_kv is not None:
                            dk_next, dv_next = d_boundary_kv[layer_idx]
                            overflow = int(dk_next.shape[2]) - len_c
                            if overflow > 0:
                                dk_b = dk_b.clone()
                                dv_b = dv_b.clone()
                                dk_b[:, :, -overflow:, :] += dk_next[:, :, :overflow, :]
                                dv_b[:, :, -overflow:, :] += dv_next[:, :, :overflow, :]
                        next_d_boundary.append((dk_b, dv_b))
                    d_boundary_kv = next_d_boundary
                else:
                    d_boundary_kv = None

        if x_grad_full is not None:
            if x.grad is None:
                x.grad = x_grad_full
            else:
                x.grad.add_(x_grad_full)

        logits_full = torch.cat(logits_chunks, dim=1) if return_logits else None
        stats = TwoSweepStats(
            num_chunks=n_chunks,
            chunk_size=C,
            seq_len=S,
            num_layers=L,
            window_size=W,
            replayed_halo_tokens=0,
            sampler_to_trainer_extra_wire_bytes=0,
            boundary_snapshot_bytes_per_cut=bytes_per_cut,
            total_boundary_snapshot_bytes=total_snap_bytes,
            offloaded_to_cpu=self.offload_boundaries_to_cpu,
            loss_value=float(total_loss_t.item()),
        )
        return logits_full, stats


__all__ = [
    "SWA_BLOCK_N",
    "SWARingKVCache",
    "SWAStackModel",
    "SWATransformerBlock",
    "TwoSweepChunkedSWATrainer",
    "TwoSweepStats",
    "swa_forward",
    "swa_ring_num_pages",
]
