"""
Batch-Invariant FlashDecoding-GQA Attention (`attention.py`).

Provides:
  - `get_batch_invariant_attention_block_size()` (drop-in TML compatibility helper, returns `64`).
  - `BatchInvariantFlashDecodeWorkspace` and `flashdecode_gqa_bi_forward(...)`:
    3D-grid `(B * H_kv, N_SPLITS, S * ceil(G / 16))` Layer-2 `.rn`-sealed Triton FlashDecoding-GQA
    locking `BLOCK_M = 16`, `BLOCK_N = 64`, `_reduce_sum_axis1_rn`, `N_SPLITS`, and the per-query-slot
    causal loop identically across `S = 1` autoregressive decode, `S > 1` batched speculative
    verification, and `H100 == B200` (`0` raw `uint16` bit mismatches!), with single-stage direct
    writeback when `n_splits == 1` and `not export_pagelse`, optional in-register Page-LSE export,
    and a deterministic CPU fallback for local unit tests.
"""

from __future__ import annotations

import math

import torch

from ._prim_rn import HAS_TRITON, _next_pow2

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

CANONICAL_ATTENTION_BLOCK_SIZE: int = 64


def get_batch_invariant_attention_block_size() -> int:
    """Return the fixed KV page/split block size (`64`) used by batch-invariant attention."""
    return CANONICAL_ATTENTION_BLOCK_SIZE


if HAS_TRITON:

    @triton.jit
    def _flashdecode_gqa_bi_stage1_kernel(
        Q_ptr,            # [B*H_kv, S, G, D_h] bf16/fp16
        K_ptr,            # [B*H_kv, T_cap, D_h] bf16/fp16 (T_cap % 64 == 0)
        V_ptr,            # [B*H_kv, T_cap, D_h] bf16/fp16
        Q_pos_ptr,        # [S] int64/int32 causal position for slot s
        Part_O_ptr,       # [B*H_kv, S, N_SPLITS, G, D_h] fp32
        Part_LSE_ptr,     # [B*H_kv, S, N_SPLITS, G] fp32
        Page_LSE_ptr,     # [B*H_kv, S, N_PAGES_PREF, G] fp32 (written iff EXPORT_PAGELSE)
        Out_ptr,          # [B*H_kv, S, G, D_h] bf16/fp16 (written directly iff DIRECT_OUT)
        stride_qh, stride_qs, stride_qg, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_poh, stride_pos, stride_posp, stride_pog, stride_pod,
        stride_plh, stride_pls, stride_plsp, stride_plg,
        stride_pgh, stride_pgs, stride_pgp, stride_pgg,
        stride_oh, stride_os, stride_og, stride_od,
        sm_scale,
        T_CAP,
        N_PAGES_TOT: tl.constexpr,
        N_PAGES_PREF: tl.constexpr,
        N_SPLITS: tl.constexpr,
        G_LEN: tl.constexpr,
        NUM_G_CHUNKS: tl.constexpr,
        BLOCK_M: tl.constexpr,   # Fixed 16 across S=1, S>1, and all G (identical HMMA atom)
        BLOCK_N: tl.constexpr,   # Fixed 64 (exact page size P = 64)
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,   # next_power_of_2(D_H) for arbitrary non-pow2 D_H (e.g. 80, 96)
        EXPORT_PAGELSE: tl.constexpr,
        EVICT_KV: tl.constexpr,
        DIRECT_OUT: tl.constexpr = False,
        HAS_TAIL_PAGE: tl.constexpr = False,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        h_idx = tl.program_id(0)
        sp_idx = tl.program_id(1)
        pid2 = tl.program_id(2)
        s_idx = pid2 // NUM_G_CHUNKS
        g_chunk = pid2 % NUM_G_CHUNKS
        h_i64 = h_idx.to(tl.int64)
        sp_i64 = sp_idx.to(tl.int64)
        s_i64 = s_idx.to(tl.int64)

        pages_per_split = (N_PAGES_TOT + N_SPLITS - 1) // N_SPLITS
        p_start = tl.minimum(sp_idx * pages_per_split, N_PAGES_TOT)
        p_end = tl.minimum(p_start + pages_per_split, N_PAGES_TOT)

        g_offs = g_chunk * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        n_offs = tl.arange(0, BLOCK_N)
        g_offs_64 = g_offs.to(tl.int64)
        d_offs_64 = d_offs.to(tl.int64)
        n_offs_64 = n_offs.to(tl.int64)
        g_mask = g_offs < G_LEN
        d_mask = d_offs < D_H
        gd_mask = g_mask[:, None] & d_mask[None, :]
        kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]

        q_ptrs = (
            Q_ptr
            + h_i64 * (stride_qh + z64)
            + s_i64 * (stride_qs + z64)
            + g_offs_64[:, None] * (stride_qg + z64)
            + d_offs_64[None, :] * (stride_qd + z64)
        )
        q = tl.load(q_ptrs, mask=gd_mask, other=0.0)
        q_pos = tl.load(Q_pos_ptr + s_i64).to(tl.int32)

        # Clamp loop upper bound once outside the loop so Triton's pipeliner overlaps K/V loads
        # across stages (bit-exact with `if t0 <= q_pos:` inside the loop; 0 bit flips).
        max_page = tl.maximum((q_pos // BLOCK_N) + 1, 0)
        p_end_eff = tl.minimum(p_end, max_page)

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + h_i64 * (stride_kh + z64)
        v_base = V_ptr + h_i64 * (stride_vh + z64)
        s_kt = stride_kt + z64
        s_kd = stride_kd + z64
        s_vt = stride_vt + z64
        s_vd = stride_vd + z64

        for p in range(p_start, p_end_eff):
            t0 = p * BLOCK_N
            k_pos = t0 + n_offs
            k_pos_64 = (p + z64) * BLOCK_N + n_offs_64
            k_ptrs = k_base + k_pos_64[:, None] * s_kt + d_offs_64[None, :] * s_kd
            v_ptrs = v_base + k_pos_64[:, None] * s_vt + d_offs_64[None, :] * s_vd
            if not HAS_TAIL_PAGE:
                if D_H == BLOCK_D:
                    if EVICT_KV:
                        k = tl.load(k_ptrs, eviction_policy="evict_first")
                        v = tl.load(v_ptrs, eviction_policy="evict_first")
                    else:
                        k = tl.load(k_ptrs)
                        v = tl.load(v_ptrs)
                else:
                    k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                causal = (k_pos[None, :] <= q_pos) & g_mask[:, None]
            else:
                in_bounds = k_pos < T_CAP
                if D_H == BLOCK_D and p < N_PAGES_TOT - 1:
                    if EVICT_KV:
                        k = tl.load(k_ptrs, eviction_policy="evict_first")
                        v = tl.load(v_ptrs, eviction_policy="evict_first")
                    else:
                        k = tl.load(k_ptrs)
                        v = tl.load(v_ptrs)
                else:
                    tail_mask = in_bounds[:, None] & d_mask[None, :]
                    k = tl.load(k_ptrs, mask=tail_mask, other=0.0)
                    v = tl.load(v_ptrs, mask=tail_mask, other=0.0)
                causal = (k_pos[None, :] <= q_pos) & in_bounds[None, :] & g_mask[:, None]

            qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
            qk = tl.where(causal, qk, -1.0e30)

            m_p = tl.max(qk, axis=1)
            p_valid = m_p > -1.0e20
            m_p_safe = tl.where(p_valid, m_p, 0.0)
            p_exp = tl.where(causal, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
            l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

            if EXPORT_PAGELSE:  # noqa: SIM102 — Triton AST requires separate constexpr guard
                if p < N_PAGES_PREF:
                    lse_p = tl.where(
                        p_valid,
                        _fadd_rn(m_p, _log_f32(tl.maximum(l_p, 1.0e-30))),
                        -1.0e30,
                    )
                    pg_ptrs = (
                        Page_LSE_ptr
                        + h_i64 * (stride_pgh + z64)
                        + s_i64 * (stride_pgs + z64)
                        + (p + z64) * (stride_pgp + z64)
                        + g_offs_64 * (stride_pgg + z64)
                    )
                    tl.store(pg_ptrs, lse_p, mask=g_mask)

            m_new = tl.maximum(m_i, m_p)
            alpha = tl.where(m_new > -1.0e20, _exp_f32(_fsub_rn(m_i, m_new)), 0.0)
            beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p, m_new)), 0.0)
            l_new = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
            p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
            acc = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))
            m_i = m_new
            l_i = l_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
        out_split = _fmul_rn(acc, inv_l[:, None])

        if DIRECT_OUT:
            o_ptrs = (
                Out_ptr
                + h_i64 * (stride_oh + z64)
                + s_i64 * (stride_os + z64)
                + g_offs_64[:, None] * (stride_og + z64)
                + d_offs_64[None, :] * (stride_od + z64)
            )
            tl.store(o_ptrs, out_split.to(Out_ptr.dtype.element_ty), mask=gd_mask)
        else:
            lse_split = tl.where(
                has_any,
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
            tl.store(po_ptrs, out_split, mask=gd_mask)
            tl.store(pl_ptrs, lse_split, mask=g_mask)

    @triton.jit
    def _flashdecode_gqa_bi_stage2_kernel(
        Part_O_ptr,
        Part_LSE_ptr,
        Out_ptr,
        LSE_Full_ptr,
        stride_poh, stride_pos, stride_posp, stride_pog, stride_pod,
        stride_plh, stride_pls, stride_plsp, stride_plg,
        stride_oh, stride_os, stride_og, stride_od,
        stride_lfh, stride_lfs, stride_lfg,
        N_SPLITS: tl.constexpr,
        BLOCK_SP: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        z64 = tl.zeros((), dtype=tl.int64)
        h_idx = tl.program_id(0).to(tl.int64)
        s_idx = tl.program_id(1).to(tl.int64)
        g_idx = tl.program_id(2).to(tl.int64)

        sp_offs = tl.arange(0, BLOCK_SP).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        sp_mask = sp_offs < N_SPLITS
        d_mask = d_offs < D_H

        lse_ptrs = (
            Part_LSE_ptr
            + h_idx * (stride_plh + z64)
            + s_idx * (stride_pls + z64)
            + sp_offs * (stride_plsp + z64)
            + g_idx * (stride_plg + z64)
        )
        lse_s = tl.load(lse_ptrs, mask=sp_mask, other=-1.0e30)
        m_max = tl.max(lse_s, axis=0)
        valid_sp = sp_mask & (lse_s > -1.0e20)
        w = tl.where(valid_sp, _exp_f32(_fsub_rn(lse_s, m_max)), 0.0)
        w_sum = tl.reduce(tl.where(valid_sp, w, -0.0), axis=0, combine_fn=_fadd_rn)
        lse_full = _fadd_rn(m_max, _log_f32(tl.maximum(w_sum, 1.0e-30)))
        w_norm = _fdiv_rn(w, tl.maximum(w_sum, 1.0e-30))

        po_ptrs = (
            Part_O_ptr
            + h_idx * (stride_poh + z64)
            + s_idx * (stride_pos + z64)
            + sp_offs[:, None] * (stride_posp + z64)
            + g_idx * (stride_pog + z64)
            + d_offs[None, :] * (stride_pod + z64)
        )
        po_mask = sp_mask[:, None] & d_mask[None, :]
        po = tl.load(po_ptrs, mask=po_mask, other=0.0)
        prod = tl.where(po_mask, _fmul_rn(po, w_norm[:, None]), -0.0)
        out_row = tl.reduce(prod, axis=0, combine_fn=_fadd_rn)

        o_ptrs = (
            Out_ptr
            + h_idx * (stride_oh + z64)
            + s_idx * (stride_os + z64)
            + g_idx * (stride_og + z64)
            + d_offs * (stride_od + z64)
        )
        tl.store(o_ptrs, out_row.to(Out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(
            LSE_Full_ptr
            + h_idx * (stride_lfh + z64)
            + s_idx * (stride_lfs + z64)
            + g_idx * (stride_lfg + z64),
            lse_full,
        )


class BatchInvariantFlashDecodeWorkspace:
    """Pre-allocated static workspace for 0-bit S=1 == S>1 and B=1 == B>1 batch-invariant FlashDecoding-GQA."""

    def __init__(
        self,
        H_kv: int,
        G: int,
        S: int,
        D_h: int,
        n_splits: int,
        n_pages_pref: int,
        device: torch.device | str,
        alloc_page_lse: bool = False,
        B: int = 1,
    ) -> None:
        dev = torch.device(device)
        self.B = B
        self.H_kv = H_kv
        self.G = G
        self.S = S
        self.D_h = D_h
        self.n_splits = n_splits
        self.n_pages_pref = n_pages_pref
        self.alloc_page_lse = alloc_page_lse
        # Always lock BLOCK_M = 16 and chunk G > 16 along the grid so the HMMA atom never changes
        self.block_m = 16
        self.num_g_chunks = (G + self.block_m - 1) // self.block_m
        self.block_d = _next_pow2(D_h, min_val=16)
        self.block_sp = _next_pow2(n_splits, min_val=2)
        bh_kv = B * H_kv
        need_split_bufs = (n_splits > 1) or alloc_page_lse
        if need_split_bufs:
            self.part_o = torch.empty((bh_kv, S, n_splits, G, D_h), dtype=torch.float32, device=dev)
            self.part_lse = torch.empty((bh_kv, S, n_splits, G), dtype=torch.float32, device=dev)
            self.lse_full = torch.empty((bh_kv, S, G), dtype=torch.float32, device=dev)
        else:
            self.part_o = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device=dev)
            self.part_lse = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=dev)
            self.lse_full = torch.empty((1, 1, 1), dtype=torch.float32, device=dev)
        self.page_lse = (
            torch.empty((bh_kv, S, n_pages_pref, G), dtype=torch.float32, device=dev)
            if alloc_page_lse
            else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=dev)
        )


def _bfly_row_sum_64(p_exp: torch.Tensor) -> torch.Tensor:
    """Pairwise FP32 binary-butterfly row reduction matching `_reduce_sum_axis1_rn(..., 64)`."""
    cur = p_exp
    while cur.shape[1] > 1:
        cur = cur[:, 0::2] + cur[:, 1::2]
    return cur[:, 0]


def _flashdecode_gqa_bi_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    ws: BatchInvariantFlashDecodeWorkspace,
    export_pagelse: bool,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact per-slot `(b, h, s)` independent FP32 CPU reference matching the chunked 3D-grid schedule."""
    H_kv, G, D_h = ws.H_kv, ws.G, ws.D_h
    B = int(q.shape[0])
    S = int(q.shape[2])
    assert 1 <= B <= ws.B, f"Batch size B={B} must satisfy 1 <= B <= ws.B ({ws.B})"
    assert 1 <= S <= ws.S, f"Query length S={S} must satisfy 1 <= S <= ws.S ({ws.S})"
    if export_pagelse:
        assert ws.alloc_page_lse, "export_pagelse=True requires workspace initialized with alloc_page_lse=True"
    block_n = CANONICAL_ATTENTION_BLOCK_SIZE
    T_cap = int(k.shape[2])
    assert T_cap >= 1, f"T_cap={T_cap} must be >= 1"
    n_pages_tot = (T_cap + block_n - 1) // block_n
    pages_per_split = (n_pages_tot + ws.n_splits - 1) // ws.n_splits
    sm_scale = 1.0 / math.sqrt(D_h)
    direct_out = (ws.n_splits == 1) and (not export_pagelse)

    bh_kv = B * H_kv
    q_4d = q.detach().cpu().reshape(bh_kv, G, S, D_h).transpose(1, 2).contiguous().float()
    k_3d = k.detach().cpu().reshape(bh_kv, T_cap, D_h).contiguous().float()
    v_3d = v.detach().cpu().reshape(bh_kv, T_cap, D_h).contiguous().float()
    q_pos_list = [int(x) for x in q_pos.detach().cpu().tolist()]

    out_buf = torch.empty((bh_kv, S, G, D_h), dtype=q.dtype, device="cpu")
    lse_full_buf = torch.empty((bh_kv, S, G), dtype=torch.float32, device="cpu")
    page_lse_buf = (
        torch.full((bh_kv, S, ws.n_pages_pref, G), -1.0e30, dtype=torch.float32, device="cpu")
        if export_pagelse
        else None
    )

    for h in range(bh_kv):
        for s in range(S):
            qp = q_pos_list[s]
            q_hs = q_4d[h, s]  # [G, D_h]
            part_o = torch.zeros((ws.n_splits, G, D_h), dtype=torch.float32)
            part_lse = torch.full((ws.n_splits, G), -1.0e30, dtype=torch.float32)

            for sp in range(ws.n_splits):
                p0 = min(sp * pages_per_split, n_pages_tot)
                p1 = min(p0 + pages_per_split, n_pages_tot)
                m_i = torch.full((G,), -1.0e30, dtype=torch.float32)
                l_i = torch.zeros((G,), dtype=torch.float32)
                acc = torch.zeros((G, D_h), dtype=torch.float32)
                for p in range(p0, p1):
                    t0 = p * block_n
                    if t0 <= qp:
                        t1 = min(t0 + block_n, T_cap)
                        valid_n = t1 - t0
                        if valid_n == block_n:
                            k_p = k_3d[h, t0:t1]
                            v_p = v_3d[h, t0:t1]
                        else:
                            k_p = torch.zeros((block_n, D_h), dtype=torch.float32)
                            v_p = torch.zeros((block_n, D_h), dtype=torch.float32)
                            k_p[:valid_n] = k_3d[h, t0:t1]
                            v_p[:valid_n] = v_3d[h, t0:t1]
                        k_pos = torch.arange(t0, t0 + block_n)
                        causal = (k_pos[None, :] <= qp) & (k_pos[None, :] < T_cap)
                        qk = (q_hs @ k_p.t()) * sm_scale
                        qk = torch.where(causal, qk, torch.tensor(-1.0e30))
                        m_p = qk.max(dim=1).values
                        p_valid = m_p > -1.0e20
                        m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
                        p_exp = torch.where(causal, torch.exp(qk - m_p_safe[:, None]), torch.zeros_like(qk))
                        l_p = _bfly_row_sum_64(p_exp)
                        if export_pagelse and page_lse_buf is not None and p < ws.n_pages_pref:
                            lse_p = torch.where(
                                p_valid,
                                m_p + torch.log(torch.clamp(l_p, min=1.0e-30)),
                                torch.tensor(-1.0e30),
                            )
                            page_lse_buf[h, s, p] = lse_p
                        m_new = torch.maximum(m_i, m_p)
                        alpha = torch.where(m_new > -1.0e20, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                        beta = torch.where(p_valid, torch.exp(m_p - m_new), torch.zeros_like(m_p))
                        l_i = l_i * alpha + l_p * beta
                        acc = acc * alpha[:, None] + (p_exp * beta[:, None]).to(q.dtype).float() @ v_p
                        m_i = m_new
                has_any = l_i > 0.0
                inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                part_o[sp] = acc * inv_l[:, None]
                part_lse[sp] = torch.where(
                    has_any, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.tensor(-1.0e30)
                )

            if direct_out:
                out_buf[h, s] = part_o[0].to(q.dtype)
            else:
                m_max = part_lse.max(dim=0).values
                valid_sp = part_lse > -1.0e20
                w = torch.where(valid_sp, torch.exp(part_lse - m_max[None, :]), torch.zeros_like(part_lse))
                w_pad = torch.full((ws.block_sp, G), -0.0, dtype=torch.float32)
                w_pad[: ws.n_splits] = torch.where(valid_sp, w, torch.full_like(w, -0.0))
                cur_w = w_pad
                while cur_w.shape[0] > 1:
                    cur_w = cur_w[0::2] + cur_w[1::2]
                w_sum = cur_w[0]
                lse_full_buf[h, s] = m_max + torch.log(torch.clamp(w_sum, min=1.0e-30))
                w_norm = w / torch.clamp(w_sum, min=1.0e-30)

                prod_pad = torch.full((ws.block_sp, G, D_h), -0.0, dtype=torch.float32)
                prod_pad[: ws.n_splits] = part_o * w_norm[:, :, None]
                cur_o = prod_pad
                while cur_o.shape[0] > 1:
                    cur_o = cur_o[0::2] + cur_o[1::2]
                out_buf[h, s] = cur_o[0].to(q.dtype)

    out_4d = out_buf.transpose(1, 2).contiguous().view(B, H_kv * G, S, D_h).to(q.device)
    if out is not None:
        out.copy_(out_4d)
        out_4d = out
    if not export_pagelse or page_lse_buf is None:
        return out_4d, None
    lm_bf16 = (page_lse_buf - lse_full_buf.unsqueeze(2)).amax(dim=3).to(torch.bfloat16)
    if B == 1:
        return out_4d, lm_bf16.float().amax(dim=0).to(q.device)
    return out_4d, lm_bf16.view(B, H_kv, S, ws.n_pages_pref).float().amax(dim=1).to(q.device)


def _zero_copy_bh_s_g_d_view(t_4d: torch.Tensor, B: int, H_kv: int, G: int, S: int, D_h: int) -> torch.Tensor | None:
    """Return a zero-copy `(B * H_kv, S, G, D_h)` strided view of `[B, H_q, S, D_h]`, or `None` if non-mergeable."""
    if t_4d.stride(-1) != 1:
        return None
    if B == 1:
        if t_4d.stride(1) == 1 and G * D_h > 1:
            return None
        try:
            return t_4d[0].view(H_kv, G, S, D_h).transpose(1, 2)
        except RuntimeError:
            return None
    try:
        return t_4d.view(B * H_kv, G, S, D_h).transpose(1, 2)
    except RuntimeError:
        return None


def flashdecode_gqa_bi_forward(
    q: torch.Tensor,               # [B, H_q, S, D_h] bf16/fp16
    k: torch.Tensor,               # [B, H_kv, T_cap, D_h] bf16/fp16 (any T_cap >= 1)
    v: torch.Tensor,               # [B, H_kv, T_cap, D_h] bf16/fp16
    q_pos: torch.Tensor,           # [S] int64/int32 causal query positions
    ws: BatchInvariantFlashDecodeWorkspace,
    export_pagelse: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Execute strictly 0-bit `S=1 == S>1` and `B=1 == B>1` batch-invariant FlashDecoding-GQA.

    Supports arbitrary batch sizes `B >= 1`, arbitrary `T_cap >= 1` (padded or unpadded),
    non-power-of-2 `D_h` (e.g. `80, 96`), arbitrary `n_splits` (e.g. `1, 2, 3`), MQA/GQA group
    sizes `G > 16` (e.g. `32`), and optional zero-copy `out` (`[B, H_q, S, D_h]`, including
    `attn_out.transpose(1, 2)` views).
    """
    T_cap = int(k.shape[2])
    assert T_cap >= 1, f"T_cap={T_cap} must be >= 1"
    B = int(q.shape[0])
    S = int(q.shape[2])
    assert 1 <= B <= ws.B, f"Batch size B={B} must satisfy 1 <= B <= ws.B ({ws.B})"
    assert 1 <= S <= ws.S, f"Query length S={S} must satisfy 1 <= S <= ws.S ({ws.S})"
    if export_pagelse:
        assert ws.alloc_page_lse, "export_pagelse=True requires workspace initialized with alloc_page_lse=True"
    if not q.is_cuda or not HAS_TRITON:
        return _flashdecode_gqa_bi_cpu_ref(q, k, v, q_pos, ws, export_pagelse, out=out)

    H_kv, G, D_h = ws.H_kv, ws.G, ws.D_h
    bh_kv = B * H_kv
    n_pages_tot = (T_cap + CANONICAL_ATTENTION_BLOCK_SIZE - 1) // CANONICAL_ATTENTION_BLOCK_SIZE
    has_tail_page = (T_cap % CANONICAL_ATTENTION_BLOCK_SIZE) != 0

    q_view = _zero_copy_bh_s_g_d_view(q, B, H_kv, G, S, D_h)
    q_4d = q_view if q_view is not None else q.reshape(bh_kv, G, S, D_h).transpose(1, 2)
    k_3d = k.reshape(bh_kv, T_cap, D_h) if k.is_contiguous() else k.contiguous().view(bh_kv, T_cap, D_h)
    v_3d = v.reshape(bh_kv, T_cap, D_h) if v.is_contiguous() else v.contiguous().view(bh_kv, T_cap, D_h)
    sm_scale = 1.0 / math.sqrt(D_h)

    need_out_copy = False
    if out is not None:
        assert out.shape == (B, H_kv * G, S, D_h), f"Expected out shape {(B, H_kv * G, S, D_h)}, got {tuple(out.shape)}"
        zv = _zero_copy_bh_s_g_d_view(out, B, H_kv, G, S, D_h)
        if zv is not None:
            out_4d = out
            out_view = zv
        else:
            out_4d = torch.empty((B, H_kv * G, S, D_h), dtype=out.dtype, device=q.device)
            out_view = out_4d.view(bh_kv, G, S, D_h).transpose(1, 2)
            need_out_copy = True
    else:
        out_4d = torch.empty((B, H_kv * G, S, D_h), dtype=q.dtype, device=q.device)
        out_view = out_4d.view(bh_kv, G, S, D_h).transpose(1, 2)

    direct_out = (ws.n_splits == 1) and (not export_pagelse)

    # Select software-pipelining depth (zero numerical impact: identical num_warps=4, BLOCK_M=16,
    # BLOCK_N=64, N_SPLITS -> 0 bit flips across S, B, and H100 == B200).
    sm_num, num_sms = _get_dev_meta(q.device)
    total_ctas = bh_kv * ws.n_splits * S * ws.num_g_chunks
    if sm_num >= 100:
        stage1_stages = 3
        evict_kv = True
    else:
        stage1_stages = 3 if total_ctas <= 2 * num_sms else 2
        evict_kv = stage1_stages >= 3

    _flashdecode_gqa_bi_stage1_kernel[(bh_kv, ws.n_splits, S * ws.num_g_chunks)](
        q_4d, k_3d, v_3d, q_pos,
        ws.part_o, ws.part_lse, ws.page_lse, out_view,
        q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        ws.part_o.stride(0), ws.part_o.stride(1), ws.part_o.stride(2), ws.part_o.stride(3), ws.part_o.stride(4),
        ws.part_lse.stride(0), ws.part_lse.stride(1), ws.part_lse.stride(2), ws.part_lse.stride(3),
        ws.page_lse.stride(0), ws.page_lse.stride(1), ws.page_lse.stride(2), ws.page_lse.stride(3),
        out_view.stride(0), out_view.stride(1), out_view.stride(2), out_view.stride(3),
        sm_scale,
        T_cap,
        N_PAGES_TOT=n_pages_tot,
        N_PAGES_PREF=ws.n_pages_pref,
        N_SPLITS=ws.n_splits,
        G_LEN=G,
        NUM_G_CHUNKS=ws.num_g_chunks,
        BLOCK_M=ws.block_m,
        BLOCK_N=CANONICAL_ATTENTION_BLOCK_SIZE,
        D_H=D_h,
        BLOCK_D=ws.block_d,
        EXPORT_PAGELSE=export_pagelse,
        EVICT_KV=evict_kv,
        DIRECT_OUT=direct_out,
        HAS_TAIL_PAGE=has_tail_page,
        num_warps=4,
        num_stages=stage1_stages,
    )

    if direct_out:
        if need_out_copy and out is not None:
            out.copy_(out_4d)
            return out, None
        return out_4d, None

    _flashdecode_gqa_bi_stage2_kernel[(bh_kv, S, G)](
        ws.part_o, ws.part_lse, out_view, ws.lse_full,
        ws.part_o.stride(0), ws.part_o.stride(1), ws.part_o.stride(2), ws.part_o.stride(3), ws.part_o.stride(4),
        ws.part_lse.stride(0), ws.part_lse.stride(1), ws.part_lse.stride(2), ws.part_lse.stride(3),
        out_view.stride(0), out_view.stride(1), out_view.stride(2), out_view.stride(3),
        ws.lse_full.stride(0), ws.lse_full.stride(1), ws.lse_full.stride(2),
        N_SPLITS=ws.n_splits,
        BLOCK_SP=ws.block_sp,
        D_H=D_h,
        BLOCK_D=ws.block_d,
        num_warps=2,
    )

    if need_out_copy and out is not None:
        out.copy_(out_4d)
        out_4d = out

    if not export_pagelse:
        return out_4d, None
    lm_bf16 = (ws.page_lse[:bh_kv, :S] - ws.lse_full[:bh_kv, :S].unsqueeze(2)).amax(dim=3).to(torch.bfloat16)
    if B == 1:
        return out_4d, lm_bf16.float().amax(dim=0)
    return out_4d, lm_bf16.view(B, H_kv, S, ws.n_pages_pref).float().amax(dim=1)


__all__ = [
    "CANONICAL_ATTENTION_BLOCK_SIZE",
    "BatchInvariantFlashDecodeWorkspace",
    "flashdecode_gqa_bi_forward",
    "get_batch_invariant_attention_block_size",
]
