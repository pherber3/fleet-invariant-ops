"""
Batch-Invariant FlashDecoding-GQA Attention (`attention.py`).

Provides:
  - `get_batch_invariant_attention_block_size()` (drop-in TML compatibility helper, returns `64`).
  - `BatchInvariantFlashDecodeWorkspace` and `flashdecode_gqa_bi_forward(...)`:
    3D-grid `(H_kv, N_SPLITS, S * ceil(G / 16))` Triton FlashDecoding-GQA locking
    `BLOCK_M = 16`, `BLOCK_N = 64`, `N_SPLITS`, and the per-query-slot causal loop
    identically across `S = 1` autoregressive decode and `S > 1` batched speculative
    verification (`0` raw `uint16` bit mismatches!), supporting arbitrary non-power-of-2
    head dimensions `D_h` (e.g., `80`, `96`), arbitrary `N_SPLITS` (e.g., `3`), and
    MQA/GQA group sizes `G > 16` (e.g., `G = 32`), with optional in-register Page-LSE
    export (`bf16(LSE_page - LSE_full)`, `0.03125 B/tok/KV-head` at `P = 64`) and a
    deterministic CPU fallback for local unit tests.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]
    HAS_TRITON = False

CANONICAL_ATTENTION_BLOCK_SIZE: int = 64


def _next_pow2(x: int, min_val: int = 1) -> int:
    v = max(min_val, 1)
    while v < x:
        v <<= 1
    return v


def get_batch_invariant_attention_block_size() -> int:
    """Return the fixed KV page/split block size (`64`) used by batch-invariant attention."""
    return CANONICAL_ATTENTION_BLOCK_SIZE


if HAS_TRITON:
    from .gemm import _fadd_rn, _fmul_rn

    @triton.jit
    def _flashdecode_gqa_bi_stage1_kernel(
        Q_ptr,            # [H_kv, S, G, D_h] bf16
        K_ptr,            # [H_kv, T_cap, D_h] bf16 (T_cap % 64 == 0)
        V_ptr,            # [H_kv, T_cap, D_h] bf16
        Q_pos_ptr,        # [S] int64/int32 causal position for slot s
        Part_O_ptr,       # [H_kv, S, N_SPLITS, G, D_h] fp32
        Part_LSE_ptr,     # [H_kv, S, N_SPLITS, G] fp32
        Page_LSE_ptr,     # [H_kv, S, N_PAGES_PREF, G] fp32 (written iff EXPORT_PAGELSE)
        stride_qh, stride_qs, stride_qg, stride_qd,
        stride_kh, stride_kt, stride_kd,
        stride_vh, stride_vt, stride_vd,
        stride_poh, stride_pos, stride_posp, stride_pog, stride_pod,
        stride_plh, stride_pls, stride_plsp, stride_plg,
        stride_pgh, stride_pgs, stride_pgp, stride_pgg,
        sm_scale,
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
    ):
        h_idx = tl.program_id(0)
        sp_idx = tl.program_id(1)
        pid2 = tl.program_id(2)
        s_idx = pid2 // NUM_G_CHUNKS
        g_chunk = pid2 % NUM_G_CHUNKS

        pages_per_split = (N_PAGES_TOT + N_SPLITS - 1) // N_SPLITS
        p_start = tl.minimum(sp_idx * pages_per_split, N_PAGES_TOT)
        p_end = tl.minimum(p_start + pages_per_split, N_PAGES_TOT)

        g_offs = g_chunk * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        n_offs = tl.arange(0, BLOCK_N)
        g_mask = g_offs < G_LEN
        d_mask = d_offs < D_H
        gd_mask = g_mask[:, None] & d_mask[None, :]
        kv_mask = (n_offs[:, None] < BLOCK_N) & d_mask[None, :]

        q_ptrs = (
            Q_ptr
            + h_idx * stride_qh
            + s_idx * stride_qs
            + g_offs[:, None] * stride_qg
            + d_offs[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=gd_mask, other=0.0)
        q_pos = tl.load(Q_pos_ptr + s_idx)

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_base = K_ptr + h_idx * stride_kh
        v_base = V_ptr + h_idx * stride_vh

        for p in range(p_start, p_end):
            t0 = p * BLOCK_N
            if t0 <= q_pos:
                k_pos = t0 + n_offs
                k_ptrs = k_base + k_pos[:, None] * stride_kt + d_offs[None, :] * stride_kd
                v_ptrs = v_base + k_pos[:, None] * stride_vt + d_offs[None, :] * stride_vd
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                causal = (k_pos[None, :] <= q_pos) & g_mask[:, None]
                qk = tl.where(causal, qk, -1.0e30)

                m_p = tl.max(qk, axis=1)
                p_valid = m_p > -1.0e20
                m_p_safe = tl.where(p_valid, m_p, 0.0)
                p_exp = tl.where(causal, tl.exp(qk - m_p_safe[:, None]), 0.0)
                l_p = tl.sum(p_exp, axis=1)

                if EXPORT_PAGELSE:  # noqa: SIM102 — Triton AST requires separate constexpr guard
                    if p < N_PAGES_PREF:
                        lse_p = tl.where(p_valid, m_p + tl.log(tl.maximum(l_p, 1.0e-30)), -1.0e30)
                        pg_ptrs = (
                            Page_LSE_ptr
                            + h_idx * stride_pgh
                            + s_idx * stride_pgs
                            + p * stride_pgp
                            + g_offs * stride_pgg
                        )
                        tl.store(pg_ptrs, lse_p, mask=g_mask)

                m_new = tl.maximum(m_i, m_p)
                alpha = tl.where(m_new > -1.0e20, tl.exp(m_i - m_new), 0.0)
                beta = tl.where(p_valid, tl.exp(m_p - m_new), 0.0)
                l_new = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                p_scaled = _fmul_rn(p_exp, beta[:, None]).to(tl.bfloat16)
                acc = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))
                m_i = m_new
                l_i = l_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1.0e-30), 0.0)
        out_split = _fmul_rn(acc, inv_l[:, None])
        lse_split = tl.where(has_any, _fadd_rn(m_i, tl.log(tl.maximum(l_i, 1.0e-30))), -1.0e30)

        po_ptrs = (
            Part_O_ptr
            + h_idx * stride_poh
            + s_idx * stride_pos
            + sp_idx * stride_posp
            + g_offs[:, None] * stride_pog
            + d_offs[None, :] * stride_pod
        )
        pl_ptrs = (
            Part_LSE_ptr
            + h_idx * stride_plh
            + s_idx * stride_pls
            + sp_idx * stride_plsp
            + g_offs * stride_plg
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
        h_idx = tl.program_id(0)
        s_idx = tl.program_id(1)
        g_idx = tl.program_id(2)

        sp_offs = tl.arange(0, BLOCK_SP)
        d_offs = tl.arange(0, BLOCK_D)
        sp_mask = sp_offs < N_SPLITS
        d_mask = d_offs < D_H

        lse_ptrs = (
            Part_LSE_ptr
            + h_idx * stride_plh
            + s_idx * stride_pls
            + sp_offs * stride_plsp
            + g_idx * stride_plg
        )
        lse_s = tl.load(lse_ptrs, mask=sp_mask, other=-1.0e30)
        m_max = tl.max(lse_s, axis=0)
        w = tl.where(sp_mask & (lse_s > -1.0e20), tl.exp(lse_s - m_max), 0.0)
        w_sum = tl.sum(w, axis=0)
        lse_full = _fadd_rn(m_max, tl.log(tl.maximum(w_sum, 1.0e-30)))
        w_norm = w / tl.maximum(w_sum, 1.0e-30)

        po_ptrs = (
            Part_O_ptr
            + h_idx * stride_poh
            + s_idx * stride_pos
            + sp_offs[:, None] * stride_posp
            + g_idx * stride_pog
            + d_offs[None, :] * stride_pod
        )
        po = tl.load(po_ptrs, mask=sp_mask[:, None] & d_mask[None, :], other=0.0)
        out_row = tl.sum(_fmul_rn(po, w_norm[:, None]), axis=0)

        o_ptrs = Out_ptr + h_idx * stride_oh + s_idx * stride_os + g_idx * stride_og + d_offs * stride_od
        tl.store(o_ptrs, out_row.to(tl.bfloat16), mask=d_mask)
        tl.store(LSE_Full_ptr + h_idx * stride_lfh + s_idx * stride_lfs + g_idx * stride_lfg, lse_full)


class BatchInvariantFlashDecodeWorkspace:
    """Pre-allocated static workspace for 0-bit S=1 == S>1 batch-invariant FlashDecoding-GQA."""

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
    ) -> None:
        dev = torch.device(device)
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
        self.part_o = torch.empty((H_kv, S, n_splits, G, D_h), dtype=torch.float32, device=dev)
        self.part_lse = torch.empty((H_kv, S, n_splits, G), dtype=torch.float32, device=dev)
        self.lse_full = torch.empty((H_kv, S, G), dtype=torch.float32, device=dev)
        self.page_lse = (
            torch.empty((H_kv, S, n_pages_pref, G), dtype=torch.float32, device=dev)
            if alloc_page_lse
            else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=dev)
        )


def _flashdecode_gqa_bi_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_pos: torch.Tensor,
    ws: BatchInvariantFlashDecodeWorkspace,
    export_pagelse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact per-slot `(h, s)` independent FP32 CPU reference matching the chunked 3D-grid schedule."""
    H_kv, G, D_h = ws.H_kv, ws.G, ws.D_h
    S = int(q.shape[2])
    assert 1 <= S <= ws.S, f"Query length S={S} must satisfy 1 <= S <= ws.S ({ws.S})"
    if export_pagelse:
        assert ws.alloc_page_lse, "export_pagelse=True requires workspace initialized with alloc_page_lse=True"
    block_n = CANONICAL_ATTENTION_BLOCK_SIZE
    T_cap = k.shape[2]
    n_pages_tot = T_cap // block_n
    pages_per_split = (n_pages_tot + ws.n_splits - 1) // ws.n_splits
    sm_scale = 1.0 / math.sqrt(D_h)

    q_4d = q.detach().cpu().view(H_kv, G, S, D_h).transpose(1, 2).contiguous().float()
    k_3d = k[0].detach().cpu().float()
    v_3d = v[0].detach().cpu().float()
    q_pos_list = [int(x) for x in q_pos.detach().cpu().tolist()]

    out_buf = torch.empty((H_kv, S, G, D_h), dtype=torch.bfloat16, device="cpu")
    lse_full_buf = torch.empty((H_kv, S, G), dtype=torch.float32, device="cpu")
    page_lse_buf = (
        torch.full((H_kv, S, ws.n_pages_pref, G), -1.0e30, dtype=torch.float32, device="cpu")
        if export_pagelse
        else None
    )

    for h in range(H_kv):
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
                        k_p = k_3d[h, t0:t0 + block_n]
                        v_p = v_3d[h, t0:t0 + block_n]
                        k_pos = torch.arange(t0, t0 + block_n)
                        causal = k_pos[None, :] <= qp
                        qk = (q_hs @ k_p.t()) * sm_scale
                        qk = torch.where(causal, qk, torch.tensor(-1.0e30))
                        m_p = qk.max(dim=1).values
                        p_valid = m_p > -1.0e20
                        m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
                        p_exp = torch.where(causal, torch.exp(qk - m_p_safe[:, None]), torch.zeros_like(qk))
                        l_p = p_exp.sum(dim=1)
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
                        acc = acc * alpha[:, None] + (p_exp * beta[:, None]).to(torch.bfloat16).float() @ v_p
                        m_i = m_new
                has_any = l_i > 0.0
                inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                part_o[sp] = acc * inv_l[:, None]
                part_lse[sp] = torch.where(
                    has_any, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.tensor(-1.0e30)
                )

            m_max = part_lse.max(dim=0).values
            w = torch.where(part_lse > -1.0e20, torch.exp(part_lse - m_max[None, :]), torch.zeros_like(part_lse))
            w_sum = w.sum(dim=0)
            lse_full_buf[h, s] = m_max + torch.log(torch.clamp(w_sum, min=1.0e-30))
            w_norm = w / torch.clamp(w_sum, min=1.0e-30)
            out_row = (part_o * w_norm[:, :, None]).sum(dim=0)
            out_buf[h, s] = out_row.to(torch.bfloat16)

    out_4d = out_buf.transpose(1, 2).contiguous().view(1, H_kv * G, S, D_h).to(q.device)
    if not export_pagelse or page_lse_buf is None:
        return out_4d, None
    lm_bf16 = (page_lse_buf - lse_full_buf.unsqueeze(2)).amax(dim=3).to(torch.bfloat16)
    return out_4d, lm_bf16.float().amax(dim=0).to(q.device)


def flashdecode_gqa_bi_forward(
    q: torch.Tensor,               # [1, H_q, S, D_h] bf16
    k: torch.Tensor,               # [1, H_kv, T_cap, D_h] bf16 (T_cap % 64 == 0)
    v: torch.Tensor,               # [1, H_kv, T_cap, D_h] bf16
    q_pos: torch.Tensor,           # [S] int64/int32 causal query positions
    ws: BatchInvariantFlashDecodeWorkspace,
    export_pagelse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Execute strictly 0-bit `S=1 == S>1` batch-invariant FlashDecoding-GQA.

    Supports arbitrary non-power-of-2 `D_h` (e.g. `80, 96`), arbitrary `n_splits` (e.g. `3`),
    and MQA/GQA group sizes `G > 16` (e.g. `32`).

    Returns:
      - `out_4d`: `[1, H_q, S, D_h]` bf16 (`0` raw `uint16` flips between `S=1` and `S>1`)
      - `plse`: `[S, N_pages_pref]` fp32 max-pooled from BF16 `LSE_page - LSE_full`
        iff `export_pagelse=True`, else `None`.
    """
    T_cap = k.shape[2]
    assert T_cap % CANONICAL_ATTENTION_BLOCK_SIZE == 0, f"T_cap={T_cap} must be divisible by 64"
    S = int(q.shape[2])
    assert 1 <= S <= ws.S, f"Query length S={S} must satisfy 1 <= S <= ws.S ({ws.S})"
    if export_pagelse:
        assert ws.alloc_page_lse, "export_pagelse=True requires workspace initialized with alloc_page_lse=True"
    if not q.is_cuda or not HAS_TRITON:
        return _flashdecode_gqa_bi_cpu_ref(q, k, v, q_pos, ws, export_pagelse)

    H_kv, G, D_h = ws.H_kv, ws.G, ws.D_h
    n_pages_tot = T_cap // CANONICAL_ATTENTION_BLOCK_SIZE
    q_4d = q.view(H_kv, G, S, D_h).transpose(1, 2).contiguous()
    k_3d = k[0]
    v_3d = v[0]
    sm_scale = 1.0 / math.sqrt(D_h)

    # Write Stage-2 output directly into [1, H_q, S, D_h] via zero-copy strided [H_kv, S, G, D_h] view
    # (contiguous inner D_h stride == 1, eliminating a separate transpose-copy kernel per layer).
    out_4d = torch.empty((1, H_kv * G, S, D_h), dtype=torch.bfloat16, device=q.device)
    out_view = out_4d.view(H_kv, G, S, D_h).transpose(1, 2)

    _flashdecode_gqa_bi_stage1_kernel[(H_kv, ws.n_splits, S * ws.num_g_chunks)](
        q_4d, k_3d, v_3d, q_pos,
        ws.part_o, ws.part_lse, ws.page_lse,
        q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        ws.part_o.stride(0), ws.part_o.stride(1), ws.part_o.stride(2), ws.part_o.stride(3), ws.part_o.stride(4),
        ws.part_lse.stride(0), ws.part_lse.stride(1), ws.part_lse.stride(2), ws.part_lse.stride(3),
        ws.page_lse.stride(0), ws.page_lse.stride(1), ws.page_lse.stride(2), ws.page_lse.stride(3),
        sm_scale,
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
        num_warps=4,
    )

    _flashdecode_gqa_bi_stage2_kernel[(H_kv, S, G)](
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

    if not export_pagelse:
        return out_4d, None
    lm_bf16 = (ws.page_lse[:, :S] - ws.lse_full[:, :S].unsqueeze(2)).amax(dim=3).to(torch.bfloat16)
    return out_4d, lm_bf16.float().amax(dim=0)


__all__ = [
    "CANONICAL_ATTENTION_BLOCK_SIZE",
    "BatchInvariantFlashDecodeWorkspace",
    "flashdecode_gqa_bi_forward",
    "get_batch_invariant_attention_block_size",
]
