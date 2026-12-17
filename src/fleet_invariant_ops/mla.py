"""
Fleet-Invariant Absorbed Multi-Head Latent Attention (MLA) & Asymmetric Autograd (`mla.py`).

Implements Mechanism #3 ("Zero-Overhead KL = 0 MLA"):
  1. `mla_absorbed_forward(...)`:
     - Fleet-invariant absorbed DeepSeek-V2/V3 MLA forward (`q_nope, q_rope, c_kv, k_rope, w_uk, w_uv`).
     - Uses canonical `batch_invariant_bmm` for query/value latent absorptions and `.rn`-sealed
       absorbed latent MQA attention with fixed page size `BLOCK_N = 64` and coarse fixed
       `S_split = 2048` FP32 Split-KV + guarded canonical binary `(O_abs, LSE_abs)` tree merge.
     - Automatically dispatches to the CUDA C++ / PTX Hopper `wgmma` (`sm_90a`) & Blackwell
       `tcgen05` (`sm_100a`) backend (`_flash_mla_cuda`) when supported (`BF16`, `d_c in {128, 256, 512}`,
       `d_rope == 64`), falling back seamlessly to `.rn`-sealed Triton (and CPU reference) with
       **0-ULP bit-identical** `(O_abs, LSE_abs)`.
     - Occupancy-aware Split-KV vs. In-Kernel Fold dispatch:
         * **Path A — L2-resident FP32 Split-KV** whenever `N_SPLITS > 1` and leaf query tiles
           under-fill `2 * num_sms` (keeping `B = 1..16` decode saturated across all SMs), and
         * **Path B — Single-launch persistent in-kernel Horton-Strahler binary-tree fold** once
           leaf query tiles fill the GPU (`>= 2 * num_sms`, e.g. prefill) or `N_SPLITS == 1`.
       Because empty splits `(0.0, -1e30)` are a strict IEEE-754 identity for `_merge_split_pair_rn`,
       both paths and backends produce **bit-for-bit identical (`0` ULP flips)** `(O_abs, LSE_abs)`
       across batch sizes `B = 1..64`, `1`-token paged decode vs. full prefill, arbitrary KV cache
       capacity `T_cap`, and chip generations (`H100 sm_90a == B200 sm_100a`).
  2. `AsymmetricMLAFn` / `asymmetric_mla_attention(...)`:
     - Primal forward runs absorbed fleet-invariant MLA once (`KL = 0.0`, 0 bit flips vs.
       paged decode) storing **0 bytes of `(O, LSE)` cache** by default.
     - Backward uncompresses `(Q_unc, K_unc, V_unc)` via unconstrained cuBLAS GEMMs and
       differentiates native `F.scaled_dot_product_attention` so `(O_unc, LSE_unc, V_unc)`
       are mutually consistent inside cuDNN/FlashAttention backward (preserving exact
       `V_{j*} - O_unc -> 0` cancellation on saturated BOS-sink / induction heads at all
       temperatures while eliminating the 520 MiB `(O, LSE)` cache). Inside
       `torch.utils.checkpoint`, checkpoint recompute executes the uncompressed 1F forward
       once and hands its autograd graph directly to backward (2F only -> 4F total, 0 MiB cache).
  3. `MLAPrimalCacheTape`, `MoETopKReplayTape`, and `asymmetric_linear`:
     - `MoETopKReplayTape` uses canonical `(score, -index)` tie-breaking and stores primal
       discrete routing assignments in compact `uint8` (`8 B/tok/layer` for `E <= 256, top_k = 8`)
       or `uint16` (`E > 256`) inside `torch.no_grad()`, preventing
       `torch.utils.checkpoint(..., use_reentrant=False)` `CheckpointError` crashes and
       piecewise-discrete adjoint discontinuities when upstream ops recompute unconstrained.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections import deque

import torch
import torch.nn.functional as F

from ._flash_mla_cuda import _tile_geometry as _cuda_tile_geometry
from ._flash_mla_cuda import (
    can_use_flash_mla_cuda,
    flash_mla_latent_attention_cuda,
    load_flash_mla_extension,
)
from ._prim_rn import HAS_TRITON, _next_pow2
from ._runtime_cache import (
    PinnedHostOffloadPool,
    get_dummy_f32,
    get_q_pos_int32_slice,
    get_stream_f32_workspace,
    resolve_cuda_dev_idx,
)
from ._runtime_cache import bfly_row_sum_64 as _bfly_row_sum_64
from ._runtime_cache import select_dc_chunking as _select_dc_chunking
from .asymmetric_general import (
    DeterministicControlTape,
    _canonical_topk_by_index,
    asymmetric_linear,
    asymmetric_log_softmax,
)
from .gemm import _get_dev_meta, _is_stream_capturing
from .ops import batch_invariant_bmm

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

CANONICAL_MLA_PAGE_SIZE: int = 64
CANONICAL_MLA_SPLIT_SIZE: int = 2048
_MAX_TREE_SPLITS: int = 64  # Up to 64 * 2048 = 131,072 KV tokens

# Stream-keyed grow-only scratchpads (no shape-keyed HBM leaks)
_PERSISTENT_STACK_STREAM_WS: dict[tuple[int, int], torch.Tensor] = {}
_SPLITKV_STREAM_WS: dict[tuple[int, int], torch.Tensor] = {}


def _select_block_h(num_heads: int, d_c: int) -> int:
    """Select canonical head tile size depending strictly on model `(H, d_c)` (never `B`, `S_q`, or `S_kv`).

    For `d_c > 256` (e.g. DeepSeek-V3 `d_c = 512`), `BLOCK_H = 32` avoids Blackwell `tcgen05`
    TMEM overflow (`672 > 512` cols when `BLOCK_H = 64` holds `4x128` FP32 accumulators + `QK^T`),
    halves per-CTA L2 Horton-Strahler stack footprint (`8.25 MiB/level` on H100), and executes
    the exact same warp-level `mma.sync.m16n8k16` atom across Hopper (`sm_90`) and Blackwell (`sm_100a`).
    """
    if num_heads >= 64 and d_c <= 256:
        return 64
    if num_heads >= 32:
        return 32
    return 16


def _get_persistent_stack(
    dev: torch.device,
    num_ctas: int,
    max_levels: int,
    block_h: int,
    d_c_padded: int,
    *,
    capturing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_o = num_ctas * max_levels * block_h * d_c_padded
    n_l = num_ctas * max_levels * block_h
    flat = get_stream_f32_workspace(_PERSISTENT_STACK_STREAM_WS, dev, n_o + n_l, capturing=capturing)
    stack_o = flat[:n_o].view(num_ctas, max_levels, block_h, d_c_padded)
    stack_lse = flat[n_o : n_o + n_l].view(num_ctas, max_levels, block_h)
    return stack_o, stack_lse


def _get_splitkv_workspace(
    dev: torch.device,
    bs_q: int,
    n_splits: int,
    num_heads: int,
    d_c: int,
    *,
    capturing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_o = bs_q * n_splits * num_heads * d_c
    n_l = bs_q * n_splits * num_heads
    flat = get_stream_f32_workspace(_SPLITKV_STREAM_WS, dev, n_o + n_l, capturing=capturing)
    part_o = flat[:n_o].view(bs_q, n_splits, num_heads, d_c)
    part_lse = flat[n_o : n_o + n_l].view(bs_q, n_splits, num_heads)
    return part_o, part_lse


# ==============================================================================
# 1. Exact IEEE-754 Guarded Pairwise Binary-Tree Merge & Triton MLA Kernels
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _merge_lse_weights_rn(lse_a, lse_b):
        """Compute exact guarded pairwise merge weights `(lse_out, wa_n, wb_n, both, va, vb)`."""
        va = lse_a > -1.0e20
        vb = lse_b > -1.0e20
        both = va & vb
        m = tl.maximum(lse_a, lse_b)
        wa = tl.where(both, _exp_f32(_fsub_rn(lse_a, m)), 0.0)
        wb = tl.where(both, _exp_f32(_fsub_rn(lse_b, m)), 0.0)
        w_sum = _fadd_rn(wa, wb)
        w_sum_safe = tl.maximum(w_sum, 1.0e-30)
        lse_both = _fadd_rn(m, _log_f32(w_sum_safe))
        wa_n = _fdiv_rn(wa, w_sum_safe)
        wb_n = _fdiv_rn(wb, w_sum_safe)
        lse_out = tl.where(both, lse_both, tl.where(va, lse_a, tl.where(vb, lse_b, -1.0e30)))
        return lse_out, wa_n, wb_n, both, va, vb

    @triton.jit
    def _blend_o_rn(o_a, o_b, wa_n, wb_n, both, va, vb):
        o_both = _fadd_rn(_fmul_rn(o_a, wa_n[:, None]), _fmul_rn(o_b, wb_n[:, None]))
        return tl.where(
            both[:, None],
            o_both,
            tl.where(va[:, None], o_a, tl.where(vb[:, None], o_b, 0.0)),
        )

    @triton.jit
    def _merge_split_pair_rn_1d(o_a, lse_a, o_b, lse_b):
        """
        Guarded `.rn` pairwise merge for Stage-2 `[..., D]` outputs and `[...]` LSEs.

        Empty leaves `(0.0, -1e30)` act as a strict 0-ULP IEEE-754 identity element:
        `merge(A, EMPTY) === A` and `merge(EMPTY, B) === B`.
        """
        lse_out, wa_n, wb_n, both, va, vb = _merge_lse_weights_rn(lse_a, lse_b)
        return _blend_o_rn(o_a, o_b, wa_n, wb_n, both, va, vb), lse_out

    @triton.jit
    def _merge_from_stack_level(
        sl_cta_base,
        so_cta_base,
        lvl_i64,
        s_sl_lvl,
        s_sl_h,
        s_so_lvl,
        s_so_h,
        s_so_d,
        h_local_64,
        d_chunk_offs_64,
        r0,
        r1,
        r2,
        r3,
        r_lse,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
    ):
        l_lse = tl.load(sl_cta_base + lvl_i64 * s_sl_lvl + h_local_64 * s_sl_h)
        new_lse, wa_n, wb_n, both, va, vb = _merge_lse_weights_rn(l_lse, r_lse)
        so_lvl = so_cta_base + lvl_i64 * s_so_lvl
        l0 = tl.load(so_lvl + h_local_64[:, None] * s_so_h + d_chunk_offs_64[None, :] * s_so_d)
        r0 = _blend_o_rn(l0, r0, wa_n, wb_n, both, va, vb)
        if N_CHUNKS >= 2:
            d1_o = d_chunk_offs_64 + BLOCK_DC
            l1 = tl.load(so_lvl + h_local_64[:, None] * s_so_h + d1_o[None, :] * s_so_d)
            r1 = _blend_o_rn(l1, r1, wa_n, wb_n, both, va, vb)
        if N_CHUNKS >= 4:
            d2_o = d_chunk_offs_64 + 2 * BLOCK_DC
            d3_o = d_chunk_offs_64 + 3 * BLOCK_DC
            l2 = tl.load(so_lvl + h_local_64[:, None] * s_so_h + d2_o[None, :] * s_so_d)
            l3 = tl.load(so_lvl + h_local_64[:, None] * s_so_h + d3_o[None, :] * s_so_d)
            r2 = _blend_o_rn(l2, r2, wa_n, wb_n, both, va, vb)
            r3 = _blend_o_rn(l3, r3, wa_n, wb_n, both, va, vb)
        return r0, r1, r2, r3, new_lse

    @triton.jit
    def _mla_run_single_split(
        q_abs_base,       # pointer to [H, D_C] for (b, s_q)
        q_rope_tile,      # [BLOCK_H, BLOCK_DR] already loaded
        c_kv_base,        # pointer to [S_kv, D_C] for batch b
        k_rope_base,      # pointer to [S_kv, D_ROPE] for batch b
        stride_qh, stride_qd,
        stride_ct, stride_cd,
        stride_kt, stride_kd,
        h_offs_64, h_mask,
        d_chunk_offs_64,
        dr_offs_64, dr_mask,
        n_offs, n_offs_64,
        q_pos,
        sm_scale,
        S_KV,
        p_start, p_end_eff,
        D_C: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        EVICT_KV: tl.constexpr,
    ):
        """
        Execute one `S_split` split (`p_start .. p_end_eff - 1`) in canonical `BLOCK_N = 64` pages.

        Shared verbatim by both the parallel Split-KV kernel (Path A) and the persistent in-kernel
        Horton-Strahler fold kernel (Path B), guaranteeing 0-ULP leaf identity.
        """
        m_i = tl.full([BLOCK_H], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

        acc0 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)

        # Precompute per-chunk masks and query pointers (loaded from L1 inside loop to avoid RF spill)
        d0_mask = d_chunk_offs_64 < D_C
        q0_ptrs = q_abs_base + h_offs_64[:, None] * stride_qh + d_chunk_offs_64[None, :] * stride_qd
        q0_mask = h_mask[:, None] & d0_mask[None, :]

        if N_CHUNKS >= 2:
            d1_offs = d_chunk_offs_64 + BLOCK_DC
            d1_mask = d1_offs < D_C
            q1_ptrs = q_abs_base + h_offs_64[:, None] * stride_qh + d1_offs[None, :] * stride_qd
            q1_mask = h_mask[:, None] & d1_mask[None, :]
        if N_CHUNKS >= 4:
            d2_offs = d_chunk_offs_64 + 2 * BLOCK_DC
            d2_mask = d2_offs < D_C
            q2_ptrs = q_abs_base + h_offs_64[:, None] * stride_qh + d2_offs[None, :] * stride_qd
            q2_mask = h_mask[:, None] & d2_mask[None, :]
            d3_offs = d_chunk_offs_64 + 3 * BLOCK_DC
            d3_mask = d3_offs < D_C
            q3_ptrs = q_abs_base + h_offs_64[:, None] * stride_qh + d3_offs[None, :] * stride_qd
            q3_mask = h_mask[:, None] & d3_mask[None, :]

        # Hoist q_abs chunks outside the KV page loop (avoids Triton multi-staging q in SMEM
        # which exceeds 227 KiB on Blackwell when N_CHUNKS == 4, and eliminates redundant q loads).
        q0_reg = tl.load(q0_ptrs, mask=q0_mask, other=0.0)
        if N_CHUNKS >= 2:
            q1_reg = tl.load(q1_ptrs, mask=q1_mask, other=0.0)
        if N_CHUNKS >= 4:
            q2_reg = tl.load(q2_ptrs, mask=q2_mask, other=0.0)
            q3_reg = tl.load(q3_ptrs, mask=q3_mask, other=0.0)

        z64 = tl.zeros((), dtype=tl.int64)
        for p in range(p_start, p_end_eff):
            t0 = p * BLOCK_N
            k_pos = t0 + n_offs
            k_pos_64 = (t0 + z64) + n_offs_64
            in_bounds = k_pos < S_KV
            if IS_CAUSAL:
                causal = (k_pos[None, :] <= q_pos) & in_bounds[None, :] & h_mask[:, None]
            else:
                causal = in_bounds[None, :] & h_mask[:, None]

            c0_ptrs = c_kv_base + k_pos_64[:, None] * stride_ct + d_chunk_offs_64[None, :] * stride_cd
            c0_mask = in_bounds[:, None] & d0_mask[None, :]
            if EVICT_KV:
                c0 = tl.load(c0_ptrs, mask=c0_mask, other=0.0, eviction_policy="evict_first")
            else:
                c0 = tl.load(c0_ptrs, mask=c0_mask, other=0.0)

            qk_nope = tl.dot(q0_reg, tl.trans(c0))
            if N_CHUNKS >= 2:
                c1_ptrs = c_kv_base + k_pos_64[:, None] * stride_ct + d1_offs[None, :] * stride_cd
                c1_mask = in_bounds[:, None] & d1_mask[None, :]
                if EVICT_KV:
                    c1 = tl.load(c1_ptrs, mask=c1_mask, other=0.0, eviction_policy="evict_first")
                else:
                    c1 = tl.load(c1_ptrs, mask=c1_mask, other=0.0)
                qk_nope = _fadd_rn(qk_nope, tl.dot(q1_reg, tl.trans(c1)))
            if N_CHUNKS >= 4:
                c2_ptrs = c_kv_base + k_pos_64[:, None] * stride_ct + d2_offs[None, :] * stride_cd
                c2_mask = in_bounds[:, None] & d2_mask[None, :]
                if EVICT_KV:
                    c2 = tl.load(c2_ptrs, mask=c2_mask, other=0.0, eviction_policy="evict_first")
                else:
                    c2 = tl.load(c2_ptrs, mask=c2_mask, other=0.0)
                qk_nope = _fadd_rn(qk_nope, tl.dot(q2_reg, tl.trans(c2)))

                c3_ptrs = c_kv_base + k_pos_64[:, None] * stride_ct + d3_offs[None, :] * stride_cd
                c3_mask = in_bounds[:, None] & d3_mask[None, :]
                if EVICT_KV:
                    c3 = tl.load(c3_ptrs, mask=c3_mask, other=0.0, eviction_policy="evict_first")
                else:
                    c3 = tl.load(c3_ptrs, mask=c3_mask, other=0.0)
                qk_nope = _fadd_rn(qk_nope, tl.dot(q3_reg, tl.trans(c3)))

            kr_ptrs = k_rope_base + k_pos_64[:, None] * stride_kt + dr_offs_64[None, :] * stride_kd
            kr_mask = in_bounds[:, None] & dr_mask[None, :]
            if EVICT_KV:
                kr = tl.load(kr_ptrs, mask=kr_mask, other=0.0, eviction_policy="evict_first")
            else:
                kr = tl.load(kr_ptrs, mask=kr_mask, other=0.0)

            qk_rope = tl.dot(q_rope_tile, tl.trans(kr))
            qk = _fmul_rn(_fadd_rn(qk_nope, qk_rope), sm_scale)
            qk = tl.where(causal, qk, -1.0e30)

            m_p = tl.max(qk, axis=1)
            p_valid = m_p > -1.0e20
            m_p_safe = tl.where(p_valid, m_p, 0.0)
            p_exp = tl.where(causal, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
            l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_H, BLOCK_N)

            m_new = tl.maximum(m_i, m_p)
            alpha = tl.where(m_new > -1.0e20, _exp_f32(_fsub_rn(m_i, m_new)), 0.0)
            beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p, m_new)), 0.0)
            l_i = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
            p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q_rope_tile.dtype)

            acc0 = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), tl.dot(p_scaled, c0))
            if N_CHUNKS >= 2:
                acc1 = _fadd_rn(_fmul_rn(acc1, alpha[:, None]), tl.dot(p_scaled, c1))
            if N_CHUNKS >= 4:
                acc2 = _fadd_rn(_fmul_rn(acc2, alpha[:, None]), tl.dot(p_scaled, c2))
                acc3 = _fadd_rn(_fmul_rn(acc3, alpha[:, None]), tl.dot(p_scaled, c3))
            m_i = m_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
        lse_sp = tl.where(
            has_any,
            _fadd_rn(m_i, _log_f32(tl.maximum(l_i, 1.0e-30))),
            -1.0e30,
        )
        o0 = _fmul_rn(acc0, inv_l[:, None])
        o1 = _fmul_rn(acc1, inv_l[:, None]) if N_CHUNKS >= 2 else acc1
        o2 = _fmul_rn(acc2, inv_l[:, None]) if N_CHUNKS >= 4 else acc2
        o3 = _fmul_rn(acc3, inv_l[:, None]) if N_CHUNKS >= 4 else acc3
        return o0, o1, o2, o3, lse_sp

    @triton.jit
    def _mla_splitkv_stage1_kernel(
        Q_abs_ptr,        # [B, S_q, H, D_C]
        Q_rope_ptr,       # [B, S_q, H, D_ROPE]
        C_kv_ptr,         # [B, S_kv, D_C]
        K_rope_ptr,       # [B, S_kv, D_ROPE]
        Q_pos_ptr,        # [S_q] int32/int64
        Part_O_ptr,       # [B*S_q, N_SPLITS, H, D_C] fp32
        Part_LSE_ptr,     # [B*S_q, N_SPLITS, H] fp32
        stride_qb, stride_qs, stride_qh, stride_qd,
        stride_qrb, stride_qrs, stride_qrh, stride_qrd,
        stride_cb, stride_ct, stride_cd,
        stride_kb, stride_kt, stride_kd,
        stride_po_bs, stride_po_sp, stride_po_h, stride_po_d,
        stride_pl_bs, stride_pl_sp, stride_pl_h,
        sm_scale,
        S_Q, S_KV,
        PAGES_PER_SPLIT: tl.constexpr,
        N_PAGES_TOT: tl.constexpr,
        H_LEN: tl.constexpr,
        D_C: tl.constexpr,
        D_ROPE: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
        BLOCK_DR: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        EVICT_KV: tl.constexpr,
    ):
        """Path A Stage 1: L2-resident FP32 coarse `S_split = 2048` Split-KV leaf kernel."""
        z64 = tl.zeros((), dtype=tl.int64)
        bs_idx = tl.program_id(0)
        sp_idx = tl.program_id(1)
        h_chunk = tl.program_id(2)

        b_idx = bs_idx // S_Q
        s_idx = bs_idx % S_Q
        bs_i64 = bs_idx.to(tl.int64)
        b_i64 = b_idx.to(tl.int64)
        s_i64 = s_idx.to(tl.int64)
        sp_i64 = sp_idx.to(tl.int64)

        p_start = tl.minimum(sp_idx * PAGES_PER_SPLIT, N_PAGES_TOT)
        p_end = tl.minimum(p_start + PAGES_PER_SPLIT, N_PAGES_TOT)

        h_offs = h_chunk * BLOCK_H + tl.arange(0, BLOCK_H)
        h_offs_64 = h_offs.to(tl.int64)
        h_mask = h_offs < H_LEN
        d_chunk_offs_64 = tl.arange(0, BLOCK_DC).to(tl.int64)
        dr_offs_64 = tl.arange(0, BLOCK_DR).to(tl.int64)
        dr_mask = dr_offs_64 < D_ROPE
        n_offs = tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)

        q_pos = tl.load(Q_pos_ptr + s_i64).to(tl.int32)
        if IS_CAUSAL:
            max_page = tl.maximum((q_pos // BLOCK_N) + 1, 0)
            p_end_eff = tl.minimum(p_end, max_page)
        else:
            p_end_eff = p_end

        q_abs_base = Q_abs_ptr + b_i64 * (stride_qb + z64) + s_i64 * (stride_qs + z64)
        q_rope_base = Q_rope_ptr + b_i64 * (stride_qrb + z64) + s_i64 * (stride_qrs + z64)
        c_kv_base = C_kv_ptr + b_i64 * (stride_cb + z64)
        k_rope_base = K_rope_ptr + b_i64 * (stride_kb + z64)

        qr_ptrs = q_rope_base + h_offs_64[:, None] * (stride_qrh + z64) + dr_offs_64[None, :] * (stride_qrd + z64)
        q_rope_tile = tl.load(qr_ptrs, mask=h_mask[:, None] & dr_mask[None, :], other=0.0)

        o0, o1, o2, o3, lse_sp = _mla_run_single_split(
            q_abs_base, q_rope_tile, c_kv_base, k_rope_base,
            stride_qh + z64, stride_qd + z64,
            stride_ct + z64, stride_cd + z64,
            stride_kt + z64, stride_kd + z64,
            h_offs_64, h_mask, d_chunk_offs_64, dr_offs_64, dr_mask,
            n_offs, n_offs_64, q_pos, sm_scale, S_KV,
            p_start, p_end_eff,
            D_C=D_C, N_CHUNKS=N_CHUNKS, BLOCK_DC=BLOCK_DC,
            BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
            IS_CAUSAL=IS_CAUSAL, EVICT_KV=EVICT_KV,
        )

        po_base = Part_O_ptr + bs_i64 * (stride_po_bs + z64) + sp_i64 * (stride_po_sp + z64)
        s_poh = stride_po_h + z64
        s_pod = stride_po_d + z64
        tl.store(
            po_base + h_offs_64[:, None] * s_poh + d_chunk_offs_64[None, :] * s_pod,
            o0,
            mask=h_mask[:, None] & (d_chunk_offs_64[None, :] < D_C),
        )
        if N_CHUNKS >= 2:
            d1_offs = d_chunk_offs_64 + BLOCK_DC
            tl.store(
                po_base + h_offs_64[:, None] * s_poh + d1_offs[None, :] * s_pod,
                o1,
                mask=h_mask[:, None] & (d1_offs[None, :] < D_C),
            )
        if N_CHUNKS >= 4:
            d2_offs = d_chunk_offs_64 + 2 * BLOCK_DC
            d3_offs = d_chunk_offs_64 + 3 * BLOCK_DC
            tl.store(
                po_base + h_offs_64[:, None] * s_poh + d2_offs[None, :] * s_pod,
                o2,
                mask=h_mask[:, None] & (d2_offs[None, :] < D_C),
            )
            tl.store(
                po_base + h_offs_64[:, None] * s_poh + d3_offs[None, :] * s_pod,
                o3,
                mask=h_mask[:, None] & (d3_offs[None, :] < D_C),
            )

        pl_ptrs = (
            Part_LSE_ptr
            + bs_i64 * (stride_pl_bs + z64)
            + sp_i64 * (stride_pl_sp + z64)
            + h_offs_64 * (stride_pl_h + z64)
        )
        tl.store(pl_ptrs, lse_sp, mask=h_mask)

    @triton.jit
    def _mla_splitkv_stage2_tree_kernel(
        Part_O_ptr,       # [B*S_q, N_SPLITS, H, D_C] fp32
        Part_LSE_ptr,     # [B*S_q, N_SPLITS, H] fp32
        Out_lat_ptr,      # [B, S_q, H, D_C] bf16/fp16/fp32
        LSE_out_ptr,      # [B, H, S_q] fp32
        stride_po_bs, stride_po_sp, stride_po_h, stride_po_d,
        stride_pl_bs, stride_pl_sp, stride_pl_h,
        stride_ob, stride_os, stride_oh, stride_od,
        stride_lb, stride_lh, stride_ls,
        S_Q,
        N_SPLITS: tl.constexpr,
        BLOCK_SP: tl.constexpr,
        D_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Path A Stage 2: Exact vectorized pairwise binary-tree merge over FP32 Split-KV leaves."""
        z64 = tl.zeros((), dtype=tl.int64)
        bs_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        d_chunk = tl.program_id(2)

        b_idx = bs_idx // S_Q
        s_idx = bs_idx % S_Q
        bs_i64 = bs_idx.to(tl.int64)
        b_i64 = b_idx.to(tl.int64)
        s_i64 = s_idx.to(tl.int64)
        h_i64 = h_idx.to(tl.int64)

        sp_offs = tl.arange(0, BLOCK_SP).to(tl.int64)
        sp_mask = sp_offs < N_SPLITS
        d_offs = (d_chunk * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        d_mask = d_offs < D_C

        lse_cur = tl.load(
            Part_LSE_ptr
            + bs_i64 * (stride_pl_bs + z64)
            + sp_offs * (stride_pl_sp + z64)
            + h_i64 * (stride_pl_h + z64),
            mask=sp_mask,
            other=-1.0e30,
        )
        o_cur = tl.load(
            Part_O_ptr
            + bs_i64 * (stride_po_bs + z64)
            + sp_offs[:, None] * (stride_po_sp + z64)
            + h_i64 * (stride_po_h + z64)
            + d_offs[None, :] * (stride_po_d + z64),
            mask=sp_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        if BLOCK_SP >= 64:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [32, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [32, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)
        if BLOCK_SP >= 32:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [16, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [16, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)
        if BLOCK_SP >= 16:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [8, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [8, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)
        if BLOCK_SP >= 8:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [4, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [4, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)
        if BLOCK_SP >= 4:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [2, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [2, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)
        if BLOCK_SP >= 2:
            o_a, o_b = tl.split(tl.permute(tl.reshape(o_cur, [1, 2, BLOCK_D]), (0, 2, 1)))
            la, lb = tl.split(tl.reshape(lse_cur, [1, 2]))
            o_cur, lse_cur = _merge_split_pair_rn_1d(o_a, la, o_b, lb)

        o_1d = tl.reshape(o_cur, [BLOCK_D])
        lse_scalar = tl.sum(lse_cur, axis=0)

        out_ptrs = (
            Out_lat_ptr
            + b_i64 * (stride_ob + z64)
            + s_i64 * (stride_os + z64)
            + h_i64 * (stride_oh + z64)
            + d_offs * (stride_od + z64)
        )
        tl.store(out_ptrs, o_1d.to(Out_lat_ptr.dtype.element_ty), mask=d_mask)
        if d_chunk == 0:
            tl.store(
                LSE_out_ptr
                + b_i64 * (stride_lb + z64)
                + h_i64 * (stride_lh + z64)
                + s_i64 * (stride_ls + z64),
                lse_scalar,
            )

    @triton.jit
    def _mla_persistent_inkernel_fold_kernel(
        Q_abs_ptr,        # [B, S_q, H, D_C]
        Q_rope_ptr,       # [B, S_q, H, D_ROPE]
        C_kv_ptr,         # [B, S_kv, D_C]
        K_rope_ptr,       # [B, S_kv, D_ROPE]
        Q_pos_ptr,        # [S_q] int32/int64
        Out_lat_ptr,      # [B, S_q, H, D_C] bf16/fp16/fp32
        LSE_out_ptr,      # [B, H, S_q] fp32
        Stack_O_ptr,      # [NUM_CTAS, MAX_LEVELS, BLOCK_H, D_C_PAD] fp32 (L2-resident!)
        Stack_LSE_ptr,    # [NUM_CTAS, MAX_LEVELS, BLOCK_H] fp32
        stride_qb, stride_qs, stride_qh, stride_qd,
        stride_qrb, stride_qrs, stride_qrh, stride_qrd,
        stride_cb, stride_ct, stride_cd,
        stride_kb, stride_kt, stride_kd,
        stride_ob, stride_os, stride_oh, stride_od,
        stride_lb, stride_lh, stride_ls,
        stride_so_cta, stride_so_lvl, stride_so_h, stride_so_d,
        stride_sl_cta, stride_sl_lvl, stride_sl_h,
        sm_scale,
        B_LEN, S_Q, S_KV,
        NUM_CTAS,
        PAGES_PER_SPLIT: tl.constexpr,
        N_PAGES_TOT: tl.constexpr,
        N_SPLITS: tl.constexpr,
        MAX_LEVELS: tl.constexpr,
        H_LEN: tl.constexpr,
        NUM_H_CHUNKS: tl.constexpr,
        D_C: tl.constexpr,
        D_ROPE: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
        BLOCK_DR: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        EVICT_KV: tl.constexpr,
    ):
        """
        Path B: Single-launch persistent kernel with in-kernel Horton-Strahler binary-tree fold.

        Each CTA owns a private `[MAX_LEVELS, BLOCK_H, D_C]` FP32 L2 stack slot and processes
        query tiles round-robin across `(b, s_q, h_chunk)` for automatic causal load balancing.
        Produces 0-ULP bit-identical `(Out_lat, LSE_out)` to Path A (Split-KV + Stage-2 tree merge).
        """
        z64 = tl.zeros((), dtype=tl.int64)
        cta_id = tl.program_id(0)
        cta_i64 = cta_id.to(tl.int64)

        total_tasks = B_LEN * S_Q * NUM_H_CHUNKS
        d_chunk_offs_64 = tl.arange(0, BLOCK_DC).to(tl.int64)
        dr_offs_64 = tl.arange(0, BLOCK_DR).to(tl.int64)
        dr_mask = dr_offs_64 < D_ROPE
        n_offs = tl.arange(0, BLOCK_N)
        n_offs_64 = n_offs.to(tl.int64)

        so_cta_base = Stack_O_ptr + cta_i64 * (stride_so_cta + z64)
        sl_cta_base = Stack_LSE_ptr + cta_i64 * (stride_sl_cta + z64)
        s_so_lvl = stride_so_lvl + z64
        s_so_h = stride_so_h + z64
        s_so_d = stride_so_d + z64
        s_sl_lvl = stride_sl_lvl + z64
        s_sl_h = stride_sl_h + z64
        h_local_64 = tl.arange(0, BLOCK_H).to(tl.int64)

        task = cta_id
        while task < total_tasks:
            h_chunk = task % NUM_H_CHUNKS
            bs_idx = task // NUM_H_CHUNKS
            b_idx = bs_idx // S_Q
            s_idx = bs_idx % S_Q

            b_i64 = b_idx.to(tl.int64)
            s_i64 = s_idx.to(tl.int64)
            h_offs = h_chunk * BLOCK_H + tl.arange(0, BLOCK_H)
            h_offs_64 = h_offs.to(tl.int64)
            h_mask = h_offs < H_LEN

            q_pos = tl.load(Q_pos_ptr + s_i64).to(tl.int32)
            if IS_CAUSAL:
                max_page = tl.maximum((q_pos // BLOCK_N) + 1, 0)
                active_pages = tl.minimum(max_page, N_PAGES_TOT)
                n_active_splits = (active_pages + PAGES_PER_SPLIT - 1) // PAGES_PER_SPLIT
                n_active_splits = tl.maximum(n_active_splits, 1)
            else:
                active_pages = N_PAGES_TOT
                n_active_splits = N_SPLITS

            q_abs_base = Q_abs_ptr + b_i64 * (stride_qb + z64) + s_i64 * (stride_qs + z64)
            q_rope_base = Q_rope_ptr + b_i64 * (stride_qrb + z64) + s_i64 * (stride_qrs + z64)
            c_kv_base = C_kv_ptr + b_i64 * (stride_cb + z64)
            k_rope_base = K_rope_ptr + b_i64 * (stride_kb + z64)

            qr_ptrs = q_rope_base + h_offs_64[:, None] * (stride_qrh + z64) + dr_offs_64[None, :] * (stride_qrd + z64)
            q_rope_tile = tl.load(qr_ptrs, mask=h_mask[:, None] & dr_mask[None, :], other=0.0)

            if N_SPLITS == 1:
                o0, o1, o2, o3, lse_final = _mla_run_single_split(
                    q_abs_base, q_rope_tile, c_kv_base, k_rope_base,
                    stride_qh + z64, stride_qd + z64,
                    stride_ct + z64, stride_cd + z64,
                    stride_kt + z64, stride_kd + z64,
                    h_offs_64, h_mask, d_chunk_offs_64, dr_offs_64, dr_mask,
                    n_offs, n_offs_64, q_pos, sm_scale, S_KV,
                    0, active_pages,
                    D_C=D_C, N_CHUNKS=N_CHUNKS, BLOCK_DC=BLOCK_DC,
                    BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
                    IS_CAUSAL=IS_CAUSAL, EVICT_KV=EVICT_KV,
                )
            else:
                # Horton-Strahler binary-tree stack (clean Triton SSA pre-initialization)
                o0 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
                o1 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
                o2 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
                o3 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
                lse_final = tl.full([BLOCK_H], -1.0e30, dtype=tl.float32)
                occ_mask = tl.zeros((), dtype=tl.int32)

                for sp in range(n_active_splits):
                    p_start = sp * PAGES_PER_SPLIT
                    p_end_eff = tl.minimum(p_start + PAGES_PER_SPLIT, active_pages)
                    cur0, cur1, cur2, cur3, cur_lse = _mla_run_single_split(
                        q_abs_base, q_rope_tile, c_kv_base, k_rope_base,
                        stride_qh + z64, stride_qd + z64,
                        stride_ct + z64, stride_cd + z64,
                        stride_kt + z64, stride_kd + z64,
                        h_offs_64, h_mask, d_chunk_offs_64, dr_offs_64, dr_mask,
                        n_offs, n_offs_64, q_pos, sm_scale, S_KV,
                        p_start, p_end_eff,
                        D_C=D_C, N_CHUNKS=N_CHUNKS, BLOCK_DC=BLOCK_DC,
                        BLOCK_H=BLOCK_H, BLOCK_N=BLOCK_N,
                        IS_CAUSAL=IS_CAUSAL, EVICT_KV=EVICT_KV,
                    )

                    # Carry-propagate merges up the binary tree whenever bit `lvl` of `sp` is 1
                    lvl = tl.zeros((), dtype=tl.int32)
                    while ((sp >> lvl) & 1) == 1:
                        cur0, cur1, cur2, cur3, cur_lse = _merge_from_stack_level(
                            sl_cta_base, so_cta_base, lvl + z64,
                            s_sl_lvl, s_sl_h, s_so_lvl, s_so_h, s_so_d,
                            h_local_64, d_chunk_offs_64,
                            cur0, cur1, cur2, cur3, cur_lse,
                            N_CHUNKS=N_CHUNKS, BLOCK_DC=BLOCK_DC,
                        )
                        occ_mask = occ_mask & (~(1 << lvl))
                        lvl = lvl + 1

                    # Store merged subtree to `stack[lvl]`, or keep final split in registers for drain
                    if sp + 1 < n_active_splits:
                        lvl_i64 = lvl + z64
                        tl.store(sl_cta_base + lvl_i64 * s_sl_lvl + h_local_64 * s_sl_h, cur_lse)
                        so_lvl = so_cta_base + lvl_i64 * s_so_lvl
                        tl.store(so_lvl + h_local_64[:, None] * s_so_h + d_chunk_offs_64[None, :] * s_so_d, cur0)
                        if N_CHUNKS >= 2:
                            d1_o = d_chunk_offs_64 + BLOCK_DC
                            tl.store(so_lvl + h_local_64[:, None] * s_so_h + d1_o[None, :] * s_so_d, cur1)
                        if N_CHUNKS >= 4:
                            d2_o = d_chunk_offs_64 + 2 * BLOCK_DC
                            d3_o = d_chunk_offs_64 + 3 * BLOCK_DC
                            tl.store(so_lvl + h_local_64[:, None] * s_so_h + d2_o[None, :] * s_so_d, cur2)
                            tl.store(so_lvl + h_local_64[:, None] * s_so_h + d3_o[None, :] * s_so_d, cur3)
                        occ_mask = occ_mask | (1 << lvl)
                    else:
                        o0 = cur0
                        o1 = cur1
                        o2 = cur2
                        o3 = cur3
                        lse_final = cur_lse

                # Drain remaining higher stack levels in ascending order (strict binary-tree equivalence)
                for drain_lvl in range(MAX_LEVELS):
                    if ((occ_mask >> drain_lvl) & 1) == 1:
                        o0, o1, o2, o3, lse_final = _merge_from_stack_level(
                            sl_cta_base, so_cta_base, drain_lvl + z64,
                            s_sl_lvl, s_sl_h, s_so_lvl, s_so_h, s_so_d,
                            h_local_64, d_chunk_offs_64,
                            o0, o1, o2, o3, lse_final,
                            N_CHUNKS=N_CHUNKS, BLOCK_DC=BLOCK_DC,
                        )

            # Write final latent output [B, S_q, H, D_C] and LSE [B, H, S_q]
            out_base = Out_lat_ptr + b_i64 * (stride_ob + z64) + s_i64 * (stride_os + z64)
            s_oh = stride_oh + z64
            s_od = stride_od + z64
            out_ty = Out_lat_ptr.dtype.element_ty
            tl.store(
                out_base + h_offs_64[:, None] * s_oh + d_chunk_offs_64[None, :] * s_od,
                o0.to(out_ty),
                mask=h_mask[:, None] & (d_chunk_offs_64[None, :] < D_C),
            )
            if N_CHUNKS >= 2:
                d1_o = d_chunk_offs_64 + BLOCK_DC
                tl.store(
                    out_base + h_offs_64[:, None] * s_oh + d1_o[None, :] * s_od,
                    o1.to(out_ty),
                    mask=h_mask[:, None] & (d1_o[None, :] < D_C),
                )
            if N_CHUNKS >= 4:
                d2_o = d_chunk_offs_64 + 2 * BLOCK_DC
                d3_o = d_chunk_offs_64 + 3 * BLOCK_DC
                tl.store(
                    out_base + h_offs_64[:, None] * s_oh + d2_o[None, :] * s_od,
                    o2.to(out_ty),
                    mask=h_mask[:, None] & (d2_o[None, :] < D_C),
                )
                tl.store(
                    out_base + h_offs_64[:, None] * s_oh + d3_o[None, :] * s_od,
                    o3.to(out_ty),
                    mask=h_mask[:, None] & (d3_o[None, :] < D_C),
                )

            tl.store(
                LSE_out_ptr
                + b_i64 * (stride_lb + z64)
                + h_offs_64 * (stride_lh + z64)
                + s_i64 * (stride_ls + z64),
                lse_final,
                mask=h_mask,
            )

            task += NUM_CTAS


# ==============================================================================
# 2. Exact CPU Reference Implementation (Bit-Invariant Schedule Matching GPU)
# ==============================================================================


def _merge_split_pair_cpu(
    o_a: torch.Tensor, lse_a: torch.Tensor, o_b: torch.Tensor, lse_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    va = lse_a > -1.0e20
    vb = lse_b > -1.0e20
    both = va & vb
    m = torch.maximum(lse_a, lse_b)
    wa = torch.where(both, torch.exp(lse_a - m), torch.zeros_like(lse_a))
    wb = torch.where(both, torch.exp(lse_b - m), torch.zeros_like(lse_b))
    w_sum = wa + wb
    w_sum_safe = torch.clamp(w_sum, min=1.0e-30)
    lse_both = m + torch.log(w_sum_safe)
    wa_n = wa / w_sum_safe
    wb_n = wb / w_sum_safe
    o_both = o_a * wa_n.unsqueeze(-1) + o_b * wb_n.unsqueeze(-1)
    lse_out = torch.where(
        both, lse_both, torch.where(va, lse_a, torch.where(vb, lse_b, torch.full_like(lse_a, -1.0e30)))
    )
    o_out = torch.where(
        both.unsqueeze(-1),
        o_both,
        torch.where(va.unsqueeze(-1), o_a, torch.where(vb.unsqueeze(-1), o_b, torch.zeros_like(o_a))),
    )
    return o_out, lse_out


def _mla_latent_cpu_ref(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    q_pos: torch.Tensor,
    sm_scale: float,
    s_split: int,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly per-(b, s_q) independent FP32 CPU reference matching the canonical `S_split` binary-tree schedule."""
    B, S_q, H, d_c = q_abs.shape
    S_kv = c_kv.shape[1]
    d_rope = q_rope.shape[-1]
    orig_dtype = q_abs.dtype
    orig_dev = q_abs.device

    block_n = CANONICAL_MLA_PAGE_SIZE
    pages_per_split = s_split // block_n
    n_pages_tot = (S_kv + block_n - 1) // block_n
    n_splits = max((n_pages_tot + pages_per_split - 1) // pages_per_split, 1)
    n_chunks, block_dc = _select_dc_chunking(d_c)

    qa = q_abs.detach().cpu().float()
    qr = q_rope.detach().cpu().float()
    ck = c_kv.detach().cpu().float()
    kr = k_rope.detach().cpu().float()
    q_pos_list = [int(x) for x in q_pos.detach().cpu().tolist()]

    out_lat = torch.empty((B, S_q, H, d_c), dtype=orig_dtype)
    lse_out = torch.empty((B, H, S_q), dtype=torch.float32)

    for b in range(B):
        ck_b = ck[b]  # [S_kv, d_c]
        kr_b = kr[b]  # [S_kv, d_rope]
        for s in range(S_q):
            qp = q_pos_list[s]
            qa_bs = qa[b, s]  # [H, d_c]
            qr_bs = qr[b, s]  # [H, d_rope]
            max_page = min(max((qp // block_n) + 1, 0), n_pages_tot) if is_causal else n_pages_tot
            n_active_splits = max((max_page + pages_per_split - 1) // pages_per_split, 1) if is_causal else n_splits
            block_sp = _next_pow2(n_active_splits, min_val=1)

            part_o = torch.zeros((block_sp, H, d_c), dtype=torch.float32)
            part_lse = torch.full((block_sp, H), -1.0e30, dtype=torch.float32)

            for sp in range(n_active_splits):
                p0 = sp * pages_per_split
                p1 = min(p0 + pages_per_split, max_page)
                m_i = torch.full((H,), -1.0e30, dtype=torch.float32)
                l_i = torch.zeros((H,), dtype=torch.float32)
                acc = torch.zeros((H, d_c), dtype=torch.float32)

                for p in range(p0, p1):
                    t0 = p * block_n
                    t1 = min(t0 + block_n, S_kv)
                    valid_n = t1 - t0
                    c_p = torch.zeros((block_n, d_c), dtype=torch.float32)
                    k_p = torch.zeros((block_n, d_rope), dtype=torch.float32)
                    c_p[:valid_n] = ck_b[t0:t1]
                    k_p[:valid_n] = kr_b[t0:t1]

                    k_pos = torch.arange(t0, t0 + block_n)
                    in_bounds = k_pos < S_kv
                    causal = ((k_pos <= qp) & in_bounds) if is_causal else in_bounds

                    # Chunked d_c matmul matching GPU N_CHUNKS
                    qk_nope = qa_bs[:, : min(block_dc, d_c)] @ c_p[:, : min(block_dc, d_c)].t()
                    for ci in range(1, n_chunks):
                        c_start = ci * block_dc
                        c_end = min(c_start + block_dc, d_c)
                        if c_start < d_c:
                            qk_nope = qk_nope + (qa_bs[:, c_start:c_end] @ c_p[:, c_start:c_end].t())

                    qk_rope = qr_bs @ k_p.t()
                    qk = (qk_nope + qk_rope) * sm_scale
                    qk = torch.where(causal[None, :], qk, torch.tensor(-1.0e30))

                    m_p = qk.max(dim=1).values
                    p_valid = m_p > -1.0e20
                    m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
                    p_exp = torch.where(causal[None, :], torch.exp(qk - m_p_safe[:, None]), torch.zeros_like(qk))
                    l_p = _bfly_row_sum_64(p_exp)

                    m_new = torch.maximum(m_i, m_p)
                    alpha = torch.where(m_new > -1.0e20, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                    beta = torch.where(p_valid, torch.exp(m_p - m_new), torch.zeros_like(m_p))
                    l_i = l_i * alpha + l_p * beta
                    p_scaled = (p_exp * beta[:, None]).to(orig_dtype).float()
                    acc = acc * alpha[:, None] + (p_scaled @ c_p)
                    m_i = m_new

                has_any = l_i > 0.0
                inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                part_o[sp] = acc * inv_l[:, None]
                part_lse[sp] = torch.where(
                    has_any, m_i + torch.log(torch.clamp(l_i, min=1.0e-30)), torch.tensor(-1.0e30)
                )

            # Exact pairwise binary tree merge
            cur_o = part_o
            cur_lse = part_lse
            while cur_o.shape[0] > 1:
                cur_o, cur_lse = _merge_split_pair_cpu(
                    cur_o[0::2], cur_lse[0::2], cur_o[1::2], cur_lse[1::2]
                )
            out_lat[b, s] = cur_o[0].to(orig_dtype)
            lse_out[b, :, s] = cur_lse[0]

    return out_lat.to(orig_dev), lse_out.to(orig_dev)


# ==============================================================================
# 3. Public Fleet-Invariant Absorbed MLA Forward API
# ==============================================================================


def _should_use_splitkv(
    leaf_q_tiles: int,
    n_splits: int,
    num_sms: int,
    force_path: str | None = None,
) -> bool:
    """Select Path A (Split-KV) whenever leaf query tiles before splitting under-fill `2 * num_sms`."""
    if force_path == "splitkv":
        return n_splits > 1
    if force_path == "inkernel":
        return False
    if force_path is not None:
        raise ValueError(f"force_path must be None, 'splitkv', or 'inkernel', got {force_path!r}")
    return (n_splits > 1) and (leaf_q_tiles < 2 * num_sms)


def get_mla_dispatch_plan(
    batch_size: int,
    s_q: int,
    s_kv: int,
    num_heads: int,
    d_c: int,
    d_rope: int = 64,
    *,
    s_split: int = CANONICAL_MLA_SPLIT_SIZE,
    sm_num: int = 90,
    num_sms: int = 132,
    force_path: str | None = None,
    backend: str = "auto",
) -> dict[str, int | str | bool]:
    """
    Return the deterministic execution plan (`backend`, `path`, `leaf_q_tiles`, `n_splits`)
    for absorbed MLA latent attention on a target GPU geometry `(sm_num, num_sms)`.
    """
    if s_split <= 0 or (s_split % CANONICAL_MLA_PAGE_SIZE) != 0:
        raise ValueError(f"s_split={s_split} must be a positive multiple of {CANONICAL_MLA_PAGE_SIZE}")
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError(f"backend must be 'auto', 'cuda', or 'triton', got {backend!r}")

    pages_per_split = s_split // CANONICAL_MLA_PAGE_SIZE
    n_pages_tot = (s_kv + CANONICAL_MLA_PAGE_SIZE - 1) // CANONICAL_MLA_PAGE_SIZE if s_kv > 0 else 0
    n_splits = max((n_pages_tot + pages_per_split - 1) // pages_per_split, 1)

    cuda_shape_ok = (sm_num in (90, 100)) and (d_c in (128, 256, 512)) and (d_rope == 64) and (n_splits <= _MAX_TREE_SPLITS)
    selected_backend = "cuda" if (backend == "cuda" or (backend == "auto" and cuda_shape_ok)) else "triton"

    if selected_backend == "cuda":
        block_m = 128 if sm_num == 100 else 64
        _, _, _, q_tiles_per_b = _cuda_tile_geometry(block_m, batch_size, s_q, num_heads)
        leaf_q_tiles = batch_size * q_tiles_per_b
    else:
        block_h = _select_block_h(num_heads, d_c)
        num_h_chunks = (num_heads + block_h - 1) // block_h
        leaf_q_tiles = batch_size * s_q * num_h_chunks

    use_splitkv = _should_use_splitkv(leaf_q_tiles, n_splits, num_sms, force_path)
    return {
        "backend": selected_backend,
        "path": "splitkv" if use_splitkv else "inkernel",
        "use_splitkv": use_splitkv,
        "leaf_q_tiles": leaf_q_tiles,
        "n_splits": n_splits,
        "num_sms": num_sms,
        "sm_num": sm_num,
    }


def _mla_latent_attention_forward(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    q_pos: torch.Tensor,
    sm_scale: float,
    s_split: int = CANONICAL_MLA_SPLIT_SIZE,
    is_causal: bool = True,
    *,
    force_path: str | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fleet-invariant absorbed latent MQA attention `(q_abs, q_rope, c_kv, k_rope) -> (o_lat, lse_abs)`."""
    if s_split <= 0 or (s_split % CANONICAL_MLA_PAGE_SIZE) != 0:
        raise ValueError(f"s_split={s_split} must be a positive multiple of {CANONICAL_MLA_PAGE_SIZE}")
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError(f"backend must be 'auto', 'cuda', or 'triton', got {backend!r}")
    if force_path not in (None, "splitkv", "inkernel"):
        raise ValueError(f"force_path must be None, 'splitkv', or 'inkernel', got {force_path!r}")

    if backend == "cuda":
        return flash_mla_latent_attention_cuda(
            q_abs, q_rope, c_kv, k_rope, q_pos, sm_scale,
            s_split=s_split, is_causal=is_causal, force_path=force_path,
        )

    if backend == "auto" and can_use_flash_mla_cuda(q_abs, q_rope, c_kv, k_rope, s_split):
        return flash_mla_latent_attention_cuda(
            q_abs, q_rope, c_kv, k_rope, q_pos, sm_scale,
            s_split=s_split, is_causal=is_causal, force_path=force_path,
        )

    B, S_q, H, d_c = q_abs.shape
    S_kv = c_kv.shape[1]
    d_rope = q_rope.shape[-1]

    if not q_abs.is_cuda or not HAS_TRITON:
        return _mla_latent_cpu_ref(q_abs, q_rope, c_kv, k_rope, q_pos, sm_scale, s_split, is_causal)

    q_abs_c = q_abs.contiguous()
    q_rope_c = q_rope.contiguous()
    c_kv_c = c_kv.contiguous()
    k_rope_c = k_rope.contiguous()
    q_pos_c = q_pos.contiguous()

    pages_per_split = s_split // CANONICAL_MLA_PAGE_SIZE
    n_pages_tot = (S_kv + CANONICAL_MLA_PAGE_SIZE - 1) // CANONICAL_MLA_PAGE_SIZE
    n_splits = max((n_pages_tot + pages_per_split - 1) // pages_per_split, 1)
    if n_splits > _MAX_TREE_SPLITS:
        raise ValueError(
            f"n_splits={n_splits} exceeds max supported {_MAX_TREE_SPLITS} "
            f"(S_kv={S_kv}, s_split={s_split})"
        )

    block_h = _select_block_h(H, d_c)
    num_h_chunks = (H + block_h - 1) // block_h
    n_chunks, block_dc = _select_dc_chunking(d_c)
    block_dr = _next_pow2(d_rope, min_val=16)

    sm_num, num_sms = _get_dev_meta(q_abs_c.device)
    evict_kv = sm_num >= 100
    num_warps = 8 if (block_h >= 32 and n_chunks >= 4) else 4
    num_stages = 2 if n_chunks >= 4 else 3

    out_lat = torch.empty((B, S_q, H, d_c), dtype=q_abs_c.dtype, device=q_abs_c.device)
    lse_out = torch.empty((B, H, S_q), dtype=torch.float32, device=q_abs_c.device)

    bs_q = B * S_q
    capturing = _is_stream_capturing()
    leaf_q_tiles = bs_q * num_h_chunks
    use_splitkv = _should_use_splitkv(leaf_q_tiles, n_splits, num_sms, force_path)

    if use_splitkv:
        part_o, part_lse = _get_splitkv_workspace(q_abs_c.device, bs_q, n_splits, H, d_c, capturing=capturing)
        _mla_splitkv_stage1_kernel[(bs_q, n_splits, num_h_chunks)](
            q_abs_c, q_rope_c, c_kv_c, k_rope_c, q_pos_c,
            part_o, part_lse,
            q_abs_c.stride(0), q_abs_c.stride(1), q_abs_c.stride(2), q_abs_c.stride(3),
            q_rope_c.stride(0), q_rope_c.stride(1), q_rope_c.stride(2), q_rope_c.stride(3),
            c_kv_c.stride(0), c_kv_c.stride(1), c_kv_c.stride(2),
            k_rope_c.stride(0), k_rope_c.stride(1), k_rope_c.stride(2),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            sm_scale,
            S_q, S_kv,
            PAGES_PER_SPLIT=pages_per_split,
            N_PAGES_TOT=n_pages_tot,
            H_LEN=H,
            D_C=d_c,
            D_ROPE=d_rope,
            N_CHUNKS=n_chunks,
            BLOCK_DC=block_dc,
            BLOCK_DR=block_dr,
            BLOCK_H=block_h,
            BLOCK_N=CANONICAL_MLA_PAGE_SIZE,
            IS_CAUSAL=is_causal,
            EVICT_KV=evict_kv,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        block_sp = _next_pow2(n_splits, min_val=2)
        stage2_bd = 128 if d_c >= 128 else _next_pow2(d_c, min_val=16)
        n_d_chunks = (d_c + stage2_bd - 1) // stage2_bd
        _mla_splitkv_stage2_tree_kernel[(bs_q, H, n_d_chunks)](
            part_o, part_lse, out_lat, lse_out,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            out_lat.stride(0), out_lat.stride(1), out_lat.stride(2), out_lat.stride(3),
            lse_out.stride(0), lse_out.stride(1), lse_out.stride(2),
            S_q,
            N_SPLITS=n_splits,
            BLOCK_SP=block_sp,
            D_C=d_c,
            BLOCK_D=stage2_bd,
            num_warps=4,
        )
        return out_lat, lse_out

    # Path B: Single-launch persistent kernel with in-kernel Horton-Strahler binary-tree fold
    total_tasks = bs_q * num_h_chunks
    num_ctas = min(total_tasks, num_sms)
    max_levels = max((n_splits - 1).bit_length(), 1)
    d_c_pad = n_chunks * block_dc
    if n_splits > 1:
        stack_o, stack_lse = _get_persistent_stack(
            q_abs_c.device, num_ctas, max_levels, block_h, d_c_pad, capturing=capturing
        )
    else:
        dummy = get_dummy_f32(resolve_cuda_dev_idx(q_abs_c.device), q_abs_c.device, capturing)
        stack_o = dummy.view(1, 1, 1, 1)
        stack_lse = dummy.view(1, 1, 1)

    _mla_persistent_inkernel_fold_kernel[(num_ctas,)](
        q_abs_c, q_rope_c, c_kv_c, k_rope_c, q_pos_c,
        out_lat, lse_out, stack_o, stack_lse,
        q_abs_c.stride(0), q_abs_c.stride(1), q_abs_c.stride(2), q_abs_c.stride(3),
        q_rope_c.stride(0), q_rope_c.stride(1), q_rope_c.stride(2), q_rope_c.stride(3),
        c_kv_c.stride(0), c_kv_c.stride(1), c_kv_c.stride(2),
        k_rope_c.stride(0), k_rope_c.stride(1), k_rope_c.stride(2),
        out_lat.stride(0), out_lat.stride(1), out_lat.stride(2), out_lat.stride(3),
        lse_out.stride(0), lse_out.stride(1), lse_out.stride(2),
        stack_o.stride(0), stack_o.stride(1), stack_o.stride(2), stack_o.stride(3),
        stack_lse.stride(0), stack_lse.stride(1), stack_lse.stride(2),
        sm_scale,
        B, S_q, S_kv,
        num_ctas,
        PAGES_PER_SPLIT=pages_per_split,
        N_PAGES_TOT=n_pages_tot,
        N_SPLITS=n_splits,
        MAX_LEVELS=max_levels,
        H_LEN=H,
        NUM_H_CHUNKS=num_h_chunks,
        D_C=d_c,
        D_ROPE=d_rope,
        N_CHUNKS=n_chunks,
        BLOCK_DC=block_dc,
        BLOCK_DR=block_dr,
        BLOCK_H=block_h,
        BLOCK_N=CANONICAL_MLA_PAGE_SIZE,
        IS_CAUSAL=is_causal,
        EVICT_KV=evict_kv,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_lat, lse_out


def mla_absorbed_forward(
    q_nope: torch.Tensor,          # [B, S_q, H, d_nope]
    q_rope: torch.Tensor,          # [B, S_q, H, d_rope]
    c_kv: torch.Tensor,            # [B, S_kv, d_c]
    k_rope: torch.Tensor,          # [B, S_kv, d_rope]
    w_uk: torch.Tensor,            # [H, d_nope, d_c]
    w_uv: torch.Tensor,            # [H, d_v, d_c]
    *,
    q_pos: torch.Tensor | None = None,
    sm_scale: float | None = None,
    s_split: int = CANONICAL_MLA_SPLIT_SIZE,
    is_causal: bool = True,
    force_path: str | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fleet-invariant absorbed Multi-Head Latent Attention forward.

    Computes:
      1. `q_abs = einsum("bshn,hnd->bshd", q_nope, w_uk)` via canonical `batch_invariant_bmm`.
      2. `(o_lat, lse_abs)` via `.rn`-sealed absorbed MQA with `S_split = 2048` FP32 binary-tree merge.
      3. `o_abs = einsum("bshd,hvd->bshv", o_lat, w_uv)` via canonical `batch_invariant_bmm`.

    Returns `(o_abs [B, S_q, H, d_v], lse_abs [B, H, S_q])`.
    Guaranteed bit-identical (`0` ULP flips) across batch sizes `B`, `1`-token cached decode
    vs. full prefill, arbitrary KV cache capacity `T_cap`, and `H100 == B200`.
    """
    B, S_q, H, d_nope = q_nope.shape
    S_kv = c_kv.shape[1]
    d_c = c_kv.shape[2]
    d_rope = q_rope.shape[3]
    d_v = w_uv.shape[1]

    if w_uk.shape != (H, d_nope, d_c):
        raise ValueError(f"Expected w_uk shape {(H, d_nope, d_c)}, got {tuple(w_uk.shape)}")
    if w_uv.shape != (H, d_v, d_c):
        raise ValueError(f"Expected w_uv shape {(H, d_v, d_c)}, got {tuple(w_uv.shape)}")
    if q_rope.shape != (B, S_q, H, d_rope) or k_rope.shape != (B, S_kv, d_rope):
        raise ValueError(f"Incompatible RoPE shapes q_rope={tuple(q_rope.shape)}, k_rope={tuple(k_rope.shape)}")

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d_nope + d_rope)

    if q_pos is None:
        start_pos = S_kv - S_q if is_causal else 0
        q_pos = get_q_pos_int32_slice(
            q_nope.device, start_pos, start_pos + S_q, capturing=_is_stream_capturing()
        )
    elif q_pos.shape != (S_q,):
        raise ValueError(f"Expected q_pos shape {(S_q,)}, got {tuple(q_pos.shape)}")

    with torch.no_grad():
        # Step 1: Canonical per-head query absorption: [H, B*S_q, d_nope] @ [H, d_nope, d_c]
        q_nope_h = q_nope.reshape(B * S_q, H, d_nope).transpose(0, 1)
        q_abs_h = batch_invariant_bmm(q_nope_h, w_uk)  # [H, B*S_q, d_c]
        q_abs = q_abs_h.transpose(0, 1).contiguous().view(B, S_q, H, d_c)

        # Step 2: Canonical S_split=2048 FP32 binary-tree absorbed MQA attention
        o_lat, lse_abs = _mla_latent_attention_forward(
            q_abs, q_rope, c_kv, k_rope, q_pos, sm_scale,
            s_split=s_split, is_causal=is_causal, force_path=force_path, backend=backend,
        )

        # Step 3: Canonical per-head output absorption: [H, B*S_q, d_c] @ [H, d_c, d_v]
        o_lat_h = o_lat.reshape(B * S_q, H, d_c).transpose(0, 1)
        o_abs_h = batch_invariant_bmm(o_lat_h, w_uv.transpose(1, 2))  # [H, B*S_q, d_v]
        o_abs = o_abs_h.transpose(0, 1).contiguous().view(B, S_q, H, d_v)

    return o_abs, lse_abs


# ==============================================================================
# 4. Control Tapes (MLAPrimalCacheTape, MoETopKReplayTape) & Asymmetric Autograd
# ==============================================================================


def _current_graph_task_id() -> int:
    fn = getattr(torch._C, "_current_graph_task_id", None)
    return int(fn()) if fn is not None else -1


_RECOMP_SDPA_TLS = threading.local()
_RecompGraph = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
_RecompKey = tuple[int, int, int, int, int, int, int, int, bool]


def _get_recomp_sdpa_state() -> tuple[dict[_RecompKey, deque[_RecompGraph]], set[int]]:
    cache = getattr(_RECOMP_SDPA_TLS, "cache", None)
    registered = getattr(_RECOMP_SDPA_TLS, "registered_gtids", None)
    if cache is None or registered is None:
        cache = {}
        registered = set()
        _RECOMP_SDPA_TLS.cache = cache
        _RECOMP_SDPA_TLS.registered_gtids = registered
    return cache, registered


def _clear_recomp_sdpa_for_gtid(gtid: int) -> None:
    cache, registered = _get_recomp_sdpa_state()
    for key in [k for k in cache if k[0] == gtid]:
        cache.pop(key, None)
    registered.discard(gtid)


def _make_recomp_key(
    gtid: int,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    scale: float,
    is_causal: bool,
) -> _RecompKey:
    return (
        gtid,
        q_nope.data_ptr(),
        q_rope.data_ptr(),
        c_kv.data_ptr(),
        k_rope.data_ptr(),
        w_uk.data_ptr(),
        w_uv.data_ptr(),
        round(scale * 1e12),
        is_causal,
    )


def _sdpa_native_uncompressed_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float,
    is_causal: bool,
    q_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run native PyTorch SDPA (`cuDNN` / `FlashAttention` / math) with consistent `(O_unc, LSE_unc, V_unc)`."""
    S_q = q.shape[2]
    S_kv = k.shape[2]
    if is_causal and (S_q != S_kv or q_pos is not None):
        if q_pos is None:
            start_pos = S_kv - S_q
            qp_vec = torch.arange(start_pos, start_pos + S_q, device=q.device)
        else:
            qp_vec = q_pos.to(device=q.device)
        kp_vec = torch.arange(S_kv, device=q.device)
        causal_mask = (kp_vec[None, :] <= qp_vec[:, None])[None, None, :, :]
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal_mask, is_causal=False, scale=sm_scale
        )
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=sm_scale)


def _materialize_uncompressed_qkv(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uncompress `K_nope, V` via cuBLAS and assemble contiguous `[B, H, S, d]` `(Q_full, K_full, V)`."""
    B, _S_q, H, d_nope = q_nope.shape
    S_kv = c_kv.shape[1]
    d_c = c_kv.shape[2]
    d_rope = q_rope.shape[3]
    d_v = w_uv.shape[1]

    c_kv_2d = c_kv.reshape(B * S_kv, d_c)
    w_uk_2d = w_uk.reshape(H * d_nope, d_c)
    w_uv_2d = w_uv.reshape(H * d_v, d_c)

    k_nope = torch.matmul(c_kv_2d, w_uk_2d.t()).view(B, S_kv, H, d_nope)
    v = torch.matmul(c_kv_2d, w_uv_2d.t()).view(B, S_kv, H, d_v)

    q_full = torch.cat([q_nope.transpose(1, 2), q_rope.transpose(1, 2)], dim=-1)
    k_full = torch.cat(
        [k_nope.transpose(1, 2), k_rope.unsqueeze(1).expand(B, H, S_kv, d_rope)],
        dim=-1,
    )
    v_bhsd = v.transpose(1, 2).contiguous()
    return q_full, k_full, v_bhsd


def _build_uncompressed_sdpa_graph(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    *,
    sm_scale: float,
    is_causal: bool,
    q_pos: torch.Tensor | None,
    bypass_saved_hooks: bool = False,
) -> _RecompGraph:
    """Materialize uncompressed `(Q, K, V)` and build consistent native SDPA autograd graph."""
    with torch.no_grad():
        q_raw, k_raw, v_raw = _materialize_uncompressed_qkv(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv)
    hook_ctx = (
        torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x)
        if bypass_saved_hooks
        else contextlib.nullcontext()
    )
    with torch.enable_grad(), hook_ctx:
        q_full = q_raw.detach().requires_grad_(True)
        k_full = k_raw.detach().requires_grad_(True)
        v_bhsd = v_raw.detach().requires_grad_(True)
        o_unc = _sdpa_native_uncompressed_forward(
            q_full, k_full, v_bhsd, sm_scale=sm_scale, is_causal=is_causal, q_pos=q_pos
        )
    return o_unc, q_full, k_full, v_bhsd


class MLAPrimalCacheTape:
    """
    Optional per-layer FIFO primal `(O_abs, LSE_abs)` cache tape for full-block checkpointing.

    Maintains a per-`layer_id` FIFO queue and unique per-call tokens so multi-microbatch
    gradient accumulation never overwrites an earlier microbatch's entry. Note that
    :class:`AsymmetricMLAFn` defaults to zero `(O, LSE)` caching (differentiating native
    uncompressed SDPA in backward for exact BOS-sink cancellation at 0 MiB extra cache);
    this tape remains available for optional callers that want zero-FLOP `o_abs` replay
    into downstream ops during `torch.utils.checkpoint` recomputation.
    """

    def __init__(self, offload_to_host: bool = False) -> None:
        self.offload_to_host = offload_to_host
        self._layer_queues: dict[int, deque[int]] = {}
        self._by_token: dict[int, tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None, torch.device]] = {}
        self._next_token: int = 0
        self._offload_pool = PinnedHostOffloadPool()

    def put(self, layer_id: int, o_abs: torch.Tensor, lse_abs: torch.Tensor) -> int:
        token = self._next_token
        self._next_token += 1
        if self.offload_to_host and o_abs.is_cuda:
            host_bufs, ev, dev = self._offload_pool.async_offload(layer_id, (o_abs, lse_abs))
            self._by_token[token] = (host_bufs[0], host_bufs[1], ev, dev)
        else:
            self._by_token[token] = (o_abs.detach(), lse_abs.detach(), None, o_abs.device)
        self._layer_queues.setdefault(layer_id, deque()).append(token)
        return token

    def has(self, layer_id: int, *, token: int | None = None) -> bool:
        if token is not None:
            return token in self._by_token
        q = self._layer_queues.get(layer_id)
        return bool(q)

    def get(
        self,
        layer_id: int,
        *,
        consume: bool = True,
        token: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if token is not None:
            entry = self._by_token.pop(token) if consume else self._by_token[token]
            if consume:
                q = self._layer_queues.get(layer_id)
                if q is not None:
                    with contextlib.suppress(ValueError):
                        q.remove(token)
                    if not q:
                        self._layer_queues.pop(layer_id, None)
        else:
            q = self._layer_queues[layer_id]
            tok = q.popleft() if consume else q[0]
            if consume and not q:
                self._layer_queues.pop(layer_id, None)
            entry = self._by_token.pop(tok) if consume else self._by_token[tok]

        o_buf, lse_buf, ev, dev = entry
        if ev is not None:
            o_gpu, lse_gpu = PinnedHostOffloadPool.async_restore((o_buf, lse_buf), ev, dev, release=consume)
            return o_gpu, lse_gpu
        return o_buf, lse_buf

    def clear(self) -> None:
        self._layer_queues.clear()
        self._by_token.clear()
        self._offload_pool.clear_pool()

    def __enter__(self):
        self.clear()
        return self

    def __exit__(self, *args: object) -> None:
        self.clear()


class MoETopKReplayTape:
    """
    Compact discrete routing control tape (`8 * uint8 = 8 B/tok/layer` for `E <= 256, k = 8`),
    backed by :class:`DeterministicControlTape` with canonical `(score, -index)` tie-breaking
    and per-layer FIFO microbatch queueing.

    Records primal `topk_idx` inside `torch.no_grad()` on forward passes for `layer_id` and
    replays the exact same discrete expert routing on checkpoint recomputation (`use_reentrant=False`),
    eliminating `CheckpointError` shape mismatches and step discontinuities across 256-expert MoE layers.
    """

    def __init__(self, num_experts: int = 256) -> None:
        if num_experts <= 0 or num_experts > 32767:
            raise ValueError(f"num_experts={num_experts} must be in [1, 32767]")
        self.num_experts = num_experts
        self._tape = DeterministicControlTape()
        self._layer_queues: dict[int, deque[str]] = {}
        self._seq_id: int = 0

    def record_or_replay(self, layer_id: int, router_logits: torch.Tensor, top_k: int) -> torch.Tensor:
        """Return exact primal `int64` `topk_idx` `[..., top_k]` with zero autograd side-effects."""
        with torch.no_grad():
            q = self._layer_queues.get(layer_id)
            if _current_graph_task_id() >= 0 and q:
                key = q.popleft()
                if not q:
                    self._layer_queues.pop(layer_id, None)
                out = self._tape.replay_int_tensor(key, device=router_logits.device, dtype=torch.int64)
                self._tape.pop_key(key)
                return out
            _, idx = _canonical_topk_by_index(router_logits.detach(), top_k, sorted_by_index=False)
            key = f"moe_L{layer_id}_#{self._seq_id}"
            self._seq_id += 1
            self._tape.store_int_tensor(key, idx, max_value=self.num_experts - 1, kind="indices")
            self._layer_queues.setdefault(layer_id, deque()).append(key)
            return idx

    def is_replaying(self, layer_id: int) -> bool:
        """Return True iff we are inside backward recompute with a recorded primal pass for `layer_id`."""
        return _current_graph_task_id() >= 0 and bool(self._layer_queues.get(layer_id))

    def nbytes(self) -> int:
        return self._tape.total_bytes()

    def clear(self) -> None:
        self._tape.clear()
        self._layer_queues.clear()
        self._seq_id = 0

    def __enter__(self):
        self.clear()
        return self

    def __exit__(self, *args: object) -> None:
        self.clear()


class AsymmetricMLAFn(torch.autograd.Function):
    """
    Zero-Cache, BOS-Sink-Safe `KL = 0` Asymmetric Multi-Head Latent Attention `torch.autograd.Function`.

    - **Primal Forward:** Executes fleet-invariant absorbed MLA (`mla_absorbed_forward`) once,
      producing `O_abs` bit-identical to H100/B200 paged decode (`KL = 0.0`) while storing
      **0 bytes of `(O, LSE)` cache** (only the 6 inputs are saved via `save_for_backward`).
    - **Checkpointed Recompute (`torch.utils.checkpoint`):** When re-entered inside `.backward()`
      with `cache_tape=None`, executes uncompressed cuBLAS decompression + native
      `F.scaled_dot_product_attention` once and hands its autograd graph directly to `backward`
      so `backward` executes only the 2F SDPA adjoint (`1F absorbed + 1F uncomp + 2F uncomp = 4F`,
      `0 MiB` `(O, LSE)` cache).
    - **Backward:** Differentiates native uncompressed `F.scaled_dot_product_attention` so
      `(O_unc, LSE_unc, V_unc)` are strictly consistent inside cuDNN/FlashAttention backward,
      preserving exact `V_{j*} - O_unc -> 0` cancellation on saturated BOS-sink and induction
      heads at all logit gaps and temperatures.
    """

    @staticmethod
    def forward(
        ctx,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        c_kv: torch.Tensor,
        k_rope: torch.Tensor,
        w_uk: torch.Tensor,
        w_uv: torch.Tensor,
        sm_scale: float | None = None,
        s_split: int = CANONICAL_MLA_SPLIT_SIZE,
        is_causal: bool = True,
        q_pos: torch.Tensor | None = None,
        offload_o_lse: bool = False,
        cache_tape: MLAPrimalCacheTape | None = None,
        layer_id: int = 0,
    ) -> torch.Tensor:
        del offload_o_lse  # Zero-cache default stores 0 bytes of (O, LSE); kept for API compatibility.
        d_nope = q_nope.shape[-1]
        d_rope = q_rope.shape[-1]
        scale = (1.0 / math.sqrt(d_nope + d_rope)) if sm_scale is None else float(sm_scale)

        gtid = _current_graph_task_id()
        any_req_grad = any(t.requires_grad for t in (q_nope, q_rope, c_kv, k_rope, w_uk, w_uv))
        in_recompute = gtid >= 0 and any_req_grad

        if in_recompute and cache_tape is not None and cache_tape.has(layer_id):
            out, _ = cache_tape.get(layer_id)
        elif in_recompute and cache_tape is None:
            # Inside `torch.utils.checkpoint` recompute: run 1F uncompressed SDPA once and hand its
            # consistent `(O_unc, Q_full, K_full, V_bhsd)` graph directly to `backward` (2F only).
            graph = _build_uncompressed_sdpa_graph(
                q_nope,
                q_rope,
                c_kv,
                k_rope,
                w_uk,
                w_uv,
                sm_scale=scale,
                is_causal=is_causal,
                q_pos=q_pos,
                bypass_saved_hooks=True,
            )
            recomp_cache, registered_gtids = _get_recomp_sdpa_state()
            for stale_k in [k for k in recomp_cache if k[0] != gtid]:
                recomp_cache.pop(stale_k, None)
            recomp_key = _make_recomp_key(gtid, q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, scale, is_causal)
            recomp_cache.setdefault(recomp_key, deque()).append(graph)
            if gtid not in registered_gtids:
                registered_gtids.add(gtid)
                with contextlib.suppress(Exception):
                    torch.autograd.Variable._execution_engine.queue_callback(
                        lambda g=gtid: _clear_recomp_sdpa_for_gtid(g)
                    )
            out = graph[0].detach().transpose(1, 2).contiguous()
        else:
            out, lse_abs = mla_absorbed_forward(
                q_nope, q_rope, c_kv, k_rope, w_uk, w_uv,
                q_pos=q_pos, sm_scale=scale, s_split=s_split, is_causal=is_causal,
            )
            if cache_tape is not None:
                cache_tape.put(layer_id, out, lse_abs)

        ctx.sm_scale = scale
        ctx.is_causal = is_causal
        ctx.q_pos = q_pos
        # Uniform 6-tensor signature with 0 bytes of (O, LSE) cache!
        ctx.save_for_backward(q_nope, q_rope, c_kv, k_rope, w_uk, w_uv)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv = ctx.saved_tensors

        B, _S_q, H, d_nope = q_nope.shape
        S_kv = c_kv.shape[1]
        d_c = c_kv.shape[2]
        d_v = w_uv.shape[1]
        do_bhsd = grad_out.transpose(1, 2).contiguous()

        gtid = _current_graph_task_id()
        recomp_cache, _ = _get_recomp_sdpa_state()
        recomp_key = _make_recomp_key(
            gtid, q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, ctx.sm_scale, ctx.is_causal
        )
        q_recomp = recomp_cache.get(recomp_key)
        if q_recomp:
            recomp: _RecompGraph | None = q_recomp.popleft()
            if not q_recomp:
                recomp_cache.pop(recomp_key, None)
        else:
            recomp = None

        if recomp is None:
            recomp = _build_uncompressed_sdpa_graph(
                q_nope,
                q_rope,
                c_kv,
                k_rope,
                w_uk,
                w_uv,
                sm_scale=ctx.sm_scale,
                is_causal=ctx.is_causal,
                q_pos=ctx.q_pos,
            )
        o_unc, q_full, k_full, v_bhsd = recomp
        with torch.enable_grad():
            dq_bhsd, dk_bhsd, dv_bhsd = torch.autograd.grad(o_unc, (q_full, k_full, v_bhsd), do_bhsd)
        # Drop uncompressed Q/K/V/O/dO buffers (~3.07 GiB at 16K DeepSeek-V3) before chain-rule GEMMs
        del recomp, o_unc, q_full, k_full, v_bhsd, do_bhsd

        # Chain-rule projections back to (q_nope, q_rope, c_kv, k_rope, w_uk, w_uv) via unconstrained cuBLAS
        dq = dq_bhsd.transpose(1, 2)
        dk = dk_bhsd.transpose(1, 2)
        dv = dv_bhsd.transpose(1, 2)

        grad_q_nope = dq[..., :d_nope].contiguous() if ctx.needs_input_grad[0] else None
        grad_q_rope = dq[..., d_nope:].contiguous() if ctx.needs_input_grad[1] else None

        c_kv_2d = c_kv.reshape(B * S_kv, d_c)
        w_uk_2d = w_uk.reshape(H * d_nope, d_c)
        w_uv_2d = w_uv.reshape(H * d_v, d_c)
        dk_nope_2d = dk[..., :d_nope].reshape(B * S_kv, H * d_nope)
        dv_2d = dv.reshape(B * S_kv, H * d_v)

        if ctx.needs_input_grad[2]:
            grad_c_kv = (torch.matmul(dk_nope_2d, w_uk_2d) + torch.matmul(dv_2d, w_uv_2d)).view(B, S_kv, d_c)
        else:
            grad_c_kv = None

        grad_k_rope = dk[..., d_nope:].float().sum(dim=2).to(k_rope.dtype) if ctx.needs_input_grad[3] else None

        grad_w_uk = torch.matmul(dk_nope_2d.t(), c_kv_2d).view(H, d_nope, d_c) if ctx.needs_input_grad[4] else None
        grad_w_uv = torch.matmul(dv_2d.t(), c_kv_2d).view(H, d_v, d_c) if ctx.needs_input_grad[5] else None

        return (
            grad_q_nope,
            grad_q_rope,
            grad_c_kv,
            grad_k_rope,
            grad_w_uk,
            grad_w_uv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def asymmetric_mla_attention(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    *,
    sm_scale: float | None = None,
    s_split: int = CANONICAL_MLA_SPLIT_SIZE,
    is_causal: bool = True,
    q_pos: torch.Tensor | None = None,
    offload_o_lse: bool = False,
    cache_tape: MLAPrimalCacheTape | None = None,
    layer_id: int = 0,
) -> torch.Tensor:
    """
    Functional entry point for Zero-Cache, BOS-Sink-Safe `KL = 0` Asymmetric MLA.

    Uses fleet-invariant absorbed forward (`mla_absorbed_forward`, `KL = 0.0`, 0 bytes of
    `(O, LSE)` cache) paired with native uncompressed `F.scaled_dot_product_attention`
    differentiation in backward for exact `V_{j*} - O_unc -> 0` cancellation at all
    attention temperatures and BOS-sink logit gaps.
    """
    if not torch.is_grad_enabled() or not any(
        t.requires_grad for t in (q_nope, q_rope, c_kv, k_rope, w_uk, w_uv)
    ):
        o_abs, _ = mla_absorbed_forward(
            q_nope, q_rope, c_kv, k_rope, w_uk, w_uv,
            q_pos=q_pos, sm_scale=sm_scale, s_split=s_split, is_causal=is_causal,
        )
        return o_abs
    return AsymmetricMLAFn.apply(
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv,
        sm_scale, s_split, is_causal, q_pos, offload_o_lse, cache_tape, layer_id,
    )


__all__ = [
    "CANONICAL_MLA_PAGE_SIZE",
    "CANONICAL_MLA_SPLIT_SIZE",
    "AsymmetricMLAFn",
    "MLAPrimalCacheTape",
    "MoETopKReplayTape",
    "asymmetric_linear",
    "asymmetric_log_softmax",
    "asymmetric_mla_attention",
    "can_use_flash_mla_cuda",
    "get_mla_dispatch_plan",
    "load_flash_mla_extension",
    "mla_absorbed_forward",
]
