"""
Batch- & Fleet-Invariant `vLLM` Serving Backend (`vllm_backend.py`).

Integrates `fleet-invariant-ops` directly into `vLLM` (with full `torch.compile` +
`PIECEWISE` / `FULL` `CUDA Graph` capture, `enforce_eager=False`) so that dynamic
continuous batching, chunked prefill, and autoregressive decode are 100% bit-exact
batch-invariant (`0` flips across batch sizes) AND cross-chip fleet-invariant
(`H100 sm_90 == B200 sm_100` identical completions and step-0 logprob `SHA-256`!).

Provides:
  - `fleet_packed_paged_attention_forward(...)`:
      Unified fixed-KV-tile (`BLOCK_N = 64`, `BLOCK_M = 16`) Triton packed-prefill &
      paged-decode attention kernel sharing the exact canonical reduction tree of
      `attention.py`'s `flashdecode_gqa_bi_forward(..., n_splits=1)`, supporting
      arbitrary KV cache `block_size` (`16`, `32`, `64`, ...) with a single-block fast
      path at `block_size == 64`, full `CUDA Graph` capture safety, and an exact CPU
      reference fallback.
  - `fleet_vllm_linear(...)` & `torch.library.custom_op` wrappers:
      CUDAGraph-safe linear dispatch plus zero-graph-break `torch.compile` custom ops
      delegating `RMSNorm`, fused residual-add + `RMSNorm` (`batch_invariant_fused_add_rmsnorm`),
      and `SiluAndMul` (`batch_invariant_swiglu`) directly to `reductions.py`.
  - `warmup_vllm_gemm_cache(...)` & `warmup_vllm_gemm_cache_from_model(...)`:
      Pre-populates `gemm.py`'s `_FAST_TUNER_BEST`, `_TMA_BEST_CACHE`, and
      `_LARGE_NARROW_BEST` before `vLLM` captures its `CUDA Graph` buckets so captured
      graphs execute the fastest coset-verified kernels (including `tcgen05` on B200
      and persistent Host-TMA / `SplitKSerial` on H100 & B200).
  - `enable_vllm_fleet_invariant_mode()` / `disable_vllm_fleet_invariant_mode()` /
    `vllm_fleet_invariant_mode(...)`:
      Hooks `vLLM`'s linear layers (`UnquantizedLinearMethod.apply`,
      `UnquantizedEmbeddingMethod.apply`), `RMSNorm` (`rms_norm` + `fused_add_rms_norm`),
      paged attention (`TritonAttentionImpl.forward`), `GPUModelRunner.capture_model`
      pre-capture warmup, and `aten` reduction/matmul ops.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
import os
import textwrap
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from typing import Any

import torch

from ._prim_rn import HAS_TRITON, _next_pow2
from .attention import CANONICAL_ATTENTION_BLOCK_SIZE, _bfly_row_sum_64
from .gemm import (
    _FAST_TUNER_BEST,
    _LARGE_NARROW_BEST,
    _TMA_BEST_CACHE,
    _cache_fast_launcher,
    _get_dev_meta,
    _get_raw_stream,
    _int_spec,
    _is_stream_capturing,
    _m_bucket,
    _try_fast_launch,
    _unified_gemm_dispatch,
    init_fleet_invariant_ops,
)
from .ops import (
    batch_invariant_addmm,
    batch_invariant_bmm,
    batch_invariant_mm,
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
    is_batch_invariant_mode_enabled,
)
from .reductions import (
    batch_invariant_fused_add_rmsnorm,
    batch_invariant_fused_qk_rmsnorm,
    batch_invariant_log_softmax,
    batch_invariant_mean,
    batch_invariant_rmsnorm,
    batch_invariant_softmax,
    batch_invariant_swiglu,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import (
        _exp_f32,
        _fadd_rn,
        _fdiv_rn,
        _fmul_rn,
        _fsub_rn,
        _reduce_sum_axis1_rn,
    )


_VLLM_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


# ==============================================================================
# 1. Exact Row-Independent CPU Fallback (Packed / Paged Attention)
# ==============================================================================


def _cpu_canonical_packed_paged_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """
    Exact per-token, per-KV-head CPU reference matching `_fleet_paged_attn_kernel`
    and `attention.py`'s `_flashdecode_gqa_bi_cpu_ref(..., n_splits=1)` bit-for-bit.
    """
    orig_device = q.device
    orig_dtype = q.dtype
    num_tokens, H_q, D_h = q.shape
    _, kv_block_size, H_kv, _ = key_cache.shape
    G = H_q // H_kv
    block_n = CANONICAL_ATTENTION_BLOCK_SIZE

    q_cpu = q.detach().cpu().float()
    k_cpu = key_cache.detach().cpu().float()
    v_cpu = value_cache.detach().cpu().float()
    cu_q = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
    s_lens = [int(x) for x in seq_lens.detach().cpu().tolist()]
    bt = block_table.detach().cpu().tolist()
    num_seqs = len(cu_q) - 1

    out_cpu = torch.zeros((num_tokens, H_q, D_h), dtype=orig_dtype, device="cpu")

    for seq_idx in range(num_seqs):
        q_start = cu_q[seq_idx]
        q_end = cu_q[seq_idx + 1]
        q_len = q_end - q_start
        seq_len = s_lens[seq_idx]
        if q_len <= 0 or seq_len <= 0:
            continue
        ctx_len = seq_len - q_len
        seq_bt = bt[seq_idx]

        # Reconstruct logical [seq_len, H_kv, D_h] K/V from paged cache for this sequence
        k_seq = torch.zeros(((seq_len + block_n - 1) // block_n * block_n, H_kv, D_h), dtype=torch.float32)
        v_seq = torch.zeros_like(k_seq)
        for pos in range(seq_len):
            pb = int(seq_bt[pos // kv_block_size])
            bo = pos % kv_block_size
            k_seq[pos] = k_cpu[pb, bo]
            v_seq[pos] = v_cpu[pb, bo]

        for q_local in range(q_len):
            tok = q_start + q_local
            qp = ctx_len + q_local
            n_pages = qp // block_n + 1
            for h in range(H_kv):
                q_hs = q_cpu[tok, h * G : (h + 1) * G]  # [G, D_h]
                m_i = torch.full((G,), -1.0e30, dtype=torch.float32)
                l_i = torch.zeros((G,), dtype=torch.float32)
                acc = torch.zeros((G, D_h), dtype=torch.float32)
                for p in range(n_pages):
                    t0 = p * block_n
                    k_p = k_seq[t0 : t0 + block_n, h]  # [64, D_h]
                    v_p = v_seq[t0 : t0 + block_n, h]  # [64, D_h]
                    k_pos = torch.arange(t0, t0 + block_n)
                    causal = k_pos[None, :] <= qp
                    qk = (q_hs @ k_p.t()) * sm_scale
                    qk = torch.where(causal, qk, torch.tensor(-1.0e30))
                    m_p = qk.max(dim=1).values
                    p_valid = m_p > -1.0e20
                    m_p_safe = torch.where(p_valid, m_p, torch.zeros_like(m_p))
                    p_exp = torch.where(causal, torch.exp(qk - m_p_safe[:, None]), torch.zeros_like(qk))
                    l_p = _bfly_row_sum_64(p_exp)
                    m_new = torch.maximum(m_i, m_p)
                    alpha = torch.where(m_new > -1.0e20, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                    beta = torch.where(p_valid, torch.exp(m_p - m_new), torch.zeros_like(m_p))
                    l_new = l_i * alpha + l_p * beta
                    p_cast = (p_exp * beta[:, None]).to(orig_dtype).float()
                    acc_new = acc * alpha[:, None] + p_cast @ v_p
                    m_i = torch.where(p_valid, m_new, m_i)
                    l_i = torch.where(p_valid, l_new, l_i)
                    acc = torch.where(p_valid[:, None], acc_new, acc)

                has_any = l_i > 0.0
                inv_l = torch.where(has_any, 1.0 / torch.clamp(l_i, min=1.0e-30), torch.zeros_like(l_i))
                out_cpu[tok, h * G : (h + 1) * G] = (acc * inv_l[:, None]).to(orig_dtype)

    out.copy_(out_cpu.to(device=orig_device))
    return out


# ==============================================================================
# 2. Triton GPU Kernel (Packed Prefill / Paged Decode Attention)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _fleet_paged_attn_kernel(
        Q_ptr,            # [num_tokens, H_q, D_h]
        K_ptr,            # [num_blocks, KV_BLOCK_SIZE, H_kv, D_h]
        V_ptr,            # [num_blocks, KV_BLOCK_SIZE, H_kv, D_h]
        Out_ptr,          # [num_tokens, H_q, D_h]
        Cu_q_ptr,         # [num_seqs + 1] int32
        Seq_lens_ptr,     # [num_seqs] int32
        Block_table_ptr,  # [num_seqs, max_blocks_per_seq] int32
        stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_ot, stride_oh, stride_od,
        stride_bt_s, stride_bt_b,
        sm_scale,
        G_LEN: tl.constexpr,
        G_STRIDE: tl.constexpr,
        Q_PER_CTA: tl.constexpr,
        NUM_G_CHUNKS: tl.constexpr,
        KV_BLOCK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,   # Fixed 16 (identical HMMA atom to BI-FlashDecode across sm_90 & sm_100)
        BLOCK_N: tl.constexpr,   # Fixed 64 (exact canonical KV page size P = 64)
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Unified batch- and fleet-invariant packed-prefill & paged-decode GQA attention.

        Packs `Q_PER_CTA = 16 // min(G, 16)` query tokens x `min(G, 16)` GQA heads into
        each `BLOCK_M = 16` tile while reducing KV strictly in canonical `BLOCK_N = 64`
        logical pages (`p = 0, 1, ..., q_pos // 64`) with IEEE `.rn` online softmax.
        Bit-exact (`0` flips) across full prefill, chunked prefill, `S = 1` decode,
        `attention.py`'s `flashdecode_gqa_bi_forward(..., n_splits=1)`, and `H100 == B200`.
        """
        seq_idx = tl.program_id(0)
        q_tile_idx = tl.program_id(1)
        pid2 = tl.program_id(2)
        h_idx = pid2 // NUM_G_CHUNKS
        g_chunk = pid2 % NUM_G_CHUNKS

        q_start = tl.load(Cu_q_ptr + seq_idx)
        q_end = tl.load(Cu_q_ptr + seq_idx + 1)
        q_len = q_end - q_start
        q_tile_off = q_tile_idx * Q_PER_CTA
        if q_tile_off >= q_len:
            return
        seq_len = tl.load(Seq_lens_ptr + seq_idx)
        if seq_len <= 0:
            return

        r_offs = tl.arange(0, BLOCK_M)
        qt = r_offs // G_STRIDE
        g_idx = g_chunk * BLOCK_M + (r_offs % G_STRIDE)
        q_local = q_tile_off + qt
        row_valid = (qt < Q_PER_CTA) & (q_local < q_len) & (g_idx < G_LEN)

        ctx_len = seq_len - q_len
        q_pos = ctx_len + q_local
        tok_idx = tl.where(row_valid, q_start + q_local, 0).to(tl.int64)
        head_idx = tl.where(row_valid, h_idx * G_LEN + g_idx, 0).to(tl.int64)

        d_offs = tl.arange(0, BLOCK_D)
        n_offs = tl.arange(0, BLOCK_N)
        d_mask = d_offs < D_H
        qd_mask = row_valid[:, None] if D_H == BLOCK_D else (row_valid[:, None] & d_mask[None, :])

        q_ptrs = (
            Q_ptr
            + tok_idx[:, None] * stride_qt
            + head_idx[:, None] * stride_qh
            + d_offs[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=qd_mask, other=0.0)

        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        q_pos_min = ctx_len + q_tile_off
        q_pos_max = ctx_len + tl.minimum(q_tile_off + Q_PER_CTA, q_len) - 1
        num_kv_pages = (q_pos_max // BLOCK_N) + 1
        # Tokens in pages below `full_pages` are strictly in-bounds and strictly causal
        # (`k_pos < q_pos_min <= q_pos < seq_len`), enabling unpredicated cp.async loads
        # while executing the exact same online-softmax reduction tree.
        full_pages = tl.maximum(q_pos_min // BLOCK_N, 0)

        bt_row_ptr = Block_table_ptr + seq_idx.to(tl.int64) * stride_bt_s
        k_head_base = K_ptr + h_idx.to(tl.int64) * stride_kh
        v_head_base = V_ptr + h_idx.to(tl.int64) * stride_vh

        # Fast path: unmasked interior KV pages (`0 <= p < full_pages`)
        for p in range(full_pages):
            if KV_BLOCK_SIZE == BLOCK_N:
                phys_blk = tl.load(bt_row_ptr + p * stride_bt_b).to(tl.int64)
                k_ptrs = (
                    k_head_base
                    + phys_blk * stride_kb
                    + n_offs[:, None].to(tl.int64) * stride_kt
                    + d_offs[None, :] * stride_kd
                )
                v_ptrs = (
                    v_head_base
                    + phys_blk * stride_vb
                    + n_offs[:, None].to(tl.int64) * stride_vt
                    + d_offs[None, :] * stride_vd
                )
            else:
                k_pos = p * BLOCK_N + n_offs
                blk_idx = k_pos // KV_BLOCK_SIZE
                blk_off = k_pos % KV_BLOCK_SIZE
                phys_blk = tl.load(bt_row_ptr + blk_idx * stride_bt_b).to(tl.int64)
                k_ptrs = (
                    k_head_base
                    + phys_blk[:, None] * stride_kb
                    + blk_off[:, None].to(tl.int64) * stride_kt
                    + d_offs[None, :] * stride_kd
                )
                v_ptrs = (
                    v_head_base
                    + phys_blk[:, None] * stride_vb
                    + blk_off[:, None].to(tl.int64) * stride_vt
                    + d_offs[None, :] * stride_vd
                )

            if D_H == BLOCK_D:
                k = tl.load(k_ptrs, eviction_policy="evict_first")
                v = tl.load(v_ptrs, eviction_policy="evict_first")
            else:
                k = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_first")
                v = tl.load(v_ptrs, mask=d_mask[None, :], other=0.0, eviction_policy="evict_first")

            qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
            m_p = tl.max(qk, axis=1)
            p_exp = _exp_f32(_fsub_rn(qk, m_p[:, None]))
            l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_M, BLOCK_N)

            m_new = tl.maximum(m_i, m_p)
            alpha = _exp_f32(_fsub_rn(m_i, m_new))
            beta = _exp_f32(_fsub_rn(m_p, m_new))
            l_i = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
            p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
            acc = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))
            m_i = m_new

        # Tail / diagonal pages (`full_pages <= p < num_kv_pages`) with exact bounds & causal masking
        for p in range(full_pages, num_kv_pages):
            t0 = p * BLOCK_N
            k_pos = t0 + n_offs
            in_seq = k_pos < seq_len
            kv_mask = in_seq[:, None] if D_H == BLOCK_D else (in_seq[:, None] & d_mask[None, :])

            if KV_BLOCK_SIZE == BLOCK_N:
                phys_blk = tl.load(bt_row_ptr + p * stride_bt_b).to(tl.int64)
                k_ptrs = (
                    k_head_base
                    + phys_blk * stride_kb
                    + n_offs[:, None].to(tl.int64) * stride_kt
                    + d_offs[None, :] * stride_kd
                )
                v_ptrs = (
                    v_head_base
                    + phys_blk * stride_vb
                    + n_offs[:, None].to(tl.int64) * stride_vt
                    + d_offs[None, :] * stride_vd
                )
            else:
                blk_idx = k_pos // KV_BLOCK_SIZE
                blk_off = k_pos % KV_BLOCK_SIZE
                phys_blk = tl.load(bt_row_ptr + blk_idx * stride_bt_b, mask=in_seq, other=0).to(tl.int64)
                k_ptrs = (
                    k_head_base
                    + phys_blk[:, None] * stride_kb
                    + blk_off[:, None].to(tl.int64) * stride_kt
                    + d_offs[None, :] * stride_kd
                )
                v_ptrs = (
                    v_head_base
                    + phys_blk[:, None] * stride_vb
                    + blk_off[:, None].to(tl.int64) * stride_vt
                    + d_offs[None, :] * stride_vd
                )

            k = tl.load(k_ptrs, mask=kv_mask, other=0.0, eviction_policy="evict_first")
            v = tl.load(v_ptrs, mask=kv_mask, other=0.0, eviction_policy="evict_first")

            qk = _fmul_rn(tl.dot(q, tl.trans(k)), sm_scale)
            causal = (k_pos[None, :] <= q_pos[:, None]) & row_valid[:, None]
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
            p_scaled = _fmul_rn(p_exp, beta[:, None]).to(q.dtype)
            acc_new = _fadd_rn(_fmul_rn(acc, alpha[:, None]), tl.dot(p_scaled, v))

            m_i = tl.where(p_valid, m_new, m_i)
            l_i = tl.where(p_valid, l_new, l_i)
            acc = tl.where(p_valid[:, None], acc_new, acc)

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
        out_tile = _fmul_rn(acc, inv_l[:, None])

        o_ptrs = (
            Out_ptr
            + tok_idx[:, None] * stride_ot
            + head_idx[:, None] * stride_oh
            + d_offs[None, :] * stride_od
        )
        tl.store(o_ptrs, out_tile.to(Out_ptr.dtype.element_ty), mask=qd_mask)

    @triton.jit
    def _fleet_kv_cache_scatter_kernel(
        K_in_ptr,
        V_in_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Slot_ptr,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_kcb, stride_kcs, stride_kch, stride_kcd,
        stride_vcb, stride_vcs, stride_vch, stride_vcd,
        KV_BLOCK_SIZE: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-arithmetic bit-exact K/V paged-cache scatter (`slot < 0` padding skipped)."""
        z64 = tl.zeros((), dtype=tl.int64)
        tok_idx = tl.program_id(0).to(tl.int64)
        slot = tl.load(Slot_ptr + tok_idx).to(tl.int64)
        if slot < 0:
            return
        head_idx = tl.program_id(1).to(tl.int64)
        blk_idx = slot // KV_BLOCK_SIZE
        blk_off = slot % KV_BLOCK_SIZE
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)

        k_src = K_in_ptr + tok_idx * (stride_kt + z64) + head_idx * (stride_kh + z64) + d_offs * (stride_kd + z64)
        v_src = V_in_ptr + tok_idx * (stride_vt + z64) + head_idx * (stride_vh + z64) + d_offs * (stride_vd + z64)
        k_dst = (
            K_cache_ptr
            + blk_idx * (stride_kcb + z64)
            + blk_off * (stride_kcs + z64)
            + head_idx * (stride_kch + z64)
            + d_offs * (stride_kcd + z64)
        )
        v_dst = (
            V_cache_ptr
            + blk_idx * (stride_vcb + z64)
            + blk_off * (stride_vcs + z64)
            + head_idx * (stride_vch + z64)
            + d_offs * (stride_vcd + z64)
        )
        if D_H == BLOCK_D:
            tl.store(k_dst, tl.load(k_src))
            tl.store(v_dst, tl.load(v_src))
        else:
            mask = d_offs < D_H
            tl.store(k_dst, tl.load(k_src, mask=mask), mask=mask)
            tl.store(v_dst, tl.load(v_src, mask=mask), mask=mask)


# ==============================================================================
# 3. Public Functional Operators & CUDAGraph-Fast Dispatch
# ==============================================================================


def _launch_paged_attn_cuda_core(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    num_seqs: int,
    max_query_len: int,
    H_q: int,
    H_kv: int,
    D_h: int,
    kv_block_size: int,
    scale: float,
    sk0: int, sk1: int, sk2: int, sk3: int,
    sv0: int, sv1: int, sv2: int, sv3: int,
    kv_stride_spec: tuple[int, ...],
    kv_ptr_or: int,
) -> None:
    G = H_q // H_kv
    # Keep BLOCK_M < 64 (`32` for prefill/mixed, `16` for pure decode) so BOTH Hopper (sm_90)
    # and Blackwell (sm_100) stay strictly in `mma.sync.aligned.m16n8k16` (HMMA AtomClass_0).
    block_m = 32 if (max_query_len > 1 and G <= 16) else 16
    g_stride = min(G, 16)
    q_per_cta = block_m // g_stride
    num_g_chunks = (G + 15) // 16
    block_d = _next_pow2(D_h, min_val=16)
    num_q_tiles = (max_query_len + q_per_cta - 1) // q_per_cta

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    sm_num, _ = _get_dev_meta(q.device)
    n_stages = 3 if (sm_num >= 100 and block_d <= 128) else 2
    g2 = H_kv * num_g_chunks
    stream_id = _get_raw_stream(dev_idx)
    aligned = (
        (
            q.data_ptr()
            | kv_ptr_or
            | out.data_ptr()
            | cu_seqlens_q.data_ptr()
            | seq_lens.data_ptr()
            | block_table.data_ptr()
        )
        & 15
    ) == 0

    sq0, sq1, sq2 = q.stride(0), q.stride(1), q.stride(2)
    so0, so1, so2 = out.stride(0), out.stride(1), out.stride(2)
    sbt0, sbt1 = block_table.stride(0), block_table.stride(1)
    stride_spec = (
        _int_spec(sq0), _int_spec(sq1), _int_spec(sq2),
        *kv_stride_spec,
        _int_spec(so0), _int_spec(so1), _int_spec(so2),
        _int_spec(sbt0), _int_spec(sbt1),
    )
    ck_key = (
        "paged_attn",
        dev_idx,
        q.dtype,
        key_cache.dtype,
        value_cache.dtype,
        out.dtype,
        cu_seqlens_q.dtype,
        seq_lens.dtype,
        block_table.dtype,
        G,
        g_stride,
        q_per_cta,
        num_g_chunks,
        kv_block_size,
        block_m,
        D_h,
        block_d,
        n_stages,
        stride_spec,
    )
    args = (
        q,
        key_cache,
        value_cache,
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        sq0, sq1, sq2,
        sk0, sk1, sk2, sk3,
        sv0, sv1, sv2, sv3,
        so0, so1, so2,
        sbt0, sbt1,
        scale,
        G,
        g_stride,
        q_per_cta,
        num_g_chunks,
        kv_block_size,
        block_m,
        CANONICAL_ATTENTION_BLOCK_SIZE,
        D_h,
        block_d,
    )
    if not _try_fast_launch(_VLLM_CK_CACHE, ck_key, num_seqs, num_q_tiles, g2, stream_id, aligned, args):
        capturing = _is_stream_capturing()
        ck = _fleet_paged_attn_kernel[(num_seqs, num_q_tiles, g2)](
            q,
            key_cache,
            value_cache,
            out,
            cu_seqlens_q,
            seq_lens,
            block_table,
            sq0, sq1, sq2,
            sk0, sk1, sk2, sk3,
            sv0, sv1, sv2, sv3,
            so0, so1, so2,
            sbt0, sbt1,
            scale,
            G_LEN=G,
            G_STRIDE=g_stride,
            Q_PER_CTA=q_per_cta,
            NUM_G_CHUNKS=num_g_chunks,
            KV_BLOCK_SIZE=kv_block_size,
            BLOCK_M=block_m,
            BLOCK_N=CANONICAL_ATTENTION_BLOCK_SIZE,
            D_H=D_h,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=n_stages,
        )
        _cache_fast_launcher(_VLLM_CK_CACHE, ck_key, ck, capturing, aligned=aligned)


def _launch_kv_cache_scatter_cuda(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    n_slots: int,
    H_kv: int,
    D_h: int,
    kv_block_size: int,
    sk0: int, sk1: int, sk2: int, sk3: int,
    sv0: int, sv1: int, sv2: int, sv3: int,
    kv_stride_spec: tuple[int, ...],
    kv_ptr_or: int,
) -> None:
    if n_slots <= 0 or H_kv <= 0 or D_h <= 0:
        return
    block_d = _next_pow2(D_h, min_val=16)
    nw = 2 if block_d <= 128 else 4
    dev_idx = key.device.index if key.device.index is not None else torch.cuda.current_device()
    stream_id = _get_raw_stream(dev_idx)
    aligned = ((key.data_ptr() | value.data_ptr() | kv_ptr_or | slot_mapping.data_ptr()) & 15) == 0
    skt, skh, skd = key.stride(0), key.stride(1), key.stride(2)
    svt, svh, svd = value.stride(0), value.stride(1), value.stride(2)
    in_spec = (
        _int_spec(skt), _int_spec(skh), _int_spec(skd),
        _int_spec(svt), _int_spec(svh), _int_spec(svd),
    )
    ck_key = (
        "kv_scatter",
        dev_idx,
        key.dtype,
        slot_mapping.dtype,
        kv_block_size,
        D_h,
        block_d,
        nw,
        in_spec,
        kv_stride_spec,
    )
    args = (
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        skt, skh, skd,
        svt, svh, svd,
        sk0, sk1, sk2, sk3,
        sv0, sv1, sv2, sv3,
        kv_block_size,
        D_h,
        block_d,
    )
    if not _try_fast_launch(_VLLM_CK_CACHE, ck_key, n_slots, H_kv, 1, stream_id, aligned, args):
        capturing = _is_stream_capturing()
        ck = _fleet_kv_cache_scatter_kernel[(n_slots, H_kv)](
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            skt, skh, skd,
            svt, svh, svd,
            sk0, sk1, sk2, sk3,
            sv0, sv1, sv2, sv3,
            KV_BLOCK_SIZE=kv_block_size,
            D_H=D_h,
            BLOCK_D=block_d,
            num_warps=nw,
        )
        _cache_fast_launcher(_VLLM_CK_CACHE, ck_key, ck, capturing, aligned=aligned)


def fleet_packed_paged_attention_forward(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    sm_scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Execute unified batch- and fleet-invariant packed-prefill / paged-decode GQA attention.

    Args:
        q: `[num_tokens, H_q, D_h]` query tensor (`bf16` or `fp16`).
        key_cache: `[num_blocks, block_size, H_kv, D_h]` paged key cache view.
        value_cache: `[num_blocks, block_size, H_kv, D_h]` paged value cache view.
        cu_seqlens_q: `[num_seqs + 1]` int32 cumulative query lengths.
        seq_lens: `[num_seqs]` int32 total KV lengths (context + query) per sequence.
        block_table: `[num_seqs, max_blocks_per_seq]` int32 physical KV block IDs.
        max_query_len: maximum query length among sequences in the batch (`1` for decode).
        sm_scale: optional softmax scale (defaults to `1 / sqrt(D_h)`).
        out: optional pre-allocated `[num_tokens, H_q, D_h]` output tensor.
    """
    num_tokens, H_q, D_h = q.shape
    _, kv_block_size, H_kv, D_kv = key_cache.shape
    assert D_h == D_kv, f"Head dim mismatch: q={D_h} vs k={D_kv}"
    assert H_q % H_kv == 0, f"H_q={H_q} must be divisible by H_kv={H_kv}"

    scale = float(1.0 / math.sqrt(D_h)) if sm_scale is None else float(sm_scale)
    if out is None:
        out = torch.empty_like(q)
    num_seqs = int(cu_seqlens_q.shape[0]) - 1
    if num_tokens == 0 or num_seqs <= 0 or max_query_len <= 0:
        return out

    if not q.is_cuda or not HAS_TRITON:
        return _cpu_canonical_packed_paged_attention(
            q, key_cache, value_cache, cu_seqlens_q, seq_lens, block_table, scale, out
        )

    sk0, sk1, sk2, sk3 = key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3)
    sv0, sv1, sv2, sv3 = value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3)
    kv_stride_spec = (
        _int_spec(sk0), _int_spec(sk1), _int_spec(sk2), _int_spec(sk3),
        _int_spec(sv0), _int_spec(sv1), _int_spec(sv2), _int_spec(sv3),
    )
    _launch_paged_attn_cuda_core(
        q,
        key_cache,
        value_cache,
        out,
        cu_seqlens_q,
        seq_lens,
        block_table,
        num_seqs,
        int(max_query_len),
        H_q,
        H_kv,
        D_h,
        kv_block_size,
        scale,
        sk0, sk1, sk2, sk3,
        sv0, sv1, sv2, sv3,
        kv_stride_spec,
        key_cache.data_ptr() | value_cache.data_ptr(),
    )
    return out


def fleet_vllm_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    CUDAGraph-safe batch- & fleet-invariant linear `x @ weight.T (+ bias)` for `vLLM`.

    Delegates directly to `_unified_gemm_dispatch(..., b_transposed=True)` so warmed
    `_FAST_TUNER_BEST`, `_TMA_BEST_CACHE`, and `_LARGE_NARROW_BEST` (including `tcgen05`
    on `sm_100a` and direct compiled-kernel launchers) are captured cleanly inside `vLLM`
    `PIECEWISE` and `FULL` `CUDA Graph`s.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = x.reshape(math.prod(orig_shape[:-1]), K)
    out_2d = _unified_gemm_dispatch(x_2d, weight, b_transposed=True, bias=bias)
    return out_2d.reshape(*orig_shape[:-1], N)


# ==============================================================================
# 4. `torch.library.custom_op` Wrappers (Zero Graph Breaks in `torch.compile`)
# ==============================================================================

_CUSTOM_OPS_REGISTERED = False
_CUSTOM_OPS_LOCK = threading.RLock()


def _ensure_custom_ops() -> None:
    """Register opaque `torch.library.custom_op` wrappers for `vLLM` `torch.compile`."""
    global _CUSTOM_OPS_REGISTERED
    with _CUSTOM_OPS_LOCK:
        if _CUSTOM_OPS_REGISTERED:
            return
        if not hasattr(torch.library, "custom_op"):
            _CUSTOM_OPS_REGISTERED = True
            return

        @torch.library.custom_op("fleet_invariant_ops::vllm_linear", mutates_args=())
        def _op_vllm_linear(
            x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            return fleet_vllm_linear(x, weight, bias)

        @_op_vllm_linear.register_fake
        def _fake_vllm_linear(
            x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], weight.shape[0]))

        @torch.library.custom_op("fleet_invariant_ops::vllm_rmsnorm", mutates_args=())
        def _op_vllm_rmsnorm(
            x: torch.Tensor, weight: torch.Tensor | None, eps: float
        ) -> torch.Tensor:
            return batch_invariant_rmsnorm(x, (x.shape[-1],), weight, float(eps))

        @_op_vllm_rmsnorm.register_fake
        def _fake_vllm_rmsnorm(
            x: torch.Tensor, weight: torch.Tensor | None, eps: float
        ) -> torch.Tensor:
            return torch.empty_like(x, memory_format=torch.contiguous_format)

        @torch.library.custom_op("fleet_invariant_ops::vllm_fused_add_rmsnorm", mutates_args=())
        def _op_vllm_fused_add_rmsnorm(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor | None,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return batch_invariant_fused_add_rmsnorm(x, residual, weight, float(eps))

        @_op_vllm_fused_add_rmsnorm.register_fake
        def _fake_vllm_fused_add_rmsnorm(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor | None,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty_like(x, memory_format=torch.contiguous_format),
                torch.empty_like(residual, memory_format=torch.contiguous_format),
            )

        @torch.library.custom_op(
            "fleet_invariant_ops::vllm_fused_add_rmsnorm_inplace",
            mutates_args=("x", "residual"),
        )
        def _op_vllm_fused_add_rmsnorm_inplace(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor | None,
            eps: float,
        ) -> None:
            batch_invariant_fused_add_rmsnorm(
                x, residual, weight, float(eps), out=x, residual_out=residual
            )

        @_op_vllm_fused_add_rmsnorm_inplace.register_fake
        def _fake_vllm_fused_add_rmsnorm_inplace(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor | None,
            eps: float,
        ) -> None:
            return None

        @torch.library.custom_op("fleet_invariant_ops::vllm_silu_and_mul", mutates_args=())
        def _op_vllm_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
            return batch_invariant_swiglu(x)

        @_op_vllm_silu_and_mul.register_fake
        def _fake_vllm_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

        @torch.library.custom_op("fleet_invariant_ops::vllm_fused_qk_rmsnorm", mutates_args=())
        def _op_vllm_fused_qk_rmsnorm(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            q_size: int,
            kv_size: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return batch_invariant_fused_qk_rmsnorm(
                qkv, q_weight, k_weight, int(q_size), int(kv_size), float(eps)
            )

        @_op_vllm_fused_qk_rmsnorm.register_fake
        def _fake_vllm_fused_qk_rmsnorm(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            q_size: int,
            kv_size: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prefix = qkv.shape[:-1]
            return (
                qkv.new_empty((*prefix, int(q_size))),
                qkv.new_empty((*prefix, int(kv_size))),
            )

        _CUSTOM_OPS_REGISTERED = True


def _call_vllm_linear_op(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return torch.ops.fleet_invariant_ops.vllm_linear(x, weight, bias)


def _call_vllm_rmsnorm_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if residual is None:
        return torch.ops.fleet_invariant_ops.vllm_rmsnorm(x, weight, float(eps))
    need_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or residual.requires_grad
        or (weight is not None and weight.requires_grad)
    )
    if (
        not need_grad
        and x.shape == residual.shape
        and x.is_contiguous()
        and residual.is_contiguous()
    ):
        torch.ops.fleet_invariant_ops.vllm_fused_add_rmsnorm_inplace(x, residual, weight, float(eps))
        return x, residual
    return torch.ops.fleet_invariant_ops.vllm_fused_add_rmsnorm(x, residual, weight, float(eps))


# ==============================================================================
# 5. Pre-Capture GEMM Autotune Warmup
# ==============================================================================

# Cover every (_m_bucket, m >= 32, m_sp in {1, 16, 0}) dispatch/specialization tier
# with exact bucket-ceiling M values ordered first so autotuning benchmarks canonical M sizes
# and dynamic prefill/decode batches incur ZERO mid-inference Triton JIT compilations.
DEFAULT_WARMUP_M_BUCKETS: tuple[int, ...] = (
    1,
    4,
    15, 16,
    31, 32,
    63, 64,
    127, 128,
    191, 192,
    255, 256,
    511, 512,
    1023, 1024,
    2047, 2048,
    4095, 4096,
    8191, 8192,
)


def _dedup_warmup_m_buckets(m_buckets: Sequence[int]) -> list[int]:
    """Order exact bucket-ceiling 16-aligned `M` first inside each tier so autotuning benchmarks canonical `M`."""
    seen_tiers: set[tuple[int, bool, int]] = set()
    unique_m: list[int] = []
    for m_raw in sorted(
        {int(m) for m in m_buckets if int(m) > 0},
        key=lambda m: (
            _m_bucket(m),
            m >= 32,
            0 if m == _m_bucket(m) else 1,
            0 if (m == 1 or (m & 15) == 0) else 1,
            m,
        ),
    ):
        tier = (_m_bucket(m_raw), m_raw >= 32, _int_spec(m_raw))
        if tier not in seen_tiers:
            seen_tiers.add(tier)
            unique_m.append(m_raw)
    return unique_m


def _warmup_stats_dict(warmed: int) -> dict[str, int]:
    return {
        "warmed_pairs": warmed,
        "fast_tuner_entries": len(_FAST_TUNER_BEST),
        "tma_n1_entries": len(_TMA_BEST_CACHE),
        "large_narrow_entries": len(_LARGE_NARROW_BEST),
    }


def warmup_vllm_gemm_cache(
    shapes: Sequence[tuple[int, int, torch.dtype, bool]],
    m_buckets: Sequence[int] = DEFAULT_WARMUP_M_BUCKETS,
    device: torch.device | str = "cuda",
) -> dict[str, int]:
    """
    Warm up `gemm.py` autotuner caches (`_FAST_TUNER_BEST`, `_TMA_BEST_CACHE`,
    `_LARGE_NARROW_BEST`) on all `(M_bucket, K, N)` shapes before `vLLM` captures
    its `CUDA Graph` buckets using single reusable `w_buf` and `x_buf` allocations.
    """
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not HAS_TRITON:
        return {"warmed_pairs": 0}

    init_fleet_invariant_ops(dev)
    unique_shapes = sorted(set(shapes), key=lambda s: (s[0], s[1], str(s[2]), s[3]))
    unique_m = _dedup_warmup_m_buckets(m_buckets)
    if not unique_shapes or not unique_m:
        return _warmup_stats_dict(0)

    by_dtype: dict[torch.dtype, list[tuple[int, int, bool]]] = {}
    for K, N, dtype, has_bias in unique_shapes:
        by_dtype.setdefault(dtype, []).append((K, N, has_bias))

    warmed = 0
    with torch.inference_mode():
        for dtype, dt_shapes in by_dtype.items():
            needed_m = [m for _K, N, _hb in dt_shapes for m in unique_m if not (N >= 65536 and m > 512)]
            if not needed_m:
                continue
            max_K = max(K for K, _N, _hb in dt_shapes)
            max_N = max(N for _K, N, _hb in dt_shapes)
            max_m = max(needed_m)
            max_b_N = max((N for _K, N, hb in dt_shapes if hb), default=0)

            w_buf = torch.empty((max_N, max_K), device=dev, dtype=dtype).normal_(0.0, 0.02)
            x_buf = torch.empty((max_m, max_K), device=dev, dtype=dtype).normal_(0.0, 0.02)
            b_buf = torch.zeros((max_b_N,), device=dev, dtype=dtype) if max_b_N > 0 else None
            w_flat = w_buf.view(-1)
            x_flat = x_buf.view(-1)

            for K, N, has_bias in dt_shapes:
                w = w_flat[: N * K].view(N, K)
                b = b_buf[:N] if (has_bias and b_buf is not None) else None
                for m in unique_m:
                    if N >= 65536 and m > 512:
                        continue
                    x = x_flat[: m * K].view(m, K)
                    prev_ft = len(_FAST_TUNER_BEST)
                    _unified_gemm_dispatch(x, w, b_transposed=True, bias=b)
                    if len(_FAST_TUNER_BEST) > prev_ft:
                        _unified_gemm_dispatch(x, w, b_transposed=True, bias=b)
                    warmed += 1
            del w_buf, x_buf, b_buf
        torch.cuda.synchronize(dev)

    return _warmup_stats_dict(warmed)


def warmup_vllm_gemm_cache_from_model(
    model: torch.nn.Module,
    capture_sizes: Sequence[int] | None = None,
) -> dict[str, int]:
    """
    Discover all linear `(K, N, dtype, has_bias)` shapes in a `vLLM` model and warm up GEMM
    caches directly against existing on-GPU `mod.weight` tensors (zero weight allocations!).
    """
    if not torch.cuda.is_available() or not HAS_TRITON:
        return {"warmed_pairs": 0}

    sample_weights: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}
    sample_biases: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
    by_group: dict[tuple[torch.dtype, torch.device], set[tuple[int, int, bool]]] = {}

    for mod in model.modules():
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 2 or not w.is_cuda:
            continue
        if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            continue
        cls_name = type(mod).__name__
        if "Embedding" in cls_name and "LMHead" not in cls_name:
            continue
        N, K = int(w.shape[0]), int(w.shape[1])
        w_key = (N, K, w.dtype, w.device)
        if w_key not in sample_weights or (not sample_weights[w_key].is_contiguous() and w.is_contiguous()):
            sample_weights[w_key] = w.detach()
        bias = getattr(mod, "bias", None)
        has_bias = isinstance(bias, torch.Tensor)
        if has_bias and bias.dtype == w.dtype and bias.device == w.device and bias.numel() == N:
            sample_biases.setdefault((N, w.dtype, w.device), bias.detach().view(N))
        by_group.setdefault((w.dtype, w.device), set()).add((K, N, has_bias))

    if not by_group:
        return {"warmed_pairs": 0}

    buckets: list[int] = list(DEFAULT_WARMUP_M_BUCKETS)
    if capture_sizes:
        buckets.extend(int(s) for s in capture_sizes if int(s) > 0)
    unique_m = _dedup_warmup_m_buckets(buckets)
    if not unique_m:
        return _warmup_stats_dict(0)

    warmed = 0
    seen_devs: set[torch.device] = set()
    with torch.inference_mode():
        for (dtype, dev), shape_set in sorted(by_group.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            if dev not in seen_devs:
                init_fleet_invariant_ops(dev)
                seen_devs.add(dev)
            dt_shapes = sorted(shape_set)
            needed_m = [m for _K, N, _hb in dt_shapes for m in unique_m if not (N >= 65536 and m > 512)]
            if not needed_m:
                continue
            max_K = max(K for K, _N, _hb in dt_shapes)
            max_m = max(needed_m)
            missing_b_N = max(
                (N for _K, N, hb in dt_shapes if hb and (N, dtype, dev) not in sample_biases),
                default=0,
            )
            x_buf = torch.empty((max_m, max_K), device=dev, dtype=dtype).normal_(0.0, 0.02)
            b_fallback = torch.zeros((missing_b_N,), device=dev, dtype=dtype) if missing_b_N > 0 else None
            x_flat = x_buf.view(-1)

            for K, N, has_bias in dt_shapes:
                w = sample_weights[(N, K, dtype, dev)]
                b = (
                    sample_biases.get((N, dtype, dev), b_fallback[:N] if b_fallback is not None else None)
                    if has_bias
                    else None
                )
                for m in unique_m:
                    if N >= 65536 and m > 512:
                        continue
                    x = x_flat[: m * K].view(m, K)
                    prev_ft = len(_FAST_TUNER_BEST)
                    _unified_gemm_dispatch(x, w, b_transposed=True, bias=b)
                    if len(_FAST_TUNER_BEST) > prev_ft:
                        _unified_gemm_dispatch(x, w, b_transposed=True, bias=b)
                    warmed += 1
            del x_buf, b_fallback

        for dev in seen_devs:
            torch.cuda.synchronize(dev)

    return _warmup_stats_dict(warmed)


# ==============================================================================
# 6. `vLLM` Hook Lifecycle (`enable_vllm_fleet_invariant_mode`)
# ==============================================================================

_VLLM_LOCK = threading.RLock()
_VLLM_MODE_ENABLED: bool = False
_VLLM_PATCHES: list[tuple[Any, str, Any]] = []
_VLLM_CLEANUP_CBS: list[Callable[[], None]] = []
_VLLM_ENV_SAVED: dict[str, str | None] = {}
_VLLM_FP32_SAVED: dict[str, Any] = {}
_VLLM_USED_BASE_MODE: bool = False


def is_vllm_fleet_invariant_mode_enabled() -> bool:
    """Return True iff `fleet-invariant-ops` `vLLM` hooks are currently active."""
    return _VLLM_MODE_ENABLED


def _save_and_patch(obj: Any, attr: str, replacement: Any) -> None:
    if hasattr(obj, attr):
        _VLLM_PATCHES.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, replacement)


def _set_env_with_restore(key: str, val: str, *, force: bool = False) -> None:
    if key not in _VLLM_ENV_SAVED:
        _VLLM_ENV_SAVED[key] = os.environ.get(key)
    if force or key not in os.environ:
        os.environ[key] = val


def _patch_unquantized_apply(cls_obj: Any, label: str, hooked: list[str]) -> None:
    orig_apply = cls_obj.apply

    def _fleet_apply(
        self: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return _call_vllm_linear_op(x, layer.weight, bias)
        return orig_apply(self, layer, x, bias)

    _save_and_patch(cls_obj, "apply", _fleet_apply)
    hooked.append(label)


_ALLOWED_QWEN3_ATTN_ATTRS: frozenset[str] = frozenset(
    {
        "qkv_proj",
        "q_size",
        "kv_size",
        "head_dim",
        "num_heads",
        "num_kv_heads",
        "q_norm",
        "k_norm",
        "rotary_emb",
        "attn",
        "o_proj",
    }
)


def _is_standard_qwen3_attn_forward(fn: Any) -> bool:
    """Verify via signature + AST that `Qwen3Attention.forward` is standard QKV -> QK-Norm -> RoPE -> Attn -> O."""
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        req_names = [
            p.name
            for p in params
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if req_names != ["self", "positions", "hidden_states"]:
            return False
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except Exception:
        return False

    seen_self_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            seen_self_attrs.add(node.attr)
    if not seen_self_attrs.issubset(_ALLOWED_QWEN3_ATTN_ATTRS):
        return False
    required = {"qkv_proj", "q_size", "kv_size", "head_dim", "q_norm", "k_norm", "rotary_emb", "attn", "o_proj"}
    return required.issubset(seen_self_attrs)


def _patch_qwen3_qk_norm_attention(cls_attn_mod: Any, label: str, hooked: list[str]) -> None:
    orig_fwd = getattr(cls_attn_mod, "forward", None)
    if not callable(orig_fwd) or not _is_standard_qwen3_attn_forward(orig_fwd):
        return

    def _fleet_qwen3_attn_forward(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        q_norm = getattr(self, "q_norm", None)
        k_norm = getattr(self, "k_norm", None)
        if (
            args
            or kwargs
            or q_norm is None
            or k_norm is None
            or getattr(q_norm, "variance_size_override", None) is not None
            or getattr(k_norm, "variance_size_override", None) is not None
            or not getattr(q_norm, "pass_weight", getattr(q_norm, "has_weight", True))
            or not getattr(k_norm, "pass_weight", getattr(k_norm, "has_weight", True))
            or getattr(q_norm, "weight", None) is None
            or getattr(k_norm, "weight", None) is None
            or q_norm.weight.numel() != self.head_dim
            or k_norm.weight.numel() != self.head_dim
            or self.q_size <= 0
            or self.kv_size <= 0
            or self.q_size % self.head_dim != 0
            or self.kv_size % self.head_dim != 0
            or q_norm.variance_epsilon != k_norm.variance_epsilon
        ):
            return orig_fwd(self, positions, hidden_states, *args, **kwargs)
        qkv, _ = self.qkv_proj(hidden_states)
        v = qkv.narrow(-1, self.q_size + self.kv_size, self.kv_size)
        q, k = torch.ops.fleet_invariant_ops.vllm_fused_qk_rmsnorm(
            qkv,
            q_norm.weight,
            k_norm.weight,
            self.q_size,
            self.kv_size,
            q_norm.variance_epsilon,
        )
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output

    _save_and_patch(cls_attn_mod, "forward", _fleet_qwen3_attn_forward)
    hooked.append(label)


def _make_rms_forward(orig_fn: Any) -> Any:
    def _fleet_rms_forward(
        self: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if getattr(self, "variance_size_override", None) is not None:
            return orig_fn(self, x, residual)
        pass_w = (
            getattr(self, "pass_weight_add", getattr(self, "has_weight", True))
            if residual is not None
            else getattr(self, "pass_weight", getattr(self, "has_weight", True))
        )
        w = self.weight.data if (pass_w and self.weight is not None) else None
        return _call_vllm_rmsnorm_op(x, w, float(self.variance_epsilon), residual=residual)

    return _fleet_rms_forward


def _patch_rope_float64_cache(cls_rope: Any) -> list[str]:
    """Wrap `RotaryEmbedding` cache builders so `cos`/`sin` evaluate in `float64` on CPU."""
    patched: list[str] = []
    orig_inv_freq = getattr(cls_rope, "_compute_inv_freq", None)
    if callable(orig_inv_freq):
        def _fleet_compute_inv_freq(self: Any, base: float, *args: Any, **kwargs: Any) -> torch.Tensor:
            if not args and not kwargs and type(self) is cls_rope and hasattr(self, "rotary_dim"):
                rdim = int(self.rotary_dim)
                return 1.0 / (
                    float(base)
                    ** (torch.arange(0, rdim, 2, dtype=torch.float64, device="cpu") / float(rdim))
                )
            with torch.device("cpu"):
                return orig_inv_freq(self, base, *args, **kwargs).to(device="cpu", dtype=torch.float64)

        _save_and_patch(cls_rope, "_compute_inv_freq", _fleet_compute_inv_freq)
        patched.append("RotaryEmbedding._compute_inv_freq(fp64_cpu)")

    orig_cos_sin = getattr(cls_rope, "_compute_cos_sin_cache", None)
    if callable(orig_cos_sin):
        def _fleet_compute_cos_sin_cache(self: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
            try:
                target_dev = torch.empty(0).device
            except Exception:
                target_dev = torch.device("cpu")
            existing = getattr(self, "cos_sin_cache", None)
            if isinstance(existing, torch.Tensor):
                out_dtype = existing.dtype
                out_dev = existing.device
            else:
                out_dtype = (
                    self._cos_sin_cache_dtype
                    if isinstance(getattr(self, "_cos_sin_cache_dtype", None), torch.dtype)
                    else torch.float32
                )
                out_dev = target_dev

            if (
                not args
                and not kwargs
                and hasattr(self, "max_position_embeddings")
                and (hasattr(self, "_compute_inv_freq") or (hasattr(self, "rotary_dim") and hasattr(self, "base")))
            ):
                if hasattr(self, "_compute_inv_freq"):
                    with torch.device("cpu"):
                        inv_freq = self._compute_inv_freq(self.base).to(device="cpu", dtype=torch.float64)
                else:
                    rdim = int(self.rotary_dim)
                    inv_freq = 1.0 / (
                        float(self.base)
                        ** (torch.arange(0, rdim, 2, dtype=torch.float64, device="cpu") / float(rdim))
                    )
                t = torch.arange(int(self.max_position_embeddings), dtype=torch.float64, device="cpu")
                freqs = torch.outer(t, inv_freq)
                cache_f64 = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
                return cache_f64.to(dtype=out_dtype, device=out_dev)

            with torch.device("cpu"):
                raw = orig_cos_sin(self, *args, **kwargs)
            return raw.to(device=out_dev)

        _save_and_patch(cls_rope, "_compute_cos_sin_cache", _fleet_compute_cos_sin_cache)
        patched.append("RotaryEmbedding._compute_cos_sin_cache(fp64_cpu)")
    return patched


def _verify_runner_triton_attn_impl(
    runner: Any,
    expected_impl_cls: type[Any] | None,
    attn_type_enum: Any,
) -> None:
    """Verify inside `GPUModelRunner.capture_model` that eligible decoder attention layers run `TritonAttentionImpl`."""
    if expected_impl_cls is None:
        return
    model = getattr(runner, "model", None)
    model_id = id(model) if model is not None else None
    if getattr(runner, "_fio_attn_verified", False) and getattr(runner, "_fio_attn_verified_model_id", None) == model_id:
        return

    candidates: list[tuple[str, Any]] = []
    if isinstance(model, torch.nn.Module):
        for name, mod in model.named_modules():
            if hasattr(mod, "impl") and hasattr(mod, "attn_type"):
                candidates.append((name or type(mod).__name__, mod))

    comp_cfg = getattr(getattr(runner, "vllm_config", None), "compilation_config", None)
    static_ctx = getattr(comp_cfg, "static_forward_context", None) if comp_cfg is not None else None
    if isinstance(static_ctx, dict):
        for name, mod in static_ctx.items():
            if hasattr(mod, "impl") and hasattr(mod, "attn_type"):
                candidates.append((str(name), mod))

    for layer_name, mod in candidates:
        attn_t = getattr(mod, "attn_type", None)
        is_decoder = (
            (attn_type_enum is not None and attn_t == attn_type_enum.DECODER)
            or str(attn_t).endswith("DECODER")
        )
        if not is_decoder:
            continue
        if getattr(mod, "use_mla", False) or getattr(mod, "use_sparse", False):
            continue
        kv_dt = str(getattr(mod, "kv_cache_dtype", "auto"))
        if kv_dt not in ("auto", "bfloat16", "float16"):
            continue
        impl = getattr(mod, "impl", None)
        if impl is not None and not isinstance(impl, expected_impl_cls):
            raise RuntimeError(
                f"vllm_fleet_invariant_mode requires {expected_impl_cls.__name__} on decoder attention "
                f"layer '{layer_name}', but found {type(impl).__name__}. Ensure TRITON_ATTN is active."
            )

    with suppress(Exception):
        runner._fio_attn_verified = True
        runner._fio_attn_verified_model_id = model_id


def enable_vllm_fleet_invariant_mode(
    *,
    force_in_process_v1: bool = True,
    disable_flashinfer_sampler: bool = True,
    prewarm_before_cudagraph_capture: bool = True,
) -> dict[str, Any]:
    """
    Enable `fleet-invariant-ops` end-to-end inside `vLLM` with full `CUDA Graph` support.

    Returns a metadata dict describing which hooks were installed.
    """
    global _VLLM_MODE_ENABLED, _VLLM_USED_BASE_MODE
    with _VLLM_LOCK:
        if _VLLM_MODE_ENABLED:
            return {"already_enabled": True}

        _ensure_custom_ops()
        was_enabled = is_batch_invariant_mode_enabled()
        if not was_enabled:
            enable_batch_invariant_mode()
        _VLLM_USED_BASE_MODE = not was_enabled

        # Disable TF32 & reduced-precision BF16/FP16 reductions for cross-chip parity
        if torch.cuda.is_available():
            _VLLM_FP32_SAVED["allow_bf16_rpr"] = (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            )
            _VLLM_FP32_SAVED["allow_fp16_rpr"] = (
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            )
            for attr in ("allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"):
                try:
                    setattr(torch.backends.cuda.matmul, attr, (False, False))
                except Exception:
                    setattr(torch.backends.cuda.matmul, attr, False)
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                _VLLM_FP32_SAVED["fp32_precision"] = torch.backends.cuda.matmul.fp32_precision
                torch.backends.cuda.matmul.fp32_precision = "ieee"
            elif hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                _VLLM_FP32_SAVED["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False

        _set_env_with_restore("VLLM_ATTENTION_BACKEND", "TRITON_ATTN", force=True)
        if force_in_process_v1:
            _set_env_with_restore("VLLM_ENABLE_V1_MULTIPROCESSING", "0", force=True)
        if disable_flashinfer_sampler:
            _set_env_with_restore("VLLM_USE_FLASHINFER_SAMPLER", "0", force=True)
        _set_env_with_restore("VLLM_USE_AOT_COMPILE", "0", force=True)

        hooked: list[str] = ["aten_ops"]

        try:
            import vllm.model_executor.layers.linear as vllm_linear_mod
        except Exception:
            vllm_linear_mod = None
        if vllm_linear_mod is not None and hasattr(vllm_linear_mod, "UnquantizedLinearMethod"):
            _patch_unquantized_apply(
                vllm_linear_mod.UnquantizedLinearMethod, "UnquantizedLinearMethod.apply", hooked
            )

        try:
            import vllm.model_executor.layers.vocab_parallel_embedding as vllm_emb_mod
        except Exception:
            vllm_emb_mod = None
        if vllm_emb_mod is not None and hasattr(vllm_emb_mod, "UnquantizedEmbeddingMethod"):
            _patch_unquantized_apply(
                vllm_emb_mod.UnquantizedEmbeddingMethod, "UnquantizedEmbeddingMethod.apply", hooked
            )

        try:
            import vllm.model_executor.layers.layernorm as vllm_ln_mod
        except Exception:
            vllm_ln_mod = None
        if vllm_ln_mod is not None and hasattr(vllm_ln_mod, "RMSNorm"):
            cls_rms = vllm_ln_mod.RMSNorm
            _save_and_patch(cls_rms, "forward_cuda", _make_rms_forward(cls_rms.forward_cuda))
            _save_and_patch(cls_rms, "forward_native", _make_rms_forward(cls_rms.forward_native))
            hooked.append("RMSNorm.forward_cuda+forward_native")

        try:
            import vllm.model_executor.determinism.batch_invariant as vllm_bi_mod
        except Exception:
            vllm_bi_mod = None
        if vllm_bi_mod is not None:
            _save_and_patch(vllm_bi_mod, "linear_batch_invariant", _call_vllm_linear_op)
            _save_and_patch(vllm_bi_mod, "mm_batch_invariant", batch_invariant_mm)
            _save_and_patch(vllm_bi_mod, "addmm_batch_invariant", batch_invariant_addmm)
            _save_and_patch(vllm_bi_mod, "bmm_batch_invariant", batch_invariant_bmm)
            _save_and_patch(vllm_bi_mod, "rms_norm_batch_invariant", _call_vllm_rmsnorm_op)
            _save_and_patch(vllm_bi_mod, "log_softmax", batch_invariant_log_softmax)
            _save_and_patch(vllm_bi_mod, "softmax", batch_invariant_softmax)
            _save_and_patch(vllm_bi_mod, "mean_dim", batch_invariant_mean)
            hooked.append("vllm.determinism.batch_invariant")

        cls_attn: type[Any] | None = None
        cls_triton_backend: type[Any] | None = None
        try:
            import vllm.v1.attention.backends.triton_attn as vllm_triton_attn_mod
            from vllm.v1.attention.backend import AttentionType
        except Exception:
            vllm_triton_attn_mod = None
            AttentionType = None  # type: ignore[assignment]

        if vllm_triton_attn_mod is not None:
            cls_triton_backend = getattr(vllm_triton_attn_mod, "TritonAttentionBackend", None)

        if vllm_triton_attn_mod is not None and hasattr(vllm_triton_attn_mod, "TritonAttentionImpl"):
            cls_attn = vllm_triton_attn_mod.TritonAttentionImpl
            orig_attn_fwd = cls_attn.forward
            orig_do_kv_update = getattr(cls_attn, "do_kv_cache_update", None)
            set_ptr_range_fn = getattr(vllm_triton_attn_mod, "set_triton_ptr_range", None)
            cached_impls: weakref.WeakSet[Any] = weakref.WeakSet()

            def _clear_cached_impl_attrs() -> None:
                for inst in list(cached_impls):
                    for attr_n in ("_fio_kv_entry", "_fio_fwd_ok", "_fio_kv_ok"):
                        with suppress(Exception):
                            delattr(inst, attr_n)
                cached_impls.clear()

            _VLLM_CLEANUP_CBS.append(_clear_cached_impl_attrs)

            def _get_cached_triton_kv_views(impl: Any, kv_cache: torch.Tensor, hs: int) -> tuple[Any, ...]:
                entry = getattr(impl, "_fio_kv_entry", None)
                kv_ptr = kv_cache.data_ptr()
                kv_sh = kv_cache.shape
                kv_st = kv_cache.stride()
                if entry is not None and entry[0] == kv_ptr and entry[1] == kv_sh and entry[2] == kv_st:
                    return entry

                kv_view = kv_cache.detach().transpose(1, 2)
                key_cache = kv_view[..., :hs]
                value_cache = kv_view[..., hs:]
                if set_ptr_range_fn is not None and getattr(impl, "_set_kv_ptr_range", False):
                    set_ptr_range_fn(kv_cache, key_cache, value_cache)
                sk0, sk1, sk2, sk3 = key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), key_cache.stride(3)
                sv0, sv1, sv2, sv3 = value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), value_cache.stride(3)
                kv_stride_spec = (
                    _int_spec(sk0), _int_spec(sk1), _int_spec(sk2), _int_spec(sk3),
                    _int_spec(sv0), _int_spec(sv1), _int_spec(sv2), _int_spec(sv3),
                )
                entry = (
                    kv_ptr,
                    kv_sh,
                    kv_st,
                    key_cache,
                    value_cache,
                    int(key_cache.shape[1]),
                    int(key_cache.shape[2]),
                    int(key_cache.shape[3]),
                    sk0, sk1, sk2, sk3,
                    sv0, sv1, sv2, sv3,
                    kv_stride_spec,
                    key_cache.data_ptr() | value_cache.data_ptr(),
                )
                with suppress(Exception):
                    impl._fio_kv_entry = entry
                    cached_impls.add(impl)
                return entry

            def _check_impl_fwd_static(impl: Any) -> bool:
                ok = getattr(impl, "_fio_fwd_ok", None)
                if ok is not None:
                    return bool(ok)
                ok = (
                    AttentionType is not None
                    and impl.attn_type == AttentionType.DECODER
                    and not getattr(impl, "_is_per_token_head_quant", False)
                    and str(getattr(impl, "kv_cache_dtype", "auto")) in ("auto", "bfloat16", "float16")
                    and getattr(impl, "alibi_slopes", None) is None
                    and getattr(impl, "sinks", None) is None
                    and getattr(impl, "logits_soft_cap", 0) in (0, 0.0, None)
                    and getattr(impl, "sliding_window", (-1, -1)) == (-1, -1)
                )
                with suppress(Exception):
                    impl._fio_fwd_ok = ok
                    cached_impls.add(impl)
                return ok

            def _check_impl_kv_static(impl: Any) -> bool:
                ok = getattr(impl, "_fio_kv_ok", None)
                if ok is not None:
                    return bool(ok)
                ok = (
                    AttentionType is not None
                    and impl.attn_type == AttentionType.DECODER
                    and not getattr(impl, "_is_per_token_head_quant", False)
                    and str(getattr(impl, "kv_cache_dtype", "auto")) in ("auto", "bfloat16", "float16")
                )
                with suppress(Exception):
                    impl._fio_kv_ok = ok
                    cached_impls.add(impl)
                return ok

            def _fleet_triton_attn_forward(
                self: Any,
                layer: torch.nn.Module,
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                kv_cache: torch.Tensor,
                attn_metadata: Any,
                output: torch.Tensor,
                output_scale: torch.Tensor | None = None,
                output_block_scale: torch.Tensor | None = None,
            ) -> torch.Tensor:
                if attn_metadata is None:
                    return output.fill_(0)

                q_dt = query.dtype
                can_use_fleet = (
                    _check_impl_fwd_static(self)
                    and output_scale is None
                    and output_block_scale is None
                    and getattr(attn_metadata, "causal", True) is True
                    and getattr(attn_metadata, "mm_prefix_range_tensor", None) is None
                    and getattr(attn_metadata, "rswa_prefix_lens", None) is None
                    and (q_dt is torch.bfloat16 or q_dt is torch.float16)
                    and kv_cache.ndim == 4
                )
                if not can_use_fleet:
                    return orig_attn_fwd(
                        self, layer, query, key, value, kv_cache,
                        attn_metadata, output, output_scale, output_block_scale,
                    )

                num_actual_tokens = int(attn_metadata.num_actual_tokens)
                hs = int(self.head_size)
                entry = _get_cached_triton_kv_views(self, kv_cache, hs)
                key_cache = entry[3]
                value_cache = entry[4]

                if not query.is_cuda or not HAS_TRITON:
                    fleet_packed_paged_attention_forward(
                        q=query[:num_actual_tokens],
                        key_cache=key_cache,
                        value_cache=value_cache,
                        cu_seqlens_q=attn_metadata.query_start_loc,
                        seq_lens=attn_metadata.seq_lens,
                        block_table=attn_metadata.block_table,
                        max_query_len=attn_metadata.max_query_len,
                        sm_scale=self.scale,
                        out=output[:num_actual_tokens],
                    )
                    return output

                cu_q = attn_metadata.query_start_loc
                num_seqs = int(cu_q.shape[0]) - 1
                max_q = int(attn_metadata.max_query_len)
                if num_actual_tokens <= 0 or num_seqs <= 0 or max_q <= 0 or kv_cache.numel() == 0:
                    return output

                _, H_q, D_h = query.shape
                kv_block_size, H_kv, D_kv = entry[5], entry[6], entry[7]
                if D_h != D_kv or H_q % H_kv != 0:
                    return orig_attn_fwd(
                        self, layer, query, key, value, kv_cache,
                        attn_metadata, output, output_scale, output_block_scale,
                    )

                _launch_paged_attn_cuda_core(
                    query,
                    key_cache,
                    value_cache,
                    output,
                    cu_q,
                    attn_metadata.seq_lens,
                    attn_metadata.block_table,
                    num_seqs,
                    max_q,
                    H_q,
                    H_kv,
                    D_h,
                    kv_block_size,
                    float(self.scale),
                    entry[8], entry[9], entry[10], entry[11],
                    entry[12], entry[13], entry[14], entry[15],
                    entry[16],
                    entry[17],
                )
                return output

            _save_and_patch(cls_attn, "forward", _fleet_triton_attn_forward)
            hooked.append("TritonAttentionImpl.forward")

            if callable(orig_do_kv_update):
                def _fleet_do_kv_cache_update(
                    self: Any,
                    layer: Any,
                    key: torch.Tensor,
                    value: torch.Tensor,
                    kv_cache: torch.Tensor,
                    slot_mapping: torch.Tensor,
                ) -> None:
                    hs = int(self.head_size)
                    k_dt = key.dtype
                    can_scatter = (
                        _check_impl_kv_static(self)
                        and (k_dt is torch.bfloat16 or k_dt is torch.float16)
                        and value.dtype is k_dt
                        and kv_cache.dtype is k_dt
                        and kv_cache.ndim == 4
                        and key.ndim == 3
                        and value.ndim == 3
                        and slot_mapping.ndim == 1
                        and key.shape == value.shape
                        and key.shape[2] == hs
                        and kv_cache.shape[3] == 2 * hs
                        and kv_cache.shape[1] == key.shape[1]
                    )
                    if not can_scatter:
                        orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)
                        return
                    if kv_cache.numel() == 0:
                        return

                    entry = _get_cached_triton_kv_views(self, kv_cache, hs)
                    key_cache = entry[3]
                    value_cache = entry[4]
                    kv_block_size = entry[5]
                    H_kv = entry[6]
                    n_slots = min(int(slot_mapping.shape[0]), int(key.shape[0]))
                    if n_slots <= 0:
                        return

                    if not kv_cache.is_cuda or not HAS_TRITON:
                        k_det = key.detach()
                        v_det = value.detach()
                        slots_list = slot_mapping[:n_slots].tolist()
                        with torch.no_grad():
                            for ti, s_raw in enumerate(slots_list):
                                s_val = int(s_raw)
                                if s_val >= 0:
                                    key_cache[s_val // kv_block_size, s_val % kv_block_size].copy_(k_det[ti])
                                    value_cache[s_val // kv_block_size, s_val % kv_block_size].copy_(v_det[ti])
                        return

                    _launch_kv_cache_scatter_cuda(
                        key,
                        value,
                        key_cache,
                        value_cache,
                        slot_mapping,
                        n_slots,
                        H_kv,
                        hs,
                        kv_block_size,
                        entry[8], entry[9], entry[10], entry[11],
                        entry[12], entry[13], entry[14], entry[15],
                        entry[16],
                        entry[17],
                    )

                _save_and_patch(cls_attn, "do_kv_cache_update", _fleet_do_kv_cache_update)
                hooked.append("TritonAttentionImpl.do_kv_cache_update")

        attn_cfg_cls = None
        for cfg_mod_name in ("vllm.config.attention", "vllm.config"):
            try:
                cfg_mod = importlib.import_module(cfg_mod_name)
                if hasattr(cfg_mod, "AttentionConfig"):
                    attn_cfg_cls = cfg_mod.AttentionConfig
                    break
            except Exception:
                attn_cfg_cls = None

        attn_backend_enum_val: Any = "TRITON_ATTN"
        for reg_mod_name in ("vllm.v1.attention.backends.registry", "vllm.attention.backends.registry"):
            try:
                reg_mod = importlib.import_module(reg_mod_name)
                enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
                if enum_cls is not None and hasattr(enum_cls, "TRITON_ATTN"):
                    attn_backend_enum_val = enum_cls.TRITON_ATTN
                    break
            except Exception:
                pass

        if attn_cfg_cls is not None and hasattr(attn_cfg_cls, "__init__"):
            orig_attn_cfg_init = attn_cfg_cls.__init__

            def _fleet_attn_cfg_init(self: Any, *args: Any, **kwargs: Any) -> None:
                orig_attn_cfg_init(self, *args, **kwargs)
                if getattr(self, "backend", None) is None:
                    try:
                        self.backend = attn_backend_enum_val
                    except Exception:
                        with suppress(Exception):
                            self.backend = "TRITON_ATTN"

            _save_and_patch(attn_cfg_cls, "__init__", _fleet_attn_cfg_init)
            hooked.append("AttentionConfig.__init__(default=TRITON_ATTN)")

        for sel_mod_name in ("vllm.v1.attention.selector", "vllm.attention.selector"):
            try:
                sel_mod = importlib.import_module(sel_mod_name)
            except Exception:
                sel_mod = None
            if sel_mod is None or not hasattr(sel_mod, "get_attn_backend"):
                continue

            cached_fn = getattr(sel_mod, "_cached_get_attn_backend", None)
            if cached_fn is not None and hasattr(cached_fn, "cache_clear"):
                cached_fn.cache_clear()
                _VLLM_CLEANUP_CBS.append(cached_fn.cache_clear)

            if cls_triton_backend is not None:
                orig_get_attn_backend = sel_mod.get_attn_backend
                try:
                    sel_sig = inspect.signature(orig_get_attn_backend)
                except Exception:
                    sel_sig = None

                def _make_selector_wrapper(orig_fn: Any, sig: inspect.Signature | None, triton_cls: type[Any]) -> Any:
                    def _fleet_get_attn_backend(*args: Any, **kwargs: Any) -> Any:
                        bargs: dict[str, Any] = {}
                        if sig is not None:
                            try:
                                bound = sig.bind_partial(*args, **kwargs)
                                bound.apply_defaults()
                                bargs = dict(bound.arguments)
                            except Exception:
                                bargs = dict(kwargs)
                        else:
                            bargs = dict(kwargs)

                        sel_cfg = bargs.get("attn_selector_config")
                        use_mla = bool(
                            bargs.get("use_mla", getattr(sel_cfg, "use_mla", False) if sel_cfg is not None else False)
                        )
                        use_sparse = bool(
                            bargs.get(
                                "use_sparse", getattr(sel_cfg, "use_sparse", False) if sel_cfg is not None else False
                            )
                        )
                        is_attn_free = bool(bargs.get("is_attention_free", False))
                        has_sink = bool(
                            bargs.get("has_sink", getattr(sel_cfg, "has_sink", False) if sel_cfg is not None else False)
                        )
                        dtype = bargs.get("dtype", getattr(sel_cfg, "dtype", None) if sel_cfg is not None else None)
                        kv_dt = str(
                            bargs.get(
                                "kv_cache_dtype",
                                getattr(sel_cfg, "kv_cache_dtype", "auto") if sel_cfg is not None else "auto",
                            )
                        )
                        attn_t = bargs.get(
                            "attn_type", getattr(sel_cfg, "attn_type", None) if sel_cfg is not None else None
                        )
                        is_decoder = (
                            attn_t is None
                            or (AttentionType is not None and attn_t == AttentionType.DECODER)
                            or str(attn_t).endswith("DECODER")
                        )
                        if (
                            not use_mla
                            and not use_sparse
                            and not is_attn_free
                            and not has_sink
                            and is_decoder
                            and dtype in (None, torch.bfloat16, torch.float16)
                            and kv_dt in ("None", "auto", "bfloat16", "float16")
                        ):
                            return triton_cls
                        return orig_fn(*args, **kwargs)

                    return _fleet_get_attn_backend

                _save_and_patch(
                    sel_mod,
                    "get_attn_backend",
                    _make_selector_wrapper(orig_get_attn_backend, sel_sig, cls_triton_backend),
                )
                hooked.append(f"{sel_mod_name}.get_attn_backend->TRITON_ATTN")

        try:
            import torch._inductor.config as inductor_config
            if hasattr(inductor_config, "batch_invariant"):
                _save_and_patch(inductor_config, "batch_invariant", True)
                hooked.append("inductor.batch_invariant")
        except Exception:
            pass

        try:
            import vllm.model_executor.layers.activation as vllm_act_mod
        except Exception:
            vllm_act_mod = None
        if vllm_act_mod is not None and hasattr(vllm_act_mod, "SiluAndMul"):
            cls_silu = vllm_act_mod.SiluAndMul

            def _fleet_silu_and_mul(self: Any, x: torch.Tensor) -> torch.Tensor:
                return torch.ops.fleet_invariant_ops.vllm_silu_and_mul(x)

            _save_and_patch(cls_silu, "forward_cuda", _fleet_silu_and_mul)
            _save_and_patch(cls_silu, "forward_native", _fleet_silu_and_mul)
            hooked.append("SiluAndMul.forward_cuda+forward_native")

        try:
            import vllm.model_executor.layers.rotary_embedding.base as vllm_rope_mod
        except Exception:
            vllm_rope_mod = None
        if vllm_rope_mod is not None and hasattr(vllm_rope_mod, "RotaryEmbedding"):
            cls_rope = vllm_rope_mod.RotaryEmbedding
            if hasattr(cls_rope, "forward_cuda") and hasattr(cls_rope, "forward_native"):
                _save_and_patch(cls_rope, "forward_native", cls_rope.forward_cuda)
                hooked.append("RotaryEmbedding.forward_native->cuda")
            hooked.extend(_patch_rope_float64_cache(cls_rope))

        for qwen_mod_name, qwen_cls_name in (
            ("vllm.model_executor.models.qwen3", "Qwen3Attention"),
            ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeAttention"),
        ):
            try:
                qwen_mod = importlib.import_module(qwen_mod_name)
                qwen_cls = getattr(qwen_mod, qwen_cls_name, None)
                if qwen_cls is not None:
                    _patch_qwen3_qk_norm_attention(qwen_cls, f"{qwen_cls_name}.forward(fused_qk_norm)", hooked)
            except Exception:
                pass

        vllm_runner_mod = None
        for runner_mod_name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
            try:
                vllm_runner_mod = importlib.import_module(runner_mod_name)
                if hasattr(vllm_runner_mod, "GPUModelRunner"):
                    break
            except Exception:
                vllm_runner_mod = None

        if vllm_runner_mod is not None and hasattr(vllm_runner_mod, "GPUModelRunner"):
            cls_runner = vllm_runner_mod.GPUModelRunner
            orig_capture_model = cls_runner.capture_model

            def _wrapped_capture_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                _verify_runner_triton_attn_impl(self, cls_attn, AttentionType)
                if prewarm_before_cudagraph_capture:
                    model = getattr(self, "model", None)
                    if model is not None:
                        comp_cfg = getattr(getattr(self, "vllm_config", None), "compilation_config", None)
                        cap_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None) if comp_cfg is not None else None
                        warmup_vllm_gemm_cache_from_model(model, capture_sizes=cap_sizes)
                return orig_capture_model(self, *args, **kwargs)

            _save_and_patch(cls_runner, "capture_model", _wrapped_capture_model)
            hooked.append("GPUModelRunner.capture_model")

        _VLLM_MODE_ENABLED = True
        return {"already_enabled": False, "hooked": hooked}


def disable_vllm_fleet_invariant_mode() -> None:
    """Restore all `vLLM` patches, environment variables, and stock PyTorch `aten` kernels."""
    global _VLLM_MODE_ENABLED, _VLLM_USED_BASE_MODE
    with _VLLM_LOCK:
        if not _VLLM_MODE_ENABLED:
            return
        while _VLLM_PATCHES:
            obj, attr, orig = _VLLM_PATCHES.pop()
            setattr(obj, attr, orig)

        while _VLLM_CLEANUP_CBS:
            cb = _VLLM_CLEANUP_CBS.pop()
            with suppress(Exception):
                cb()

        if _VLLM_USED_BASE_MODE:
            disable_batch_invariant_mode()
            _VLLM_USED_BASE_MODE = False

        if torch.cuda.is_available() and _VLLM_FP32_SAVED:
            if "allow_bf16_rpr" in _VLLM_FP32_SAVED:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                    _VLLM_FP32_SAVED["allow_bf16_rpr"]
                )
            if "allow_fp16_rpr" in _VLLM_FP32_SAVED:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                    _VLLM_FP32_SAVED["allow_fp16_rpr"]
                )
            if "fp32_precision" in _VLLM_FP32_SAVED and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                torch.backends.cuda.matmul.fp32_precision = _VLLM_FP32_SAVED["fp32_precision"]
            if "allow_tf32" in _VLLM_FP32_SAVED and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                torch.backends.cuda.matmul.allow_tf32 = _VLLM_FP32_SAVED["allow_tf32"]
            _VLLM_FP32_SAVED.clear()

        for k, prev in list(_VLLM_ENV_SAVED.items()):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        _VLLM_ENV_SAVED.clear()

        _VLLM_MODE_ENABLED = False


@contextmanager
def vllm_fleet_invariant_mode(
    enabled: bool = True,
    *,
    force_in_process_v1: bool = True,
    disable_flashinfer_sampler: bool = True,
    prewarm_before_cudagraph_capture: bool = True,
) -> Iterator[None]:
    """Context manager scoping `enable_vllm_fleet_invariant_mode()` cleanly."""
    prev = is_vllm_fleet_invariant_mode_enabled()
    if enabled:
        enable_vllm_fleet_invariant_mode(
            force_in_process_v1=force_in_process_v1,
            disable_flashinfer_sampler=disable_flashinfer_sampler,
            prewarm_before_cudagraph_capture=prewarm_before_cudagraph_capture,
        )
    else:
        disable_vllm_fleet_invariant_mode()
    try:
        yield
    finally:
        if prev:
            enable_vllm_fleet_invariant_mode(
                force_in_process_v1=force_in_process_v1,
                disable_flashinfer_sampler=disable_flashinfer_sampler,
                prewarm_before_cudagraph_capture=prewarm_before_cudagraph_capture,
            )
        else:
            disable_vllm_fleet_invariant_mode()


__all__ = [
    "DEFAULT_WARMUP_M_BUCKETS",
    "disable_vllm_fleet_invariant_mode",
    "enable_vllm_fleet_invariant_mode",
    "fleet_packed_paged_attention_forward",
    "fleet_vllm_linear",
    "is_vllm_fleet_invariant_mode_enabled",
    "vllm_fleet_invariant_mode",
    "warmup_vllm_gemm_cache",
    "warmup_vllm_gemm_cache_from_model",
]
