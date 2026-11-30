"""
First-Class Hybrid Sequence Kernels & HuggingFace Patcher (`hybrid.py`).

Promotes zero-spill, bit-exact hybrid sequence operators for 2026 SSM/linear-attention/
short-conv + GQA architectures (`thinkingmachines/Inkling-2-Mini`, `Qwen/Qwen3.5-9B`):

  1. `batch_invariant_causal_conv1d(...)`:
     Zero-spill canonical depthwise causal 1D convolution (`.rn` PTX `mul.rn.f32`/`add.rn.f32`,
     `kernel_size <= 8`, runtime `int32` `has_init` flag) guaranteeing exact `T=1` cached
     decode == `T=L` batched prefill and `H100 == B200` `SHA-256` identity.
  2. `batch_invariant_gated_deltanet(...)`:
     Canonical head-parallel `GatedDeltaNet` recurrent/prefill chain (`[BLOCK_K=128, BLOCK_V=32]`)
     with runtime `int32` `has_init`/`save_final` flags (and `do_not_specialize`) so Triton
     compiles ONE identical `#ttg.blocked` register layout and F2 reduction flag coset for
     both `use_cache=True` decode (`T=1`) and `use_cache=False` prefill (`T=L`).
  3. `batch_invariant_hf_attention_forward(...)`:
     Batch-invariant HuggingFace attention interface routing standard causal GQA through
     `BI-FlashDecode` (`flashdecode_gqa_bi_forward`) and custom `position_bias` / `sinks` /
     block-attention-residual layers through hooked `batch_invariant_bmm` + `batch_invariant_softmax`.
  4. `patch_hf_hybrid_modules(model)`:
     In-place, idempotent patcher for `Inkling-2-Mini` (`sconv` + dynamic `sconv` + attention)
     and `Qwen/Qwen3.5-9B` (`GatedDeltaNet` + attention).
"""

from __future__ import annotations

import math
import types
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._prim_rn import HAS_TRITON, _next_pow2
from .attention import (
    BatchInvariantFlashDecodeWorkspace,
    flashdecode_gqa_bi_forward,
)
from .gemm import (
    _cache_fast_launcher,
    _get_raw_stream,
    _int_spec,
    _is_stream_capturing,
    _try_fast_launch,
)
from .ops import batch_invariant_bmm, is_batch_invariant_mode_enabled
from .reductions import batch_invariant_rmsnorm, batch_invariant_softmax

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import _exp_f32, _fadd_rn, _fdiv_rn, _fmul_rn, _fsqrt_rn, _fsub_rn


_GDN_BLOCK_V: int = 32
_BI_ATTN_WS_CACHE: dict[tuple[int, int, int, int, int, int], BatchInvariantFlashDecodeWorkspace] = {}
_HYB_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_GDN_DUMMY_F32: dict[int, torch.Tensor] = {}
_Q_POS_ARANGE_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _conv1d_final_state(
    x: torch.Tensor,
    state_len: int,
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract causal `conv1d` `[B, C, state_len]` rolling history window."""
    if initial_state is not None:
        return torch.cat([initial_state, x], dim=-1)[:, :, -state_len:].contiguous()
    T = x.shape[2]
    if T >= state_len:
        return x[:, :, -state_len:].contiguous()
    pad = torch.zeros((x.shape[0], x.shape[1], state_len - T), dtype=x.dtype, device=x.device)
    return torch.cat([pad, x], dim=-1).contiguous()


def _bcast_strides(t: torch.Tensor | None, ndim: int) -> tuple[int, ...]:
    """Return `0` stride on broadcast (`size <= 1`) axes for `ndim`-D tensor `t`."""
    if t is None:
        return (0,) * ndim
    return tuple(t.stride(i) if t.shape[i] > 1 else 0 for i in range(ndim))


def _get_dummy_f32(dev_idx: int, dev: torch.device, capturing: bool) -> torch.Tensor:
    buf = _GDN_DUMMY_F32.get(dev_idx)
    if buf is None:
        buf = torch.empty((1,), device=dev, dtype=torch.float32)
        if not capturing:
            _GDN_DUMMY_F32[dev_idx] = buf
    return buf


# ==============================================================================
# 1. Exact CPU Reference Fallbacks (Canonical `.rn`-Order FP32)
# ==============================================================================


def _cpu_canonical_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    activation: str | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = x.dtype
    orig_device = x.device
    B, C, T = x.shape
    w_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    K_W = int(w_2d.shape[1])
    assert w_2d.shape == (C, K_W) and 1 <= K_W <= 8

    x_np = x.detach().cpu().to(torch.float32).contiguous().numpy()
    w_np = w_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    b_np = bias.detach().cpu().to(torch.float32).contiguous().numpy() if bias is not None else None
    init_np = (
        initial_state.detach().cpu().to(torch.float32).contiguous().numpy()
        if initial_state is not None
        else None
    )
    state_len = int(init_np.shape[2]) if init_np is not None else max(K_W - 1, 1)

    out_np = np.empty((B, C, T), dtype=np.float32)
    apply_silu = activation in ("silu", "swish")

    for b in range(B):
        for t in range(T):
            acc = np.full((C,), -0.0, dtype=np.float32)
            for j in range(K_W):
                src_t = t - (K_W - 1 - j)
                if src_t >= 0:
                    val = x_np[b, :, src_t]
                elif init_np is not None and (state_len + src_t) >= 0:
                    val = init_np[b, :, state_len + src_t]
                else:
                    val = np.zeros((C,), dtype=np.float32)
                prod = np.multiply(val, w_np[:, j], dtype=np.float32)
                acc = np.add(acc, prod, dtype=np.float32)
            if b_np is not None:
                acc = np.add(acc, b_np, dtype=np.float32)
            if apply_silu:
                sig = np.divide(
                    np.float32(1.0),
                    np.add(np.float32(1.0), np.exp(-acc, dtype=np.float32), dtype=np.float32),
                    dtype=np.float32,
                )
                acc = np.multiply(acc, sig, dtype=np.float32)
            out_np[b, :, t] = acc

    out = torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)
    if not output_final_state:
        return out
    return out, _conv1d_final_state(x, state_len, initial_state)


def _cpu_canonical_gated_deltanet(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    orig_dtype = query.dtype
    orig_device = query.device
    B, T, H_k, K = query.shape
    H_v = value.shape[2]
    V = value.shape[3]
    assert H_v % H_k == 0
    gva_rep = H_v // H_k
    q_scale = np.float32(K**-0.5)

    q_np = query.detach().cpu().to(torch.float32).contiguous().numpy()
    k_np = key.detach().cpu().to(torch.float32).contiguous().numpy()
    v_np = value.detach().cpu().to(torch.float32).contiguous().numpy()
    g_np = g.detach().cpu().to(torch.float32).contiguous().numpy()
    b_np = beta.detach().cpu().to(torch.float32).contiguous().numpy()

    if initial_state is not None:
        state_np = initial_state.detach().cpu().to(torch.float32).contiguous().numpy().copy()
    else:
        state_np = np.zeros((B, H_v, K, V), dtype=np.float32)

    out_np = np.empty((B, T, H_v, V), dtype=np.float32)
    for b in range(B):
        for hv in range(H_v):
            hk = hv // gva_rep
            S = state_np[b, hv]
            for t in range(T):
                q_t = q_np[b, t, hk].copy()
                k_t = k_np[b, t, hk].copy()
                v_t = v_np[b, t, hv]
                if use_qk_l2norm_in_kernel:
                    qn = np.sqrt(np.add(np.sum(np.multiply(q_t, q_t, dtype=np.float32), dtype=np.float32), np.float32(1e-6), dtype=np.float32), dtype=np.float32)
                    kn = np.sqrt(np.add(np.sum(np.multiply(k_t, k_t, dtype=np.float32), dtype=np.float32), np.float32(1e-6), dtype=np.float32), dtype=np.float32)
                    q_t = np.multiply(q_t, np.divide(np.float32(1.0), qn, dtype=np.float32), dtype=np.float32)
                    k_t = np.multiply(k_t, np.divide(np.float32(1.0), kn, dtype=np.float32), dtype=np.float32)
                q_t = np.multiply(q_t, q_scale, dtype=np.float32)

                decay = np.exp(g_np[b, t, hv], dtype=np.float32)
                S = np.multiply(S, decay, dtype=np.float32)
                kv_mem = np.sum(np.multiply(S, k_t[:, None], dtype=np.float32), axis=0, dtype=np.float32)
                delta = np.multiply(np.subtract(v_t, kv_mem, dtype=np.float32), b_np[b, t, hv], dtype=np.float32)
                S = np.add(S, np.multiply(k_t[:, None], delta[None, :], dtype=np.float32), dtype=np.float32)
                out_np[b, t, hv] = np.sum(np.multiply(S, q_t[:, None], dtype=np.float32), axis=0, dtype=np.float32)
            state_np[b, hv] = S

    out = torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)
    final_s = torch.from_numpy(state_np).to(dtype=torch.float32, device=orig_device) if output_final_state else None
    return out, final_s


# ==============================================================================
# 2. Zero-Spill Canonical GPU Triton Kernels (Conv1d + Dynamic Conv + GatedDeltaNet)
# ==============================================================================

if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "B", "T", "has_init", "state_len",
            "stride_xb", "stride_xc", "stride_xt",
            "stride_wc", "stride_wk",
            "stride_ib", "stride_ic", "stride_it",
            "stride_ob", "stride_oc", "stride_ot",
        ]
    )
    def _canonical_causal_conv1d_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        init_ptr,
        out_ptr,
        B,
        C,
        T,
        state_len,
        has_init,
        stride_xb,
        stride_xc,
        stride_xt,
        stride_wc,
        stride_wk,
        stride_ib,
        stride_ic,
        stride_it,
        stride_ob,
        stride_oc,
        stride_ot,
        K_W: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """
        Zero-spill canonical depthwise causal `conv1d` (`K_W <= 8`).

        Uses explicit `mul.rn.f32` + `add.rn.f32` in fixed tap order `j = 0 .. K_W - 1`
        and runtime `has_init` so `T = 1` cached decode and `T = L` prefill compile ONE
        identical kernel and produce 0-bit identical outputs across `B`, `T`, and `H100 == B200`.
        """
        pid_bt = tl.program_id(0)
        pid_c = tl.program_id(1)
        b_idx = (pid_bt // T).to(tl.int64)
        t_idx = pid_bt % T

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        x_base = x_ptr + b_idx * stride_xb + c_offs.to(tl.int64) * stride_xc
        i_base = init_ptr + b_idx * stride_ib + c_offs.to(tl.int64) * stride_ic
        w_base = w_ptr + c_offs.to(tl.int64) * stride_wc

        acc = tl.full([BLOCK_C], -0.0, dtype=tl.float32)
        for j in tl.static_range(K_W):
            src_t = t_idx - ((K_W - 1) - j)
            if src_t >= 0:
                val = tl.load(x_base + src_t.to(tl.int64) * stride_xt, mask=c_mask, other=0.0).to(tl.float32)
            else:
                st_t = state_len + src_t
                use_state = (has_init != 0) & (st_t >= 0)
                val = tl.load(
                    i_base + tl.maximum(st_t, 0).to(tl.int64) * stride_it,
                    mask=c_mask & use_state,
                    other=0.0,
                ).to(tl.float32)
            wj = tl.load(w_base + j * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, _fmul_rn(val, wj))

        if HAS_BIAS:
            bias = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, bias)

        if APPLY_SILU:
            ones = tl.full([BLOCK_C], 1.0, dtype=tl.float32)
            sig = _fdiv_rn(ones, _fadd_rn(ones, _exp_f32(-acc)))
            acc = _fmul_rn(acc, sig)

        o_ptrs = out_ptr + b_idx * stride_ob + c_offs.to(tl.int64) * stride_oc + t_idx.to(tl.int64) * stride_ot
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _canonical_tap_dot_kernel(
        win_ptr,
        wt_ptr,
        out_ptr,
        N_rows,
        K_W: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Canonical `.rn` fixed-tap dot product over last dimension `K_W <= 8` for dynamic short conv."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N_rows
        base = offs.to(tl.int64) * K_W

        acc = tl.full([BLOCK_N], -0.0, dtype=tl.float32)
        for j in tl.static_range(K_W):
            x = tl.load(win_ptr + base + j, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(wt_ptr + base + j, mask=mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, _fmul_rn(x, w))
        tl.store(out_ptr + offs, acc, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "B", "T", "has_init", "save_final",
            "stride_qb", "stride_qt", "stride_kb", "stride_kt",
            "stride_vb", "stride_vt", "stride_gb", "stride_gt",
            "stride_bb", "stride_bt", "stride_ob", "stride_ot",
            "stride_ib", "stride_ih", "stride_fb", "stride_fh",
        ]
    )
    def _canonical_gated_deltanet_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        init_state_ptr,
        final_state_ptr,
        out_ptr,
        B,
        T,
        H_k,
        H_v,
        K,
        V,
        q_scale,
        has_init,
        save_final,
        stride_qb, stride_qt, stride_qh, stride_qk,
        stride_kb, stride_kt, stride_kh, stride_kk,
        stride_vb, stride_vt, stride_vh, stride_vv,
        stride_gb, stride_gt, stride_gh,
        stride_bb, stride_bt, stride_bh,
        stride_ib, stride_ih, stride_ik, stride_iv,
        stride_fb, stride_fh, stride_fk, stride_fv,
        stride_ob, stride_ot, stride_oh, stride_ov,
        USE_QK_L2NORM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """
        Canonical head-parallel `GatedDeltaNet` recurrent/prefill chain (`[BLOCK_K=128, BLOCK_V=32]`).

        Runtime `int32` `has_init` & `save_final` flags (with `do_not_specialize`) guarantee that
        Triton compiles ONE single binary with ONE identical `#ttg.blocked` register layout and
        `tt.reduce(axis=0)` F2 flag coset for BOTH `use_cache=True` decode (`T=1`) and
        `use_cache=False` prefill (`T=L`) -> 0-bit parity across `B`, `T`, and `H100 == B200`!
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        b_idx = (pid_bh // H_v).to(tl.int64)
        hv_idx = (pid_bh % H_v).to(tl.int64)
        gva_rep = H_v // H_k
        hk_idx = hv_idx // gva_rep

        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = k_offs < K
        v_mask = v_offs < V
        kv_mask = k_mask[:, None] & v_mask[None, :]

        # Load initial recurrent state [BLOCK_K, BLOCK_V] (guarded by runtime `has_init != 0`)
        init_ptrs = (
            init_state_ptr
            + b_idx * stride_ib
            + hv_idx * stride_ih
            + k_offs[:, None].to(tl.int64) * stride_ik
            + v_offs[None, :].to(tl.int64) * stride_iv
        )
        if has_init != 0:
            state = tl.load(init_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        else:
            state = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

        q_base = q_ptr + b_idx * stride_qb + hk_idx * stride_qh + k_offs.to(tl.int64) * stride_qk
        k_base = k_ptr + b_idx * stride_kb + hk_idx * stride_kh + k_offs.to(tl.int64) * stride_kk
        v_base = v_ptr + b_idx * stride_vb + hv_idx * stride_vh + v_offs.to(tl.int64) * stride_vv
        g_base = g_ptr + b_idx * stride_gb + hv_idx * stride_gh
        beta_base = beta_ptr + b_idx * stride_bb + hv_idx * stride_bh
        o_base = out_ptr + b_idx * stride_ob + hv_idx * stride_oh + v_offs.to(tl.int64) * stride_ov

        for t in range(T):
            t64 = t.to(tl.int64)
            q_t = tl.load(q_base + t64 * stride_qt, mask=k_mask, other=0.0).to(tl.float32)
            k_t = tl.load(k_base + t64 * stride_kt, mask=k_mask, other=0.0).to(tl.float32)
            v_t = tl.load(v_base + t64 * stride_vt, mask=v_mask, other=0.0).to(tl.float32)
            g_t = tl.load(g_base + t64 * stride_gt).to(tl.float32)
            beta_t = tl.load(beta_base + t64 * stride_bt).to(tl.float32)

            if USE_QK_L2NORM:
                q_sq = tl.reduce(tl.where(k_mask, _fmul_rn(q_t, q_t), -0.0), axis=0, combine_fn=_fadd_rn)
                k_sq = tl.reduce(tl.where(k_mask, _fmul_rn(k_t, k_t), -0.0), axis=0, combine_fn=_fadd_rn)
                q_inv = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(q_sq, 1e-6)))
                k_inv = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(k_sq, 1e-6)))
                q_t = _fmul_rn(q_t, tl.full([BLOCK_K], 0.0, dtype=tl.float32) + q_inv)
                k_t = _fmul_rn(k_t, tl.full([BLOCK_K], 0.0, dtype=tl.float32) + k_inv)

            q_t = _fmul_rn(q_t, tl.full([BLOCK_K], 0.0, dtype=tl.float32) + q_scale)
            decay_t = _exp_f32(g_t)
            state = _fmul_rn(state, tl.full([BLOCK_K, BLOCK_V], 0.0, dtype=tl.float32) + decay_t)

            k_mat = tl.broadcast_to(k_t[:, None], [BLOCK_K, BLOCK_V])
            kv_mem = tl.reduce(tl.where(kv_mask, _fmul_rn(state, k_mat), -0.0), axis=0, combine_fn=_fadd_rn)
            beta_vec = tl.full([BLOCK_V], 0.0, dtype=tl.float32) + beta_t
            delta = _fmul_rn(_fsub_rn(v_t, kv_mem), beta_vec)
            delta_mat = tl.broadcast_to(delta[None, :], [BLOCK_K, BLOCK_V])
            state = _fadd_rn(state, _fmul_rn(k_mat, delta_mat))

            q_mat = tl.broadcast_to(q_t[:, None], [BLOCK_K, BLOCK_V])
            o_t = tl.reduce(tl.where(kv_mask, _fmul_rn(state, q_mat), -0.0), axis=0, combine_fn=_fadd_rn)
            tl.store(o_base + t64 * stride_ot, o_t.to(out_ptr.dtype.element_ty), mask=v_mask)

        # Store final recurrent state [BLOCK_K, BLOCK_V] (guarded by runtime `save_final != 0`)
        if save_final != 0:
            final_ptrs = (
                final_state_ptr
                + b_idx * stride_fb
                + hv_idx * stride_fh
                + k_offs[:, None].to(tl.int64) * stride_fk
                + v_offs[None, :].to(tl.int64) * stride_fv
            )
            tl.store(final_ptrs, state, mask=kv_mask)

    @triton.jit(
        do_not_specialize=[
            "B", "stride_xb", "stride_sb", "stride_sc", "stride_st",
            "stride_wc", "stride_wk", "stride_ob",
        ]
    )
    def _inkling_sconv_step_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        B,
        C,
        denom,
        stride_xb,
        stride_sb,
        stride_sc,
        stride_st,
        stride_wc,
        stride_wk,
        stride_ob,
        K_W: tl.constexpr,
        STATE_LEN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """
        Fused 1-token cached decode kernel for `Inkling2LoopShortConvolution`:
        reads `[B, 1, C]` + `conv_state` `[B, C, STATE_LEN]` directly, computes
        canonical `.rn` causal conv + residual `/ sqrt(K_W + 1)`, stores `[B, 1, C]`,
        and shifts `conv_state` in-place in ONE single launch (0 intermediate tensors).
        """
        b_idx = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        x_cur = tl.load(x_ptr + b_idx * stride_xb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        s_base = state_ptr + b_idx * stride_sb + c_offs.to(tl.int64) * stride_sc
        w_base = w_ptr + c_offs.to(tl.int64) * stride_wc

        acc = tl.full([BLOCK_C], -0.0, dtype=tl.float32)
        for j in tl.static_range(K_W - 1):
            if (STATE_LEN - (K_W - 1) + j) >= 0:
                val = tl.load(
                    s_base + (STATE_LEN - (K_W - 1) + j) * stride_st, mask=c_mask, other=0.0
                ).to(tl.float32)
            else:
                val = tl.zeros([BLOCK_C], dtype=tl.float32)
            wj = tl.load(w_base + j * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, _fmul_rn(val, wj))

        w_last = tl.load(w_base + (K_W - 1) * stride_wk, mask=c_mask, other=0.0).to(tl.float32)
        acc = _fadd_rn(acc, _fmul_rn(x_cur, w_last))

        if HAS_BIAS:
            bias = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, bias)

        denom_vec = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + denom
        out_val = _fdiv_rn(_fadd_rn(acc, x_cur), denom_vec)
        tl.store(out_ptr + b_idx * stride_ob + c_offs, out_val.to(out_ptr.dtype.element_ty), mask=c_mask)

        for i in tl.static_range(STATE_LEN - 1):
            nxt = tl.load(s_base + (i + 1) * stride_st, mask=c_mask, other=0.0)
            tl.store(s_base + i * stride_st, nxt, mask=c_mask)
        tl.store(s_base + (STATE_LEN - 1) * stride_st, x_cur.to(state_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit(
        do_not_specialize=[
            "B", "S", "N_b", "M_q",
            "stride_bb", "stride_bs", "stride_bn",
            "stride_pb", "stride_ps",
            "stride_qm",
            "stride_ob", "stride_os", "stride_om",
        ]
    )
    def _canonical_attn_res_kernel(
        blk_ptr,
        part_ptr,
        q_ptr,
        out_ptr,
        B,
        S,
        N_b,
        M_q,
        D,
        D_f,
        eps,
        scaling,
        stride_bb,
        stride_bs,
        stride_bn,
        stride_pb,
        stride_ps,
        stride_qm,
        stride_ob,
        stride_os,
        stride_om,
        BLOCK_D: tl.constexpr,
    ):
        """
        Fused single-pass canonical `.rn` Attention Residual kernel for `Inkling2Loop`:
        fuses `cat([block_states, partial]) + UnweightedRMSNorm + Q@K^T*scale + online_softmax + P@V`
        into ONE zero-allocation `c_direct` launch (0-bit B/S-invariant & H100==B200).
        """
        pid_bs = tl.program_id(0)
        pid_q = tl.program_id(1).to(tl.int64)
        b_idx = (pid_bs // S).to(tl.int64)
        s_idx = (pid_bs % S).to(tl.int64)

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        q_vec = tl.load(q_ptr + pid_q * stride_qm + offs, mask=mask, other=0.0).to(tl.float32)
        q_scaled = _fmul_rn(q_vec, tl.full([BLOCK_D], 0.0, dtype=tl.float32) + scaling)

        blk_base = blk_ptr + b_idx * stride_bb + s_idx * stride_bs
        part_base = part_ptr + b_idx * stride_pb + s_idx * stride_ps

        m_i = tl.full([], -3.4028234663852886e38, dtype=tl.float32)
        l_i = tl.full([], 0.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        n_total = N_b + 1
        for k in range(n_total):
            if k < N_b:
                v_raw = tl.load(blk_base + k.to(tl.int64) * stride_bn + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                v_raw = tl.load(part_base + offs, mask=mask, other=0.0).to(tl.float32)
            sq = tl.where(mask, _fmul_rn(v_raw, v_raw), -0.0)
            mean_sq = _fdiv_rn(tl.reduce(sq, axis=0, combine_fn=_fadd_rn), D_f)
            inv_rms = _fdiv_rn(1.0, _fsqrt_rn(_fadd_rn(mean_sq, eps)))
            v_norm = _fmul_rn(v_raw, tl.full([BLOCK_D], 0.0, dtype=tl.float32) + inv_rms)
            s_k = tl.reduce(tl.where(mask, _fmul_rn(q_scaled, v_norm), -0.0), axis=0, combine_fn=_fadd_rn)
            if k == 0:
                m_i = s_k
                l_i = tl.full([], 1.0, dtype=tl.float32)
                acc = v_norm
            else:
                m_new = tl.maximum(m_i, s_k)
                alpha = _exp_f32(_fsub_rn(m_i, m_new))
                p_k = _exp_f32(_fsub_rn(s_k, m_new))
                l_i = _fadd_rn(_fmul_rn(l_i, alpha), p_k)
                alpha_vec = tl.full([BLOCK_D], 0.0, dtype=tl.float32) + alpha
                p_vec = tl.full([BLOCK_D], 0.0, dtype=tl.float32) + p_k
                acc = _fadd_rn(_fmul_rn(acc, alpha_vec), _fmul_rn(v_norm, p_vec))
                m_i = m_new

        inv_l = _fdiv_rn(1.0, l_i)
        out = _fmul_rn(acc, tl.full([BLOCK_D], 0.0, dtype=tl.float32) + inv_l)
        o_ptrs = out_ptr + b_idx * stride_ob + s_idx * stride_os + pid_q * stride_om + offs
        tl.store(o_ptrs, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "B", "S", "T_kv",
            "q_sb", "q_sh", "q_ss",
            "k_sb", "k_sh", "k_st",
            "v_sb", "v_sh", "v_st",
            "pb_sb", "pb_sh", "pb_ss", "pb_st",
            "am_sb", "am_sh", "am_ss", "am_st",
            "sk_sb", "sk_sh", "sk_ss",
            "o_sb", "o_ss", "o_sh",
        ]
    )
    def _canonical_sinks_gqa_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pb_ptr,
        am_ptr,
        sk_ptr,
        out_ptr,
        B,
        H_q,
        H_kv,
        S,
        T_kv,
        D_h,
        scaling,
        window,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_st,
        v_sb, v_sh, v_st,
        pb_sb, pb_sh, pb_ss, pb_st,
        am_sb, am_sh, am_ss, am_st,
        sk_sb, sk_sh, sk_ss,
        o_sb, o_ss, o_sh,
        HAS_PB: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_SLIDING: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Fused single-pass canonical `.rn` GQA with optional `position_bias`, `attention_mask`,
        causal masking (`IS_CAUSAL`), sliding-window masking (`HAS_SLIDING`), and `sinks`
        (`Inkling2LoopAttention`). Keys are folded one at a time in key order and masked keys are
        skipped exactly, so the result is the same chain over the visible keys at any `T_kv`.
        `HAS_SLIDING` keeps key `t` iff `t > q_pos - window` (HF `sliding_window_overlay`) and is
        independent of `IS_CAUSAL`, so it also applies to `S == 1` cached decode.
        Uses `tl.reduce(..., _fadd_rn)` + `_exp_f32` + `_fdiv_rn` for 0-bit `B`/`S` invariance
        and `H100 == B200` `SHA-256` identity.
        """
        pid_bh = tl.program_id(0)
        s_idx = tl.program_id(1).to(tl.int64)
        b_idx = (pid_bh // H_q).to(tl.int64)
        hq_idx = (pid_bh % H_q).to(tl.int64)
        n_rep = H_q // H_kv
        hkv_idx = hq_idx // n_rep

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_h

        q_vec = tl.load(q_ptr + b_idx * q_sb + hq_idx * q_sh + s_idx * q_ss + offs, mask=mask, other=0.0).to(tl.float32)
        q_scaled = _fmul_rn(q_vec, tl.full([BLOCK_D], 0.0, dtype=tl.float32) + scaling)

        k_base = k_ptr + b_idx * k_sb + hkv_idx * k_sh
        v_base = v_ptr + b_idx * v_sb + hkv_idx * v_sh
        pb_base = pb_ptr + b_idx * pb_sb + hq_idx * pb_sh + s_idx * pb_ss
        am_base = am_ptr + b_idx * am_sb + hq_idx * am_sh + s_idx * am_ss

        f_neg_max = tl.full([], -3.4028234663852886e38, dtype=tl.float32)
        f_zero = tl.full([], 0.0, dtype=tl.float32)
        f_one = tl.full([], 1.0, dtype=tl.float32)
        i_zero = tl.full([], 0, dtype=tl.int32)
        i_one = tl.full([], 1, dtype=tl.int32)

        if HAS_SINKS:
            sk_val = tl.load(sk_ptr + b_idx * sk_sb + hq_idx * sk_sh + s_idx * sk_ss).to(tl.float32)
            sk_valid = sk_val > -1.0e30
            m_i = tl.where(sk_valid, sk_val, f_neg_max)
            l_i = tl.where(sk_valid, f_one, f_zero)
            has_any = tl.where(sk_valid, i_one, i_zero)
        else:
            m_i = f_neg_max
            l_i = f_zero
            has_any = i_zero
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        q_causal_pos = (T_kv - S) + s_idx
        for t in range(T_kv):
            t64 = t.to(tl.int64)
            valid_t = (t64 <= q_causal_pos) if IS_CAUSAL else (t64 >= 0)
            if HAS_SLIDING:
                valid_t = valid_t & (t64 > q_causal_pos - window)
            m_val = f_zero
            if HAS_MASK:
                m_val = tl.load(am_base + t64 * am_st).to(tl.float32)
                valid_t = valid_t & (m_val > -1.0e30)

            k_vec = tl.load(k_base + t64 * k_st + offs, mask=mask & valid_t, other=0.0).to(tl.float32)
            score = tl.reduce(tl.where(mask, _fmul_rn(q_scaled, k_vec), -0.0), axis=0, combine_fn=_fadd_rn)
            if HAS_PB:
                pb_val = tl.load(pb_base + t64 * pb_st, mask=valid_t, other=0.0).to(tl.float32)
                score = _fadd_rn(score, pb_val)
            if HAS_MASK:
                score = _fadd_rn(score, tl.where(valid_t, m_val, f_zero))

            step_ok = valid_t & (score > -1.0e30)
            v_vec = tl.load(v_base + t64 * v_st + offs, mask=mask & step_ok, other=0.0).to(tl.float32)

            first_valid = step_ok & (has_any == 0)
            later_valid = step_ok & (has_any != 0)
            m_cand = tl.maximum(m_i, score)
            m_i_ok = m_i > -1.0e30
            m_i_safe = tl.where(later_valid & m_i_ok, m_i, f_zero)
            m_new_safe = tl.where(later_valid & (m_cand > -1.0e30), m_cand, f_zero)
            score_safe = tl.where(later_valid, score, f_zero)
            alpha = tl.where(m_i_ok, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), f_zero)
            p_t = _exp_f32(_fsub_rn(score_safe, m_new_safe))
            l_upd = _fadd_rn(_fmul_rn(l_i, alpha), p_t)
            alpha_vec = tl.full([BLOCK_D], 0.0, dtype=tl.float32) + alpha
            p_vec = tl.full([BLOCK_D], 0.0, dtype=tl.float32) + p_t
            acc_upd = _fadd_rn(_fmul_rn(acc, alpha_vec), _fmul_rn(v_vec, p_vec))

            m_i = tl.where(first_valid, score, tl.where(later_valid, m_cand, m_i))
            l_i = tl.where(first_valid, f_one, tl.where(later_valid, l_upd, l_i))
            acc = tl.where(first_valid, v_vec, tl.where(later_valid, acc_upd, acc))
            has_any = tl.where(step_ok, i_one, has_any)

        inv_l = tl.where(has_any != 0, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), f_zero)
        out = _fmul_rn(acc, tl.full([BLOCK_D], 0.0, dtype=tl.float32) + inv_l)
        o_ptrs = out_ptr + b_idx * o_sb + s_idx * o_ss + hq_idx * o_sh + offs
        tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. Public Operator APIs
# ==============================================================================


def _autograd_canonical_causal_conv1d(
    x: torch.Tensor,
    w_2d: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    activation: str | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable row-independent canonical depthwise causal `conv1d` (`j = 0 .. K_W - 1` FP32 taps)."""
    orig_dtype = x.dtype
    B, C, T = x.shape
    K_W = int(w_2d.shape[1])
    state_len = int(initial_state.shape[2]) if initial_state is not None else max(K_W - 1, 1)

    if K_W > 1:
        if initial_state is not None:
            if state_len >= K_W - 1:
                hist = initial_state[:, :, -(K_W - 1) :].float()
            else:
                z_pad = torch.zeros((B, C, (K_W - 1) - state_len), dtype=torch.float32, device=x.device)
                hist = torch.cat([z_pad, initial_state.float()], dim=-1)
        else:
            hist = torch.zeros((B, C, K_W - 1), dtype=torch.float32, device=x.device)
        x_pad = torch.cat([hist, x.float()], dim=-1)
    else:
        x_pad = x.float()

    w_f = w_2d.float()
    acc = torch.zeros((B, C, T), dtype=torch.float32, device=x.device)
    for j in range(K_W):
        acc = acc + x_pad[:, :, j : j + T] * w_f[:, j : j + 1]
    if bias is not None:
        acc = acc + bias.float().view(1, C, 1)
    if activation in ("silu", "swish"):
        acc = acc * torch.sigmoid(acc)
    out = acc.to(orig_dtype)

    if not output_final_state:
        return out
    return out, _conv1d_final_state(x, state_len, initial_state)


def batch_invariant_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    activation: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-spill canonical depthwise causal 1D convolution (`K_W <= 8`).

    Args:
        x: `[B, C, T]` input tensor.
        weight: `[C, K_W]` or `[C, 1, K_W]` depthwise convolution weights (`K_W <= 8`).
        bias: Optional `[C]` bias tensor.
        initial_state: Optional `[B, C, state_len]` past history (`state_len >= K_W - 1`).
        output_final_state: If `True`, returns `(out, final_state)` where `final_state`
            has shape `[B, C, state_len]` (`state_len = initial_state.shape[-1]` or `K_W - 1`).
        activation: Optional `"silu"` / `"swish"` activation fused in FP32 `.rn`.

    Returns:
        `out` (`[B, C, T]`) or `(out, final_state)` when `output_final_state=True`.
    """
    assert x.ndim == 3, f"expected [B, C, T] input, got {tuple(x.shape)}"
    B, C, T = x.shape
    w_2d = weight.squeeze(1) if weight.ndim == 3 else weight
    assert w_2d.ndim == 2 and w_2d.shape[0] == C, f"bad weight shape {tuple(weight.shape)} for C={C}"
    K_W = int(w_2d.shape[1])
    assert 1 <= K_W <= 8, f"kernel_size={K_W} exceeds canonical zero-spill limit <= 8"

    if torch.is_grad_enabled() and (
        x.requires_grad
        or w_2d.requires_grad
        or (bias is not None and bias.requires_grad)
        or (initial_state is not None and initial_state.requires_grad)
    ):
        return _autograd_canonical_causal_conv1d(x, w_2d, bias, initial_state, output_final_state, activation)

    if not x.is_cuda or not HAS_TRITON:
        return _cpu_canonical_causal_conv1d(x, w_2d, bias, initial_state, output_final_state, activation)

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = w_2d if w_2d.is_contiguous() else w_2d.contiguous()
    has_bias = bias is not None
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else w_c
    apply_silu = activation in ("silu", "swish")

    has_init = 1 if initial_state is not None else 0
    if initial_state is not None:
        init_c = initial_state if initial_state.is_contiguous() else initial_state.contiguous()
        state_len = int(init_c.shape[2])
        ib, ic, it = init_c.stride(0), init_c.stride(1), init_c.stride(2)
    else:
        init_c = x_c
        state_len = max(K_W - 1, 1)
        ib, ic, it = C * state_len, state_len, 1

    out = torch.empty((B, C, T), device=x_c.device, dtype=x_c.dtype)
    if B > 0 and C > 0 and T > 0:
        block_c = 64
        g0 = B * T
        g1 = (C + block_c - 1) // block_c
        dev_idx = x_c.device.index if x_c.device.index is not None else torch.cuda.current_device()
        capturing = _is_stream_capturing()
        stream_id = _get_raw_stream(dev_idx)
        aligned = ((x_c.data_ptr() | w_c.data_ptr() | b_c.data_ptr() | init_c.data_ptr() | out.data_ptr()) & 15) == 0
        xs0, xs1, xs2 = x_c.stride(0), x_c.stride(1), x_c.stride(2)
        ws0, ws1 = w_c.stride(0), w_c.stride(1)
        os0, os1, os2 = out.stride(0), out.stride(1), out.stride(2)
        ck_key = ("conv1d", dev_idx, x_c.dtype, w_c.dtype, init_c.dtype, C, K_W, has_bias, apply_silu, block_c)
        args = (
            x_c, w_c, b_c, init_c, out,
            B, C, T, state_len, has_init,
            xs0, xs1, xs2, ws0, ws1, ib, ic, it, os0, os1, os2,
            K_W, has_bias, apply_silu, block_c,
        )
        if not _try_fast_launch(_HYB_CK_CACHE, ck_key, g0, g1, 1, stream_id, aligned, args):
            ck = _canonical_causal_conv1d_kernel[(g0, g1)](
                x_c, w_c, b_c, init_c, out,
                B, C, T, state_len, has_init,
                xs0, xs1, xs2, ws0, ws1, ib, ic, it, os0, os1, os2,
                K_W=K_W, HAS_BIAS=has_bias, APPLY_SILU=apply_silu, BLOCK_C=block_c,
                num_warps=4,
            )
            _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)

    if not output_final_state:
        return out
    return out, _conv1d_final_state(x_c, state_len, init_c if initial_state is not None else None)


def _canonical_tap_dot_last_dim(windows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Canonical `.rn` fixed-tap dot product over the last dim `K_W <= 8`."""
    K_W = int(windows.shape[-1])
    out_shape = windows.shape[:-1]
    need_grad = torch.is_grad_enabled() and (windows.requires_grad or weights.requires_grad)
    if need_grad or not windows.is_cuda or not HAS_TRITON or K_W > 8:
        acc = torch.full(out_shape, -0.0, dtype=torch.float32, device=windows.device)
        w_f = windows.float()
        wt_f = weights.float()
        for j in range(K_W):
            acc = acc + (w_f[..., j] * wt_f[..., j])
        return acc
    w_flat = windows.contiguous().view(-1, K_W)
    wt_flat = weights.expand_as(windows).contiguous().view(-1, K_W)
    n_rows = w_flat.shape[0]
    out = torch.empty((n_rows,), device=windows.device, dtype=torch.float32)
    if n_rows > 0:
        block_n = 256
        g0 = (n_rows + block_n - 1) // block_n
        dev_idx = w_flat.device.index if w_flat.device.index is not None else torch.cuda.current_device()
        capturing = _is_stream_capturing()
        stream_id = _get_raw_stream(dev_idx)
        aligned = ((w_flat.data_ptr() | wt_flat.data_ptr() | out.data_ptr()) & 15) == 0
        ck_key = ("tap_dot", dev_idx, w_flat.dtype, wt_flat.dtype, K_W, block_n, _int_spec(n_rows))
        args = (w_flat, wt_flat, out, n_rows, K_W, block_n)
        if not _try_fast_launch(_HYB_CK_CACHE, ck_key, g0, 1, 1, stream_id, aligned, args):
            ck = _canonical_tap_dot_kernel[(g0,)](w_flat, wt_flat, out, n_rows, K_W=K_W, BLOCK_N=block_n, num_warps=4)
            _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)
    return out.view(out_shape)


def batch_invariant_gated_deltanet(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Canonical head-parallel `GatedDeltaNet` recurrent/prefill operator (`[BLOCK_K=128, BLOCK_V=32]`).

    Uses runtime `int32` `has_init` and `save_final` flags so Triton compiles ONE identical
    `BlockedEncodingAttr` register layout and `tt.reduce(axis=0)` F2 reduction coset for both
    `use_cache=True` decode (`T=1`) and `use_cache=False` prefill (`T=L`).
    """
    B, T, H_k, K = query.shape
    H_v = value.shape[2]
    V = value.shape[3]
    assert key.shape == (B, T, H_k, K), f"key shape {tuple(key.shape)} != query shape {tuple(query.shape)}"
    assert value.shape[:2] == (B, T) and H_v % H_k == 0

    if torch.is_grad_enabled() and (
        query.requires_grad
        or key.requires_grad
        or value.requires_grad
        or g.requires_grad
        or beta.requires_grad
        or (initial_state is not None and initial_state.requires_grad)
    ):
        gva_rep = H_v // H_k
        qf = query.float()
        kf = key.float()
        if use_qk_l2norm_in_kernel:
            qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
            kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        qf = (qf * (K**-0.5)).repeat_interleave(gva_rep, dim=2)
        kf = kf.repeat_interleave(gva_rep, dim=2)
        vf = value.float()
        gf = g.float()
        bf = beta.float()
        state = (
            initial_state.float()
            if initial_state is not None
            else torch.zeros((B, H_v, K, V), dtype=torch.float32, device=query.device)
        )
        outs: list[torch.Tensor] = []
        for t in range(T):
            state = state * torch.exp(gf[:, t])[:, :, None, None]
            kv_mem = (state * kf[:, t, :, :, None]).sum(dim=-2)
            delta = (vf[:, t] - kv_mem) * bf[:, t][:, :, None]
            state = state + kf[:, t, :, :, None] * delta[:, :, None, :]
            outs.append((state * qf[:, t, :, :, None]).sum(dim=-2))
        out_ag = (
            torch.stack(outs, dim=1).to(query.dtype)
            if T > 0
            else torch.empty((B, 0, H_v, V), device=query.device, dtype=query.dtype)
        )
        final_ag = state if output_final_state else None
        return out_ag, final_ag

    if not query.is_cuda or not HAS_TRITON:
        return _cpu_canonical_gated_deltanet(
            query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel
        )

    q_c = query if query.is_contiguous() else query.contiguous()
    k_c = key if key.is_contiguous() else key.contiguous()
    v_c = value if value.is_contiguous() else value.contiguous()
    g_c = g if g.is_contiguous() else g.contiguous()
    b_c = beta if beta.is_contiguous() else beta.contiguous()

    dev = q_c.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    capturing = _is_stream_capturing()
    has_init = 1 if initial_state is not None else 0
    save_final = 1 if output_final_state else 0

    if initial_state is not None:
        init_c = initial_state.to(torch.float32)
        if not init_c.is_contiguous():
            init_c = init_c.contiguous()
        ib, ih, ik, iv = init_c.stride(0), init_c.stride(1), init_c.stride(2), init_c.stride(3)
    else:
        init_c = _get_dummy_f32(dev_idx, dev, capturing)
        ib, ih, ik, iv = H_v * K * V, K * V, V, 1

    if output_final_state:
        final_c = torch.empty((B, H_v, K, V), device=dev, dtype=torch.float32)
        fb, fh, fk, fv = final_c.stride(0), final_c.stride(1), final_c.stride(2), final_c.stride(3)
    else:
        final_c = _get_dummy_f32(dev_idx, dev, capturing)
        fb, fh, fk, fv = H_v * K * V, K * V, V, 1

    out = torch.empty((B, T, H_v, V), device=dev, dtype=q_c.dtype)
    block_k = _next_pow2(K, min_val=16)
    block_v = _GDN_BLOCK_V
    q_scale = float(K**-0.5)

    if B > 0 and H_v > 0 and V > 0:
        g0 = B * H_v
        g1 = (V + block_v - 1) // block_v
        stream_id = _get_raw_stream(dev_idx)
        aligned = (
            (
                q_c.data_ptr()
                | k_c.data_ptr()
                | v_c.data_ptr()
                | g_c.data_ptr()
                | b_c.data_ptr()
                | init_c.data_ptr()
                | final_c.data_ptr()
                | out.data_ptr()
            )
            & 15
        ) == 0
        qs0, qs1, qs2, qs3 = q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3)
        ks0, ks1, ks2, ks3 = k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3)
        vs0, vs1, vs2, vs3 = v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3)
        gs0, gs1, gs2 = g_c.stride(0), g_c.stride(1), g_c.stride(2)
        bs0, bs1, bs2 = b_c.stride(0), b_c.stride(1), b_c.stride(2)
        os0, os1, os2, os3 = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
        ck_key = (
            "gdn", dev_idx, q_c.dtype, k_c.dtype, v_c.dtype, g_c.dtype, b_c.dtype,
            H_k, H_v, K, V, use_qk_l2norm_in_kernel, block_k, block_v,
        )
        args = (
            q_c, k_c, v_c, g_c, b_c, init_c, final_c, out,
            B, T, H_k, H_v, K, V, q_scale, has_init, save_final,
            qs0, qs1, qs2, qs3, ks0, ks1, ks2, ks3, vs0, vs1, vs2, vs3,
            gs0, gs1, gs2, bs0, bs1, bs2, ib, ih, ik, iv, fb, fh, fk, fv,
            os0, os1, os2, os3,
            use_qk_l2norm_in_kernel, block_k, block_v,
        )
        if not _try_fast_launch(_HYB_CK_CACHE, ck_key, g0, g1, 1, stream_id, aligned, args):
            ck = _canonical_gated_deltanet_kernel[(g0, g1)](
                q_c, k_c, v_c, g_c, b_c, init_c, final_c, out,
                B, T, H_k, H_v, K, V, q_scale, has_init, save_final,
                qs0, qs1, qs2, qs3, ks0, ks1, ks2, ks3, vs0, vs1, vs2, vs3,
                gs0, gs1, gs2, bs0, bs1, bs2, ib, ih, ik, iv, fb, fh, fk, fv,
                os0, os1, os2, os3,
                USE_QK_L2NORM=use_qk_l2norm_in_kernel,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
                num_warps=4,
            )
            _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)

    final_ret = final_c if output_final_state else None
    return out, final_ret


# ==============================================================================
# 4. Batch-Invariant HuggingFace Attention Interface (BI-FlashDecode + Hooked Eager)
# ==============================================================================


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _get_q_pos_slice(device: torch.device, start: int, end: int, capturing: bool) -> torch.Tensor:
    """Return 16B-aligned contiguous `int64` `arange(start, end)` view without per-step kernel launches."""
    dev_idx = (
        -1
        if device.type != "cuda"
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    hit = _Q_POS_ARANGE_CACHE.get(dev_idx)
    if hit is not None and end <= hit[0].shape[0]:
        even_buf, odd_buf = hit
        s_len = end - start
        return even_buf[start : start + s_len] if (start & 1) == 0 else odd_buf[start - 1 : start - 1 + s_len]
    if capturing:
        return torch.arange(start, end, dtype=torch.int64, device=device)
    cap = _next_pow2(end, min_val=4096)
    even_buf = torch.arange(0, cap, dtype=torch.int64, device=device)
    odd_buf = torch.arange(1, cap + 1, dtype=torch.int64, device=device)
    _Q_POS_ARANGE_CACHE[dev_idx] = (even_buf, odd_buf)
    s_len = end - start
    return even_buf[start : start + s_len] if (start & 1) == 0 else odd_buf[start - 1 : start - 1 + s_len]


def _get_bi_flashdecode_ws(
    device: torch.device, B: int, H_kv: int, G: int, S: int, D_h: int, n_splits: int, capturing: bool
) -> BatchInvariantFlashDecodeWorkspace:
    if device.type == "cuda":
        if capturing:
            return BatchInvariantFlashDecodeWorkspace(
                H_kv=H_kv, G=G, S=S, D_h=D_h,
                n_splits=n_splits, n_pages_pref=1, device=device,
                alloc_page_lse=False, B=B,
            )
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_id = _get_raw_stream(dev_idx)
    else:
        dev_idx = -1
        stream_id = 0

    b_cap = _next_pow2(B, min_val=1)
    s_cap = _next_pow2(S, min_val=64)
    key = (dev_idx, stream_id, H_kv, G, D_h, n_splits)
    ws = _BI_ATTN_WS_CACHE.get(key)
    if ws is None or ws.B < B or ws.S < S:
        new_b = max(b_cap, ws.B if ws is not None else 1)
        new_s = max(s_cap, ws.S if ws is not None else 64)
        ws = BatchInvariantFlashDecodeWorkspace(
            H_kv=H_kv, G=G, S=new_s, D_h=D_h,
            n_splits=n_splits, n_pages_pref=1, device=device,
            alloc_page_lse=False, B=new_b,
        )
        _BI_ATTN_WS_CACHE[key] = ws
    return ws


def batch_invariant_hf_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    sliding_window: int | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Batch- & fleet-invariant HuggingFace attention interface.

    - For standard causal GQA (`Qwen3_5Attention`, etc.): dispatches directly to `BI-FlashDecode`
      (`flashdecode_gqa_bi_forward`) on unpadded `K`/`V` with zero-copy `out=attn_out.transpose(1, 2)`.
    - For custom layers (`Inkling2Loop` attention with `position_bias`/`sinks`/`attention_mask`,
      or autograd / non-causal `BlockAttentionResidual`): executes fused `_canonical_sinks_gqa_kernel`
      or batch-invariant eager attention with causal masking & `sinks == -inf` protection.
    """
    B, H_q, S, D_h = query.shape
    H_kv = key.shape[1]
    T_kv = key.shape[2]
    n_rep = int(getattr(module, "num_key_value_groups", H_q // H_kv))
    is_causal_attr = bool(getattr(module, "is_causal", False))

    qkv_need_grad = torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    )
    any_need_grad = torch.is_grad_enabled() and (
        query.requires_grad
        or key.requires_grad
        or value.requires_grad
        or (position_bias is not None and position_bias.requires_grad)
        or (attention_mask is not None and attention_mask.is_floating_point() and attention_mask.requires_grad)
        or (sinks is not None and sinks.requires_grad)
    )

    can_use_flashdecode = (
        not qkv_need_grad
        and attention_mask is None
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and (dropout == 0.0 or not module.training)
        and is_causal_attr
        and position_bias is None
        and sinks is None
        and sliding_window is None
        and abs(float(scaling) - (D_h**-0.5)) < 1e-6
        and 0 < S <= T_kv
        and B > 0
    )

    if can_use_flashdecode:
        # Lock n_splits = 1 (`direct_out=True`) so the page-64 KV reduction tree is 100% invariant
        # to T_kv growth (`S = 1` autoregressive DynamicCache decode == `S = T_kv` single-pass prefill
        # across arbitrary multi-page T_kv > 64, matching vLLM paged attention & CUDAGraph decode to 0 bits).
        capturing = _is_stream_capturing() if query.is_cuda else False
        ws = _get_bi_flashdecode_ws(query.device, B, H_kv, n_rep, S, D_h, 1, capturing)

        q_c = query if query.is_contiguous() else query.contiguous()
        k_c = key if key.is_contiguous() else key.contiguous()
        v_c = value if value.is_contiguous() else value.contiguous()
        q_pos = _get_q_pos_slice(query.device, T_kv - S, T_kv, capturing)
        attn_out = torch.empty((B, S, H_q, D_h), dtype=query.dtype, device=query.device)
        flashdecode_gqa_bi_forward(
            q=q_c,
            k=k_c,
            v=v_c,
            q_pos=q_pos,
            ws=ws,
            export_pagelse=False,
            out=attn_out.transpose(1, 2),
        )
        return attn_out, None

    sinks_valid_for_kernel = sinks is None or (
        (sinks.ndim == 4 and sinks.shape[-1] == 1)
        or ((sinks.ndim == 1 or (sinks.ndim == 2 and sinks.shape[-1] == 1)) and sinks.numel() == H_q)
    )
    use_implicit_causal = (attention_mask is None) and is_causal_attr and (S > 1)

    # Fused canonical .rn GQA kernel for position_bias / sinks / 4D-mask layers (`Inkling2LoopAttention`)
    if (
        query.is_cuda
        and HAS_TRITON
        and not any_need_grad
        and (dropout == 0.0 or not module.training)
        and (sinks is not None or position_bias is not None or attention_mask is not None)
        and D_h <= 256
        and (position_bias is None or (position_bias.ndim == 4 and position_bias.shape[-1] >= T_kv))
        and (
            attention_mask is None
            or (attention_mask.ndim == 4 and attention_mask.is_floating_point() and attention_mask.shape[-1] >= T_kv)
        )
        and sinks_valid_for_kernel
    ):
        q_c = query if query.stride(-1) == 1 else query.contiguous()
        k_c = key if key.stride(-1) == 1 else key.contiguous()
        v_c = value if value.stride(-1) == 1 else value.contiguous()
        has_pb = position_bias is not None
        has_mask = attention_mask is not None
        has_sinks = sinks is not None
        has_sliding = sliding_window is not None
        window_i = int(sliding_window) if has_sliding else 0
        pb_c = position_bias[:, :, :, :T_kv] if has_pb else q_c
        am_c = attention_mask[:, :, :, :T_kv] if has_mask else q_c
        if has_sinks:
            assert sinks is not None
            sk_c = sinks if sinks.ndim == 4 else sinks.reshape(1, H_q, 1, 1)
        else:
            sk_c = q_c

        pb_sb, pb_sh, pb_ss, pb_st = _bcast_strides(pb_c if has_pb else None, 4)
        am_sb, am_sh, am_ss, am_st = _bcast_strides(am_c if has_mask else None, 4)
        sk_sb, sk_sh, sk_ss = _bcast_strides(sk_c if has_sinks else None, 3)

        attn_out = torch.empty((B, S, H_q, D_h), device=q_c.device, dtype=q_c.dtype)
        if B > 0 and S > 0 and H_q > 0 and T_kv > 0:
            dev_idx = q_c.device.index if q_c.device.index is not None else torch.cuda.current_device()
            capturing = _is_stream_capturing()
            stream_id = _get_raw_stream(dev_idx)
            block_d = _next_pow2(D_h, min_val=64)
            scale_f = float(scaling)
            aligned = (
                (
                    q_c.data_ptr()
                    | k_c.data_ptr()
                    | v_c.data_ptr()
                    | pb_c.data_ptr()
                    | am_c.data_ptr()
                    | sk_c.data_ptr()
                    | attn_out.data_ptr()
                )
                & 15
            ) == 0
            q_sb, q_sh, q_ss = q_c.stride(0), q_c.stride(1), q_c.stride(2)
            k_sb, k_sh, k_st = k_c.stride(0), k_c.stride(1), k_c.stride(2)
            v_sb, v_sh, v_st = v_c.stride(0), v_c.stride(1), v_c.stride(2)
            o_sb, o_ss, o_sh = attn_out.stride(0), attn_out.stride(1), attn_out.stride(2)
            g0 = B * H_q
            ck_key = (
                "sinks_gqa", dev_idx, q_c.dtype, k_c.dtype, v_c.dtype, pb_c.dtype, am_c.dtype, sk_c.dtype,
                H_q, H_kv, D_h, has_pb, has_mask, has_sinks, use_implicit_causal, has_sliding, block_d,
                _int_spec(S), _int_spec(T_kv), _int_spec(window_i),
            )
            args = (
                q_c, k_c, v_c, pb_c, am_c, sk_c, attn_out,
                B, H_q, H_kv, S, T_kv, D_h, scale_f, window_i,
                q_sb, q_sh, q_ss, k_sb, k_sh, k_st, v_sb, v_sh, v_st,
                pb_sb, pb_sh, pb_ss, pb_st, am_sb, am_sh, am_ss, am_st,
                sk_sb, sk_sh, sk_ss, o_sb, o_ss, o_sh,
                has_pb, has_mask, has_sinks, use_implicit_causal, has_sliding, block_d,
            )
            if not _try_fast_launch(_HYB_CK_CACHE, ck_key, g0, S, 1, stream_id, aligned, args):
                ck = _canonical_sinks_gqa_kernel[(g0, S)](
                    q_c, k_c, v_c, pb_c, am_c, sk_c, attn_out,
                    B, H_q, H_kv, S, T_kv, D_h, scale_f, window_i,
                    q_sb, q_sh, q_ss, k_sb, k_sh, k_st, v_sb, v_sh, v_st,
                    pb_sb, pb_sh, pb_ss, pb_st, am_sb, am_sh, am_ss, am_st,
                    sk_sb, sk_sh, sk_ss, o_sb, o_ss, o_sh,
                    HAS_PB=has_pb, HAS_MASK=has_mask, HAS_SINKS=has_sinks,
                    IS_CAUSAL=use_implicit_causal, HAS_SLIDING=has_sliding, BLOCK_D=block_d, num_warps=4,
                )
                _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)
        return attn_out, None

    # Hooked / canonical batch-invariant eager attention (full autograd + causal + sinks == -inf support)
    key_states = _repeat_kv(key, n_rep)
    value_states = _repeat_kv(value, n_rep)

    use_direct_bi = not any_need_grad and not is_batch_invariant_mode_enabled() and B > 0 and S > 0 and T_kv > 0
    if use_direct_bi:
        q_3d = query.contiguous().view(B * H_q, S, D_h)
        kt_3d = key_states.transpose(2, 3).contiguous().view(B * H_q, D_h, T_kv)
        attn_weights = batch_invariant_bmm(q_3d, kt_3d).view(B, H_q, S, T_kv).float() * float(scaling)
    else:
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    if position_bias is not None:
        attn_weights = attn_weights + position_bias[:, :, :, :T_kv]
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            attn_weights = attn_weights.masked_fill(~attention_mask[:, :, :, :T_kv], float("-inf"))
        else:
            attn_weights = attn_weights + attention_mask[:, :, :, :T_kv]
    elif is_causal_attr and S > 1:
        q_idx = torch.arange(T_kv - S, T_kv, device=query.device)[:, None]
        k_idx = torch.arange(T_kv, device=query.device)[None, :]
        causal_mask = k_idx <= q_idx
        if sliding_window is not None:
            causal_mask = causal_mask & (k_idx > (q_idx - int(sliding_window)))
        attn_weights = attn_weights.masked_fill(~causal_mask[None, None, :, :], float("-inf"))

    logits_f32 = attn_weights.float()
    if sinks is not None:
        sinks_4d = (
            sinks.reshape(1, H_q, 1, 1).expand(B, H_q, S, 1)
            if (sinks.ndim == 1 or (sinks.ndim == 2 and sinks.shape[-1] == 1))
            else sinks.expand(B, H_q, S, sinks.shape[-1])
        )
        logits_f32 = torch.cat([logits_f32, sinks_4d.float()], dim=-1)

    row_valid = logits_f32.amax(dim=-1, keepdim=True) > -1.0e30
    safe_logits = torch.where(row_valid, logits_f32, 0.0)
    probs = (
        batch_invariant_softmax(safe_logits, dim=-1, half_to_float=True)
        if use_direct_bi
        else F.softmax(safe_logits, dim=-1, dtype=torch.float32)
    )
    probs = torch.where(row_valid, probs, 0.0)
    if sinks is not None:
        probs = probs[..., :T_kv]
    attn_weights = probs.to(query.dtype)

    if dropout > 0.0 and module.training:
        attn_weights = F.dropout(attn_weights, p=dropout, training=True)

    v_cast = value_states if value_states.dtype == attn_weights.dtype else value_states.to(attn_weights.dtype)
    if use_direct_bi:
        attn_output = batch_invariant_bmm(
            attn_weights.contiguous().view(B * H_q, S, T_kv),
            v_cast.contiguous().view(B * H_q, T_kv, D_h),
        ).view(B, H_q, S, D_h)
    else:
        attn_output = torch.matmul(attn_weights, v_cast)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def batch_invariant_attn_res(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Fused single-pass canonical `.rn` Attention Residual (`[B, S, M_q, D]` FP32) via `c_direct`.

    Fuses `cat([block_states, partial.unsqueeze(-2)], -2)` + `UnweightedRMSNorm` +
    `Q @ K^T * D^-0.5` + online softmax + `P @ V` into ONE zero-allocation launch.
    """
    B, S, N_b, D = block_states.shape
    q_2d = query.reshape(-1, D)
    M_q = q_2d.shape[0]
    need_grad = torch.is_grad_enabled() and (
        block_states.requires_grad or partial_block_states.requires_grad or query.requires_grad
    )
    if need_grad or not block_states.is_cuda or not HAS_TRITON or D > 16384:
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        var = (stacked * stacked).mean(dim=-1, keepdim=True)
        stacked = stacked * torch.rsqrt(var + eps)
        qf = q_2d.float().view(1, 1, M_q, D).expand(B, S, M_q, D)
        scores = torch.matmul(qf, stacked.transpose(-2, -1)) * (D**-0.5)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        return torch.matmul(probs, stacked)

    blk_c = block_states if block_states.stride(-1) == 1 else block_states.contiguous()
    part_c = partial_block_states if partial_block_states.stride(-1) == 1 else partial_block_states.contiguous()
    q_c = q_2d if q_2d.is_contiguous() else q_2d.contiguous()
    out = torch.empty((B, S, M_q, D), device=blk_c.device, dtype=torch.float32)
    if B > 0 and S > 0 and M_q > 0 and D > 0:
        dev_idx = blk_c.device.index if blk_c.device.index is not None else torch.cuda.current_device()
        capturing = _is_stream_capturing()
        stream_id = _get_raw_stream(dev_idx)
        block_d = _next_pow2(D, min_val=64)
        nw = 8 if block_d >= 2048 else 4
        aligned = ((blk_c.data_ptr() | part_c.data_ptr() | q_c.data_ptr() | out.data_ptr()) & 15) == 0
        d_f = float(D)
        eps_f = float(eps)
        scaling = float(D**-0.5)
        b_s0, b_s1, b_s2 = blk_c.stride(0), blk_c.stride(1), blk_c.stride(2)
        p_s0, p_s1 = part_c.stride(0), part_c.stride(1)
        q_s0 = q_c.stride(0)
        o_s0, o_s1, o_s2 = out.stride(0), out.stride(1), out.stride(2)
        g0 = B * S
        ck_key = ("attn_res", dev_idx, blk_c.dtype, part_c.dtype, q_c.dtype, D, block_d)
        args = (
            blk_c, part_c, q_c, out,
            B, S, N_b, M_q, D, d_f, eps_f, scaling,
            b_s0, b_s1, b_s2, p_s0, p_s1, q_s0, o_s0, o_s1, o_s2,
            block_d,
        )
        if not _try_fast_launch(_HYB_CK_CACHE, ck_key, g0, M_q, 1, stream_id, aligned, args):
            ck = _canonical_attn_res_kernel[(g0, M_q)](
                blk_c, part_c, q_c, out,
                B, S, N_b, M_q, D, d_f, eps_f, scaling,
                b_s0, b_s1, b_s2, p_s0, p_s1, q_s0, o_s0, o_s1, o_s2,
                BLOCK_D=block_d, num_warps=nw,
            )
            _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)
    return out


# ==============================================================================
# 5. HuggingFace Hybrid Module Patcher (`Inkling-2-Mini` & `Qwen3.5-9B`)
# ==============================================================================

_HYB_FIO_ATTRS: tuple[str, ...] = (
    "_fio_orig_forward",
    "_fio_hybrid_patched",
    "_fio_k_w",
    "_fio_denom",
    "_fio_eps",
    "_fio_has_weight",
    "_fio_neg_a_cache",
)


def _apply_conv_mask(hidden_states: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is not None and hidden_states.shape[1] > 1:
        return hidden_states * mask[:, :, None].to(hidden_states.dtype)
    return hidden_states


def _run_cached_causal_conv1d(
    x_bct: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    cache: Any,
    conv_state: torch.Tensor | None,
    layer_idx: int,
    conv_kernel_size: int,
    seq_len: int,
    state_idx: int | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Shared cached/uncached causal `conv1d` runner for `Inkling` short-conv & `Qwen3.5` `GatedDeltaNet`."""
    if conv_state is not None and seq_len == 1 and not cache.is_recording_past(layer_idx):
        res = batch_invariant_causal_conv1d(
            x_bct,
            weight,
            bias,
            initial_state=conv_state.to(x_bct.dtype),
            output_final_state=True,
            activation=activation,
        )
        assert isinstance(res, tuple)
        conv_out, new_state = res
        conv_state.copy_(new_state.to(conv_state.dtype))
        return conv_out

    if cache is not None:
        kw: dict[str, Any] = {"conv_kernel_size": conv_kernel_size}
        if state_idx is not None:
            kw["state_idx"] = state_idx
        x_bct = cache.update_conv_state(x_bct, layer_idx, **kw)
    conv_out = batch_invariant_causal_conv1d(x_bct, weight, bias, activation=activation)
    assert isinstance(conv_out, torch.Tensor)
    return conv_out[:, :, -seq_len:] if cache is not None else conv_out


def _get_neg_a_exp(mod: nn.Module, a_log: torch.Tensor) -> torch.Tensor:
    """Return `-A_log.float().exp()`, cached by `(data_ptr, device, _version)` when non-differentiable."""
    if torch.is_grad_enabled() and a_log.requires_grad:
        return -a_log.float().exp()
    key = (a_log.data_ptr(), a_log.device, a_log._version)
    cached = getattr(mod, "_fio_neg_a_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = -a_log.detach().float().exp()
    if not (a_log.is_cuda and _is_stream_capturing()):
        mod.__dict__["_fio_neg_a_cache"] = (key, val)
    return val


def _bi_short_conv_forward(
    self_mod: nn.Module,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor | None = None,
    cache: Any = None,
    conv_mask: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> torch.Tensor:
    cache_layer_idx = self_mod.layer_idx + cache_offset
    seq_len = hidden_states.shape[1]
    conv_state = None if cache is None else cache.get_conv_state(cache_layer_idx, state_idx=self_mod.conv_idx)

    # Ultra-fast zero-allocation fused 1-token decode path (`c_direct`)
    if (
        conv_state is not None
        and seq_len == 1
        and not cache.is_recording_past(cache_layer_idx)
        and not (
            torch.is_grad_enabled()
            and (
                hidden_states.requires_grad
                or self_mod.conv1d.weight.requires_grad
                or (self_mod.conv1d.bias is not None and self_mod.conv1d.bias.requires_grad)
                or conv_state.requires_grad
            )
        )
        and hidden_states.is_cuda
        and HAS_TRITON
        and conv_state.is_contiguous()
        and 1 <= self_mod._fio_k_w <= 8
        and 1 <= conv_state.shape[2] <= 8
    ):
        B, _, C = hidden_states.shape
        K_W = self_mod._fio_k_w
        state_len = conv_state.shape[2]
        x_c = hidden_states if hidden_states.stride(2) == 1 else hidden_states.contiguous()
        w = self_mod.conv1d.weight
        if not w.is_contiguous():
            w = w.contiguous()
        b = self_mod.conv1d.bias
        has_b = b is not None
        b_arg = (b if b.is_contiguous() else b.contiguous()) if has_b else w
        out = torch.empty((B, 1, C), device=x_c.device, dtype=x_c.dtype)
        if B > 0 and C > 0:
            block_c = 64
            g1 = (C + block_c - 1) // block_c
            dev_idx = x_c.device.index if x_c.device.index is not None else torch.cuda.current_device()
            capturing = _is_stream_capturing()
            stream_id = _get_raw_stream(dev_idx)
            aligned = (
                (x_c.data_ptr() | conv_state.data_ptr() | w.data_ptr() | b_arg.data_ptr() | out.data_ptr()) & 15
            ) == 0
            sxb = x_c.stride(0)
            ssb, ssc, sst = conv_state.stride(0), conv_state.stride(1), conv_state.stride(2)
            swc, swk = w.stride(0), w.stride(2)
            sob = out.stride(0)
            denom = self_mod._fio_denom
            ck_key = ("sconv_step", dev_idx, x_c.dtype, conv_state.dtype, w.dtype, C, K_W, state_len, has_b, block_c)
            args = (
                x_c, conv_state, w, b_arg, out,
                B, C, denom, sxb, ssb, ssc, sst, swc, swk, sob,
                K_W, state_len, has_b, block_c,
            )
            if not _try_fast_launch(_HYB_CK_CACHE, ck_key, B, g1, 1, stream_id, aligned, args):
                ck = _inkling_sconv_step_kernel[(B, g1)](
                    x_c, conv_state, w, b_arg, out,
                    B, C, denom, sxb, ssb, ssc, sst, swc, swk, sob,
                    K_W=K_W, STATE_LEN=state_len, HAS_BIAS=has_b, BLOCK_C=block_c, num_warps=4,
                )
                _cache_fast_launcher(_HYB_CK_CACHE, ck_key, ck, capturing, aligned=aligned)
        return out

    input_dtype = hidden_states.dtype
    hidden_f32 = hidden_states.float()
    residual = hidden_f32
    x_bct = _apply_conv_mask(hidden_f32, conv_mask).transpose(1, 2).contiguous()
    conv_out = _run_cached_causal_conv1d(
        x_bct,
        self_mod.conv1d.weight.squeeze(1),
        self_mod.conv1d.bias,
        cache=cache,
        conv_state=conv_state,
        layer_idx=cache_layer_idx,
        conv_kernel_size=self_mod.conv_kernel_size,
        seq_len=seq_len,
        state_idx=self_mod.conv_idx,
    )
    # Divide by an fp32 device tensor, not a Python scalar: CUDA `tensor / scalar` multiplies by a
    # precomputed reciprocal, which can differ in the last fp32 bit from the correctly rounded
    # `_fdiv_rn` in the 1-token decode kernel and flip bf16 ties between prefill and decode.
    denom_t = torch.full((), self_mod._fio_denom, dtype=torch.float32, device=residual.device)
    out = torch.div(conv_out.transpose(1, 2) + residual, denom_t)
    return out.to(dtype=input_dtype)


def _canonical_l2_norm_last_dim(x_f32: torch.Tensor) -> torch.Tensor:
    """`sqrt(sum(x^2, -1, keepdim=True))` as a fixed pairwise `(2i, 2i+1)` tree of elementwise fp32 ops.

    `torch.linalg.vector_norm` picks its reduction schedule from the tensor's shape, so the same row
    can round differently in a 1-token decode call and a 49-token prefill call. Elementwise IEEE ops
    in a fixed tree give the same bits for a row no matter how many rows are reduced alongside it.
    """
    sq = x_f32 * x_f32
    d = sq.shape[-1]
    width = 1 << max(d - 1, 0).bit_length()
    if width != d:
        sq = F.pad(sq, (0, width - d))
    while sq.shape[-1] > 1:
        sq = sq[..., 0::2] + sq[..., 1::2]
    return torch.sqrt(sq)


def _bi_l2clip_forward(self_mod: nn.Module, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """`Inkling2LoopL2Clip` / `Inkling2LoopScaledL2Clip` with a canonical head-vector norm (HF semantics otherwise)."""
    input_dtype = hidden_states.dtype
    h = hidden_states.float()
    scale = getattr(self_mod, "scale", None)
    if scale is not None:
        h = h * scale.float()
    norm = _canonical_l2_norm_last_dim(h)
    return (h * (self_mod.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


def _bi_rmsnorm_1arg_forward(self_mod: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    w = self_mod.weight if self_mod._fio_has_weight else None
    return batch_invariant_rmsnorm(hidden_states, (hidden_states.shape[-1],), w, self_mod._fio_eps)


def _bi_msg_attn_res_forward(
    self_mod: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    loop_layer_idx: int,
) -> torch.Tensor:
    return batch_invariant_attn_res(
        block_states, partial_block_states, self_mod.query[loop_layer_idx], eps=self_mod._fio_eps
    )


def _bi_blk_attn_res_forward(
    self_mod: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return batch_invariant_attn_res(
        block_states, partial_block_states, self_mod.query, eps=self_mod._fio_eps
    ).unbind(-2)


def _bi_dyn_short_conv_forward(
    self_mod: nn.Module,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor,
    cache: Any = None,
    conv_mask: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs: Any,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    batch_size, seq_len, hidden_size = hidden_states.shape
    dynamic_weights = self_mod.weight_proj(dynamic_input).float()
    dynamic_weights = dynamic_weights.view(batch_size, seq_len, self_mod.num_heads, 1, self_mod.conv_kernel_size)
    weights = self_mod.static_weight.float().T.view(self_mod.num_heads, -1, self_mod.conv_kernel_size) + dynamic_weights

    hidden_f32 = hidden_states.float()
    residual = hidden_f32
    context = _apply_conv_mask(hidden_f32, conv_mask).transpose(1, 2)
    if cache is not None:
        context = cache.update_conv_state(
            context,
            self_mod.layer_idx + cache_offset,
            state_idx=self_mod.conv_idx,
            conv_kernel_size=self_mod.conv_kernel_size,
        )
    context = F.pad(context, (self_mod.conv_kernel_size - 1, 0))[..., -(seq_len + self_mod.conv_kernel_size - 1) :]
    windows = context.unfold(-1, self_mod.conv_kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(batch_size, seq_len, self_mod.num_heads, -1, self_mod.conv_kernel_size)
    seq_idx = kwargs.get("seq_idx")
    if seq_idx is not None:
        seq_idx = seq_idx.to(windows.device)
        context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, self_mod.conv_kernel_size - 1), seq_idx], dim=1)
        window_seq_idx = context_seq_idx.unfold(-1, self_mod.conv_kernel_size, 1).flip(-1)
        windows = windows * (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]
    out = _canonical_tap_dot_last_dim(windows, weights).reshape(batch_size, seq_len, hidden_size)
    out = (out + residual) / math.sqrt(2 * self_mod.conv_kernel_size + 1)
    return out.to(input_dtype)


def _bi_gdn_forward(
    self_mod: nn.Module,
    hidden_states: torch.Tensor,
    cache: Any = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    hidden_states = _apply_conv_mask(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape

    if cache is not None:
        conv_state = cache.get_conv_state(self_mod.layer_idx, state_idx=0)
        recurrent_state = cache.get_recurrent_state(self_mod.layer_idx, state_idx=0)
    else:
        conv_state, recurrent_state = None, None

    mixed_qkv = self_mod.in_proj_qkv(hidden_states).transpose(1, 2).contiguous()
    z = self_mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self_mod.head_v_dim)
    b = self_mod.in_proj_b(hidden_states)
    a = self_mod.in_proj_a(hidden_states)

    mixed_qkv = _run_cached_causal_conv1d(
        mixed_qkv,
        self_mod.conv1d.weight.squeeze(1),
        self_mod.conv1d.bias,
        cache=cache,
        conv_state=conv_state,
        layer_idx=self_mod.layer_idx,
        conv_kernel_size=self_mod.conv_kernel_size,
        seq_len=seq_len,
        activation=self_mod.activation,
    )

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv, [self_mod.key_dim, self_mod.key_dim, self_mod.value_dim], dim=-1,
    )
    query = query.reshape(batch_size, seq_len, -1, self_mod.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self_mod.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self_mod.head_v_dim)

    beta = b.sigmoid()
    g = _get_neg_a_exp(self_mod, self_mod.A_log) * F.softplus(a.float() + self_mod.dt_bias)

    core_attn_out, last_recurrent_state = batch_invariant_gated_deltanet(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=recurrent_state,
        output_final_state=(cache is not None),
        use_qk_l2norm_in_kernel=True,
    )

    if cache is not None and last_recurrent_state is not None:
        cache.update_recurrent_state(last_recurrent_state, self_mod.layer_idx)

    core_attn_out = core_attn_out.reshape(-1, self_mod.head_v_dim)
    z = z.reshape(-1, self_mod.head_v_dim)
    core_attn_out = self_mod.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return self_mod.out_proj(core_attn_out)


def _bind_hybrid_forward(mod: nn.Module, fn: Any) -> bool:
    if getattr(mod, "_fio_hybrid_patched", False):
        return False
    if not hasattr(mod, "_fio_orig_forward"):
        mod._fio_orig_forward = mod.forward  # type: ignore[attr-defined]
    mod.forward = types.MethodType(fn, mod)  # type: ignore[method-assign]
    mod._fio_hybrid_patched = True  # type: ignore[attr-defined]
    return True


def _patch_inkling_short_conv(mod: nn.Module) -> bool:
    if getattr(mod, "_fio_hybrid_patched", False):
        return False
    mod._fio_k_w = int(mod.conv_kernel_size)  # type: ignore[attr-defined]
    mod._fio_denom = float(math.sqrt(mod.conv_kernel_size + 1))  # type: ignore[attr-defined]
    return _bind_hybrid_forward(mod, _bi_short_conv_forward)


def _patch_inkling_l2clip(mod: nn.Module) -> bool:
    return _bind_hybrid_forward(mod, _bi_l2clip_forward)


def _patch_inkling_rmsnorm(mod: nn.Module, *, weighted: bool) -> bool:
    if getattr(mod, "_fio_hybrid_patched", False):
        return False
    mod._fio_has_weight = weighted  # type: ignore[attr-defined]
    mod._fio_eps = float(  # type: ignore[attr-defined]
        getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)) if weighted else getattr(mod, "eps", 1e-6)
    )
    return _bind_hybrid_forward(mod, _bi_rmsnorm_1arg_forward)


def _patch_inkling_attn_res(mod: nn.Module, *, is_message: bool) -> bool:
    if getattr(mod, "_fio_hybrid_patched", False):
        return False
    mod._fio_eps = float(getattr(getattr(mod, "norm", None), "eps", 1e-6))  # type: ignore[attr-defined]
    return _bind_hybrid_forward(mod, _bi_msg_attn_res_forward if is_message else _bi_blk_attn_res_forward)


def _patch_inkling_dynamic_short_conv(mod: nn.Module) -> bool:
    return _bind_hybrid_forward(mod, _bi_dyn_short_conv_forward)


def _patch_qwen35_gated_deltanet(mod: nn.Module) -> bool:
    return _bind_hybrid_forward(mod, _bi_gdn_forward)


def _patch_attn_config(cfg: Any) -> bool:
    if cfg is not None and hasattr(cfg, "_attn_implementation") and cfg._attn_implementation != "fleet_invariant":
        if not hasattr(cfg, "_fio_orig_attn_impl"):
            cfg._fio_orig_attn_impl = cfg._attn_implementation
        cfg._attn_implementation = "fleet_invariant"
        return True
    return False


def patch_hf_hybrid_modules(model: nn.Module) -> dict[str, int]:
    """
    Patch hybrid sequence modules & attention interfaces on a HuggingFace model in-place:
      - `Inkling-2-Mini`: `Inkling2LoopShortConvolution` / `Inkling2ShortConvolution` (`sconv`),
        `Inkling2LoopDynamicShortConvolution` / `Inkling2DynamicShortConvolution`,
        `Inkling2*RMSNorm` (weighted & unweighted), `Inkling2*L2Clip` / `Inkling2*ScaledL2Clip`
        (canonical head-vector norm), and `Inkling2*AttentionResidual`
        (block & message attention residuals)
      - `Qwen/Qwen3.5-9B`: `Qwen3_5GatedDeltaNet` / `Qwen3_5MoeGatedDeltaNet` (canonical `conv1d`
        + unified `GatedDeltaNet` chain)
      - Attention: registers `"fleet_invariant"` (`BI-FlashDecode` + hooked eager fallback) in
        `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS` and switches model configs to it.

    Idempotent: calling `patch_hf_hybrid_modules(model)` multiple times is safe.
    """
    patched_sconv = 0
    patched_dyn_sconv = 0
    patched_gdn = 0
    patched_rmsnorm = 0
    patched_attn_res = 0
    patched_l2clip = 0
    patched_attn_configs = 0

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["fleet_invariant"] = batch_invariant_hf_attention_forward
        has_hf_registry = True
    except Exception:
        has_hf_registry = False

    if has_hf_registry:
        cfg = getattr(model, "config", None)
        for c in (cfg, getattr(cfg, "text_config", None)):
            if _patch_attn_config(c):
                patched_attn_configs += 1

    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name in ("Inkling2LoopShortConvolution", "Inkling2ShortConvolution"):
            if _patch_inkling_short_conv(mod):
                patched_sconv += 1
        elif cls_name in ("Inkling2LoopDynamicShortConvolution", "Inkling2DynamicShortConvolution"):
            if _patch_inkling_dynamic_short_conv(mod):
                patched_dyn_sconv += 1
        elif cls_name in ("Inkling2LoopRMSNorm", "Inkling2RMSNorm"):
            if _patch_inkling_rmsnorm(mod, weighted=True):
                patched_rmsnorm += 1
        elif cls_name in ("Inkling2LoopUnweightedRMSNorm", "Inkling2UnweightedRMSNorm"):
            if _patch_inkling_rmsnorm(mod, weighted=False):
                patched_rmsnorm += 1
        elif cls_name in ("Inkling2LoopL2Clip", "Inkling2L2Clip", "Inkling2LoopScaledL2Clip", "Inkling2ScaledL2Clip"):
            if _patch_inkling_l2clip(mod):
                patched_l2clip += 1
        elif cls_name in ("Inkling2LoopBlockAttentionResidual", "Inkling2BlockAttentionResidual"):
            if _patch_inkling_attn_res(mod, is_message=False):
                patched_attn_res += 1
        elif cls_name in ("Inkling2LoopMessageAttentionResidual", "Inkling2MessageAttentionResidual"):
            if _patch_inkling_attn_res(mod, is_message=True):
                patched_attn_res += 1
        elif "gateddeltanet" in cls_name.lower() and hasattr(mod, "conv1d") and hasattr(mod, "in_proj_qkv"):
            if _patch_qwen35_gated_deltanet(mod):
                patched_gdn += 1
        elif has_hf_registry and _patch_attn_config(getattr(mod, "config", None)):
            patched_attn_configs += 1

    return {
        "patched_short_conv": patched_sconv,
        "patched_dynamic_short_conv": patched_dyn_sconv,
        "patched_gated_deltanet": patched_gdn,
        "patched_rmsnorm": patched_rmsnorm,
        "patched_attn_res": patched_attn_res,
        "patched_l2_clip": patched_l2clip,
        "patched_attention_configs": patched_attn_configs,
    }


def unpatch_hf_hybrid_modules(model: nn.Module) -> int:
    """Restore original `.forward` methods, config `_attn_implementation`, and clean up `_fio_*` attributes."""
    unpatched = 0
    cfg = getattr(model, "config", None)
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and hasattr(c, "_fio_orig_attn_impl"):
            c._attn_implementation = c._fio_orig_attn_impl
            delattr(c, "_fio_orig_attn_impl")

    for mod in model.modules():
        if getattr(mod, "_fio_hybrid_patched", False):
            if hasattr(mod, "_fio_orig_forward"):
                mod.forward = mod._fio_orig_forward  # type: ignore[method-assign]
                unpatched += 1
            for attr in _HYB_FIO_ATTRS:
                if attr in mod.__dict__:
                    del mod.__dict__[attr]
        mod_cfg = getattr(mod, "config", None)
        if mod_cfg is not None and hasattr(mod_cfg, "_fio_orig_attn_impl"):
            mod_cfg._attn_implementation = mod_cfg._fio_orig_attn_impl
            delattr(mod_cfg, "_fio_orig_attn_impl")
    return unpatched


__all__ = [
    "batch_invariant_attn_res",
    "batch_invariant_causal_conv1d",
    "batch_invariant_gated_deltanet",
    "batch_invariant_hf_attention_forward",
    "patch_hf_hybrid_modules",
    "unpatch_hf_hybrid_modules",
]
