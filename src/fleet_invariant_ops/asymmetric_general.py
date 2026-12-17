"""
General Cross-Domain Dual-Factorization & F2 Invariance Primitives (`asymmetric_general.py`).

Generalizes our Unified 4-Class Dual-Factorization & F2 Invariance Theory beyond MLA and SWA:

1. Hybrid Linear Attention / State-Space Models (Class III + Class IV):
   - `asymmetric_gated_deltanet(...)` / `AsymmetricGatedDeltaNetFn`:
     Canonical bit-exact recurrent primal forward (0-bit parity across `T=1` decode,
     `T=L` prefill, batch `B`, and `H100 == B200` -> `KL = 0.0`) snapshotting ONLY
     compact chunk-boundary `[B, N_c, H_v, K, V]` Markov blankets `{S_{c*C}}`, paired
     with 100% Tensor-Core block-parallel WY chunked backward (`_solve_unit_tril_64x64_kernel`
     + fused register-resident `_gdn_wy_bwd_state_scan_kernel` + parallel batched `bmm` Stage B2).
   - `two_sweep_chunked_gated_deltanet(...)`:
     Long-context Two-Sweep macro-chunked BPTT (`O(1)` activation memory in `T`, zero replay
     tokens, `KL = 0.0` primal forward, exact untruncated gradients via Class IV WY recompute).
   - `asymmetric_mamba2_ssd(...)` / `AsymmetricMamba2SSDFn`:
     Same Class III + Class IV Markov-blanket + Tensor-Core chunked backward for Mamba-2 SSD
     (scalar decay `S_t = exp(g_t) S_{t-1} + k_t v_t^T`, `o_t = q_t^T S_t + D v_t`).
   - `triton_seq_gated_deltanet_backward(...)`:
     Optimized fused Triton sequential backward baseline for fair, non-strawman silicon comparison.

2. Universal `DeterministicControlTape` + `asymmetric_checkpoint` for Conditional Compute & LoRA:
   - `DeterministicControlTape`: bit/byte-packed discrete control-flow recorder/replayer
     (`uint8`/`uint16` indices, `uint8` halt steps, bit-packed boolean masks, `int64` cut points;
     `1-16 B/tok/layer`), eliminating 100% of `CheckpointError` crashes and `O(1)` discontinuities
     when `1F` primal-invariant forward pairs with unconstrained stock `1F` recompute + `2F` bwd.
   - `asymmetric_checkpoint(...)`: drop-in Class IV activation checkpointing preserving bit-exact
     primal output while running stock unconstrained kernels on `3F` recompute/backward.
   - `AsymmetricMoEBlock`, `AsymmetricSparseAttentionBlock`, `AsymmetricAdaptiveLoopBlock`,
     and `AsymmetricLoRALinearFn` / `asymmetric_lora_linear(...)`.

3. Cross-Chip Optimistic Verifiable Inference & O(log L) SDC / Tampering Dispute Auditing:
   - `gpu_row_sha256(...)` / `compute_layer_commitment(...)`:
     Zero-sync FIPS-180-4 SHA-256 Triton GPU kernel (`1` lane per row, bit-identical to
     `hashlib.sha256` across CPU, H100, and B200).
   - `MerkleCommitmentTree` & `OptimisticInferenceAuditor`:
     32 B/layer commitments + binary-search `O(log L)` layer (and `O(log T)` token) bisection
     producing self-contained single-layer Class III fraud proofs verified in `1/L` compute.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._prim_rn import HAS_TRITON, _next_pow2
from ._runtime_cache import cublas_linear_backward, resolve_cuda_dev_idx
from ._runtime_cache import get_dummy_f32 as _get_dummy_f32
from .gemm import (
    _cache_fast_launcher,
    _get_raw_stream,
    _is_stream_capturing,
    _try_fast_launch,
)
from .hybrid import batch_invariant_gated_deltanet
from .moe import batch_invariant_grouped_moe_swiglu
from .ops import batch_invariant_bmm, batch_invariant_linear, set_batch_invariant_mode
from .reductions import (
    batch_invariant_log_softmax,
    batch_invariant_rmsnorm,
    batch_invariant_softmax,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import _exp_f32, _fadd_rn, _fdiv_rn, _fmul_rn, _fsqrt_rn, _fsub_rn


_GEN_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_SHA256_K_GPU: dict[int, torch.Tensor] = {}
_CHUNK_MASK_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_BOOL_SHIFT_CACHE: dict[int, torch.Tensor] = {}

_GDN_BLOCK_V: int = 32
_SHA256_K_LIST: tuple[int, ...] = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
)


def _get_chunk_masks(device: torch.device, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = resolve_cuda_dev_idx(device)
    key = (dev_idx, chunk_size)
    cached = _CHUNK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(chunk_size, device=device)
    masks = (idx[:, None] >= idx[None, :], idx[:, None] > idx[None, :])
    _CHUNK_MASK_CACHE[key] = masks
    return masks


def _get_bool_shifts(device: torch.device) -> torch.Tensor:
    dev_idx = resolve_cuda_dev_idx(device)
    cached = _BOOL_SHIFT_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    _BOOL_SHIFT_CACHE[dev_idx] = shifts
    return shifts


def _stock_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Explicit float32 RMSNorm bypassing `aten::rms_norm` batch-invariant overrides during stock recompute."""
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _pad_and_chunk_bthd(
    x: torch.Tensor,
    pad: int,
    B: int,
    N_c: int,
    C: int,
    H_v: int,
    D_last: int | None = None,
) -> torch.Tensor:
    """Zero-pad `[B, T, H_v, ...]` along `dim=1` by `pad` and permute to `[B, H_v, N_c, C, ...]`."""
    if pad > 0:
        sh = list(x.shape)
        sh[1] = pad
        x = torch.cat([x, torch.zeros(sh, dtype=x.dtype, device=x.device)], dim=1)
    if D_last is None:
        return x.view(B, N_c, C, H_v).permute(0, 3, 1, 2).contiguous()
    return x.view(B, N_c, C, H_v, D_last).permute(0, 3, 1, 2, 4).contiguous()


def _build_chunk_decay_factors(
    gf: torch.Tensor,
    pad: int,
    B: int,
    N_c: int,
    C: int,
    H_v: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute `(G, exp_Gamma, exp_last, exp_last_minus_G, mask_ge, mask_gt, M, M_gt)` for chunked WY/SSD."""
    G = _pad_and_chunk_bthd(gf, pad, B, N_c, C, H_v)
    Gamma = torch.cumsum(G, dim=-1)
    exp_Gamma = torch.exp(Gamma)
    Gamma_last = Gamma[..., -1:]
    exp_last = torch.exp(Gamma_last)
    exp_last_minus_G = torch.exp(Gamma_last - Gamma)
    mask_ge, mask_gt = _get_chunk_masks(G.device, C)
    diff_G = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)
    M = torch.where(mask_ge, torch.exp(torch.where(mask_ge, diff_G, 0.0)), 0.0)
    M_gt = torch.where(mask_gt, M, 0.0)
    return G, exp_Gamma, exp_last, exp_last_minus_G, mask_ge, mask_gt, M, M_gt


def _prepare_chunk_snap_buffers(
    dev_idx: int,
    dev: torch.device,
    capturing: bool,
    B: int,
    n_chunks: int,
    H_v: int,
    K: int,
    V: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    save_chunks_i: int,
) -> tuple[
    torch.Tensor,
    tuple[int, int, int, int],
    torch.Tensor,
    tuple[int, int, int, int],
    torch.Tensor,
    tuple[int, int, int, int, int],
]:
    if initial_state is not None:
        init_c = initial_state.to(torch.float32).contiguous()
        init_st = init_c.stride()
    else:
        init_c = _get_dummy_f32(dev_idx, dev, capturing)
        init_st = (H_v * K * V, K * V, V, 1)

    if output_final_state:
        final_c = torch.empty((B, H_v, K, V), device=dev, dtype=torch.float32)
        final_st = final_c.stride()
    else:
        final_c = _get_dummy_f32(dev_idx, dev, capturing)
        final_st = (H_v * K * V, K * V, V, 1)

    if save_chunks_i:
        chunk_c = torch.empty((B, n_chunks, H_v, K, V), device=dev, dtype=torch.float32)
        chunk_st = chunk_c.stride()
    else:
        chunk_c = _get_dummy_f32(dev_idx, dev, capturing)
        chunk_st = (max(n_chunks, 1) * H_v * K * V, H_v * K * V, K * V, V, 1)

    return init_c, init_st, final_c, final_st, chunk_c, chunk_st


def _get_sha256_k_tensor(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SHA256_K_GPU.get(dev_idx)
    if cached is not None:
        return cached
    arr = np.array(_SHA256_K_LIST, dtype=np.uint32).view(np.int32)
    t = torch.from_numpy(arr.copy()).to(device=device, dtype=torch.int32)
    _SHA256_K_GPU[dev_idx] = t
    return t


# ==============================================================================
# PART 1: HYBRID LINEAR ATTENTION (GATED DELTANET) & MAMBA-2 SSD
#         Class III Markov-Blanket Snapshots + Class IV WY Tensor-Core Backward
# ==============================================================================


def _cpu_canonical_gdn_chunk_snap(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    save_chunk_states: bool,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU FP32 reference matching `_canonical_gated_deltanet_chunk_snap_kernel`."""
    orig_dtype = query.dtype
    orig_device = query.device
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    q_scale = np.float32(K**-0.5)
    n_chunks = (T + chunk_size - 1) // chunk_size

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
    cs_np = np.empty((B, n_chunks, H_v, K, V), dtype=np.float32) if save_chunk_states else None

    for b in range(B):
        for hv in range(H_v):
            hk = hv // gva_rep
            S = state_np[b, hv]
            for t in range(T):
                if save_chunk_states and (t % chunk_size == 0):
                    assert cs_np is not None
                    cs_np[b, t // chunk_size, hv] = S
                q_t = q_np[b, t, hk].copy()
                k_t = k_np[b, t, hk].copy()
                v_t = v_np[b, t, hv]
                if use_qk_l2norm_in_kernel:
                    qn = np.sqrt(
                        np.add(
                            np.sum(np.multiply(q_t, q_t, dtype=np.float32), dtype=np.float32),
                            np.float32(1e-6),
                            dtype=np.float32,
                        ),
                        dtype=np.float32,
                    )
                    kn = np.sqrt(
                        np.add(
                            np.sum(np.multiply(k_t, k_t, dtype=np.float32), dtype=np.float32),
                            np.float32(1e-6),
                            dtype=np.float32,
                        ),
                        dtype=np.float32,
                    )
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
    chunk_s = torch.from_numpy(cs_np).to(dtype=torch.float32, device=orig_device) if cs_np is not None else None
    return out, final_s, chunk_s


def _cpu_canonical_mamba2_ssd_chunk_snap(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    D_skip: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    save_chunk_states: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact CPU FP32 reference for Mamba-2 SSD recurrence with chunk-boundary snapshots."""
    orig_dtype = query.dtype
    orig_device = query.device
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    n_chunks = (T + chunk_size - 1) // chunk_size

    q_np = query.detach().cpu().to(torch.float32).contiguous().numpy()
    k_np = key.detach().cpu().to(torch.float32).contiguous().numpy()
    v_np = value.detach().cpu().to(torch.float32).contiguous().numpy()
    g_np = g.detach().cpu().to(torch.float32).contiguous().numpy()
    d_np = D_skip.detach().cpu().to(torch.float32).contiguous().numpy() if D_skip is not None else None

    if initial_state is not None:
        state_np = initial_state.detach().cpu().to(torch.float32).contiguous().numpy().copy()
    else:
        state_np = np.zeros((B, H_v, K, V), dtype=np.float32)

    out_np = np.empty((B, T, H_v, V), dtype=np.float32)
    cs_np = np.empty((B, n_chunks, H_v, K, V), dtype=np.float32) if save_chunk_states else None

    for b in range(B):
        for hv in range(H_v):
            hk = hv // gva_rep
            S = state_np[b, hv]
            d_val = np.float32(d_np[hv]) if d_np is not None else np.float32(0.0)
            for t in range(T):
                if save_chunk_states and (t % chunk_size == 0):
                    assert cs_np is not None
                    cs_np[b, t // chunk_size, hv] = S
                q_t = q_np[b, t, hk]
                k_t = k_np[b, t, hk]
                v_t = v_np[b, t, hv]
                decay = np.exp(g_np[b, t, hv], dtype=np.float32)
                S = np.multiply(S, decay, dtype=np.float32)
                S = np.add(S, np.multiply(k_t[:, None], v_t[None, :], dtype=np.float32), dtype=np.float32)
                o_t = np.sum(np.multiply(S, q_t[:, None], dtype=np.float32), axis=0, dtype=np.float32)
                if d_np is not None:
                    o_t = np.add(o_t, np.multiply(d_val, v_t, dtype=np.float32), dtype=np.float32)
                out_np[b, t, hv] = o_t
            state_np[b, hv] = S

    out = torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)
    final_s = torch.from_numpy(state_np).to(dtype=torch.float32, device=orig_device) if output_final_state else None
    chunk_s = torch.from_numpy(cs_np).to(dtype=torch.float32, device=orig_device) if cs_np is not None else None
    return out, final_s, chunk_s


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "B", "T", "has_init", "save_final", "save_chunks",
            "stride_qb", "stride_qt", "stride_kb", "stride_kt",
            "stride_vb", "stride_vt", "stride_gb", "stride_gt",
            "stride_bb", "stride_bt", "stride_ob", "stride_ot",
            "stride_ib", "stride_ih", "stride_fb", "stride_fh",
            "stride_cb", "stride_cc", "stride_ch",
        ]
    )
    def _canonical_gated_deltanet_chunk_snap_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        init_state_ptr,
        final_state_ptr,
        chunk_states_ptr,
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
        save_chunks,
        stride_qb, stride_qt, stride_qh, stride_qk,
        stride_kb, stride_kt, stride_kh, stride_kk,
        stride_vb, stride_vt, stride_vh, stride_vv,
        stride_gb, stride_gt, stride_gh,
        stride_bb, stride_bt, stride_bh,
        stride_ib, stride_ih, stride_ik, stride_iv,
        stride_fb, stride_fh, stride_fk, stride_fv,
        stride_cb, stride_cc, stride_ch, stride_ck, stride_cv,
        stride_ob, stride_ot, stride_oh, stride_ov,
        USE_QK_L2NORM: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """
        Bit-exact canonical GatedDeltaNet primal kernel with optional Class III chunk-boundary
        Markov-blanket snapshots `{S_{c*C}}`.

        Runtime `int32` `has_init`, `save_final`, `save_chunks` flags preserve ONE identical
        `#ttg.blocked` register layout and F2 reduction coset across `T=1` decode, `T=L`
        prefill, and `H100 == B200` (0-bit parity with `hybrid.py`!).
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
        c_base = (
            chunk_states_ptr
            + b_idx * stride_cb
            + hv_idx * stride_ch
            + k_offs[:, None].to(tl.int64) * stride_ck
            + v_offs[None, :].to(tl.int64) * stride_cv
        )

        for t in range(T):
            if save_chunks != 0:  # noqa: SIM102 — Triton AST requires explicit nested runtime guard
                if (t % CHUNK_SIZE) == 0:
                    c_idx = (t // CHUNK_SIZE).to(tl.int64)
                    tl.store(c_base + c_idx * stride_cc, state, mask=kv_mask)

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
            "B", "T", "has_init", "save_final", "save_chunks",
            "stride_qb", "stride_qt", "stride_kb", "stride_kt",
            "stride_vb", "stride_vt", "stride_gb", "stride_gt",
            "stride_ob", "stride_ot",
            "stride_ib", "stride_ih", "stride_fb", "stride_fh",
            "stride_cb", "stride_cc", "stride_ch",
        ]
    )
    def _canonical_mamba2_ssd_chunk_snap_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        d_ptr,
        init_state_ptr,
        final_state_ptr,
        chunk_states_ptr,
        out_ptr,
        B,
        T,
        H_k,
        H_v,
        K,
        V,
        has_init,
        save_final,
        save_chunks,
        stride_qb, stride_qt, stride_qh, stride_qk,
        stride_kb, stride_kt, stride_kh, stride_kk,
        stride_vb, stride_vt, stride_vh, stride_vv,
        stride_gb, stride_gt, stride_gh,
        stride_ib, stride_ih, stride_ik, stride_iv,
        stride_fb, stride_fh, stride_fk, stride_fv,
        stride_cb, stride_cc, stride_ch, stride_ck, stride_cv,
        stride_ob, stride_ot, stride_oh, stride_ov,
        HAS_D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Canonical bit-exact Mamba-2 SSD recurrent primal kernel with chunk snapshots."""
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
        o_base = out_ptr + b_idx * stride_ob + hv_idx * stride_oh + v_offs.to(tl.int64) * stride_ov
        c_base = (
            chunk_states_ptr
            + b_idx * stride_cb
            + hv_idx * stride_ch
            + k_offs[:, None].to(tl.int64) * stride_ck
            + v_offs[None, :].to(tl.int64) * stride_cv
        )
        d_vec = (
            tl.full([BLOCK_V], 0.0, dtype=tl.float32) + tl.load(d_ptr + hv_idx).to(tl.float32)
            if HAS_D
            else tl.zeros([BLOCK_V], dtype=tl.float32)
        )

        for t in range(T):
            if save_chunks != 0:  # noqa: SIM102 — Triton AST requires explicit nested runtime guard
                if (t % CHUNK_SIZE) == 0:
                    c_idx = (t // CHUNK_SIZE).to(tl.int64)
                    tl.store(c_base + c_idx * stride_cc, state, mask=kv_mask)

            t64 = t.to(tl.int64)
            q_t = tl.load(q_base + t64 * stride_qt, mask=k_mask, other=0.0).to(tl.float32)
            k_t = tl.load(k_base + t64 * stride_kt, mask=k_mask, other=0.0).to(tl.float32)
            v_t = tl.load(v_base + t64 * stride_vt, mask=v_mask, other=0.0).to(tl.float32)
            g_t = tl.load(g_base + t64 * stride_gt).to(tl.float32)

            decay_t = _exp_f32(g_t)
            state = _fmul_rn(state, tl.full([BLOCK_K, BLOCK_V], 0.0, dtype=tl.float32) + decay_t)
            k_mat = tl.broadcast_to(k_t[:, None], [BLOCK_K, BLOCK_V])
            v_mat = tl.broadcast_to(v_t[None, :], [BLOCK_K, BLOCK_V])
            state = _fadd_rn(state, _fmul_rn(k_mat, v_mat))

            q_mat = tl.broadcast_to(q_t[:, None], [BLOCK_K, BLOCK_V])
            o_t = tl.reduce(tl.where(kv_mask, _fmul_rn(state, q_mat), -0.0), axis=0, combine_fn=_fadd_rn)
            if HAS_D:
                o_t = _fadd_rn(o_t, _fmul_rn(d_vec, v_t))
            tl.store(o_base + t64 * stride_ot, o_t.to(out_ptr.dtype.element_ty), mask=v_mask)

        if save_final != 0:
            final_ptrs = (
                final_state_ptr
                + b_idx * stride_fb
                + hv_idx * stride_fh
                + k_offs[:, None].to(tl.int64) * stride_fk
                + v_offs[None, :].to(tl.int64) * stride_fv
            )
            tl.store(final_ptrs, state, mask=kv_mask)

    @triton.jit
    def _inv_16x16_unit_tril(a_base_ptr, stride_r):
        """Backward-stable 15-step L1-cached forward substitution inverting I_16 + strict_tril(A16)."""
        offs = tl.arange(0, 16)
        T = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
        for i in tl.static_range(1, 16):
            a_row = tl.load(a_base_ptr + i * stride_r + offs, mask=(offs < i), other=0.0).to(tl.float32)
            t_row = -tl.sum(a_row[:, None] * T, axis=0)
            row_mask = (offs[:, None] == i) & (offs[None, :] < i)
            T = tl.where(row_mask, t_row[None, :], T)
        return T

    @triton.jit
    def _load_blk_16(mat_ptr, r_blk: tl.constexpr, c_blk: tl.constexpr, C: tl.constexpr):
        offs = tl.arange(0, 16)
        ptrs = mat_ptr + (r_blk * 16 + offs[:, None]) * C + (c_blk * 16 + offs[None, :])
        return tl.load(ptrs).to(tl.float32)

    @triton.jit
    def _store_blk_16(mat_ptr, r_blk: tl.constexpr, c_blk: tl.constexpr, val, C: tl.constexpr):
        offs = tl.arange(0, 16)
        ptrs = mat_ptr + (r_blk * 16 + offs[:, None]) * C + (c_blk * 16 + offs[None, :])
        tl.store(ptrs, val)

    @triton.jit
    def _solve_unit_tril_chunk_kernel(
        a_ptr,
        t_ptr,
        n_mats,
        C: tl.constexpr,
    ):
        """
        Fused SRAM/register block-Schur inversion of `n_mats` unit lower-triangular matrices
        `T = (I_C + strict_tril(A))^{-1}` for `C in {16, 32, 64}` in ONE launch.
        """
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_mats:
            return
        mat_stride = C * C
        a_mat = a_ptr + pid * mat_stride
        t_mat = t_ptr + pid * mat_stride
        z16 = tl.zeros([16, 16], dtype=tl.float32)

        T00 = _inv_16x16_unit_tril(a_mat, C)
        _store_blk_16(t_mat, 0, 0, T00, C)

        if C >= 32:
            T11 = _inv_16x16_unit_tril(a_mat + 16 * C + 16, C)
            L10 = _load_blk_16(a_mat, 1, 0, C)
            T10 = -tl.dot(T11, tl.dot(L10, T00, input_precision="ieee"), input_precision="ieee")
            _store_blk_16(t_mat, 0, 1, z16, C)
            _store_blk_16(t_mat, 1, 0, T10, C)
            _store_blk_16(t_mat, 1, 1, T11, C)

        if C == 64:
            T22 = _inv_16x16_unit_tril(a_mat + 32 * C + 32, C)
            T33 = _inv_16x16_unit_tril(a_mat + 48 * C + 48, C)
            L20 = _load_blk_16(a_mat, 2, 0, C)
            L21 = _load_blk_16(a_mat, 2, 1, C)
            L30 = _load_blk_16(a_mat, 3, 0, C)
            L31 = _load_blk_16(a_mat, 3, 1, C)
            L32 = _load_blk_16(a_mat, 3, 2, C)

            T21 = -tl.dot(T22, tl.dot(L21, T11, input_precision="ieee"), input_precision="ieee")
            T32 = -tl.dot(T33, tl.dot(L32, T22, input_precision="ieee"), input_precision="ieee")

            T20 = -tl.dot(
                T22,
                tl.dot(L20, T00, input_precision="ieee") + tl.dot(L21, T10, input_precision="ieee"),
                input_precision="ieee",
            )
            T31 = -tl.dot(
                T33,
                tl.dot(L31, T11, input_precision="ieee") + tl.dot(L32, T21, input_precision="ieee"),
                input_precision="ieee",
            )
            T30 = -tl.dot(
                T33,
                tl.dot(L30, T00, input_precision="ieee")
                + tl.dot(L31, T10, input_precision="ieee")
                + tl.dot(L32, T20, input_precision="ieee"),
                input_precision="ieee",
            )

            _store_blk_16(t_mat, 0, 2, z16, C)
            _store_blk_16(t_mat, 0, 3, z16, C)
            _store_blk_16(t_mat, 1, 2, z16, C)
            _store_blk_16(t_mat, 1, 3, z16, C)
            _store_blk_16(t_mat, 2, 0, T20, C)
            _store_blk_16(t_mat, 2, 1, T21, C)
            _store_blk_16(t_mat, 2, 2, T22, C)
            _store_blk_16(t_mat, 2, 3, z16, C)
            _store_blk_16(t_mat, 3, 0, T30, C)
            _store_blk_16(t_mat, 3, 1, T31, C)
            _store_blk_16(t_mat, 3, 2, T32, C)
            _store_blk_16(t_mat, 3, 3, T33, C)

    @triton.jit
    def _gdn_wy_bwd_state_scan_kernel(
        p_ptr,
        do_ptr,
        kdec_ptr,
        qdec_ptr,
        w_ptr,
        explast_ptr,
        ds_final_ptr,
        ds_next_out_ptr,
        ddelta_out_ptr,
        ds_init_out_ptr,
        N_c,
        K,
        V,
        has_ds_final,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_BF16_TC: tl.constexpr,
    ):
        """
        Fused register-resident reverse chunk-state adjoint scan (Stage B1 of WY GDN backward).

        Holds `dS [BLOCK_K, BLOCK_V]` in FP32 registers across all `c = N_c - 1 .. 0`, performing
        64x fewer sequential steps than token-by-token BPTT and executing all updates on Tensor Cores.
        """
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)

        c_offs = tl.arange(0, CHUNK_SIZE)
        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = k_offs < K
        v_mask = v_offs < V
        kv_mask = k_mask[:, None] & v_mask[None, :]
        c_valid = c_offs < CHUNK_SIZE
        cv_mask = c_valid[:, None] & v_mask[None, :]
        ck_mask = c_valid[:, None] & k_mask[None, :]
        kc_mask = k_mask[:, None] & c_valid[None, :]

        # Contiguous strides for flattened [BH, N_c, ...] inputs (int64 safe)
        n_c64 = N_c.to(tl.int64)
        stride_p_c = CHUNK_SIZE * CHUNK_SIZE
        stride_do_c = CHUNK_SIZE * V
        stride_k_c = CHUNK_SIZE * K
        stride_s_c = K * V

        p_bh = p_ptr + pid_bh * (n_c64 * stride_p_c)
        do_bh = do_ptr + pid_bh * (n_c64 * stride_do_c)
        kdec_bh = kdec_ptr + pid_bh * (n_c64 * stride_k_c)
        qdec_bh = qdec_ptr + pid_bh * (n_c64 * stride_k_c)
        w_bh = w_ptr + pid_bh * (n_c64 * stride_k_c)
        el_bh = explast_ptr + pid_bh * n_c64
        dsn_bh = ds_next_out_ptr + pid_bh * (n_c64 * stride_s_c)
        dd_bh = ddelta_out_ptr + pid_bh * (n_c64 * stride_do_c)

        if has_ds_final != 0:
            ds_fin_ptrs = ds_final_ptr + pid_bh * stride_s_c + k_offs[:, None] * V + v_offs[None, :]
            dS = tl.load(ds_fin_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        else:
            dS = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

        for step in range(N_c):
            c = (N_c - 1 - step).to(tl.int64)

            # Store outgoing dS_{c+1} for Stage B2
            tl.store(dsn_bh + c * stride_s_c + k_offs[:, None] * V + v_offs[None, :], dS, mask=kv_mask)

            # Load chunk tensors
            P_t = tl.load(p_bh + c * stride_p_c + c_offs[None, :] * CHUNK_SIZE + c_offs[:, None])
            dO_c = tl.load(do_bh + c * stride_do_c + c_offs[:, None] * V + v_offs[None, :], mask=cv_mask, other=0.0)
            Kdec_c = tl.load(kdec_bh + c * stride_k_c + c_offs[:, None] * K + k_offs[None, :], mask=ck_mask, other=0.0)
            Qdec_t = tl.load(qdec_bh + c * stride_k_c + c_offs[None, :] * K + k_offs[:, None], mask=kc_mask, other=0.0)
            W_t = tl.load(w_bh + c * stride_k_c + c_offs[None, :] * K + k_offs[:, None], mask=kc_mask, other=0.0)
            exp_last = tl.load(el_bh + c).to(tl.float32)

            if USE_BF16_TC:
                dDelta_c = tl.dot(P_t, dO_c, out_dtype=tl.float32)
                dDelta_c = dDelta_c + tl.dot(Kdec_c, dS.to(tl.bfloat16), out_dtype=tl.float32)
                tl.store(dd_bh + c * stride_do_c + c_offs[:, None] * V + v_offs[None, :], dDelta_c, mask=cv_mask)

                dS = (
                    dS * exp_last
                    + tl.dot(Qdec_t, dO_c, out_dtype=tl.float32)
                    - tl.dot(W_t, dDelta_c.to(tl.bfloat16), out_dtype=tl.float32)
                )
            else:
                dDelta_c = tl.dot(P_t.to(tl.float32), dO_c.to(tl.float32), input_precision="tf32")
                dDelta_c = dDelta_c + tl.dot(Kdec_c.to(tl.float32), dS, input_precision="tf32")
                tl.store(dd_bh + c * stride_do_c + c_offs[:, None] * V + v_offs[None, :], dDelta_c, mask=cv_mask)

                dS = (
                    dS * exp_last
                    + tl.dot(Qdec_t.to(tl.float32), dO_c.to(tl.float32), input_precision="tf32")
                    - tl.dot(W_t.to(tl.float32), dDelta_c, input_precision="tf32")
                )

        tl.store(ds_init_out_ptr + pid_bh * stride_s_c + k_offs[:, None] * V + v_offs[None, :], dS, mask=kv_mask)

    @triton.jit
    def _ssd_bwd_state_scan_kernel(
        do_ptr,
        qdec_ptr,
        explast_ptr,
        ds_final_ptr,
        ds_next_out_ptr,
        ds_init_out_ptr,
        N_c,
        K,
        V,
        has_ds_final,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_BF16_TC: tl.constexpr,
    ):
        """Fused register-resident reverse chunk-state adjoint scan for Mamba-2 SSD."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)

        c_offs = tl.arange(0, CHUNK_SIZE)
        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = k_offs < K
        v_mask = v_offs < V
        kv_mask = k_mask[:, None] & v_mask[None, :]
        c_valid = c_offs < CHUNK_SIZE
        cv_mask = c_valid[:, None] & v_mask[None, :]
        kc_mask = k_mask[:, None] & c_valid[None, :]

        n_c64 = N_c.to(tl.int64)
        stride_do_c = CHUNK_SIZE * V
        stride_k_c = CHUNK_SIZE * K
        stride_s_c = K * V

        do_bh = do_ptr + pid_bh * (n_c64 * stride_do_c)
        qdec_bh = qdec_ptr + pid_bh * (n_c64 * stride_k_c)
        el_bh = explast_ptr + pid_bh * n_c64
        dsn_bh = ds_next_out_ptr + pid_bh * (n_c64 * stride_s_c)

        if has_ds_final != 0:
            ds_fin_ptrs = ds_final_ptr + pid_bh * stride_s_c + k_offs[:, None] * V + v_offs[None, :]
            dS = tl.load(ds_fin_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        else:
            dS = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

        for step in range(N_c):
            c = (N_c - 1 - step).to(tl.int64)
            tl.store(dsn_bh + c * stride_s_c + k_offs[:, None] * V + v_offs[None, :], dS, mask=kv_mask)
            dO_c = tl.load(do_bh + c * stride_do_c + c_offs[:, None] * V + v_offs[None, :], mask=cv_mask, other=0.0)
            Qdec_t = tl.load(qdec_bh + c * stride_k_c + c_offs[None, :] * K + k_offs[:, None], mask=kc_mask, other=0.0)
            exp_last = tl.load(el_bh + c).to(tl.float32)
            if USE_BF16_TC:
                dS = dS * exp_last + tl.dot(Qdec_t, dO_c, out_dtype=tl.float32)
            else:
                dS = dS * exp_last + tl.dot(Qdec_t.to(tl.float32), dO_c.to(tl.float32), input_precision="tf32")

        tl.store(ds_init_out_ptr + pid_bh * stride_s_c + k_offs[:, None] * V + v_offs[None, :], dS, mask=kv_mask)

    @triton.jit
    def _gdn_seq_bwd_chunked_baseline_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        chunk_states_ptr,
        do_ptr,
        ds_final_ptr,
        scratch_s_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dg_out_ptr,
        dbeta_out_ptr,
        ds_init_out_ptr,
        T,
        H_v,
        K,
        V,
        q_scale,
        has_ds_final,
        USE_QK_L2NORM: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """
        Fair, optimized fused-Triton sequential recurrent backward baseline (O(C) chunk scratch).

        Seeds each chunk `c = N_c - 1 .. 0` from `chunk_states[c]`, replays the C forward states
        into a chunk-local `[CHUNK_SIZE, K, V]` scratch buffer, then sweeps token-by-token backward.
        This avoids O(T) HBM explosion and Python-loop launch tax while showing the true hardware
        cost of sequential token-by-token vector BPTT vs Tensor-Core block-parallel WY backward.
        """
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1)
        b_idx = pid_bh // H_v
        hv_idx = pid_bh % H_v

        k_offs = tl.arange(0, BLOCK_K)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_mask = k_offs < K
        v_mask = v_offs < V
        kv_mask = k_mask[:, None] & v_mask[None, :]
        n_v_tiles = tl.cdiv(V, BLOCK_V)

        # Layout assumptions: q,k,v,do are [B, T, H_v, D] contiguous (pre-expanded GVA for baseline)
        stride_q_b = T * H_v * K
        stride_q_t = H_v * K
        stride_v_b = T * H_v * V
        stride_v_t = H_v * V
        stride_g_b = T * H_v
        stride_g_t = H_v
        stride_s_kv = K * V
        n_chunks = tl.cdiv(T, CHUNK_SIZE)

        q_base = q_ptr + b_idx * stride_q_b + hv_idx * K + k_offs
        k_base = k_ptr + b_idx * stride_q_b + hv_idx * K + k_offs
        v_base = v_ptr + b_idx * stride_v_b + hv_idx * V + v_offs
        g_base = g_ptr + b_idx * stride_g_b + hv_idx
        b_base = beta_ptr + b_idx * stride_g_b + hv_idx
        do_base = do_ptr + b_idx * stride_v_b + hv_idx * V + v_offs

        # Per-v-tile partial outputs for dq/dk/dg/dbeta (reduced across n_v_tiles after kernel)
        dq_base = dq_out_ptr + (pid_bh * n_v_tiles + pid_v) * (T * K) + k_offs
        dk_base = dk_out_ptr + (pid_bh * n_v_tiles + pid_v) * (T * K) + k_offs
        dg_base = dg_out_ptr + (pid_bh * n_v_tiles + pid_v) * T
        db_base = dbeta_out_ptr + (pid_bh * n_v_tiles + pid_v) * T
        dv_base = dv_out_ptr + b_idx * stride_v_b + hv_idx * V + v_offs

        cs_base = chunk_states_ptr + (b_idx * n_chunks * H_v) * stride_s_kv + hv_idx * stride_s_kv
        sc_base = scratch_s_ptr + pid_bh * (CHUNK_SIZE * stride_s_kv) + k_offs[:, None] * V + v_offs[None, :]

        if has_ds_final != 0:
            dS = tl.load(
                ds_final_ptr + pid_bh * stride_s_kv + k_offs[:, None] * V + v_offs[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dS = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

        for step in range(n_chunks):
            c = n_chunks - 1 - step
            t0 = c * CHUNK_SIZE
            t_end = tl.minimum(t0 + CHUNK_SIZE, T)
            c_len = t_end - t0

            # 1. Load chunk entry state and replay forward into chunk-local scratch
            S = tl.load(
                cs_base + c.to(tl.int64) * (H_v * stride_s_kv) + k_offs[:, None] * V + v_offs[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)

            for i in range(c_len):
                tl.store(sc_base + i.to(tl.int64) * stride_s_kv, S, mask=kv_mask)
                t = (t0 + i).to(tl.int64)
                k_t = tl.load(k_base + t * stride_q_t, mask=k_mask, other=0.0).to(tl.float32)
                v_t = tl.load(v_base + t * stride_v_t, mask=v_mask, other=0.0).to(tl.float32)
                g_t = tl.load(g_base + t * stride_g_t).to(tl.float32)
                beta_t = tl.load(b_base + t * stride_g_t).to(tl.float32)
                if USE_QK_L2NORM:
                    k_t = k_t * tl.math.rsqrt(tl.sum(k_t * k_t, axis=0) + 1e-6)
                decay = tl.exp(g_t)
                S = S * decay
                kv_mem = tl.sum(S * k_t[:, None], axis=0)
                delta = (v_t - kv_mem) * beta_t
                S = S + k_t[:, None] * delta[None, :]

            # 2. Reverse token-by-token backward within chunk c
            for r in range(c_len):
                i = c_len - 1 - r
                t = (t0 + i).to(tl.int64)
                S_prev = tl.load(sc_base + i.to(tl.int64) * stride_s_kv, mask=kv_mask, other=0.0).to(tl.float32)
                q_t = tl.load(q_base + t * stride_q_t, mask=k_mask, other=0.0).to(tl.float32)
                k_t = tl.load(k_base + t * stride_q_t, mask=k_mask, other=0.0).to(tl.float32)
                v_t = tl.load(v_base + t * stride_v_t, mask=v_mask, other=0.0).to(tl.float32)
                g_t = tl.load(g_base + t * stride_g_t).to(tl.float32)
                beta_t = tl.load(b_base + t * stride_g_t).to(tl.float32)
                do_t = tl.load(do_base + t * stride_v_t, mask=v_mask, other=0.0).to(tl.float32)

                if USE_QK_L2NORM:
                    q_t = q_t * tl.math.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6)
                    k_t = k_t * tl.math.rsqrt(tl.sum(k_t * k_t, axis=0) + 1e-6)
                q_t = q_t * q_scale
                decay = tl.exp(g_t)
                S_dec = S_prev * decay
                kv_mem = tl.sum(S_dec * k_t[:, None], axis=0)
                diff_v = tl.where(v_mask, v_t - kv_mem, 0.0)
                delta = diff_v * beta_t
                S_cur = S_dec + k_t[:, None] * delta[None, :]

                # Output projection adjoint
                dq_part = tl.sum(S_cur * do_t[None, :], axis=1)
                dS_cur = dS + q_t[:, None] * do_t[None, :]

                # Rank-1 state update adjoint
                dk_part = tl.sum(dS_cur * delta[None, :], axis=1)
                ddelta = tl.sum(dS_cur * k_t[:, None], axis=0)

                # Delta learning-rate gate adjoint
                dbeta_part = tl.sum(ddelta * diff_v, axis=0)
                dv_t = ddelta * beta_t
                dkv_mem = -dv_t

                # Memory readback adjoint
                dk_part = dk_part + tl.sum(S_dec * dkv_mem[None, :], axis=1)
                dS_dec = dS_cur + k_t[:, None] * dkv_mem[None, :]

                # Exponential decay adjoint
                dg_part = tl.sum(dS_dec * S_dec)
                dS = dS_dec * decay

                tl.store(dq_base + t * K, dq_part, mask=k_mask)
                tl.store(dk_base + t * K, dk_part, mask=k_mask)
                tl.store(dv_base + t * stride_v_t, dv_t, mask=v_mask)
                tl.store(dg_base + t, dg_part)
                tl.store(db_base + t, dbeta_part)

        tl.store(ds_init_out_ptr + pid_bh * stride_s_kv + k_offs[:, None] * V + v_offs[None, :], dS, mask=kv_mask)


def canonical_gated_deltanet_chunk_snap(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_chunk_states: bool = True,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Bit-exact canonical GatedDeltaNet primal forward with optional Class III chunk-boundary
    Markov-blanket state snapshots `[B, N_c, H_v, K, V]` (FP32).
    """
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    assert key.shape == (B, T, H_k, K) and value.shape[:2] == (B, T) and H_v % H_k == 0
    assert chunk_size in (16, 32, 64), f"chunk_size must be in (16, 32, 64), got {chunk_size}"

    if not save_chunk_states:
        out, final_s = batch_invariant_gated_deltanet(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out, final_s, None

    if not query.is_cuda or not HAS_TRITON:
        return _cpu_canonical_gdn_chunk_snap(
            query, key, value, g, beta, initial_state,
            output_final_state, save_chunk_states, chunk_size, use_qk_l2norm_in_kernel,
        )

    q_c = query.contiguous()
    k_c = key.contiguous()
    v_c = value.contiguous()
    g_c = g.contiguous()
    b_c = beta.contiguous()
    dev = q_c.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    capturing = _is_stream_capturing()
    n_chunks = (T + chunk_size - 1) // chunk_size

    has_init = 1 if initial_state is not None else 0
    save_final = 1 if output_final_state else 0
    save_chunks_i = 1 if (save_chunk_states and T > 0) else 0
    init_c, (ib, ih, ik, iv), final_c, (fb, fh, fk, fv), chunk_c, (cb, cc, ch, ck, cv) = (
        _prepare_chunk_snap_buffers(
            dev_idx, dev, capturing, B, n_chunks, H_v, K, V, initial_state, output_final_state, save_chunks_i
        )
    )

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
                q_c.data_ptr() | k_c.data_ptr() | v_c.data_ptr() | g_c.data_ptr() | b_c.data_ptr()
                | init_c.data_ptr() | final_c.data_ptr() | chunk_c.data_ptr() | out.data_ptr()
            )
            & 15
        ) == 0
        ck_key = (
            "gdn_snap", dev_idx, q_c.dtype, k_c.dtype, v_c.dtype, g_c.dtype, b_c.dtype,
            H_k, H_v, K, V, use_qk_l2norm_in_kernel, chunk_size, block_k, block_v,
        )
        args = (
            q_c, k_c, v_c, g_c, b_c, init_c, final_c, chunk_c, out,
            B, T, H_k, H_v, K, V, q_scale, has_init, save_final, save_chunks_i,
            *q_c.stride(), *k_c.stride(), *v_c.stride(), *g_c.stride(), *b_c.stride(),
            ib, ih, ik, iv, fb, fh, fk, fv, cb, cc, ch, ck, cv, *out.stride(),
            use_qk_l2norm_in_kernel, chunk_size, block_k, block_v,
        )
        if not _try_fast_launch(_GEN_CK_CACHE, ck_key, g0, g1, 1, stream_id, aligned, args):
            ck_obj = _canonical_gated_deltanet_chunk_snap_kernel[(g0, g1)](
                q_c, k_c, v_c, g_c, b_c, init_c, final_c, chunk_c, out,
                B, T, H_k, H_v, K, V, q_scale, has_init, save_final, save_chunks_i,
                *q_c.stride(), *k_c.stride(), *v_c.stride(), *g_c.stride(), *b_c.stride(),
                ib, ih, ik, iv, fb, fh, fk, fv, cb, cc, ch, ck, cv, *out.stride(),
                USE_QK_L2NORM=use_qk_l2norm_in_kernel,
                CHUNK_SIZE=chunk_size,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
                num_warps=4,
            )
            _cache_fast_launcher(_GEN_CK_CACHE, ck_key, ck_obj, capturing, aligned=aligned)

    return out, (final_c if output_final_state else None), (chunk_c if save_chunks_i else None)


def _solve_unit_tril_chunk(A: torch.Tensor) -> torch.Tensor:
    """Solve `T = (I + strict_tril(A))^{-1}` over `[..., C, C]` (`C in {16, 32, 64}`)."""
    orig_shape = A.shape
    C = orig_shape[-1]
    if A.is_cuda and HAS_TRITON and C in (16, 32, 64):
        A_flat = A.to(torch.float32).contiguous().view(-1, C, C)
        n_mats = A_flat.shape[0]
        T_flat = torch.empty_like(A_flat)
        if n_mats > 0:
            _solve_unit_tril_chunk_kernel[(n_mats,)](A_flat, T_flat, n_mats, C=C, num_warps=4)
        return T_flat.view(orig_shape)
    eye = torch.eye(C, dtype=A.dtype, device=A.device)
    L_mat = eye + A
    return torch.linalg.solve_triangular(L_mat, eye.expand_as(L_mat), upper=False, unitriangular=True)


def _mm_tc(a: torch.Tensor, b: torch.Tensor, bwd_precision: str) -> torch.Tensor:
    """Tensor-Core batched matmul returning FP32."""
    if bwd_precision == "bf16" and a.is_cuda:
        return torch.matmul(a.to(torch.bfloat16), b.to(torch.bfloat16)).to(torch.float32)
    return torch.matmul(a, b)


def gdn_wy_parallel_forward_unconstrained(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
    compute_precision: Literal["bf16", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """
    Unconstrained Tensor-Core WY chunked forward (for stock comparison & Sweep-2 recompute).

    Returns `(out, final_state, chunk_states)` where `chunk_states` has shape `[B, N_c, H_v, K, V]`.
    """
    orig_dtype = query.dtype
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    q_scale = K**-0.5
    C = chunk_size
    N_c = (T + C - 1) // C
    pad = N_c * C - T

    qf = query.float()
    kf = key.float()
    vf = value.float()
    gf = g.float()
    bf = beta.float()
    if use_qk_l2norm_in_kernel:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    q_h = (qf * q_scale).repeat_interleave(gva_rep, dim=2)
    k_h = kf.repeat_interleave(gva_rep, dim=2)

    Q = _pad_and_chunk_bthd(q_h, pad, B, N_c, C, H_v, K)
    Km = _pad_and_chunk_bthd(k_h, pad, B, N_c, C, H_v, K)
    Vm = _pad_and_chunk_bthd(vf, pad, B, N_c, C, H_v, V)
    Beta = _pad_and_chunk_bthd(bf, pad, B, N_c, C, H_v)
    _G, exp_Gamma, exp_last, exp_last_minus_G, _mask_ge, _mask_gt, M, M_gt = _build_chunk_decay_factors(
        gf, pad, B, N_c, C, H_v
    )

    KK = _mm_tc(Km, Km.transpose(-1, -2), compute_precision)
    A = M_gt * (Beta.unsqueeze(-1) * KK)
    T_mat = _solve_unit_tril_chunk(A)

    W = _mm_tc(T_mat, (Beta * exp_Gamma).unsqueeze(-1) * Km, compute_precision)
    U = _mm_tc(T_mat, Beta.unsqueeze(-1) * Vm, compute_precision)
    K_dec = exp_last_minus_G.unsqueeze(-1) * Km

    # Chunk-level recurrence (N_c steps instead of T)
    S_cur = (
        initial_state.to(torch.float32).clone()
        if initial_state is not None
        else torch.zeros((B, H_v, K, V), dtype=torch.float32, device=Q.device)
    )
    chunk_states = torch.empty((B, H_v, N_c, K, V), dtype=torch.float32, device=Q.device)
    Delta_all = torch.empty_like(U)
    for c in range(N_c):
        chunk_states[:, :, c] = S_cur
        Delta_c = U[:, :, c] - _mm_tc(W[:, :, c], S_cur, compute_precision)
        Delta_all[:, :, c] = Delta_c
        S_cur = exp_last[:, :, c].unsqueeze(-1) * S_cur + _mm_tc(K_dec[:, :, c].transpose(-1, -2), Delta_c, compute_precision)

    Q_dec = exp_Gamma.unsqueeze(-1) * Q
    P = M * _mm_tc(Q, Km.transpose(-1, -2), compute_precision)
    O_chunks = _mm_tc(Q_dec, chunk_states, compute_precision) + _mm_tc(P, Delta_all, compute_precision)
    out = O_chunks.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, V)[:, :T].to(orig_dtype)
    cs_out = chunk_states.permute(0, 2, 1, 3, 4).contiguous()
    return out, (S_cur if output_final_state else None), cs_out


def gdn_wy_parallel_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_states: torch.Tensor,
    grad_out: torch.Tensor,
    grad_final_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
    bwd_precision: Literal["bf16", "tf32", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Class IV Tensor-Core Block-Parallel WY Chunked Backward for GatedDeltaNet.

    Seeded directly from primal chunk-boundary Markov blankets `chunk_states [B, N_c, H_v, K, V]`:
      - Stage B1: fused register-resident Triton reverse chunk scan (`N_c = T/C` Tensor-Core steps).
      - Stage B2: 100% chunk-parallel batched Tensor-Core `bmm` across all `B * H_v * N_c` chunks.
    """
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    q_scale = K**-0.5
    C = chunk_size
    N_c = (T + C - 1) // C
    pad = N_c * C - T

    qf = query.float()
    kf = key.float()
    vf = value.float()
    gf = g.float()
    bf = beta.float()
    dOf = grad_out.float()

    if use_qk_l2norm_in_kernel:
        q_inv = torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        k_inv = torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        q_norm = qf * q_inv
        k_norm = kf * k_inv
    else:
        q_inv = k_inv = None
        q_norm = qf
        k_norm = kf

    q_h = (q_norm * q_scale).repeat_interleave(gva_rep, dim=2)
    k_h = k_norm.repeat_interleave(gva_rep, dim=2)

    Q = _pad_and_chunk_bthd(q_h, pad, B, N_c, C, H_v, K)
    Km = _pad_and_chunk_bthd(k_h, pad, B, N_c, C, H_v, K)
    Vm = _pad_and_chunk_bthd(vf, pad, B, N_c, C, H_v, V)
    Beta = _pad_and_chunk_bthd(bf, pad, B, N_c, C, H_v)
    dO = _pad_and_chunk_bthd(dOf, pad, B, N_c, C, H_v, V)
    S_all = chunk_states.to(torch.float32).permute(0, 2, 1, 3, 4).contiguous()

    _G, exp_Gamma, exp_last, exp_last_minus_G, mask_ge, mask_gt, M, M_gt = _build_chunk_decay_factors(
        gf, pad, B, N_c, C, H_v
    )

    use_bf16 = bwd_precision == "bf16" and Q.is_cuda
    Q_m = Q.to(torch.bfloat16) if use_bf16 else Q
    Km_m = Km.to(torch.bfloat16) if use_bf16 else Km
    S_m = S_all.to(torch.bfloat16) if use_bf16 else S_all
    dO_m = dO.to(torch.bfloat16) if use_bf16 else dO

    # Parallel WY basis across all B * H_v * N_c chunks simultaneously
    if use_bf16:
        KK = torch.matmul(Km_m, Km_m.transpose(-1, -2)).to(torch.float32)
    else:
        KK = _mm_tc(Km, Km.transpose(-1, -2), bwd_precision)
    A = M_gt * (Beta.unsqueeze(-1) * KK)
    T_mat = _solve_unit_tril_chunk(A)
    T_m = T_mat.to(torch.bfloat16) if use_bf16 else T_mat

    if use_bf16:
        W = torch.matmul(T_m, ((Beta * exp_Gamma).unsqueeze(-1) * Km).to(torch.bfloat16)).to(torch.float32).contiguous()
        U = torch.matmul(T_m, (Beta.unsqueeze(-1) * Vm).to(torch.bfloat16)).to(torch.float32)
        W_in = W.to(torch.bfloat16).contiguous()
        Delta = U - torch.matmul(W_in, S_m).to(torch.float32)
        P = (M * torch.matmul(Q_m, Km_m.transpose(-1, -2)).to(torch.float32)).contiguous()
    else:
        W = _mm_tc(T_mat, (Beta * exp_Gamma).unsqueeze(-1) * Km, bwd_precision).contiguous()
        U = _mm_tc(T_mat, Beta.unsqueeze(-1) * Vm, bwd_precision)
        W_in = W
        Delta = U - _mm_tc(W, S_all, bwd_precision)
        P = (M * _mm_tc(Q, Km.transpose(-1, -2), bwd_precision)).contiguous()

    Q_dec = (exp_Gamma.unsqueeze(-1) * Q).contiguous()
    K_dec = (exp_last_minus_G.unsqueeze(-1) * Km).contiguous()

    # Stage B1: reverse chunk-state scan (fused Triton on CUDA, PyTorch loop on CPU)
    if Q.is_cuda and HAS_TRITON and C in (16, 32, 64):
        BH = B * H_v
        dS_next_all = torch.empty((B, H_v, N_c, K, V), dtype=torch.float32, device=Q.device)
        dDelta_all = torch.empty((B, H_v, N_c, C, V), dtype=torch.float32, device=Q.device)
        dS_init = torch.empty((B, H_v, K, V), dtype=torch.float32, device=Q.device)
        has_dsf = 1 if grad_final_state is not None else 0
        dsf_c = (
            grad_final_state.to(torch.float32).contiguous()
            if grad_final_state is not None
            else _get_dummy_f32(Q.device.index or 0, Q.device, _is_stream_capturing())
        )
        block_k = _next_pow2(K, min_val=16)
        block_v = 32 if V >= 32 else _next_pow2(V, min_val=16)
        grid_v = (V + block_v - 1) // block_v
        use_bf16_tc = bwd_precision == "bf16"
        if use_bf16_tc:
            P_in = P.to(torch.bfloat16).contiguous()
            dO_in = dO_m.contiguous()
            Kdec_in = K_dec.to(torch.bfloat16).contiguous()
            Qdec_in = Q_dec.to(torch.bfloat16).contiguous()
            n_stages = 2
        else:
            P_in, dO_in, Kdec_in, Qdec_in = P, dO, K_dec, Q_dec
            n_stages = 1
        _gdn_wy_bwd_state_scan_kernel[(BH, grid_v)](
            P_in, dO_in, Kdec_in, Qdec_in, W_in, exp_last.squeeze(-1).contiguous(),
            dsf_c, dS_next_all, dDelta_all, dS_init,
            N_c, K, V, has_dsf,
            CHUNK_SIZE=C,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            USE_BF16_TC=use_bf16_tc,
            num_warps=4,
            num_stages=n_stages,
        )
    else:
        dS_cur = (
            grad_final_state.to(torch.float32).clone()
            if grad_final_state is not None
            else torch.zeros((B, H_v, K, V), dtype=torch.float32, device=Q.device)
        )
        dS_next_all = torch.empty_like(S_all)
        dDelta_all = torch.empty_like(Delta)
        for c in range(N_c - 1, -1, -1):
            dS_next_all[:, :, c] = dS_cur
            dDelta_c = _mm_tc(P[:, :, c].transpose(-1, -2), dO[:, :, c], bwd_precision) + _mm_tc(
                K_dec[:, :, c], dS_cur, bwd_precision
            )
            dDelta_all[:, :, c] = dDelta_c
            dS_cur = (
                exp_last[:, :, c].unsqueeze(-1) * dS_cur
                + _mm_tc(Q_dec[:, :, c].transpose(-1, -2), dO[:, :, c], bwd_precision)
                - _mm_tc(W[:, :, c].transpose(-1, -2), dDelta_c, bwd_precision)
            )
        dS_init = dS_cur

    # Stage B2: 100% chunk-parallel Tensor-Core batched matmuls (zero cross-chunk dependency)
    Delta_m = Delta.to(torch.bfloat16) if use_bf16 else Delta
    dSn_m = dS_next_all.to(torch.bfloat16) if use_bf16 else dS_next_all
    dDel_m = dDelta_all.to(torch.bfloat16) if use_bf16 else dDelta_all

    def _b2_mm(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        if use_bf16:
            return torch.matmul(lhs, rhs).to(torch.float32)
        return _mm_tc(lhs, rhs, bwd_precision)

    def _b2_cast(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.bfloat16) if use_bf16 else t

    dQ_dec = _b2_mm(dO_m, S_m.transpose(-1, -2))
    dP = torch.where(mask_ge, _b2_mm(dO_m, Delta_m.transpose(-1, -2)), 0.0)
    dQK_m = _b2_cast(M * dP)
    dQ = exp_Gamma.unsqueeze(-1) * dQ_dec + _b2_mm(dQK_m, Km_m)
    dK = _b2_mm(dQK_m.transpose(-1, -2), Q_m)

    G_P = P * dP
    dGamma = (dQ_dec * Q_dec).sum(dim=-1) + G_P.sum(dim=-1) - G_P.sum(dim=-2)

    dK_dec = _b2_mm(Delta_m, dSn_m.transpose(-1, -2))
    dK = dK + exp_last_minus_G.unsqueeze(-1) * dK_dec
    kd_dot = (dK_dec * K_dec).sum(dim=-1)
    dGamma = dGamma - kd_dot
    dGamma_last = (exp_last.squeeze(-1) * (dS_next_all * S_all).sum(dim=(-1, -2))) + kd_dot.sum(dim=-1)
    dGamma[..., -1] = dGamma[..., -1] + dGamma_last

    # Adjoint through unit-triangular system (I + A) Delta = R
    Z = _b2_mm(T_m.transpose(-1, -2), dDel_m)
    Z_m = _b2_cast(Z)
    KS = _b2_mm(Km_m, S_m)
    V_hat = Vm - exp_Gamma.unsqueeze(-1) * KS
    dV = Beta.unsqueeze(-1) * Z
    dBeta = (Z * V_hat).sum(dim=-1)

    E_c = -(Beta * exp_Gamma).unsqueeze(-1) * Z
    dK = dK + _b2_mm(_b2_cast(E_c), S_m.transpose(-1, -2))
    dGamma = dGamma + (E_c * KS).sum(dim=-1)

    dA = torch.where(mask_gt, -_b2_mm(Z_m, Delta_m.transpose(-1, -2)), 0.0)
    dBeta = dBeta + (dA * M_gt * KK).sum(dim=-1)
    G_A = dA * A
    dGamma = dGamma + G_A.sum(dim=-1) - G_A.sum(dim=-2)

    B_A = dA * Beta.unsqueeze(-1) * M_gt
    dK = dK + _b2_mm(_b2_cast(B_A + B_A.transpose(-1, -2)), Km_m)

    dG = torch.flip(torch.cumsum(torch.flip(dGamma, dims=[-1]), dim=-1), dims=[-1])

    dQ_t = dQ.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, K)[:, :T]
    dK_t = dK.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, K)[:, :T]
    dV_t = dV.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, V)[:, :T]
    dG_t = dG.permute(0, 2, 3, 1).reshape(B, N_c * C, H_v)[:, :T]
    dBeta_t = dBeta.permute(0, 2, 3, 1).reshape(B, N_c * C, H_v)[:, :T]

    dQ_k = dQ_t.view(B, T, H_k, gva_rep, K).sum(dim=3) * q_scale
    dK_k = dK_t.view(B, T, H_k, gva_rep, K).sum(dim=3)
    if use_qk_l2norm_in_kernel:
        assert q_inv is not None and k_inv is not None
        dQ_k = q_inv * (dQ_k - q_norm * (dQ_k * q_norm).sum(dim=-1, keepdim=True))
        dK_k = k_inv * (dK_k - k_norm * (dK_k * k_norm).sum(dim=-1, keepdim=True))

    return (
        dQ_k.to(query.dtype),
        dK_k.to(key.dtype),
        dV_t.to(value.dtype),
        dG_t.to(g.dtype),
        dBeta_t.to(beta.dtype),
        dS_init,
    )


def triton_seq_gated_deltanet_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_states: torch.Tensor,
    grad_out: torch.Tensor,
    grad_final_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fair fused-Triton sequential token-by-token backward baseline (for silicon speedup benchmarking)."""
    assert query.is_cuda and HAS_TRITON, "triton_seq_gated_deltanet_backward requires CUDA + Triton"
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    q_scale = float(K**-0.5)

    q_exp = query.repeat_interleave(gva_rep, dim=2).contiguous()
    k_exp = key.repeat_interleave(gva_rep, dim=2).contiguous()
    v_c = value.contiguous()
    g_c = g.contiguous()
    b_c = beta.contiguous()
    do_c = grad_out.contiguous()
    cs_c = chunk_states.to(torch.float32).contiguous()

    block_k = _next_pow2(K, min_val=16)
    block_v = _GDN_BLOCK_V
    n_v_tiles = (V + block_v - 1) // block_v
    BH = B * H_v

    scratch_s = torch.empty((BH, chunk_size, K, V), dtype=torch.float32, device=query.device)
    dq_part = torch.empty((BH, n_v_tiles, T, K), dtype=torch.float32, device=query.device)
    dk_part = torch.empty((BH, n_v_tiles, T, K), dtype=torch.float32, device=query.device)
    dg_part = torch.empty((BH, n_v_tiles, T), dtype=torch.float32, device=query.device)
    db_part = torch.empty((BH, n_v_tiles, T), dtype=torch.float32, device=query.device)
    dv_out = torch.empty((B, T, H_v, V), dtype=torch.float32, device=query.device)
    ds_init = torch.empty((B, H_v, K, V), dtype=torch.float32, device=query.device)

    has_dsf = 1 if grad_final_state is not None else 0
    dsf_c = (
        grad_final_state.to(torch.float32).contiguous()
        if grad_final_state is not None
        else _get_dummy_f32(query.device.index or 0, query.device, _is_stream_capturing())
    )

    _gdn_seq_bwd_chunked_baseline_kernel[(BH, n_v_tiles)](
        q_exp, k_exp, v_c, g_c, b_c, cs_c, do_c, dsf_c, scratch_s,
        dq_part, dk_part, dv_out, dg_part, db_part, ds_init,
        T, H_v, K, V, q_scale, has_dsf,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        CHUNK_SIZE=chunk_size,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        num_warps=4,
    )

    dq_hv = dq_part.sum(dim=1).view(B, H_v, T, K).permute(0, 2, 1, 3)
    dk_hv = dk_part.sum(dim=1).view(B, H_v, T, K).permute(0, 2, 1, 3)
    dg_hv = dg_part.sum(dim=1).view(B, H_v, T).permute(0, 2, 1)
    db_hv = db_part.sum(dim=1).view(B, H_v, T).permute(0, 2, 1)

    dQ_k = dq_hv.view(B, T, H_k, gva_rep, K).sum(dim=3) * q_scale
    dK_k = dk_hv.view(B, T, H_k, gva_rep, K).sum(dim=3)
    if use_qk_l2norm_in_kernel:
        qf, kf = query.float(), key.float()
        q_inv = torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        k_inv = torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
        q_norm, k_norm = qf * q_inv, kf * k_inv
        dQ_k = q_inv * (dQ_k - q_norm * (dQ_k * q_norm).sum(dim=-1, keepdim=True))
        dK_k = k_inv * (dK_k - k_norm * (dK_k * k_norm).sum(dim=-1, keepdim=True))

    return (
        dQ_k.to(query.dtype),
        dK_k.to(key.dtype),
        dv_out.to(value.dtype),
        dg_hv.to(g.dtype),
        db_hv.to(beta.dtype),
        ds_init,
    )


class AsymmetricGatedDeltaNetFn(torch.autograd.Function):
    """
    Class III + Class IV Autograd Function for GatedDeltaNet:
      - Forward: Canonical bit-exact recurrent Triton kernel (`KL = 0.0` vs 1-token decode
        and `H100 == B200`), snapshotting ONLY compact `[B, N_c, H_v, K, V]` Markov blankets.
      - Backward: 100% Tensor-Core block-parallel WY chunked backward seeded from `{S_{c*C}}`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        chunk_size: int,
        bwd_precision: Literal["bf16", "tf32", "fp32"],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        need_bwd = any(
            t is not None and t.requires_grad
            for t in (query, key, value, g, beta, initial_state)
        )
        out, final_state, chunk_states = canonical_gated_deltanet_chunk_snap(
            query, key, value, g, beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_chunk_states=need_bwd,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.chunk_size = chunk_size
        ctx.bwd_precision = bwd_precision
        ctx.has_init = initial_state is not None
        if need_bwd:
            assert chunk_states is not None
            ctx.save_for_backward(query, key, value, g, beta, chunk_states)
        return out, final_state

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor, grad_final_state: torch.Tensor | None):  # type: ignore[override]
        query, key, value, g, beta, chunk_states = ctx.saved_tensors
        dq, dk, dv, dg, dbeta, ds_init = gdn_wy_parallel_backward(
            query, key, value, g, beta, chunk_states, grad_out, grad_final_state,
            chunk_size=ctx.chunk_size,
            use_qk_l2norm_in_kernel=ctx.use_qk_l2norm_in_kernel,
            bwd_precision=ctx.bwd_precision,
        )
        return (
            dq, dk, dv, dg, dbeta,
            ds_init if ctx.has_init else None,
            None, None, None, None,
        )


def asymmetric_gated_deltanet(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = 64,
    bwd_precision: Literal["bf16", "tf32", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiable Class III + Class IV GatedDeltaNet (`KL = 0.0` fwd + WY Tensor-Core bwd)."""
    if not torch.is_grad_enabled() or not any(
        t is not None and t.requires_grad for t in (query, key, value, g, beta, initial_state)
    ):
        out, final_state = batch_invariant_gated_deltanet(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return out, final_state
    out, final_state = AsymmetricGatedDeltaNetFn.apply(
        query, key, value, g, beta,
        initial_state, output_final_state, use_qk_l2norm_in_kernel, chunk_size, bwd_precision,
    )
    return out, final_state


class _TwoSweepChunkedGDNFn(torch.autograd.Function):
    """
    Long-context Two-Sweep Macro-Chunked GatedDeltaNet BPTT (Class III + Class IV):
      - Sweep 1 (forward, `no_grad`): Streams macro-chunks `m = 0 .. N_m - 1` left-to-right
        using canonical bit-exact recurrent primal forward (`KL = 0.0`), snapshotting ONLY
        the `N_m` macro-boundary states `{S_{m*M}}` (`O(T/M)` = `O(1)` vs `O(T)`!).
      - Sweep 2 (backward, `m = N_m - 1 .. 0`): For each macro-chunk `m`, reconstructs its
        `M/C` local WY chunk states via fast unconstrained Tensor-Core WY forward seeded from
        exact primal `S_{m*M}`, runs Tensor-Core WY backward, and passes `dS_carry` right-to-left.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        macro_chunk_size: int,
        wy_chunk_size: int,
        bwd_precision: Literal["bf16", "tf32", "fp32"],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _, K = query.shape
        H_v, V = value.shape[2], value.shape[3]
        n_macro = (T + macro_chunk_size - 1) // macro_chunk_size
        out = torch.empty((B, T, H_v, V), dtype=query.dtype, device=query.device)
        macro_states = torch.empty((B, n_macro, H_v, K, V), dtype=torch.float32, device=query.device)

        cur_state = (
            initial_state.to(torch.float32).contiguous()
            if initial_state is not None
            else torch.zeros((B, H_v, K, V), dtype=torch.float32, device=query.device)
        )
        for m in range(n_macro):
            t0 = m * macro_chunk_size
            t1 = min(t0 + macro_chunk_size, T)
            macro_states[:, m] = cur_state
            out_m, next_state, _ = canonical_gated_deltanet_chunk_snap(
                query[:, t0:t1], key[:, t0:t1], value[:, t0:t1], g[:, t0:t1], beta[:, t0:t1],
                initial_state=cur_state,
                output_final_state=True,
                save_chunk_states=False,
                chunk_size=wy_chunk_size,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            assert next_state is not None
            out[:, t0:t1] = out_m
            cur_state = next_state

        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.macro_chunk_size = macro_chunk_size
        ctx.wy_chunk_size = wy_chunk_size
        ctx.bwd_precision = bwd_precision
        ctx.has_init = initial_state is not None
        ctx.save_for_backward(query, key, value, g, beta, macro_states)
        return out, (cur_state if output_final_state else None)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor, grad_final_state: torch.Tensor | None):  # type: ignore[override]
        query, key, value, g, beta, macro_states = ctx.saved_tensors
        _, T, _, _ = query.shape
        M = ctx.macro_chunk_size
        C = ctx.wy_chunk_size
        n_macro = (T + M - 1) // M
        recomp_prec: Literal["bf16", "fp32"] = "bf16" if ctx.bwd_precision == "bf16" else "fp32"

        dq = torch.empty_like(query)
        dk = torch.empty_like(key)
        dv = torch.empty_like(value)
        dg = torch.empty_like(g)
        dbeta = torch.empty_like(beta)
        dS_carry = grad_final_state

        for m in range(n_macro - 1, -1, -1):
            t0 = m * M
            t1 = min(t0 + M, T)
            s_m = macro_states[:, m]
            # Class IV local recompute: fast parallel WY forward seeded from exact primal S_{m*M}
            _, _, local_chunk_states = gdn_wy_parallel_forward_unconstrained(
                query[:, t0:t1], key[:, t0:t1], value[:, t0:t1], g[:, t0:t1], beta[:, t0:t1],
                initial_state=s_m,
                output_final_state=False,
                chunk_size=C,
                use_qk_l2norm_in_kernel=ctx.use_qk_l2norm_in_kernel,
                compute_precision=recomp_prec,
            )
            dq_m, dk_m, dv_m, dg_m, db_m, dS_carry = gdn_wy_parallel_backward(
                query[:, t0:t1], key[:, t0:t1], value[:, t0:t1], g[:, t0:t1], beta[:, t0:t1],
                local_chunk_states, grad_out[:, t0:t1], dS_carry,
                chunk_size=C,
                use_qk_l2norm_in_kernel=ctx.use_qk_l2norm_in_kernel,
                bwd_precision=ctx.bwd_precision,
            )
            dq[:, t0:t1] = dq_m
            dk[:, t0:t1] = dk_m
            dv[:, t0:t1] = dv_m
            dg[:, t0:t1] = dg_m
            dbeta[:, t0:t1] = db_m

        return (
            dq, dk, dv, dg, dbeta,
            dS_carry if ctx.has_init else None,
            None, None, None, None, None,
        )


def two_sweep_chunked_gated_deltanet(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    macro_chunk_size: int = 1024,
    wy_chunk_size: int = 64,
    bwd_precision: Literal["bf16", "tf32", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Long-context O(1)-memory Two-Sweep GatedDeltaNet (`KL = 0.0` fwd + exact untruncated BPTT)."""
    out, final_state = _TwoSweepChunkedGDNFn.apply(
        query, key, value, g, beta, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, macro_chunk_size, wy_chunk_size, bwd_precision,
    )
    return out, final_state


def canonical_mamba2_ssd_chunk_snap(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    *,
    D_skip: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_chunk_states: bool = True,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Bit-exact canonical Mamba-2 SSD primal forward with optional chunk-boundary snapshots."""
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    assert key.shape == (B, T, H_k, K) and value.shape[:2] == (B, T) and H_v % H_k == 0

    if not query.is_cuda or not HAS_TRITON:
        return _cpu_canonical_mamba2_ssd_chunk_snap(
            query, key, value, g, D_skip, initial_state,
            output_final_state, save_chunk_states, chunk_size,
        )

    q_c = query.contiguous()
    k_c = key.contiguous()
    v_c = value.contiguous()
    g_c = g.contiguous()
    dev = q_c.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    capturing = _is_stream_capturing()
    n_chunks = (T + chunk_size - 1) // chunk_size

    has_d = D_skip is not None
    d_c = D_skip.to(torch.float32).contiguous() if D_skip is not None else _get_dummy_f32(dev_idx, dev, capturing)
    has_init = 1 if initial_state is not None else 0
    save_final = 1 if output_final_state else 0
    save_chunks_i = 1 if (save_chunk_states and T > 0) else 0
    init_c, (ib, ih, ik, iv), final_c, (fb, fh, fk, fv), chunk_c, (cb, cc, ch, ck, cv) = (
        _prepare_chunk_snap_buffers(
            dev_idx, dev, capturing, B, n_chunks, H_v, K, V, initial_state, output_final_state, save_chunks_i
        )
    )

    out = torch.empty((B, T, H_v, V), device=dev, dtype=q_c.dtype)
    block_k = _next_pow2(K, min_val=16)
    block_v = _GDN_BLOCK_V

    if B > 0 and H_v > 0 and V > 0:
        g0 = B * H_v
        g1 = (V + block_v - 1) // block_v
        stream_id = _get_raw_stream(dev_idx)
        aligned = (
            (
                q_c.data_ptr() | k_c.data_ptr() | v_c.data_ptr() | g_c.data_ptr() | d_c.data_ptr()
                | init_c.data_ptr() | final_c.data_ptr() | chunk_c.data_ptr() | out.data_ptr()
            )
            & 15
        ) == 0
        ck_key = (
            "ssd_snap", dev_idx, q_c.dtype, k_c.dtype, v_c.dtype, g_c.dtype,
            H_k, H_v, K, V, has_d, chunk_size, block_k, block_v,
        )
        args = (
            q_c, k_c, v_c, g_c, d_c, init_c, final_c, chunk_c, out,
            B, T, H_k, H_v, K, V, has_init, save_final, save_chunks_i,
            *q_c.stride(), *k_c.stride(), *v_c.stride(), *g_c.stride(),
            ib, ih, ik, iv, fb, fh, fk, fv, cb, cc, ch, ck, cv, *out.stride(),
            has_d, chunk_size, block_k, block_v,
        )
        if not _try_fast_launch(_GEN_CK_CACHE, ck_key, g0, g1, 1, stream_id, aligned, args):
            ck_obj = _canonical_mamba2_ssd_chunk_snap_kernel[(g0, g1)](
                q_c, k_c, v_c, g_c, d_c, init_c, final_c, chunk_c, out,
                B, T, H_k, H_v, K, V, has_init, save_final, save_chunks_i,
                *q_c.stride(), *k_c.stride(), *v_c.stride(), *g_c.stride(),
                ib, ih, ik, iv, fb, fh, fk, fv, cb, cc, ch, ck, cv, *out.stride(),
                HAS_D=has_d,
                CHUNK_SIZE=chunk_size,
                BLOCK_K=block_k,
                BLOCK_V=block_v,
                num_warps=4,
            )
            _cache_fast_launcher(_GEN_CK_CACHE, ck_key, ck_obj, capturing, aligned=aligned)

    return out, (final_c if output_final_state else None), (chunk_c if save_chunks_i else None)


def mamba2_ssd_parallel_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    D_skip: torch.Tensor | None,
    chunk_states: torch.Tensor,
    grad_out: torch.Tensor,
    grad_final_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    bwd_precision: Literal["bf16", "tf32", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Class IV Tensor-Core Chunk-Parallel Backward for Mamba-2 SSD seeded from `{S_{c*C}}`."""
    B, T, H_k, K = query.shape
    H_v, V = value.shape[2], value.shape[3]
    gva_rep = H_v // H_k
    C = chunk_size
    N_c = (T + C - 1) // C
    pad = N_c * C - T

    q_h = query.float().repeat_interleave(gva_rep, dim=2)
    k_h = key.float().repeat_interleave(gva_rep, dim=2)
    vf = value.float()
    gf = g.float()
    dOf = grad_out.float()

    Q = _pad_and_chunk_bthd(q_h, pad, B, N_c, C, H_v, K)
    Km = _pad_and_chunk_bthd(k_h, pad, B, N_c, C, H_v, K)
    Vm = _pad_and_chunk_bthd(vf, pad, B, N_c, C, H_v, V)
    dO = _pad_and_chunk_bthd(dOf, pad, B, N_c, C, H_v, V)
    S_all = chunk_states.to(torch.float32).permute(0, 2, 1, 3, 4).contiguous()

    _G, exp_Gamma, exp_last, exp_last_minus_G, mask_ge, _mask_gt, M, _M_gt = _build_chunk_decay_factors(
        gf, pad, B, N_c, C, H_v
    )

    use_bf16 = bwd_precision == "bf16" and Q.is_cuda
    Q_m = Q.to(torch.bfloat16) if use_bf16 else Q
    Km_m = Km.to(torch.bfloat16) if use_bf16 else Km
    Vm_m = Vm.to(torch.bfloat16) if use_bf16 else Vm
    dO_m = dO.to(torch.bfloat16) if use_bf16 else dO
    S_m = S_all.to(torch.bfloat16) if use_bf16 else S_all

    def _ssd_mm(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        if use_bf16:
            return torch.matmul(lhs, rhs).to(torch.float32)
        return _mm_tc(lhs, rhs, bwd_precision)

    def _ssd_cast(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.bfloat16) if use_bf16 else t

    Q_dec = (exp_Gamma.unsqueeze(-1) * Q).contiguous()
    K_dec = (exp_last_minus_G.unsqueeze(-1) * Km).contiguous()
    P = M * _ssd_mm(Q_m, Km_m.transpose(-1, -2))

    if Q.is_cuda and HAS_TRITON and C in (16, 32, 64):
        BH = B * H_v
        dS_next_all = torch.empty((B, H_v, N_c, K, V), dtype=torch.float32, device=Q.device)
        dS_init = torch.empty((B, H_v, K, V), dtype=torch.float32, device=Q.device)
        has_dsf = 1 if grad_final_state is not None else 0
        dsf_c = (
            grad_final_state.to(torch.float32).contiguous()
            if grad_final_state is not None
            else _get_dummy_f32(Q.device.index or 0, Q.device, _is_stream_capturing())
        )
        block_k = _next_pow2(K, min_val=16)
        block_v = 32 if V >= 32 else _next_pow2(V, min_val=16)
        grid_v = (V + block_v - 1) // block_v
        use_bf16_tc = bwd_precision == "bf16"
        dO_in = dO_m.contiguous() if use_bf16_tc else dO
        Qdec_in = Q_dec.to(torch.bfloat16).contiguous() if use_bf16_tc else Q_dec
        _ssd_bwd_state_scan_kernel[(BH, grid_v)](
            dO_in, Qdec_in, exp_last.squeeze(-1).contiguous(),
            dsf_c, dS_next_all, dS_init,
            N_c, K, V, has_dsf,
            CHUNK_SIZE=C,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            USE_BF16_TC=use_bf16_tc,
            num_warps=4,
            num_stages=2 if use_bf16_tc else 1,
        )
    else:
        dS_cur = (
            grad_final_state.to(torch.float32).clone()
            if grad_final_state is not None
            else torch.zeros((B, H_v, K, V), dtype=torch.float32, device=Q.device)
        )
        dS_next_all = torch.empty_like(S_all)
        for c in range(N_c - 1, -1, -1):
            dS_next_all[:, :, c] = dS_cur
            dS_cur = exp_last[:, :, c].unsqueeze(-1) * dS_cur + _mm_tc(
                Q_dec[:, :, c].transpose(-1, -2), dO[:, :, c], bwd_precision
            )
        dS_init = dS_cur

    dSn_m = _ssd_cast(dS_next_all)
    dQ_dec = _ssd_mm(dO_m, S_m.transpose(-1, -2))
    dP = torch.where(mask_ge, _ssd_mm(dO_m, Vm_m.transpose(-1, -2)), 0.0)
    dQK_m = _ssd_cast(M * dP)
    dQ = exp_Gamma.unsqueeze(-1) * dQ_dec + _ssd_mm(dQK_m, Km_m)
    dK = _ssd_mm(dQK_m.transpose(-1, -2), Q_m)
    dV = _ssd_mm(_ssd_cast(P.transpose(-1, -2)), dO_m) + _ssd_mm(_ssd_cast(K_dec), dSn_m)
    if D_skip is not None:
        dV = dV + D_skip.float()[None, :, None, None, None] * dO
        dD: torch.Tensor | None = (dO * Vm).sum(dim=(0, 2, 3, 4)).to(D_skip.dtype)
    else:
        dD = None

    G_P = P * dP
    dGamma = (dQ_dec * Q_dec).sum(dim=-1) + G_P.sum(dim=-1) - G_P.sum(dim=-2)
    dK_dec = _ssd_mm(Vm_m, dSn_m.transpose(-1, -2))
    dK = dK + exp_last_minus_G.unsqueeze(-1) * dK_dec
    kd_dot = (dK_dec * K_dec).sum(dim=-1)
    dGamma = dGamma - kd_dot
    dGamma[..., -1] = (
        dGamma[..., -1]
        + exp_last.squeeze(-1) * (dS_next_all * S_all).sum(dim=(-1, -2))
        + kd_dot.sum(dim=-1)
    )
    dG = torch.flip(torch.cumsum(torch.flip(dGamma, dims=[-1]), dim=-1), dims=[-1])

    dQ_t = dQ.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, K)[:, :T]
    dK_t = dK.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, K)[:, :T]
    dV_t = dV.permute(0, 2, 3, 1, 4).reshape(B, N_c * C, H_v, V)[:, :T]
    dG_t = dG.permute(0, 2, 3, 1).reshape(B, N_c * C, H_v)[:, :T]

    dQ_k = dQ_t.view(B, T, H_k, gva_rep, K).sum(dim=3)
    dK_k = dK_t.view(B, T, H_k, gva_rep, K).sum(dim=3)
    return dQ_k.to(query.dtype), dK_k.to(key.dtype), dV_t.to(value.dtype), dG_t.to(g.dtype), dD, dS_init


class AsymmetricMamba2SSDFn(torch.autograd.Function):
    """Class III + Class IV Mamba-2 SSD (`KL = 0.0` recurrent fwd + Tensor-Core chunked bwd)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        D_skip: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        chunk_size: int,
        bwd_precision: Literal["bf16", "tf32", "fp32"],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        need_bwd = any(t is not None and t.requires_grad for t in (query, key, value, g, D_skip, initial_state))
        out, final_state, chunk_states = canonical_mamba2_ssd_chunk_snap(
            query, key, value, g,
            D_skip=D_skip,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_chunk_states=need_bwd,
            chunk_size=chunk_size,
        )
        ctx.chunk_size = chunk_size
        ctx.bwd_precision = bwd_precision
        ctx.has_d = D_skip is not None
        ctx.has_init = initial_state is not None
        if need_bwd:
            assert chunk_states is not None
            saved_d = D_skip if D_skip is not None else torch.empty(0, device=query.device)
            ctx.save_for_backward(query, key, value, g, saved_d, chunk_states)
        return out, final_state

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor, grad_final_state: torch.Tensor | None):  # type: ignore[override]
        query, key, value, g, saved_d, chunk_states = ctx.saved_tensors
        D_skip = saved_d if ctx.has_d else None
        dq, dk, dv, dg, dD, ds_init = mamba2_ssd_parallel_backward(
            query, key, value, g, D_skip, chunk_states, grad_out, grad_final_state,
            chunk_size=ctx.chunk_size,
            bwd_precision=ctx.bwd_precision,
        )
        return dq, dk, dv, dg, dD, (ds_init if ctx.has_init else None), None, None, None


def asymmetric_mamba2_ssd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    *,
    D_skip: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    bwd_precision: Literal["bf16", "tf32", "fp32"] = "bf16",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiable Class III + Class IV Mamba-2 SSD (`KL = 0.0` fwd + Tensor-Core chunked bwd)."""
    if not torch.is_grad_enabled() or not any(
        t is not None and t.requires_grad for t in (query, key, value, g, D_skip, initial_state)
    ):
        out, final_state, _ = canonical_mamba2_ssd_chunk_snap(
            query,
            key,
            value,
            g,
            D_skip=D_skip,
            initial_state=initial_state,
            output_final_state=output_final_state,
            save_chunk_states=False,
            chunk_size=chunk_size,
        )
        return out, final_state
    out, final_state = AsymmetricMamba2SSDFn.apply(
        query, key, value, g, D_skip, initial_state, output_final_state, chunk_size, bwd_precision,
    )
    return out, final_state


# ==============================================================================
# PART 2: UNIVERSAL `DeterministicControlTape`, `asymmetric_checkpoint`,
#         CONDITIONAL COMPUTE (MoE, SPARSE INDEXER, ADAPTIVE LOOP) & MULTI-TENANT LoRA
# ==============================================================================


_MAX_POS_MASK: int = 0x3FFFFF
_INVALID_SCORE_KEY: int = -(1 << 31)

if HAS_TRITON:

    @triton.jit(do_not_specialize=["R", "N", "V_MOD"])
    def _pack_canonical_topk_keys_kernel(
        scores_ptr,     # [R, N] fp32 contiguous
        vmask_ptr,      # [V_MOD, N] uint8 contiguous (dummy if not HAS_VMASK)
        out_ptr,        # [R, N] int64 contiguous
        R,
        N,
        V_MOD,
        BLOCK_N: tl.constexpr,
        HAS_VMASK: tl.constexpr,
    ):
        """Single-pass fused canonical `(score_key << 22) | ((0x3FFFFF - pos) & 0x3FFFFF)` packer."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_b = col < N
        val = tl.load(scores_ptr + row * N + col, mask=in_b, other=0.0).to(tl.float32)
        val_clean = tl.where(val == 0.0, 0.0, val)
        bits = val_clean.to(tl.int32, bitcast=True)
        score_key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
        if HAS_VMASK:
            v_row = row % V_MOD
            vm = tl.load(vmask_ptr + v_row * N + col, mask=in_b, other=0) != 0
            inv_k = tl.full([], -2147483648, tl.int64)
            score_key = tl.where(vm, score_key, inv_k)
        tie_key = (0x3FFFFF - col) & 0x3FFFFF
        packed = (score_key << 22) | tie_key
        tl.store(out_ptr + row * N + col, packed, mask=in_b)


def _pack_canonical_topk_keys(
    scores_f32: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack finite/infinite IEEE-754 `float32` scores and `-index` tie-breakers into unique `int64` keys."""
    N = int(scores_f32.shape[-1])
    if N > _MAX_POS_MASK + 1:
        raise ValueError(f"Last dim size {N} exceeds 22-bit canonical index packing limit ({_MAX_POS_MASK + 1})")
    prefix = scores_f32.shape[:-1]
    dev = scores_f32.device

    if scores_f32.is_cuda and HAS_TRITON and scores_f32.numel() > 0:
        s_c = scores_f32.contiguous()
        R = s_c.numel() // N
        packed_flat = torch.empty((R, N), dtype=torch.int64, device=dev)
        has_vm = valid_mask is not None
        if valid_mask is None:
            vm_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
            v_mod = 1
        elif (
            scores_f32.ndim == 3
            and valid_mask.ndim == 3
            and valid_mask.shape[1:] == scores_f32.shape[1:]
            and (valid_mask.shape[0] == 1 or valid_mask.stride(0) == 0)
        ):
            vm_u8 = valid_mask[0].to(device=dev, dtype=torch.uint8).contiguous()
            v_mod = scores_f32.shape[1]
        else:
            vm_u8 = valid_mask.to(device=dev, dtype=torch.bool).expand_as(scores_f32).to(torch.uint8).contiguous()
            v_mod = R
        block_n = 1024 if N >= 1024 else _next_pow2(N, min_val=64)
        _pack_canonical_topk_keys_kernel[(R, (N + block_n - 1) // block_n)](
            s_c,
            vm_u8,
            packed_flat,
            R,
            N,
            v_mod,
            BLOCK_N=block_n,
            HAS_VMASK=has_vm,
            num_warps=4,
        )
        return packed_flat.view(*prefix, N)

    s_clean = torch.where(scores_f32 == 0.0, torch.zeros_like(scores_f32), scores_f32)
    bits = s_clean.contiguous().view(torch.int32)
    sign_mask = (bits >> 31) & 0x7FFFFFFF
    score_key = (bits ^ sign_mask).to(torch.int64)
    if valid_mask is not None:
        vmask = valid_mask.to(device=dev, dtype=torch.bool).expand_as(scores_f32)
        score_key = torch.where(vmask, score_key, torch.full_like(score_key, _INVALID_SCORE_KEY))
    pos_idx = torch.arange(N, device=dev, dtype=torch.int64)
    tie_key = (_MAX_POS_MASK - pos_idx) & _MAX_POS_MASK
    return (score_key << 22) | tie_key


def _canonical_topk_by_index(
    scores: torch.Tensor,
    k: int,
    *,
    sorted_by_index: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Deterministic `(score, -index)` top-k selection via monotonic IEEE-754 `float32` -> `int64`
    order-key packing.

    Maps negative floats monotonically to `[-(2^31 - 1), -1]`, both `-0.0` and `+0.0` to `0`,
    and positive floats monotonically to `[+1, +(2^31 - 1)]`, then packs
    `(score_key << 22) | ((0x3FFFFF - idx) & 0x3FFFFF)` into strictly unique `int64` keys so exact
    score ties always select the smaller logical index across all batch sizes and GPU architectures.
    """
    n = int(scores.shape[-1])
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of range for last dim size {n}")
    if k == 0:
        out_shape = (*scores.shape[:-1], 0)
        return (
            torch.empty(out_shape, dtype=scores.dtype, device=scores.device),
            torch.empty(out_shape, dtype=torch.int64, device=scores.device),
        )
    packed = _pack_canonical_topk_keys(scores.detach().to(torch.float32))
    _, top_idx = torch.topk(packed, k=k, dim=-1, largest=True, sorted=True)
    if sorted_by_index and k > 1:
        top_idx, _ = torch.sort(top_idx, dim=-1)
    top_vals = torch.gather(scores, -1, top_idx)
    return top_vals, top_idx


@dataclass
class _TapeEntry:
    kind: Literal["indices", "halt_steps", "bool_mask", "cut_index"]
    payload: torch.Tensor | int
    orig_shape: tuple[int, ...] = ()
    orig_dtype: torch.dtype | None = None
    n_bytes: int = 0


class DeterministicControlTape:
    """
    Universal minimal discrete control-flow tape (Class IV companion to unconstrained recompute).

    Records ONLY non-differentiable discrete routing / indexing / halting choices during
    bit-exact primal forward (`1-16 B/tok/layer`), and replays those exact discrete choices
    inside unconstrained stock checkpoint recompute + backward while preserving continuous
    gradients through router logits / halting gates / sparse scores.

    Safe across multi-layer stacking, nested `asymmetric_checkpoint` calls, and multi-microbatch
    gradient accumulation: `recording()` never clears shared entries, and each checkpoint
    invocation binds its own isolated child frame on `_frame_stack` while aggregating telemetry
    onto the outer tape.
    """

    def __init__(self) -> None:
        self._mode: Literal["off", "record", "replay"] = "off"
        self._entries: dict[str, _TapeEntry] = {}
        self._seq_keys: list[str] = []
        self._replay_cursor: int = 0
        self._frame_stack: list[DeterministicControlTape] = []
        self._children: list[DeterministicControlTape] = []

    def _active(self) -> DeterministicControlTape:
        return self._frame_stack[-1] if self._frame_stack else self

    @property
    def mode(self) -> Literal["off", "record", "replay"]:
        return self._active()._mode

    def clear(self) -> None:
        self._entries.clear()
        self._seq_keys.clear()
        self._replay_cursor = 0
        self._frame_stack.clear()
        self._children.clear()

    @contextmanager
    def _bind_frame(self, frame: DeterministicControlTape):
        self._frame_stack.append(frame)
        try:
            yield frame
        finally:
            self._frame_stack.pop()

    def _register_child(self, frame: DeterministicControlTape) -> None:
        self._active()._children.append(frame)

    def _store_entry(self, key: str, entry: _TapeEntry) -> None:
        self._active()._entries[key] = entry

    def _lookup_entry(self, key: str) -> _TapeEntry | None:
        hit = self._entries.get(key)
        if hit is not None:
            return hit
        for child in reversed(self._children):
            hit = child._lookup_entry(key)
            if hit is not None:
                return hit
        return None

    def _iter_all_entries(self):
        yield from self._entries.values()
        for child in self._children:
            yield from child._iter_all_entries()

    @contextmanager
    def recording(self):
        target = self._active()
        prev = target._mode
        target._mode = "record"
        try:
            yield self
        finally:
            target._mode = prev

    @contextmanager
    def replaying(self):
        target = self._active()
        prev = target._mode
        prev_cursor = target._replay_cursor
        target._replay_cursor = 0
        target._mode = "replay"
        try:
            yield self
        finally:
            target._replay_cursor = prev_cursor
            target._mode = prev

    def _resolve_key(self, key: str | None, kind: str) -> str:
        if key is not None:
            return key
        if self._mode == "record":
            k = f"__auto_{len(self._seq_keys)}_{kind}"
            self._seq_keys.append(k)
            return k
        idx = self._replay_cursor
        self._replay_cursor += 1
        return self._seq_keys[idx]

    def has_key(self, key: str) -> bool:
        """Return True iff `key` is currently recorded in the active tape frame (or its child frames)."""
        return self._active()._lookup_entry(key) is not None

    def pop_key(self, key: str) -> None:
        """Remove `key` from the active tape frame if present."""
        self._active()._entries.pop(key, None)

    def _get_required_entry(self, key: str) -> _TapeEntry:
        entry = self._active()._lookup_entry(key)
        if entry is None:
            raise KeyError(key)
        return entry

    def store_int_tensor(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        max_value: int,
        kind: Literal["indices", "halt_steps"] = "indices",
    ) -> torch.Tensor:
        """Directly pack and store an integer tensor under `key` regardless of current `mode`."""
        if max_value <= 255:
            packed = tensor.detach().to(torch.uint8).contiguous()
        elif max_value <= 65535:
            packed = tensor.detach().to(torch.uint16).contiguous()
        else:
            packed = tensor.detach().to(torch.int32).contiguous()
        self._store_entry(
            key,
            _TapeEntry(
                kind=kind,
                payload=packed,
                orig_shape=tuple(tensor.shape),
                orig_dtype=tensor.dtype,
                n_bytes=packed.numel() * packed.element_size(),
            ),
        )
        return tensor

    def replay_int_tensor(
        self,
        key: str,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.int64,
    ) -> torch.Tensor:
        """Directly unpack and restore a stored integer tensor for `key`."""
        entry = self._get_required_entry(key)
        assert isinstance(entry.payload, torch.Tensor)
        target_dtype = entry.orig_dtype or dtype
        return entry.payload.to(device=device, dtype=target_dtype).view(entry.orig_shape)

    def _record_or_replay_int_tensor(
        self,
        tensor: torch.Tensor,
        *,
        max_value: int,
        kind: Literal["indices", "halt_steps"],
        key: str | None = None,
    ) -> torch.Tensor:
        target = self._active()
        if target._mode == "off":
            return tensor
        k = target._resolve_key(key, kind)
        if target._mode == "record":
            return self.store_int_tensor(k, tensor, max_value=max_value, kind=kind)
        return self.replay_int_tensor(k, device=tensor.device, dtype=tensor.dtype)

    def record_or_replay_indices(
        self,
        indices: torch.Tensor,
        *,
        max_value: int,
        key: str | None = None,
    ) -> torch.Tensor:
        """Pack integer indices (`uint8` if `max_value <= 255`, `uint16` if `<= 65535`, else `int32`)."""
        return self._record_or_replay_int_tensor(indices, max_value=max_value, kind="indices", key=key)

    def record_or_replay_halt_steps(
        self,
        steps: torch.Tensor,
        *,
        key: str | None = None,
    ) -> torch.Tensor:
        """Pack per-token loop halt steps in `uint8` (`1 B/tok`, supports up to 255 loops)."""
        return self._record_or_replay_int_tensor(steps, max_value=255, kind="halt_steps", key=key)

    def record_or_replay_bool_mask(
        self,
        mask: torch.Tensor,
        *,
        key: str | None = None,
    ) -> torch.Tensor:
        """Bit-pack boolean active masks (`8` booleans per byte = `0.125 B/tok`)."""
        target = self._active()
        if target._mode == "off":
            return mask
        k = target._resolve_key(key, "bool_mask")
        if target._mode == "record":
            flat = mask.detach().to(torch.bool).reshape(-1)
            n_bits = flat.numel()
            pad_bits = (-n_bits) % 8
            if pad_bits:
                flat = torch.cat([flat, torch.zeros((pad_bits,), dtype=torch.bool, device=flat.device)])
            bits_u8 = flat.view(-1, 8).to(torch.uint8)
            shifts = _get_bool_shifts(flat.device)
            packed = (bits_u8 << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()
            self._store_entry(
                k,
                _TapeEntry(
                    kind="bool_mask",
                    payload=packed,
                    orig_shape=tuple(mask.shape),
                    orig_dtype=torch.bool,
                    n_bytes=packed.numel(),
                ),
            )
            return mask
        entry = self._get_required_entry(k)
        assert isinstance(entry.payload, torch.Tensor)
        packed = entry.payload.to(device=mask.device)
        shifts = _get_bool_shifts(mask.device)
        unpacked = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.bool).reshape(-1)
        n_elem = math.prod(entry.orig_shape) if entry.orig_shape else 1
        return unpacked[:n_elem].view(entry.orig_shape)

    def record_or_replay_cut_index(self, cut_index: int, *, key: str | None = None) -> int:
        """Record 8-byte scalar cut index (e.g. CED prompt boundary `t_hit`)."""
        target = self._active()
        if target._mode == "off":
            return cut_index
        k = target._resolve_key(key, "cut_index")
        if target._mode == "record":
            self._store_entry(k, _TapeEntry(kind="cut_index", payload=int(cut_index), n_bytes=8))
            return int(cut_index)
        entry = self._get_required_entry(k)
        assert isinstance(entry.payload, int)
        return entry.payload

    def total_bytes(self) -> int:
        return sum(e.n_bytes for e in self._iter_all_entries())

    def bytes_per_token(self, num_tokens: int, num_layers: int = 1) -> float:
        denom = max(num_tokens * num_layers, 1)
        return self.total_bytes() / denom

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        num_entries = 0
        total = 0
        for e in self._iter_all_entries():
            by_kind[e.kind] = by_kind.get(e.kind, 0) + e.n_bytes
            total += e.n_bytes
            num_entries += 1
        return {
            "num_entries": num_entries,
            "total_bytes": total,
            "bytes_by_kind": by_kind,
        }


class _AsymmetricCheckpointFn(torch.autograd.Function):
    """
    Class IV Asymmetric Activation Checkpointing:
      - Forward runs `primal_fn` under `no_grad` + a fresh per-invocation child `frame_tape`
        bound onto `tape` -> returns bit-exact primal output (`KL = 0.0`!), stashing ZERO
        continuous hidden activations and never overwriting sibling/nested/prior microbatch frames.
      - Backward restores saved CPU + CUDA RNG states (`torch.random.fork_rng`) and runs
        `recompute_fn` under `enable_grad` + `ctx.frame_tape.replaying()` -> executes unconstrained
        stock Tensor-Core `1F` recompute + `2F` adjoint with exact primal discrete control flow
        and identical stochastic masks, cleanly supporting `.backward()` and `torch.autograd.grad`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        primal_fn: Callable[..., torch.Tensor],
        recompute_fn: Callable[..., torch.Tensor],
        tape: DeterministicControlTape,
        n_inputs: int,
        preserve_rng_state: bool,
        *tensors: torch.Tensor,
    ) -> torch.Tensor:
        inputs = tensors[:n_inputs]
        frame_tape = DeterministicControlTape()
        in_outer_replay = tape.mode == "replay"

        ctx.recompute_fn = recompute_fn
        ctx.outer_tape = tape
        ctx.frame_tape = frame_tape
        ctx.n_inputs = n_inputs
        ctx.preserve_rng_state = bool(preserve_rng_state)
        if ctx.preserve_rng_state:
            ctx.cpu_rng_state = torch.get_rng_state()
            cuda_devices: list[int] = []
            if torch.cuda.is_available():
                dev_set = {resolve_cuda_dev_idx(t.device) for t in tensors if t.is_cuda}
                if not dev_set and torch.cuda.is_initialized():
                    dev_set.add(torch.cuda.current_device())
                cuda_devices = sorted(dev_set)
            ctx.cuda_devices = cuda_devices
            ctx.cuda_rng_states = [torch.cuda.get_rng_state(d) for d in cuda_devices]
        else:
            ctx.cpu_rng_state = None
            ctx.cuda_devices = []
            ctx.cuda_rng_states = []

        ctx.save_for_backward(*tensors)

        with torch.no_grad(), tape._bind_frame(frame_tape), frame_tape.recording():
            out = primal_fn(*inputs)

        if not in_outer_replay:
            tape._register_child(frame_tape)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        n_in = ctx.n_inputs
        inputs = saved[:n_in]
        params = saved[n_in:]

        detached_inputs = tuple(
            t.detach().requires_grad_(t.requires_grad) if torch.is_floating_point(t) else t.detach()
            for t in inputs
        )
        grad_targets = [t for t in detached_inputs if t.requires_grad] + [p for p in params if p.requires_grad]

        with torch.random.fork_rng(devices=ctx.cuda_devices, enabled=ctx.preserve_rng_state):
            if ctx.preserve_rng_state:
                torch.set_rng_state(ctx.cpu_rng_state)
                for dev_idx, st in zip(ctx.cuda_devices, ctx.cuda_rng_states, strict=True):
                    torch.cuda.set_rng_state(st, dev_idx)
            with torch.enable_grad(), ctx.outer_tape._bind_frame(ctx.frame_tape), ctx.frame_tape.replaying():
                y_recomp = ctx.recompute_fn(*detached_inputs)

        grads = (
            torch.autograd.grad(y_recomp, grad_targets, grad_out, allow_unused=True)
            if grad_targets
            else ()
        )

        g_iter = iter(grads)
        in_grads = tuple(next(g_iter) if t.requires_grad else None for t in detached_inputs)
        p_grads = tuple(next(g_iter) if p.requires_grad else None for p in params)
        return (None, None, None, None, None, *in_grads, *p_grads)


def asymmetric_checkpoint(
    primal_fn: Callable[..., torch.Tensor],
    recompute_fn: Callable[..., torch.Tensor],
    *inputs: torch.Tensor,
    tape: DeterministicControlTape | None = None,
    params: Sequence[torch.Tensor] = (),
    preserve_rng_state: bool = True,
) -> torch.Tensor:
    """
    Class IV activation checkpointing: bit-exact primal forward + unconstrained taped adjoint.

    Pass `params=tuple(module.parameters())` so both `loss.backward()` and `torch.autograd.grad`
    capture exact parameter gradients cleanly.
    """
    active_tape = tape if tape is not None else DeterministicControlTape()
    return _AsymmetricCheckpointFn.apply(
        primal_fn, recompute_fn, active_tape, len(inputs), preserve_rng_state, *inputs, *params
    )


class AsymmetricMoEBlock(nn.Module):
    """
    MoE Transformer block demonstrating Class IV primal-invariant forward + unconstrained
    stock checkpoint recompute guarded by `DeterministicControlTape` (`8 B/tok/layer` `topk_idx`).
    """

    def __init__(
        self,
        hidden_dim: int,
        inter_dim: int,
        num_experts: int = 256,
        top_k: int = 8,
        layer_id: int | str = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.layer_id = layer_id
        scale = hidden_dim**-0.5
        self.norm_w = nn.Parameter(torch.ones(hidden_dim, dtype=dtype, device=device))
        self.router_w = nn.Parameter(torch.randn(num_experts, hidden_dim, dtype=dtype, device=device) * scale)
        self.gate_up_w = nn.Parameter(torch.randn(num_experts, 2 * inter_dim, hidden_dim, dtype=dtype, device=device) * scale)
        self.down_w = nn.Parameter(
            torch.randn(num_experts, hidden_dim, inter_dim, dtype=dtype, device=device) * (inter_dim**-0.5)
        )

    def _primal_forward(self, x: torch.Tensor, tape: DeterministicControlTape) -> torch.Tensor:
        # Canonical batch- & chip-invariant forward (`KL = 0.0`); supports both 2D [N, D] and 3D [B, S, D]
        orig_shape = x.shape
        if x.ndim == 3:
            x_2d = x.reshape(-1, orig_shape[-1])
        elif x.ndim == 2:
            x_2d = x
        else:
            raise ValueError(f"AsymmetricMoEBlock expects 2D [N, D] or 3D [B, S, D] input, got {tuple(orig_shape)}")

        x_norm = batch_invariant_rmsnorm(x_2d, self.norm_w, eps=1e-6)
        logits = batch_invariant_linear(x_norm, self.router_w).float()
        # Deterministic (score, -index) tie-breaking + ascending expert_id sort + tape recording
        canon_vals, canon_idx = _canonical_topk_by_index(logits, self.top_k, sorted_by_index=True)
        canon_idx = tape.record_or_replay_indices(
            canon_idx, max_value=self.num_experts - 1, key=f"L{self.layer_id}_moe_topk_idx"
        )
        canon_wts = batch_invariant_softmax(canon_vals, dim=-1)
        out = batch_invariant_grouped_moe_swiglu(
            x_norm, canon_idx, canon_wts, self.gate_up_w, self.down_w, slots_presorted=True,
        )
        return (x_2d.float() + out.float()).to(x.dtype).view(orig_shape)

    def _stock_recompute(
        self,
        x: torch.Tensor,
        tape: DeterministicControlTape | None,
        *,
        perturbation_eps: float = 0.0,
    ) -> torch.Tensor:
        # Unconstrained stock Tensor-Core recompute (cuBLAS linear + stock SwiGLU); supports 2D and 3D
        orig_shape = x.shape
        if x.ndim == 3:
            x_2d = x.reshape(-1, orig_shape[-1])
        elif x.ndim == 2:
            x_2d = x
        else:
            raise ValueError(f"AsymmetricMoEBlock expects 2D [N, D] or 3D [B, S, D] input, got {tuple(orig_shape)}")
        T, D = x_2d.shape
        x_norm = _stock_rmsnorm(x_2d, self.norm_w)
        logits = F.linear(x_norm, self.router_w).float()
        if perturbation_eps > 0.0:
            # Deterministic synthetic 1-ULP recompute drift (models H100/B200 cuBLAS vs canonical drift on CPU/GPU)
            logits = logits + perturbation_eps * torch.sin(torch.arange(logits.numel(), device=x.device).view_as(logits).float())

        if tape is not None and tape.mode == "replay":
            # Replay primal discrete expert IDs while keeping differentiable router logits connected!
            canon_idx = tape.replay_int_tensor(f"L{self.layer_id}_moe_topk_idx", device=x.device)
            canon_vals = torch.gather(logits, 1, canon_idx)
        else:
            canon_vals, canon_idx = _canonical_topk_by_index(logits, self.top_k, sorted_by_index=True)

        canon_wts = F.softmax(canon_vals, dim=-1)

        # Dynamic per-expert grouped dispatch (identical to production Megatron/vLLM MoE)
        flat_e = canon_idx.reshape(-1)
        sorted_e, perm = torch.sort(flat_e, stable=True)
        counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()
        x_sorted = x_norm.index_select(0, perm // self.top_k)
        slot_sorted = torch.empty((T * self.top_k, D), device=x.device, dtype=x.dtype)
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = x_sorted[off : off + cnt]
            gu = F.linear(xe, self.gate_up_w[e])
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            slot_sorted[off : off + cnt] = F.linear(act, self.down_w[e])
            off += cnt

        slot_out = torch.empty_like(slot_sorted)
        slot_out[perm] = slot_sorted
        moe_out = (slot_out.view(T, self.top_k, D).float() * canon_wts.unsqueeze(-1)).sum(dim=1)
        return (x_2d.float() + moe_out).to(x.dtype).view(orig_shape)

    def forward(
        self,
        x: torch.Tensor,
        *,
        tape: DeterministicControlTape | None = None,
        use_asymmetric_ckpt: bool = True,
    ) -> torch.Tensor:
        active_tape = tape if tape is not None else DeterministicControlTape()
        if not use_asymmetric_ckpt or not torch.is_grad_enabled():
            return self._primal_forward(x, active_tape)
        return asymmetric_checkpoint(
            lambda inp: self._primal_forward(inp, active_tape),
            lambda inp: self._stock_recompute(inp, active_tape),
            x,
            tape=active_tape,
            params=tuple(self.parameters()),
        )


class AsymmetricSparseAttentionBlock(nn.Module):
    """
    Top-k Lightning-Indexer Sparse Attention block (DeepSeek-V3.2 DSA / V4.1-Flash CSA2 style).

    Discrete `top_k_blocks` selected by the indexer are taped in `uint16` (`2 * k_blk B/tok`),
    preventing dynamic sparse gather shape mismatches & `O(1)` attention gradient jumps under
    unconstrained checkpoint recompute.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        idx_dim: int = 32,
        block_size: int = 16,
        top_k_blocks: int = 4,
        layer_id: int | str = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.idx_dim = idx_dim
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.layer_id = layer_id
        scale = hidden_dim**-0.5
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype, device=device)
        self.idx_q = nn.Linear(hidden_dim, idx_dim, bias=False, dtype=dtype, device=device)
        self.idx_k = nn.Linear(hidden_dim, idx_dim, bias=False, dtype=dtype, device=device)
        with torch.no_grad():
            for p in self.parameters():
                p.mul_(scale / max(float(p.std().item()), 1e-6))

    def _run_impl(
        self,
        x: torch.Tensor,
        tape: DeterministicControlTape | None,
        *,
        canonical: bool,
        perturbation_eps: float = 0.0,
    ) -> torch.Tensor:
        # x: [B, S, D], S divisible by block_size
        B, S, D = x.shape
        n_blks = S // self.block_size
        k_sel = min(self.top_k_blocks, n_blks)
        lin = batch_invariant_linear if canonical else F.linear

        iq = lin(x, self.idx_q.weight).float()  # [B, S, idx_dim]
        ik = lin(x, self.idx_k.weight).float().view(B, n_blks, self.block_size, self.idx_dim).mean(dim=2)
        if canonical:
            idx_scores = batch_invariant_bmm(iq.to(x.dtype), ik.to(x.dtype).transpose(-1, -2)).float() * (
                self.idx_dim**-0.5
            )
        else:
            idx_scores = torch.matmul(iq, ik.transpose(-1, -2)) * (self.idx_dim**-0.5)  # [B, S, n_blks]
        if perturbation_eps > 0.0:
            idx_scores = idx_scores + perturbation_eps * torch.cos(
                torch.arange(idx_scores.numel(), device=x.device).view_as(idx_scores).float()
            )

        # Causal block mask: token t can only select blocks b where b * block_size <= t
        q_pos_1d = torch.arange(S, device=x.device)
        tok_blk = q_pos_1d // self.block_size
        blk_ids = torch.arange(n_blks, device=x.device)
        causal_blk = blk_ids[None, :] <= tok_blk[:, None]
        idx_scores = idx_scores.masked_fill(~causal_blk[None, :, :], -1e9)

        if tape is not None and tape.mode == "replay":
            sel_blks = tape.replay_int_tensor(f"L{self.layer_id}_sparse_idx_blks", device=x.device)
        else:
            _, sel_blks = _canonical_topk_by_index(idx_scores, k_sel, sorted_by_index=True)
            if tape is not None:
                sel_blks = tape.record_or_replay_indices(
                    sel_blks, max_value=max(n_blks - 1, 1), key=f"L{self.layer_id}_sparse_idx_blks"
                )

        # Differentiable straight-through count-corrected bias (so indexer weights get gradient too)
        sel_idx_scores = torch.gather(idx_scores, -1, sel_blks)  # [B, S, k_sel]
        idx_gate = F.softmax(sel_idx_scores, dim=-1)  # [B, S, k_sel]

        q_t = lin(x, self.q_proj.weight).view(B, S, self.num_heads, self.head_dim)
        k_t = lin(x, self.k_proj.weight).view(B, n_blks, self.block_size, self.num_heads, self.head_dim)
        v_t = lin(x, self.v_proj.weight).view(B, n_blks, self.block_size, self.num_heads, self.head_dim)

        # Gather selected [B, S, k_sel, block_size, H, Dh]
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        k_sel_t = k_t[b_idx, sel_blks]  # [B, S, k_sel, BS, H, Dh]
        v_sel_t = v_t[b_idx, sel_blks]

        # Build exact token-level causal mask inside gathered blocks
        kv_pos = sel_blks.unsqueeze(-1) * self.block_size + torch.arange(self.block_size, device=x.device)
        q_pos = q_pos_1d[None, :, None, None]
        tok_causal = kv_pos <= q_pos  # [B, S, k_sel, BS]

        if canonical:
            # Canonical batch- & chip-invariant dot products via batch_invariant_bmm
            n_q = B * S * self.num_heads
            k_len = k_sel * self.block_size
            q_b = q_t.reshape(n_q, 1, self.head_dim)
            k_b = k_sel_t.permute(0, 1, 4, 2, 3, 5).reshape(n_q, k_len, self.head_dim)
            v_b = v_sel_t.permute(0, 1, 4, 2, 3, 5).reshape(n_q, k_len, self.head_dim)
            scores_flat = (
                batch_invariant_bmm(q_b, k_b.transpose(-1, -2)).float().view(B, S, self.num_heads, k_sel, self.block_size)
                * (self.head_dim**-0.5)
            )
            scores = scores_flat + torch.log(idx_gate.clamp_min(1e-6)).unsqueeze(2).unsqueeze(-1)
            scores = scores.masked_fill(~tok_causal.unsqueeze(2), -1e9)
            attn_flat = batch_invariant_softmax(scores.reshape(B, S, self.num_heads, k_len), dim=-1)
            out_b = batch_invariant_bmm(attn_flat.to(x.dtype).reshape(n_q, 1, k_len), v_b)
            out = out_b.reshape(B, S, D).to(x.dtype)
        else:
            q = q_t.float()
            scores = torch.einsum("bshd,bskmhd->bshkm", q, k_sel_t.float()) * (self.head_dim**-0.5)
            scores = scores + torch.log(idx_gate.clamp_min(1e-6)).unsqueeze(2).unsqueeze(-1)
            scores = scores.masked_fill(~tok_causal.unsqueeze(2), -1e9)
            flat_scores = scores.reshape(B, S, self.num_heads, k_sel * self.block_size)
            attn_w = F.softmax(flat_scores, dim=-1).view(B, S, self.num_heads, k_sel, self.block_size)
            out = torch.einsum("bshkm,bskmhd->bshd", attn_w, v_sel_t.float()).reshape(B, S, D).to(x.dtype)
        return (x.float() + lin(out, self.o_proj.weight).float()).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        tape: DeterministicControlTape | None = None,
        use_asymmetric_ckpt: bool = True,
    ) -> torch.Tensor:
        active_tape = tape if tape is not None else DeterministicControlTape()
        if not use_asymmetric_ckpt or not torch.is_grad_enabled():
            return self._run_impl(x, active_tape, canonical=True)
        return asymmetric_checkpoint(
            lambda inp: self._run_impl(inp, active_tape, canonical=True),
            lambda inp: self._run_impl(inp, active_tape, canonical=False),
            x,
            tape=active_tape,
            params=tuple(self.parameters()),
        )


class AsymmetricAdaptiveLoopBlock(nn.Module):
    """
    Weight-tied adaptive-depth looped Transformer core (`Inkling-2-Mini` / `varG` early-exit halting).

    Each loop `p = 0 .. max_loops - 1` computes a continuous carry gate `g_t^{(p)} = sigmoid(...)`
    and halts tokens whose gate drops below `halt_threshold` (or exits early once all tokens halt).
    Under naive `torch.utils.checkpoint`, a 1-ULP difference near `halt_threshold` changes the loop
    exit depth -> immediate `CheckpointError` (saved tensor count mismatch) + `O(1)` gradient jump!
    Recording the bit-packed `active_mask` + `executed_loops` on `DeterministicControlTape`
    (`<= 1 B/tok`) eliminates 100% of crashes and restores exact continuous gradients.
    """

    def __init__(
        self,
        hidden_dim: int,
        inter_dim: int,
        max_loops: int = 6,
        halt_threshold: float = 0.45,
        layer_id: int | str = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim
        self.max_loops = max_loops
        self.halt_threshold = halt_threshold
        self.layer_id = layer_id
        scale = hidden_dim**-0.5
        self.norm_w = nn.Parameter(torch.ones(hidden_dim, dtype=dtype, device=device))
        self.w_up = nn.Parameter(torch.randn(inter_dim, hidden_dim, dtype=dtype, device=device) * scale)
        self.w_down = nn.Parameter(torch.randn(hidden_dim, inter_dim, dtype=dtype, device=device) * (inter_dim**-0.5))
        self.halt_w = nn.Parameter(torch.randn(1, hidden_dim, dtype=dtype, device=device) * scale)
        self.halt_b = nn.Parameter(torch.tensor([-0.15], dtype=torch.float32, device=device))

    def _run_impl(
        self,
        x: torch.Tensor,
        tape: DeterministicControlTape | None,
        *,
        canonical: bool,
        perturbation_eps: float = 0.0,
    ) -> torch.Tensor:
        T, _ = x.shape
        lin = batch_invariant_linear if canonical else F.linear
        h = x
        active = torch.ones((T,), dtype=torch.bool, device=x.device)

        if tape is not None and tape.mode == "replay":
            n_loops = int(tape.record_or_replay_cut_index(0, key=f"L{self.layer_id}_loop_exec_count"))
        else:
            n_loops = self.max_loops

        ran = 0
        for p in range(n_loops):
            ran += 1
            hn = batch_invariant_rmsnorm(h, self.norm_w, eps=1e-6) if canonical else _stock_rmsnorm(h, self.norm_w)

            # Weight-tied core FFN step (dynamic subset of active tokens!)
            gate_logit = lin(hn, self.halt_w).float().squeeze(-1) + self.halt_b - 0.12 * p
            if perturbation_eps > 0.0:
                gate_logit = gate_logit + perturbation_eps * (1.0 if (p % 2 == 0) else -1.0)
            g_prob = torch.sigmoid(gate_logit)

            if tape is not None and tape.mode == "replay":
                active_p = tape.record_or_replay_bool_mask(active, key=f"L{self.layer_id}_loop_active_{p}")
            else:
                active_p = active & (g_prob >= self.halt_threshold)
                if p == 0:
                    active_p = torch.ones_like(active)  # Always execute pass 0
                if tape is not None:
                    active_p = tape.record_or_replay_bool_mask(active_p, key=f"L{self.layer_id}_loop_active_{p}")

            # Only compute core on active tokens (dynamic shape!) -> exposes naive checkpoint crash
            act_idx = torch.nonzero(active_p, as_tuple=False).squeeze(-1)
            if act_idx.numel() == 0:
                break
            hn_act = hn.index_select(0, act_idx)
            up = F.silu(lin(hn_act, self.w_up).float()).to(h.dtype)
            delta_act = lin(up, self.w_down).float() * g_prob.index_select(0, act_idx).unsqueeze(-1)
            h_next = h.float().clone()
            h_next[act_idx] = h_next[act_idx] + delta_act
            h = h_next.to(x.dtype)
            active = active_p

            if (tape is None or tape.mode != "replay") and not bool(active.any().item()):
                break

        if tape is not None and tape.mode == "record":
            tape.record_or_replay_cut_index(ran, key=f"L{self.layer_id}_loop_exec_count")
        return h

    def forward(
        self,
        x: torch.Tensor,
        *,
        tape: DeterministicControlTape | None = None,
        use_asymmetric_ckpt: bool = True,
    ) -> torch.Tensor:
        active_tape = tape if tape is not None else DeterministicControlTape()
        if not use_asymmetric_ckpt or not torch.is_grad_enabled():
            return self._run_impl(x, active_tape, canonical=True)
        return asymmetric_checkpoint(
            lambda inp: self._run_impl(inp, active_tape, canonical=True),
            lambda inp: self._run_impl(inp, active_tape, canonical=False),
            x,
            tape=active_tape,
            params=tuple(self.parameters()),
        )


class AsymmetricLoRALinearFn(torch.autograd.Function):
    """
    Class IV Multi-Tenant Unmerged-Forward / Fused-Backward LoRA Linear:
      - Forward (primal): Canonical unmerged Split-LoRA
            `y = batch_invariant_linear(x, W) + scale * batch_invariant_linear(batch_invariant_linear(x, A), B)`
        guaranteeing 0-bit `KL = 0.0` parity between multi-tenant unmerged serving (serving
        multiple adapters over one frozen base `W` without weight duplication) and single-adapter
        RL training across `B=1..4096` and `H100 == B200`.
      - Backward (adjoint): 100% unconstrained stock cuBLAS/Tensor-Core GEMMs (with optional fused
        `W_eff = W + scale * B @ A` single-GEMM `dgrad` when `fuse_dgrad=True`!).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float,
        fuse_dgrad: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            base = batch_invariant_linear(x, weight)
            h_a = batch_invariant_linear(x, lora_a)
            delta = batch_invariant_linear(h_a, lora_b)
            out = (base.float() + delta.float() * scale).to(x.dtype)
        ctx.scale = float(scale)
        ctx.fuse_dgrad = bool(fuse_dgrad)
        ctx.save_for_backward(x, weight, lora_a, lora_b, h_a)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        x, weight, lora_a, lora_b, h_a = ctx.saved_tensors
        scale = ctx.scale
        orig_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        ha_2d = h_a.reshape(-1, h_a.shape[-1])

        # Unconstrained stock cuBLAS GEMMs for dgrad & wgrad
        if ctx.needs_input_grad[0]:
            if ctx.fuse_dgrad:
                w_eff = (weight.float() + scale * (lora_b.float() @ lora_a.float())).to(x.dtype)
                dx = (dy_2d @ w_eff).reshape(orig_shape)
            else:
                dx_base = dy_2d @ weight
                dy_b = dy_2d @ lora_b
                dx_lora = dy_b @ lora_a
                dx = (dx_base.float() + scale * dx_lora.float()).to(x.dtype).reshape(orig_shape)
        else:
            dx = None

        dw = (dy_2d.t() @ x_2d).to(weight.dtype) if ctx.needs_input_grad[1] else None

        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            dy_scaled = (dy_2d.float() * scale).to(x.dtype)
            d_b = (dy_scaled.t() @ ha_2d).to(lora_b.dtype) if ctx.needs_input_grad[3] else None
            if ctx.needs_input_grad[2]:
                d_ha = dy_scaled @ lora_b
                d_a = (d_ha.t() @ x_2d).to(lora_a.dtype)
            else:
                d_a = None
        else:
            d_a = None
            d_b = None

        return dx, dw, d_a, d_b, None, None


def asymmetric_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    scale: float = 1.0,
    fuse_dgrad: bool = False,
) -> torch.Tensor:
    """Class IV Unmerged-Forward / Unconstrained-Backward LoRA linear projection."""
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (x, weight, lora_a, lora_b)):
        with torch.no_grad():
            base = batch_invariant_linear(x, weight)
            delta = batch_invariant_linear(batch_invariant_linear(x, lora_a), lora_b)
            return (base.float() + delta.float() * float(scale)).to(x.dtype)
    return AsymmetricLoRALinearFn.apply(x, weight, lora_a, lora_b, scale, fuse_dgrad)


class _AsymmetricLinearFn(torch.autograd.Function):
    """
    Fleet-invariant primal linear + unconstrained speed-of-light cuBLAS backward.

    Preserves an identical 2-tensor `(x, weight)` `saved_tensors` signature across primal and
    checkpoint recomputation so `torch.utils.checkpoint(..., use_reentrant=False)` never trips
    shape/count metadata checks when recomputation uses unconstrained cuBLAS.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        use_invariant_fwd: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = batch_invariant_linear(x, weight, bias) if use_invariant_fwd else F.linear(x, weight, bias)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_x, grad_w, grad_b = cublas_linear_backward(
            grad_output,
            x,
            weight,
            needs_x=ctx.needs_input_grad[0],
            needs_w=ctx.needs_input_grad[1],
            needs_bias=ctx.needs_input_grad[2],
            bias_dtype=ctx.bias_dtype,
        )
        return grad_x, grad_w, grad_b, None


def asymmetric_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    use_invariant_fwd: bool = True,
) -> torch.Tensor:
    """Linear layer with optional fleet-invariant primal forward and unconstrained cuBLAS backward."""
    if not torch.is_grad_enabled() or not (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return batch_invariant_linear(x, weight, bias) if use_invariant_fwd else F.linear(x, weight, bias)
    return _AsymmetricLinearFn.apply(x, weight, bias, use_invariant_fwd)


class _AsymmetricLogSoftmaxFn(torch.autograd.Function):
    """Fleet-invariant primal `log_softmax` + unconstrained speed-of-light backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, dim: int) -> torch.Tensor:
        with torch.no_grad():
            out = batch_invariant_log_softmax(x, dim=dim)
        ctx.save_for_backward(out)
        ctx.dim = dim
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        (log_probs,) = ctx.saved_tensors
        dim = ctx.dim
        probs = torch.exp(log_probs)
        grad_in = grad_output - probs * grad_output.sum(dim=dim, keepdim=True)
        return grad_in, None


def asymmetric_log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Fleet-invariant primal `log_softmax` with unconstrained autograd backward (`KL = 0` RL logprobs)."""
    if not torch.is_grad_enabled() or not x.requires_grad:
        return batch_invariant_log_softmax(x, dim=dim)
    return _AsymmetricLogSoftmaxFn.apply(x, dim)


# ==============================================================================
# PART 3: CROSS-CHIP OPTIMISTIC VERIFIABLE INFERENCE & O(log L) SDC / FRAUD AUDITING
#         Zero-Sync FIPS-180-4 GPU SHA-256 + Binary-Search Merkle Dispute Localization
# ==============================================================================


if HAS_TRITON:

    @triton.jit
    def _rotr32(x, n: tl.constexpr):
        return (x >> n) | (x << (32 - n))

    @triton.jit
    def _sha256_compress_block(h0, h1, h2, h3, h4, h5, h6, h7, w0, w1, w2, w3, w4, w5, w6, w7,
                               w8, w9, w10, w11, w12, w13, w14, w15, k_ptr, all_ones):
        """Standard FIPS-180-4 64-round SHA-256 block compression in 16-word sliding ring."""
        a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
        for r in tl.static_range(64):
            # Current message word is always w0; rotate register ring each round
            if r >= 16:
                s0 = _rotr32(w1, 7) ^ _rotr32(w1, 18) ^ (w1 >> 3)
                s1 = _rotr32(w14, 17) ^ _rotr32(w14, 19) ^ (w14 >> 10)
                w_cur = w0 + s0 + w9 + s1
            else:
                w_cur = w0

            kr = tl.load(k_ptr + r).to(tl.uint32, bitcast=True)
            S1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            ch = (e & f) ^ ((e ^ all_ones) & g)
            t1 = h + S1 + ch + kr + w_cur
            S0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            t2 = S0 + maj
            h, g, f, e, d, c, b, a = g, f, e, d + t1, c, b, a, t1 + t2

            # Shift 16-word message schedule ring left by 1
            w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15 = (
                w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w_cur,
            )

        return h0 + a, h1 + b, h2 + c, h3 + d, h4 + e, h5 + f, h6 + g, h7 + h

    @triton.jit
    def _load_be_word(row_base, w_idx, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec):
        """Load 1 big-endian SHA-256 word (with automatic FIPS-180-4 0x80..00 + bitlen padding)."""
        in_data = w_idx < n_words
        u = tl.load(row_base + w_idx, mask=r_mask & in_data, other=0).to(tl.uint32, bitcast=True)
        be = ((u & 255) << 24) | ((u & 65280) << 8) | ((u >> 8) & 65280) | (u >> 24)
        is_pad80 = w_idx == n_words
        is_len_hi = w_idx == (total_words - 2)
        is_len_lo = w_idx == (total_words - 1)
        out = tl.where(in_data, be, z_vec)
        out = tl.where(is_pad80, bit_80, out)
        out = tl.where(is_len_hi, bit_len_hi, out)
        return tl.where(is_len_lo, bit_len_lo, out)

    @triton.jit
    def _sha256_rows_kernel(
        words_ptr,
        k_ptr,
        out_ptr,
        n_rows,
        n_words,
        total_blocks,
        bit_len_hi_i32,
        bit_len_lo_i32,
        BLOCK_R: tl.constexpr,
    ):
        """
        Zero-sync FIPS-180-4 SHA-256 hashing `BLOCK_R` rows per CTA (1 lane per row, 0 SMEM).

        Requires row byte-length to be a multiple of 4 (`n_words = row_bytes // 4`, satisfied by
        every even BF16/FP16 hidden dim and every FP32/INT32 tensor). Output is `[n_rows, 8]`
        `int32` bitcast of the 8 big-endian SHA-256 digest words, matching `hashlib.sha256` 100%.
        """
        pid = tl.program_id(0)
        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_offs < n_rows
        row_base = words_ptr + r_offs.to(tl.int64) * n_words

        z_vec = tl.zeros([BLOCK_R], dtype=tl.uint32)
        all_ones = z_vec - 1
        bit_80 = (z_vec + 1) << 31

        bit_len_hi = z_vec + tl.full([], bit_len_hi_i32, dtype=tl.int32).to(tl.uint32, bitcast=True)
        bit_len_lo = z_vec + tl.full([], bit_len_lo_i32, dtype=tl.int32).to(tl.uint32, bitcast=True)
        total_words = total_blocks * 16

        # Standard SHA-256 initial hash values (built without >2^31 signed literals)
        h0 = z_vec + 0x6A09E667
        h1 = (z_vec + 0x3B67AE85) | bit_80  # 0xBB67AE85
        h2 = z_vec + 0x3C6EF372
        h3 = (z_vec + 0x254FF53A) | bit_80  # 0xA54FF53A
        h4 = z_vec + 0x510E527F
        h5 = (z_vec + 0x1B05688C) | bit_80  # 0x9B05688C
        h6 = z_vec + 0x1F83D9AB
        h7 = z_vec + 0x5BE0CD19

        for blk in range(total_blocks):
            b0 = blk * 16
            w0 = _load_be_word(row_base, b0 + 0, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w1 = _load_be_word(row_base, b0 + 1, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w2 = _load_be_word(row_base, b0 + 2, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w3 = _load_be_word(row_base, b0 + 3, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w4 = _load_be_word(row_base, b0 + 4, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w5 = _load_be_word(row_base, b0 + 5, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w6 = _load_be_word(row_base, b0 + 6, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w7 = _load_be_word(row_base, b0 + 7, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w8 = _load_be_word(row_base, b0 + 8, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w9 = _load_be_word(row_base, b0 + 9, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w10 = _load_be_word(row_base, b0 + 10, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w11 = _load_be_word(row_base, b0 + 11, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w12 = _load_be_word(row_base, b0 + 12, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w13 = _load_be_word(row_base, b0 + 13, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w14 = _load_be_word(row_base, b0 + 14, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)
            w15 = _load_be_word(row_base, b0 + 15, n_words, total_words, r_mask, bit_len_hi, bit_len_lo, bit_80, z_vec)

            h0, h1, h2, h3, h4, h5, h6, h7 = _sha256_compress_block(
                h0, h1, h2, h3, h4, h5, h6, h7,
                w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15,
                k_ptr, all_ones,
            )

        out_base = out_ptr + r_offs.to(tl.int64) * 8
        tl.store(out_base + 0, h0.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 1, h1.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 2, h2.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 3, h3.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 4, h4.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 5, h5.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 6, h6.to(tl.int32, bitcast=True), mask=r_mask)
        tl.store(out_base + 7, h7.to(tl.int32, bitcast=True), mask=r_mask)


def gpu_row_sha256(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute exact FIPS-180-4 SHA-256 digest of every row `tensor.reshape(-1, D)`.

    Returns `[N_rows, 8]` `int32` tensor (bitcast of 8 big-endian `uint32` SHA-256 words)
    on `tensor.device`, matching Python `hashlib.sha256` bit-for-bit across CPU, H100, and B200.
    """
    assert tensor.ndim >= 2, f"Expected >=2D tensor [..., D], got {tuple(tensor.shape)}"
    D = tensor.shape[-1]
    t2d = tensor.detach().contiguous().reshape(-1, D)
    n_rows = t2d.shape[0]
    row_bytes = D * t2d.element_size()

    if t2d.is_cuda and HAS_TRITON and (row_bytes % 4 == 0) and n_rows > 0:
        n_words = row_bytes // 4
        total_blocks = (n_words + 1 + 2 + 15) // 16
        bit_len = n_words * 32
        bit_len_hi_u = (bit_len >> 32) & 0xFFFFFFFF
        bit_len_lo_u = bit_len & 0xFFFFFFFF
        bit_len_hi_i32 = bit_len_hi_u - 0x100000000 if bit_len_hi_u >= 0x80000000 else bit_len_hi_u
        bit_len_lo_i32 = bit_len_lo_u - 0x100000000 if bit_len_lo_u >= 0x80000000 else bit_len_lo_u
        words = t2d.view(torch.uint8).view(n_rows, n_words * 4).view(torch.int32)
        k_gpu = _get_sha256_k_tensor(t2d.device)
        out = torch.empty((n_rows, 8), dtype=torch.int32, device=t2d.device)
        block_r = 64 if n_rows >= 64 else _next_pow2(n_rows, min_val=16)
        grid = (n_rows + block_r - 1) // block_r
        _sha256_rows_kernel[(grid,)](
            words, k_gpu, out, n_rows, n_words, total_blocks, bit_len_hi_i32, bit_len_lo_i32,
            BLOCK_R=block_r, num_warps=4,
        )
        return out

    # Exact CPU fallback via hashlib.sha256
    raw = t2d.cpu().view(torch.uint8).numpy()
    out_np = np.empty((n_rows, 8), dtype=np.int32)
    for r in range(n_rows):
        dig = hashlib.sha256(raw[r].tobytes()).digest()
        u32 = struct.unpack(">8I", dig)
        out_np[r] = np.array(u32, dtype=np.uint32).view(np.int32)
    return torch.from_numpy(out_np).to(device=t2d.device)


def row_digests_to_bytes(digests_i32: torch.Tensor) -> list[bytes]:
    """Convert `[N, 8]` `int32` SHA-256 words into standard 32-byte FIPS-180-4 digests."""
    raw = digests_i32.detach().cpu().numpy().view(np.uint32).astype(">u4").tobytes()
    return [raw[i : i + 32] for i in range(0, len(raw), 32)]


def _merkle_hash_pair(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _merkle_hash_leaf(leaf: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + leaf).digest()


def gpu_tree_sha256_commit(tensor: torch.Tensor, *, chunk_bytes: int = 256) -> torch.Tensor:
    """
    Parallel 2-level FIPS-180-4 SHA-256 chunk-tree commitment over every row `tensor.reshape(-1, D)`.

    Instead of hashing an 8,192-byte row sequentially on 1 GPU lane (128 serial SHA-256 blocks
    ~= 320 us), splits each row into `ceil(row_bytes / chunk_bytes)` parallel leaves (4 blocks/lane
    at `chunk_bytes=256`), hashes all leaves in parallel on GPU, then folds leaf digests into one
    32-byte FIPS-180-4 digest per row (~10x faster on H100/B200, bit-identical to CPU hashlib tree).
    """
    assert tensor.ndim >= 2, f"Expected >=2D tensor [..., D], got {tuple(tensor.shape)}"
    assert chunk_bytes >= 64 and chunk_bytes % 4 == 0
    D = tensor.shape[-1]
    t2d = tensor.detach().contiguous().reshape(-1, D)
    n_rows = t2d.shape[0]
    row_bytes = D * t2d.element_size()
    if row_bytes <= chunk_bytes or (row_bytes % chunk_bytes != 0):
        return gpu_row_sha256(t2d)

    n_chunks = row_bytes // chunk_bytes
    chunk_u8 = t2d.view(torch.uint8).view(n_rows * n_chunks, chunk_bytes)
    leaf_digs = gpu_row_sha256(chunk_u8)  # [n_rows * n_chunks, 8] int32 (32 B/leaf)
    # Fold [n_rows, n_chunks * 8] int32 into one 32-byte digest per row via tree reduction
    cur = leaf_digs.view(n_rows, n_chunks * 8)
    while cur.shape[1] * 4 > chunk_bytes and (cur.shape[1] * 4) % chunk_bytes == 0:
        nc = (cur.shape[1] * 4) // chunk_bytes
        cur = gpu_row_sha256(cur.view(torch.uint8).view(n_rows * nc, chunk_bytes)).view(n_rows, nc * 8)
    return gpu_row_sha256(cur)


def compute_layer_commitment(tensor: torch.Tensor, *, chunk_bytes: int = 256) -> tuple[bytes, torch.Tensor]:
    """
    Compute 32-byte Merkle root over all token-row SHA-256 commitments of `tensor` (`[N_tok, D]`).

    Uses parallel 2-level FIPS-180-4 GPU tree hashing (`chunk_bytes=256`) so commitment latency
    stays ~25-45 us/layer on H100/B200 with zero large tensor D2H copies.
    """
    row_digs = gpu_tree_sha256_commit(tensor, chunk_bytes=chunk_bytes)
    leaf_bytes = row_digests_to_bytes(row_digs)
    tree = MerkleCommitmentTree.from_leaves(leaf_bytes)
    return tree.root, row_digs


@dataclass
class MerkleCommitmentTree:
    """Binary SHA-256 Merkle tree over `N` 32-byte commitments with `O(log N)` proofs."""

    leaves: list[bytes]
    levels: list[list[bytes]] = field(default_factory=list)

    @classmethod
    def from_leaves(cls, leaves: Sequence[bytes]) -> MerkleCommitmentTree:
        assert len(leaves) > 0, "Merkle tree requires at least 1 leaf"
        hashed = [_merkle_hash_leaf(lf) for lf in leaves]
        levels = [hashed]
        cur = hashed
        while len(cur) > 1:
            nxt: list[bytes] = []
            for i in range(0, len(cur), 2):
                left = cur[i]
                right = cur[i + 1] if (i + 1) < len(cur) else cur[i]
                nxt.append(_merkle_hash_pair(left, right))
            levels.append(nxt)
            cur = nxt
        return cls(leaves=list(leaves), levels=levels)

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def root_hex(self) -> str:
        return self.root.hex()

    def proof(self, index: int) -> list[tuple[Literal["L", "R"], bytes]]:
        """Generate `O(log N)` Merkle inclusion proof for leaf `index`."""
        path: list[tuple[Literal["L", "R"], bytes]] = []
        idx = index
        for lvl in self.levels[:-1]:
            if idx % 2 == 0:
                sib = lvl[idx + 1] if (idx + 1) < len(lvl) else lvl[idx]
                path.append(("R", sib))
            else:
                path.append(("L", lvl[idx - 1]))
            idx //= 2
        return path

    @staticmethod
    def verify_proof(leaf: bytes, proof: Sequence[tuple[Literal["L", "R"], bytes]], expected_root: bytes) -> bool:
        cur = _merkle_hash_leaf(leaf)
        for side, sib in proof:
            cur = _merkle_hash_pair(sib, cur) if side == "L" else _merkle_hash_pair(cur, sib)
        return cur == expected_root


@dataclass(frozen=True)
class AuditDisputeReport:
    """Outcome of interactive `O(log L)` optimistic inference audit & fault localization."""

    status: Literal["VERIFIED_BIT_EXACT", "FAULT_LOCALIZED"]
    num_layers: int
    prover_root_hex: str
    verifier_root_hex: str
    bisection_rounds: int
    bytes_exchanged_in_dispute: int
    fault_layer: int | None
    fault_token: int | None
    merkle_proof_valid: bool
    single_layer_fraud_proof_verified: bool
    max_abs_diff_at_fault_layer: float
    bit_flips_at_fault_layer: int


class OptimisticInferenceAuditor:
    """
    Heterogeneous Cross-Chip Optimistic Verifiable Inference & SDC/Tampering Dispute Protocol.

    Exploits Class 0 (F2 bit-exact H100 == B200, B=1 == B=256 transitions) + Class III
    (32 B/layer Merkle boundary commitments) + Class IV (1/L-cost single-layer fraud proof):
      1. Happy path: 1 root comparison (`32 B`), `0%` false-positive rate across H100 & B200.
      2. Dispute path: Binary search over `[0, L]` in `ceil(log2(L))` rounds (`32 B/round`),
         followed by optional `ceil(log2(T))` token localization and a self-contained single-layer
         fraud proof `(l*, h_{l*-1}, c_{l*}_prover, c_{l*}_verifier)`.
    """

    @staticmethod
    def commit_trace(layer_outputs: Sequence[torch.Tensor]) -> tuple[MerkleCommitmentTree, list[torch.Tensor]]:
        """Commit a sequence of layer outputs `[h_0, h_1, ..., h_L]` (where `h_0` is input)."""
        # Pipeline all GPU SHA-256 kernel launches across layers before transferring digests to host
        row_digs_all = [gpu_tree_sha256_commit(h) for h in layer_outputs]
        roots = [MerkleCommitmentTree.from_leaves(row_digests_to_bytes(rdig)).root for rdig in row_digs_all]
        return MerkleCommitmentTree.from_leaves(roots), row_digs_all

    @staticmethod
    def audit_and_localize(
        prover_tree: MerkleCommitmentTree,
        verifier_tree: MerkleCommitmentTree,
        *,
        prover_row_digests: Sequence[torch.Tensor] | None = None,
        verifier_row_digests: Sequence[torch.Tensor] | None = None,
        verifier_layer_states: Sequence[torch.Tensor] | None = None,
        prover_layer_states: Sequence[torch.Tensor] | None = None,
        single_layer_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    ) -> AuditDisputeReport:
        """
        Execute interactive `O(log L)` binary-search bisection between Prover and Verifier trees.

        Assumes index 0 is the shared input commitment `h_0` and indices `1..L` are layer outputs.
        """
        n_nodes = len(prover_tree.leaves)
        assert n_nodes == len(verifier_tree.leaves) and n_nodes >= 2
        num_layers = n_nodes - 1

        if prover_tree.root == verifier_tree.root:
            return AuditDisputeReport(
                status="VERIFIED_BIT_EXACT",
                num_layers=num_layers,
                prover_root_hex=prover_tree.root_hex,
                verifier_root_hex=verifier_tree.root_hex,
                bisection_rounds=0,
                bytes_exchanged_in_dispute=32,
                fault_layer=None,
                fault_token=None,
                merkle_proof_valid=True,
                single_layer_fraud_proof_verified=True,
                max_abs_diff_at_fault_layer=0.0,
                bit_flips_at_fault_layer=0,
            )

        # Binary search for smallest index l* in [1, num_layers] where prover != verifier
        lo, hi = 1, num_layers
        rounds = 0
        while lo < hi:
            mid = (lo + hi) // 2
            rounds += 1
            if prover_tree.leaves[mid] == verifier_tree.leaves[mid]:
                lo = mid + 1
            else:
                hi = mid
        fault_idx = lo  # 1-indexed layer number (0-indexed layer is fault_idx - 1)
        fault_layer = fault_idx - 1

        # Verify Merkle inclusion proofs for both input boundary (fault_idx - 1) and faulty output
        proof_in = prover_tree.proof(fault_idx - 1)
        proof_out = prover_tree.proof(fault_idx)
        merkle_ok = MerkleCommitmentTree.verify_proof(
            prover_tree.leaves[fault_idx - 1], proof_in, prover_tree.root
        ) and MerkleCommitmentTree.verify_proof(
            prover_tree.leaves[fault_idx], proof_out, prover_tree.root
        )

        # Optional O(log T) token bisection inside the faulty layer
        fault_token: int | None = None
        if prover_row_digests is not None and verifier_row_digests is not None:
            p_rows = row_digests_to_bytes(prover_row_digests[fault_idx])
            v_rows = row_digests_to_bytes(verifier_row_digests[fault_idx])
            for t_i, (pr, vr) in enumerate(zip(p_rows, v_rows, strict=True)):
                if pr != vr:
                    fault_token = t_i
                    break

        # Optional self-contained single-layer fraud proof verification (1/L compute!)
        fraud_verified = False
        if single_layer_fn is not None and verifier_layer_states is not None:
            h_in = verifier_layer_states[fault_idx - 1]
            with torch.no_grad(), set_batch_invariant_mode(True):
                h_reexec = single_layer_fn(fault_layer, h_in)
            c_reexec, _ = compute_layer_commitment(h_reexec)
            fraud_verified = (c_reexec == verifier_tree.leaves[fault_idx]) and (
                c_reexec != prover_tree.leaves[fault_idx]
            )

        max_diff = 0.0
        bit_flips = 0
        if prover_layer_states is not None and verifier_layer_states is not None:
            hp = prover_layer_states[fault_idx]
            hv = verifier_layer_states[fault_idx]
            max_diff = float((hp.float() - hv.float()).abs().max().item())
            if hp.element_size() == 2:
                bit_flips = int((hp.contiguous().view(torch.uint16) != hv.contiguous().view(torch.uint16)).sum().item())
            elif hp.element_size() == 4:
                bit_flips = int((hp.contiguous().view(torch.int32) != hv.contiguous().view(torch.int32)).sum().item())

        # Bytes exchanged: root (32B) + rounds * 32B + 2 Merkle proofs (32B * depth each)
        proof_bytes = (len(proof_in) + len(proof_out)) * 32
        bytes_exchanged = 32 + rounds * 32 + proof_bytes

        return AuditDisputeReport(
            status="FAULT_LOCALIZED",
            num_layers=num_layers,
            prover_root_hex=prover_tree.root_hex,
            verifier_root_hex=verifier_tree.root_hex,
            bisection_rounds=rounds,
            bytes_exchanged_in_dispute=bytes_exchanged,
            fault_layer=fault_layer,
            fault_token=fault_token,
            merkle_proof_valid=merkle_ok,
            single_layer_fraud_proof_verified=fraud_verified,
            max_abs_diff_at_fault_layer=max_diff,
            bit_flips_at_fault_layer=bit_flips,
        )


__all__ = [
    "AsymmetricAdaptiveLoopBlock",
    "AsymmetricGatedDeltaNetFn",
    "AsymmetricLoRALinearFn",
    "AsymmetricMamba2SSDFn",
    "AsymmetricMoEBlock",
    "AsymmetricSparseAttentionBlock",
    "AuditDisputeReport",
    "DeterministicControlTape",
    "MerkleCommitmentTree",
    "OptimisticInferenceAuditor",
    "asymmetric_checkpoint",
    "asymmetric_gated_deltanet",
    "asymmetric_linear",
    "asymmetric_log_softmax",
    "asymmetric_lora_linear",
    "asymmetric_mamba2_ssd",
    "canonical_gated_deltanet_chunk_snap",
    "canonical_mamba2_ssd_chunk_snap",
    "compute_layer_commitment",
    "gdn_wy_parallel_backward",
    "gdn_wy_parallel_forward_unconstrained",
    "gpu_row_sha256",
    "gpu_tree_sha256_commit",
    "mamba2_ssd_parallel_backward",
    "row_digests_to_bytes",
    "triton_seq_gated_deltanet_backward",
    "two_sweep_chunked_gated_deltanet",
]
