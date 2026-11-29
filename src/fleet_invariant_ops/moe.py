"""
Batch- & Fleet-Invariant Fused Grouped Coset MoE (`moe.py`).

Implements:
  - `batch_invariant_grouped_moe_swiglu(...)`:
      * Canonicalizes router slots in ascending `expert_id` order (`argsort(dim=-1)`).
      * Sorts `(tok_idx, slot_idx)` assignments by `expert_id` on GPU with ZERO `.item()`
        CPU-GPU synchronizations (100% `CUDAGraph`-capture safe).
      * Builds a virtual tile-to-expert map on GPU via vectorized binary search (`O(log2 TK)`).
      * Launches 1 grouped coset `gate_up` Triton kernel + canonical `.rn` SwiGLU (standard
        or softcapped, e.g. `Inkling-2-Mini` `gate_softcap=4.0, up_softcap=25.0`) +
        1 grouped coset `down_proj` Triton kernel + canonical `.rn` `k`-slot binary-tree
        combine (ZERO `atomicAdd`!).
      * Locks `CANONICAL_BK = 64` + `canonical_slab_plan(K, N)` + `AtomClass_0`
        `BLOCK_M = 16, BLOCK_N = 64, num_warps = 4` `tl.dot` + `_fadd_rn` accumulation so
        every token's output is bit-for-bit identical regardless of batch size `B`,
        co-passenger `M_e` shifts, router slot permutations, and chip (`H100 == B200`).
  - `patch_hf_moe_modules(model)`:
      * Patches HuggingFace 3D-weight `Experts` modules (e.g. `Inkling2LoopExperts`,
        `Inkling2Experts`), `Inkling2LoopTopKRouter` / `Inkling2TopKRouter` (canonicalizing
        `topk` indices before weight normalization), and `nn.ModuleList` MoE blocks (caching
        stacked `[E, 2*I, D]` and `[E, D, I]` weights once on the module).
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._prim_rn import HAS_TRITON, _next_pow2
from .gemm import (
    _cache_fast_launcher,
    _get_raw_stream,
    _get_slab_plan,
    _int_spec,
    _is_stream_capturing,
    _try_fast_launch,
)
from .ops import batch_invariant_linear
from .reductions import batch_invariant_softmax
from .slab_plan import CANONICAL_BK

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import _exp_f32, _fadd_rn, _fdiv_rn, _fmul_rn, _tanh_f32
    from .gemm import _compute_slab_ldg


_MOE_BLOCK_M: int = 16
_MOE_BLOCK_N: int = 64
_MOE_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_MOE_T1_STATIC_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_t1_static_map(
    dev_idx: int, device: torch.device, k: int, capturing: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached static `(perm, tile_start, tile_len, num_tiles)` for `T=1` distinct-expert decode."""
    key = (dev_idx, k)
    hit = _MOE_T1_STATIC_CACHE.get(key)
    if hit is not None:
        return hit
    perm = torch.arange(k, device=device, dtype=torch.int32)
    tile_start = perm
    tile_len = torch.ones((k,), device=device, dtype=torch.int32)
    num_tiles = torch.tensor([k], device=device, dtype=torch.int32)
    val = (perm, tile_start, tile_len, num_tiles)
    if not capturing:
        _MOE_T1_STATIC_CACHE[key] = val
    return val


# ==============================================================================
# 1. Exact Row-Independent CPU Reference Fallback
# ==============================================================================


def _cpu_canonical_grouped_moe_swiglu(
    x_2d: torch.Tensor,
    top_k_indices: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """Strictly token-independent canonical slab-folded MoE reference on CPU (FP32)."""
    orig_dtype = x_2d.dtype
    orig_device = x_2d.device
    T, D = x_2d.shape
    E, two_I, D_w = gate_up_weights.shape
    assert D_w == D and two_I % 2 == 0
    I_dim = two_I // 2
    assert down_weights.shape == (E, D, I_dim)

    x_np = x_2d.detach().cpu().to(torch.float32).contiguous().numpy()
    idx_np = top_k_indices.detach().cpu().to(torch.int64).contiguous().numpy()
    w_np = top_k_weights.detach().cpu().to(torch.float32).contiguous().numpy()
    gu_np = gate_up_weights.detach().cpu().to(torch.float32).contiguous().numpy()
    dn_np = down_weights.detach().cpu().to(torch.float32).contiguous().numpy()

    n_slabs_gu, slab_tiles_gu = _get_slab_plan(D, two_I)
    n_slabs_dn, slab_tiles_dn = _get_slab_plan(I_dim, D)
    k_tiles_gu = (D + CANONICAL_BK - 1) // CANONICAL_BK
    k_tiles_dn = (I_dim + CANONICAL_BK - 1) // CANONICAL_BK

    def _slab_matvec(vec: np.ndarray, w_nk: np.ndarray, n_slabs: int, slab_tiles: int, k_tiles: int) -> np.ndarray:
        N_out, K_in = w_nk.shape
        total = np.full((N_out,), -0.0, dtype=np.float32)
        for s in range(n_slabs):
            ki0 = s * slab_tiles
            ki1 = min(ki0 + slab_tiles, k_tiles)
            if ki0 >= k_tiles:
                break
            slab = np.full((N_out,), -0.0, dtype=np.float32)
            for ki in range(ki0, ki1):
                k0 = ki * CANONICAL_BK
                k1 = min(k0 + CANONICAL_BK, K_in)
                tile_dot = np.sum(vec[None, k0:k1] * w_nk[:, k0:k1], axis=1, dtype=np.float32)
                slab = np.add(slab, tile_dot, dtype=np.float32)
            total = np.add(total, slab, dtype=np.float32)
        return total

    def _tree_sum_slots(slots: list[np.ndarray]) -> np.ndarray:
        k_pad = _next_pow2(len(slots), min_val=1)
        cur = list(slots)
        while len(cur) < k_pad:
            cur.append(np.full((D,), -0.0, dtype=np.float32))
        while len(cur) > 1:
            cur = [np.add(cur[j], cur[j + 1], dtype=np.float32) for j in range(0, len(cur), 2)]
        return cur[0]

    out_np = np.empty((T, D), dtype=np.float32)
    for t in range(T):
        # Canonicalize router slots in ascending expert_id order
        order = np.argsort(idx_np[t], kind="stable")
        slot_vecs: list[np.ndarray] = []
        row_x = x_np[t]
        for pos in order:
            e = int(idx_np[t, pos])
            wt = np.float32(w_np[t, pos])
            if e < 0 or e >= E:
                slot_vecs.append(np.full((D,), -0.0, dtype=np.float32))
                continue
            gu = _slab_matvec(row_x, gu_np[e], n_slabs_gu, slab_tiles_gu, k_tiles_gu)
            # Round gate_up to input dtype (matches Triton kernel's inter_buf storage dtype)
            gu_t = torch.from_numpy(gu).to(orig_dtype).to(torch.float32).numpy()
            gate = gu_t[:I_dim]
            up = gu_t[I_dim:]
            sig_g = np.float32(1.0) / np.add(np.float32(1.0), np.exp(-gate, dtype=np.float32), dtype=np.float32)
            if gate_softcap is not None:
                gc = np.float32(gate_softcap)
                g_lin = np.multiply(np.tanh(np.divide(gate, gc, dtype=np.float32), dtype=np.float32), gc, dtype=np.float32)
            else:
                g_lin = gate
            if up_softcap is not None:
                uc = np.float32(up_softcap)
                u_lin = np.multiply(np.tanh(np.divide(up, uc, dtype=np.float32), dtype=np.float32), uc, dtype=np.float32)
            else:
                u_lin = up
            act_f32 = np.multiply(np.multiply(g_lin, sig_g, dtype=np.float32), u_lin, dtype=np.float32)
            act_q = torch.from_numpy(act_f32).to(orig_dtype).to(torch.float32).numpy()
            dn = _slab_matvec(act_q, dn_np[e], n_slabs_dn, slab_tiles_dn, k_tiles_dn)
            dn_q = torch.from_numpy(dn).to(orig_dtype).to(torch.float32).numpy()
            slot_vecs.append(np.multiply(dn_q, wt, dtype=np.float32))
        out_np[t] = _tree_sum_slots(slot_vecs)

    return torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)


# ==============================================================================
# 2. Zero-Sync GPU Triton Kernels for Grouped Coset MoE
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _lower_bound_experts(
        sorted_exp_ptr,
        total_tokens,
        target,
        LOG2_CEIL: tl.constexpr,
    ):
        """Vectorized lower-bound search returning first index in `[0, total_tokens]` with `sorted_exp >= target`."""
        lo = tl.zeros_like(target)
        hi = lo + total_tokens
        for _ in tl.static_range(LOG2_CEIL):
            mid = (lo + hi) >> 1
            in_bounds = mid < total_tokens
            val = tl.load(sorted_exp_ptr + mid, mask=in_bounds, other=0)
            go_right = in_bounds & (val < target)
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_right, hi, mid)
        return lo

    @triton.jit
    def _moe_expert_offsets_kernel(
        sorted_experts_ptr,
        e_start_ptr,
        e_count_ptr,
        e_tile_off_ptr,
        num_tiles_ptr,
        TK,
        E,
        BLOCK_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
        LOG2_STEPS: tl.constexpr,
    ):
        """Compute exact per-expert `[start, count, tile_offset]` + total virtual tiles via binary search (0 CPU sync)."""
        e = tl.arange(0, BLOCK_E)
        mask = e < E

        st = _lower_bound_experts(sorted_experts_ptr, TK, e, LOG2_STEPS)
        en = _lower_bound_experts(sorted_experts_ptr, TK, e + 1, LOG2_STEPS)

        cnt = tl.where(mask, en - st, 0)
        n_t = tl.where(mask, (cnt + BLOCK_M - 1) // BLOCK_M, 0)
        t_end = tl.cumsum(n_t, axis=0)
        t_off = t_end - n_t
        total_tiles = tl.sum(n_t, axis=0)

        tl.store(e_start_ptr + e, st, mask=mask)
        tl.store(e_count_ptr + e, cnt, mask=mask)
        tl.store(e_tile_off_ptr + e, t_off, mask=mask)
        tl.store(num_tiles_ptr, total_tiles)

    @triton.jit
    def _moe_fill_tile_map_kernel(
        e_start_ptr,
        e_count_ptr,
        e_tile_off_ptr,
        tile_expert_ptr,
        tile_start_ptr,
        tile_len_ptr,
        BLOCK_M: tl.constexpr,
    ):
        """Populate `(tile_expert, tile_start, tile_len)` for every active expert tile on GPU."""
        e = tl.program_id(0)
        cnt = tl.load(e_count_ptr + e)
        if cnt <= 0:
            return
        st = tl.load(e_start_ptr + e)
        to = tl.load(e_tile_off_ptr + e)
        n_t = (cnt + BLOCK_M - 1) // BLOCK_M
        for j in range(n_t):
            idx = to + j
            t_st = st + j * BLOCK_M
            t_ln = tl.minimum(BLOCK_M, cnt - j * BLOCK_M)
            tl.store(tile_expert_ptr + idx, e)
            tl.store(tile_start_ptr + idx, t_st)
            tl.store(tile_len_ptr + idx, t_ln)

    @triton.jit
    def _grouped_moe_gemm_kernel(
        a_ptr,
        w_ptr,
        c_ptr,
        perm_ptr,
        tile_expert_ptr,
        tile_start_ptr,
        tile_len_ptr,
        num_tiles_ptr,
        N,
        K,
        N_SLABS,
        SLAB_TILES,
        TOP_K,
        stride_am,
        stride_ak,
        stride_we,
        stride_wn,
        stride_wk,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GATHER_A: tl.constexpr,
        SCATTER_C: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
    ):
        """
        Grouped canonical slab-folded GEMM (`BLOCK_M=16, BLOCK_N=64, BLOCK_K=64`, `AtomClass_0`).

        Every row inside every virtual expert tile executes the exact same `(K, N)` canonical
        slab plan and `tl.dot` + `_fadd_rn` reduction tree as standalone `batch_invariant_linear`,
        guaranteeing 0-bit invariance across `B`, co-passenger `M_e` shifts, and `H100 == B200`.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        num_tiles = tl.load(num_tiles_ptr)
        if pid_m >= num_tiles:
            return

        e = tl.load(tile_expert_ptr + pid_m).to(tl.int64)
        t_start = tl.load(tile_start_ptr + pid_m)
        t_len = tl.load(tile_len_ptr + pid_m)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < t_len
        p_idx = t_start + offs_m

        if GATHER_A:
            orig_idx = tl.load(perm_ptr + p_idx, mask=mask_m, other=0)
            row_a = orig_idx // TOP_K
        else:
            row_a = p_idx

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_bn = offs_n % N
        offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]

        w_base = w_ptr + e * stride_we
        k_tiles = tl.cdiv(K, BLOCK_K)
        ki_end0 = tl.minimum(SLAB_TILES, k_tiles)

        total_acc = _compute_slab_ldg(
            a_ptr, w_base, row_a, mask_m, offs_bn, offs_k,
            K, stride_am, stride_ak, stride_wk, stride_wn,
            0, ki_end0, BLOCK_M, BLOCK_N, BLOCK_K, 1, USE_IEEE_FP32,
        )
        for s in range(1, N_SLABS):
            ki_start = s * SLAB_TILES
            ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
            if ki_start < k_tiles:
                slab_acc = _compute_slab_ldg(
                    a_ptr, w_base, row_a, mask_m, offs_bn, offs_k,
                    K, stride_am, stride_ak, stride_wk, stride_wn,
                    ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, 1, USE_IEEE_FP32,
                )
                total_acc = _fadd_rn(total_acc, slab_acc)

        if SCATTER_C:  # noqa: SIM108 — Triton AST requires statement-level constexpr branch
            row_c = tl.load(perm_ptr + p_idx, mask=mask_m, other=0)
        else:
            row_c = p_idx

        c_ptrs = c_ptr + row_c[:, None].to(tl.int64) * stride_cm + offs_n[None, :].to(tl.int64) * stride_cn
        tl.store(c_ptrs, total_acc.to(c_ptr.dtype.element_ty), mask=mask_out)

    @triton.jit
    def _moe_swiglu_kernel(
        gu_ptr,
        act_ptr,
        TK,
        I_dim,
        gate_softcap,
        up_softcap,
        HAS_GATE_CAP: tl.constexpr,
        HAS_UP_CAP: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Cross-chip bit-exact `.rn` + `libdevice` SwiGLU (standard or softcapped)."""
        p = tl.program_id(0).to(tl.int64)
        bi = tl.program_id(1)
        offs = bi * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < I_dim

        base_gu = gu_ptr + p * (2 * I_dim)
        gate = tl.load(base_gu + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base_gu + I_dim + offs, mask=mask, other=0.0).to(tl.float32)

        ones = tl.full([BLOCK_I], 1.0, dtype=tl.float32)
        sig_g = _fdiv_rn(ones, _fadd_rn(ones, _exp_f32(-gate)))
        if HAS_GATE_CAP:
            g_cap_v = tl.full([BLOCK_I], 0.0, dtype=tl.float32) + gate_softcap
            g_lin = _fmul_rn(_tanh_f32(_fdiv_rn(gate, g_cap_v)), g_cap_v)
        else:
            g_lin = gate
        if HAS_UP_CAP:
            u_cap_v = tl.full([BLOCK_I], 0.0, dtype=tl.float32) + up_softcap
            u_lin = _fmul_rn(_tanh_f32(_fdiv_rn(up, u_cap_v)), u_cap_v)
        else:
            u_lin = up

        out = _fmul_rn(_fmul_rn(g_lin, sig_g), u_lin)
        tl.store(act_ptr + p * I_dim + offs, out.to(act_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _load_weighted_slot(
        tok_slot_base,
        tok_w_base,
        tok_e_base,
        slot_idx,
        D,
        E,
        mask_d,
        BLOCK_D: tl.constexpr,
    ):
        e_s = tl.load(tok_e_base + slot_idx)
        ok_s = (e_s >= 0) & (e_s < E)
        v_s = tl.load(tok_slot_base + slot_idx * D, mask=mask_d & ok_s, other=0.0).to(tl.float32)
        w_s = tl.full([BLOCK_D], 0.0, dtype=tl.float32) + tl.load(tok_w_base + slot_idx).to(tl.float32)
        return tl.where(ok_s, _fmul_rn(v_s, w_s), -0.0)

    @triton.jit
    def _canonical_moe_combine_kernel(
        slot_out_ptr,
        canon_weights_ptr,
        canon_experts_ptr,
        out_ptr,
        T,
        D,
        E,
        K_TOP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Zero-`atomicAdd` canonical `.rn` `k`-slot binary-tree combine.

        Expects `slot_out_ptr` in `[T, K_TOP, D]` already ordered by ascending `expert_id`
        per token. For `K_TOP <= 8`, evaluates an explicit balanced binary `.rn` tree over
        slots `0..K_TOP-1` (padded with `-0.0`); for `K_TOP > 8`, folds sequentially in `.rn`.
        """
        t = tl.program_id(0).to(tl.int64)
        bd = tl.program_id(1)
        offs_d = bd * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        tok_slot_base = slot_out_ptr + t * (K_TOP * D) + offs_d
        tok_w_base = canon_weights_ptr + t * K_TOP
        tok_e_base = canon_experts_ptr + t * K_TOP
        neg0 = tl.full([BLOCK_D], -0.0, dtype=tl.float32)

        if K_TOP == 1:
            acc = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 0, D, E, mask_d, BLOCK_D)
        elif K_TOP == 2:
            v0 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 0, D, E, mask_d, BLOCK_D)
            v1 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 1, D, E, mask_d, BLOCK_D)
            acc = _fadd_rn(v0, v1)
        elif K_TOP <= 4:
            v0 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 0, D, E, mask_d, BLOCK_D)
            v1 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 1, D, E, mask_d, BLOCK_D)
            v2 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 2, D, E, mask_d, BLOCK_D)
            v3 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 3, D, E, mask_d, BLOCK_D) if K_TOP == 4 else neg0
            acc = _fadd_rn(_fadd_rn(v0, v1), _fadd_rn(v2, v3))
        elif K_TOP <= 8:
            v0 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 0, D, E, mask_d, BLOCK_D)
            v1 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 1, D, E, mask_d, BLOCK_D)
            v2 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 2, D, E, mask_d, BLOCK_D)
            v3 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 3, D, E, mask_d, BLOCK_D)
            v4 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 4, D, E, mask_d, BLOCK_D)
            v5 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 5, D, E, mask_d, BLOCK_D) if K_TOP >= 6 else neg0
            v6 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 6, D, E, mask_d, BLOCK_D) if K_TOP >= 7 else neg0
            v7 = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, 7, D, E, mask_d, BLOCK_D) if K_TOP >= 8 else neg0
            acc = _fadd_rn(_fadd_rn(_fadd_rn(v0, v1), _fadd_rn(v2, v3)), _fadd_rn(_fadd_rn(v4, v5), _fadd_rn(v6, v7)))
        else:
            acc = neg0
            for s in tl.static_range(K_TOP):
                vs = _load_weighted_slot(tok_slot_base, tok_w_base, tok_e_base, s, D, E, mask_d, BLOCK_D)
                acc = _fadd_rn(acc, vs)

        tl.store(out_ptr + t * D + offs_d, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


def _bucket_log2_steps(tk: int) -> int:
    if tk <= 128:
        return 8
    if tk <= 2048:
        return 12
    if tk <= 32768:
        return 16
    return max(20, (tk - 1).bit_length() + 1)


def _autograd_canonical_grouped_moe_swiglu(
    x_2d: torch.Tensor,
    idx_2d: torch.Tensor,
    wts_2d: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    slots_presorted: bool = False,
) -> torch.Tensor:
    """
    Canonical differentiable grouped SwiGLU MoE path for `requires_grad=True`.

    Sorts flat `(tok, slot)` expert assignments once (`1` host sync via `bincount`),
    slices contiguous expert ranges, scatters back into `[T * k, D]`, and applies
    ascending-slot binary-tree combine.
    """
    orig_dtype = x_2d.dtype
    T, D = x_2d.shape
    k = idx_2d.shape[1]
    E, two_I, D_w = gate_up_weights.shape
    assert D_w == D and (two_I & 1) == 0, f"Bad gate_up_weights shape {tuple(gate_up_weights.shape)} for D={D}"
    I_dim = two_I >> 1
    assert down_weights.shape == (E, D, I_dim), f"Bad down_weights shape {tuple(down_weights.shape)}"

    if k > 1 and not slots_presorted:
        slot_order = torch.argsort(idx_2d, dim=-1, stable=True)
        canon_experts = torch.gather(idx_2d, 1, slot_order)
        canon_weights = torch.gather(wts_2d, 1, slot_order).to(torch.float32)
    else:
        canon_experts = idx_2d
        canon_weights = wts_2d.to(torch.float32)

    flat_exp = canon_experts.reshape(-1).to(torch.int64)
    safe_exp = torch.where((flat_exp >= 0) & (flat_exp < E), flat_exp, E)
    sorted_exp, perm = torch.sort(safe_exp, stable=True)
    counts = torch.bincount(sorted_exp, minlength=E + 1).tolist()
    n_valid = sum(counts[:E])
    if n_valid == 0:
        return x_2d * 0.0

    x_sorted = x_2d.index_select(0, perm[:n_valid] // k)
    slot_out_sorted = torch.zeros((T * k, D), device=x_2d.device, dtype=orig_dtype)
    off = 0
    for e in range(E):
        cnt = counts[e]
        if cnt == 0:
            continue
        x_e = x_sorted[off : off + cnt]
        gu_e = batch_invariant_linear(x_e, gate_up_weights[e]).to(torch.float32)
        gate = gu_e[:, :I_dim]
        up = gu_e[:, I_dim:]
        sig_g = torch.sigmoid(gate)
        g_lin = torch.tanh(gate / float(gate_softcap)) * float(gate_softcap) if gate_softcap is not None else gate
        u_lin = torch.tanh(up / float(up_softcap)) * float(up_softcap) if up_softcap is not None else up
        act_e = (g_lin * sig_g * u_lin).to(orig_dtype)
        slot_out_sorted[off : off + cnt] = batch_invariant_linear(act_e, down_weights[e])
        off += cnt

    slot_out = torch.empty((T * k, D), device=x_2d.device, dtype=orig_dtype)
    slot_out[perm] = slot_out_sorted
    slot_out_3d = slot_out.view(T, k, D).to(torch.float32)
    valid_mask = ((canon_experts >= 0) & (canon_experts < E)).unsqueeze(-1)
    weighted = torch.where(valid_mask, slot_out_3d * canon_weights.unsqueeze(-1), 0.0)

    if k <= 8:
        k_pad = _next_pow2(k, min_val=1)
        cur = [weighted[:, s, :] for s in range(k)]
        if len(cur) < k_pad:
            z = torch.zeros((T, D), device=x_2d.device, dtype=torch.float32)
            while len(cur) < k_pad:
                cur.append(z)
        while len(cur) > 1:
            cur = [cur[j] + cur[j + 1] for j in range(0, len(cur), 2)]
        acc = cur[0]
    else:
        acc = weighted.sum(dim=1)

    return acc.to(orig_dtype)


# ==============================================================================
# 3. Public Grouped Coset MoE API & HuggingFace Patcher
# ==============================================================================


def batch_invariant_grouped_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_indices: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    slots_presorted: bool = False,
) -> torch.Tensor:
    """
    Batch-, co-passenger-, slot-order-, and chip-invariant fused grouped SwiGLU MoE.

    Args:
        hidden_states: `[T, D]` or `[B, S, D]` activations (`bf16`, `fp16`, or `fp32`).
        top_k_indices: `[T, k]` or `[B, S, k]` integer expert indices in `[0, E-1]`.
        top_k_weights: `[T, k]` or `[B, S, k]` routing weights.
        gate_up_weights: `[E, 2*I, D]` concatenated `[gate; up]` expert weights.
        down_weights: `[E, D, I]` down-projection expert weights.
        gate_softcap: Optional softcap for the linear gate factor (e.g. `4.0` for `Inkling-2-Mini`).
        up_softcap: Optional softcap for the up projection (e.g. `25.0` for `Inkling-2-Mini`).

    Returns:
        Output tensor with the exact shape and dtype of `hidden_states`.
    """
    orig_shape = hidden_states.shape
    D = orig_shape[-1]
    x_2d = hidden_states.reshape(-1, D)
    T = x_2d.shape[0]
    k = top_k_indices.shape[-1]
    idx_2d = top_k_indices.reshape(T, k)
    wts_2d = top_k_weights.reshape(T, k)

    if T == 0:
        return hidden_states.clone()

    if torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or gate_up_weights.requires_grad
        or down_weights.requires_grad
        or top_k_weights.requires_grad
    ):
        out_2d = _autograd_canonical_grouped_moe_swiglu(
            x_2d, idx_2d, wts_2d, gate_up_weights, down_weights,
            gate_softcap=gate_softcap, up_softcap=up_softcap, slots_presorted=slots_presorted,
        )
        return out_2d.reshape(orig_shape)

    if (
        not x_2d.is_cuda
        or not HAS_TRITON
        or x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        out_2d = _cpu_canonical_grouped_moe_swiglu(
            x_2d, idx_2d, wts_2d, gate_up_weights, down_weights,
            gate_softcap=gate_softcap, up_softcap=up_softcap,
        )
        return out_2d.reshape(orig_shape)

    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if not gate_up_weights.is_contiguous():
        gate_up_weights = gate_up_weights.contiguous()
    if not down_weights.is_contiguous():
        down_weights = down_weights.contiguous()

    E, two_I, D_w = gate_up_weights.shape
    assert D_w == D and (two_I & 1) == 0, f"Bad gate_up_weights shape {tuple(gate_up_weights.shape)} for D={D}"
    I_dim = two_I >> 1
    assert down_weights.shape == (E, D, I_dim), f"Bad down_weights shape {tuple(down_weights.shape)}"

    dev = x_2d.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    capturing = _is_stream_capturing()
    stream_id = _get_raw_stream(dev_idx)
    use_ieee = x_2d.dtype is torch.float32

    # 1. Canonicalize router slots per token in ascending expert_id order
    if k > 1 and not slots_presorted:
        slot_order = torch.argsort(idx_2d, dim=-1, stable=True)
        canon_experts = torch.gather(idx_2d, 1, slot_order).to(torch.int32)
        canon_weights = torch.gather(wts_2d, 1, slot_order).to(torch.float32).contiguous()
    else:
        canon_experts = idx_2d.to(torch.int32).contiguous()
        canon_weights = wts_2d.to(torch.float32).contiguous()

    TK = T * k
    tk_sp = _int_spec(TK)

    # 2-3. Build virtual tile-to-expert map on GPU (zero CPU sync!)
    if T == 1 and slots_presorted:
        max_tiles = k
        perm, tile_start, tile_len, num_tiles = _get_t1_static_map(dev_idx, dev, k, capturing)
        tile_expert = canon_experts.reshape(k)
    else:
        sorted_experts, perm_i64 = torch.sort(canon_experts.reshape(-1), stable=True)
        perm = perm_i64.to(torch.int32)

        max_tiles = min(TK, E + (TK // _MOE_BLOCK_M))
        block_e = _next_pow2(E, min_val=16)
        log2_steps = _bucket_log2_steps(TK)

        e_start = torch.empty((E,), device=dev, dtype=torch.int32)
        e_count = torch.empty((E,), device=dev, dtype=torch.int32)
        e_tile_off = torch.empty((E,), device=dev, dtype=torch.int32)
        num_tiles = torch.empty((1,), device=dev, dtype=torch.int32)
        tile_expert = torch.empty((max_tiles,), device=dev, dtype=torch.int32)
        tile_start = torch.empty((max_tiles,), device=dev, dtype=torch.int32)
        tile_len = torch.empty((max_tiles,), device=dev, dtype=torch.int32)

        off_key = ("moe_off", dev_idx, E, block_e, log2_steps, tk_sp)
        off_args = (sorted_experts, e_start, e_count, e_tile_off, num_tiles, TK, E, _MOE_BLOCK_M, block_e, log2_steps)
        if not _try_fast_launch(_MOE_CK_CACHE, off_key, 1, 1, 1, stream_id, True, off_args):
            ck = _moe_expert_offsets_kernel[(1,)](
                sorted_experts, e_start, e_count, e_tile_off, num_tiles,
                TK, E, BLOCK_M=_MOE_BLOCK_M, BLOCK_E=block_e, LOG2_STEPS=log2_steps, num_warps=4,
            )
            _cache_fast_launcher(_MOE_CK_CACHE, off_key, ck, capturing)

        fill_key = ("moe_fill", dev_idx, _MOE_BLOCK_M)
        fill_args = (e_start, e_count, e_tile_off, tile_expert, tile_start, tile_len, _MOE_BLOCK_M)
        if not _try_fast_launch(_MOE_CK_CACHE, fill_key, E, 1, 1, stream_id, True, fill_args):
            ck = _moe_fill_tile_map_kernel[(E,)](
                e_start, e_count, e_tile_off, tile_expert, tile_start, tile_len,
                BLOCK_M=_MOE_BLOCK_M, num_warps=1,
            )
            _cache_fast_launcher(_MOE_CK_CACHE, fill_key, ck, capturing)

    # 4. Grouped coset gate_up GEMM (`[T, D] -> [TK, 2*I]` in sorted order)
    n_slabs_gu, slab_tiles_gu = _get_slab_plan(D, two_I)
    inter_gu = torch.empty((TK, two_I), device=dev, dtype=x_2d.dtype)
    ns_gemm = 2 if use_ieee else 3
    g_n_gu = (two_I + _MOE_BLOCK_N - 1) // _MOE_BLOCK_N
    gu_s0, gu_s1, gu_s2 = gate_up_weights.stride(0), gate_up_weights.stride(1), gate_up_weights.stride(2)
    k_sp = _int_spec(k)

    inputs_aligned = (
        (
            x_2d.data_ptr()
            | gate_up_weights.data_ptr()
            | down_weights.data_ptr()
            | canon_experts.data_ptr()
            | canon_weights.data_ptr()
        )
        & 15
    ) == 0

    gu_key = ("moe_gu", dev_idx, x_2d.dtype, two_I, D, n_slabs_gu, slab_tiles_gu, k_sp, use_ieee)
    gu_args = (
        x_2d, gate_up_weights, inter_gu, perm, tile_expert, tile_start, tile_len, num_tiles,
        two_I, D, n_slabs_gu, slab_tiles_gu, k,
        D, 1, gu_s0, gu_s1, gu_s2, two_I, 1,
        _MOE_BLOCK_M, _MOE_BLOCK_N, CANONICAL_BK, True, False, use_ieee,
    )
    if not _try_fast_launch(_MOE_CK_CACHE, gu_key, max_tiles, g_n_gu, 1, stream_id, inputs_aligned, gu_args):
        ck = _grouped_moe_gemm_kernel[(max_tiles, g_n_gu)](
            x_2d, gate_up_weights, inter_gu, perm, tile_expert, tile_start, tile_len, num_tiles,
            two_I, D, n_slabs_gu, slab_tiles_gu, k,
            D, 1, gu_s0, gu_s1, gu_s2, two_I, 1,
            BLOCK_M=_MOE_BLOCK_M, BLOCK_N=_MOE_BLOCK_N, BLOCK_K=CANONICAL_BK,
            GATHER_A=True, SCATTER_C=False, USE_IEEE_FP32=use_ieee,
            num_warps=4, num_stages=ns_gemm,
        )
        _cache_fast_launcher(_MOE_CK_CACHE, gu_key, ck, capturing, aligned=inputs_aligned)

    # 5. Canonical .rn SwiGLU (`[TK, 2*I] -> [TK, I]`)
    act_buf = torch.empty((TK, I_dim), device=dev, dtype=x_2d.dtype)
    has_g_cap = gate_softcap is not None
    has_u_cap = up_softcap is not None
    g_cap_f = float(gate_softcap) if has_g_cap else 1.0
    u_cap_f = float(up_softcap) if has_u_cap else 1.0
    block_i = 256
    g_i = (I_dim + block_i - 1) // block_i

    act_key = ("moe_act", dev_idx, x_2d.dtype, I_dim, tk_sp, has_g_cap, has_u_cap)
    act_args = (inter_gu, act_buf, TK, I_dim, g_cap_f, u_cap_f, has_g_cap, has_u_cap, block_i)
    if not _try_fast_launch(_MOE_CK_CACHE, act_key, TK, g_i, 1, stream_id, True, act_args):
        ck = _moe_swiglu_kernel[(TK, g_i)](
            inter_gu, act_buf, TK, I_dim, g_cap_f, u_cap_f,
            HAS_GATE_CAP=has_g_cap, HAS_UP_CAP=has_u_cap, BLOCK_I=block_i, num_warps=4,
        )
        _cache_fast_launcher(_MOE_CK_CACHE, act_key, ck, capturing)

    # 6. Grouped coset down_proj GEMM (`[TK, I] -> [T, k, D]` scattered directly to canonical (tok, slot) order)
    n_slabs_dn, slab_tiles_dn = _get_slab_plan(I_dim, D)
    slot_out = torch.empty((TK, D), device=dev, dtype=x_2d.dtype)
    g_n_dn = (D + _MOE_BLOCK_N - 1) // _MOE_BLOCK_N
    dn_s0, dn_s1, dn_s2 = down_weights.stride(0), down_weights.stride(1), down_weights.stride(2)

    dn_key = ("moe_dn", dev_idx, x_2d.dtype, D, I_dim, n_slabs_dn, slab_tiles_dn, k_sp, use_ieee)
    dn_args = (
        act_buf, down_weights, slot_out, perm, tile_expert, tile_start, tile_len, num_tiles,
        D, I_dim, n_slabs_dn, slab_tiles_dn, k,
        I_dim, 1, dn_s0, dn_s1, dn_s2, D, 1,
        _MOE_BLOCK_M, _MOE_BLOCK_N, CANONICAL_BK, False, True, use_ieee,
    )
    if not _try_fast_launch(_MOE_CK_CACHE, dn_key, max_tiles, g_n_dn, 1, stream_id, inputs_aligned, dn_args):
        ck = _grouped_moe_gemm_kernel[(max_tiles, g_n_dn)](
            act_buf, down_weights, slot_out, perm, tile_expert, tile_start, tile_len, num_tiles,
            D, I_dim, n_slabs_dn, slab_tiles_dn, k,
            I_dim, 1, dn_s0, dn_s1, dn_s2, D, 1,
            BLOCK_M=_MOE_BLOCK_M, BLOCK_N=_MOE_BLOCK_N, BLOCK_K=CANONICAL_BK,
            GATHER_A=False, SCATTER_C=True, USE_IEEE_FP32=use_ieee,
            num_warps=4, num_stages=ns_gemm,
        )
        _cache_fast_launcher(_MOE_CK_CACHE, dn_key, ck, capturing, aligned=inputs_aligned)

    # 7. Zero-atomicAdd canonical .rn k-slot binary-tree combine (`[T, k, D] -> [T, D]`)
    out_2d = torch.empty((T, D), device=dev, dtype=x_2d.dtype)
    block_d = 256
    g_d = (D + block_d - 1) // block_d
    t_sp = _int_spec(T)

    comb_key = ("moe_comb", dev_idx, x_2d.dtype, D, E, k, t_sp)
    comb_args = (slot_out, canon_weights, canon_experts, out_2d, T, D, E, k, block_d)
    if not _try_fast_launch(_MOE_CK_CACHE, comb_key, T, g_d, 1, stream_id, inputs_aligned, comb_args):
        ck = _canonical_moe_combine_kernel[(T, g_d)](
            slot_out, canon_weights, canon_experts, out_2d,
            T, D, E, K_TOP=k, BLOCK_D=block_d, num_warps=4,
        )
        _cache_fast_launcher(_MOE_CK_CACHE, comb_key, ck, capturing, aligned=inputs_aligned)

    return out_2d.reshape(orig_shape)


_MOE_FIO_ATTRS: tuple[str, ...] = (
    "_fio_orig_forward",
    "_fio_expert_cache",
    "_fio_moe_patched",
    "_fio_router_patched",
    "_fio_slots_presorted",
    "_fio_softcaps",
    "_fio_moe_meta",
)


def _extract_softcaps(mod: nn.Module) -> tuple[float | None, float | None]:
    act_fn = getattr(mod, "act_fn", None)
    if act_fn is None:
        return None, None
    g_sc = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
    u_sc = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
    return (float(g_sc) if g_sc is not None else None, float(u_sc) if u_sc is not None else None)


def _canonical_topk_router_forward(self: nn.Module, hidden_states: torch.Tensor):
    """
    Canonicalized router forward for `Inkling2LoopTopKRouter` / `Inkling2TopKRouter`.

    Uses `batch_invariant_linear` (+ `batch_invariant_softmax` when `score_fn` is softmax),
    breaks tied scores deterministically toward lowest `expert_id` via `argsort(-vals, stable=True)`,
    and sorts selected `top_k` indices in ascending `expert_id` order BEFORE gathering scores and
    normalizing `weights / (weights.sum(-1, keepdim=True) + 1e-20)`.
    """
    hidden_f32 = hidden_states.float()
    flat = hidden_f32.reshape(-1, self.hidden_dim)
    logits = batch_invariant_linear(flat, self.weight, getattr(self, "bias", None))
    if (
        self.score_fn is F.softmax
        or isinstance(self.score_fn, nn.Softmax)
        or getattr(self.score_fn, "__name__", "") == "softmax"
    ):
        scores = batch_invariant_softmax(logits, dim=-1)
    else:
        scores = self.score_fn(logits)
    vals = scores + self.e_score_correction_bias
    indices = torch.argsort(-vals, dim=-1, stable=True)[:, : self.top_k].sort(dim=-1).values
    weights = scores.gather(1, indices)
    denom = weights.sum(dim=-1, keepdim=True) + 1e-20
    weights = weights / denom
    return logits, weights * self.routed_scaling_factor, indices


def _fused_3d_experts_forward(
    self_mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    g_sc, u_sc = self_mod._fio_softcaps
    return batch_invariant_grouped_moe_swiglu(
        hidden_states,
        top_k_index,
        top_k_weights,
        self_mod.gate_up_proj,
        self_mod.down_proj,
        gate_softcap=g_sc,
        up_softcap=u_sc,
        slots_presorted=bool(getattr(self_mod, "_fio_slots_presorted", False)),
    )


def _patch_3d_experts_module(mod: nn.Module) -> bool:
    if getattr(mod, "_fio_moe_patched", False):
        return False
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor) and gu.ndim == 3 and dn.ndim == 3):
        return False

    if not gu.is_contiguous():
        gu.data = gu.data.contiguous()
    if not dn.is_contiguous():
        dn.data = dn.data.contiguous()

    mod._fio_softcaps = _extract_softcaps(mod)  # type: ignore[attr-defined]
    if not hasattr(mod, "_fio_orig_forward"):
        mod._fio_orig_forward = mod.forward  # type: ignore[attr-defined]
    mod.forward = types.MethodType(_fused_3d_experts_forward, mod)  # type: ignore[method-assign]
    mod._fio_moe_patched = True  # type: ignore[attr-defined]
    return True


def _extract_expert_triples(experts: nn.ModuleList) -> tuple[tuple[nn.Module, nn.Module, nn.Module], ...] | None:
    if len(experts) == 0:
        return None
    e0 = experts[0]
    for g_a, u_a, d_a in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
        if hasattr(e0, g_a) and hasattr(e0, u_a) and hasattr(e0, d_a):
            return tuple((getattr(e, g_a), getattr(e, u_a), getattr(e, d_a)) for e in experts)
    return None


def _stack_expert_triples(
    triples: tuple[tuple[nn.Module, nn.Module, nn.Module], ...], *, detach: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    E = len(triples)
    w0 = triples[0][0].weight
    I_dim, D = w0.shape
    gu = torch.empty((E, 2 * I_dim, D), dtype=w0.dtype, device=w0.device)
    dn = torch.empty((E, D, I_dim), dtype=w0.dtype, device=w0.device)
    with torch.set_grad_enabled(not detach and torch.is_grad_enabled()):
        for idx, (gm, um, dm) in enumerate(triples):
            gu[idx, :I_dim] = gm.weight.detach() if detach else gm.weight
            gu[idx, I_dim:] = um.weight.detach() if detach else um.weight
            dn[idx] = dm.weight.detach() if detach else dm.weight
    return gu, dn


def _stack_modulelist_experts(
    experts: nn.ModuleList, *, detach: bool = True
) -> tuple[torch.Tensor, torch.Tensor] | None:
    triples = _extract_expert_triples(experts)
    return None if triples is None else _stack_expert_triples(triples, detach=detach)


def _expert_triples_sig(triples: tuple[tuple[nn.Module, nn.Module, nn.Module], ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(
        (
            gm.weight.data_ptr(), gm.weight._version,
            um.weight.data_ptr(), um.weight._version,
            dm.weight.data_ptr(), dm.weight._version,
        )
        for gm, um, dm in triples
    )


def _get_cached_ml_experts(self_mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(self_mod, "_fio_expert_cache", None)
    triples = cache[0] if cache is not None else _extract_expert_triples(self_mod.experts)
    assert triples is not None
    if torch.is_grad_enabled() and any(
        gm.weight.requires_grad or um.weight.requires_grad or dm.weight.requires_grad for gm, um, dm in triples
    ):
        return _stack_expert_triples(triples, detach=False)
    cur_sig = _expert_triples_sig(triples)
    if cache is not None and cache[1] == cur_sig:
        return cache[2]
    stacked = _stack_expert_triples(triples, detach=True)
    if not (stacked[0].is_cuda and _is_stream_capturing()):
        self_mod.__dict__["_fio_expert_cache"] = (triples, cur_sig, stacked)
    return stacked


def _fused_ml_moe_forward(self_mod: nn.Module, hidden_states: torch.Tensor):
    top_k, norm_topk, returns_tensor = self_mod._fio_moe_meta
    orig_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, orig_shape[-1])
    if isinstance(self_mod.gate, nn.Linear):
        router_logits = batch_invariant_linear(flat, self_mod.gate.weight, self_mod.gate.bias)
    else:
        router_logits = self_mod.gate(flat)
    if isinstance(router_logits, tuple):
        _, routing_weights, selected_experts = router_logits
        out_logits = router_logits[0]
        presorted = bool(getattr(self_mod.gate, "_fio_router_patched", False))
    else:
        out_logits = router_logits
        probs = batch_invariant_softmax(router_logits.float(), dim=-1)
        selected_experts = torch.argsort(-probs, dim=-1, stable=True)[:, :top_k].sort(dim=-1).values
        routing_weights = probs.gather(1, selected_experts)
        if norm_topk:
            routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-20)
        presorted = True

    gu_weights, dn_weights = _get_cached_ml_experts(self_mod)
    y = batch_invariant_grouped_moe_swiglu(
        flat,
        selected_experts,
        routing_weights,
        gu_weights,
        dn_weights,
        slots_presorted=presorted,
    )
    shared = getattr(self_mod, "shared_expert", None)
    if shared is not None:
        sh_out = shared(flat)
        shared_gate = getattr(self_mod, "shared_expert_gate", None)
        if shared_gate is not None:
            sh_gate_logits = (
                batch_invariant_linear(flat, shared_gate.weight, shared_gate.bias)
                if isinstance(shared_gate, nn.Linear)
                else shared_gate(flat)
            )
            sh_out = torch.sigmoid(sh_gate_logits) * sh_out
        y = (y.float() + sh_out.float()).to(hidden_states.dtype)
    y = y.reshape(orig_shape)
    return y if returns_tensor else (y, out_logits)


def patch_hf_moe_modules(model: nn.Module) -> dict[str, int]:
    """
    Patch HuggingFace MoE modules in-place to use `batch_invariant_grouped_moe_swiglu`.

    Supports:
      - 3D-weight `Experts` modules (`Inkling2LoopExperts`, `Inkling2Experts`, etc.)
      - `Inkling2LoopTopKRouter` / `Inkling2TopKRouter` (canonicalizes `topk` slot order)
      - `nn.ModuleList` SwiGLU MoE blocks (stacks `[E, 2*I, D]` and `[E, D, I]` weights into
        `_fio_expert_cache` keyed by parameter `(data_ptr, _version)`).

    Idempotent: calling `patch_hf_moe_modules(model)` multiple times is safe.
    """
    patched_experts = 0
    patched_routers = 0
    patched_modulelist_blocks = 0

    for mod in model.modules():
        cls_name = type(mod).__name__

        # 1. Canonicalize topk routers that use `sorted=False` + `e_score_correction_bias`
        if (
            not getattr(mod, "_fio_router_patched", False)
            and hasattr(mod, "e_score_correction_bias")
            and hasattr(mod, "routed_scaling_factor")
            and hasattr(mod, "score_fn")
            and hasattr(mod, "weight")
            and hasattr(mod, "top_k")
        ):
            if not hasattr(mod, "_fio_orig_forward"):
                mod._fio_orig_forward = mod.forward  # type: ignore[attr-defined]
            mod.forward = types.MethodType(_canonical_topk_router_forward, mod)  # type: ignore[method-assign]
            mod._fio_router_patched = True  # type: ignore[attr-defined]
            patched_routers += 1
            continue

        # 2. 3D-weight Experts modules (Inkling2LoopExperts, Inkling2Experts, etc.)
        if _patch_3d_experts_module(mod):
            patched_experts += 1
            continue

        # 3. Generic ModuleList MoE blocks (Mixtral / Qwen2Moe / Qwen3Moe / etc.)
        if (
            not getattr(mod, "_fio_moe_patched", False)
            and "moe" in cls_name.lower()
            and isinstance(getattr(mod, "experts", None), nn.ModuleList)
            and hasattr(mod, "gate")
        ):
            triples = _extract_expert_triples(mod.experts)
            if triples is None:
                continue
            stacked = _stack_expert_triples(triples, detach=True)
            mod.__dict__["_fio_expert_cache"] = (triples, _expert_triples_sig(triples), stacked)

            top_k = int(getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 2)))
            norm_topk = bool(getattr(mod, "norm_topk_prob", False))
            ret_ann = str(getattr(mod.forward, "__annotations__", {}).get("return", ""))
            returns_tensor = "tuple" not in ret_ann.lower()
            mod._fio_moe_meta = (top_k, norm_topk, returns_tensor)  # type: ignore[attr-defined]
            if not hasattr(mod, "_fio_orig_forward"):
                mod._fio_orig_forward = mod.forward  # type: ignore[attr-defined]
            mod.forward = types.MethodType(_fused_ml_moe_forward, mod)  # type: ignore[method-assign]
            mod._fio_moe_patched = True  # type: ignore[attr-defined]
            patched_modulelist_blocks += 1

    # Mark 3D Experts whose sibling router was canonicalized so they skip redundant slot re-sorting
    for mod in model.modules():
        gate = getattr(mod, "gate", None)
        exps = getattr(mod, "experts", None)
        if getattr(gate, "_fio_router_patched", False) and getattr(exps, "_fio_moe_patched", False):
            exps._fio_slots_presorted = True  # type: ignore[attr-defined]

    return {
        "patched_experts": patched_experts,
        "patched_routers": patched_routers,
        "patched_modulelist_blocks": patched_modulelist_blocks,
    }


def unpatch_hf_moe_modules(model: nn.Module) -> int:
    """Restore original `.forward` methods and clean up `_fio_*` MoE attributes on `model`."""
    unpatched = 0
    for mod in model.modules():
        if getattr(mod, "_fio_moe_patched", False) or getattr(mod, "_fio_router_patched", False):
            if hasattr(mod, "_fio_orig_forward"):
                mod.forward = mod._fio_orig_forward  # type: ignore[method-assign]
                unpatched += 1
            for attr in _MOE_FIO_ATTRS:
                if attr in mod.__dict__:
                    del mod.__dict__[attr]
    return unpatched


__all__ = [
    "batch_invariant_grouped_moe_swiglu",
    "patch_hf_moe_modules",
    "unpatch_hf_moe_modules",
]
