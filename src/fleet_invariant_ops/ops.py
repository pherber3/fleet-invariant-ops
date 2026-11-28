"""
Core Architecture-Agnostic Batch- & Fleet-Invariant Operators (`ops.py`).

Unifies:
  1. Hardware-independent, batch-independent `canonical_slab_plan(K, N)` (`f(K, N)` only).
  2. Import-time silicon MMA atom partitioner (`discover_silicon_atom_cosets`) paired with
     F2 reduction-schedule coset filtering (`filter_v5_configs`).
  3. Zero-spill GPU kernels across Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`),
     Blackwell Datacenter (`sm_100a`), and Blackwell Workstation (`sm_120`):
       - Persistent Warp-Specialized Host-TMA `SlabFold-SK1` (`N_SLABS == 1`)
       - Blackwell `sm_100a` Continuous-TMA `tcgen05.mma` `SlabFold` CUDA extension
         (`csrc/tcgen05_continuous_slabfold.cu`, lazy-compiled via `nvcc` when available)
       - Hopper `sm_90` Single-Loop Continuous `WS=False` TMA `SlabFold`
       - 2-Stage Pure-TMA Split-K (`N_SLABS >= 2`, low tile occupancy, L2-resident)
       - Single-Launch GPU-Fenced L2-Semaphore `SplitKSerial` (Small-B / `sm < 90`)
       - Zero-Loss Vectorized Butterfly Reductions (`log_softmax`, `mean`, `rms_norm`)
  4. 100% Drop-In `thinking-machines-lab/batch_invariant_ops` `torch.library` API
     (`set_batch_invariant_mode`, `enable_batch_invariant_mode`,
     `disable_batch_invariant_mode`, `is_batch_invariant_mode_enabled`) with an exact
     non-recursive row-independent CPU fallback so unit tests run cleanly without CUDA.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import math
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch

from .verify.f2_flag_algebra import (
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
    check_schedule_equivalence,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]
    HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
    HAS_HOST_TMA = True
except Exception:
    TensorDescriptor = None  # type: ignore[assignment]
    HAS_HOST_TMA = False


CANONICAL_BK: int = 64


# ==============================================================================
# 1. Hardware-Independent, Batch-Independent Canonical Slab Plan & F2 Filter
# ==============================================================================

def canonical_slab_plan(K: int, N: int, block_k: int = CANONICAL_BK) -> tuple[int, int]:
    """
    Compute `(n_slabs, slab_tiles)` strictly from `(K, N)` — never from `M` (batch size)
    and never from `num_sms`, ensuring bit-exact cross-chip (`H100 == B200`) identity.

    First-principles occupancy formula:
      `n_tiles_32 = cdiv(N, 32)`; `target = pow2_ceil(cdiv(128, n_tiles_32))` capped at `16`.
    """
    k_tiles = (K + block_k - 1) // block_k
    if k_tiles <= 1:
        return 1, 1
    n_tiles_32 = max(1, (N + 31) // 32)
    raw_target = (128 + n_tiles_32 - 1) // n_tiles_32
    target = 1
    while target < raw_target and target < 16:
        target <<= 1
    target = min(target, k_tiles)
    slab_tiles = (k_tiles + target - 1) // target
    n_slabs = (k_tiles + slab_tiles - 1) // slab_tiles
    return n_slabs, slab_tiles


def build_coset_schedule(
    block_k: int,
    split_k: int,
    n_slabs_cap: int,
    k_bits_total: int = 12,
    atom_tag: str = "Atom_Silicon",
) -> tuple[TypedReductionSchedule, str]:
    """Model a canonical slab-folded reduction schedule in `f2_flag_algebra`."""
    d_bk = block_k.bit_length() - 1
    if n_slabs_cap <= 1:
        if split_k != 1:
            d_cta = split_k.bit_length() - 1
            d_iter = max(d_bk, k_bits_total - d_cta)
            hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": d_cta, "Iter_K": d_iter}
            d_tot = d_cta + d_iter
            L_red = tuple(1 << (d_iter + i) for i in range(d_cta)) + tuple(1 << i for i in range(d_iter))
            lay = LinearLayout(hw_dims, 0, d_tot, (0,) * d_tot, L_red)
            sched = TypedReductionSchedule(
                lay,
                [
                    ReductionStage("Comb", tuple(1 << (d_cta + i) for i in range(d_bk))),
                    ReductionStage("Comb", tuple(1 << (d_cta + i) for i in range(d_bk, d_iter))),
                    ReductionStage("Comb", tuple(1 << i for i in range(d_cta))),
                ],
                name=f"v5_n1_bk{block_k}_sk{split_k}",
            )
            return sched, atom_tag
        hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": k_bits_total}
        lay = LinearLayout(
            hw_dims, 0, k_bits_total, (0,) * k_bits_total, tuple(1 << i for i in range(k_bits_total))
        )
        sched = TypedReductionSchedule(
            lay,
            [
                ReductionStage("Comb", tuple(1 << i for i in range(d_bk))),
                ReductionStage("Comb", tuple(1 << i for i in range(d_bk, k_bits_total))),
            ],
            name=f"v5_n1_bk{block_k}_sk1",
        )
        return sched, atom_tag

    d_slabs = min(n_slabs_cap.bit_length() - 1, max(1, k_bits_total - d_bk))
    d_slab_inner = k_bits_total - d_slabs
    d_cta = split_k.bit_length() - 1
    if d_bk > d_slab_inner or split_k > n_slabs_cap:
        hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": k_bits_total}
        lay = LinearLayout(
            hw_dims, 0, k_bits_total, (0,) * k_bits_total, tuple(1 << i for i in range(k_bits_total))
        )
        return (
            TypedReductionSchedule(
                lay, [ReductionStage("Comb", tuple(1 << i for i in range(k_bits_total)))], name="invalid"
            ),
            atom_tag,
        )

    d_cta_eff = min(d_cta, d_slabs)
    d_iter_slab = d_slabs - d_cta_eff
    hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": d_cta_eff, "Iter_K": d_slab_inner + d_iter_slab}
    L_out = (0,) * k_bits_total
    L_red = [0] * k_bits_total
    iter_lo = d_cta_eff
    for i in range(d_slab_inner):
        L_red[iter_lo + i] = 1 << i
    slab_basis: list[int] = []
    for j in range(d_iter_slab):
        L_red[iter_lo + d_slab_inner + j] = 1 << (d_slab_inner + j)
        slab_basis.append(1 << (iter_lo + d_slab_inner + j))
    for j in range(d_cta_eff):
        L_red[j] = 1 << (d_slab_inner + d_iter_slab + j)
        slab_basis.append(1 << j)
    lay = LinearLayout(hw_dims, 0, k_bits_total, L_out, tuple(L_red))
    stages = [ReductionStage("Comb", tuple(1 << (iter_lo + i) for i in range(d_bk)))]
    if d_slab_inner > d_bk:
        stages.append(ReductionStage("Comb", tuple(1 << (iter_lo + i) for i in range(d_bk, d_slab_inner))))
    stages.append(ReductionStage("Comb", tuple(slab_basis)))
    return TypedReductionSchedule(lay, stages, name=f"v5_n{n_slabs_cap}_bk{block_k}_sk{split_k}"), atom_tag


def filter_v5_configs(
    raw_configs: Sequence[Any],
    n_slabs_cap: int,
    allowed_atom_class: Optional[str] = None,
    atom_class_by_key: Optional[dict[tuple[int, int, int, int, bool], str]] = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Filter candidate kernel configs by silicon MMA atom class and F2 schedule equivalence."""
    ref_atom = allowed_atom_class or "Atom_Default"
    ref_sched, _ = build_coset_schedule(CANONICAL_BK, 1, n_slabs_cap=n_slabs_cap, atom_tag=ref_atom)
    accepted: list[Any] = []
    rejected: list[dict[str, Any]] = []
    t0 = time.perf_counter_ns()
    for cfg in raw_configs:
        kw = cfg.kwargs if hasattr(cfg, "kwargs") else cfg
        bm = int(kw["BLOCK_M"])
        bn = int(kw["BLOCK_N"])
        bk = int(kw["BLOCK_K"])
        sk = int(kw.get("SPLIT_K", 1))
        nw = int(getattr(cfg, "num_warps", kw.get("num_warps", 4)))
        use_tma = bool(kw.get("USE_TMA", False))
        cand_atom = ref_atom
        if atom_class_by_key is not None:
            cand_atom = atom_class_by_key.get(
                (bm, bn, bk, nw, use_tma), f"UNPROBED_{bm}_{bn}_{bk}_{nw}_{use_tma}"
            )
        cand_sched, _ = build_coset_schedule(bk, sk, n_slabs_cap=n_slabs_cap, atom_tag=cand_atom)
        atom_ok = (allowed_atom_class is None) or (cand_atom == allowed_atom_class)
        sched_ok = check_schedule_equivalence(ref_sched, cand_sched)
        if atom_ok and sched_ok:
            accepted.append(cfg)
        else:
            rejected.append({
                "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "SPLIT_K": sk,
                "num_warps": nw, "USE_TMA": use_tma,
                "reason": "atom_mismatch" if not atom_ok else "f2_schedule_mismatch",
            })
    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    return accepted, {
        "n_slabs_cap": n_slabs_cap,
        "total_candidates": len(raw_configs),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejected_samples": rejected[:6],
        "total_filter_time_us": round(dt_us, 2),
        "us_per_config": round(dt_us / max(1, len(raw_configs)), 3),
    }


filter_coset_configs = filter_v5_configs


def make_adversarial_probe_tensors(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic adversarial BF16 tensors sensitive to MMA atom truncation/order."""
    gen = torch.Generator(device="cpu").manual_seed(20261128)
    a16 = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 2.0
    b64 = torch.randn((64, 256), generator=gen, dtype=torch.float32) * 2.0
    pattern_a = torch.tensor(
        [1024.0, -1024.0, 1.0, -0.5, -0.0, 1e-5, -1e-5, 2.0**-7] * 8, dtype=torch.float32
    )
    pattern_b = torch.tensor([1.0, 1.0, 1.0, 1.0, -0.0, 1.0, -1.0, 1.5] * 8, dtype=torch.float32)
    a16[0] = pattern_a
    a16[1] = -pattern_a
    a16[2, :16] = torch.tensor(
        [1024.0, 1.0, -1024.0, -0.5, 512.0, -512.0, 0.125, -0.125] * 2, dtype=torch.float32
    )
    a16[3] = torch.full((64,), -0.0, dtype=torch.float32)
    b64[:, 0] = pattern_b
    b64[:, 1] = pattern_b.flip(0)
    b64[:, 2] = torch.full((64,), -0.0, dtype=torch.float32)
    return (
        a16.repeat(16, 1).to(torch.bfloat16).to(device).contiguous(),
        b64.to(torch.bfloat16).to(device).contiguous(),
    )


# ==============================================================================
# 2. Exact Row-Independent CPU Reference Fallbacks (Non-Recursive under aten IMPL)
# ==============================================================================

def _cpu_canonical_gemm(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    b_transposed: bool,
    bias: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Strictly row-independent canonical slab-folded GEMM on CPU using NumPy FP32 so it
    NEVER re-enters `aten::mm` / `aten::addmm` / `aten::linear` and is 100% bit-invariant
    across all batch sizes `M`.
    """
    orig_dtype = a.dtype
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    n_slabs, slab_tiles = canonical_slab_plan(K, N, CANONICAL_BK)
    k_tiles = (K + CANONICAL_BK - 1) // CANONICAL_BK

    a_np = a.detach().to(torch.float32).contiguous().numpy()
    b_np = (
        b_raw.detach().to(torch.float32).contiguous().numpy().T
        if b_transposed
        else b_raw.detach().to(torch.float32).contiguous().numpy()
    )
    bias_np = bias.detach().to(torch.float32).contiguous().numpy() if bias is not None else None
    out_np = np.empty((M, N), dtype=np.float32)

    for m in range(M):
        row_a = a_np[m]
        total = np.full((N,), -0.0, dtype=np.float32)
        for s in range(n_slabs):
            ki0 = s * slab_tiles
            ki1 = min(ki0 + slab_tiles, k_tiles)
            if ki0 >= k_tiles:
                break
            slab = np.full((N,), -0.0, dtype=np.float32)
            for ki in range(ki0, ki1):
                k0 = ki * CANONICAL_BK
                k1 = min(k0 + CANONICAL_BK, K)
                # Explicit K-tile reduction per row `m` (zero cross-row vectorization)
                tile_dot = np.sum(row_a[k0:k1, None] * b_np[k0:k1, :], axis=0, dtype=np.float32)
                slab = np.add(slab, tile_dot, dtype=np.float32)
            total = np.add(total, slab, dtype=np.float32)
        if alpha != 1.0:
            total = np.multiply(total, np.float32(alpha), dtype=np.float32)
        if bias_np is not None:
            b_row = bias_np[m] if bias_np.ndim == 2 and bias_np.shape[0] == M else (
                bias_np[0] if bias_np.ndim == 2 else bias_np
            )
            if beta != 1.0:
                b_row = np.multiply(b_row, np.float32(beta), dtype=np.float32)
            total = np.add(total, b_row, dtype=np.float32)
        out_np[m] = total

    return torch.from_numpy(out_np).to(dtype=orig_dtype, device=a.device)


def _cpu_canonical_log_softmax(x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical chunked log_softmax on CPU (non-recursive)."""
    x_np = x_2d.detach().to(torch.float32).contiguous().numpy()
    B, V = x_np.shape
    out_np = np.empty((B, V), dtype=np.float32)
    chunk = 16384
    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            m = np.max(row)
            l = np.sum(np.exp(row - m), dtype=np.float32)
            lse = np.float32(m + np.log(l))
        else:
            m_acc = np.float32(-np.inf)
            l_acc = np.float32(0.0)
            for c0 in range(0, V, chunk):
                sl = row[c0:min(c0 + chunk, V)]
                m_c = np.max(sl)
                l_c = np.sum(np.exp(sl - m_c), dtype=np.float32)
                if c0 == 0:
                    m_acc, l_acc = m_c, l_c
                else:
                    m_new = np.maximum(m_acc, m_c)
                    l_acc = np.float32(
                        l_acc * np.exp(m_acc - m_new) + l_c * np.exp(m_c - m_new)
                    )
                    m_acc = m_new
            lse = np.float32(m_acc + np.log(l_acc))
        out_np[r] = row - lse
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=x_2d.device)


def _cpu_canonical_mean(x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Strictly row-independent canonical chunked mean on CPU (non-recursive)."""
    x_np = x_2d.detach().to(torch.float32).contiguous().numpy()
    B, V = x_np.shape
    out_np = np.empty((B,), dtype=np.float32)
    chunk = 16384
    for r in range(B):
        row = x_np[r]
        if V <= 32768:
            s = np.sum(row, dtype=np.float32)
        else:
            s = np.float32(-0.0)
            for c0 in range(0, V, chunk):
                s = np.float32(s + np.sum(row[c0:min(c0 + chunk, V)], dtype=np.float32))
        out_np[r] = np.float32(s / np.float32(V))
    return torch.from_numpy(out_np).to(dtype=out_dtype, device=x_2d.device)


def _cpu_canonical_rmsnorm(
    x_2d: torch.Tensor, weight: Optional[torch.Tensor], eps: float
) -> torch.Tensor:
    """Strictly row-independent canonical RMSNorm on CPU (non-recursive)."""
    x_np = x_2d.detach().to(torch.float32).contiguous().numpy()
    w_np = weight.detach().to(torch.float32).contiguous().numpy() if weight is not None else None
    B, D = x_np.shape
    out_np = np.empty((B, D), dtype=np.float32)
    for r in range(B):
        row = x_np[r]
        sq_sum = np.sum(row * row, dtype=np.float32)
        inv_rms = np.float32(1.0 / math.sqrt(float(sq_sum) / D + eps))
        y = row * inv_rms
        if w_np is not None:
            y = y * w_np
        out_np[r] = y
    return torch.from_numpy(out_np).to(dtype=x_2d.dtype, device=x_2d.device)


# ==============================================================================
# 3. Triton GPU Kernels (v5.1 + v5.2 Zero-Spill TMA, SplitKSerial & Reductions)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _fadd_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", args=[a, b],
            dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _fmul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", args=[a, b],
            dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _gpu_fence_dep(x):
        return tl.inline_asm_elementwise(
            "fence.acq_rel.gpu; mov.b32 $0, $1;", "=r,r", args=[x],
            dtype=tl.int32, is_pure=False, pack=1,
        )

    @triton.jit
    def _atom_probe_dot_kernel(
        a_ptr, b_ptr, c_ptr,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        acc = tl.dot(a, b, tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32))
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)

    @triton.jit
    def _atom_probe_host_tma_kernel(
        a_desc, b_desc, c_ptr, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        a = a_desc.load([0, 0])
        b = b_desc.load([0, 0])
        acc = tl.dot(a, b, tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32))
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)

    @triton.jit
    def _persistent_tma_slabfold_kernel(
        a_desc, b_desc, c_desc, bias_ptr,
        M, N, K,
        N_SLABS: tl.constexpr,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        FLATTEN: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        EPILOGUE_SUBTILE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        start_pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=FLATTEN):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m

            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            if N_SLABS == 1:
                acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for ki in tl.range(0, k_tiles, warp_specialize=WARP_SPECIALIZE):
                    offs_k = ki * BLOCK_K
                    a = a_desc.load([offs_am, offs_k])
                    if B_TRANSPOSED:
                        b = b_desc.load([offs_bn, offs_k])
                        acc = tl.dot(a, b.T, acc)
                    else:
                        b = b_desc.load([offs_k, offs_bn])
                        acc = tl.dot(a, b, acc)
            else:
                acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                for s in range(0, N_SLABS):
                    ki_start = s * SLAB_TILES
                    ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                    slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
                    for ki in tl.range(ki_start, ki_end, warp_specialize=WARP_SPECIALIZE):
                        offs_k = ki * BLOCK_K
                        a = a_desc.load([offs_am, offs_k])
                        if B_TRANSPOSED:
                            b = b_desc.load([offs_bn, offs_k])
                            slab_acc = tl.dot(a, b.T, slab_acc)
                        else:
                            b = b_desc.load([offs_k, offs_bn])
                            slab_acc = tl.dot(a, b, slab_acc)
                    acc = _fadd_rn(acc, slab_acc)

            if HAS_BIAS:
                offs_n = offs_bn + tl.arange(0, BLOCK_N)
                bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, bias[None, :])

            if EPILOGUE_SUBTILE:
                acc_r = tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2))
                acc_r = tl.permute(acc_r, (0, 2, 1))
                acc0, acc1 = tl.split(acc_r)
                c_desc.store([offs_am, offs_bn], acc0.to(tl.bfloat16))
                c_desc.store([offs_am, offs_bn + BLOCK_N // 2], acc1.to(tl.bfloat16))
            else:
                c_desc.store([offs_am, offs_bn], acc.to(tl.bfloat16))

    @triton.jit
    def _cont_tma_ws0_kernel(
        a_desc, b_desc, c_desc, bias_ptr,
        M, N, K,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        start_pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_tiles = num_pid_m * num_pid_n
        num_pid_in_group = GROUP_M * num_pid_n

        for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=False):
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % num_pid_in_group) // group_size_m
            offs_am = pid_m * BLOCK_M
            offs_bn = pid_n * BLOCK_N

            acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
            slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
            for ki in tl.range(0, k_tiles, warp_specialize=False):
                offs_k = ki * BLOCK_K
                a = a_desc.load([offs_am, offs_k])
                if B_TRANSPOSED:
                    b = b_desc.load([offs_bn, offs_k])
                    slab_acc = tl.dot(a, b.T, slab_acc)
                else:
                    b = b_desc.load([offs_k, offs_bn])
                    slab_acc = tl.dot(a, b, slab_acc)
                if ((ki + 1) % SLAB_TILES == 0) or (ki == k_tiles - 1):
                    acc = _fadd_rn(acc, slab_acc)
                    slab_acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)

            if HAS_BIAS:
                offs_n = offs_bn + tl.arange(0, BLOCK_N)
                bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
                acc = _fadd_rn(acc, bias[None, :])
            c_desc.store([offs_am, offs_bn], acc.to(tl.bfloat16))

    @triton.jit
    def _tma_splitk_stage1_kernel(
        a_desc, b_desc, ws_desc,
        M, M_pad, N, K,
        SLAB_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        s = tl.program_id(1)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_mn % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        offs_am = pid_m * BLOCK_M
        offs_bn = pid_n * BLOCK_N
        ki_start = s * SLAB_TILES
        ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)

        acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for ki in tl.range(ki_start, ki_end, warp_specialize=WARP_SPECIALIZE):
            offs_k = ki * BLOCK_K
            a = a_desc.load([offs_am, offs_k])
            if B_TRANSPOSED:
                b = b_desc.load([offs_bn, offs_k])
                acc = tl.dot(a, b.T, acc)
            else:
                b = b_desc.load([offs_k, offs_bn])
                acc = tl.dot(a, b, acc)
        ws_desc.store([s * M_pad + offs_am, offs_bn], acc)

    @triton.jit
    def _tma_splitk_stage2_reduce_kernel(
        ws_ptr, bias_ptr, c_ptr,
        M, M_pad, N,
        N_SLABS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        total_mn = M * N
        mask = offs < total_mn
        row = offs // N
        col = offs - row * N
        ws_off = row * N + col
        slab_stride = M_pad * N

        acc = tl.load(ws_ptr + ws_off, mask=mask, other=-0.0)
        for s in range(1, N_SLABS):
            acc = _fadd_rn(acc, tl.load(ws_ptr + s * slab_stride + ws_off, mask=mask, other=-0.0))
        if HAS_BIAS:
            b = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
            acc = _fadd_rn(acc, b)
        tl.store(c_ptr + offs, acc.to(c_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _compute_slab_ldg(
        a_ptr, b_ptr,
        offs_am, offs_bn, offs_k,
        K, stride_am, stride_ak, stride_bk, stride_bn,
        ki_start, ki_end,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        EVICT_B: tl.constexpr,
    ):
        full_k_tiles = K // BLOCK_K
        ki_full_end = tl.minimum(ki_end, full_k_tiles)
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + (ki_start * BLOCK_K + offs_k[None, :]) * stride_ak
        b_ptrs = b_ptr + (ki_start * BLOCK_K + offs_k[:, None]) * stride_bk + offs_bn[None, :] * stride_bn

        acc = tl.full((BLOCK_M, BLOCK_N), -0.0, dtype=tl.float32)
        for _ in range(ki_start, ki_full_end):
            a = tl.load(a_ptrs)
            if EVICT_B:
                b = tl.load(b_ptrs, eviction_policy="evict_first")
            else:
                b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        if ki_end > full_k_tiles:
            if ki_start <= full_k_tiles:
                k_rem = K - full_k_tiles * BLOCK_K
                if k_rem > 0:
                    k_mask = offs_k < k_rem
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                    acc = tl.dot(a, b, acc)
        return acc

    @triton.jit
    def _splitk_serial_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr, ws_ptr, sem_ptr,
        M, N, K,
        N_SLABS, SLAB_TILES,
        M_bucket, N_bucket, K_bucket, N_SLABS_KEY,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        stride_ws_s, stride_ws_m, stride_ws_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVICT_B: tl.constexpr,
        B_K_CONTIG: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_mn % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_am = offs_m % M
        offs_bn = offs_n % N
        offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        if not B_K_CONTIG:
            if N % BLOCK_N == 0:
                offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_N), BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_out = mask_m[:, None] & mask_n[None, :]
        k_tiles = tl.cdiv(K, BLOCK_K)

        if SPLIT_K == 1:
            ki_end0 = tl.minimum(SLAB_TILES, k_tiles)
            total_acc = _compute_slab_ldg(
                a_ptr, b_ptr, offs_am, offs_bn, offs_k,
                K, stride_am, stride_ak, stride_bk, stride_bn,
                0, ki_end0, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B,
            )
            for s in range(1, N_SLABS):
                ki_start = s * SLAB_TILES
                ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                if ki_start < k_tiles:
                    slab_acc = _compute_slab_ldg(
                        a_ptr, b_ptr, offs_am, offs_bn, offs_k,
                        K, stride_am, stride_ak, stride_bk, stride_bn,
                        ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B,
                    )
                    total_acc = _fadd_rn(total_acc, slab_acc)
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                total_acc = _fadd_rn(total_acc, bias[None, :])
            tl.store(
                c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                total_acc.to(c_ptr.dtype.element_ty), mask=mask_out,
            )
        else:
            slabs_per_cta = tl.cdiv(N_SLABS, SPLIT_K)
            s_start = pid_k * slabs_per_cta
            s_end = tl.minimum(s_start + slabs_per_cta, N_SLABS)
            for s in range(s_start, s_end):
                ki_start = s * SLAB_TILES
                ki_end = tl.minimum(ki_start + SLAB_TILES, k_tiles)
                if ki_start < k_tiles:
                    slab_acc = _compute_slab_ldg(
                        a_ptr, b_ptr, offs_am, offs_bn, offs_k,
                        K, stride_am, stride_ak, stride_bk, stride_bn,
                        ki_start, ki_end, BLOCK_M, BLOCK_N, BLOCK_K, EVICT_B,
                    )
                    ws_ptrs = ws_ptr + s * stride_ws_s + offs_m[:, None] * stride_ws_m + offs_n[None, :] * stride_ws_n
                    tl.store(ws_ptrs, slab_acc, mask=mask_out, cache_modifier=".cg")

            tl.debug_barrier()
            tile_id = _gpu_fence_dep(pid_m * num_pid_n + pid_n)
            old_count = tl.atomic_add(sem_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
            tl.debug_barrier()

            if old_count == SPLIT_K - 1:
                tl.atomic_xchg(sem_ptr + tile_id, 0, sem="release", scope="gpu")
                s0 = _gpu_fence_dep(0)
                ws0 = ws_ptr + s0 * stride_ws_s + offs_m[:, None] * stride_ws_m + offs_n[None, :] * stride_ws_n
                total_acc = tl.load(ws0, mask=mask_out, other=-0.0, cache_modifier=".cg")
                for s in range(1, N_SLABS):
                    ws_ptrs = ws_ptr + (s + s0) * stride_ws_s + offs_m[:, None] * stride_ws_m + offs_n[None, :] * stride_ws_n
                    ps = tl.load(ws_ptrs, mask=mask_out, other=-0.0, cache_modifier=".cg")
                    total_acc = _fadd_rn(total_acc, ps)
                if HAS_BIAS:
                    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                    total_acc = _fadd_rn(total_acc, bias[None, :])
                tl.store(
                    c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                    total_acc.to(c_ptr.dtype.element_ty), mask=mask_out,
                )

    @triton.jit
    def _lsm_single_pass_kernel(x_ptr, out_ptr, stride_xm, stride_om, n_cols, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=0)
        l = tl.sum(tl.where(mask, tl.exp(x - m), -0.0), axis=0)
        lse = m + tl.log(l)
        tl.store(out_ptr + row * stride_om + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_chunk_stats_kernel(
        x_ptr, m_buf_ptr, l_buf_ptr, stride_xm, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr, CHUNKS_PER_CTA: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        row_base = x_ptr + row * stride_xm
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_base + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
                m_c = tl.max(x, axis=0)
                l_c = tl.sum(tl.where(mask, tl.exp(x - m_c), -0.0), axis=0)
                idx = row * N_CHUNKS + c
                tl.store(m_buf_ptr + idx, m_c)
                tl.store(l_buf_ptr + idx, l_c)

    @triton.jit
    def _lsm_merge_write_kernel(
        x_ptr, m_buf_ptr, l_buf_ptr, out_ptr, stride_xm, stride_om, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr, CHUNKS_PER_CTA: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        m_acc = tl.load(m_buf_ptr + row * N_CHUNKS + 0)
        l_acc = tl.load(l_buf_ptr + row * N_CHUNKS + 0)
        for c in range(1, N_CHUNKS):
            m_c = tl.load(m_buf_ptr + row * N_CHUNKS + c)
            l_c = tl.load(l_buf_ptr + row * N_CHUNKS + c)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(_fmul_rn(l_acc, tl.exp(m_acc - m_new)), _fmul_rn(l_c, tl.exp(m_c - m_new)))
            m_acc = m_new
        lse = m_acc + tl.log(l_acc)
        row_in = x_ptr + row * stride_xm
        row_out = out_ptr + row * stride_om
        start_c = blk * CHUNKS_PER_CTA
        for dc in range(CHUNKS_PER_CTA):
            c = start_c + dc
            if c < N_CHUNKS:
                offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(row_out + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _lsm_single_cta_kernel(
        x_ptr, out_ptr, stride_xm, stride_om, n_cols,
        N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * stride_xm
        row_out = out_ptr + row * stride_om
        offs0 = tl.arange(0, CHUNK_SIZE)
        mask0 = offs0 < n_cols
        x0 = tl.load(row_in + offs0, mask=mask0, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
        m_acc = tl.max(x0, axis=0)
        l_acc = tl.sum(tl.where(mask0, tl.exp(x0 - m_acc), -0.0), axis=0)
        for c in range(1, N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(tl.float32)
            m_c = tl.max(x, axis=0)
            l_c = tl.sum(tl.where(mask, tl.exp(x - m_c), -0.0), axis=0)
            m_new = tl.maximum(m_acc, m_c)
            l_acc = _fadd_rn(_fmul_rn(l_acc, tl.exp(m_acc - m_new)), _fmul_rn(l_c, tl.exp(m_c - m_new)))
            m_acc = m_new
        lse = m_acc + tl.log(l_acc)
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(row_out + offs, (x - lse).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mean_single_pass_kernel(x_ptr, out_ptr, stride_xm, n_cols, BLOCK_V: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        s = tl.sum(tl.where(mask, x, -0.0), axis=0)
        tl.store(out_ptr + row, (s / n_cols).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _mean_chunked_kernel(x_ptr, out_ptr, stride_xm, n_cols, N_CHUNKS: tl.constexpr, CHUNK_SIZE: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        row_in = x_ptr + row * stride_xm
        acc = tl.full((), -0.0, dtype=tl.float32)
        for c in range(N_CHUNKS):
            offs = c * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)
            mask = offs < n_cols
            x = tl.load(row_in + offs, mask=mask, other=-0.0).to(tl.float32)
            acc = _fadd_rn(acc, tl.sum(tl.where(mask, x, -0.0), axis=0))
        tl.store(out_ptr + row, (acc / n_cols).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _rmsnorm_single_pass_kernel(
        x_ptr, w_ptr, out_ptr, stride_xm, stride_om, n_cols, eps,
        BLOCK_V: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=-0.0).to(tl.float32)
        sq_sum = tl.sum(tl.where(mask, x * x, -0.0), axis=0)
        inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
        y = x * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(out_ptr + row * stride_om + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 4. Silicon Atom Partitioner, Blackwell tcgen05 Loader & Unified Dispatch
# ==============================================================================

_ATOM_CACHE: dict[str, dict[str, Any]] = {}
_DEV_INFO_CACHE: dict[torch.device, tuple[int, int]] = {}
_WS_BUF: dict[torch.device, torch.Tensor] = {}
_SEM_BUF: dict[torch.device, torch.Tensor] = {}
_TMA_2STG_WS: dict[torch.device, torch.Tensor] = {}
_TUNED_SPLITK: dict[int, Any] = {}
_TUNED_LDG_SK1 = None
_TMA_BEST_CACHE: dict[tuple[int, int, int, int, bool, bool], tuple[int, int, int, int, bool, bool]] = {}
_TMA_2STG_BEST: dict[tuple[int, int, int, int, bool, bool], tuple[int, int, int, int, bool]] = {}
_LARGE_NARROW_BEST: dict[tuple[int, int, int, int, bool, bool], tuple[str, Any]] = {}
_INIT_META: dict[str, Any] = {}
_TCGEN05_LIB: Optional[ctypes.CDLL] = None
_TCGEN05_META: dict[str, Any] = {"available": False}


def _get_dev_meta(device: torch.device) -> tuple[int, int]:
    info = _DEV_INFO_CACHE.get(device)
    if info is None:
        props = torch.cuda.get_device_properties(device)
        info = (props.major * 10 + props.minor, int(props.multi_processor_count))
        _DEV_INFO_CACHE[device] = info
    return info


def discover_silicon_atom_cosets(
    device: torch.device | str = "cuda", force_reprobe: bool = False
) -> dict[str, Any]:
    """Probe active GPU silicon to partition LDG & Host-TMA MMA tiles into exact bit-equivalent atom classes."""
    if not HAS_TRITON or not torch.cuda.is_available() or str(device) == "cpu":
        return {
            "device": "cpu_fallback",
            "probe_time_ms": 0.0,
            "num_probed_configs": 0,
            "num_atom_classes": 1,
            "dominant_atom_class": "CPU_REF_ATOM",
            "atom_class_by_key": {},
            "class_members": {"CPU_REF_ATOM": []},
        }

    dev = torch.device(device)
    props = torch.cuda.get_device_properties(dev)
    cc_key = f"{props.name}_sm{props.major}{props.minor}"
    if not force_reprobe and cc_key in _ATOM_CACHE:
        return _ATOM_CACHE[cc_key]

    if hasattr(triton, "set_allocator"):
        triton.set_allocator(lambda sz, al, st: torch.empty(sz, device=dev, dtype=torch.int8))

    a_full, b_full = make_adversarial_probe_tensors(dev)
    sm_num = props.major * 10 + props.minor
    use_host_tma = (sm_num >= 90) and HAS_HOST_TMA

    probe_specs: list[tuple[int, int, int, int, bool]] = [
        (16, 16, 64, 4, False),
        (16, 32, 64, 4, False),
        (16, 64, 64, 4, False),
        (16, 128, 64, 4, False),
        (32, 32, 64, 4, False),
        (32, 64, 64, 4, False),
        (32, 128, 64, 4, False),
        (64, 64, 64, 4, False),
        (64, 128, 64, 4, False),
        (64, 128, 64, 8, False),
        (128, 64, 64, 4, False),
        (128, 128, 64, 8, False),
        (128, 256, 64, 8, False),
        (256, 128, 64, 8, False),
    ]
    if use_host_tma:
        probe_specs.extend([
            (64, 64, 64, 4, True),
            (64, 128, 64, 4, True),
            (64, 128, 64, 8, True),
            (64, 256, 64, 8, True),
            (128, 64, 64, 4, True),
            (128, 64, 64, 8, True),
            (256, 64, 64, 8, True),
            (128, 128, 64, 4, True),
            (128, 128, 64, 8, True),
            (128, 256, 64, 4, True),
            (128, 256, 64, 8, True),
            (256, 128, 64, 8, True),
        ])

    c_scratch = torch.empty((256, 256), device=dev, dtype=torch.float32)
    compiled_ok: list[tuple[int, int, int, int, bool]] = []
    for bm, bn, bk, nw, tma_f in probe_specs:
        c_out = c_scratch[:bm, :bn]
        try:
            if tma_f:
                ad = TensorDescriptor.from_tensor(a_full, [bm, bk])
                bd = TensorDescriptor.from_tensor(b_full, [bk, bn])
                _atom_probe_host_tma_kernel[(1,)](
                    ad, bd, c_out, c_out.stride(0), c_out.stride(1),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
                )
            else:
                _atom_probe_dot_kernel[(1,)](
                    a_full[:bm], b_full[:, :bn], c_out,
                    a_full.stride(0), a_full.stride(1), b_full.stride(0), b_full.stride(1),
                    c_out.stride(0), c_out.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
                )
            torch.cuda.synchronize(dev)
            compiled_ok.append((bm, bn, bk, nw, tma_f))
        except Exception:
            continue

    pre_descs = [
        (TensorDescriptor.from_tensor(a_full, [bm, bk]), TensorDescriptor.from_tensor(b_full, [bk, bn]))
        if tma_f
        else None
        for bm, bn, bk, nw, tma_f in compiled_ok
    ]

    slices_gpu = torch.empty((len(compiled_ok), 16, 16), device=dev, dtype=torch.float32)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for idx, (bm, bn, bk, nw, tma_f) in enumerate(compiled_ok):
        c_out = c_scratch[:bm, :bn]
        if tma_f:
            ad, bd = pre_descs[idx]  # type: ignore[misc]
            _atom_probe_host_tma_kernel[(1,)](
                ad, bd, c_out, c_out.stride(0), c_out.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
            )
        else:
            _atom_probe_dot_kernel[(1,)](
                a_full[:bm], b_full[:, :bn], c_out,
                a_full.stride(0), a_full.stride(1), b_full.stride(0), b_full.stride(1),
                c_out.stride(0), c_out.stride(1), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw,
            )
        slices_gpu[idx].copy_(c_out[:16, :16])
    slices_cpu = slices_gpu.view(torch.uint32).cpu().numpy()

    sig_to_class: dict[str, str] = {}
    atom_class_by_key: dict[tuple[int, int, int, int, bool], str] = {}
    class_members: dict[str, list[str]] = {}
    for idx, (bm, bn, bk, nw, tma_f) in enumerate(compiled_ok):
        sig = hashlib.sha256(slices_cpu[idx].tobytes()).hexdigest()[:12]
        if sig not in sig_to_class:
            cls_name = f"AtomClass_{len(sig_to_class)}_{sig}"
            sig_to_class[sig] = cls_name
            class_members[cls_name] = []
        cls_name = sig_to_class[sig]
        atom_class_by_key[(bm, bn, bk, nw, tma_f)] = cls_name
        class_members[cls_name].append(f"BM{bm}_BN{bn}_BK{bk}_W{nw}_{'TMA' if tma_f else 'LDG'}")
    probe_ms = (time.perf_counter() - t0) * 1e3

    dominant = atom_class_by_key.get(
        (128, 256, 64, 8, True) if use_host_tma else (128, 128, 64, 8, False),
        max(class_members.keys(), key=lambda k: len(class_members[k])),
    )
    res = {
        "device": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "has_host_tma": use_host_tma,
        "probe_time_ms": round(probe_ms, 3),
        "num_probed_configs": len(compiled_ok),
        "num_atom_classes": len(class_members),
        "dominant_atom_class": dominant,
        "atom_class_by_key": atom_class_by_key,
        "class_members": class_members,
    }
    _ATOM_CACHE[cc_key] = res
    return res


def _load_tcgen05_extension(sm_num: int) -> dict[str, Any]:
    """Lazily compile & load `csrc/tcgen05_continuous_slabfold.cu` on Blackwell `sm_100a`."""
    global _TCGEN05_LIB, _TCGEN05_META
    if _TCGEN05_META.get("checked", False):
        return _TCGEN05_META
    _TCGEN05_META = {"checked": True, "available": False}
    if sm_num != 100:
        _TCGEN05_META["reason"] = f"sm_{sm_num} != sm_100"
        return _TCGEN05_META

    cu_src = Path(__file__).resolve().parent / "csrc" / "tcgen05_continuous_slabfold.cu"
    nvcc = shutil.which("nvcc")
    if not cu_src.exists() or nvcc is None:
        _TCGEN05_META["reason"] = f"missing csrc={cu_src.exists()} or nvcc={nvcc is not None}"
        return _TCGEN05_META

    so_path = Path(tempfile.gettempdir()) / "libfleet_tcgen05_slabfold.so"
    cmd = [
        nvcc, "-O3", "-std=c++17", "-arch=sm_100a",
        "--ptxas-options=-v", "--shared", "-Xcompiler", "-fPIC",
        str(cu_src), "-o", str(so_path), "-lcuda",
    ]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    if pr.returncode != 0:
        _TCGEN05_META["error"] = pr.stderr[:1200]
        return _TCGEN05_META

    lib = ctypes.CDLL(str(so_path))
    lib.tcgen05_slabfold_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.tcgen05_slabfold_bf16.restype = ctypes.c_int
    _TCGEN05_LIB = lib

    spill_lines = [l.strip() for l in pr.stderr.splitlines() if "spill" in l or "Used " in l]
    zero_spills = all(
        "0 bytes spill stores, 0 bytes spill loads" in l
        for l in pr.stderr.splitlines()
        if "spill stores" in l
    )
    _TCGEN05_META = {
        "checked": True,
        "available": True,
        "so_path": str(so_path),
        "all_zero_spills": zero_spills,
        "ptxas_summary": spill_lines[:24],
    }
    return _TCGEN05_META


def _install_safe_autotune_guard() -> None:
    if not HAS_TRITON:
        return
    import triton.runtime.autotuner as _at
    if getattr(_at.Autotuner, "_fleet_safe_wrapped", False):
        return
    _orig = _at.Autotuner._bench

    def _safe(self, *args, **kwargs):
        try:
            return _orig(self, *args, **kwargs)
        except RuntimeError as exc:
            s = str(exc)
            if any(k in s for k in ("PassManager", "out of resource", "OutOfResources", "PTXAS")):
                return [float("inf"), float("inf"), float("inf")]
            raise

    _at.Autotuner._bench = _safe
    _at.Autotuner._fleet_safe_wrapped = True


def init_fleet_invariant_ops(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Initialize silicon atom coset partitioner, F2-filtered autotuners, and optional `sm_100a` extension."""
    global _TUNED_LDG_SK1, _INIT_META
    if not HAS_TRITON or not torch.cuda.is_available() or str(device) == "cpu":
        return {"silicon_probe": discover_silicon_atom_cosets("cpu"), "tcgen05_extension": {"available": False}}
    if _TUNED_LDG_SK1 is not None and _INIT_META:
        return _INIT_META

    _install_safe_autotune_guard()
    probe = discover_silicon_atom_cosets(device)
    dom_atom = probe["dominant_atom_class"]
    atom_map = probe["atom_class_by_key"]
    sm_num, _ = _get_dev_meta(torch.device(device))

    ldg_raw = [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 4, "EVICT_B": 1}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 8, "EVICT_B": 0}, num_warps=8, num_stages=3),
    ]
    ldg_valid, ldg_meta = filter_v5_configs(
        ldg_raw, n_slabs_cap=1, allowed_atom_class=dom_atom, atom_class_by_key=atom_map
    )
    _TUNED_LDG_SK1 = triton.autotune(
        configs=ldg_valid,
        key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS"],
    )(_splitk_serial_kernel)

    sk_metas: dict[str, Any] = {}
    for cap in (2, 4, 8, 16):
        raw_sk = [
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 2, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
        ]
        if cap >= 4:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
            ])
        if cap >= 8:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 8, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=4),
            ])
        if cap >= 16:
            raw_sk.extend([
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "GROUP_M": 1, "EVICT_B": 1}, num_warps=4, num_stages=3),
            ])
        valid_sk, sk_meta = filter_v5_configs(
            raw_sk, n_slabs_cap=cap, allowed_atom_class=dom_atom, atom_class_by_key=atom_map
        )
        _TUNED_SPLITK[cap] = triton.autotune(
            configs=valid_sk,
            key=["M_bucket", "N_bucket", "K_bucket", "N_SLABS_KEY", "B_K_CONTIG", "HAS_BIAS"],
        )(_splitk_serial_kernel)
        sk_metas[f"cap_{cap}"] = sk_meta

    _INIT_META = {
        "silicon_probe": {k: v for k, v in probe.items() if k != "atom_class_by_key"},
        "ldg_filter": ldg_meta,
        "splitk_filters": sk_metas,
        "tcgen05_extension": _load_tcgen05_extension(sm_num),
    }
    return _INIT_META


def _m_bucket(M: int) -> int:
    for b in (16, 64, 256, 512, 1024, 2048):
        if M <= b:
            return b
    return 4096


def _get_ws_and_sem(
    device: torch.device, n_slabs: int, M: int, N: int, max_tiles: int
) -> tuple[torch.Tensor, torch.Tensor]:
    need_ws = n_slabs * M * N
    ws = _WS_BUF.get(device)
    if ws is None or ws.numel() < need_ws:
        ws = torch.empty((max(need_ws, 16 * 512 * 4096),), device=device, dtype=torch.float32)
        _WS_BUF[device] = ws
    sem = _SEM_BUF.get(device)
    if sem is None or sem.numel() < max_tiles:
        sem = torch.zeros((max(max_tiles, 65536),), device=device, dtype=torch.int32)
        _SEM_BUF[device] = sem
    return ws[:need_ws].view(n_slabs, M, N), sem


def _get_2stg_ws(device: torch.device, need_elems: int) -> torch.Tensor:
    buf = _TMA_2STG_WS.get(device)
    if buf is None or buf.numel() < need_elems:
        buf = torch.empty((max(need_elems, 4 * 1024 * 1024),), device=device, dtype=torch.float32)
        _TMA_2STG_WS[device] = buf
    return buf[:need_elems]


def _call_tcgen05(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    c: torch.Tensor,
    bias: Optional[torch.Tensor],
    n_slabs: int,
    slab_tiles: int,
    num_sms: int,
    mode: int,
    b_transposed: bool,
) -> None:
    assert _TCGEN05_LIB is not None
    stream = torch.cuda.current_stream(a.device).cuda_stream
    rc = _TCGEN05_LIB.tcgen05_slabfold_bf16(
        a.data_ptr(), b_raw.data_ptr(), c.data_ptr(),
        bias.data_ptr() if bias is not None else 0,
        a.shape[0], c.shape[1], a.shape[1],
        n_slabs, slab_tiles, num_sms,
        mode, int(b_transposed), int(bias is not None), stream,
    )
    if rc != 0:
        raise RuntimeError(f"tcgen05_slabfold_bf16 failed rc={rc}")


def _run_tma_n1(
    a: torch.Tensor, b_raw: torch.Tensor, c: torch.Tensor, bias: Optional[torch.Tensor],
    slab_tiles: int, b_transposed: bool, num_sms: int, sm_num: int,
) -> None:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    has_bias = bias is not None
    key = (_m_bucket(M), N, K, 1, b_transposed, has_bias)
    best = _TMA_BEST_CACHE.get(key)

    if best is None:
        cands: list[tuple[int, int, int, int, bool, bool]] = [
            (128, 256, 8, 3, True, True),
            (128, 256, 8, 4, True, True),
            (128, 128, 8, 4, True, False),
            (256, 128, 8, 3, True, False),
            (64, 128, 4, 4, True, False),
            (128, 64, 4, 4, False, False),
        ]
        if sm_num >= 100:
            cands.insert(0, (128, 256, 4, 4, True, True))
            cands.insert(1, (128, 128, 4, 4, True, False))
            cands.insert(2, (128, 256, 4, 3, True, True))
        dev_name = torch.cuda.get_device_properties(a.device).name
        probe = _ATOM_CACHE.get(f"{dev_name}_sm{sm_num // 10}{sm_num % 10}")
        dom = probe["dominant_atom_class"] if probe else None
        amap = probe["atom_class_by_key"] if probe else {}

        best_ms = float("inf")
        best_cfg = (128, 256, 4 if sm_num >= 100 else 8, 4 if sm_num >= 100 else 3, True, True)
        for bm, bn, nw, ns, ws_f, epi in cands:
            if dom is not None and amap.get((bm, bn, CANONICAL_BK, nw, True)) != dom:
                continue
            if N < bn and bn > 64:
                continue
            try:
                ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
                bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
                cd = TensorDescriptor.from_tensor(c, [bm, bn // 2] if epi else [bm, bn])
                grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
                for _ in range(3):
                    _persistent_tma_slabfold_kernel[grid](
                        ad, bd, cd, bias if bias is not None else c, M, N, K,
                        N_SLABS=1, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                        GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f, WARP_SPECIALIZE=ws_f,
                        EPILOGUE_SUBTILE=epi, B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                        num_warps=nw, num_stages=ns,
                    )
                torch.cuda.synchronize(a.device)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(6):
                    _persistent_tma_slabfold_kernel[grid](
                        ad, bd, cd, bias if bias is not None else c, M, N, K,
                        N_SLABS=1, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                        GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f, WARP_SPECIALIZE=ws_f,
                        EPILOGUE_SUBTILE=epi, B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                        num_warps=nw, num_stages=ns,
                    )
                e1.record()
                torch.cuda.synchronize(a.device)
                ms = e0.elapsed_time(e1) / 6.0
                if ms < best_ms:
                    best_ms = ms
                    best_cfg = (bm, bn, nw, ns, ws_f, epi)
            except Exception:
                continue
        _TMA_BEST_CACHE[key] = best_cfg
        best = best_cfg

    bm, bn, nw, ns, ws_f, epi = best
    ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
    bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
    cd = TensorDescriptor.from_tensor(c, [bm, bn // 2] if epi else [bm, bn])
    grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
    _persistent_tma_slabfold_kernel[grid](
        ad, bd, cd, bias if bias is not None else c, M, N, K,
        N_SLABS=1, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
        GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f, WARP_SPECIALIZE=ws_f,
        EPILOGUE_SUBTILE=epi, B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
        num_warps=nw, num_stages=ns,
    )


def _run_2stg_tma_splitk(
    a: torch.Tensor, b_raw: torch.Tensor, c: torch.Tensor, bias: Optional[torch.Tensor],
    n_slabs: int, slab_tiles: int, b_transposed: bool, sm_num: int,
) -> None:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    has_bias = bias is not None
    key = (_m_bucket(M), N, K, n_slabs, b_transposed, has_bias)
    best = _TMA_2STG_BEST.get(key)

    def _exec(bm: int, bn: int, nw: int, ns: int, ws_f: bool) -> None:
        m_pad = ((M + bm - 1) // bm) * bm
        ws = _get_2stg_ws(a.device, n_slabs * m_pad * N)
        ws_2d = ws.view(n_slabs * m_pad, N)
        ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
        bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
        wsd = TensorDescriptor.from_tensor(ws_2d, [bm, bn])
        g1 = (((M + bm - 1) // bm) * ((N + bn - 1) // bn), n_slabs)
        _tma_splitk_stage1_kernel[g1](
            ad, bd, wsd, M, m_pad, N, K,
            SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
            GROUP_M=8, WARP_SPECIALIZE=ws_f, B_TRANSPOSED=b_transposed,
            num_warps=nw, num_stages=ns,
        )
        g2 = ((M * N + 1023) // 1024,)
        _tma_splitk_stage2_reduce_kernel[g2](
            ws, bias if bias is not None else c, c,
            M, m_pad, N, N_SLABS=n_slabs, BLOCK_E=1024, HAS_BIAS=has_bias, num_warps=8,
        )

    if best is None:
        dev_name = torch.cuda.get_device_properties(a.device).name
        probe = _ATOM_CACHE.get(f"{dev_name}_sm{sm_num // 10}{sm_num % 10}")
        dom = probe["dominant_atom_class"] if probe else None
        amap = probe["atom_class_by_key"] if probe else {}
        cands: list[tuple[int, int, int, int, bool]] = [
            (128, 128, 8, 4, True),
            (128, 128, 8, 4, False),
            (128, 64, 4, 4, False),
            (64, 128, 4, 4, False),
            (64, 128, 8, 4, False),
            (128, 256, 8, 3, True),
        ]
        if sm_num >= 100:
            cands.insert(0, (128, 128, 4, 4, True))
        best_ms = float("inf")
        best_cfg = (128, 64, 4, 4, False)
        for bm, bn, nw, ns, ws_f in cands:
            if dom is not None and amap.get((bm, bn, CANONICAL_BK, nw, True)) != dom:
                continue
            if N < bn and bn > 64:
                continue
            try:
                for _ in range(3):
                    _exec(bm, bn, nw, ns, ws_f)
                torch.cuda.synchronize(a.device)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(6):
                    _exec(bm, bn, nw, ns, ws_f)
                e1.record()
                torch.cuda.synchronize(a.device)
                ms = e0.elapsed_time(e1) / 6.0
                if ms < best_ms:
                    best_ms = ms
                    best_cfg = (bm, bn, nw, ns, ws_f)
            except Exception:
                continue
        _TMA_2STG_BEST[key] = best_cfg
        best = best_cfg

    _exec(*best)


def _run_large_narrow_tma(
    a: torch.Tensor, b_raw: torch.Tensor, c: torch.Tensor, bias: Optional[torch.Tensor],
    n_slabs: int, slab_tiles: int, b_transposed: bool, num_sms: int, sm_num: int,
) -> None:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    has_bias = bias is not None
    key = (_m_bucket(M), N, K, n_slabs, b_transposed, has_bias)
    best = _LARGE_NARROW_BEST.get(key)

    def _run_choice(kind: str, cfg: Any) -> None:
        if kind == "tcgen05":
            _call_tcgen05(a, b_raw, c, bias, n_slabs, slab_tiles, num_sms, int(cfg), b_transposed)
        elif kind == "cont_ws0":
            bm, bn, nw, ns = cfg
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            cd = TensorDescriptor.from_tensor(c, [bm, bn])
            grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
            _cont_tma_ws0_kernel[grid](
                ad, bd, cd, bias if bias is not None else c,
                M, N, K, SLAB_TILES=slab_tiles, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                GROUP_M=8, NUM_SMS=num_sms, B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                num_warps=nw, num_stages=ns,
            )
        else:
            bm, bn, nw, ns, ws_f = cfg
            ad = TensorDescriptor.from_tensor(a, [bm, CANONICAL_BK])
            bd = TensorDescriptor.from_tensor(b_raw, [bn, CANONICAL_BK] if b_transposed else [CANONICAL_BK, bn])
            cd = TensorDescriptor.from_tensor(c, [bm, bn])
            grid = (min(num_sms, ((M + bm - 1) // bm) * ((N + bn - 1) // bn)),)
            _persistent_tma_slabfold_kernel[grid](
                ad, bd, cd, bias if bias is not None else c,
                M, N, K, N_SLABS=n_slabs, SLAB_TILES=slab_tiles,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=CANONICAL_BK,
                GROUP_M=8, NUM_SMS=num_sms, FLATTEN=ws_f,
                WARP_SPECIALIZE=ws_f, EPILOGUE_SUBTILE=False,
                B_TRANSPOSED=b_transposed, HAS_BIAS=has_bias,
                num_warps=nw, num_stages=ns,
            )

    if best is None:
        dev_name = torch.cuda.get_device_properties(a.device).name
        probe = _ATOM_CACHE.get(f"{dev_name}_sm{sm_num // 10}{sm_num % 10}")
        dom = probe["dominant_atom_class"] if probe else None
        amap = probe["atom_class_by_key"] if probe else {}

        pool: list[tuple[str, Any]] = []
        tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
        if _TCGEN05_LIB is not None and sm_num == 100 and N >= 128:
            pool.append(("tcgen05", 0))
            if tiles_128 > num_sms:
                pool.append(("tcgen05", 1))
            if N >= 256:
                pool.append(("tcgen05", 2))

        for bm, bn, nw, ns in [(128, 128, 8, 4), (128, 64, 4, 4), (64, 128, 4, 4), (64, 128, 8, 4), (256, 64, 8, 3)]:
            if N < bn and bn > 64:
                continue
            if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
                pool.append(("cont_ws0", (bm, bn, nw, ns)))

        for bm, bn, nw, ns, ws_f in [
            (128, 128, 8, 4, True),
            (128, 128, 8, 4, False),
            (64, 128, 8, 4, False),
            (64, 128, 4, 4, False),
            (128, 64, 4, 4, False),
            (64, 256, 8, 3, True),
        ]:
            if N < bn and bn > 64:
                continue
            if dom is None or amap.get((bm, bn, CANONICAL_BK, nw, True)) == dom:
                pool.append(("outer", (bm, bn, nw, ns, ws_f)))

        best_ms = float("inf")
        best_choice: tuple[str, Any] = ("outer", (128, 64, 4, 4, False))
        for kind, cfg in pool:
            try:
                for _ in range(3):
                    _run_choice(kind, cfg)
                torch.cuda.synchronize(a.device)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(6):
                    _run_choice(kind, cfg)
                e1.record()
                torch.cuda.synchronize(a.device)
                ms = e0.elapsed_time(e1) / 6.0
                if ms < best_ms:
                    best_ms = ms
                    best_choice = (kind, cfg)
            except Exception:
                continue
        _LARGE_NARROW_BEST[key] = best_choice
        best = best_choice

    _run_choice(best[0], best[1])


def _unified_gemm_dispatch(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    b_transposed: bool,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not a.is_cuda or not HAS_TRITON or a.dtype != torch.bfloat16:
        return _cpu_canonical_gemm(a, b_raw, b_transposed=b_transposed, bias=bias)

    if _TUNED_LDG_SK1 is None:
        init_fleet_invariant_ops(a.device)

    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    assert (b_raw.shape[1] if b_transposed else b_raw.shape[0]) == K
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    n_slabs, slab_tiles = canonical_slab_plan(K, N, CANONICAL_BK)
    sm_num, num_sms = _get_dev_meta(a.device)

    tma_aligned = (
        (sm_num >= 90) and HAS_HOST_TMA
        and a.is_contiguous() and b_raw.is_contiguous() and c.is_contiguous()
        and (K % 8 == 0) and (N % 8 == 0) and (M >= 64) and (N >= 64)
    )

    if n_slabs == 1:
        if tma_aligned:
            _run_tma_n1(a, b_raw, c, bias, slab_tiles, b_transposed, num_sms, sm_num)
            return c
    else:
        if tma_aligned:
            tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
            ws_bytes = n_slabs * ((M + 127) // 128) * 128 * N * 4
            if tiles_128 < num_sms and ws_bytes <= 16 * 1024 * 1024:
                _run_2stg_tma_splitk(a, b_raw, c, bias, n_slabs, slab_tiles, b_transposed, sm_num)
                return c
            _run_large_narrow_tma(a, b_raw, c, bias, n_slabs, slab_tiles, b_transposed, num_sms, sm_num)
            return c

        est_tiles_64 = ((M + 63) // 64) * ((N + 63) // 64)
        ws_bytes = n_slabs * M * N * 4
        if est_tiles_64 < 2 * num_sms and ws_bytes <= 20 * 1024 * 1024:
            cap = 2 if n_slabs <= 2 else (4 if n_slabs <= 4 else (8 if n_slabs <= 8 else 16))
            b_view = b_raw.t() if b_transposed else b_raw
            max_tiles = ((M + 15) // 16) * ((N + 31) // 32)
            ws, sem = _get_ws_and_sem(a.device, n_slabs, M, N, max_tiles)
            grid = lambda META: (
                ((M + META["BLOCK_M"] - 1) // META["BLOCK_M"]) * ((N + META["BLOCK_N"] - 1) // META["BLOCK_N"]),
                META["SPLIT_K"],
            )
            _TUNED_SPLITK[cap][grid](
                a, b_view, c, bias if bias is not None else c, ws, sem,
                M, N, K, n_slabs, slab_tiles,
                _m_bucket(M), (N + 63) >> 6, (K + 63) >> 6, n_slabs,
                a.stride(0), a.stride(1), b_view.stride(0), b_view.stride(1), c.stride(0), c.stride(1),
                ws.stride(0), ws.stride(1), ws.stride(2),
                B_K_CONTIG=b_transposed, HAS_BIAS=(bias is not None),
            )
            return c

    # Universal LDG SlabFold-SK1 fallback (sm < 90 or small-M N_SLABS=1)
    b_view = b_raw.t() if b_transposed else b_raw
    dummy_ws = _WS_BUF.get(a.device)
    if dummy_ws is None:
        dummy_ws = torch.empty((1,), device=a.device, dtype=torch.float32)
        _WS_BUF[a.device] = dummy_ws
    dummy_sem = _SEM_BUF.get(a.device)
    if dummy_sem is None:
        dummy_sem = torch.zeros((1,), device=a.device, dtype=torch.int32)
        _SEM_BUF[a.device] = dummy_sem
    grid = lambda META: (
        ((M + META["BLOCK_M"] - 1) // META["BLOCK_M"]) * ((N + META["BLOCK_N"] - 1) // META["BLOCK_N"]),
        1,
    )
    _TUNED_LDG_SK1[grid](
        a, b_view, c, bias if bias is not None else c, dummy_ws, dummy_sem,
        M, N, K, n_slabs, slab_tiles,
        _m_bucket(M), (N + 63) >> 6, (K + 63) >> 6, n_slabs,
        a.stride(0), a.stride(1), b_view.stride(0), b_view.stride(1), c.stride(0), c.stride(1),
        0, 0, 0,
        B_K_CONTIG=b_transposed, HAS_BIAS=(bias is not None),
    )
    return c


# ==============================================================================
# 5. Public Batch-Invariant Operator Functions
# ==============================================================================

def batch_invariant_mm(a: torch.Tensor, b: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Batch- and fleet-invariant matrix multiplication `a @ b (+ bias)` (`b: [K, N]`)."""
    return _unified_gemm_dispatch(a, b, b_transposed=False, bias=bias)


def batch_invariant_addmm(
    bias: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float | int = 1,
    alpha: float | int = 1,
) -> torch.Tensor:
    """Batch- and fleet-invariant `beta * bias + alpha * (mat1 @ mat2)`."""
    if not mat1.is_cuda or not HAS_TRITON or mat1.dtype != torch.bfloat16:
        return _cpu_canonical_gemm(
            mat1, mat2, b_transposed=False, bias=bias, alpha=float(alpha), beta=float(beta)
        )
    if float(alpha) == 1.0 and float(beta) == 1.0 and bias.ndim == 1 and bias.shape[0] == mat2.shape[1]:
        return _unified_gemm_dispatch(mat1, mat2, b_transposed=False, bias=bias)
    mm_out = _unified_gemm_dispatch(mat1, mat2, b_transposed=False, bias=None).to(torch.float32)
    if float(alpha) != 1.0:
        mm_out = mm_out * float(alpha)
    b_f32 = bias.to(torch.float32)
    if float(beta) != 1.0:
        b_f32 = b_f32 * float(beta)
    return (mm_out + b_f32).to(mat1.dtype)


def batch_invariant_linear(
    input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Batch- and fleet-invariant `F.linear(input, weight, bias)` supporting arbitrary ND activations."""
    orig_shape = input.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x_2d = input.reshape(-1, K).contiguous()
    w_contig = weight.contiguous()
    b_contig = bias.contiguous() if bias is not None else None
    out_2d = _unified_gemm_dispatch(x_2d, w_contig, b_transposed=True, bias=b_contig)
    return out_2d.reshape(*orig_shape[:-1], N)


def batch_invariant_log_softmax(
    x: torch.Tensor, dim: int = -1, half_to_float: bool = False
) -> torch.Tensor:
    """Batch- and fleet-invariant `log_softmax(x, dim=dim)` with fixed butterfly / chunked reduction."""
    ndim = x.ndim
    norm_dim = dim if dim >= 0 else ndim + dim
    transposed = norm_dim != ndim - 1
    work = x.movedim(norm_dim, -1).contiguous() if transposed else x.contiguous()
    orig_shape = work.shape
    V = orig_shape[-1]
    x_2d = work.reshape(-1, V)
    out_dtype = torch.float32 if half_to_float else x.dtype

    if not x.is_cuda or not HAS_TRITON:
        out_2d = _cpu_canonical_log_softmax(x_2d, out_dtype=out_dtype)
    else:
        B = x_2d.shape[0]
        out_2d = torch.empty((B, V), device=x.device, dtype=out_dtype)
        if V <= 32768:
            block_v = triton.next_power_of_2(V)
            nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
            _lsm_single_pass_kernel[(B,)](x_2d, out_2d, x_2d.stride(0), out_2d.stride(0), V, BLOCK_V=block_v, num_warps=nw)
        else:
            chunk_size = 16384
            n_chunks = (V + chunk_size - 1) // chunk_size
            _, num_sms = _get_dev_meta(x.device)
            if B < 2 * num_sms:
                m_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                l_buf = torch.empty((B, n_chunks), device=x.device, dtype=torch.float32)
                cpc = 2 if n_chunks >= 8 else 1
                n_blks = (n_chunks + cpc - 1) // cpc
                _lsm_chunk_stats_kernel[(B, n_blks)](
                    x_2d, m_buf, l_buf, x_2d.stride(0), V,
                    N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, CHUNKS_PER_CTA=cpc, num_warps=16,
                )
                _lsm_merge_write_kernel[(B, n_blks)](
                    x_2d, m_buf, l_buf, out_2d, x_2d.stride(0), out_2d.stride(0), V,
                    N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, CHUNKS_PER_CTA=cpc, num_warps=16,
                )
            else:
                _lsm_single_cta_kernel[(B,)](
                    x_2d, out_2d, x_2d.stride(0), out_2d.stride(0), V,
                    N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, num_warps=16,
                )

    out = out_2d.reshape(orig_shape)
    return out.movedim(-1, norm_dim) if transposed else out


def batch_invariant_mean(
    x: torch.Tensor,
    dim: Optional[int | Sequence[int]] = None,
    keepdim: bool = False,
    *,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Batch- and fleet-invariant `torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)`."""
    out_dtype = dtype if dtype is not None else x.dtype
    if dim is None:
        dims = list(range(x.ndim))
    elif isinstance(dim, int):
        dims = [dim if dim >= 0 else x.ndim + dim]
    else:
        dims = sorted({(d if d >= 0 else x.ndim + d) for d in dim})

    keep_dims = [d for d in range(x.ndim) if d not in dims]
    perm = keep_dims + dims
    work = x.permute(perm).contiguous()
    keep_shape = [x.shape[d] for d in keep_dims]
    V = 1
    for d in dims:
        V *= x.shape[d]
    B = 1
    for s in keep_shape:
        B *= s
    x_2d = work.reshape(B, V)

    if not x.is_cuda or not HAS_TRITON:
        out_1d = _cpu_canonical_mean(x_2d, out_dtype=out_dtype)
    else:
        out_1d = torch.empty((B,), device=x.device, dtype=out_dtype)
        if V <= 32768:
            block_v = triton.next_power_of_2(V)
            nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
            _mean_single_pass_kernel[(B,)](x_2d, out_1d, x_2d.stride(0), V, BLOCK_V=block_v, num_warps=nw)
        else:
            chunk_size = 16384
            n_chunks = (V + chunk_size - 1) // chunk_size
            _mean_chunked_kernel[(B,)](
                x_2d, out_1d, x_2d.stride(0), V, N_CHUNKS=n_chunks, CHUNK_SIZE=chunk_size, num_warps=16
            )

    if keepdim:
        full_shape = [1 if d in dims else x.shape[d] for d in range(x.ndim)]
        return out_1d.reshape(full_shape)
    return out_1d.reshape(keep_shape)


def batch_invariant_rmsnorm(
    x: torch.Tensor,
    normalized_shape_or_weight: Sequence[int] | int | torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """
    Batch- and fleet-invariant `F.rms_norm`.

    Accepts BOTH standard `F.rms_norm(x, normalized_shape, weight=None, eps=None)` AND
    shorthand `batch_invariant_rmsnorm(x, weight, eps=1e-6)` signatures.
    """
    if isinstance(normalized_shape_or_weight, torch.Tensor):
        w = normalized_shape_or_weight
        eps_val = float(weight) if isinstance(weight, (float, int)) else (1e-6 if eps is None else float(eps))
        norm_shape = (w.shape[0],)
    else:
        norm_shape = (
            (int(normalized_shape_or_weight),)
            if isinstance(normalized_shape_or_weight, int)
            else tuple(int(s) for s in normalized_shape_or_weight)
        )
        w = weight
        eps_val = float(torch.finfo(x.dtype).eps) if eps is None else float(eps)

    D = 1
    for s in norm_shape:
        D *= s
    orig_shape = x.shape
    x_2d = x.reshape(-1, D).contiguous()
    w_1d = w.reshape(D).contiguous() if w is not None else None

    if not x.is_cuda or not HAS_TRITON or D > 32768:
        out_2d = _cpu_canonical_rmsnorm(x_2d, w_1d, eps_val)
    else:
        B = x_2d.shape[0]
        out_2d = torch.empty_like(x_2d)
        block_v = triton.next_power_of_2(D)
        nw = 4 if block_v <= 4096 else (8 if block_v <= 16384 else 16)
        _rmsnorm_single_pass_kernel[(B,)](
            x_2d, w_1d if w_1d is not None else x_2d, out_2d,
            x_2d.stride(0), out_2d.stride(0), D, eps_val,
            BLOCK_V=block_v, HAS_WEIGHT=(w_1d is not None), num_warps=nw,
        )
    return out_2d.reshape(orig_shape)


# ==============================================================================
# 6. Drop-In TML `torch.library` Mode API (`set_batch_invariant_mode`)
# ==============================================================================

_MODE_LOCK = threading.RLock()
_MODE_ENABLED: bool = False
_ATEN_LIB: Optional[torch.library.Library] = None


def is_batch_invariant_mode_enabled() -> bool:
    """Return True iff batch-invariant `aten` operator overrides are currently active."""
    return _MODE_ENABLED


def enable_batch_invariant_mode() -> None:
    """Register batch- and fleet-invariant `aten` kernels globally via `torch.library`."""
    global _MODE_ENABLED, _ATEN_LIB
    with _MODE_LOCK:
        if _MODE_ENABLED:
            return
        lib = torch.library.Library("aten", "IMPL")
        for key in ("CUDA", "CPU"):
            lib.impl("mm", batch_invariant_mm, key)
            lib.impl("addmm", batch_invariant_addmm, key)
            lib.impl("_log_softmax", batch_invariant_log_softmax, key)
            lib.impl("mean.dim", batch_invariant_mean, key)

        # `aten::linear` & `aten::rms_norm` are CompositeImplicitAutograd ops in PyTorch;
        # intercepting at CompositeImplicitAutograd guarantees 2D/3D/ND F.linear and
        # F.rms_norm route directly to our batch-invariant implementations without bmm leaks.
        lib.impl("linear", batch_invariant_linear, "CompositeImplicitAutograd")
        if hasattr(torch.ops.aten, "rms_norm"):
            lib.impl("rms_norm", batch_invariant_rmsnorm, "CompositeImplicitAutograd")

        _ATEN_LIB = lib
        _MODE_ENABLED = True


def disable_batch_invariant_mode() -> None:
    """Restore stock PyTorch `aten` implementations."""
    global _MODE_ENABLED, _ATEN_LIB
    with _MODE_LOCK:
        if not _MODE_ENABLED:
            return
        if _ATEN_LIB is not None:
            _ATEN_LIB._destroy()
            _ATEN_LIB = None
        _MODE_ENABLED = False


@contextmanager
def set_batch_invariant_mode(enabled: bool = True) -> Iterator[None]:
    """
    Context manager matching `thinking-machines-lab/batch_invariant_ops.set_batch_invariant_mode`.

    Example:
        >>> from fleet_invariant_ops import set_batch_invariant_mode
        >>> with set_batch_invariant_mode(True):
        ...     y = torch.nn.functional.linear(x, weight, bias)
    """
    prev = is_batch_invariant_mode_enabled()
    if enabled:
        enable_batch_invariant_mode()
    else:
        disable_batch_invariant_mode()
    try:
        yield
    finally:
        if prev:
            enable_batch_invariant_mode()
        else:
            disable_batch_invariant_mode()


set_fleet_invariant_mode = set_batch_invariant_mode


__all__ = [
    "CANONICAL_BK",
    "canonical_slab_plan",
    "build_coset_schedule",
    "filter_v5_configs",
    "filter_coset_configs",
    "make_adversarial_probe_tensors",
    "discover_silicon_atom_cosets",
    "init_fleet_invariant_ops",
    "batch_invariant_mm",
    "batch_invariant_addmm",
    "batch_invariant_linear",
    "batch_invariant_log_softmax",
    "batch_invariant_mean",
    "batch_invariant_rmsnorm",
    "enable_batch_invariant_mode",
    "disable_batch_invariant_mode",
    "is_batch_invariant_mode_enabled",
    "set_batch_invariant_mode",
    "set_fleet_invariant_mode",
]
