"""
Streaming Horton-Strahler (`ctz(s + 1)`) S=16 FP32 Butterfly CUDA/PTX GEMM
& SwapAB F2-Repair Silicon Probe (`strahler_gemm.py`).

Eliminates the Triton register-spill cliff on 16-slab TP-invariant butterfly
GEMMs (`131-161` TF/s -> speed-of-light TMA Tensor Core throughput on Hopper
`sm_90a` and Blackwell `sm_100a`) while preserving **0-ULP bitwise parity**
with :func:`fleet_invariant_ops.collectives.tp_slab_butterfly_linear` across:
  - ``TP in {1, 2, 4, 8, 16}`` (``S_local = 16 // tp_size``)
  - All batch sizes ``B >= 1`` (decode L2-semaphore Split-K == large-M TMA)
  - Cross-chip ``H100 (sm_90a wgmma) == B200 (sm_100a tcgen05)``
  - Arbitrary ``K`` (including non-multiple-of-256 ``K = 1152`` and ``K = 4128``)
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

from ._runtime_cache import cublas_linear_backward
from .gemm import _get_dev_meta, _get_raw_stream, _is_stream_capturing
from .slab_plan import CANONICAL_BK

_STRAHLER_LIB: dict[int, ctypes.CDLL | None] = {}
_STRAHLER_META: dict[int, dict[str, Any]] = {}
_SPLITK_WS_BUF: dict[tuple[int, int], torch.Tensor] = {}
_SPLITK_SEM_BUF: dict[tuple[int, int], torch.Tensor] = {}
_TMA_L2_STK_BUF: dict[tuple[int, int], torch.Tensor] = {}


def _ctz_pos(x: int) -> int:
    """Count trailing zeros of a positive integer ``x`` (``__ffs(x) - 1``)."""
    return (x & -x).bit_length() - 1


def compute_strahler_slab_spec(
    k_shard: int,
    n_local_slabs: int,
    block_k: int = CANONICAL_BK,
) -> tuple[int, int, bool]:
    """
    Compute ``(k_slab, slab_tiles, tma_aligned)`` for ``(k_shard, n_local_slabs)``.

    - When ``k_shard % n_local_slabs == 0`` (the exact contract of ``tp_layers.py``,
      including ``K in {1152, 4096, 4128, 12288}`` for ``S_global = 16``), each slab
      covers ``k_slab = k_shard // n_local_slabs`` elements. If ``k_slab % block_k == 0``,
      every slab is a whole number of ``block_k`` tiles and uses the zero-mask TMA path.
    - When ``k_shard % n_local_slabs != 0`` (truly arbitrary ``K``), slabs are sized to
      ``slab_tiles * block_k`` so active slabs use zero-masked tails and trailing empty
      slabs contribute ``+0.0f``.
    """
    if n_local_slabs < 1 or n_local_slabs > 16 or (n_local_slabs & (n_local_slabs - 1)) != 0:
        raise ValueError(f"n_local_slabs must be a power of 2 in 1..16, got {n_local_slabs}")
    if k_shard < 0:
        raise ValueError(f"k_shard must be non-negative, got {k_shard}")
    if k_shard == 0:
        return 0, 0, False
    if k_shard % n_local_slabs == 0:
        k_slab = k_shard // n_local_slabs
        tma_aligned = (k_slab > 0) and (k_slab % block_k == 0)
        slab_tiles = (k_slab + block_k - 1) // block_k
        return k_slab, slab_tiles, tma_aligned
    k_tiles = (k_shard + block_k - 1) // block_k
    slab_tiles = max(1, (k_tiles + n_local_slabs - 1) // n_local_slabs)
    k_slab = slab_tiles * block_k
    return k_slab, slab_tiles, False


def load_strahler_extension(device: torch.device | str = "cuda") -> dict[str, Any]:
    """
    Lazily compile (atomic PID-temp ``.so`` + ``os.replace``) and load
    ``csrc/strahler_butterfly_gemm.cu`` for the active GPU architecture
    (``sm_90a`` Hopper or ``sm_100a`` Blackwell).
    """
    if not torch.cuda.is_available() or str(device) == "cpu":
        return {"checked": True, "available": False, "reason": "cuda unavailable"}

    dev = torch.device(device)
    sm_num, _ = _get_dev_meta(dev)
    cached = _STRAHLER_META.get(sm_num)
    if cached is not None:
        return cached

    meta: dict[str, Any] = {"checked": True, "available": False, "sm_num": sm_num}
    if sm_num == 90:
        arch_flag = "-arch=sm_90a"
        target_def = "-DFIO_TARGET_SM90"
    elif sm_num == 100:
        arch_flag = "-arch=sm_100a"
        target_def = "-DFIO_TARGET_SM100"
    else:
        meta["reason"] = f"sm_{sm_num} unsupported (requires sm_90a or sm_100a)"
        _STRAHLER_META[sm_num] = meta
        return meta

    cu_src = Path(__file__).resolve().parent / "csrc" / "strahler_butterfly_gemm.cu"
    nvcc = shutil.which("nvcc")
    if not cu_src.exists() or nvcc is None:
        meta["reason"] = f"missing csrc={cu_src.exists()} or nvcc={nvcc is not None}"
        _STRAHLER_META[sm_num] = meta
        return meta

    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"libfleet_strahler_bfly_sm{sm_num}_{src_hash}.so"
    ptxas_stderr = ""
    if not so_path.exists():
        tmp_so = Path(tempfile.gettempdir()) / f"libfleet_strahler_bfly_sm{sm_num}_{src_hash}.{os.getpid()}.tmp.so"
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-t",
            "4",
            arch_flag,
            target_def,
            "--ptxas-options=-v",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_src),
            "-o",
            str(tmp_so),
            "-lcuda",
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        if pr.returncode != 0:
            with contextlib.suppress(OSError):
                tmp_so.unlink(missing_ok=True)
            meta["error"] = pr.stderr[-4000:]
            _STRAHLER_META[sm_num] = meta
            return meta
        os.replace(tmp_so, so_path)
        ptxas_stderr = pr.stderr

    lib = ctypes.CDLL(str(so_path))
    lib.strahler_butterfly_tma_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.strahler_butterfly_tma_bf16.restype = ctypes.c_int

    lib.strahler_splitk_l2_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.strahler_splitk_l2_bf16.restype = ctypes.c_int

    lib.strahler_generic_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.strahler_generic_bf16.restype = ctypes.c_int

    lib.swapab_wgmma_f2_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.swapab_wgmma_f2_probe.restype = ctypes.c_int

    _STRAHLER_LIB[sm_num] = lib
    spill_lines = [ln.strip() for ln in ptxas_stderr.splitlines() if "spill" in ln or "Used " in ln]
    zero_spills = all(
        "0 bytes spill stores, 0 bytes spill loads" in ln
        for ln in ptxas_stderr.splitlines()
        if "spill stores" in ln
    )
    meta = {
        "checked": True,
        "available": True,
        "sm_num": sm_num,
        "arch_flag": arch_flag,
        "so_path": str(so_path),
        "all_zero_spills": zero_spills,
        "ptxas_summary": spill_lines[:32],
    }
    _STRAHLER_META[sm_num] = meta
    return meta


def _get_splitk_scratch(
    dev_idx: int, device: torch.device, stream_id: int, ws_elems: int, sem_elems: int
) -> tuple[torch.Tensor, torch.Tensor]:
    capturing = _is_stream_capturing()
    need_ws = max(1, ws_elems)
    need_sem = max(1, sem_elems)
    if capturing:
        return (
            torch.empty((need_ws,), device=device, dtype=torch.float32),
            torch.zeros((need_sem,), device=device, dtype=torch.int32),
        )
    key = (dev_idx, stream_id)
    ws = _SPLITK_WS_BUF.get(key)
    if ws is None or ws.numel() < need_ws:
        ws = torch.empty((max(need_ws, 1024 * 1024),), device=device, dtype=torch.float32)
        _SPLITK_WS_BUF[key] = ws
    sem = _SPLITK_SEM_BUF.get(key)
    if sem is None or sem.numel() < need_sem:
        sem = torch.zeros((max(need_sem, 65536),), device=device, dtype=torch.int32)
        _SPLITK_SEM_BUF[key] = sem
    return ws, sem


def _get_tma_l2_stk(dev_idx: int, device: torch.device, stream_id: int, num_sms: int) -> torch.Tensor:
    need = max(1, num_sms * 32768)
    if _is_stream_capturing():
        return torch.empty((need,), device=device, dtype=torch.float32)
    key = (dev_idx, stream_id)
    buf = _TMA_L2_STK_BUF.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), device=device, dtype=torch.float32)
        _TMA_L2_STK_BUF[key] = buf
    return buf


def _cpu_strahler_butterfly_gemm(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    *,
    b_transposed: bool,
    n_local_slabs: int,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
) -> torch.Tensor:
    """
    Deterministic streaming Horton-Strahler (`ctz(s + 1)`) FP32 butterfly GEMM
    fallback matching `tp_layers.py`'s exact per-slab accumulation and binary
    butterfly fold tree across all `n_local_slabs in {1, 2, 4, 8, 16}` and
    arbitrary `K` (including zero-masked tails and `+0.0f` empty slabs).
    """
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    if M == 0 or N == 0:
        return torch.empty((M, N), device=a.device, dtype=out_dtype)

    k_slab, _, _ = compute_strahler_slab_spec(K, n_local_slabs, block_k)
    a_f32 = a.float()
    w_nk_f32 = b_raw.float() if b_transposed else b_raw.t().contiguous().float()

    stack: list[torch.Tensor | None] = [None, None, None, None]
    final_res: torch.Tensor | None = None

    for s in range(n_local_slabs):
        lo = s * k_slab
        hi = min(lo + k_slab, K)
        cur = torch.zeros((M, N), device=a.device, dtype=torch.float32)
        for kk in range(lo, hi):
            cur = cur + a_f32[:, kk : kk + 1] * w_nk_f32[:, kk : kk + 1].t()

        merges = _ctz_pos(s + 1)
        for lvl in range(merges):
            left = stack[lvl]
            assert left is not None
            cur = left + cur
            stack[lvl] = None

        if s == n_local_slabs - 1:
            final_res = cur
        else:
            stack[merges] = cur

    assert final_res is not None
    if bias is not None:
        final_res = final_res + bias.to(device=final_res.device, dtype=torch.float32)
    return final_res.to(out_dtype) if out_dtype != torch.float32 else final_res


def _strahler_butterfly_gemm_forward_nograd(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    *,
    b_transposed: bool,
    n_local_slabs: int = 16,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
    mode_override: int | None = None,
) -> torch.Tensor:
    M, K = a.shape
    N = b_raw.shape[0] if b_transposed else b_raw.shape[1]
    if M == 0 or N == 0:
        return torch.empty((M, N), device=a.device, dtype=out_dtype)

    k_slab, slab_tiles, tma_aligned = compute_strahler_slab_spec(K, n_local_slabs, block_k)

    can_cuda = (
        a.is_cuda
        and b_raw.is_cuda
        and a.dtype == torch.bfloat16
        and b_raw.dtype == torch.bfloat16
        and out_dtype in (torch.bfloat16, torch.float32)
        and (bias is None or (bias.is_cuda and bias.dtype == torch.bfloat16))
        and K > 0
        and block_k == CANONICAL_BK
    )
    if can_cuda:
        meta = load_strahler_extension(a.device)
        if meta.get("available", False):
            sm_num, num_sms = _get_dev_meta(a.device)
            lib = _STRAHLER_LIB.get(sm_num)
            if lib is not None:
                a_c = a if a.is_contiguous() else a.contiguous()
                if b_raw.is_contiguous():
                    b_c = b_raw
                elif b_raw.ndim == 2 and b_raw.t().is_contiguous():
                    b_c = b_raw.t()
                    b_transposed = not b_transposed
                else:
                    b_c = b_raw.contiguous()
                bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
                out = torch.empty((M, N), device=a.device, dtype=out_dtype)
                dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
                stream = _get_raw_stream(dev_idx)
                out_fp32 = 1 if out_dtype == torch.float32 else 0
                has_bias = 1 if bias_c is not None else 0
                bias_ptr = bias_c.data_ptr() if bias_c is not None else 0

                aligned_16 = ((a_c.data_ptr() | b_c.data_ptr() | out.data_ptr()) & 15) == 0
                tma_ok = (
                    tma_aligned
                    and aligned_16
                    and (K % 8 == 0)
                    and (N % 8 == 0)
                    and M >= 64
                    and N >= 64
                )

                # Path 1: Small-M L2-semaphore Split-K (saturates all SMs across S_local slabs).
                # At M >= 64 with TMA-aligned K, TMA Mode 1 (64x128 H100 / 128x64 B200) beats Split-K!
                splitk_m_thresh = 32 if tma_ok else 64
                use_splitk = (M <= splitk_m_thresh and mode_override is None) or (
                    (not tma_ok) and (n_local_slabs * M * N * 4 <= 32 * 1024 * 1024)
                )
                if mode_override is not None and mode_override < 0:
                    use_splitk = True

                ctx = torch.cuda.device(dev_idx) if torch.cuda.current_device() != dev_idx else contextlib.nullcontext()
                with ctx:
                    if tma_ok and not use_splitk:
                        if mode_override is not None:
                            mode = int(mode_override)
                        elif sm_num == 90:
                            # H100: Mode 1 (64x128, 128 RF regs) at M <= 256; Mode 0 (128x128, 2 WGs) at M > 256
                            tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
                            mode = 1 if (M <= 256 or tiles_128 < num_sms) else 0
                        else:
                            # B200: Mode 1 (128x64) at M <= 256 when tiles_128 < num_sms; Mode 0 (128x128) otherwise
                            tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
                            mode = 1 if (M <= 128 or (M <= 256 and tiles_128 < num_sms) or N < 128) else 0
                        l2_stk_ptr = 0
                        if mode == 0 and n_local_slabs >= 8:
                            l2_buf = _get_tma_l2_stk(dev_idx, a.device, stream, num_sms)
                            l2_stk_ptr = l2_buf.data_ptr()
                        rc = lib.strahler_butterfly_tma_bf16(
                            a_c.data_ptr(),
                            b_c.data_ptr(),
                            out.data_ptr(),
                            bias_ptr,
                            l2_stk_ptr,
                            M,
                            N,
                            K,
                            n_local_slabs,
                            slab_tiles,
                            num_sms,
                            mode,
                            int(b_transposed),
                            has_bias,
                            out_fp32,
                            dev_idx,
                            stream,
                        )
                        if rc == 0:
                            return out
                        raise RuntimeError(f"strahler_butterfly_tma_bf16 failed rc={rc} (mode={mode})")

                    if use_splitk:
                        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
                        num_tiles = ((M + bm - 1) // bm) * ((N + 63) // 64)
                        ws, sem = _get_splitk_scratch(dev_idx, a.device, stream, n_local_slabs * M * N, num_tiles)
                        rc = lib.strahler_splitk_l2_bf16(
                            a_c.data_ptr(),
                            b_c.data_ptr(),
                            out.data_ptr(),
                            bias_ptr,
                            ws.data_ptr(),
                            sem.data_ptr(),
                            M,
                            N,
                            K,
                            n_local_slabs,
                            k_slab,
                            bm,
                            int(b_transposed),
                            has_bias,
                            out_fp32,
                            dev_idx,
                            stream,
                        )
                        if rc == 0:
                            return out
                        raise RuntimeError(f"strahler_splitk_l2_bf16 failed rc={rc}")

                    # Path 3: Large-M arbitrary/unaligned K zero-workspace Strahler fallback
                    rc = lib.strahler_generic_bf16(
                        a_c.data_ptr(),
                        b_c.data_ptr(),
                        out.data_ptr(),
                        bias_ptr,
                        M,
                        N,
                        K,
                        n_local_slabs,
                        k_slab,
                        int(b_transposed),
                        has_bias,
                        out_fp32,
                        dev_idx,
                        stream,
                    )
                    if rc == 0:
                        return out
                    raise RuntimeError(f"strahler_generic_bf16 failed rc={rc}")

    return _cpu_strahler_butterfly_gemm(
        a,
        b_raw,
        b_transposed=b_transposed,
        n_local_slabs=n_local_slabs,
        out_dtype=out_dtype,
        bias=bias,
        block_k=block_k,
    )


class _StrahlerButterflyGemmFn(torch.autograd.Function):
    """
    Asymmetric autograd wrapper for Strahler butterfly GEMM/linear:
      - Forward executes the fast bit-exact CUDA/reference Strahler butterfly kernel (`KL = 0` primal).
      - Backward computes `dA`, `dB`, `dBias` at full speed via unconstrained `torch.matmul` (`cuBLAS`),
        never falling back to Python `for kk` reduction loops.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        a: torch.Tensor,
        b_raw: torch.Tensor,
        bias: torch.Tensor | None,
        b_transposed: bool,
        n_local_slabs: int,
        out_dtype: torch.dtype,
        block_k: int,
        mode_override: int | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = _strahler_butterfly_gemm_forward_nograd(
                a,
                b_raw,
                b_transposed=b_transposed,
                n_local_slabs=n_local_slabs,
                out_dtype=out_dtype,
                bias=bias,
                block_k=block_k,
                mode_override=mode_override,
            )
        ctx.b_transposed = b_transposed
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(a, b_raw)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        a, b_raw = ctx.saved_tensors
        grad_a, grad_b, grad_bias = cublas_linear_backward(
            grad_out,
            a,
            b_raw,
            needs_x=ctx.needs_input_grad[0],
            needs_w=ctx.needs_input_grad[1],
            needs_bias=ctx.needs_input_grad[2],
            bias_dtype=ctx.bias_dtype,
            b_transposed=ctx.b_transposed,
        )
        return grad_a, grad_b, grad_bias, None, None, None, None, None


def _strahler_butterfly_gemm_impl(
    a: torch.Tensor,
    b_raw: torch.Tensor,
    *,
    b_transposed: bool,
    n_local_slabs: int = 16,
    out_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
    mode_override: int | None = None,
) -> torch.Tensor:
    if a.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got a={a.shape}, b={b_raw.shape}")
    _M, K = a.shape
    N, K2 = b_raw.shape if b_transposed else (b_raw.shape[1], b_raw.shape[0])
    if K != K2:
        raise ValueError(f"K mismatch: a={a.shape}, b={b_raw.shape}, b_transposed={b_transposed}")
    eff_out_dtype = a.dtype if out_dtype is None else out_dtype
    if bias is not None and (bias.ndim != 1 or bias.numel() != N):
        raise ValueError(f"Expected 1D bias of length {N}, got {bias.shape}")

    if torch.is_grad_enabled() and (
        a.requires_grad or b_raw.requires_grad or (bias is not None and bias.requires_grad)
    ):
        return _StrahlerButterflyGemmFn.apply(
            a, b_raw, bias, b_transposed, n_local_slabs, eff_out_dtype, block_k, mode_override
        )

    return _strahler_butterfly_gemm_forward_nograd(
        a,
        b_raw,
        b_transposed=b_transposed,
        n_local_slabs=n_local_slabs,
        out_dtype=eff_out_dtype,
        bias=bias,
        block_k=block_k,
        mode_override=mode_override,
    )


def strahler_butterfly_linear(
    a: torch.Tensor,
    w_nk: torch.Tensor,
    n_local_slabs: int = 16,
    out_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
    mode_override: int | None = None,
) -> torch.Tensor:
    """
    Streaming Horton-Strahler (`ctz(s + 1)`) FP32 binary-butterfly linear projection
    ``a @ w_nk.t() [+ bias]`` for ``n_local_slabs in {1, 2, 4, 8, 16}``.
    """
    return _strahler_butterfly_gemm_impl(
        a,
        w_nk,
        b_transposed=True,
        n_local_slabs=n_local_slabs,
        out_dtype=out_dtype,
        bias=bias,
        block_k=block_k,
        mode_override=mode_override,
    )


def strahler_butterfly_mm(
    a: torch.Tensor,
    b_kn: torch.Tensor,
    n_local_slabs: int = 16,
    out_dtype: torch.dtype | None = None,
    bias: torch.Tensor | None = None,
    block_k: int = CANONICAL_BK,
    mode_override: int | None = None,
) -> torch.Tensor:
    """
    Streaming Horton-Strahler (`ctz(s + 1)`) FP32 binary-butterfly GEMM
    ``a @ b_kn [+ bias]`` for ``n_local_slabs in {1, 2, 4, 8, 16}``.
    """
    return _strahler_butterfly_gemm_impl(
        a,
        b_kn,
        b_transposed=False,
        n_local_slabs=n_local_slabs,
        out_dtype=out_dtype,
        bias=bias,
        block_k=block_k,
        mode_override=mode_override,
    )


def _canonical_butterfly_sum_axis1_f32(scores_t64x16: torch.Tensor) -> torch.Tensor:
    """Exact canonical FP32 binary butterfly reduction along axis 1 (64 keys -> 1 sum)."""
    cur = scores_t64x16.float()
    assert cur.shape[1] == 64
    for _ in range(6):
        cur = cur[:, 0::2, :] + cur[:, 1::2, :]
    return cur[:, 0, :]


def run_swapab_f2_repair_probe(
    num_trials: int = 1000,
    apply_exp: bool = True,
    sm_scale: float = 0.125,
    seed: int = 20261216,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """
    Execute the SwapAB (`M=64, N=16`) `wgmma.m64n16k16` row-reduction F2-repair probe
    on physical H100 (`sm_90a`) silicon (or exact CPU algebraic fallback when H100 is
    unavailable), comparing:
      - Unrepaired native wgmma reduction (`e_3` in-thread first -> `M = (0 1 2 3) not in U_6(F_2)`)
      - Algorithm 1 repaired reduction (single `__shfl_xor_sync(0xffffffff, val, 4)` trading `e_3 <-> e_0`)
    against the canonical FP32 binary butterfly reference over `k = 0..63`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k_cpu = torch.randn((num_trials, 64, 64), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    q_cpu = torch.randn((num_trials, 16, 64), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    use_h100 = False
    dev = torch.device(device) if (torch.cuda.is_available() and str(device) != "cpu") else torch.device("cpu")
    if dev.type == "cuda":
        meta = load_strahler_extension(dev)
        if meta.get("available", False) and meta.get("sm_num") == 90:
            use_h100 = True

    if use_h100:
        lib = _STRAHLER_LIB[90]
        assert lib is not None
        k_gpu = k_cpu.to(dev).contiguous()
        q_gpu = q_cpu.to(dev).contiguous()
        out_unrep = torch.empty((num_trials, 16), device=dev, dtype=torch.float32)
        out_rep = torch.empty((num_trials, 16), device=dev, dtype=torch.float32)
        out_scores = torch.empty((num_trials, 64, 16), device=dev, dtype=torch.float32)
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        stream = _get_raw_stream(dev_idx)

        rc = lib.swapab_wgmma_f2_probe(
            k_gpu.data_ptr(),
            q_gpu.data_ptr(),
            out_unrep.data_ptr(),
            out_rep.data_ptr(),
            out_scores.data_ptr(),
            num_trials,
            1 if apply_exp else 0,
            float(sm_scale),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"swapab_wgmma_f2_probe failed rc={rc}")
        torch.cuda.synchronize(dev)

        # Snapshot outputs from exact same kernel launch as `out_scores` before warm timing loop
        scores_cpu = out_scores.cpu()
        unrep_u32 = out_unrep.cpu().view(torch.uint32)
        rep_u32 = out_rep.cpu().view(torch.uint32)
        ref_u32 = _canonical_butterfly_sum_axis1_f32(scores_cpu).view(torch.uint32)

        # Sanity-check exported wgmma scores against FP64 K @ Q^T
        raw_ref = torch.matmul(k_cpu.double(), q_cpu.double().transpose(1, 2)).float()
        if apply_exp:
            raw_ref = torch.exp(raw_ref * sm_scale)
        score_max_rel_err = round(
            float(((scores_cpu - raw_ref).abs() / raw_ref.abs().clamp_min(1e-6)).max().item()), 6
        )

        # Time the physical H100 kernel (warm)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(10):
            lib.swapab_wgmma_f2_probe(
                k_gpu.data_ptr(), q_gpu.data_ptr(), out_unrep.data_ptr(), out_rep.data_ptr(),
                0, num_trials, 1 if apply_exp else 0, float(sm_scale), stream,
            )
        torch.cuda.synchronize(dev)
        s_ev.record()
        for _ in range(50):
            lib.swapab_wgmma_f2_probe(
                k_gpu.data_ptr(), q_gpu.data_ptr(), out_unrep.data_ptr(), out_rep.data_ptr(),
                0, num_trials, 1 if apply_exp else 0, float(sm_scale), stream,
            )
        e_ev.record()
        torch.cuda.synchronize(dev)
        kernel_us = round((s_ev.elapsed_time(e_ev) * 1000.0) / 50.0, 3)

        total = int(ref_u32.numel())
        unrep_flips = int((unrep_u32 != ref_u32).sum().item())
        rep_flips = int((rep_u32 != ref_u32).sum().item())
        return {
            "backend": "h100_wgmma_m64n16k16_silicon",
            "num_trials": num_trials,
            "total_row_sums": total,
            "apply_exp": apply_exp,
            "sm_scale": sm_scale,
            "unrepaired_flips": unrep_flips,
            "unrepaired_flip_pct": round(100.0 * unrep_flips / total, 2),
            "repaired_flips": rep_flips,
            "repaired_flip_pct": round(100.0 * rep_flips / total, 2),
            "wgmma_score_max_rel_err_vs_fp64": score_max_rel_err,
            "kernel_us": kernel_us,
        }

    # Exact CPU model of Hopper wgmma.m64n16k16 C_src = [e_3 | e_0, e_1, e_2 | e_4, e_5]
    scores = torch.matmul(k_cpu.float(), q_cpu.float().transpose(1, 2))
    if apply_exp:
        scores = torch.exp(scores * sm_scale)
    ref = _canonical_butterfly_sum_axis1_f32(scores)

    # Native SwapAB unrepaired order: e_3 (stride 8) -> e_0 (stride 1) -> e_1 (stride 2) -> e_2 (stride 4) -> e_4 -> e_5.
    # Dimensions are (num_trials, warp=4, r1=e3=2, e2=2, e1=2, e0=2, q=16).
    v = scores.view(num_trials, 4, 2, 2, 2, 2, 16)
    u = v[:, :, 0] + v[:, :, 1]           # e_3 first
    u = u[:, :, :, :, 0] + u[:, :, :, :, 1]  # e_0
    u = u[:, :, :, 0] + u[:, :, :, 1]     # e_1
    u = u[:, :, 0] + u[:, :, 1]           # e_2
    unrep = (u[:, 0] + u[:, 1]) + (u[:, 2] + u[:, 3])  # e_4, e_5

    # Alg. 1 repaired order: e_0 -> e_1 -> e_2 -> e_3 -> e_4 -> e_5
    r = v[:, :, :, :, :, 0] + v[:, :, :, :, :, 1]  # e_0
    r = r[:, :, :, :, 0] + r[:, :, :, :, 1]        # e_1
    r = r[:, :, :, 0] + r[:, :, :, 1]              # e_2
    r = r[:, :, 0] + r[:, :, 1]                    # e_3
    rep = (r[:, 0] + r[:, 1]) + (r[:, 2] + r[:, 3])  # e_4, e_5

    total = int(ref.numel())
    unrep_flips = int((unrep.view(torch.uint32) != ref.view(torch.uint32)).sum().item())
    rep_flips = int((rep.view(torch.uint32) != ref.view(torch.uint32)).sum().item())
    return {
        "backend": "cpu_f2_schedule_model",
        "num_trials": num_trials,
        "total_row_sums": total,
        "apply_exp": apply_exp,
        "sm_scale": sm_scale,
        "unrepaired_flips": unrep_flips,
        "unrepaired_flip_pct": round(100.0 * unrep_flips / total, 2),
        "repaired_flips": rep_flips,
        "repaired_flip_pct": round(100.0 * rep_flips / total, 2),
        "kernel_us": None,
    }


__all__ = [
    "compute_strahler_slab_spec",
    "load_strahler_extension",
    "run_swapab_f2_repair_probe",
    "strahler_butterfly_linear",
    "strahler_butterfly_mm",
]
