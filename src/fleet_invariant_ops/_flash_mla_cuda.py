"""
CUDA C++ / PTX Multi-Warpgroup TMA + Hopper `wgmma` (`sm_90a`) & Blackwell
`tcgen05` (`sm_100a`) Absorbed MLA Forward Loader (`_flash_mla_cuda.py`).

Provides zero-spill, 0-ULP bit-exact (`SHA-256`) C++ / PTX acceleration for
:func:`fleet_invariant_ops.mla._mla_latent_attention_forward`, matching the
canonical Triton `.rn` kernels and cross-chip ``H100 (sm_90a) == B200 (sm_100a)``
across:
  - DeepSeek-V3 absorbed prefill & decode (`d_c in {128, 256, 512}`, `d_rope == 64`)
  - Arbitrary `H` (including `H < BM` via multi-query `q_per_cta` packing)
  - Both Path A (Parallel Split-KV + vectorized C++ Stage-2 binary-tree merge)
    and Path B (Single-launch persistent in-kernel Horton-Strahler fold).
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

from .gemm import _get_dev_meta, _get_raw_stream, _is_stream_capturing

_FLASH_MLA_LIB: dict[int, ctypes.CDLL | None] = {}
_FLASH_MLA_META: dict[int, dict[str, Any]] = {}

_PART_O_BUF: dict[tuple[int, int], torch.Tensor] = {}
_PART_LSE_BUF: dict[tuple[int, int], torch.Tensor] = {}
_STACK_O_BUF: dict[tuple[int, int], torch.Tensor] = {}
_STACK_LSE_BUF: dict[tuple[int, int], torch.Tensor] = {}

_SUPPORTED_DC = (128, 256, 512)
_MAX_SPLITS = 64


def load_flash_mla_extension(device: torch.device | str = "cuda") -> dict[str, Any]:
    """
    Lazily compile (atomic PID-temp ``.so`` + ``os.replace``) and load
    ``csrc/flash_mla_absorbed_rn.cu`` for the active GPU architecture
    (``sm_90a`` Hopper or ``sm_100a`` Blackwell).

    Explicitly forbids ``--use_fast_math`` and captures ``--ptxas-options=-v``
    register/spill diagnostics.
    """
    if not torch.cuda.is_available() or str(device) == "cpu":
        return {"checked": True, "available": False, "reason": "cuda unavailable"}

    dev = torch.device(device)
    sm_num, _ = _get_dev_meta(dev)
    cached = _FLASH_MLA_META.get(sm_num)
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
        _FLASH_MLA_META[sm_num] = meta
        return meta

    cu_src = Path(__file__).resolve().parent / "csrc" / "flash_mla_absorbed_rn.cu"
    nvcc = shutil.which("nvcc")
    if not cu_src.exists() or nvcc is None:
        meta["reason"] = f"missing csrc={cu_src.exists()} or nvcc={nvcc is not None}"
        _FLASH_MLA_META[sm_num] = meta
        return meta

    src_hash = hashlib.sha256(cu_src.read_bytes()).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"libfleet_flash_mla_rn_sm{sm_num}_{src_hash}.so"
    ptxas_stderr = ""
    if not so_path.exists():
        tmp_so = Path(tempfile.gettempdir()) / f"libfleet_flash_mla_rn_sm{sm_num}_{src_hash}.{os.getpid()}.tmp.so"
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
            _FLASH_MLA_META[sm_num] = meta
            return meta
        os.replace(tmp_so, so_path)
        ptxas_stderr = pr.stderr

    lib = ctypes.CDLL(str(so_path))
    lib.flash_mla_splitkv_stage1_bf16.argtypes = [
        ctypes.c_void_p,  # Q_abs
        ctypes.c_void_p,  # Q_rope
        ctypes.c_void_p,  # C_kv
        ctypes.c_void_p,  # K_rope
        ctypes.c_void_p,  # Q_pos
        ctypes.c_void_p,  # Part_O
        ctypes.c_void_p,  # Part_LSE
        ctypes.c_void_p,  # Acc3_L2
        ctypes.c_float,  # sm_scale
        ctypes.c_int,  # B
        ctypes.c_int,  # S_q
        ctypes.c_int,  # S_kv
        ctypes.c_int,  # H
        ctypes.c_int,  # n_chunks
        ctypes.c_int,  # pages_per_split
        ctypes.c_int,  # n_pages_tot
        ctypes.c_int,  # n_splits
        ctypes.c_int,  # q_per_cta
        ctypes.c_int,  # h_pad
        ctypes.c_int,  # num_h_chunks
        ctypes.c_int,  # is_causal
        ctypes.c_int,  # dev_idx
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.flash_mla_splitkv_stage1_bf16.restype = ctypes.c_int

    lib.flash_mla_splitkv_stage1_bm64_bf16.argtypes = lib.flash_mla_splitkv_stage1_bf16.argtypes
    lib.flash_mla_splitkv_stage1_bm64_bf16.restype = ctypes.c_int

    lib.flash_mla_persistent_bf16.argtypes = [
        ctypes.c_void_p,  # Q_abs
        ctypes.c_void_p,  # Q_rope
        ctypes.c_void_p,  # C_kv
        ctypes.c_void_p,  # K_rope
        ctypes.c_void_p,  # Q_pos
        ctypes.c_void_p,  # Out_lat
        ctypes.c_void_p,  # LSE_out
        ctypes.c_void_p,  # Stack_O
        ctypes.c_void_p,  # Stack_LSE
        ctypes.c_void_p,  # Acc3_L2
        ctypes.c_float,  # sm_scale
        ctypes.c_int,  # B
        ctypes.c_int,  # S_q
        ctypes.c_int,  # S_kv
        ctypes.c_int,  # H
        ctypes.c_int,  # n_chunks
        ctypes.c_int,  # pages_per_split
        ctypes.c_int,  # n_pages_tot
        ctypes.c_int,  # n_splits
        ctypes.c_int,  # max_levels
        ctypes.c_int,  # q_per_cta
        ctypes.c_int,  # h_pad
        ctypes.c_int,  # num_h_chunks
        ctypes.c_int,  # num_ctas
        ctypes.c_int,  # is_causal
        ctypes.c_int,  # dev_idx
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.flash_mla_persistent_bf16.restype = ctypes.c_int

    lib.flash_mla_stage2_tree_bf16.argtypes = [
        ctypes.c_void_p,  # Part_O
        ctypes.c_void_p,  # Part_LSE
        ctypes.c_void_p,  # Out_lat
        ctypes.c_void_p,  # LSE_out
        ctypes.c_int,  # B
        ctypes.c_int,  # S_q
        ctypes.c_int,  # H
        ctypes.c_int,  # D_C
        ctypes.c_int,  # n_splits
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.flash_mla_stage2_tree_bf16.restype = ctypes.c_int

    _FLASH_MLA_LIB[sm_num] = lib
    spill_lines = [
        ln.strip()
        for ln in ptxas_stderr.splitlines()
        if "Compiling entry" in ln or "spill" in ln or "Used " in ln
    ]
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
        "ptxas_summary": spill_lines[:48],
    }
    _FLASH_MLA_META[sm_num] = meta
    return meta


def _get_f32_buf(
    cache: dict[tuple[int, int], torch.Tensor],
    dev_idx: int,
    device: torch.device,
    stream_id: int,
    needed_elems: int,
    min_elems: int = 1,
) -> torch.Tensor:
    need = max(1, needed_elems)
    if _is_stream_capturing():
        return torch.empty((need,), device=device, dtype=torch.float32)
    key = (dev_idx, stream_id)
    buf = cache.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((max(need, min_elems),), device=device, dtype=torch.float32)
        cache[key] = buf
    return buf


def _tile_geometry(block_m: int, b_size: int, s_q: int, num_heads: int) -> tuple[int, int, int, int]:
    """Return ``(q_per_cta, h_pad, num_h_chunks, q_tiles_per_b)``."""
    if num_heads < block_m:
        h_pad = 1 << (num_heads - 1).bit_length()
        q_per_cta = block_m // h_pad
        num_h_chunks = 1
        q_tiles_per_b = (s_q + q_per_cta - 1) // q_per_cta
    else:
        h_pad = block_m
        q_per_cta = 1
        num_h_chunks = (num_heads + block_m - 1) // block_m
        q_tiles_per_b = s_q * num_h_chunks
    return q_per_cta, h_pad, num_h_chunks, q_tiles_per_b


def can_use_flash_mla_cuda(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    s_split: int = 2048,
) -> bool:
    """
    Return True when ``csrc/flash_mla_absorbed_rn.cu`` supports the exact input
    shapes, dtypes, split count, and active GPU architecture (`sm_90a`/`sm_100a`).
    """
    if not (
        q_abs.is_cuda
        and q_rope.is_cuda
        and c_kv.is_cuda
        and k_rope.is_cuda
        and q_abs.dtype == torch.bfloat16
        and q_rope.dtype == torch.bfloat16
        and c_kv.dtype == torch.bfloat16
        and k_rope.dtype == torch.bfloat16
    ):
        return False
    if q_abs.ndim != 4 or q_rope.ndim != 4 or c_kv.ndim != 3 or k_rope.ndim != 3:
        return False
    d_c = q_abs.shape[-1]
    d_rope = q_rope.shape[-1]
    if d_c not in _SUPPORTED_DC or d_rope != 64:
        return False
    if c_kv.shape[-1] != d_c or k_rope.shape[-1] != 64:
        return False
    if s_split <= 0 or (s_split % 64) != 0:
        return False
    s_kv = c_kv.shape[1]
    n_splits = max(1, (s_kv + s_split - 1) // s_split) if s_kv > 0 else 1
    if n_splits > _MAX_SPLITS:
        return False
    meta = load_flash_mla_extension(q_abs.device)
    return bool(meta.get("available", False))


def flash_mla_latent_attention_cuda(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    q_pos: torch.Tensor,
    sm_scale: float,
    s_split: int = 2048,
    is_causal: bool = True,
    *,
    force_path: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute exact 0-ULP fleet-invariant absorbed MLA latent attention using
    Hopper (`sm_90a`) TMA + `wgmma` or Blackwell (`sm_100a`) TMA + `tcgen05`.

    Shapes:
      - ``q_abs``:  ``[B, S_q, H, d_c]`` (BF16, ``d_c in {128, 256, 512}``)
      - ``q_rope``: ``[B, S_q, H, 64]``  (BF16)
      - ``c_kv``:   ``[B, S_kv, d_c]``   (BF16)
      - ``k_rope``: ``[B, S_kv, 64]``    (BF16)
      - ``q_pos``:  ``[S_q]``            (int32/int64)

    Returns:
      - ``o_lat``:  ``[B, S_q, H, d_c]`` (BF16)
      - ``lse``:    ``[B, H, S_q]``      (FP32)
    """
    if force_path not in (None, "splitkv", "inkernel"):
        raise ValueError(f"force_path must be None, 'splitkv', or 'inkernel', got {force_path!r}")
    if not can_use_flash_mla_cuda(q_abs, q_rope, c_kv, k_rope, s_split):
        raise RuntimeError("flash_mla_latent_attention_cuda is unavailable for these inputs/device")

    q_abs = q_abs.contiguous()
    q_rope = q_rope.contiguous()
    c_kv = c_kv.contiguous()
    k_rope = k_rope.contiguous()
    q_pos_i32 = q_pos.to(device=q_abs.device, dtype=torch.int32).contiguous()

    b_size, s_q, num_heads, d_c = q_abs.shape
    s_kv = c_kv.shape[1]
    device = q_abs.device

    if s_q == 0 or s_kv == 0 or b_size == 0 or num_heads == 0:
        o_lat = torch.zeros((b_size, s_q, num_heads, d_c), device=device, dtype=torch.bfloat16)
        lse = torch.full((b_size, num_heads, s_q), -1.0e30, device=device, dtype=torch.float32)
        return o_lat, lse

    sm_num, num_sms = _get_dev_meta(device)
    lib = _FLASH_MLA_LIB[sm_num]
    assert lib is not None

    block_m = 128 if sm_num == 100 else 64
    n_chunks = d_c // 128
    pages_per_split = s_split // 64
    n_pages_tot = (s_kv + 63) // 64
    n_splits = max(1, (n_pages_tot + pages_per_split - 1) // pages_per_split)

    q_per_cta, h_pad, num_h_chunks, q_tiles_per_b = _tile_geometry(block_m, b_size, s_q, num_heads)
    leaf_q_tiles = b_size * q_tiles_per_b

    if force_path == "splitkv":
        use_splitkv = n_splits > 1
    elif force_path == "inkernel":
        use_splitkv = False
    else:
        use_splitkv = (n_splits > 1) and (leaf_q_tiles < 2 * num_sms)

    o_lat = torch.empty((b_size, s_q, num_heads, d_c), device=device, dtype=torch.bfloat16)
    lse = torch.empty((b_size, num_heads, s_q), device=device, dtype=torch.float32)

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = _get_raw_stream(dev_idx)
    is_causal_i = 1 if is_causal else 0

    if use_splitkv:
        use_b200_bm64 = (sm_num == 100) and (d_c == 512) and (leaf_q_tiles * n_splits <= num_sms // 2)
        if use_b200_bm64:
            q_per_cta, h_pad, num_h_chunks, _ = _tile_geometry(64, b_size, s_q, num_heads)
        part_o_elems = b_size * s_q * n_splits * num_heads * d_c
        part_lse_elems = b_size * s_q * n_splits * num_heads
        part_o = _get_f32_buf(_PART_O_BUF, dev_idx, device, stream_ptr, part_o_elems)
        part_lse = _get_f32_buf(_PART_LSE_BUF, dev_idx, device, stream_ptr, part_lse_elems)
        acc3_ptr = 0

        stage1_fn = lib.flash_mla_splitkv_stage1_bm64_bf16 if use_b200_bm64 else lib.flash_mla_splitkv_stage1_bf16
        rc = stage1_fn(
            q_abs.data_ptr(),
            q_rope.data_ptr(),
            c_kv.data_ptr(),
            k_rope.data_ptr(),
            q_pos_i32.data_ptr(),
            part_o.data_ptr(),
            part_lse.data_ptr(),
            acc3_ptr,
            float(sm_scale),
            int(b_size),
            int(s_q),
            int(s_kv),
            int(num_heads),
            int(n_chunks),
            int(pages_per_split),
            int(n_pages_tot),
            int(n_splits),
            int(q_per_cta),
            int(h_pad),
            int(num_h_chunks),
            int(is_causal_i),
            int(dev_idx),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"flash_mla_splitkv_stage1_bf16 failed with code {rc}")

        rc2 = lib.flash_mla_stage2_tree_bf16(
            part_o.data_ptr(),
            part_lse.data_ptr(),
            o_lat.data_ptr(),
            lse.data_ptr(),
            int(b_size),
            int(s_q),
            int(num_heads),
            int(d_c),
            int(n_splits),
            ctypes.c_void_p(stream_ptr),
        )
        if rc2 != 0:
            raise RuntimeError(f"flash_mla_stage2_tree_bf16 failed with code {rc2}")
        return o_lat, lse

    # Path B: Single-launch persistent in-kernel Horton-Strahler binary-tree fold
    num_ctas = min(leaf_q_tiles, num_sms)
    max_levels = max(1, (n_splits - 1).bit_length())
    stack_o_elems = num_ctas * max_levels * block_m * d_c
    stack_lse_elems = num_ctas * max_levels * block_m
    stack_o = _get_f32_buf(_STACK_O_BUF, dev_idx, device, stream_ptr, stack_o_elems)
    stack_lse = _get_f32_buf(_STACK_LSE_BUF, dev_idx, device, stream_ptr, stack_lse_elems)
    acc3_ptr = 0

    rc = lib.flash_mla_persistent_bf16(
        q_abs.data_ptr(),
        q_rope.data_ptr(),
        c_kv.data_ptr(),
        k_rope.data_ptr(),
        q_pos_i32.data_ptr(),
        o_lat.data_ptr(),
        lse.data_ptr(),
        stack_o.data_ptr(),
        stack_lse.data_ptr(),
        acc3_ptr,
        float(sm_scale),
        int(b_size),
        int(s_q),
        int(s_kv),
        int(num_heads),
        int(n_chunks),
        int(pages_per_split),
        int(n_pages_tot),
        int(n_splits),
        int(max_levels),
        int(q_per_cta),
        int(h_pad),
        int(num_h_chunks),
        int(num_ctas),
        int(is_causal_i),
        int(dev_idx),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"flash_mla_persistent_bf16 failed with code {rc}")
    return o_lat, lse


__all__ = [
    "can_use_flash_mla_cuda",
    "flash_mla_latent_attention_cuda",
    "load_flash_mla_extension",
]
