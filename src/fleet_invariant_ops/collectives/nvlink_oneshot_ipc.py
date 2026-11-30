"""
Zero-Copy Intra-Node NVLink One-Shot Canonical Butterfly AllReduce (`TP in {2, 4}`)
===================================================================================

Compiles a lightweight `nvcc -O3 -arch=<sm> --shared` CUDA IPC P2P library loaded
via `ctypes.CDLL` (zero `ninja`/`pybind11` overhead, 100% `torch.cuda.CUDAGraph`
captureable):

- Allocates double-buffered (`2 x 64 MB`, `MAX_ONESHOT_BYTES = 64 MB`) P2P buffers
  + per-block monotonic epoch flags, exchanged once at init via
  `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` + `cudaDeviceEnablePeerAccess`.
- **Fixed-Grid Lockstep Epoch**:
  Always launches a fixed grid of `MAX_BLOCKS = 128` CTAs on every call so that
  **every** CTA `bid in [0, MAX_BLOCKS)` advances `dev_block_epoch[bid]` in strict
  lockstep on every invocation — even on arbitrary mixed-size back-to-back streams
  (`16 KB -> 8 MB -> 64 B -> 4 MB`) with zero host `dist.barrier()` calls between
  them! Consequently `dev_block_epoch[0] == ... == dev_block_epoch[MAX_BLOCKS - 1]`
  and `slot = ep & 1u` is provably uniform across the entire grid and all ranks,
  with zero grid-wide cooperative barrier required and full CUDA-Graph compatibility.
- Executes ringless 1-shot (`<= 2 MB`) and 2-shot Reduce-Scatter + All-Gather
  (`> 2 MB`, up to `ONESHOT_CROSSOVER_BYTES = 64 MB`) kernels over NVLink:
    1. Vectorized `float4` copy into `self_data[ep & 1]`
    2. Per-block system-scope `fence.acq_rel.sys` + `st.release.sys` / `ld.acquire.sys`
    3. Direct NVLink P2P `ld.global.cg.v4.f32` loads + exact IEEE `.rn` FP32
       canonical binary butterfly tree (`fadd_rn(v0, v1)` for `TP=2`,
       `fadd_rn(fadd_rn(v0, v1), fadd_rn(v2, v3))` for `TP=4`)
    4. Optional fused `__float2bfloat16_rn` output store in the same kernel.
- Automatically crosses over from 1-shot (`<= 2 MB`) to 2-shot (`> 2 MB` up to
  `64 MB`), and falls back to `rabenseifner` above `64 MB` (or `allgather_bfly` /
  `rabenseifner` when P2P is unavailable or `buf_bytes` is smaller) with **0 bit flips**
  across every crossover.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist

from .canonical_allreduce import canonical_nvlink_butterfly_allreduce_fp32

MAX_BLOCKS: int = 128
MAX_ONESHOT_BYTES: int = 64 * 1024 * 1024  # 64 MB FP32 (16,777,216 floats; 1-shot <=2 MB, 2-shot <=64 MB)
ONESHOT_CROSSOVER_BYTES: int = 64 * 1024 * 1024  # Full CUDA-IPC coverage up to 64 MB

CUDA_SRC_PATH: Path = Path(__file__).resolve().parent.parent / "csrc" / "nvlink_oneshot_bfly.cu"
CUDA_SRC: str = CUDA_SRC_PATH.read_text(encoding="utf-8")
_SRC_HASH: str = hashlib.sha256(CUDA_SRC.encode("utf-8")).hexdigest()[:12]

_LIB_PATH = Path(tempfile.gettempdir()) / f"libnvlink_oneshot_bfly_{_SRC_HASH}.so"
_CDLL_CACHE: ctypes.CDLL | None = None


def compile_oneshot_library(arch: str = "sm_90", out_path: Path | None = None) -> Path:
    """Compile the CUDA IPC P2P shared library atomically via a per-PID temp file."""
    target = out_path if out_path is not None else _LIB_PATH
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = target.with_name(f".{target.name}.{os.getpid()}.tmp.so")
    try:
        proc = subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(CUDA_SRC_PATH),
                "-o",
                str(tmp_so),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling {CUDA_SRC_PATH.name}:\n{proc.stderr}")
        os.replace(tmp_so, target)
    finally:
        if tmp_so.exists():
            with contextlib.suppress(OSError):
                tmp_so.unlink()
    return target


def _get_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    global _CDLL_CACHE
    if _CDLL_CACHE is None:
        target = lib_path if lib_path is not None else _LIB_PATH
        lib = ctypes.CDLL(str(target))
        lib.oneshot_alloc_local.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.oneshot_alloc_local.restype = ctypes.c_void_p
        lib.oneshot_open_peer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.oneshot_open_peer.restype = ctypes.c_int
        lib.oneshot_is_ready.argtypes = [ctypes.c_void_p]
        lib.oneshot_is_ready.restype = ctypes.c_int
        lib.oneshot_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.oneshot_launch.restype = ctypes.c_int
        lib.oneshot_destroy.argtypes = [ctypes.c_void_p]
        lib.oneshot_destroy.restype = None
        _CDLL_CACHE = lib
    return _CDLL_CACHE


class NVLinkOneShotButterfly:
    """
    Zero-copy intra-node NVLink CUDA-IPC canonical butterfly AllReduce (`TP in {2, 4}`):
    1-shot (`<= 2 MB`) and 2-shot (`> 2 MB` up to `ONESHOT_CROSSOVER_BYTES = 64 MB`),
    with automatic bit-exact fallback to `rabenseifner` above `64 MB` (or `allgather_bfly` /
    `rabenseifner` when P2P is unavailable or `buf_bytes` is smaller).
    """

    def __init__(
        self,
        rank: int,
        tp_size: int,
        group: dist.ProcessGroup | None = None,
        buf_bytes: int = MAX_ONESHOT_BYTES,
        lib_path: Path | None = None,
    ) -> None:
        self.rank = rank
        self.tp_size = tp_size
        self.group = group
        self.buf_bytes = buf_bytes
        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self.p2p_ready = False

        if tp_size in (2, 4):
            self._lib = _get_lib(lib_path=lib_path)
            h0 = ctypes.create_string_buffer(64)
            h1 = ctypes.create_string_buffer(64)
            hf = ctypes.create_string_buffer(64)
            self._handle = self._lib.oneshot_alloc_local(rank, tp_size, buf_bytes, h0, h1, hf)
            local_pkt = (bytes(h0.raw), bytes(h1.raw), bytes(hf.raw))
            all_pkts: list[tuple[bytes, bytes, bytes]] = [None] * tp_size  # type: ignore[list-item]
            dist.all_gather_object(all_pkts, local_pkt, group=group)

            ok = bool(self._handle) and bool(self._lib.oneshot_is_ready(self._handle))
            if ok:
                for p in range(tp_size):
                    if p != rank:
                        rc = self._lib.oneshot_open_peer(
                            self._handle, p, all_pkts[p][0], all_pkts[p][1], all_pkts[p][2]
                        )
                        if rc != 0:
                            ok = False
                            break
            ok_t = torch.tensor([1 if ok else 0], device=f"cuda:{rank}", dtype=torch.int32)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=group)
            self.p2p_ready = bool(int(ok_t.item()) == 1)
            dist.barrier(group=group)

    def allreduce(
        self,
        partial_fp32: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
        out: torch.Tensor | None = None,
        force_oneshot: bool = False,
    ) -> torch.Tensor:
        """
        Bit-exact canonical butterfly AllReduce (`(p0+p1)+(p2+p3)` in IEEE `.rn` FP32):
          - Uses NVLink CUDA-IPC P2P kernel (1-shot `<= 2 MB`, 2-shot `> 2 MB`) up to
            `min(buf_bytes, ONESHOT_CROSSOVER_BYTES)` (`64 MB` default, or `<= buf_bytes` if forced).
          - Automatically crosses over to `rabenseifner` above `64 MB` (or `allgather_bfly` /
            `rabenseifner` if P2P is unavailable or `buf_bytes` is smaller) with strictly `0` bit flips.
        """
        if self.tp_size == 1:
            res = partial_fp32.to(out_dtype) if out_dtype != partial_fp32.dtype else partial_fp32
            if out is not None:
                out.copy_(res)
                return out
            return res

        assert partial_fp32.dtype == torch.float32 and partial_fp32.is_contiguous()
        n_elems = partial_fp32.numel()
        n_bytes = n_elems * 4
        limit = self.buf_bytes if force_oneshot else min(self.buf_bytes, ONESHOT_CROSSOVER_BYTES)

        if self.p2p_ready and self._lib is not None and self._handle and n_bytes <= limit:
            if out is None:
                out = torch.empty(partial_fp32.shape, device=partial_fp32.device, dtype=out_dtype)
            stream_ptr = int(torch.cuda.current_stream(partial_fp32.device).cuda_stream)
            rc = self._lib.oneshot_launch(
                self._handle,
                int(partial_fp32.data_ptr()),
                int(out.data_ptr()),
                n_elems,
                1 if out_dtype == torch.bfloat16 else 0,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"oneshot_launch failed with rc={rc}")
            return out

        algo: Literal["allgather_bfly", "rabenseifner"] = (
            "allgather_bfly" if n_bytes <= 16 * 1024 * 1024 else "rabenseifner"
        )
        res_f32 = canonical_nvlink_butterfly_allreduce_fp32(partial_fp32, group=self.group, algo=algo)
        res = res_f32.to(out_dtype) if out_dtype != torch.float32 else res_f32
        if out is not None:
            out.copy_(res)
            return out
        return res

    def close(self) -> None:
        if self._handle and self._lib is not None:
            if self.group is not None and dist.is_initialized():
                dist.barrier(group=self.group)
            self._lib.oneshot_destroy(self._handle)
            self._handle = None
