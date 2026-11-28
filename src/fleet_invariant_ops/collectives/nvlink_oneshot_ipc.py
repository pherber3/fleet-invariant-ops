"""
Zero-Copy Intra-Node NVLink One-Shot Canonical Butterfly AllReduce (`TP in {2, 4}`)
===================================================================================

Compiles a lightweight `nvcc -O3 -arch=<sm> --shared` CUDA IPC P2P library loaded
via `ctypes.CDLL` (zero `ninja`/`pybind11` overhead, 100% `torch.cuda.CUDAGraph`
captureable):

- Allocates double-buffered (`2 x 16 MB`) P2P buffers + per-block monotonic epoch
  flags, exchanged once at init via `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`
  + `cudaDeviceEnablePeerAccess`.
- **Fixed-Grid Lockstep Epoch (Mixed-Size Barrierless Safety Fix)**:
  Always launches a fixed grid of `MAX_BLOCKS = 128` CTAs on every call so that
  **every** CTA `bid in [0, MAX_BLOCKS)` advances `dev_block_epoch[bid]` in strict
  lockstep on every invocation — even on arbitrary mixed-size back-to-back streams
  (`16 KB -> 8 MB -> 64 B -> 4 MB`) with zero host `dist.barrier()` calls between
  them! Consequently `dev_block_epoch[0] == ... == dev_block_epoch[MAX_BLOCKS - 1]`
  and `slot = ep & 1u` is provably uniform across the entire grid and all ranks,
  with zero grid-wide cooperative barrier required and full CUDA-Graph compatibility.
- Executes a single ringless 1-shot kernel over NVLink:
    1. Vectorized `float4` copy into `self_data[ep & 1]`
    2. Per-block system-scope `fence.acq_rel.sys` + `st.release.sys` / `ld.acquire.sys`
    3. Direct NVLink P2P `ld.global.cg.v4.f32` loads + exact IEEE `.rn` FP32
       canonical binary butterfly tree (`fadd_rn(v0, v1)` for `TP=2`,
       `fadd_rn(fadd_rn(v0, v1), fadd_rn(v2, v3))` for `TP=4`)
    4. Optional fused `__float2bfloat16_rn` output store in the same kernel.
- Automatically crosses over to `allgather_bfly` (`8–16 MB`) / `rabenseifner`
  (`> 16 MB`) with **0 bit flips** across the crossover.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.distributed as dist

from .canonical_allreduce import canonical_nvlink_butterfly_allreduce_fp32

MAX_BLOCKS: int = 128
MAX_ONESHOT_BYTES: int = 16 * 1024 * 1024  # 16 MB FP32 (4,194,304 floats)
ONESHOT_CROSSOVER_BYTES: int = 8 * 1024 * 1024  # Crossover above 8 MB

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_TP 4
#define MAX_BLOCKS 128

struct OneShotContext {
    int rank;
    int tp;
    size_t buf_bytes;
    int p2p_ok;
    float* peer_data[2][MAX_TP];
    uint32_t* peer_flags[MAX_TP];
    uint32_t* dev_block_epoch;  // Lockstep monotonic epoch across fixed grid=MAX_BLOCKS
};

__device__ __forceinline__ float fadd_rn(float a, float b) {
    float out;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float4 fadd4_rn(float4 a, float4 b) {
    float4 r;
    r.x = fadd_rn(a.x, b.x);
    r.y = fadd_rn(a.y, b.y);
    r.z = fadd_rn(a.z, b.z);
    r.w = fadd_rn(a.w, b.w);
    return r;
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ float ld_cg_f1(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

template <int TP, int OUT_BF16>
__global__ void oneshot_bfly_kernel(
    const float* __restrict__ src,
    void* __restrict__ dst,
    size_t n_elems,
    int rank,
    float* p0_s0, float* p1_s0, float* p2_s0, float* p3_s0,
    float* p0_s1, float* p1_s1, float* p2_s1, float* p3_s1,
    uint32_t* f0, uint32_t* f1, uint32_t* f2, uint32_t* f3,
    uint32_t* __restrict__ dev_block_epoch
) {
    // Fixed grid = MAX_BLOCKS guarantees every CTA bid in [0, MAX_BLOCKS)
    // advances dev_block_epoch[bid] in strict lockstep on every call, so
    // ep and double-buffer slot (ep & 1u) can NEVER skew across mixed-size
    // barrierless streams or CUDA Graphs.
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblk = MAX_BLOCKS;

    __shared__ uint32_t s_ep;
    if (tid == 0) {
        s_ep = dev_block_epoch[bid] + 1u;
        dev_block_epoch[bid] = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const int slot = (int)(ep & 1u);

    float* pdata[4];
    if (slot == 0) {
        pdata[0] = p0_s0; pdata[1] = p1_s0; pdata[2] = p2_s0; pdata[3] = p3_s0;
    } else {
        pdata[0] = p0_s1; pdata[1] = p1_s1; pdata[2] = p2_s1; pdata[3] = p3_s1;
    }
    uint32_t* pflags[4] = {f0, f1, f2, f3};

    const size_t n_vec = n_elems >> 2;
    const size_t chunk = (n_vec + (size_t)nblk - 1) / (size_t)nblk;
    const size_t raw_lo = (size_t)bid * chunk;
    const size_t v_lo = (raw_lo < n_vec) ? raw_lo : n_vec;
    const size_t v_hi = (v_lo + chunk < n_vec) ? (v_lo + chunk) : n_vec;

    // 1. Copy src slice into local double-buffered IPC slot
    float* self_buf = pdata[rank];
    if (src != self_buf) {
        const float4* src_v4 = reinterpret_cast<const float4*>(src);
        float4* self_v4 = reinterpret_cast<float4*>(self_buf);
        for (size_t i = v_lo + tid; i < v_hi; i += blockDim.x) {
            self_v4[i] = src_v4[i];
        }
        if (bid == nblk - 1) {
            size_t tail = n_vec << 2;
            for (size_t j = tail + tid; j < n_elems; j += blockDim.x) {
                self_buf[j] = src[j];
            }
        }
    }
    __syncthreads();

    // 2. Per-block system-scope NVLink barrier (all MAX_BLOCKS CTAs participate in lockstep!)
    if (tid == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* dst_flag = pflags[p] + bid * TP + rank;
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(dst_flag), "r"(ep) : "memory");
            }
        }
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* my_flag = pflags[rank] + bid * TP + p;
                uint32_t got = 0;
                do {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_flag) : "memory");
                } while (got < ep);
            }
        }
    }
    __syncthreads();

    // 3. Direct NVLink P2P float4 reads + canonical binary butterfly tree in IEEE .rn FP32
    const float4* v0p = reinterpret_cast<const float4*>(pdata[0]);
    const float4* v1p = reinterpret_cast<const float4*>(pdata[1]);
    const float4* v2p = (TP == 4) ? reinterpret_cast<const float4*>(pdata[2]) : nullptr;
    const float4* v3p = (TP == 4) ? reinterpret_cast<const float4*>(pdata[3]) : nullptr;

    for (size_t i = v_lo + tid; i < v_hi; i += blockDim.x) {
        float4 a0 = ld_cg_f4(v0p + i);
        float4 a1 = ld_cg_f4(v1p + i);
        float4 s01 = fadd4_rn(a0, a1);
        float4 res;
        if constexpr (TP == 2) {
            res = s01;
        } else {
            float4 a2 = ld_cg_f4(v2p + i);
            float4 a3 = ld_cg_f4(v3p + i);
            float4 s23 = fadd4_rn(a2, a3);
            res = fadd4_rn(s01, s23);
        }
        if constexpr (OUT_BF16) {
            __nv_bfloat16* out16 = reinterpret_cast<__nv_bfloat16*>(dst);
            const size_t base = i << 2;
            out16[base + 0] = __float2bfloat16_rn(res.x);
            out16[base + 1] = __float2bfloat16_rn(res.y);
            out16[base + 2] = __float2bfloat16_rn(res.z);
            out16[base + 3] = __float2bfloat16_rn(res.w);
        } else {
            reinterpret_cast<float4*>(dst)[i] = res;
        }
    }

    if (bid == nblk - 1) {
        size_t tail = n_vec << 2;
        for (size_t j = tail + tid; j < n_elems; j += blockDim.x) {
            float a0 = ld_cg_f1(pdata[0] + j);
            float a1 = ld_cg_f1(pdata[1] + j);
            float res = fadd_rn(a0, a1);
            if constexpr (TP == 4) {
                float a2 = ld_cg_f1(pdata[2] + j);
                float a3 = ld_cg_f1(pdata[3] + j);
                res = fadd_rn(res, fadd_rn(a2, a3));
            }
            if constexpr (OUT_BF16) {
                reinterpret_cast<__nv_bfloat16*>(dst)[j] = __float2bfloat16_rn(res);
            } else {
                reinterpret_cast<float*>(dst)[j] = res;
            }
        }
    }
}

extern "C" {

void* oneshot_alloc_local(
    int rank, int tp, size_t buf_bytes,
    unsigned char* out_h_d0,
    unsigned char* out_h_d1,
    unsigned char* out_h_fl
) {
    if (tp != 2 && tp != 4) return nullptr;
    OneShotContext* ctx = new OneShotContext();
    memset(ctx, 0, sizeof(OneShotContext));
    ctx->rank = rank;
    ctx->tp = tp;
    ctx->buf_bytes = buf_bytes;
    ctx->p2p_ok = 1;

    cudaError_t e;
    e = cudaMalloc(&ctx->peer_data[0][rank], buf_bytes);
    if (e != cudaSuccess) { delete ctx; return nullptr; }
    e = cudaMalloc(&ctx->peer_data[1][rank], buf_bytes);
    if (e != cudaSuccess) { cudaFree(ctx->peer_data[0][rank]); delete ctx; return nullptr; }
    e = cudaMalloc(&ctx->peer_flags[rank], MAX_BLOCKS * MAX_TP * sizeof(uint32_t));
    if (e != cudaSuccess) {
        cudaFree(ctx->peer_data[0][rank]);
        cudaFree(ctx->peer_data[1][rank]);
        delete ctx;
        return nullptr;
    }
    e = cudaMalloc(&ctx->dev_block_epoch, MAX_BLOCKS * sizeof(uint32_t));
    if (e != cudaSuccess) {
        cudaFree(ctx->peer_data[0][rank]);
        cudaFree(ctx->peer_data[1][rank]);
        cudaFree(ctx->peer_flags[rank]);
        delete ctx;
        return nullptr;
    }

    cudaMemset(ctx->peer_flags[rank], 0, MAX_BLOCKS * MAX_TP * sizeof(uint32_t));
    cudaMemset(ctx->dev_block_epoch, 0, MAX_BLOCKS * sizeof(uint32_t));
    cudaDeviceSynchronize();

    cudaIpcMemHandle_t h0, h1, hf;
    if (cudaIpcGetMemHandle(&h0, ctx->peer_data[0][rank]) != cudaSuccess ||
        cudaIpcGetMemHandle(&h1, ctx->peer_data[1][rank]) != cudaSuccess ||
        cudaIpcGetMemHandle(&hf, ctx->peer_flags[rank]) != cudaSuccess) {
        ctx->p2p_ok = 0;
        return ctx;
    }
    memcpy(out_h_d0, &h0, sizeof(cudaIpcMemHandle_t));
    memcpy(out_h_d1, &h1, sizeof(cudaIpcMemHandle_t));
    memcpy(out_h_fl, &hf, sizeof(cudaIpcMemHandle_t));
    return ctx;
}

int oneshot_open_peer(
    void* handle, int peer_rank,
    const unsigned char* h_d0,
    const unsigned char* h_d1,
    const unsigned char* h_fl
) {
    OneShotContext* ctx = reinterpret_cast<OneShotContext*>(handle);
    if (!ctx || !ctx->p2p_ok) return -1;
    if (peer_rank == ctx->rank) return 0;

    int can_access = 0;
    cudaDeviceCanAccessPeer(&can_access, ctx->rank, peer_rank);
    if (!can_access) {
        ctx->p2p_ok = 0;
        return -2;
    }
    cudaError_t pe = cudaDeviceEnablePeerAccess(peer_rank, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        ctx->p2p_ok = 0;
        return -3;
    }
    cudaGetLastError();

    cudaIpcMemHandle_t i0, i1, ifl;
    memcpy(&i0, h_d0, sizeof(cudaIpcMemHandle_t));
    memcpy(&i1, h_d1, sizeof(cudaIpcMemHandle_t));
    memcpy(&ifl, h_fl, sizeof(cudaIpcMemHandle_t));

    if (cudaIpcOpenMemHandle((void**)&ctx->peer_data[0][peer_rank], i0, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess ||
        cudaIpcOpenMemHandle((void**)&ctx->peer_data[1][peer_rank], i1, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess ||
        cudaIpcOpenMemHandle((void**)&ctx->peer_flags[peer_rank], ifl, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess) {
        cudaGetLastError();
        ctx->p2p_ok = 0;
        return -4;
    }
    return 0;
}

int oneshot_is_ready(void* handle) {
    OneShotContext* ctx = reinterpret_cast<OneShotContext*>(handle);
    return (ctx && ctx->p2p_ok) ? 1 : 0;
}

int oneshot_launch(
    void* handle,
    uint64_t src_ptr,
    uint64_t dst_ptr,
    size_t n_elems,
    int out_bf16,
    uint64_t stream_ptr
) {
    OneShotContext* ctx = reinterpret_cast<OneShotContext*>(handle);
    if (!ctx || !ctx->p2p_ok) return -1;
    if (n_elems * sizeof(float) > ctx->buf_bytes) return -2;

    // Fixed grid = MAX_BLOCKS ensures lockstep epoch advancement across ALL
    // blocks even for arbitrary mixed-size barrierless kernel streams.
    constexpr int blocks = MAX_BLOCKS;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* src = reinterpret_cast<const float*>(src_ptr);
    void* dst = reinterpret_cast<void*>(dst_ptr);

    if (ctx->tp == 2) {
        if (out_bf16) {
            oneshot_bfly_kernel<2, 1><<<blocks, 256, 0, stream>>>(
                src, dst, n_elems, ctx->rank,
                ctx->peer_data[0][0], ctx->peer_data[0][1], nullptr, nullptr,
                ctx->peer_data[1][0], ctx->peer_data[1][1], nullptr, nullptr,
                ctx->peer_flags[0], ctx->peer_flags[1], nullptr, nullptr,
                ctx->dev_block_epoch
            );
        } else {
            oneshot_bfly_kernel<2, 0><<<blocks, 256, 0, stream>>>(
                src, dst, n_elems, ctx->rank,
                ctx->peer_data[0][0], ctx->peer_data[0][1], nullptr, nullptr,
                ctx->peer_data[1][0], ctx->peer_data[1][1], nullptr, nullptr,
                ctx->peer_flags[0], ctx->peer_flags[1], nullptr, nullptr,
                ctx->dev_block_epoch
            );
        }
    } else if (ctx->tp == 4) {
        if (out_bf16) {
            oneshot_bfly_kernel<4, 1><<<blocks, 256, 0, stream>>>(
                src, dst, n_elems, ctx->rank,
                ctx->peer_data[0][0], ctx->peer_data[0][1], ctx->peer_data[0][2], ctx->peer_data[0][3],
                ctx->peer_data[1][0], ctx->peer_data[1][1], ctx->peer_data[1][2], ctx->peer_data[1][3],
                ctx->peer_flags[0], ctx->peer_flags[1], ctx->peer_flags[2], ctx->peer_flags[3],
                ctx->dev_block_epoch
            );
        } else {
            oneshot_bfly_kernel<4, 0><<<blocks, 256, 0, stream>>>(
                src, dst, n_elems, ctx->rank,
                ctx->peer_data[0][0], ctx->peer_data[0][1], ctx->peer_data[0][2], ctx->peer_data[0][3],
                ctx->peer_data[1][0], ctx->peer_data[1][1], ctx->peer_data[1][2], ctx->peer_data[1][3],
                ctx->peer_flags[0], ctx->peer_flags[1], ctx->peer_flags[2], ctx->peer_flags[3],
                ctx->dev_block_epoch
            );
        }
    } else {
        return -3;
    }
    return 0;
}

void oneshot_destroy(void* handle) {
    OneShotContext* ctx = reinterpret_cast<OneShotContext*>(handle);
    if (!ctx) return;
    cudaDeviceSynchronize();
    for (int p = 0; p < ctx->tp; ++p) {
        if (p == ctx->rank) {
            if (ctx->peer_data[0][p]) cudaFree(ctx->peer_data[0][p]);
            if (ctx->peer_data[1][p]) cudaFree(ctx->peer_data[1][p]);
            if (ctx->peer_flags[p]) cudaFree(ctx->peer_flags[p]);
        } else {
            if (ctx->peer_data[0][p]) cudaIpcCloseMemHandle(ctx->peer_data[0][p]);
            if (ctx->peer_data[1][p]) cudaIpcCloseMemHandle(ctx->peer_data[1][p]);
            if (ctx->peer_flags[p]) cudaIpcCloseMemHandle(ctx->peer_flags[p]);
        }
    }
    if (ctx->dev_block_epoch) cudaFree(ctx->dev_block_epoch);
    delete ctx;
}

} // extern "C"
"""

_LIB_PATH = Path(tempfile.gettempdir()) / "libnvlink_oneshot_bfly_v3.so"
_CDLL_CACHE: Optional[ctypes.CDLL] = None


def compile_oneshot_library(arch: str = "sm_90", out_path: Optional[Path] = None) -> Path:
    """Compile the CUDA IPC P2P shared library once on rank 0 before opening."""
    target = out_path if out_path is not None else _LIB_PATH
    if target.exists():
        return target
    with tempfile.TemporaryDirectory() as td:
        cu_path = Path(td) / "nvlink_oneshot_bfly.cu"
        cu_path.write_text(CUDA_SRC, encoding="utf-8")
        tmp_so = Path(td) / target.name
        proc = subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(cu_path),
                "-o",
                str(tmp_so),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling nvlink_oneshot_bfly.cu:\n{proc.stderr}")
        os.replace(tmp_so, target)
    return target


def _get_lib(lib_path: Optional[Path] = None) -> ctypes.CDLL:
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
    Zero-copy intra-node NVLink 1-shot canonical butterfly AllReduce (`TP in {2, 4}`),
    with automatic bit-exact crossover to `allgather_bfly` / `rabenseifner` above 8 MB.
    """

    def __init__(
        self,
        rank: int,
        tp_size: int,
        group: Optional[dist.ProcessGroup] = None,
        buf_bytes: int = MAX_ONESHOT_BYTES,
        lib_path: Optional[Path] = None,
    ) -> None:
        self.rank = rank
        self.tp_size = tp_size
        self.group = group
        self.buf_bytes = buf_bytes
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: Optional[int] = None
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
        out: Optional[torch.Tensor] = None,
        force_oneshot: bool = False,
    ) -> torch.Tensor:
        """
        Bit-exact canonical butterfly AllReduce (`(p0+p1)+(p2+p3)` in IEEE `.rn` FP32):
          - Uses 1-shot NVLink P2P kernel for `<= ONESHOT_CROSSOVER_BYTES` (or `<= buf_bytes` if forced)
          - Automatically crosses over to `allgather_bfly` (`<= 16 MB`) / `rabenseifner` (`> 16 MB`)
            with strictly `0` bit flips across the crossover.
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
