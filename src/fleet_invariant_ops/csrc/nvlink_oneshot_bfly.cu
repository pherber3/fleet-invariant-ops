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

__device__ __forceinline__ uint2 ld_cg_u2(const uint2* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.cg.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint2 f4_to_bf16x4_rn(float4 r) {
    union {
        __nv_bfloat162 b2[2];
        uint2 u2;
    } conv;
    conv.b2[0] = __float22bfloat162_rn(make_float2(r.x, r.y));
    conv.b2[1] = __float22bfloat162_rn(make_float2(r.z, r.w));
    return conv.u2;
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

template <int TP, int OUT_BF16>
__global__ void twoshot_bfly_kernel(
    const float* __restrict__ src,
    void* __restrict__ dst,
    size_t n_elems,
    int rank,
    float* p0_s0, float* p1_s0, float* p2_s0, float* p3_s0,
    float* p0_s1, float* p1_s1, float* p2_s1, float* p3_s1,
    uint32_t* f0, uint32_t* f1, uint32_t* f2, uint32_t* f3,
    uint32_t* __restrict__ dev_block_epoch
) {
    // Bandwidth-optimal 2-shot Reduce-Scatter + All-Gather inside a single CUDA-IPC kernel.
    // Advances dev_block_epoch[bid] by +2 (ep1 = old+1, ep2 = old+2) so slot1 = ep1 & 1
    // and slot2 = ep2 & 1 are strictly disjoint and 100% composable with 1-shot (+1) calls.
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblk = MAX_BLOCKS;

    __shared__ uint32_t s_ep1;
    if (tid == 0) {
        uint32_t e1 = dev_block_epoch[bid] + 1u;
        s_ep1 = e1;
        dev_block_epoch[bid] = e1 + 1u;
    }
    __syncthreads();
    const uint32_t ep1 = s_ep1;
    const uint32_t ep2 = ep1 + 1u;
    const int slot1 = (int)(ep1 & 1u);
    const int slot2 = (int)(ep2 & 1u);

    float* pdata1[4];
    float* pdata2[4];
    if (slot1 == 0) {
        pdata1[0] = p0_s0; pdata1[1] = p1_s0; pdata1[2] = p2_s0; pdata1[3] = p3_s0;
        pdata2[0] = p0_s1; pdata2[1] = p1_s1; pdata2[2] = p2_s1; pdata2[3] = p3_s1;
    } else {
        pdata1[0] = p0_s1; pdata1[1] = p1_s1; pdata1[2] = p2_s1; pdata1[3] = p3_s1;
        pdata2[0] = p0_s0; pdata2[1] = p1_s0; pdata2[2] = p2_s0; pdata2[3] = p3_s0;
    }
    uint32_t* pflags[4] = {f0, f1, f2, f3};

    const size_t n_vec = n_elems >> 2;
    const size_t chunk = (n_vec + (size_t)nblk - 1) / (size_t)nblk;
    const size_t raw_lo = (size_t)bid * chunk;
    const size_t v_lo = (raw_lo < n_vec) ? raw_lo : n_vec;
    const size_t v_hi = (v_lo + chunk < n_vec) ? (v_lo + chunk) : n_vec;
    const size_t blk_len = v_hi - v_lo;
    const size_t sub_chunk = (blk_len + (size_t)TP - 1) / (size_t)TP;

    // 1. Stage local input slice into slot1
    float* self_in = pdata1[rank];
    if (src != self_in) {
        const float4* src_v4 = reinterpret_cast<const float4*>(src);
        float4* self_v4 = reinterpret_cast<float4*>(self_in);
        for (size_t i = v_lo + tid; i < v_hi; i += blockDim.x) {
            self_v4[i] = src_v4[i];
        }
        if (bid == nblk - 1) {
            size_t tail = n_vec << 2;
            for (size_t j = tail + tid; j < n_elems; j += blockDim.x) {
                self_in[j] = src[j];
            }
        }
    }
    __syncthreads();

    // 2. Per-CTA barrier #1 (ep1): guarantees all peers finished prior launch and staged slot1[v_lo..v_hi)
    if (tid == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* dst_flag = pflags[p] + bid * TP + rank;
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(dst_flag), "r"(ep1) : "memory");
            }
        }
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* my_flag = pflags[rank] + bid * TP + p;
                uint32_t got = 0;
                do {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_flag) : "memory");
                } while (got < ep1);
            }
        }
    }
    __syncthreads();

    // 3. Reduce-Scatter: rank reduces ONLY its 1/TP sub-slice of [v_lo, v_hi) using exact .rn butterfly
    const size_t r_off = (size_t)rank * sub_chunk;
    const size_t my_lo = v_lo + ((r_off < blk_len) ? r_off : blk_len);
    const size_t my_hi = (my_lo + sub_chunk < v_hi) ? (my_lo + sub_chunk) : v_hi;

    const float4* v0p = reinterpret_cast<const float4*>(pdata1[0]);
    const float4* v1p = reinterpret_cast<const float4*>(pdata1[1]);
    const float4* v2p = (TP == 4) ? reinterpret_cast<const float4*>(pdata1[2]) : nullptr;
    const float4* v3p = (TP == 4) ? reinterpret_cast<const float4*>(pdata1[3]) : nullptr;

    for (size_t i = my_lo + tid; i < my_hi; i += blockDim.x) {
        float4 a0 = ld_cg_f4(v0p + i);
        float4 a1 = ld_cg_f4(v1p + i);
        float4 s01 = fadd4_rn(a0, a1);
        float4 res;
        if constexpr (TP == 2) {
            res = s01;
        } else {
            float4 a2 = ld_cg_f4(v2p + i);
            float4 a3 = ld_cg_f4(v3p + i);
            res = fadd4_rn(s01, fadd4_rn(a2, a3));
        }
        if constexpr (OUT_BF16) {
            uint2 packed = f4_to_bf16x4_rn(res);
            reinterpret_cast<uint2*>(pdata2[rank])[i] = packed;
            reinterpret_cast<uint2*>(dst)[i] = packed;
        } else {
            reinterpret_cast<float4*>(pdata2[rank])[i] = res;
            reinterpret_cast<float4*>(dst)[i] = res;
        }
    }

    if (bid == nblk - 1 && rank == 0) {
        size_t tail = n_vec << 2;
        for (size_t j = tail + tid; j < n_elems; j += blockDim.x) {
            float a0 = ld_cg_f1(pdata1[0] + j);
            float a1 = ld_cg_f1(pdata1[1] + j);
            float res = fadd_rn(a0, a1);
            if constexpr (TP == 4) {
                float a2 = ld_cg_f1(pdata1[2] + j);
                float a3 = ld_cg_f1(pdata1[3] + j);
                res = fadd_rn(res, fadd_rn(a2, a3));
            }
            pdata2[0][j] = res;
            if constexpr (OUT_BF16) {
                reinterpret_cast<__nv_bfloat16*>(dst)[j] = __float2bfloat16_rn(res);
            } else {
                reinterpret_cast<float*>(dst)[j] = res;
            }
        }
    }
    __syncthreads();

    // 4. Per-CTA barrier #2 (ep2): reduced sub-slices in slot2 are visible across NVLink
    if (tid == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* dst_flag = pflags[p] + bid * TP + rank;
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(dst_flag), "r"(ep2) : "memory");
            }
        }
        #pragma unroll
        for (int p = 0; p < TP; ++p) {
            if (p != rank) {
                uint32_t* my_flag = pflags[rank] + bid * TP + p;
                uint32_t got = 0;
                do {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(got) : "l"(my_flag) : "memory");
                } while (got < ep2);
            }
        }
    }
    __syncthreads();

    // 5. All-Gather: fetch already-reduced sub-slices from peers (half-bandwidth uint2 when OUT_BF16!)
    #pragma unroll
    for (int p = 0; p < TP; ++p) {
        if (p != rank) {
            const size_t p_off = (size_t)p * sub_chunk;
            const size_t p_lo = v_lo + ((p_off < blk_len) ? p_off : blk_len);
            const size_t p_hi = (p_lo + sub_chunk < v_hi) ? (p_lo + sub_chunk) : v_hi;
            if constexpr (OUT_BF16) {
                const uint2* peer_u2 = reinterpret_cast<const uint2*>(pdata2[p]);
                uint2* dst_u2 = reinterpret_cast<uint2*>(dst);
                for (size_t i = p_lo + tid; i < p_hi; i += blockDim.x) {
                    dst_u2[i] = ld_cg_u2(peer_u2 + i);
                }
            } else {
                const float4* peer_f4 = reinterpret_cast<const float4*>(pdata2[p]);
                float4* dst_f4 = reinterpret_cast<float4*>(dst);
                for (size_t i = p_lo + tid; i < p_hi; i += blockDim.x) {
                    dst_f4[i] = ld_cg_f4(peer_f4 + i);
                }
            }
        }
    }
    if (bid == nblk - 1 && rank != 0) {
        size_t tail = n_vec << 2;
        for (size_t j = tail + tid; j < n_elems; j += blockDim.x) {
            float res = ld_cg_f1(pdata2[0] + j);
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
    // Switch from latency-optimal 1-shot to bandwidth-optimal 2-shot (Reduce-Scatter + All-Gather) above 2 MB
    const bool use_twoshot = (n_elems * sizeof(float)) > (2ULL * 1024ULL * 1024ULL);

    if (ctx->tp == 2) {
        if (use_twoshot) {
            if (out_bf16) {
                twoshot_bfly_kernel<2, 1><<<blocks, 256, 0, stream>>>(
                    src, dst, n_elems, ctx->rank,
                    ctx->peer_data[0][0], ctx->peer_data[0][1], nullptr, nullptr,
                    ctx->peer_data[1][0], ctx->peer_data[1][1], nullptr, nullptr,
                    ctx->peer_flags[0], ctx->peer_flags[1], nullptr, nullptr,
                    ctx->dev_block_epoch
                );
            } else {
                twoshot_bfly_kernel<2, 0><<<blocks, 256, 0, stream>>>(
                    src, dst, n_elems, ctx->rank,
                    ctx->peer_data[0][0], ctx->peer_data[0][1], nullptr, nullptr,
                    ctx->peer_data[1][0], ctx->peer_data[1][1], nullptr, nullptr,
                    ctx->peer_flags[0], ctx->peer_flags[1], nullptr, nullptr,
                    ctx->dev_block_epoch
                );
            }
        } else if (out_bf16) {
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
        if (use_twoshot) {
            if (out_bf16) {
                twoshot_bfly_kernel<4, 1><<<blocks, 256, 0, stream>>>(
                    src, dst, n_elems, ctx->rank,
                    ctx->peer_data[0][0], ctx->peer_data[0][1], ctx->peer_data[0][2], ctx->peer_data[0][3],
                    ctx->peer_data[1][0], ctx->peer_data[1][1], ctx->peer_data[1][2], ctx->peer_data[1][3],
                    ctx->peer_flags[0], ctx->peer_flags[1], ctx->peer_flags[2], ctx->peer_flags[3],
                    ctx->dev_block_epoch
                );
            } else {
                twoshot_bfly_kernel<4, 0><<<blocks, 256, 0, stream>>>(
                    src, dst, n_elems, ctx->rank,
                    ctx->peer_data[0][0], ctx->peer_data[0][1], ctx->peer_data[0][2], ctx->peer_data[0][3],
                    ctx->peer_data[1][0], ctx->peer_data[1][1], ctx->peer_data[1][2], ctx->peer_data[1][3],
                    ctx->peer_flags[0], ctx->peer_flags[1], ctx->peer_flags[2], ctx->peer_flags[3],
                    ctx->dev_block_epoch
                );
            }
        } else if (out_bf16) {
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
