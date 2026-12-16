// ============================================================================
// Streaming Horton-Strahler (`ctz(s + 1)`) S=16 FP32 Butterfly CUDA/PTX GEMM
// + SwapAB F2-Repair Micro-Kernel (`sm_90a` Hopper & `sm_100a` Blackwell)
// ============================================================================
// True zero-stack, zero-spill speed-of-light CUDA/PTX implementation:
//   1. Blackwell (`sm_100a`) Continuous-TMA `tcgen05.mma` Strahler GEMM:
//        - Mode 0: BM=128, BN=128, 192 threads (6 warps -> ~121 regs/thr, 0 STACK, 0 SPILLS!),
//          512 TMEM cols (Ping + Pong + stk0 + stk1), 6 TMA stages (192 KiB) + 10 KiB epi SMEM = 202.5 KiB,
//          stk2/stk3 (only 3 R/W per tile at S=16) in per-CTA L2-resident slice (18.5 MiB / 128 MiB L2)!
//        - Mode 1: BM=128, BN=64, 192 threads, 5 TMA stages + stk3 SMEM,
//          256 TMEM cols (Ping + Pong + stk1 + stk2), stk0 in RF -> 196 regs, 0 STACK, 0 SPILLS!
//   2. Hopper (`sm_90a`) Persistent TMA `wgmma.m64n128k16` Strahler GEMM:
//        - Mode 0: BM=128, BN=128, 256 threads (8 warps = 2 Consumer WGs -> 255 regs/thr),
//          inline warp-0 pipelined TMA (5 stages = 160 KiB!), acc + stk0 = 128 regs in RF,
//          stk1 in SMEM (64 KiB, reused for epilogue = 224.5 KiB), stk2/stk3 in per-CTA
//          L2-resident slice (16.5 MiB / 50 MiB L2, 3 R/W per tile) -> 0 STACK, 0 SPILLS!
//        - Mode 1: BM=64, BN=128, 160 threads (5 warps = 1 Consumer WG + 1 TMA warp -> 255 regs/thr),
//          acc + stk0 = 128 regs in RF, 5 TMA stages (120 KiB) + stk1/stk2/stk3 in SMEM (96 KiB)
//          = 216.5 KiB (0 L2/HBM scratch) -> 0 STACK, 0 SPILLS!
//   3. Single-Launch L2-Semaphore Parallel Split-K Butterfly (`mma.sync.m16n8k16`)
//      with 2-stage `cp.async`, vectorized `float2`/`float4` `.cg` L2 access, and
//      pure-register `float4 s0..s3` Horton-Strahler fold (0 stack, 0 spills!)
//      for small decode M <= 32 and arbitrary K (K=1152, K=4128, odd K), plus
//      zero-workspace Strahler generic fallback for large M with unaligned K.
//   4. Physical H100 SwapAB (`M=64, N=16`) `wgmma.m64n16k16` Row-Reduction
//      F2-Repair Silicon Probe (`fence.proxy.async.shared::cta` -> 0/16,000 flips).
// ============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace {

// ----------------------------------------------------------------------------
// Common PTX Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    uint32_t addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ float fadd_rn(float a, float b) {
    float out;
    asm volatile("add.rn.f32 %0, %1, %2;\n" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float4 fadd4_rn(float4 a, float4 b) {
    return make_float4(fadd_rn(a.x, b.x), fadd_rn(a.y, b.y), fadd_rn(a.z, b.z), fadd_rn(a.w, b.w));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float neg_zero_f32() {
    return __int_as_float(0x80000000);
}

__device__ __forceinline__ int ctz_pos(int x) {
    return __ffs(x) - 1;
}

__device__ __forceinline__ void decode_tile(
    int tile_id, int num_pid_m, int num_pid_n, int& pid_m, int& pid_n
) {
    constexpr int GROUP_M = 8;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = tile_id / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = num_pid_m - first_pid_m;
    if (group_size_m > GROUP_M) group_size_m = GROUP_M;
    pid_m = first_pid_m + (tile_id % group_size_m);
    pid_n = (tile_id % num_pid_in_group) / group_size_m;
}

#if defined(FIO_TARGET_SM90) || defined(FIO_TARGET_SM100)
__device__ __forceinline__ bool elect_one() {
    uint32_t pred = 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xFFFFFFFF;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred));
    return pred != 0;
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_addr), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_addr), "r"(tx_bytes));
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mbar_addr));
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, uint32_t phase) {
    asm volatile(
        "{\n"
        "  .reg .pred complete;\n"
        "waitLoop_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 complete, [%0], %1;\n"
        "  @!complete bra.uni waitLoop_%=;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase));
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint32_t mbar_addr
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(smem_dst), "l"(tmap), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void smem_load_fadd_4f(
    uint32_t addr, float& v0, float& v1, float& v2, float& v3
) {
    asm volatile(
        "{\n"
        "  .reg .f32 t0, t1, t2, t3;\n"
        "  ld.shared.v4.f32 {t0, t1, t2, t3}, [%4];\n"
        "  add.rn.f32 %0, t0, %0;\n"
        "  add.rn.f32 %1, t1, %1;\n"
        "  add.rn.f32 %2, t2, %2;\n"
        "  add.rn.f32 %3, t3, %3;\n"
        "}\n"
        : "+f"(v0), "+f"(v1), "+f"(v2), "+f"(v3)
        : "r"(addr));
}

__device__ __forceinline__ void smem_store_32f_u32(uint32_t base_u32, int local_tid, const float v[32]) {
    uint32_t addr = base_u32 + (uint32_t)(local_tid * 16);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        asm volatile(
            "st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
            :: "r"(addr + (uint32_t)(j * 2048)),
               "f"(v[4*j]), "f"(v[4*j+1]), "f"(v[4*j+2]), "f"(v[4*j+3])
            : "memory");
    }
}

__device__ __forceinline__ void smem_load_fadd_32f_u32(uint32_t base_u32, int local_tid, float v[32]) {
    uint32_t addr = base_u32 + (uint32_t)(local_tid * 16);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        smem_load_fadd_4f(addr + (uint32_t)(j * 2048), v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
    }
}
#endif

static bool encode_tmap_2d(
    CUtensorMap* tmap,
    const void* ptr,
    uint64_t dim0, uint64_t dim1,
    uint32_t box0, uint32_t box1
) {
    uint64_t gdim[2] = {dim0, dim1};
    uint64_t gstride[1] = {dim0 * 2ULL};
    uint32_t bdim[2] = {box0, box1};
    uint32_t estr[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        tmap,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        const_cast<void*>(ptr),
        gdim,
        gstride,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    return r == CUDA_SUCCESS;
}

// ============================================================================
// SECTION 1: Blackwell (`sm_100a`) Continuous-TMA `tcgen05.mma` Strahler GEMM
// ============================================================================
#ifdef FIO_TARGET_SM100

template <int TMEM_COLS>
__device__ __forceinline__ void tcgen05_alloc(uint32_t smem_out_addr) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 :: "r"(smem_out_addr), "n"(TMEM_COLS) : "memory");
}

__device__ __forceinline__ void tcgen05_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}

template <int TMEM_COLS>
__device__ __forceinline__ void tcgen05_dealloc(uint32_t tmem_base) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
                 :: "r"(tmem_base), "n"(TMEM_COLS) : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mbar_addr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                 :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_mma_bf16(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, %4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f16 [%0 + 0], %1, %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
}

__device__ __forceinline__ void tcgen05_ld_x32(uint32_t tmem_addr, float r[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32 + 0];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
          "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
          "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
          "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
          "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
          "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
          "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
        : "r"(tmem_addr) : "memory");
}

__device__ __forceinline__ void tcgen05_st_x32(uint32_t tmem_addr, const float r[32]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%32 + 0], "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};\n"
        "tcgen05.wait::st.sync.aligned;\n"
        :: "f"(r[0]),  "f"(r[1]),  "f"(r[2]),  "f"(r[3]),
           "f"(r[4]),  "f"(r[5]),  "f"(r[6]),  "f"(r[7]),
           "f"(r[8]),  "f"(r[9]),  "f"(r[10]), "f"(r[11]),
           "f"(r[12]), "f"(r[13]), "f"(r[14]), "f"(r[15]),
           "f"(r[16]), "f"(r[17]), "f"(r[18]), "f"(r[19]),
           "f"(r[20]), "f"(r[21]), "f"(r[22]), "f"(r[23]),
           "f"(r[24]), "f"(r[25]), "f"(r[26]), "f"(r[27]),
           "f"(r[28]), "f"(r[29]), "f"(r[30]), "f"(r[31]),
           "r"(tmem_addr) : "memory");
}

__device__ __forceinline__ constexpr uint32_t make_tcgen05_idesc(int M_mma, int N_mma, int b_maj) {
    return (1u << 4) | (1u << 7) | (1u << 10) | (0u << 15) |
           ((uint32_t)b_maj << 16) |
           (((uint32_t)(N_mma >> 3) & 0x3Fu) << 17) |
           (((uint32_t)(M_mma >> 4) & 0x1Fu) << 24);
}

// Zero-stack, zero-spill B200 Strahler fold for non-final slab (`merges >= 1`):
//   stk0 in RF, stk1/stk2 in TMEM, stk3 in SMEM (written once at s=7, read once at s=15)!
__device__ __forceinline__ void b200_fold_nonlast_chunk32(
    uint32_t tmem_slab,
    bool empty_slab,
    const float stk0[32],
    uint32_t tmem_s1,
    uint32_t tmem_s2,
    uint32_t stk3_smem_u32,
    int local_tid,
    int merges
) {
    float cur[32];
    if (empty_slab) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) cur[j] = 0.0f;
    } else {
        tcgen05_ld_x32(tmem_slab, cur);
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) cur[j] = fadd_rn(stk0[j], cur[j]);

    if (merges >= 2) {
        float tmp[32];
        tcgen05_ld_x32(tmem_s1, tmp);
        #pragma unroll
        for (int j = 0; j < 32; ++j) cur[j] = fadd_rn(tmp[j], cur[j]);
    }
    if (merges >= 3) {
        float tmp[32];
        tcgen05_ld_x32(tmem_s2, tmp);
        #pragma unroll
        for (int j = 0; j < 32; ++j) cur[j] = fadd_rn(tmp[j], cur[j]);
    }

    if (merges == 1) {
        tcgen05_st_x32(tmem_s1, cur);
    } else if (merges == 2) {
        tcgen05_st_x32(tmem_s2, cur);
    } else if (merges == 3) {
        smem_store_32f_u32(stk3_smem_u32, local_tid, cur);
    }
}

__device__ __forceinline__ void b200_load_last_stage1_chunk32(
    uint32_t tmem_slab,
    bool empty_slab,
    float stk0[32],
    int merges
) {
    if (empty_slab) {
        if (merges >= 1) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) stk0[j] = fadd_rn(stk0[j], 0.0f);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) stk0[j] = 0.0f;
        }
    } else {
        float cur[32];
        tcgen05_ld_x32(tmem_slab, cur);
        if (merges >= 1) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) stk0[j] = fadd_rn(stk0[j], cur[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) stk0[j] = cur[j];
        }
    }
}

__device__ __forceinline__ void b200_finish_last_chunk32(
    float stk0[32],
    uint32_t tmem_s1,
    uint32_t tmem_s2,
    uint32_t stk3_smem_u32,
    int local_tid,
    int merges
) {
    if (merges >= 2) {
        float tmp[32];
        tcgen05_ld_x32(tmem_s1, tmp);
        #pragma unroll
        for (int j = 0; j < 32; ++j) stk0[j] = fadd_rn(tmp[j], stk0[j]);
    }
    if (merges >= 3) {
        float tmp[32];
        tcgen05_ld_x32(tmem_s2, tmp);
        #pragma unroll
        for (int j = 0; j < 32; ++j) stk0[j] = fadd_rn(tmp[j], stk0[j]);
    }
    if (merges >= 4) {
        smem_load_fadd_32f_u32(stk3_smem_u32, local_tid, stk0);
    }
}

template <int BAR_ID>
__device__ __forceinline__ void b200_store_chunk32(
    const float vals[32],
    uint8_t* __restrict__ epi_smem_raw,  // reuses 32 KiB stk1 slice (>= 10240 B)
    void* __restrict__ C_raw,
    const __nv_bfloat16* __restrict__ bias,
    int out_fp32,
    int local_tid, int tile_row0, int col0, int M, int N
) {
    asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
    if (!out_fp32) {
        __nv_bfloat16* epi_smem = reinterpret_cast<__nv_bfloat16*>(epi_smem_raw);
        __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
        uint32_t* smem_row = reinterpret_cast<uint32_t*>(epi_smem + local_tid * 40);
        #pragma unroll
        for (int k = 0; k < 32; k += 2) {
            float a = vals[k];
            float b = vals[k + 1];
            if (bias != nullptr) {
                if (col0 + k < N)     a = fadd_rn(a, __bfloat162float(bias[col0 + k]));
                if (col0 + k + 1 < N) b = fadd_rn(b, __bfloat162float(bias[col0 + k + 1]));
            }
            smem_row[k >> 1] = pack_bf16x2(a, b);
        }
        asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");

        const int quad_row = local_tid >> 2;
        const int quad_col = (local_tid & 3) * 8;
        #pragma unroll
        for (int r_blk = 0; r_blk < 128; r_blk += 32) {
            int r = r_blk + quad_row;
            int gr = tile_row0 + r;
            int gc = col0 + quad_col;
            if (gr < M) {
                if (gc + 8 <= N) {
                    uint4 v = *reinterpret_cast<const uint4*>(epi_smem + r * 40 + quad_col);
                    *reinterpret_cast<uint4*>(C + (int64_t)gr * N + gc) = v;
                } else {
                    for (int j = 0; j < 8 && gc + j < N; ++j) {
                        C[(int64_t)gr * N + gc + j] = epi_smem[r * 40 + quad_col + j];
                    }
                }
            }
        }
        asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
    } else {
        float* epi_smem = reinterpret_cast<float*>(epi_smem_raw);
        float* C = reinterpret_cast<float*>(C_raw);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int c_off = half * 16;
            float* smem_row = epi_smem + local_tid * 20;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float v = vals[c_off + k];
                if (bias != nullptr && col0 + c_off + k < N) {
                    v = fadd_rn(v, __bfloat162float(bias[col0 + c_off + k]));
                }
                smem_row[k] = v;
            }
            asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");

            const int quad_row = local_tid >> 2;
            const int quad_col = (local_tid & 3) * 4;
            #pragma unroll
            for (int r_blk = 0; r_blk < 128; r_blk += 32) {
                int r = r_blk + quad_row;
                int gr = tile_row0 + r;
                int gc = col0 + c_off + quad_col;
                if (gr < M) {
                    if (gc + 4 <= N) {
                        float4 v = *reinterpret_cast<const float4*>(epi_smem + r * 20 + quad_col);
                        *reinterpret_cast<float4*>(C + (int64_t)gr * N + gc) = v;
                    } else {
                        for (int j = 0; j < 4 && gc + j < N; ++j) {
                            C[(int64_t)gr * N + gc + j] = epi_smem[r * 20 + quad_col + j];
                        }
                    }
                }
            }
            asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
        }
    }
}

__device__ __forceinline__ void gmem_store_32f_wb(float* base, int local_tid, const float v[32]) {
    float* ptr = base + local_tid * 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        asm volatile(
            "st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};\n"
            :: "l"(ptr + j * 512),
               "f"(v[4*j]), "f"(v[4*j+1]), "f"(v[4*j+2]), "f"(v[4*j+3])
            : "memory");
    }
}

__device__ __forceinline__ void gmem_load_fadd_32f_ca(const float* base, int local_tid, float v[32]) {
    const float* ptr = base + local_tid * 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        asm volatile(
            "{\n"
            "  .reg .f32 t0, t1, t2, t3;\n"
            "  ld.global.ca.v4.f32 {t0, t1, t2, t3}, [%4];\n"
            "  add.rn.f32 %0, t0, %0;\n"
            "  add.rn.f32 %1, t1, %1;\n"
            "  add.rn.f32 %2, t2, %2;\n"
            "  add.rn.f32 %3, t3, %3;\n"
            "}\n"
            : "+f"(v[4*j]), "+f"(v[4*j+1]), "+f"(v[4*j+2]), "+f"(v[4*j+3])
            : "l"(ptr + j * 512));
    }
}

// B200 Mode 0: BM=128, BN=128, 192 threads (6 warps -> ~121 regs/thr, 0 stack, 0 spills!)
//   - 512 TMEM cols: Ping (0..127) + Pong (128..255) + stk0 (256..383) + stk1 (384..511)
//   - SMEM: 6 FULL TMA stages (192 KiB!) + dedicated 10 KiB epi_smem + mbar = 202.5/227 KiB!
//   - stk2/stk3 (only 3 writes + 3 reads per tile at S=16) in per-CTA L2-resident slice (18.5 / 128 MiB L2)
template <int NUM_STAGES, bool B_TRANSPOSED>
__global__ __launch_bounds__(192, 1)
void b200_strahler_128x128_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    void* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ l2_stk,
    int M, int N, int K,
    int n_slabs, int slab_tiles, int out_fp32, int num_grid_ctas
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int A_BYTES = BM * BK * 2;
    constexpr int B_BYTES = BK * BN * 2;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES; // 32768 B
    constexpr int EPI_BYTES = 10240;               // 128 * 40 * 2 (BF16) == 128 * 20 * 4 (FP32)
    constexpr int TMEM_COLS = 512;
    constexpr uint32_t IDESC = make_tcgen05_idesc(BM, BN, B_TRANSPOSED ? 0 : 1);

    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t smem_base_u32 = smem_u32(smem);
    uint8_t* epi_smem            = smem + NUM_STAGES * STAGE_BYTES;
    uint64_t* mbar_ptr           = reinterpret_cast<uint64_t*>(epi_smem + EPI_BYTES);
    uint64_t* full_mbar          = mbar_ptr;
    uint64_t* empty_mbar         = mbar_ptr + NUM_STAGES;
    uint64_t* slab_full          = mbar_ptr + 2 * NUM_STAGES;
    uint64_t* slab_empty         = mbar_ptr + 2 * NUM_STAGES + 2;
    uint32_t* tmem_smem          = reinterpret_cast<uint32_t*>(mbar_ptr + 2 * NUM_STAGES + 4);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    if (tid == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            mbar_init(smem_u32(&full_mbar[i]), 1);
            mbar_init(smem_u32(&empty_mbar[i]), 1);
        }
        for (int i = 0; i < 2; ++i) {
            mbar_init(smem_u32(&slab_full[i]), 1);
            mbar_init(smem_u32(&slab_empty[i]), 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp_id == 0) {
        tcgen05_alloc<TMEM_COLS>(smem_u32(tmem_smem));
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_smem;
    if (warp_id == 0) {
        tcgen05_relinquish();
    }

    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int k_tiles   = (K + BK - 1) / BK;
    const int num_tiles = num_pid_m * num_pid_n;
    const int start_pid = blockIdx.x;

    if (warp_id == 4) {
        if (elect_one()) {
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                int pid_m, pid_n;
                decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
                int offs_m = pid_m * BM;
                int offs_n = pid_n * BN;

                for (int ki = 0; ki < k_tiles; ++ki) {
                    int offs_k = ki * BK;
                    mbar_wait(smem_u32(&empty_mbar[stage]), empty_phase);
                    uint32_t fbar = smem_u32(&full_mbar[stage]);
                    mbar_arrive_expect_tx(fbar, STAGE_BYTES);

                    uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                    uint32_t sb = sa + A_BYTES;
                    tma_load_2d(sa, &tmap_a, offs_k, offs_m, fbar);

                    if constexpr (!B_TRANSPOSED) {
                        tma_load_2d(sb + 0,    &tmap_b, offs_n + 0,  offs_k, fbar);
                        tma_load_2d(sb + 8192, &tmap_b, offs_n + 64, offs_k, fbar);
                    } else {
                        tma_load_2d(sb, &tmap_b, offs_k, offs_n, fbar);
                    }

                    stage += 1;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        empty_phase ^= 1u;
                    }
                }
            }
        }
    } else if (warp_id == 5) {
        if (elect_one()) {
            int stage = 0;
            uint32_t full_phase = 0;
            int slot = 0;
            uint32_t slab_empty_phase = 1;

            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                for (int s = 0; s < n_slabs; ++s) {
                    int ki_start = s * slab_tiles;
                    int ki_end = ki_start + slab_tiles;
                    if (ki_end > k_tiles) ki_end = k_tiles;

                    mbar_wait(smem_u32(&slab_empty[slot]), slab_empty_phase);
                    uint32_t tmem_d = tmem_base + (uint32_t)(slot * BN);

                    for (int ki = ki_start; ki < ki_end; ++ki) {
                        mbar_wait(smem_u32(&full_mbar[stage]), full_phase);
                        uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                        uint32_t sb = sa + A_BYTES;
                        uint64_t a_base = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        uint64_t b_base = B_TRANSPOSED
                            ? (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404000000000ULL)
                            : (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404002000000ULL);
                        constexpr uint64_t B_STEP = B_TRANSPOSED ? 2ULL : 128ULL;

                        int enable_d = (ki == ki_start) ? 0 : 1;
                        tcgen05_mma_bf16(tmem_d, a_base + 0ULL, b_base + 0ULL * B_STEP, IDESC, enable_d);
                        tcgen05_mma_bf16(tmem_d, a_base + 2ULL, b_base + 1ULL * B_STEP, IDESC, 1);
                        tcgen05_mma_bf16(tmem_d, a_base + 4ULL, b_base + 2ULL * B_STEP, IDESC, 1);
                        tcgen05_mma_bf16(tmem_d, a_base + 6ULL, b_base + 3ULL * B_STEP, IDESC, 1);

                        tcgen05_commit(smem_u32(&empty_mbar[stage]));

                        stage += 1;
                        if (stage == NUM_STAGES) {
                            stage = 0;
                            full_phase ^= 1u;
                        }
                    }
                    tcgen05_commit(smem_u32(&slab_full[slot]));
                    slot ^= 1;
                    if (slot == 0) slab_empty_phase ^= 1u;
                }
            }
        }
    } else {
        const uint32_t tmem_warp_off = ((uint32_t)(warp_id * 32)) << 16;
        const uint32_t tmem_s0_base  = tmem_base + tmem_warp_off + 256u;
        const uint32_t tmem_s1_base  = tmem_base + tmem_warp_off + 384u;
        float* my_l2_stk2 = l2_stk + (int64_t)start_pid * 32768;
        float* my_l2_stk3 = my_l2_stk2 + 16384;

        int slot = 0;
        uint32_t slab_full_phase = 0;

        for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
            int pid_m, pid_n;
            decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
            int tile_row0 = pid_m * BM;
            int col_base  = pid_n * BN;

            for (int s = 0; s < n_slabs; ++s) {
                mbar_wait(smem_u32(&slab_full[slot]), slab_full_phase);
                uint32_t tmem_slab = tmem_base + tmem_warp_off + (uint32_t)(slot * BN);
                bool empty_slab = (s * slab_tiles >= k_tiles);
                int merges = ctz_pos(s + 1);
                bool is_last = (s == n_slabs - 1);

                #pragma unroll 1
                for (int ch = 0; ch < 4; ++ch) {
                    uint32_t col_off = (uint32_t)(ch * 32);
                    int64_t  l2_off  = (int64_t)ch * 4096;
                    float cur[32];
                    if (empty_slab) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) cur[j] = 0.0f;
                    } else {
                        tcgen05_ld_x32(tmem_slab + col_off, cur);
                    }
                    if (merges >= 1) {
                        float tmp[32];
                        tcgen05_ld_x32(tmem_s0_base + col_off, tmp);
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) cur[j] = fadd_rn(tmp[j], cur[j]);
                    }
                    if (merges >= 2) {
                        float tmp[32];
                        tcgen05_ld_x32(tmem_s1_base + col_off, tmp);
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) cur[j] = fadd_rn(tmp[j], cur[j]);
                    }
                    if (merges >= 3) {
                        gmem_load_fadd_32f_ca(my_l2_stk2 + l2_off, tid, cur);
                    }
                    if (merges >= 4) {
                        gmem_load_fadd_32f_ca(my_l2_stk3 + l2_off, tid, cur);
                    }

                    if (is_last) {
                        b200_store_chunk32<1>(cur, epi_smem, C, bias, out_fp32, tid, tile_row0, col_base + ch * 32, M, N);
                    } else if (merges == 0) {
                        tcgen05_st_x32(tmem_s0_base + col_off, cur);
                    } else if (merges == 1) {
                        tcgen05_st_x32(tmem_s1_base + col_off, cur);
                    } else if (merges == 2) {
                        gmem_store_32f_wb(my_l2_stk2 + l2_off, tid, cur);
                    } else if (merges == 3) {
                        gmem_store_32f_wb(my_l2_stk3 + l2_off, tid, cur);
                    }
                }

                asm volatile("bar.sync 1, 128;\n" ::: "memory");
                if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                slot ^= 1;
                if (slot == 0) slab_full_phase ^= 1u;
            }
        }
    }

    __syncthreads();
    if (warp_id == 0) {
        tcgen05_dealloc<TMEM_COLS>(tmem_base);
    }
}

// B200 Mode 1: BM=128, BN=64, 192 threads (255 regs/thr, 0 stack, 0 spills!)
template <int NUM_STAGES, bool B_TRANSPOSED>
__global__ __launch_bounds__(192, 1)
void b200_strahler_128x64_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    void* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N, int K,
    int n_slabs, int slab_tiles, int out_fp32, int num_grid_ctas
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int A_BYTES = BM * BK * 2;
    constexpr int B_BYTES = BK * BN * 2;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int STK3_BYTES = 32768;
    constexpr int TMEM_COLS = 256;
    constexpr uint32_t IDESC = make_tcgen05_idesc(BM, BN, B_TRANSPOSED ? 0 : 1);

    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t smem_base_u32 = smem_u32(smem);
    const uint32_t stk3_base_u32 = smem_base_u32 + (uint32_t)(NUM_STAGES * STAGE_BYTES);
    uint8_t* epi_smem            = smem + NUM_STAGES * STAGE_BYTES;
    uint64_t* mbar_ptr           = reinterpret_cast<uint64_t*>(epi_smem + STK3_BYTES);
    uint64_t* full_mbar          = mbar_ptr;
    uint64_t* empty_mbar         = mbar_ptr + NUM_STAGES;
    uint64_t* slab_full          = mbar_ptr + 2 * NUM_STAGES;
    uint64_t* slab_empty         = mbar_ptr + 2 * NUM_STAGES + 2;
    uint32_t* tmem_smem          = reinterpret_cast<uint32_t*>(mbar_ptr + 2 * NUM_STAGES + 4);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    if (tid == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            mbar_init(smem_u32(&full_mbar[i]), 1);
            mbar_init(smem_u32(&empty_mbar[i]), 1);
        }
        for (int i = 0; i < 2; ++i) {
            mbar_init(smem_u32(&slab_full[i]), 1);
            mbar_init(smem_u32(&slab_empty[i]), 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp_id == 0) {
        tcgen05_alloc<TMEM_COLS>(smem_u32(tmem_smem));
    }
    __syncthreads();
    const uint32_t tmem_base = *tmem_smem;
    if (warp_id == 0) {
        tcgen05_relinquish();
    }

    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int k_tiles   = (K + BK - 1) / BK;
    const int num_tiles = num_pid_m * num_pid_n;
    const int start_pid = blockIdx.x;

    if (warp_id == 4) {
        if (elect_one()) {
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                int pid_m, pid_n;
                decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
                int offs_m = pid_m * BM;
                int offs_n = pid_n * BN;

                for (int ki = 0; ki < k_tiles; ++ki) {
                    int offs_k = ki * BK;
                    mbar_wait(smem_u32(&empty_mbar[stage]), empty_phase);
                    uint32_t fbar = smem_u32(&full_mbar[stage]);
                    mbar_arrive_expect_tx(fbar, STAGE_BYTES);

                    uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                    uint32_t sb = sa + A_BYTES;
                    tma_load_2d(sa, &tmap_a, offs_k, offs_m, fbar);
                    if constexpr (!B_TRANSPOSED) {
                        tma_load_2d(sb, &tmap_b, offs_n, offs_k, fbar);
                    } else {
                        tma_load_2d(sb, &tmap_b, offs_k, offs_n, fbar);
                    }

                    stage += 1;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        empty_phase ^= 1u;
                    }
                }
            }
        }
    } else if (warp_id == 5) {
        if (elect_one()) {
            int stage = 0;
            uint32_t full_phase = 0;
            int slot = 0;
            uint32_t slab_empty_phase = 1;

            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                for (int s = 0; s < n_slabs; ++s) {
                    int ki_start = s * slab_tiles;
                    int ki_end = ki_start + slab_tiles;
                    if (ki_end > k_tiles) ki_end = k_tiles;

                    mbar_wait(smem_u32(&slab_empty[slot]), slab_empty_phase);
                    uint32_t tmem_d = tmem_base + (uint32_t)(slot * BN);

                    for (int ki = ki_start; ki < ki_end; ++ki) {
                        mbar_wait(smem_u32(&full_mbar[stage]), full_phase);
                        uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                        uint32_t sb = sa + A_BYTES;
                        uint64_t a_base = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        uint64_t b_base = B_TRANSPOSED
                            ? (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404000000000ULL)
                            : (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404002000000ULL);
                        constexpr uint64_t B_STEP = B_TRANSPOSED ? 2ULL : 128ULL;

                        int enable_d = (ki == ki_start) ? 0 : 1;
                        tcgen05_mma_bf16(tmem_d, a_base + 0ULL, b_base + 0ULL * B_STEP, IDESC, enable_d);
                        tcgen05_mma_bf16(tmem_d, a_base + 2ULL, b_base + 1ULL * B_STEP, IDESC, 1);
                        tcgen05_mma_bf16(tmem_d, a_base + 4ULL, b_base + 2ULL * B_STEP, IDESC, 1);
                        tcgen05_mma_bf16(tmem_d, a_base + 6ULL, b_base + 3ULL * B_STEP, IDESC, 1);

                        tcgen05_commit(smem_u32(&empty_mbar[stage]));

                        stage += 1;
                        if (stage == NUM_STAGES) {
                            stage = 0;
                            full_phase ^= 1u;
                        }
                    }
                    tcgen05_commit(smem_u32(&slab_full[slot]));
                    slot ^= 1;
                    if (slot == 0) slab_empty_phase ^= 1u;
                }
            }
        }
    } else {
        const uint32_t tmem_warp_off = ((uint32_t)(warp_id * 32)) << 16;
        const uint32_t tmem_s1_base  = tmem_base + tmem_warp_off + 128u;
        const uint32_t tmem_s2_base  = tmem_base + tmem_warp_off + 192u;

        float stk0_0[32], stk0_1[32];

        int slot = 0;
        uint32_t slab_full_phase = 0;

        for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
            for (int s = 0; s < n_slabs; ++s) {
                mbar_wait(smem_u32(&slab_full[slot]), slab_full_phase);
                uint32_t tmem_slab = tmem_base + tmem_warp_off + (uint32_t)(slot * BN);
                bool empty_slab = (s * slab_tiles >= k_tiles);
                int merges = ctz_pos(s + 1);
                bool is_last = (s == n_slabs - 1);

                if (is_last) {
                    b200_load_last_stage1_chunk32(tmem_slab +  0u, empty_slab, stk0_0, merges);
                    b200_load_last_stage1_chunk32(tmem_slab + 32u, empty_slab, stk0_1, merges);
                    asm volatile("bar.sync 1, 128;\n" ::: "memory");
                    if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                    slot ^= 1;
                    if (slot == 0) slab_full_phase ^= 1u;

                    b200_finish_last_chunk32(stk0_0, tmem_s1_base +  0u, tmem_s2_base +  0u, stk3_base_u32 +     0u, tid, merges);
                    b200_finish_last_chunk32(stk0_1, tmem_s1_base + 32u, tmem_s2_base + 32u, stk3_base_u32 + 16384u, tid, merges);
                } else if (merges == 0) {
                    if (empty_slab) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) { stk0_0[j] = 0.0f; stk0_1[j] = 0.0f; }
                    } else {
                        tcgen05_ld_x32(tmem_slab +  0u, stk0_0);
                        tcgen05_ld_x32(tmem_slab + 32u, stk0_1);
                    }
                    asm volatile("bar.sync 1, 128;\n" ::: "memory");
                    if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                    slot ^= 1;
                    if (slot == 0) slab_full_phase ^= 1u;
                } else {
                    b200_fold_nonlast_chunk32(tmem_slab +  0u, empty_slab, stk0_0, tmem_s1_base +  0u, tmem_s2_base +  0u, stk3_base_u32 +     0u, tid, merges);
                    b200_fold_nonlast_chunk32(tmem_slab + 32u, empty_slab, stk0_1, tmem_s1_base + 32u, tmem_s2_base + 32u, stk3_base_u32 + 16384u, tid, merges);
                    asm volatile("bar.sync 1, 128;\n" ::: "memory");
                    if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                    slot ^= 1;
                    if (slot == 0) slab_full_phase ^= 1u;
                }
            }

            int pid_m, pid_n;
            decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
            int tile_row0 = pid_m * BM;
            int col_base  = pid_n * BN;
            b200_store_chunk32<1>(stk0_0, epi_smem, C, bias, out_fp32, tid, tile_row0, col_base +  0, M, N);
            b200_store_chunk32<1>(stk0_1, epi_smem, C, bias, out_fp32, tid, tile_row0, col_base + 32, M, N);
        }
    }

    __syncthreads();
    if (warp_id == 0) {
        tcgen05_dealloc<TMEM_COLS>(tmem_base);
    }
}

#endif // FIO_TARGET_SM100

// ============================================================================
// SECTION 2: Hopper (`sm_90a`) Persistent TMA `wgmma` Strahler GEMM
// ============================================================================
#ifdef FIO_TARGET_SM90

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N_WAIT) : "memory");
}

template <int TRANS_B>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(
    float d[64], uint64_t desc_a, uint64_t desc_b, int scale_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, %66, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, p, 1, 1, 0, %67;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_B)
        : "memory");
}

__device__ __forceinline__ void smem_store_64f_u32(uint32_t base_u32, int local_tid, const float v[64]) {
    uint32_t addr = base_u32 + (uint32_t)(local_tid * 16);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        asm volatile(
            "st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
            :: "r"(addr + (uint32_t)(j * 2048)),
               "f"(v[4*j]), "f"(v[4*j+1]), "f"(v[4*j+2]), "f"(v[4*j+3])
            : "memory");
    }
}

__device__ __forceinline__ void smem_load_fadd_64f_u32(uint32_t base_u32, int local_tid, float v[64]) {
    uint32_t addr = base_u32 + (uint32_t)(local_tid * 16);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        smem_load_fadd_4f(addr + (uint32_t)(j * 2048), v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
    }
}

template <int BAR_ID>
__device__ __forceinline__ void h100_store_wg_64x128(
    const float acc[64],
    uint8_t* __restrict__ epi_smem_raw,
    void* __restrict__ C_raw,
    const __nv_bfloat16* __restrict__ bias,
    int out_fp32,
    int local_tid, int wg_row0, int col0, int M, int N
) {
    const int w = local_tid >> 5;
    const int lane = local_tid & 31;
    const int r0 = w * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int c_lane = (lane & 3) * 2;

    asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
    if (!out_fp32) {
        __nv_bfloat16* epi = reinterpret_cast<__nv_bfloat16*>(epi_smem_raw);
        __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            int c = g * 8 + c_lane;
            float a0 = acc[4*g + 0], a1 = acc[4*g + 1];
            float b0 = acc[4*g + 2], b1 = acc[4*g + 3];
            if (bias != nullptr) {
                float bv0 = (col0 + c < N)     ? __bfloat162float(bias[col0 + c])     : 0.0f;
                float bv1 = (col0 + c + 1 < N) ? __bfloat162float(bias[col0 + c + 1]) : 0.0f;
                a0 = fadd_rn(a0, bv0); a1 = fadd_rn(a1, bv1);
                b0 = fadd_rn(b0, bv0); b1 = fadd_rn(b1, bv1);
            }
            *reinterpret_cast<uint32_t*>(epi + r0 * 136 + c) = pack_bf16x2(a0, a1);
            *reinterpret_cast<uint32_t*>(epi + r1 * 136 + c) = pack_bf16x2(b0, b1);
        }
        asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");

        const int sr = local_tid >> 4;
        const int sc = (local_tid & 15) * 8;
        #pragma unroll
        for (int rb = 0; rb < 64; rb += 8) {
            int r = rb + sr;
            int gr = wg_row0 + r;
            int gc = col0 + sc;
            if (gr < M) {
                if (gc + 8 <= N) {
                    uint4 v = *reinterpret_cast<const uint4*>(epi + r * 136 + sc);
                    *reinterpret_cast<uint4*>(C + (int64_t)gr * N + gc) = v;
                } else {
                    for (int j = 0; j < 8 && gc + j < N; ++j) {
                        C[(int64_t)gr * N + gc + j] = epi[r * 136 + sc + j];
                    }
                }
            }
        }
        asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
    } else {
        float* epi = reinterpret_cast<float*>(epi_smem_raw);
        float* C = reinterpret_cast<float*>(C_raw);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int g_base = half * 8;
            int col_half = col0 + half * 64;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                int c = g * 8 + c_lane;
                int gi = g_base + g;
                float a0 = acc[4*gi + 0], a1 = acc[4*gi + 1];
                float b0 = acc[4*gi + 2], b1 = acc[4*gi + 3];
                if (bias != nullptr) {
                    float bv0 = (col_half + c < N)     ? __bfloat162float(bias[col_half + c])     : 0.0f;
                    float bv1 = (col_half + c + 1 < N) ? __bfloat162float(bias[col_half + c + 1]) : 0.0f;
                    a0 = fadd_rn(a0, bv0); a1 = fadd_rn(a1, bv1);
                    b0 = fadd_rn(b0, bv0); b1 = fadd_rn(b1, bv1);
                }
                epi[r0 * 68 + c]     = a0;
                epi[r0 * 68 + c + 1] = a1;
                epi[r1 * 68 + c]     = b0;
                epi[r1 * 68 + c + 1] = b1;
            }
            asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");

            const int sr = local_tid >> 4;
            const int sc = (local_tid & 15) * 4;
            #pragma unroll
            for (int rb = 0; rb < 64; rb += 8) {
                int r = rb + sr;
                int gr = wg_row0 + r;
                int gc = col_half + sc;
                if (gr < M) {
                    if (gc + 4 <= N) {
                        float4 v = *reinterpret_cast<const float4*>(epi + r * 68 + sc);
                        *reinterpret_cast<float4*>(C + (int64_t)gr * N + gc) = v;
                    } else {
                        for (int j = 0; j < 4 && gc + j < N; ++j) {
                            C[(int64_t)gr * N + gc + j] = epi[r * 68 + sc + j];
                        }
                    }
                }
            }
            asm volatile("bar.sync %0, 128;\n" :: "n"(BAR_ID) : "memory");
        }
    }
}

__device__ __forceinline__ void gmem_store_64f_wb(float* base, int local_tid, const float v[64]) {
    float* ptr = base + local_tid * 4;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        asm volatile(
            "st.global.wb.v4.f32 [%0], {%1, %2, %3, %4};\n"
            :: "l"(ptr + j * 512),
               "f"(v[4*j]), "f"(v[4*j+1]), "f"(v[4*j+2]), "f"(v[4*j+3])
            : "memory");
    }
}

__device__ __forceinline__ void gmem_load_fadd_64f_ca(const float* base, int local_tid, float v[64]) {
    const float* ptr = base + local_tid * 4;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        asm volatile(
            "{\n"
            "  .reg .f32 t0, t1, t2, t3;\n"
            "  ld.global.ca.v4.f32 {t0, t1, t2, t3}, [%4];\n"
            "  add.rn.f32 %0, t0, %0;\n"
            "  add.rn.f32 %1, t1, %1;\n"
            "  add.rn.f32 %2, t2, %2;\n"
            "  add.rn.f32 %3, t3, %3;\n"
            "}\n"
            : "+f"(v[4*j]), "+f"(v[4*j+1]), "+f"(v[4*j+2]), "+f"(v[4*j+3])
            : "l"(ptr + j * 512));
    }
}

// H100 Mode 0: BM=128, BN=128, 256 threads (8 warps = 2 Consumer WGs -> 255 regs/thr statically!)
//   - Inline warp-0 pipelined TMA with 5 FULL TMA STAGES (160 KiB!) + stk1 SMEM (64 KiB, reused for epilogue) = 224.5 KiB
//   - Only acc[64] + stk0[64] = 128 RF array regs -> ~165 regs/thr -> 0 STACK, 0 SPILLS!
//   - stk2/stk3 (only 3 writes + 3 reads per tile at S=16) in per-CTA L2-resident slice (16.5 MiB / 50 MiB L2)
template <int NUM_STAGES, bool B_TRANSPOSED>
__global__ __launch_bounds__(256, 1)
void h100_strahler_128x128_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    void* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ l2_stk,
    int M, int N, int K,
    int n_slabs, int slab_tiles, int out_fp32, int num_grid_ctas
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int A_WG_BYTES = 64 * BK * 2;
    constexpr int A_BYTES = BM * BK * 2;
    constexpr int B_BYTES = BK * BN * 2;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int STK_WG_BYTES = 64 * 128 * 4;
    constexpr int TRANS_B = B_TRANSPOSED ? 0 : 1;

    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t smem_base_u32  = smem_u32(smem);
    const uint32_t aux_base_u32   = smem_base_u32 + (uint32_t)(NUM_STAGES * STAGE_BYTES);
    const uint32_t full_mbar_u32  = aux_base_u32 + (uint32_t)(2 * STK_WG_BYTES);
    const uint32_t empty_mbar_u32 = full_mbar_u32 + (uint32_t)(NUM_STAGES * 8);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;

    if (tid == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            mbar_init(full_mbar_u32 + (uint32_t)(i * 8), 1);
            mbar_init(empty_mbar_u32 + (uint32_t)(i * 8), 8);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int k_tiles   = (K + BK - 1) / BK;
    const int num_tiles = num_pid_m * num_pid_n;
    const int start_pid = blockIdx.x;

    const bool is_tma_thread = (tid == 0);
    const bool is_warp_leader = ((local_tid & 31) == 0);

    int p_tile_id = start_pid;
    int p_ki = 0;
    int p_offs_m = 0;
    int p_offs_n = 0;
    int p_stage = 0;
    uint32_t p_empty_phase = 1;
    if (is_tma_thread && p_tile_id < num_tiles) {
        int pm, pn;
        decode_tile(p_tile_id, num_pid_m, num_pid_n, pm, pn);
        p_offs_m = pm * BM;
        p_offs_n = pn * BN;
    }

    auto issue_next_tma = [&]() {
        if (p_tile_id >= num_tiles) return;
        mbar_wait(empty_mbar_u32 + (uint32_t)(p_stage * 8), p_empty_phase);
        uint32_t fbar = full_mbar_u32 + (uint32_t)(p_stage * 8);
        mbar_arrive_expect_tx(fbar, STAGE_BYTES);

        uint32_t sa = smem_base_u32 + (uint32_t)(p_stage * STAGE_BYTES);
        uint32_t sb = sa + A_BYTES;
        int offs_k = p_ki * BK;
        tma_load_2d(sa,              &tmap_a, offs_k, p_offs_m,      fbar);
        tma_load_2d(sa + A_WG_BYTES, &tmap_a, offs_k, p_offs_m + 64, fbar);
        if constexpr (!B_TRANSPOSED) {
            tma_load_2d(sb + 0,    &tmap_b, p_offs_n + 0,  offs_k, fbar);
            tma_load_2d(sb + 8192, &tmap_b, p_offs_n + 64, offs_k, fbar);
        } else {
            tma_load_2d(sb, &tmap_b, offs_k, p_offs_n, fbar);
        }

        p_stage += 1;
        if (p_stage == NUM_STAGES) {
            p_stage = 0;
            p_empty_phase ^= 1u;
        }
        p_ki += 1;
        if (p_ki == k_tiles) {
            p_ki = 0;
            p_tile_id += num_grid_ctas;
            if (p_tile_id < num_tiles) {
                int pm, pn;
                decode_tile(p_tile_id, num_pid_m, num_pid_n, pm, pn);
                p_offs_m = pm * BM;
                p_offs_n = pn * BN;
            }
        }
    };

    if (is_tma_thread) {
        #pragma unroll
        for (int p = 0; p < NUM_STAGES - 1; ++p) {
            issue_next_tma();
        }
    }

    const uint32_t my_stk1_u32 = aux_base_u32 + (uint32_t)(wg_id * STK_WG_BYTES);
    float* my_l2_stk2 = l2_stk + (int64_t)start_pid * 32768 + (int64_t)wg_id * 8192;
    float* my_l2_stk3 = l2_stk + (int64_t)start_pid * 32768 + (int64_t)(2 + wg_id) * 8192;

    float acc[64];
    float stk0[64];

    int stage = 0;
    uint32_t full_phase = 0;

    for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
        for (int s = 0; s < n_slabs; ++s) {
            int ki_start = s * slab_tiles;
            int ki_end = ki_start + slab_tiles;
            if (ki_end > k_tiles) ki_end = k_tiles;

            if (ki_start >= k_tiles) {
                #pragma unroll
                for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
            } else {
                int prev_stage = -1;
                for (int ki = ki_start; ki < ki_end; ++ki) {
                    mbar_wait(full_mbar_u32 + (uint32_t)(stage * 8), full_phase);
                    uint32_t st_addr = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                    uint32_t sa = st_addr + (uint32_t)(wg_id * A_WG_BYTES);
                    uint32_t sb = st_addr + A_BYTES;
                    uint64_t a_desc = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
                    uint64_t b_desc = B_TRANSPOSED
                        ? (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000004000000000ULL)
                        : (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000004002000000ULL);
                    constexpr uint64_t B_STEP = B_TRANSPOSED ? 2ULL : 128ULL;

                    int scale_d0 = (ki == ki_start) ? 0 : 1;
                    wgmma_fence();
                    wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, scale_d0);
                    a_desc += 2ULL; b_desc += B_STEP;
                    wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                    a_desc += 2ULL; b_desc += B_STEP;
                    wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                    a_desc += 2ULL; b_desc += B_STEP;
                    wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                    wgmma_commit_group();

                    if (prev_stage >= 0) {
                        wgmma_wait_group<1>();
                        if (is_warp_leader) mbar_arrive(empty_mbar_u32 + (uint32_t)(prev_stage * 8));
                    }
                    if (is_tma_thread) {
                        issue_next_tma();
                    }
                    prev_stage = stage;

                    stage += 1;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        full_phase ^= 1u;
                    }
                }
                wgmma_wait_group<0>();
                if (prev_stage >= 0 && is_warp_leader) {
                    mbar_arrive(empty_mbar_u32 + (uint32_t)(prev_stage * 8));
                }
            }

            int merges = ctz_pos(s + 1);
            if (merges >= 1) {
                #pragma unroll
                for (int i = 0; i < 64; ++i) acc[i] = fadd_rn(stk0[i], acc[i]);
            }
            if (merges >= 2) {
                smem_load_fadd_64f_u32(my_stk1_u32, local_tid, acc);
            }
            if (merges >= 3) {
                gmem_load_fadd_64f_ca(my_l2_stk2, local_tid, acc);
            }
            if (merges >= 4) {
                gmem_load_fadd_64f_ca(my_l2_stk3, local_tid, acc);
            }

            if (s == n_slabs - 1) break;
            if (merges == 0) {
                #pragma unroll
                for (int i = 0; i < 64; ++i) stk0[i] = acc[i];
            } else if (merges == 1) {
                smem_store_64f_u32(my_stk1_u32, local_tid, acc);
            } else if (merges == 2) {
                gmem_store_64f_wb(my_l2_stk2, local_tid, acc);
            } else if (merges == 3) {
                gmem_store_64f_wb(my_l2_stk3, local_tid, acc);
            }
        }

        int pid_m, pid_n;
        decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
        int wg_row0 = pid_m * BM + wg_id * 64;
        int col0    = pid_n * BN;
        uint8_t* my_epi = smem + NUM_STAGES * STAGE_BYTES + wg_id * STK_WG_BYTES;
        if (wg_id == 0) {
            h100_store_wg_64x128<1>(acc, my_epi, C, bias, out_fp32, local_tid, wg_row0, col0, M, N);
        } else {
            h100_store_wg_64x128<2>(acc, my_epi, C, bias, out_fp32, local_tid, wg_row0, col0, M, N);
        }
    }
}

// H100 Mode 1: BM=64, BN=128, 160 threads (5 warps = 1 Consumer WG + 1 TMA warp -> 255 regs/thr!)
//   - acc[64] + stk0[64] = 128 regs in RF (~165 regs/thr -> 0 STACK, 0 SPILLS!)
//   - 5 TMA stages (120 KiB) + stk1/stk2/stk3 SMEM (96 KiB, stk1 reused for epilogue) = 216.5/227 KiB!
template <int NUM_STAGES, bool B_TRANSPOSED>
__global__ __launch_bounds__(160, 1)
void h100_strahler_64x128_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    void* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N, int K,
    int n_slabs, int slab_tiles, int out_fp32, int num_grid_ctas
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int A_BYTES = BM * BK * 2;
    constexpr int B_BYTES = BK * BN * 2;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES; // 24576 B
    constexpr int STK_WG_BYTES = 64 * 128 * 4;     // 32768 B
    constexpr int TRANS_B = B_TRANSPOSED ? 0 : 1;

    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t smem_base_u32  = smem_u32(smem);
    const uint32_t aux_base_u32   = smem_base_u32 + (uint32_t)(NUM_STAGES * STAGE_BYTES);
    const uint32_t full_mbar_u32  = aux_base_u32 + (uint32_t)(3 * STK_WG_BYTES);
    const uint32_t empty_mbar_u32 = full_mbar_u32 + (uint32_t)(NUM_STAGES * 8);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int local_tid = tid & 127;

    if (tid == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            mbar_init(full_mbar_u32 + (uint32_t)(i * 8), 1);
            mbar_init(empty_mbar_u32 + (uint32_t)(i * 8), 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int k_tiles   = (K + BK - 1) / BK;
    const int num_tiles = num_pid_m * num_pid_n;
    const int start_pid = blockIdx.x;

    if (warp_id == 4) {
        if (elect_one()) {
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                int pid_m, pid_n;
                decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
                int offs_m = pid_m * BM;
                int offs_n = pid_n * BN;

                for (int ki = 0; ki < k_tiles; ++ki) {
                    int offs_k = ki * BK;
                    mbar_wait(empty_mbar_u32 + (uint32_t)(stage * 8), empty_phase);
                    uint32_t fbar = full_mbar_u32 + (uint32_t)(stage * 8);
                    mbar_arrive_expect_tx(fbar, STAGE_BYTES);

                    uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                    uint32_t sb = sa + A_BYTES;
                    tma_load_2d(sa, &tmap_a, offs_k, offs_m, fbar);
                    if constexpr (!B_TRANSPOSED) {
                        tma_load_2d(sb + 0,    &tmap_b, offs_n + 0,  offs_k, fbar);
                        tma_load_2d(sb + 8192, &tmap_b, offs_n + 64, offs_k, fbar);
                    } else {
                        tma_load_2d(sb, &tmap_b, offs_k, offs_n, fbar);
                    }

                    stage += 1;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        empty_phase ^= 1u;
                    }
                }
            }
        }
    } else {
        const uint32_t my_stk1_u32 = aux_base_u32;
        const uint32_t my_stk2_u32 = aux_base_u32 + (uint32_t)STK_WG_BYTES;
        const uint32_t my_stk3_u32 = aux_base_u32 + (uint32_t)(2 * STK_WG_BYTES);
        const bool is_warp_leader = ((local_tid & 31) == 0);

        float acc[64];
        float stk0[64];

        int stage = 0;
        uint32_t full_phase = 0;

        for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
            for (int s = 0; s < n_slabs; ++s) {
                int ki_start = s * slab_tiles;
                int ki_end = ki_start + slab_tiles;
                if (ki_end > k_tiles) ki_end = k_tiles;

                if (ki_start >= k_tiles) {
                    #pragma unroll
                    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
                } else {
                    int prev_stage = -1;
                    for (int ki = ki_start; ki < ki_end; ++ki) {
                        mbar_wait(full_mbar_u32 + (uint32_t)(stage * 8), full_phase);
                        uint32_t sa = smem_base_u32 + (uint32_t)(stage * STAGE_BYTES);
                        uint32_t sb = sa + A_BYTES;
                        uint64_t a_desc = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
                        uint64_t b_desc = B_TRANSPOSED
                            ? (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000004000000000ULL)
                            : (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000004002000000ULL);
                        constexpr uint64_t B_STEP = B_TRANSPOSED ? 2ULL : 128ULL;

                        int scale_d0 = (ki == ki_start) ? 0 : 1;
                        wgmma_fence();
                        wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, scale_d0);
                        a_desc += 2ULL; b_desc += B_STEP;
                        wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                        a_desc += 2ULL; b_desc += B_STEP;
                        wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                        a_desc += 2ULL; b_desc += B_STEP;
                        wgmma_m64n128k16_bf16<TRANS_B>(acc, a_desc, b_desc, 1);
                        wgmma_commit_group();

                        if (prev_stage >= 0) {
                            wgmma_wait_group<1>();
                            if (is_warp_leader) mbar_arrive(empty_mbar_u32 + (uint32_t)(prev_stage * 8));
                        }
                        prev_stage = stage;

                        stage += 1;
                        if (stage == NUM_STAGES) {
                            stage = 0;
                            full_phase ^= 1u;
                        }
                    }
                    wgmma_wait_group<0>();
                    if (prev_stage >= 0 && is_warp_leader) {
                        mbar_arrive(empty_mbar_u32 + (uint32_t)(prev_stage * 8));
                    }
                }

                int merges = ctz_pos(s + 1);
                if (merges >= 1) {
                    #pragma unroll
                    for (int i = 0; i < 64; ++i) acc[i] = fadd_rn(stk0[i], acc[i]);
                }
                if (merges >= 2) {
                    smem_load_fadd_64f_u32(my_stk1_u32, local_tid, acc);
                }
                if (merges >= 3) {
                    smem_load_fadd_64f_u32(my_stk2_u32, local_tid, acc);
                }
                if (merges >= 4) {
                    smem_load_fadd_64f_u32(my_stk3_u32, local_tid, acc);
                }

                if (s == n_slabs - 1) break;
                if (merges == 0) {
                    #pragma unroll
                    for (int i = 0; i < 64; ++i) stk0[i] = acc[i];
                } else if (merges == 1) {
                    smem_store_64f_u32(my_stk1_u32, local_tid, acc);
                } else if (merges == 2) {
                    smem_store_64f_u32(my_stk2_u32, local_tid, acc);
                } else if (merges == 3) {
                    smem_store_64f_u32(my_stk3_u32, local_tid, acc);
                }
            }

            int pid_m, pid_n;
            decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
            int wg_row0 = pid_m * BM;
            int col0    = pid_n * BN;
            uint8_t* my_epi = smem + NUM_STAGES * STAGE_BYTES;
            h100_store_wg_64x128<1>(acc, my_epi, C, bias, out_fp32, local_tid, wg_row0, col0, M, N);
        }
    }
}

#endif // FIO_TARGET_SM90

// ============================================================================
// SECTION 3: L2-Semaphore Parallel Split-K & Arbitrary-K Butterfly (`mma.sync`)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t addr = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void store_f32_cg(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void store_f32x2_cg(float* ptr, float v0, float v1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\n" :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
}

__device__ __forceinline__ float load_f32_cg(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float4 load_f32x4_cg(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void fence_gpu_acq_rel() {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

template <int BM, int BN, bool B_TRANSPOSED>
__device__ __forceinline__ void compute_slab_mma_sync(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ sA_base,
    __nv_bfloat16* __restrict__ sB_base,
    int M, int N, int K,
    int row0, int col0,
    int k_lo, int k_hi,
    float acc[][4][4]
) {
    constexpr int BK = 64;
    constexpr int S_STRIDE = 72;
    constexpr int WARPS_M = (BM == 16) ? 1 : 2;
    constexpr int WARPS_N = (BM == 16) ? 4 : 2;
    constexpr int WM = BM / (WARPS_M * 16);
    constexpr int WN = BN / (WARPS_N * 8);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = warp_id / WARPS_N;
    const int wn_id = warp_id % WARPS_N;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    if (k_lo >= k_hi) {
        #pragma unroll
        for (int im = 0; im < WM; ++im)
            #pragma unroll
            for (int in = 0; in < WN; ++in)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[im][in][r] = 0.0f;
        return;
    }

    const float nz = neg_zero_f32();
    #pragma unroll
    for (int im = 0; im < WM; ++im)
        #pragma unroll
        for (int in = 0; in < WN; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[im][in][r] = nz;

    const int k_len = k_hi - k_lo;
    const int n_kt = (k_len + BK - 1) / BK;
    const bool fast_vec = B_TRANSPOSED && ((K & 7) == 0) && ((k_lo & 7) == 0)
        && ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u);

    auto load_tile = [&](int st, int kt_idx) {
        __nv_bfloat16* sA = sA_base + st * (BM * S_STRIDE);
        __nv_bfloat16* sB = sB_base + st * (BN * S_STRIDE);
        int kb = k_lo + kt_idx * BK;
        bool full_k = (kb + BK <= k_hi);

        if (fast_vec && full_k && (row0 + BM <= M) && (col0 + BN <= N)) {
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += 128) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                cp_async_cg_16(sA + r * S_STRIDE + c, A + (int64_t)(row0 + r) * K + (kb + c));
            }
            constexpr int B_VECS = BN * 8;
            #pragma unroll
            for (int idx = tid; idx < B_VECS; idx += 128) {
                int n = idx >> 3;
                int c = (idx & 7) << 3;
                cp_async_cg_16(sB + n * S_STRIDE + c, B + (int64_t)(col0 + n) * K + (kb + c));
            }
            cp_async_commit();
        } else if (fast_vec && full_k) {
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += 128) {
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                if (row0 + r < M) {
                    cp_async_cg_16(sA + r * S_STRIDE + c, A + (int64_t)(row0 + r) * K + (kb + c));
                } else {
                    *reinterpret_cast<uint4*>(sA + r * S_STRIDE + c) = make_uint4(0, 0, 0, 0);
                }
            }
            constexpr int B_VECS = BN * 8;
            #pragma unroll
            for (int idx = tid; idx < B_VECS; idx += 128) {
                int n = idx >> 3;
                int c = (idx & 7) << 3;
                if (col0 + n < N) {
                    cp_async_cg_16(sB + n * S_STRIDE + c, B + (int64_t)(col0 + n) * K + (kb + c));
                } else {
                    *reinterpret_cast<uint4*>(sB + n * S_STRIDE + c) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit();
        } else {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
            constexpr int A_ELEMS = BM * BK;
            for (int idx = tid; idx < A_ELEMS; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                int gk = kb + c;
                sA[r * S_STRIDE + c] = (row0 + r < M && gk < k_hi)
                    ? A[(int64_t)(row0 + r) * K + gk] : zero_bf16;
            }
            constexpr int B_ELEMS = BN * BK;
            for (int idx = tid; idx < B_ELEMS; idx += 128) {
                int n = idx >> 6;
                int c = idx & 63;
                int gk = kb + c;
                if (col0 + n < N && gk < k_hi) {
                    if constexpr (B_TRANSPOSED) {
                        sB[n * S_STRIDE + c] = B[(int64_t)(col0 + n) * K + gk];
                    } else {
                        sB[n * S_STRIDE + c] = B[(int64_t)gk * N + (col0 + n)];
                    }
                } else {
                    sB[n * S_STRIDE + c] = zero_bf16;
                }
            }
            cp_async_commit();
        }
    };

    load_tile(0, 0);
    for (int kt = 0; kt < n_kt; ++kt) {
        int cur_st = kt & 1;
        if (kt + 1 < n_kt) {
            load_tile(cur_st ^ 1, kt + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const __nv_bfloat16* sA = sA_base + cur_st * (BM * S_STRIDE);
        const __nv_bfloat16* sB = sB_base + cur_st * (BN * S_STRIDE);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_frag[WM][4];
            #pragma unroll
            for (int im = 0; im < WM; ++im) {
                int r0 = wm_id * (WM * 16) + im * 16 + g_id;
                int r1 = r0 + 8;
                int k0 = kk + t_in_g * 2;
                int k1 = k0 + 8;
                a_frag[im][0] = *reinterpret_cast<const uint32_t*>(sA + r0 * S_STRIDE + k0);
                a_frag[im][1] = *reinterpret_cast<const uint32_t*>(sA + r1 * S_STRIDE + k0);
                a_frag[im][2] = *reinterpret_cast<const uint32_t*>(sA + r0 * S_STRIDE + k1);
                a_frag[im][3] = *reinterpret_cast<const uint32_t*>(sA + r1 * S_STRIDE + k1);
            }
            uint32_t b_frag[WN][2];
            #pragma unroll
            for (int in = 0; in < WN; ++in) {
                int n0 = wn_id * (WN * 8) + in * 8 + g_id;
                int k0 = kk + t_in_g * 2;
                int k1 = k0 + 8;
                b_frag[in][0] = *reinterpret_cast<const uint32_t*>(sB + n0 * S_STRIDE + k0);
                b_frag[in][1] = *reinterpret_cast<const uint32_t*>(sB + n0 * S_STRIDE + k1);
            }
            #pragma unroll
            for (int im = 0; im < WM; ++im) {
                #pragma unroll
                for (int in = 0; in < WN; ++in) {
                    mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_frag[im][0], a_frag[im][1], a_frag[im][2], a_frag[im][3],
                        b_frag[in][0], b_frag[in][1]
                    );
                }
            }
        }
        __syncthreads();
    }
}

template <int BM, int BN, bool B_TRANSPOSED>
__global__ __launch_bounds__(128)
void splitk_l2_butterfly_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    void* __restrict__ C_raw,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ ws,
    int* __restrict__ sem,
    int M, int N, int K,
    int n_slabs, int k_slab, int out_fp32
) {
    constexpr int S_STRIDE = 72;
    constexpr int WARPS_M = (BM == 16) ? 1 : 2;
    constexpr int WARPS_N = (BM == 16) ? 4 : 2;
    constexpr int WM = BM / (WARPS_M * 16);
    constexpr int WN = BN / (WARPS_N * 8);

    extern __shared__ __align__(1024) uint8_t smem[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sB = sA + 2 * BM * S_STRIDE;

    const int pid_mn = blockIdx.x;
    const int s_idx  = blockIdx.y;
    const int num_pid_n = (N + BN - 1) / BN;
    const int pid_m = pid_mn / num_pid_n;
    const int pid_n = pid_mn % num_pid_n;
    const int row0 = pid_m * BM;
    const int col0 = pid_n * BN;

    const int k_lo = s_idx * k_slab;
    int k_hi = k_lo + k_slab;
    if (k_hi > K) k_hi = K;

    float acc[WM][4][4];
    compute_slab_mma_sync<BM, BN, B_TRANSPOSED>(A, B, sA, sB, M, N, K, row0, col0, k_lo, k_hi, acc);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = warp_id / WARPS_N;
    const int wn_id = warp_id % WARPS_N;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    if (n_slabs == 1) {
        #pragma unroll
        for (int im = 0; im < WM; ++im) {
            int r0 = row0 + wm_id * (WM * 16) + im * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int in = 0; in < WN; ++in) {
                int c0 = col0 + wn_id * (WN * 8) + in * 8 + t_in_g * 2;
                int c1 = c0 + 1;
                float v0 = acc[im][in][0], v1 = acc[im][in][1];
                float v2 = acc[im][in][2], v3 = acc[im][in][3];
                if (bias != nullptr) {
                    float b0 = (c0 < N) ? __bfloat162float(bias[c0]) : 0.0f;
                    float b1 = (c1 < N) ? __bfloat162float(bias[c1]) : 0.0f;
                    v0 = fadd_rn(v0, b0); v1 = fadd_rn(v1, b1);
                    v2 = fadd_rn(v2, b0); v3 = fadd_rn(v3, b1);
                }
                if (out_fp32) {
                    float* C = reinterpret_cast<float*>(C_raw);
                    if (r0 < M) {
                        if (c0 < N) C[(int64_t)r0 * N + c0] = v0;
                        if (c1 < N) C[(int64_t)r0 * N + c1] = v1;
                    }
                    if (r1 < M) {
                        if (c0 < N) C[(int64_t)r1 * N + c0] = v2;
                        if (c1 < N) C[(int64_t)r1 * N + c1] = v3;
                    }
                } else {
                    __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
                    if (r0 < M) {
                        if (c0 < N) C[(int64_t)r0 * N + c0] = __float2bfloat16_rn(v0);
                        if (c1 < N) C[(int64_t)r0 * N + c1] = __float2bfloat16_rn(v1);
                    }
                    if (r1 < M) {
                        if (c0 < N) C[(int64_t)r1 * N + c0] = __float2bfloat16_rn(v2);
                        if (c1 < N) C[(int64_t)r1 * N + c1] = __float2bfloat16_rn(v3);
                    }
                }
            }
        }
        return;
    }

    const int64_t slab_stride = (int64_t)M * N;
    float* ws_s = ws + (int64_t)s_idx * slab_stride;
    const bool aligned_n2 = ((N & 1) == 0);
    #pragma unroll
    for (int im = 0; im < WM; ++im) {
        int r0 = row0 + wm_id * (WM * 16) + im * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < WN; ++in) {
            int c0 = col0 + wn_id * (WN * 8) + in * 8 + t_in_g * 2;
            int c1 = c0 + 1;
            if (aligned_n2 && c1 < N) {
                if (r0 < M) store_f32x2_cg(ws_s + (int64_t)r0 * N + c0, acc[im][in][0], acc[im][in][1]);
                if (r1 < M) store_f32x2_cg(ws_s + (int64_t)r1 * N + c0, acc[im][in][2], acc[im][in][3]);
            } else {
                if (r0 < M) {
                    if (c0 < N) store_f32_cg(ws_s + (int64_t)r0 * N + c0, acc[im][in][0]);
                    if (c1 < N) store_f32_cg(ws_s + (int64_t)r0 * N + c1, acc[im][in][1]);
                }
                if (r1 < M) {
                    if (c0 < N) store_f32_cg(ws_s + (int64_t)r1 * N + c0, acc[im][in][2]);
                    if (c1 < N) store_f32_cg(ws_s + (int64_t)r1 * N + c1, acc[im][in][3]);
                }
            }
        }
    }

    __syncthreads();
    __shared__ int is_last_cta;
    if (tid == 0) {
        fence_gpu_acq_rel();
        int old = atomicAdd(&sem[pid_mn], 1);
        is_last_cta = (old == n_slabs - 1) ? 1 : 0;
    }
    __syncthreads();

    if (!is_last_cta) return;

    // Pure-register Horton-Strahler float4 fold (0 stack frame, 0 spills!)
    fence_gpu_acq_rel();
    if ((N & 3) == 0 && (col0 + BN <= N)) {
        constexpr int VECS = BM * (BN / 4);
        for (int idx = tid; idx < VECS; idx += 128) {
            int lr = idx >> 4;
            int lc = (idx & 15) << 2;
            int gr = row0 + lr;
            int gc = col0 + lc;
            if (gr < M) {
                int64_t off = (int64_t)gr * N + gc;
                float4 s0, s1, s2, s3, res;
                for (int s = 0; s < n_slabs; ++s) {
                    float4 cur = load_f32x4_cg(ws + (int64_t)s * slab_stride + off);
                    int merges = ctz_pos(s + 1);
                    if (merges >= 1) cur = fadd4_rn(s0, cur);
                    if (merges >= 2) cur = fadd4_rn(s1, cur);
                    if (merges >= 3) cur = fadd4_rn(s2, cur);
                    if (merges >= 4) cur = fadd4_rn(s3, cur);
                    if (s == n_slabs - 1) { res = cur; break; }
                    if (merges == 0)      s0 = cur;
                    else if (merges == 1) s1 = cur;
                    else if (merges == 2) s2 = cur;
                    else                  s3 = cur;
                }
                if (bias != nullptr) {
                    res.x = fadd_rn(res.x, __bfloat162float(bias[gc + 0]));
                    res.y = fadd_rn(res.y, __bfloat162float(bias[gc + 1]));
                    res.z = fadd_rn(res.z, __bfloat162float(bias[gc + 2]));
                    res.w = fadd_rn(res.w, __bfloat162float(bias[gc + 3]));
                }
                if (out_fp32) {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(C_raw) + off) = res;
                } else {
                    uint2 p = make_uint2(pack_bf16x2(res.x, res.y), pack_bf16x2(res.z, res.w));
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(C_raw) + off) = p;
                }
            }
        }
    } else {
        constexpr int TILE_ELEMS = BM * BN;
        for (int idx = tid; idx < TILE_ELEMS; idx += 128) {
            int lr = idx / BN;
            int lc = idx % BN;
            int gr = row0 + lr;
            int gc = col0 + lc;
            if (gr < M && gc < N) {
                int64_t off = (int64_t)gr * N + gc;
                float s0, s1, s2, s3, res = 0.0f;
                for (int s = 0; s < n_slabs; ++s) {
                    float cur = load_f32_cg(ws + (int64_t)s * slab_stride + off);
                    int merges = ctz_pos(s + 1);
                    if (merges >= 1) cur = fadd_rn(s0, cur);
                    if (merges >= 2) cur = fadd_rn(s1, cur);
                    if (merges >= 3) cur = fadd_rn(s2, cur);
                    if (merges >= 4) cur = fadd_rn(s3, cur);
                    if (s == n_slabs - 1) { res = cur; break; }
                    if (merges == 0)      s0 = cur;
                    else if (merges == 1) s1 = cur;
                    else if (merges == 2) s2 = cur;
                    else                  s3 = cur;
                }
                if (bias != nullptr) res = fadd_rn(res, __bfloat162float(bias[gc]));
                if (out_fp32) {
                    reinterpret_cast<float*>(C_raw)[off] = res;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(C_raw)[off] = __float2bfloat16_rn(res);
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        fence_gpu_acq_rel();
        atomicExch(&sem[pid_mn], 0);
    }
}

template <bool B_TRANSPOSED>
__global__ __launch_bounds__(128)
void strahler_generic_64x64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    void* __restrict__ C_raw,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N, int K,
    int n_slabs, int k_slab, int out_fp32
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int S_STRIDE = 72;
    extern __shared__ __align__(1024) uint8_t smem[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sB = sA + 2 * BM * S_STRIDE;
    float* stk_smem   = reinterpret_cast<float*>(smem + 4 * BM * S_STRIDE * 2);

    const int pid_mn = blockIdx.x;
    const int num_pid_n = (N + BN - 1) / BN;
    const int pid_m = pid_mn / num_pid_n;
    const int pid_n = pid_mn % num_pid_n;
    const int row0 = pid_m * BM;
    const int col0 = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = warp_id >> 1;
    const int wn_id = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int s = 0; s < n_slabs; ++s) {
        int k_lo = s * k_slab;
        int k_hi = k_lo + k_slab;
        if (k_hi > K) k_hi = K;

        float acc[2][4][4];
        compute_slab_mma_sync<BM, BN, B_TRANSPOSED>(A, B, sA, sB, M, N, K, row0, col0, k_lo, k_hi, acc);

        float cur[32];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    cur[im * 16 + in * 4 + r] = acc[im][in][r];

        int merges = ctz_pos(s + 1);
        for (int lvl = 0; lvl < merges; ++lvl) {
            float* slot = stk_smem + lvl * 4096;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                cur[j] = fadd_rn(slot[j * 128 + tid], cur[j]);
            }
        }

        if (s == n_slabs - 1) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = row0 + wm_id * 32 + im * 16 + g_id;
                int r1 = r0 + 8;
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int c0 = col0 + wn_id * 32 + in * 8 + t_in_g * 2;
                    int c1 = c0 + 1;
                    int base = im * 16 + in * 4;
                    float v0 = cur[base + 0], v1 = cur[base + 1];
                    float v2 = cur[base + 2], v3 = cur[base + 3];
                    if (bias != nullptr) {
                        float b0 = (c0 < N) ? __bfloat162float(bias[c0]) : 0.0f;
                        float b1 = (c1 < N) ? __bfloat162float(bias[c1]) : 0.0f;
                        v0 = fadd_rn(v0, b0); v1 = fadd_rn(v1, b1);
                        v2 = fadd_rn(v2, b0); v3 = fadd_rn(v3, b1);
                    }
                    if (out_fp32) {
                        float* C = reinterpret_cast<float*>(C_raw);
                        if (r0 < M) {
                            if (c0 < N) C[(int64_t)r0 * N + c0] = v0;
                            if (c1 < N) C[(int64_t)r0 * N + c1] = v1;
                        }
                        if (r1 < M) {
                            if (c0 < N) C[(int64_t)r1 * N + c0] = v2;
                            if (c1 < N) C[(int64_t)r1 * N + c1] = v3;
                        }
                    } else {
                        __nv_bfloat16* C = reinterpret_cast<__nv_bfloat16*>(C_raw);
                        if (r0 < M) {
                            if (c0 < N) C[(int64_t)r0 * N + c0] = __float2bfloat16_rn(v0);
                            if (c1 < N) C[(int64_t)r0 * N + c1] = __float2bfloat16_rn(v1);
                        }
                        if (r1 < M) {
                            if (c0 < N) C[(int64_t)r1 * N + c0] = __float2bfloat16_rn(v2);
                            if (c1 < N) C[(int64_t)r1 * N + c1] = __float2bfloat16_rn(v3);
                        }
                    }
                }
            }
        } else {
            float* slot = stk_smem + merges * 4096;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                slot[j * 128 + tid] = cur[j];
            }
        }
    }
}

// ============================================================================
// SECTION 4: SwapAB (`M=64, N=16`) Row-Reduction F2-Repair Silicon Probe
// ============================================================================
#ifdef FIO_TARGET_SM90
__device__ __forceinline__ void wgmma_m64n16k16_bf16(
    float d[8], uint64_t desc_a, uint64_t desc_b, int scale_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, %10, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d)
        : "memory");
}

__global__ __launch_bounds__(128)
void h100_swapab_wgmma_f2_probe_kernel(
    const __nv_bfloat16* __restrict__ K_all,
    const __nv_bfloat16* __restrict__ Q_all,
    float* __restrict__ out_unrepaired,
    float* __restrict__ out_repaired,
    float* __restrict__ out_scores,
    int num_trials,
    int apply_exp,
    float sm_scale
) {
    const int trial = blockIdx.x;
    if (trial >= num_trials) return;

    __shared__ __align__(1024) uint4 sK[64 * 8];
    __shared__ __align__(1024) uint4 sQ[16 * 8];
    __shared__ float sWarpUnrep[4][16];
    __shared__ float sWarpRep[4][16];

    const int tid = threadIdx.x;
    const __nv_bfloat16* gK = K_all + (int64_t)trial * 64 * 64;
    const __nv_bfloat16* gQ = Q_all + (int64_t)trial * 16 * 64;

    for (int idx = tid; idx < 64 * 8; idx += 128) {
        int r = idx >> 3;
        int c = idx & 7;
        sK[r * 8 + (c ^ (r & 7))] = *reinterpret_cast<const uint4*>(gK + r * 64 + c * 8);
    }
    {
        int r = tid >> 3;
        int c = tid & 7;
        sQ[r * 8 + (c ^ (r & 7))] = *reinterpret_cast<const uint4*>(gQ + r * 64 + c * 8);
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    uint32_t sa = smem_u32(sK);
    uint32_t sb = smem_u32(sQ);
    uint64_t a_base = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;
    uint64_t b_base = ((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000004000000000ULL;

    float d[8];
    wgmma_fence();
    wgmma_m64n16k16_bf16(d, a_base + 0ULL, b_base + 0ULL, 0);
    wgmma_m64n16k16_bf16(d, a_base + 2ULL, b_base + 2ULL, 1);
    wgmma_m64n16k16_bf16(d, a_base + 4ULL, b_base + 4ULL, 1);
    wgmma_m64n16k16_bf16(d, a_base + 6ULL, b_base + 6ULL, 1);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    if (apply_exp) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = expf(d[i] * sm_scale);
    }

    const int w = tid >> 5;
    const int lane = tid & 31;
    const int k0 = w * 16 + (lane >> 2);
    const int k1 = k0 + 8;
    const int c_lane = (lane & 3) * 2;

    if (out_scores != nullptr) {
        float* gS = out_scores + (int64_t)trial * 64 * 16;
        gS[k0 * 16 + (0 + c_lane)]     = d[0];
        gS[k0 * 16 + (0 + c_lane + 1)] = d[1];
        gS[k1 * 16 + (0 + c_lane)]     = d[2];
        gS[k1 * 16 + (0 + c_lane + 1)] = d[3];
        gS[k0 * 16 + (8 + c_lane)]     = d[4];
        gS[k0 * 16 + (8 + c_lane + 1)] = d[5];
        gS[k1 * 16 + (8 + c_lane)]     = d[6];
        gS[k1 * 16 + (8 + c_lane + 1)] = d[7];
    }

    float r0_orig[4] = {d[0], d[1], d[4], d[5]};
    float r1_orig[4] = {d[2], d[3], d[6], d[7]};
    int g_cols[4]    = {c_lane, c_lane + 1, 8 + c_lane, 8 + c_lane + 1};

    // (a) UNREPAIRED native SwapAB reduction: e_3 first -> e_0, e_1, e_2 -> e_4, e_5
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float s = fadd_rn(r0_orig[q], r1_orig[q]);
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 4));
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 8));
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 16));
        if (lane < 4) sWarpUnrep[w][g_cols[q]] = s;
    }

    // (b) REPAIRED SwapAB reduction (Alg. 1): single XOR swap laneMask=4 trades e_3 <-> e_0
    const int tb = (lane >> 2) & 1;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float a = r0_orig[q];
        float b = r1_orig[q];
        float send = tb ? a : b;
        float recv = __shfl_xor_sync(0xffffffff, send, 4);
        if (tb) a = recv; else b = recv;
        float s = fadd_rn(a, b);
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 8));
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 16));
        s = fadd_rn(s, __shfl_xor_sync(0xffffffff, s, 4));
        if (lane < 4) sWarpRep[w][g_cols[q]] = s;
    }

    __syncthreads();
    if (tid < 16) {
        float u01 = fadd_rn(sWarpUnrep[0][tid], sWarpUnrep[1][tid]);
        float u23 = fadd_rn(sWarpUnrep[2][tid], sWarpUnrep[3][tid]);
        out_unrepaired[(int64_t)trial * 16 + tid] = fadd_rn(u01, u23);

        float r01 = fadd_rn(sWarpRep[0][tid], sWarpRep[1][tid]);
        float r23 = fadd_rn(sWarpRep[2][tid], sWarpRep[3][tid]);
        out_repaired[(int64_t)trial * 16 + tid] = fadd_rn(r01, r23);
    }
}
#endif // FIO_TARGET_SM90

// ----------------------------------------------------------------------------
// Compact Host Launchers
// ----------------------------------------------------------------------------

#ifdef FIO_TARGET_SM100
template <int MODE, int NUM_STAGES, bool B_TRANSPOSED>
int launch_b200_impl(
    const void* A, const void* B, void* C, const void* bias, void* l2_stk,
    int M, int N, int K, int n_slabs, int slab_tiles, int out_fp32, int num_sms, int dev_idx, cudaStream_t stream
) {
    CUtensorMap tmap_a, tmap_b;
    if (!encode_tmap_2d(&tmap_a, A, (uint64_t)K, (uint64_t)M, 64u, 128u)) return -1;
    if constexpr (MODE == 0) {
        if constexpr (!B_TRANSPOSED) {
            if (!encode_tmap_2d(&tmap_b, B, (uint64_t)N, (uint64_t)K, 64u, 64u)) return -2;
        } else {
            if (!encode_tmap_2d(&tmap_b, B, (uint64_t)K, (uint64_t)N, 64u, 128u)) return -2;
        }
        constexpr int SMEM_BYTES = NUM_STAGES * (128 * 64 * 2 + 64 * 128 * 2) + 10240 + 512;
        auto* fn = b200_strahler_128x128_kernel<NUM_STAGES, B_TRANSPOSED>;
        static bool attr_set[64] = {false};
        int dev = dev_idx;
        if (dev < 0) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr_set[dev]) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
            attr_set[dev] = true;
        }
        int num_tiles = ((M + 127) / 128) * ((N + 127) / 128);
        int grid_x = num_tiles < num_sms ? num_tiles : num_sms;
        fn<<<grid_x, 192, SMEM_BYTES, stream>>>(
            tmap_a, tmap_b, C, reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<float*>(l2_stk),
            M, N, K, n_slabs, slab_tiles, out_fp32, grid_x
        );
    } else {
        (void)l2_stk;
        if constexpr (!B_TRANSPOSED) {
            if (!encode_tmap_2d(&tmap_b, B, (uint64_t)N, (uint64_t)K, 64u, 64u)) return -2;
        } else {
            if (!encode_tmap_2d(&tmap_b, B, (uint64_t)K, (uint64_t)N, 64u, 64u)) return -2;
        }
        constexpr int SMEM_BYTES = NUM_STAGES * (128 * 64 * 2 + 64 * 64 * 2) + 32768 + 512;
        auto* fn = b200_strahler_128x64_kernel<NUM_STAGES, B_TRANSPOSED>;
        static bool attr_set[64] = {false};
        int dev = dev_idx;
        if (dev < 0) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr_set[dev]) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
            attr_set[dev] = true;
        }
        int num_tiles = ((M + 127) / 128) * ((N + 63) / 64);
        int grid_x = num_tiles < num_sms ? num_tiles : num_sms;
        fn<<<grid_x, 192, SMEM_BYTES, stream>>>(
            tmap_a, tmap_b, C, reinterpret_cast<const __nv_bfloat16*>(bias),
            M, N, K, n_slabs, slab_tiles, out_fp32, grid_x
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}
#endif

#ifdef FIO_TARGET_SM90
template <int MODE, int NUM_STAGES, bool B_TRANSPOSED>
int launch_h100_impl(
    const void* A, const void* B, void* C, const void* bias, void* l2_stk,
    int M, int N, int K, int n_slabs, int slab_tiles, int out_fp32, int num_sms, int dev_idx, cudaStream_t stream
) {
    CUtensorMap tmap_a, tmap_b;
    if (!encode_tmap_2d(&tmap_a, A, (uint64_t)K, (uint64_t)M, 64u, 64u)) return -1;
    if constexpr (!B_TRANSPOSED) {
        if (!encode_tmap_2d(&tmap_b, B, (uint64_t)N, (uint64_t)K, 64u, 64u)) return -2;
    } else {
        if (!encode_tmap_2d(&tmap_b, B, (uint64_t)K, (uint64_t)N, 64u, 128u)) return -2;
    }

    if constexpr (MODE == 0) {
        constexpr int STAGE_BYTES = 128 * 64 * 2 + 64 * 128 * 2;
        constexpr int SMEM_BYTES = NUM_STAGES * STAGE_BYTES + 2 * 32768 + 512;
        auto* fn = h100_strahler_128x128_kernel<NUM_STAGES, B_TRANSPOSED>;
        static bool attr_set[64] = {false};
        int dev = dev_idx;
        if (dev < 0) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr_set[dev]) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
            attr_set[dev] = true;
        }
        int num_tiles = ((M + 127) / 128) * ((N + 127) / 128);
        int grid_x = num_tiles < num_sms ? num_tiles : num_sms;
        fn<<<grid_x, 256, SMEM_BYTES, stream>>>(
            tmap_a, tmap_b, C, reinterpret_cast<const __nv_bfloat16*>(bias),
            reinterpret_cast<float*>(l2_stk),
            M, N, K, n_slabs, slab_tiles, out_fp32, grid_x
        );
    } else {
        (void)l2_stk;
        constexpr int STAGE_BYTES = 64 * 64 * 2 + 64 * 128 * 2;
        constexpr int SMEM_BYTES = NUM_STAGES * STAGE_BYTES + 3 * 32768 + 512;
        auto* fn = h100_strahler_64x128_kernel<NUM_STAGES, B_TRANSPOSED>;
        static bool attr_set[64] = {false};
        int dev = dev_idx;
        if (dev < 0) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr_set[dev]) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
            attr_set[dev] = true;
        }
        int num_tiles = ((M + 63) / 64) * ((N + 127) / 128);
        int grid_x = num_tiles < num_sms ? num_tiles : num_sms;
        fn<<<grid_x, 160, SMEM_BYTES, stream>>>(
            tmap_a, tmap_b, C, reinterpret_cast<const __nv_bfloat16*>(bias),
            M, N, K, n_slabs, slab_tiles, out_fp32, grid_x
        );
    }
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}
#endif

template <int BM, bool B_TRANSPOSED>
int launch_splitk_impl(
    const void* A, const void* B, void* C, const void* bias,
    void* ws, void* sem,
    int M, int N, int K, int n_slabs, int k_slab, int out_fp32, int dev_idx, cudaStream_t stream
) {
    (void)dev_idx;
    constexpr int BN = 64;
    constexpr int SMEM_BYTES = 2 * (BM + BN) * 72 * 2;
    auto* fn = splitk_l2_butterfly_kernel<BM, BN, B_TRANSPOSED>;
    int num_tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    dim3 grid(num_tiles, n_slabs);
    fn<<<grid, 128, SMEM_BYTES, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(A),
        reinterpret_cast<const __nv_bfloat16*>(B),
        C,
        reinterpret_cast<const __nv_bfloat16*>(bias),
        reinterpret_cast<float*>(ws),
        reinterpret_cast<int*>(sem),
        M, N, K, n_slabs, k_slab, out_fp32
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

template <bool B_TRANSPOSED>
int launch_generic_impl(
    const void* A, const void* B, void* C, const void* bias,
    int M, int N, int K, int n_slabs, int k_slab, int out_fp32, int dev_idx, cudaStream_t stream
) {
    constexpr int SMEM_BYTES = 4 * 64 * 72 * 2 + 4 * 64 * 64 * 4;
    auto* fn = strahler_generic_64x64_kernel<B_TRANSPOSED>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return -3;
        attr_set[dev] = true;
    }
    int num_tiles = ((M + 63) / 64) * ((N + 63) / 64);
    fn<<<num_tiles, 128, SMEM_BYTES, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(A),
        reinterpret_cast<const __nv_bfloat16*>(B),
        C,
        reinterpret_cast<const __nv_bfloat16*>(bias),
        M, N, K, n_slabs, k_slab, out_fp32
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

} // namespace

// ============================================================================
// C ABI Entry Points
// ============================================================================

extern "C" int strahler_butterfly_tma_bf16(
    const void* A, const void* B, void* C, const void* bias, void* l2_stk,
    int M, int N, int K, int n_slabs, int slab_tiles, int num_sms,
    int mode, int b_transposed, int has_bias, int out_fp32, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const void* eff_bias = has_bias ? bias : nullptr;

#ifdef FIO_TARGET_SM100
    if (mode == 0) {
        return b_transposed
            ? launch_b200_impl<0, 6, true >(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream)
            : launch_b200_impl<0, 6, false>(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream);
    }
    if (mode == 1) {
        return b_transposed
            ? launch_b200_impl<1, 5, true >(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream)
            : launch_b200_impl<1, 5, false>(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream);
    }
    return -99;
#elif defined(FIO_TARGET_SM90)
    if (mode == 0) {
        return b_transposed
            ? launch_h100_impl<0, 5, true >(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream)
            : launch_h100_impl<0, 5, false>(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream);
    }
    if (mode == 1) {
        return b_transposed
            ? launch_h100_impl<1, 5, true >(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream)
            : launch_h100_impl<1, 5, false>(A,B,C,eff_bias,l2_stk,M,N,K,n_slabs,slab_tiles,out_fp32,num_sms,dev_idx,stream);
    }
    return -99;
#else
    (void)A; (void)B; (void)C; (void)eff_bias; (void)l2_stk; (void)M; (void)N; (void)K;
    (void)n_slabs; (void)slab_tiles; (void)num_sms; (void)mode; (void)b_transposed; (void)out_fp32; (void)dev_idx; (void)stream;
    return -98;
#endif
}

extern "C" int strahler_splitk_l2_bf16(
    const void* A, const void* B, void* C, const void* bias,
    void* ws, void* sem,
    int M, int N, int K, int n_slabs, int k_slab,
    int bm, int b_transposed, int has_bias, int out_fp32, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const void* eff_bias = has_bias ? bias : nullptr;
    if (bm <= 16) {
        return b_transposed
            ? launch_splitk_impl<16, true >(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream)
            : launch_splitk_impl<16, false>(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream);
    }
    if (bm <= 32) {
        return b_transposed
            ? launch_splitk_impl<32, true >(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream)
            : launch_splitk_impl<32, false>(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream);
    }
    return b_transposed
        ? launch_splitk_impl<64, true >(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream)
        : launch_splitk_impl<64, false>(A,B,C,eff_bias,ws,sem,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream);
}

extern "C" int strahler_generic_bf16(
    const void* A, const void* B, void* C, const void* bias,
    int M, int N, int K, int n_slabs, int k_slab,
    int b_transposed, int has_bias, int out_fp32, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const void* eff_bias = has_bias ? bias : nullptr;
    return b_transposed
        ? launch_generic_impl<true >(A,B,C,eff_bias,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream)
        : launch_generic_impl<false>(A,B,C,eff_bias,M,N,K,n_slabs,k_slab,out_fp32,dev_idx,stream);
}

extern "C" int swapab_wgmma_f2_probe(
    const void* K_all, const void* Q_all,
    void* out_unrepaired, void* out_repaired, void* out_scores,
    int num_trials, int apply_exp, float sm_scale, void* stream_ptr
) {
#ifdef FIO_TARGET_SM90
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    h100_swapab_wgmma_f2_probe_kernel<<<num_trials, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_all),
        reinterpret_cast<const __nv_bfloat16*>(Q_all),
        reinterpret_cast<float*>(out_unrepaired),
        reinterpret_cast<float*>(out_repaired),
        reinterpret_cast<float*>(out_scores),
        num_trials, apply_exp, sm_scale
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
#else
    (void)K_all; (void)Q_all; (void)out_unrepaired; (void)out_repaired; (void)out_scores;
    (void)num_trials; (void)apply_exp; (void)sm_scale; (void)stream_ptr;
    return -97;
#endif
}
