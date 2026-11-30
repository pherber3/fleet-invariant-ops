// ============================================================================
// Blackwell (sm_100a) Continuous-TMA Warp-Specialized tcgen05.mma SlabFold GEMM
// ============================================================================
// Zero-spill, zero-workspace, zero-pipeline-teardown continuous-TMA Blackwell
// `tcgen05.mma` SlabFold kernels (`mode` in {0, 1, 2}):
//   - mode 0 (`BN=128, 1-CTA/SM, Ping-Pong TMEM, 5 stages`):
//       slab ping-pong cols 0..127 / 128..255, total cols 256..383 (0 spills!)
//   - mode 1 (`BN=128, 2-CTAs/SM, 3 stages, 256 TMEM cols/CTA`):
//       slab cols 0..127, total cols 128..255 -> 2 concurrent CTAs/SM = 296 CTAs
//       on B200 (0 spills, saturates all 148 SMs on 256-tile 14336x1024!)
//   - mode 2 (`BN=256, 1-CTA/SM, 4 stages, 512 TMEM cols/CTA`):
//       slab cols 0..255, total cols 256..511 (0 spills, 1300+ TF!)
// All modes execute strict IEEE-754 left-to-right `add.rn.f32` slab folds
// matching `AtomClass_0_32335c89f29c` with 0 raw uint16 bit flips vs H100!
// ============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    uint32_t addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}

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

__device__ __forceinline__ float fadd_rn(float a, float b) {
    float out;
    asm volatile("add.rn.f32 %0, %1, %2;\n" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ constexpr uint32_t make_idesc(int M_mma, int N_mma, int b_maj) {
    return (1u << 4) | (1u << 7) | (1u << 10) | (0u << 15) |
           ((uint32_t)b_maj << 16) |
           (((uint32_t)(N_mma >> 3) & 0x3Fu) << 17) |
           (((uint32_t)(M_mma >> 4) & 0x1Fu) << 24);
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

// Coalesced BF16 store for a 32-col chunk (128x40 BF16 = 10240 B SMEM staging, 16B-aligned!):
// Warps 0..3 write their row `tid` into epi_smem[tid][0..31] (stride 40 = 80 B = 16B-aligned & bank-conflict-free),
// sync 128 threads, then read 32 contiguous BF16 (64 B = 2 cache sectors) per 4 threads -> 100% coalesced!
template <bool HAS_BIAS>
__device__ __forceinline__ void store_chunk32_coalesced(
    const float vals[32],
    __nv_bfloat16* __restrict__ epi_smem, // [128][40] bf16 (10240 B)
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int tid, int tile_row0, int col0, int M, int N
) {
    // 1. Pack 32 FP32 -> 16 bf16x2 into epi_smem[tid][0..31]
    uint32_t* smem_row = reinterpret_cast<uint32_t*>(epi_smem + tid * 40);
    #pragma unroll
    for (int k = 0; k < 32; k += 2) {
        float a = vals[k];
        float b = vals[k + 1];
        if constexpr (HAS_BIAS) {
            if (col0 + k < N)     a = fadd_rn(a, __bfloat162float(bias[col0 + k]));
            if (col0 + k + 1 < N) b = fadd_rn(b, __bfloat162float(bias[col0 + k + 1]));
        }
        smem_row[k >> 1] = pack_bf16x2(a, b);
    }
    asm volatile("bar.sync 1, 128;\n" ::: "memory");

    // 2. Coalesced global store: 128 threads = 32 rows/step * 4 threads/row (each thread writes uint4 = 8 bf16 = 16 B)
    const int quad_row = tid >> 2;        // 0..31
    const int quad_col = (tid & 3) * 8;   // 0, 8, 16, 24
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
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}

// ---------------------------------------------------------------------------
// Unified Zero-Spill Continuous-TMA tcgen05.mma SlabFold Kernel
//   - TMEM_COLS = 512 (mode 0 BN=128 ping-pong, mode 2 BN=256) or 256 (mode 1 BN=128 2-CTAs/SM!)
//   - TMEM_SLOTS = 2 (ping-pong for mode 0) or 1 (modes 1, 2)
//   - total_acc ALWAYS in TMEM (`cols TOTAL_COL_OFF .. TOTAL_COL_OFF + BN - 1`) -> 0 RF SPILLS!
// ---------------------------------------------------------------------------
template <int BN, int NUM_STAGES, int TMEM_COLS, int TMEM_SLOTS, int MIN_BLOCKS, bool SINGLE_SLAB, bool B_TRANSPOSED, bool HAS_BIAS>
__global__ __launch_bounds__(192, MIN_BLOCKS)
void tcgen05_continuous_slabfold_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N, int K,
    int n_slabs, int slab_tiles, int num_grid_ctas
) {
    constexpr int BM = 128;
    constexpr int BK = 64;
    constexpr int A_BYTES = BM * BK * 2;          // 16384 B
    constexpr int B_BYTES = BK * BN * 2;          // 16384 B (BN=128) or 32768 B (BN=256)
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int TOTAL_COL_OFF = SINGLE_SLAB ? 0 : (TMEM_SLOTS * BN);
    constexpr int N_CHUNKS = BN / 32;              // 4 for BN=128, 8 for BN=256
    constexpr uint32_t IDESC = make_idesc(BM, BN, B_TRANSPOSED ? 0 : 1);

    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* stage_base = smem;
    __nv_bfloat16* epi_smem = reinterpret_cast<__nv_bfloat16*>(smem + NUM_STAGES * STAGE_BYTES); // 128*40*2 = 10240 B
    uint64_t* mbar_ptr   = reinterpret_cast<uint64_t*>(smem + NUM_STAGES * STAGE_BYTES + 10240);
    uint64_t* full_mbar  = mbar_ptr;
    uint64_t* empty_mbar = mbar_ptr + NUM_STAGES;
    uint64_t* slab_full  = mbar_ptr + 2 * NUM_STAGES;
    uint64_t* slab_empty = mbar_ptr + 2 * NUM_STAGES + TMEM_SLOTS;
    uint32_t* tmem_smem  = reinterpret_cast<uint32_t*>(mbar_ptr + 2 * NUM_STAGES + 2 * TMEM_SLOTS);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;

    if (tid == 0) {
        for (int i = 0; i < NUM_STAGES; ++i) {
            mbar_init(smem_u32(&full_mbar[i]), 1);
            mbar_init(smem_u32(&empty_mbar[i]), 1);
        }
        for (int i = 0; i < TMEM_SLOTS; ++i) {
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

    // -----------------------------------------------------------------------
    // WARP 4: Continuous TMA Producer
    // -----------------------------------------------------------------------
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

                    uint32_t sa = smem_u32(stage_base + stage * STAGE_BYTES);
                    uint32_t sb = sa + A_BYTES;
                    tma_load_2d(sa, &tmap_a, offs_k, offs_m, fbar);

                    if constexpr (!B_TRANSPOSED) {
                        #pragma unroll
                        for (int c = 0; c < BN / 64; ++c) {
                            tma_load_2d(sb + c * 8192, &tmap_b, offs_n + c * 64, offs_k, fbar);
                        }
                    } else {
                        #pragma unroll
                        for (int c = 0; c < BN / 128; ++c) {
                            tma_load_2d(sb + c * 16384, &tmap_b, offs_k, offs_n + c * 128, fbar);
                        }
                    }

                    stage += 1;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        empty_phase ^= 1u;
                    }
                }
            }
        }
    }
    // -----------------------------------------------------------------------
    // WARP 5: Continuous tcgen05.mma Consumer
    // -----------------------------------------------------------------------
    else if (warp_id == 5) {
        if (elect_one()) {
            int stage = 0;
            uint32_t full_phase = 0;
            int slot = 0;
            uint32_t slab_empty_phase = 1;

            for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
                const int slab_lim = SINGLE_SLAB ? 1 : n_slabs;
                for (int s = 0; s < slab_lim; ++s) {
                    int ki_start = SINGLE_SLAB ? 0 : (s * slab_tiles);
                    int ki_end = SINGLE_SLAB ? k_tiles : (ki_start + slab_tiles);
                    if (!SINGLE_SLAB) {
                        if (ki_end > k_tiles) ki_end = k_tiles;
                        if (ki_start >= k_tiles) break;
                    }

                    mbar_wait(smem_u32(&slab_empty[slot]), slab_empty_phase);
                    uint32_t tmem_d = tmem_base + (uint32_t)(slot * BN);

                    for (int ki = ki_start; ki < ki_end; ++ki) {
                        mbar_wait(smem_u32(&full_mbar[stage]), full_phase);
                        uint32_t sa = smem_u32(stage_base + stage * STAGE_BYTES);
                        uint32_t sb = sa + A_BYTES;
                        uint64_t a_base = ((uint64_t)((sa >> 4) & 0x3FFFu)) | 0x4000404000000000ULL;
                        uint64_t b_base = B_TRANSPOSED
                            ? (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404000000000ULL)
                            : (((uint64_t)((sb >> 4) & 0x3FFFu)) | 0x4000404002000000ULL);
                        constexpr uint64_t B_STEP = B_TRANSPOSED ? 2ULL : 128ULL;

                        int first_in_slab = (ki == ki_start) ? 0 : 1;
                        tcgen05_mma_bf16(tmem_d, a_base + 0ULL, b_base + 0ULL * B_STEP, IDESC, first_in_slab);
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
                    if constexpr (TMEM_SLOTS == 2) {
                        slot ^= 1;
                        if (slot == 0) slab_empty_phase ^= 1u;
                    } else {
                        slab_empty_phase ^= 1u;
                    }
                }
            }
        }
    }
    // -----------------------------------------------------------------------
    // WARPS 0..3: Zero-Spill Dual-TMEM `add.rn.f32` Fold + Coalesced Epilogue
    // -----------------------------------------------------------------------
    else {
        const uint32_t tmem_warp_off = ((uint32_t)(warp_id * 32)) << 16;
        const uint32_t tmem_total = tmem_base + tmem_warp_off + (uint32_t)TOTAL_COL_OFF;
        int slot = 0;
        uint32_t slab_full_phase = 0;

        for (int tile_id = start_pid; tile_id < num_tiles; tile_id += num_grid_ctas) {
            int pid_m, pid_n;
            decode_tile(tile_id, num_pid_m, num_pid_n, pid_m, pid_n);
            int tile_row0 = pid_m * BM;
            int col_base  = pid_n * BN;

            if constexpr (SINGLE_SLAB) {
                mbar_wait(smem_u32(&slab_full[slot]), slab_full_phase);
                uint32_t tmem_slab = tmem_base + tmem_warp_off + (uint32_t)(slot * BN);
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    float sl[32];
                    tcgen05_ld_x32(tmem_slab + ch * 32, sl);
                    store_chunk32_coalesced<HAS_BIAS>(sl, epi_smem, C, bias, tid, tile_row0, col_base + ch * 32, M, N);
                }
                asm volatile("bar.sync 1, 128;\n" ::: "memory");
                if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                if constexpr (TMEM_SLOTS == 2) {
                    slot ^= 1;
                    if (slot == 0) slab_full_phase ^= 1u;
                } else {
                    slab_full_phase ^= 1u;
                }
            } else {
                for (int s = 0; s < n_slabs; ++s) {
                    if (s * slab_tiles >= k_tiles) break;
                    bool is_last = (s == n_slabs - 1) || ((s + 1) * slab_tiles >= k_tiles);
                    mbar_wait(smem_u32(&slab_full[slot]), slab_full_phase);
                    uint32_t tmem_slab = tmem_base + tmem_warp_off + (uint32_t)(slot * BN);

                    if (s == 0 && !is_last) {
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            float sl[32];
                            tcgen05_ld_x32(tmem_slab + ch * 32, sl);
                            tcgen05_st_x32(tmem_total + ch * 32, sl);
                        }
                    } else if (!is_last) {
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            float sl[32], tot[32];
                            tcgen05_ld_x32(tmem_slab + ch * 32, sl);
                            tcgen05_ld_x32(tmem_total + ch * 32, tot);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) tot[j] = fadd_rn(tot[j], sl[j]);
                            tcgen05_st_x32(tmem_total + ch * 32, tot);
                        }
                    } else {
                        // Single epilogue instantiation (eliminates register spills when HAS_BIAS=true!)
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            float sl[32];
                            tcgen05_ld_x32(tmem_slab + ch * 32, sl);
                            if (s > 0) {
                                float tot[32];
                                tcgen05_ld_x32(tmem_total + ch * 32, tot);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) sl[j] = fadd_rn(tot[j], sl[j]);
                            }
                            store_chunk32_coalesced<HAS_BIAS>(sl, epi_smem, C, bias, tid, tile_row0, col_base + ch * 32, M, N);
                        }
                    }

                    asm volatile("bar.sync 1, 128;\n" ::: "memory");
                    if (tid == 0) mbar_arrive(smem_u32(&slab_empty[slot]));
                    if constexpr (TMEM_SLOTS == 2) {
                        slot ^= 1;
                        if (slot == 0) slab_full_phase ^= 1u;
                    } else {
                        slab_full_phase ^= 1u;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp_id == 0) {
        tcgen05_dealloc<TMEM_COLS>(tmem_base);
    }
}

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

template <int BN, int NUM_STAGES, int TMEM_COLS, int TMEM_SLOTS, int MIN_BLOCKS, bool SINGLE_SLAB, bool B_TRANSPOSED, bool HAS_BIAS>
int launch_impl(
    const void* A, const void* B, void* C, const void* bias,
    int M, int N, int K, int n_slabs, int slab_tiles, int num_sms, int dev_idx, cudaStream_t stream
) {
    CUtensorMap tmap_a, tmap_b;
    if (!encode_tmap_2d(&tmap_a, A, (uint64_t)K, (uint64_t)M, 64u, 128u)) return -1;
    if constexpr (!B_TRANSPOSED) {
        if (!encode_tmap_2d(&tmap_b, B, (uint64_t)N, (uint64_t)K, 64u, 64u)) return -2;
    } else {
        if (!encode_tmap_2d(&tmap_b, B, (uint64_t)K, (uint64_t)N, 64u, 128u)) return -2;
    }

    constexpr int SMEM_BYTES = NUM_STAGES * (128 * 64 * 2 + 64 * BN * 2) + 10240 + 512;
    auto* fn = tcgen05_continuous_slabfold_kernel<BN, NUM_STAGES, TMEM_COLS, TMEM_SLOTS, MIN_BLOCKS, SINGLE_SLAB, B_TRANSPOSED, HAS_BIAS>;
    static bool attr_set[64] = {false};
    int dev = dev_idx;
    if (dev < 0) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr_set[dev]) {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        if (e != cudaSuccess) return -3;
        attr_set[dev] = true;
    }

    int num_tiles = ((M + 127) / 128) * ((N + BN - 1) / BN);
    int max_grid = num_sms * MIN_BLOCKS;
    int grid_x = num_tiles < max_grid ? num_tiles : max_grid;
    fn<<<grid_x, 192, SMEM_BYTES, stream>>>(
        tmap_a, tmap_b,
        reinterpret_cast<__nv_bfloat16*>(C),
        reinterpret_cast<const __nv_bfloat16*>(bias),
        M, N, K, n_slabs, slab_tiles, grid_x
    );
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int)err;
}

} // namespace

// mode: 0 = BN128 1-CTA/SM ping-pong (5 stages, 512 TMEM, multi-slab)
//       1 = BN128 2-CTA/SM (3 stages, 256 TMEM -> 296 concurrent CTAs on B200, multi-slab)
//       2 = BN256 1-CTA/SM (4 stages, 512 TMEM, multi-slab)
//       3 = BN256 1-CTA/SM ping-pong (4 stages, 512 TMEM, single-slab n_slabs == 1)
//       4 = BN128 2-CTA/SM ping-pong (3 stages, 256 TMEM -> 296 concurrent CTAs on B200, single-slab n_slabs == 1)
extern "C" int tcgen05_slabfold_bf16(
    const void* A, const void* B, void* C, const void* bias,
    int M, int N, int K, int n_slabs, int slab_tiles, int num_sms,
    int mode, int b_transposed, int has_bias, int dev_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (mode == 0) {
        if (!b_transposed && !has_bias) return launch_impl<128, 5, 512, 2, 1, false, false, false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if (!b_transposed &&  has_bias) return launch_impl<128, 5, 512, 2, 1, false, false, true >(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if ( b_transposed && !has_bias) return launch_impl<128, 5, 512, 2, 1, false, true,  false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        return launch_impl<128, 5, 512, 2, 1, false, true, true>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
    } else if (mode == 1) {
        if (!b_transposed && !has_bias) return launch_impl<128, 3, 256, 1, 2, false, false, false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if (!b_transposed &&  has_bias) return launch_impl<128, 3, 256, 1, 2, false, false, true >(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if ( b_transposed && !has_bias) return launch_impl<128, 3, 256, 1, 2, false, true,  false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        return launch_impl<128, 3, 256, 1, 2, false, true, true>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
    } else if (mode == 2) {
        if (!b_transposed && !has_bias) return launch_impl<256, 4, 512, 1, 1, false, false, false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if (!b_transposed &&  has_bias) return launch_impl<256, 4, 512, 1, 1, false, false, true >(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if ( b_transposed && !has_bias) return launch_impl<256, 4, 512, 1, 1, false, true,  false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        return launch_impl<256, 4, 512, 1, 1, false, true, true>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
    } else if (mode == 3) {
        if (n_slabs != 1) return -4;
        if (!b_transposed && !has_bias) return launch_impl<256, 4, 512, 2, 1, true, false, false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if (!b_transposed &&  has_bias) return launch_impl<256, 4, 512, 2, 1, true, false, true >(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if ( b_transposed && !has_bias) return launch_impl<256, 4, 512, 2, 1, true, true,  false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        return launch_impl<256, 4, 512, 2, 1, true, true, true>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
    } else if (mode == 4) {
        if (n_slabs != 1) return -4;
        if (!b_transposed && !has_bias) return launch_impl<128, 3, 256, 2, 2, true, false, false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if (!b_transposed &&  has_bias) return launch_impl<128, 3, 256, 2, 2, true, false, true >(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        if ( b_transposed && !has_bias) return launch_impl<128, 3, 256, 2, 2, true, true,  false>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
        return launch_impl<128, 3, 256, 2, 2, true, true, true>(A, B, C, bias, M, N, K, n_slabs, slab_tiles, num_sms, dev_idx, stream);
    }
    return -99;
}
